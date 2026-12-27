"""Offline smoke tests for examples/adk_hitl_audit_quickstart.py."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from tiergate.adapters.adk import DEFAULT_TIER_MODELS
from tiergate.policy import ALLOWLISTED_TOOLS

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_PATH = REPO_ROOT / "examples" / "adk_hitl_audit_quickstart.py"

_SOCKET_AND_ADK_BLOCK_RUNNER = (
    "import runpy, socket, sys\n"
    "def _deny(*a, **k):\n"
    "    raise RuntimeError('network blocked in offline example test')\n"
    "socket.socket.connect = _deny\n"
    "socket.socket.connect_ex = _deny\n"
    "socket.create_connection = _deny\n"
    "class _BlockAdk:\n"
    "    def find_spec(self, fullname, path=None, target=None):\n"
    "        if fullname in {'adk', 'google.adk'} "
    "or fullname.startswith(('adk.', 'google.adk.')):\n"
    "            raise ModuleNotFoundError(f'Blocked {fullname}', name=fullname)\n"
    "        return None\n"
    "sys.meta_path.insert(0, _BlockAdk())\n"
    "script = sys.argv[1]\n"
    "sys.argv = [script, *sys.argv[2:]]\n"
    "runpy.run_path(script, run_name='__main__')\n"
)


def _run_example_offline(
    *, hash_seed: str = "1", extra_args: tuple[str, ...] = ("--json",)
) -> subprocess.CompletedProcess[str]:
    clean_env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"GEMINI_API_KEY", "GOOGLE_API_KEY"}
    }
    clean_env["PYTHONHASHSEED"] = hash_seed
    return subprocess.run(  # noqa: S603
        [sys.executable, "-c", _SOCKET_AND_ADK_BLOCK_RUNNER, str(EXAMPLE_PATH), *extra_args],
        cwd=REPO_ROOT,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )


def _load_example_module() -> types.ModuleType:
    mod_name = "tiergate_adk_hitl_audit_quickstart"
    spec = importlib.util.spec_from_file_location(mod_name, EXAMPLE_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(mod_name, None)
    return module


def _install_stub_adk_modules(
    monkeypatch: pytest.MonkeyPatch, *, with_chained_result: bool
) -> None:
    fake_adk = types.ModuleType("google.adk")
    fake_plugins = types.ModuleType("google.adk.plugins")
    fake_agents = types.ModuleType("google.adk.agents")
    fake_apps = types.ModuleType("google.adk.apps")

    class _FakeBasePlugin:
        def __init__(self, name: str) -> None:
            self.name = name

    class _FakeChainedToolResult:
        def __init__(self, *, result: dict[str, Any]) -> None:
            self.result = result

    class _FakeLlmAgent:
        def __init__(self, *, name: str, model: str, tools: list[object]) -> None:
            self.name = name
            self.model = model
            self.tools = tools

    class _FakeApp:
        def __init__(self, *, name: str, root_agent: object, plugins: list[object]) -> None:
            self.name = name
            self.root_agent = root_agent
            self.plugins = plugins

    fake_plugins.BasePlugin = _FakeBasePlugin  # type: ignore[attr-defined]
    if with_chained_result:
        fake_plugins.ChainedToolResult = _FakeChainedToolResult  # type: ignore[attr-defined]
    fake_agents.LlmAgent = _FakeLlmAgent  # type: ignore[attr-defined]
    fake_apps.App = _FakeApp  # type: ignore[attr-defined]
    fake_adk.plugins = fake_plugins  # type: ignore[attr-defined]
    fake_adk.agents = fake_agents  # type: ignore[attr-defined]
    fake_adk.apps = fake_apps  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "google.adk", fake_adk)
    monkeypatch.setitem(sys.modules, "google.adk.plugins", fake_plugins)
    monkeypatch.setitem(sys.modules, "google.adk.agents", fake_agents)
    monkeypatch.setitem(sys.modules, "google.adk.apps", fake_apps)


@pytest.mark.adk
def test_hitl_audit_quickstart_json_is_deterministic_offline_and_secret_safe() -> None:
    assert EXAMPLE_PATH.is_file(), f"Missing example script: {EXAMPLE_PATH}"

    proc_a = _run_example_offline(hash_seed="1")
    proc_b = _run_example_offline(hash_seed="2")
    assert proc_a.returncode == 0, proc_a.stderr
    assert proc_b.returncode == 0, proc_b.stderr
    assert proc_a.stderr == ""
    assert proc_b.stderr == ""
    assert proc_a.stdout == proc_b.stdout

    payload = json.loads(proc_a.stdout)
    assert payload["mode"] == "offline-callback-deterministic"
    assert payload["policy_tools"] == [
        "lookup_booking",
        "settle_booking_dispute",
        "void_booking_ledger",
    ]
    assert set(payload["policy_tools"]).isdisjoint(ALLOWLISTED_TOOLS)

    # 1. HITL Confirmation TTL + canonical Turn-1 read-back with secret redaction
    hint = payload["hitl_turn1_hint"]
    assert isinstance(hint, str)
    assert "[REDACTED]" in hint
    assert "[expires in 120s]" in hint
    assert 'api_key="[REDACTED]"' in hint
    assert 'auth_token="[REDACTED]"' in hint
    assert "demo-payment-key-001" not in proc_a.stdout
    assert "demo-dispute-tok-002" not in proc_a.stdout
    assert payload["hitl_turn1_status"] == "approval_required"
    assert payload["hitl_within_ttl_verdict"] == "allow"
    assert payload["hitl_within_ttl_executed"] == ["settle_booking_dispute"]
    assert payload["offline_executed_settlement_bookings"] == ["bk-7001"]
    assert payload["hitl_expired_verdict"] == "deny"
    assert payload["hitl_expired_reason_code"] == "confirmation_expired"
    assert payload["hitl_expired_replay_reason_code"] == "confirmation_mismatch"

    # 2. Unified AuditEvent dual pipeline (InMemory + 0o600 JSONL + duck-typed OTel)
    assert payload["jsonl_file_mode_octal"] == "0o600"
    assert payload["jsonl_all_valid_audit_events"] is True
    assert payload["jsonl_zero_secret_leaks"] is True
    assert payload["jsonl_temp_file_cleaned_up"] is True
    assert payload["jsonl_record_count"] >= 6
    assert payload["jsonl_record_count"] == payload["in_memory_event_count"]
    assert payload["jsonl_record_count"] == payload["otel_event_count"]
    assert set(payload["audit_event_kinds"]) >= {
        "policy_gate",
        "hitl_requested",
        "hitl_resolved",
        "model_route",
    }
    assert payload["otel_event_names"] == ["tiergate.audit"]
    assert payload["otel_allowed_keys_only"] is True
    assert payload["otel_zero_raw_args_or_secrets"] is True
    assert "settle_booking_dispute" in payload["otel_genai_tool_names"]
    assert DEFAULT_TIER_MODELS.fast in payload["otel_genai_request_models"]
    assert DEFAULT_TIER_MODELS.frontier in payload["otel_genai_request_models"]

    # 3. Opt-in before_model_callback model-tier routing & risk-triggered escalation
    assert payload["routing_baseline_tier"] == "fast"
    assert payload["routing_baseline_model"] == DEFAULT_TIER_MODELS.fast
    assert payload["routing_baseline_escalation_reasons"] == []
    assert payload["routing_escalated_tier"] == "frontier"
    assert payload["routing_escalated_model"] == DEFAULT_TIER_MODELS.frontier
    assert payload["routing_escalated_reasons"] == ["prior_policy_deny"]

    # 4. Shared offline session.state unchanged + honest ADK bridge status
    assert payload["offline_shared_session_state_unchanged"] is True
    assert payload["session_state_unchanged"] is True
    assert payload["google_adk_bridge_status"] == "not_installed"
    assert payload["google_adk_native_verified"] is False
    assert payload["after_tool_chaining_mode"] == "offline_no_adk"
    assert len(payload["trace_hash"]) == 64


@pytest.mark.adk
def test_hitl_audit_quickstart_human_cli_output_has_zero_stderr() -> None:
    assert EXAMPLE_PATH.is_file(), f"Missing example script: {EXAMPLE_PATH}"

    proc = _run_example_offline(hash_seed="1", extra_args=())
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == ""
    out = proc.stdout

    assert "TierGate v0.4.0 HITL TTL, Audit Event & Model-Tier Routing Quickstart" in out
    assert "[REDACTED]" in out
    assert "[expires in 120s]" in out
    assert "confirmation_expired" in out
    assert "bk-7001" in out
    assert "0o600" in out
    assert "tiergate.audit" in out
    assert DEFAULT_TIER_MODELS.fast in out
    assert DEFAULT_TIER_MODELS.frontier in out
    assert "Offline shared session.state unchanged -> True" in out
    assert "not_installed" in out
    assert "verified" not in out.lower()
    assert "demo-payment-key-001" not in out
    assert "demo-dispute-tok-002" not in out


@pytest.mark.adk
@pytest.mark.parametrize("with_chained_result", [False, True])
def test_hitl_audit_quickstart_stub_bridge_is_registered_only_never_verified(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    with_chained_result: bool,
) -> None:
    _install_stub_adk_modules(monkeypatch, with_chained_result=with_chained_result)

    module = _load_example_module()
    result = module.run_hitl_audit_quickstart()
    assert result["google_adk_bridge_status"] == "registered_only"
    assert result["google_adk_native_verified"] is False
    assert result["native_plugin_name"] == "tiergate"
    assert result["session_state_unchanged"] is True
    if with_chained_result:
        assert result["after_tool_chaining_mode"] == "chained_tool_result"
    else:
        assert result["after_tool_chaining_mode"] == "plain_dict_fallback"

    exit_code = module.main([])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.err == ""
    assert "registered_only" in captured.out
    assert "verified" not in captured.out.lower()


@pytest.mark.adk
def test_hitl_audit_quickstart_propagates_broken_transitive_adk_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_example_module()
    real_import = module.importlib.import_module

    def _broken_import(name: str, package: str | None = None) -> Any:
        if name == "google.adk.plugins":
            raise ModuleNotFoundError("Missing transitive dep", name="broken_transitive_dep")
        return real_import(name, package)

    monkeypatch.setattr(module.importlib, "import_module", _broken_import)
    with pytest.raises(ModuleNotFoundError, match="Missing transitive dep"):
        module.run_hitl_audit_quickstart()


@pytest.mark.adk
def test_hitl_audit_quickstart_incomplete_native_runner_never_reports_verified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_stub_adk_modules(monkeypatch, with_chained_result=False)

    fake_runners = types.ModuleType("google.adk.runners")
    fake_base_llm = types.ModuleType("google.adk.models.base_llm")
    fake_llm_resp = types.ModuleType("google.adk.models.llm_response")

    class _FakeSessionObj:
        def __init__(self, session_id: str) -> None:
            self.id = session_id
            self.state: dict[str, object] = {}

    class _FakeSessionService:
        def __init__(self) -> None:
            self._sessions: dict[str, _FakeSessionObj] = {}

        async def create_session(
            self, *, app_name: str, user_id: str, session_id: str
        ) -> _FakeSessionObj:
            del app_name, user_id
            sess = _FakeSessionObj(session_id)
            self._sessions[session_id] = sess
            return sess

        async def get_session(
            self, *, app_name: str, user_id: str, session_id: str
        ) -> _FakeSessionObj | None:
            del app_name, user_id
            return self._sessions.get(session_id)

    class _BrokenInMemoryRunner:
        def __init__(self, *, app: object) -> None:
            self.app = app
            self.session_service = _FakeSessionService()

        async def run_async(self, *, user_id: str, session_id: str, new_message: object) -> Any:
            del user_id, session_id, new_message
            if False:
                yield None

    class _FakeBaseLlm:
        def __init__(self, **kwargs: Any) -> None:
            for k, v in kwargs.items():
                setattr(self, k, v)

    class _FakeLlmResponse:
        def __init__(self, **kwargs: Any) -> None:
            for k, v in kwargs.items():
                setattr(self, k, v)

    fake_runners.InMemoryRunner = _BrokenInMemoryRunner  # type: ignore[attr-defined]
    fake_base_llm.BaseLlm = _FakeBaseLlm  # type: ignore[attr-defined]
    fake_llm_resp.LlmResponse = _FakeLlmResponse  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "google.adk.runners", fake_runners)
    monkeypatch.setitem(sys.modules, "google.adk.models.base_llm", fake_base_llm)
    monkeypatch.setitem(sys.modules, "google.adk.models.llm_response", fake_llm_resp)

    module = _load_example_module()
    with pytest.raises(RuntimeError, match="adk_request_confirmation"):
        module.run_hitl_audit_quickstart()


@pytest.mark.adk
def test_hitl_audit_quickstart_rejects_unredacted_native_hint_and_leaking_otel_attrs() -> None:
    module = _load_example_module()

    with pytest.raises(RuntimeError, match="missing required fragment"):
        module._validate_redacted_turn1_hint("Approve settle_booking_dispute()", label="Test")
    with pytest.raises(RuntimeError, match="leaked a secret sentinel"):
        module._validate_redacted_turn1_hint(
            'Approve settle_booking_dispute(api_key="[REDACTED]", auth_token="[REDACTED]") '
            "[expires in 120s]: demo-payment-key-001",
            label="Test",
        )

    allowed_ok, zero_leaks = module._validate_otel_span_events(
        [("tiergate.audit", {"tiergate.event.kind": "policy_gate", "unexpected.key": "x"})],
        forbidden_values=("bk-7001",),
    )
    assert allowed_ok is False
    assert zero_leaks is True

    allowed_ok2, zero_leaks2 = module._validate_otel_span_events(
        [
            (
                "tiergate.audit",
                {"tiergate.event.kind": "policy_gate", "tiergate.scenario_id": "bk-7001"},
            )
        ],
        forbidden_values=("bk-7001",),
    )
    assert allowed_ok2 is True
    assert zero_leaks2 is False
