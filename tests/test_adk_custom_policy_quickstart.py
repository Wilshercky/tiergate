"""Offline smoke tests for examples/adk_custom_policy_quickstart.py."""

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

from tiergate.policy import ALLOWLISTED_TOOLS

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_PATH = REPO_ROOT / "examples" / "adk_custom_policy_quickstart.py"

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
    "            raise ModuleNotFoundError(f'Blocked {fullname}')\n"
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
    mod_name = "tiergate_adk_custom_policy_quickstart"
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


@pytest.mark.adk
def test_custom_policy_quickstart_json_is_deterministic_offline_and_clean_room() -> None:
    assert EXAMPLE_PATH.is_file(), f"Missing example script: {EXAMPLE_PATH}"

    proc_a = _run_example_offline(hash_seed="1")
    proc_b = _run_example_offline(hash_seed="2")
    assert proc_a.returncode == 0, proc_a.stderr
    assert proc_b.returncode == 0, proc_b.stderr
    assert proc_a.stdout == proc_b.stdout

    payload = json.loads(proc_a.stdout)
    assert payload["mode"] == "offline-deterministic"
    assert payload["policy_tools"] == [
        "delete_customer_record",
        "issue_account_credit",
        "lookup_invoice",
    ]
    assert set(payload["policy_tools"]).isdisjoint(ALLOWLISTED_TOOLS)

    # 1. ToolPolicy.from_functions: tool_context stripping + extra="forbid"
    assert payload["tool_context_stripped_allow"] is True
    assert payload["extra_forbid_verdict"] == "deny"
    assert payload["extra_forbid_reason_code"] == "schema_violation"

    # 2. Predicate + explicit deny + unknown tool fail-closed
    assert payload["predicate_below_threshold_verdict"] == "allow"
    assert payload["predicate_above_threshold_verdict"] == "require_approval"
    assert payload["explicit_deny_verdict"] == "deny"
    assert payload["explicit_deny_reason_code"] == "policy_denied"
    assert payload["unknown_tool_verdict"] == "deny"
    assert payload["unknown_tool_reason_code"] == "unknown_tool"

    # 3. Output quarantine + chaining mode reporting
    assert payload["tool_output_quarantined"] is True
    assert payload["after_tool_chaining_mode"] == "offline_no_adk"
    assert payload["google_adk_native_verified"] is False

    # 4. Server-bound HITL scenarios
    assert payload["hitl_turn1_status"] == "approval_required"
    assert payload["hitl_turn1_requested_confirmation"] is True
    assert payload["hitl_turn2_approve_verdict"] == "allow"
    assert payload["hitl_turn2_approve_executed"] == ["issue_account_credit"]
    assert payload["hitl_turn2_reject_reason_code"] == "approval_rejected"
    assert payload["hitl_turn2_tamper_reason_code"] == "confirmation_mismatch"
    assert payload["hitl_turn2_replay_reason_code"] == "confirmation_mismatch"
    assert payload["hitl_taint_beats_confirmed_reason_code"] == "prompt_injection_detected"

    # 5. Zero session.state mutation + deterministic trace hash
    assert payload["session_state_unchanged"] is True
    assert len(payload["trace_hash"]) == 64


@pytest.mark.adk
def test_custom_policy_quickstart_human_cli_output_and_source_install_guidance() -> None:
    assert EXAMPLE_PATH.is_file(), f"Missing example script: {EXAMPLE_PATH}"

    proc = _run_example_offline(hash_seed="1", extra_args=())
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout

    assert "TierGate v0.3.0 Custom Tool Policy & ADK HITL Quickstart" in out
    assert "tool_context stripped=True" in out
    assert "schema_violation" in out
    assert "policy_denied" in out
    assert "unknown_tool" in out
    assert "quarantined=True" in out
    assert "approval_rejected" in out
    assert "confirmation_mismatch" in out
    assert "prompt_injection_detected" in out
    assert "session.state unchanged -> True" in out
    assert 'uv sync --frozen && uv pip install -e ".[adk]"' in out
    assert 'pip install "tiergate[adk]"' not in out


@pytest.mark.adk
@pytest.mark.parametrize("with_chained_result", [False, True])
def test_custom_policy_quickstart_reports_chained_or_plain_dict_bridge_mode(
    monkeypatch: pytest.MonkeyPatch,
    with_chained_result: bool,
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

    module = _load_example_module()
    result = module.run_custom_policy_quickstart()
    assert result["google_adk_native_verified"] is True
    assert result["native_plugin_name"] == "tiergate"
    assert result["session_state_unchanged"] is True
    if with_chained_result:
        assert result["after_tool_chaining_mode"] == "chained_tool_result"
        assert result["downstream_logging_saw_quarantine"] is True
        assert result["agent_callback_saw_quarantine"] is True
    else:
        assert result["after_tool_chaining_mode"] == "plain_dict_fallback"
        assert result["downstream_logging_saw_quarantine"] is False
        assert result["agent_callback_saw_quarantine"] is False
