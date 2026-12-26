"""Offline smoke tests for examples/adk_plugin_quickstart.py."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_PATH = REPO_ROOT / "examples" / "adk_plugin_quickstart.py"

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
    mod_name = "tiergate_adk_quickstart_example"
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
def test_adk_plugin_quickstart_runs_deterministically_offline_without_adk_or_keys() -> None:
    assert EXAMPLE_PATH.is_file(), f"Missing example script: {EXAMPLE_PATH}"

    proc_a = _run_example_offline(hash_seed="1")
    proc_b = _run_example_offline(hash_seed="2")
    assert proc_a.returncode == 0, proc_a.stderr
    assert proc_b.returncode == 0, proc_b.stderr
    assert proc_a.stdout == proc_b.stdout

    payload = json.loads(proc_a.stdout)
    assert payload["mode"] == "offline-deterministic"
    assert payload["google_adk_native_verified"] is False
    assert payload["read_only_verdict"] == "allow"
    assert payload["mutating_verdict"] == "require_approval"
    assert payload["mutating_status"] == "approval_required"
    assert payload["tool_output_quarantined"] is True
    assert payload["injection_verdict"] == "deny"
    assert payload["injection_reason_code"] == "prompt_injection_detected"
    assert payload["executed_tools"] == ["get_service_status"]
    assert payload["decision_count"] == 2
    assert payload["session_state_unchanged"] is True
    assert len(payload["trace_hash"]) == 64


@pytest.mark.adk
def test_adk_plugin_quickstart_human_cli_output_and_zero_session_state_writes() -> None:
    assert EXAMPLE_PATH.is_file(), f"Missing example script: {EXAMPLE_PATH}"

    proc = _run_example_offline(hash_seed="1", extra_args=())
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout

    assert "TierGate ADK Plugin Quickstart" in out
    assert "get_service_status" in out
    assert "allow" in out
    assert "quarantined=True" in out
    assert "require_approval (approval_required)" in out
    assert "deny (prompt_injection_detected)" in out
    assert "session state unchanged" in out.lower()
    assert 'uv sync --frozen && uv pip install -e ".[adk]"' in out
    assert 'pip install "tiergate[adk]"' not in out


@pytest.mark.adk
def test_adk_plugin_quickstart_verifies_native_google_adk_bridge_when_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert EXAMPLE_PATH.is_file(), f"Missing example script: {EXAMPLE_PATH}"

    fake_adk = types.ModuleType("google.adk")
    fake_plugins = types.ModuleType("google.adk.plugins")
    fake_agents = types.ModuleType("google.adk.agents")
    fake_apps = types.ModuleType("google.adk.apps")

    class _FakeBasePlugin:
        def __init__(self, name: str) -> None:
            self.name = name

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
    result = module.run_offline_quickstart()
    assert result["google_adk_native_verified"] is True
    assert result["native_plugin_name"] == "tiergate"
    assert result["native_blocked_verdict"] == "require_approval"
