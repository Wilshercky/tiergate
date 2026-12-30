"""Offline core-only smoke tests for all five TierGate quickstarts (M22/M26/M30)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = REPO_ROOT / "examples"
POLICY_GUARD_EXAMPLE = EXAMPLES_DIR / "policy_guard_quickstart.py"
MCP_GATE_EXAMPLE = EXAMPLES_DIR / "mcp_gate_quickstart.py"
MCP_PROXY_EXAMPLE = EXAMPLES_DIR / "mcp_proxy_quickstart.py"
MCP_PROXY_POLICY = EXAMPLES_DIR / "mcp_proxy_policy.json"
V070_EXAMPLE = EXAMPLES_DIR / "v070_onboarding_mcp_quickstart.py"
V070_TOOLS_EXPORT = EXAMPLES_DIR / "v070_tools_export.json"
V070_POLICY = EXAMPLES_DIR / "v070_policy.json"
V070_CASES = EXAMPLES_DIR / "v070_policy_tests.json"
ADK_HITL_AUDIT_EXAMPLE = EXAMPLES_DIR / "adk_hitl_audit_quickstart.py"

_SUBPROCESS_TIMEOUT_SECONDS = 15

_OFFLINE_CORE_ONLY_RUNNER = (
    "import runpy, socket, sys\n"
    "def _deny(*a, **k):\n"
    "    raise RuntimeError('network blocked in offline quickstart test')\n"
    "socket.socket.connect = _deny\n"
    "socket.socket.connect_ex = _deny\n"
    "socket.create_connection = _deny\n"
    "_BLOCKED = ('yaml', 'mcp', 'adk', 'google.adk', 'opentelemetry')\n"
    "class _BlockOptional:\n"
    "    def find_spec(self, fullname, path=None, target=None):\n"
    "        for prefix in _BLOCKED:\n"
    "            if fullname == prefix or fullname.startswith(prefix + '.'):\n"
    "                raise ModuleNotFoundError(f'Blocked optional {fullname}', name=fullname)\n"
    "        return None\n"
    "sys.meta_path.insert(0, _BlockOptional())\n"
    "script = sys.argv[1]\n"
    "sys.argv = [script, *sys.argv[2:]]\n"
    "runpy.run_path(script, run_name='__main__')\n"
)


def _snapshot_repo_entries() -> set[Path]:
    entries: set[Path] = set()
    for base in (REPO_ROOT, EXAMPLES_DIR):
        for child in base.iterdir():
            if child.name in {".git", ".pytest_cache", ".ruff_cache", "__pycache__", ".venv"}:
                continue
            entries.add(child)
    return entries


def _run_quickstart_offline(
    script_path: Path,
    *,
    extra_args: tuple[str, ...] = (),
) -> subprocess.CompletedProcess[str]:
    clean_env = {key: value for key, value in os.environ.items() if not key.endswith("_API_KEY")}
    clean_env["PYTHONHASHSEED"] = "1"
    return subprocess.run(  # noqa: S603
        [sys.executable, "-c", _OFFLINE_CORE_ONLY_RUNNER, str(script_path), *extra_args],
        cwd=REPO_ROOT,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
        timeout=_SUBPROCESS_TIMEOUT_SECONDS,
    )


def _assert_clean_output(proc: subprocess.CompletedProcess[str]) -> None:
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == ""
    assert str(Path.home()) not in proc.stdout
    assert str(REPO_ROOT) not in proc.stdout


@pytest.mark.e2e
def test_policy_guard_quickstart_runs_offline_core_only() -> None:
    assert POLICY_GUARD_EXAMPLE.is_file(), f"Missing quickstart: {POLICY_GUARD_EXAMPLE}"
    before = _snapshot_repo_entries()

    proc = _run_quickstart_offline(POLICY_GUARD_EXAMPLE)
    _assert_clean_output(proc)
    assert _snapshot_repo_entries() == before

    out = proc.stdout
    assert "TierGate Policy Document + ToolGuard Quickstart" in out
    assert "allow: lookup_order" in out
    assert "ORD-1001" in out
    assert "approved: issue_refund" in out
    assert 'api_key="[REDACTED]"' in out
    assert "expired: confirmation_expired" in out
    assert "denied: policy_denied" in out
    assert "audit_jsonl: 0o600" in out
    assert "demo-secret-key-999" not in out


@pytest.mark.e2e
def test_mcp_gate_quickstart_runs_offline_core_only() -> None:
    assert MCP_GATE_EXAMPLE.is_file(), f"Missing quickstart: {MCP_GATE_EXAMPLE}"
    before = _snapshot_repo_entries()

    proc = _run_quickstart_offline(MCP_GATE_EXAMPLE)
    _assert_clean_output(proc)
    assert _snapshot_repo_entries() == before

    out = proc.stdout
    assert "TierGate TiergateMcpGate Quickstart" in out
    assert "listed_tools: ['lookup_order', 'issue_refund']" in out
    assert "server_allow: lookup_order" in out
    assert "blocked_isError: True" in out
    assert 'api_key="[REDACTED]"' in out
    assert "cross_boundary: server=1 client=1 both_allow=2 both_block_server=0 rewrap=1" in out
    assert "demo-mcp-secret-999" not in out


_MCP_RESULT_SHAPE_RUNNER = (
    "import runpy, socket, sys, types\n"
    "def _deny(*a, **k):\n"
    "    raise RuntimeError('network blocked in offline quickstart test')\n"
    "socket.socket.connect = _deny\n"
    "socket.socket.connect_ex = _deny\n"
    "socket.create_connection = _deny\n"
    "attr_name, script = sys.argv[1], sys.argv[2]\n"
    "class _StubTextContent:\n"
    "    def __init__(self, *, type='text', text=''):\n"
    "        self.type = type\n"
    "        self.text = text\n"
    "class _StubCallToolResult:\n"
    "    def __init__(self, *, content, isError=False):\n"
    "        self.content = content\n"
    "        setattr(self, attr_name, isError)\n"
    "mcp_mod = types.ModuleType('mcp')\n"
    "mcp_types = types.ModuleType('mcp.types')\n"
    "mcp_types.CallToolResult = _StubCallToolResult\n"
    "mcp_types.TextContent = _StubTextContent\n"
    "mcp_mod.types = mcp_types\n"
    "sys.modules['mcp'] = mcp_mod\n"
    "sys.modules['mcp.types'] = mcp_types\n"
    "sys.argv = [script]\n"
    "runpy.run_path(script, run_name='__main__')\n"
)


@pytest.mark.e2e
@pytest.mark.parametrize("attr_name", ["is_error", "isError"])
def test_mcp_gate_quickstart_supports_is_error_and_isError_shapes(attr_name: str) -> None:
    clean_env = {key: value for key, value in os.environ.items() if not key.endswith("_API_KEY")}
    clean_env["PYTHONHASHSEED"] = "1"
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-c", _MCP_RESULT_SHAPE_RUNNER, attr_name, str(MCP_GATE_EXAMPLE)],
        cwd=REPO_ROOT,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
        timeout=_SUBPROCESS_TIMEOUT_SECONDS,
    )
    _assert_clean_output(proc)
    assert "blocked_isError: True" in proc.stdout
    assert 'api_key="[REDACTED]"' in proc.stdout
    assert (
        "cross_boundary: server=1 client=1 both_allow=2 both_block_server=0 rewrap=1" in proc.stdout
    )
    assert "demo-mcp-secret-999" not in proc.stdout


@pytest.mark.e2e
@pytest.mark.adk
def test_adk_hitl_audit_quickstart_runs_offline_core_only() -> None:
    assert ADK_HITL_AUDIT_EXAMPLE.is_file(), f"Missing quickstart: {ADK_HITL_AUDIT_EXAMPLE}"
    before = _snapshot_repo_entries()

    proc = _run_quickstart_offline(ADK_HITL_AUDIT_EXAMPLE)
    _assert_clean_output(proc)
    assert _snapshot_repo_entries() == before

    out = proc.stdout
    assert "TierGate v0.4.0 HITL TTL, Audit Event & Model-Tier Routing Quickstart" in out
    assert "[REDACTED]" in out
    assert "[expires in 120s]" in out
    assert "confirmation_expired" in out
    assert "0o600" in out
    assert "demo-payment-key-001" not in out
    assert "demo-dispute-tok-002" not in out


@pytest.mark.e2e
def test_mcp_proxy_quickstart_runs_offline_core_only() -> None:
    assert MCP_PROXY_EXAMPLE.is_file(), f"Missing quickstart: {MCP_PROXY_EXAMPLE}"
    assert MCP_PROXY_POLICY.is_file(), f"Missing sample policy: {MCP_PROXY_POLICY}"
    before = _snapshot_repo_entries()

    proc = _run_quickstart_offline(MCP_PROXY_EXAMPLE)
    _assert_clean_output(proc)
    assert _snapshot_repo_entries() == before

    out = proc.stdout
    assert "TierGate Policy CLI & Stdio MCP Proxy Quickstart" in out
    assert "validate: valid=True tools=3 exit=0" in out
    assert (
        "simulate_exits: allow=0 (allow) require_approval=4 (require_approval) deny=3 (deny)" in out
    )
    assert 'api_key="[REDACTED]"' in out
    assert 'Unverified text from agent: reason="Customer requested refund"' in out
    assert "listed_tools: ['lookup_order', 'issue_refund']" in out
    assert "quarantine_wrap: UNTRUSTED_TOOL_OUTPUT" in out
    assert (
        "quarantine_block: tiergate_response_blocked=True upstream_executed=True "
        "reason=prompt_injection_detected"
    ) in out
    assert "approval_blocked: tiergate_blocked=True isError=True" in out
    assert "audit_jsonl: 0o600" in out
    assert "tool_quarantine" in out
    assert "demo-proxy-secret-999" not in out


@pytest.mark.e2e
@pytest.mark.parametrize("attr_name", ["is_error", "isError"])
def test_mcp_proxy_quickstart_supports_is_error_and_isError_shapes(attr_name: str) -> None:
    clean_env = {key: value for key, value in os.environ.items() if not key.endswith("_API_KEY")}
    clean_env["PYTHONHASHSEED"] = "1"
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-c", _MCP_RESULT_SHAPE_RUNNER, attr_name, str(MCP_PROXY_EXAMPLE)],
        cwd=REPO_ROOT,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
        timeout=_SUBPROCESS_TIMEOUT_SECONDS,
    )
    _assert_clean_output(proc)
    assert "approval_blocked: tiergate_blocked=True isError=True" in proc.stdout
    assert (
        "quarantine_block: tiergate_response_blocked=True upstream_executed=True "
        "reason=prompt_injection_detected"
    ) in proc.stdout
    assert "demo-proxy-secret-999" not in proc.stdout


@pytest.mark.e2e
def test_v070_onboarding_mcp_quickstart_runs_offline_core_only() -> None:
    for required in (V070_EXAMPLE, V070_TOOLS_EXPORT, V070_POLICY, V070_CASES):
        assert required.is_file(), f"Missing v0.7.0 quickstart artifact: {required}"
    before = _snapshot_repo_entries()

    proc = _run_quickstart_offline(V070_EXAMPLE)
    _assert_clean_output(proc)
    assert _snapshot_repo_entries() == before

    out = proc.stdout
    assert "TierGate v0.7.0 Onboarding CLI & MCP Completeness Quickstart" in out
    assert "init_offline: exit=0 degraded_tool=send_email_alert validate_exit=0 valid=True" in out
    assert "live_init: mode=core_only_fallback exit=2 scaffold_valid=True" in out
    assert "validate: valid=True tools=3 resources=True prompts=2" in out
    assert "test: exit=0 passed=8/8 (tool, resource, prompt)" in out
    assert "proxy_tools: ['lookup_order', 'issue_refund']" in out
    assert "proxy_resources: listed=['file:///workspace/docs/guide.md'" in out
    assert "templates=0 quarantined=True meta_cleared=True" in out
    assert "proxy_prompts: listed=['summarize_incident'] quarantined=True" in out
    assert (
        "elicitation_2026_07_28: round1=input_required token_prefix=tg1 "
        "round2_ok=True replay=confirmation_mismatch upstream_calls=1"
    ) in out
    assert "audit_jsonl: 0o600" in out
    assert "surface_prefixes=resource+prompt" in out
    assert "demo-v070-secret-999" not in out


@pytest.mark.e2e
@pytest.mark.parametrize("attr_name", ["is_error", "isError"])
def test_v070_quickstart_supports_is_error_and_isError_shapes(attr_name: str) -> None:
    clean_env = {key: value for key, value in os.environ.items() if not key.endswith("_API_KEY")}
    clean_env["PYTHONHASHSEED"] = "1"
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-c", _MCP_RESULT_SHAPE_RUNNER, attr_name, str(V070_EXAMPLE)],
        cwd=REPO_ROOT,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
        timeout=_SUBPROCESS_TIMEOUT_SECONDS,
    )
    _assert_clean_output(proc)
    assert "test: exit=0 passed=8/8 (tool, resource, prompt)" in proc.stdout
    assert (
        "elicitation_2026_07_28: round1=input_required token_prefix=tg1 "
        "round2_ok=True replay=confirmation_mismatch upstream_calls=1"
    ) in proc.stdout
    assert "demo-v070-secret-999" not in proc.stdout
