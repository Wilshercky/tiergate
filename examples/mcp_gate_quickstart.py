#!/usr/bin/env python3
"""Offline core-only in-process TiergateMcpGate server & client quickstart.

Runs with zero optional extras, zero network calls, and lightweight stdlib duck-typed
MCP server/client objects.

Independent cross-boundary contract (1 / 1 / 2 / 0, same-boundary rewrap using same gate = 1):
- `wrap_server(server)` alone enforces at the server trust boundary (1 evaluation).
- `wrap_client_session(session)` alone enforces at the client trust boundary (1 evaluation).
- Wrapping both enforces independently at both boundaries (2 evaluations on client allow;
  0 server evaluations when the client blocks before forwarding).
- Same-boundary rewrapping using the same gate instance (`wrap_server` twice or
  `wrap_client_session` twice) is idempotent (1); distinct gate instances intentionally stack.

Real MCP SDK wiring (`pip install "tiergate[mcp]"`):
    from tiergate.adapters.mcp import TiergateMcpGate

    gate = TiergateMcpGate(policy, require_mcp_sdk=True)
    gate.wrap_server(fastmcp_or_lowlevel_server)
    gated_session = gate.wrap_client_session(mcp_client_session)
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Any

from tiergate.adapters.mcp import TiergateMcpGate
from tiergate.audit import InMemoryAuditSink
from tiergate.guard import loads_tool_policy

_DEMO_KEY_SENTINEL = "demo-mcp-secret-999"

POLICY_JSON = """
{
  "schema_version": 1,
  "rules": {
    "lookup_order": {
      "verdict": "allow",
      "args": {"order_id": {"type": "str", "pattern": "^ORD-[0-9]{4}$"}}
    },
    "issue_refund": {
      "verdict": "require_approval",
      "args": {
        "order_id": {"type": "str", "min_length": 4},
        "api_key": {"type": "str", "min_length": 4}
      }
    },
    "drop_database": {"verdict": "deny", "args": {}}
  }
}
"""


@dataclass(frozen=True)
class _ToolDesc:
    name: str


@dataclass(frozen=True)
class _ListToolsResult:
    tools: list[_ToolDesc]


class _DuckMcpServer:
    """Minimal async MCP server stub (swap for FastMCP / MCPServer / mcp.server.Server)."""

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        return {"tool": name, "arguments": dict(arguments or {}), "ok": True}


class _DuckClientSession:
    """Minimal async MCP ClientSession stub delegating to an in-process server."""

    def __init__(self, server: _DuckMcpServer) -> None:
        self._server = server

    async def list_tools(self) -> _ListToolsResult:
        names = ["lookup_order", "issue_refund", "drop_database", "undeclared_admin"]
        return _ListToolsResult(tools=[_ToolDesc(name=n) for n in names])

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        return await self._server.call_tool(name, arguments)


async def _run_demo() -> None:
    policy = loads_tool_policy(POLICY_JSON)
    sink = InMemoryAuditSink()

    # Core ~10-line flow: wrap server + client session, filter list_tools, redact blocked calls.
    gate = TiergateMcpGate(policy, audit_sink=sink)
    server = gate.wrap_server(_DuckMcpServer())
    allowed = await server.call_tool("lookup_order", {"order_id": "ORD-1001"})
    server_only_evals = len(sink.events)

    client_sink = InMemoryAuditSink()
    client_gate = TiergateMcpGate(policy, audit_sink=client_sink)
    client = client_gate.wrap_client_session(_DuckClientSession(_DuckMcpServer()))
    listed = [t.name for t in (await client.list_tools()).tools]
    blocked = await client.call_tool(
        "issue_refund", {"order_id": "ORD-1001", "api_key": _DEMO_KEY_SENTINEL}
    )
    client_only_evals = len(client_sink.events)

    payload = json.loads(blocked.content[0].text)
    is_error = getattr(blocked, "is_error", getattr(blocked, "isError", False))
    if is_error is not True or not payload.get("tiergate_blocked"):
        raise RuntimeError("Expected redacted CallToolResult(isError=True)")
    if _DEMO_KEY_SENTINEL in blocked.content[0].text:
        raise RuntimeError("Secret leaked into blocked CallToolResult")

    # Verify independent cross-boundary counts (2 on both-allow, 0 server on client-block, 1 rewrap)
    both_sink = InMemoryAuditSink()
    srv_sink = InMemoryAuditSink()
    srv_gate = TiergateMcpGate(policy, audit_sink=srv_sink)
    cli_gate = TiergateMcpGate(policy, audit_sink=both_sink)
    wrapped_srv = srv_gate.wrap_server(srv_gate.wrap_server(_DuckMcpServer()))
    wrapped_cli = cli_gate.wrap_client_session(_DuckClientSession(wrapped_srv))

    await wrapped_cli.call_tool("lookup_order", {"order_id": "ORD-1001"})
    both_allow = len(both_sink.events) + len(srv_sink.events)
    srv_before_block = len(srv_sink.events)
    await wrapped_cli.call_tool("drop_database", {})
    both_block_server = len(srv_sink.events) - srv_before_block

    rewrap_sink = InMemoryAuditSink()
    rw_gate = TiergateMcpGate(policy, audit_sink=rewrap_sink)
    rw_srv = rw_gate.wrap_server(rw_gate.wrap_server(_DuckMcpServer()))
    await rw_srv.call_tool("lookup_order", {"order_id": "ORD-1001"})
    rewrap_evals = len(rewrap_sink.events)

    print("TierGate TiergateMcpGate Quickstart")
    print(f"listed_tools: {listed}")
    print(f"server_allow: lookup_order -> {allowed}")
    print(f"blocked_isError: {is_error} reason={payload['reason_code']}")
    print(f"blocked_readback: {payload['readback_summary']}")
    print(
        f"cross_boundary: server={server_only_evals} client={client_only_evals} "
        f"both_allow={both_allow} both_block_server={both_block_server} rewrap={rewrap_evals}"
    )


def main() -> int:
    asyncio.run(asyncio.wait_for(_run_demo(), timeout=5.0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
