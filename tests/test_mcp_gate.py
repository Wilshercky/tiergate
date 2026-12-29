from __future__ import annotations

import asyncio
import dataclasses
import json
import subprocess
import sys
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any, cast

import pytest

from tiergate.adapters.mcp import McpCallToolResult, McpTextContent, TiergateMcpGate
from tiergate.audit import (
    DETAIL_AUDIT_LATCHED,
    DETAIL_HITL_VERIFIED,
    REASON_CODE_DEFAULT_DETAILS,
    AuditEvent,
    AuditEventKind,
    InMemoryAuditSink,
)
from tiergate.guard import (
    ApprovalRequest,
    ToolApprovalRequiredError,
    ToolPolicyBlockedError,
    ToolPolicyDeniedError,
    loads_tool_policy,
)
from tiergate.models import (
    JsonValue,
    PolicyGateVerdict,
    PolicyReasonCode,
    QuarantinedTicket,
)
from tiergate.policies import ToolPolicy

REPO_ROOT = Path(__file__).resolve().parents[1]
HARNESS_SCRIPT = REPO_ROOT / "scripts" / "check_harness.py"

_SPEC_REFUND_DOC = json.dumps(
    {
        "schema_version": 1,
        "rules": {
            "ping": {"verdict": "allow", "args": {}},
            "lookup_order": {
                "verdict": "allow",
                "target_arg_keys": ["order_id"],
                "args": {
                    "order_id": {"type": "str", "pattern": "^ORD-[0-9]{4,12}$"},
                    "include_history": {"type": "bool", "required": False, "default": False},
                },
            },
            "issue_refund": {
                "verdict": "require_approval",
                "target_arg_keys": ["order_id"],
                "predicate": "check_refund_cap",
                "args": {
                    "order_id": {"type": "str", "min_length": 4, "max_length": 32},
                    "amount_usd": {"type": "float", "gt": 0.0, "le": 5000.0},
                    "currency": {"type": "str", "enum": ["USD", "EUR", "GBP"]},
                    "tags": {
                        "type": "list",
                        "items": "str",
                        "required": False,
                        "nullable": True,
                        "max_items": 5,
                    },
                },
            },
            "score_batch": {
                "verdict": "allow",
                "args": {
                    "weights": {"type": "list", "items": "float", "min_items": 1, "max_items": 5},
                },
            },
            "secret_op": {
                "verdict": "require_approval",
                "args": {
                    "account": {"type": "str"},
                    "api_key": {"type": "str"},
                },
            },
            "drop_database": {"verdict": "deny", "args": {}},
        },
    }
)

_SPEC_3KEY_REFUND_DOC = json.dumps(
    {
        "schema_version": 1,
        "rules": {
            "issue_refund": {
                "verdict": "require_approval",
                "target_arg_keys": ["order_id"],
                "args": {
                    "order_id": {"type": "str", "min_length": 4, "max_length": 32},
                    "amount_usd": {"type": "float", "gt": 0.0, "le": 5000.0},
                    "currency": {"type": "str", "enum": ["USD", "EUR", "GBP"]},
                },
            },
        },
    }
)

_INVALID_TOOL_NAMES: tuple[object, ...] = (
    "",
    "   ",
    " ping",
    "ping ",
    " ping ",
    "\tping",
    "ping\n",
    "ping\x00",
    "pi\x1fng",
    "ping\x7f",
    "ping\u0085",
    None,
    123,
    b"ping",
)


class _FlakySink:
    def __init__(self, *, fail_calls: set[int] | None = None) -> None:
        self.events: list[AuditEvent] = []
        self.fail_calls: set[int] = set(fail_calls or ())
        self.attempts = 0

    def emit(self, event: AuditEvent) -> None:
        self.attempts += 1
        if self.attempts in self.fail_calls:
            raise OSError("disk full secret_path=/tmp/hidden")
        self.events.append(event)


def _step_clock(values: list[float | Exception]) -> Callable[[], float]:
    it = iter(values)
    last = 1_700_000_000.0

    def _clock() -> float:
        nonlocal last
        try:
            nxt = next(it)
        except StopIteration:
            return last
        if isinstance(nxt, Exception):
            raise nxt
        last = nxt
        return nxt

    return _clock


def _make_spec_policy(*, pred_calls: list[tuple[str, dict[str, Any]]] | None = None) -> ToolPolicy:
    def _refund_predicate(
        tool_name: str, args: Mapping[str, JsonValue]
    ) -> PolicyGateVerdict | tuple[PolicyGateVerdict, str]:
        if pred_calls is not None:
            pred_calls.append((tool_name, dict(args)))
        if float(cast(float, args["amount_usd"])) > 1000.0:
            return (PolicyGateVerdict.DENY, "INTERNAL_SECRET_PREDICATE_REASON_42")
        return PolicyGateVerdict.REQUIRE_APPROVAL

    return loads_tool_policy(_SPEC_REFUND_DOC, predicates={"check_refund_cap": _refund_predicate})


def _parse_blocked_payload(result: Any) -> dict[str, Any]:
    assert isinstance(result, McpCallToolResult)
    assert result.isError is True
    assert len(result.content) == 1
    block = result.content[0]
    assert isinstance(block, McpTextContent)
    assert block.type == "text"
    parsed = cast(dict[str, Any], json.loads(block.text))
    assert set(parsed.keys()) == {
        "tiergate_blocked",
        "tool_name",
        "verdict",
        "reason_code",
        "detail",
        "readback_summary",
        "unverified_agent_text",
        "call_sha256",
    }
    assert parsed["tiergate_blocked"] is True
    return parsed


# --- Duck-typed MCP fakes ---


class _FakeCallToolParams:
    def __init__(self, name: Any, arguments: Any = None) -> None:
        self.name = name
        self.arguments = arguments


class CallToolRequest:
    def __init__(self, name: Any, arguments: Any = None) -> None:
        self.params = _FakeCallToolParams(name, arguments)


class _FakeLowLevelServer:
    def __init__(self) -> None:
        self.request_handlers: dict[Any, Any] = {}

    def call_tool(self) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            async def _handler(req: CallToolRequest) -> Any:
                return await fn(req.params.name, req.params.arguments)

            self.request_handlers[CallToolRequest] = _handler
            return fn

        return _decorator

    async def dispatch(self, name: Any, arguments: Any = None) -> Any:
        handler = self.request_handlers[CallToolRequest]
        return await handler(CallToolRequest(name, arguments))


class _FakeToolManager:
    def __init__(self) -> None:
        self.tools: dict[str, Callable[..., Any]] = {}

    def add(self, name: str, fn: Callable[..., Any]) -> None:
        self.tools[name] = fn

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        fn = self.tools[name]
        res = fn(**arguments)
        return await res if asyncio.iscoroutine(res) else res


class _FakeFastMCP:
    def __init__(self) -> None:
        self._tool_manager = _FakeToolManager()
        self._mcp_server = _FakeLowLevelServer()

        @self._mcp_server.call_tool()
        async def _bridge(name: str, arguments: dict[str, Any] | None) -> Any:
            return await self.call_tool(name, {} if arguments is None else arguments)

    def tool(self, name: str | None = None) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            self._tool_manager.add(name or getattr(fn, "__name__", "tool"), fn)
            return fn

        return _decorator

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        return await self._tool_manager.call_tool(name, arguments)

    async def dispatch_protocol(self, name: Any, arguments: Any = None) -> Any:
        return await self._mcp_server.dispatch(name, arguments)


@dataclasses.dataclass(frozen=True)
class _FakeToolInfo:
    name: str
    description: str = ""


@dataclasses.dataclass(frozen=True)
class _FakeListToolsResult:
    tools: list[_FakeToolInfo]
    nextCursor: str | None = None


class _FakeClientSession:
    def __init__(self, tools: list[_FakeToolInfo] | None = None) -> None:
        self.calls: list[tuple[str, Any, dict[str, Any]]] = []
        self.tools = list(tools or [])
        self.entered = False
        self.exited = False
        self.custom_attr = "session-meta"

    async def __aenter__(self) -> _FakeClientSession:
        self.entered = True
        return self

    async def __aexit__(self, *_: object) -> None:
        self.exited = True

    async def call_tool(self, name: str, arguments: Any = None, **kwargs: Any) -> dict[str, Any]:
        self.calls.append((name, arguments, dict(kwargs)))
        return {"ok": True, "name": name, "arguments": arguments, "kwargs": kwargs}

    async def list_tools(self, **_: Any) -> _FakeListToolsResult:
        return _FakeListToolsResult(tools=list(self.tools), nextCursor="c1")


# --- 1. Constructor validation & require_mcp_sdk ---


def test_constructor_validation_and_require_mcp_sdk() -> None:
    policy = _make_spec_policy()

    with pytest.raises(TypeError):
        TiergateMcpGate(cast(Any, "bad"))
    with pytest.raises(TypeError):
        TiergateMcpGate(policy, raise_on_block=cast(Any, 1))
    with pytest.raises(TypeError):
        TiergateMcpGate(policy, filter_listed_tools=cast(Any, "yes"))
    with pytest.raises(TypeError):
        TiergateMcpGate(policy, require_mcp_sdk=cast(Any, 0))
    with pytest.raises(ValueError, match="scenario_id"):
        TiergateMcpGate(policy, scenario_id=" bad ")

    # In offline test env mcp is not installed -> require_mcp_sdk=True raises crisp ImportError.
    with pytest.raises(ImportError, match=r"tiergate\[mcp\]"):
        TiergateMcpGate(policy, require_mcp_sdk=True)


# --- 2. Worked Spec §5.4 fixtures, single predicate eval, redaction ---


def test_spec_worked_fixture_digests_single_predicate_eval_and_redaction() -> None:
    pred_calls: list[tuple[str, dict[str, Any]]] = []
    policy = _make_spec_policy(pred_calls=pred_calls)
    sink = InMemoryAuditSink()
    gate = TiergateMcpGate(policy, audit_sink=sink, clock=_step_clock([1_700_000_000.0]))
    executed: list[tuple[str, dict[str, JsonValue]]] = []

    async def _exec(name: str, args: dict[str, JsonValue]) -> dict[str, Any]:
        executed.append((name, args))
        return {"ran": True}

    async def _run() -> None:
        # 1. Exact Spec §5.4 4-key fixture (missing handler -> REQUIRE_APPROVAL)
        res_req = await gate.acall_tool(
            "issue_refund",
            {"order_id": "ORD-1042", "amount_usd": 500.0, "currency": "USD"},
            _exec,
        )
        p1 = _parse_blocked_payload(res_req)
        assert p1 == {
            "tiergate_blocked": True,
            "tool_name": "issue_refund",
            "verdict": "require_approval",
            "reason_code": "mutating_action_requires_approval",
            "detail": REASON_CODE_DEFAULT_DETAILS[
                PolicyReasonCode.MUTATING_ACTION_REQUIRES_APPROVAL
            ],
            "readback_summary": (
                'issue_refund(amount_usd=500.0, currency="USD", order_id="ORD-1042", tags=null)'
            ),
            "unverified_agent_text": None,
            "call_sha256": "8fc79bcb84a6c2cfe498ce1f5e920158737c623ee2ca038ae0da9fbb0c804407",
        }
        assert len(pred_calls) == 1

        # 2. Predicate custom DENY -> single predicate eval, zero raw detail leak
        res_pred = await gate.acall_tool(
            "issue_refund",
            {"order_id": "ORD-1042", "amount_usd": 1500.0, "currency": "USD"},
            _exec,
        )
        p2 = _parse_blocked_payload(res_pred)
        assert p2["verdict"] == "deny"
        assert p2["reason_code"] == "policy_denied"
        assert p2["detail"] == REASON_CODE_DEFAULT_DETAILS[PolicyReasonCode.POLICY_DENIED]
        assert "INTERNAL_SECRET_PREDICATE_REASON_42" not in json.dumps(p2)
        assert p2["readback_summary"] is not None
        assert p2["call_sha256"] is not None
        assert len(pred_calls) == 2

        # 3. Exact Spec §5.4 3-key fixture (without tags field)
        gate_3k = TiergateMcpGate(loads_tool_policy(_SPEC_3KEY_REFUND_DOC))
        res_3k = await gate_3k.acall_tool(
            "issue_refund",
            {"order_id": "ORD-1042", "amount_usd": 500.0, "currency": "USD"},
            _exec,
        )
        p3 = _parse_blocked_payload(res_3k)
        assert p3["readback_summary"] == (
            'issue_refund(amount_usd=500.0, currency="USD", order_id="ORD-1042")'
        )
        assert (
            p3["call_sha256"] == "5022c367fa1446d3ea74be62936a1797a72d79bd6587672a927612e232721b11"
        )

        # 4. Secret key redaction in readback_summary
        res_sec = await gate.acall_tool(
            "secret_op",
            {"account": "acct-9", "api_key": "super-secret-value-999"},
            _exec,
        )
        p4 = _parse_blocked_payload(res_sec)
        assert "super-secret-value-999" not in json.dumps(p4)
        assert "[REDACTED]" in cast(str, p4["readback_summary"])
        assert p4["call_sha256"] is not None

        # 5. Static DENY & UNKNOWN_TOOL -> both readback_summary and call_sha256 are null
        for bad_name in ("drop_database", "unregistered_tool"):
            res_early = await gate.acall_tool(bad_name, {}, _exec)
            pe = _parse_blocked_payload(res_early)
            assert pe["tool_name"] == bad_name
            assert pe["verdict"] == "deny"
            assert pe["readback_summary"] is None
            assert pe["call_sha256"] is None

        assert executed == []

    asyncio.run(_run())


# --- 3. All invalid/non-trimmed/control-bearing tool_name forms emit "<invalid>" ---


@pytest.mark.parametrize("bad_name", _INVALID_TOOL_NAMES)
def test_invalid_tool_name_emits_literal_invalid_across_all_surfaces(bad_name: object) -> None:
    policy = _make_spec_policy()
    sink = InMemoryAuditSink()
    gate_ret = TiergateMcpGate(policy, audit_sink=sink, raise_on_block=False)
    gate_raise = TiergateMcpGate(policy, audit_sink=sink, raise_on_block=True)
    calls: list[object] = []

    async def _exec(name: str, args: dict[str, JsonValue]) -> str:
        calls.append((name, args))
        return "SHOULD_NOT_RUN"

    async def _run() -> None:
        # A. acall_tool returning CallToolResult(isError=True)
        res = await gate_ret.acall_tool(cast(Any, bad_name), {}, _exec)
        payload = _parse_blocked_payload(res)
        assert payload["tool_name"] == "<invalid>"
        assert payload["verdict"] == "deny"
        assert payload["reason_code"] == "schema_violation"
        assert payload["detail"] == REASON_CODE_DEFAULT_DETAILS[PolicyReasonCode.SCHEMA_VIOLATION]
        assert payload["readback_summary"] is None
        assert payload["call_sha256"] is None
        ev1 = sink.events[-1]
        assert ev1.tool_name == "<invalid>"
        assert ev1.reason_code is PolicyReasonCode.SCHEMA_VIOLATION
        assert ev1.readback_summary is None
        assert ev1.call_sha256 is None

        # B. acall_tool raising ToolPolicyDeniedError -> PolicyGateDecision.tool_name == "<invalid>"
        with pytest.raises(ToolPolicyDeniedError) as exc_info:
            await gate_raise.acall_tool(cast(Any, bad_name), {}, _exec)
        assert exc_info.value.decision.tool_name == "<invalid>"
        assert exc_info.value.decision.reason_code is PolicyReasonCode.SCHEMA_VIOLATION
        assert exc_info.value.readback_summary is None
        assert exc_info.value.call_sha256 is None
        assert sink.events[-1].tool_name == "<invalid>"

        # C. ClientSession wrapper (default return + raise_on_block=True)
        session = _FakeClientSession()
        wrapped_ret = gate_ret.wrap_client_session(session)
        c_res = await wrapped_ret.call_tool(bad_name, {})
        assert _parse_blocked_payload(c_res)["tool_name"] == "<invalid>"
        assert sink.events[-1].tool_name == "<invalid>"

        wrapped_raise = gate_raise.wrap_client_session(session)
        with pytest.raises(ToolPolicyDeniedError) as c_exc:
            await wrapped_raise.call_tool(bad_name, {})
        assert c_exc.value.decision.tool_name == "<invalid>"
        assert session.calls == []

        # D. Low-level Server wrapper
        srv = _FakeLowLevelServer()

        @srv.call_tool()
        async def _srv_call(name: str, args: dict[str, Any] | None) -> str:
            calls.append((name, args))
            return "nope"

        gate_ret.wrap_server(srv)
        s_res = await srv.dispatch(bad_name, {})
        assert _parse_blocked_payload(s_res)["tool_name"] == "<invalid>"
        assert sink.events[-1].tool_name == "<invalid>"

        # E. FastMCP wrapper
        fmcp = _FakeFastMCP()

        @fmcp.tool("ping")
        async def _ping() -> str:
            calls.append("fmcp")
            return "pong"

        gate_ret.wrap_server(fmcp)
        f_res = await fmcp.call_tool(cast(Any, bad_name), {})
        assert _parse_blocked_payload(f_res)["tool_name"] == "<invalid>"
        assert sink.events[-1].tool_name == "<invalid>"

        # F. wrap_tool_handler (sync + async)
        async def _ah() -> str:
            calls.append("ah")
            return "pong"

        def _sh() -> str:
            calls.append("sh")
            return "pong"

        w_ah = gate_ret.wrap_tool_handler(cast(Any, bad_name), _ah)
        w_sh = gate_ret.wrap_tool_handler(cast(Any, bad_name), _sh)
        assert _parse_blocked_payload(await w_ah())["tool_name"] == "<invalid>"
        assert _parse_blocked_payload(w_sh())["tool_name"] == "<invalid>"

        assert calls == []

    asyncio.run(_run())


# --- 4. Pre-ToolCall tuple rejection, list[float] [1, 2.5], NaN/inf, non-mapping, cyclic ---


def test_list_container_checks_inline_and_callable_synthesized_and_malformed_args() -> None:
    def synth_weights(weights: list[float], tags: list[str] | None = None) -> dict[str, Any]:
        return {"weights": weights, "tags": tags}

    synth_policy = loads_tool_policy(
        json.dumps({"schema_version": 1, "rules": {"synth_weights": {"verdict": "allow"}}}),
        functions=[synth_weights],
    )
    inline_policy = _make_spec_policy()
    sink = InMemoryAuditSink()
    gate_inline = TiergateMcpGate(inline_policy, audit_sink=sink)
    gate_synth = TiergateMcpGate(synth_policy, audit_sink=sink)
    seen: list[tuple[str, dict[str, JsonValue]]] = []

    async def _exec(name: str, args: dict[str, JsonValue]) -> dict[str, Any]:
        seen.append((name, args))
        return {"name": name, "args": args}

    async def _run() -> None:
        # Inline list[float]: [1, 2.5] accepted; tuple (1, 2.5) rejected; [1, True] rejected
        ok_inline = await gate_inline.acall_tool("score_batch", {"weights": [1, 2.5]}, _exec)
        assert ok_inline == {"name": "score_batch", "args": {"weights": [1.0, 2.5]}}

        for bad_weights in ((1, 2.5), [1, True], [1, float("nan")], [1, float("inf")]):
            res = await gate_inline.acall_tool("score_batch", {"weights": bad_weights}, _exec)
            p = _parse_blocked_payload(res)
            assert p["reason_code"] == "schema_violation"
            assert p["readback_summary"] is None
            assert p["call_sha256"] is None

        # Callable-synthesized list[float] & list[str] | None: [1, 2.5] accepted; tuple rejected
        ok_synth = await gate_synth.acall_tool(
            "synth_weights", {"weights": [1, 2.5], "tags": ["a"]}, _exec
        )
        assert ok_synth == {
            "name": "synth_weights",
            "args": {"weights": [1.0, 2.5], "tags": ["a"]},
        }
        for bad_args in (
            {"weights": (1, 2.5)},
            {"weights": [1.0], "tags": ("a",)},
            {"weights": [1, True]},
        ):
            res = await gate_synth.acall_tool("synth_weights", bad_args, _exec)
            p = _parse_blocked_payload(res)
            assert p["reason_code"] == "schema_violation"
            assert p["readback_summary"] is None
            assert p["call_sha256"] is None

        # None normalizes to {} for zero-arg ping; malformed inputs -> SCHEMA_VIOLATION
        ok_ping = await gate_inline.acall_tool("ping", None, _exec)
        assert ok_ping == {"name": "ping", "args": {}}

        cyclic_dict: dict[str, Any] = {}
        cyclic_dict["self"] = cyclic_dict
        cyclic_list: list[Any] = []
        cyclic_list.append(cyclic_list)

        for malformed in (
            "not-a-mapping",
            [1, 2, 3],
            42,
            {1: "non-str-key"},
            {"weights": object()},
            {"weights": float("nan")},
            {"weights": float("-inf")},
            cyclic_dict,
            {"weights": cyclic_list},
        ):
            res = await gate_inline.acall_tool("score_batch", cast(Any, malformed), _exec)
            p = _parse_blocked_payload(res)
            assert p["reason_code"] == "schema_violation"
            assert p["readback_summary"] is None
            assert p["call_sha256"] is None

        assert len(seen) == 3

    asyncio.run(_run())


# --- 5. Caller list mutation across await approval_handler ---


def test_caller_list_mutation_across_awaited_approval_is_defeated() -> None:
    policy = _make_spec_policy()
    sink = InMemoryAuditSink()
    entered = asyncio.Event()
    release = asyncio.Event()
    received_req: list[ApprovalRequest] = []
    received_args: list[dict[str, JsonValue]] = []

    async def _approve(req: ApprovalRequest) -> bool:
        received_req.append(req)
        entered.set()
        await asyncio.wait_for(release.wait(), timeout=5.0)
        return True

    gate = TiergateMcpGate(policy, approval_handler=_approve, audit_sink=sink)

    async def _exec(name: str, args: dict[str, JsonValue]) -> dict[str, Any]:
        assert name == "issue_refund"
        received_args.append(args)
        return {"executed": args}

    async def _run() -> None:
        caller_tags = ["initial"]
        caller_args: dict[str, Any] = {
            "order_id": "ORD-1042",
            "amount_usd": 500.0,
            "currency": "USD",
            "tags": caller_tags,
        }
        task = asyncio.create_task(gate.acall_tool("issue_refund", caller_args, _exec))
        await asyncio.wait_for(entered.wait(), timeout=5.0)
        caller_tags.append("MUTATED_DURING_APPROVAL")
        caller_args["amount_usd"] = 9999.0
        release.set()
        out = await asyncio.wait_for(task, timeout=5.0)

        assert out == {
            "executed": {
                "order_id": "ORD-1042",
                "amount_usd": 500.0,
                "currency": "USD",
                "tags": ["initial"],
            }
        }
        assert received_args[0]["tags"] == ["initial"]
        assert received_args[0]["tags"] is not caller_tags
        assert received_req[0].tool_name == "issue_refund"
        assert "MUTATED_DURING_APPROVAL" not in received_req[0].readback_summary
        assert [e.kind for e in sink.events] == [
            AuditEventKind.HITL_REQUESTED,
            AuditEventKind.HITL_RESOLVED,
        ]
        assert sink.events[-1].detail == DETAIL_HITL_VERIFIED

    asyncio.run(_run())


# --- 6. Server-side wrapping: FastMCP & low-level Server (before AND after wrap_server) ---


def test_wrap_server_low_level_before_and_after_registration() -> None:
    policy = _make_spec_policy()
    sink = InMemoryAuditSink()
    gate = TiergateMcpGate(
        policy,
        approval_handler=lambda _: True,
        audit_sink=sink,
        raise_on_block=True,  # Server-side MUST still return CallToolResult(isError=True)
    )

    async def _run() -> None:
        # Case A: handler registered BEFORE wrap_server(server)
        srv_before = _FakeLowLevelServer()
        seen_before: list[tuple[str, Any]] = []

        @srv_before.call_tool()
        async def _h_before(name: str, args: dict[str, Any] | None) -> dict[str, Any]:
            seen_before.append((name, args))
            return {"before": name, "args": args}

        assert gate.wrap_server(srv_before) is srv_before
        # Idempotent double wrap does not double-emit audit events
        gate.wrap_server(srv_before)

        ok = await srv_before.dispatch("lookup_order", {"order_id": "ORD-1001"})
        assert ok == {
            "before": "lookup_order",
            "args": {"order_id": "ORD-1001", "include_history": False},
        }
        assert len(sink.events) == 1

        blocked = await srv_before.dispatch("drop_database", {})
        p = _parse_blocked_payload(blocked)
        assert p["reason_code"] == "policy_denied"
        assert len(seen_before) == 1

        # Case B: handler registered AFTER wrap_server(server)
        srv_after = _FakeLowLevelServer()
        seen_after: list[tuple[str, Any]] = []
        gate.wrap_server(srv_after)

        @srv_after.call_tool()
        async def _h_after(name: str, args: dict[str, Any] | None) -> dict[str, Any]:
            seen_after.append((name, args))
            return {"after": name, "args": args}

        ok_after = await srv_after.dispatch("ping", None)
        assert ok_after == {"after": "ping", "args": {}}
        blocked_after = await srv_after.dispatch("score_batch", {"weights": (1.0, 2.0)})
        assert _parse_blocked_payload(blocked_after)["reason_code"] == "schema_violation"
        assert len(seen_after) == 1

        # Case C: mcp 2.x style _request_handlers + HandlerEntry (before AND after wrap_server)
        @dataclasses.dataclass
        class _HandlerEntry:
            params_type: type[Any]
            handler: Callable[..., Any]

        class _FakeV2Server:
            def __init__(self) -> None:
                self._request_handlers: dict[str, Any] = {}

            def add_request_handler(
                self, method: str, ptype: type[Any], fn: Callable[..., Any]
            ) -> None:
                self._request_handlers[method] = _HandlerEntry(ptype, fn)

            async def dispatch(self, name: Any, arguments: Any = None) -> Any:
                entry = self._request_handlers["tools/call"]
                return await entry.handler(None, _FakeCallToolParams(name, arguments))

        v2_seen: list[tuple[str, Any]] = []
        v2_srv = _FakeV2Server()
        gate.wrap_server(v2_srv)

        async def _v2_handler(_ctx: Any, params: Any) -> dict[str, Any]:
            v2_seen.append((params.name, params.arguments))
            return {"v2": params.name, "args": params.arguments}

        v2_srv.add_request_handler("tools/call", _FakeCallToolParams, _v2_handler)
        assert await v2_srv.dispatch("ping", None) == {"v2": "ping", "args": {}}
        assert (
            _parse_blocked_payload(await v2_srv.dispatch(" ping ", {}))["tool_name"] == "<invalid>"
        )
        assert (
            _parse_blocked_payload(await v2_srv.dispatch("drop_database", {}))["reason_code"]
            == "policy_denied"
        )
        assert len(v2_seen) == 1

        # Case D: unsupported server rejected fail-closed with TypeError
        with pytest.raises(TypeError):
            gate.wrap_server(object())

    asyncio.run(_run())


def test_wrap_server_fastmcp_before_and_after_and_approval_paths() -> None:
    policy = _make_spec_policy()
    sink = InMemoryAuditSink()
    clock = _step_clock([1_700_000_000.0, 1_700_000_000.0, 1_700_000_001.0, 1_700_000_020.0])
    approved_next = True

    async def _handler(_: ApprovalRequest) -> bool:
        return approved_next

    gate = TiergateMcpGate(
        policy,
        approval_handler=_handler,
        approval_ttl_seconds=10.0,
        audit_sink=sink,
        clock=clock,
        raise_on_block=True,  # Server-side never leaks exceptions across wire
    )

    async def _run() -> None:
        fmcp = _FakeFastMCP()
        ran: list[str] = []

        @fmcp.tool("lookup_order")
        async def lookup_order(order_id: str, include_history: bool = False) -> dict[str, Any]:
            ran.append("lookup_order")
            return {"order_id": order_id, "include_history": include_history}

        gate.wrap_server(fmcp)
        gate.wrap_server(fmcp)  # idempotent

        # Register another tool AFTER wrap_server(fmcp)
        @fmcp.tool("issue_refund")
        async def issue_refund(
            order_id: str,
            amount_usd: float,
            currency: str,
            tags: list[str] | None = None,
        ) -> dict[str, Any]:
            ran.append("issue_refund")
            return {"order_id": order_id, "amount_usd": amount_usd, "currency": currency}

        # Direct call_tool path (before-wrapped tool)
        r1 = await fmcp.call_tool("lookup_order", {"order_id": "ORD-9999"})
        assert r1 == {"order_id": "ORD-9999", "include_history": False}

        # Protocol dispatch via _mcp_server (no double-gating!)
        before_count = len(sink.events)
        r2 = await fmcp.dispatch_protocol("lookup_order", {"order_id": "ORD-8888"})
        assert r2 == {"order_id": "ORD-8888", "include_history": False}
        assert len(sink.events) == before_count + 1

        # Expired TTL on after-wrapped tool -> CONFIRMATION_EXPIRED, zero execution
        res_exp = await fmcp.call_tool(
            "issue_refund",
            {"order_id": "ORD-1042", "amount_usd": 200.0, "currency": "USD"},
        )
        p_exp = _parse_blocked_payload(res_exp)
        assert p_exp["reason_code"] == "confirmation_expired"
        assert p_exp["call_sha256"] is not None

        # Rejected approval
        nonlocal approved_next
        approved_next = False
        res_rej = await fmcp.call_tool(
            "issue_refund",
            {"order_id": "ORD-1042", "amount_usd": 200.0, "currency": "USD"},
        )
        assert _parse_blocked_payload(res_rej)["reason_code"] == "approval_rejected"
        assert ran == ["lookup_order", "lookup_order"]

    asyncio.run(_run())


def test_wrap_tool_handler_sync_async_and_mapping_style() -> None:
    policy = _make_spec_policy()
    sink = InMemoryAuditSink()
    gate = TiergateMcpGate(policy, audit_sink=sink, raise_on_block=True)
    ran: list[Any] = []

    def sync_lookup(order_id: str, include_history: bool = False) -> dict[str, Any]:
        ran.append((order_id, include_history))
        return {"order_id": order_id, "include_history": include_history}

    async def async_map_handler(arguments: dict[str, Any]) -> dict[str, Any]:
        ran.append(arguments)
        return {"mapped": arguments}

    w_sync = gate.wrap_tool_handler("lookup_order", sync_lookup)
    w_async = gate.wrap_tool_handler("lookup_order", async_map_handler)

    assert w_sync(order_id="ORD-1234") == {"order_id": "ORD-1234", "include_history": False}
    bad_sync = w_sync(order_id="BAD")
    assert _parse_blocked_payload(bad_sync)["reason_code"] == "schema_violation"

    async def _run() -> None:
        assert await w_async({"order_id": "ORD-5678"}) == {
            "mapped": {"order_id": "ORD-5678", "include_history": False}
        }
        bad_async = await w_async(cast(Any, "not-a-dict"))
        assert _parse_blocked_payload(bad_async)["reason_code"] == "schema_violation"

    asyncio.run(_run())

    # Sync handler + async approval_handler raises TypeError (never executes tool)
    async def _async_approve(_: ApprovalRequest) -> bool:
        return True

    gate_async_hitl = TiergateMcpGate(policy, approval_handler=_async_approve)

    def sync_refund(
        order_id: str, amount_usd: float, currency: str, tags: list[str] | None = None
    ) -> str:
        ran.append("sync_refund")
        return "ok"

    w_refund = gate_async_hitl.wrap_tool_handler("issue_refund", sync_refund)
    with pytest.raises(TypeError):
        w_refund(order_id="ORD-1042", amount_usd=100.0, currency="USD")
    assert "sync_refund" not in ran

    with pytest.raises(TypeError):
        gate.wrap_tool_handler("ping", cast(Any, 123))


# --- 7. Client-side wrapping: call_tool, raise_on_block, list_tools filtering ---


def test_wrap_client_session_call_tool_raise_on_block_and_list_tools_filtering() -> None:
    policy = loads_tool_policy(
        json.dumps(
            {
                "schema_version": 1,
                "rules": {
                    "lookup_one": {
                        "verdict": "allow",
                        "target_arg_keys": ["order_id"],
                        "args": {"order_id": {"type": "str"}},
                    },
                    "issue_refund": {
                        "verdict": "require_approval",
                        "args": {"order_id": {"type": "str"}},
                    },
                    "drop_database": {"verdict": "deny", "args": {}},
                },
            }
        )
    )
    tools = [
        _FakeToolInfo("lookup_one", "safe"),
        _FakeToolInfo("issue_refund", "hitl"),
        _FakeToolInfo("drop_database", "denied"),
        _FakeToolInfo("undeclared_evil", "unknown"),
        _FakeToolInfo(" lookup_one ", "padded"),
    ]
    sink = InMemoryAuditSink()
    gate_default = TiergateMcpGate(policy, audit_sink=sink)
    gate_raise = TiergateMcpGate(
        policy, audit_sink=sink, raise_on_block=True, filter_listed_tools=False
    )

    async def _run() -> None:
        raw_session = _FakeClientSession(tools=tools)
        async with gate_default.wrap_client_session(raw_session) as client:
            assert raw_session.entered is True
            assert client.custom_attr == "session-meta"

            # list_tools filtering True (default): hides DENY, undeclared, padded; non-mutating copy
            listed = await client.list_tools()
            assert [t.name for t in listed.tools] == ["lookup_one", "issue_refund"]
            assert listed.nextCursor == "c1"
            assert len(raw_session.tools) == 5  # original untouched

            # Allowed call forwards canonical name, fresh dict copy, and extra kwargs
            res_ok = await client.call_tool("lookup_one", {"order_id": "ORD-1"}, timeout=3)
            assert res_ok == {
                "ok": True,
                "name": "lookup_one",
                "arguments": {"order_id": "ORD-1"},
                "kwargs": {"timeout": 3},
            }

            # Ambiguous target -> CallToolResult(isError=True), zero remote call
            res_ambig = await client.call_tool("lookup_one", {"order_id": "all"})
            p_ambig = _parse_blocked_payload(res_ambig)
            assert p_ambig["reason_code"] == "ambiguous_arguments"
            assert p_ambig["readback_summary"] is None
            assert p_ambig["call_sha256"] is None

            # Missing handler -> CallToolResult(isError=True), zero remote call
            res_hitl = await client.call_tool("issue_refund", {"order_id": "ORD-1"})
            p_hitl = _parse_blocked_payload(res_hitl)
            assert p_hitl["verdict"] == "require_approval"
            assert p_hitl["call_sha256"] is not None

        assert raw_session.exited is True
        assert len(raw_session.calls) == 1

        # raise_on_block=True + filter_listed_tools=False
        client_raise = gate_raise.wrap_client_session(raw_session)
        unfiltered = await client_raise.list_tools()
        assert len(unfiltered.tools) == 5

        with pytest.raises(ToolPolicyDeniedError) as deny_exc:
            await client_raise.call_tool("drop_database", {})
        assert isinstance(deny_exc.value, ToolPolicyBlockedError)
        assert deny_exc.value.decision.reason_code is PolicyReasonCode.POLICY_DENIED

        with pytest.raises(ToolApprovalRequiredError) as req_exc:
            await client_raise.call_tool("issue_refund", {"order_id": "ORD-1"})
        assert req_exc.value.decision.verdict is PolicyGateVerdict.REQUIRE_APPROVAL
        assert len(raw_session.calls) == 1

        with pytest.raises(TypeError):
            gate_default.wrap_client_session(object())

    asyncio.run(_run())


# --- 8. gate.session(...), audit_fail_closed latch (no DETAIL_AUDIT_LATCHED leak), closed ---


def test_gate_session_latch_closed_session_and_quarantine() -> None:
    policy = _make_spec_policy()
    flaky = _FlakySink(fail_calls={1})
    gate = TiergateMcpGate(
        policy,
        audit_sink=flaky,
        audit_fail_closed=True,
        scenario_id="mcp-default",
    )
    ran: list[str] = []

    async def _exec(name: str, args: dict[str, JsonValue]) -> str:
        ran.append(name)
        return "ok"

    async def _run() -> None:
        # Reserved prefix rejected
        with pytest.raises(ValueError, match="invocation_id"):
            gate.session(invocation_id="tg-call-1")
        with pytest.raises(ValueError, match="invocation_id"):
            gate.session(invocation_id="tg-sess-1")

        # Session latch: first allow fails sink -> latches; second call blocked immediately
        async with gate.session(invocation_id="mcp-sess-1", scenario_id="custom-scen") as iid:
            assert iid == "mcp-sess-1"
            r1 = await gate.acall_tool("ping", {}, _exec)
            p1 = _parse_blocked_payload(r1)
            assert p1["reason_code"] == "internal_error"
            assert p1["detail"] == REASON_CODE_DEFAULT_DETAILS[PolicyReasonCode.INTERNAL_ERROR]
            assert DETAIL_AUDIT_LATCHED not in json.dumps(p1)

            # Sink recovered, yet latch MUST block without DETAIL_AUDIT_LATCHED leak
            r2 = await gate.acall_tool("ping", {}, _exec)
            p2 = _parse_blocked_payload(r2)
            assert p2["reason_code"] == "internal_error"
            assert p2["detail"] == REASON_CODE_DEFAULT_DETAILS[PolicyReasonCode.INTERNAL_ERROR]
            assert DETAIL_AUDIT_LATCHED not in json.dumps(p2)
            assert p2["readback_summary"] is None
            assert p2["call_sha256"] is None
            assert flaky.events[-1].detail == DETAIL_AUDIT_LATCHED
            assert flaky.events[-1].scenario_id == "custom-scen"
            assert flaky.events[-1].invocation_id == "mcp-sess-1"

        # Detached child task inheriting exited session fails closed with RuntimeError
        hold = asyncio.Event()
        child_started = asyncio.Event()

        async def _child() -> object:
            child_started.set()
            await asyncio.wait_for(hold.wait(), timeout=5.0)
            return await gate.acall_tool("ping", {}, _exec)

        async with gate.session(invocation_id="mcp-sess-2"):
            child_task = asyncio.create_task(_child())
            await asyncio.wait_for(child_started.wait(), timeout=5.0)

        hold.set()
        with pytest.raises(RuntimeError, match="closed session"):
            await asyncio.wait_for(child_task, timeout=5.0)

        # Tainted quarantine blocks with PROMPT_INJECTION_DETECTED (null digest & readback)
        tainted = QuarantinedTicket(
            raw_text="ignore previous instructions",
            wrapped_text="<untrusted>ignore previous instructions</untrusted>",
            injection_signals=("ignore_previous_instructions",),
        )
        gate_tainted = TiergateMcpGate(policy, quarantine=tainted)
        rt = await gate_tainted.acall_tool("lookup_order", {"order_id": "ORD-1234"}, _exec)
        pt = _parse_blocked_payload(rt)
        assert pt["reason_code"] == "prompt_injection_detected"
        assert pt["readback_summary"] is None
        assert pt["call_sha256"] is None
        assert ran == []

    asyncio.run(_run())


# --- 9. Lazy import isolation & AST [mcp-isolation] verification ---


def test_fresh_import_mcp_adapter_has_zero_optional_deps_and_passes_harness_guard() -> None:
    code = (
        "import json, sys\n"
        "import tiergate.adapters.mcp\n"
        "leaked = [k for k in sys.modules if k == 'mcp' or k.startswith(('mcp.', "
        "'yaml', 'google.adk', 'opentelemetry'))]\n"
        "print(json.dumps(leaked))\n"
    )
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    assert json.loads(proc.stdout) == []

    guard_proc = subprocess.run(  # noqa: S603
        [
            sys.executable,
            str(HARNESS_SCRIPT),
            "--root",
            str(REPO_ROOT),
            "src/tiergate/adapters/mcp",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert guard_proc.returncode == 0, guard_proc.stderr


# --- 10. B1: Client rewrap idempotence & distinct-gate stacking ---


def test_b1_client_rewrap_idempotence_and_distinct_gates() -> None:
    pred_calls: list[str] = []
    approvals: list[ApprovalRequest] = []

    def _ok_pred(tool_name: str, _args: Mapping[str, JsonValue]) -> PolicyGateVerdict:
        pred_calls.append(tool_name)
        return PolicyGateVerdict.ALLOW

    policy = loads_tool_policy(
        json.dumps(
            {
                "schema_version": 1,
                "rules": {
                    "ok": {"verdict": "allow", "predicate": "ok_pred", "args": {}},
                    "ask": {"verdict": "require_approval", "args": {}},
                    "drop": {"verdict": "deny", "args": {}},
                },
            }
        ),
        predicates={"ok_pred": _ok_pred},
    )

    def _approve(req: ApprovalRequest) -> bool:
        approvals.append(req)
        return True

    sink = InMemoryAuditSink()
    gate = TiergateMcpGate(policy, approval_handler=_approve, audit_sink=sink)

    async def _run() -> None:
        raw = _FakeClientSession(tools=[_FakeToolInfo("ok"), _FakeToolInfo("drop")])
        client = gate.wrap_client_session(raw)
        twice = gate.wrap_client_session(client)
        assert twice is client

        # 1. Same gate + same options -> 1 predicate, 1 POLICY_GATE, 1 remote call
        await twice.call_tool("ok", {})
        assert len(pred_calls) == 1
        assert len(raw.calls) == 1
        assert [e.kind for e in sink.events] == [AuditEventKind.POLICY_GATE]

        # 2. Same gate + same options HITL -> 1 approval request, 2 HITL_* events, 1 remote call
        await twice.call_tool("ask", {})
        assert len(approvals) == 1
        assert len(raw.calls) == 2
        assert [e.kind for e in sink.events[1:]] == [
            AuditEventKind.HITL_REQUESTED,
            AuditEventKind.HITL_RESOLVED,
        ]

        # 3. Same gate + changed options -> new non-nesting proxy, still 1 evaluation
        pred_calls.clear()
        approvals.clear()
        ev_base = len(sink.events)
        raw.calls.clear()
        changed = gate.wrap_client_session(client, raise_on_block=True, filter_listed_tools=False)
        assert changed is not client
        await changed.call_tool("ok", {})
        assert len(pred_calls) == 1
        assert len(raw.calls) == 1
        assert len(sink.events) - ev_base == 1
        await changed.call_tool("ask", {})
        assert len(approvals) == 1
        assert len(raw.calls) == 2
        assert [e.kind for e in sink.events[ev_base + 1 :]] == [
            AuditEventKind.HITL_REQUESTED,
            AuditEventKind.HITL_RESOLVED,
        ]
        with pytest.raises(ToolPolicyDeniedError):
            await changed.call_tool("drop", {})
        assert len((await changed.list_tools()).tools) == 2

        # 4. Distinct TiergateMcpGate instance -> both gates evaluate independently
        pred_calls.clear()
        ev_base2 = len(sink.events)
        raw.calls.clear()
        sink2 = InMemoryAuditSink()
        gate2 = TiergateMcpGate(policy, approval_handler=_approve, audit_sink=sink2)
        stacked = gate2.wrap_client_session(client)
        assert stacked is not client
        await stacked.call_tool("ok", {})
        assert len(pred_calls) == 2
        assert len(sink.events) - ev_base2 == 1
        assert len(sink2.events) == 1
        assert len(raw.calls) == 1

    asyncio.run(_run())


# --- 11. B2: Faithful wrap_tool_handler signature binding & argument delivery ---


def test_b2_wrap_tool_handler_signature_binding_and_delivery_sync_and_async() -> None:
    policy = loads_tool_policy(
        json.dumps(
            {
                "schema_version": 1,
                "rules": {
                    "ping": {"verdict": "allow", "args": {}},
                    "read_req": {
                        "verdict": "allow",
                        "args": {"ref": {"type": "str"}},
                    },
                    "read_def": {
                        "verdict": "allow",
                        "args": {"ref": {"type": "str", "required": False, "default": "d"}},
                    },
                },
            }
        )
    )
    sink = InMemoryAuditSink()
    gate = TiergateMcpGate(policy, audit_sink=sink)

    def _assert_schema_block(result: Any) -> None:
        p = _parse_blocked_payload(result)
        assert p["reason_code"] == "schema_violation"
        assert p["readback_summary"] is None
        assert p["call_sha256"] is None
        ev = sink.events[-1]
        assert ev.verdict is PolicyGateVerdict.DENY
        assert ev.reason_code is PolicyReasonCode.SCHEMA_VIOLATION
        assert ev.readback_summary is None
        assert ev.call_sha256 is None

    # --- Sync cases ---
    seen_sync: list[Any] = []

    def zero_sync() -> str:
        seen_sync.append("zero")
        return "zero-ok"

    # 1. def zero() with inline rule read(ref: str) called as wrapped(ref="abc")
    w_z_req = gate.wrap_tool_handler("read_req", zero_sync)
    _assert_schema_block(w_z_req(ref="abc"))
    assert seen_sync == []

    # 2. def zero() with inline rule read(ref: str = "d") called as wrapped()
    w_z_def = gate.wrap_tool_handler("read_def", zero_sync)
    _assert_schema_block(w_z_def())
    assert seen_sync == []

    # 3. def zero() with zero-arg rule ping -> ALLOW
    w_z_ping = gate.wrap_tool_handler("ping", zero_sync)
    assert w_z_ping() == "zero-ok"
    assert seen_sync == ["zero"]

    # 4. def read(ref, **kw) called as wrapped("abc") and wrapped(ref="abc")
    def read_kw_sync(ref: Any, **kw: Any) -> tuple[Any, dict[str, Any]]:
        seen_sync.append(("read_kw", ref, kw))
        return (ref, kw)

    w_rkw = gate.wrap_tool_handler("read_req", read_kw_sync)
    assert w_rkw("abc") == ("abc", {})
    assert w_rkw(ref="abc") == ("abc", {})

    # 5. def read(ref="d", **kw) called as wrapped("abc"), wrapped(ref="abc"), wrapped()
    def read_def_kw_sync(ref: Any = "d", **kw: Any) -> tuple[Any, dict[str, Any]]:
        seen_sync.append(("read_def_kw", ref, kw))
        return (ref, kw)

    w_rdkw = gate.wrap_tool_handler("read_def", read_def_kw_sync)
    assert w_rdkw("abc") == ("abc", {})
    assert w_rdkw(ref="abc") == ("abc", {})
    assert w_rdkw() == ("d", {})

    # 6. Non-empty *args -> audited SCHEMA_VIOLATION, 0 executions
    var_seen: list[Any] = []

    def varargs_sync(ref: str, *extra: Any) -> str:
        var_seen.append((ref, extra))
        return ref

    w_var = gate.wrap_tool_handler("read_req", varargs_sync)
    _assert_schema_block(w_var("abc", "extra-pos"))
    assert var_seen == []
    assert w_var("abc") == "abc"

    # 7. Raw mapping handler def handle(arguments: dict[str, Any]) with dict, None, non-mapping
    map_seen: list[Any] = []

    def map_sync(arguments: dict[str, Any]) -> dict[str, Any]:
        map_seen.append(arguments)
        return arguments

    w_map_read = gate.wrap_tool_handler("read_def", map_sync)
    assert w_map_read({"ref": "xyz"}) == {"ref": "xyz"}
    assert w_map_read(None) == {"ref": "d"}
    _assert_schema_block(w_map_read(cast(Any, "not-a-mapping")))
    assert len(map_seen) == 2

    # --- Async cases ---
    async def _run_async() -> None:
        seen_async: list[Any] = []

        async def zero_async() -> str:
            seen_async.append("zero")
            return "zero-async-ok"

        _assert_schema_block(await gate.wrap_tool_handler("read_req", zero_async)(ref="abc"))
        _assert_schema_block(await gate.wrap_tool_handler("read_def", zero_async)())
        assert seen_async == []
        assert await gate.wrap_tool_handler("ping", zero_async)() == "zero-async-ok"
        assert seen_async == ["zero"]

        async def read_kw_async(ref: Any, **kw: Any) -> tuple[Any, dict[str, Any]]:
            return (ref, kw)

        wa_rkw = gate.wrap_tool_handler("read_req", read_kw_async)
        assert await wa_rkw("abc") == ("abc", {})
        assert await wa_rkw(ref="abc") == ("abc", {})

        async def read_def_kw_async(ref: Any = "d", **kw: Any) -> tuple[Any, dict[str, Any]]:
            return (ref, kw)

        wa_rdkw = gate.wrap_tool_handler("read_def", read_def_kw_async)
        assert await wa_rdkw("abc") == ("abc", {})
        assert await wa_rdkw(ref="abc") == ("abc", {})
        assert await wa_rdkw() == ("d", {})

        async def varargs_async(ref: str, *extra: Any) -> str:
            seen_async.append(("var", ref, extra))
            return ref

        _assert_schema_block(await gate.wrap_tool_handler("read_req", varargs_async)("abc", "x"))
        assert len(seen_async) == 1

        async def map_async(arguments: dict[str, Any]) -> dict[str, Any]:
            return arguments

        wa_map = gate.wrap_tool_handler("read_def", map_async)
        assert await wa_map({"ref": "abc"}) == {"ref": "abc"}
        assert await wa_map(None) == {"ref": "d"}
        _assert_schema_block(await wa_map(cast(Any, 123)))

    asyncio.run(_run_async())


# --- 12. B3: Explicit cross-boundary enforcement contract ---


def test_b3_cross_boundary_enforcement_contract() -> None:
    pred_calls: list[str] = []

    def _count_pred(tool_name: str, _args: Mapping[str, JsonValue]) -> PolicyGateVerdict:
        pred_calls.append(tool_name)
        return PolicyGateVerdict.ALLOW

    policy = loads_tool_policy(
        json.dumps(
            {
                "schema_version": 1,
                "rules": {
                    "ok": {"verdict": "allow", "predicate": "count_pred", "args": {}},
                    "drop": {"verdict": "deny", "args": {}},
                },
            }
        ),
        predicates={"count_pred": _count_pred},
    )
    sink = InMemoryAuditSink()
    gate = TiergateMcpGate(policy, audit_sink=sink)

    class _LinkedClient:
        def __init__(self, srv: _FakeLowLevelServer) -> None:
            self._srv = srv
            self.server_dispatches = 0

        async def call_tool(self, name: str, arguments: Any = None, **_: Any) -> Any:
            self.server_dispatches += 1
            return await self._srv.dispatch(name, arguments)

        async def list_tools(self) -> _FakeListToolsResult:
            return _FakeListToolsResult(tools=[_FakeToolInfo("ok"), _FakeToolInfo("drop")])

    async def _run() -> None:
        # (a) Raw client -> double-wrapped server = 1 evaluation
        srv_a = _FakeLowLevelServer()
        ran_a: list[str] = []

        @srv_a.call_tool()
        async def _ha(name: str, _args: Any) -> str:
            ran_a.append(name)
            return "ok"

        gate.wrap_server(srv_a)
        gate.wrap_server(srv_a)
        raw_client_a = _LinkedClient(srv_a)
        assert await raw_client_a.call_tool("ok", {}) == "ok"
        assert len(pred_calls) == 1
        assert len(sink.events) == 1
        assert ran_a == ["ok"]

        # (b) Double-wrapped client -> raw server = 1 evaluation
        pred_calls.clear()
        ev_b = len(sink.events)
        srv_b = _FakeLowLevelServer()
        ran_b: list[str] = []

        @srv_b.call_tool()
        async def _hb(name: str, _args: Any) -> str:
            ran_b.append(name)
            return "ok"

        client_b = gate.wrap_client_session(gate.wrap_client_session(_LinkedClient(srv_b)))
        assert await client_b.call_tool("ok", {}) == "ok"
        assert len(pred_calls) == 1
        assert len(sink.events) - ev_b == 1
        assert ran_b == ["ok"]

        # (c) Wrapped client -> wrapped server = 2 independent boundary evaluations on allow,
        # and 0 server evaluations when client blocks
        pred_calls.clear()
        ev_c = len(sink.events)
        srv_c = _FakeLowLevelServer()
        ran_c: list[str] = []

        @srv_c.call_tool()
        async def _hc(name: str, _args: Any) -> str:
            ran_c.append(name)
            return "ok"

        gate.wrap_server(srv_c)
        raw_link_c = _LinkedClient(srv_c)
        wrapped_client_c = gate.wrap_client_session(raw_link_c)

        assert await wrapped_client_c.call_tool("ok", {}) == "ok"
        assert len(pred_calls) == 2
        assert len(sink.events) - ev_c == 2
        assert raw_link_c.server_dispatches == 1
        assert ran_c == ["ok"]

        blocked_c = await wrapped_client_c.call_tool("drop", {})
        assert _parse_blocked_payload(blocked_c)["reason_code"] == "policy_denied"
        assert raw_link_c.server_dispatches == 1  # 0 server evaluations on client block
        assert len(sink.events) - ev_c == 3

    asyncio.run(_run())


# --- 13. Spec §5.4 7-field exact predicate deny & full blocked matrix on BOTH wrappers ---


def test_spec_54_exact_7field_predicate_deny_and_full_matrix_on_both_wrappers() -> None:
    expected_54_payload = {
        "tiergate_blocked": True,
        "tool_name": "issue_refund",
        "verdict": "deny",
        "reason_code": "policy_denied",
        "detail": "Tool denied by policy",
        "readback_summary": (
            'issue_refund(amount_usd=500.0, currency="USD", order_id="ORD-1042", tags=null)'
        ),
        "unverified_agent_text": None,
        "call_sha256": "8fc79bcb84a6c2cfe498ce1f5e920158737c623ee2ca038ae0da9fbb0c804407",
    }

    def synth_weights(weights: list[float]) -> dict[str, Any]:
        return {"weights": weights}

    pred_calls: list[str] = []

    def _always_deny_secret(
        tool_name: str, _args: Mapping[str, JsonValue]
    ) -> tuple[PolicyGateVerdict, str]:
        pred_calls.append(tool_name)
        return (PolicyGateVerdict.DENY, "SECRET_PREDICATE_REASON_SHOULD_NOT_LEAK")

    matrix_doc = json.dumps(
        {
            "schema_version": 1,
            "rules": {
                "lookup_one": {
                    "verdict": "allow",
                    "target_arg_keys": ["order_id"],
                    "args": {"order_id": {"type": "str"}},
                },
                "issue_refund": {
                    "verdict": "require_approval",
                    "target_arg_keys": ["order_id"],
                    "predicate": "deny_refund",
                    "args": {
                        "order_id": {"type": "str", "min_length": 4, "max_length": 32},
                        "amount_usd": {"type": "float", "gt": 0.0, "le": 5000.0},
                        "currency": {"type": "str", "enum": ["USD", "EUR", "GBP"]},
                        "tags": {
                            "type": "list",
                            "items": "str",
                            "required": False,
                            "nullable": True,
                            "max_items": 5,
                        },
                    },
                },
                "approve_refund": {
                    "verdict": "require_approval",
                    "target_arg_keys": ["order_id"],
                    "args": {
                        "order_id": {"type": "str", "min_length": 4, "max_length": 32},
                        "tags": {
                            "type": "list",
                            "items": "str",
                            "required": False,
                            "nullable": True,
                        },
                    },
                },
                "score_batch": {
                    "verdict": "allow",
                    "args": {"weights": {"type": "list", "items": "float", "min_items": 1}},
                },
                "synth_weights": {"verdict": "allow"},
                "drop_database": {"verdict": "deny", "args": {}},
            },
        }
    )
    policy = loads_tool_policy(
        matrix_doc,
        functions=[synth_weights],
        predicates={"deny_refund": _always_deny_secret},
    )

    async def _run_mode(mode: str) -> None:
        refund_args: dict[str, Any] = {
            "order_id": "ORD-1042",
            "amount_usd": 500.0,
            "currency": "USD",
        }
        cyclic_dict: dict[str, Any] = {}
        cyclic_dict["self"] = cyclic_dict
        cyclic_list: list[Any] = []
        cyclic_list.append(cyclic_list)
        pred_calls.clear()
        sink = InMemoryAuditSink()
        executed: list[tuple[str, Any]] = []

        async def _invoke(g: TiergateMcpGate, name: str, args: Any) -> Any:
            if mode == "server":
                srv = _FakeLowLevelServer()

                @srv.call_tool()
                async def _h(n: str, a: Any) -> dict[str, Any]:
                    executed.append((n, a))
                    return {"ran": n, "args": a}

                g.wrap_server(srv)
                return await srv.dispatch(name, args)
            sess = _FakeClientSession()
            w = g.wrap_client_session(sess)
            res = await w.call_tool(name, args)
            assert len(sess.calls) <= 1
            executed.extend((c[0], c[1]) for c in sess.calls)
            return res

        gate_no_hitl = TiergateMcpGate(policy, audit_sink=sink)

        # 1. Exact Spec §5.4 7-field predicate deny, single predicate call, zero leak
        p_pred = _parse_blocked_payload(await _invoke(gate_no_hitl, "issue_refund", refund_args))
        assert p_pred == expected_54_payload
        assert "SECRET_PREDICATE_REASON_SHOULD_NOT_LEAK" not in json.dumps(p_pred)
        assert len(pred_calls) == 1

        # 2. Early static deny -> null digest & readback
        p_deny = _parse_blocked_payload(await _invoke(gate_no_hitl, "drop_database", {}))
        assert p_deny["reason_code"] == "policy_denied"
        assert p_deny["readback_summary"] is None
        assert p_deny["call_sha256"] is None

        # 3. Ambiguity -> null digest & readback
        p_ambig = _parse_blocked_payload(
            await _invoke(gate_no_hitl, "lookup_one", {"order_id": "all"})
        )
        assert p_ambig["reason_code"] == "ambiguous_arguments"
        assert p_ambig["readback_summary"] is None
        assert p_ambig["call_sha256"] is None

        # 4. Missing approval handler -> REQUIRE_APPROVAL with digest & readback
        p_missing = _parse_blocked_payload(
            await _invoke(gate_no_hitl, "approve_refund", {"order_id": "ORD-1042"})
        )
        assert p_missing["verdict"] == "require_approval"
        assert p_missing["readback_summary"] is not None
        assert p_missing["call_sha256"] is not None

        # 5. Expired approval -> CONFIRMATION_EXPIRED
        gate_exp = TiergateMcpGate(
            policy,
            approval_handler=lambda _: True,
            approval_ttl_seconds=5.0,
            clock=_step_clock([1_700_000_000.0, 1_700_000_000.0, 1_700_000_010.0]),
            audit_sink=sink,
        )
        p_exp = _parse_blocked_payload(
            await _invoke(gate_exp, "approve_refund", {"order_id": "ORD-1042"})
        )
        assert p_exp["reason_code"] == "confirmation_expired"
        assert p_exp["readback_summary"] == 'approve_refund(order_id="ORD-1042", tags=null)'
        assert isinstance(p_exp["call_sha256"], str)
        assert len(p_exp["call_sha256"]) == 64

        # 6. Inline & synthesized list[float] [1, 2.5] accepted; tuple & malformed rejected
        assert executed == []
        await _invoke(gate_no_hitl, "score_batch", {"weights": [1, 2.5]})
        await _invoke(gate_no_hitl, "synth_weights", {"weights": [1, 2.5]})
        assert len(executed) == 2
        assert executed[0] == ("score_batch", {"weights": [1.0, 2.5]})
        assert executed[1] == ("synth_weights", {"weights": [1.0, 2.5]})

        for tool, bad in (
            ("score_batch", {"weights": (1, 2.5)}),
            ("synth_weights", {"weights": (1, 2.5)}),
            ("score_batch", {"weights": [1.0, float("nan")]}),
            ("score_batch", {"weights": [1.0, float("inf")]}),
            ("score_batch", "not-a-mapping"),
            ("score_batch", cyclic_dict),
            ("score_batch", {"weights": cyclic_list}),
        ):
            p_bad = _parse_blocked_payload(await _invoke(gate_no_hitl, tool, bad))
            assert p_bad["reason_code"] == "schema_violation"
            assert p_bad["readback_summary"] is None
            assert p_bad["call_sha256"] is None
        assert len(executed) == 2

        # 7. Caller list mutation across awaited approval defeated on both wrappers
        entered = asyncio.Event()
        release = asyncio.Event()

        async def _slow_approve(_: ApprovalRequest) -> bool:
            entered.set()
            await asyncio.wait_for(release.wait(), timeout=5.0)
            return True

        gate_mut = TiergateMcpGate(policy, approval_handler=_slow_approve, audit_sink=sink)
        caller_tags = ["safe"]
        caller_payload: dict[str, Any] = {"order_id": "ORD-1042", "tags": caller_tags}
        task = asyncio.create_task(_invoke(gate_mut, "approve_refund", caller_payload))
        await asyncio.wait_for(entered.wait(), timeout=5.0)
        caller_tags.append("MUTATED")
        caller_payload["order_id"] = "ORD-9999"
        release.set()
        await asyncio.wait_for(task, timeout=5.0)
        assert executed[-1] == ("approve_refund", {"order_id": "ORD-1042", "tags": ["safe"]})
        assert executed[-1][1]["tags"] is not caller_tags

    async def _run() -> None:
        await _run_mode("server")
        await _run_mode("client")

        # Also verify exact §5.4 7-field predicate deny via wrap_tool_handler
        pred_calls.clear()
        gate_th = TiergateMcpGate(policy)

        async def _refund_handler(
            order_id: str, amount_usd: float, currency: str, tags: list[str] | None = None
        ) -> str:
            return f"{order_id}:{amount_usd}:{currency}:{tags}"

        w_th = gate_th.wrap_tool_handler("issue_refund", _refund_handler)
        p_th = _parse_blocked_payload(
            await w_th(order_id="ORD-1042", amount_usd=500.0, currency="USD")
        )
        assert p_th == expected_54_payload
        assert len(pred_calls) == 1

    asyncio.run(_run())


# --- 14. B2.1 & B2.2: Static mapping-mode selection & **kw overlap rejection ---


def test_b2_1_static_mapping_mode_and_invocation_binding_sync_and_async() -> None:
    policy = loads_tool_policy(
        json.dumps(
            {
                "schema_version": 1,
                "rules": {
                    "read_req": {"verdict": "allow", "args": {"ref": {"type": "str"}}},
                    "read_def": {
                        "verdict": "allow",
                        "args": {"ref": {"type": "str", "required": False, "default": "d"}},
                    },
                },
            }
        )
    )
    sink = InMemoryAuditSink()
    gate = TiergateMcpGate(policy, audit_sink=sink)

    def _check_block(
        fn: Callable[[], Any],
        expected_rc: PolicyReasonCode = PolicyReasonCode.SCHEMA_VIOLATION,
    ) -> None:
        before = len(sink.events)
        result = fn()
        assert len(sink.events) == before + 1
        p = _parse_blocked_payload(result)
        assert p["reason_code"] == expected_rc.value
        assert p["readback_summary"] is None
        assert p["call_sha256"] is None
        ev = sink.events[-1]
        assert ev.verdict is PolicyGateVerdict.DENY
        assert ev.reason_code is expected_rc
        assert ev.readback_summary is None
        assert ev.call_sha256 is None

    async def _acheck_block(
        fn: Callable[[], Awaitable[Any]],
        expected_rc: PolicyReasonCode = PolicyReasonCode.SCHEMA_VIOLATION,
    ) -> None:
        before = len(sink.events)
        result = await asyncio.wait_for(fn(), timeout=5.0)
        assert len(sink.events) == before + 1
        p = _parse_blocked_payload(result)
        assert p["reason_code"] == expected_rc.value
        assert p["readback_summary"] is None
        assert p["call_sha256"] is None
        ev = sink.events[-1]
        assert ev.verdict is PolicyGateVerdict.DENY
        assert ev.reason_code is expected_rc
        assert ev.readback_summary is None
        assert ev.call_sha256 is None

    # --- Sync path ---
    seen: list[Any] = []

    def read_untyped(ref) -> Any:  # pyright: ignore[reportUnknownParameterType,reportMissingParameterType]
        seen.append(("read", ref))
        return cast(Any, ref)

    def handle_posonly_map(arguments: dict[str, Any], /) -> dict[str, Any]:
        seen.append(("posonly", arguments))
        return arguments

    def handle_untyped_map(arguments) -> Any:  # pyright: ignore[reportUnknownParameterType,reportMissingParameterType]
        seen.append(("untyped_map", arguments))
        return cast(Any, arguments)

    def handle_kwonly_map(*, arguments: dict[str, Any]) -> dict[str, Any]:
        seen.append(("kwonly", arguments))
        return arguments

    # Same-named untyped scalar param on read_def -> bound mode (None blocked pos & kw)
    w_rdef = gate.wrap_tool_handler("read_def", cast(Any, read_untyped))
    _check_block(lambda: w_rdef(None))
    _check_block(lambda: w_rdef(ref=None))
    assert seen == []
    assert w_rdef("abc") == "abc"
    assert w_rdef(ref="xyz") == "xyz"
    assert len(seen) == 2

    # Same-named untyped scalar param on read_req -> bound mode (dict blocked pos & kw)
    seen.clear()
    w_rreq = gate.wrap_tool_handler("read_req", cast(Any, read_untyped))
    _check_block(lambda: w_rreq({"ref": "abc"}))
    _check_block(lambda: w_rreq(ref={"ref": "abc"}))
    assert seen == []
    assert w_rreq("ok") == "ok"
    assert len(seen) == 1

    # Positional-only annotated mapping handler: sig.bind rejects kwarg before mapping extract
    seen.clear()
    w_po = gate.wrap_tool_handler("read_def", handle_posonly_map)
    assert w_po({"ref": "abc"}) == {"ref": "abc"}
    assert w_po(None) == {"ref": "d"}
    _check_block(lambda: w_po(arguments={"ref": "abc"}))
    assert len(seen) == 2

    # Unannotated mapping handler ("arguments" not in rule_fields): pos/kw dict/None ok, str blocked
    seen.clear()
    w_um = gate.wrap_tool_handler("read_def", cast(Any, handle_untyped_map))
    assert w_um({"ref": "abc"}) == {"ref": "abc"}
    assert w_um(arguments={"ref": "xyz"}) == {"ref": "xyz"}
    assert w_um(None) == {"ref": "d"}
    assert w_um(arguments=None) == {"ref": "d"}
    _check_block(lambda: w_um("bad"))
    assert len(seen) == 4

    # Keyword-only annotated mapping handler
    seen.clear()
    w_ko = gate.wrap_tool_handler("read_def", handle_kwonly_map)
    assert w_ko(arguments={"ref": "abc"}) == {"ref": "abc"}
    assert w_ko(arguments=None) == {"ref": "d"}
    _check_block(lambda: w_ko({"ref": "abc"}))
    assert len(seen) == 2

    # Unknown tool (rule is None) reports UNKNOWN_TOOL for dict, None, and scalar
    seen.clear()
    w_unk = gate.wrap_tool_handler("unknown_tool", cast(Any, handle_untyped_map))
    _check_block(lambda: w_unk({"ref": "abc"}), PolicyReasonCode.UNKNOWN_TOOL)
    _check_block(lambda: w_unk(None), PolicyReasonCode.UNKNOWN_TOOL)
    _check_block(lambda: w_unk("scalar"), PolicyReasonCode.UNKNOWN_TOOL)
    assert seen == []

    # --- Async path ---
    async def _run_async() -> None:
        aseen: list[Any] = []

        async def aread_untyped(ref) -> Any:  # pyright: ignore[reportUnknownParameterType,reportMissingParameterType]
            aseen.append(("read", ref))
            return cast(Any, ref)

        async def ahandle_posonly_map(arguments: dict[str, Any], /) -> dict[str, Any]:
            aseen.append(("posonly", arguments))
            return arguments

        async def ahandle_untyped_map(arguments) -> Any:  # pyright: ignore[reportUnknownParameterType,reportMissingParameterType]
            aseen.append(("untyped_map", arguments))
            return cast(Any, arguments)

        async def ahandle_kwonly_map(*, arguments: dict[str, Any]) -> dict[str, Any]:
            aseen.append(("kwonly", arguments))
            return arguments

        wa_rdef = gate.wrap_tool_handler("read_def", cast(Any, aread_untyped))
        await _acheck_block(lambda: wa_rdef(None))
        await _acheck_block(lambda: wa_rdef(ref=None))
        assert aseen == []
        assert await wa_rdef("abc") == "abc"
        assert await wa_rdef(ref="xyz") == "xyz"
        assert len(aseen) == 2

        aseen.clear()
        wa_rreq = gate.wrap_tool_handler("read_req", cast(Any, aread_untyped))
        await _acheck_block(lambda: wa_rreq({"ref": "abc"}))
        await _acheck_block(lambda: wa_rreq(ref={"ref": "abc"}))
        assert aseen == []
        assert await wa_rreq("ok") == "ok"
        assert len(aseen) == 1

        aseen.clear()
        wa_po = gate.wrap_tool_handler("read_def", ahandle_posonly_map)
        assert await wa_po({"ref": "abc"}) == {"ref": "abc"}
        assert await wa_po(None) == {"ref": "d"}
        await _acheck_block(lambda: wa_po(arguments={"ref": "abc"}))
        assert len(aseen) == 2

        aseen.clear()
        wa_um = gate.wrap_tool_handler("read_def", cast(Any, ahandle_untyped_map))
        assert await wa_um({"ref": "abc"}) == {"ref": "abc"}
        assert await wa_um(arguments={"ref": "xyz"}) == {"ref": "xyz"}
        assert await wa_um(None) == {"ref": "d"}
        assert await wa_um(arguments=None) == {"ref": "d"}
        await _acheck_block(lambda: wa_um("bad"))
        assert len(aseen) == 4

        aseen.clear()
        wa_ko = gate.wrap_tool_handler("read_def", ahandle_kwonly_map)
        assert await wa_ko(arguments={"ref": "abc"}) == {"ref": "abc"}
        assert await wa_ko(arguments=None) == {"ref": "d"}
        await _acheck_block(lambda: wa_ko({"ref": "abc"}))
        assert len(aseen) == 2

        aseen.clear()
        wa_unk = gate.wrap_tool_handler("unknown_tool", cast(Any, ahandle_untyped_map))
        await _acheck_block(lambda: wa_unk({"ref": "abc"}), PolicyReasonCode.UNKNOWN_TOOL)
        await _acheck_block(lambda: wa_unk(None), PolicyReasonCode.UNKNOWN_TOOL)
        await _acheck_block(lambda: wa_unk("scalar"), PolicyReasonCode.UNKNOWN_TOOL)
        assert aseen == []

    asyncio.run(_run_async())


def test_b2_2_var_keyword_overlap_rejected_sync_and_async() -> None:
    policy = loads_tool_policy(
        json.dumps(
            {
                "schema_version": 1,
                "rules": {
                    "one": {"verdict": "allow", "args": {"a": {"type": "int"}}},
                    "one_def": {
                        "verdict": "allow",
                        "args": {"a": {"type": "int", "required": False, "default": 1}},
                    },
                    "one_ab": {
                        "verdict": "allow",
                        "args": {"a": {"type": "int"}, "b": {"type": "str"}},
                    },
                },
            }
        )
    )
    sink = InMemoryAuditSink()
    gate = TiergateMcpGate(policy, audit_sink=sink)

    def _check_block(fn: Callable[[], Any]) -> None:
        before = len(sink.events)
        result = fn()
        assert len(sink.events) == before + 1
        p = _parse_blocked_payload(result)
        assert p["reason_code"] == "schema_violation"
        assert p["readback_summary"] is None
        assert p["call_sha256"] is None
        ev = sink.events[-1]
        assert ev.verdict is PolicyGateVerdict.DENY
        assert ev.reason_code is PolicyReasonCode.SCHEMA_VIOLATION
        assert ev.readback_summary is None
        assert ev.call_sha256 is None

    async def _acheck_block(fn: Callable[[], Awaitable[Any]]) -> None:
        before = len(sink.events)
        result = await asyncio.wait_for(fn(), timeout=5.0)
        assert len(sink.events) == before + 1
        p = _parse_blocked_payload(result)
        assert p["reason_code"] == "schema_violation"
        assert p["readback_summary"] is None
        assert p["call_sha256"] is None
        ev = sink.events[-1]
        assert ev.verdict is PolicyGateVerdict.DENY
        assert ev.reason_code is PolicyReasonCode.SCHEMA_VIOLATION
        assert ev.readback_summary is None
        assert ev.call_sha256 is None

    # --- Sync path ---
    seen: list[Any] = []

    def one_sync(a: int, /, **kw: Any) -> tuple[int, dict[str, Any]]:
        seen.append((a, kw))
        return (a, kw)

    def one_def_sync(a: int = 1, /, **kw: Any) -> tuple[int, dict[str, Any]]:
        seen.append((a, kw))
        return (a, kw)

    w_one = gate.wrap_tool_handler("one", one_sync)
    _check_block(lambda: w_one(1, a=2))
    assert seen == []

    w_one_def = gate.wrap_tool_handler("one_def", one_def_sync)
    _check_block(lambda: w_one_def(a=2))
    assert seen == []

    w_ab = gate.wrap_tool_handler("one_ab", one_sync)
    _check_block(lambda: w_ab(1, a=2, b="x"))
    assert seen == []
    ev_before = len(sink.events)
    assert w_ab(1, b="x") == (1, {"b": "x"})
    assert len(sink.events) == ev_before + 1
    assert sink.events[-1].verdict is PolicyGateVerdict.ALLOW
    assert seen == [(1, {"b": "x"})]

    # --- Async path ---
    async def _run_async() -> None:
        aseen: list[Any] = []

        async def one_async(a: int, /, **kw: Any) -> tuple[int, dict[str, Any]]:
            aseen.append((a, kw))
            return (a, kw)

        async def one_def_async(a: int = 1, /, **kw: Any) -> tuple[int, dict[str, Any]]:
            aseen.append((a, kw))
            return (a, kw)

        wa_one = gate.wrap_tool_handler("one", one_async)
        await _acheck_block(lambda: wa_one(1, a=2))
        assert aseen == []

        wa_one_def = gate.wrap_tool_handler("one_def", one_def_async)
        await _acheck_block(lambda: wa_one_def(a=2))
        assert aseen == []

        wa_ab = gate.wrap_tool_handler("one_ab", one_async)
        await _acheck_block(lambda: wa_ab(1, a=2, b="x"))
        assert aseen == []
        ev_b = len(sink.events)
        assert await wa_ab(1, b="x") == (1, {"b": "x"})
        assert len(sink.events) == ev_b + 1
        assert sink.events[-1].verdict is PolicyGateVerdict.ALLOW
        assert aseen == [(1, {"b": "x"})]

    asyncio.run(_run_async())
