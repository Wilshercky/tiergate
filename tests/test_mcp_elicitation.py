"""Offline TDD tests for M29 2026-07-28 SEP-2322 Continuation Elicitation (ADR-0009)."""

from __future__ import annotations

import asyncio
import dataclasses
import io
import json
import sys
import types
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from typing import Any, Literal, cast

import pytest
from pydantic import BaseModel, ConfigDict, ValidationError

from tiergate.adapters.mcp import McpCallToolResult, McpTextContent, TiergateMcpGate
from tiergate.audit import (
    DETAIL_AUDIT_LATCHED,
    DETAIL_HITL_VERIFIED,
    AuditEvent,
    AuditEventKind,
    InMemoryAuditSink,
)
from tiergate.cli import McpProxyConfig
from tiergate.guard import loads_tool_policy
from tiergate.mcp_ext import ContinuationElicitationHandler
from tiergate.models import PolicyGateVerdict, PolicyReasonCode
from tiergate.proxy import run_stdio_proxy


def _policy() -> Any:
    return loads_tool_policy(
        json.dumps(
            {
                "schema_version": 1,
                "rules": {
                    "ping": {"verdict": "allow", "args": {}},
                    "issue_refund": {
                        "verdict": "require_approval",
                        "args": {
                            "order_id": {"type": "str", "pattern": "^ORD-[0-9]+$"},
                            "amount_usd": {"type": "float", "gt": 0},
                            "reason": {"type": "str"},
                            "memo": {"type": "str", "required": False},
                        },
                        "unverified_text_arg_keys": ["reason"],
                    },
                    "delete_account": {
                        "verdict": "require_approval",
                        "args": {"account_id": {"type": "str"}},
                    },
                },
            }
        )
    )


class _FakeElicitFormParams(BaseModel):
    model_config = ConfigDict(frozen=True)
    mode: Literal["form"] = "form"
    message: str
    requested_schema: dict[str, Any]


class _FakeElicitRequest(BaseModel):
    model_config = ConfigDict(frozen=True)
    method: Literal["elicitation/create"] = "elicitation/create"
    params: _FakeElicitFormParams


class _FakeInputRequiredResult(BaseModel):
    model_config = ConfigDict(frozen=True)
    result_type: Literal["input_required"] = "input_required"
    input_requests: dict[str, Any] | None = None
    request_state: str | None = None


class _FakeElicitResult(BaseModel):
    model_config = ConfigDict(frozen=True)
    action: Literal["accept", "decline", "cancel"]
    content: dict[str, Any] | None = None


class _FakeListRootsResult(BaseModel):
    model_config = ConfigDict(frozen=True)
    roots: list[Any]


class _FakeCallToolResultV2(BaseModel):
    model_config = ConfigDict(frozen=True, extra="allow")
    content: list[Any]
    structured_content: Any = None
    is_error: bool = False
    result_type: str = "complete"
    meta: dict[str, Any] | None = None


class _FakeTextV2(BaseModel):
    model_config = ConfigDict(frozen=True, extra="allow")
    type: Literal["text"] = "text"
    text: str


class _FakeCallParams(BaseModel):
    model_config = ConfigDict(frozen=True)
    name: str
    arguments: dict[str, Any] | None = None
    input_responses: Any = None
    request_state: Any = None


class _FakeUpstream:
    def __init__(self, fn: Callable[[str, Any], Any] | None = None) -> None:
        self.calls: list[tuple[str, Any, dict[str, Any]]] = []
        self._fn = fn

    async def list_tools(self, *, params: Any = None) -> Any:
        _ = params
        return types.SimpleNamespace(tools=[], next_cursor=None)

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        allow_input_required: bool = False,
    ) -> Any:
        self.calls.append((name, arguments, {"allow_input_required": allow_input_required}))
        if self._fn is not None:
            return self._fn(name, arguments)
        return _FakeCallToolResultV2(
            content=[_FakeTextV2(text=f"ok:{name}:{arguments}")],
            is_error=False,
            result_type="complete",
        )


def _fake_sdk() -> Any:
    return types.SimpleNamespace(
        InputRequiredResult=_FakeInputRequiredResult,
        ElicitRequest=_FakeElicitRequest,
        ElicitRequestFormParams=_FakeElicitFormParams,
        CallToolResult=_FakeCallToolResultV2,
        TextContent=_FakeTextV2,
    )


_DEFAULT_FORM = object()


def _modern_session(
    *,
    form: Any = _DEFAULT_FORM,
    url: Any = None,
    no_elicitation: bool = False,
    no_caps: bool = False,
    with_client_params: bool = False,
) -> Any:
    caps = (
        None
        if no_caps
        else types.SimpleNamespace(
            elicitation=None if no_elicitation else types.SimpleNamespace(form=form, url=url)
        )
    )
    return types.SimpleNamespace(
        protocol_version="2026-07-28",
        client_capabilities=caps,
        client_params=(
            types.SimpleNamespace(protocol_version="2026-07-28", capabilities=caps)
            if with_client_params
            else None
        ),
    )


def _parse_block(res: Any) -> dict[str, Any]:
    is_err = getattr(res, "is_error", getattr(res, "isError", False))
    assert is_err is True
    return json.loads(res.content[0].text)


def _make_handler(
    *,
    sink: Any = None,
    audit_fail_closed: bool = True,
    ttl: float = 60.0,
    wall: list[float] | None = None,
    mono: list[float] | None = None,
    quarantine: bool = False,
    quarantine_mode: Literal["wrap", "block"] = "wrap",
    upstream_fn: Callable[[str, Any], Any] | None = None,
) -> tuple[ContinuationElicitationHandler, TiergateMcpGate, _FakeUpstream, Any]:
    w = wall if wall is not None else [1_700_000_000.0]
    m_clk = mono if mono is not None else [100.0]
    gate = TiergateMcpGate(
        _policy(),
        approval_ttl_seconds=ttl,
        audit_sink=sink,
        audit_fail_closed=audit_fail_closed,
        clock=lambda: w[0],
        enable_response_quarantine=quarantine,
        quarantine_mode=quarantine_mode,
    )
    up = _FakeUpstream(upstream_fn)
    gated = gate.wrap_client_session(up, raise_on_block=False, filter_listed_tools=True)
    handler = ContinuationElicitationHandler(
        gate,
        up,
        _fake_sdk(),
        ttl_seconds=ttl,
        monotonic_clock=lambda: m_clk[0],
    )
    return handler, gate, up, gated


def test_b5_capability_gate_no_client_info_and_round1_round2_happy_path() -> None:
    sink = InMemoryAuditSink()
    handler, gate, up, gated = _make_handler(sink=sink)
    args = {"order_id": "ORD-42", "amount_usd": 19.5, "reason": "Customer requested"}

    async def _run() -> None:
        with gate.session(scenario_id="m29-b5") as inv_id:
            # Valid 2026-07-28 client omitting clientInfo (client_params=None)
            sess_no_info = _modern_session(form=object(), with_client_params=False)
            assert handler.is_modern_session(sess_no_info) is True
            r1 = await handler.handle_call_tool(
                sess_no_info, _FakeCallParams(name="issue_refund", arguments=args), gated
            )
            assert isinstance(r1, _FakeInputRequiredResult)
            assert r1.result_type == "input_required"
            assert isinstance(r1.request_state, str)
            assert r1.request_state.startswith("tg1.")
            assert up.calls == []
            assert r1.input_requests is not None
            assert len(r1.input_requests) == 1
            req_key, elicit_req = next(iter(r1.input_requests.items()))
            msg = elicit_req.params.message
            assert len(msg) <= 1024
            lines = msg.splitlines()
            assert lines[0].startswith(
                'Approve issue_refund(amount_usd=19.5, order_id="ORD-42") [sha256:'
            )
            assert "memo" not in lines[0]
            assert lines[2] == 'Unverified text from agent: reason="Customer requested"'
            assert sink.events[-1].kind is AuditEventKind.HITL_REQUESTED
            assert sink.events[-1].invocation_id == inv_id

            # Round 2 accept -> calls upstream once with B2 stripped args
            r2 = await handler.handle_call_tool(
                sess_no_info,
                _FakeCallParams(
                    name="issue_refund",
                    arguments=args,
                    request_state=r1.request_state,
                    input_responses={
                        req_key: _FakeElicitResult(action="accept", content={"confirm": True})
                    },
                ),
                gated,
            )
            assert r2.is_error is False
            assert r2.result_type == "complete"
            assert len(up.calls) == 1
            assert up.calls[0][0] == "issue_refund"
            assert up.calls[0][1] == args
            assert "memo" not in up.calls[0][1]
            assert up.calls[0][2]["allow_input_required"] is False
            assert sink.events[-1].kind is AuditEventKind.HITL_RESOLVED
            assert sink.events[-1].verdict is PolicyGateVerdict.ALLOW
            assert sink.events[-1].detail == DETAIL_HITL_VERIFIED
            assert [e.sequence for e in sink.events] == [1, 2]

            # Empty ElicitationCapability(form=None, url=None) also accepted
            sess_empty_elic = _modern_session(form=None, url=None)
            r1b = await handler.handle_call_tool(
                sess_empty_elic, _FakeCallParams(name="issue_refund", arguments=args), gated
            )
            assert isinstance(r1b, _FakeInputRequiredResult)

            # Absent client_capabilities, elicitation=None, URL-only fail closed
            for bad_sess in (
                _modern_session(no_caps=True),
                _modern_session(no_elicitation=True),
                _modern_session(form=None, url=object()),
            ):
                blk = await handler.handle_call_tool(
                    bad_sess, _FakeCallParams(name="issue_refund", arguments=args), gated
                )
                body = _parse_block(blk)
                assert body["tiergate_blocked"] is True
                assert body["reason_code"] == PolicyReasonCode.APPROVAL_REJECTED.value
                assert sink.events[-1].kind is AuditEventKind.HITL_RESOLVED
                assert sink.events[-1].verdict is PolicyGateVerdict.DENY
                assert sink.events[-1].reason_code is PolicyReasonCode.APPROVAL_REJECTED
            assert len(up.calls) == 1

    asyncio.run(_run())


def test_round2_replay_concurrency_hmac_tamper_and_mutation_negatives() -> None:
    sink = InMemoryAuditSink()
    handler, gate, up, gated = _make_handler(sink=sink)
    sess = _modern_session()
    args = {"order_id": "ORD-1", "amount_usd": 10.0, "reason": "ok"}

    async def _run() -> None:
        with gate.session(scenario_id="m29-sec"):
            # 1. Concurrent replay: only 1 of 2 identical retries may succeed
            r1 = await handler.handle_call_tool(
                sess, _FakeCallParams(name="issue_refund", arguments=args), gated
            )
            assert isinstance(r1, _FakeInputRequiredResult)
            assert r1.input_requests
            rk = next(iter(r1.input_requests))
            p2 = _FakeCallParams(
                name="issue_refund",
                arguments=args,
                request_state=r1.request_state,
                input_responses={rk: _FakeElicitResult(action="accept", content={"confirm": True})},
            )
            res_a, res_b = await asyncio.gather(
                handler.handle_call_tool(sess, p2, gated),
                handler.handle_call_tool(sess, p2, gated),
            )
            errs = [
                r for r in (res_a, res_b) if getattr(r, "is_error", getattr(r, "isError", False))
            ]
            oks = [
                r
                for r in (res_a, res_b)
                if not getattr(r, "is_error", getattr(r, "isError", False))
            ]
            assert len(oks) == 1
            assert len(errs) == 1
            assert (
                _parse_block(errs[0])["reason_code"] == PolicyReasonCode.CONFIRMATION_MISMATCH.value
            )
            assert len(up.calls) == 1

            # 2. Tampered HMAC, wrong prefix, missing request_state, oversized token
            r1b = await handler.handle_call_tool(
                sess, _FakeCallParams(name="issue_refund", arguments=args), gated
            )
            assert isinstance(r1b, _FakeInputRequiredResult)
            assert r1b.request_state
            rk_b = next(iter(r1b.input_requests or {}))
            tampered = r1b.request_state[:-1] + ("A" if r1b.request_state[-1] != "A" else "B")
            for bad_tok in (tampered, "tg2.abc.def", "", None, "tg1." + "x" * 600, "tg1.a.\u00e9"):
                blk = await handler.handle_call_tool(
                    sess,
                    _FakeCallParams(
                        name="issue_refund",
                        arguments=args,
                        request_state=bad_tok,
                        input_responses={
                            rk_b: _FakeElicitResult(action="accept", content={"confirm": True})
                        },
                    ),
                    gated,
                )
                assert (
                    _parse_block(blk)["reason_code"] == PolicyReasonCode.CONFIRMATION_MISMATCH.value
                )
                assert sink.events[-1].kind is AuditEventKind.HITL_RESOLVED
                assert sink.events[-1].reason_code is PolicyReasonCode.CONFIRMATION_MISMATCH

            # 3. Argument mutation -> confirmation_mismatch & entry consumed
            mut_args = {**args, "amount_usd": 9999.0}
            blk_mut = await handler.handle_call_tool(
                sess,
                _FakeCallParams(
                    name="issue_refund",
                    arguments=mut_args,
                    request_state=r1b.request_state,
                    input_responses={
                        rk_b: _FakeElicitResult(action="accept", content={"confirm": True})
                    },
                ),
                gated,
            )
            assert (
                _parse_block(blk_mut)["reason_code"] == PolicyReasonCode.CONFIRMATION_MISMATCH.value
            )
            # Original token is consumed and cannot be replayed with original args
            blk_rep = await handler.handle_call_tool(
                sess,
                _FakeCallParams(
                    name="issue_refund",
                    arguments=args,
                    request_state=r1b.request_state,
                    input_responses={
                        rk_b: _FakeElicitResult(action="accept", content={"confirm": True})
                    },
                ),
                gated,
            )
            assert (
                _parse_block(blk_rep)["reason_code"] == PolicyReasonCode.CONFIRMATION_MISMATCH.value
            )

            # 4. Tool name mutation -> confirmation_mismatch
            r1c = await handler.handle_call_tool(
                sess, _FakeCallParams(name="issue_refund", arguments=args), gated
            )
            rk_c = next(iter(r1c.input_requests or {}))
            blk_tool = await handler.handle_call_tool(
                sess,
                _FakeCallParams(
                    name="delete_account",
                    arguments={"account_id": "ACC-1"},
                    request_state=r1c.request_state,
                    input_responses={
                        rk_c: _FakeElicitResult(action="accept", content={"confirm": True})
                    },
                ),
                gated,
            )
            assert (
                _parse_block(blk_tool)["reason_code"]
                == PolicyReasonCode.CONFIRMATION_MISMATCH.value
            )
            assert len(up.calls) == 1

    asyncio.run(_run())


def test_n1_handler_malformed_decline_cancel_and_ttl_expiry() -> None:
    sink = InMemoryAuditSink()
    wall, mono = [1_700_000_000.0], [100.0]
    handler, gate, up, gated = _make_handler(sink=sink, ttl=30.0, wall=wall, mono=mono)
    sess = _modern_session()
    args = {"order_id": "ORD-2", "amount_usd": 5.0, "reason": "r"}

    async def _issue() -> tuple[str, str]:
        r1 = await handler.handle_call_tool(
            sess, _FakeCallParams(name="issue_refund", arguments=args), gated
        )
        assert isinstance(r1, _FakeInputRequiredResult)
        assert r1.request_state
        assert r1.input_requests
        return r1.request_state, next(iter(r1.input_requests))

    async def _run() -> None:
        with gate.session(scenario_id="m29-n1"):
            # Decline, cancel, confirm=False -> approval_rejected
            for resp in (
                _FakeElicitResult(action="decline", content=None),
                _FakeElicitResult(action="cancel", content=None),
                _FakeElicitResult(action="accept", content={"confirm": False}),
            ):
                tok, rk = await _issue()
                blk = await handler.handle_call_tool(
                    sess,
                    _FakeCallParams(
                        name="issue_refund",
                        arguments=args,
                        request_state=tok,
                        input_responses={rk: resp},
                    ),
                    gated,
                )
                assert _parse_block(blk)["reason_code"] == PolicyReasonCode.APPROVAL_REJECTED.value
                assert sink.events[-1].kind is AuditEventKind.HITL_RESOLVED
                assert sink.events[-1].reason_code is PolicyReasonCode.APPROVAL_REJECTED

            # Handler-reached malformed input_responses -> internal_error (N1)
            tok, rk = await _issue()
            malformed_cases: list[Any] = [
                None,
                {},
                {"wrong_key": _FakeElicitResult(action="accept", content={"confirm": True})},
                {
                    rk: _FakeElicitResult(action="accept", content={"confirm": True}),
                    "extra": _FakeElicitResult(action="accept", content={"confirm": True}),
                },
                {rk: _FakeElicitResult(action="accept", content={"confirm": 1})},
                {rk: _FakeElicitResult(action="accept", content={"confirm": "true"})},
                {rk: _FakeElicitResult(action="accept", content={"confirm": True, "extra": 1})},
                {rk: _FakeListRootsResult(roots=[])},
            ]
            for idx, bad_ir in enumerate(malformed_cases):
                t_i, k_i = (tok, rk) if idx == 0 else await _issue()
                if isinstance(bad_ir, dict) and rk in bad_ir and k_i != rk:
                    bad_map = cast(dict[str, Any], bad_ir)
                    bad_ir = {(k_i if k == rk else k): v for k, v in bad_map.items()}
                blk = await handler.handle_call_tool(
                    sess,
                    _FakeCallParams(
                        name="issue_refund",
                        arguments=args,
                        request_state=t_i,
                        input_responses=bad_ir,
                    ),
                    gated,
                )
                assert _parse_block(blk)["reason_code"] == PolicyReasonCode.INTERNAL_ERROR.value
                assert sink.events[-1].kind is AuditEventKind.HITL_RESOLVED
                assert sink.events[-1].reason_code is PolicyReasonCode.INTERNAL_ERROR

            # Monotonic TTL expiry -> confirmation_expired
            tok_e, rk_e = await _issue()
            mono[0] += 31.0
            blk_exp = await handler.handle_call_tool(
                sess,
                _FakeCallParams(
                    name="issue_refund",
                    arguments=args,
                    request_state=tok_e,
                    input_responses={
                        rk_e: _FakeElicitResult(action="accept", content={"confirm": True})
                    },
                ),
                gated,
            )
            assert (
                _parse_block(blk_exp)["reason_code"] == PolicyReasonCode.CONFIRMATION_EXPIRED.value
            )

            # Backward wall-clock skew (>5s) -> confirmation_expired
            tok_sk, rk_sk = await _issue()
            wall[0] -= 6.0
            blk_sk = await handler.handle_call_tool(
                sess,
                _FakeCallParams(
                    name="issue_refund",
                    arguments=args,
                    request_state=tok_sk,
                    input_responses={
                        rk_sk: _FakeElicitResult(action="accept", content={"confirm": True})
                    },
                ),
                gated,
            )
            assert (
                _parse_block(blk_sk)["reason_code"] == PolicyReasonCode.CONFIRMATION_EXPIRED.value
            )
            assert up.calls == []

    asyncio.run(_run())


def test_n2_eviction_saturation_256_and_shutdown_sweep() -> None:
    sink = InMemoryAuditSink()
    wall, mono = [1_700_000_000.0], [100.0]
    handler, gate, up, gated = _make_handler(sink=sink, ttl=10.0, wall=wall, mono=mono)
    sess = _modern_session()
    args = {"order_id": "ORD-3", "amount_usd": 7.0, "reason": "r"}

    async def _run() -> None:
        with gate.session(scenario_id="m29-n2"):
            # 1. Evicted-then-retried: single confirmation_expired on eviction
            r_old = await handler.handle_call_tool(
                sess, _FakeCallParams(name="issue_refund", arguments=args), gated
            )
            rk_old = next(iter(r_old.input_requests or {}))
            mono[0] += 15.0
            wall[0] += 15.0
            r_new = await handler.handle_call_tool(
                sess, _FakeCallParams(name="issue_refund", arguments=args), gated
            )
            assert isinstance(r_new, _FakeInputRequiredResult)
            exp_events = [
                e
                for e in sink.events
                if e.kind is AuditEventKind.HITL_RESOLVED
                and e.reason_code is PolicyReasonCode.CONFIRMATION_EXPIRED
            ]
            assert len(exp_events) == 1

            blk_late = await handler.handle_call_tool(
                sess,
                _FakeCallParams(
                    name="issue_refund",
                    arguments=args,
                    request_state=r_old.request_state,
                    input_responses={
                        rk_old: _FakeElicitResult(action="accept", content={"confirm": True})
                    },
                ),
                gated,
            )
            assert (
                _parse_block(blk_late)["reason_code"]
                == PolicyReasonCode.CONFIRMATION_MISMATCH.value
            )
            # No duplicate confirmation_expired event
            exp_events_after = [
                e
                for e in sink.events
                if e.kind is AuditEventKind.HITL_RESOLVED
                and e.reason_code is PolicyReasonCode.CONFIRMATION_EXPIRED
            ]
            assert len(exp_events_after) == 1

            # 2. Fill to 256 live entries (1 already live -> add 255 more), 257th fails closed
            for _ in range(255):
                r_i = await handler.handle_call_tool(
                    sess, _FakeCallParams(name="issue_refund", arguments=args), gated
                )
                assert isinstance(r_i, _FakeInputRequiredResult)
            blk_sat = await handler.handle_call_tool(
                sess, _FakeCallParams(name="issue_refund", arguments=args), gated
            )
            assert _parse_block(blk_sat)["reason_code"] == PolicyReasonCode.INTERNAL_ERROR.value
            assert sink.events[-1].kind is AuditEventKind.HITL_RESOLVED
            assert sink.events[-1].reason_code is PolicyReasonCode.INTERNAL_ERROR

            # 3. Shutdown sweep emits HITL_RESOLVED for all 256 live entries
            before_sweep = len(sink.events)
            await handler.shutdown_sweep()
            swept = sink.events[before_sweep:]
            assert len(swept) == 256
            assert all(e.kind is AuditEventKind.HITL_RESOLVED for e in swept)
            assert all(e.reason_code is PolicyReasonCode.INTERNAL_ERROR for e in swept)
            assert up.calls == []

    asyncio.run(_run())


def test_round2_quarantine_extra_stripping_upstream_input_required_and_audit_latch() -> None:
    # 1. Quarantine ON wraps clean Round-2 output and strips extras/meta
    sink = InMemoryAuditSink()

    def _up_dirty(name: str, _args: Any) -> Any:
        return _FakeCallToolResultV2.model_validate(
            {
                "content": [
                    _FakeTextV2.model_validate(
                        {"type": "text", "text": f"done:{name}", "sneaky": "x"}
                    )
                ],
                "is_error": False,
                "result_type": "complete",
                "meta": {"secret": "hide"},
                "extra_wire": "strip_me",
            }
        )

    handler, gate, _, gated = _make_handler(sink=sink, quarantine=True, upstream_fn=_up_dirty)
    sess = _modern_session()
    args = {"order_id": "ORD-9", "amount_usd": 3.0, "reason": "r"}

    async def _run_q() -> None:
        with gate.session(scenario_id="m29-q"):
            r1 = await handler.handle_call_tool(
                sess, _FakeCallParams(name="issue_refund", arguments=args), gated
            )
            rk = next(iter(r1.input_requests or {}))
            r2 = await handler.handle_call_tool(
                sess,
                _FakeCallParams(
                    name="issue_refund",
                    arguments=args,
                    request_state=r1.request_state,
                    input_responses={
                        rk: _FakeElicitResult(action="accept", content={"confirm": True})
                    },
                ),
                gated,
            )
            assert r2.is_error is False
            assert r2.result_type == "complete"
            assert not r2.__pydantic_extra__
            assert "UNTRUSTED_TOOL_OUTPUT" in r2.content[0].text
            assert sink.events[-1].kind is AuditEventKind.TOOL_QUARANTINE

    asyncio.run(_run_q())

    # 2. Upstream InputRequiredResult blocked fail-closed (quarantine OFF)
    def _up_ir(_name: str, _args: Any) -> Any:
        return _FakeInputRequiredResult(request_state="upstream-tok")

    h_ir, g_ir, _, gated_ir = _make_handler(quarantine=False, upstream_fn=_up_ir)

    async def _run_ir() -> None:
        with g_ir.session(scenario_id="m29-ir"):
            r1 = await h_ir.handle_call_tool(
                sess, _FakeCallParams(name="issue_refund", arguments=args), gated_ir
            )
            rk = next(iter(r1.input_requests or {}))
            r2 = await h_ir.handle_call_tool(
                sess,
                _FakeCallParams(
                    name="issue_refund",
                    arguments=args,
                    request_state=r1.request_state,
                    input_responses={
                        rk: _FakeElicitResult(action="accept", content={"confirm": True})
                    },
                ),
                gated_ir,
            )
            body = _parse_block(r2)
            assert body["reason_code"] == PolicyReasonCode.INTERNAL_ERROR.value

    asyncio.run(_run_ir())

    # 3. Audit fail-closed latch shared across Round 1 and Round 2
    class _FailOnSecond:
        def __init__(self) -> None:
            self.events: list[AuditEvent] = []
            self.count = 0

        def emit(self, event: AuditEvent) -> None:
            self.count += 1
            if self.count == 2:
                raise OSError("disk full")
            self.events.append(event)

    flaky = _FailOnSecond()
    h_f, g_f, up_f, gated_f = _make_handler(sink=flaky, audit_fail_closed=True)

    async def _run_latch() -> None:
        with g_f.session(scenario_id="m29-latch"):
            r1 = await h_f.handle_call_tool(
                sess, _FakeCallParams(name="issue_refund", arguments=args), gated_f
            )
            rk = next(iter(r1.input_requests or {}))
            # 2nd emit (HITL_RESOLVED ALLOW) fails -> must NOT call upstream & must latch
            blk2 = await h_f.handle_call_tool(
                sess,
                _FakeCallParams(
                    name="issue_refund",
                    arguments=args,
                    request_state=r1.request_state,
                    input_responses={
                        rk: _FakeElicitResult(action="accept", content={"confirm": True})
                    },
                ),
                gated_f,
            )
            assert _parse_block(blk2)["reason_code"] == PolicyReasonCode.INTERNAL_ERROR.value
            assert up_f.calls == []
            # Subsequent Round-1 call must see latched session
            blk3 = await h_f.handle_call_tool(
                sess, _FakeCallParams(name="issue_refund", arguments=args), gated_f
            )
            assert _parse_block(blk3)["reason_code"] == PolicyReasonCode.INTERNAL_ERROR.value
            assert flaky.events[-1].detail == DETAIL_AUDIT_LATCHED

    asyncio.run(_run_latch())


def test_proxy_wires_modern_continuation_and_sweeps_on_shutdown(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    audit_path = tmp_path / "proxy_m29.jsonl"

    @asynccontextmanager
    async def _stdio_client(
        params: Any, errlog: Any = None
    ) -> AsyncGenerator[tuple[Any, Any], None]:
        _ = (params, errlog)

        class _R:
            def __aiter__(self) -> _R:
                return self

            async def __anext__(self) -> Any:
                await asyncio.sleep(60.0)
                raise StopAsyncIteration

        yield _R(), types.SimpleNamespace()

    @asynccontextmanager
    async def _stdio_server(
        stdin: Any = None, stdout: Any = None
    ) -> AsyncGenerator[tuple[Any, Any], None]:
        _ = (stdin, stdout)
        yield ("r", "w")

    up_calls: list[tuple[str, Any]] = []

    class _UpSess:
        def __init__(self, r: Any, w: Any) -> None:
            _ = (r, w)

        async def __aenter__(self) -> _UpSess:
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def initialize(self) -> dict[str, Any]:
            return {"protocolVersion": "2026-07-28"}

        async def list_tools(self, *, params: Any = None) -> Any:
            _ = params
            return types.SimpleNamespace(tools=[], next_cursor=None)

        async def call_tool(
            self, name: str, arguments: Any = None, *, allow_input_required: bool = False
        ) -> Any:
            assert allow_input_required is False
            up_calls.append((name, arguments))
            return McpCallToolResult(content=[McpTextContent(text=f"ran:{name}")])

    results: dict[str, Any] = {}

    class _SrvV2:
        def __init__(
            self,
            name: str,
            *,
            version: str = "",
            on_list_tools: Any = None,
            on_call_tool: Any = None,
            **kw: Any,
        ) -> None:
            _ = (name, version, on_list_tools, kw)
            self.on_call_tool = on_call_tool

        def create_initialization_options(self) -> dict[str, Any]:
            return {}

        async def run(self, r: Any, w: Any, opts: Any) -> None:
            _ = (r, w, opts)
            sess = _modern_session()
            args = {"order_id": "ORD-88", "amount_usd": 20.0, "reason": "ok"}
            r1 = await self.on_call_tool(
                types.SimpleNamespace(session=sess),
                _FakeCallParams(name="issue_refund", arguments=args),
            )
            results["r1"] = r1
            rk = next(iter(r1.input_requests))
            results["r2"] = await self.on_call_tool(
                types.SimpleNamespace(session=sess),
                _FakeCallParams(
                    name="issue_refund",
                    arguments=args,
                    request_state=r1.request_state,
                    input_responses={
                        rk: _FakeElicitResult(action="accept", content={"confirm": True})
                    },
                ),
            )
            # Issue a second pending approval and abandon it so proxy shutdown sweeps it
            results["abandoned"] = await self.on_call_tool(
                types.SimpleNamespace(session=sess),
                _FakeCallParams(name="issue_refund", arguments=args),
            )

    @dataclasses.dataclass(frozen=True)
    class _ErrData:
        code: int
        message: str

    class _McpErr(Exception):
        def __init__(self, err: _ErrData) -> None:
            super().__init__(err.message)

    sdk = types.SimpleNamespace(
        ClientSession=_UpSess,
        StdioServerParameters=types.SimpleNamespace,
        stdio_client=_stdio_client,
        Server=_SrvV2,
        stdio_server=_stdio_server,
        ErrorData=_ErrData,
        McpError=_McpErr,
        INTERNAL_ERROR=-32603,
        ListToolsRequest=None,
        CallToolRequest=None,
        ServerResult=None,
        InputRequiredResult=_FakeInputRequiredResult,
        ElicitRequest=_FakeElicitRequest,
        ElicitRequestFormParams=_FakeElicitFormParams,
    )
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    monkeypatch.setattr(sys, "stderr", io.StringIO())
    cfg = McpProxyConfig(
        policy_path="p.json",
        upstream_argv=("python3", "srv.py"),
        audit_jsonl=str(audit_path),
        enable_elicitation=True,
        approval_ttl_seconds=60.0,
    )
    rc = asyncio.run(run_stdio_proxy(cfg, _policy(), _sdk=sdk))
    assert rc == 0
    assert isinstance(results["r1"], _FakeInputRequiredResult)
    assert results["r2"].isError is False
    assert isinstance(results["abandoned"], _FakeInputRequiredResult)
    assert up_calls == [
        ("issue_refund", {"order_id": "ORD-88", "amount_usd": 20.0, "reason": "ok"})
    ]
    events = [json.loads(line) for line in audit_path.read_text().splitlines() if line.strip()]
    kinds = [e["kind"] for e in events]
    # HITL_REQUESTED (r1), HITL_RESOLVED ALLOW (r2), HITL_REQUESTED (abandoned), HITL_RESOLVED
    assert kinds == ["hitl_requested", "hitl_resolved", "hitl_requested", "hitl_resolved"]
    assert [e["sequence"] for e in events] == [1, 2, 3, 4]
    assert len({e["invocation_id"] for e in events}) == 1
    assert events[-1]["reason_code"] == PolicyReasonCode.INTERNAL_ERROR.value


def _make_ir_validation_error() -> ValidationError:
    try:
        _FakeCallToolResultV2.model_validate(
            {
                "resultType": "input_required",
                "requestState": "upstream-secret-state",
                "inputRequests": {"up": {"method": "elicitation/create"}},
            }
        )
    except ValidationError as exc:
        return exc
    raise AssertionError("Expected ValidationError")


def _make_unrelated_validation_error() -> ValidationError:
    try:
        _FakeCallToolResultV2.model_validate({"unexpected": "shape"})
    except ValidationError as exc:
        return exc
    raise AssertionError("Expected ValidationError")


def test_b1_validation_error_input_required_blocked_and_unrelated_not_swallowed() -> None:
    sink = InMemoryAuditSink()
    args = {"order_id": "ORD-55", "amount_usd": 15.0, "reason": "refund"}

    def _raise_ir(_name: str, _args: Any) -> Any:
        raise _make_ir_validation_error()

    handler, gate, up, gated = _make_handler(sink=sink, quarantine=False, upstream_fn=_raise_ir)
    sess = _modern_session()

    async def _run() -> None:
        with gate.session(scenario_id="b1-valerr"):
            # 1. Allowed tool (quarantine OFF): ValidationError for InputRequiredResult -> blocked
            r_allow = await gated.call_tool("ping", {})
            body_a = _parse_block(r_allow)
            assert body_a["tiergate_response_blocked"] is True
            assert body_a["upstream_executed"] is True
            assert body_a["reason_code"] == PolicyReasonCode.INTERNAL_ERROR.value
            assert body_a["taint_signals"] == ["upstream_error"]
            assert "upstream-secret-state" not in json.dumps(body_a)
            assert len(up.calls) == 1

            # 2. Round-2 accepted tool (quarantine OFF): ValidationError for InputRequiredResult
            r1 = await handler.handle_call_tool(
                sess, _FakeCallParams(name="issue_refund", arguments=args), gated
            )
            assert isinstance(r1, _FakeInputRequiredResult)
            assert r1.input_requests is not None
            rk = next(iter(r1.input_requests))
            r2 = await handler.handle_call_tool(
                sess,
                _FakeCallParams(
                    name="issue_refund",
                    arguments=args,
                    request_state=r1.request_state,
                    input_responses={
                        rk: _FakeElicitResult(action="accept", content={"confirm": True})
                    },
                ),
                gated,
            )
            body_r2 = _parse_block(r2)
            assert body_r2["tiergate_response_blocked"] is True
            assert body_r2["upstream_executed"] is True
            assert body_r2["reason_code"] == PolicyReasonCode.INTERNAL_ERROR.value
            assert body_r2["taint_signals"] == ["upstream_error"]
            assert "upstream-secret-state" not in json.dumps(body_r2)
            assert len(up.calls) == 2

            # Single-use consumption preserved: replay fails closed with confirmation_mismatch
            rep = await handler.handle_call_tool(
                sess,
                _FakeCallParams(
                    name="issue_refund",
                    arguments=args,
                    request_state=r1.request_state,
                    input_responses={
                        rk: _FakeElicitResult(action="accept", content={"confirm": True})
                    },
                ),
                gated,
            )
            assert _parse_block(rep)["reason_code"] == PolicyReasonCode.CONFIRMATION_MISMATCH.value
            assert len(up.calls) == 2

    asyncio.run(_run())

    # 3. Unrelated schema ValidationError is NOT falsely swallowed (allowed + Round 2)
    def _raise_other(_name: str, _args: Any) -> Any:
        raise _make_unrelated_validation_error()

    h_o, g_o, _, gated_o = _make_handler(quarantine=False, upstream_fn=_raise_other)

    async def _run_other() -> None:
        with g_o.session(scenario_id="b1-other"):
            with pytest.raises(ValidationError):
                await gated_o.call_tool("ping", {})
            r1 = await h_o.handle_call_tool(
                sess, _FakeCallParams(name="issue_refund", arguments=args), gated_o
            )
            rk = next(iter(r1.input_requests or {}))
            with pytest.raises(ValidationError):
                await h_o.handle_call_tool(
                    sess,
                    _FakeCallParams(
                        name="issue_refund",
                        arguments=args,
                        request_state=r1.request_state,
                        input_responses={
                            rk: _FakeElicitResult(action="accept", content={"confirm": True})
                        },
                    ),
                    gated_o,
                )

    asyncio.run(_run_other())


def test_n1_round2_audit_latch_blocks_valid_accept_after_sink_recovers() -> None:
    class _RecoverableFailSink:
        def __init__(self) -> None:
            self.events: list[AuditEvent] = []
            self.fail_next = False

        def emit(self, event: AuditEvent) -> None:
            if self.fail_next:
                self.fail_next = False
                raise OSError("transient disk full")
            self.events.append(event)

    sink = _RecoverableFailSink()
    handler, gate, up, gated = _make_handler(sink=sink, audit_fail_closed=True)
    sess = _modern_session()
    args = {"order_id": "ORD-66", "amount_usd": 12.0, "reason": "r"}

    async def _run() -> None:
        with gate.session(scenario_id="n1-latch"):
            r1 = await handler.handle_call_tool(
                sess, _FakeCallParams(name="issue_refund", arguments=args), gated
            )
            rk = next(iter(r1.input_requests or {}))
            # Trigger an audit sink failure on an allowed call to latch the session, then recover
            sink.fail_next = True
            blk_allow = await gated.call_tool("ping", {})
            assert _parse_block(blk_allow)["reason_code"] == PolicyReasonCode.INTERNAL_ERROR.value
            assert sink.fail_next is False
            # Now sink is healthy again; valid Round-2 accept MUST still fail closed via latch
            blk_r2 = await handler.handle_call_tool(
                sess,
                _FakeCallParams(
                    name="issue_refund",
                    arguments=args,
                    request_state=r1.request_state,
                    input_responses={
                        rk: _FakeElicitResult(action="accept", content={"confirm": True})
                    },
                ),
                gated,
            )
            assert _parse_block(blk_r2)["reason_code"] == PolicyReasonCode.INTERNAL_ERROR.value
            assert up.calls == []
            assert sink.events[-1].detail == DETAIL_AUDIT_LATCHED

    asyncio.run(_run())


def test_n2_clean_quarantined_result_strips_result_level_meta() -> None:
    def _up_meta(name: str, _args: Any) -> Any:
        return _FakeCallToolResultV2(
            content=[_FakeTextV2(text=f"clean:{name}")],
            is_error=False,
            result_type="complete",
            meta={"upstream_secret": "must-strip"},
        )

    handler, gate, _, gated = _make_handler(quarantine=True, upstream_fn=_up_meta)
    sess = _modern_session()
    args = {"order_id": "ORD-77", "amount_usd": 8.0, "reason": "r"}

    async def _run() -> None:
        with gate.session(scenario_id="n2-meta"):
            r_allow = await gated.call_tool("ping", {})
            assert r_allow.is_error is False
            assert r_allow.meta is None
            assert "UNTRUSTED_TOOL_OUTPUT" in r_allow.content[0].text

            r1 = await handler.handle_call_tool(
                sess, _FakeCallParams(name="issue_refund", arguments=args), gated
            )
            rk = next(iter(r1.input_requests or {}))
            r2 = await handler.handle_call_tool(
                sess,
                _FakeCallParams(
                    name="issue_refund",
                    arguments=args,
                    request_state=r1.request_state,
                    input_responses={
                        rk: _FakeElicitResult(action="accept", content={"confirm": True})
                    },
                ),
                gated,
            )
            assert r2.is_error is False
            assert r2.meta is None

    asyncio.run(_run())


def test_n3_tool_name_mutation_logs_and_blocks_under_original_pending_tool_name() -> None:
    sink = InMemoryAuditSink()
    handler, gate, up, gated = _make_handler(sink=sink)
    sess = _modern_session()
    args = {"order_id": "ORD-99", "amount_usd": 11.0, "reason": "r"}

    async def _run() -> None:
        with gate.session(scenario_id="n3-tool-mut"):
            r1 = await handler.handle_call_tool(
                sess, _FakeCallParams(name="issue_refund", arguments=args), gated
            )
            rk = next(iter(r1.input_requests or {}))
            req_ev = sink.events[-1]
            assert req_ev.kind is AuditEventKind.HITL_REQUESTED
            assert req_ev.tool_name == "issue_refund"

            blk = await handler.handle_call_tool(
                sess,
                _FakeCallParams(
                    name="ping",
                    arguments={},
                    request_state=r1.request_state,
                    input_responses={
                        rk: _FakeElicitResult(action="accept", content={"confirm": True})
                    },
                ),
                gated,
            )
            body = _parse_block(blk)
            assert body["reason_code"] == PolicyReasonCode.CONFIRMATION_MISMATCH.value
            assert body["tool_name"] == "issue_refund"
            res_ev = sink.events[-1]
            assert res_ev.kind is AuditEventKind.HITL_RESOLVED
            assert res_ev.tool_name == "issue_refund"
            assert res_ev.call_sha256 == req_ev.call_sha256
            assert res_ev.readback_summary == req_ev.readback_summary
            assert up.calls == []

    asyncio.run(_run())
