"""Single-round 2026-07-28 SEP-2322 InputRequiredResult Continuation Elicitation."""

from __future__ import annotations

import asyncio
import base64
import copy
import hashlib
import hmac
import json
import math
import re
import secrets
import time
import types
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, cast

from pydantic import ValidationError

from tiergate import audit as au
from tiergate import guard as gd
from tiergate import models as m
from tiergate.adapters.mcp import gate as mcp_gate
from tiergate.guard.loader import is_clean_str
from tiergate.mcp_ext import surfaces as surf

MAX_PENDING_ELICITATIONS = 256
_VER_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SKEW_US, _MISSING = 5_000_000, object()
_AK, _V, _RC = au.AuditEventKind, m.PolicyGateVerdict, m.PolicyReasonCode
_IE, _AR, _CM, _CE = (
    _RC.INTERNAL_ERROR,
    _RC.APPROVAL_REJECTED,
    _RC.CONFIRMATION_MISMATCH,
    _RC.CONFIRMATION_EXPIRED,
)
_D, _NM = au.REASON_CODE_DEFAULT_DETAILS, (None, None, None, None)
_EL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "confirm": {
            "type": "boolean",
            "title": "Confirm tool call",
            "description": "Set to true to approve execution of this exact verified tool call.",
        }
    },
    "required": ["confirm"],
}


@dataclass(frozen=True, slots=True)
class _Pending:
    req_key: str
    tool_name: str
    hm: tuple[str, str, str, str | None]  # (sha, readback, issued_utc, expires_utc)
    ut: str | None
    issued_us: int
    expires_us: int | None
    deadline: float
    sess: Any


def _attr(obj: Any, key: str, default: Any = None) -> Any:
    return cast(Any, surf)._attr(obj, key, default)


def _dual(obj: Any, snake: str, camel: str) -> Any:
    if (v := _attr(obj, snake, _MISSING)) is not _MISSING and v is not None:
        return v
    return _attr(obj, camel)


def _build_ir(sdk: Any, rk: str, msg: str, tok: str) -> Any:
    mt = cast(Any, surf)._mcp_type
    ir, er, fp = (
        mt(sdk, "InputRequiredResult"),
        mt(sdk, "ElicitRequest"),
        mt(sdk, "ElicitRequestFormParams"),
    )
    sc = copy.deepcopy(_EL_SCHEMA)
    if ir and er and fp:
        p = fp(mode="form", message=msg, requested_schema=sc)
        return ir(
            result_type="input_required", input_requests={rk: er(params=p)}, request_state=tok
        )
    req = types.SimpleNamespace(
        method="elicitation/create",
        params=types.SimpleNamespace(mode="form", message=msg, requested_schema=sc),
    )
    return types.SimpleNamespace(
        result_type="input_required", input_requests={rk: req}, request_state=tok
    )


def _has_form(session: Any) -> bool:
    caps = getattr(session, "client_capabilities", _MISSING)
    if caps is _MISSING:
        caps = getattr(getattr(session, "client_params", None), "capabilities", None)
    el = getattr(caps, "elicitation", None) if caps is not None else None
    return el is not None and (
        getattr(el, "form", None) is not None or getattr(el, "url", None) is None
    )


class ContinuationElicitationHandler:
    """Single-round 2026-07-28 SEP-2322 InputRequiredResult handler with stdlib HMAC."""

    def __init__(
        self,
        gate: Any,
        upstream: Any,
        sdk: Any,
        *,
        ttl_seconds: float = 120.0,
        monotonic_clock: Callable[[], float] | None = None,
    ) -> None:
        t = float(ttl_seconds) if not isinstance(ttl_seconds, bool) else 0.0
        if not math.isfinite(t) or t <= 0.0:
            raise ValueError("ttl_seconds must be a positive finite number")
        self._gate, self._guard, self._up, self._sdk = gate, gate._guard, upstream, sdk
        self._ttl, self._ttl_us = t, round(t * 1_000_000)
        self._mono = time.monotonic if monotonic_clock is None else monotonic_clock
        self._secret, self._lock = secrets.token_bytes(32), asyncio.Lock()
        self._pending: dict[str, _Pending] = {}

    @staticmethod
    def is_modern_session(session: Any) -> bool:
        """Return True iff the session negotiated MCP protocol version >= 2026-07-28."""
        if session is None:
            return False
        pv = _dual(session, "protocol_version", "protocolVersion")
        if pv is None and (cp := getattr(session, "client_params", None)) is not None:
            pv = _dual(cp, "protocol_version", "protocolVersion")
        return isinstance(pv, str) and bool(_VER_RE.fullmatch(pv)) and pv >= "2026-07-28"

    def _mac(self, eid: str) -> str:
        raw = hmac.new(self._secret, f"tg1.{eid}".encode("ascii"), hashlib.sha256).digest()
        return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")

    def _verify(self, token: object) -> str | None:
        if not isinstance(token, str) or not (0 < len(token) <= 512) or not token.isascii():
            return None
        ps = token.split(".")
        if len(ps) != 3 or ps[0] != "tg1" or not ps[1] or not ps[2]:
            return None
        return ps[1] if hmac.compare_digest(ps[2], self._mac(ps[1])) else None

    def _blk(
        self, n: str, rc: m.PolicyReasonCode, hm: tuple[Any, ...] = _NM, ut: str | None = None
    ) -> Any:
        dec = m.PolicyGateDecision(tool_name=n, verdict=_V.DENY, reason_code=rc, detail=_D[rc])
        err = gd.ToolPolicyDeniedError(
            dec, readback_summary=hm[1], unverified_agent_text=ut, call_sha256=hm[0]
        )
        return self._gate._blocked(err)

    def _deny(
        self,
        s: Any,
        n: str,
        rc: m.PolicyReasonCode,
        hm: tuple[Any, ...] = _NM,
        ut: str | None = None,
        *,
        kind: au.AuditEventKind = _AK.HITL_RESOLVED,
        det: str | None = None,
    ) -> Any:
        self._guard._emit(s, kind, n, _V.DENY, rc, hm, det)
        return self._blk(n, rc, hm, ut)

    def _emit_for(self, ent: _Pending, rc: m.PolicyReasonCode) -> None:
        st, ep = (ent.sess, False) if not ent.sess.closed else self._guard._acquire()
        try:
            self._guard._emit(st, _AK.HITL_RESOLVED, ent.tool_name, _V.DENY, rc, ent.hm)
        finally:
            self._guard._close_call(st, ep)

    async def shutdown_sweep(self) -> None:
        """Emit HITL_RESOLVED for all abandoned pending entries on proxy teardown."""
        async with self._lock:
            now_m, entries = self._mono(), list(self._pending.values())
            self._pending.clear()
        for ent in entries:
            self._emit_for(ent, _CE if now_m > ent.deadline else _IE)

    async def _call_up(self, cn: str, va: dict[str, m.JsonValue]) -> Any:
        fn = self._up.call_tool
        has_air = cast(Any, surf)._has_kw(fn, "allow_input_required")
        res = await (
            fn(cn, arguments=va, allow_input_required=False) if has_air else fn(cn, arguments=va)
        )
        if _dual(res, "result_type", "resultType") == "input_required":
            raise RuntimeError("Server returned InputRequiredResult")
        return res

    async def handle_call_tool(self, session: Any, params: Any, gated_upstream: Any) -> Any:
        """Handle a 2026-07-28 tools/call request (Round 1 issue or Round 2 retry)."""
        name, args = _attr(params, "name"), _attr(params, "arguments")
        rs = _dual(params, "request_state", "requestState")
        ir = _dual(params, "input_responses", "inputResponses")
        if rs is not None or ir is not None:
            return await self._round2(name, args, rs, ir)
        ok_n, g = is_clean_str(name), self._guard
        n = cast(str, name) if ok_n else "<invalid>"
        dec, sjson, rb, ut, sha = cast(Any, gd)._eval_call(
            g._policy, g._q, n, ok_n, args, False, True
        )
        if dec.verdict is not _V.REQUIRE_APPROVAL or sjson is None or sha is None or rb is None:
            return await gated_upstream.call_tool(name, args)
        s, ep = g._acquire()
        try:
            m0 = (sha, rb, None, None)
            if g._fc and s.err is not None:
                return self._deny(
                    s, n, _IE, m0, ut, kind=_AK.POLICY_GATE, det=au.DETAIL_AUDIT_LATCHED
                )
            if not _has_form(session):
                return self._deny(s, n, _AR, m0, ut)
            if (clk := g._now(self._ttl_us)) is None:
                return self._deny(s, n, _IE, m0, ut, kind=_AK.POLICY_GATE)
            iu_i, iu_s, eu_i, eu_s = clk
            hm = (sha, rb, iu_s, eu_s)
            ex = f" [expires: {eu_s}]" if eu_s else ""
            vb = f"Approve {rb} [sha256:{sha[:12]}]{ex}\nReason: {_D[dec.reason_code]}"
            if len(vb) > 1024:
                return self._deny(s, n, _IE, hm, ut)
            rem = 1024 - len(vb) - 1
            msg = (
                f"{vb}\n{ut if len(ut) <= rem else f'{ut[: rem - 3]}...'}"
                if ut and rem >= 32
                else vb
            )
            async with self._lock:
                now_m = self._mono()
                for eid in [k for k, v in self._pending.items() if v.deadline <= now_m]:
                    self._emit_for(self._pending.pop(eid), _CE)
                if len(self._pending) >= MAX_PENDING_ELICITATIONS:
                    return self._deny(s, n, _IE, hm, ut)
                eid, rk = secrets.token_urlsafe(18), f"tg_confirm_{secrets.token_hex(8)}"
                if not g._emit(s, _AK.HITL_REQUESTED, n, _V.REQUIRE_APPROVAL, dec.reason_code, hm):
                    return self._blk(n, _IE, hm, ut)
                self._pending[eid] = _Pending(rk, n, hm, ut, iu_i, eu_i, now_m + self._ttl, s)
            return _build_ir(self._sdk, rk, msg, f"tg1.{eid}.{self._mac(eid)}")
        finally:
            g._close_call(s, ep)

    async def _round2(self, name: Any, args: Any, rs: Any, ir: Any) -> Any:
        ok_n, g = is_clean_str(name), self._guard
        n = cast(str, name) if ok_n else "<invalid>"
        s, ep = g._acquire()
        try:
            if g._fc and s.err is not None:
                return self._deny(s, n, _IE, kind=_AK.POLICY_GATE, det=au.DETAIL_AUDIT_LATCHED)
            if (eid := self._verify(rs)) is None:
                return self._deny(s, n, _CM)
            async with self._lock:
                ent = self._pending.pop(eid, None)
            if ent is None:
                return self._deny(s, n, _CM)
            hm, ut, sha0 = ent.hm, ent.ut, ent.hm[0]
            dec, sjson, _, _, sha = cast(Any, gd)._eval_call(
                g._policy, g._q, n, ok_n, args, False, True
            )
            if (
                n != ent.tool_name
                or sha is None
                or not isinstance(sjson, str)
                or not hmac.compare_digest(sha, sha0)
                or dec.verdict is not _V.REQUIRE_APPROVAL
            ):
                return self._deny(s, ent.tool_name, _CM, hm, ut)
            ok_m = isinstance(ir, Mapping) and set(cast(Mapping[Any, Any], ir)) == {ent.req_key}
            resp = cast(Mapping[Any, Any], ir)[ent.req_key] if ok_m else None
            is_r = ("roots" in resp) if isinstance(resp, Mapping) else hasattr(resp, "roots")
            act = None if (resp is None or is_r) else _attr(resp, "action")
            if act in ("decline", "cancel"):
                return self._deny(s, n, _AR, hm, ut)
            exp = self._mono() > ent.deadline
            if not exp and ent.expires_us is not None:
                if (clk := g._now()) is None:
                    return self._deny(s, n, _IE, hm, ut)
                exp = clk[0] > ent.expires_us or (ent.issued_us - clk[0]) > _SKEW_US
            if exp:
                return self._deny(s, n, _CE, hm, ut)
            c = _attr(resp, "content") if act == "accept" else None
            cm = cast(Mapping[Any, Any], c) if isinstance(c, Mapping) else None
            if (
                act != "accept"
                or not cm
                or set(cm) != {"confirm"}
                or type(cm["confirm"]) is not bool
            ):
                return self._deny(s, n, _IE, hm, ut)
            if not cm["confirm"]:
                return self._deny(s, n, _AR, hm, ut)
            if not g._emit(
                s,
                _AK.HITL_RESOLVED,
                n,
                _V.ALLOW,
                _RC.MUTATING_ACTION_REQUIRES_APPROVAL,
                hm,
                au.DETAIL_HITL_VERIFIED,
            ):
                return self._blk(n, _IE, hm, ut)
            va = cast(dict[str, m.JsonValue], json.loads(sjson))
            if self._gate._rq:
                return await self._gate._exec_client_q(s, n, va, sha0, self._call_up)
            try:
                raw = await self._call_up(n, va)
            except (RuntimeError, ValidationError) as exc:
                if cast(Any, mcp_gate)._is_ir_exc(exc):
                    det = au.DETAIL_RESPONSE_QUARANTINE_UPSTREAM_ERROR
                    return self._gate._pmk(n, _IE, det, sha0, ("upstream_error",))
                raise
            return cast(Any, mcp_gate)._qcopy(raw, result_type="complete")
        finally:
            g._close_call(s, ep)
