"""Standalone Policy Document loader and framework-agnostic Tool Guard (ADR-0007)."""

from __future__ import annotations

import hashlib
import inspect
import json
import threading
import time
import types
from collections.abc import Awaitable, Callable, Collection, Mapping
from contextlib import AbstractAsyncContextManager, AbstractContextManager
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta
from functools import partial, wraps
from itertools import count
from typing import Annotated, Any, Union, cast, get_args, get_origin, overload

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from tiergate import audit as au
from tiergate import models as m
from tiergate.guard.loader import get_omittable_fields, is_clean_str, req
from tiergate.guard.loader import load_policy_bundle as load_policy_bundle
from tiergate.guard.loader import load_tool_policy as load_tool_policy
from tiergate.guard.loader import loads_policy_bundle as loads_policy_bundle
from tiergate.guard.loader import loads_tool_policy as loads_tool_policy
from tiergate.guard.surfaces import PolicyBundle as PolicyBundle
from tiergate.guard.surfaces import PromptPolicy as PromptPolicy
from tiergate.guard.surfaces import PromptRule as PromptRule
from tiergate.guard.surfaces import ResourcePolicy as ResourcePolicy
from tiergate.guard.surfaces import SurfaceDecision as SurfaceDecision
from tiergate.guard.surfaces import canonicalize_uri as canonicalize_uri
from tiergate.guard.surfaces import evaluate_prompt as evaluate_prompt
from tiergate.guard.surfaces import evaluate_resource as evaluate_resource
from tiergate.policies import ToolPolicy, ToolRule, evaluate_tool_policy_detailed
from tiergate.policies.models import serialized_field_candidates as _sfc

_EPOCH, _SKEW_US, _UNSET = datetime(1970, 1, 1, tzinfo=UTC), 5_000_000, object()
_NM, _V, _RC = (None, None, None, None), m.PolicyGateVerdict, m.PolicyReasonCode
_AK, _D = au.AuditEventKind, au.REASON_CODE_DEFAULT_DETAILS
_MARA, _LAT = _RC.MUTATING_ACTION_REQUIRES_APPROVAL, au.DETAIL_AUDIT_LATCHED
_E1 = "timestamp_utc sequence kind scenario_id invocation_id tool_name verdict reason_code"
_E2 = "call_sha256 readback_summary issued_at_utc expires_at_utc taint_signals detail"
_EK = (*_E1.split(), *_E2.split())
_R1 = "tool_name readback_summary unverified_agent_text call_sha256"
_RK = (*_R1.split(), "issued_at_utc", "expires_at_utc", "reason_code", "invocation_id")


def _dec(n: str, v: m.PolicyGateVerdict, rc: m.PolicyReasonCode) -> m.PolicyGateDecision:
    return m.PolicyGateDecision(tool_name=n, verdict=v, reason_code=rc, detail=_D[rc])


def _derr(n: str, rc: m.PolicyReasonCode, **kw: str | None) -> ToolPolicyDeniedError:
    k = {"readback_summary": kw.get("rb"), "unverified_agent_text": kw.get("ut")}
    return ToolPolicyDeniedError(_dec(n, _V.DENY, rc), call_sha256=kw.get("sha"), **k)


class ApprovalRequest(BaseModel):
    """Frozen, secret-redacted human approval request for ToolGuard."""

    model_config = ConfigDict(frozen=True, extra="forbid", regex_engine="python-re")
    tool_name: m.NonEmptyStr
    readback_summary: Annotated[str, Field(max_length=512)]
    unverified_agent_text: Annotated[str, Field(max_length=512)] | None = None
    call_sha256: Annotated[str, Field(pattern=r"\A[0-9a-f]{64}\Z")]
    issued_at_utc: str
    expires_at_utc: str | None = None
    reason_code: m.PolicyReasonCode
    invocation_id: m.NonEmptyStr

    @field_validator("issued_at_utc", "expires_at_utc")
    @classmethod
    def _val(cls, v: str | None) -> str | None:
        req(v is None or au.parse_strict_utc_iso(v) is not None, "Bad UTC ISO-8601")
        return v


type SyncApprovalHandler = Callable[[ApprovalRequest], bool]
type AsyncApprovalHandler = Callable[[ApprovalRequest], Awaitable[bool]]
type ApprovalHandler = SyncApprovalHandler | AsyncApprovalHandler


class ToolPolicyBlockedError(Exception):
    """Fail-closed exception carrying sanitized PolicyGateDecision and read-back metadata."""

    def __init__(
        self,
        decision: m.PolicyGateDecision,
        *,
        readback_summary: str | None = None,
        unverified_agent_text: str | None = None,
        call_sha256: str | None = None,
    ) -> None:
        self.decision = _dec(decision.tool_name, decision.verdict, decision.reason_code)
        self.readback_summary = readback_summary
        self.unverified_agent_text, self.call_sha256 = unverified_agent_text, call_sha256
        super().__init__(f"{self.decision.tool_name}: {self.decision.detail}")


class ToolPolicyDeniedError(ToolPolicyBlockedError):
    """Raised when ToolGuard blocks a tool call with a DENY verdict."""


class ToolApprovalRequiredError(ToolPolicyBlockedError):
    """Raised when ToolGuard requires approval and no approval_handler is configured."""


def _is_async(o: object) -> bool:
    while isinstance(o, partial):
        o = o.func
    obj = callable(o) and not inspect.isclass(o) and not inspect.isroutine(o)
    c: object = type(o).__call__ if obj else o
    return inspect.iscoroutinefunction(c) or inspect.isasyncgenfunction(c)


def _is_list(a: Any) -> bool:
    o, g = get_origin(a), get_args(a)
    if o in (types.UnionType, Union):
        return len(nn := [x for x in g if x is not type(None)]) == 1 and _is_list(nn[0])
    return _is_list(g[0]) if o is Annotated else (a is list or o is list)


def _norm_ttl(raw: object) -> int | None:
    if raw is None:
        return None
    req(not isinstance(raw, bool) and isinstance(raw, (int, float)), "Bad approval_ttl_seconds")
    try:
        us = round(float(cast(int | float, raw)) * 1_000_000)
        req(us >= 1 and timedelta(microseconds=us), "approval_ttl_seconds out of range")
        return us
    except (OverflowError, ValueError) as exc:
        raise ValueError("approval_ttl_seconds out of range") from exc


def _inspect_fn(fn: object) -> inspect.Signature:
    req(callable(fn) and not inspect.isclass(fn), "ToolGuard requires a callable", TypeError)
    try:
        sig = inspect.signature(cast(Callable[..., Any], fn))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Cannot inspect callable signature: {exc}") from exc
    for p in sig.parameters.values():
        req(p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD), f"Forbids *args/**kwargs ({p.name})")
        req(p.name != "tool_context", "ToolGuard forbids 'tool_context'; use TiergateAdkPlugin")
    return sig


def _prep(fn: Any, a: Any, kw: Any, sig: Any, tn: Any, pol: ToolPolicy) -> Any:
    s = _inspect_fn(fn) if sig is None else sig
    name = getattr(fn, "__name__", None) if tn is _UNSET else tn
    try:
        b = s.bind(*a, **kw)
        rule = pol.rules.get(cast(str, name)) if is_clean_str(name) else None
        sup, om = frozenset(b.arguments), get_omittable_fields(rule.args_model) if rule else ()
        b.apply_defaults()
        raw = {k: v for k, v in b.arguments.items() if k in sup or k not in om or v is not None}
        return s, name, raw
    except TypeError:
        return s, name, None


def bind_callable_args(
    sig: inspect.Signature, va: Mapping[str, Any], rule: ToolRule | None, rk: Collection[str] = ()
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    cm, ps = _sfc(rule.args_model) if rule else {}, list(sig.parameters.values())
    ex = {p.name for p in ps if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)}
    po = [p.name for p in ps if p.kind is p.POSITIONAL_ONLY]
    has_kw, rks, bm = any(p.kind is p.VAR_KEYWORD for p in ps), frozenset(rk), dict[str, Any]()
    for sk, val in va.items():
        cs = cm.get(sk, (sk,))
        ms = [c for c in cs if c in ex]
        req(len(ms) <= 1, f"Ambiguous parameter mapping for {sk!r}: {ms}")
        req(bool(ms) or has_kw, f"Unmappable validated argument {sk!r}")
        tk = ms[0] if ms else (rm[0] if len(rm := [c for c in cs if c in rks]) == 1 else sk)
        req(tk not in bm, f"Duplicate target parameter {tk!r}")
        bm[tk] = val
    req(not any(po[i] in bm and po[i - 1] not in bm for i in range(1, len(po))), "Pos-only gap")
    pos = [bm.pop(pn) for pn in po if pn in bm]
    try:
        sig.bind(*pos, **bm)
    except TypeError as exc:
        raise ValueError(f"Cannot bind validated arguments: {exc}") from exc
    return tuple(pos), bm


def _eval_call(pol: ToolPolicy, q: Any, n: str, ok_n: bool, raw: Any, bf: bool, nae: bool) -> Any:
    sv = (_dec(n, _V.DENY, _RC.SCHEMA_VIOLATION), None, None, None, None)
    ao: object = {} if (nae and raw is None) else raw
    if not ok_n or bf or not isinstance(ao, Mapping):
        return sv
    am, rule = cast(Mapping[object, object], ao), pol.rules.get(n)
    om = get_omittable_fields(rule.args_model) if rule else frozenset[str]()
    if not (q and q.is_tainted) and rule and rule.verdict is not _V.DENY:
        for f, fi in rule.args_model.model_fields.items():
            if (v := am.get(f)) is not None and type(v) is not list and _is_list(fi.annotation):
                return sv
    try:
        if not (q and q.is_tainted) and rule and rule.verdict is not _V.DENY:
            _sfc(rule.args_model)
        call = m.ToolCall(name=n, arguments=cast(Mapping[str, Any], am))
    except (ValidationError, ValueError, TypeError, RecursionError):
        return sv
    ev = evaluate_tool_policy_detailed(call, policy=pol, quarantine=q)
    dec = _dec(n, ev.decision.verdict, ev.decision.reason_code)
    if ev.validated_json_args is None:
        return dec, None, None, None, None
    uk = rule.resolved_unverified_text_arg_keys if rule is not None else frozenset[str]()
    va = cast(Mapping[str, object], ev.validated_json_args)
    kept = {k: v for k, v in va.items() if k not in om or k in am} if om else va
    snap = au.freeze_json_mapping(kept)
    sha = hashlib.sha256(m.canonical_json_dumps({"tool_name": n, "arguments": snap}).encode())
    rb = au.format_readback_summary(n, snap, unverified_text_keys=uk)
    ut = au.format_unverified_agent_text(snap, uk)
    return dec, m.canonical_json_dumps(snap), rb, ut, sha.hexdigest()


class _S:
    __slots__ = ("closed", "err", "iid", "seq", "sid")

    def __init__(self, iid: str, sid: str, err: str | None = None) -> None:
        self.iid, self.sid, self.closed, self.seq, self.err = iid, sid, False, count(1), err


class GuardSession(AbstractContextManager[str], AbstractAsyncContextManager[str]):
    """Sync + async context manager pinning one active ToolGuard session invocation_id."""

    def __init__(self, iid: str | None, enter: Callable[[], tuple[str, Any]]) -> None:
        self._iid, self._enter, self._exit_cb, self._done = iid, enter, cast(Any, None), False

    @property
    def invocation_id(self) -> str:
        req(self._iid is not None, "GuardSession not entered", RuntimeError)
        return cast(str, self._iid)

    def __enter__(self) -> str:
        req(not self._done, "GuardSession cannot be re-entered", RuntimeError)
        self._done, (self._iid, self._exit_cb) = True, self._enter()
        return self._iid

    def __exit__(self, *a: object) -> None:
        cb, self._exit_cb = self._exit_cb, None
        _ = (a, cb() if cb is not None else None)

    async def __aenter__(self) -> str:
        return self.__enter__()

    async def __aexit__(self, *a: object) -> None:
        self.__exit__(*a)


class ToolGuard:
    """Framework-agnostic runtime Tool Guard with approval TTL and fail-closed AuditSink latch."""

    def __init__(
        self,
        policy: ToolPolicy,
        *,
        approval_handler: ApprovalHandler | None = None,
        approval_ttl_seconds: float | None = None,
        audit_sink: au.AuditSink | None = None,
        audit_fail_closed: bool = True,
        clock: Callable[[], float] | None = None,
        scenario_id: str = "tool-guard",
        quarantine: m.QuarantinedTicket | None = None,
        max_active_sessions: int = 1_024,
    ) -> None:
        r: list[object] = [policy, audit_fail_closed, quarantine, approval_handler, clock]
        req(isinstance(r[0], ToolPolicy) and isinstance(r[1], bool), "Bad arg type", TypeError)
        req(r[2] is None or isinstance(r[2], m.QuarantinedTicket), "Bad quarantine", TypeError)
        req((r[3] is None or callable(r[3])) and (r[4] is None or callable(r[4])), "Bad", TypeError)
        req(is_clean_str(scenario_id), "Invalid scenario_id")
        req(type(max_active_sessions) is int and max_active_sessions >= 1, "max_active_sessions")
        self._ttl_us = _norm_ttl(approval_ttl_seconds)
        self._sink = au.validate_audit_sink(audit_sink) if audit_sink is not None else None
        self._policy, self._handler, self._fc = policy, approval_handler, audit_fail_closed
        self._clock: Callable[[], float] = time.time if clock is None else clock
        self._sid, self._q, self._max = scenario_id, quarantine, max_active_sessions
        self._lock, self._cseq, self._sseq = threading.Lock(), count(1), count(1)
        self._active_sessions: dict[str, _S] = {}
        self._cur: ContextVar[_S | None] = ContextVar(f"tg_{id(self)}", default=None)

    def _now(self, ttl: int | None = None) -> tuple[int, str, int | None, str | None] | None:
        try:
            iu, is_ = au.normalize_utc_timestamp(self._clock())
            eu = None if ttl is None else iu + ttl
            dt = None if eu is None else _EPOCH + timedelta(microseconds=eu)
            return iu, is_, eu, None if dt is None else dt.isoformat(timespec="microseconds")
        except Exception:
            return None

    def _exit_sess(self, st: _S, tok: Any) -> None:
        try:
            self._cur.reset(tok)
        finally:
            st.closed = True
            with self._lock:
                if self._active_sessions.get(st.iid) is st:
                    del self._active_sessions[st.iid]

    def session(
        self, *, invocation_id: str | None = None, scenario_id: str | None = None
    ) -> GuardSession:
        iid0, sid = invocation_id, self._sid if scenario_id is None else scenario_id
        ok = iid0 is None or (is_clean_str(iid0) and not iid0.startswith(("tg-call-", "tg-sess-")))
        req(ok and is_clean_str(sid), "Invalid invocation_id or scenario_id")

        def _enter() -> tuple[str, Any]:
            with self._lock:
                act, iid = self._active_sessions, iid0
                req(iid is None or iid not in act, f"{iid!r} already active")
                req(len(act) < self._max, "Max active sessions", RuntimeError)
                if iid is None:
                    while (iid := f"tg-sess-{next(self._sseq)}") in act:
                        continue
                st = act[iid] = _S(iid, sid)
            return iid, partial(self._exit_sess, st, self._cur.set(st))

        return GuardSession(iid0, _enter)

    def _acquire(self) -> tuple[_S, bool]:
        if (st := self._cur.get()) is not None:
            req(not st.closed, f"Cannot run in closed session {st.iid!r}", RuntimeError)
            return st, False
        with self._lock:
            return _S(f"tg-call-{next(self._cseq)}", self._sid), True

    def _check_latch(self, s: _S, n: str) -> None:
        if self._fc and s.err is not None:
            self._emit(s, _AK.POLICY_GATE, n, _V.DENY, _RC.INTERNAL_ERROR, _NM, _LAT)
            raise _derr(n, _RC.INTERNAL_ERROR)

    def _emit(
        self, s: _S, k: Any, n: str, v: Any, rc: Any, m4: Any = _NM, det: Any = None, tsig: Any = ()
    ) -> bool:
        if self._sink is None:
            return True
        strict, clk = self._fc and det != _LAT, self._now()
        if clk is None and strict:
            s.err = s.err or au.DETAIL_AUDIT_CLOCK_FAILED
            return False
        ts, d = au.FALLBACK_TIMESTAMP_UTC if clk is None else clk[1], _D[rc] if det is None else det
        v1 = (ts, next(s.seq), k, s.sid, s.iid, n, v, rc, *m4, tsig, d)
        try:
            self._sink.emit(au.AuditEvent.model_validate(dict(zip(_EK, v1, strict=True))))
        except Exception:
            if strict:
                s.err = s.err or au.DETAIL_AUDIT_SINK_FAILED
                return False
        return True

    def _emit_quarantine(
        self, s: _S, n: str, sha: str | None, v: m.PolicyGateVerdict, rc: Any, tsig: tuple[str, ...]
    ) -> bool:
        if s.closed or (self._fc and s.err is not None):
            return False
        m4, tq = (sha, None, None, None), _AK.TOOL_QUARANTINE
        return self._emit(s, tq, n, v, rc, m4, au.DETAIL_TOOL_QUARANTINE, tsig)

    def _close_call(self, s: _S, ep: bool) -> None:
        if ep:
            s.closed = True

    def _begin(self, s: _S, tn: Any, r: Any, bf: bool, nae: bool, sy: bool, sig: Any = None) -> Any:
        ok_n, pg = is_clean_str(tn), _AK.POLICY_GATE
        n = cast(str, tn) if ok_n else "<invalid>"
        self._check_latch(s, n)
        rule, q = self._policy.rules.get(n) if ok_n else None, self._q
        if sig and not bf and rule and rule.verdict is not _V.DENY and not (q and q.is_tainted):
            bind_callable_args(sig, dict.fromkeys(_sfc(rule.args_model)), rule)
        dec, sjson, rb, ut, sha = _eval_call(self._policy, self._q, n, ok_n, r, bf, nae)
        m4 = (sha, rb, None, None)
        if dec.verdict is _V.DENY or (dec.verdict is not _V.ALLOW and self._handler is None):
            self._emit(s, pg, n, dec.verdict, dec.reason_code, m4)
            ec = ToolPolicyDeniedError if dec.verdict is _V.DENY else ToolApprovalRequiredError
            raise ec(dec, readback_summary=rb, unverified_agent_text=ut, call_sha256=sha)
        va = cast(dict[str, Any], json.loads(sjson)) if sjson is not None else None
        rk = cast(Collection[str], r.keys()) if isinstance(r, Mapping) else ()
        out_v = bind_callable_args(sig, va, rule, rk) if (sig and va is not None) else va
        if dec.verdict is _V.ALLOW:
            if out_v is None or not self._emit(s, pg, n, _V.ALLOW, dec.reason_code, m4):
                raise _derr(n, _RC.INTERNAL_ERROR, rb=rb, ut=ut, sha=sha)
            return n, out_v, sha
        req(not (sy and _is_async(self._handler)), "Async approval_handler", TypeError)
        clk = self._now(self._ttl_us)
        if clk is None and (self._ttl_us or self._fc):
            self._emit(s, pg, n, _V.DENY, _RC.INTERNAL_ERROR, m4)
            raise _derr(n, _RC.INTERNAL_ERROR, rb=rb, ut=ut, sha=sha)
        iu_i, iu_s, eu_i, eu_s = (0, au.FALLBACK_TIMESTAMP_UTC, None, None) if clk is None else clk
        hm, rv = (sha, rb, iu_s, eu_s), (n, rb, ut, sha, iu_s, eu_s, dec.reason_code, s.iid)
        rq = ApprovalRequest.model_validate(dict(zip(_RK, rv, strict=True)))
        if not self._emit(s, _AK.HITL_REQUESTED, n, _V.REQUIRE_APPROVAL, dec.reason_code, hm):
            raise _derr(n, _RC.INTERNAL_ERROR, rb=rb, ut=ut, sha=sha)
        return n, out_v, rb, sha, self._handler, rq, iu_i, eu_i, hm

    def _finish(self, s: _S, ctx: Any, val: Any, fail: bool) -> Any:
        n, out_v, rb, sha, _, rq, iu, eu, hm = ctx
        req(not s.closed, f"Cannot run in closed session {s.iid!r}", RuntimeError)
        self._check_latch(s, n)
        rv, rc = _V.DENY, _RC.INTERNAL_ERROR
        if not fail and type(val) is bool:
            if not val:
                rc = _RC.APPROVAL_REJECTED
            elif eu is None:
                rv, rc = _V.ALLOW, _MARA
            elif (clk := self._now()) is not None:
                exp = clk[0] > eu or (iu - clk[0]) > _SKEW_US
                rv, rc = (_V.DENY, _RC.CONFIRMATION_EXPIRED) if exp else (_V.ALLOW, _MARA)
        det = au.DETAIL_HITL_VERIFIED if rv is _V.ALLOW else None
        if self._emit(s, _AK.HITL_RESOLVED, n, rv, rc, hm, det) and rv is _V.ALLOW:
            return n, out_v, sha
        ec = _RC.INTERNAL_ERROR if rv is _V.ALLOW else rc
        raise _derr(n, ec, rb=rb, ut=rq.unverified_agent_text, sha=sha)

    def _gate_sync(
        self, tn: Any, raw: Any, bf: bool = False, nae: bool = False, sig: Any = None
    ) -> Any:
        s, ep = self._acquire()
        try:
            if len(out := self._begin(s, tn, raw, bf, nae, True, sig)) == 3:
                return out[:2]
            try:
                res, fail = cast(object, out[4](out[5])), False
            except Exception:
                res, fail = None, True
            if inspect.isawaitable(res):
                _ = inspect.iscoroutine(res) and res.close()
                req(not s.closed, f"Cannot run in closed session {s.iid!r}", RuntimeError)
                self._emit(s, _AK.HITL_RESOLVED, out[0], _V.DENY, _RC.INTERNAL_ERROR, out[8])
                raise TypeError("Sync ToolGuard call received awaitable from approval_handler")
            return self._finish(s, out, res, fail)[:2]
        finally:
            self._close_call(s, ep)

    async def _gate_async(
        self, tn: Any, raw: Any, bf: bool = False, nae: bool = False, **kw: Any
    ) -> Any:
        (s, ep), kept, sig, keep = self._acquire(), False, kw.get("sig"), bool(kw.get("keep"))
        try:
            if len(out := self._begin(s, tn, raw, bf, nae, False, sig)) == 3:
                done = out
            else:
                try:
                    res: object = out[4](out[5])
                    val, fail = (await res if inspect.isawaitable(res) else res), False
                except Exception:
                    val, fail = None, True
                except BaseException:
                    hr = _AK.HITL_RESOLVED
                    if not s.closed:
                        self._emit(s, hr, out[0], _V.DENY, _RC.INTERNAL_ERROR, out[8])
                    raise
                done = self._finish(s, out, val, fail)
            if keep:
                kept = True
                return (*done, s, ep)
            return done[:2]
        finally:
            self._close_call(s, ep and not kept)

    def _run_s(self, fn: Any, a: Any, kw: Any, sig: Any = None, tn: Any = _UNSET) -> Any:
        s, name, raw = _prep(fn, a, kw, sig, tn, self._policy)
        pos, bkw = self._gate_sync(name, raw, bf=raw is None, sig=s)[1]
        return fn(*pos, **bkw)

    async def _run_a(self, fn: Any, a: Any, kw: Any, sig: Any = None, tn: Any = _UNSET) -> Any:
        s, name, raw = _prep(fn, a, kw, sig, tn, self._policy)
        pos, bkw = (await self._gate_async(name, raw, bf=raw is None, sig=s))[1]
        return await res if inspect.isawaitable(res := fn(*pos, **bkw)) else res

    def _wrap[F: Callable[..., Any]](self, fn: F, name: str | None) -> F:
        sig, tn = _inspect_fn(fn), getattr(fn, "__name__", None) if name is None else name
        if _is_async(fn):

            @wraps(fn)
            async def _aw(*a: Any, **kw: Any) -> Any:
                return await self._run_a(fn, a, kw, sig, tn)

            return cast(F, _aw)

        @wraps(fn)
        def _sw(*a: Any, **kw: Any) -> Any:
            return self._run_s(fn, a, kw, sig, tn)

        return cast(F, _sw)

    @overload
    def tool[F: Callable[..., Any]](self, func: F, /) -> F: ...
    @overload
    def tool[F: Callable[..., Any]](self, *, name: str | None = None) -> Callable[[F], F]: ...

    def tool(self, func: Any = None, *, name: str | None = None) -> Any:
        if func is not None:
            req(name is None, "Pass either func or name=..., not both", TypeError)
            return self._wrap(func, None)
        return partial(self._wrap, name=name)

    def call[T](self, func: Callable[..., T], /, *args: Any, **kwargs: Any) -> T:
        return cast(T, self._run_s(func, args, kwargs))

    async def acall[T](
        self, func: Callable[..., Awaitable[T] | T], /, *args: Any, **kwargs: Any
    ) -> T:
        return cast(T, await self._run_a(func, args, kwargs))


def guard_tool[F: Callable[..., Any]](
    policy: ToolPolicy,
    *,
    name: str | None = None,
    approval_handler: ApprovalHandler | None = None,
    approval_ttl_seconds: float | None = None,
    audit_sink: au.AuditSink | None = None,
    audit_fail_closed: bool = True,
    clock: Callable[[], float] | None = None,
    scenario_id: str = "tool-guard",
    quarantine: m.QuarantinedTicket | None = None,
    max_active_sessions: int = 1_024,
) -> Callable[[F], F]:
    """Decorator factory wrapping one callable with a standalone ToolGuard."""
    kw = {k: v for k, v in locals().items() if k not in ("policy", "name")}
    return ToolGuard(policy, **kw).tool(name=name)
