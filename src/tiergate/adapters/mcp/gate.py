"""In-process TiergateMcpGate, Response Quarantine, and Elicitation (ADR-0007/0008)."""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import importlib
import inspect
import math
import re
import types
import weakref
from collections.abc import Awaitable, Callable, Iterable, Mapping, MutableMapping, Sequence
from contextlib import suppress
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial, wraps
from typing import Annotated, Any, Literal, Union, cast, get_args, get_origin, get_type_hints

from pydantic import ValidationError

from tiergate import audit as au
from tiergate import guard as gd
from tiergate import models as m
from tiergate.context import ExternalToolOutput, quarantine_tool_output
from tiergate.policies import ToolPolicy
from tiergate.policies.models import serialized_field_candidates as _sfc

_MCP_ERR = "MCP SDK support requires optional extra tiergate[mcp]: pip install 'tiergate[mcp]'"
_SEAM_ERR = "enable_response_quarantine=True is supported only on wrap_client_session"
_EMPTY, _H_ATTRS = frozenset[int](), ("request_handlers", "_request_handlers")
_V, _RC, _P = m.PolicyGateVerdict, m.PolicyReasonCode, inspect.Parameter
_MAP_T, _REQ_KEYS = (dict, Mapping, MutableMapping), ("tools/call", "CallToolRequest")
_MAP_RE = re.compile(r"^(?:(?:collections\.abc|typing)\.)?(?:[dD]ict|(?:Mutable)?Mapping)(?:\[|$)")
_VER_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_BK1 = "tiergate_blocked tool_name verdict reason_code detail readback_summary"
_BK = (*_BK1.split(), "unverified_agent_text", "call_sha256")
_PK1 = "tiergate_response_blocked upstream_executed tool_name reason_code"
_PK = (*_PK1.split(), "detail", "call_sha256", "taint_signals")
_GK1 = "approval_handler approval_ttl_seconds audit_sink audit_fail_closed"
_GKEYS = frozenset((*_GK1.split(), "clock", "scenario_id", "quarantine", "max_active_sessions"))
_MCP_ATTRS = ("CallToolResult", "TextContent", "CallToolRequest", "ServerResult")
_SV = (_RC.SCHEMA_VIOLATION, au.DETAIL_RESPONSE_QUARANTINE_SCHEMA)
_PI = (_RC.PROMPT_INJECTION_DETECTED, au.DETAIL_RESPONSE_QUARANTINE_TAINT)
_MD = (_RC.POLICY_DENIED, au.DETAIL_RESPONSE_QUARANTINE_MEDIA)
_AF = au.DETAIL_RESPONSE_QUARANTINE_AUDIT_FAILED
_UE = au.DETAIL_RESPONSE_QUARANTINE_UPSTREAM_ERROR
_DK = "is_error structured_content next_cursor requested_schema protocol_version result_type"
_DC = "isError structuredContent nextCursor requestedSchema protocolVersion resultType"
_DF: dict[str, tuple[str, str]] = {s: (c, s) for c, s in zip(_DC.split(), _DK.split(), strict=True)}
_BLK_U: dict[str, Any] = {"is_error": True, "structured_content": None, "result_type": "complete"}
_ED = "Set to true to approve execution of this exact verified tool call."
_EP = {"type": "boolean", "title": "Confirm tool call", "description": _ED}
_EL_S = {"type": "object", "properties": {"confirm": _EP}, "required": ["confirm"]}


@dataclass(frozen=True)
class McpTextContent:
    """Lightweight frozen fallback matching mcp.types.TextContent."""

    type: Literal["text"] = "text"
    text: str = ""


@dataclass(frozen=True)
class McpCallToolResult:
    """Lightweight frozen fallback matching mcp.types.CallToolResult."""

    content: list[McpTextContent]
    isError: bool = False
    structuredContent: Any = None


def _rb(v: object, name: str, d: bool | None = None) -> bool:
    v = d if (v is None and d is not None) else v
    if not isinstance(v, bool):
        raise TypeError(f"{name} must be a bool")
    return v


def _attr(o: Any, k: str, d: Any = None) -> Any:
    return cast(Mapping[str, Any], o).get(k, d) if isinstance(o, Mapping) else getattr(o, k, d)


def _fields(cls: Any) -> Any:
    if (ks := getattr(cls, "model_fields", None)) is not None:
        return ks
    return {f.name for f in dataclasses.fields(cls)} if dataclasses.is_dataclass(cls) else None


def _real_field(o: Any, logical: str) -> str | None:
    c, s = _DF[logical]
    cls: Any = o if isinstance(o, type) else type(o)
    ks: Any = cast(Any, o) if isinstance(o, Mapping) else _fields(cls)
    if ks is not None:
        return s if s in ks else (c if c in ks else None)
    return s if hasattr(cast(Any, o), s) else (c if hasattr(cast(Any, o), c) else None)


def _get_dual(o: Any, logical: str) -> Any:
    return None if (k := _real_field(o, logical)) is None else _attr(o, k)


def _copy_dual(o: Any, **updates: Any) -> Any:
    u = {rk: v for k, v in updates.items() if (rk := _real_field(o, k) if k in _DF else k)}
    if callable(getattr(o, "model_copy", None)):
        return o.model_copy(update=u)
    if dataclasses.is_dataclass(o) and not isinstance(o, type):
        return dataclasses.replace(o, **u)
    if isinstance(o, Mapping):
        return {**cast(Mapping[str, Any], o), **u}
    cp: Any = copy.copy(o)
    for k, v in u.items():
        setattr(cp, k, v)
    return cp


def _qcopy(o: Any, **updates: Any) -> Any:
    if getattr(cp := _copy_dual(o, **updates), "__pydantic_extra__", None):
        object.__setattr__(cp, "__pydantic_extra__", {})
    if getattr(ann := getattr(cp, "annotations", None), "__pydantic_extra__", None):
        cp = _qcopy(cp, annotations=_qcopy(ann))
    return cp


def _load_mcp(*, require: bool = False) -> tuple[Any, Any, Any, Any] | None:
    try:
        v = tuple(getattr(importlib.import_module("mcp.types"), k, None) for k in _MCP_ATTRS)
        if v[0] is not None and v[1] is not None:
            return cast(tuple[Any, Any, Any, Any], v)
    except ImportError as exc:
        if require:
            raise ImportError(_MCP_ERR) from exc
    if require:
        raise ImportError(_MCP_ERR)
    return None


def _pag_params(cursor: str) -> Any:
    try:
        mt = importlib.import_module("mcp.types")
    except ImportError:
        return types.SimpleNamespace(cursor=cursor)
    return getattr(mt, "PaginatedRequestParams", types.SimpleNamespace)(cursor=cursor)


def _head_tail(text: str, avail: int) -> str:
    if avail <= 0:
        return ""
    om = f"[OMITTED {len(text)} chars]"
    if avail <= (ml := len(om) + 2):
        return om if avail >= len(om) else text[:avail]
    h, t = (avail - ml) // 2, avail - ml - (avail - ml) // 2
    return f"{text[:h]}\n[OMITTED {max(0, len(text) - h - t)} chars]\n{text[-t:] if t else ''}"


def _scan_structured(root: Any, cn: str, rem: list[int], sigs: set[str]) -> Any:
    seen, lv = set[int](), [0]

    def _f(p: Any, sig: str) -> Any:
        sigs.add(sig)
        return p

    def _s(s: str) -> Any:
        rem[0] -= len(s)
        if rem[0] < 0:
            return _f(_SV, "structured_text_overflow")
        q = quarantine_tool_output(ExternalToolOutput(tool_name=cn, output_text=s))
        return (sigs.update(q.injection_signals), _PI)[1] if q.is_tainted else None

    def _w(v: Any, d: int) -> Any:
        if d > 16:
            return _f(_SV, "structured_depth_exceeded")
        is_sc = v is None or isinstance(v, (bool, int, float, str))
        if is_sc or (isinstance(v, (Mapping, list, tuple)) and not v):
            if isinstance(v, float) and not math.isfinite(v):
                return _f(_SV, "structured_invalid")
            lv[0] += 1
            if lv[0] > 256:
                return _f(_SV, "structured_leaves_exceeded")
            return _s(v) if isinstance(v, str) else None
        if not isinstance(v, (Mapping, list, tuple)) or (vid := id(cast(object, v))) in seen:
            return _f(_SV, "structured_invalid")
        seen.add(vid)
        try:
            if isinstance(v, Mapping):
                for k, x in cast(Mapping[object, Any], v).items():
                    if not isinstance(k, str):
                        return _f(_SV, "structured_invalid")
                    if e := (_s(k) or _w(x, d + 1)):
                        return e
            else:
                for x in cast(list[Any] | tuple[Any, ...], v):
                    if e := _w(x, d + 1):
                        return e
        finally:
            seen.remove(vid)

    return _w(root, 0)


def _quarantine_res(res: Any, cn: str, mode: str, max_c: int, allow_b: bool) -> Any:
    has_c = ("content" in res) if isinstance(res, Mapping) else hasattr(res, "content")
    raw_c = _attr(res, "content") if has_c else None
    if not isinstance(raw_c, Sequence) or isinstance(raw_c, (str, bytes, bytearray)):
        return None, *_SV, ("unrecognized_result_shape",)
    rem, sigs, items = [max_c], set[str](), list[Any]()

    def _qt(t: str) -> tuple[str, bool]:
        if len(t) > rem[0]:
            sigs.add("response_truncated")
            t, rem[0] = _head_tail(t, rem[0]), 0
        else:
            rem[0] -= len(t)
        q = quarantine_tool_output(ExternalToolOutput(tool_name=cn, output_text=t))
        sigs.update(q.injection_signals)
        return q.wrapped_text, q.is_tainted

    for obj in cast(Sequence[Any], raw_c):
        it = _attr(obj, "type")
        robj: Any = obj if it == "text" else (_attr(obj, "resource") if it == "resource" else None)
        if it in ("text", "resource") and robj is None:
            return None, *_SV, ("unrecognized_result_shape",)
        rt = _attr(robj, "text") if robj is not None else None
        rb = _attr(robj, "blob") if it == "resource" else None
        if it in ("text", "resource") and isinstance(rt, str) and rb is None:
            w, tainted = _qt(rt)
            if tainted and mode == "block":
                return None, *_PI, tuple(sorted(sigs))
            sub = _qcopy(robj, text=w) if it == "resource" else None
            items.append(_qcopy(obj, text=w) if it == "text" else _qcopy(obj, resource=sub))
        elif it == "text":
            return None, *_SV, ("unrecognized_result_shape",)
        elif it in ("image", "audio") or (it == "resource" and rb is not None and rt is None):
            if not allow_b:
                return None, *_MD, ("binary_media_blocked",)
            items.append(_qcopy(obj, resource=_qcopy(robj)) if it == "resource" else _qcopy(obj))
        else:
            return None, *_MD, ("unsupported_content_type",)
    if isinstance(res, Mapping) and "structured_content" in res and "structuredContent" in res:
        return None, *_SV, ("ambiguous_structured_content",)
    sc = _get_dual(res, "structured_content")
    if sc is not None and (e := _scan_structured(sc, cn, rem, sigs)):
        return None, *e, tuple(sorted(sigs))
    u: dict[str, Any] = {"content": items, "result_type": "complete"}
    if (ks := _fields(type(cast(object, res)))) and "meta" in ks:
        u["meta"] = None
    return _qcopy(res, **u), None, None, tuple(sorted(sigs))


def build_mcp_elicitation_handler(
    session_or_getter: Any, *, default_timeout_seconds: float = 120.0
) -> gd.AsyncApprovalHandler:
    """Build opt-in handshake-era (<= 2025-11-25) MCP form Elicitation ApprovalHandler."""
    s0, rt = session_or_getter, cast(object, default_timeout_seconds)
    def_to = float(rt) if not isinstance(rt, bool) and isinstance(rt, (int, float)) else 0.0
    if not math.isfinite(def_to) or def_to <= 0.0:
        raise ValueError("default_timeout_seconds must be a positive finite number")
    is_g = callable(s0) and not (hasattr(s0, "elicit_form") or hasattr(s0, "elicit"))

    async def _approve(req: gd.ApprovalRequest) -> bool:
        try:
            if (sess := s0() if is_g else s0) is None:
                return False
        except LookupError:
            return False
        cp, pv = _attr(sess, "client_params"), _get_dual(sess, "protocol_version")
        pv = _get_dual(cp, "protocol_version") if (pv is None and cp is not None) else pv
        bad_v = not isinstance(pv, str) or not _VER_RE.fullmatch(pv) or pv > "2025-11-25"
        elic = _attr(_attr(cp, "capabilities"), "elicitation") if cp is not None else None
        no_f = elic is None or (_attr(elic, "form") is None and _attr(elic, "url") is not None)
        if bad_v or no_f:
            return False
        fn = getattr(sess, "elicit_form", None)
        if not callable(fn := fn if callable(fn) else getattr(sess, "elicit", None)):
            return False
        exp = f" [expires: {req.expires_at_utc}]" if req.expires_at_utc else ""
        l1 = f"Approve {req.readback_summary} [sha256:{req.call_sha256[:12]}]{exp}"
        vb = f"{l1}\nReason: {au.REASON_CODE_DEFAULT_DETAILS[req.reason_code]}"
        if len(vb) > 1024:
            raise ValueError("Verified elicitation prompt exceeds 1024 chars")
        u, rem = req.unverified_agent_text, 1024 - len(vb) - 1
        msg = f"{vb}\n{u if len(u) <= rem else f'{u[: rem - 3]}...'}" if u and rem >= 32 else vb
        to, pu = def_to, au.parse_strict_utc_iso
        if req.expires_at_utc is not None:
            iu, eu = pu(req.issued_at_utc), pu(req.expires_at_utc)
            to = max(0.001, (eu - iu) / 1_000_000.0) if (iu is not None and eu is not None) else to
        sc, ps = copy.deepcopy(_EL_S), inspect.signature(fn).parameters
        sk = next((k for k in ("requested_schema", "requestedSchema") if k in ps), None)
        coro = cast(Awaitable[Any], fn(message=msg, **{sk: sc}) if sk else fn(msg, sc))
        dl = (loop := asyncio.get_running_loop()).time() + to
        res: Any = await asyncio.wait_for(coro, timeout=to)
        if loop.time() > dl:
            raise TimeoutError("Elicitation exceeded timeout")
        act, c = _attr(res, "action"), _attr(res, "content")
        if act in ("decline", "cancel"):
            return False
        cm = cast(Mapping[str, Any], c) if isinstance(c, Mapping) else None
        if act != "accept" or not cm or set(cm) != {"confirm"} or type(cm["confirm"]) is not bool:
            raise ValueError("Malformed elicitation response")
        return bool(cm["confirm"])

    return _approve


def _is_async(o: object) -> bool:
    while isinstance(o, partial):
        o = o.func
    obj = callable(o) and not inspect.isclass(o) and not inspect.isroutine(o)
    c: object = type(o).__call__ if obj else o
    return inspect.iscoroutinefunction(c) or inspect.isasyncgenfunction(c)


def _h_attr(s: Any) -> str | None:
    return next((a for a in _H_ATTRS if isinstance(getattr(s, a, None), dict)), None)


def _req_parts(r: Any) -> tuple[Any, Any]:
    if hasattr(r, "params"):
        return getattr(r.params, "name", None), getattr(r.params, "arguments", None)
    m0: Any = cast(Mapping[str, Any], r).get("params", r) if isinstance(r, Mapping) else None
    return (_attr(m0, "name"), _attr(m0, "arguments")) if isinstance(m0, Mapping) else (None, None)


def _rep_req(r: Any, n: str, a: dict[str, m.JsonValue]) -> Any:
    if hasattr(r, "params"):
        return _copy_dual(r, params=_copy_dual(r.params, name=n, arguments=a))
    if not isinstance(r, Mapping):
        return r
    rm = cast(Mapping[str, Any], r)
    if isinstance(p := rm.get("params"), Mapping):
        return {**rm, "params": _copy_dual(p, name=n, arguments=a)}
    return {**rm, "name": n, "arguments": a}


def _unwrap_opt(ann: Any) -> Any:
    o, g = get_origin(ann), get_args(ann)
    if o is Annotated:
        return _unwrap_opt(g[0])
    if o in (types.UnionType, Union) and len(nn := [x for x in g if x is not type(None)]) == 1:
        return _unwrap_opt(nn[0])
    return ann


def _is_map_ann(ann: Any) -> bool:
    inner = _unwrap_opt(ann)
    if isinstance(inner, str):
        s = inner.replace(" ", "")
        s = s[9:-1] if (s.startswith("Optional[") and s.endswith("]")) else s
        ps = [p for p in s.split("|") if p != "None"]
        return len(ps) == 1 and bool(_MAP_RE.match(ps[0]))
    return inner in _MAP_T or get_origin(inner) in _MAP_T


def _prep(sig: inspect.Signature, p0: Any, mm: int, ok_d: bool, a: Any, kw: Any) -> Any:
    try:
        (b := sig.bind(*a, **kw)).apply_defaults()
    except TypeError:
        return False, None, True
    if p0 is not None and mm:
        v: Any = b.arguments[p0.name]
        if mm == 1 or isinstance(v, Mapping) or v is None:
            return True, ({} if v is None else cast(Any, v)), False
    raw: dict[str, Any] = dict(b.arguments)
    for p in sig.parameters.values():
        if p.kind is _P.VAR_POSITIONAL and raw.pop(p.name, ()):
            return False, None, True
        if p.kind is _P.VAR_KEYWORD:
            if set(kd := raw.pop(p.name, {})) & set(raw):
                return False, None, True
            raw.update(kd)
    return (False, raw, False) if ok_d else (False, None, True)


def _inv(um: bool, p0: Any, fn: Callable[..., Any], va: Any) -> Any:
    if um and p0 is not None:
        return fn(**{p0.name: va}) if p0.kind is _P.KEYWORD_ONLY else fn(va)
    return fn(*va[0], **va[1])


class _InterceptingHandlers(dict[Any, Any]):
    def __init__(self, existing: Mapping[Any, Any], gid: int, wrap_fn: Any) -> None:
        super().__init__()
        self.gate_id, self._wrap_entry = gid, wrap_fn
        self.update(existing)

    def __setitem__(self, k: Any, v: Any) -> None:
        super().__setitem__(k, self._wrap_entry(k, v))

    def setdefault(self, k: Any, d: Any = None) -> Any:
        return self[k] if k in self else (self.__setitem__(k, d), self[k])[1]

    def update(self, other: Any = (), /, **kwargs: Any) -> None:  # type: ignore[override]
        ps = cast(Mapping[Any, Any], other).items() if isinstance(other, Mapping) else other
        for k, v in (*ps, *kwargs.items()):
            self[k] = v


type _CM = tuple[Any, TiergateMcpGate, bool, bool]
_CLIENT_META: weakref.WeakKeyDictionary[_GatedClientSession, _CM] = weakref.WeakKeyDictionary()


def _is_ir_exc(exc: Exception) -> bool:
    if isinstance(exc, RuntimeError):
        return "inputrequiredresult" in str(exc).lower()
    ks = ("inputRequests", "input_requests", "requestState", "request_state")
    return isinstance(exc, ValidationError) and any(
        isinstance(v := e.get("input"), Mapping)
        and (_get_dual(v, "result_type") == "input_required" or any(k in v for k in ks))
        for e in exc.errors()
    )


class _GatedClientSession:
    def __init__(self, s: Any, g: TiergateMcpGate, rb: bool, fl: bool, ok: frozenset[str]) -> None:
        self._session, self._gate, self._allowed, self._rb, self._fl = s, g, ok, rb, fl
        _CLIENT_META[self] = (s, g, rb, fl)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._session, name)

    async def __aenter__(self) -> _GatedClientSession:
        await self._session.__aenter__()
        return self

    async def __aexit__(self, *ei: object) -> Any:
        return await self._session.__aexit__(*ei)

    async def call_tool(self, name: Any, arguments: Any = None, *a: Any, **kw: Any) -> Any:
        c, air = self._session.call_tool, "allow_input_required"
        with suppress(TypeError, ValueError):
            if air not in kw and air in inspect.signature(c).parameters:
                kw = {**kw, air: False}

        async def _ex(cn: str, va: dict[str, m.JsonValue]) -> Any:
            return await (c(cn, va, *a, **kw) if a else c(cn, arguments=va, **kw))

        g: Any = self._gate
        if g._rq:
            return await g._call_client_q(name, arguments, _ex, self._rb)
        try:
            res = await self._gate.acall_tool(name, arguments, _ex, raise_on_block=self._rb)
            if _get_dual(res, "result_type") == "input_required":
                raise RuntimeError("InputRequiredResult")
            return res
        except (RuntimeError, ValidationError) as exc:
            if not _is_ir_exc(exc):
                raise
            cn = name if isinstance(name, str) and name else "<invalid>"
            return g._pmk(cn, _RC.INTERNAL_ERROR, _UE, None, ("upstream_error",))

    async def list_tools(self, cursor: str | None = None, *, params: Any = None, **kw: Any) -> Any:
        if cursor is not None and params is not None:
            raise ValueError("Cannot specify both cursor and params")
        p = params if params is not None else (_pag_params(cursor) if cursor is not None else None)
        s = self._session
        res = await (s.list_tools(params=p, **kw) if p is not None else s.list_tools(**kw))
        if not self._fl:
            return res
        raw, ok = _attr(res, "tools"), self._allowed
        if not isinstance(raw, Iterable) or isinstance(raw, (str, bytes)):
            raise TypeError("list_tools result missing iterable 'tools'")
        its = cast(Iterable[Any], raw)
        kept = [t for t in its if isinstance(n := _attr(t, "name"), str) and n in ok]
        return _copy_dual(res, tools=kept)


class TiergateMcpGate:
    """Single shared in-process MCP Policy Gate engine for servers and clients."""

    def __init__(
        self,
        policy: ToolPolicy,
        *,
        approval_handler: gd.ApprovalHandler | None = None,
        approval_ttl_seconds: float | None = None,
        audit_sink: au.AuditSink | None = None,
        audit_fail_closed: bool = True,
        clock: Callable[[], float] | None = None,
        scenario_id: str = "mcp-gate",
        quarantine: m.QuarantinedTicket | None = None,
        max_active_sessions: int = 1_024,
        raise_on_block: bool = False,
        filter_listed_tools: bool = True,
        require_mcp_sdk: bool = False,
        enable_response_quarantine: bool = False,
        quarantine_mode: Literal["wrap", "block"] = "wrap",
        max_response_chars: int = 16_384,
        allow_binary_responses: bool = False,
    ) -> None:
        self._rb = _rb(raise_on_block, "raise_on_block")
        self._fl = _rb(filter_listed_tools, "filter_listed_tools")
        self._req_sdk = _rb(require_mcp_sdk, "require_mcp_sdk")
        self._rq = _rb(enable_response_quarantine, "enable_response_quarantine")
        ab = _rb(allow_binary_responses, "allow_binary_responses")
        if quarantine_mode not in ("wrap", "block"):
            raise ValueError("quarantine_mode must be 'wrap' or 'block'")
        if type(max_response_chars) is not int or max_response_chars < 256:
            raise ValueError("max_response_chars must be an int >= 256")
        self._qcfg = (quarantine_mode, max_response_chars, ab)
        self._guard = gd.ToolGuard(policy, **{k: v for k, v in locals().items() if k in _GKEYS})
        self._policy, self._quarantine = policy, quarantine
        self._allowed = frozenset(n for n, r in policy.rules.items() if r.verdict is not _V.DENY)
        self._bypass: ContextVar[Any] = ContextVar(f"tg_mcp_{id(self)}", default=None)
        if self._req_sdk:
            _load_mcp(require=True)

    def _mk(self, text: str, tmpl: Any = None) -> Any:
        c = _load_mcp(require=self._req_sdk)
        rc: Any = c[0] if c is not None else McpCallToolResult
        it = (c[1] if c is not None else McpTextContent)(type="text", text=text)
        t: Any = None if isinstance(tmpl, Mapping) else tmpl
        if t is not None and _real_field(t, "is_error") and hasattr(t, "content"):
            cls: Any = type(cast(object, t))
            if callable(getattr(t, "model_copy", None)) or dataclasses.is_dataclass(cls):
                ks: Any = _fields(cls)
                u: Any = {**_BLK_U, "content": [it]}
                return _qcopy(t, **({**u, "meta": None} if ks and "meta" in ks else u))
        kw: dict[str, Any] = {"content": [it], _real_field(rc, "is_error") or "isError": True}
        kw |= {rk: v for k, v in _BLK_U.items() if k != "is_error" and (rk := _real_field(rc, k))}
        return rc(**({**kw, "meta": None} if (ks := _fields(rc)) and "meta" in ks else kw))

    def _blocked(self, exc: gd.ToolPolicyBlockedError) -> Any:
        d, det = exc.decision, au.REASON_CODE_DEFAULT_DETAILS[exc.decision.reason_code]
        v1 = (True, d.tool_name, d.verdict.value, d.reason_code.value, det)
        v2 = (exc.readback_summary, exc.unverified_agent_text, exc.call_sha256)
        return self._mk(m.canonical_json_dumps(dict(zip(_BK, (*v1, *v2), strict=True))))

    def _pmk(self, cn: str, rc: Any, det: str, sha: Any, sigs: Any, tmpl: Any = None) -> Any:
        vs: tuple[m.JsonValue, ...] = (True, True, cn, rc.value, det, sha, list(sigs))
        return self._mk(m.canonical_json_dumps(dict(zip(_PK, vs, strict=True))), tmpl)

    def _pblk(self, s: Any, cn: str, sha: Any, rc: Any, det: str, sigs: Any, t: Any = None) -> Any:
        if not cast(Any, self._guard)._emit_quarantine(s, cn, sha, _V.DENY, rc, sigs):
            rc, det, sigs = _RC.INTERNAL_ERROR, _AF, tuple(sorted({*sigs, "audit_failed"}))
        return self._pmk(cn, rc, det, sha, sigs, t)

    async def _exec_client_q(self, s: Any, cn: str, va: Any, sha: Any, ex: Any) -> Any:
        g: Any = self._guard
        try:
            try:
                raw = await ex(cn, va)
            except Exception:
                return self._pblk(s, cn, sha, _RC.INTERNAL_ERROR, _UE, ("upstream_error",))
            try:
                qr, rc, det, sigs = _quarantine_res(raw, cn, *self._qcfg)
                if rc is not None:
                    return self._pblk(s, cn, sha, rc, det, sigs, raw)
                if not g._emit_quarantine(s, cn, sha, _V.ALLOW, None, sigs):
                    af = tuple(sorted({*sigs, "audit_failed"}))
                    return self._pmk(cn, _RC.INTERNAL_ERROR, _AF, sha, af, raw)
                return qr
            except Exception:
                det = au.REASON_CODE_DEFAULT_DETAILS[_RC.INTERNAL_ERROR]
                return self._pblk(s, cn, sha, _RC.INTERNAL_ERROR, det, ("quarantine_error",))
        except Exception:
            return self._pmk(cn, _RC.INTERNAL_ERROR, _AF, sha, ("internal_error",))

    async def _call_client_q(self, tn: Any, ra: Any, ex: Any, rb: bool) -> Any:
        g: Any = self._guard
        try:
            cn, va, sha, s, ep = await g._gate_async(tn, ra, nae=True, keep=True)
        except gd.ToolPolicyBlockedError as exc:
            if rb:
                raise
            return self._blocked(exc)
        try:
            return await self._exec_client_q(s, cn, va, sha, ex)
        finally:
            g._close_call(s, ep)

    def session(
        self, *, invocation_id: str | None = None, scenario_id: str | None = None
    ) -> gd.GuardSession:
        """Return a sync/async session context manager delegating to the underlying ToolGuard."""
        return self._guard.session(invocation_id=invocation_id, scenario_id=scenario_id)

    async def acall_tool(
        self,
        tool_name: str,
        arguments: Mapping[str, object] | None,
        executor: Callable[[str, dict[str, m.JsonValue]], Awaitable[object] | object],
        *,
        raise_on_block: bool | None = None,
    ) -> object:
        """Evaluate Policy Gate, approval TTL, and audit before invoking executor."""
        if not callable(executor):
            raise TypeError("executor must be callable")
        sr = _rb(raise_on_block, "raise_on_block", self._rb)
        try:
            cn, va = await self._guard._gate_async(tool_name, arguments, nae=True)  # pyright: ignore[reportPrivateUsage]
        except gd.ToolPolicyBlockedError as exc:
            if sr:
                raise
            return self._blocked(exc)
        return await res if inspect.isawaitable(res := executor(cn, va)) else res

    def wrap_tool_handler(self, tool_name: str, handler: Callable[..., Any]) -> Callable[..., Any]:
        """Wrap a sync or async MCP tool handler with fail-closed server-side gating."""
        if self._rq:
            raise ValueError(_SEAM_ERR)
        if not callable(handler) or inspect.isclass(handler):
            raise TypeError("handler must be a callable")
        sig, rn = inspect.signature(handler), cast(object, tool_name)
        ps, vp = list(sig.parameters.values()), (_P.VAR_POSITIONAL, _P.VAR_KEYWORD)
        p0 = ps[0] if (len(ps) == 1 and ps[0].kind not in vp) else None
        try:
            hints = get_type_hints(inspect.unwrap(handler), include_extras=True)
        except Exception:
            hints = {}
        ann = hints.get(p0.name, p0.annotation) if p0 else _P.empty
        m_ann = p0 is not None and _is_map_ann(ann)
        a_s = ann.strip() if isinstance(ann, str) else ann
        u_any = a_s in (_P.empty, Any, "Any", "typing.Any")
        rule = self._policy.rules.get(rn) if isinstance(rn, str) else None
        ok_s, ok_d, rf, qt = True, True, cast(set[str] | None, None), self._quarantine
        if rule is not None:
            act = not (qt and qt.is_tainted) and rule.verdict is not _V.DENY
            try:
                cands = _sfc(rule.args_model)
                rf = {c for cs in cands.values() for c in cs}
            except ValueError:
                ok_s, ok_d, rf = not act, not act, set(rule.args_model.model_fields)
            else:
                if act:
                    try:
                        gd.bind_callable_args(sig, dict.fromkeys(cands), rule)
                    except ValueError:
                        ok_d = False
        is_m1 = p0 is not None and (m_ann or (u_any and rf is not None and p0.name not in rf))
        mm = 1 if is_m1 else (2 if p0 is not None and u_any and rf is None else 0)
        g: Any = self._guard
        if _is_async(handler):

            @wraps(handler)
            async def _aw(*a: Any, **kw: Any) -> Any:
                um, ra, bf = _prep(sig, p0, mm, ok_d, a, kw)
                sa, bv = None if um else sig, bf or not ok_s
                try:
                    _, va = await g._gate_async(tool_name, ra, bf=bv, nae=True, sig=sa)
                except gd.ToolPolicyBlockedError as exc:
                    return self._blocked(exc)
                return await r if inspect.isawaitable(r := _inv(um, p0, handler, va)) else r

            return _aw

        @wraps(handler)
        def _sw(*a: Any, **kw: Any) -> Any:
            um, ra, bf = _prep(sig, p0, mm, ok_d, a, kw)
            sa, bv = None if um else sig, bf or not ok_s
            try:
                _, va = g._gate_sync(tool_name, ra, bf=bv, nae=True, sig=sa)
            except gd.ToolPolicyBlockedError as exc:
                return self._blocked(exc)
            return _inv(um, p0, handler, va)

        return _sw

    async def _run_bypass(self, layers: frozenset[int], name: str, fn: Callable[[], Any]) -> Any:
        tok = self._bypass.set((layers, name)) if layers else None
        try:
            return await r if inspect.isawaitable(r := fn()) else r
        finally:
            if tok is not None:
                self._bypass.reset(tok)

    def _wrap_lowlevel(self, srv: Any, attr: str, *, layers: frozenset[int] = _EMPTY) -> Any:
        hs, gid = getattr(srv, attr), id(self)
        if isinstance(hs, _InterceptingHandlers) and hs.gate_id == gid:
            return srv

        def _we(k: Any, e: Any) -> Any:
            if k not in _REQ_KEYS and getattr(k, "__name__", "") != "CallToolRequest":
                return e
            if callable(e):
                if getattr(e, "_tg_gid", None) == gid:
                    return e

                @wraps(e)
                async def _gv1(req: Any) -> Any:
                    rn, ra, ran = *_req_parts(req), False

                    async def _ex(cn: str, va: dict[str, m.JsonValue]) -> Any:
                        nonlocal ran
                        ran = True
                        return await self._run_bypass(layers, cn, lambda: e(_rep_req(req, cn, va)))

                    out = await self.acall_tool(rn, ra, _ex, raise_on_block=False)
                    if not ran and (cur := _load_mcp()):
                        rc, sr = cur[2], cur[3]
                        if rc and isinstance(sr, type) and (k is rc or isinstance(req, rc)):
                            return sr(out)
                    return out

                cast(Any, _gv1)._tg_gid = gid
                return _gv1
            inn = getattr(e, "handler", None)
            if not callable(inn) or getattr(inn, "_tg_gid", None) == gid:
                return e

            @wraps(inn)
            async def _gv2(ctx: Any, params: Any) -> Any:
                rn, ra = _attr(params, "name"), _attr(params, "arguments")

                async def _ex(cn: str, va: dict[str, m.JsonValue]) -> Any:
                    fwd = _copy_dual(params, name=cn, arguments=va)
                    return await self._run_bypass(layers, cn, lambda: inn(ctx, fwd))

                return await self.acall_tool(rn, ra, _ex, raise_on_block=False)

            cast(Any, _gv2)._tg_gid = gid
            return _copy_dual(e, handler=_gv2)

        setattr(srv, attr, _InterceptingHandlers(hs, gid, _we))
        return srv

    def _wrap_ct(self, owner: Any, *, child: frozenset[int], clear_all: bool) -> None:
        orig, oid = owner.call_tool, id(owner)
        if getattr(orig, "_tg_gid", None) == id(self):
            return

        @wraps(orig)
        async def _gct(name: Any, arguments: Any = None, *a: Any, **kw: Any) -> Any:
            if (cur := self._bypass.get()) is not None and oid in cur[0] and cur[1] == name:
                tok = self._bypass.set(None if clear_all else (cur[0] - {oid}, cur[1]))
                try:
                    r = orig(name, arguments, *a, **kw)
                    return await r if inspect.isawaitable(r) else r
                finally:
                    self._bypass.reset(tok)

            async def _ex(cn: str, va: dict[str, m.JsonValue]) -> Any:
                return await self._run_bypass(child, cn, lambda: orig(cn, va, *a, **kw))

            return await self.acall_tool(name, arguments, _ex, raise_on_block=False)

        cast(Any, _gct)._tg_gid = id(self)
        owner.call_tool = _gct

    def wrap_server(self, server: Any) -> Any:
        """Wrap FastMCP, MCPServer, or low-level Server at the server trust boundary."""
        if self._rq:
            raise ValueError(_SEAM_ERR)
        inn = getattr(server, "_mcp_server", None) or getattr(server, "_lowlevel_server", None)
        ia, tm = _h_attr(inn) if inn is not None else None, getattr(server, "_tool_manager", None)
        has_tm = tm is not None and callable(getattr(tm, "call_tool", None))
        has_ct = callable(getattr(server, "call_tool", None)) and _is_async(server.call_tool)
        if ia is not None or has_tm or has_ct:
            tm_l: frozenset[int] = frozenset({id(tm)}) if has_tm else _EMPTY
            srv_l: frozenset[int] = (frozenset({id(server)}) if has_ct else _EMPTY) | tm_l
            if has_tm:
                self._wrap_ct(tm, child=_EMPTY, clear_all=True)
            if has_ct:
                self._wrap_ct(server, child=tm_l, clear_all=not has_tm)
            if ia is not None:
                self._wrap_lowlevel(inn, ia, layers=srv_l)
            return server
        if (da := _h_attr(server)) is not None:
            return self._wrap_lowlevel(server, da)
        raise TypeError(f"Unsupported MCP server object: {type(server).__name__}")

    def wrap_client_session(
        self,
        session: Any,
        *,
        raise_on_block: bool | None = None,
        filter_listed_tools: bool | None = None,
    ) -> Any:
        """Wrap an MCP ClientSession at the client trust boundary (idempotent per gate)."""
        er = _rb(raise_on_block, "raise_on_block", self._rb)
        ef = _rb(filter_listed_tools, "filter_listed_tools", self._fl)
        if isinstance(session, _GatedClientSession) and (m0 := _CLIENT_META.get(session)):
            if m0[1] is self and m0[2] == er and m0[3] == ef:
                return session
            session = m0[0] if m0[1] is self else session
        if not all(callable(getattr(session, a, None)) for a in ("call_tool", "list_tools")):
            raise TypeError(f"Unsupported MCP client session object: {type(session).__name__}")
        return _GatedClientSession(session, self, er, ef, self._allowed)
