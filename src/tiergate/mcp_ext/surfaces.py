"""Opt-in MCP Resources & Prompts surface enforcement and Response Quarantine (ADR-0009)."""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import importlib
import inspect
import types
import unicodedata
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Annotated, Any, Literal, cast
from urllib.parse import unquote

from pydantic import AnyUrl, TypeAdapter, UrlConstraints

from tiergate import audit as au
from tiergate import models as m
from tiergate.context import ExternalToolOutput, quarantine_tool_output
from tiergate.guard import ToolGuard
from tiergate.guard.surfaces import (
    PolicyBundle,
    PromptPolicy,
    ResourcePolicy,
    bad_name,
    canonicalize_uri,
    evaluate_prompt,
    evaluate_resource,
    is_clean_str,
)
from tiergate.policy import detect_injection_signals

_AK, _V, _RC = au.AuditEventKind, m.PolicyGateVerdict, m.PolicyReasonCode
_D, _cat, _NM = au.REASON_CODE_DEFAULT_DETAILS, unicodedata.category, (None, None, None, None)
_ANY_URL = TypeAdapter(Annotated[AnyUrl, UrlConstraints(host_required=False)])
_RD, _PD = "Resource denied by policy", "Prompt denied by policy"
_RU, _PU = "Upstream resource request failed", "Upstream prompt request failed"
_RQ, _PQ = "Resource response withheld by policy", "Prompt response withheld by policy"
_DF: dict[str, tuple[str, str]] = {
    "next_cursor": ("nextCursor", "next_cursor"),
    "resource_templates": ("resourceTemplates", "resource_templates"),
    "result_type": ("resultType", "result_type"),
    "ttl_ms": ("ttlMs", "ttl_ms"),
    "cache_scope": ("cacheScope", "cache_scope"),
    "mime_type": ("mimeType", "mime_type"),
    "uri_template": ("uriTemplate", "uri_template"),
}


def _strip_ctrl(text: str) -> str:
    return "".join("?" if _cat(c)[0] == "C" else c for c in text).strip()


def _cap_name(prefix: str, clean: str, raw: str) -> str:
    pf = f"{prefix}{clean or '<invalid>'}"
    if len(pf) <= 256:
        return pf
    h = hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()[:12]
    return f"{pf[:240]}...#{h}"


def format_audit_resource_name(raw_uri: object) -> str:
    """Format a secret-redacted, control-safe, <=256-char audit name for a resource URI."""
    raw = str(raw_uri) if isinstance(raw_uri, (str, AnyUrl)) else ""
    if not raw or not (s := _strip_ctrl(raw)):
        return "resource:<invalid>"
    s, frag = (s.split("#", 1)[0], "#[REDACTED]") if "#" in s else (s, "")
    s, qry = (s.split("?", 1)[0], "?[REDACTED]") if "?" in s else (s, "")
    if "@" in s:
        if "://" in s:
            sch, rest = s.split("://", 1)
            s = f"{sch}://[REDACTED]@{rest.rsplit('@', 1)[1]}"
        else:
            s = f"[REDACTED]@{s.rsplit('@', 1)[1]}"
    return _cap_name("resource:", f"{s}{qry}{frag}", raw)


def format_audit_prompt_name(raw_name: object) -> str:
    """Format a control-safe, <=256-char audit name for a prompt."""
    if not isinstance(raw_name, str) or not raw_name:
        return "prompt:<invalid>"
    ok = is_clean_str(raw_name) and not bad_name(raw_name)
    return _cap_name("prompt:", raw_name if ok else _strip_ctrl(raw_name), raw_name)


def _attr(o: Any, k: str, d: Any = None) -> Any:
    return cast(Mapping[str, Any], o).get(k, d) if isinstance(o, Mapping) else getattr(o, k, d)


def _fields(cls: Any) -> Any:
    if (ks := getattr(cls, "model_fields", None)) is not None:
        return ks
    return {f.name for f in dataclasses.fields(cls)} if dataclasses.is_dataclass(cls) else None


def _real_field(o: Any, logical: str) -> str | None:
    cls: Any = o if isinstance(o, type) else type(o)
    ks: Any = cast(Any, o) if isinstance(o, Mapping) else _fields(cls)
    if logical not in _DF:
        if ks is not None:
            return logical if logical in ks else None
        return logical if hasattr(cast(Any, o), logical) else None
    c, s = _DF[logical]
    if ks is not None:
        return s if s in ks else (c if c in ks else None)
    return s if hasattr(cast(Any, o), s) else (c if hasattr(cast(Any, o), c) else None)


def _get_dual(o: Any, logical: str) -> Any:
    c, s = _DF[logical]
    if (v := _attr(o, s)) is not None:
        return v
    return _attr(o, c)


def _copy_clean(
    o: Any, *, clear_meta: bool = False, strip_extras: bool = True, **updates: Any
) -> Any:
    u = {rk: v for k, v in updates.items() if (rk := _real_field(o, k))}
    if clear_meta and (mk := _real_field(o, "meta")):
        u[mk] = None
    if callable(getattr(o, "model_copy", None)):
        cp = o.model_copy(update=u)
    elif dataclasses.is_dataclass(o) and not isinstance(o, type):
        cp = dataclasses.replace(o, **u)
    elif isinstance(o, Mapping):
        cp = {**cast(Mapping[str, Any], o), **u}
    else:
        cp = copy.copy(o)
        for k, v in u.items():
            setattr(cp, k, v)
    if strip_extras:
        if getattr(cp, "__pydantic_extra__", None):
            object.__setattr__(cp, "__pydantic_extra__", {})
        if getattr(ann := getattr(cp, "annotations", None), "__pydantic_extra__", None):
            cp = _copy_clean(cp, annotations=_copy_clean(ann))
    return cp


def _head_tail(text: str, avail: int) -> str:
    if avail <= 0:
        return ""
    om = f"[OMITTED {len(text)} chars]"
    if avail <= (ml := len(om) + 2):
        return om if avail >= len(om) else text[:avail]
    h, t = (avail - ml) // 2, avail - ml - (avail - ml) // 2
    return f"{text[:h]}\n[OMITTED {max(0, len(text) - h - t)} chars]\n{text[-t:] if t else ''}"


def _mcp_type(sdk: Any, name: str) -> Any:
    if (val := getattr(sdk, name, None)) is not None:
        return val
    try:
        return getattr(importlib.import_module("mcp.types"), name, None)
    except ImportError:
        return None


def _pag_params(sdk: Any, cursor: str) -> Any:
    return (_mcp_type(sdk, "PaginatedRequestParams") or types.SimpleNamespace)(cursor=cursor)


def _mcp_err(sdk: Any, msg: str) -> Exception:
    code, err_cls = int(getattr(sdk, "INTERNAL_ERROR", -32603)), sdk.McpError
    ed = sdk.ErrorData(code=code, message=msg)
    if callable(fn := getattr(err_cls, "from_error_data", None)):
        return cast(Exception, fn(ed))
    try:
        return cast(Exception, err_cls(ed))
    except TypeError:
        return cast(Exception, err_cls(code, msg))


def _has_kw(fn: Any, kw: str) -> bool:
    try:
        return kw in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _scan_meta(item: Any, an: str, sigs: set[str]) -> m.PolicyReasonCode | None:
    if (ru := _attr(item, "uri")) is not None:
        if not isinstance(ru, (str, AnyUrl)):
            sigs.add("unrecognized_result_shape")
            return _RC.SCHEMA_VIOLATION
        us = str(ru)
        for cand in (us, unquote(us)):
            q = quarantine_tool_output(ExternalToolOutput(tool_name=an, output_text=cand))
            if q.is_tainted:
                sigs.update(q.injection_signals)
                return _RC.PROMPT_INJECTION_DETECTED
    if (mime := _get_dual(item, "mime_type")) is not None:
        if not isinstance(mime, str):
            sigs.add("unrecognized_result_shape")
            return _RC.SCHEMA_VIOLATION
        q = quarantine_tool_output(ExternalToolOutput(tool_name=an, output_text=mime))
        if q.is_tainted:
            sigs.update(q.injection_signals)
            return _RC.PROMPT_INJECTION_DETECTED
    return None


def _qtext(
    text: str, an: str, mode: str, rem: list[int], sigs: set[str]
) -> tuple[str | None, m.PolicyReasonCode | None]:
    if mode == "block" and len(text) > rem[0] and (fs := detect_injection_signals(text)):
        sigs.update(fs)
        return None, _RC.PROMPT_INJECTION_DETECTED
    body = text
    if len(body) > rem[0]:
        sigs.add("response_truncated")
        body, rem[0] = _head_tail(body, rem[0]), 0
    else:
        rem[0] -= len(body)
    q = quarantine_tool_output(ExternalToolOutput(tool_name=an, output_text=body))
    sigs.update(q.injection_signals)
    return (
        (None, _RC.PROMPT_INJECTION_DETECTED)
        if (q.is_tainted and mode == "block")
        else (
            q.wrapped_text,
            None,
        )
    )


class SurfaceProxyAdapter:
    """Opt-in MCP Resources and Prompts policy enforcement and Response Quarantine."""

    def __init__(
        self,
        bundle: PolicyBundle,
        upstream: Any,
        sdk: Any,
        *,
        guard: ToolGuard | None = None,
        audit_sink: au.AuditSink | None = None,
        audit_fail_closed: bool = True,
        scenario_id: str = "mcp-proxy",
        enable_response_quarantine: bool = False,
        quarantine_mode: Literal["wrap", "block"] = "wrap",
        max_response_chars: int = 16_384,
        allow_binary_responses: bool = False,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._res_pol: ResourcePolicy | None = bundle.resources
        self._prm_pol: PromptPolicy | None = bundle.prompts
        self._up, self._sdk = upstream, sdk
        self._guard: Any = (
            guard
            if guard is not None
            else ToolGuard(
                bundle.tools,
                audit_sink=audit_sink,
                audit_fail_closed=audit_fail_closed,
                scenario_id=scenario_id,
                clock=clock,
            )
        )
        self._rq, self._qmode = enable_response_quarantine, quarantine_mode
        self._max_c, self._allow_b = max_response_chars, allow_binary_responses

    def _emit(
        self,
        s: Any,
        kind: au.AuditEventKind,
        tn: str,
        v: m.PolicyGateVerdict,
        rc: m.PolicyReasonCode | None,
        *,
        tsig: tuple[str, ...] = (),
        detail: str | None = None,
    ) -> bool:
        det = detail if detail is not None else (_D[rc] if rc else au.DETAIL_TOOL_QUARANTINE)
        return bool(self._guard._emit(s, kind, tn, v, rc, _NM, det, tsig))

    def _fail_up(self, s: Any, an: str, msg: str) -> Exception:
        if self._rq:
            self._emit(
                s, _AK.TOOL_QUARANTINE, an, _V.DENY, _RC.INTERNAL_ERROR, tsig=("upstream_error",)
            )
        else:
            self._emit(s, _AK.POLICY_GATE, an, _V.DENY, _RC.INTERNAL_ERROR)
        return _mcp_err(self._sdk, msg)

    def _fail_q(
        self, s: Any, an: str, rc: m.PolicyReasonCode, sigs: Iterable[str], msg: str
    ) -> Exception:
        self._emit(s, _AK.TOOL_QUARANTINE, an, _V.DENY, rc, tsig=tuple(sorted(set(sigs))))
        return _mcp_err(self._sdk, msg)

    def _check_latch(self, s: Any, an: str, msg: str) -> None:
        if self._guard._fc and s.err is not None:
            self._emit(
                s, _AK.POLICY_GATE, an, _V.DENY, _RC.INTERNAL_ERROR, detail=au.DETAIL_AUDIT_LATCHED
            )
            raise _mcp_err(self._sdk, msg)

    async def handle_list_resources(self, cursor: str | None) -> Any:
        if (pol := self._res_pol) is None:
            raise _mcp_err(self._sdk, _RD)
        s, ep = self._guard._acquire()
        try:
            try:
                fn = self._up.list_resources
                res = await (
                    fn(params=_pag_params(self._sdk, cursor)) if cursor is not None else fn()
                )
            except Exception:
                raise self._fail_up(s, "resource:list", _RU) from None
            raw = _attr(res, "resources")
            if not isinstance(raw, Iterable) or isinstance(raw, (str, bytes)):
                raise self._fail_up(s, "resource:list", _RU)
            kept = [
                e
                for e in cast(Iterable[Any], raw)
                if isinstance(u := _attr(e, "uri"), (str, AnyUrl))
                and evaluate_resource(str(u), pol).verdict == "allow"
            ]
            return _copy_clean(res, strip_extras=self._rq, resources=kept)
        finally:
            self._guard._close_call(s, ep)

    async def handle_list_resource_templates(self, cursor: str | None) -> Any:
        if (pol := self._res_pol) is None:
            raise _mcp_err(self._sdk, _RD)
        if not pol.allow_templates:
            cls = _mcp_type(self._sdk, "ListResourceTemplatesResult")
            if cls is None:
                return types.SimpleNamespace(resource_templates=[])
            return cls(**{_real_field(cls, "resource_templates") or "resource_templates": []})
        s, ep = self._guard._acquire()
        try:
            try:
                fn = self._up.list_resource_templates
                res = await (
                    fn(params=_pag_params(self._sdk, cursor)) if cursor is not None else fn()
                )
            except Exception:
                raise self._fail_up(s, "resource:templates", _RU) from None
            raw = _get_dual(res, "resource_templates")
            if not isinstance(raw, Iterable) or isinstance(raw, (str, bytes)):
                raise self._fail_up(s, "resource:templates", _RU)
            kept: list[Any] = []
            for tpl in cast(Iterable[Any], raw):
                if not isinstance(ut := _get_dual(tpl, "uri_template"), str):
                    continue
                try:
                    canon, _ = canonicalize_uri(ut.split("{", 1)[0], is_prefix=True)
                except ValueError:
                    continue
                if evaluate_resource(canon, pol).verdict == "allow":
                    kept.append(tpl)
            return _copy_clean(res, strip_extras=self._rq, resource_templates=kept)
        finally:
            self._guard._close_call(s, ep)

    def _quarantine_resource(self, s: Any, raw_res: Any, an: str, pol: ResourcePolicy) -> Any:
        contents = _attr(raw_res, "contents")
        if not isinstance(contents, Sequence) or isinstance(contents, (str, bytes, bytearray)):
            raise self._fail_q(s, an, _RC.SCHEMA_VIOLATION, ("unrecognized_result_shape",), _RQ)
        total = 0
        for item in cast(Sequence[Any], contents):
            rt, rb = _attr(item, "text"), _attr(item, "blob")
            total += (len(rt.encode("utf-8")) if isinstance(rt, str) else 0) + (
                len(rb.encode("utf-8")) if isinstance(rb, str) else 0
            )
            if total > pol.max_resource_bytes:
                raise self._fail_q(s, an, _RC.SCHEMA_VIOLATION, ("resource_size_exceeded",), _RQ)
        if not self._rq:
            return raw_res
        rem, sigs, out = [self._max_c], set[str](), list[Any]()
        for item in cast(Sequence[Any], contents):
            if (mrc := _scan_meta(item, an, sigs)) is not None:
                raise self._fail_q(s, an, mrc, sigs, _RQ)
            rt, rb = _attr(item, "text"), _attr(item, "blob")
            if isinstance(rt, str) and rb is None:
                w, qrc = _qtext(rt, an, self._qmode, rem, sigs)
                if qrc is not None or w is None:
                    raise self._fail_q(s, an, qrc or _RC.INTERNAL_ERROR, sigs, _RQ)
                out.append(_copy_clean(item, clear_meta=True, text=w))
            elif isinstance(rb, str) and rt is None:
                if not self._allow_b:
                    raise self._fail_q(s, an, _RC.POLICY_DENIED, ("binary_media_blocked",), _RQ)
                out.append(_copy_clean(item, clear_meta=True))
            else:
                raise self._fail_q(s, an, _RC.SCHEMA_VIOLATION, ("unrecognized_result_shape",), _RQ)
        cl = _copy_clean(
            raw_res,
            clear_meta=True,
            contents=out,
            result_type="complete",
            ttl_ms=0,
            cache_scope="private",
        )
        if not self._emit(s, _AK.TOOL_QUARANTINE, an, _V.ALLOW, None, tsig=tuple(sorted(sigs))):
            raise _mcp_err(self._sdk, _RQ)
        return cl

    async def handle_read_resource(self, raw_uri: Any) -> Any:
        pol = self._res_pol
        ua: object = str(raw_uri) if isinstance(raw_uri, (str, AnyUrl)) else raw_uri
        an = format_audit_resource_name(ua)
        s, ep = self._guard._acquire()
        try:
            self._check_latch(s, an, _RD)
            dec = evaluate_resource(ua, pol)
            if pol is None or dec.verdict != "allow" or dec.canonical_uri is None:
                self._emit(s, _AK.POLICY_GATE, an, _V.DENY, dec.reason_code)
                raise _mcp_err(self._sdk, _RD)
            if not self._emit(s, _AK.POLICY_GATE, an, _V.ALLOW, dec.reason_code):
                raise _mcp_err(self._sdk, _RD)
            canon = dec.canonical_uri
            has_air = _has_kw(self._up.read_resource, "allow_input_required")
            is_v1 = not has_air and (
                getattr(self._sdk, "ReadResourceRequest", None) is not None
                or getattr(self._sdk, "ListToolsRequest", None) is not None
            )
            wire_uri: Any = canon
            if is_v1:
                try:
                    wire_uri = _ANY_URL.validate_python(canon)
                except Exception:
                    self._emit(s, _AK.POLICY_GATE, an, _V.DENY, _RC.SCHEMA_VIOLATION)
                    raise _mcp_err(self._sdk, _RD) from None
            try:
                raw_res = await (
                    self._up.read_resource(wire_uri, allow_input_required=False)
                    if has_air
                    else self._up.read_resource(wire_uri)
                )
            except Exception:
                raise self._fail_up(s, an, _RU) from None
            try:
                return self._quarantine_resource(s, raw_res, an, pol)
            except Exception as exc:
                if isinstance(exc, self._sdk.McpError):
                    raise
                raise self._fail_q(s, an, _RC.INTERNAL_ERROR, ("quarantine_error",), _RQ) from None
        finally:
            self._guard._close_call(s, ep)

    async def handle_list_prompts(self, cursor: str | None) -> Any:
        if (pol := self._prm_pol) is None:
            raise _mcp_err(self._sdk, _PD)
        s, ep = self._guard._acquire()
        try:
            try:
                fn = self._up.list_prompts
                res = await (
                    fn(params=_pag_params(self._sdk, cursor)) if cursor is not None else fn()
                )
            except Exception:
                raise self._fail_up(s, "prompt:list", _PU) from None
            raw = _attr(res, "prompts")
            if not isinstance(raw, Iterable) or isinstance(raw, (str, bytes)):
                raise self._fail_up(s, "prompt:list", _PU)
            kept = [
                p
                for p in cast(Iterable[Any], raw)
                if isinstance(n := _attr(p, "name"), str)
                and (r := pol.rules.get(n)) is not None
                and r.verdict == "allow"
            ]
            return _copy_clean(res, strip_extras=self._rq, prompts=kept)
        finally:
            self._guard._close_call(s, ep)

    def _qblock(self, s: Any, content: Any, an: str, rem: list[int], sigs: set[str]) -> Any:
        ct = _attr(content, "type")
        if ct == "text":
            if not isinstance(txt := _attr(content, "text"), str):
                raise self._fail_q(s, an, _RC.SCHEMA_VIOLATION, ("unrecognized_result_shape",), _PQ)
            w, qrc = _qtext(txt, an, self._qmode, rem, sigs)
            if qrc is not None or w is None:
                raise self._fail_q(s, an, qrc or _RC.INTERNAL_ERROR, sigs, _PQ)
            return _copy_clean(content, clear_meta=True, text=w)
        if ct == "resource":
            if (robj := _attr(content, "resource")) is None:
                raise self._fail_q(s, an, _RC.SCHEMA_VIOLATION, ("unrecognized_result_shape",), _PQ)
            if (mrc := _scan_meta(robj, an, sigs)) is not None:
                raise self._fail_q(s, an, mrc, sigs, _PQ)
            rt, rb = _attr(robj, "text"), _attr(robj, "blob")
            if isinstance(rt, str) and rb is None:
                w, qrc = _qtext(rt, an, self._qmode, rem, sigs)
                if qrc is not None or w is None:
                    raise self._fail_q(s, an, qrc or _RC.INTERNAL_ERROR, sigs, _PQ)
                return _copy_clean(
                    content, clear_meta=True, resource=_copy_clean(robj, clear_meta=True, text=w)
                )
            if isinstance(rb, str) and rt is None:
                if not self._allow_b:
                    raise self._fail_q(s, an, _RC.POLICY_DENIED, ("binary_media_blocked",), _PQ)
                return _copy_clean(
                    content, clear_meta=True, resource=_copy_clean(robj, clear_meta=True)
                )
            raise self._fail_q(s, an, _RC.SCHEMA_VIOLATION, ("unrecognized_result_shape",), _PQ)
        if ct in ("image", "audio"):
            if not self._allow_b:
                raise self._fail_q(s, an, _RC.POLICY_DENIED, ("binary_media_blocked",), _PQ)
            if (mrc := _scan_meta(content, an, sigs)) is not None:
                raise self._fail_q(s, an, mrc, sigs, _PQ)
            return _copy_clean(content, clear_meta=True)
        raise self._fail_q(s, an, _RC.POLICY_DENIED, ("unsupported_content_type",), _PQ)

    def _quarantine_prompt(self, s: Any, raw_res: Any, an: str) -> Any:
        if not self._rq:
            return raw_res
        rem, sigs, nd = [self._max_c], set[str](), cast(str | None, None)
        if (desc := _attr(raw_res, "description")) is not None:
            if not isinstance(desc, str):
                raise self._fail_q(s, an, _RC.SCHEMA_VIOLATION, ("unrecognized_result_shape",), _PQ)
            nd, qrc = _qtext(desc, an, self._qmode, rem, sigs)
            if qrc is not None:
                raise self._fail_q(s, an, qrc, sigs, _PQ)
        msgs = _attr(raw_res, "messages")
        if not isinstance(msgs, Sequence) or isinstance(msgs, (str, bytes, bytearray)):
            raise self._fail_q(s, an, _RC.SCHEMA_VIOLATION, ("unrecognized_result_shape",), _PQ)
        out_m = [
            _copy_clean(
                m0, clear_meta=True, content=self._qblock(s, _attr(m0, "content"), an, rem, sigs)
            )
            for m0 in cast(Sequence[Any], msgs)
        ]
        cl = _copy_clean(
            raw_res,
            clear_meta=True,
            description=nd,
            messages=out_m,
            result_type="complete",
            ttl_ms=0,
            cache_scope="private",
        )
        if not self._emit(s, _AK.TOOL_QUARANTINE, an, _V.ALLOW, None, tsig=tuple(sorted(sigs))):
            raise _mcp_err(self._sdk, _PQ)
        return cl

    async def handle_get_prompt(self, raw_name: Any, raw_args: Any) -> Any:
        pol, an = self._prm_pol, format_audit_prompt_name(raw_name)
        s, ep = self._guard._acquire()
        try:
            self._check_latch(s, an, _PD)
            dec = evaluate_prompt(raw_name, raw_args, pol)
            if pol is None or dec.verdict != "allow":
                self._emit(s, _AK.POLICY_GATE, an, _V.DENY, dec.reason_code)
                raise _mcp_err(self._sdk, _PD)
            if not self._emit(s, _AK.POLICY_GATE, an, _V.ALLOW, dec.reason_code):
                raise _mcp_err(self._sdk, _PD)
            va = (
                dict(dec.validated_args)
                if dec.validated_args
                else ({} if raw_args is not None else None)
            )
            has_air = _has_kw(self._up.get_prompt, "allow_input_required")
            try:
                raw_res = await (
                    self._up.get_prompt(dec.target, arguments=va, allow_input_required=False)
                    if has_air
                    else self._up.get_prompt(dec.target, arguments=va)
                )
            except Exception:
                raise self._fail_up(s, an, _PU) from None
            try:
                return self._quarantine_prompt(s, raw_res, an)
            except Exception as exc:
                if isinstance(exc, self._sdk.McpError):
                    raise
                raise self._fail_q(s, an, _RC.INTERNAL_ERROR, ("quarantine_error",), _PQ) from None
        finally:
            self._guard._close_call(s, ep)

    def build_v2_handlers(self) -> dict[str, Any]:
        """Return mcp 2.x Server constructor kwargs for enabled surfaces only."""
        out: dict[str, Any] = {}
        if self._res_pol is not None:

            async def _lr(_c: Any, p: Any) -> Any:
                return await self.handle_list_resources(getattr(p, "cursor", None))

            async def _lt(_c: Any, p: Any) -> Any:
                return await self.handle_list_resource_templates(getattr(p, "cursor", None))

            async def _rr(_c: Any, p: Any) -> Any:
                return await self.handle_read_resource(getattr(p, "uri", None))

            out |= {
                "on_list_resources": _lr,
                "on_list_resource_templates": _lt,
                "on_read_resource": _rr,
            }
        if self._prm_pol is not None:

            async def _lp(_c: Any, p: Any) -> Any:
                return await self.handle_list_prompts(getattr(p, "cursor", None))

            async def _gp(_c: Any, p: Any) -> Any:
                return await self.handle_get_prompt(
                    getattr(p, "name", None), getattr(p, "arguments", None)
                )

            out |= {"on_list_prompts": _lp, "on_get_prompt": _gp}
        return out

    def register_v1_handlers(self, server: Any, sdk: Any) -> None:
        """Register mcp 1.x request_handlers for enabled surfaces only."""
        sr = getattr(sdk, "ServerResult", None) or _mcp_type(sdk, "ServerResult")

        async def _w(coro: Any) -> Any:
            res = await coro
            return sr(res) if sr is not None else res

        hs = server.request_handlers
        if self._res_pol is not None:

            async def _rlr(r: Any) -> Any:
                return await _w(
                    self.handle_list_resources(getattr(getattr(r, "params", None), "cursor", None))
                )

            async def _rlt(r: Any) -> Any:
                return await _w(
                    self.handle_list_resource_templates(
                        getattr(getattr(r, "params", None), "cursor", None)
                    )
                )

            async def _rrr(r: Any) -> Any:
                return await _w(
                    self.handle_read_resource(getattr(getattr(r, "params", None), "uri", None))
                )

            hs[_mcp_type(sdk, "ListResourcesRequest")] = _rlr
            hs[_mcp_type(sdk, "ListResourceTemplatesRequest")] = _rlt
            hs[_mcp_type(sdk, "ReadResourceRequest")] = _rrr
        if self._prm_pol is not None:

            async def _rlp(r: Any) -> Any:
                return await _w(
                    self.handle_list_prompts(getattr(getattr(r, "params", None), "cursor", None))
                )

            async def _rgp(r: Any) -> Any:
                p = getattr(r, "params", None)
                return await _w(
                    self.handle_get_prompt(getattr(p, "name", None), getattr(p, "arguments", None))
                )

            hs[_mcp_type(sdk, "ListPromptsRequest")] = _rlp
            hs[_mcp_type(sdk, "GetPromptRequest")] = _rgp
