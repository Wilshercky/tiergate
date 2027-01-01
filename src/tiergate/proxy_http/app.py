"""Pure ASGI 3.0 Streamable HTTP MCP security proxy (ADR-0010, Slice 2a)."""

from __future__ import annotations

import asyncio
import importlib
import json
import math
import re
import sys
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, TextIO, cast

from tiergate import audit as au
from tiergate import guard as gd
from tiergate import models as m
from tiergate import policies as pol
from tiergate.mcp_ext.surfaces import format_audit_prompt_name, format_audit_resource_name

from . import headers as hd
from . import sessions as se
from . import sse, ssrf
from . import wire as wr

type _H = Sequence[tuple[str, str]]
type SchemaVerifierFn = Callable[[str, str, _H, se.SessionRecord], Awaitable[str | None]]

_AK, _V, _RC = au.AuditEventKind, m.PolicyGateVerdict, m.PolicyReasonCode
_D, _N4, _PRE = au.REASON_CODE_DEFAULT_DETAILS, (None,) * 4, re.compile(r"^\d{4}-\d{2}-\d{2}$")
_EX = 'HTTP server requires tiergate[http]: pip install "tiergate[http]"'
_RR: ContextVar[hd.HeaderRedactor | None] = ContextVar("tg_http_red", default=None)
_CT, _SS = ("content-type", "application/json"), ("content-type", "text/event-stream")
_H1 = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer"}
_H2 = {"trailers", "transfer-encoding", "upgrade", "x-powered-by", "server", "set-cookie"}
_STRIP = frozenset(
    _H1 | _H2 | {"mcp-session-id", "content-length", "content-encoding", "content-type"}
)
_BK = (
    "tiergate_blocked",
    "tool_name",
    "verdict",
    "reason_code",
    "detail",
    "readback_summary",
    "unverified_agent_text",
    "call_sha256",
)
_SRC = frozenset({"schema_drift", "unhashable_schema", "missing_tool", "duplicate_tool_name"})
_PD = {
    "schema_drift": "Upstream tool inputSchema digest mismatch",
    "unhashable_schema": "Upstream tool inputSchema could not be hashed",
    "missing_tool": "Pinned tool missing from upstream tools/list",
    "duplicate_tool_name": "Duplicate pinned tool name in upstream tools/list",
    "pagination_error": "Upstream tools/list pagination failed verification",
    "upstream_error": "Upstream tools/list failed during schema verification",
    "upstream_timeout": "Upstream tools/list timed out during schema verification",
    "verifier_unavailable": "Schema pin verifier is not configured",
}


@dataclass(frozen=True)
class HttpProxyConfig:
    """Validated configuration for the Streamable HTTP MCP proxy."""

    listen_host: str
    listen_port: int
    upstream_url: str
    allow_non_loopback: bool = False
    allow_hosts: tuple[str, ...] = ()
    allow_origins: tuple[str, ...] = ()
    allow_insecure_http: bool = False
    auth_config: hd.UpstreamAuthConfig = field(default_factory=hd.UpstreamAuthConfig)
    audit_jsonl: str | None = None
    audit_fail_closed: bool = True
    enforce_schema_hashes: bool = True
    quarantine_responses: bool = True
    verify_timeout_seconds: float = 10.0
    upstream_timeout_seconds: float = 30.0
    scenario_id: str = "mcp-http-proxy"

    def __post_init__(self) -> None:
        _wire_cfg(self)
        ssrf.validate_upstream_url(self.upstream_url, allow_insecure_http=self.allow_insecure_http)
        for v in (self.verify_timeout_seconds, self.upstream_timeout_seconds):
            if isinstance(v, bool) or not math.isfinite(v) or v <= 0:
                raise ValueError("Timeout seconds must be a positive finite number")
        ok = self.audit_jsonl is None or gd.is_clean_str(self.audit_jsonl)
        if not gd.is_clean_str(self.scenario_id) or not ok:
            raise ValueError("scenario_id and audit_jsonl must be clean non-empty strings")


def _wire_cfg(c: HttpProxyConfig) -> wr.WireGuardConfig:
    return wr.validate_listen_config(
        host=c.listen_host,
        port=c.listen_port,
        allow_non_loopback=c.allow_non_loopback,
        allow_hosts=c.allow_hosts,
        allow_origins=c.allow_origins,
    )


def _log(err: TextIO | None, red: hd.HeaderRedactor, msg: str) -> None:
    if err is not None:
        with suppress(OSError, ValueError, AttributeError):
            err.write(red.redact_text(f"tiergate mcp-http-proxy: {msg}\n"))
            err.flush()


class _RedSink:
    def __init__(self, inner: au.JsonlAuditSink, base: hd.HeaderRedactor, err: TextIO) -> None:
        self._in, self._base, self._err = inner, base, err

    def emit(self, event: au.AuditEvent) -> None:
        r, ks = _RR.get() or self._base, ("tool_name", "readback_summary", "detail")
        u = {
            k: r.redact_text(v)[:512] if k == "readback_summary" else r.redact_text(v)
            for k in ks
            if isinstance(v := getattr(event, k), str)
        }
        try:
            self._in.emit(event.model_copy(update=u) if u else event)
        except Exception as exc:
            _log(self._err, r, f"audit sink write failed ({type(exc).__name__})")
            raise

    def close(self) -> None:
        with suppress(Exception):
            self._in.close()


def _jb(o: object) -> bytes:
    return json.dumps(o, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _er(c: int, msg: str, rid: str | int | None = None) -> dict[str, object]:
    return wr.build_jsonrpc_error(c, msg, request_id=rid)


def _one(hs: _H, k: str) -> tuple[str | None, bool]:
    vs = [v for h, v in hs if h.lower() == k]
    return (vs[0], True) if len(vs) == 1 else (None, not vs)


def _rid(o: Mapping[str, Any]) -> str | int | None:
    r = o.get("id")
    return r if isinstance(r, (str, int)) and not isinstance(r, bool) else None


def _rh(raw: _H, ex: _H = ()) -> list[tuple[bytes, bytes]]:
    nm = {t.strip().lower() for k, v in raw if k.lower() == "connection" for t in v.split(",")}
    blk = _STRIP | nm
    kp = [
        (k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in raw if k.lower() not in blk
    ]
    return [*kp, *((k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in ex)]


async def _start(sd: Any, st: int, hs: list[tuple[bytes, bytes]]) -> None:
    await sd({"type": "http.response.start", "status": st, "headers": hs})


async def _sr(sd: Any, st: int, b: bytes, hs: list[tuple[bytes, bytes]]) -> None:
    await _start(sd, st, hs)
    await sd({"type": "http.response.body", "body": b, "more_body": False})


async def _sb(sd: Any, b: bytes, more: bool = True) -> None:
    await sd({"type": "http.response.body", "body": b, "more_body": more})


async def _ej(sd: Any, st: int, c: int, msg: str, rid: Any = None, ex: _H = ()) -> None:
    await _sr(sd, st, _jb(_er(c, msg, rid)), _rh([_CT], ex))


def _blk(rid: Any, d: m.PolicyGateDecision, *rest: str | None) -> dict[str, Any]:
    vs = (
        True,
        d.tool_name,
        d.verdict.value,
        d.reason_code.value,
        _D[d.reason_code],
        *(rest or (None,) * 3),
    )
    txt = m.canonical_json_dumps(dict(zip(_BK, vs, strict=True)))
    return {
        "jsonrpc": "2.0",
        "id": rid,
        "result": {"content": [{"type": "text", "text": txt}], "isError": True},
    }


def _allows(p: pol.ToolPolicy, name: str, raw: object) -> bool:
    args: object = {} if raw is None else raw
    if not isinstance(args, Mapping):
        return False
    try:
        call = m.ToolCall(name=name, arguments=cast(Mapping[str, Any], args))
    except (ValueError, TypeError, RecursionError):
        return False
    return pol.evaluate_tool_policy(call, policy=p).verdict is _V.ALLOW


class HttpMcpProxyApp:
    """Pure ASGI 3.0 Streamable HTTP MCP proxy enforcing ADR-0010 without Starlette/MCP SDK."""

    def __init__(
        self,
        config: HttpProxyConfig,
        bundle: gd.PolicyBundle,
        *,
        client: Any | None = None,
        session_store: se.SessionStore | None = None,
        err_stream: TextIO | None = None,
        schema_verifier: SchemaVerifierFn | None = None,
    ) -> None:
        c, b = config, bundle
        self._cfg, self._b, self._err = c, b, sys.stderr if err_stream is None else err_stream
        self._wire, self._red, self._owns = (
            _wire_cfg(c),
            hd.HeaderRedactor.from_config(c.auth_config),
            client is None,
        )
        t = ssrf.validate_upstream_url(c.upstream_url, allow_insecure_http=c.allow_insecure_http)
        cl = ssrf.build_ssrf_guarded_client(t, timeout_seconds=c.upstream_timeout_seconds)
        self._cl, self._ss = cl if client is None else client, session_store or se.SessionStore()
        sk = au.JsonlAuditSink(c.audit_jsonl) if c.audit_jsonl else None
        self._sk = _RedSink(sk, self._red, self._err) if sk else None
        self._g: Any = gd.ToolGuard(
            b.tools,
            audit_sink=self._sk,
            audit_fail_closed=c.audit_fail_closed,
            scenario_id=c.scenario_id,
        )
        rs = b.tools.rules
        self._pins = (
            {k: v for k, v in b.tool_schema_hashes.items() if rs[k].verdict != _V.DENY}
            if c.enforce_schema_hashes
            else {}
        )
        self._sv = schema_verifier

    async def aclose(self) -> None:
        if self._owns:
            await self._cl.aclose()
        if self._sk is not None:
            self._sk.close()

    def _errlog(self, msg: str) -> None:
        _log(self._err, _RR.get() or self._red, msg)

    def _uh(self, hs: _H, sid: str | None = None, pv: str | None = None) -> dict[str, str]:
        o = hd.build_upstream_headers(
            hs, self._cfg.auth_config, upstream_session_id=sid, protocol_version=pv
        )
        return {
            **o,
            "content-type": "application/json",
            "accept": "application/json, text/event-stream",
        }

    def _post(
        self, b: Mapping[str, Any], hs: _H, sid: str | None = None, pv: str | None = None
    ) -> Any:
        return self._cl.stream(
            "POST", self._cfg.upstream_url, content=_jb(b), headers=self._uh(hs, sid, pv)
        )

    async def _del(self, hs: _H, sid: str, pv: str | None) -> None:
        with suppress(Exception):
            await self._cl.delete(self._cfg.upstream_url, headers=self._uh(hs, sid, pv))

    async def _rone(self, r: Any) -> dict[str, Any]:
        if "text/event-stream" in str(r.headers.get("content-type", "")).lower():
            psr, out = sse.SseEventParser(), cast(dict[str, Any] | None, None)
            async for ch in r.aiter_bytes():
                for _, _, o in psr.feed(ch):
                    out = o if ("result" in o or "error" in o) else out
            psr.finish()
            if out is None:
                raise sse.SseError("Missing SSE JSON-RPC response")
            return out
        buf = bytearray()
        async for ch in r.aiter_bytes():
            if len(buf) + len(ch) > wr.MAX_BODY_BYTES:
                raise sse.SseError("Upstream JSON exceeds maximum size")
            buf.extend(ch)
        if not isinstance(p := sse.parse_strict_json(bytes(buf).decode("utf-8")), dict):
            raise sse.SseError("Upstream JSON-RPC must be an object")
        return cast(dict[str, Any], p)

    def _pdeny(self, s: Any, rid: Any, nm: str, rc: m.PolicyReasonCode, why: str) -> dict[str, Any]:
        self._errlog(f"schema_sha256 failed for {nm} ({why})")
        n = nm if gd.is_clean_str(nm) else "<invalid>"
        ok = self._g._emit(
            s, _AK.POLICY_GATE, n, _V.DENY, rc, _N4, _PD.get(why, _PD["upstream_error"])
        )
        ec = rc if ok else _RC.INTERNAL_ERROR
        return _blk(
            rid, m.PolicyGateDecision(tool_name=n, verdict=_V.DENY, reason_code=ec, detail=_D[ec])
        )

    async def _vpin(
        self, s: Any, rid: Any, nm: str, hs: _H, ss: se.SessionRecord
    ) -> dict[str, Any] | None:
        if self._g._fc and s.err is not None:
            return self._pdeny(s, rid, nm, _RC.INTERNAL_ERROR, "upstream_error")
        if self._sv is None:
            return self._pdeny(s, rid, nm, _RC.INTERNAL_ERROR, "verifier_unavailable")
        try:
            why = await self._sv(nm, self._pins[nm], hs, ss)
        except asyncio.CancelledError:
            raise
        except Exception:
            why = "upstream_error"
        return (
            None
            if why is None
            else self._pdeny(
                s, rid, nm, _RC.SCHEMA_VIOLATION if why in _SRC else _RC.INTERNAL_ERROR, why
            )
        )

    def _on_pin(self, name: str, why: str) -> None:
        self._errlog(f"schema_sha256 failed for {name} ({why})")

    def _check_res_cap(self, s: Any, res: object, tgt: str) -> bool:
        rp = self._b.resources
        if (
            rp is None
            or not isinstance(res, Mapping)
            or not isinstance(cs := cast(Mapping[str, Any], res).get("contents"), list)
        ):
            return False
        tot = sum(
            len(str(em.get("text") or "").encode()) + len(str(em.get("blob") or "").encode())
            for x in cast(list[object], cs)
            if isinstance(x, Mapping)
            for em in (cast(Mapping[str, Any], x),)
        )
        if tot <= rp.max_resource_bytes:
            return False
        self._g._emit(
            s,
            _AK.TOOL_QUARANTINE,
            tgt,
            _V.DENY,
            _RC.SCHEMA_VIOLATION,
            _N4,
            "Resource size cap exceeded",
        )
        return True

    def _xf(
        self, s: Any, o: dict[str, Any], meth: str, tgt: str, sha: str | None
    ) -> dict[str, Any]:
        if meth == "tools/list" and "result" in o:
            return sse.filter_tools_list_payload(
                o,
                self._b,
                enforce_schema_hashes=self._cfg.enforce_schema_hashes,
                on_pin_error=self._on_pin,
            )
        if meth not in ("tools/call", "resources/read", "prompts/get") or "result" not in o:
            return o
        if meth == "resources/read" and self._check_res_cap(s, o.get("result"), tgt):
            return _er(-32603, "Resource withheld by policy", _rid(o))
        if self._cfg.quarantine_responses:
            o, sigs = sse.quarantine_jsonrpc_result(o, method=meth, target_name=tgt)
            if sigs and not self._g._emit_quarantine(s, tgt, sha, _V.ALLOW, None, sigs):
                return _er(-32603, "Audit failure", _rid(o))
        return o

    async def _stream_sse(
        self, s: Any, r: Any, rh: _H, sd: Any, rid: Any, meth: str, tgt: str, sha: str | None
    ) -> None:
        psr, st = sse.SseEventParser(), False
        try:
            async for ch in r.aiter_bytes():
                for et, eid, o in psr.feed(ch):
                    oo = self._xf(s, o, meth, tgt, sha)
                    if not st:
                        st = True
                        await _start(sd, 200, _rh(rh, [_SS]))
                    await _sb(sd, sse.format_sse_event(oo, event=et, event_id=eid))
            psr.finish()
        except (sse.SseError, UnicodeDecodeError, ValueError) as exc:
            self._errlog(f"upstream SSE failed ({type(exc).__name__})")
            if not st:
                return await _ej(sd, 502, -32603, "Upstream SSE error", rid)
            await _sb(sd, sse.format_sse_event(_er(-32603, "Upstream SSE error", rid)))
        await (_ej(sd, 502, -32603, "Empty upstream SSE", rid) if not st else _sb(sd, b"", False))

    async def _fwd(
        self,
        s: Any,
        b: Mapping[str, Any],
        hs: _H,
        ss: se.SessionRecord,
        sd: Any,
        meth: str,
        tgt: str,
        sha: str | None = None,
    ) -> None:
        rid = _rid(b)
        try:
            async with self._post(b, hs, ss.upstream_session_id, ss.protocol_version) as r:
                rh = list(r.headers.items())
                if r.status_code == 202:
                    return await _sr(sd, 202, b"", _rh(rh))
                if r.status_code != 200:
                    return await _ej(sd, 502, -32603, "Upstream error", rid)
                if "text/event-stream" in str(r.headers.get("content-type", "")).lower():
                    return await self._stream_sse(s, r, rh, sd, rid, meth, tgt, sha)
                await _sr(
                    sd, 200, _jb(self._xf(s, await self._rone(r), meth, tgt, sha)), _rh(rh, [_CT])
                )
        except (ssrf.SsrfError, sse.SseError, OSError, ValueError, RuntimeError) as exc:
            self._errlog(f"upstream request failed ({type(exc).__name__})")
            await _ej(sd, 502, -32603, "Upstream error", rid)

    async def _init(self, b: Mapping[str, Any], hs: _H, sd: Any) -> None:
        rid, pm = _rid(b), b.get("params")
        rp0 = (
            cast(Mapping[str, Any], pm).get("protocolVersion") if isinstance(pm, Mapping) else None
        )
        try:
            async with self._post(b, hs) as r:
                if r.status_code != 200:
                    return await _ej(sd, 502, -32603, "Upstream error", rid)
                rh, us, res = (
                    list(r.headers.items()),
                    r.headers.get("mcp-session-id"),
                    await self._rone(r),
                )
                if not isinstance(rv := res.get("result"), Mapping):
                    return await (
                        _sr(sd, 200, _jb(res), _rh(rh, [_CT]))
                        if "error" in res
                        else _ej(sd, 502, -32603, "Upstream error", rid)
                    )
                cands = (cast(Mapping[str, Any], rv).get("protocolVersion"), rp0)
                pv = next((v for v in cands if isinstance(v, str) and _PRE.fullmatch(v)), None)
                try:
                    rec = self._ss.create(us, pv)
                except se.SessionCapacityError:
                    if us is not None:
                        await self._del(hs, us, pv)
                    return await _ej(sd, 503, -32000, "Session capacity reached", rid)
                await _sr(
                    sd, 200, _jb(res), _rh(rh, [_CT, ("mcp-session-id", rec.proxy_session_id)])
                )
        except (ssrf.SsrfError, sse.SseError, OSError, ValueError, RuntimeError) as exc:
            self._errlog(f"initialize failed ({type(exc).__name__})")
            await _ej(sd, 502, -32603, "Upstream error", rid)

    async def _call_surface(
        self,
        s: Any,
        b: dict[str, Any],
        hs: _H,
        ss: se.SessionRecord,
        sd: Any,
        meth: str,
        rid: Any,
        p: Mapping[str, Any],
    ) -> None:
        ir = meth == "resources/read"
        rt: object = p.get("uri") if ir else p.get("name")
        pol_s, an = (
            (self._b.resources, format_audit_resource_name(rt))
            if ir
            else (self._b.prompts, format_audit_prompt_name(rt))
        )
        ds = (
            gd.evaluate_resource(rt, self._b.resources)
            if ir
            else gd.evaluate_prompt(rt, cast(Any, p.get("arguments")), self._b.prompts)
        )
        if pol_s is None or ds.verdict != "allow":
            self._g._emit(s, _AK.POLICY_GATE, an, _V.DENY, ds.reason_code)
            msg = (
                "Method not found"
                if pol_s is None
                else f"{'Resource' if ir else 'Prompt'} denied by policy"
            )
            return await _ej(sd, 200, -32601 if pol_s is None else -32602, msg, rid)
        if not self._g._emit(s, _AK.POLICY_GATE, an, _V.ALLOW, ds.reason_code):
            return await _ej(sd, 200, -32603, "Audit failure", rid)
        fp = (
            {"uri": ds.canonical_uri}
            if ir
            else {"name": ds.target, "arguments": dict(ds.validated_args or {})}
        )
        await self._fwd(s, {**b, "params": fp}, hs, ss, sd, meth, an)

    async def _rpc(self, b: dict[str, Any], hs: _H, ss: se.SessionRecord, sd: Any) -> None:
        meth, rid, pm = b.get("method"), _rid(b), b.get("params")
        if not isinstance(meth, str):
            return await _ej(sd, 400, -32600, "Invalid Request", rid)
        p: Mapping[str, Any] = cast(Mapping[str, Any], pm) if isinstance(pm, Mapping) else {}
        with self._g.session(scenario_id=self._cfg.scenario_id):
            s, ep = self._g._acquire()
            try:
                if meth == "tools/call":
                    tn: object = p.get("name")
                    ta: object = p.get("arguments")
                    if (
                        gd.is_clean_str(tn)
                        and tn in self._pins
                        and _allows(self._b.tools, cast(str, tn), ta)
                        and (bk := await self._vpin(s, rid, cast(str, tn), hs, ss))
                    ):
                        return await _sr(sd, 200, _jb(bk), _rh([_CT]))
                    try:
                        cn, va, sha, _, _ = await self._g._gate_async(tn, ta, nae=True, keep=True)
                    except gd.ToolPolicyBlockedError as ex:
                        bk = _blk(
                            rid,
                            ex.decision,
                            ex.readback_summary,
                            ex.unverified_agent_text,
                            ex.call_sha256,
                        )
                        return await _sr(sd, 200, _jb(bk), _rh([_CT]))
                    return await self._fwd(
                        s, {**b, "params": {"name": cn, "arguments": va}}, hs, ss, sd, meth, cn, sha
                    )
                if meth in ("resources/read", "prompts/get"):
                    return await self._call_surface(s, b, hs, ss, sd, meth, rid, p)
                rm = (
                    meth in ("resources/list", "resources/templates/list")
                    and self._b.resources is None
                )
                if rm or (meth == "prompts/list" and self._b.prompts is None):
                    return await _ej(sd, 200, -32601, "Method not found", rid)
                await self._fwd(s, b, hs, ss, sd, meth, meth)
            finally:
                self._g._close_call(s, ep)

    async def _read_post(self, hs: _H, receive: Any) -> tuple[bytes | None, int, str]:
        try:
            wr.validate_post_content_type(hs)
            cl, cl_ok = _one(hs, "content-length")
            if not cl_ok:
                return None, 400, "Invalid Content-Length"
            wr.check_body_size(cl, 0)
            buf = bytearray()
            while True:
                if (ch := await receive()).get("type") == "http.disconnect":
                    return None, 0, ""
                buf.extend(ch.get("body", b""))
                wr.check_body_size(cl, len(buf))
                if not ch.get("more_body", False):
                    return bytes(buf), 200, ""
        except ValueError as exc:
            return None, int(getattr(exc, "status_code", 400)), str(exc)

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] == "lifespan":
            while (msg := await receive())["type"] != "lifespan.shutdown":
                if msg["type"] == "lifespan.startup":
                    await send({"type": "lifespan.startup.complete"})
            await self.aclose()
            return await send({"type": "lifespan.shutdown.complete"})
        if scope["type"] != "http":
            return
        hs = [(k.decode("latin-1"), v.decode("latin-1")) for k, v in scope.get("headers", ())]
        ac = self._cfg.auth_config
        fv = [v for k, v in hs if k.lower() in ac.forward_headers]
        tok = _RR.set(hd.HeaderRedactor.from_config(ac, extra_values=fv))
        try:
            try:
                wr.validate_host_header(hs, self._wire)
                wr.validate_origin_header(hs, self._wire)
            except ValueError:
                return await _ej(send, 403, -32600, "Forbidden")
            if (meth := str(scope.get("method", "")).upper()) not in ("POST", "DELETE"):
                return await _ej(
                    send, 405, -32600, "Method Not Allowed", ex=[("allow", "POST, DELETE")]
                )
            sid, ok = _one(hs, "mcp-session-id")
            if meth == "DELETE":
                if not ok or sid is None or self._ss.get(sid) is None:
                    return await _ej(send, 404, -32000, "Session not found")
                rec = self._ss.delete(sid)
                if rec and rec.upstream_session_id is not None:
                    await self._del(hs, rec.upstream_session_id, rec.protocol_version)
                return await _sr(send, 204, b"", _rh(()))
            body, est, emsg = await self._read_post(hs, receive)
            if body is None:
                return await (_ej(send, est, -32600, emsg) if est else asyncio.sleep(0))
            if not ok:
                return await _ej(send, 400, -32600, "Duplicate MCP-Session-Id")
            ss = self._ss.get(sid) if sid is not None else None
            if sid is not None and ss is None:
                return await _ej(send, 404, -32000, "Session not found")
            try:
                pd = wr.parse_and_validate_jsonrpc_body(
                    body, protocol_version=ss.protocol_version if ss else None
                )
            except ValueError as exc:
                return await _ej(
                    send,
                    int(getattr(exc, "status_code", 400)),
                    int(getattr(exc, "rpc_code", -32600)),
                    str(exc),
                )
            if isinstance(pd, list):
                if ss is None or any(x.get("method") == "initialize" for x in pd):
                    return await _ej(
                        send, 404 if ss is None else 400, -32600, "Invalid batch request"
                    )
                out: list[dict[str, Any]] = []
                for it in pd:
                    cap: list[bytes] = []

                    async def _cs(msg: dict[str, Any], _c: list[bytes] = cap) -> None:
                        if msg["type"] == "http.response.body" and msg.get("body"):
                            _c.append(msg["body"])

                    await self._rpc(it, hs, ss, _cs)
                    if cap:
                        out.append(cast(dict[str, Any], json.loads(b"".join(cap))))
                return await _sr(send, 200, _jb(out), _rh([_CT]))
            if pd.get("method") == "initialize":
                await self._init(pd, hs, send)
            elif ss is None:
                await _ej(send, 404, -32000, "Session not found")
            else:
                await self._rpc(pd, hs, ss, send)
        finally:
            _RR.reset(tok)


def build_asgi_app(
    config: HttpProxyConfig,
    bundle: gd.PolicyBundle,
    *,
    client: Any | None = None,
    session_store: se.SessionStore | None = None,
    err_stream: TextIO | None = None,
    schema_verifier: SchemaVerifierFn | None = None,
) -> Any:
    """Wrap HttpMcpProxyApp in Starlette via lazy import (requires tiergate[http])."""
    try:
        st_cls = importlib.import_module("starlette.applications").Starlette
        mount = importlib.import_module("starlette.routing").Mount
    except ImportError as exc:
        raise ImportError(_EX) from exc
    px = HttpMcpProxyApp(
        config,
        bundle,
        client=client,
        session_store=session_store,
        err_stream=err_stream,
        schema_verifier=schema_verifier,
    )

    @asynccontextmanager
    async def _life(_app: Any) -> AsyncGenerator[None]:
        try:
            yield
        finally:
            await px.aclose()

    return st_cls(lifespan=_life, routes=[mount("/", app=px)])


async def run_http_proxy(
    config: HttpProxyConfig,
    bundle: gd.PolicyBundle,
    *,
    err_stream: TextIO | None = None,
    schema_verifier: SchemaVerifierFn | None = None,
) -> int:
    """Serve the Streamable HTTP MCP proxy via lazily imported Uvicorn (server_header=False)."""
    try:
        uv = importlib.import_module("uvicorn")
    except ImportError as exc:
        raise ImportError(_EX) from exc
    err = sys.stderr if err_stream is None else err_stream
    app = build_asgi_app(config, bundle, err_stream=err, schema_verifier=schema_verifier)
    try:
        cfg = uv.Config(app, host=config.listen_host, port=config.listen_port, server_header=False)
        await uv.Server(cfg).serve()
        return 0
    except Exception as exc:
        _log(
            err,
            hd.HeaderRedactor.from_config(config.auth_config),
            f"server failed ({type(exc).__name__})",
        )
        return 2


def run_http_proxy_sync(
    config: HttpProxyConfig,
    bundle: gd.PolicyBundle,
    *,
    err_stream: TextIO | None = None,
    schema_verifier: SchemaVerifierFn | None = None,
) -> int:
    """Synchronous entrypoint for run_http_proxy returning exit code 0 or 2."""
    return asyncio.run(
        run_http_proxy(config, bundle, err_stream=err_stream, schema_verifier=schema_verifier)
    )
