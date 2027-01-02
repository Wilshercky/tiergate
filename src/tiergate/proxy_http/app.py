"""Pure ASGI 3.0 Streamable HTTP MCP security proxy (ADR-0010, Slice 2a)."""

from __future__ import annotations

import asyncio
import importlib
import json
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
from . import pin, sse, ssrf
from . import sessions as se
from . import wire as wr

type _H = Sequence[tuple[str, str]]
type _Ctx = tuple[Any, str, str, str | None, bool, Any]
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
_SL = frozenset({"resources/list", "resources/templates/list", "prompts/list"})
_SURF = ("resources/read", "resources/subscribe", "resources/unsubscribe", "prompts/get")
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
    endpoint_path: str = "/mcp"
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
    session_ttl_seconds: float = se.DEFAULT_SESSION_TTL_SECONDS
    max_sessions: int = se.DEFAULT_MAX_SESSIONS
    max_body_bytes: int = wr.MAX_BODY_BYTES
    scenario_id: str = "mcp-http-proxy"

    def __post_init__(self) -> None:
        wr.validate_listen_config(
            host=self.listen_host,
            port=self.listen_port,
            allow_non_loopback=self.allow_non_loopback,
            allow_hosts=self.allow_hosts,
            allow_origins=self.allow_origins,
        )
        ssrf.validate_upstream_url(self.upstream_url, allow_insecure_http=self.allow_insecure_http)
        ep = self.endpoint_path
        if not gd.is_clean_str(ep) or not ep.startswith("/") or any(c.isspace() for c in ep):
            raise ValueError("endpoint_path must start with '/' and contain no whitespace/controls")
        pin.validate_positive_timeout(self.verify_timeout_seconds, "verify_timeout_seconds")
        pin.validate_positive_timeout(self.upstream_timeout_seconds, "upstream_timeout_seconds")
        pin.validate_positive_timeout(self.session_ttl_seconds, "session_ttl_seconds")
        if type(self.max_sessions) is not int or self.max_sessions < 1:
            raise ValueError("max_sessions must be a positive integer")
        if type(self.max_body_bytes) is not int or self.max_body_bytes < 1:
            raise ValueError("max_body_bytes must be a positive integer")
        if not gd.is_clean_str(self.scenario_id) or (
            self.audit_jsonl is not None and not gd.is_clean_str(self.audit_jsonl)
        ):
            raise ValueError("scenario_id and audit_jsonl must be clean non-empty strings")


def _log(err: TextIO | None, red: hd.HeaderRedactor, msg: str) -> None:
    if err is not None:
        with suppress(OSError, ValueError, AttributeError):
            err.write(red.redact_text(f"tiergate mcp-http-proxy: {msg}\n"))
            err.flush()


class _RedSink:
    def __init__(self, inner: au.JsonlAuditSink, base: hd.HeaderRedactor, err: TextIO) -> None:
        self._in, self._base, self._err = inner, base, err

    def emit(self, event: au.AuditEvent) -> None:
        r = _RR.get() or self._base
        u = {
            k: r.redact_text(v)[:512] if k == "readback_summary" else r.redact_text(v)
            for k in ("tool_name", "readback_summary", "detail")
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
    return json.dumps(o, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _er(c: int, msg: str, rid: str | int | None = None) -> dict[str, object]:
    return wr.build_jsonrpc_error(c, msg, request_id=rid)


def _one(hs: _H, k: str) -> tuple[str | None, bool]:
    vs = [v for h, v in hs if h.lower() == k]
    return (vs[0], True) if len(vs) == 1 else (None, not vs)


def _rid(o: Mapping[str, Any]) -> str | int | None:
    r = o.get("id")
    return r if isinstance(r, (str, int)) and not isinstance(r, bool) else None


def _is_sse(r: Any) -> bool:
    return "text/event-stream" in str(r.headers.get("content-type", "")).lower()


def _check_frame(o: dict[str, Any], has_id: bool, rid: str | int | None) -> None:
    if not any(k in o for k in ("method", "result", "error")):
        raise sse.SseError("Invalid JSON-RPC frame")
    if "method" in o and any(k in o for k in ("id", "result", "error")):
        raise sse.SseError("Server-initiated JSON-RPC request rejected")
    if "result" in o or "error" in o:
        oid = o.get("id")
        if not has_id or "id" not in o or type(oid) is not type(rid) or oid != rid:
            raise sse.SseError("Upstream JSON-RPC response id mismatch")


def _is_qblock(o: Mapping[str, Any]) -> bool:
    if "error" in o:
        return True
    r0 = o.get("result")
    if not isinstance(r0, Mapping) or not (rm := cast(Mapping[str, Any], r0)).get("isError"):
        return False
    c0 = rm.get("content")
    if not isinstance(c0, list) or len(cs := cast(list[object], c0)) != 1:
        return False
    return (
        isinstance(cs[0], Mapping)
        and isinstance(t0 := cast(Mapping[str, Any], cs[0]).get("text"), str)
        and t0.startswith("{")
        and '"tiergate_response_blocked":true' in t0
    )


def _rh(raw: _H, ex: _H = ()) -> list[tuple[bytes, bytes]]:
    blk = _STRIP | {
        t.strip().lower() for k, v in raw if k.lower() == "connection" for t in v.split(",")
    }
    kp = [
        (k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in raw if k.lower() not in blk
    ]
    return [*kp, *((k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in ex)]


async def _sb(sd: Any, b: bytes, more: bool = True) -> None:
    await sd({"type": "http.response.body", "body": b, "more_body": more})


async def _sr(sd: Any, st: int, b: bytes, hs: list[tuple[bytes, bytes]]) -> None:
    await sd({"type": "http.response.start", "status": st, "headers": hs})
    await _sb(sd, b, False)


async def _ej(sd: Any, st: int, c: int, msg: str, rid: Any = None, ex: _H = ()) -> None:
    await _sr(sd, st, _jb(_er(c, msg, rid)), _rh((), [_CT, *ex]))


async def _watch_disc(recv: Any) -> bool:
    while True:
        msg = await recv()
        if msg.get("type") == "http.disconnect":
            return True
        if not msg.get("more_body", False):
            await asyncio.Future[None]()


def _blk(rid: Any, d: m.PolicyGateDecision, *rest: str | None) -> dict[str, Any]:
    vs = (
        True,
        d.tool_name,
        d.verdict.value,
        d.reason_code.value,
        _D[d.reason_code],
        *(rest or (None,) * 3),
    )
    res = {
        "content": [
            {"type": "text", "text": m.canonical_json_dumps(dict(zip(_BK, vs, strict=True)))}
        ],
        "isError": True,
    }
    return {"jsonrpc": "2.0", "id": rid, "result": res}


def _allows(p: pol.ToolPolicy, name: str, raw: object) -> bool:
    args: object = {} if raw is None else raw
    if not isinstance(args, Mapping):
        return False
    try:
        return (
            pol.evaluate_tool_policy(
                m.ToolCall(name=name, arguments=cast(Mapping[str, Any], args)), policy=p
            ).verdict
            is _V.ALLOW
        )
    except (ValueError, TypeError, RecursionError):
        return False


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
        self._wire = wr.validate_listen_config(
            host=c.listen_host,
            port=c.listen_port,
            allow_non_loopback=c.allow_non_loopback,
            allow_hosts=c.allow_hosts,
            allow_origins=c.allow_origins,
        )
        self._red, self._owns = hd.HeaderRedactor.from_config(c.auth_config), client is None
        t = ssrf.validate_upstream_url(c.upstream_url, allow_insecure_http=c.allow_insecure_http)
        self._cl = (
            ssrf.build_ssrf_guarded_client(t, timeout_seconds=c.upstream_timeout_seconds)
            if client is None
            else client
        )
        self._ss = session_store or se.SessionStore(
            ttl_seconds=c.session_ttl_seconds, max_sessions=c.max_sessions
        )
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
        self._sv: SchemaVerifierFn | None = (
            schema_verifier
            if schema_verifier is not None
            else (
                pin.build_http_schema_verifier(
                    self._cl,
                    c.upstream_url,
                    c.auth_config,
                    max_body_bytes=c.max_body_bytes,
                    verify_timeout_seconds=c.verify_timeout_seconds,
                )
                if c.enforce_schema_hashes
                else None
            )
        )

    async def aclose(self) -> None:
        if self._owns:
            await self._cl.aclose()
        if self._sk is not None:
            self._sk.close()

    def _errlog(self, msg: str) -> None:
        _log(self._err, _RR.get() or self._red, msg)

    def _uh(self, hs: _H, sid: str | None = None, pv: str | None = None) -> dict[str, str]:
        return {
            **hd.build_upstream_headers(
                hs, self._cfg.auth_config, upstream_session_id=sid, protocol_version=pv
            ),
            "content-type": "application/json",
            "accept": "application/json, text/event-stream",
            "accept-encoding": "identity",
        }

    def _post(
        self, b: Mapping[str, Any], hs: _H, sid: str | None = None, pv: str | None = None
    ) -> Any:
        return self._cl.stream(
            "POST", self._cfg.upstream_url, content=_jb(b), headers=self._uh(hs, sid, pv)
        )

    async def _del(self, hs: _H, sid: str, pv: str | None) -> None:
        try:
            async with self._cl.stream(
                "DELETE", self._cfg.upstream_url, headers=self._uh(hs, sid, pv)
            ):
                return
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._errlog(f"upstream DELETE failed ({type(exc).__name__})")

    async def _rone(self, r: Any, has_id: bool, rid: str | int | None) -> dict[str, Any]:
        mb = self._cfg.max_body_bytes
        if _is_sse(r):
            psr, out = sse.SseEventParser(max_bytes=mb), cast(dict[str, Any] | None, None)
            async for ch in r.aiter_bytes():
                for _, _, o in psr.feed(ch):
                    if o is not None:
                        _check_frame(o, has_id, rid)
                        out = o if ("result" in o or "error" in o) else out
            psr.finish()
            if out is None:
                raise sse.SseError("Missing SSE JSON-RPC response")
            return out
        buf = bytearray()
        async for ch in r.aiter_bytes():
            if len(buf) + len(ch) > mb:
                raise sse.SseError("Upstream JSON exceeds maximum size")
            buf.extend(ch)
        if not isinstance(p := sse.parse_strict_json(bytes(buf).decode("utf-8")), dict):
            raise sse.SseError("Upstream JSON-RPC must be an object")
        po = cast(dict[str, Any], p)
        _check_frame(po, has_id, rid)
        return po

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
            async with asyncio.timeout(self._cfg.verify_timeout_seconds):
                why = await self._sv(nm, self._pins[nm], hs, ss)
        except asyncio.CancelledError:
            raise
        except TimeoutError:
            why = "upstream_timeout"
        except Exception as exc:
            why = "upstream_timeout" if pin.is_timeout_exc(exc) else "upstream_error"
        return (
            None
            if why is None
            else self._pdeny(
                s, rid, nm, _RC.SCHEMA_VIOLATION if why in _SRC else _RC.INTERNAL_ERROR, why
            )
        )

    def _audit_gate(
        self,
        s: Any,
        sd: Any,
        an: str,
        ok: bool,
        rc: m.PolicyReasonCode,
        msg: str,
        rid: Any,
        code: int = -32602,
    ) -> tuple[bool, Any]:
        if not ok:
            self._g._emit(s, _AK.POLICY_GATE, an, _V.DENY, rc)
            return False, _ej(sd, 200, code, msg, rid)
        if not self._g._emit(s, _AK.POLICY_GATE, an, _V.ALLOW, rc):
            return False, _ej(sd, 200, -32603, "Audit failure", rid)
        return True, None

    def _check_res_cap(self, s: Any, res: object, tgt: str) -> bool:
        rp = self._b.resources
        if (
            rp is None
            or not isinstance(res, Mapping)
            or not isinstance(cs := cast(Mapping[str, Any], res).get("contents"), list)
        ):
            return False
        tot = sum(
            (len(t.encode("utf-8")) if isinstance(t := em.get("text"), str) else 0)
            + (len(bl.encode("utf-8")) if isinstance(bl := em.get("blob"), str) else 0)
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

    def _xf(self, ctx: _Ctx, o: dict[str, Any]) -> dict[str, Any]:
        s, meth, tgt, sha, _, _ = ctx
        if meth == "tools/list" and "result" in o:
            return sse.filter_tools_list_payload(
                o,
                self._b,
                enforce_schema_hashes=self._cfg.enforce_schema_hashes,
                on_pin_error=lambda n, w: self._errlog(f"schema_sha256 failed for {n} ({w})"),
            )
        if meth in _SL and "result" in o:
            return sse.filter_surface_list_payload(o, self._b, method=meth)
        if meth not in ("tools/call", "resources/read", "prompts/get") or "result" not in o:
            return o
        if meth == "resources/read" and self._check_res_cap(s, o.get("result"), tgt):
            return _er(-32603, "Resource withheld by policy", _rid(o))
        if meth == "tools/call" and sse.is_input_required_result(o.get("result")):
            o, sigs = sse.reject_input_required(o, tgt)
            if not self._g._emit_quarantine(s, tgt, sha, _V.DENY, _RC.INTERNAL_ERROR, sigs):
                return _er(-32603, "Audit failure", _rid(o))
            return o
        if self._cfg.quarantine_responses:
            o, sigs = sse.quarantine_jsonrpc_result(o, method=meth, target_name=tgt)
            if sigs:
                blk = _is_qblock(o)
                rc = (
                    next((v for k, v in sse.BLOCK_RC.items() if k in sigs), _RC.SCHEMA_VIOLATION)
                    if blk
                    else None
                )
                if not self._g._emit_quarantine(
                    s, tgt, sha, _V.DENY if blk else _V.ALLOW, rc, sigs
                ):
                    return _er(-32603, "Audit failure", _rid(o))
        return o

    async def _stream_sse(self, ctx: _Ctx, r: Any, rh: _H, sd: Any, recv: Any) -> None:
        _, _, _, _, has_id, rid = ctx
        psr, st = sse.SseEventParser(max_bytes=self._cfg.max_body_bytes), False

        async def _pump() -> None:
            nonlocal st
            try:
                async for ch in r.aiter_bytes():
                    for et, eid, o in psr.feed(ch):
                        oo: dict[str, Any] | None = None
                        if o is not None:
                            _check_frame(o, has_id, rid)
                            oo = self._xf(ctx, o)
                        if not st:
                            st = True
                            await sd(
                                {
                                    "type": "http.response.start",
                                    "status": 200,
                                    "headers": _rh(rh, [_SS]),
                                }
                            )
                        await _sb(sd, sse.format_sse_event(oo, event=et, event_id=eid))
                psr.finish()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._errlog(f"upstream SSE failed ({type(exc).__name__})")
                if not st:
                    return await _ej(sd, 502, -32603, "Upstream SSE error", rid)
                with suppress(Exception):
                    await _sb(sd, sse.format_sse_event(_er(-32603, "Upstream SSE error", rid)))
                    await _sb(sd, b"", False)
                return
            if not st:
                return await _ej(sd, 502, -32603, "Empty upstream SSE", rid)
            await _sb(sd, b"", False)

        if recv is None:
            return await _pump()
        pt, wt = asyncio.create_task(_pump()), asyncio.create_task(_watch_disc(recv))
        try:
            done, _ = await asyncio.wait({pt, wt}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for t in (pt, wt):
                if not t.done():
                    t.cancel()
                    with suppress(asyncio.CancelledError, Exception):
                        await t
        if pt in done:
            await pt

    async def _fwd(
        self,
        ctx: _Ctx,
        b: Mapping[str, Any],
        hs: _H,
        ss: se.SessionRecord,
        sd: Any,
        recv: Any = None,
    ) -> None:
        _, _, _, _, has_id, rid = ctx
        try:
            async with self._post(b, hs, ss.upstream_session_id, ss.protocol_version) as r:
                rh = list(r.headers.items())
                if r.status_code == 202:
                    return await _sr(sd, 202, b"", _rh(rh))
                if r.status_code != 200:
                    return await _ej(sd, 502, -32603, "Upstream error", rid)
                if _is_sse(r):
                    return await self._stream_sse(ctx, r, rh, sd, recv)
                await _sr(
                    sd, 200, _jb(self._xf(ctx, await self._rone(r, has_id, rid))), _rh(rh, [_CT])
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._errlog(f"upstream request failed ({type(exc).__name__})")
            await _ej(sd, 502, -32603, "Upstream error", rid)

    async def _init(self, b: Mapping[str, Any], hs: _H, sd: Any) -> None:
        has_id, rid, pm = "id" in b, _rid(b), b.get("params")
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
                    await self._rone(r, has_id, rid),
                )
                if not isinstance(rv := res.get("result"), Mapping):
                    return await (
                        _sr(sd, 200, _jb(res), _rh(rh, [_CT]))
                        if "error" in res
                        else _ej(sd, 502, -32603, "Upstream error", rid)
                    )
                pv = next(
                    (
                        v
                        for v in (cast(Mapping[str, Any], rv).get("protocolVersion"), rp0)
                        if isinstance(v, str) and _PRE.fullmatch(v)
                    ),
                    None,
                )
                try:
                    rec = self._ss.create(us, pv)
                except se.SessionCapacityError:
                    if us is not None:
                        await self._del(hs, us, pv)
                    return await _ej(sd, 503, -32000, "Session capacity reached", rid)
                await _sr(
                    sd, 200, _jb(res), _rh(rh, [_CT, ("mcp-session-id", rec.proxy_session_id)])
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._errlog(f"initialize failed ({type(exc).__name__})")
            await _ej(sd, 502, -32603, "Upstream error", rid)

    async def _call_surface(
        self,
        s: Any,
        b: dict[str, Any],
        hs: _H,
        ss: se.SessionRecord,
        sd: Any,
        p: Mapping[str, Any],
        recv: Any,
    ) -> None:
        meth, rid = str(b["method"]), _rid(b)
        ir = meth != "prompts/get"
        pol_s, an = (
            (self._b.resources, format_audit_resource_name(p.get("uri")))
            if ir
            else (self._b.prompts, format_audit_prompt_name(p.get("name")))
        )
        ds = (
            gd.evaluate_resource(p.get("uri"), self._b.resources)
            if ir
            else gd.evaluate_prompt(p.get("name"), cast(Any, p.get("arguments")), self._b.prompts)
        )
        msg = (
            "Method not found"
            if pol_s is None
            else f"{'Resource' if ir else 'Prompt'} denied by policy"
        )
        ok, coro = self._audit_gate(
            s,
            sd,
            an,
            pol_s is not None and ds.verdict == "allow",
            ds.reason_code,
            msg,
            rid,
            -32601 if pol_s is None else -32602,
        )
        if not ok:
            return await coro
        fp = (
            {"uri": ds.canonical_uri}
            if ir
            else {"name": ds.target, "arguments": dict(ds.validated_args or {})}
        )
        await self._fwd((s, meth, an, None, "id" in b, rid), {**b, "params": fp}, hs, ss, sd, recv)

    async def _call_complete(
        self,
        s: Any,
        b: dict[str, Any],
        hs: _H,
        ss: se.SessionRecord,
        sd: Any,
        p: Mapping[str, Any],
        recv: Any,
    ) -> None:
        rid, ref = _rid(b), p.get("ref")
        rm: Mapping[str, Any] = cast(Mapping[str, Any], ref) if isinstance(ref, Mapping) else {}
        rt = rm.get("type")
        if rt == "ref/prompt":
            pp, nm = self._b.prompts, rm.get("name")
            an = format_audit_prompt_name(nm)
            ok = (
                pp is not None
                and isinstance(nm, str)
                and (rl := pp.rules.get(nm)) is not None
                and rl.verdict == "allow"
            )
            code = -32601 if pp is None else -32602
        elif rt == "ref/resource":
            rp, u = self._b.resources, rm.get("uri")
            an = format_audit_resource_name(u)
            ok = sse.allow_resource_uri(u, rp, template=isinstance(u, str) and "{" in u)
            code = -32601 if rp is None else -32602
        else:
            an, ok, code = "completion:<invalid>", False, -32602
        go, coro = self._audit_gate(
            s,
            sd,
            an,
            ok,
            _RC.ALLOWLISTED_READ_ONLY if ok else _RC.POLICY_DENIED,
            "Completion denied by policy",
            rid,
            code,
        )
        if not go:
            return await coro
        await self._fwd((s, "completion/complete", an, None, "id" in b, rid), b, hs, ss, sd, recv)

    async def _rpc(
        self, b: dict[str, Any], hs: _H, ss: se.SessionRecord, sd: Any, recv: Any
    ) -> None:
        meth, has_id, rid, pm = b.get("method"), "id" in b, _rid(b), b.get("params")
        if not isinstance(meth, str):
            return await _ej(sd, 400, -32600, "Invalid Request", rid)
        p: Mapping[str, Any] = cast(Mapping[str, Any], pm) if isinstance(pm, Mapping) else {}
        with self._g.session(scenario_id=self._cfg.scenario_id):
            s, ep = self._g._acquire()
            try:
                if meth == "tools/call":
                    tn, ta = p.get("name"), p.get("arguments")
                    if (
                        gd.is_clean_str(tn)
                        and tn in self._pins
                        and _allows(self._b.tools, cast(str, tn), ta)
                        and (bk := await self._vpin(s, rid, cast(str, tn), hs, ss))
                    ):
                        return await _sr(sd, 200, _jb(bk), _rh((), [_CT]))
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
                        return await _sr(sd, 200, _jb(bk), _rh((), [_CT]))
                    return await self._fwd(
                        (s, meth, cn, sha, has_id, rid),
                        {**b, "params": {"name": cn, "arguments": va}},
                        hs,
                        ss,
                        sd,
                        recv,
                    )
                if meth in _SURF:
                    return await self._call_surface(s, b, hs, ss, sd, p, recv)
                if meth == "completion/complete":
                    return await self._call_complete(s, b, hs, ss, sd, p, recv)
                if (
                    meth == "resources/templates/list"
                    and self._b.resources is not None
                    and not self._b.resources.allow_templates
                ):
                    return await _sr(
                        sd,
                        200,
                        _jb({"jsonrpc": "2.0", "id": rid, "result": {"resourceTemplates": []}}),
                        _rh((), [_CT]),
                    )
                if (
                    meth in ("resources/list", "resources/templates/list")
                    and self._b.resources is None
                ) or (meth == "prompts/list" and self._b.prompts is None):
                    return await _ej(sd, 200, -32601, "Method not found", rid)
                await self._fwd((s, meth, meth, None, has_id, rid), b, hs, ss, sd, recv)
            finally:
                self._g._close_call(s, ep)

    async def _run_batch(
        self, pd: list[dict[str, Any]], hs: _H, ss: se.SessionRecord | None, sd: Any, recv: Any
    ) -> None:
        if ss is None or any(x.get("method") == "initialize" for x in pd):
            return await _ej(sd, 404 if ss is None else 400, -32600, "Invalid batch request")
        out: list[dict[str, Any]] = []
        try:
            for it in pd:
                cap, ct = list[bytes](), [""]

                async def _cs(
                    msg: dict[str, Any], _c: list[bytes] = cap, _ct: list[str] = ct
                ) -> None:
                    if msg["type"] == "http.response.start":
                        _ct[0] = next(
                            (
                                v.decode("latin-1").lower()
                                for k, v in msg.get("headers", ())
                                if k.lower() == b"content-type"
                            ),
                            "",
                        )
                    elif msg["type"] == "http.response.body" and msg.get("body"):
                        _c.append(msg["body"])

                await self._rpc(it, hs, ss, _cs, recv)
                if cap:
                    raw_b = b"".join(cap)
                    if "text/event-stream" in ct[0]:
                        psr = sse.SseEventParser(max_bytes=self._cfg.max_body_bytes)
                        out.extend(
                            o
                            for _, _, o in psr.feed(raw_b)
                            if o is not None and ("result" in o or "error" in o)
                        )
                        psr.finish()
                    else:
                        out.append(cast(dict[str, Any], json.loads(raw_b)))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._errlog(f"batch failed ({type(exc).__name__})")
            return await _ej(sd, 502, -32603, "Upstream error")
        await (_sr(sd, 200, _jb(out), _rh((), [_CT])) if out else _sr(sd, 202, b"", _rh(())))

    async def _read_post(self, hs: _H, receive: Any) -> tuple[bytes | None, int, str]:
        try:
            wr.validate_post_content_type(hs)
            cl, cl_ok = _one(hs, "content-length")
            if not cl_ok:
                return None, 400, "Invalid Content-Length"
            wr.check_body_size(cl, 0, max_bytes=self._cfg.max_body_bytes)
            buf = bytearray()
            while True:
                if (ch := await receive()).get("type") == "http.disconnect":
                    return None, 0, ""
                buf.extend(ch.get("body", b""))
                wr.check_body_size(cl, len(buf), max_bytes=self._cfg.max_body_bytes)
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
        if scope["type"] == "websocket":
            return await send({"type": "websocket.close", "code": 1008})
        if scope["type"] != "http":
            return
        hs = [(k.decode("latin-1"), v.decode("latin-1")) for k, v in scope.get("headers", ())]
        ac = self._cfg.auth_config
        tok = _RR.set(
            hd.HeaderRedactor.from_config(
                ac, extra_values=[v for k, v in hs if k.lower() in ac.forward_headers]
            )
        )
        try:
            try:
                wr.validate_host_header(hs, self._wire)
                wr.validate_origin_header(hs, self._wire)
            except ValueError:
                return await _ej(send, 403, -32600, "Forbidden")
            if scope.get("path") != self._cfg.endpoint_path:
                return await _ej(send, 404, -32600, "Not Found")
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
                return await self._run_batch(pd, hs, ss, send, receive)
            if pd.get("method") == "initialize":
                await self._init(pd, hs, send)
            elif ss is None:
                await _ej(send, 404, -32000, "Session not found")
            else:
                await self._rpc(pd, hs, ss, send, receive)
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
        await uv.Server(
            uv.Config(app, host=config.listen_host, port=config.listen_port, server_header=False)
        ).serve()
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
    try:
        return asyncio.run(
            run_http_proxy(config, bundle, err_stream=err_stream, schema_verifier=schema_verifier)
        )
    except KeyboardInterrupt:
        return 0
