"""Single shared in-process TiergateMcpGate engine for MCP servers and clients (ADR-0007)."""

from __future__ import annotations

import copy
import dataclasses
import importlib
import inspect
import re
import types
import weakref
from collections.abc import Awaitable, Callable, Iterable, Mapping, MutableMapping
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial, wraps
from typing import Annotated, Any, Literal, Union, cast, get_args, get_origin, get_type_hints

from tiergate.audit import REASON_CODE_DEFAULT_DETAILS, AuditSink
from tiergate.guard import ApprovalHandler, GuardSession, ToolGuard, ToolPolicyBlockedError
from tiergate.models import JsonValue, PolicyGateVerdict, QuarantinedTicket, canonical_json_dumps
from tiergate.policies import ToolPolicy

_MCP_ERR = "MCP SDK support requires optional extra tiergate[mcp]: pip install 'tiergate[mcp]'"
_EMPTY: frozenset[int] = frozenset()
_MAP_T, _REQ_KEYS = (dict, Mapping, MutableMapping), ("tools/call", "CallToolRequest")
_MAP_RE = re.compile(r"^(?:(?:collections\.abc|typing)\.)?(?:[dD]ict|(?:Mutable)?Mapping)(?:\[|$)")
_B_KEYS = "tiergate_blocked tool_name verdict reason_code detail readback_summary call_sha256"
_MCP_ATTRS = ("CallToolResult", "TextContent", "CallToolRequest", "ServerResult")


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


def _req_bool(val: object, name: str, default: bool | None = None) -> bool:
    if val is None and default is not None:
        return default
    if not isinstance(val, bool):
        raise TypeError(f"{name} must be a bool")
    return val


def _load_mcp_types(*, require: bool = False) -> tuple[Any, Any, Any, Any] | None:
    try:
        mt = importlib.import_module("mcp.types")
    except ImportError as exc:
        if require:
            raise ImportError(_MCP_ERR) from exc
        return None
    v = tuple(getattr(mt, k, None) for k in _MCP_ATTRS)
    if v[0] is not None and v[1] is not None:
        return cast(tuple[Any, Any, Any, Any], v)
    if require:
        raise ImportError(_MCP_ERR)
    return None


def _is_async(obj: object) -> bool:
    while isinstance(obj, partial):
        obj = obj.func
    obj_c = callable(obj) and not inspect.isclass(obj) and not inspect.isroutine(obj)
    t: object = type(obj).__call__ if obj_c else obj
    return inspect.iscoroutinefunction(t) or inspect.isasyncgenfunction(t)


def _copy_with(obj: Any, **updates: Any) -> Any:
    if callable(getattr(obj, "model_copy", None)):
        return obj.model_copy(update=updates)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.replace(obj, **updates)
    if isinstance(obj, Mapping):
        return {**cast(Mapping[str, Any], obj), **updates}
    copied: Any = copy.copy(obj)
    for k, v in updates.items():
        setattr(copied, k, v)
    return copied


def _handlers_attr(s: Any) -> str | None:
    for a in ("request_handlers", "_request_handlers"):
        if isinstance(getattr(s, a, None), dict):
            return a
    return None


def _req_parts(req: Any) -> tuple[Any, Any]:
    if hasattr(req, "params"):
        return getattr(req.params, "name", None), getattr(req.params, "arguments", None)
    inn = cast(Mapping[str, Any], req).get("params", req) if isinstance(req, Mapping) else None
    if isinstance(inn, Mapping):
        im = cast(Mapping[str, Any], inn)
        return im.get("name"), im.get("arguments")
    return None, None


def _replace_req(req: Any, name: str, args: dict[str, JsonValue]) -> Any:
    if hasattr(req, "params"):
        return _copy_with(req, params=_copy_with(req.params, name=name, arguments=args))
    if isinstance(req, Mapping):
        rm = cast(Mapping[str, Any], req)
        if isinstance(rm.get("params"), Mapping):
            return {**rm, "params": _copy_with(rm["params"], name=name, arguments=args)}
        return {**rm, "name": name, "arguments": args}
    return req


def _unwrap_opt(ann: Any) -> tuple[Any, bool]:
    o, g = get_origin(ann), get_args(ann)
    if o is Annotated:
        return _unwrap_opt(g[0])
    if o in (types.UnionType, Union):
        nn = [x for x in g if x is not type(None)]
        return (_unwrap_opt(nn[0])[0] if len(nn) == 1 else ann), (type(None) in g)
    return ann, False


def _is_map_ann(ann: Any) -> bool:
    inner, _ = _unwrap_opt(ann)
    if isinstance(inner, str):
        s = inner.replace(" ", "")
        s = s[9:-1] if (s.startswith("Optional[") and s.endswith("]")) else s
        parts = [p for p in s.split("|") if p != "None"]
        return len(parts) == 1 and bool(_MAP_RE.match(parts[0]))
    return inner in _MAP_T or get_origin(inner) in _MAP_T


def _can_deliver(sig: inspect.Signature, fields: set[str]) -> bool:
    po = [p.name for p in sig.parameters.values() if p.kind is p.POSITIONAL_ONLY]
    pos = [None for n in po if n in fields]
    if len(pos) < len(po) and any(n in fields for n in po[len(pos) :]):
        return False
    ps = set(po)
    try:
        sig.bind(*pos, **{k: None for k in fields if k not in ps})
    except TypeError:
        return False
    return True


def _prep_call(
    sig: inspect.Signature,
    p0: inspect.Parameter | None,
    flags: tuple[bool, bool, bool, bool],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[bool, Any, bool]:
    map_ann, untyped, nullable_p0, deliver_ok = flags
    if p0 is not None and map_ann:
        if len(args) == 1 and not kwargs:
            return True, args[0], False
        if not args and set(kwargs) == {p0.name}:
            return True, kwargs[p0.name], False
        ok = not args and not kwargs and p0.default is not p0.empty
        return (True, p0.default, False) if ok else (True, None, True)
    one_pos = p0 is not None and untyped and len(args) == 1 and not kwargs
    if one_pos and (isinstance(args[0], Mapping) or (args[0] is None and not nullable_p0)):
        return True, cast(Any, args[0]), False
    try:
        (bound := sig.bind(*args, **kwargs)).apply_defaults()
    except TypeError:
        return False, None, True
    raw: dict[str, Any] = dict(bound.arguments)
    for p in sig.parameters.values():
        if p.kind is p.VAR_POSITIONAL and raw.pop(p.name, ()):
            return False, None, True
        if p.kind is p.VAR_KEYWORD:
            raw.update(raw.pop(p.name, {}))
    return (False, raw, False) if deliver_ok else (False, None, True)


def _invoke(
    use_map: bool, sig: inspect.Signature, fn: Callable[..., Any], va: dict[str, JsonValue]
) -> Any:
    if use_map:
        return fn(va)
    po = [p.name for p in sig.parameters.values() if p.kind is p.POSITIONAL_ONLY]
    ps = set(po)
    pos = [va[n] for n in po if n in va]
    return fn(*pos, **{k: v for k, v in va.items() if k not in ps})


class _InterceptingHandlers(dict[Any, Any]):
    """Dict subclass wrapping CallToolRequest handlers registered before or after wrap_server."""

    def __init__(self, existing: Mapping[Any, Any], gid: int, wrap_fn: Any) -> None:
        super().__init__()
        self.gate_id, self._wrap_entry = gid, wrap_fn
        self.update(existing)

    def __setitem__(self, key: Any, value: Any) -> None:
        super().__setitem__(key, self._wrap_entry(key, value))

    def setdefault(self, key: Any, default: Any = None) -> Any:
        if key not in self:
            self[key] = default
        return self[key]

    def update(self, *args: Any, **kwargs: Any) -> None:
        if len(args) > 1:
            raise TypeError(f"update expected at most 1 argument, got {len(args)}")
        o: Any = args[0] if args else ()
        pairs: Iterable[tuple[Any, Any]] = (
            cast(Mapping[Any, Any], o).items() if isinstance(o, Mapping) else o
        )
        for k, v in (*pairs, *kwargs.items()):
            self[k] = v


type _CM = tuple[Any, TiergateMcpGate, bool, bool]
_CLIENT_META: weakref.WeakKeyDictionary[_GatedClientSession, _CM] = weakref.WeakKeyDictionary()


def _item_name(t: Any) -> Any:
    return (
        cast(Mapping[str, Any], t).get("name")
        if isinstance(t, Mapping)
        else getattr(t, "name", None)
    )


class _GatedClientSession:
    """Lightweight client proxy gating call_tool and filtering list_tools."""

    def __init__(self, s: Any, g: TiergateMcpGate, rb: bool, fl: bool, ok: frozenset[str]) -> None:
        self._session, self._gate, self._allowed, self._rb, self._fl = s, g, ok, rb, fl
        _CLIENT_META[self] = (s, g, rb, fl)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._session, name)

    async def __aenter__(self) -> _GatedClientSession:
        await self._session.__aenter__()
        return self

    async def __aexit__(self, *exc_info: object) -> Any:
        return await self._session.__aexit__(*exc_info)

    async def call_tool(self, name: Any, arguments: Any = None, *args: Any, **kwargs: Any) -> Any:
        async def _exec(cname: str, va: dict[str, JsonValue]) -> Any:
            if args:
                return await self._session.call_tool(cname, va, *args, **kwargs)
            return await self._session.call_tool(cname, arguments=va, **kwargs)

        return await self._gate.acall_tool(name, arguments, _exec, raise_on_block=self._rb)

    async def list_tools(self, *args: Any, **kwargs: Any) -> Any:
        res = await self._session.list_tools(*args, **kwargs)
        if not self._fl:
            return res
        raw: Any = (
            cast(Mapping[str, Any], res)["tools"]
            if isinstance(res, Mapping) and "tools" in res
            else getattr(cast(object, res), "tools", None)
        )
        if not isinstance(raw, Iterable) or isinstance(raw, (str, bytes)):
            raise TypeError("list_tools result missing iterable 'tools'")
        kept = [
            t
            for t in cast(Iterable[Any], raw)
            if isinstance(n := _item_name(t), str) and n in self._allowed
        ]
        return _copy_with(res, tools=kept)


class TiergateMcpGate:
    """Single shared in-process MCP Policy Gate engine for servers and clients.

    Trust-boundary contract: wrap_server and wrap_client_session enforce at independent trust
    boundaries (server-side for owned servers; client-side for external/remote servers). Wrapping
    both ends evaluates at both boundaries (2 on client allow, 0 server calls on client block);
    same-boundary rewrapping is idempotent (1 evaluation).
    """

    def __init__(
        self,
        policy: ToolPolicy,
        *,
        approval_handler: ApprovalHandler | None = None,
        approval_ttl_seconds: float | None = None,
        audit_sink: AuditSink | None = None,
        audit_fail_closed: bool = True,
        clock: Callable[[], float] | None = None,
        scenario_id: str = "mcp-gate",
        quarantine: QuarantinedTicket | None = None,
        max_active_sessions: int = 1_024,
        raise_on_block: bool = False,
        filter_listed_tools: bool = True,
        require_mcp_sdk: bool = False,
    ) -> None:
        self._rb = _req_bool(raise_on_block, "raise_on_block")
        self._fl = _req_bool(filter_listed_tools, "filter_listed_tools")
        self._req_sdk = _req_bool(require_mcp_sdk, "require_mcp_sdk")
        self._guard = ToolGuard(
            policy,
            approval_handler=approval_handler,
            approval_ttl_seconds=approval_ttl_seconds,
            audit_sink=audit_sink,
            audit_fail_closed=audit_fail_closed,
            clock=clock,
            scenario_id=scenario_id,
            quarantine=quarantine,
            max_active_sessions=max_active_sessions,
        )
        self._policy, self._quarantine = policy, quarantine
        self._allowed = frozenset(
            n
            for n, r in policy.rules.items()
            if r.verdict in (PolicyGateVerdict.ALLOW, PolicyGateVerdict.REQUIRE_APPROVAL)
        )
        self._bypass: ContextVar[tuple[frozenset[int], str] | None] = ContextVar(
            f"tg_mcp_{id(self)}", default=None
        )
        if self._req_sdk:
            _load_mcp_types(require=True)

    def _blocked(self, exc: ToolPolicyBlockedError) -> Any:
        d = exc.decision
        v = (True, d.tool_name, d.verdict.value, d.reason_code.value)
        v2 = (REASON_CODE_DEFAULT_DETAILS[d.reason_code], exc.readback_summary, exc.call_sha256)
        p = canonical_json_dumps(dict(zip(_B_KEYS.split(), (*v, *v2), strict=True)))
        c = _load_mcp_types(require=self._req_sdk)
        r_cls, t_cls = (c[0], c[1]) if c is not None else (McpCallToolResult, McpTextContent)
        return r_cls(content=[t_cls(type="text", text=p)], isError=True)

    def session(
        self, *, invocation_id: str | None = None, scenario_id: str | None = None
    ) -> GuardSession:
        """Return a sync/async session context manager delegating to the underlying ToolGuard."""
        return self._guard.session(invocation_id=invocation_id, scenario_id=scenario_id)

    async def acall_tool(
        self,
        tool_name: str,
        arguments: Mapping[str, object] | None,
        executor: Callable[[str, dict[str, JsonValue]], Awaitable[object] | object],
        *,
        raise_on_block: bool | None = None,
    ) -> object:
        """Evaluate Policy Gate, approval TTL, and audit before invoking executor."""
        if not callable(executor):
            raise TypeError("executor must be callable")
        sr = _req_bool(raise_on_block, "raise_on_block", self._rb)
        try:
            cname, va = await self._guard._gate_async(tool_name, arguments, nae=True)  # pyright: ignore[reportPrivateUsage]
        except ToolPolicyBlockedError as exc:
            if sr:
                raise
            return self._blocked(exc)
        res = executor(cname, va)
        return await res if inspect.isawaitable(res) else res

    def wrap_tool_handler(self, tool_name: str, handler: Callable[..., Any]) -> Callable[..., Any]:
        """Wrap a sync or async MCP tool handler with fail-closed server-side gating."""
        if not callable(handler) or inspect.isclass(handler):
            raise TypeError("handler must be a callable")
        sig = inspect.signature(handler)
        params, rn = list(sig.parameters.values()), cast(object, tool_name)
        pk = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        vp = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        pos_p = [p for p in params if p.kind in pk]
        o_req = any(
            p not in pos_p[:1] and p.kind not in vp and p.default is p.empty for p in params
        )
        p0 = pos_p[0] if (len(pos_p) == 1 and not o_req) else None
        try:
            hints = get_type_hints(inspect.unwrap(handler), include_extras=True)
        except Exception:
            hints = {}
        ann = hints.get(p0.name, p0.annotation) if p0 else inspect.Parameter.empty
        m_ann = p0 is not None and _is_map_ann(ann)
        u_any = ann in (inspect.Parameter.empty, Any) or (
            isinstance(ann, str) and ann.strip() in ("Any", "typing.Any")
        )
        rule = self._policy.rules.get(rn) if isinstance(rn, str) else None
        fi = rule.args_model.model_fields.get(p0.name) if (p0 and rule) else None
        tainted = bool(self._quarantine and self._quarantine.is_tainted)
        ok_d = True
        if not tainted and rule and rule.verdict is not PolicyGateVerdict.DENY:
            ok_d = _can_deliver(sig, set(rule.args_model.model_fields))
        n_p0 = fi is not None and _unwrap_opt(fi.annotation)[1]
        flags = (m_ann, p0 is not None and not m_ann and u_any, n_p0, ok_d)
        if _is_async(handler):

            @wraps(handler)
            async def _aw(*args: Any, **kwargs: Any) -> Any:
                um, ra, bf = _prep_call(sig, p0, flags, args, kwargs)
                try:
                    _, va = await self._guard._gate_async(tool_name, ra, bf=bf, nae=True)  # pyright: ignore[reportPrivateUsage]
                except ToolPolicyBlockedError as exc:
                    return self._blocked(exc)
                res = _invoke(um, sig, handler, va)
                return await res if inspect.isawaitable(res) else res

            return _aw

        @wraps(handler)
        def _sw(*args: Any, **kwargs: Any) -> Any:
            um, ra, bf = _prep_call(sig, p0, flags, args, kwargs)
            try:
                _, va = self._guard._gate_sync(tool_name, ra, bf=bf, nae=True)  # pyright: ignore[reportPrivateUsage]
            except ToolPolicyBlockedError as exc:
                return self._blocked(exc)
            return _invoke(um, sig, handler, va)

        return _sw

    async def _run_bypass(self, layers: frozenset[int], name: str, fn: Callable[[], Any]) -> Any:
        tok = self._bypass.set((layers, name)) if layers else None
        try:
            res = fn()
            return await res if inspect.isawaitable(res) else res
        finally:
            if tok is not None:
                self._bypass.reset(tok)

    def _wrap_lowlevel(self, server: Any, attr: str, *, layers: frozenset[int] = _EMPTY) -> Any:
        handlers = getattr(server, attr)
        if isinstance(handlers, _InterceptingHandlers) and handlers.gate_id == id(self):
            return server
        gid = id(self)

        def _wrap_entry(key: Any, entry: Any) -> Any:
            ct = (
                key in _REQ_KEYS
                if isinstance(key, str)
                else getattr(key, "__name__", None) == "CallToolRequest"
            )
            if not ct:
                return entry
            if callable(entry):
                if getattr(entry, "_tg_gid", None) == gid:
                    return entry

                @wraps(entry)
                async def _gv1(req: Any) -> Any:
                    rn, ra, ran = *_req_parts(req), False

                    async def _ex(cn: str, va: dict[str, JsonValue]) -> Any:
                        nonlocal ran
                        ran = True
                        fwd = _replace_req(req, cn, va)
                        return await self._run_bypass(layers, cn, lambda: entry(fwd))

                    out = await self.acall_tool(rn, ra, _ex, raise_on_block=False)
                    if not ran and (cur := _load_mcp_types(require=False)) is not None:
                        rc, sr = cur[2], cur[3]
                        if rc and isinstance(sr, type) and (key is rc or isinstance(req, rc)):
                            return sr(out)
                    return out

                cast(Any, _gv1)._tg_gid = gid
                return _gv1
            inner = getattr(entry, "handler", None)
            if not callable(inner) or getattr(inner, "_tg_gid", None) == gid:
                return entry

            @wraps(inner)
            async def _gv2(ctx: Any, params: Any) -> Any:
                rn, ra = (
                    cast(Any, getattr(params, "name", None)),
                    cast(Any, getattr(params, "arguments", None)),
                )

                async def _ex(cn: str, va: dict[str, JsonValue]) -> Any:
                    fwd = _copy_with(params, name=cn, arguments=va)
                    return await self._run_bypass(layers, cn, lambda: inner(ctx, fwd))

                return await self.acall_tool(rn, ra, _ex, raise_on_block=False)

            cast(Any, _gv2)._tg_gid = gid
            return _copy_with(entry, handler=_gv2)

        setattr(server, attr, _InterceptingHandlers(handlers, gid, _wrap_entry))
        return server

    def _wrap_ct(self, owner: Any, *, child: frozenset[int], clear_all: bool) -> None:
        orig, oid = owner.call_tool, id(owner)
        if getattr(orig, "_tg_gid", None) == id(self):
            return

        @wraps(orig)
        async def _gct(name: Any, arguments: Any = None, *args: Any, **kwargs: Any) -> Any:
            cur = self._bypass.get()
            if cur is not None and oid in cur[0] and cur[1] == name:
                tok = self._bypass.set(None if clear_all else (cur[0] - {oid}, cur[1]))
                try:
                    res = orig(name, arguments, *args, **kwargs)
                    return await res if inspect.isawaitable(res) else res
                finally:
                    self._bypass.reset(tok)

            async def _ex(cn: str, va: dict[str, JsonValue]) -> Any:
                return await self._run_bypass(child, cn, lambda: orig(cn, va, *args, **kwargs))

            return await self.acall_tool(name, arguments, _ex, raise_on_block=False)

        cast(Any, _gct)._tg_gid = id(self)
        owner.call_tool = _gct

    def wrap_server(self, server: Any) -> Any:
        """Wrap FastMCP, MCPServer, or low-level Server at the server trust boundary.

        Idempotent per gate and across internal high-level -> low-level dispatch; always enforces
        independently of any client-side wrapper.
        """
        inner = getattr(server, "_mcp_server", None) or getattr(server, "_lowlevel_server", None)
        ia = _handlers_attr(inner) if inner is not None else None
        tm = getattr(server, "_tool_manager", None)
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
                self._wrap_lowlevel(inner, ia, layers=srv_l)
            return server
        if (da := _handlers_attr(server)) is not None:
            return self._wrap_lowlevel(server, da)
        raise TypeError(f"Unsupported MCP server object: {type(server).__name__}")

    def wrap_client_session(
        self,
        session: Any,
        *,
        raise_on_block: bool | None = None,
        filter_listed_tools: bool | None = None,
    ) -> Any:
        """Wrap an MCP ClientSession at the client trust boundary (idempotent per gate).

        Same-gate rewrap with identical options returns the proxy; changed options rewrap the
        underlying session without nesting. Distinct gates evaluate independently.
        """
        er = _req_bool(raise_on_block, "raise_on_block", self._rb)
        ef = _req_bool(filter_listed_tools, "filter_listed_tools", self._fl)
        if isinstance(session, _GatedClientSession) and (meta := _CLIENT_META.get(session)):
            raw_sess, owner_gate, pr, pf = meta
            if owner_gate is self:
                if pr == er and pf == ef:
                    return session
                session = raw_sess
        if not (
            callable(getattr(session, "call_tool", None))
            and callable(getattr(session, "list_tools", None))
        ):
            raise TypeError(f"Unsupported MCP client session object: {type(session).__name__}")
        return _GatedClientSession(session, self, er, ef, self._allowed)
