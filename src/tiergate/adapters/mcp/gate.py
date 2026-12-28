"""Single shared in-process TiergateMcpGate engine for MCP servers and clients (ADR-0007)."""

from __future__ import annotations

import copy
import dataclasses
import importlib
import inspect
from collections.abc import Awaitable, Callable, Iterable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial, wraps
from typing import Any, Literal, cast

from tiergate.audit import REASON_CODE_DEFAULT_DETAILS, AuditSink
from tiergate.guard import ApprovalHandler, GuardSession, ToolGuard, ToolPolicyBlockedError
from tiergate.models import JsonValue, PolicyGateVerdict, QuarantinedTicket, canonical_json_dumps
from tiergate.policies import ToolPolicy

_MCP_ERR = "MCP SDK support requires optional extra tiergate[mcp]: pip install 'tiergate[mcp]'"
_EMPTY: frozenset[int] = frozenset()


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


def _req_bool(val: object, name: str) -> bool:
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
    ctr, tc = getattr(mt, "CallToolResult", None), getattr(mt, "TextContent", None)
    if ctr is None or tc is None:
        if require:
            raise ImportError(_MCP_ERR)
        return None
    return ctr, tc, getattr(mt, "CallToolRequest", None), getattr(mt, "ServerResult", None)


def _is_async(obj: object) -> bool:
    while isinstance(obj, partial):
        obj = obj.func
    is_obj = callable(obj) and not inspect.isclass(obj) and not inspect.isroutine(obj)
    target: object = type(obj).__call__ if is_obj else obj
    return inspect.iscoroutinefunction(target) or inspect.isasyncgenfunction(target)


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


def _is_call_tool_key(key: object) -> bool:
    if isinstance(key, str):
        return key in ("tools/call", "CallToolRequest")
    return isinstance(key, type) and key.__name__ == "CallToolRequest"


def _handlers_attr(server: Any) -> str | None:
    for attr in ("request_handlers", "_request_handlers"):
        if isinstance(getattr(server, attr, None), dict):
            return attr
    return None


def _extract_req_call(req: Any) -> tuple[Any, Any]:
    if hasattr(req, "params"):
        return getattr(req.params, "name", None), getattr(req.params, "arguments", None)
    if isinstance(req, Mapping):
        rm = cast(Mapping[str, Any], req)
        inner = rm.get("params", rm)
        if isinstance(inner, Mapping):
            im = cast(Mapping[str, Any], inner)
            return im.get("name"), im.get("arguments")
    return None, None


def _replace_req_call(req: Any, name: str, args: dict[str, JsonValue]) -> Any:
    if hasattr(req, "params"):
        return _copy_with(req, params=_copy_with(req.params, name=name, arguments=args))
    if isinstance(req, Mapping):
        rm = cast(Mapping[str, Any], req)
        if isinstance(rm.get("params"), Mapping):
            return {**rm, "params": _copy_with(rm["params"], name=name, arguments=args)}
        return {**rm, "name": name, "arguments": args}
    return req


def _extract_handler_args(
    mode: str,
    sig: inspect.Signature,
    pname: str | None,
    has_def: bool,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[Any, bool]:
    if mode == "map":
        if len(args) == 1 and not kwargs:
            return args[0], False
        if not args and pname and set(kwargs) == {pname}:
            return kwargs[pname], False
        return ({}, False) if (not args and not kwargs and has_def) else (None, True)
    if mode in ("kwargs", "zero"):
        if mode == "zero" and not args and not kwargs:
            return {}, False
        if len(args) == 1 and not kwargs:
            return args[0], False
        return (dict(kwargs), False) if not args else (None, True)
    try:
        (bound := sig.bind(*args, **kwargs)).apply_defaults()
        return dict(bound.arguments), False
    except TypeError:
        return None, True


def _invoke_handler(
    mode: str, sig: inspect.Signature, fn: Callable[..., Any], va: dict[str, JsonValue]
) -> Any:
    if mode == "map":
        return fn(va)
    if mode == "kwargs":
        return fn(**va)
    if mode == "zero":
        return fn()
    ps = [p for p in sig.parameters.values() if p.name in va]
    pos = [va[p.name] for p in ps if p.kind is p.POSITIONAL_ONLY]
    return fn(*pos, **{p.name: va[p.name] for p in ps if p.kind is not p.POSITIONAL_ONLY})


class _InterceptingHandlers(dict[Any, Any]):
    """Dict subclass wrapping CallToolRequest handlers registered before or after wrap_server."""

    def __init__(
        self, existing: Mapping[Any, Any], gate_id: int, wrap_entry: Callable[[Any, Any], Any]
    ) -> None:
        super().__init__()
        self.gate_id, self._wrap_entry = gate_id, wrap_entry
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
        if args:
            other: Any = args[0]
            pairs: Iterable[tuple[Any, Any]] = (
                cast(Mapping[Any, Any], other).items() if isinstance(other, Mapping) else other
            )
            for k, v in pairs:
                self[k] = v
        for k, v in kwargs.items():
            self[k] = v


class _GatedClientSession:
    """Lightweight client proxy gating call_tool and filtering list_tools."""

    def __init__(
        self,
        session: Any,
        gate: TiergateMcpGate,
        raise_on_block: bool,
        filter_listed: bool,
        allowed: frozenset[str],
    ) -> None:
        self._session, self._gate = session, gate
        self._raise_on_block, self._filter_listed, self._allowed = (
            raise_on_block,
            filter_listed,
            allowed,
        )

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

        return await self._gate.acall_tool(
            name, arguments, _exec, raise_on_block=self._raise_on_block
        )

    async def list_tools(self, *args: Any, **kwargs: Any) -> Any:
        result = await self._session.list_tools(*args, **kwargs)
        if not self._filter_listed:
            return result
        raw_tools: Any = (
            cast(Mapping[str, Any], result).get("tools")
            if isinstance(result, Mapping) and "tools" in result
            else getattr(cast(object, result), "tools", None)
        )
        if not isinstance(raw_tools, Iterable) or isinstance(raw_tools, (str, bytes)):
            raise TypeError("list_tools result missing iterable 'tools'")
        filtered: list[Any] = []
        for t in cast(Iterable[Any], raw_tools):
            tn: Any = (
                cast(Mapping[str, Any], t).get("name")
                if isinstance(t, Mapping)
                else getattr(t, "name", None)
            )
            if isinstance(tn, str) and tn in self._allowed:
                filtered.append(t)
        return _copy_with(result, tools=filtered)


class TiergateMcpGate:
    """Single shared in-process MCP Policy Gate engine for servers and clients."""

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
        self._raise_on_block = _req_bool(raise_on_block, "raise_on_block")
        self._filter_listed = _req_bool(filter_listed_tools, "filter_listed_tools")
        self._require_sdk = _req_bool(require_mcp_sdk, "require_mcp_sdk")
        guard_kw = {
            k: v
            for k, v in locals().items()
            if k
            not in {"self", "policy", "raise_on_block", "filter_listed_tools", "require_mcp_sdk"}
        }
        self._guard, self._policy = ToolGuard(policy, **guard_kw), policy
        self._bypass: ContextVar[tuple[frozenset[int], str] | None] = ContextVar(
            f"tg_mcp_bypass_{id(self)}", default=None
        )
        if self._require_sdk:
            _load_mcp_types(require=True)

    def _blocked_result(self, exc: ToolPolicyBlockedError) -> Any:
        d = exc.decision
        payload = canonical_json_dumps(
            {
                "tiergate_blocked": True,
                "tool_name": d.tool_name,
                "verdict": d.verdict.value,
                "reason_code": d.reason_code.value,
                "detail": REASON_CODE_DEFAULT_DETAILS[d.reason_code],
                "readback_summary": exc.readback_summary,
                "call_sha256": exc.call_sha256,
            }
        )
        if (loaded := _load_mcp_types(require=self._require_sdk)) is not None:
            return loaded[0](content=[loaded[1](type="text", text=payload)], isError=True)
        return McpCallToolResult(content=[McpTextContent(type="text", text=payload)], isError=True)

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
        should_raise = (
            self._raise_on_block
            if raise_on_block is None
            else _req_bool(raise_on_block, "raise_on_block")
        )
        try:
            cname, va = await self._guard._gate_async(tool_name, arguments, nae=True)  # pyright: ignore[reportPrivateUsage]
        except ToolPolicyBlockedError as exc:
            if should_raise:
                raise
            return self._blocked_result(exc)
        res = executor(cname, va)
        return await res if inspect.isawaitable(res) else res

    def wrap_tool_handler(self, tool_name: str, handler: Callable[..., Any]) -> Callable[..., Any]:
        """Wrap a sync or async MCP tool handler with fail-closed server-side gating."""
        if not callable(handler) or inspect.isclass(handler):
            raise TypeError("handler must be a callable")
        sig = inspect.signature(handler)
        params, raw_name = list(sig.parameters.values()), cast(object, tool_name)
        rule = self._policy.rules.get(raw_name) if isinstance(raw_name, str) else None
        rfields: set[str] = set(rule.args_model.model_fields) if rule is not None else set()
        pk = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        if (
            len(params) == 1
            and params[0].kind in pk
            and params[0].name in ("arguments", "args")
            and params[0].name not in rfields
        ):
            mode, pname = "map", params[0].name
            has_def = params[0].default is not inspect.Parameter.empty
        elif any(p.kind is p.VAR_KEYWORD for p in params) and not any(
            p.kind in pk and p.default is inspect.Parameter.empty for p in params
        ):
            mode, pname, has_def = "kwargs", None, False
        else:
            mode, pname, has_def = ("zero" if not params else "sig"), None, False

        if _is_async(handler):

            @wraps(handler)
            async def _aw(*args: Any, **kwargs: Any) -> Any:
                raw_args, bf = _extract_handler_args(mode, sig, pname, has_def, args, kwargs)
                try:
                    _, va = await self._guard._gate_async(tool_name, raw_args, bf=bf, nae=True)  # pyright: ignore[reportPrivateUsage]
                except ToolPolicyBlockedError as exc:
                    return self._blocked_result(exc)
                res = _invoke_handler(mode, sig, handler, va)
                return await res if inspect.isawaitable(res) else res

            return _aw

        @wraps(handler)
        def _sw(*args: Any, **kwargs: Any) -> Any:
            raw_args, bf = _extract_handler_args(mode, sig, pname, has_def, args, kwargs)
            try:
                _, va = self._guard._gate_sync(tool_name, raw_args, bf=bf, nae=True)  # pyright: ignore[reportPrivateUsage]
            except ToolPolicyBlockedError as exc:
                return self._blocked_result(exc)
            return _invoke_handler(mode, sig, handler, va)

        return _sw

    async def _run_with_bypass(
        self, layers: frozenset[int], name: str, fn: Callable[[], Any]
    ) -> Any:
        tok = self._bypass.set((layers, name)) if layers else None
        try:
            res = fn()
            return await res if inspect.isawaitable(res) else res
        finally:
            if tok is not None:
                self._bypass.reset(tok)

    def _wrap_lowlevel_server(
        self, server: Any, attr: str, *, bypass_layers: frozenset[int] = _EMPTY
    ) -> Any:
        handlers = getattr(server, attr)
        if isinstance(handlers, _InterceptingHandlers) and handlers.gate_id == id(self):
            return server

        def _wrap_entry(key: Any, entry: Any) -> Any:
            if not _is_call_tool_key(key):
                return entry
            if callable(entry):
                if getattr(entry, "_tg_gid", None) == id(self):
                    return entry

                @wraps(entry)
                async def _gated_v1(req: Any) -> Any:
                    raw_name, raw_args = _extract_req_call(req)
                    ran = False

                    async def _exec(cname: str, va: dict[str, JsonValue]) -> Any:
                        nonlocal ran
                        ran = True
                        fwd = _replace_req_call(req, cname, va)
                        return await self._run_with_bypass(bypass_layers, cname, lambda: entry(fwd))

                    out = await self.acall_tool(raw_name, raw_args, _exec, raise_on_block=False)
                    if not ran and (cur := _load_mcp_types(require=False)) is not None:
                        rc, sr = cur[2], cur[3]
                        if rc and isinstance(sr, type) and (key is rc or isinstance(req, rc)):
                            return sr(out)
                    return out

                cast(Any, _gated_v1)._tg_gid = id(self)
                return _gated_v1
            inner = getattr(entry, "handler", None)
            if not callable(inner) or getattr(inner, "_tg_gid", None) == id(self):
                return entry

            @wraps(inner)
            async def _gated_v2(ctx: Any, params: Any) -> Any:
                raw_name: Any = getattr(params, "name", None)
                raw_args: Any = getattr(params, "arguments", None)

                async def _exec(cname: str, va: dict[str, JsonValue]) -> Any:
                    fwd = _copy_with(params, name=cname, arguments=va)
                    return await self._run_with_bypass(
                        bypass_layers, cname, lambda: inner(ctx, fwd)
                    )

                return await self.acall_tool(raw_name, raw_args, _exec, raise_on_block=False)

            cast(Any, _gated_v2)._tg_gid = id(self)
            return _copy_with(entry, handler=_gated_v2)

        setattr(server, attr, _InterceptingHandlers(handlers, id(self), _wrap_entry))
        return server

    def _wrap_call_tool_attr(
        self, owner: Any, *, child_layers: frozenset[int], clear_all: bool
    ) -> None:
        orig, owner_id = owner.call_tool, id(owner)
        if getattr(orig, "_tg_gid", None) == id(self):
            return

        @wraps(orig)
        async def _gated_ct(name: Any, arguments: Any = None, *args: Any, **kwargs: Any) -> Any:
            cur = self._bypass.get()
            if cur is not None and owner_id in cur[0] and cur[1] == name:
                tok = self._bypass.set(None if clear_all else (cur[0] - {owner_id}, cur[1]))
                try:
                    res = orig(name, arguments, *args, **kwargs)
                    return await res if inspect.isawaitable(res) else res
                finally:
                    self._bypass.reset(tok)

            async def _exec(cname: str, va: dict[str, JsonValue]) -> Any:
                return await self._run_with_bypass(
                    child_layers, cname, lambda: orig(cname, va, *args, **kwargs)
                )

            return await self.acall_tool(name, arguments, _exec, raise_on_block=False)

        cast(Any, _gated_ct)._tg_gid = id(self)
        owner.call_tool = _gated_ct

    def wrap_server(self, server: Any) -> Any:
        """Wrap FastMCP, MCPServer, or low-level Server for before/after handlers."""
        inner = getattr(server, "_mcp_server", None) or getattr(server, "_lowlevel_server", None)
        inner_attr = _handlers_attr(inner) if inner is not None else None
        tm = getattr(server, "_tool_manager", None)
        has_tm = tm is not None and callable(getattr(tm, "call_tool", None))
        has_ct = callable(getattr(server, "call_tool", None)) and _is_async(server.call_tool)
        if inner_attr is not None or has_tm or has_ct:
            tm_l: frozenset[int] = frozenset({id(tm)}) if has_tm else _EMPTY
            srv_l: frozenset[int] = (frozenset({id(server)}) if has_ct else _EMPTY) | tm_l
            if has_tm:
                self._wrap_call_tool_attr(tm, child_layers=_EMPTY, clear_all=True)
            if has_ct:
                self._wrap_call_tool_attr(server, child_layers=tm_l, clear_all=not has_tm)
            if inner_attr is not None:
                self._wrap_lowlevel_server(inner, inner_attr, bypass_layers=srv_l)
            return server
        if (direct_attr := _handlers_attr(server)) is not None:
            return self._wrap_lowlevel_server(server, direct_attr)
        raise TypeError(f"Unsupported MCP server object: {type(server).__name__}")

    def wrap_client_session(self, session: Any) -> Any:
        """Wrap an MCP ClientSession to gate call_tool and filter list_tools."""
        if not callable(getattr(session, "call_tool", None)) or not callable(
            getattr(session, "list_tools", None)
        ):
            raise TypeError(f"Unsupported MCP client session object: {type(session).__name__}")
        allowed = frozenset(
            n
            for n, r in self._policy.rules.items()
            if r.verdict in (PolicyGateVerdict.ALLOW, PolicyGateVerdict.REQUIRE_APPROVAL)
        )
        return _GatedClientSession(
            session, self, self._raise_on_block, self._filter_listed, allowed
        )
