"""Local argv-only Stdio MCP Proxy runner with dual-major mcp 1.x/2.x support (ADR-0008)."""

from __future__ import annotations

import asyncio
import importlib
import inspect
import os
import re
import signal
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from contextlib import AsyncExitStack, contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Literal, Protocol, TextIO, cast

from tiergate import __version__ as _TIERGATE_VERSION
from tiergate.adapters.mcp import TiergateMcpGate, build_mcp_elicitation_handler
from tiergate.audit import AuditEvent, AuditSink, JsonlAuditSink
from tiergate.policies import ToolPolicy

MCP_INSTALL_ERROR = (
    "MCP SDK support requires optional extra tiergate[mcp]: pip install 'tiergate[mcp]'"
)
_LIST_TOOLS_ERROR_MSG = "Upstream list_tools failed"
_SHUTDOWN_BOUND_SECONDS = 4.8
_SERVER_CANCEL_SECONDS = 0.5
_STDIN_READ_LIMIT = 4 * 1024 * 1024
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

SCRUBBED_ENV_KEYS_POSIX: tuple[str, ...] = (
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TMPDIR",
    "TERM",
)
SCRUBBED_ENV_KEYS_WINDOWS: tuple[str, ...] = (
    *SCRUBBED_ENV_KEYS_POSIX,
    "SYSTEMROOT",
    "COMSPEC",
    "PATHEXT",
    "TEMP",
    "TMP",
    "APPDATA",
    "LOCALAPPDATA",
    "HOMEDRIVE",
    "HOMEPATH",
    "USERPROFILE",
    "USERNAME",
    "SYSTEMDRIVE",
    "PROCESSOR_ARCHITECTURE",
    "PROGRAMDATA",
    "PROGRAMFILES",
    "PROGRAMFILES(X86)",
    "PROGRAMW6432",
    "WINDIR",
)


class StdioProxyConfig(Protocol):
    """Structural configuration contract accepted by run_stdio_proxy."""

    @property
    def upstream_argv(self) -> tuple[str, ...]: ...
    @property
    def audit_jsonl(self) -> str | None: ...
    @property
    def audit_fail_closed(self) -> bool: ...
    @property
    def scrub_env(self) -> bool: ...
    @property
    def env_allowlist(self) -> tuple[str, ...]: ...
    @property
    def enable_elicitation(self) -> bool: ...
    @property
    def approval_ttl_seconds(self) -> float | None: ...
    @property
    def quarantine_responses(self) -> bool: ...
    @property
    def quarantine_mode(self) -> Literal["wrap", "block"]: ...
    @property
    def max_response_chars(self) -> int: ...
    @property
    def allow_binary_responses(self) -> bool: ...
    @property
    def scenario_id(self) -> str: ...


@dataclass(frozen=True)
class _McpProxySdk:
    ClientSession: Any
    StdioServerParameters: Any
    stdio_client: Any
    Server: Any
    stdio_server: Any
    ErrorData: Any
    McpError: Any
    INTERNAL_ERROR: int
    ListToolsRequest: Any
    CallToolRequest: Any
    ServerResult: Any


def _write_err(err_stream: TextIO, msg: str) -> None:
    with suppress(OSError, ValueError):
        err_stream.write(f"{msg}\n")
        err_stream.flush()


def validate_upstream_argv(argv: Sequence[str]) -> tuple[str, ...]:
    """Validate argv-only upstream command sequence (never accepts a raw shell string)."""
    raw_argv = cast(object, argv)
    if isinstance(raw_argv, (str, bytes, bytearray)) or not isinstance(raw_argv, Sequence):
        raise ValueError("mcp-proxy requires '-- <cmd> [args...]' with a non-empty command")
    seq = cast(Sequence[object], raw_argv)
    if not seq:
        raise ValueError("mcp-proxy requires '-- <cmd> [args...]' with a non-empty command")
    out: list[str] = []
    for idx, item in enumerate(seq):
        if not isinstance(item, str):
            raise ValueError(f"Upstream argv entry {idx} must be a string")
        if "\x00" in item:
            raise ValueError("Upstream argv entries must not contain NUL bytes")
        if idx == 0 and not item.strip():
            raise ValueError("mcp-proxy requires '-- <cmd> [args...]' with a non-empty command")
        out.append(item)
    return tuple(out)


def build_child_env(
    parent_env: Mapping[str, str] | None = None,
    *,
    scrub_env: bool = False,
    env_allowlist: Sequence[str] = (),
    platform: str | None = None,
) -> dict[str, str]:
    """Build upstream child env: parent pass-through by default, or opt-in scrubbed baseline."""
    if not isinstance(cast(object, scrub_env), bool):
        raise TypeError("scrub_env must be a bool")
    allow_keys: list[str] = []
    for key in cast(Sequence[object], env_allowlist):
        if not isinstance(key, str) or not _ENV_KEY_RE.fullmatch(key):
            raise ValueError("Invalid environment variable name in env_allowlist")
        allow_keys.append(key)
    if allow_keys and not scrub_env:
        raise ValueError("--env-allowlist requires --scrub-env")

    src = os.environ if parent_env is None else parent_env
    if not scrub_env:
        return {str(k): str(v) for k, v in src.items()}

    is_win = (platform or sys.platform) == "win32"
    baseline = SCRUBBED_ENV_KEYS_WINDOWS if is_win else SCRUBBED_ENV_KEYS_POSIX
    allowed_set = (
        {k.upper() for k in (*baseline, *allow_keys)} if is_win else {*baseline, *allow_keys}
    )
    env: dict[str, str] = {}
    for k, v in src.items():
        lookup = k.upper() if is_win else k
        if lookup not in allowed_set:
            continue
        if v.startswith("()"):
            continue
        env[k] = v
    return env


def _load_mcp_proxy_sdk() -> _McpProxySdk:
    """Lazily import MCP SDK stdio primitives (function-scoped for proxy-isolation)."""
    try:
        cs_mod = importlib.import_module("mcp.client.session")
        cstdio_mod = importlib.import_module("mcp.client.stdio")
        srv_mod = importlib.import_module("mcp.server.lowlevel.server")
        sstdio_mod = importlib.import_module("mcp.server.stdio")
        exc_mod = importlib.import_module("mcp.shared.exceptions")
        types_mod = importlib.import_module("mcp.types")
    except ImportError as exc:
        raise ImportError(MCP_INSTALL_ERROR) from exc

    client_session = getattr(cs_mod, "ClientSession", None)
    stdio_params = getattr(cstdio_mod, "StdioServerParameters", None)
    stdio_client_fn = getattr(cstdio_mod, "stdio_client", None)
    server_cls = getattr(srv_mod, "Server", None)
    stdio_server_fn = getattr(sstdio_mod, "stdio_server", None)
    err_data = getattr(types_mod, "ErrorData", None)
    mcp_err = getattr(exc_mod, "MCPError", None) or getattr(exc_mod, "McpError", None)
    required_attrs = (
        client_session,
        stdio_params,
        stdio_client_fn,
        server_cls,
        stdio_server_fn,
        err_data,
        mcp_err,
    )
    if not all(required_attrs):
        raise ImportError(MCP_INSTALL_ERROR)

    raw_internal = getattr(types_mod, "INTERNAL_ERROR", -32603)
    internal_err = int(raw_internal) if isinstance(raw_internal, int) else -32603
    return _McpProxySdk(
        ClientSession=client_session,
        StdioServerParameters=stdio_params,
        stdio_client=stdio_client_fn,
        Server=server_cls,
        stdio_server=stdio_server_fn,
        ErrorData=err_data,
        McpError=mcp_err,
        INTERNAL_ERROR=internal_err,
        ListToolsRequest=getattr(types_mod, "ListToolsRequest", None),
        CallToolRequest=getattr(types_mod, "CallToolRequest", None),
        ServerResult=getattr(types_mod, "ServerResult", None),
    )


def _make_static_mcp_error(sdk: Any, message: str) -> Exception:
    code = int(getattr(sdk, "INTERNAL_ERROR", -32603))
    err_cls = sdk.McpError
    err_data = sdk.ErrorData(code=code, message=message)
    from_ed = getattr(err_cls, "from_error_data", None)
    if callable(from_ed):
        return cast(Exception, from_ed(err_data))
    try:
        return cast(Exception, err_cls(err_data))
    except TypeError:
        return cast(Exception, err_cls(code, message))


class _StderrLoggingAuditSink:
    """AuditSink wrapper routing sink failure diagnostics strictly to stderr."""

    def __init__(self, inner: JsonlAuditSink, err_stream: TextIO) -> None:
        self._inner = inner
        self._err = err_stream

    def emit(self, event: AuditEvent) -> None:
        try:
            self._inner.emit(event)
        except Exception as exc:
            _write_err(
                self._err,
                f"tiergate mcp-proxy: audit sink write failed ({type(exc).__name__})",
            )
            raise

    def close(self) -> None:
        try:
            self._inner.close()
        except Exception as exc:
            _write_err(
                self._err,
                f"tiergate mcp-proxy: audit sink close failed ({type(exc).__name__})",
            )


class _WatchingReadStream:
    """Transparent read-stream wrapper firing on_eof when the upstream child closes stdout."""

    def __init__(self, inner: Any, on_eof: Callable[[], None]) -> None:
        self._inner = inner
        self._on_eof = on_eof
        self._notified = False

    def _notify(self) -> None:
        if not self._notified:
            self._notified = True
            self._on_eof()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __aiter__(self) -> _WatchingReadStream:
        return self

    async def __anext__(self) -> Any:
        try:
            return await self._inner.__anext__()
        except StopAsyncIteration:
            self._notify()
            raise
        except Exception:
            self._notify()
            raise

    async def receive(self) -> Any:
        try:
            return await self._inner.receive()
        except Exception:
            self._notify()
            raise

    async def __aenter__(self) -> _WatchingReadStream:
        enter = getattr(self._inner, "__aenter__", None)
        if callable(enter):
            await cast(Any, enter)()
        return self

    async def __aexit__(self, *exc_info: object) -> Any:
        exit_fn = getattr(self._inner, "__aexit__", None)
        if callable(exit_fn):
            return await cast(Any, exit_fn)(*exc_info)
        return None

    async def aclose(self) -> None:
        close_fn = getattr(self._inner, "aclose", None)
        if callable(close_fn):
            await cast(Any, close_fn)()


class _AsyncTextWriter:
    """Minimal async line writer reserving the captured wire stream solely for JSON-RPC frames."""

    def __init__(self, stream: Any, *, binary: bool) -> None:
        self._stream = stream
        self._binary = binary

    async def write(self, data: str) -> None:
        if self._binary:
            self._stream.write(data.encode("utf-8"))
        else:
            self._stream.write(data)

    async def flush(self) -> None:
        self._stream.flush()


class _CancelableAsyncStdin:
    """Cancel-safe async line reader avoiding non-daemon thread hangs on SIGTERM/EOF."""

    def __init__(self, stream: TextIO) -> None:
        self._stream = stream
        self._reader: asyncio.StreamReader | None = None
        self._transport: asyncio.ReadTransport | None = None
        self._pipe_file: Any = None
        self._queue: asyncio.Queue[str | None] | None = None
        self._started = False

    async def _start(self) -> None:
        if self._started:
            return
        self._started = True
        loop = asyncio.get_running_loop()
        raw_fd: int | None = None
        buf = getattr(self._stream, "buffer", None)
        if buf is not None and callable(getattr(buf, "fileno", None)):
            with suppress(OSError, ValueError):
                fd_val = buf.fileno()
                if isinstance(fd_val, int) and not isinstance(fd_val, bool) and fd_val >= 0:
                    raw_fd = fd_val

        if raw_fd is not None and sys.platform != "win32":
            dup_fd = -1
            try:
                dup_fd = os.dup(raw_fd)
                os.set_inheritable(dup_fd, False)
                pipe_file = os.fdopen(dup_fd, "rb")
                dup_fd = -1
                reader = asyncio.StreamReader(limit=_STDIN_READ_LIMIT)
                proto = asyncio.StreamReaderProtocol(reader)
                transport, _ = await loop.connect_read_pipe(lambda: proto, pipe_file)
                self._pipe_file = pipe_file
                self._reader = reader
                self._transport = transport
                return
            except (OSError, ValueError, NotImplementedError):
                if self._pipe_file is not None:
                    with suppress(OSError):
                        self._pipe_file.close()
                    self._pipe_file = None
                elif dup_fd >= 0:
                    with suppress(OSError):
                        os.close(dup_fd)

        queue: asyncio.Queue[str | None] = asyncio.Queue()
        self._queue = queue

        def _pump() -> None:
            try:
                while True:
                    line = self._stream.readline()
                    if not line:
                        break
                    with suppress(RuntimeError):
                        loop.call_soon_threadsafe(queue.put_nowait, line)
            except (OSError, ValueError):
                pass
            finally:
                with suppress(RuntimeError):
                    loop.call_soon_threadsafe(queue.put_nowait, None)

        threading.Thread(target=_pump, name="tiergate-proxy-stdin", daemon=True).start()

    def close(self) -> None:
        if self._transport is not None:
            with suppress(OSError, RuntimeError):
                self._transport.close()
            self._transport = None
        if self._pipe_file is not None:
            with suppress(OSError):
                self._pipe_file.close()
            self._pipe_file = None

    def __aiter__(self) -> _CancelableAsyncStdin:
        return self

    async def __anext__(self) -> str:
        if not self._started:
            await self._start()
        if self._reader is not None:
            raw = await self._reader.readline()
            if not raw:
                raise StopAsyncIteration
            return raw.decode("utf-8", errors="replace")
        if self._queue is None:
            raise StopAsyncIteration
        item = await self._queue.get()
        if item is None:
            raise StopAsyncIteration
        return item


@contextmanager
def _reserve_stdout_for_wire(err_stream: TextIO) -> Any:
    """Divert process stdout to stderr so stdout carries strictly MCP JSON-RPC frames."""
    orig_stdout = sys.stdout
    buf = getattr(orig_stdout, "buffer", None)
    fd1 = -1
    if sys.platform != "win32" and buf is not None and callable(getattr(buf, "fileno", None)):
        with suppress(OSError, ValueError):
            val = buf.fileno()
            if isinstance(val, int) and not isinstance(val, bool) and val == 1:
                fd1 = val
    if fd1 == 1:
        with suppress(OSError):
            orig_stdout.flush()
        wire_fd = os.dup(1)
        os.set_inheritable(wire_fd, False)
        wire_file = os.fdopen(wire_fd, "wb", closefd=False)
        diverted = False
        try:
            os.dup2(2, 1)
            diverted = True
            yield _AsyncTextWriter(wire_file, binary=True)
        finally:
            with suppress(OSError):
                orig_stdout.flush()
            with suppress(OSError):
                wire_file.flush()
            if diverted:
                with suppress(OSError):
                    os.dup2(wire_fd, 1)
            with suppress(OSError):
                wire_file.close()
            with suppress(OSError):
                os.close(wire_fd)
    else:
        sys.stdout = err_stream
        try:
            yield _AsyncTextWriter(orig_stdout, binary=False)
        finally:
            sys.stdout = orig_stdout


def _build_downstream_server(
    sdk: Any,
    gated_upstream: Any,
    downstream_session_var: ContextVar[Any],
    err_stream: TextIO,
) -> Any:
    """Construct tools-only downstream MCP Server compatible with both mcp 1.x and 2.x."""

    async def _handle_list_tools(cursor: str | None) -> Any:
        try:
            if cursor is not None:
                return await gated_upstream.list_tools(cursor=cursor)
            return await gated_upstream.list_tools()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            _write_err(
                err_stream,
                f"tiergate mcp-proxy: upstream list_tools failed ({type(exc).__name__})",
            )
            raise _make_static_mcp_error(sdk, _LIST_TOOLS_ERROR_MSG) from None

    async def _handle_call_tool(name: Any, arguments: Any, session: Any) -> Any:
        tok = downstream_session_var.set(session)
        try:
            return await gated_upstream.call_tool(name, arguments)
        finally:
            downstream_session_var.reset(tok)

    init_params = inspect.signature(sdk.Server.__init__).parameters
    if "on_list_tools" in init_params and "on_call_tool" in init_params:

        async def _on_list_tools(_ctx: Any, params: Any) -> Any:
            cursor = getattr(params, "cursor", None) if params is not None else None
            return await _handle_list_tools(cursor)

        async def _on_call_tool(ctx: Any, params: Any) -> Any:
            name = getattr(params, "name", None)
            arguments = getattr(params, "arguments", None)
            return await _handle_call_tool(name, arguments, getattr(ctx, "session", None))

        return sdk.Server(
            "tiergate-mcp-proxy",
            version=_TIERGATE_VERSION,
            on_list_tools=_on_list_tools,
            on_call_tool=_on_call_tool,
        )

    server = sdk.Server("tiergate-mcp-proxy", version=_TIERGATE_VERSION)

    async def _req_list_tools(req: Any) -> Any:
        req_params = getattr(req, "params", None)
        cursor = getattr(req_params, "cursor", None) if req_params is not None else None
        res = await _handle_list_tools(cursor)
        return sdk.ServerResult(res) if sdk.ServerResult is not None else res

    async def _req_call_tool(req: Any) -> Any:
        req_params = getattr(req, "params", None)
        name = getattr(req_params, "name", None)
        arguments = getattr(req_params, "arguments", None)
        try:
            session = server.request_context.session
        except (AttributeError, LookupError):
            session = None
        res = await _handle_call_tool(name, arguments, session)
        return sdk.ServerResult(res) if sdk.ServerResult is not None else res

    server.request_handlers[sdk.ListToolsRequest] = _req_list_tools
    server.request_handlers[sdk.CallToolRequest] = _req_call_tool
    return server


@contextmanager
def _install_signal_handlers(loop: asyncio.AbstractEventLoop, stop_event: asyncio.Event) -> Any:
    installed_loop: list[signal.Signals] = []
    prev_handlers: dict[signal.Signals, Any] = {}
    sigs: list[signal.Signals] = [signal.SIGINT]
    if hasattr(signal, "SIGTERM"):
        sigs.append(signal.SIGTERM)

    def _sig_fallback(_signum: int, _frame: object) -> None:
        loop.call_soon_threadsafe(stop_event.set)

    for sig in sigs:
        try:
            loop.add_signal_handler(sig, stop_event.set)
            installed_loop.append(sig)
        except (NotImplementedError, RuntimeError, ValueError):
            with suppress(ValueError, OSError):
                prev_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _sig_fallback)
    try:
        yield
    finally:
        for sig in installed_loop:
            with suppress(NotImplementedError, RuntimeError, ValueError):
                loop.remove_signal_handler(sig)
        for sig, prev in prev_handlers.items():
            with suppress(ValueError, OSError):
                signal.signal(sig, prev)


async def run_stdio_proxy(
    config: StdioProxyConfig,
    policy: ToolPolicy,
    *,
    _sdk: Any | None = None,
) -> int:
    """Run the zero-code Stdio MCP Proxy and return deterministic exit code (0 or 2)."""
    argv = validate_upstream_argv(config.upstream_argv)
    child_env = build_child_env(
        scrub_env=config.scrub_env,
        env_allowlist=config.env_allowlist,
    )
    sdk = _load_mcp_proxy_sdk() if _sdk is None else _sdk
    err_stream = sys.stderr

    audit_wrapper: _StderrLoggingAuditSink | None = None
    audit_sink: AuditSink | None = None
    if config.audit_jsonl is not None:
        try:
            audit_wrapper = _StderrLoggingAuditSink(JsonlAuditSink(config.audit_jsonl), err_stream)
            audit_sink = audit_wrapper
        except Exception as exc:
            _write_err(
                err_stream,
                f"tiergate mcp-proxy: failed to open audit sink ({type(exc).__name__})",
            )
            return 2

    downstream_session_var: ContextVar[Any] = ContextVar("tg_proxy_down_session", default=None)
    approval_handler = None
    if config.enable_elicitation:
        ttl = 120.0 if config.approval_ttl_seconds is None else config.approval_ttl_seconds
        approval_handler = build_mcp_elicitation_handler(
            downstream_session_var.get,
            default_timeout_seconds=ttl,
        )

    gate = TiergateMcpGate(
        policy,
        approval_handler=approval_handler,
        approval_ttl_seconds=config.approval_ttl_seconds,
        audit_sink=audit_sink,
        audit_fail_closed=config.audit_fail_closed,
        scenario_id=config.scenario_id,
        raise_on_block=False,
        filter_listed_tools=True,
        enable_response_quarantine=config.quarantine_responses,
        quarantine_mode=config.quarantine_mode,
        max_response_chars=config.max_response_chars,
        allow_binary_responses=config.allow_binary_responses,
    )

    loop = asyncio.get_running_loop()
    stop_event = asyncio.Event()
    upstream_died = asyncio.Event()
    shutting_down = False

    def _on_upstream_eof() -> None:
        if not shutting_down:
            upstream_died.set()

    async_stdin = _CancelableAsyncStdin(sys.stdin)
    exit_code = 0
    try:
        with (
            _install_signal_handlers(loop, stop_event),
            _reserve_stdout_for_wire(err_stream) as wire_stdout,
            gate.session(scenario_id=config.scenario_id),
        ):
            upstream_stack = AsyncExitStack()
            shutdown_deadline = loop.time() + _SHUTDOWN_BOUND_SECONDS
            try:
                params = sdk.StdioServerParameters(
                    command=argv[0],
                    args=list(argv[1:]),
                    env=child_env,
                )
                up_read, up_write = await upstream_stack.enter_async_context(
                    sdk.stdio_client(params, errlog=err_stream)
                )
                watched_read = _WatchingReadStream(up_read, _on_upstream_eof)
                upstream_session = await upstream_stack.enter_async_context(
                    sdk.ClientSession(watched_read, up_write)
                )
                await upstream_session.initialize()
                gated_upstream = gate.wrap_client_session(
                    upstream_session,
                    raise_on_block=False,
                    filter_listed_tools=True,
                )
                server = _build_downstream_server(
                    sdk, gated_upstream, downstream_session_var, err_stream
                )
                init_options = server.create_initialization_options()

                async def _serve_downstream() -> None:
                    async with sdk.stdio_server(stdin=async_stdin, stdout=wire_stdout) as (
                        down_read,
                        down_write,
                    ):
                        await server.run(down_read, down_write, init_options)

                server_task = asyncio.create_task(_serve_downstream())
                stop_task = asyncio.create_task(stop_event.wait())
                crash_task = asyncio.create_task(upstream_died.wait())
                done, pending = await asyncio.wait(
                    {server_task, stop_task, crash_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                shutting_down = True
                shutdown_deadline = loop.time() + _SHUTDOWN_BOUND_SECONDS
                for waiter in (stop_task, crash_task):
                    if waiter in pending:
                        waiter.cancel()
                        with suppress(asyncio.CancelledError):
                            await waiter

                if stop_task in done:
                    exit_code = 0
                elif crash_task in done:
                    _write_err(
                        err_stream,
                        "tiergate mcp-proxy: upstream MCP server exited unexpectedly",
                    )
                    exit_code = 2
                else:
                    exc = server_task.exception()
                    if exc is not None:
                        _write_err(
                            err_stream,
                            f"tiergate mcp-proxy: downstream server error ({type(exc).__name__})",
                        )
                        exit_code = 2
                    else:
                        exit_code = 0

                if server_task in pending:
                    server_task.cancel()
                    with suppress(asyncio.CancelledError, TimeoutError):
                        async with asyncio.timeout(_SERVER_CANCEL_SECONDS):
                            await server_task
            except Exception as exc:
                shutting_down = True
                shutdown_deadline = loop.time() + _SHUTDOWN_BOUND_SECONDS
                _write_err(
                    err_stream,
                    f"tiergate mcp-proxy: upstream startup or runtime error ({type(exc).__name__})",
                )
                exit_code = 2
            finally:
                shutting_down = True
                async_stdin.close()
                remaining = max(0.2, shutdown_deadline - loop.time())
                with suppress(TimeoutError, Exception):
                    async with asyncio.timeout(remaining):
                        await upstream_stack.aclose()
    finally:
        async_stdin.close()
        if audit_wrapper is not None:
            audit_wrapper.close()
    return exit_code


def run_stdio_proxy_sync(config: StdioProxyConfig, policy: ToolPolicy) -> int:
    """Synchronous entrypoint invoked by tiergate.cli._dispatch_mcp_proxy."""
    try:
        return asyncio.run(run_stdio_proxy(config, policy))
    except KeyboardInterrupt:
        return 0
