"""Local argv-only Stdio MCP Proxy runner with dual-major mcp 1.x/2.x support (ADR-0008)."""

from __future__ import annotations

import asyncio
import importlib
import inspect
import os
import queue
import re
import select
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
from tiergate.guard import PolicyBundle
from tiergate.mcp_ext import ContinuationElicitationHandler, SchemaPinGuard, SurfaceProxyAdapter
from tiergate.policies import ToolPolicy

MCP_INSTALL_ERROR = (
    "MCP SDK support requires optional extra tiergate[mcp]: pip install 'tiergate[mcp]'"
)
_LIST_TOOLS_ERROR_MSG = "Upstream list_tools failed"
_SHUTDOWN_BOUND_SECONDS = 4.8
_SERVER_CANCEL_SECONDS = 0.5
_STDIN_READ_LIMIT = 4 * 1024 * 1024
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

_POSIX_ENV = "PATH HOME USER LOGNAME SHELL LANG LC_ALL LC_CTYPE TMPDIR TERM"
_WIN_EXTRA_ENV = (
    "SYSTEMROOT COMSPEC PATHEXT TEMP TMP APPDATA LOCALAPPDATA HOMEDRIVE HOMEPATH "
    "USERPROFILE USERNAME SYSTEMDRIVE PROCESSOR_ARCHITECTURE PROGRAMDATA "
    "PROGRAMFILES PROGRAMFILES(X86) PROGRAMW6432 WINDIR"
)
SCRUBBED_ENV_KEYS_POSIX: tuple[str, ...] = tuple(_POSIX_ENV.split())
SCRUBBED_ENV_KEYS_WINDOWS: tuple[str, ...] = (*SCRUBBED_ENV_KEYS_POSIX, *_WIN_EXTRA_ENV.split())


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


def _write_err(err_stream: TextIO | None, msg: str) -> None:
    if err_stream is not None:
        with suppress(OSError, ValueError, AttributeError):
            err_stream.write(f"tiergate mcp-proxy: {msg}\n")
            err_stream.flush()


def _abort_oversized(wire_stdout: _AsyncTextWriter, err_stream: TextIO | None) -> int:
    wire_stdout.abort()
    _write_err(err_stream, "Client frame exceeded 4 MiB limit")
    return 2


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
        cs_m = importlib.import_module("mcp.client.session")
        cp_m = importlib.import_module("mcp.client.stdio")
        sv_m = importlib.import_module("mcp.server.lowlevel.server")
        ss_m = importlib.import_module("mcp.server.stdio")
        ex_m = importlib.import_module("mcp.shared.exceptions")
        ty_m = importlib.import_module("mcp.types")
    except ImportError as exc:
        raise ImportError(MCP_INSTALL_ERROR) from exc

    vals = (
        getattr(cs_m, "ClientSession", None),
        getattr(cp_m, "StdioServerParameters", None),
        getattr(cp_m, "stdio_client", None),
        getattr(sv_m, "Server", None),
        getattr(ss_m, "stdio_server", None),
        getattr(ty_m, "ErrorData", None),
        getattr(ex_m, "MCPError", None) or getattr(ex_m, "McpError", None),
    )
    if not all(vals):
        raise ImportError(MCP_INSTALL_ERROR)
    raw_int = getattr(ty_m, "INTERNAL_ERROR", -32603)
    return _McpProxySdk(
        *vals,
        int(raw_int) if isinstance(raw_int, int) else -32603,
        getattr(ty_m, "ListToolsRequest", None),
        getattr(ty_m, "CallToolRequest", None),
        getattr(ty_m, "ServerResult", None),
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
        self._inner, self._err = inner, err_stream

    def emit(self, event: AuditEvent) -> None:
        try:
            self._inner.emit(event)
        except Exception as exc:
            _write_err(self._err, f"audit sink write failed ({type(exc).__name__})")
            raise

    def close(self) -> None:
        try:
            self._inner.close()
        except Exception as exc:
            _write_err(self._err, f"audit sink close failed ({type(exc).__name__})")


class _WatchingReadStream:
    """Transparent read-stream wrapper firing on_eof when the upstream child closes stdout."""

    def __init__(self, inner: Any, on_eof: Callable[[], None]) -> None:
        self._inner, self._on_eof, self._notified = inner, on_eof, False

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
        except (StopAsyncIteration, Exception):
            self._notify()
            raise

    async def receive(self) -> Any:
        try:
            return await self._inner.receive()
        except Exception:
            self._notify()
            raise

    async def __aenter__(self) -> _WatchingReadStream:
        if callable(fn := getattr(self._inner, "__aenter__", None)):
            await cast(Any, fn)()
        return self

    async def __aexit__(self, *exc_info: object) -> Any:
        fn = getattr(self._inner, "__aexit__", None)
        return await cast(Any, fn)(*exc_info) if callable(fn) else None

    async def aclose(self) -> None:
        if callable(fn := getattr(self._inner, "aclose", None)):
            await cast(Any, fn)()


class _AsyncTextWriter:
    """Daemon-threaded wire writer preventing full stdout pipes from stalling the event loop."""

    def __init__(
        self, loop: asyncio.AbstractEventLoop, stream: Any = None, *, wire_fd: int | None = None
    ) -> None:
        self._loop, self._stream, self._wire_fd = loop, stream, wire_fd
        self._q: queue.Queue[tuple[str, asyncio.Future[None]] | None] = queue.Queue()
        self._aborted, self._cur_lock = threading.Event(), threading.Lock()
        self._cur_fut: asyncio.Future[None] | None = None
        self._thread = threading.Thread(target=self._run, name="tiergate-proxy-stdout", daemon=True)
        self._thread.start()

    @staticmethod
    def _finish_fut(fut: asyncio.Future[None], exc: BaseException | None) -> None:
        if not fut.done():
            fut.set_result(None) if exc is None else fut.set_exception(exc)

    def _fail_fut(self, fut: asyncio.Future[None], exc: BaseException) -> None:
        with suppress(RuntimeError):
            self._loop.call_soon_threadsafe(self._finish_fut, fut, exc)

    def _write_fd_all(self, fd: int, data: str) -> None:
        mv, sent = memoryview(data.encode("utf-8")), 0
        while sent < len(mv) and not self._aborted.is_set():
            try:
                if (n := os.write(fd, mv[sent:])) <= 0:
                    raise BrokenPipeError("stdout wire closed")
                sent += n
            except BlockingIOError:
                select.select([], [fd], [], 0.05)

    def _run(self) -> None:
        while not self._aborted.is_set():
            if (item := self._q.get()) is None:
                break
            data, fut = item
            with self._cur_lock:
                self._cur_fut = fut
            exc: BaseException | None = None
            try:
                if self._wire_fd is not None:
                    self._write_fd_all(self._wire_fd, data)
                else:
                    self._stream.write(data)
                    self._stream.flush()
            except BaseException as err:
                exc = err
            finally:
                with self._cur_lock:
                    self._cur_fut = None
            if exc is not None or not self._aborted.is_set():
                with suppress(RuntimeError):
                    self._loop.call_soon_threadsafe(self._finish_fut, fut, exc)
            if exc is not None:
                self._aborted.set()
                break

    async def write(self, data: str) -> None:
        if self._aborted.is_set():
            raise BrokenPipeError("stdout wire closed")
        fut: asyncio.Future[None] = self._loop.create_future()
        self._q.put((data, fut))
        await fut

    async def flush(self) -> None:
        return None

    def abort(self) -> None:
        self._aborted.set()
        self._q.put(None)
        err = BrokenPipeError("stdout wire aborted")
        with self._cur_lock:
            if self._cur_fut is not None:
                self._fail_fut(self._cur_fut, err)
        while True:
            try:
                item = self._q.get_nowait()
            except queue.Empty:
                break
            if item is not None:
                self._fail_fut(item[1], err)

    def close(self, *, join_timeout: float = 0.2) -> bool:
        self._q.put(None)
        self._thread.join(timeout=join_timeout)
        return not self._thread.is_alive()


class _CancelableAsyncStdin:
    """Daemon-threaded stdin reader with eager EOF detection and zero O_NONBLOCK side effects."""

    def __init__(
        self, stream: TextIO | None, loop: asyncio.AbstractEventLoop, eof_event: asyncio.Event
    ) -> None:
        self._stream, self._loop, self._eof = stream, loop, eof_event
        self._queue: asyncio.Queue[str | None] = asyncio.Queue()
        self._stop, self._started, self.oversized = threading.Event(), False, False

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        dup_fd = -1
        buf = getattr(self._stream, "buffer", None)
        if sys.platform != "win32" and buf is not None and callable(getattr(buf, "fileno", None)):
            with suppress(OSError, ValueError):
                fd_val = buf.fileno()
                if isinstance(fd_val, int) and not isinstance(fd_val, bool) and fd_val >= 0:
                    dup_fd = os.dup(fd_val)
                    os.set_inheritable(dup_fd, False)

        def _emit(item: str | None) -> None:
            with suppress(RuntimeError):
                self._loop.call_soon_threadsafe(self._queue.put_nowait, item)

        def _pump() -> None:
            try:
                if dup_fd >= 0:
                    pending = bytearray()
                    while not self._stop.is_set():
                        try:
                            chunk = os.read(dup_fd, 65536)
                        except BlockingIOError:
                            select.select([dup_fd], [], [], 0.05)
                            continue
                        if not chunk:
                            if pending:
                                _emit(pending.decode("utf-8", errors="replace"))
                            break
                        pending.extend(chunk)
                        while (nl := pending.find(b"\n")) != -1:
                            line_bytes = bytes(pending[: nl + 1])
                            del pending[: nl + 1]
                            if len(line_bytes) > _STDIN_READ_LIMIT:
                                self.oversized = True
                                return
                            _emit(line_bytes.decode("utf-8", errors="replace"))
                        if len(pending) > _STDIN_READ_LIMIT:
                            self.oversized = True
                            return
                elif self._stream is not None and callable(getattr(self._stream, "readline", None)):
                    while not self._stop.is_set():
                        line = self._stream.readline()
                        if not line or len(line.encode("utf-8", "replace")) > _STDIN_READ_LIMIT:
                            self.oversized = bool(line)
                            break
                        _emit(line)
            except (OSError, ValueError):
                pass
            finally:
                if dup_fd >= 0:
                    with suppress(OSError):
                        os.close(dup_fd)
                _emit(None)
                with suppress(RuntimeError):
                    self._loop.call_soon_threadsafe(self._eof.set)

        threading.Thread(target=_pump, name="tiergate-proxy-stdin", daemon=True).start()

    def close(self) -> None:
        self._stop.set()

    def __aiter__(self) -> _CancelableAsyncStdin:
        return self

    async def __anext__(self) -> str:
        if not self._started:
            self.start()
        item = await self._queue.get()
        if item is None:
            raise StopAsyncIteration
        return item


@contextmanager
def _reserve_stdout_for_wire(loop: asyncio.AbstractEventLoop, err_stream: TextIO) -> Any:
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
        writer = _AsyncTextWriter(loop, wire_fd=wire_fd)
        diverted = False
        try:
            os.dup2(2, 1)
            diverted = True
            yield writer
        finally:
            with suppress(OSError):
                orig_stdout.flush()
            joined = writer.close(join_timeout=0.15)
            if diverted:
                with suppress(OSError):
                    os.dup2(wire_fd, 1)
            if joined:
                with suppress(OSError):
                    os.close(wire_fd)
    else:
        writer = _AsyncTextWriter(loop, stream=orig_stdout)
        sys.stdout = err_stream
        try:
            yield writer
        finally:
            writer.close(join_timeout=0.15)
            sys.stdout = orig_stdout


def _build_downstream_server(
    sdk: Any,
    gated_upstream: Any,
    downstream_session_var: ContextVar[Any],
    err_stream: TextIO,
    surface_adapter: SurfaceProxyAdapter | None = None,
    continuation: ContinuationElicitationHandler | None = None,
    pin_guard: SchemaPinGuard | None = None,
) -> Any:
    """Construct downstream MCP Server compatible with both mcp 1.x and 2.x."""

    async def _handle_list_tools(cursor: str | None) -> Any:
        try:
            res = await (
                gated_upstream.list_tools(cursor=cursor)
                if cursor is not None
                else gated_upstream.list_tools()
            )
            return pin_guard.filter_list_result(res) if pin_guard is not None else res
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            _write_err(err_stream, f"upstream list_tools failed ({type(exc).__name__})")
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
            return await _handle_list_tools(getattr(params, "cursor", None))

        async def _on_call_tool(ctx: Any, params: Any) -> Any:
            name, sess = getattr(params, "name", None), getattr(ctx, "session", None)
            if pin_guard and (blk := await pin_guard.verify_before_call(name)) is not None:
                return blk
            if continuation is not None and continuation.is_modern_session(sess):
                return await continuation.handle_call_tool(sess, params, gated_upstream)
            return await _handle_call_tool(name, getattr(params, "arguments", None), sess)

        extra = surface_adapter.build_v2_handlers() if surface_adapter is not None else {}
        return sdk.Server(
            "tiergate-mcp-proxy",
            version=_TIERGATE_VERSION,
            on_list_tools=_on_list_tools,
            on_call_tool=_on_call_tool,
            **extra,
        )

    server = sdk.Server("tiergate-mcp-proxy", version=_TIERGATE_VERSION)

    async def _req_list_tools(req: Any) -> Any:
        res = await _handle_list_tools(getattr(getattr(req, "params", None), "cursor", None))
        return sdk.ServerResult(res) if sdk.ServerResult is not None else res

    async def _req_call_tool(req: Any) -> Any:
        p = getattr(req, "params", None)
        name = getattr(p, "name", None)
        if pin_guard and (blk := await pin_guard.verify_before_call(name)) is not None:
            return sdk.ServerResult(blk) if sdk.ServerResult is not None else blk
        try:
            session = server.request_context.session
        except (AttributeError, LookupError):
            session = None
        res = await _handle_call_tool(name, getattr(p, "arguments", None), session)
        return sdk.ServerResult(res) if sdk.ServerResult is not None else res

    server.request_handlers[sdk.ListToolsRequest] = _req_list_tools
    server.request_handlers[sdk.CallToolRequest] = _req_call_tool
    if surface_adapter is not None:
        surface_adapter.register_v1_handlers(server, sdk)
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


async def _cancel_all(tasks: Sequence[asyncio.Task[Any]]) -> None:
    for task in tasks:
        if not task.done():
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task


async def _run_downstream(
    sdk: Any,
    server: Any,
    async_stdin: _CancelableAsyncStdin,
    wire_stdout: _AsyncTextWriter,
    events: tuple[asyncio.Event, asyncio.Event, asyncio.Event],
    err_stream: TextIO,
) -> int:
    stop_event, upstream_died, eof_event = events
    init_options = server.create_initialization_options()

    async def _serve() -> None:
        async with sdk.stdio_server(stdin=async_stdin, stdout=wire_stdout) as (down_r, down_w):
            await server.run(down_r, down_w, init_options)

    server_task = asyncio.create_task(_serve())
    stop_t = asyncio.create_task(stop_event.wait())
    crash_t = asyncio.create_task(upstream_died.wait())
    eof_t = asyncio.create_task(eof_event.wait())
    done, pending = await asyncio.wait(
        {server_task, stop_t, crash_t, eof_t}, return_when=asyncio.FIRST_COMPLETED
    )
    await _cancel_all([t for t in (stop_t, crash_t, eof_t) if t in pending])
    if stop_t in done:
        wire_stdout.abort()
        rc = 0
    elif crash_t in done:
        wire_stdout.abort()
        _write_err(err_stream, "upstream MCP server exited unexpectedly")
        rc = 2
    elif async_stdin.oversized:
        rc = _abort_oversized(wire_stdout, err_stream)
    elif eof_t in done and server_task in pending:
        with suppress(TimeoutError, Exception):
            async with asyncio.timeout(_SERVER_CANCEL_SECONDS):
                await asyncio.shield(server_task)
        if not server_task.done():
            wire_stdout.abort()
        rc = 0
    elif (exc := server_task.exception()) is not None:
        _write_err(err_stream, f"downstream server error ({type(exc).__name__})")
        rc = 2
    else:
        rc = 0
    if not server_task.done():
        server_task.cancel()
        with suppress(asyncio.CancelledError, TimeoutError, Exception):
            async with asyncio.timeout(_SERVER_CANCEL_SECONDS):
                await server_task
    return rc


async def run_stdio_proxy(
    config: StdioProxyConfig,
    policy: ToolPolicy | PolicyBundle,
    *,
    _sdk: Any | None = None,
) -> int:
    """Run the zero-code Stdio MCP Proxy and return deterministic exit code (0 or 2)."""
    argv = validate_upstream_argv(config.upstream_argv)
    child_env = build_child_env(scrub_env=config.scrub_env, env_allowlist=config.env_allowlist)
    bundle = policy if isinstance(policy, PolicyBundle) else PolicyBundle(tools=policy)
    sdk, err_stream = _load_mcp_proxy_sdk() if _sdk is None else _sdk, sys.stderr
    audit_wrapper: _StderrLoggingAuditSink | None = None
    audit_sink: AuditSink | None = None
    if config.audit_jsonl is not None:
        try:
            audit_wrapper = _StderrLoggingAuditSink(JsonlAuditSink(config.audit_jsonl), err_stream)
            audit_sink = audit_wrapper
        except Exception as exc:
            _write_err(err_stream, f"failed to open audit sink ({type(exc).__name__})")
            return 2

    downstream_session_var: ContextVar[Any] = ContextVar("tg_proxy_down_session", default=None)
    ttl = 120.0 if config.approval_ttl_seconds is None else config.approval_ttl_seconds
    pin: SchemaPinGuard | None = None
    base_ah = (
        build_mcp_elicitation_handler(downstream_session_var.get, default_timeout_seconds=ttl)
        if config.enable_elicitation
        else None
    )

    async def _approve(req: Any) -> bool:
        if base_ah is None or not await base_ah(req):
            return False
        return pin is None or await pin.verify_before_call(req.tool_name) is None

    gate = TiergateMcpGate(
        bundle.tools,
        approval_handler=_approve if base_ah is not None else None,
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
    stop_event, eof_event, upstream_died = asyncio.Event(), asyncio.Event(), asyncio.Event()
    shutting_down, exit_code = False, 0

    def _on_upstream_eof() -> None:
        if not shutting_down:
            upstream_died.set()

    async_stdin = _CancelableAsyncStdin(sys.stdin, loop, eof_event)
    try:
        with (
            _install_signal_handlers(loop, stop_event),
            _reserve_stdout_for_wire(loop, err_stream) as wire_stdout,
            gate.session(scenario_id=config.scenario_id),
        ):
            async_stdin.start()
            upstream_stack = AsyncExitStack()
            shutdown_deadline = loop.time() + _SHUTDOWN_BOUND_SECONDS
            cont: ContinuationElicitationHandler | None = None
            try:
                params = sdk.StdioServerParameters(
                    command=argv[0], args=list(argv[1:]), env=child_env
                )
                up_r, up_w = await upstream_stack.enter_async_context(
                    sdk.stdio_client(params, errlog=err_stream)
                )
                up_sess = await upstream_stack.enter_async_context(
                    sdk.ClientSession(_WatchingReadStream(up_r, _on_upstream_eof), up_w)
                )
                init_t = asyncio.create_task(up_sess.initialize())
                stop_w = asyncio.create_task(stop_event.wait())
                eof_w = asyncio.create_task(eof_event.wait())
                done_i, pend_i = await asyncio.wait(
                    {init_t, stop_w, eof_w}, return_when=asyncio.FIRST_COMPLETED
                )
                await _cancel_all(list(pend_i))
                if init_t not in done_i:
                    shutting_down = True
                    exit_code = (
                        _abort_oversized(wire_stdout, err_stream) if async_stdin.oversized else 0
                    )
                    shutdown_deadline = loop.time() + _SHUTDOWN_BOUND_SECONDS
                else:
                    init_t.result()
                    gated = gate.wrap_client_session(
                        up_sess, raise_on_block=False, filter_listed_tools=True
                    )
                    surf = (
                        SurfaceProxyAdapter(
                            bundle,
                            up_sess,
                            sdk,
                            guard=gate._guard,  # pyright: ignore[reportPrivateUsage]
                            enable_response_quarantine=config.quarantine_responses,
                            quarantine_mode=config.quarantine_mode,
                            max_response_chars=config.max_response_chars,
                            allow_binary_responses=config.allow_binary_responses,
                        )
                        if bundle.resources is not None or bundle.prompts is not None
                        else None
                    )
                    if config.enable_elicitation:
                        cont = ContinuationElicitationHandler(gate, up_sess, sdk, ttl_seconds=ttl)
                    pin = (
                        SchemaPinGuard.from_bundle(bundle, gate, up_sess, sdk, err_stream)
                        if bool(getattr(config, "enforce_schema_hashes", True))
                        else None
                    )
                    srv = _build_downstream_server(
                        sdk, gated, downstream_session_var, err_stream, surf, cont, pin
                    )
                    events = (stop_event, upstream_died, eof_event)
                    exit_code = await _run_downstream(
                        sdk, srv, async_stdin, wire_stdout, events, err_stream
                    )
                    shutting_down = True
                    shutdown_deadline = loop.time() + _SHUTDOWN_BOUND_SECONDS
            except Exception as exc:
                shutting_down, exit_code = True, 2
                shutdown_deadline = loop.time() + _SHUTDOWN_BOUND_SECONDS
                wire_stdout.abort()
                _write_err(err_stream, f"upstream startup or runtime error ({type(exc).__name__})")
            finally:
                shutting_down = True
                if cont is not None:
                    with suppress(Exception):
                        await cont.shutdown_sweep()
                async_stdin.close()
                with suppress(TimeoutError, Exception):
                    async with asyncio.timeout(max(0.2, shutdown_deadline - loop.time())):
                        await upstream_stack.aclose()
    finally:
        async_stdin.close()
        if audit_wrapper is not None:
            audit_wrapper.close()
    return exit_code


def run_stdio_proxy_sync(config: StdioProxyConfig, policy: ToolPolicy | PolicyBundle) -> int:
    """Synchronous entrypoint invoked by tiergate.cli._dispatch_mcp_proxy."""
    try:
        return asyncio.run(run_stdio_proxy(config, policy))
    except KeyboardInterrupt:
        return 0
