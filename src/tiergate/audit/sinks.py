"""Audit Event sink protocol and built-in in-memory, JSONL, OTel, and composite sinks."""

from __future__ import annotations

import importlib
import os
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol, Self, TextIO, cast, runtime_checkable

from tiergate.audit.models import AuditEvent


def _load_otel_trace() -> Any | None:
    """Lazily import opentelemetry.trace; return None only when opentelemetry is absent."""
    try:
        return importlib.import_module("opentelemetry.trace")
    except ModuleNotFoundError as exc:
        if exc.name in {"opentelemetry", "opentelemetry.trace"}:
            return None
        raise


@runtime_checkable
class AuditSink(Protocol):
    """Sink receiving immutable AuditEvent records."""

    def emit(self, event: AuditEvent) -> None: ...


def validate_audit_sink(sink: object) -> AuditSink:
    """Validate that sink exposes a callable emit(event) method."""
    if not callable(getattr(sink, "emit", None)):
        raise TypeError(f"Audit sink must expose callable emit(event), got {type(sink).__name__}")
    return cast(AuditSink, sink)


def _require_event(event: object) -> AuditEvent:
    if not isinstance(event, AuditEvent):
        raise TypeError(f"Expected AuditEvent, got {type(event).__name__}")
    return event


class InMemoryAuditSink:
    """Thread-safe in-memory AuditSink exposing immutable event snapshots."""

    def __init__(self) -> None:
        self._lock, self._events = threading.Lock(), list[AuditEvent]()

    def emit(self, event: AuditEvent) -> None:
        ev = _require_event(event)
        with self._lock:
            self._events.append(ev)

    @property
    def events(self) -> tuple[AuditEvent, ...]:
        with self._lock:
            return tuple(self._events)

    def clear(self) -> None:
        with self._lock:
            self._events.clear()


class JsonlAuditSink:
    """Thread-safe JSONL sink (0o600 new files); pre-existing targets must end with \\n."""

    def __init__(self, target: Path | str | TextIO) -> None:
        self._lock, self._closed = threading.Lock(), False
        if isinstance(target, (Path, str)):
            fd = os.open(Path(target), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                self._stream: TextIO = os.fdopen(fd, "a", encoding="utf-8", buffering=1)
            except Exception:
                os.close(fd)
                raise
            self._owns_stream = True
        elif callable(getattr(target, "write", None)) and callable(getattr(target, "flush", None)):
            self._stream, self._owns_stream = target, False
        else:
            raise TypeError("JsonlAuditSink target must be a Path, str, or writable TextIO")

    def emit(self, event: AuditEvent) -> None:
        payload = _require_event(event).to_jsonl() + "\n"
        n = len(payload)
        with self._lock:
            if self._closed:
                raise ValueError("Audit sink is closed")
            written = self._stream.write(payload)
            if isinstance(written, bool) or written != n:
                msg = f"Incomplete write to audit JSONL sink: wrote {written!r} of {n} chars"
                raise OSError(msg)
            self._stream.flush()

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                try:
                    self._stream.flush()
                finally:
                    if self._owns_stream:
                        self._stream.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()


class OtelSpanAuditSink:
    """Zero-dependency OpenTelemetry span-event AuditSink with lazy loader fallback."""

    def __init__(
        self,
        span_provider: Callable[[], object | None] | None = None,
        event_name: str = "tiergate.audit",
    ) -> None:
        if span_provider is not None and not callable(span_provider):
            raise TypeError("span_provider must be callable or None")
        raw_name = cast(object, event_name)
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError("event_name must be a non-empty string")
        self._span_provider, self._event_name = span_provider, raw_name

    def emit(self, event: AuditEvent) -> None:
        ev = _require_event(event)
        p = self._span_provider
        mod = _load_otel_trace() if p is None else None
        fn: object = getattr(mod, "get_current_span", None) if mod is not None else None
        span: object | None = p() if p is not None else (fn() if callable(fn) else None)
        if span is None:
            return
        is_rec: object = getattr(span, "is_recording", None)
        if callable(is_rec) and not is_rec():
            return
        add_ev: object = getattr(span, "add_event", None)
        if not callable(add_ev):
            raise TypeError("Active span must expose a callable add_event method")
        add_ev(self._event_name, ev.to_otel_attributes())


class CompositeAuditSink:
    """Ordered fan-out AuditSink that validates child sinks and propagates errors."""

    def __init__(self, sinks: Sequence[AuditSink]) -> None:
        raw_sinks = cast(object, sinks)
        if not isinstance(raw_sinks, Sequence) or isinstance(raw_sinks, (str, bytes)):
            raise TypeError("sinks must be a Sequence of AuditSink instances")
        self._sinks = tuple(validate_audit_sink(s) for s in cast(Sequence[object], raw_sinks))

    @property
    def sinks(self) -> tuple[AuditSink, ...]:
        return self._sinks

    def emit(self, event: AuditEvent) -> None:
        ev = _require_event(event)
        for sink in self._sinks:
            sink.emit(ev)
