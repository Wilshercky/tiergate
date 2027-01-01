"""Opaque 1:1 MCP-Session-Id mapping store with TTL and capacity bounds (ADR-0010)."""

from __future__ import annotations

import math
import re
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass

DEFAULT_SESSION_TTL_SECONDS, DEFAULT_MAX_SESSIONS = 1800.0, 64
_SID_RE = re.compile(r"^[A-Za-z0-9_-]{32,128}$")


class SessionCapacityError(RuntimeError):
    """Raised when live session count reaches max_sessions after expired eviction."""


@dataclass(frozen=True)
class SessionRecord:
    """Immutable mapping entry between a proxy session ID and upstream session state."""

    proxy_session_id: str
    upstream_session_id: str | None
    protocol_version: str | None
    created_at: float
    last_seen: float


class SessionStore:
    """Bounded TTL session table minting opaque tokens without evicting live sessions."""

    def __init__(
        self,
        *,
        ttl_seconds: float = DEFAULT_SESSION_TTL_SECONDS,
        max_sessions: int = DEFAULT_MAX_SESSIONS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        bad_t = isinstance(ttl_seconds, bool) or not math.isfinite(ttl_seconds) or ttl_seconds <= 0
        if bad_t or isinstance(max_sessions, bool) or max_sessions < 1:
            raise ValueError("ttl_seconds must be positive finite and max_sessions >= 1")
        self._ttl, self._max, self._clock = ttl_seconds, max_sessions, clock
        self._sessions: dict[str, SessionRecord] = {}

    def _stale(self, r: SessionRecord, now: float) -> bool:
        return now < r.last_seen or now - r.last_seen >= self._ttl

    def create(
        self, upstream_session_id: str | None, protocol_version: str | None
    ) -> SessionRecord:
        """Mint an opaque session ID after evicting expired entries; fail closed at capacity."""
        now = self._clock()
        self._sessions = {k: r for k, r in self._sessions.items() if not self._stale(r, now)}
        if len(self._sessions) >= self._max:
            raise SessionCapacityError("Session table is at maximum capacity")
        sid = secrets.token_urlsafe(32)
        self._sessions[sid] = rec = SessionRecord(
            sid, upstream_session_id, protocol_version, now, now
        )
        return rec

    def get(self, proxy_session_id: str) -> SessionRecord | None:
        """Validate token format, TTL, and clock monotonicity; refresh last_seen on hit."""
        rec = self._sessions.get(proxy_session_id) if _SID_RE.fullmatch(proxy_session_id) else None
        if rec is None:
            return None
        if self._stale(rec, now := self._clock()):
            del self._sessions[proxy_session_id]
            return None
        out = SessionRecord(
            proxy_session_id, rec.upstream_session_id, rec.protocol_version, rec.created_at, now
        )
        self._sessions[proxy_session_id] = out
        return out

    def delete(self, proxy_session_id: str) -> SessionRecord | None:
        """Remove and return the session record for both-side DELETE teardown."""
        sid = proxy_session_id
        return self._sessions.pop(sid, None) if _SID_RE.fullmatch(sid) else None
