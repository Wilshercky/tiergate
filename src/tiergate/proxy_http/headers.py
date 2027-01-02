"""Env-var auth, default-deny header allowlisting, and value redaction (ADR-0010)."""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import cast

from tiergate.audit.redaction import SENSITIVE_KEY_SUBSTRINGS

_TOK_RE, _ENV_RE = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$"), re.compile(r"^[A-Za-z_]\w*$")
_NO_MAP: Mapping[str, str] = MappingProxyType({})
_NO_SET: frozenset[str] = frozenset()
_H1 = frozenset({"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te"})
_H2 = frozenset({"trailer", "trailers", "transfer-encoding", "upgrade", "host", "content-length"})
_H3 = frozenset({"content-type", "accept", "authorization", "cookie", "mcp-session-id", "origin"})
FORBIDDEN_HEADERS = _H1 | _H2 | _H3 | frozenset({"mcp-protocol-version", "accept-encoding"})


def _chk_val(raw: str, label: str) -> str:
    if not raw or any(c in raw for c in ("\r", "\n", "\x00")):
        raise ValueError(f"Invalid header value for {label}")
    return raw


def _env(name: str, env: Mapping[str, str], target: str) -> str:
    if _ENV_RE.fullmatch(name) is None or not (raw := env.get(name)):
        raise ValueError(f"environment variable for {target} is unset, empty, or invalid")
    return _chk_val(raw, target)


@dataclass(frozen=True)
class UpstreamAuthConfig:
    """Startup-validated upstream authentication and explicit forwarding allowlist."""

    bearer_token: str | None = field(default=None, repr=False)
    static_headers: Mapping[str, str] = field(default=_NO_MAP, repr=False)
    forward_headers: frozenset[str] = field(default=_NO_SET)

    @classmethod
    def from_env(
        cls,
        *,
        bearer_env: str | None = None,
        header_envs: Mapping[str, str] | None = None,
        forward_headers: Iterable[str] = (),
        environ: Mapping[str, str] | None = None,
    ) -> UpstreamAuthConfig:
        """Resolve and validate auth env vars without leaking secret values."""
        env = os.environ if environ is None else environ
        bearer = _env(bearer_env, env, "upstream bearer auth") if bearer_env is not None else None
        static: dict[str, str] = {}
        for k, e in (header_envs or {}).items():
            low = k.lower()
            if _TOK_RE.fullmatch(k) is None or low in FORBIDDEN_HEADERS or low in static:
                raise ValueError(f"Invalid, forbidden, or duplicate header in header_envs: {k}")
            static[low] = _env(e, env, f"upstream header {k}")
        fwd: set[str] = set()
        for k in forward_headers:
            low = k.lower()
            if _TOK_RE.fullmatch(k) is None or low in FORBIDDEN_HEADERS or low in static:
                raise ValueError(f"Invalid, forbidden, or colliding header: {k}")
            fwd.add(low)
        return cls(bearer, MappingProxyType(static), frozenset(fwd))


def build_upstream_headers(
    downstream_headers: Iterable[tuple[str, str]],
    config: UpstreamAuthConfig,
    *,
    upstream_session_id: str | None = None,
    protocol_version: str | None = None,
) -> dict[str, str]:
    """Default-deny downstream headers, forward allowlist only, and inject env auth."""
    pairs = list(downstream_headers)
    nom = {t.strip().lower() for k, v in pairs if k.lower() == "connection" for t in v.split(",")}
    blk = FORBIDDEN_HEADERS | nom
    out = {
        (lk := k.lower()): _chk_val(v, lk)
        for k, v in pairs
        if k.lower() in config.forward_headers and k.lower() not in blk
    }
    out.update(config.static_headers)
    if config.bearer_token is not None:
        out["authorization"] = f"Bearer {config.bearer_token}"
    if upstream_session_id is not None:
        out["mcp-session-id"] = _chk_val(upstream_session_id, "mcp-session-id")
    if protocol_version is not None:
        out["mcp-protocol-version"] = _chk_val(protocol_version, "mcp-protocol-version")
    return out


class HeaderRedactor:
    """Scrub configured auth secrets and allowlisted header values from text and mappings."""

    def __init__(self, values: Iterable[str], *, sensitive_keys: Iterable[str] = ()) -> None:
        self._values = tuple(sorted({v for v in values if v}, key=len, reverse=True))
        self._keys = frozenset(k.lower() for k in sensitive_keys)

    @classmethod
    def from_config(
        cls, config: UpstreamAuthConfig, *, extra_values: Iterable[str] = ()
    ) -> HeaderRedactor:
        """Build a redactor seeded with all auth secrets in config plus extra values."""
        vals = [*config.static_headers.values(), *extra_values]
        if config.bearer_token is not None:
            vals.append(config.bearer_token)
        return cls(vals, sensitive_keys=frozenset(config.static_headers) | config.forward_headers)

    def redact_text(self, text: str) -> str:
        """Replace any tracked secret value inside text with [REDACTED]."""
        for s in self._values:
            text = text.replace(s, "[REDACTED]")
        return text

    def redact_mapping(self, mapping: Mapping[str, object]) -> dict[str, object]:
        """Recursively mask sensitive keys and scrub tracked header values."""

        def _s(v: object) -> object:
            if isinstance(v, str):
                return self.redact_text(v)
            if isinstance(v, (list, tuple)):
                return [_s(i) for i in cast(list[object] | tuple[object, ...], v)]
            if not isinstance(v, Mapping):
                return v
            out: dict[str, object] = {}
            for k, x in cast(Mapping[object, object], v).items():
                lk = (sk := str(k)).lower()
                hide = lk in self._keys or any(s in lk for s in SENSITIVE_KEY_SUBSTRINGS)
                out[sk] = "[REDACTED]" if hide else _s(x)
            return out

        return cast(dict[str, object], _s(mapping))
