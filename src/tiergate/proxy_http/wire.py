"""Downstream wire hardening for the Streamable HTTP MCP proxy (ADR-0010)."""

from __future__ import annotations

import ipaddress
import json
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import cast
from urllib.parse import urlsplit

MAX_BODY_BYTES, BATCH_REMOVAL_PROTOCOL_VERSION = 4 * 1024 * 1024, "2025-06-18"
_HOST_RE = re.compile(r"^(?:\[([0-9a-fA-F:]+)\]|([A-Za-z0-9.-]+))(?::([0-9]{1,5}))?$")
_PROTO_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class WireGuardError(ValueError):
    """Fail-closed wire validation error carrying sanitized HTTP/RPC codes."""

    def __init__(self, status_code: int, message: str, *, rpc_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code, self.message, self.rpc_code = status_code, message, rpc_code


@dataclass(frozen=True)
class WireGuardConfig:
    """Validated listener and Host/Origin allowlist configuration."""

    host: str
    port: int
    allow_non_loopback: bool
    allow_hosts: frozenset[str]
    allow_origins: frozenset[str]


def _norm(raw: str) -> str:
    n = raw.strip().lower().removeprefix("[").removesuffix("]")
    try:
        return ipaddress.ip_address(n).compressed
    except ValueError:
        return n


def _loop(host: str) -> bool:
    return _norm(host) in {"127.0.0.1", "::1", "localhost"}


def _host(val: str) -> tuple[str, int | None]:
    bad = not val or any(c.isspace() or not 33 <= ord(c) <= 126 or c in "@/\\?#" for c in val)
    if bad or (m := _HOST_RE.fullmatch(val)) is None:
        raise WireGuardError(403, "Invalid Host or Origin header")
    v6, name, prt = m.groups()
    port = int(prt) if prt is not None else None
    if prt is not None and ((len(prt) > 1 and prt[0] == "0") or not 1 <= (port or 0) <= 65535):
        raise WireGuardError(403, "Invalid port")
    if v6 is None:
        if name.startswith(".") or name.endswith(".") or ".." in name:
            raise WireGuardError(403, "Invalid Host or Origin header")
        return name.lower(), port
    try:
        return str(ipaddress.IPv6Address(v6)), port
    except ValueError as exc:
        raise WireGuardError(403, "Invalid Host or Origin header") from exc


def _origin(raw: str) -> tuple[str, str]:
    if not raw or raw.lower() == "null" or any(not 33 <= ord(c) <= 126 or c in "@?#" for c in raw):
        raise WireGuardError(403, "Invalid Origin header")
    try:
        u = urlsplit(raw)
    except ValueError:
        raise WireGuardError(403, "Invalid Origin header") from None
    if u.scheme not in {"http", "https"} or u.path:
        raise WireGuardError(403, "Invalid Origin header")
    host, port = _host(u.netloc)
    return f"{u.scheme.lower()}://" + (f"[{host}]" if ":" in host else host) + (
        "" if port is None else f":{port}"
    ), host


def _one(headers: Iterable[tuple[str, str]], key: str, st: int, opt: bool = False) -> str | None:
    vals = [v for k, v in headers if k.lower() == key]
    if not vals and opt:
        return None
    if len(vals) != 1:
        raise WireGuardError(st, f"Invalid {key} header")
    return vals[0]


def validate_listen_config(
    *,
    host: str,
    port: int,
    allow_non_loopback: bool = False,
    allow_hosts: Iterable[str] = (),
    allow_origins: Iterable[str] = (),
) -> WireGuardConfig:
    """Validate listener bind address and reject wildcards or unguarded non-loopback binds."""
    if isinstance(port, bool) or not 0 <= port <= 65535:
        raise ValueError("Listen port must be 0..65535")
    if not (nhost := _norm(host)):
        raise ValueError("Listen host must be non-empty")
    rh, ro = [x.strip() for x in allow_hosts], [x.strip() for x in allow_origins]
    if any(not x or "*" in x for x in (*rh, *ro)):
        raise ValueError("Allowlist entries must be explicit without wildcards")
    ah, ao = frozenset(_host(x.lower())[0] for x in rh), frozenset(_origin(x)[0] for x in ro)
    if not _loop(nhost) and (not allow_non_loopback or not ah):
        raise ValueError("Non-loopback listen requires allow_non_loopback=True and allow_hosts")
    return WireGuardConfig(nhost, port, allow_non_loopback, ah, ao)


def validate_host_header(headers: Iterable[tuple[str, str]], config: WireGuardConfig) -> str:
    """Require exactly one valid Host header matching loopback or config.allow_hosts."""
    host, port = _host(_one(headers, "host", 403) or "")
    if (not config.allow_non_loopback and _loop(host)) or host in config.allow_hosts:
        return (f"[{host}]" if ":" in host else host) + ("" if port is None else f":{port}")
    raise WireGuardError(403, "Forbidden Host header")


def validate_origin_header(
    headers: Iterable[tuple[str, str]], config: WireGuardConfig
) -> str | None:
    """Allow absent Origin; fail closed on null/empty/duplicate/disallowed Origin."""
    if (raw := _one(headers, "origin", 403, opt=True)) is None:
        return None
    canon, host = _origin(raw)
    if (not config.allow_non_loopback and _loop(host)) or canon in config.allow_origins:
        return canon
    raise WireGuardError(403, "Forbidden Origin header")


def validate_post_content_type(headers: Iterable[tuple[str, str]]) -> None:
    """Require a single application/json Content-Type (optional utf-8 charset)."""
    segs = [s.strip() for s in (_one(headers, "content-type", 415) or "").split(";")]
    if segs[0].lower() != "application/json":
        raise WireGuardError(415, "Unsupported Media Type")
    for p in segs[1:]:
        k, sep, v = p.partition("=")
        bad = not sep or k.strip().lower() != "charset" or v.strip().strip('"').lower() != "utf-8"
        if p and bad:
            raise WireGuardError(415, "Unsupported Media Type")


def check_body_size(
    content_length: str | None, observed_bytes: int, *, max_bytes: int = MAX_BODY_BYTES
) -> None:
    """Validate optional Content-Length and observed byte count against max_bytes."""
    cl = None if content_length is None else content_length.strip(" \t")
    if cl is not None and (not cl or not cl.isascii() or not cl.isdigit()):
        raise WireGuardError(400, "Invalid Content-Length header")
    if observed_bytes > max_bytes or (cl is not None and (len(cl) > 20 or int(cl) > max_bytes)):
        raise WireGuardError(413, "Request body exceeds maximum size")


def build_jsonrpc_error(
    code: int, message: str, *, request_id: str | int | None = None
) -> dict[str, object]:
    """Return a sanitized JSON-RPC 2.0 error envelope."""
    rid = None if isinstance(request_id, bool) else request_id
    return {"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": message}}


def _finite(raw: str) -> float:
    if not math.isfinite(val := float(raw)):
        raise ValueError("non-finite")
    return val


def parse_and_validate_jsonrpc_body(
    raw_bytes: bytes, *, protocol_version: str | None
) -> dict[str, object] | list[dict[str, object]]:
    """Parse JSON-RPC body; reject malformed JSON, non-objects, and forbidden batches."""
    try:
        parsed: object = json.loads(
            raw_bytes.decode("utf-8"), parse_constant=_finite, parse_float=_finite
        )
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError):
        raise WireGuardError(400, "Parse error", rpc_code=-32700) from None
    if isinstance(parsed, dict):
        return cast(dict[str, object], parsed)
    if isinstance(parsed, list) and protocol_version and _PROTO_RE.fullmatch(protocol_version):
        its = cast(list[object], parsed)
        ok = bool(its) and protocol_version < BATCH_REMOVAL_PROTOCOL_VERSION
        if ok and all(isinstance(x, dict) for x in its):
            return [cast(dict[str, object], x) for x in its]
    raise WireGuardError(400, "Invalid Request", rpc_code=-32600)
