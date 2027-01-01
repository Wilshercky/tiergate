"""Per-request DNS-pinned SSRF guard for upstream HTTP MCP connections (ADR-0010)."""

from __future__ import annotations

import importlib
import ipaddress
import re
import socket
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

ResolverFn = Callable[[str, int], Sequence[str]]
_OBF_RE = re.compile(r"^(?:0x[0-9a-f]+|[0-9]+)$", re.IGNORECASE)
_HTTP_MSG = 'HTTP client requires tiergate[http]: pip install "tiergate[http]"'


class SsrfError(ValueError):
    """Fail-closed error when an upstream URL or resolved IP violates SSRF policy."""


@dataclass(frozen=True)
class UpstreamTarget:
    """Validated upstream MCP endpoint specification."""

    scheme: str
    host: str
    port: int
    path: str
    query: str
    is_literal_loopback: bool
    host_header: str


def _ip(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        return None


def validate_upstream_url(url: str, *, allow_insecure_http: bool = False) -> UpstreamTarget:
    """Validate upstream URL scheme, syntax, loopback-only plain HTTP, and ASCII host."""
    p = urlsplit(url)
    sch = p.scheme.lower()
    if not url or any(c.isspace() or ord(c) < 33 for c in url) or sch not in {"http", "https"}:
        raise SsrfError("Invalid upstream URL or scheme")
    if p.username or p.password or "@" in p.netloc or p.fragment or not p.hostname:
        raise SsrfError("Upstream URL must have host and no userinfo or fragment")
    try:
        host, raw_port = p.hostname.encode("idna").decode("ascii").lower(), p.port
    except (UnicodeError, ValueError) as exc:
        raise SsrfError("Invalid upstream host or port") from exc
    octs = host.split(".")
    d4 = len(octs) == 4 and all(o.isascii() and o.isdigit() for o in octs)
    if _OBF_RE.fullmatch(host) or (d4 and any(len(o) > 1 and o[0] == "0" for o in octs)):
        raise SsrfError("Obfuscated IP literal is forbidden")
    dp = 443 if sch == "https" else 80
    if not 1 <= (port := dp if raw_port is None else raw_port) <= 65535:
        raise SsrfError("Invalid upstream port")
    addr = _ip(host)
    host = addr.compressed if addr else host
    loop = host in {"127.0.0.1", "::1", "localhost"}
    if addr is not None:
        classify_and_validate_ip(host, allow_loopback=loop)
    if sch == "http" and not loop and not allow_insecure_http:
        raise SsrfError("Plain http:// upstream is allowed only for loopback unless opted in")
    hh = (f"[{host}]" if ":" in host else host) + ("" if port == dp else f":{port}")
    return UpstreamTarget(sch, host, port, p.path or "/", p.query, loop, hh)


def classify_and_validate_ip(ip_str: str, *, allow_loopback: bool) -> str:
    """Unwrap IPv4-mapped IPv6 and reject non-public or disallowed loopback addresses."""
    if (ip := _ip(ip_str)) is None:
        raise SsrfError("Invalid resolved IP address")
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if ip.is_loopback:
        if not allow_loopback:
            raise SsrfError("Resolved loopback IP is forbidden")
        return str(ip)
    bad = ip.is_private or ip.is_link_local or ip.is_multicast or ip.is_reserved
    if bad or ip.is_unspecified or not ip.is_global:
        raise SsrfError("Resolved IP address is non-public")
    return str(ip)


def resolve_and_pin_host(
    host: str, port: int, *, is_literal_loopback: bool, resolver: ResolverFn | None = None
) -> str:
    """Resolve host and validate every A/AAAA answer before returning the pinned IP literal."""
    if _ip(host) is not None:
        return classify_and_validate_ip(host, allow_loopback=is_literal_loopback)
    try:
        ips = (
            [str(i[4][0]) for i in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)]
            if resolver is None
            else list(resolver(host, port))
        )
    except OSError as exc:
        raise SsrfError("Upstream DNS resolution failed") from exc
    if not ips:
        raise SsrfError("Upstream DNS resolution returned no addresses")
    pinned = [classify_and_validate_ip(r, allow_loopback=is_literal_loopback) for r in ips]
    if any(ipaddress.ip_address(s).is_loopback != is_literal_loopback for s in pinned):
        raise SsrfError("Resolved address class mismatches hostname")
    return pinned[0]


def _load_http(base_transport: Any | None) -> Any:
    root = base_transport.__class__.__module__.split(".", 1)[0] if base_transport else ""
    for name in (root,) if root in {"httpx", "httpx2"} else ("httpx", "httpx2"):
        try:
            return importlib.import_module(name)
        except ImportError:
            continue
    raise ImportError(_HTTP_MSG)


def build_ssrf_guarded_client(
    target: UpstreamTarget,
    *,
    timeout_seconds: float = 30.0,
    resolver: ResolverFn | None = None,
    base_transport: Any | None = None,
) -> Any:
    """Build an async HTTP client with per-request DNS pinning, SNI str, and no redirects."""
    http = _load_http(base_transport)
    inner = http.AsyncHTTPTransport(trust_env=False) if base_transport is None else base_transport

    class _Pinned(http.AsyncBaseTransport):
        async def handle_async_request(self, req: Any) -> Any:
            rs, rh = req.url.scheme.lower(), req.url.host.lower()
            rn = a.compressed if (a := _ip(rh)) else rh
            if (rs, rn, req.url.port or (443 if rs == "https" else 80)) != (
                target.scheme,
                target.host,
                target.port,
            ):
                raise SsrfError("Outbound request target mismatch")
            ip = resolve_and_pin_host(
                target.host,
                target.port,
                is_literal_loopback=target.is_literal_loopback,
                resolver=resolver,
            )
            hdrs = http.Headers(req.headers.raw)
            hdrs["host"] = target.host_header
            ext = {**req.extensions, **({"sni_hostname": target.host} if rs == "https" else {})}
            url = req.url.copy_with(host=f"[{ip}]" if ":" in ip else ip)
            out = http.Request(req.method, url, headers=hdrs, stream=req.stream, extensions=ext)
            return await inner.handle_async_request(out)

        async def aclose(self) -> None:
            await inner.aclose()

    return http.AsyncClient(
        transport=_Pinned(), follow_redirects=False, trust_env=False, timeout=timeout_seconds
    )
