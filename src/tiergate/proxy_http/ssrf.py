"""Per-request DNS-pinned SSRF guard for upstream HTTP MCP connections (ADR-0010)."""

from __future__ import annotations

import asyncio
import importlib
import ipaddress
import re
import socket
import ssl
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from http.cookiejar import CookieJar, DefaultCookiePolicy
from typing import Any
from urllib.parse import urlsplit

ResolverFn = Callable[[str, int], Sequence[str]]
AsyncResolverFn = Callable[[str, int], Sequence[str] | Awaitable[Sequence[str]]]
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
    try:
        p = urlsplit(url)
        sch, raw_port = p.scheme.lower(), p.port
        host = p.hostname.encode("idna").decode("ascii").lower() if p.hostname else ""
    except (UnicodeError, ValueError) as exc:
        raise SsrfError("Invalid upstream URL, host, or port") from exc
    if not url or any(c.isspace() or ord(c) < 33 for c in url) or sch not in {"http", "https"}:
        raise SsrfError("Invalid upstream URL or scheme")
    if p.username or p.password or "@" in p.netloc or p.fragment or not host:
        raise SsrfError("Upstream URL must have host and no userinfo or fragment")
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
    if bad or ip.is_unspecified or getattr(ip, "is_site_local", False) or not ip.is_global:
        raise SsrfError("Resolved IP address is non-public")
    return str(ip)


def _validate_ips(ips: Sequence[str], *, is_literal_loopback: bool) -> tuple[str, ...]:
    if not ips:
        raise SsrfError("Upstream DNS resolution returned no addresses")
    pinned = [classify_and_validate_ip(r, allow_loopback=is_literal_loopback) for r in ips]
    if any(ipaddress.ip_address(s).is_loopback != is_literal_loopback for s in pinned):
        raise SsrfError("Resolved address class mismatches hostname")
    return tuple(dict.fromkeys(pinned))


def resolve_and_pin_host(
    host: str, port: int, *, is_literal_loopback: bool, resolver: ResolverFn | None = None
) -> tuple[str, ...]:
    """Resolve host and validate every A/AAAA answer before returning unique pinned IPs."""
    if _ip(host) is not None:
        return (classify_and_validate_ip(host, allow_loopback=is_literal_loopback),)
    try:
        rows = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM) if resolver is None else ()
        ips = [str(i[4][0]) for i in rows] if resolver is None else list(resolver(host, port))
    except OSError as exc:
        raise SsrfError("Upstream DNS resolution failed") from exc
    return _validate_ips(ips, is_literal_loopback=is_literal_loopback)


async def _res_async(t: UpstreamTarget, resolver: AsyncResolverFn | None) -> tuple[str, ...]:
    if _ip(t.host) is not None:
        return (classify_and_validate_ip(t.host, allow_loopback=t.is_literal_loopback),)
    try:
        if resolver is None:
            loop, st = asyncio.get_running_loop(), socket.SOCK_STREAM
            ips = [str(i[4][0]) for i in await loop.getaddrinfo(t.host, t.port, type=st)]
        else:
            raw = resolver(t.host, t.port)
            ips = list(await raw if isinstance(raw, Awaitable) else raw)
    except OSError as exc:
        raise SsrfError("Upstream DNS resolution failed") from exc
    return _validate_ips(ips, is_literal_loopback=t.is_literal_loopback)


def _is_tls_err(exc: BaseException | None) -> bool:
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        if isinstance(exc, ssl.SSLError):
            return True
        seen.add(id(exc))
        exc = exc.__cause__ or exc.__context__
    return False


def _load_http(base_transport: Any | None) -> Any:
    roots = [c.__module__.split(".", 1)[0] for c in type(base_transport).__mro__]
    names = [r for r in roots if r in {"httpx", "httpx2"}][:1] or ["httpx", "httpx2"]
    for name in names:
        try:
            return importlib.import_module(name)
        except ImportError:
            continue
    raise ImportError(_HTTP_MSG)


def build_ssrf_guarded_client(
    target: UpstreamTarget,
    *,
    timeout_seconds: float = 30.0,
    resolver: AsyncResolverFn | None = None,
    base_transport: Any | None = None,
) -> Any:
    """Build an async HTTP client with per-request DNS pinning, SNI str, and no redirects."""
    http = _load_http(base_transport)
    inner = http.AsyncHTTPTransport(trust_env=False) if base_transport is None else base_transport
    dp, th = 443 if target.scheme == "https" else 80, target.host.rstrip(".")

    class _Pinned(http.AsyncBaseTransport):
        async def handle_async_request(self, req: Any) -> Any:
            rs, rh = req.url.scheme.lower(), req.url.raw_host.decode("ascii").lower().rstrip(".")
            rn = a.compressed if (a := _ip(rh)) else rh
            if (rs, rn, req.url.port or dp) != (target.scheme, th, target.port):
                raise SsrfError("Outbound request target mismatch")
            ips, hdrs = await _res_async(target, resolver), http.Headers(req.headers.raw)
            hdrs["host"] = target.host_header
            ext = {**req.extensions, **({"sni_hostname": target.host} if rs == "https" else {})}
            for i, ip in enumerate(ips):
                url = req.url.copy_with(host=f"[{ip}]" if ":" in ip else ip)
                out = http.Request(req.method, url, headers=hdrs, stream=req.stream, extensions=ext)
                try:
                    return await inner.handle_async_request(out)
                except http.ConnectError as exc:
                    if _is_tls_err(exc) or i + 1 == len(ips):
                        raise
            raise SsrfError("Upstream DNS resolution returned no addresses")

        async def aclose(self) -> None:
            await inner.aclose()

    pol = DefaultCookiePolicy(allowed_domains=[])
    return http.AsyncClient(
        transport=_Pinned(),
        cookies=CookieJar(policy=pol),
        follow_redirects=False,
        trust_env=False,
        timeout=timeout_seconds,
    )
