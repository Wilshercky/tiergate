"""Adversarial tests for Streamable HTTP MCP proxy guard primitives (ADR-0010)."""

from __future__ import annotations

import asyncio
import importlib.abc
import importlib.machinery
import json
import ssl
import subprocess
import sys
import types
from collections.abc import Sequence
from typing import cast

import httpx2
import pytest

from tiergate import proxy_http as ph
from tiergate.proxy_http.ssrf import AsyncResolverFn

_V4, _V6 = "93.184.216.34", "2606:2800:220:1:248:1893:25c8:1946"
_BAD_J = '{bad-sk-tok-xyz {"a":NaN} {"a":Infinity} {"a":-Infinity} {"a":1e999} {"a":-1e999}'
_LOOP = ph.validate_listen_config(host="127.0.0.1", port=8765)
_REM = ph.validate_listen_config(
    host="0.0.0.0",  # noqa: S104
    port=8765,
    allow_non_loopback=True,
    allow_hosts=("proxy.example.com",),
    allow_origins=("https://app.example.com",),
)
_BAD_HOSTS = (
    "127.0.0.1:evil.example localhost.evil.com localhost. u@127.0.0.1 127.0.0.1/p "
    "127.0.0.1: 127.0.0.1:080 127.0.0.1:0 127.0.0.1:65536 [::1]:e evil.ex:1"
)
_BAD_ORIGINS = (
    "null file:///etc/passwd javascript:alert(1) http://127.0.0.1/p http://127.0.0.1?q=1 "
    "http://127.0.0.1#f http://127.0.0.1? http://127.0.0.1# http://u@127.0.0.1 "
    "http://127.0.0.1:evil.ex http://localhost.evil.com https://evil.example "
    "http://[::1 http://[zz] http://\u2100.com"
)
_BAD_URLS_INS = (
    "file:///etc/passwd ftp://ex.com/m gopher://ex.com/1 http://2130706433/ http://0x7f000001/"
)
_BAD_URLS_DEF = (
    "https://u:p@ex.com/v1 https:///nohost https://ex.com/#f https://ex.com:99999/v1 "
    "http://ex.com/v1 https://169.254.169.254/mcp https://[fec0::1]"
)
_BAD_IPS_PUB = (
    "10.0.0.1 172.16.0.1 192.168.1.1 100.64.0.1 169.254.169.254 224.0.0.1 "
    "0.0.0.0 fe80::1 fc00::1 fec0::1 fec0::2 feff::1 ff02::1 :: "
    "::ffff:169.254.169.254 ::ffff:10.0.0.1"
)


class _Rec(httpx2.AsyncBaseTransport):
    def __init__(self, *, status: int = 200, set_cookie: str | None = None) -> None:
        self.reqs: list[httpx2.Request] = []
        self._status, self._sc = status, set_cookie

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        self.reqs.append(request)
        hdrs = [("Set-Cookie", self._sc)] if self._sc else []
        return httpx2.Response(
            self._status, headers=hdrs, content=b'{"jsonrpc":"2.0","id":1,"result":{"ok":true}}'
        )


class _StepT(httpx2.AsyncBaseTransport):
    def __init__(self, outcomes: Sequence[BaseException | int]) -> None:
        self.hosts: list[str] = []
        self._it = iter(outcomes)

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        self.hosts.append(request.url.host)
        item = next(self._it)
        if isinstance(item, BaseException):
            raise item
        return httpx2.Response(item, content=b"{}")


class _BlockHttp(importlib.abc.MetaPathFinder):
    def find_spec(
        self, fullname: str, path: Sequence[str] | None, target: object | None = None
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname.split(".", 1)[0] in {"httpx", "httpx2"}:
            raise ModuleNotFoundError(f"blocked {fullname}")
        return None


def test_wire_listen_host_origin() -> None:
    for h, nl, ah, ao in (
        ("0.0.0.0", False, (), ()),  # noqa: S104
        ("192.0.2.10", False, ("x",), ()),
        ("0.0.0.0", True, (), ()),  # noqa: S104
        ("127.0.0.1", False, ("*",), ()),
        ("127.0.0.1", False, ("*.ex.com",), ()),
        ("127.0.0.1", False, (), ("*",)),
        ("127.0.0.1", False, (), ("https://*.ex.com",)),
    ):
        with pytest.raises(ValueError, match=r"loopback|allow_hosts|wildcard"):
            ph.validate_listen_config(
                host=h, port=8765, allow_non_loopback=nl, allow_hosts=ah, allow_origins=ao
            )
    assert (isinstance(_LOOP, ph.WireGuardConfig), _LOOP.allow_non_loopback) == (True, False)
    assert _REM.allow_hosts == frozenset({"proxy.example.com"})
    huge = "9" * 5000
    for vals in (
        [],
        ["127.0.0.1", "localhost"],
        ["127.0.0.1 "],
        *([v] for v in _BAD_HOSTS.split()),
    ):
        with pytest.raises(ph.WireGuardError) as he:
            ph.validate_host_header([("host", v) for v in vals], _LOOP)
        assert he.value.status_code == 403
    with pytest.raises(ph.WireGuardError) as hpe:
        ph.validate_host_header([("host", f"127.0.0.1:{huge}")], _LOOP)
    assert hpe.value.status_code == 403
    for h in ("127.0.0.1", "127.0.0.1:8765", "[::1]", "[::1]:8765", "localhost:8765"):
        assert ph.validate_host_header([("Host", h)], _LOOP)
    assert ph.validate_host_header([("Host", "Proxy.Example.com:8443")], _REM)
    with pytest.raises(ph.WireGuardError) as rhe:
        ph.validate_host_header([("Host", "127.0.0.1")], _REM)
    assert rhe.value.status_code == 403
    b_o = [[""], ["http://127.0.0.1", "http://localhost"], [f"http://127.0.0.1:{huge}"]]
    for vals in (*b_o, *([v] for v in _BAD_ORIGINS.split())):
        with pytest.raises(ph.WireGuardError) as oe:
            ph.validate_origin_header([("origin", v) for v in vals], _LOOP)
        assert (oe.value.status_code, "zz" not in str(oe.value), "\u2100" not in str(oe.value)) == (
            403,
            True,
            True,
        )
    oc = ph.validate_listen_config(
        host="127.0.0.1", port=8765, allow_origins=("https://app.example.com",)
    )
    assert ph.validate_origin_header([], oc) is None
    assert ph.validate_origin_header([("Origin", "http://127.0.0.1:3000")], oc)
    assert ph.validate_origin_header([("Origin", "https://app.example.com")], oc)
    with pytest.raises(ph.WireGuardError) as roe:
        ph.validate_origin_header([("Origin", "http://127.0.0.1:3000")], _REM)
    assert roe.value.status_code == 403


def test_wire_ct_body_and_jsonrpc() -> None:
    bad_cts: tuple[list[tuple[str, str]], ...] = (
        [],
        [("content-type", "text/plain")],
        [("content-type", "application/xml")],
        [("content-type", "application/json; charset=latin-1")],
        [("content-type", "application/json"), ("content-type", "application/json")],
    )
    for hdrs in bad_cts:
        with pytest.raises(ph.WireGuardError) as cte:
            ph.validate_post_content_type(hdrs)
        assert cte.value.status_code == 415
    cts = (
        "application/json",
        "APPLICATION/JSON; charset=utf-8",
        'application/json; charset="UTF-8"',
    )
    for ct in cts:
        ph.validate_post_content_type([("Content-Type", ct)])
    mb = ph.MAX_BODY_BYTES
    for raw in ("abc", "-1", "1.2", "+1", "1_0"):
        with pytest.raises(ph.WireGuardError) as sze:
            ph.check_body_size(raw, 0)
        assert sze.value.status_code == 400
    for cl, obs in ((str(mb + 1), 0), (str(mb), mb + 1), (None, mb + 1)):
        with pytest.raises(ph.WireGuardError) as sze:
            ph.check_body_size(cl, obs)
        assert sze.value.status_code == 413
    for cl_big in ("9" * 5000, f" {'9' * 5000} "):
        with pytest.raises(ph.WireGuardError) as bze:
            ph.check_body_size(cl_big, 0)
        assert bze.value.status_code in {400, 413}
    ph.check_body_size(str(mb), mb)
    ph.check_body_size(None, mb)
    for raw in (*_BAD_J.split(), "[" * 10000 + "]" * 10000):
        with pytest.raises(ph.WireGuardError) as pe:
            ph.parse_and_validate_jsonrpc_body(raw.encode(), protocol_version="2025-06-18")
        err = (pe.value.status_code, pe.value.rpc_code, pe.value.message)
        assert (err, "sk-tok-xyz" in str(pe.value)) == ((400, -32700, "Parse error"), False)
    exp_err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
    assert ph.build_jsonrpc_error(-32700, "Parse error", request_id=True) == exp_err
    batch = json.dumps([{"jsonrpc": "2.0", "id": 1, "method": "ping"}]).encode()
    for proto in (None, "", "0", "bad", "2025-03-26-x", "2025-06-18", "2026-07-28"):
        with pytest.raises(ph.WireGuardError) as be:
            ph.parse_and_validate_jsonrpc_body(batch, protocol_version=proto)
        assert (be.value.status_code, be.value.rpc_code) == (400, -32600)
    ok_b = ph.parse_and_validate_jsonrpc_body(batch, protocol_version="2025-03-26")
    assert isinstance(ok_b, list)
    for non_obj in (b"123", b'"hi"', b"true", b"null", b"[]"):
        with pytest.raises(ph.WireGuardError) as re_exc:
            ph.parse_and_validate_jsonrpc_body(non_obj, protocol_version="2025-06-18")
        assert (re_exc.value.status_code, re_exc.value.rpc_code) == (400, -32600)
    assert isinstance(
        ph.parse_and_validate_jsonrpc_body(b'{"id":1}', protocol_version="2026-07-28"), dict
    )


def test_ssrf_guards_and_client(monkeypatch: pytest.MonkeyPatch) -> None:
    for url in _BAD_URLS_INS.split():
        with pytest.raises(ph.SsrfError):
            ph.validate_upstream_url(url, allow_insecure_http=True)
    for url in _BAD_URLS_DEF.split():
        with pytest.raises(ph.SsrfError):
            ph.validate_upstream_url(url)
    for ok in (
        "http://127.0.0.1:8/m",
        "http://[::1]:8/m",
        "http://localhost:8/m",
        "https://ex.com/m",
    ):
        assert ph.validate_upstream_url(ok).host
    assert ph.validate_upstream_url("http://ex.com/m", allow_insecure_http=True).scheme == "http"
    for ip in ("127.0.0.1", "::1", "::ffff:127.0.0.1"):
        with pytest.raises(ph.SsrfError):
            ph.classify_and_validate_ip(ip, allow_loopback=False)
    for ip in _BAD_IPS_PUB.split():
        with pytest.raises(ph.SsrfError):
            ph.classify_and_validate_ip(ip, allow_loopback=True)
        with pytest.raises(ph.SsrfError):
            ph.classify_and_validate_ip(ip, allow_loopback=False)
    assert ph.classify_and_validate_ip(_V4, allow_loopback=False) == _V4
    assert ph.classify_and_validate_ip(_V6, allow_loopback=False) == _V6
    assert ph.classify_and_validate_ip("::ffff:127.0.0.1", allow_loopback=True) == "127.0.0.1"

    def _r(vals: list[str]) -> ph.ResolverFn:
        return lambda _h, _p: vals

    async def _ar(_h: str, _p: int) -> list[str]:
        return [_V4]

    def _boom(_h: str, _p: int) -> list[str]:
        raise OSError("dns")

    u_ex = "https://mcp.example.com:8443/v1"
    for h, lp, fn in (
        ("ex.com", False, _r([])),
        ("ex.com", False, _boom),
        ("localhost", True, _r(["169.254.169.254"])),
        ("localhost", True, _r([_V4])),
        ("ex.com", False, _r(["127.0.0.1"])),
        ("ex.com", False, _r([_V4, "10.0.0.1"])),
    ):
        with pytest.raises(ph.SsrfError):
            ph.resolve_and_pin_host(h, 443, is_literal_loopback=lp, resolver=fn)
    assert ph.resolve_and_pin_host(
        "ex.com", 443, is_literal_loopback=False, resolver=_r([_V4, _V6, _V4])
    ) == (_V4, _V6)
    tgt = ph.validate_upstream_url(u_ex)
    rec, ans = _Rec(set_cookie="sid=secret; Path=/"), iter([[_V4], ["169.254.169.254"]])
    tls_err = httpx2.ConnectError("tls")
    tls_err.__cause__ = ssl.SSLCertVerificationError("bad cert")
    ctx_in = httpx2.ConnectError("inner")
    ctx_in.__context__ = ssl.SSLCertVerificationError("bad cert")
    ctx_in.__cause__ = None
    tls_ctx = httpx2.ConnectError("outer")
    tls_ctx.__cause__ = ctx_in

    async def _fake_gai(_h: str, _p: int, **_kw: object) -> list[object]:
        return [(2, 1, 6, "", (_V4, 8443))]

    async def _send(
        t: ph.UpstreamTarget, u: str, rs: AsyncResolverFn | None, tr: httpx2.AsyncBaseTransport
    ) -> httpx2.Response:
        async with ph.build_ssrf_guarded_client(t, resolver=rs, base_transport=tr) as cl:
            return await cl.post(u, json={})

    async def _run() -> None:
        async with ph.build_ssrf_guarded_client(
            tgt, resolver=lambda _h, _p: next(ans), base_transport=rec
        ) as c:
            assert (c.follow_redirects, c.trust_env) == (False, False)
            assert (await c.post(u_ex, json={"p": 1})).status_code == 200
            for u in (u_ex, "https://evil.example:8443/v1"):
                with pytest.raises(ph.SsrfError):
                    await c.post(u, json={"p": 2})
        cr = _Rec(set_cookie="sid=secret; Path=/")
        async with ph.build_ssrf_guarded_client(tgt, resolver=_ar, base_transport=cr) as cc:
            await cc.post(u_ex, json={})
            await cc.post(u_ex, json={})
        assert "cookie" not in cr.reqs[1].headers
        monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", _fake_gai)
        assert (await _send(tgt, u_ex, None, dg := _Rec())).status_code == 200
        assert dg.reqs[0].url.host == _V4
        lt, st_ok = (
            ph.validate_upstream_url("http://localhost:8080/v1"),
            _StepT([httpx2.ConnectError("refused"), 200]),
        )
        assert (
            await _send(lt, "http://localhost:8080/v1", _r(["::1", "127.0.0.1"]), st_ok)
        ).status_code == 200
        assert st_ok.hosts == ["::1", "127.0.0.1"]
        for err, exc in (
            (tls_err, httpx2.ConnectError),
            (tls_ctx, httpx2.ConnectError),
            (httpx2.ConnectTimeout("to"), httpx2.ConnectTimeout),
        ):
            st_no = _StepT([err, 200])
            with pytest.raises(exc):
                await _send(tgt, u_ex, _r([_V4, _V6]), st_no)
            assert st_no.hosts == [_V4]
        for tu, exp_sni in (
            ("https://e.com./", "e.com"),
            ("https://mcp.example.com.:8443/v1", "mcp.example.com"),
        ):
            tr_dot = _Rec()
            assert (
                await _send(ph.validate_upstream_url(tu), tu, _r([_V4]), tr_dot)
            ).status_code == 200
            dot_sni = tr_dot.reqs[0].extensions["sni_hostname"]
            assert (isinstance(dot_sni, str), dot_sni) == (True, exp_sni)
        assert (
            await _send(tgt, u_ex, _r([_V4, _V6]), st_500 := _StepT([500, 200]))
        ).status_code == 500
        assert st_500.hosts == [_V4]
        for iu in (
            "https://m\u00fcnchen.example:8443/v1",
            "https://xn--mnchen-3ya.example:8443/v1",
        ):
            await _send(ph.validate_upstream_url(iu), iu, _r([_V4]), ir_t := _Rec())
            ir = ir_t.reqs[0]
            assert (ir.url.host, ir.headers["host"], ir.extensions["sni_hostname"]) == (
                _V4,
                "xn--mnchen-3ya.example:8443",
                "xn--mnchen-3ya.example",
            )
        await _send(tgt, u_ex, _r([_V6]), v6 := _Rec())
        assert f"[{_V6}]" in str(v6.reqs[0].url)

    asyncio.run(_run())
    r0 = rec.reqs[0]
    assert (len(rec.reqs), r0.url.host, r0.headers["host"]) == (1, _V4, "mcp.example.com:8443")
    sni = r0.extensions["sni_hostname"]
    assert (isinstance(sni, str), sni) == (True, "mcp.example.com")
    monkeypatch.setitem(sys.modules, "httpx", types.ModuleType("httpx"))
    mro_rec = _Rec()
    assert ph.build_ssrf_guarded_client(tgt, resolver=_r([_V4]), base_transport=mro_rec)
    for n in [m for m in sys.modules if m.split(".", 1)[0] in {"httpx", "httpx2"}]:
        monkeypatch.delitem(sys.modules, n, raising=False)
    monkeypatch.setattr(sys, "meta_path", [_BlockHttp(), *sys.meta_path])
    with pytest.raises(ImportError, match=r"tiergate\[http\]"):
        ph.build_ssrf_guarded_client(tgt)


def test_sessions_headers_and_isolated_import() -> None:
    for bad_ttl in (True, False, 0.0, -1.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="ttl_seconds"):
            ph.SessionStore(ttl_seconds=bad_ttl)
    for bad_max in (True, False, 0, -1, cast(int, float("nan"))):
        with pytest.raises(ValueError, match="max_sessions"):
            ph.SessionStore(max_sessions=bad_max)
    now = [1000.0]
    st = ph.SessionStore(ttl_seconds=60.0, max_sessions=2, clock=lambda: now[0])
    s1, s2 = st.create("up-1", "2026-07-28"), st.create(None, "2025-06-18")
    assert (len(s1.proxy_session_id) >= 32, s2.upstream_session_id) == (True, None)
    assert (st.get("short"), st.get("bad!")) == (None, None)
    with pytest.raises(ph.SessionCapacityError):
        st.create("up-3", "2026-07-28")
    assert (st.get(s1.proxy_session_id) is not None, st.get(s2.proxy_session_id) is not None) == (
        True,
        True,
    )
    now[0] = 1061.0
    s3 = st.create("up-3", "2026-07-28")
    assert (st.get(s1.proxy_session_id), st.get(s3.proxy_session_id) is not None) == (None, True)
    now[0] = 1000.0
    assert st.get(s3.proxy_session_id) is None
    s4 = st.create("up-4", "2026-07-28")
    assert (rm := st.delete(s4.proxy_session_id)) is not None
    assert (rm.upstream_session_id, st.delete(s4.proxy_session_id)) == ("up-4", None)
    tok, kv = "tok-super-fake-val-999", "k-fake-123"
    env = {"BEARER": tok, "API_KEY": kv, "BAD": "line1\r\nEvil: 1"}
    cfg = ph.UpstreamAuthConfig.from_env(
        bearer_env="BEARER",
        header_envs={"X-Api-Key": "API_KEY"},
        forward_headers=("X-Tenant-Id",),
        environ=env,
    )
    assert (tok in repr(cfg), kv in repr(cfg)) == (False, False)
    for b_e, h_e, fwd in (
        ("MISS", {}, ()),
        (None, {"X-B\r\n": "API_KEY"}, ()),
        (None, {"X-B": "BAD"}, ()),
        (None, {"Authorization": "API_KEY"}, ()),
        (None, {"Accept-Encoding": "API_KEY"}, ()),
        (None, {"X-A": "API_KEY", "x-a": "API_KEY"}, ()),
        (None, {}, ("cookie",)),
        (None, {}, ("host",)),
        (None, {}, ("accept-encoding",)),
        (None, {"X-Api-Key": "API_KEY"}, ("x-api-key",)),
    ):
        with pytest.raises(ValueError, match=r"env|header|Header|Missing") as ve:
            ph.UpstreamAuthConfig.from_env(
                bearer_env=b_e, header_envs=h_e, forward_headers=fwd, environ=env
            )
        assert ("line1" in str(ve.value), kv in str(ve.value)) == (False, False)
    with pytest.raises(ValueError, match=r"env") as bve:
        ph.UpstreamAuthConfig.from_env(bearer_env="ghp_FakeToken123", environ={})
    assert ("ghp_FakeToken123" not in str(bve.value), "bearer" in str(bve.value).lower()) == (
        True,
        True,
    )
    with pytest.raises(ValueError, match=r"env") as hve:
        ph.UpstreamAuthConfig.from_env(
            header_envs={"X-Api-Key": "ghp_FakeHeaderTok456"}, environ={}
        )
    assert ("ghp_FakeHeaderTok456" not in str(hve.value), "upstream header" in str(hve.value)) == (
        True,
        True,
    )
    for h_e, fwd in (
        ({"sk_live_secret123": "X_API_KEY"}, ()),
        ({"X-Key: sk_live_secret123": "API_KEY"}, ()),
        ({}, ("X-Api-Key=sk_live_secret123",)),
    ):
        with pytest.raises(ValueError, match=r"env|header") as n3e:
            ph.UpstreamAuthConfig.from_env(header_envs=h_e, forward_headers=fwd, environ=env)
        assert "sk_live_secret123" not in str(n3e.value)
    with pytest.raises(ValueError, match=r"header") as cve:
        ph.UpstreamAuthConfig.from_env(
            bearer_env="ghp_FakeCrLfTok789", environ={"ghp_FakeCrLfTok789": "bad\r\nval"}
        )
    assert ("ghp_FakeCrLfTok789" not in str(cve.value), "bad" not in str(cve.value)) == (
        True,
        True,
    )
    assert {"connection", "authorization", "trailers", "accept-encoding"} <= ph.FORBIDDEN_HEADERS
    hdrs = [
        ("Authorization", "Bearer d"),
        ("Cookie", "a=1"),
        ("Proxy-Authorization", "Basic x"),
        ("Connection", "X-Hop"),
        ("X-Hop", "no"),
        ("X-Tenant-Id", "t-42"),
        ("X-Drop", "no"),
    ]
    out = ph.build_upstream_headers(
        hdrs, cfg, upstream_session_id="up-s", protocol_version="2026-07-28"
    )
    exp = {"authorization": f"Bearer {tok}", "x-api-key": kv, "x-tenant-id": "t-42"}
    assert out == {**exp, "mcp-session-id": "up-s", "mcp-protocol-version": "2026-07-28"}
    nom_out = ph.build_upstream_headers([("Connection", "X-Tenant-Id"), ("X-Tenant-Id", "1")], cfg)
    assert "x-tenant-id" not in nom_out
    red, txt = ph.HeaderRedactor.from_config(cfg), f"e {tok} {kv}"
    sc = red.redact_text(txt)
    assert (tok in sc, kv in sc) == (False, False)
    sm = red.redact_mapping({"authorization": f"Bearer {tok}", "x-tenant-id": "r", "n": {"k": kv}})
    d = json.dumps(sm)
    assert (sm["authorization"], sm["x-tenant-id"], tok in d, kv in d) == (
        "[REDACTED]",
        "[REDACTED]",
        False,
        False,
    )
    c = (
        "import sys,tiergate,tiergate.proxy_http;b=[m for m in ('starlette','uvicorn','httpx',"
        "'mcp','yaml','opentelemetry','google.adk') if m in sys.modules];assert not b,b;print('ok')"
    )
    p = subprocess.run([sys.executable, "-I", "-c", c], capture_output=True, text=True, check=False)  # noqa: S603
    assert (p.returncode, p.stdout.strip()) == (0, "ok")
