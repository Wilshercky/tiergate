"""Live paginated HTTP tools/list schema_sha256 verifier (ADR-0010, Slice 2b)."""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import timedelta
from typing import Any, cast

from . import headers as hd
from . import sessions as se
from . import sse
from . import wire as wr

MAX_PIN_PAGES = 64
type _H = Sequence[tuple[str, str]]
type _VerifierFn = Callable[[str, str, _H, se.SessionRecord], Awaitable[str | None]]


def validate_positive_timeout(value: float, label: str = "verify_timeout_seconds") -> float:
    """Validate positive finite timeout without timedelta microsecond overflow."""
    try:
        ok = type(value) in (int, float) and math.isfinite(value) and value > 0.0
        us = round(float(value) * 1_000_000) if ok else 0
        _ = timedelta(microseconds=us)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} out of range") from exc
    if not ok or us < 1:
        raise ValueError(f"{label} must be a positive finite number")
    return float(value)


def is_timeout_exc(exc: BaseException) -> bool:
    """Return True for stdlib TimeoutError or httpx/httpx2 TimeoutException."""
    return isinstance(exc, TimeoutError) or any(
        cls.__name__ == "TimeoutException" for cls in type(exc).__mro__
    )


def _check_pin_frame(obj: dict[str, Any], rid: str) -> bool:
    if not any(k in obj for k in ("method", "result", "error")):
        raise sse.SseError("Invalid JSON-RPC frame")
    if "method" in obj:
        if any(k in obj for k in ("id", "result", "error")):
            raise sse.SseError("Server-initiated JSON-RPC request rejected")
        return False
    if "result" in obj and "error" in obj:
        raise sse.SseError("Ambiguous JSON-RPC response frame")
    if "id" not in obj or type(obj.get("id")) is not str or obj.get("id") != rid:
        raise sse.SseError("Upstream JSON-RPC response id mismatch")
    return True


async def _read_page(resp: Any, rid: str, max_bytes: int) -> dict[str, Any]:
    if resp.status_code != 200:
        raise sse.SseError("Unexpected upstream status")
    ct = str(resp.headers.get("content-type", "")).split(";", 1)[0].strip().lower()
    if ct == "text/event-stream":
        psr, total, out = (
            sse.SseEventParser(max_bytes=max_bytes),
            0,
            cast(dict[str, Any] | None, None),
        )
        async for ch in resp.aiter_bytes():
            total += len(ch)
            if total > max_bytes:
                raise sse.SseError("Upstream SSE exceeds maximum size")
            for _, _, obj in psr.feed(ch):
                if obj is None or not _check_pin_frame(obj, rid):
                    continue
                if out is not None:
                    raise sse.SseError("Duplicate SSE JSON-RPC response")
                out = obj
        psr.finish()
        if out is None:
            raise sse.SseError("Missing SSE JSON-RPC response")
        return out
    if ct != "application/json":
        raise sse.SseError("Unsupported upstream content-type")
    buf = bytearray()
    async for ch in resp.aiter_bytes():
        if len(buf) + len(ch) > max_bytes:
            raise sse.SseError("Upstream JSON exceeds maximum size")
        buf.extend(ch)
    parsed = sse.parse_strict_json(bytes(buf).decode("utf-8"))
    if not isinstance(parsed, dict):
        raise sse.SseError("Upstream JSON-RPC must be an object")
    obj = cast(dict[str, Any], parsed)
    if not _check_pin_frame(obj, rid):
        raise sse.SseError("Missing JSON-RPC response frame")
    return obj


async def verify_http_tool_schema(
    client: Any,
    upstream_url: str,
    auth_config: hd.UpstreamAuthConfig,
    tool_name: str,
    expected_sha256: str,
    downstream_headers: _H,
    session: se.SessionRecord,
    *,
    max_body_bytes: int = wr.MAX_BODY_BYTES,
    verify_timeout_seconds: float = 10.0,
) -> str | None:
    """Verify tool_name matches expected_sha256 across paginated HTTP tools/list."""
    timeout_s = validate_positive_timeout(verify_timeout_seconds)
    if type(max_body_bytes) is not int or max_body_bytes < 1:
        raise ValueError("max_body_bytes must be a positive integer")
    hdrs = {
        **hd.build_upstream_headers(
            downstream_headers,
            auth_config,
            upstream_session_id=session.upstream_session_id,
            protocol_version=session.protocol_version,
        ),
        "content-type": "application/json",
        "accept": "application/json, text/event-stream",
        "accept-encoding": "identity",
    }
    hits, seen, cursor, exhausted = (
        list[Mapping[str, Any]](),
        set[str](),
        cast(str | None, None),
        False,
    )
    try:
        async with asyncio.timeout(timeout_s):
            for page in range(MAX_PIN_PAGES):
                rid = f"tg-pin-{page}"
                body: dict[str, Any] = {"jsonrpc": "2.0", "id": rid, "method": "tools/list"}
                if cursor is not None:
                    body["params"] = {"cursor": cursor}
                raw_req = json.dumps(body, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
                async with client.stream(
                    "POST", upstream_url, content=raw_req, headers=hdrs
                ) as resp:
                    frame = await _read_page(resp, rid, max_body_bytes)
                if "error" in frame or not isinstance(res := frame.get("result"), Mapping):
                    return "upstream_error"
                rm = cast(Mapping[str, Any], res)
                if not isinstance(raw_tools := rm.get("tools"), list):
                    return "upstream_error"
                for item in cast(list[object], raw_tools):
                    if not isinstance(item, Mapping):
                        return "upstream_error"
                    im = cast(Mapping[str, Any], item)
                    if im.get("name") == tool_name:
                        hits.append(im)
                        if len(hits) > 1:
                            return "duplicate_tool_name"
                nxt = rm.get("nextCursor")
                if nxt is None or nxt == "":
                    exhausted = True
                    break
                if not isinstance(nxt, str) or nxt in seen:
                    return "pagination_error"
                seen.add(nxt)
                cursor = nxt
    except asyncio.CancelledError:
        raise
    except TimeoutError:
        return "upstream_timeout"
    except Exception as exc:
        return "upstream_timeout" if is_timeout_exc(exc) else "upstream_error"
    if not exhausted:
        return "pagination_error"
    return "missing_tool" if not hits else sse.hash_tool_schema_match(hits[0], expected_sha256)


def build_http_schema_verifier(
    client: Any,
    upstream_url: str,
    auth_config: hd.UpstreamAuthConfig,
    *,
    max_body_bytes: int = wr.MAX_BODY_BYTES,
    verify_timeout_seconds: float = 10.0,
) -> _VerifierFn:
    """Bind a reusable live paginated HTTP tools/list schema_sha256 verifier."""
    timeout_s = validate_positive_timeout(verify_timeout_seconds)
    if type(max_body_bytes) is not int or max_body_bytes < 1:
        raise ValueError("max_body_bytes must be a positive integer")

    async def _verify(
        tool_name: str, expected_sha256: str, hs: _H, session: se.SessionRecord
    ) -> str | None:
        return await verify_http_tool_schema(
            client,
            upstream_url,
            auth_config,
            tool_name,
            expected_sha256,
            hs,
            session,
            max_body_bytes=max_body_bytes,
            verify_timeout_seconds=timeout_s,
        )

    return _verify
