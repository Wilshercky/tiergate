"""Incremental SSE parser, Response Quarantine, and tools/list filtering (ADR-0010)."""

from __future__ import annotations

import codecs
import hmac
import json
import math
from collections.abc import Callable, Mapping
from typing import Any, cast

from tiergate.context import ExternalToolOutput, quarantine_tool_output
from tiergate.guard import PolicyBundle
from tiergate.models import PolicyGateVerdict
from tiergate.policy_tools import compute_tool_schema_sha256

from .wire import MAX_BODY_BYTES

type _Ev = tuple[str | None, str | None, dict[str, Any]]
_DENY = PolicyGateVerdict.DENY


class SseError(ValueError):
    """Fail-closed error on malformed, oversized, or invalid SSE streams."""


def _fin(raw: str) -> float:
    if not math.isfinite(val := float(raw)):
        raise ValueError("Non-finite JSON number rejected")
    return val


def parse_strict_json(raw: str) -> object:
    """Parse JSON while rejecting NaN, Infinity, and -Infinity constants."""
    return json.loads(raw, parse_constant=_fin, parse_float=_fin)


def hash_tool_schema_match(tool: Mapping[str, Any], expected: str) -> str | None:
    """Return None on matching inputSchema sha256, else schema_drift or unhashable_schema."""
    raw = tool.get("inputSchema")
    raw = tool["input_schema"] if raw is None and "input_schema" in tool else raw
    try:
        actual = compute_tool_schema_sha256(raw)
    except (ValueError, TypeError, RecursionError):
        return "unhashable_schema"
    return None if hmac.compare_digest(actual, expected) else "schema_drift"


def filter_tools_list_payload(
    payload: Mapping[str, Any],
    bundle: PolicyBundle,
    *,
    enforce_schema_hashes: bool = True,
    on_pin_error: Callable[[str, str], None] | None = None,
) -> dict[str, Any]:
    """Filter deny/undeclared tools and drifted, unhashable, or duplicate pinned tools."""
    env = isinstance(payload.get("result"), Mapping)
    res = cast(Mapping[str, Any], payload["result"] if env else payload)
    if not isinstance(raw := res.get("tools"), list):
        raise SseError("tools/list result missing list 'tools'")
    items, rules, sh = cast(list[object], raw), bundle.tools.rules, bundle.tool_schema_hashes
    pins = (
        {k: v for k, v in sh.items() if rules[k].verdict != _DENY} if enforce_schema_hashes else {}
    )
    cnt: dict[str, int] = {}
    for e in items:
        if (
            isinstance(e, Mapping)
            and isinstance(n := cast(Mapping[str, Any], e).get("name"), str)
            and n in pins
        ):
            cnt[n] = cnt.get(n, 0) + 1
    kept, seen = list[object](), set[str]()
    for e in items:
        if not isinstance(e, Mapping):
            continue
        it = cast(Mapping[str, Any], e)
        n = it.get("name")
        if not isinstance(n, str) or (rl := rules.get(n)) is None or rl.verdict is _DENY:
            continue
        if n in pins:
            err = "duplicate_tool_name" if cnt[n] > 1 else hash_tool_schema_match(it, pins[n])
            if err is not None:
                if on_pin_error and (err != "duplicate_tool_name" or n not in seen):
                    seen.add(n)
                    on_pin_error(n, err)
                continue
        kept.append(it)
    nr = {**res, "tools": kept}
    return {**payload, "result": nr} if env else nr


def _qt(nm: str, txt: str, sigs: set[str]) -> str:
    q = quarantine_tool_output(ExternalToolOutput(tool_name=nm, output_text=txt))
    sigs.update(q.injection_signals)
    return q.wrapped_text


def _qb(blk: object, nm: str, sigs: set[str]) -> object:
    if not isinstance(blk, Mapping):
        return blk
    bm = cast(Mapping[str, Any], blk)
    if bm.get("type") == "text" and isinstance(tx := bm.get("text"), str):
        return {**bm, "text": _qt(nm, tx, sigs)}
    if bm.get("type") == "resource" and isinstance(ro := bm.get("resource"), Mapping):
        rm = cast(Mapping[str, Any], ro)
        if isinstance(tx := rm.get("text"), str):
            return {**bm, "resource": {**rm, "text": _qt(nm, tx, sigs)}}
    return bm


def quarantine_jsonrpc_result(
    msg: Mapping[str, Any], *, method: str, target_name: str
) -> tuple[dict[str, Any], tuple[str, ...]]:
    """Apply Response Quarantine to tools/call, resources/read, or prompts/get result frames."""
    if not isinstance(raw := msg.get("result"), Mapping):
        return dict(msg), ()
    res, sigs, t = dict(cast(Mapping[str, Any], raw)), set[str](), target_name
    if method == "tools/call" and isinstance(c := res.get("content"), list):
        res["content"] = [_qb(x, t, sigs) for x in cast(list[object], c)]
    elif method == "resources/read" and isinstance(cs := res.get("contents"), list):
        res["contents"] = [
            {**em, "text": _qt(t, tx, sigs)}
            if isinstance(e, Mapping)
            and isinstance(tx := (em := cast(Mapping[str, Any], e)).get("text"), str)
            else e
            for e in cast(list[object], cs)
        ]
    elif method == "prompts/get":
        if isinstance(d := res.get("description"), str):
            res["description"] = _qt(t, d, sigs)
        if isinstance(ms := res.get("messages"), list):
            om: list[object] = []
            for e in cast(list[object], ms):
                if isinstance(e, Mapping):
                    mm = dict(cast(Mapping[str, Any], e))
                    cnt = mm.get("content")
                    if isinstance(cnt, list):
                        mm["content"] = [_qb(x, t, sigs) for x in cast(list[object], cnt)]
                    elif isinstance(cnt, Mapping):
                        mm["content"] = _qb(cast(Mapping[str, Any], cnt), t, sigs)
                    om.append(cast(object, mm))
                else:
                    om.append(e)
            res["messages"] = om
    return {**msg, "result": res}, tuple(sorted(sigs))


class SseEventParser:
    """Incremental UTF-8 SSE parser with per-event and buffered byte caps."""

    def __init__(self, max_bytes: int = MAX_BODY_BYTES) -> None:
        self._max, self._dec = max_bytes, codecs.getincrementaldecoder("utf-8")(errors="strict")
        self._buf, self._data, self._cr, self._bom, self._sz = "", list[str](), False, True, 0
        self._ev: str | None = None
        self._id: str | None = None

    def _line(self, line: str) -> _Ev | None:
        self._sz += len(line.encode("utf-8")) + 1
        if self._sz > self._max:
            raise SseError("SSE event exceeds maximum size")
        if not line:
            ev, eid, ds = self._ev, self._id, self._data
            self._ev, self._id, self._data, self._sz = None, None, [], 0
            if not ds:
                return None
            try:
                obj = parse_strict_json("\n".join(ds))
            except (json.JSONDecodeError, RecursionError, ValueError):
                raise SseError("Invalid JSON-RPC SSE payload") from None
            if not isinstance(obj, dict):
                raise SseError("SSE JSON-RPC payload must be an object")
            return ev, eid, cast(dict[str, Any], obj)
        if not line.startswith(":"):
            fld, sep, val = line.partition(":")
            val = val[1:] if (sep and val.startswith(" ")) else val
            if fld == "data":
                self._data.append(val)
            elif fld == "event":
                self._ev = val
            elif fld == "id" and "\x00" not in val:
                self._id = val
        return None

    def feed(self, chunk: bytes) -> list[_Ev]:
        """Feed raw bytes and return completed (event, id, json_obj) tuples immediately."""
        if not chunk:
            return []
        if len(chunk) > self._max and b"\n" not in chunk and b"\r" not in chunk:
            raise SseError("SSE buffer exceeds maximum size")
        try:
            txt = self._dec.decode(chunk, final=False)
        except UnicodeDecodeError:
            raise SseError("Malformed UTF-8 in SSE stream") from None
        if not txt:
            return []
        txt = txt[1:] if (self._cr and txt.startswith("\n")) else txt
        self._cr = txt.endswith("\r")
        if self._bom:
            self._bom, txt = False, txt.removeprefix("\ufeff")
        if not txt:
            return []
        lines = (self._buf + txt.replace("\r\n", "\n").replace("\r", "\n")).split("\n")
        self._buf = lines.pop()
        out = [ev for ln in lines if (ev := self._line(ln)) is not None]
        if self._sz + len(self._buf.encode("utf-8")) > self._max:
            raise SseError("SSE buffer exceeds maximum size")
        return out

    def finish(self) -> None:
        """Finalize UTF-8 decoding and fail closed on truncated events."""
        try:
            tail = self._dec.decode(b"", final=True)
        except UnicodeDecodeError:
            raise SseError("Malformed trailing UTF-8 in SSE stream") from None
        if tail or self._buf or self._data:
            raise SseError("Truncated SSE event stream")


def format_sse_event(
    payload: Mapping[str, Any], *, event: str | None = None, event_id: str | None = None
) -> bytes:
    """Serialize one JSON-RPC mapping as a single SSE event frame."""
    ls = ["id: " + event_id.replace("\r", "").replace("\n", "")] if event_id is not None else []
    if event is not None:
        ls.append("event: " + event.replace("\r", "").replace("\n", ""))
    ls.append("data: " + json.dumps(payload, separators=(",", ":"), ensure_ascii=False))
    return ("\n".join(ls) + "\n\n").encode("utf-8")
