"""Incremental SSE parser, Response Quarantine, and list filtering (ADR-0010)."""

from __future__ import annotations

import codecs
import hmac
import json
import math
from collections.abc import Callable, Mapping
from typing import Any, cast
from urllib.parse import unquote

from tiergate.context import ExternalToolOutput, quarantine_tool_output
from tiergate.guard import PolicyBundle
from tiergate.guard.surfaces import ResourcePolicy, canonicalize_uri, evaluate_resource
from tiergate.models import PolicyGateVerdict, PolicyReasonCode, canonical_json_dumps
from tiergate.policy_tools import compute_tool_schema_sha256

from .wire import MAX_BODY_BYTES

type _Ev = tuple[str | None, str | None, dict[str, Any] | None]
_DENY, _RC = PolicyGateVerdict.DENY, PolicyReasonCode
_BD = {
    "prompt_injection_detected": "Untrusted response content blocked by quarantine",
    "binary_media_blocked": "Binary media content blocked by quarantine",
    "unsupported_content_type": "Unsupported content block rejected by quarantine",
    "structured_invalid": "Invalid structuredContent rejected by quarantine",
    "structured_depth_exceeded": "structuredContent depth limit exceeded",
    "structured_leaves_exceeded": "structuredContent leaf limit exceeded",
    "ambiguous_structured_content": "Ambiguous structuredContent keys rejected",
    "unrecognized_result_shape": "Unrecognized upstream response shape rejected",
    "input_required_rejected": "Unexpected upstream input_required result rejected",
}
_TK = ("content", "isError", "is_error", "structuredContent", "structured_content")
BLOCK_RC = {
    "prompt_injection_detected": _RC.PROMPT_INJECTION_DETECTED,
    "input_required_rejected": _RC.INTERNAL_ERROR,
}
_IR_KEYS = frozenset({"inputRequests", "input_requests", "requestState", "request_state"})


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
    raw = tool.get("inputSchema") if "inputSchema" in tool else tool.get("input_schema")
    if not isinstance(raw, Mapping):
        return "unhashable_schema"
    try:
        actual = compute_tool_schema_sha256(cast(object, raw))
    except (ValueError, TypeError, RecursionError):
        return "unhashable_schema"
    return None if hmac.compare_digest(actual, expected) else "schema_drift"


def allow_resource_uri(uri: object, rp: ResourcePolicy | None, *, template: bool = False) -> bool:
    """Return True only if uri (or template prefix) is permitted by ResourcePolicy."""
    if rp is None or not isinstance(uri, str):
        return False
    if template and "{" in uri:
        if not rp.allow_templates:
            return False
        try:
            canon, _ = canonicalize_uri(uri.split("{", 1)[0], is_prefix=True)
        except ValueError:
            return False
        return evaluate_resource(canon, rp).verdict == "allow"
    return evaluate_resource(uri, rp).verdict == "allow"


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
    items, rules = cast(list[object], raw), bundle.tools.rules
    pins = (
        {k: v for k, v in bundle.tool_schema_hashes.items() if rules[k].verdict != _DENY}
        if enforce_schema_hashes
        else {}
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


def filter_surface_list_payload(
    payload: Mapping[str, Any], bundle: PolicyBundle, *, method: str
) -> dict[str, Any]:
    """Filter resources/list, resources/templates/list, and prompts/list preserving nextCursor."""
    res = cast(Mapping[str, Any], payload["result"])
    if method == "resources/list":
        key = "resources"
    elif method == "resources/templates/list":
        key = "resourceTemplates" if "resourceTemplates" in res else "resource_templates"
    else:
        key = "prompts"
    if not isinstance(raw := res.get(key), list):
        raise SseError(f"{method} missing list")

    def _keep(x: Mapping[str, Any]) -> bool:
        if method == "resources/list":
            return allow_resource_uri(x.get("uri"), bundle.resources)
        if method == "resources/templates/list":
            return allow_resource_uri(
                x.get("uriTemplate", x.get("uri_template")), bundle.resources, template=True
            )
        pp = bundle.prompts
        return (
            pp is not None
            and isinstance(n := x.get("name"), str)
            and (rl := pp.rules.get(n)) is not None
            and rl.verdict == "allow"
        )

    kept: list[object] = [
        it
        for it in cast(list[object], raw)
        if isinstance(it, Mapping) and _keep(cast(Mapping[str, Any], it))
    ]
    return {**payload, "result": {**res, key: kept}}


def _qt(nm: str, txt: str, sigs: set[str]) -> str:
    q = quarantine_tool_output(ExternalToolOutput(tool_name=nm, output_text=txt))
    sigs.update(q.injection_signals)
    return q.wrapped_text


def _tainted(val: object, nm: str, sigs: set[str] | None = None) -> bool:
    if not isinstance(val, str) or not val:
        return False
    for c in (val, unquote(val)):
        q = quarantine_tool_output(ExternalToolOutput(tool_name=nm, output_text=c))
        if q.is_tainted:
            if sigs is not None:
                sigs.update(q.injection_signals)
            return True
    return False


def _qres(ro: object, nm: str, sigs: set[str]) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(ro, Mapping):
        return None, "unsupported_content_type"
    rm = cast(Mapping[str, Any], ro)
    if rm.get("blob") is not None:
        return None, "binary_media_blocked"
    out: dict[str, Any] = {}
    for k in ("uri", "mimeType", "mime_type"):
        if (v := rm.get(k)) is not None:
            if not isinstance(v, str):
                return None, "unrecognized_result_shape"
            if _tainted(v, nm, sigs):
                return None, "prompt_injection_detected"
            out[k] = v
    if not isinstance(tx := rm.get("text"), str):
        return None, "unsupported_content_type"
    out["text"] = _qt(nm, tx, sigs)
    return out, None


def _scan_struct(
    v: Any, nm: str, sigs: set[str], d: int, lv: list[int], seen: set[int]
) -> str | None:
    if d > 16:
        return "structured_depth_exceeded"
    if (
        v is None
        or isinstance(v, (bool, int, float, str))
        or (isinstance(v, (Mapping, list)) and not v)
    ):
        if isinstance(v, float) and not math.isfinite(v):
            return "structured_invalid"
        lv[0] += 1
        if lv[0] > 256:
            return "structured_leaves_exceeded"
        if isinstance(v, str) and _tainted(v, nm, sigs):
            return "prompt_injection_detected"
        return None
    if not isinstance(v, (Mapping, list)) or (vid := id(cast(object, v))) in seen:
        return "structured_invalid"
    seen.add(vid)
    try:
        if isinstance(v, list):
            for x in cast(list[object], v):
                if (err := _scan_struct(x, nm, sigs, d + 1, lv, seen)) is not None:
                    return err
            return None
        for k, x in cast(Mapping[object, Any], v).items():
            if not isinstance(k, str):
                return "structured_invalid"
            if _tainted(k, nm, sigs):
                return "prompt_injection_detected"
            if (err := _scan_struct(x, nm, sigs, d + 1, lv, seen)) is not None:
                return err
        return None
    finally:
        seen.remove(vid)


def _qall(
    items: list[object], fn: Callable[[object], tuple[object, str | None]]
) -> tuple[list[object] | None, str | None]:
    out: list[object] = []
    for x in items:
        qv, err = fn(x)
        if err is not None:
            return None, err
        out.append(qv)
    return out, None


def _qb(blk: object, nm: str, sigs: set[str]) -> tuple[object, str | None]:
    if not isinstance(blk, Mapping):
        return None, "unsupported_content_type"
    bm = cast(Mapping[str, Any], blk)
    bt = bm.get("type")
    if bt == "text" and isinstance(tx := bm.get("text"), str):
        return {"type": "text", "text": _qt(nm, tx, sigs)}, None
    if bt == "resource":
        qr, err = _qres(bm.get("resource"), nm, sigs)
        return ({"type": "resource", "resource": qr}, None) if err is None else (None, err)
    return None, "binary_media_blocked" if bt in ("image", "audio") else "unsupported_content_type"


def is_input_required_result(res: object) -> bool:
    """Return True if a tools/call result carries MCP input_required fields."""
    if not isinstance(res, Mapping):
        return False
    rm = cast(Mapping[str, Any], res)
    return "input_required" in (rm.get("resultType"), rm.get("result_type")) or any(
        k in rm for k in _IR_KEYS
    )


def reject_input_required(
    msg: Mapping[str, Any], target_name: str
) -> tuple[dict[str, Any], tuple[str, ...]]:
    """Build a fail-closed post-execution block for upstream input_required results."""
    return _blocked_post(msg, target_name, "input_required_rejected", set(), tool=True)


def _blocked_post(
    msg: Mapping[str, Any], nm: str, sig: str, sigs: set[str], *, tool: bool
) -> tuple[dict[str, Any], tuple[str, ...]]:
    sigs.add(sig)
    all_s, rid = tuple(sorted(sigs)), msg.get("id")
    if not tool:
        return {
            "jsonrpc": "2.0",
            "id": rid,
            "error": {"code": -32603, "message": "Response withheld by policy"},
        }, all_s
    rc = BLOCK_RC.get(sig, _RC.SCHEMA_VIOLATION)
    pl: dict[str, Any] = {
        "tiergate_response_blocked": True,
        "upstream_executed": True,
        "tool_name": nm,
        "reason_code": rc.value,
        "taint_signals": list(all_s),
        "detail": _BD.get(sig, "Response blocked by quarantine"),
    }
    res = {"content": [{"type": "text", "text": canonical_json_dumps(pl)}], "isError": True}
    return {"jsonrpc": "2.0", "id": rid, "result": res}, all_s


def _res_env(msg: Mapping[str, Any], res: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", **({"id": msg["id"]} if "id" in msg else {}), "result": res}


def quarantine_jsonrpc_result(
    msg: Mapping[str, Any], *, method: str, target_name: str
) -> tuple[dict[str, Any], tuple[str, ...]]:
    """Apply fail-closed Response Quarantine to tools/call, resources/read, or prompts/get."""
    if "result" not in msg or method not in ("tools/call", "resources/read", "prompts/get"):
        return dict(msg), ()
    if not isinstance(raw := msg.get("result"), Mapping):
        sig = "unrecognized_result_shape"
        return _blocked_post(msg, target_name, sig, set(), tool=method == "tools/call")
    res, sigs, t = cast(Mapping[str, Any], raw), set[str](), target_name
    if method == "tools/call":
        if is_input_required_result(res):
            return reject_input_required(msg, t)
        if any(ek in res and not isinstance(res[ek], bool) for ek in ("isError", "is_error")):
            return _blocked_post(msg, t, "unrecognized_result_shape", sigs, tool=True)
        if not isinstance(c := res.get("content"), list):
            return _blocked_post(msg, t, "unrecognized_result_shape", sigs, tool=True)
        oc, err = _qall(cast(list[object], c), lambda x: _qb(x, t, sigs))
        if err is not None:
            return _blocked_post(msg, t, err, sigs, tool=True)
        if "structuredContent" in res and "structured_content" in res:
            return _blocked_post(msg, t, "ambiguous_structured_content", sigs, tool=True)
        for sk in ("structuredContent", "structured_content"):
            if res.get(sk) is not None and (err := _scan_struct(res[sk], t, sigs, 0, [0], set())):
                return _blocked_post(msg, t, err, sigs, tool=True)
        out_t: dict[str, Any] = {k: v for k, v in res.items() if k in _TK}
        out_t["content"] = oc
        return _res_env(msg, out_t), tuple(sorted(sigs))
    if method == "resources/read":
        if not isinstance(cs := res.get("contents"), list):
            return _blocked_post(msg, t, "unsupported_content_type", sigs, tool=False)
        out_r, err = _qall(cast(list[object], cs), lambda e: _qres(e, t, sigs))
        if err is not None:
            return _blocked_post(msg, t, err, sigs, tool=False)
        return _res_env(msg, {"contents": out_r}), tuple(sorted(sigs))
    out_p: dict[str, Any] = {}
    if (d := res.get("description")) is not None:
        if not isinstance(d, str):
            return _blocked_post(msg, t, "unsupported_content_type", sigs, tool=False)
        out_p["description"] = _qt(t, d, sigs)
    if not isinstance(ms := res.get("messages"), list):
        return _blocked_post(msg, t, "unsupported_content_type", sigs, tool=False)
    om: list[object] = []
    for e in cast(list[object], ms):
        if not isinstance(e, Mapping):
            return _blocked_post(msg, t, "unsupported_content_type", sigs, tool=False)
        mm = cast(Mapping[str, Any], e)
        if not isinstance(role := mm.get("role"), str) or role not in ("user", "assistant"):
            return _blocked_post(msg, t, "unrecognized_result_shape", sigs, tool=False)
        cnt = mm.get("content")
        if isinstance(cnt, list):
            oc, err = _qall(cast(list[object], cnt), lambda x: _qb(x, t, sigs))
        elif isinstance(cnt, Mapping):
            oc, err = _qb(cast(Mapping[str, Any], cnt), t, sigs)
        else:
            return _blocked_post(msg, t, "unsupported_content_type", sigs, tool=False)
        if err is not None:
            return _blocked_post(msg, t, err, sigs, tool=False)
        om.append({"role": role, "content": oc})
    out_p["messages"] = om
    return _res_env(msg, out_p), tuple(sorted(sigs))


class SseEventParser:
    """O(N) incremental UTF-8 SSE parser with per-event and buffered byte caps."""

    def __init__(self, max_bytes: int = MAX_BODY_BYTES) -> None:
        self._max, self._dec = max_bytes, codecs.getincrementaldecoder("utf-8")(errors="strict")
        self._parts, self._pbytes, self._data = list[str](), 0, list[str]()
        self._cr, self._bom, self._sz = False, True, 0
        self._ev = self._id = cast(str | None, None)

    def _add_part(self, s: str) -> None:
        self._pbytes += len(s.encode("utf-8"))
        if self._sz + self._pbytes > self._max:
            raise SseError("SSE buffer exceeds maximum size")
        self._parts.append(s)

    def _line(self, line: str) -> _Ev | None:
        self._sz += len(line.encode("utf-8")) + 1
        if self._sz > self._max:
            raise SseError("SSE event exceeds maximum size")
        if not line:
            ev, eid, ds = self._ev, self._id, self._data
            self._ev, self._id, self._data, self._sz = None, None, [], 0
            if not ds:
                return None
            if not any(ds):
                return ev, eid, None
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
        """Feed raw bytes and return completed (event, id, json_obj_or_None) tuples immediately."""
        if not chunk:
            return []
        if (
            b"\n" not in chunk
            and b"\r" not in chunk
            and self._sz + self._pbytes + len(chunk) > self._max
        ):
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
        norm = txt.replace("\r\n", "\n").replace("\r", "\n")
        if "\n" not in norm:
            self._add_part(norm)
            return []
        segs = norm.split("\n")
        first = ("".join(self._parts) + segs[0]) if self._parts else segs[0]
        self._parts.clear()
        self._pbytes = 0
        tail = segs.pop()
        out = [ev for ln in (first, *segs[1:]) if (ev := self._line(ln)) is not None]
        if tail:
            self._add_part(tail)
        return out

    def finish(self) -> None:
        """Finalize UTF-8 decoding and fail closed on truncated events."""
        try:
            tail = self._dec.decode(b"", final=True)
        except UnicodeDecodeError:
            raise SseError("Malformed trailing UTF-8 in SSE stream") from None
        if tail or self._parts or self._data:
            raise SseError("Truncated SSE event stream")


def format_sse_event(
    payload: Mapping[str, Any] | None, *, event: str | None = None, event_id: str | None = None
) -> bytes:
    """Serialize one JSON-RPC mapping or priming event (None) as a single SSE frame."""
    ls = ["id: " + event_id.replace("\r", "").replace("\n", "")] if event_id is not None else []
    if event is not None:
        ls.append("event: " + event.replace("\r", "").replace("\n", ""))
    ls.append(
        "data:"
        if payload is None
        else "data: " + json.dumps(payload, separators=(",", ":"), ensure_ascii=True)
    )
    return ("\n".join(ls) + "\n\n").encode("utf-8")
