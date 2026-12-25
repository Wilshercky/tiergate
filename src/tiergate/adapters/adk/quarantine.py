"""ADK user_content, ticket, and tool-output quarantine with blake2b scan cache (ADR-0003)."""

from __future__ import annotations

import base64
import binascii
import hashlib
import inspect
import json
import math
import re
import types
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any, cast

from pydantic import BaseModel

from tiergate import models as m
from tiergate.adapters.adk import telemetry as tl
from tiergate.context import models as cm
from tiergate.context.guard import quarantine_tool_output
from tiergate.policy import detect_injection_signals, quarantine_ticket

_PART_KEYS = frozenset(
    {
        "text",
        "inline_data",
        "file_data",
        "function_call",
        "function_response",
        "executable_code",
        "code_execution_result",
    }
)
_ALLOWED_PART_FIELDS = _PART_KEYS | frozenset({"thought"})
_METHOD_TYPES = (
    types.FunctionType,
    types.BuiltinFunctionType,
    types.MethodDescriptorType,
    types.WrapperDescriptorType,
    types.ClassMethodDescriptorType,
    staticmethod,
    classmethod,
)
_SCAN_CACHE_MAX = 64
_TEXT_APP_MIMES = frozenset(
    {
        "application/json",
        "application/xml",
        "application/yaml",
        "application/x-yaml",
        "application/yml",
        "application/x-yml",
    }
)
_TEXT_MIME_SUFFIXES = ("+json", "+xml", "+yaml")
_SEAM_EDGE, _SEAM_MID, _SEAM_MAX = 256, 512, 1024
_FILLERS = frozenset("\u115f\u1160\u3164\uffa0")
_CONF = str.maketrans(
    "\u00d8\u00f8\u0131\u0261\u0391\u0392\u0395\u0396\u0397\u0399\u039a\u039c\u039d\u039f"
    "\u03a1\u03a4\u03a5\u03a7\u03b1\u03b2\u03b3\u03b4\u03b5\u03b6\u03b7\u03b9\u03ba\u03bc"
    "\u03bd\u03bf\u03c1\u03c3\u03c2\u03c4\u03c5\u03c6\u03c7\u0410\u0412\u0415\u041a\u041c"
    "\u041d\u041e\u0420\u0421\u0422\u0423\u0425\u0406\u0408\u0405\u0430\u0432\u0435\u0501"
    "\u043a\u043c\u043d\u043e\u0440\u0441\u0442\u0443\u0445\u0456\u0458\u0455",
    "ooigabezhikmnoptyxabydeznikmnopsstufxabekmhopctyxijsabedkmhopctyxijs",
)
_GLUED_DELIM_RE = re.compile(r"(?:begin|end)? ?untrusted ?(?:tool ?(?:output|log)|ticket ?data)")
_OUT_PRE, _OUT_SUF = "UNTRUSTED_TOOL_OUTPUT\n", "\nEND_UNTRUSTED_TOOL_OUTPUT"
_NEUT, _REDACT = "[NEUTRALIZED_DELIMITER]", "[TAINTED_VALUE_REDACTED]"


def _norm_delim(text: str) -> str:
    s, uc = unicodedata.normalize("NFKD", text).translate(_CONF).lower(), unicodedata.category
    kept = "".join(
        c for c in s if c not in _FILLERS and (c.isspace() or uc(c) not in {"Mn", "Me", "Cf", "Cc"})
    )
    return re.sub(r"[^a-z0-9]+", " ", kept)


def has_glued_delimiter_spoof(text: str) -> bool:
    """Detect untrusted delimiter spoofing including glued suffixes/prefixes (Opus M7 P-N1)."""
    return bool(text and _GLUED_DELIM_RE.search(_norm_delim(text)))


def get_user_content(ctx: object | None) -> object:
    if ctx is None:
        return None
    if isinstance(ctx, Mapping):
        return cast(Mapping[str, object], ctx).get("user_content")
    return getattr(ctx, "user_content", None)


def _is_text_mime(mime_type: str) -> bool:
    media = mime_type.split(";", 1)[0].strip().lower()
    return (
        media.startswith("text/") or media in _TEXT_APP_MIMES or media.endswith(_TEXT_MIME_SUFFIXES)
    )


def _extract_inline_data_chunks(blob: object) -> tuple[str, ...]:
    hm, mime = tl.get_field(blob, "mime_type")
    hd, data = tl.get_field(blob, "data")
    _, disp = tl.get_field(blob, "display_name")
    if not hm and not hd:
        raise tl.AdkCallbackError("Malformed user_content inline_data")
    if not isinstance(mime, str) or not mime.strip():
        raise tl.AdkCallbackError("Missing or malformed inline_data mime_type")
    chunks: list[str] = []
    if disp is not None:
        if not isinstance(disp, str):
            raise tl.AdkCallbackError("Malformed inline_data display_name")
        chunks.append(disp)
    if _is_text_mime(mime):
        if isinstance(data, (bytes, bytearray, memoryview)):
            raw = data.tobytes() if isinstance(data, memoryview) else bytes(data)
            try:
                chunks.append(raw.decode("utf-8"))
            except UnicodeDecodeError as exc:
                raise tl.AdkCallbackError(f"Undecodable UTF-8 inline_data ({exc})") from exc
        elif isinstance(data, str):
            chunks.append(data)
            try:
                if dec := base64.b64decode(data, validate=True).decode("utf-8"):
                    chunks.append(dec)
            except (binascii.Error, ValueError, UnicodeDecodeError):
                pass
        else:
            raise tl.AdkCallbackError(f"Malformed inline_data.data for {mime!r}: {type(data)}")
    elif data is not None and not isinstance(data, (bytes, bytearray, memoryview, str)):
        raise tl.AdkCallbackError(f"Malformed inline_data.data type: {type(data).__name__}")
    return tuple(chunks)


def _opt_str(obj: object, field_name: str, label: str) -> str | None:
    has_val, val = tl.get_field(obj, field_name)
    if not has_val or val is None:
        return None
    if not isinstance(val, str):
        raise tl.AdkCallbackError(f"Malformed {label}.{field_name}: {type(val).__name__}")
    return val


def _collect_nested_strings(val: object, out: list[str], *, depth: int = 0) -> None:
    if depth > 32:
        raise tl.AdkCallbackError("Excessive nesting depth in user_content payload")
    if val is None or isinstance(val, (bool, int, float)):
        return
    if isinstance(val, str):
        out.append(val)
    elif isinstance(val, Mapping):
        for k, v in cast(Mapping[object, object], val).items():
            if isinstance(k, str):
                out.append(k)
            _collect_nested_strings(v, out, depth=depth + 1)
    elif isinstance(val, Sequence) and not isinstance(val, (bytes, bytearray, memoryview)):
        for item in cast(Sequence[object], val):
            _collect_nested_strings(item, out, depth=depth + 1)
    elif isinstance(val, (bytes, bytearray, memoryview)):
        raw = val.tobytes() if isinstance(val, memoryview) else bytes(val)
        try:
            out.append(raw.decode("utf-8"))
        except UnicodeDecodeError as exc:
            raise tl.AdkCallbackError("Undecodable bytes in user_content payload") from exc
    elif isinstance(val, BaseModel):
        _collect_nested_strings(val.model_dump(mode="python"), out, depth=depth + 1)
    else:
        raise tl.AdkCallbackError(f"Malformed value in user_content payload: {type(val).__name__}")


def _extract_fr_chunks(fr: object) -> tuple[str, ...]:
    hn, _ = tl.get_field(fr, "name")
    hr, resp = tl.get_field(fr, "response")
    hp, parts = tl.get_field(fr, "parts")
    if not (hn or hr or hp):
        raise tl.AdkCallbackError("Malformed user_content function_response")
    chunks: list[str] = []
    if (s := _opt_str(fr, "name", "function_response")) is not None:
        chunks.append(s)
    if resp is not None:
        _collect_nested_strings(resp, chunks)
    if parts is not None:
        chunks.extend(_extract_parts_chunks(parts))
    return tuple(chunks)


def _extract_fc_chunks(fc: object) -> tuple[str, ...]:
    hn, _ = tl.get_field(fc, "name")
    ha, args = tl.get_field(fc, "args")
    harg, arguments = tl.get_field(fc, "arguments")
    if not (hn or ha or harg or tl.get_field(fc, "id")[0]):
        raise tl.AdkCallbackError("Malformed user_content function_call")
    chunks = [n] if (n := _opt_str(fc, "name", "function_call")) is not None else []
    for flag, val in ((ha, args), (harg, arguments)):
        if flag and val is not None:
            _collect_nested_strings(val, chunks)
    return tuple(chunks)


def _reject_unknown_part_fields(part: object) -> None:
    if isinstance(part, Mapping):
        for key, val in cast(Mapping[object, object], part).items():
            if not isinstance(key, str):
                raise tl.AdkCallbackError(f"Malformed user_content part key type: {type(key)}")
            if key not in _ALLOWED_PART_FIELDS and val is not None:
                raise tl.AdkCallbackError(f"Unsupported user_content part field: {key!r}")
        return
    if isinstance(raw_dict := getattr(part, "__dict__", None), Mapping):
        for name, val in cast(Mapping[str, object], raw_dict).items():
            if not name.startswith("_") and name not in _ALLOWED_PART_FIELDS and val is not None:
                raise tl.AdkCallbackError(f"Unsupported user_content part field: {name!r}")
    if isinstance(part, BaseModel):
        extra = part.model_extra or {}
        names = (*type(part).model_fields, *type(part).model_computed_fields, *extra)
        for name in names:
            val = extra.get(name) if name in extra else getattr(part, name, None)
            if name not in _ALLOWED_PART_FIELDS and val is not None:
                raise tl.AdkCallbackError(f"Unsupported user_content part field: {name!r}")
        return
    for name in dir(part):
        if name.startswith("_") or name in _ALLOWED_PART_FIELDS:
            continue
        if isinstance(inspect.getattr_static(part, name, tl.UNSET), _METHOD_TYPES):
            continue
        if getattr(part, name, None) is not None:
            raise tl.AdkCallbackError(f"Unsupported user_content part field: {name!r}")


def _extract_part_chunks(part: object) -> tuple[str, ...]:
    if isinstance(part, str):
        return (part,)
    if not any(tl.get_field(part, key)[0] for key in _PART_KEYS):
        raise tl.AdkCallbackError(f"Malformed user_content part ({type(part).__name__})")
    _reject_unknown_part_fields(part)
    ht, thought = tl.get_field(part, "thought")
    if ht and thought is not None and not isinstance(thought, bool):
        raise tl.AdkCallbackError("Malformed user_content part thought flag")
    chunks: list[str] = []
    if (tf := tl.get_field(part, "text"))[0] and tf[1] is not None:
        if not isinstance(tf[1], str):
            raise tl.AdkCallbackError(f"Malformed user_content part text: {type(tf[1]).__name__}")
        chunks.append(tf[1])
    for key, fn in (
        ("inline_data", _extract_inline_data_chunks),
        ("function_response", _extract_fr_chunks),
        ("function_call", _extract_fc_chunks),
    ):
        if (fld := tl.get_field(part, key))[0] and fld[1] is not None:
            chunks.extend(fn(fld[1]))
    for fld_n, sfield, vfields in (
        ("executable_code", "code", ("code", "language", "id")),
        ("code_execution_result", "output", ("output", "outcome", "id")),
        ("file_data", "display_name", ("display_name", "file_uri", "mime_type")),
    ):
        has_f, val_f = tl.get_field(part, fld_n)
        if has_f and val_f is not None:
            if not any(tl.get_field(val_f, k)[0] for k in vfields):
                raise tl.AdkCallbackError(f"Malformed user_content {fld_n}")
            if (s := _opt_str(val_f, sfield, fld_n)) is not None:
                chunks.append(s)
    return tuple(chunks)


def _extract_parts_chunks(parts: object) -> tuple[str, ...]:
    if not isinstance(parts, Sequence) or isinstance(parts, (str, bytes)):
        raise tl.AdkCallbackError(f"Malformed user_content.parts type: {type(parts).__name__}")
    return tuple(c for part in cast(Sequence[object], parts) for c in _extract_part_chunks(part))


def extract_user_content_chunks(raw: object) -> tuple[str, ...]:
    if raw is None or isinstance(raw, str):
        return () if raw is None else (raw,)
    hp, parts = tl.get_field(raw, "parts")
    ht, txt = tl.get_field(raw, "text")
    if not hp and not ht:
        raise tl.AdkCallbackError(f"Unsupported user_content ({type(raw).__name__})")
    chunks = list(_extract_parts_chunks(parts)) if (hp and parts is not None) else []
    if ht and txt is not None:
        if not isinstance(txt, str):
            raise tl.AdkCallbackError(f"Malformed user_content text: {type(txt).__name__}")
        chunks.append(txt)
    return tuple(chunks)


def _iter_seam_windows(chunks: tuple[str, ...]) -> tuple[str, ...]:
    n = len(chunks)
    if n <= 2:
        return ()
    out, seen = list[str](), set[str]()
    for width in range(2, min(n, 6)):
        for start in range(n - width + 1):
            mid = chunks[start + 1 : start + width - 1]
            if any(len(x) > _SEAM_MID for x in mid):
                continue
            cand = "".join(
                (chunks[start][-_SEAM_EDGE:], *mid, chunks[start + width - 1][:_SEAM_EDGE])
            )
            if cand and len(cand) <= _SEAM_MAX and cand not in seen:
                seen.add(cand)
                out.append(cand)
    return tuple(out)


def _quarantine_user_chunks(chunks: tuple[str, ...]) -> m.QuarantinedTicket | None:
    if not chunks:
        return None
    newline_q = quarantine_ticket("\n".join(chunks))
    if newline_q.is_tainted or len(chunks) == 1:
        return newline_q
    for cand in ("".join(chunks), *_iter_seam_windows(chunks)):
        if (q := quarantine_ticket(cand)).is_tainted:
            return q
    return newline_q


def _chunks_digest(chunks: tuple[str, ...]) -> bytes:
    digest = hashlib.blake2b(digest_size=32)
    digest.update(len(chunks).to_bytes(8, "big"))
    for chunk in chunks:
        enc = chunk.encode("utf-8", errors="surrogatepass")
        digest.update(len(enc).to_bytes(8, "big"))
        digest.update(enc)
    return digest.digest()


def quarantine_user_chunks_cached(
    chunks: tuple[str, ...],
    scan_cache: dict[bytes, m.QuarantinedTicket | None] | None = None,
) -> m.QuarantinedTicket | None:
    if not chunks:
        return None
    if scan_cache is None:
        return _quarantine_user_chunks(chunks)
    key = _chunks_digest(chunks)
    if key in scan_cache:
        return scan_cache[key]
    result = _quarantine_user_chunks(chunks)
    if len(scan_cache) >= _SCAN_CACHE_MAX:
        scan_cache.clear()
    scan_cache[key] = result
    return result


def quarantine_from_state(
    st: tl.StateView,
    ctx: object | None = None,
    *,
    scan_cache: dict[bytes, m.QuarantinedTicket | None] | None = None,
) -> m.QuarantinedTicket | None:
    ticket, raw_title, raw_user = (
        st.get("ticket_text"),
        st.get("ticket_title"),
        get_user_content(ctx),
    )
    bad_err: str | None = None
    ticket_str = ticket if isinstance(ticket, str) else None
    if ticket is not None and ticket_str is None:
        bad_err = f"Invalid ticket_text type in state: {type(ticket).__name__}"
    title_str = raw_title if isinstance(raw_title, str) else None
    if raw_title is not None and title_str is None and bad_err is None:
        bad_err = f"Invalid ticket_title type in state: {type(raw_title).__name__}"
    user_chunks: tuple[str, ...] = ()
    if raw_user is not None:
        try:
            user_chunks = extract_user_content_chunks(raw_user)
        except tl.AdkCallbackError as exc:
            bad_err = bad_err or tl.exc_detail(exc)

    ticket_q = (
        quarantine_ticket(ticket_str, title=title_str)
        if ticket_str is not None
        else (quarantine_ticket("", title=title_str) if title_str is not None else None)
    )
    if ticket_q is not None and ticket_q.is_tainted:
        return ticket_q
    user_q = quarantine_user_chunks_cached(user_chunks, scan_cache)
    if user_q is not None and user_q.is_tainted:
        return user_q
    rq = st.get("quarantine")
    if isinstance(rq, m.QuarantinedTicket) and rq.is_tainted:
        return rq
    if bad_err is not None:
        raise tl.AdkCallbackError(bad_err)
    if rq is not None:
        if not isinstance(rq, m.QuarantinedTicket):
            raise tl.AdkCallbackError("Invalid quarantine in state")
        return rq
    return ticket_q if ticket_q is not None else user_q


def _validate_json_value(
    val: object, chunks: list[str], active: set[int], *, depth: int = 0
) -> object:
    if depth > 32:
        raise tl.AdkCallbackError("Excessive nesting depth in tool_response")
    if val is None or isinstance(val, (bool, int)):
        return val
    if isinstance(val, float):
        if not math.isfinite(val):
            raise tl.AdkCallbackError("Non-finite float in tool_response")
        return val
    if isinstance(val, str):
        try:
            val.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise tl.AdkCallbackError("Invalid UTF-8 string in tool_response") from exc
        chunks.append(val)
        return val
    if not isinstance(val, (BaseModel, Mapping, list, tuple)):
        raise tl.AdkCallbackError(f"Non-JSON value in tool_response: {type(val).__name__}")
    obj_id = id(cast(object, val))
    if obj_id in active:
        raise tl.AdkCallbackError("Circular reference in tool_response")
    active.add(obj_id)
    try:
        if isinstance(val, BaseModel):
            return _validate_json_value(
                val.model_dump(mode="python"), chunks, active, depth=depth + 1
            )
        if isinstance(val, Mapping):
            out_map: dict[str, object] = {}
            for k, v in cast(Mapping[object, object], val).items():
                if not isinstance(k, str):
                    raise tl.AdkCallbackError(f"Non-string key in tool_response: {type(k)}")
                _validate_json_value(k, chunks, active, depth=depth + 1)
                out_map[k] = _validate_json_value(v, chunks, active, depth=depth + 1)
            return out_map
        return [
            _validate_json_value(x, chunks, active, depth=depth + 1)
            for x in cast(Sequence[object], val)
        ]
    finally:
        active.discard(obj_id)


def _neutralize_glued_delimiters(text: str) -> str:
    lines = [_NEUT if has_glued_delimiter_spoof(ln) else ln for ln in text.splitlines()]
    return "\n".join(lines) if _NEUT in lines else _NEUT


def _quarantine_dict(
    disp: str, q_out: cm.QuarantinedToolOutput, detail: str | None = None
) -> dict[str, Any]:
    res: dict[str, Any] = {
        "status": "quarantined",
        "quarantined": True,
        "tool_name": disp,
        "tainted": True,
        "injection_signals": list(q_out.injection_signals),
        "wrapped_output": q_out.wrapped_text,
    }
    if detail is not None:
        res["detail"] = detail
    return res


def fail_closed_tool_output(
    tool_name: str, signal: str, detail: str
) -> tuple[cm.QuarantinedToolOutput, dict[str, Any]]:
    """Build a fail-closed quarantined tool output record and replacement dict."""
    safe = tool_name.strip() if isinstance(tool_name, str) and tool_name.strip() else "<invalid>"  # pyright: ignore[reportUnnecessaryIsInstance]
    disp = _REDACT if (detect_injection_signals(safe) or has_glued_delimiter_spoof(safe)) else safe
    wrapped = f"{_OUT_PRE}TOOL: {disp}\nBODY: [MALFORMED_TOOL_OUTPUT_BLOCKED]{_OUT_SUF}"
    q_out = cm.QuarantinedToolOutput(
        tool_name=safe,
        source=cm.ContextSource.TOOL_FACT,
        wrapped_text=wrapped,
        injection_signals=(signal,),
    )
    return q_out, _quarantine_dict(disp, q_out, detail)


def quarantine_adk_tool_response(
    raw_tool: object, raw_response: object
) -> tuple[cm.QuarantinedToolOutput, dict[str, Any] | None]:
    """Quarantine an ADK tool response; return replacement dict only if tainted or malformed."""
    raw_name = raw_tool if isinstance(raw_tool, str) else getattr(raw_tool, "name", None)
    if not isinstance(raw_name, str) or not raw_name.strip():
        return fail_closed_tool_output("<invalid>", "invalid_tool_callback_input", "Bad tool name")
    tool_name = raw_name.strip()
    if raw_response is tl.UNSET or not isinstance(
        raw_response, (Mapping, list, tuple, str, BaseModel)
    ):
        msg = f"Unsupported tool_response type: {type(raw_response).__name__}"
        return fail_closed_tool_output(tool_name, "malformed_tool_output", msg)
    chunks: list[str] = []
    try:
        val = _validate_json_value(cast(object, raw_response), chunks, set())
        text = val if isinstance(val, str) else json.dumps(val, sort_keys=True, allow_nan=False)
    except Exception as exc:
        return fail_closed_tool_output(tool_name, "malformed_tool_output", tl.exc_detail(exc))

    base_q = quarantine_tool_output(cm.ExternalToolOutput(tool_name=tool_name, output_text=text))
    sigs = set(base_q.injection_signals)
    name_glued = has_glued_delimiter_spoof(tool_name)
    name_tainted = bool(detect_injection_signals(tool_name) or name_glued)
    ct, body_glued = tuple(chunks), False
    for cand in (text, "\n".join(ct), "".join(ct), *_iter_seam_windows(ct)):
        if cand:
            sigs.update(detect_injection_signals(cand))
            body_glued = body_glued or has_glued_delimiter_spoof(cand)
    if name_glued or body_glued:
        sigs.add("delimiter_spoofing")
    wrapped = base_q.wrapped_text
    if name_glued or body_glued:
        esc = text.replace("<", "&lt;").replace(">", "&gt;")
        safe_body = _neutralize_glued_delimiters(esc) if body_glued else esc
        disp_n = _REDACT if name_tainted else tool_name.replace("<", "&lt;").replace(">", "&gt;")
        wrapped = f"{_OUT_PRE}TOOL: {disp_n}\nBODY: {safe_body}{_OUT_SUF}"
    final_q = cm.QuarantinedToolOutput(
        tool_name=tool_name,
        source=cm.ContextSource.TOOL_FACT,
        wrapped_text=wrapped,
        injection_signals=tuple(sorted(sigs)),
    )
    if not final_q.is_tainted:
        return final_q, None
    return final_q, _quarantine_dict(_REDACT if name_tainted else tool_name, final_q)
