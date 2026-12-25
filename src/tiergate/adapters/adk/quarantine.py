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
from collections.abc import Mapping, Sequence
from typing import Any, cast

from pydantic import BaseModel

from tiergate import models as m
from tiergate.adapters.adk import telemetry as tl
from tiergate.context import guard as ctx_guard
from tiergate.context import models as cm
from tiergate.policy import detect_injection_signals, quarantine_ticket

_PART_KEYS = frozenset({"text", "inline_data", "file_data", "function_call"}) | frozenset(
    {"function_response", "executable_code", "code_execution_result"}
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
_SCAN_CACHE_MAX, _SEAM_EDGE, _SEAM_MID, _SEAM_MAX = 64, 256, 512, 1024
_TEXT_MIMES = frozenset({"application/json", "application/xml", "application/yaml"}) | frozenset(
    {"application/x-yaml", "application/yml", "application/x-yml"}
)
_TEXT_MIME_SUFFIXES = ("+json", "+xml", "+yaml")
_GLUED_DELIM_RE = re.compile(r"(?:begin|end)? ?untrusted ?(?:tool ?(?:output|log)|ticket ?data)")
_UESC_RE = re.compile(r"\\u([0-9a-fA-F]{4})")
_OUT_PRE: str = ctx_guard._OUT_PRE  # pyright: ignore[reportPrivateUsage]
_OUT_SUF: str = ctx_guard._OUT_SUF  # pyright: ignore[reportPrivateUsage]
_NEUT: str = ctx_guard._NEUT  # pyright: ignore[reportPrivateUsage]
_REDACT: str = ctx_guard._REDACT  # pyright: ignore[reportPrivateUsage]


def has_glued_delimiter_spoof(text: str) -> bool:
    """Detect untrusted delimiter spoofing including glued suffixes/prefixes (Opus M7 P-N1)."""
    return bool(text and _GLUED_DELIM_RE.search(ctx_guard._norm(text)))  # pyright: ignore[reportPrivateUsage]


def neutralize_glued_delimiters(text: str) -> str:
    """Neutralize lines containing delimiter spoofing (including glued suffixes)."""
    lines = [_NEUT if has_glued_delimiter_spoof(ln) else ln for ln in text.splitlines()]
    return "\n".join(lines) if _NEUT in lines else _NEUT


def _unesc(text: str) -> str:
    s = _UESC_RE.sub(lambda mo: chr(int(mo.group(1), 16)), text)
    return s.replace("\\n", "\n").replace("\\r", "\r").replace("\\t", "\t")


def scan_raw_chunks(chunks: Sequence[str]) -> tuple[set[str], bool]:
    """Scan raw Unicode chunks and seam windows for injection signals and delimiter spoofs."""
    ct = tuple(c for c in chunks if c)
    if not ct:
        return set(), False
    sigs, spoof = set[str](), False
    for cand in (*ct, "\n".join(ct), "".join(ct), *_iter_seam_windows(ct)):
        for view in (cand, _unesc(cand)) if "\\" in cand else (cand,):
            sigs.update(detect_injection_signals(view))
            spoof = spoof or has_glued_delimiter_spoof(view)
    if spoof:
        sigs.add("delimiter_spoofing")
    return sigs, spoof


def get_user_content(ctx: object | None) -> object:
    if ctx is None:
        return None
    if isinstance(ctx, Mapping):
        return cast(Mapping[str, object], ctx).get("user_content")
    return getattr(ctx, "user_content", None)


def _is_text_mime(mime_type: str) -> bool:
    media = mime_type.split(";", 1)[0].strip().lower()
    return media.startswith("text/") or media in _TEXT_MIMES or media.endswith(_TEXT_MIME_SUFFIXES)


def _decode_bytes(raw: object, label: str) -> str:
    b = raw.tobytes() if isinstance(raw, memoryview) else bytes(cast(bytes | bytearray, raw))
    try:
        return b.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise tl.AdkCallbackError(f"Undecodable UTF-8 {label} ({exc})") from exc


def _extract_inline_data_chunks(blob: object) -> tuple[str, ...]:
    hm, mime = tl.get_field(blob, "mime_type")
    hd, data = tl.get_field(blob, "data")
    if not hm and not hd:
        raise tl.AdkCallbackError("Malformed user_content inline_data")
    if not isinstance(mime, str) or not mime.strip():
        raise tl.AdkCallbackError("Missing or malformed inline_data mime_type")
    disp = _opt_str(blob, "display_name", "inline_data")
    chunks = [disp] if disp is not None else []
    if _is_text_mime(mime):
        if isinstance(data, (bytes, bytearray, memoryview)):
            chunks.append(_decode_bytes(cast(object, data), "inline_data"))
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
            out.extend((k,) if isinstance(k, str) else ())
            _collect_nested_strings(v, out, depth=depth + 1)
    elif isinstance(val, Sequence) and not isinstance(val, (bytes, bytearray, memoryview)):
        for item in cast(Sequence[object], val):
            _collect_nested_strings(item, out, depth=depth + 1)
    elif isinstance(val, (bytes, bytearray, memoryview)):
        out.append(_decode_bytes(cast(object, val), "user_content payload"))
    elif isinstance(val, BaseModel):
        _collect_nested_strings(val.model_dump(mode="python"), out, depth=depth + 1)
    else:
        raise tl.AdkCallbackError(f"Malformed value in user_content payload: {type(val).__name__}")


def _extract_fn_chunks(
    obj: object, label: str, payload_keys: tuple[str, ...], extra_ok: tuple[str, ...]
) -> tuple[str, ...]:
    if not any(tl.get_field(obj, k)[0] for k in ("name", *payload_keys, *extra_ok)):
        raise tl.AdkCallbackError(f"Malformed user_content {label}")
    chunks = [n] if (n := _opt_str(obj, "name", label)) is not None else []
    for k in payload_keys:
        hf, v = tl.get_field(obj, k)
        if hf and v is not None:
            _collect_nested_strings(v, chunks)
    if label == "function_response" and (parts := tl.get_opt(obj, "parts")) is not None:
        chunks.extend(_extract_parts_chunks(parts))
    return tuple(chunks)


def _chk_part_field(name: str, val: object) -> None:
    if name not in _ALLOWED_PART_FIELDS and val is not None:
        raise tl.AdkCallbackError(f"Unsupported user_content part field: {name!r}")


def _reject_unknown_part_fields(part: object) -> None:
    if isinstance(part, Mapping):
        for k, v in cast(Mapping[object, object], part).items():
            if not isinstance(k, str):
                raise tl.AdkCallbackError(f"Malformed user_content part key type: {type(k)}")
            _chk_part_field(k, v)
        return
    if isinstance(rd := getattr(part, "__dict__", None), Mapping):
        for n, v in cast(Mapping[str, object], rd).items():
            if not n.startswith("_"):
                _chk_part_field(n, v)
    if isinstance(part, BaseModel):
        extra = part.model_extra or {}
        for n in (*type(part).model_fields, *type(part).model_computed_fields, *extra):
            _chk_part_field(n, extra.get(n) if n in extra else getattr(part, n, None))
        return
    for n in dir(part):
        if n.startswith("_") or n in _ALLOWED_PART_FIELDS:
            continue
        if not isinstance(inspect.getattr_static(part, n, tl.UNSET), _METHOD_TYPES):
            _chk_part_field(n, getattr(part, n, None))


def _extract_part_chunks(part: object, *, strict_fields: bool = True) -> tuple[str, ...]:
    if isinstance(part, str):
        return (part,)
    if strict_fields:
        if not any(tl.get_field(part, key)[0] for key in _PART_KEYS):
            raise tl.AdkCallbackError(f"Malformed user_content part ({type(part).__name__})")
        _reject_unknown_part_fields(part)
        ht, thought = tl.get_field(part, "thought")
        if ht and thought is not None and not isinstance(thought, bool):
            raise tl.AdkCallbackError("Malformed user_content part thought flag")
    chunks = [txt] if (txt := _opt_str(part, "text", "user_content part")) is not None else []
    if (il := tl.get_field(part, "inline_data"))[0] and il[1] is not None:
        chunks.extend(_extract_inline_data_chunks(il[1]))
    for key, pks, eks in (
        ("function_response", ("response",), ("parts",)),
        ("function_call", ("args", "arguments"), ("id",)),
    ):
        if (fld := tl.get_field(part, key))[0] and fld[1] is not None:
            chunks.extend(_extract_fn_chunks(fld[1], key, pks, eks))
    for fn_n, sf, vf in (
        ("executable_code", "code", ("code", "language", "id")),
        ("code_execution_result", "output", ("output", "outcome", "id")),
        ("file_data", "display_name", ("display_name", "file_uri", "mime_type")),
    ):
        hf, val_f = tl.get_field(part, fn_n)
        if hf and val_f is not None:
            if strict_fields and not any(tl.get_field(val_f, k)[0] for k in vf):
                raise tl.AdkCallbackError(f"Malformed user_content {fn_n}")
            if (s := _opt_str(val_f, sf, fn_n)) is not None:
                chunks.append(s)
    return tuple(chunks)


def _extract_parts_chunks(parts: object, *, strict_fields: bool = True) -> tuple[str, ...]:
    if not isinstance(parts, Sequence) or isinstance(parts, (str, bytes)):
        raise tl.AdkCallbackError(f"Malformed user_content.parts type: {type(parts).__name__}")
    seq = cast(Sequence[object], parts)
    return tuple(c for p in seq for c in _extract_part_chunks(p, strict_fields=strict_fields))


def extract_user_content_chunks(raw: object, *, strict_fields: bool = True) -> tuple[str, ...]:
    if raw is None or isinstance(raw, str):
        return () if raw is None else (raw,)
    hp, parts = tl.get_field(raw, "parts")
    ht, _ = tl.get_field(raw, "text")
    if not hp and not ht:
        raise tl.AdkCallbackError(f"Unsupported user_content ({type(raw).__name__})")
    chunks: list[str] = []
    if hp and parts is not None:
        chunks.extend(_extract_parts_chunks(parts, strict_fields=strict_fields))
    if (ut := _opt_str(raw, "text", "user_content")) is not None:
        chunks.append(ut)
    return tuple(chunks)


def _iter_seam_windows(chunks: tuple[str, ...]) -> tuple[str, ...]:
    n = len(chunks)
    out, seen = list[str](), set[str]()
    for w in range(2, min(n, 6)) if n > 2 else ():
        for s in range(n - w + 1):
            mid = chunks[s + 1 : s + w - 1]
            if any(len(x) > _SEAM_MID for x in mid):
                continue
            cand = "".join((chunks[s][-_SEAM_EDGE:], *mid, chunks[s + w - 1][:_SEAM_EDGE]))
            if cand and len(cand) <= _SEAM_MAX and cand not in seen:
                seen.add(cand)
                out.append(cand)
    return tuple(out)


def _quarantine_user_chunks(chunks: tuple[str, ...]) -> m.QuarantinedTicket | None:
    if not chunks:
        return None
    nq = quarantine_ticket("\n".join(chunks))
    if nq.is_tainted or len(chunks) == 1:
        return nq
    return next(
        (
            q
            for c in ("".join(chunks), *_iter_seam_windows(chunks))
            if (q := quarantine_ticket(c)).is_tainted
        ),
        nq,
    )


def _chunks_digest(chunks: tuple[str, ...]) -> bytes:
    d = hashlib.blake2b(len(chunks).to_bytes(8, "big"), digest_size=32)
    for ch in chunks:
        enc = ch.encode("utf-8", errors="surrogatepass")
        d.update(len(enc).to_bytes(8, "big") + enc)
    return d.digest()


def quarantine_user_chunks_cached(
    chunks: tuple[str, ...],
    scan_cache: dict[bytes, m.QuarantinedTicket | None] | None = None,
) -> m.QuarantinedTicket | None:
    if not chunks or scan_cache is None:
        return _quarantine_user_chunks(chunks) if chunks else None
    if (key := _chunks_digest(chunks)) in scan_cache:
        return scan_cache[key]
    res = _quarantine_user_chunks(chunks)
    if len(scan_cache) >= _SCAN_CACHE_MAX:
        scan_cache.clear()
    scan_cache[key] = res
    return res


def quarantine_from_state(
    st: tl.StateView,
    ctx: object | None = None,
    *,
    scan_cache: dict[bytes, m.QuarantinedTicket | None] | None = None,
) -> m.QuarantinedTicket | None:
    ticket, title, raw_u = st.get("ticket_text"), st.get("ticket_title"), get_user_content(ctx)
    t_str, ti_str = (
        (ticket if isinstance(ticket, str) else None),
        (title if isinstance(title, str) else None),
    )
    bad = (
        f"Invalid ticket_text type: {type(ticket).__name__}"
        if ticket is not None and t_str is None
        else None
    )
    if title is not None and ti_str is None and bad is None:
        bad = f"Invalid ticket_title type: {type(title).__name__}"
    u_chunks: tuple[str, ...] = ()
    if raw_u is not None:
        try:
            u_chunks = extract_user_content_chunks(raw_u)
        except tl.AdkCallbackError as exc:
            bad = bad or tl.exc_detail(exc)
    tq = (
        quarantine_ticket(t_str or "", title=ti_str)
        if (t_str is not None or ti_str is not None)
        else None
    )
    uq = quarantine_user_chunks_cached(u_chunks, scan_cache)
    rq = st.get("quarantine")
    for cand in (tq, uq, rq if isinstance(rq, m.QuarantinedTicket) else None):
        if cand is not None and cand.is_tainted:
            return cand
    if bad is not None:
        raise tl.AdkCallbackError(bad)
    if rq is not None and not isinstance(rq, m.QuarantinedTicket):
        raise tl.AdkCallbackError("Invalid quarantine in state")
    return rq if isinstance(rq, m.QuarantinedTicket) else (tq if tq is not None else uq)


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
    oid = id(cast(object, val))
    if oid in active:
        raise tl.AdkCallbackError("Circular reference in tool_response")
    active.add(oid)
    try:
        if isinstance(val, BaseModel):
            return _validate_json_value(
                val.model_dump(mode="python"), chunks, active, depth=depth + 1
            )
        if isinstance(val, Mapping):
            out_m: dict[str, object] = {}
            for k, v in cast(Mapping[object, object], val).items():
                if not isinstance(k, str):
                    raise tl.AdkCallbackError(f"Non-string key in tool_response: {type(k)}")
                _validate_json_value(k, chunks, active, depth=depth + 1)
                out_m[k] = _validate_json_value(v, chunks, active, depth=depth + 1)
            return out_m
        return [
            _validate_json_value(x, chunks, active, depth=depth + 1)
            for x in cast(Sequence[object], val)
        ]
    finally:
        active.discard(oid)


def _quarantine_dict(
    disp: str, q_out: cm.QuarantinedToolOutput, detail: str | None = None
) -> dict[str, Any]:
    extra: dict[str, Any] = {"detail": detail} if detail is not None else {}
    return {
        "status": "quarantined",
        "quarantined": True,
        "tool_name": disp,
        "tainted": True,
        "injection_signals": list(q_out.injection_signals),
        "wrapped_output": q_out.wrapped_text,
        **extra,
    }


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
    rn = raw_tool if isinstance(raw_tool, str) else getattr(raw_tool, "name", None)
    if not isinstance(rn, str) or not rn.strip():
        return fail_closed_tool_output("<invalid>", "invalid_tool_callback_input", "Bad tool name")
    tn = rn.strip()
    if raw_response is tl.UNSET or not isinstance(
        raw_response, (Mapping, list, tuple, str, BaseModel)
    ):
        msg = f"Unsupported tool_response type: {type(raw_response).__name__}"
        return fail_closed_tool_output(tn, "malformed_tool_output", msg)
    chunks: list[str] = []
    try:
        val = _validate_json_value(cast(object, raw_response), chunks, set())
        text = val if isinstance(val, str) else json.dumps(val, sort_keys=True, allow_nan=False)
    except Exception as exc:
        return fail_closed_tool_output(tn, "malformed_tool_output", tl.exc_detail(exc))

    base_q = ctx_guard.quarantine_tool_output(cm.ExternalToolOutput(tool_name=tn, output_text=text))
    n_glued = has_glued_delimiter_spoof(tn)
    n_taint = bool(detect_injection_signals(tn) or n_glued)
    c_sigs, b_glued = scan_raw_chunks((text, *chunks))
    sigs = set(base_q.injection_signals) | c_sigs
    if n_glued:
        sigs.add("delimiter_spoofing")
    wrapped = base_q.wrapped_text
    if n_glued or b_glued:
        esc = text.replace("<", "&lt;").replace(">", "&gt;")
        body = neutralize_glued_delimiters(esc) if b_glued else esc
        dn = _REDACT if n_taint else tn.replace("<", "&lt;").replace(">", "&gt;")
        wrapped = f"{_OUT_PRE}TOOL: {dn}\nBODY: {body}{_OUT_SUF}"
    fq = cm.QuarantinedToolOutput(
        tool_name=tn,
        source=cm.ContextSource.TOOL_FACT,
        wrapped_text=wrapped,
        injection_signals=tuple(sorted(sigs)),
    )
    return (fq, _quarantine_dict(_REDACT if n_taint else tn, fq)) if fq.is_tainted else (fq, None)
