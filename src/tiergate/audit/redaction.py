"""Recursive secret-key redaction, canonical read-back formatting, and JSON deep-freezing."""

from __future__ import annotations

import json
import math
from collections.abc import Collection, Mapping
from types import MappingProxyType
from typing import cast

from tiergate.audit.models import REASON_CODE_DEFAULT_DETAILS
from tiergate.models import JsonValue, PolicyReasonCode

MAX_JSON_DEPTH = 64
_UNVERIFIED_PREFIX = "Unverified text from agent: "
_MIN_UNVERIFIED_CHARS = len(_UNVERIFIED_PREFIX) + 4
SENSITIVE_KEY_SUBSTRINGS: tuple[str, ...] = (
    "password",
    "secret",
    "token",
    "api_key",
    "apikey",
    "authorization",
    "cookie",
    "credential",
    "private_key",
)


def _truncate(text: str, max_chars: int) -> str:
    if max_chars < 4:
        raise ValueError("max_chars must be at least 4")
    return text if len(text) <= max_chars else f"{text[: max_chars - 3]}..."


def _walk(value: object, limit: int | None, depth: int, seen: set[int]) -> JsonValue:
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, str):
        return _truncate(value, limit) if limit is not None else value
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        raise ValueError("Non-finite float values (NaN, inf, -inf) are not allowed")
    if not isinstance(value, (Mapping, list, tuple)):
        raise ValueError(f"Unsupported JSON value type: {type(value).__name__}")
    if depth > MAX_JSON_DEPTH:
        raise ValueError(f"JSON nesting depth exceeds maximum ({MAX_JSON_DEPTH})")
    oid = id(cast(object, value))
    if oid in seen:
        raise ValueError("Cyclic JSON container detected")
    seen.add(oid)
    try:
        if isinstance(value, Mapping):
            out: dict[str, JsonValue] = {}
            for k, v in cast(Mapping[object, object], value).items():
                if not isinstance(k, str):
                    raise ValueError(f"JSON object keys must be str, got {type(k).__name__}")
                mask = limit is not None and any(s in k.lower() for s in SENSITIVE_KEY_SUBSTRINGS)
                out[k] = "[REDACTED]" if mask else _walk(v, limit, depth + 1, seen)
            return MappingProxyType(out)
        return tuple(
            _walk(x, limit, depth + 1, seen) for x in cast(list[object] | tuple[object, ...], value)
        )
    finally:
        seen.remove(oid)


def freeze_json_value(value: object) -> JsonValue:
    """Recursively freeze a JSON-mode value into immutable containers."""
    return _walk(value, None, 0, set())


def freeze_json_mapping(value: Mapping[str, object]) -> Mapping[str, JsonValue]:
    """Recursively freeze a JSON object mapping into read-only MappingProxyType."""
    if not isinstance(cast(object, value), Mapping):
        raise ValueError(f"Expected a JSON object mapping, got {type(value).__name__}")
    return cast(Mapping[str, JsonValue], _walk(value, None, 0, set()))


def redact_json_value(value: JsonValue, *, max_str_len: int = 120) -> JsonValue:
    """Recursively mask sensitive mapping keys and cap individual string values."""
    if max_str_len < 4:
        raise ValueError("max_str_len must be at least 4")
    return _walk(value, max_str_len, 0, set())


def _thaw(value: JsonValue) -> object:
    if isinstance(value, Mapping):
        return {k: _thaw(v) for k, v in value.items()}
    return [_thaw(x) for x in value] if isinstance(value, (list, tuple)) else value


def _dump(value: JsonValue) -> str:
    return json.dumps(_thaw(value), sort_keys=True, separators=(",", ":"), allow_nan=False)


def _as_mapping(value: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
    if not isinstance(cast(object, value), Mapping):
        raise ValueError(f"Expected a JSON object mapping, got {type(value).__name__}")
    return value


def _normalize_unverified_keys(unverified_text_keys: Collection[str]) -> frozenset[str]:
    raw = cast(object, unverified_text_keys)
    if isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, Collection):
        raise ValueError("unverified_text_keys must be a collection of str, not str/bytes")
    items = cast(Collection[object], raw)
    if any(not isinstance(x, str) for x in items):
        raise ValueError("unverified_text_keys items must be str")
    return frozenset(cast(Collection[str], items))


def _has_non_whitespace_text(value: JsonValue) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, Mapping):
        return any(_has_non_whitespace_text(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_has_non_whitespace_text(x) for x in value)
    return value is not None


def _format_kv(args: Mapping[str, JsonValue]) -> str:
    red = cast(Mapping[str, JsonValue], redact_json_value(args))
    return ", ".join(f"{k}={_dump(red[k])}" for k in sorted(red))


def _format_sig(tool_name: str, args: Mapping[str, JsonValue]) -> str:
    return f"{tool_name}({_format_kv(_as_mapping(args))})"


def format_readback_summary(
    tool_name: str,
    validated_json_args: Mapping[str, JsonValue],
    *,
    unverified_text_keys: Collection[str] = (),
    max_chars: int = 512,
) -> str:
    """Format a deterministic, redacted, length-capped tool call read-back summary."""
    keys, raw = _normalize_unverified_keys(unverified_text_keys), _as_mapping(validated_json_args)
    args = {k: v for k, v in raw.items() if k not in keys} if keys else raw
    return _truncate(_format_sig(tool_name, args), max_chars)


def format_unverified_agent_text(
    validated_json_args: Mapping[str, JsonValue],
    unverified_text_keys: Collection[str],
    *,
    max_chars: int = 512,
) -> str | None:
    """Format redacted unverified free-text args separately, or None when absent/blank."""
    if max_chars < _MIN_UNVERIFIED_CHARS:
        raise ValueError(f"max_chars must be at least {_MIN_UNVERIFIED_CHARS}")
    keys, raw = _normalize_unverified_keys(unverified_text_keys), _as_mapping(validated_json_args)
    if not keys or not (selected := {k: v for k, v in raw.items() if k in keys}):
        return None
    present = {
        k: v for k, v in freeze_json_mapping(selected).items() if _has_non_whitespace_text(v)
    }
    return _truncate(f"{_UNVERIFIED_PREFIX}{_format_kv(present)}", max_chars) if present else None


def _format_ttl_suffix(ttl_seconds: float | None) -> str:
    if ttl_seconds is None:
        return ""
    raw = cast(object, ttl_seconds)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError("ttl_seconds must be a positive finite number or None")
    try:
        ttl = float(raw)
        if not math.isfinite(ttl) or ttl <= 0.0:
            raise ValueError("ttl_seconds must be a positive finite number")
    except OverflowError as exc:
        raise ValueError("ttl_seconds out of float range") from exc
    return f" [expires in {int(ttl)}s]" if ttl.is_integer() else f" [expires in {ttl:g}s]"


def format_hitl_hint(
    tool_name: str,
    validated_json_args: Mapping[str, JsonValue],
    reason_code: PolicyReasonCode,
    *,
    ttl_seconds: float | None = None,
    unverified_text_keys: Collection[str] = (),
    max_chars: int = 512,
) -> str:
    """Build canonical Turn-1 HITL approval prompt using redacted args and static details."""
    keys, raw = _normalize_unverified_keys(unverified_text_keys), _as_mapping(validated_json_args)
    v_args = {k: v for k, v in raw.items() if k not in keys} if keys else raw
    body = f"Approve {_format_sig(tool_name, v_args)}{_format_ttl_suffix(ttl_seconds)}"
    verified = f"{body}: {REASON_CODE_DEFAULT_DETAILS[reason_code]}"
    if not keys:
        return _truncate(verified, max_chars)
    if max_chars < 4:
        raise ValueError("max_chars must be at least 4")
    if len(verified) > max_chars:
        raise ValueError(
            f"Verified HITL hint ({len(verified)} chars) exceeds max_chars ({max_chars})"
        )
    if (remaining := max_chars - len(verified) - 3) < _MIN_UNVERIFIED_CHARS:
        return verified
    unverified = format_unverified_agent_text(raw, keys, max_chars=remaining)
    return f"{verified} | {unverified}" if unverified is not None else verified
