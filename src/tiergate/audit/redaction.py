"""Recursive secret-key redaction, canonical read-back formatting, and JSON deep-freezing."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from types import MappingProxyType
from typing import cast

from tiergate.audit.models import REASON_CODE_DEFAULT_DETAILS
from tiergate.models import JsonValue, PolicyReasonCode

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


def freeze_json_value(value: object) -> JsonValue:
    """Recursively freeze a JSON-mode value into immutable containers."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        raise ValueError("Non-finite float values (NaN, inf, -inf) are not allowed")
    if isinstance(value, Mapping):
        return freeze_json_mapping(cast(Mapping[str, object], value))
    if isinstance(value, (list, tuple)):
        return tuple(freeze_json_value(x) for x in cast(list[object] | tuple[object, ...], value))
    raise ValueError(f"Unsupported JSON value type: {type(value).__name__}")


def freeze_json_mapping(value: Mapping[str, object]) -> Mapping[str, JsonValue]:
    """Recursively freeze a JSON object mapping into read-only MappingProxyType."""
    raw = cast(object, value)
    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected a JSON object mapping, got {type(raw).__name__}")
    out: dict[str, JsonValue] = {}
    for k, v in cast(Mapping[object, object], raw).items():
        if not isinstance(k, str):
            raise ValueError(f"JSON object keys must be str, got {type(k).__name__}")
        out[k] = freeze_json_value(v)
    return MappingProxyType(out)


def _redact_entry(key: str, val: JsonValue, limit: int) -> JsonValue:
    low = key.lower()
    if any(sub in low for sub in SENSITIVE_KEY_SUBSTRINGS):
        return "[REDACTED]"
    return redact_json_value(val, max_str_len=limit)


def redact_json_value(value: JsonValue, *, max_str_len: int = 120) -> JsonValue:
    """Recursively mask sensitive mapping keys and cap individual string values."""
    if max_str_len < 4:
        raise ValueError("max_str_len must be at least 4")
    if isinstance(value, str):
        return _truncate(value, max_str_len)
    if isinstance(value, Mapping):
        return MappingProxyType({k: _redact_entry(k, v, max_str_len) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(redact_json_value(x, max_str_len=max_str_len) for x in value)
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Non-finite float values (NaN, inf, -inf) are not allowed")
    return value


def _thaw(value: JsonValue) -> object:
    if isinstance(value, Mapping):
        return {k: _thaw(v) for k, v in value.items()}
    return [_thaw(x) for x in value] if isinstance(value, (list, tuple)) else value


def _dump(value: JsonValue) -> str:
    return json.dumps(_thaw(value), sort_keys=True, separators=(",", ":"), allow_nan=False)


def _format_sig(tool_name: str, args: Mapping[str, JsonValue]) -> str:
    red = cast(Mapping[str, JsonValue], redact_json_value(args))
    return f"{tool_name}({', '.join(f'{k}={_dump(red[k])}' for k in sorted(red))})"


def format_readback_summary(
    tool_name: str, validated_json_args: Mapping[str, JsonValue], *, max_chars: int = 512
) -> str:
    """Format a deterministic, redacted, length-capped tool call read-back summary."""
    return _truncate(_format_sig(tool_name, validated_json_args), max_chars)


def _format_ttl_suffix(ttl_seconds: float | None) -> str:
    if ttl_seconds is None:
        return ""
    raw = cast(object, ttl_seconds)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError("ttl_seconds must be a positive finite number or None")
    try:
        ttl = float(raw)
    except OverflowError as exc:
        raise ValueError("ttl_seconds out of float range") from exc
    if not math.isfinite(ttl) or ttl <= 0.0:
        raise ValueError("ttl_seconds must be a positive finite number")
    return f" [expires in {int(ttl)}s]" if ttl.is_integer() else f" [expires in {ttl:g}s]"


def format_hitl_hint(
    tool_name: str,
    validated_json_args: Mapping[str, JsonValue],
    reason_code: PolicyReasonCode,
    *,
    ttl_seconds: float | None = None,
    max_chars: int = 512,
) -> str:
    """Build canonical Turn-1 HITL approval prompt using redacted args and static details."""
    body = f"Approve {_format_sig(tool_name, validated_json_args)}{_format_ttl_suffix(ttl_seconds)}"
    return _truncate(f"{body}: {REASON_CODE_DEFAULT_DETAILS[reason_code]}", max_chars)
