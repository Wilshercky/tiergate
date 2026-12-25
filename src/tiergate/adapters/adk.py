"""Optional Google ADK callback and plugin adapter with offline Replay parity (ADR-0001)."""

from __future__ import annotations

import base64
import binascii
import hashlib
import importlib
import inspect
import json
import math
import time
import types
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, cast

from pydantic import BaseModel, ConfigDict, ValidationError

from tiergate import models as m
from tiergate.harness import VERIFY_CONFIDENCE_THRESHOLD
from tiergate.policy import ALLOWLISTED_RUNBOOKS, evaluate_policy_gate, quarantine_ticket

_UNSET = object()
_DEFAULT_INVOCATION_KEY = "__default__"
_PART_KEYS: frozenset[str] = frozenset(
    {
        "text",
        "inline_data",
        "file_data",
        "function_call",
        "function_response",
        "executable_code",
        "code_execution_result",
        "video_metadata",
        "thought_signature",
        "media_resolution",
    }
)
_ALLOWED_PART_FIELDS: frozenset[str] = _PART_KEYS | frozenset({"thought"})
_METHOD_TYPES = (
    types.FunctionType,
    types.BuiltinFunctionType,
    types.MethodDescriptorType,
    types.WrapperDescriptorType,
    types.ClassMethodDescriptorType,
    staticmethod,
    classmethod,
)
_SCAN_CACHE_MAX_ENTRIES = 64
_TEXT_APPLICATION_MIMES: frozenset[str] = frozenset(
    {
        "application/json",
        "application/xml",
        "application/yaml",
        "application/x-yaml",
        "application/yml",
        "application/x-yml",
    }
)
_TEXT_MIME_SUFFIXES: tuple[str, ...] = ("+json", "+xml", "+yaml")
_SEAM_EDGE_CHARS = 256
_SEAM_INTERIOR_MAX = 512
_SEAM_WINDOW_MAX_CHARS = 1024
_STAGES: Mapping[str, m.Stage] = MappingProxyType({s.value.lower(): s for s in m.Stage})
_SCHEMAS: Mapping[m.Stage, type[BaseModel]] = MappingProxyType(
    {
        m.Stage.TRIAGE: m.TriageOutput,
        m.Stage.PLAN: m.PlanOutput,
        m.Stage.EXECUTE: m.ExecuteProviderOutput,
        m.Stage.VERIFY: m.VerifyProviderOutput,
    }
)
_TIERS = MappingProxyType(
    {m.Stage.TRIAGE: m.Tier.FAST, m.Stage.PLAN: m.Tier.BALANCED, m.Stage.EXECUTE: m.Tier.BALANCED}
)
VerifySummary = m.VerifyOutput


class AdkCallbackError(ValueError):
    """Invalid Stage, Tier, or context inputs in an ADK callback."""


class AdkSchemaValidationError(AdkCallbackError):
    """Structured model output failed JSON decoding or schema validation."""


class AdkTelemetryError(AdkCallbackError):
    """Model telemetry missing, malformed, negative, overflowing, or non-finite."""


class AdkRunSummary(BaseModel):
    """Immutable after_run summary pairing canonical Run Trace with Policy Gate and Verify data."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    trace: m.RunTrace
    policy_decisions: tuple[m.PolicyGateDecision, ...] = ()
    proposed_tool_calls: tuple[m.ToolCall, ...] = ()
    executed_tool_calls: tuple[m.ToolCall, ...] = ()
    verify: VerifySummary | None = None

    def canonical_json(self) -> str:
        return self.trace.canonical_json()

    def trace_hash(self) -> str:
        return self.trace.trace_hash()


class _InvocationState:
    def __init__(
        self,
        *,
        quarantine: m.QuarantinedTicket | None = None,
        triage: m.TriageOutput | None = None,
    ) -> None:
        self.quarantine = quarantine
        self.malformed_input_error: str | None = None
        self.user_content_scan_cache: dict[bytes, m.QuarantinedTicket | None] = {}
        self.triage = triage
        self.plan: m.PlanOutput | None = None
        self.verify: VerifySummary | None = None
        self.verify_completed = False
        self.model_start_ts: float | None = None
        self.traces: list[m.StageTrace] = []
        self.decisions: list[m.PolicyGateDecision] = []
        self.proposed: list[m.ToolCall] = []
        self.executed: list[m.ToolCall] = []
        self.pending: list[tuple[m.PolicyGateVerdict, m.ToolCall | None]] = []


class _StateView:
    """Read-only facade over Mapping, ADK State (.to_dict()), or duck-typed State."""

    def __init__(
        self,
        mapping: Mapping[str, object] | None = None,
        *,
        duck: object | None = None,
    ) -> None:
        self._map = mapping
        self._duck = duck

    def contains(self, key: str) -> bool:
        if self._map is not None:
            return key in self._map
        return bool(self._duck is not None and key in cast(Any, self._duck))

    def get(self, key: str, default: object = None) -> object:
        if self._map is not None:
            return self._map.get(key, default)
        if self._duck is not None and key in cast(Any, self._duck):
            return cast(Any, self._duck)[key]
        return default


def _read_state(ctx: object | None) -> _StateView:
    """Read context.state fail-closed: only ctx=None is empty; corrupted contexts raise."""
    if ctx is None:
        return _StateView(MappingProxyType({}))
    if isinstance(ctx, Mapping):
        return _StateView(cast(Mapping[str, object], ctx))
    if not hasattr(ctx, "state"):
        raise AdkCallbackError(f"Corrupted context missing .state attribute ({type(ctx).__name__})")
    raw = cast(object, cast(Any, ctx).state)
    if raw is None:
        raise AdkCallbackError("Corrupted context: .state is None")
    if isinstance(raw, Mapping):
        return _StateView(cast(Mapping[str, object], raw))
    to_dict = getattr(raw, "to_dict", None)
    if callable(to_dict):
        data = to_dict()
        if not isinstance(data, Mapping):
            raise AdkCallbackError(f"State.to_dict() must return Mapping, got {type(data)}")
        return _StateView(cast(Mapping[str, object], data))
    has_duck = (
        callable(getattr(raw, "get", None))
        and hasattr(raw, "__contains__")
        and hasattr(raw, "__getitem__")
    )
    if has_duck:
        return _StateView(None, duck=raw)
    raise AdkCallbackError(f"Unsupported context.state type: {type(raw).__name__}")


def _get_opt(obj: object, *keys: str) -> object:
    if isinstance(obj, _StateView):
        for k in keys:
            if obj.contains(k) and (v := obj.get(k)) is not None:
                return v
        return None
    if isinstance(obj, Mapping):
        mp = cast(Mapping[str, object], obj)
        return next((mp[k] for k in keys if k in mp and mp[k] is not None), None)
    return next((v for k in keys if (v := getattr(obj, k, None)) is not None), None)


def _lookup_field(sources: tuple[object, ...], *keys: str) -> object:
    """Return first non-None value, None if explicitly present as None, or _UNSET if absent."""
    saw_none = False
    for src in sources:
        for key in keys:
            if isinstance(src, _StateView):
                if src.contains(key):
                    val = src.get(key)
                    if val is not None:
                        return val
                    saw_none = True
            elif isinstance(src, Mapping):
                mp = cast(Mapping[str, object], src)
                if key in mp:
                    val = mp[key]
                    if val is not None:
                        return val
                    saw_none = True
            elif hasattr(src, key):
                val = getattr(src, key)
                if val is not None:
                    return val
                saw_none = True
    return None if saw_none else _UNSET


def _num(val: object, name: str, *, is_int: bool = False) -> float | int:
    if isinstance(val, bool) or (is_int and not isinstance(val, int)):
        raise AdkTelemetryError(f"Invalid telemetry {name!r}")
    if not isinstance(val, (int, float)):
        raise AdkTelemetryError(f"Telemetry {name!r} must be numeric")
    if is_int:
        if val < 0:
            raise AdkTelemetryError(f"Negative telemetry {name!r}")
        return int(val)
    try:
        num = float(val)
    except OverflowError as exc:
        raise AdkTelemetryError(f"Overflow in telemetry {name!r}") from exc
    if not math.isfinite(num) or num < 0.0:
        raise AdkTelemetryError(f"Non-finite or negative telemetry {name!r}")
    return round(num, 10)


def _deny(name: str, code: m.PolicyReasonCode, detail: str) -> m.PolicyGateDecision:
    return m.PolicyGateDecision(
        tool_name=name, verdict=m.PolicyGateVerdict.DENY, reason_code=code, detail=detail
    )


def _block(d: m.PolicyGateDecision) -> dict[str, object]:
    st = "approval_required" if d.verdict is m.PolicyGateVerdict.REQUIRE_APPROVAL else "blocked"
    return {
        "status": st,
        "verdict": d.verdict.value,
        "reason_code": d.reason_code.value,
        "tool_name": d.tool_name,
        "detail": d.detail,
    }


def _bad_json(tok: str) -> object:
    raise AdkSchemaValidationError(f"Non-finite JSON constant: {tok}")


def _extract_payload(resp: object) -> tuple[bool, object]:
    if (out := _get_opt(resp, "output")) is not None:
        return True, out.model_dump(mode="json") if isinstance(out, BaseModel) else out
    text = _get_opt(resp, "text")
    parts = _get_opt(_get_opt(resp, "content"), "parts")
    if text is None and isinstance(parts, Sequence) and not isinstance(parts, (str, bytes)):
        seq = cast(Sequence[object], parts)
        texts = [
            t
            for p in seq
            if _get_opt(p, "thought") is not True and isinstance(t := _get_opt(p, "text"), str)
        ]
        text = "".join(texts) if texts else None
    if text is None:
        return False, None
    if not isinstance(text, str):
        raise AdkSchemaValidationError("llm_response text must be a str")
    try:
        return True, json.loads(text, parse_constant=_bad_json)
    except (json.JSONDecodeError, AdkSchemaValidationError) as exc:
        raise AdkSchemaValidationError(f"Malformed JSON in llm_response: {exc}") from exc


def _extract_tool_calls(resp: object) -> tuple[m.ToolCall, ...]:
    calls: list[m.ToolCall] = []
    rc = _get_opt(resp, "tool_calls")
    if isinstance(rc, Sequence) and not isinstance(rc, (str, bytes)):
        try:
            for item in cast(Sequence[object], rc):
                call = item if isinstance(item, m.ToolCall) else m.ToolCall.model_validate(item)
                if call not in calls:
                    calls.append(call)
        except ValidationError as exc:
            raise AdkSchemaValidationError("Malformed tool_calls in llm_response") from exc
    parts = _get_opt(_get_opt(resp, "content"), "parts")
    if isinstance(parts, Sequence) and not isinstance(parts, (str, bytes)):
        for part in cast(Sequence[object], parts):
            fn = _get_opt(part, "function_call")
            if fn is None:
                continue
            fn_name = _get_opt(fn, "name")
            fn_args = _get_opt(fn, "args", "arguments")
            try:
                call = m.ToolCall(
                    name=cast(str, fn_name),
                    arguments=cast(Mapping[str, Any], {} if fn_args is None else fn_args),
                )
            except (ValidationError, ValueError, TypeError) as exc:
                raise AdkSchemaValidationError("Malformed function_call in llm_response") from exc
            if call not in calls:
                calls.append(call)
    return tuple(calls)


def _resolve_token_count(
    direct_sources: tuple[object, ...],
    usage: object | None,
    direct_key: str,
    usage_key: str,
    *,
    strict: bool,
) -> int:
    direct = _lookup_field(direct_sources, direct_key)
    if direct is not _UNSET and direct is not None:
        return int(_num(direct, direct_key, is_int=True))
    if usage is not None:
        usage_val = _lookup_field((usage,), usage_key, direct_key)
        if usage_val is not _UNSET:
            # Gemini can return None for candidates_token_count/prompt_token_count; treat as 0.
            return 0 if usage_val is None else int(_num(usage_val, direct_key, is_int=True))
    if direct is None:
        raise AdkTelemetryError(f"Invalid telemetry {direct_key!r}")
    if strict:
        raise AdkTelemetryError(f"Missing numeric telemetry {direct_key!r}")
    return 0


def _extract_telemetry(
    resp: object,
    st: _StateView,
    tier: m.Tier,
    *,
    start_ts: float | None = None,
    pricing: Mapping[m.Tier, tuple[float, float]] | None = None,
    strict: bool = False,
) -> dict[str, Any]:
    usage = _get_opt(resp, "usage_metadata")
    custom = _get_opt(resp, "custom_metadata")
    direct_sources = tuple(s for s in (resp, custom, st) if s is not None)
    all_sources = tuple(s for s in (resp, usage, custom, st) if s is not None)

    in_tok = _resolve_token_count(
        direct_sources, usage, "input_tokens", "prompt_token_count", strict=strict
    )
    out_tok = _resolve_token_count(
        direct_sources, usage, "output_tokens", "candidates_token_count", strict=strict
    )
    lat_raw = _lookup_field(all_sources, "latency_ms")
    cost_raw = _lookup_field(all_sources, "estimated_cost_usd")
    ret_raw = _lookup_field(all_sources, "retries")

    if lat_raw is _UNSET:
        if start_ts is not None:
            latency_ms = round(max(0.0, (time.monotonic() - start_ts) * 1000.0), 10)
        elif strict:
            raise AdkTelemetryError("Missing numeric telemetry 'latency_ms'")
        else:
            latency_ms = 0.0
    else:
        latency_ms = float(_num(lat_raw, "latency_ms"))

    if cost_raw is _UNSET:
        if pricing is not None and tier in pricing:
            in_rate = float(_num(pricing[tier][0], "pricing_input_rate"))
            out_rate = float(_num(pricing[tier][1], "pricing_output_rate"))
            try:
                cost_usd = round((in_tok * in_rate + out_tok * out_rate) / 1_000_000.0, 10)
            except OverflowError as exc:
                raise AdkTelemetryError("Overflow computing 'estimated_cost_usd'") from exc
            if not math.isfinite(cost_usd):
                raise AdkTelemetryError("Non-finite computed 'estimated_cost_usd'")
        elif strict:
            raise AdkTelemetryError("Missing numeric telemetry 'estimated_cost_usd'")
        else:
            cost_usd = 0.0
    else:
        cost_usd = float(_num(cost_raw, "estimated_cost_usd"))

    retries = 0 if ret_raw is _UNSET else int(_num(ret_raw, "retries", is_int=True))
    return {
        "latency_ms": latency_ms,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "estimated_cost_usd": cost_usd,
        "retries": retries,
    }


def _normalize_stage_defaults(
    default_stage: m.Stage | None,
    agent_stage_map: Mapping[str, m.Stage] | None,
) -> tuple[m.Stage | None, Mapping[str, m.Stage]]:
    if default_stage is not None and not isinstance(default_stage, m.Stage):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise AdkCallbackError(
            f"default_stage must be Stage or None, got {type(default_stage).__name__}"
        )
    if agent_stage_map is None:
        return default_stage, MappingProxyType({})
    if not isinstance(agent_stage_map, Mapping):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise AdkCallbackError(
            f"agent_stage_map must be a Mapping, got {type(agent_stage_map).__name__}"
        )
    normalized: dict[str, m.Stage] = {}
    for raw_key, raw_stage in agent_stage_map.items():
        if not isinstance(raw_key, str) or not raw_key.strip():  # pyright: ignore[reportUnnecessaryIsInstance]
            raise AdkCallbackError("agent_stage_map keys must be non-empty strings")
        if not isinstance(raw_stage, m.Stage):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise AdkCallbackError(
                f"agent_stage_map[{raw_key!r}] must be Stage, got {type(raw_stage).__name__}"
            )
        key = raw_key.strip()
        if key in normalized:
            raise AdkCallbackError(f"Duplicate agent_stage_map key after stripping: {key!r}")
        normalized[key] = raw_stage
    return default_stage, MappingProxyType(normalized)


def _parse_stage_value(raw: object) -> m.Stage | None:
    if isinstance(raw, m.Stage):
        return raw
    if isinstance(raw, str):
        return _STAGES.get(raw.strip().lower())
    return None


def _resolve_stage_and_tier(
    ctx: object,
    st: _StateView,
    *,
    force_tier: m.Tier | None = None,
    default_stage: m.Stage | None = None,
    agent_stage_map: Mapping[str, m.Stage] | None = None,
) -> tuple[m.Stage, m.Tier]:
    stage: m.Stage | None
    rs: object
    if st.contains("stage"):
        rs = st.get("stage")
        stage = _parse_stage_value(rs)
    elif (ctx_stage := _get_opt(ctx, "stage")) is not None:
        rs = ctx_stage
        stage = _parse_stage_value(rs)
    else:
        rs = _get_opt(ctx, "agent_name")
        if isinstance(rs, str):
            name = rs.strip()
            stage = (
                agent_stage_map[name]
                if agent_stage_map is not None and name in agent_stage_map
                else _STAGES.get(name.lower())
            )
            if stage is None:
                stage = default_stage
        elif rs is None:
            stage = default_stage
        else:
            stage = None
    if stage is None:
        raise AdkCallbackError(f"Cannot resolve valid Stage ({rs!r})")
    rt = st.get("tier") if st.contains("tier") else _get_opt(ctx, "tier")
    if rt is None:
        resolved_tier = _TIERS.get(stage, m.Tier.BALANCED)
    elif isinstance(rt, m.Tier):
        resolved_tier = rt
    elif isinstance(rt, str):
        try:
            resolved_tier = m.Tier(rt.strip().lower())
        except ValueError as exc:
            raise AdkCallbackError(f"Invalid Tier value: {rt!r}") from exc
    else:
        raise AdkCallbackError(f"Invalid Tier type: {type(rt).__name__}")
    if stage is m.Stage.VERIFY and resolved_tier is m.Tier.FAST:
        resolved_tier = m.Tier.BALANCED
    return stage, (force_tier if force_tier is not None else resolved_tier)


def _resolve_tool_inputs(
    tool: object,
    args: object,
    tool_name: object,
    tool_args: object,
) -> tuple[object, object]:
    if tool is not _UNSET and tool_name is not _UNSET:
        raise AdkCallbackError("Ambiguous tool argument: specify either tool or tool_name")
    if args is not _UNSET and tool_args is not _UNSET:
        raise AdkCallbackError("Ambiguous args argument: specify either args or tool_args")
    return (tool if tool is not _UNSET else tool_name), (args if args is not _UNSET else tool_args)


def _get_user_content(ctx: object | None) -> object:
    if ctx is None:
        return None
    if isinstance(ctx, Mapping):
        return cast(Mapping[str, object], ctx).get("user_content")
    return getattr(ctx, "user_content", None)


def _exc_detail(exc: Exception) -> str:
    return str(exc).strip() or type(exc).__name__


def _field(obj: object, key: str) -> tuple[bool, object]:
    if isinstance(obj, Mapping):
        mp = cast(Mapping[str, object], obj)
        return (key in mp, mp.get(key))
    if hasattr(obj, key):
        return (True, getattr(obj, key))
    return (False, None)


def _is_text_mime(mime_type: str) -> bool:
    media = mime_type.split(";", 1)[0].strip().lower()
    return (
        media.startswith("text/")
        or media in _TEXT_APPLICATION_MIMES
        or media.endswith(_TEXT_MIME_SUFFIXES)
    )


def _extract_inline_data_chunks(blob: object) -> tuple[str, ...]:
    has_mime, mime = _field(blob, "mime_type")
    has_data, data = _field(blob, "data")
    _, display_name = _field(blob, "display_name")
    if not has_mime and not has_data:
        raise AdkCallbackError("Malformed user_content inline_data")
    if not isinstance(mime, str) or not mime.strip():
        raise AdkCallbackError("Missing or malformed inline_data mime_type")
    chunks: list[str] = []
    if display_name is not None:
        if not isinstance(display_name, str):
            raise AdkCallbackError("Malformed inline_data display_name")
        chunks.append(display_name)
    if _is_text_mime(mime):
        if isinstance(data, (bytes, bytearray, memoryview)):
            raw_bytes = data.tobytes() if isinstance(data, memoryview) else bytes(data)
            try:
                chunks.append(raw_bytes.decode("utf-8"))
            except UnicodeDecodeError as exc:
                raise AdkCallbackError(f"Undecodable UTF-8 inline_data ({exc})") from exc
        elif isinstance(data, str):
            chunks.append(data)
            try:
                raw_b64 = base64.b64decode(data, validate=True)
            except (binascii.Error, ValueError):
                raw_b64 = b""
            if raw_b64:
                try:
                    decoded = raw_b64.decode("utf-8")
                except UnicodeDecodeError:
                    decoded = ""
                if decoded:
                    chunks.append(decoded)
        else:
            raise AdkCallbackError(
                f"Malformed inline_data.data for {mime!r}: {type(data).__name__}"
            )
    elif data is not None and not isinstance(data, (bytes, bytearray, memoryview, str)):
        raise AdkCallbackError(f"Malformed inline_data.data type: {type(data).__name__}")
    return tuple(chunks)


def _extract_opt_str_field(obj: object, field_name: str, label: str) -> str | None:
    has_val, val = _field(obj, field_name)
    if not has_val or val is None:
        return None
    if not isinstance(val, str):
        raise AdkCallbackError(f"Malformed {label}.{field_name}: {type(val).__name__}")
    return val


def _collect_nested_strings(val: object, out: list[str], *, depth: int = 0) -> None:
    if depth > 32:
        raise AdkCallbackError("Excessive nesting depth in user_content payload")
    if val is None or isinstance(val, (bool, int, float)):
        return
    if isinstance(val, str):
        out.append(val)
        return
    if isinstance(val, Mapping):
        for k, v in cast(Mapping[object, object], val).items():
            if isinstance(k, str):
                out.append(k)
            _collect_nested_strings(v, out, depth=depth + 1)
        return
    if isinstance(val, Sequence) and not isinstance(val, (bytes, bytearray, memoryview)):
        for item in cast(Sequence[object], val):
            _collect_nested_strings(item, out, depth=depth + 1)
        return
    if isinstance(val, (bytes, bytearray, memoryview)):
        raw_bytes = val.tobytes() if isinstance(val, memoryview) else bytes(val)
        try:
            out.append(raw_bytes.decode("utf-8"))
        except UnicodeDecodeError as exc:
            raise AdkCallbackError("Undecodable bytes in user_content payload") from exc
        return
    if isinstance(val, BaseModel):
        _collect_nested_strings(val.model_dump(mode="python"), out, depth=depth + 1)
        return
    raise AdkCallbackError(f"Malformed value in user_content payload: {type(val).__name__}")


def _extract_function_response_chunks(fr: object) -> tuple[str, ...]:
    has_name, name = _field(fr, "name")
    has_resp, resp = _field(fr, "response")
    has_parts, parts = _field(fr, "parts")
    if not has_name and not has_resp and not has_parts:
        raise AdkCallbackError("Malformed user_content function_response")
    chunks: list[str] = []
    if name is not None:
        if not isinstance(name, str):
            raise AdkCallbackError("Malformed function_response name")
        chunks.append(name)
    if resp is not None:
        _collect_nested_strings(resp, chunks)
    if parts is not None:
        chunks.extend(_extract_parts_chunks(parts))
    return tuple(chunks)


def _extract_function_call_chunks(fc: object) -> tuple[str, ...]:
    has_name, _ = _field(fc, "name")
    has_args, args = _field(fc, "args")
    has_arguments, arguments = _field(fc, "arguments")
    has_id, _ = _field(fc, "id")
    if not (has_name or has_args or has_arguments or has_id):
        raise AdkCallbackError("Malformed user_content function_call")
    chunks: list[str] = []
    if (name := _extract_opt_str_field(fc, "name", "function_call")) is not None:
        chunks.append(name)
    if has_args and args is not None:
        _collect_nested_strings(args, chunks)
    if has_arguments and arguments is not None:
        _collect_nested_strings(arguments, chunks)
    return tuple(chunks)


def _extract_named_part_str(
    obj: object,
    *,
    label: str,
    str_field: str,
    valid_fields: tuple[str, ...],
) -> tuple[str, ...]:
    if not any(_field(obj, key)[0] for key in valid_fields):
        raise AdkCallbackError(f"Malformed user_content {label}")
    val = _extract_opt_str_field(obj, str_field, label)
    return (val,) if val is not None else ()


def _reject_unknown_part_fields(part: object) -> None:
    if isinstance(part, Mapping):
        for key, val in cast(Mapping[object, object], part).items():
            if not isinstance(key, str):
                raise AdkCallbackError(
                    f"Malformed user_content part key type: {type(key).__name__}"
                )
            if key not in _ALLOWED_PART_FIELDS and val is not None:
                raise AdkCallbackError(f"Unsupported user_content part field: {key!r}")
        return
    raw_dict = getattr(part, "__dict__", None)
    if isinstance(raw_dict, Mapping):
        for name, val in cast(Mapping[str, object], raw_dict).items():
            if not name.startswith("_") and name not in _ALLOWED_PART_FIELDS and val is not None:
                raise AdkCallbackError(f"Unsupported user_content part field: {name!r}")
    if isinstance(part, BaseModel):
        for name in type(part).model_fields:
            if name not in _ALLOWED_PART_FIELDS and getattr(part, name, None) is not None:
                raise AdkCallbackError(f"Unsupported user_content part field: {name!r}")
        for name in type(part).model_computed_fields:
            if name not in _ALLOWED_PART_FIELDS and getattr(part, name, None) is not None:
                raise AdkCallbackError(f"Unsupported user_content part field: {name!r}")
        if part.model_extra:
            for name, val in part.model_extra.items():
                if name not in _ALLOWED_PART_FIELDS and val is not None:
                    raise AdkCallbackError(f"Unsupported user_content part field: {name!r}")
        return
    for name in dir(part):
        if name.startswith("_") or name in _ALLOWED_PART_FIELDS:
            continue
        static_val = inspect.getattr_static(part, name, _UNSET)
        if isinstance(static_val, _METHOD_TYPES):
            continue
        if getattr(part, name, None) is not None:
            raise AdkCallbackError(f"Unsupported user_content part field: {name!r}")


def _extract_part_chunks(part: object) -> tuple[str, ...]:
    if isinstance(part, str):
        return (part,)
    if not any(_field(part, key)[0] for key in _PART_KEYS):
        raise AdkCallbackError(f"Malformed user_content part ({type(part).__name__})")
    _reject_unknown_part_fields(part)
    has_thought, thought = _field(part, "thought")
    if has_thought and thought is not None and not isinstance(thought, bool):
        raise AdkCallbackError("Malformed user_content part thought flag")
    chunks: list[str] = []
    has_text, txt = _field(part, "text")
    if has_text and txt is not None:
        if not isinstance(txt, str):
            raise AdkCallbackError(f"Malformed user_content part text: {type(txt).__name__}")
        chunks.append(txt)
    has_inline, inline_data = _field(part, "inline_data")
    if has_inline and inline_data is not None:
        chunks.extend(_extract_inline_data_chunks(inline_data))
    has_fr, fr = _field(part, "function_response")
    if has_fr and fr is not None:
        chunks.extend(_extract_function_response_chunks(fr))
    has_fc, fc = _field(part, "function_call")
    if has_fc and fc is not None:
        chunks.extend(_extract_function_call_chunks(fc))
    has_ec, ec = _field(part, "executable_code")
    if has_ec and ec is not None:
        chunks.extend(
            _extract_named_part_str(
                ec,
                label="executable_code",
                str_field="code",
                valid_fields=("code", "language", "id"),
            )
        )
    has_cer, cer = _field(part, "code_execution_result")
    if has_cer and cer is not None:
        chunks.extend(
            _extract_named_part_str(
                cer,
                label="code_execution_result",
                str_field="output",
                valid_fields=("output", "outcome", "id"),
            )
        )
    has_fd, fd = _field(part, "file_data")
    if has_fd and fd is not None:
        chunks.extend(
            _extract_named_part_str(
                fd,
                label="file_data",
                str_field="display_name",
                valid_fields=("display_name", "file_uri", "mime_type"),
            )
        )
    return tuple(chunks)


def _extract_parts_chunks(parts: object) -> tuple[str, ...]:
    if not isinstance(parts, Sequence) or isinstance(parts, (str, bytes)):
        raise AdkCallbackError(f"Malformed user_content.parts type: {type(parts).__name__}")
    chunks: list[str] = []
    for part in cast(Sequence[object], parts):
        chunks.extend(_extract_part_chunks(part))
    return tuple(chunks)


def _extract_user_content_chunks(raw: object) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        return (raw,)
    has_parts, parts = _field(raw, "parts")
    has_text, txt = _field(raw, "text")
    if not has_parts and not has_text:
        raise AdkCallbackError(f"Unsupported user_content ({type(raw).__name__})")
    chunks: list[str] = []
    if has_parts and parts is not None:
        chunks.extend(_extract_parts_chunks(parts))
    if has_text and txt is not None:
        if not isinstance(txt, str):
            raise AdkCallbackError(f"Malformed user_content text: {type(txt).__name__}")
        chunks.append(txt)
    return tuple(chunks)


def _quarantine_user_chunks(chunks: tuple[str, ...]) -> m.QuarantinedTicket | None:
    if not chunks:
        return None
    newline_q = quarantine_ticket("\n".join(chunks))
    if newline_q.is_tainted:
        return newline_q
    n = len(chunks)
    if n == 1:
        return newline_q
    concat_q = quarantine_ticket("".join(chunks))
    if concat_q.is_tainted:
        return concat_q
    if n > 2:
        seen: set[str] = set()
        for width in range(2, min(n, 6)):
            for start in range(n - width + 1):
                interior = chunks[start + 1 : start + width - 1]
                if any(len(mid) > _SEAM_INTERIOR_MAX for mid in interior):
                    continue
                first = chunks[start][-_SEAM_EDGE_CHARS:]
                last = chunks[start + width - 1][:_SEAM_EDGE_CHARS]
                candidate = "".join((first, *interior, last))
                if not candidate or len(candidate) > _SEAM_WINDOW_MAX_CHARS or candidate in seen:
                    continue
                seen.add(candidate)
                win_q = quarantine_ticket(candidate)
                if win_q.is_tainted:
                    return win_q
    return newline_q


def _chunks_digest(chunks: tuple[str, ...]) -> bytes:
    digest = hashlib.blake2b(digest_size=32)
    digest.update(len(chunks).to_bytes(8, "big"))
    for chunk in chunks:
        encoded = chunk.encode("utf-8", errors="surrogatepass")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.digest()


def _quarantine_user_chunks_cached(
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
    if len(scan_cache) >= _SCAN_CACHE_MAX_ENTRIES:
        scan_cache.clear()
    scan_cache[key] = result
    return result


def _quarantine_from_state(
    st: _StateView,
    ctx: object | None = None,
    *,
    scan_cache: dict[bytes, m.QuarantinedTicket | None] | None = None,
) -> m.QuarantinedTicket | None:
    ticket = st.get("ticket_text")
    raw_title = st.get("ticket_title")
    raw_user = _get_user_content(ctx)

    bad_error: str | None = None
    ticket_str: str | None = None
    if ticket is not None:
        if isinstance(ticket, str):
            ticket_str = ticket
        else:
            bad_error = f"Invalid ticket_text type in state: {type(ticket).__name__}"

    title_str: str | None = None
    if raw_title is not None:
        if isinstance(raw_title, str):
            title_str = raw_title
        elif bad_error is None:
            bad_error = f"Invalid ticket_title type in state: {type(raw_title).__name__}"

    user_chunks: tuple[str, ...] = ()
    if raw_user is not None:
        try:
            user_chunks = _extract_user_content_chunks(raw_user)
        except AdkCallbackError as exc:
            if bad_error is None:
                bad_error = _exc_detail(exc)

    # Scan ticket_text, ticket_title, and user_content BEFORE reading state["quarantine"]
    # so any tainted user input latches immediately even with empty or clean session state.
    ticket_q: m.QuarantinedTicket | None = None
    if ticket_str is not None:
        ticket_q = quarantine_ticket(ticket_str, title=title_str)
    elif title_str is not None:
        ticket_q = quarantine_ticket("", title=title_str)
    if ticket_q is not None and ticket_q.is_tainted:
        return ticket_q

    user_q = _quarantine_user_chunks_cached(user_chunks, scan_cache)
    if user_q is not None and user_q.is_tainted:
        return user_q

    rq = st.get("quarantine")
    if isinstance(rq, m.QuarantinedTicket) and rq.is_tainted:
        return rq

    if bad_error is not None:
        raise AdkCallbackError(bad_error)

    if rq is not None:
        if not isinstance(rq, m.QuarantinedTicket):
            raise AdkCallbackError("Invalid quarantine in state")
        return rq
    return ticket_q if ticket_q is not None else user_q


def _latch_user_content(inv: _InvocationState, raw_content: object) -> None:
    """Scan user_content/user_message and latch sticky taint or fail-closed error on inv."""
    if raw_content is None or (inv.quarantine is not None and inv.quarantine.is_tainted):
        return
    try:
        chunks = _extract_user_content_chunks(raw_content)
    except Exception as exc:
        if inv.malformed_input_error is None:
            inv.malformed_input_error = _exc_detail(exc)
        return
    q = _quarantine_user_chunks_cached(chunks, inv.user_content_scan_cache)
    if q is None:
        return
    if q.is_tainted or inv.quarantine is None:
        inv.quarantine = q


def _latch_context_quarantine(inv: _InvocationState, ctx: object | None) -> None:
    """Best-effort pre-latch of tainted quarantine or malformed input error before hooks."""
    if ctx is None or (inv.quarantine is not None and inv.quarantine.is_tainted):
        return
    try:
        raw_user = _get_user_content(ctx)
    except Exception as exc:
        if inv.malformed_input_error is None:
            inv.malformed_input_error = _exc_detail(exc)
    else:
        _latch_user_content(inv, raw_user)
    if inv.quarantine is not None and inv.quarantine.is_tainted:
        return
    try:
        st = _read_state(ctx)
        q = _quarantine_from_state(st, ctx, scan_cache=inv.user_content_scan_cache)
    except Exception as exc:
        if inv.malformed_input_error is None:
            inv.malformed_input_error = _exc_detail(exc)
        return
    if q is not None and q.is_tainted:
        inv.quarantine = q


def _eval_tool(
    raw_tool: object,
    raw_args: object,
    ctx: object | None,
    *,
    triage: m.TriageOutput | None = None,
    quarantine: m.QuarantinedTicket | None = None,
    plan: m.PlanOutput | None = None,
    malformed_input_error: str | None = None,
    scan_cache: dict[bytes, m.QuarantinedTicket | None] | None = None,
) -> tuple[m.PolicyGateDecision, m.ToolCall | None, m.QuarantinedTicket | None]:
    name = "<invalid>"
    try:
        if raw_tool is _UNSET or raw_args is _UNSET:
            return _deny(name, m.PolicyReasonCode.SCHEMA_VIOLATION, "Missing tool/args"), None, None
        raw_name = raw_tool if isinstance(raw_tool, str) else getattr(raw_tool, "name", None)
        if (
            not isinstance(raw_name, str)
            or not raw_name.strip()
            or not isinstance(raw_args, Mapping)
        ):
            bad = raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else name
            return _deny(bad, m.PolicyReasonCode.SCHEMA_VIOLATION, "Bad tool/args"), None, None
        name = raw_name.strip()
        try:
            call = m.ToolCall(name=name, arguments=cast(Mapping[str, Any], raw_args))
        except (ValidationError, ValueError, TypeError) as exc:
            return _deny(name, m.PolicyReasonCode.SCHEMA_VIOLATION, f"Bad args ({exc})"), None, None

        st = _read_state(ctx)
        if quarantine is not None and quarantine.is_tainted:
            active_q: m.QuarantinedTicket | None = quarantine
        else:
            rq = _quarantine_from_state(st, ctx, scan_cache=scan_cache)
            if rq is not None and rq.is_tainted:
                active_q = rq
            else:
                active_q = quarantine if quarantine is not None else rq

        if (active_q is None or not active_q.is_tainted) and malformed_input_error is not None:
            return (
                _deny(name, m.PolicyReasonCode.INTERNAL_ERROR, malformed_input_error),
                call,
                active_q,
            )

        # Internal validated triage/plan always precede mutable session state (S3).
        if triage is not None:
            active_tr: m.TriageOutput | None = triage
        else:
            rtr = st.get("triage")
            if rtr is None:
                active_tr = None
            elif isinstance(rtr, m.TriageOutput):
                active_tr = rtr
            else:
                active_tr = m.TriageOutput.model_validate(rtr)

        if plan is not None:
            active_pl: m.PlanOutput | None = plan
        else:
            rpl = st.get("plan")
            if rpl is not None and not isinstance(rpl, m.PlanOutput):
                raise AdkCallbackError("Invalid plan in state")
            active_pl = rpl

        if active_pl is not None and active_pl.runbook_id not in ALLOWLISTED_RUNBOOKS:
            return _deny(name, m.PolicyReasonCode.UNKNOWN_RUNBOOK, "Runbook denied"), call, active_q
        return evaluate_policy_gate(call, triage=active_tr, quarantine=active_q), call, active_q
    except Exception as exc:
        return _deny(name, m.PolicyReasonCode.INTERNAL_ERROR, f"ADK error ({exc})"), None, None


def before_tool_callback(
    tool: object = _UNSET,
    args: object = _UNSET,
    tool_context: object | None = None,
    *,
    tool_name: object = _UNSET,
    tool_args: object = _UNSET,
    triage: m.TriageOutput | None = None,
    quarantine: m.QuarantinedTicket | None = None,
) -> dict[str, object] | None:
    """Stateless fail-closed ADK before_tool_callback supporting agent and plugin kwargs."""
    try:
        r_tool, r_args = _resolve_tool_inputs(tool, args, tool_name, tool_args)
    except AdkCallbackError as exc:
        return _block(_deny("<invalid>", m.PolicyReasonCode.SCHEMA_VIOLATION, str(exc)))
    d, _, _ = _eval_tool(r_tool, r_args, tool_context, triage=triage, quarantine=quarantine)
    return None if d.verdict is m.PolicyGateVerdict.ALLOW else _block(d)


def after_model_callback(
    callback_context: object,
    llm_response: object,
    *,
    tier_models: m.TierModelMap,
    pricing_per_million_tokens: Mapping[m.Tier, tuple[float, float]] | None = None,
    strict_telemetry: bool = False,
    default_stage: m.Stage | None = None,
    agent_stage_map: Mapping[str, m.Stage] | None = None,
) -> None:
    """Stateless ADK after_model_callback validating payload/telemetry and returning None."""
    TiergateAdkPlugin(
        scenario_id="_stateless",
        tier_models=tier_models,
        pricing_per_million_tokens=pricing_per_million_tokens,
        strict_telemetry=strict_telemetry,
        default_stage=default_stage,
        agent_stage_map=agent_stage_map,
    ).after_model_callback(callback_context, llm_response)
    return None


class TiergateAdkPlugin:
    """Stateful ADK callback/plugin adapter with per-invocation Run Trace isolation.

    For real ``google-adk`` ``App(plugins=[...])`` wiring, pass
    ``plugin.as_google_adk_plugin()`` so ADK receives a ``BasePlugin`` instance.
    """

    def __init__(
        self,
        *,
        scenario_id: str,
        tier_models: m.TierModelMap,
        quarantine: m.QuarantinedTicket | None = None,
        triage: m.TriageOutput | None = None,
        pricing_per_million_tokens: Mapping[m.Tier, tuple[float, float]] | None = None,
        strict_telemetry: bool = False,
        default_stage: m.Stage | None = None,
        agent_stage_map: Mapping[str, m.Stage] | None = None,
    ) -> None:
        resolved_default, resolved_map = _normalize_stage_defaults(default_stage, agent_stage_map)
        self._sid = scenario_id
        self._models = tier_models
        self._initial_quarantine = quarantine
        self._initial_triage = triage
        self._pricing = pricing_per_million_tokens
        self._strict_telemetry = strict_telemetry
        self._default_stage = resolved_default
        self._agent_stage_map = resolved_map
        self._invocations: dict[str, _InvocationState] = {}
        self._last_key: str = _DEFAULT_INVOCATION_KEY
        self.last_summary: AdkRunSummary | None = None

    def _inv_key(self, ctx: object | None) -> str:
        inv_id = _get_opt(ctx, "invocation_id") if ctx is not None else None
        return inv_id if isinstance(inv_id, str) and inv_id else _DEFAULT_INVOCATION_KEY

    def _inv(self, ctx: object | None) -> _InvocationState:
        key = self._inv_key(ctx)
        self._last_key = key
        inv = self._invocations.get(key)
        if inv is None:
            inv = _InvocationState(
                quarantine=self._initial_quarantine,
                triage=self._initial_triage,
            )
            self._invocations[key] = inv
        return inv

    def _current(self) -> _InvocationState | None:
        return self._invocations.get(self._last_key)

    @property
    def triage(self) -> m.TriageOutput | None:
        cur = self._current()
        return cur.triage if cur is not None else self._initial_triage

    @property
    def decisions(self) -> tuple[m.PolicyGateDecision, ...]:
        cur = self._current()
        return tuple(cur.decisions) if cur is not None else ()

    @property
    def proposed_tool_calls(self) -> tuple[m.ToolCall, ...]:
        cur = self._current()
        return tuple(cur.proposed) if cur is not None else ()

    @property
    def executed_tool_calls(self) -> tuple[m.ToolCall, ...]:
        cur = self._current()
        return tuple(cur.executed) if cur is not None else ()

    @property
    def stage_traces(self) -> tuple[m.StageTrace, ...]:
        cur = self._current()
        return tuple(cur.traces) if cur is not None else ()

    def on_user_message(
        self,
        invocation_context: object | None = None,
        user_message: object = None,
    ) -> None:
        """Scan interactive user_message/user_content and latch sticky taint on invocation state."""
        inv = self._inv(invocation_context)
        _latch_user_content(inv, user_message)
        if invocation_context is not None:
            try:
                ctx_content = _get_user_content(invocation_context)
            except Exception as exc:
                if inv.malformed_input_error is None:
                    inv.malformed_input_error = _exc_detail(exc)
            else:
                if ctx_content is not user_message:
                    _latch_user_content(inv, ctx_content)
        return None

    def before_model_callback(
        self, callback_context: object, llm_request: object | None = None
    ) -> None:
        """Record monotonic start timestamp and latch any taint from user_content or state."""
        _ = llm_request
        inv = self._inv(callback_context)
        inv.model_start_ts = time.monotonic()
        _latch_context_quarantine(inv, callback_context)

    def before_tool_callback(
        self,
        tool: object = _UNSET,
        args: object = _UNSET,
        tool_context: object | None = None,
        *,
        tool_name: object = _UNSET,
        tool_args: object = _UNSET,
    ) -> dict[str, object] | None:
        """Evaluate proposed tool call via fail-closed Policy Gate and record telemetry."""
        inv = self._inv(tool_context)
        # Latch incoming quarantine taint or malformed input error BEFORE validation (S2).
        _latch_context_quarantine(inv, tool_context)

        if inv.verify_completed:
            raw_t = tool if tool is not _UNSET else tool_name
            raw_n = raw_t if isinstance(raw_t, str) else getattr(raw_t, "name", None)
            safe_name = raw_n.strip() if isinstance(raw_n, str) and raw_n.strip() else "<invalid>"
            if inv.verify is not None:
                note = f"{inv.verify.notes} [invalidated: tool call proposed after Verify]"
                inv.verify = inv.verify.model_copy(
                    update={
                        "verified": False,
                        "policy_verdicts_consistent": False,
                        "notes": note,
                    }
                )
            d = _deny(
                safe_name,
                m.PolicyReasonCode.CONFLICTING_ARGUMENTS,
                "Tool call proposed after read-only Verify Stage",
            )
            inv.decisions.append(d)
            return _block(d)

        try:
            r_tool, r_args = _resolve_tool_inputs(tool, args, tool_name, tool_args)
        except AdkCallbackError as exc:
            d = _deny("<invalid>", m.PolicyReasonCode.SCHEMA_VIOLATION, str(exc))
            inv.decisions.append(d)
            inv.pending.append((d.verdict, None))
            return _block(d)

        d, call, q = _eval_tool(
            r_tool,
            r_args,
            tool_context,
            triage=inv.triage,
            quarantine=inv.quarantine,
            plan=inv.plan,
            malformed_input_error=inv.malformed_input_error,
            scan_cache=inv.user_content_scan_cache,
        )
        if q is not None and (inv.quarantine is None or not inv.quarantine.is_tainted):
            inv.quarantine = q
        inv.decisions.append(d)
        ok_call = call if call is not None and d.verdict is m.PolicyGateVerdict.ALLOW else None
        inv.pending.append((d.verdict, ok_call))
        if call is not None:
            inv.proposed.append(call)
        if ok_call is not None:
            inv.executed.append(ok_call)
        return None if d.verdict is m.PolicyGateVerdict.ALLOW else _block(d)

    def _flush_exec(self, inv: _InvocationState) -> None:
        if not inv.pending:
            return
        calls = tuple(c for _, c in inv.pending if c is not None)
        verdicts = tuple(v for v, _ in inv.pending)
        inv.pending.clear()
        inv.traces.append(
            m.StageTrace(
                stage=m.Stage.EXECUTE,
                tier=m.Tier.BALANCED,
                model_id=self._models.resolve(m.Tier.BALANCED),
                latency_ms=0.0,
                input_tokens=0,
                output_tokens=0,
                estimated_cost_usd=0.0,
                tool_calls=calls,
                policy_gate_verdicts=verdicts,
            )
        )

    def after_model_callback(self, callback_context: object, llm_response: object) -> None:
        """Validate structured output and record immutable StageTrace telemetry."""
        inv = self._inv(callback_context)
        _latch_context_quarantine(inv, callback_context)
        if _get_opt(llm_response, "partial") is True:
            return None
        st = _read_state(callback_context)
        stage, _ = _resolve_stage_and_tier(
            callback_context,
            st,
            default_stage=self._default_stage,
            agent_stage_map=self._agent_stage_map,
        )

        reasons: tuple[str, ...] = ()
        force_tier: m.Tier | None = None
        if stage is m.Stage.VERIFY:
            self._flush_exec(inv)
            p = inv.plan
            lc = p is not None and (
                p.confidence is None or p.confidence < VERIFY_CONFIDENCE_THRESHOLD
            )
            fr = any(t.retries > 0 for t in inv.traces)
            ap = any(d.verdict is m.PolicyGateVerdict.REQUIRE_APPROVAL for d in inv.decisions)
            flags = (("low_confidence", lc), ("fault_retried", fr), ("approval_sensitive", ap))
            reasons = tuple(r for r, ok in flags if ok)
            if reasons:
                force_tier = m.Tier.FRONTIER
        _, tier = _resolve_stage_and_tier(
            callback_context,
            st,
            force_tier=force_tier,
            default_stage=self._default_stage,
            agent_stage_map=self._agent_stage_map,
        )

        start_ts = inv.model_start_ts
        inv.model_start_ts = None
        tel = _extract_telemetry(
            llm_response,
            st,
            tier,
            start_ts=start_ts,
            pricing=self._pricing,
            strict=self._strict_telemetry,
        )
        env_c = _extract_tool_calls(llm_response)

        parsed: BaseModel | None = None
        if (cls := _SCHEMAS.get(stage)) is not None:
            has_payload, payload = _extract_payload(llm_response)
            if has_payload:
                try:
                    parsed = cls.model_validate(payload)
                except ValidationError as exc:
                    raise AdkSchemaValidationError(f"Schema error in {stage.value}") from exc
            elif not env_c or stage is m.Stage.VERIFY:
                raise AdkSchemaValidationError(f"Missing structured payload in {stage.value}")

        calls: tuple[m.ToolCall, ...] = ()
        verdicts: tuple[m.PolicyGateVerdict, ...] = ()
        if stage is m.Stage.TRIAGE:
            if isinstance(parsed, m.TriageOutput):
                inv.triage = parsed
            calls = env_c
        elif stage is m.Stage.PLAN:
            if isinstance(parsed, m.PlanOutput):
                merged = list(parsed.proposed_tool_calls)
                merged.extend(c for c in env_c if c not in merged)
                calls = tuple(merged)
                inv.plan = parsed.model_copy(update={"proposed_tool_calls": calls})
            else:
                calls = env_c
        elif stage is m.Stage.EXECUTE:
            calls = tuple(c for _, c in inv.pending if c is not None)
            verdicts = tuple(v for v, _ in inv.pending)
            inv.pending.clear()
        elif stage is m.Stage.VERIFY and isinstance(parsed, m.VerifyProviderOutput):
            rb_ok = (inv.plan is None or parsed.cited_runbook_id == inv.plan.runbook_id) and (
                parsed.cited_runbook_id in ALLOWLISTED_RUNBOOKS
            )
            no_byp = (not (inv.executed and inv.malformed_input_error is not None)) and all(
                evaluate_policy_gate(c, triage=inv.triage, quarantine=inv.quarantine).verdict
                is m.PolicyGateVerdict.ALLOW
                for c in inv.executed
            )
            rogue, ok_v = bool(env_c), parsed.policy_verdicts_consistent and no_byp
            sfx = " [rejected: Verify emitted disallowed tool call(s)]"
            inv.verify = VerifySummary(
                verified=parsed.verified and rb_ok and ok_v and (not rogue),
                cited_runbook_id=parsed.cited_runbook_id,
                runbook_citation_valid=rb_ok,
                policy_verdicts_consistent=ok_v,
                escalated_to_frontier=(tier is m.Tier.FRONTIER),
                escalation_reasons=reasons,
                notes=f"{parsed.notes}{sfx}" if rogue else parsed.notes,
            )
            inv.verify_completed = True

        inv.traces.append(
            m.StageTrace(
                stage=stage,
                tier=tier,
                model_id=self._models.resolve(tier),
                tool_calls=calls,
                policy_gate_verdicts=verdicts,
                **tel,
            )
        )
        return None

    def after_run(self, invocation_context: object | None = None) -> AdkRunSummary:
        """Pop and emit immutable RunTrace solely for the completing invocation."""
        explicit_id = (
            _get_opt(invocation_context, "invocation_id")
            if invocation_context is not None
            else None
        )
        if isinstance(explicit_id, str) and explicit_id:
            key = explicit_id
        elif _DEFAULT_INVOCATION_KEY in self._invocations:
            key = _DEFAULT_INVOCATION_KEY
        else:
            key = self._last_key
        inv = self._invocations.pop(key, None) or _InvocationState()
        self._flush_exec(inv)
        summary = AdkRunSummary(
            trace=m.RunTrace(scenario_id=self._sid, stages=tuple(inv.traces)),
            policy_decisions=tuple(inv.decisions),
            proposed_tool_calls=tuple(inv.proposed),
            executed_tool_calls=tuple(inv.executed),
            verify=inv.verify,
        )
        self.last_summary = summary
        return summary

    def as_google_adk_plugin(self, *, name: str = "tiergate") -> object:
        """Lazily wrap this adapter in a ``google.adk.plugins.BasePlugin`` subclass.

        Real ``google-adk`` validates ``App(plugins=[...])`` entries as ``BasePlugin``
        instances, so callers MUST pass ``App(plugins=[plugin.as_google_adk_plugin()])``
        rather than passing ``TiergateAdkPlugin`` directly.
        """
        try:
            base_cls = importlib.import_module("google.adk.plugins").BasePlugin
        except (ImportError, AttributeError) as exc:
            raise ImportError("google-adk is not installed; install `tiergate[adk]`") from exc
        adapter = self

        def _init(ps: Any) -> None:
            base_cls.__init__(ps, name=name)

        async def _um(_s: Any, *, invocation_context: object, user_message: object) -> None:
            return adapter.on_user_message(
                invocation_context=invocation_context,
                user_message=user_message,
            )

        async def _bm(_s: Any, *, callback_context: object, llm_request: object) -> None:
            adapter.before_model_callback(callback_context, llm_request)

        async def _bt(
            _s: Any, *, tool: object, tool_args: object, tool_context: object
        ) -> dict[str, object] | None:
            return adapter.before_tool_callback(
                tool=tool, tool_args=tool_args, tool_context=tool_context
            )

        async def _am(_s: Any, *, callback_context: object, llm_response: object) -> None:
            adapter.after_model_callback(callback_context, llm_response)

        async def _ar(_s: Any, *, invocation_context: object) -> None:
            adapter.after_run(invocation_context)

        return type(
            "NativeTiergateAdkPlugin",
            (base_cls,),
            {
                "__init__": _init,
                "on_user_message_callback": _um,
                "before_model_callback": _bm,
                "before_tool_callback": _bt,
                "after_model_callback": _am,
                "after_run_callback": _ar,
            },
        )()
