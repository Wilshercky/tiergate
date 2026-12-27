"""ADK LlmResponse parsing, Stage/Tier resolution, and telemetry accounting (ADR-0003)."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping, Sequence
from datetime import timedelta
from types import MappingProxyType
from typing import Any, cast

from pydantic import BaseModel, ConfigDict, ValidationError

from tiergate import models as m
from tiergate.audit import AuditEvent
from tiergate.context import models as cm

UNSET = object()
_STAGES: Mapping[str, m.Stage] = MappingProxyType({s.value.lower(): s for s in m.Stage})
STAGE_SCHEMAS: Mapping[m.Stage, type[BaseModel]] = MappingProxyType(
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
    context_guard: cm.ContextGuardResult | None = None
    audit_events: tuple[AuditEvent, ...] = ()

    def canonical_json(self) -> str:
        return self.trace.canonical_json()

    def trace_hash(self) -> str:
        return self.trace.trace_hash()


class StateView:
    """Read-only facade over Mapping, ADK State (.to_dict()), or duck-typed State."""

    def __init__(self, mp: Mapping[str, object] | None = None, *, duck: object | None = None):
        self._map, self._duck = mp, duck

    def contains(self, key: str) -> bool:
        src = self._map if self._map is not None else cast(Any, self._duck)
        return src is not None and key in src

    def get(self, key: str, default: object = None) -> object:
        if self._map is not None:
            return self._map.get(key, default)
        return cast(Any, self._duck)[key] if self.contains(key) else default


def read_state(ctx: object | None) -> StateView:
    """Read context.state fail-closed: only ctx=None is empty; corrupted contexts raise."""
    if ctx is None or isinstance(ctx, Mapping):
        return StateView(MappingProxyType({}) if ctx is None else cast(Mapping[str, object], ctx))
    if not hasattr(ctx, "state"):
        raise AdkCallbackError(f"Corrupted context missing .state ({type(ctx).__name__})")
    if (raw := cast(object, cast(Any, ctx).state)) is None:
        raise AdkCallbackError("Corrupted context: .state is None")
    if isinstance(raw, Mapping):
        return StateView(cast(Mapping[str, object], raw))
    if callable(td := getattr(raw, "to_dict", None)):
        if not isinstance(data := td(), Mapping):
            raise AdkCallbackError(f"State.to_dict() must return Mapping, got {type(data)}")
        return StateView(cast(Mapping[str, object], data))
    if all(hasattr(raw, a) for a in ("__contains__", "__getitem__")) and callable(
        getattr(raw, "get", None)
    ):
        return StateView(None, duck=raw)
    raise AdkCallbackError(f"Unsupported context.state type: {type(raw).__name__}")


def get_opt(obj: object, *keys: str) -> object:
    return next((v for k in keys for ok, v in (get_field(obj, k),) if ok and v is not None), None)


def get_field(obj: object, key: str) -> tuple[bool, object]:
    if isinstance(obj, StateView):
        return (True, obj.get(key)) if obj.contains(key) else (False, None)
    if isinstance(obj, Mapping):
        mp = cast(Mapping[str, object], obj)
        return (key in mp, mp.get(key))
    return (True, getattr(obj, key)) if hasattr(obj, key) else (False, None)


def _lookup_field(sources: tuple[object, ...], *keys: str) -> object:
    saw_none = False
    for src in (s for s in sources if s is not None):
        for key in keys:
            present, val = get_field(src, key)
            if present and val is not None:
                return val
            saw_none = saw_none or present
    return None if saw_none else UNSET


def exc_detail(exc: Exception) -> str:
    return str(exc).strip() or type(exc).__name__


def _num(val: object, name: str, *, is_int: bool = False) -> float | int:
    if isinstance(val, bool) or not isinstance(val, int if is_int else (int, float)):
        raise AdkTelemetryError(f"Invalid telemetry {name!r}")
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


def deny_decision(name: str, code: m.PolicyReasonCode, detail: str) -> m.PolicyGateDecision:
    return m.PolicyGateDecision(
        tool_name=name, verdict=m.PolicyGateVerdict.DENY, reason_code=code, detail=detail
    )


def block_payload(d: m.PolicyGateDecision) -> dict[str, object]:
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


def extract_payload(resp: object) -> tuple[bool, object]:
    if (out := get_opt(resp, "output")) is not None:
        return True, out.model_dump(mode="json") if isinstance(out, BaseModel) else out
    text, parts = get_opt(resp, "text"), get_opt(get_opt(resp, "content"), "parts")
    if text is None and isinstance(parts, Sequence) and not isinstance(parts, (str, bytes)):
        texts = [
            t
            for p in cast(Sequence[object], parts)
            if get_opt(p, "thought") is not True and isinstance(t := get_opt(p, "text"), str)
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


def extract_tool_calls(resp: object) -> tuple[m.ToolCall, ...]:
    calls: list[m.ToolCall] = []
    if isinstance(rc := get_opt(resp, "tool_calls"), Sequence) and not isinstance(rc, (str, bytes)):
        try:
            for it in cast(Sequence[object], rc):
                c = it if isinstance(it, m.ToolCall) else m.ToolCall.model_validate(it)
                if c not in calls:
                    calls.append(c)
        except ValidationError as exc:
            raise AdkSchemaValidationError("Malformed tool_calls in llm_response") from exc
    parts = get_opt(get_opt(resp, "content"), "parts")
    if isinstance(parts, Sequence) and not isinstance(parts, (str, bytes)):
        for part in cast(Sequence[object], parts):
            if (fn := get_opt(part, "function_call")) is None:
                continue
            fa = get_opt(fn, "args", "arguments")
            try:
                c = m.ToolCall(
                    name=cast(str, get_opt(fn, "name")),
                    arguments=cast(Mapping[str, Any], {} if fa is None else fa),
                )
            except (ValidationError, ValueError, TypeError) as exc:
                raise AdkSchemaValidationError("Malformed function_call in llm_response") from exc
            if c not in calls:
                calls.append(c)
    return tuple(calls)


def _resolve_tok(
    ds: tuple[object, ...], usage: object | None, dk: str, uk: str, *, strict: bool
) -> int:
    direct = _lookup_field(ds, dk)
    if direct is not UNSET and direct is not None:
        return int(_num(direct, dk, is_int=True))
    if usage is not None and (uv := _lookup_field((usage,), uk, dk)) is not UNSET:
        return 0 if uv is None else int(_num(uv, dk, is_int=True))
    if direct is None or strict:
        raise AdkTelemetryError(f"Missing or invalid numeric telemetry {dk!r}")
    return 0


def _req_zero(strict: bool, name: str) -> float:
    if strict:
        raise AdkTelemetryError(f"Missing numeric telemetry {name!r}")
    return 0.0


def extract_telemetry(
    resp: object,
    st: StateView,
    tier: m.Tier,
    *,
    start_ts: float | None = None,
    pricing: Mapping[m.Tier, tuple[float, float]] | None = None,
    strict: bool = False,
) -> dict[str, Any]:
    usage, custom = get_opt(resp, "usage_metadata"), get_opt(resp, "custom_metadata")
    ds, als = (resp, custom, st), (resp, usage, custom, st)
    in_tok = _resolve_tok(ds, usage, "input_tokens", "prompt_token_count", strict=strict)
    out_tok = _resolve_tok(ds, usage, "output_tokens", "candidates_token_count", strict=strict)
    lat_r, cost_r, ret_r = (
        _lookup_field(als, k) for k in ("latency_ms", "estimated_cost_usd", "retries")
    )
    if lat_r is not UNSET:
        lat = float(_num(lat_r, "latency_ms"))
    elif start_ts is not None:
        lat = round(max(0.0, (time.monotonic() - start_ts) * 1000.0), 10)
    else:
        lat = _req_zero(strict, "latency_ms")
    if cost_r is not UNSET:
        cost = float(_num(cost_r, "estimated_cost_usd"))
    elif pricing is not None and tier in pricing:
        ir = float(_num(pricing[tier][0], "pricing_input_rate"))
        or_ = float(_num(pricing[tier][1], "pricing_output_rate"))
        try:
            cost = round((in_tok * ir + out_tok * or_) / 1_000_000.0, 10)
        except OverflowError as exc:
            raise AdkTelemetryError("Overflow computing 'estimated_cost_usd'") from exc
        if not math.isfinite(cost):
            raise AdkTelemetryError("Non-finite computed 'estimated_cost_usd'")
    else:
        cost = _req_zero(strict, "estimated_cost_usd")
    return {
        "latency_ms": lat,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "estimated_cost_usd": cost,
        "retries": 0 if ret_r is UNSET else int(_num(ret_r, "retries", is_int=True)),
    }


def normalize_stage_defaults(
    default_stage: m.Stage | None, agent_stage_map: Mapping[str, m.Stage] | None
) -> tuple[m.Stage | None, Mapping[str, m.Stage]]:
    if default_stage is not None and not isinstance(default_stage, m.Stage):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise AdkCallbackError(f"default_stage must be Stage, got {type(default_stage).__name__}")
    if agent_stage_map is None:
        return default_stage, MappingProxyType({})
    if not isinstance(agent_stage_map, Mapping):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise AdkCallbackError(f"agent_stage_map must be Mapping, got {type(agent_stage_map)}")
    norm: dict[str, m.Stage] = {}
    for rk, rs in agent_stage_map.items():
        if not isinstance(rk, str) or not rk.strip() or not isinstance(rs, m.Stage):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise AdkCallbackError(f"Invalid agent_stage_map entry: {rk!r} -> {rs!r}")
        if (key := rk.strip()) in norm:
            raise AdkCallbackError(f"Duplicate agent_stage_map key after stripping: {key!r}")
        norm[key] = rs
    return default_stage, MappingProxyType(norm)


def normalize_stage_tier_map(stm: Mapping[m.Stage, m.Tier] | None) -> Mapping[m.Stage, m.Tier]:
    if stm is None:
        return MappingProxyType({})
    if not isinstance(stm, Mapping):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise AdkCallbackError(f"stage_tier_map must be Mapping, got {type(stm)}")
    if not all(
        isinstance(k, m.Stage) and isinstance(v, m.Tier)
        for k, v in cast(Mapping[object, object], stm).items()
    ):
        raise AdkCallbackError("stage_tier_map keys must be Stage and values must be Tier")
    return MappingProxyType(dict(stm))


def normalize_hitl_ttl(raw: object) -> tuple[float | None, int | None]:
    if raw is None:
        return None, None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise AdkCallbackError("hitl_confirmation_ttl_seconds must be a finite positive number")
    try:
        val = float(raw)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError("must be finite and > 0")
        ttl_us = round(val * 1_000_000)
        timedelta(microseconds=ttl_us)
    except (OverflowError, TypeError, ValueError) as exc:
        raise AdkCallbackError("hitl_confirmation_ttl_seconds out of range") from exc
    return val, ttl_us


def _parse_stage(raw: object) -> m.Stage | None:
    if isinstance(raw, m.Stage):
        return raw
    return _STAGES.get(raw.strip().lower()) if isinstance(raw, str) else None


def resolve_stage_and_tier(
    ctx: object,
    st: StateView,
    *,
    force_tier: m.Tier | None = None,
    default_stage: m.Stage | None = None,
    agent_stage_map: Mapping[str, m.Stage] | None = None,
    fallback_stage: m.Stage | None = None,
    stage_tier_map: Mapping[m.Stage, m.Tier] | None = None,
) -> tuple[m.Stage, m.Tier]:
    rs = st.get("stage") if st.contains("stage") else get_opt(ctx, "stage")
    if st.contains("stage") or rs is not None:
        stage = _parse_stage(rs)
    elif isinstance(rs := get_opt(ctx, "agent_name"), str):
        nm = rs.strip()
        mp = agent_stage_map.get(nm) if agent_stage_map else None
        stage = mp or _STAGES.get(nm.lower()) or default_stage
    else:
        stage = default_stage if rs is None else None
    if stage is None:
        if fallback_stage is not None:
            stage = fallback_stage
        else:
            raise AdkCallbackError(f"Cannot resolve valid Stage ({rs!r})")
    rt = st.get("tier") if st.contains("tier") else get_opt(ctx, "tier")
    if rt is None or isinstance(rt, m.Tier):
        default_t = (
            stage_tier_map[stage]
            if stage_tier_map and stage in stage_tier_map
            else _TIERS.get(stage, m.Tier.BALANCED)
        )
        t = default_t if rt is None else rt
    elif isinstance(rt, str):
        try:
            t = m.Tier(rt.strip().lower())
        except ValueError as exc:
            raise AdkCallbackError(f"Invalid Tier value: {rt!r}") from exc
    else:
        raise AdkCallbackError(f"Invalid Tier type: {type(rt).__name__}")
    t = m.Tier.BALANCED if stage is m.Stage.VERIFY and t is m.Tier.FAST else t
    return stage, (force_tier if force_tier is not None else t)


def resolve_tool_inputs(
    tool: object, args: object, tool_name: object, tool_args: object
) -> tuple[object, object]:
    if tool is not UNSET and tool_name is not UNSET:
        raise AdkCallbackError("Ambiguous tool argument: specify either tool or tool_name")
    if args is not UNSET and tool_args is not UNSET:
        raise AdkCallbackError("Ambiguous args argument: specify either args or tool_args")
    return (tool if tool is not UNSET else tool_name), (args if args is not UNSET else tool_args)


def resolve_after_tool_inputs(
    t: object, a: object, resp: object, tn: object, ta: object, res: object
) -> tuple[object, object, object]:
    rt, ra = resolve_tool_inputs(t, a, tn, ta)
    if resp is not UNSET and res is not UNSET:
        raise AdkCallbackError("Ambiguous tool response: specify either tool_response or result")
    return rt, ra, (resp if resp is not UNSET else res)
