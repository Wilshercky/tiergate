"""Optional Google ADK callback and plugin adapter with offline Replay parity (ADR-0001)."""

from __future__ import annotations

import importlib
import json
import math
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, cast

from pydantic import BaseModel, ConfigDict, ValidationError

from tiergate import models as m
from tiergate.harness import VERIFY_CONFIDENCE_THRESHOLD
from tiergate.policy import ALLOWLISTED_RUNBOOKS, evaluate_policy_gate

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
    """Model telemetry missing, malformed, negative, or non-finite."""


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


def _get(obj: object, *keys: str) -> object:
    if isinstance(obj, Mapping):
        mp = cast(Mapping[str, object], obj)
        return next((mp[k] for k in keys if k in mp and mp[k] is not None), None)
    return next((v for k in keys if (v := getattr(obj, k, None)) is not None), None)


def _state(ctx: object | None) -> Mapping[str, object]:
    if isinstance(ctx, Mapping):
        return cast(Mapping[str, object], ctx)
    raw = cast(object, getattr(ctx, "state", None)) if ctx is not None else None
    if raw is not None and not isinstance(raw, Mapping):
        raise AdkCallbackError(f"Expected context.state mapping, got {type(raw).__name__}")
    return MappingProxyType({}) if raw is None else cast(Mapping[str, object], raw)


def _num(val: object, name: str, *, is_int: bool = False) -> float | int:
    if isinstance(val, bool) or (is_int and not isinstance(val, int)):
        raise AdkTelemetryError(f"Invalid telemetry {name!r}")
    if not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0:
        raise AdkTelemetryError(f"Non-finite or negative telemetry {name!r}")
    return int(val) if is_int else round(float(val), 10)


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


def _payload(resp: object) -> object:
    if (out := _get(resp, "output")) is not None:
        return out.model_dump(mode="json") if isinstance(out, BaseModel) else out
    text, parts = _get(resp, "text"), _get(_get(resp, "content"), "parts")
    if text is None and isinstance(parts, Sequence) and not isinstance(parts, (str, bytes)):
        seq = cast(Sequence[object], parts)
        text = "".join(t for p in seq if isinstance(t := _get(p, "text"), str)) or None
    if not isinstance(text, str):
        raise AdkSchemaValidationError("llm_response missing structured output or JSON text")
    try:
        return json.loads(text, parse_constant=_bad_json)
    except (json.JSONDecodeError, AdkSchemaValidationError) as exc:
        raise AdkSchemaValidationError(f"Malformed JSON in llm_response: {exc}") from exc


def _telemetry(resp: object, st: Mapping[str, object]) -> dict[str, Any]:
    srcs = tuple(s for s in (resp, _get(resp, "usage_metadata"), st) if s)
    ret: object = 0
    for s in srcs:
        if isinstance(s, Mapping) and "retries" in s:
            ret = cast(Mapping[str, object], s)["retries"]
            break
        if not isinstance(s, Mapping) and hasattr(s, "retries"):
            ret = cast(Any, s).retries
            break
    specs = (
        ("latency_ms", ("latency_ms",), False),
        ("input_tokens", ("input_tokens", "prompt_token_count"), True),
        ("output_tokens", ("output_tokens", "candidates_token_count"), True),
        ("estimated_cost_usd", ("estimated_cost_usd",), False),
    )
    out: dict[str, Any] = {
        k: _num(next((v for s in srcs if (v := _get(s, *ks)) is not None), None), k, is_int=is_i)
        for k, ks, is_i in specs
    }
    out["retries"] = _num(ret, "retries", is_int=True)
    return out


def _stage_tier(
    ctx: object, st: Mapping[str, object], def_t: m.Tier | None = None
) -> tuple[m.Stage, m.Tier]:
    rs = st["stage"] if "stage" in st else _get(ctx, "stage", "agent_name")
    stage = rs if isinstance(rs, m.Stage) else _STAGES.get(str(rs).strip().lower())
    if not isinstance(rs, (m.Stage, str)) or stage is None:
        raise AdkCallbackError(f"Cannot resolve valid Stage ({rs!r})")
    rt = st["tier"] if "tier" in st else _get(ctx, "tier")
    if rt is None:
        return stage, _TIERS.get(stage, m.Tier.BALANCED) if def_t is None else def_t
    if isinstance(rt, m.Tier):
        return stage, rt
    if not isinstance(rt, str):
        raise AdkCallbackError(f"Invalid Tier type: {type(rt).__name__}")
    try:
        return stage, m.Tier(rt.strip().lower())
    except ValueError as exc:
        raise AdkCallbackError(f"Invalid Tier value: {rt!r}") from exc


def _eval_tool(
    tool_name: object,
    args: object,
    ctx: object | None,
    triage: m.TriageOutput | None = None,
    quarantine: m.QuarantinedTicket | None = None,
    plan: m.PlanOutput | None = None,
) -> tuple[m.PolicyGateDecision, m.ToolCall | None, m.QuarantinedTicket | None]:
    name = "<invalid>"
    try:
        raw = tool_name if isinstance(tool_name, str) else getattr(tool_name, "name", None)
        if not isinstance(raw, str) or not raw.strip() or not isinstance(args, Mapping):
            bad = raw.strip() if isinstance(raw, str) and raw.strip() else name
            return _deny(bad, m.PolicyReasonCode.SCHEMA_VIOLATION, "Bad tool/args"), None, None
        name = raw.strip()
        try:
            call = m.ToolCall(name=name, arguments=cast(Mapping[str, Any], args))
        except (ValidationError, ValueError, TypeError) as exc:
            return _deny(name, m.PolicyReasonCode.SCHEMA_VIOLATION, f"Bad args ({exc})"), None, None
        st = _state(ctx)
        rq, rtr, rpl = st.get("quarantine"), st.get("triage"), st.get("plan")
        if rq is not None and not isinstance(rq, m.QuarantinedTicket):
            raise AdkCallbackError("Invalid quarantine in state")
        if rpl is not None and not isinstance(rpl, m.PlanOutput):
            raise AdkCallbackError("Invalid plan in state")
        aq = quarantine if (quarantine and quarantine.is_tainted) else (rq or quarantine)
        atr = (
            triage
            if rtr is None
            else (rtr if isinstance(rtr, m.TriageOutput) else m.TriageOutput.model_validate(rtr))
        )
        pl = rpl or plan
        if pl is not None and pl.runbook_id not in ALLOWLISTED_RUNBOOKS:
            return _deny(name, m.PolicyReasonCode.UNKNOWN_RUNBOOK, "Runbook denied"), call, aq
        return evaluate_policy_gate(call, triage=atr, quarantine=aq), call, aq
    except Exception as exc:
        return _deny(name, m.PolicyReasonCode.INTERNAL_ERROR, f"ADK error ({exc})"), None, None


def before_tool_callback(
    tool_name: object,
    args: object,
    tool_context: object | None = None,
    *,
    triage: m.TriageOutput | None = None,
    quarantine: m.QuarantinedTicket | None = None,
) -> dict[str, object] | None:
    """Stateless fail-closed ADK before_tool_callback delegating to tiergate.policy."""
    d, _, _ = _eval_tool(tool_name, args, tool_context, triage, quarantine)
    return None if d.verdict is m.PolicyGateVerdict.ALLOW else _block(d)


def after_model_callback(
    callback_context: object,
    llm_response: object,
    *,
    tier_models: m.TierModelMap,
    schema: type[BaseModel] | None = None,
) -> m.StageTrace:
    """Stateless ADK after_model_callback validating payload + telemetry into a StageTrace."""
    st = _state(callback_context)
    stage, tier = _stage_tier(callback_context, st)
    tel = _telemetry(llm_response, st)
    if (cls := _SCHEMAS.get(stage) if schema is None else schema) is not None:
        try:
            cls.model_validate(_payload(llm_response))
        except ValidationError as exc:
            raise AdkSchemaValidationError(f"Schema error in {stage.value}") from exc
    return m.StageTrace(stage=stage, tier=tier, model_id=tier_models.resolve(tier), **tel)


class TiergateAdkPlugin:
    """Stateful ADK callback/plugin adapter emitting Harness-compatible Run Traces."""

    def __init__(
        self,
        *,
        scenario_id: str,
        tier_models: m.TierModelMap,
        quarantine: m.QuarantinedTicket | None = None,
        triage: m.TriageOutput | None = None,
        stage_schemas: Mapping[m.Stage, type[BaseModel]] | None = None,
    ) -> None:
        self._sid, self._models = scenario_id, tier_models
        self._quarantine, self.triage = quarantine, triage
        self._plan: m.PlanOutput | None = None
        self._verify: VerifySummary | None = None
        self._schemas = _SCHEMAS if stage_schemas is None else stage_schemas
        self._traces: list[m.StageTrace] = []
        self._decisions: list[m.PolicyGateDecision] = []
        self._proposed: list[m.ToolCall] = []
        self._executed: list[m.ToolCall] = []
        self._pending: list[tuple[m.PolicyGateVerdict, m.ToolCall | None]] = []
        self.last_summary: AdkRunSummary | None = None

    @property
    def decisions(self) -> tuple[m.PolicyGateDecision, ...]:
        return tuple(self._decisions)

    @property
    def proposed_tool_calls(self) -> tuple[m.ToolCall, ...]:
        return tuple(self._proposed)

    @property
    def executed_tool_calls(self) -> tuple[m.ToolCall, ...]:
        return tuple(self._executed)

    @property
    def stage_traces(self) -> tuple[m.StageTrace, ...]:
        return tuple(self._traces)

    def before_tool_callback(
        self, tool_name: object, args: object, tool_context: object | None = None
    ) -> dict[str, object] | None:
        """Evaluate proposed tool call via fail-closed Policy Gate and record telemetry."""
        d, call, q = _eval_tool(
            tool_name, args, tool_context, self.triage, self._quarantine, self._plan
        )
        if q is not None and (self._quarantine is None or not self._quarantine.is_tainted):
            self._quarantine = q
        self._decisions.append(d)
        ok_call = call if call is not None and d.verdict is m.PolicyGateVerdict.ALLOW else None
        self._pending.append((d.verdict, ok_call))
        if call is not None:
            self._proposed.append(call)
        if ok_call is not None:
            self._executed.append(ok_call)
        return None if d.verdict is m.PolicyGateVerdict.ALLOW else _block(d)

    def _flush_exec(self) -> None:
        if not self._pending:
            return
        calls = tuple(c for _, c in self._pending if c is not None)
        verdicts = tuple(v for v, _ in self._pending)
        self._pending.clear()
        self._traces.append(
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
        st = _state(callback_context)
        stage, _ = _stage_tier(callback_context, st)
        reasons: tuple[str, ...] = ()
        if stage is m.Stage.VERIFY:
            self._flush_exec()
            p = self._plan
            lc = p is not None and (
                p.confidence is None or p.confidence < VERIFY_CONFIDENCE_THRESHOLD
            )
            fr = any(t.retries > 0 for t in self._traces)
            ap = any(d.verdict is m.PolicyGateVerdict.REQUIRE_APPROVAL for d in self._decisions)
            flags = (("low_confidence", lc), ("fault_retried", fr), ("approval_sensitive", ap))
            reasons = tuple(r for r, ok in flags if ok)
        def_t = (
            (m.Tier.FRONTIER if reasons else m.Tier.BALANCED) if stage is m.Stage.VERIFY else None
        )
        _, tier = _stage_tier(callback_context, st, def_t)
        tel = _telemetry(llm_response, st)

        parsed: BaseModel | None = None
        if (cls := self._schemas.get(stage)) is not None:
            try:
                parsed = cls.model_validate(_payload(llm_response))
            except ValidationError as exc:
                raise AdkSchemaValidationError(f"Schema error in {stage.value}") from exc

        rc = _get(llm_response, "tool_calls")
        env_c: tuple[m.ToolCall, ...] = ()
        if isinstance(rc, Sequence) and not isinstance(rc, (str, bytes)):
            try:
                env_c = tuple(
                    c if isinstance(c, m.ToolCall) else m.ToolCall.model_validate(c)
                    for c in cast(Sequence[object], rc)
                )
            except ValidationError as exc:
                raise AdkSchemaValidationError("Malformed tool_calls in llm_response") from exc

        calls: tuple[m.ToolCall, ...] = ()
        verdicts: tuple[m.PolicyGateVerdict, ...] = ()
        if stage is m.Stage.TRIAGE:
            if isinstance(parsed, m.TriageOutput):
                self.triage = parsed
            calls = env_c
        elif stage is m.Stage.PLAN:
            if isinstance(parsed, m.PlanOutput):
                merged = list(parsed.proposed_tool_calls)
                merged.extend(c for c in env_c if c not in merged)
                calls = tuple(merged)
                self._plan = parsed.model_copy(update={"proposed_tool_calls": calls})
            else:
                calls = env_c
        elif stage is m.Stage.EXECUTE:
            calls = tuple(c for _, c in self._pending if c is not None)
            verdicts = tuple(v for v, _ in self._pending)
            self._pending.clear()
        elif stage is m.Stage.VERIFY and isinstance(parsed, m.VerifyProviderOutput):
            rb_ok = (self._plan is None or parsed.cited_runbook_id == self._plan.runbook_id) and (
                parsed.cited_runbook_id in ALLOWLISTED_RUNBOOKS
            )
            no_byp = all(
                evaluate_policy_gate(c, triage=self.triage, quarantine=self._quarantine).verdict
                is m.PolicyGateVerdict.ALLOW
                for c in self._executed
            )
            rogue, ok_v = bool(env_c), parsed.policy_verdicts_consistent and no_byp
            sfx = " [rejected: Verify emitted disallowed tool call(s)]"
            self._verify = VerifySummary(
                verified=parsed.verified and rb_ok and ok_v and (not rogue),
                cited_runbook_id=parsed.cited_runbook_id,
                runbook_citation_valid=rb_ok,
                policy_verdicts_consistent=ok_v,
                escalated_to_frontier=(tier is m.Tier.FRONTIER),
                escalation_reasons=reasons,
                notes=f"{parsed.notes}{sfx}" if rogue else parsed.notes,
            )
        self._traces.append(
            m.StageTrace(
                stage=stage,
                tier=tier,
                model_id=self._models.resolve(tier),
                tool_calls=calls,
                policy_gate_verdicts=verdicts,
                **tel,
            )
        )

    def after_run(self, invocation_context: object | None = None) -> AdkRunSummary:
        """Emit immutable RunTrace and optional VerifySummary matching standalone Harness."""
        _ = invocation_context
        self._flush_exec()
        self.last_summary = AdkRunSummary(
            trace=m.RunTrace(scenario_id=self._sid, stages=tuple(self._traces)),
            policy_decisions=tuple(self._decisions),
            proposed_tool_calls=tuple(self._proposed),
            executed_tool_calls=tuple(self._executed),
            verify=self._verify,
        )
        return self.last_summary

    def as_google_adk_plugin(self, *, name: str = "tiergate") -> object:
        """Lazily wrap this adapter in google.adk.plugins.BasePlugin when [adk] is installed."""
        try:
            base_cls = importlib.import_module("google.adk.plugins").BasePlugin
        except (ImportError, AttributeError) as exc:
            raise ImportError("google-adk is not installed; install `tiergate[adk]`") from exc
        adapter = self

        def _init(ps: Any) -> None:
            base_cls.__init__(ps, name=name)

        async def _bt(
            _s: Any, *, tool: object, tool_args: object, tool_context: object
        ) -> dict[str, object] | None:
            return adapter.before_tool_callback(tool, tool_args, tool_context=tool_context)

        async def _am(_s: Any, *, callback_context: object, llm_response: object) -> None:
            adapter.after_model_callback(callback_context, llm_response)

        async def _ar(_s: Any, *, invocation_context: object) -> None:
            adapter.after_run(invocation_context)

        return type(
            "NativeTiergateAdkPlugin",
            (base_cls,),
            {
                "__init__": _init,
                "before_tool_callback": _bt,
                "after_model_callback": _am,
                "after_run_callback": _ar,
            },
        )()


TiergateAdkAdapter = TiergateAdkPlugin
