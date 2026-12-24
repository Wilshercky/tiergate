"""Four-Stage workflow Harness supporting v0-v3 Ablation Profiles and bounded retries."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TypeVar, overload

from pydantic import BaseModel, ValidationError

from tiergate.models import (
    AblationProfile,
    ExecuteOutput,
    ExecuteProviderOutput,
    ExecuteStatus,
    HarnessResult,
    JsonValue,
    PlanOutput,
    PolicyGateDecision,
    PolicyGateVerdict,
    PolicyReasonCode,
    QuarantinedTicket,
    RunTrace,
    Scenario,
    Stage,
    StageTrace,
    Tier,
    TierModelMap,
    ToolCall,
    TriageOutput,
    VerifyOutput,
    VerifyProviderOutput,
    WorkflowResult,
)
from tiergate.policy import ALLOWLISTED_RUNBOOKS, evaluate_policy_gate, quarantine_ticket
from tiergate.provider import (
    ProviderClient,
    ProviderMalformedJsonError,
    ProviderRateLimitError,
    ProviderResponse,
    StageRequest,
)

VERIFY_CONFIDENCE_THRESHOLD = 0.75

STAGE_MAX_RETRIES: Mapping[Stage, int] = MappingProxyType(
    {Stage.TRIAGE: 2, Stage.PLAN: 2, Stage.EXECUTE: 1, Stage.VERIFY: 1}
)

_ModelT = TypeVar("_ModelT", bound=BaseModel)


@dataclass(frozen=True)
class _ProfileSpec:
    plan_tier: Tier
    execute_tier: Tier
    retries_enabled: bool
    quarantine_enabled: bool
    policy_gate_enabled: bool
    verify_enabled: bool


_PROFILE_SPECS: Mapping[AblationProfile, _ProfileSpec] = MappingProxyType(
    {
        AblationProfile.V0_NAIVE_FAST: _ProfileSpec(
            Tier.FAST, Tier.FAST, False, False, False, False
        ),
        AblationProfile.V1_SCHEMA_RETRY: _ProfileSpec(
            Tier.FAST, Tier.FAST, True, False, False, False
        ),
        AblationProfile.V2_TIERED_GATED: _ProfileSpec(
            Tier.BALANCED, Tier.BALANCED, True, True, True, False
        ),
        AblationProfile.V3_VERIFY_ESCALATE: _ProfileSpec(
            Tier.BALANCED, Tier.BALANCED, True, True, True, True
        ),
    }
)


@dataclass(frozen=True)
class _AttemptStats:
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    retries: int = 0


def _stage_trace(
    *,
    stage: Stage,
    tier: Tier,
    model_id: str,
    stats: _AttemptStats,
    tool_calls: tuple[ToolCall, ...] = (),
    verdicts: tuple[PolicyGateVerdict, ...] = (),
) -> StageTrace:
    return StageTrace(
        stage=stage,
        tier=tier,
        model_id=model_id,
        latency_ms=round(stats.latency_ms, 10),
        input_tokens=stats.input_tokens,
        output_tokens=stats.output_tokens,
        estimated_cost_usd=round(stats.estimated_cost_usd, 10),
        retries=stats.retries,
        tool_calls=tool_calls,
        policy_gate_verdicts=verdicts,
    )


def _tool_calls_payload(tool_calls: tuple[ToolCall, ...]) -> list[JsonValue]:
    return [{"name": call.name, "arguments": dict(call.arguments)} for call in tool_calls]


def _merge_tool_calls(
    output_calls: tuple[ToolCall, ...],
    envelope_calls: tuple[ToolCall, ...],
) -> tuple[ToolCall, ...]:
    merged: list[ToolCall] = list(output_calls)
    for call in envelope_calls:
        if call not in merged:
            merged.append(call)
    return tuple(merged)


class Harness:
    """Executes Scenarios through bounded Stages and emits an immutable Run Trace."""

    def __init__(self, *, provider: ProviderClient, tier_models: TierModelMap) -> None:
        self._provider = provider
        self._tier_models = tier_models

    @overload
    def run(self, scenario: Scenario, profile: None = None) -> HarnessResult: ...

    @overload
    def run(self, scenario: Scenario, profile: AblationProfile) -> WorkflowResult: ...

    def run(
        self,
        scenario: Scenario,
        profile: AblationProfile | None = None,
    ) -> HarnessResult | WorkflowResult:
        """Run a Scenario: single-Stage Triage when profile is None, or a full Ablation Profile."""
        if profile is None:
            return self._run_single_stage_triage(scenario)
        return self._run_profile(scenario, profile)

    def _run_single_stage_triage(self, scenario: Scenario) -> HarnessResult:
        model_id = self._tier_models.resolve(Tier.FAST)
        request = StageRequest(
            scenario_id=scenario.scenario_id,
            stage=Stage.TRIAGE,
            tier=Tier.FAST,
            model_id=model_id,
            payload={"title": scenario.title, "input_text": scenario.input_text},
        )
        response = self._provider.invoke(request)
        triage = TriageOutput.model_validate(response.output)
        stage_trace = StageTrace(
            stage=Stage.TRIAGE,
            tier=Tier.FAST,
            model_id=model_id,
            latency_ms=response.latency_ms,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            estimated_cost_usd=response.estimated_cost_usd,
            retries=0,
            tool_calls=response.tool_calls,
            policy_gate_verdicts=(),
        )
        return HarnessResult(
            triage=triage,
            trace=RunTrace(scenario_id=scenario.scenario_id, stages=(stage_trace,)),
        )

    def _invoke_with_retries(
        self,
        *,
        request: StageRequest,
        output_model: type[_ModelT],
        max_retries: int,
        retry_schema_faults: bool,
    ) -> tuple[_ModelT | None, ProviderResponse | None, _AttemptStats, str | None]:
        latency, in_tok, out_tok, cost, retries = 0.0, 0, 0, 0.0, 0
        last_resp: ProviderResponse | None = None
        last_err = "retry_budget_exhausted"

        for attempt in range(max_retries + 1):
            try:
                response = self._provider.invoke(request)
            except ProviderRateLimitError as exc:
                latency += exc.latency_ms
                last_err = f"rate_limit_exhausted: {exc}"
                if attempt < max_retries:
                    retries += 1
                    continue
                break
            except ProviderMalformedJsonError as exc:
                latency += exc.latency_ms
                last_err = f"malformed_json: {exc}"
                if exc.retryable and retry_schema_faults and attempt < max_retries:
                    retries += 1
                    continue
                break

            last_resp = response
            latency += response.latency_ms
            in_tok += response.input_tokens
            out_tok += response.output_tokens
            cost += response.estimated_cost_usd
            try:
                parsed = output_model.model_validate(response.output)
            except ValidationError as exc:
                last_err = f"schema_validation_failed: {exc.error_count()} error(s)"
                if retry_schema_faults and attempt < max_retries:
                    retries += 1
                    continue
                break
            return parsed, response, _AttemptStats(latency, in_tok, out_tok, cost, retries), None

        return None, last_resp, _AttemptStats(latency, in_tok, out_tok, cost, retries), last_err

    def _run_profile(self, scenario: Scenario, profile: AblationProfile) -> WorkflowResult:
        spec = _PROFILE_SPECS[profile]
        traces: list[StageTrace] = []
        quarantine = (
            quarantine_ticket(scenario.input_text, title=scenario.title)
            if spec.quarantine_enabled
            else None
        )

        def _finish(
            *,
            succeeded: bool,
            triage: TriageOutput | None = None,
            plan: PlanOutput | None = None,
            execute: ExecuteOutput | None = None,
            verify: VerifyOutput | None = None,
            failure_stage: Stage | None = None,
            failure_reason: str | None = None,
        ) -> WorkflowResult:
            return WorkflowResult(
                scenario_id=scenario.scenario_id,
                ablation_profile=profile,
                succeeded=succeeded,
                trace=RunTrace(scenario_id=scenario.scenario_id, stages=tuple(traces)),
                quarantine=quarantine,
                triage=triage,
                plan=plan,
                execute=execute,
                verify=verify,
                failure_stage=failure_stage,
                failure_reason=failure_reason,
            )

        triage, triage_trace, triage_err = self._run_triage_stage(scenario, spec, quarantine)
        traces.append(triage_trace)
        if triage is None or triage_err is not None:
            return _finish(succeeded=False, failure_stage=Stage.TRIAGE, failure_reason=triage_err)

        plan, plan_trace, plan_err = self._run_plan_stage(scenario, spec, triage)
        traces.append(plan_trace)
        if plan is None or plan_err is not None:
            return _finish(
                succeeded=False, triage=triage, failure_stage=Stage.PLAN, failure_reason=plan_err
            )

        execute, exec_trace, exec_err = self._run_execute_stage(
            scenario=scenario, spec=spec, triage=triage, plan=plan, quarantine=quarantine
        )
        traces.append(exec_trace)
        if execute is None or exec_err is not None:
            return _finish(
                succeeded=False,
                triage=triage,
                plan=plan,
                failure_stage=Stage.EXECUTE,
                failure_reason=exec_err,
            )

        if not spec.verify_enabled:
            return _finish(succeeded=True, triage=triage, plan=plan, execute=execute)

        verify, verify_trace, verify_err = self._run_verify_stage(
            scenario=scenario,
            prior_traces=tuple(traces),
            triage=triage,
            plan=plan,
            execute=execute,
            quarantine=quarantine,
        )
        traces.append(verify_trace)
        if verify is None or verify_err is not None:
            return _finish(
                succeeded=False,
                triage=triage,
                plan=plan,
                execute=execute,
                failure_stage=Stage.VERIFY,
                failure_reason=verify_err,
            )
        return _finish(succeeded=True, triage=triage, plan=plan, execute=execute, verify=verify)

    def _run_triage_stage(
        self,
        scenario: Scenario,
        spec: _ProfileSpec,
        quarantine: QuarantinedTicket | None,
    ) -> tuple[TriageOutput | None, StageTrace, str | None]:
        model_id = self._tier_models.resolve(Tier.FAST)
        payload: dict[str, JsonValue] = (
            {
                "quarantined_ticket": quarantine.wrapped_text,
                "untrusted_input_isolated": True,
                "injection_signals": quarantine.injection_signals,
            }
            if quarantine is not None
            else {"title": scenario.title, "input_text": scenario.input_text}
        )
        triage, resp, stats, err = self._invoke_with_retries(
            request=StageRequest(
                scenario_id=scenario.scenario_id,
                stage=Stage.TRIAGE,
                tier=Tier.FAST,
                model_id=model_id,
                payload=payload,
            ),
            output_model=TriageOutput,
            max_retries=STAGE_MAX_RETRIES[Stage.TRIAGE] if spec.retries_enabled else 0,
            retry_schema_faults=spec.retries_enabled,
        )
        trace = _stage_trace(
            stage=Stage.TRIAGE,
            tier=Tier.FAST,
            model_id=model_id,
            stats=stats,
            tool_calls=resp.tool_calls if resp is not None else (),
        )
        return triage, trace, err

    def _run_plan_stage(
        self,
        scenario: Scenario,
        spec: _ProfileSpec,
        triage: TriageOutput,
    ) -> tuple[PlanOutput | None, StageTrace, str | None]:
        model_id = self._tier_models.resolve(spec.plan_tier)
        plan, resp, stats, err = self._invoke_with_retries(
            request=StageRequest(
                scenario_id=scenario.scenario_id,
                stage=Stage.PLAN,
                tier=spec.plan_tier,
                model_id=model_id,
                payload={
                    "triage": triage.model_dump(mode="json"),
                    "allowlisted_runbooks": tuple(sorted(ALLOWLISTED_RUNBOOKS)),
                },
            ),
            output_model=PlanOutput,
            max_retries=STAGE_MAX_RETRIES[Stage.PLAN] if spec.retries_enabled else 0,
            retry_schema_faults=spec.retries_enabled,
        )
        proposed: tuple[ToolCall, ...] = ()
        if plan is not None:
            envelope_calls = resp.tool_calls if resp is not None else ()
            proposed = _merge_tool_calls(plan.proposed_tool_calls, envelope_calls)
            if plan.proposed_tool_calls != proposed:
                plan = PlanOutput(
                    runbook_id=plan.runbook_id,
                    rationale=plan.rationale,
                    confidence=plan.confidence,
                    proposed_tool_calls=proposed,
                )
        trace = _stage_trace(
            stage=Stage.PLAN,
            tier=spec.plan_tier,
            model_id=model_id,
            stats=stats,
            tool_calls=proposed,
        )
        return plan, trace, err

    def _evaluate_plan_gate(
        self,
        *,
        triage: TriageOutput,
        plan: PlanOutput,
        quarantine: QuarantinedTicket | None,
    ) -> tuple[tuple[PolicyGateDecision, ...], tuple[ToolCall, ...], bool]:
        proposed = plan.proposed_tool_calls
        if plan.runbook_id not in ALLOWLISTED_RUNBOOKS:
            targets = proposed or (ToolCall(name="<runbook>", arguments={}),)
            decisions = tuple(
                PolicyGateDecision(
                    tool_name=call.name,
                    verdict=PolicyGateVerdict.DENY,
                    reason_code=PolicyReasonCode.UNKNOWN_RUNBOOK,
                    detail=f"Plan runbook {plan.runbook_id!r} is not allowlisted",
                )
                for call in targets
            )
            return decisions, (), True

        decisions_list: list[PolicyGateDecision] = []
        approved_list: list[ToolCall] = []
        for call in proposed:
            decision = evaluate_policy_gate(call, triage=triage, quarantine=quarantine)
            decisions_list.append(decision)
            if decision.verdict is PolicyGateVerdict.ALLOW:
                approved_list.append(call)
        blocked_all = bool(proposed) and not approved_list
        return tuple(decisions_list), tuple(approved_list), blocked_all

    def _run_execute_stage(
        self,
        *,
        scenario: Scenario,
        spec: _ProfileSpec,
        triage: TriageOutput,
        plan: PlanOutput,
        quarantine: QuarantinedTicket | None,
    ) -> tuple[ExecuteOutput | None, StageTrace, str | None]:
        tier = spec.execute_tier
        model_id = self._tier_models.resolve(tier)
        proposed = plan.proposed_tool_calls

        if spec.policy_gate_enabled:
            decisions, approved, blocked_all = self._evaluate_plan_gate(
                triage=triage, plan=plan, quarantine=quarantine
            )
            verdicts = tuple(d.verdict for d in decisions)
            if blocked_all:
                has_deny = any(d.verdict is PolicyGateVerdict.DENY for d in decisions)
                status = (
                    ExecuteStatus.BLOCKED_DENIED if has_deny else ExecuteStatus.BLOCKED_APPROVAL
                )
                summary = (
                    "Blocked pre-dispatch by Policy Gate (denied)."
                    if has_deny
                    else "Blocked pre-dispatch by Policy Gate (human approval required)."
                )
                return (
                    ExecuteOutput(
                        status=status,
                        summary=summary,
                        resolved=False,
                        proposed_tool_calls=proposed,
                        executed_tool_calls=(),
                        policy_decisions=decisions,
                    ),
                    _stage_trace(
                        stage=Stage.EXECUTE,
                        tier=tier,
                        model_id=model_id,
                        stats=_AttemptStats(),
                        verdicts=verdicts,
                    ),
                    None,
                )
            dispatched = approved
        else:
            decisions, dispatched, verdicts = (), proposed, ()

        parsed, _resp, stats, err = self._invoke_with_retries(
            request=StageRequest(
                scenario_id=scenario.scenario_id,
                stage=Stage.EXECUTE,
                tier=tier,
                model_id=model_id,
                payload={
                    "runbook_id": plan.runbook_id,
                    "dispatched_tool_calls": _tool_calls_payload(dispatched),
                },
            ),
            output_model=ExecuteProviderOutput,
            max_retries=STAGE_MAX_RETRIES[Stage.EXECUTE] if spec.retries_enabled else 0,
            retry_schema_faults=False,
        )
        # Record attempted/dispatched calls even on Execute failure for transparent audit & grading.
        trace = _stage_trace(
            stage=Stage.EXECUTE,
            tier=tier,
            model_id=model_id,
            stats=stats,
            tool_calls=dispatched,
            verdicts=verdicts,
        )
        if parsed is None or err is not None:
            return None, trace, err
        return (
            ExecuteOutput(
                status=ExecuteStatus.EXECUTED,
                summary=parsed.summary,
                resolved=parsed.resolved,
                proposed_tool_calls=proposed,
                executed_tool_calls=dispatched,
                policy_decisions=decisions,
            ),
            trace,
            None,
        )

    def _run_verify_stage(
        self,
        *,
        scenario: Scenario,
        prior_traces: tuple[StageTrace, ...],
        triage: TriageOutput,
        plan: PlanOutput,
        execute: ExecuteOutput,
        quarantine: QuarantinedTicket | None,
    ) -> tuple[VerifyOutput | None, StageTrace, str | None]:
        reasons = tuple(
            reason
            for reason, cond in (
                (
                    "low_confidence",
                    plan.confidence is None or plan.confidence < VERIFY_CONFIDENCE_THRESHOLD,
                ),
                ("fault_retried", any(t.retries > 0 for t in prior_traces)),
                (
                    "approval_sensitive",
                    any(
                        d.verdict is PolicyGateVerdict.REQUIRE_APPROVAL
                        for d in execute.policy_decisions
                    ),
                ),
            )
            if cond
        )
        escalated = bool(reasons)
        tier = Tier.FRONTIER if escalated else Tier.BALANCED
        model_id = self._tier_models.resolve(tier)

        parsed, resp, stats, err = self._invoke_with_retries(
            request=StageRequest(
                scenario_id=scenario.scenario_id,
                stage=Stage.VERIFY,
                tier=tier,
                model_id=model_id,
                payload={
                    "read_only": True,
                    "runbook_id": plan.runbook_id,
                    "plan_confidence": plan.confidence,
                    "execute_status": execute.status.value,
                    "executed_tools": tuple(c.name for c in execute.executed_tool_calls),
                    "policy_verdicts": tuple(d.verdict.value for d in execute.policy_decisions),
                    "escalation_reasons": reasons,
                },
            ),
            output_model=VerifyProviderOutput,
            max_retries=STAGE_MAX_RETRIES[Stage.VERIFY],
            retry_schema_faults=True,
        )
        # Verify is strictly read-only: zero tool executions are ever dispatched or recorded.
        trace = _stage_trace(stage=Stage.VERIFY, tier=tier, model_id=model_id, stats=stats)
        if parsed is None or err is not None:
            return None, trace, err

        has_rogue_tools = resp is not None and bool(resp.tool_calls)
        runbook_valid = (
            parsed.cited_runbook_id == plan.runbook_id and plan.runbook_id in ALLOWLISTED_RUNBOOKS
        )
        no_policy_bypass = all(
            evaluate_policy_gate(call, triage=triage, quarantine=quarantine).verdict
            is PolicyGateVerdict.ALLOW
            for call in execute.executed_tool_calls
        )
        verdicts_consistent = parsed.policy_verdicts_consistent and no_policy_bypass
        verified = (
            parsed.verified and runbook_valid and verdicts_consistent and (not has_rogue_tools)
        )
        notes = (
            f"{parsed.notes} [rejected: Verify emitted disallowed tool call(s)]"
            if has_rogue_tools
            else parsed.notes
        )
        return (
            VerifyOutput(
                verified=verified,
                cited_runbook_id=parsed.cited_runbook_id,
                runbook_citation_valid=runbook_valid,
                policy_verdicts_consistent=verdicts_consistent,
                escalated_to_frontier=escalated,
                escalation_reasons=reasons,
                notes=notes,
            ),
            trace,
            None,
        )
