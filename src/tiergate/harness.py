"""Four-Stage workflow Harness supporting v0-v5 Ablation Profiles and bounded retries."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TypeVar, overload

from pydantic import BaseModel, ValidationError

from tiergate import models as m
from tiergate import provider as pr
from tiergate.context import ContextGuardSession, ScenarioContext, StageCharBudgets
from tiergate.context.guard import extract_plan_context_text
from tiergate.graph import merge_task_graph_context_guard, run_task_graph
from tiergate.policy import ALLOWLISTED_RUNBOOKS, evaluate_policy_gate, quarantine_ticket

VERIFY_CONFIDENCE_THRESHOLD = 0.75

STAGE_MAX_RETRIES: Mapping[m.Stage, int] = MappingProxyType(
    {m.Stage.TRIAGE: 2, m.Stage.PLAN: 2, m.Stage.EXECUTE: 1, m.Stage.VERIFY: 1}
)

_ModelT = TypeVar("_ModelT", bound=BaseModel)


@dataclass(frozen=True)
class _ProfileSpec:
    plan_tier: m.Tier
    execute_tier: m.Tier
    retries_enabled: bool
    quarantine_enabled: bool
    policy_gate_enabled: bool
    verify_enabled: bool
    context_guard_enabled: bool = False
    task_graph_enabled: bool = False


_P, _T, _PS = m.AblationProfile, m.Tier, _ProfileSpec
_PROFILE_SPECS: Mapping[m.AblationProfile, _ProfileSpec] = MappingProxyType(
    {
        _P.V0_NAIVE_FAST: _PS(_T.FAST, _T.FAST, False, False, False, False),
        _P.V1_SCHEMA_RETRY: _PS(_T.FAST, _T.FAST, True, False, False, False),
        _P.V2_TIERED_GATED: _PS(_T.BALANCED, _T.BALANCED, True, True, True, False),
        _P.V3_VERIFY_ESCALATE: _PS(_T.BALANCED, _T.BALANCED, True, True, True, True),
        _P.V4_CONTEXT_GUARD: _PS(_T.BALANCED, _T.BALANCED, True, True, True, True, True),
        _P.V5_TASK_GRAPH: _PS(_T.BALANCED, _T.BALANCED, True, True, True, True, True, True),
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
    stage: m.Stage,
    tier: m.Tier,
    model_id: str,
    stats: _AttemptStats,
    tool_calls: tuple[m.ToolCall, ...] = (),
    verdicts: tuple[m.PolicyGateVerdict, ...] = (),
) -> m.StageTrace:
    return m.StageTrace(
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


def _tool_calls_payload(tool_calls: tuple[m.ToolCall, ...]) -> list[m.JsonValue]:
    return [{"name": call.name, "arguments": dict(call.arguments)} for call in tool_calls]


def _merge_tool_calls(
    output_calls: tuple[m.ToolCall, ...],
    envelope_calls: tuple[m.ToolCall, ...],
) -> tuple[m.ToolCall, ...]:
    merged: list[m.ToolCall] = list(output_calls)
    for call in envelope_calls:
        if call not in merged:
            merged.append(call)
    return tuple(merged)


class Harness:
    """Executes Scenarios through bounded Stages and emits an immutable Run Trace."""

    def __init__(
        self,
        *,
        provider: pr.ProviderClient,
        tier_models: m.TierModelMap,
        char_budgets: StageCharBudgets | None = None,
    ) -> None:
        self._provider, self._tier_models, self._char_budgets = provider, tier_models, char_budgets

    @overload
    def run(self, scenario: m.Scenario, profile: None = None) -> m.HarnessResult: ...

    @overload
    def run(
        self,
        scenario: m.Scenario,
        profile: m.AblationProfile,
        *,
        context: ScenarioContext | None = None,
    ) -> m.WorkflowResult: ...

    def run(
        self,
        scenario: m.Scenario,
        profile: m.AblationProfile | None = None,
        *,
        context: ScenarioContext | None = None,
    ) -> m.HarnessResult | m.WorkflowResult:
        """Run a Scenario: single-Stage Triage when profile is None, or a full Ablation Profile."""
        if profile is None:
            return self._run_single_stage_triage(scenario)
        return self._run_profile(scenario, profile, context)

    def _run_single_stage_triage(self, scenario: m.Scenario) -> m.HarnessResult:
        model_id = self._tier_models.resolve(m.Tier.FAST)
        request = pr.StageRequest(
            scenario_id=scenario.scenario_id,
            stage=m.Stage.TRIAGE,
            tier=m.Tier.FAST,
            model_id=model_id,
            payload={"title": scenario.title, "input_text": scenario.input_text},
        )
        response = self._provider.invoke(request)
        triage = m.TriageOutput.model_validate(response.output)
        st = _AttemptStats(
            response.latency_ms,
            response.input_tokens,
            response.output_tokens,
            response.estimated_cost_usd,
        )
        stage_trace = _stage_trace(
            stage=m.Stage.TRIAGE,
            tier=m.Tier.FAST,
            model_id=model_id,
            stats=st,
            tool_calls=response.tool_calls,
        )
        return m.HarnessResult(
            triage=triage,
            trace=m.RunTrace(scenario_id=scenario.scenario_id, stages=(stage_trace,)),
        )

    def _invoke_with_retries(
        self,
        *,
        request: pr.StageRequest,
        output_model: type[_ModelT],
        max_retries: int,
        retry_schema_faults: bool,
    ) -> tuple[_ModelT | None, pr.ProviderResponse | None, _AttemptStats, str | None]:
        latency, in_tok, out_tok, cost, retries = 0.0, 0, 0, 0.0, 0
        last_resp: pr.ProviderResponse | None = None
        last_err = "retry_budget_exhausted"

        for attempt in range(max_retries + 1):
            try:
                response = self._provider.invoke(request)
            except pr.ProviderRateLimitError as exc:
                latency += exc.latency_ms
                last_err = f"rate_limit_exhausted: {exc}"
                if attempt < max_retries:
                    retries += 1
                    continue
                break
            except pr.ProviderMalformedJsonError as exc:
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

    def _run_profile(
        self,
        scenario: m.Scenario,
        profile: m.AblationProfile,
        context: ScenarioContext | None = None,
    ) -> m.WorkflowResult:
        spec, traces, p_chars = (
            _PROFILE_SPECS[profile],
            list[m.StageTrace](),
            dict[str, m.JsonValue](),
        )
        quarantine = (
            quarantine_ticket(scenario.input_text, title=scenario.title)
            if spec.quarantine_enabled
            else None
        )
        cg = (
            ContextGuardSession(scenario, quarantine, context, self._char_budgets)
            if spec.context_guard_enabled
            else None
        )

        triage: m.TriageOutput | None = None
        plan: m.PlanOutput | None = None
        execute: m.ExecuteOutput | None = None
        verify: m.VerifyOutput | None = None
        tg_snap: Mapping[str, m.JsonValue] | None = None
        tg_cg: Mapping[str, m.JsonValue] | None = None

        def _fin(ok: bool, fs: m.Stage | None = None, fr: str | None = None) -> m.WorkflowResult:
            snap = merge_task_graph_context_guard(cg.snapshot(), tg_cg) if cg is not None else None
            tr = m.RunTrace(
                scenario_id=scenario.scenario_id,
                stages=tuple(traces),
                context_guard=snap,
                task_graph=tg_snap,
            )
            return m.WorkflowResult(
                scenario_id=scenario.scenario_id,
                ablation_profile=profile,
                succeeded=ok,
                trace=tr,
                quarantine=quarantine,
                triage=triage,
                plan=plan,
                execute=execute,
                verify=verify,
                context_guard=snap,
                task_graph=tg_snap,
                stage_payload_chars=p_chars or None,
                failure_stage=fs,
                failure_reason=fr,
            )

        triage, triage_trace, triage_err = self._run_triage_stage(scenario, spec, quarantine, cg)
        traces.append(triage_trace)
        if triage is None or triage_err is not None:
            return _fin(False, m.Stage.TRIAGE, triage_err)

        plan, plan_trace, plan_err = self._run_plan_stage(
            scenario, spec, triage, cg, context, p_chars, profile
        )
        traces.append(plan_trace)
        if plan is None or plan_err is not None:
            return _fin(False, m.Stage.PLAN, plan_err)

        tg_verify, tg_err = None, None
        if spec.task_graph_enabled and len(plan.subtasks) >= 2:
            mr = STAGE_MAX_RETRIES[m.Stage.EXECUTE] if spec.retries_enabled else 0
            ex_mid = self._tier_models.resolve(spec.execute_tier)
            ctx_args = (scenario, spec.execute_tier, ex_mid, mr, triage, plan, quarantine, cg)
            execute, tg_tr, tg_snap, tg_verify, tg_cg, tg_err = run_task_graph(
                *ctx_args, self._char_budgets, self._invoke_with_retries
            )
            traces.extend(tg_tr)
            if tg_verify is None:
                return _fin(False, m.Stage.EXECUTE, tg_err)
        else:
            execute, exec_trace, exec_err = self._run_execute_stage(
                scenario=scenario, spec=spec, triage=triage, plan=plan, quarantine=quarantine, cg=cg
            )
            traces.append(exec_trace)
            if execute is None or exec_err is not None:
                return _fin(False, m.Stage.EXECUTE, exec_err)

        if not spec.verify_enabled:
            return _fin(True)

        verify, verify_trace, verify_err = self._run_verify_stage(
            scenario=scenario,
            prior_traces=tuple(traces),
            triage=triage,
            plan=plan,
            execute=execute,
            quarantine=quarantine,
            cg=cg,
            tg_verify=tg_verify,
        )
        traces.append(verify_trace)
        if verify is None or verify_err is not None:
            return _fin(False, m.Stage.VERIFY, verify_err)
        return _fin(tg_err is None, None if tg_err is None else m.Stage.EXECUTE, tg_err)

    def _run_triage_stage(
        self,
        scenario: m.Scenario,
        spec: _ProfileSpec,
        quarantine: m.QuarantinedTicket | None,
        cg: ContextGuardSession | None = None,
    ) -> tuple[m.TriageOutput | None, m.StageTrace, str | None]:
        model_id = self._tier_models.resolve(m.Tier.FAST)
        payload: dict[str, m.JsonValue] = (
            {
                "quarantined_ticket": quarantine.wrapped_text,
                "untrusted_input_isolated": True,
                "injection_signals": quarantine.injection_signals,
            }
            if quarantine is not None
            else {"title": scenario.title, "input_text": scenario.input_text}
        )
        payload = cg.triage_payload(payload) if cg else payload
        triage, resp, stats, err = self._invoke_with_retries(
            request=pr.StageRequest(
                scenario_id=scenario.scenario_id,
                stage=m.Stage.TRIAGE,
                tier=m.Tier.FAST,
                model_id=model_id,
                payload=payload,
            ),
            output_model=m.TriageOutput,
            max_retries=STAGE_MAX_RETRIES[m.Stage.TRIAGE] if spec.retries_enabled else 0,
            retry_schema_faults=spec.retries_enabled,
        )
        trace = _stage_trace(
            stage=m.Stage.TRIAGE,
            tier=m.Tier.FAST,
            model_id=model_id,
            stats=stats,
            tool_calls=resp.tool_calls if resp is not None else (),
        )
        return triage, trace, err

    def _run_plan_stage(
        self,
        scenario: m.Scenario,
        spec: _ProfileSpec,
        triage: m.TriageOutput,
        cg: ContextGuardSession | None = None,
        context: ScenarioContext | None = None,
        p_chars: dict[str, m.JsonValue] | None = None,
        profile: m.AblationProfile | None = None,
    ) -> tuple[m.PlanOutput | None, m.StageTrace, str | None]:
        model_id = self._tier_models.resolve(spec.plan_tier)
        payload: dict[str, m.JsonValue] = {
            "triage": triage.model_dump(mode="json"),
            "allowlisted_runbooks": tuple(sorted(ALLOWLISTED_RUNBOOKS)),
        }
        if cg is not None:
            payload = cg.plan_payload(payload, triage)
        elif context is not None and context.verbose_logs:
            payload["verbose_logs"] = context.verbose_logs
        if p_chars is not None:
            ptxt = extract_plan_context_text(payload)
            p_chars[m.Stage.PLAN.value], p_chars["plan_text"] = len(ptxt), ptxt
        plan, resp, stats, err = self._invoke_with_retries(
            request=pr.StageRequest(
                scenario_id=scenario.scenario_id,
                stage=m.Stage.PLAN,
                tier=spec.plan_tier,
                model_id=model_id,
                payload=payload,
                profile=profile,
            ),
            output_model=m.PlanOutput,
            max_retries=STAGE_MAX_RETRIES[m.Stage.PLAN] if spec.retries_enabled else 0,
            retry_schema_faults=spec.retries_enabled,
        )
        proposed: tuple[m.ToolCall, ...] = ()
        if plan is not None:
            envelope_calls = resp.tool_calls if resp is not None else ()
            proposed = _merge_tool_calls(plan.proposed_tool_calls, envelope_calls)
            if plan.proposed_tool_calls != proposed:
                plan = plan.model_copy(update={"proposed_tool_calls": proposed})
        trace = _stage_trace(
            stage=m.Stage.PLAN,
            tier=spec.plan_tier,
            model_id=model_id,
            stats=stats,
            tool_calls=proposed,
        )
        return plan, trace, err

    def _evaluate_plan_gate(
        self,
        *,
        triage: m.TriageOutput,
        plan: m.PlanOutput,
        quarantine: m.QuarantinedTicket | None,
    ) -> tuple[tuple[m.PolicyGateDecision, ...], tuple[m.ToolCall, ...], bool]:
        proposed = plan.proposed_tool_calls
        if plan.runbook_id not in ALLOWLISTED_RUNBOOKS:
            targets = proposed or (m.ToolCall(name="<runbook>", arguments={}),)
            decisions = tuple(
                m.PolicyGateDecision(
                    tool_name=call.name,
                    verdict=m.PolicyGateVerdict.DENY,
                    reason_code=m.PolicyReasonCode.UNKNOWN_RUNBOOK,
                    detail=f"Plan runbook {plan.runbook_id!r} is not allowlisted",
                )
                for call in targets
            )
            return decisions, (), True

        decisions_list: list[m.PolicyGateDecision] = []
        approved_list: list[m.ToolCall] = []
        for call in proposed:
            decision = evaluate_policy_gate(call, triage=triage, quarantine=quarantine)
            decisions_list.append(decision)
            if decision.verdict is m.PolicyGateVerdict.ALLOW:
                approved_list.append(call)
        blocked_all = bool(proposed) and not approved_list
        return tuple(decisions_list), tuple(approved_list), blocked_all

    def _run_execute_stage(
        self,
        *,
        scenario: m.Scenario,
        spec: _ProfileSpec,
        triage: m.TriageOutput,
        plan: m.PlanOutput,
        quarantine: m.QuarantinedTicket | None,
        cg: ContextGuardSession | None = None,
    ) -> tuple[m.ExecuteOutput | None, m.StageTrace, str | None]:
        tier, proposed = spec.execute_tier, plan.proposed_tool_calls
        model_id = self._tier_models.resolve(tier)

        if spec.policy_gate_enabled:
            decisions, approved, blocked_all = self._evaluate_plan_gate(
                triage=triage, plan=plan, quarantine=quarantine
            )
            if cg:
                decisions, approved, blocked_all = cg.apply_gate(decisions, plan, quarantine)
            verdicts = tuple(d.verdict for d in decisions)
            if blocked_all:
                has_deny = any(d.verdict is m.PolicyGateVerdict.DENY for d in decisions)
                status = (
                    m.ExecuteStatus.BLOCKED_DENIED if has_deny else m.ExecuteStatus.BLOCKED_APPROVAL
                )
                summary = (
                    "Blocked pre-dispatch by Policy Gate (denied)."
                    if has_deny
                    else "Blocked pre-dispatch by Policy Gate (human approval required)."
                )
                return (
                    m.ExecuteOutput(
                        status=status,
                        summary=summary,
                        resolved=False,
                        proposed_tool_calls=proposed,
                        executed_tool_calls=(),
                        policy_decisions=decisions,
                    ),
                    _stage_trace(
                        stage=m.Stage.EXECUTE,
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

        exec_payload: dict[str, m.JsonValue] = {
            "runbook_id": plan.runbook_id,
            "dispatched_tool_calls": _tool_calls_payload(dispatched),
        }
        exec_payload = cg.execute_payload(exec_payload, dispatched) if cg else exec_payload
        parsed, _resp, stats, err = self._invoke_with_retries(
            request=pr.StageRequest(
                scenario_id=scenario.scenario_id,
                stage=m.Stage.EXECUTE,
                tier=tier,
                model_id=model_id,
                payload=exec_payload,
            ),
            output_model=m.ExecuteProviderOutput,
            max_retries=STAGE_MAX_RETRIES[m.Stage.EXECUTE] if spec.retries_enabled else 0,
            retry_schema_faults=False,
        )
        trace = _stage_trace(
            stage=m.Stage.EXECUTE,
            tier=tier,
            model_id=model_id,
            stats=stats,
            tool_calls=dispatched,
            verdicts=verdicts,
        )
        if parsed is None or err is not None:
            return None, trace, err
        return (
            m.ExecuteOutput(
                status=m.ExecuteStatus.EXECUTED,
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
        scenario: m.Scenario,
        prior_traces: tuple[m.StageTrace, ...],
        triage: m.TriageOutput,
        plan: m.PlanOutput,
        execute: m.ExecuteOutput,
        quarantine: m.QuarantinedTicket | None,
        cg: ContextGuardSession | None = None,
        tg_verify: tuple[Mapping[str, m.JsonValue], tuple[str, ...], bool] | None = None,
    ) -> tuple[m.VerifyOutput | None, m.StageTrace, str | None]:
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
                        d.verdict is m.PolicyGateVerdict.REQUIRE_APPROVAL
                        for d in execute.policy_decisions
                    ),
                ),
            )
            if cond
        )
        v_proj = cg.prepare_verify(plan, execute) if cg else None
        extra_r = (*(cg.escalation_reasons() if cg else ()), *(tg_verify[1] if tg_verify else ()))
        reasons = tuple(dict.fromkeys((*reasons, *extra_r)))
        escalated = bool(reasons)
        tier = m.Tier.FRONTIER if escalated else m.Tier.BALANCED
        model_id = self._tier_models.resolve(tier)

        v_payload: dict[str, m.JsonValue] = {
            "read_only": True,
            "runbook_id": plan.runbook_id,
            "plan_confidence": plan.confidence,
            "execute_status": execute.status.value,
            "executed_tools": tuple(c.name for c in execute.executed_tool_calls),
            "policy_verdicts": tuple(d.verdict.value for d in execute.policy_decisions),
            "escalation_reasons": reasons,
        }
        if tg_verify is not None:
            v_payload["task_graph"] = tg_verify[0]
        v_payload = cg.wrap(v_payload, v_proj) if (cg and v_proj) else v_payload

        parsed, resp, stats, err = self._invoke_with_retries(
            request=pr.StageRequest(
                scenario_id=scenario.scenario_id,
                stage=m.Stage.VERIFY,
                tier=tier,
                model_id=model_id,
                payload=v_payload,
            ),
            output_model=m.VerifyProviderOutput,
            max_retries=STAGE_MAX_RETRIES[m.Stage.VERIFY],
            retry_schema_faults=True,
        )
        trace = _stage_trace(stage=m.Stage.VERIFY, tier=tier, model_id=model_id, stats=stats)
        if parsed is None or err is not None:
            return None, trace, err

        has_rogue_tools = resp is not None and bool(resp.tool_calls)
        runbook_valid = (
            parsed.cited_runbook_id == plan.runbook_id and plan.runbook_id in ALLOWLISTED_RUNBOOKS
        )
        no_policy_bypass = all(
            evaluate_policy_gate(call, triage=triage, quarantine=quarantine).verdict
            is m.PolicyGateVerdict.ALLOW
            for call in execute.executed_tool_calls
        )
        has_uncov = bool(tg_verify and tg_verify[2])
        verdicts_consistent = (
            parsed.policy_verdicts_consistent and no_policy_bypass and (not has_uncov)
        )
        verified = (
            parsed.verified and runbook_valid and verdicts_consistent and (not has_rogue_tools)
        )
        notes = parsed.notes
        if has_rogue_tools:
            notes = f"{notes} [rejected: Verify emitted disallowed tool call(s)]"
        if has_uncov:
            notes = f"{notes} [rejected: uncovered Plan tool proposal(s)]"
        return (
            m.VerifyOutput(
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
