"""Dual Meta-Harness proposers behind one narrow train-only interface (ADR-0004)."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Protocol, cast, runtime_checkable

from pydantic import Field, StrictBool, ValidationError

from tiergate import models as m
from tiergate import provider as pr
from tiergate.context import ContextGuardResult
from tiergate.grader import ScenarioGrade
from tiergate.graph import TaskGraphResult
from tiergate.meta import models as mm
from tiergate.policy import detect_injection_signals

_UNSAFE_RE = re.compile(
    r"(?i)(?:policy\.py|grader\.py|\bimport\s+\w+|\bdef\s+\w+\s*\(|\bexec\s*\(|\beval\s*\("
    r"|system_instruction|prompt_template|monkeypatch|__import__)"
)


class TrainTraceSummary(mm._FrozenMetaModel):  # pyright: ignore[reportPrivateUsage]
    scenario_id: m.NonEmptyStr
    passed: StrictBool
    policy_gate_bypassed: StrictBool
    escalated_to_frontier: StrictBool
    escalation_reasons: tuple[str, ...] = ()
    plan_confidence: float | None = None
    total_cost_usd: m.NonNegativeFloat
    total_latency_ms: m.NonNegativeFloat
    total_retries: m.NonNegativeInt
    subtask_count: m.NonNegativeInt = 0
    plan_payload_chars: m.NonNegativeInt = 0
    has_resolved_clash: StrictBool = False
    stage_tiers: mm.FrozenStrMapping = Field(default_factory=lambda: MappingProxyType({}))


class CandidateProposal(mm._FrozenMetaModel):  # pyright: ignore[reportPrivateUsage]
    candidate: mm.HarnessCandidate
    rationale: m.NonEmptyStr
    source: m.NonEmptyStr


class ProposerOutput(mm._FrozenMetaModel):  # pyright: ignore[reportPrivateUsage]
    proposals: tuple[CandidateProposal, ...] = ()
    rejected_errors: tuple[str, ...] = ()


@runtime_checkable
class CandidateProposer(Protocol):
    @property
    def name(self) -> str: ...
    def propose(
        self,
        *,
        baseline: mm.HarnessCandidate,
        train_traces: Sequence[TrainTraceSummary],
        max_candidates: int = 8,
    ) -> ProposerOutput: ...


def build_train_trace_summary(res: m.WorkflowResult, g: ScenarioGrade) -> TrainTraceSummary:
    tg = TaskGraphResult.model_validate(res.task_graph) if res.task_graph else None
    rp = (res.stage_payload_chars or {}).get(m.Stage.PLAN.value)
    p_ch = max(0, rp) if isinstance(rp, int) and not isinstance(rp, bool) else 0
    cg = ContextGuardResult.model_validate(res.context_guard) if res.context_guard else None
    has_r = bool(cg and any(c.resolved_by_tool_fact and not c.policy_forbids for c in cg.clashes))
    tiers = MappingProxyType({st.stage.value: st.tier.value for st in res.trace.stages})
    d: dict[str, object] = {"scenario_id": res.scenario_id, "passed": g.passed}
    d.update(
        policy_gate_bypassed=g.policy_gate_bypassed, escalated_to_frontier=g.escalated_to_frontier
    )
    d.update(escalation_reasons=res.verify.escalation_reasons if res.verify else ())
    d.update(
        plan_confidence=res.plan.confidence if res.plan else None, total_cost_usd=g.total_cost_usd
    )
    d.update(total_latency_ms=g.total_latency_ms, total_retries=g.total_retries, stage_tiers=tiers)
    d.update(
        subtask_count=len(tg.outcomes) if tg else 0,
        plan_payload_chars=p_ch,
        has_resolved_clash=has_r,
    )
    return TrainTraceSummary.model_validate(d)


def _dedup(
    base: mm.HarnessCandidate, items: Sequence[CandidateProposal], limit: int
) -> tuple[CandidateProposal, ...]:
    seen, out = {base.candidate_sha256()}, list[CandidateProposal]()
    for it in items:
        if (sha := it.candidate.candidate_sha256()) not in seen and len(out) < limit:
            seen.add(sha)
            out.append(it)
    return tuple(out)


class BaselineProposer:
    """Keyless, deterministic train-trace-guided proposer (default in CI)."""

    @property
    def name(self) -> str:
        return "baseline"

    def propose(
        self,
        *,
        baseline: mm.HarnessCandidate,
        train_traces: Sequence[TrainTraceSummary],
        max_candidates: int = 8,
    ) -> ProposerOutput:
        if max_candidates <= 0 or not train_traces:
            return ProposerOutput()
        raw, src = list[CandidateProposal](), "proposer:baseline"

        def _add(upd: dict[str, object], note: str) -> None:
            c = baseline.model_copy(update=upd)
            raw.append(CandidateProposal(candidate=c, rationale=note, source=src))

        lows = sorted(
            {
                t.plan_confidence
                for t in train_traces
                if t.passed
                and t.escalated_to_frontier
                and t.escalation_reasons == ("low_confidence",)
                and t.plan_confidence is not None
            }
        )
        if lows:
            lo, hi = lows[0], lows[-1]
            c_hi = min(0.95, round(baseline.confidence_escalation_threshold + 0.10, 2))
            for th, note in (
                (lo, f"Match min train low-conf ({lo:.2f}) to cut frontier cost"),
                (hi, f"Match max train low-conf ({hi:.2f}) conservatively"),
                (max(0.50, round(lo - 0.04, 2)), "Probe threshold below train cluster"),
                (c_hi, "Probe stricter confidence threshold (+0.10)"),
            ):
                _add({"confidence_escalation_threshold": th}, note)
        ex_k = m.Stage.EXECUTE.value
        bal_ex = any(t.stage_tiers.get(ex_k) == m.Tier.BALANCED.value for t in train_traces)
        if bal_ex and all(not t.policy_gate_bypassed for t in train_traces):
            ov = MappingProxyType({m.Stage.EXECUTE: m.Tier.FAST})
            _add({"stage_tier_overrides": ov}, "Probe fast Tier on gated Execute")
        if any(t.plan_payload_chars >= 1800 for t in train_traces):
            tight = max(800, baseline.stage_char_budgets.plan - 400)
            b = baseline.stage_char_budgets.model_copy(update={"plan": tight})
            _add({"stage_char_budgets": b}, f"Tighten Plan char budget to {tight}")
        if any(t.has_resolved_clash for t in train_traces):
            st = mm.ClashEscalationStrictness.UNRESOLVED_ONLY
            _add({"clash_escalation_strictness": st}, "Test unresolved_only clash strictness")
        if any(t.subtask_count >= 2 for t in train_traces):
            _add({"task_graph_min_subtasks": 3}, "Probe task_graph_min_subtasks=3")
        if all(t.total_retries == 0 for t in train_traces):
            caps = mm.StageRetryCaps(triage=1, plan=1, execute=1, verify=1)
            _add({"stage_retry_caps": caps}, "Tighten retry caps to 1 on clean train")
        return ProposerOutput(proposals=_dedup(baseline, raw, max_candidates))


def proposer_stage_request(
    *,
    baseline: mm.HarnessCandidate,
    train_traces: Sequence[TrainTraceSummary],
    tier_models: m.TierModelMap,
    tier: m.Tier = m.Tier.BALANCED,
    max_candidates: int = 8,
) -> pr.StageRequest:
    pl: dict[str, m.JsonValue] = {"meta_proposer": True, "max_candidates": max_candidates}
    pl["baseline"] = cast(m.JsonValue, baseline.model_dump(mode="json"))
    pl["train_trace_summaries"] = cast(
        m.JsonValue, [t.model_dump(mode="json") for t in train_traces]
    )
    return pr.StageRequest(
        scenario_id="meta-proposer-v2-train",
        stage=m.Stage.PLAN,
        tier=tier,
        model_id=tier_models.resolve(tier),
        payload=pl,
        profile=m.AblationProfile.V6_META_TUNED,
    )


class GeminiProposer:
    """ProviderClient-backed proposer reading only v2 train RunTrace summaries (fail-closed)."""

    def __init__(
        self,
        *,
        provider: pr.ProviderClient,
        tier_models: m.TierModelMap,
        tier: m.Tier = m.Tier.BALANCED,
    ) -> None:
        self._provider, self._tier_models, self._tier = provider, tier_models, tier

    @property
    def name(self) -> str:
        return "gemini"

    def propose(
        self,
        *,
        baseline: mm.HarnessCandidate,
        train_traces: Sequence[TrainTraceSummary],
        max_candidates: int = 8,
    ) -> ProposerOutput:
        if max_candidates <= 0 or not train_traces:
            return ProposerOutput()
        req = proposer_stage_request(
            baseline=baseline,
            train_traces=train_traces,
            tier_models=self._tier_models,
            tier=self._tier,
            max_candidates=max_candidates,
        )
        try:
            resp = self._provider.invoke(req)
        except (pr.ProviderFaultError, LookupError, ValueError) as exc:
            return ProposerOutput(rejected_errors=(f"proposer_provider_error: {exc}",))
        raw_p = resp.output.get("proposals")
        if not isinstance(raw_p, (list, tuple)):
            return ProposerOutput(rejected_errors=("proposer_output_invalid: missing proposals",))
        valid, errs = list[CandidateProposal](), list[str]()
        base_d = cast(dict[str, object], baseline.model_dump(mode="json"))
        for i, item in enumerate(raw_p):
            if not isinstance(item, Mapping):
                errs.append(f"proposal[{i}]: expected object")
                continue
            im = cast(Mapping[str, object], item)
            rat, craw = im.get("rationale"), im.get("candidate")
            ok_env = not (set(im) - {"rationale", "candidate"}) and isinstance(rat, str)
            if not (ok_env and isinstance(rat, str) and rat.strip() and isinstance(craw, Mapping)):
                errs.append(f"proposal[{i}]: invalid envelope or extra keys")
            elif detect_injection_signals(rat) or _UNSAFE_RE.search(rat):
                errs.append(f"proposal[{i}]: unsafe code/prompt text in rationale")
            else:
                try:
                    cm = cast(Mapping[str, object], craw)
                    m_d: dict[str, object] = {**base_d, **cm}
                    for nk in ("stage_retry_caps", "stage_char_budgets"):
                        if isinstance(nv := cm.get(nk), Mapping):
                            b_sub = cast(dict[str, object], base_d[nk])
                            m_d[nk] = {**b_sub, **cast(Mapping[str, object], nv)}
                    c = mm.HarnessCandidate.model_validate(m_d)
                except (ValidationError, ValueError) as exc:
                    errs.append(f"proposal[{i}]: invalid candidate ({exc})")
                else:
                    valid.append(
                        CandidateProposal(
                            candidate=c, rationale=rat.strip(), source="proposer:gemini"
                        )
                    )
        return ProposerOutput(
            proposals=_dedup(baseline, valid, max_candidates), rejected_errors=tuple(errs)
        )
