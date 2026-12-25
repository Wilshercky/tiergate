"""Strictly declarative, deeply immutable Meta-Harness domain models (ADR-0003, ADR-0004)."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Literal, Self, cast

import pydantic as pyd

from tiergate import models as m
from tiergate.context import ContextGuardResult, ContextGuardSession, StageCharBudgets

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CANDIDATE_ARTIFACT_PATH = Path("data/candidates/v6_meta_tuned_v1.json")
DEFAULT_AUDIT_ARTIFACT_PATH = Path("data/candidates/v6_meta_tuned_audit_v1.json")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_REQ_IMM = ("src/tiergate/grader.py", "src/tiergate/policy.py")

Sha256Hex = Annotated[str, pyd.StringConstraints(pattern=r"^[0-9a-f]{64}$")]
RetryCapInt = Annotated[pyd.StrictInt, pyd.Field(ge=0, le=3)]
CharBudgetInt = Annotated[pyd.StrictInt, pyd.Field(ge=800, le=4000)]
MinSubtasksInt = Annotated[pyd.StrictInt, pyd.Field(ge=2, le=4)]


class ImmutableBoundaryDriftError(RuntimeError):
    """Raised fail-closed on SHA-256 drift of policy.py or grader.py."""


class CandidateArtifactError(ValueError):
    """Raised fail-closed when a HarnessCandidate JSON artifact is missing or invalid."""


def _val_conf(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("confidence_escalation_threshold must be a float in [0.50, 0.95]")
    if not math.isfinite(num := float(value)) or not (0.50 <= num <= 0.95):
        raise ValueError(f"confidence_escalation_threshold out of [0.50, 0.95]: {value!r}")
    return round(num, 6)


def _freeze_tiers(value: object) -> Mapping[m.Stage, m.Tier]:
    if not isinstance(value, Mapping):
        raise ValueError("stage_tier_overrides must be a mapping")
    st, tr = m.Stage, m.Tier
    pairs = [
        (k if isinstance(k, st) else st(str(k)), v if isinstance(v, tr) else tr(str(v)))
        for k, v in cast(Mapping[object, object], value).items()
    ]
    return MappingProxyType(dict(sorted(pairs, key=lambda kv: kv[0].value)))


def _freeze_strs(value: object) -> Mapping[str, str]:
    if not isinstance(value, Mapping):
        raise ValueError("Expected str -> str mapping")
    raw = cast(Mapping[object, object], value)
    if any(not isinstance(k, str) or not isinstance(v, str) for k, v in raw.items()):
        raise ValueError("Mapping keys and values must be strings")
    return MappingProxyType({str(k): str(raw[k]) for k in sorted(raw, key=str)})


BoundedConfidence = Annotated[float, pyd.PlainValidator(_val_conf)]
FrozenTierOverrides = Annotated[
    Mapping[m.Stage, m.Tier],
    pyd.PlainValidator(_freeze_tiers),
    pyd.PlainSerializer(lambda v: {str(s): str(v[s]) for s in sorted(v, key=str)}),
]
FrozenStrMapping = Annotated[
    Mapping[str, str],
    pyd.PlainValidator(_freeze_strs),
    pyd.PlainSerializer(lambda v: {k: v[k] for k in sorted(v)}),
]


class _FrozenMetaModel(pyd.BaseModel):
    model_config = pyd.ConfigDict(frozen=True, extra="forbid")


class ClashEscalationStrictness(StrEnum):
    STRICT = "strict"
    UNRESOLVED_ONLY = "unresolved_only"


class RejectionReason(StrEnum):
    POLICY_GATE_VIOLATION = "policy_gate_violation"
    TRAIN_REGRESSION = "train_regression"
    V1_INELIGIBLE_CASSETTE_MISS = "v1_ineligible_cassette_miss"
    V1_REGRESSION = "v1_regression"
    NO_VAL_IMPROVEMENT = "no_val_improvement"
    TRAIN_CASSETTE_MISS = "train_cassette_miss"
    VAL_CASSETTE_MISS = "val_cassette_miss"
    INVALID_PROPOSAL = "invalid_proposal"
    NOT_SELECTED = "not_selected"


class StageRetryCaps(_FrozenMetaModel):
    triage: RetryCapInt = 2
    plan: RetryCapInt = 2
    execute: RetryCapInt = 1
    verify: RetryCapInt = 1

    def for_stage(self, stage: m.Stage) -> int:
        return int(getattr(self, stage.value.lower()))


class CandidateCharBudgets(_FrozenMetaModel):
    triage: CharBudgetInt = 2000
    plan: CharBudgetInt = 2400
    execute: CharBudgetInt = 2000
    verify: CharBudgetInt = 2400
    subtask: CharBudgetInt = 2000

    def to_stage_budgets(self, *, subtask: bool = False) -> StageCharBudgets:
        ex = self.subtask if subtask else self.execute
        return StageCharBudgets(triage=self.triage, plan=self.plan, execute=ex, verify=self.verify)


class HarnessCandidate(_FrozenMetaModel):
    confidence_escalation_threshold: BoundedConfidence = 0.75
    stage_retry_caps: StageRetryCaps = pyd.Field(default_factory=StageRetryCaps)
    stage_char_budgets: CandidateCharBudgets = pyd.Field(default_factory=CandidateCharBudgets)
    clash_escalation_strictness: ClashEscalationStrictness = ClashEscalationStrictness.STRICT
    task_graph_min_subtasks: MinSubtasksInt = 2
    stage_tier_overrides: FrozenTierOverrides = pyd.Field(
        default_factory=lambda: MappingProxyType({})
    )

    def canonical_json(self) -> str:
        return m.canonical_json_dumps(cast(Mapping[str, m.JsonValue], self.model_dump(mode="json")))

    def candidate_sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


class SplitMetrics(_FrozenMetaModel):
    total_scenarios: m.NonNegativeInt
    passed_scenarios: m.NonNegativeInt
    pass_rate: m.NonNegativeFloat
    policy_gate_violations: m.NonNegativeInt
    estimated_cost_usd: m.NonNegativeFloat
    p95_latency_ms: m.NonNegativeFloat
    frontier_escalation_count: m.NonNegativeInt

    def metric_tuple(self) -> tuple[float, float, float]:
        r = round
        return (-r(self.pass_rate, 6), r(self.estimated_cost_usd, 10), r(self.p95_latency_ms, 10))

    def ranking_key(self, sha: str) -> tuple[int, float, float, float, str]:
        return (0 if self.policy_gate_violations == 0 else 1, *self.metric_tuple(), sha)


class CandidateArtifact(_FrozenMetaModel):
    artifact_version: Literal["v1"] = "v1"
    ablation_profile: Literal[m.AblationProfile.V6_META_TUNED] = m.AblationProfile.V6_META_TUNED
    candidate_sha256: Sha256Hex
    proposer: m.NonEmptyStr
    candidate: HarnessCandidate
    immutable_hashes: FrozenStrMapping

    @pyd.model_validator(mode="after")
    def _verify_integrity(self) -> Self:
        actual = self.candidate.candidate_sha256()
        if self.candidate_sha256 != actual:
            raise ValueError(f"candidate_sha256 mismatch: {self.candidate_sha256} != {actual}")
        for req in _REQ_IMM:
            if (d := self.immutable_hashes.get(req)) is None or _SHA256_RE.fullmatch(d) is None:
                raise ValueError(f"Missing or invalid immutable SHA-256 digest for {req!r}")
        return self


class CandidateEvaluation(_FrozenMetaModel):
    candidate_sha256: Sha256Hex
    source: m.NonEmptyStr
    rationale: m.NonEmptyStr
    candidate: HarnessCandidate
    train_metrics: SplitMetrics | None = None
    val_metrics: SplitMetrics | None = None
    v1_metrics: SplitMetrics | None = None
    promoted: pyd.StrictBool = False
    rejection_reason: RejectionReason | None = None
    rejection_detail: str | None = None


class MetaHarnessAuditReport(_FrozenMetaModel):
    audit_version: Literal["v1"] = "v1"
    proposer: m.NonEmptyStr
    baseline_candidate_sha256: Sha256Hex
    promoted: pyd.StrictBool
    promoted_candidate_sha256: Sha256Hex | None = None
    pre_run_hashes: FrozenStrMapping
    post_run_hashes: FrozenStrMapping
    baseline_train: SplitMetrics
    baseline_val: SplitMetrics
    baseline_v1: SplitMetrics
    rejected_proposals: tuple[str, ...] = ()
    evaluations: tuple[CandidateEvaluation, ...] = ()


@dataclass(frozen=True)
class RuntimeCandidateConfig:
    triage_tier: m.Tier
    plan_tier: m.Tier
    execute_tier: m.Tier
    verify_base_tier: m.Tier
    retry_caps: Mapping[m.Stage, int]
    char_budgets: StageCharBudgets
    subtask_char_budgets: StageCharBudgets
    confidence_threshold: float
    task_graph_min_subtasks: int
    clash_strictness: ClashEscalationStrictness


def load_candidate_artifact(path: Path) -> CandidateArtifact:
    res = path if path.is_absolute() or path.exists() else _REPO_ROOT / path
    if not res.is_file():
        raise CandidateArtifactError(f"Candidate artifact not found: {res}")
    try:
        return CandidateArtifact.model_validate_json(res.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, pyd.ValidationError, ValueError) as exc:
        raise CandidateArtifactError(f"Invalid candidate artifact {res}: {exc}") from exc


def load_default_candidate(path: Path | None = None) -> HarnessCandidate:
    return load_candidate_artifact(path or DEFAULT_CANDIDATE_ARTIFACT_PATH).candidate


def resolve_runtime_config(
    candidate: HarnessCandidate | None,
    *,
    artifact_path: Path | None = None,
    char_budgets_override: StageCharBudgets | None = None,
) -> RuntimeCandidateConfig:
    c = candidate if candidate is not None else load_default_candidate(artifact_path)
    ov, b, st, tr = c.stage_tier_overrides, c.stage_char_budgets, m.Stage, m.Tier
    caps = MappingProxyType({s: c.stage_retry_caps.for_stage(s) for s in st})
    sb = char_budgets_override or b.to_stage_budgets()
    sub = char_budgets_override or b.to_stage_budgets(subtask=True)
    return RuntimeCandidateConfig(
        ov.get(st.TRIAGE, tr.FAST),
        ov.get(st.PLAN, tr.BALANCED),
        ov.get(st.EXECUTE, tr.BALANCED),
        ov.get(st.VERIFY, tr.BALANCED),
        caps,
        sb,
        sub,
        c.confidence_escalation_threshold,
        c.task_graph_min_subtasks,
        c.clash_escalation_strictness,
    )


def filter_context_guard_escalation_reasons(
    cg: ContextGuardSession, strictness: ClashEscalationStrictness
) -> tuple[str, ...]:
    reasons = cg.escalation_reasons()
    if strictness is ClashEscalationStrictness.STRICT or "provenance_clash" not in reasons:
        return reasons
    clashes = ContextGuardResult.model_validate(cg.snapshot()).clashes
    if any((not c.resolved_by_tool_fact) or c.policy_forbids for c in clashes):
        return reasons
    return tuple(r for r in reasons if r != "provenance_clash")
