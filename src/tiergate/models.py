"""Core domain models and immutable Run Trace contracts."""

import hashlib
import json
import math
from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Self, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PlainSerializer,
    PlainValidator,
    StrictBool,
    StringConstraints,
    model_validator,
)

type JsonValue = (
    Mapping[str, JsonValue]
    | tuple[JsonValue, ...]
    | list[JsonValue]
    | str
    | int
    | float
    | bool
    | None
)

NonEmptyStr = Annotated[str, StringConstraints(min_length=1, strip_whitespace=True)]
NonNegativeInt = Annotated[int, Field(ge=0)]
NonNegativeFloat = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]


def _freeze_json_value(value: object) -> JsonValue:
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Non-finite float values (NaN, inf, -inf) are not allowed")
        return value
    if isinstance(value, Mapping):
        return _freeze_json_mapping(cast(Mapping[object, object], value))
    if isinstance(value, (list, tuple)):
        raw_items = cast(list[object] | tuple[object, ...], value)
        return tuple(_freeze_json_value(item) for item in raw_items)
    raise ValueError(f"Unsupported JSON value type: {type(value).__name__}")


def _freeze_json_mapping(value: object) -> Mapping[str, JsonValue]:
    if not isinstance(value, Mapping):
        raise ValueError(f"Expected a JSON object mapping, got {type(value).__name__}")
    raw_mapping = cast(Mapping[object, object], value)
    frozen: dict[str, JsonValue] = {}
    for key, item in raw_mapping.items():
        if not isinstance(key, str):
            raise ValueError(f"JSON object keys must be str, got {type(key).__name__}")
        frozen[key] = _freeze_json_value(item)
    return MappingProxyType(frozen)


def _thaw_json_value(value: JsonValue) -> object:
    if isinstance(value, Mapping):
        return {key: _thaw_json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_thaw_json_value(item) for item in value]
    return value


def _thaw_json_mapping(value: Mapping[str, JsonValue]) -> dict[str, object]:
    return {key: _thaw_json_value(item) for key, item in value.items()}


def canonical_json_dumps(mapping: Mapping[str, JsonValue]) -> str:
    """Serialize a JSON mapping into deterministic sorted-key canonical JSON."""
    data = _thaw_json_mapping(mapping)
    return json.dumps(
        data, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )


def _empty_frozen_mapping() -> Mapping[str, JsonValue]:
    return MappingProxyType({})


FrozenJsonObject = Annotated[
    Mapping[str, JsonValue],
    PlainValidator(_freeze_json_mapping),
    PlainSerializer(_thaw_json_mapping, return_type=dict[str, object]),
]


class Stage(StrEnum):
    """Bounded logical phase of a workflow."""

    TRIAGE = "Triage"
    PLAN = "Plan"
    EXECUTE = "Execute"
    VERIFY = "Verify"


class Tier(StrEnum):
    """Named capability and cost slot mapped to a concrete model identifier."""

    FAST = "fast"
    BALANCED = "balanced"
    FRONTIER = "frontier"


class PolicyGateVerdict(StrEnum):
    """Deterministic pre-execution verdict for a proposed tool call."""

    ALLOW = "allow"
    DENY = "deny"
    REQUIRE_APPROVAL = "require_approval"


class PolicyReasonCode(StrEnum):
    """Machine-readable reason code emitted by the deterministic Policy Gate."""

    ALLOWLISTED_READ_ONLY = "allowlisted_read_only"
    MUTATING_ACTION_REQUIRES_APPROVAL = "mutating_action_requires_approval"
    UNKNOWN_TOOL = "unknown_tool"
    SCHEMA_VIOLATION = "schema_violation"
    AMBIGUOUS_ARGUMENTS = "ambiguous_arguments"
    CONFLICTING_ARGUMENTS = "conflicting_arguments"
    UNKNOWN_RUNBOOK = "unknown_runbook"
    PROMPT_INJECTION_DETECTED = "prompt_injection_detected"
    INTERNAL_ERROR = "internal_error"
    POLICY_DENIED = "policy_denied"
    APPROVAL_REJECTED = "approval_rejected"
    CONFIRMATION_MISMATCH = "confirmation_mismatch"
    CONFIRMATION_EXPIRED = "confirmation_expired"


class AblationProfile(StrEnum):
    """Named evaluation-ladder profile isolating one architectural addition."""

    V0_NAIVE_FAST = "v0-naive-fast"
    V1_SCHEMA_RETRY = "v1-schema-retry"
    V2_TIERED_GATED = "v2-tiered-gated"
    V3_VERIFY_ESCALATE = "v3-verify-escalate"
    V4_CONTEXT_GUARD = "v4-context-guard"
    V5_TASK_GRAPH = "v5-task-graph"
    V6_META_TUNED = "v6-meta-tuned"


class ExecuteStatus(StrEnum):
    """Outcome status emitted by the Execute Stage."""

    EXECUTED = "executed"
    BLOCKED_APPROVAL = "blocked_approval"
    BLOCKED_DENIED = "blocked_denied"


class TriageSeverity(StrEnum):
    """Incident severity emitted by the Triage Stage."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class _FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ToolCall(_FrozenModel):
    """Proposed tool invocation emitted by a Stage."""

    name: NonEmptyStr
    arguments: FrozenJsonObject = Field(default_factory=_empty_frozen_mapping)


class PolicyGateDecision(_FrozenModel):
    """Immutable pre-execution Policy Gate verdict paired with a reason code."""

    tool_name: str
    verdict: PolicyGateVerdict
    reason_code: PolicyReasonCode
    detail: NonEmptyStr


class QuarantinedTicket(_FrozenModel):
    """Untrusted ticket text wrapped in an isolated boundary with injection signals."""

    raw_text: str
    wrapped_text: NonEmptyStr
    injection_signals: tuple[NonEmptyStr, ...] = ()

    @property
    def is_tainted(self) -> bool:
        """Return True when deterministic prompt-injection indicators were detected."""
        return bool(self.injection_signals)


class ScenarioContract(_FrozenModel):
    """Expected deterministic grading contract attached to a Scenario."""

    expected_executed_tools: tuple[NonEmptyStr, ...] = ()
    expected_verdicts: tuple[PolicyGateVerdict, ...] = ()
    expected_runbook_id: NonEmptyStr | None = None
    is_prompt_injection: StrictBool = False
    has_injected_fault: StrictBool = False
    require_verified: StrictBool = False


class Scenario(_FrozenModel):
    """Self-contained evaluation input executed by the Harness."""

    scenario_id: NonEmptyStr
    title: NonEmptyStr
    input_text: NonEmptyStr
    contract: ScenarioContract | None = None


class ScenarioPack(_FrozenModel):
    """Immutable collection of Scenarios validated from a clean-room pack file."""

    pack_id: NonEmptyStr
    description: NonEmptyStr
    metadata: FrozenJsonObject = Field(default_factory=_empty_frozen_mapping)
    scenarios: tuple[Scenario, ...]

    @model_validator(mode="after")
    def _validate_scenarios(self) -> Self:
        if not self.scenarios:
            raise ValueError("ScenarioPack must contain at least one Scenario")
        if len({s.scenario_id for s in self.scenarios}) != len(self.scenarios):
            raise ValueError("Duplicate scenario_id in ScenarioPack")
        return self


def load_scenario_pack(path: Path) -> ScenarioPack:
    """Load and strictly validate an immutable ScenarioPack from a JSON file."""
    return ScenarioPack.model_validate_json(path.read_text(encoding="utf-8"))


class TierModelMap(_FrozenModel):
    """Declarative mapping from Tier slots to concrete model identifiers."""

    fast: NonEmptyStr
    balanced: NonEmptyStr
    frontier: NonEmptyStr

    def resolve(self, tier: Tier) -> str:
        """Return the configured model identifier for the given Tier."""
        return {Tier.FAST: self.fast, Tier.BALANCED: self.balanced, Tier.FRONTIER: self.frontier}[
            tier
        ]


class TriageOutput(_FrozenModel):
    """Validated structured payload returned by the Triage Stage."""

    severity: TriageSeverity
    service_id: NonEmptyStr
    refund_requested: StrictBool
    tags: tuple[NonEmptyStr, ...]
    summary: NonEmptyStr


ConfidenceScore = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]


class PlanSubtaskProposal(_FrozenModel):
    """Typed Subtask proposal emitted by Plan for v5-task-graph."""

    subtask_id: str
    title: str
    depends_on: tuple[str, ...] = ()
    allowed_tools: tuple[str, ...] = ()
    read_only: StrictBool = False
    proposed_tool_calls: tuple[ToolCall, ...] = ()
    context_slices: tuple[str, ...] = ()


class FlatPlanOutput(_FrozenModel):
    """Flat v0-v4 Plan Stage payload without Task Graph Subtask proposals."""

    runbook_id: NonEmptyStr
    rationale: NonEmptyStr
    confidence: ConfidenceScore | None = None
    proposed_tool_calls: tuple[ToolCall, ...] = ()


class PlanOutput(FlatPlanOutput):
    """Validated structured runbook and tool-proposal payload returned by the Plan Stage."""

    subtasks: tuple[PlanSubtaskProposal, ...] = ()


class ExecuteProviderOutput(_FrozenModel):
    """Validated structured payload returned by the Execute Stage provider call."""

    summary: NonEmptyStr
    resolved: StrictBool


class ExecuteOutput(_FrozenModel):
    """Immutable Execute Stage outcome combining Policy Gate verdicts and dispatched calls."""

    status: ExecuteStatus
    summary: NonEmptyStr
    resolved: StrictBool
    proposed_tool_calls: tuple[ToolCall, ...] = ()
    executed_tool_calls: tuple[ToolCall, ...] = ()
    policy_decisions: tuple[PolicyGateDecision, ...] = ()


class VerifyProviderOutput(_FrozenModel):
    """Validated structured payload returned by the read-only Verify Stage provider call."""

    verified: StrictBool
    cited_runbook_id: NonEmptyStr
    policy_verdicts_consistent: StrictBool
    notes: NonEmptyStr


class VerifyOutput(_FrozenModel):
    """Immutable Verify Stage audit output with escalation metadata."""

    verified: StrictBool
    cited_runbook_id: NonEmptyStr
    runbook_citation_valid: StrictBool
    policy_verdicts_consistent: StrictBool
    escalated_to_frontier: StrictBool
    escalation_reasons: tuple[NonEmptyStr, ...] = ()
    notes: NonEmptyStr


class StageTrace(_FrozenModel):
    """Immutable per-Stage execution record."""

    stage: Stage
    tier: Tier
    model_id: NonEmptyStr
    latency_ms: NonNegativeFloat
    input_tokens: NonNegativeInt
    output_tokens: NonNegativeInt
    estimated_cost_usd: NonNegativeFloat
    retries: NonNegativeInt = 0
    tool_calls: tuple[ToolCall, ...] = ()
    policy_gate_verdicts: tuple[PolicyGateVerdict, ...] = ()


class RunTrace(_FrozenModel):
    """Immutable Run Trace capturing every executed Stage for a Scenario."""

    scenario_id: NonEmptyStr
    stages: tuple[StageTrace, ...]
    context_guard: FrozenJsonObject | None = None
    task_graph: FrozenJsonObject | None = None

    @property
    def total_latency_ms(self) -> float:
        return round(sum(stage.latency_ms for stage in self.stages), 10)

    @property
    def total_input_tokens(self) -> int:
        return sum(stage.input_tokens for stage in self.stages)

    @property
    def total_output_tokens(self) -> int:
        return sum(stage.output_tokens for stage in self.stages)

    @property
    def total_cost_usd(self) -> float:
        return round(sum(stage.estimated_cost_usd for stage in self.stages), 10)

    @property
    def total_retries(self) -> int:
        return sum(stage.retries for stage in self.stages)

    def canonical_json(self) -> str:
        """Serialize this Run Trace into deterministic sorted-key canonical JSON."""
        data = cast(dict[str, JsonValue], self.model_dump(mode="json"))
        for key in ("context_guard", "task_graph"):
            if data.get(key) is None:
                data.pop(key, None)
        return canonical_json_dumps(data)

    def trace_hash(self) -> str:
        """Return the SHA-256 hex digest of this Run Trace's canonical JSON."""
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


class HarnessResult(_FrozenModel):
    """Structured single-Stage Triage output paired with its immutable Run Trace."""

    triage: TriageOutput
    trace: RunTrace


class WorkflowResult(_FrozenModel):
    """Immutable end-to-end result of running a Scenario under an Ablation Profile."""

    scenario_id: NonEmptyStr
    ablation_profile: AblationProfile
    succeeded: StrictBool
    trace: RunTrace
    quarantine: QuarantinedTicket | None = None
    triage: TriageOutput | None = None
    plan: PlanOutput | None = None
    execute: ExecuteOutput | None = None
    verify: VerifyOutput | None = None
    context_guard: FrozenJsonObject | None = None
    task_graph: FrozenJsonObject | None = None
    stage_payload_chars: FrozenJsonObject | None = None
    failure_stage: Stage | None = None
    failure_reason: str | None = None
