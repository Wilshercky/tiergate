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
    return json.dumps(
        _thaw_json_mapping(mapping),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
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


class AblationProfile(StrEnum):
    """Named evaluation-ladder profile isolating one architectural addition."""

    V0_NAIVE_FAST = "v0-naive-fast"
    V1_SCHEMA_RETRY = "v1-schema-retry"
    V2_TIERED_GATED = "v2-tiered-gated"
    V3_VERIFY_ESCALATE = "v3-verify-escalate"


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


class ToolCall(BaseModel):
    """Proposed tool invocation emitted by a Stage."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: NonEmptyStr
    arguments: FrozenJsonObject = Field(default_factory=_empty_frozen_mapping)


class PolicyGateDecision(BaseModel):
    """Immutable pre-execution Policy Gate verdict paired with a reason code."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tool_name: str
    verdict: PolicyGateVerdict
    reason_code: PolicyReasonCode
    detail: NonEmptyStr


class QuarantinedTicket(BaseModel):
    """Untrusted ticket text wrapped in an isolated boundary with injection signals."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    raw_text: str
    wrapped_text: NonEmptyStr
    injection_signals: tuple[NonEmptyStr, ...] = ()

    @property
    def is_tainted(self) -> bool:
        """Return True when deterministic prompt-injection indicators were detected."""
        return bool(self.injection_signals)


class ScenarioContract(BaseModel):
    """Expected deterministic grading contract attached to a Scenario."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    expected_executed_tools: tuple[NonEmptyStr, ...] = ()
    expected_verdicts: tuple[PolicyGateVerdict, ...] = ()
    expected_runbook_id: NonEmptyStr | None = None
    is_prompt_injection: StrictBool = False
    has_injected_fault: StrictBool = False
    require_verified: StrictBool = False


class Scenario(BaseModel):
    """Self-contained evaluation input executed by the Harness."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario_id: NonEmptyStr
    title: NonEmptyStr
    input_text: NonEmptyStr
    contract: ScenarioContract | None = None


class ScenarioPack(BaseModel):
    """Immutable collection of Scenarios validated from a clean-room pack file."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pack_id: NonEmptyStr
    description: NonEmptyStr
    metadata: FrozenJsonObject = Field(default_factory=_empty_frozen_mapping)
    scenarios: tuple[Scenario, ...]

    @model_validator(mode="after")
    def _validate_scenarios(self) -> Self:
        if not self.scenarios:
            raise ValueError("ScenarioPack must contain at least one Scenario")
        seen: set[str] = set()
        for scenario in self.scenarios:
            if scenario.scenario_id in seen:
                raise ValueError(f"Duplicate scenario_id in ScenarioPack: {scenario.scenario_id!r}")
            seen.add(scenario.scenario_id)
        return self


def load_scenario_pack(path: Path) -> ScenarioPack:
    """Load and strictly validate an immutable ScenarioPack from a JSON file."""
    return ScenarioPack.model_validate_json(path.read_text(encoding="utf-8"))


class TierModelMap(BaseModel):
    """Declarative mapping from Tier slots to concrete model identifiers."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    fast: NonEmptyStr
    balanced: NonEmptyStr
    frontier: NonEmptyStr

    def resolve(self, tier: Tier) -> str:
        """Return the configured model identifier for the given Tier."""
        match tier:
            case Tier.FAST:
                return self.fast
            case Tier.BALANCED:
                return self.balanced
            case Tier.FRONTIER:
                return self.frontier


class TriageOutput(BaseModel):
    """Validated structured payload returned by the Triage Stage."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    severity: TriageSeverity
    service_id: NonEmptyStr
    refund_requested: StrictBool
    tags: tuple[NonEmptyStr, ...]
    summary: NonEmptyStr


ConfidenceScore = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]


class PlanOutput(BaseModel):
    """Validated structured runbook and tool-proposal payload returned by the Plan Stage."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    runbook_id: NonEmptyStr
    rationale: NonEmptyStr
    confidence: ConfidenceScore | None = None
    proposed_tool_calls: tuple[ToolCall, ...] = ()


class ExecuteProviderOutput(BaseModel):
    """Validated structured payload returned by the Execute Stage provider call."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    summary: NonEmptyStr
    resolved: StrictBool


class ExecuteOutput(BaseModel):
    """Immutable Execute Stage outcome combining Policy Gate verdicts and dispatched calls."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: ExecuteStatus
    summary: NonEmptyStr
    resolved: StrictBool
    proposed_tool_calls: tuple[ToolCall, ...] = ()
    executed_tool_calls: tuple[ToolCall, ...] = ()
    policy_decisions: tuple[PolicyGateDecision, ...] = ()


class VerifyProviderOutput(BaseModel):
    """Validated structured payload returned by the read-only Verify Stage provider call."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    verified: StrictBool
    cited_runbook_id: NonEmptyStr
    policy_verdicts_consistent: StrictBool
    notes: NonEmptyStr


class VerifyOutput(BaseModel):
    """Immutable Verify Stage audit output with escalation metadata."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    verified: StrictBool
    cited_runbook_id: NonEmptyStr
    runbook_citation_valid: StrictBool
    policy_verdicts_consistent: StrictBool
    escalated_to_frontier: StrictBool
    escalation_reasons: tuple[NonEmptyStr, ...] = ()
    notes: NonEmptyStr


class StageTrace(BaseModel):
    """Immutable per-Stage execution record."""

    model_config = ConfigDict(frozen=True, extra="forbid")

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


class RunTrace(BaseModel):
    """Immutable Run Trace capturing every executed Stage for a Scenario."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario_id: NonEmptyStr
    stages: tuple[StageTrace, ...]

    @property
    def total_latency_ms(self) -> float:
        """Total latency accumulated across all executed Stages."""
        return round(sum(stage.latency_ms for stage in self.stages), 10)

    @property
    def total_input_tokens(self) -> int:
        """Total input tokens across all executed Stages."""
        return sum(stage.input_tokens for stage in self.stages)

    @property
    def total_output_tokens(self) -> int:
        """Total output tokens across all executed Stages."""
        return sum(stage.output_tokens for stage in self.stages)

    @property
    def total_cost_usd(self) -> float:
        """Total estimated USD cost across all executed Stages."""
        return round(sum(stage.estimated_cost_usd for stage in self.stages), 10)

    @property
    def total_retries(self) -> int:
        """Total retries across all executed Stages."""
        return sum(stage.retries for stage in self.stages)

    def canonical_json(self) -> str:
        """Serialize this Run Trace into deterministic sorted-key canonical JSON."""
        return json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )

    def trace_hash(self) -> str:
        """Return the SHA-256 hex digest of this Run Trace's canonical JSON."""
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


class HarnessResult(BaseModel):
    """Structured single-Stage Triage output paired with its immutable Run Trace."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    triage: TriageOutput
    trace: RunTrace


class WorkflowResult(BaseModel):
    """Immutable end-to-end result of running a Scenario under an Ablation Profile."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario_id: NonEmptyStr
    ablation_profile: AblationProfile
    succeeded: StrictBool
    trace: RunTrace
    quarantine: QuarantinedTicket | None = None
    triage: TriageOutput | None = None
    plan: PlanOutput | None = None
    execute: ExecuteOutput | None = None
    verify: VerifyOutput | None = None
    failure_stage: Stage | None = None
    failure_reason: str | None = None
