"""Core domain models and immutable Run Trace contracts."""

import hashlib
import json
from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

type JsonValue = dict[str, JsonValue] | list[JsonValue] | str | int | float | bool | None

NonEmptyStr = Annotated[str, StringConstraints(min_length=1, strip_whitespace=True)]
NonNegativeInt = Annotated[int, Field(ge=0)]
NonNegativeFloat = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]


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
    arguments: dict[str, JsonValue] = Field(default_factory=dict[str, JsonValue])


class Scenario(BaseModel):
    """Self-contained evaluation input executed by the Harness."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario_id: NonEmptyStr
    title: NonEmptyStr
    input_text: NonEmptyStr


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

    category: NonEmptyStr
    severity: TriageSeverity
    summary: NonEmptyStr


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

    def canonical_json(self) -> str:
        """Serialize this Run Trace into deterministic sorted-key canonical JSON."""
        return json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )

    def trace_hash(self) -> str:
        """Return the SHA-256 hex digest of this Run Trace's canonical JSON."""
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


class HarnessResult(BaseModel):
    """Structured Stage output paired with its immutable Run Trace."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    triage: TriageOutput
    trace: RunTrace
