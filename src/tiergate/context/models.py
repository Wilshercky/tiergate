"""Immutable Context Guard domain models (ADR-0003)."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StrictBool

from tiergate.models import NonEmptyStr, NonNegativeInt, Stage

PositiveInt = Annotated[int, Field(ge=1)]


class _FrozenContextModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ContextSource(StrEnum):
    """Provenance label defining precedence rank when facts contradict."""

    POLICY = "policy"
    TOOL_FACT = "tool_fact"
    RUNBOOK = "runbook"
    USER_TICKET = "user_ticket"


CONTEXT_SOURCE_RANK: Mapping[ContextSource, int] = MappingProxyType(
    {
        ContextSource.POLICY: 4,
        ContextSource.TOOL_FACT: 3,
        ContextSource.RUNBOOK: 2,
        ContextSource.USER_TICKET: 1,
    }
)
CLASH_FIELDS: frozenset[str] = frozenset({"service_id", "environment", "eligibility", "runbook_id"})


class ContextFact(_FrozenContextModel):
    field: NonEmptyStr
    value: NonEmptyStr
    source: ContextSource


class ProvenanceClash(_FrozenContextModel):
    field: NonEmptyStr
    winning_source: ContextSource
    winning_value: NonEmptyStr
    losing_sources: tuple[ContextSource, ...]
    losing_values: tuple[NonEmptyStr, ...]
    resolved_by_tool_fact: StrictBool
    policy_forbids: StrictBool = False


class ExternalToolOutput(_FrozenContextModel):
    tool_name: NonEmptyStr
    output_text: str
    source: ContextSource = ContextSource.TOOL_FACT


class QuarantinedToolOutput(_FrozenContextModel):
    tool_name: NonEmptyStr
    source: ContextSource = ContextSource.TOOL_FACT
    wrapped_text: NonEmptyStr
    injection_signals: tuple[NonEmptyStr, ...] = ()

    @property
    def is_tainted(self) -> bool:
        return bool(self.injection_signals)


class ScenarioContext(_FrozenContextModel):
    failure_class: NonEmptyStr | None = None
    split: NonEmptyStr | None = None
    context_facts: tuple[ContextFact, ...] = ()
    external_tool_outputs: tuple[ExternalToolOutput, ...] = ()
    verbose_logs: str | None = None
    critical_signal: NonEmptyStr | None = None
    clash_field: NonEmptyStr | None = None
    runbook_prose: str | None = None
    declared_tools: tuple[NonEmptyStr, ...] | None = None
    upstream_outputs: tuple[NonEmptyStr, ...] = ()


class StageCharBudgets(_FrozenContextModel):
    triage: PositiveInt = 2000
    plan: PositiveInt = 2400
    execute: PositiveInt = 2000
    verify: PositiveInt = 2400

    def for_stage(self, stage: Stage) -> int:
        return int(getattr(self, stage.value.lower()))


class ToolSchemaSummary(_FrozenContextModel):
    name: NonEmptyStr
    mutating: StrictBool
    required_fields: tuple[NonEmptyStr, ...] = ()
    optional_fields: tuple[NonEmptyStr, ...] = ()


class ContextProjection(_FrozenContextModel):
    stage: Stage
    char_budget: PositiveInt
    raw_chars: NonNegativeInt
    projected_chars: NonNegativeInt
    compacted: StrictBool
    omitted_chars: NonNegativeInt = 0
    budget_overflow: StrictBool = False
    read_only: StrictBool
    allowed_tool_schemas: tuple[ToolSchemaSummary, ...] = ()
    p0_text: str
    p1_text: str = ""
    p2_text: str = ""
    p3_text: str = ""
    p4_text: str = ""
    tainted: StrictBool = False
    clashes: tuple[ProvenanceClash, ...] = ()
    quarantined_tool_outputs: tuple[QuarantinedToolOutput, ...] = ()


class ContextGuardResult(_FrozenContextModel):
    projections: tuple[ContextProjection, ...] = ()
    clashes: tuple[ProvenanceClash, ...] = ()
    quarantined_tool_outputs: tuple[QuarantinedToolOutput, ...] = ()
    tool_output_tainted: StrictBool = False
    budget_overflow: StrictBool = False
    compacted_stages: tuple[Stage, ...] = ()
    taint_signals: tuple[NonEmptyStr, ...] = ()
