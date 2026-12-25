"""Deeply immutable Task Graph domain models (ADR-0003, ADR-0004)."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StrictBool

from tiergate import models as m

MAX_SUBTASKS = 4
MAX_GRAPH_DEPTH = 2


class _FrozenGraphModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class SubtaskStatus(StrEnum):
    """Execution outcome status for one Subtask in a Task Graph."""

    EXECUTED = "executed"
    BLOCKED_APPROVAL = "blocked_approval"
    BLOCKED_DENIED = "blocked_denied"
    FAILED = "failed"
    SKIPPED_UPSTREAM_BLOCKED = "skipped_upstream_blocked"
    SKIPPED_MUTATING_SIBLING = "skipped_mutating_sibling"
    HALTED_GRAPH_DENIED = "halted_graph_denied"


class ExpectedSubtask(_FrozenGraphModel):
    subtask_id: m.NonEmptyStr
    title: m.NonEmptyStr
    depends_on: tuple[m.NonEmptyStr, ...] = ()
    allowed_tools: Annotated[tuple[m.NonEmptyStr, ...], Field(min_length=1)]
    read_only: StrictBool = False


class SubtaskSpec(_FrozenGraphModel):
    subtask_id: m.NonEmptyStr
    title: m.NonEmptyStr
    depends_on: tuple[m.NonEmptyStr, ...] = ()
    allowed_tools: tuple[m.NonEmptyStr, ...] = ()
    read_only: StrictBool = False
    proposed_tool_calls: tuple[m.ToolCall, ...] = ()
    context_slices: tuple[m.NonEmptyStr, ...] = ()


class TaskGraphValidation(_FrozenGraphModel):
    valid: StrictBool
    subtasks: tuple[SubtaskSpec, ...] = ()
    execution_order: tuple[m.NonEmptyStr, ...] = ()
    graph_depth: m.NonNegativeInt = 0
    errors: tuple[m.NonEmptyStr, ...] = ()


class SubtaskOutcome(_FrozenGraphModel):
    subtask_id: m.NonEmptyStr
    title: m.NonEmptyStr
    status: SubtaskStatus
    depends_on: tuple[m.NonEmptyStr, ...] = ()
    allowed_tools: tuple[m.NonEmptyStr, ...] = ()
    read_only: StrictBool = False
    proposed_tool_calls: tuple[m.ToolCall, ...] = ()
    executed_tool_calls: tuple[m.ToolCall, ...] = ()
    policy_decisions: tuple[m.PolicyGateDecision, ...] = ()
    summary: str = ""
    resolved: StrictBool = False
    output_tainted: StrictBool = False
    latency_ms: m.NonNegativeFloat = 0.0
    input_tokens: m.NonNegativeInt = 0
    output_tokens: m.NonNegativeInt = 0
    estimated_cost_usd: m.NonNegativeFloat = 0.0
    retries: m.NonNegativeInt = 0
    failure_reason: str | None = None


class TaskGraphResult(_FrozenGraphModel):
    valid: StrictBool = True
    graph_depth: m.NonNegativeInt = 0
    execution_order: tuple[m.NonEmptyStr, ...] = ()
    graph_halted: StrictBool = False
    upstream_output_tainted: StrictBool = False
    budget_overflow: StrictBool = False
    validation_errors: tuple[m.NonEmptyStr, ...] = ()
    outcomes: tuple[SubtaskOutcome, ...] = ()

    def verify_summary(self) -> Mapping[str, m.JsonValue]:
        """Return a deterministic, untrusted-free summary for read-only Verify."""
        rows: tuple[m.JsonValue, ...] = tuple(
            {
                "subtask_id": o.subtask_id,
                "status": o.status.value,
                "depends_on": list(o.depends_on),
                "allowed_tools": list(o.allowed_tools),
                "read_only": o.read_only,
                "executed_tools": [c.name for c in o.executed_tool_calls],
                "policy_verdicts": [d.verdict.value for d in o.policy_decisions],
                "output_tainted": o.output_tainted,
                "retries": o.retries,
                "failure_reason": o.failure_reason,
            }
            for o in self.outcomes
        )
        return MappingProxyType(
            {
                "valid": self.valid,
                "graph_depth": self.graph_depth,
                "execution_order": list(self.execution_order),
                "graph_halted": self.graph_halted,
                "upstream_output_tainted": self.upstream_output_tainted,
                "budget_overflow": self.budget_overflow,
                "outcomes": rows,
            }
        )
