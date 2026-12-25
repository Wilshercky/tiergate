"""Deeply immutable Task Graph domain models (ADR-0003, ADR-0004)."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StrictBool

from tiergate import models as m

MAX_SUBTASKS, MAX_GRAPH_DEPTH = 4, 2
_ROW_KEYS: set[str] = {"subtask_id", "depends_on", "allowed_tools", "read_only", "output_tainted"}
_ROW_KEYS.add("retries")
_RES_KEYS: set[str] = {"valid", "graph_depth", "execution_order", "graph_halted", "budget_overflow"}
_RES_KEYS.add("upstream_output_tainted")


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


class _SubtaskBase(_FrozenGraphModel):
    subtask_id: m.NonEmptyStr
    title: m.NonEmptyStr
    depends_on: tuple[m.NonEmptyStr, ...] = ()
    read_only: StrictBool = False


class ExpectedSubtask(_SubtaskBase):
    allowed_tools: Annotated[tuple[m.NonEmptyStr, ...], Field(min_length=1)]


class SubtaskSpec(_SubtaskBase):
    allowed_tools: tuple[m.NonEmptyStr, ...] = ()
    proposed_tool_calls: tuple[m.ToolCall, ...] = ()
    context_slices: tuple[m.NonEmptyStr, ...] = ()


class TaskGraphValidation(_FrozenGraphModel):
    valid: StrictBool
    subtasks: tuple[SubtaskSpec, ...] = ()
    execution_order: tuple[m.NonEmptyStr, ...] = ()
    graph_depth: m.NonNegativeInt = 0
    errors: tuple[m.NonEmptyStr, ...] = ()


class SubtaskOutcome(_SubtaskBase):
    status: SubtaskStatus
    allowed_tools: tuple[m.NonEmptyStr, ...] = ()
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
    uncovered_plan_decisions: tuple[m.PolicyGateDecision, ...] = ()
    outcomes: tuple[SubtaskOutcome, ...] = ()

    def verify_summary(self) -> Mapping[str, m.JsonValue]:
        """Return a deeply immutable, untrusted-free summary for read-only Verify."""

        def _row(o: SubtaskOutcome) -> Mapping[str, m.JsonValue]:
            d = o.model_dump(mode="python", include=_ROW_KEYS)
            d["status"] = o.status.value
            d["executed_tools"] = tuple(c.name for c in o.executed_tool_calls)
            d["policy_verdicts"] = tuple(x.verdict.value for x in o.policy_decisions)
            d["failure_reason"] = o.failure_reason[:200] if o.failure_reason else None
            return MappingProxyType(d)

        rows: tuple[m.JsonValue, ...] = tuple(_row(o) for o in self.outcomes)
        uv = tuple(d.verdict.value for d in self.uncovered_plan_decisions)
        base = self.model_dump(mode="python", include=_RES_KEYS)
        return MappingProxyType({**base, "uncovered_plan_verdicts": uv, "outcomes": rows})
