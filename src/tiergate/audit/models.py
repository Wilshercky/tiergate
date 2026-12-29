"""Immutable Audit Event models, static safe details, and microsecond UTC helpers."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from types import MappingProxyType
from typing import Annotated, cast

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator

from tiergate.models import NonEmptyStr, PolicyGateVerdict, PolicyReasonCode, Stage, Tier

type OtelAttributeValue = str | int | float | bool | tuple[str, ...]

EPOCH_UTC = datetime(1970, 1, 1, tzinfo=UTC)
FALLBACK_TIMESTAMP_UTC = "1970-01-01T00:00:00.000000+00:00"
_US = timedelta(microseconds=1)
_STRICT_UTC_ISO_RE = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?(?:Z|\+00:00)"
)
_SHA256_HEX_RE = re.compile(r"[0-9a-f]{64}")


class AuditEventKind(StrEnum):
    """Canonical lifecycle event kinds emitted into Audit Event streams."""

    POLICY_GATE = "policy_gate"
    HITL_REQUESTED = "hitl_requested"
    HITL_RESOLVED = "hitl_resolved"
    TOOL_QUARANTINE = "tool_quarantine"
    CONTEXT_OVERFLOW = "context_overflow"
    MODEL_ROUTE = "model_route"


_RC = PolicyReasonCode
REASON_CODE_DEFAULT_DETAILS: Mapping[PolicyReasonCode, str] = MappingProxyType(
    {
        _RC.ALLOWLISTED_READ_ONLY: "Read-only tool allowed by policy",
        _RC.MUTATING_ACTION_REQUIRES_APPROVAL: "Mutating tool requires human approval",
        _RC.UNKNOWN_TOOL: "Unknown tool denied by closed-world policy",
        _RC.SCHEMA_VIOLATION: "Tool arguments failed schema validation",
        _RC.AMBIGUOUS_ARGUMENTS: "Tool arguments are ambiguous",
        _RC.CONFLICTING_ARGUMENTS: "Tool call conflicts with policy or workflow state",
        _RC.UNKNOWN_RUNBOOK: "Unknown runbook denied",
        _RC.PROMPT_INJECTION_DETECTED: "Blocked due to prompt injection taint",
        _RC.INTERNAL_ERROR: "Blocked due to internal fail-closed error",
        _RC.POLICY_DENIED: "Tool denied by policy",
        _RC.APPROVAL_REJECTED: "Human confirmation rejected",
        _RC.CONFIRMATION_MISMATCH: "Confirmation verification failed",
        _RC.CONFIRMATION_EXPIRED: "Confirmation approval expired",
    }
)

DETAIL_TOOL_QUARANTINE = "Tool output quarantined"
DETAIL_CONTEXT_OVERFLOW = "Context budget overflow short-circuited model call"
DETAIL_MODEL_ROUTE = "Model tier routed"
DETAIL_MODEL_ROUTE_ESCALATED = "Model tier escalated to frontier"
DETAIL_HITL_VERIFIED = "Human confirmation verified"
DETAIL_HITL_PUBLISH_FAILED = "Confirmation request publication failed"
DETAIL_AUDIT_SINK_FAILED = "Audit sink write failed"
DETAIL_AUDIT_CLOCK_FAILED = "Audit clock failure"
DETAIL_AUDIT_LATCHED = "Prior strict audit sink failure latched for this invocation"
DETAIL_RESPONSE_QUARANTINE_TAINT = (
    "Upstream tool already executed; response withheld due to prompt injection taint. "
    "Do not blindly retry side-effecting calls."
)
DETAIL_RESPONSE_QUARANTINE_MEDIA = (
    "Upstream tool already executed; response withheld due to blocked media or unsupported "
    "content type. Do not blindly retry side-effecting calls."
)
DETAIL_RESPONSE_QUARANTINE_SCHEMA = (
    "Upstream tool already executed; response withheld due to response structure cap or "
    "unrecognized result shape. Do not blindly retry side-effecting calls."
)
DETAIL_RESPONSE_QUARANTINE_UPSTREAM_ERROR = (
    "Upstream call failed after dispatch and may have executed; error text withheld. "
    "Do not blindly retry side-effecting calls."
)
DETAIL_RESPONSE_QUARANTINE_AUDIT_FAILED = (
    "Upstream tool already executed; response withheld due to post-execution audit failure. "
    "Do not blindly retry side-effecting calls."
)


def normalize_utc_timestamp(epoch_seconds: float) -> tuple[int, str]:
    """Normalize epoch seconds to exact integer microseconds and strict UTC ISO-8601."""
    raw = cast(object, epoch_seconds)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError("Timestamp must be a finite int or float, not bool")
    try:
        ts = float(raw)
        if not math.isfinite(ts):
            raise ValueError("Timestamp must be finite")
        dt = datetime.fromtimestamp(ts, tz=UTC)
    except (OverflowError, OSError, ValueError) as exc:
        raise ValueError(f"Invalid UTC timestamp: {exc}") from exc
    return (dt - EPOCH_UTC) // _US, dt.isoformat(timespec="microseconds")


def parse_strict_utc_iso(value: object) -> int | None:
    """Parse strict ASCII UTC ISO-8601 into exact integer epoch microseconds, or None."""
    if not isinstance(value, str) or not value.isascii() or not _STRICT_UTC_ISO_RE.fullmatch(value):
        return None
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        return None
    return (dt - EPOCH_UTC) // _US if dt.tzinfo and dt.utcoffset() == timedelta(0) else None


class AuditEvent(BaseModel):
    """Immutable, secret-safe per-decision Audit Event record."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    timestamp_utc: str
    sequence: Annotated[StrictInt, Field(ge=1)]
    kind: AuditEventKind
    scenario_id: NonEmptyStr
    invocation_id: NonEmptyStr
    stage: Stage | None = None
    tier: Tier | None = None
    model_id: NonEmptyStr | None = None
    tool_name: NonEmptyStr | None = None
    verdict: PolicyGateVerdict | None = None
    reason_code: PolicyReasonCode | None = None
    call_sha256: str | None = None
    issued_at_utc: str | None = None
    expires_at_utc: str | None = None
    readback_summary: Annotated[str, Field(max_length=512)] | None = None
    taint_signals: tuple[NonEmptyStr, ...] = ()
    escalation_reasons: tuple[NonEmptyStr, ...] = ()
    detail: str = ""

    @field_validator("timestamp_utc", "issued_at_utc", "expires_at_utc")
    @classmethod
    def _validate_utc(cls, value: str | None) -> str | None:
        if value is not None and parse_strict_utc_iso(value) is None:
            raise ValueError("UTC timestamp field must be strict ASCII UTC ISO-8601")
        return value

    @field_validator("call_sha256")
    @classmethod
    def _validate_call_sha256(cls, value: str | None) -> str | None:
        if value is not None and (not value.isascii() or not _SHA256_HEX_RE.fullmatch(value)):
            raise ValueError("call_sha256 must be a 64-character lowercase hex digest")
        return value

    def to_jsonl(self) -> str:
        return self.model_dump_json()

    def to_otel_attributes(self) -> dict[str, OtelAttributeValue]:
        raw: dict[str, OtelAttributeValue | None] = {
            "tiergate.event.kind": self.kind.value,
            "tiergate.event.sequence": self.sequence,
            "tiergate.scenario_id": self.scenario_id,
            "tiergate.invocation_id": self.invocation_id,
            "tiergate.stage": self.stage.value if self.stage else None,
            "tiergate.tier": self.tier.value if self.tier else None,
            "tiergate.model_id": self.model_id,
            "tiergate.tool.name": self.tool_name,
            "tiergate.policy.verdict": self.verdict.value if self.verdict else None,
            "tiergate.policy.reason_code": self.reason_code.value if self.reason_code else None,
            "tiergate.hitl.call_sha256": self.call_sha256,
            "tiergate.hitl.issued_at_utc": self.issued_at_utc,
            "tiergate.hitl.expires_at_utc": self.expires_at_utc,
            "tiergate.taint.signals": self.taint_signals or None,
            "tiergate.routing.escalation_reasons": self.escalation_reasons or None,
            "gen_ai.tool.name": self.tool_name,
            "gen_ai.request.model": self.model_id,
        }
        return {k: v for k, v in raw.items() if v is not None and v != ""}
