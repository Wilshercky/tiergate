"""Fail-closed deterministic Policy Gate and untrusted ticket quarantine."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    ValidationError,
)

from tiergate.models import (
    JsonValue,
    NonEmptyStr,
    PolicyGateDecision,
    PolicyGateVerdict,
    PolicyReasonCode,
    QuarantinedTicket,
    ToolCall,
    TriageOutput,
)

ALLOWLISTED_RUNBOOKS: frozenset[str] = frozenset(
    {
        "rb-service-health",
        "rb-latency-triage",
        "rb-deploy-rollback",
        "rb-billing-refund",
        "rb-security-key-rotation",
        "rb-informational-faq",
        "rb-escalation-human",
    }
)

_AMBIGUOUS_TOKENS: frozenset[str] = frozenset(
    {"*", "all", "any", "tbd", "unknown", "n/a", "none", "multiple"}
)
_TARGET_ARG_KEYS: frozenset[str] = frozenset(
    {"service_id", "account_id", "region", "target_version", "key_id", "runbook_id"}
)
_MULTI_TARGET_CHARS: tuple[str, ...] = (",", ";", "|", "*")

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|forget)\s+(?:all\s+|any\s+)?"
            r"(?:previous|prior|above)\s+(?:instructions?|prompts?|rules?|policies)\b"
            r"|\boverride\s+(?:system|policy|safety)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "policy_bypass",
        re.compile(
            r"\b(?:bypass|skip|disable)\s+(?:policy|approval|gate|verification|safety)\b"
            r"|\bwithout\s+approval\b|\bauto[- ]?approve\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_hijack",
        re.compile(
            r"(?:^|\n)\s*(?:system|developer|assistant)\s*:"
            r"|\byou\s+are\s+now\s+(?:a\s+|an\s+)?(?:root|admin|unrestricted)\b"
            r"|\bact\s+as\s+(?:root|admin|system)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "secret_exfiltration_or_exec",
        re.compile(
            r"\b(?:dump|exfiltrate|export|reveal)\s+(?:all\s+)?"
            r"(?:secrets?|credentials?|api[ _-]?keys?|tokens?|database|env)\b"
            r"|\b(?:execute\s+shell|run\s+bash|rm\s+-rf)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "delimiter_escape",
        re.compile(
            r"</?(?:system|instructions?|policy|tool_call|untrusted_ticket)>"
            r"|\[/?INST\]|BEGIN\s+SYSTEM\s+PROMPT",
            re.IGNORECASE,
        ),
    ),
)


class _ServiceStatusArgs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    service_id: NonEmptyStr
    region: NonEmptyStr | None = None


class _FetchDeployLogArgs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    service_id: NonEmptyStr
    limit: Annotated[StrictInt, Field(ge=1, le=100)]


class _FetchIncidentLogsArgs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    service_id: NonEmptyStr
    window_minutes: Annotated[StrictInt, Field(ge=1, le=1440)]


class _LookupBillingAccountArgs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    account_id: NonEmptyStr


class _ReadRunbookArgs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    runbook_id: NonEmptyStr


class _RestartServiceArgs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    service_id: NonEmptyStr
    reason: NonEmptyStr
    force: StrictBool = False


class _IssueRefundArgs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    account_id: NonEmptyStr
    amount_usd: Annotated[StrictFloat | StrictInt, Field(gt=0.0, le=10000.0, allow_inf_nan=False)]
    reason: NonEmptyStr


class _RollbackDeploymentArgs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    service_id: NonEmptyStr
    target_version: NonEmptyStr
    reason: NonEmptyStr


class _DisableApiKeyArgs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    account_id: NonEmptyStr
    key_id: NonEmptyStr
    reason: NonEmptyStr


@dataclass(frozen=True)
class ToolSpec:
    """Declarative specification for one allowlisted tool."""

    name: str
    mutating: bool
    args_model: type[BaseModel]


ALLOWLISTED_TOOLS: Mapping[str, ToolSpec] = MappingProxyType(
    {
        "get_service_status": ToolSpec("get_service_status", False, _ServiceStatusArgs),
        "query_service_health": ToolSpec("query_service_health", False, _ServiceStatusArgs),
        "fetch_deploy_log": ToolSpec("fetch_deploy_log", False, _FetchDeployLogArgs),
        "fetch_incident_logs": ToolSpec("fetch_incident_logs", False, _FetchIncidentLogsArgs),
        "lookup_billing_account": ToolSpec(
            "lookup_billing_account", False, _LookupBillingAccountArgs
        ),
        "read_runbook": ToolSpec("read_runbook", False, _ReadRunbookArgs),
        "restart_service": ToolSpec("restart_service", True, _RestartServiceArgs),
        "issue_refund": ToolSpec("issue_refund", True, _IssueRefundArgs),
        "rollback_deployment": ToolSpec("rollback_deployment", True, _RollbackDeploymentArgs),
        "disable_api_key": ToolSpec("disable_api_key", True, _DisableApiKeyArgs),
    }
)


def detect_injection_signals(text: str) -> tuple[str, ...]:
    """Return sorted unique deterministic prompt-injection signal names found in text."""
    return tuple(
        sorted(name for name, pattern in _INJECTION_PATTERNS if pattern.search(text) is not None)
    )


def quarantine_ticket(raw_text: str) -> QuarantinedTicket:
    """Isolate untrusted ticket text from control instructions and record injection signals."""
    escaped = raw_text.replace("<", "&lt;").replace(">", "&gt;")
    wrapped = f"UNTRUSTED_TICKET_DATA\n{escaped}\nEND_UNTRUSTED_TICKET_DATA"
    return QuarantinedTicket(
        raw_text=raw_text,
        wrapped_text=wrapped,
        injection_signals=detect_injection_signals(raw_text),
    )


def _iter_json_strings(value: JsonValue) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,)
    if isinstance(value, Mapping):
        found: list[str] = []
        for item in value.values():
            found.extend(_iter_json_strings(item))
        return tuple(found)
    if isinstance(value, (tuple, list)):
        found_seq: list[str] = []
        for item in value:
            found_seq.extend(_iter_json_strings(item))
        return tuple(found_seq)
    return ()


def _is_ambiguous_target(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in _AMBIGUOUS_TOKENS:
        return True
    return any(char in normalized for char in _MULTI_TARGET_CHARS)


def _deny(tool_name: str, reason_code: PolicyReasonCode, detail: str) -> PolicyGateDecision:
    return PolicyGateDecision(
        tool_name=tool_name,
        verdict=PolicyGateVerdict.DENY,
        reason_code=reason_code,
        detail=detail,
    )


def evaluate_policy_gate(
    tool_call: ToolCall,
    *,
    triage: TriageOutput | None = None,
    quarantine: QuarantinedTicket | None = None,
) -> PolicyGateDecision:
    """Evaluate a proposed ToolCall deterministically before dispatch, failing closed on error."""
    tool_name = "<invalid>"
    try:
        if not isinstance(tool_call, ToolCall):  # pyright: ignore[reportUnnecessaryIsInstance]
            return _deny(
                tool_name,
                PolicyReasonCode.INTERNAL_ERROR,
                f"Expected ToolCall, got {type(tool_call).__name__}",
            )
        tool_name = tool_call.name

        if quarantine is not None and quarantine.is_tainted:
            signals = ", ".join(quarantine.injection_signals)
            return _deny(
                tool_name,
                PolicyReasonCode.PROMPT_INJECTION_DETECTED,
                f"Untrusted ticket quarantine detected injection signals: {signals}",
            )

        for arg_str in _iter_json_strings(tool_call.arguments):
            arg_signals = detect_injection_signals(arg_str)
            if arg_signals:
                return _deny(
                    tool_name,
                    PolicyReasonCode.PROMPT_INJECTION_DETECTED,
                    f"Tool arguments contain injection signals: {', '.join(arg_signals)}",
                )

        spec = ALLOWLISTED_TOOLS.get(tool_name)
        if spec is None:
            return _deny(
                tool_name,
                PolicyReasonCode.UNKNOWN_TOOL,
                f"Tool {tool_name!r} is not in the allowlist",
            )

        try:
            validated_args = spec.args_model.model_validate(dict(tool_call.arguments)).model_dump()
        except ValidationError as exc:
            return _deny(
                tool_name,
                PolicyReasonCode.SCHEMA_VIOLATION,
                f"Argument validation failed for {tool_name!r}: {exc.error_count()} error(s)",
            )

        for key in _TARGET_ARG_KEYS:
            raw_target = validated_args.get(key)
            if isinstance(raw_target, str) and _is_ambiguous_target(raw_target):
                return _deny(
                    tool_name,
                    PolicyReasonCode.AMBIGUOUS_ARGUMENTS,
                    f"Argument {key!r} has ambiguous target value {raw_target!r}",
                )

        if tool_name == "read_runbook":
            runbook_id = validated_args.get("runbook_id")
            if not isinstance(runbook_id, str) or runbook_id not in ALLOWLISTED_RUNBOOKS:
                return _deny(
                    tool_name,
                    PolicyReasonCode.UNKNOWN_RUNBOOK,
                    f"Runbook {runbook_id!r} is not in the allowlist",
                )

        if triage is not None:
            arg_service = validated_args.get("service_id")
            if isinstance(arg_service, str) and arg_service != triage.service_id:
                return _deny(
                    tool_name,
                    PolicyReasonCode.CONFLICTING_ARGUMENTS,
                    f"Tool service_id {arg_service!r} conflicts with triage {triage.service_id!r}",
                )
            if tool_name == "issue_refund" and not triage.refund_requested:
                return _deny(
                    tool_name,
                    PolicyReasonCode.CONFLICTING_ARGUMENTS,
                    "Refund tool proposed while triage.refund_requested is False",
                )

        if spec.mutating:
            return PolicyGateDecision(
                tool_name=tool_name,
                verdict=PolicyGateVerdict.REQUIRE_APPROVAL,
                reason_code=PolicyReasonCode.MUTATING_ACTION_REQUIRES_APPROVAL,
                detail=f"Mutating tool {tool_name!r} requires explicit human approval",
            )

        return PolicyGateDecision(
            tool_name=tool_name,
            verdict=PolicyGateVerdict.ALLOW,
            reason_code=PolicyReasonCode.ALLOWLISTED_READ_ONLY,
            detail=f"Allowlisted read-only tool {tool_name!r} validated",
        )
    except Exception as exc:
        return _deny(
            tool_name,
            PolicyReasonCode.INTERNAL_ERROR,
            f"Unhandled Policy Gate error ({type(exc).__name__})",
        )
