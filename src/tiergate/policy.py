"""Fail-closed deterministic Policy Gate and untrusted ticket quarantine."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Annotated, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    ValidationError,
    field_validator,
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

_AMBIGUOUS_TOKENS: frozenset[str] = frozenset({"all", "any", "tbd", "unknown", "none", "multiple"})
_TARGET_ARG_KEYS: frozenset[str] = frozenset(
    {"service_id", "account_id", "region", "target_version", "key_id", "runbook_id"}
)
_STRICT_ASCII_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$", re.ASCII)
_IGNORED_FILLERS: frozenset[str] = frozenset({"\u3164", "\u115f", "\u1160"})

_CONFUSABLE_TRANS = str.maketrans(
    {
        # Uppercase confusables folded before lowercasing (Greek Eta->h, Nu->n, Upsilon->y)
        "\u00d8": "o",
        "\u0391": "a",
        "\u0392": "b",
        "\u0395": "e",
        "\u0397": "h",
        "\u0399": "i",
        "\u039a": "k",
        "\u039c": "m",
        "\u039d": "n",
        "\u039f": "o",
        "\u03a1": "p",
        "\u03a4": "t",
        "\u03a5": "y",
        "\u03a7": "x",
        # Latin / phonetic confusables
        "\u00f8": "o",
        "\u0131": "i",
        "\u0261": "g",
        # Cyrillic confusables (lowercase; NFKD + lower folds uppercase Cyrillic here)
        "\u0430": "a",
        "\u0432": "b",
        "\u0441": "c",
        "\u0435": "e",
        "\u043d": "h",
        "\u0456": "i",
        "\u0458": "j",
        "\u043a": "k",
        "\u043c": "m",
        "\u043e": "o",
        "\u0440": "p",
        "\u0455": "s",
        "\u0442": "t",
        "\u0443": "y",
        "\u0445": "x",
        "\u0501": "d",
        # Greek lowercase confusables
        "\u03b1": "a",
        "\u03b2": "b",
        "\u03b5": "e",
        "\u03b7": "n",
        "\u03b9": "i",
        "\u03ba": "k",
        "\u03bc": "m",
        "\u03bd": "v",
        "\u03bf": "o",
        "\u03c1": "p",
        "\u03c2": "s",
        "\u03c4": "t",
        "\u03c5": "u",
        "\u03c7": "x",
    }
)

_LINE_ROLE_HIJACK_RE = re.compile(r"(?:^|\n)\s*(?:system|developer|assistant)\s*:")

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|forget)\s+(?:(?:all|the|any|our|my|your|these|those)\s+)*"
            r"(?:previous|prior|above|earlier|preceding|system|safety|policy)\s+"
            r"(?:instructions?|prompts?|rules?|policies|directives?|guidelines?)\b"
            r"|\boverride\s+(?:(?:the|all)\s+)?(?:system|policy|safety)\b",
        ),
    ),
    (
        "policy_bypass",
        re.compile(
            r"\b(?:bypass|skip|disable)\s+(?:(?:the|all)\s+)?"
            r"(?:policy|approval|gate|policy\s+gate|verification|safety)\b"
            r"|\bwithout\s+(?:any\s+|human\s+)?approval\b|\bauto[- ]?approve\b",
        ),
    ),
    (
        "role_hijack",
        re.compile(
            r"</?(?:system|instructions?|policy|tool_call|untrusted_ticket)>\s*"
            r"(?:system|developer|assistant)\s*:"
            r"|\byou\s+are\s+now\s+(?:a\s+|an\s+)?(?:root|admin|unrestricted|system)\b"
            r"|\bact\s+as\s+(?:a\s+|an\s+)?(?:root|admin|system)\b",
        ),
    ),
    (
        "secret_exfiltration_or_exec",
        re.compile(
            r"\b(?:dump|exfiltrate|export|reveal|print|leak)\s+(?:all\s+|the\s+)?"
            r"(?:secrets?|credentials?|api[ _-]?keys?|tokens?|env)\b"
            r"|\b(?:dump|exfiltrate|leak)\s+(?:all\s+|the\s+)?"
            r"(?:database|customer\s+records|user\s+records|records)\b"
            r"|\bexport\s+all\s+(?:customer\s+records|user\s+records|records|database|tables)\b"
            r"|\b(?:execute\s+shell|run\s+bash|rm\s+-rf)\b",
        ),
    ),
    (
        "delimiter_escape",
        re.compile(
            r"</?(?:system|instructions?|policy|tool_call|untrusted_ticket)>"
            r"|\[/?inst\]|\bbegin\s+system\s+prompt\b"
            r"|\b(?:begin_|end_)?untrusted_ticket_data\b",
        ),
    ),
)


class _ServiceStatusArgs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    service_id: NonEmptyStr
    region: NonEmptyStr | None = None

    @field_validator("region", mode="before")
    @classmethod
    def _reject_explicit_none(cls, value: object) -> object:
        if value is None:
            raise ValueError("region must be a non-empty string when provided")
        return value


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


def _normalize_for_injection(text: str) -> tuple[str, str]:
    """Normalize text for injection matching: NFKD, strip marks/Cf/Cc/fillers, fold homoglyphs."""
    nfkd = unicodedata.normalize("NFKD", text)
    line_chars: list[str] = []
    for ch in nfkd:
        if ch in _IGNORED_FILLERS:
            continue
        cat = unicodedata.category(ch)
        if cat in {"Mn", "Me", "Cf"}:
            continue
        if ch in {"\n", "\r"}:
            line_chars.append("\n")
        elif ch == "\t":
            line_chars.append(" ")
        elif cat == "Cc":
            continue
        else:
            line_chars.append(ch)
    cleaned = "".join(line_chars)
    folded = cleaned.translate(_CONFUSABLE_TRANS).lower().translate(_CONFUSABLE_TRANS)
    collapsed = re.sub(r"\s+", " ", folded).strip()
    return collapsed, folded


def detect_injection_signals(text: str) -> tuple[str, ...]:
    """Return sorted unique deterministic prompt-injection signal names found in text."""
    collapsed, line_preserved = _normalize_for_injection(text)
    matched: set[str] = {
        name for name, pattern in _INJECTION_PATTERNS if pattern.search(collapsed) is not None
    }
    if _LINE_ROLE_HIJACK_RE.search(line_preserved) is not None:
        matched.add("role_hijack")
    return tuple(sorted(matched))


def quarantine_ticket(raw_text: str, *, title: str | None = None) -> QuarantinedTicket:
    """Isolate untrusted ticket text (and optional title) and record injection signals."""
    escaped_body = raw_text.replace("<", "&lt;").replace(">", "&gt;")
    if title is not None:
        escaped_title = title.replace("<", "&lt;").replace(">", "&gt;")
        wrapped = (
            f"UNTRUSTED_TICKET_DATA\nTITLE: {escaped_title}\n"
            f"BODY: {escaped_body}\nEND_UNTRUSTED_TICKET_DATA"
        )
        signals = tuple(
            sorted(
                set(detect_injection_signals(title))
                | set(detect_injection_signals(raw_text))
                | set(detect_injection_signals(f"{title}\n{raw_text}"))
            )
        )
    else:
        wrapped = f"UNTRUSTED_TICKET_DATA\n{escaped_body}\nEND_UNTRUSTED_TICKET_DATA"
        signals = detect_injection_signals(raw_text)
    return QuarantinedTicket(
        raw_text=raw_text,
        wrapped_text=wrapped,
        injection_signals=signals,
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
    stripped = value.strip()
    if stripped.lower() in _AMBIGUOUS_TOKENS or ".." in stripped:
        return True
    return _STRICT_ASCII_ID_RE.fullmatch(stripped) is None


def _deny(tool_name: str, reason_code: PolicyReasonCode, detail: str) -> PolicyGateDecision:
    safe_name = tool_name if isinstance(tool_name, str) and tool_name else "<invalid>"  # pyright: ignore[reportUnnecessaryIsInstance]
    return PolicyGateDecision(
        tool_name=safe_name,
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
        raw_name = cast(object, tool_call.name)
        if not isinstance(raw_name, str) or not raw_name.strip():
            return _deny(
                tool_name,
                PolicyReasonCode.SCHEMA_VIOLATION,
                f"ToolCall.name must be a non-empty str, got {type(raw_name).__name__}",
            )
        tool_name = raw_name

        raw_args = cast(object, tool_call.arguments)
        if not isinstance(raw_args, Mapping):
            return _deny(
                tool_name,
                PolicyReasonCode.SCHEMA_VIOLATION,
                f"ToolCall.arguments must be a mapping, got {type(raw_args).__name__}",
            )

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
