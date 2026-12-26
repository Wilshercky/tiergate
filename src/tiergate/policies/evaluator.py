"""Fail-closed deterministic Tool Policy evaluator (ADR-0005)."""

from __future__ import annotations

import inspect
import math
import re
from collections.abc import Mapping
from types import MappingProxyType
from typing import cast

from pydantic import ValidationError

from tiergate.models import (
    JsonValue,
    PolicyGateDecision,
    PolicyGateVerdict,
    PolicyReasonCode,
    QuarantinedTicket,
    ToolCall,
)
from tiergate.policies.models import ToolPolicy, ToolPolicyEvaluation, ToolRule
from tiergate.policy import detect_injection_signals

_AMBIGUOUS_TOKENS: frozenset[str] = frozenset({"all", "any", "tbd", "unknown", "none", "multiple"})
_STRICT_ASCII_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$", re.ASCII)


def _is_ambiguous_target(value: str) -> bool:
    stripped = value.strip()
    if value != stripped or stripped.lower() in _AMBIGUOUS_TOKENS or ".." in stripped:
        return True
    return _STRICT_ASCII_ID_RE.fullmatch(stripped) is None


def _thaw_json_value(value: JsonValue) -> object:
    if isinstance(value, Mapping):
        return {key: _thaw_json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_thaw_json_value(item) for item in value]
    return value


def _thaw_json_mapping(value: Mapping[str, JsonValue]) -> dict[str, object]:
    return {key: _thaw_json_value(item) for key, item in value.items()}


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


def _iter_scannable_strings(
    value: JsonValue,
    *,
    skip_top_level_keys: frozenset[str] = frozenset(),
    is_top_level: bool = False,
) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        found: list[str] = []
        for key, item in sorted(value.items(), key=lambda pair: pair[0]):
            if is_top_level and key in skip_top_level_keys:
                continue
            found.append(key)
            found.extend(_iter_scannable_strings(item))
        return found
    if isinstance(value, (tuple, list)):
        found_seq: list[str] = []
        for item in value:
            found_seq.extend(_iter_scannable_strings(item))
        return found_seq
    return []


def _scan_arguments_for_injection(
    args: Mapping[str, JsonValue],
    *,
    skip_top_level_keys: frozenset[str],
) -> tuple[str, ...]:
    matched: set[str] = set()
    for text in _iter_scannable_strings(
        args,
        skip_top_level_keys=skip_top_level_keys,
        is_top_level=True,
    ):
        matched.update(detect_injection_signals(text))
    return tuple(sorted(matched))


def _eval_deny(
    tool_name: str,
    reason_code: PolicyReasonCode,
    detail: str,
    *,
    rule_verdict: PolicyGateVerdict | None = None,
) -> ToolPolicyEvaluation:
    safe_name = tool_name if isinstance(tool_name, str) and tool_name else "<invalid>"  # pyright: ignore[reportUnnecessaryIsInstance]
    return ToolPolicyEvaluation(
        decision=PolicyGateDecision(
            tool_name=safe_name,
            verdict=PolicyGateVerdict.DENY,
            reason_code=reason_code,
            detail=detail,
        ),
        validated_json_args=None,
        rule_verdict=rule_verdict,
    )


def _run_predicate(
    rule: ToolRule,
    tool_name: str,
    frozen_args: Mapping[str, JsonValue],
) -> tuple[PolicyGateVerdict, str | None] | ToolPolicyEvaluation:
    predicate = rule.predicate
    if predicate is None:
        return (rule.verdict, None)
    try:
        raw_result: object = cast(object, predicate(tool_name, frozen_args))
    except Exception as exc:
        msg = f"ToolPolicy predicate failed for {tool_name!r} ({type(exc).__name__})"
        return _eval_deny(
            tool_name, PolicyReasonCode.INTERNAL_ERROR, msg, rule_verdict=rule.verdict
        )

    if inspect.iscoroutine(raw_result):
        raw_result.close()
        msg = f"ToolPolicy predicate for {tool_name!r} returned an unawaited coroutine"
        return _eval_deny(
            tool_name, PolicyReasonCode.INTERNAL_ERROR, msg, rule_verdict=rule.verdict
        )
    if inspect.isawaitable(raw_result):
        msg = f"ToolPolicy predicate for {tool_name!r} returned an awaitable"
        return _eval_deny(
            tool_name, PolicyReasonCode.INTERNAL_ERROR, msg, rule_verdict=rule.verdict
        )

    if isinstance(raw_result, PolicyGateVerdict):
        return (raw_result, None)

    if isinstance(raw_result, tuple):
        raw_tuple = cast(tuple[object, ...], raw_result)
        if len(raw_tuple) == 2:
            verdict_obj, detail_obj = raw_tuple
            if (
                isinstance(verdict_obj, PolicyGateVerdict)
                and isinstance(detail_obj, str)
                and bool(detail_obj.strip())
            ):
                return (verdict_obj, detail_obj.strip())

    msg = f"ToolPolicy predicate for {tool_name!r} returned invalid value"
    return _eval_deny(tool_name, PolicyReasonCode.INTERNAL_ERROR, msg, rule_verdict=rule.verdict)


def _map_final_decision(
    tool_name: str,
    verdict: PolicyGateVerdict,
    custom_detail: str | None,
) -> PolicyGateDecision:
    if verdict is PolicyGateVerdict.ALLOW:
        reason = PolicyReasonCode.ALLOWLISTED_READ_ONLY
        default_detail = f"ToolPolicy allowed tool {tool_name!r}"
    elif verdict is PolicyGateVerdict.REQUIRE_APPROVAL:
        reason = PolicyReasonCode.MUTATING_ACTION_REQUIRES_APPROVAL
        default_detail = f"ToolPolicy requires approval for tool {tool_name!r}"
    else:
        reason = PolicyReasonCode.POLICY_DENIED
        default_detail = f"ToolPolicy denied tool {tool_name!r}"
    return PolicyGateDecision(
        tool_name=tool_name,
        verdict=verdict,
        reason_code=reason,
        detail=custom_detail or default_detail,
    )


def evaluate_tool_policy_detailed(
    call: ToolCall,
    *,
    policy: ToolPolicy,
    quarantine: QuarantinedTicket | None = None,
    tool_output_tainted: bool = False,
) -> ToolPolicyEvaluation:
    """Evaluate a ToolCall against a closed-world ToolPolicy and return detailed metadata."""
    tool_name = "<invalid>"
    try:
        # Phase 1: Input shape & contract validation
        if not isinstance(call, ToolCall):  # pyright: ignore[reportUnnecessaryIsInstance]
            msg = f"Expected ToolCall, got {type(call).__name__}"
            return _eval_deny(tool_name, PolicyReasonCode.INTERNAL_ERROR, msg)
        raw_name = cast(object, call.name)
        if not isinstance(raw_name, str) or not raw_name.strip():
            msg = f"ToolCall.name must be non-empty str, got {type(raw_name).__name__}"
            return _eval_deny(tool_name, PolicyReasonCode.SCHEMA_VIOLATION, msg)
        tool_name = raw_name

        raw_args = cast(object, call.arguments)
        if not isinstance(raw_args, Mapping):
            msg = f"ToolCall.arguments must be mapping, got {type(raw_args).__name__}"
            return _eval_deny(tool_name, PolicyReasonCode.SCHEMA_VIOLATION, msg)
        if not isinstance(policy, ToolPolicy):  # pyright: ignore[reportUnnecessaryIsInstance]
            msg = f"Expected ToolPolicy, got {type(policy).__name__}"
            return _eval_deny(tool_name, PolicyReasonCode.INTERNAL_ERROR, msg)
        if not isinstance(tool_output_tainted, bool):  # pyright: ignore[reportUnnecessaryIsInstance]
            msg = f"tool_output_tainted must be bool, got {type(tool_output_tainted).__name__}"
            return _eval_deny(tool_name, PolicyReasonCode.INTERNAL_ERROR, msg)
        if quarantine is not None and not isinstance(quarantine, QuarantinedTicket):  # pyright: ignore[reportUnnecessaryIsInstance]
            msg = f"Expected QuarantinedTicket or None, got {type(quarantine).__name__}"
            return _eval_deny(tool_name, PolicyReasonCode.INTERNAL_ERROR, msg)

        # Phase 2: Sticky taint lockout (always beats predicates)
        if quarantine is not None and quarantine.is_tainted:
            msg = f"Untrusted ticket injection signals: {', '.join(quarantine.injection_signals)}"
            return _eval_deny(tool_name, PolicyReasonCode.PROMPT_INJECTION_DETECTED, msg)
        if tool_output_tainted:
            msg = "Invocation tainted by prompt-injection signals in prior tool output"
            return _eval_deny(tool_name, PolicyReasonCode.PROMPT_INJECTION_DETECTED, msg)

        # Phase 3: Closed-world lookup & explicit DENY fast-fail
        rule = policy.rules.get(tool_name)
        if rule is None:
            msg = f"Tool {tool_name!r} is not declared in ToolPolicy"
            return _eval_deny(tool_name, PolicyReasonCode.UNKNOWN_TOOL, msg)
        if rule.verdict is PolicyGateVerdict.DENY:
            msg = f"Tool {tool_name!r} is denied by ToolPolicy"
            return _eval_deny(
                tool_name, PolicyReasonCode.POLICY_DENIED, msg, rule_verdict=rule.verdict
            )

        # Phase 4: Strict args_model validation, JSON-mode deep freeze, ambiguity & injection scan
        try:
            validated_model = rule.args_model.model_validate(_thaw_json_mapping(call.arguments))
        except ValidationError as exc:
            msg = f"Argument validation failed for {tool_name!r}: {exc.error_count()} error(s)"
            return _eval_deny(
                tool_name, PolicyReasonCode.SCHEMA_VIOLATION, msg, rule_verdict=rule.verdict
            )

        try:
            frozen_args = _freeze_json_mapping(validated_model.model_dump(mode="json"))
        except ValueError as exc:
            msg = f"Argument JSON canonicalization failed for {tool_name!r}: {exc}"
            return _eval_deny(
                tool_name, PolicyReasonCode.SCHEMA_VIOLATION, msg, rule_verdict=rule.verdict
            )

        for key in sorted(rule.target_arg_keys):
            raw_target = frozen_args.get(key)
            if not isinstance(raw_target, str) or _is_ambiguous_target(raw_target):
                msg = f"Argument {key!r} has ambiguous target {raw_target!r}"
                return _eval_deny(
                    tool_name,
                    PolicyReasonCode.AMBIGUOUS_ARGUMENTS,
                    msg,
                    rule_verdict=rule.verdict,
                )

        if arg_signals := _scan_arguments_for_injection(
            frozen_args,
            skip_top_level_keys=rule.allow_untrusted_arg_keys,
        ):
            msg = f"Tool arguments injection signals: {', '.join(arg_signals)}"
            return _eval_deny(
                tool_name,
                PolicyReasonCode.PROMPT_INJECTION_DETECTED,
                msg,
                rule_verdict=rule.verdict,
            )

        # Phase 5: Optional sync predicate & escalation full re-scan
        pred_outcome = _run_predicate(rule, tool_name, frozen_args)
        if isinstance(pred_outcome, ToolPolicyEvaluation):
            return pred_outcome
        final_verdict, custom_detail = pred_outcome

        if (
            rule.verdict is PolicyGateVerdict.ALLOW
            and rule.allow_untrusted_arg_keys
            and final_verdict is PolicyGateVerdict.REQUIRE_APPROVAL
            and (
                escalated_signals := _scan_arguments_for_injection(
                    frozen_args,
                    skip_top_level_keys=frozenset(),
                )
            )
        ):
            msg = (
                "Tool arguments injection signals after approval escalation: "
                f"{', '.join(escalated_signals)}"
            )
            return _eval_deny(
                tool_name,
                PolicyReasonCode.PROMPT_INJECTION_DETECTED,
                msg,
                rule_verdict=rule.verdict,
            )

        # Phase 6: Map final verdict and return detailed evaluation
        return ToolPolicyEvaluation(
            decision=_map_final_decision(tool_name, final_verdict, custom_detail),
            validated_json_args=frozen_args,
            rule_verdict=rule.verdict,
        )
    except Exception as exc:
        msg = f"Unhandled ToolPolicy evaluation error ({type(exc).__name__})"
        return _eval_deny(tool_name, PolicyReasonCode.INTERNAL_ERROR, msg)


def evaluate_tool_policy(
    call: ToolCall,
    *,
    policy: ToolPolicy,
    quarantine: QuarantinedTicket | None = None,
    tool_output_tainted: bool = False,
) -> PolicyGateDecision:
    """Evaluate a ToolCall against a closed-world ToolPolicy, returning its PolicyGateDecision."""
    return evaluate_tool_policy_detailed(
        call,
        policy=policy,
        quarantine=quarantine,
        tool_output_tainted=tool_output_tainted,
    ).decision
