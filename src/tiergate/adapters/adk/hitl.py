"""Opt-in native ADK HITL confirmation with server-bound SHA-256 digest verification (ADR-0005)."""

from __future__ import annotations

import hashlib
import hmac
import re
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import cast

from pydantic import ValidationError

from tiergate import models as m
from tiergate.adapters.adk import telemetry as tl
from tiergate.policy import ALLOWLISTED_TOOLS

HITL_CACHE_MAX = 1_024
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_PAYLOAD_SHA256_KEY = "tiergate_call_sha256"


def fifo_put[T](
    cache: OrderedDict[str, T],
    key: str,
    value: T,
    *,
    max_size: int = HITL_CACHE_MAX,
) -> None:
    """Insert into a bounded deterministic FIFO OrderedDict, evicting oldest entry first."""
    if key in cache:
        cache.pop(key)
    elif len(cache) >= max_size:
        cache.popitem(last=False)
    cache[key] = value


def compute_call_sha256(tool_name: str, validated_json_args: Mapping[str, m.JsonValue]) -> str:
    """Compute canonical SHA-256 hex digest over (tool_name, validated JSON-mode arguments)."""
    payload: dict[str, m.JsonValue] = {"tool_name": tool_name, "arguments": validated_json_args}
    return hashlib.sha256(m.canonical_json_dumps(payload).encode("utf-8")).hexdigest()


def validated_runbook_args(call: m.ToolCall) -> Mapping[str, m.JsonValue] | None:
    """Return JSON-mode validated arguments for a built-in Runbook Triage tool call."""
    spec = ALLOWLISTED_TOOLS.get(call.name)
    if spec is None:
        return None
    try:
        dumped = spec.args_model.model_validate(dict(call.arguments)).model_dump(mode="json")
    except (ValidationError, ValueError, TypeError):
        return None
    return cast(Mapping[str, m.JsonValue], dumped)


def _deny(
    tool_name: str, reason: m.PolicyReasonCode, detail: str
) -> tuple[m.PolicyGateDecision, None]:
    return tl.deny_decision(tool_name, reason, detail), None


def _event_has_function_response(event: object, fc_id: str) -> bool:
    content = tl.get_opt(event, "content")
    parts = tl.get_opt(content, "parts") if content is not None else None
    if isinstance(parts, Sequence) and not isinstance(parts, (str, bytes)):
        for part in cast(Sequence[object], parts):
            fr = tl.get_opt(part, "function_response")
            if fr is not None and tl.get_opt(fr, "id") == fc_id:
                return True
    return False


def _scan_session_events(
    tool_context: object | None, fc_id: str
) -> tuple[bool, bool, str | None, bool]:
    """Inspect tool_context.session.events for trusted digest and strictly-later replays."""
    if tool_context is None:
        return False, False, None, False
    has_sess, session = tl.get_field(tool_context, "session")
    if not has_sess or session is None:
        return False, False, None, False
    has_ev, raw_events = tl.get_field(session, "events")
    if not has_ev or raw_events is None:
        return False, False, None, False
    if not isinstance(raw_events, Sequence) or isinstance(raw_events, (str, bytes)):
        return True, True, None, False
    events = cast(Sequence[object], raw_events)
    req_idx: int | None = None
    trusted_raw: object = None
    for idx, event in enumerate(events):
        actions = tl.get_opt(event, "actions")
        req_map = tl.get_opt(actions, "requested_tool_confirmations") if actions else None
        if isinstance(req_map, Mapping) and fc_id in req_map:
            req_idx = idx
            req_conf = cast(Mapping[object, object], req_map)[fc_id]
            req_payload = tl.get_opt(req_conf, "payload") if req_conf is not None else None
            trusted_raw = (
                cast(Mapping[object, object], req_payload).get(_PAYLOAD_SHA256_KEY)
                if isinstance(req_payload, Mapping)
                else None
            )
    if req_idx is None:
        return True, False, None, False
    replayed = any(
        _event_has_function_response(events[j], fc_id) for j in range(req_idx + 1, len(events))
    )
    trusted_sha = (
        trusted_raw
        if isinstance(trusted_raw, str) and _SHA256_HEX_RE.fullmatch(trusted_raw) is not None
        else None
    )
    return True, False, trusted_sha, replayed


def handle_hitl_confirmation(
    *,
    decision: m.PolicyGateDecision,
    call: m.ToolCall,
    validated_json_args: Mapping[str, m.JsonValue] | None,
    tool_context: object | None,
    pending_confirmations: OrderedDict[str, str],
    resolved_confirmations: OrderedDict[str, None],
) -> tuple[m.PolicyGateDecision, str | None]:
    """Execute Turn-1 HITL pause or Turn-2 server-bound SHA-256 resume verification."""
    rc = m.PolicyReasonCode
    try:
        if validated_json_args is None:
            return _deny(call.name, rc.INTERNAL_ERROR, "Missing validated HITL args")
        call_sha256 = compute_call_sha256(call.name, validated_json_args)
        tool_conf = tl.get_opt(tool_context, "tool_confirmation") if tool_context else None
        raw_fc = tl.get_opt(tool_context, "function_call_id") if tool_context else None
        fc_id = raw_fc if isinstance(raw_fc, str) and raw_fc.strip() else None

        if tool_conf is None:
            req_fn = tl.get_opt(tool_context, "request_confirmation") if tool_context else None
            if not callable(req_fn) or fc_id is None:
                return decision, None
            req_fn(
                hint=f"Approve {call.name}: {decision.detail}",
                payload={_PAYLOAD_SHA256_KEY: call_sha256},
            )
            fifo_put(pending_confirmations, fc_id, call_sha256)
            return decision, None

        if fc_id is None:
            return _deny(call.name, rc.CONFIRMATION_MISMATCH, "Missing function_call_id on resume")
        has_sess, malformed, sess_sha, replayed_sess = _scan_session_events(tool_context, fc_id)
        if malformed:
            return _deny(call.name, rc.CONFIRMATION_MISMATCH, "Malformed session.events")
        if fc_id in resolved_confirmations or replayed_sess:
            return _deny(call.name, rc.CONFIRMATION_MISMATCH, f"HITL replay rejected: {call.name}")

        _, confirmed = tl.get_field(tool_conf, "confirmed")
        if confirmed is False:
            pending_confirmations.pop(fc_id, None)
            fifo_put(resolved_confirmations, fc_id, None)
            return _deny(call.name, rc.APPROVAL_REJECTED, f"Human rejected {call.name}")
        if confirmed is not True:
            return _deny(call.name, rc.CONFIRMATION_MISMATCH, "Invalid confirmation flag")

        trusted = sess_sha if has_sess else pending_confirmations.get(fc_id)
        if not isinstance(trusted, str) or _SHA256_HEX_RE.fullmatch(trusted) is None:
            return _deny(call.name, rc.CONFIRMATION_MISMATCH, "Missing trusted HITL digest")

        client_payload = tl.get_opt(tool_conf, "payload")
        if isinstance(client_payload, Mapping) and _PAYLOAD_SHA256_KEY in client_payload:
            c_sha = cast(Mapping[object, object], client_payload)[_PAYLOAD_SHA256_KEY]
            if not isinstance(c_sha, str) or not hmac.compare_digest(c_sha, trusted):
                return _deny(call.name, rc.CONFIRMATION_MISMATCH, "Client payload digest mismatch")
        if not hmac.compare_digest(trusted, call_sha256):
            return _deny(call.name, rc.CONFIRMATION_MISMATCH, "HITL call digest mismatch")

        pending_confirmations.pop(fc_id, None)
        fifo_put(resolved_confirmations, fc_id, None)
        approved = m.PolicyGateDecision(
            tool_name=call.name,
            verdict=m.PolicyGateVerdict.ALLOW,
            reason_code=rc.MUTATING_ACTION_REQUIRES_APPROVAL,
            detail=f"Human confirmation verified for {call.name}",
        )
        return approved, call_sha256
    except Exception as exc:
        return _deny(call.name, rc.INTERNAL_ERROR, f"HITL error ({tl.exc_detail(exc)})")
