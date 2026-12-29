"""Opt-in native ADK HITL confirmation with SHA-256 binding, TTL, and read-back (ADR-0005/0006)."""

from __future__ import annotations

import hashlib
import hmac
import inspect
import re
from collections import OrderedDict
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Protocol, cast

from pydantic import ValidationError

from tiergate import audit
from tiergate import models as m
from tiergate.adapters.adk import telemetry as tl
from tiergate.policy import ALLOWLISTED_TOOLS

HITL_CACHE_MAX = 1_024
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_PAYLOAD_SHA256_KEY = "tiergate_call_sha256"
_PAYLOAD_ISSUED_AT_KEY = "tiergate_issued_at_utc"
_FUTURE_SKEW_US = 5_000_000
_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=UTC)


@dataclass(frozen=True, slots=True)
class PendingConfirmation:
    """Server-side HITL binding pairing canonical digest with microsecond UTC issuance."""

    call_sha256: str
    issued_at_us: int
    issued_at_utc: str


@dataclass(frozen=True, slots=True)
class HitlOutcome:
    """Structured result of Turn-1 or Turn-2 HITL handling for unified Audit Event emission."""

    decision: m.PolicyGateDecision
    approved_sha: str | None = None
    event_kind: audit.AuditEventKind = audit.AuditEventKind.POLICY_GATE
    call_sha256: str | None = None
    issued_at_utc: str | None = None
    expires_at_utc: str | None = None
    audit_detail: str | None = None
    already_audited: bool = False


type _Args = Mapping[str, m.JsonValue]


class _HintFmtKeys(Protocol):
    def __call__(
        self, n: str, a: _Args, t: float | None, *, unverified_text_keys: Collection[str] = ()
    ) -> str: ...


type HitlHintFormatter = Callable[[str, _Args, float | None], str] | _HintFmtKeys


@dataclass(frozen=True, slots=True)
class HitlRuntime:
    """Shared HITL stores, clock, TTL, and optional formatter passed from TiergateAdkPlugin."""

    pending: OrderedDict[str, PendingConfirmation]
    resolved: OrderedDict[str, None]
    clock: Callable[[], float]
    ttl_s: float | None
    ttl_us: int | None
    hint_fmt: HitlHintFormatter | None


def _hint_kw(fn: HitlHintFormatter, uk: Collection[str]) -> dict[str, object]:
    try:
        ps = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return {}
    p = ps.get("unverified_text_keys")
    ok = (p is not None and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)) or any(
        x.kind is x.VAR_KEYWORD for x in ps.values()
    )
    return {"unverified_text_keys": frozenset(uk)} if ok else {}


def fifo_put[T](
    cache: OrderedDict[str, T], key: str, value: T, *, max_size: int = HITL_CACHE_MAX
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
    """Return deeply frozen JSON-mode validated arguments for a Runbook Triage tool call."""
    if (spec := ALLOWLISTED_TOOLS.get(call.name)) is None:
        return None
    try:
        dumped = spec.args_model.model_validate(dict(call.arguments)).model_dump(mode="json")
        return audit.freeze_json_mapping(cast(Mapping[str, object], dumped))
    except (ValidationError, ValueError, TypeError):
        return None


def _is_sha(v: object) -> bool:
    return isinstance(v, str) and v.isascii() and _SHA256_HEX_RE.fullmatch(v) is not None


def _exp_utc(i_us: int | None, ttl_us: int | None) -> str | None:
    if i_us is None or ttl_us is None:
        return None
    try:
        dt = _EPOCH_UTC + timedelta(microseconds=i_us + ttl_us)
        return dt.isoformat(timespec="microseconds")
    except OverflowError:
        return None


def _has_fr(ev: object, fc_id: str) -> bool:
    c = tl.get_opt(ev, "content")
    ps = tl.get_opt(c, "parts") if c is not None else None
    return (
        isinstance(ps, Sequence)
        and not isinstance(ps, (str, bytes))
        and any(
            (fr := tl.get_opt(p, "function_response")) is not None and tl.get_opt(fr, "id") == fc_id
            for p in cast(Sequence[object], ps)
        )
    )


def _scan_session_events(
    ctx: object | None, fc_id: str
) -> tuple[bool, bool, str | None, str | None, int | None, bool]:
    """Inspect tool_context.session.events for trusted digest, UTC issuance, and replays."""
    sess = tl.get_field(ctx, "session")[1] if ctx is not None else None
    raw = tl.get_field(sess, "events")[1] if sess is not None else None
    if raw is None:
        return False, False, None, None, None, False
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return True, True, None, None, None, False
    evs = cast(Sequence[object], raw)
    req_idx, t_raw, i_raw = cast(int | None, None), cast(object, None), cast(object, None)
    for idx, ev in enumerate(evs):
        act = tl.get_opt(ev, "actions")
        rm = tl.get_opt(act, "requested_tool_confirmations") if act else None
        if isinstance(rm, Mapping) and fc_id in rm:
            req_idx = idx
            rc = cast(Mapping[object, object], rm)[fc_id]
            rp = tl.get_opt(rc, "payload") if rc is not None else None
            pm: Mapping[object, object] = (
                cast(Mapping[object, object], rp) if isinstance(rp, Mapping) else {}
            )
            t_raw, i_raw = pm.get(_PAYLOAD_SHA256_KEY), pm.get(_PAYLOAD_ISSUED_AT_KEY)
    if req_idx is None:
        return True, False, None, None, None, False
    rep = any(_has_fr(evs[j], fc_id) for j in range(req_idx + 1, len(evs)))
    t_sha = cast(str, t_raw) if _is_sha(t_raw) else None
    t_us = audit.parse_strict_utc_iso(i_raw) if isinstance(i_raw, str) else None
    return (
        True,
        False,
        t_sha,
        (i_raw if isinstance(i_raw, str) and t_us is not None else None),
        t_us,
        rep,
    )


def _client_payload_ok(cp_raw: object, t_sha: str, t_utc: str | None) -> bool:
    if not isinstance(cp_raw, Mapping):
        return True
    cp = cast(Mapping[object, object], cp_raw)
    if _PAYLOAD_SHA256_KEY in cp:
        c_sha = cp[_PAYLOAD_SHA256_KEY]
        if not _is_sha(c_sha) or not hmac.compare_digest(cast(str, c_sha), t_sha):
            return False
    if _PAYLOAD_ISSUED_AT_KEY in cp:
        c_ts = cp[_PAYLOAD_ISSUED_AT_KEY]
        if t_utc is None:
            return c_ts is None
        return (
            isinstance(c_ts, str)
            and c_ts.isascii()
            and audit.parse_strict_utc_iso(c_ts) is not None
            and hmac.compare_digest(c_ts, t_utc)
        )
    return True


def handle_hitl_confirmation(
    decision: m.PolicyGateDecision,
    call: m.ToolCall,
    vargs: Mapping[str, m.JsonValue] | None,
    ctx: object | None,
    rt: HitlRuntime,
    emit_t1: Callable[[str, str, str | None], tuple[m.PolicyGateDecision, bool]],
    emit_pub_fail: Callable[[str, str], None],
    *,
    unverified_text_keys: Collection[str] = (),
) -> HitlOutcome:
    """Execute Turn-1 audit-before-publish pause or 10-step Turn-2 server-bound verification."""
    rc, ak = m.PolicyReasonCode, audit.AuditEventKind
    sha, t_utc, e_utc = cast(str | None, None), cast(str | None, None), cast(str | None, None)

    def _d(
        r: m.PolicyReasonCode, msg: str, k: audit.AuditEventKind = ak.HITL_RESOLVED
    ) -> HitlOutcome:
        return HitlOutcome(tl.deny_decision(call.name, r, msg), None, k, sha, t_utc, e_utc)

    try:
        t_conf = tl.get_opt(ctx, "tool_confirmation") if ctx else None
        raw_fc = tl.get_opt(ctx, "function_call_id") if ctx else None
        fc_id = raw_fc if isinstance(raw_fc, str) and raw_fc.strip() else None
        if vargs is None:
            k0 = ak.POLICY_GATE if t_conf is None else ak.HITL_RESOLVED
            return _d(rc.INTERNAL_ERROR, "Missing validated HITL args", k0)
        sha = compute_call_sha256(call.name, vargs)

        if t_conf is None:
            req_fn = tl.get_opt(ctx, "request_confirmation") if ctx else None
            if not callable(req_fn) or fc_id is None:
                return HitlOutcome(decision, None, ak.POLICY_GATE, sha)
            try:
                i_us, i_utc = audit.normalize_utc_timestamp(rt.clock())
                ex_utc = _exp_utc(i_us, rt.ttl_us)
                if rt.ttl_us is not None and ex_utc is None:
                    raise OverflowError("expiry overflow")
            except Exception:
                return _d(rc.INTERNAL_ERROR, "HITL clock failure", ak.POLICY_GATE)
            try:
                uk = unverified_text_keys
                if (fmt := rt.hint_fmt) is None:
                    hint = audit.format_hitl_hint(
                        call.name,
                        vargs,
                        decision.reason_code,
                        ttl_seconds=rt.ttl_s,
                        unverified_text_keys=uk,
                    )
                else:
                    hint = cast(Callable[..., str], fmt)(
                        call.name, vargs, rt.ttl_s, **_hint_kw(fmt, uk)
                    )
                    if not isinstance(hint, str) or not hint.strip():  # pyright: ignore[reportUnnecessaryIsInstance]
                        raise ValueError("Invalid HITL hint formatter output")
            except Exception:
                return _d(rc.INTERNAL_ERROR, "HITL hint formatter failed", ak.POLICY_GATE)
            a_dec, ok = emit_t1(sha, i_utc, ex_utc)
            if not ok:
                return HitlOutcome(a_dec, already_audited=True)
            try:
                req_fn(hint=hint, payload={_PAYLOAD_SHA256_KEY: sha, _PAYLOAD_ISSUED_AT_KEY: i_utc})
            except Exception:
                emit_pub_fail(call.name, sha)
                deny = tl.deny_decision(
                    call.name, rc.INTERNAL_ERROR, audit.DETAIL_HITL_PUBLISH_FAILED
                )
                return HitlOutcome(deny, already_audited=True)
            fifo_put(rt.pending, fc_id, PendingConfirmation(sha, i_us, i_utc))
            return HitlOutcome(decision, already_audited=True)

        if fc_id is None:
            return _d(rc.CONFIRMATION_MISMATCH, "Missing function_call_id")
        has_s, bad_s, s_sha, s_utc, s_us, rep_s = _scan_session_events(ctx, fc_id)
        if bad_s or fc_id in rt.resolved or rep_s:
            return _d(rc.CONFIRMATION_MISMATCH, f"HITL invalid or replay: {call.name}")
        _, confirmed = tl.get_field(t_conf, "confirmed")
        if confirmed is False:
            pop = rt.pending.pop(fc_id, None)
            fifo_put(rt.resolved, fc_id, None)
            t_utc = s_utc if has_s else (pop.issued_at_utc if pop else None)
            e_utc = _exp_utc(s_us if has_s else (pop.issued_at_us if pop else None), rt.ttl_us)
            return _d(rc.APPROVAL_REJECTED, f"Human rejected {call.name}")
        if confirmed is not True:
            return _d(rc.CONFIRMATION_MISMATCH, "Invalid confirmation flag")

        pend = rt.pending.get(fc_id)
        t_sha = s_sha if has_s else (pend.call_sha256 if pend else None)
        t_utc = s_utc if has_s else (pend.issued_at_utc if pend else None)
        t_us = s_us if has_s else (pend.issued_at_us if pend else None)
        if not _is_sha(t_sha):
            return _d(rc.CONFIRMATION_MISMATCH, "Missing trusted HITL digest")
        trusted_sha, e_utc = cast(str, t_sha), _exp_utc(t_us, rt.ttl_us)
        if not _client_payload_ok(tl.get_opt(t_conf, "payload"), trusted_sha, t_utc):
            return _d(rc.CONFIRMATION_MISMATCH, "Client payload mismatch")
        if rt.ttl_us is not None:
            try:
                now_us, _ = audit.normalize_utc_timestamp(rt.clock())
            except Exception:
                return _d(rc.INTERNAL_ERROR, "HITL TTL clock failure")
            if t_us is None or now_us > (t_us + rt.ttl_us) or (t_us - now_us) > _FUTURE_SKEW_US:
                rt.pending.pop(fc_id, None)
                fifo_put(rt.resolved, fc_id, None)
                return _d(rc.CONFIRMATION_EXPIRED, f"Confirmation expired for {call.name}")
        if not hmac.compare_digest(trusted_sha, sha):
            return _d(rc.CONFIRMATION_MISMATCH, "HITL call digest mismatch")

        rt.pending.pop(fc_id, None)
        fifo_put(rt.resolved, fc_id, None)
        ok_d = m.PolicyGateDecision(
            tool_name=call.name,
            verdict=m.PolicyGateVerdict.ALLOW,
            reason_code=rc.MUTATING_ACTION_REQUIRES_APPROVAL,
            detail=f"Human confirmation verified for {call.name}",
        )
        return HitlOutcome(
            ok_d, sha, ak.HITL_RESOLVED, sha, t_utc, e_utc, audit.DETAIL_HITL_VERIFIED
        )
    except Exception as exc:
        return _d(rc.INTERNAL_ERROR, f"HITL error ({tl.exc_detail(exc)})", ak.POLICY_GATE)
