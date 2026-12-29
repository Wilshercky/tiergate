"""Invocation-isolated TiergateAdkPlugin and lazy google-adk BasePlugin bridge (ADR-0003)."""

from __future__ import annotations

import importlib
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from typing import Any, cast

from pydantic import BaseModel, ValidationError

from tiergate import audit
from tiergate import models as m
from tiergate.adapters.adk import context_guard as cg
from tiergate.adapters.adk import hitl
from tiergate.adapters.adk import quarantine as qr
from tiergate.adapters.adk import telemetry as tl
from tiergate.context import models as cm
from tiergate.harness import VERIFY_CONFIDENCE_THRESHOLD
from tiergate.policies import ToolPolicy, ToolPolicyEvaluation, evaluate_tool_policy_detailed
from tiergate.policy import ALLOWLISTED_RUNBOOKS, evaluate_policy_gate

DEFAULT_TIER_MODELS = m.TierModelMap(
    fast="gemini-3.5-flash-lite",
    balanced="gemini-helium",
    frontier="gemini-4-neon",
)

_DEF_KEY = "__default__"


class _InvocationState:
    def __init__(
        self,
        iid: str = _DEF_KEY,
        q: m.QuarantinedTicket | None = None,
        tr: m.TriageOutput | None = None,
        facts: tuple[cm.ContextFact, ...] = (),
    ) -> None:
        self.iid, self.quarantine, self.triage = iid, q, tr
        self.malformed_input_error, self.audit_failed_error = (
            cast(str | None, None),
            cast(str | None, None),
        )
        self.plan, self.verify = (
            cast(m.PlanOutput | None, None),
            cast(tl.VerifySummary | None, None),
        )
        self.verify_completed, self.model_start_ts = False, cast(float | None, None)
        self.routed_stage, self.routed_tier = cast(m.Stage | None, None), cast(m.Tier | None, None)
        self.scan_cache: dict[bytes, m.QuarantinedTicket | None] = {}
        self.traces, self.decisions = list[m.StageTrace](), list[m.PolicyGateDecision]()
        self.proposed, self.executed = list[m.ToolCall](), list[m.ToolCall]()
        self.pending: list[tuple[m.PolicyGateVerdict, m.ToolCall | None]] = []
        self.hitl_approved_calls, self.audit_events, self._audit_seq = (
            set[str](),
            list[audit.AuditEvent](),
            0,
        )
        self.cg = cg.AdkContextGuardState(facts)

    def note_err(self, err: Exception | str) -> None:
        if self.malformed_input_error is None:
            self.malformed_input_error = err if isinstance(err, str) else tl.exc_detail(err)

    def next_seq(self) -> int:
        self._audit_seq += 1
        return self._audit_seq


def _latch_user_content(inv: _InvocationState, raw: object) -> None:
    if raw is None or (inv.quarantine is not None and inv.quarantine.is_tainted):
        return
    try:
        q = qr.quarantine_user_chunks_cached(qr.extract_user_content_chunks(raw), inv.scan_cache)
    except Exception as exc:
        inv.note_err(exc)
        return
    if q is not None and (q.is_tainted or inv.quarantine is None):
        inv.quarantine = q


def _latch_ctx(inv: _InvocationState, ctx: object | None) -> None:
    if ctx is None or (inv.quarantine is not None and inv.quarantine.is_tainted):
        return
    try:
        _latch_user_content(inv, qr.get_user_content(ctx))
    except Exception as exc:
        inv.note_err(exc)
    if inv.quarantine is None or not inv.quarantine.is_tainted:
        try:
            q = qr.quarantine_from_state(tl.read_state(ctx), ctx, scan_cache=inv.scan_cache)
        except Exception as exc:
            inv.note_err(exc)
        else:
            if q is not None and q.is_tainted:
                inv.quarantine = q


def _eval_tool(
    rt: object,
    ra: object,
    ctx: object | None,
    tr: m.TriageOutput | None = None,
    q: m.QuarantinedTicket | None = None,
    inv: _InvocationState | None = None,
    policy: ToolPolicy | None = None,
) -> tuple[
    m.PolicyGateDecision,
    m.ToolCall | None,
    m.QuarantinedTicket | None,
    ToolPolicyEvaluation | None,
]:
    name, rc = "<invalid>", m.PolicyReasonCode
    if inv is not None:
        tr, q = inv.triage, inv.quarantine
    pl, err, cache = (
        (inv.plan, inv.malformed_input_error, inv.scan_cache) if inv else (None, None, None)
    )
    tool_tainted = inv.cg.tool_output_tainted if inv else False
    try:
        if rt is tl.UNSET or ra is tl.UNSET:
            return (
                tl.deny_decision(name, rc.SCHEMA_VIOLATION, "Missing tool/args"),
                None,
                None,
                None,
            )
        rn = rt if isinstance(rt, str) else getattr(rt, "name", None)
        if not isinstance(rn, str) or not rn.strip() or not isinstance(ra, Mapping):
            bad = rn.strip() if isinstance(rn, str) and rn.strip() else name
            return tl.deny_decision(bad, rc.SCHEMA_VIOLATION, "Bad tool/args"), None, None, None
        name = rn.strip()
        try:
            call = m.ToolCall(name=name, arguments=cast(Mapping[str, Any], ra))
        except (ValidationError, ValueError, TypeError) as exc:
            return (
                tl.deny_decision(name, rc.SCHEMA_VIOLATION, f"Bad args ({exc})"),
                None,
                None,
                None,
            )
        st = tl.read_state(ctx)
        rq = None if (q and q.is_tainted) else qr.quarantine_from_state(st, ctx, scan_cache=cache)
        aq = rq if (rq is not None and rq.is_tainted) else (q or rq)
        is_tainted = (aq is not None and aq.is_tainted) or tool_tainted
        if not is_tainted and err is not None:
            return tl.deny_decision(name, rc.INTERNAL_ERROR, err), call, aq, None
        if policy is not None:
            ev = evaluate_tool_policy_detailed(
                call, policy=policy, quarantine=aq, tool_output_tainted=tool_tainted
            )
            return ev.decision, call, aq, ev
        rtr = st.get("triage") if tr is None else tr
        atr = (
            rtr
            if (rtr is None or isinstance(rtr, m.TriageOutput))
            else m.TriageOutput.model_validate(rtr)
        )
        rpl = st.get("plan") if pl is None else pl
        if rpl is not None and not isinstance(rpl, m.PlanOutput):
            raise tl.AdkCallbackError("Invalid plan in state")
        if rpl is not None and rpl.runbook_id not in ALLOWLISTED_RUNBOOKS:
            return tl.deny_decision(name, rc.UNKNOWN_RUNBOOK, "Runbook denied"), call, aq, None
        return evaluate_policy_gate(call, triage=atr, quarantine=aq), call, aq, None
    except Exception as exc:
        return tl.deny_decision(name, rc.INTERNAL_ERROR, f"ADK error ({exc})"), None, None, None


def before_tool_callback(
    tool: object = tl.UNSET,
    args: object = tl.UNSET,
    tool_context: object | None = None,
    *,
    tool_name: object = tl.UNSET,
    tool_args: object = tl.UNSET,
    triage: m.TriageOutput | None = None,
    quarantine: m.QuarantinedTicket | None = None,
    policy: ToolPolicy | None = None,
) -> dict[str, object] | None:
    """Stateless fail-closed ADK before_tool_callback supporting Runbook or custom Tool Policy."""
    if policy is not None and not isinstance(policy, ToolPolicy):  # pyright: ignore[reportUnnecessaryIsInstance]
        rt_opt = tool if tool is not tl.UNSET else tool_name
        rn = rt_opt if isinstance(rt_opt, str) else getattr(rt_opt, "name", None)
        safe = rn.strip() if isinstance(rn, str) and rn.strip() else "<invalid>"
        d = tl.deny_decision(safe, m.PolicyReasonCode.INTERNAL_ERROR, "Invalid policy type")
        return tl.block_payload(d)
    try:
        rt, ra = tl.resolve_tool_inputs(tool, args, tool_name, tool_args)
    except tl.AdkCallbackError as exc:
        d = tl.deny_decision("<invalid>", m.PolicyReasonCode.SCHEMA_VIOLATION, str(exc))
        return tl.block_payload(d)
    d, _, _, _ = _eval_tool(rt, ra, tool_context, triage, quarantine, policy=policy)
    return None if d.verdict is m.PolicyGateVerdict.ALLOW else tl.block_payload(d)


def after_tool_callback(
    tool: object = tl.UNSET,
    args: object = tl.UNSET,
    tool_context: object | None = None,
    tool_response: object = tl.UNSET,
    *,
    tool_name: object = tl.UNSET,
    tool_args: object = tl.UNSET,
    result: object = tl.UNSET,
    enable_tool_output_quarantine: bool = True,
) -> dict[str, Any] | None:
    """Stateless ADK after_tool_callback quarantining tool outputs across agent/plugin kwargs."""
    _ = tool_context
    if not isinstance(enable_tool_output_quarantine, bool):  # pyright: ignore[reportUnnecessaryIsInstance]
        return qr.fail_closed_tool_output("<invalid>", "invalid_tool_callback_input", "bool req")[1]
    try:
        rt, _, rr = tl.resolve_after_tool_inputs(
            tool, args, tool_response, tool_name, tool_args, result
        )
    except tl.AdkCallbackError as exc:
        return qr.fail_closed_tool_output("<invalid>", "invalid_tool_callback_input", str(exc))[1]
    return qr.quarantine_adk_tool_response(rt, rr)[1] if enable_tool_output_quarantine else None


def after_model_callback(
    callback_context: object,
    llm_response: object,
    *,
    tier_models: m.TierModelMap,
    pricing_per_million_tokens: Mapping[m.Tier, tuple[float, float]] | None = None,
    strict_telemetry: bool = False,
    default_stage: m.Stage | None = None,
    agent_stage_map: Mapping[str, m.Stage] | None = None,
) -> None:
    """Stateless ADK after_model_callback validating payload/telemetry and returning None."""
    p = TiergateAdkPlugin(
        scenario_id="_stateless",
        tier_models=tier_models,
        pricing_per_million_tokens=pricing_per_million_tokens,
        strict_telemetry=strict_telemetry,
        default_stage=default_stage,
        agent_stage_map=agent_stage_map,
    )
    p.after_model_callback(callback_context, llm_response)


def _async_bridge(fn: Callable[..., Any], *, pass_ret: bool = True) -> Any:
    async def _cb(_self: Any, **kw: Any) -> Any:
        res = fn(**kw)
        return res if pass_ret else None

    return _cb


def _detect_chained_tool_result(plugins_mod: object) -> Any | None:
    if (cls := getattr(plugins_mod, "ChainedToolResult", None)) is not None:
        return cls
    if (bp_attr := getattr(plugins_mod, "base_plugin", None)) is not None and (
        cls := getattr(bp_attr, "ChainedToolResult", None)
    ) is not None:
        return cls
    if hasattr(plugins_mod, "__path__"):
        try:
            bp_mod = importlib.import_module("google.adk.plugins.base_plugin")
        except ImportError:
            return None
        return getattr(bp_mod, "ChainedToolResult", None)
    return None


class TiergateAdkPlugin:
    """Stateful ADK callback/plugin adapter with per-invocation Run Trace isolation."""

    def __init__(
        self,
        *,
        scenario_id: str = "adk-session",
        tier_models: m.TierModelMap | None = None,
        policy: ToolPolicy | None = None,
        enable_hitl_confirmation: bool = False,
        quarantine: m.QuarantinedTicket | None = None,
        triage: m.TriageOutput | None = None,
        pricing_per_million_tokens: Mapping[m.Tier, tuple[float, float]] | None = None,
        strict_telemetry: bool = False,
        default_stage: m.Stage | None = None,
        agent_stage_map: Mapping[str, m.Stage] | None = None,
        enable_context_guard: bool = False,
        enable_tool_output_quarantine: bool | None = None,
        enable_context_budget: bool | None = None,
        enable_context_clash_guard: bool | None = None,
        stage_char_budgets: cm.StageCharBudgets | None = None,
        context_facts: Sequence[cm.ContextFact] | None = None,
        hitl_confirmation_ttl_seconds: float | None = None,
        clock: Callable[[], float] | None = None,
        hitl_hint_formatter: hitl.HitlHintFormatter | None = None,
        audit_sink: audit.AuditSink | None = None,
        audit_fail_closed: bool = True,
        enable_model_routing: bool = False,
        stage_tier_map: Mapping[m.Stage, m.Tier] | None = None,
        escalate_on_risk: bool = True,
    ) -> None:
        if not isinstance(scenario_id, str) or not scenario_id.strip():  # pyright: ignore[reportUnnecessaryIsInstance]
            raise tl.AdkCallbackError("scenario_id must be a non-empty string")
        resolved_models = DEFAULT_TIER_MODELS if tier_models is None else tier_models
        if not isinstance(resolved_models, m.TierModelMap):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise tl.AdkCallbackError(f"tier_models: {type(resolved_models).__name__}")
        if policy is not None and not isinstance(policy, ToolPolicy):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise tl.AdkCallbackError(f"policy: {type(policy).__name__}")
        b_flags: tuple[object, ...] = (
            enable_hitl_confirmation,
            audit_fail_closed,
            enable_model_routing,
            escalate_on_risk,
        )
        if not all(isinstance(cast(object, f), bool) for f in b_flags):
            raise tl.AdkCallbackError("Plugin boolean flags must be bool")
        self._hitl_ttl, self._hitl_ttl_us = tl.normalize_hitl_ttl(hitl_confirmation_ttl_seconds)
        if (clock is not None and not callable(clock)) or (
            hitl_hint_formatter is not None and not callable(hitl_hint_formatter)
        ):
            raise tl.AdkCallbackError("clock and hitl_hint_formatter must be callable or None")
        if audit_sink is not None:
            try:
                audit.validate_audit_sink(audit_sink)
            except TypeError as exc:
                raise tl.AdkCallbackError(str(exc)) from exc
        self._stage_tier_map = tl.normalize_stage_tier_map(stage_tier_map)
        self._ds, self._amap = tl.normalize_stage_defaults(default_stage, agent_stage_map)
        self._cg = cg.build_context_guard_config(
            enable_context_guard,
            enable_tool_output_quarantine,
            enable_context_budget,
            enable_context_clash_guard,
            stage_char_budgets,
            context_facts,
        )
        self._sid, self._models, self._policy = scenario_id.strip(), resolved_models, policy
        self._enable_hitl_confirmation = enable_hitl_confirmation
        self._clock: Callable[[], float] = time.time if clock is None else clock
        self._audit_sink, self._audit_fail_closed = audit_sink, audit_fail_closed
        self._enable_model_routing, self._escalate_on_risk = enable_model_routing, escalate_on_risk
        self._init_q, self._init_t = quarantine, triage
        self._pricing, self._strict = pricing_per_million_tokens, strict_telemetry
        self._invs: dict[str, _InvocationState] = {}
        self._pending_confirmations: OrderedDict[str, hitl.PendingConfirmation] = OrderedDict()
        self._resolved_confirmations: OrderedDict[str, None] = OrderedDict()
        p_c, r_c = self._pending_confirmations, self._resolved_confirmations
        self._hitl_rt = hitl.HitlRuntime(
            p_c, r_c, self._clock, self._hitl_ttl, self._hitl_ttl_us, hitl_hint_formatter
        )
        self._last_key, self.last_summary = _DEF_KEY, cast(tl.AdkRunSummary | None, None)

    @property
    def context_guard_config(self) -> cg.AdkContextGuardConfig:
        return self._cg

    def _inv(self, ctx: object | None) -> _InvocationState:
        iid = tl.get_opt(ctx, "invocation_id") if ctx is not None else None
        key = iid.strip() if isinstance(iid, str) and iid.strip() else _DEF_KEY
        self._last_key = key
        if (inv := self._invs.get(key)) is None:
            inv = _InvocationState(key, self._init_q, self._init_t, self._cg.context_facts)
            self._invs[key] = inv
        return inv

    def _gate(
        self,
        inv: _InvocationState,
        d: m.PolicyGateDecision,
        c: m.ToolCall | None,
        *,
        rule_verdict: m.PolicyGateVerdict | None = None,
    ) -> m.PolicyGateDecision:
        if not self._cg.any_enabled:
            return d
        return cg.apply_context_guard_tool_gate(
            d,
            c,
            self._cg,
            inv.cg,
            inv.quarantine,
            inv.plan,
            policy_mode=self._policy is not None,
            rule_verdict=rule_verdict,
        )

    def _refresh_clashes(self, inv: _InvocationState, ctx: object | None) -> None:
        if self._cg.context_clash_guard:
            try:
                if (err := cg.refresh_clashes(inv.cg, tl.read_state(ctx))) is not None:
                    inv.note_err(err)
            except Exception as exc:
                inv.note_err(exc)

    @property
    def triage(self) -> m.TriageOutput | None:
        return c.triage if (c := self._invs.get(self._last_key)) is not None else self._init_t

    @property
    def decisions(self) -> tuple[m.PolicyGateDecision, ...]:
        return tuple(c.decisions) if (c := self._invs.get(self._last_key)) is not None else ()

    @property
    def proposed_tool_calls(self) -> tuple[m.ToolCall, ...]:
        return tuple(c.proposed) if (c := self._invs.get(self._last_key)) is not None else ()

    @property
    def executed_tool_calls(self) -> tuple[m.ToolCall, ...]:
        return tuple(c.executed) if (c := self._invs.get(self._last_key)) is not None else ()

    @property
    def stage_traces(self) -> tuple[m.StageTrace, ...]:
        return tuple(c.traces) if (c := self._invs.get(self._last_key)) is not None else ()

    @property
    def audit_events(self) -> tuple[audit.AuditEvent, ...]:
        return tuple(c.audit_events) if (c := self._invs.get(self._last_key)) is not None else ()

    def _taint_signals(self, inv: _InvocationState) -> tuple[str, ...]:
        qs = inv.quarantine.injection_signals if inv.quarantine is not None else ()
        return tuple(sorted(inv.cg.taint_signals | set(qs)))

    def _resolve_st(
        self,
        ctx: object,
        st: tl.StateView,
        fb: m.Stage | None = None,
        stm: Mapping[m.Stage, m.Tier] | None = None,
    ) -> tuple[m.Stage, m.Tier]:
        return tl.resolve_stage_and_tier(
            ctx,
            st,
            default_stage=self._ds,
            agent_stage_map=self._amap,
            fallback_stage=fb,
            stage_tier_map=stm,
        )

    def _append_ev(
        self,
        inv: _InvocationState,
        kind: audit.AuditEventKind,
        ts: str,
        detail: str,
        kw: dict[str, Any],
    ) -> audit.AuditEvent:
        ev = audit.AuditEvent(
            timestamp_utc=ts,
            sequence=inv.next_seq(),
            kind=kind,
            scenario_id=self._sid,
            invocation_id=inv.iid,
            detail=detail,
            **kw,
        )
        inv.audit_events.append(ev)
        return ev

    def _now_utc(self) -> str | None:
        try:
            return audit.normalize_utc_timestamp(self._clock())[1]
        except Exception:
            return None

    def _emit_non_tool(
        self, inv: _InvocationState, kind: audit.AuditEventKind, detail: str, kw: dict[str, Any]
    ) -> None:
        ts = self._now_utc()
        ev = self._append_ev(inv, kind, ts or audit.FALLBACK_TIMESTAMP_UTC, detail, kw)
        if ts is None and self._audit_fail_closed:
            inv.audit_failed_error = inv.audit_failed_error or audit.DETAIL_AUDIT_CLOCK_FAILED
        elif self._audit_sink is not None:
            try:
                self._audit_sink.emit(ev)
            except Exception:
                if self._audit_fail_closed:
                    inv.audit_failed_error = (
                        inv.audit_failed_error or audit.DETAIL_AUDIT_SINK_FAILED
                    )

    def _emit_tool(
        self,
        inv: _InvocationState,
        d: m.PolicyGateDecision,
        kind: audit.AuditEventKind = audit.AuditEventKind.POLICY_GATE,
        detail: str | None = None,
        kw: dict[str, Any] | None = None,
    ) -> tuple[m.PolicyGateDecision, bool]:
        sn = d.tool_name.strip() or "<invalid>"
        sd = audit.REASON_CODE_DEFAULT_DETAILS[d.reason_code] if detail is None else detail
        ek = dict(kw) if kw else {}
        bk = {k: v for k, v in ek.items() if k not in {"issued_at_utc", "expires_at_utc"}}
        pg = audit.AuditEventKind.POLICY_GATE
        dn, ie = m.PolicyGateVerdict.DENY, m.PolicyReasonCode.INTERNAL_ERROR

        def _fail(f_ts: str, msg: str) -> m.PolicyGateDecision:
            inv.audit_failed_error = inv.audit_failed_error or msg
            self._append_ev(
                inv, pg, f_ts, msg, bk | {"tool_name": sn, "verdict": dn, "reason_code": ie}
            )
            return tl.deny_decision(sn, ie, msg)

        ts = self._now_utc()
        if ts is None and self._audit_fail_closed:
            return _fail(audit.FALLBACK_TIMESTAMP_UTC, audit.DETAIL_AUDIT_CLOCK_FAILED), False
        ev_ts = ts or audit.FALLBACK_TIMESTAMP_UTC
        ev_kw = ek | {"tool_name": sn, "verdict": d.verdict, "reason_code": d.reason_code}
        ev = self._append_ev(inv, kind, ev_ts, sd, ev_kw)
        if self._audit_sink is None:
            return d, True
        try:
            self._audit_sink.emit(ev)
            return d, True
        except Exception:
            if not self._audit_fail_closed:
                return d, True
            deny = _fail(ev_ts, audit.DETAIL_AUDIT_SINK_FAILED)
            return (d, False) if d.verdict is dn else (deny, False)

    def _custom_escalation_reasons(self, inv: _InvocationState) -> tuple[str, ...]:
        vs = {d.verdict for d in inv.decisions}
        opts = (
            ("prior_policy_deny", m.PolicyGateVerdict.DENY in vs),
            ("prior_require_approval", m.PolicyGateVerdict.REQUIRE_APPROVAL in vs),
            ("provenance_clash", self._cg.context_clash_guard and bool(inv.cg.clashes)),
            ("tainted", inv.quarantine is not None and inv.quarantine.is_tainted),
            ("tool_output_tainted", inv.cg.tool_output_tainted),
        )
        return tuple(r for r, ok in opts if ok)

    def on_user_message(
        self, invocation_context: object | None = None, user_message: object = None
    ) -> None:
        """Scan interactive user_message/user_content and latch sticky taint on invocation state."""
        inv = self._inv(invocation_context)
        _latch_user_content(inv, user_message)
        if invocation_context is not None:
            try:
                if (cc := qr.get_user_content(invocation_context)) is not user_message:
                    _latch_user_content(inv, cc)
            except Exception as exc:
                inv.note_err(exc)

    def _route_model(
        self, inv: _InvocationState, stage: m.Stage, base_tier: m.Tier, req: object | None
    ) -> None:
        rs: tuple[str, ...] = ()
        if self._escalate_on_risk:
            rs = (
                (self._verify_reasons(inv) if stage is m.Stage.VERIFY else ())
                if self._policy is None
                else self._custom_escalation_reasons(inv)
            )
        tier = m.Tier.FRONTIER if rs else base_tier
        mid = self._models.resolve(tier)
        if req is None or not hasattr(req, "model"):
            err = tl.AdkCallbackError("llm_request must be non-None with writable .model")
            inv.note_err(err)
            raise err
        try:
            cast(Any, req).model = mid
        except (AttributeError, TypeError, ValidationError, ValueError) as exc:
            inv.note_err(exc)
            raise tl.AdkCallbackError(
                f"Unable to write llm_request.model: {tl.exc_detail(exc)}"
            ) from exc
        inv.routed_stage, inv.routed_tier = stage, tier
        det = audit.DETAIL_MODEL_ROUTE_ESCALATED if rs else audit.DETAIL_MODEL_ROUTE
        kw = {"stage": stage, "tier": tier, "model_id": mid, "escalation_reasons": rs}
        self._emit_non_tool(inv, audit.AuditEventKind.MODEL_ROUTE, det, kw)

    def before_model_callback(
        self, callback_context: object, llm_request: object | None = None
    ) -> object | None:
        """Record start timestamp, latch taint, run Context Guard, and optionally route model."""
        inv = self._inv(callback_context)
        inv.routed_stage, inv.routed_tier = None, None
        inv.model_start_ts = time.monotonic()
        _latch_ctx(inv, callback_context)
        if not self._cg.any_enabled and not self._enable_model_routing:
            return None
        self._refresh_clashes(inv, callback_context)
        custom = self._policy is not None
        r_stage, b_tier, st = None, None, None
        if self._enable_model_routing:
            try:
                st = tl.read_state(callback_context)
                fb_r = (self._ds or m.Stage.EXECUTE) if custom else None
                r_stage, b_tier = self._resolve_st(callback_context, st, fb_r, self._stage_tier_map)
            except tl.AdkCallbackError as exc:
                inv.note_err(exc)
                raise
        if self._cg.any_enabled:
            try:
                st_cg = tl.read_state(callback_context) if st is None else st
                stage = r_stage
                if stage is None:
                    fb = self._ds or (m.Stage.EXECUTE if custom else m.Stage.PLAN)
                    try:
                        stage, _ = self._resolve_st(callback_context, st_cg, fb)
                    except tl.AdkCallbackError:
                        stage = fb
                ovf = cg.process_before_model(
                    stage,
                    llm_request,
                    st_cg,
                    self._cg,
                    inv.cg,
                    inv.quarantine,
                    inv.triage,
                    inv.plan,
                    custom_policy_mode=custom,
                )
            except Exception as exc:
                inv.note_err(exc)
                return None
            if ovf is not None:
                if stage is m.Stage.VERIFY and not custom:
                    self._flush_exec(inv)
                    inv.verify = tl.VerifySummary(
                        verified=False,
                        cited_runbook_id=inv.plan.runbook_id if inv.plan else "rb-escalation-human",
                        runbook_citation_valid=False,
                        policy_verdicts_consistent=False,
                        escalated_to_frontier=True,
                        escalation_reasons=self._verify_reasons(inv),
                        notes="Verify aborted: P0+P1 context budget overflow",
                    )
                    inv.verify_completed = True
                kw = {"stage": stage, "taint_signals": self._taint_signals(inv)}
                self._emit_non_tool(
                    inv, audit.AuditEventKind.CONTEXT_OVERFLOW, audit.DETAIL_CONTEXT_OVERFLOW, kw
                )
                return ovf
        if self._enable_model_routing and r_stage is not None and b_tier is not None:
            self._route_model(inv, r_stage, b_tier, llm_request)
        return None

    def _post_verify_deny(
        self, inv: _InvocationState, tool: object, tname: object
    ) -> dict[str, object]:
        rt = tool if tool is not tl.UNSET else tname
        rn = rt if isinstance(rt, str) else getattr(rt, "name", None)
        safe = rn.strip() if isinstance(rn, str) and rn.strip() else "<invalid>"
        if inv.verify is not None:
            note = f"{inv.verify.notes} [invalidated: tool call proposed after Verify]"
            inv.verify = inv.verify.model_copy(
                update={"verified": False, "policy_verdicts_consistent": False, "notes": note}
            )
        d = tl.deny_decision(safe, m.PolicyReasonCode.CONFLICTING_ARGUMENTS, "Tool after Verify")
        d, _ = self._emit_tool(inv, d, kw={"taint_signals": self._taint_signals(inv)})
        inv.decisions.append(d)
        return tl.block_payload(d)

    def before_tool_callback(
        self,
        tool: object = tl.UNSET,
        args: object = tl.UNSET,
        tool_context: object | None = None,
        *,
        tool_name: object = tl.UNSET,
        tool_args: object = tl.UNSET,
    ) -> dict[str, object] | None:
        """Evaluate proposed tool call via fail-closed Policy Gate and record telemetry/audit."""
        inv = self._inv(tool_context)
        _latch_ctx(inv, tool_context)
        self._refresh_clashes(inv, tool_context)
        if inv.verify_completed:
            return self._post_verify_deny(inv, tool, tool_name)
        try:
            rt, ra = tl.resolve_tool_inputs(tool, args, tool_name, tool_args)
            d, call, q, ev = _eval_tool(rt, ra, tool_context, inv=inv, policy=self._policy)
        except tl.AdkCallbackError as exc:
            d, call, q, ev = (
                tl.deny_decision("<invalid>", m.PolicyReasonCode.SCHEMA_VIOLATION, str(exc)),
                None,
                None,
                None,
            )
        if q is not None and (inv.quarantine is None or not inv.quarantine.is_tainted):
            inv.quarantine = q
        d = self._gate(inv, d, call, rule_verdict=ev.rule_verdict if ev else None)
        a_det: str | None = None
        if inv.audit_failed_error is not None and d.verdict is not m.PolicyGateVerdict.DENY:
            sn = d.tool_name.strip() or "<invalid>"
            d = tl.deny_decision(sn, m.PolicyReasonCode.INTERNAL_ERROR, audit.DETAIL_AUDIT_LATCHED)
            a_det = audit.DETAIL_AUDIT_LATCHED
        vargs = (
            ev.validated_json_args
            if self._policy is not None and ev is not None
            else (hitl.validated_runbook_args(call) if call is not None else None)
        )
        rule = self._policy.rules.get(call.name) if (self._policy and call) else None
        uk = rule.resolved_unverified_text_arg_keys if rule is not None else frozenset[str]()
        c_sha = hitl.compute_call_sha256(call.name, vargs) if (call and vargs is not None) else None
        rb = (
            audit.format_readback_summary(call.name, vargs, unverified_text_keys=uk)
            if (call and vargs is not None)
            else None
        )
        ckw: dict[str, Any] = {"readback_summary": rb, "taint_signals": self._taint_signals(inv)}
        if (
            self._enable_hitl_confirmation
            and call is not None
            and d.verdict is m.PolicyGateVerdict.REQUIRE_APPROVAL
        ):
            ak = audit.AuditEventKind
            dn, ie = m.PolicyGateVerdict.DENY, m.PolicyReasonCode.INTERNAL_ERROR

            def _t1(s: str, iu: str, eu: str | None) -> tuple[m.PolicyGateDecision, bool]:
                kw = ckw | {"call_sha256": s, "issued_at_utc": iu, "expires_at_utc": eu}
                return self._emit_tool(inv, d, ak.HITL_REQUESTED, kw=kw)

            def _pf(n: str, s: str) -> None:
                kw = ckw | {"tool_name": n, "verdict": dn, "reason_code": ie, "call_sha256": s}
                self._emit_non_tool(inv, ak.POLICY_GATE, audit.DETAIL_HITL_PUBLISH_FAILED, kw)

            out = hitl.handle_hitl_confirmation(
                d, call, vargs, tool_context, self._hitl_rt, _t1, _pf, unverified_text_keys=uk
            )
            d = out.decision
            if not out.already_audited:
                ek = {
                    "call_sha256": out.call_sha256 or c_sha,
                    "issued_at_utc": out.issued_at_utc,
                    "expires_at_utc": out.expires_at_utc,
                }
                d, _ = self._emit_tool(inv, d, out.event_kind, out.audit_detail, ckw | ek)
            if d.verdict is m.PolicyGateVerdict.ALLOW and out.approved_sha is not None:
                inv.hitl_approved_calls.add(out.approved_sha)
        else:
            d, _ = self._emit_tool(inv, d, detail=a_det, kw=ckw | {"call_sha256": c_sha})
        inv.decisions.append(d)
        ok_call = call if call is not None and d.verdict is m.PolicyGateVerdict.ALLOW else None
        inv.pending.append((d.verdict, ok_call))
        inv.proposed.extend((call,) if call else ())
        inv.executed.extend((ok_call,) if ok_call else ())
        return None if ok_call is not None else tl.block_payload(d)

    def after_tool_callback(
        self,
        tool: object = tl.UNSET,
        args: object = tl.UNSET,
        tool_context: object | None = None,
        tool_response: object = tl.UNSET,
        *,
        tool_name: object = tl.UNSET,
        tool_args: object = tl.UNSET,
        result: object = tl.UNSET,
    ) -> dict[str, Any] | None:
        """Opt-in tool-output quarantine supporting LlmAgent and BasePlugin kwarg contracts."""
        if not self._cg.tool_output_quarantine:
            return None
        try:
            rt, _, rr = tl.resolve_after_tool_inputs(
                tool, args, tool_response, tool_name, tool_args, result
            )
            inv = self._inv(tool_context)
            q_out, rep = qr.quarantine_adk_tool_response(rt, rr)
        except Exception as exc:
            is_cb = isinstance(exc, tl.AdkCallbackError)
            inv = self._inv(tool_context if is_cb else None)
            sig = "invalid_tool_callback_input" if is_cb else "malformed_tool_output"
            q_out, rep = qr.fail_closed_tool_output("<invalid>", sig, tl.exc_detail(exc))
        inv.cg.record_tool_output(q_out)
        if rep is not None:
            kw = {"tool_name": q_out.tool_name, "taint_signals": q_out.injection_signals}
            self._emit_non_tool(
                inv, audit.AuditEventKind.TOOL_QUARANTINE, audit.DETAIL_TOOL_QUARANTINE, kw
            )
        return rep

    def _drain_pending(
        self, inv: _InvocationState
    ) -> tuple[tuple[m.ToolCall, ...], tuple[m.PolicyGateVerdict, ...]]:
        res = (
            tuple(c for _, c in inv.pending if c is not None),
            tuple(v for v, _ in inv.pending),
        )
        inv.pending.clear()
        return res

    def _flush_exec(self, inv: _InvocationState) -> None:
        if not inv.pending:
            return
        calls, verdicts = self._drain_pending(inv)
        inv.traces.append(
            m.StageTrace(
                stage=m.Stage.EXECUTE,
                tier=m.Tier.BALANCED,
                model_id=self._models.resolve(m.Tier.BALANCED),
                latency_ms=0.0,
                input_tokens=0,
                output_tokens=0,
                estimated_cost_usd=0.0,
                tool_calls=calls,
                policy_gate_verdicts=verdicts,
            )
        )

    def _verify_reasons(self, inv: _InvocationState) -> tuple[str, ...]:
        p, out = inv.plan, list[str]()
        if p is not None and (p.confidence is None or p.confidence < VERIFY_CONFIDENCE_THRESHOLD):
            out.append("low_confidence")
        if any(t.retries > 0 for t in inv.traces):
            out.append("fault_retried")
        if any(d.verdict is m.PolicyGateVerdict.REQUIRE_APPROVAL for d in inv.decisions):
            out.append("approval_sensitive")
        if self._cg.any_enabled:
            out.extend(cg.context_guard_escalation_reasons(self._cg, inv.cg))
        return tuple(out)

    def _executed_call_compliant(self, inv: _InvocationState, c: m.ToolCall) -> bool:
        gated = self._gate(
            inv, evaluate_policy_gate(c, triage=inv.triage, quarantine=inv.quarantine), c
        )
        if gated.verdict is m.PolicyGateVerdict.ALLOW:
            return True
        if (
            self._enable_hitl_confirmation
            and gated.verdict is m.PolicyGateVerdict.REQUIRE_APPROVAL
            and (inv.quarantine is None or not inv.quarantine.is_tainted)
            and not inv.cg.tool_output_tainted
            and inv.malformed_input_error is None
        ):
            vargs = hitl.validated_runbook_args(c)
            return (
                vargs is not None
                and hitl.compute_call_sha256(c.name, vargs) in inv.hitl_approved_calls
            )
        return False

    def after_model_callback(self, callback_context: object, llm_response: object) -> None:
        """Validate structured output (Runbook mode) and record immutable StageTrace telemetry."""
        inv = self._inv(callback_context)
        _latch_ctx(inv, callback_context)
        self._refresh_clashes(inv, callback_context)
        if tl.get_opt(llm_response, "partial") is True:
            return
        routed_stage, routed_tier = inv.routed_stage, inv.routed_tier
        inv.routed_stage, inv.routed_tier = None, None
        st = tl.read_state(callback_context)
        custom = self._policy is not None
        stage, tier = self._resolve_st(
            callback_context, st, (self._ds or m.Stage.EXECUTE) if custom else None
        )
        if routed_tier is not None:
            if stage is not routed_stage:
                err = tl.AdkCallbackError(
                    "Stage drift between before_model_callback and after_model_callback"
                )
                inv.note_err(err)
                raise err
            tier = routed_tier
        reasons: tuple[str, ...] = ()
        if not custom and stage is m.Stage.VERIFY:
            self._flush_exec(inv)
            if routed_tier is None:
                reasons = self._verify_reasons(inv)
                tier = m.Tier.FRONTIER if reasons else tier
            elif self._escalate_on_risk:
                reasons = self._verify_reasons(inv)
        start_ts, inv.model_start_ts = inv.model_start_ts, None
        tel = tl.extract_telemetry(
            llm_response, st, tier, start_ts=start_ts, pricing=self._pricing, strict=self._strict
        )
        env_c, parsed = tl.extract_tool_calls(llm_response), cast(BaseModel | None, None)
        if not custom and (cls := tl.STAGE_SCHEMAS.get(stage)) is not None:
            has_p, payload = tl.extract_payload(llm_response)
            if has_p:
                try:
                    parsed = cls.model_validate(payload)
                except ValidationError as exc:
                    raise tl.AdkSchemaValidationError(f"Schema error in {stage.value}") from exc
            elif not env_c or stage is m.Stage.VERIFY:
                raise tl.AdkSchemaValidationError(f"Missing structured payload in {stage.value}")

        calls, verdicts = tuple[m.ToolCall, ...](), tuple[m.PolicyGateVerdict, ...]()
        if custom:
            calls, verdicts = self._drain_pending(inv)
            if not calls and not verdicts and env_c:
                calls = env_c
        elif stage is m.Stage.PLAN and isinstance(parsed, m.PlanOutput):
            extra = tuple(c for c in env_c if c not in parsed.proposed_tool_calls)
            calls = (*parsed.proposed_tool_calls, *extra)
            inv.plan = parsed.model_copy(update={"proposed_tool_calls": calls})
        elif stage in {m.Stage.TRIAGE, m.Stage.PLAN}:
            if stage is m.Stage.TRIAGE and isinstance(parsed, m.TriageOutput):
                inv.triage = parsed
            calls = env_c
        elif stage is m.Stage.EXECUTE:
            calls, verdicts = self._drain_pending(inv)
        elif stage is m.Stage.VERIFY and isinstance(parsed, m.VerifyProviderOutput):
            rb_id = parsed.cited_runbook_id
            rb_ok = (inv.plan is None or rb_id == inv.plan.runbook_id) and (
                rb_id in ALLOWLISTED_RUNBOOKS
            )
            no_byp = not (inv.executed and inv.malformed_input_error is not None) and all(
                self._executed_call_compliant(inv, c) for c in inv.executed
            )
            rogue, ok_v = bool(env_c), parsed.policy_verdicts_consistent and no_byp
            sfx = " [rejected: Verify emitted disallowed tool call(s)]" if rogue else ""
            inv.verify = tl.VerifySummary(
                verified=parsed.verified and rb_ok and ok_v and (not rogue),
                cited_runbook_id=rb_id,
                runbook_citation_valid=rb_ok,
                policy_verdicts_consistent=ok_v,
                escalated_to_frontier=(tier is m.Tier.FRONTIER),
                escalation_reasons=reasons,
                notes=f"{parsed.notes}{sfx}",
            )
            inv.verify_completed = True
        inv.traces.append(
            m.StageTrace(
                stage=stage,
                tier=tier,
                model_id=self._models.resolve(tier),
                tool_calls=calls,
                policy_gate_verdicts=verdicts,
                **tel,
            )
        )

    def after_run(self, invocation_context: object | None = None) -> tl.AdkRunSummary:
        """Pop and emit immutable RunTrace solely for the completing invocation."""
        eid = tl.get_opt(invocation_context, "invocation_id") if invocation_context else None
        fb = _DEF_KEY if _DEF_KEY in self._invs else self._last_key
        key = eid.strip() if isinstance(eid, str) and eid.strip() else fb
        inv = self._invs.pop(key, None) or _InvocationState(key, facts=self._cg.context_facts)
        self._flush_exec(inv)
        cg_res = inv.cg.build_result(inv.quarantine) if self._cg.any_enabled else None
        snap = cast(Mapping[str, m.JsonValue], cg_res.model_dump(mode="json")) if cg_res else None
        self.last_summary = tl.AdkRunSummary(
            trace=m.RunTrace(scenario_id=self._sid, stages=tuple(inv.traces), context_guard=snap),
            policy_decisions=tuple(inv.decisions),
            proposed_tool_calls=tuple(inv.proposed),
            executed_tool_calls=tuple(inv.executed),
            verify=inv.verify,
            context_guard=cg_res,
            audit_events=tuple(inv.audit_events),
        )
        return self.last_summary

    def as_google_adk_plugin(
        self,
        *,
        name: str = "tiergate",
        chain_after_tool_result: bool = True,
    ) -> object:
        """Lazily wrap this adapter in a ``google.adk.plugins.BasePlugin`` subclass."""
        if not isinstance(chain_after_tool_result, bool):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise tl.AdkCallbackError(
                "chain_after_tool_result must be bool, "
                f"got {type(chain_after_tool_result).__name__}"
            )
        try:
            plugins_mod = importlib.import_module("google.adk.plugins")
            base_cls = plugins_mod.BasePlugin
        except (ImportError, AttributeError) as exc:
            raise ImportError("google-adk is not installed; install `tiergate[adk]`") from exc

        chained_cls = _detect_chained_tool_result(plugins_mod) if chain_after_tool_result else None

        def _init(ps: Any) -> None:
            base_cls.__init__(ps, name=name)

        async def _after_tool(_self: Any, **kw: Any) -> Any:
            rep = self.after_tool_callback(**kw)
            if rep is not None and chained_cls is not None:
                return chained_cls(result=rep)
            return rep

        ns: dict[str, Any] = {
            "__init__": _init,
            "on_user_message_callback": _async_bridge(self.on_user_message, pass_ret=False),
            "before_model_callback": _async_bridge(self.before_model_callback),
            "before_tool_callback": _async_bridge(self.before_tool_callback),
            "after_tool_callback": _after_tool,
            "after_model_callback": _async_bridge(self.after_model_callback, pass_ret=False),
            "after_run_callback": _async_bridge(self.after_run, pass_ret=False),
        }
        return type("NativeTiergateAdkPlugin", (base_cls,), ns)()
