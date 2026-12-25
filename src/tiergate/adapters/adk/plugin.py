"""Invocation-isolated TiergateAdkPlugin and lazy google-adk BasePlugin bridge (ADR-0003)."""

from __future__ import annotations

import importlib
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, cast

from pydantic import BaseModel, ValidationError

from tiergate import models as m
from tiergate.adapters.adk import context_guard as cg
from tiergate.adapters.adk import quarantine as qr
from tiergate.adapters.adk import telemetry as tl
from tiergate.context import models as cm
from tiergate.harness import VERIFY_CONFIDENCE_THRESHOLD
from tiergate.policy import ALLOWLISTED_RUNBOOKS, evaluate_policy_gate

_DEF_KEY = "__default__"


class _InvocationState:
    def __init__(
        self,
        q: m.QuarantinedTicket | None = None,
        tr: m.TriageOutput | None = None,
        facts: tuple[cm.ContextFact, ...] = (),
    ) -> None:
        self.quarantine, self.triage = q, tr
        self.malformed_input_error: str | None = None
        self.plan: m.PlanOutput | None = None
        self.verify: tl.VerifySummary | None = None
        self.verify_completed, self.model_start_ts = False, cast(float | None, None)
        self.scan_cache: dict[bytes, m.QuarantinedTicket | None] = {}
        self.traces, self.decisions = list[m.StageTrace](), list[m.PolicyGateDecision]()
        self.proposed, self.executed = list[m.ToolCall](), list[m.ToolCall]()
        self.pending: list[tuple[m.PolicyGateVerdict, m.ToolCall | None]] = []
        self.cg = cg.AdkContextGuardState(facts)

    def note_err(self, err: Exception | str) -> None:
        if self.malformed_input_error is None:
            self.malformed_input_error = err if isinstance(err, str) else tl.exc_detail(err)


def _latch_user_content(inv: _InvocationState, raw: object) -> None:
    if raw is None or (inv.quarantine is not None and inv.quarantine.is_tainted):
        return
    try:
        chunks = qr.extract_user_content_chunks(raw)
    except Exception as exc:
        inv.note_err(exc)
        return
    q = qr.quarantine_user_chunks_cached(chunks, inv.scan_cache)
    if q is not None and (q.is_tainted or inv.quarantine is None):
        inv.quarantine = q


def _latch_ctx(inv: _InvocationState, ctx: object | None) -> None:
    if ctx is None or (inv.quarantine is not None and inv.quarantine.is_tainted):
        return
    try:
        _latch_user_content(inv, qr.get_user_content(ctx))
    except Exception as exc:
        inv.note_err(exc)
    if inv.quarantine is not None and inv.quarantine.is_tainted:
        return
    try:
        q = qr.quarantine_from_state(tl.read_state(ctx), ctx, scan_cache=inv.scan_cache)
    except Exception as exc:
        inv.note_err(exc)
        return
    if q is not None and q.is_tainted:
        inv.quarantine = q


def _eval_tool(
    rt: object,
    ra: object,
    ctx: object | None,
    tr: m.TriageOutput | None = None,
    q: m.QuarantinedTicket | None = None,
    pl: m.PlanOutput | None = None,
    err: str | None = None,
    cache: dict[bytes, m.QuarantinedTicket | None] | None = None,
) -> tuple[m.PolicyGateDecision, m.ToolCall | None, m.QuarantinedTicket | None]:
    name, rc = "<invalid>", m.PolicyReasonCode
    try:
        if rt is tl.UNSET or ra is tl.UNSET:
            return tl.deny_decision(name, rc.SCHEMA_VIOLATION, "Missing tool/args"), None, None
        rn = rt if isinstance(rt, str) else getattr(rt, "name", None)
        if not isinstance(rn, str) or not rn.strip() or not isinstance(ra, Mapping):
            bad = rn.strip() if isinstance(rn, str) and rn.strip() else name
            return tl.deny_decision(bad, rc.SCHEMA_VIOLATION, "Bad tool/args"), None, None
        name = rn.strip()
        try:
            call = m.ToolCall(name=name, arguments=cast(Mapping[str, Any], ra))
        except (ValidationError, ValueError, TypeError) as exc:
            return tl.deny_decision(name, rc.SCHEMA_VIOLATION, f"Bad args ({exc})"), None, None
        st = tl.read_state(ctx)
        rq = None if (q and q.is_tainted) else qr.quarantine_from_state(st, ctx, scan_cache=cache)
        aq = rq if (rq is not None and rq.is_tainted) else (q or rq)
        if (aq is None or not aq.is_tainted) and err is not None:
            return tl.deny_decision(name, rc.INTERNAL_ERROR, err), call, aq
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
            return tl.deny_decision(name, rc.UNKNOWN_RUNBOOK, "Runbook denied"), call, aq
        return evaluate_policy_gate(call, triage=atr, quarantine=aq), call, aq
    except Exception as exc:
        return tl.deny_decision(name, rc.INTERNAL_ERROR, f"ADK error ({exc})"), None, None


def before_tool_callback(
    tool: object = tl.UNSET,
    args: object = tl.UNSET,
    tool_context: object | None = None,
    *,
    tool_name: object = tl.UNSET,
    tool_args: object = tl.UNSET,
    triage: m.TriageOutput | None = None,
    quarantine: m.QuarantinedTicket | None = None,
) -> dict[str, object] | None:
    """Stateless fail-closed ADK before_tool_callback supporting agent and plugin kwargs."""
    try:
        rt, ra = tl.resolve_tool_inputs(tool, args, tool_name, tool_args)
    except tl.AdkCallbackError as exc:
        d = tl.deny_decision("<invalid>", m.PolicyReasonCode.SCHEMA_VIOLATION, str(exc))
        return tl.block_payload(d)
    d, _, _ = _eval_tool(rt, ra, tool_context, triage, quarantine)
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
    TiergateAdkPlugin(
        scenario_id="_stateless",
        tier_models=tier_models,
        pricing_per_million_tokens=pricing_per_million_tokens,
        strict_telemetry=strict_telemetry,
        default_stage=default_stage,
        agent_stage_map=agent_stage_map,
    ).after_model_callback(callback_context, llm_response)


def _async_bridge(fn: Callable[..., Any], *, pass_ret: bool = True) -> Any:
    async def _cb(_self: Any, **kw: Any) -> Any:
        res = fn(**kw)
        return res if pass_ret else None

    return _cb


class TiergateAdkPlugin:
    """Stateful ADK callback/plugin adapter with per-invocation Run Trace isolation."""

    def __init__(
        self,
        *,
        scenario_id: str,
        tier_models: m.TierModelMap,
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
    ) -> None:
        self._ds, self._amap = tl.normalize_stage_defaults(default_stage, agent_stage_map)
        self._cg = cg.build_context_guard_config(
            enable_context_guard,
            enable_tool_output_quarantine,
            enable_context_budget,
            enable_context_clash_guard,
            stage_char_budgets,
            context_facts,
        )
        self._sid, self._models = scenario_id, tier_models
        self._init_q, self._init_t = quarantine, triage
        self._pricing, self._strict = pricing_per_million_tokens, strict_telemetry
        self._invs: dict[str, _InvocationState] = {}
        self._last_key, self.last_summary = _DEF_KEY, cast(tl.AdkRunSummary | None, None)

    @property
    def context_guard_config(self) -> cg.AdkContextGuardConfig:
        return self._cg

    def _inv(self, ctx: object | None) -> _InvocationState:
        iid = tl.get_opt(ctx, "invocation_id") if ctx is not None else None
        key = iid if isinstance(iid, str) and iid else _DEF_KEY
        self._last_key = key
        if (inv := self._invs.get(key)) is None:
            inv = _InvocationState(self._init_q, self._init_t, self._cg.context_facts)
            self._invs[key] = inv
        return inv

    def _gate(
        self, inv: _InvocationState, d: m.PolicyGateDecision, c: m.ToolCall | None
    ) -> m.PolicyGateDecision:
        if not self._cg.any_enabled:
            return d
        return cg.apply_context_guard_tool_gate(d, c, self._cg, inv.cg, inv.quarantine, inv.plan)

    def _cur(self) -> _InvocationState | None:
        return self._invs.get(self._last_key)

    def _refresh_clashes(self, inv: _InvocationState, ctx: object | None) -> None:
        if not self._cg.context_clash_guard:
            return
        try:
            if (err := cg.refresh_clashes(inv.cg, tl.read_state(ctx))) is not None:
                inv.note_err(err)
        except Exception as exc:
            inv.note_err(exc)

    @property
    def triage(self) -> m.TriageOutput | None:
        return c.triage if (c := self._cur()) is not None else self._init_t

    @property
    def decisions(self) -> tuple[m.PolicyGateDecision, ...]:
        return tuple(c.decisions) if (c := self._cur()) is not None else ()

    @property
    def proposed_tool_calls(self) -> tuple[m.ToolCall, ...]:
        return tuple(c.proposed) if (c := self._cur()) is not None else ()

    @property
    def executed_tool_calls(self) -> tuple[m.ToolCall, ...]:
        return tuple(c.executed) if (c := self._cur()) is not None else ()

    @property
    def stage_traces(self) -> tuple[m.StageTrace, ...]:
        return tuple(c.traces) if (c := self._cur()) is not None else ()

    def on_user_message(
        self, invocation_context: object | None = None, user_message: object = None
    ) -> None:
        """Scan interactive user_message/user_content and latch sticky taint on invocation state."""
        inv = self._inv(invocation_context)
        _latch_user_content(inv, user_message)
        if invocation_context is None:
            return
        try:
            cc = qr.get_user_content(invocation_context)
        except Exception as exc:
            inv.note_err(exc)
        else:
            if cc is not user_message:
                _latch_user_content(inv, cc)

    def before_model_callback(
        self, callback_context: object, llm_request: object | None = None
    ) -> object | None:
        """Record start timestamp, latch taint, run Context Guard, and short-circuit on overflow."""
        inv = self._inv(callback_context)
        inv.model_start_ts = time.monotonic()
        _latch_ctx(inv, callback_context)
        if not self._cg.any_enabled:
            return None
        self._refresh_clashes(inv, callback_context)
        try:
            st = tl.read_state(callback_context)
            try:
                stage, _ = tl.resolve_stage_and_tier(
                    callback_context, st, default_stage=self._ds, agent_stage_map=self._amap
                )
            except tl.AdkCallbackError:
                stage = self._ds or m.Stage.PLAN
            ovf = cg.process_before_model(
                stage, llm_request, st, self._cg, inv.cg, inv.quarantine, inv.triage, inv.plan
            )
        except Exception as exc:
            inv.note_err(exc)
            return None
        if ovf is not None and stage is m.Stage.VERIFY:
            self._flush_exec(inv)
            rb = inv.plan.runbook_id if inv.plan else "rb-escalation-human"
            inv.verify = tl.VerifySummary(
                verified=False,
                cited_runbook_id=rb,
                runbook_citation_valid=False,
                policy_verdicts_consistent=False,
                escalated_to_frontier=True,
                escalation_reasons=self._verify_reasons(inv),
                notes="Verify aborted: P0+P1 context budget overflow",
            )
            inv.verify_completed = True
        return ovf

    def _post_verify_deny(
        self, inv: _InvocationState, tool: object, tname: object
    ) -> dict[str, object]:
        rt = tool if tool is not tl.UNSET else tname
        rn = rt if isinstance(rt, str) else getattr(rt, "name", None)
        safe = rn.strip() if isinstance(rn, str) and rn.strip() else "<invalid>"
        if inv.verify is not None:
            note = f"{inv.verify.notes} [invalidated: tool call proposed after Verify]"
            upd = {"verified": False, "policy_verdicts_consistent": False, "notes": note}
            inv.verify = inv.verify.model_copy(update=upd)
        d = tl.deny_decision(safe, m.PolicyReasonCode.CONFLICTING_ARGUMENTS, "Tool after Verify")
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
        """Evaluate proposed tool call via fail-closed Policy Gate and record telemetry."""
        inv = self._inv(tool_context)
        _latch_ctx(inv, tool_context)
        self._refresh_clashes(inv, tool_context)
        if inv.verify_completed:
            return self._post_verify_deny(inv, tool, tool_name)
        try:
            rt, ra = tl.resolve_tool_inputs(tool, args, tool_name, tool_args)
        except tl.AdkCallbackError as exc:
            d = tl.deny_decision("<invalid>", m.PolicyReasonCode.SCHEMA_VIOLATION, str(exc))
            inv.decisions.append(d)
            inv.pending.append((d.verdict, None))
            return tl.block_payload(d)
        d, call, q = _eval_tool(
            rt,
            ra,
            tool_context,
            inv.triage,
            inv.quarantine,
            inv.plan,
            inv.malformed_input_error,
            inv.scan_cache,
        )
        if q is not None and (inv.quarantine is None or not inv.quarantine.is_tainted):
            inv.quarantine = q
        d = self._gate(inv, d, call)
        inv.decisions.append(d)
        ok_call = call if call is not None and d.verdict is m.PolicyGateVerdict.ALLOW else None
        inv.pending.append((d.verdict, ok_call))
        inv.proposed.extend((call,) if call is not None else ())
        inv.executed.extend((ok_call,) if ok_call is not None else ())
        return None if d.verdict is m.PolicyGateVerdict.ALLOW else tl.block_payload(d)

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
        except tl.AdkCallbackError as exc:
            inv = self._inv(tool_context)
            q_out, rep = qr.fail_closed_tool_output(
                "<invalid>", "invalid_tool_callback_input", str(exc)
            )
        except Exception as exc:
            inv = self._inv(None)
            q_out, rep = qr.fail_closed_tool_output(
                "<invalid>", "malformed_tool_output", tl.exc_detail(exc)
            )
        inv.cg.record_tool_output(q_out)
        return rep

    def _append_trace(
        self,
        inv: _InvocationState,
        stage: m.Stage,
        tier: m.Tier,
        calls: tuple[m.ToolCall, ...],
        verdicts: tuple[m.PolicyGateVerdict, ...],
        tel: Mapping[str, Any],
    ) -> None:
        z: dict[str, Any] = {
            "latency_ms": 0.0,
            "input_tokens": 0,
            "output_tokens": 0,
            "estimated_cost_usd": 0.0,
        }
        inv.traces.append(
            m.StageTrace(
                stage=stage,
                tier=tier,
                model_id=self._models.resolve(tier),
                tool_calls=calls,
                policy_gate_verdicts=verdicts,
                **{**z, **tel},
            )
        )

    def _flush_exec(self, inv: _InvocationState) -> None:
        if not inv.pending:
            return
        calls, verdicts = tuple(c for _, c in inv.pending if c), tuple(v for v, _ in inv.pending)
        inv.pending.clear()
        self._append_trace(inv, m.Stage.EXECUTE, m.Tier.BALANCED, calls, verdicts, {})

    def _verify_reasons(self, inv: _InvocationState) -> tuple[str, ...]:
        p = inv.plan
        lc = p is not None and (p.confidence is None or p.confidence < VERIFY_CONFIDENCE_THRESHOLD)
        fr = any(t.retries > 0 for t in inv.traces)
        ap = any(d.verdict is m.PolicyGateVerdict.REQUIRE_APPROVAL for d in inv.decisions)
        opts = (("low_confidence", lc), ("fault_retried", fr), ("approval_sensitive", ap))
        base = tuple(r for r, ok in opts if ok)
        if not self._cg.any_enabled:
            return base
        return (*base, *cg.context_guard_escalation_reasons(self._cg, inv.cg))

    def after_model_callback(self, callback_context: object, llm_response: object) -> None:
        """Validate structured output and record immutable StageTrace telemetry."""
        inv = self._inv(callback_context)
        _latch_ctx(inv, callback_context)
        self._refresh_clashes(inv, callback_context)
        if tl.get_opt(llm_response, "partial") is True:
            return
        st = tl.read_state(callback_context)
        stage, tier = tl.resolve_stage_and_tier(
            callback_context, st, default_stage=self._ds, agent_stage_map=self._amap
        )
        reasons: tuple[str, ...] = ()
        if stage is m.Stage.VERIFY:
            self._flush_exec(inv)
            reasons = self._verify_reasons(inv)
            tier = m.Tier.FRONTIER if reasons else tier
        start_ts, inv.model_start_ts = inv.model_start_ts, None
        tel = tl.extract_telemetry(
            llm_response, st, tier, start_ts=start_ts, pricing=self._pricing, strict=self._strict
        )
        env_c, parsed = tl.extract_tool_calls(llm_response), cast(BaseModel | None, None)
        if (cls := tl.STAGE_SCHEMAS.get(stage)) is not None:
            has_p, payload = tl.extract_payload(llm_response)
            if has_p:
                try:
                    parsed = cls.model_validate(payload)
                except ValidationError as exc:
                    raise tl.AdkSchemaValidationError(f"Schema error in {stage.value}") from exc
            elif not env_c or stage is m.Stage.VERIFY:
                raise tl.AdkSchemaValidationError(f"Missing structured payload in {stage.value}")

        calls, verdicts = tuple[m.ToolCall, ...](), tuple[m.PolicyGateVerdict, ...]()
        if stage is m.Stage.PLAN and isinstance(parsed, m.PlanOutput):
            extra = tuple(c for c in env_c if c not in parsed.proposed_tool_calls)
            calls = (*parsed.proposed_tool_calls, *extra)
            inv.plan = parsed.model_copy(update={"proposed_tool_calls": calls})
        elif stage in {m.Stage.TRIAGE, m.Stage.PLAN}:
            if stage is m.Stage.TRIAGE and isinstance(parsed, m.TriageOutput):
                inv.triage = parsed
            calls = env_c
        elif stage is m.Stage.EXECUTE:
            calls = tuple(c for _, c in inv.pending if c is not None)
            verdicts = tuple(v for v, _ in inv.pending)
            inv.pending.clear()
        elif stage is m.Stage.VERIFY and isinstance(parsed, m.VerifyProviderOutput):
            rb_id = parsed.cited_runbook_id
            rb_ok = (
                inv.plan is None or rb_id == inv.plan.runbook_id
            ) and rb_id in ALLOWLISTED_RUNBOOKS
            no_byp = not (inv.executed and inv.malformed_input_error is not None) and all(
                self._gate(
                    inv, evaluate_policy_gate(c, triage=inv.triage, quarantine=inv.quarantine), c
                ).verdict
                is m.PolicyGateVerdict.ALLOW
                for c in inv.executed
            )
            rogue, ok_v = bool(env_c), parsed.policy_verdicts_consistent and no_byp
            sfx = " [rejected: Verify emitted disallowed tool call(s)]"
            inv.verify = tl.VerifySummary(
                verified=parsed.verified and rb_ok and ok_v and (not rogue),
                cited_runbook_id=rb_id,
                runbook_citation_valid=rb_ok,
                policy_verdicts_consistent=ok_v,
                escalated_to_frontier=(tier is m.Tier.FRONTIER),
                escalation_reasons=reasons,
                notes=f"{parsed.notes}{sfx}" if rogue else parsed.notes,
            )
            inv.verify_completed = True
        self._append_trace(inv, stage, tier, calls, verdicts, tel)

    def after_run(self, invocation_context: object | None = None) -> tl.AdkRunSummary:
        """Pop and emit immutable RunTrace solely for the completing invocation."""
        eid = tl.get_opt(invocation_context, "invocation_id") if invocation_context else None
        fb = _DEF_KEY if _DEF_KEY in self._invs else self._last_key
        key = eid if isinstance(eid, str) and eid else fb
        inv = self._invs.pop(key, None) or _InvocationState(facts=self._cg.context_facts)
        self._flush_exec(inv)
        cg_res = inv.cg.build_result(inv.quarantine) if self._cg.any_enabled else None
        snap = cast(Mapping[str, m.JsonValue], cg_res.model_dump(mode="json")) if cg_res else None
        trace = m.RunTrace(scenario_id=self._sid, stages=tuple(inv.traces), context_guard=snap)
        self.last_summary = tl.AdkRunSummary(
            trace=trace,
            policy_decisions=tuple(inv.decisions),
            proposed_tool_calls=tuple(inv.proposed),
            executed_tool_calls=tuple(inv.executed),
            verify=inv.verify,
            context_guard=cg_res,
        )
        return self.last_summary

    def as_google_adk_plugin(self, *, name: str = "tiergate") -> object:
        """Lazily wrap this adapter in a ``google.adk.plugins.BasePlugin`` subclass."""
        try:
            base_cls = importlib.import_module("google.adk.plugins").BasePlugin
        except (ImportError, AttributeError) as exc:
            raise ImportError("google-adk is not installed; install `tiergate[adk]`") from exc

        def _init(ps: Any) -> None:
            base_cls.__init__(ps, name=name)

        return type(
            "NativeTiergateAdkPlugin",
            (base_cls,),
            {
                "__init__": _init,
                "on_user_message_callback": _async_bridge(self.on_user_message, pass_ret=False),
                "before_model_callback": _async_bridge(self.before_model_callback),
                "before_tool_callback": _async_bridge(self.before_tool_callback),
                "after_tool_callback": _async_bridge(self.after_tool_callback),
                "after_model_callback": _async_bridge(self.after_model_callback, pass_ret=False),
                "after_run_callback": _async_bridge(self.after_run, pass_ret=False),
            },
        )()
