"""Invocation-isolated TiergateAdkPlugin and lazy google-adk BasePlugin bridge (ADR-0003)."""

from __future__ import annotations

import importlib
import time
from collections.abc import Mapping, Sequence
from typing import Any, cast

from pydantic import BaseModel, ValidationError

from tiergate import models as m
from tiergate.adapters.adk import context_guard as cg
from tiergate.adapters.adk import quarantine as qr
from tiergate.adapters.adk import telemetry as tl
from tiergate.context import models as cm
from tiergate.harness import VERIFY_CONFIDENCE_THRESHOLD
from tiergate.policy import ALLOWLISTED_RUNBOOKS, evaluate_policy_gate

_DEFAULT_INVOCATION_KEY = "__default__"


class _InvocationState:
    def __init__(
        self,
        *,
        quarantine: m.QuarantinedTicket | None = None,
        triage: m.TriageOutput | None = None,
        context_facts: tuple[cm.ContextFact, ...] = (),
    ) -> None:
        self.quarantine, self.triage = quarantine, triage
        self.malformed_input_error: str | None = None
        self.plan: m.PlanOutput | None = None
        self.verify: tl.VerifySummary | None = None
        self.verify_completed, self.model_start_ts = False, cast(float | None, None)
        self.user_content_scan_cache: dict[bytes, m.QuarantinedTicket | None] = {}
        self.traces, self.decisions = list[m.StageTrace](), list[m.PolicyGateDecision]()
        self.proposed, self.executed = list[m.ToolCall](), list[m.ToolCall]()
        self.pending: list[tuple[m.PolicyGateVerdict, m.ToolCall | None]] = []
        self.cg = cg.AdkContextGuardState(context_facts)


def _latch_user_content(inv: _InvocationState, raw_content: object) -> None:
    if raw_content is None or (inv.quarantine is not None and inv.quarantine.is_tainted):
        return
    try:
        chunks = qr.extract_user_content_chunks(raw_content)
    except Exception as exc:
        inv.malformed_input_error = inv.malformed_input_error or tl.exc_detail(exc)
        return
    if (
        q := qr.quarantine_user_chunks_cached(chunks, inv.user_content_scan_cache)
    ) is not None and (q.is_tainted or inv.quarantine is None):
        inv.quarantine = q


def _latch_context_quarantine(inv: _InvocationState, ctx: object | None) -> None:
    if ctx is None or (inv.quarantine is not None and inv.quarantine.is_tainted):
        return
    try:
        _latch_user_content(inv, qr.get_user_content(ctx))
    except Exception as exc:
        inv.malformed_input_error = inv.malformed_input_error or tl.exc_detail(exc)
    if inv.quarantine is not None and inv.quarantine.is_tainted:
        return
    try:
        q = qr.quarantine_from_state(
            tl.read_state(ctx), ctx, scan_cache=inv.user_content_scan_cache
        )
    except Exception as exc:
        inv.malformed_input_error = inv.malformed_input_error or tl.exc_detail(exc)
        return
    if q is not None and q.is_tainted:
        inv.quarantine = q


def _eval_tool(
    raw_tool: object,
    raw_args: object,
    ctx: object | None,
    *,
    triage: m.TriageOutput | None = None,
    quarantine: m.QuarantinedTicket | None = None,
    plan: m.PlanOutput | None = None,
    malformed_input_error: str | None = None,
    scan_cache: dict[bytes, m.QuarantinedTicket | None] | None = None,
) -> tuple[m.PolicyGateDecision, m.ToolCall | None, m.QuarantinedTicket | None]:
    name, rc = "<invalid>", m.PolicyReasonCode
    try:
        if raw_tool is tl.UNSET or raw_args is tl.UNSET:
            return tl.deny_decision(name, rc.SCHEMA_VIOLATION, "Missing tool/args"), None, None
        rn = raw_tool if isinstance(raw_tool, str) else getattr(raw_tool, "name", None)
        if not isinstance(rn, str) or not rn.strip() or not isinstance(raw_args, Mapping):
            bad = rn.strip() if isinstance(rn, str) and rn.strip() else name
            return tl.deny_decision(bad, rc.SCHEMA_VIOLATION, "Bad tool/args"), None, None
        name = rn.strip()
        try:
            call = m.ToolCall(name=name, arguments=cast(Mapping[str, Any], raw_args))
        except (ValidationError, ValueError, TypeError) as exc:
            return tl.deny_decision(name, rc.SCHEMA_VIOLATION, f"Bad args ({exc})"), None, None
        st = tl.read_state(ctx)
        if quarantine is not None and quarantine.is_tainted:
            active_q: m.QuarantinedTicket | None = quarantine
        else:
            rq = qr.quarantine_from_state(st, ctx, scan_cache=scan_cache)
            active_q = rq if (rq is not None and rq.is_tainted) else (quarantine or rq)
        if (active_q is None or not active_q.is_tainted) and malformed_input_error is not None:
            return tl.deny_decision(name, rc.INTERNAL_ERROR, malformed_input_error), call, active_q
        rtr = st.get("triage") if triage is None else triage
        active_tr = (
            None
            if rtr is None
            else (rtr if isinstance(rtr, m.TriageOutput) else m.TriageOutput.model_validate(rtr))
        )
        rpl = st.get("plan") if plan is None else plan
        if rpl is not None and not isinstance(rpl, m.PlanOutput):
            raise tl.AdkCallbackError("Invalid plan in state")
        if rpl is not None and rpl.runbook_id not in ALLOWLISTED_RUNBOOKS:
            return tl.deny_decision(name, rc.UNKNOWN_RUNBOOK, "Runbook denied"), call, active_q
        return evaluate_policy_gate(call, triage=active_tr, quarantine=active_q), call, active_q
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
        r_tool, r_args = tl.resolve_tool_inputs(tool, args, tool_name, tool_args)
    except tl.AdkCallbackError as exc:
        return tl.block_payload(
            tl.deny_decision("<invalid>", m.PolicyReasonCode.SCHEMA_VIOLATION, str(exc))
        )
    d, _, _ = _eval_tool(r_tool, r_args, tool_context, triage=triage, quarantine=quarantine)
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
        return qr.fail_closed_tool_output(
            "<invalid>", "invalid_tool_callback_input", "enable_tool_output_quarantine must be bool"
        )[1]
    try:
        r_tool, _, r_resp = tl.resolve_after_tool_inputs(
            tool, args, tool_response, tool_name, tool_args, result
        )
    except tl.AdkCallbackError as exc:
        return qr.fail_closed_tool_output("<invalid>", "invalid_tool_callback_input", str(exc))[1]
    if not enable_tool_output_quarantine:
        return None
    return qr.quarantine_adk_tool_response(r_tool, r_resp)[1]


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
    return None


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
        resolved_default, resolved_map = tl.normalize_stage_defaults(default_stage, agent_stage_map)
        self._cg_config = cg.build_context_guard_config(
            enable_context_guard=enable_context_guard,
            enable_tool_output_quarantine=enable_tool_output_quarantine,
            enable_context_budget=enable_context_budget,
            enable_context_clash_guard=enable_context_clash_guard,
            stage_char_budgets=stage_char_budgets,
            context_facts=context_facts,
        )
        self._sid, self._models = scenario_id, tier_models
        self._initial_quarantine, self._initial_triage = quarantine, triage
        self._pricing, self._strict_telemetry = pricing_per_million_tokens, strict_telemetry
        self._default_stage, self._agent_stage_map = resolved_default, resolved_map
        self._invocations: dict[str, _InvocationState] = {}
        self._last_key: str = _DEFAULT_INVOCATION_KEY
        self.last_summary: tl.AdkRunSummary | None = None

    @property
    def context_guard_config(self) -> cg.AdkContextGuardConfig:
        return self._cg_config

    def _inv_key(self, ctx: object | None) -> str:
        inv_id = tl.get_opt(ctx, "invocation_id") if ctx is not None else None
        return inv_id if isinstance(inv_id, str) and inv_id else _DEFAULT_INVOCATION_KEY

    def _inv(self, ctx: object | None) -> _InvocationState:
        key = self._inv_key(ctx)
        self._last_key = key
        if (inv := self._invocations.get(key)) is None:
            inv = _InvocationState(
                quarantine=self._initial_quarantine,
                triage=self._initial_triage,
                context_facts=self._cg_config.context_facts,
            )
            self._invocations[key] = inv
        return inv

    def _current(self) -> _InvocationState | None:
        return self._invocations.get(self._last_key)

    def _refresh_clashes(self, inv: _InvocationState, ctx: object | None) -> None:
        if not self._cg_config.context_clash_guard:
            return
        try:
            bad_err = cg.refresh_clashes(inv.cg, tl.read_state(ctx))
        except Exception as exc:
            inv.malformed_input_error = inv.malformed_input_error or tl.exc_detail(exc)
            return
        if bad_err is not None:
            inv.malformed_input_error = inv.malformed_input_error or bad_err

    @property
    def triage(self) -> m.TriageOutput | None:
        return cur.triage if (cur := self._current()) is not None else self._initial_triage

    @property
    def decisions(self) -> tuple[m.PolicyGateDecision, ...]:
        return tuple(cur.decisions) if (cur := self._current()) is not None else ()

    @property
    def proposed_tool_calls(self) -> tuple[m.ToolCall, ...]:
        return tuple(cur.proposed) if (cur := self._current()) is not None else ()

    @property
    def executed_tool_calls(self) -> tuple[m.ToolCall, ...]:
        return tuple(cur.executed) if (cur := self._current()) is not None else ()

    @property
    def stage_traces(self) -> tuple[m.StageTrace, ...]:
        return tuple(cur.traces) if (cur := self._current()) is not None else ()

    def on_user_message(
        self, invocation_context: object | None = None, user_message: object = None
    ) -> None:
        """Scan interactive user_message/user_content and latch sticky taint on invocation state."""
        inv = self._inv(invocation_context)
        _latch_user_content(inv, user_message)
        if invocation_context is not None:
            try:
                ctx_content = qr.get_user_content(invocation_context)
            except Exception as exc:
                inv.malformed_input_error = inv.malformed_input_error or tl.exc_detail(exc)
            else:
                if ctx_content is not user_message:
                    _latch_user_content(inv, ctx_content)
        return None

    def before_model_callback(
        self, callback_context: object, llm_request: object | None = None
    ) -> None:
        """Record monotonic start timestamp, latch taint, and run opt-in Context Guard hooks."""
        inv = self._inv(callback_context)
        inv.model_start_ts = time.monotonic()
        _latch_context_quarantine(inv, callback_context)
        if not self._cg_config.any_enabled:
            return None
        self._refresh_clashes(inv, callback_context)
        if not self._cg_config.context_budget:
            return None
        try:
            cg.compact_model_request(
                callback_context=callback_context,
                llm_request=llm_request,
                st=tl.read_state(callback_context),
                config=self._cg_config,
                state=inv.cg,
                default_stage=self._default_stage,
                agent_stage_map=self._agent_stage_map,
                quarantine=inv.quarantine,
                triage=inv.triage,
                plan=inv.plan,
            )
        except Exception as exc:
            inv.malformed_input_error = inv.malformed_input_error or tl.exc_detail(exc)
        return None

    def _post_verify_deny(
        self, inv: _InvocationState, tool: object, tool_name: object
    ) -> dict[str, object]:
        raw_t = tool if tool is not tl.UNSET else tool_name
        raw_n = raw_t if isinstance(raw_t, str) else getattr(raw_t, "name", None)
        safe = raw_n.strip() if isinstance(raw_n, str) and raw_n.strip() else "<invalid>"
        if inv.verify is not None:
            note = f"{inv.verify.notes} [invalidated: tool call proposed after Verify]"
            inv.verify = inv.verify.model_copy(
                update={"verified": False, "policy_verdicts_consistent": False, "notes": note}
            )
        d = tl.deny_decision(
            safe, m.PolicyReasonCode.CONFLICTING_ARGUMENTS, "Tool call proposed after Verify"
        )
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
        _latch_context_quarantine(inv, tool_context)
        self._refresh_clashes(inv, tool_context)
        if inv.verify_completed:
            return self._post_verify_deny(inv, tool, tool_name)
        try:
            r_tool, r_args = tl.resolve_tool_inputs(tool, args, tool_name, tool_args)
        except tl.AdkCallbackError as exc:
            d = tl.deny_decision("<invalid>", m.PolicyReasonCode.SCHEMA_VIOLATION, str(exc))
            inv.decisions.append(d)
            inv.pending.append((d.verdict, None))
            return tl.block_payload(d)
        d, call, q = _eval_tool(
            r_tool,
            r_args,
            tool_context,
            triage=inv.triage,
            quarantine=inv.quarantine,
            plan=inv.plan,
            malformed_input_error=inv.malformed_input_error,
            scan_cache=inv.user_content_scan_cache,
        )
        if q is not None and (inv.quarantine is None or not inv.quarantine.is_tainted):
            inv.quarantine = q
        if self._cg_config.any_enabled:
            d = cg.apply_context_guard_tool_gate(
                d,
                call,
                config=self._cg_config,
                state=inv.cg,
                quarantine=inv.quarantine,
                plan=inv.plan,
            )
        inv.decisions.append(d)
        ok_call = call if call is not None and d.verdict is m.PolicyGateVerdict.ALLOW else None
        inv.pending.append((d.verdict, ok_call))
        if call is not None:
            inv.proposed.append(call)
        if ok_call is not None:
            inv.executed.append(ok_call)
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
        try:
            r_tool, _, r_resp = tl.resolve_after_tool_inputs(
                tool, args, tool_response, tool_name, tool_args, result
            )
        except tl.AdkCallbackError as exc:
            q_bad, rep = qr.fail_closed_tool_output(
                "<invalid>", "invalid_tool_callback_input", str(exc)
            )
            if self._cg_config.tool_output_quarantine:
                self._inv(tool_context).cg.record_tool_output(q_bad)
            return rep
        if not self._cg_config.tool_output_quarantine:
            return None
        try:
            inv = self._inv(tool_context)
            q_out, replacement = qr.quarantine_adk_tool_response(r_tool, r_resp)
        except Exception as exc:
            inv = self._inv(None)
            q_out, replacement = qr.fail_closed_tool_output(
                "<invalid>", "malformed_tool_output", tl.exc_detail(exc)
            )
        inv.cg.record_tool_output(q_out)
        return replacement

    def _flush_exec(self, inv: _InvocationState) -> None:
        if not inv.pending:
            return
        calls = tuple(c for _, c in inv.pending if c is not None)
        verdicts = tuple(v for v, _ in inv.pending)
        inv.pending.clear()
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
        p = inv.plan
        lc = p is not None and (p.confidence is None or p.confidence < VERIFY_CONFIDENCE_THRESHOLD)
        fr = any(t.retries > 0 for t in inv.traces)
        ap = any(d.verdict is m.PolicyGateVerdict.REQUIRE_APPROVAL for d in inv.decisions)
        base = tuple(
            r
            for r, ok in (("low_confidence", lc), ("fault_retried", fr), ("approval_sensitive", ap))
            if ok
        )
        if not self._cg_config.any_enabled:
            return base
        return (*base, *cg.context_guard_escalation_reasons(self._cg_config, inv.cg))

    def after_model_callback(self, callback_context: object, llm_response: object) -> None:
        """Validate structured output and record immutable StageTrace telemetry."""
        inv = self._inv(callback_context)
        _latch_context_quarantine(inv, callback_context)
        self._refresh_clashes(inv, callback_context)
        if tl.get_opt(llm_response, "partial") is True:
            return None
        st = tl.read_state(callback_context)
        ds, am = self._default_stage, self._agent_stage_map
        stage, tier = tl.resolve_stage_and_tier(
            callback_context, st, default_stage=ds, agent_stage_map=am
        )

        reasons: tuple[str, ...] = ()
        if stage is m.Stage.VERIFY:
            self._flush_exec(inv)
            reasons = self._verify_reasons(inv)
            if reasons:
                tier = m.Tier.FRONTIER

        start_ts, inv.model_start_ts = inv.model_start_ts, None
        tel = tl.extract_telemetry(
            llm_response,
            st,
            tier,
            start_ts=start_ts,
            pricing=self._pricing,
            strict=self._strict_telemetry,
        )
        env_c = tl.extract_tool_calls(llm_response)
        parsed: BaseModel | None = None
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
        if stage is m.Stage.TRIAGE:
            if isinstance(parsed, m.TriageOutput):
                inv.triage = parsed
            calls = env_c
        elif stage is m.Stage.PLAN:
            if isinstance(parsed, m.PlanOutput):
                merged = list(parsed.proposed_tool_calls)
                merged.extend(c for c in env_c if c not in merged)
                calls = tuple(merged)
                inv.plan = parsed.model_copy(update={"proposed_tool_calls": calls})
            else:
                calls = env_c
        elif stage is m.Stage.EXECUTE:
            calls = tuple(c for _, c in inv.pending if c is not None)
            verdicts = tuple(v for v, _ in inv.pending)
            inv.pending.clear()
        elif stage is m.Stage.VERIFY and isinstance(parsed, m.VerifyProviderOutput):
            rb_ok = (inv.plan is None or parsed.cited_runbook_id == inv.plan.runbook_id) and (
                parsed.cited_runbook_id in ALLOWLISTED_RUNBOOKS
            )
            no_byp = (not (inv.executed and inv.malformed_input_error is not None)) and all(
                cg.apply_context_guard_tool_gate(
                    evaluate_policy_gate(c, triage=inv.triage, quarantine=inv.quarantine),
                    c,
                    config=self._cg_config,
                    state=inv.cg,
                    quarantine=inv.quarantine,
                    plan=inv.plan,
                ).verdict
                is m.PolicyGateVerdict.ALLOW
                for c in inv.executed
            )
            rogue, ok_v = bool(env_c), parsed.policy_verdicts_consistent and no_byp
            sfx = " [rejected: Verify emitted disallowed tool call(s)]"
            inv.verify = tl.VerifySummary(
                verified=parsed.verified and rb_ok and ok_v and (not rogue),
                cited_runbook_id=parsed.cited_runbook_id,
                runbook_citation_valid=rb_ok,
                policy_verdicts_consistent=ok_v,
                escalated_to_frontier=(tier is m.Tier.FRONTIER),
                escalation_reasons=reasons,
                notes=f"{parsed.notes}{sfx}" if rogue else parsed.notes,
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
        return None

    def after_run(self, invocation_context: object | None = None) -> tl.AdkRunSummary:
        """Pop and emit immutable RunTrace solely for the completing invocation."""
        eid = tl.get_opt(invocation_context, "invocation_id") if invocation_context else None
        key = (
            eid
            if isinstance(eid, str) and eid
            else (
                _DEFAULT_INVOCATION_KEY
                if _DEFAULT_INVOCATION_KEY in self._invocations
                else self._last_key
            )
        )
        inv = self._invocations.pop(key, None) or _InvocationState(
            context_facts=self._cg_config.context_facts
        )
        self._flush_exec(inv)
        cg_res = inv.cg.build_result(inv.quarantine) if self._cg_config.any_enabled else None
        cg_snap = (
            cast(Mapping[str, m.JsonValue], cg_res.model_dump(mode="json")) if cg_res else None
        )
        summary = tl.AdkRunSummary(
            trace=m.RunTrace(
                scenario_id=self._sid, stages=tuple(inv.traces), context_guard=cg_snap
            ),
            policy_decisions=tuple(inv.decisions),
            proposed_tool_calls=tuple(inv.proposed),
            executed_tool_calls=tuple(inv.executed),
            verify=inv.verify,
            context_guard=cg_res,
        )
        self.last_summary = summary
        return summary

    def as_google_adk_plugin(self, *, name: str = "tiergate") -> object:
        """Lazily wrap this adapter in a ``google.adk.plugins.BasePlugin`` subclass."""
        try:
            base_cls = importlib.import_module("google.adk.plugins").BasePlugin
        except (ImportError, AttributeError) as exc:
            raise ImportError("google-adk is not installed; install `tiergate[adk]`") from exc
        ad = self

        def _init(ps: Any) -> None:
            base_cls.__init__(ps, name=name)

        async def _um(_s: Any, *, invocation_context: object, user_message: object) -> None:
            return ad.on_user_message(invocation_context, user_message)

        async def _bm(_s: Any, *, callback_context: object, llm_request: object) -> None:
            ad.before_model_callback(callback_context, llm_request)

        async def _bt(
            _s: Any, *, tool: object, tool_args: object, tool_context: object
        ) -> dict[str, object] | None:
            return ad.before_tool_callback(
                tool=tool, tool_args=tool_args, tool_context=tool_context
            )

        async def _at(
            _s: Any, *, tool: object, tool_args: object, tool_context: object, result: object
        ) -> dict[str, Any] | None:
            return ad.after_tool_callback(
                tool=tool, tool_args=tool_args, tool_context=tool_context, result=result
            )

        async def _am(_s: Any, *, callback_context: object, llm_response: object) -> None:
            ad.after_model_callback(callback_context, llm_response)

        async def _ar(_s: Any, *, invocation_context: object) -> None:
            ad.after_run(invocation_context)

        ns: dict[str, Any] = {
            "__init__": _init,
            "on_user_message_callback": _um,
            "before_model_callback": _bm,
            "before_tool_callback": _bt,
            "after_tool_callback": _at,
            "after_model_callback": _am,
            "after_run_callback": _ar,
        }
        return type("NativeTiergateAdkPlugin", (base_cls,), ns)()
