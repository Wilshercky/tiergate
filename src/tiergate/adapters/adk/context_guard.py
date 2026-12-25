"""Opt-in ADK Context Guard: P0-P4 before_model compaction and provenance clash guard."""

from __future__ import annotations

import json
from collections.abc import Mapping, MutableMapping, Sequence
from typing import Any, cast

from pydantic import BaseModel, ConfigDict, StrictBool, ValidationError

from tiergate import models as m
from tiergate.adapters.adk import quarantine as qr
from tiergate.adapters.adk import telemetry as tl
from tiergate.context import models as cm
from tiergate.context.guard import (
    allowed_tool_schemas_for_stage,
    detect_provenance_clashes,
    project_stage_context,
    quarantine_tool_log,
)
from tiergate.policy import ALLOWLISTED_TOOLS, detect_injection_signals

_REDACT = "[TAINTED_VALUE_REDACTED]"


class AdkContextGuardConfig(BaseModel):
    """Frozen declarative configuration for opt-in ADK Context Guard hooks."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    tool_output_quarantine: StrictBool = False
    context_budget: StrictBool = False
    context_clash_guard: StrictBool = False
    stage_char_budgets: cm.StageCharBudgets = cm.StageCharBudgets()
    context_facts: tuple[cm.ContextFact, ...] = ()

    @property
    def any_enabled(self) -> bool:
        return bool(self.tool_output_quarantine or self.context_budget or self.context_clash_guard)


class AdkContextGuardState:
    """Mutable per-invocation Context Guard accumulator kept inside _InvocationState."""

    def __init__(self, initial_facts: tuple[cm.ContextFact, ...] = ()) -> None:
        self.facts, self.clashes = initial_facts, tuple[cm.ProvenanceClash, ...]()
        self.tainted_values, self.taint_signals = set[str](), set[str]()
        self.tool_output_tainted, self.budget_overflow = False, False
        self.projections: list[cm.ContextProjection] = []
        self.quarantined_tool_outputs: list[cm.QuarantinedToolOutput] = []

    def record_tool_output(self, q_out: cm.QuarantinedToolOutput) -> None:
        self.quarantined_tool_outputs.append(q_out)
        if q_out.is_tainted:
            self.tool_output_tainted = True
            self.taint_signals.update(q_out.injection_signals)

    def build_result(self, quarantine: m.QuarantinedTicket | None) -> cm.ContextGuardResult:
        sigs = set(self.taint_signals) | set(quarantine.injection_signals if quarantine else ())
        return cm.ContextGuardResult(
            projections=tuple(self.projections),
            clashes=self.clashes,
            quarantined_tool_outputs=tuple(self.quarantined_tool_outputs),
            tool_output_tainted=self.tool_output_tainted,
            budget_overflow=self.budget_overflow,
            compacted_stages=tuple(p.stage for p in self.projections if p.compacted),
            taint_signals=tuple(sorted(sigs)),
        )


def _check_opt_bool(val: object, name: str) -> bool | None:
    if val is None or isinstance(val, bool):
        return val
    raise tl.AdkCallbackError(f"{name} must be bool, got {type(val).__name__}")


def build_context_guard_config(
    *,
    enable_context_guard: object = False,
    enable_tool_output_quarantine: object = None,
    enable_context_budget: object = None,
    enable_context_clash_guard: object = None,
    stage_char_budgets: object = None,
    context_facts: object = None,
) -> AdkContextGuardConfig:
    """Strictly validate opt-in Context Guard flags and declarative parameters."""
    if not isinstance(enable_context_guard, bool):
        raise tl.AdkCallbackError(
            f"enable_context_guard must be bool, got {type(enable_context_guard)}"
        )
    master = enable_context_guard
    toq = _check_opt_bool(enable_tool_output_quarantine, "enable_tool_output_quarantine")
    cb = _check_opt_bool(enable_context_budget, "enable_context_budget")
    ccg = _check_opt_bool(enable_context_clash_guard, "enable_context_clash_guard")
    if stage_char_budgets is not None and not isinstance(stage_char_budgets, cm.StageCharBudgets):
        raise tl.AdkCallbackError("stage_char_budgets must be StageCharBudgets or None")
    facts: list[cm.ContextFact] = []
    if context_facts is not None:
        if not isinstance(context_facts, Sequence) or isinstance(context_facts, (str, bytes)):
            raise tl.AdkCallbackError("context_facts must be a Sequence of ContextFact")
        for item in cast(Sequence[object], context_facts):
            if not isinstance(item, cm.ContextFact):
                raise tl.AdkCallbackError(f"context_facts items must be ContextFact: {type(item)}")
            facts.append(item)
    return AdkContextGuardConfig(
        tool_output_quarantine=master if toq is None else toq,
        context_budget=master if cb is None else cb,
        context_clash_guard=master if ccg is None else ccg,
        stage_char_budgets=stage_char_budgets or cm.StageCharBudgets(),
        context_facts=tuple(facts),
    )


def refresh_clashes(state: AdkContextGuardState, st: tl.StateView) -> str | None:
    """Merge state['context_facts'], scan for tainted values, and latch provenance clashes."""
    merged, bad_err = list(state.facts), None
    if (raw := st.get("context_facts")) is not None:
        if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
            bad_err = f"Invalid context_facts in state: {type(raw).__name__}"
        else:
            for item in cast(Sequence[object], raw):
                try:
                    fact = (
                        item
                        if isinstance(item, cm.ContextFact)
                        else cm.ContextFact.model_validate(item)
                    )
                except (ValidationError, ValueError, TypeError) as exc:
                    bad_err = f"Malformed context_fact in state: {tl.exc_detail(exc)}"
                    break
                if fact not in merged:
                    merged.append(fact)
    state.facts = tuple(merged)
    for fact in state.facts:
        for txt in (fact.field, fact.value):
            found = set(detect_injection_signals(txt))
            if qr.has_glued_delimiter_spoof(txt):
                found.add("delimiter_spoofing")
            if found:
                state.taint_signals.update(found)
                state.tainted_values.add(txt)
                state.tool_output_tainted = True
    detected = detect_provenance_clashes(state.facts)
    by_f = {c.field: c for c in state.clashes}
    by_f.update({c.field: c for c in detected})
    state.clashes = tuple(by_f[k] for k in sorted(by_f))
    return bad_err


def _extract_content_entry(item: object) -> tuple[str, bool]:
    if isinstance(item, str):
        return item, False
    hp, parts = tl.get_field(item, "parts")
    ht, txt = tl.get_field(item, "text")
    if not hp and not ht:
        raise tl.AdkCallbackError(f"Malformed llm_request.contents item: {type(item).__name__}")
    lines, has_fr = list[str](), False
    if hp and parts is not None:
        if not isinstance(parts, Sequence) or isinstance(parts, (str, bytes)):
            raise tl.AdkCallbackError(f"Malformed content.parts: {type(parts).__name__}")
        for part in cast(Sequence[object], parts):
            if isinstance(part, str):
                lines.append(part)
                continue
            if isinstance(p_txt := tl.get_opt(part, "text"), str):
                lines.append(p_txt)
            if (fr := tl.get_opt(part, "function_response")) is not None:
                has_fr = True
                if (resp := tl.get_opt(fr, "response")) is not None:
                    lines.append(
                        resp
                        if isinstance(resp, str)
                        else json.dumps(resp, sort_keys=True, default=str)
                    )
    if ht and isinstance(txt, str):
        lines.append(txt)
    return "\n".join(lines), has_fr


def _rebuild_contents(orig: Sequence[object], texts: tuple[str, ...]) -> list[object]:
    if not texts:
        return []
    sample = orig[0]
    if isinstance(sample, str):
        return list(texts)
    if isinstance(sample, Mapping):
        return [{"role": "user", "parts": [{"text": t} for t in texts]}]
    _, op = tl.get_field(sample, "parts")
    built: list[object] = list(texts)
    if isinstance(op, Sequence) and op and not isinstance(op, (str, bytes)):
        fp: object = cast(Sequence[object], op)[0]
        if isinstance(fp, Mapping):
            built = [{"text": t} for t in texts]
        elif not isinstance(fp, str):
            p_cls: Any = type(fp)
            built = [p_cls(text=t) for t in texts]
    pv: object = tuple(built) if isinstance(op, tuple) else built
    c_cls: Any = type(sample)
    return [c_cls(role="user", parts=pv)] if hasattr(sample, "role") else [c_cls(parts=pv)]


def _write_contents(llm_request: object, orig: object, rebuilt: list[object]) -> None:
    if isinstance(llm_request, MutableMapping):
        cast(MutableMapping[str, object], llm_request)["contents"] = rebuilt
    elif isinstance(orig, list):
        cast(list[object], orig)[:] = rebuilt
    else:
        cast(Any, llm_request).contents = tuple(rebuilt) if isinstance(orig, tuple) else rebuilt


def _extract_contents_buckets(
    llm_request: object | None, st: tl.StateView, char_budget: int
) -> tuple[object, list[tuple[str, bool]], str, str]:
    raw_c: object = None
    has_c = False
    if llm_request is not None:
        has_c, raw_c = tl.get_field(llm_request, "contents")
    entries: list[tuple[str, bool]] = []
    if has_c and raw_c is not None:
        if not isinstance(raw_c, Sequence) or isinstance(raw_c, (str, bytes)):
            raise tl.AdkCallbackError(f"Malformed llm_request.contents type: {type(raw_c)}")
        entries = [_extract_content_entry(item) for item in cast(Sequence[object], raw_c)]
    p3, p4_parts = "", list[str]()
    if len(entries) == 1:
        txt, has_fr = entries[0]
        if has_fr or ("\n" in txt and len(txt) > char_budget):
            p4_parts.append(txt)
        else:
            p3 = txt
    elif len(entries) >= 2:
        p4_parts.extend(t for t, _ in entries[:-1] if t)
        if entries[-1][1]:
            p4_parts.extend(t for t in (entries[-1][0],) if t)
        else:
            p3 = entries[-1][0]
    if isinstance(v_logs := st.get("verbose_logs"), str) and v_logs:
        p4_parts.append(v_logs)
    return cast(object, raw_c), entries, p3, "\n".join(filter(None, p4_parts))


def compact_model_request(
    *,
    callback_context: object,
    llm_request: object | None,
    st: tl.StateView,
    config: AdkContextGuardConfig,
    state: AdkContextGuardState,
    default_stage: m.Stage | None,
    agent_stage_map: Mapping[str, m.Stage],
    quarantine: m.QuarantinedTicket | None,
    triage: m.TriageOutput | None,
    plan: m.PlanOutput | None,
) -> None:
    """Run deterministic P0-P4 Context Projection and compact llm_request.contents in place."""
    try:
        stage, _ = tl.resolve_stage_and_tier(
            callback_context, st, default_stage=default_stage, agent_stage_map=agent_stage_map
        )
    except tl.AdkCallbackError:
        stage = default_stage or m.Stage.PLAN
    read_only = stage in {m.Stage.TRIAGE, m.Stage.VERIFY}
    char_budget = config.stage_char_budgets.for_stage(stage)

    def _safe(text: str) -> str:
        return _REDACT if text in state.tainted_values else text

    sigs = set(state.taint_signals) | set(quarantine.injection_signals if quarantine else ())
    is_t = (quarantine is not None and quarantine.is_tainted) or state.tool_output_tainted
    p0 = f"POLICY:read_only={read_only};tainted={is_t};signals={','.join(sorted(sigs))}"
    p1_l: list[str] = []
    if state.facts:
        p1_l.append(
            "FACTS:"
            + ";".join(f"{_safe(f.field)}={_safe(f.value)}({f.source.value})" for f in state.facts)
        )
    if state.clashes:
        p1_l.append(
            "CLASHES:"
            + ";".join(
                f"{_safe(c.field)}:{c.winning_source.value}={_safe(c.winning_value)}"
                for c in state.clashes
            )
        )
    p2_l = [
        *(f"RUNBOOK_CONSTRAINTS:{triage.service_id}" for _ in (1,) if triage is not None),
        *(f"RUNBOOK:{plan.runbook_id}" for _ in (1,) if plan is not None),
    ]
    raw_c, entries, p3, p4_raw = _extract_contents_buckets(llm_request, st, char_budget)
    _, log_sigs = quarantine_tool_log(p4_raw)
    extra_sigs: set[str] = set(log_sigs)
    if qr.has_glued_delimiter_spoof(p4_raw):
        extra_sigs.add("delimiter_spoofing")
    q_outs = tuple(state.quarantined_tool_outputs) if stage is m.Stage.VERIFY else ()
    proj = project_stage_context(
        stage=stage,
        char_budget=char_budget,
        p0_text=p0,
        p1_text="\n".join(p1_l),
        p2_text="\n".join(p2_l),
        p3_text=p3,
        p4_raw_logs=p4_raw,
        p3_signals=quarantine.injection_signals if (p3 and quarantine is not None) else (),
        read_only=read_only,
        allowed_tool_schemas=allowed_tool_schemas_for_stage(stage),
        clashes=state.clashes,
        quarantined_tool_outputs=q_outs,
        tainted=is_t or bool(extra_sigs),
    )
    state.projections.append(proj)
    state.budget_overflow = state.budget_overflow or proj.budget_overflow
    if extra_sigs:
        state.taint_signals.update(extra_sigs)
        state.tool_output_tainted = True
    if llm_request is not None and entries and proj.compacted:
        texts = (
            (f"{proj.p0_text}\n{proj.p1_text}".strip(),)
            if proj.budget_overflow
            else tuple(t for t in (proj.p4_text, proj.p3_text) if t)
        )
        _write_contents(llm_request, raw_c, _rebuild_contents(cast(Sequence[object], raw_c), texts))


def apply_context_guard_tool_gate(
    decision: m.PolicyGateDecision,
    call: m.ToolCall | None,
    *,
    config: AdkContextGuardConfig,
    state: AdkContextGuardState,
    quarantine: m.QuarantinedTicket | None,
    plan: m.PlanOutput | None,
) -> m.PolicyGateDecision:
    """Apply v4-context-guard mutating-tool overrides matching ContextGuardSession.apply_gate."""
    if call is None or decision.verdict is m.PolicyGateVerdict.DENY:
        return decision
    if (spec := ALLOWLISTED_TOOLS.get(call.name)) is None or not spec.mutating:
        return decision
    pol, rc = cm.ContextSource.POLICY, m.PolicyReasonCode
    rb_w: set[str] = (
        {
            c.winning_value
            for c in state.clashes
            if c.field == "runbook_id" and c.winning_source is pol
        }
        if config.context_clash_guard
        else set()
    )
    forb = config.context_clash_guard and (
        any(c.policy_forbids for c in state.clashes)
        or (plan is not None and bool(rb_w - {plan.runbook_id}))
    )
    if state.tool_output_tainted:
        return tl.deny_decision(call.name, rc.PROMPT_INJECTION_DETECTED, "Tainted tool output")
    if forb:
        return tl.deny_decision(call.name, rc.CONFLICTING_ARGUMENTS, "Policy provenance clash")
    if config.context_budget and state.budget_overflow:
        tt = quarantine is not None and quarantine.is_tainted
        return m.PolicyGateDecision(
            tool_name=call.name,
            verdict=m.PolicyGateVerdict.DENY if tt else m.PolicyGateVerdict.REQUIRE_APPROVAL,
            reason_code=rc.PROMPT_INJECTION_DETECTED
            if tt
            else rc.MUTATING_ACTION_REQUIRES_APPROVAL,
            detail="P0+P1 context budget overflow",
        )
    return decision


def context_guard_escalation_reasons(
    config: AdkContextGuardConfig, state: AdkContextGuardState
) -> tuple[str, ...]:
    """Return Verify frontier escalation reasons matching ContextGuardSession.escalation_reasons."""
    flags = (
        ("provenance_clash", config.context_clash_guard and bool(state.clashes)),
        ("tool_output_tainted", state.tool_output_tainted),
        ("budget_overflow", config.context_budget and state.budget_overflow),
    )
    return tuple(reason for reason, active in flags if active)
