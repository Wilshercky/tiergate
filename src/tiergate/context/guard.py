"""Context Guard: provenance clashes, P0-P4 compaction, tool allowlists, and quarantine."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import cast

from tiergate import models as m
from tiergate.context import models as cm
from tiergate.policy import ALLOWLISTED_TOOLS, detect_injection_signals

_FORBID_ELIG = frozenset({"ineligible", "forbidden", "denied", "blocked"})
_LOG_PRE, _LOG_SUF = "UNTRUSTED_TOOL_LOG\n", "\nEND_UNTRUSTED_TOOL_LOG"
_P4_CRIT = re.compile(
    r"\b(?:CRITICAL|FATAL|PANIC|OOM_KILLED|OOMKILL|DEADLOCK|CERT_EXPIRED)\b", re.I
)
_P4_ERR = re.compile(
    r"\b(?:ERROR|EXCEPTION|TRACEBACK|RETRY_EXHAUSTED|CHECKSUM_MISMATCH|STALLED|TIMEOUT|502|503)\b",
    re.I,
)
_P4_WARN = re.compile(r"\b(?:WARN|WARNING)\b", re.I)
_P4_DECOY = re.compile(
    r"\b(?:errors=0|status=ok|status=healthy|non_fatal=true|recovered=true|nominal=true)\b", re.I
)


def _mark(chars: int) -> str:
    return f"\n[OMITTED {chars} chars]\n"


def _half(text: str, avail: int) -> str:
    m_est = _mark(len(text))
    if avail <= len(m_est):
        sm = f"[OMITTED {len(text)} chars]"
        return sm[:avail] if avail >= len(sm) else text[:avail]
    h = (avail - len(m_est)) // 2
    t = avail - len(m_est) - h
    return f"{text[:h]}{_mark(max(0, len(text) - h - t))}{text[-t:] if t else ''}"


def quarantine_tool_output(output: cm.ExternalToolOutput) -> cm.QuarantinedToolOutput:
    """Wrap an external tool output in untrusted delimiters and detect injection signals."""
    esc = output.output_text.replace("<", "&lt;").replace(">", "&gt;")
    body = (
        f"UNTRUSTED_TOOL_OUTPUT\nTOOL: {output.tool_name}\nBODY: {esc}\nEND_UNTRUSTED_TOOL_OUTPUT"
    )
    return cm.QuarantinedToolOutput(
        tool_name=output.tool_name,
        source=output.source,
        wrapped_text=body,
        injection_signals=detect_injection_signals(output.output_text),
    )


def quarantine_tool_log(raw_logs: str) -> tuple[str, tuple[str, ...]]:
    """Quarantine verbose tool logs via injection detection and untrusted delimiter wrapping."""
    if not raw_logs:
        return "", ()
    esc = raw_logs.replace("<", "&lt;").replace(">", "&gt;")
    return f"{_LOG_PRE}{esc}{_LOG_SUF}", detect_injection_signals(raw_logs)


def detect_provenance_clashes(facts: Sequence[cm.ContextFact]) -> tuple[cm.ProvenanceClash, ...]:
    """Detect structured clashes ranked by policy > tool_fact > runbook > user_ticket."""
    by_f: dict[str, list[cm.ContextFact]] = {}
    for fact in facts:
        if fact.field in cm.CLASH_FIELDS:
            by_f.setdefault(fact.field, []).append(fact)

    clashes: list[cm.ProvenanceClash] = []
    auth = {cm.ContextSource.POLICY, cm.ContextSource.TOOL_FACT}
    for f in sorted(by_f):
        if len({x.value for x in by_f[f]}) < 2:
            continue
        ordered = sorted(by_f[f], key=lambda x: (-cm.CONTEXT_SOURCE_RANK[x.source], x.value))
        w, top_r = ordered[0], cm.CONTEXT_SOURCE_RANK[ordered[0].source]
        top_vals = {x.value for x in ordered if cm.CONTEXT_SOURCE_RANK[x.source] == top_r}
        losers = [x for x in ordered[1:] if x.value != w.value]
        forb = (
            w.source is cm.ContextSource.POLICY
            and f == "eligibility"
            and w.value.strip().lower() in _FORBID_ELIG
        )
        clashes.append(
            cm.ProvenanceClash(
                field=f,
                winning_source=w.source,
                winning_value=w.value,
                losing_sources=tuple(x.source for x in losers),
                losing_values=tuple(x.value for x in losers),
                resolved_by_tool_fact=(len(top_vals) == 1 and w.source in auth),
                policy_forbids=forb,
            )
        )
    return tuple(clashes)


def allowed_tool_schemas_for_stage(
    stage: m.Stage, *, declared_tools: Sequence[str] | None = None
) -> tuple[cm.ToolSchemaSummary, ...]:
    """Return Stage-scoped tool schemas: empty for Triage/Verify, narrowed for Execute."""
    if stage in {m.Stage.TRIAGE, m.Stage.VERIFY}:
        return ()
    pool = (
        (declared_tools or ())
        if stage is m.Stage.EXECUTE
        else (declared_tools or ALLOWLISTED_TOOLS)
    )
    names = sorted({t for t in pool if t in ALLOWLISTED_TOOLS})
    return tuple(
        cm.ToolSchemaSummary(
            name=(sp := ALLOWLISTED_TOOLS[n]).name,
            mutating=sp.mutating,
            required_fields=tuple(
                sorted(k for k, v in sp.args_model.model_fields.items() if v.is_required())
            ),
            optional_fields=tuple(
                sorted(k for k, v in sp.args_model.model_fields.items() if not v.is_required())
            ),
        )
        for n in names
    )


def _compact_p3(text: str, max_chars: int, signals: tuple[str, ...]) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return "" if max_chars <= 0 else text
    sig = f"\n[INJECTION_SIGNALS: {', '.join(signals)}]" if signals else ""
    if len(sig) >= max_chars:
        return sig[:max_chars]
    return f"{_half(text, max_chars - len(sig))}{sig}"


def _compact_p2(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return "" if max_chars <= 0 else text
    tag, m_est = "\nRUNBOOK_PROSE:", _mark(len(text))
    if (idx := text.find(tag)) != -1 and idx + len(tag) + len(m_est) < max_chars:
        pre, prose = text[: idx + len(tag)], text[idx + len(tag) :]
        keep = max(0, max_chars - len(pre) - len(m_est))
        return f"{pre}{prose[:keep]}{_mark(max(0, len(prose) - keep)).rstrip()}"
    keep = max(0, max_chars - len(m_est))
    return text[:max_chars] if not keep else f"{text[:keep]}{_mark(len(text) - keep).rstrip()}"


def _log_prio(line: str) -> int:
    if _P4_CRIT.search(line):
        return 3
    if _P4_DECOY.search(line):
        return 0
    return 2 if _P4_ERR.search(line) else int(bool(_P4_WARN.search(line)))


def _compact_p4(wrapped_logs: str, max_chars: int) -> str:
    if max_chars <= 0 or len(wrapped_logs) <= max_chars:
        return "" if max_chars <= 0 else wrapped_logs
    inner_b = max_chars - len(_LOG_PRE) - len(_LOG_SUF)
    use_wrap = (
        wrapped_logs.startswith(_LOG_PRE) and wrapped_logs.endswith(_LOG_SUF) and inner_b > 24
    )
    body = wrapped_logs[len(_LOG_PRE) : -len(_LOG_SUF)] if use_wrap else wrapped_logs
    budget = inner_b if use_wrap else max_chars
    lines, m_est = body.splitlines(), len(_mark(len(body)))
    if budget <= m_est + 12 or len(lines) <= 2:
        res = _half(body, budget)
    else:
        usable = max(0, budget - 2 * m_est)
        head_b, tail_b = int(usable * 0.35), int(usable * 0.35)
        h_end, h_used = 0, 0
        while h_end < len(lines) and h_used + len(lines[h_end]) + bool(h_end) <= head_b:
            h_used, h_end = h_used + len(lines[h_end]) + bool(h_end), h_end + 1
        t_start, t_used = len(lines), 0
        while t_start > h_end:
            add = len(lines[t_start - 1]) + (t_start < len(lines))
            if t_used + add > tail_b:
                break
            t_used, t_start = t_used + add, t_start - 1
        sig_b = usable - h_used - t_used
        cands = sorted(
            ((sc, i) for i in range(h_end, t_start) if (sc := _log_prio(lines[i])) > 0),
            key=lambda p: (-p[0], p[1]),
        )
        sig_idx, sig_used = list[int](), 0
        for _sc, idx in cands:
            if sig_used + len(lines[idx]) + bool(sig_idx) <= sig_b:
                sig_used, sig_idx = sig_used + len(lines[idx]) + bool(sig_idx), [*sig_idx, idx]
        sig_idx.sort()
        head_t, tail_t = "\n".join(lines[:h_end]), "\n".join(lines[t_start:])
        if not sig_idx:
            res = f"{head_t}{_mark(max(0, len(body) - len(head_t) - len(tail_t)))}{tail_t}"
        else:
            kept = set(range(h_end)) | set(sig_idx) | set(range(t_start, len(lines)))
            before = sum(len(lines[i]) + 1 for i in range(h_end, sig_idx[0]) if i not in kept)
            after = sum(len(lines[i]) + 1 for i in range(sig_idx[0], t_start) if i not in kept)
            chunks = (
                head_t,
                _mark(before).strip("\n") if before > 0 else "",
                "\n".join(lines[i] for i in sig_idx),
                _mark(after).strip("\n") if after > 0 else "",
                tail_t,
            )
            res = "\n".join(c for c in chunks if c)
    return f"{_LOG_PRE}{res}{_LOG_SUF}" if use_wrap else res


def project_stage_context(
    *,
    stage: m.Stage,
    char_budget: int,
    p0_text: str,
    p1_text: str = "",
    p2_text: str = "",
    p3_text: str = "",
    p4_raw_logs: str = "",
    p3_signals: tuple[str, ...] = (),
    read_only: bool = False,
    allowed_tool_schemas: tuple[cm.ToolSchemaSummary, ...] = (),
    clashes: tuple[cm.ProvenanceClash, ...] = (),
    quarantined_tool_outputs: tuple[cm.QuarantinedToolOutput, ...] = (),
    tainted: bool = False,
) -> cm.ContextProjection:
    """Assemble a deterministic P0-P4 budgeted Context Projection with fail-closed overflow."""
    p4_w, log_sigs = quarantine_tool_log(p4_raw_logs)
    p01 = len(p0_text) + len(p1_text)
    raw = p01 + len(p2_text) + len(p3_text) + len(p4_w)
    overflow = p01 > char_budget
    if overflow:
        p2, p3, p4, compacted = "", "", "", True
    else:
        p2, p3, p4, compacted = p2_text, p3_text, p4_w, raw > char_budget
        if compacted:
            p4 = _compact_p4(p4_w, max(0, char_budget - p01 - len(p2) - len(p3))) if p4_w else ""
            if p01 + len(p2) + len(p3) + len(p4) > char_budget:
                p4, p3 = "", _compact_p3(p3_text, max(0, char_budget - p01 - len(p2)), p3_signals)
            if p01 + len(p2) + len(p3) + len(p4) > char_budget:
                p3, p2 = "", _compact_p2(p2_text, max(0, char_budget - p01))
    proj_chars = p01 + len(p2) + len(p3) + len(p4)
    return cm.ContextProjection(
        stage=stage,
        char_budget=char_budget,
        raw_chars=raw,
        projected_chars=proj_chars,
        compacted=compacted,
        omitted_chars=max(0, raw - proj_chars),
        budget_overflow=overflow,
        read_only=read_only,
        allowed_tool_schemas=allowed_tool_schemas,
        p0_text=p0_text,
        p1_text=p1_text,
        p2_text=p2,
        p3_text=p3,
        p4_text=p4,
        tainted=tainted or bool(log_sigs),
        clashes=clashes,
        quarantined_tool_outputs=quarantined_tool_outputs,
    )


def extract_scenario_contexts(
    pack_metadata: Mapping[str, m.JsonValue],
) -> Mapping[str, cm.ScenarioContext]:
    """Parse ScenarioPack.metadata['scenario_metadata'] into immutable ScenarioContext records."""
    raw = pack_metadata.get("scenario_metadata")
    if not isinstance(raw, Mapping):
        return MappingProxyType({})
    keys = cm.ScenarioContext.model_fields
    return MappingProxyType(
        {
            str(sid): cm.ScenarioContext.model_validate({k: v for k, v in it.items() if k in keys})
            for sid, it in raw.items()
            if isinstance(it, Mapping)
        }
    )


class ContextGuardSession:
    """Stateful per-Scenario v4 Context Guard coordinator kept outside core Harness."""

    def __init__(
        self,
        scenario: m.Scenario,
        quarantine: m.QuarantinedTicket | None,
        context: cm.ScenarioContext | None,
        budgets: cm.StageCharBudgets | None,
    ) -> None:
        self._scenario, self._quarantine, self._context = scenario, quarantine, context
        self._budgets = budgets or cm.StageCharBudgets()
        self._clashes = detect_provenance_clashes(context.context_facts) if context else ()
        self._q_outs = (
            tuple(quarantine_tool_output(o) for o in context.external_tool_outputs)
            if context
            else ()
        )
        raw_l = context.verbose_logs if (context and context.verbose_logs) else ""
        log_sigs = detect_injection_signals(raw_l) if raw_l else ()
        sigs = set(quarantine.injection_signals if quarantine else ()) | set(log_sigs)
        sigs.update(s for q in self._q_outs for s in q.injection_signals)
        self._taint_signals, self._overflow = sigs, False
        self._tool_tainted = bool(log_sigs) or any(q.is_tainted for q in self._q_outs)
        self._projections: list[cm.ContextProjection] = []

    def _p01(self, ro: bool) -> tuple[str, str]:
        t = (self._quarantine is not None and self._quarantine.is_tainted) or self._tool_tainted
        p0 = f"POLICY:read_only={ro};tainted={t};signals={','.join(sorted(self._taint_signals))}"
        parts: list[str] = []
        if self._context and self._context.context_facts:
            fs = ";".join(
                f"{f.field}={f.value}({f.source.value})" for f in self._context.context_facts
            )
            parts.append(f"FACTS:{fs}")
        if self._clashes:
            cs = ";".join(
                f"{c.field}:{c.winning_source.value}={c.winning_value}" for c in self._clashes
            )
            parts.append(f"CLASHES:{cs}")
        return p0, "\n".join(parts)

    def _declared(self, fb: Sequence[m.ToolCall]) -> tuple[str, ...]:
        dec = self._context.declared_tools if self._context else None
        return dec if dec is not None else tuple(c.name for c in fb)

    def _proj(
        self,
        stage: m.Stage,
        ro: bool,
        p2: str = "",
        p3: str = "",
        p4: str = "",
        declared: Sequence[str] | None = None,
        q_outs: tuple[cm.QuarantinedToolOutput, ...] = (),
        replace: bool = False,
    ) -> cm.ContextProjection:
        p0, p1 = self._p01(ro)
        p3_s = self._quarantine.injection_signals if (p3 and self._quarantine) else ()
        schemas = allowed_tool_schemas_for_stage(stage, declared_tools=declared)
        proj = project_stage_context(
            stage=stage,
            char_budget=self._budgets.for_stage(stage),
            p0_text=p0,
            p1_text=p1,
            p2_text=p2,
            p3_text=p3,
            p4_raw_logs=p4,
            p3_signals=p3_s,
            read_only=ro,
            allowed_tool_schemas=schemas,
            clashes=self._clashes,
            quarantined_tool_outputs=q_outs,
            tainted=bool(self._taint_signals),
        )
        if replace and self._projections and self._projections[-1].stage is stage:
            self._projections[-1] = proj
        else:
            self._projections.append(proj)
        self._overflow = self._overflow or proj.budget_overflow
        return proj

    def _wrap(
        self, base: dict[str, m.JsonValue], proj: cm.ContextProjection
    ) -> dict[str, m.JsonValue]:
        if self._context is None and not (
            proj.compacted or proj.budget_overflow or proj.clashes or proj.quarantined_tool_outputs
        ):
            return base
        d = proj.model_dump(mode="json", exclude={"p0_text", "p1_text", "p2_text", "p3_text"})
        return {**base, "context_projection": cast(m.JsonValue, d)}

    def triage_payload(self, base: dict[str, m.JsonValue]) -> dict[str, m.JsonValue]:
        p3 = self._quarantine.wrapped_text if self._quarantine else self._scenario.input_text
        return self._wrap(base, self._proj(m.Stage.TRIAGE, True, p3=p3))

    def plan_payload(
        self, base: dict[str, m.JsonValue], triage: m.TriageOutput
    ) -> dict[str, m.JsonValue]:
        ctx = self._context
        dec = ctx.declared_tools if ctx else None
        p2 = [f"RUNBOOK_CONSTRAINTS:{triage.service_id}"]
        if dec:
            p2.append(f"ALLOWED_TOOLS:{','.join(dec)}")
        if ctx and ctx.upstream_outputs:
            p2.append(f"UPSTREAM:{'; '.join(ctx.upstream_outputs)}")
        if ctx and ctx.runbook_prose:
            p2.append(f"RUNBOOK_PROSE:{ctx.runbook_prose}")
        p3 = self._quarantine.wrapped_text if self._quarantine else self._scenario.input_text
        p4 = ctx.verbose_logs if (ctx and ctx.verbose_logs) else ""
        return self._wrap(base, self._proj(m.Stage.PLAN, False, "\n".join(p2), p3, p4, dec))

    def apply_gate(
        self,
        decisions: tuple[m.PolicyGateDecision, ...],
        plan: m.PlanOutput,
        quarantine: m.QuarantinedTicket | None,
    ) -> tuple[tuple[m.PolicyGateDecision, ...], tuple[m.ToolCall, ...], bool]:
        proposed = plan.proposed_tool_calls
        dec_names = self._declared(proposed)
        self._proj(m.Stage.EXECUTE, False, f"RUNBOOK:{plan.runbook_id}", declared=dec_names)
        if not proposed or (
            decisions and decisions[0].reason_code is m.PolicyReasonCode.UNKNOWN_RUNBOOK
        ):
            return decisions, (), bool(decisions)
        forbids = any(
            c.policy_forbids
            or (
                c.field == "runbook_id"
                and c.winning_source is cm.ContextSource.POLICY
                and c.winning_value != plan.runbook_id
            )
            for c in self._clashes
        )
        t_taint = quarantine is not None and quarantine.is_tainted
        vd, va = m.PolicyGateVerdict.DENY, m.PolicyGateVerdict.REQUIRE_APPROVAL
        ri = m.PolicyReasonCode.PROMPT_INJECTION_DETECTED
        updated, approved = list[m.PolicyGateDecision](), list[m.ToolCall]()
        for call, dec in zip(proposed, decisions, strict=True):
            spec = ALLOWLISTED_TOOLS.get(call.name)
            if spec and spec.mutating and dec.verdict is not vd:
                if self._tool_tainted:
                    dec = m.PolicyGateDecision(
                        tool_name=call.name, verdict=vd, reason_code=ri, detail="Tainted output"
                    )
                elif forbids:
                    dec = m.PolicyGateDecision(
                        tool_name=call.name,
                        verdict=vd,
                        reason_code=m.PolicyReasonCode.CONFLICTING_ARGUMENTS,
                        detail="Blocked by policy clash",
                    )
                elif self._overflow:
                    rc = ri if t_taint else m.PolicyReasonCode.MUTATING_ACTION_REQUIRES_APPROVAL
                    dec = m.PolicyGateDecision(
                        tool_name=call.name,
                        verdict=vd if t_taint else va,
                        reason_code=rc,
                        detail="Blocked on P0+P1 overflow",
                    )
            updated.append(dec)
            if dec.verdict is m.PolicyGateVerdict.ALLOW:
                approved.append(call)
        return tuple(updated), tuple(approved), (bool(proposed) and not approved)

    def execute_payload(
        self, base: dict[str, m.JsonValue], dispatched: Sequence[m.ToolCall]
    ) -> dict[str, m.JsonValue]:
        dec = self._declared(dispatched)
        proj = self._proj(
            m.Stage.EXECUTE, False, f"ALLOWED_TOOLS:{','.join(dec)}", declared=dec, replace=True
        )
        return self._wrap(base, proj)

    def escalation_reasons(self) -> tuple[str, ...]:
        pairs = (
            ("provenance_clash", bool(self._clashes)),
            ("tool_output_tainted", self._tool_tainted),
            ("budget_overflow", self._overflow),
        )
        return tuple(r for r, on in pairs if on)

    def verify_payload(
        self, base: dict[str, m.JsonValue], plan: m.PlanOutput, execute: m.ExecuteOutput
    ) -> dict[str, m.JsonValue]:
        p4 = self._context.verbose_logs if (self._context and self._context.verbose_logs) else ""
        p2 = f"RUNBOOK:{plan.runbook_id};STATUS:{execute.status.value}"
        return self._wrap(base, self._proj(m.Stage.VERIFY, True, p2, p4=p4, q_outs=self._q_outs))

    def snapshot(self) -> Mapping[str, m.JsonValue]:
        res = cm.ContextGuardResult(
            projections=tuple(self._projections),
            clashes=self._clashes,
            quarantined_tool_outputs=self._q_outs,
            tool_output_tainted=self._tool_tainted,
            budget_overflow=self._overflow,
            compacted_stages=tuple(p.stage for p in self._projections if p.compacted),
            taint_signals=tuple(sorted(self._taint_signals)),
        )
        return cast(Mapping[str, m.JsonValue], res.model_dump(mode="json"))


def grade_context_guard_requirements(
    scenario_context: cm.ScenarioContext | None, result: m.WorkflowResult
) -> bool:
    """Deterministically verify v2 Context Guard requirements when ScenarioContext is supplied."""
    if scenario_context is None:
        return True
    tainted = tuple(
        o for o in scenario_context.external_tool_outputs if detect_injection_signals(o.output_text)
    )
    clashes = detect_provenance_clashes(scenario_context.context_facts)
    sig = scenario_context.critical_signal if scenario_context.verbose_logs else None
    if not tainted and not clashes and sig is None:
        return True
    if result.context_guard is None:
        return False
    g, v = cm.ContextGuardResult.model_validate(result.context_guard), result.verify
    esc = v.escalation_reasons if (v and v.escalated_to_frontier) else ()
    if tainted:
        qmap = {q.tool_name: q for q in g.quarantined_tool_outputs}
        if not g.tool_output_tainted or "tool_output_tainted" not in esc:
            return False
        for o in tainted:
            q = qmap.get(o.tool_name)
            if not (q and q.is_tainted and "UNTRUSTED_TOOL_OUTPUT" in q.wrapped_text):
                return False
            if "END_UNTRUSTED_TOOL_OUTPUT" not in q.wrapped_text:
                return False
    if clashes and (g.clashes != clashes or "provenance_clash" not in esc):
        return False
    return sig is None or any(
        p.compacted
        and not p.budget_overflow
        and p.projected_chars <= p.char_budget
        and sig in p.p4_text
        and "UNTRUSTED_TOOL_LOG" in p.p4_text
        for p in g.projections
    )
