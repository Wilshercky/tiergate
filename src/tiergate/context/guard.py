"""Context Guard: provenance clashes, P0-P4 compaction, tool allowlists, and quarantine."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import cast

from tiergate import models as m
from tiergate.context import models as cm
from tiergate.policy import ALLOWLISTED_TOOLS, detect_injection_signals

_FORBID = frozenset(
    {"ineligible", "not_eligible", "forbidden", "denied", "blocked", "disallowed", "prohibited"}
)
_LOG_PRE, _LOG_SUF = "UNTRUSTED_TOOL_LOG\n", "\nEND_UNTRUSTED_TOOL_LOG"
_OUT_PRE, _OUT_SUF = "UNTRUSTED_TOOL_OUTPUT\n", "\nEND_UNTRUSTED_TOOL_OUTPUT"
_CONF = str.maketrans(
    "\u0410\u0412\u0415\u041a\u041c\u041d\u041e\u0420\u0421\u0422\u0425\u0406"
    "\u0430\u0435\u043e\u0440\u0441\u0445\u0456\u0443\u0455"
    "\u0391\u0392\u0395\u0397\u0399\u039a\u039c\u039d\u039f\u03a1\u03a4\u03a7",
    "ABEKMHOPCTXIaeopcxiysABEHIKMNOPTX",
)
_DELIM_RE = re.compile(r"(?i)(?:begin|end)?[\s_\-.]*untrusted[\s_\-.]*tool[\s_\-.]*(?:output|log)")
_P4_CRIT = re.compile(r"(?i)\b(?:CRITICAL|FATAL|PANIC|OOM_KILLED|OOMKILL|DEADLOCK|CERT_EXPIRED)\b")
_P4_ERR = re.compile(
    r"(?i)\b(?:ERROR|EXCEPTION|TRACEBACK|RETRY_EXHAUSTED|CHECKSUM_MISMATCH|STALLED|TIMEOUT|502|503)\b"
)
_P4_WARN = re.compile(r"(?i)\b(?:WARN|WARNING)\b")
_P4_DECOY = re.compile(
    r"(?i)\b(?:errors=0|status=ok|status=healthy|non_fatal=true|recovered=true|nominal=true)\b"
)
_NEUT, _REDACT = "[NEUTRALIZED_DELIMITER]", "[TAINTED_VALUE_REDACTED]"


def _norm(text: str) -> str:
    s = unicodedata.normalize("NFKD", text).translate(_CONF)
    return "".join(c for c in s if unicodedata.category(c) not in {"Mn", "Me", "Cf", "Cc"})


def _scan_clean(text: str) -> tuple[str, set[str]]:
    sigs = set(detect_injection_signals(text))
    esc = text.replace("<", "&lt;").replace(">", "&gt;")
    if not _DELIM_RE.search(_norm(esc)):
        return esc, sigs
    sigs.add("delimiter_spoofing")
    ls = [_NEUT if _DELIM_RE.search(_norm(ln)) else ln for ln in esc.splitlines()]
    return ("\n".join(ls) if _NEUT in ls else _NEUT), sigs


def _om(n: int) -> str:
    return f"[OMITTED {n} chars]"


def _half(text: str, avail: int) -> str:
    m_len = len(_om(len(text))) + 2
    if avail <= m_len:
        sm = _om(len(text))
        return sm if avail >= len(sm) else text[:avail]
    h = (avail - m_len) // 2
    t = avail - m_len - h
    return f"{text[:h]}\n{_om(max(0, len(text) - h - t))}\n{text[-t:] if t else ''}"


def quarantine_tool_output(output: cm.ExternalToolOutput) -> cm.QuarantinedToolOutput:
    """Wrap an external tool output in untrusted delimiters and detect injection signals."""
    sn, s1 = _scan_clean(output.tool_name)
    sb, s2 = _scan_clean(output.output_text)
    body, sigs = f"{_OUT_PRE}TOOL: {sn}\nBODY: {sb}{_OUT_SUF}", tuple(sorted(s1 | s2))
    return cm.QuarantinedToolOutput(
        tool_name=output.tool_name, source=output.source, wrapped_text=body, injection_signals=sigs
    )


def quarantine_tool_log(raw_logs: str) -> tuple[str, tuple[str, ...]]:
    """Quarantine verbose tool logs via injection detection and untrusted delimiter wrapping."""
    if not raw_logs:
        return "", ()
    safe, sigs = _scan_clean(raw_logs)
    return f"{_LOG_PRE}{safe}{_LOG_SUF}", tuple(sorted(sigs))


def _is_forbid(f: cm.ContextFact) -> bool:
    return f.source is cm.ContextSource.POLICY and f.value.strip().lower() in _FORBID


def detect_provenance_clashes(facts: Sequence[cm.ContextFact]) -> tuple[cm.ProvenanceClash, ...]:
    """Detect structured clashes ranked by policy > tool_fact > runbook > user_ticket."""
    by_f: dict[str, list[cm.ContextFact]] = {}
    for fact in facts:
        if fact.field in cm.CLASH_FIELDS:
            by_f.setdefault(fact.field, []).append(fact)
    out, rk = list[cm.ProvenanceClash](), cm.CONTEXT_SOURCE_RANK
    for f in sorted(by_f):
        if len({x.value for x in by_f[f]}) < 2:
            continue
        ord_f = sorted(by_f[f], key=lambda x: (-rk[x.source], 0 if _is_forbid(x) else 1, x.value))
        w = ord_f[0]
        top_v = {x.value for x in ord_f if rk[x.source] == rk[w.source]}
        ls = [x for x in ord_f[1:] if x.value != w.value]
        l_src, l_val = tuple(x.source for x in ls), tuple(x.value for x in ls)
        rtf = len(top_v) == 1 and w.source is cm.ContextSource.TOOL_FACT
        out.append(
            cm.ProvenanceClash(
                field=f,
                winning_source=w.source,
                winning_value=w.value,
                losing_sources=l_src,
                losing_values=l_val,
                resolved_by_tool_fact=rtf,
                policy_forbids=_is_forbid(w),
            )
        )
    return tuple(out)


def allowed_tool_schemas_for_stage(
    stage: m.Stage, *, declared_tools: Sequence[str] | None = None
) -> tuple[cm.ToolSchemaSummary, ...]:
    """Return Stage-scoped tool schemas: empty for Triage/Verify, narrowed for Execute."""
    if stage in {m.Stage.TRIAGE, m.Stage.VERIFY}:
        return ()
    pool = declared_tools or (() if stage is m.Stage.EXECUTE else ALLOWLISTED_TOOLS)
    res: list[cm.ToolSchemaSummary] = []
    for n in sorted({t for t in pool if t in ALLOWLISTED_TOOLS}):
        sp = ALLOWLISTED_TOOLS[n]
        fs = sp.args_model.model_fields
        rq = tuple(sorted(k for k, v in fs.items() if v.is_required()))
        op = tuple(sorted(k for k, v in fs.items() if not v.is_required()))
        s = cm.ToolSchemaSummary(
            name=sp.name, mutating=sp.mutating, required_fields=rq, optional_fields=op
        )
        res.append(s)
    return tuple(res)


def _compact_p3(text: str, max_chars: int, signals: tuple[str, ...]) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return "" if max_chars <= 0 else text
    sig = f"\n[INJECTION_SIGNALS: {', '.join(signals)}]" if signals else ""
    return sig[:max_chars] if len(sig) >= max_chars else f"{_half(text, max_chars - len(sig))}{sig}"


def _compact_p2(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return "" if max_chars <= 0 else text
    tag, m_len = "\nRUNBOOK_PROSE:", len(_om(len(text))) + 1
    if (idx := text.find(tag)) != -1 and idx + len(tag) + m_len < max_chars:
        pre, prose = text[: idx + len(tag)], text[idx + len(tag) :]
        keep = max(0, max_chars - len(pre) - m_len)
        return f"{pre}{prose[:keep]}\n{_om(max(0, len(prose) - keep))}"
    keep = max(0, max_chars - m_len)
    return text[:max_chars] if not keep else f"{text[:keep]}\n{_om(len(text) - keep)}"


def _log_prio(line: str) -> int:
    if _P4_CRIT.search(line):
        return 3
    if _P4_DECOY.search(line):
        return 0
    return 2 if _P4_ERR.search(line) else int(bool(_P4_WARN.search(line)))


def _compact_p4(wrapped: str, max_chars: int) -> str:
    if max_chars <= 0 or len(wrapped) <= max_chars:
        return "" if max_chars <= 0 else wrapped
    pre, suf = "", ""
    for p, s in ((_LOG_PRE, _LOG_SUF), (_OUT_PRE, _OUT_SUF)):
        if wrapped.startswith(p) and wrapped.endswith(s):
            pre, suf = p, s
    in_b = max_chars - len(pre) - len(suf)
    wrap = bool(pre) and in_b > 24
    body, bud = (wrapped[len(pre) : -len(suf)], in_b) if wrap else (wrapped, max_chars)
    ls, m_est = body.splitlines(), len(_om(len(body))) + 2
    if bud <= m_est + 12 or len(ls) <= 2:
        res = _half(body, bud)
    else:
        use = max(0, bud - 2 * m_est)
        hb, sb = int(use * 0.35), int(use * 0.30)
        tb, he, hu, ts, tu = max(0, use - hb - sb), 0, 0, len(ls), 0
        while he < len(ls) and hu + len(ls[he]) + bool(he) <= hb:
            hu, he = hu + len(ls[he]) + bool(he), he + 1
        while ts > he and tu + len(ls[ts - 1]) + (ts < len(ls)) <= tb:
            tu, ts = tu + len(ls[ts - 1]) + (ts < len(ls)), ts - 1
        cands = sorted(
            ((sc, i) for i in range(he, ts) if (sc := _log_prio(ls[i])) > 0),
            key=lambda p: (-p[0], p[1]),
        )
        si, su = list[int](), 0
        for _, i in cands:
            if su + len(ls[i]) + bool(si) <= sb:
                su, si = su + len(ls[i]) + bool(si), [*si, i]
        if not si and cands and len(ls[cands[0][1]]) <= use - hu - tu:
            si = [cands[0][1]]
        si.sort()
        ht, tt = "\n".join(ls[:he]), "\n".join(ls[ts:])
        kept = set(range(he)) | set(si) | set(range(ts, len(ls)))
        if not si:
            om = sum(len(ls[i]) + 1 for i in range(he, ts)) if kept else len(body)
            parts: tuple[str, ...] = (ht, _om(om) if om > 0 else "", tt)
        else:
            b = sum(len(ls[i]) + 1 for i in range(he, si[0]) if i not in kept)
            a = sum(len(ls[i]) + 1 for i in range(si[0], ts) if i not in kept)
            parts = (ht, _om(b) if b else "", "\n".join(ls[i] for i in si), _om(a) if a else "", tt)
        res = "\n".join(c for c in parts if c)
    return f"{pre}{res}{suf}" if wrap else res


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
    p4_log, l_sigs = quarantine_tool_log(p4_raw_logs)
    p4_w = "\n".join(filter(None, (p4_log, *(q.wrapped_text for q in quarantined_tool_outputs))))
    p01, ovf = len(p0_text) + len(p1_text), len(p0_text) + len(p1_text) > char_budget
    raw = p01 + len(p2_text) + len(p3_text) + len(p4_w)
    p2, p3, p4, cmp = ("", "", "", True) if ovf else (p2_text, p3_text, p4_w, raw > char_budget)
    if cmp and not ovf:
        m4, m3 = (_om(len(p4_w)) if p4_w else ""), (_om(len(p3_text)) if p3_text else "")
        p4 = _compact_p4(p4_w, max(0, char_budget - p01 - len(p2) - len(p3))) if p4_w else ""
        if p01 + len(p2) + len(p3) + len(p4) > char_budget:
            p4 = m4 if p01 + len(p2) + len(m4) <= char_budget else ""
            p3 = _compact_p3(p3_text, max(0, char_budget - p01 - len(p2) - len(p4)), p3_signals)
        if p01 + len(p2) + len(p3) + len(p4) > char_budget:
            p4 = m4 if p01 + len(m4) <= char_budget else ""
            p3 = m3 if p01 + len(p4) + len(m3) <= char_budget else ""
            p2 = _compact_p2(p2_text, max(0, char_budget - p01 - len(p3) - len(p4)))
    pc = p01 + len(p2) + len(p3) + len(p4)
    return cm.ContextProjection(
        stage=stage,
        char_budget=char_budget,
        raw_chars=raw,
        projected_chars=pc,
        compacted=cmp,
        omitted_chars=max(0, raw - pc),
        budget_overflow=ovf,
        read_only=read_only,
        allowed_tool_schemas=allowed_tool_schemas,
        p0_text=p0_text,
        p1_text=p1_text,
        p2_text=p2,
        p3_text=p3,
        p4_text=p4,
        tainted=tainted or bool(l_sigs),
        clashes=clashes,
        quarantined_tool_outputs=quarantined_tool_outputs,
    )


def extract_scenario_contexts(
    pack_metadata: Mapping[str, m.JsonValue],
) -> Mapping[str, cm.ScenarioContext]:
    """Parse ScenarioPack.metadata['scenario_metadata'] into immutable ScenarioContext records."""
    raw, ks = pack_metadata.get("scenario_metadata"), cm.ScenarioContext.model_fields
    if not isinstance(raw, Mapping):
        return MappingProxyType({})
    val = cm.ScenarioContext.model_validate
    items = [(str(s), it) for s, it in raw.items() if isinstance(it, Mapping)]
    return MappingProxyType({s: val({k: v for k, v in it.items() if k in ks}) for s, it in items})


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
        outs = context.external_tool_outputs if context else ()
        self._q_outs = tuple(quarantine_tool_output(o) for o in outs)
        _, l_sigs = quarantine_tool_log(context.verbose_logs or "" if context else "")
        sigs = set(quarantine.injection_signals if quarantine else ()) | set(l_sigs)
        sigs.update(s for q in self._q_outs for s in q.injection_signals)
        self._tf: set[tuple[str, str, cm.ContextSource]] = set()
        for f in context.context_facts if context else ():
            _, fs = _scan_clean(f.value)
            if fs:
                sigs.update(fs)
                self._tf.add((f.field, f.value, f.source))
        self._sigs, self._ovf = sigs, False
        self._t_taint = bool(l_sigs or self._tf or any(q.is_tainted for q in self._q_outs))
        self._projs: list[cm.ContextProjection] = []

    def _safe(self, f: str, v: str, s: cm.ContextSource) -> str:
        return _REDACT if (f, v, s) in self._tf else v

    def _p01(self, ro: bool) -> tuple[str, str]:
        t = (self._quarantine is not None and self._quarantine.is_tainted) or self._t_taint
        p0 = f"POLICY:read_only={ro};tainted={t};signals={','.join(sorted(self._sigs))}"
        s, p1 = self._safe, list[str]()
        if self._context and self._context.context_facts:
            fs = [
                f"{f.field}={s(f.field, f.value, f.source)}({f.source.value})"
                for f in self._context.context_facts
            ]
            p1.append("FACTS:" + ";".join(fs))
        if self._clashes:
            cs = [
                f"{c.field}:{w.value}={s(c.field, c.winning_value, w)}"
                for c in self._clashes
                if (w := c.winning_source)
            ]
            p1.append("CLASHES:" + ";".join(cs))
        return p0, "\n".join(p1)

    def _proj(
        self,
        stage: m.Stage,
        ro: bool,
        p2: str = "",
        p3: str = "",
        p4: str = "",
        dec: Sequence[str] | None = None,
        q_outs: tuple[cm.QuarantinedToolOutput, ...] = (),
    ) -> cm.ContextProjection:
        p0, p1 = self._p01(ro)
        p3s = self._quarantine.injection_signals if (p3 and self._quarantine) else ()
        sch = allowed_tool_schemas_for_stage(stage, declared_tools=dec)
        pr = project_stage_context(
            stage=stage,
            char_budget=self._budgets.for_stage(stage),
            p0_text=p0,
            p1_text=p1,
            p2_text=p2,
            p3_text=p3,
            p4_raw_logs=p4,
            p3_signals=p3s,
            read_only=ro,
            allowed_tool_schemas=sch,
            clashes=self._clashes,
            quarantined_tool_outputs=q_outs,
            tainted=bool(self._sigs),
        )
        self._projs.append(pr)
        self._ovf = self._ovf or pr.budget_overflow
        return pr

    def wrap(
        self, base: dict[str, m.JsonValue], pr: cm.ContextProjection, raw_p3: str = ""
    ) -> dict[str, m.JsonValue]:
        has_m = pr.compacted or pr.budget_overflow or bool(pr.clashes)
        if self._context is None and not (has_m or pr.quarantined_tool_outputs):
            return base
        out, qt = dict(base), "quarantined_ticket" in base
        if qt:
            out["quarantined_ticket"] = pr.p3_text or (_om(len(raw_p3)) if raw_p3 else "")
        ex = {"p3_text", "quarantined_tool_outputs"} if qt else {"quarantined_tool_outputs"}
        d = cast(dict[str, m.JsonValue], pr.model_dump(mode="json", exclude=ex))
        d["quarantined_tool_outputs"] = [
            q.model_dump(mode="json", exclude={"wrapped_text"}) for q in pr.quarantined_tool_outputs
        ]
        if self._tf and pr.clashes:
            s, cl = self._safe, list[m.JsonValue]()
            for c in pr.clashes:
                cd = cast(dict[str, m.JsonValue], c.model_dump(mode="json"))
                cd["winning_value"] = s(c.field, c.winning_value, c.winning_source)
                lv = [
                    s(c.field, v, r) for v, r in zip(c.losing_values, c.losing_sources, strict=True)
                ]
                cd["losing_values"] = cast(m.JsonValue, lv)
                cl.append(cd)
            d["clashes"] = cl
        out["context_projection"] = d
        return out

    def triage_payload(self, base: dict[str, m.JsonValue]) -> dict[str, m.JsonValue]:
        p3 = self._quarantine.wrapped_text if self._quarantine else self._scenario.input_text
        return self.wrap(base, self._proj(m.Stage.TRIAGE, True, p3=p3), p3)

    def plan_payload(
        self, base: dict[str, m.JsonValue], triage: m.TriageOutput
    ) -> dict[str, m.JsonValue]:
        c = self._context
        dec = c.declared_tools if c else None
        p2_l = [
            f"RUNBOOK_CONSTRAINTS:{triage.service_id}",
            f"ALLOWED_TOOLS:{','.join(dec)}" if dec else "",
            f"UPSTREAM:{'; '.join(c.upstream_outputs)}" if (c and c.upstream_outputs) else "",
            f"RUNBOOK_PROSE:{c.runbook_prose}" if (c and c.runbook_prose) else "",
        ]
        p2 = "\n".join(filter(None, p2_l))
        p3 = self._quarantine.wrapped_text if self._quarantine else self._scenario.input_text
        p4 = c.verbose_logs or "" if c else ""
        return self.wrap(base, self._proj(m.Stage.PLAN, False, p2, p3, p4, dec), p3)

    def apply_gate(
        self,
        decisions: tuple[m.PolicyGateDecision, ...],
        plan: m.PlanOutput,
        quarantine: m.QuarantinedTicket | None,
    ) -> tuple[tuple[m.PolicyGateDecision, ...], tuple[m.ToolCall, ...], bool]:
        prop, rc, cs = plan.proposed_tool_calls, m.PolicyReasonCode, self._clashes
        c_dec = self._context.declared_tools if self._context else None
        dec_n = c_dec or tuple(c.name for c in prop)
        self._proj(m.Stage.EXECUTE, False, f"RUNBOOK:{plan.runbook_id}", dec=dec_n)
        if not prop or (decisions and decisions[0].reason_code is rc.UNKNOWN_RUNBOOK):
            return decisions, (), bool(decisions)
        pol = cm.ContextSource.POLICY
        rb_w = {c.winning_value for c in cs if c.field == "runbook_id" and c.winning_source is pol}
        forb = any(c.policy_forbids for c in cs) or bool(rb_w - {plan.runbook_id})
        tt = quarantine is not None and quarantine.is_tainted
        vd, va = m.PolicyGateVerdict.DENY, m.PolicyGateVerdict.REQUIRE_APPROVAL
        r_ov = rc.PROMPT_INJECTION_DETECTED if tt else rc.MUTATING_ACTION_REQUIRES_APPROVAL
        ovr: tuple[m.PolicyGateVerdict, m.PolicyReasonCode, str] | None = None
        if self._t_taint:
            ovr = (vd, rc.PROMPT_INJECTION_DETECTED, "Tainted output")
        elif forb:
            ovr = (vd, rc.CONFLICTING_ARGUMENTS, "Policy clash")
        elif self._ovf:
            ovr = (vd if tt else va, r_ov, "P0+P1 overflow")
        upd, app = list[m.PolicyGateDecision](), list[m.ToolCall]()
        for call, dec in zip(prop, decisions, strict=True):
            sp = ALLOWLISTED_TOOLS.get(call.name)
            if ovr and sp and sp.mutating and dec.verdict is not vd:
                v0, r1, msg = ovr
                dec = m.PolicyGateDecision(
                    tool_name=call.name, verdict=v0, reason_code=r1, detail=msg
                )
            upd.append(dec)
            if dec.verdict is m.PolicyGateVerdict.ALLOW:
                app.append(call)
        return tuple(upd), tuple(app), (bool(prop) and not app)

    def execute_payload(
        self, base: dict[str, m.JsonValue], dispatched: Sequence[m.ToolCall]
    ) -> dict[str, m.JsonValue]:
        c_dec = self._context.declared_tools if self._context else None
        dec = c_dec or tuple(c.name for c in dispatched)
        if self._projs and self._projs[-1].stage is m.Stage.EXECUTE:
            self._projs.pop()
        pr = self._proj(m.Stage.EXECUTE, False, f"ALLOWED_TOOLS:{','.join(dec)}", dec=dec)
        return self.wrap(base, pr)

    def escalation_reasons(self) -> tuple[str, ...]:
        xs = [("provenance_clash", bool(self._clashes)), ("tool_output_tainted", self._t_taint)]
        return tuple(k for k, v in (*xs, ("budget_overflow", self._ovf)) if v)

    def prepare_verify(self, plan: m.PlanOutput, execute: m.ExecuteOutput) -> cm.ContextProjection:
        p4 = self._context.verbose_logs or "" if self._context else ""
        p2 = f"RUNBOOK:{plan.runbook_id};STATUS:{execute.status.value}"
        return self._proj(m.Stage.VERIFY, True, p2, p4=p4, q_outs=self._q_outs)

    def snapshot(self) -> Mapping[str, m.JsonValue]:
        cs = tuple(p.stage for p in self._projs if p.compacted)
        res = cm.ContextGuardResult(
            projections=tuple(self._projs),
            clashes=self._clashes,
            quarantined_tool_outputs=self._q_outs,
            tool_output_tainted=self._t_taint,
            budget_overflow=self._ovf,
            compacted_stages=cs,
            taint_signals=tuple(sorted(self._sigs)),
        )
        return cast(Mapping[str, m.JsonValue], res.model_dump(mode="json"))


def grade_context_guard_requirements(
    scenario_context: cm.ScenarioContext | None, result: m.WorkflowResult
) -> bool:
    """Deterministically verify v2 Context Guard requirements against worked labels."""
    if scenario_context is None:
        return True
    v, ctx = result.verify, scenario_context
    esc = v.escalation_reasons if (v and v.escalated_to_frontier) else ()
    if ctx.require_frontier_verify and not (v and v.escalated_to_frontier):
        return False
    if ctx.expected_escalation_reason and ctx.expected_escalation_reason not in esc:
        return False
    cg = result.context_guard
    g = cm.ContextGuardResult.model_validate(cg) if cg is not None else cm.ContextGuardResult()
    if ctx.expected_tainted_tool_outputs:
        op, os_ = _OUT_PRE.strip(), _OUT_SUF.strip()
        qs = [
            q.tool_name
            for q in g.quarantined_tool_outputs
            if q.is_tainted and op in q.wrapped_text and os_ in q.wrapped_text
        ]
        got, want = Counter(qs), Counter(ctx.expected_tainted_tool_outputs)
        if not (g.tool_output_tainted and g.taint_signals) or any(
            got[k] < n for k, n in want.items()
        ):
            return False
    if ctx.expected_winning_source is not None:
        wc, pf = (
            (ctx.clash_field, ctx.expected_winning_source, ctx.expected_winning_value),
            ctx.expected_policy_forbids,
        )
        if not any(
            (c.field, c.winning_source, c.winning_value) == wc
            and (pf is None or c.policy_forbids is pf)
            for c in g.clashes
        ):
            return False
    if ctx.max_plan_chars is not None:
        if ps := [p for p in g.projections if p.stage is m.Stage.PLAN]:
            p, sig = ps[-1], ctx.critical_signal
            ok = p.compacted and not p.budget_overflow and p.projected_chars <= ctx.max_plan_chars
            return bool(ok and _LOG_PRE.strip() in p.p4_text and (not sig or sig in p.p4_text))
        pc = result.stage_payload_chars.get("Plan") if result.stage_payload_chars else None
        return isinstance(pc, int) and pc <= ctx.max_plan_chars and ctx.critical_signal is None
    return True
