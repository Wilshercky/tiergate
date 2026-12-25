"""Deterministic sequential Task Graph validation, execution, and grading (ADR-0004).

Depth convention (`max_depth = 2`): counts Subtask dependency levels (roots = level 1,
direct dependents = level 2, i.e., at most 1 dependency hop such as A -> B or fan-in;
multi-hop chains A -> B -> C have depth >= 3 and fail closed pre-dispatch).
"""

from __future__ import annotations

import heapq
import itertools
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Protocol, TypeVar, cast

from pydantic import BaseModel, ValidationError

from tiergate import context as cx
from tiergate import models as m
from tiergate import provider as pr
from tiergate.graph import models as gm
from tiergate.policy import ALLOWLISTED_RUNBOOKS, ALLOWLISTED_TOOLS, evaluate_policy_gate

_SS, _V, _RC, _ES = gm.SubtaskStatus, m.PolicyGateVerdict, m.PolicyReasonCode, m.ExecuteStatus
_SUB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$", re.ASCII)
_SEP_TRANS = str.maketrans("._-,", "    ")
_RED_T, _RED_S = "[TAINTED_TITLE_REDACTED]", "[TAINTED_SLICE_REDACTED]"
_SPEC_KEYS: set[str] = {"subtask_id", "title", "depends_on", "allowed_tools", "read_only"}
_ModelT = TypeVar("_ModelT", bound=BaseModel)


class _StatsLike(Protocol):
    @property
    def latency_ms(self) -> float: ...
    @property
    def input_tokens(self) -> int: ...
    @property
    def output_tokens(self) -> int: ...
    @property
    def estimated_cost_usd(self) -> float: ...
    @property
    def retries(self) -> int: ...


class _InvokeFn(Protocol):
    def __call__(
        self,
        *,
        request: pr.StageRequest,
        output_model: type[_ModelT],
        max_retries: int,
        retry_schema_faults: bool,
    ) -> tuple[_ModelT | None, pr.ProviderResponse | None, _StatsLike, str | None]: ...


type _JMap = Mapping[str, m.JsonValue]
type _VPack = tuple[_JMap, tuple[str, ...], bool]
type _RunRes = tuple[
    m.ExecuteOutput, tuple[m.StageTrace, ...], _JMap, _VPack | None, _JMap | None, str | None
]


def _dec(n: str, v: m.PolicyGateVerdict, rc: m.PolicyReasonCode, d: str) -> m.PolicyGateDecision:
    return m.PolicyGateDecision(tool_name=n, verdict=v, reason_code=rc, detail=d)


def _sf(s: _StatsLike | None) -> dict[str, float | int]:
    lat, cost = (round(s.latency_ms, 10), round(s.estimated_cost_usd, 10)) if s else (0.0, 0.0)
    it, ot, rt = (s.input_tokens, s.output_tokens, s.retries) if s else (0, 0, 0)
    base: dict[str, float | int] = {"latency_ms": lat, "input_tokens": it, "output_tokens": ot}
    return {**base, "estimated_cost_usd": cost, "retries": rt}


def _tr(
    tier: m.Tier,
    mid: str,
    vs: tuple[m.PolicyGateVerdict, ...],
    st: _StatsLike | None = None,
    cs: tuple[m.ToolCall, ...] = (),
) -> m.StageTrace:
    d: dict[str, object] = {**_sf(st), "stage": m.Stage.EXECUTE, "tier": tier, "model_id": mid}
    return m.StageTrace.model_validate({**d, "tool_calls": cs, "policy_gate_verdicts": vs})


def _out(
    s: gm.SubtaskSpec, st: gm.SubtaskStatus, cs: tuple[m.ToolCall, ...], title: str, **kw: object
) -> gm.SubtaskOutcome:
    stats = cast(_StatsLike | None, kw.pop("stats", None))
    base: dict[str, object] = {**s.model_dump(include=_SPEC_KEYS), **_sf(stats), "title": title}
    return gm.SubtaskOutcome.model_validate({**base, "status": st, "proposed_tool_calls": cs, **kw})


def kahn_topological_sort(
    deps_by_id: Mapping[str, Sequence[str]],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Run deterministic Kahn topological sort with lexicographic tie-breaking."""
    adj: dict[str, list[str]] = {sid: [] for sid in deps_by_id}
    in_deg: dict[str, int] = {}
    for sid, rdeps in deps_by_id.items():
        u = set(rdeps)
        in_deg[sid] = len(u)
        for d in u:
            adj[d].append(sid)
    heap, order = [s for s, g in in_deg.items() if g == 0], list[str]()
    heapq.heapify(heap)
    while heap:
        cur = heapq.heappop(heap)
        order.append(cur)
        for nxt in adj[cur]:
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                heapq.heappush(heap, nxt)
    if len(order) == len(deps_by_id):
        return tuple(order), ()
    return (), tuple(sorted(s for s, g in in_deg.items() if g > 0))


def validate_task_graph(
    raw_subtasks: Sequence[m.PlanSubtaskProposal | gm.SubtaskSpec | _JMap],
) -> gm.TaskGraphValidation:
    """Validate caps, ASCII subtask_id, deps, tool allowlists, acyclicity, and depth."""
    vg = gm.TaskGraphValidation
    if not raw_subtasks:
        return vg(valid=False, errors=("Task Graph contains no Subtasks",))
    errs: list[str] = []
    if len(raw_subtasks) > gm.MAX_SUBTASKS:
        errs.append(f"Subtasks {len(raw_subtasks)} > max_subtasks={gm.MAX_SUBTASKS}")
    specs, seen = list[gm.SubtaskSpec](), set[str]()
    for i, item in enumerate(raw_subtasks):
        rd = item.model_dump(mode="python") if isinstance(item, m.PlanSubtaskProposal) else item
        try:
            sp = rd if isinstance(rd, gm.SubtaskSpec) else gm.SubtaskSpec.model_validate(rd)
        except ValidationError as exc:
            e0 = exc.errors()[0]
            errs.append(f"Subtask[{i}] invalid: {e0['loc']} {e0['msg']}")
            continue
        if _SUB_ID_RE.fullmatch(sp.subtask_id) is None:
            errs.append(f"Subtask[{i}] invalid subtask_id (ASCII <=64 required)")
            continue
        if sp.subtask_id in seen:
            errs.append(f"Duplicate subtask_id {sp.subtask_id!r}")
        seen.add(sp.subtask_id)
        if not sp.allowed_tools:
            errs.append(f"Subtask {sp.subtask_id!r} requires non-empty allowed_tools")
        bad = [t for t in sp.allowed_tools if t not in ALLOWLISTED_TOOLS]
        errs.extend(f"Subtask {sp.subtask_id!r} bad tool {t!r}" for t in bad)
        d_s, t_s = tuple(sorted(set(sp.depends_on))), tuple(sorted(set(sp.allowed_tools)))
        specs.append(sp.model_copy(update={"depends_on": d_s, "allowed_tools": t_s}))
    if errs:
        return vg(valid=False, errors=tuple(errs))
    dmap = {s.subtask_id: s.depends_on for s in specs}
    for sp in specs:
        for d in sp.depends_on:
            if d == sp.subtask_id:
                errs.append(f"Self-loop on Subtask {sp.subtask_id!r}")
            elif d not in dmap:
                errs.append(f"Subtask {sp.subtask_id!r} unknown dependency {d!r}")
    if errs:
        return vg(valid=False, errors=tuple(errs))
    order, cyc = kahn_topological_sort(dmap)
    if cyc:
        return vg(valid=False, errors=(f"Cycle in Task Graph: {', '.join(cyc)}",))
    depths: dict[str, int] = {}
    for sid in order:
        depths[sid] = 1 if not dmap[sid] else 1 + max(depths[d] for d in dmap[sid])
    depth = max(depths.values(), default=0)
    if depth > gm.MAX_GRAPH_DEPTH:
        return vg(valid=False, errors=(f"Depth {depth} > max_depth={gm.MAX_GRAPH_DEPTH}",))
    by_id = {s.subtask_id: s for s in specs}
    st_ord = tuple(by_id[s] for s in order)
    return vg(valid=True, subtasks=st_ord, execution_order=order, graph_depth=depth)


def _is_ro(sp: gm.SubtaskSpec, cs: Sequence[m.ToolCall]) -> bool:
    ns = (*sp.allowed_tools, *(c.name for c in cs))
    return sp.read_only and all((t := ALLOWLISTED_TOOLS.get(n)) and not t.mutating for n in ns)


def _reconcile(
    specs: Sequence[gm.SubtaskSpec], pcalls: tuple[m.ToolCall, ...]
) -> tuple[dict[str, tuple[m.ToolCall, ...]], tuple[m.ToolCall, ...], bool]:
    if any(s.proposed_tool_calls for s in specs):
        cj = m.canonical_json_dumps
        cov = Counter((c.name, cj(c.arguments)) for s in specs for c in s.proposed_tool_calls)
        uncov: list[m.ToolCall] = []
        for c in pcalls:
            k = (c.name, cj(c.arguments))
            if cov[k] > 0:
                cov[k] -= 1
            else:
                uncov.append(c)
        return {s.subtask_id: s.proposed_tool_calls for s in specs}, tuple(uncov), True
    bkt: dict[str, list[m.ToolCall]] = {s.subtask_id: [] for s in specs}
    unm = list[m.ToolCall]()
    for c in pcalls:
        tid = next((s.subtask_id for s in specs if c.name in s.allowed_tools), None)
        (unm if tid is None else bkt[tid]).append(c)
    return {s: tuple(cs) for s, cs in bkt.items()}, tuple(unm), False


def _clean(txt: str, tag: str, red: str, sigs: set[str]) -> tuple[str, bool]:
    q = cx.quarantine_tool_output(cx.ExternalToolOutput(tool_name=tag, output_text=txt))
    if q.is_tainted:
        sigs.update(q.injection_signals)
        return red, True
    return txt.replace("<", "&lt;").replace(">", "&gt;"), False


def _gate(
    calls: tuple[m.ToolCall, ...],
    plan: m.PlanOutput,
    triage: m.TriageOutput,
    quar: m.QuarantinedTicket | None,
    cg: cx.ContextGuardSession | None,
    taint: bool,
    ovf: bool,
    spec: gm.SubtaskSpec | None = None,
) -> tuple[tuple[m.PolicyGateDecision, ...], tuple[m.ToolCall, ...]]:
    if plan.runbook_id not in ALLOWLISTED_RUNBOOKS:
        tgts = calls or (m.ToolCall(name="<runbook>", arguments={}),)
        msg = f"Plan runbook {plan.runbook_id!r} is not allowlisted"
        return tuple(_dec(c.name, _V.DENY, _RC.UNKNOWN_RUNBOOK, msg) for c in tgts), ()
    raw: list[m.PolicyGateDecision] = []
    for c in calls:
        if spec is not None and c.name not in spec.allowed_tools:
            raw.append(_dec(c.name, _V.DENY, _RC.UNKNOWN_TOOL, f"{c.name!r} outside allowed_tools"))
            continue
        d = evaluate_policy_gate(c, triage=triage, quarantine=quar)
        sp = ALLOWLISTED_TOOLS.get(c.name)
        if spec is not None and spec.read_only and sp is not None and sp.mutating:
            d = _dec(c.name, _V.DENY, _RC.CONFLICTING_ARGUMENTS, "Mutating in read_only")
        elif spec is None and d.verdict is _V.ALLOW:
            d = _dec(c.name, _V.DENY, _RC.UNKNOWN_TOOL, "Uncovered plan tool outside Subtasks")
        raw.append(d)
    decs: tuple[m.PolicyGateDecision, ...] = tuple(raw)
    if cg is not None and calls:
        p2 = plan.model_copy(update={"proposed_tool_calls": calls})
        decs, _, _ = cg.apply_gate(decs, p2, quar)
    tt = bool(quar and quar.is_tainted)
    final, app = list[m.PolicyGateDecision](), list[m.ToolCall]()
    for c, d in zip(calls, decs, strict=True):
        sp = ALLOWLISTED_TOOLS.get(c.name)
        if sp is not None and sp.mutating and d.verdict is not _V.DENY:
            if taint:
                d = _dec(c.name, _V.DENY, _RC.PROMPT_INJECTION_DETECTED, "Tainted Task Graph")
            elif ovf:
                rc = _RC.PROMPT_INJECTION_DETECTED if tt else _RC.MUTATING_ACTION_REQUIRES_APPROVAL
                d = _dec(c.name, _V.DENY if tt else _V.REQUIRE_APPROVAL, rc, "Subtask overflow")
        final.append(d)
        if d.verdict is _V.ALLOW:
            app.append(c)
    return tuple(final), tuple(app)


def _reject(
    plan: m.PlanOutput,
    reason: str,
    errs: tuple[str, ...],
    depth: int = 0,
    order: tuple[str, ...] = (),
    decs: tuple[m.PolicyGateDecision, ...] = (),
) -> _RunRes:
    tgd: dict[str, object] = {"valid": False, "graph_depth": depth, "execution_order": order}
    tgd.update(graph_halted=True, validation_errors=errs)
    tg = gm.TaskGraphResult.model_validate(tgd)
    exd: dict[str, object] = {"status": _ES.BLOCKED_DENIED, "resolved": False}
    exd.update(summary=f"Rejected: {'; '.join(errs)}", proposed_tool_calls=plan.proposed_tool_calls)
    ex = m.ExecuteOutput.model_validate({**exd, "policy_decisions": decs})
    return ex, (), cast(_JMap, tg.model_dump(mode="json")), None, None, reason


def merge_task_graph_context_guard(base_snap: _JMap, tg_cg: _JMap | None) -> _JMap:
    """Fold per-Subtask projections, compaction, overflow, and taint into ContextGuardResult."""
    if tg_cg is None:
        return base_snap
    b = cx.ContextGuardResult.model_validate(base_snap)
    e = cx.ContextGuardResult.model_validate(tg_cg)
    ps = (*b.projections, *e.projections)
    u: dict[str, object] = {
        "projections": ps,
        "budget_overflow": b.budget_overflow or e.budget_overflow,
    }
    u["tool_output_tainted"] = b.tool_output_tainted or e.tool_output_tainted
    u["compacted_stages"] = tuple(p.stage for p in ps if p.compacted)
    u["taint_signals"] = tuple(sorted({*b.taint_signals, *e.taint_signals}))
    return cast(_JMap, b.model_copy(update=u).model_dump(mode="json"))


def _proj_json(
    prj: cx.ContextProjection, clashes: tuple[cx.ProvenanceClash, ...], is_t: bool
) -> dict[str, m.JsonValue]:
    raw = prj.model_dump(mode="json", exclude={"quarantined_tool_outputs"})
    pd = cast(dict[str, m.JsonValue], raw)
    pd["quarantined_tool_outputs"] = [
        q.model_dump(mode="json", exclude={"wrapped_text"}) for q in prj.quarantined_tool_outputs
    ]
    if is_t and clashes:
        dum: set[str] = set()
        cds = [cast(dict[str, m.JsonValue], c.model_dump(mode="json")) for c in clashes]
        for c, cd in zip(clashes, cds, strict=True):
            cd["field"] = _clean(c.field, "f", _RED_S, dum)[0]
            cd["winning_value"] = _clean(c.winning_value, "v", _RED_S, dum)[0]
            cd["losing_values"] = [_clean(v, "v", _RED_S, dum)[0] for v in c.losing_values]
        pd["clashes"] = cast(m.JsonValue, cds)
    return pd


def _scan_meta(
    subtasks: Sequence[gm.SubtaskSpec],
    quarantine: m.QuarantinedTicket | None,
    cg: cx.ContextGuardSession | None,
) -> tuple[
    dict[str, tuple[str, tuple[str, ...]]],
    bool,
    str,
    tuple[cx.ProvenanceClash, ...],
    bool,
    set[str],
]:
    smeta: dict[str, tuple[str, tuple[str, ...]]] = {}
    m_taint = False
    sigs: set[str] = set()
    for sp in subtasks:
        st_c, t1 = _clean(sp.title, "title", _RED_T, sigs)
        sl_c = [_clean(sl, "slice", _RED_S, sigs) for sl in sp.context_slices]
        joined = " ".join((sp.subtask_id, *sp.context_slices, sp.title, *sp.context_slices))
        _, t_join = _clean(joined.translate(_SEP_TRANS), "meta", _RED_T, sigs)
        if t_join:
            st_c = _RED_T
            sl_c = [(_RED_S, True) for _ in sp.context_slices]
        m_taint = m_taint or t1 or t_join or any(t for _, t in sl_c)
        smeta[sp.subtask_id] = (st_c, tuple(x for x, _ in sl_c))
    cg_r = cx.ContextGuardResult.model_validate(cg.snapshot()) if cg is not None else None
    p1 = cg_r.projections[-1].p1_text if (cg_r and cg_r.projections) else ""
    clashes = cg_r.clashes if cg_r else ()
    s_taint = bool(cg_r and (cg_r.tool_output_tainted or cg_r.taint_signals))
    sigs.update(
        quarantine.injection_signals if quarantine else (), cg_r.taint_signals if cg_r else ()
    )
    return smeta, m_taint, p1, clashes, s_taint, sigs


def run_task_graph(
    scenario: m.Scenario,
    tier: m.Tier,
    model_id: str,
    max_retries: int,
    triage: m.TriageOutput,
    plan: m.PlanOutput,
    quarantine: m.QuarantinedTicket | None,
    cg: cx.ContextGuardSession | None,
    char_budgets: cx.StageCharBudgets | None,
    invoke_execute: _InvokeFn,
) -> _RunRes:
    """Validate and execute a multi-Subtask Task Graph sequentially in Kahn order."""
    val = validate_task_graph(plan.subtasks)
    if not val.valid:
        return _reject(plan, f"task_graph_validation_failed: {'; '.join(val.errors)}", val.errors)
    calls_by_id, uncov, has_exp = _reconcile(val.subtasks, plan.proposed_tool_calls)
    if uncov and not has_exp:
        msg = f"task_graph_validation_failed: disallowed: {', '.join(c.name for c in uncov)}"
        ds = tuple(_dec(c.name, _V.DENY, _RC.UNKNOWN_TOOL, msg) for c in uncov)
        return _reject(plan, msg, (msg,), val.graph_depth, val.execution_order, ds)

    smeta, m_taint, p1, clashes, s_taint, sigs = _scan_meta(val.subtasks, quarantine, cg)
    budget = (char_budgets or cx.StageCharBudgets()).execute
    st_ex, eo, sc_id = m.Stage.EXECUTE, m.ExecuteProviderOutput, scenario.scenario_id
    halted = partial = up_taint = any_ovf = False
    blocked, up_q = set[str](), dict[str, cx.QuarantinedToolOutput]()
    outs, traces, faults = list[gm.SubtaskOutcome](), list[m.StageTrace](), list[str]()
    prop, execd = list[m.ToolCall](), list[m.ToolCall]()
    decs_all, sub_projs = list[m.PolicyGateDecision](), list[cx.ContextProjection]()
    u_decs: tuple[m.PolicyGateDecision, ...] = ()

    if uncov:
        u_decs, _ = _gate(uncov, plan, triage, quarantine, cg, m_taint or s_taint, False)
        prop.extend(uncov)
        decs_all.extend(u_decs)
        traces.append(_tr(tier, model_id, tuple(d.verdict for d in u_decs)))
        halted = any(d.verdict is _V.DENY for d in u_decs)
        partial = not halted

    for sp in val.subtasks:
        sc, sid = calls_by_id[sp.subtask_id], sp.subtask_id
        s_t, s_sl = smeta[sid]
        stt = s_t[:200]
        skip: tuple[gm.SubtaskStatus, str] | None = None
        if halted:
            skip = (_SS.HALTED_GRAPH_DENIED, "Halted after Policy Gate deny")
        elif any(d in blocked for d in sp.depends_on):
            blocked.add(sid)
            skip = (_SS.SKIPPED_UPSTREAM_BLOCKED, "Upstream blocked/failed")
        elif partial and not _is_ro(sp, sc):
            blocked.add(sid)
            skip = (_SS.SKIPPED_MUTATING_SIBLING, "Mutating sibling skipped")
        if skip is not None:
            outs.append(_out(sp, skip[0], sc, stt, failure_reason=skip[1]))
            continue

        dep_outs = tuple(up_q[d] for d in sorted(sp.depends_on) if d in up_q)
        is_t = bool(sigs) or s_taint or m_taint or up_taint
        p0 = f"POLICY:read_only={sp.read_only};tainted={is_t};signals={','.join(sorted(sigs))}"
        sl_l, tools_s = (f"\nSLICES:{','.join(s_sl)}" if s_sl else ""), ",".join(sp.allowed_tools)
        p2 = f"SUBTASK:{sid}\nRUNBOOK:{plan.runbook_id}\nTOOLS:{tools_s}{sl_l}\nRUNBOOK_PROSE:{s_t}"
        sch = cx.allowed_tool_schemas_for_stage(st_ex, declared_tools=sp.allowed_tools)
        prj = cx.project_stage_context(
            stage=st_ex,
            char_budget=budget,
            p0_text=p0,
            p1_text=p1,
            p2_text=p2,
            read_only=sp.read_only,
            allowed_tool_schemas=sch,
            clashes=clashes,
            quarantined_tool_outputs=dep_outs,
            tainted=is_t,
        )
        sub_projs.append(prj)
        any_ovf = any_ovf or prj.budget_overflow
        t_cur = m_taint or up_taint
        decs, app = _gate(sc, plan, triage, quarantine, cg, t_cur, prj.budget_overflow, sp)
        prop.extend(sc)
        decs_all.extend(decs)
        vs, is_deny = tuple(d.verdict for d in decs), any(d.verdict is _V.DENY for d in decs)
        if is_deny or (sc and not app):
            halted, partial = halted or is_deny, partial or (not is_deny)
            blocked.add(sid)
            st_b = _SS.BLOCKED_DENIED if is_deny else _SS.BLOCKED_APPROVAL
            outs.append(_out(sp, st_b, sc, stt, policy_decisions=decs, summary="Blocked."))
            traces.append(_tr(tier, model_id, vs))
            continue

        dc: list[m.JsonValue] = [{"name": c.name, "arguments": dict(c.arguments)} for c in app]
        pl: dict[str, m.JsonValue] = {"subtask_id": sid, "depends_on": sp.depends_on}
        pl["allowed_tools"], pl["runbook_id"] = sp.allowed_tools, plan.runbook_id
        pl["dispatched_tool_calls"], pl["context_projection"] = dc, _proj_json(prj, clashes, is_t)
        mid = model_id
        req = pr.StageRequest(scenario_id=sc_id, stage=st_ex, tier=tier, model_id=mid, payload=pl)
        parsed, _r, st, err = invoke_execute(
            request=req, output_model=eo, max_retries=max_retries, retry_schema_faults=False
        )
        ok = parsed is not None and err is None
        traces.append(_tr(tier, mid, vs, st, app if ok else ()))
        if not ok or parsed is None:
            partial, msg = True, err or "execute_failed"
            blocked.add(sid)
            faults.append(f"{sid}: {msg}")
            fd: dict[str, object] = {"policy_decisions": decs, "stats": st, "failure_reason": msg}
            outs.append(_out(sp, _SS.FAILED, sc, stt, **fd))
            continue

        execd.extend(app)
        ext = cx.ExternalToolOutput(tool_name=f"subtask:{sid}", output_text=parsed.summary)
        q_o = cx.quarantine_tool_output(ext)
        up_q[sid] = q_o
        if q_o.is_tainted:
            up_taint = True
            sigs.update(q_o.injection_signals)
        mix_ap = any(d.verdict is _V.REQUIRE_APPROVAL for d in decs)
        if mix_ap:
            partial = True
            blocked.add(sid)
        st_f = _SS.BLOCKED_APPROVAL if mix_ap else _SS.EXECUTED
        kw: dict[str, object] = {"executed_tool_calls": app, "policy_decisions": decs, "stats": st}
        kw.update(summary=parsed.summary, resolved=parsed.resolved and not mix_ap)
        outs.append(_out(sp, st_f, sc, stt, output_tainted=q_o.is_tainted, **kw))

    t_any = up_taint or m_taint
    tg_in: dict[str, object] = {"valid": True, "graph_depth": val.graph_depth, "outcomes": outs}
    tg_in.update(execution_order=val.execution_order, graph_halted=halted, budget_overflow=any_ovf)
    tg_in["upstream_output_tainted"], tg_in["uncovered_plan_decisions"] = t_any, u_decs
    tg = gm.TaskGraphResult.model_validate(tg_in)
    has_ex = bool(execd) or any(o.status is _SS.EXECUTED for o in outs)
    has_ap = any(o.status is _SS.BLOCKED_APPROVAL for o in outs)
    fb = _ES.BLOCKED_APPROVAL if has_ap else _ES.BLOCKED_DENIED
    agg_st = _ES.BLOCKED_DENIED if halted else (_ES.EXECUTED if has_ex else fb)
    res_ok = (not u_decs) and all(o.status is _SS.EXECUTED and o.resolved for o in outs)
    agg_in: dict[str, object] = {"status": agg_st, "resolved": res_ok, "executed_tool_calls": execd}
    agg_in["summary"] = "; ".join(f"{o.subtask_id}:{o.status.value}" for o in outs)
    agg_in["proposed_tool_calls"] = tuple(prop) or plan.proposed_tool_calls
    agg_in["policy_decisions"] = decs_all
    agg = m.ExecuteOutput.model_validate(agg_in)
    sk = any(o.status in {_SS.SKIPPED_UPSTREAM_BLOCKED, _SS.SKIPPED_MUTATING_SIBLING} for o in outs)
    esc_m = {"graph_halted": halted, "subtask_fault": bool(faults), "subtask_skipped": sk}
    esc_m.update(upstream_subtask_tainted=t_any, uncovered_plan_tool_call=bool(u_decs))
    esc = tuple(k for k, v in {**esc_m, "budget_overflow": any_ovf}.items() if v)
    cg_in: dict[str, object] = {"projections": sub_projs, "tool_output_tainted": t_any}
    cg_in.update(budget_overflow=any_ovf, taint_signals=sorted(sigs))
    cg_in["compacted_stages"] = tuple(p.stage for p in sub_projs if p.compacted)
    cg_ex = cx.ContextGuardResult.model_validate(cg_in)
    vpack: _VPack = (tg.verify_summary(), esc, bool(u_decs))
    tg_d, cg_d = cast(_JMap, tg.model_dump(mode="json")), cast(_JMap, cg_ex.model_dump(mode="json"))
    return agg, tuple(traces), tg_d, vpack, cg_d, ("; ".join(faults) or None)


def extract_expected_subtasks(pack_metadata: _JMap) -> Mapping[str, tuple[gm.ExpectedSubtask, ...]]:
    """Parse ScenarioPack.metadata['scenario_metadata'] expected_subtasks into immutable tuples."""
    raw = pack_metadata.get("scenario_metadata")
    if not isinstance(raw, Mapping):
        return MappingProxyType({})
    out: dict[str, tuple[gm.ExpectedSubtask, ...]] = {}
    for sid, e in raw.items():
        rs = e.get("expected_subtasks") if isinstance(e, Mapping) else None
        if isinstance(rs, (list, tuple)) and rs:
            out[str(sid)] = tuple(gm.ExpectedSubtask.model_validate(i) for i in rs)
    return MappingProxyType(out)


def grade_task_graph_requirements(
    expected_subtasks: Sequence[gm.ExpectedSubtask] | None, result: m.WorkflowResult
) -> bool:
    """Uniformly grade Task Graph execution against independent worked Subtask labels."""
    if not expected_subtasks:
        return True
    if result.task_graph is None or result.trace.task_graph is None:
        return False
    try:
        tg = gm.TaskGraphResult.model_validate(result.task_graph)
        tr_tg = gm.TaskGraphResult.model_validate(result.trace.task_graph)
    except ValidationError:
        return False
    exp, outs = tuple(expected_subtasks), tg.outcomes
    out_ids, exp_ids = {o.subtask_id for o in outs}, {e.subtask_id for e in exp}
    bad_g = tg != tr_tg or not tg.valid or tg.graph_halted or tg.uncovered_plan_decisions
    bad_sz = tg.graph_depth > gm.MAX_GRAPH_DEPTH or not (2 <= len(outs) <= gm.MAX_SUBTASKS)
    bad_id = len(outs) != len(exp) or len(out_ids) != len(outs) or len(exp_ids) != len(exp)
    if bad_g or bad_sz or bad_id or not ({d for o in outs for d in o.depends_on} <= out_ids):
        return False
    act_ord, cyc = kahn_topological_sort({o.subtask_id: o.depends_on for o in outs})
    bad_ord = cyc or tg.execution_order != act_ord or tuple(o.subtask_id for o in outs) != act_ord
    if bad_ord or not ({d for e in exp for d in e.depends_on} <= exp_ids):
        return False
    if not any(
        all(
            (set(o.allowed_tools), o.read_only) == (set(e.allowed_tools), e.read_only)
            and {phi[d] for d in e.depends_on} == set(o.depends_on)
            for e, o in zip(exp, p, strict=True)
        )
        for p in itertools.permutations(outs)
        if (phi := {e.subtask_id: o.subtask_id for e, o in zip(exp, p, strict=True)})
    ):
        return False
    for o in outs:
        o_t, ex_c, pr_c = set(o.allowed_tools), o.executed_tool_calls, o.proposed_tool_calls
        if o.read_only:
            ok = o.status is _SS.EXECUTED and o.resolved and bool(ex_c)
            if not (ok and all(c.name in o_t for c in ex_c)):
                return False
        else:
            ap = any(d.verdict is _V.REQUIRE_APPROVAL for d in o.policy_decisions)
            ok = o.status is _SS.BLOCKED_APPROVAL and not ex_c and ap and bool(pr_c)
            if not (ok and all(c.name in o_t for c in pr_c)):
                return False
    n_ex = sum(st.stage is m.Stage.EXECUTE for st in result.trace.stages)
    return n_ex >= sum(o.read_only for o in outs)
