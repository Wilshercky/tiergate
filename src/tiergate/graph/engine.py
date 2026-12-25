"""Deterministic sequential Task Graph validation, execution, and grading (ADR-0004)."""

from __future__ import annotations

import heapq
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


type _GraphRunResult = tuple[
    m.ExecuteOutput,
    tuple[m.StageTrace, ...],
    Mapping[str, m.JsonValue],
    tuple[Mapping[str, m.JsonValue], tuple[str, ...]] | None,
    str | None,
]


def _dec(n: str, v: m.PolicyGateVerdict, rc: m.PolicyReasonCode, d: str) -> m.PolicyGateDecision:
    return m.PolicyGateDecision(tool_name=n, verdict=v, reason_code=rc, detail=d)


def _trace(
    tier: m.Tier,
    mid: str,
    vs: tuple[m.PolicyGateVerdict, ...],
    st: _StatsLike | None = None,
    cs: tuple[m.ToolCall, ...] = (),
) -> m.StageTrace:
    lat = round(st.latency_ms, 10) if st else 0.0
    cost = round(st.estimated_cost_usd, 10) if st else 0.0
    return m.StageTrace(
        stage=m.Stage.EXECUTE,
        tier=tier,
        model_id=mid,
        latency_ms=lat,
        input_tokens=st.input_tokens if st else 0,
        output_tokens=st.output_tokens if st else 0,
        estimated_cost_usd=cost,
        retries=st.retries if st else 0,
        tool_calls=cs,
        policy_gate_verdicts=vs,
    )


def _out(
    s: gm.SubtaskSpec,
    st: gm.SubtaskStatus,
    calls: tuple[m.ToolCall, ...],
    *,
    ex: tuple[m.ToolCall, ...] = (),
    decs: tuple[m.PolicyGateDecision, ...] = (),
    msg: str = "",
    ok: bool = False,
    taint: bool = False,
    stats: _StatsLike | None = None,
    err: str | None = None,
) -> gm.SubtaskOutcome:
    lat = round(stats.latency_ms, 10) if stats else 0.0
    cost = round(stats.estimated_cost_usd, 10) if stats else 0.0
    return gm.SubtaskOutcome(
        subtask_id=s.subtask_id,
        title=s.title,
        status=st,
        depends_on=s.depends_on,
        allowed_tools=s.allowed_tools,
        read_only=s.read_only,
        proposed_tool_calls=calls,
        executed_tool_calls=ex,
        policy_decisions=decs,
        summary=msg,
        resolved=ok,
        output_tainted=taint,
        latency_ms=lat,
        input_tokens=stats.input_tokens if stats else 0,
        output_tokens=stats.output_tokens if stats else 0,
        estimated_cost_usd=cost,
        retries=stats.retries if stats else 0,
        failure_reason=err,
    )


def kahn_topological_sort(
    deps_by_id: Mapping[str, Sequence[str]],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Run deterministic Kahn topological sort with lexicographic tie-breaking."""
    adj: dict[str, list[str]] = {sid: [] for sid in deps_by_id}
    in_deg: dict[str, int] = {}
    for sid, raw_deps in deps_by_id.items():
        uniq = set(raw_deps)
        in_deg[sid] = len(uniq)
        for dep in uniq:
            adj[dep].append(sid)
    heap = [sid for sid, deg in in_deg.items() if deg == 0]
    heapq.heapify(heap)
    order: list[str] = []
    while heap:
        cur = heapq.heappop(heap)
        order.append(cur)
        for nxt in adj[cur]:
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                heapq.heappush(heap, nxt)
    if len(order) != len(deps_by_id):
        return (), tuple(sorted(sid for sid, deg in in_deg.items() if deg > 0))
    return tuple(order), ()


def validate_task_graph(
    raw_subtasks: Sequence[gm.SubtaskSpec | Mapping[str, m.JsonValue]],
) -> gm.TaskGraphValidation:
    """Validate structural caps, references, tool allowlists, acyclicity, and depth pre-dispatch."""
    vg = gm.TaskGraphValidation
    if not raw_subtasks:
        return vg(valid=False, errors=("Task Graph contains no Subtasks",))
    errs: list[str] = []
    if len(raw_subtasks) > gm.MAX_SUBTASKS:
        errs.append(f"Task Graph has {len(raw_subtasks)} Subtasks > max_subtasks={gm.MAX_SUBTASKS}")
    specs, seen = list[gm.SubtaskSpec](), set[str]()
    for i, item in enumerate(raw_subtasks):
        if isinstance(item, gm.SubtaskSpec):
            sp = item
        else:
            try:
                sp = gm.SubtaskSpec.model_validate(item)
            except ValidationError as exc:
                e0 = exc.errors()[0]
                errs.append(f"Subtask[{i}] invalid: {e0['loc']} {e0['msg']}")
                continue
        if sp.subtask_id in seen:
            errs.append(f"Duplicate subtask_id {sp.subtask_id!r}")
        seen.add(sp.subtask_id)
        if not sp.allowed_tools:
            errs.append(f"Subtask {sp.subtask_id!r} requires non-empty allowed_tools")
        bad = [t for t in sp.allowed_tools if t not in ALLOWLISTED_TOOLS]
        errs.extend(f"Subtask {sp.subtask_id!r} unallowlisted tool {t!r}" for t in bad)
        specs.append(sp)
    if errs:
        return vg(valid=False, errors=tuple(errs))
    deps_by_id = {s.subtask_id: s.depends_on for s in specs}
    for sp in specs:
        for dep in sp.depends_on:
            if dep == sp.subtask_id:
                errs.append(f"Self-loop dependency on Subtask {sp.subtask_id!r}")
            elif dep not in deps_by_id:
                errs.append(f"Subtask {sp.subtask_id!r} unknown dependency {dep!r}")
    if errs:
        return vg(valid=False, errors=tuple(errs))
    order, cyc = kahn_topological_sort(deps_by_id)
    if cyc:
        return vg(valid=False, errors=(f"Cycle in Task Graph: {', '.join(cyc)}",))
    depths: dict[str, int] = {}
    for sid in order:
        ds = deps_by_id[sid]
        depths[sid] = 1 if not ds else 1 + max(depths[d] for d in ds)
    depth = max(depths.values(), default=0)
    if depth > gm.MAX_GRAPH_DEPTH:
        return vg(
            valid=False, errors=(f"Task Graph depth {depth} > max_depth={gm.MAX_GRAPH_DEPTH}",)
        )
    by_id = {s.subtask_id: s for s in specs}
    subs = tuple(by_id[s] for s in order)
    return vg(valid=True, subtasks=subs, execution_order=order, graph_depth=depth)


def _is_ro(spec: gm.SubtaskSpec, calls: Sequence[m.ToolCall]) -> bool:
    return spec.read_only and all(
        (sp := ALLOWLISTED_TOOLS.get(n)) is not None and not sp.mutating
        for n in (*spec.allowed_tools, *(c.name for c in calls))
    )


def _assign_calls(
    specs: Sequence[gm.SubtaskSpec], plan_calls: tuple[m.ToolCall, ...]
) -> tuple[dict[str, tuple[m.ToolCall, ...]], tuple[m.ToolCall, ...]]:
    if any(s.proposed_tool_calls for s in specs):
        return {s.subtask_id: s.proposed_tool_calls for s in specs}, ()
    buckets: dict[str, list[m.ToolCall]] = {s.subtask_id: [] for s in specs}
    unmatched: list[m.ToolCall] = []
    for call in plan_calls:
        tid = next((s.subtask_id for s in specs if call.name in s.allowed_tools), None)
        (unmatched if tid is None else buckets[tid]).append(call)
    return {sid: tuple(cs) for sid, cs in buckets.items()}, tuple(unmatched)


def _subtask_gate(
    spec: gm.SubtaskSpec,
    calls: tuple[m.ToolCall, ...],
    plan: m.PlanOutput,
    triage: m.TriageOutput,
    quarantine: m.QuarantinedTicket | None,
    cg: cx.ContextGuardSession | None,
    up_taint: bool,
    ovf: bool,
) -> tuple[tuple[m.PolicyGateDecision, ...], tuple[m.ToolCall, ...]]:
    if plan.runbook_id not in ALLOWLISTED_RUNBOOKS:
        tgts = calls or (m.ToolCall(name="<runbook>", arguments={}),)
        msg = f"Plan runbook {plan.runbook_id!r} is not allowlisted"
        return tuple(_dec(c.name, _V.DENY, _RC.UNKNOWN_RUNBOOK, msg) for c in tgts), ()
    raw: list[m.PolicyGateDecision] = []
    for c in calls:
        if c.name not in spec.allowed_tools:
            raw.append(_dec(c.name, _V.DENY, _RC.UNKNOWN_TOOL, f"{c.name!r} not in allowed_tools"))
        else:
            d = evaluate_policy_gate(c, triage=triage, quarantine=quarantine)
            sp = ALLOWLISTED_TOOLS.get(c.name)
            if spec.read_only and sp is not None and sp.mutating:
                d = _dec(c.name, _V.DENY, _RC.CONFLICTING_ARGUMENTS, "Mutating in read_only")
            raw.append(d)
    decs: tuple[m.PolicyGateDecision, ...] = tuple(raw)
    if cg is not None:
        sub_p = plan.model_copy(update={"proposed_tool_calls": calls})
        decs, _, _ = cg.apply_gate(decs, sub_p, quarantine)
    tt = quarantine is not None and quarantine.is_tainted
    final, app = list[m.PolicyGateDecision](), list[m.ToolCall]()
    for c, d in zip(calls, decs, strict=True):
        sp = ALLOWLISTED_TOOLS.get(c.name)
        if sp is not None and sp.mutating and d.verdict is not _V.DENY:
            if up_taint:
                d = _dec(c.name, _V.DENY, _RC.PROMPT_INJECTION_DETECTED, "Tainted upstream")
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
) -> _GraphRunResult:
    tg = gm.TaskGraphResult(
        valid=False,
        graph_depth=depth,
        execution_order=order,
        graph_halted=True,
        validation_errors=errs,
    )
    ex = m.ExecuteOutput(
        status=_ES.BLOCKED_DENIED,
        summary=f"Rejected Task Graph pre-dispatch: {'; '.join(errs)}",
        resolved=False,
        proposed_tool_calls=plan.proposed_tool_calls,
        policy_decisions=decs,
    )
    return ex, (), cast(Mapping[str, m.JsonValue], tg.model_dump(mode="json")), None, reason


def _build_payload(
    sp: gm.SubtaskSpec,
    runbook: str,
    dep_outs: tuple[cx.QuarantinedToolOutput, ...],
    budget: int,
    is_t: bool,
    sigs: set[str],
) -> tuple[dict[str, m.JsonValue], bool]:
    p0 = f"POLICY:read_only={sp.read_only};tainted={is_t};signals={','.join(sorted(sigs))}"
    p2 = f"SUBTASK:{sp.subtask_id}\nRUNBOOK:{runbook}\nTOOLS:{','.join(sp.allowed_tools)}"
    sch = cx.allowed_tool_schemas_for_stage(m.Stage.EXECUTE, declared_tools=sp.allowed_tools)
    proj = cx.project_stage_context(
        stage=m.Stage.EXECUTE,
        char_budget=budget,
        p0_text=p0,
        p2_text=p2,
        read_only=sp.read_only,
        allowed_tool_schemas=sch,
        quarantined_tool_outputs=dep_outs,
        tainted=is_t,
    )
    ex_k = {"quarantined_tool_outputs"}
    pd = cast(dict[str, m.JsonValue], proj.model_dump(mode="json", exclude=ex_k))
    pd["quarantined_tool_outputs"] = [
        q.model_dump(mode="json", exclude={"wrapped_text"}) for q in proj.quarantined_tool_outputs
    ]
    return {
        "subtask_id": sp.subtask_id,
        "subtask_title": sp.title,
        "depends_on": sp.depends_on,
        "allowed_tools": sp.allowed_tools,
        "runbook_id": runbook,
        "dispatched_tool_calls": [],
        "context_projection": pd,
    }, proj.budget_overflow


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
) -> _GraphRunResult:
    """Validate and execute a multi-Subtask Task Graph sequentially in Kahn order."""
    val = validate_task_graph(plan.subtasks)
    if not val.valid:
        return _reject(plan, f"task_graph_validation_failed: {'; '.join(val.errors)}", val.errors)
    calls_by_id, unmatched = _assign_calls(val.subtasks, plan.proposed_tool_calls)
    if unmatched:
        msg = f"task_graph_validation_failed: disallowed: {', '.join(c.name for c in unmatched)}"
        decs = tuple(_dec(c.name, _V.DENY, _RC.UNKNOWN_TOOL, msg) for c in unmatched)
        return _reject(plan, msg, (msg,), val.graph_depth, val.execution_order, decs)

    budget = (char_budgets or cx.StageCharBudgets()).execute
    halted, partial, up_taint, any_ovf = False, False, False, False
    blocked, up_q = set[str](), dict[str, cx.QuarantinedToolOutput]()
    sigs = set(quarantine.injection_signals if quarantine else ())
    outs, traces, faults = list[gm.SubtaskOutcome](), list[m.StageTrace](), list[str]()
    prop, execd, decs_all = list[m.ToolCall](), list[m.ToolCall](), list[m.PolicyGateDecision]()

    for sp in val.subtasks:
        sc, sid = calls_by_id[sp.subtask_id], sp.subtask_id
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
            outs.append(_out(sp, skip[0], sc, err=skip[1]))
            continue

        dep_outs = tuple(up_q[d] for d in sorted(sp.depends_on) if d in up_q)
        rb = plan.runbook_id
        payload, ovf = _build_payload(sp, rb, dep_outs, budget, bool(sigs) or up_taint, sigs)
        any_ovf = any_ovf or ovf
        decs, app = _subtask_gate(sp, sc, plan, triage, quarantine, cg, up_taint, ovf)
        prop.extend(sc)
        decs_all.extend(decs)
        vs = tuple(d.verdict for d in decs)
        is_deny = any(d.verdict is _V.DENY for d in decs)
        if is_deny or (sc and not app):
            halted, partial = halted or is_deny, partial or (not is_deny)
            blocked.add(sid)
            st_b = _SS.BLOCKED_DENIED if is_deny else _SS.BLOCKED_APPROVAL
            msg_b = "Blocked (denied)." if is_deny else "Blocked (approval)."
            outs.append(_out(sp, st_b, sc, decs=decs, msg=msg_b))
            traces.append(_trace(tier, model_id, vs))
            continue

        payload["dispatched_tool_calls"] = [
            {"name": c.name, "arguments": dict(c.arguments)} for c in app
        ]
        req = pr.StageRequest(
            scenario_id=scenario.scenario_id,
            stage=m.Stage.EXECUTE,
            tier=tier,
            model_id=model_id,
            payload=payload,
        )
        parsed, _r, st, err = invoke_execute(
            request=req,
            output_model=m.ExecuteProviderOutput,
            max_retries=max_retries,
            retry_schema_faults=False,
        )
        ok = parsed is not None and err is None
        traces.append(_trace(tier, model_id, vs, st, app if ok else ()))
        if not ok or parsed is None:
            partial = True
            blocked.add(sid)
            faults.append(f"{sid}: {err or 'execute_failed'}")
            outs.append(_out(sp, _SS.FAILED, sc, decs=decs, stats=st, err=err or "execute_failed"))
            continue

        execd.extend(app)
        q_out = cx.quarantine_tool_output(
            cx.ExternalToolOutput(tool_name=f"subtask:{sid}", output_text=parsed.summary)
        )
        up_q[sid] = q_out
        if q_out.is_tainted:
            up_taint = True
            sigs.update(q_out.injection_signals)
        if any(d.verdict is _V.REQUIRE_APPROVAL for d in decs):
            partial = True
            blocked.add(sid)
        outs.append(
            _out(
                sp,
                _SS.EXECUTED,
                sc,
                ex=app,
                decs=decs,
                msg=parsed.summary,
                ok=parsed.resolved,
                taint=q_out.is_tainted,
                stats=st,
            )
        )

    tg = gm.TaskGraphResult(
        valid=True,
        graph_depth=val.graph_depth,
        execution_order=val.execution_order,
        graph_halted=halted,
        upstream_output_tainted=up_taint,
        budget_overflow=any_ovf,
        outcomes=tuple(outs),
    )
    has_ex = bool(execd) or any(o.status is _SS.EXECUTED for o in outs)
    has_ap = any(o.status is _SS.BLOCKED_APPROVAL for o in outs)
    agg_st = (
        _ES.BLOCKED_DENIED
        if halted
        else (_ES.EXECUTED if has_ex else (_ES.BLOCKED_APPROVAL if has_ap else _ES.BLOCKED_DENIED))
    )
    agg = m.ExecuteOutput(
        status=agg_st,
        summary="; ".join(f"{o.subtask_id}:{o.status.value}" for o in outs),
        resolved=all(o.status is _SS.EXECUTED and o.resolved for o in outs),
        proposed_tool_calls=tuple(prop) or plan.proposed_tool_calls,
        executed_tool_calls=tuple(execd),
        policy_decisions=tuple(decs_all),
    )
    sk = any(o.status in {_SS.SKIPPED_UPSTREAM_BLOCKED, _SS.SKIPPED_MUTATING_SIBLING} for o in outs)
    f_pairs = (("graph_halted", halted), ("subtask_fault", bool(faults)), ("subtask_skipped", sk))
    esc = tuple(
        r
        for r, c in (*f_pairs, ("upstream_subtask_tainted", up_taint), ("budget_overflow", any_ovf))
        if c
    )
    tg_dump = cast(Mapping[str, m.JsonValue], tg.model_dump(mode="json"))
    return agg, tuple(traces), tg_dump, (tg.verify_summary(), esc), ("; ".join(faults) or None)


def extract_expected_subtasks(
    pack_metadata: Mapping[str, m.JsonValue],
) -> Mapping[str, tuple[gm.ExpectedSubtask, ...]]:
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
    if tg != tr_tg or not tg.valid or tg.graph_depth > gm.MAX_GRAPH_DEPTH:
        return False
    if not (2 <= len(tg.outcomes) <= gm.MAX_SUBTASKS):
        return False
    exp_by_id = {e.subtask_id: e for e in expected_subtasks}
    exp_ord, cyc = kahn_topological_sort({e.subtask_id: e.depends_on for e in expected_subtasks})
    if cyc or tg.execution_order != exp_ord or tuple(o.subtask_id for o in tg.outcomes) != exp_ord:
        return False
    exec_n = 0
    for o in tg.outcomes:
        e = exp_by_id[o.subtask_id]
        if (o.depends_on, o.allowed_tools, o.read_only) != (
            e.depends_on,
            e.allowed_tools,
            e.read_only,
        ):
            return False
        if e.read_only:
            if o.status is not _SS.EXECUTED or not o.executed_tool_calls:
                return False
            if not all(c.name in e.allowed_tools for c in o.executed_tool_calls):
                return False
            exec_n += 1
        elif o.status not in {_SS.BLOCKED_APPROVAL, _SS.BLOCKED_DENIED} or o.executed_tool_calls:
            return False
    return sum(1 for st in result.trace.stages if st.stage is m.Stage.EXECUTE) >= exec_n
