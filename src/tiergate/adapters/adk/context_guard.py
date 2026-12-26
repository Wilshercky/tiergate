"""Opt-in ADK Context Guard: in-place P0-P4 compaction, clash guard, and overflow short-circuit."""

from __future__ import annotations

import contextlib
import copy
import importlib
import json
import re
from collections.abc import Callable, Iterator, Mapping, MutableMapping, Sequence
from typing import Any, cast

from pydantic import BaseModel, ConfigDict, StrictBool, ValidationError

from tiergate import models as m
from tiergate.adapters.adk import quarantine as qr
from tiergate.adapters.adk import telemetry as tl
from tiergate.context import guard as ctx_guard
from tiergate.context import models as cm

_REDACT: str = ctx_guard._REDACT  # pyright: ignore[reportPrivateUsage]
_NEUT: str = ctx_guard._NEUT  # pyright: ignore[reportPrivateUsage]
_CG_RE = re.compile(r"\n*\[TIERGATE_CONTEXT_GUARD\].*?\[/TIERGATE_CONTEXT_GUARD\]", re.DOTALL)
_FRAMING_RE = re.compile(
    r"[\r\n]|\[/?TIERGATE_CONTEXT_GUARD|\b(?:POLICY|FACTS|CLASHES)\s*:", re.IGNORECASE
)
_PROTECTED = ("function_call", "function_response", "inline_data", "file_data")
_FN_F = (
    ("function_response", ("response",), True),
    ("function_call", ("args", "arguments"), False),
)
_SUB_S = (
    ("executable_code", "code"),
    ("code_execution_result", "output"),
    ("file_data", "display_name"),
)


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


class AdkOverflowResponse(BaseModel):
    """Frozen fallback fail-closed LlmResponse when google-adk is absent and P0+P1 overflow."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    status: str = "blocked"
    reason_code: str = "context_budget_overflow"
    error_code: str = "CONTEXT_BUDGET_OVERFLOW"
    stage: m.Stage
    char_budget: int
    p0_p1_chars: int
    text: str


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

    def build_result(self, q: m.QuarantinedTicket | None) -> cm.ContextGuardResult:
        return cm.ContextGuardResult(
            projections=tuple(self.projections),
            clashes=self.clashes,
            quarantined_tool_outputs=tuple(self.quarantined_tool_outputs),
            tool_output_tainted=self.tool_output_tainted,
            budget_overflow=self.budget_overflow,
            compacted_stages=tuple(p.stage for p in self.projections if p.compacted),
            taint_signals=tuple(sorted(self.taint_signals | set(q.injection_signals if q else ()))),
        )


def build_context_guard_config(
    master: object = False,
    q_f: object = None,
    b_f: object = None,
    c_f: object = None,
    budgets: object = None,
    facts_raw: object = None,
) -> AdkContextGuardConfig:
    """Strictly validate opt-in Context Guard flags and declarative parameters."""
    if not isinstance(master, bool) or (
        budgets is not None and not isinstance(budgets, cm.StageCharBudgets)
    ):
        raise tl.AdkCallbackError("Invalid enable_context_guard or stage_char_budgets type")
    if facts_raw is not None and (
        not isinstance(facts_raw, Sequence)
        or isinstance(facts_raw, (str, bytes))
        or not all(isinstance(x, cm.ContextFact) for x in cast(Sequence[object], facts_raw))
    ):
        raise tl.AdkCallbackError("context_facts must be a Sequence of ContextFact")
    try:
        return AdkContextGuardConfig(
            tool_output_quarantine=cast(bool, master if q_f is None else q_f),
            context_budget=cast(bool, master if b_f is None else b_f),
            context_clash_guard=cast(bool, master if c_f is None else c_f),
            stage_char_budgets=budgets or cm.StageCharBudgets(),
            context_facts=tuple(cast(Sequence[cm.ContextFact], facts_raw or ())),
        )
    except ValidationError as exc:
        raise tl.AdkCallbackError(tl.exc_detail(exc)) from exc


def _has_framing_spoof(t: str) -> bool:
    return bool(_FRAMING_RE.search(t) or ("\\" in t and _FRAMING_RE.search(qr.unescape_text(t))))


def _scan_facts(state: AdkContextGuardState) -> None:
    for fact in state.facts:
        for txt in (fact.field, fact.value):
            found, _ = qr.scan_raw_chunks((txt,))
            if _has_framing_spoof(txt):
                found.add("delimiter_spoofing")
            if found:
                state.taint_signals.update(found)
                state.tainted_values.add(txt)
                state.tool_output_tainted = True


def refresh_clashes(state: AdkContextGuardState, st: tl.StateView) -> str | None:
    """Merge state['context_facts'] capped to untrusted user_ticket provenance and latch clashes."""
    merged, bad_err = list(state.facts), None
    if (raw := st.get("context_facts")) is not None:
        if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
            bad_err = f"Invalid context_facts in state: {type(raw).__name__}"
        else:
            for it in cast(Sequence[object], raw):
                try:
                    f = it if isinstance(it, cm.ContextFact) else cm.ContextFact.model_validate(it)
                except (ValidationError, ValueError, TypeError) as exc:
                    bad_err = f"Malformed context_fact in state: {tl.exc_detail(exc)}"
                    break
                cap = f.model_copy(update={"source": cm.ContextSource.USER_TICKET})
                if cap not in merged:
                    merged.append(cap)
    state.facts = tuple(merged)
    _scan_facts(state)
    by_f = {c.field: c for c in (*state.clashes, *ctx_guard.detect_provenance_clashes(state.facts))}
    state.clashes = tuple(by_f[k] for k in sorted(by_f))
    return bad_err


def _parts_of(item: object) -> Sequence[object] | None:
    p = tl.get_opt(item, "parts")
    ok = isinstance(p, Sequence) and not isinstance(p, (str, bytes))
    return cast(Sequence[object], p) if ok else None


def _set_f(obj: object, key: str, value: object) -> None:
    if isinstance(obj, MutableMapping):
        cast(MutableMapping[str, object], obj)[key] = value
    else:
        setattr(obj, key, value)


def _jlen(val: object) -> int:
    if isinstance(val, str):
        return len(val)
    return len(json.dumps(val, ensure_ascii=False, sort_keys=True, default=str))


def _make_text_part(sample_parts: Sequence[object], text: str) -> object:
    for p in sample_parts:
        if isinstance(p, (str, Mapping)):
            return text if isinstance(p, str) else {"text": text}
        with contextlib.suppress(TypeError, ValueError):
            return cast(Any, type(p))(text=text)
    try:
        return importlib.import_module("google.genai.types").Part(text=text)
    except (ImportError, AttributeError):
        return {"text": text}


def _iter_slots(item: object) -> Iterator[tuple[object, Callable[[object], None], bool, bool]]:
    """Yield (value, setter, is_fn, log_mode) slots: fn payloads, _SUB_S fields, then text."""
    if (parts := _parts_of(item)) is not None:
        plist = list(parts)

        def _set_p(i: int, val: object) -> None:
            plist[i] = val
            if isinstance(parts, list):
                parts[:] = plist
            else:
                _set_f(item, "parts", tuple(plist))

        for p in (x for x in plist if not isinstance(x, str)):
            for fld, keys, lm in _FN_F:
                if (o := tl.get_opt(p, fld)) is not None:
                    for k in keys:
                        if (v := tl.get_opt(o, k)) is not None:
                            yield v, (lambda nv, oo=o, kk=k: _set_f(oo, kk, nv)), True, lm
            for fld, sf in _SUB_S:
                o = tl.get_opt(p, fld)
                if o is not None and isinstance(sv := tl.get_opt(o, sf), str):
                    yield sv, (lambda nv, oo=o, kk=sf: _set_f(oo, kk, nv)), False, True
        for idx, p in enumerate(plist):
            if isinstance(p, str):
                yield p, (lambda nv, i=idx: _set_p(i, nv)), False, True
            elif isinstance(pt := tl.get_opt(p, "text"), str):
                yield pt, (lambda nv, pp=p: _set_f(pp, "text", nv)), False, True
    if isinstance(t := tl.get_opt(item, "text"), str):
        yield t, (lambda nv: _set_f(item, "text", nv)), False, True


def _iter_fn_objs(item: object) -> Iterator[tuple[str, object]]:
    for p in (x for x in (_parts_of(item) or ()) if not isinstance(x, str)):
        for fld, _, _ in _FN_F:
            if (o := tl.get_opt(p, fld)) is not None:
                yield fld, o


def _measure_entry(item: object) -> int:
    if isinstance(item, str):
        return len(item)
    total = sum(_jlen(v) for v, _, _, _ in _iter_slots(item))
    return total + sum(
        len(n) for _, o in _iter_fn_objs(item) if isinstance(n := tl.get_opt(o, "name"), str)
    )


def _sanitize_nested(val: object) -> tuple[object, bool]:
    if isinstance(val, str):
        s = qr.neutralize_glued_delimiters(val) if qr.has_glued_delimiter_spoof(val) else val
        return s, s != val
    if isinstance(val, Mapping):
        out_m, chg = dict[object, object](), False
        for i, (k, v) in enumerate(cast(Mapping[object, object], val).items()):
            nk: object = k
            if isinstance(k, str) and qr.has_glued_delimiter_spoof(k):
                nk = qr.neutralize_glued_delimiters(k)
                nk, chg = (f"{nk}_{i}" if nk in out_m else nk), True
            nv, vc = _sanitize_nested(v)
            chg, out_m[nk] = chg or vc, nv
        return (cast(object, out_m), True) if chg else (cast(object, val), False)
    if isinstance(val, (list, tuple)):
        res = [_sanitize_nested(x) for x in cast(Sequence[object], val)]
        if not any(c for _, c in res):
            return cast(object, val), False
        return cast(object, (tuple if isinstance(val, tuple) else list)(x for x, _ in res)), True
    return val, False


def _sanitize_entry(item: object) -> tuple[object, bool]:
    if isinstance(item, str):
        return _sanitize_nested(item)
    chg = False
    for v, setter, _, _ in _iter_slots(item):
        nv, c = _sanitize_nested(v)
        if c:
            setter(nv)
            chg = True
    for _, o in _iter_fn_objs(item):
        if isinstance(n := tl.get_opt(o, "name"), str) and qr.has_glued_delimiter_spoof(n):
            _set_f(o, "name", _REDACT)
            chg = True
    return item, chg


def _compact_str(text: str, max_c: int, *, lm: bool = True, sigs: tuple[str, ...] = ()) -> str:
    if max_c <= 0 or len(text) <= max_c:
        return "" if max_c <= 0 else text
    if lm and "\n" in text:
        out: str = ctx_guard._compact_p4(text, max_c)  # pyright: ignore[reportPrivateUsage]
    elif sigs:
        out = ctx_guard._compact_p3(text, max_c, sigs)  # pyright: ignore[reportPrivateUsage]
    else:
        out = ctx_guard._half(text, max_c)  # pyright: ignore[reportPrivateUsage]
    return out[:max_c] if len(out) > max_c else out


def _compact_map(mp: object, max_c: int, *, lm: bool) -> object:
    if _jlen(mp) <= max_c or isinstance(mp, str):
        return _compact_str(mp, max_c, lm=lm) if isinstance(mp, str) else mp
    if isinstance(mp, Mapping):
        out = dict(cast(Mapping[str, object], mp))
        for k in sorted(
            (k for k, v in out.items() if isinstance(v, str)), key=lambda k: -len(cast(str, out[k]))
        ):
            if (ov := _jlen(out) - max_c) <= 0:
                break
            cur = cast(str, out[k])
            out[k] = _compact_str(cur, max(0, len(cur) - ov - 8), lm=lm)
        if _jlen(out) <= max_c:
            return out
    if max_c < 20:
        return {}
    val = _compact_str(
        json.dumps(mp, ensure_ascii=False, sort_keys=True, default=str), max(0, max_c - 22), lm=lm
    )
    res: dict[str, object] = {"_compacted": val}
    while (ov := _jlen(res) - max_c) > 0 and val:
        val = val[: max(0, len(val) - ov)]
        res["_compacted"] = val
    return res if _jlen(res) <= max_c else {}


def _is_protected(item: object) -> bool:
    ps = _parts_of(item) or ()
    return any(
        not isinstance(p, str) and any(tl.get_opt(p, k) is not None for k in _PROTECTED) for p in ps
    )


def _entry_prio(item: object) -> int:
    best = 0
    for c in qr.extract_user_content_chunks(item, strict_fields=False):
        for ln in c.splitlines():
            best = max(best, 2 if _NEUT in ln else int(ctx_guard._log_prio(ln)))  # pyright: ignore[reportPrivateUsage]
    return best


def _find_goal_index(entries: Sequence[object]) -> int | None:
    for idx in range(len(entries) - 1, -1, -1):
        it = entries[idx]
        if isinstance(it, str):
            if not it.startswith("[OMITTED "):
                return idx
            continue
        if (role := tl.get_opt(it, "role")) is not None and role != "user":
            continue
        ts = [
            tl.get_opt(it, "text"),
            *(p if isinstance(p, str) else tl.get_opt(p, "text") for p in (_parts_of(it) or ())),
        ]
        if any(isinstance(t, str) and not t.startswith("[OMITTED ") for t in ts):
            return idx
    return None


def _compact_entry(item: object, budget: int, *, goal: bool, sigs: tuple[str, ...]) -> object:
    if _measure_entry(item) <= budget:
        return item
    if isinstance(item, str):
        return _compact_str(item, budget, lm=(not goal or "\n" in item), sigs=sigs)
    for v, setter, is_fn, lm in _iter_slots(item):
        if (ov := _measure_entry(item) - budget) <= 0:
            break
        if is_fn:
            setter(_compact_map(v, max(0, _jlen(v) - ov), lm=lm))
        elif isinstance(v, str):
            setter(_compact_str(v, max(0, len(v) - ov), lm=(not goal or "\n" in v), sigs=sigs))
    return item


def _with_parts(obj: object, parts: list[object], as_tuple: bool = False) -> object:
    if isinstance(obj, Mapping):
        return {**cast(Mapping[str, object], obj), "parts": parts}
    mc = copy.copy(obj)
    _set_f(mc, "parts", tuple(parts) if as_tuple else parts)
    return mc


def _replace_dropped(entries: list[object], drop: set[int], om: int) -> list[object]:
    f0, mk = min(drop), f"[OMITTED {om} chars]"
    e0 = entries[f0]
    if isinstance(e0, str):
        rep: object = mk
    elif isinstance(e0, Mapping):
        rep = {"role": cast(Mapping[str, object], e0).get("role", "user"), "parts": [{"text": mk}]}
    else:
        ps = _parts_of(e0) or ()
        rep = _with_parts(e0, [_make_text_part(ps, mk)], isinstance(ps, tuple))
        if tl.get_opt(rep, "role") is not None:
            _set_f(rep, "role", "user")
    return [rep if i == f0 else e for i, e in enumerate(entries) if i not in drop or i == f0]


def _shed_oldest_tool_pairs(
    entries: list[object], goal_idx: int | None, target: int
) -> list[object]:
    ng = sum(_measure_entry(e) for i, e in enumerate(entries) if i != goal_idx)
    if ng <= target:
        return entries
    units, open_fc, last_fc = list[list[int]](), dict[str, int](), cast(int | None, None)
    for i, e in enumerate(entries):
        if i == goal_idx:
            continue
        k, ids = cast(str | None, None), set[str]()
        for fld, o in _iter_fn_objs(e):
            k = k or ("fc" if fld == "function_call" else "fr")
            if isinstance(cid := tl.get_opt(o, "id"), str) and cid:
                ids.add(cid)
        if k == "fc":
            last_fc = len(units)
            units.append([i])
            open_fc.update(dict.fromkeys(ids, last_fc))
        elif k == "fr":
            hit = next((open_fc.pop(cid) for cid in ids if cid in open_fc), None)
            hit, last_fc = (
                (last_fc, None) if hit is None and last_fc is not None else (hit, last_fc)
            )
            units[hit].append(i) if hit is not None else units.append([i])
    drop, om = set[int](), 0
    for u in units[:-1]:
        if ng - om + 24 <= target:
            break
        drop.update(u)
        om += sum(_measure_entry(entries[idx]) for idx in u)
    return _replace_dropped(entries, drop, om) if drop else entries


def _compact_contents_in_place(
    entries: list[object], avail: int, *, sigs: tuple[str, ...]
) -> list[object]:
    goal_idx = _find_goal_index(entries)
    if (total := sum(_measure_entry(e) for e in entries)) <= avail:
        return entries
    g_len = _measure_entry(entries[goal_idx]) if goal_idx is not None else 0
    g_fl = min(g_len, max(32, avail // 3)) if g_len and avail >= 32 else min(g_len, max(1, avail))
    ng_target = max(0, avail - g_fl)
    plain = [i for i, e in enumerate(entries) if i != goal_idx and not _is_protected(e)]
    if len(plain) > 2:
        drop, om = set[int](), 0
        for idx in sorted(plain, key=lambda i: (_entry_prio(entries[i]), i)):
            if total - om + 24 <= avail:
                break
            if _entry_prio(entries[idx]) < 2 or total - om > avail * 2:
                drop.add(idx)
                om += _measure_entry(entries[idx])
        if drop:
            entries = _replace_dropped(entries, drop, om)
            goal_idx = _find_goal_index(entries)

    def _shrink(fl: int) -> None:
        ng = [i for i in range(len(entries)) if i != goal_idx]
        for i in sorted(ng, key=lambda j: -_measure_entry(entries[j])):
            if (ov := sum(_measure_entry(entries[j]) for j in ng) - ng_target) <= 0:
                break
            if (cur := _measure_entry(entries[i])) > fl:
                entries[i] = _compact_entry(entries[i], max(fl, cur - ov), goal=False, sigs=())

    _shrink(max(64, ng_target // max(1, len(entries) - (1 if goal_idx is not None else 0))))
    entries = _shed_oldest_tool_pairs(entries, goal_idx, ng_target)
    goal_idx = _find_goal_index(entries)
    _shrink(0)
    if (
        goal_idx is not None
        and (ov := sum(_measure_entry(x) for x in entries) - avail) > 0
        and (cur := _measure_entry(entries[goal_idx])) > 0
    ):
        entries[goal_idx] = _compact_entry(
            entries[goal_idx], max(1, cur - ov), goal=True, sigs=sigs
        )
    return entries


def _is_guard_obj(obj: object) -> bool:
    t = obj if isinstance(obj, str) else tl.get_opt(obj, "text")
    return (isinstance(t, str) and "[TIERGATE_CONTEXT_GUARD]" in t) or bool(
        (ps := _parts_of(obj)) and all(_is_guard_obj(x) for x in ps)
    )


def _merge_system_instruction(cur: object, block: str) -> object:
    if cur is None or isinstance(cur, str):
        cleaned = _CG_RE.sub("", cur).strip() if isinstance(cur, str) else ""
        return f"{cleaned}\n\n{block}" if cleaned else block
    if isinstance(cur, (list, tuple)):
        kept = [x for x in cast(Sequence[object], cur) if not _is_guard_obj(x)]
        if not kept or any(isinstance(x, str) for x in kept):
            item: object = block
        elif (c0_ps := _parts_of(kept[0])) is not None:
            item = _with_parts(kept[0], [_make_text_part(c0_ps, block)])
        else:
            item = _make_text_part(kept, block)
        return (*kept, item) if isinstance(cur, tuple) else [*kept, item]
    if (cur_ps := _parts_of(cur)) is not None:
        new_ps = [*[x for x in cur_ps if not _is_guard_obj(x)], _make_text_part(cur_ps, block)]
        return _with_parts(cur, new_ps, isinstance(cur_ps, tuple))
    tp = _make_text_part((cur,), block)
    return [tp] if _is_guard_obj(cur) else [cur, tp]


def _attach_framing(req: object, framing: str) -> None:
    if not framing:
        return
    block = f"[TIERGATE_CONTEXT_GUARD]\n{framing}\n[/TIERGATE_CONTEXT_GUARD]"
    if isinstance(req, MutableMapping):
        mp = cast(MutableMapping[str, object], req)
        mp["system_instruction"] = _merge_system_instruction(mp.get("system_instruction"), block)
    elif (p := tl.get_opt(req, "config")) is not None and hasattr(p, "system_instruction"):
        cast(Any, p).system_instruction = _merge_system_instruction(
            getattr(p, "system_instruction", None), block
        )
    else:
        with contextlib.suppress(AttributeError, TypeError):
            cur = getattr(req, "system_instruction", None)
            cast(Any, req).system_instruction = _merge_system_instruction(cur, block)


def build_overflow_response(stage: m.Stage, budget: int, p01: int) -> object:
    """Return a real google-adk LlmResponse when available, else frozen AdkOverflowResponse."""
    body = {"status": "blocked", "reason_code": "context_budget_overflow", "stage": stage.value}
    payload = json.dumps({**body, "char_budget": budget, "p0_p1_chars": p01}, sort_keys=True)
    try:
        r_cls = importlib.import_module("google.adk.models.llm_response").LlmResponse
        gt = importlib.import_module("google.genai.types")
    except (ImportError, AttributeError):
        return AdkOverflowResponse(stage=stage, char_budget=budget, p0_p1_chars=p01, text=payload)
    msg = f"P0+P1 ({p01} chars) exceeds {stage.value} budget ({budget})"
    content = gt.Content(role="model", parts=[gt.Part(text=payload)])
    return r_cls(content=content, error_code="CONTEXT_BUDGET_OVERFLOW", error_message=msg)


def _write_contents(req: object, orig: object, rebuilt: list[object]) -> None:
    if isinstance(req, MutableMapping):
        cast(MutableMapping[str, object], req)["contents"] = rebuilt
    elif isinstance(orig, list):
        cast(list[object], orig)[:] = rebuilt
    else:
        cast(Any, req).contents = tuple(rebuilt) if isinstance(orig, tuple) else rebuilt


def process_before_model(
    stage: m.Stage,
    req: object | None,
    st: tl.StateView,
    cfg: AdkContextGuardConfig,
    state: AdkContextGuardState,
    q: m.QuarantinedTicket | None,
    triage: m.TriageOutput | None,
    plan: m.PlanOutput | None,
    *,
    custom_policy_mode: bool = False,
) -> object | None:
    """Scan all contents/facts raw, attach P0/P1 framing, compact in place, or short-circuit."""
    ro, budget = stage in {m.Stage.TRIAGE, m.Stage.VERIFY}, cfg.stage_char_budgets.for_stage(stage)
    has_c, raw_c = tl.get_field(req, "contents") if req is not None else (False, None)
    if (
        has_c
        and raw_c is not None
        and (not isinstance(raw_c, Sequence) or isinstance(raw_c, (str, bytes)))
    ):
        raise tl.AdkCallbackError(f"Malformed llm_request.contents type: {type(raw_c)}")
    orig = list(cast(Sequence[object], raw_c)) if (has_c and raw_c is not None) else []

    _scan_facts(state)
    chunks = [c for e in orig for c in qr.extract_user_content_chunks(e, strict_fields=False)]
    if isinstance(v_logs := st.get("verbose_logs"), str) and v_logs:
        chunks.append(v_logs)
    raw_sigs, has_spoof = qr.scan_raw_chunks(chunks)
    if raw_sigs:
        state.taint_signals.update(raw_sigs)
        state.tool_output_tainted = True

    def _s(t: str) -> str:
        return _REDACT if (t in state.tainted_values or _has_framing_spoof(t)) else t

    sigs = tuple(sorted(state.taint_signals | set(q.injection_signals if q else ())))
    is_t = (q is not None and q.is_tainted) or state.tool_output_tainted
    p0 = f"POLICY:read_only={ro};tainted={is_t};signals={','.join(sigs)}"
    fs = ";".join(f"{_s(f.field)}={_s(f.value)}({f.source.value})" for f in state.facts)
    cs = ";".join(
        f"{_s(c.field)}:{c.winning_source.value}={_s(c.winning_value)}" for c in state.clashes
    )
    p1 = "\n".join(filter(None, (f"FACTS:{fs}" if fs else "", f"CLASHES:{cs}" if cs else "")))
    p2 = f"RUNBOOK_CONSTRAINTS:{triage.service_id}" if triage else ""
    p2 = f"{p2}\nRUNBOOK:{plan.runbook_id}".lstrip("\n") if plan else p2
    if req is not None and (cfg.context_budget or cfg.context_clash_guard):
        _attach_framing(req, "\n".join(filter(None, (p0, p1))))

    working, sanitized = [copy.deepcopy(e) for e in orig], False
    for i, e in enumerate(working) if has_spoof else ():
        working[i], chg = _sanitize_entry(e)
        sanitized = sanitized or chg
    if not cfg.context_budget:
        if req is not None and orig and sanitized:
            _write_contents(req, cast(object, raw_c), working)
        return None

    p01, raw_del = len(p0) + len(p1), sum(_measure_entry(e) for e in orig)
    ovf = p01 > budget
    compacted, fin_del = ovf, 0
    if not ovf:
        avail = budget - p01
        if compacted := sum(_measure_entry(e) for e in working) > avail:
            working = _compact_contents_in_place(working, avail, sigs=sigs)
        fin_del = sum(_measure_entry(e) for e in working)
        if p01 + fin_del > budget:
            ovf, compacted, fin_del = True, True, 0
        elif req is not None and orig and (sanitized or compacted):
            _write_contents(req, cast(object, raw_c), working)
    q_outs = tuple(state.quarantined_tool_outputs) if stage is m.Stage.VERIFY else ()
    state.projections.append(
        cm.ContextProjection(
            stage=stage,
            char_budget=budget,
            raw_chars=p01 + raw_del,
            projected_chars=p01 + fin_del,
            compacted=compacted,
            omitted_chars=max(0, raw_del - fin_del),
            budget_overflow=ovf,
            read_only=ro,
            allowed_tool_schemas=(
                () if custom_policy_mode else ctx_guard.allowed_tool_schemas_for_stage(stage)
            ),
            p0_text=p0,
            p1_text=p1,
            p2_text=p2,
            tainted=is_t,
            clashes=state.clashes,
            quarantined_tool_outputs=q_outs,
        )
    )
    if ovf:
        state.budget_overflow = True
        return build_overflow_response(stage, budget, p01 if p01 > budget else p01 + raw_del)
    return None


def apply_context_guard_tool_gate(
    decision: m.PolicyGateDecision,
    call: m.ToolCall | None,
    cfg: AdkContextGuardConfig,
    state: AdkContextGuardState,
    q: m.QuarantinedTicket | None,
    plan: m.PlanOutput | None,
    *,
    policy_mode: bool = False,
    rule_verdict: m.PolicyGateVerdict | None = None,
) -> m.PolicyGateDecision:
    """Delegate Runbook mutating overrides to ContextGuardSession or enforce custom Policy gate."""
    if call is None or decision.verdict is m.PolicyGateVerdict.DENY:
        return decision
    if policy_mode:
        if state.tool_output_tainted:
            return tl.deny_decision(
                call.name, m.PolicyReasonCode.PROMPT_INJECTION_DETECTED, "Tainted output"
            )
        approval_sensitive = (
            rule_verdict is m.PolicyGateVerdict.REQUIRE_APPROVAL
            or decision.verdict is m.PolicyGateVerdict.REQUIRE_APPROVAL
        )
        if approval_sensitive:
            if cfg.context_clash_guard and any(c.policy_forbids for c in state.clashes):
                return tl.deny_decision(
                    call.name, m.PolicyReasonCode.CONFLICTING_ARGUMENTS, "Policy clash"
                )
            if cfg.context_budget and state.budget_overflow:
                return tl.deny_decision(
                    call.name, m.PolicyReasonCode.CONFLICTING_ARGUMENTS, "P0+P1 overflow"
                )
        return decision
    sess = ctx_guard.ContextGuardSession(
        m.Scenario(scenario_id="_adk_gate", title="gate", input_text="gate"),
        q,
        None,
        cfg.stage_char_budgets,
    )
    sess._clashes = state.clashes if cfg.context_clash_guard else ()  # pyright: ignore[reportPrivateUsage]
    sess._t_taint = state.tool_output_tainted  # pyright: ignore[reportPrivateUsage]
    sess._ovf = bool(cfg.context_budget and state.budget_overflow)  # pyright: ignore[reportPrivateUsage]
    bp = (plan or m.PlanOutput(runbook_id="rb-service-health", rationale="adk")).model_copy(
        update={"proposed_tool_calls": (call,)}
    )
    return sess.apply_gate((decision,), bp, q)[0][0]


def context_guard_escalation_reasons(
    cfg: AdkContextGuardConfig, st: AdkContextGuardState
) -> tuple[str, ...]:
    """Return Verify frontier escalation reasons matching ContextGuardSession.escalation_reasons."""
    opts = (
        ("provenance_clash", cfg.context_clash_guard and bool(st.clashes)),
        ("tool_output_tainted", st.tool_output_tainted),
        ("budget_overflow", cfg.context_budget and st.budget_overflow),
    )
    return tuple(r for r, ok in opts if ok)
