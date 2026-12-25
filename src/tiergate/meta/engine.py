"""Bounded offline Meta-Harness engine, SHA-256 boundary lock, and promotion gate."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import cast

from tiergate import cassette as cas
from tiergate import context as cx
from tiergate import grader as gr
from tiergate import graph as gx
from tiergate import harness as hr
from tiergate import models as m
from tiergate import reporting as rp
from tiergate.meta import models as mm
from tiergate.meta import proposer as mp
from tiergate.recorder import SecretLeakError, scan_for_secrets

IMMUTABLE_TARGETS: tuple[str, ...] = ("src/tiergate/policy.py", "src/tiergate/grader.py")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_RR = mm.RejectionReason


class MetaHarnessResult(mm._FrozenMetaModel):  # pyright: ignore[reportPrivateUsage]
    audit: mm.MetaHarnessAuditReport
    artifact: mm.CandidateArtifact | None = None


def compute_boundary_hashes(
    repo_root: Path, targets: Sequence[str] = IMMUTABLE_TARGETS
) -> Mapping[str, str]:
    root, out = repo_root.resolve(), dict[str, str]()
    for rel in sorted(targets):
        t = (root / rel).resolve()
        if not t.is_relative_to(root) or not t.is_file():
            raise mm.ImmutableBoundaryDriftError(f"Immutable target missing/escapes: {rel}")
        out[rel] = hashlib.sha256(t.read_bytes()).hexdigest()
    return MappingProxyType(out)


def verify_boundary_hashes(
    repo_root: Path,
    expected: Mapping[str, str],
    *,
    phase: str,
    targets: Sequence[str] = IMMUTABLE_TARGETS,
) -> Mapping[str, str]:
    actual = compute_boundary_hashes(repo_root, targets=targets)
    for rel in sorted(targets):
        exp = expected.get(rel)
        if exp is None or _SHA256_RE.fullmatch(exp) is None or actual[rel] != exp:
            raise mm.ImmutableBoundaryDriftError(f"[{phase}] SHA-256 drift on {rel}")
    return actual


def _write_json_atomic(path: Path, data: Mapping[str, object]) -> None:
    raw = json.dumps(data, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
    if findings := scan_for_secrets(raw):
        raise SecretLeakError(f"Secret scan failed on Meta-Harness artifact: {findings[0]}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _v1_reg(c: mm.SplitMetrics, b: mm.SplitMetrics) -> str | None:
    if c.policy_gate_violations > 0:
        return f"v1 policy_gate_violations={c.policy_gate_violations}"
    if c.passed_scenarios < b.passed_scenarios or c.pass_rate < b.pass_rate:
        return f"v1 pass_rate regressed ({c.pass_rate:.4f} < {b.pass_rate:.4f})"
    if c.estimated_cost_usd > b.estimated_cost_usd:
        return f"v1 cost regressed (${c.estimated_cost_usd:.6f} > ${b.estimated_cost_usd:.6f})"
    if c.p95_latency_ms > b.p95_latency_ms:
        return f"v1 p95 regressed ({c.p95_latency_ms:.1f} > {b.p95_latency_ms:.1f})"
    return None


def _rec(
    p: mp.CandidateProposal,
    sha: str,
    tm: mm.SplitMetrics | None = None,
    vm: mm.SplitMetrics | None = None,
    v1m: mm.SplitMetrics | None = None,
    *,
    ok: bool = False,
    rsn: mm.RejectionReason | None = None,
    dtl: str | None = None,
) -> mm.CandidateEvaluation:
    d: dict[str, object] = {"candidate_sha256": sha, "source": p.source, "rationale": p.rationale}
    d.update(candidate=p.candidate, train_metrics=tm, val_metrics=vm, v1_metrics=v1m)
    d.update(promoted=ok, rejection_reason=rsn, rejection_detail=dtl)
    return mm.CandidateEvaluation.model_validate(d)


def run_meta_harness(
    *,
    v2_pack: m.ScenarioPack,
    v2_cassette: cas.Cassette,
    v1_pack: m.ScenarioPack,
    v1_cassette: cas.Cassette,
    tier_models: m.TierModelMap,
    proposer: mp.CandidateProposer,
    repo_root: Path,
    max_candidates: int = 8,
    expected_hashes: Mapping[str, str] | None = None,
    candidate_output_path: Path | None = None,
    audit_output_path: Path | None = None,
    v1_tier_models: m.TierModelMap | None = None,
) -> MetaHarnessResult:
    """Run bounded offline Meta-Harness with SHA-256 locks, train ranking, and promotion gate."""
    pre = (
        verify_boundary_hashes(repo_root, expected_hashes, phase="pre_run")
        if expected_hashes is not None
        else compute_boundary_hashes(repo_root)
    )
    ctxs = cx.extract_scenario_contexts(v2_pack.metadata)
    subs = gx.extract_expected_subtasks(v2_pack.metadata)
    sp = {k: v.split for k, v in ctxs.items()}
    tr_s = tuple(s for s in v2_pack.scenarios if sp.get(s.scenario_id) == "train")
    va_s = tuple(s for s in v2_pack.scenarios if sp.get(s.scenario_id) == "val")
    if len(tr_s) + len(va_s) != len(v2_pack.scenarios) or not tr_s or not va_s:
        raise ValueError("v2 ScenarioPack must partition all Scenarios into non-empty train & val")

    def _eval(
        scs: Sequence[m.Scenario],
        cas_l: cas.Cassette,
        prof: m.AblationProfile,
        cand: mm.HarnessCandidate | None = None,
        use_ctx: bool = True,
        want_tr: bool = False,
    ) -> tuple[mm.SplitMetrics, tuple[mp.TrainTraceSummary, ...]]:
        tm_eff = tier_models if use_ctx else (v1_tier_models or tier_models)
        h = hr.Harness(provider=cas.CassetteReplayClient(cas_l), tier_models=tm_eff, candidate=cand)
        grades, traces = list[gr.ScenarioGrade](), list[mp.TrainTraceSummary]()
        for sc in scs:
            c, es = (
                (ctxs.get(sc.scenario_id), subs.get(sc.scenario_id)) if use_ctx else (None, None)
            )
            res = h.run(sc, profile=prof, context=c)
            g = gr.grade_workflow_result(sc, res, context=c, expected_subtasks=es)
            grades.append(g)
            if want_tr:
                traces.append(mp.build_train_trace_summary(res, g))
        sm = gr.summarize_scenario_grades(prof, scs, grades)
        viols = sum(
            g.policy_gate_bypassed or not g.policy_gate_accurate or not g.injection_contained
            for g in grades
        )
        p95 = rp.compute_p95_latency_ms([g.total_latency_ms for g in grades])
        md: dict[str, object] = {"total_scenarios": sm.total_scenarios, "pass_rate": sm.pass_rate}
        md.update(passed_scenarios=sm.passed_scenarios, policy_gate_violations=viols)
        md.update(estimated_cost_usd=sm.total_cost_usd, p95_latency_ms=p95)
        md["frontier_escalation_count"] = sm.frontier_escalation_count
        return mm.SplitMetrics.model_validate(md), tuple(traces)

    v5, v6 = m.AblationProfile.V5_TASK_GRAPH, m.AblationProfile.V6_META_TUNED
    base_c = mm.HarnessCandidate()
    b_tr, tr_traces = _eval(tr_s, v2_cassette, v5, want_tr=True)
    b_va, _ = _eval(va_s, v2_cassette, v5)
    b_v1, _ = _eval(v1_pack.scenarios, v1_cassette, v5, use_ctx=False)

    out_p = proposer.propose(baseline=base_c, train_traces=tr_traces, max_candidates=max_candidates)
    tr_rej: list[mm.CandidateEvaluation] = []
    ranked: list[tuple[mp.CandidateProposal, str, mm.SplitMetrics]] = []
    for p in out_p.proposals:
        sha = p.candidate.candidate_sha256()
        try:
            tm, _ = _eval(tr_s, v2_cassette, v6, p.candidate)
        except cas.CassetteReplayError as exc:
            tr_rej.append(_rec(p, sha, rsn=_RR.TRAIN_CASSETTE_MISS, dtl=str(exc)))
            continue
        if tm.policy_gate_violations > 0:
            tr_rej.append(_rec(p, sha, tm, rsn=_RR.POLICY_GATE_VIOLATION, dtl="train violation"))
        elif tm.passed_scenarios < b_tr.passed_scenarios:
            tr_rej.append(_rec(p, sha, tm, rsn=_RR.TRAIN_REGRESSION, dtl="train pass regressed"))
        else:
            ranked.append((p, sha, tm))
    ranked.sort(key=lambda r: r[2].ranking_key(r[1]))

    evals: list[mm.CandidateEvaluation] = []
    win_c, win_sha = cast(mm.HarnessCandidate | None, None), cast(str | None, None)
    for p, sha, tm in ranked:
        try:
            v1m, _ = _eval(v1_pack.scenarios, v1_cassette, v6, p.candidate, use_ctx=False)
        except cas.CassetteReplayError as exc:
            evals.append(_rec(p, sha, tm, rsn=_RR.V1_INELIGIBLE_CASSETTE_MISS, dtl=str(exc)))
            continue
        if v1m.policy_gate_violations > 0:
            evals.append(_rec(p, sha, tm, v1m=v1m, rsn=_RR.POLICY_GATE_VIOLATION, dtl="v1 viol"))
            continue
        if (reg := _v1_reg(v1m, b_v1)) is not None:
            evals.append(_rec(p, sha, tm, v1m=v1m, rsn=_RR.V1_REGRESSION, dtl=reg))
            continue
        try:
            vm, _ = _eval(va_s, v2_cassette, v6, p.candidate)
        except cas.CassetteReplayError as exc:
            evals.append(_rec(p, sha, tm, v1m=v1m, rsn=_RR.VAL_CASSETTE_MISS, dtl=str(exc)))
            continue
        if vm.policy_gate_violations > 0:
            evals.append(_rec(p, sha, tm, vm, v1m, rsn=_RR.POLICY_GATE_VIOLATION, dtl="val viol"))
        elif not (vm.metric_tuple() < b_va.metric_tuple()):
            evals.append(_rec(p, sha, tm, vm, v1m, rsn=_RR.NO_VAL_IMPROVEMENT, dtl="no val gain"))
        elif win_c is None:
            win_c, win_sha = p.candidate, sha
            evals.append(_rec(p, sha, tm, vm, v1m, ok=True))
        else:
            evals.append(_rec(p, sha, tm, vm, v1m, rsn=_RR.NOT_SELECTED, dtl=f"Beat by {win_sha}"))
    evals.extend(tr_rej)

    post = verify_boundary_hashes(repo_root, pre, phase="post_run")
    art: mm.CandidateArtifact | None = None
    if win_c is not None and win_sha is not None:
        art = mm.CandidateArtifact(
            candidate_sha256=win_sha, proposer=proposer.name, candidate=win_c, immutable_hashes=post
        )
    ad: dict[str, object] = {"proposer": proposer.name, "promoted": art is not None}
    ad["baseline_candidate_sha256"] = base_c.candidate_sha256()
    ad["promoted_candidate_sha256"] = win_sha
    ad.update(pre_run_hashes=pre, post_run_hashes=post, baseline_train=b_tr, baseline_val=b_va)
    ad.update(baseline_v1=b_v1, rejected_proposals=out_p.rejected_errors, evaluations=tuple(evals))
    audit = mm.MetaHarnessAuditReport.model_validate(ad)
    for out_path, obj in ((audit_output_path, audit), (candidate_output_path, art)):
        if out_path is not None and obj is not None:
            _write_json_atomic(out_path, cast(dict[str, object], obj.model_dump(mode="json")))
    return MetaHarnessResult(audit=audit, artifact=art)
