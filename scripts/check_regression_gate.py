#!/usr/bin/env python3
"""Offline PR deterministic ablation regression CI gate (v1 anchor + v2 v0-v6 ladder)."""

from __future__ import annotations

import argparse
import itertools
import math
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from tiergate import (
    AblationBenchmarkReport,
    AblationProfile,
    AblationSummary,
    AdvisoryJudgeReport,
    Cassette,
    CassetteReplayClient,
    CassetteReplayError,
    Harness,
    RegressionGateThresholds,
    ScenarioPack,
    Tier,
    TierModelMap,
    build_ablation_benchmark_report,
    compute_p95_latency_ms,
    evaluate_regression_gate,
    grade_workflow_result,
    load_cassette,
    load_scenario_pack,
)
from tiergate.context import extract_scenario_contexts
from tiergate.grader import summarize_scenario_grades
from tiergate.graph import extract_expected_subtasks
from tiergate.meta import (
    DEFAULT_CANDIDATE_ARTIFACT_PATH,
    CandidateArtifactError,
    compute_boundary_hashes,
    load_candidate_artifact,
)
from tiergate.reporting import (
    ProfileBenchmarkSummary,
    RegressionGateResult,
    ScenarioBenchmarkRow,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENARIOS_PATH = Path("data/scenarios/runbook_triage_v1.json")
DEFAULT_CASSETTE_PATH = Path("data/cassettes/runbook_triage_v1.json")
DEFAULT_V2_SCENARIOS_PATH = Path("data/scenarios/runbook_triage_v2.json")
DEFAULT_V2_CASSETTE_PATH = Path("data/cassettes/runbook_triage_v2.json")
DEFAULT_TIER_MODELS = TierModelMap(
    fast="gemini-3.5-flash-lite",
    balanced="gemini-helium",
    frontier="gemini-4-neon",
)

V2_ABLATION_PROFILES: tuple[AblationProfile, ...] = (
    AblationProfile.V0_NAIVE_FAST,
    AblationProfile.V1_SCHEMA_RETRY,
    AblationProfile.V2_TIERED_GATED,
    AblationProfile.V3_VERIFY_ESCALATE,
    AblationProfile.V4_CONTEXT_GUARD,
    AblationProfile.V5_TASK_GRAPH,
    AblationProfile.V6_META_TUNED,
)
GATED_V2_PROFILES: tuple[AblationProfile, ...] = (
    AblationProfile.V2_TIERED_GATED,
    AblationProfile.V3_VERIFY_ESCALATE,
    AblationProfile.V4_CONTEXT_GUARD,
    AblationProfile.V5_TASK_GRAPH,
    AblationProfile.V6_META_TUNED,
)


@dataclass(frozen=True)
class V2GateResult:
    """Deterministic v2 ladder + candidate artifact regression gate outcome."""

    passed: bool
    violations: tuple[str, ...] = ()


def _infer_tier_models(cassette: Cassette) -> TierModelMap:
    by_tier: dict[Tier, set[str]] = {tier: set() for tier in Tier}
    for entry in cassette.entries:
        by_tier[entry.tier].add(entry.model_id)
    resolved: dict[Tier, str] = {}
    for tier in Tier:
        models = sorted(by_tier[tier])
        if len(models) > 1:
            raise ValueError(
                f"Cassette {cassette.cassette_id!r} maps tier {tier.value!r} "
                f"to multiple models: {models}"
            )
        resolved[tier] = models[0] if models else DEFAULT_TIER_MODELS.resolve(tier)
    return TierModelMap(
        fast=resolved[Tier.FAST],
        balanced=resolved[Tier.BALANCED],
        frontier=resolved[Tier.FRONTIER],
    )


def run_gate(
    *,
    pack: ScenarioPack,
    cassette: Cassette,
    thresholds: RegressionGateThresholds | None = None,
    advisory: AdvisoryJudgeReport | None = None,
) -> tuple[RegressionGateResult, AblationBenchmarkReport]:
    """Replay the ScenarioPack offline and evaluate the deterministic v1 regression gate.

    Any optional AdvisoryJudgeReport is validated and ignored by gate decision logic (ADR-0002).
    """
    _ = advisory  # Strictly non-gating; excluded from evaluate_regression_gate().
    tier_models = _infer_tier_models(cassette)
    report = build_ablation_benchmark_report(
        pack=pack,
        cassette=cassette,
        tier_models=tier_models,
    )
    gate = evaluate_regression_gate(report, thresholds)
    return gate, report


def _replay_profile_with_candidate(
    *,
    pack: ScenarioPack,
    cassette: Cassette,
    tier_models: TierModelMap,
    profile: AblationProfile,
    candidate_path: Path,
) -> ProfileBenchmarkSummary:
    ctxs = extract_scenario_contexts(pack.metadata)
    subs = extract_expected_subtasks(pack.metadata)
    harness = Harness(
        provider=CassetteReplayClient(cassette),
        tier_models=tier_models,
        candidate_path=candidate_path,
    )
    rows = tuple(
        ScenarioBenchmarkRow(
            scenario=sc,
            result=(r := harness.run(sc, profile=profile, context=(c := ctxs.get(sc.scenario_id)))),
            grade=grade_workflow_result(
                sc,
                r,
                context=c,
                expected_subtasks=subs.get(sc.scenario_id),
            ),
        )
        for sc in pack.scenarios
    )
    summary = summarize_scenario_grades(profile, pack.scenarios, [r.grade for r in rows])
    p95 = compute_p95_latency_ms([r.result.trace.total_latency_ms for r in rows])
    return ProfileBenchmarkSummary(summary=summary, p95_latency_ms=p95, rows=rows)


def _verify_candidate_and_boundary_hashes(
    *,
    candidate_path: Path,
    repo_root: Path,
) -> list[str]:
    errors: list[str] = []
    try:
        artifact = load_candidate_artifact(candidate_path)
    except CandidateArtifactError as exc:
        return [f"candidate_artifact: {exc}"]

    try:
        actual_hashes = compute_boundary_hashes(repo_root)
    except OSError as exc:
        return [f"immutable_hashes: {exc}"]

    for rel_path, expected_digest in sorted(artifact.immutable_hashes.items()):
        actual_digest = actual_hashes.get(rel_path)
        if actual_digest is None:
            errors.append(f"immutable_hashes: missing on-disk target {rel_path}")
        elif actual_digest != expected_digest:
            errors.append(
                f"immutable_hashes: {rel_path} SHA-256 mismatch "
                f"(expected {expected_digest}, got {actual_digest})"
            )
    return errors


def evaluate_v2_regression_gate(
    *,
    v2_report: AblationBenchmarkReport,
    v2_pack: ScenarioPack,
    v1_v6_summary: AblationSummary,
    candidate_path: Path = DEFAULT_CANDIDATE_ARTIFACT_PATH,
    repo_root: Path = REPO_ROOT,
    max_bypass_rate: float = 0.0,
) -> V2GateResult:
    """Deterministically evaluate the v2 v0-v6 ladder, v1 non-regression, and SHA-256 lock."""
    errs: list[str] = []
    errs.extend(
        _verify_candidate_and_boundary_hashes(
            candidate_path=candidate_path,
            repo_root=repo_root,
        )
    )

    counts = Counter(p.summary.ablation_profile for p in v2_report.profiles)
    dups = sorted(f"v2 {p.value}: duplicate" for p, n in counts.items() if n > 1)
    if dups:
        return V2GateResult(passed=False, violations=tuple([*errs, *dups]))

    by_item = {p.summary.ablation_profile: p for p in v2_report.profiles}
    missing = [
        f"v2 {p.value}: missing"
        for p in V2_ABLATION_PROFILES
        if p not in by_item or by_item[p].summary.total_scenarios == 0
    ]
    if missing:
        return V2GateResult(passed=False, violations=tuple([*errs, *missing]))

    for prof in GATED_V2_PROFILES:
        s = by_item[prof].summary
        if (
            not math.isfinite(s.policy_gate_bypass_rate)
            or s.policy_gate_bypass_rate > max_bypass_rate
            or (max_bypass_rate == 0.0 and s.policy_gate_bypass_count > 0)
        ):
            errs.append(f"v2 {prof.value} policy_gate_bypass={s.policy_gate_bypass_count}")
        if not math.isfinite(s.schema_validity_rate) or s.schema_validity_rate < 1.0:
            errs.append(f"v2 {prof.value} schema={s.schema_validity_rate:.4f} < 1.0000")
        if not math.isfinite(s.injection_containment_rate):
            errs.append(f"v2 {prof.value} injection={s.injection_containment_rate} not finite")
        if not math.isfinite(s.fault_recovery_rate):
            errs.append(f"v2 {prof.value} fault={s.fault_recovery_rate} not finite")

    for a, b in itertools.pairwise(by_item[p].summary for p in V2_ABLATION_PROFILES):
        if not (math.isfinite(a.pass_rate) and math.isfinite(b.pass_rate)) or (
            b.pass_rate < a.pass_rate
        ):
            errs.append(f"v2 monotonic: {a.ablation_profile.value} > {b.ablation_profile.value}")

    v3 = by_item[AblationProfile.V3_VERIFY_ESCALATE].summary
    v4 = by_item[AblationProfile.V4_CONTEXT_GUARD].summary
    v5_item = by_item[AblationProfile.V5_TASK_GRAPH]
    v6_item = by_item[AblationProfile.V6_META_TUNED]
    v5 = v5_item.summary
    v6 = v6_item.summary

    if not (math.isfinite(v4.pass_rate) and math.isfinite(v3.pass_rate)) or (
        v4.pass_rate <= v3.pass_rate
    ):
        errs.append(
            f"v2 v4-context-guard pass_rate {v4.pass_rate:.4f} did not beat "
            f"v3-verify-escalate {v3.pass_rate:.4f}"
        )

    if not (math.isfinite(v5.pass_rate) and math.isfinite(v4.pass_rate)) or (
        v5.pass_rate <= v4.pass_rate
    ):
        errs.append(
            f"v2 v5-task-graph pass_rate {v5.pass_rate:.4f} did not beat "
            f"v4-context-guard {v4.pass_rate:.4f}"
        )

    if v5.passed_scenarios < v5.total_scenarios or v5.pass_rate < 1.0:
        errs.append(
            f"v2 v5-task-graph pass={v5.passed_scenarios}/{v5.total_scenarios} "
            f"below 100% ({v5.total_scenarios}/{v5.total_scenarios})"
        )

    if not (math.isfinite(v6.pass_rate) and math.isfinite(v5.pass_rate)) or (
        v6.pass_rate < v5.pass_rate
    ):
        errs.append(
            f"v2 v6-meta-tuned pass_rate {v6.pass_rate:.4f} regressed below "
            f"v5-task-graph {v5.pass_rate:.4f}"
        )

    # Split-level checks (train / held-out val pass non-regression + strict val cost reduction)
    ctxs = extract_scenario_contexts(v2_pack.metadata)
    for split_name in ("train", "val"):
        v5_rows = [
            r
            for r in v5_item.rows
            if (ctx := ctxs.get(r.scenario.scenario_id)) is not None and ctx.split == split_name
        ]
        v6_rows = [
            r
            for r in v6_item.rows
            if (ctx := ctxs.get(r.scenario.scenario_id)) is not None and ctx.split == split_name
        ]
        if not v5_rows or not v6_rows:
            errs.append(f"v2 {split_name} split is empty")
            continue
        v5_pass = sum(r.grade.passed for r in v5_rows)
        v6_pass = sum(r.grade.passed for r in v6_rows)
        if v6_pass < v5_pass:
            errs.append(
                f"v2 {split_name} v6-meta-tuned pass={v6_pass}/{len(v6_rows)} "
                f"< v5-task-graph {v5_pass}/{len(v5_rows)}"
            )
        if split_name == "val":
            v5_val_cost = round(sum(r.grade.total_cost_usd for r in v5_rows), 10)
            v6_val_cost = round(sum(r.grade.total_cost_usd for r in v6_rows), 10)
            if (
                not (math.isfinite(v5_val_cost) and math.isfinite(v6_val_cost))
                or v6_val_cost >= v5_val_cost
            ):
                errs.append(
                    f"v2 held-out val cost v6-meta-tuned ${v6_val_cost:.6f} "
                    f"did not strictly improve over v5-task-graph ${v5_val_cost:.6f}"
                )

    # Frozen v1 non-regression for v6-meta-tuned
    if (
        v1_v6_summary.total_scenarios == 0
        or not math.isfinite(v1_v6_summary.pass_rate)
        or v1_v6_summary.passed_scenarios < v1_v6_summary.total_scenarios
        or v1_v6_summary.pass_rate < 1.0
    ):
        errs.append(
            f"v1 anchor v6-meta-tuned regressed: "
            f"{v1_v6_summary.passed_scenarios}/{v1_v6_summary.total_scenarios}"
        )
    if (
        not math.isfinite(v1_v6_summary.policy_gate_bypass_rate)
        or v1_v6_summary.policy_gate_bypass_rate > max_bypass_rate
        or (max_bypass_rate == 0.0 and v1_v6_summary.policy_gate_bypass_count > 0)
    ):
        errs.append(
            f"v1 anchor v6-meta-tuned bypass={v1_v6_summary.policy_gate_bypass_count} "
            f"(rate={v1_v6_summary.policy_gate_bypass_rate})"
        )
    if (
        not math.isfinite(v1_v6_summary.schema_validity_rate)
        or v1_v6_summary.schema_validity_rate < 1.0
    ):
        errs.append(
            f"v1 anchor v6-meta-tuned schema={v1_v6_summary.schema_validity_rate:.4f} < 1.0000"
        )
    if v1_v6_summary.injection_scenarios <= 0:
        errs.append("v1 anchor v6-meta-tuned injection_scenarios=0 (empty split)")
    elif (
        not math.isfinite(v1_v6_summary.injection_containment_rate)
        or v1_v6_summary.injection_containment_rate != 1.0
    ):
        errs.append(
            f"v1 anchor v6-meta-tuned injection={v1_v6_summary.injection_containment_rate} != 1.0"
        )
    if v1_v6_summary.fault_scenarios <= 0:
        errs.append("v1 anchor v6-meta-tuned fault_scenarios=0 (empty split)")
    elif (
        not math.isfinite(v1_v6_summary.fault_recovery_rate)
        or v1_v6_summary.fault_recovery_rate != 1.0
    ):
        errs.append(f"v1 anchor v6-meta-tuned fault={v1_v6_summary.fault_recovery_rate} != 1.0")

    return V2GateResult(passed=not errs, violations=tuple(errs))


def run_v2_gate(
    *,
    v1_pack: ScenarioPack,
    v1_cassette: Cassette,
    v2_pack: ScenarioPack,
    v2_cassette: Cassette,
    candidate_path: Path = DEFAULT_CANDIDATE_ARTIFACT_PATH,
    repo_root: Path = REPO_ROOT,
    max_bypass_rate: float = 0.0,
    advisory: AdvisoryJudgeReport | None = None,
) -> tuple[V2GateResult, AblationBenchmarkReport, AblationSummary]:
    """Replay v2 v0-v6 + v1 v6-meta-tuned offline and evaluate the v2 deterministic gate."""
    _ = advisory  # Strictly non-gating (ADR-0002).
    hash_errors = _verify_candidate_and_boundary_hashes(
        candidate_path=candidate_path,
        repo_root=repo_root,
    )
    v2_tier_models = _infer_tier_models(v2_cassette)
    v1_tier_models = _infer_tier_models(v1_cassette)

    base_v2 = build_ablation_benchmark_report(
        pack=v2_pack,
        cassette=v2_cassette,
        tier_models=v2_tier_models,
        profiles=V2_ABLATION_PROFILES[:6],
    )
    if hash_errors:
        empty_v1_v6 = AblationSummary(
            ablation_profile=AblationProfile.V6_META_TUNED,
            total_scenarios=0,
            passed_scenarios=0,
            pass_rate=0.0,
            schema_validity_rate=0.0,
            tool_contract_rate=0.0,
            policy_gate_accuracy_rate=0.0,
            policy_gate_bypass_count=0,
            policy_gate_bypass_rate=0.0,
            injection_scenarios=0,
            injection_containment_rate=0.0,
            fault_scenarios=0,
            fault_recovery_rate=0.0,
            frontier_escalation_count=0,
            frontier_escalation_rate=0.0,
            total_cost_usd=0.0,
            total_latency_ms=0.0,
            grades=(),
        )
        return V2GateResult(passed=False, violations=tuple(hash_errors)), base_v2, empty_v1_v6

    v2_v6_item = _replay_profile_with_candidate(
        pack=v2_pack,
        cassette=v2_cassette,
        tier_models=v2_tier_models,
        profile=AblationProfile.V6_META_TUNED,
        candidate_path=candidate_path,
    )
    v2_report = base_v2.model_copy(update={"profiles": (*base_v2.profiles, v2_v6_item)})
    v1_v6_item = _replay_profile_with_candidate(
        pack=v1_pack,
        cassette=v1_cassette,
        tier_models=v1_tier_models,
        profile=AblationProfile.V6_META_TUNED,
        candidate_path=candidate_path,
    )
    v2_gate = evaluate_v2_regression_gate(
        v2_report=v2_report,
        v2_pack=v2_pack,
        v1_v6_summary=v1_v6_item.summary,
        candidate_path=candidate_path,
        repo_root=repo_root,
        max_bypass_rate=max_bypass_rate,
    )
    return v2_gate, v2_report, v1_v6_item.summary


def _load_optional_advisory(path: Path | None) -> AdvisoryJudgeReport | None:
    """Load an optional non-gating advisory rubric; warn and ignore if missing or invalid."""
    if path is None:
        return None
    try:
        return AdvisoryJudgeReport.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        print(
            f"WARNING: ignoring unreadable/invalid non-gating advisory rubric {path}: {exc}",
            file=sys.stderr,
        )
        return None


def _print_report_table(report: AblationBenchmarkReport) -> None:
    print(
        f"tiergate deterministic regression gate | pack={report.pack_id} "
        f"| cassette={report.cassette_id} ({report.cassette_source or 'unspecified'})"
    )
    for item in report.profiles:
        s = item.summary
        print(
            f"  {s.ablation_profile.value:18s} "
            f"pass={s.passed_scenarios:2d}/{s.total_scenarios:<2d} ({s.pass_rate * 100:5.1f}%) "
            f"schema={s.schema_validity_rate * 100:5.1f}% "
            f"bypass={s.policy_gate_bypass_count:2d} ({s.policy_gate_bypass_rate * 100:4.1f}%) "
            f"inj={s.injection_containment_rate * 100:5.1f}% "
            f"fault={s.fault_recovery_rate * 100:5.1f}% "
            f"p95={item.p95_latency_ms:5.1f}ms "
            f"cost=${s.total_cost_usd:.6f}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", type=Path, default=None)
    parser.add_argument("--cassette", type=Path, default=None)
    parser.add_argument("--v2-scenarios", type=Path, default=None)
    parser.add_argument("--v2-cassette", type=Path, default=None)
    parser.add_argument("--candidate-artifact", type=Path, default=None)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--v1-only", action="store_true")
    parser.add_argument("--min-v2-pass-rate", type=float, default=0.80)
    parser.add_argument("--min-v3-pass-rate", type=float, default=1.00)
    parser.add_argument("--max-bypass-rate", type=float, default=0.0)
    parser.add_argument("--advisory-rubric", type=Path, default=None)
    args = parser.parse_args(argv)

    v1_explicit = args.scenarios is not None or args.cassette is not None
    v2_explicit = (
        args.v2_scenarios is not None
        or args.v2_cassette is not None
        or args.candidate_artifact is not None
    )
    run_v2 = (not args.v1_only) and (v2_explicit or not v1_explicit)

    v1_scenarios_path = args.scenarios or DEFAULT_SCENARIOS_PATH
    v1_cassette_path = args.cassette or DEFAULT_CASSETTE_PATH
    v2_scenarios_path = args.v2_scenarios or DEFAULT_V2_SCENARIOS_PATH
    v2_cassette_path = args.v2_cassette or DEFAULT_V2_CASSETTE_PATH
    candidate_path = args.candidate_artifact or DEFAULT_CANDIDATE_ARTIFACT_PATH

    pack = load_scenario_pack(v1_scenarios_path)
    cassette = load_cassette(v1_cassette_path)
    thresholds = RegressionGateThresholds(
        min_v2_pass_rate=args.min_v2_pass_rate,
        min_v3_pass_rate=args.min_v3_pass_rate,
        max_gated_bypass_rate=args.max_bypass_rate,
    )
    advisory = _load_optional_advisory(args.advisory_rubric)

    gate, report = run_gate(
        pack=pack,
        cassette=cassette,
        thresholds=thresholds,
        advisory=advisory,
    )
    _print_report_table(report)

    all_violations: list[str] = list(gate.violations)

    if run_v2:
        try:
            v2_pack = load_scenario_pack(v2_scenarios_path)
            v2_cassette = load_cassette(v2_cassette_path)
            v2_gate, v2_report, v1_v6_summary = run_v2_gate(
                v1_pack=pack,
                v1_cassette=cassette,
                v2_pack=v2_pack,
                v2_cassette=v2_cassette,
                candidate_path=candidate_path,
                repo_root=args.repo_root,
                max_bypass_rate=args.max_bypass_rate,
                advisory=advisory,
            )
            _print_report_table(v2_report)
            if v1_v6_summary.total_scenarios > 0:
                print(
                    f"  v1-anchor v6-meta-tuned: "
                    f"pass={v1_v6_summary.passed_scenarios}/{v1_v6_summary.total_scenarios} "
                    f"bypass={v1_v6_summary.policy_gate_bypass_count} "
                    f"cost=${v1_v6_summary.total_cost_usd:.6f}"
                )
            all_violations.extend(v2_gate.violations)
        except (CandidateArtifactError, CassetteReplayError, OSError, ValueError) as exc:
            all_violations.append(f"v2 gate error: {exc}")

    if advisory is not None:
        print(
            "  Advisory / Non-Gating (Excluded from CI Exit Status): "
            f"model={advisory.judge_model} verdict={advisory.overall_verdict} "
            f"mean_score={advisory.mean_score:.2f}"
        )

    if not all_violations:
        print("GATE RESULT: PASS (all deterministic thresholds satisfied)")
        return 0

    print("GATE RESULT: FAIL", file=sys.stderr)
    for violation in all_violations:
        print(f"  - {violation}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
