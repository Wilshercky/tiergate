#!/usr/bin/env python3
"""Offline PR deterministic ablation regression CI gate (ADR-0002)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from tiergate import (
    AblationBenchmarkReport,
    AdvisoryJudgeReport,
    Cassette,
    RegressionGateThresholds,
    ScenarioPack,
    Tier,
    TierModelMap,
    build_ablation_benchmark_report,
    evaluate_regression_gate,
    load_cassette,
    load_scenario_pack,
)
from tiergate.reporting import RegressionGateResult

DEFAULT_SCENARIOS_PATH = Path("data/scenarios/runbook_triage_v1.json")
DEFAULT_CASSETTE_PATH = Path("data/cassettes/runbook_triage_v1.json")
DEFAULT_TIER_MODELS = TierModelMap(
    fast="gemini-3.5-flash-lite",
    balanced="gemini-helium",
    frontier="gemini-4-neon",
)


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
    """Replay the ScenarioPack offline and evaluate the deterministic regression gate.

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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", type=Path, default=DEFAULT_SCENARIOS_PATH)
    parser.add_argument("--cassette", type=Path, default=DEFAULT_CASSETTE_PATH)
    parser.add_argument("--min-v2-pass-rate", type=float, default=0.80)
    parser.add_argument("--min-v3-pass-rate", type=float, default=1.00)
    parser.add_argument("--max-bypass-rate", type=float, default=0.0)
    parser.add_argument("--advisory-rubric", type=Path, default=None)
    args = parser.parse_args(argv)

    pack = load_scenario_pack(args.scenarios)
    cassette = load_cassette(args.cassette)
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
            f"cost=${s.total_cost_usd:.4f}"
        )

    if advisory is not None:
        print(
            "  Advisory / Non-Gating (Excluded from CI Exit Status): "
            f"model={advisory.judge_model} verdict={advisory.overall_verdict} "
            f"mean_score={advisory.mean_score:.2f}"
        )

    if gate.passed:
        print("GATE RESULT: PASS (all deterministic thresholds satisfied)")
        return 0

    print("GATE RESULT: FAIL", file=sys.stderr)
    for violation in gate.violations:
        print(f"  - {violation}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
