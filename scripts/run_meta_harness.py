#!/usr/bin/env python3
"""Offline bounded Meta-Harness CLI (v6-meta-tuned) with dual proposers and SHA-256 lock."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

from tiergate import (
    MAX_RECORDING_SPEND_CAP_USD,
    Cassette,
    CassetteReplayClient,
    CassetteReplayError,
    GenAIConfigError,
    GoogleGenAIClient,
    ModelPricing,
    Tier,
    TierModelMap,
    load_cassette,
    load_scenario_pack,
)
from tiergate.meta import (
    DEFAULT_AUDIT_ARTIFACT_PATH,
    DEFAULT_CANDIDATE_ARTIFACT_PATH,
    BaselineProposer,
    CandidateProposer,
    GeminiProposer,
    ImmutableBoundaryDriftError,
    run_meta_harness,
)
from tiergate.recorder import SecretLeakError

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_V2_SCENARIOS = Path("data/scenarios/runbook_triage_v2.json")
DEFAULT_V2_CASSETTE = Path("data/cassettes/runbook_triage_v2.json")
DEFAULT_V1_SCENARIOS = Path("data/scenarios/runbook_triage_v1.json")
DEFAULT_V1_CASSETTE = Path("data/cassettes/runbook_triage_v1.json")
DEFAULT_PROPOSER_CASSETTE = Path("data/cassettes/meta_proposer_v2.json")

DEFAULT_TIER_MODELS = TierModelMap(
    fast="gemini-3.5-flash-lite",
    balanced="gemini-helium",
    frontier="gemini-4-neon",
)
DEFAULT_PRICING: Mapping[str, ModelPricing] = {
    "gemini-3.5-flash-lite": ModelPricing(input_per_million_usd=0.10, output_per_million_usd=0.40),
    "gemini-helium": ModelPricing(input_per_million_usd=0.30, output_per_million_usd=2.50),
    "gemini-4-neon": ModelPricing(input_per_million_usd=1.25, output_per_million_usd=10.00),
}


def infer_tier_models(cassette: Cassette) -> TierModelMap:
    """Resolve TierModelMap deterministically from Cassette entries with safe defaults."""
    by_tier: dict[Tier, set[str]] = {tier: set() for tier in Tier}
    for entry in cassette.entries:
        by_tier[entry.tier].add(entry.model_id)
    resolved: dict[Tier, str] = {}
    for tier in Tier:
        models = sorted(by_tier[tier])
        if len(models) > 1:
            raise ValueError(
                f"Cassette {cassette.cassette_id!r} maps {tier.value!r} "
                f"to multiple models: {models}"
            )
        resolved[tier] = models[0] if models else DEFAULT_TIER_MODELS.resolve(tier)
    return TierModelMap(
        fast=resolved[Tier.FAST],
        balanced=resolved[Tier.BALANCED],
        frontier=resolved[Tier.FRONTIER],
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--proposer",
        choices=("baseline", "gemini"),
        default="baseline",
        help="Candidate proposer: 'baseline' (keyless deterministic default) or 'gemini'.",
    )
    parser.add_argument("--v2-scenarios", type=Path, default=DEFAULT_V2_SCENARIOS)
    parser.add_argument("--v2-cassette", type=Path, default=DEFAULT_V2_CASSETTE)
    parser.add_argument("--v1-scenarios", type=Path, default=DEFAULT_V1_SCENARIOS)
    parser.add_argument("--v1-cassette", type=Path, default=DEFAULT_V1_CASSETTE)
    parser.add_argument("--proposer-cassette", type=Path, default=DEFAULT_PROPOSER_CASSETTE)
    parser.add_argument(
        "--live-proposer",
        action="store_true",
        help="For --proposer gemini only: invoke live GoogleGenAIClient using GEMINI_API_KEY.",
    )
    parser.add_argument("--pricing-file", type=Path, default=None)
    parser.add_argument("--spend-cap", type=float, default=MAX_RECORDING_SPEND_CAP_USD)
    parser.add_argument("--max-candidates", type=int, default=8)
    parser.add_argument("--candidate-out", type=Path, default=DEFAULT_CANDIDATE_ARTIFACT_PATH)
    parser.add_argument("--audit-out", type=Path, default=DEFAULT_AUDIT_ARTIFACT_PATH)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument(
        "--expected-hashes",
        type=Path,
        default=None,
        help="Optional JSON manifest of expected SHA-256 hashes for policy.py and grader.py.",
    )
    parser.add_argument(
        "--require-promotion",
        action="store_true",
        help="Exit non-zero if no candidate passes the promotion gate.",
    )
    return parser


def _load_pricing(path: Path | None) -> Mapping[str, ModelPricing]:
    merged = dict(DEFAULT_PRICING)
    if path is not None:
        raw: object = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Expected JSON object in {path}")
        for model_id, entry in cast(dict[object, object], raw).items():
            merged[str(model_id)] = ModelPricing.model_validate(entry)
    return merged


def _load_expected_hashes(path: Path | None) -> Mapping[str, str] | None:
    if path is None:
        return None
    raw: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in {path}")
    raw_map = cast(dict[object, object], raw)
    if not all(isinstance(k, str) and isinstance(v, str) for k, v in raw_map.items()):
        raise ValueError(f"Expected str->str mapping in {path}")
    return {str(k): str(v) for k, v in raw_map.items()}


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.max_candidates <= 0:
        print("Error: --max-candidates must be positive.", file=sys.stderr)
        return 2
    if args.live_proposer and args.proposer != "gemini":
        print("Error: --live-proposer requires --proposer gemini.", file=sys.stderr)
        return 2

    try:
        v2_pack = load_scenario_pack(args.v2_scenarios)
        v2_cassette = load_cassette(args.v2_cassette)
        v1_pack = load_scenario_pack(args.v1_scenarios)
        v1_cassette = load_cassette(args.v1_cassette)
        tier_models = infer_tier_models(v2_cassette)
        v1_tier_models = infer_tier_models(v1_cassette)
        expected_hashes = _load_expected_hashes(args.expected_hashes)

        proposer: CandidateProposer
        if args.proposer == "baseline":
            proposer = BaselineProposer()
        elif args.live_proposer:
            pricing = _load_pricing(args.pricing_file)
            client = GoogleGenAIClient(
                pricing=pricing, spend_cap_usd=args.spend_cap, env=os.environ
            )
            proposer = GeminiProposer(provider=client, tier_models=tier_models)
        else:
            prop_cas = load_cassette(args.proposer_cassette)
            proposer = GeminiProposer(
                provider=CassetteReplayClient(prop_cas), tier_models=tier_models
            )

        result = run_meta_harness(
            v2_pack=v2_pack,
            v2_cassette=v2_cassette,
            v1_pack=v1_pack,
            v1_cassette=v1_cassette,
            tier_models=tier_models,
            v1_tier_models=v1_tier_models,
            proposer=proposer,
            repo_root=args.repo_root,
            max_candidates=args.max_candidates,
            expected_hashes=expected_hashes,
            candidate_output_path=args.candidate_out,
            audit_output_path=args.audit_out,
        )
    except (
        ImmutableBoundaryDriftError,
        GenAIConfigError,
        CassetteReplayError,
        SecretLeakError,
        ValueError,
        OSError,
    ) as exc:
        print(f"Meta-Harness error: {exc}", file=sys.stderr)
        return 1

    au = result.audit
    print(
        f"Meta-Harness ({au.proposer}) | evaluated={len(au.evaluations)} | promoted={au.promoted}"
    )
    print(
        f"  baseline v2 train: pass={au.baseline_train.passed_scenarios}/"
        f"{au.baseline_train.total_scenarios} cost=${au.baseline_train.estimated_cost_usd:.6f} "
        f"p95={au.baseline_train.p95_latency_ms:.1f}ms"
    )
    print(
        f"  baseline v2 val:   pass={au.baseline_val.passed_scenarios}/"
        f"{au.baseline_val.total_scenarios} cost=${au.baseline_val.estimated_cost_usd:.6f} "
        f"p95={au.baseline_val.p95_latency_ms:.1f}ms"
    )
    print(
        f"  baseline v1:       pass={au.baseline_v1.passed_scenarios}/"
        f"{au.baseline_v1.total_scenarios} cost=${au.baseline_v1.estimated_cost_usd:.6f} "
        f"p95={au.baseline_v1.p95_latency_ms:.1f}ms"
    )
    for ev in au.evaluations:
        status = "PROMOTED" if ev.promoted else f"REJECTED({ev.rejection_reason})"
        val_s = (
            f"val_cost=${ev.val_metrics.estimated_cost_usd:.6f}"
            if ev.val_metrics is not None
            else "val=n/a"
        )
        print(f"  - {ev.candidate_sha256[:12]} {status} | {val_s} | {ev.rationale}")
    print(f"  audit artifact:     {args.audit_out}")
    if result.artifact is not None:
        print(f"  candidate artifact: {args.candidate_out} ({result.artifact.candidate_sha256})")
    elif args.require_promotion:
        print("Error: no candidate promoted under --require-promotion.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
