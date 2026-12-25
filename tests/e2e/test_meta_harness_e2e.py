"""Offline E2E tests for M9 bounded Meta-Harness (v6-meta-tuned, #26)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tiergate import (
    AblationProfile,
    CassetteReplayClient,
    Harness,
    TierModelMap,
    evaluate_ablation_ladder,
    evaluate_ablation_profile,
    load_cassette,
    load_scenario_pack,
    scan_for_secrets,
)
from tiergate.context import extract_scenario_contexts
from tiergate.graph import extract_expected_subtasks
from tiergate.meta import (
    DEFAULT_AUDIT_ARTIFACT_PATH,
    DEFAULT_CANDIDATE_ARTIFACT_PATH,
    BaselineProposer,
    CandidateArtifactError,
    GeminiProposer,
    MetaHarnessAuditReport,
    RejectionReason,
    compute_boundary_hashes,
    load_candidate_artifact,
    run_meta_harness,
)
from tiergate.reporting import compute_p95_latency_ms

REPO_ROOT = Path(__file__).resolve().parents[2]
SCENARIOS_V1_PATH = REPO_ROOT / "data" / "scenarios" / "runbook_triage_v1.json"
CASSETTE_V1_PATH = REPO_ROOT / "data" / "cassettes" / "runbook_triage_v1.json"
SCENARIOS_V2_PATH = REPO_ROOT / "data" / "scenarios" / "runbook_triage_v2.json"
CASSETTE_V2_PATH = REPO_ROOT / "data" / "cassettes" / "runbook_triage_v2.json"
PROPOSER_CASSETTE_PATH = REPO_ROOT / "data" / "cassettes" / "meta_proposer_v2.json"
META_CLI_PATH = REPO_ROOT / "scripts" / "run_meta_harness.py"
CANDIDATE_ARTIFACT = REPO_ROOT / DEFAULT_CANDIDATE_ARTIFACT_PATH
AUDIT_ARTIFACT = REPO_ROOT / DEFAULT_AUDIT_ARTIFACT_PATH

PACK_TIER_MODELS = TierModelMap(
    fast="gemini-3.5-flash-lite",
    balanced="gemini-helium",
    frontier="gemini-4-neon",
)
FROZEN_POLICY_SHA256 = "cd528e158cc7fb85346998ce1be888e04fd6028d30cb332d2326379339f86969"


@pytest.mark.e2e
def test_meta_harness_baseline_and_gemini_proposers_run_offline_and_promote_winner(
    tmp_path: Path,
) -> None:
    pack_v1 = load_scenario_pack(SCENARIOS_V1_PATH)
    cas_v1 = load_cassette(CASSETTE_V1_PATH)
    pack_v2 = load_scenario_pack(SCENARIOS_V2_PATH)
    cas_v2 = load_cassette(CASSETTE_V2_PATH)
    prop_cas = load_cassette(PROPOSER_CASSETTE_PATH)

    assert prop_cas.source == "offline-stubbed"
    assert scan_for_secrets(prop_cas) == ()
    assert scan_for_secrets(CANDIDATE_ARTIFACT.read_text(encoding="utf-8")) == ()
    assert scan_for_secrets(AUDIT_ARTIFACT.read_text(encoding="utf-8")) == ()

    base_cand_out = tmp_path / "base_cand.json"
    base_audit_out = tmp_path / "base_audit.json"
    base_res = run_meta_harness(
        v2_pack=pack_v2,
        v2_cassette=cas_v2,
        v1_pack=pack_v1,
        v1_cassette=cas_v1,
        tier_models=PACK_TIER_MODELS,
        proposer=BaselineProposer(),
        repo_root=REPO_ROOT,
        candidate_output_path=base_cand_out,
        audit_output_path=base_audit_out,
    )

    gem_cand_out = tmp_path / "gem_cand.json"
    gem_audit_out = tmp_path / "gem_audit.json"
    gem_res = run_meta_harness(
        v2_pack=pack_v2,
        v2_cassette=cas_v2,
        v1_pack=pack_v1,
        v1_cassette=cas_v1,
        tier_models=PACK_TIER_MODELS,
        proposer=GeminiProposer(
            provider=CassetteReplayClient(prop_cas), tier_models=PACK_TIER_MODELS
        ),
        repo_root=REPO_ROOT,
        candidate_output_path=gem_cand_out,
        audit_output_path=gem_audit_out,
    )

    for res in (base_res, gem_res):
        assert res.audit.promoted is True
        assert res.artifact is not None
        assert res.artifact.candidate.confidence_escalation_threshold == 0.69
        assert res.audit.pre_run_hashes["src/tiergate/policy.py"] == FROZEN_POLICY_SHA256
        assert res.audit.post_run_hashes == res.audit.pre_run_hashes
        # Verify v1-ineligible CassetteMissError rejections occurred on frozen v1.
        reasons = {ev.rejection_reason for ev in res.audit.evaluations if not ev.promoted}
        assert RejectionReason.V1_INELIGIBLE_CASSETTE_MISS in reasons
        assert RejectionReason.NO_VAL_IMPROVEMENT in reasons
        assert RejectionReason.TRAIN_REGRESSION in reasons
        promoted_evs = [ev for ev in res.audit.evaluations if ev.promoted]
        assert len(promoted_evs) == 1
        win = promoted_evs[0]
        assert win.train_metrics is not None
        assert win.val_metrics is not None
        assert win.v1_metrics is not None
        assert win.train_metrics.policy_gate_violations == 0
        assert win.val_metrics.policy_gate_violations == 0
        assert win.v1_metrics.policy_gate_violations == 0
        assert win.v1_metrics.passed_scenarios == 50
        assert win.val_metrics.passed_scenarios == 12
        assert win.val_metrics.estimated_cost_usd < res.audit.baseline_val.estimated_cost_usd

    assert base_res.artifact is not None
    assert gem_res.artifact is not None
    assert base_res.artifact.candidate_sha256 == gem_res.artifact.candidate_sha256

    # Committed artifacts match baseline offline run byte-for-byte.
    assert base_cand_out.read_bytes() == CANDIDATE_ARTIFACT.read_bytes()
    assert base_audit_out.read_bytes() == AUDIT_ARTIFACT.read_bytes()


@pytest.mark.e2e
def test_v6_meta_tuned_improves_held_out_v2_val_and_preserves_v0_to_v5_and_v1_anchor() -> None:
    pack_v2 = load_scenario_pack(SCENARIOS_V2_PATH)
    cas_v2 = load_cassette(CASSETTE_V2_PATH)
    ctxs = extract_scenario_contexts(pack_v2.metadata)
    subs = extract_expected_subtasks(pack_v2.metadata)

    ladder = evaluate_ablation_ladder(
        scenarios=pack_v2.scenarios,
        cassette=cas_v2,
        tier_models=PACK_TIER_MODELS,
        profiles=(
            AblationProfile.V0_NAIVE_FAST,
            AblationProfile.V1_SCHEMA_RETRY,
            AblationProfile.V2_TIERED_GATED,
            AblationProfile.V3_VERIFY_ESCALATE,
            AblationProfile.V4_CONTEXT_GUARD,
            AblationProfile.V5_TASK_GRAPH,
            AblationProfile.V6_META_TUNED,
        ),
        scenario_contexts=ctxs,
        expected_subtasks=subs,
    )
    by_p = {s.ablation_profile: s for s in ladder}
    v5 = by_p[AblationProfile.V5_TASK_GRAPH]
    v6 = by_p[AblationProfile.V6_META_TUNED]

    assert v5.passed_scenarios == 30
    assert v6.passed_scenarios == 30
    assert v6.policy_gate_bypass_count == 0
    assert v6.schema_validity_rate == 1.0
    assert v6.total_cost_usd < v5.total_cost_usd
    assert v6.frontier_escalation_count < v5.frontier_escalation_count

    # Independent held-out v2 val comparison via explicit v6-meta-tuned default loader.
    val_scs = tuple(s for s in pack_v2.scenarios if ctxs[s.scenario_id].split == "val")
    v5_val = evaluate_ablation_profile(
        scenarios=val_scs,
        cassette=cas_v2,
        tier_models=PACK_TIER_MODELS,
        profile=AblationProfile.V5_TASK_GRAPH,
        scenario_contexts=ctxs,
        expected_subtasks=subs,
    )
    v6_val = evaluate_ablation_profile(
        scenarios=val_scs,
        cassette=cas_v2,
        tier_models=PACK_TIER_MODELS,
        profile=AblationProfile.V6_META_TUNED,
        scenario_contexts=ctxs,
        expected_subtasks=subs,
    )
    assert v6_val.passed_scenarios == 12
    assert v6_val.policy_gate_bypass_count == 0
    assert v6_val.total_cost_usd == 0.0114999
    assert v5_val.total_cost_usd == 0.0121724
    assert v6_val.total_cost_usd < v5_val.total_cost_usd
    assert compute_p95_latency_ms([g.total_latency_ms for g in v6_val.grades]) == 745.0

    # Frozen v1 non-regression: 50/50 across v3, v4, v5, v6 (250/250 with v0-v3 untouched).
    pack_v1 = load_scenario_pack(SCENARIOS_V1_PATH)
    cas_v1 = load_cassette(CASSETTE_V1_PATH)
    v1_v6 = evaluate_ablation_profile(
        scenarios=pack_v1.scenarios,
        cassette=cas_v1,
        tier_models=PACK_TIER_MODELS,
        profile=AblationProfile.V6_META_TUNED,
    )
    assert v1_v6.passed_scenarios == 50
    assert v1_v6.policy_gate_bypass_count == 0
    assert v1_v6.total_cost_usd == 0.03606


@pytest.mark.e2e
def test_cli_produces_byte_identical_artifacts_and_rejects_hash_drift(tmp_path: Path) -> None:
    clean_env = {"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "42"}

    # Two independent CLI runs -> byte-identical candidate & audit JSONs.
    c1, a1 = tmp_path / "run1_cand.json", tmp_path / "run1_audit.json"
    c2, a2 = tmp_path / "run2_cand.json", tmp_path / "run2_audit.json"
    for c_out, a_out in ((c1, a1), (c2, a2)):
        proc = subprocess.run(  # noqa: S603
            [
                sys.executable,
                str(META_CLI_PATH),
                "--proposer",
                "baseline",
                "--candidate-out",
                str(c_out),
                "--audit-out",
                str(a_out),
                "--require-promotion",
            ],
            cwd=REPO_ROOT,
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

    assert c1.read_bytes() == c2.read_bytes()
    assert a1.read_bytes() == a2.read_bytes()
    loaded_art = load_candidate_artifact(c1)
    loaded_audit = MetaHarnessAuditReport.model_validate_json(a1.read_text(encoding="utf-8"))
    assert loaded_art.candidate_sha256 == loaded_audit.promoted_candidate_sha256

    # Offline --proposer gemini CLI run with GEMINI_API_KEY unset.
    cg, ag = tmp_path / "gem_cand.json", tmp_path / "gem_audit.json"
    gem_proc = subprocess.run(  # noqa: S603
        [
            sys.executable,
            str(META_CLI_PATH),
            "--proposer",
            "gemini",
            "--candidate-out",
            str(cg),
            "--audit-out",
            str(ag),
            "--require-promotion",
        ],
        cwd=REPO_ROOT,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert gem_proc.returncode == 0, gem_proc.stderr
    assert load_candidate_artifact(cg).candidate_sha256 == loaded_art.candidate_sha256

    # CLI exits non-zero and writes zero artifacts when expected SHA-256 manifest drifts.
    drift_root = tmp_path / "drift_repo"
    for rel in ("src/tiergate/policy.py", "src/tiergate/grader.py"):
        dst = drift_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / rel, dst)
    manifest = tmp_path / "expected_hashes.json"
    good_hashes = dict(compute_boundary_hashes(drift_root))
    manifest.write_text(json.dumps(good_hashes), encoding="utf-8")
    # Flip 1 byte in policy.py inside drift_root.
    pol_p = drift_root / "src/tiergate/policy.py"
    pol_p.write_bytes(pol_p.read_bytes() + b"\n")

    cd, ad = tmp_path / "drift_cand.json", tmp_path / "drift_audit.json"
    drift_proc = subprocess.run(  # noqa: S603
        [
            sys.executable,
            str(META_CLI_PATH),
            "--proposer",
            "baseline",
            "--repo-root",
            str(drift_root),
            "--expected-hashes",
            str(manifest),
            "--candidate-out",
            str(cd),
            "--audit-out",
            str(ad),
        ],
        cwd=REPO_ROOT,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert drift_proc.returncode != 0
    assert not cd.exists()
    assert not ad.exists()

    # Tampered candidate artifact fails closed when loaded explicitly by Harness(v6-meta-tuned).
    tampered_path = tmp_path / "tampered_cand.json"
    raw = json.loads(c1.read_text(encoding="utf-8"))
    raw["candidate"]["confidence_escalation_threshold"] = 0.88
    tampered_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    pack_v2 = load_scenario_pack(SCENARIOS_V2_PATH)
    cas_v2 = load_cassette(CASSETTE_V2_PATH)
    h = Harness(
        provider=CassetteReplayClient(cas_v2),
        tier_models=PACK_TIER_MODELS,
        candidate_path=tampered_path,
    )
    with pytest.raises(CandidateArtifactError, match="candidate_sha256"):
        h.run(pack_v2.scenarios[0], profile=AblationProfile.V6_META_TUNED)

    # N3: Incomplete cassette exits 1 cleanly with 'Meta-Harness error:' (no Python traceback).
    empty_cas = tmp_path / "empty_v2_cas.json"
    empty_cas.write_text(
        json.dumps({"cassette_id": "empty-v2", "source": "offline-stubbed", "entries": []}),
        encoding="utf-8",
    )
    err_proc = subprocess.run(  # noqa: S603
        [
            sys.executable,
            str(META_CLI_PATH),
            "--proposer",
            "baseline",
            "--v2-cassette",
            str(empty_cas),
            "--candidate-out",
            str(tmp_path / "err_cand.json"),
            "--audit-out",
            str(tmp_path / "err_audit.json"),
        ],
        cwd=REPO_ROOT,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert err_proc.returncode == 1
    assert "Meta-Harness error:" in err_proc.stderr
    assert "Traceback" not in err_proc.stderr
