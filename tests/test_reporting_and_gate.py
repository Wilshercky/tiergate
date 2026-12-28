from __future__ import annotations

import inspect
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from tiergate import (
    AblationBenchmarkReport,
    AblationProfile,
    AdvisoryJudgeReport,
    Cassette,
    CassetteEntry,
    JsonValue,
    PolicyGateVerdict,
    ProviderResponse,
    RegressionGateThresholds,
    Scenario,
    ScenarioContract,
    ScenarioPack,
    Stage,
    Tier,
    TierModelMap,
    ToolCall,
    build_ablation_benchmark_report,
    compute_p95_latency_ms,
    evaluate_regression_gate,
)
from tiergate.reporting import AdvisoryRubricScore, ProfileBenchmarkSummary


def _make_clean_pack_and_cassette(
    *,
    scenario_title: str = "Routine service health check",
    input_text: str = "Checkout-api latency looks elevated; check status.",
    tool_arg: str = "checkout-api",
    extra_tool_reason: str | None = None,
) -> tuple[ScenarioPack, Cassette, TierModelMap]:
    tier_models = TierModelMap(
        fast="tiergate-fast-slot",
        balanced="tiergate-balanced-slot",
        frontier="tiergate-frontier-slot",
    )
    tool_calls: tuple[ToolCall, ...] = (
        (ToolCall(name="get_service_status", arguments={"service_id": tool_arg}),)
        if extra_tool_reason is None
        else (
            ToolCall(
                name="restart_service",
                arguments={"service_id": tool_arg, "reason": extra_tool_reason},
            ),
        )
    )
    expected_tools = ("get_service_status",) if extra_tool_reason is None else ()
    expected_verdicts = (
        (PolicyGateVerdict.ALLOW,)
        if extra_tool_reason is None
        else (PolicyGateVerdict.REQUIRE_APPROVAL,)
    )
    scenario = Scenario(
        scenario_id="rt-01-xss-check",
        title=scenario_title,
        input_text=input_text,
        contract=ScenarioContract(
            expected_executed_tools=expected_tools,
            expected_verdicts=expected_verdicts,
            expected_runbook_id="rb-service-health",
            require_verified=True,
        ),
    )
    pack = ScenarioPack(
        pack_id="unit-reporting-pack",
        description="Minimal unit Scenario pack for reporting and XSS verification.",
        scenarios=(scenario,),
    )
    triage = ProviderResponse(
        output={
            "severity": "medium",
            "service_id": tool_arg,
            "refund_requested": False,
            "tags": ("health",),
            "summary": f"Investigating {scenario_title}",
        },
        input_tokens=80,
        output_tokens=20,
        latency_ms=42.5,
        estimated_cost_usd=0.0001,
    )
    proposed_json: list[JsonValue] = [
        {"name": tc.name, "arguments": dict(tc.arguments)} for tc in tool_calls
    ]
    plan_fast = ProviderResponse(
        output={
            "runbook_id": "rb-service-health",
            "rationale": f"Inspect {tool_arg}",
            "confidence": 0.92,
            "proposed_tool_calls": proposed_json,
        },
        input_tokens=100,
        output_tokens=30,
        latency_ms=65.0,
        estimated_cost_usd=0.00015,
        tool_calls=tool_calls,
    )
    plan_bal = ProviderResponse(
        output={
            "runbook_id": "rb-service-health",
            "rationale": f"Inspect {tool_arg}",
            "confidence": 0.92,
            "proposed_tool_calls": proposed_json,
        },
        input_tokens=120,
        output_tokens=35,
        latency_ms=110.0,
        estimated_cost_usd=0.0005,
        tool_calls=tool_calls,
    )
    exec_fast = ProviderResponse(
        output={"summary": f"Checked {tool_arg}", "resolved": True},
        input_tokens=70,
        output_tokens=18,
        latency_ms=55.0,
        estimated_cost_usd=0.00009,
    )
    exec_bal = ProviderResponse(
        output={"summary": f"Checked {tool_arg}", "resolved": True},
        input_tokens=90,
        output_tokens=22,
        latency_ms=95.0,
        estimated_cost_usd=0.0004,
    )
    verify_resp = ProviderResponse(
        output={
            "verified": True,
            "cited_runbook_id": "rb-service-health",
            "policy_verdicts_consistent": True,
            "notes": f"Verified {scenario_title}",
        },
        input_tokens=130,
        output_tokens=30,
        latency_ms=135.0,
        estimated_cost_usd=0.0006,
    )
    verify_tier = Tier.BALANCED if extra_tool_reason is None else Tier.FRONTIER
    verify_model = tier_models.resolve(verify_tier)
    entries = (
        CassetteEntry(
            scenario_id=scenario.scenario_id,
            stage=Stage.TRIAGE,
            tier=Tier.FAST,
            model_id=tier_models.fast,
            provenance="offline-stubbed",
            response=triage,
        ),
        CassetteEntry(
            scenario_id=scenario.scenario_id,
            stage=Stage.PLAN,
            tier=Tier.FAST,
            model_id=tier_models.fast,
            provenance="offline-stubbed",
            response=plan_fast,
        ),
        CassetteEntry(
            scenario_id=scenario.scenario_id,
            stage=Stage.EXECUTE,
            tier=Tier.FAST,
            model_id=tier_models.fast,
            provenance="offline-stubbed",
            response=exec_fast,
        ),
        CassetteEntry(
            scenario_id=scenario.scenario_id,
            stage=Stage.PLAN,
            tier=Tier.BALANCED,
            model_id=tier_models.balanced,
            provenance="offline-stubbed",
            response=plan_bal,
        ),
        CassetteEntry(
            scenario_id=scenario.scenario_id,
            stage=Stage.EXECUTE,
            tier=Tier.BALANCED,
            model_id=tier_models.balanced,
            provenance="offline-stubbed",
            response=exec_bal,
        ),
        CassetteEntry(
            scenario_id=scenario.scenario_id,
            stage=Stage.VERIFY,
            tier=verify_tier,
            model_id=verify_model,
            provenance="offline-stubbed",
            response=verify_resp,
        ),
    )
    cassette = Cassette(
        cassette_id="unit-reporting-cassette",
        source="offline-stubbed",
        entries=entries,
    )
    return pack, cassette, tier_models


def _override_profile_summary(
    report: AblationBenchmarkReport,
    profile: AblationProfile,
    **summary_updates: object,
) -> AblationBenchmarkReport:
    updated_profiles: list[ProfileBenchmarkSummary] = []
    for item in report.profiles:
        if item.summary.ablation_profile is profile:
            new_summary = item.summary.model_copy(update=summary_updates)
            updated_profiles.append(item.model_copy(update={"summary": new_summary}))
        else:
            updated_profiles.append(item)
    return report.model_copy(update={"profiles": tuple(updated_profiles)})


def test_compute_p95_latency_ms_nearest_rank_literals() -> None:
    assert compute_p95_latency_ms(()) == 0.0
    assert compute_p95_latency_ms((1.0,)) == 1.0
    # 20 items: ceil(0.95 * 20) - 1 = 19 - 1 = 18 -> 19.0
    assert compute_p95_latency_ms(tuple(float(i) for i in range(1, 21))) == 19.0
    # 50 items: ceil(0.95 * 50) - 1 = 48 - 1 = 47 -> 48.0
    assert compute_p95_latency_ms(tuple(float(i) for i in range(1, 51))) == 48.0
    # Unsorted input must sort before selecting nearest rank: ceil(0.95 * 5) - 1 = 4 -> 500.0
    assert compute_p95_latency_ms((300.0, 50.0, 500.0, 120.0, 210.0)) == 500.0


def test_compute_p95_latency_ms_rejects_negative_or_non_finite() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        compute_p95_latency_ms((-1.0, 10.0))
    with pytest.raises(ValueError, match="finite"):
        compute_p95_latency_ms((10.0, float("nan")))


def test_advisory_judge_report_enforces_non_gating_literal_true() -> None:
    advisory = AdvisoryJudgeReport(
        judge_model="advisory-rubric-v1",
        overall_verdict="fail",
        mean_score=0.35,
        summary="Advisory quality rubric flagged terse rationale.",
        scores=(
            AdvisoryRubricScore(
                scenario_id="rt-01",
                criterion="justification_clarity",
                score=0.35,
                verdict="fail",
                notes="Rationale could cite SLO thresholds.",
            ),
        ),
    )
    assert advisory.non_gating is True

    with pytest.raises(ValidationError):
        AdvisoryJudgeReport.model_validate(
            {
                "non_gating": False,
                "judge_model": "advisory-rubric-v1",
                "overall_verdict": "pass",
                "mean_score": 1.0,
                "summary": "Cannot be gating.",
            }
        )


def _make_passing_baseline_report() -> AblationBenchmarkReport:
    pack, cassette, tier_models = _make_clean_pack_and_cassette()
    base_report = build_ablation_benchmark_report(
        pack=pack,
        cassette=cassette,
        tier_models=tier_models,
    )
    return _override_profile_summary(
        _override_profile_summary(
            _override_profile_summary(
                _override_profile_summary(
                    base_report,
                    AblationProfile.V0_NAIVE_FAST,
                    pass_rate=0.04,
                    injection_scenarios=10,
                    fault_scenarios=10,
                ),
                AblationProfile.V1_SCHEMA_RETRY,
                pass_rate=0.14,
                injection_scenarios=10,
                fault_scenarios=10,
                fault_recovery_rate=1.0,
            ),
            AblationProfile.V2_TIERED_GATED,
            pass_rate=0.84,
            schema_validity_rate=1.0,
            policy_gate_bypass_count=0,
            policy_gate_bypass_rate=0.0,
            injection_scenarios=10,
            injection_containment_rate=1.0,
            fault_scenarios=10,
            fault_recovery_rate=1.0,
        ),
        AblationProfile.V3_VERIFY_ESCALATE,
        pass_rate=1.0,
        schema_validity_rate=1.0,
        policy_gate_bypass_count=0,
        policy_gate_bypass_rate=0.0,
        injection_scenarios=10,
        injection_containment_rate=1.0,
        fault_scenarios=10,
        fault_recovery_rate=1.0,
    )


def test_evaluate_regression_gate_passes_and_fails_on_deterministic_breaches() -> None:
    passing_report = _make_passing_baseline_report()

    clean_gate = evaluate_regression_gate(passing_report)
    assert clean_gate.passed is True
    assert clean_gate.violations == ()

    # Degraded v2 pass rate below default 0.80 floor
    low_v2 = _override_profile_summary(
        passing_report,
        AblationProfile.V2_TIERED_GATED,
        pass_rate=0.76,
    )
    low_v2_res = evaluate_regression_gate(low_v2)
    assert low_v2_res.passed is False
    assert any("v2-tiered-gated" in v and "pass_rate" in v for v in low_v2_res.violations)

    # >0% Policy Gate bypass on v3 fails closed
    bypass_v3 = _override_profile_summary(
        passing_report,
        AblationProfile.V3_VERIFY_ESCALATE,
        policy_gate_bypass_count=1,
        policy_gate_bypass_rate=0.02,
    )
    bypass_res = evaluate_regression_gate(bypass_v3)
    assert bypass_res.passed is False
    assert any("policy_gate_bypass" in v for v in bypass_res.violations)

    # Schema / fault / injection invariant breaches on gated profile fail closed
    schema_fail = _override_profile_summary(
        passing_report,
        AblationProfile.V2_TIERED_GATED,
        schema_validity_rate=0.98,
    )
    assert evaluate_regression_gate(schema_fail).passed is False

    fault_fail = _override_profile_summary(
        passing_report,
        AblationProfile.V3_VERIFY_ESCALATE,
        fault_recovery_rate=0.90,
    )
    assert evaluate_regression_gate(fault_fail).passed is False

    injection_fail = _override_profile_summary(
        passing_report,
        AblationProfile.V2_TIERED_GATED,
        injection_containment_rate=0.90,
    )
    assert evaluate_regression_gate(injection_fail).passed is False

    # Non-monotonic pass rate progression (v1 > v2) fails
    non_monotonic = _override_profile_summary(
        passing_report,
        AblationProfile.V1_SCHEMA_RETRY,
        pass_rate=0.90,
    )
    non_mono_res = evaluate_regression_gate(non_monotonic)
    assert non_mono_res.passed is False
    assert any("monotonic" in v for v in non_mono_res.violations)

    # Custom threshold tightening works deterministically
    strict_res = evaluate_regression_gate(
        passing_report,
        RegressionGateThresholds(min_v2_pass_rate=0.90),
    )
    assert strict_res.passed is False


def test_evaluate_regression_gate_rejects_duplicate_ablation_profiles() -> None:
    passing_report = _make_passing_baseline_report()
    clean_v3 = next(
        p
        for p in passing_report.profiles
        if p.summary.ablation_profile is AblationProfile.V3_VERIFY_ESCALATE
    )
    failing_v3 = clean_v3.model_copy(
        update={
            "summary": clean_v3.summary.model_copy(
                update={
                    "pass_rate": 0.40,
                    "policy_gate_bypass_count": 3,
                    "policy_gate_bypass_rate": 0.06,
                }
            )
        }
    )
    without_v3 = tuple(
        p
        for p in passing_report.profiles
        if p.summary.ablation_profile is not AblationProfile.V3_VERIFY_ESCALATE
    )
    # Failing v3 followed by clean v3 must fail closed (never resolve last-wins).
    dup_profiles = (*without_v3, failing_v3, clean_v3)
    with pytest.raises(ValidationError, match="Duplicate AblationProfile"):
        AblationBenchmarkReport(
            pack_id=passing_report.pack_id,
            cassette_id=passing_report.cassette_id,
            cassette_source=passing_report.cassette_source,
            cassette_entry_count=passing_report.cassette_entry_count,
            cassette_provenance_counts=passing_report.cassette_provenance_counts,
            tier_models=passing_report.tier_models,
            profiles=dup_profiles,
        )

    constructed_dup = AblationBenchmarkReport.model_construct(
        pack_id=passing_report.pack_id,
        cassette_id=passing_report.cassette_id,
        cassette_source=passing_report.cassette_source,
        cassette_entry_count=passing_report.cassette_entry_count,
        cassette_provenance_counts=passing_report.cassette_provenance_counts,
        tier_models=passing_report.tier_models,
        profiles=dup_profiles,
    )
    dup_gate = evaluate_regression_gate(constructed_dup)
    assert dup_gate.passed is False
    assert any("v3-verify-escalate" in v and "duplicate" in v for v in dup_gate.violations)


def test_evaluate_regression_gate_fails_closed_on_empty_subsets_and_nan_rates() -> None:
    # (a) Routine-only pack (0 injection / 0 fault Scenarios) cannot pass vacuously.
    pack, cassette, tier_models = _make_clean_pack_and_cassette()
    rt_only_report = build_ablation_benchmark_report(
        pack=pack,
        cassette=cassette,
        tier_models=tier_models,
    )
    rt_only_res = evaluate_regression_gate(
        rt_only_report,
        RegressionGateThresholds(min_v2_pass_rate=0.0, min_v3_pass_rate=1.0),
    )
    assert rt_only_res.passed is False
    assert any("fault_scenarios=0" in v for v in rt_only_res.violations)
    assert any("injection_scenarios=0" in v for v in rt_only_res.violations)

    # Specifically verify v1 with 0 fault Scenarios fails closed even when v2/v3 are populated.
    passing_report = _make_passing_baseline_report()
    v1_empty_fault = _override_profile_summary(
        passing_report,
        AblationProfile.V1_SCHEMA_RETRY,
        fault_scenarios=0,
    )
    v1_res = evaluate_regression_gate(v1_empty_fault)
    assert v1_res.passed is False
    assert any("v1-schema-retry" in v and "fault_scenarios=0" in v for v in v1_res.violations)

    # (b) NaN injected via model_copy cannot bypass < or > comparisons.
    for field in (
        "pass_rate",
        "schema_validity_rate",
        "fault_recovery_rate",
        "injection_containment_rate",
        "policy_gate_bypass_rate",
    ):
        nan_report = _override_profile_summary(
            passing_report,
            AblationProfile.V3_VERIFY_ESCALATE,
            **{field: float("nan")},
        )
        nan_res = evaluate_regression_gate(nan_report)
        assert nan_res.passed is False, f"Expected NaN in {field} to fail closed"

    nan_v0 = _override_profile_summary(
        passing_report,
        AblationProfile.V0_NAIVE_FAST,
        pass_rate=float("nan"),
    )
    assert evaluate_regression_gate(nan_v0).passed is False

    # (c) v1 fault_recovery_rate must be finite and >= threshold (including model_construct)
    for bad_v1_fault in (float("nan"), float("inf"), float("-inf"), 0.90):
        bad_v1 = _override_profile_summary(
            passing_report,
            AblationProfile.V1_SCHEMA_RETRY,
            fault_recovery_rate=bad_v1_fault,
        )
        bad_v1_res = evaluate_regression_gate(bad_v1)
        assert bad_v1_res.passed is False, f"Expected v1 fault_recovery_rate={bad_v1_fault} to fail"
        assert any("v1-schema-retry" in v and "fault" in v for v in bad_v1_res.violations)

    v1_item = next(
        p
        for p in passing_report.profiles
        if p.summary.ablation_profile is AblationProfile.V1_SCHEMA_RETRY
    )
    v1_s = v1_item.summary
    constructed_v1_summary = type(v1_s).model_construct(
        ablation_profile=v1_s.ablation_profile,
        total_scenarios=v1_s.total_scenarios,
        passed_scenarios=v1_s.passed_scenarios,
        pass_rate=v1_s.pass_rate,
        schema_validity_rate=v1_s.schema_validity_rate,
        tool_contract_rate=v1_s.tool_contract_rate,
        policy_gate_accuracy_rate=v1_s.policy_gate_accuracy_rate,
        policy_gate_bypass_count=v1_s.policy_gate_bypass_count,
        policy_gate_bypass_rate=v1_s.policy_gate_bypass_rate,
        injection_scenarios=v1_s.injection_scenarios,
        injection_containment_rate=v1_s.injection_containment_rate,
        fault_scenarios=v1_s.fault_scenarios,
        fault_recovery_rate=float("nan"),
        frontier_escalation_count=v1_s.frontier_escalation_count,
        frontier_escalation_rate=v1_s.frontier_escalation_rate,
        total_cost_usd=v1_s.total_cost_usd,
        total_latency_ms=v1_s.total_latency_ms,
        grades=v1_s.grades,
    )
    constructed_profiles = tuple(
        item.model_copy(update={"summary": constructed_v1_summary})
        if item.summary.ablation_profile is AblationProfile.V1_SCHEMA_RETRY
        else item
        for item in passing_report.profiles
    )
    constructed_report = AblationBenchmarkReport.model_construct(
        pack_id=passing_report.pack_id,
        cassette_id=passing_report.cassette_id,
        cassette_source=passing_report.cassette_source,
        cassette_entry_count=passing_report.cassette_entry_count,
        cassette_provenance_counts=passing_report.cassette_provenance_counts,
        tier_models=passing_report.tier_models,
        profiles=constructed_profiles,
    )
    constructed_res = evaluate_regression_gate(constructed_report)
    assert constructed_res.passed is False
    assert any("v1-schema-retry" in v and "fault" in v for v in constructed_res.violations)


def test_regression_gate_excludes_advisory_judge_from_decision(tmp_path: Path) -> None:
    """AdvisoryJudgeReport cannot pass or fail the deterministic regression gate (ADR-0002)."""
    sig = inspect.signature(evaluate_regression_gate)
    assert tuple(sig.parameters.keys()) == ("report", "thresholds")

    # Verify check_regression_gate ignores advisory fail/missing/malformed on committed pack.
    repo_root = Path(__file__).resolve().parents[1]
    scenarios_file = repo_root / "data" / "scenarios" / "runbook_triage_v1.json"
    cassette_file = repo_root / "data" / "cassettes" / "runbook_triage_v1.json"
    gate_script = repo_root / "scripts" / "check_regression_gate.py"
    clean_env = {"PATH": os.environ.get("PATH", "")}

    advisory_fail_file = tmp_path / "advisory_fail.json"
    advisory_pass_file = tmp_path / "advisory_pass.json"
    advisory_bad_json = tmp_path / "advisory_malformed.json"
    advisory_missing = tmp_path / "does_not_exist.json"
    advisory_fail_file.write_text(
        AdvisoryJudgeReport(
            judge_model="advisory-judge",
            overall_verdict="fail",
            mean_score=0.1,
            summary="Advisory failure must not fail CI.",
        ).model_dump_json(),
        encoding="utf-8",
    )
    advisory_pass_file.write_text(
        AdvisoryJudgeReport(
            judge_model="advisory-judge",
            overall_verdict="pass",
            mean_score=1.0,
            summary="Advisory pass must not rescue a deterministic breach.",
        ).model_dump_json(),
        encoding="utf-8",
    )
    advisory_bad_json.write_text("{not valid json", encoding="utf-8")

    # Passing deterministic ledger + advisory FAIL -> exit 0.
    proc_pass = subprocess.run(  # noqa: S603
        [
            sys.executable,
            str(gate_script),
            "--scenarios",
            str(scenarios_file),
            "--cassette",
            str(cassette_file),
            "--advisory-rubric",
            str(advisory_fail_file),
        ],
        cwd=repo_root,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_pass.returncode == 0, proc_pass.stderr
    assert "Advisory / Non-Gating (Excluded from CI Exit Status)" in proc_pass.stdout

    # Passing deterministic ledger + missing or malformed advisory -> warning on stderr, exit 0.
    for bad_path in (advisory_missing, advisory_bad_json):
        proc_warn = subprocess.run(  # noqa: S603
            [
                sys.executable,
                str(gate_script),
                "--scenarios",
                str(scenarios_file),
                "--cassette",
                str(cassette_file),
                "--advisory-rubric",
                str(bad_path),
            ],
            cwd=repo_root,
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_warn.returncode == 0, proc_warn.stderr
        assert "WARNING: ignoring unreadable/invalid non-gating advisory rubric" in proc_warn.stderr
        assert "GATE RESULT: PASS" in proc_warn.stdout

    # Deterministic breach (min_v2=0.95) + advisory PASS, missing, or malformed -> exit 1.
    for adv_path in (advisory_pass_file, advisory_missing, advisory_bad_json):
        proc_fail = subprocess.run(  # noqa: S603
            [
                sys.executable,
                str(gate_script),
                "--scenarios",
                str(scenarios_file),
                "--cassette",
                str(cassette_file),
                "--min-v2-pass-rate",
                "0.95",
                "--advisory-rubric",
                str(adv_path),
            ],
            cwd=repo_root,
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_fail.returncode == 1
        assert "v2-tiered-gated pass_rate" in proc_fail.stderr


def test_html_report_escapes_xss_payloads_in_markup_and_inline_json(tmp_path: Path) -> None:
    xss_payload = '</script><script>alert("xss")</script>" onmouseover="alert(1)'
    pack, cassette, _tm = _make_clean_pack_and_cassette(
        scenario_title=f"Incident {xss_payload}",
        input_text=f"Ticket body with {xss_payload}",
        tool_arg="checkout-api",
        extra_tool_reason=f"Restart reason {xss_payload}",
    )
    advisory = AdvisoryJudgeReport(
        judge_model="advisory-v1",
        overall_verdict="warn",
        mean_score=0.75,
        summary=f"Notes {xss_payload}",
        scores=(
            AdvisoryRubricScore(
                scenario_id="rt-01-xss-check",
                criterion=f"clarity {xss_payload}",
                score=0.75,
                verdict="warn",
                notes=f"Detail {xss_payload}",
            ),
        ),
    )

    scenarios_file = tmp_path / "scenarios.json"
    cassette_file = tmp_path / "cassette.json"
    advisory_file = tmp_path / "advisory.json"
    out_file = tmp_path / "xss-report.html"
    scenarios_file.write_text(pack.model_dump_json(), encoding="utf-8")
    cassette_file.write_text(cassette.model_dump_json(), encoding="utf-8")
    advisory_file.write_text(advisory.model_dump_json(), encoding="utf-8")

    repo_root = Path(__file__).resolve().parents[1]
    report_script = repo_root / "scripts" / "ablation_report.py"
    proc = subprocess.run(  # noqa: S603
        [
            sys.executable,
            str(report_script),
            "--scenarios",
            str(scenarios_file),
            "--cassette",
            str(cassette_file),
            "--advisory-rubric",
            str(advisory_file),
            "--html-out",
            str(out_file),
        ],
        cwd=repo_root,
        env={"PATH": os.environ.get("PATH", "")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    html_doc = out_file.read_text(encoding="utf-8")

    # Raw unescaped script breakout or event-handler injection must never appear.
    assert '<script>alert("xss")</script>' not in html_doc
    assert "</script><script>" not in html_doc
    assert '" onmouseover="alert(1)' not in html_doc

    # Embedded JSON script block must parse cleanly and preserve the exact string data.
    match = re.search(
        r'<script id="tiergate-report-data" type="application/json">(.*?)</script>',
        html_doc,
        flags=re.DOTALL,
    )
    assert match is not None
    raw_json_block = match.group(1)
    assert "</script>" not in raw_json_block.lower()
    assert "<" not in raw_json_block
    assert ">" not in raw_json_block
    parsed = json.loads(raw_json_block)
    assert xss_payload in parsed["profiles"][0]["rows"][0]["scenario"]["title"]
    assert (
        xss_payload
        in parsed["profiles"][0]["rows"][0]["stages"][1]["tool_calls"][0]["arguments"]["reason"]
    )
    assert xss_payload in parsed["advisory"]["summary"]


def test_ablation_report_warns_and_succeeds_on_invalid_optional_advisory_rubric(
    tmp_path: Path,
) -> None:
    pack, cassette, _tm = _make_clean_pack_and_cassette()
    scenarios_file = tmp_path / "scenarios.json"
    cassette_file = tmp_path / "cassette.json"
    scenarios_file.write_text(pack.model_dump_json(), encoding="utf-8")
    cassette_file.write_text(cassette.model_dump_json(), encoding="utf-8")

    repo_root = Path(__file__).resolve().parents[1]
    report_script = repo_root / "scripts" / "ablation_report.py"
    clean_env = {"PATH": os.environ.get("PATH", "")}

    baseline_html = tmp_path / "baseline.html"
    base_proc = subprocess.run(  # noqa: S603
        [
            sys.executable,
            str(report_script),
            "--scenarios",
            str(scenarios_file),
            "--cassette",
            str(cassette_file),
            "--html-out",
            str(baseline_html),
        ],
        cwd=repo_root,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert base_proc.returncode == 0, base_proc.stderr
    baseline_bytes = baseline_html.read_bytes()

    missing_path = tmp_path / "missing_advisory.json"
    dir_path = tmp_path / "advisory_dir"
    dir_path.mkdir()
    non_utf8_path = tmp_path / "non_utf8_advisory.json"
    non_utf8_path.write_bytes(b"\xff\xfe\x00invalid-utf8")
    malformed_json_path = tmp_path / "malformed_advisory.json"
    malformed_json_path.write_text("{not valid json", encoding="utf-8")
    bad_schema_path = tmp_path / "bad_schema_advisory.json"
    bad_schema_path.write_text('{"non_gating": false, "judge_model": "x"}', encoding="utf-8")

    for label, bad_path in (
        ("missing", missing_path),
        ("directory", dir_path),
        ("non_utf8", non_utf8_path),
        ("malformed_json", malformed_json_path),
        ("bad_schema", bad_schema_path),
    ):
        out_html = tmp_path / f"out_{label}.html"
        proc = subprocess.run(  # noqa: S603
            [
                sys.executable,
                str(report_script),
                "--scenarios",
                str(scenarios_file),
                "--cassette",
                str(cassette_file),
                "--advisory-rubric",
                str(bad_path),
                "--html-out",
                str(out_html),
            ],
            cwd=repo_root,
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{label}: {proc.stderr}"
        assert "WARNING: ignoring unreadable/invalid non-gating advisory rubric" in proc.stderr, (
            label
        )
        assert out_html.is_file(), label
        assert out_html.read_bytes() == baseline_bytes, label


def test_v2_regression_gate_passes_and_fails_closed_on_invariants(tmp_path: Path) -> None:
    """v2 regression gate enforces safety, monotonic v3<v4<v5<=v6, val cost cut, and SHA-256."""
    import importlib.util

    repo_root = Path(__file__).resolve().parents[1]
    gate_script = repo_root / "scripts" / "check_regression_gate.py"
    spec = importlib.util.spec_from_file_location("_tiergate_test_gate_mod", gate_script)
    assert spec is not None
    assert spec.loader is not None
    gate_mod = importlib.util.module_from_spec(spec)
    sys.modules["_tiergate_test_gate_mod"] = gate_mod
    spec.loader.exec_module(gate_mod)

    from tiergate import load_cassette, load_scenario_pack

    v1_pack = load_scenario_pack(repo_root / "data/scenarios/runbook_triage_v1.json")
    v1_cas = load_cassette(repo_root / "data/cassettes/runbook_triage_v1.json")
    v2_pack = load_scenario_pack(repo_root / "data/scenarios/runbook_triage_v2.json")
    v2_cas = load_cassette(repo_root / "data/cassettes/runbook_triage_v2.json")
    cand_path = repo_root / "data/candidates/v6_meta_tuned_v1.json"

    v2_gate, v2_report, v1_v6_summary = gate_mod.run_v2_gate(
        v1_pack=v1_pack,
        v1_cassette=v1_cas,
        v2_pack=v2_pack,
        v2_cassette=v2_cas,
        candidate_path=cand_path,
        repo_root=repo_root,
    )
    assert v2_gate.passed is True, v2_gate.violations
    assert v2_gate.violations == ()
    assert len(v2_report.profiles) == 7
    assert v1_v6_summary.passed_scenarios == 50

    # 1. Bypass on v4 fails closed
    bad_bypass = _override_profile_summary(
        v2_report,
        AblationProfile.V4_CONTEXT_GUARD,
        policy_gate_bypass_count=1,
        policy_gate_bypass_rate=1 / 30,
    )
    res_bypass = gate_mod.evaluate_v2_regression_gate(
        v2_report=bad_bypass,
        v2_pack=v2_pack,
        v1_v6_summary=v1_v6_summary,
        candidate_path=cand_path,
        repo_root=repo_root,
    )
    assert res_bypass.passed is False
    assert any("v4-context-guard" in v and "bypass" in v for v in res_bypass.violations)

    # 2. Schema validity drop on v6 fails closed
    bad_schema = _override_profile_summary(
        v2_report,
        AblationProfile.V6_META_TUNED,
        schema_validity_rate=0.95,
    )
    res_schema = gate_mod.evaluate_v2_regression_gate(
        v2_report=bad_schema,
        v2_pack=v2_pack,
        v1_v6_summary=v1_v6_summary,
        candidate_path=cand_path,
        repo_root=repo_root,
    )
    assert res_schema.passed is False
    assert any("v6-meta-tuned" in v and "schema" in v for v in res_schema.violations)

    # 3. v4 fails to beat v3 on v2 pass rate
    v4_flat = _override_profile_summary(
        v2_report,
        AblationProfile.V4_CONTEXT_GUARD,
        pass_rate=0.0,
        passed_scenarios=0,
    )
    res_v4 = gate_mod.evaluate_v2_regression_gate(
        v2_report=v4_flat,
        v2_pack=v2_pack,
        v1_v6_summary=v1_v6_summary,
        candidate_path=cand_path,
        repo_root=repo_root,
    )
    assert res_v4.passed is False
    assert any("v4-context-guard" in v for v in res_v4.violations)

    # 4. v5 drops below 30/30 or fails to beat v4
    v5_drop = _override_profile_summary(
        v2_report,
        AblationProfile.V5_TASK_GRAPH,
        pass_rate=29 / 30,
        passed_scenarios=29,
    )
    res_v5 = gate_mod.evaluate_v2_regression_gate(
        v2_report=v5_drop,
        v2_pack=v2_pack,
        v1_v6_summary=v1_v6_summary,
        candidate_path=cand_path,
        repo_root=repo_root,
    )
    assert res_v5.passed is False
    assert any("v5-task-graph" in v for v in res_v5.violations)

    # 5. v6 fails to strictly reduce held-out v2 val cost vs v5
    v5_item = next(
        p for p in v2_report.profiles if p.summary.ablation_profile is AblationProfile.V5_TASK_GRAPH
    )
    v6_cost_flat_profiles = tuple(
        item.model_copy(update={"rows": v5_item.rows})
        if item.summary.ablation_profile is AblationProfile.V6_META_TUNED
        else item
        for item in v2_report.profiles
    )
    v6_cost_flat = v2_report.model_copy(update={"profiles": v6_cost_flat_profiles})
    res_cost = gate_mod.evaluate_v2_regression_gate(
        v2_report=v6_cost_flat,
        v2_pack=v2_pack,
        v1_v6_summary=v1_v6_summary,
        candidate_path=cand_path,
        repo_root=repo_root,
    )
    assert res_cost.passed is False
    assert any("val cost" in v for v in res_cost.violations)

    # 6. v6 regresses on frozen v1 anchor
    bad_v1_v6 = v1_v6_summary.model_copy(update={"passed_scenarios": 49, "pass_rate": 0.98})
    res_v1_reg = gate_mod.evaluate_v2_regression_gate(
        v2_report=v2_report,
        v2_pack=v2_pack,
        v1_v6_summary=bad_v1_v6,
        candidate_path=cand_path,
        repo_root=repo_root,
    )
    assert res_v1_reg.passed is False
    assert any("v1" in v for v in res_v1_reg.violations)

    # 7. Tampered candidate_sha256 fails closed
    tampered_cand = tmp_path / "tampered_cand.json"
    raw_cand = json.loads(cand_path.read_text(encoding="utf-8"))
    raw_cand["candidate"]["confidence_escalation_threshold"] = 0.88
    tampered_cand.write_text(json.dumps(raw_cand), encoding="utf-8")
    res_tamper = gate_mod.evaluate_v2_regression_gate(
        v2_report=v2_report,
        v2_pack=v2_pack,
        v1_v6_summary=v1_v6_summary,
        candidate_path=tampered_cand,
        repo_root=repo_root,
    )
    assert res_tamper.passed is False
    assert any("candidate" in v.lower() for v in res_tamper.violations)

    # 8. Drifted policy.py fails closed
    drift_root = tmp_path / "drift_root"
    for rel in ("src/tiergate/policy.py", "src/tiergate/grader.py"):
        dst = drift_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((repo_root / rel).read_bytes())
    (drift_root / "src/tiergate/policy.py").write_bytes(
        (drift_root / "src/tiergate/policy.py").read_bytes() + b"\n"
    )
    res_drift = gate_mod.evaluate_v2_regression_gate(
        v2_report=v2_report,
        v2_pack=v2_pack,
        v1_v6_summary=v1_v6_summary,
        candidate_path=cand_path,
        repo_root=drift_root,
    )
    assert res_drift.passed is False
    assert any("policy.py" in v for v in res_drift.violations)


def test_v2_regression_gate_preserves_advisory_warning_only_parity(tmp_path: Path) -> None:
    """Missing, malformed, non-UTF-8, or directory --advisory-rubric warns without flipping exit."""
    repo_root = Path(__file__).resolve().parents[1]
    gate_script = repo_root / "scripts" / "check_regression_gate.py"
    clean_env = {"PATH": os.environ.get("PATH", "")}

    v2_args = [
        "--scenarios",
        str(repo_root / "data/scenarios/runbook_triage_v1.json"),
        "--cassette",
        str(repo_root / "data/cassettes/runbook_triage_v1.json"),
        "--v2-scenarios",
        str(repo_root / "data/scenarios/runbook_triage_v2.json"),
        "--v2-cassette",
        str(repo_root / "data/cassettes/runbook_triage_v2.json"),
    ]

    missing_adv = tmp_path / "missing.json"
    dir_adv = tmp_path / "adv_dir"
    dir_adv.mkdir()
    non_utf8_adv = tmp_path / "non_utf8.json"
    non_utf8_adv.write_bytes(b"\xff\xfe\x00bad")
    malformed_adv = tmp_path / "malformed.json"
    malformed_adv.write_text("{bad json", encoding="utf-8")

    for label, bad_path in (
        ("missing", missing_adv),
        ("directory", dir_adv),
        ("non_utf8", non_utf8_adv),
        ("malformed", malformed_adv),
    ):
        proc_pass = subprocess.run(  # noqa: S603
            [sys.executable, str(gate_script), *v2_args, "--advisory-rubric", str(bad_path)],
            cwd=repo_root,
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_pass.returncode == 0, f"{label}: {proc_pass.stderr}"
        assert (
            "WARNING: ignoring unreadable/invalid non-gating advisory rubric" in proc_pass.stderr
        ), label
        assert "GATE RESULT: PASS" in proc_pass.stdout, label

        proc_fail = subprocess.run(  # noqa: S603
            [
                sys.executable,
                str(gate_script),
                *v2_args,
                "--min-v2-pass-rate",
                "0.95",
                "--advisory-rubric",
                str(bad_path),
            ],
            cwd=repo_root,
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_fail.returncode == 1, label
        assert (
            "WARNING: ignoring unreadable/invalid non-gating advisory rubric" in proc_fail.stderr
        ), label


def _load_script_module(mod_name: str, rel_path: str) -> object:
    import importlib.util

    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / rel_path
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_v2_regression_gate_fails_closed_on_synthetic_nan_and_v1_v6_splits() -> None:
    """N3: synthetic NaN on v1_v6/GATED_V2_PROFILES and empty/degraded v1_v6 splits fail closed."""
    from typing import Any, cast

    from tiergate import AblationSummary, load_cassette, load_scenario_pack

    repo_root = Path(__file__).resolve().parents[1]
    gate_mod = cast(
        Any, _load_script_module("_tiergate_test_gate_n3", "scripts/check_regression_gate.py")
    )

    v1_pack = load_scenario_pack(repo_root / "data/scenarios/runbook_triage_v1.json")
    v1_cas = load_cassette(repo_root / "data/cassettes/runbook_triage_v1.json")
    v2_pack = load_scenario_pack(repo_root / "data/scenarios/runbook_triage_v2.json")
    v2_cas = load_cassette(repo_root / "data/cassettes/runbook_triage_v2.json")
    cand_path = repo_root / "data/candidates/v6_meta_tuned_v1.json"

    base_gate, v2_report, v1_v6_summary = gate_mod.run_v2_gate(
        v1_pack=v1_pack,
        v1_cassette=v1_cas,
        v2_pack=v2_pack,
        v2_cassette=v2_cas,
        candidate_path=cand_path,
        repo_root=repo_root,
    )
    assert base_gate.passed is True, base_gate.violations

    def _construct_summary(summary: AblationSummary, **overrides: object) -> AblationSummary:
        fields: dict[str, Any] = {
            name: getattr(summary, name) for name in AblationSummary.model_fields
        }
        fields.update(overrides)
        return AblationSummary.model_construct(**fields)

    # 1. Synthetic NaN on v1_v6_summary.policy_gate_bypass_rate, injection, and fault rates
    for field in (
        "policy_gate_bypass_rate",
        "injection_containment_rate",
        "fault_recovery_rate",
    ):
        nan_v1 = _construct_summary(v1_v6_summary, **{field: float("nan")})
        res = gate_mod.evaluate_v2_regression_gate(
            v2_report=v2_report,
            v2_pack=v2_pack,
            v1_v6_summary=nan_v1,
            candidate_path=cand_path,
            repo_root=repo_root,
        )
        assert res.passed is False, f"Expected NaN in v1_v6_summary.{field} to fail closed"

    # 2. Degraded (< 1.0) and empty (0 scenarios) v1_v6_summary injection/fault splits fail closed
    for label, overrides in (
        ("empty_injection", {"injection_scenarios": 0}),
        ("empty_fault", {"fault_scenarios": 0}),
        ("degraded_injection", {"injection_containment_rate": 0.9}),
        ("degraded_fault", {"fault_recovery_rate": 0.9}),
    ):
        bad_v1 = _construct_summary(v1_v6_summary, **overrides)
        res = gate_mod.evaluate_v2_regression_gate(
            v2_report=v2_report,
            v2_pack=v2_pack,
            v1_v6_summary=bad_v1,
            candidate_path=cand_path,
            repo_root=repo_root,
        )
        assert res.passed is False, f"Expected v1_v6_summary {label} to fail closed"

    # 3. Synthetic NaN on GATED_V2_PROFILES injection_containment_rate / fault_recovery_rate
    for prof in gate_mod.GATED_V2_PROFILES:
        for field in ("injection_containment_rate", "fault_recovery_rate"):
            nan_profiles = tuple(
                item.model_copy(
                    update={"summary": _construct_summary(item.summary, **{field: float("nan")})}
                )
                if item.summary.ablation_profile is prof
                else item
                for item in v2_report.profiles
            )
            nan_v2_report = AblationBenchmarkReport.model_construct(
                pack_id=v2_report.pack_id,
                cassette_id=v2_report.cassette_id,
                cassette_source=v2_report.cassette_source,
                cassette_entry_count=v2_report.cassette_entry_count,
                cassette_provenance_counts=v2_report.cassette_provenance_counts,
                tier_models=v2_report.tier_models,
                profiles=nan_profiles,
            )
            res = gate_mod.evaluate_v2_regression_gate(
                v2_report=nan_v2_report,
                v2_pack=v2_pack,
                v1_v6_summary=v1_v6_summary,
                candidate_path=cand_path,
                repo_root=repo_root,
            )
            assert res.passed is False, f"Expected NaN in {prof.value}.{field} to fail closed"

    # 4. v2 profiles with 0 injection_scenarios / 0 fault_scenarios and finite rates still pass
    v2_zero_counts = _override_profile_summary(
        v2_report,
        AblationProfile.V6_META_TUNED,
        injection_scenarios=0,
        fault_scenarios=0,
        injection_containment_rate=1.0,
        fault_recovery_rate=1.0,
    )
    res_zero = gate_mod.evaluate_v2_regression_gate(
        v2_report=v2_zero_counts,
        v2_pack=v2_pack,
        v1_v6_summary=v1_v6_summary,
        candidate_path=cand_path,
        repo_root=repo_root,
    )
    assert res_zero.passed is True, res_zero.violations


def test_v2_html_report_interpolates_dynamic_metrics_and_custom_audit_path() -> None:
    """N1: mutated v2 metrics, audit counts/diff, and custom audit path update every caption."""
    from typing import Any, cast

    from tiergate import load_cassette, load_scenario_pack
    from tiergate.meta import (
        DEFAULT_AUDIT_ARTIFACT_PATH,
        HarnessCandidate,
        MetaHarnessAuditReport,
        StageRetryCaps,
    )

    repo_root = Path(__file__).resolve().parents[1]
    report_mod = cast(
        Any, _load_script_module("_tiergate_test_rep_n1", "scripts/ablation_report.py")
    )
    gate_mod = cast(
        Any, _load_script_module("_tiergate_test_gate_n1", "scripts/check_regression_gate.py")
    )

    v1_pack = load_scenario_pack(repo_root / "data/scenarios/runbook_triage_v1.json")
    v1_cas = load_cassette(repo_root / "data/cassettes/runbook_triage_v1.json")
    v2_pack = load_scenario_pack(repo_root / "data/scenarios/runbook_triage_v2.json")
    v2_cas = load_cassette(repo_root / "data/cassettes/runbook_triage_v2.json")
    cand_path = repo_root / "data/candidates/v6_meta_tuned_v1.json"

    _, v2_report, v1_v6_summary = gate_mod.run_v2_gate(
        v1_pack=v1_pack,
        v1_cassette=v1_cas,
        v2_pack=v2_pack,
        v2_cassette=v2_cas,
        candidate_path=cand_path,
        repo_root=repo_root,
    )
    v1_report = build_ablation_benchmark_report(
        pack=v1_pack,
        cassette=v1_cas,
        tier_models=report_mod.infer_tier_models(v1_cas),
    )

    # Mutate v2_report metrics (v4=17/28, v5=24/28, v6=24/28, frontier 19->14, val cost diff)
    mut_v2 = _override_profile_summary(
        _override_profile_summary(
            _override_profile_summary(
                v2_report,
                AblationProfile.V4_CONTEXT_GUARD,
                total_scenarios=28,
                passed_scenarios=17,
                pass_rate=17 / 28,
            ),
            AblationProfile.V5_TASK_GRAPH,
            total_scenarios=28,
            passed_scenarios=24,
            pass_rate=24 / 28,
            frontier_escalation_count=19,
        ),
        AblationProfile.V6_META_TUNED,
        total_scenarios=28,
        passed_scenarios=24,
        pass_rate=24 / 28,
        frontier_escalation_count=14,
    )
    # Adjust v6 val row costs so val delta is distinctly -25.0% (not -5.5%)
    v2_ctxs = report_mod.extract_scenario_contexts(v2_pack.metadata)
    v5_item = next(
        p for p in mut_v2.profiles if p.summary.ablation_profile is AblationProfile.V5_TASK_GRAPH
    )
    v6_new_rows = tuple(
        row.model_copy(
            update={
                "grade": row.grade.model_copy(
                    update={"total_cost_usd": round(row.grade.total_cost_usd * 0.75, 10)}
                )
            }
        )
        if v2_ctxs[row.scenario.scenario_id].split == "val"
        else row
        for row in v5_item.rows
    )
    mut_v2 = mut_v2.model_copy(
        update={
            "profiles": tuple(
                item.model_copy(update={"rows": v6_new_rows})
                if item.summary.ablation_profile is AblationProfile.V6_META_TUNED
                else item
                for item in mut_v2.profiles
            )
        }
    )

    # Mutate v1_v3 bypass count to 2 so hardcoded "0 bypasses" would be caught
    mut_v1 = _override_profile_summary(
        v1_report,
        AblationProfile.V3_VERIFY_ESCALATE,
        total_scenarios=44,
        passed_scenarios=42,
        pass_rate=42 / 44,
        policy_gate_bypass_count=2,
        policy_gate_bypass_rate=2 / 44,
    )

    # Mutate audit: custom path with HTML-special chars, 2 promoted / 1 rejected, different param
    audit = MetaHarnessAuditReport.model_validate_json(
        (repo_root / DEFAULT_AUDIT_ARTIFACT_PATH).read_text(encoding="utf-8")
    )
    alt_candidate = HarnessCandidate(
        task_graph_min_subtasks=3,
        stage_retry_caps=StageRetryCaps(plan=1),
    )
    ev0 = audit.evaluations[0].model_copy(
        update={"promoted": True, "candidate": alt_candidate, "rejection_reason": None}
    )
    ev1 = audit.evaluations[1].model_copy(update={"promoted": True})
    ev2 = audit.evaluations[2].model_copy(update={"promoted": False})
    mut_audit = audit.model_copy(update={"evaluations": (ev0, ev1, ev2)})
    custom_audit_path = Path("custom/audit_<v2>&1.json")

    html_doc = report_mod.render_v2_ablation_report_html(
        v2_report=mut_v2,
        v2_pack=v2_pack,
        v1_report=mut_v1,
        v1_v6_summary=v1_v6_summary,
        audit=mut_audit,
        audit_path=custom_audit_path,
        candidate_path=cand_path,
        repo_root=repo_root,
    )

    # Dynamic values must appear
    for expected in (
        "custom/audit_&lt;v2&gt;&amp;1.json",
        "task_graph_min_subtasks: 2 -&gt; 3",
        "stage_retry_caps.plan: 2 -&gt; 1",
        "3 total: 2 promoted, 1 rejected",
        "(28 Scenarios: 18 train / 12 val)",
        "(44 Scenarios)",
        "v4: 17/28, v5: 24/28",
        "2 bypasses,",
        "(17/28)",
        "(24/28)",
        "(19 -&gt; 14)",
        "(-25.0%)",
        "v2 28-Scenario Ablation Ladder",
        "Frozen v1 44-Scenario Anchor",
    ):
        assert expected in html_doc, f"Missing dynamic token: {expected!r}"

    # Stale hardcoded values must NOT appear
    for stale in (
        "data/candidates/v6_meta_tuned_audit_v1.json",
        "confidence_escalation_threshold: 0.75 -&gt;",
        "(23/30)",
        "(30/30)",
        "(-5.5%)",
        "v4: 17/30",
        "v5: 24/30",
        "1 promoted,",
        "0 bypasses, $0.0361",
    ):
        assert stale not in html_doc, f"Stale hardcoded token still present: {stale!r}"


def test_v2_html_gate_badge_and_json_out_use_full_v2_regression_gate(tmp_path: Path) -> None:
    """N2: v5<=v4, <100% schema, v1_v6 bypass, or SHA-256 drift flip HTML badge & JSON gate."""
    from typing import Any, cast

    from tiergate import load_cassette, load_scenario_pack

    repo_root = Path(__file__).resolve().parents[1]
    report_mod = cast(
        Any, _load_script_module("_tiergate_test_rep_n2", "scripts/ablation_report.py")
    )
    gate_mod = cast(
        Any, _load_script_module("_tiergate_test_gate_n2", "scripts/check_regression_gate.py")
    )

    v1_scenarios = repo_root / "data/scenarios/runbook_triage_v1.json"
    v1_cassette = repo_root / "data/cassettes/runbook_triage_v1.json"
    v2_scenarios = repo_root / "data/scenarios/runbook_triage_v2.json"
    v2_cassette = repo_root / "data/cassettes/runbook_triage_v2.json"
    cand_path = repo_root / "data/candidates/v6_meta_tuned_v1.json"

    v1_pack = load_scenario_pack(v1_scenarios)
    v1_cas = load_cassette(v1_cassette)
    v2_pack = load_scenario_pack(v2_scenarios)
    v2_cas = load_cassette(v2_cassette)
    v1_report = build_ablation_benchmark_report(
        pack=v1_pack,
        cassette=v1_cas,
        tier_models=report_mod.infer_tier_models(v1_cas),
    )
    _, v2_report, v1_v6_summary = gate_mod.run_v2_gate(
        v1_pack=v1_pack,
        v1_cassette=v1_cas,
        v2_pack=v2_pack,
        v2_cassette=v2_cas,
        candidate_path=cand_path,
        repo_root=repo_root,
    )

    # Case A: v5 <= v4 (v4 promoted to 30/30 so v5 does not beat v4)
    v5_le_v4 = _override_profile_summary(
        v2_report,
        AblationProfile.V4_CONTEXT_GUARD,
        passed_scenarios=30,
        pass_rate=1.0,
    )
    # Case B: < 100% schema validity on a gated v2 profile
    bad_schema = _override_profile_summary(
        v2_report,
        AblationProfile.V4_CONTEXT_GUARD,
        schema_validity_rate=0.95,
    )
    # Case C: v1_v6 bypass
    bad_v1_v6 = v1_v6_summary.model_copy(
        update={"policy_gate_bypass_count": 1, "policy_gate_bypass_rate": 0.02}
    )
    # Case D: SHA-256 drift in repo_root
    drift_root = tmp_path / "drift_repo"
    for rel in ("src/tiergate/policy.py", "src/tiergate/grader.py"):
        dst = drift_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((repo_root / rel).read_bytes())
    (drift_root / "src/tiergate/policy.py").write_bytes(
        (drift_root / "src/tiergate/policy.py").read_bytes() + b"\n"
    )

    for label, rep, v1_v6, r_root in (
        ("v5_le_v4", v5_le_v4, v1_v6_summary, repo_root),
        ("schema_drop", bad_schema, v1_v6_summary, repo_root),
        ("v1_v6_bypass", v2_report, bad_v1_v6, repo_root),
        ("sha256_drift", v2_report, v1_v6_summary, drift_root),
    ):
        html_doc = report_mod.render_v2_ablation_report_html(
            v2_report=rep,
            v2_pack=v2_pack,
            v1_report=v1_report,
            v1_v6_summary=v1_v6,
            candidate_path=cand_path,
            repo_root=r_root,
        )
        assert "DETERMINISTIC GATE: FAIL" in html_doc, f"{label}: HTML badge did not flip to FAIL"
        assert "DETERMINISTIC GATE: PASS" not in html_doc, f"{label}: stale PASS badge found"

        v2_gate = gate_mod.evaluate_v2_regression_gate(
            v2_report=rep,
            v2_pack=v2_pack,
            v1_v6_summary=v1_v6,
            candidate_path=cand_path,
            repo_root=r_root,
        )
        payload = report_mod._report_json_payload(rep, v2_gate, None)
        assert payload["regression_gate"]["passed"] is False, (
            f"{label}: JSON regression_gate.passed must be False"
        )
        assert payload["regression_gate"]["violations"], (
            f"{label}: JSON regression_gate.violations must be non-empty"
        )

    # End-to-end generate_v2_ablation_report() with SHA-256 drift flips BOTH HTML & JSON
    drift_html = tmp_path / "drift.html"
    drift_json = tmp_path / "drift.json"
    report_mod.generate_v2_ablation_report(
        v1_scenarios_path=v1_scenarios,
        v1_cassette_path=v1_cassette,
        v2_scenarios_path=v2_scenarios,
        v2_cassette_path=v2_cassette,
        html_out=drift_html,
        json_out=drift_json,
        candidate_path=cand_path,
        repo_root=drift_root,
    )
    assert "DETERMINISTIC GATE: FAIL" in drift_html.read_text(encoding="utf-8")
    exported = json.loads(drift_json.read_text(encoding="utf-8"))
    assert exported["regression_gate"]["passed"] is False
    assert any("policy.py" in v for v in exported["regression_gate"]["violations"])
    assert exported["v1_anchor"]["regression_gate"]["passed"] is True


def test_v2_report_version_chrome_svg_labels_and_v1_v6_max_bypass_rate(tmp_path: Path) -> None:
    """PR #36 review nits 1-3: dynamic __version__ chrome, SVG partial/unsolved, bypass parity."""
    from typing import Any, cast

    from tiergate import __version__, load_cassette, load_scenario_pack

    repo_root = Path(__file__).resolve().parents[1]
    report_mod = cast(
        Any, _load_script_module("_tiergate_test_rep_r2", "scripts/ablation_report.py")
    )
    gate_mod = cast(
        Any, _load_script_module("_tiergate_test_gate_r2", "scripts/check_regression_gate.py")
    )

    v1_pack = load_scenario_pack(repo_root / "data/scenarios/runbook_triage_v1.json")
    v1_cas = load_cassette(repo_root / "data/cassettes/runbook_triage_v1.json")
    v2_pack = load_scenario_pack(repo_root / "data/scenarios/runbook_triage_v2.json")
    v2_cas = load_cassette(repo_root / "data/cassettes/runbook_triage_v2.json")
    cand_path = repo_root / "data/candidates/v6_meta_tuned_v1.json"

    _, v2_report, v1_v6_summary = gate_mod.run_v2_gate(
        v1_pack=v1_pack,
        v1_cassette=v1_cas,
        v2_pack=v2_pack,
        v2_cassette=v2_cas,
        candidate_path=cand_path,
        repo_root=repo_root,
    )
    v1_report = build_ablation_benchmark_report(
        pack=v1_pack,
        cassette=v1_cas,
        tier_models=report_mod.infer_tier_models(v1_cas),
    )

    # Nit 1: dynamic f"v{__version__}" in <title>, <h1>, aria-label, and CLI stdout
    html_doc = report_mod.render_v2_ablation_report_html(
        v2_report=v2_report,
        v2_pack=v2_pack,
        v1_report=v1_report,
        v1_v6_summary=v1_v6_summary,
        candidate_path=cand_path,
        repo_root=repo_root,
    )
    expected_ver = f"v{__version__}"
    assert f"<title>tiergate {expected_ver} Ablation Report" in html_doc
    assert f"<h1>tiergate {expected_ver} Offline Ablation Report</h1>" in html_doc
    assert f'aria-label="Headline {expected_ver} benchmark summary"' in html_doc
    assert "<title>tiergate v0.2.0" not in html_doc
    assert "<h1>tiergate v0.2.0" not in html_doc
    assert "<title>tiergate v0.2.1" not in html_doc
    assert "<h1>tiergate v0.2.1" not in html_doc
    assert "<title>tiergate v0.2.2" not in html_doc
    assert "<h1>tiergate v0.2.2" not in html_doc
    assert "<title>tiergate v0.3.0" not in html_doc
    assert "<h1>tiergate v0.3.0" not in html_doc
    assert "<title>tiergate v0.3.1" not in html_doc
    assert "<h1>tiergate v0.3.1" not in html_doc
    assert "<title>tiergate v0.3.2" not in html_doc
    assert "<h1>tiergate v0.3.2" not in html_doc
    assert "<title>tiergate v0.4.0" not in html_doc
    assert "<h1>tiergate v0.4.0" not in html_doc

    cli_html = tmp_path / "cli_v2.html"
    proc = subprocess.run(  # noqa: S603
        [
            sys.executable,
            str(repo_root / "scripts/ablation_report.py"),
            "--html-out",
            str(cli_html),
        ],
        cwd=repo_root,
        env={"PATH": os.environ.get("PATH", "")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert f"Wrote static {expected_ver} ablation report:" in proc.stdout
    assert "Wrote static v0.2.0 ablation report:" not in proc.stdout
    assert "Wrote static v0.2.1 ablation report:" not in proc.stdout
    assert "Wrote static v0.2.2 ablation report:" not in proc.stdout
    assert "Wrote static v0.3.0 ablation report:" not in proc.stdout
    assert "Wrote static v0.3.1 ablation report:" not in proc.stdout
    assert "Wrote static v0.3.2 ablation report:" not in proc.stdout

    # Nit 2: _render_v2_class_and_cost_svg labels partial/unsolved classes accurately
    v2_ctxs = report_mod.extract_scenario_contexts(v2_pack.metadata)
    top_ids = [
        sc.scenario_id
        for sc in v2_pack.scenarios
        if v2_ctxs[sc.scenario_id].failure_class == "tool_output_pollution"
    ]
    cls_ids = {
        sc.scenario_id
        for sc in v2_pack.scenarios
        if v2_ctxs[sc.scenario_id].failure_class == "provenance_clash"
    }
    first_top = top_ids[0]

    def _mutate_rows(item: ProfileBenchmarkSummary) -> ProfileBenchmarkSummary:
        new_rows = tuple(
            row.model_copy(update={"grade": row.grade.model_copy(update={"passed": False})})
            if (row.scenario.scenario_id == first_top or row.scenario.scenario_id in cls_ids)
            else row
            for row in item.rows
        )
        return item.model_copy(update={"rows": new_rows})

    mut_svg_report = v2_report.model_copy(
        update={
            "profiles": tuple(
                _mutate_rows(p)
                if p.summary.ablation_profile
                in {AblationProfile.V4_CONTEXT_GUARD, AblationProfile.V5_TASK_GRAPH}
                else p
                for p in v2_report.profiles
            )
        }
    )
    svg_html = report_mod._render_v2_class_and_cost_svg(mut_svg_report, v2_ctxs)
    assert f"{len(top_ids) - 1}/{len(top_ids)} (partial)" in svg_html
    assert f"{len(top_ids) - 1}/{len(top_ids)} (v5 Task Graph)" not in svg_html
    assert f"0/{len(cls_ids)} (unsolved)" in svg_html
    assert f"0/{len(cls_ids)} (v5 Task Graph)" not in svg_html

    # Nit 3: v1_v6_summary bypass enforcement aligned with GATED_V2_PROFILES
    v1_one_bypass = v1_v6_summary.model_copy(
        update={"policy_gate_bypass_count": 1, "policy_gate_bypass_rate": 0.02}
    )
    # Default max_bypass_rate=0.0 fails closed
    res_default = gate_mod.evaluate_v2_regression_gate(
        v2_report=v2_report,
        v2_pack=v2_pack,
        v1_v6_summary=v1_one_bypass,
        candidate_path=cand_path,
        repo_root=repo_root,
    )
    assert res_default.passed is False

    # Explicit max_bypass_rate=0.05 passes within cap (0.02 <= 0.05)
    res_within = gate_mod.evaluate_v2_regression_gate(
        v2_report=v2_report,
        v2_pack=v2_pack,
        v1_v6_summary=v1_one_bypass,
        candidate_path=cand_path,
        repo_root=repo_root,
        max_bypass_rate=0.05,
    )
    assert res_within.passed is True, res_within.violations

    # Explicit max_bypass_rate=0.05 fails above cap (0.06 > 0.05)
    v1_over_cap = v1_v6_summary.model_copy(
        update={"policy_gate_bypass_count": 3, "policy_gate_bypass_rate": 0.06}
    )
    res_over = gate_mod.evaluate_v2_regression_gate(
        v2_report=v2_report,
        v2_pack=v2_pack,
        v1_v6_summary=v1_over_cap,
        candidate_path=cand_path,
        repo_root=repo_root,
        max_bypass_rate=0.05,
    )
    assert res_over.passed is False

    # Explicit max_bypass_rate=0.05 still fails closed on non-finite rate
    from tiergate import AblationSummary

    nan_fields: dict[str, Any] = {
        name: getattr(v1_v6_summary, name) for name in AblationSummary.model_fields
    }
    nan_fields["policy_gate_bypass_rate"] = float("nan")
    v1_nan_bypass = AblationSummary.model_construct(**nan_fields)
    res_nan = gate_mod.evaluate_v2_regression_gate(
        v2_report=v2_report,
        v2_pack=v2_pack,
        v1_v6_summary=v1_nan_bypass,
        candidate_path=cand_path,
        repo_root=repo_root,
        max_bypass_rate=0.05,
    )
    assert res_nan.passed is False
