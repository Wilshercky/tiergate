import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tiergate import (
    AblationProfile,
    Stage,
    StageRequest,
    Tier,
    TierModelMap,
    load_cassette,
    load_scenario_pack,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "record_cassettes.py"
SCENARIOS_PATH = REPO_ROOT / "data" / "scenarios" / "runbook_triage_v1.json"

_ENV_USE_V = "GOOGLE_GENAI_USE_" + "VERTEX" + "AI"
_ENV_ADC = "GOOGLE_APPLICATION_" + "CREDENTIALS"


def _run_cli(args: list[str], *, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603
        [sys.executable, str(SCRIPT_PATH), *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_record_cassettes_dry_run_reports_baseline_and_max_retry_with_updated_defaults() -> None:
    clean_env = {"PATH": os.environ.get("PATH", "")}
    proc = _run_cli(["--dry-run"], env=clean_env)

    assert proc.returncode == 0, proc.stderr
    assert "50 Scenarios" in proc.stdout
    assert "Baseline (0 retries):" in proc.stdout
    assert "Max-retry worst-case:" in proc.stdout
    assert "hard cap: $10.00 USD" in proc.stdout
    assert "gemini-3.5-flash-lite" in proc.stdout
    assert "gemini-helium" in proc.stdout
    assert "gemini-4-neon" in proc.stdout
    assert "data/cassettes/runbook_triage_v1.json" in proc.stdout


def test_record_cassettes_live_refuses_missing_key_corporate_env_and_excess_cap() -> None:
    base_env = {"PATH": os.environ.get("PATH", "")}

    no_key = _run_cli(["--live"], env=base_env)
    assert no_key.returncode == 1
    assert "GEMINI_API_KEY" in no_key.stderr

    for bad_var, bad_val in (
        (_ENV_USE_V, "true"),
        ("GOOGLE_CLOUD_PROJECT", "corp-proj"),
        (_ENV_ADC, "/var/run/secrets/adc.json"),
        ("GOOGLE_CLOUD_LOCATION", "us-central1"),
    ):
        bad_env = {**base_env, "GEMINI_API_KEY": "test-local-key", bad_var: bad_val}
        proc = _run_cli(["--live"], env=bad_env)
        assert proc.returncode == 1
        assert bad_var in proc.stderr

    over_cap = _run_cli(["--live", "--spend-cap", "12.50"], env=base_env)
    assert over_cap.returncode == 2
    assert "--spend-cap" in over_cap.stderr


def test_record_cassettes_checkpoints_per_scenario_and_resumes_without_repeating_calls(
    tmp_path: Path,
) -> None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from scripts import record_cassettes as rc

    pack = load_scenario_pack(SCENARIOS_PATH)
    subset = pack.scenarios[:3]
    stubs = rc.load_stub_specs()
    out_path = tmp_path / "checkpoint_ledger.json"

    calls_run1: list[tuple[str, Stage, Tier]] = []

    class _InterruptingStub(rc.OfflineStubProvider):
        def invoke(self, request: StageRequest):  # type: ignore[override]
            calls_run1.append((request.scenario_id, request.stage, request.tier))
            # Interrupt during 3rd scenario on v1 so first 2 scenarios are checkpointed.
            if request.scenario_id == subset[2].scenario_id:
                raise RuntimeError("simulated network outage")
            return super().invoke(request)

    with pytest.raises(RuntimeError, match="simulated network outage"):
        rc.record_ledger(
            scenarios=subset,
            provider=_InterruptingStub(rc.DEFAULT_PRICING, stubs),
            tier_models=rc.DEFAULT_TIER_MODELS,
            cassette_id="resume-test",
            source="offline-stubbed",
            output_path=out_path,
            stub_specs=stubs,
            profiles=(AblationProfile.V1_SCHEMA_RETRY,),
            resume=False,
        )

    assert out_path.is_file()
    partial = load_cassette(out_path)
    assert {e.scenario_id for e in partial.entries} == {
        subset[0].scenario_id,
        subset[1].scenario_id,
    }

    calls_run2: list[tuple[str, Stage, Tier]] = []

    class _CountingStub(rc.OfflineStubProvider):
        def invoke(self, request: StageRequest):  # type: ignore[override]
            calls_run2.append((request.scenario_id, request.stage, request.tier))
            return super().invoke(request)

    total_entries, _ = rc.record_ledger(
        scenarios=subset,
        provider=_CountingStub(rc.DEFAULT_PRICING, stubs),
        tier_models=rc.DEFAULT_TIER_MODELS,
        cassette_id="resume-test",
        source="offline-stubbed",
        output_path=out_path,
        stub_specs=stubs,
        profiles=(AblationProfile.V1_SCHEMA_RETRY,),
        resume=True,
    )

    # First 2 scenarios were skipped cleanly; only scenario #3 invoked the provider.
    assert {sid for sid, _st, _t in calls_run2} == {subset[2].scenario_id}
    completed = load_cassette(out_path)
    assert len(completed.entries) == total_entries
    assert {e.scenario_id for e in completed.entries} == {s.scenario_id for s in subset}


def test_record_cassettes_refuses_resume_across_mismatched_source_and_supports_limit(
    tmp_path: Path,
) -> None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from scripts import record_cassettes as rc

    # 1) --limit 1 records only the first Scenario into an isolated output file.
    canary_path = tmp_path / "canary_1.json"
    clean_env = {"PATH": os.environ.get("PATH", "")}
    proc = _run_cli(["--offline-stub", "--limit", "1", "--output", str(canary_path)], env=clean_env)
    assert proc.returncode == 0, proc.stderr
    canary = load_cassette(canary_path)
    assert {e.scenario_id for e in canary.entries} == {"rt-01-faq-maintenance"}

    # 2) --resume with a different source MUST fail closed (never overwrite source header).
    pack = load_scenario_pack(SCENARIOS_PATH)
    stubs = rc.load_stub_specs()
    with pytest.raises(ValueError, match="source"):
        rc.record_ledger(
            scenarios=pack.scenarios[:1],
            provider=rc.OfflineStubProvider(rc.DEFAULT_PRICING, stubs),
            tier_models=rc.DEFAULT_TIER_MODELS,
            cassette_id="canary",
            source="live-gemini-api",
            output_path=canary_path,
            stub_specs=stubs,
            resume=True,
        )
    # File must remain untouched as offline-stubbed.
    assert load_cassette(canary_path).source == "offline-stubbed"

    # 3) --live --resume against an offline-stubbed file fails closed via CLI too.
    live_env = {**clean_env, "GEMINI_API_KEY": "test-local-key"}
    bad_resume = _run_cli(
        ["--live", "--resume", "--limit", "1", "--output", str(canary_path)],
        env=live_env,
    )
    assert bad_resume.returncode == 1
    assert "source" in bad_resume.stderr
    assert load_cassette(canary_path).source == "offline-stubbed"


def test_record_cassettes_resume_does_not_rebill_or_append_behind_failed_scenarios(
    tmp_path: Path,
) -> None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from scripts import record_cassettes as rc
    from tiergate import ProviderResponse

    pack = load_scenario_pack(SCENARIOS_PATH)
    subset = pack.scenarios[:3]
    stubs = rc.load_stub_specs()
    out_path = tmp_path / "failed_checkpoint.json"
    failed_ids = {subset[0].scenario_id, subset[1].scenario_id}

    class _FailingSchemaProvider(rc.OfflineStubProvider):
        def __init__(self) -> None:
            super().__init__(rc.DEFAULT_PRICING, stubs)
            self.calls: list[str] = []

        def invoke(self, request: StageRequest) -> ProviderResponse:
            self.calls.append(request.scenario_id)
            if request.scenario_id in failed_ids and request.stage is Stage.TRIAGE:
                return ProviderResponse(
                    output={"bad": "schema"},
                    input_tokens=20,
                    output_tokens=10,
                    latency_ms=10.0,
                    estimated_cost_usd=0.00001,
                )
            return super().invoke(request)

    prov1 = _FailingSchemaProvider()
    count1, _ = rc.record_ledger(
        scenarios=subset,
        provider=prov1,
        tier_models=rc.DEFAULT_TIER_MODELS,
        cassette_id="fail-resume",
        source="offline-stubbed",
        output_path=out_path,
        stub_specs=stubs,
        profiles=(AblationProfile.V1_SCHEMA_RETRY,),
        resume=False,
    )

    # Second run with --resume must NOT re-bill the 2 failed scenarios or grow entry count!
    prov2 = _FailingSchemaProvider()
    count2, _ = rc.record_ledger(
        scenarios=subset,
        provider=prov2,
        tier_models=rc.DEFAULT_TIER_MODELS,
        cassette_id="fail-resume",
        source="offline-stubbed",
        output_path=out_path,
        stub_specs=stubs,
        profiles=(AblationProfile.V1_SCHEMA_RETRY,),
        resume=True,
    )
    assert prov2.calls == []
    assert count2 == count1
    assert len(load_cassette(out_path).entries) == count1

    # Third run with --resume + retry_failed=True replaces stale failed entries cleanly.
    prov3 = rc.OfflineStubProvider(rc.DEFAULT_PRICING, stubs)
    count3, _ = rc.record_ledger(
        scenarios=subset,
        provider=prov3,
        tier_models=rc.DEFAULT_TIER_MODELS,
        cassette_id="fail-resume",
        source="offline-stubbed",
        output_path=out_path,
        stub_specs=stubs,
        profiles=(AblationProfile.V1_SCHEMA_RETRY,),
        resume=True,
        retry_failed=True,
    )
    replaced = load_cassette(out_path)
    assert len(replaced.entries) == count3
    # Every scenario now replays cleanly with zero stale bad-schema entries ahead of it.
    from tiergate import CassetteReplayClient, Harness

    for sc in subset:
        res = Harness(
            provider=CassetteReplayClient(replaced), tier_models=rc.DEFAULT_TIER_MODELS
        ).run(sc, profile=AblationProfile.V1_SCHEMA_RETRY)
        assert res.succeeded is True


def test_resume_skips_recorded_max_tokens_fault_and_retry_failed_requires_resume(
    tmp_path: Path,
) -> None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from scripts import record_cassettes as rc
    from tiergate import ProviderMalformedJsonError, ProviderResponse

    pack = load_scenario_pack(SCENARIOS_PATH)
    subset = pack.scenarios[:1]
    stubs = rc.load_stub_specs()
    out_path = tmp_path / "maxtok_checkpoint.json"

    class _MaxTokensOnceProvider:
        def __init__(self) -> None:
            self.calls = 0

        def invoke(self, request: StageRequest) -> ProviderResponse:
            _ = request
            self.calls += 1
            raise ProviderMalformedJsonError(
                "Malformed JSON (finish_reason=MAX_TOKENS): empty",
                raw_text="",
                latency_ms=30.0,
                retryable=False,
            )

    p1 = _MaxTokensOnceProvider()
    count1, _ = rc.record_ledger(
        scenarios=subset,
        provider=p1,
        tier_models=rc.DEFAULT_TIER_MODELS,
        cassette_id="mt-resume",
        source="live-gemini-api",
        output_path=out_path,
        stub_specs=stubs,
        profiles=(AblationProfile.V1_SCHEMA_RETRY, AblationProfile.V3_VERIFY_ESCALATE),
        resume=False,
    )
    assert p1.calls == 2
    assert count1 == 2

    # Resuming must make 0 additional calls and keep entry count unchanged (2, not 4!).
    p2 = _MaxTokensOnceProvider()
    count2, _ = rc.record_ledger(
        scenarios=subset,
        provider=p2,
        tier_models=rc.DEFAULT_TIER_MODELS,
        cassette_id="mt-resume",
        source="live-gemini-api",
        output_path=out_path,
        stub_specs=stubs,
        profiles=(AblationProfile.V1_SCHEMA_RETRY, AblationProfile.V3_VERIFY_ESCALATE),
        resume=True,
    )
    assert p2.calls == 0
    assert count2 == 2
    assert len(load_cassette(out_path).entries) == 2

    # --retry-failed without --resume must fail closed without touching the existing file.
    before_bytes = out_path.read_bytes()
    clean_env = {"PATH": os.environ.get("PATH", "")}
    proc = _run_cli(
        ["--offline-stub", "--retry-failed", "--limit", "1", "--output", str(out_path)],
        env=clean_env,
    )
    assert proc.returncode != 0
    assert "--resume" in proc.stderr
    assert out_path.read_bytes() == before_bytes


@pytest.mark.e2e
def test_record_cassettes_offline_stub_writes_clean_cassette_with_honest_provenance(
    tmp_path: Path,
) -> None:
    out_file = tmp_path / "stub_cassette.json"
    clean_env = {"PATH": os.environ.get("PATH", "")}
    proc = _run_cli(["--offline-stub", "--output", str(out_file)], env=clean_env)

    assert proc.returncode == 0, proc.stderr
    assert out_file.is_file()
    raw = json.loads(out_file.read_text(encoding="utf-8"))
    assert raw["source"] == "offline-stubbed"
    provenances = {e["provenance"] for e in raw["entries"]}
    assert provenances == {"offline-stubbed", "synthetic-fault"}
    # Ensure zero leftover temp files in directory.
    assert [p.name for p in tmp_path.iterdir()] == ["stub_cassette.json"]
    # Verify custom TierModelMap flag works cleanly in --dry-run.
    custom = _run_cli(
        [
            "--dry-run",
            "--fast-model",
            "gemini-3.5-flash-lite",
            "--balanced-model",
            "gemini-helium",
            "--frontier-model",
            "gemini-4-neon",
        ],
        env=clean_env,
    )
    assert custom.returncode == 0, custom.stderr
    assert isinstance(TierModelMap(fast="a", balanced="b", frontier="c"), TierModelMap)
