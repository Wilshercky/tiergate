import hashlib

import pytest
from pydantic import ValidationError

from tiergate import (
    Cassette,
    CassetteEntry,
    CassetteExhaustedError,
    CassetteMissError,
    CassetteReplayClient,
    CassetteReplayError,
    Harness,
    PolicyGateVerdict,
    ProviderClient,
    ProviderResponse,
    Scenario,
    Stage,
    Tier,
    TierModelMap,
    ToolCall,
    TriageSeverity,
)


def _default_tier_models() -> TierModelMap:
    return TierModelMap(
        fast="model-fast-v1",
        balanced="model-balanced-v1",
        frontier="model-frontier-v1",
    )


def test_harness_executes_triage_stage_offline_and_emits_frozen_run_trace() -> None:
    tier_models = _default_tier_models()
    scenario = Scenario(
        scenario_id="inc-001",
        title="Checkout API latency spike",
        input_text="p99 latency on checkout-api jumped from 120ms to 2400ms after deploy.",
    )
    cassette = Cassette(
        cassette_id="m1-triage-tracer",
        entries=(
            CassetteEntry(
                scenario_id="inc-001",
                stage=Stage.TRIAGE,
                tier=Tier.FAST,
                model_id="model-fast-v1",
                response=ProviderResponse(
                    output={
                        "category": "latency-regression",
                        "severity": "high",
                        "summary": "Checkout API p99 spiked 20x immediately post-deploy.",
                    },
                    input_tokens=140,
                    output_tokens=48,
                    latency_ms=185.5,
                    estimated_cost_usd=0.00042,
                    tool_calls=(
                        ToolCall(
                            name="fetch_deploy_log",
                            arguments={"service": "checkout-api", "limit": 5},
                        ),
                    ),
                ),
            ),
        ),
    )

    reloaded_cassette = Cassette.model_validate_json(cassette.model_dump_json())
    replay_client = CassetteReplayClient(reloaded_cassette)
    assert isinstance(replay_client, ProviderClient)

    harness = Harness(provider=replay_client, tier_models=tier_models)
    result = harness.run(scenario)

    assert result.triage.category == "latency-regression"
    assert result.triage.severity is TriageSeverity.HIGH
    assert result.triage.summary == "Checkout API p99 spiked 20x immediately post-deploy."

    assert result.trace.scenario_id == "inc-001"
    assert len(result.trace.stages) == 1
    stage_trace = result.trace.stages[0]
    assert stage_trace.stage is Stage.TRIAGE
    assert stage_trace.tier is Tier.FAST
    assert stage_trace.model_id == "model-fast-v1"
    assert stage_trace.latency_ms == 185.5
    assert stage_trace.input_tokens == 140
    assert stage_trace.output_tokens == 48
    assert stage_trace.estimated_cost_usd == 0.00042
    assert stage_trace.retries == 0
    assert stage_trace.tool_calls == (
        ToolCall(
            name="fetch_deploy_log",
            arguments={"service": "checkout-api", "limit": 5},
        ),
    )
    assert stage_trace.policy_gate_verdicts == ()
    assert PolicyGateVerdict.ALLOW == "allow"
    assert PolicyGateVerdict.DENY == "deny"
    assert PolicyGateVerdict.REQUIRE_APPROVAL == "require_approval"

    with pytest.raises(ValidationError):
        result.trace.scenario_id = "mutated"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        stage_trace.retries = 3  # type: ignore[misc]


def test_run_trace_canonical_json_and_sha256_hash_are_byte_identical_across_replays() -> None:
    tier_models = _default_tier_models()
    scenario = Scenario(
        scenario_id="inc-002",
        title="Redis connection pool exhaustion",
        input_text="Error rate hit 12% due to redis-primary max clients reached.",
    )
    cassette_a = Cassette(
        cassette_id="m1-determinism",
        entries=(
            CassetteEntry(
                scenario_id="inc-002",
                stage=Stage.TRIAGE,
                tier=Tier.FAST,
                model_id="model-fast-v1",
                response=ProviderResponse(
                    output={
                        "category": "resource-exhaustion",
                        "severity": "critical",
                        "summary": "Redis primary hit max client connections.",
                    },
                    input_tokens=95,
                    output_tokens=32,
                    latency_ms=110.0,
                    estimated_cost_usd=0.00025,
                    tool_calls=(
                        ToolCall(
                            name="read_pool_metrics",
                            arguments={"window_min": 15, "cluster": "redis-primary"},
                        ),
                    ),
                ),
            ),
        ),
    )
    cassette_b = Cassette(
        cassette_id="m1-determinism",
        entries=(
            CassetteEntry(
                scenario_id="inc-002",
                stage=Stage.TRIAGE,
                tier=Tier.FAST,
                model_id="model-fast-v1",
                response=ProviderResponse(
                    output={
                        "summary": "Redis primary hit max client connections.",
                        "severity": "critical",
                        "category": "resource-exhaustion",
                    },
                    input_tokens=95,
                    output_tokens=32,
                    latency_ms=110.0,
                    estimated_cost_usd=0.00025,
                    tool_calls=(
                        ToolCall(
                            name="read_pool_metrics",
                            arguments={"cluster": "redis-primary", "window_min": 15},
                        ),
                    ),
                ),
            ),
        ),
    )

    first = Harness(provider=CassetteReplayClient(cassette_a), tier_models=tier_models).run(
        scenario
    )
    second = Harness(provider=CassetteReplayClient(cassette_a), tier_models=tier_models).run(
        scenario
    )
    reordered = Harness(provider=CassetteReplayClient(cassette_b), tier_models=tier_models).run(
        scenario
    )

    expected_canonical = (
        '{"scenario_id":"inc-002","stages":[{'
        '"estimated_cost_usd":0.00025,'
        '"input_tokens":95,'
        '"latency_ms":110.0,'
        '"model_id":"model-fast-v1",'
        '"output_tokens":32,'
        '"policy_gate_verdicts":[],'
        '"retries":0,'
        '"stage":"Triage",'
        '"tier":"fast",'
        '"tool_calls":[{"arguments":{"cluster":"redis-primary","window_min":15},'
        '"name":"read_pool_metrics"}]'
        "}]}"
    )
    expected_hash = hashlib.sha256(expected_canonical.encode("utf-8")).hexdigest()

    assert first.trace.canonical_json() == expected_canonical
    assert second.trace.canonical_json() == expected_canonical
    assert reordered.trace.canonical_json() == expected_canonical
    assert first.trace.trace_hash() == expected_hash
    assert second.trace.trace_hash() == expected_hash
    assert reordered.trace.trace_hash() == expected_hash


def test_tier_slots_resolve_model_identifiers_from_configuration() -> None:
    custom_models = TierModelMap(
        fast="custom-fast-2026",
        balanced="custom-balanced-2026",
        frontier="custom-frontier-2026",
    )
    assert custom_models.resolve(Tier.FAST) == "custom-fast-2026"
    assert custom_models.resolve(Tier.BALANCED) == "custom-balanced-2026"
    assert custom_models.resolve(Tier.FRONTIER) == "custom-frontier-2026"

    scenario = Scenario(
        scenario_id="inc-003",
        title="TLS cert expiry warning",
        input_text="Ingress certificate expires in 12 hours.",
    )
    cassette = Cassette(
        cassette_id="m1-tier-mapping",
        entries=(
            CassetteEntry(
                scenario_id="inc-003",
                stage=Stage.TRIAGE,
                tier=Tier.FAST,
                model_id="custom-fast-2026",
                response=ProviderResponse(
                    output={
                        "category": "certificate-expiry",
                        "severity": "medium",
                        "summary": "Ingress TLS certificate expires in 12h.",
                    },
                    input_tokens=60,
                    output_tokens=20,
                    latency_ms=75.0,
                    estimated_cost_usd=0.0001,
                ),
            ),
        ),
    )

    result = Harness(provider=CassetteReplayClient(cassette), tier_models=custom_models).run(
        scenario
    )

    assert result.trace.stages[0].tier is Tier.FAST
    assert result.trace.stages[0].model_id == "custom-fast-2026"


def test_cassette_replay_raises_clear_error_on_missing_entry() -> None:
    tier_models = _default_tier_models()
    scenario = Scenario(
        scenario_id="inc-missing",
        title="Unknown scenario",
        input_text="No recorded response exists for this scenario.",
    )
    cassette = Cassette(
        cassette_id="m1-mismatched",
        entries=(
            CassetteEntry(
                scenario_id="inc-missing",
                stage=Stage.TRIAGE,
                tier=Tier.FAST,
                model_id="different-fast-model",
                response=ProviderResponse(
                    output={
                        "category": "mismatch",
                        "severity": "low",
                        "summary": "Recorded under a different model identifier.",
                    },
                    input_tokens=10,
                    output_tokens=10,
                    latency_ms=10.0,
                ),
            ),
        ),
    )
    harness = Harness(provider=CassetteReplayClient(cassette), tier_models=tier_models)

    with pytest.raises(CassetteMissError, match=r"inc-missing.*Triage.*fast.*model-fast-v1") as exc:
        harness.run(scenario)

    assert isinstance(exc.value, CassetteReplayError)


def test_cassette_replay_raises_clear_error_on_exhausted_entry() -> None:
    tier_models = _default_tier_models()
    scenario = Scenario(
        scenario_id="inc-once",
        title="Single recorded response",
        input_text="Only one recorded response exists in the cassette.",
    )
    cassette = Cassette(
        cassette_id="m1-single",
        entries=(
            CassetteEntry(
                scenario_id="inc-once",
                stage=Stage.TRIAGE,
                tier=Tier.FAST,
                model_id="model-fast-v1",
                response=ProviderResponse(
                    output={
                        "category": "alert-noise",
                        "severity": "low",
                        "summary": "Transient alert cleared automatically.",
                    },
                    input_tokens=50,
                    output_tokens=18,
                    latency_ms=64.0,
                    estimated_cost_usd=0.00008,
                ),
            ),
        ),
    )
    harness = Harness(provider=CassetteReplayClient(cassette), tier_models=tier_models)

    harness.run(scenario)

    with pytest.raises(
        CassetteExhaustedError, match=r"exhausted.*inc-once.*Triage.*fast.*model-fast-v1"
    ) as exc:
        harness.run(scenario)

    assert isinstance(exc.value, CassetteReplayError)


def test_harness_rejects_malformed_triage_output_from_cassette() -> None:
    tier_models = _default_tier_models()
    scenario = Scenario(
        scenario_id="inc-bad-output",
        title="Malformed provider output",
        input_text="Provider returned an unrecognized severity value.",
    )
    cassette = Cassette(
        cassette_id="m1-malformed",
        entries=(
            CassetteEntry(
                scenario_id="inc-bad-output",
                stage=Stage.TRIAGE,
                tier=Tier.FAST,
                model_id="model-fast-v1",
                response=ProviderResponse(
                    output={
                        "category": "database",
                        "severity": "sev-zero-invalid",
                        "summary": "Invalid severity enum.",
                    },
                    input_tokens=40,
                    output_tokens=15,
                    latency_ms=50.0,
                ),
            ),
        ),
    )
    harness = Harness(provider=CassetteReplayClient(cassette), tier_models=tier_models)

    with pytest.raises(ValidationError):
        harness.run(scenario)
