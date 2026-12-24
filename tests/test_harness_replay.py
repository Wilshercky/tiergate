import math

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
    JsonValue,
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
                        "severity": "high",
                        "service_id": "checkout-api",
                        "refund_requested": False,
                        "tags": ["latency-regression", "post-deploy"],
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

    assert result.triage.severity is TriageSeverity.HIGH
    assert result.triage.service_id == "checkout-api"
    assert result.triage.refund_requested is False
    assert result.triage.tags == ("latency-regression", "post-deploy")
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
                        "severity": "critical",
                        "service_id": "redis-primary",
                        "refund_requested": False,
                        "tags": ["resource-exhaustion", "redis"],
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
                        "tags": ["resource-exhaustion", "redis"],
                        "refund_requested": False,
                        "service_id": "redis-primary",
                        "severity": "critical",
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
    expected_hash = "478236f03411e26b27d24a2a3c7f985f96e811971d9285b2fd32da7d50416d72"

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
                        "severity": "medium",
                        "service_id": "ingress-gateway",
                        "refund_requested": False,
                        "tags": ["certificate-expiry", "tls"],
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
                        "severity": "low",
                        "service_id": "mismatch-svc",
                        "refund_requested": False,
                        "tags": ["mismatch"],
                        "summary": "Recorded under a different model identifier.",
                    },
                    input_tokens=10,
                    output_tokens=10,
                    latency_ms=10.0,
                    estimated_cost_usd=0.00002,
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
                        "severity": "low",
                        "service_id": "alert-router",
                        "refund_requested": False,
                        "tags": ["alert-noise"],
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
                        "severity": "sev-zero-invalid",
                        "service_id": "payments-db",
                        "refund_requested": True,
                        "tags": ["database"],
                        "summary": "Invalid severity enum.",
                    },
                    input_tokens=40,
                    output_tokens=15,
                    latency_ms=50.0,
                    estimated_cost_usd=0.00005,
                ),
            ),
        ),
    )
    harness = Harness(provider=CassetteReplayClient(cassette), tier_models=tier_models)

    with pytest.raises(ValidationError):
        harness.run(scenario)


def test_run_trace_and_cassette_deep_freeze_nested_mappings_and_sequences() -> None:
    tier_models = _default_tier_models()
    scenario = Scenario(
        scenario_id="inc-freeze",
        title="Nested payload immutability",
        input_text="Verify deep immutability across Cassette and Run Trace.",
    )
    raw_filters: list[JsonValue] = ["eu-west-1", "checkout"]
    raw_nested_args: dict[str, JsonValue] = {"filters": raw_filters, "limit": 5}
    raw_tool_args: dict[str, JsonValue] = {"service": "checkout-api", "options": raw_nested_args}
    raw_output: dict[str, JsonValue] = {
        "severity": "high",
        "service_id": "checkout-api",
        "refund_requested": True,
        "tags": ["latency", "deploy"],
        "summary": "Checkout API latency spiked after deploy.",
    }
    response = ProviderResponse(
        output=raw_output,
        input_tokens=100,
        output_tokens=40,
        latency_ms=120.0,
        estimated_cost_usd=0.0003,
        tool_calls=(ToolCall(name="fetch_deploy_log", arguments=raw_tool_args),),
    )
    cassette = Cassette(
        cassette_id="m1-deep-freeze",
        entries=(
            CassetteEntry(
                scenario_id="inc-freeze",
                stage=Stage.TRIAGE,
                tier=Tier.FAST,
                model_id="model-fast-v1",
                response=response,
            ),
        ),
    )

    first = Harness(provider=CassetteReplayClient(cassette), tier_models=tier_models).run(scenario)
    original_hash = first.trace.trace_hash()

    # Mutating the caller's original containers must not affect stored Cassette or RunTrace.
    raw_tool_args["service"] = "tampered-service"
    raw_nested_args["limit"] = 999
    raw_filters.append("tampered-region")
    raw_output["service_id"] = "tampered-output"

    second = Harness(provider=CassetteReplayClient(cassette), tier_models=tier_models).run(scenario)
    assert second.trace.trace_hash() == original_hash
    assert second.triage.service_id == "checkout-api"

    stored_args = first.trace.stages[0].tool_calls[0].arguments
    with pytest.raises(TypeError):
        stored_args["service"] = "mutated"  # type: ignore[index]

    nested_options = stored_args["options"]
    assert not isinstance(nested_options, dict)
    with pytest.raises(TypeError):
        nested_options["limit"] = 999  # type: ignore[index]

    nested_filters = nested_options["filters"]  # type: ignore[index]
    assert isinstance(nested_filters, tuple)
    with pytest.raises(TypeError):
        nested_filters[0] = "mutated"  # type: ignore[index]

    with pytest.raises(TypeError):
        response.output["service_id"] = "mutated"  # type: ignore[index]


@pytest.mark.parametrize("bad_float", [math.nan, math.inf, -math.inf])
def test_non_finite_floats_are_rejected_in_json_payloads_and_metrics(bad_float: float) -> None:
    with pytest.raises(ValidationError):
        ToolCall(name="read_metric", arguments={"threshold": bad_float})

    with pytest.raises(ValidationError):
        ToolCall(name="read_metric", arguments={"nested": {"values": [1.0, bad_float]}})

    with pytest.raises(ValidationError):
        ProviderResponse(
            output={"score": bad_float},
            input_tokens=10,
            output_tokens=10,
            latency_ms=10.0,
            estimated_cost_usd=0.001,
        )

    with pytest.raises(ValidationError):
        ProviderResponse(
            output={"ok": True},
            input_tokens=10,
            output_tokens=10,
            latency_ms=bad_float,
            estimated_cost_usd=0.001,
        )

    with pytest.raises(ValidationError):
        ProviderResponse(
            output={"ok": True},
            input_tokens=10,
            output_tokens=10,
            latency_ms=10.0,
            estimated_cost_usd=bad_float,
        )


def test_provider_response_requires_explicit_estimated_cost_usd() -> None:
    with pytest.raises(ValidationError):
        ProviderResponse.model_validate(
            {
                "output": {"ok": True},
                "input_tokens": 10,
                "output_tokens": 10,
                "latency_ms": 10.0,
            }
        )


def test_cassette_replay_preserves_strict_fifo_order_for_same_key() -> None:
    tier_models = _default_tier_models()
    scenario = Scenario(
        scenario_id="inc-fifo",
        title="Sequential replay entries",
        input_text="Two distinct responses queued under the same replay key.",
    )
    cassette = Cassette(
        cassette_id="m1-fifo",
        entries=(
            CassetteEntry(
                scenario_id="inc-fifo",
                stage=Stage.TRIAGE,
                tier=Tier.FAST,
                model_id="model-fast-v1",
                response=ProviderResponse(
                    output={
                        "severity": "low",
                        "service_id": "billing-api",
                        "refund_requested": False,
                        "tags": ["first"],
                        "summary": "First queued triage response.",
                    },
                    input_tokens=40,
                    output_tokens=15,
                    latency_ms=55.0,
                    estimated_cost_usd=0.0001,
                ),
            ),
            CassetteEntry(
                scenario_id="inc-fifo",
                stage=Stage.TRIAGE,
                tier=Tier.FAST,
                model_id="model-fast-v1",
                response=ProviderResponse(
                    output={
                        "severity": "critical",
                        "service_id": "billing-api",
                        "refund_requested": True,
                        "tags": ["second", "escalated"],
                        "summary": "Second queued triage response.",
                    },
                    input_tokens=45,
                    output_tokens=20,
                    latency_ms=65.0,
                    estimated_cost_usd=0.0002,
                ),
            ),
        ),
    )
    harness = Harness(provider=CassetteReplayClient(cassette), tier_models=tier_models)

    first = harness.run(scenario)
    second = harness.run(scenario)

    assert first.triage.severity is TriageSeverity.LOW
    assert first.triage.refund_requested is False
    assert first.triage.tags == ("first",)
    assert first.trace.stages[0].latency_ms == 55.0

    assert second.triage.severity is TriageSeverity.CRITICAL
    assert second.triage.refund_requested is True
    assert second.triage.tags == ("second", "escalated")
    assert second.trace.stages[0].latency_ms == 65.0

    with pytest.raises(CassetteExhaustedError, match=r"exhausted.*inc-fifo"):
        harness.run(scenario)


@pytest.mark.parametrize("lax_bool", ["yes", "true", "false", 1, 0])
def test_triage_output_rejects_lax_boolean_coercion(lax_bool: object) -> None:
    from tiergate import TriageOutput

    with pytest.raises(ValidationError):
        TriageOutput.model_validate(
            {
                "severity": "medium",
                "service_id": "billing-api",
                "refund_requested": lax_bool,
                "tags": ["billing"],
                "summary": "Strict boolean check on refund_requested.",
            }
        )


def test_cassette_replay_emits_scripted_http_429_and_malformed_json_faults() -> None:
    from tiergate import (
        CassetteFault,
        FaultKind,
        ProviderMalformedJsonError,
        ProviderRateLimitError,
        StageRequest,
    )

    cassette = Cassette(
        cassette_id="m2-faults",
        entries=(
            CassetteEntry(
                scenario_id="inc-fault",
                stage=Stage.TRIAGE,
                tier=Tier.FAST,
                model_id="model-fast-v1",
                fault=CassetteFault(kind=FaultKind.HTTP_429, message="429 rate limited"),
            ),
            CassetteEntry(
                scenario_id="inc-fault",
                stage=Stage.TRIAGE,
                tier=Tier.FAST,
                model_id="model-fast-v1",
                fault=CassetteFault(
                    kind=FaultKind.MALFORMED_JSON,
                    message="Invalid JSON body",
                    raw_text="{broken",
                ),
            ),
            CassetteEntry(
                scenario_id="inc-fault",
                stage=Stage.TRIAGE,
                tier=Tier.FAST,
                model_id="model-fast-v1",
                response=ProviderResponse(
                    output={
                        "severity": "high",
                        "service_id": "checkout-api",
                        "refund_requested": False,
                        "tags": ["latency"],
                        "summary": "Recovered on third attempt.",
                    },
                    input_tokens=80,
                    output_tokens=24,
                    latency_ms=95.0,
                    estimated_cost_usd=0.0002,
                ),
            ),
        ),
    )
    reloaded = Cassette.model_validate_json(cassette.model_dump_json())
    client = CassetteReplayClient(reloaded)
    req = StageRequest(
        scenario_id="inc-fault",
        stage=Stage.TRIAGE,
        tier=Tier.FAST,
        model_id="model-fast-v1",
        payload={"title": "Fault test"},
    )

    with pytest.raises(ProviderRateLimitError, match="429 rate limited"):
        client.invoke(req)

    with pytest.raises(ProviderMalformedJsonError, match="Invalid JSON body") as exc_info:
        client.invoke(req)
    assert exc_info.value.raw_text == "{broken"

    recovered = client.invoke(req)
    assert recovered.output["service_id"] == "checkout-api"

    with pytest.raises(ValidationError):
        CassetteEntry(
            scenario_id="inc-invalid",
            stage=Stage.TRIAGE,
            tier=Tier.FAST,
            model_id="model-fast-v1",
        )
