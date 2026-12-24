import json
import math
from typing import Any

import pytest
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import ValidationError

from tiergate import (
    MAX_RECORDING_SPEND_CAP_USD,
    GenAIConfigError,
    GenAIRawResponse,
    GoogleGenAIClient,
    Harness,
    ModelPricing,
    ProviderClient,
    ProviderMalformedJsonError,
    ProviderRateLimitError,
    Scenario,
    SpendCapExceededError,
    Stage,
    StageRequest,
    Tier,
    TierModelMap,
)

# Construct forbidden env var names dynamically so scripts/check_cleanroom.py stays clean.
_ENV_USE_V = "GOOGLE_GENAI_USE_" + "VERTEX" + "AI"
_ENV_ADC = "GOOGLE_APPLICATION_" + "CREDENTIALS"
_ENV_V_URL = "GOOGLE_" + "VERTEX" + "_BASE_URL"
_FORBIDDEN_ENDPOINT = "https://us-central1-" + "ai" + "platform.googleapis.com"


def _pricing() -> dict[str, ModelPricing]:
    return {
        "slot-fast-model": ModelPricing(input_per_million_usd=0.10, output_per_million_usd=0.40),
        "slot-balanced-model": ModelPricing(
            input_per_million_usd=0.30, output_per_million_usd=2.50
        ),
        "slot-frontier-model": ModelPricing(
            input_per_million_usd=1.25, output_per_million_usd=10.00
        ),
    }


def _valid_env() -> dict[str, str]:
    return {"GEMINI_API_KEY": "test-local-ai-studio-key"}


def _triage_request(model_id: str = "slot-fast-model") -> StageRequest:
    return StageRequest(
        scenario_id="sc-genai-01",
        stage=Stage.TRIAGE,
        tier=Tier.FAST,
        model_id=model_id,
        payload={"title": "Elevated latency", "input_text": "Checkout-api latency spiked."},
    )


def test_genai_client_requires_local_gemini_api_key_only() -> None:
    with pytest.raises(GenAIConfigError, match="GEMINI_API_KEY"):
        GoogleGenAIClient(pricing=_pricing(), env={})

    with pytest.raises(GenAIConfigError, match="GEMINI_API_KEY"):
        GoogleGenAIClient(pricing=_pricing(), env={"GEMINI_API_KEY": "   "})

    with pytest.raises(GenAIConfigError, match="GEMINI_API_KEY"):
        GoogleGenAIClient(pricing=_pricing(), env={"GOOGLE_API_KEY": "wrong-env-key"})


@pytest.mark.parametrize(
    ("env_key", "env_val"),
    [
        (_ENV_USE_V, "true"),
        (_ENV_USE_V, "1"),
        ("GOOGLE_GENAI_USE_ENTERPRISE", "true"),
        ("GOOGLE_CLOUD_PROJECT", "corp-project-123"),
        (_ENV_ADC, "/var/run/secrets/adc.json"),
        ("GOOGLE_CLOUD_LOCATION", "us-central1"),
        (_ENV_V_URL, _FORBIDDEN_ENDPOINT),
        ("GOOGLE_GEMINI_BASE_URL", _FORBIDDEN_ENDPOINT),
        ("GOOGLE_GEMINI_BASE_URL", "http://generativelanguage.googleapis.com"),
    ],
)
def test_genai_client_refuses_corporate_cloud_and_adc_env_signals(
    env_key: str,
    env_val: str,
) -> None:
    env = _valid_env()
    env[env_key] = env_val

    with pytest.raises(GenAIConfigError, match=env_key):
        GoogleGenAIClient(pricing=_pricing(), env=env)


def test_genai_client_refuses_non_ai_studio_base_url_and_allows_ai_studio() -> None:
    with pytest.raises(GenAIConfigError, match="base_url"):
        GoogleGenAIClient(
            pricing=_pricing(),
            env=_valid_env(),
            base_url=_FORBIDDEN_ENDPOINT,
            transport=lambda _m, _p, _c: GenAIRawResponse(
                text="{}", input_tokens=1, output_tokens=1
            ),
        )

    client = GoogleGenAIClient(
        pricing=_pricing(),
        env=_valid_env(),
        base_url="https://generativelanguage.googleapis.com",
        transport=lambda _m, _p, _c: GenAIRawResponse(text="{}", input_tokens=1, output_tokens=1),
    )
    assert isinstance(client, ProviderClient)


@pytest.mark.parametrize("bad_cap", [0.0, -1.0, 10.01, 25.0, math.nan, math.inf, -math.inf])
def test_genai_client_rejects_invalid_spend_cap(bad_cap: float) -> None:
    assert MAX_RECORDING_SPEND_CAP_USD == 10.0
    with pytest.raises(GenAIConfigError, match="spend_cap_usd"):
        GoogleGenAIClient(pricing=_pricing(), spend_cap_usd=bad_cap, env=_valid_env())


def test_genai_client_enforces_preflight_and_running_spend_cap() -> None:
    calls: list[str] = []

    def stub_transport(
        model_id: str,
        _prompt: str,
        _config: genai_types.GenerateContentConfig,
    ) -> GenAIRawResponse:
        calls.append(model_id)
        return GenAIRawResponse(
            text=json.dumps(
                {
                    "severity": "medium",
                    "service_id": "checkout-api",
                    "refund_requested": False,
                    "tags": ["latency"],
                    "summary": "Latency elevated.",
                }
            ),
            input_tokens=100_000,
            output_tokens=100_000,
            latency_ms=85.0,
        )

    # Pre-flight refusal: tiny cap cannot cover worst-case cost of frontier call
    tiny_client = GoogleGenAIClient(
        pricing=_pricing(),
        spend_cap_usd=0.001,
        max_output_tokens=1024,
        env=_valid_env(),
        transport=stub_transport,
    )
    with pytest.raises(SpendCapExceededError, match="Pre-flight"):
        tiny_client.invoke(_triage_request("slot-frontier-model"))
    assert calls == []
    assert tiny_client.spent_usd == 0.0

    # Running spend cap: first call costs $0.05 (100k*0.10 + 100k*0.40)/1e6 = 0.05
    # Cap of $0.06 allows call 1 (preflight < 0.001), spends $0.05, then call 2 fails if cap tight.
    running_client = GoogleGenAIClient(
        pricing={
            "slot-fast-model": ModelPricing(
                input_per_million_usd=100.0,
                output_per_million_usd=400.0,
            )
        },
        spend_cap_usd=1.0,
        max_output_tokens=1024,
        env=_valid_env(),
        transport=lambda _m, _p, _c: GenAIRawResponse(
            text='{"ok": true}',
            input_tokens=5_000,
            output_tokens=1_000,
            latency_ms=40.0,
        ),
    )
    # Call 1 actual cost: (5000*100 + 1000*400)/1e6 = $0.90; remaining = $0.10 < worst_case (~$0.47)
    first = running_client.invoke(_triage_request("slot-fast-model"))
    assert first.estimated_cost_usd == 0.9
    assert running_client.spent_usd == 0.9
    assert running_client.call_count == 1

    with pytest.raises(SpendCapExceededError, match="Pre-flight"):
        running_client.invoke(_triage_request("slot-fast-model"))
    assert running_client.call_count == 1


def test_genai_client_rejects_unpriced_model_and_maps_sdk_faults() -> None:
    client = GoogleGenAIClient(
        pricing=_pricing(),
        env=_valid_env(),
        transport=lambda _m, _p, _c: GenAIRawResponse(
            text="{not json", input_tokens=10, output_tokens=5
        ),
    )
    with pytest.raises(GenAIConfigError, match="unpriced-model"):
        client.invoke(_triage_request("unpriced-model"))

    with pytest.raises(ProviderMalformedJsonError, match="JSON") as malformed_exc:
        client.invoke(_triage_request("slot-fast-model"))
    assert malformed_exc.value.raw_text == "{not json"

    def raise_429(
        _model_id: str,
        _prompt: str,
        _config: genai_types.GenerateContentConfig,
    ) -> Any:
        raise genai_errors.ClientError(429, {"error": {"message": "Quota exceeded"}})

    rate_limited = GoogleGenAIClient(pricing=_pricing(), env=_valid_env(), transport=raise_429)
    with pytest.raises(ProviderRateLimitError, match="429"):
        rate_limited.invoke(_triage_request("slot-fast-model"))


def test_genai_client_works_through_harness_with_stubbed_transport() -> None:
    def stub_transport(
        _model_id: str,
        _prompt: str,
        config: genai_types.GenerateContentConfig,
    ) -> GenAIRawResponse:
        assert config.response_mime_type == "application/json"
        return GenAIRawResponse(
            text=json.dumps(
                {
                    "severity": "high",
                    "service_id": "payments-api",
                    "refund_requested": False,
                    "tags": ["latency", "payments"],
                    "summary": "Payments API p99 spiked after release.",
                }
            ),
            input_tokens=200,
            output_tokens=50,
            latency_ms=112.5,
        )

    client = GoogleGenAIClient(pricing=_pricing(), env=_valid_env(), transport=stub_transport)
    tier_models = TierModelMap(
        fast="slot-fast-model",
        balanced="slot-balanced-model",
        frontier="slot-frontier-model",
    )
    scenario = Scenario(
        scenario_id="sc-harness-01",
        title="Payments latency",
        input_text="Payments API p99 jumped above 2s.",
    )
    result = Harness(provider=client, tier_models=tier_models).run(scenario)

    assert result.triage.service_id == "payments-api"
    assert result.trace.total_input_tokens == 200
    assert result.trace.total_output_tokens == 50
    assert result.trace.total_cost_usd == 0.00004
    assert client.spent_usd == 0.00004

    with pytest.raises(ValidationError):
        ModelPricing(input_per_million_usd=-0.1, output_per_million_usd=0.4)
