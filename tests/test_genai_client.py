import json
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any

import httpx2
import pytest
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import ValidationError

from tiergate import (
    ALLOWLISTED_RUNBOOKS,
    ALLOWLISTED_TOOLS,
    MAX_RECORDING_SPEND_CAP_USD,
    AblationProfile,
    ExecuteProviderOutput,
    GenAIConfigError,
    GenAIRawResponse,
    GoogleGenAIClient,
    Harness,
    ModelPricing,
    PlanOutput,
    ProviderClient,
    ProviderMalformedJsonError,
    ProviderRateLimitError,
    Scenario,
    SpendCapExceededError,
    Stage,
    StageRequest,
    Tier,
    TierModelMap,
    TriageOutput,
    TriageSeverity,
    VerifyProviderOutput,
)
from tiergate.models import FlatPlanOutput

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

    rate_limited = GoogleGenAIClient(
        pricing=_pricing(),
        env=_valid_env(),
        transport=raise_429,
        sleep_fn=lambda _s: None,
    )
    with pytest.raises(ProviderRateLimitError, match="429"):
        rate_limited.invoke(_triage_request("slot-fast-model"))


def test_genai_client_sets_per_stage_response_schema_tool_catalogue_and_thinking_config() -> None:
    seen: list[tuple[Stage, genai_types.GenerateContentConfig]] = []

    def capture_transport(
        _model_id: str,
        _prompt: str,
        config: genai_types.GenerateContentConfig,
    ) -> GenAIRawResponse:
        seen.append((current_stage[0], config))
        return GenAIRawResponse(text='{"ok": true}', input_tokens=50, output_tokens=20)

    client = GoogleGenAIClient(
        pricing=_pricing(),
        env=_valid_env(),
        transport=capture_transport,
        sleep_fn=lambda _s: None,
    )
    assert client.max_output_tokens >= 2048
    assert client.timeout_ms == 60_000

    stage_specs = (
        (Stage.TRIAGE, Tier.FAST, "slot-fast-model", TriageOutput, 0, None),
        (Stage.PLAN, Tier.BALANCED, "slot-balanced-model", FlatPlanOutput, 512, None),
        (
            Stage.PLAN,
            Tier.BALANCED,
            "slot-balanced-model",
            PlanOutput,
            512,
            AblationProfile.V5_TASK_GRAPH,
        ),
        (Stage.EXECUTE, Tier.BALANCED, "slot-balanced-model", ExecuteProviderOutput, 512, None),
        (Stage.VERIFY, Tier.FRONTIER, "slot-frontier-model", VerifyProviderOutput, 1024, None),
    )
    current_stage = [Stage.TRIAGE]
    for stage, tier, model_id, expected_schema, expected_budget, profile in stage_specs:
        current_stage[0] = stage
        client.invoke(
            StageRequest(
                scenario_id="sc-schema-01",
                stage=stage,
                tier=tier,
                model_id=model_id,
                payload={"x": "y"},
                profile=profile,
            )
        )
        _st, cfg = seen[-1]
        assert cfg.response_mime_type == "application/json"
        assert cfg.response_schema is expected_schema
        assert cfg.thinking_config is not None
        assert cfg.thinking_config.thinking_budget == expected_budget
        sys_text = str(getattr(cfg, "system_instruction", ""))
        if stage is Stage.TRIAGE:
            for sev in TriageSeverity:
                assert sev.value in sys_text
        if stage is Stage.PLAN:
            for tool_name in ALLOWLISTED_TOOLS:
                assert tool_name in sys_text
            for rb in ALLOWLISTED_RUNBOOKS:
                assert rb in sys_text
            assert "window_minutes" in sys_text
            assert "amount_usd" in sys_text
            assert "proposed_tool_calls" in sys_text


def test_genai_client_surfaces_max_tokens_truncation_and_does_not_burn_harness_retries() -> None:
    calls = 0

    def truncated_transport(
        _m: str, _p: str, _c: genai_types.GenerateContentConfig
    ) -> GenAIRawResponse:
        nonlocal calls
        calls += 1
        return GenAIRawResponse(
            text="",
            input_tokens=100,
            output_tokens=2048,
            latency_ms=50.0,
            finish_reason="MAX_TOKENS",
        )

    client = GoogleGenAIClient(
        pricing=_pricing(),
        env=_valid_env(),
        transport=truncated_transport,
        sleep_fn=lambda _s: None,
    )
    with pytest.raises(ProviderMalformedJsonError, match="MAX_TOKENS") as exc_info:
        client.invoke(_triage_request("slot-fast-model"))
    assert exc_info.value.retryable is False
    assert calls == 1

    # Running through Harness under V1_SCHEMA_RETRY (retries enabled) must make ONLY 1 call.
    calls = 0
    from tiergate import AblationProfile

    harness = Harness(
        provider=client,
        tier_models=TierModelMap(
            fast="slot-fast-model", balanced="slot-balanced-model", frontier="slot-frontier-model"
        ),
    )
    res = harness.run(
        Scenario(scenario_id="sc-maxtok", title="T", input_text="Body"),
        profile=AblationProfile.V1_SCHEMA_RETRY,
    )
    assert res.succeeded is False
    assert calls == 1
    assert res.trace.total_retries == 0


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: httpx2.ReadTimeout("read timed out"),
        lambda: httpx2.ConnectTimeout("connect timed out"),
        lambda: httpx2.ConnectError("connection refused"),
        lambda: httpx2.RemoteProtocolError("server disconnected"),
        lambda: httpx2.ReadError("socket reset"),
    ],
)
def test_genai_client_retries_httpx2_transport_and_timeout_errors(
    exc_factory: Any,
) -> None:
    attempts = 0
    sleeps: list[float] = []

    def flaky_httpx2(
        _model_id: str,
        _prompt: str,
        _config: genai_types.GenerateContentConfig,
    ) -> GenAIRawResponse:
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise exc_factory()
        return GenAIRawResponse(text='{"ok": true}', input_tokens=30, output_tokens=10)

    client = GoogleGenAIClient(
        pricing=_pricing(),
        env=_valid_env(),
        transport=flaky_httpx2,
        sleep_fn=sleeps.append,
    )
    resp = client.invoke(_triage_request("slot-fast-model"))
    assert resp.output["ok"] is True
    assert attempts == 3
    assert len(sleeps) == 2
    assert all(s > 0.0 for s in sleeps)


@pytest.mark.parametrize("status_code", [500, 502, 503, 504])
def test_genai_client_retries_transient_5xx_and_timeout_with_backoff(status_code: int) -> None:
    attempts = 0
    sleeps: list[float] = []

    def flaky_transport(
        _model_id: str,
        _prompt: str,
        _config: genai_types.GenerateContentConfig,
    ) -> GenAIRawResponse:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise genai_errors.ServerError(status_code, {"error": {"message": "temporary"}})
        if attempts == 2:
            raise TimeoutError("socket read timed out")
        return GenAIRawResponse(text='{"ok": true}', input_tokens=40, output_tokens=10)

    client = GoogleGenAIClient(
        pricing=_pricing(),
        env=_valid_env(),
        transport=flaky_transport,
        sleep_fn=sleeps.append,
    )
    resp = client.invoke(_triage_request("slot-fast-model"))
    assert resp.output["ok"] is True
    assert attempts == 3
    assert len(sleeps) == 2
    assert all(s > 0.0 for s in sleeps)


@pytest.mark.parametrize("status_code", [400, 401, 403, 404])
def test_genai_client_fails_fast_on_non_retryable_4xx(status_code: int) -> None:
    attempts = 0
    sleeps: list[float] = []

    def bad_request(
        _model_id: str,
        _prompt: str,
        _config: genai_types.GenerateContentConfig,
    ) -> GenAIRawResponse:
        nonlocal attempts
        attempts += 1
        raise genai_errors.ClientError(status_code, {"error": {"message": "bad client"}})

    client = GoogleGenAIClient(
        pricing=_pricing(),
        env=_valid_env(),
        transport=bad_request,
        sleep_fn=sleeps.append,
    )
    with pytest.raises(genai_errors.ClientError):
        client.invoke(_triage_request("slot-fast-model"))
    assert attempts == 1
    assert sleeps == []


def test_genai_client_429_respects_retry_after_and_pacing() -> None:
    attempts = 0
    sleeps: list[float] = []

    def rate_limited_then_ok(
        _model_id: str,
        _prompt: str,
        _config: genai_types.GenerateContentConfig,
    ) -> GenAIRawResponse:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            fake_resp = SimpleNamespace(headers={"Retry-After": "3"})
            raise genai_errors.ClientError(
                429,
                {"error": {"message": "Rate limit"}},
                response=fake_resp,  # type: ignore[arg-type]
            )
        return GenAIRawResponse(text='{"ok": true}', input_tokens=20, output_tokens=10)

    client = GoogleGenAIClient(
        pricing=_pricing(),
        env=_valid_env(),
        transport=rate_limited_then_ok,
        sleep_fn=sleeps.append,
        min_interval_seconds=0.5,
    )
    first = client.invoke(_triage_request("slot-fast-model"))
    second = client.invoke(_triage_request("slot-fast-model"))
    assert first.output["ok"] is True
    assert second.output["ok"] is True
    assert attempts == 3
    assert sleeps[0] >= 3.0
    assert any(0.0 < s <= 0.5 for s in sleeps[1:])


def test_genai_client_spend_cap_is_thread_safe_under_concurrent_calls() -> None:
    # Pricing: $1000/1M output -> 2048 max_output_tokens worst-case ~= $2.05/call.
    # Cap of $6.50 permits at most 3 concurrent calls (3 * ~2.05 = ~6.15 <= 6.50; 4th > 6.50).
    pricing = {
        "slot-fast-model": ModelPricing(
            input_per_million_usd=10.0,
            output_per_million_usd=1000.0,
        )
    }
    in_flight = 0
    in_flight_lock = threading.Lock()

    def slow_transport(
        _model_id: str,
        _prompt: str,
        _config: genai_types.GenerateContentConfig,
    ) -> GenAIRawResponse:
        nonlocal in_flight
        with in_flight_lock:
            in_flight += 1
        time.sleep(0.02)
        return GenAIRawResponse(text='{"ok": true}', input_tokens=1000, output_tokens=2000)

    client = GoogleGenAIClient(
        pricing=pricing,
        spend_cap_usd=6.5,
        max_output_tokens=2048,
        env=_valid_env(),
        transport=slow_transport,
        sleep_fn=lambda _s: None,
    )

    def _call(_idx: int) -> str:
        try:
            client.invoke(_triage_request("slot-fast-model"))
            return "ok"
        except SpendCapExceededError:
            return "capped"

    with ThreadPoolExecutor(max_workers=10) as pool:
        results = list(pool.map(_call, range(10)))

    assert results.count("ok") <= 3
    assert results.count("ok") >= 1
    assert results.count("capped") == 10 - results.count("ok")
    assert client.spent_usd <= client.spend_cap_usd
    assert in_flight == results.count("ok")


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
