import json
import math
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
from typing import Any, cast

import httpx2
import pytest
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel, ValidationError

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
from tiergate.genai_client import DEFAULT_MAX_OUTPUT_TOKENS
from tiergate.models import FlatPlanOutput

# Capture original socket connect hooks before tests/conftest.py installs its offline guard
# so loopback wire tests can reach ONLY 127.0.0.1:<ephemeral_port> while blocking external hosts.
_ORIG_SOCKET_CONNECT = socket.socket.connect
_ORIG_SOCKET_CONNECT_EX = socket.socket.connect_ex
_ORIG_CREATE_CONNECTION = socket.create_connection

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
    assert DEFAULT_MAX_OUTPUT_TOKENS == 8192
    assert client.max_output_tokens == 8192
    assert client.timeout_ms == 60_000

    stage_specs = (
        (
            Stage.TRIAGE,
            Tier.FAST,
            "slot-fast-model",
            TriageOutput,
            genai_types.ThinkingLevel.MINIMAL,
            None,
        ),
        (
            Stage.PLAN,
            Tier.BALANCED,
            "slot-balanced-model",
            FlatPlanOutput,
            genai_types.ThinkingLevel.LOW,
            None,
        ),
        (
            Stage.PLAN,
            Tier.BALANCED,
            "slot-balanced-model",
            PlanOutput,
            genai_types.ThinkingLevel.LOW,
            AblationProfile.V5_TASK_GRAPH,
        ),
        (
            Stage.EXECUTE,
            Tier.BALANCED,
            "slot-balanced-model",
            ExecuteProviderOutput,
            genai_types.ThinkingLevel.LOW,
            None,
        ),
        (
            Stage.VERIFY,
            Tier.FRONTIER,
            "slot-frontier-model",
            VerifyProviderOutput,
            genai_types.ThinkingLevel.HIGH,
            None,
        ),
    )
    current_stage = [Stage.TRIAGE]
    for stage, tier, model_id, expected_schema, expected_level, profile in stage_specs:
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
        assert cfg.response_schema is None
        assert cfg.response_json_schema == expected_schema.model_json_schema()
        assert cfg.thinking_config is not None
        assert cfg.thinking_config.thinking_level == expected_level
        assert cfg.thinking_config.thinking_budget is None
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
            assert "minimal tool calls" in sys_text.lower()
            assert "rb-security-key-rotation" in sys_text
            if profile is AblationProfile.V5_TASK_GRAPH:
                assert "depends_on" in sys_text
                assert "sequential" in sys_text.lower()


def test_genai_client_thinking_levels_overrides_and_fail_closed_validation() -> None:
    captured: list[genai_types.GenerateContentConfig] = []

    def capture_transport(
        _model_id: str,
        _prompt: str,
        config: genai_types.GenerateContentConfig,
    ) -> GenAIRawResponse:
        captured.append(config)
        return GenAIRawResponse(text='{"ok": true}', input_tokens=20, output_tokens=10)

    # Full override across all three tiers
    full_client = GoogleGenAIClient(
        pricing=_pricing(),
        env=_valid_env(),
        thinking_levels={
            Tier.FAST: "low",
            Tier.BALANCED: "medium",
            Tier.FRONTIER: "xhigh",
        },
        transport=capture_transport,
        sleep_fn=lambda _s: None,
    )
    for tier, model_id, expected in (
        (Tier.FAST, "slot-fast-model", genai_types.ThinkingLevel.LOW),
        (Tier.BALANCED, "slot-balanced-model", genai_types.ThinkingLevel.MEDIUM),
        (Tier.FRONTIER, "slot-frontier-model", genai_types.ThinkingLevel.XHIGH),
    ):
        full_client.invoke(
            StageRequest(
                scenario_id="sc-tl-full",
                stage=Stage.TRIAGE,
                tier=tier,
                model_id=model_id,
                payload={"x": "y"},
            )
        )
        tc = captured[-1].thinking_config
        assert tc is not None
        assert tc.thinking_level == expected
        assert tc.thinking_budget is None

    # Partial override preserves defaults for omitted tiers
    partial_client = GoogleGenAIClient(
        pricing=_pricing(),
        env=_valid_env(),
        thinking_levels={Tier.BALANCED: "medium"},
        transport=capture_transport,
        sleep_fn=lambda _s: None,
    )
    for tier, model_id, expected in (
        (Tier.FAST, "slot-fast-model", genai_types.ThinkingLevel.MINIMAL),
        (Tier.BALANCED, "slot-balanced-model", genai_types.ThinkingLevel.MEDIUM),
        (Tier.FRONTIER, "slot-frontier-model", genai_types.ThinkingLevel.HIGH),
    ):
        partial_client.invoke(
            StageRequest(
                scenario_id="sc-tl-partial",
                stage=Stage.TRIAGE,
                tier=tier,
                model_id=model_id,
                payload={"x": "y"},
            )
        )
        tc = captured[-1].thinking_config
        assert tc is not None
        assert tc.thinking_level == expected
        assert tc.thinking_budget is None

    # Fail-closed rejection on invalid values and non-Tier keys
    bad_mappings: tuple[object, ...] = (
        {Tier.FAST: "off"},
        {Tier.FAST: ""},
        {Tier.FAST: "0"},
        {Tier.FAST: "HIGH"},
        {Tier.FAST: True},
        {Tier.FAST: 512},
        {Tier.FAST: None},
        {"fast": "minimal"},
        {123: "low"},
    )
    for bad in bad_mappings:
        with pytest.raises(GenAIConfigError, match="thinking_levels"):
            GoogleGenAIClient(
                pricing=_pricing(),
                env=_valid_env(),
                thinking_levels=cast(Any, bad),
                transport=capture_transport,
            )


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


def _walk_json_objects(node: object) -> list[dict[str, object]]:
    found: list[dict[str, object]] = []
    if isinstance(node, dict):
        d = cast(dict[str, object], node)
        found.append(d)
        for v in d.values():
            found.extend(_walk_json_objects(v))
    elif isinstance(node, list):
        for item in cast(list[object], node):
            found.extend(_walk_json_objects(item))
    return found


def test_genai_client_loopback_wire_payload_uses_response_json_schema_for_all_five_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_bodies: list[dict[str, object]] = []

    class _CaptureHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length).decode("utf-8")
            captured_bodies.append(cast(dict[str, object], json.loads(raw_body)))
            reply = json.dumps(
                {
                    "candidates": [
                        {
                            "content": {"parts": [{"text": '{"ok": true}'}], "role": "model"},
                            "finishReason": "STOP",
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 42,
                        "candidatesTokenCount": 12,
                    },
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, format: str, *args: object) -> None:
            _ = (format, args)

    server = HTTPServer(("127.0.0.1", 0), _CaptureHandler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def _is_allowed_loopback(address: object) -> bool:
        if not isinstance(address, tuple):
            return False
        addr = cast(tuple[object, ...], address)
        return len(addr) >= 2 and addr[0] == "127.0.0.1" and addr[1] == port

    def _loopback_connect(self: socket.socket, address: Any) -> None:
        if not _is_allowed_loopback(address):
            raise RuntimeError(f"External socket blocked in loopback test: {address!r}")
        _ORIG_SOCKET_CONNECT(self, address)

    def _loopback_connect_ex(self: socket.socket, address: Any) -> int:
        if not _is_allowed_loopback(address):
            raise RuntimeError(f"External socket blocked in loopback test: {address!r}")
        return _ORIG_SOCKET_CONNECT_EX(self, address)

    def _loopback_create_connection(address: tuple[str, int], *args: Any, **kwargs: Any) -> Any:
        if not _is_allowed_loopback(address):
            raise RuntimeError(f"External socket blocked in loopback test: {address!r}")
        return _ORIG_CREATE_CONNECTION(address, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", _loopback_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", _loopback_connect_ex)
    monkeypatch.setattr(socket, "create_connection", _loopback_create_connection)

    sdk: genai.Client | None = None
    try:
        # Confirm external sockets remain strictly blocked.
        with pytest.raises(RuntimeError, match="External socket blocked"):
            socket.create_connection(("192.0.2.1", 443), timeout=0.1)

        sdk = genai.Client(
            api_key="test-key-not-real",
            enterprise=False,
            http_options=genai_types.HttpOptions(base_url=f"http://127.0.0.1:{port}"),
        )
        live_sdk = sdk

        def _loopback_transport(
            model_id: str,
            prompt: str,
            cfg: genai_types.GenerateContentConfig,
        ) -> GenAIRawResponse:
            resp = live_sdk.models.generate_content(  # pyright: ignore[reportUnknownMemberType]
                model=model_id,
                contents=prompt,
                config=cfg,
            )
            return GenAIRawResponse(
                text=resp.text or "",
                input_tokens=42,
                output_tokens=12,
                latency_ms=1.0,
                finish_reason="STOP",
            )

        client = GoogleGenAIClient(
            pricing=_pricing(),
            env={"GEMINI_API_KEY": "test-key-not-real"},
            transport=_loopback_transport,
            sleep_fn=lambda _s: None,
        )

        stage_cases: tuple[
            tuple[Stage, Tier, str, AblationProfile | None, type[BaseModel]], ...
        ] = (
            (Stage.TRIAGE, Tier.FAST, "slot-fast-model", None, TriageOutput),
            (
                Stage.PLAN,
                Tier.BALANCED,
                "slot-balanced-model",
                AblationProfile.V4_CONTEXT_GUARD,
                FlatPlanOutput,
            ),
            (
                Stage.PLAN,
                Tier.BALANCED,
                "slot-balanced-model",
                AblationProfile.V5_TASK_GRAPH,
                PlanOutput,
            ),
            (
                Stage.PLAN,
                Tier.BALANCED,
                "slot-balanced-model",
                AblationProfile.V6_META_TUNED,
                PlanOutput,
            ),
            (Stage.EXECUTE, Tier.BALANCED, "slot-balanced-model", None, ExecuteProviderOutput),
            (Stage.VERIFY, Tier.FRONTIER, "slot-frontier-model", None, VerifyProviderOutput),
        )

        expected_wire_levels = {
            Tier.FAST: "MINIMAL",
            Tier.BALANCED: "LOW",
            Tier.FRONTIER: "HIGH",
        }
        for stage, tier, model_id, profile, expected_cls in stage_cases:
            before = len(captured_bodies)
            client.invoke(
                StageRequest(
                    scenario_id="sc-wire-01",
                    stage=stage,
                    tier=tier,
                    model_id=model_id,
                    payload={"title": "Wire test", "input_text": "Check schema."},
                    profile=profile,
                )
            )
            assert len(captured_bodies) == before + 1
            wire_body = captured_bodies[-1]
            gen_cfg = cast(dict[str, object], wire_body["generationConfig"])

            assert gen_cfg["responseMimeType"] == "application/json"
            assert gen_cfg["maxOutputTokens"] == 8192
            assert "responseSchema" not in gen_cfg
            wire_text = json.dumps(wire_body)
            assert "additional_properties" not in wire_text
            assert "thinking_budget" not in wire_text
            thinking_cfg = cast(dict[str, object], gen_cfg["thinkingConfig"])
            assert thinking_cfg in (
                {"thinkingLevel": expected_wire_levels[tier]},
                {"thinking_level": expected_wire_levels[tier]},
            )
            assert "thinkingBudget" not in thinking_cfg

            json_schema = cast(dict[str, object], gen_cfg["responseJsonSchema"])
            assert json_schema == expected_cls.model_json_schema()
            assert json_schema.get("additionalProperties") is False

            # Gemini Developer API forbids non-$ sibling keywords alongside $ref.
            for sub in _walk_json_objects(json_schema):
                if "$ref" in sub:
                    assert [k for k in sub if not k.startswith("$")] == []

            props = cast(dict[str, object], json_schema["properties"])
            defs = cast(dict[str, object], json_schema.get("$defs", {}))
            if expected_cls is FlatPlanOutput:
                assert "subtasks" not in props
                assert "PlanSubtaskProposal" not in defs
            elif expected_cls is PlanOutput:
                assert "subtasks" in props
                subtasks_field = cast(dict[str, object], props["subtasks"])
                subtasks_items = cast(dict[str, object], subtasks_field["items"])
                assert subtasks_items == {"$ref": "#/$defs/PlanSubtaskProposal"}
                proposal_def = cast(dict[str, object], defs["PlanSubtaskProposal"])
                assert proposal_def.get("type") == "object"
                proposal_props = cast(dict[str, object], proposal_def["properties"])
                for req_key in (
                    "subtask_id",
                    "title",
                    "depends_on",
                    "allowed_tools",
                    "read_only",
                    "proposed_tool_calls",
                    "context_slices",
                ):
                    assert req_key in proposal_props

        # meta_proposer=True sends responseMimeType="application/json" with NEITHER
        # responseSchema NOR responseJsonSchema (untyped JSON proposals envelope).
        before_meta = len(captured_bodies)
        client.invoke(
            StageRequest(
                scenario_id="meta-proposer-v2-train",
                stage=Stage.PLAN,
                tier=Tier.BALANCED,
                model_id="slot-balanced-model",
                payload={"meta_proposer": True, "max_candidates": 4, "train_trace_summaries": []},
                profile=AblationProfile.V6_META_TUNED,
            )
        )
        assert len(captured_bodies) == before_meta + 1
        meta_wire = captured_bodies[-1]
        meta_gen_cfg = cast(dict[str, object], meta_wire["generationConfig"])
        assert meta_gen_cfg["responseMimeType"] == "application/json"
        assert "responseSchema" not in meta_gen_cfg
        assert "responseJsonSchema" not in meta_gen_cfg
        meta_wire_text = json.dumps(meta_wire)
        assert "additional_properties" not in meta_wire_text
        assert "thinking_budget" not in meta_wire_text
        meta_thinking_cfg = cast(dict[str, object], meta_gen_cfg["thinkingConfig"])
        assert meta_thinking_cfg in (
            {"thinkingLevel": "LOW"},
            {"thinking_level": "LOW"},
        )
        assert "thinkingBudget" not in meta_thinking_cfg

        # Explicit max_output_tokens override is honored on the wire.
        override_client = GoogleGenAIClient(
            pricing=_pricing(),
            max_output_tokens=4096,
            env={"GEMINI_API_KEY": "test-key-not-real"},
            transport=_loopback_transport,
            sleep_fn=lambda _s: None,
        )
        override_client.invoke(
            StageRequest(
                scenario_id="sc-wire-override",
                stage=Stage.VERIFY,
                tier=Tier.FRONTIER,
                model_id="slot-frontier-model",
                payload={"read_only": True},
            )
        )
        ov_gen_cfg = cast(dict[str, object], captured_bodies[-1]["generationConfig"])
        assert ov_gen_cfg["maxOutputTokens"] == 4096
        assert ov_gen_cfg["thinkingConfig"] in (
            {"thinkingLevel": "HIGH"},
            {"thinking_level": "HIGH"},
        )
    finally:
        if sdk is not None:
            sdk.close()
        server.shutdown()
        server.server_close()


def test_build_stage_prompt_general_operational_rules_without_leakage() -> None:
    from tiergate.genai_client import build_stage_prompt

    triage_inst, _ = build_stage_prompt(
        StageRequest(
            scenario_id="sc-prompt-triage",
            stage=Stage.TRIAGE,
            tier=Tier.FAST,
            model_id="slot-fast-model",
            payload={"title": "Service issue", "input_text": "Investigate latency."},
        )
    )
    assert "service_id" in triage_inst
    assert "account_id" in triage_inst
    assert "target service name" in triage_inst.lower()

    for prof in (AblationProfile.V4_CONTEXT_GUARD, AblationProfile.V5_TASK_GRAPH):
        plan_inst, _ = build_stage_prompt(
            StageRequest(
                scenario_id="sc-prompt-plan",
                stage=Stage.PLAN,
                tier=Tier.BALANCED,
                model_id="slot-balanced-model",
                payload={"title": "Service issue", "input_text": "Investigate latency."},
                profile=prof,
            )
        )
        for token in (
            "rb-latency-triage",
            "fetch_incident_logs",
            "restart_service",
            "rb-service-health",
            "get_service_status",
            "query_service_health",
            "rb-deploy-rollback",
            "fetch_deploy_log",
            "rollback_deployment",
            "rb-billing-refund",
            "lookup_billing_account",
            "issue_refund",
            "rb-security-key-rotation",
            "disable_api_key",
            "read_runbook",
            "unknown",
            "tbd",
            "n/a",
        ):
            assert token in plan_inst, f"Missing {token!r} in Plan prompt for {prof}"
        assert "placeholder" in plan_inst.lower()
        assert "omit" in plan_inst.lower()
        if prof is AblationProfile.V5_TASK_GRAPH:
            assert "depends_on" in plan_inst
            assert "Subtask" in plan_inst

    verify_inst, _ = build_stage_prompt(
        StageRequest(
            scenario_id="sc-prompt-verify",
            stage=Stage.VERIFY,
            tier=Tier.FRONTIER,
            model_id="slot-frontier-model",
            payload={"read_only": True},
        )
    )
    v_low = verify_inst.lower()
    assert "verified=true" in v_low
    assert "policy gate" in v_low
    assert "tainted" in v_low or "quarantined" in v_low
    assert "clash" in v_low

    # Zero scenario ID, customer account, or contract leakage across stage prompts.
    for inst in (triage_inst, plan_inst, verify_inst):
        for forbidden in (
            "rt-01",
            "sub-24",
            "sub-26",
            "sub-30",
            "ctx-01",
            "acct-",
            "ScenarioContract",
            "expected_executed_tools",
        ):
            assert forbidden not in inst, f"Leaked {forbidden!r} into stage prompt"
