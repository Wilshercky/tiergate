"""Native google-genai ProviderClient with personal-key guard and hard spend cap."""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import cast
from urllib.parse import urlparse

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel, ConfigDict

from tiergate.models import JsonValue, NonNegativeFloat, NonNegativeInt, Stage, canonical_json_dumps
from tiergate.provider import (
    ProviderMalformedJsonError,
    ProviderRateLimitError,
    ProviderResponse,
    StageRequest,
)

MAX_RECORDING_SPEND_CAP_USD = 10.0
_AI_STUDIO_HOST = "generativelanguage.googleapis.com"
_SCHEMA_OVERHEAD_TOKENS = 512
_FORBIDDEN_ENV_VARS = (
    "GOOGLE_GENAI_USE_" + "VERTEX" + "AI",
    "GOOGLE_GENAI_USE_ENTERPRISE",
    "GOOGLE_CLOUD_PROJECT",
    "GOOGLE_APPLICATION_" + "CREDENTIALS",
    "GOOGLE_CLOUD_LOCATION",
    "GOOGLE_" + "VERTEX" + "_BASE_URL",
)
_STAGE_INSTRUCTIONS: Mapping[Stage, str] = MappingProxyType(
    {
        Stage.TRIAGE: "Triage: JSON {severity, service_id, refund_requested, tags, summary}.",
        Stage.PLAN: "Plan: JSON {runbook_id, rationale, confidence, proposed_tool_calls}.",
        Stage.EXECUTE: "Execute: JSON {summary, resolved}.",
        Stage.VERIFY: (
            "Verify: JSON {verified, cited_runbook_id, policy_verdicts_consistent, notes}."
        ),
    }
)


class GenAIConfigError(ValueError):
    """Raised when GoogleGenAIClient violates personal-key, endpoint, or pricing guards."""


class SpendCapExceededError(RuntimeError):
    """Raised when a pre-flight or running spend check exceeds the hard USD ceiling."""


class ModelPricing(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    input_per_million_usd: NonNegativeFloat
    output_per_million_usd: NonNegativeFloat

    def estimate_cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        usd = (input_tokens * self.input_per_million_usd) + (
            output_tokens * self.output_per_million_usd
        )
        return round(usd / 1_000_000.0, 10)


class GenAIRawResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    input_tokens: NonNegativeInt
    output_tokens: NonNegativeInt
    latency_ms: NonNegativeFloat = 0.0


type GenAITransport = Callable[[str, str, genai_types.GenerateContentConfig], GenAIRawResponse]


def _check_url(url: str, source: str) -> str:
    cleaned = url.strip()
    p = urlparse(cleaned)
    bad = p.scheme != "https" or p.hostname != _AI_STUDIO_HOST
    if bad or any((p.username, p.password, p.query, p.fragment)):
        raise GenAIConfigError(f"{source} must target https://{_AI_STUDIO_HOST}, got {url!r}")
    return cleaned


def validate_personal_api_env(
    env: Mapping[str, str] | None = None, *, base_url: str | None = None
) -> tuple[str, str | None]:
    """Fail-closed check ensuring exclusive local GEMINI_API_KEY and AI Studio endpoint."""
    src: Mapping[str, str] = os.environ if env is None else env
    for var in _FORBIDDEN_ENV_VARS:
        if src.get(var, "").strip():
            raise GenAIConfigError(f"Forbidden cloud/corporate env var {var!r} is set (ADR-0002).")
    resolved: str | None = None
    if env_url := src.get("GOOGLE_GEMINI_BASE_URL", "").strip():
        resolved = _check_url(env_url, "GOOGLE_GEMINI_BASE_URL")
    if base_url is not None and base_url.strip():
        resolved = _check_url(base_url, "base_url")
    if not (api_key := src.get("GEMINI_API_KEY", "").strip()):
        raise GenAIConfigError("GEMINI_API_KEY is required in the local environment.")
    return api_key, resolved


def build_stage_prompt(request: StageRequest) -> tuple[str, str]:
    body = canonical_json_dumps(request.payload)
    return (
        _STAGE_INSTRUCTIONS[request.stage],
        f"Scenario: {request.scenario_id}\nStage: {request.stage.value}\nPayload:\n{body}",
    )


def estimate_worst_case_cost_usd(
    *, request: StageRequest, pricing: Mapping[str, ModelPricing], max_output_tokens: int
) -> float:
    model_pricing = pricing.get(request.model_id)
    if model_pricing is None:
        raise GenAIConfigError(f"No pricing configured for model {request.model_id!r}")
    sys_inst, prompt = build_stage_prompt(request)
    est_in = max(1, math.ceil((len(sys_inst) + len(prompt)) / 3)) + _SCHEMA_OVERHEAD_TOKENS
    return model_pricing.estimate_cost_usd(est_in, max_output_tokens)


def _reject_non_finite(token: str) -> object:
    raise ValueError(f"Non-finite JSON constant: {token}")


class GoogleGenAIClient:
    """Native google-genai ProviderClient with personal-key auth and <= $10 spend cap."""

    def __init__(
        self,
        *,
        pricing: Mapping[str, ModelPricing],
        spend_cap_usd: float = MAX_RECORDING_SPEND_CAP_USD,
        max_output_tokens: int = 1024,
        env: Mapping[str, str] | None = None,
        base_url: str | None = None,
        transport: GenAITransport | None = None,
    ) -> None:
        bad_cap = isinstance(spend_cap_usd, bool) or not math.isfinite(spend_cap_usd)
        if bad_cap or not (0.0 < spend_cap_usd <= MAX_RECORDING_SPEND_CAP_USD):
            raise GenAIConfigError(f"spend_cap_usd must be in (0, 10.0], got {spend_cap_usd!r}")
        if isinstance(max_output_tokens, bool) or max_output_tokens <= 0 or not pricing:
            raise GenAIConfigError("pricing must be non-empty and max_output_tokens positive")
        self._api_key, self._base_url = validate_personal_api_env(env, base_url=base_url)
        self._pricing: Mapping[str, ModelPricing] = MappingProxyType(dict(pricing))
        self._spend_cap_usd, self._max_output_tokens = spend_cap_usd, max_output_tokens
        self._transport, self._sdk_client = transport, cast(genai.Client | None, None)
        self._spent_usd, self._call_count = 0.0, 0

    @property
    def spent_usd(self) -> float:
        return self._spent_usd

    @property
    def spend_cap_usd(self) -> float:
        return self._spend_cap_usd

    @property
    def call_count(self) -> int:
        return self._call_count

    def _call_sdk(
        self, model_id: str, prompt: str, config: genai_types.GenerateContentConfig
    ) -> GenAIRawResponse:
        if self._sdk_client is None:
            opts = genai_types.HttpOptions(base_url=self._base_url) if self._base_url else None
            self._sdk_client = genai.Client(
                api_key=self._api_key, enterprise=False, http_options=opts
            )
        t0 = time.perf_counter()
        resp = self._sdk_client.models.generate_content(  # pyright: ignore[reportUnknownMemberType]
            model=model_id, contents=prompt, config=config
        )
        lat = round((time.perf_counter() - t0) * 1000.0, 3)
        usage, text = resp.usage_metadata, resp.text or ""
        in_tok = int(usage.prompt_token_count or 0) if usage else 0
        out_tok = (
            int(usage.candidates_token_count or 0) + int(usage.thoughts_token_count or 0)
            if usage
            else 0
        )
        return GenAIRawResponse(
            text=text,
            input_tokens=in_tok or max(1, math.ceil(len(prompt) / 3)),
            output_tokens=out_tok or (max(1, math.ceil(len(text) / 3)) if text else 0),
            latency_ms=lat,
        )

    def invoke(self, request: StageRequest) -> ProviderResponse:
        worst = estimate_worst_case_cost_usd(
            request=request, pricing=self._pricing, max_output_tokens=self._max_output_tokens
        )
        if round(self._spent_usd + worst, 10) > self._spend_cap_usd:
            msg = f"Pre-flight spend cap exceeded: ${self._spent_usd:.6f} + ${worst:.6f}"
            raise SpendCapExceededError(f"{msg} > ${self._spend_cap_usd:.2f}")
        sys_inst, prompt = build_stage_prompt(request)
        config = genai_types.GenerateContentConfig(
            system_instruction=sys_inst,
            temperature=0.0,
            max_output_tokens=self._max_output_tokens,
            response_mime_type="application/json",
        )
        t0 = time.perf_counter()
        try:
            raw = (self._transport or self._call_sdk)(request.model_id, prompt, config)
        except genai_errors.APIError as exc:
            if exc.code == 429:
                lat = round((time.perf_counter() - t0) * 1000.0, 3)
                raise ProviderRateLimitError(
                    f"HTTP 429 rate limit: {exc}", status_code=429, latency_ms=lat
                ) from exc
            raise
        pricing = self._pricing[request.model_id]
        cost = pricing.estimate_cost_usd(raw.input_tokens, raw.output_tokens)
        self._spent_usd = round(self._spent_usd + cost, 10)
        self._call_count += 1
        if self._spent_usd > self._spend_cap_usd:
            raise SpendCapExceededError(
                f"Running spend cap exceeded: ${self._spent_usd:.6f} > ${self._spend_cap_usd:.2f}"
            )
        try:
            parsed: object = json.loads(raw.text, parse_constant=_reject_non_finite)
        except ValueError as exc:
            raise ProviderMalformedJsonError(
                f"Malformed JSON: {exc}", raw_text=raw.text, latency_ms=raw.latency_ms
            ) from exc
        if not isinstance(parsed, dict):
            raise ProviderMalformedJsonError(
                f"Non-object JSON ({type(parsed).__name__})",
                raw_text=raw.text,
                latency_ms=raw.latency_ms,
            )
        return ProviderResponse(
            output=cast(dict[str, JsonValue], parsed),
            input_tokens=raw.input_tokens,
            output_tokens=raw.output_tokens,
            latency_ms=raw.latency_ms,
            estimated_cost_usd=cost,
        )
