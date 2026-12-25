"""Narrow ProviderClient protocol and request/response boundary models."""

from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

from tiergate.models import (
    AblationProfile,
    FrozenJsonObject,
    NonEmptyStr,
    NonNegativeFloat,
    NonNegativeInt,
    Stage,
    Tier,
    ToolCall,
)


class StageRequest(BaseModel):
    """Typed provider request emitted for a single Stage invocation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario_id: NonEmptyStr
    stage: Stage
    tier: Tier
    model_id: NonEmptyStr
    payload: FrozenJsonObject
    profile: AblationProfile | None = None


class ProviderResponse(BaseModel):
    """Typed provider response returned for a single Stage invocation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    output: FrozenJsonObject
    input_tokens: NonNegativeInt
    output_tokens: NonNegativeInt
    latency_ms: NonNegativeFloat
    estimated_cost_usd: NonNegativeFloat
    tool_calls: tuple[ToolCall, ...] = ()


class ProviderFaultError(RuntimeError):
    """Base error raised for transient or malformed provider responses."""

    def __init__(self, message: str, *, latency_ms: float = 0.0) -> None:
        super().__init__(message)
        self.latency_ms = latency_ms


class ProviderRateLimitError(ProviderFaultError):
    """Raised on transient HTTP 429 provider rate-limit responses."""

    def __init__(
        self,
        message: str = "HTTP 429 rate limit exceeded",
        *,
        status_code: int = 429,
        latency_ms: float = 0.0,
    ) -> None:
        super().__init__(message, latency_ms=latency_ms)
        self.status_code = status_code


class ProviderMalformedJsonError(ProviderFaultError):
    """Raised when a provider returns unparseable or malformed JSON."""

    def __init__(
        self,
        message: str = "Malformed JSON response",
        *,
        raw_text: str = "",
        latency_ms: float = 0.0,
        retryable: bool = True,
    ) -> None:
        super().__init__(message, latency_ms=latency_ms)
        self.raw_text = raw_text
        self.retryable = retryable


@runtime_checkable
class ProviderClient(Protocol):
    """Narrow provider boundary separating core routing from model transports."""

    def invoke(self, request: StageRequest) -> ProviderResponse: ...
