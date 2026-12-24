"""Narrow ProviderClient protocol and request/response boundary models."""

from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

from tiergate.models import (
    JsonValue,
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
    payload: dict[str, JsonValue]


class ProviderResponse(BaseModel):
    """Typed provider response returned for a single Stage invocation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    output: dict[str, JsonValue]
    input_tokens: NonNegativeInt
    output_tokens: NonNegativeInt
    latency_ms: NonNegativeFloat
    estimated_cost_usd: NonNegativeFloat = 0.0
    tool_calls: tuple[ToolCall, ...] = ()


@runtime_checkable
class ProviderClient(Protocol):
    """Narrow provider boundary separating core routing from model transports."""

    def invoke(self, request: StageRequest) -> ProviderResponse: ...
