"""Offline Cassette ledger and deterministic Replay client."""

from collections import deque
from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, model_validator

from tiergate.models import NonEmptyStr, NonNegativeFloat, Stage, Tier
from tiergate.provider import (
    ProviderMalformedJsonError,
    ProviderRateLimitError,
    ProviderResponse,
    StageRequest,
)

type CassetteKey = tuple[str, Stage, Tier, str]


class CassetteReplayError(LookupError):
    """Base error raised when Cassette Replay cannot satisfy a StageRequest."""


class CassetteMissError(CassetteReplayError):
    """Raised when no Cassette entry exists for a StageRequest."""


class CassetteExhaustedError(CassetteReplayError):
    """Raised when all Cassette entries for a StageRequest have been consumed."""


class FaultKind(StrEnum):
    """Scripted offline provider fault kind replayed from a Cassette."""

    HTTP_429 = "http_429"
    MALFORMED_JSON = "malformed_json"


class CassetteFault(BaseModel):
    """Scripted transient or malformed fault replayed deterministically offline."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: FaultKind
    message: NonEmptyStr = "Injected offline cassette fault"
    raw_text: str = ""
    latency_ms: NonNegativeFloat = 0.0


class CassetteEntry(BaseModel):
    """One recorded provider response or scripted fault keyed by Scenario, Stage, Tier, model."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario_id: NonEmptyStr
    stage: Stage
    tier: Tier
    model_id: NonEmptyStr
    response: ProviderResponse | None = None
    fault: CassetteFault | None = None

    @model_validator(mode="after")
    def _require_exactly_one_payload(self) -> Self:
        if (self.response is None) == (self.fault is None):
            raise ValueError("CassetteEntry must specify exactly one of 'response' or 'fault'")
        return self


class Cassette(BaseModel):
    """JSON-serializable recorded provider response ledger for offline Replay."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    cassette_id: NonEmptyStr
    entries: tuple[CassetteEntry, ...] = ()


class CassetteReplayClient:
    """Deterministic offline ProviderClient backed by a Cassette ledger."""

    def __init__(self, cassette: Cassette) -> None:
        self._cassette_id = cassette.cassette_id
        self._queues: dict[CassetteKey, deque[ProviderResponse | CassetteFault]] = {}
        for entry in cassette.entries:
            key: CassetteKey = (entry.scenario_id, entry.stage, entry.tier, entry.model_id)
            if entry.response is not None:
                item: ProviderResponse | CassetteFault = entry.response
            elif entry.fault is not None:
                item = entry.fault
            else:
                raise ValueError("CassetteEntry missing both response and fault")
            self._queues.setdefault(key, deque()).append(item)

    def invoke(self, request: StageRequest) -> ProviderResponse:
        """Return the next recorded ProviderResponse or raise a scripted CassetteFault."""
        key: CassetteKey = (request.scenario_id, request.stage, request.tier, request.model_id)
        queue = self._queues.get(key)
        if queue is None or not queue:
            target = (
                f"scenario={request.scenario_id!r}, stage={request.stage.value!r}, "
                f"tier={request.tier.value!r}, model_id={request.model_id!r}"
            )
            if queue is None:
                raise CassetteMissError(f"Cassette {self._cassette_id!r} has no entry for {target}")
            raise CassetteExhaustedError(
                f"Cassette {self._cassette_id!r} entries exhausted for {target}"
            )
        item = queue.popleft()
        if isinstance(item, CassetteFault):
            if item.kind is FaultKind.HTTP_429:
                raise ProviderRateLimitError(item.message, latency_ms=item.latency_ms)
            raise ProviderMalformedJsonError(
                item.message,
                raw_text=item.raw_text,
                latency_ms=item.latency_ms,
            )
        return item
