"""Offline Cassette ledger and deterministic Replay client."""

from collections import deque

from pydantic import BaseModel, ConfigDict

from tiergate.models import NonEmptyStr, Stage, Tier
from tiergate.provider import ProviderResponse, StageRequest

type CassetteKey = tuple[str, Stage, Tier, str]


class CassetteReplayError(LookupError):
    """Base error raised when Cassette Replay cannot satisfy a StageRequest."""


class CassetteMissError(CassetteReplayError):
    """Raised when no Cassette entry exists for a StageRequest."""


class CassetteExhaustedError(CassetteReplayError):
    """Raised when all Cassette entries for a StageRequest have been consumed."""


class CassetteEntry(BaseModel):
    """One recorded provider response keyed by Scenario, Stage, Tier, and model."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario_id: NonEmptyStr
    stage: Stage
    tier: Tier
    model_id: NonEmptyStr
    response: ProviderResponse


class Cassette(BaseModel):
    """JSON-serializable recorded provider response ledger for offline Replay."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    cassette_id: NonEmptyStr
    entries: tuple[CassetteEntry, ...] = ()


class CassetteReplayClient:
    """Deterministic offline ProviderClient backed by a Cassette ledger."""

    def __init__(self, cassette: Cassette) -> None:
        self._cassette_id = cassette.cassette_id
        self._queues: dict[CassetteKey, deque[ProviderResponse]] = {}
        for entry in cassette.entries:
            key: CassetteKey = (entry.scenario_id, entry.stage, entry.tier, entry.model_id)
            self._queues.setdefault(key, deque()).append(entry.response)

    def invoke(self, request: StageRequest) -> ProviderResponse:
        """Return the next recorded ProviderResponse for the given StageRequest."""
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
        return queue.popleft()
