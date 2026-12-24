"""Offline Cassette ledger and deterministic Replay client."""

import hashlib
from collections import deque
from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, StringConstraints, model_validator

from tiergate.models import (
    JsonValue,
    NonEmptyStr,
    NonNegativeFloat,
    Stage,
    Tier,
    canonical_json_dumps,
)
from tiergate.provider import (
    ProviderMalformedJsonError,
    ProviderRateLimitError,
    ProviderResponse,
    StageRequest,
)

type CassetteKey = tuple[str, Stage, Tier, str]
type HashedCassetteKey = tuple[str, Stage, Tier, str, str]
Sha256Hex = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


def compute_payload_hash(payload: Mapping[str, JsonValue]) -> str:
    """Return the canonical SHA-256 hex digest of a StageRequest payload."""
    return hashlib.sha256(canonical_json_dumps(payload).encode("utf-8")).hexdigest()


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
    payload_hash: Sha256Hex | None = None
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
    source: NonEmptyStr | None = None
    entries: tuple[CassetteEntry, ...] = ()


def load_cassette(path: Path) -> Cassette:
    """Load and strictly validate an immutable Cassette ledger from a JSON file."""
    return Cassette.model_validate_json(path.read_text(encoding="utf-8"))


class CassetteReplayClient:
    """Deterministic offline ProviderClient backed by a Cassette ledger."""

    def __init__(self, cassette: Cassette) -> None:
        self._cassette_id = cassette.cassette_id
        self._hashed_queues: dict[HashedCassetteKey, deque[ProviderResponse | CassetteFault]] = {}
        self._hashed_base_keys: set[CassetteKey] = set()
        self._legacy_queues: dict[CassetteKey, deque[ProviderResponse | CassetteFault]] = {}
        for entry in cassette.entries:
            base_key: CassetteKey = (entry.scenario_id, entry.stage, entry.tier, entry.model_id)
            if entry.response is not None:
                item: ProviderResponse | CassetteFault = entry.response
            elif entry.fault is not None:
                item = entry.fault
            else:
                raise ValueError("CassetteEntry missing both response and fault")
            if entry.payload_hash is not None:
                self._hashed_base_keys.add(base_key)
                hashed_key: HashedCassetteKey = (*base_key, entry.payload_hash)
                self._hashed_queues.setdefault(hashed_key, deque()).append(item)
            else:
                self._legacy_queues.setdefault(base_key, deque()).append(item)

    def invoke(self, request: StageRequest) -> ProviderResponse:
        """Return the next recorded ProviderResponse or raise a scripted CassetteFault."""
        base_key: CassetteKey = (
            request.scenario_id,
            request.stage,
            request.tier,
            request.model_id,
        )
        req_hash = compute_payload_hash(request.payload)
        hashed_key: HashedCassetteKey = (*base_key, req_hash)
        if hashed_key in self._hashed_queues:
            queue = self._hashed_queues[hashed_key]
        elif base_key in self._hashed_base_keys:
            raise CassetteMissError(
                f"Cassette {self._cassette_id!r} payload_hash mismatch for "
                f"scenario={request.scenario_id!r}, stage={request.stage.value!r}, "
                f"tier={request.tier.value!r}, model_id={request.model_id!r}, "
                f"payload_hash={req_hash!r}"
            )
        else:
            queue = self._legacy_queues.get(base_key)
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
