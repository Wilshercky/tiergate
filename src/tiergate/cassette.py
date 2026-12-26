"""Offline Cassette ledger and deterministic Replay client."""

import hashlib
from collections import deque
from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, StrictBool, StringConstraints, model_validator

from tiergate import models as m
from tiergate import provider as pr

type CassetteKey = tuple[str, m.Stage, m.Tier, str]
type HashedCassetteKey = tuple[str, m.Stage, m.Tier, str, str, str | None]
type _EntryItem = pr.ProviderResponse | CassetteFault
Sha256Hex = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


def cassette_entry_profile(request: pr.StageRequest) -> str | None:
    """Return 'v5-task-graph' for v5/v6 Plan requests (distinct live schema/prompt), else None."""
    tg = request.profile in {m.AblationProfile.V5_TASK_GRAPH, m.AblationProfile.V6_META_TUNED}
    return m.AblationProfile.V5_TASK_GRAPH.value if request.stage is m.Stage.PLAN and tg else None


def compute_payload_hash(payload: Mapping[str, m.JsonValue]) -> str:
    """Return the canonical SHA-256 hex digest of a StageRequest payload."""
    return hashlib.sha256(m.canonical_json_dumps(payload).encode("utf-8")).hexdigest()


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
    model_config = ConfigDict(frozen=True, extra="forbid")
    kind: FaultKind
    message: m.NonEmptyStr = "Injected offline cassette fault"
    raw_text: str = ""
    latency_ms: m.NonNegativeFloat = 0.0
    retryable: StrictBool | None = None


class CassetteEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    scenario_id: m.NonEmptyStr
    stage: m.Stage
    tier: m.Tier
    model_id: m.NonEmptyStr
    payload_hash: Sha256Hex | None = None
    profile: m.NonEmptyStr | None = None
    provenance: m.NonEmptyStr | None = None
    response: pr.ProviderResponse | None = None
    fault: CassetteFault | None = None

    @model_validator(mode="after")
    def _require_exactly_one_payload(self) -> Self:
        if (self.response is None) == (self.fault is None):
            raise ValueError("CassetteEntry must specify exactly one of 'response' or 'fault'")
        return self


class Cassette(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    cassette_id: m.NonEmptyStr
    source: m.NonEmptyStr | None = None
    entries: tuple[CassetteEntry, ...] = ()


def load_cassette(path: Path) -> Cassette:
    """Load and strictly validate an immutable Cassette ledger from a JSON file."""
    return Cassette.model_validate_json(path.read_text(encoding="utf-8"))


class CassetteReplayClient:
    """Deterministic offline ProviderClient backed by a Cassette ledger."""

    def __init__(self, cassette: Cassette) -> None:
        self._cid = cassette.cassette_id
        self._hashed: dict[HashedCassetteKey, deque[_EntryItem]] = {}
        self._hashed_bases: set[CassetteKey] = set()
        self._profiled_bases: set[tuple[CassetteKey, str]] = set()
        self._legacy: dict[CassetteKey, deque[_EntryItem]] = {}
        for e in cassette.entries:
            base: CassetteKey = (e.scenario_id, e.stage, e.tier, e.model_id)
            item: _EntryItem = e.response or e.fault  # type: ignore[assignment]
            if e.payload_hash is not None:
                self._hashed_bases.add(base)
                if e.profile is not None:
                    self._profiled_bases.add((base, e.profile))
                self._hashed.setdefault((*base, e.payload_hash, e.profile), deque()).append(item)
            else:
                self._legacy.setdefault(base, deque()).append(item)

    def invoke(self, request: pr.StageRequest) -> pr.ProviderResponse:
        sc, st, tr, md = request.scenario_id, request.stage, request.tier, request.model_id
        base: CassetteKey = (sc, st, tr, md)
        target = f"scenario={sc!r}, stage={st.value!r}, tier={tr.value!r}, model_id={md!r}"
        req_hash, prof = compute_payload_hash(request.payload), cassette_entry_profile(request)
        has_prof = prof is not None and (base, prof) in self._profiled_bases
        key: HashedCassetteKey = (*base, req_hash, prof) if has_prof else (*base, req_hash, None)
        if key in self._hashed:
            queue = self._hashed[key]
        elif base in self._hashed_bases:
            raise CassetteMissError(f"Cassette {self._cid!r} payload_hash mismatch for {target}")
        else:
            queue = self._legacy.get(base)
        if queue is None:
            raise CassetteMissError(f"Cassette {self._cid!r} has no entry for {target}")
        if not queue:
            raise CassetteExhaustedError(f"Cassette {self._cid!r} entries exhausted for {target}")
        item = queue.popleft()
        if isinstance(item, CassetteFault):
            if item.kind is FaultKind.HTTP_429:
                raise pr.ProviderRateLimitError(item.message, latency_ms=item.latency_ms)
            retry = True if item.retryable is None else item.retryable
            raise pr.ProviderMalformedJsonError(
                item.message, raw_text=item.raw_text, latency_ms=item.latency_ms, retryable=retry
            )
        return item
