"""tiergate: Multi-stage LLM routing, policy gating, and deterministic evaluation workbench."""

from tiergate.cassette import (
    Cassette,
    CassetteEntry,
    CassetteExhaustedError,
    CassetteMissError,
    CassetteReplayClient,
    CassetteReplayError,
)
from tiergate.harness import Harness
from tiergate.models import (
    HarnessResult,
    JsonValue,
    PolicyGateVerdict,
    RunTrace,
    Scenario,
    Stage,
    StageTrace,
    Tier,
    TierModelMap,
    ToolCall,
    TriageOutput,
    TriageSeverity,
)
from tiergate.provider import ProviderClient, ProviderResponse, StageRequest

__version__ = "0.1.0.dev0"

__all__ = [
    "Cassette",
    "CassetteEntry",
    "CassetteExhaustedError",
    "CassetteMissError",
    "CassetteReplayClient",
    "CassetteReplayError",
    "Harness",
    "HarnessResult",
    "JsonValue",
    "PolicyGateVerdict",
    "ProviderClient",
    "ProviderResponse",
    "RunTrace",
    "Scenario",
    "Stage",
    "StageRequest",
    "StageTrace",
    "Tier",
    "TierModelMap",
    "ToolCall",
    "TriageOutput",
    "TriageSeverity",
    "__version__",
]
