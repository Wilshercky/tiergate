"""Optional Google ADK subpackage preserving v0.1.x public exports (ADR-0001, ADR-0003)."""

from tiergate.adapters.adk.context_guard import AdkContextGuardConfig, AdkOverflowResponse
from tiergate.adapters.adk.plugin import (
    TiergateAdkPlugin,
    after_model_callback,
    after_tool_callback,
    before_tool_callback,
)
from tiergate.adapters.adk.telemetry import (
    AdkCallbackError,
    AdkRunSummary,
    AdkSchemaValidationError,
    AdkTelemetryError,
    VerifySummary,
)
from tiergate.context.models import ContextGuardResult

__all__ = [
    "AdkCallbackError",
    "AdkContextGuardConfig",
    "AdkOverflowResponse",
    "AdkRunSummary",
    "AdkSchemaValidationError",
    "AdkTelemetryError",
    "ContextGuardResult",
    "TiergateAdkPlugin",
    "VerifySummary",
    "after_model_callback",
    "after_tool_callback",
    "before_tool_callback",
]
