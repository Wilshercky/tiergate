"""Optional framework adapters isolated from core tiergate (ADR-0001)."""

from tiergate.adapters.adk import (
    AdkCallbackError,
    AdkContextGuardConfig,
    AdkOverflowResponse,
    AdkRunSummary,
    AdkSchemaValidationError,
    AdkTelemetryError,
    ContextGuardResult,
    TiergateAdkPlugin,
    VerifySummary,
    after_model_callback,
    after_tool_callback,
    before_tool_callback,
)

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
