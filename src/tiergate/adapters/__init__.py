"""Optional framework adapters isolated from core tiergate (ADR-0001).

When wiring ``TiergateAdkPlugin`` into real ``google-adk``, register the native
``BasePlugin`` wrapper via ``App(plugins=[plugin.as_google_adk_plugin()])``.
"""

from tiergate.adapters.adk import (
    AdkCallbackError,
    AdkContextGuardConfig,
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
