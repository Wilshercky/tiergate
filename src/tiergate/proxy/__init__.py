"""Zero-code local Stdio MCP Proxy backed by TiergateMcpGate (ADR-0008, Spec §4)."""

from tiergate.proxy.stdio import (
    MCP_INSTALL_ERROR,
    SCRUBBED_ENV_KEYS_POSIX,
    SCRUBBED_ENV_KEYS_WINDOWS,
    StdioProxyConfig,
    build_child_env,
    run_stdio_proxy,
    run_stdio_proxy_sync,
    validate_upstream_argv,
)

__all__ = [
    "MCP_INSTALL_ERROR",
    "SCRUBBED_ENV_KEYS_POSIX",
    "SCRUBBED_ENV_KEYS_WINDOWS",
    "StdioProxyConfig",
    "build_child_env",
    "run_stdio_proxy",
    "run_stdio_proxy_sync",
    "validate_upstream_argv",
]
