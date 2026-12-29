"""In-process MCP server and client Policy Gate backed by ToolGuard (ADR-0007/0008)."""

from tiergate.adapters.mcp.gate import (
    McpCallToolResult,
    McpTextContent,
    TiergateMcpGate,
    build_mcp_elicitation_handler,
)

__all__ = [
    "McpCallToolResult",
    "McpTextContent",
    "TiergateMcpGate",
    "build_mcp_elicitation_handler",
]
