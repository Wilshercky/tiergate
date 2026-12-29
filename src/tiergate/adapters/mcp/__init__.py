"""In-process MCP server and client Policy Gate backed by ToolGuard (ADR-0007/0008)."""

from tiergate.adapters.mcp.gate import McpCallToolResult as McpCallToolResult
from tiergate.adapters.mcp.gate import McpTextContent as McpTextContent
from tiergate.adapters.mcp.gate import TiergateMcpGate as TiergateMcpGate
from tiergate.adapters.mcp.gate import (
    build_mcp_elicitation_handler as build_mcp_elicitation_handler,
)
