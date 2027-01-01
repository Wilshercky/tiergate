"""Streamable HTTP MCP proxy guard primitives (ADR-0010, Slice 1)."""

from .headers import FORBIDDEN_HEADERS, HeaderRedactor, UpstreamAuthConfig, build_upstream_headers
from .sessions import (
    DEFAULT_MAX_SESSIONS,
    DEFAULT_SESSION_TTL_SECONDS,
    SessionCapacityError,
    SessionRecord,
    SessionStore,
)
from .ssrf import (
    ResolverFn,
    SsrfError,
    UpstreamTarget,
    build_ssrf_guarded_client,
    classify_and_validate_ip,
    resolve_and_pin_host,
    validate_upstream_url,
)
from .wire import (
    BATCH_REMOVAL_PROTOCOL_VERSION,
    MAX_BODY_BYTES,
    WireGuardConfig,
    WireGuardError,
    build_jsonrpc_error,
    check_body_size,
    parse_and_validate_jsonrpc_body,
    validate_host_header,
    validate_listen_config,
    validate_origin_header,
    validate_post_content_type,
)

__all__ = [
    "BATCH_REMOVAL_PROTOCOL_VERSION",
    "DEFAULT_MAX_SESSIONS",
    "DEFAULT_SESSION_TTL_SECONDS",
    "FORBIDDEN_HEADERS",
    "MAX_BODY_BYTES",
    "HeaderRedactor",
    "ResolverFn",
    "SessionCapacityError",
    "SessionRecord",
    "SessionStore",
    "SsrfError",
    "UpstreamAuthConfig",
    "UpstreamTarget",
    "WireGuardConfig",
    "WireGuardError",
    "build_jsonrpc_error",
    "build_ssrf_guarded_client",
    "build_upstream_headers",
    "check_body_size",
    "classify_and_validate_ip",
    "parse_and_validate_jsonrpc_body",
    "resolve_and_pin_host",
    "validate_host_header",
    "validate_listen_config",
    "validate_origin_header",
    "validate_post_content_type",
    "validate_upstream_url",
]
