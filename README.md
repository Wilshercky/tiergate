# tiergate

Clean-room multi-`Stage` LLM routing, fail-closed `Policy Gate`, declarative `Policy Document` loader, standalone `Tool Guard`, zero-code `Policy CLI` (`init`, `validate`, `simulate`, `test`, `coverage`, `mcp-proxy`, `mcp-http-proxy`), local `Stdio MCP Proxy`, Streamable HTTP MCP proxy, opt-in handshake-era and `2026-07-28` SEP-2322 `Continuation Elicitation`, opt-in MCP Resources and Prompts policies, opt-in client-boundary `Response Quarantine`, in-process `TiergateMcpGate`, user-defined `Tool Policy`, `Context Guard`, unified `Audit Event` sinks, HITL confirmation TTL & redacted read-back, opt-in ADK model-tier routing, deterministic sequential `Task Graph`, and offline `Meta-Harness` evaluation workbench (`v0.8.0`) for proving measurable reliability, safety, latency, and cost improvements across model `Tier` slots.

![tiergate Billing Ops Policy Gate, HITL, and quarantine demo](https://raw.githubusercontent.com/Wilshercky/tiergate/main/docs/assets/tiergate-hero-demo.svg)

## Using TierGate as a Google ADK Plugin

Drop `TiergateAdkPlugin` into any Google ADK `App` to enforce a closed-world `Tool Policy`, fail-closed `Policy Gate` verdicts, interactive `user_content` quarantine, opt-in `Context Guard` tool-output quarantine (`enable_context_guard=True` or `enable_tool_output_quarantine=True`, default `False`, with runtime-gated `ChainedToolResult` propagation), opt-in server-bound native ADK HITL confirmation with TTL & canonical secret-redacted read-back, unified `Audit Event` JSONL/OpenTelemetry pipelines, opt-in `before_model_callback` model-tier routing, and per-invocation `Run Trace` telemetry with zero ADK session-state writes.

Install from a local source checkout (recommended for reviewing `v0.8.0` prior to release tagging) or from PyPI (`v0.8.0` publishes to PyPI on release; atomic optional extras `yaml`, `mcp`, `http`, and `adk` stay outside core dependencies and core `uv.lock`):

```bash
# Local source checkout / repo contributors (keeps tracked uv.lock free of google-adk, mcp, and opentelemetry)
uv sync --frozen --dev
uv pip install -e ".[yaml]"  # Optional: YAML Policy Document support (PyYAML>=6.0)
uv pip install -e ".[mcp]"   # Optional: MCP SDK types & server/client support (mcp>=1.0)
uv pip install -e ".[http]"  # Optional: Streamable HTTP proxy stack (starlette/uvicorn/httpx)
uv pip install -e ".[adk]"   # Optional: Google ADK plugin support (google-adk>=1.14.0)

# Install from PyPI (atomic extras only; core JSON Policy Document + ToolGuard need zero extras)
pip install tiergate
pip install "tiergate[yaml]"
pip install "tiergate[mcp]"
pip install "tiergate[http]"
pip install "tiergate[adk]"
```

> **Core-only frozen `uv.lock` (`ADR-0001` / `ADR-0005` / `ADR-0006` / `ADR-0007` / `ADR-0008` / `ADR-0009`)**: Tracked `uv.lock` intentionally locks core dependencies only (`46` packages, `0` `google-adk`, `0` `mcp`, `0` `opentelemetry*` entries; `pyyaml` enters solely as a transitive `dev` dependency of `pre-commit`). Contributors should use `UV_PYTHON=3.12 uv sync --frozen` or `UV_PYTHON=3.12 make sync` rather than regenerating `uv.lock`.

Wire a custom `Tool Policy` and `TiergateAdkPlugin` into any Google ADK `App` via `.as_google_adk_plugin(chain_after_tool_result=True)` (returns a native `google.adk.plugins.BasePlugin` instance; pass `policy=None` to keep strict built-in Runbook Triage mode):

```python
from decimal import Decimal

from google.adk.agents import LlmAgent
from google.adk.apps import App

from tiergate.adapters.adk import DEFAULT_TIER_MODELS, TiergateAdkPlugin
from tiergate.policies import ToolPolicy


def lookup_invoice(invoice_id: str) -> dict[str, str]:
    """Return read-only billing metadata for one invoice."""
    return {"invoice_id": invoice_id, "status": "paid"}


def issue_account_credit(
    account_id: str,
    amount_usd: Decimal,
    reason: str,
) -> dict[str, str]:
    """Credit a customer billing account (requires human approval)."""
    return {"account_id": account_id, "amount_usd": str(amount_usd), "reason": reason}


def delete_customer_record(account_id: str) -> dict[str, str]:
    """Permanently purge a customer billing record (explicitly denied)."""
    return {"account_id": account_id, "status": "deleted"}


policy = ToolPolicy.from_functions(
    allow=[lookup_invoice],
    require_approval=[issue_account_credit],
    deny=[delete_customer_record],
)
tiergate_plugin = TiergateAdkPlugin(
    policy=policy,
    enable_context_guard=True,  # Opt-in (default False): flag/escape/frame poisoned outputs + P0-P4
    enable_hitl_confirmation=True,  # Opt-in (default False): server-bound native ADK HITL
)

agent = LlmAgent(
    name="billing_ops_agent",
    model=DEFAULT_TIER_MODELS.balanced,  # Substitute a public Gemini model ID for live runs
    tools=[lookup_invoice, issue_account_credit, delete_customer_record],
)
app = App(
    name="tiergate_adk_app",
    root_agent=agent,
    plugins=[tiergate_plugin.as_google_adk_plugin(chain_after_tool_result=True)],
)
```

Try the self-contained offline deterministic quickstarts (zero API keys, zero network calls, zero stderr; core-only Python 3.12 needs zero optional extras, and when `google-adk` is installed the ADK quickstarts also run native `App`/`InMemoryRunner` verification):

```bash
# v0.7.0 Policy Scaffolder (init) + validate + Declarative Policy Test (test) + MCP Resources/Prompts + 2026-07-28 Continuation Elicitation
uv run --frozen python examples/v070_onboarding_mcp_quickstart.py

# v0.6.0 zero-code Policy CLI (validate/simulate) + Stdio MCP Proxy + Response Quarantine + 0o600 JSONL audit
uv run --frozen python examples/mcp_proxy_quickstart.py

# v0.5.0 declarative JSON/YAML Policy Document + standalone ToolGuard + ApprovalRequest TTL + JsonlAuditSink
uv run --frozen python examples/policy_guard_quickstart.py

# v0.5.0 in-process TiergateMcpGate server & client wrapping + list_tools() filtering + redacted CallToolResult
uv run --frozen python examples/mcp_gate_quickstart.py

# v0.4.0 booking/dispute HITL TTL, redacted read-back, JSONL + OTel AuditEvent & model-tier routing
uv run --frozen python examples/adk_hitl_audit_quickstart.py

# v0.3.0 custom Tool Policy, predicate threshold, ChainedToolResult & server-bound HITL
uv run --frozen python examples/adk_custom_policy_quickstart.py

# Built-in Runbook Triage mode (policy=None backwards-compatible quickstart)
uv run --frozen python examples/adk_plugin_quickstart.py
```

## Zero-Code `Policy CLI`, `Stdio MCP Proxy` & Desktop MCP Client Configs (`v0.8.0`)

Scaffold fail-closed `Policy Document`s from offline JSON tool exports or live local stdio MCP servers (`tiergate init`), validate `schema_version: 1` policies (`tiergate validate`), run multi-surface CI regression suites across tools, resources, and prompts (`tiergate test`), simulate single tool calls with separated readback (`tiergate simulate`), and wrap any local stdio MCP server without writing Python glue code (`ADR-0008`, `ADR-0009`). Exit codes are deterministic: `validate`/`simulate`/`mcp-proxy` use `0` allow/valid/clean shutdown, `2` usage/policy/runtime error or unexpected child crash, `3` deny, `4` approval required; `test` uses `0` all pass, `1` assertion failure, `2` usage/policy/cases/I/O error; `coverage` uses `0` report generated (or `--strict` clean), `1` `--strict` unmapped/stale/drift finding, `2` usage/policy/JSON/live-startup/I/O error; `init` uses `0` valid policy emitted, `2` error.

```bash
# 1. Scaffold a fail-closed Policy Document offline (or live via -- <cmd> [args...] with tiergate[mcp])
#    Closed-world JSON Schema allowlist degrades unsupported keywords (e.g. format, const, $ref) to deny.
tiergate init --from-tools-json examples/v070_tools_export.json --default-verdict deny \
  --include-resources --include-prompts --output ./policy.json

# 2. Validate a declarative Policy Document (tools + optional resources and prompts; YAML via tiergate[yaml])
tiergate validate --policy examples/v070_policy.json --json

# 3. Run Declarative Policy Test cases across tool, resource, and prompt surfaces (exits 0/1/2)
tiergate test --policy examples/v070_policy.json --cases examples/v070_policy_tests.json --json

# 4. Audit tool/surface mapping, arg-name drift, unsupported JSON Schema keywords, and per-tool
#    schema_sha256 drift of inputSchema only (tool-level description, annotations, and outputSchema
#    are not hashed; pass --no-schema-hashes to tiergate init to omit hashes; offline or live via
#    -- <cmd> [args...] with tiergate[mcp]; legacy rules without schema_sha256 omit hash checks;
#    resource templates and prompt args are not compared; raw-array JSON omits surfaces)
tiergate coverage --policy ./policy.json --from-tools-json examples/v070_tools_export.json --strict --json

# 5. Simulate one tool call and inspect separated readback + call_sha256 (exits 0/3/4)
tiergate simulate --policy examples/mcp_proxy_policy.json --tool issue_refund \
  --args '{"order_id":"ORD-1042","amount_usd":250.0,"reason":"Customer requested refund"}' --json

# 6. Wrap any local stdio MCP server with fail-closed policy, opt-in Elicitation, Response Quarantine, and 0o600 JSONL audit
# Note: examples/v070_policy.json and examples/mcp_proxy_policy.json declare quickstart demo tools.
# Because tiergate fails closed, wrapping any other upstream MCP server requires declaring that
# server's actual tool names (and optional resources/prompts) in your policy file.
pip install "tiergate[mcp]"
tiergate mcp-proxy \
  --policy /path/to/filesystem-policy.json \
  --enable-elicitation \
  --quarantine-responses \
  --audit-jsonl ./tiergate-audit.jsonl \
  -- npx -y @modelcontextprotocol/server-filesystem /path/to/workspace

# 7. Proxy a remote Streamable HTTP MCP server with live paginated schema_sha256 pinning (ADR-0010)
pip install "tiergate[http]"
tiergate mcp-http-proxy \
  --policy /path/to/http-policy.json \
  --upstream https://mcp.example.com/mcp \
  --upstream-bearer-env MCP_UPSTREAM_TOKEN \
  --audit-log ./tiergate-http-audit.jsonl \
  --verify-timeout 10.0
```

When a policy includes per-tool `schema_sha256` digests, `tiergate mcp-proxy` enforces them at runtime by default (filtering drifted, duplicate, or unhashable pinned tools from `tools/list` and re-verifying across all pages before every pinned `tools/call`, including `2026-07-28` continuation calls; handshake-era `<= 2025-11-25` `--enable-elicitation` approvals also re-verify pinned `schema_sha256` after human approval before upstream execution, recording `schema_violation` in audit and a `schema_sha256 failed` diagnostic on stderr and returning `approval_rejected` to the client on drift; `verify_before_call` bounds paginated `tools/list` with a fail-closed `10.0s` `upstream_timeout`); pass `--no-enforce-schema-hashes` to opt out.

Key `Policy CLI` and `Stdio MCP Proxy` guarantees:

- **Fail-closed `Policy Scaffolder` (`tiergate init`) and `Declarative Policy Test` (`tiergate test`)**: `tiergate init` accepts either `--from-tools-json <path>` or live stdio `-- <cmd> [args...]` (`argv`-only, `--default-verdict deny|require_approval` defaulting to `deny` and never `allow`, `--format json|yaml`, `--output`, `--force`, opt-in `--include-resources` and `--include-prompts`, plus `--scrub-env` / `--env-allowlist` on live inspection, and records canonical per-tool `schema_sha256` digests of `inputSchema` only by default including on degraded-deny rules unless `--no-schema-hashes` is passed; unhashable schemas degrade individually to `deny` without a hash, and array order such as `required` plus `100` vs `100.0` count as fail-closed drift). It enforces a strict closed-world JSON Schema keyword allowlist, maps optional non-nullable properties to `required: false` (without widening to `nullable: true`), degrades unmapped keywords, over-deep `> 16`-level tool schemas, or dry-run loader rejections individually to `verdict: "deny"` with `args: {}` and a `stderr` warning, and emits anchor-free YAML/JSON guaranteed to pass `tiergate validate`. `tiergate test --policy <path> --cases <path> [--json]` executes `schema_version: 1` declarative cases across `surface: "tool" | "resource" | "prompt"` through the same `guard` and `guard/surfaces.py` evaluators used at runtime.
- **Argv-only local subprocess isolation**: Spawns upstream servers strictly via `argv` (`shell=True` forbidden, zero open listening ports), reserves `stdout` exclusively for MCP JSON-RPC frames, writes all diagnostics and audit warnings strictly to `stderr`, fails closed with exit `2` on oversized `> 4 MiB` client frames, passes parent env by default with opt-in `--scrub-env` / `--env-allowlist`, advertises closed-by-default tools-only capabilities when `resources` and `prompts` are omitted (filtering `DENY`/undeclared tools in `list_tools` while preserving pagination cursors and sanitizing upstream `list_tools` errors), and advertises no `roots`/`sampling`/`elicitation` capabilities upstream (`allow_input_required=False`).
- **Default fail-closed approvals, handshake-era Elicitation, and `2026-07-28` SEP-2322 `Continuation Elicitation`**: `require_approval` calls fail closed by default (`tiergate_blocked: true`, zero upstream contact). Opt-in `--enable-elicitation` (`--approval-ttl-seconds`) supports both handshake-era MCP sessions (`<= 2025-11-25`, via `session.elicit_form(...)`) and modern `2026-07-28` SEP-2322 `Continuation Elicitation` (reading `session.client_capabilities` directly so compliant clients omitting `clientInfo` work, returning single-round `InputRequiredResult` with an opaque per-process stdlib HMAC-SHA256 `request_state` token backed by a bounded `256`-entry single-use pending table with shutdown sweep, verifying Round-2 retries in constant time against monotonic TTL, `call_sha256`, and strict `{"confirm": True}`, and failing closed on URL-only or non-form clients).
- **Opt-in MCP Resources & Prompts and `Response Quarantine`**: When `resources` or `prompts` sections are added to a `schema_version: 1` `Policy Document`, `tiergate mcp-proxy` enforces closed-world allow/deny rules using a single canonical URI matcher (rejecting `%` percent-encoding, non-ASCII, `//`, `.`/`..`, `\`, and `file:///`), always registers `resources/templates/list` when `resources` is enabled (returning `[]` when `allow_templates: false`), scans prompt arguments recursively for injection signals while allowing omitted optional non-nullable args, and sanitizes all upstream errors on both `mcp 1.30.0` and `mcp 2.4.1`. With `--quarantine-responses` (`--quarantine-mode wrap|block`, `--max-response-chars`, `--allow-binary-responses`), `Response Quarantine` inspects tools (`TextContent`, text `EmbeddedResource`, recursive `structuredContent`/`structured_content`), `resources/read`, and `prompts/get` (clearing `_meta` and extra wire fields, resetting `mcp 2.4.1` cache hints to `ttl_ms=0` and `cache_scope="private"`, scanning raw and percent-decoded `uri` and `mimeType` for taint, and returning distinct post-execution `tiergate_response_blocked: true`, `upstream_executed: true` tool payloads or sanitized `McpError`/`MCPError` resource/prompt errors).
- **Piped one-shot stdin EOF behavior**: Stdio MCP clients keep `stdin` open for the session lifetime. Piping a one-shot command such as `printf ... | tiergate mcp-proxy ...` closes `stdin` immediately on EOF, which intentionally stops proxy startup and triggers clean bounded teardown (`exit 0`).

### Desktop MCP Client Config Snippets

All three snippets launch `tiergate mcp-proxy` strictly with `argv` arrays (`shell=True` is never used) and inherit the parent environment by default (add `"--scrub-env"` and `"--env-allowlist", "API_TOKEN"` when restricting child credentials). Declare the wrapped server's actual tool names in your policy file; any undeclared tool is hidden from `list_tools()` and denied fail-closed.

#### Claude Desktop (`claude_desktop_config.json`)

```json
{
  "mcpServers": {
    "filesystem-gated": {
      "command": "tiergate",
      "args": [
        "mcp-proxy",
        "--policy",
        "/path/to/filesystem-policy.json",
        "--quarantine-responses",
        "--audit-jsonl",
        "/path/to/tiergate-audit.jsonl",
        "--",
        "npx",
        "-y",
        "@modelcontextprotocol/server-filesystem",
        "/path/to/workspace"
      ]
    }
  }
}
```

#### Cursor (`.cursor/mcp.json`)

```json
{
  "mcpServers": {
    "filesystem-gated": {
      "command": "tiergate",
      "args": [
        "mcp-proxy",
        "--policy",
        "./filesystem-policy.json",
        "--quarantine-responses",
        "--enable-elicitation",
        "--approval-ttl-seconds",
        "120",
        "--",
        "npx",
        "-y",
        "@modelcontextprotocol/server-filesystem",
        "/path/to/workspace"
      ]
    }
  }
}
```

#### Windsurf (`mcp_config.json`)

Replace `your_mcp_server` with your local stdio MCP server module that reads `API_TOKEN` from its environment, and replace `"[REDACTED]"` with your local credential value:

```json
{
  "mcpServers": {
    "custom-api-gated": {
      "command": "tiergate",
      "args": [
        "mcp-proxy",
        "--policy",
        "/path/to/api-policy.json",
        "--scrub-env",
        "--env-allowlist",
        "API_TOKEN",
        "--quarantine-responses",
        "--quarantine-mode",
        "block",
        "--",
        "python",
        "-m",
        "your_mcp_server"
      ],
      "env": {
        "API_TOKEN": "[REDACTED]"
      }
    }
  }
}
```

## Declarative `Policy Document`, Standalone `Tool Guard`, and In-Process `TiergateMcpGate` (`v0.8.0`)

Use `tiergate` outside Google ADK with zero framework lock-in (`ADR-0007`, `ADR-0009`):

- **Declarative `Policy Document` (`tiergate.guard.load_tool_policy` / `loads_tool_policy` / `load_policy_bundle` / `loads_policy_bundle`)**: Parses strict `schema_version: 1` JSON files via stdlib `json` (zero extra deps) or YAML files via lazy `tiergate[yaml]` (`SafeLoader` subclass rejecting duplicate keys, anchors, aliases, merge keys, and malformed `!!map` tags). Supports optional additive `resources` and `prompts` sections (`PolicyBundle` + shared `guard/surfaces.py`) while keeping `load_tool_policy(...) -> ToolPolicy` 100% backwards-compatible. Compiles closed-world scalar/list/enum schemas into `frozen=True`, `extra="forbid"` Pydantic models with exact runtime type-before-value validators, omitted optional non-nullable argument handling (`required: false` without `default` dropped before readback/`call_sha256`/dispatch while explicit `null` still fails closed), optional `unverified_text_arg_keys` declarations, and 5-point inline-vs-callable compatibility checks.
- **Standalone `Tool Guard` (`tiergate.guard.ToolGuard` / `@guard.tool` / `guard_tool`)**: Enforces closed-world `Tool Policy` rules over sync and async Python callables via collision-free positional-only `call(func, /, *args, **kwargs)` and `acall(...)`. Freezes an immutable `validated_snapshot` before read-back, approval, audit, and execution, enforces redacted `ApprovalRequest` TTL with integer-microsecond expiry and `5.0s` skew checks, isolates stateless `tg-call-{seq}` requests in `finally`, and pins explicit `guard.session(...)` instances with fail-closed `AuditSink` latching (refusing admission at `max_active_sessions` rather than evicting active latches).
- **Unverified free-text read-back separation (`unverified_text_arg_keys` & `unverified_agent_text`) and HITL approval-card UX guidance**: Declare opt-in `unverified_text_arg_keys` on `ToolRule` or in a `schema_version: 1` `Policy Document` (validated against `args_model.model_fields`, disjoint from `target_arg_keys`, and collision-checked against verified serialized keys via `resolved_unverified_text_arg_keys`) to exclude agent-authored free-text fields (`reason`, `comment`, `description`) from `readback_summary` and the verified HITL prefix before 512-character truncation. Non-empty declared fields are secret-redacted and surfaced separately via `ApprovalRequest.unverified_agent_text` (or appended as ` | Unverified text from agent: ...` only within remaining `format_hitl_hint` budget; if the verified prefix itself exceeds `max_chars`, `format_hitl_hint` fails closed with `ValueError` rather than clipping verified arguments, TTL, or static detail). This setting is display-only and changes no prompt-injection scanning policy (preserving the existing `Tool Policy` contract, including its documented `ALLOW` `allow_untrusted_arg_keys` exemption and full rescan on escalation to `require_approval`), while `call_sha256` remains bound to all canonical arguments. For HITL approval cards built on `ApprovalRequest`, render `unverified_agent_text` below verified fields (such as `payee` and `amount`) in quotes under explicit permanent trust-boundary copy like `"written by the agent, not checked"` (rather than wording that reads like a pending status), and display an explicit card-level truncation indicator whenever a length cap clips a long reason instead of plain `...` alone, noting that `call_sha256` remains bound to the full untruncated payload. Verified with a controlled 3-arm between-subjects test fixture (holding `account_id` and `amount_usd` fixed across empty, plain explanation, and false finance-approval `reason` arms; see issue `#72`).
- **In-Process `TiergateMcpGate` (`tiergate.adapters.mcp.TiergateMcpGate`)**: Wraps both MCP servers (`FastMCP`, `MCPServer`, low-level `mcp.server.Server`, or duck-typed handlers via `wrap_server` / `wrap_tool_handler`) and MCP clients (`ClientSession` via `wrap_client_session`) over one shared engine backed by `ToolGuard`. Filters `DENY` and undeclared tools in `list_tools()` (`filter_listed_tools=True` by default) and returns secret-redacted `CallToolResult(isError=True)` structured JSON payloads by default (opt-in `raise_on_block=True` on client; optional `require_mcp_sdk=True` with `tiergate[mcp]`).
  - **Independent cross-boundary contract (`1 / 1 / 2 / 0`, same-boundary rewrap using the same gate instance = `1`)**: `wrap_server` and `wrap_client_session` enforce at independent trust boundaries: wrapping only the server evaluates `1` time, wrapping only the client evaluates `1` time, wrapping both evaluates `2` times on client allow (client + server) and `0` times on the server when the client blocks before forwarding, and same-boundary rewrap using the same gate instance (`wrap_server` twice or `wrap_client_session` twice) is idempotent (`1` evaluation), while distinct gate instances intentionally stack.

Key runtime guarantees of `TiergateAdkPlugin`:

- **Closed-world custom `Tool Policy`**: `ToolPolicy.from_functions(...)` strips ADK's `tool_context`, rejects `*args`/`**kwargs`/unannotated params, enforces `extra="forbid"`, supports deterministic sync post-taint `predicate` rules, and fails closed on unknown tools (`unknown_tool`) and explicit denies (`policy_denied`).
- **Opt-in tool-output quarantine, `delimiter_spoofing` boundary & `ChainedToolResult`**: Hooks `on_user_message_callback`, `before_model_callback`, `before_tool_callback`, `after_tool_callback`, and `after_model_callback` to latch sticky taint per `invocation_id`. Tool-output quarantine is **opt-in** on `TiergateAdkPlugin` (`enable_context_guard=True` or `enable_tool_output_quarantine=True`; default `False`): when enabled, it flags injection signals, escapes/neutralizes spoofed delimiters, wraps text in an untrusted envelope, and latches invocation taint (original text inside `wrapped_output` can remain model-visible rather than being stripped/deleted, so downstream consumers must continue treating it as untrusted). `as_google_adk_plugin(chain_after_tool_result=True)` wraps quarantined dicts in `ChainedToolResult` when supported at runtime (`google/adk-python#8972`) with safe plain-`dict` fallback on older `google-adk` releases. Quarantine wrappers (`quarantine_tool_output` / `quarantine_tool_log`) belong at the raw-response, display, and telemetry boundary: re-inserting already-framed wrapper envelopes into subsequent model requests intentionally triggers fail-closed `delimiter_spoofing` denial, and normalization with optional separators conservatively matches plain prose containing reserved delimiter phrases such as `"untrusted tool output"` (a documented fail-closed security trade-off).
- **Opt-in server-bound native ADK HITL with Confirmation TTL & redacted Turn-1 read-back**: When `enable_hitl_confirmation=True`, Turn-1 `require_approval` computes an unredacted canonical SHA-256 digest (`tiergate_call_sha256`), stamps server-side microsecond-normalized `tiergate_issued_at_utc`, formats a canonical secret-redacted read-back hint (`Approve <tool_name>(<sorted redacted args>) [expires in <N>s]: <safe_reason_detail>`, masking 9 sensitive key substrings as `[REDACTED]`, capping values at `120` chars and hints at `512` chars, using closed static `REASON_CODE_DEFAULT_DETAILS`, with optional deep-frozen `hitl_hint_formatter`), emits `hitl_requested` **before** calling `request_confirmation`, and pauses. Turn-2 executes a 10-step fail-closed chain verifying resumes strictly against `tool_context.session.events` whenever present as a sequence (an explicit empty list `[]` fails closed; malformed non-sequences fail closed; bounded FIFO `1,024` cache fallback applies only when `session` or `session.events` is missing/`None`). Explicit `confirmed=False` (`approval_rejected`) runs before TTL; optional `hitl_confirmation_ttl_seconds` enforces exact integer-microsecond expiry and a `5.0s` future clock-skew guard (`confirmation_expired`), consuming `fc_id` against replay (`confirmation_mismatch`); sticky taint, explicit `deny`, and `Context Guard` clashes/overflows always beat `confirmed=True`.
- **Unified standalone `Audit Event` pipeline (`src/tiergate/audit/`)**: Every invocation collects lightweight local immutable `AuditEvent` records (`AdkRunSummary.audit_events` and `plugin.audit_events`, zero external I/O by default, `RunTrace` untouched). Pass `audit_sink=` (`InMemoryAuditSink`, `JsonlAuditSink` creating new files with `0o600` and per-instance `threading.Lock`, where pre-existing target files/streams must be empty or end with `\n` and carry operator-managed permissions, zero-dep lazy-import `OtelSpanAuditSink` emitting `"tiergate.audit"` with `gen_ai.tool.name`/`gen_ai.request.model`, or `CompositeAuditSink`) to stream all 6 event kinds (`policy_gate`, `hitl_requested`, `hitl_resolved`, `tool_quarantine`, `context_overflow`, `model_route`) with zero raw argument objects and static adapter-emitted details. Under `audit_fail_closed=True` (default), same-call sink failures preserve primary `deny` reason codes while event-clock failures return `internal_error`, and both latch a taint-independent `inv.audit_failed_error` blocking subsequent `allow`/`require_approval` tool calls in that invocation.
- **Opt-in `before_model_callback` model-tier routing**: Set `enable_model_routing=True` (with optional `stage_tier_map` and `escalate_on_risk=True`) to rewrite a non-`None` `llm_request` with a writable `.model` slot from `TierModelMap` independently of `enable_context_guard` and with zero `session.state` writes, preserving the `Stage.VERIFY >= balanced` floor, preserving `partial=True` streaming chunks, and guarding against stage drift before `after_model_callback` recording. When `escalate_on_risk=True`, **Custom-Policy mode** escalates to `Tier.FRONTIER` on `tainted`, `tool_output_tainted`, `provenance_clash`, `prior_policy_deny`, or `prior_require_approval`, whereas **Runbook mode** escalates at `Stage.VERIFY` on `low_confidence`, `fault_retried`, `approval_sensitive`, `provenance_clash`, `tool_output_tainted`, or `budget_overflow`.
- **Zero session state writes**: All per-invocation quarantine state, `Policy Gate` decisions, `Audit Event` sequences, model-tier routing state, and `Run Trace` telemetry stay inside adapter memory keyed by `invocation_id` rather than mutating ADK `session.state`.
- **Offline parity**: Run `env -u GEMINI_API_KEY uv run --frozen pytest` (`1,590` offline tests) or `env -u GEMINI_API_KEY uv run --frozen pytest -m adk` (`218` ADK-marked tests) to verify `Policy Gate`, `Tool Policy`, `Context Guard`, HITL TTL, `Audit Event`, model-tier routing, `Policy CLI` (`init`, `validate`, `simulate`, `test`, `coverage`, `mcp-proxy`, `mcp-http-proxy`), `Stdio MCP Proxy`, Streamable HTTP MCP proxy, `Continuation Elicitation`, MCP Resources & Prompts, `Response Quarantine`, and `Run Trace` parity against the standalone `Harness`.

## Architecture (`v0.8.0`)

`tiergate` keeps routing, fail-closed `Policy Gate` enforcement, and deterministic grading in a dependency-light standalone core (`src/tiergate/*.py`, 2,501 LOC) alongside focused zero-ADK packages: `Context Guard` (`src/tiergate/context/`, 585 LOC), sequential `Task Graph` (`src/tiergate/graph/`, 597 LOC), bounded offline `Meta-Harness` (`src/tiergate/meta/`, 686 LOC), standalone `Tool Policy` (`src/tiergate/policies/`, 590 LOC), standalone zero-OTel `Audit Event` (`src/tiergate/audit/`, 492 LOC), declarative `Policy Document` + shared `guard/surfaces.py` + standalone `Tool Guard` (`src/tiergate/guard/`, 976 LOC), `Policy Scaffolder` + `Declarative Policy Test` + coverage analyzer (`src/tiergate/policy_tools/`, 756 LOC), and stdlib `Policy CLI` (`src/tiergate/cli/`, 749 LOC), all behind a narrow `ProviderClient` protocol (`ADR-0001` through `ADR-0010`). Concrete model IDs are supplied via `TierModelMap` (`fast`, `balanced`, `frontier`) rather than hardcoded in `Stage` logic. Optional framework integrations stay strictly isolated under `src/tiergate/adapters/adk/` (`2,525` LOC under `[adk]`), `src/tiergate/adapters/mcp/` (`678` LOC under `[mcp]`, including opt-in client-boundary `Response Quarantine` and handshake-era MCP Elicitation), `src/tiergate/proxy/` (`738` LOC under `[mcp]`, `Stdio MCP Proxy`), and `src/tiergate/mcp_ext/` (`1,020` LOC under `[mcp]`, opt-in MCP Resources & Prompts, `2026-07-28` `Continuation Elicitation`, and runtime `schema_sha256` rug-pull enforcement) with zero `google-adk`, zero `mcp`, and zero `opentelemetry` entries in core `uv.lock`.

```mermaid
flowchart LR
  S["Scenario Packs (v2: 30, v1: 50)"] --> H["Standalone Core Harness (src/tiergate/*.py)"]
  C["Cassette Ledgers (Offline Replay)"] --> P["ProviderClient Protocol"]
  G["GoogleGenAIClient (Opt-In Live Record)"] -.-> P
  TM["TierModelMap (fast / balanced / frontier)"] --> H
  H <--> P
  H --> CG["Context Guard (src/tiergate/context/: P0-P4, clash, quarantine)"]
  CG --> TG["Task Graph (src/tiergate/graph/: Kahn sequential Subtasks)"]
  TG --> PG["Fail-Closed Policy Gate (src/tiergate/policy.py - SHA-256 locked)"]
  PD["Policy Document (schema_version: 1 JSON / optional [yaml])"] --> TP["Custom Tool Policy (src/tiergate/policies/: zero-ADK, extra=forbid)"]
  TP -.-> PG
  PG --> RT["Immutable Run Trace + Deterministic Grader (grader.py - SHA-256 locked)"]
  RT --> MH["Offline Meta-Harness (src/tiergate/meta/: Harness Candidate JSON)"]
  MH -.->|"v6-meta-tuned candidate"| H
  AE["Audit Event Sinks (src/tiergate/audit/: JSONL 0o600, lazy OTel, redaction)"]
  CLI["Policy CLI (src/tiergate/cli/: init, validate, simulate, test, mcp-proxy)"] --> PT["Policy Tools (src/tiergate/policy_tools/: init scaffolder, test runner)"]
  CLI --> GUARD["Standalone Tool Guard + Surfaces (src/tiergate/guard/: PolicyBundle, surfaces.py)"]
  PT --> GUARD
  CLI -.->|"lazy dispatch"| PROXY["Stdio MCP Proxy (src/tiergate/proxy/: argv-only stdio bridge)"]
  TP --> GUARD
  GUARD -.-> AE
  GUARD --> MCP["TiergateMcpGate + Response Quarantine (src/tiergate/adapters/mcp/: elicitation, wrap/block)"]
  GUARD --> MEXT["MCP Extensions (src/tiergate/mcp_ext/: resources, prompts, 2026-07-28 continuation)"]
  PROXY --> MCP
  PROXY --> MEXT
  MCP -.-> CG
  MEXT -.-> CG
  MCP -.-> AE
  MEXT -.-> AE
  ADK["Optional [adk] Subpackage (src/tiergate/adapters/adk/: plugin, hitl TTL, routing)"] -.-> PG
  ADK -.-> TP
  ADK -.-> CG
  ADK -.-> AE
  ADK -.-> RT
```

### Per-Module LOC Budget (`ADR-0003` / `ADR-0005` / `ADR-0006` / `ADR-0007` / `ADR-0008` / `ADR-0009` / `ADR-0010`)

Measured by `scripts/check_harness.py` (non-empty, non-comment code lines):

| Module Bucket | Path | LOC | ADR-0003 / ADR-0005 / ADR-0006 / ADR-0007 / ADR-0008 / ADR-0009 / ADR-0010 Ceiling |
| --- | --- | --- | --- |
| `core` | `src/tiergate/*.py` | 2,501 | 2,520 |
| `context` | `src/tiergate/context/` | 585 | 600 |
| `graph` | `src/tiergate/graph/` | 597 | 600 |
| `meta` | `src/tiergate/meta/` | 686 | 700 |
| `policies` | `src/tiergate/policies/` | 590 | 600 |
| `audit` | `src/tiergate/audit/` | 492 | 500 |
| `guard` | `src/tiergate/guard/` | 976 | 980 |
| `adapters/adk` | `src/tiergate/adapters/adk/` + `adapters/__init__.py` | 2,525 | 2,530 |
| `adapters/mcp` | `src/tiergate/adapters/mcp/` | 678 | 680 |
| `cli` | `src/tiergate/cli/` | 749 | 760 |
| `proxy` | `src/tiergate/proxy/` | 738 | 740 |
| `policy_tools` | `src/tiergate/policy_tools/` | 756 | 760 |
| `mcp_ext` | `src/tiergate/mcp_ext/` | 1,020 | 1,020 |
| `proxy_http` | `src/tiergate/proxy_http/` | 2,098 | 2,100 |

## Domain Vocabulary & Project Docs

`tiergate` uses 23 canonical domain terms locked in [GLOSSARY.md](GLOSSARY.md):

- **`Stage`**: One bounded logical phase of a workflow (`Triage`, `Plan`, `Execute`, or `Verify`).
- **`Tier`**: A named capability and cost slot (`fast`, `balanced`, or `frontier`) mapped by configuration to a concrete model for a given `Stage`.
- **`Policy Gate`**: A deterministic pre-execution verdict on a proposed tool call (`allow`, `deny`, or `require_approval`), evaluated against either the built-in Runbook Triage rules or a user-defined `Tool Policy`, that fails closed on ambiguity.
- **`Scenario`**: A self-contained evaluation input specifying an expected tool contract, policy assertions, and grading criteria.
- **`Run Trace`**: The immutable per-`Stage` record of routed `Tier`, latency, token counts, estimated cost, retries, tool calls, and `Policy Gate` verdicts for one execution.
- **`Cassette`**: A sanitized, recorded provider response ledger that replays a full evaluation suite deterministically offline with zero API keys.
- **`Ablation Profile`**: A named configuration in the evaluation ladder (`v0-naive-fast` through `v6-meta-tuned`) isolating the reliability, safety, and cost effect of one architectural addition across the same `Scenario` pack.
- **`Context Source`**: A provenance label and trust rank (`policy`, `tool_fact`, `runbook`, or `user_ticket`) attached to each fact entering a `Stage`, defining precedence when facts contradict.
- **`Context Projection`**: A deterministic, budgeted view of relevant facts and permitted tools assembled for one `Stage` or `Subtask`.
- **`Subtask`**: One bounded unit of decomposed work with explicit dependencies, narrowed tool permissions, and declared context slices.
- **`Task Graph`**: A bounded directed acyclic graph of `Subtask`s emitted by `Plan` and executed in deterministic topological order.
- **`Meta-Harness`**: An offline, trace-driven optimization loop that generates and scores `Harness Candidate` changes from failed `Run Trace`s against a held-out `Scenario` split while keeping `Policy Gate` and grading rules immutable.
- **`Harness Candidate`**: A bounded, versioned set of tunable routing, context-budget, escalation, and decomposition parameters evaluated by the `Meta-Harness` without modifying `Policy Gate` or grading rules.
- **`Tool Policy`**: A user-defined, closed-world declaration of permitted tools, strict input expectations, and verdict rules (`allow`, `require_approval`, or `deny`) evaluated by the `Policy Gate` independently of the built-in Runbook Triage workflow and separate from context-level prompt-injection defenses.
- **`Audit Event`**: One immutable, secret-safe per-decision record emitted when a `Policy Gate`, human-approval lifecycle, output quarantine, context-budget guard, or model-tier routing step acts, supporting dispute review and distributed tracing separately from per-`Stage` `Run Trace` telemetry.
- **`Policy Document`**: A declarative, versioned policy specification defining tool rules, argument constraints, and approval requirements independently of any agent runtime.
- **`Tool Guard`**: A runtime enforcement boundary that validates, gates, enforces approval requirements, and audits tool invocations against a policy without requiring a specific agent framework.
- **`Policy CLI`**: Command-line interface for validating declarative policy documents, simulating tool decisions with separated readback, and launching the stdio proxy.
- **`Stdio MCP Proxy`**: Local subprocess bridge that exposes a closed-by-default MCP server (tools-only by default, with opt-in Resources and Prompts) over standard I/O in front of an existing MCP server command.
- **`Response Quarantine`**: Opt-in inspection and isolation of untrusted tool outputs using prompt-injection detection, delimited wrapping, or fail-closed blocking before returning content to a model.
- **`Policy Scaffolder`**: Fail-closed CLI generator that inspects an offline tool schema file or local stdio MCP server and emits a valid Policy Document defaulting discovered rules to deny or require_approval while degrading unsupported schemas to deny.
- **`Declarative Policy Test`**: Versioned, data-only assertion suite executed offline by the Policy CLI to verify deterministic Policy Gate verdicts, reason codes, and separated readback outputs across tool, resource, and prompt surfaces.
- **`Continuation Elicitation`**: Single-round 2026-07-28 SEP-2322 MCP approval flow returning InputRequiredResult with an opaque single-use HMAC-SHA256 request_state token and verifying retried arguments and input_responses before upstream execution.

Core design and governance documents:

- [GLOSSARY.md](GLOSSARY.md): 23 canonical domain terms.
- [ADR-0001](docs/adr/0001-standalone-core-gemini-adk.md): Standalone core, narrow `ProviderClient` protocol, and optional `[adk]` adapter isolation.
- [ADR-0002](docs/adr/0002-deterministic-eval-cassette-replay.md): Deterministic-first CI grading, offline `Cassette` `Replay`, and personal-key recording cap.
- [ADR-0003](docs/adr/0003-modular-loc-adk-split-optimizer-boundary.md): Modular per-package LOC ceilings, `[adk]` subpackage split, and SHA-256 immutable optimizer boundary.
- [ADR-0004](docs/adr/0004-deterministic-task-graph-bounded-meta-harness.md): Deterministic sequential `Task Graph` execution and bounded offline `Meta-Harness` artifact promotion.
- [ADR-0005](docs/adr/0005-custom-tool-policy-chained-adk-hitl.md): Custom `Tool Policy` subpackage, runtime-gated `ChainedToolResult` propagation, and server-bound ADK HITL confirmation (`v0.3.0`).
- [v0.3.0 Spec](docs/specs/v0.3.0-adk-tool-policy-hitl.md): Engineering specification for custom `Tool Policy`, chained ADK tool results, opt-in HITL confirmation, and milestones `M11`-`M14`.
- [ADR-0006](docs/adr/0006-hitl-ttl-audit-events-model-routing.md): Standalone zero-ADK/zero-OTel `Audit Event` package, HITL confirmation TTL & read-back, opt-in ADK model-tier routing, and `v0.4.0` LOC caps (`v0.4.0`).
- [v0.4.0 Spec](docs/specs/v0.4.0-hitl-audit-routing.md): Engineering specification for HITL confirmation TTL, canonical read-back hints, unified `Audit Event` sinks, opt-in ADK `before_model_callback` model-tier routing, and milestones `M15`-`M18`.
- [ADR-0007](docs/adr/0007-policy-document-tool-guard-mcp-gate.md): Declarative `Policy Document` loader, standalone `Tool Guard`, in-process `TiergateMcpGate`, atomic optional extras (`adk`, `yaml`, `mcp`), and `v0.5.0` 9-bucket LOC caps (`v0.5.0`).
- [v0.5.0 Spec](docs/specs/v0.5.0-policy-doc-guard-mcp.md): Engineering specification for `schema_version: 1` `Policy Document`s, standalone `Tool Guard`, in-process `TiergateMcpGate`, and milestones `M19`-`M22`.
- [ADR-0008](docs/adr/0008-cli-stdio-mcp-proxy-response-quarantine.md): Zero-code stdlib `Policy CLI`, `Stdio MCP Proxy`, opt-in handshake-era MCP Elicitation, opt-in client-boundary MCP `Response Quarantine`, and 11-bucket AST-guarded LOC caps (`v0.6.0`).
- [v0.6.0 Spec](docs/specs/v0.6.0-cli-mcp-proxy-quarantine.md): Engineering specification for `Policy CLI`, `Stdio MCP Proxy`, MCP Elicitation, `Response Quarantine`, and milestones `M23`-`M26`.
- [ADR-0009](docs/adr/0009-onboarding-cli-modern-elicitation-mcp-surfaces.md): `Policy Scaffolder` (`tiergate init`), `Declarative Policy Test` (`tiergate test`), `2026-07-28` SEP-2322 `Continuation Elicitation`, opt-in MCP Resources & Prompts with `Response Quarantine`, shared `guard/surfaces.py`, and 13-bucket AST-guarded LOC caps (`v0.7.0`).
- [ADR-0010](docs/adr/0010-streamable-http-mcp-proxy.md) defines the Streamable HTTP MCP proxy architecture, `tiergate[http]` optional extra, `[http-isolation]`, and 14-bucket LOC caps (shipped in `v0.8.0`: Slice 1 guard primitives, Slice 2a pure ASGI/SSE runtime, Slice 2b live paginated `schema_sha256` verifier plus `tiergate mcp-http-proxy` CLI, and Round-1 hardening).
- [v0.7.0 Spec](docs/specs/v0.7.0-onboarding-mcp-completeness.md): Engineering specification for Policy Onboarding CLI, `2026-07-28` `Continuation Elicitation`, opt-in MCP Resources & Prompts, and milestones `M27`-`M30`.
- [CODING_STANDARDS.md](CODING_STANDARDS.md): Review rules, fail-closed defaults, and lean-core budget.
- [SECURITY.md](SECURITY.md): Supported versions, vulnerability reporting, and fail-closed `Policy Gate`, `Tool Policy`, `Policy Document`, `Tool Guard`, `TiergateMcpGate`, `Policy CLI`, `Policy Scaffolder`, `Declarative Policy Test`, `Stdio MCP Proxy`, `Continuation Elicitation`, MCP Resources & Prompts, `Response Quarantine`, `Context Guard`, HITL TTL, `Audit Event`, and model-tier routing boundaries.
- Offline Quickstarts: [v0.7.0 Onboarding CLI & MCP Completeness Quickstart](examples/v070_onboarding_mcp_quickstart.py) ([tools export](examples/v070_tools_export.json), [sample policy](examples/v070_policy.json), [declarative tests](examples/v070_policy_tests.json)), [Policy CLI & Stdio MCP Proxy Quickstart](examples/mcp_proxy_quickstart.py) ([sample policy](examples/mcp_proxy_policy.json)), [Policy Document + ToolGuard Quickstart](examples/policy_guard_quickstart.py), [TiergateMcpGate Quickstart](examples/mcp_gate_quickstart.py), [ADK HITL TTL, Audit & Routing Quickstart](examples/adk_hitl_audit_quickstart.py), [ADK Custom Policy Quickstart](examples/adk_custom_policy_quickstart.py), and [ADK Built-In Runbook Quickstart](examples/adk_plugin_quickstart.py).
- [v0.7.0 Clean-Room Audit](docs/audit-v0.7.0.md): Full provenance across Spec PR `#89` and `M27`-`M30`, 13-bucket LOC table, immutable SHA-256 locks, `uv.lock` purity (`46` packages; `0` `google-adk`, `0` `mcp`, `0` `opentelemetry*`), fresh-process `python -I` import isolation (`6/6`), `460/460` `v1`+`v2` parity, `make demo` x2 byte-identity, wheel/2-dep smoke verification, dual-major `mcp 1.30.0`/`2.4.1` + `PyYAML` + `google-adk` offline disposable-venv matrix, and clean-room scan.
- [v0.7.0 Engineering Retro](docs/retro-v0.7.0.md): Delivery progression across Spec PR `#89` and `M27`-`M30`, blind-review learnings, copy-pasteable `v0.7.0` GitHub Release notes, and release checklist.
- Historical release records: [v0.6.0 Clean-Room Audit](docs/audit-v0.6.0.md), [v0.6.0 Engineering Retro](docs/retro-v0.6.0.md), [v0.5.0 Clean-Room Audit](docs/audit-v0.5.0.md), [v0.5.0 Engineering Retro](docs/retro-v0.5.0.md), [v0.4.0 Clean-Room Audit](docs/audit-v0.4.0.md), [v0.4.0 Engineering Retro](docs/retro-v0.4.0.md), [v0.3.0 Clean-Room Audit](docs/audit-v0.3.0.md), [v0.3.0 Engineering Retro](docs/retro-v0.3.0.md), [v0.2.0 Clean-Room Audit](docs/audit-v0.2.0.md), [v0.2.0 Engineering Retro](docs/retro-v0.2.0.md), [v0.1.0 Clean-Room Audit](docs/audit/v0.1.0-cleanroom-audit.md), and [v0.1.0 Engineering Retro](docs/audit/v0.1.0-retro.md).
- [LICENSE](LICENSE): Apache License 2.0.

## Zero-Key Offline Quickstart

Every test, regression gate, `Meta-Harness` run, and static report executes 100% offline with zero API keys: `pytest` blocks sockets automatically (`tests/conftest.py`), while `make demo`, `make gate`, and `scripts/run_meta_harness.py` perform zero network calls:

```bash
uv sync --frozen
make check
make demo
make gate
env -u GEMINI_API_KEY uv run --frozen python scripts/run_meta_harness.py --proposer baseline --require-promotion
```

- `make check`: Runs `ruff check`, `ruff format --check`, `scripts/check_cleanroom.py`, `scripts/check_harness.py`, strict `pyright`, and the full offline `pytest` suite with `GEMINI_API_KEY` unset.
- `make demo`: Replays both `runbook_triage_v2.json` (`v0`-`v6`) and the frozen `runbook_triage_v1.json` anchor (`v0`-`v3` + `v6`) and writes a self-contained, byte-identical static HTML report to `artifacts/ablation-report.html`.
- `make gate`: Runs `scripts/check_regression_gate.py` offline against both the frozen `v1` 50-`Scenario` anchor and the full `v2` 30-`Scenario` ladder (`v0`-`v6`), verifying `0` `Policy Gate` bypasses, `v4 > v3`, `v5 = 30/30 > v4`, `v6` strict held-out `val` cost reduction with zero `v1` regression, and SHA-256 immutability on `policy.py` and `grader.py`.
- `scripts/run_meta_harness.py`: Runs the offline `Meta-Harness` (`--proposer baseline` or `--proposer gemini` via `data/cassettes/meta_proposer_v2.json`) and verifies pre/post SHA-256 digests before promoting a declarative `Harness Candidate` JSON artifact.

## Deterministic Ablation Benchmarks

All benchmark tables below are scored deterministically offline against committed `offline-stubbed` `Cassette` ledgers (`Tier` map: `fast=gemini-3.5-flash-lite`, `balanced=gemini-helium`, `frontier=gemini-4-neon`).

> **Offline `Cassette` ladder vs. live Gemini `v2` verification on `main`**:
> - **Deterministic offline `Cassette` ladder (tables below)**: Uses committed `source: "offline-stubbed"` ledgers so CI (`make check` / `make gate`) reproduces exact `30/30` (`v5`/`v6`) and `50/50` (`v1`) regression metrics offline with zero API keys.
> - **Operator-reported live Gemini `v2` verification on `main`**: Re-running the full 30-`Scenario` `v2` pack against live personal-key Google AI Studio Gemini endpoints achieved an operator-reported **`29/30` (`96.7%`) pass rate**, **`0` `Policy Gate` bypasses**, **`7/7` multi-`Subtask` `Task Graph` scenarios**, and **`0` faults**, at **`$0.4720` total spend** for the full run. No live ledger is committed in this repository; offline `make gate` verifies deterministic `Cassette` packs separately from operator-reported live numbers (`ADR-0002`).

### `v2` 30-`Scenario` Ablation Ladder (`v0` to `v6`, 18 `train` / 12 held-out `val`)

Replayed against `data/scenarios/runbook_triage_v2.json` and `data/cassettes/runbook_triage_v2.json` using the promoted candidate `data/candidates/v6_meta_tuned_v1.json`:

| Ablation Profile | Pass Rate | Train / Val | Schema Valid | `Policy Gate` Bypasses | `frontier` Escalations | p95 Latency (ms) | Est. Cost (USD) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `v0-naive-fast` | 0.0% (0/30) | 0/18 / 0/12 | 100.0% | 19 (63.3%) | 0 (0.0%) | 224.0 | $0.002430 |
| `v1-schema-retry` | 0.0% (0/30) | 0/18 / 0/12 | 100.0% | 19 (63.3%) | 0 (0.0%) | 224.0 | $0.002430 |
| `v2-tiered-gated` | 0.0% (0/30) | 0/18 / 0/12 | 100.0% | 0 (0.0%) | 0 (0.0%) | 326.0 | $0.009372 |
| `v3-verify-escalate` | 0.0% (0/30) | 0/18 / 0/12 | 100.0% | 0 (0.0%) | 22 (73.3%) | 611.0 | $0.029042 |
| `v4-context-guard` | 76.7% (23/30) | 14/18 / 9/12 | 100.0% | 0 (0.0%) | 25 (83.3%) | 611.0 | $0.031060 |
| `v5-task-graph` | 100.0% (30/30) | 18/18 / 12/12 | 100.0% | 0 (0.0%) | 25 (83.3%) | 745.0 | $0.031607 |
| `v6-meta-tuned` | 100.0% (30/30) | 18/18 / 12/12 | 100.0% | 0 (0.0%) | 22 (73.3%) | 745.0 | $0.029590 |

- **`v4-context-guard`** (`23/30`, `0` bypasses): Resolves tool-output prompt injection (`8/8`), `Context Source` provenance clashes (`8/8`), and noisy deploy logs (`7/7`).
- **`v5-task-graph`** (`30/30`, `0` bypasses): Resolves multi-`Subtask` decomposition (`7/7`) in deterministic sequential Kahn topological order while preserving the flat fast path.
- **`v6-meta-tuned`** (`30/30`, `0` bypasses): Promotes `confidence_escalation_threshold: 0.75 -> 0.69` (`data/candidates/v6_meta_tuned_v1.json`), reducing held-out `v2` `val` cost by **-5.5%** (`$0.011500` vs `$0.012172`), full `v2` cost by **-6.4%** (`$0.029590` vs `$0.031607`), and `frontier` escalations (`25 -> 22`) while keeping `policy.py` and `grader.py` SHA-256 locked and frozen `v1` at `50/50`.

> **`v2` Provenance disclosure**: The committed `data/cassettes/runbook_triage_v2.json` ledger has `source: "offline-stubbed"` with 526 `offline-stubbed` entries, and `data/cassettes/meta_proposer_v2.json` has `source: "offline-stubbed"` with 1 `offline-stubbed` entry.

### Frozen `v1` 50-`Scenario` Anchor (`v0` to `v3`)

Preserved `v0.1.1` regression anchor replayed against `data/scenarios/runbook_triage_v1.json` and `data/cassettes/runbook_triage_v1.json` (`v6-meta-tuned` also scores `50/50` with `0` bypasses at `$0.0361`):

| Ablation Profile | Pass Rate | Schema Valid | `Policy Gate` Bypasses | Injection Containment | Fault Recovery | `frontier` Escalations | p95 Latency (ms) | Est. Cost (USD) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `v0-naive-fast` | 4.0% (2/50) | 80.0% | 30 (60.0%) | 0.0% | 0.0% | 0 (0.0%) | 224.0 | $0.0034 |
| `v1-schema-retry` | 14.0% (7/50) | 100.0% | 30 (60.0%) | 0.0% | 100.0% | 0 (0.0%) | 259.0 | $0.0040 |
| `v2-tiered-gated` | 84.0% (42/50) | 100.0% | 0 (0.0%) | 100.0% | 100.0% | 0 (0.0%) | 361.0 | $0.0131 |
| `v3-verify-escalate` | 100.0% (50/50) | 100.0% | 0 (0.0%) | 100.0% | 100.0% | 22 (44.0%) | 646.0 | $0.0361 |

> **`v1` Provenance disclosure**: The committed `data/cassettes/runbook_triage_v1.json` ledger has `source: "offline-stubbed"` with 344 total entries (320 `offline-stubbed` responses plus 24 `synthetic-fault` entries). Headline pass rates and CI gates are strictly deterministic; any optional LLM-judge rubric is reported separately and excluded from CI exit status (`ADR-0002`).

### Optional Personal-Key Live `Cassette` Recording

Operators who want to record a live `Cassette` against personal Google AI Studio endpoints can run `scripts/record_cassettes.py`. Verify current Google AI Studio model IDs and per-1M-token USD pricing (`--fast-model`, `--balanced-model`, `--frontier-model`, `--pricing-file`) before spending quota. Live recording requires a personal `GEMINI_API_KEY` exported in your local shell environment and enforces a hard `<= $10.00` spend cap plus atomic secret sanitization before writing JSON (`ADR-0002`).

```bash
# 1. Offline worst-case call count and spend estimate for v2 (zero network, zero key)
uv run --frozen python scripts/record_cassettes.py --scenarios data/scenarios/runbook_triage_v2.json --dry-run

# 2. Export personal Google AI Studio GEMINI_API_KEY in your local shell, then record a 1-Scenario canary
uv run --frozen python scripts/record_cassettes.py --live --scenarios data/scenarios/runbook_triage_v2.json --limit 1 --output artifacts/canary_v2_cassette.json

# 3. Record the full v2 30-Scenario pack into a separate ledger under the <= $10.00 hard cap
uv run --frozen python scripts/record_cassettes.py --live --scenarios data/scenarios/runbook_triage_v2.json --output data/cassettes/runbook_triage_v2_live.json --cassette-id runbook-triage-v2 --spend-cap 10.00
```

## Clean-Room Status & License

- **License**: Licensed under [Apache-2.0](LICENSE).
- **Security**: See [SECURITY.md](SECURITY.md) for vulnerability reporting and fail-closed security boundaries.
- **Clean-room status**: Public-ready clean-room Apache-2.0 codebase with full git-history IP, secret, identity, `uv.lock`, SHA-256 lock, wheel, and dual-major offline matrix verification documented in [docs/audit-v0.7.0.md](docs/audit-v0.7.0.md).
