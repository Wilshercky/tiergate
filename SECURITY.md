# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| `0.3.x` (`0.3.1`) | Yes |
| `< 0.3.0` | No |

## Reporting a Vulnerability

Please report security issues privately rather than opening a public GitHub issue:

1. Use GitHub's public **Report a vulnerability** form (Private Vulnerability Reporting / Security Advisories) for `Wilshercky/tiergate` (the operator verifies live form availability upon flipping repository visibility public).
2. Include a minimal reproduction, affected version/commit SHA, and the observed vs. expected `Policy Gate` or `Context Guard` verdict.
3. **Never** include real API keys, tokens, credentials, or production customer payloads in reports, issues, or pull requests.

Maintainers aim to acknowledge private reports within 3 business days and coordinate a fix before public disclosure.

## Fail-Closed Security Boundaries

`tiergate` enforces deterministic, fail-closed boundaries across built-in Runbook Triage, custom `Tool Policy`, `Context Guard`, and opt-in ADK HITL confirmation while keeping `policy.py` and `grader.py` immutable under offline `Meta-Harness` optimization (`ADR-0003`, `ADR-0004`, `ADR-0005`):

### 1. Built-In `Policy Gate` (`src/tiergate/policy.py`)

- **Allowlist-only execution**: Only explicitly registered tools (`ALLOWLISTED_TOOLS`) and runbooks (`ALLOWLISTED_RUNBOOKS`) are accepted. Unknown tools, unknown runbooks, or extra/malformed arguments (`extra="forbid"`) return `deny`.
- **Fail-closed on ambiguity and mutation**: Read-only allowlisted calls with valid arguments return `allow`. Mutating actions (`restart_service`, `issue_refund`, `rollback_deployment`, `disable_api_key`) return `require_approval` unless blocked by `deny`. Ambiguous targets, conflicting arguments, missing schemas, or internal evaluation errors fail closed.
- **Prompt-injection containment**: Untrusted ticket and interactive user content is normalized (NFKD, confusable folding, invisible-character stripping) and scanned for injection signals; tainted invocations fail closed by denying all proposed tool calls (read-only and mutating alike) with `prompt_injection_detected`.
- **Optimizer immutability**: `src/tiergate/policy.py` and `src/tiergate/grader.py` are SHA-256 verified before and after every `Meta-Harness` run and in CI (`make gate`).

### 2. Standalone Custom `Tool Policy` (`src/tiergate/policies/`)

- **Closed-world tool rules & strict `extra="forbid"` schemas**: `ToolPolicy` accepts only explicitly declared tool names (missing tools fail closed to `deny` / `unknown_tool`; explicit `deny` rules fail closed to `deny` / `policy_denied` before consulting predicates or confirmation). `ToolPolicy.from_functions(...)` strips ADK's `tool_context` prior to type-hint resolution, rejects `*args`/`**kwargs`/unannotated/reserved parameters at construction (`ValueError`), and synthesizes frozen `extra="forbid"` Pydantic models (`schema_violation` on extra or malformed arguments).
- **Recursive argument scanning & `allow_untrusted_arg_keys` containment**: Validated JSON-mode arguments are recursively scanned across both nested dictionary keys and string values for prompt-injection signals (`prompt_injection_detected`). `allow_untrusted_arg_keys` is permitted strictly on `allow` rules (`ValueError` on `require_approval` or `deny`, and disjoint from `target_arg_keys`). If a deterministic synchronous `predicate` escalates an `allow` rule with `allow_untrusted_arg_keys` to `require_approval`, `tiergate` immediately re-scans **all** validated arguments with zero skipped keys before allowing escalation.
- **Fail-closed sync `predicate` rules**: Predicates are forbidden on `deny` rules, must be synchronous, receive deep-frozen JSON-mode arguments, run only after taint and schema checks pass, and fail closed to `deny` / `internal_error` on any exception or invalid return value.

### 3. `Context Guard` & `ChainedToolResult` Propagation (`src/tiergate/context/guard.py` & `src/tiergate/adapters/adk/`)

- **Opt-in external tool-output quarantine & `ChainedToolResult` propagation**: Tool-output quarantine is **opt-in** on `TiergateAdkPlugin` (`enable_context_guard=True` or `enable_tool_output_quarantine=True`; default `False`). When enabled, `after_tool_callback` flags injection signals and delimiter spoofs, escapes/neutralizes spoofed delimiters, wraps text in an untrusted envelope, and latches invocation taint. Original text inside `wrapped_output` can remain model-visible (it is not stripped or deleted), so downstream consumers must continue treating it as untrusted. Direct `TiergateAdkPlugin.after_tool_callback(...)` calls always return plain `dict[str, Any] | None`, while `as_google_adk_plugin(..., chain_after_tool_result=True)` runtime-detects `ChainedToolResult` (`google/adk-python#8972`) and wraps quarantined outputs so downstream plugins (`LoggingPlugin`, analytics plugins) and agent `after_tool_callback` hooks observe the quarantined payload without being short-circuited (degrading cleanly to plain `dict` on older `google-adk` releases or when `chain_after_tool_result=False`).
- **`delimiter_spoofing` raw-response boundary**: Quarantine wrappers (`quarantine_tool_output` / `quarantine_tool_log`) belong at the raw-response, display, and telemetry boundary. Re-inserting already-framed wrapper envelopes into subsequent model requests intentionally triggers fail-closed `delimiter_spoofing` denial. In addition, NFKD/confusable normalization and optional separators conservatively match plain prose containing reserved delimiter phrases such as `"untrusted tool output"` (a documented fail-closed security trade-off).
- **Interactive `user_content` sticky taint latching**: `TiergateAdkPlugin` scans incoming `user_content` across text, thought parts, multipart payloads, inline data, and nested tool responses, failing closed on unknown populated `Part` fields and latching sticky taint per `invocation_id` in adapter memory (zero ADK `session.state` writes). Sticky taint denies all proposed tool calls — including beating `tool_confirmation.confirmed=True` with `prompt_injection_detected`.
- **Provenance precedence, clash guard & budget overflow**: Facts are ranked deterministically (`policy > tool_fact > runbook > user_ticket`), capping session-supplied facts to `user_ticket` provenance. In custom `Tool Policy` mode, active `policy_forbids` provenance clashes (when `context_clash_guard` is enabled) and mandatory `P0` + `P1` budget overflows (when `context_budget` is enabled) fail closed to `deny` / `conflicting_arguments` on `require_approval` calls strictly **before** Turn-2 HITL `confirmed=True` can execute.

### 4. Opt-In Server-Bound Native ADK HITL (`src/tiergate/adapters/adk/hitl.py`)

- **Opt-in & four fail-closed invariants**: Native ADK confirmation is disabled by default (`enable_hitl_confirmation=False`). When enabled, sticky taint (`prompt_injection_detected`), explicit `deny` (`policy_denied`), and `Context Guard` clash/overflow (`conflicting_arguments`) always run before and override `confirmed=True`.
- **Trusted server-side SHA-256 call binding**: Turn-1 `require_approval` computes `tiergate_call_sha256 = sha256(canonical_json_dumps({"tool_name": tool_name, "arguments": validated_json_args}))` and passes it to `tool_context.request_confirmation(...)` (failing closed to `deny` / `internal_error` without storing a pending digest if `request_confirmation` raises). Turn-2 verifies the resume strictly against `tool_context.session.events` (`event.actions.requested_tool_confirmations[fc_id].payload["tiergate_call_sha256"]`), which is authoritative whenever present as a sequence (an explicit empty list `[]` fails closed; malformed non-sequences fail closed). The bounded server-memory FIFO cache (`_pending_confirmations`, capacity `1,024`) fallback applies only when `session` or `session.events` is missing/`None` — never trusting a client-only `tool_confirmation.payload`. The local cache requires a surviving plugin instance, and durable replay protection requires retained append-only `session.events`.
- **Anti-tamper, anti-replay, and explicit rejection**: Turn-2 requires a non-empty `function_call_id`, compares digests in constant time (`hmac.compare_digest`) against both any client-supplied digest and the Turn-2 validated call arguments, rejects replays via bounded FIFO `_resolved_confirmations` (capacity `1,024`) and strictly-later `session.events` `FunctionResponse` inspection (`deny` / `confirmation_mismatch`), and fails closed on `confirmed=False` (`deny` / `approval_rejected`).

### 5. Offline CI & Secret Hygiene

- Core tests block network sockets (`tests/conftest.py`) and strip `GEMINI_API_KEY`.
- Optional live `Cassette` recording (`scripts/record_cassettes.py --live`) enforces a hard `<= $10.00` spend cap and runs atomic secret sanitization (`tiergate.recorder.sanitize_value` / `scan_for_secrets`) before writing JSON.

## Out of Scope

- Host workstation security, secret storage, or key rotation for operator-supplied `GEMINI_API_KEY` values.
- Downstream side effects inside user-implemented tool functions if invoked outside the `Policy Gate` callback seam.
