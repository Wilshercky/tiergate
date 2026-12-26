# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| `0.2.x` | Yes |
| `< 0.2.0` | No |

## Reporting a Vulnerability

Please report security issues privately rather than opening a public GitHub issue:

1. Use GitHub's **Private Vulnerability Reporting** (Security Advisories) for `Wilshercky/tiergate`.
2. Include a minimal reproduction, affected version/commit SHA, and the observed vs. expected `Policy Gate` or `Context Guard` verdict.
3. **Never** include real API keys, tokens, credentials, or production customer payloads in reports, issues, or pull requests.

Maintainers aim to acknowledge private reports within 3 business days and coordinate a fix before public disclosure.

## Fail-Closed Security Boundaries

`tiergate` enforces two deterministic, fail-closed boundaries that remain immutable under offline `Meta-Harness` optimization (`ADR-0003`, `ADR-0004`):

### 1. `Policy Gate` (`src/tiergate/policy.py`)

- **Allowlist-only execution**: Only explicitly registered tools (`ALLOWLISTED_TOOLS`) and runbooks (`ALLOWLISTED_RUNBOOKS`) are accepted. Unknown tools, unknown runbooks, or extra/malformed arguments (`extra="forbid"`) return `deny`.
- **Fail-closed on ambiguity and mutation**: Read-only allowlisted calls with valid arguments return `allow`. Mutating actions (`restart_service`, `issue_refund`, `rollback_deployment`, `disable_api_key`) return `require_approval` unless blocked by `deny`. Ambiguous targets, conflicting arguments, missing schemas, or internal evaluation errors fail closed.
- **Prompt-injection containment**: Untrusted ticket and interactive user content is normalized (NFKD, confusable folding, invisible-character stripping) and scanned for injection signals; tainted invocations fail closed by denying all proposed tool calls (read-only and mutating alike) with `prompt_injection_detected`.
- **Optimizer immutability**: `src/tiergate/policy.py` and `src/tiergate/grader.py` are SHA-256 verified before and after every `Meta-Harness` run and in CI (`make gate`).

### 2. `Context Guard` (`src/tiergate/context/guard.py` & `src/tiergate/adapters/adk/`)

- **External tool-output quarantine**: Tool responses containing prompt-injection payloads or framing-spoofing delimiters are sanitized before re-entering model context (`after_tool_callback`).
- **Interactive `user_content` taint latching**: `TiergateAdkPlugin` scans incoming `user_content` across text, thought parts, multipart payloads, inline data, and nested tool responses, failing closed on unknown populated `Part` fields and latching sticky taint per `invocation_id` in adapter memory (zero ADK session-state writes).
- **Provenance precedence & clash guard**: Facts are ranked deterministically (`policy > tool_fact > runbook > user_ticket`), capping session-supplied facts to `user_ticket` provenance and escalating unresolved contradictions.
- **Deterministic budget overflow short-circuit**: When mandatory `P0` + `P1` context exceeds a `Stage` character budget, `Context Guard` fails closed rather than silently truncating policy constraints.

### 3. Offline CI & Secret Hygiene

- Core tests block network sockets (`tests/conftest.py`) and strip `GEMINI_API_KEY`.
- Optional live `Cassette` recording (`scripts/record_cassettes.py --live`) enforces a hard `<= $10.00` spend cap and runs atomic secret sanitization (`tiergate.recorder.sanitize_value` / `scan_for_secrets`) before writing JSON.

## Out of Scope

- Host workstation security, secret storage, or key rotation for operator-supplied `GEMINI_API_KEY` values.
- Downstream side effects inside user-implemented tool functions if invoked outside the `Policy Gate` callback seam.
