---
status: accepted
---

# Custom Tool Policy Subpackage, Chained ADK Tool Results, and Server-Bound HITL Confirmation

For `v0.3.0`, we will turn `TiergateAdkPlugin` into a drop-in security and observability adapter for any Google ADK application without weakening `v0`–`v6` ablation parity or `Meta-Harness` auditability. Specifically, we commit to five structural boundaries:

1. **Freeze `policy.py` and isolate generic `Tool Policy` in `src/tiergate/policies/`**: Keep `src/tiergate/policy.py` and `src/tiergate/grader.py` byte-frozen under their existing SHA-256 optimizer locks, fit the three new `PolicyReasonCode` values (`POLICY_DENIED`, `APPROVAL_REJECTED`, `CONFIRMATION_MISMATCH`) inside `src/tiergate/models.py` (`2,497 -> 2,500 / 2,500` LOC), and add a separate zero-`google-adk` `src/tiergate/policies/` subpackage (`<= 600` LOC) for user-defined `Tool Policy` evaluation.
2. **Scoped module LOC adjustment with zero `google-adk` lockfile drift**: Raise the `adapters/adk/` ceiling in `scripts/check_harness.py` from `1,800` to `2,200` LOC and add `policies/ <= 600` LOC, while keeping `core <= 2,500`, `context/ <= 600`, `graph/ <= 600`, `meta/ <= 700`, and `0` `google-adk` entries in `uv.lock` (`google-adk>=1.14.0` remains an optional extra).
3. **Runtime-gated `ChainedToolResult` at the `BasePlugin` bridge**: Preserve plain `dict[str, Any] | None` returns on direct `TiergateAdkPlugin.after_tool_callback(...)` calls, and perform runtime capability detection for `ChainedToolResult` inside `as_google_adk_plugin(..., chain_after_tool_result: bool = True)` so quarantined tool outputs propagate to downstream plugins (`LoggingPlugin`, `BigQueryAgentAnalyticsPlugin`, agent callbacks) when supported (`google/adk-python#8972`) and fall back cleanly to plain `dict` on older `google-adk` releases (such as `2.17.1`) or when `chain_after_tool_result=False`.
4. **Opt-in HITL confirmation with trusted server-side SHA-256 binding**: Gate native ADK confirmation behind `enable_hitl_confirmation: bool = False` and bind Turn-2 resumes via SHA-256 of `(tool_name, canonical_validated_args)` verified strictly against trusted server-side state: `tool_context.session.events` (`requested_tool_confirmations[fc_id].payload["tiergate_call_sha256"]`) is authoritative whenever present as a sequence (an explicit empty list `[]` fails closed; malformed non-sequences fail closed), while the bounded plugin-level FIFO `_pending_confirmations[fc_id]` (`1,024`) fallback applies only when `session` or `session.events` is missing/`None` (the local cache requires a surviving plugin instance, and durable replay protection requires retained append-only `session.events`). Any client-supplied `tool_confirmation.payload` digest must match if present, and client-only payloads are never trusted.
5. **Backwards-compatible dual-mode adapter semantics**: Keep `policy=None` mode 100% backwards-compatible strict Runbook Triage (`STAGE_SCHEMAS`, `ALLOWLISTED_RUNBOOKS`, `triage` cross-validation), while `policy=ToolPolicy(...)` mode skips Runbook-Triage-only validation and accepts plain-text LLM replies (defaulting unresolved `Stage` to `Stage.EXECUTE` and `verify=None` in `AdkRunSummary`).

## Considered Options

- **Modify `src/tiergate/policy.py` in place to support custom tools**: Rejected because mutating `policy.py` breaks the `ADR-0003` / `ADR-0004` SHA-256 immutable optimizer boundary and risks silent drift across frozen `v0`–`v6` `Cassette` benchmarks.
- **Raise the `core` LOC ceiling above `2,500` LOC**: Rejected because `src/tiergate/models.py` accommodates the three new reason codes within the exact `2,500`-LOC cap, whereas expanding `core` weakens the modular inspectability discipline from `ADR-0003`.
- **Wrap `ChainedToolResult` directly inside `TiergateAdkPlugin.after_tool_callback(...)`**: Rejected because direct callers and offline unit tests expect plain `dict[str, Any] | None`, and binding the adapter method to a version-specific `google-adk` wrapper type would leak optional dependency semantics into direct invocations.
- **Trust client-echoed `tool_confirmation.payload` on HITL resume**: Rejected because ADK constructs Turn-2 `tool_confirmation` from the client's `adk_request_confirmation` function response without guaranteeing Turn-1 payload integrity; trusting client-only state would allow cross-turn argument tampering or forged approval resumes.
- **Make `google-adk` a hard dependency in `pyproject.toml` and `uv.lock`**: Rejected because `ADR-0001` keeps core `tiergate` dependency-light and 100% reproducible offline without pulling the ADK runtime tree into core CI or lockfiles.

## Consequences

- `src/tiergate/policy.py` and `src/tiergate/grader.py` keep identical SHA-256 digests, preserving `v0`–`v6` offline `Run Trace` parity and `Meta-Harness` auditability.
- `scripts/check_harness.py` enforces `policies/ <= 600` LOC (blocking `google.adk` imports) and `adapters/adk/ <= 2,200` LOC while keeping `core <= 2,500` and `0` `google-adk` entries in `uv.lock`.
- `TiergateAdkPlugin.after_tool_callback(...)` stays backwards-compatible for direct callers while `as_google_adk_plugin()` enables downstream-observability-safe quarantine on `google/adk-python#8972` runtimes and degrades cleanly on `google-adk==2.17.1`.
- Opt-in HITL confirmation fails closed against client payload spoofing, cross-turn argument modification, sticky taint bypass, and explicit `deny` overrides.
- Existing `policy=None` Runbook Triage integrations see zero behavior changes, while third-party ADK apps can adopt `TiergateAdkPlugin(policy=ToolPolicy(...))` with minimal setup.
