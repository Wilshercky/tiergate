# tiergate v0.3.0 Engineering Retrospective (Spec PR #39 through M14)

Date: 2026-12-26

## 1. Delivery Progression (Epic `#40`)

`tiergate v0.3.0` (epic `#40`) transformed `TiergateAdkPlugin` from a Runbook-Triage-only adapter into a drop-in, fail-closed security and observability plugin for arbitrary Google ADK applications — adding user-defined `Tool Policy`, runtime-gated `ChainedToolResult` propagation, and opt-in server-bound native ADK HITL confirmation while keeping `src/tiergate/policy.py` and `src/tiergate/grader.py` byte-identical, core `uv.lock` free of `google-adk`, and `v1`+`v2` `Run Trace` hashes 460/460 unchanged:

| PR | Milestone / Issue | Scope & Outcome |
| --- | --- | --- |
| `#39` | Spec & ADR-0005 | Locked 15 design decisions (`Q1`–`Q15`) across 3 `grill-with-docs` rounds, added canonical 14th term **`Tool Policy`** to `GLOSSARY.md`, authored `ADR-0005` and `docs/specs/v0.3.0-adk-tool-policy-hitl.md`, and resolved 5 pre-code blind-review blockers (`B1`–`B5`) and 6 nits (`N1`–`N6`) before opening any implementation issue. |
| `#45` | M11 (`#41`) | Updated `scripts/check_harness.py` (`policies <= 600` zero-ADK, `adapters/adk <= 2,200`, `core <= 2,500` unchanged), added `POLICY_DENIED`, `APPROVAL_REJECTED`, and `CONFIRMATION_MISMATCH` to `src/tiergate/models.py` (landing `core` at exactly `2,500 / 2,500` LOC with zero changes to `policy.py`), and aligned `CODING_STANDARDS.md` + `README.md` LOC tables. |
| `#46` | M12 (`#42`) | Implemented standalone zero-ADK `src/tiergate/policies/` (`537 / 600` LOC): immutable `ToolPolicy`, `ToolRule`, `ToolPolicy.from_functions()` (sync, `async def`, duck-typed `.func` wrappers, `tool_context` stripping before `get_type_hints()`, strict `extra="forbid"`), nested key+value injection scanning, `allow`-only `allow_untrusted_arg_keys` with full re-scan on predicate escalation, and deterministic sync `predicate` evaluation. |
| `#47` | M13 (`#43`) | Implemented dual-mode `TiergateAdkPlugin` (`adapters/adk` `2,126 / 2,200` LOC): adapter-local `DEFAULT_TIER_MODELS`, relaxed defaults (`scenario_id="adk-session"`), plain-text custom-mode `after_model_callback` + `Stage.EXECUTE` fallback, custom-mode `Context Guard` clash/overflow gate before Turn-2 HITL, stateless `before_tool_callback(..., policy=...)`, runtime-gated `ChainedToolResult` in `as_google_adk_plugin()`, and opt-in server-bound HITL (`src/tiergate/adapters/adk/hitl.py`) verified across dual disposable venvs (`google-adk==2.17.1` and `google/adk-python#8972`). |
| M14 | M14 (`#44`) | Delivered clean-room `examples/adk_custom_policy_quickstart.py` + offline smoke tests, updated `README.md` (runnable `v0.3.0` one-liner, source-only installs), `SECURITY.md`, `CODING_STANDARDS.md`, and `tests/test_readme_benchmarks.py`, bumped package + `uv.lock` to `0.3.0` (`0` `google-adk` entries), completed full git-history clean-room audit (`docs/audit-v0.3.0.md`), re-verified dual `google-adk` venvs + 460/460 `Run Trace` parity + `make demo` byte-identity, and prepared `v0.3.0` for blind review and post-merge operator tagging. |

## 2. High-Value Blind Review Catches & Upstream ADK Collaboration

### Pre-Code & Per-Milestone Blind Review Catches

- **Spec PR `#39` (5 pre-code blockers `B1`–`B5`)**: Blind review of the specification caught five edge cases before a line of runtime code was written: (1) defining `DEFAULT_TIER_MODELS` inside `src/tiergate/adapters/adk/` instead of importing from `scripts/` or exceeding `core <= 2,500`, (2) forbidding custom-mode `Context Guard` from consulting Runbook `ALLOWLISTED_TOOLS` or synthesizing `PlanOutput`, (3) aligning `before_model_callback` and `after_model_callback` on `Stage.EXECUTE` fallback while suppressing Runbook `VerifySummary` overflow on agents named `"verify"`, (4) closing `policy=None` `Stage.VERIFY` audit compatibility for HITL-approved calls via `inv.hitl_approved_calls`, and (5) preventing Turn-1 placeholder `FunctionResponse` events from falsely tripping Turn-2 `session.events` replay detection.
- **M12 PR `#46` (`policies/` fail-open & reserved-name catches)**: Blind review caught a fail-open path where non-string or whitespace-padded values in `target_arg_keys` could bypass ASCII identifier ambiguity checks, and tightened `ToolPolicy.from_functions()` to reject leading-underscore and `model_config` parameter names that Pydantic silently drops or misinterprets during `create_model(...)` synthesis.
- **M13 PR `#47` (dual-mode & HITL hardening)**: Verified strictly-later `session.events` `FunctionResponse` replay detection, constant-time `hmac.compare_digest` checks on both server-side and optional client-echoed digests, bounded deterministic FIFO eviction (`1,024` entries) retained across `after_run()`, and clean separation between direct plain-`dict` `after_tool_callback` returns and `as_google_adk_plugin(chain_after_tool_result=True)` wrapping.
- **M14 PR (`#44` quickstart & `uv.lock` hygiene)**: Caught `LoggingPlugin` stdout output colliding with `--json` CLI output during real `google-adk` `InMemoryRunner` verification (fixed by isolating `LoggingPlugin` stdout inside the native verification runner so `--json` remains strictly parseable) and confirmed `uv.lock` stays strictly a 1-line `0.2.2 -> 0.3.0` delta with `0` `google-adk` entries.

### Upstream `google/adk-python` Collaboration

Designing runtime-safe tool-output quarantine for `TiergateAdkPlugin` surfaced a broader composability gap in Google ADK's `PluginManager`: returning a modified `dict` from `after_tool_callback` short-circuited downstream plugins (`LoggingPlugin`, analytics plugins) and agent `after_tool_callback` hooks. Rather than patching ADK privately or hard-pinning an unreleased fork, `v0.3.0` paired runtime capability detection in `as_google_adk_plugin()` with three upstream contributions to `google/adk-python`:

- **`google/adk-python#8958`**: RFC proposing composable `after_tool_callback` chaining in `PluginManager`.
- **`google/adk-python#8972`**: Implementation PR adding opt-in `ChainedToolResult` for non-short-circuiting `after_tool_callback` chaining (verified directly in Env B at commit `0addaa72693c19e7586cd5cebde651f6cb0bf981`).
- **`google/adk-python#8988`**: Follow-up PR adopting `ChainedToolResult` in ADK's `ToolOutputClippingPlugin` so downstream plugins continue running.

## 3. What Worked Well

- **Spec-first `grill-with-docs` (`Q1`–`Q15`) + pre-code blind review**: Locking every security invariant, LOC ceiling, and dual-mode seam in `ADR-0005` and `docs/specs/v0.3.0-adk-tool-policy-hitl.md` before `M11` eliminated mid-stream rework and kept `core` at exactly `2,500 / 2,500` LOC across all four milestones.
- **Zero-ADK `src/tiergate/policies/` isolation**: Keeping `ToolPolicy`, `ToolRule`, and `from_functions()` completely free of `google.adk` imports (`537 / 600` LOC, enforced by AST in `scripts/check_harness.py`) lets any Python workflow evaluate fail-closed tool policies offline without pulling ADK's dependency tree into `uv.lock`.
- **Dual disposable-venv verification matrix**: Testing every ADK milestone against both PyPI `google-adk==2.17.1` (plain-dict fallback + real `InMemoryRunner` HITL) and `google/adk-python#8972` (`ChainedToolResult` propagation through `LoggingPlugin` and agent `after_tool_callback`) proved real runtime parity while keeping `uv.lock` at `0` `google-adk` entries.

## 4. Concrete Candidates for `v0.3.1` / `v0.4.0`

1. **ADK `before_model_callback` model-tier routing (`v0.3.1` / `v0.4.0`)**: Dynamically map `Stage` / escalation state onto `llm_request.model` using `TierModelMap` while preserving fail-closed `Policy Gate` and zero session-state mutation.
2. **Upstream `ChainedToolResult` release adoption (`v0.3.1`)**: Once `google/adk-python#8972` lands in a released PyPI `google-adk` version, update the Env A matrix target to confirm out-of-the-box chaining on PyPI without requiring a git branch.
3. **Custom `Tool Policy` declarative YAML/JSON loader (`v0.4.0`)**: Explore an optional declarative schema format for teams managing `ToolRule` declarations alongside Python callables while keeping `extra="forbid"` and zero-ADK isolation.
4. **Public visibility & PyPI distribution (`v0.4.0`, operator-gated)**: Keep `Wilshercky/tiergate` strictly `PRIVATE` and source-install only until explicit operator `UrhG §69b` clearance and release authorization.
