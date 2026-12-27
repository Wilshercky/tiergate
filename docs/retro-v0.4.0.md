# tiergate v0.4.0 Engineering Retrospective (Spec PRs #51–#52 through M18)

Date: 2026-12-27

## 1. Delivery Progression (Epic `#53`)

`tiergate v0.4.0` (epic `#53`) closed four production gaps surfaced by Google ADK Discussion `#8998` and `docs/retro-v0.3.0.md` §4 — adding server-bound HITL confirmation TTL & secret-redacted Turn-1 read-back, a standalone zero-ADK/zero-OTel `Audit Event` package (`src/tiergate/audit/`), and opt-in `before_model_callback` model-tier routing — while keeping `src/tiergate/policy.py` and `src/tiergate/grader.py` byte-identical, core `uv.lock` at `46` packages (`0` `google-adk`, `0` `opentelemetry*`), and `v1`+`v2` `Run Trace` hashes `460/460` unchanged:

| PR | Milestone / Issue | Scope & Outcome |
| --- | --- | --- |
| `#51`–`#52` | Spec & ADR-0006 | Locked 11 design decisions (`Q1`–`Q11`), added canonical 15th term **`Audit Event`** to `GLOSSARY.md`, authored `ADR-0006` and `docs/specs/v0.4.0-hitl-audit-routing.md`, and resolved 8 blockers (`B1`–`B8`) + 15 nits (`N1`–`N15`) across 3 blind review rounds before opening `M15`–`M18`. |
| `#58` | M15 (`#54`) | Added `PolicyReasonCode.CONFIRMATION_EXPIRED` in `src/tiergate/models.py` (`core` `2,501 / 2,520` LOC), registered `audit <= 400` and `adapters/adk <= 2,500` in `scripts/check_harness.py`, added scope-aware AST `[otel-isolation]` across all `src/tiergate/` packages, and aligned `CODING_STANDARDS.md` + `README.md`. |
| `#59` | M16 (`#55`) | Implemented standalone zero-ADK, zero-OTel `src/tiergate/audit/` (`397 / 400` LOC): frozen `AuditEvent` (`extra="forbid"`, `to_otel_attributes()` with `gen_ai.tool.name`/`gen_ai.request.model`), static `REASON_CODE_DEFAULT_DETAILS`, exact integer-microsecond UTC helpers, 9-substring redaction + canonical read-back formatter, `InMemoryAuditSink`, `0o600` thread-safe `JsonlAuditSink`, lazy-import `OtelSpanAuditSink`, and `CompositeAuditSink`. |
| `#60` | M17 (`#56`) | Wired HITL Confirmation TTL (`PendingConfirmation`, Turn-1 audit-before-publish, 10-step Turn-2 chain, `5.0s` future clock-skew guard, canonical redacted read-back + `hitl_hint_formatter`), unified `AuditEvent` emission + taint-independent `inv.audit_failed_error` latch + `AdkRunSummary.audit_events`, and opt-in `before_model_callback` model-tier routing (`Stage.VERIFY >= balanced`, risk escalation, `partial=True` preservation, stage-drift guard) inside `adapters/adk` (`2,498 / 2,500` LOC), verified across dual disposable ADK venvs. |
| M18 | M18 (`#57`) | Delivered `examples/adk_hitl_audit_quickstart.py` + offline smoke tests (`0`-byte stderr, empty `session.state`), synced `README.md`, `SECURITY.md`, `CODING_STANDARDS.md`, and `tests/test_readme_benchmarks.py`, bumped package + 1-line `uv.lock` to `0.4.0`, verified `uv build` + `twine check --strict`, dual wheel-install ADK venvs (`192 passed` each), `460/460` trace parity, `make demo` x2 byte-identity, and full git-history audit (`docs/audit-v0.4.0.md`). |

## 2. High-Value Blind Review Catches (`Draft-PR-until-Astra-PASS`)

Running every milestone through a **Draft PR until blind adversarial review returns PASS** workflow caught subtle fail-open and state-leak bugs before merge:

- **Spec PRs `#51`–`#52` (3 review rounds: `B1`–`B8`, `N1`–`N15`)**: Caught eight design flaws prior to coding — notably Turn-1 audit-before-publish ordering (preventing unaudited confirmations from entering `session.events`), separating taint-independent `inv.audit_failed_error` from `inv.malformed_input_error`, preserving primary security `DENY` codes on same-call sink outages, exact integer-microsecond TTL math eliminating binary float drift, keeping `_post_verify_deny` out of `inv.pending`, null-first legacy `v0.3.2` timestamp handling, and the `before_model_callback` -> `after_model_callback` stage-drift guard.
- **M15 PR `#58` (`3882afa`)**: Tightened the AST `[otel-isolation]` guard to bind strictly to module-level `def _load_otel_trace()` in `src/tiergate/audit/sinks.py` (blocking nested-function spoofing) and traverse Python 3.12 PEP 695 `type_params` AST nodes.
- **M16 PR `#59` (`b48ef06`, `B1`–`B4` + `N1`–`N3`)**: Added `MAX_JSON_DEPTH = 64` and cyclic-container rejection to `_walk(...)` in `redaction.py`, verified full character-count writes (`written != len(payload)`) in `JsonlAuditSink`, and fixed `_load_otel_trace()` so transitive `ModuleNotFoundError` inside an installed `opentelemetry` package propagates instead of silently no-oping.
- **M17 PR `#60` (`e83b55a`)**: Caught stale `(inv.routed_stage, inv.routed_tier)` surviving when an earlier `before_model_callback` succeeded without a paired `after_model_callback` and the next `before_model_callback` failed before writing `llm_request.model`; resolved cleanly by clearing `inv.routed_stage, inv.routed_tier = None, None` at `before_model_callback` entry.

## 3. Governance, LOC Discipline & What Worked Well

- **Draft-PR-until-PASS + `Protect main` ruleset + `delete_branch_on_merge`**: Keeping PRs in Draft state until Astra blind review returned PASS and CI (`CI / check`) went green, paired with the active `Protect main` branch ruleset and automatic head-branch deletion on merge, eliminated stale remote branches and premature merges.
- **Tight `ADR-0006` LOC discipline**: All seven buckets finished strictly under budget without sacrificing clarity — `core` `2,501 / 2,520`, `audit` `397 / 400`, and `adapters/adk` `2,498 / 2,500` — while `policy.py` and `grader.py` remained byte-identical since `v0.1.1` / `v0.2.2`.
- **Zero-dependency OTel & ADK isolation**: `OtelSpanAuditSink` + AST `[otel-isolation]` + wheel-installed dual disposable venvs (`google-adk==2.17.1` and `google/adk-python#8972`) proved end-to-end runtime compatibility while keeping `uv.lock` at `46` packages (`0` `google-adk`, `0` `opentelemetry*`).

## 4. Concrete Follow-Ups for `v0.5.0`

1. **Declarative YAML/JSON `Tool Policy` loader (`v0.5.0`)**: Load versioned policy files into immutable `ToolPolicy` rules while keeping runtime core free of `pyyaml` (or scoping YAML loading to an optional extra).
2. **Framework-agnostic `@policy.guard` decorator & MCP tool-gate wrapper (`v0.5.0`)**: Expose the standalone `Tool Policy` + `Audit Event` stack outside Google ADK for plain Python agents and Model Context Protocol (MCP) servers.
3. **Upstream `ChainedToolResult` PyPI adoption**: Once `google/adk-python#8972` lands in a PyPI `google-adk` release, upgrade Env A to verify default out-of-the-box `after_tool_callback` chaining on PyPI.
4. **Post-merge `v0.4.0` live Gemini E2E & PyPI OIDC publish**: After blind review and merge of M18, run operator live Gemini E2E verification, create the annotated `v0.4.0` tag, and publish via PyPI Trusted Publishing.
