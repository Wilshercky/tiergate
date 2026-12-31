# Coding Standards

Review-only judgement rules for `tiergate`. Every rule below applies to every diff; mechanical guards enforced by `ruff`, `pyright`, `scripts/check_cleanroom.py`, and `scripts/check_harness.py` are intentionally omitted.

## Domain Vocabulary (`GLOSSARY.md`)

Use the 23 canonical domain terms in code, types, tests, and docs. Replace avoided synonyms on sight:

| Canonical Term | Avoided Synonyms |
| --- | --- |
| `Stage` | layer, step, node |
| `Tier` | model class, bucket |
| `Policy Gate` | guardrail, filter, check |
| `Scenario` | test case, fixture, prompt |
| `Run Trace` | log, transcript |
| `Cassette` | mock, snapshot |
| `Ablation Profile` | variant, experiment, config (only as an `Ablation Profile` synonym; declarative `Tier` model-mapping configuration is allowed) |
| `Context Source` | origin, provider, metadata |
| `Context Projection` | prompt builder, trimmer, window |
| `Subtask` | child job, worker step, node |
| `Task Graph` | workflow tree, pipeline, plan DAG |
| `Meta-Harness` | self-improving agent, auto-prompter, prompt optimizer |
| `Harness Candidate` | hyperparameters, config, preset |
| `Tool Policy` | policy profile, policy pack, rule set, allowlist config |
| `Audit Event` | audit log, telemetry event, trace line |
| `Policy Document` | policy config, rule file, policy pack |
| `Tool Guard` | tool middleware, interceptor, policy wrapper |
| `Policy CLI` | admin tool, policy runner, CLI wrapper |
| `Stdio MCP Proxy` | proxy daemon, HTTP gateway, middleware server |
| `Response Quarantine` | output sanitizer, response filter, prompt cleaner |
| `Policy Scaffolder` | policy generator, auto-allow wizard, schema converter |
| `Declarative Policy Test` | policy spec test, golden fixture, compliance script |
| `Continuation Elicitation` | stateless prompt retry, callback token, session resume |

## Architecture Invariants (`ADR-0001`, `ADR-0002`, `ADR-0003`, `ADR-0004`, `ADR-0005`, `ADR-0006`, `ADR-0007`, `ADR-0008`, `ADR-0009`)

- **Standalone core**: Keep routing, `Policy Gate`, and evaluation logic in core `src/tiergate/` (outside `adapters/`) behind the narrow `ProviderClient` protocol. ADK callbacks and plugins stay thin wrappers under `src/tiergate/adapters/adk/`.
- **Config-driven `Tier` slots**: Resolve concrete model IDs from `Tier` slot configuration (`fast`, `balanced`, `frontier`). Keep concrete model names out of `Stage` and routing logic.
- **Deterministic-first CI gating**: Drive headline pass rates and regression gates solely from deterministic assertions over offline `Cassette` `Replay`. Keep any optional LLM-judge rubric strictly non-gating and reported separately.
- **Personal-key recording boundary**: Restrict live provider calls to explicit opt-in recording using a local `GEMINI_API_KEY` within the `<= $10` spend cap, sanitized before writing `Cassette` files.
- **Immutable optimizer boundary (`ADR-0003`, `ADR-0004`)**: Restrict `Meta-Harness` strictly to declarative `Harness Candidate` parameters promoted solely to versioned JSON artifacts; verify SHA-256 digests of `policy.py` and `grader.py` before and after every optimization run and fail closed on any drift.
- **Deterministic sequential `Task Graph` (`ADR-0004`)**: Execute multi-`Subtask` graphs sequentially in Kahn topological order (`max_depth = 2`, `max_subtasks = 4`, cycle rejection), preserving the flat `Plan -> Execute` fast path for single-unit work, halting on `Policy Gate` `deny`, and skipping downstream dependents on `require_approval` or fault.
- **Zero-ADK `Tool Policy`, chained results & server-bound HITL (`ADR-0005`)**: Isolate user-defined `Tool Policy` models and evaluation in zero-`google-adk` `src/tiergate/policies/` (`<= 600` LOC) without modifying frozen `src/tiergate/policy.py`; runtime-gate `ChainedToolResult` strictly inside `as_google_adk_plugin()`; verify opt-in HITL resumes solely against trusted server-side SHA-256 digests (`session.events` first, FIFO pending/resolved caches second) with zero ADK `session.state` mutations.
- **Standalone zero-ADK, zero-OTel `Audit Event` package & `v0.4.0` ADK boundaries (`ADR-0006`, `ADR-0008` LOC delta)**: Isolate `Audit Event` models, secret-key redaction, static `REASON_CODE_DEFAULT_DETAILS`, read-back formatting, and sinks (`0o600` JSONL, lazy OTel) in zero-`google-adk`, zero-`opentelemetry` `src/tiergate/audit/` (`<= 500` LOC per `ADR-0008`); forbid static `opentelemetry` imports everywhere across `src/tiergate/`, and forbid literal dynamic `opentelemetry` imports everywhere except the single lazy `importlib.import_module("opentelemetry.trace")` call inside module-level `def _load_otel_trace()` in `src/tiergate/audit/sinks.py`, keeping `0` `google-adk` and `0` `opentelemetry` entries in core `uv.lock`. Enforce Turn-1 audit-before-publish, microsecond-normalized HITL TTL + `5.0s` future clock-skew checks (`CONFIRMATION_EXPIRED`), taint-independent `inv.audit_failed_error` latching under `audit_fail_closed=True`, and opt-in `before_model_callback` model-tier routing (`Stage.VERIFY >= balanced`, stage-drift guard, zero `session.state` writes) within `adapters/adk/ <= 2,530` LOC (`v0.5.1` owner-approved delta from `ADR-0006` `2,500` LOC).
- **Declarative `Policy Document`, standalone `Tool Guard`, and in-process MCP gate (`ADR-0007`, `v0.5.1` delta, superseded LOC ceilings updated in `ADR-0009`)**: Keep core `[project.dependencies]` strictly `pydantic>=2.0` and `google-genai>=1.0` with atomic optional extras `adk`, `yaml`, and `mcp` (no `[all]` meta-extra) and `0` `google-adk`, `0` `mcp`, and `0` `opentelemetry*` entries in `uv.lock` (`pyyaml` dev-only via `pre-commit`; always run `UV_PYTHON=3.12 make sync`). Isolate data-only `schema_version: 1` `Policy Document` loading (stdlib JSON + strict `SafeLoader` `MappingNode` YAML) and standalone `Tool Guard` enforcement (`"<invalid>"` runtime `tool_name` normalization, redacted `ApprovalRequest` TTL, pinned `guard.session(...)` cleanup with zero latch eviction) in zero-`google-adk`, zero-`mcp`, zero-`opentelemetry` `src/tiergate/guard/` (`<= 980` LOC per `ADR-0009`, superseding `ADR-0008` `780`), restricting lazy `yaml` solely to a single `importlib.import_module("yaml")` call inside module-level zero-arg `def _load_yaml_module()` in `src/tiergate/guard/loader.py` (`[yaml-isolation]`). `v0.5.0` made `0` edits to `src/tiergate/policies/`; as an explicit `v0.5.1` delta, `ToolRule` adds opt-in display-only `unverified_text_arg_keys` and serialized-alias resolution (`resolved_unverified_text_arg_keys`) within `policies/ <= 600` LOC. Isolate in-process MCP wrapping (`TiergateMcpGate` independent cross-boundary `1 / 1 / 2 / 0` enforcement, redacted `CallToolResult(isError=True)`, `list_tools()` filtering) in zero-`google-adk`, zero-`opentelemetry`, zero-`yaml` `src/tiergate/adapters/mcp/` (`<= 680` LOC per `ADR-0009`, superseding `ADR-0008` `650`), forbidding static and eager module-level/class-body dynamic `mcp` imports (`[mcp-isolation]`).
- **Zero-code stdlib `Policy CLI`, `Stdio MCP Proxy`, and opt-in MCP `Response Quarantine` (`ADR-0008`, extended and superseded where noted by `ADR-0009`)**: Register one zero-new-dependency stdlib-`argparse` console script (`tiergate = "tiergate.cli:main"`) inside `src/tiergate/cli/` (`<= 680` LOC per `ADR-0009`, superseding `ADR-0008` `600`) guarded by `[cli-isolation]` (allowing strictly `stdlib`, `core`, `guard`, `audit`, `policies`, `policy_tools` per `ADR-0009`, and lazy function-scoped `proxy` inside `mcp-proxy` dispatch only; forbidding `google.adk`, `opentelemetry`, direct `yaml`, and direct `mcp`). Isolate the local `argv`-only `Stdio MCP Proxy` in `src/tiergate/proxy/` (`<= 740` LOC per `ADR-0009`, superseding `ADR-0008` `700`) guarded by `[proxy-isolation]` (allowing function-scoped lazy `mcp`; forbidding static and eager module-level/class-body dynamic `mcp`, plus all `google.adk`, `opentelemetry`, and `yaml` imports; reserving `stdout` strictly for MCP JSON-RPC frames and failing closed with exit `2` on `> 4 MiB` oversized client frames). Scope opt-in client-boundary `Response Quarantine` to `TiergateMcpGate.wrap_client_session` (returning distinct `tiergate_response_blocked: true` / `upstream_executed: true` post-execution payloads and leaving clean `structuredContent` unmodified for `outputSchema`) plus opt-in `resources/read` and `prompts/get` in `src/tiergate/mcp_ext/` (`ADR-0009`). `ADR-0008`'s handshake-era-only (`<= 2025-11-25`) MCP Elicitation scope is superseded by `ADR-0009`, which preserves handshake-era (`<= 2025-11-25`) support while adding single-round `2026-07-28` SEP-2322 `Continuation Elicitation` (still failing closed on URL-only or non-form clients). Keep `pyproject.toml` `[project.dependencies]` strictly `pydantic>=2.0` and `google-genai>=1.0`, `uv.lock` at `46` packages (`0` `google-adk`, `0` `mcp`, `0` `opentelemetry*`), `0` net LOC growth in `core`, `context`, `graph`, `meta`, `policies`, and `adapters/adk`, unchanged `policy.py`/`grader.py` SHA-256 locks, and `460/460` `Run Trace` parity.
- **Policy onboarding CLI, shared surface evaluators, `2026-07-28` `Continuation Elicitation`, and 13-bucket isolation (`ADR-0009`)**: Keep `Policy Document` on `schema_version: 1` with additive optional `resources` and `prompts` sections while preserving `load_tool_policy(...) -> ToolPolicy` compatibility alongside `PolicyBundle` / `load_policy_bundle(...)` and one pure SDK-free `src/tiergate/guard/surfaces.py` inside `src/tiergate/guard/` (`<= 980` LOC, supporting omitted optional non-nullable args with `0` net LOC growth in `src/tiergate/policies/`). Isolate `Policy Scaffolder` (`tiergate init`, closed-world JSON Schema allowlist) and `Declarative Policy Test` (`tiergate test`) inside `src/tiergate/policy_tools/` (`<= 760` LOC, `[policy-tools-isolation]`: forbids `google.adk`, `tiergate.adapters.adk`, `tiergate.mcp_ext`, `opentelemetry`, static/eager `mcp`/`yaml`/`proxy`, and dangerous shell/eval calls) and isolate opt-in MCP Resources & Prompts + `Response Quarantine` (`0` LOC growth in `src/tiergate/context/`) and single-round `2026-07-28` SEP-2322 `Continuation Elicitation` (stdlib HMAC-SHA256 `request_state`, bounded `256`-entry single-use table, shutdown sweep, upstream `allow_input_required=False`) in `src/tiergate/mcp_ext/` (`<= 1,020` LOC, `[mcp-ext-isolation]`, including runtime `schema_sha256` rug-pull enforcement in `tiergate mcp-proxy` via `SchemaPinGuard`). Extend `[cli-isolation]` (`src/tiergate/cli/` `<= 680` LOC) to allow `tiergate.policy_tools` while keeping `mcp_ext` forbidden, maintain `adapters/mcp/ <= 680` LOC and `proxy/ <= 740` LOC with `0` net LOC growth in all 6 frozen buckets, and keep `AuditEventKind` unchanged at 6 values.

## Boundaries & Fail-Closed Defaults

- **Fail-closed `Policy Gate`**: Return `deny` or `require_approval` whenever tool arguments, schemas, or permissions are missing, malformed, or ambiguous. Only explicitly validated tool calls return `allow`.
- **Deep-immutable boundary payloads**: Validate boundary payloads (`Scenario`, `Run Trace`, `Policy Gate` verdicts, `Cassette` entries, `Ablation Profile`) at ingestion and freeze nested containers (`tuple`, read-only mappings) so `RunTrace` and `Cassette` never share mutable `dict` or `list` references.
- **Bounded fault handling**: Cap provider retry loops (`429` and malformed JSON) with explicit limits and record retry counts in the `Run Trace`.

## Single Testing Seam

- **Test at the seam**: Exercise behavior through the public `Harness` and `ProviderClient` `Replay` seam, asserting observable verdicts and `Run Trace` outputs rather than private helpers.
- **Independent worked literals**: Assert against hand-worked expected literals or spec contracts. Reject tautological assertions that recompute expectations with the same logic as the code under test.
- **Zero internal mocks**: Supply deterministic `Cassette` `Replay` inputs at the `ProviderClient` boundary instead of mocking internal collaborators.

## Lean Core (`ponytail` Discipline)

- **Smallest complete change**: Solve the target issue cleanly within the `ADR-0003` / `ADR-0005` / `ADR-0006` / `ADR-0007` / `ADR-0008` / `ADR-0009` 13-bucket per-module code-LOC ceilings (`core <= 2,520`, `context/ <= 600`, `graph/ <= 600`, `meta/ <= 700`, `policies/ <= 600`, `audit/ <= 500`, `adapters/adk/ <= 2,530`, `guard/ <= 980`, `adapters/mcp/ <= 680`, `cli/ <= 680`, `proxy/ <= 740`, `policy_tools/ <= 760`, `mcp_ext/ <= 1,020`). Delete speculative abstractions, unused hooks, pass-through wrappers, and unrequested configuration flags.
- **One reason to change**: Keep modules shallow, cohesive, and inspectable in ten minutes; reject premature plugin registries or framework indirection.
