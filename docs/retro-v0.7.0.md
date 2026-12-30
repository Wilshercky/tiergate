# tiergate v0.7.0 Engineering Retrospective (Spec PR #89 through M30)

Date: 2026-12-30

## 1. Delivery Progression (Epic `#84`)

`tiergate v0.7.0` (epic `#84`) eliminates hand-authoring friction for declarative `Policy Document`s and completes local MCP protocol coverage by shipping `Policy Scaffolder` (`tiergate init`), `Declarative Policy Test` (`tiergate test`), single-round `2026-07-28` SEP-2322 `Continuation Elicitation`, and opt-in MCP Resources & Prompts policies with metadata-aware `Response Quarantine`, while preserving `0` net LOC growth across all 6 frozen buckets (`core`, `context`, `graph`, `meta`, `policies`, `adapters/adk`), keeping `src/tiergate/policy.py` and `src/tiergate/grader.py` byte-identical, keeping `uv.lock` at `46` core packages (`0` `google-adk`, `0` `mcp`, `0` `opentelemetry*`), keeping `AuditEventKind` unchanged at 6 values, and preserving `460/460` `v1`+`v2` `Run Trace` hashes:

| PR | Milestone / Issue | Merge Commit | Scope & Outcome |
| --- | --- | --- | --- |
| `#89` | Spec & ADR-0009 (`#84`) | `e06e1de7` | Locked `D1`-`D12`, appended canonical terms #21-#23 (`Policy Scaffolder`, `Declarative Policy Test`, `Continuation Elicitation`) to `GLOSSARY.md`, authored `ADR-0009` and `docs/specs/v0.7.0-onboarding-mcp-completeness.md`, and closed Round-1 (`B1`-`B6`, `N1`-`N11`) plus Round-2 (`R2-1`, `R2-2`, `R2-4`-`R2-10`) spec review findings before opening `M27`-`M30`. |
| `#90` | M27 (`#85`) | `343e4c1e` | Registered 13-bucket LOC ceilings and AST guards (`[policy-tools-isolation]`, `[mcp-ext-isolation]`, assigned-alias dynamic-import tracking) in `scripts/check_harness.py`, shipped shared pure SDK-free `src/tiergate/guard/surfaces.py` (`PolicyBundle`, canonical URI matcher `B1`, omitted optional non-nullable args `B2` with `0` `policies/` growth), implemented offline `tiergate init --from-tools-json` (`B6`, `N8`) and `tiergate test` (`N11`), and closed Round-1 blockers `B1`-`B2` and nits `N1`-`N3`, `N5`-`N6`. |
| `#91` | M28 (`#86`) | `dbc1768a` | Closed PR `#90` `R2-1` nullable `anyOf` enum carry-forward, shipped live stdio `tiergate init -- <cmd>` (lazy `proxy` import, bounded `<= 5.0s` teardown, `0` orphan PIDs, `N6` scheme/prompt filtering), implemented opt-in MCP Resources & Prompts enforcement + metadata-aware `Response Quarantine` in `src/tiergate/mcp_ext/` (always-registered `resources/templates/list`, `max_resource_bytes`, `_meta` clearing, `ttl_ms=0`/`cache_scope="private"` reset, raw + percent-decoded `uri`/`mimeType` taint scan, dual-major error sanitization, shared `GuardSession` audit latch), and closed Round-1 blocker `B1` and nits `N1`-`N6`. |
| `#92` | M29 (`#87`) | `cdc9cd45` | Shipped single-round `2026-07-28` SEP-2322 `InputRequiredResult` `Continuation Elicitation` in `src/tiergate/mcp_ext/elicitation.py` (`session.client_capabilities` form gate, stdlib HMAC-SHA256 `request_state`, `256`-entry `asyncio.Lock` single-use table, one-time eviction & shutdown sweep, `-32602` vs `internal_error` split, upstream `InputRequiredResult` rejection across `RuntimeError` and `pydantic.ValidationError`), added PR `#91` `D1` shared audit latch proxy test, synced `mcp_ext <= 950`, and closed Round-1 blocker `B1` and nits `N1`-`N4`. |
| `#93` (Draft) | M30 (`#88`) | Release prep | Shipped zero-key `examples/v070_onboarding_mcp_quickstart.py` (+ export/policy/cases) and offline smoke tests (`0 skipped`); synced `README.md`, `SECURITY.md`, `CODING_STANDARDS.md`, and `tests/test_readme_benchmarks.py` (closing PR `#92` `N5`, documenting `R2-9`/`R2-10` URI scope limits and HITL approval-card UX guidance, validating desktop JSON snippets against CLI flags); bumped `0.6.0 -> 0.7.0` (`0` net LOC delta across all 13 buckets); authored `docs/audit-v0.7.0.md` and `docs/retro-v0.7.0.md`; verified full offline & dual-major matrix; Opus 5.6 Round-1 blind release review returned `PASS WITH NITS` (`0` blockers, `N1`-`N4` resolved). |

## 2. High-Value Blind-Review Learnings (`#89`-`#93`)

Keeping every milestone in **Draft PR until blind adversarial review returns PASS** caught subtle spec, URI canonicalization, SDK wire-validation, and cross-surface audit defects before merge:

- **Spec PR `#89` (Round 1 `B1`-`B6`, `N1`-`N11`; Round 2 `R2-1`, `R2-2`, `R2-4`-`R2-10`)**:
  - Replaced open-ended JSON Schema trigger lists with a strict closed-world allowlist plus per-tool `loads_policy_bundle` dry-run degradation (`B6`, `N8a`), unified URI canonicalization in one pure SDK-free `src/tiergate/guard/surfaces.py` rejecting any `%` percent-encoding (`B1`, `B3`, `B4`), designed `B2` omitted optional non-nullable argument stripping in `guard/` without touching `policies/`, and pinned `ttl_ms=0`/`cache_scope="private"` reset (`R2-1`) and raw + percent-decoded `uri`/`mimeType` scanning (`R2-2`) before implementation started.
- **M27 PR `#90` (Round 1 `B1`-`B2`, `N1`-`N3`, `N5`-`N6`; carry-forward `R2-1`)**:
  - Enforced explicit `null` rejection directly inside compiled Pydantic field validators so ADK callbacks, `ToolGuard`, `Policy CLI`, and `TiergateMcpGate` all fail closed uniformly, handled lone surrogates in `evaluate_prompt` (`schema_violation`), split URI `#` fragments before `?` queries, and caught the `R2-1` nullable `anyOf` enum edge case closed cleanly in M28 (`#91`).
- **M28 PR `#91` (Round 1 `B1`, `N1`-`N6`; carry-forward `D1`)**:
  - Wired `SurfaceProxyAdapter` to share `ToolGuard`'s active `GuardSession` so audit sink failures latch fail-closed across tools, resources, and prompts in both directions with one strictly monotonic event sequence (`B1`), added `image`/`audio` `mimeType` taint scanning under `--allow-binary-responses` (`N2`), hardened malformed `@` URI audit redaction (`N3`), preserved top-level list extras when quarantine is OFF (`N5`), and hardened `SIGINT`/`SIGTERM` teardown in live `tiergate init` (`N1`).
- **M29 PR `#92` (Round 1 `B1`, `N1`-`N4`; deferred `N5` closed in M30)**:
  - Caught that `mcp 2.4.1` handshake-era upstream sessions can raise `pydantic.ValidationError` (not only `RuntimeError`) when an upstream server returns an unsolicited `InputRequiredResult`, adding targeted `_is_ir_exc` handling across both quarantine OFF and ON without swallowing unrelated schema errors (`B1`).
  - Paired tool-name mutation `HITL_RESOLVED` events under the pending `ent.tool_name` (`N3`), verified Round-2 audit latch recovery (`N1`) and clean result `_meta` stripping (`N2`), and closed `N5` (`README.md` and `SECURITY.md` prose sync) cleanly in M30.
- **M30 PR `#93` (Opus 5.6 Round-1 blind release review: `PASS WITH NITS`, `0` blockers, `N1`-`N4` resolved)**:
  - Caught superseded `ADR-0008` LOC ceilings and handshake-era-only Elicitation wording in `CODING_STANDARDS.md` (`N1`), added exact reproducible recipes for the `460/460` trace parity digest and raw `make demo` stdout SHA-256 (`N2`), aligned `examples/v070_policy.json` and `examples/v070_tools_export.json` on optional `api_key` without default injection and `cursor`/`reason` length caps (`N3`), and documented the in-process `_make_demo_sdk` boundary in `examples/v070_onboarding_mcp_quickstart.py` (`N4`).

## 3. Process Notes & Engineering Discipline

- **Single-source-of-truth surface evaluation**: Housing `canonicalize_uri`, `evaluate_resource`, and `evaluate_prompt` in pure SDK-free `src/tiergate/guard/surfaces.py` (`guard 960/960`) guaranteed that `tiergate validate`, `tiergate test`, and `tiergate mcp-proxy` enforce identical URI and prompt rules with zero drift.
- **Dual-major offline verification (`mcp 1.30.0` + `mcp 2.4.1`)**: Testing every milestone against real cached `mcp 1.30.0` and `mcp 2.4.1` subprocesses (`0 skipped`, `0` orphan child PIDs) exposed real SDK wire differences (camelCase vs snake_case, `AnyUrl` trailing-slash and `..` normalization, `ttl_ms=0`/`cache_scope="private"` vs `None` content dropping, `clientInfo`-less `2026-07-28` clients, and `-32602` pre-handler rejections) that unit mocks alone would have missed.
- **Strict 13-bucket LOC & lockfile hygiene**: All 13 buckets landed within `ADR-0009` ceilings with `0` net LOC growth in all 6 frozen buckets (`core`, `context`, `graph`, `meta`, `policies`, `adapters/adk`) and `0` LOC growth in M30 (`src/tiergate/` changed by 1 version string only). `UV_PYTHON=3.12` kept `uv.lock` at `46` packages with a strict 1-line `0.6.0 -> 0.7.0` diff.

## 4. Copy-Pasteable `v0.7.0` GitHub Release Notes

````markdown
## tiergate v0.7.0: Policy Onboarding CLI, 2026-07-28 Continuation Elicitation & Opt-In MCP Resources and Prompts

`tiergate v0.7.0` removes hand-authoring friction for declarative `Policy Document`s and completes local MCP protocol coverage with `tiergate init`, `tiergate test`, single-round `2026-07-28` SEP-2322 `Continuation Elicitation`, and opt-in MCP Resources & Prompts policies with metadata-aware `Response Quarantine`, all with zero new core runtime dependencies.

### Highlights

- **Fail-closed `Policy Scaffolder` (`tiergate init`)**:
  - Scaffold valid `schema_version: 1` JSON or anchor-free YAML `Policy Document`s from offline JSON exports (`--from-tools-json <path>`) or live local stdio MCP servers (`-- <cmd> [args...]`, `argv`-only, zero client capabilities, bounded `<= 5.0s` teardown).
  - Defaults discovered rules to `deny` (`--default-verdict deny|require_approval`, never `allow`), enforces a strict closed-world JSON Schema allowlist plus per-tool loader dry-run degradation (degrading unmapped keywords such as `format`, `const`, `multipleOf`, `$ref`, over-deep `> 16`-level schemas, or reserved attribute names individually to `deny` with `args: {}` and a `stderr` warning), maps optional non-nullable properties to `required: false` without widening to `nullable: true`, and supports opt-in `--include-resources` and `--include-prompts` stubs.
- **`Declarative Policy Test` runner (`tiergate test`)**:
  - Run `schema_version: 1` JSON/YAML policy test suites (`tiergate test --policy <path> --cases <path> [--json]`) across `tool`, `resource`, and `prompt` surfaces through the same `guard` and `guard/surfaces.py` evaluators used at runtime, with explicit `expect_unverified_text: null` absence assertions and deterministic exit codes (`0` all pass, `1` assertion failure, `2` usage/policy/cases/I/O error).
- **Single-round `2026-07-28` SEP-2322 `Continuation Elicitation` (`--enable-elicitation`)**:
  - Preserves `v0.6.0` handshake-era (`<= 2025-11-25`) `session.elicit_form(...)` support while adding `2026-07-28` `InputRequiredResult` continuation round-trips.
  - Reads `session.client_capabilities` directly (supporting compliant clients omitting optional `clientInfo`), mints opaque per-process stdlib HMAC-SHA256 `request_state` tokens (`tg1.` prefix, zero `cryptography` dependency) backed by an `asyncio.Lock` bounded `256`-entry single-use table with eviction and shutdown sweep, verifies Round-2 retries in constant time against monotonic TTL + UTC skew, `call_sha256`, and strict `{"confirm": True}`, and rejects unsolicited upstream `InputRequiredResult` responses fail-closed.
- **Opt-in MCP Resources & Prompts policies + metadata-aware `Response Quarantine`**:
  - Additive optional `resources` and `prompts` sections on `schema_version: 1` `Policy Document`s (`PolicyBundle` / `load_policy_bundle`, 100% backwards-compatible with `load_tool_policy`), closed by default when omitted.
  - Single canonical URI matcher in `guard/surfaces.py` rejecting `%` percent-encoding, non-ASCII, `//`, `.`/`..`, `\`, and `file:///`, always-registered `resources/templates/list` (returning `[]` when `allow_templates: false`), `max_resource_bytes` enforcement, prompt argument taint scanning and omitted-optional handling, dual-major upstream error sanitization (`mcp 1.30.0` & `2.4.1`), metadata-aware `Response Quarantine` (`_meta` clearing, `ttl_ms=0` + `cache_scope="private"` reset, raw + percent-decoded `uri`/`mimeType` taint scan, `0` LOC growth in `context/`), and unchanged 6 `AuditEventKind` values using redacted `resource:` / `prompt:` prefixes.
- **Zero-key `v0.7.0` quickstart**:
  - `examples/v070_onboarding_mcp_quickstart.py` (+ `examples/v070_tools_export.json`, `examples/v070_policy.json`, `examples/v070_policy_tests.json`) exercising `init`, `validate`, `test`, opt-in Resources & Prompts, `Response Quarantine`, `2026-07-28` `Continuation Elicitation`, and `0o600` JSONL auditing with zero API keys or network calls.

### Install

```bash
pip install tiergate          # Core + Policy CLI (init/validate/simulate/test) + ToolGuard
pip install "tiergate[yaml]"  # + YAML Policy Document & test cases support (PyYAML>=6.0)
pip install "tiergate[mcp]"   # + Live init, Stdio MCP Proxy & TiergateMcpGate (mcp>=1.0, verified on 1.30.0 & 2.4.1)
pip install "tiergate[adk]"   # + Google ADK plugin integration (google-adk>=1.14.0)
```

### Stability & Verification Guarantees

- Core runtime dependencies unchanged (`pydantic>=2.0`, `google-genai>=1.0`); `uv.lock` unchanged at `46` packages (`0` `google-adk`, `0` `mcp`, `0` `opentelemetry*`).
- Zero net LOC growth across `core`, `context`, `graph`, `meta`, `policies`, and `adapters/adk`; all 13 `ADR-0009` buckets within ceiling.
- Immutable optimizer SHA-256 locks (`policy.py`, `grader.py`) and `460/460` `v1`+`v2` `Run Trace` hashes byte-identical.
- Full verification details in `docs/audit-v0.7.0.md`.
````

## 5. `v0.7.0` Release Checklist

- [x] Ship zero-key `examples/v070_onboarding_mcp_quickstart.py` (+ export/policy/cases) and offline smoke tests in `tests/test_quickstarts.py` (`0 skipped`).
- [x] Sync `README.md`, `SECURITY.md`, `CODING_STANDARDS.md`, and `tests/test_readme_benchmarks.py` (13-bucket LOC table, `tiergate init`/`test`, PR `#92` `N5`, `R2-9`/`R2-10` URI scope limits, HITL approval-card UX guidance, desktop JSON snippet CLI flag validation, `0.7.x` security assertions).
- [x] Bump version `0.6.0 -> 0.7.0` in `pyproject.toml`, `src/tiergate/__init__.py` (`0` net LOC delta), and 1-line `uv.lock` (`46` packages).
- [x] Pass `make sync`, `make check`, `make gate` (`PASS`, `460/460`), `make demo` x2 byte-identical, `pre-commit` (`5/5`), `python -I` import isolation (`6/6`), `uv build --offline` + `twine check --strict` + 2-dep smoke, and offline disposable-venv matrix (`mcp==1.30.0`, `mcp==2.4.1`, `PyYAML`, `google-adk`, `0 skipped`, `0` orphan PIDs).
- [x] Author `docs/audit-v0.7.0.md` and `docs/retro-v0.7.0.md` with exact provenance, clean-room scan, and zero em/en dashes.
- [x] Complete Opus 5.6 Round-1 blind release review on PR `#93` (`PASS WITH NITS`, `0` blockers; `N1`-`N4` resolved in Round-1 polish commit).
- [ ] Confirm final CI `check` green on PR `#93`, promote PR ready, and merge to `main`.
- [ ] Operator post-merge: tag `v0.7.0`, publish wheel/sdist to PyPI, and publish GitHub Release using §4 notes above.
