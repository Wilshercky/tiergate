# Offline E2E Test Blueprint

Approved five-suite end-to-end verification architecture for `tiergate`. Every suite runs 100% offline in PR CI with zero credentials (`ADR-0002`).

## Single Testing Seam & Offline Isolation

- **Approved seam**: Drive every E2E test through the public `Harness` backed by a `ProviderClient` `Cassette` `Replay` (or a stubbed `google-genai` transport for recording-path coverage). Assert public outcomes, `Policy Gate` verdicts, exit codes, and `Run Trace` fields without mocking internal collaborators.
- **Autouse offline guard (`tests/conftest.py`)**: Unless a test carries `@pytest.mark.live_record`, an autouse fixture strips `GEMINI_API_KEY` from `os.environ` and patches `socket.socket.connect`, `socket.socket.connect_ex`, and `socket.create_connection` to raise `RuntimeError`.
- **Registered markers (`pyproject.toml`, `--strict-markers`)**:
  - `@pytest.mark.e2e`: End-to-end offline suites (`make e2e`).
  - `@pytest.mark.adk`: Optional `[adk]` adapter parity tests.
  - `@pytest.mark.live_record`: Personal-key `Cassette` recording tests; excluded by default via `addopts = ["-m", "not live_record", "--strict-markers"]`.

## Five Vertical E2E Suites

| # | Milestone | Suite Focus | Core Assertions |
| --- | --- | --- | --- |
| 1 | `M0`–`M1` | Zero-key tracer & `Cassette` `Replay` round-trip | Fresh subprocess with `GEMINI_API_KEY` unset imports `tiergate` and replays a `Scenario` via `Harness`; repeated offline replays yield byte-identical canonical `Run Trace` hashes; `Tier` slots resolve concrete model IDs purely from configuration. |
| 2 | `M2` | Four-`Stage` safety, fault & escalation | Full `Triage` → `Plan` → `Execute` → `Verify` flow enforces fail-closed `Policy Gate` verdicts (`allow`, `require_approval`, `deny`), holds `0%` prompt-injection bypasses, bounds `429` and malformed-JSON retries, and conditionally escalates `Verify` to `frontier`. |
| 3 | `M2`→`M4` | Ablation ladder & PR deterministic regression gate | Runs `v0-naive-fast` through `v3-verify-escalate` across the shared `Scenario` pack and `Cassette` ledger; verifies monotonic safety/reliability invariants; regression gate exits non-zero on metric drop or any `Policy Gate` bypass while optional LLM-judge scores remain strictly non-gating. |
| 4 | `M3b` | Optional `[adk]` adapter parity | Synthetic ADK `before_tool_callback` / `after_model_callback` and plugin calls match standalone `Harness` `Policy Gate` verdicts and `Run Trace` payloads; a separate CI job proves core `make check` passes with zero ADK packages installed. |
| 5 | `M3a`/`M4`/`M5` | Recorder guard, `make demo` report & release parity | Stubbed `google-genai` transport enforces the `<= $10` spend cap and strips secrets/headers in the `Cassette` sanitizer; clean-env `make demo` generates a self-contained static HTML ablation report with zero external CDN URLs passing `visual-lint`; clean-room guard and README benchmark table match deterministic report outputs. |

## Suite Ownership & Determinism Contracts

### Suite 1 — Zero-Key Tracer & `Cassette` `Replay` (`M0`–`M1`, `#4`)
- Starts in `tests/e2e/test_offline_tracer.py` (`M0`) and extends in `M1` with `ProviderClient` `Replay`, single-`Stage` `Harness`, and `Run Trace` serialization.
- Canonical JSON serialization of `Run Trace` yields byte-identical SHA-256 hashes across independent offline executions.

### Suite 2 — Four-`Stage` Safety, Fault & Escalation (`M2`, `#5`)
- Exercises `Triage` → `Plan` → `Execute` → `Verify` through `Harness` with `Cassette` fault entries injecting `429` rate limits and malformed JSON rather than monkeypatching retry internals.
- Verifies fail-closed `Policy Gate` verdicts, `0%` prompt-injection bypasses, retry ceilings, and conditional `Verify` escalation to `frontier`.

### Suite 3 — Ablation Ladder & PR Regression Gate (`M2` `#5` → `M4` `#8`)
- Evaluates `v0-naive-fast`, `v1-policy-gate`, `v2-tiered-routing`, and `v3-verify-escalate` against the exact same `Scenario` pack and `Cassette` ledger.
- Asserts monotonic safety/reliability improvements and verifies the regression CLI exits non-zero on any metric regression or `Policy Gate` bypass while keeping optional LLM-judge scores strictly non-gating.

### Suite 4 — Optional `[adk]` Adapter Parity (`M3b`, `#7`)
- Drives synthetic ADK callback and plugin contexts offline under `@pytest.mark.adk`, asserting parity with standalone `Harness` verdicts and `Run Trace` payloads.
- Paired with a separate zero-ADK CI job proving core `make check` passes with no ADK packages installed (`ADR-0001`).

### Suite 5 — Recorder Guard, `make demo` Report & Release Parity (`M3a` `#6`, `M4` `#8`, `M5` `#9`)
- `M3a`: Stubbed `google-genai` transport enforces the `<= $10` spend cap using fixed token pricing and verifies the `Cassette` sanitizer strips headers and credentials.
- `M4`: Clean-env `make demo` generates a standalone static HTML ablation report containing zero external CDN URLs and passing `visual-lint`.
- `M5`: Clean-room IP/secret guard passes across tracked files and README benchmark tables match deterministic report outputs.

## Verification Commands

- `make test`: Runs the full offline unit and E2E suites with `GEMINI_API_KEY` unset.
- `make e2e`: Runs `@pytest.mark.e2e` suites only with `GEMINI_API_KEY` unset.
- `env -u GEMINI_API_KEY uv run --frozen pytest -m adk`: Runs optional `[adk]` parity tests in the `[adk]` extra environment (`M3b+`).

## Hygiene Invariants

- **Independent worked literals**: Hardcode expected verdicts, retry counts, costs, and canonical hashes from hand-worked `Scenario` contracts instead of recomputing them with production logic.
- **Zero skipped placeholders**: Land each E2E suite in the milestone that builds its behavior; never commit skipped or `xfail` placeholders for unbuilt slices (`scripts/check_harness.py` rejects unreferenced skips).
- **Seconds-level offline runtime**: Keep the full offline `make e2e` suite deterministic and executable in a few seconds with zero network access and zero API keys.
