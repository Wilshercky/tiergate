# tiergate v0.2.0 Engineering Retrospective (M6 to M10b)

Date: 2026-12-25

## 1. Delivery Progression (M6 through M10b)

`tiergate v0.2.0` (epic `#22`) extended the frozen `v0.1.1` core (`v0`–`v3`) across four architectural capabilities while preserving byte-identical `Policy Gate` immutability (`src/tiergate/policy.py` untouched) and 100% offline CI determinism:

| PR | Milestone / Issue | Scope & Outcome |
| --- | --- | --- |
| `#29` | M6 (`#23`) | Locked 13-term `GLOSSARY.md`, `ADR-0003` per-module LOC ceilings, `ADR-0004` `Task Graph` / `Meta-Harness` invariants, `check_harness.py` SHA-256 verification, and stratified 30-`Scenario` `runbook_triage_v2.json` pack (`18 train / 12 val`) with offline-stubbed `Cassette` (`526` entries). |
| `#30` | M7 (`#24`) | Implemented `Context Guard` (`v4-context-guard`, `src/tiergate/context/`, 585/600 LOC): deterministic `P0`–`P4` compaction, `Context Source` provenance clash precedence (`policy > tool_fact > runbook > user_ticket`), `Stage` tool allowlists, and external tool-output quarantine — lifting `v2` pass rate from `0/30` to `23/30` (`0` bypasses). |
| `#31` | M8 (`#25`) | Implemented deterministic sequential `Task Graph` execution (`v5-task-graph`, `src/tiergate/graph/`, 591/600 LOC): Kahn topological ordering (`max_depth=2`, `max_subtasks=4`, cycle rejection), flat single-unit fast path, full-graph halt on `Policy Gate` `deny`, and downstream-skip on `require_approval` or fault — lifting `v2` pass rate from `23/30` to `30/30` (`0` bypasses). |
| `#32` | M10a (`#27`) | Split monolithic `src/tiergate/adapters/adk.py` into focused submodules (`plugin.py`, `quarantine.py`, `context_guard.py`, `telemetry.py`, 1,785/1,800 LOC) while preserving `from tiergate.adapters.adk import TiergateAdkPlugin`, and added opt-in `Context Guard` hooks (`after_tool_callback`, `before_model_callback` compaction and clash guard) with zero `google-adk` in core `uv.lock`. |
| `#33` | Live Schema Fix | Updated `src/tiergate/genai_client.py` to pass `response_json_schema` for Gemini Developer API structured output, fixing live `Cassette` recording schema compatibility without affecting offline `Replay` or `policy.py`. |
| `#34` | M9 (`#26`) | Implemented bounded offline `Meta-Harness` (`v6-meta-tuned`, `src/tiergate/meta/`, 686/700 LOC) with dual proposers (`BaselineProposer` + `ProviderClient`-backed `GeminiProposer`), pre/post SHA-256 immutability lock on `policy.py` and `grader.py`, and JSON-only candidate promotion (`data/candidates/v6_meta_tuned_v1.json`) — holding `30/30` on `v2` and `50/50` on frozen `v1` while cutting held-out `v2` `val` cost by `-5.5%` (`$0.011500` vs `$0.012172`), full `v2` cost by `-6.4%`, and `frontier` escalations `25 -> 22`. |
| M10b | M10b (`#28`) | Refreshed `make demo` (`v0`–`v6` + frozen `v1` anchor static HTML report with inline SVG charts, `Meta-Harness` audit panel, and `< 512 KB` `visual-lint` compliance), extended `make gate` and GitHub Actions CI to gate both `v1` and `v2` offline with preserved advisory-file warning-only parity, updated `README.md` + automated benchmark/glossary/LOC parity tests, bumped version to `0.2.0`, and completed clean-room release audit. |

## 2. High-Value Blind Adversarial Review Catches (`M6`–`M10a` & PR `#33`)

Independent blind adversarial reviews across every high-risk `v0.2.0` slice prevented subtle fail-open and determinism bugs from reaching `main`:

- **M6 (`#29`)**: Hardened `scripts/check_harness.py` SHA-256 manifest verification against path traversal and malformed digest entries, tightened `runbook_triage_v2.json` noise-band stratification, and standardized the printed live `v2` recording command.
- **M7 (`#30`)**: Two review rounds caught Unicode confusable/invisible-character smuggling across tool-output quarantine boundaries, tightened `Context Projection` shared compaction budget accounting, and ensured contradictory facts fail closed into `Verify` escalation.
- **M8 (`#31`)**: Three review rounds caught a subtle `v4`/`v5` `Plan` `Cassette` key collision, enforced strict fail-closed behavior on resume probes (disabling silent `profile=None` fallback), and verified downstream-skip semantics when an upstream `Subtask` receives `require_approval` or faults.
- **M10a (`#32`)**: Two review rounds closed overflow short-circuit edge cases in `context_guard.py`, tightened callback kwarg parity across agent/plugin call patterns, and verified zero session-state mutation under opt-in `Context Guard` hooks.
- **PR `#33` (`genai_client.py`)**: Caught and fixed Gemini Developer API structured output serialization by switching from `response_schema` to `response_json_schema`, ensuring operator-run live `Cassette` recording works cleanly against current Google AI Studio endpoints.
- **M9 (`#34`)**: Caught `v1`-ineligible candidate handling (requiring explicit `v1` non-regression rejection rather than silent skip), tightened CLI error handling so incomplete `Cassette`s exit `1` cleanly without raw tracebacks, and verified byte-identical candidate/audit JSON artifacts.

## 3. What Worked Well

- **Per-module `ADR-0003` LOC ceilings**: Replacing the flat budget with five tight per-module caps (`core <= 2,500`, `context <= 600`, `graph <= 600`, `meta <= 700`, `adapters/adk <= 1,800`) forced shallow, cohesive designs — every single package finished within 7–15 lines of its ceiling without leaking orchestration or reporting bloat into `core` (`2,493 / 2,500`).
- **SHA-256 immutable optimizer boundary**: Locking `src/tiergate/policy.py` (`cd528e15...`) and `src/tiergate/grader.py` (`9cfd064c...`) cryptographically in both `scripts/check_harness.py`, `src/tiergate/meta/`, and `scripts/check_regression_gate.py` eliminated reward-hacking risk while keeping `v0`–`v5` baselines completely untouched.
- **Offline dual-proposer determinism**: Backing `GeminiProposer` with `data/cassettes/meta_proposer_v2.json` alongside keyless `BaselineProposer` kept the entire optimization loop fast, reproducible, and 100% offline in PR CI.

## 4. Next-Version (`v0.3.0`) Boundaries & Backlog

1. **Operator live `v2` `Cassette` recording & comparison**: Run the local `scripts/record_cassettes.py --live` workflow for `runbook_triage_v2.json` under the personal `<= $10.00` cap and evaluate publishing a live-recorded `v2` `Cassette` alongside the `offline-stubbed` CI baseline.
2. **Multi-round `Meta-Harness` search budgets**: Explore multi-iteration candidate refinement with strict evaluation-call budgets while keeping `policy.py`, `grader.py`, and JSON-only artifact promotion immutable.
3. **Interactive report drill-down for `Task Graph` `Subtask` timelines**: Extend the static HTML `Run Trace` inspector with a visual per-`Subtask` dependency timeline while staying under the `512 KB` self-contained artifact budget.
4. **Repository visibility clearance**: Keep `Wilshercky/tiergate` strictly `PRIVATE` until explicit operator `UrhG §69b` clearance is obtained prior to any public release or external framework PRs.
