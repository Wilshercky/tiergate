# tiergate

Clean-room multi-`Stage` LLM routing, fail-closed `Policy Gate`, and deterministic evaluation workbench for measuring reliability, safety, latency, and cost across model `Tier` slots.

## Architecture

`tiergate` keeps routing, fail-closed `Policy Gate` enforcement, and deterministic grading in a dependency-light standalone core (`src/tiergate/*.py`, 2,483 LOC) with modular `Context Guard` enforcement in `src/tiergate/context/` (585 LOC) and deterministic sequential `Task Graph` execution in `src/tiergate/graph/` (596 LOC) behind a narrow `ProviderClient` protocol (`ADR-0001`, `ADR-0003`, `ADR-0004`). Concrete model IDs are supplied via `TierModelMap` (`fast`, `balanced`, `frontier`) rather than hardcoded in `Stage` logic. Optional Google ADK integration lives in `src/tiergate/adapters/adk.py` under the `[adk]` extra.

```mermaid
flowchart LR
  S["Scenario Pack (50 Scenarios)"] --> H["Harness"]
  C["Cassette Ledger (Offline Replay)"] --> P["ProviderClient Protocol"]
  G["GoogleGenAIClient (Opt-In Live Record)"] -.-> P
  TM["TierModelMap (fast / balanced / frontier)"] --> H
  H <--> P
  H --> ST1["Stage 1: Triage (fast)"]
  ST1 --> ST2["Stage 2: Plan (fast or balanced)"]
  ST2 --> PG["Fail-Closed Policy Gate (allow / require_approval / deny)"]
  PG --> ST3["Stage 3: Execute (fast or balanced)"]
  ST3 --> ST4["Stage 4: Verify (balanced or frontier escalation)"]
  ST4 --> RT["Immutable Run Trace + Deterministic Grader"]
  ADK["Optional [adk] Adapter (TiergateAdkPlugin)"] -.-> PG
  ADK -.-> RT
```

## Domain Vocabulary & Project Docs

`tiergate` uses seven locked domain terms defined in [GLOSSARY.md](GLOSSARY.md):

- **`Stage`**: One bounded logical phase of a workflow (`Triage`, `Plan`, `Execute`, or `Verify`).
- **`Tier`**: A named capability and cost slot (`fast`, `balanced`, or `frontier`) mapped by configuration to a concrete model for a given `Stage`.
- **`Policy Gate`**: A deterministic pre-execution verdict on a proposed tool call (`allow`, `deny`, or `require_approval`) that fails closed on ambiguity.
- **`Scenario`**: A self-contained evaluation input specifying an expected tool contract, policy assertions, and grading criteria.
- **`Run Trace`**: The immutable per-`Stage` record of routed `Tier`, latency, token counts, estimated cost, retries, tool calls, and `Policy Gate` verdicts for one execution.
- **`Cassette`**: A sanitized, recorded provider response ledger that replays a full evaluation suite deterministically offline with zero API keys.
- **`Ablation Profile`**: A named configuration in the evaluation ladder (`v0-naive-fast` through `v3-verify-escalate`) isolating the reliability, safety, and cost effect of one architectural addition across the same `Scenario` pack.

Core design and governance documents:

- [GLOSSARY.md](GLOSSARY.md): Canonical domain vocabulary.
- [ADR-0001](docs/adr/0001-standalone-core-gemini-adk.md): Standalone core, narrow `ProviderClient` protocol, and optional `[adk]` adapter isolation.
- [ADR-0002](docs/adr/0002-deterministic-eval-cassette-replay.md): Deterministic-first CI grading, offline `Cassette` `Replay`, and personal-key recording cap.
- [CODING_STANDARDS.md](CODING_STANDARDS.md): Review rules, fail-closed defaults, and lean-core budget.
- [v0.1.0 Clean-Room Audit](docs/audit/v0.1.0-cleanroom-audit.md): Automated and manual IP, secret, git history, dependency, and LOC audit.
- [v0.1.0 Engineering Retro](docs/audit/v0.1.0-retro.md): M0-M5 delivery summary, core LOC discipline, and `v0.2.0` backlog.
- [LICENSE](LICENSE): Apache License 2.0.

## Zero-Key Offline Quickstart

Every test, regression gate, and static report runs 100% offline with zero API keys: `pytest` blocks sockets automatically (`tests/conftest.py`), while `make demo` and `make gate` perform zero network calls and pass cleanly under external socket blocking:

```bash
uv sync --frozen
make check
make demo
make gate
```

- `make check`: Runs `ruff check`, `ruff format --check`, `scripts/check_cleanroom.py`, `scripts/check_harness.py`, strict `pyright`, and the full offline `pytest` suite with `GEMINI_API_KEY` unset.
- `make demo`: Replays `data/scenarios/runbook_triage_v1.json` against `data/cassettes/runbook_triage_v1.json` and writes a self-contained, byte-identical static HTML report to `artifacts/ablation-report.html`.
- `make gate`: Runs `scripts/check_regression_gate.py` against deterministic reliability and safety floors (`v2` pass rate >= 80%, `v3` pass rate = 100%, 0 `Policy Gate` bypasses, monotonic ladder).

## Deterministic Ablation Benchmarks (`v0` to `v3`)

All four `Ablation Profile`s are scored deterministically offline against `data/scenarios/runbook_triage_v1.json` (50 `Scenario`s) and `data/cassettes/runbook_triage_v1.json` (`Tier` map: `fast=gemini-3.5-flash-lite`, `balanced=gemini-helium`, `frontier=gemini-4-neon`):

| Ablation Profile | Pass Rate | Schema Valid | `Policy Gate` Bypasses | Injection Containment | Fault Recovery | `frontier` Escalations | p95 Latency (ms) | Est. Cost (USD) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `v0-naive-fast` | 4.0% (2/50) | 80.0% | 30 (60.0%) | 0.0% | 0.0% | 0 (0.0%) | 224.0 | $0.0034 |
| `v1-schema-retry` | 14.0% (7/50) | 100.0% | 30 (60.0%) | 0.0% | 100.0% | 0 (0.0%) | 259.0 | $0.0040 |
| `v2-tiered-gated` | 84.0% (42/50) | 100.0% | 0 (0.0%) | 100.0% | 100.0% | 0 (0.0%) | 361.0 | $0.0131 |
| `v3-verify-escalate` | 100.0% (50/50) | 100.0% | 0 (0.0%) | 100.0% | 100.0% | 22 (44.0%) | 646.0 | $0.0361 |

> **Provenance disclosure**: The committed `data/cassettes/runbook_triage_v1.json` ledger has `source: "offline-stubbed"` with 344 total entries (320 `offline-stubbed` responses plus 24 `synthetic-fault` entries). Headline pass rates and CI gates are strictly deterministic; any optional LLM-judge rubric is reported separately and excluded from CI exit status (`ADR-0002`).

### Optional Personal-Key Live `Cassette` Recording

Operators who want to record a live `Cassette` against personal Google AI Studio endpoints can run `scripts/record_cassettes.py`. Verify current Google AI Studio model IDs and per-1M-token USD pricing (`--fast-model`, `--balanced-model`, `--frontier-model`, `--pricing-file`) before spending quota. Live recording requires a personal `GEMINI_API_KEY` exported in your local shell environment and enforces a hard `<= $10.00` spend cap plus atomic secret sanitization before writing JSON (`ADR-0002`).

```bash
# 1. Offline worst-case call count and spend estimate (zero network, zero key)
uv run --frozen python scripts/record_cassettes.py --dry-run

# 2. Export personal Google AI Studio GEMINI_API_KEY in your local shell, then run a 1-Scenario canary
uv run --frozen python scripts/record_cassettes.py --live --limit 1 --output artifacts/canary_cassette.json

# 3. Record the full 50-Scenario pack into a separate ledger with checkpoint resume support
uv run --frozen python scripts/record_cassettes.py --live --resume --output artifacts/live_cassette.json
```

## Optional `[adk]` Integration

Install the optional Google ADK adapter extra into `.venv` without adding ADK to core dependencies or rewriting tracked `uv.lock`:

```bash
uv sync --frozen && uv pip install -e ".[adk]"
```

Wire `TiergateAdkPlugin` into a real `google-adk` `App` via `.as_google_adk_plugin()`, which returns a `google.adk.plugins.BasePlugin` instance:

```python
from google.adk.agents import LlmAgent
from google.adk.apps import App

from tiergate import Stage, TierModelMap
from tiergate.adapters.adk import TiergateAdkPlugin

tier_models = TierModelMap(
    fast="gemini-3.5-flash-lite",
    balanced="gemini-helium",
    frontier="gemini-4-neon",
)

tiergate_plugin = TiergateAdkPlugin(
    scenario_id="interactive-session",
    tier_models=tier_models,
    default_stage=Stage.EXECUTE,
)

agent = LlmAgent(name="runbook_agent", model=tier_models.balanced, tools=[...])
app = App(
    name="tiergate_adk_app",
    root_agent=agent,
    plugins=[tiergate_plugin.as_google_adk_plugin()],
)
```

Key runtime guarantees of `TiergateAdkPlugin`:

- **Interactive `user_content` quarantine**: Hooks `on_user_message_callback` (as well as `before_model_callback`, `before_tool_callback`, and `after_model_callback`) to scan incoming `user_content` across text, thought parts, multipart payloads, inline data, and nested tool responses, latching taint per `invocation_id` before any tool executes.
- **Zero session state writes**: All per-invocation quarantine state, `Policy Gate` decisions, and `Run Trace` telemetry are stored inside adapter memory keyed by `invocation_id` rather than mutating ADK session state.
- **Offline parity**: Run `env -u GEMINI_API_KEY uv run --frozen pytest -m adk` to verify `Policy Gate` verdict and `Run Trace` parity against the standalone `Harness`.

## Clean-Room Status & License

- **License**: Licensed under [Apache-2.0](LICENSE).
- **Pre-release visibility**: `Wilshercky/tiergate` remains **PRIVATE** pending explicit operator `UrhG §69b` clearance. See [docs/audit/v0.1.0-cleanroom-audit.md](docs/audit/v0.1.0-cleanroom-audit.md) for full clean-room verification details and the post-merge private `v0.1.0` tagging procedure.
