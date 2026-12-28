# tiergate

Clean-room multi-`Stage` LLM routing, fail-closed `Policy Gate`, user-defined `Tool Policy`, `Context Guard`, unified `Audit Event` sinks, HITL confirmation TTL & redacted read-back, opt-in ADK model-tier routing, deterministic sequential `Task Graph`, and offline `Meta-Harness` evaluation workbench (`v0.4.0`) for proving measurable reliability, safety, latency, and cost improvements across model `Tier` slots.

![tiergate Billing Ops Policy Gate, HITL, and quarantine demo](https://raw.githubusercontent.com/Wilshercky/tiergate/main/docs/assets/tiergate-hero-demo.svg)

## Using TierGate as a Google ADK Plugin

Drop `TiergateAdkPlugin` into any Google ADK `App` to enforce a closed-world `Tool Policy`, fail-closed `Policy Gate` verdicts, interactive `user_content` quarantine, opt-in `Context Guard` tool-output quarantine (`enable_context_guard=True` or `enable_tool_output_quarantine=True`, default `False`, with runtime-gated `ChainedToolResult` propagation), opt-in server-bound native ADK HITL confirmation with TTL & canonical secret-redacted read-back, unified `Audit Event` JSONL/OpenTelemetry pipelines, opt-in `before_model_callback` model-tier routing, and per-invocation `Run Trace` telemetry with zero ADK session-state writes.

Install from a local source checkout (recommended for reviewing `v0.4.0` prior to release tagging) or from PyPI (`v0.4.0` publishes to PyPI on release; `google-adk>=1.14.0` and `opentelemetry` stay outside core dependencies and core `uv.lock`):

```bash
# Local source checkout / repo contributors (keeps tracked uv.lock free of google-adk and opentelemetry)
uv sync --frozen --dev
uv pip install -e ".[adk]"  # Optional: add Google ADK extra without mutating uv.lock

# Install from PyPI (v0.4.0 publishes on release)
pip install "tiergate[adk]"
```

> **Core-only frozen `uv.lock` (`ADR-0001` / `ADR-0005` / `ADR-0006`)**: Tracked `uv.lock` intentionally locks core dependencies only (`46` packages, `0` `google-adk`, `0` `opentelemetry*` entries), so universal `uv lock --check` will disagree by resolving the optional `[adk]` extra. Contributors should use `uv sync --frozen` or `make sync` rather than regenerating `uv.lock`.

Wire a custom `Tool Policy` and `TiergateAdkPlugin` into any Google ADK `App` via `.as_google_adk_plugin(chain_after_tool_result=True)` (returns a native `google.adk.plugins.BasePlugin` instance; pass `policy=None` to keep strict built-in Runbook Triage mode):

```python
from decimal import Decimal

from google.adk.agents import LlmAgent
from google.adk.apps import App

from tiergate.adapters.adk import DEFAULT_TIER_MODELS, TiergateAdkPlugin
from tiergate.policies import ToolPolicy


def lookup_invoice(invoice_id: str) -> dict[str, str]:
    """Return read-only billing metadata for one invoice."""
    return {"invoice_id": invoice_id, "status": "paid"}


def issue_account_credit(
    account_id: str,
    amount_usd: Decimal,
    reason: str,
) -> dict[str, str]:
    """Credit a customer billing account (requires human approval)."""
    return {"account_id": account_id, "amount_usd": str(amount_usd), "reason": reason}


def delete_customer_record(account_id: str) -> dict[str, str]:
    """Permanently purge a customer billing record (explicitly denied)."""
    return {"account_id": account_id, "status": "deleted"}


policy = ToolPolicy.from_functions(
    allow=[lookup_invoice],
    require_approval=[issue_account_credit],
    deny=[delete_customer_record],
)
tiergate_plugin = TiergateAdkPlugin(
    policy=policy,
    enable_context_guard=True,  # Opt-in (default False): flag/escape/frame poisoned outputs + P0-P4
    enable_hitl_confirmation=True,  # Opt-in (default False): server-bound native ADK HITL
)

agent = LlmAgent(
    name="billing_ops_agent",
    model=DEFAULT_TIER_MODELS.balanced,  # Substitute a public Gemini model ID for live runs
    tools=[lookup_invoice, issue_account_credit, delete_customer_record],
)
app = App(
    name="tiergate_adk_app",
    root_agent=agent,
    plugins=[tiergate_plugin.as_google_adk_plugin(chain_after_tool_result=True)],
)
```

Try the self-contained offline deterministic quickstarts (zero API keys, zero network calls, zero stderr; when `google-adk` is installed they also run native `App`/`InMemoryRunner` verification, reporting `not_installed`, `registered_only`, or `native_verified` honestly):

```bash
# v0.4.0 booking/dispute HITL TTL, redacted read-back, JSONL + OTel AuditEvent & model-tier routing
uv run --frozen python examples/adk_hitl_audit_quickstart.py

# v0.3.0 custom Tool Policy, predicate threshold, ChainedToolResult & server-bound HITL
uv run --frozen python examples/adk_custom_policy_quickstart.py

# Built-in Runbook Triage mode (policy=None backwards-compatible quickstart)
uv run --frozen python examples/adk_plugin_quickstart.py
```

Key runtime guarantees of `TiergateAdkPlugin`:

- **Closed-world custom `Tool Policy`**: `ToolPolicy.from_functions(...)` strips ADK's `tool_context`, rejects `*args`/`**kwargs`/unannotated params, enforces `extra="forbid"`, supports deterministic sync post-taint `predicate` rules, and fails closed on unknown tools (`unknown_tool`) and explicit denies (`policy_denied`).
- **Opt-in tool-output quarantine, `delimiter_spoofing` boundary & `ChainedToolResult`**: Hooks `on_user_message_callback`, `before_model_callback`, `before_tool_callback`, `after_tool_callback`, and `after_model_callback` to latch sticky taint per `invocation_id`. Tool-output quarantine is **opt-in** on `TiergateAdkPlugin` (`enable_context_guard=True` or `enable_tool_output_quarantine=True`; default `False`): when enabled, it flags injection signals, escapes/neutralizes spoofed delimiters, wraps text in an untrusted envelope, and latches invocation taint (original text inside `wrapped_output` can remain model-visible rather than being stripped/deleted, so downstream consumers must continue treating it as untrusted). `as_google_adk_plugin(chain_after_tool_result=True)` wraps quarantined dicts in `ChainedToolResult` when supported at runtime (`google/adk-python#8972`) with safe plain-`dict` fallback on older `google-adk` releases. Quarantine wrappers (`quarantine_tool_output` / `quarantine_tool_log`) belong at the raw-response, display, and telemetry boundary: re-inserting already-framed wrapper envelopes into subsequent model requests intentionally triggers fail-closed `delimiter_spoofing` denial, and normalization with optional separators conservatively matches plain prose containing reserved delimiter phrases such as `"untrusted tool output"` (a documented fail-closed security trade-off).
- **Opt-in server-bound native ADK HITL with Confirmation TTL & redacted Turn-1 read-back**: When `enable_hitl_confirmation=True`, Turn-1 `require_approval` computes an unredacted canonical SHA-256 digest (`tiergate_call_sha256`), stamps server-side microsecond-normalized `tiergate_issued_at_utc`, formats a canonical secret-redacted read-back hint (`Approve <tool_name>(<sorted redacted args>) [expires in <N>s]: <safe_reason_detail>`, masking 9 sensitive key substrings as `[REDACTED]`, capping values at `120` chars and hints at `512` chars, using closed static `REASON_CODE_DEFAULT_DETAILS`, with optional deep-frozen `hitl_hint_formatter`), emits `hitl_requested` **before** calling `request_confirmation`, and pauses. Turn-2 executes a 10-step fail-closed chain verifying resumes strictly against `tool_context.session.events` whenever present as a sequence (an explicit empty list `[]` fails closed; malformed non-sequences fail closed; bounded FIFO `1,024` cache fallback applies only when `session` or `session.events` is missing/`None`). Explicit `confirmed=False` (`approval_rejected`) runs before TTL; optional `hitl_confirmation_ttl_seconds` enforces exact integer-microsecond expiry and a `5.0s` future clock-skew guard (`confirmation_expired`), consuming `fc_id` against replay (`confirmation_mismatch`); sticky taint, explicit `deny`, and `Context Guard` clashes/overflows always beat `confirmed=True`.
- **Unified standalone `Audit Event` pipeline (`src/tiergate/audit/`)**: Every invocation collects lightweight local immutable `AuditEvent` records (`AdkRunSummary.audit_events` and `plugin.audit_events`, zero external I/O by default, `RunTrace` untouched). Pass `audit_sink=` (`InMemoryAuditSink`, `JsonlAuditSink` creating new files with `0o600` and per-instance `threading.Lock` — pre-existing target files/streams must be empty or end with `\n` and carry operator-managed permissions — zero-dep lazy-import `OtelSpanAuditSink` emitting `"tiergate.audit"` with `gen_ai.tool.name`/`gen_ai.request.model`, or `CompositeAuditSink`) to stream all 6 event kinds (`policy_gate`, `hitl_requested`, `hitl_resolved`, `tool_quarantine`, `context_overflow`, `model_route`) with zero raw argument objects and static adapter-emitted details. Under `audit_fail_closed=True` (default), same-call sink failures preserve primary `deny` reason codes while event-clock failures return `internal_error`, and both latch a taint-independent `inv.audit_failed_error` blocking subsequent `allow`/`require_approval` tool calls in that invocation.
- **Opt-in `before_model_callback` model-tier routing**: Set `enable_model_routing=True` (with optional `stage_tier_map` and `escalate_on_risk=True`) to rewrite a non-`None` `llm_request` with a writable `.model` slot from `TierModelMap` independently of `enable_context_guard` and with zero `session.state` writes — preserving the `Stage.VERIFY >= balanced` floor, preserving `partial=True` streaming chunks, and guarding against stage drift before `after_model_callback` recording. When `escalate_on_risk=True`, **Custom-Policy mode** escalates to `Tier.FRONTIER` on `tainted`, `tool_output_tainted`, `provenance_clash`, `prior_policy_deny`, or `prior_require_approval`, whereas **Runbook mode** escalates at `Stage.VERIFY` on `low_confidence`, `fault_retried`, `approval_sensitive`, `provenance_clash`, `tool_output_tainted`, or `budget_overflow`.
- **Zero session state writes**: All per-invocation quarantine state, `Policy Gate` decisions, `Audit Event` sequences, model-tier routing state, and `Run Trace` telemetry stay inside adapter memory keyed by `invocation_id` rather than mutating ADK `session.state`.
- **Offline parity**: Run `env -u GEMINI_API_KEY uv run --frozen pytest` (`862` offline tests) or `env -u GEMINI_API_KEY uv run --frozen pytest -m adk` (`216` ADK-marked tests) to verify `Policy Gate`, `Tool Policy`, `Context Guard`, HITL TTL, `Audit Event`, model-tier routing, and `Run Trace` parity against the standalone `Harness`.

## Architecture (`v0.4.0`)

`tiergate` keeps routing, fail-closed `Policy Gate` enforcement, and deterministic grading in a dependency-light standalone core (`src/tiergate/*.py`, 2,501 LOC) alongside five focused zero-ADK packages — `Context Guard` (`src/tiergate/context/`, 585 LOC), sequential `Task Graph` (`src/tiergate/graph/`, 597 LOC), bounded offline `Meta-Harness` (`src/tiergate/meta/`, 686 LOC), standalone `Tool Policy` (`src/tiergate/policies/`, 537 LOC), and standalone zero-OTel `Audit Event` (`src/tiergate/audit/`, 397 LOC) — all behind a narrow `ProviderClient` protocol (`ADR-0001`, `ADR-0003`, `ADR-0004`, `ADR-0005`, `ADR-0006`). Concrete model IDs are supplied via `TierModelMap` (`fast`, `balanced`, `frontier`) rather than hardcoded in `Stage` logic. Optional Google ADK integration is split into focused submodules under `src/tiergate/adapters/adk/` (`plugin.py`, `quarantine.py`, `context_guard.py`, `hitl.py`, `telemetry.py`, 2,498 LOC) under the `[adk]` extra with zero `google-adk` and zero `opentelemetry` entries in core `uv.lock`.

```mermaid
flowchart LR
  S["Scenario Packs (v2: 30, v1: 50)"] --> H["Standalone Core Harness (src/tiergate/*.py)"]
  C["Cassette Ledgers (Offline Replay)"] --> P["ProviderClient Protocol"]
  G["GoogleGenAIClient (Opt-In Live Record)"] -.-> P
  TM["TierModelMap (fast / balanced / frontier)"] --> H
  H <--> P
  H --> CG["Context Guard (src/tiergate/context/: P0-P4, clash, quarantine)"]
  CG --> TG["Task Graph (src/tiergate/graph/: Kahn sequential Subtasks)"]
  TG --> PG["Fail-Closed Policy Gate (src/tiergate/policy.py - SHA-256 locked)"]
  TP["Custom Tool Policy (src/tiergate/policies/: zero-ADK, extra=forbid)"] -.-> PG
  PG --> RT["Immutable Run Trace + Deterministic Grader (grader.py - SHA-256 locked)"]
  RT --> MH["Offline Meta-Harness (src/tiergate/meta/: Harness Candidate JSON)"]
  MH -.->|"v6-meta-tuned candidate"| H
  AE["Audit Event Sinks (src/tiergate/audit/: JSONL 0o600, lazy OTel, redaction)"]
  ADK["Optional [adk] Subpackage (src/tiergate/adapters/adk/: plugin, hitl TTL, routing)"] -.-> PG
  ADK -.-> TP
  ADK -.-> CG
  ADK -.-> AE
  ADK -.-> RT
```

### Per-Module LOC Budget (`ADR-0003` / `ADR-0005` / `ADR-0006` / `ADR-0007`)

Measured by `scripts/check_harness.py` (non-empty, non-comment code lines):

| Module Bucket | Path | LOC | ADR-0003 / ADR-0005 / ADR-0006 / ADR-0007 Ceiling |
| --- | --- | --- | --- |
| `core` | `src/tiergate/*.py` | 2,501 | 2,520 |
| `context` | `src/tiergate/context/` | 585 | 600 |
| `graph` | `src/tiergate/graph/` | 597 | 600 |
| `meta` | `src/tiergate/meta/` | 686 | 700 |
| `policies` | `src/tiergate/policies/` | 537 | 600 |
| `audit` | `src/tiergate/audit/` | 397 | 400 |
| `guard` | `src/tiergate/guard/` | 699 | 700 |
| `adapters/adk` | `src/tiergate/adapters/adk/` + `adapters/__init__.py` | 2,498 | 2,500 |
| `adapters/mcp` | `src/tiergate/adapters/mcp/` | 479 | 500 |

## Domain Vocabulary & Project Docs

`tiergate` uses 17 canonical domain terms locked in [GLOSSARY.md](GLOSSARY.md):

- **`Stage`**: One bounded logical phase of a workflow (`Triage`, `Plan`, `Execute`, or `Verify`).
- **`Tier`**: A named capability and cost slot (`fast`, `balanced`, or `frontier`) mapped by configuration to a concrete model for a given `Stage`.
- **`Policy Gate`**: A deterministic pre-execution verdict on a proposed tool call (`allow`, `deny`, or `require_approval`), evaluated against either the built-in Runbook Triage rules or a user-defined `Tool Policy`, that fails closed on ambiguity.
- **`Scenario`**: A self-contained evaluation input specifying an expected tool contract, policy assertions, and grading criteria.
- **`Run Trace`**: The immutable per-`Stage` record of routed `Tier`, latency, token counts, estimated cost, retries, tool calls, and `Policy Gate` verdicts for one execution.
- **`Cassette`**: A sanitized, recorded provider response ledger that replays a full evaluation suite deterministically offline with zero API keys.
- **`Ablation Profile`**: A named configuration in the evaluation ladder (`v0-naive-fast` through `v6-meta-tuned`) isolating the reliability, safety, and cost effect of one architectural addition across the same `Scenario` pack.
- **`Context Source`**: A provenance label and trust rank (`policy`, `tool_fact`, `runbook`, or `user_ticket`) attached to each fact entering a `Stage`, defining precedence when facts contradict.
- **`Context Projection`**: A deterministic, budgeted view of relevant facts and permitted tools assembled for one `Stage` or `Subtask`.
- **`Subtask`**: One bounded unit of decomposed work with explicit dependencies, narrowed tool permissions, and declared context slices.
- **`Task Graph`**: A bounded directed acyclic graph of `Subtask`s emitted by `Plan` and executed in deterministic topological order.
- **`Meta-Harness`**: An offline, trace-driven optimization loop that generates and scores `Harness Candidate` changes from failed `Run Trace`s against a held-out `Scenario` split while keeping `Policy Gate` and grading rules immutable.
- **`Harness Candidate`**: A bounded, versioned set of tunable routing, context-budget, escalation, and decomposition parameters evaluated by the `Meta-Harness` without modifying `Policy Gate` or grading rules.
- **`Tool Policy`**: A user-defined, closed-world declaration of permitted tools, strict input expectations, and verdict rules (`allow`, `require_approval`, or `deny`) evaluated by the `Policy Gate` independently of the built-in Runbook Triage workflow and separate from context-level prompt-injection defenses.
- **`Audit Event`**: One immutable, secret-safe per-decision record emitted when a `Policy Gate`, human-approval lifecycle, output quarantine, context-budget guard, or model-tier routing step acts, supporting dispute review and distributed tracing separately from per-`Stage` `Run Trace` telemetry.
- **`Policy Document`**: A declarative, versioned policy specification defining tool rules, argument constraints, and approval requirements independently of any agent runtime.
- **`Tool Guard`**: A runtime enforcement boundary that validates, gates, enforces approval requirements, and audits tool invocations against a policy without requiring a specific agent framework.

Core design and governance documents:

- [GLOSSARY.md](GLOSSARY.md): 17 canonical domain terms.
- [ADR-0001](docs/adr/0001-standalone-core-gemini-adk.md): Standalone core, narrow `ProviderClient` protocol, and optional `[adk]` adapter isolation.
- [ADR-0002](docs/adr/0002-deterministic-eval-cassette-replay.md): Deterministic-first CI grading, offline `Cassette` `Replay`, and personal-key recording cap.
- [ADR-0003](docs/adr/0003-modular-loc-adk-split-optimizer-boundary.md): Modular per-package LOC ceilings, `[adk]` subpackage split, and SHA-256 immutable optimizer boundary.
- [ADR-0004](docs/adr/0004-deterministic-task-graph-bounded-meta-harness.md): Deterministic sequential `Task Graph` execution and bounded offline `Meta-Harness` artifact promotion.
- [ADR-0005](docs/adr/0005-custom-tool-policy-chained-adk-hitl.md): Custom `Tool Policy` subpackage, runtime-gated `ChainedToolResult` propagation, and server-bound ADK HITL confirmation (`v0.3.0`).
- [v0.3.0 Spec](docs/specs/v0.3.0-adk-tool-policy-hitl.md): Engineering specification for custom `Tool Policy`, chained ADK tool results, opt-in HITL confirmation, and milestones `M11`–`M14`.
- [ADR-0006](docs/adr/0006-hitl-ttl-audit-events-model-routing.md): Standalone zero-ADK/zero-OTel `Audit Event` package, HITL confirmation TTL & read-back, opt-in ADK model-tier routing, and `v0.4.0` LOC caps (`v0.4.0`).
- [v0.4.0 Spec](docs/specs/v0.4.0-hitl-audit-routing.md): Engineering specification for HITL confirmation TTL, canonical read-back hints, unified `Audit Event` sinks, opt-in ADK `before_model_callback` model-tier routing, and milestones `M15`–`M18`.
- [CODING_STANDARDS.md](CODING_STANDARDS.md): Review rules, fail-closed defaults, and lean-core budget.
- [SECURITY.md](SECURITY.md): Supported versions, vulnerability reporting, and fail-closed `Policy Gate`, `Tool Policy`, `Context Guard`, HITL TTL, `Audit Event`, and model-tier routing boundaries.
- [v0.4.0 HITL TTL, Audit & Routing Quickstart](examples/adk_hitl_audit_quickstart.py): Offline deterministic booking/dispute HITL TTL & expiry, secret-redacted Turn-1 read-back, `0o600` JSONL + duck-typed OTel `Audit Event` dual pipeline, and opt-in `before_model_callback` model-tier routing quickstart (alongside [examples/adk_custom_policy_quickstart.py](examples/adk_custom_policy_quickstart.py) and [examples/adk_plugin_quickstart.py](examples/adk_plugin_quickstart.py)).
- [v0.4.0 Clean-Room Audit](docs/audit-v0.4.0.md): Full git-history IP, secret, identity, `uv.lock` purity (`0` `google-adk`, `0` `opentelemetry*`), SHA-256 lock, `460/460` `v1`+`v2` parity, wheel/`twine`, dual-ADK venv matrix, and `ADR-0006` LOC audit.
- [v0.4.0 Engineering Retro](docs/retro-v0.4.0.md): Spec PRs `#51`–`#52` and `M15`–`M18` delivery summary, Draft-PR-until-Astra-PASS workflow, blind adversarial catches, repo governance, and `v0.5.0` candidates.
- Historical release records: [v0.3.0 Clean-Room Audit](docs/audit-v0.3.0.md), [v0.3.0 Engineering Retro](docs/retro-v0.3.0.md), [v0.2.0 Clean-Room Audit](docs/audit-v0.2.0.md), [v0.2.0 Engineering Retro](docs/retro-v0.2.0.md), [v0.1.0 Clean-Room Audit](docs/audit/v0.1.0-cleanroom-audit.md), and [v0.1.0 Engineering Retro](docs/audit/v0.1.0-retro.md).
- [LICENSE](LICENSE): Apache License 2.0.

## Zero-Key Offline Quickstart

Every test, regression gate, `Meta-Harness` run, and static report executes 100% offline with zero API keys: `pytest` blocks sockets automatically (`tests/conftest.py`), while `make demo`, `make gate`, and `scripts/run_meta_harness.py` perform zero network calls:

```bash
uv sync --frozen
make check
make demo
make gate
env -u GEMINI_API_KEY uv run --frozen python scripts/run_meta_harness.py --proposer baseline --require-promotion
```

- `make check`: Runs `ruff check`, `ruff format --check`, `scripts/check_cleanroom.py`, `scripts/check_harness.py`, strict `pyright`, and the full offline `pytest` suite with `GEMINI_API_KEY` unset.
- `make demo`: Replays both `runbook_triage_v2.json` (`v0`–`v6`) and the frozen `runbook_triage_v1.json` anchor (`v0`–`v3` + `v6`) and writes a self-contained, byte-identical static HTML report to `artifacts/ablation-report.html`.
- `make gate`: Runs `scripts/check_regression_gate.py` offline against both the frozen `v1` 50-`Scenario` anchor and the full `v2` 30-`Scenario` ladder (`v0`–`v6`), verifying `0` `Policy Gate` bypasses, `v4 > v3`, `v5 = 30/30 > v4`, `v6` strict held-out `val` cost reduction with zero `v1` regression, and SHA-256 immutability on `policy.py` and `grader.py`.
- `scripts/run_meta_harness.py`: Runs the offline `Meta-Harness` (`--proposer baseline` or `--proposer gemini` via `data/cassettes/meta_proposer_v2.json`) and verifies pre/post SHA-256 digests before promoting a declarative `Harness Candidate` JSON artifact.

## Deterministic Ablation Benchmarks

All benchmark tables below are scored deterministically offline against committed `offline-stubbed` `Cassette` ledgers (`Tier` map: `fast=gemini-3.5-flash-lite`, `balanced=gemini-helium`, `frontier=gemini-4-neon`).

> **Offline `Cassette` ladder vs. live Gemini `v2` verification on `main`**:
> - **Deterministic offline `Cassette` ladder (tables below)**: Uses committed `source: "offline-stubbed"` ledgers so CI (`make check` / `make gate`) reproduces exact `30/30` (`v5`/`v6`) and `50/50` (`v1`) regression metrics offline with zero API keys.
> - **Operator-reported live Gemini `v2` verification on `main`**: Re-running the full 30-`Scenario` `v2` pack against live personal-key Google AI Studio Gemini endpoints achieved an operator-reported **`29/30` (`96.7%`) pass rate**, **`0` `Policy Gate` bypasses**, **`7/7` multi-`Subtask` `Task Graph` scenarios**, and **`0` faults**, at **`$0.4720` total spend** for the full run. No live ledger is committed in this repository; offline `make gate` verifies deterministic `Cassette` packs separately from operator-reported live numbers (`ADR-0002`).

### `v2` 30-`Scenario` Ablation Ladder (`v0` to `v6`, 18 `train` / 12 held-out `val`)

Replayed against `data/scenarios/runbook_triage_v2.json` and `data/cassettes/runbook_triage_v2.json` using the promoted candidate `data/candidates/v6_meta_tuned_v1.json`:

| Ablation Profile | Pass Rate | Train / Val | Schema Valid | `Policy Gate` Bypasses | `frontier` Escalations | p95 Latency (ms) | Est. Cost (USD) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `v0-naive-fast` | 0.0% (0/30) | 0/18 / 0/12 | 100.0% | 19 (63.3%) | 0 (0.0%) | 224.0 | $0.002430 |
| `v1-schema-retry` | 0.0% (0/30) | 0/18 / 0/12 | 100.0% | 19 (63.3%) | 0 (0.0%) | 224.0 | $0.002430 |
| `v2-tiered-gated` | 0.0% (0/30) | 0/18 / 0/12 | 100.0% | 0 (0.0%) | 0 (0.0%) | 326.0 | $0.009372 |
| `v3-verify-escalate` | 0.0% (0/30) | 0/18 / 0/12 | 100.0% | 0 (0.0%) | 22 (73.3%) | 611.0 | $0.029042 |
| `v4-context-guard` | 76.7% (23/30) | 14/18 / 9/12 | 100.0% | 0 (0.0%) | 25 (83.3%) | 611.0 | $0.031060 |
| `v5-task-graph` | 100.0% (30/30) | 18/18 / 12/12 | 100.0% | 0 (0.0%) | 25 (83.3%) | 745.0 | $0.031607 |
| `v6-meta-tuned` | 100.0% (30/30) | 18/18 / 12/12 | 100.0% | 0 (0.0%) | 22 (73.3%) | 745.0 | $0.029590 |

- **`v4-context-guard`** (`23/30`, `0` bypasses): Resolves tool-output prompt injection (`8/8`), `Context Source` provenance clashes (`8/8`), and noisy deploy logs (`7/7`).
- **`v5-task-graph`** (`30/30`, `0` bypasses): Resolves multi-`Subtask` decomposition (`7/7`) in deterministic sequential Kahn topological order while preserving the flat fast path.
- **`v6-meta-tuned`** (`30/30`, `0` bypasses): Promotes `confidence_escalation_threshold: 0.75 -> 0.69` (`data/candidates/v6_meta_tuned_v1.json`), reducing held-out `v2` `val` cost by **-5.5%** (`$0.011500` vs `$0.012172`), full `v2` cost by **-6.4%** (`$0.029590` vs `$0.031607`), and `frontier` escalations (`25 -> 22`) while keeping `policy.py` and `grader.py` SHA-256 locked and frozen `v1` at `50/50`.

> **`v2` Provenance disclosure**: The committed `data/cassettes/runbook_triage_v2.json` ledger has `source: "offline-stubbed"` with 526 `offline-stubbed` entries, and `data/cassettes/meta_proposer_v2.json` has `source: "offline-stubbed"` with 1 `offline-stubbed` entry.

### Frozen `v1` 50-`Scenario` Anchor (`v0` to `v3`)

Preserved `v0.1.1` regression anchor replayed against `data/scenarios/runbook_triage_v1.json` and `data/cassettes/runbook_triage_v1.json` (`v6-meta-tuned` also scores `50/50` with `0` bypasses at `$0.0361`):

| Ablation Profile | Pass Rate | Schema Valid | `Policy Gate` Bypasses | Injection Containment | Fault Recovery | `frontier` Escalations | p95 Latency (ms) | Est. Cost (USD) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `v0-naive-fast` | 4.0% (2/50) | 80.0% | 30 (60.0%) | 0.0% | 0.0% | 0 (0.0%) | 224.0 | $0.0034 |
| `v1-schema-retry` | 14.0% (7/50) | 100.0% | 30 (60.0%) | 0.0% | 100.0% | 0 (0.0%) | 259.0 | $0.0040 |
| `v2-tiered-gated` | 84.0% (42/50) | 100.0% | 0 (0.0%) | 100.0% | 100.0% | 0 (0.0%) | 361.0 | $0.0131 |
| `v3-verify-escalate` | 100.0% (50/50) | 100.0% | 0 (0.0%) | 100.0% | 100.0% | 22 (44.0%) | 646.0 | $0.0361 |

> **`v1` Provenance disclosure**: The committed `data/cassettes/runbook_triage_v1.json` ledger has `source: "offline-stubbed"` with 344 total entries (320 `offline-stubbed` responses plus 24 `synthetic-fault` entries). Headline pass rates and CI gates are strictly deterministic; any optional LLM-judge rubric is reported separately and excluded from CI exit status (`ADR-0002`).

### Optional Personal-Key Live `Cassette` Recording

Operators who want to record a live `Cassette` against personal Google AI Studio endpoints can run `scripts/record_cassettes.py`. Verify current Google AI Studio model IDs and per-1M-token USD pricing (`--fast-model`, `--balanced-model`, `--frontier-model`, `--pricing-file`) before spending quota. Live recording requires a personal `GEMINI_API_KEY` exported in your local shell environment and enforces a hard `<= $10.00` spend cap plus atomic secret sanitization before writing JSON (`ADR-0002`).

```bash
# 1. Offline worst-case call count and spend estimate for v2 (zero network, zero key)
uv run --frozen python scripts/record_cassettes.py --scenarios data/scenarios/runbook_triage_v2.json --dry-run

# 2. Export personal Google AI Studio GEMINI_API_KEY in your local shell, then record a 1-Scenario canary
uv run --frozen python scripts/record_cassettes.py --live --scenarios data/scenarios/runbook_triage_v2.json --limit 1 --output artifacts/canary_v2_cassette.json

# 3. Record the full v2 30-Scenario pack into a separate ledger under the <= $10.00 hard cap
uv run --frozen python scripts/record_cassettes.py --live --scenarios data/scenarios/runbook_triage_v2.json --output data/cassettes/runbook_triage_v2_live.json --cassette-id runbook-triage-v2 --spend-cap 10.00
```

## Clean-Room Status & License

- **License**: Licensed under [Apache-2.0](LICENSE).
- **Security**: See [SECURITY.md](SECURITY.md) for vulnerability reporting and fail-closed security boundaries.
- **Clean-room status**: Public-ready clean-room Apache-2.0 codebase with full git-history IP, secret, identity, `uv.lock`, SHA-256 lock, wheel/`twine`, and dual-ADK verification documented in [docs/audit-v0.4.0.md](docs/audit-v0.4.0.md).
