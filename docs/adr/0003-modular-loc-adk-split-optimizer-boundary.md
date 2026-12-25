---
status: accepted
---

# Modular Package Ceilings, ADK Subpackage Split, and Immutable Optimizer Boundary

For `v0.2.0`, we will replace the flat `2,500`-LOC non-adapter ceiling in `scripts/check_harness.py` with per-module ceilings (`core <= 2,500`, `context/ <= 600`, `graph/ <= 600`, `meta/ <= 700`, and `adapters/adk/ <= 1,800`), refactor the monolithic `src/tiergate/adapters/adk.py` into focused submodules (`plugin.py`, `quarantine.py`, `context_guard.py`, `telemetry.py`) while preserving `from tiergate.adapters.adk import TiergateAdkPlugin`, and restrict `Meta-Harness` strictly to declarative `Harness Candidate` parameters with cryptographic SHA-256 verification of `policy.py` and `grader.py` before and after every optimization run. Core non-adapter code already stands at `2,435 / 2,500` LOC at `v0.1.1`, so per-module budgets keep each new capability small and reviewable while preventing an automated optimizer from weakening safety gates or grading rules.

## Considered Options

- **Raise the flat non-adapter ceiling to `5,000` LOC**: Rejected because a single aggregate budget hides bloat across unrelated capabilities and weakens the inspectability discipline established in `ADR-0001`.
- **Extract `context`, `graph`, or `meta` into separate repositories**: Rejected because splitting a showcase workbench across multiple repos fragments the unified ablation ladder (`v0` through `v6`) and increases maintenance overhead.
- **Allow `Meta-Harness` to rewrite arbitrary Python files or prompt templates directly**: Rejected because unrestricted self-modification invites reward hacking against `Policy Gate` or grading assertions and breaks deterministic auditability.

## Consequences

- `scripts/check_harness.py` enforces per-module ceilings and continues blocking `google.adk` imports everywhere outside `src/tiergate/adapters/adk/`.
- Existing `v0.1.x` callers importing `TiergateAdkPlugin` from `tiergate.adapters.adk` remain backwards-compatible across the subpackage refactor.
- Every `Meta-Harness` run fails closed if `policy.py` or `grader.py` checksums drift, ensuring safety and evaluation integrity remain invariant during optimization.
