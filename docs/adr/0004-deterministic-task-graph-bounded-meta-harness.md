---
status: accepted
---

# Deterministic Sequential Task Graph and Bounded Offline Meta-Harness

For `v0.2.0`, `Task Graph` execution in `src/tiergate/graph/` will run `Subtask`s sequentially in deterministic topological order (capped at `max_depth = 2`, `max_subtasks = 4`, with cycle rejection, flat fast-path preservation for single-unit work, full-graph halt on `Policy Gate` `deny`, and downstream-skip plus read-only sibling completion on `require_approval` or unrecovered faults), and `Meta-Harness` in `src/tiergate/meta/` will run strictly offline over a declarative `Harness Candidate` parameter space using a deterministic trace-guided baseline plus an optional `ProviderClient`-backed Gemini proposer, writing promoted winners solely to versioned JSON artifacts (such as `data/candidates/v6_meta_tuned.json`) after verifying held-out `v2` `val` improvement and zero regressions on frozen `v1` and safety. Sequential execution guarantees deterministic `Cassette` replay keys without concurrency jitter, and declarative artifact-only promotion prevents automated optimization from silently mutating source code, weakening safety gates, or drifting baseline ablation profiles (`v0`–`v5`).

## Considered Options

- **Parallel `asyncio` execution for independent `Subtask`s**: Rejected because concurrent provider dispatch complicates deterministic `Cassette` ordering and adds async error-handling complexity for minimal latency gain at `<= 4` subtasks.
- **Unrestricted LLM prompt-template or source-code rewriting in `Meta-Harness`**: Rejected because free-form code/prompt mutation invites reward hacking against grading assertions, weakens auditability, and breaks reproducibility across `v0`–`v5`.
- **In-place mutation of Python default constants on promotion**: Rejected because mutating code defaults blurs baseline `v0`–`v5` comparisons and makes diffs harder to audit and roll back than a versioned JSON artifact loaded explicitly by `v6-meta-tuned`.

## Consequences

- Every `v0`–`v6` ablation run and `Meta-Harness` CI run remains 100% deterministic and reproducible offline with zero API keys.
- `v0`–`v5` baselines stay untouched when `v6-meta-tuned` promotes a new `Harness Candidate` JSON artifact.
- `Task Graph` failures fail closed on `deny` while preserving traceable per-`Subtask` diagnostics in `Run Trace`.
