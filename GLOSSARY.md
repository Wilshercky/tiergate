# tiergate

A clean-room multi-stage LLM routing, policy-gating, and deterministic evaluation workbench for proving measurable reliability and cost improvements across model tiers.

## Language

**Stage**:
One bounded logical phase of a workflow (`Triage`, `Plan`, `Execute`, or `Verify`).
_Avoid_: Layer, step, node

**Tier**:
A named capability and cost slot (`fast`, `balanced`, or `frontier`) mapped by configuration to a concrete model for a given Stage.
_Avoid_: Model class, bucket

**Policy Gate**:
A deterministic pre-execution verdict on a proposed tool call (`allow`, `deny`, or `require_approval`) that fails closed on ambiguity.
_Avoid_: Guardrail, filter, check

**Scenario**:
A self-contained evaluation input specifying an expected tool contract, policy assertions, and grading criteria.
_Avoid_: Test case, fixture, prompt

**Run Trace**:
The immutable per-Stage record of routed Tier, latency, token counts, estimated cost, retries, tool calls, and Policy Gate verdicts for one execution.
_Avoid_: Log, transcript

**Cassette**:
A sanitized, recorded provider response ledger that replays a full evaluation suite deterministically offline with zero API keys.
_Avoid_: Mock, snapshot

**Ablation Profile**:
A named configuration in the evaluation ladder (`v0-naive-fast` through `v3-verify-escalate`) isolating the reliability, safety, and cost effect of one architectural addition across the same Scenario pack.
_Avoid_: Variant, experiment, config
