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
A deterministic pre-execution verdict on a proposed tool call (`allow`, `deny`, or `require_approval`), evaluated against either the built-in Runbook Triage rules or a user-defined `Tool Policy`, that fails closed on ambiguity.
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
A named configuration in the evaluation ladder (`v0-naive-fast` through `v6-meta-tuned`) isolating the reliability, safety, and cost effect of one architectural addition across the same Scenario pack.
_Avoid_: Variant, experiment, config

**Context Source**:
A provenance label and trust rank (`policy`, `tool_fact`, `runbook`, or `user_ticket`) attached to each fact entering a `Stage`, defining precedence when facts contradict.
_Avoid_: Origin, provider, metadata

**Context Projection**:
A deterministic, budgeted view of relevant facts and permitted tools assembled for one `Stage` or `Subtask`.
_Avoid_: Prompt builder, trimmer, window

**Subtask**:
One bounded unit of decomposed work with explicit dependencies, narrowed tool permissions, and declared context slices.
_Avoid_: Child job, worker step, node

**Task Graph**:
A bounded directed acyclic graph of `Subtask`s emitted by `Plan` and executed in deterministic topological order.
_Avoid_: Workflow tree, pipeline, plan DAG

**Meta-Harness**:
An offline, trace-driven optimization loop that generates and scores `Harness Candidate` changes from failed `Run Trace`s against a held-out `Scenario` split while keeping `Policy Gate` and grading rules immutable.
_Avoid_: Self-improving agent, auto-prompter, prompt optimizer

**Harness Candidate**:
A bounded, versioned set of tunable routing, context-budget, escalation, and decomposition parameters evaluated by the `Meta-Harness` without modifying `Policy Gate` or grading rules.
_Avoid_: Hyperparameters, config, preset

**Tool Policy**:
A user-defined, closed-world declaration of permitted tools, strict input expectations, and verdict rules (`allow`, `require_approval`, or `deny`) evaluated by the `Policy Gate` independently of the built-in Runbook Triage workflow and separate from context-level prompt-injection defenses.
_Avoid_: Policy profile, policy pack, rule set, allowlist config

**Audit Event**:
One immutable, secret-safe per-decision record emitted when a `Policy Gate`, human-approval lifecycle, output quarantine, context-budget guard, or model-tier routing step acts, supporting dispute review and distributed tracing separately from per-Stage `Run Trace` telemetry.
_Avoid_: Audit log, telemetry event, trace line

**Policy Document**:
A declarative, versioned policy specification defining tool rules, argument constraints, and approval requirements independently of any agent runtime.
_Avoid_: Policy config, rule file, policy pack

**Tool Guard**:
A runtime enforcement boundary that validates, gates, enforces approval requirements, and audits tool invocations against a policy without requiring a specific agent framework.
_Avoid_: Tool middleware, interceptor, policy wrapper

**Policy CLI**:
Command-line interface for validating declarative policy documents, simulating tool decisions with separated readback, and launching the stdio proxy.
_Avoid_: admin tool, policy runner, CLI wrapper

**Stdio MCP Proxy**:
Local subprocess bridge that exposes a closed-by-default MCP server (tools-only by default, with opt-in Resources and Prompts) over standard I/O in front of an existing MCP server command.
_Avoid_: proxy daemon, HTTP gateway, middleware server

**Response Quarantine**:
Opt-in inspection and isolation of untrusted tool outputs using prompt-injection detection, delimited wrapping, or fail-closed blocking before returning content to a model.
_Avoid_: output sanitizer, response filter, prompt cleaner

**Policy Scaffolder**:
Fail-closed CLI generator that inspects an offline tool schema file or local stdio MCP server and emits a valid Policy Document defaulting discovered rules to deny or require_approval while degrading unsupported schemas to deny.
_Avoid_: policy generator, auto-allow wizard, schema converter

**Declarative Policy Test**:
Versioned, data-only assertion suite executed offline by the Policy CLI to verify deterministic Policy Gate verdicts, reason codes, and separated readback outputs across tool, resource, and prompt surfaces.
_Avoid_: policy spec test, golden fixture, compliance script

**Continuation Elicitation**:
Single-round 2026-07-28 SEP-2322 MCP approval flow returning InputRequiredResult with an opaque single-use HMAC-SHA256 request_state token and verifying retried arguments and input_responses before upstream execution.
_Avoid_: stateless prompt retry, callback token, session resume
