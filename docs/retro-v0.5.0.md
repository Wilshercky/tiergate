# tiergate v0.5.0 Engineering Retrospective (Spec PR #67 through M22)

Date: 2026-12-28

## 1. Delivery Progression (Epic `#62`)

`tiergate v0.5.0` (epic `#62`) extended `tiergate`'s closed-world `Tool Policy` and `Audit Event` stack outside Google ADK — adding a strict `schema_version: 1` declarative `Policy Document` loader, a framework-agnostic standalone `Tool Guard`, and a single shared in-process `TiergateMcpGate` engine for MCP servers and clients — while preserving `0` net LOC growth across all 7 existing `v0.4.0` packages, keeping `src/tiergate/policy.py` and `src/tiergate/grader.py` byte-identical, keeping `uv.lock` at `46` core packages (`0` `google-adk`, `0` `mcp`, `0` `opentelemetry*`), and preserving `460/460` `v1`+`v2` `Run Trace` hashes:

| PR | Milestone / Issue | Merge Commit | Scope & Outcome |
| --- | --- | --- | --- |
| `#67` | Spec & ADR-0007 | `ddeaa5cf` | Locked `Q1`–`Q14`, added canonical terms #16 (`Policy Document`) and #17 (`Tool Guard`) to `GLOSSARY.md`, authored `ADR-0007` and `docs/specs/v0.5.0-policy-doc-guard-mcp.md`, and closed Round-1 (`B1`–`B5`, `N1`–`N6`) + Round-2 (`R2-1`, `R2-2`, `C1`–`C3`) blind review findings before opening `M19`–`M22`. |
| `#68` | M19 (`#63`) | `fef14542` | Registered `guard <= 700` and `adapters/mcp <= 500` in `scripts/check_harness.py`, added AST `[yaml-isolation]` and `[mcp-isolation]` guards, expanded `README.md` and `tests/test_readme_benchmarks.py` from 7 to 9 LOC buckets, added atomic optional extras `yaml` and `mcp` (no `[all]`), added `tomllib` `uv.lock` purity tests, and implemented `src/tiergate/guard/loader.py` (`load_tool_policy`, `loads_tool_policy`, exact type-before-value validators, 5-point callable compatibility). |
| `#69` | M20 (`#64`) | `aba46eec` | Implemented standalone `ToolGuard`, `@guard.tool`, `guard_tool`, `GuardSession`, frozen redacted `ApprovalRequest`, typed fail-closed exceptions (`ToolPolicyBlockedError` / `ToolPolicyDeniedError` / `ToolApprovalRequiredError`), pre-`ToolCall` canonical `tool_name` (`"<invalid>"`) and raw `list` checks, approval TTL + `5.0s` backward clock-skew guard, and pinned `AuditSink` sessions (`guard` `699 / 700` LOC). |
| `#70` | M21 (`#65`) | `21963aec` | Implemented single shared in-process `TiergateMcpGate` engine (`adapters/mcp` `479 / 500` LOC) for MCP servers (`FastMCP` / `MCPServer` / low-level `mcp.server.Server` / `wrap_tool_handler`) and clients (`ClientSession` `call_tool` / `list_tools`), redacted `CallToolResult(isError=True)`, `list_tools()` filtering, and independent cross-boundary `1 / 1 / 2 / 0` enforcement; verified on real PyPI `PyYAML==6.0.5`, `mcp==2.4.1`, and `mcp==1.30.0`. |
| M22 | M22 (`#66`) | Release prep | Shipped offline core-only `examples/policy_guard_quickstart.py`, `examples/mcp_gate_quickstart.py`, and `tests/test_quickstarts.py`; updated `README.md` (architecture diagram, `1 / 1 / 2 / 0` contract, extras, links), `SECURITY.md`, `CODING_STANDARDS.md`, `pyproject.toml` keywords/classifiers, and `tests/test_readme_benchmarks.py`; bumped `0.4.0 -> 0.5.0` across `pyproject.toml`, `src/tiergate/__init__.py`, and 1-line `uv.lock`; authored `docs/audit-v0.5.0.md` and `docs/retro-v0.5.0.md`; ran full release-readiness & real PyPI disposable-venv matrix. |

## 2. High-Value Astra Blind-Review Learnings (`#67`–`#70`)

Keeping every milestone in **Draft PR until blind adversarial review returns PASS** eliminated subtle fail-open and boundary drift bugs before merge:

- **Spec PR `#67` (2 rounds: `B1`–`B5`, `N1`–`N6`, `R2-1`, `R2-2`, `C1`–`C3`)**: Caught Pydantic `Literal` coercion (`True`/`1.0` matching `Literal[1]`), `ToolCall` freezing `tuple` into the same normalized shape as `list` (leading to pre-`ToolCall` raw `type(v) is list` checks), runtime `tool_name` trimming ambiguity (leading to pre-`ToolCall` canonical `tool_name` validation and `"<invalid>"` normalization), keeping `DETAIL_AUDIT_LATCHED` strictly audit-only, and zero-collision positional-only `call(func, /, *args, **kwargs)`.
- **M19 PR `#68` (`647d304`)**: Split duplicate-function vs missing-rule diagnostics in `loader.py` and tightened scalar float type assertions (with `N2` scalar float parity follow-up tests closed in M20).
- **M20 PR `#69` (`d1a38e5`, Round 1 `B1`–`B4`, `N1`/`N4`)**:
  - Rechecked session closed state and strict audit latch **after** `approval_handler` returns (and before unexpected-awaitable `HITL_RESOLVED` on the sync path, after closing leaked coroutines) so suspended approvals cannot outlive session exit or bypass a mid-flight sibling latch.
  - Restored explicit `isinstance(node, ym.MappingNode)` validation in `_StrictLoader.construct_mapping` before iterating `node.value` so malformed explicit `!!map` YAML tags fail closed with `ValueError`.
  - Normalized `RecursionError` on cyclic inputs during `ToolCall` construction into an audited `ToolPolicyDeniedError(SCHEMA_VIOLATION)`.
  - Serialized stateless counter allocation under `_lock`, disposed ephemeral stateless state in `try/finally`, and checked duplicate active `invocation_id` before `max_active_sessions` capacity.
- **M21 PR `#70` (Round 1 `2923591` `B1`–`B3`; Round 2 `5b88078` `B2.1`–`B2.2`)**:
  - Made `wrap_client_session` idempotent per gate (returning the existing proxy on identical options, rewrapping the raw session without nesting on changed options, and preserving independent stacking across distinct gates).
  - Hardened `wrap_tool_handler` to always run `sig.bind(*args, **kwargs)` + `apply_defaults()` before mapping extraction, select mapping mode statically from the 1-parameter non-variadic signature and rule fields, reject key overlap between `**kwargs` and bound parameters, reject non-empty `*args`, and verify pre-`ALLOW` deliverability.
  - Made the independent cross-boundary `1 / 1 / 2 / 0` trust-boundary contract explicit in docstrings, tests, and docs rather than introducing cross-boundary bypass shortcuts.

## 3. Process Notes & Engineering Discipline

- **M22 quickstart timeout bounds**: Enforcing explicit `timeout=15` on subprocess invocations in `tests/test_quickstarts.py` and an `asyncio.wait_for(..., timeout=5.0)` coroutine bound in `examples/mcp_gate_quickstart.py` keeps the M22 quickstart smoke checks bounded so stalled subprocesses or async calls fail fast instead of hanging.
- **Strict 9-bucket LOC discipline**: All nine buckets landed cleanly under ceiling with zero growth across the 7 existing `v0.4.0` packages — `core` `2,501/2,520`, `context` `585/600`, `graph` `597/600`, `meta` `686/700`, `policies` `537/600`, `audit` `397/400`, `guard` `699/700`, `adapters/adk` `2,498/2,500`, `adapters/mcp` `479/500`.
- **Cross-boundary contract clarity**: Documenting `wrap_server` and `wrap_client_session` as independent trust boundaries (`1 / 1 / 2 / 0`, same-boundary rewrap using the same gate instance = `1`, while distinct gate instances intentionally stack) kept `TiergateMcpGate` both simpler and safer — server enforcement can never be weakened by client-side state.
- **Python 3.12 lockfile hygiene**: Running `UV_PYTHON=3.12` consistently prevented host Python 3.15 from mutating `uv.lock`, preserving a 1-line `0.4.0 -> 0.5.0` lockfile diff across `46` packages.

## 4. Copy-Pasteable `v0.5.0` GitHub Release Notes

````markdown
## tiergate v0.5.0 — Declarative Policy Documents, Standalone Tool Guard & In-Process MCP Gate

`tiergate v0.5.0` brings `tiergate`'s closed-world `Tool Policy`, redacted approval TTLs, and fail-closed `Audit Event` pipelines to **any Python application and any Model Context Protocol (MCP) server or client** — with zero new core runtime dependencies.

### Highlights

- **Declarative `Policy Document` loader (`tiergate.guard`)**:
  - Load strict `schema_version: 1` JSON policies out of the box with stdlib `json`, or YAML policies via the atomic optional extra `pip install "tiergate[yaml]"`.
  - Fail-closed parsing: duplicate JSON/YAML key rejection, YAML anchor/alias/merge & malformed `!!map` tag rejection, `256 KiB` size cap, `16`-level nesting cap, exact runtime type-before-value validators, and 5-point inline-vs-callable compatibility checks.
- **Standalone framework-agnostic `Tool Guard` (`tiergate.guard`)**:
  - Guard sync and async Python callables via `ToolGuard`, `@guard.tool`, `guard_tool`, and collision-free positional-only `call(func, /, *args, **kwargs)` / `acall(...)`.
  - Frozen immutable `validated_snapshot`, secret-redacted `ApprovalRequest` TTL with integer-microsecond expiry & `5.0s` backward clock-skew guard, static `REASON_CODE_DEFAULT_DETAILS` exception details, ephemeral stateless request isolation, and pinned `guard.session(...)` `AuditSink` fail-closed latching.
- **Single shared in-process `TiergateMcpGate` (`tiergate.adapters.mcp`)**:
  - Wrap MCP servers (`FastMCP`, `MCPServer`, low-level `mcp.server.Server`, or duck-typed handlers via `wrap_server` / `wrap_tool_handler`) and MCP clients (`ClientSession` via `wrap_client_session`) with atomic optional extra `pip install "tiergate[mcp]"`.
  - Independent cross-boundary trust enforcement (`1 / 1 / 2 / 0`; same-boundary rewrap using the same gate instance is idempotent `1`, while distinct gate instances intentionally stack), default `list_tools()` filtering (`DENY` and undeclared tools hidden), and MCP-compliant secret-redacted `CallToolResult(isError=True)` JSON payloads.
- **Copy-pasteable offline quickstarts**:
  - `examples/policy_guard_quickstart.py` — JSON/YAML `Policy Document` + `ToolGuard` + redacted `ApprovalRequest` TTL + `0o600` `JsonlAuditSink`
  - `examples/mcp_gate_quickstart.py` — `TiergateMcpGate` server & client wrapping + `list_tools()` filtering + `1 / 1 / 2 / 0` cross-boundary verification
  - `examples/adk_hitl_audit_quickstart.py` — Google ADK HITL TTL, redacted read-back, JSONL + OTel `AuditEvent`, and model-tier routing

### Install

```bash
pip install tiergate          # Core + JSON Policy Document + standalone ToolGuard
pip install "tiergate[yaml]"  # + YAML Policy Document support (PyYAML>=6.0)
pip install "tiergate[mcp]"   # + MCP SDK integration (mcp>=1.0)
pip install "tiergate[adk]"   # + Google ADK plugin integration (google-adk>=1.14.0)
```

### Stability & Verification Guarantees

- Core runtime dependencies unchanged (`pydantic>=2.0`, `google-genai>=1.0`); `0` `google-adk`, `0` `mcp`, `0` `opentelemetry*` in core `uv.lock`.
- Zero net LOC growth across all 7 existing `v0.4.0` packages; all 9 `ADR-0007` buckets within ceiling.
- Immutable optimizer SHA-256 locks (`policy.py`, `grader.py`) and `460/460` `v1`+`v2` `Run Trace` hashes byte-identical.
- Full verification details in `docs/audit-v0.5.0.md`.
````

## 5. Wave 0–3 Promotion & Adoption Checklist

### Wave 0 — Pre-Tag Polish (Operator Action After Merge, Before Tagging `v0.5.0`)

`google-adk` is already present among the repository's 7 existing GitHub topics (`agent-security`, `gemini`, `google-adk`, `llm-evaluation`, `llm-routing`, `prompt-injection`, `python`). Copy-pasteable (**UNEXECUTED** during M22) minimal command adding the 5 missing topics so all 6 target topics (`mcp`, `google-adk`, `ai-agents`, `guardrails`, `pydantic`, `opentelemetry`) are active:

```bash
gh repo edit Wilshercky/tiergate --add-topic mcp --add-topic ai-agents --add-topic guardrails --add-topic pydantic --add-topic opentelemetry
```

- [x] Ship copy-pasteable offline core-only quickstarts (`examples/policy_guard_quickstart.py`, `examples/mcp_gate_quickstart.py`) + smoke tests (`tests/test_quickstarts.py`).
- [x] Sync `README.md` architecture diagram, 9-bucket LOC table, `1 / 1 / 2 / 0` MCP contract, atomic extras, `SECURITY.md`, and `CODING_STANDARDS.md`.
- [x] Refresh PyPI Trove classifiers and keywords in `pyproject.toml`.
- [ ] After blind review and merge to `main`, run the Wave 0 `gh repo edit` topics command above before tagging `v0.5.0`, then execute the operator-approved `v0.5.0` tag, PyPI publish, and GitHub Release creation using §4 notes above.

### Wave 1 — Release Distribution (Days 0–2 Post-PyPI)

- [ ] Publish `v0.5.0` GitHub Release referencing PyPI and all three quickstarts.
- [ ] Post a concise Show & Tell summary in Google ADK Discussions (strictly separate from upstream code PRs).
- [ ] Submit `TiergateMcpGate` to curated public MCP directories and awesome lists (owner-reviewed).

### Wave 2 — Technical Engineering Articles (Days 3–10 Post-PyPI)

- [ ] Publish reproducible technical articles (owner-reviewed, 100% public & clean-room):
  1. *"Why prompt-only tool guardrails fail (and how a 15-line YAML policy fixes Python, MCP & ADK)"*
  2. *"Deterministic offline testing for AI tool safety with zero LLM flake"*

### Wave 3 — Official Integration Catalog Gate (Weeks 3–6, Before Downstream Docs PR)

Do **not** open a downstream Google ADK official integrations docs PR until all organic maturity gates are satisfied:

- [ ] `>= 3–4` weeks of continuous public history across `v0.4.0`–`v0.5.0+`
- [ ] `>= 25–50` organic GitHub stars
- [ ] `>= 1,000+` real PyPI downloads
- [ ] Concrete external user signal (issues, discussions, or third-party references)
- [ ] Owner review and approval of every external post and downstream docs PR
