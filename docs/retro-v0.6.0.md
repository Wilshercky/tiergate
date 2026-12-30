# tiergate v0.6.0 Engineering Retrospective (Spec PR #79 through M26)

Date: 2026-12-30

## 1. Delivery Progression (Epic `#74`)

`tiergate v0.6.0` (epic `#74`) makes `tiergate`'s closed-world `Policy Document`, `Tool Policy`, `Audit Event`, and `Context Guard` stack usable without writing Python glue code, adding a stdlib `Policy CLI`, a local `argv`-only `Stdio MCP Proxy`, opt-in handshake-era (`<= 2025-11-25`) MCP Elicitation confirmations, and opt-in client-boundary MCP `Response Quarantine` while preserving `0` net LOC growth across `core`, `context`, `graph`, `meta`, `policies`, and `adapters/adk`, keeping `src/tiergate/policy.py` and `src/tiergate/grader.py` byte-identical, keeping `uv.lock` at `46` core packages (`0` `google-adk`, `0` `mcp`, `0` `opentelemetry*`), and preserving `460/460` `v1`+`v2` `Run Trace` hashes:

| PR | Milestone / Issue | Merge Commit | Scope & Outcome |
| --- | --- | --- | --- |
| `#79` | Spec & ADR-0008 | `553a2a25` | Locked `D1`-`D13`, added canonical terms #18-#20 (`Policy CLI`, `Stdio MCP Proxy`, `Response Quarantine`) to `GLOSSARY.md`, authored `ADR-0008` and `docs/specs/v0.6.0-cli-mcp-proxy-quarantine.md`, and closed Round-1 (`B1`-`B7`, `N1`-`N17`) + Round-2 (`R2-B1`, `R2-B2`) spec review findings before opening `M23`-`M26`. |
| `#80` | M23 (`#75`) | `32be46ee` | Registered `cli <= 600` and `proxy <= 700` plus headroom bumps (`guard <= 780`, `audit <= 500`, `adapters/mcp <= 650`) and AST guards `[cli-isolation]` / `[proxy-isolation]` in `scripts/check_harness.py`, registered `tiergate = "tiergate.cli:main"`, implemented stdlib `tiergate validate`, `tiergate simulate`, and `mcp-proxy` flag parser (`cli` `518/600` LOC), and closed Round-1 blockers `B1`-`B2` and nits `N1`-`N9`. |
| `#81` | M24 (`#76`) | `0cc73546` | Added single dual-major `mcp 1.x`/`2.x` accessor/copier writing real model field names, opt-in client-boundary `Response Quarantine` (`wrap_client_session` only, `tiergate_response_blocked: true` / `upstream_executed: true`, `TOOL_QUARANTINE` audit hook in `guard`), and opt-in handshake-era (`<= 2025-11-25`) MCP Elicitation (`adapters/mcp` `648/650`, `guard` `777/780`, `audit` `492/500`); closed Round-1 (`B1`-`B3`, `N1`/`N3`/`N5`/`N6`) and Round-2 (`R2-B1`, `R2-B2`, `D1`) blind-review findings. |
| `#82` | M25 (`#77`) | `78abb1a3` | Implemented local `argv`-only `Stdio MCP Proxy` (`src/tiergate/proxy/`, `686/700` LOC) wired lazily from `tiergate.cli._dispatch_mcp_proxy`, closed `PR #80 R2-N1` child `--json` stdout hygiene, added sanitized upstream `list_tools` errors, and closed Round-1 blockers `B1` (`initialize` hang on `SIGTERM`/`EOF`) and `B2` (stalled stdout pipe writer) plus nits `N2`/`N3`/`N6`/`N7`; verified offline across real `mcp==1.30.0` and `mcp==2.4.1`. |
| `#83` (Draft) | M26 (`#78`) | Release prep | Closed PR `#82` Round-2 carry-overs (`D1` oversized >4 MiB client frame stderr + exit `2`, `D2` `O_NONBLOCK` stdin `select` retry, `D4` closed stdin `<&-` no-traceback guard; `proxy` `693/700` LOC); shipped `examples/mcp_proxy_quickstart.py`, `examples/mcp_proxy_policy.json`, and bounded-timeout smoke tests; added Claude Desktop, Cursor, and Windsurf config snippets + `D5` piped stdin EOF docs in `README.md`; synced `SECURITY.md` (`v0.6.0` controls & scope boundaries including `M24 D2` and `M25 N5`), `CODING_STANDARDS.md`, and `tests/test_readme_benchmarks.py`; bumped `0.5.1 -> 0.6.0`; authored `docs/audit-v0.6.0.md` and `docs/retro-v0.6.0.md`; ran full offline & dual-major matrix. |

## 2. High-Value Blind-Review Learnings (`#79`-`#82`)

Keeping every milestone in **Draft PR until blind adversarial review returns PASS** caught real wire-level, dual-major, and process-lifecycle defects before merge:

- **Spec PR `#79` (Round 1 `B1`-`B7`, `N1`-`N17`; Round 2 `R2-B1`, `R2-B2`)**: Tightened the boundary between pre-execution `tiergate_blocked: true` and post-execution `tiergate_response_blocked: true` / `upstream_executed: true`, scoped `Response Quarantine` strictly to `wrap_client_session` (preventing ambiguous server-side raw return coercion), locked real-field `model_copy(update=...)` writes across `mcp 1.x` camelCase and `mcp 2.x` snake_case, and scoped `v0.6.0` Elicitation explicitly to handshake-era `<= 2025-11-25` sessions so `2026-07-28` fails closed pre-RPC.
- **M23 PR `#80` (Round 1 `B1`-`B2`, `N1`-`N9`; carried-over `R2-N1`)**: Hardened `[cli-isolation]` against assigned dynamic-import aliases (`im = importlib.import_module`), enforced strict no-op flag rejection (e.g., `--env-allowlist` without `--scrub-env`, `--approval-ttl-seconds` without `--enable-elicitation`), and identified the `mcp-proxy -- child --json` error stdout-hygiene edge case closed cleanly in M25 (`#82`) with subcommand-position scoping (`N6`).
- **M24 PR `#81` (Round 1 `B1`-`B3`, `N1`/`N3`/`N5`/`N6`; Round 2 `R2-B1`, `R2-B2`, `D1`)**:
  - Caught post-dispatch `Exception` escape paths in `wrap_client_session` so raw upstream `McpError`/`MCPError` and client-side `outputSchema` `RuntimeError` messages never reach the model while `asyncio.CancelledError` still propagates.
  - Separated plain `_copy_dual` (preserving `mcp 1.30.0` extra wire fields when quarantine is OFF) from quarantine-only `_qcopy` (stripping `__pydantic_extra__` including nested content item annotations when quarantine is ON), and normalized `result_type`/`resultType` to `"complete"` whenever declared on `mcp 2.x` result models.
- **M25 PR `#82` (Round 1 `B1`/`B2`, `N2`/`N3`/`N6`/`N7`; Round 2 carry-overs `D1`/`D2`/`D4`/`D5`/`N5`)**:
  - Replaced naive `sys.stdin` / `sys.stdout` stream plumbing with an eager daemon-threaded dup-fd stdin reader started before `upstream_session.initialize()` (preventing hung upstream initialization from ignoring `SIGTERM`/`EOF`, `B1`) and an abortable daemon-threaded raw-fd stdout writer with `BlockingIOError` `select` retry (preventing full stdout pipes from freezing the event loop, `B2`).
  - Closed the three Round-2 polish items in M26 within `proxy <= 700` LOC (`693/700`): `D1` (explicit `"Client frame exceeded 4 MiB limit"` stderr + exit `2` instead of silent exit `0`), `D2` (`BlockingIOError` `select` retry in the stdin reader mirroring the writer), and `D4` (`sys.stdin is None` guard for `<&-` closed stdin so zero `AttributeError` thread tracebacks reach stderr), while documenting `D5` (piped one-shot EOF) in `README.md` and `N5` (grandchild processes holding stdout open) in `SECURITY.md`.

## 3. Process Notes & Engineering Discipline

- **Real dual-major wire verification (`mcp 1.30.0` + `mcp 2.4.1`)**: Running real subprocess stdio JSON-RPC round-trips in offline disposable venvs caught `mcp 2.4.1`'s distinction between `ClientSession.initialize()` (which always sends `LATEST_HANDSHAKE_VERSION` `2025-11-25`) and `mcp.client.client.Client(mode="auto")` (which negotiates `2026-07-28`), proving both handshake-era accept and `2026-07-28` pre-RPC fail-closed behavior against real SDK wire frames with `0 skipped`.
- **Strict 11-bucket LOC discipline**: All 11 buckets landed strictly within `ADR-0008` ceilings with `0` net LOC growth across `core` (`2,501/2,520`), `context` (`585/600`), `graph` (`597/600`), `meta` (`686/700`), `policies` (`590/600`), and `adapters/adk` (`2,525/2,530`), and tight headroom across `audit` (`492/500`), `guard` (`777/780`), `adapters/mcp` (`648/650`), `cli` (`518/600`), and `proxy` (`693/700`).
- **Python 3.12 lockfile purity**: Running `UV_PYTHON=3.12` consistently preserved a 1-line `0.5.1 -> 0.6.0` diff across `46` locked packages (`0` `google-adk`, `0` `mcp`, `0` `opentelemetry*`).

## 4. Copy-Pasteable `v0.6.0` GitHub Release Notes

````markdown
## tiergate v0.6.0: Zero-Code Policy CLI, Stdio MCP Proxy & Opt-In Response Quarantine

`tiergate v0.6.0` makes `tiergate`'s closed-world `Policy Document`, `Tool Policy`, `Audit Event`, and `Context Guard` stack usable without writing Python glue code, adding a stdlib `Policy CLI`, a local `Stdio MCP Proxy` for Claude Desktop / Cursor / Windsurf, opt-in handshake-era MCP Elicitation confirmations, and opt-in client-boundary MCP `Response Quarantine`, with zero new core runtime dependencies.

### Highlights

- **Zero-new-dep stdlib `Policy CLI` (`tiergate`)**:
  - `tiergate validate --policy <path> [--json]`: Validate `schema_version: 1` JSON policies out of the box (or YAML with `tiergate[yaml]`) with deterministic exit codes (`0` valid, `2` error).
  - `tiergate simulate --policy <path> --tool <name> --args <json> [--json]`: Offline dry-run returning deterministic exit codes (`0` allow, `2` error, `3` deny, `4` approval required), secret-redacted `readback_summary`, separated `unverified_agent_text`, and canonical `call_sha256`.
- **Zero-code local `Stdio MCP Proxy` (`tiergate mcp-proxy`)**:
  - Wrap any local stdio MCP server (`tiergate mcp-proxy --policy <path> -- <cmd> [args...]`) with `argv`-only child execution (`shell=True` forbidden, zero listening ports), strict `stdout` JSON-RPC framing purity (all diagnostics/audit warnings on `stderr`, oversized `> 4 MiB` client frames fail closed with exit `2`), parent env pass-through by default with opt-in `--scrub-env` / `--env-allowlist`, tools-only closed-by-default downstream capabilities with `list_tools` pagination & sanitized upstream `list_tools` errors, upstream `ClientSession` advertising no `roots`/`sampling`/`elicitation`, `0o600` `--audit-jsonl` logging, and bounded `<= 5.0s` EOF/`SIGINT`/`SIGTERM` teardown.
  - Copy-pasteable JSON snippets for **Claude Desktop**, **Cursor**, and **Windsurf** in `README.md`.
- **Opt-in handshake-era MCP Elicitation (`--enable-elicitation`)**:
  - `require_approval` defaults to fail-closed pre-execution `CallToolResult(isError=True)` (`tiergate_blocked: true`) without contacting upstream.
  - Opt-in `--enable-elicitation` (`--approval-ttl-seconds`) checks negotiated form capability and protocol version `<= 2025-11-25` pre-RPC (failing closed pre-RPC on `2026-07-28` and URL-only clients), keeps verified readback + `call_sha256` prefix + TTL untruncated within `1,024` chars, and accepts ONLY explicit in-TTL `{"confirm": True}`.
- **Opt-in client-boundary `Response Quarantine` (`--quarantine-responses` / `enable_response_quarantine=True`)**:
  - Scoped strictly to `TiergateMcpGate.wrap_client_session` (off by default, preserving `v0.5.1` passthrough byte-for-byte).
  - Reuses `src/tiergate/context/` across `TextContent`, text `EmbeddedResource`, and recursive `structuredContent`/`structured_content` (leaving clean structured outputs unmodified for `outputSchema`, failing closed and dropping tainted/capped structured content, blocking binary media by default, catching post-dispatch upstream exceptions without leaking `str(exc)`).
  - Always returns a distinct post-execution payload (`tiergate_response_blocked: true`, `upstream_executed: true`, advising against blind retries) and emits `AuditEventKind.TOOL_QUARANTINE` sharing `invocation_id` and `call_sha256`.
- **Zero-key offline quickstart**:
  - `examples/mcp_proxy_quickstart.py` + `examples/mcp_proxy_policy.json` demonstrating `tiergate validate`, `tiergate simulate`, `tiergate mcp-proxy`, separated readback, `Response Quarantine`, and `0o600` JSONL audit logging with zero optional extras or API keys.

### Install

```bash
pip install tiergate          # Core + Policy CLI (validate/simulate) + ToolGuard
pip install "tiergate[yaml]"  # + YAML Policy Document support (PyYAML>=6.0)
pip install "tiergate[mcp]"   # + Stdio MCP Proxy & TiergateMcpGate (mcp>=1.0, verified on 1.30.0 & 2.4.1)
pip install "tiergate[adk]"   # + Google ADK plugin integration (google-adk>=1.14.0)
```

### Stability & Verification Guarantees

- Core runtime dependencies unchanged (`pydantic>=2.0`, `google-genai>=1.0`); `uv.lock` unchanged at `46` packages (`0` `google-adk`, `0` `mcp`, `0` `opentelemetry*`).
- Zero net LOC growth across `core`, `context`, `graph`, `meta`, `policies`, and `adapters/adk`; all 11 `ADR-0008` buckets within ceiling.
- Immutable optimizer SHA-256 locks (`policy.py`, `grader.py`) and `460/460` `v1`+`v2` `Run Trace` hashes byte-identical.
- Full verification details in `docs/audit-v0.6.0.md`.
````

## 5. `v0.6.0` Release Checklist

- [x] Close PR `#82` Round-2 carry-overs (`D1`, `D2`, `D4`) with offline regression tests inside `src/tiergate/proxy/ <= 700` LOC (`693/700`).
- [x] Ship zero-key `examples/mcp_proxy_quickstart.py`, `examples/mcp_proxy_policy.json`, and bounded-timeout smoke tests in `tests/test_quickstarts.py` (`0 skipped`).
- [x] Add Claude Desktop, Cursor, and Windsurf JSON config snippets + `D5` piped stdin EOF docs to `README.md`, and sync `SECURITY.md`, `CODING_STANDARDS.md`, and `tests/test_readme_benchmarks.py`.
- [x] Bump version `0.5.1 -> 0.6.0` in `pyproject.toml`, `src/tiergate/__init__.py`, and 1-line `uv.lock` (`46` packages).
- [x] Pass `make sync`, `make check` (`1,261 passed, 0 skipped`), `make gate` (`PASS`, `460/460`), `make demo` x2 byte-identical, `pre-commit` (`5/5`), `uv build --offline` + `twine check --strict` + 2-dep smoke, and offline disposable-venv matrix (`mcp==1.30.0`, `mcp==2.4.1`, `PyYAML==6.0.5`, `google-adk==2.17.1`).
- [x] Author `docs/audit-v0.6.0.md` and `docs/retro-v0.6.0.md` with clean-room verification and zero em/en dashes.
- [ ] Complete blind adversarial review and CI `check` green on PR `#83`, promote PR ready and merge to `main`.
- [ ] Operator post-merge: tag `v0.6.0`, publish wheel/sdist to PyPI, and publish GitHub Release using §4 notes above.
