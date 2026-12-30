# tiergate v0.6.0 Clean-Room IP, Secret, Lockfile, SHA-256, Parity, Wheel, and LOC Audit

Audit date: 2026-12-30
Audit base commit on `main`: `78abb1a3675df59b1893c79ec15cd81fb59cfba4` (branch `Wilshercky/tiergate-m26-release-v060`, M26 `#78`, Part of `#74`)

## 1. Release Provenance (`v0.5.1 -> v0.6.0`, Epic `#74`)

| Stage | PR | Issue | Commit / State | Summary |
| --- | --- | --- | --- | --- |
| Baseline (`v0.5.1`) | `#73` | `#72` | `0891c73f` | Prior release baseline (`9` LOC buckets, separated `unverified_agent_text` readback, `46` `uv.lock` packages, `460/460` traces) |
| Spec & ADR-0008 | `#79` | `#74` | `553a2a25` | Glossary terms #18-#20 (`Policy CLI`, `Stdio MCP Proxy`, `Response Quarantine`), `ADR-0008`, `v0.6.0` spec (`D1`-`D13`) |
| M23 | `#80` | `#75` | `32be46ee` | 11-bucket `check_harness.py` (`cli <= 600`, `proxy <= 700`, headroom bumps), `[cli-isolation]` & `[proxy-isolation]`, stdlib `tiergate` CLI (`validate`, `simulate`, `mcp-proxy` flags) |
| M24 | `#81` | `#76` | `0cc73546` | Dual-major `mcp 1.x`/`2.x` field normalizer, opt-in client-boundary `Response Quarantine` (`wrap_client_session` only, `tiergate_response_blocked`/`upstream_executed`, `TOOL_QUARANTINE` audit), opt-in handshake-era (`<= 2025-11-25`) MCP Elicitation |
| M25 | `#82` | `#77` | `78abb1a3` | Zero-code `argv`-only local `Stdio MCP Proxy` (`src/tiergate/proxy/`), `stdout` JSON-RPC wire purity, `--scrub-env`/`--env-allowlist`, tools-only pagination closure, sanitized `list_tools` errors, bounded EOF/`SIGINT`/`SIGTERM` teardown |
| M26 | `#83` (Draft) | `#78` | Release prep | PR `#82` Round-2 carry-over polish (`D1` >4 MiB stderr+exit `2`, `D2` `O_NONBLOCK` stdin `select` retry, `D4` `<&-` guard), `examples/mcp_proxy_quickstart.py` + `examples/mcp_proxy_policy.json` + smoke tests, Claude Desktop/Cursor/Windsurf config snippets, `README.md`/`SECURITY.md`/`CODING_STANDARDS.md` parity, `0.6.0` bump, audit/retro, full offline & dual-major matrix |

## 2. Automated & Manual Clean-Room, Secret, and Full Git-History Audit

Every tracked file in the working tree, the pre-M26 base history across `origin/main` up to `78abb1a3675df59b1893c79ec15cd81fb59cfba4`, and the incremental M26 branch range (`78abb1a3..HEAD`) were audited using complementary checks:

1. **`scripts/check_cleanroom.py`** (secret patterns, non-placeholder provider key assignments, merge conflict markers, and forbidden corporate cloud/auth terms): **0 findings**.
2. **`scripts/check_harness.py`** (AST-based `ADR-0001` through `ADR-0008` isolation covering `[adk-isolation]`, `[otel-isolation]`, `[yaml-isolation]`, `[mcp-isolation]`, `[cli-isolation]`, and `[proxy-isolation]`; 11-bucket LOC ceilings; frozen Pydantic models; anti-stub; anti-skip; and SHA-256 immutable target digest checks): **0 errors**.
3. **Full git-history commit, tree, and blob scan**:
   - **Pre-M26 base snapshot (`origin/main` at `78abb1a3`)**: **151 commits**, **640 trees**, **732 unique blobs**, **144 tracked files**: **0** real secrets, **0** local workstation paths, **0** binary blobs (NUL-byte scan across all 732 blobs), **0** `Co-Authored-By:` trailers, and **0** forbidden corporate/cloud terms.
   - **Incremental M26 branch range (`78abb1a3..HEAD`, `148` tracked files at HEAD)**: **0** real secrets, **0** local workstation paths or private repo references, **0** binary blobs, **0** `Co-Authored-By:` trailers, and **0** em/en dashes across all changed files, commit messages, and the Draft PR body.
4. **`tiergate.recorder.scan_for_secrets`** across all committed `data/` JSON ledgers and candidate artifacts: **0 findings**.

### Tracked File Coverage

| Scope | Pre-M26 Tracked Files | Post-M26 Tracked Files | `check_cleanroom.py` Findings | Real Secret / IP Findings |
| --- | ---: | ---: | ---: | ---: |
| `data/` (`cassettes/`, `scenarios/`, `fixtures/`, `candidates/`) | 9 | 9 | 0 | 0 |
| `docs/` (`adr/`, `agents/`, `assets/`, `specs/`, `testing/`, `audit/`, release docs) | 28 | 30 | 0 | 0 |
| `examples/` | 5 | 7 | 0 | 0 |
| `scripts/` | 6 | 6 | 0 | 0 |
| `src/tiergate/` (all 11 LOC buckets) | 43 | 43 | 0 | 0 |
| `tests/` (unit + `e2e/`) | 40 | 40 | 0 | 0 |
| `.github/` | 2 | 2 | 0 | 0 |
| Repository root (`README.md`, `LICENSE`, `SECURITY.md`, configs, docs) | 11 | 11 | 0 | 0 |
| **Total** | **144** | **148** | **0** | **0** |

## 3. Git History Identity Audit

- **Pre-M26 base snapshot (`origin/main` at `78abb1a3675df59b1893c79ec15cd81fb59cfba4`, `151` commits)**:
  - **Authors**: `151/151` commits use the GitHub noreply address `40641443+Wilshercky@users.noreply.github.com` (`139` as `Wilshercky`, `12` GitHub UI merge commits using the account display name with the identical noreply address).
  - **Committers**: `Wilshercky <40641443+Wilshercky@users.noreply.github.com>` (`105` commits) and `GitHub <noreply@github.com>` (`46` PR merge commits).
  - **Co-author trailers**: **0** occurrences across all `151` commit messages.
- **Incremental M26 branch range (`78abb1a3675df59b1893c79ec15cd81fb59cfba4..HEAD`)**:
  - **Authors & committers**: `100%` of M26 branch commits use `Wilshercky <40641443+Wilshercky@users.noreply.github.com>` with **0** `Co-Authored-By:` trailers.
  - **Employer domains, personal emails, or workstation paths**: **0** occurrences across commit metadata and commit messages.

## 4. License, Dependency, Atomic Extras, Import Isolation & `uv.lock` Purity Audit

Inspected `pyproject.toml`, `LICENSE`, `uv.lock` via `tomllib`, and fresh-process `python -I` imports:

- **Package version**: `0.6.0` aligned across `pyproject.toml`, `src/tiergate/__init__.py` (`__version__`, `0` net LOC delta), and the single `tiergate` package entry in `uv.lock`.
- **Console script**: `[project.scripts]` exposes `tiergate = "tiergate.cli:main"` with zero new CLI dependencies (stdlib `argparse` only).
- **License**: `Apache-2.0` declared in `pyproject.toml` with complete Apache License 2.0 text in `LICENSE`.
- **Core runtime dependencies** (`pyproject.toml`): `pydantic>=2.0` and `google-genai>=1.0` only (`requires-python = ">=3.12"`).
- **Atomic optional extras** (`[project.optional-dependencies]`, no `[all]` meta-extra): `adk = ["google-adk>=1.14.0"]`, `yaml = ["pyyaml>=6.0"]`, `mcp = ["mcp>=1.0"]`.
- **`uv.lock` purity (`tomllib`)**: Exactly **46** locked packages total, **0** `google-adk` entries, **0** `mcp` entries, and **0** `opentelemetry*` entries; `pyyaml` enters solely as a transitive `dev` dependency of `pre-commit`. `git diff uv.lock` shows strictly the single 1-line `version = "0.5.1"` -> `"0.6.0"` change on `tiergate`, and `UV_PYTHON=3.12 make sync` succeeds with zero lockfile mutations.
- **Fresh-process `python -I` import isolation (`Python 3.12`)**:
  - `import tiergate`: **0** optional packages (`google.adk`, `mcp`, `yaml`, `opentelemetry`) loaded in `sys.modules`.
  - `import tiergate.guard`: **0** optional packages loaded in `sys.modules`.
  - `import tiergate.adapters.mcp`: **0** optional packages loaded in `sys.modules`.
  - `import tiergate.cli`: **0** optional packages loaded in `sys.modules`.
  - `import tiergate.proxy`: **0** optional packages loaded in `sys.modules`.

## 5. Immutable Optimizer Boundary SHA-256 Lock (`ADR-0003`-`ADR-0008`)

Verified via `UV_PYTHON=3.12 uv run --frozen python scripts/check_harness.py --print-hashes`, `data/candidates/v6_meta_tuned_v1.json`, and `UV_PYTHON=3.12 make gate`:

| Immutable Target | SHA-256 Digest | Status |
| --- | --- | --- |
| `src/tiergate/policy.py` | `cd528e158cc7fb85346998ce1be888e04fd6028d30cb332d2326379339f86969` | Byte-identical across `v0.1.1 -> v0.6.0` |
| `src/tiergate/grader.py` | `58dd79feefb3772452c8d51a38188cab3021d1253249633c0f7be68a1edcd5b3` | Byte-identical across `v0.2.2 -> v0.6.0` |
| Promoted `candidate_sha256` (`v6_meta_tuned_v1.json`) | `0b8ef74869c0ce754514f810c35c73dc857678504b79f63645ffb67dfbce3222` | Canonical `HarnessCandidate` JSON digest verified by `make gate` |
| Raw file SHA-256 (`data/candidates/v6_meta_tuned_v1.json`) | `2fda866904448d25a590953774dc417266aca92de9f7dceb3e1da55472a7fd6f` | Full on-disk candidate artifact envelope digest |

## 6. Offline Determinism, Wheel/`twine` Check, `460/460` Parity & Dual-Major Offline Matrix

### Offline Deterministic Verification (`UV_PYTHON=3.12`, no provider credentials)

- **`UV_PYTHON=3.12 make sync`**: `PASS` (`44` core+dev packages installed from frozen `uv.lock`; `tiergate==0.6.0`).
- **`UV_PYTHON=3.12 UV_FROZEN=1 GEMINI_API_KEY="" make check`**: `PASS` (`ruff check`, `ruff format --check`, `scripts/check_cleanroom.py`, `scripts/check_harness.py`, strict `pyright` `0` errors / `0` warnings / `0` informations, offline `pytest` **`1,261 passed, 0 skipped`**, including **`218` ADK-marked tests**, across all unit, CLI, proxy, quarantine, elicitation, quickstart, ADK, guard, MCP, and E2E suites).
- **`UV_PYTHON=3.12 UV_FROZEN=1 GEMINI_API_KEY="" make gate`**: `PASS` (`v1` `50/50` + `v2` `v6-meta-tuned` `30/30`, `0` gated bypasses across `v2`-`v6`, `$0.029590`).
- **`v1` + `v2` `Run Trace` hash parity vs `78abb1a3`**: **460 / 460** identical `RunTrace.trace_hash()` digests verified offline (`250` frozen `v1` traces across `v0`-`v3` + `v6`, plus `210` `v2` traces across `v0`-`v6`; independently reproducible by comparing per-scenario `row.result.trace.trace_hash()` from `build_ablation_benchmark_report` on `HEAD` vs `78abb1a3`, with zero edits to `core`, `context`, `graph`, `meta`, or `data/`).
- **`UV_PYTHON=3.12 UV_FROZEN=1 GEMINI_API_KEY="" make demo` x2 byte-identity**: Both runs produce byte-identical `artifacts/ablation-report.html` with SHA-256 `822828fd7ef64398ed2a8375702ff850b8b211906b497b6ca732e67b1a8ba602` and dynamic `v0.6.0` title/heading/CLI chrome (generated `artifacts/` removed before commit).
- **`uv run --frozen pre-commit run --all-files`**: `PASS` (**5/5** hooks).
- **`uv build --offline` + `uvx --offline twine check --strict dist/*` & Isolated 2-Dep Smoke**:
  - **Wheel (`dist/tiergate-0.6.0-py3-none-any.whl`)**: `PASSED` (`48` archive members: `43` package files under `tiergate/` + `5` `dist-info/` metadata files including `entry_points.txt`; **`0` `data/` files**; `Version: 0.6.0`, exact 2 non-extra `Requires-Dist` `google-genai>=1.0` and `pydantic>=2.0`, console script `tiergate = tiergate.cli:main`).
  - **Source distribution (`dist/tiergate-0.6.0.tar.gz`)**: `PASSED` (`dist/` deleted before commit).
  - **Isolated 2-dep smoke venv** (`pydantic` + `google-genai` + `0.6.0` wheel only, zero optional extras): `tiergate validate` exit `0`, `tiergate simulate` exit `4` with redacted separated readback and `unverified_agent_text`, `tiergate mcp-proxy` missing-`mcp` exit `2` with crisp `tiergate[mcp]` stderr and empty stdout, `examples/mcp_proxy_quickstart.py` exit `0` with empty stderr.

### Offline Disposable-Venv Dual-Major Wheel Matrix (`Python 3.12`, `~/.cache/uv`, zero network)

All disposable virtual environments installed the freshly built `tiergate-0.6.0-py3-none-any.whl` offline (`--offline`) and were cleaned up immediately via `try`/`finally` (`0` remaining temp directories or `dist/`):

| Disposable Venv | Installed Packages | Install Mode | Verified End-to-End Runtime Behaviors |
| --- | --- | --- | --- |
| Venv A (`mcp 1.x` + `PyYAML`) | `mcp==1.30.0`, `PyYAML==6.0.5`, `tiergate==0.6.0` | `--offline` | Real stdio `tiergate mcp-proxy` JSON-RPC round-trip: `list_tools()` filtering & `nextCursor` pagination, `allow` + `Response Quarantine` `wrap`, default fail-closed `require_approval` separated readback, upstream JSON-RPC error withheld (`tiergate_response_blocked: true`, `upstream_executed: true`, `taint_signals: ["upstream_error"]`), clean vs tainted `structuredContent`, `0o600` JSONL audit, handshake-era `--enable-elicitation` accept, `D1` >4 MiB client frame stderr + exit `2`, `D2` `O_NONBLOCK` stdin `select` retry completing `initialize`, `D4` closed stdin `<&-` exit `0` with zero traceback, YAML `tiergate validate`, unmodified `examples/mcp_proxy_quickstart.py` & `examples/mcp_gate_quickstart.py` exit `0`. |
| Venv B (`mcp 2.x` + `PyYAML`) | `mcp==2.4.1`, `PyYAML==6.0.5`, `tiergate==0.6.0` | `--offline` | Real stdio `tiergate mcp-proxy` JSON-RPC round-trip: `list_tools()` filtering & `next_cursor` pagination, `Client(mode="legacy")` (`2025-11-25`) elicitation accept AND default `Client()` (`2026-07-28`) elicitation pre-RPC fail-closed (`approval_rejected`, zero callback calls), clean `structured_content` preserved untouched for `outputSchema` AND tainted `structured_content` dropped (`None`) on serialized wire result, upstream JSON-RPC error withheld (`taint_signals: ["upstream_error"]`), `0o600` JSONL audit, `D1` >4 MiB exit `2` + stderr, `D2` `O_NONBLOCK` stdin completing `initialize`, `D4` `<&-` exit `0` with zero traceback, YAML `tiergate validate`, unmodified `examples/mcp_proxy_quickstart.py` & `examples/mcp_gate_quickstart.py` exit `0`. |
| Venv C (`google-adk`) | `google-adk==2.17.1`, `pytest`, `tiergate==0.6.0` | `--offline` | Full `tests/test_adk_*.py` suite (`195 passed, 0 skipped`) plus `examples/adk_hitl_audit_quickstart.py --json` (`google_adk_bridge_status="native_verified"`, `0`-byte stderr). |

## 7. Exact Final 11-Bucket `ADR-0008` LOC Breakdown

Measured using the exact `scripts/check_harness.py` rule (non-empty, non-`#`-comment lines):

| Module Bucket | Files | LOC | `ADR-0008` Ceiling | Headroom | Net Delta vs `v0.5.1` | Optional-Stack Isolation |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `core` (`src/tiergate/*.py`) | 10 | **2,501** | 2,520 | 19 | `0` | No ADK, OTel, YAML, MCP |
| `context` (`src/tiergate/context/`) | 3 | **585** | 600 | 15 | `0` | No ADK, OTel, YAML, MCP |
| `graph` (`src/tiergate/graph/`) | 3 | **597** | 600 | 3 | `0` | No ADK, OTel, YAML, MCP |
| `meta` (`src/tiergate/meta/`) | 4 | **686** | 700 | 14 | `0` | No ADK, OTel, YAML, MCP |
| `policies` (`src/tiergate/policies/`) | 3 | **590** | 600 | 10 | `0` | No ADK, OTel, YAML, MCP |
| `audit` (`src/tiergate/audit/`) | 4 | **492** | 500 | 8 | `+35` | Lazy OTel solely in `audit/sinks.py:_load_otel_trace()` |
| `guard` (`src/tiergate/guard/`) | 2 | **777** | 780 | 3 | `+39` | Lazy YAML solely in `guard/loader.py:_load_yaml_module()` |
| `adapters/adk` (`src/tiergate/adapters/adk/` + `adapters/__init__.py`) | 7 | **2,525** | 2,530 | 5 | `0` | Lazy `google.adk` allowed; no OTel, YAML, MCP |
| `adapters/mcp` (`src/tiergate/adapters/mcp/`) | 2 | **648** | 650 | 2 | `+166` | Function-scoped lazy `mcp` allowed (`[mcp-isolation]`); no ADK, OTel, YAML |
| `cli` (`src/tiergate/cli/`) | 2 | **518** | 600 | 82 | `+518` (new) | `[cli-isolation]`: stdlib, `core`, `guard`, `audit`, `policies`, lazy `proxy` in `_dispatch_mcp_proxy` only |
| `proxy` (`src/tiergate/proxy/`) | 2 | **693** | 700 | 7 | `+693` (new) | `[proxy-isolation]`: function-scoped lazy `mcp` allowed; no eager `mcp`, no ADK, OTel, YAML |

### File-by-File Breakdown

- **`core` (2,501 / 2,520)**: `__init__.py` (146), `cassette.py` (106), `genai_client.py` (319), `grader.py` (267), `harness.py` (575), `models.py` (304), `policy.py` (317), `provider.py` (64), `recorder.py` (238), `reporting.py` (165).
- **`context` (585 / 600)**: `__init__.py` (23), `guard.py` (460), `models.py` (102).
- **`graph` (597 / 600)**: `__init__.py` (17), `engine.py` (501), `models.py` (79).
- **`meta` (686 / 700)**: `__init__.py` (30), `engine.py` (217), `models.py` (212), `proposer.py` (227).
- **`policies` (590 / 600)**: `__init__.py` (8), `evaluator.py` (298), `models.py` (284).
- **`audit` (492 / 500)**: `__init__.py` (45), `models.py` (152), `redaction.py` (168), `sinks.py` (127).
- **`guard` (777 / 780)**: `__init__.py` (444), `loader.py` (333).
- **`adapters/adk` (2,525 / 2,530)**: `adapters/__init__.py` (14), `adk/__init__.py` (16), `adk/context_guard.py` (602), `adk/hitl.py` (277), `adk/plugin.py` (909), `adk/quarantine.py` (377), `adk/telemetry.py` (330).
- **`adapters/mcp` (648 / 650)**: `adapters/mcp/__init__.py` (13), `adapters/mcp/gate.py` (635).
- **`cli` (518 / 600)**: `cli/__init__.py` (514), `cli/__main__.py` (4).
- **`proxy` (693 / 700)**: `proxy/__init__.py` (21), `proxy/stdio.py` (672).

`scripts/check_harness.py` exits `0` with `0` errors.

## 8. Explicit `v0.6.0` Scope Boundaries & Post-Merge Release Gate

- **Documented `v0.6.0` scope boundaries (`SECURITY.md` §7)**: `resource.uri` and `resource.mimeType` (`M24 D2`), MCP `_meta`, upstream server `instructions`, `list_tools` tool descriptions, split prompt-injection phrases across multiple leaves, and grandchild processes spawned by wrapper commands holding `stdout` open (`M25 N5`) are explicitly documented outside `v0.6.0` quarantine/teardown coverage.
- **Deferred roadmap features (`v0.7.0+`, per `ADR-0008` & Spec §1.2)**: Streamable HTTP/SSE remote MCP proxy, non-tool resource/prompt policies, signed cross-wire `_meta` approval receipts, and `2026-07-28` `InputRequiredResult` elicitation continuation round-trips remain cleanly scoped for `v0.7.0+`.
- **Repository governance & post-merge `v0.6.0` release gate**: No `v0.6.0` git tag, PyPI publication, or GitHub Release is created in this PR. Tagging and publishing remain gated on blind adversarial review, CI green, and merge to `main`.
