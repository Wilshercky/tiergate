# tiergate v0.5.0 Clean-Room IP, Secret, Lockfile, SHA-256, Parity, Wheel, and LOC Audit

Audit date: 2026-12-28
Audit base commit on `main`: `21963aeca07d2e691388c31187990691416f2471` (branch `Wilshercky/tiergate-m22`, M22 `#66`, Part of `#62`)

## 1. Release Provenance (`v0.4.0 -> v0.5.0`, Epic `#62`)

| Stage | PR | Issue | Commit / State | Summary |
| --- | --- | --- | --- | --- |
| Baseline (`v0.4.0`) | `#61` | `#57` | `01ccdb2c` | Prior release baseline (`7` LOC buckets, `46` `uv.lock` packages, `460/460` traces) |
| Spec & ADR-0007 | `#67` | `#62` | `ddeaa5cf` | Glossary terms #16–#17 (`Policy Document`, `Tool Guard`), `ADR-0007`, `v0.5.0` spec (`Q1`–`Q14`) |
| M19 | `#68` | `#63` | `fef14542` | `guard/loader.py`, atomic extras (`yaml`, `mcp`), AST `[yaml-isolation]` & `[mcp-isolation]`, 9-bucket LOC sync |
| M20 | `#69` | `#64` | `aba46eec` | Standalone `ToolGuard`, `GuardSession`, `ApprovalRequest` TTL, `AuditSink` fail-closed latch (`guard` `699/700`) |
| M21 | `#70` | `#65` | `21963aec` | Single shared in-process `TiergateMcpGate` server & client wrappers (`adapters/mcp` `479/500`) |
| M22 | Draft PR | `#66` | Release prep | Offline quickstarts + smoke tests, docs/README/SECURITY/pyproject parity, `0.5.0` bump, audit/retro, full verification |

## 2. Automated & Manual Clean-Room, Secret, and Full Git-History Audit

Every tracked file in the working tree, the pre-M22 base history across `origin/main` and tags `v0.1.0` through `v0.4.0` up to `21963aeca07d2e691388c31187990691416f2471`, and the incremental M22 branch range (`21963aec..HEAD`) were audited using complementary checks:

1. **`scripts/check_cleanroom.py`** (secret patterns, non-placeholder provider key assignments, merge conflict markers, and forbidden corporate cloud/auth terms) — **0 findings**.
2. **`scripts/check_harness.py`** (AST-based `ADR-0001` / `ADR-0003` / `ADR-0005` / `ADR-0006` / `ADR-0007` isolation covering `[adk-isolation]`, `[otel-isolation]`, `[yaml-isolation]`, and `[mcp-isolation]`; 9-bucket LOC ceilings; frozen Pydantic models; anti-stub; anti-skip; and SHA-256 immutable target digest checks) — **0 errors**.
3. **Full git-history commit, tree, and blob scan** — separated into:
   - **Pre-M22 base snapshot (`origin/main` + tags `v0.1.0`–`v0.4.0` at `21963aec`)**: **129 commits**, **533 trees**, **608 unique blobs**, **129 tracked files** — **0** real secrets, **0** local workstation paths, **0** binary blobs (NUL-byte scan across all 608 blobs), and **0** forbidden corporate/cloud terms.
   - **Incremental M22 branch range (`21963aec..HEAD`, `134` tracked files at HEAD)**: **0** real secrets, **0** local workstation paths or private repo references, **0** binary blobs, **0** co-author trailers, and **0** new provider env-var literals across `git log`, `git diff`, and the Draft PR `#71` body.
4. **`tiergate.recorder.scan_for_secrets`** across all committed `data/` JSON ledgers and candidate artifacts — **0 findings**.

### Tracked File Coverage

| Scope | Pre-M22 Tracked Files | Post-M22 Tracked Files | `check_cleanroom.py` Findings | Real Secret / IP Findings |
| --- | ---: | ---: | ---: | ---: |
| `data/` (`cassettes/`, `scenarios/`, `fixtures/`, `candidates/`) | 9 | 9 | 0 | 0 |
| `docs/` (`adr/`, `agents/`, `assets/`, `specs/`, `testing/`, `audit/`, release docs) | 24 | 26 | 0 | 0 |
| `examples/` | 3 | 5 | 0 | 0 |
| `scripts/` | 6 | 6 | 0 | 0 |
| `src/tiergate/` (all 9 LOC buckets) | 39 | 39 | 0 | 0 |
| `tests/` (unit + `e2e/`) | 35 | 36 | 0 | 0 |
| `.github/` | 2 | 2 | 0 | 0 |
| Repository root (`README.md`, `LICENSE`, `SECURITY.md`, configs, docs) | 11 | 11 | 0 | 0 |
| **Total** | **129** | **134** | **0** | **0** |

## 3. Git History Identity Audit

- **Pre-M22 base snapshot (`origin/main` + tags `v0.1.0`–`v0.4.0` at `21963aeca07d2e691388c31187990691416f2471`, `129` commits)**:
  - **Authors**: `129/129` commits use the GitHub noreply address `40641443+Wilshercky@users.noreply.github.com` (`123` as `Wilshercky`, `6` GitHub UI merge commits using the account display name with the identical noreply address).
  - **Committers**: `Wilshercky <40641443+Wilshercky@users.noreply.github.com>` (`89` commits) and `GitHub <noreply@github.com>` (`40` PR merge commits).
  - **Co-author trailers**: **0** occurrences across all `129` commit messages.
- **Incremental M22 branch range (`21963aeca07d2e691388c31187990691416f2471..HEAD`)**:
  - **Authors & committers**: `100%` of M22 branch commits use `Wilshercky <40641443+Wilshercky@users.noreply.github.com>` with **0** co-author trailers.
  - **Employer domains, personal emails, or workstation paths**: **0** occurrences across commit metadata and commit messages.

## 4. License, Dependency, Atomic Extras, Import Isolation & `uv.lock` Purity Audit

Inspected `pyproject.toml`, `LICENSE`, `uv.lock` via `tomllib`, and fresh-process Python 3.12 imports:

- **Package version**: `0.5.0` aligned across `pyproject.toml`, `src/tiergate/__init__.py` (`__version__`, `0` net LOC delta), and the single `tiergate` package entry in `uv.lock`.
- **License**: `Apache-2.0` declared in `pyproject.toml` with complete Apache License 2.0 text in `LICENSE`.
- **Core runtime dependencies** (`pyproject.toml`): `pydantic>=2.0` and `google-genai>=1.0` only (`requires-python = ">=3.12"`).
- **Atomic optional extras** (`[project.optional-dependencies]`, no `[all]` meta-extra): `adk = ["google-adk>=1.14.0"]`, `yaml = ["pyyaml>=6.0"]`, `mcp = ["mcp>=1.0"]`.
- **`uv.lock` purity (`tomllib`)**: Exactly **46** locked packages total, **0** `google-adk` entries, **0** `mcp` entries, and **0** `opentelemetry*` entries; `pyyaml` enters solely as a transitive `dev` dependency of `pre-commit`. `git diff uv.lock` shows strictly the single 1-line `version = "0.4.0"` -> `"0.5.0"` change on `tiergate`, and `UV_PYTHON=3.12 make sync` succeeds with zero lockfile mutations.
- **Fresh-process import isolation (`Python 3.12`)**:
  - `import tiergate`: **0** optional packages (`google.adk`, `mcp`, `yaml`, `opentelemetry`) loaded in `sys.modules`.
  - `import tiergate.guard`: **0** optional packages loaded in `sys.modules`.
  - `import tiergate.adapters.mcp`: **0** optional packages loaded in `sys.modules`.

## 5. Immutable Optimizer Boundary SHA-256 Lock (`ADR-0003`–`ADR-0007`)

Verified via `UV_PYTHON=3.12 uv run --frozen python scripts/check_harness.py --print-hashes`, `data/candidates/v6_meta_tuned_v1.json`, and `UV_PYTHON=3.12 make gate`:

| Immutable Target | SHA-256 Digest | Status |
| --- | --- | --- |
| `src/tiergate/policy.py` | `cd528e158cc7fb85346998ce1be888e04fd6028d30cb332d2326379339f86969` | Byte-identical across `v0.1.1 -> v0.5.0` |
| `src/tiergate/grader.py` | `58dd79feefb3772452c8d51a38188cab3021d1253249633c0f7be68a1edcd5b3` | Byte-identical across `v0.2.2 -> v0.5.0` |
| Promoted `candidate_sha256` (`v6_meta_tuned_v1.json`) | `0b8ef74869c0ce754514f810c35c73dc857678504b79f63645ffb67dfbce3222` | Canonical `HarnessCandidate` JSON digest verified by `make gate` |
| Raw file SHA-256 (`data/candidates/v6_meta_tuned_v1.json`) | `2fda866904448d25a590953774dc417266aca92de9f7dceb3e1da55472a7fd6f` | Full on-disk candidate artifact envelope digest |

## 6. Offline Determinism, Wheel/`twine` Check, `460/460` Parity & Real PyPI Matrix

### Offline Deterministic Verification (`UV_PYTHON=3.12`, no provider credentials)

- **`UV_PYTHON=3.12 make sync`**: `PASS` (`44` core+dev packages installed from frozen `uv.lock`; `tiergate==0.5.0`).
- **`UV_PYTHON=3.12 make check`**: `PASS` (`ruff check`, `ruff format --check`, `scripts/check_cleanroom.py`, `scripts/check_harness.py`, strict `pyright` `0` errors / `0` warnings / `0` informations, offline `pytest` **`1,077 passed`**, including **`217` ADK-marked tests**, across all unit, quickstart, ADK, guard, MCP, and E2E suites).
- **`UV_PYTHON=3.12 make gate`**: `PASS` (`v1` `50/50` + `v2` `v6-meta-tuned` `30/30`, `0` gated bypasses across `v2`–`v6`, `$0.029590`).
- **`v1` + `v2` `Run Trace` hash parity vs `21963aeca07d2e691388c31187990691416f2471`**: **460 / 460** identical `Run Trace` hashes (`250` frozen `v1` traces across `v0`–`v3` + `v6`, plus `210` `v2` traces across `v0`–`v6`).
- **`UV_PYTHON=3.12 make demo` x2 byte-identity**: Both runs produce byte-identical `artifacts/ablation-report.html` with SHA-256 `c8d10fd0f7bf86f7348c74b44c48fe1b9294bdc744f9e49b83d0ace5fd8cf2b8`, dynamic `v0.5.0` title/heading/CLI chrome, and **0** stale `v0.4.0` / `v0.3.x` / `v0.2.x` strings (the hash shifts solely on the 3 dynamic `v0.4.0 -> v0.5.0` version chrome strings from the `v0.4.0` digest `622dd5c4830b72892394038845eb6224220b9010f9e13a8d6d809d7044a5cb77` with zero metric or trace changes; generated `artifacts/` removed before commit).
- **`UV_PYTHON=3.12 UV_FROZEN=1 uv run pre-commit run --all-files`**: `PASS` (**5/5** hooks).
- **`UV_PYTHON=3.12 uv build` + `uvx --offline twine check --strict dist/*` & Archive Contents**:
  - **Wheel (`dist/tiergate-0.5.0-py3-none-any.whl`)**: `PASSED` (`43` archive members: `39` package files under `tiergate/` + `4` `dist-info/` metadata files; **`0` `data/` files**; `Version: 0.5.0`, `License-Expression: Apache-2.0`, `Provides-Extra: adk, mcp, yaml`, `9` Trove classifiers, `12` keywords).
  - **Source distribution (`dist/tiergate-0.5.0.tar.gz`)**: `PASSED` (`135` files: all `134` tracked repository files + `PKG-INFO`; `dist/` deleted before commit).

### Real PyPI Disposable-Venv Wheel-Install Matrix (`Python 3.12`, no provider credentials)

All four disposable virtual environments installed the freshly built `tiergate-0.5.0-py3-none-any.whl` offline from the local `uv` cache (`--offline`) and were deleted immediately after verification (`0` remaining temp directories):

| Disposable Venv | Installed Package | Install Mode | Verified End-to-End Runtime Behaviors |
| --- | --- | --- | --- |
| `yaml` | `PyYAML==6.0.5` | `--offline` | `tiergate.__version__ == "0.5.0"`, YAML `Policy Document` loading, `ToolGuard` allow & `policy_denied`, duplicate-key rejection, anchor/alias rejection, malformed `!!map` rejection. |
| `mcp` | `mcp==2.4.1` | `--offline` | `tiergate.__version__ == "0.5.0"`, unmodified `examples/mcp_gate_quickstart.py` exit `0` (`server=1 client=1 both_allow=2 both_block_server=0 rewrap=1`, redacted read-back), plus `TiergateMcpGate(require_mcp_sdk=True)`, `MCPServer` + `LowLevelServer` + `ClientSession`, `list_tools()` filtering, real `mcp.types.CallToolResult` (`is_error=True` / `isError=True`). |
| `mcp1` | `mcp==1.30.0` | `--offline` | `tiergate.__version__ == "0.5.0"`, unmodified `examples/mcp_gate_quickstart.py` exit `0` (`server=1 client=1 both_allow=2 both_block_server=0 rewrap=1`, redacted read-back), plus `TiergateMcpGate(require_mcp_sdk=True)`, `FastMCP` + `LowLevelServer` + `ClientSession`, `list_tools()` filtering, real `mcp.types.CallToolResult(isError=True)`. |
| `adk` | `google-adk==2.17.1` | `--offline` | `tiergate.__version__ == "0.5.0"`, `examples/adk_hitl_audit_quickstart.py --json` exit `0`, `0`-byte stderr, `google_adk_bridge_status="native_verified"`, `plain_dict_fallback`, `["bk-native-ok"]`, `confirmation_expired`, `10` OTel events, `session.state == {}`. |

## 7. Exact Final 9-Bucket `ADR-0007` LOC Breakdown

Measured using the exact `scripts/check_harness.py` rule (non-empty, non-`#`-comment lines):

| Module Bucket | Files | LOC | `ADR-0007` Ceiling | Headroom | Net Delta vs `v0.4.0` | Optional-Stack Isolation |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `core` (`src/tiergate/*.py`) | 10 | **2,501** | 2,520 | 19 | `0` | No ADK, OTel, YAML, MCP |
| `context` (`src/tiergate/context/`) | 3 | **585** | 600 | 15 | `0` | No ADK, OTel, YAML, MCP |
| `graph` (`src/tiergate/graph/`) | 3 | **597** | 600 | 3 | `0` | No ADK, OTel, YAML, MCP |
| `meta` (`src/tiergate/meta/`) | 4 | **686** | 700 | 14 | `0` | No ADK, OTel, YAML, MCP |
| `policies` (`src/tiergate/policies/`) | 3 | **537** | 600 | 63 | `0` | No ADK, OTel, YAML, MCP |
| `audit` (`src/tiergate/audit/`) | 4 | **397** | 400 | 3 | `0` | Lazy OTel solely in `audit/sinks.py:_load_otel_trace()` |
| `guard` (`src/tiergate/guard/`) | 2 | **699** | 700 | 1 | `+699` (new) | Lazy YAML solely in `guard/loader.py:_load_yaml_module()` |
| `adapters/adk` (`src/tiergate/adapters/adk/` + `adapters/__init__.py`) | 7 | **2,498** | 2,500 | 2 | `0` | Lazy `google.adk` allowed; no OTel, YAML, MCP |
| `adapters/mcp` (`src/tiergate/adapters/mcp/`) | 2 | **479** | 500 | 21 | `+479` (new) | Lazy function-scoped `mcp` allowed; no ADK, OTel, YAML |

### File-by-File Breakdown

- **`core` (2,501 / 2,520)**: `__init__.py` (146), `cassette.py` (106), `genai_client.py` (319), `grader.py` (267), `harness.py` (575), `models.py` (304), `policy.py` (317), `provider.py` (64), `recorder.py` (238), `reporting.py` (165).
- **`context` (585 / 600)**: `__init__.py` (23), `guard.py` (460), `models.py` (102).
- **`graph` (597 / 600)**: `__init__.py` (17), `engine.py` (501), `models.py` (79).
- **`meta` (686 / 700)**: `__init__.py` (30), `engine.py` (217), `models.py` (212), `proposer.py` (227).
- **`policies` (537 / 600)**: `__init__.py` (8), `evaluator.py` (298), `models.py` (231).
- **`audit` (397 / 400)**: `__init__.py` (29), `models.py` (132), `redaction.py` (109), `sinks.py` (127).
- **`guard` (699 / 700)**: `__init__.py` (370), `loader.py` (329).
- **`adapters/adk` (2,498 / 2,500)**: `adapters/__init__.py` (14), `adk/__init__.py` (16), `adk/context_guard.py` (602), `adk/hitl.py` (251), `adk/plugin.py` (908), `adk/quarantine.py` (377), `adk/telemetry.py` (330).
- **`adapters/mcp` (479 / 500)**: `adapters/mcp/__init__.py` (4), `adapters/mcp/gate.py` (475).

`scripts/check_harness.py` exits `0` with `0` errors.

## 8. Deferred Non-Blocking Items & Post-Merge Release Gate

- **Deferred non-blocking code nit (from M20 `#69`)**: `N3` — replacing the internal positional tuple returned by `ToolGuard._begin` with a typed `_PendingApproval` `NamedTuple` inside `src/tiergate/guard/__init__.py` (deferred to avoid touching `src/tiergate/guard/` during M22's zero-LOC-growth release-prep milestone while `guard` sits at `699 / 700` LOC).
- **Deferred roadmap features (`v0.6.0`, per `ADR-0007` & Spec §1.2)**: Standalone stdio/HTTP MCP proxy daemon and MCP response-body quarantine remain scoped for `v0.6.0`.
- **Repository governance & post-merge `v0.5.0` release gate**: Existing tags `v0.1.0` through `v0.4.0` only (`v0.5.0` tag, PyPI publication, GitHub Release, and Wave 0 `gh repo edit` topic updates are intentionally NOT executed prior to blind review, operator approval, and merge to `main`).
