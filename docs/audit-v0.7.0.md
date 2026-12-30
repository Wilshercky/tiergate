# tiergate v0.7.0 Clean-Room IP, Secret, Lockfile, SHA-256, Parity, Wheel, and LOC Audit

Audit date: 2026-12-30
Audit base commit on `main`: `cdc9cd4560f8131bb08f9e537e3d6930e11e270b` (branch `Wilshercky/tiergate-m30-release-v070`, M30 `#88`, Part of `#84`)

## 1. Release Provenance (`v0.6.0 -> v0.7.0`, Epic `#84`)

| Stage | PR | Issue | Commit / State | Summary |
| --- | --- | --- | --- | --- |
| Baseline (`v0.6.0`) | `#83` | `#78` | `8a73bc85` | Prior release baseline (`11` LOC buckets, stdlib `Policy CLI`, local `Stdio MCP Proxy`, handshake-era Elicitation, client-boundary `Response Quarantine`, `46` `uv.lock` packages, `460/460` traces) |
| Spec & ADR-0009 | `#89` | `#84` | `e06e1de7` | Glossary terms #21-#23 (`Policy Scaffolder`, `Declarative Policy Test`, `Continuation Elicitation`), `ADR-0009`, `v0.7.0` spec (`D1`-`D12`, Round-1 `B1`-`B6`/`N1`-`N11` and Round-2 `R2-1`/`R2-2`/`R2-4`-`R2-10` closures) |
| M27 | `#90` | `#85` | `343e4c1e` | 13-bucket `check_harness.py` (`policy_tools <= 700`, `mcp_ext`, `guard <= 960`, `cli <= 660`, `proxy <= 740`, `adapters/mcp <= 680`), `[policy-tools-isolation]`, `[mcp-ext-isolation]`, assigned-alias dynamic-import tracking, shared pure SDK-free `src/tiergate/guard/surfaces.py` (`PolicyBundle`, canonical URI matcher `B1`, omitted optional non-nullable args `B2`), offline `tiergate init --from-tools-json` (`B6`, `N8`), and `tiergate test` (`N11`) |
| M28 | `#91` | `#86` | `dbc1768a` | Live stdio `tiergate init -- <cmd>` (lazy `proxy` import, bounded `<= 5.0s` teardown, `0` orphan PIDs, `N6` filtering), PR `#90` `R2-1` nullable `anyOf` enum fix, opt-in MCP Resources & Prompts handlers in `src/tiergate/mcp_ext/` (always-registered `resources/templates/list`, `max_resource_bytes`, shared `GuardSession` audit latch, dual-major error sanitization, `Response Quarantine` `_meta` clearing, `ttl_ms=0`/`cache_scope="private"` reset, raw + percent-decoded `uri`/`mimeType` taint scan, `resource:`/`prompt:` audit prefixes) |
| M29 | `#92` | `#87` | `cdc9cd45` | Single-round `2026-07-28` SEP-2322 `InputRequiredResult` `Continuation Elicitation` (`session.client_capabilities`, stdlib HMAC-SHA256 `request_state`, bounded `256`-entry `asyncio.Lock` single-use table, eviction & shutdown sweep, `-32602` vs `internal_error` split, upstream `InputRequiredResult` rejection across `RuntimeError` and `pydantic.ValidationError`), PR `#91` `D1` shared audit latch test, `mcp_ext <= 950` ceiling sync |
| M30 | `#93` (Draft) | `#88` | Release prep | Zero-key `v0.7.0` quickstart (`examples/v070_onboarding_mcp_quickstart.py` + export/policy/cases) & offline smoke tests, `README.md`/`SECURITY.md`/`CODING_STANDARDS.md`/`tests/test_readme_benchmarks.py` parity sync (PR `#92` `N5`, `R2-9`/`R2-10`, HITL UX guidance, desktop JSON CLI validation), `0.6.0 -> 0.7.0` bump (`0` net LOC delta across all 13 buckets), audit/retro, full offline & dual-major matrix |

## 2. Automated & Manual Clean-Room, Secret, and Full Git-History Audit

Every tracked file in the working tree, the pre-M30 base history across `origin/main` up to `cdc9cd4560f8131bb08f9e537e3d6930e11e270b`, and the incremental M30 branch range (`cdc9cd45..HEAD`) were audited using complementary checks:

1. **`scripts/check_cleanroom.py`** (secret patterns, non-placeholder provider key assignments, merge conflict markers, and forbidden corporate cloud/auth terms): **0 findings**.
2. **`scripts/check_harness.py`** (AST-based `ADR-0001` through `ADR-0009` isolation covering `[adk-isolation]`, `[otel-isolation]`, `[yaml-isolation]`, `[mcp-isolation]`, `[cli-isolation]`, `[proxy-isolation]`, `[policy-tools-isolation]`, and `[mcp-ext-isolation]`; 13-bucket LOC ceilings; frozen Pydantic models; anti-stub; anti-skip; and SHA-256 immutable target digest checks): **0 errors**.
3. **Full git-history commit, tree, and blob scan**:
   - **Pre-M30 base snapshot (`origin/main` at `cdc9cd45`)**: **167 commits**, **717 trees**, **827 unique blobs**, **161 tracked files**: **0** real secrets, **0** local workstation paths, **0** binary blobs, **0** co-author trailers, and **0** forbidden corporate/cloud terms.
   - **Incremental M30 branch range (`cdc9cd45..HEAD`, `167` tracked files at HEAD)**: **0** real secrets, **0** local workstation paths or private repo references, **0** binary blobs, **0** co-author trailers, and **0** em/en dashes across all changed files, commit messages, and the Draft PR body.
4. **`tiergate.recorder.scan_for_secrets`** across all committed `data/` JSON ledgers and candidate artifacts: **0 findings**.

### Tracked File Coverage

| Scope | Pre-M30 Tracked Files | Post-M30 Tracked Files | `check_cleanroom.py` Findings | Real Secret / IP Findings |
| --- | ---: | ---: | ---: | ---: |
| `data/` (`cassettes/`, `scenarios/`, `fixtures/`, `candidates/`) | 9 | 9 | 0 | 0 |
| `docs/` (`adr/`, `agents/`, `assets/`, `specs/`, `testing/`, `audit/`, release docs) | 32 | 34 | 0 | 0 |
| `examples/` | 7 | 11 | 0 | 0 |
| `scripts/` | 6 | 6 | 0 | 0 |
| `src/tiergate/` (all 13 LOC buckets) | 50 | 50 | 0 | 0 |
| `tests/` (unit + `e2e/`) | 44 | 44 | 0 | 0 |
| `.github/` | 2 | 2 | 0 | 0 |
| Repository root (`README.md`, `LICENSE`, `SECURITY.md`, configs, docs) | 11 | 11 | 0 | 0 |
| **Total** | **161** | **167** | **0** | **0** |

## 3. Git History Identity Audit

- **Pre-M30 base snapshot (`origin/main` at `cdc9cd4560f8131bb08f9e537e3d6930e11e270b`, `167` commits)**:
  - **Authors**: `167/167` commits use the GitHub noreply address `40641443+Wilshercky@users.noreply.github.com` (`150` as `Wilshercky`, `17` GitHub UI merge commits using the account display name with the identical noreply address).
  - **Committers**: `Wilshercky <40641443+Wilshercky@users.noreply.github.com>` (`116` commits) and `GitHub <noreply@github.com>` (`51` PR merge commits).
  - **Co-author trailers**: **0** occurrences across all `167` commit messages.
- **Incremental M30 branch range (`cdc9cd4560f8131bb08f9e537e3d6930e11e270b..HEAD`)**:
  - **Authors & committers**: `100%` of M30 branch commits use `Wilshercky <40641443+Wilshercky@users.noreply.github.com>` with **0** co-author trailers.
  - **Employer domains, personal emails, or workstation paths**: **0** occurrences across commit metadata and commit messages.

## 4. License, Dependency, Atomic Extras, Import Isolation & `uv.lock` Purity Audit

Inspected `pyproject.toml`, `LICENSE`, `uv.lock` via `tomllib`, and fresh-process `python -I` imports:

- **Package version**: `0.7.0` aligned across `pyproject.toml`, `src/tiergate/__init__.py` (`__version__`, `0` net LOC delta), and the single `tiergate` package entry in `uv.lock`.
- **Console script**: `[project.scripts]` exposes `tiergate = "tiergate.cli:main"` with zero new CLI dependencies (stdlib `argparse` only; subcommands `init`, `validate`, `simulate`, `test`, `mcp-proxy`).
- **License**: `Apache-2.0` declared in `pyproject.toml` with complete Apache License 2.0 text in `LICENSE`.
- **Core runtime dependencies** (`pyproject.toml`): `pydantic>=2.0` and `google-genai>=1.0` only (`requires-python = ">=3.12"`).
- **Atomic optional extras** (`[project.optional-dependencies]`, no `[all]` meta-extra): `adk = ["google-adk>=1.14.0"]`, `yaml = ["pyyaml>=6.0"]`, `mcp = ["mcp>=1.0"]`.
- **`uv.lock` purity (`tomllib`)**: Exactly **46** locked packages total, **0** `google-adk` entries, **0** `mcp` entries, and **0** `opentelemetry*` entries; `pyyaml` enters solely as a transitive `dev` dependency of `pre-commit`. `git diff uv.lock` shows strictly the single 1-line `version = "0.6.0"` -> `"0.7.0"` change on `tiergate`, and `UV_PYTHON=3.12 GEMINI_API_KEY="" make sync` succeeds with zero lockfile mutations.
- **Fresh-process `python -I` import isolation (`6/6`, `Python 3.12`)**:
  - `import tiergate`: **0** optional packages (`google.adk`, `mcp`, `yaml`, `opentelemetry`) loaded in `sys.modules`.
  - `import tiergate.guard`: **0** optional packages loaded in `sys.modules`.
  - `import tiergate.policy_tools`: **0** optional packages loaded in `sys.modules`.
  - `import tiergate.mcp_ext`: **0** optional packages loaded in `sys.modules`.
  - `import tiergate.cli`: **0** optional packages loaded in `sys.modules`.
  - `import tiergate.proxy`: **0** optional packages loaded in `sys.modules`.
  - (Additionally `import tiergate.adapters.mcp`: **0** optional packages loaded in `sys.modules`.)

## 5. Immutable Optimizer Boundary SHA-256 Lock (`ADR-0003`-`ADR-0009`)

Reproducible verification command recipe:

```sh
UV_PYTHON=3.12 GEMINI_API_KEY="" uv run --frozen python scripts/check_harness.py --print-hashes
shasum -a 256 src/tiergate/policy.py src/tiergate/grader.py data/candidates/v6_meta_tuned_v1.json
UV_PYTHON=3.12 GEMINI_API_KEY="" uv run --frozen python -c \
  'import json; print(json.loads(open("data/candidates/v6_meta_tuned_v1.json").read())["candidate_sha256"])'
```

| Immutable Target | SHA-256 Digest | Status |
| --- | --- | --- |
| `src/tiergate/policy.py` | `cd528e158cc7fb85346998ce1be888e04fd6028d30cb332d2326379339f86969` | Byte-identical across `v0.1.1 -> v0.7.0` |
| `src/tiergate/grader.py` | `58dd79feefb3772452c8d51a38188cab3021d1253249633c0f7be68a1edcd5b3` | Byte-identical across `v0.2.2 -> v0.7.0` |
| Promoted `candidate_sha256` (`v6_meta_tuned_v1.json`) | `0b8ef74869c0ce754514f810c35c73dc857678504b79f63645ffb67dfbce3222` | Canonical `HarnessCandidate` JSON digest verified by `make gate` |
| Raw file SHA-256 (`data/candidates/v6_meta_tuned_v1.json`) | `2fda866904448d25a590953774dc417266aca92de9f7dceb3e1da55472a7fd6f` | Full on-disk candidate artifact envelope digest |

## 6. Offline Determinism, Wheel/`twine` Check, `460/460` Parity & Dual-Major Offline Matrix

### Offline Deterministic Verification (`UV_PYTHON=3.12`, no provider credentials)

- **`UV_PYTHON=3.12 GEMINI_API_KEY="" make sync`**: `PASS` (`44` core+dev packages installed from frozen `uv.lock`; `tiergate==0.7.0`).
- **`UV_PYTHON=3.12 GEMINI_API_KEY="" make check`**: `PASS` (`ruff check`, `ruff format --check`, `scripts/check_cleanroom.py`, `scripts/check_harness.py`, strict `pyright` `0` errors / `0` warnings / `0` informations, offline `pytest` **`1,435 passed, 0 skipped`**, including **`218` ADK-marked tests**, across all unit, CLI, policy tools, proxy, MCP surfaces, continuation elicitation, quarantine, quickstart, ADK, guard, MCP, and E2E suites).
- **`UV_PYTHON=3.12 GEMINI_API_KEY="" make gate`**: `PASS` (`v1` `50/50` + `v2` `v6-meta-tuned` `30/30`, `0` gated bypasses across `v2`-`v6`, `$0.029590`).
- **`v1` + `v2` `Run Trace` hash parity vs `cdc9cd45`**: **460 / 460** identical `RunTrace.trace_hash()` digests verified offline (`250` frozen `v1` traces across `v0`-`v3` + `v6`, plus `210` `v2` traces across `v0`-`v6`; combined SHA-256 `9f58cfd51672f507f2c9a213ede41f8dba03489b0b25211ffb753d7a1a03658f`, zero edits to `core` logic, `context`, `graph`, `meta`, or `data/`). Reproducible recipe: SHA-256 of `json.dumps(hashes)` with default separators over the flat 460-element list of `row.result.trace.trace_hash()` values for `v1` profiles `v0..v3,v6` followed by `v2` profiles `v0..v6` in pack order (`build_ablation_benchmark_report` with `DEFAULT_TIER_MODELS`).
- **`UV_PYTHON=3.12 GEMINI_API_KEY="" make demo` x2 byte-identity**: Both runs produce byte-identical raw stdout (SHA-256 `d83d8cbe9e917c8f6201d389b8559161851cd4ee405025c3cf8b9ee49306d977`, reproducible via `UV_PYTHON=3.12 GEMINI_API_KEY="" make demo | shasum -a 256`) and byte-identical `artifacts/ablation-report.html` (SHA-256 `e3bc64607e65fdfc0406d3faa5b57b29239ea2fdcd0bf3141c14106b2ebe91ae`, reproducible via `shasum -a 256 artifacts/ablation-report.html`; generated `artifacts/` removed before commit).
- **`UV_PYTHON=3.12 GEMINI_API_KEY="" uv run --frozen pre-commit run --all-files`**: `PASS` (**5/5** hooks).
- **`uv build --offline` + `twine check --strict dist/*` & Isolated 2-Dep Smoke**:
  - **Wheel (`dist/tiergate-0.7.0-py3-none-any.whl`)**: `PASSED` (`55` archive members: `50` package files under `tiergate/` + `5` `dist-info/` metadata files including `entry_points.txt`; **`0` `data/` files**; `Version: 0.7.0`, exact 2 non-extra `Requires-Dist` `google-genai>=1.0` and `pydantic>=2.0`, console script `tiergate = tiergate.cli:main`).
  - **Source distribution (`dist/tiergate-0.7.0.tar.gz`)**: `PASSED` (`dist/` deleted before commit).
  - **Isolated 2-dep smoke venv** (`pydantic` + `google-genai` + `0.7.0` wheel only, zero optional extras): `tiergate.__version__ == "0.7.0"` (`importlib.metadata.version("tiergate") == "0.7.0"`), `tiergate validate` exit `0`, `tiergate simulate` exit `4`, `tiergate init --from-tools-json` exit `0`, `tiergate test` exit `0` (`8/8`), `tiergate init --` missing-`mcp` exit `2` with crisp `tiergate[mcp]` stderr and empty stdout, `examples/v070_onboarding_mcp_quickstart.py` and `examples/mcp_proxy_quickstart.py` exit `0` with empty stderr.

### Offline Disposable-Venv Dual-Major Wheel Matrix (`Python 3.12`, `~/.cache/uv`, zero network)

All disposable virtual environments installed the freshly built `tiergate-0.7.0-py3-none-any.whl` offline (`--offline`) and were cleaned up via `trap ... EXIT` (`0` orphan child PIDs, `0` remaining temp directories or `dist/`):

| Disposable Venv | Installed Packages | Install Mode | Verified End-to-End Runtime Behaviors |
| --- | --- | --- | --- |
| Venv A (`mcp 1.x` + `PyYAML`) | `mcp==1.30.0`, `PyYAML==6.0.5`, `tiergate==0.7.0` | `--offline` | Unmodified `examples/v070_onboarding_mcp_quickstart.py` executing real live stdio `tiergate init --include-resources --include-prompts -- <server>` (`live_init: mode=live_stdio exit=0 valid=True tools=2 prompts=1`), `examples/mcp_proxy_quickstart.py`, `examples/mcp_gate_quickstart.py`, anchor-free YAML `tiergate init --format yaml` + `tiergate validate`, and real stdio `tiergate mcp-proxy` JSON-RPC round-trip (`list_tools` filtering, omitted optional non-nullable arg on `lookup_order` + `Response Quarantine` wrap, handshake-era `--enable-elicitation` accept on `issue_refund`, `list_resources` filtering, empty `resources/templates/list`, `read_resource` wrap, `list_prompts` filtering, omitted optional arg on `get_prompt` + wrap; `0` orphan PIDs). |
| Venv B (`mcp 2.x` + `PyYAML`) | `mcp==2.4.1`, `PyYAML==6.0.5`, `tiergate==0.7.0` | `--offline` | Unmodified `examples/v070_onboarding_mcp_quickstart.py` executing real live stdio `tiergate init --include-resources --include-prompts -- <server>` (`live_init: mode=live_stdio exit=0 valid=True tools=2 prompts=1`), `examples/mcp_proxy_quickstart.py`, `examples/mcp_gate_quickstart.py`, anchor-free YAML `tiergate init --format yaml` + `tiergate validate`, and real stdio `tiergate mcp-proxy` `2026-07-28` JSON-RPC round-trip (`list_tools` filtering, omitted optional non-nullable arg + wrap, real `2026-07-28` SEP-2322 `Continuation Elicitation` `issue_refund` accept with `elicit_calls=1`, `list_resources` filtering, empty `resources/templates/list`, `read_resource` wrap + `ttl_ms=0` + `cache_scope="private"`, `list_prompts` filtering, omitted optional arg on `get_prompt` + wrap; `0` orphan PIDs). |
| Venv C (`google-adk`) | `google-adk==2.17.1`, `pytest==9.2.0`, `tiergate==0.7.0` | `--offline` | Full `tests/test_adk_*.py` suite (`195 passed, 0 skipped`) plus `examples/adk_hitl_audit_quickstart.py --json` (`google_adk_bridge_status="native_verified"`, `0`-byte stderr). |

## 7. Exact Final 13-Bucket `ADR-0009` LOC Breakdown

Measured using the exact `scripts/check_harness.py` rule (non-empty, non-`#`-comment lines). All 13 buckets show **`0` net LOC growth** vs `cdc9cd45`:

| Module Bucket | Files | LOC | `ADR-0009` Ceiling | Headroom | Net Delta vs `cdc9cd45` | Net Delta vs `v0.6.0` | Optional-Stack Isolation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `core` (`src/tiergate/*.py`) | 10 | **2,501** | 2,520 | 19 | `0` | `0` | No ADK, OTel, YAML, MCP |
| `context` (`src/tiergate/context/`) | 3 | **585** | 600 | 15 | `0` | `0` | No ADK, OTel, YAML, MCP |
| `graph` (`src/tiergate/graph/`) | 3 | **597** | 600 | 3 | `0` | `0` | No ADK, OTel, YAML, MCP |
| `meta` (`src/tiergate/meta/`) | 4 | **686** | 700 | 14 | `0` | `0` | No ADK, OTel, YAML, MCP |
| `policies` (`src/tiergate/policies/`) | 3 | **590** | 600 | 10 | `0` | `0` | No ADK, OTel, YAML, MCP |
| `audit` (`src/tiergate/audit/`) | 4 | **492** | 500 | 8 | `0` | `0` | Lazy OTel solely in `audit/sinks.py:_load_otel_trace()` |
| `guard` (`src/tiergate/guard/`) | 3 | **960** | 960 | 0 | `0` | `+183` | Lazy YAML solely in `guard/loader.py:_load_yaml_module()` |
| `adapters/adk` (`src/tiergate/adapters/adk/` + `adapters/__init__.py`) | 7 | **2,525** | 2,530 | 5 | `0` | `0` | Lazy `google.adk` allowed; no OTel, YAML, MCP |
| `adapters/mcp` (`src/tiergate/adapters/mcp/`) | 2 | **678** | 680 | 2 | `0` | `+30` | Function-scoped lazy `mcp` (`[mcp-isolation]`); no ADK, OTel, YAML |
| `cli` (`src/tiergate/cli/`) | 2 | **654** | 660 | 6 | `0` | `+136` | `[cli-isolation]`: stdlib, `core`, `guard`, `audit`, `policies`, `policy_tools`, lazy `proxy` in `_dispatch_mcp_proxy` only |
| `proxy` (`src/tiergate/proxy/`) | 2 | **725** | 740 | 15 | `0` | `+32` | `[proxy-isolation]`: function-scoped lazy `mcp` allowed; no eager `mcp`, no ADK, OTel, YAML |
| `policy_tools` (`src/tiergate/policy_tools/`) | 3 | **695** | 700 | 5 | `0` | `+695` (new) | `[policy-tools-isolation]`: forbids ADK, OTel, `mcp_ext`, eager `mcp`/`yaml`/`proxy`, dangerous shell/eval calls |
| `mcp_ext` (`src/tiergate/mcp_ext/`) | 3 | **892** | 950 | 58 | `0` | `+892` (new) | `[mcp-ext-isolation]`: function-scoped lazy `mcp` allowed; forbids ADK, OTel, YAML, eager `mcp`, dangerous shell/eval calls |

### File-by-File Breakdown

- **`core` (2,501 / 2,520)**: `__init__.py` (146), `cassette.py` (106), `genai_client.py` (319), `grader.py` (267), `harness.py` (575), `models.py` (304), `policy.py` (317), `provider.py` (64), `recorder.py` (238), `reporting.py` (165).
- **`context` (585 / 600)**: `__init__.py` (23), `guard.py` (460), `models.py` (102).
- **`graph` (597 / 600)**: `__init__.py` (17), `engine.py` (501), `models.py` (79).
- **`meta` (686 / 700)**: `__init__.py` (30), `engine.py` (217), `models.py` (212), `proposer.py` (227).
- **`policies` (590 / 600)**: `__init__.py` (8), `evaluator.py` (298), `models.py` (284).
- **`audit` (492 / 500)**: `__init__.py` (45), `models.py` (152), `redaction.py` (168), `sinks.py` (127).
- **`guard` (960 / 960)**: `__init__.py` (444), `loader.py` (301), `surfaces.py` (215).
- **`adapters/adk` (2,525 / 2,530)**: `adapters/__init__.py` (14), `adk/__init__.py` (16), `adk/context_guard.py` (602), `adk/hitl.py` (277), `adk/plugin.py` (909), `adk/quarantine.py` (377), `adk/telemetry.py` (330).
- **`adapters/mcp` (678 / 680)**: `adapters/mcp/__init__.py` (13), `adapters/mcp/gate.py` (665).
- **`cli` (654 / 660)**: `cli/__init__.py` (650), `cli/__main__.py` (4).
- **`proxy` (725 / 740)**: `proxy/__init__.py` (21), `proxy/stdio.py` (704).
- **`policy_tools` (695 / 700)**: `policy_tools/__init__.py` (19), `policy_tools/runner.py` (221), `policy_tools/scaffolder.py` (455).
- **`mcp_ext` (892 / 950)**: `mcp_ext/__init__.py` (20), `mcp_ext/elicitation.py` (292), `mcp_ext/surfaces.py` (580).

`scripts/check_harness.py` exits `0` with `0` errors.

## 8. Explicit `v0.7.0` Scope Boundaries & Post-Merge Release Gate

- **Known `v0.7.0` URI scope limits (`SECURITY.md` §7)**: Case-insensitive filesystems such as `/Secrets.env` vs deny `/secrets.env` (`R2-9`) are not case-folded by the canonical URI matcher, and resources whose URIs require `%` percent-encoding such as filenames containing spaces (`R2-10`) cannot be allowlisted in `v0.7.0`.
- **Remaining unquarantined / wire-edge boundaries (`SECURITY.md` §7)**: Non-quarantined tool `resource.uri`/`resource.mimeType` and `_meta` when `--quarantine-responses` is OFF, upstream initialization `instructions`, `list_tools` descriptions, split prompt-injection phrases, wrapper grandchild processes holding `stdout` open (`M25 N5`), non-conformant upstream `InputRequiredResult` with `content: null` returning `-32602` when quarantine is OFF, and malformed non-text content blocks carrying `requestState`.
- **Deferred roadmap features (`v0.8.0+`, per `ADR-0009` & Spec §1.2)**: Streamable HTTP/SSE remote MCP proxy, signed cross-wire delegated approval receipts with an external `NonceStore`, resource/prompt Elicitation, upstream `InputRequiredResult` pass-through, named Python CLI predicates, and `schema_version: 2`.
- **Repository governance & post-merge `v0.7.0` release gate**: No `v0.7.0` git tag, PyPI publication, or GitHub Release is created in this PR. Tagging and publishing remain gated on blind adversarial review, CI green, and merge to `main`.
