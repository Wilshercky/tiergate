# tiergate v0.4.0 Clean-Room IP, Secret, Lockfile, SHA-256, Parity, Wheel, and LOC Audit

Audit date: 2026-12-27
Audit base commit on `main`: `9b7387ef75a9fe3fb944410e90a84ff0a5a88e57` (branch `Wilshercky/tiergate-m18`, M18 `#57`, Part of `#53`)

## 1. Automated & Manual Clean-Room, Secret, and Full Git-History Audit

Every tracked file in the working tree and every commit, tree, and blob reachable across all repository refs (`refs/heads/*`, `refs/remotes/*`, and tags `v0.1.0` through `v0.3.2` up to `9b7387ef75a9fe3fb944410e90a84ff0a5a88e57`) was audited using complementary checks:

1. **`scripts/check_cleanroom.py`** (secret patterns, non-placeholder `GEMINI_API_KEY` assignments, merge conflict markers, and forbidden corporate cloud/auth terms) — **0 findings**.
2. **`scripts/check_harness.py`** (AST-based `ADR-0001` / `ADR-0003` / `ADR-0005` / `ADR-0006` ADK-isolation covering `core`, `context/`, `graph/`, `meta/`, `policies/`, and `audit/`; scope-aware `[otel-isolation]` across all `src/tiergate/` packages permitting only module-level `def _load_otel_trace()` in `src/tiergate/audit/sinks.py`; per-module LOC ceilings; frozen Pydantic models; anti-stub; anti-skip; and SHA-256 immutable target digest check) — **0 errors**.
3. **Full git-history commit, tree, and blob scan** across **112 commits**, **469 trees**, and **536 unique blobs** on `origin/main` (pre-M18) plus M18 branch commits (`113+` commits at PR head, **120 tracked files** post-M18):
   - Real secrets (`AIza...`, private keys, GitHub tokens, non-placeholder `GEMINI_API_KEY`): **0 findings**.
   - Local workstation home directory paths: **0 findings** across commit metadata, commit messages, and file blobs.
   - Binary blobs (NUL-byte scan across all 536 blobs and M18 files): **0 binary blobs**.
   - Corporate/employer names or forbidden cloud/auth terms outside allowlisted policy/guard files: **0 findings**.
4. **`tiergate.recorder.scan_for_secrets`** across all committed `data/` JSON ledgers and candidate artifacts — **0 findings**.

### Tracked File Coverage

| Scope | Pre-M18 Tracked Files | Post-M18 Tracked Files | `check_cleanroom.py` Findings | Real Secret / IP Findings |
| --- | ---: | ---: | ---: | ---: |
| `data/` (`cassettes/`, `scenarios/`, `fixtures/`, `candidates/`) | 9 | 9 | 0 | 0 |
| `docs/` (`adr/`, `agents/`, `assets/`, `specs/`, `testing/`, `audit/`, release docs) | 20 | 22 | 0 | 0 |
| `examples/` | 2 | 3 | 0 | 0 |
| `scripts/` | 6 | 6 | 0 | 0 |
| `src/tiergate/` (`core`, `context/`, `graph/`, `meta/`, `policies/`, `audit/`, `adapters/adk/`) | 35 | 35 | 0 | 0 |
| `tests/` (unit + `e2e/`) | 31 | 32 | 0 | 0 |
| `.github/` | 2 | 2 | 0 | 0 |
| Repository root (`README.md`, `LICENSE`, `SECURITY.md`, configs, docs) | 11 | 11 | 0 | 0 |
| **Total** | **116** | **120** | **0** | **0** |

## 2. Git History Identity Audit

Inspected all **112 commits** across repository branch, remote, and tag refs through `9b7387ef75a9fe3fb944410e90a84ff0a5a88e57` (plus M18 branch commits):

- **Authors**: `112/112` commits use the GitHub noreply address `40641443+Wilshercky@users.noreply.github.com` (`111` as `Wilshercky <40641443+Wilshercky@users.noreply.github.com>`, plus `1` GitHub PR `#60` merge commit `9b7387e` using the account display name with the identical noreply address).
- **Committers**: `Wilshercky <40641443+Wilshercky@users.noreply.github.com>` (`77` commits on `origin/main` + M18 branch commits) and `GitHub <noreply@github.com>` (`35` PR merge commits).
- **`Co-Authored-By:` trailers**: **0** occurrences across all commit messages.
- **Employer domains, personal emails, or workstation paths**: **0** occurrences across commit metadata and commit messages.

## 3. License, Dependency, and `uv.lock` Purity Audit

Inspected `pyproject.toml`, `LICENSE`, and `uv.lock` via `tomllib`:

- **Package version**: `0.4.0` aligned across `pyproject.toml`, `src/tiergate/__init__.py` (`__version__`), and the single `tiergate` package entry in `uv.lock`.
- **License**: `Apache-2.0` declared in `pyproject.toml` with complete Apache License 2.0 text in `LICENSE`.
- **Core runtime dependencies** (`pyproject.toml`): `pydantic>=2.0` and `google-genai>=1.0` only (`requires-python = ">=3.12"`, `0` `google-adk`, `0` `opentelemetry*`, `0` `pyyaml`).
- **Optional ADK extra** (`[project.optional-dependencies].adk`): `google-adk>=1.14.0`.
- **`uv.lock` purity (`tomllib`)**: Exactly **46** locked packages total, **0** `google-adk` entries, and **0** `opentelemetry*` entries (`UV_PYTHON=3.12 make sync` succeeds with zero mutations; diff against `origin/main` is strictly the 1-line `0.3.2 -> 0.4.0` bump on `tiergate`). Only `google-auth` and `google-genai` appear under `google-*`.

## 4. Immutable Optimizer Boundary SHA-256 Lock (`ADR-0003`–`ADR-0006`)

Verified via `UV_PYTHON=3.12 uv run --frozen python scripts/check_harness.py --print-hashes`, `data/candidates/v6_meta_tuned_v1.json`, and `make gate`:

| Immutable Target | SHA-256 Digest | Status |
| --- | --- | --- |
| `src/tiergate/policy.py` | `cd528e158cc7fb85346998ce1be888e04fd6028d30cb332d2326379339f86969` | Byte-identical across `v0.1.1 -> v0.4.0` |
| `src/tiergate/grader.py` | `58dd79feefb3772452c8d51a38188cab3021d1253249633c0f7be68a1edcd5b3` | Byte-identical across `v0.2.2 -> v0.4.0` |
| Promoted `candidate_sha256` (`v6_meta_tuned_v1.json`) | `0b8ef74869c0ce754514f810c35c73dc857678504b79f63645ffb67dfbce3222` | Canonical `HarnessCandidate` JSON digest verified by `make gate` |
| Raw file SHA-256 (`data/candidates/v6_meta_tuned_v1.json`) | `2fda866904448d25a590953774dc417266aca92de9f7dceb3e1da55472a7fd6f` | Full on-disk candidate artifact envelope digest |

## 5. Offline Determinism, Wheel Check, `460/460` Parity & Dual `google-adk` Matrix

### Offline Deterministic Verification (`UV_PYTHON=3.12`, `GEMINI_API_KEY` unset)

- **`UV_PYTHON=3.12 make sync`**: `PASS` (`44` core+dev packages installed from frozen `uv.lock`).
- **`UV_PYTHON=3.12 make check`**: `PASS` (`ruff check`, `ruff format --check`, `scripts/check_cleanroom.py`, `scripts/check_harness.py`, strict `pyright` `0` errors, offline `pytest` **`862 passed`**, including **`216` ADK-marked tests**).
- **`UV_PYTHON=3.12 make gate`**: `PASS` (`v1` `50/50` + `v2` `v6-meta-tuned` `30/30`, `0` gated bypasses across `v2`–`v6`, `$0.029590`).
- **`v1` + `v2` `Run Trace` hash parity vs `origin/main`**: **460 / 460** identical `Run Trace` hashes (`250` frozen `v1` traces across `v0`–`v3` + `v6`, plus `210` `v2` traces across `v0`–`v6`).
- **`UV_PYTHON=3.12 make demo` x2 byte-identity**: Both runs produce identical `artifacts/ablation-report.html` with SHA-256 `622dd5c4830b72892394038845eb6224220b9010f9e13a8d6d809d7044a5cb77`, `v0.4.0` title/heading/CLI chrome, and **0** stale `v0.3.2` / `v0.3.1` / `v0.3.0` / `v0.2.x` strings.
- **`UV_PYTHON=3.12 UV_FROZEN=1 uv run pre-commit run --all-files`**: `PASS` (**5/5** hooks).
- **`uv build` + `twine check --strict` & Archive Contents (Wheel vs. Sdist)**:
  - **Wheel (`dist/tiergate-0.4.0-py3-none-any.whl`)**: `PASSED` (`39` archive members: `35` package files under `tiergate/` + `4` `dist-info/` metadata files; **`0` `data/` files**).
  - **Source distribution (`dist/tiergate-0.4.0.tar.gz`)**: `PASSED` (`121` files: all `120` tracked repository files + `PKG-INFO`). The sdist **intentionally includes** the `9` public tracked offline reproducibility inputs under `data/` (`2` candidates, `3` `offline-stubbed` cassettes, `2` fixtures, `2` scenarios — all scanned clean by `scan_for_secrets` with `0` secrets and `0` live ledgers) so downstream users can run `pytest` and `make gate` completely offline from the PyPI source tarball.

### Dual Disposable-Venv Wheel-Install `google-adk` Matrix (`Python 3.12`, `GEMINI_API_KEY` unset)

Both disposable virtual environments installed the freshly built `tiergate-0.4.0-py3-none-any.whl` and were deleted along with `dist/` immediately after verification (`0` remaining matches):

| Disposable Venv | Installed `google-adk` | `pytest tests/test_adk*.py` | Verified End-to-End Runtime Behaviors |
| --- | --- | --- | --- |
| **Env A (PyPI)** | `google-adk==2.17.1` | `195 passed` | 1. `examples/adk_hitl_audit_quickstart.py` (human + `--json`) exits `0`, **`0`-byte stderr**: `google_adk_bridge_status="native_verified"`, `google_adk_native_verified=True`, `after_tool_chaining_mode="plain_dict_fallback"`, real `InMemoryRunner` + `App` model routing (`gemini-helium` -> `gemini-4-neon`), native Turn-1 redacted read-back (`native_turn1_hint_redacted=True`, `[expires in 120s]`), Turn-2 approve within TTL executes once (`native_executed_settlement_bookings=["bk-native-ok"]`), Turn-2 past TTL rejects (`confirmation_expired`, `0` executions for `bk-native-exp`), `0o600` JSONL (`native_audit_jsonl_valid=True`) + `10` OTel `tiergate.audit` events (`native_otel_allowed_keys_only=True`, `native_otel_zero_raw_args_or_secrets=True`), `session.state == {}`.<br>2. `examples/adk_custom_policy_quickstart.py` (human + `--json`) exits `0`, **`0`-byte stderr**, `session.state == {}`. |
| **Env B (`#8972`)** | `Wilshercky/adk-python` @ `0addaa72693c19e7586cd5cebde651f6cb0bf981` | `195 passed` | 1. `examples/adk_hitl_audit_quickstart.py` (human + `--json`) exits `0`, **`0`-byte stderr**: `google_adk_bridge_status="native_verified"`, `google_adk_native_verified=True`, `after_tool_chaining_mode="chained_tool_result"`, full native `InMemoryRunner` HITL TTL approve/expire (`["bk-native-ok"]` / `confirmation_expired`), `native_turn1_hint_redacted=True`, `0o600` JSONL + `10` OTel events (`native_otel_allowed_keys_only=True`, `native_otel_zero_raw_args_or_secrets=True`), model routing, `session.state == {}`.<br>2. `examples/adk_custom_policy_quickstart.py` (human + `--json`) exits `0`, **`0`-byte stderr**, `chained_tool_result` propagation through `LoggingPlugin` + agent callback verified, `session.state == {}`. |

## 6. Exact Per-Module `ADR-0006` LOC Breakdown

Measured using the exact `scripts/check_harness.py` rule (non-empty, non-`#`-comment lines):

| Module Bucket | Files | LOC | `ADR-0006` Ceiling | Headroom | `google.adk` / `opentelemetry` Imports |
| --- | ---: | ---: | ---: | ---: | --- |
| `core` (`src/tiergate/*.py`) | 10 | **2,501** | 2,520 | 19 | Both forbidden |
| `context` (`src/tiergate/context/`) | 3 | **585** | 600 | 15 | Both forbidden |
| `graph` (`src/tiergate/graph/`) | 3 | **597** | 600 | 3 | Both forbidden |
| `meta` (`src/tiergate/meta/`) | 4 | **686** | 700 | 14 | Both forbidden |
| `policies` (`src/tiergate/policies/`) | 3 | **537** | 600 | 63 | Both forbidden |
| `audit` (`src/tiergate/audit/`) | 4 | **397** | 400 | 3 | `google.adk` forbidden; lazy OTel solely in `sinks.py:_load_otel_trace()` |
| `adapters/adk` (`src/tiergate/adapters/`) | 7 | **2,498** | 2,500 | 2 | Lazy `google.adk` allowed; `opentelemetry` forbidden |

### File-by-File Breakdown

- **`core` (2,501 / 2,520)**: `__init__.py` (146), `cassette.py` (106), `genai_client.py` (319), `grader.py` (267), `harness.py` (575), `models.py` (304), `policy.py` (317), `provider.py` (64), `recorder.py` (238), `reporting.py` (165).
- **`context` (585 / 600)**: `__init__.py` (23), `guard.py` (460), `models.py` (102).
- **`graph` (597 / 600)**: `__init__.py` (17), `engine.py` (501), `models.py` (79).
- **`meta` (686 / 700)**: `__init__.py` (30), `engine.py` (217), `models.py` (212), `proposer.py` (227).
- **`policies` (537 / 600)**: `__init__.py` (8), `evaluator.py` (298), `models.py` (231).
- **`audit` (397 / 400)**: `__init__.py` (29), `models.py` (132), `redaction.py` (109), `sinks.py` (127).
- **`adapters/adk` (2,498 / 2,500)**: `adapters/__init__.py` (14), `adk/__init__.py` (16), `adk/context_guard.py` (602), `adk/hitl.py` (251), `adk/plugin.py` (908), `adk/quarantine.py` (377), `adk/telemetry.py` (330).

`scripts/check_harness.py` exits `0` with `0` errors.

## 7. Repository Governance & Post-Merge `v0.4.0` Release Gate

- **Repository visibility & branch protection**: Verified `PUBLIC`, `Protect main` branch ruleset active (`id=30626277`), and `delete_branch_on_merge: true`.
- **Tags**: Existing tags `v0.1.0` through `v0.3.2` only (`v0.4.0` tag and GitHub Release are intentionally NOT created prior to blind review, operator approval, live Gemini E2E verification, and merge to `main`).
