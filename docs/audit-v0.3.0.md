# tiergate v0.3.0 Clean-Room IP, Secret, Lockfile, SHA-256, Parity, and LOC Audit

Audit date: 2026-12-26
Audit base commit on `main`: `67ac4390ef53fce5e215b37935d1677cb82d7313` (branch `Wilshercky/tiergate-m14`, M14 `#44`, Part of `#40`)

## 1. Automated & Manual Clean-Room, Secret, and Full Git-History Audit

Every tracked file in the working tree and every commit and blob across repository git history (all branches, `origin/*` refs, and tags `v0.1.0` through `v0.2.2` up to `67ac4390ef53fce5e215b37935d1677cb82d7313`) was audited using complementary checks:

1. **`scripts/check_cleanroom.py`** (secret patterns, non-placeholder `GEMINI_API_KEY` assignments, merge conflict markers, and forbidden corporate cloud/auth terms) — **0 findings**.
2. **`scripts/check_harness.py`** (AST-based `ADR-0001` / `ADR-0003` / `ADR-0005` ADK-isolation check covering both `core` and `policies/`, per-module LOC ceilings, frozen Pydantic models, anti-stub, anti-skip, and SHA-256 immutable target digest check) — **0 errors**.
3. **Full git-history commit and blob scan** across **90 commits** and **444 unique blobs** (pre-M14) plus all M14 additions (**106 tracked files** post-M14):
   - Real secrets (`AIza...`, private keys, GitHub tokens, non-placeholder `GEMINI_API_KEY`): **0 findings**.
   - Local workstation home directory paths: **0 findings** across commit metadata, commit messages, and file blobs.
   - Sibling trading/investing repositories or financial-domain identifiers: **0 findings**.
   - Corporate/employer names or forbidden cloud/auth terms outside allowlisted policy/guard files (`docs/adr/0002-deterministic-eval-cassette-replay.md`, `scripts/check_cleanroom.py`): **0 findings**.
   - Binary blobs (NUL-byte check across all 444 blobs): **0 binary blobs**.
4. **`tiergate.recorder.scan_for_secrets`** across all committed `data/` JSON ledgers and candidate artifacts — **0 findings**.

### Tracked File Coverage

| Scope | Pre-M14 Tracked Files | Post-M14 Tracked Files | `check_cleanroom.py` Findings | Real Secret / IP Findings |
| --- | ---: | ---: | ---: | ---: |
| `data/` (`cassettes/`, `scenarios/`, `fixtures/`, `candidates/`) | 9 | 9 | 0 | 0 |
| `docs/` (`adr/`, `agents/`, `specs/`, `testing/`, `audit/`, release docs) | 15 | 17 | 0 | 0 |
| `examples/` | 1 | 2 | 0 | 0 |
| `scripts/` | 6 | 6 | 0 | 0 |
| `src/tiergate/` (`core`, `context/`, `graph/`, `meta/`, `policies/`, `adapters/adk/`) | 31 | 31 | 0 | 0 |
| `tests/` (unit + `e2e/`) | 28 | 29 | 0 | 0 |
| `.github/` | 1 | 1 | 0 | 0 |
| Repository root (`README.md`, `LICENSE`, `SECURITY.md`, configs, docs) | 11 | 11 | 0 | 0 |
| **Total** | **102** | **106** | **0** | **0** |

## 2. Git History Identity Audit

Inspected all **90 commits** across repository refs through `67ac4390ef53fce5e215b37935d1677cb82d7313` (plus M14 branch commits):

- **Authors**: 100% `Wilshercky <40641443+Wilshercky@users.noreply.github.com>` (`90/90` commits on `origin/main` + M14 branch commits).
- **Committers**: `Wilshercky <40641443+Wilshercky@users.noreply.github.com>` (`63` commits on `origin/main` + M14 branch commits) and `GitHub <noreply@github.com>` (`27` PR merge commits).
- **`Co-Authored-By:` trailers**: **0** occurrences across all commit messages.
- **Employer domains, personal emails, or workstation paths**: **0** occurrences across commit metadata and commit messages.

## 3. License, Dependency, and `uv.lock` Purity Audit

Inspected `pyproject.toml`, `LICENSE`, and `uv.lock`:

- **Package version**: `0.3.0` aligned across `pyproject.toml`, `src/tiergate/__init__.py` (`__version__`), and the single `tiergate` package entry in `uv.lock`.
- **License**: `Apache-2.0` declared in `pyproject.toml` with complete Apache License 2.0 text in `LICENSE`.
- **Core runtime dependencies** (`pyproject.toml`): `pydantic>=2.0` and `google-genai>=1.0` only (`requires-python = ">=3.12"`).
- **Optional ADK extra** (`[project.optional-dependencies].adk`): `google-adk>=1.14.0` (source-only install via `uv sync --frozen && uv pip install -e ".[adk]"` so tracked `uv.lock` is never rewritten).
- **`uv.lock` purity**: Exactly **46** locked packages total, **0** `google-adk` entries (`UV_OFFLINE=1 UV_PYTHON=3.12 uv sync --frozen --dev` succeeds with zero mutations; diff against `origin/main` is strictly the 1-line `0.2.2 -> 0.3.0` bump on `tiergate`). Only `google-auth` and `google-genai` appear under `google-*`.

## 4. Immutable Optimizer Boundary SHA-256 Lock (`ADR-0003`, `ADR-0004`, `ADR-0005`)

Verified via `UV_PYTHON=3.12 uv run --frozen python scripts/check_harness.py --print-hashes`, `data/candidates/v6_meta_tuned_v1.json`, and `make gate`:

| Immutable Target | SHA-256 Digest | Status |
| --- | --- | --- |
| `src/tiergate/policy.py` | `cd528e158cc7fb85346998ce1be888e04fd6028d30cb332d2326379339f86969` | Byte-identical across `v0.1.1 -> v0.2.0 -> v0.3.0` |
| `src/tiergate/grader.py` | `58dd79feefb3772452c8d51a38188cab3021d1253249633c0f7be68a1edcd5b3` | Byte-identical across `v0.2.2 -> v0.3.0` |
| Promoted `candidate_sha256` (`v6_meta_tuned_v1.json`) | `0b8ef74869c0ce754514f810c35c73dc857678504b79f63645ffb67dfbce3222` | Canonical `HarnessCandidate` JSON digest verified by `make gate` |
| Raw file SHA-256 (`data/candidates/v6_meta_tuned_v1.json`) | `2fda866904448d25a590953774dc417266aca92de9f7dceb3e1da55472a7fd6f` | Full on-disk candidate artifact envelope digest |

## 5. Offline Determinism, `v1`+`v2` `Run Trace` Parity, and Dual `google-adk` Matrix

### Offline Deterministic Verification (`UV_PYTHON=3.12`)

- **`v1` + `v2` `Run Trace` hash parity vs `origin/main`**: **460 / 460** identical `Run Trace` hashes (`250` frozen `v1` traces across `v0`–`v3` + `v6`, plus `210` `v2` traces across `v0`–`v6`).
- **`make demo` x2 byte-identity**: Both runs produce identical `artifacts/ablation-report.html` with SHA-256 `c7b41b3beae6ef060d1c617f1c61aa96a052820f258f8a5b891923855b84035c`, `v0.3.0` title/heading/CLI chrome, and **0** stale `v0.2.2` / `v0.2.1` / `v0.2.0` strings.
- **`make gate`**: `PASS` (`v1` 50/50 + `v2` `v6-meta-tuned` 30/30, `0` bypasses, `$0.029590`).
- **Offline quickstarts**: Both `examples/adk_custom_policy_quickstart.py` (default human + `--json`) and `examples/adk_plugin_quickstart.py` exit `0` with zero network calls and zero API keys.

### Dual Disposable `google-adk` Venv Matrix (Python 3.12; both venvs deleted after verification)

| Disposable Venv | Installed `google-adk` | `pytest -m adk` | Verified End-to-End Runtime Behaviors |
| --- | --- | --- | --- |
| **Env A (PyPI)** | `google-adk==2.17.1` | `177 passed` (`545 deselected`) | 1. `examples/adk_custom_policy_quickstart.py` (human + `--json`) exits `0`: `after_tool_chaining_mode=plain_dict_fallback`, real `InMemoryRunner` + `App` + `ToolConfirmation` Turn-1 pause -> Turn-2 approve executes, Turn-2 reject (`approval_rejected`), Turn-2 tamper (`confirmation_mismatch`), Turn-2 replay (`confirmation_mismatch`), `session.state == {}`.<br>2. `examples/adk_plugin_quickstart.py` exits `0` (`google-adk App/BasePlugin -> verified`).<br>3. Verbatim extracted `README.md` Python quickstart exits `0` (`tiergate_adk_app`, `NativeTiergateAdkPlugin`). |
| **Env B (`#8972`)** | `Wilshercky/adk-python` @ `0addaa72693c19e7586cd5cebde651f6cb0bf981` | `177 passed` (`545 deselected`) | `examples/adk_custom_policy_quickstart.py` (human + `--json`) exits `0`: `after_tool_chaining_mode=chained_tool_result`, `downstream_logging_saw_quarantine=True`, `agent_callback_saw_quarantine=True`, full native HITL approve/reject/tamper/replay verified, `session.state == {}`. |

## 6. Exact Per-Module `ADR-0005` LOC Breakdown

Measured using the exact `scripts/check_harness.py` rule (non-empty, non-`#`-comment lines):

| Module Bucket | Files | LOC | `ADR-0005` Ceiling | Headroom | `google.adk` Imports |
| --- | ---: | ---: | ---: | ---: | --- |
| `core` (`src/tiergate/*.py`) | 10 | **2,500** | 2,500 | 0 | Forbidden |
| `context` (`src/tiergate/context/`) | 3 | **585** | 600 | 15 | Forbidden |
| `graph` (`src/tiergate/graph/`) | 3 | **597** | 600 | 3 | Forbidden |
| `meta` (`src/tiergate/meta/`) | 4 | **686** | 700 | 14 | Forbidden |
| `policies` (`src/tiergate/policies/`) | 3 | **537** | 600 | 63 | Forbidden |
| `adapters/adk` (`src/tiergate/adapters/`) | 7 | **2,126** | 2,200 | 74 | Allowed (lazy) |

### File-by-File Breakdown

- **`core` (2,500 / 2,500)**: `__init__.py` (146), `cassette.py` (106), `genai_client.py` (319), `grader.py` (267), `harness.py` (575), `models.py` (303), `policy.py` (317), `provider.py` (64), `recorder.py` (238), `reporting.py` (165).
- **`context` (585 / 600)**: `__init__.py` (23), `guard.py` (460), `models.py` (102).
- **`graph` (597 / 600)**: `__init__.py` (17), `engine.py` (501), `models.py` (79).
- **`meta` (686 / 700)**: `__init__.py` (30), `engine.py` (217), `models.py` (212), `proposer.py` (227).
- **`policies` (537 / 600)**: `__init__.py` (8), `evaluator.py` (298), `models.py` (231).
- **`adapters/adk` (2,126 / 2,200)**: `adapters/__init__.py` (14), `adk/__init__.py` (14), `adk/context_guard.py` (598), `adk/hitl.py` (158), `adk/plugin.py` (669), `adk/quarantine.py` (377), `adk/telemetry.py` (296).

`scripts/check_harness.py` exits `0` with `0` errors.

## 7. Repository Visibility & Post-Merge Private `v0.3.0` Tagging Procedure

- Verified via `gh repo view Wilshercky/tiergate --json visibility,isPrivate`:
  `{"isPrivate": true, "visibility": "PRIVATE"}`.
- Verified via `git tag -l`: only `v0.1.0`, `v0.1.1`, `v0.2.0`, `v0.2.1`, and `v0.2.2` exist (`v0.3.0` is intentionally NOT created prior to M14 PR review, merge, and operator confirmation).
- Repository visibility MUST remain **PRIVATE** until explicit operator `UrhG §69b` clearance.

### Post-Merge Operator Tagging Checklist (Run Only After M14 PR Review & Merge to `main`)

1. Confirm the M14 PR passed blind review, GitHub Actions `CI / check` is green on `main`, and the PR was merged by the operator.
2. Confirm repository visibility is still `PRIVATE`:
   ```bash
   gh repo view Wilshercky/tiergate --json visibility,isPrivate
   ```
3. Checkout updated `main` and create an annotated private `v0.3.0` tag:
   ```bash
   git fetch origin
   git checkout main
   git pull --ff-only origin main
   git tag -a v0.3.0 -m "tiergate v0.3.0 (private pre-release; clean-room verified)"
   git push origin v0.3.0
   ```
4. Do not flip repository visibility to public or publish packages to PyPI until explicit operator clearance is obtained.

## v0.3.1 Pre-Public Addendum (2026-12-26)

1. **Cross-model pre-public review of `v0.3.0` (`bdbf32516201cfcb4e47b47b7bddedc26fd21305`)**: Returned **`SHIP PUBLIC WITH OPTIONAL NITS`** (`0` blockers, `2` Medium, `5` Low). Audited **`92` commits**, **`398` trees**, **`459` unique blobs**, and **`106` tracked files** at the `v0.3.0` tag: **`0`** real secrets, private keys, local workstation paths, personal emails, or binary blobs; **`92/92`** `Wilshercky <40641443+Wilshercky@users.noreply.github.com>` commit authors; **`0`** `Co-Authored-By:` trailers; **Gitleaks `8.30.1`** clean (only synthetic test fixture in `tests/test_recorder_sanitizer.py:154-162`); **Apache-2.0** license verified; **`0`** `google-adk` entries in core `uv.lock` (`46` packages). All 7 optional audit nits and 3 PR `#48` quickstart nits are resolved in `v0.3.1`.
2. **Release tag ref types**: Historical tags `v0.1.0` (`f75f68db`), `v0.1.1` (`4774a908`), `v0.2.0` (`9393f857`), and `v0.2.1` (`f356f083`) are annotated tags; `v0.2.2` (`7d382e83`) and `v0.3.0` (`bdbf3251`) are lightweight tags (intentionally left unmoved to preserve immutable tag refs). The `v0.3.1` release tag is to be created as an **annotated** tag (`git tag -a v0.3.1 ...`).
3. **Benign historical workflow labels**: Historical commit `0243973` (`docs/agents/issue-tracker.md:39-42`) contained `/wayfinder` issue labels (removed at `fdd4990` and absent at tip); 10 older commit messages mention `Opus`; workflow docs describe review tools and methods. Full audit confirmed zero private endpoints, sibling code, or credentials — intentionally retained without rewriting git history.
4. **Post-flip public verification checklist item**: Immediately after flipping repository visibility from `PRIVATE` to `PUBLIC`, verify GitHub's public **Report a vulnerability** form (`https://github.com/Wilshercky/tiergate/security/advisories/new`) returns HTTP `200`.
