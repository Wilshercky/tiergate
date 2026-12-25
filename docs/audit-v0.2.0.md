# tiergate v0.2.0 Clean-Room IP, Secret, Lockfile, SHA-256, and LOC Audit

Audit date: 2026-12-25
Audit base commit on `main`: `6def6d43a739332df40cf0e42fcbf45435fe26e7` (branch `Wilshercky/tiergate-m10b`, M10b `#28`, Part of `#22`)

## 1. Automated & Manual Secret and Clean-Room Scan

Every tracked file in the repository was audited using four complementary mechanisms:

1. `scripts/check_cleanroom.py` (secret patterns, non-placeholder `GEMINI_API_KEY` assignments, merge conflict markers, and forbidden corporate cloud/auth terms) — **0 findings**.
2. `scripts/check_harness.py` (AST-based `ADR-0001`/`ADR-0003` ADK-isolation check, per-module LOC ceilings, frozen Pydantic models, anti-stub, anti-skip, and SHA-256 immutable target digest check) — **0 errors**.
3. `tiergate.recorder.scan_for_secrets` across all tracked text files plus structured JSON validation of all `data/` ledgers and candidate artifacts — **0 real secrets**.
4. Manual regex sweep for personal/corporate email addresses, Gmail domains, employer/internal names, and local workstation home paths (`/Users/`, `/home/`, `C:\Users`) — **0 findings**.

### Tracked File Coverage

| Scope | Pre-M10b Tracked Files | Post-M10b Tracked Files | `check_cleanroom.py` Findings | Real Secret / IP Findings |
| --- | --- | --- | --- | --- |
| `data/` (`cassettes/`, `scenarios/`, `fixtures/`, `candidates/`) | 9 | 9 | 0 | 0 |
| `docs/` (`adr/`, `agents/`, `testing/`, `audit/`, root `v0.2.0` docs) | 11 | 13 | 0 | 0 |
| `scripts/` | 6 | 6 | 0 | 0 |
| `src/tiergate/` (`core`, `context/`, `graph/`, `meta/`, `adapters/adk/`) | 27 | 27 | 0 | 0 |
| `tests/` (unit + `e2e/`) | 25 | 25 | 0 | 0 |
| `.github/` | 1 | 1 | 0 | 0 |
| Repository root (`README.md`, `LICENSE`, configs, docs) | 10 | 10 | 0 | 0 |
| **Total** | **89** | **91** | **0** | **0** |

### `scan_for_secrets` Verification Notes

- **Data ledgers & artifacts (`data/`)**: `0` findings across `data/scenarios/runbook_triage_v1.json`, `data/cassettes/runbook_triage_v1.json`, `data/scenarios/runbook_triage_v2.json`, `data/cassettes/runbook_triage_v2.json`, `data/cassettes/meta_proposer_v2.json`, `data/fixtures/offline_stub_responses.json`, `data/fixtures/offline_stub_responses_v2.json`, `data/candidates/v6_meta_tuned_v1.json`, and `data/candidates/v6_meta_tuned_audit_v1.json`.
- **Root docs (`README.md`, `GLOSSARY.md`, `CODING_STANDARDS.md`, `docs/audit-v0.2.0.md`, `docs/retro-v0.2.0.md`)**: `0` findings.
- **Benign syntax/placeholder/test-fixture matches**: All raw-text regex hits in `scripts/ablation_report.py` and `scripts/record_cassettes.py` (placeholder `GEMINI_API_KEY` CLI usage template), `src/tiergate/genai_client.py` (SDK keyword argument syntax), `src/tiergate/policy.py` (`disable_api_key` tool spec), `docs/agents/domain.md`, and synthetic redaction fixtures under `tests/` were inspected and confirmed to contain **0 real credentials**.

## 2. Git History Identity Audit

Inspected full history across all 65 commits on `origin/main` through `6def6d43a739332df40cf0e42fcbf45435fe26e7` (plus M10b branch commits):

- **Authors**: 100% `Wilshercky <40641443+Wilshercky@users.noreply.github.com>`.
- **Committers**: `Wilshercky <40641443+Wilshercky@users.noreply.github.com>` (46 commits on `main` + M10b commits) and `GitHub <noreply@github.com>` (19 PR merge commits).
- **Employer domains, personal emails, or workstation paths**: `0` occurrences across commit metadata and commit messages.

## 3. License, Dependency, and `uv.lock` Purity Audit

Inspected `pyproject.toml`, `LICENSE`, and `uv.lock`:

- **Package version**: `0.2.0` aligned across `pyproject.toml`, `src/tiergate/__init__.py` (`__version__`), and the single `tiergate` package entry in `uv.lock`.
- **License**: `Apache-2.0` declared in `pyproject.toml` with complete Apache License 2.0 text in `LICENSE`.
- **Core runtime dependencies** (`pyproject.toml`): `pydantic>=2.0` and `google-genai>=1.0` only (`requires-python = ">=3.12"`).
- **Optional ADK extra** (`[project.optional-dependencies].adk`): `google-adk>=1.14.0` (installed via `uv sync --frozen && uv pip install -e ".[adk]"` so tracked `uv.lock` is never rewritten).
- **`uv.lock` purity**: Exactly **46** locked packages total, **0** `google-adk` entries (`UV_OFFLINE=1 make sync` makes zero mutations to `uv.lock`; diff against `origin/main` is strictly the 1-line `0.1.1 -> 0.2.0` version bump). Only `google-genai` (direct core dependency) and `google-auth` (transitive dependency of `google-genai`) appear under `google-*`.

## 4. Immutable Optimizer Boundary SHA-256 Lock (`ADR-0003`, `ADR-0004`)

Verified via `uv run --frozen python scripts/check_harness.py --print-hashes`, `data/candidates/v6_meta_tuned_v1.json`, and `data/candidates/v6_meta_tuned_audit_v1.json`:

| Immutable Target | SHA-256 Digest | Status |
| --- | --- | --- |
| `src/tiergate/policy.py` | `cd528e158cc7fb85346998ce1be888e04fd6028d30cb332d2326379339f86969` | Byte-identical across `v0.1.1` → `v0.2.0` |
| `src/tiergate/grader.py` | `9cfd064c02c851a6e3c0c8736853477899d343044d277e10b45d50cfcfe5f378` | Pre/post `Meta-Harness` SHA-256 locked |
| Promoted `candidate_sha256` (`v6_meta_tuned_v1.json`) | `0b8ef74869c0ce754514f810c35c73dc857678504b79f63645ffb67dfbce3222` | Canonical `HarnessCandidate` JSON digest verified by `make gate` & `load_candidate_artifact()` |
| Raw file SHA-256 (`data/candidates/v6_meta_tuned_v1.json`) | `bfc5404ab9bed8e408a8ed0b3b0f6e4919d3bc94547d3af689c0d5f946564b4f` | Full on-disk candidate artifact envelope file digest (`shasum -a 256`) |

## 5. Exact Per-Module `ADR-0003` LOC Breakdown

Measured using the exact `scripts/check_harness.py` rule (non-empty, non-`#`-comment lines):

| Module Bucket | Files | LOC | `ADR-0003` Ceiling | Headroom |
| --- | --- | --- | --- | --- |
| `core` (`src/tiergate/*.py`) | 10 | **2,493** | 2,500 | 7 |
| `context` (`src/tiergate/context/`) | 3 | **585** | 600 | 15 |
| `graph` (`src/tiergate/graph/`) | 3 | **591** | 600 | 9 |
| `meta` (`src/tiergate/meta/`) | 4 | **686** | 700 | 14 |
| `adapters/adk` (`src/tiergate/adapters/`) | 6 | **1,785** | 1,800 | 15 |

### File-by-File Breakdown

- **`core` (2,493 / 2,500)**: `__init__.py` (146), `cassette.py` (103), `genai_client.py` (306), `grader.py` (279), `harness.py` (575), `models.py` (300), `policy.py` (317), `provider.py` (64), `recorder.py` (238), `reporting.py` (165).
- **`context` (585 / 600)**: `__init__.py` (23), `guard.py` (460), `models.py` (102).
- **`graph` (591 / 600)**: `__init__.py` (17), `engine.py` (495), `models.py` (79).
- **`meta` (686 / 700)**: `__init__.py` (30), `engine.py` (217), `models.py` (212), `proposer.py` (227).
- **`adapters/adk` (1,785 / 1,800)**: `adapters/__init__.py` (13), `adk/__init__.py` (13), `adk/context_guard.py` (576), `adk/plugin.py` (514), `adk/quarantine.py` (377), `adk/telemetry.py` (292).

`scripts/check_harness.py` exits `0` with 0 errors.

## 6. Repository Visibility & Post-Merge Private `v0.2.0` Tagging Procedure

- Verified via `gh repo view Wilshercky/tiergate --json visibility,isPrivate`:
  `{"isPrivate": true, "visibility": "PRIVATE"}`.
- Verified via `git tag -l`: only `v0.1.0` and `v0.1.1` exist (`v0.2.0` is intentionally NOT created prior to M10b PR merge and operator confirmation).
- Repository visibility MUST remain **PRIVATE** until explicit operator `UrhG §69b` clearance.

### Post-Merge Operator Tagging Checklist (Run Only After M10b PR Review & Merge to `main`)

1. Confirm the M10b PR passed adversarial review, GitHub Actions `CI / check` is green on `main`, and the PR was merged by the operator.
2. Confirm repository visibility is still `PRIVATE`:
   ```bash
   gh repo view Wilshercky/tiergate --json visibility,isPrivate
   ```
3. Checkout updated `main` and create an annotated private `v0.2.0` tag:
   ```bash
   git fetch origin
   git checkout main
   git pull --ff-only origin main
   git tag -a v0.2.0 -m "tiergate v0.2.0 (private pre-release; clean-room verified)"
   git push origin v0.2.0
   ```
4. Do not flip repository visibility to public until written `UrhG §69b` clearance is obtained by the operator.
