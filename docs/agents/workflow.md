# Agent Ticket Workflow

Canonical execution loop for implementing one `ready-for-agent` GitHub issue (`#N`) in `Wilshercky/tiergate`. Discover unblocked frontier tickets with `make frontier`. Complete every phase in order; each phase ends on a checkable completion criterion.

## 1. Branch & Clean-Room Setup

1. Run `git fetch origin` in a fresh child worktree, create or rebase your feature branch directly onto `origin/main`, and run `make sync` so `.venv` exists before editor lint runs.
2. Keep all edits strictly inside this repository with zero credentials or external account access.

- **Done when**: `git rev-parse HEAD` equals `origin/main`, `git branch --show-current` is a feature branch (never `main`), `.venv` is synced, and `git status --short` is empty.

## 2. Spec & Domain Grounding

1. Read target issue `#N` and parent spec `#2` via `gh issue view`.
2. Read `GLOSSARY.md`, relevant ADRs in `docs/adr/`, `CODING_STANDARDS.md`, and `docs/testing/e2e-design.md`.

- **Done when**: Acceptance criteria, canonical `GLOSSARY.md` terms, ADR constraints, and the target E2E slice are confirmed before writing code.

## 3. Red → Green Vertical-Slice TDD

1. Write one failing test at the `Harness` / `ProviderClient` `Replay` seam with independent worked literals, and run `make test` to observe **red**.
2. Implement the smallest change (`ponytail`) to turn the test **green**, and repeat one vertical slice at a time until all requirements for `#N` pass. Defer refactoring to Phase 5.

- **Done when**: Every new behavior has a seam-level test observed red before green, and the milestone's E2E slice from `docs/testing/e2e-design.md` passes offline.

## 4. Local Verification Gate

Run `make check`, stage any newly created files (`git add`), and run `uv run --frozen pre-commit run --all-files` (pre-commit only inspects tracked or staged files).

- **Done when**: Both commands exit `0` with zero lint, format, clean-room, harness-guard, strict pyright, or offline test failures.

## 5. Two-Axis Code Review

Run local pre-PR two-axis `code-review` against `origin/main...HEAD`:
- **Standards axis**: Review against `CODING_STANDARDS.md` and the Fowler smell baseline; resolve every hard violation and justified smell.
- **Spec axis**: Review against issue `#N` and parent spec `#2`; close missing requirements and trim unrequested scope.

- **Done when**: Both review axes report zero unresolved blockers and `make check` exits `0` after any review edits.

## 6. Ship Option A Feature-Branch PR

1. Commit cleanly on the feature branch and push to `origin` (`main` remains operator-merged; never push to or auto-merge `main`).
2. Open a PR targeting `main` with `Closes #N` using the `pr/SKILL.md` template (`Summary`, Before/After `Evidence`, `Merge Danger`). Write multiline PR bodies via a temporary `--body-file` and remove it afterward.
3. Confirm `gh pr checks` reports green GitHub Actions CI. `M3a` (`#6`) and `M3b` (`#7`) run as parallel feature-branch PRs after `M2` (`#5`) merges.
4. Run the independent **Claude Opus 5.6 blind PR review gate** on the PR diff (coordinator-managed) and resolve any findings before manual operator merge (mandatory on high-risk slices `M2`, `M3a`, `M5`).

- **Done when**: The PR targets `main`, `CI / check` is green, the Claude Opus 5.6 blind PR review gate passes, and `git status --short` is empty.

## 7. Milestone Retrospective (`/retro`)

Run `/retro` after `M1` (`#4`) and `M5` (`#9`) to promote recurring mechanical mistakes into deterministic checks (`scripts/check_harness.py`, `ruff`, `pyright`) or concise judgement rules in `CODING_STANDARDS.md`.

- **Done when**: Every recurring mistake from the milestone is enforced mechanically or captured as a single concise rule.
