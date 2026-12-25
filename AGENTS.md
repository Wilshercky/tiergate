## Agent skills

### Issue tracker

Issues and specs are tracked in GitHub Issues for `Wilshercky/tiergate` via the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Uses the five default canonical triage labels (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context layout (`GLOSSARY.md` and `docs/adr/` at the repo root). See `docs/agents/domain.md`.

### Ticket workflow

Implement, verify, review, and open a feature-branch PR for any `ready-for-agent` issue (`#N`). See `docs/agents/workflow.md`.

### Coding standards

Review diffs against repo judgement rules (`GLOSSARY.md` vocabulary, ADR invariants, seams, fail-closed `Policy Gate`). See `CODING_STANDARDS.md`.

### Offline E2E blueprint

Design or extend `@pytest.mark.e2e` and `@pytest.mark.adk` suites (baseline `M0`–`M5` blueprint extended for `v0.2.0` milestones `M6`–`M10`). See `docs/testing/e2e-design.md`.
