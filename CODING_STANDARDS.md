# Coding Standards

Review-only judgement rules for `tiergate`. Every rule below applies to every diff; mechanical guards enforced by `ruff`, `pyright`, `scripts/check_cleanroom.py`, and `scripts/check_harness.py` are intentionally omitted.

## Domain Vocabulary (`GLOSSARY.md`)

Use the canonical domain terms in code, types, tests, and docs. Replace avoided synonyms on sight:

| Canonical Term | Avoided Synonyms |
| --- | --- |
| `Stage` | layer, step, node |
| `Tier` | model class, bucket |
| `Policy Gate` | guardrail, filter, check |
| `Scenario` | test case, fixture, prompt |
| `Run Trace` | log, transcript |
| `Cassette` | mock, snapshot |
| `Ablation Profile` | variant, experiment, config (only as an `Ablation Profile` synonym; declarative `Tier` model-mapping configuration is allowed) |

## Architecture Invariants (`ADR-0001`, `ADR-0002`)

- **Standalone core**: Keep routing, `Policy Gate`, and evaluation logic in core `src/tiergate/` (outside `adapters/`) behind the narrow `ProviderClient` protocol. ADK callbacks and plugins stay thin wrappers under `src/tiergate/adapters/`.
- **Config-driven `Tier` slots**: Resolve concrete model IDs from `Tier` slot configuration (`fast`, `balanced`, `frontier`). Keep concrete model names out of `Stage` and routing logic.
- **Deterministic-first CI gating**: Drive headline pass rates and regression gates solely from deterministic assertions over offline `Cassette` `Replay`. Keep any optional LLM-judge rubric strictly non-gating and reported separately.
- **Personal-key recording boundary**: Restrict live provider calls to explicit opt-in recording using a local `GEMINI_API_KEY` within the `<= $10` spend cap, sanitized before writing `Cassette` files.

## Boundaries & Fail-Closed Defaults

- **Fail-closed `Policy Gate`**: Return `deny` or `require_approval` whenever tool arguments, schemas, or permissions are missing, malformed, or ambiguous. Only explicitly validated tool calls return `allow`.
- **Deep-immutable boundary payloads**: Validate boundary payloads (`Scenario`, `Run Trace`, `Policy Gate` verdicts, `Cassette` entries, `Ablation Profile`) at ingestion and freeze nested containers (`tuple`, read-only mappings) so `RunTrace` and `Cassette` never share mutable `dict` or `list` references.
- **Bounded fault handling**: Cap provider retry loops (`429` and malformed JSON) with explicit limits and record retry counts in the `Run Trace`.

## Single Testing Seam

- **Test at the seam**: Exercise behavior through the public `Harness` and `ProviderClient` `Replay` seam, asserting observable verdicts and `Run Trace` outputs rather than private helpers.
- **Independent worked literals**: Assert against hand-worked expected literals or spec contracts. Reject tautological assertions that recompute expectations with the same logic as the code under test.
- **Zero internal mocks**: Supply deterministic `Cassette` `Replay` inputs at the `ProviderClient` boundary instead of mocking internal collaborators.

## Lean Core (`ponytail` Discipline)

- **Smallest complete change**: Solve the target issue cleanly within the ~2k LOC core budget. Delete speculative abstractions, unused hooks, pass-through wrappers, and unrequested configuration flags.
- **One reason to change**: Keep modules shallow, cohesive, and inspectable in ten minutes; reject premature plugin registries or framework indirection.
