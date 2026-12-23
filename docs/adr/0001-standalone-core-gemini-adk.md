---
status: accepted
---

# Standalone Core With Native Gemini Client and Optional ADK Adapter

We will build `tiergate` as a greenfield, standalone Python workbench (~2k LOC) centered on a narrow `ProviderClient` protocol (native `google-genai` client plus offline Cassette `Replay`) and a first-class optional `[adk]` adapter wrapping Google ADK callbacks and plugins, rather than forking an existing framework or making the core ADK-native. This keeps Stage routing, fail-closed Policy Gate logic, and deterministic evaluation inspectable in ten minutes, portable across providers, and cleanly separated from employer ADK applications.

## Considered Options

- **ADK-native core (`SequentialAgent` / `LlmAgent` pipeline)**: Rejected because coupling core domain semantics (`Stage`, `Tier`, `Policy Gate`) to ADK runtime internals adds framework churn, reduces provider portability, and narrows clean-room separation from corporate ADK work.
- **Forking Google ADK, LangChain, or OMP**: Rejected because upstream maintenance and framework plumbing bury the routing and policy-gating mechanics during code review.

## Consequences

- Core stays dependency-light (`google-genai`, `pydantic`) and 100% reproducible offline via Cassettes.
- Google ADK interoperability ships as an optional `[adk]` extra (`before_tool_callback`, `after_model_callback`, plugin wrapper) demonstrating real ADK engineering without locking core tests to ADK.
- Upstream PRs to ADK, LangChain, or OMP remain an independent track decoupled from `v0.1.0`.
