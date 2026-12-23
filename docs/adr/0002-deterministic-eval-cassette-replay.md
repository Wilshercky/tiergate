---
status: accepted
---

# Deterministic-First Grading, Cassette Replay, and Personal-Key Recording

Headline pass rates and CI regression gates in `tiergate` are driven solely by deterministic assertions (schema validity, tool-call contract, Policy Gate verdict, prompt-injection containment, and fault-retry recovery) executed offline against sanitized Cassettes. Any optional LLM-judge rubric (such as runbook justification quality) is reported separately and never gates CI. Live Gemini API runs used to record v1 Cassettes at `M3` are capped at `<= $10` total and must authenticate strictly through a personal Google AI Studio `GEMINI_API_KEY` supplied via local environment variables—never corporate GCP projects, Vertex AI, `gcloud` ADC, or employer prompts and schemas.

## Considered Options

- **LLM-as-a-judge gating CI**: Rejected because judge variance makes ablation deltas noisy and prevents zero-cost, zero-key offline reproduction via `make demo`.
- **Live API calls in PR CI**: Rejected because external rate limits, latency jitter, and secret management break deterministic regression gating.

## Consequences

- `M0`–`M2` and every PR CI run execute 100% offline with zero credentials.
- Every ablation profile (`v0-naive-fast` → `v3-verify-escalate`) is scored against the exact same ~50 Scenarios and sanitized Cassette ledger.
- Clean-room IP and billing separation under German `UrhG §69b` stays verifiable before flipping `Wilshercky/tiergate` from private to public.
