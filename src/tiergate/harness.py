"""Single-Stage Triage Harness executing a Scenario against a ProviderClient."""

from tiergate.models import (
    HarnessResult,
    RunTrace,
    Scenario,
    Stage,
    StageTrace,
    Tier,
    TierModelMap,
    TriageOutput,
)
from tiergate.provider import ProviderClient, StageRequest


class Harness:
    """Executes a Scenario through the Triage Stage and emits an immutable Run Trace."""

    def __init__(self, *, provider: ProviderClient, tier_models: TierModelMap) -> None:
        self._provider = provider
        self._tier_models = tier_models

    def run(self, scenario: Scenario) -> HarnessResult:
        """Run the Triage Stage for a Scenario and return parsed output plus Run Trace."""
        tier = Tier.FAST
        model_id = self._tier_models.resolve(tier)
        request = StageRequest(
            scenario_id=scenario.scenario_id,
            stage=Stage.TRIAGE,
            tier=tier,
            model_id=model_id,
            payload={
                "title": scenario.title,
                "input_text": scenario.input_text,
            },
        )
        response = self._provider.invoke(request)
        triage = TriageOutput.model_validate(response.output)
        stage_trace = StageTrace(
            stage=Stage.TRIAGE,
            tier=tier,
            model_id=model_id,
            latency_ms=response.latency_ms,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            estimated_cost_usd=response.estimated_cost_usd,
            retries=0,
            tool_calls=response.tool_calls,
            policy_gate_verdicts=(),
        )
        trace = RunTrace(scenario_id=scenario.scenario_id, stages=(stage_trace,))
        return HarnessResult(triage=triage, trace=trace)
