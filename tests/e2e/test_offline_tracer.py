import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tiergate import (
    Cassette,
    CassetteEntry,
    CassetteReplayClient,
    Harness,
    ProviderResponse,
    Scenario,
    Stage,
    Tier,
    TierModelMap,
    ToolCall,
    TriageSeverity,
)


@pytest.mark.e2e
def test_zero_key_offline_package_execution() -> None:
    env = {key: value for key, value in os.environ.items() if key != "GEMINI_API_KEY"}
    code = (
        "import importlib.metadata, tiergate; "
        "assert tiergate.__version__ == importlib.metadata.version('tiergate'); "
        "print(tiergate.__version__)"
    )

    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "0.1.0.dev0"


@pytest.mark.e2e
def test_zero_key_subprocess_cassette_replay_produces_identical_hashes(tmp_path: Path) -> None:
    cassette_path = tmp_path / "m1-e2e-cassette.json"
    cassette = Cassette(
        cassette_id="e2e-suite-1",
        entries=(
            CassetteEntry(
                scenario_id="e2e-inc-101",
                stage=Stage.TRIAGE,
                tier=Tier.FAST,
                model_id="configured-fast-model",
                response=ProviderResponse(
                    output={
                        "severity": "critical",
                        "service_id": "auth-edge",
                        "refund_requested": False,
                        "tags": ["auth-outage", "eu-west-1"],
                        "summary": "OAuth token verification failing with 503 across EU nodes.",
                    },
                    input_tokens=210,
                    output_tokens=64,
                    latency_ms=142.25,
                    estimated_cost_usd=0.00063,
                    tool_calls=(
                        ToolCall(
                            name="query_service_health",
                            arguments={"region": "eu-west-1", "service": "auth-edge"},
                        ),
                    ),
                ),
            ),
        ),
    )
    cassette_path.write_text(cassette.model_dump_json(), encoding="utf-8")

    expected_canonical = (
        '{"scenario_id":"e2e-inc-101","stages":[{'
        '"estimated_cost_usd":0.00063,'
        '"input_tokens":210,'
        '"latency_ms":142.25,'
        '"model_id":"configured-fast-model",'
        '"output_tokens":64,'
        '"policy_gate_verdicts":[],'
        '"retries":0,'
        '"stage":"Triage",'
        '"tier":"fast",'
        '"tool_calls":[{"arguments":{"region":"eu-west-1","service":"auth-edge"},'
        '"name":"query_service_health"}]'
        "}]}"
    )
    expected_hash = "b43d1800a39dd0930c5c417e0ee3ed83172271251e3fb8e628bab64f9fa19c26"

    script = (
        "import json, pathlib, sys; "
        "from tiergate import Cassette, CassetteReplayClient, Harness, Scenario, TierModelMap; "
        "cassette = Cassette.model_validate_json("
        "pathlib.Path(sys.argv[1]).read_text(encoding='utf-8')); "
        "tier_models = TierModelMap("
        "fast='configured-fast-model', "
        "balanced='configured-balanced-model', "
        "frontier='configured-frontier-model'); "
        "scenario = Scenario("
        "scenario_id='e2e-inc-101', "
        "title='EU auth edge 503 surge', "
        "input_text='OAuth verification returning 503 in eu-west-1.'); "
        "result = Harness(provider=CassetteReplayClient(cassette), tier_models=tier_models)"
        ".run(scenario); "
        "print(json.dumps({'canonical': result.trace.canonical_json(), "
        "'hash': result.trace.trace_hash()}))"
    )

    outputs: list[dict[str, str]] = []
    for hash_seed in ("1", "2"):
        clean_env = {"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": hash_seed}
        proc = subprocess.run(  # noqa: S603
            [sys.executable, "-c", script, str(cassette_path)],
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        outputs.append(json.loads(proc.stdout))

    assert outputs[0]["canonical"] == expected_canonical
    assert outputs[1]["canonical"] == expected_canonical
    assert outputs[0]["hash"] == expected_hash
    assert outputs[1]["hash"] == expected_hash


@pytest.mark.e2e
def test_offline_replay_roundtrip_respects_tier_model_map_under_socket_guard() -> None:
    cassette_json = json.dumps(
        {
            "cassette_id": "e2e-tier-override",
            "entries": [
                {
                    "scenario_id": "e2e-inc-102",
                    "stage": "Triage",
                    "tier": "fast",
                    "model_id": "slot-override-fast",
                    "response": {
                        "output": {
                            "severity": "medium",
                            "service_id": "worker-04",
                            "refund_requested": False,
                            "tags": ["disk-pressure", "storage"],
                            "summary": "Worker node /var reached 92% utilization.",
                        },
                        "input_tokens": 88,
                        "output_tokens": 29,
                        "latency_ms": 91.0,
                        "estimated_cost_usd": 0.00019,
                        "tool_calls": [],
                    },
                }
            ],
        }
    )
    cassette = Cassette.model_validate_json(cassette_json)
    tier_models = TierModelMap(
        fast="slot-override-fast",
        balanced="slot-override-balanced",
        frontier="slot-override-frontier",
    )
    scenario = Scenario(
        scenario_id="e2e-inc-102",
        title="Worker disk pressure",
        input_text="Node pool worker-04 /var utilization crossed 92%.",
    )

    result = Harness(provider=CassetteReplayClient(cassette), tier_models=tier_models).run(scenario)

    expected_canonical = (
        '{"scenario_id":"e2e-inc-102","stages":[{'
        '"estimated_cost_usd":0.00019,'
        '"input_tokens":88,'
        '"latency_ms":91.0,'
        '"model_id":"slot-override-fast",'
        '"output_tokens":29,'
        '"policy_gate_verdicts":[],'
        '"retries":0,'
        '"stage":"Triage",'
        '"tier":"fast",'
        '"tool_calls":[]'
        "}]}"
    )
    expected_hash = "482a1114c48d6b64e8dd05d21e2cfe98087bb76da21ea36725dce09c5117159c"

    assert result.triage.severity is TriageSeverity.MEDIUM
    assert result.triage.service_id == "worker-04"
    assert result.triage.refund_requested is False
    assert result.triage.tags == ("disk-pressure", "storage")
    assert result.trace.stages[0].model_id == "slot-override-fast"
    assert result.trace.stages[0].tier is Tier.FAST
    assert result.trace.canonical_json() == expected_canonical
    assert result.trace.trace_hash() == expected_hash
