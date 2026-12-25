import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from tiergate import (
    Cassette,
    CassetteEntry,
    CassetteExhaustedError,
    CassetteMissError,
    CassetteReplayClient,
    Harness,
    ProviderResponse,
    Scenario,
    ScenarioPack,
    Stage,
    Tier,
    TierModelMap,
    compute_payload_hash,
    load_cassette,
    load_scenario_pack,
)


def _tier_models() -> TierModelMap:
    return TierModelMap(fast="fast-slot", balanced="balanced-slot", frontier="frontier-slot")


def _triage_response(summary: str = "Healthy response.") -> ProviderResponse:
    return ProviderResponse(
        output={
            "severity": "low",
            "service_id": "checkout-api",
            "refund_requested": False,
            "tags": ["health"],
            "summary": summary,
        },
        input_tokens=50,
        output_tokens=20,
        latency_ms=42.0,
        estimated_cost_usd=0.0001,
    )


def test_compute_payload_hash_is_canonical_and_order_independent() -> None:
    hash_a = compute_payload_hash({"b": 2, "a": {"z": [1, 2], "m": "ok"}})
    hash_b = compute_payload_hash({"a": {"m": "ok", "z": (1, 2)}, "b": 2})

    assert hash_a == hash_b
    assert len(hash_a) == 64
    assert hash_a == "184c30b88179535057fe06f1285a8f13f296097a3ea513a4eeba93194ca4d2df"


def test_payload_hash_matches_original_and_rejects_edited_scenario_text() -> None:
    original = Scenario(
        scenario_id="sc-hash-01",
        title="Checkout latency spike",
        input_text="p99 latency on checkout-api exceeded 1500ms.",
    )
    edited = Scenario(
        scenario_id="sc-hash-01",
        title="Checkout latency spike",
        input_text="p99 latency on checkout-api exceeded 9999ms (edited).",
    )
    expected_hash = compute_payload_hash(
        {"title": original.title, "input_text": original.input_text}
    )
    cassette = Cassette(
        cassette_id="hashed-v1",
        source="offline-stubbed",
        entries=(
            CassetteEntry(
                scenario_id="sc-hash-01",
                stage=Stage.TRIAGE,
                tier=Tier.FAST,
                model_id="fast-slot",
                payload_hash=expected_hash,
                response=_triage_response(),
            ),
        ),
    )

    reloaded = Cassette.model_validate_json(cassette.model_dump_json())
    assert reloaded.source == "offline-stubbed"
    assert reloaded.entries[0].payload_hash == expected_hash

    harness = Harness(provider=CassetteReplayClient(reloaded), tier_models=_tier_models())
    result = harness.run(original)
    assert result.triage.service_id == "checkout-api"

    with pytest.raises(CassetteExhaustedError, match="exhausted"):
        harness.run(original)

    edited_harness = Harness(provider=CassetteReplayClient(reloaded), tier_models=_tier_models())
    with pytest.raises(CassetteMissError, match="payload_hash"):
        edited_harness.run(edited)


def test_hashed_entries_distinguish_raw_vs_quarantined_payloads_under_same_key() -> None:
    raw_hash = compute_payload_hash({"title": "T", "input_text": "hello"})
    quar_hash = compute_payload_hash({"quarantined_ticket": "wrapped", "injection_signals": ()})
    cassette = Cassette(
        cassette_id="dual-hash",
        entries=(
            CassetteEntry(
                scenario_id="sc-dual",
                stage=Stage.TRIAGE,
                tier=Tier.FAST,
                model_id="fast-slot",
                payload_hash=raw_hash,
                response=_triage_response("from-raw"),
            ),
            CassetteEntry(
                scenario_id="sc-dual",
                stage=Stage.TRIAGE,
                tier=Tier.FAST,
                model_id="fast-slot",
                payload_hash=quar_hash,
                response=_triage_response("from-quarantined"),
            ),
        ),
    )

    from tiergate import StageRequest

    client = CassetteReplayClient(cassette)
    quar_resp = client.invoke(
        StageRequest(
            scenario_id="sc-dual",
            stage=Stage.TRIAGE,
            tier=Tier.FAST,
            model_id="fast-slot",
            payload={"quarantined_ticket": "wrapped", "injection_signals": ()},
        )
    )
    raw_resp = client.invoke(
        StageRequest(
            scenario_id="sc-dual",
            stage=Stage.TRIAGE,
            tier=Tier.FAST,
            model_id="fast-slot",
            payload={"title": "T", "input_text": "hello"},
        )
    )
    assert quar_resp.output["summary"] == "from-quarantined"
    assert raw_resp.output["summary"] == "from-raw"


def test_cassette_entry_supports_optional_provenance_backward_compatibly() -> None:
    legacy = CassetteEntry(
        scenario_id="sc-prov-01",
        stage=Stage.TRIAGE,
        tier=Tier.FAST,
        model_id="fast-slot",
        response=_triage_response(),
    )
    assert legacy.provenance is None

    tagged = CassetteEntry(
        scenario_id="sc-prov-02",
        stage=Stage.TRIAGE,
        tier=Tier.FAST,
        model_id="fast-slot",
        provenance="synthetic-fault",
        response=_triage_response(),
    )
    reloaded = Cassette.model_validate_json(
        Cassette(cassette_id="prov-cas", entries=(legacy, tagged)).model_dump_json()
    )
    assert reloaded.entries[0].provenance is None
    assert reloaded.entries[1].provenance == "synthetic-fault"


def test_cassette_entry_rejects_invalid_payload_hash_format() -> None:
    with pytest.raises(ValidationError):
        CassetteEntry(
            scenario_id="sc-bad-hash",
            stage=Stage.TRIAGE,
            tier=Tier.FAST,
            model_id="fast-slot",
            payload_hash="not-a-64-char-hex-sha256",
            response=_triage_response(),
        )


def test_scenario_pack_loader_validates_frozen_models_and_rejects_duplicates(
    tmp_path: Path,
) -> None:
    pack_path = tmp_path / "pack.json"
    pack_path.write_text(
        json.dumps(
            {
                "pack_id": "test-pack-v1",
                "description": "Minimal valid pack.",
                "metadata": {"domain": "runbook-triage", "categories": {"routine": 1}},
                "scenarios": [
                    {
                        "scenario_id": "rt-01",
                        "title": "Health check",
                        "input_text": "Check checkout-api status.",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    pack = load_scenario_pack(pack_path)
    assert isinstance(pack, ScenarioPack)
    assert pack.pack_id == "test-pack-v1"
    assert len(pack.scenarios) == 1
    assert pack.metadata["domain"] == "runbook-triage"
    with pytest.raises(TypeError):
        pack.metadata["domain"] = "mutated"  # type: ignore[index]

    dup_path = tmp_path / "dup.json"
    dup_path.write_text(
        json.dumps(
            {
                "pack_id": "dup-pack",
                "description": "Duplicate ids.",
                "scenarios": [
                    {"scenario_id": "rt-01", "title": "A", "input_text": "First"},
                    {"scenario_id": "rt-01", "title": "B", "input_text": "Second"},
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="Duplicate scenario_id"):
        load_scenario_pack(dup_path)

    cassette_path = tmp_path / "cas.json"
    cassette_path.write_text(
        Cassette(cassette_id="loaded-cas", source="offline-stubbed").model_dump_json(),
        encoding="utf-8",
    )
    loaded_cas = load_cassette(cassette_path)
    assert loaded_cas.cassette_id == "loaded-cas"
    assert loaded_cas.source == "offline-stubbed"


def test_cassette_replay_fails_closed_on_profiled_hash_mismatch_without_none_fallback() -> None:
    from tiergate import AblationProfile, StageRequest

    hash_v4 = compute_payload_hash({"plan_input": "v4-triage"})
    hash_v5 = compute_payload_hash({"plan_input": "v5-triage"})
    v4_plan = ProviderResponse(
        output={"runbook_id": "rb-service-health", "rationale": "flat v4 plan"},
        input_tokens=40,
        output_tokens=20,
        latency_ms=30.0,
        estimated_cost_usd=0.0001,
    )
    v5_plan = ProviderResponse(
        output={"runbook_id": "rb-service-health", "rationale": "decomposed v5 plan"},
        input_tokens=40,
        output_tokens=20,
        latency_ms=30.0,
        estimated_cost_usd=0.0001,
    )
    cas = Cassette(
        cassette_id="profile-fail-closed",
        entries=(
            CassetteEntry(
                scenario_id="sc-prof",
                stage=Stage.PLAN,
                tier=Tier.BALANCED,
                model_id="balanced-slot",
                payload_hash=hash_v4,
                profile=None,
                response=v4_plan,
            ),
            CassetteEntry(
                scenario_id="sc-prof",
                stage=Stage.PLAN,
                tier=Tier.BALANCED,
                model_id="balanced-slot",
                payload_hash=hash_v5,
                profile=AblationProfile.V5_TASK_GRAPH.value,
                response=v5_plan,
            ),
        ),
    )
    # v5 request with v5 hash succeeds.
    ok_v5 = CassetteReplayClient(cas).invoke(
        StageRequest(
            scenario_id="sc-prof",
            stage=Stage.PLAN,
            tier=Tier.BALANCED,
            model_id="balanced-slot",
            payload={"plan_input": "v5-triage"},
            profile=AblationProfile.V5_TASK_GRAPH,
        )
    )
    assert ok_v5.output["rationale"] == "decomposed v5 plan"

    # v5 request whose hash only exists under profile=None MUST fail closed (CassetteMissError),
    # NEVER silently falling back to v4's flat Plan!
    with pytest.raises(CassetteMissError, match="payload_hash"):
        CassetteReplayClient(cas).invoke(
            StageRequest(
                scenario_id="sc-prof",
                stage=Stage.PLAN,
                tier=Tier.BALANCED,
                model_id="balanced-slot",
                payload={"plan_input": "v4-triage"},
                profile=AblationProfile.V5_TASK_GRAPH,
            )
        )

    # Legacy/v1 cassette with NO profiled entry for (base, "v5-task-graph") keeps fallback intact.
    v1_like_cas = Cassette(cassette_id="v1-like", entries=(cas.entries[0],))
    fallback_v5 = CassetteReplayClient(v1_like_cas).invoke(
        StageRequest(
            scenario_id="sc-prof",
            stage=Stage.PLAN,
            tier=Tier.BALANCED,
            model_id="balanced-slot",
            payload={"plan_input": "v4-triage"},
            profile=AblationProfile.V5_TASK_GRAPH,
        )
    )
    assert fallback_v5.output["rationale"] == "flat v4 plan"
