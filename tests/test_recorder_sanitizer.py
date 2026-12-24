from pathlib import Path
from typing import cast

import pytest

from tiergate import (
    CassetteRecorder,
    CassetteReplayClient,
    FaultKind,
    Harness,
    ProviderClient,
    ProviderMalformedJsonError,
    ProviderRateLimitError,
    ProviderResponse,
    Scenario,
    Stage,
    StageRequest,
    Tier,
    TierModelMap,
    ToolCall,
    compute_payload_hash,
    load_cassette,
    sanitize_value,
    scan_for_secrets,
)

# Synthetic secrets constructed dynamically so scripts/check_cleanroom.py never flags test literals.
_SYNTH_AIZA = "AIza" + "SyTestKey9876543210abcdef1234567890"
_SYNTH_ACTIVE = "personal-local-gemini-secret-xyz987"
_SYNTH_BEARER = "Bearer " + "eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCJ9.payload.sig"
_SYNTH_PRIV = "-----" + "BEGIN RSA PRIVATE KEY" + "-----\nMIIE...\n-----END RSA PRIVATE KEY-----"


def test_sanitize_value_redacts_nested_secrets_and_preserves_safe_tool_fields() -> None:
    dirty = {
        "summary": (
            f"Called upstream with {_SYNTH_AIZA}, key={_SYNTH_ACTIVE}, "
            f"and {_SYNTH_BEARER} plus x-goog-api-key: raw-hdr-999"
        ),
        "headers": {
            "Authorization": _SYNTH_BEARER,
            "X-Goog-Api-Key": "header-secret-123",
            "api-key": "inline-k-456",
            "api_key": "snake-k-789",
            "client_secret": "shh-secret",
            "access_token": "tok-abc",
        },
        "nested": [
            {"token": "nested-tok", "secret": "nested-sec"},
            {"private_block": _SYNTH_PRIV},
        ],
        "safe_tool": {
            "name": "disable_api_key",
            "arguments": {
                "account_id": "acct-104",
                "key_id": "key-rot-442",
                "reason": "Rotate exposed staging key",
            },
        },
    }

    clean = sanitize_value(dirty, active_secrets=(_SYNTH_ACTIVE,))
    assert isinstance(clean, dict)
    clean_map = cast(dict[str, object], clean)
    summary = str(clean_map["summary"])
    assert _SYNTH_AIZA not in summary
    assert _SYNTH_ACTIVE not in summary
    assert "eyJhbGciOiJSUzI1NiIs" not in summary
    assert "raw-hdr-999" not in summary

    headers = cast(dict[str, object], clean_map["headers"])
    for k in headers:
        assert headers[k] == "[REDACTED]"

    nested = cast(list[dict[str, object]], clean_map["nested"])
    assert nested[0] == {"token": "[REDACTED]", "secret": "[REDACTED]"}
    assert "BEGIN RSA PRIVATE KEY" not in str(nested[1]["private_block"])

    # Legitimate disable_api_key tool payload must stay intact.
    assert clean_map["safe_tool"] == dirty["safe_tool"]
    assert scan_for_secrets(clean_map, forbidden_secrets=(_SYNTH_ACTIVE,)) == ()


def test_scan_for_secrets_detects_all_credential_classes() -> None:
    dirty_obj = {
        "a": _SYNTH_AIZA,
        "b": f"Active {_SYNTH_ACTIVE}",
        "c": _SYNTH_BEARER,
        "Authorization": "raw-auth-value",
        "x-goog-api-key": "raw-goog-key",
        "nested": [{"api_key": "abc", "token": "def", "secret": "ghi"}],
        "pem": _SYNTH_PRIV,
    }

    findings = scan_for_secrets(dirty_obj, forbidden_secrets=(_SYNTH_ACTIVE,))
    assert len(findings) >= 8
    joined = "\n".join(findings)
    assert "active-secret" in joined
    assert "google-api-key" in joined
    assert "bearer-token" in joined
    assert "sensitive-key" in joined
    assert "private-key" in joined

    clean_obj = {
        "name": "disable_api_key",
        "arguments": {"account_id": "acct-1", "key_id": "key-9", "reason": "Routine rotation"},
        "headers": {"Authorization": "[REDACTED]", "x-goog-api-key": "[REDACTED]"},
    }
    assert scan_for_secrets(clean_obj, forbidden_secrets=(_SYNTH_ACTIVE,)) == ()


def test_cassette_recorder_sanitizes_responses_and_faults_and_replays_cleanly(
    tmp_path: Path,
) -> None:
    attempts = 0

    class _DirtyProvider:
        def invoke(self, request: StageRequest) -> ProviderResponse:
            nonlocal attempts
            _ = request
            attempts += 1
            if attempts == 1:
                raise ProviderRateLimitError(
                    f"429 throttled for key {_SYNTH_AIZA}",
                    latency_ms=15.0,
                )
            if attempts == 2:
                raise ProviderMalformedJsonError(
                    f"Bad JSON with {_SYNTH_BEARER}",
                    raw_text=f'{{"api_key": "{_SYNTH_ACTIVE}"',
                    latency_ms=20.0,
                )
            return ProviderResponse(
                output={
                    "severity": "medium",
                    "service_id": "checkout-api",
                    "refund_requested": False,
                    "tags": ["latency"],
                    "summary": f"Recovered after leak {_SYNTH_ACTIVE} and {_SYNTH_AIZA}",
                },
                input_tokens=90,
                output_tokens=30,
                latency_ms=80.0,
                estimated_cost_usd=0.00012,
                tool_calls=(
                    ToolCall(
                        name="get_service_status",
                        arguments={"service_id": "checkout-api", "x-goog-api-key": "leak-me"},
                    ),
                ),
            )

    recorder = CassetteRecorder(
        provider=_DirtyProvider(),
        cassette_id="rec-dirty-v1",
        source="offline-stubbed",
        active_secrets=(_SYNTH_ACTIVE,),
    )
    assert isinstance(recorder, ProviderClient)

    req = StageRequest(
        scenario_id="sc-rec-01",
        stage=Stage.TRIAGE,
        tier=Tier.FAST,
        model_id="fast-slot",
        payload={"title": "Dirty test", "input_text": "Check checkout-api."},
    )
    with pytest.raises(ProviderRateLimitError):
        recorder.invoke(req)
    with pytest.raises(ProviderMalformedJsonError):
        recorder.invoke(req)
    resp = recorder.invoke(req)

    assert _SYNTH_ACTIVE not in str(resp.output["summary"])
    assert _SYNTH_AIZA not in str(resp.output["summary"])
    assert resp.tool_calls[0].arguments["x-goog-api-key"] == "[REDACTED]"

    out_path = tmp_path / "recorded.json"
    cassette = recorder.write_cassette(out_path)
    assert cassette.source == "offline-stubbed"
    assert len(cassette.entries) == 3
    expected_hash = compute_payload_hash(req.payload)
    assert all(e.payload_hash == expected_hash for e in cassette.entries)
    assert cassette.entries[0].fault is not None
    assert cassette.entries[0].fault.kind is FaultKind.HTTP_429
    assert cassette.entries[1].fault is not None
    assert cassette.entries[1].fault.kind is FaultKind.MALFORMED_JSON

    raw_json = out_path.read_text(encoding="utf-8")
    assert scan_for_secrets(raw_json, forbidden_secrets=(_SYNTH_ACTIVE,)) == ()

    # Replay recorded cassette offline through Harness after skipping the two faults.
    reloaded = load_cassette(out_path)
    replay = CassetteReplayClient(reloaded)
    with pytest.raises(ProviderRateLimitError):
        replay.invoke(req)
    with pytest.raises(ProviderMalformedJsonError):
        replay.invoke(req)
    scenario = Scenario(
        scenario_id="sc-rec-01",
        title="Dirty test",
        input_text="Check checkout-api.",
    )
    tier_models = TierModelMap(fast="fast-slot", balanced="bal-slot", frontier="front-slot")
    res = Harness(provider=replay, tier_models=tier_models).run(scenario)
    assert res.triage.service_id == "checkout-api"
