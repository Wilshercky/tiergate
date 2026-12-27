"""Unit tests for the standalone zero-ADK, zero-OTel src/tiergate/audit/ package (M16)."""

from __future__ import annotations

import io
import json
import os
import stat
import subprocess
import sys
import threading
from pathlib import Path
from types import MappingProxyType
from typing import cast

import pytest
from pydantic import ValidationError

from tiergate.audit import (
    DETAIL_AUDIT_CLOCK_FAILED,
    DETAIL_AUDIT_LATCHED,
    DETAIL_AUDIT_SINK_FAILED,
    DETAIL_CONTEXT_OVERFLOW,
    DETAIL_HITL_PUBLISH_FAILED,
    DETAIL_HITL_VERIFIED,
    DETAIL_MODEL_ROUTE,
    DETAIL_MODEL_ROUTE_ESCALATED,
    DETAIL_TOOL_QUARANTINE,
    FALLBACK_TIMESTAMP_UTC,
    MAX_JSON_DEPTH,
    REASON_CODE_DEFAULT_DETAILS,
    SENSITIVE_KEY_SUBSTRINGS,
    AuditEvent,
    AuditEventKind,
    AuditSink,
    CompositeAuditSink,
    InMemoryAuditSink,
    JsonlAuditSink,
    OtelSpanAuditSink,
    format_hitl_hint,
    format_readback_summary,
    freeze_json_mapping,
    freeze_json_value,
    normalize_utc_timestamp,
    parse_strict_utc_iso,
    redact_json_value,
    validate_audit_sink,
)
from tiergate.models import JsonValue, PolicyGateVerdict, PolicyReasonCode, Stage, Tier

REPO_ROOT = Path(__file__).resolve().parents[1]
VALID_TS = "2026-06-15T12:30:45.123456+00:00"
VALID_SHA = "a" * 64


def _make_event(
    *,
    sequence: int = 1,
    kind: AuditEventKind = AuditEventKind.POLICY_GATE,
    timestamp_utc: str = VALID_TS,
    stage: Stage | None = None,
    tier: Tier | None = None,
    model_id: str | None = None,
    tool_name: str | None = "issue_credit",
    verdict: PolicyGateVerdict | None = PolicyGateVerdict.ALLOW,
    reason_code: PolicyReasonCode | None = PolicyReasonCode.ALLOWLISTED_READ_ONLY,
    call_sha256: str | None = None,
    issued_at_utc: str | None = None,
    expires_at_utc: str | None = None,
    readback_summary: str | None = None,
    taint_signals: tuple[str, ...] = (),
    escalation_reasons: tuple[str, ...] = (),
    detail: str = "",
) -> AuditEvent:
    return AuditEvent(
        timestamp_utc=timestamp_utc,
        sequence=sequence,
        kind=kind,
        scenario_id="adk-session",
        invocation_id="inv-001",
        stage=stage,
        tier=tier,
        model_id=model_id,
        tool_name=tool_name,
        verdict=verdict,
        reason_code=reason_code,
        call_sha256=call_sha256,
        issued_at_utc=issued_at_utc,
        expires_at_utc=expires_at_utc,
        readback_summary=readback_summary,
        taint_signals=taint_signals,
        escalation_reasons=escalation_reasons,
        detail=detail,
    )


def test_audit_event_kind_and_reason_code_default_details_coverage() -> None:
    assert [k.value for k in AuditEventKind] == [
        "policy_gate",
        "hitl_requested",
        "hitl_resolved",
        "tool_quarantine",
        "context_overflow",
        "model_route",
    ]

    assert isinstance(REASON_CODE_DEFAULT_DETAILS, MappingProxyType)
    assert set(REASON_CODE_DEFAULT_DETAILS.keys()) == set(PolicyReasonCode)
    assert len(REASON_CODE_DEFAULT_DETAILS) == 13
    assert PolicyReasonCode.CONFIRMATION_EXPIRED in REASON_CODE_DEFAULT_DETAILS
    for code, detail in REASON_CODE_DEFAULT_DETAILS.items():
        assert isinstance(detail, str), f"Non-str detail for {code}"
        assert detail.strip(), f"Empty detail for {code}"

    for constant in (
        DETAIL_TOOL_QUARANTINE,
        DETAIL_CONTEXT_OVERFLOW,
        DETAIL_MODEL_ROUTE,
        DETAIL_MODEL_ROUTE_ESCALATED,
        DETAIL_HITL_VERIFIED,
        DETAIL_HITL_PUBLISH_FAILED,
        DETAIL_AUDIT_SINK_FAILED,
        DETAIL_AUDIT_CLOCK_FAILED,
        DETAIL_AUDIT_LATCHED,
    ):
        assert isinstance(constant, str)
        assert constant.strip()
    assert parse_strict_utc_iso(FALLBACK_TIMESTAMP_UTC) == 0


def test_audit_event_immutability_strict_validation_and_jsonl() -> None:
    assert "arguments" not in AuditEvent.model_fields
    assert "raw_arguments" not in AuditEvent.model_fields

    event = _make_event(
        sequence=2,
        kind=AuditEventKind.HITL_REQUESTED,
        tool_name="issue_credit",
        verdict=PolicyGateVerdict.REQUIRE_APPROVAL,
        reason_code=PolicyReasonCode.MUTATING_ACTION_REQUIRES_APPROVAL,
        call_sha256=VALID_SHA,
        issued_at_utc=VALID_TS,
        expires_at_utc="2026-06-15T12:32:45.123456+00:00",
        readback_summary='issue_credit(account_id="acct-1")',
        detail=REASON_CODE_DEFAULT_DETAILS[PolicyReasonCode.MUTATING_ACTION_REQUIRES_APPROVAL],
    )

    with pytest.raises(ValidationError):
        event.sequence = 99  # type: ignore[misc]

    with pytest.raises(ValidationError):
        AuditEvent.model_validate({**event.model_dump(), "raw_args": {"secret": "x"}})

    for bad_seq in (0, -1, True, False, "1", 1.0):
        with pytest.raises(ValidationError):
            AuditEvent.model_validate({**event.model_dump(), "sequence": bad_seq})

    for bad_ts in ("2026-06-15T12:30:45", "2026-06-15T12:30:45+02:00", "not-a-ts", VALID_TS + "\n"):
        with pytest.raises(ValidationError):
            _make_event(timestamp_utc=bad_ts)

    with pytest.raises(ValidationError):
        _make_event(call_sha256="A" * 64)
    with pytest.raises(ValidationError):
        _make_event(call_sha256="short")
    with pytest.raises(ValidationError):
        _make_event(issued_at_utc="2026-06-15T12:30:45")
    with pytest.raises(ValidationError):
        _make_event(expires_at_utc="2026-06-15T12:30:45+01:00")
    with pytest.raises(ValidationError):
        _make_event(readback_summary="x" * 513)

    multiline_event = _make_event(detail="line1\nline2")
    line = multiline_event.to_jsonl()
    assert "\n" not in line
    assert "\r" not in line
    assert AuditEvent.model_validate_json(line) == multiline_event


def test_audit_event_to_otel_attributes_exact_keys_and_omissions() -> None:
    minimal = AuditEvent(
        timestamp_utc=VALID_TS,
        sequence=1,
        kind=AuditEventKind.POLICY_GATE,
        scenario_id="sc-1",
        invocation_id="inv-1",
        readback_summary='lookup(account_id="acct-1")',
        detail="Read-only tool allowed by policy",
    )
    assert minimal.to_otel_attributes() == {
        "tiergate.event.kind": "policy_gate",
        "tiergate.event.sequence": 1,
        "tiergate.scenario_id": "sc-1",
        "tiergate.invocation_id": "inv-1",
    }

    full = _make_event(
        sequence=7,
        kind=AuditEventKind.MODEL_ROUTE,
        stage=Stage.VERIFY,
        tier=Tier.FRONTIER,
        model_id="gemini-4-neon",
        tool_name="issue_credit",
        verdict=PolicyGateVerdict.REQUIRE_APPROVAL,
        reason_code=PolicyReasonCode.MUTATING_ACTION_REQUIRES_APPROVAL,
        call_sha256=VALID_SHA,
        issued_at_utc=VALID_TS,
        expires_at_utc="2026-06-15T12:32:45.123456+00:00",
        readback_summary="issue_credit(amount=25)",
        taint_signals=("delimiter_spoofing",),
        escalation_reasons=("low_confidence", "tool_output_tainted"),
        detail=DETAIL_MODEL_ROUTE_ESCALATED,
    )
    attrs = full.to_otel_attributes()
    assert attrs == {
        "tiergate.event.kind": "model_route",
        "tiergate.event.sequence": 7,
        "tiergate.scenario_id": "adk-session",
        "tiergate.invocation_id": "inv-001",
        "tiergate.stage": "Verify",
        "tiergate.tier": "frontier",
        "tiergate.model_id": "gemini-4-neon",
        "tiergate.tool.name": "issue_credit",
        "tiergate.policy.verdict": "require_approval",
        "tiergate.policy.reason_code": "mutating_action_requires_approval",
        "tiergate.hitl.call_sha256": VALID_SHA,
        "tiergate.hitl.issued_at_utc": VALID_TS,
        "tiergate.hitl.expires_at_utc": "2026-06-15T12:32:45.123456+00:00",
        "tiergate.taint.signals": ("delimiter_spoofing",),
        "tiergate.routing.escalation_reasons": ("low_confidence", "tool_output_tainted"),
        "gen_ai.tool.name": "issue_credit",
        "gen_ai.request.model": "gemini-4-neon",
    }
    assert "detail" not in attrs
    assert "readback_summary" not in attrs
    assert "tiergate.detail" not in attrs
    assert "tiergate.readback_summary" not in attrs


def test_utc_microsecond_normalization_and_strict_iso_parsing() -> None:
    issued_us, issued_iso = normalize_utc_timestamp(1700000000.0)
    exact_us, exact_iso = normalize_utc_timestamp(1700000000.2)
    ttl_us = round(0.2 * 1_000_000)

    assert issued_us == 1_700_000_000_000_000
    assert issued_iso == "2023-11-14T22:13:20.000000+00:00"
    assert exact_us == issued_us + ttl_us
    assert exact_iso == "2023-11-14T22:13:20.200000+00:00"
    assert parse_strict_utc_iso(issued_iso) == issued_us
    assert parse_strict_utc_iso(exact_iso) == exact_us

    one_us_past_iso = "2023-11-14T22:13:20.200001+00:00"
    one_us_past_us = parse_strict_utc_iso(one_us_past_iso)
    assert one_us_past_us is not None
    assert one_us_past_us == issued_us + ttl_us + 1
    assert one_us_past_us > issued_us + ttl_us

    sub_us, sub_iso = normalize_utc_timestamp(1700000000.0000002)
    assert sub_us == 1_700_000_000_000_000
    assert parse_strict_utc_iso(sub_iso) == sub_us

    neg_us, neg_iso = normalize_utc_timestamp(-1.5)
    assert neg_us == -1_500_000
    assert neg_iso == "1969-12-31T23:59:58.500000+00:00"
    assert parse_strict_utc_iso(neg_iso) == neg_us

    int_us, int_iso = normalize_utc_timestamp(1700000000)
    assert int_us == 1_700_000_000_000_000
    assert parse_strict_utc_iso(int_iso) == int_us

    assert parse_strict_utc_iso("2023-11-14T22:13:20Z") == 1_700_000_000_000_000
    assert parse_strict_utc_iso("2023-11-14T22:13:20.2Z") == 1_700_000_000_200_000

    for bad_epoch in (True, False, float("nan"), float("inf"), float("-inf"), 10**400, 1e20, "10"):
        with pytest.raises((ValueError, OverflowError)):
            normalize_utc_timestamp(bad_epoch)  # type: ignore[arg-type]

    for bad_iso in (
        None,
        1700000000,
        "",
        "2023-11-14T22:13:20",
        "2023-11-14T22:13:20+01:00",
        "2023-11-14T22:13:20-00:00",
        "2023-11-14 22:13:20+00:00",
        "2023-11-14T22:13:20.000000+00:00\n",
        "2023-11-14T22:13:20.1234567+00:00",
        "2023-02-30T00:00:00+00:00",
        "٢٠٢٣-11-14T22:13:20+00:00",
        "2023-11-14T22:13:20.000000+00:00é",
    ):
        assert parse_strict_utc_iso(bad_iso) is None


def test_redaction_all_nine_sensitive_substrings_and_value_bounds() -> None:
    assert SENSITIVE_KEY_SUBSTRINGS == (
        "password",
        "secret",
        "token",
        "api_key",
        "apikey",
        "authorization",
        "cookie",
        "credential",
        "private_key",
    )

    val_inner = "masked-inner-1"
    val_nested = "masked-inner-2"
    inner_key = "inner_" + "token"
    nested_key = "nested_" + "secret"
    payload: dict[str, JsonValue] = {
        "user_Password": "p1",
        "client_SECRET_val": {"nested": "p2"},
        "refreshToken": ["p3"],
        "X-Api_Key": "p4",
        "myApiKey": "p5",
        "Authorization": "Bearer p6",
        "set_cookie_hdr": "p7",
        "dbCredential": 12345,
        "ssh_PRIVATE_KEY": "p9",
        "nested": {
            inner_key: val_inner,
            "items": [{nested_key: val_nested}, {"safe": "x" * 121}],
            "exact120": "y" * 120,
        },
    }

    redacted = cast(MappingProxyType[str, JsonValue], redact_json_value(payload))
    for key in (
        "user_Password",
        "client_SECRET_val",
        "refreshToken",
        "X-Api_Key",
        "myApiKey",
        "Authorization",
        "set_cookie_hdr",
        "dbCredential",
        "ssh_PRIVATE_KEY",
    ):
        assert redacted[key] == "[REDACTED]"

    nested = cast(MappingProxyType[str, JsonValue], redacted["nested"])
    assert nested[inner_key] == "[REDACTED]"
    assert nested["exact120"] == "y" * 120
    items = cast(tuple[JsonValue, ...], nested["items"])
    assert cast(MappingProxyType[str, JsonValue], items[0])[nested_key] == "[REDACTED]"
    capped = cast(str, cast(MappingProxyType[str, JsonValue], items[1])["safe"])
    assert len(capped) == 120
    assert capped == ("x" * 117) + "..."


def test_readback_summary_hitl_hint_formatting_and_deep_freeze() -> None:
    args: dict[str, JsonValue] = {
        "z_note": "refund approved",
        "a_amount": 42.5,
        "api_key": "demo-redaction-sample",
    }
    summary = format_readback_summary("issue_credit", args)
    assert summary == 'issue_credit(a_amount=42.5, api_key="[REDACTED]", z_note="refund approved")'
    assert format_readback_summary("ping", {}) == "ping()"

    hint_no_ttl = format_hitl_hint(
        "issue_credit",
        args,
        PolicyReasonCode.MUTATING_ACTION_REQUIRES_APPROVAL,
        ttl_seconds=None,
    )
    assert hint_no_ttl == (
        'Approve issue_credit(a_amount=42.5, api_key="[REDACTED]", z_note="refund approved"): '
        "Mutating tool requires human approval"
    )

    hint_int_ttl = format_hitl_hint(
        "issue_credit",
        {"account_id": "acct-1"},
        PolicyReasonCode.MUTATING_ACTION_REQUIRES_APPROVAL,
        ttl_seconds=120.0,
    )
    assert hint_int_ttl == (
        'Approve issue_credit(account_id="acct-1") [expires in 120s]: '
        "Mutating tool requires human approval"
    )

    hint_frac_ttl = format_hitl_hint(
        "issue_credit",
        {"account_id": "acct-1"},
        PolicyReasonCode.MUTATING_ACTION_REQUIRES_APPROVAL,
        ttl_seconds=1.5,
    )
    assert "[expires in 1.5s]:" in hint_frac_ttl

    huge_args: dict[str, JsonValue] = {f"k{i:02d}": "v" * 100 for i in range(10)}
    capped_summary = format_readback_summary("bulk_op", huge_args)
    assert len(capped_summary) == 512
    assert capped_summary.endswith("...")

    capped_hint = format_hitl_hint(
        "bulk_op",
        huge_args,
        PolicyReasonCode.MUTATING_ACTION_REQUIRES_APPROVAL,
        ttl_seconds=60,
    )
    assert len(capped_hint) == 512
    assert capped_hint.endswith("...")

    for bad_ttl in (True, 0, -5.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="ttl_seconds"):
            format_hitl_hint(
                "issue_credit",
                {},
                PolicyReasonCode.MUTATING_ACTION_REQUIRES_APPROVAL,
                ttl_seconds=bad_ttl,
            )

    raw_mutable: dict[str, object] = {"a": [1, {"b": "c"}]}
    frozen = freeze_json_mapping(raw_mutable)
    assert isinstance(frozen, MappingProxyType)
    assert isinstance(frozen["a"], tuple)
    assert isinstance(frozen["a"][1], MappingProxyType)
    with pytest.raises(TypeError):
        frozen["x"] = 1  # type: ignore[index]
    with pytest.raises(ValueError, match="Non-finite"):
        freeze_json_value(float("nan"))
    with pytest.raises(ValueError, match="Unsupported JSON value"):
        freeze_json_value(object())
    with pytest.raises(ValueError, match="max_str_len"):
        redact_json_value("abc", max_str_len=3)
    with pytest.raises(ValueError, match="max_chars"):
        format_readback_summary("op", {}, max_chars=3)
    with pytest.raises(ValueError, match="JSON object keys must be str"):
        freeze_json_mapping({1: "v"})  # type: ignore[dict-item]


def test_redaction_and_freezing_bound_depth_cycles_shared_dags_and_keys() -> None:
    assert MAX_JSON_DEPTH == 64

    deep: dict[str, object] = {"n": 0}
    for _ in range(600):
        deep = {"n": [deep]}

    cycle_dict: dict[str, object] = {}
    cycle_dict["self"] = cycle_dict

    cycle_list: list[object] = []
    cycle_list.append(cycle_list)
    cycle_list_map: dict[str, object] = {"items": cycle_list}

    for payload in (deep, cycle_dict, cycle_list_map):
        with pytest.raises(ValueError, match=r"depth|Cyclic"):
            freeze_json_mapping(payload)
        with pytest.raises(ValueError, match=r"depth|Cyclic"):
            redact_json_value(cast(JsonValue, payload))
        with pytest.raises(ValueError, match=r"depth|Cyclic"):
            format_readback_summary("op", cast(dict[str, JsonValue], payload))

    with pytest.raises(ValueError, match="Cyclic"):
        redact_json_value(cast(JsonValue, cycle_list))

    bad_key: dict[object, object] = {1: "x"}
    with pytest.raises(ValueError, match="JSON object keys must be str"):
        freeze_json_mapping(cast(dict[str, object], bad_key))
    with pytest.raises(ValueError, match="JSON object keys must be str"):
        redact_json_value(cast(JsonValue, bad_key))
    with pytest.raises(ValueError, match="JSON object keys must be str"):
        format_readback_summary("op", cast(dict[str, JsonValue], bad_key))

    shared: dict[str, object] = {"api_key": "demo-val", "label": "ok"}
    dag: dict[str, object] = {"a": shared, "b": shared, "items": [shared, shared]}
    frozen_dag = freeze_json_mapping(dag)
    assert frozen_dag["a"] == frozen_dag["b"]
    redacted_dag = cast(MappingProxyType[str, JsonValue], redact_json_value(frozen_dag))
    assert cast(MappingProxyType[str, JsonValue], redacted_dag["a"])["api_key"] == "[REDACTED]"
    assert cast(MappingProxyType[str, JsonValue], redacted_dag["b"])["label"] == "ok"
    summary = format_readback_summary("op", frozen_dag)
    assert 'api_key":"[REDACTED]"' in summary
    assert 'label":"ok"' in summary


def test_in_memory_sink_and_validate_audit_sink() -> None:
    sink = InMemoryAuditSink()
    assert isinstance(sink, AuditSink)
    assert validate_audit_sink(sink) is sink

    e1 = _make_event(sequence=1)
    e2 = _make_event(sequence=2)
    sink.emit(e1)
    snap = sink.events
    sink.emit(e2)

    assert snap == (e1,)
    assert sink.events == (e1, e2)
    sink.clear()
    assert sink.events == ()

    class _BadEmitAttr:
        emit = 3

    for bad in (None, 123, "sink", _BadEmitAttr(), object()):
        with pytest.raises(TypeError):
            validate_audit_sink(bad)


def test_jsonl_audit_sink_perms_append_close_textio_and_threads(tmp_path: Path) -> None:
    new_file = tmp_path / "audit.jsonl"
    e1 = _make_event(sequence=1)
    e2 = _make_event(sequence=2, detail="second event")

    with JsonlAuditSink(new_file) as sink:
        sink.emit(e1)
        sink.emit(e2)

    assert stat.S_IMODE(new_file.stat().st_mode) == 0o600
    lines = new_file.read_text(encoding="utf-8").splitlines()
    assert [AuditEvent.model_validate_json(line) for line in lines] == [e1, e2]

    with pytest.raises(ValueError, match="closed"):
        sink.emit(e1)
    sink.close()  # idempotent

    existing = tmp_path / "existing.jsonl"
    existing.write_text(e1.to_jsonl() + "\n", encoding="utf-8")
    os.chmod(existing, 0o644)
    with JsonlAuditSink(str(existing)) as sink2:
        sink2.emit(e2)
    assert stat.S_IMODE(existing.stat().st_mode) == 0o644
    existing_lines = existing.read_text(encoding="utf-8").splitlines()
    assert [AuditEvent.model_validate_json(line) for line in existing_lines] == [e1, e2]

    buf = io.StringIO()
    with JsonlAuditSink(buf) as mem_sink:
        mem_sink.emit(e1)
    assert not buf.closed
    assert AuditEvent.model_validate_json(buf.getvalue().strip()) == e1
    with pytest.raises(ValueError, match="closed"):
        mem_sink.emit(e2)

    with pytest.raises(FileNotFoundError):
        JsonlAuditSink(tmp_path / "missing_dir" / "audit.jsonl")
    with pytest.raises(TypeError):
        JsonlAuditSink(123)  # type: ignore[arg-type]

    class _ShortWriteStream(io.StringIO):
        def write(self, s: str) -> int:
            return super().write(s[:4])

    class _ZeroWriteStream(io.StringIO):
        def write(self, s: str) -> int:
            return 0

    with pytest.raises(OSError, match="Incomplete write"):
        JsonlAuditSink(_ShortWriteStream()).emit(e1)
    with pytest.raises(OSError, match="Incomplete write"):
        JsonlAuditSink(_ZeroWriteStream()).emit(e1)

    threaded_file = tmp_path / "threaded.jsonl"
    errors: list[Exception] = []
    with JsonlAuditSink(threaded_file) as shared_sink:

        def _worker(offset: int) -> None:
            try:
                for i in range(1, 26):
                    shared_sink.emit(_make_event(sequence=offset * 100 + i))
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(t,)) for t in range(1, 9)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    assert errors == []
    parsed_lines = threaded_file.read_text(encoding="utf-8").splitlines()
    assert len(parsed_lines) == 200
    sequences = sorted(AuditEvent.model_validate_json(line).sequence for line in parsed_lines)
    assert len(set(sequences)) == 200
    assert all(isinstance(json.loads(line), dict) for line in parsed_lines)


def test_otel_span_audit_sink_and_harness_guard(tmp_path: Path) -> None:
    recorded: list[tuple[str, dict[str, object]]] = []

    class _RecordingSpan:
        def is_recording(self) -> bool:
            return True

        def add_event(self, name: str, attributes: dict[str, object]) -> None:
            recorded.append((name, attributes))

    class _MinimalSpan:
        def add_event(self, name: str, attributes: dict[str, object]) -> None:
            recorded.append((name, attributes))

    class _NonRecordingSpan:
        def is_recording(self) -> bool:
            return False

        def add_event(self, name: str, attributes: dict[str, object]) -> None:
            raise AssertionError("Non-recording span must not receive add_event")

    event = _make_event(
        sequence=3,
        kind=AuditEventKind.MODEL_ROUTE,
        stage=Stage.PLAN,
        tier=Tier.BALANCED,
        model_id="gemini-helium",
        tool_name=None,
        verdict=None,
        reason_code=None,
    )
    expected_attrs: dict[str, object] = {
        "tiergate.event.kind": "model_route",
        "tiergate.event.sequence": 3,
        "tiergate.scenario_id": "adk-session",
        "tiergate.invocation_id": "inv-001",
        "tiergate.stage": "Plan",
        "tiergate.tier": "balanced",
        "tiergate.model_id": "gemini-helium",
        "gen_ai.request.model": "gemini-helium",
    }

    OtelSpanAuditSink(span_provider=lambda: _RecordingSpan()).emit(event)
    assert recorded == [("tiergate.audit", expected_attrs)]

    OtelSpanAuditSink(span_provider=lambda: _MinimalSpan(), event_name="custom.audit").emit(event)
    assert recorded[-1] == ("custom.audit", expected_attrs)

    OtelSpanAuditSink(span_provider=lambda: _NonRecordingSpan()).emit(event)
    OtelSpanAuditSink(span_provider=lambda: None).emit(event)
    OtelSpanAuditSink().emit(event)  # opentelemetry absent -> clean no-op

    with pytest.raises(TypeError):
        OtelSpanAuditSink(span_provider=lambda: object()).emit(event)
    with pytest.raises(TypeError):
        OtelSpanAuditSink(span_provider="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="event_name"):
        OtelSpanAuditSink(event_name="   ")

    # Isolated boundary checks for real opentelemetry.trace import behavior (B3, N2).
    probe_code = (
        "import json\n"
        "from tiergate.audit import AuditEvent, FALLBACK_TIMESTAMP_UTC, OtelSpanAuditSink\n"
        "ev = AuditEvent(\n"
        "    timestamp_utc=FALLBACK_TIMESTAMP_UTC,\n"
        "    sequence=1,\n"
        '    kind="policy_gate",\n'
        '    scenario_id="sc-1",\n'
        '    invocation_id="inv-1",\n'
        ")\n"
        "OtelSpanAuditSink().emit(ev)\n"
        'print("OK")\n'
    )

    def _run_probe(extra_path: Path | None) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        env.pop("GEMINI_API_KEY", None)
        parts = [str(REPO_ROOT / "src")]
        if extra_path is not None:
            parts.insert(0, str(extra_path))
        env["PYTHONPATH"] = os.pathsep.join(parts)
        return subprocess.run(  # noqa: S603
            [sys.executable, "-c", probe_code],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    absent_res = _run_probe(None)
    assert absent_res.returncode == 0, absent_res.stderr
    assert absent_res.stdout.strip() == "OK"

    working_dir = tmp_path / "working_otel"
    (working_dir / "opentelemetry").mkdir(parents=True)
    (working_dir / "opentelemetry" / "__init__.py").write_text("", encoding="utf-8")
    (working_dir / "opentelemetry" / "trace.py").write_text(
        "import json\n"
        "class _Span:\n"
        "    def is_recording(self):\n"
        "        return True\n"
        "    def add_event(self, name, attrs):\n"
        "        print(json.dumps([name, attrs], sort_keys=True))\n"
        "def get_current_span():\n"
        "    return _Span()\n",
        encoding="utf-8",
    )
    working_res = _run_probe(working_dir)
    assert working_res.returncode == 0, working_res.stderr
    working_lines = working_res.stdout.strip().splitlines()
    assert json.loads(working_lines[0]) == [
        "tiergate.audit",
        {
            "tiergate.event.kind": "policy_gate",
            "tiergate.event.sequence": 1,
            "tiergate.invocation_id": "inv-1",
            "tiergate.scenario_id": "sc-1",
        },
    ]
    assert working_lines[1] == "OK"

    broken_dir = tmp_path / "broken_import"
    (broken_dir / "opentelemetry").mkdir(parents=True)
    (broken_dir / "opentelemetry" / "__init__.py").write_text("", encoding="utf-8")
    (broken_dir / "opentelemetry" / "trace.py").write_text(
        'raise ImportError("broken test dependency")\n', encoding="utf-8"
    )
    broken_res = _run_probe(broken_dir)
    assert broken_res.returncode != 0
    assert "ImportError: broken test dependency" in broken_res.stderr

    missing_dep_dir = tmp_path / "missing_dep"
    (missing_dep_dir / "opentelemetry").mkdir(parents=True)
    (missing_dep_dir / "opentelemetry" / "__init__.py").write_text("", encoding="utf-8")
    (missing_dep_dir / "opentelemetry" / "trace.py").write_text(
        'raise ModuleNotFoundError("missing transitive", name="missing_dep")\n',
        encoding="utf-8",
    )
    missing_dep_res = _run_probe(missing_dep_dir)
    assert missing_dep_res.returncode != 0
    assert "ModuleNotFoundError: missing transitive" in missing_dep_res.stderr

    proc = subprocess.run(  # noqa: S603
        [sys.executable, str(REPO_ROOT / "scripts" / "check_harness.py"), "src/tiergate/audit"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_composite_audit_sink_ordering_errors_noop_and_validation() -> None:
    order: list[str] = []

    class _NamedSink:
        def __init__(self, label: str, *, fail: bool = False) -> None:
            self._label = label
            self._fail = fail

        def emit(self, event: AuditEvent) -> None:
            order.append(f"{self._label}:{event.sequence}")
            if self._fail:
                raise RuntimeError(f"boom:{self._label}")

    e1 = _make_event(sequence=1)

    noop = CompositeAuditSink(())
    assert noop.sinks == ()
    noop.emit(e1)

    s1, s2 = _NamedSink("first"), _NamedSink("second")
    comp = CompositeAuditSink([s1, s2])
    comp.emit(e1)
    assert order == ["first:1", "second:1"]

    order.clear()
    failing = CompositeAuditSink([_NamedSink("a"), _NamedSink("b", fail=True), _NamedSink("c")])
    with pytest.raises(RuntimeError, match="boom:b"):
        failing.emit(e1)
    assert order == ["a:1", "b:1"]

    class _BadChild:
        emit = 3

    with pytest.raises(TypeError):
        CompositeAuditSink([_BadChild()])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        CompositeAuditSink("not-a-sequence")  # type: ignore[arg-type]
