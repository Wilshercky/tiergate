#!/usr/bin/env python3
"""Record or dry-run sanitized Cassette ledgers for Runbook Triage Scenario packs (v1 and v2)."""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal, cast

from pydantic import BaseModel, ValidationError

from tiergate import (
    MAX_RECORDING_SPEND_CAP_USD,
    STAGE_MAX_RETRIES,
    AblationProfile,
    Cassette,
    CassetteFault,
    CassetteMissError,
    CassetteRecorder,
    CassetteReplayClient,
    CassetteReplayError,
    ExecuteProviderOutput,
    FaultKind,
    GenAIConfigError,
    GoogleGenAIClient,
    Harness,
    JsonValue,
    ModelPricing,
    PlanOutput,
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
    TriageOutput,
    VerifyProviderOutput,
    compute_payload_hash,
    load_cassette,
    load_scenario_pack,
)
from tiergate.cassette import cassette_entry_profile
from tiergate.context import ScenarioContext, extract_scenario_contexts
from tiergate.genai_client import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    estimate_worst_case_cost_usd,
    validate_personal_api_env,
)
from tiergate.grader import grade_workflow_result
from tiergate.graph import extract_expected_subtasks
from tiergate.meta import (
    BaselineProposer,
    HarnessCandidate,
    TrainTraceSummary,
    build_train_trace_summary,
    proposer_stage_request,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENARIOS_PATH = Path("data/scenarios/runbook_triage_v1.json")
DEFAULT_CASSETTE_PATH = Path("data/cassettes/runbook_triage_v1.json")
DEFAULT_STUB_FIXTURES_PATH = Path("data/fixtures/offline_stub_responses.json")
DEFAULT_CASSETTE_ID = "runbook-triage-v1"
V2_CASSETTE_PATH = Path("data/cassettes/runbook_triage_v2.json")
V2_STUB_FIXTURES_PATH = Path("data/fixtures/offline_stub_responses_v2.json")

DEFAULT_TIER_MODELS = TierModelMap(
    fast="gemini-3.5-flash-lite",
    balanced="gemini-helium",
    frontier="gemini-4-neon",
)

# Declarative per-1M-token USD pricing table (operator should verify live AI Studio rates).
DEFAULT_PRICING: Mapping[str, ModelPricing] = MappingProxyType(
    {
        "gemini-3.5-flash-lite": ModelPricing(
            input_per_million_usd=0.10, output_per_million_usd=0.40
        ),
        "gemini-helium": ModelPricing(input_per_million_usd=0.30, output_per_million_usd=2.50),
        "gemini-4-neon": ModelPricing(input_per_million_usd=1.25, output_per_million_usd=10.00),
    }
)

# Recording v1-schema-retry + v3-verify-escalate covers every Stage request for v0 through v3.
RECORDING_PROFILES: tuple[AblationProfile, ...] = (
    AblationProfile.V1_SCHEMA_RETRY,
    AblationProfile.V3_VERIFY_ESCALATE,
)
V2_RECORDING_PROFILES: tuple[AblationProfile, ...] = (
    AblationProfile.V1_SCHEMA_RETRY,
    AblationProfile.V3_VERIFY_ESCALATE,
    AblationProfile.V4_CONTEXT_GUARD,
    AblationProfile.V5_TASK_GRAPH,
)


@dataclass(frozen=True)
class StubSpec:
    severity: str
    service_id: str
    refund_requested: bool
    tags: tuple[str, ...]
    summary: str
    runbook_id: str
    rationale: str
    confidence: float
    tool_calls: tuple[ToolCall, ...] = ()
    fast_runbook_id: str | None = None
    fault_stage: Stage | None = None
    fault_sequence: tuple[str, ...] = ()
    exec_summary: str = "Completed runbook execution."
    subtasks: tuple[Mapping[str, JsonValue], ...] = ()


@dataclass(frozen=True)
class DryRunEstimate:
    scenario_count: int
    baseline_calls: int
    baseline_usd: float
    max_retry_calls: int
    max_retry_usd: float


def load_stub_specs(path: Path = DEFAULT_STUB_FIXTURES_PATH) -> Mapping[str, StubSpec]:
    """Load offline stub specifications and fault sequences from JSON fixture data."""
    resolved = path if path.is_absolute() or path.exists() else REPO_ROOT / path
    raw = cast(dict[str, dict[str, object]], json.loads(resolved.read_text(encoding="utf-8")))
    specs: dict[str, StubSpec] = {}
    for sid, item in raw.items():
        raw_tools = cast(list[dict[str, object]], item.get("tool_calls", []))
        tools = tuple(
            ToolCall(
                name=str(tc["name"]),
                arguments=cast(dict[str, JsonValue], tc.get("arguments", {})),
            )
            for tc in raw_tools
        )
        raw_stage = item.get("fault_stage")
        specs[sid] = StubSpec(
            severity=str(item["severity"]),
            service_id=str(item["service_id"]),
            refund_requested=bool(item["refund_requested"]),
            tags=tuple(str(t) for t in cast(list[object], item["tags"])),
            summary=str(item["summary"]),
            runbook_id=str(item["runbook_id"]),
            rationale=str(item["rationale"]),
            confidence=float(cast(float | int, item["confidence"])),
            tool_calls=tools,
            fast_runbook_id=str(item["fast_runbook_id"]) if item.get("fast_runbook_id") else None,
            fault_stage=Stage(str(raw_stage)) if raw_stage else None,
            fault_sequence=tuple(
                str(f) for f in cast(list[object], item.get("fault_sequence", []))
            ),
            exec_summary=str(item.get("exec_summary", "Completed runbook execution.")),
            subtasks=tuple(
                MappingProxyType(cast(dict[str, JsonValue], st))
                for st in cast(list[object], item.get("subtasks", []))
            ),
        )
    return MappingProxyType(specs)


def load_pricing(path: Path | None) -> Mapping[str, ModelPricing]:
    """Return DEFAULT_PRICING optionally merged with a JSON pricing file."""
    merged = dict(DEFAULT_PRICING)
    if path is not None:
        raw = cast(dict[str, dict[str, object]], json.loads(path.read_text(encoding="utf-8")))
        for model_id, entry in raw.items():
            merged[model_id] = ModelPricing.model_validate(entry)
    return MappingProxyType(merged)


class DeterministicFaultInjector:
    """Injects scripted faults for fault-flagged Scenarios with honest synthetic provenance."""

    def __init__(self, inner: ProviderClient, stub_specs: Mapping[str, StubSpec]) -> None:
        self._inner = inner
        self._specs = stub_specs
        self._attempts: dict[tuple[str, Stage, Tier, bool], int] = {}
        self.last_provenance: str | None = None

    def invoke(self, request: StageRequest) -> ProviderResponse:
        spec = self._specs.get(request.scenario_id)
        if spec is not None and spec.fault_stage is request.stage and spec.fault_sequence:
            quarantined = "quarantined_ticket" in request.payload
            key = (request.scenario_id, request.stage, request.tier, quarantined)
            idx = self._attempts.get(key, 0)
            self._attempts[key] = idx + 1
            if idx < len(spec.fault_sequence):
                self.last_provenance = "synthetic-fault"
                fault_kind = spec.fault_sequence[idx]
                if fault_kind == "http_429":
                    raise ProviderRateLimitError(
                        f"Transient 429 on {request.scenario_id}/{request.stage.value}",
                        latency_ms=18.0,
                    )
                if fault_kind == "malformed_json":
                    raise ProviderMalformedJsonError(
                        f"Truncated JSON on {request.scenario_id}/{request.stage.value}",
                        raw_text='{"severity": "low"',
                        latency_ms=22.0,
                    )
                if fault_kind == "invalid_schema":
                    return ProviderResponse(
                        output={"runbook_id": ""},
                        input_tokens=60,
                        output_tokens=14,
                        latency_ms=35.0,
                        estimated_cost_usd=0.0,
                    )
        self.last_provenance = None
        return self._inner.invoke(request)


class OfflineStubProvider:
    """100% offline deterministic provider backed by data/fixtures/offline_stub_responses.json."""

    def __init__(
        self,
        pricing: Mapping[str, ModelPricing],
        stub_specs: Mapping[str, StubSpec],
    ) -> None:
        self._pricing = pricing
        self._specs = stub_specs

    def _cost(self, model_id: str, in_tok: int, out_tok: int) -> float:
        return self._pricing[model_id].estimate_cost_usd(in_tok, out_tok)

    def invoke(self, request: StageRequest) -> ProviderResponse:
        spec = self._specs[request.scenario_id]
        if request.stage is Stage.TRIAGE:
            in_tok, out_tok, lat = 120, 38, 72.0
            return ProviderResponse(
                output={
                    "severity": spec.severity,
                    "service_id": spec.service_id,
                    "refund_requested": spec.refund_requested,
                    "tags": list(spec.tags),
                    "summary": spec.summary,
                },
                input_tokens=in_tok,
                output_tokens=out_tok,
                latency_ms=lat,
                estimated_cost_usd=self._cost(request.model_id, in_tok, out_tok),
            )
        if request.stage is Stage.PLAN:
            is_bal = request.tier is Tier.BALANCED
            in_tok, out_tok, lat = (170, 54, 142.0) if is_bal else (145, 44, 84.0)
            runbook = (
                spec.runbook_id
                if (is_bal or spec.fast_runbook_id is None)
                else spec.fast_runbook_id
            )
            plan_out: dict[str, JsonValue] = {
                "runbook_id": runbook,
                "rationale": spec.rationale,
                "confidence": spec.confidence,
                "proposed_tool_calls": [
                    {"name": tc.name, "arguments": dict(tc.arguments)} for tc in spec.tool_calls
                ],
            }
            if spec.subtasks:
                plan_out["subtasks"] = [dict(st) for st in spec.subtasks]
            return ProviderResponse(
                output=plan_out,
                input_tokens=in_tok,
                output_tokens=out_tok,
                latency_ms=lat,
                estimated_cost_usd=self._cost(request.model_id, in_tok, out_tok),
                tool_calls=spec.tool_calls,
            )
        if request.stage is Stage.EXECUTE:
            if "subtask_id" in request.payload:
                sub_id = str(request.payload["subtask_id"])
                in_tok, out_tok = 95, 24
                lat = 52.0 if request.tier is Tier.FAST else 82.0
                return ProviderResponse(
                    output={"summary": f"[{sub_id}] {spec.exec_summary}", "resolved": True},
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    latency_ms=lat,
                    estimated_cost_usd=self._cost(request.model_id, in_tok, out_tok),
                )
            is_bal = request.tier is Tier.BALANCED
            in_tok, out_tok, lat = (130, 34, 112.0) if is_bal else (105, 28, 68.0)
            return ProviderResponse(
                output={"summary": spec.exec_summary, "resolved": True},
                input_tokens=in_tok,
                output_tokens=out_tok,
                latency_ms=lat,
                estimated_cost_usd=self._cost(request.model_id, in_tok, out_tok),
            )
        is_frontier = request.tier is Tier.FRONTIER
        in_tok, out_tok, lat = (220, 56, 285.0) if is_frontier else (175, 44, 150.0)
        tier_note = "frontier" if is_frontier else "balanced"
        return ProviderResponse(
            output={
                "verified": True,
                "cited_runbook_id": spec.runbook_id,
                "policy_verdicts_consistent": True,
                "notes": f"Audit verified on {tier_note} Tier for {request.scenario_id}.",
            },
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=lat,
            estimated_cost_usd=self._cost(request.model_id, in_tok, out_tok),
        )


def estimate_dry_run(
    *,
    scenarios: Sequence[Scenario],
    tier_models: TierModelMap,
    pricing: Mapping[str, ModelPricing],
    stub_specs: Mapping[str, StubSpec],
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    profiles: Sequence[AblationProfile] = RECORDING_PROFILES,
    scenario_contexts: Mapping[str, ScenarioContext] | None = None,
) -> DryRunEstimate:
    """Run the real Harness with a counting provider to compute baseline and max-retry estimates."""
    baseline_calls = 0
    baseline_usd = 0.0
    max_retry_calls = 0
    max_retry_usd = 0.0
    stub = OfflineStubProvider(pricing, stub_specs)
    seen_ok: dict[_EntryKey, ProviderResponse] = {}

    class _CountingProvider:
        def invoke(self, request: StageRequest) -> ProviderResponse:
            nonlocal baseline_calls, baseline_usd, max_retry_calls, max_retry_usd
            key: _EntryKey = (
                request.scenario_id,
                request.stage,
                request.tier,
                request.model_id,
                compute_payload_hash(request.payload),
                cassette_entry_profile(request),
            )
            if key in seen_ok:
                return seen_ok[key]
            call_worst = estimate_worst_case_cost_usd(
                request=request, pricing=pricing, max_output_tokens=max_output_tokens
            )
            attempts_max = 1 + STAGE_MAX_RETRIES[request.stage]
            baseline_calls += 1
            baseline_usd = round(baseline_usd + call_worst, 10)
            max_retry_calls += attempts_max
            max_retry_usd = round(max_retry_usd + (call_worst * attempts_max), 10)
            resp = stub.invoke(request)
            seen_ok[key] = resp
            return resp

    harness = Harness(
        provider=DeterministicFaultInjector(_CountingProvider(), stub_specs),
        tier_models=tier_models,
    )
    ctxs = scenario_contexts or {}
    for profile in profiles:
        for scenario in scenarios:
            harness.run(scenario, profile=profile, context=ctxs.get(scenario.scenario_id))

    return DryRunEstimate(
        scenario_count=len(scenarios),
        baseline_calls=baseline_calls,
        baseline_usd=round(baseline_usd, 4),
        max_retry_calls=max_retry_calls,
        max_retry_usd=round(max_retry_usd, 4),
    )


type _EntryKey = tuple[str, Stage, Tier, str, str, str | None]
type _EntrySeqItem = ProviderResponse | CassetteFault
type _RecordedStatus = Literal["missing", "succeeded", "failed"]

_STAGE_OUTPUT_MODELS: Mapping[Stage, type[BaseModel]] = MappingProxyType(
    {
        Stage.TRIAGE: TriageOutput,
        Stage.PLAN: PlanOutput,
        Stage.EXECUTE: ExecuteProviderOutput,
        Stage.VERIFY: VerifyProviderOutput,
    }
)


def _is_valid_stage_response(stage: Stage, response: ProviderResponse) -> bool:
    try:
        _STAGE_OUTPUT_MODELS[stage].model_validate(response.output)
    except ValidationError:
        return False
    return True


def _probe_recorded_run(
    existing: Cassette | None,
    scenario: Scenario,
    profile: AblationProfile,
    tier_models: TierModelMap,
    context: ScenarioContext | None = None,
) -> tuple[_RecordedStatus, frozenset[_EntryKey]]:
    if existing is None:
        return "missing", frozenset()
    replay = CassetteReplayClient(existing)
    profiled_keys: frozenset[_EntryKey] = frozenset(
        (
            e.scenario_id,
            e.stage,
            e.tier,
            e.model_id,
            e.payload_hash or "",
            e.profile,
        )
        for e in existing.entries
        if e.profile is not None
    )
    consumed: set[_EntryKey] = set()

    class _TrackingReplay:
        def invoke(self, request: StageRequest) -> ProviderResponse:
            prof = cassette_entry_profile(request)
            key: _EntryKey = (
                request.scenario_id,
                request.stage,
                request.tier,
                request.model_id,
                compute_payload_hash(request.payload),
                prof,
            )
            if prof is not None and key not in profiled_keys:
                raise CassetteMissError(
                    f"Resume probe requires exact profiled entry for {request.scenario_id!r}/{prof}"
                )
            consumed.add(key)
            return replay.invoke(request)

    try:
        result = Harness(provider=_TrackingReplay(), tier_models=tier_models).run(
            scenario, profile=profile, context=context
        )
    except CassetteReplayError:
        return "missing", frozenset()
    return ("succeeded" if result.succeeded else "failed"), frozenset(consumed)


def _validate_resume_ledger(existing: Cassette, *, expected_source: str, path: Path) -> None:
    if existing.source != expected_source:
        raise ValueError(
            f"Cannot --resume: existing ledger {path} has source={existing.source!r}, "
            f"expected {expected_source!r}. Use a separate --output path."
        )
    allowed_provenances = {expected_source, "synthetic-fault"}
    for entry in existing.entries:
        if entry.provenance not in allowed_provenances:
            raise ValueError(
                f"Cannot --resume: existing ledger {path} contains entry with "
                f"provenance={entry.provenance!r} (allowed: {sorted(allowed_provenances)})."
            )


def record_ledger(
    *,
    scenarios: Sequence[Scenario],
    provider: ProviderClient,
    tier_models: TierModelMap,
    cassette_id: str,
    source: str,
    output_path: Path,
    stub_specs: Mapping[str, StubSpec],
    active_secrets: Sequence[str] = (),
    profiles: Sequence[AblationProfile] = RECORDING_PROFILES,
    scenario_contexts: Mapping[str, ScenarioContext] | None = None,
    resume: bool = False,
    retry_failed: bool = False,
) -> tuple[int, Path]:
    """Record profiles with atomic per-Scenario checkpoints, strict --resume, and --retry-failed."""
    if retry_failed and not resume:
        raise ValueError("retry_failed=True requires resume=True")
    existing: Cassette | None = None
    if resume and output_path.is_file():
        existing = load_cassette(output_path)
        _validate_resume_ledger(existing, expected_source=source, path=output_path)

    wrapped = DeterministicFaultInjector(provider, stub_specs)
    recorder = CassetteRecorder(
        provider=wrapped,
        cassette_id=cassette_id,
        source=source,
        active_secrets=active_secrets,
        initial_entries=existing.entries if existing is not None else (),
    )
    reusable: dict[_EntryKey, tuple[_EntrySeqItem, ...]] = {}
    if existing is not None:
        preload: dict[_EntryKey, list[_EntrySeqItem]] = {}
        for e in existing.entries:
            ek: _EntryKey = (
                e.scenario_id,
                e.stage,
                e.tier,
                e.model_id,
                e.payload_hash or "",
                e.profile,
            )
            if ek in reusable:
                continue
            item: _EntrySeqItem | None = e.response if e.response is not None else e.fault
            if item is None:
                continue
            seq = preload.setdefault(ek, [])
            seq.append(item)
            if isinstance(item, ProviderResponse) and _is_valid_stage_response(e.stage, item):
                reusable[ek] = tuple(seq)

    run_cursors: dict[_EntryKey, int] = {}
    pending_seqs: dict[_EntryKey, list[_EntrySeqItem]] = {}

    class _ReusingRecorder:
        def invoke(self, request: StageRequest) -> ProviderResponse:
            key: _EntryKey = (
                request.scenario_id,
                request.stage,
                request.tier,
                request.model_id,
                compute_payload_hash(request.payload),
                cassette_entry_profile(request),
            )
            if key in reusable:
                seq = reusable[key]
                idx = run_cursors.get(key, 0)
                if idx < len(seq):
                    run_cursors[key] = idx + 1
                    cached = seq[idx]
                    if isinstance(cached, CassetteFault):
                        if cached.kind is FaultKind.HTTP_429:
                            raise ProviderRateLimitError(
                                cached.message, latency_ms=cached.latency_ms
                            )
                        retry = True if cached.retryable is None else cached.retryable
                        raise ProviderMalformedJsonError(
                            cached.message,
                            raw_text=cached.raw_text,
                            latency_ms=cached.latency_ms,
                            retryable=retry,
                        )
                    return cached
            try:
                resp = recorder.invoke(request)
            except (ProviderRateLimitError, ProviderMalformedJsonError) as exc:
                is_429 = isinstance(exc, ProviderRateLimitError)
                kind = FaultKind.HTTP_429 if is_429 else FaultKind.MALFORMED_JSON
                raw_text = "" if is_429 else exc.raw_text
                no_retry = (not is_429) and (exc.retryable is False)
                pending_seqs.setdefault(key, []).append(
                    CassetteFault(
                        kind=kind,
                        message=str(exc) or kind.value,
                        raw_text=raw_text,
                        latency_ms=exc.latency_ms,
                        retryable=False if no_retry else None,
                    )
                )
                raise
            seq_live = pending_seqs.setdefault(key, [])
            seq_live.append(resp)
            if _is_valid_stage_response(request.stage, resp):
                reusable[key] = tuple(seq_live)
                run_cursors[key] = len(seq_live)
            return resp

    harness = Harness(provider=_ReusingRecorder(), tier_models=tier_models)
    ctxs = scenario_contexts or {}
    skipped_ok, skipped_failed = 0, 0
    probed: dict[tuple[AblationProfile, str], tuple[_RecordedStatus, frozenset[_EntryKey]]] = {
        (profile, scenario.scenario_id): _probe_recorded_run(
            existing, scenario, profile, tier_models, ctxs.get(scenario.scenario_id)
        )
        for profile in profiles
        for scenario in scenarios
    }
    succeeded_keys: set[_EntryKey] = {
        k for st, ks in probed.values() if st == "succeeded" for k in ks
    }
    for profile in profiles:
        for scenario in scenarios:
            ctx = ctxs.get(scenario.scenario_id)
            status, consumed_keys = probed[(profile, scenario.scenario_id)]
            if status == "succeeded":
                skipped_ok += 1
                continue
            if status == "failed":
                if not retry_failed:
                    skipped_failed += 1
                    continue
                keys_to_drop = consumed_keys - succeeded_keys
                recorder.drop_entries(
                    lambda e, keys=keys_to_drop: (
                        (
                            e.scenario_id,
                            e.stage,
                            e.tier,
                            e.model_id,
                            e.payload_hash or "",
                            e.profile,
                        )
                        in keys
                    )
                )
                for dk in keys_to_drop:
                    reusable.pop(dk, None)
            run_cursors.clear()
            pending_seqs.clear()
            res = harness.run(scenario, profile=profile, context=ctx)
            succeeded_keys.update(k for k in run_cursors if k in reusable)
            if res.succeeded:
                succeeded_keys.update(run_cursors)
            recorder.write_cassette(output_path)
    cassette = recorder.write_cassette(output_path)
    if skipped_ok or skipped_failed:
        print(
            f"Resumed {output_path}: skipped {skipped_ok} succeeded, {skipped_failed} failed "
            "(pass --retry-failed with --resume to replace failed Scenarios)."
        )
    return len(cassette.entries), output_path


def _append_meta_grid_entries(
    *,
    scenarios: Sequence[Scenario],
    pack_metadata: Mapping[str, JsonValue],
    provider: ProviderClient,
    tier_models: TierModelMap,
    output_path: Path,
    cassette_id: str,
    proposer_cassette_out: Path | None,
    pricing: Mapping[str, ModelPricing],
) -> int:
    """Append unique offline-stubbed entries for the bounded Meta-Harness v2 candidate grid."""
    existing = load_cassette(output_path)
    ctxs = extract_scenario_contexts(pack_metadata)
    subs = extract_expected_subtasks(pack_metadata)
    train_scs = tuple(s for s in scenarios if (c := ctxs.get(s.scenario_id)) and c.split == "train")

    base_h = Harness(provider=CassetteReplayClient(existing), tier_models=tier_models)
    train_traces: list[TrainTraceSummary] = []
    for sc in train_scs:
        ctx = ctxs.get(sc.scenario_id)
        res = base_h.run(sc, profile=AblationProfile.V5_TASK_GRAPH, context=ctx)
        g = grade_workflow_result(sc, res, context=ctx, expected_subtasks=subs.get(sc.scenario_id))
        train_traces.append(build_train_trace_summary(res, g))

    baseline_cand = HarnessCandidate()
    prop_out = BaselineProposer().propose(
        baseline=baseline_cand, train_traces=train_traces, max_candidates=12
    )

    seen_keys: set[_EntryKey] = {
        (e.scenario_id, e.stage, e.tier, e.model_id, e.payload_hash or "", e.profile)
        for e in existing.entries
    }
    recorder = CassetteRecorder(
        provider=provider,
        cassette_id=cassette_id,
        source="offline-stubbed",
        initial_entries=existing.entries,
    )

    class _DedupProvider:
        def invoke(self, request: StageRequest) -> ProviderResponse:
            key: _EntryKey = (
                request.scenario_id,
                request.stage,
                request.tier,
                request.model_id,
                compute_payload_hash(request.payload),
                cassette_entry_profile(request),
            )
            if key in seen_keys:
                return provider.invoke(request)
            seen_keys.add(key)
            return recorder.invoke(request)

    for proposal in prop_out.proposals:
        h = Harness(
            provider=_DedupProvider(), tier_models=tier_models, candidate=proposal.candidate
        )
        for sc in scenarios:
            h.run(sc, profile=AblationProfile.V6_META_TUNED, context=ctxs.get(sc.scenario_id))

    final_ledger = recorder.write_cassette(output_path)

    if proposer_cassette_out is not None:
        req = proposer_stage_request(
            baseline=baseline_cand,
            train_traces=train_traces,
            tier_models=tier_models,
            max_candidates=8,
        )
        proposals_payload: list[JsonValue] = [
            {
                "rationale": p.rationale,
                "candidate": cast(JsonValue, p.candidate.model_dump(mode="json")),
            }
            for p in prop_out.proposals[:8]
        ]
        in_tok, out_tok = 480, 260
        cost = pricing[req.model_id].estimate_cost_usd(in_tok, out_tok)

        class _StaticProposerProvider:
            def invoke(self, request: StageRequest) -> ProviderResponse:
                _ = request
                return ProviderResponse(
                    output={"proposals": proposals_payload},
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    latency_ms=165.0,
                    estimated_cost_usd=cost,
                )

        p_rec = CassetteRecorder(
            provider=_StaticProposerProvider(),
            cassette_id="meta-proposer-v2",
            source="offline-stubbed",
        )
        p_rec.invoke(req)
        p_rec.write_cassette(proposer_cassette_out)

    return len(final_ledger.entries)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Offline cost and call-count estimate via real Harness (zero network, zero API key).",
    )
    mode.add_argument(
        "--offline-stub",
        action="store_true",
        help="Generate deterministic offline-stubbed Cassette via real sanitizing recorder.",
    )
    mode.add_argument(
        "--live",
        action="store_true",
        help="Record live Gemini API responses using local GEMINI_API_KEY (<= $10 cap).",
    )
    parser.add_argument("--scenarios", type=Path, default=DEFAULT_SCENARIOS_PATH)
    parser.add_argument("--fixtures", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--cassette-id", default=None)
    parser.add_argument("--fast-model", default=DEFAULT_TIER_MODELS.fast)
    parser.add_argument("--balanced-model", default=DEFAULT_TIER_MODELS.balanced)
    parser.add_argument("--frontier-model", default=DEFAULT_TIER_MODELS.frontier)
    parser.add_argument("--pricing-file", type=Path, default=None)
    parser.add_argument("--spend-cap", type=float, default=MAX_RECORDING_SPEND_CAP_USD)
    parser.add_argument("--max-output-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS)
    parser.add_argument("--min-interval", type=float, default=0.0)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional positive cap on number of Scenarios to process (e.g., --limit 1 canary).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from a checkpointed Cassette matching the active source.",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="With --resume, atomically replace previously recorded failed Scenarios.",
    )
    parser.add_argument(
        "--include-meta-grid",
        action="store_true",
        help="With --offline-stub on v2, also record unique entries for the Meta-Harness grid.",
    )
    parser.add_argument(
        "--proposer-cassette-out",
        type=Path,
        default=None,
        help="With --offline-stub on v2, write a sanitized offline-stubbed meta proposer Cassette.",
    )
    return parser


def _resolve_pack_defaults(
    *,
    pack_id: str,
    fixtures: Path | None,
    output: Path | None,
    cassette_id: str | None,
) -> tuple[Path, Path, str]:
    is_v2 = pack_id == "runbook-triage-v2"
    resolved_fixtures = (
        fixtures
        if fixtures is not None
        else (V2_STUB_FIXTURES_PATH if is_v2 else DEFAULT_STUB_FIXTURES_PATH)
    )
    resolved_output = (
        output if output is not None else (V2_CASSETTE_PATH if is_v2 else DEFAULT_CASSETTE_PATH)
    )
    resolved_cassette_id = cassette_id if cassette_id is not None else pack_id
    return resolved_fixtures, resolved_output, resolved_cassette_id


def _default_live_output_path(output_path: Path, explicit_output: Path | None) -> Path:
    if explicit_output is not None:
        return explicit_output
    return output_path.with_name(f"{output_path.stem}_live{output_path.suffix}")


def format_live_record_command(
    *,
    scenarios_path: Path,
    output_path: Path,
    cassette_id: str,
    spend_cap: float,
    tier_models: TierModelMap,
    pricing_file: Path | None = None,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    min_interval: float = 0.0,
    limit: int | None = None,
) -> str:
    """Build the copy-pasteable local personal-key --live recording command under <= $10."""
    parts = [
        'GEMINI_API_KEY="<your-personal-key>" uv run --frozen python scripts/record_cassettes.py',
        "--live",
        f"--scenarios {shlex.quote(scenarios_path.as_posix())}",
        f"--output {shlex.quote(output_path.as_posix())}",
        f"--cassette-id {shlex.quote(cassette_id)}",
        f"--spend-cap {spend_cap:.2f}",
    ]
    if tier_models.fast != DEFAULT_TIER_MODELS.fast:
        parts.append(f"--fast-model {shlex.quote(tier_models.fast)}")
    if tier_models.balanced != DEFAULT_TIER_MODELS.balanced:
        parts.append(f"--balanced-model {shlex.quote(tier_models.balanced)}")
    if tier_models.frontier != DEFAULT_TIER_MODELS.frontier:
        parts.append(f"--frontier-model {shlex.quote(tier_models.frontier)}")
    if pricing_file is not None:
        parts.append(f"--pricing-file {shlex.quote(pricing_file.as_posix())}")
    if max_output_tokens != DEFAULT_MAX_OUTPUT_TOKENS:
        parts.append(f"--max-output-tokens {max_output_tokens}")
    if min_interval > 0.0:
        parts.append(f"--min-interval {min_interval:g}")
    if limit is not None:
        parts.append(f"--limit {limit}")
    return " ".join(parts)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if (
        not math.isfinite(args.spend_cap)
        or args.spend_cap <= 0.0
        or args.spend_cap > MAX_RECORDING_SPEND_CAP_USD
    ):
        print(
            f"Error: --spend-cap must be in (0, {MAX_RECORDING_SPEND_CAP_USD}], "
            f"got {args.spend_cap}",
            file=sys.stderr,
        )
        return 2
    if args.limit is not None and args.limit <= 0:
        print(f"Error: --limit must be a positive integer, got {args.limit}", file=sys.stderr)
        return 2
    if args.retry_failed and not args.resume:
        print("Error: --retry-failed requires --resume.", file=sys.stderr)
        return 2

    pack = load_scenario_pack(args.scenarios)
    fixtures_path, output_path, cassette_id = _resolve_pack_defaults(
        pack_id=pack.pack_id,
        fixtures=args.fixtures,
        output=args.output,
        cassette_id=args.cassette_id,
    )
    scenarios = pack.scenarios[: args.limit] if args.limit is not None else pack.scenarios
    scenario_contexts = extract_scenario_contexts(pack.metadata)
    profiles = V2_RECORDING_PROFILES if pack.pack_id == "runbook-triage-v2" else RECORDING_PROFILES
    stub_specs = load_stub_specs(fixtures_path)
    tier_models = TierModelMap(
        fast=args.fast_model,
        balanced=args.balanced_model,
        frontier=args.frontier_model,
    )
    pricing = load_pricing(args.pricing_file)

    if args.dry_run:
        est = estimate_dry_run(
            scenarios=scenarios,
            tier_models=tier_models,
            pricing=pricing,
            stub_specs=stub_specs,
            max_output_tokens=args.max_output_tokens,
            profiles=profiles,
            scenario_contexts=scenario_contexts,
        )
        live_output_path = _default_live_output_path(output_path, args.output)
        live_cmd = format_live_record_command(
            scenarios_path=args.scenarios,
            output_path=live_output_path,
            cassette_id=cassette_id,
            spend_cap=args.spend_cap,
            tier_models=tier_models,
            pricing_file=args.pricing_file,
            max_output_tokens=args.max_output_tokens,
            min_interval=args.min_interval,
            limit=args.limit,
        )
        print(f"Scenario pack:        {pack.pack_id} ({est.scenario_count} Scenarios)")
        print(
            f"Baseline (0 retries): {est.baseline_calls} Stage calls, ${est.baseline_usd:.4f} USD"
        )
        print(
            f"Max-retry worst-case: {est.max_retry_calls} Stage calls, "
            f"${est.max_retry_usd:.4f} USD (hard cap: ${args.spend_cap:.2f} USD)"
        )
        print(
            f"Tier models:          fast={tier_models.fast}, "
            f"balanced={tier_models.balanced}, frontier={tier_models.frontier}"
        )
        print(f"Target ledger:        {output_path}")
        print(f"Live record command:  {live_cmd}")
        if est.baseline_usd > args.spend_cap:
            print("Error: baseline worst-case spend exceeds --spend-cap.", file=sys.stderr)
            return 1
        if est.max_retry_usd > args.spend_cap:
            print(
                "Note: max-retry theoretical worst-case exceeds --spend-cap; "
                "GoogleGenAIClient enforces the hard --spend-cap before every live call.",
                file=sys.stderr,
            )
        return 0

    if args.offline_stub:
        try:
            count, out_path = record_ledger(
                scenarios=scenarios,
                provider=OfflineStubProvider(pricing, stub_specs),
                tier_models=tier_models,
                cassette_id=cassette_id,
                source="offline-stubbed",
                output_path=output_path,
                stub_specs=stub_specs,
                profiles=profiles,
                scenario_contexts=scenario_contexts,
                resume=args.resume,
                retry_failed=args.retry_failed,
            )
        except ValueError as exc:
            print(f"Resume error: {exc}", file=sys.stderr)
            return 1
        if args.include_meta_grid and pack.pack_id == "runbook-triage-v2":
            count = _append_meta_grid_entries(
                scenarios=scenarios,
                pack_metadata=pack.metadata,
                provider=OfflineStubProvider(pricing, stub_specs),
                tier_models=tier_models,
                output_path=out_path,
                cassette_id=cassette_id,
                proposer_cassette_out=args.proposer_cassette_out,
                pricing=pricing,
            )
        print(f"Recorded {count} sanitized offline-stubbed entries -> {out_path}")
        return 0

    try:
        api_key, _base_url = validate_personal_api_env(os.environ)
        client = GoogleGenAIClient(
            pricing=pricing,
            spend_cap_usd=args.spend_cap,
            max_output_tokens=args.max_output_tokens,
            min_interval_seconds=args.min_interval,
            env=os.environ,
        )
        count, out_path = record_ledger(
            scenarios=scenarios,
            provider=client,
            tier_models=tier_models,
            cassette_id=cassette_id,
            source="live-gemini-api",
            output_path=output_path,
            stub_specs=stub_specs,
            active_secrets=(api_key,),
            profiles=profiles,
            scenario_contexts=scenario_contexts,
            resume=args.resume,
            retry_failed=args.retry_failed,
        )
    except (GenAIConfigError, ValueError) as exc:
        print(f"Configuration/resume error: {exc}", file=sys.stderr)
        return 1

    print(
        f"Recorded {count} sanitized live-gemini-api entries -> {out_path} "
        f"(actual spend: ${client.spent_usd:.4f} / ${client.spend_cap_usd:.2f} USD)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
