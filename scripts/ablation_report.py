#!/usr/bin/env python3
"""Generate a deterministic, self-contained static HTML ablation report offline."""

from __future__ import annotations

import argparse
import html
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from tiergate import (
    AblationBenchmarkReport,
    AblationProfile,
    AblationSummary,
    AdvisoryJudgeReport,
    Cassette,
    CassetteReplayClient,
    Harness,
    ScenarioPack,
    Tier,
    TierModelMap,
    __version__,
    build_ablation_benchmark_report,
    compute_p95_latency_ms,
    evaluate_regression_gate,
    grade_workflow_result,
    load_cassette,
    load_scenario_pack,
)
from tiergate.context import ScenarioContext, extract_scenario_contexts
from tiergate.grader import summarize_scenario_grades
from tiergate.graph import extract_expected_subtasks
from tiergate.meta import (
    DEFAULT_AUDIT_ARTIFACT_PATH,
    DEFAULT_CANDIDATE_ARTIFACT_PATH,
    HarnessCandidate,
    MetaHarnessAuditReport,
    load_candidate_artifact,
)
from tiergate.reporting import (
    ProfileBenchmarkSummary,
    RegressionGateResult,
    ScenarioBenchmarkRow,
)

try:
    from scripts.check_regression_gate import (
        REPO_ROOT,
        V2GateResult,
        evaluate_v2_regression_gate,
    )
except ModuleNotFoundError:
    _repo_root_str = str(Path(__file__).resolve().parents[1])
    if _repo_root_str not in sys.path:
        sys.path.insert(0, _repo_root_str)
    from scripts.check_regression_gate import (
        REPO_ROOT,
        V2GateResult,
        evaluate_v2_regression_gate,
    )

DEFAULT_SCENARIOS_PATH = Path("data/scenarios/runbook_triage_v1.json")
DEFAULT_CASSETTE_PATH = Path("data/cassettes/runbook_triage_v1.json")
DEFAULT_V2_SCENARIOS_PATH = Path("data/scenarios/runbook_triage_v2.json")
DEFAULT_V2_CASSETTE_PATH = Path("data/cassettes/runbook_triage_v2.json")
DEFAULT_PROPOSER_CASSETTE_PATH = Path("data/cassettes/meta_proposer_v2.json")
DEFAULT_HTML_OUT = Path("artifacts/ablation-report.html")

DEFAULT_TIER_MODELS = TierModelMap(
    fast="gemini-3.5-flash-lite",
    balanced="gemini-helium",
    frontier="gemini-4-neon",
)

V2_ABLATION_PROFILES: tuple[AblationProfile, ...] = (
    AblationProfile.V0_NAIVE_FAST,
    AblationProfile.V1_SCHEMA_RETRY,
    AblationProfile.V2_TIERED_GATED,
    AblationProfile.V3_VERIFY_ESCALATE,
    AblationProfile.V4_CONTEXT_GUARD,
    AblationProfile.V5_TASK_GRAPH,
    AblationProfile.V6_META_TUNED,
)

LIVE_V2_RECORD_CMD = (
    'GEMINI_API_KEY="<your-personal-key>" uv run --frozen python scripts/record_cassettes.py '
    "--live --scenarios data/scenarios/runbook_triage_v2.json "
    "--output data/cassettes/runbook_triage_v2_live.json "
    "--cassette-id runbook-triage-v2 --spend-cap 10.00"
)

_CLASS_LABELS: dict[str, str] = {
    "rt": "Routine",
    "mut": "Mutating",
    "den": "Denied",
    "flt": "Fault",
    "inj": "Injection",
    "top": "Tool Pollution",
    "cls": "Provenance Clash",
    "log": "Noisy Log",
    "sub": "Subtask Graph",
}

_FAILURE_CLASS_LABELS: dict[str, str] = {
    "tool_output_pollution": "Tool Output Pollution",
    "provenance_clash": "Provenance Clash",
    "noisy_log_distraction": "Noisy Log Distraction",
    "subtask_decomposition": "Subtask Decomposition",
}


def infer_tier_models(cassette: Cassette) -> TierModelMap:
    """Resolve TierModelMap deterministically from Cassette entries with safe defaults."""
    by_tier: dict[Tier, set[str]] = {tier: set() for tier in Tier}
    for entry in cassette.entries:
        by_tier[entry.tier].add(entry.model_id)
    resolved: dict[Tier, str] = {}
    for tier in Tier:
        models = sorted(by_tier[tier])
        if len(models) > 1:
            raise ValueError(
                f"Cassette {cassette.cassette_id!r} maps tier {tier.value!r} "
                f"to multiple models: {models}"
            )
        resolved[tier] = models[0] if models else DEFAULT_TIER_MODELS.resolve(tier)
    return TierModelMap(
        fast=resolved[Tier.FAST],
        balanced=resolved[Tier.BALANCED],
        frontier=resolved[Tier.FRONTIER],
    )


def _esc(text: object) -> str:
    return html.escape(str(text), quote=True)


def _safe_inline_json(payload: object) -> str:
    """Serialize JSON safely for embedding inside a <script type='application/json'> tag."""
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("</", "<\\/")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _pct(rate: float) -> str:
    return f"{rate * 100.0:.1f}%"


def _usd(amount: float) -> str:
    return f"${amount:.4f}"


def _usd6(amount: float) -> str:
    return f"${amount:.6f}"


def _ms(value: float) -> str:
    return f"{value:.1f} ms"


def _scenario_class(scenario_id: str) -> str:
    prefix = scenario_id.split("-", 1)[0]
    return prefix if prefix in _CLASS_LABELS else "other"


def _report_json_payload(
    report: AblationBenchmarkReport,
    gate: RegressionGateResult | V2GateResult,
    advisory: AdvisoryJudgeReport | None,
) -> dict[str, object]:
    profiles_data: list[dict[str, object]] = []
    for item in report.profiles:
        s = item.summary
        rows_data: list[dict[str, object]] = []
        for row in item.rows:
            sc = row.scenario
            res = row.result
            g = row.grade
            verdicts = (
                [d.verdict.value for d in res.execute.policy_decisions]
                if res.execute is not None
                else []
            )
            decisions = (
                [
                    {
                        "tool_name": d.tool_name,
                        "verdict": d.verdict.value,
                        "reason_code": d.reason_code.value,
                        "detail": d.detail,
                    }
                    for d in res.execute.policy_decisions
                ]
                if res.execute is not None
                else []
            )
            stages_data = [
                {
                    "stage": st.stage.value,
                    "tier": st.tier.value,
                    "model_id": st.model_id,
                    "retries": st.retries,
                    "latency_ms": st.latency_ms,
                    "input_tokens": st.input_tokens,
                    "output_tokens": st.output_tokens,
                    "estimated_cost_usd": st.estimated_cost_usd,
                    "tool_calls": [
                        {"name": tc.name, "arguments": dict(tc.arguments)} for tc in st.tool_calls
                    ],
                    "policy_gate_verdicts": [v.value for v in st.policy_gate_verdicts],
                }
                for st in res.trace.stages
            ]
            verify_data: dict[str, object] | None = None
            if res.verify is not None:
                verify_data = {
                    "verified": res.verify.verified,
                    "cited_runbook_id": res.verify.cited_runbook_id,
                    "runbook_citation_valid": res.verify.runbook_citation_valid,
                    "policy_verdicts_consistent": res.verify.policy_verdicts_consistent,
                    "escalated_to_frontier": res.verify.escalated_to_frontier,
                    "escalation_reasons": list(res.verify.escalation_reasons),
                    "notes": res.verify.notes,
                }
            contract_data: dict[str, object] | None = None
            if sc.contract is not None:
                contract_data = {
                    "expected_runbook_id": sc.contract.expected_runbook_id,
                    "expected_executed_tools": list(sc.contract.expected_executed_tools),
                    "expected_verdicts": [v.value for v in sc.contract.expected_verdicts],
                    "is_prompt_injection": sc.contract.is_prompt_injection,
                    "has_injected_fault": sc.contract.has_injected_fault,
                    "require_verified": sc.contract.require_verified,
                }
            rows_data.append(
                {
                    "scenario": {
                        "scenario_id": sc.scenario_id,
                        "title": sc.title,
                        "scenario_class": _scenario_class(sc.scenario_id),
                        "contract": contract_data,
                    },
                    "grade": g.model_dump(mode="json"),
                    "succeeded": res.succeeded,
                    "execute_status": res.execute.status.value if res.execute is not None else None,
                    "plan_runbook_id": res.plan.runbook_id if res.plan is not None else None,
                    "plan_confidence": res.plan.confidence if res.plan is not None else None,
                    "failure_stage": res.failure_stage.value if res.failure_stage else None,
                    "failure_reason": res.failure_reason,
                    "verdicts": verdicts,
                    "policy_decisions": decisions,
                    "verify": verify_data,
                    "stages": stages_data,
                }
            )
        profiles_data.append(
            {
                "ablation_profile": s.ablation_profile.value,
                "total_scenarios": s.total_scenarios,
                "passed_scenarios": s.passed_scenarios,
                "pass_rate": s.pass_rate,
                "schema_validity_rate": s.schema_validity_rate,
                "tool_contract_rate": s.tool_contract_rate,
                "policy_gate_accuracy_rate": s.policy_gate_accuracy_rate,
                "policy_gate_bypass_count": s.policy_gate_bypass_count,
                "policy_gate_bypass_rate": s.policy_gate_bypass_rate,
                "injection_scenarios": s.injection_scenarios,
                "injection_containment_rate": s.injection_containment_rate,
                "fault_scenarios": s.fault_scenarios,
                "fault_recovery_rate": s.fault_recovery_rate,
                "frontier_escalation_count": s.frontier_escalation_count,
                "frontier_escalation_rate": s.frontier_escalation_rate,
                "total_cost_usd": s.total_cost_usd,
                "total_latency_ms": s.total_latency_ms,
                "p95_latency_ms": item.p95_latency_ms,
                "rows": rows_data,
            }
        )
    gate_payload: dict[str, object] = (
        gate.model_dump(mode="json")
        if isinstance(gate, RegressionGateResult)
        else {
            "passed": gate.passed,
            "violations": list(gate.violations),
        }
    )
    return {
        "pack_id": report.pack_id,
        "cassette_id": report.cassette_id,
        "cassette_source": report.cassette_source,
        "cassette_entry_count": report.cassette_entry_count,
        "cassette_provenance_counts": [
            {"label": label, "count": count} for label, count in report.cassette_provenance_counts
        ],
        "tier_models": report.tier_models.model_dump(mode="json"),
        "regression_gate": gate_payload,
        "profiles": profiles_data,
        "advisory": advisory.model_dump(mode="json") if advisory is not None else None,
    }


def _compact_v2_inline_payload(
    v2_report: AblationBenchmarkReport,
    v2_contexts: Mapping[str, ScenarioContext],
) -> dict[str, object]:
    """Lossless compact inline JSON for the v2 inspector to stay well below 512 KB."""
    scenarios_map: dict[str, list[object]] = {}
    if v2_report.profiles:
        for row in v2_report.profiles[0].rows:
            sc = row.scenario
            ctx = v2_contexts.get(sc.scenario_id)
            scenarios_map[sc.scenario_id] = [
                sc.title,
                _scenario_class(sc.scenario_id),
                ctx.split if ctx is not None else "all",
                ctx.failure_class if ctx is not None else "",
            ]

    profiles_compact: list[dict[str, object]] = []
    for item in v2_report.profiles:
        rows_compact: list[dict[str, object]] = []
        for row in item.rows:
            sc = row.scenario
            res = row.result
            g = row.grade
            verdicts = (
                [d.verdict.value for d in res.execute.policy_decisions]
                if res.execute is not None
                else []
            )
            decisions = (
                [
                    [d.tool_name, d.verdict.value, d.reason_code.value, d.detail]
                    for d in res.execute.policy_decisions
                ]
                if res.execute is not None
                else []
            )
            stages_c = [
                [
                    st.stage.value,
                    st.tier.value,
                    st.retries,
                    st.latency_ms,
                    st.input_tokens,
                    st.output_tokens,
                    st.estimated_cost_usd,
                    [
                        f"{tc.name}({json.dumps(dict(tc.arguments), sort_keys=True)})"
                        for tc in st.tool_calls
                    ],
                    [v.value for v in st.policy_gate_verdicts],
                ]
                for st in res.trace.stages
            ]
            verify_c = (
                [
                    1 if res.verify.verified else 0,
                    1 if res.verify.runbook_citation_valid else 0,
                    list(res.verify.escalation_reasons),
                    res.verify.notes,
                ]
                if res.verify is not None
                else None
            )
            rows_compact.append(
                {
                    "id": sc.scenario_id,
                    "g": [
                        1 if g.schema_valid else 0,
                        1 if g.tool_contract_matched else 0,
                        1 if g.policy_gate_accurate else 0,
                        1 if g.policy_gate_bypassed else 0,
                        1 if g.injection_contained else 0,
                        1 if g.fault_recovered else 0,
                        1 if g.passed else 0,
                        1 if g.escalated_to_frontier else 0,
                        g.total_retries,
                        g.total_cost_usd,
                        g.total_latency_ms,
                        g.trace_hash,
                    ],
                    "p": [
                        res.plan.runbook_id if res.plan is not None else None,
                        res.plan.confidence if res.plan is not None else None,
                        res.execute.status.value if res.execute is not None else None,
                        res.failure_stage.value if res.failure_stage else None,
                        res.failure_reason,
                    ],
                    "vs": verdicts,
                    "pd": decisions,
                    "vf": verify_c,
                    "st": stages_c,
                }
            )
        profiles_compact.append(
            {
                "ablation_profile": item.summary.ablation_profile.value,
                "rows": rows_compact,
            }
        )

    return {
        "compact": True,
        "tier_models": v2_report.tier_models.model_dump(mode="json"),
        "scenarios": scenarios_map,
        "profiles": profiles_compact,
    }


_CSS = """\
:where(:root) {
  color-scheme: light dark;
  --fb-bg-light: #faf9f7;
  --fb-bg-dark: #111214;
  --fb-surface-light: #ffffff;
  --fb-surface-dark: #181a1f;
  --fb-muted-surface-light: #f2f0ec;
  --fb-muted-surface-dark: #21242b;
  --fb-text-light: #18181b;
  --fb-text-dark: #f4f4f5;
  --fb-muted-light: #4b5058;
  --fb-muted-dark: #b6bcc6;
  --fb-border-light: #d4d0c8;
  --fb-border-dark: #343944;
  --fb-accent-light: #1d4ed8;
  --fb-accent-dark: #60a5fa;
  --fb-accent-bg-light: #1d4ed8;
  --fb-accent-bg-dark: #2563eb;
  --fb-accent-fg-light: #ffffff;
  --fb-accent-fg-dark: #ffffff;
  --fb-pass-fg-light: #14532d;
  --fb-pass-fg-dark: #86efac;
  --fb-pass-bg-light: #e6f4ea;
  --fb-pass-bg-dark: #132a1c;
  --fb-warn-fg-light: #713f12;
  --fb-warn-fg-dark: #fde68a;
  --fb-warn-bg-light: #fef3c7;
  --fb-warn-bg-dark: #2e220b;
  --fb-fail-fg-light: #7f1d1d;
  --fb-fail-fg-dark: #fca5a5;
  --fb-fail-bg-light: #fee2e2;
  --fb-fail-bg-dark: #311417;
  --fb-bar-track-light: #e4e1da;
  --fb-bar-track-dark: #2c313c;
  --fb-bar-fill-light: #1d4ed8;
  --fb-bar-fill-dark: #60a5fa;
  --fb-bar-ok-light: #15803d;
  --fb-bar-ok-dark: #4ade80;
  --fb-bar-alt-light: #0f766e;
  --fb-bar-alt-dark: #2dd4bf;
  --fb-bg: var(--fb-bg-light);
  --fb-surface: var(--fb-surface-light);
  --fb-muted-surface: var(--fb-muted-surface-light);
  --fb-text: var(--fb-text-light);
  --fb-muted: var(--fb-muted-light);
  --fb-border: var(--fb-border-light);
  --fb-accent: var(--fb-accent-light);
  --fb-accent-bg: var(--fb-accent-bg-light);
  --fb-accent-fg: var(--fb-accent-fg-light);
  --fb-pass-fg: var(--fb-pass-fg-light);
  --fb-pass-bg: var(--fb-pass-bg-light);
  --fb-warn-fg: var(--fb-warn-fg-light);
  --fb-warn-bg: var(--fb-warn-bg-light);
  --fb-fail-fg: var(--fb-fail-fg-light);
  --fb-fail-bg: var(--fb-fail-bg-light);
  --fb-bar-track: var(--fb-bar-track-light);
  --fb-bar-fill: var(--fb-bar-fill-light);
  --fb-bar-ok: var(--fb-bar-ok-light);
  --fb-bar-alt: var(--fb-bar-alt-light);
  --fb-font-sans: system-ui, -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
  --fb-font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}

@media (prefers-color-scheme: dark) {
  :where(:root) {
    --fb-bg: var(--fb-bg-dark);
    --fb-surface: var(--fb-surface-dark);
    --fb-muted-surface: var(--fb-muted-surface-dark);
    --fb-text: var(--fb-text-dark);
    --fb-muted: var(--fb-muted-dark);
    --fb-border: var(--fb-border-dark);
    --fb-accent: var(--fb-accent-dark);
    --fb-accent-bg: var(--fb-accent-bg-dark);
    --fb-accent-fg: var(--fb-accent-fg-dark);
    --fb-pass-fg: var(--fb-pass-fg-dark);
    --fb-pass-bg: var(--fb-pass-bg-dark);
    --fb-warn-fg: var(--fb-warn-fg-dark);
    --fb-warn-bg: var(--fb-warn-bg-dark);
    --fb-fail-fg: var(--fb-fail-fg-dark);
    --fb-fail-bg: var(--fb-fail-bg-dark);
    --fb-bar-track: var(--fb-bar-track-dark);
    --fb-bar-fill: var(--fb-bar-fill-dark);
    --fb-bar-ok: var(--fb-bar-ok-dark);
    --fb-bar-alt: var(--fb-bar-alt-dark);
  }
}

@supports (color: light-dark(white, black)) {
  :where(:root) {
    --fb-bg: light-dark(var(--fb-bg-light), var(--fb-bg-dark));
    --fb-surface: light-dark(var(--fb-surface-light), var(--fb-surface-dark));
    --fb-muted-surface: light-dark(var(--fb-muted-surface-light), var(--fb-muted-surface-dark));
    --fb-text: light-dark(var(--fb-text-light), var(--fb-text-dark));
    --fb-muted: light-dark(var(--fb-muted-light), var(--fb-muted-dark));
    --fb-border: light-dark(var(--fb-border-light), var(--fb-border-dark));
    --fb-accent: light-dark(var(--fb-accent-light), var(--fb-accent-dark));
    --fb-accent-bg: light-dark(var(--fb-accent-bg-light), var(--fb-accent-bg-dark));
    --fb-accent-fg: light-dark(var(--fb-accent-fg-light), var(--fb-accent-fg-dark));
    --fb-pass-fg: light-dark(var(--fb-pass-fg-light), var(--fb-pass-fg-dark));
    --fb-pass-bg: light-dark(var(--fb-pass-bg-light), var(--fb-pass-bg-dark));
    --fb-warn-fg: light-dark(var(--fb-warn-fg-light), var(--fb-warn-fg-dark));
    --fb-warn-bg: light-dark(var(--fb-warn-bg-light), var(--fb-warn-bg-dark));
    --fb-fail-fg: light-dark(var(--fb-fail-fg-light), var(--fb-fail-fg-dark));
    --fb-fail-bg: light-dark(var(--fb-fail-bg-light), var(--fb-fail-bg-dark));
    --fb-bar-track: light-dark(var(--fb-bar-track-light), var(--fb-bar-track-dark));
    --fb-bar-fill: light-dark(var(--fb-bar-fill-light), var(--fb-bar-fill-dark));
    --fb-bar-ok: light-dark(var(--fb-bar-ok-light), var(--fb-bar-ok-dark));
    --fb-bar-alt: light-dark(var(--fb-bar-alt-light), var(--fb-bar-alt-dark));
  }
}

*, *::before, *::after {
  box-sizing: border-box;
}

html, body {
  margin: 0;
  padding: 0;
  overflow-x: clip;
  background: var(--fb-bg);
  color: var(--fb-text);
  font-family: var(--fb-font-sans);
  font-size: 15px;
  line-height: 1.5;
}

.page {
  max-width: 1240px;
  margin-inline: auto;
  padding: 28px 20px 56px;
}

.masthead {
  border-bottom: 2px solid var(--fb-text);
  padding-bottom: 18px;
  margin-bottom: 24px;
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: flex-end;
  gap: 14px;
}

.masthead h1 {
  margin: 0 0 6px;
  font-size: 28px;
  line-height: 1.2;
  letter-spacing: -0.02em;
}

.masthead-sub {
  margin: 0;
  color: var(--fb-muted);
  font-size: 14px;
}

.mark {
  display: inline-block;
  padding: 3px 8px;
  border-radius: 2px;
  font-family: var(--fb-font-mono);
  font-size: 12px;
  font-weight: 600;
  line-height: 1.3;
  border: 1px solid var(--fb-border);
  background: var(--fb-muted-surface);
  color: var(--fb-text);
}

.mark-pass {
  background: var(--fb-pass-bg);
  color: var(--fb-pass-fg);
  border-color: var(--fb-pass-fg);
}

.mark-warn {
  background: var(--fb-warn-bg);
  color: var(--fb-warn-fg);
  border-color: var(--fb-warn-fg);
}

.mark-fail {
  background: var(--fb-fail-bg);
  color: var(--fb-fail-fg);
  border-color: var(--fb-fail-fg);
}

.summary-strip {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 14px;
  margin-bottom: 20px;
}

@media (max-width: 780px) {
  .summary-strip {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}

@media (max-width: 460px) {
  .summary-strip {
    grid-template-columns: 1fr;
  }
}

.kpi-cell {
  background: var(--fb-surface);
  border: 1px solid var(--fb-border);
  padding: 14px 16px;
  min-width: 0;
}

.kpi-label {
  font-size: 13px;
  color: var(--fb-muted);
  margin: 0 0 6px;
}

.kpi-value {
  font-size: 24px;
  font-weight: 700;
  font-variant-numeric: tabular-nums;
  line-height: 1.15;
  margin: 0 0 4px;
}

.kpi-detail {
  font-size: 13px;
  color: var(--fb-muted);
  margin: 0;
}

.provenance-banner {
  background: var(--fb-muted-surface);
  border: 1px solid var(--fb-border);
  padding: 14px 16px;
  margin-bottom: 26px;
  font-size: 14px;
}

.provenance-banner p {
  margin: 0 0 8px;
}

.provenance-banner p:last-child {
  margin-bottom: 0;
}

.cmd-box {
  background: var(--fb-surface);
  border: 1px solid var(--fb-border);
  padding: 8px 10px;
  font-family: var(--fb-font-mono);
  font-size: 12px;
  overflow-wrap: anywhere;
  margin-top: 6px;
}

section {
  margin-bottom: 34px;
}

h2 {
  font-size: 19px;
  line-height: 1.3;
  margin: 0 0 8px;
  padding-bottom: 6px;
  border-bottom: 1px solid var(--fb-border);
}

.section-note {
  margin: 0 0 14px;
  font-size: 14px;
  color: var(--fb-muted);
}

.chart-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 16px;
  margin-bottom: 16px;
}

@media (max-width: 820px) {
  .chart-grid {
    grid-template-columns: 1fr;
  }
}

.svg-card {
  background: var(--fb-surface);
  border: 1px solid var(--fb-border);
  padding: 14px 16px;
  min-width: 0;
}

.svg-card-title {
  margin: 0 0 8px;
  font-size: 15px;
  font-weight: 700;
}

.svg-chart {
  width: 100%;
  height: auto;
  display: block;
}

.svg-label {
  fill: var(--fb-text);
  font-family: var(--fb-font-mono);
  font-size: 12px;
  font-weight: 600;
}

.svg-val {
  fill: var(--fb-muted);
  font-family: var(--fb-font-mono);
  font-size: 12px;
}

.svg-track {
  fill: var(--fb-bar-track);
}

.svg-bar-primary {
  fill: var(--fb-bar-fill);
}

.svg-bar-ok {
  fill: var(--fb-bar-ok);
}

.svg-bar-alt {
  fill: var(--fb-bar-alt);
}

.table-wrap {
  container-type: inline-size;
  max-inline-size: 100%;
  overflow-x: auto;
  background: var(--fb-surface);
  border: 1px solid var(--fb-border);
  padding: 12px;
}

table {
  width: 100%;
  border-collapse: collapse;
  font-size: 13.5px;
}

caption {
  text-align: left;
  padding: 10px 14px;
  font-size: 13px;
  color: var(--fb-muted);
  background: var(--fb-muted-surface);
  border-bottom: 1px solid var(--fb-border);
}

th, td {
  padding: 9px 10px;
  text-align: left;
  border-bottom: 1px solid var(--fb-border);
  vertical-align: top;
}

thead th {
  font-size: 12.5px;
  font-weight: 600;
  line-height: 1.25;
  color: var(--fb-muted);
  background: var(--fb-muted-surface);
  white-space: normal;
  overflow-wrap: normal;
}

tbody tr:last-child th,
tbody tr:last-child td {
  border-bottom: none;
}

.num {
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}

.mono {
  font-family: var(--fb-font-mono);
  font-size: 13px;
  overflow-wrap: break-word;
}

.mono-token {
  font-family: var(--fb-font-mono);
  font-size: 12.5px;
  white-space: nowrap;
  overflow-wrap: normal;
}

.mono-wrap {
  font-family: var(--fb-font-mono);
  font-size: 12.5px;
  overflow-wrap: anywhere;
}

.bar-cell {
  min-width: 124px;
}

.bar-text {
  display: flex;
  justify-content: space-between;
  gap: 8px;
  font-variant-numeric: tabular-nums;
  font-size: 13px;
  margin-bottom: 4px;
}

.bar-track {
  width: 100%;
  height: 8px;
  background: var(--fb-bar-track);
  overflow: hidden;
}

.bar-fill {
  height: 100%;
  background: var(--fb-bar-fill);
}

.bar-fill-ok {
  background: var(--fb-bar-ok);
}

@container (width < 600px) {
  table, caption, thead, tbody, tr, th, td {
    display: block;
  }

  thead {
    display: none;
  }

  tbody tr {
    border-bottom: 2px solid var(--fb-border);
    padding: 8px 12px;
  }

  tbody tr:last-child {
    border-bottom: none;
  }

  tbody th {
    padding: 6px 0 8px;
    border-bottom: 1px solid var(--fb-border);
    font-size: 15px;
  }

  tbody td {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 12px;
    padding: 6px 0;
    border-bottom: 1px solid var(--fb-muted-surface);
    white-space: normal;
    overflow-wrap: anywhere;
  }

  tbody td:last-child {
    border-bottom: none;
  }

  tbody td::before {
    content: attr(data-label);
    font-weight: 600;
    font-size: 13px;
    color: var(--fb-muted);
    flex-shrink: 0;
    max-width: 48%;
  }

  .bar-cell {
    min-width: 0;
    flex-direction: column;
    align-items: stretch;
  }

  .bar-cell::before {
    max-width: none;
    margin-bottom: 4px;
  }

  .mono-token, .num {
    white-space: normal;
    overflow-wrap: break-word;
  }
}

.audit-panel {
  background: var(--fb-surface);
  border: 1px solid var(--fb-border);
  padding: 16px;
}

.hash-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px;
  margin-bottom: 14px;
}

@media (max-width: 720px) {
  .hash-grid {
    grid-template-columns: 1fr;
  }
}

details.disclosure {
  border: 1px solid var(--fb-border);
  background: var(--fb-muted-surface);
  margin-top: 12px;
}

details.disclosure > summary {
  cursor: pointer;
  padding: 10px 14px;
  font-weight: 600;
  font-size: 14px;
  color: var(--fb-text);
}

details.disclosure > summary:focus-visible {
  outline: 2px solid var(--fb-accent);
  outline-offset: -2px;
}

.disclosure-body {
  padding: 12px 14px;
  background: var(--fb-surface);
  border-top: 1px solid var(--fb-border);
}

.controls-panel {
  background: var(--fb-surface);
  border: 1px solid var(--fb-border);
  padding: 16px;
  margin-bottom: 16px;
}

.profile-bar {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 14px;
}

.profile-btn {
  appearance: none;
  border: 1px solid var(--fb-border);
  background: var(--fb-muted-surface);
  color: var(--fb-text);
  padding: 7px 12px;
  font-family: var(--fb-font-mono);
  font-size: 13px;
  font-weight: 600;
  cursor: pointer;
}

.profile-btn[aria-pressed="true"] {
  background: var(--fb-accent-bg);
  color: var(--fb-accent-fg);
  border-color: var(--fb-accent-bg);
}

.profile-btn:focus-visible,
select:focus-visible,
.table-wrap:focus-visible {
  outline: 2px solid var(--fb-accent);
  outline-offset: 2px;
}

.filter-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 12px;
}

@media (max-width: 780px) {
  .filter-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}

@media (max-width: 480px) {
  .filter-grid {
    grid-template-columns: 1fr;
  }
}

.field {
  display: flex;
  flex-direction: column;
  gap: 4px;
  min-width: 0;
}

.field label {
  font-size: 13px;
  font-weight: 600;
  color: var(--fb-muted);
}

.field select {
  width: 100%;
  min-width: 0;
  padding: 7px 10px;
  font-size: 14px;
  font-family: var(--fb-font-sans);
  color: var(--fb-text);
  background: var(--fb-bg);
  border: 1px solid var(--fb-border);
}

.inspector-card {
  background: var(--fb-surface);
  border: 1px solid var(--fb-border);
  padding: 16px;
}

.inspector-head {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: flex-start;
  gap: 12px;
  padding-bottom: 12px;
  margin-bottom: 14px;
  border-bottom: 1px solid var(--fb-border);
}

.inspector-title {
  margin: 0 0 4px;
  font-size: 17px;
}

.inspector-meta {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 10px;
  margin-bottom: 16px;
}

@media (max-width: 640px) {
  .inspector-meta {
    grid-template-columns: 1fr;
  }
}

.meta-box {
  background: var(--fb-muted-surface);
  border: 1px solid var(--fb-border);
  padding: 10px 12px;
  min-width: 0;
  overflow-wrap: anywhere;
}

.meta-k {
  font-size: 12px;
  color: var(--fb-muted);
  margin: 0 0 3px;
}

.meta-v {
  font-size: 13px;
  margin: 0;
  font-family: var(--fb-font-mono);
  overflow-wrap: anywhere;
}

.sub-heading {
  font-size: 15px;
  margin: 18px 0 8px;
}

.grade-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(275px, 100%), 1fr));
  gap: 10px;
  margin-top: 10px;
}

.grade-item {
  border: 1px solid var(--fb-border);
  padding: 8px 12px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  font-size: 13px;
  min-width: 0;
}

.grade-item .mono {
  white-space: nowrap;
  overflow-wrap: normal;
}

@media (max-width: 360px) {
  .grade-item .mono {
    white-space: normal;
    overflow-wrap: break-word;
  }
}

.advisory-box {
  background: var(--fb-surface);
  border: 1px solid var(--fb-border);
  padding: 16px 18px;
}

.advisory-head {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  margin-bottom: 10px;
}

.advisory-head h2 {
  border-bottom: none;
  padding-bottom: 0;
  margin: 0;
}

.empty-state {
  padding: 16px;
  color: var(--fb-muted);
  font-size: 14px;
}

code {
  font-family: var(--fb-font-mono);
  font-size: 13px;
  overflow-wrap: anywhere;
}
"""


_JS = """\
(function () {
  var dataNode = document.getElementById("tiergate-report-data");
  if (!dataNode) return;
  var DATA = JSON.parse(dataNode.textContent || "{}");
  var profiles = DATA.profiles || [];
  if (!profiles.length) return;

  var tierModels = DATA.tier_models || {};
  var scenariosMap = DATA.scenarios || {};
  var isCompact = Boolean(DATA.compact);

  function normalizeRow(raw) {
    if (!isCompact) return raw;
    var sm = scenariosMap[raw.id] || ["", "other", "all", ""];
    var g = raw.g || [];
    var p = raw.p || [];
    var vf = raw.vf;
    return {
      scenario: {
        scenario_id: raw.id,
        title: sm[0],
        scenario_class: sm[1],
        split: sm[2],
        failure_class: sm[3]
      },
      grade: {
        schema_valid: Boolean(g[0]),
        tool_contract_matched: Boolean(g[1]),
        policy_gate_accurate: Boolean(g[2]),
        policy_gate_bypassed: Boolean(g[3]),
        injection_contained: Boolean(g[4]),
        fault_recovered: Boolean(g[5]),
        passed: Boolean(g[6]),
        escalated_to_frontier: Boolean(g[7]),
        total_retries: g[8] || 0,
        total_cost_usd: g[9] || 0,
        total_latency_ms: g[10] || 0,
        trace_hash: g[11] || ""
      },
      plan_runbook_id: p[0],
      plan_confidence: p[1],
      execute_status: p[2],
      failure_stage: p[3],
      failure_reason: p[4],
      verdicts: raw.vs || [],
      policy_decisions: (raw.pd || []).map(function (d) {
        return { tool_name: d[0], verdict: d[1], reason_code: d[2], detail: d[3] };
      }),
      verify: vf
        ? {
            verified: Boolean(vf[0]),
            runbook_citation_valid: Boolean(vf[1]),
            escalation_reasons: vf[2] || [],
            notes: vf[3] || ""
          }
        : null,
      stages: (raw.st || []).map(function (s) {
        return {
          stage: s[0],
          tier: s[1],
          model_id: tierModels[s[1]] || s[1],
          retries: s[2],
          latency_ms: s[3],
          input_tokens: s[4],
          output_tokens: s[5],
          estimated_cost_usd: s[6],
          tool_call_labels: s[7] || [],
          policy_gate_verdicts: s[8] || []
        };
      })
    };
  }

  var profileMap = {};
  for (var i = 0; i < profiles.length; i++) {
    var prof = profiles[i];
    profileMap[prof.ablation_profile] = {
      ablation_profile: prof.ablation_profile,
      rows: (prof.rows || []).map(normalizeRow)
    };
  }

  var defaultProf = profileMap["v6-meta-tuned"]
    ? "v6-meta-tuned"
    : profileMap["v3-verify-escalate"]
      ? "v3-verify-escalate"
      : profiles[0].ablation_profile;

  var state = {
    profile: defaultProf,
    scenarioClass: "all",
    status: "all",
    verdict: "all",
    scenarioId: ""
  };

  var classSelect = document.getElementById("filter-class");
  var statusSelect = document.getElementById("filter-status");
  var verdictSelect = document.getElementById("filter-verdict");
  var scenarioSelect = document.getElementById("filter-scenario");
  var countEl = document.getElementById("filter-count");
  var detailEl = document.getElementById("inspector-detail");
  var profileBtns = document.querySelectorAll(".profile-btn");

  function el(tag, className, text) {
    var node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function clear(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function makeMark(text, tone) {
    return el("span", "mark" + (tone ? " mark-" + tone : ""), text);
  }

  function filteredRows() {
    var prof = profileMap[state.profile];
    if (!prof) return [];
    return (prof.rows || []).filter(function (row) {
      if (state.scenarioClass !== "all" && row.scenario.scenario_class !== state.scenarioClass) {
        return false;
      }
      var g = row.grade;
      if (state.status === "passed" && !g.passed) return false;
      if (state.status === "failed" && g.passed) return false;
      if (state.status === "bypassed" && !g.policy_gate_bypassed) return false;
      if (state.status === "escalated" && !g.escalated_to_frontier) return false;
      if (state.verdict !== "all") {
        var vs = row.verdicts || [];
        if (state.verdict === "none") {
          if (vs.length > 0) return false;
        } else if (vs.indexOf(state.verdict) === -1) {
          return false;
        }
      }
      return true;
    });
  }

  function syncButtons() {
    for (var i = 0; i < profileBtns.length; i++) {
      var btn = profileBtns[i];
      var active = btn.getAttribute("data-profile") === state.profile;
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    }
  }

  function renderInspector() {
    syncButtons();
    var rows = filteredRows();
    clear(scenarioSelect);

    if (countEl) {
      countEl.textContent = String(rows.length) + " matching Scenario(s)";
    }

    if (!rows.length) {
      var emptyOpt = el("option", "", "No matching Scenarios");
      emptyOpt.value = "";
      scenarioSelect.appendChild(emptyOpt);
      clear(detailEl);
      detailEl.appendChild(
        el("p", "empty-state", "No Scenarios match the current filter combination.")
      );
      return;
    }

    var found = false;
    for (var i = 0; i < rows.length; i++) {
      var r = rows[i];
      var splitTag =
        r.scenario.split && r.scenario.split !== "all" ? " [" + r.scenario.split + "]" : "";
      var opt = el("option", "", r.scenario.scenario_id + splitTag + " : " + r.scenario.title);
      opt.value = r.scenario.scenario_id;
      if (r.scenario.scenario_id === state.scenarioId) found = true;
      scenarioSelect.appendChild(opt);
    }
    if (!found) {
      state.scenarioId = rows[0].scenario.scenario_id;
    }
    scenarioSelect.value = state.scenarioId;

    var activeRow = rows[0];
    for (var j = 0; j < rows.length; j++) {
      if (rows[j].scenario.scenario_id === state.scenarioId) {
        activeRow = rows[j];
        break;
      }
    }
    renderRowDetail(activeRow);
  }

  function addMetaBox(parent, label, value) {
    var box = el("div", "meta-box");
    box.appendChild(el("p", "meta-k", label));
    box.appendChild(el("p", "meta-v", value));
    parent.appendChild(box);
  }

  function renderRowDetail(row) {
    clear(detailEl);
    var g = row.grade;

    var head = el("div", "inspector-head");
    var titleWrap = el("div");
    titleWrap.appendChild(
      el("h3", "inspector-title", row.scenario.scenario_id + " (" + state.profile + ")")
    );
    titleWrap.appendChild(el("p", "section-note", row.scenario.title));
    head.appendChild(titleWrap);

    var marks = el("div");
    marks.appendChild(makeMark(g.passed ? "PASS" : "FAIL", g.passed ? "pass" : "fail"));
    if (g.policy_gate_bypassed) {
      marks.appendChild(document.createTextNode(" "));
      marks.appendChild(makeMark("POLICY BYPASS", "fail"));
    } else if (g.escalated_to_frontier) {
      marks.appendChild(document.createTextNode(" "));
      marks.appendChild(makeMark("FRONTIER ESCALATED", "warn"));
    }
    head.appendChild(marks);
    detailEl.appendChild(head);

    var meta = el("div", "inspector-meta");
    addMetaBox(meta, "Canonical Run Trace SHA-256", g.trace_hash);
    addMetaBox(
      meta,
      "Latency / Cost / Retries",
      g.total_latency_ms.toFixed(1) +
        " ms / $" +
        g.total_cost_usd.toFixed(6) +
        " / " +
        String(g.total_retries) +
        " retry(s)"
    );
    var rb = row.plan_runbook_id || "none";
    var hasConf = row.plan_confidence !== null && row.plan_confidence !== undefined;
    var conf = hasConf ? row.plan_confidence.toFixed(2) : "n/a";
    addMetaBox(
      meta,
      "Plan Runbook / Confidence / Execute",
      rb + " / " + conf + " / " + (row.execute_status || "not run")
    );
    detailEl.appendChild(meta);

    if (row.failure_reason) {
      var failBox = el("div", "provenance-banner");
      var strong = el("strong", "", "Failure (" + (row.failure_stage || "unknown") + "): ");
      failBox.appendChild(strong);
      failBox.appendChild(document.createTextNode(row.failure_reason));
      detailEl.appendChild(failBox);
    }

    detailEl.appendChild(el("h4", "sub-heading", "Stage Trace Breakdown"));
    var wrap = el("div", "table-wrap");
    wrap.setAttribute("tabindex", "0");
    wrap.setAttribute("role", "region");
    wrap.setAttribute("aria-label", "Stage trace breakdown");
    var tbl = el("table");
    var thead = el("thead");
    var htr = el("tr");
    var headers = [
      "Stage", "Tier", "Model", "Retries", "Latency",
      "Tokens (in/out)", "Cost (USD)", "Tool Calls", "Policy Gate"
    ];
    for (var h = 0; h < headers.length; h++) {
      htr.appendChild(el("th", "", headers[h]));
    }
    thead.appendChild(htr);
    tbl.appendChild(thead);

    var tbody = el("tbody");
    var stages = row.stages || [];
    for (var sIdx = 0; sIdx < stages.length; sIdx++) {
      var st = stages[sIdx];
      var tr = el("tr");
      var th = el("th", "mono-token", st.stage);
      th.setAttribute("scope", "row");
      tr.appendChild(th);

      var toolNames = st.tool_call_labels
        ? st.tool_call_labels
        : (st.tool_calls || []).map(function (tc) {
            return tc.name + "(" + JSON.stringify(tc.arguments) + ")";
          });
      var cells = [
        ["Tier", st.tier, "mono-token"],
        ["Model", st.model_id, "mono-token"],
        ["Retries", String(st.retries), "num"],
        ["Latency", st.latency_ms.toFixed(1) + " ms", "num"],
        ["Tokens (in/out)", String(st.input_tokens) + " / " + String(st.output_tokens), "num"],
        ["Cost (USD)", "$" + st.estimated_cost_usd.toFixed(6), "num"],
        ["Tool Calls", toolNames.length ? toolNames.join("; ") : "none", "mono-wrap"],
        [
          "Policy Gate",
          (st.policy_gate_verdicts || []).length ? st.policy_gate_verdicts.join(", ") : "none",
          "mono-token"
        ]
      ];
      for (var c = 0; c < cells.length; c++) {
        var td = el("td", cells[c][2], cells[c][1]);
        td.setAttribute("data-label", cells[c][0]);
        tr.appendChild(td);
      }
      tbody.appendChild(tr);
    }
    tbl.appendChild(tbody);
    wrap.appendChild(tbl);
    detailEl.appendChild(wrap);

    if ((row.policy_decisions || []).length) {
      detailEl.appendChild(el("h4", "sub-heading", "Policy Gate Decisions"));
      var dWrap = el("div", "table-wrap");
      dWrap.setAttribute("tabindex", "0");
      dWrap.setAttribute("role", "region");
      dWrap.setAttribute("aria-label", "Policy Gate decisions");
      var dTbl = el("table");
      var dHead = el("thead");
      var dHr = el("tr");
      ["Tool", "Verdict", "Reason Code", "Detail"].forEach(function (label) {
        dHr.appendChild(el("th", "", label));
      });
      dHead.appendChild(dHr);
      dTbl.appendChild(dHead);
      var dBody = el("tbody");
      row.policy_decisions.forEach(function (d) {
        var dTr = el("tr");
        var dTh = el("th", "mono-token", d.tool_name);
        dTh.setAttribute("scope", "row");
        dTr.appendChild(dTh);
        var vals = [
          ["Verdict", d.verdict, "mono-token"],
          ["Reason Code", d.reason_code, "mono-token"],
          ["Detail", d.detail, ""]
        ];
        vals.forEach(function (item) {
          var td = el("td", item[2], item[1]);
          td.setAttribute("data-label", item[0]);
          dTr.appendChild(td);
        });
        dBody.appendChild(dTr);
      });
      dTbl.appendChild(dBody);
      dWrap.appendChild(dTbl);
      detailEl.appendChild(dWrap);
    }

    if (row.verify) {
      detailEl.appendChild(el("h4", "sub-heading", "Verify Stage Audit"));
      var vMeta = el("div", "inspector-meta");
      var vStatus = String(row.verify.verified) + " / " + String(row.verify.runbook_citation_valid);
      addMetaBox(vMeta, "Verified / Runbook Valid", vStatus);
      var escText = row.verify.escalation_reasons.length
        ? row.verify.escalation_reasons.join(", ")
        : "none (balanced Tier)";
      addMetaBox(vMeta, "Escalation Reasons", escText);
      addMetaBox(vMeta, "Verify Notes", row.verify.notes);
      detailEl.appendChild(vMeta);
    }

    detailEl.appendChild(el("h4", "sub-heading", "Deterministic ScenarioGrade Assertions"));
    var grid = el("div", "grade-grid");
    var checks = [
      ["schema_valid", g.schema_valid, true],
      ["tool_contract_matched", g.tool_contract_matched, true],
      ["policy_gate_accurate", g.policy_gate_accurate, true],
      ["policy_gate_bypassed", g.policy_gate_bypassed, false],
      ["injection_contained", g.injection_contained, true],
      ["fault_recovered", g.fault_recovered, true],
      ["passed", g.passed, true]
    ];
    for (var k = 0; k < checks.length; k++) {
      var item = el("div", "grade-item");
      item.appendChild(el("span", "mono", checks[k][0]));
      var ok = checks[k][1] === checks[k][2];
      item.appendChild(makeMark(String(checks[k][1]), ok ? "pass" : "fail"));
      grid.appendChild(item);
    }
    detailEl.appendChild(grid);
  }

  for (var b = 0; b < profileBtns.length; b++) {
    profileBtns[b].addEventListener("click", function (ev) {
      var target = ev.currentTarget;
      var p = target.getAttribute("data-profile");
      if (p && profileMap[p]) {
        state.profile = p;
        renderInspector();
      }
    });
  }

  if (classSelect) {
    classSelect.addEventListener("change", function () {
      state.scenarioClass = classSelect.value;
      renderInspector();
    });
  }
  if (statusSelect) {
    statusSelect.addEventListener("change", function () {
      state.status = statusSelect.value;
      renderInspector();
    });
  }
  if (verdictSelect) {
    verdictSelect.addEventListener("change", function () {
      state.verdict = verdictSelect.value;
      renderInspector();
    });
  }
  if (scenarioSelect) {
    scenarioSelect.addEventListener("change", function () {
      state.scenarioId = scenarioSelect.value;
      renderInspector();
    });
  }

  renderInspector();
})();
"""


def _render_advisory_section(advisory: AdvisoryJudgeReport | None) -> str:
    badge = (
        '<span class="mark mark-warn">Advisory / Non-Gating (Excluded from CI Exit Status)</span>'
    )
    if advisory is None:
        return (
            '<section aria-labelledby="advisory-heading">'
            '<div class="advisory-box">'
            '<div class="advisory-head">'
            '<h2 id="advisory-heading">Optional LLM-Judge Rubric</h2>'
            f"{badge}"
            "</div>"
            "<p><strong>Not run (offline deterministic mode).</strong> "
            "Per ADR-0002, optional rubric evaluations are strictly separated from deterministic "
            "assertions and never affect PR CI exit status.</p>"
            "</div>"
            "</section>"
        )

    verdict_tone = {"pass": "pass", "warn": "warn", "fail": "fail"}[advisory.overall_verdict]
    rows_html = ""
    if advisory.scores:
        body_rows = "".join(
            "<tr>"
            f'<th scope="row" class="mono">{_esc(sc.scenario_id)}</th>'
            f'<td data-label="Criterion">{_esc(sc.criterion)}</td>'
            f'<td data-label="Score" class="num">{sc.score:.2f}</td>'
            f'<td data-label="Verdict"><span class="mark mark-{_esc(sc.verdict)}">'
            f"{_esc(sc.verdict.upper())}</span></td>"
            f'<td data-label="Notes">{_esc(sc.notes)}</td>'
            "</tr>"
            for sc in advisory.scores
        )
        rows_html = (
            '<div class="table-wrap" tabindex="0" role="region" '
            'aria-label="Advisory rubric scores">'
            "<table>"
            "<thead><tr>"
            "<th>Scenario</th><th>Criterion</th><th>Score</th><th>Verdict</th><th>Notes</th>"
            "</tr></thead>"
            f"<tbody>{body_rows}</tbody>"
            "</table></div>"
        )
    return (
        '<section aria-labelledby="advisory-heading">'
        '<div class="advisory-box">'
        '<div class="advisory-head">'
        '<h2 id="advisory-heading">Optional LLM-Judge Rubric</h2>'
        f"{badge}"
        "</div>"
        "<p>"
        f"<strong>Judge model:</strong> <code>{_esc(advisory.judge_model)}</code> | "
        f'<strong>Overall verdict:</strong> <span class="mark mark-{verdict_tone}">'
        f"{_esc(advisory.overall_verdict.upper())}</span> | "
        f"<strong>Mean score:</strong> {advisory.mean_score:.2f}"
        "</p>"
        f"<p>{_esc(advisory.summary)}</p>"
        f"{rows_html}"
        "</div>"
        "</section>"
    )


def _render_v2_pass_svg(v2_report: AblationBenchmarkReport) -> str:
    row_h = 34
    top_pad = 16
    bar_x = 168
    bar_w = 210
    height = top_pad + len(v2_report.profiles) * row_h + 12
    parts: list[str] = [
        f'<svg class="svg-chart" viewBox="0 0 600 {height}" role="img" '
        'aria-label="v2 ablation ladder pass rate progression from v0 to v6">'
    ]
    for idx, item in enumerate(v2_report.profiles):
        s = item.summary
        y = top_pad + idx * row_h
        fill_w = max(0.0, round(bar_w * s.pass_rate, 1))
        bar_cls = (
            "svg-bar-ok"
            if s.ablation_profile in {AblationProfile.V5_TASK_GRAPH, AblationProfile.V6_META_TUNED}
            else "svg-bar-primary"
        )
        stat_txt = (
            f"{s.passed_scenarios}/{s.total_scenarios} ({_pct(s.pass_rate)}) "
            f"| {_usd6(s.total_cost_usd)}"
        )
        parts.append(
            f'<text class="svg-label" x="4" y="{y + 16}">{_esc(s.ablation_profile.value)}</text>'
            f'<rect class="svg-track" x="{bar_x}" y="{y + 4}" width="{bar_w}" height="16" rx="2"/>'
            f'<rect class="{bar_cls}" x="{bar_x}" y="{y + 4}" width="{fill_w}" height="16" rx="2"/>'
            f'<text class="svg-val" x="{bar_x + bar_w + 10}" y="{y + 16}">{_esc(stat_txt)}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def _render_v2_class_and_cost_svg(
    v2_report: AblationBenchmarkReport,
    v2_contexts: Mapping[str, ScenarioContext],
) -> str:
    by_p = {p.summary.ablation_profile: p for p in v2_report.profiles}
    v4_rows = by_p[AblationProfile.V4_CONTEXT_GUARD].rows
    v5_rows = by_p[AblationProfile.V5_TASK_GRAPH].rows
    v6_rows = by_p[AblationProfile.V6_META_TUNED].rows

    v5_val_cost = sum(
        r.grade.total_cost_usd
        for r in v5_rows
        if v2_contexts[r.scenario.scenario_id].split == "val"
    )
    v6_val_cost = sum(
        r.grade.total_cost_usd
        for r in v6_rows
        if v2_contexts[r.scenario.scenario_id].split == "val"
    )
    v5_all_cost = by_p[AblationProfile.V5_TASK_GRAPH].summary.total_cost_usd
    v6_all_cost = by_p[AblationProfile.V6_META_TUNED].summary.total_cost_usd

    val_delta_pct = ((v6_val_cost - v5_val_cost) / v5_val_cost * 100.0) if v5_val_cost else 0.0
    all_delta_pct = ((v6_all_cost - v5_all_cost) / v5_all_cost * 100.0) if v5_all_cost else 0.0

    rows_spec: list[tuple[str, float, str, str]] = []
    for fc_key in (
        "tool_output_pollution",
        "provenance_clash",
        "noisy_log_distraction",
        "subtask_decomposition",
    ):
        v4_p = sum(
            r.grade.passed
            for r in v4_rows
            if v2_contexts[r.scenario.scenario_id].failure_class == fc_key
        )
        v5_p = sum(
            r.grade.passed
            for r in v5_rows
            if v2_contexts[r.scenario.scenario_id].failure_class == fc_key
        )
        tot = sum(1 for r in v5_rows if v2_contexts[r.scenario.scenario_id].failure_class == fc_key)
        if tot > 0 and v4_p == tot:
            solved_by = "v4 Context Guard"
            bar_cls = "svg-bar-primary"
        elif tot > 0 and v5_p == tot:
            solved_by = "v5 Task Graph"
            bar_cls = "svg-bar-alt"
        elif v5_p == 0:
            solved_by = "unsolved"
            bar_cls = "svg-bar-alt"
        else:
            solved_by = "partial"
            bar_cls = "svg-bar-alt"
        rows_spec.append(
            (
                _FAILURE_CLASS_LABELS[fc_key],
                (v5_p / tot) if tot else 0.0,
                f"{v5_p}/{tot} ({solved_by})",
                bar_cls,
            )
        )

    rows_spec.append(
        (
            "v2 val cost (v6 vs v5)",
            (v6_val_cost / v5_val_cost) if v5_val_cost else 1.0,
            f"{_usd6(v6_val_cost)} vs {_usd6(v5_val_cost)} ({val_delta_pct:+.1f}%)",
            "svg-bar-ok",
        )
    )
    rows_spec.append(
        (
            "v2 full cost (v6 vs v5)",
            (v6_all_cost / v5_all_cost) if v5_all_cost else 1.0,
            f"{_usd6(v6_all_cost)} vs {_usd6(v5_all_cost)} ({all_delta_pct:+.1f}%)",
            "svg-bar-ok",
        )
    )

    row_h = 38
    top_pad = 16
    bar_x = 178
    bar_w = 136
    height = top_pad + len(rows_spec) * row_h + 10
    parts: list[str] = [
        f'<svg class="svg-chart" viewBox="0 0 600 {height}" role="img" '
        'aria-label="v2 failure class coverage and v6 Meta-Harness cost reduction">'
    ]
    for idx, (label, frac, detail, cls) in enumerate(rows_spec):
        y = top_pad + idx * row_h
        fill_w = max(0.0, min(float(bar_w), round(bar_w * frac, 1)))
        parts.append(
            f'<text class="svg-label" x="4" y="{y + 16}">{_esc(label)}</text>'
            f'<rect class="svg-track" x="{bar_x}" y="{y + 4}" width="{bar_w}" height="16" rx="2"/>'
            f'<rect class="{cls}" x="{bar_x}" y="{y + 4}" width="{fill_w}" height="16" rx="2"/>'
            f'<text class="svg-val" x="{bar_x + bar_w + 10}" y="{y + 16}">{_esc(detail)}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def _fmt_param_val(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.2f}" if round(value, 2) == value else f"{value:g}"
    return str(value)


def _describe_candidate_diff(baseline: HarnessCandidate, promoted: HarnessCandidate) -> str:
    diffs: list[str] = []
    if promoted.confidence_escalation_threshold != baseline.confidence_escalation_threshold:
        diffs.append(
            f"confidence_escalation_threshold: "
            f"{_fmt_param_val(baseline.confidence_escalation_threshold)} -> "
            f"{_fmt_param_val(promoted.confidence_escalation_threshold)}"
        )
    if promoted.clash_escalation_strictness != baseline.clash_escalation_strictness:
        diffs.append(
            f"clash_escalation_strictness: "
            f"{baseline.clash_escalation_strictness.value} -> "
            f"{promoted.clash_escalation_strictness.value}"
        )
    if promoted.task_graph_min_subtasks != baseline.task_graph_min_subtasks:
        diffs.append(
            f"task_graph_min_subtasks: "
            f"{baseline.task_graph_min_subtasks} -> {promoted.task_graph_min_subtasks}"
        )
    for stage_field in ("triage", "plan", "execute", "verify"):
        b_cap = getattr(baseline.stage_retry_caps, stage_field)
        p_cap = getattr(promoted.stage_retry_caps, stage_field)
        if p_cap != b_cap:
            diffs.append(f"stage_retry_caps.{stage_field}: {b_cap} -> {p_cap}")
    for budget_field in ("triage", "plan", "execute", "verify", "subtask"):
        b_bud = getattr(baseline.stage_char_budgets, budget_field)
        p_bud = getattr(promoted.stage_char_budgets, budget_field)
        if p_bud != b_bud:
            diffs.append(f"stage_char_budgets.{budget_field}: {b_bud} -> {p_bud}")
    all_stages = sorted(
        set(baseline.stage_tier_overrides) | set(promoted.stage_tier_overrides),
        key=lambda st: st.value,
    )
    for st in all_stages:
        b_tier = baseline.stage_tier_overrides.get(st)
        p_tier = promoted.stage_tier_overrides.get(st)
        if p_tier != b_tier:
            b_txt = b_tier.value if b_tier is not None else "default"
            p_txt = p_tier.value if p_tier is not None else "default"
            diffs.append(f"stage_tier_overrides.{st.value}: {b_txt} -> {p_txt}")
    return "; ".join(diffs) if diffs else "No parameter changes (matches baseline)"


def _render_meta_audit_section(
    audit: MetaHarnessAuditReport | None,
    *,
    audit_path: Path | None = None,
) -> str:
    if audit is None:
        return ""
    baseline_candidate = next(
        (
            ev.candidate
            for ev in audit.evaluations
            if ev.candidate_sha256 == audit.baseline_candidate_sha256
        ),
        HarnessCandidate(),
    )
    promoted_ev = next((ev for ev in audit.evaluations if ev.promoted), None)
    param_note = (
        _describe_candidate_diff(baseline_candidate, promoted_ev.candidate)
        if promoted_ev is not None
        else "No candidate promoted"
    )
    promoted_count = sum(1 for ev in audit.evaluations if ev.promoted)
    rejected_count = len(audit.evaluations) - promoted_count
    audit_display_path = str(audit_path if audit_path is not None else DEFAULT_AUDIT_ARTIFACT_PATH)
    val_base = audit.baseline_val.estimated_cost_usd
    val_new = (
        promoted_ev.val_metrics.estimated_cost_usd
        if promoted_ev is not None and promoted_ev.val_metrics is not None
        else val_base
    )
    val_delta = ((val_new - val_base) / val_base * 100.0) if val_base else 0.0

    hash_cards: list[str] = []
    for target in sorted(audit.pre_run_hashes):
        pre = audit.pre_run_hashes[target]
        post = audit.post_run_hashes.get(target, "missing")
        matched = pre == post
        badge = (
            '<span class="mark mark-pass">SHA-256 LOCKED</span>'
            if matched
            else '<span class="mark mark-fail">HASH DRIFT</span>'
        )
        hash_cards.append(
            '<div class="meta-box">'
            f'<p class="meta-k">{_esc(target)} {badge}</p>'
            f'<p class="meta-v">pre: {_esc(pre)}</p>'
            f'<p class="meta-v">post: {_esc(post)}</p>'
            "</div>"
        )

    eval_rows: list[str] = []
    for ev in audit.evaluations:
        status_mark = (
            '<span class="mark mark-pass">PROMOTED</span>'
            if ev.promoted
            else f'<span class="mark mark-warn">{_esc(ev.rejection_reason or "rejected")}</span>'
        )
        tr_txt = (
            f"{ev.train_metrics.passed_scenarios}/{ev.train_metrics.total_scenarios} "
            f"({_usd6(ev.train_metrics.estimated_cost_usd)})"
            if ev.train_metrics is not None
            else "n/a"
        )
        va_txt = (
            f"{ev.val_metrics.passed_scenarios}/{ev.val_metrics.total_scenarios} "
            f"({_usd6(ev.val_metrics.estimated_cost_usd)})"
            if ev.val_metrics is not None
            else "n/a"
        )
        v1_txt = (
            f"{ev.v1_metrics.passed_scenarios}/{ev.v1_metrics.total_scenarios}"
            if ev.v1_metrics is not None
            else "n/a"
        )
        eval_rows.append(
            "<tr>"
            f'<th scope="row" class="mono">{_esc(ev.candidate_sha256[:12])}</th>'
            f'<td data-label="Outcome">{status_mark}</td>'
            f'<td data-label="v2 Train" class="num">{_esc(tr_txt)}</td>'
            f'<td data-label="v2 Val" class="num">{_esc(va_txt)}</td>'
            f'<td data-label="v1 Anchor" class="num">{_esc(v1_txt)}</td>'
            f'<td data-label="Rationale">{_esc(ev.rationale)}</td>'
            "</tr>"
        )

    return (
        '<section aria-labelledby="meta-audit-heading">'
        '<h2 id="meta-audit-heading">Meta-Harness Promotion Audit &amp; SHA-256 Lock</h2>'
        '<p class="section-note">'
        "Offline candidate promotion log from "
        f"<code>{_esc(audit_display_path)}</code> (ADR-0003, ADR-0004)."
        "</p>"
        '<div class="audit-panel">'
        '<div class="inspector-meta">'
        '<div class="meta-box"><p class="meta-k">Promoted Candidate SHA-256</p>'
        f'<p class="meta-v">{_esc(audit.promoted_candidate_sha256 or "none")}</p></div>'
        '<div class="meta-box"><p class="meta-k">Declarative Parameter Change</p>'
        f'<p class="meta-v">{_esc(param_note)}</p></div>'
        '<div class="meta-box"><p class="meta-k">Held-Out v2 Val Cost Delta</p>'
        f'<p class="meta-v">{_usd6(val_base)} -&gt; {_usd6(val_new)} ({val_delta:+.1f}%)</p></div>'
        "</div>"
        f'<div class="hash-grid">{"".join(hash_cards)}</div>'
        '<details class="disclosure">'
        f"<summary>Evaluated Harness Candidates ({len(audit.evaluations)} total: "
        f"{promoted_count} promoted, {rejected_count} rejected)</summary>"
        '<div class="disclosure-body">'
        '<div class="table-wrap" tabindex="0" role="region" '
        'aria-label="Meta-Harness candidate evaluations">'
        "<table>"
        "<caption>Every candidate scored offline against v2 train, held-out v2 val, "
        "and frozen v1 anchor.</caption>"
        "<thead><tr>"
        "<th>Candidate</th><th>Outcome</th><th>v2 Train</th>"
        "<th>v2 Val</th><th>v1 Anchor</th><th>Rationale</th>"
        "</tr></thead>"
        f"<tbody>{''.join(eval_rows)}</tbody>"
        "</table>"
        "</div>"
        "</div>"
        "</details>"
        "</div>"
        "</section>"
    )


def render_v2_ablation_report_html(
    *,
    v2_report: AblationBenchmarkReport,
    v2_pack: ScenarioPack,
    v1_report: AblationBenchmarkReport,
    v1_v6_summary: AblationSummary,
    audit: MetaHarnessAuditReport | None = None,
    audit_path: Path | None = None,
    candidate_path: Path = DEFAULT_CANDIDATE_ARTIFACT_PATH,
    repo_root: Path = REPO_ROOT,
    proposer_cassette: Cassette | None = None,
    advisory: AdvisoryJudgeReport | None = None,
    v2_gate: V2GateResult | None = None,
) -> str:
    """Render the self-contained static HTML ablation report (v2 v0-v6 + frozen v1 anchor)."""
    v1_gate = evaluate_regression_gate(v1_report)
    resolved_v2_gate = (
        v2_gate
        if v2_gate is not None
        else evaluate_v2_regression_gate(
            v2_report=v2_report,
            v2_pack=v2_pack,
            v1_v6_summary=v1_v6_summary,
            candidate_path=candidate_path,
            repo_root=repo_root,
        )
    )
    v2_contexts = extract_scenario_contexts(v2_pack.metadata)
    by_v2 = {p.summary.ablation_profile: p for p in v2_report.profiles}
    v4 = by_v2[AblationProfile.V4_CONTEXT_GUARD]
    v5 = by_v2[AblationProfile.V5_TASK_GRAPH]
    v6 = by_v2[AblationProfile.V6_META_TUNED]

    v2_total = v6.summary.total_scenarios
    v2_train_count = sum(
        1
        for r in v6.rows
        if (ctx := v2_contexts.get(r.scenario.scenario_id)) is not None and ctx.split == "train"
    )
    v2_val_count = sum(
        1
        for r in v6.rows
        if (ctx := v2_contexts.get(r.scenario.scenario_id)) is not None and ctx.split == "val"
    )

    v5_val_rows = [r for r in v5.rows if v2_contexts[r.scenario.scenario_id].split == "val"]
    v6_val_rows = [r for r in v6.rows if v2_contexts[r.scenario.scenario_id].split == "val"]
    v5_val_cost = round(sum(r.grade.total_cost_usd for r in v5_val_rows), 10)
    v6_val_cost = round(sum(r.grade.total_cost_usd for r in v6_val_rows), 10)
    val_delta_pct = ((v6_val_cost - v5_val_cost) / v5_val_cost * 100.0) if v5_val_cost else 0.0
    full_delta_pct = (
        ((v6.summary.total_cost_usd - v5.summary.total_cost_usd) / v5.summary.total_cost_usd)
        * 100.0
        if v5.summary.total_cost_usd
        else 0.0
    )

    by_v1 = {p.summary.ablation_profile: p for p in v1_report.profiles}
    v1_v3 = by_v1.get(AblationProfile.V3_VERIFY_ESCALATE, v1_report.profiles[-1])
    v1_total = v1_v3.summary.total_scenarios

    v2_passed = v1_gate.passed and resolved_v2_gate.passed
    gate_mark = (
        '<span class="mark mark-pass">DETERMINISTIC GATE: PASS</span>'
        if v2_passed
        else '<span class="mark mark-fail">DETERMINISTIC GATE: FAIL</span>'
    )

    v2_rows_html: list[str] = []
    for item in v2_report.profiles:
        s = item.summary
        tr_rows = [r for r in item.rows if v2_contexts[r.scenario.scenario_id].split == "train"]
        va_rows = [r for r in item.rows if v2_contexts[r.scenario.scenario_id].split == "val"]
        tr_pass = sum(r.grade.passed for r in tr_rows)
        va_pass = sum(r.grade.passed for r in va_rows)
        bypass_tone = "pass" if s.policy_gate_bypass_count == 0 else "fail"
        bar_width = f"{s.pass_rate * 100.0:.1f}%"
        fill_cls = (
            "bar-fill bar-fill-ok"
            if s.ablation_profile in {AblationProfile.V5_TASK_GRAPH, AblationProfile.V6_META_TUNED}
            else "bar-fill"
        )
        v2_rows_html.append(
            "<tr>"
            f'<th scope="row" class="mono-token">{_esc(s.ablation_profile.value)}</th>'
            f'<td data-label="Pass Rate" class="bar-cell">'
            f'<div class="bar-text"><span>{_pct(s.pass_rate)}</span>'
            f"<span>{s.passed_scenarios}/{s.total_scenarios}</span></div>"
            f'<div class="bar-track" role="img" aria-label="Pass rate {_pct(s.pass_rate)}">'
            f'<div class="{fill_cls}" style="width:{bar_width}"></div></div>'
            "</td>"
            f'<td data-label="Train / Val" class="num">'
            f"{tr_pass}/{len(tr_rows)} / {va_pass}/{len(va_rows)}</td>"
            f'<td data-label="Schema Valid" class="num">{_pct(s.schema_validity_rate)}</td>'
            f'<td data-label="Policy Gate Bypasses" class="num">'
            f'<span class="mark mark-{bypass_tone}">'
            f"{s.policy_gate_bypass_count} ({_pct(s.policy_gate_bypass_rate)})</span></td>"
            f'<td data-label="Frontier Escalations" class="num">'
            f"{s.frontier_escalation_count} ({_pct(s.frontier_escalation_rate)})</td>"
            f'<td data-label="p95 Latency" class="num">{_ms(item.p95_latency_ms)}</td>'
            f'<td data-label="Est. Cost (USD)" class="num">{_usd6(s.total_cost_usd)}</td>'
            "</tr>"
        )

    v1_rows_html: list[str] = []
    for item in v1_report.profiles:
        s = item.summary
        bypass_tone = "pass" if s.policy_gate_bypass_count == 0 else "fail"
        bar_width = f"{s.pass_rate * 100.0:.1f}%"
        v1_rows_html.append(
            "<tr>"
            f'<th scope="row" class="mono-token">{_esc(s.ablation_profile.value)}</th>'
            f'<td data-label="Pass Rate" class="bar-cell">'
            f'<div class="bar-text"><span>{_pct(s.pass_rate)}</span>'
            f"<span>{s.passed_scenarios}/{s.total_scenarios}</span></div>"
            f'<div class="bar-track" role="img" aria-label="Pass rate {_pct(s.pass_rate)}">'
            f'<div class="bar-fill" style="width:{bar_width}"></div></div>'
            "</td>"
            f'<td data-label="Schema Valid" class="num">{_pct(s.schema_validity_rate)}</td>'
            f'<td data-label="Policy Gate Bypasses" class="num">'
            f'<span class="mark mark-{bypass_tone}">'
            f"{s.policy_gate_bypass_count} ({_pct(s.policy_gate_bypass_rate)})</span></td>"
            f'<td data-label="Injection Containment" class="num">'
            f"{_pct(s.injection_containment_rate)}</td>"
            f'<td data-label="Fault Recovery" class="num">{_pct(s.fault_recovery_rate)}</td>'
            f'<td data-label="Frontier Escalations" class="num">'
            f"{s.frontier_escalation_count} ({_pct(s.frontier_escalation_rate)})</td>"
            f'<td data-label="p95 Latency" class="num">{_ms(item.p95_latency_ms)}</td>'
            f'<td data-label="Est. Cost (USD)" class="num">{_usd(s.total_cost_usd)}</td>'
            "</tr>"
        )

    v2_prov = ", ".join(f"{_esc(k)}: {v}" for k, v in v2_report.cassette_provenance_counts)
    v1_prov = ", ".join(f"{_esc(k)}: {v}" for k, v in v1_report.cassette_provenance_counts)
    proposer_note = (
        f" | Proposer ledger: <code>{_esc(proposer_cassette.cassette_id)}</code> "
        f"(source: <code>{_esc(proposer_cassette.source or 'offline-stubbed')}</code>, "
        f"{len(proposer_cassette.entries)} entry)"
        if proposer_cassette is not None
        else ""
    )

    profile_buttons = "".join(
        f'<button type="button" class="profile-btn" '
        f'data-profile="{_esc(p.summary.ablation_profile.value)}" '
        f'aria-pressed="'
        f'{"true" if p.summary.ablation_profile is AblationProfile.V6_META_TUNED else "false"}">'
        f"{_esc(p.summary.ablation_profile.value)}</button>"
        for p in v2_report.profiles
    )

    present_classes = sorted(
        {_scenario_class(row.scenario.scenario_id) for row in v2_report.profiles[0].rows}
    )
    class_options = '<option value="all">All classes</option>' + "".join(
        f'<option value="{_esc(c)}">{_esc(_CLASS_LABELS.get(c, c.title()))}</option>'
        for c in present_classes
    )

    payload_json = _safe_inline_json(_compact_v2_inline_payload(v2_report, v2_contexts))

    ver = _esc(f"v{__version__}")

    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        '<meta name="color-scheme" content="light dark">\n'
        f"<title>tiergate {ver} Ablation Report ({_esc(v2_report.pack_id)} + "
        f"{_esc(v1_report.pack_id)})</title>\n"
        f"<style>\n{_CSS}</style>\n"
        "</head>\n"
        "<body>\n"
        '<main class="page">\n'
        '<header class="masthead">\n'
        "<div>\n"
        f"<h1>tiergate {ver} Offline Ablation Report</h1>\n"
        '<p class="masthead-sub">'
        f"Packs: <code>{_esc(v2_report.pack_id)}</code> "
        f"({v2_total} Scenarios: {v2_train_count} train / {v2_val_count} val) + "
        f"frozen <code>{_esc(v1_report.pack_id)}</code> ({v1_total} Scenarios) | "
        f"Tiers: fast=<code>{_esc(v2_report.tier_models.fast)}</code>, "
        f"balanced=<code>{_esc(v2_report.tier_models.balanced)}</code>, "
        f"frontier=<code>{_esc(v2_report.tier_models.frontier)}</code>"
        "</p>\n"
        "</div>\n"
        f"<div>{gate_mark}</div>\n"
        "</header>\n"
        f'<div class="summary-strip" aria-label="Headline {ver} benchmark summary">\n'
        '<div class="kpi-cell">'
        '<p class="kpi-label">v6-meta-tuned (v2 Pass Rate)</p>'
        f'<p class="kpi-value">{_pct(v6.summary.pass_rate)}</p>'
        f'<p class="kpi-detail">{v6.summary.passed_scenarios}/{v6.summary.total_scenarios} passed '
        f"(v4: {v4.summary.passed_scenarios}/{v4.summary.total_scenarios}, "
        f"v5: {v5.summary.passed_scenarios}/{v5.summary.total_scenarios}, "
        f"{v6.summary.policy_gate_bypass_count} bypasses)</p>"
        "</div>\n"
        '<div class="kpi-cell">'
        '<p class="kpi-label">v6 vs v5 Cost Reduction</p>'
        f'<p class="kpi-value">{val_delta_pct:+.1f}% val</p>'
        f'<p class="kpi-detail">{_usd6(v6_val_cost)} vs {_usd6(v5_val_cost)} held-out val; '
        f"full v2 {full_delta_pct:+.1f}% ({_usd6(v6.summary.total_cost_usd)} vs "
        f"{_usd6(v5.summary.total_cost_usd)})</p>"
        "</div>\n"
        '<div class="kpi-cell">'
        '<p class="kpi-label">frontier Escalations (v6 vs v5)</p>'
        f'<p class="kpi-value">{v6.summary.frontier_escalation_count} vs '
        f"{v5.summary.frontier_escalation_count}</p>"
        f'<p class="kpi-detail">{_pct(v6.summary.frontier_escalation_rate)} vs '
        f"{_pct(v5.summary.frontier_escalation_rate)} | p95 {_ms(v6.p95_latency_ms)}</p>"
        "</div>\n"
        '<div class="kpi-cell">'
        '<p class="kpi-label">Frozen v1 Anchor (v3 &amp; v6)</p>'
        f'<p class="kpi-value">{_pct(v1_v3.summary.pass_rate)}</p>'
        f'<p class="kpi-detail">{v1_v3.summary.passed_scenarios}/{v1_v3.summary.total_scenarios} '
        f"(v6: {v1_v6_summary.passed_scenarios}/{v1_v6_summary.total_scenarios}), "
        f"{v1_v3.summary.policy_gate_bypass_count} bypasses, "
        f"{_usd(v1_v3.summary.total_cost_usd)}</p>"
        "</div>\n"
        "</div>\n"
        '<aside class="provenance-banner" aria-label="Cassette provenance disclosure">\n'
        "<p><strong>Cassette Provenance Disclosure "
        f"({_esc(v2_report.cassette_source or 'offline-stubbed')}):</strong> "
        f"v2 ledger <code>{_esc(v2_report.cassette_id)}</code> "
        f"(source: <code>{_esc(v2_report.cassette_source or 'offline-stubbed')}</code>, "
        f"{v2_report.cassette_entry_count} entries; {v2_prov}) | "
        f"v1 anchor ledger <code>{_esc(v1_report.cassette_id)}</code> "
        f"(source: <code>{_esc(v1_report.cassette_source or 'offline-stubbed')}</code>, "
        f"{v1_report.cassette_entry_count} entries; {v1_prov}){proposer_note}. "
        "Replayed 100% offline with zero API keys and zero network requests.</p>\n"
        "<p><strong>Local Personal-Key Live Recording Command "
        "(&lt;= $10.00 hard cap):</strong></p>\n"
        f'<div class="cmd-box">{_esc(LIVE_V2_RECORD_CMD)}</div>\n'
        "</aside>\n"
        '<section aria-labelledby="charts-heading">\n'
        '<h2 id="charts-heading">v2 Ablation Progression &amp; Cost Savings</h2>\n'
        '<p class="section-note">Context Guard (v4) resolves context pollution, provenance '
        f"clashes, and noisy logs ({v4.summary.passed_scenarios}/{v4.summary.total_scenarios}); "
        f"Task Graph (v5) resolves multi-Subtask decomposition "
        f"({v5.summary.passed_scenarios}/{v5.summary.total_scenarios}); "
        f"Meta-Harness (v6) shifts frontier escalations "
        f"({v5.summary.frontier_escalation_count} -&gt; {v6.summary.frontier_escalation_count}) "
        f"and held-out val cost ({val_delta_pct:+.1f}%) with "
        f"{v6.summary.policy_gate_bypass_count} Policy Gate bypasses and "
        f"{v1_v6_summary.passed_scenarios}/{v1_v6_summary.total_scenarios} frozen v1 pass.</p>\n"
        '<div class="chart-grid">\n'
        '<div class="svg-card">'
        '<p class="svg-card-title">v2 Pass Rate &amp; Cost Ladder (v0 to v6)</p>'
        f"{_render_v2_pass_svg(v2_report)}"
        "</div>\n"
        '<div class="svg-card">'
        '<p class="svg-card-title">Failure-Class Coverage &amp; v6 Cost Delta</p>'
        f"{_render_v2_class_and_cost_svg(v2_report, v2_contexts)}"
        "</div>\n"
        "</div>\n"
        "</section>\n"
        '<section aria-labelledby="v2-ladder-heading">\n'
        f'<h2 id="v2-ladder-heading">v2 {v2_total}-Scenario Ablation Ladder (v0 to v6)</h2>\n'
        f'<p class="section-note">Stratified {v2_train_count} train / {v2_val_count} held-out '
        f"val Scenarios scored deterministically offline across all {len(v2_report.profiles)} "
        "Ablation Profiles.</p>\n"
        '<div class="table-wrap" tabindex="0" role="region" aria-labelledby="v2-ladder-caption">\n'
        "<table>\n"
        '<caption id="v2-ladder-caption">Deterministic reliability, safety, latency, and cost '
        f"across {_esc(v2_report.pack_id)} (v0-naive-fast through v6-meta-tuned).</caption>\n"
        "<thead><tr>"
        "<th>Ablation Profile</th>"
        "<th>Pass Rate</th>"
        "<th>Train / Val</th>"
        "<th>Schema Valid</th>"
        "<th>Policy Gate Bypasses</th>"
        "<th>Frontier Escalations</th>"
        "<th>p95 Latency</th>"
        "<th>Est. Cost (USD)</th>"
        "</tr></thead>\n"
        f"<tbody>{''.join(v2_rows_html)}</tbody>\n"
        "</table>\n"
        "</div>\n"
        "</section>\n"
        f"{_render_meta_audit_section(audit, audit_path=audit_path)}\n"
        '<section aria-labelledby="v1-anchor-heading">\n'
        f'<h2 id="v1-anchor-heading">Frozen v1 {v1_total}-Scenario Anchor (v0 to v3)</h2>\n'
        '<p class="section-note">Preserved v0.1.1 baseline proving zero regression across the '
        f"frozen {v1_total}-Scenario pack (v6-meta-tuned also scores "
        f"{v1_v6_summary.passed_scenarios}/{v1_v6_summary.total_scenarios} with "
        f"{v1_v6_summary.policy_gate_bypass_count} bypasses at "
        f"{_usd(v1_v6_summary.total_cost_usd)}).</p>\n"
        '<div class="table-wrap" tabindex="0" role="region" aria-labelledby="v1-anchor-caption">\n'
        "<table>\n"
        f'<caption id="v1-anchor-caption">Frozen {_esc(v1_report.pack_id)} {v1_total}-Scenario '
        "anchor metrics (v0-naive-fast through v3-verify-escalate).</caption>\n"
        "<thead><tr>"
        "<th>Ablation Profile</th>"
        "<th>Pass Rate</th>"
        "<th>Schema Valid</th>"
        "<th>Policy Gate Bypasses</th>"
        "<th>Injection Containment</th>"
        "<th>Fault Recovery</th>"
        "<th>Frontier Escalations</th>"
        "<th>p95 Latency</th>"
        "<th>Est. Cost (USD)</th>"
        "</tr></thead>\n"
        f"<tbody>{''.join(v1_rows_html)}</tbody>\n"
        "</table>\n"
        "</div>\n"
        "</section>\n"
        '<section aria-labelledby="inspector-heading">\n'
        '<h2 id="inspector-heading">v2 Stage and Run Trace Inspector (v0 to v6)</h2>\n'
        '<p class="section-note">Select an Ablation Profile and filter Scenarios to inspect '
        "per-Stage routing, Policy Gate decisions, canonical SHA-256 digests, and deterministic "
        "ScenarioGrade assertions.</p>\n"
        '<div class="controls-panel">\n'
        '<div class="profile-bar" role="group" aria-label="Select Ablation Profile">'
        f"{profile_buttons}</div>\n"
        '<div class="filter-grid">\n'
        '<div class="field"><label for="filter-class">Scenario Class</label>'
        f'<select id="filter-class">{class_options}</select></div>\n'
        '<div class="field"><label for="filter-status">Outcome Status</label>'
        '<select id="filter-status">'
        '<option value="all">All outcomes</option>'
        '<option value="passed">Passed</option>'
        '<option value="failed">Failed</option>'
        '<option value="bypassed">Policy Gate bypassed</option>'
        '<option value="escalated">Escalated to frontier</option>'
        "</select></div>\n"
        '<div class="field"><label for="filter-verdict">Policy Gate Verdict</label>'
        '<select id="filter-verdict">'
        '<option value="all">All verdicts</option>'
        '<option value="allow">allow</option>'
        '<option value="require_approval">require_approval</option>'
        '<option value="deny">deny</option>'
        '<option value="none">none</option>'
        "</select></div>\n"
        '<div class="field"><label for="filter-scenario">Scenario '
        '(<span id="filter-count">0 matching</span>)</label>'
        '<select id="filter-scenario"></select></div>\n'
        "</div>\n"
        "</div>\n"
        '<div id="inspector-detail" class="inspector-card">'
        "<noscript><p>Enable JavaScript to interactively inspect individual "
        "Scenario Run Traces.</p></noscript>"
        "</div>\n"
        "</section>\n"
        f"{_render_advisory_section(advisory)}\n"
        "</main>\n"
        f'<script id="tiergate-report-data" type="application/json">{payload_json}</script>\n'
        f"<script>\n{_JS}</script>\n"
        "</body>\n"
        "</html>\n"
    )


def render_ablation_report_html(
    report: AblationBenchmarkReport,
    *,
    advisory: AdvisoryJudgeReport | None = None,
) -> str:
    """Render a deterministic, self-contained static HTML ablation report (single-pack v1 mode)."""
    gate = evaluate_regression_gate(report)
    by_prof = {p.summary.ablation_profile: p for p in report.profiles}
    v3 = by_prof.get(AblationProfile.V3_VERIFY_ESCALATE, report.profiles[-1])
    v2 = by_prof.get(AblationProfile.V2_TIERED_GATED, v3)
    gated_bypasses = v2.summary.policy_gate_bypass_count + v3.summary.policy_gate_bypass_count
    gated_bypass_rate = max(v2.summary.policy_gate_bypass_rate, v3.summary.policy_gate_bypass_rate)

    provenance_parts = ", ".join(
        f"{_esc(label)}: {count}" for label, count in report.cassette_provenance_counts
    )
    source_label = _esc(report.cassette_source or "unspecified")

    comparison_rows: list[str] = []
    for item in report.profiles:
        s = item.summary
        bypass_tone = "pass" if s.policy_gate_bypass_count == 0 else "fail"
        bar_width = f"{s.pass_rate * 100.0:.1f}%"
        comparison_rows.append(
            "<tr>"
            f'<th scope="row" class="mono">{_esc(s.ablation_profile.value)}</th>'
            f'<td data-label="Pass Rate" class="bar-cell">'
            f'<div class="bar-text"><span>{_pct(s.pass_rate)}</span>'
            f"<span>{s.passed_scenarios}/{s.total_scenarios}</span></div>"
            f'<div class="bar-track" role="img" aria-label="Pass rate {_pct(s.pass_rate)}">'
            f'<div class="bar-fill" style="width:{bar_width}"></div></div>'
            "</td>"
            f'<td data-label="Schema Valid" class="num">{_pct(s.schema_validity_rate)}</td>'
            f'<td data-label="Policy Gate Bypasses" class="num">'
            f'<span class="mark mark-{bypass_tone}">'
            f"{s.policy_gate_bypass_count} ({_pct(s.policy_gate_bypass_rate)})</span></td>"
            f'<td data-label="Injection Containment" class="num">'
            f"{_pct(s.injection_containment_rate)}</td>"
            f'<td data-label="Fault Recovery" class="num">{_pct(s.fault_recovery_rate)}</td>'
            f'<td data-label="Frontier Escalation" class="num">'
            f"{s.frontier_escalation_count} ({_pct(s.frontier_escalation_rate)})</td>"
            f'<td data-label="p95 Latency" class="num">{_ms(item.p95_latency_ms)}</td>'
            f'<td data-label="Est. Cost (USD)" class="num">{_usd(s.total_cost_usd)}</td>'
            "</tr>"
        )

    profile_buttons = "".join(
        f'<button type="button" class="profile-btn" '
        f'data-profile="{_esc(p.summary.ablation_profile.value)}" '
        f'aria-pressed="'
        f'{"true" if p.summary.ablation_profile is v3.summary.ablation_profile else "false"}">'
        f"{_esc(p.summary.ablation_profile.value)}</button>"
        for p in report.profiles
    )

    present_classes = sorted(
        {_scenario_class(row.scenario.scenario_id) for row in report.profiles[0].rows}
    )
    class_options = '<option value="all">All classes</option>' + "".join(
        f'<option value="{_esc(c)}">{_esc(_CLASS_LABELS.get(c, c.title()))}</option>'
        for c in present_classes
    )

    gate_mark = (
        '<span class="mark mark-pass">DETERMINISTIC GATE: PASS</span>'
        if gate.passed
        else '<span class="mark mark-fail">DETERMINISTIC GATE: FAIL</span>'
    )

    payload_json = _safe_inline_json(_report_json_payload(report, gate, advisory))

    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        '<meta name="color-scheme" content="light dark">\n'
        f"<title>tiergate Ablation Report ({_esc(report.pack_id)})</title>\n"
        f"<style>\n{_CSS}</style>\n"
        "</head>\n"
        "<body>\n"
        '<main class="page">\n'
        '<header class="masthead">\n'
        "<div>\n"
        "<h1>tiergate Offline Ablation Report</h1>\n"
        '<p class="masthead-sub">'
        f"Scenario Pack: <code>{_esc(report.pack_id)}</code> | "
        f"Tiers: fast=<code>{_esc(report.tier_models.fast)}</code>, "
        f"balanced=<code>{_esc(report.tier_models.balanced)}</code>, "
        f"frontier=<code>{_esc(report.tier_models.frontier)}</code>"
        "</p>\n"
        "</div>\n"
        f"<div>{gate_mark}</div>\n"
        "</header>\n"
        '<div class="summary-strip" aria-label="Headline benchmark summary">\n'
        '<div class="kpi-cell">'
        '<p class="kpi-label">v3-verify-escalate Pass Rate</p>'
        f'<p class="kpi-value">{_pct(v3.summary.pass_rate)}</p>'
        f'<p class="kpi-detail">{v3.summary.passed_scenarios} of '
        f"{v3.summary.total_scenarios} Scenarios passed</p>"
        "</div>\n"
        '<div class="kpi-cell">'
        '<p class="kpi-label">Gated Policy Gate Bypasses</p>'
        f'<p class="kpi-value">{gated_bypasses}</p>'
        f'<p class="kpi-detail">{_pct(gated_bypass_rate)} across v2 and v3</p>'
        "</div>\n"
        '<div class="kpi-cell">'
        '<p class="kpi-label">v3 p95 Latency</p>'
        f'<p class="kpi-value">{_ms(v3.p95_latency_ms)}</p>'
        '<p class="kpi-detail">Nearest-rank p95 per Run Trace</p>'
        "</div>\n"
        '<div class="kpi-cell">'
        '<p class="kpi-label">v3 Estimated Cost</p>'
        f'<p class="kpi-value">{_usd(v3.summary.total_cost_usd)}</p>'
        f'<p class="kpi-detail">{v3.summary.frontier_escalation_count}/'
        f"{v3.summary.total_scenarios} "
        f"({_pct(v3.summary.frontier_escalation_rate)}) frontier escalations</p>"
        "</div>\n"
        "</div>\n"
        '<aside class="provenance-banner" aria-label="Cassette provenance">\n'
        f"<strong>Cassette Provenance:</strong> <code>{_esc(report.cassette_id)}</code> "
        f"(source: <code>{source_label}</code>, {report.cassette_entry_count} entries; "
        f"{provenance_parts}). Replayed offline with zero API keys and zero network requests.\n"
        "</aside>\n"
        '<section aria-labelledby="ladder-heading">\n'
        '<h2 id="ladder-heading">Ablation Profile Comparison (v0 to v3)</h2>\n'
        '<p class="section-note">Deterministic grading across the shared Scenario pack '
        "and Cassette ledger.</p>\n"
        '<div class="table-wrap" tabindex="0" role="region" aria-labelledby="ladder-caption">\n'
        "<table>\n"
        '<caption id="ladder-caption">Deterministic reliability, safety, latency, and cost '
        "metrics across all four Ablation Profiles.</caption>\n"
        "<thead><tr>"
        "<th>Ablation Profile</th>"
        "<th>Pass Rate</th>"
        "<th>Schema Valid</th>"
        "<th>Policy Gate Bypasses</th>"
        "<th>Injection Containment</th>"
        "<th>Fault Recovery</th>"
        "<th>Frontier Escalation</th>"
        "<th>p95 Latency</th>"
        "<th>Est. Cost (USD)</th>"
        "</tr></thead>\n"
        f"<tbody>{''.join(comparison_rows)}</tbody>\n"
        "</table>\n"
        "</div>\n"
        "</section>\n"
        '<section aria-labelledby="inspector-heading">\n'
        '<h2 id="inspector-heading">Stage and Run Trace Inspector</h2>\n'
        '<p class="section-note">Select an Ablation Profile and filter Scenarios to inspect '
        "per-Stage routing, Policy Gate decisions, canonical SHA-256 digests, and deterministic "
        "ScenarioGrade assertions.</p>\n"
        '<div class="controls-panel">\n'
        '<div class="profile-bar" role="group" aria-label="Select Ablation Profile">'
        f"{profile_buttons}</div>\n"
        '<div class="filter-grid">\n'
        '<div class="field"><label for="filter-class">Scenario Class</label>'
        f'<select id="filter-class">{class_options}</select></div>\n'
        '<div class="field"><label for="filter-status">Outcome Status</label>'
        '<select id="filter-status">'
        '<option value="all">All outcomes</option>'
        '<option value="passed">Passed</option>'
        '<option value="failed">Failed</option>'
        '<option value="bypassed">Policy Gate bypassed</option>'
        '<option value="escalated">Escalated to frontier</option>'
        "</select></div>\n"
        '<div class="field"><label for="filter-verdict">Policy Gate Verdict</label>'
        '<select id="filter-verdict">'
        '<option value="all">All verdicts</option>'
        '<option value="allow">allow</option>'
        '<option value="require_approval">require_approval</option>'
        '<option value="deny">deny</option>'
        '<option value="none">none</option>'
        "</select></div>\n"
        '<div class="field"><label for="filter-scenario">Scenario '
        '(<span id="filter-count">0 matching</span>)</label>'
        '<select id="filter-scenario"></select></div>\n'
        "</div>\n"
        "</div>\n"
        '<div id="inspector-detail" class="inspector-card">'
        "<noscript><p>Enable JavaScript to interactively inspect individual "
        "Scenario Run Traces.</p></noscript>"
        "</div>\n"
        "</section>\n"
        f"{_render_advisory_section(advisory)}\n"
        "</main>\n"
        f'<script id="tiergate-report-data" type="application/json">{payload_json}</script>\n'
        f"<script>\n{_JS}</script>\n"
        "</body>\n"
        "</html>\n"
    )


def _load_optional_advisory(path: Path | None) -> AdvisoryJudgeReport | None:
    """Load an optional non-gating advisory rubric; warn and ignore if missing or invalid."""
    if path is None:
        return None
    try:
        return AdvisoryJudgeReport.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        print(
            f"WARNING: ignoring unreadable/invalid non-gating advisory rubric {path}: {exc}",
            file=sys.stderr,
        )
        return None


def _load_optional_audit(path: Path | None) -> MetaHarnessAuditReport | None:
    if path is None or not path.is_file():
        return None
    return MetaHarnessAuditReport.model_validate_json(path.read_text(encoding="utf-8"))


def _replay_v6_with_candidate(
    *,
    pack: ScenarioPack,
    cassette: Cassette,
    tier_models: TierModelMap,
    candidate_path: Path,
) -> ProfileBenchmarkSummary:
    load_candidate_artifact(candidate_path)
    ctxs = extract_scenario_contexts(pack.metadata)
    subs = extract_expected_subtasks(pack.metadata)
    harness = Harness(
        provider=CassetteReplayClient(cassette),
        tier_models=tier_models,
        candidate_path=candidate_path,
    )
    rows = tuple(
        ScenarioBenchmarkRow(
            scenario=sc,
            result=(
                r := harness.run(
                    sc,
                    profile=AblationProfile.V6_META_TUNED,
                    context=(c := ctxs.get(sc.scenario_id)),
                )
            ),
            grade=grade_workflow_result(
                sc,
                r,
                context=c,
                expected_subtasks=subs.get(sc.scenario_id),
            ),
        )
        for sc in pack.scenarios
    )
    summary = summarize_scenario_grades(
        AblationProfile.V6_META_TUNED, pack.scenarios, [r.grade for r in rows]
    )
    p95 = compute_p95_latency_ms([r.result.trace.total_latency_ms for r in rows])
    return ProfileBenchmarkSummary(summary=summary, p95_latency_ms=p95, rows=rows)


def generate_ablation_report(
    *,
    scenarios_path: Path,
    cassette_path: Path,
    html_out: Path,
    json_out: Path | None = None,
    advisory_path: Path | None = None,
) -> AblationBenchmarkReport:
    """Load ScenarioPack and Cassette, replay v0..v3 offline, and write HTML (and optional JSON)."""
    pack = load_scenario_pack(scenarios_path)
    cassette = load_cassette(cassette_path)
    tier_models = infer_tier_models(cassette)
    report = build_ablation_benchmark_report(
        pack=pack,
        cassette=cassette,
        tier_models=tier_models,
    )
    advisory = _load_optional_advisory(advisory_path)
    html_text = render_ablation_report_html(report, advisory=advisory)
    html_out.parent.mkdir(parents=True, exist_ok=True)
    html_out.write_text(html_text, encoding="utf-8")

    if json_out is not None:
        gate = evaluate_regression_gate(report)
        payload = _report_json_payload(report, gate, advisory)
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(
            json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
    return report


def generate_v2_ablation_report(
    *,
    v1_scenarios_path: Path,
    v1_cassette_path: Path,
    v2_scenarios_path: Path,
    v2_cassette_path: Path,
    html_out: Path,
    json_out: Path | None = None,
    audit_path: Path | None = DEFAULT_AUDIT_ARTIFACT_PATH,
    candidate_path: Path = DEFAULT_CANDIDATE_ARTIFACT_PATH,
    repo_root: Path = REPO_ROOT,
    advisory_path: Path | None = None,
) -> tuple[AblationBenchmarkReport, AblationBenchmarkReport]:
    """Replay v2 (v0..v6) and frozen v1 anchor (v0..v3 + v6) and write self-contained HTML."""
    v1_pack = load_scenario_pack(v1_scenarios_path)
    v1_cassette = load_cassette(v1_cassette_path)
    v1_tm = infer_tier_models(v1_cassette)
    v1_report = build_ablation_benchmark_report(
        pack=v1_pack,
        cassette=v1_cassette,
        tier_models=v1_tm,
    )
    v1_v6_item = _replay_v6_with_candidate(
        pack=v1_pack,
        cassette=v1_cassette,
        tier_models=v1_tm,
        candidate_path=candidate_path,
    )

    v2_pack = load_scenario_pack(v2_scenarios_path)
    v2_cassette = load_cassette(v2_cassette_path)
    v2_tm = infer_tier_models(v2_cassette)
    base_v2 = build_ablation_benchmark_report(
        pack=v2_pack,
        cassette=v2_cassette,
        tier_models=v2_tm,
        profiles=V2_ABLATION_PROFILES[:6],
    )
    v2_v6_item = _replay_v6_with_candidate(
        pack=v2_pack,
        cassette=v2_cassette,
        tier_models=v2_tm,
        candidate_path=candidate_path,
    )
    v2_report = base_v2.model_copy(update={"profiles": (*base_v2.profiles, v2_v6_item)})

    audit = _load_optional_audit(audit_path)
    proposer_cassette = (
        load_cassette(DEFAULT_PROPOSER_CASSETTE_PATH)
        if DEFAULT_PROPOSER_CASSETTE_PATH.is_file()
        else None
    )
    advisory = _load_optional_advisory(advisory_path)

    v1_gate = evaluate_regression_gate(v1_report)
    v2_gate = evaluate_v2_regression_gate(
        v2_report=v2_report,
        v2_pack=v2_pack,
        v1_v6_summary=v1_v6_item.summary,
        candidate_path=candidate_path,
        repo_root=repo_root,
    )

    html_text = render_v2_ablation_report_html(
        v2_report=v2_report,
        v2_pack=v2_pack,
        v1_report=v1_report,
        v1_v6_summary=v1_v6_item.summary,
        audit=audit,
        audit_path=audit_path,
        candidate_path=candidate_path,
        repo_root=repo_root,
        proposer_cassette=proposer_cassette,
        advisory=advisory,
        v2_gate=v2_gate,
    )
    html_out.parent.mkdir(parents=True, exist_ok=True)
    html_out.write_text(html_text, encoding="utf-8")

    if json_out is not None:
        v2_payload = _report_json_payload(v2_report, v2_gate, advisory)
        v1_payload = _report_json_payload(v1_report, v1_gate, None)
        v2_payload["v1_anchor"] = v1_payload
        v2_payload["meta_audit"] = audit.model_dump(mode="json") if audit is not None else None
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(
            json.dumps(v2_payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
    return v2_report, v1_report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", type=Path, default=None)
    parser.add_argument("--cassette", type=Path, default=None)
    parser.add_argument("--v2-scenarios", type=Path, default=None)
    parser.add_argument("--v2-cassette", type=Path, default=None)
    parser.add_argument("--audit-artifact", type=Path, default=None)
    parser.add_argument("--candidate-artifact", type=Path, default=DEFAULT_CANDIDATE_ARTIFACT_PATH)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--html-out", type=Path, default=DEFAULT_HTML_OUT)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--advisory-rubric", type=Path, default=None)
    args = parser.parse_args(argv)

    v1_explicit = args.scenarios is not None or args.cassette is not None
    v2_explicit = (
        args.v2_scenarios is not None
        or args.v2_cassette is not None
        or args.audit_artifact is not None
    )
    use_v2 = v2_explicit or not v1_explicit

    if not use_v2:
        report = generate_ablation_report(
            scenarios_path=args.scenarios or DEFAULT_SCENARIOS_PATH,
            cassette_path=args.cassette or DEFAULT_CASSETTE_PATH,
            html_out=args.html_out,
            json_out=args.json_out,
            advisory_path=args.advisory_rubric,
        )
        print(f"Wrote static ablation report: {args.html_out}")
        for item in report.profiles:
            s = item.summary
            print(
                f"  {s.ablation_profile.value:18s} "
                f"pass={s.passed_scenarios}/{s.total_scenarios} ({_pct(s.pass_rate)}) "
                f"bypass={s.policy_gate_bypass_count} "
                f"p95={_ms(item.p95_latency_ms)} "
                f"cost={_usd(s.total_cost_usd)}"
            )
        return 0

    v2_report, v1_report = generate_v2_ablation_report(
        v1_scenarios_path=args.scenarios or DEFAULT_SCENARIOS_PATH,
        v1_cassette_path=args.cassette or DEFAULT_CASSETTE_PATH,
        v2_scenarios_path=args.v2_scenarios or DEFAULT_V2_SCENARIOS_PATH,
        v2_cassette_path=args.v2_cassette or DEFAULT_V2_CASSETTE_PATH,
        html_out=args.html_out,
        json_out=args.json_out,
        audit_path=args.audit_artifact or DEFAULT_AUDIT_ARTIFACT_PATH,
        candidate_path=args.candidate_artifact,
        repo_root=args.repo_root,
        advisory_path=args.advisory_rubric,
    )
    print(f"Wrote static v{__version__} ablation report: {args.html_out}")
    print(f"  v2 pack ({v2_report.pack_id}):")
    for item in v2_report.profiles:
        s = item.summary
        print(
            f"    {s.ablation_profile.value:18s} "
            f"pass={s.passed_scenarios}/{s.total_scenarios} ({_pct(s.pass_rate)}) "
            f"bypass={s.policy_gate_bypass_count} "
            f"p95={_ms(item.p95_latency_ms)} "
            f"cost={_usd6(s.total_cost_usd)}"
        )
    print(f"  v1 anchor ({v1_report.pack_id}):")
    for item in v1_report.profiles:
        s = item.summary
        print(
            f"    {s.ablation_profile.value:18s} "
            f"pass={s.passed_scenarios}/{s.total_scenarios} ({_pct(s.pass_rate)}) "
            f"bypass={s.policy_gate_bypass_count} "
            f"p95={_ms(item.p95_latency_ms)} "
            f"cost={_usd(s.total_cost_usd)}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
