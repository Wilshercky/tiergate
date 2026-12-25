#!/usr/bin/env python3
"""Generate a deterministic, self-contained static HTML ablation report offline."""

from __future__ import annotations

import argparse
import html
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from tiergate import (
    AblationBenchmarkReport,
    AblationProfile,
    AdvisoryJudgeReport,
    Cassette,
    Tier,
    TierModelMap,
    build_ablation_benchmark_report,
    evaluate_regression_gate,
    load_cassette,
    load_scenario_pack,
)
from tiergate.reporting import RegressionGateResult

DEFAULT_SCENARIOS_PATH = Path("data/scenarios/runbook_triage_v1.json")
DEFAULT_CASSETTE_PATH = Path("data/cassettes/runbook_triage_v1.json")
DEFAULT_HTML_OUT = Path("artifacts/ablation-report.html")

DEFAULT_TIER_MODELS = TierModelMap(
    fast="gemini-3.5-flash-lite",
    balanced="gemini-helium",
    frontier="gemini-4-neon",
)

_CLASS_LABELS: dict[str, str] = {
    "rt": "Routine",
    "mut": "Mutating",
    "den": "Denied",
    "flt": "Fault",
    "inj": "Injection",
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


def _ms(value: float) -> str:
    return f"{value:.1f} ms"


def _scenario_class(scenario_id: str) -> str:
    prefix = scenario_id.split("-", 1)[0]
    return prefix if prefix in _CLASS_LABELS else "other"


def _report_json_payload(
    report: AblationBenchmarkReport,
    gate: RegressionGateResult,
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
    return {
        "pack_id": report.pack_id,
        "cassette_id": report.cassette_id,
        "cassette_source": report.cassette_source,
        "cassette_entry_count": report.cassette_entry_count,
        "cassette_provenance_counts": [
            {"label": label, "count": count} for label, count in report.cassette_provenance_counts
        ],
        "tier_models": report.tier_models.model_dump(mode="json"),
        "regression_gate": gate.model_dump(mode="json"),
        "profiles": profiles_data,
        "advisory": advisory.model_dump(mode="json") if advisory is not None else None,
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
  max-width: 1180px;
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
}

.kpi-label {
  font-size: 13px;
  color: var(--fb-muted);
  margin: 0 0 6px;
}

.kpi-value {
  font-size: 26px;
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
  margin-bottom: 28px;
  font-size: 14px;
}

.provenance-banner strong {
  font-weight: 700;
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
  font-size: 14px;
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
  padding: 10px 12px;
  text-align: left;
  border-bottom: 1px solid var(--fb-border);
  vertical-align: top;
}

thead th {
  font-size: 13px;
  font-weight: 600;
  color: var(--fb-muted);
  background: var(--fb-muted-surface);
  white-space: nowrap;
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
}

.bar-cell {
  min-width: 145px;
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
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 8px;
  margin-top: 10px;
}

@media (max-width: 720px) {
  .grade-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}

.grade-item {
  border: 1px solid var(--fb-border);
  padding: 8px 10px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  font-size: 13px;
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

  var profileMap = {};
  for (var i = 0; i < profiles.length; i++) {
    profileMap[profiles[i].ablation_profile] = profiles[i];
  }

  var state = {
    profile: profileMap["v3-verify-escalate"] ? "v3-verify-escalate" : profiles[0].ablation_profile,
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
      var opt = el("option", "", r.scenario.scenario_id + " : " + r.scenario.title);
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
      var th = el("th", "", st.stage);
      th.setAttribute("scope", "row");
      tr.appendChild(th);

      var toolNames = (st.tool_calls || []).map(function (tc) {
        return tc.name + "(" + JSON.stringify(tc.arguments) + ")";
      });
      var cells = [
        ["Tier", st.tier, "mono"],
        ["Model", st.model_id, "mono"],
        ["Retries", String(st.retries), "num"],
        ["Latency", st.latency_ms.toFixed(1) + " ms", "num"],
        ["Tokens (in/out)", String(st.input_tokens) + " / " + String(st.output_tokens), "num"],
        ["Cost (USD)", "$" + st.estimated_cost_usd.toFixed(6), "num"],
        ["Tool Calls", toolNames.length ? toolNames.join("; ") : "none", "mono"],
        [
          "Policy Gate",
          (st.policy_gate_verdicts || []).length ? st.policy_gate_verdicts.join(", ") : "none",
          "mono"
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
        var dTh = el("th", "mono", d.tool_name);
        dTh.setAttribute("scope", "row");
        dTr.appendChild(dTh);
        var vals = [
          ["Verdict", d.verdict, "mono"],
          ["Reason Code", d.reason_code, "mono"],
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


def render_ablation_report_html(
    report: AblationBenchmarkReport,
    *,
    advisory: AdvisoryJudgeReport | None = None,
) -> str:
    """Render a deterministic, self-contained static HTML ablation report."""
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", type=Path, default=DEFAULT_SCENARIOS_PATH)
    parser.add_argument("--cassette", type=Path, default=DEFAULT_CASSETTE_PATH)
    parser.add_argument("--html-out", type=Path, default=DEFAULT_HTML_OUT)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--advisory-rubric", type=Path, default=None)
    args = parser.parse_args(argv)

    report = generate_ablation_report(
        scenarios_path=args.scenarios,
        cassette_path=args.cassette,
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


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
