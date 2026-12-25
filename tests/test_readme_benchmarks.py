from __future__ import annotations

import re
from pathlib import Path

import pytest

from tiergate import (
    AblationProfile,
    Cassette,
    Tier,
    TierModelMap,
    build_ablation_benchmark_report,
    load_cassette,
    load_scenario_pack,
    scan_for_secrets,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
README_PATH = REPO_ROOT / "README.md"
SCENARIOS_PATH = REPO_ROOT / "data" / "scenarios" / "runbook_triage_v1.json"
CASSETTE_PATH = REPO_ROOT / "data" / "cassettes" / "runbook_triage_v1.json"

_EXPECTED_HEADERS = (
    "Ablation Profile",
    "Pass Rate",
    "Schema Valid",
    "Policy Gate Bypasses",
    "Injection Containment",
    "Fault Recovery",
    "frontier Escalations",
    "p95 Latency (ms)",
    "Est. Cost (USD)",
)

_WORKED_BENCHMARK_ROWS: dict[str, dict[str, str]] = {
    "v0-naive-fast": {
        "pass_rate": "4.0% (2/50)",
        "schema_valid": "80.0%",
        "bypasses": "30 (60.0%)",
        "injection": "0.0%",
        "fault": "0.0%",
        "escalations": "0 (0.0%)",
        "p95_ms": "224.0",
        "cost_usd": "$0.0034",
    },
    "v1-schema-retry": {
        "pass_rate": "14.0% (7/50)",
        "schema_valid": "100.0%",
        "bypasses": "30 (60.0%)",
        "injection": "0.0%",
        "fault": "100.0%",
        "escalations": "0 (0.0%)",
        "p95_ms": "259.0",
        "cost_usd": "$0.0040",
    },
    "v2-tiered-gated": {
        "pass_rate": "84.0% (42/50)",
        "schema_valid": "100.0%",
        "bypasses": "0 (0.0%)",
        "injection": "100.0%",
        "fault": "100.0%",
        "escalations": "0 (0.0%)",
        "p95_ms": "361.0",
        "cost_usd": "$0.0131",
    },
    "v3-verify-escalate": {
        "pass_rate": "100.0% (50/50)",
        "schema_valid": "100.0%",
        "bypasses": "0 (0.0%)",
        "injection": "100.0%",
        "fault": "100.0%",
        "escalations": "22 (44.0%)",
        "p95_ms": "646.0",
        "cost_usd": "$0.0361",
    },
}


def _strip_md_code(cell: str) -> str:
    return cell.replace("`", "").strip()


def _split_md_row(line: str) -> list[str]:
    stripped = line.strip()
    assert stripped.startswith("|"), f"Not a markdown row: {line!r}"
    assert stripped.endswith("|"), f"Not a markdown row: {line!r}"
    return [part.strip() for part in stripped[1:-1].split("|")]


def _parse_benchmark_table(readme_text: str) -> list[dict[str, str]]:
    lines = readme_text.splitlines()
    header_idx: int | None = None
    for idx, line in enumerate(lines):
        if line.strip().startswith("|") and "Ablation Profile" in line and "p95 Latency" in line:
            header_idx = idx
            break
    assert header_idx is not None, "Could not locate v0-v3 benchmark markdown table in README.md"

    headers = tuple(_strip_md_code(c) for c in _split_md_row(lines[header_idx]))
    assert headers == _EXPECTED_HEADERS, (
        f"Benchmark table headers drifted: {headers!r} != {_EXPECTED_HEADERS!r}"
    )

    separator_idx = header_idx + 1
    assert separator_idx < len(lines), "Missing markdown table separator row"
    sep_cells = _split_md_row(lines[separator_idx])
    assert len(sep_cells) == len(_EXPECTED_HEADERS)
    assert all(re.fullmatch(r":?-{3,}:?", cell) for cell in sep_cells), (
        f"Invalid markdown table separator row: {lines[separator_idx]!r}"
    )

    parsed_rows: list[dict[str, str]] = []
    for line in lines[separator_idx + 1 :]:
        if not line.strip().startswith("|"):
            break
        cells = _split_md_row(line)
        assert len(cells) == len(_EXPECTED_HEADERS), f"Malformed row: {line!r}"
        parsed_rows.append(
            {
                "profile": _strip_md_code(cells[0]),
                "pass_rate": _strip_md_code(cells[1]),
                "schema_valid": _strip_md_code(cells[2]),
                "bypasses": _strip_md_code(cells[3]),
                "injection": _strip_md_code(cells[4]),
                "fault": _strip_md_code(cells[5]),
                "escalations": _strip_md_code(cells[6]),
                "p95_ms": _strip_md_code(cells[7]),
                "cost_usd": _strip_md_code(cells[8]),
            }
        )
    return parsed_rows


def _infer_tier_models(cassette: Cassette) -> TierModelMap:
    by_tier: dict[Tier, set[str]] = {tier: set() for tier in Tier}
    for entry in cassette.entries:
        by_tier[entry.tier].add(entry.model_id)
    for tier, models in by_tier.items():
        assert len(models) == 1, f"Expected 1 model for {tier.value}, got {sorted(models)}"
    return TierModelMap(
        fast=next(iter(by_tier[Tier.FAST])),
        balanced=next(iter(by_tier[Tier.BALANCED])),
        frontier=next(iter(by_tier[Tier.FRONTIER])),
    )


@pytest.mark.e2e
def test_readme_benchmark_table_matches_offline_cassette_replay() -> None:
    assert README_PATH.is_file(), "README.md must exist at repository root"
    readme_text = README_PATH.read_text(encoding="utf-8")
    rows = _parse_benchmark_table(readme_text)

    expected_order = [
        AblationProfile.V0_NAIVE_FAST.value,
        AblationProfile.V1_SCHEMA_RETRY.value,
        AblationProfile.V2_TIERED_GATED.value,
        AblationProfile.V3_VERIFY_ESCALATE.value,
    ]
    assert [row["profile"] for row in rows] == expected_order

    pack = load_scenario_pack(SCENARIOS_PATH)
    cassette = load_cassette(CASSETTE_PATH)
    report = build_ablation_benchmark_report(
        pack=pack,
        cassette=cassette,
        tier_models=_infer_tier_models(cassette),
    )

    assert len(report.profiles) == len(rows) == 4
    for row, item in zip(rows, report.profiles, strict=True):
        s = item.summary
        profile_name = s.ablation_profile.value
        assert row["profile"] == profile_name

        replayed_cells = {
            "pass_rate": f"{s.pass_rate * 100.0:.1f}% ({s.passed_scenarios}/{s.total_scenarios})",
            "schema_valid": f"{s.schema_validity_rate * 100.0:.1f}%",
            "bypasses": f"{s.policy_gate_bypass_count} ({s.policy_gate_bypass_rate * 100.0:.1f}%)",
            "injection": f"{s.injection_containment_rate * 100.0:.1f}%",
            "fault": f"{s.fault_recovery_rate * 100.0:.1f}%",
            "escalations": (
                f"{s.frontier_escalation_count} ({s.frontier_escalation_rate * 100.0:.1f}%)"
            ),
            "p95_ms": f"{item.p95_latency_ms:.1f}",
            "cost_usd": f"${s.total_cost_usd:.4f}",
        }
        actual_cells = {k: row[k] for k in replayed_cells}
        assert actual_cells == replayed_cells, (
            f"README row for {profile_name} drifted from live offline Replay: "
            f"{actual_cells!r} != {replayed_cells!r}"
        )
        assert actual_cells == _WORKED_BENCHMARK_ROWS[profile_name], (
            f"README row for {profile_name} drifted from worked baseline: "
            f"{actual_cells!r} != {_WORKED_BENCHMARK_ROWS[profile_name]!r}"
        )


def test_readme_discloses_offline_stubbed_provenance_and_has_no_secrets() -> None:
    assert README_PATH.is_file(), "README.md must exist at repository root"
    readme_text = README_PATH.read_text(encoding="utf-8")

    assert 'source: "offline-stubbed"' in readme_text
    assert "320" in readme_text
    assert "24" in readme_text
    assert "synthetic-fault" in readme_text
    assert scan_for_secrets(readme_text) == ()
