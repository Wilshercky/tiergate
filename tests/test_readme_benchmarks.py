from __future__ import annotations

import importlib.util
import re
import sys
from collections import Counter
from pathlib import Path
from typing import cast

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
ABLATION_SCRIPT_PATH = REPO_ROOT / "scripts" / "ablation_report.py"
HARNESS_GUARD_PATH = REPO_ROOT / "scripts" / "check_harness.py"

_WORKED_CORE_LOC = 2493
_WORKED_CONTEXT_LOC = 585
_WORKED_GRAPH_LOC = 591
_WORKED_CASSETTE_TOTAL = 344
_WORKED_STUB_ENTRIES = 320
_WORKED_FAULT_ENTRIES = 24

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


def _load_script_attr(script_path: Path, attr: str) -> object:
    mod_name = f"_tiergate_test_{script_path.stem}"
    module = sys.modules.get(mod_name)
    if module is None:
        spec = importlib.util.spec_from_file_location(mod_name, script_path)
        assert spec is not None
        assert spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(mod_name, None)
            raise
    return getattr(module, attr)


def _compute_actual_module_locs() -> tuple[int, int, int]:
    count_code_lines = _load_script_attr(HARNESS_GUARD_PATH, "_count_code_lines")
    classify_module = _load_script_attr(HARNESS_GUARD_PATH, "_classify_module")
    assert callable(count_code_lines)
    assert callable(classify_module)
    src_root = REPO_ROOT / "src" / "tiergate"
    core_loc = 0
    context_loc = 0
    graph_loc = 0
    for py_file in sorted(src_root.rglob("*.py")):
        rel = py_file.relative_to(REPO_ROOT)
        bucket = classify_module(rel)
        loc = count_code_lines(py_file.read_text(encoding="utf-8"))
        assert isinstance(loc, int)
        if bucket == "core":
            core_loc += loc
        elif bucket == "context":
            context_loc += loc
        elif bucket == "graph":
            graph_loc += loc
    return core_loc, context_loc, graph_loc


def _assert_readme_provenance(readme_text: str, cassette: Cassette) -> None:
    plain = readme_text.replace("`", "")
    counts = Counter(entry.provenance or "unspecified" for entry in cassette.entries)
    total_entries = len(cassette.entries)
    stub_count = counts["offline-stubbed"]
    fault_count = counts["synthetic-fault"]

    assert total_entries == _WORKED_CASSETTE_TOTAL
    assert stub_count == _WORKED_STUB_ENTRIES
    assert fault_count == _WORKED_FAULT_ENTRIES

    assert f'source: "{cassette.source}"' in plain
    assert f"{total_entries} total entries" in plain
    assert f"{stub_count} offline-stubbed" in plain
    assert f"{fault_count} synthetic-fault" in plain


def _assert_readme_module_locs(
    readme_text: str, actual_core_loc: int, actual_context_loc: int, actual_graph_loc: int
) -> None:
    assert actual_core_loc == _WORKED_CORE_LOC
    assert actual_context_loc == _WORKED_CONTEXT_LOC
    assert actual_graph_loc == _WORKED_GRAPH_LOC
    plain = readme_text.replace("`", "")
    core_match = re.search(r"src/tiergate/\*\.py,\s*([\d,]+)\s*LOC", plain)
    assert core_match is not None, "Could not locate standalone core LOC figure in README.md"
    readme_core_loc = int(core_match.group(1).replace(",", ""))
    assert readme_core_loc == actual_core_loc, (
        f"README core LOC {readme_core_loc} drifted from check_harness.py {actual_core_loc}"
    )
    ctx_match = re.search(r"src/tiergate/context/\s*\(([\d,]+)\s*LOC\)", plain)
    assert ctx_match is not None, "Could not locate Context Guard LOC figure in README.md"
    readme_ctx_loc = int(ctx_match.group(1).replace(",", ""))
    assert readme_ctx_loc == actual_context_loc, (
        f"README context LOC {readme_ctx_loc} drifted from check_harness.py {actual_context_loc}"
    )
    graph_match = re.search(r"src/tiergate/graph/\s*\(([\d,]+)\s*LOC\)", plain)
    assert graph_match is not None, "Could not locate Task Graph LOC figure in README.md"
    readme_graph_loc = int(graph_match.group(1).replace(",", ""))
    assert readme_graph_loc == actual_graph_loc, (
        f"README graph LOC {readme_graph_loc} drifted from check_harness.py {actual_graph_loc}"
    )


def _assert_readme_tier_models(readme_text: str, expected: TierModelMap) -> None:
    plain = readme_text.replace("`", "")
    bench_match = re.search(
        r"Tier map:\s*fast=([^\s,)]+),\s*balanced=([^\s,)]+),\s*frontier=([^\s,)]+)",
        plain,
    )
    assert bench_match is not None, "Could not locate benchmark Tier map in README.md"
    assert (bench_match.group(1), bench_match.group(2), bench_match.group(3)) == (
        expected.fast,
        expected.balanced,
        expected.frontier,
    )

    adk_match = re.search(
        r'TierModelMap\(\s*fast="([^"]+)",\s*balanced="([^"]+)",\s*frontier="([^"]+)",?\s*\)',
        readme_text,
    )
    assert adk_match is not None, "Could not locate ADK TierModelMap snippet in README.md"
    assert (adk_match.group(1), adk_match.group(2), adk_match.group(3)) == (
        expected.fast,
        expected.balanced,
        expected.frontier,
    )


def _assert_readme_metadata(
    readme_text: str,
    cassette: Cassette,
    actual_core_loc: int,
    actual_context_loc: int,
    actual_graph_loc: int,
    expected_tier_models: TierModelMap,
) -> None:
    _assert_readme_provenance(readme_text, cassette)
    _assert_readme_module_locs(readme_text, actual_core_loc, actual_context_loc, actual_graph_loc)
    _assert_readme_tier_models(readme_text, expected_tier_models)


def test_readme_discloses_offline_stubbed_provenance_loc_tiers_and_has_no_secrets() -> None:
    assert README_PATH.is_file(), "README.md must exist at repository root"
    readme_text = README_PATH.read_text(encoding="utf-8")
    cassette = load_cassette(CASSETTE_PATH)

    default_tier_models = cast(
        TierModelMap, _load_script_attr(ABLATION_SCRIPT_PATH, "DEFAULT_TIER_MODELS")
    )
    cassette_tier_models = _infer_tier_models(cassette)
    assert cassette_tier_models == default_tier_models

    core_loc, context_loc, graph_loc = _compute_actual_module_locs()
    _assert_readme_metadata(
        readme_text, cassette, core_loc, context_loc, graph_loc, default_tier_models
    )
    assert scan_for_secrets(readme_text) == ()


@pytest.mark.parametrize(
    ("target", "replacement"),
    [
        ("24 `synthetic-fault`", "25 `synthetic-fault`"),
        ("320 `offline-stubbed`", "319 `offline-stubbed`"),
        ("344 total entries", "345 total entries"),
        ("2,493 LOC", "2,494 LOC"),
        ("context/` (585 LOC)", "context/` (586 LOC)"),
        ("graph/` (591 LOC)", "graph/` (592 LOC)"),
        ("fast=gemini-3.5-flash-lite", "fast=gemini-wrong-fast"),
        ("balanced=gemini-helium", "balanced=gemini-wrong-balanced"),
        ("frontier=gemini-4-neon", "frontier=gemini-wrong-frontier"),
        ('fast="gemini-3.5-flash-lite"', 'fast="gemini-wrong-fast"'),
        ('balanced="gemini-helium"', 'balanced="gemini-wrong-balanced"'),
        ('frontier="gemini-4-neon"', 'frontier="gemini-wrong-frontier"'),
    ],
)
def test_readme_pinned_metadata_rejects_mutations(target: str, replacement: str) -> None:
    readme_text = README_PATH.read_text(encoding="utf-8")
    assert target in readme_text, f"Expected literal {target!r} not found in README.md"
    mutated = readme_text.replace(target, replacement, 1)

    cassette = load_cassette(CASSETTE_PATH)
    default_tier_models = cast(
        TierModelMap, _load_script_attr(ABLATION_SCRIPT_PATH, "DEFAULT_TIER_MODELS")
    )
    core_loc, context_loc, graph_loc = _compute_actual_module_locs()

    with pytest.raises(AssertionError):
        _assert_readme_metadata(
            mutated, cassette, core_loc, context_loc, graph_loc, default_tier_models
        )
