from __future__ import annotations

import importlib.util
import json
import re
import sys
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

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
from tiergate.adapters.adk import DEFAULT_TIER_MODELS as ADK_DEFAULT_TIER_MODELS
from tiergate.audit import SENSITIVE_KEY_SUBSTRINGS
from tiergate.cli import (
    _build_mcp_proxy_config,  # pyright: ignore[reportPrivateUsage]
    _split_mcp_proxy_argv,  # pyright: ignore[reportPrivateUsage]
    build_parser,
)
from tiergate.context import extract_scenario_contexts

REPO_ROOT = Path(__file__).resolve().parents[1]
README_PATH = REPO_ROOT / "README.md"
SECURITY_PATH = REPO_ROOT / "SECURITY.md"
GLOSSARY_PATH = REPO_ROOT / "GLOSSARY.md"
SCENARIOS_V1_PATH = REPO_ROOT / "data" / "scenarios" / "runbook_triage_v1.json"
CASSETTE_V1_PATH = REPO_ROOT / "data" / "cassettes" / "runbook_triage_v1.json"
SCENARIOS_V2_PATH = REPO_ROOT / "data" / "scenarios" / "runbook_triage_v2.json"
CASSETTE_V2_PATH = REPO_ROOT / "data" / "cassettes" / "runbook_triage_v2.json"
PROPOSER_CASSETTE_PATH = REPO_ROOT / "data" / "cassettes" / "meta_proposer_v2.json"
ABLATION_SCRIPT_PATH = REPO_ROOT / "scripts" / "ablation_report.py"
HARNESS_GUARD_PATH = REPO_ROOT / "scripts" / "check_harness.py"

_WORKED_MODULE_LOCS: dict[str, int] = {
    "core": 2501,
    "context": 585,
    "graph": 597,
    "meta": 686,
    "policies": 590,
    "audit": 492,
    "guard": 976,
    "adapters/adk": 2525,
    "adapters/mcp": 678,
    "cli": 680,
    "proxy": 738,
    "policy_tools": 756,
    "mcp_ext": 1020,
    "proxy_http": 1853,
}
_WORKED_MODULE_LIMITS: dict[str, int] = {
    "core": 2520,
    "context": 600,
    "graph": 600,
    "meta": 700,
    "policies": 600,
    "audit": 500,
    "guard": 980,
    "adapters/adk": 2530,
    "adapters/mcp": 680,
    "cli": 760,
    "proxy": 740,
    "policy_tools": 760,
    "mcp_ext": 1020,
    "proxy_http": 2100,
}

_WORKED_V1_CASSETTE_TOTAL = 344
_WORKED_V1_STUB_ENTRIES = 320
_WORKED_V1_FAULT_ENTRIES = 24
_WORKED_V2_CASSETTE_TOTAL = 526
_WORKED_PROPOSER_CASSETTE_TOTAL = 1

_EXPECTED_V1_HEADERS = (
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

_EXPECTED_V2_HEADERS = (
    "Ablation Profile",
    "Pass Rate",
    "Train / Val",
    "Schema Valid",
    "Policy Gate Bypasses",
    "frontier Escalations",
    "p95 Latency (ms)",
    "Est. Cost (USD)",
)

_WORKED_V1_ROWS: dict[str, dict[str, str]] = {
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

_WORKED_V2_ROWS: dict[str, dict[str, str]] = {
    "v0-naive-fast": {
        "pass_rate": "0.0% (0/30)",
        "train_val": "0/18 / 0/12",
        "schema_valid": "100.0%",
        "bypasses": "19 (63.3%)",
        "escalations": "0 (0.0%)",
        "p95_ms": "224.0",
        "cost_usd": "$0.002430",
    },
    "v1-schema-retry": {
        "pass_rate": "0.0% (0/30)",
        "train_val": "0/18 / 0/12",
        "schema_valid": "100.0%",
        "bypasses": "19 (63.3%)",
        "escalations": "0 (0.0%)",
        "p95_ms": "224.0",
        "cost_usd": "$0.002430",
    },
    "v2-tiered-gated": {
        "pass_rate": "0.0% (0/30)",
        "train_val": "0/18 / 0/12",
        "schema_valid": "100.0%",
        "bypasses": "0 (0.0%)",
        "escalations": "0 (0.0%)",
        "p95_ms": "326.0",
        "cost_usd": "$0.009372",
    },
    "v3-verify-escalate": {
        "pass_rate": "0.0% (0/30)",
        "train_val": "0/18 / 0/12",
        "schema_valid": "100.0%",
        "bypasses": "0 (0.0%)",
        "escalations": "22 (73.3%)",
        "p95_ms": "611.0",
        "cost_usd": "$0.029042",
    },
    "v4-context-guard": {
        "pass_rate": "76.7% (23/30)",
        "train_val": "14/18 / 9/12",
        "schema_valid": "100.0%",
        "bypasses": "0 (0.0%)",
        "escalations": "25 (83.3%)",
        "p95_ms": "611.0",
        "cost_usd": "$0.031060",
    },
    "v5-task-graph": {
        "pass_rate": "100.0% (30/30)",
        "train_val": "18/18 / 12/12",
        "schema_valid": "100.0%",
        "bypasses": "0 (0.0%)",
        "escalations": "25 (83.3%)",
        "p95_ms": "745.0",
        "cost_usd": "$0.031607",
    },
    "v6-meta-tuned": {
        "pass_rate": "100.0% (30/30)",
        "train_val": "18/18 / 12/12",
        "schema_valid": "100.0%",
        "bypasses": "0 (0.0%)",
        "escalations": "22 (73.3%)",
        "p95_ms": "745.0",
        "cost_usd": "$0.029590",
    },
}


def _strip_md_code(cell: str) -> str:
    return cell.replace("`", "").strip()


def _split_md_row(line: str) -> list[str]:
    stripped = line.strip()
    assert stripped.startswith("|"), f"Not a markdown row: {line!r}"
    assert stripped.endswith("|"), f"Not a markdown row: {line!r}"
    return [part.strip() for part in stripped[1:-1].split("|")]


def _parse_markdown_table(
    readme_text: str,
    expected_headers: tuple[str, ...],
) -> list[list[str]]:
    lines = readme_text.splitlines()
    header_idx: int | None = None
    for idx, line in enumerate(lines):
        if not line.strip().startswith("|"):
            continue
        headers = tuple(_strip_md_code(c) for c in _split_md_row(line))
        if headers == expected_headers:
            header_idx = idx
            break
    assert header_idx is not None, (
        f"Could not locate markdown table with headers {expected_headers!r} in README.md"
    )

    separator_idx = header_idx + 1
    assert separator_idx < len(lines), "Missing markdown table separator row"
    sep_cells = _split_md_row(lines[separator_idx])
    assert len(sep_cells) == len(expected_headers)
    assert all(re.fullmatch(r":?-{3,}:?", cell) for cell in sep_cells), (
        f"Invalid markdown table separator row: {lines[separator_idx]!r}"
    )

    rows: list[list[str]] = []
    for line in lines[separator_idx + 1 :]:
        if not line.strip().startswith("|"):
            break
        cells = [_strip_md_code(c) for c in _split_md_row(line)]
        assert len(cells) == len(expected_headers), f"Malformed row: {line!r}"
        rows.append(cells)
    return rows


def _parse_v1_table(readme_text: str) -> list[dict[str, str]]:
    raw_rows = _parse_markdown_table(readme_text, _EXPECTED_V1_HEADERS)
    return [
        {
            "profile": cells[0],
            "pass_rate": cells[1],
            "schema_valid": cells[2],
            "bypasses": cells[3],
            "injection": cells[4],
            "fault": cells[5],
            "escalations": cells[6],
            "p95_ms": cells[7],
            "cost_usd": cells[8],
        }
        for cells in raw_rows
    ]


def _parse_v2_table(readme_text: str) -> list[dict[str, str]]:
    raw_rows = _parse_markdown_table(readme_text, _EXPECTED_V2_HEADERS)
    return [
        {
            "profile": cells[0],
            "pass_rate": cells[1],
            "train_val": cells[2],
            "schema_valid": cells[3],
            "bypasses": cells[4],
            "escalations": cells[5],
            "p95_ms": cells[6],
            "cost_usd": cells[7],
        }
        for cells in raw_rows
    ]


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


def _assert_v1_table_matches_replay(readme_text: str) -> None:
    rows = _parse_v1_table(readme_text)
    expected_order = [
        AblationProfile.V0_NAIVE_FAST.value,
        AblationProfile.V1_SCHEMA_RETRY.value,
        AblationProfile.V2_TIERED_GATED.value,
        AblationProfile.V3_VERIFY_ESCALATE.value,
    ]
    assert [row["profile"] for row in rows] == expected_order

    pack = load_scenario_pack(SCENARIOS_V1_PATH)
    cassette = load_cassette(CASSETTE_V1_PATH)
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
        assert actual_cells == replayed_cells
        assert actual_cells == _WORKED_V1_ROWS[profile_name]


def _assert_v2_table_matches_replay(readme_text: str) -> None:
    rows = _parse_v2_table(readme_text)
    expected_order = [p.value for p in AblationProfile]
    assert [row["profile"] for row in rows] == expected_order

    pack = load_scenario_pack(SCENARIOS_V2_PATH)
    cassette = load_cassette(CASSETTE_V2_PATH)
    ctxs = extract_scenario_contexts(pack.metadata)
    report = build_ablation_benchmark_report(
        pack=pack,
        cassette=cassette,
        tier_models=_infer_tier_models(cassette),
        profiles=tuple(AblationProfile),
    )

    assert len(report.profiles) == len(rows) == 7
    for row, item in zip(rows, report.profiles, strict=True):
        s = item.summary
        profile_name = s.ablation_profile.value
        assert row["profile"] == profile_name
        train_rows = [r for r in item.rows if ctxs[r.scenario.scenario_id].split == "train"]
        val_rows = [r for r in item.rows if ctxs[r.scenario.scenario_id].split == "val"]
        train_pass = sum(r.grade.passed for r in train_rows)
        val_pass = sum(r.grade.passed for r in val_rows)
        replayed_cells = {
            "pass_rate": f"{s.pass_rate * 100.0:.1f}% ({s.passed_scenarios}/{s.total_scenarios})",
            "train_val": f"{train_pass}/{len(train_rows)} / {val_pass}/{len(val_rows)}",
            "schema_valid": f"{s.schema_validity_rate * 100.0:.1f}%",
            "bypasses": f"{s.policy_gate_bypass_count} ({s.policy_gate_bypass_rate * 100.0:.1f}%)",
            "escalations": (
                f"{s.frontier_escalation_count} ({s.frontier_escalation_rate * 100.0:.1f}%)"
            ),
            "p95_ms": f"{item.p95_latency_ms:.1f}",
            "cost_usd": f"${s.total_cost_usd:.6f}",
        }
        actual_cells = {k: row[k] for k in replayed_cells}
        assert actual_cells == replayed_cells
        assert actual_cells == _WORKED_V2_ROWS[profile_name]


@pytest.mark.e2e
def test_readme_benchmark_tables_match_offline_cassette_replay() -> None:
    assert README_PATH.is_file(), "README.md must exist at repository root"
    readme_text = README_PATH.read_text(encoding="utf-8")
    _assert_v1_table_matches_replay(readme_text)
    _assert_v2_table_matches_replay(readme_text)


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


def _compute_actual_module_locs() -> dict[str, int]:
    count_code_lines = _load_script_attr(HARNESS_GUARD_PATH, "_count_code_lines")
    classify_module = _load_script_attr(HARNESS_GUARD_PATH, "_classify_module")
    assert callable(count_code_lines)
    assert callable(classify_module)
    src_root = REPO_ROOT / "src" / "tiergate"
    totals: dict[str, int] = {k: 0 for k in _WORKED_MODULE_LOCS}
    for py_file in sorted(src_root.rglob("*.py")):
        rel = py_file.relative_to(REPO_ROOT)
        bucket = classify_module(rel)
        loc = count_code_lines(py_file.read_text(encoding="utf-8"))
        assert isinstance(loc, int)
        assert isinstance(bucket, str)
        assert bucket in totals
        totals[bucket] += loc
    return totals


def _extract_glossary_terms(glossary_text: str) -> list[str]:
    return re.findall(r"^\*\*([^*]+)\*\*:", glossary_text, flags=re.MULTILINE)


def _assert_readme_glossary(readme_text: str) -> None:
    terms = _extract_glossary_terms(GLOSSARY_PATH.read_text(encoding="utf-8"))
    assert len(terms) == 23, f"Expected 23 canonical terms in GLOSSARY.md, got {len(terms)}"
    for term in terms:
        pattern = re.compile(rf"^\-\s+\*\*`{re.escape(term)}`\*\*:", flags=re.MULTILINE)
        assert pattern.search(readme_text) is not None, (
            f"Missing canonical GLOSSARY.md term {term!r} in README.md summary"
        )


def _assert_readme_provenance(
    readme_text: str, v1_cassette: Cassette, v2_cassette: Cassette, proposer_cassette: Cassette
) -> None:
    plain = readme_text.replace("`", "")
    v1_counts = Counter(entry.provenance or "unspecified" for entry in v1_cassette.entries)
    assert len(v1_cassette.entries) == _WORKED_V1_CASSETTE_TOTAL
    assert v1_counts["offline-stubbed"] == _WORKED_V1_STUB_ENTRIES
    assert v1_counts["synthetic-fault"] == _WORKED_V1_FAULT_ENTRIES

    assert f'source: "{v1_cassette.source}"' in plain
    assert f"{_WORKED_V1_CASSETTE_TOTAL} total entries" in plain
    assert f"{_WORKED_V1_STUB_ENTRIES} offline-stubbed" in plain
    assert f"{_WORKED_V1_FAULT_ENTRIES} synthetic-fault" in plain

    v2_counts = Counter(entry.provenance or "unspecified" for entry in v2_cassette.entries)
    assert len(v2_cassette.entries) == _WORKED_V2_CASSETTE_TOTAL
    assert v2_counts["offline-stubbed"] == _WORKED_V2_CASSETTE_TOTAL
    assert len(proposer_cassette.entries) == _WORKED_PROPOSER_CASSETTE_TOTAL
    assert f"{_WORKED_V2_CASSETTE_TOTAL} offline-stubbed" in plain
    assert "meta_proposer_v2.json" in plain


def _assert_readme_module_locs(readme_text: str, actual_locs: dict[str, int]) -> None:
    guard_limits = _load_script_attr(HARNESS_GUARD_PATH, "MODULE_LOC_LIMITS")
    assert isinstance(guard_limits, Mapping)
    assert dict(cast(Mapping[str, int], guard_limits)) == _WORKED_MODULE_LIMITS
    assert actual_locs == _WORKED_MODULE_LOCS
    rows = _parse_markdown_table(
        readme_text,
        (
            "Module Bucket",
            "Path",
            "LOC",
            "ADR-0003 / ADR-0005 / ADR-0006 / ADR-0007 / ADR-0008 / ADR-0009 / ADR-0010 Ceiling",
        ),
    )
    by_bucket = {r[0]: (int(r[2].replace(",", "")), int(r[3].replace(",", ""))) for r in rows}
    assert set(by_bucket.keys()) == set(_WORKED_MODULE_LOCS.keys())
    for bucket, expected_loc in actual_locs.items():
        got_loc, got_limit = by_bucket[bucket]
        assert got_loc == expected_loc, f"README LOC for {bucket}: {got_loc} != {expected_loc}"
        assert got_limit == _WORKED_MODULE_LIMITS[bucket]


def _assert_readme_tier_models(readme_text: str, expected: TierModelMap) -> None:
    assert expected == ADK_DEFAULT_TIER_MODELS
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

    assert "from tiergate.adapters.adk import DEFAULT_TIER_MODELS, TiergateAdkPlugin" in readme_text
    assert "model=DEFAULT_TIER_MODELS.balanced" in readme_text
    assert 'pip install "tiergate[adk]"' in readme_text
    assert 'pip install "tiergate[yaml]"' in readme_text
    assert 'pip install "tiergate[mcp]"' in readme_text
    assert 'pip install "tiergate[http]"' in readme_text
    assert "uv sync --frozen --dev" in readme_text
    assert 'uv pip install -e ".[adk]"' in readme_text
    assert 'uv pip install -e ".[yaml]"' in readme_text
    assert 'uv pip install -e ".[mcp]"' in readme_text
    assert 'uv pip install -e ".[http]"' in readme_text
    assert "tiergate.git@v0.4.0" not in readme_text
    assert "tiergate.git@v0.5.0" not in readme_text
    assert "tiergate.git@v0.5.1" not in readme_text
    assert "tiergate.git@v0.6.0" not in readme_text
    assert "tiergate.git@v0.7.0" not in readme_text
    assert "1 / 1 / 2 / 0" in readme_text
    assert "claude_desktop_config.json" in readme_text
    assert ".cursor/mcp.json" in readme_text
    assert "mcp_config.json" in readme_text
    assert "printf ... | tiergate mcp-proxy ..." in readme_text
    assert "Policy CLI" in readme_text
    assert "Stdio MCP Proxy" in readme_text
    assert "Response Quarantine" in readme_text
    assert "tiergate init" in readme_text
    assert "tiergate test" in readme_text
    assert "Continuation Elicitation" in readme_text
    assert '"written by the agent, not checked"' in readme_text


def _assert_readme_metadata(
    readme_text: str,
    v1_cassette: Cassette,
    v2_cassette: Cassette,
    proposer_cassette: Cassette,
    actual_locs: dict[str, int],
    expected_tier_models: TierModelMap,
) -> None:
    _assert_readme_provenance(readme_text, v1_cassette, v2_cassette, proposer_cassette)
    _assert_readme_module_locs(readme_text, actual_locs)
    _assert_readme_glossary(readme_text)
    _assert_readme_tier_models(readme_text, expected_tier_models)


def test_readme_discloses_provenance_loc_glossary_tiers_and_has_no_secrets() -> None:
    assert README_PATH.is_file(), "README.md must exist at repository root"
    readme_text = README_PATH.read_text(encoding="utf-8")
    v1_cassette = load_cassette(CASSETTE_V1_PATH)
    v2_cassette = load_cassette(CASSETTE_V2_PATH)
    proposer_cassette = load_cassette(PROPOSER_CASSETTE_PATH)

    default_tier_models = cast(
        TierModelMap, _load_script_attr(ABLATION_SCRIPT_PATH, "DEFAULT_TIER_MODELS")
    )
    assert _infer_tier_models(v1_cassette) == default_tier_models
    assert _infer_tier_models(v2_cassette) == default_tier_models

    actual_locs = _compute_actual_module_locs()
    _assert_readme_metadata(
        readme_text,
        v1_cassette,
        v2_cassette,
        proposer_cassette,
        actual_locs,
        default_tier_models,
    )
    # The tracked ADR-0004 path contains "task-graph-bounded-meta-harness", whose
    # "sk-graph-..." substring matches recorder._X_SIGS's word-boundary-less "sk-[\\w-]{8,}"
    # heuristic. Strip only that verified repo path before running scan_for_secrets().
    adr_0004_rel = "docs/adr/0004-deterministic-task-graph-bounded-meta-harness.md"
    assert (REPO_ROOT / adr_0004_rel).is_file()
    scrubbed_readme = readme_text.replace(adr_0004_rel, "docs/adr/0004.md")
    assert scan_for_secrets(scrubbed_readme) == ()
    assert scan_for_secrets(scrubbed_readme + "\nsk-realSecretToken123456\n") != ()


@pytest.mark.parametrize(
    ("target", "replacement"),
    [
        ("24 `synthetic-fault`", "25 `synthetic-fault`"),
        ("320 `offline-stubbed`", "319 `offline-stubbed`"),
        ("344 total entries", "345 total entries"),
        ("526 `offline-stubbed`", "525 `offline-stubbed`"),
        (
            "| `core` | `src/tiergate/*.py` | 2,501 | 2,520 |",
            "| `core` | `src/tiergate/*.py` | 2,502 | 2,520 |",
        ),
        (
            "| `context` | `src/tiergate/context/` | 585 | 600 |",
            "| `context` | `src/tiergate/context/` | 586 | 600 |",
        ),
        (
            "| `graph` | `src/tiergate/graph/` | 597 | 600 |",
            "| `graph` | `src/tiergate/graph/` | 598 | 600 |",
        ),
        (
            "| `meta` | `src/tiergate/meta/` | 686 | 700 |",
            "| `meta` | `src/tiergate/meta/` | 687 | 700 |",
        ),
        (
            "| `policies` | `src/tiergate/policies/` | 590 | 600 |",
            "| `policies` | `src/tiergate/policies/` | 591 | 600 |",
        ),
        (
            "| `audit` | `src/tiergate/audit/` | 492 | 500 |",
            "| `audit` | `src/tiergate/audit/` | 493 | 500 |",
        ),
        (
            "| `guard` | `src/tiergate/guard/` | 976 | 980 |",
            "| `guard` | `src/tiergate/guard/` | 975 | 980 |",
        ),
        (
            "| `adapters/adk` | `src/tiergate/adapters/adk/` + `adapters/__init__.py` "
            "| 2,525 | 2,530 |",
            "| `adapters/adk` | `src/tiergate/adapters/adk/` + `adapters/__init__.py` "
            "| 2,526 | 2,530 |",
        ),
        (
            "| `adapters/mcp` | `src/tiergate/adapters/mcp/` | 678 | 680 |",
            "| `adapters/mcp` | `src/tiergate/adapters/mcp/` | 679 | 680 |",
        ),
        (
            "| `cli` | `src/tiergate/cli/` | 680 | 760 |",
            "| `cli` | `src/tiergate/cli/` | 652 | 760 |",
        ),
        (
            "| `proxy` | `src/tiergate/proxy/` | 738 | 740 |",
            "| `proxy` | `src/tiergate/proxy/` | 739 | 740 |",
        ),
        (
            "| `policy_tools` | `src/tiergate/policy_tools/` | 756 | 760 |",
            "| `policy_tools` | `src/tiergate/policy_tools/` | 755 | 760 |",
        ),
        (
            "| `mcp_ext` | `src/tiergate/mcp_ext/` | 1,020 | 1,020 |",
            "| `mcp_ext` | `src/tiergate/mcp_ext/` | 1,019 | 1,020 |",
        ),
        (
            "| `proxy_http` | `src/tiergate/proxy_http/` | 1,853 | 2,100 |",
            "| `proxy_http` | `src/tiergate/proxy_http/` | 1,854 | 2,100 |",
        ),
        ("- **`Harness Candidate`**:", "- **`Renamed Candidate`**:"),
        ("fast=gemini-3.5-flash-lite", "fast=gemini-wrong-fast"),
        ("model=DEFAULT_TIER_MODELS.balanced", "model=DEFAULT_TIER_MODELS.wrong"),
    ],
)
def test_readme_pinned_metadata_rejects_mutations(target: str, replacement: str) -> None:
    readme_text = README_PATH.read_text(encoding="utf-8")
    assert target in readme_text, f"Expected literal {target!r} not found in README.md"
    mutated = readme_text.replace(target, replacement, 1)

    v1_cassette = load_cassette(CASSETTE_V1_PATH)
    v2_cassette = load_cassette(CASSETTE_V2_PATH)
    proposer_cassette = load_cassette(PROPOSER_CASSETTE_PATH)
    default_tier_models = cast(
        TierModelMap, _load_script_attr(ABLATION_SCRIPT_PATH, "DEFAULT_TIER_MODELS")
    )
    actual_locs = _compute_actual_module_locs()

    with pytest.raises(AssertionError):
        _assert_readme_metadata(
            mutated,
            v1_cassette,
            v2_cassette,
            proposer_cassette,
            actual_locs,
            default_tier_models,
        )


@pytest.mark.parametrize(
    ("table_kind", "target", "replacement"),
    [
        (
            "v1",
            "| `v3-verify-escalate` | 100.0% (50/50) |",
            "| `v3-verify-escalate` | 98.0% (49/50) |",
        ),
        (
            "v2",
            "| `v6-meta-tuned` | 100.0% (30/30) |",
            "| `v6-meta-tuned` | 96.7% (29/30) |",
        ),
        ("v2", "$0.029590", "$0.030000"),
    ],
)
def test_readme_benchmark_tables_reject_cell_mutations(
    table_kind: str, target: str, replacement: str
) -> None:
    readme_text = README_PATH.read_text(encoding="utf-8")
    assert target in readme_text, f"Expected literal {target!r} not found in README.md"
    mutated = readme_text.replace(target, replacement, 1)

    checker = (
        _assert_v1_table_matches_replay if table_kind == "v1" else _assert_v2_table_matches_replay
    )
    with pytest.raises(AssertionError):
        checker(mutated)


def test_readme_adr_links_resolve_to_markdown_files() -> None:
    """Every ADR, spec, audit, retro, and quickstart link in README.md resolves on disk."""
    readme_text = README_PATH.read_text(encoding="utf-8")
    for label in (
        "ADR-0001",
        "ADR-0002",
        "ADR-0003",
        "ADR-0004",
        "ADR-0005",
        "ADR-0006",
        "ADR-0007",
        "ADR-0008",
        "ADR-0009",
        "ADR-0010",
        "v0.3.0 Spec",
        "v0.4.0 Spec",
        "v0.5.0 Spec",
        "v0.6.0 Spec",
        "v0.7.0 Spec",
        "v0.7.0 Clean-Room Audit",
        "v0.7.0 Engineering Retro",
        "v0.6.0 Clean-Room Audit",
        "v0.6.0 Engineering Retro",
        "v0.5.0 Clean-Room Audit",
        "v0.5.0 Engineering Retro",
        "v0.4.0 Clean-Room Audit",
        "v0.4.0 Engineering Retro",
        "v0.3.0 Clean-Room Audit",
        "v0.3.0 Engineering Retro",
        "v0.2.0 Clean-Room Audit",
        "v0.2.0 Engineering Retro",
    ):
        match = re.search(rf"\[{re.escape(label)}\]\(([^)]+)\)", readme_text)
        assert match is not None, f"Missing direct markdown link for {label} in README.md"
        target_rel = match.group(1)
        assert target_rel.endswith(".md"), (
            f"{label} link must target a .md file, got {target_rel!r}"
        )
        target_path = REPO_ROOT / target_rel
        assert target_path.is_file(), f"{label} link target does not exist: {target_path}"
    for example_rel in (
        "examples/v070_onboarding_mcp_quickstart.py",
        "examples/v070_tools_export.json",
        "examples/v070_policy.json",
        "examples/v070_policy_tests.json",
        "examples/mcp_proxy_quickstart.py",
        "examples/mcp_proxy_policy.json",
        "examples/policy_guard_quickstart.py",
        "examples/mcp_gate_quickstart.py",
        "examples/adk_hitl_audit_quickstart.py",
        "examples/adk_custom_policy_quickstart.py",
        "examples/adk_plugin_quickstart.py",
    ):
        assert example_rel in readme_text
        assert (REPO_ROOT / example_rel).is_file()
    assert "docs/adr/0009-onboarding-cli-modern-elicitation-mcp-surfaces.md" in readme_text
    assert "docs/adr/0010-streamable-http-mcp-proxy.md" in readme_text
    assert "docs/specs/v0.7.0-onboarding-mcp-completeness.md" in readme_text
    assert "docs/audit-v0.7.0.md" in readme_text
    assert "docs/retro-v0.7.0.md" in readme_text
    assert "docs/adr/0007-policy-document-tool-guard-mcp-gate.md" in readme_text
    assert "docs/specs/v0.5.0-policy-doc-guard-mcp.md" in readme_text
    assert "docs/adr/0008-cli-stdio-mcp-proxy-response-quarantine.md" in readme_text
    assert "docs/specs/v0.6.0-cli-mcp-proxy-quarantine.md" in readme_text
    assert "docs/audit-v0.6.0.md" in readme_text
    assert "docs/retro-v0.6.0.md" in readme_text
    assert "docs/audit-v0.5.0.md" in readme_text
    assert "docs/retro-v0.5.0.md" in readme_text
    assert "docs/adr/0006-hitl-ttl-audit-events-model-routing.md" in readme_text
    assert "docs/specs/v0.4.0-hitl-audit-routing.md" in readme_text
    assert "docs/specs/v0.3.0-adk-tool-policy-hitl.md" in readme_text
    assert "docs/audit-v0.4.0.md" in readme_text
    assert "docs/retro-v0.4.0.md" in readme_text
    assert "docs/audit-v0.3.0.md" in readme_text
    assert "docs/retro-v0.3.0.md" in readme_text


def test_readme_hero_svg_embed_and_asset_hygiene() -> None:
    """README embeds the PyPI/GitHub-safe hero SVG and the local SVG asset is clean UTF-8 XML."""
    import xml.etree.ElementTree as ET

    readme_text = README_PATH.read_text(encoding="utf-8")
    hero_url = (
        "https://raw.githubusercontent.com/Wilshercky/tiergate/main/"
        "docs/assets/tiergate-hero-demo.svg"
    )
    assert hero_url in readme_text

    svg_path = REPO_ROOT / "docs" / "assets" / "tiergate-hero-demo.svg"
    assert svg_path.is_file(), f"Missing hero SVG asset: {svg_path}"
    raw_bytes = svg_path.read_bytes()
    assert b"\x00" not in raw_bytes, "Hero SVG must contain zero NUL bytes"

    svg_text = raw_bytes.decode("utf-8")
    assert "<script" not in svg_text.lower(), "Hero SVG must not contain <script>"
    without_svg_ns = svg_text.replace('xmlns="http://www.w3.org/2000/svg"', "")
    assert "http://" not in without_svg_ns.lower(), (
        "Hero SVG must not contain external http:// URLs"
    )
    assert "https://" not in without_svg_ns.lower(), (
        "Hero SVG must not contain external https:// URLs"
    )

    root = ET.fromstring(svg_text)  # noqa: S314
    assert root.tag == "{http://www.w3.org/2000/svg}svg"
    assert "v0.5.0" in svg_text
    assert 'pip install "tiergate[adk]"' in svg_text


def _assert_security_md_parity(security_text: str) -> None:
    # 1. All 9 secret redaction substrings from src/tiergate/audit/redaction.py
    assert len(SENSITIVE_KEY_SUBSTRINGS) == 9
    for sub in SENSITIVE_KEY_SUBSTRINGS:
        assert f"`{sub}`" in security_text, f"Missing redaction substring {sub!r} in SECURITY.md"
    assert "`120`-char" in security_text or "`120` chars" in security_text
    assert "`512` chars" in security_text
    assert "REASON_CODE_DEFAULT_DETAILS" in security_text

    # 2. JsonlAuditSink 0o600 creation, trailing-\n precondition, and per-instance lock
    assert "0o600" in security_text
    assert "trailing newline (`\\n` / LF)" in security_text
    assert "threading.Lock" in security_text
    assert "pre-existing" in security_text

    # 3. Adapter-emitted static detail vs standalone AuditEvent + OTel exclusion
    assert "TiergateAdkPlugin" in security_text
    assert "standalone `AuditEvent(...)` construction accepts caller-provided" in security_text
    assert "to_otel_attributes()` excludes both `readback_summary` and `detail`" in security_text

    # 4. Same-call audit_sink.emit() vs event-clock failure distinction & tool-call latch scope
    assert "Same-call `audit_sink.emit()` failure" in security_text
    assert "Event-clock (`clock()`) failure" in security_text
    assert "subsequent **tool** decisions" in security_text
    assert "inv.audit_failed_error" in security_text

    # 5. Model routing writable .model slot wording & 0.7.x release window
    assert "non-`None` `llm_request` with a writable `.model` attribute" in security_text
    assert "initially `None` writable `.model` slot" in security_text
    assert "`0.7.x` (`0.7.4`, current release)" in security_text
    assert '"written by the agent, not checked"' in security_text
    assert "card-level truncation indicator" in security_text

    # 6. v0.5.0 Policy Document, ToolGuard, TiergateMcpGate & zero eager optional imports
    assert "MappingNode" in security_text
    assert '"<invalid>"' in security_text
    assert "CallToolResult(isError=True)" in security_text
    assert "1 / 1 / 2 / 0" in security_text
    assert "[yaml-isolation]" in security_text
    assert "[mcp-isolation]" in security_text

    # 7. v0.6.0 & v0.7.0 Policy CLI, Stdio MCP Proxy, Elicitation, Surfaces & Quarantine
    assert "--scrub-env" in security_text
    assert "--env-allowlist" in security_text
    assert "<= 2025-11-25" in security_text
    assert "2026-07-28" in security_text
    assert "HMAC-SHA256" in security_text
    assert "`256`-entry" in security_text
    assert "shutdown" in security_text
    assert "pydantic.ValidationError" in security_text
    assert "tiergate_response_blocked: true" in security_text
    assert "upstream_executed: true" in security_text
    assert "Upstream list_tools failed" in security_text
    assert "Client frame exceeded 4 MiB limit" in security_text
    assert "[cli-isolation]" in security_text
    assert "[proxy-isolation]" in security_text
    assert "[policy-tools-isolation]" in security_text
    assert "[mcp-ext-isolation]" in security_text
    assert "[http-isolation]" in security_text
    assert "proxy_http" in security_text
    assert "ttl_ms=0" in security_text
    assert 'cache_scope="private"' in security_text
    assert "/Secrets.env" in security_text
    assert "filenames containing spaces" in security_text
    assert "v0.8.0+" in security_text
    for boundary in (
        "resource.uri",
        "resource.mimeType",
        "_meta",
        "instructions",
        "list_tools",
        "split prompt-injection phrases",
        "grandchild processes",
    ):
        assert boundary in security_text, (
            f"Missing v0.7.0 scope boundary {boundary!r} in SECURITY.md"
        )


def test_readme_desktop_client_json_snippets_parse_and_validate_cli_flags() -> None:
    """Every JSON desktop client config snippet in README.md parses cleanly and validates flags."""
    readme_text = README_PATH.read_text(encoding="utf-8")
    json_blocks = re.findall(r"```json\n(.*?)\n```", readme_text, flags=re.DOTALL)
    assert len(json_blocks) >= 3, "Expected at least 3 desktop client JSON snippets in README.md"
    validated_servers = 0
    parser = build_parser()
    for raw_block in json_blocks:
        parsed: Any = json.loads(raw_block)
        if not isinstance(parsed, dict) or "mcpServers" not in parsed:
            continue
        servers = cast(dict[str, Any], parsed["mcpServers"])
        for entry in servers.values():
            assert entry["command"] == "tiergate"
            raw_args = cast(list[str], entry["args"])
            flag_argv, has_sep, upstream_argv = _split_mcp_proxy_argv(raw_args)
            ns = parser.parse_args(flag_argv)
            assert ns.command == "mcp-proxy"
            cfg = _build_mcp_proxy_config(ns, has_sep=has_sep, upstream_argv=upstream_argv)
            assert cfg.upstream_argv == upstream_argv
            validated_servers += 1
    assert validated_servers == 3


def test_security_md_matches_v040_audit_redaction_and_routing_contracts() -> None:
    assert SECURITY_PATH.is_file(), "SECURITY.md must exist at repository root"
    _assert_security_md_parity(SECURITY_PATH.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("target", "replacement"),
    [
        ("`private_key`", "`removed_key`"),
        ("trailing newline (`\\n` / LF)", "any byte ending"),
        ("Same-call `audit_sink.emit()` failure", "Any audit failure"),
        ("Event-clock (`clock()`) failure", "Timer failure"),
        ("initially `None` writable `.model` slot", "non-None string `.model`"),
    ],
)
def test_security_md_parity_rejects_mutations(target: str, replacement: str) -> None:
    security_text = SECURITY_PATH.read_text(encoding="utf-8")
    assert target in security_text, f"Expected literal {target!r} not found in SECURITY.md"
    mutated = security_text.replace(target, replacement, 1)
    with pytest.raises(AssertionError):
        _assert_security_md_parity(mutated)
