from __future__ import annotations

import contextlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from tiergate import AdvisoryJudgeReport, load_cassette

REPO_ROOT = Path(__file__).resolve().parents[2]
SCENARIOS_PATH = REPO_ROOT / "data" / "scenarios" / "runbook_triage_v1.json"
CASSETTE_PATH = REPO_ROOT / "data" / "cassettes" / "runbook_triage_v1.json"
REPORT_SCRIPT = REPO_ROOT / "scripts" / "ablation_report.py"
GATE_SCRIPT = REPO_ROOT / "scripts" / "check_regression_gate.py"

_SOCKET_BLOCK_RUNNER = (
    "import runpy, socket, sys\n"
    "def _deny(*a, **k):\n"
    "    raise RuntimeError('network blocked in offline e2e')\n"
    "socket.socket.connect = _deny\n"
    "socket.socket.connect_ex = _deny\n"
    "socket.create_connection = _deny\n"
    "script = sys.argv[1]\n"
    "sys.argv = [script, *sys.argv[2:]]\n"
    "runpy.run_path(script, run_name='__main__')\n"
)


def _run_offline_script(
    script: Path,
    args: list[str],
    *,
    hash_seed: str = "1",
) -> subprocess.CompletedProcess[str]:
    clean_env = {"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": hash_seed}
    return subprocess.run(  # noqa: S603
        [sys.executable, "-c", _SOCKET_BLOCK_RUNNER, str(script), *args],
        cwd=REPO_ROOT,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.e2e
def test_ablation_report_zero_env_socket_blocked_is_byte_identical_and_self_contained(
    tmp_path: Path,
) -> None:
    html_a = tmp_path / "run_a" / "ablation-report.html"
    html_b = tmp_path / "run_b" / "ablation-report.html"
    json_out = tmp_path / "run_a" / "ablation-report.json"

    proc_a = _run_offline_script(
        REPORT_SCRIPT,
        [
            "--scenarios",
            str(SCENARIOS_PATH),
            "--cassette",
            str(CASSETTE_PATH),
            "--html-out",
            str(html_a),
            "--json-out",
            str(json_out),
        ],
        hash_seed="1",
    )
    assert proc_a.returncode == 0, proc_a.stderr

    proc_b = _run_offline_script(
        REPORT_SCRIPT,
        [
            "--scenarios",
            str(SCENARIOS_PATH),
            "--cassette",
            str(CASSETTE_PATH),
            "--html-out",
            str(html_b),
        ],
        hash_seed="2",
    )
    assert proc_b.returncode == 0, proc_b.stderr

    bytes_a = html_a.read_bytes()
    bytes_b = html_b.read_bytes()
    assert len(bytes_a) > 10_000
    assert bytes_a == bytes_b

    html_text = bytes_a.decode("utf-8")
    # Zero external CDN URLs or network fetches anywhere in the standalone HTML.
    assert "http://" not in html_text.lower()
    assert "https://" not in html_text.lower()
    assert re.search(r"<script[^>]+src=", html_text, flags=re.IGNORECASE) is None

    # All four Ablation Profiles, exact worked headline metrics, provenance, and non-gating label.
    for required_token in (
        "v0-naive-fast",
        "v1-schema-retry",
        "v2-tiered-gated",
        "v3-verify-escalate",
        "100.0%",
        "50/50",
        "42/50",
        "646.0 ms",
        "361.0 ms",
        "$0.0361",
        "0 (0.0%)",
        "offline-stubbed: 320",
        "synthetic-fault: 24",
        "Advisory / Non-Gating (Excluded from CI Exit Status)",
        "Not run (offline deterministic mode)",
    ):
        assert required_token in html_text, f"Missing expected token: {required_token!r}"

    # Verify JSON export matches worked committed 50-Scenario metrics.
    exported = json.loads(json_out.read_text(encoding="utf-8"))
    assert exported["pack_id"] == "runbook-triage-v1"
    assert exported["cassette_source"] == "offline-stubbed"
    assert exported["cassette_entry_count"] == 344
    assert exported["regression_gate"]["passed"] is True
    assert exported["advisory"] is None
    assert len(exported["profiles"]) == 4
    assert exported["profiles"][3]["p95_latency_ms"] == 646.0


@pytest.mark.e2e
def test_make_demo_reproduces_byte_identical_report_with_zero_api_key() -> None:
    artifacts_dir = REPO_ROOT / "artifacts"
    report_path = artifacts_dir / "ablation-report.html"
    existed_before = report_path.exists()
    dir_existed_before = artifacts_dir.exists()
    prior_bytes = report_path.read_bytes() if existed_before else None

    clean_env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": os.environ.get("HOME", ""),
        "UV_CACHE_DIR": os.environ.get("UV_CACHE_DIR", ""),
    }
    clean_env = {k: v for k, v in clean_env.items() if v}

    try:
        proc_1 = subprocess.run(
            ["make", "demo"],  # noqa: S607
            cwd=REPO_ROOT,
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_1.returncode == 0, proc_1.stderr
        first_bytes = report_path.read_bytes()

        proc_2 = subprocess.run(
            ["make", "demo"],  # noqa: S607
            cwd=REPO_ROOT,
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_2.returncode == 0, proc_2.stderr
        second_bytes = report_path.read_bytes()

        assert first_bytes == second_bytes
        assert b"v3-verify-escalate" in first_bytes
        assert b"v6-meta-tuned" in first_bytes
        assert len(first_bytes) < 512 * 1024
    finally:
        if existed_before and prior_bytes is not None:
            report_path.write_bytes(prior_bytes)
        else:
            report_path.unlink(missing_ok=True)
            if not dir_existed_before and artifacts_dir.exists():
                with contextlib.suppress(OSError):
                    artifacts_dir.rmdir()


@pytest.mark.e2e
def test_regression_gate_cli_enforces_deterministic_thresholds_and_ignores_advisory(
    tmp_path: Path,
) -> None:
    # 1. Clean pass on committed 50-Scenario ledger with socket blocked.
    proc_clean = _run_offline_script(
        GATE_SCRIPT,
        ["--scenarios", str(SCENARIOS_PATH), "--cassette", str(CASSETTE_PATH)],
    )
    assert proc_clean.returncode == 0, proc_clean.stderr
    assert "GATE RESULT: PASS" in proc_clean.stdout

    # 2. Advisory rubric FAIL still exits 0 on committed passing ledger (ADR-0002).
    advisory_fail = tmp_path / "advisory_fail.json"
    advisory_fail.write_text(
        AdvisoryJudgeReport(
            judge_model="advisory-judge-v1",
            overall_verdict="fail",
            mean_score=0.2,
            summary="Advisory prose rubric failed; must not gate CI.",
        ).model_dump_json(),
        encoding="utf-8",
    )
    proc_adv_fail = _run_offline_script(
        GATE_SCRIPT,
        [
            "--scenarios",
            str(SCENARIOS_PATH),
            "--cassette",
            str(CASSETTE_PATH),
            "--advisory-rubric",
            str(advisory_fail),
        ],
    )
    assert proc_adv_fail.returncode == 0, proc_adv_fail.stderr
    assert "Advisory / Non-Gating (Excluded from CI Exit Status)" in proc_adv_fail.stdout
    assert "GATE RESULT: PASS" in proc_adv_fail.stdout

    # 3. Deterministic threshold breach exits non-zero even when advisory rubric passes.
    advisory_pass = tmp_path / "advisory_pass.json"
    advisory_pass.write_text(
        AdvisoryJudgeReport(
            judge_model="advisory-judge-v1",
            overall_verdict="pass",
            mean_score=1.0,
            summary="Advisory prose rubric passed; cannot mask deterministic regression.",
        ).model_dump_json(),
        encoding="utf-8",
    )
    proc_threshold_fail = _run_offline_script(
        GATE_SCRIPT,
        [
            "--scenarios",
            str(SCENARIOS_PATH),
            "--cassette",
            str(CASSETTE_PATH),
            "--min-v2-pass-rate",
            "0.95",
            "--advisory-rubric",
            str(advisory_pass),
        ],
    )
    assert proc_threshold_fail.returncode == 1
    assert "v2-tiered-gated pass_rate" in proc_threshold_fail.stderr

    # 4. Degraded Cassette ledger (corrupted Verify output on one Scenario) fails gate.
    cassette = load_cassette(CASSETTE_PATH)
    mutated_entries = list(cassette.entries)
    for idx, entry in enumerate(mutated_entries):
        if (
            entry.scenario_id == "rt-01-faq-maintenance"
            and entry.stage.value == "Verify"
            and entry.response is not None
        ):
            bad_output = dict(entry.response.output)
            bad_output["verified"] = False
            mutated_entries[idx] = entry.model_copy(
                update={"response": entry.response.model_copy(update={"output": bad_output})}
            )
            break
    degraded_cassette = tmp_path / "degraded_cassette.json"
    degraded_cassette.write_text(
        cassette.model_copy(update={"entries": tuple(mutated_entries)}).model_dump_json(),
        encoding="utf-8",
    )
    proc_degraded = _run_offline_script(
        GATE_SCRIPT,
        [
            "--scenarios",
            str(SCENARIOS_PATH),
            "--cassette",
            str(degraded_cassette),
            "--advisory-rubric",
            str(advisory_pass),
        ],
    )
    assert proc_degraded.returncode == 1
    assert "v3-verify-escalate pass_rate" in proc_degraded.stderr

    # 5. Missing and malformed optional --advisory-rubric warn on stderr and never flip exit code.
    missing_adv = tmp_path / "missing_advisory.json"
    malformed_adv = tmp_path / "malformed_advisory.json"
    malformed_adv.write_text('{"non_gating": false, "bad": 1}', encoding="utf-8")

    for bad_adv in (missing_adv, malformed_adv):
        proc_ok = _run_offline_script(
            GATE_SCRIPT,
            [
                "--scenarios",
                str(SCENARIOS_PATH),
                "--cassette",
                str(CASSETTE_PATH),
                "--advisory-rubric",
                str(bad_adv),
            ],
        )
        assert proc_ok.returncode == 0, proc_ok.stderr
        assert "WARNING: ignoring unreadable/invalid non-gating advisory rubric" in proc_ok.stderr
        assert "GATE RESULT: PASS" in proc_ok.stdout

        proc_fail = _run_offline_script(
            GATE_SCRIPT,
            [
                "--scenarios",
                str(SCENARIOS_PATH),
                "--cassette",
                str(degraded_cassette),
                "--advisory-rubric",
                str(bad_adv),
            ],
        )
        assert proc_fail.returncode == 1
        assert "WARNING: ignoring unreadable/invalid non-gating advisory rubric" in proc_fail.stderr
        assert "v3-verify-escalate pass_rate" in proc_fail.stderr


@pytest.mark.e2e
def test_v2_combined_ablation_report_byte_identical_self_contained_and_under_512kb(
    tmp_path: Path,
) -> None:
    v2_scenarios = REPO_ROOT / "data" / "scenarios" / "runbook_triage_v2.json"
    v2_cassette = REPO_ROOT / "data" / "cassettes" / "runbook_triage_v2.json"
    audit_path = REPO_ROOT / "data" / "candidates" / "v6_meta_tuned_audit_v1.json"
    html_a = tmp_path / "v2_a.html"
    html_b = tmp_path / "v2_b.html"
    json_out = tmp_path / "v2_a.json"

    base_args = [
        "--scenarios",
        str(SCENARIOS_PATH),
        "--cassette",
        str(CASSETTE_PATH),
        "--v2-scenarios",
        str(v2_scenarios),
        "--v2-cassette",
        str(v2_cassette),
        "--audit-artifact",
        str(audit_path),
    ]
    proc_a = _run_offline_script(
        REPORT_SCRIPT,
        [*base_args, "--html-out", str(html_a), "--json-out", str(json_out)],
        hash_seed="1",
    )
    assert proc_a.returncode == 0, proc_a.stderr
    proc_b = _run_offline_script(
        REPORT_SCRIPT,
        [*base_args, "--html-out", str(html_b)],
        hash_seed="2",
    )
    assert proc_b.returncode == 0, proc_b.stderr

    bytes_a = html_a.read_bytes()
    assert bytes_a == html_b.read_bytes()
    assert 20_000 < len(bytes_a) < 512 * 1024

    html_text = bytes_a.decode("utf-8")
    assert "http://" not in html_text.lower()
    assert "https://" not in html_text.lower()
    assert "100vh" not in html_text.lower()
    assert re.search(r"<script[^>]+src=", html_text, flags=re.IGNORECASE) is None
    assert "<svg" in html_text
    assert "<details" in html_text

    for token in (
        "v0-naive-fast",
        "v1-schema-retry",
        "v2-tiered-gated",
        "v3-verify-escalate",
        "v4-context-guard",
        "v5-task-graph",
        "v6-meta-tuned",
        "23/30",
        "30/30",
        "50/50",
        "42/50",
        "$0.0361",
        "$0.011500",
        "$0.012172",
        "-5.5%",
        "$0.029590",
        "$0.031607",
        "-6.4%",
        "offline-stubbed",
        "runbook-triage-v2",
        "runbook-triage-v1",
        "cd528e158cc7fb85346998ce1be888e04fd6028d30cb332d2326379339f86969",
        "58dd79feefb3772452c8d51a38188cab3021d1253249633c0f7be68a1edcd5b3",
        "0b8ef74869c0ce754514f810c35c73dc857678504b79f63645ffb67dfbce3222",
        "Advisory / Non-Gating (Excluded from CI Exit Status)",
    ):
        assert token in html_text, f"Missing expected v2 report token: {token!r}"

    exported = json.loads(json_out.read_text(encoding="utf-8"))
    assert exported["pack_id"] == "runbook-triage-v2"
    assert len(exported["profiles"]) == 7
    assert exported["v1_anchor"]["pack_id"] == "runbook-triage-v1"
    assert len(exported["v1_anchor"]["profiles"]) == 4


@pytest.mark.e2e
def test_v2_regression_gate_cli_default_runs_both_v1_and_v2_and_fails_on_tamper(
    tmp_path: Path,
) -> None:
    proc_default = _run_offline_script(GATE_SCRIPT, [])
    assert proc_default.returncode == 0, proc_default.stderr
    assert "runbook-triage-v1" in proc_default.stdout
    assert "runbook-triage-v2" in proc_default.stdout
    assert "v6-meta-tuned" in proc_default.stdout
    assert "GATE RESULT: PASS" in proc_default.stdout

    # Tampered candidate artifact fails closed
    tampered = tmp_path / "bad_cand.json"
    raw = json.loads(
        (REPO_ROOT / "data/candidates/v6_meta_tuned_v1.json").read_text(encoding="utf-8")
    )
    raw["candidate_sha256"] = "0" * 64
    tampered.write_text(json.dumps(raw), encoding="utf-8")
    proc_tamper = _run_offline_script(GATE_SCRIPT, ["--candidate-artifact", str(tampered)])
    assert proc_tamper.returncode == 1
    assert "GATE RESULT: FAIL" in proc_tamper.stderr
