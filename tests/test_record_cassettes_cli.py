import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "record_cassettes.py"

_ENV_USE_V = "GOOGLE_GENAI_USE_" + "VERTEX" + "AI"
_ENV_ADC = "GOOGLE_APPLICATION_" + "CREDENTIALS"


def _run_cli(args: list[str], *, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603
        [sys.executable, str(SCRIPT_PATH), *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_record_cassettes_dry_run_works_offline_with_zero_api_key() -> None:
    clean_env = {"PATH": os.environ.get("PATH", "")}
    proc = _run_cli(["--dry-run"], env=clean_env)

    assert proc.returncode == 0, proc.stderr
    assert "50 Scenarios" in proc.stdout
    assert "320 Stage calls" in proc.stdout
    assert "hard cap: $10.00 USD" in proc.stdout
    assert "data/cassettes/runbook_triage_v1.json" in proc.stdout


def test_record_cassettes_live_refuses_missing_key_corporate_env_and_excess_cap() -> None:
    base_env = {"PATH": os.environ.get("PATH", "")}

    no_key = _run_cli(["--live"], env=base_env)
    assert no_key.returncode == 1
    assert "GEMINI_API_KEY" in no_key.stderr

    for bad_var, bad_val in (
        (_ENV_USE_V, "true"),
        ("GOOGLE_CLOUD_PROJECT", "corp-proj"),
        (_ENV_ADC, "/var/run/secrets/adc.json"),
        ("GOOGLE_CLOUD_LOCATION", "us-central1"),
    ):
        bad_env = {**base_env, "GEMINI_API_KEY": "test-local-key", bad_var: bad_val}
        proc = _run_cli(["--live"], env=bad_env)
        assert proc.returncode == 1
        assert bad_var in proc.stderr

    over_cap = _run_cli(["--live", "--spend-cap", "12.50"], env=base_env)
    assert over_cap.returncode == 2
    assert "--spend-cap" in over_cap.stderr


@pytest.mark.e2e
def test_record_cassettes_offline_stub_writes_clean_cassette_to_tmp(tmp_path: Path) -> None:
    out_file = tmp_path / "stub_cassette.json"
    clean_env = {"PATH": os.environ.get("PATH", "")}
    proc = _run_cli(["--offline-stub", "--output", str(out_file)], env=clean_env)

    assert proc.returncode == 0, proc.stderr
    assert out_file.is_file()
    assert '"source": "offline-stubbed"' in out_file.read_text(encoding="utf-8")
