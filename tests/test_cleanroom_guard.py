import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "check_cleanroom.py"


def _run_guard(cwd: Path, *files: Path) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, str(SCRIPT_PATH), *(str(path) for path in files)]
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False)  # noqa: S603


def test_clean_file_passes(tmp_path: Path) -> None:
    target = tmp_path / "clean.py"
    target.write_text('"""Clean module."""\n\nVALUE = 42\n', encoding="utf-8")

    result = _run_guard(tmp_path, target)

    assert result.returncode == 0
    assert result.stderr == ""


def test_catches_synthetic_google_api_key(tmp_path: Path) -> None:
    target = tmp_path / "leak.txt"
    synthetic_key = "AIza" + "A1b2C" * 7
    target.write_text(f"token = '{synthetic_key}'\n", encoding="utf-8")

    result = _run_guard(tmp_path, target)

    assert result.returncode != 0
    assert ":1:" in result.stderr


def test_catches_private_key_header(tmp_path: Path) -> None:
    target = tmp_path / "key.pem"
    header = "-----" + "BEGIN RSA PRIVATE KEY" + "-----"
    target.write_text(f"{header}\n", encoding="utf-8")

    result = _run_guard(tmp_path, target)

    assert result.returncode != 0
    assert ":1:" in result.stderr


def test_catches_non_placeholder_gemini_key_assignment(tmp_path: Path) -> None:
    target = tmp_path / "config.env"
    target.write_text("GEMINI_API_KEY" + "=real-secret-token-987654\n", encoding="utf-8")

    result = _run_guard(tmp_path, target)

    assert result.returncode != 0
    assert ":1:" in result.stderr


def test_allows_placeholder_gemini_key_assignments(tmp_path: Path) -> None:
    target = tmp_path / "example.env"
    lines = [
        "GEMINI_API_KEY" + "=",
        "GEMINI_API_KEY" + "=<your-api-key>",
        "GEMINI_API_KEY" + "=YOUR_API_KEY",
        "GEMINI_API_KEY" + "=placeholder",
        "GEMINI_API_KEY" + "=${GEMINI_API_KEY}",
    ]
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")

    result = _run_guard(tmp_path, target)

    assert result.returncode == 0


@pytest.mark.parametrize(
    "payload",
    [
        "use " + "vertex" + "ai client",
        "connect to " + "Vertex " + "AI endpoint",
        "GOOGLE_GENAI_USE_" + "VERTEX" + "AI=true",
        "run " + "gcloud " + "auth application-default login",
        "export GOOGLE_APPLICATION_" + "CREDENTIALS=/tmp/creds.json",
    ],
)
def test_catches_forbidden_gcp_vertex_terms(tmp_path: Path, payload: str) -> None:
    target = tmp_path / "src_file.py"
    target.write_text(f"# {payload}\n", encoding="utf-8")

    result = _run_guard(tmp_path, target)

    assert result.returncode != 0
    assert ":1:" in result.stderr


@pytest.mark.parametrize(
    "marker",
    [
        "<" * 7 + " HEAD",
        "=" * 7,
        ">" * 7 + " main",
    ],
)
def test_catches_merge_conflict_markers(tmp_path: Path, marker: str) -> None:
    target = tmp_path / "conflict.py"
    target.write_text(f"x = 1\n{marker}\nx = 2\n", encoding="utf-8")

    result = _run_guard(tmp_path, target)

    assert result.returncode != 0
    assert ":2:" in result.stderr


@pytest.mark.parametrize(
    "rel_path",
    [
        "docs/adr/0099-sample.md",
        "AGENTS.md",
        "GLOSSARY.md",
    ],
)
def test_allowed_doc_paths_skip_forbidden_terms_only(tmp_path: Path, rel_path: str) -> None:
    doc = tmp_path / rel_path
    doc.parent.mkdir(parents=True, exist_ok=True)
    forbidden = "Never use " + "vertex" + "ai or " + "gcloud " + "auth application-default.\n"
    doc.write_text(forbidden, encoding="utf-8")

    clean_result = _run_guard(tmp_path, doc)
    assert clean_result.returncode == 0

    synthetic_key = "AIza" + "Z9y8X" * 7
    doc.write_text(forbidden + f"leaked={synthetic_key}\n", encoding="utf-8")
    leak_result = _run_guard(tmp_path, doc)
    assert leak_result.returncode != 0
    assert ":2:" in leak_result.stderr


def test_default_discovery_scans_untracked_files_and_skips_gitignored(tmp_path: Path) -> None:
    git_bin = shutil.which("git")
    assert git_bin is not None
    subprocess.run([git_bin, "init", "-q"], cwd=tmp_path, check=True)  # noqa: S603

    (tmp_path / ".gitignore").write_text("ignored_secret.txt\n", encoding="utf-8")
    synthetic_key = "AIza" + "A1b2C" * 7
    (tmp_path / "ignored_secret.txt").write_text(f"token = '{synthetic_key}'\n", encoding="utf-8")

    ignored_only = _run_guard(tmp_path)
    assert ignored_only.returncode == 0
    assert ignored_only.stderr == ""

    forbidden = "use " + "vertex" + "ai client"
    (tmp_path / "untracked_draft.py").write_text(
        f"token = '{synthetic_key}'\n# {forbidden}\n",
        encoding="utf-8",
    )

    result = _run_guard(tmp_path)
    assert result.returncode != 0
    assert "untracked_draft.py:1:" in result.stderr
    assert "untracked_draft.py:2:" in result.stderr
    assert "ignored_secret.txt" not in result.stderr
