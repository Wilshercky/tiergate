#!/usr/bin/env python3
"""Fail-closed clean-room, secret-leak, and merge-conflict scanner."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("google-api-key", re.compile(r"AIza[0-9A-Za-z_-]{35}")),
    ("private-key", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
)
_GEMINI_KEY_ASSIGNMENT = re.compile(r"\bGEMINI_API_KEY\s*=\s*([^\s#]+)")
_PLACEHOLDER_VALUE = re.compile(
    r"^(?:<[^>]+>|\$\{?[A-Za-z_][A-Za-z0-9_]*\}?|your[_-].*|placeholder|dummy|fake|test|"
    r"changeme|redacted|example|none|null|unset)$",
    re.IGNORECASE,
)
_FORBIDDEN_TERMS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "forbidden-gcp-vertex",
        re.compile(
            r"\b(?:vertex[\s_-]?ai|aiplatform|google_genai_use_vertexai|"
            r"google_application_credentials|application_default_credentials)\b",
            re.IGNORECASE,
        ),
    ),
    ("forbidden-gcloud-auth", re.compile(r"\bgcloud\s+(?:auth|adc)\b", re.IGNORECASE)),
)
_CONFLICT_MARKER = re.compile(r"^(?:<{7}(?:\s|$)|={7}$|>{7}(?:\s|$))")
_ALLOWED_FORBIDDEN_TERM_FILES = frozenset(
    {
        Path("AGENTS.md"),
        Path("GLOSSARY.md"),
        Path("scripts/check_cleanroom.py"),
    }
)


def _relative_to_root(path: Path, root: Path) -> Path:
    try:
        return path.resolve().relative_to(root.resolve())
    except ValueError:
        return path


def _skip_forbidden_terms(rel_path: Path) -> bool:
    return rel_path in _ALLOWED_FORBIDDEN_TERM_FILES or rel_path.parts[:2] == ("docs", "adr")


def _git_repo_files(root: Path) -> list[Path]:
    git_bin = shutil.which("git")
    if git_bin is None:
        raise RuntimeError("git executable not found on PATH")
    result = subprocess.run(  # noqa: S603
        [git_bin, "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=root,
        capture_output=True,
        check=True,
    )
    entries = [entry.decode("utf-8") for entry in result.stdout.split(b"\x00") if entry]
    return [root / entry for entry in entries]


def scan_file(path: Path, root: Path) -> list[str]:
    if not path.is_file():
        return []
    raw = path.read_bytes()
    if b"\x00" in raw[:8192]:
        return []

    rel_path = _relative_to_root(path, root)
    check_forbidden = not _skip_forbidden_terms(rel_path)
    findings: list[str] = []

    for lineno, line in enumerate(raw.decode("utf-8", errors="replace").splitlines(), start=1):
        for rule, pattern in _SECRET_PATTERNS:
            if pattern.search(line):
                findings.append(f"{rel_path}:{lineno}: [{rule}] potential secret leak")

        for match in _GEMINI_KEY_ASSIGNMENT.finditer(line):
            value = match.group(1).strip().strip("\"'")
            if value and not _PLACEHOLDER_VALUE.match(value):
                findings.append(
                    f"{rel_path}:{lineno}: [gemini-api-key] non-placeholder GEMINI_API_KEY value"
                )

        if _CONFLICT_MARKER.match(line):
            findings.append(f"{rel_path}:{lineno}: [conflict-marker] git merge conflict marker")

        if check_forbidden:
            for rule, pattern in _FORBIDDEN_TERMS:
                if pattern.search(line):
                    findings.append(f"{rel_path}:{lineno}: [{rule}] forbidden corporate/GCP term")

    return findings


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    root = Path.cwd()
    paths = [Path(arg) for arg in args] if args else _git_repo_files(root)

    findings: list[str] = []
    for path in paths:
        findings.extend(scan_file(path, root))

    for finding in findings:
        print(finding, file=sys.stderr)

    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
