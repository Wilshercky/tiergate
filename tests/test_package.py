import os
import re
import socket
from pathlib import Path

import pytest

import tiergate

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_package_exports_version() -> None:
    assert tiergate.__version__ == "0.1.0"


def test_makefile_sync_target_uses_frozen_lockfile() -> None:
    makefile = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")
    lines = makefile.splitlines()
    sync_idx = next(
        (idx for idx, line in enumerate(lines) if re.match(r"^sync\s*:", line)),
        None,
    )
    assert sync_idx is not None, "Makefile must define a sync: target"
    recipe_lines: list[str] = []
    for line in lines[sync_idx + 1 :]:
        if line.startswith("\t"):
            recipe_lines.append(line.strip())
        elif line.strip():
            break
    assert recipe_lines, "Makefile sync: target must have at least one recipe command"
    assert any(cmd == "uv sync --frozen --dev" for cmd in recipe_lines), (
        f"Expected `uv sync --frozen --dev` in Makefile sync target, got {recipe_lines!r}"
    )
    for cmd in recipe_lines:
        if "uv sync" in cmd:
            assert "--frozen" in cmd.split(), f"Unfrozen `uv sync` in Makefile: {cmd!r}"


def test_offline_guard_blocks_create_connection() -> None:
    with pytest.raises(RuntimeError, match="offline"):
        socket.create_connection(("127.0.0.1", 80), timeout=0.1)


def test_offline_guard_blocks_socket_connect() -> None:
    with socket.socket() as sock, pytest.raises(RuntimeError, match="offline"):
        sock.connect(("127.0.0.1", 80))


def test_offline_guard_strips_gemini_api_key() -> None:
    assert "GEMINI_API_KEY" not in os.environ
