import os
import re
import socket
import tomllib
from pathlib import Path
from typing import Any, cast

import pytest

import tiergate

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_package_exports_version() -> None:
    assert tiergate.__version__ == "0.8.0"


def test_pyproject_core_dependencies_and_atomic_optional_extras() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = cast(dict[str, Any], pyproject["project"])
    assert project["dependencies"] == ["pydantic>=2.0", "google-genai>=1.0"]

    extras = cast(dict[str, list[str]], project["optional-dependencies"])
    assert set(extras.keys()) == {"adk", "yaml", "mcp", "http"}
    assert "all" not in extras
    assert extras["adk"] == ["google-adk>=1.14.0"]
    assert extras["yaml"] == ["pyyaml>=6.0"]
    assert extras["mcp"] == ["mcp>=1.0"]
    assert extras["http"] == ["starlette>=0.40", "uvicorn>=0.30", "httpx>=0.27"]

    scripts = cast(dict[str, str], project["scripts"])
    assert scripts == {"tiergate": "tiergate.cli:main"}


def test_uv_lock_purity_excludes_optional_stacks_and_keeps_core_deps() -> None:
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    packages = cast(list[dict[str, Any]], lock["package"])
    names = {cast(str, pkg["name"]) for pkg in packages}

    assert "google-adk" not in names
    assert "mcp" not in names
    assert "starlette" not in names
    assert "uvicorn" not in names
    assert not any(name.startswith("opentelemetry") for name in names)

    tiergate_pkg = next(pkg for pkg in packages if pkg["name"] == "tiergate")
    core_dep_names = {
        cast(str, dep["name"])
        for dep in cast(list[dict[str, Any]], tiergate_pkg.get("dependencies", []))
    }
    assert core_dep_names == {"google-genai", "pydantic"}
    assert "pyyaml" not in core_dep_names

    # If pyyaml appears in uv.lock, it must enter solely via dev-group pre-commit.
    if "pyyaml" in names:
        dependents = {
            cast(str, pkg["name"])
            for pkg in packages
            if any(
                dep["name"] == "pyyaml"
                for dep in cast(list[dict[str, Any]], pkg.get("dependencies", []))
            )
        }
        assert dependents == {"pre-commit"}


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
