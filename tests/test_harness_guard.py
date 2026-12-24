import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "check_harness.py"


def _write(root: Path, rel_path: str, content: str) -> Path:
    target = root / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return target


def _run_guard(root: Path, *extra_args: str) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, str(SCRIPT_PATH), "--root", str(root), *extra_args]
    return subprocess.run(cmd, cwd=root, capture_output=True, text=True, check=False)  # noqa: S603


def test_clean_repo_passes(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/tiergate/core.py",
        "from google import genai\n\ndef score(value: int) -> int:\n    return value + 1\n",
    )
    _write(
        tmp_path,
        "tests/test_core.py",
        "def test_score() -> None:\n    assert 2 == 2\n",
    )

    result = _run_guard(tmp_path)

    assert result.returncode == 0
    assert result.stderr == ""


@pytest.mark.parametrize(
    "import_stmt",
    [
        "import google.adk",
        "import google.adk.agents",
        "from google.adk import agents",
        "from google.adk.agents import LlmAgent",
        "from google import adk",
        "import adk",
        "import adk.plugins",
        "from adk.plugins import BasePlugin",
    ],
)
def test_rejects_adk_import_in_core(tmp_path: Path, import_stmt: str) -> None:
    _write(tmp_path, "src/tiergate/router.py", f"{import_stmt}\n")

    result = _run_guard(tmp_path)

    assert result.returncode != 0
    assert "src/tiergate/router.py:1:" in result.stderr


def test_allows_adk_import_inside_adapters(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/tiergate/adapters/adk_plugin.py",
        "import adk\nfrom google.adk.agents import LlmAgent\n\ndef wrap() -> int:\n    return 1\n",
    )

    result = _run_guard(tmp_path)

    assert result.returncode == 0
    assert result.stderr == ""


def test_core_loc_excludes_comments_blanks_and_adapters(tmp_path: Path) -> None:
    core_lines = ["# header comment", ""] + [f"V{i} = {i}" for i in range(2000)]
    adapter_lines = [f"A{i} = {i}" for i in range(600)]
    _write(tmp_path, "src/tiergate/big.py", "\n".join(core_lines) + "\n")
    _write(tmp_path, "src/tiergate/adapters/adk.py", "\n".join(adapter_lines) + "\n")

    result = _run_guard(tmp_path)

    assert result.returncode == 0
    assert result.stderr == ""


def test_core_loc_warns_above_2000_and_passes(tmp_path: Path) -> None:
    core_lines = [f"V{i} = {i}" for i in range(2001)]
    _write(tmp_path, "src/tiergate/big.py", "\n".join(core_lines) + "\n")

    result = _run_guard(tmp_path)

    assert result.returncode == 0
    assert "2001" in result.stderr
    assert "core-loc" in result.stderr


def test_core_loc_fails_above_2500(tmp_path: Path) -> None:
    core_lines = [f"V{i} = {i}" for i in range(2501)]
    _write(tmp_path, "src/tiergate/huge.py", "\n".join(core_lines) + "\n")

    result = _run_guard(tmp_path)

    assert result.returncode != 0
    assert "2501" in result.stderr
    assert "core-loc" in result.stderr


@pytest.mark.parametrize(
    "body",
    [
        "def stub() -> None:\n    pass\n",
        'def stub() -> None:\n    """Docstring."""\n    pass\n',
        "def stub() -> None:\n    ...\n",
        'def stub() -> None:\n    """Docstring."""\n    ...\n',
        "def stub() -> None:\n    raise NotImplementedError\n",
        'def stub() -> None:\n    raise NotImplementedError("todo")\n',
        "async def stub(flag: bool) -> int:\n"
        "    if flag:\n"
        "        raise NotImplementedError\n"
        "    return 1\n",
    ],
)
def test_rejects_stub_functions_in_src(tmp_path: Path, body: str) -> None:
    _write(tmp_path, "src/tiergate/stub.py", body)

    result = _run_guard(tmp_path)

    assert result.returncode != 0
    assert "src/tiergate/stub.py:" in result.stderr


def test_allows_protocol_overloads_and_empty_exception_classes(tmp_path: Path) -> None:
    source = (
        "import typing\n"
        "from typing import Protocol, TypeVar, overload\n\n"
        "T = TypeVar('T')\n\n"
        "class ProviderClient(Protocol):\n"
        "    def complete(self, text: str) -> str:\n"
        '        """Send a request."""\n'
        "        ...\n\n"
        "class GenericClient(typing.Protocol[T]):\n"
        "    def load(self) -> T:\n"
        "        ...\n\n"
        "class LegacyProtocol(Protocol):\n"
        "    def ping(self) -> None:\n"
        "        pass\n\n"
        "@overload\n"
        "def parse(raw: str) -> int: ...\n\n"
        "@typing.overload\n"
        "def parse(raw: bytes) -> str:\n"
        "    pass\n\n"
        "def parse(raw: str | bytes) -> int | str:\n"
        "    return 1 if isinstance(raw, str) else 'ok'\n\n"
        "class PolicyGateError(Exception):\n"
        "    pass\n"
    )
    _write(tmp_path, "src/tiergate/contracts.py", source)

    result = _run_guard(tmp_path)

    assert result.returncode == 0
    assert result.stderr == ""


@pytest.mark.parametrize(
    "snippet",
    [
        "import pytest\n\n@pytest.mark.skip\ndef test_a() -> None:\n    assert True\n",
        "import pytest\n\n@pytest.mark.xfail\ndef test_a() -> None:\n    assert True\n",
        "import pytest\n\n@pytest.mark.skip()\ndef test_a() -> None:\n    assert True\n",
        'import pytest\n\n@pytest.mark.skip(reason="todo")\n'
        "def test_a() -> None:\n    assert True\n",
        'import pytest\n\n@pytest.mark.xfail(reason="flaky")\n'
        "def test_a() -> None:\n    assert True\n",
        'import pytest\n\ndef test_a() -> None:\n    pytest.skip("blocked by #12")\n',
        'import pytest\n\ndef test_a() -> None:\n    pytest.skip(reason="later")\n',
        'import pytest\n\ndef test_a() -> None:\n    pytest.xfail(reason="later")\n',
    ],
)
def test_rejects_unreferenced_skips_and_xfails_in_tests(tmp_path: Path, snippet: str) -> None:
    _write(tmp_path, "tests/test_bad.py", snippet)

    result = _run_guard(tmp_path)

    assert result.returncode != 0
    assert "tests/test_bad.py:" in result.stderr


def test_allows_skips_and_xfails_with_issue_reason(tmp_path: Path) -> None:
    source = (
        "import pytest\n\n"
        '@pytest.mark.skip(reason="Waiting on #42")\n'
        "def test_a() -> None:\n"
        "    assert True\n\n"
        '@pytest.mark.xfail(reason="Tracked in #7")\n'
        "def test_b() -> None:\n"
        "    assert True\n\n"
        "def test_c() -> None:\n"
        '    pytest.skip(reason="Needs #9")\n\n'
        "def test_d() -> None:\n"
        '    pytest.xfail(reason="Upstream #108")\n'
    )
    _write(tmp_path, "tests/test_allowed.py", source)

    result = _run_guard(tmp_path)

    assert result.returncode == 0
    assert result.stderr == ""


def test_accepts_positional_paths_and_fails_on_syntax_error(tmp_path: Path) -> None:
    bad = _write(tmp_path, "src/tiergate/broken.py", "def broken(:\n")

    result = _run_guard(tmp_path, str(bad))

    assert result.returncode != 0
    assert "src/tiergate/broken.py:1:" in result.stderr


@pytest.mark.parametrize(
    ("snippet", "expected_line"),
    [
        (
            "from pydantic import BaseModel\n\nclass Payload(BaseModel):\n    name: str\n",
            3,
        ),
        (
            "import pydantic\n\nclass Payload(pydantic.BaseModel):\n    name: str\n",
            3,
        ),
        (
            "from pydantic import BaseModel, ConfigDict\n\n"
            "class Payload(BaseModel):\n"
            '    model_config = ConfigDict(extra="forbid")\n'
            "    name: str\n",
            3,
        ),
        (
            "from pydantic import BaseModel, ConfigDict\n\n"
            "class Payload(BaseModel):\n"
            "    model_config = ConfigDict(frozen=False)\n"
            "    name: str\n",
            3,
        ),
        (
            "from pydantic import BaseModel\n\n"
            "class Payload(BaseModel):\n"
            '    model_config = {"frozen": True}\n'
            "    name: str\n",
            3,
        ),
        (
            "from pydantic import BaseModel, ConfigDict\n\n"
            "class FrozenBase(BaseModel):\n"
            "    model_config = ConfigDict(frozen=True)\n\n"
            "class Child(FrozenBase):\n"
            "    model_config = ConfigDict(frozen=False)\n"
            "    name: str\n",
            6,
        ),
        (
            "from pydantic import BaseModel, ConfigDict\n\n"
            "class FrozenBase(BaseModel):\n"
            "    model_config = ConfigDict(frozen=True)\n\n"
            "class Child(FrozenBase, frozen=False):\n"
            "    name: str\n",
            6,
        ),
        (
            "from pydantic import BaseModel, ConfigDict\n\n"
            "class FrozenBase(BaseModel):\n"
            "    model_config = ConfigDict(frozen=True)\n\n"
            "class Child(FrozenBase, frozen=False):\n"
            "    model_config = ConfigDict(frozen=True)\n"
            "    name: str\n",
            6,
        ),
        (
            "from pydantic import BaseModel, ConfigDict\n\n"
            "class Model(BaseModel, frozen=False):\n"
            "    model_config = ConfigDict(frozen=True)\n"
            "    name: str\n",
            3,
        ),
        (
            "from pydantic import BaseModel, ConfigDict\n\n"
            "FLAG = True\n\n"
            "class FrozenBase(BaseModel):\n"
            "    model_config = ConfigDict(frozen=True)\n\n"
            "class Child(FrozenBase, frozen=FLAG):\n"
            "    name: str\n",
            8,
        ),
        (
            "from pydantic import BaseModel, ConfigDict\n\n"
            "kw = {'frozen': True}\n\n"
            "class FrozenBase(BaseModel):\n"
            "    model_config = ConfigDict(frozen=True)\n\n"
            "class Child(FrozenBase, **kw):\n"
            "    name: str\n",
            8,
        ),
        (
            "from pydantic import BaseModel, ConfigDict\n\n"
            "class FrozenBase(BaseModel):\n"
            "    model_config = ConfigDict(frozen=True)\n\n"
            "class Child(FrozenBase):\n"
            "    class Config:\n"
            "        frozen = False\n"
            "    name: str\n",
            6,
        ),
    ],
)
def test_rejects_mutable_basemodel_subclasses_in_src(
    tmp_path: Path,
    snippet: str,
    expected_line: int,
) -> None:
    _write(tmp_path, "src/tiergate/models.py", snippet)

    result = _run_guard(tmp_path)

    assert result.returncode != 0
    assert f"src/tiergate/models.py:{expected_line}:" in result.stderr
    assert "[frozen-model]" in result.stderr


def test_allows_frozen_basemodel_and_local_frozen_subclasses(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/tiergate/base.py",
        "from typing import ClassVar\n"
        "from pydantic import BaseModel, ConfigDict\n\n"
        "class FrozenBase(BaseModel):\n"
        "    model_config = ConfigDict(frozen=True)\n\n"
        "class StrictPayload(BaseModel):\n"
        '    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")\n'
        "    name: str\n\n"
        "class SameFileChild(FrozenBase):\n"
        "    value: int\n\n"
        "class GrandChild(SameFileChild):\n"
        "    extra_value: str\n\n"
        "class PlainHelper:\n"
        "    x: int = 1\n",
    )
    _write(
        tmp_path,
        "src/tiergate/child.py",
        "from tiergate.base import FrozenBase\n\nclass CrossFileChild(FrozenBase):\n    tag: str\n",
    )
    _write(
        tmp_path,
        "src/tiergate/rel_child.py",
        "from .base import FrozenBase\n\nclass RelativeChild(FrozenBase):\n    tag: str\n",
    )
    _write(
        tmp_path,
        "tests/test_models.py",
        "from pydantic import BaseModel\n\nclass TestOnlyModel(BaseModel):\n    name: str\n",
    )

    full_result = _run_guard(tmp_path)
    assert full_result.returncode == 0
    assert full_result.stderr == ""

    single_result = _run_guard(tmp_path, "src/tiergate/child.py")
    assert single_result.returncode == 0
    assert single_result.stderr == ""
