import json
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


@pytest.mark.parametrize(
    "adapter_path",
    [
        "src/tiergate/adapters/adk.py",
        "src/tiergate/adapters/adk/plugin.py",
    ],
)
def test_allows_adk_import_inside_adapters(tmp_path: Path, adapter_path: str) -> None:
    _write(
        tmp_path,
        adapter_path,
        "import adk\nfrom google.adk.agents import LlmAgent\n\ndef wrap() -> int:\n    return 1\n",
    )

    result = _run_guard(tmp_path)

    assert result.returncode == 0
    assert result.stderr == ""


@pytest.mark.parametrize(
    "forbidden_path",
    [
        "src/tiergate/context/guard.py",
        "src/tiergate/graph/runner.py",
        "src/tiergate/meta/optimizer.py",
        "src/tiergate/policies/engine.py",
        "src/tiergate/audit/models.py",
        "src/tiergate/adapters/__init__.py",
    ],
)
def test_rejects_adk_import_in_subpackages_and_adapters_init(
    tmp_path: Path,
    forbidden_path: str,
) -> None:
    _write(tmp_path, forbidden_path, "from google.adk.agents import LlmAgent\n")

    result = _run_guard(tmp_path)

    assert result.returncode != 0
    assert f"{forbidden_path}:1:" in result.stderr
    assert "[adk-isolation]" in result.stderr


@pytest.mark.parametrize(
    "import_stmt",
    [
        "import google.adk",
        "import google.adk.plugins",
        "from google.adk import plugins",
        "from google import adk",
        "import adk",
        "def lazy_adk() -> object:\n    import google.adk\n    return google.adk",
    ],
)
def test_rejects_all_adk_import_forms_in_audit(tmp_path: Path, import_stmt: str) -> None:
    _write(tmp_path, "src/tiergate/audit/sinks.py", f"{import_stmt}\n")

    result = _run_guard(tmp_path)

    assert result.returncode != 0
    assert "src/tiergate/audit/sinks.py:" in result.stderr
    assert "[adk-isolation]" in result.stderr
    assert "[unbucketed-module]" not in result.stderr


@pytest.mark.parametrize(
    "import_stmt",
    [
        "import google.adk",
        "import google.adk.plugins",
        "from google.adk import plugins",
        "from google import adk",
        "import adk",
    ],
)
def test_rejects_all_adk_import_forms_in_policies(tmp_path: Path, import_stmt: str) -> None:
    _write(tmp_path, "src/tiergate/policies/rules.py", f"{import_stmt}\n")

    result = _run_guard(tmp_path)

    assert result.returncode != 0
    assert "src/tiergate/policies/rules.py:1:" in result.stderr
    assert "[adk-isolation]" in result.stderr
    assert "[unbucketed-module]" not in result.stderr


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


def test_core_loc_passes_at_2520_and_fails_above_2520(tmp_path: Path) -> None:
    at_limit = [f"V{i} = {i}" for i in range(2520)]
    _write(tmp_path, "src/tiergate/big.py", "\n".join(at_limit) + "\n")

    ok_result = _run_guard(tmp_path)
    assert ok_result.returncode == 0
    assert "2520" in ok_result.stderr
    assert "core-loc" in ok_result.stderr

    over_limit = [f"V{i} = {i}" for i in range(2521)]
    _write(tmp_path, "src/tiergate/big.py", "\n".join(over_limit) + "\n")

    fail_result = _run_guard(tmp_path)
    assert fail_result.returncode != 0
    assert "2521" in fail_result.stderr
    assert "core-loc" in fail_result.stderr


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


@pytest.mark.parametrize(
    ("rel_path", "module_name", "limit"),
    [
        ("src/tiergate/context/projection.py", "context", 600),
        ("src/tiergate/graph/executor.py", "graph", 600),
        ("src/tiergate/meta/optimizer.py", "meta", 700),
        ("src/tiergate/policies/engine.py", "policies", 600),
        ("src/tiergate/audit/sinks.py", "audit", 500),
        ("src/tiergate/adapters/adk/plugin.py", "adapters/adk", 2530),
        ("src/tiergate/adapters/adk.py", "adapters/adk", 2530),
        ("src/tiergate/guard/loader.py", "guard", 980),
        ("src/tiergate/adapters/mcp/gate.py", "adapters/mcp", 680),
        ("src/tiergate/cli/main.py", "cli", 760),
        ("src/tiergate/proxy/runner.py", "proxy", 740),
        ("src/tiergate/policy_tools/scaffolder.py", "policy_tools", 760),
        ("src/tiergate/mcp_ext/surfaces.py", "mcp_ext", 1020),
        ("src/tiergate/proxy_http/wire.py", "proxy_http", 2100),
    ],
)
def test_per_module_loc_ceilings_pass_at_limit_and_fail_above(
    tmp_path: Path,
    rel_path: str,
    module_name: str,
    limit: int,
) -> None:
    at_limit = "\n".join(f"V{i} = {i}" for i in range(limit)) + "\n"
    _write(tmp_path, rel_path, at_limit)

    ok_result = _run_guard(tmp_path)
    assert ok_result.returncode == 0, ok_result.stderr
    assert ok_result.stderr == ""

    over_limit = "\n".join(f"V{i} = {i}" for i in range(limit + 1)) + "\n"
    _write(tmp_path, rel_path, over_limit)

    fail_result = _run_guard(tmp_path)
    assert fail_result.returncode != 0
    assert "[module-loc]" in fail_result.stderr
    assert module_name in fail_result.stderr
    assert str(limit + 1) in fail_result.stderr


def test_adk_ceiling_combines_monolithic_and_subpackage_files(tmp_path: Path) -> None:
    _write(tmp_path, "src/tiergate/adapters/adk.py", "\n".join(f"A{i} = {i}" for i in range(1265)))
    _write(
        tmp_path,
        "src/tiergate/adapters/adk/plugin.py",
        "\n".join(f"B{i} = {i}" for i in range(1266)),
    )

    result = _run_guard(tmp_path)
    assert result.returncode != 0
    assert "[module-loc]" in result.stderr
    assert "adapters/adk" in result.stderr
    assert "2531" in result.stderr


def test_audit_ceiling_combines_files_in_subpackage(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/tiergate/audit/__init__.py",
        "\n".join(f"A{i} = {i}" for i in range(250)),
    )
    _write(
        tmp_path,
        "src/tiergate/audit/sinks.py",
        "\n".join(f"B{i} = {i}" for i in range(251)),
    )

    result = _run_guard(tmp_path)
    assert result.returncode != 0
    assert "[module-loc]" in result.stderr
    assert "audit" in result.stderr
    assert "501" in result.stderr


def test_policies_ceiling_combines_files_in_subpackage(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/tiergate/policies/__init__.py",
        "\n".join(f"A{i} = {i}" for i in range(300)),
    )
    _write(
        tmp_path,
        "src/tiergate/policies/evaluator.py",
        "\n".join(f"B{i} = {i}" for i in range(301)),
    )

    result = _run_guard(tmp_path)
    assert result.returncode != 0
    assert "[module-loc]" in result.stderr
    assert "policies" in result.stderr
    assert "601" in result.stderr


@pytest.mark.parametrize(
    "unbucketed_path",
    [
        "src/tiergate/rogue/hidden.py",
        "src/tiergate/policy/hidden.py",
        "src/tiergate/adapters/other.py",
        "src/tiergate/adapters/extra/plugin.py",
    ],
)
def test_rejects_unbucketed_subpackage_under_src_tiergate(
    tmp_path: Path,
    unbucketed_path: str,
) -> None:
    _write(tmp_path, unbucketed_path, "VALUE = 1\n")

    result = _run_guard(tmp_path)
    assert result.returncode != 0
    assert "[unbucketed-module]" in result.stderr
    assert unbucketed_path in result.stderr


def test_anti_stub_and_frozen_model_apply_across_all_subpackages(tmp_path: Path) -> None:
    _write(tmp_path, "src/tiergate/context/a.py", "def todo() -> None:\n    pass\n")
    _write(
        tmp_path,
        "src/tiergate/graph/b.py",
        "from pydantic import BaseModel\n\nclass MutableSubtask(BaseModel):\n    name: str\n",
    )
    _write(
        tmp_path,
        "src/tiergate/meta/c.py",
        "from pydantic import BaseModel\n\nclass MutableCandidate(BaseModel):\n    name: str\n",
    )
    _write(
        tmp_path,
        "src/tiergate/policies/e.py",
        "from pydantic import BaseModel\n\nclass MutablePolicy(BaseModel):\n    name: str\n",
    )
    _write(
        tmp_path,
        "src/tiergate/audit/f.py",
        "from pydantic import BaseModel\n\nclass MutableAuditEvent(BaseModel):\n    name: str\n",
    )
    _write(
        tmp_path,
        "src/tiergate/adapters/adk/d.py",
        "def unfinished() -> int:\n    raise NotImplementedError\n",
    )
    _write(
        tmp_path,
        "src/tiergate/guard/g.py",
        "from pydantic import BaseModel\n\nclass MutableGuard(BaseModel):\n    name: str\n",
    )
    _write(
        tmp_path,
        "src/tiergate/adapters/mcp/h.py",
        "def unfinished_mcp() -> None:\n    pass\n",
    )
    _write(
        tmp_path,
        "src/tiergate/cli/i.py",
        "def unfinished_cli() -> None:\n    pass\n",
    )
    _write(
        tmp_path,
        "src/tiergate/proxy/j.py",
        "from pydantic import BaseModel\n\nclass MutableProxy(BaseModel):\n    name: str\n",
    )

    result = _run_guard(tmp_path)
    assert result.returncode != 0
    assert "src/tiergate/context/a.py:1: [anti-stub]" in result.stderr
    assert "src/tiergate/graph/b.py:3: [frozen-model]" in result.stderr
    assert "src/tiergate/meta/c.py:3: [frozen-model]" in result.stderr
    assert "src/tiergate/policies/e.py:3: [frozen-model]" in result.stderr
    assert "src/tiergate/audit/f.py:3: [frozen-model]" in result.stderr
    assert "src/tiergate/adapters/adk/d.py:2: [anti-stub]" in result.stderr
    assert "src/tiergate/guard/g.py:3: [frozen-model]" in result.stderr
    assert "src/tiergate/adapters/mcp/h.py:1: [anti-stub]" in result.stderr
    assert "src/tiergate/cli/i.py:1: [anti-stub]" in result.stderr
    assert "src/tiergate/proxy/j.py:3: [frozen-model]" in result.stderr


@pytest.mark.parametrize(
    "rel_path",
    [
        "src/tiergate/router.py",
        "src/tiergate/audit/models.py",
        "src/tiergate/audit/sinks.py",
        "src/tiergate/adapters/adk/plugin.py",
    ],
)
@pytest.mark.parametrize(
    "snippet",
    [
        "import opentelemetry\n",
        "from opentelemetry import trace\n",
        (
            "import importlib\n\n"
            "def f() -> object:\n"
            "    return importlib.import_module('opentelemetry.trace')\n"
        ),
        (
            "from importlib import import_module\n\n"
            "def f() -> object:\n"
            "    return import_module('opentelemetry.trace')\n"
        ),
        "def f() -> object:\n    return __import__('opentelemetry')\n",
    ],
)
def test_rejects_otel_imports_across_core_audit_and_adk(
    tmp_path: Path,
    rel_path: str,
    snippet: str,
) -> None:
    _write(tmp_path, rel_path, snippet)

    result = _run_guard(tmp_path)
    assert result.returncode != 0
    assert f"{rel_path}:" in result.stderr
    assert "[otel-isolation]" in result.stderr
    assert "[unbucketed-module]" not in result.stderr


@pytest.mark.parametrize(
    "snippet",
    [
        "import opentelemetry.trace as ot\n",
        "from opentelemetry.trace import get_current_span\n",
        "def f() -> object:\n    import opentelemetry\n    return opentelemetry\n",
        (
            "import importlib as il\n\n"
            "def f() -> object:\n"
            "    return il.import_module('opentelemetry.trace')\n"
        ),
        (
            "from importlib import import_module as im\n\n"
            "def f() -> object:\n"
            "    return im('opentelemetry.trace')\n"
        ),
        (
            "def f() -> object:\n"
            "    import importlib as il\n"
            "    return il.import_module(name='opentelemetry')\n"
        ),
        (
            "def f() -> object:\n"
            "    from importlib import import_module as im\n"
            "    return im('opentelemetry.sdk')\n"
        ),
        (
            "import builtins as b\n\n"
            "def f() -> object:\n"
            "    return b.__import__('opentelemetry.trace')\n"
        ),
        (
            "from builtins import __import__ as bi\n\n"
            "def f() -> object:\n"
            "    return bi('opentelemetry.trace')\n"
        ),
        (
            "import importlib\n\n"
            "def f() -> object:\n"
            "    return importlib.import_module('.trace', package='opentelemetry')\n"
        ),
    ],
)
def test_rejects_aliased_and_nested_otel_imports(tmp_path: Path, snippet: str) -> None:
    _write(tmp_path, "src/tiergate/context/guard.py", snippet)

    result = _run_guard(tmp_path)
    assert result.returncode != 0
    assert "src/tiergate/context/guard.py:" in result.stderr
    assert "[otel-isolation]" in result.stderr


@pytest.mark.parametrize(
    "snippet",
    [
        (
            "import importlib\n\n"
            "def _load_otel_trace() -> object:\n"
            '    return importlib.import_module("opentelemetry.trace")\n'
        ),
        (
            "def _load_otel_trace() -> object:\n"
            "    import importlib\n"
            '    return importlib.import_module("opentelemetry.trace")\n'
        ),
        (
            "from importlib import import_module\n\n"
            "def _load_otel_trace() -> object:\n"
            '    return import_module("opentelemetry.trace")\n'
        ),
    ],
)
def test_allows_lazy_otel_trace_loader_inside_audit_sinks(tmp_path: Path, snippet: str) -> None:
    _write(tmp_path, "src/tiergate/audit/sinks.py", snippet)

    result = _run_guard(tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""


@pytest.mark.parametrize(
    ("rel_path", "snippet"),
    [
        (
            "src/tiergate/audit/sinks.py",
            "import importlib\n"
            "import opentelemetry\n\n"
            "def _load_otel_trace() -> object:\n"
            '    return importlib.import_module("opentelemetry.trace")\n',
        ),
        (
            "src/tiergate/audit/sinks.py",
            "import importlib\n\n"
            'TOP = importlib.import_module("opentelemetry.trace")\n\n'
            "def _load_otel_trace() -> object:\n"
            '    return importlib.import_module("opentelemetry.trace")\n',
        ),
        (
            "src/tiergate/audit/sinks.py",
            "import importlib\n\n"
            "def _load_otel_trace() -> object:\n"
            '    return importlib.import_module("opentelemetry.trace")\n\n'
            "def other_helper() -> object:\n"
            '    return importlib.import_module("opentelemetry.trace")\n',
        ),
        (
            "src/tiergate/audit/sinks.py",
            "def _load_otel_trace() -> object:\n"
            "    import opentelemetry.trace\n"
            "    return opentelemetry.trace\n",
        ),
        (
            "src/tiergate/audit/sinks.py",
            'def _load_otel_trace() -> object:\n    return __import__("opentelemetry.trace")\n',
        ),
        (
            "src/tiergate/audit/sinks.py",
            "import importlib\n\n"
            "def _load_otel_trace() -> object:\n"
            '    return importlib.import_module("opentelemetry.sdk")\n',
        ),
        (
            "src/tiergate/audit/sinks.py",
            "import importlib\n\n"
            "def outer() -> object:\n"
            "    def _load_otel_trace() -> object:\n"
            '        return importlib.import_module("opentelemetry.trace")\n'
            "    return _load_otel_trace()\n",
        ),
        (
            "src/tiergate/audit/sinks.py",
            "from importlib import import_module\n\n"
            "class OtelSpanAuditSink:\n"
            "    def _load_otel_trace(self) -> object:\n"
            '        return import_module("opentelemetry.trace")\n',
        ),
        (
            "src/tiergate/audit/sinks.py",
            "import importlib\n\n"
            "class X:\n"
            "    def _load_otel_trace(self) -> object:\n"
            '        return importlib.import_module("opentelemetry.trace")\n',
        ),
        (
            "src/tiergate/audit/sinks.py",
            "import importlib\n\n"
            "async def _load_otel_trace() -> object:\n"
            '    return importlib.import_module("opentelemetry.trace")\n',
        ),
        (
            "src/tiergate/audit/sinks.py",
            "import importlib\n\n"
            "def _load_otel_trace() -> object:\n"
            '    fn = lambda: importlib.import_module("opentelemetry.trace")\n'
            "    return fn()\n",
        ),
        (
            "src/tiergate/audit/sinks.py",
            "import importlib\n\n"
            "def _load_otel_trace() -> object:\n"
            "    class Inner:\n"
            '        mod = importlib.import_module("opentelemetry.trace")\n'
            "    return Inner.mod\n",
        ),
        (
            "src/tiergate/audit/sinks.py",
            "import importlib\n\n"
            "def _load_otel_trace(\n"
            '    mod: object = importlib.import_module("opentelemetry.trace"),\n'
            ") -> object:\n"
            "    return mod\n",
        ),
        (
            "src/tiergate/audit/sinks.py",
            "import importlib\n\n"
            "def dec(_: object) -> object:\n"
            "    return lambda fn: fn\n\n"
            '@dec(importlib.import_module("opentelemetry.trace"))\n'
            "def _load_otel_trace() -> object:\n"
            "    return None\n",
        ),
        (
            "src/tiergate/audit/sinks.py",
            "import importlib\n\n"
            "def _load_otel_trace[\n"
            '    T: importlib.import_module("opentelemetry.trace").Span\n'
            "]() -> object:\n"
            "    return None\n",
        ),
        (
            "src/tiergate/audit/sinks.py",
            "import importlib\n\n"
            "def _load_otel_trace() -> object:\n"
            '    type Inner = importlib.import_module("opentelemetry.trace")\n'
            "    return Inner\n",
        ),
        (
            "src/tiergate/audit/sinks.py",
            "import importlib\n\n"
            "def _load_otel_trace() -> object:\n"
            '    def inner[T: importlib.import_module("opentelemetry.trace").Span]() -> int:\n'
            "        return 1\n"
            "    return inner()\n",
        ),
        (
            "src/tiergate/audit/sinks.py",
            "import importlib\n\n"
            "def _load_otel_trace() -> object:\n"
            "    async def inner[\n"
            '        T: importlib.import_module("opentelemetry.trace").Span\n'
            "    ]() -> int:\n"
            "        return 1\n"
            "    return inner\n",
        ),
        (
            "src/tiergate/audit/sinks.py",
            "import importlib\n\n"
            "def _load_otel_trace() -> object:\n"
            '    class Inner[T: importlib.import_module("opentelemetry.trace").Span]:\n'
            "        x: int = 1\n"
            "    return Inner\n",
        ),
        (
            "src/tiergate/audit/sinks.py",
            "import importlib\n\n"
            "def _load_otel_trace() -> object:\n"
            '    def inner(x: object = importlib.import_module("opentelemetry.trace")) -> object:\n'
            "        return x\n"
            "    return inner()\n",
        ),
        (
            "src/tiergate/audit/sinks.py",
            "import importlib\n\n"
            "def _load_otel_trace() -> object:\n"
            '    def inner() -> importlib.import_module("opentelemetry.trace").Span:\n'
            "        return 1\n"
            "    return inner\n",
        ),
        (
            "src/tiergate/audit/sinks.py",
            "import importlib\n\n"
            "def dec(_: object) -> object:\n"
            "    return lambda fn: fn\n\n"
            "def _load_otel_trace() -> object:\n"
            '    @dec(importlib.import_module("opentelemetry.trace"))\n'
            "    def inner() -> int:\n"
            "        return 1\n"
            "    return inner\n",
        ),
        (
            "src/tiergate/audit/sinks.py",
            "import importlib\n\n"
            "def _load_otel_trace() -> object:\n"
            '    return (importlib.import_module("opentelemetry.trace") for _ in ())\n',
        ),
        (
            "src/tiergate/audit/sinks.py",
            "import importlib\n\n"
            "def _load_otel_trace() -> object:\n"
            '    return [importlib.import_module("opentelemetry.trace") for _ in (1,)]\n',
        ),
        (
            "src/tiergate/audit/sinks.py",
            "import importlib\n\n"
            "def _load_otel_trace() -> object:\n"
            '    return {importlib.import_module("opentelemetry.trace") for _ in (1,)}\n',
        ),
        (
            "src/tiergate/audit/sinks.py",
            "import importlib\n\n"
            "def _load_otel_trace() -> object:\n"
            '    return {k: importlib.import_module("opentelemetry.trace") for k in (1,)}\n',
        ),
        (
            "src/tiergate/audit/sinks.py",
            "import importlib\n\n"
            "def _load_otel_trace() -> object:\n"
            '    _ = importlib.import_module("opentelemetry.trace")\n'
            '    return importlib.import_module("opentelemetry.trace")\n',
        ),
        (
            "src/tiergate/audit/sinks.py",
            "import importlib\n\n"
            "def _load_otel_trace() -> object:\n"
            '    return importlib.import_module("opentelemetry.trace")\n\n'
            "def _load_otel_trace() -> object:\n"
            '    return importlib.import_module("opentelemetry.trace")\n',
        ),
        (
            "src/tiergate/audit/sinks.py",
            "import importlib\n\n"
            "def _load_otel_trace(x: object) -> object:\n"
            '    return importlib.import_module("opentelemetry.trace")\n',
        ),
        (
            "src/tiergate/audit/sinks.py",
            "import importlib\n\n"
            "def _load_otel_trace(*args: object) -> object:\n"
            '    return importlib.import_module("opentelemetry.trace")\n',
        ),
        (
            "src/tiergate/router.py",
            "import importlib\n\n"
            'def f[T: importlib.import_module("opentelemetry.trace").Span](x: T) -> T:\n'
            "    return x\n",
        ),
        (
            "src/tiergate/router.py",
            "import importlib\n\n"
            'async def af[T: importlib.import_module("opentelemetry.trace").Span](x: T) -> T:\n'
            "    return x\n",
        ),
        (
            "src/tiergate/router.py",
            "import importlib\n\n"
            'class C[T: importlib.import_module("opentelemetry.trace").Span]:\n'
            "    value: int = 1\n",
        ),
        (
            "src/tiergate/router.py",
            "import importlib\n\n"
            'type Alias[T: importlib.import_module("opentelemetry.trace").Span] = list[T]\n',
        ),
        (
            "src/tiergate/router.py",
            "import importlib\n\n"
            'type DirectAlias = importlib.import_module("opentelemetry.trace")\n',
        ),
        (
            "src/tiergate/audit/models.py",
            "import importlib\n\n"
            "def _load_otel_trace() -> object:\n"
            '    return importlib.import_module("opentelemetry.trace")\n',
        ),
        (
            "src/tiergate/adapters/adk/plugin.py",
            "import importlib\n\n"
            "def _load_otel_trace() -> object:\n"
            '    return importlib.import_module("opentelemetry.trace")\n',
        ),
    ],
)
def test_rejects_otel_escape_hatches_outside_designated_loader(
    tmp_path: Path,
    rel_path: str,
    snippet: str,
) -> None:
    _write(tmp_path, rel_path, snippet)

    result = _run_guard(tmp_path)
    assert result.returncode != 0
    assert f"{rel_path}:" in result.stderr
    assert "[otel-isolation]" in result.stderr


def test_allows_non_otel_dynamic_imports_without_audit_directory(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/tiergate/core.py",
        "import importlib\n\n"
        "def load_std() -> tuple[object, object]:\n"
        '    return importlib.import_module("json"), __import__("math")\n',
    )

    result = _run_guard(tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""


def test_print_and_verify_immutable_hashes_and_detect_drift(tmp_path: Path) -> None:
    expected_policy_sha = "1186b31d027307fc845992cc9d2521e1d6b23d44c7d6bbe7eed68714d9d26e14"
    expected_grader_sha = "c71b3e46e3e0175719ccd70feb7c052d233e45413271054f7a22b192e85b6117"
    policy_path = _write(tmp_path, "src/tiergate/policy.py", "POLICY = 1\n")
    grader_path = _write(tmp_path, "src/tiergate/grader.py", "GRADER = 1\n")

    printed = _run_guard(tmp_path, "--print-hashes")
    assert printed.returncode == 0, printed.stderr
    assert printed.stderr == ""
    parsed = json.loads(printed.stdout)
    assert parsed == {
        "src/tiergate/grader.py": expected_grader_sha,
        "src/tiergate/policy.py": expected_policy_sha,
    }

    manifest = tmp_path / "immutable_hashes.json"
    manifest.write_text(printed.stdout, encoding="utf-8")

    ok = _run_guard(tmp_path, "--verify-hashes", str(manifest))
    assert ok.returncode == 0, ok.stderr
    assert ok.stderr == ""

    # Mutating policy.py fails closed with [hash-drift].
    policy_path.write_text("POLICY = 2\n", encoding="utf-8")
    policy_drift = _run_guard(tmp_path, "--verify-hashes", str(manifest))
    assert policy_drift.returncode != 0
    assert "[hash-drift]" in policy_drift.stderr
    assert "src/tiergate/policy.py" in policy_drift.stderr

    # Restoring policy.py and mutating grader.py fails closed with [hash-drift].
    policy_path.write_text("POLICY = 1\n", encoding="utf-8")
    grader_path.write_text("GRADER = 2\n", encoding="utf-8")
    grader_drift = _run_guard(tmp_path, "--verify-hashes", str(manifest))
    assert grader_drift.returncode != 0
    assert "[hash-drift]" in grader_drift.stderr
    assert "src/tiergate/grader.py" in grader_drift.stderr

    # Missing required target in manifest fails closed.
    incomplete = tmp_path / "incomplete.json"
    incomplete.write_text(json.dumps({"src/tiergate/policy.py": expected_policy_sha}), "utf-8")
    missing_key = _run_guard(tmp_path, "--verify-hashes", str(incomplete))
    assert missing_key.returncode != 0
    assert "[hash-drift]" in missing_key.stderr
    assert "src/tiergate/grader.py" in missing_key.stderr

    # Path traversal target pointing to a REAL outside file with matching SHA-256 fails closed.
    repo_root = tmp_path / "repo"
    _write(repo_root, "src/tiergate/policy.py", "POLICY = 1\n")
    _write(repo_root, "src/tiergate/grader.py", "GRADER = 1\n")
    outside_file = tmp_path / "outside.py"
    outside_file.write_text("POLICY = 1\n", encoding="utf-8")

    traversal = tmp_path / "traversal.json"
    traversal.write_text(
        json.dumps(
            {
                "src/tiergate/policy.py": expected_policy_sha,
                "src/tiergate/grader.py": expected_grader_sha,
                "../outside.py": expected_policy_sha,
            }
        ),
        "utf-8",
    )
    escaped = _run_guard(repo_root, "--verify-hashes", str(traversal))
    assert escaped.returncode != 0
    assert "[hash-drift]" in escaped.stderr
    assert "../outside.py" in escaped.stderr
    assert "escapes repository root" in escaped.stderr

    # Outside symlink inside repo pointing to an outside file with identical bytes fails closed.
    symlink_target = repo_root / "src" / "tiergate" / "escaped_link.py"
    symlink_target.symlink_to(outside_file)
    symlink_manifest = tmp_path / "symlink.json"
    symlink_manifest.write_text(
        json.dumps(
            {
                "src/tiergate/policy.py": expected_policy_sha,
                "src/tiergate/grader.py": expected_grader_sha,
                "src/tiergate/escaped_link.py": expected_policy_sha,
            }
        ),
        "utf-8",
    )
    escaped_link = _run_guard(repo_root, "--verify-hashes", str(symlink_manifest))
    assert escaped_link.returncode != 0
    assert "[hash-drift]" in escaped_link.stderr
    assert "src/tiergate/escaped_link.py" in escaped_link.stderr
    assert "escapes repository root" in escaped_link.stderr

    # Deleting an immutable target fails closed on both --print-hashes and --verify-hashes.
    grader_path.unlink()
    missing_print = _run_guard(tmp_path, "--print-hashes")
    assert missing_print.returncode != 0
    assert "src/tiergate/grader.py" in missing_print.stderr
    missing_verify = _run_guard(tmp_path, "--verify-hashes", str(manifest))
    assert missing_verify.returncode != 0
    assert "[hash-drift]" in missing_verify.stderr
    assert "src/tiergate/grader.py" in missing_verify.stderr


@pytest.mark.parametrize(
    "bad_digest",
    [
        "not-a-sha256",
        "A" * 64,
        "g" * 64,
        12345,
        "",
    ],
)
def test_verify_hashes_rejects_invalid_digest_format(
    tmp_path: Path,
    bad_digest: object,
) -> None:
    expected_grader_sha = "c71b3e46e3e0175719ccd70feb7c052d233e45413271054f7a22b192e85b6117"
    _write(tmp_path, "src/tiergate/policy.py", "POLICY = 1\n")
    _write(tmp_path, "src/tiergate/grader.py", "GRADER = 1\n")
    manifest = tmp_path / "bad_digest.json"
    manifest.write_text(
        json.dumps(
            {
                "src/tiergate/policy.py": bad_digest,
                "src/tiergate/grader.py": expected_grader_sha,
            }
        ),
        encoding="utf-8",
    )

    result = _run_guard(tmp_path, "--verify-hashes", str(manifest))
    assert result.returncode == 1
    assert "[hash-drift]" in result.stderr
    assert "invalid SHA-256 digest" in result.stderr
    assert "Traceback" not in result.stderr


def test_verify_hashes_handles_malformed_and_unreadable_manifests_without_traceback(
    tmp_path: Path,
) -> None:
    expected_policy_sha = "1186b31d027307fc845992cc9d2521e1d6b23d44c7d6bbe7eed68714d9d26e14"
    expected_grader_sha = "c71b3e46e3e0175719ccd70feb7c052d233e45413271054f7a22b192e85b6117"
    _write(tmp_path, "src/tiergate/policy.py", "POLICY = 1\n")
    _write(tmp_path, "src/tiergate/grader.py", "GRADER = 1\n")

    # 1) Missing manifest path (OSError).
    missing = _run_guard(tmp_path, "--verify-hashes", str(tmp_path / "missing.json"))
    assert missing.returncode == 1
    assert "[hash-drift]" in missing.stderr
    assert "failed to load hash manifest" in missing.stderr
    assert "Traceback" not in missing.stderr

    # 2) Directory manifest path (IsADirectoryError / OSError).
    dir_manifest = tmp_path / "manifest_dir"
    dir_manifest.mkdir()
    dir_res = _run_guard(tmp_path, "--verify-hashes", str(dir_manifest))
    assert dir_res.returncode == 1
    assert "[hash-drift]" in dir_res.stderr
    assert "failed to load hash manifest" in dir_res.stderr
    assert "Traceback" not in dir_res.stderr

    # 3) Malformed JSON (JSONDecodeError).
    malformed = tmp_path / "malformed.json"
    malformed.write_text("{not valid json", encoding="utf-8")
    malformed_res = _run_guard(tmp_path, "--verify-hashes", str(malformed))
    assert malformed_res.returncode == 1
    assert "[hash-drift]" in malformed_res.stderr
    assert "failed to load hash manifest" in malformed_res.stderr
    assert "Traceback" not in malformed_res.stderr

    # 4) Non-UTF-8 binary manifest (UnicodeDecodeError).
    non_utf8 = tmp_path / "non_utf8.json"
    non_utf8.write_bytes(b"\xff\xfe\x80\x81")
    non_utf8_res = _run_guard(tmp_path, "--verify-hashes", str(non_utf8))
    assert non_utf8_res.returncode == 1
    assert "[hash-drift]" in non_utf8_res.stderr
    assert "failed to load hash manifest" in non_utf8_res.stderr
    assert "Traceback" not in non_utf8_res.stderr

    # 5) Deeply nested JSON (RecursionError).
    deep_json = tmp_path / "deep.json"
    deep_json.write_text("[" * 200000 + "]" * 200000, encoding="utf-8")
    deep_res = _run_guard(tmp_path, "--verify-hashes", str(deep_json))
    assert deep_res.returncode == 1
    assert "[hash-drift]" in deep_res.stderr
    assert "failed to load hash manifest" in deep_res.stderr
    assert "Traceback" not in deep_res.stderr

    # 6) NUL-byte key in manifest (ValueError in Path.resolve).
    nul_manifest = tmp_path / "nul_key.json"
    nul_manifest.write_text(
        json.dumps(
            {
                "src/tiergate/policy.py": expected_policy_sha,
                "src/tiergate/grader.py": expected_grader_sha,
                "src/tiergate/bad\x00key.py": expected_policy_sha,
            }
        ),
        encoding="utf-8",
    )
    nul_res = _run_guard(tmp_path, "--verify-hashes", str(nul_manifest))
    assert nul_res.returncode == 1
    assert "[hash-drift]" in nul_res.stderr
    assert "Traceback" not in nul_res.stderr


def test_guard_and_mcp_ceilings_combine_files_in_subpackage(tmp_path: Path) -> None:
    _write(tmp_path, "src/tiergate/guard/__init__.py", "\n".join(f"A{i} = {i}" for i in range(490)))
    _write(tmp_path, "src/tiergate/guard/loader.py", "\n".join(f"B{i} = {i}" for i in range(491)))
    _write(
        tmp_path,
        "src/tiergate/adapters/mcp/__init__.py",
        "\n".join(f"C{i} = {i}" for i in range(340)),
    )
    _write(
        tmp_path,
        "src/tiergate/adapters/mcp/gate.py",
        "\n".join(f"D{i} = {i}" for i in range(341)),
    )
    _write(tmp_path, "src/tiergate/cli/__init__.py", "\n".join(f"E{i} = {i}" for i in range(380)))
    _write(tmp_path, "src/tiergate/cli/main.py", "\n".join(f"F{i} = {i}" for i in range(381)))
    _write(tmp_path, "src/tiergate/proxy/__init__.py", "\n".join(f"G{i} = {i}" for i in range(370)))
    _write(tmp_path, "src/tiergate/proxy/runner.py", "\n".join(f"H{i} = {i}" for i in range(371)))
    _write(
        tmp_path,
        "src/tiergate/policy_tools/__init__.py",
        "\n".join(f"I{i} = {i}" for i in range(380)),
    )
    _write(
        tmp_path,
        "src/tiergate/policy_tools/scaffolder.py",
        "\n".join(f"J{i} = {i}" for i in range(381)),
    )
    _write(
        tmp_path,
        "src/tiergate/mcp_ext/__init__.py",
        "\n".join(f"K{i} = {i}" for i in range(510)),
    )
    _write(
        tmp_path,
        "src/tiergate/mcp_ext/surfaces.py",
        "\n".join(f"L{i} = {i}" for i in range(511)),
    )
    _write(
        tmp_path,
        "src/tiergate/proxy_http/__init__.py",
        "\n".join(f"M{i} = {i}" for i in range(1050)),
    )
    _write(
        tmp_path,
        "src/tiergate/proxy_http/wire.py",
        "\n".join(f"N{i} = {i}" for i in range(1051)),
    )

    result = _run_guard(tmp_path)
    assert result.returncode != 0
    assert "[module-loc]" in result.stderr
    assert "guard LOC is 981" in result.stderr
    assert "adapters/mcp LOC is 681" in result.stderr
    assert "cli LOC is 761" in result.stderr
    assert "proxy LOC is 741" in result.stderr
    assert "policy_tools LOC is 761" in result.stderr
    assert "mcp_ext LOC is 1021" in result.stderr
    assert "proxy_http LOC is 2101" in result.stderr


@pytest.mark.parametrize(
    "forbidden_path",
    [
        "src/tiergate/guard/loader.py",
        "src/tiergate/adapters/mcp/gate.py",
    ],
)
def test_rejects_adk_and_otel_imports_in_guard_and_mcp(
    tmp_path: Path,
    forbidden_path: str,
) -> None:
    _write(
        tmp_path,
        forbidden_path,
        "from google.adk.agents import LlmAgent\nimport opentelemetry\n",
    )

    result = _run_guard(tmp_path)
    assert result.returncode != 0
    assert "[adk-isolation]" in result.stderr
    assert "[otel-isolation]" in result.stderr
    assert "[unbucketed-module]" not in result.stderr


@pytest.mark.parametrize(
    "rel_path",
    [
        "src/tiergate/router.py",
        "src/tiergate/guard/other.py",
        "src/tiergate/guard/loader.py",
        "src/tiergate/adapters/mcp/gate.py",
        "src/tiergate/adapters/adk/plugin.py",
        "src/tiergate/audit/sinks.py",
    ],
)
@pytest.mark.parametrize(
    "snippet",
    [
        "import yaml\n",
        "import yaml.loader\n",
        "from yaml import safe_load\n",
        ('import importlib\n\ndef f() -> object:\n    return importlib.import_module("yaml")\n'),
        (
            "from importlib import import_module as im\n\n"
            "def f() -> object:\n"
            '    return im("yaml.loader")\n'
        ),
        'def f() -> object:\n    return __import__("yaml")\n',
        (
            "import importlib\n\n"
            "def f() -> object:\n"
            '    return importlib.import_module(".loader", package="yaml")\n'
        ),
    ],
)
def test_rejects_yaml_imports_across_src(
    tmp_path: Path,
    rel_path: str,
    snippet: str,
) -> None:
    _write(tmp_path, rel_path, snippet)

    result = _run_guard(tmp_path)
    assert result.returncode != 0
    assert f"{rel_path}:" in result.stderr
    assert "[yaml-isolation]" in result.stderr
    assert "[unbucketed-module]" not in result.stderr


@pytest.mark.parametrize(
    "snippet",
    [
        (
            "import importlib\n\n"
            "def _load_yaml_module() -> object:\n"
            '    return importlib.import_module("yaml")\n'
        ),
        (
            "def _load_yaml_module() -> object:\n"
            "    import importlib\n"
            '    return importlib.import_module("yaml")\n'
        ),
        (
            "from importlib import import_module\n\n"
            "def _load_yaml_module() -> object:\n"
            '    return import_module("yaml")\n'
        ),
    ],
)
def test_allows_single_lazy_yaml_loader_in_guard_loader(tmp_path: Path, snippet: str) -> None:
    _write(tmp_path, "src/tiergate/guard/loader.py", snippet)

    result = _run_guard(tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""


@pytest.mark.parametrize(
    ("rel_path", "snippet"),
    [
        (
            "src/tiergate/guard/loader.py",
            "import importlib\n\n"
            "def _load_yaml_module() -> object:\n"
            '    _ = importlib.import_module("yaml")\n'
            '    return importlib.import_module("yaml")\n',
        ),
        (
            "src/tiergate/guard/loader.py",
            'def _load_yaml_module() -> object:\n    return __import__("yaml")\n',
        ),
        (
            "src/tiergate/guard/loader.py",
            "import importlib\n\n"
            "def _load_yaml_module() -> object:\n"
            '    return importlib.import_module("yaml.loader")\n',
        ),
        (
            "src/tiergate/guard/loader.py",
            "import importlib\n\n"
            "def _load_yaml_module(x: object) -> object:\n"
            '    return importlib.import_module("yaml")\n',
        ),
        (
            "src/tiergate/guard/loader.py",
            "import importlib\n\n"
            "async def _load_yaml_module() -> object:\n"
            '    return importlib.import_module("yaml")\n',
        ),
        (
            "src/tiergate/guard/loader.py",
            "import importlib\n\n"
            "class Loader:\n"
            "    def _load_yaml_module(self) -> object:\n"
            '        return importlib.import_module("yaml")\n',
        ),
        (
            "src/tiergate/guard/loader.py",
            "import importlib\n\n"
            'TOP = importlib.import_module("yaml")\n\n'
            "def _load_yaml_module() -> object:\n"
            '    return importlib.import_module("yaml")\n',
        ),
        (
            "src/tiergate/guard/other.py",
            "import importlib\n\n"
            "def _load_yaml_module() -> object:\n"
            '    return importlib.import_module("yaml")\n',
        ),
    ],
)
def test_rejects_yaml_escape_hatches(tmp_path: Path, rel_path: str, snippet: str) -> None:
    _write(tmp_path, rel_path, snippet)

    result = _run_guard(tmp_path)
    assert result.returncode != 0
    assert f"{rel_path}:" in result.stderr
    assert "[yaml-isolation]" in result.stderr


@pytest.mark.parametrize(
    "rel_path",
    [
        "src/tiergate/router.py",
        "src/tiergate/guard/loader.py",
        "src/tiergate/policies/models.py",
        "src/tiergate/audit/sinks.py",
        "src/tiergate/adapters/__init__.py",
        "src/tiergate/adapters/adk/plugin.py",
    ],
)
@pytest.mark.parametrize(
    "snippet",
    [
        "import mcp\n",
        "import mcp.types\n",
        "from mcp import types\n",
        "from mcp.types import CallToolResult\n",
        "def f() -> object:\n    import mcp\n    return mcp\n",
        ('import importlib\n\ndef f() -> object:\n    return importlib.import_module("mcp")\n'),
        (
            "from importlib import import_module as im\n\n"
            "def f() -> object:\n"
            '    return im("mcp.types")\n'
        ),
        'def f() -> object:\n    return __import__("mcp.types")\n',
        (
            "import importlib\n\n"
            "def f() -> object:\n"
            '    return importlib.import_module(".types", package="mcp")\n'
        ),
    ],
)
def test_rejects_mcp_imports_outside_mcp_adapter(
    tmp_path: Path,
    rel_path: str,
    snippet: str,
) -> None:
    _write(tmp_path, rel_path, snippet)

    result = _run_guard(tmp_path)
    assert result.returncode != 0
    assert f"{rel_path}:" in result.stderr
    assert "[mcp-isolation]" in result.stderr
    assert "[unbucketed-module]" not in result.stderr


@pytest.mark.parametrize(
    "snippet",
    [
        "import mcp\n",
        "from mcp import types\n",
        "class Gate:\n    import mcp\n",
        "class Gate:\n    from mcp.types import CallToolResult\n",
        'import importlib\n\nMOD = importlib.import_module("mcp")\n',
        'from importlib import import_module as im\n\nMOD = im("mcp.types")\n',
        'MOD = __import__("mcp")\n',
        'import builtins as b\n\nMOD = b.__import__("mcp.types")\n',
        'import importlib\n\nclass Gate:\n    MOD = importlib.import_module("mcp.types")\n',
        'class Gate:\n    MOD = __import__("mcp")\n',
        (
            "import importlib\n\n"
            'def load(mod: object = importlib.import_module("mcp")) -> object:\n'
            "    return mod\n"
        ),
        (
            "import importlib\n\n"
            "def dec(_: object) -> object:\n"
            "    return lambda fn: fn\n\n"
            '@dec(importlib.import_module("mcp"))\n'
            "def load() -> int:\n"
            "    return 1\n"
        ),
        ('import importlib\n\nMODS = [importlib.import_module("mcp.types") for _ in (1,)]\n'),
    ],
)
def test_rejects_eager_mcp_imports_inside_mcp_adapter(tmp_path: Path, snippet: str) -> None:
    _write(tmp_path, "src/tiergate/adapters/mcp/gate.py", snippet)

    result = _run_guard(tmp_path)
    assert result.returncode != 0
    assert "src/tiergate/adapters/mcp/gate.py:" in result.stderr
    assert "[mcp-isolation]" in result.stderr


def test_allows_lazy_function_scoped_mcp_imports_inside_mcp_adapter(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/tiergate/adapters/mcp/gate.py",
        "import importlib\n\n"
        "def load_dynamic() -> object:\n"
        '    return importlib.import_module("mcp.types")\n\n'
        "def load_static() -> object:\n"
        "    from mcp import types\n"
        "    return types\n\n"
        "class Gate:\n"
        "    async def load_async(self) -> object:\n"
        "        import mcp.types\n"
        "        return mcp.types\n",
    )

    result = _run_guard(tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""


def test_allows_valid_cli_imports_and_lazy_proxy_inside_mcp_proxy_dispatch(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path,
        "src/tiergate/cli/__init__.py",
        "from __future__ import annotations\n"
        "import argparse\n"
        "import importlib\n"
        "import json\n"
        "import sys\n"
        "from pathlib import Path\n"
        "from tiergate import PolicyGateVerdict\n"
        "from tiergate.audit import REASON_CODE_DEFAULT_DETAILS\n"
        "from tiergate.guard import load_tool_policy\n"
        "from tiergate.models import canonical_json_dumps\n"
        "from tiergate.policies import ToolPolicy\n"
        "from tiergate.policy_tools import scaffold_policy\n"
        "from . import helper\n\n"
        "def _dispatch_mcp_proxy() -> object:\n"
        "    from tiergate.proxy import run_stdio_proxy\n"
        "    return run_stdio_proxy\n",
    )
    _write(
        tmp_path,
        "src/tiergate/cli/helper.py",
        "import importlib\n\n"
        "async def _dispatch_mcp_proxy() -> object:\n"
        '    return importlib.import_module("tiergate.proxy.runner")\n',
    )

    result = _run_guard(tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""


@pytest.mark.parametrize(
    "snippet",
    [
        "import google.adk\n",
        "from google.adk import agents\n",
        "import opentelemetry\n",
        "import yaml\n",
        "from yaml import safe_load\n",
        "import mcp\n",
        "from mcp import types\n",
        "def f() -> object:\n    import mcp\n    return mcp\n",
        'import importlib\n\ndef f() -> object:\n    return importlib.import_module("mcp.types")\n',
        "import click\n",
        "import typer\n",
        "import pydantic\n",
        "from pydantic import BaseModel\n",
        "import tiergate.adapters.mcp\n",
        "from tiergate.adapters.adk import TiergateAdkPlugin\n",
        "from tiergate import adapters\n",
        "from tiergate.context import quarantine_tool_output\n",
        "from tiergate.graph import TaskGraph\n",
        "from tiergate.meta import MetaHarness\n",
        "from tiergate.mcp_ext import surfaces\n",
        "from tiergate import mcp_ext\n",
        "from ..mcp_ext import surfaces\n",
        'def f() -> object:\n    return __import__("tiergate", fromlist=["mcp_ext"])\n',
        "from ..adapters import mcp\n",
        "import tiergate.proxy\n",
        "from tiergate.proxy import run_stdio_proxy\n",
        "from tiergate import proxy\n",
        "from ..proxy import run_stdio_proxy\n",
        'import importlib\n\nMOD = importlib.import_module("tiergate.proxy")\n',
        'MOD = __import__("tiergate.proxy")\n',
        "class C:\n    import tiergate.proxy\n",
        "def _run_validate() -> object:\n    import tiergate.proxy\n    return tiergate.proxy\n",
        (
            "def _run_simulate() -> object:\n"
            "    from tiergate.proxy import run_stdio_proxy\n"
            "    return run_stdio_proxy\n"
        ),
        (
            "import importlib\n\n"
            "def _run_validate() -> object:\n"
            '    return importlib.import_module("tiergate.proxy")\n'
        ),
        (
            "import importlib\n\n"
            "def _dispatch_mcp_proxy(\n"
            '    x: object = importlib.import_module("tiergate.proxy"),\n'
            ") -> object:\n"
            "    return x\n"
        ),
        (
            "import importlib\n\n"
            "def dec(_: object) -> object:\n"
            "    return lambda fn: fn\n\n"
            '@dec(importlib.import_module("tiergate.proxy"))\n'
            "def _dispatch_mcp_proxy() -> int:\n"
            "    return 1\n"
        ),
        (
            "def not_mcp_proxy_validate() -> object:\n"
            "    from tiergate.proxy import run_stdio_proxy\n"
            "    return run_stdio_proxy\n"
        ),
        (
            "def _build_mcp_proxy_config() -> object:\n"
            "    import tiergate.proxy\n"
            "    return tiergate.proxy\n"
        ),
        (
            "import importlib\n\n"
            "def f() -> object:\n"
            '    return importlib.import_module("..context", package=__package__)\n'
        ),
        (
            "import importlib\n\n"
            "def f() -> object:\n"
            '    return importlib.import_module("..adapters.mcp", __package__)\n'
        ),
        ('import importlib\n\ndef f() -> object:\n    return importlib.__import__("yaml")\n'),
        ('def f() -> object:\n    return __import__("tiergate", fromlist=["adapters"])\n'),
        ('def f() -> object:\n    return __import__("tiergate", fromlist=["proxy"])\n'),
        (
            "import importlib\n\n"
            "def f(name: str) -> object:\n"
            "    return importlib.import_module(name)\n"
        ),
        (
            "import importlib\n\n"
            "def f() -> object:\n"
            "    loader = importlib.import_module\n"
            '    return loader("yaml")\n'
        ),
    ],
)
def test_rejects_forbidden_cli_imports(tmp_path: Path, snippet: str) -> None:
    _write(tmp_path, "src/tiergate/cli/main.py", snippet)

    result = _run_guard(tmp_path)
    assert result.returncode != 0
    assert "src/tiergate/cli/main.py:" in result.stderr
    assert "[cli-isolation]" in result.stderr
    assert "[unbucketed-module]" not in result.stderr


def test_allows_lazy_function_scoped_mcp_imports_inside_proxy(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/tiergate/proxy/runner.py",
        "import importlib\n\n"
        "def load_dynamic() -> object:\n"
        '    return importlib.import_module("mcp.client.stdio")\n\n'
        "def load_static() -> object:\n"
        "    from mcp import types\n"
        "    return types\n\n"
        "class Bridge:\n"
        "    async def load_async(self) -> object:\n"
        "        import mcp.server\n"
        "        return mcp.server\n",
    )

    result = _run_guard(tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""


@pytest.mark.parametrize(
    "snippet",
    [
        "import mcp\n",
        "from mcp import types\n",
        "class Bridge:\n    import mcp\n",
        "class Bridge:\n    from mcp.types import CallToolResult\n",
        'import importlib\n\nMOD = importlib.import_module("mcp")\n',
        'from importlib import import_module as im\n\nMOD = im("mcp.types")\n',
        'MOD = __import__("mcp")\n',
        'import builtins as b\n\nMOD = b.__import__("mcp.types")\n',
        'import importlib\n\nclass Bridge:\n    MOD = importlib.import_module("mcp.types")\n',
        'class Bridge:\n    MOD = __import__("mcp")\n',
        (
            "import importlib\n\n"
            'def load(mod: object = importlib.import_module("mcp")) -> object:\n'
            "    return mod\n"
        ),
        (
            "import importlib\n\n"
            "def dec(_: object) -> object:\n"
            "    return lambda fn: fn\n\n"
            '@dec(importlib.import_module("mcp"))\n'
            "def load() -> int:\n"
            "    return 1\n"
        ),
        ('import importlib\n\nMODS = [importlib.import_module("mcp.types") for _ in (1,)]\n'),
        ('import importlib\n\nMOD = importlib.__import__("mcp")\n'),
        ('import importlib\n\nMOD = importlib.__import__("mcp.types")\n'),
    ],
)
def test_rejects_eager_mcp_imports_inside_proxy(tmp_path: Path, snippet: str) -> None:
    _write(tmp_path, "src/tiergate/proxy/runner.py", snippet)

    result = _run_guard(tmp_path)
    assert result.returncode != 0
    assert "src/tiergate/proxy/runner.py:" in result.stderr
    assert "[proxy-isolation]" in result.stderr


@pytest.mark.parametrize(
    "snippet",
    [
        'import importlib\n\nMOD = importlib.import_module("google.adk")\n',
        (
            "import importlib\n\n"
            "def f() -> object:\n"
            '    return importlib.import_module("google.adk.agents")\n'
        ),
        'def f() -> object:\n    return __import__("google.adk")\n',
        (
            "import importlib\n\n"
            "def f() -> object:\n"
            '    return importlib.import_module(".adk", "google")\n'
        ),
        ('import importlib\n\ndef f() -> object:\n    return importlib.__import__("google.adk")\n'),
        'def f() -> object:\n    return __import__("google", fromlist=["adk"])\n',
        "import tiergate.adapters.adk\n",
        "from tiergate.adapters.adk import TiergateAdkPlugin\n",
        "from tiergate.adapters import adk\n",
        "from ..adapters.adk import TiergateAdkPlugin\n",
        "from ..adapters import adk\n",
        (
            "import importlib\n\n"
            "def f() -> object:\n"
            '    return importlib.import_module("tiergate.adapters.adk")\n'
        ),
        (
            "import importlib\n\n"
            "def f() -> object:\n"
            '    return importlib.import_module(".adk", "tiergate.adapters")\n'
        ),
        (
            "import importlib\n\n"
            "def f() -> object:\n"
            '    return importlib.__import__("tiergate.adapters.adk")\n'
        ),
    ],
)
def test_rejects_dynamic_adk_and_tiergate_adk_imports_inside_proxy(
    tmp_path: Path, snippet: str
) -> None:
    _write(tmp_path, "src/tiergate/proxy/runner.py", snippet)

    result = _run_guard(tmp_path)
    assert result.returncode != 0
    assert "src/tiergate/proxy/runner.py:" in result.stderr
    assert "[proxy-isolation]" in result.stderr
    assert "[adk-isolation]" not in result.stderr
    assert "[unbucketed-module]" not in result.stderr


@pytest.mark.parametrize(
    ("snippet", "expected_tag"),
    [
        ("from google.adk.agents import LlmAgent\n", "[adk-isolation]"),
        ("import opentelemetry\n", "[otel-isolation]"),
        ("import yaml\n", "[yaml-isolation]"),
        (
            'import importlib\n\ndef f() -> object:\n    return importlib.import_module("yaml")\n',
            "[yaml-isolation]",
        ),
    ],
)
def test_rejects_adk_otel_and_yaml_imports_inside_proxy(
    tmp_path: Path, snippet: str, expected_tag: str
) -> None:
    _write(tmp_path, "src/tiergate/proxy/runner.py", snippet)

    result = _run_guard(tmp_path)
    assert result.returncode != 0
    assert "src/tiergate/proxy/runner.py:" in result.stderr
    assert expected_tag in result.stderr
    assert "[unbucketed-module]" not in result.stderr


@pytest.mark.parametrize(
    ("rel_path", "snippet", "expected_tag"),
    [
        (
            "src/tiergate/router.py",
            "import importlib\n\ndef f() -> object:\n    im = importlib.import_module\n"
            '    return im("opentelemetry.trace")\n',
            "[otel-isolation]",
        ),
        (
            "src/tiergate/guard/other.py",
            "import importlib\n\ndef f() -> object:\n    mod = importlib\n"
            '    im = mod.import_module\n    return im("yaml")\n',
            "[yaml-isolation]",
        ),
        (
            "src/tiergate/router.py",
            "import importlib\n\ndef f() -> object:\n    im = importlib.import_module\n"
            '    return im("mcp.types")\n',
            "[mcp-isolation]",
        ),
        (
            "src/tiergate/adapters/mcp/gate.py",
            'import importlib\n\nim = importlib.import_module\nMOD = im("mcp.types")\n',
            "[mcp-isolation]",
        ),
        (
            "src/tiergate/proxy/runner.py",
            'import importlib\n\nim = importlib.import_module\nMOD = im("mcp.types")\n',
            "[proxy-isolation]",
        ),
        (
            "src/tiergate/policy_tools/scaffolder.py",
            'import importlib\n\nim = importlib.import_module\nMOD = im("mcp.types")\n',
            "[policy-tools-isolation]",
        ),
        (
            "src/tiergate/mcp_ext/surfaces.py",
            'import importlib\n\nim = importlib.import_module\nMOD = im("mcp.types")\n',
            "[mcp-ext-isolation]",
        ),
        (
            "src/tiergate/policy_tools/scaffolder.py",
            "import importlib\n\ndef f() -> object:\n    im = importlib.import_module\n"
            '    return im("tiergate.mcp_ext")\n',
            "[policy-tools-isolation]",
        ),
        (
            "src/tiergate/mcp_ext/surfaces.py",
            "import importlib\n\ndef f() -> object:\n    im = importlib.import_module\n"
            '    return im("google.adk")\n',
            "[mcp-ext-isolation]",
        ),
    ],
)
def test_assigned_alias_dynamic_imports_caught_across_all_optional_visitors(
    tmp_path: Path, rel_path: str, snippet: str, expected_tag: str
) -> None:
    _write(tmp_path, rel_path, snippet)

    result = _run_guard(tmp_path)
    assert result.returncode != 0
    assert f"{rel_path}:" in result.stderr
    assert expected_tag in result.stderr
    assert "[unbucketed-module]" not in result.stderr


def test_allows_valid_policy_tools_and_lazy_proxy_only_in_live_init(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/tiergate/policy_tools/scaffolder.py",
        "from __future__ import annotations\n"
        "import subprocess\n"
        "from tiergate.guard.loader import _load_yaml_module\n"
        "from tiergate.guard.surfaces import canonicalize_uri\n\n"
        "def run_safe() -> object:\n"
        "    return subprocess.run(['echo', 'ok'], shell=False, check=False)\n\n"
        "def inspect_live_stdio() -> object:\n"
        "    from tiergate.proxy import validate_upstream_argv\n"
        "    from mcp import types\n"
        "    return (validate_upstream_argv, types, _load_yaml_module, canonicalize_uri)\n",
    )

    result = _run_guard(tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""


@pytest.mark.parametrize(
    ("snippet", "expected_tag"),
    [
        ("from google.adk.agents import LlmAgent\n", "[adk-isolation]"),
        (
            "import importlib\n\n"
            'def f() -> object:\n    return importlib.import_module("google.adk")\n',
            "[policy-tools-isolation]",
        ),
        ("import tiergate.adapters.adk\n", "[policy-tools-isolation]"),
        ("from ..adapters import adk\n", "[policy-tools-isolation]"),
        ("import tiergate.mcp_ext\n", "[policy-tools-isolation]"),
        ("from tiergate import mcp_ext\n", "[policy-tools-isolation]"),
        ("from ..mcp_ext import surfaces\n", "[policy-tools-isolation]"),
        ("import opentelemetry\n", "[otel-isolation]"),
        ("import yaml\n", "[yaml-isolation]"),
        ("import mcp\n", "[policy-tools-isolation]"),
        ("class S:\n    from mcp import types\n", "[policy-tools-isolation]"),
        ("import tiergate.proxy\n", "[policy-tools-isolation]"),
        ("from tiergate import proxy\n", "[policy-tools-isolation]"),
        ("from ..proxy import validate_upstream_argv\n", "[policy-tools-isolation]"),
        (
            "def scaffold() -> object:\n    import tiergate.proxy\n    return tiergate.proxy\n",
            "[policy-tools-isolation]",
        ),
        (
            "import importlib\n\n"
            "def scaffold() -> object:\n"
            "    return importlib.import_module('tiergate.proxy')\n",
            "[policy-tools-isolation]",
        ),
        (
            "import subprocess\n\n"
            "def f() -> object:\n"
            "    return subprocess.run(['ls'], shell=True)\n",
            "[policy-tools-isolation]",
        ),
        ("import os\n\ndef f() -> int:\n    return os.system('ls')\n", "[policy-tools-isolation]"),
        (
            "from os import popen as p\n\ndef f() -> object:\n    return p('ls')\n",
            "[policy-tools-isolation]",
        ),
        (
            "import asyncio\n\n"
            "async def f() -> object:\n"
            "    return await asyncio.create_subprocess_shell('ls')\n",
            "[policy-tools-isolation]",
        ),
        ("def f(x: str) -> object:\n    return eval(x)\n", "[policy-tools-isolation]"),
        ("def f(x: str) -> None:\n    fn = exec\n    fn(x)\n", "[policy-tools-isolation]"),
        (
            "import os.path\n\ndef f() -> int:\n    return os.system('ls')\n",
            "[policy-tools-isolation]",
        ),
        (
            "from asyncio.subprocess import create_subprocess_shell\n\n"
            "async def f() -> object:\n"
            "    return await create_subprocess_shell('ls')\n",
            "[policy-tools-isolation]",
        ),
        ("from os import *\n", "[policy-tools-isolation]"),
    ],
)
def test_rejects_forbidden_policy_tools_imports_and_calls(
    tmp_path: Path, snippet: str, expected_tag: str
) -> None:
    _write(tmp_path, "src/tiergate/policy_tools/scaffolder.py", snippet)

    result = _run_guard(tmp_path)
    assert result.returncode != 0
    assert "src/tiergate/policy_tools/scaffolder.py:" in result.stderr
    assert expected_tag in result.stderr
    assert "[unbucketed-module]" not in result.stderr


def test_allows_lazy_mcp_inside_mcp_ext(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/tiergate/mcp_ext/surfaces.py",
        "from __future__ import annotations\n"
        "from tiergate.guard.surfaces import evaluate_resource\n\n"
        "def load_mcp() -> object:\n"
        "    from mcp import types\n"
        "    return (types, evaluate_resource)\n",
    )

    result = _run_guard(tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""


@pytest.mark.parametrize(
    ("snippet", "expected_tag"),
    [
        ("from google.adk.agents import LlmAgent\n", "[adk-isolation]"),
        (
            "import importlib\n\n"
            'def f() -> object:\n    return importlib.import_module("google.adk")\n',
            "[mcp-ext-isolation]",
        ),
        ("import tiergate.adapters.adk\n", "[mcp-ext-isolation]"),
        ("from ..adapters import adk\n", "[mcp-ext-isolation]"),
        ("import opentelemetry\n", "[otel-isolation]"),
        ("import yaml\n", "[yaml-isolation]"),
        ("import mcp\n", "[mcp-ext-isolation]"),
        ("class E:\n    from mcp import types\n", "[mcp-ext-isolation]"),
        (
            "import subprocess\n\n"
            "def f() -> object:\n"
            "    return subprocess.run(['ls'], shell=True)\n",
            "[mcp-ext-isolation]",
        ),
        ("import os\n\ndef f() -> int:\n    return os.system('ls')\n", "[mcp-ext-isolation]"),
        ("import os\n\ndef f() -> object:\n    return os.popen('ls')\n", "[mcp-ext-isolation]"),
        (
            "from asyncio import create_subprocess_shell\n\n"
            "async def f() -> object:\n"
            "    return await create_subprocess_shell('ls')\n",
            "[mcp-ext-isolation]",
        ),
        ("def f(x: str) -> object:\n    return eval(x)\n", "[mcp-ext-isolation]"),
        (
            "import builtins\n\ndef f(x: str) -> None:\n    builtins.exec(x)\n",
            "[mcp-ext-isolation]",
        ),
        (
            "import os.path\n\ndef f() -> int:\n    return os.system('ls')\n",
            "[mcp-ext-isolation]",
        ),
        (
            "from asyncio.subprocess import create_subprocess_shell\n\n"
            "async def f() -> object:\n"
            "    return await create_subprocess_shell('ls')\n",
            "[mcp-ext-isolation]",
        ),
        ("from os import *\n", "[mcp-ext-isolation]"),
    ],
)
def test_rejects_forbidden_mcp_ext_imports_and_calls(
    tmp_path: Path, snippet: str, expected_tag: str
) -> None:
    _write(tmp_path, "src/tiergate/mcp_ext/surfaces.py", snippet)

    result = _run_guard(tmp_path)
    assert result.returncode != 0
    assert "src/tiergate/mcp_ext/surfaces.py:" in result.stderr
    assert expected_tag in result.stderr
    assert "[unbucketed-module]" not in result.stderr


@pytest.mark.parametrize(
    "rel_path",
    [
        "src/tiergate/router.py",
        "src/tiergate/cli/main.py",
        "src/tiergate/proxy/stdio.py",
        "src/tiergate/proxy_http/wire.py",
    ],
)
@pytest.mark.parametrize("mod", ["starlette", "starlette.applications", "uvicorn"])
def test_rejects_eager_or_outside_http_stack_imports(
    tmp_path: Path, rel_path: str, mod: str
) -> None:
    _write(tmp_path, rel_path, f"import {mod}\n")
    result = _run_guard(tmp_path)
    assert result.returncode != 0
    assert "[http-isolation]" in result.stderr


def test_allows_lazy_http_stack_and_cli_http_proxy_dispatch(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/tiergate/proxy_http/server.py",
        "import importlib\n\n"
        "def load_http() -> tuple[object, object]:\n"
        "    import starlette\n"
        "    uvicorn = importlib.import_module('uvicorn')\n"
        "    return (starlette, uvicorn)\n",
    )
    _write(
        tmp_path,
        "src/tiergate/cli/main.py",
        "import importlib\n\n"
        "def _dispatch_mcp_http_proxy() -> object:\n"
        "    from tiergate.proxy_http import WireGuardConfig\n"
        "    return (WireGuardConfig, importlib.import_module('tiergate.proxy_http.wire'))\n",
    )
    result = _run_guard(tmp_path)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("snippet", "expected_tag"),
    [
        ("import mcp\n", "[mcp-isolation]"),
        ("from google.adk.agents import LlmAgent\n", "[adk-isolation]"),
        (
            "import importlib\n\ndef f() -> object:\n"
            "    return importlib.import_module('google.adk')\n",
            "[http-isolation]",
        ),
        ("import tiergate.adapters.adk\n", "[http-isolation]"),
        ("import os\n\ndef f() -> int:\n    return os.system('ls')\n", "[http-isolation]"),
        ("import os\n\ndef f() -> object:\n    return os.popen('ls')\n", "[http-isolation]"),
        ("def f(x: str) -> object:\n    return eval(x)\n", "[http-isolation]"),
        ("def f(x: str) -> None:\n    exec(x)\n", "[http-isolation]"),
    ],
)
def test_rejects_forbidden_proxy_http_imports_and_calls(
    tmp_path: Path, snippet: str, expected_tag: str
) -> None:
    _write(tmp_path, "src/tiergate/proxy_http/wire.py", snippet)
    result = _run_guard(tmp_path)
    assert result.returncode != 0
    assert expected_tag in result.stderr


@pytest.mark.parametrize("rel_path", ["src/tiergate/router.py", "src/tiergate/cli/main.py"])
@pytest.mark.parametrize(
    "snippet",
    [
        "def f() -> object:\n    import starlette\n    return starlette\n",
        "import importlib\n\ndef f() -> object:\n    return importlib.import_module('uvicorn')\n",
    ],
)
def test_rejects_lazy_http_stack_outside_proxy_http(
    tmp_path: Path, rel_path: str, snippet: str
) -> None:
    _write(tmp_path, rel_path, snippet)
    result = _run_guard(tmp_path)
    assert result.returncode != 0
    assert "[http-isolation]" in result.stderr


@pytest.mark.parametrize(
    "snippet",
    [
        "import tiergate.proxy_http\n",
        "from tiergate import proxy_http\n",
        "def _dispatch_mcp_proxy() -> object:\n    import tiergate.proxy_http\n    return 1\n",
        'def f() -> object:\n    return __import__("tiergate", fromlist=["proxy_http"])\n',
    ],
)
def test_rejects_non_dispatch_cli_proxy_http_imports(tmp_path: Path, snippet: str) -> None:
    _write(tmp_path, "src/tiergate/cli/main.py", snippet)
    result = _run_guard(tmp_path)
    assert result.returncode != 0
    assert "[cli-isolation]" in result.stderr
