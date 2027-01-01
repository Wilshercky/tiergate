#!/usr/bin/env python3
"""AST harness guard for ADR-0001..0010 isolation, LOC, frozen models, and SHA-256."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal, cast

CORE_LOC_WARN = 2000
CORE_LOC_MAX = 2520
MODULE_LOC_LIMITS: Mapping[str, int] = MappingProxyType(
    {
        "core": CORE_LOC_MAX,
        "context": 600,
        "graph": 600,
        "meta": 700,
        "policies": 600,
        "audit": 500,
        "adapters/adk": 2530,
        "guard": 980,
        "adapters/mcp": 680,
        "cli": 760,
        "proxy": 740,
        "policy_tools": 760,
        "mcp_ext": 1020,
        "proxy_http": 1700,
    }
)
IMMUTABLE_OPTIMIZER_TARGETS: tuple[str, ...] = (
    "src/tiergate/policy.py",
    "src/tiergate/grader.py",
)

_ISSUE_REF = re.compile(r"#\d+")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SKIP_NAMES = frozenset({"skip", "xfail"})
_BASE_MODEL_MODULES = frozenset({"pydantic", "pydantic.main"})
_CONFIG_DICT_MODULES = frozenset({"pydantic", "pydantic.config"})
_OTEL_LOADER_PATH: tuple[str, ...] = ("src", "tiergate", "audit", "sinks.py")
_OTEL_LOADER_FUNC = "_load_otel_trace"
_OTEL_ALLOWED_MODULE = "opentelemetry.trace"
_YAML_LOADER_PATH: tuple[str, ...] = ("src", "tiergate", "guard", "loader.py")
_YAML_LOADER_FUNC = "_load_yaml_module"
_YAML_ALLOWED_MODULE = "yaml"
_CLI_FORBIDDEN_TIERGATE_SUBPKGS = frozenset({"adapters", "context", "graph", "meta", "mcp_ext"})
_POLICY_TOOLS_PROXY_ALLOWED_FUNCS = frozenset({"inspect_live_stdio", "_inspect_live_stdio"})
_FORBIDDEN_OS_CALLS = frozenset({"system", "popen"})
_FORBIDDEN_DIRECT_CALLS = frozenset({"eval", "exec"})
_HTTP_STACK_PREFIXES = ("starlette", "uvicorn")
_CLI_STDLIB_MODULES = frozenset(sys.stdlib_module_names)


def _relative_to_root(path: Path, root: Path) -> Path:
    try:
        return path.resolve().relative_to(root.resolve())
    except ValueError:
        return path


def _is_src(rel: Path) -> bool:
    return rel.parts[:2] == ("src", "tiergate")


def _is_adk_adapter(rel: Path) -> bool:
    if not _is_src(rel):
        return False
    return rel.parts == ("src", "tiergate", "adapters", "adk.py") or (
        len(rel.parts) >= 5 and rel.parts[:4] == ("src", "tiergate", "adapters", "adk")
    )


def _is_mcp_adapter(rel: Path) -> bool:
    if not _is_src(rel):
        return False
    return len(rel.parts) >= 5 and rel.parts[:4] == ("src", "tiergate", "adapters", "mcp")


def _is_cli_module(rel: Path) -> bool:
    if not _is_src(rel):
        return False
    return len(rel.parts) >= 4 and rel.parts[:3] == ("src", "tiergate", "cli")


def _is_proxy_module(rel: Path) -> bool:
    if not _is_src(rel):
        return False
    return len(rel.parts) >= 4 and rel.parts[:3] == ("src", "tiergate", "proxy")


def _is_policy_tools_module(rel: Path) -> bool:
    if not _is_src(rel):
        return False
    return len(rel.parts) >= 4 and rel.parts[:3] == ("src", "tiergate", "policy_tools")


def _is_mcp_ext_module(rel: Path) -> bool:
    if not _is_src(rel):
        return False
    return len(rel.parts) >= 4 and rel.parts[:3] == ("src", "tiergate", "mcp_ext")


def _is_proxy_http_module(rel: Path) -> bool:
    if not _is_src(rel):
        return False
    return len(rel.parts) >= 4 and rel.parts[:3] == ("src", "tiergate", "proxy_http")


def _classify_module(rel: Path) -> str | None:
    if not _is_src(rel):
        return None
    sub = rel.parts[2:]
    if len(sub) == 1:
        return "core"
    if sub[0] in {
        "context",
        "graph",
        "meta",
        "policies",
        "audit",
        "guard",
        "cli",
        "proxy",
        "policy_tools",
        "mcp_ext",
        "proxy_http",
    }:
        return sub[0]
    if sub[0] == "adapters":
        if sub == ("adapters", "__init__.py") or _is_adk_adapter(rel):
            return "adapters/adk"
        if _is_mcp_adapter(rel):
            return "adapters/mcp"
        return None
    return None


def _is_test(rel: Path) -> bool:
    return rel.parts[:1] == ("tests",)


def compute_file_sha256(path: Path) -> str:
    """Return the lowercase SHA-256 hex digest of a file's raw bytes."""
    if not path.is_file():
        raise FileNotFoundError(f"Immutable target file not found: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compute_immutable_hashes(
    root: Path,
    targets: Sequence[str] = IMMUTABLE_OPTIMIZER_TARGETS,
) -> dict[str, str]:
    """Compute sorted SHA-256 digests for immutable optimizer targets under root."""
    return {target: compute_file_sha256(root / target) for target in sorted(targets)}


def verify_immutable_hashes(
    root: Path,
    expected: Mapping[str, object],
    required_targets: Sequence[str] = IMMUTABLE_OPTIMIZER_TARGETS,
) -> list[str]:
    """Verify SHA-256 digests for immutable targets, failing closed on missing or drifted files."""
    errors: list[str] = []
    for required in sorted(required_targets):
        if required not in expected:
            errors.append(
                f"{required}:1: [hash-drift] missing required immutable target in hash manifest"
            )
    resolved_root = root.resolve()
    for rel_str, raw_digest in sorted(expected.items()):
        if not isinstance(raw_digest, str) or _SHA256_RE.fullmatch(raw_digest) is None:
            errors.append(f"{rel_str}:1: [hash-drift] invalid SHA-256 digest in hash manifest")
            continue
        try:
            target_path = (root / rel_str).resolve()
        except (OSError, ValueError) as exc:
            errors.append(f"{rel_str}:1: [hash-drift] invalid immutable target path: {exc}")
            continue
        if not target_path.is_relative_to(resolved_root):
            errors.append(f"{rel_str}:1: [hash-drift] immutable target escapes repository root")
            continue
        if not target_path.is_file():
            errors.append(f"{rel_str}:1: [hash-drift] immutable target missing")
            continue
        actual = compute_file_sha256(target_path)
        if actual != raw_digest:
            errors.append(
                f"{rel_str}:1: [hash-drift] SHA-256 mismatch (expected {raw_digest}, got {actual})"
            )
    return errors


def _collect_py_files(root: Path, raw_paths: list[str]) -> list[Path]:
    targets = (
        [root / "src" / "tiergate", root / "tests"]
        if not raw_paths
        else [Path(p) if Path(p).is_absolute() else root / p for p in raw_paths]
    )
    found: list[Path] = []
    seen: set[Path] = set()
    for target in targets:
        if not target.exists():
            continue
        candidates = [target] if target.is_file() else sorted(target.rglob("*.py"))
        for candidate in candidates:
            if candidate.suffix == ".py" and candidate.is_file():
                resolved = candidate.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    found.append(candidate)
    return found


def _count_code_lines(source: str) -> int:
    return sum(1 for line in source.splitlines() if (s := line.strip()) and not s.startswith("#"))


def _is_adk_module(name: str) -> bool:
    return name in {"adk", "google.adk"} or name.startswith(("adk.", "google.adk."))


def _is_prefixed_module(name: str, prefix: str) -> bool:
    return name == prefix or name.startswith(f"{prefix}.")


def _is_mcp_module(name: str) -> bool:
    return _is_prefixed_module(name, "mcp")


def _is_http_stack_module(name: str) -> bool:
    return any(_is_prefixed_module(name, p) for p in _HTTP_STACK_PREFIXES)


def _extract_str_arg(call: ast.Call, index: int, kw_name: str) -> str | None:
    arg: ast.expr | None = call.args[index] if len(call.args) > index else None
    if arg is None:
        for kw in call.keywords:
            if kw.arg == kw_name:
                arg = kw.value
                break
    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
        return arg.value
    return None


def _collect_scope_import_aliases(
    stmts: Sequence[ast.stmt],
    importlib_mods: set[str],
    import_module_fns: set[str],
    builtins_mods: set[str],
    dunder_import_fns: set[str],
) -> None:
    stack: list[ast.AST] = list(stmts)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "importlib":
                    importlib_mods.add(alias.asname or "importlib")
                elif alias.name.startswith("importlib.") and alias.asname is None:
                    importlib_mods.add("importlib")
                elif alias.name == "builtins":
                    builtins_mods.add(alias.asname or "builtins")
                elif alias.name.startswith("builtins.") and alias.asname is None:
                    builtins_mods.add("builtins")
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            if node.module == "importlib":
                for alias in node.names:
                    if alias.name == "import_module":
                        import_module_fns.add(alias.asname or "import_module")
                    elif alias.name == "__import__":
                        dunder_import_fns.add(alias.asname or "__import__")
            elif node.module == "builtins":
                for alias in node.names:
                    if alias.name == "__import__":
                        dunder_import_fns.add(alias.asname or "__import__")
        stack.extend(ast.iter_child_nodes(node))


class _ScopedDynamicImportVisitor(ast.NodeVisitor):
    def __init__(
        self,
        rel: Path,
        *,
        tag: str,
        label: str,
        module_prefix: str,
        loader_path: tuple[str, ...],
        loader_func: str,
        allowed_module: str,
    ) -> None:
        self.rel = rel
        self._tag = tag
        self._label = label
        self._module_prefix = module_prefix
        self._loader_path = loader_path
        self._loader_func = loader_func
        self._allowed_module = allowed_module
        self.findings: list[str] = []
        self._scope_stack: list[tuple[str, str]] = []
        self._allowed_loader_calls = 0
        self._scopes: list[tuple[set[str], set[str], set[str], set[str]]] = [
            (set(), set(), set(), {"__import__"})
        ]

    def _matches(self, name: str) -> bool:
        return _is_prefixed_module(name, self._module_prefix)

    def _push_scope(self, stmts: Sequence[ast.stmt]) -> None:
        cur_il, cur_im, cur_bi, cur_di = self._scopes[-1]
        next_scope = (set(cur_il), set(cur_im), set(cur_bi), set(cur_di))
        _collect_scope_import_aliases(stmts, *next_scope)
        _collect_assigned_import_aliases(stmts, *next_scope)
        self._scopes.append(next_scope)

    def _is_designated_loader(self, node: ast.FunctionDef) -> bool:
        a = node.args
        has_params = any((a.posonlyargs, a.args, a.vararg, a.kwonlyargs, a.kwarg))
        return (
            self.rel.parts == self._loader_path
            and not self._scope_stack
            and node.name == self._loader_func
            and not has_params
            and not node.type_params
        )

    def _visit_function(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        *,
        scope_kind: str,
    ) -> None:
        is_loader = isinstance(node, ast.FunctionDef) and self._is_designated_loader(node)
        if not is_loader:
            self._scope_stack.append((scope_kind, node.name))
        for dec in node.decorator_list:
            self.visit(dec)
        for tp in node.type_params:
            self.visit(tp)
        self.visit(node.args)
        if node.returns is not None:
            self.visit(node.returns)
        if is_loader:
            self._scope_stack.append(("loader", node.name))
        self._push_scope(node.body)
        for stmt in node.body:
            self.visit(stmt)
        self._scopes.pop()
        self._scope_stack.pop()

    def visit_Module(self, node: ast.Module) -> None:
        _collect_scope_import_aliases(node.body, *self._scopes[-1])
        _collect_assigned_import_aliases(node.body, *self._scopes[-1])
        for stmt in node.body:
            self.visit(stmt)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node, scope_kind="func")

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node, scope_kind="async_func")

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._scope_stack.append(("class", node.name))
        for dec in node.decorator_list:
            self.visit(dec)
        for tp in node.type_params:
            self.visit(tp)
        for base in node.bases:
            self.visit(base)
        for kw in node.keywords:
            self.visit(kw)
        self._push_scope(node.body)
        for stmt in node.body:
            self.visit(stmt)
        self._scopes.pop()
        self._scope_stack.pop()

    def _visit_nested_expr_scope(self, node: ast.AST, kind: str, name: str) -> None:
        self._scope_stack.append((kind, name))
        self.generic_visit(node)
        self._scope_stack.pop()

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self._visit_nested_expr_scope(node, "lambda", "<lambda>")

    def visit_TypeAlias(self, node: ast.TypeAlias) -> None:
        self._visit_nested_expr_scope(node, "type_alias", node.name.id)

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._visit_nested_expr_scope(node, "genexp", "<genexp>")

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._visit_nested_expr_scope(node, "listcomp", "<listcomp>")

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._visit_nested_expr_scope(node, "setcomp", "<setcomp>")

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._visit_nested_expr_scope(node, "dictcomp", "<dictcomp>")

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if self._matches(alias.name):
                self.findings.append(
                    f"{self.rel}:{node.lineno}: [{self._tag}] "
                    f"forbidden {self._label} static import ({alias.name})"
                )

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level == 0 and self._matches(node.module or ""):
            self.findings.append(
                f"{self.rel}:{node.lineno}: [{self._tag}] "
                f"forbidden {self._label} static import ({node.module})"
            )

    def visit_Call(self, node: ast.Call) -> None:
        importlib_mods, import_module_fns, builtins_mods, dunder_import_fns = self._scopes[-1]
        is_import_module = (
            isinstance(node.func, ast.Name) and node.func.id in import_module_fns
        ) or (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "import_module"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in importlib_mods
        )
        is_dunder_import = (
            isinstance(node.func, ast.Name) and node.func.id in dunder_import_fns
        ) or (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "__import__"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in (builtins_mods | importlib_mods)
        )

        if is_import_module or is_dunder_import:
            target = _extract_str_arg(node, 0, "name")
            package = _extract_str_arg(node, 1, "package") if is_import_module else None
            matched_target: str | None = None
            if target is not None and self._matches(target):
                matched_target = target
            elif (
                is_import_module
                and target is not None
                and target.startswith(".")
                and package is not None
                and self._matches(package)
            ):
                matched_target = f"{package}{target}"

            if matched_target is not None:
                is_allowed_loader = (
                    is_import_module
                    and self.rel.parts == self._loader_path
                    and self._scope_stack == [("loader", self._loader_func)]
                    and target == self._allowed_module
                    and package is None
                )
                if is_allowed_loader:
                    self._allowed_loader_calls += 1
                    if self._allowed_loader_calls > 1:
                        self.findings.append(
                            f"{self.rel}:{node.lineno}: [{self._tag}] "
                            f"duplicate {self._label} dynamic import ({matched_target})"
                        )
                else:
                    self.findings.append(
                        f"{self.rel}:{node.lineno}: [{self._tag}] "
                        f"forbidden {self._label} dynamic import ({matched_target})"
                    )

        self.generic_visit(node)


class _McpImportVisitor(ast.NodeVisitor):
    def __init__(
        self,
        rel: Path,
        *,
        allow_lazy_in_func: bool,
        tag: str = "mcp-isolation",
        matcher: Callable[[str], bool] = _is_mcp_module,
        label: str = "MCP",
    ) -> None:
        self.rel = rel
        self._allow_lazy_in_func = allow_lazy_in_func
        self._tag = tag
        self._matcher = matcher
        self._label = label
        self.findings: list[str] = []
        self._block_stack: list[str] = []
        self._scopes: list[tuple[set[str], set[str], set[str], set[str]]] = [
            (set(), set(), set(), {"__import__"})
        ]

    def _push_scope(self, stmts: Sequence[ast.stmt]) -> None:
        cur_il, cur_im, cur_bi, cur_di = self._scopes[-1]
        next_scope = (set(cur_il), set(cur_im), set(cur_bi), set(cur_di))
        _collect_scope_import_aliases(stmts, *next_scope)
        _collect_assigned_import_aliases(stmts, *next_scope)
        self._scopes.append(next_scope)

    def _is_lazy_allowed(self) -> bool:
        return (
            self._allow_lazy_in_func
            and bool(self._block_stack)
            and self._block_stack[-1] in {"func", "async_func"}
        )

    def _visit_function(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        *,
        kind: str,
    ) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        for tp in node.type_params:
            self.visit(tp)
        self.visit(node.args)
        if node.returns is not None:
            self.visit(node.returns)
        self._block_stack.append(kind)
        self._push_scope(node.body)
        for stmt in node.body:
            self.visit(stmt)
        self._scopes.pop()
        self._block_stack.pop()

    def visit_Module(self, node: ast.Module) -> None:
        _collect_scope_import_aliases(node.body, *self._scopes[-1])
        _collect_assigned_import_aliases(node.body, *self._scopes[-1])
        for stmt in node.body:
            self.visit(stmt)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node, kind="func")

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node, kind="async_func")

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        for tp in node.type_params:
            self.visit(tp)
        for base in node.bases:
            self.visit(base)
        for kw in node.keywords:
            self.visit(kw)
        self._block_stack.append("class")
        self._push_scope(node.body)
        for stmt in node.body:
            self.visit(stmt)
        self._scopes.pop()
        self._block_stack.pop()

    def visit_Import(self, node: ast.Import) -> None:
        if self._is_lazy_allowed():
            return
        for alias in node.names:
            if self._matcher(alias.name):
                self.findings.append(
                    f"{self.rel}:{node.lineno}: [{self._tag}] "
                    f"forbidden {self._label} static import ({alias.name})"
                )

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if self._is_lazy_allowed():
            return
        if node.level == 0 and self._matcher(node.module or ""):
            self.findings.append(
                f"{self.rel}:{node.lineno}: [{self._tag}] "
                f"forbidden {self._label} static import ({node.module})"
            )

    def visit_Call(self, node: ast.Call) -> None:
        if not self._is_lazy_allowed():
            importlib_mods, import_module_fns, builtins_mods, dunder_import_fns = self._scopes[-1]
            is_import_module = (
                isinstance(node.func, ast.Name) and node.func.id in import_module_fns
            ) or (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "import_module"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in importlib_mods
            )
            is_dunder_import = (
                isinstance(node.func, ast.Name) and node.func.id in dunder_import_fns
            ) or (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "__import__"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in (builtins_mods | importlib_mods)
            )
            if is_import_module or is_dunder_import:
                target = _extract_str_arg(node, 0, "name")
                package = _extract_str_arg(node, 1, "package") if is_import_module else None
                mcp_target: str | None = None
                if target is not None and self._matcher(target):
                    mcp_target = target
                elif (
                    is_import_module
                    and target is not None
                    and target.startswith(".")
                    and package is not None
                    and self._matcher(package)
                ):
                    mcp_target = f"{package}{target}"
                if mcp_target is not None:
                    self.findings.append(
                        f"{self.rel}:{node.lineno}: [{self._tag}] "
                        f"forbidden {self._label} dynamic import ({mcp_target})"
                    )
        self.generic_visit(node)


def _extract_call_arg(call: ast.Call, index: int, kw_name: str) -> ast.expr | None:
    if len(call.args) > index:
        return call.args[index]
    for kw in call.keywords:
        if kw.arg == kw_name:
            return kw.value
    return None


def _extract_fromlist_strs(expr: ast.expr | None) -> tuple[list[str] | None, bool]:
    if expr is None or (isinstance(expr, ast.Constant) and expr.value is None):
        return None, True
    if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
        out: list[str] = []
        for elt in expr.elts:
            if not (isinstance(elt, ast.Constant) and isinstance(elt.value, str)):
                return None, False
            out.append(elt.value)
        return out, True
    return None, False


def _resolve_dynamic_import_target(
    target: str,
    package: str | None,
    *,
    is_import_module: bool,
) -> str | None:
    if not target.startswith("."):
        return target
    if not is_import_module or package is None:
        return None
    dots = len(target) - len(target.lstrip("."))
    pkg_parts = tuple(p for p in package.split(".") if p)
    trim = dots - 1
    if trim > len(pkg_parts):
        return None
    base = pkg_parts if trim == 0 else pkg_parts[:-trim]
    tail = target.lstrip(".")
    sub = tuple(tail.split(".")) if tail else ()
    return ".".join((*base, *sub))


def _collect_assigned_import_aliases(
    stmts: Sequence[ast.stmt],
    importlib_mods: set[str],
    import_module_fns: set[str],
    builtins_mods: set[str],
    dunder_import_fns: set[str],
) -> None:
    assigns: list[tuple[list[str], ast.expr]] = []
    stack: list[ast.AST] = list(stmts)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if targets:
                assigns.append((targets, node.value))
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.value is not None
        ):
            assigns.append(([node.target.id], node.value))
        stack.extend(ast.iter_child_nodes(node))

    changed = True
    while changed:
        changed = False
        for target_names, rhs in assigns:
            if isinstance(rhs, ast.Name):
                for bucket in (importlib_mods, import_module_fns, builtins_mods, dunder_import_fns):
                    if rhs.id in bucket:
                        before = len(bucket)
                        bucket.update(target_names)
                        changed = changed or len(bucket) > before
            elif isinstance(rhs, ast.Attribute) and isinstance(rhs.value, ast.Name):
                if rhs.attr == "import_module" and rhs.value.id in importlib_mods:
                    before = len(import_module_fns)
                    import_module_fns.update(target_names)
                    changed = changed or len(import_module_fns) > before
                elif rhs.attr == "__import__" and rhs.value.id in (builtins_mods | importlib_mods):
                    before = len(dunder_import_fns)
                    dunder_import_fns.update(target_names)
                    changed = changed or len(dunder_import_fns) > before


class _CliImportVisitor(ast.NodeVisitor):
    def __init__(self, rel: Path) -> None:
        self.rel = rel
        _, self._pkg_parts = _module_info(rel)
        self.findings: list[str] = []
        self._scope_stack: list[tuple[str, str]] = []
        self._scopes: list[tuple[set[str], set[str], set[str], set[str]]] = [
            (set(), set(), set(), {"__import__"})
        ]

    def _push_scope(self, stmts: Sequence[ast.stmt]) -> None:
        cur_il, cur_im, cur_bi, cur_di = self._scopes[-1]
        next_scope = (set(cur_il), set(cur_im), set(cur_bi), set(cur_di))
        _collect_scope_import_aliases(stmts, *next_scope)
        _collect_assigned_import_aliases(stmts, *next_scope)
        self._scopes.append(next_scope)

    def _is_proxy_dispatch_allowed(self) -> bool:
        return (
            len(self._scope_stack) == 1
            and self._scope_stack[0][0] in {"func", "async_func"}
            and self._scope_stack[0][1] == "_dispatch_mcp_proxy"
        )

    def _is_proxy_http_dispatch_allowed(self) -> bool:
        return (
            len(self._scope_stack) == 1
            and self._scope_stack[0][0] in {"func", "async_func"}
            and self._scope_stack[0][1] == "_dispatch_mcp_http_proxy"
        )

    def _check_module_target(self, target: str, lineno: int, *, kind: str) -> None:
        parts = [p for p in target.split(".") if p]
        if not parts:
            return
        top = parts[0]
        if top != "tiergate":
            if top not in _CLI_STDLIB_MODULES:
                self.findings.append(
                    f"{self.rel}:{lineno}: [cli-isolation] forbidden CLI {kind} import ({target})"
                )
            return
        if len(parts) >= 2:
            sub = parts[1]
            if sub == "proxy":
                if not self._is_proxy_dispatch_allowed():
                    self.findings.append(
                        f"{self.rel}:{lineno}: [cli-isolation] "
                        f"forbidden eager or non-dispatch proxy {kind} import ({target})"
                    )
            elif sub == "proxy_http":
                if not self._is_proxy_http_dispatch_allowed():
                    self.findings.append(
                        f"{self.rel}:{lineno}: [cli-isolation] "
                        f"forbidden eager or non-dispatch proxy_http {kind} import ({target})"
                    )
            elif sub in _CLI_FORBIDDEN_TIERGATE_SUBPKGS:
                self.findings.append(
                    f"{self.rel}:{lineno}: [cli-isolation] forbidden CLI {kind} import ({target})"
                )

    def _resolve_relative(self, level: int, module: str | None) -> str | None:
        trim = level - 1
        if trim > len(self._pkg_parts):
            return None
        base_parts = self._pkg_parts if trim == 0 else self._pkg_parts[:-trim]
        sub_parts = tuple(module.split(".")) if module else ()
        return ".".join((*base_parts, *sub_parts))

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef, *, kind: str) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        for tp in node.type_params:
            self.visit(tp)
        self.visit(node.args)
        if node.returns is not None:
            self.visit(node.returns)
        self._scope_stack.append((kind, node.name))
        self._push_scope(node.body)
        for stmt in node.body:
            self.visit(stmt)
        self._scopes.pop()
        self._scope_stack.pop()

    def visit_Module(self, node: ast.Module) -> None:
        _collect_scope_import_aliases(node.body, *self._scopes[-1])
        _collect_assigned_import_aliases(node.body, *self._scopes[-1])
        for stmt in node.body:
            self.visit(stmt)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node, kind="func")

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node, kind="async_func")

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        for tp in node.type_params:
            self.visit(tp)
        for base in node.bases:
            self.visit(base)
        for kw in node.keywords:
            self.visit(kw)
        self._scope_stack.append(("class", node.name))
        self._push_scope(node.body)
        for stmt in node.body:
            self.visit(stmt)
        self._scopes.pop()
        self._scope_stack.pop()

    def _visit_nested_expr_scope(self, node: ast.AST, kind: str, name: str) -> None:
        self._scope_stack.append((kind, name))
        self.generic_visit(node)
        self._scope_stack.pop()

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self._visit_nested_expr_scope(node, "lambda", "<lambda>")

    def visit_TypeAlias(self, node: ast.TypeAlias) -> None:
        self._visit_nested_expr_scope(node, "type_alias", node.name.id)

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._visit_nested_expr_scope(node, "genexp", "<genexp>")

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._visit_nested_expr_scope(node, "listcomp", "<listcomp>")

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._visit_nested_expr_scope(node, "setcomp", "<setcomp>")

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._visit_nested_expr_scope(node, "dictcomp", "<dictcomp>")

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._check_module_target(alias.name, node.lineno, kind="static")

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level == 0:
            target = node.module or ""
        else:
            resolved = self._resolve_relative(node.level, node.module)
            if resolved is None:
                self.findings.append(
                    f"{self.rel}:{node.lineno}: [cli-isolation] "
                    "forbidden out-of-package relative import"
                )
                return
            target = resolved
        if target == "tiergate":
            for alias in node.names:
                if alias.name in {"proxy", "proxy_http"} or (
                    alias.name in _CLI_FORBIDDEN_TIERGATE_SUBPKGS
                ):
                    self._check_module_target(f"tiergate.{alias.name}", node.lineno, kind="static")
        else:
            self._check_module_target(target, node.lineno, kind="static")

    def visit_Call(self, node: ast.Call) -> None:
        importlib_mods, import_module_fns, builtins_mods, dunder_import_fns = self._scopes[-1]
        is_import_module = (
            isinstance(node.func, ast.Name) and node.func.id in import_module_fns
        ) or (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "import_module"
            and (
                (isinstance(node.func.value, ast.Name) and node.func.value.id in importlib_mods)
                or not isinstance(node.func.value, ast.Name)
            )
        )
        is_dunder_import = (
            isinstance(node.func, ast.Name) and node.func.id in dunder_import_fns
        ) or (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "__import__"
            and (
                (
                    isinstance(node.func.value, ast.Name)
                    and node.func.value.id in (builtins_mods | importlib_mods)
                )
                or not isinstance(node.func.value, ast.Name)
            )
        )
        if is_import_module or is_dunder_import:
            target = _extract_str_arg(node, 0, "name")
            package = _extract_str_arg(node, 1, "package") if is_import_module else None
            resolved = (
                _resolve_dynamic_import_target(target, package, is_import_module=is_import_module)
                if target is not None
                else None
            )
            if resolved is None:
                self.findings.append(
                    f"{self.rel}:{node.lineno}: [cli-isolation] "
                    "forbidden unresolvable CLI dynamic import"
                )
            else:
                self._check_module_target(resolved, node.lineno, kind="dynamic")
                if is_dunder_import:
                    fl_expr = _extract_call_arg(node, 3, "fromlist")
                    fl_names, fl_ok = _extract_fromlist_strs(fl_expr)
                    if not fl_ok:
                        self.findings.append(
                            f"{self.rel}:{node.lineno}: [cli-isolation] "
                            "forbidden unresolvable CLI dynamic import fromlist"
                        )
                    elif resolved == "tiergate" and fl_names:
                        for name in fl_names:
                            if name in {"proxy", "proxy_http"} or (
                                name in _CLI_FORBIDDEN_TIERGATE_SUBPKGS
                            ):
                                self._check_module_target(
                                    f"tiergate.{name}", node.lineno, kind="dynamic"
                                )
        self.generic_visit(node)


class _ProxyAdkImportVisitor(ast.NodeVisitor):
    """Flag dynamic google.adk/adk imports and static/dynamic tiergate.adapters.adk in proxy/."""

    def __init__(self, rel: Path) -> None:
        self.rel = rel
        _, self._pkg_parts = _module_info(rel)
        self.findings: list[str] = []
        self._scopes: list[tuple[set[str], set[str], set[str], set[str]]] = [
            (set(), set(), set(), {"__import__"})
        ]

    def _push_scope(self, stmts: Sequence[ast.stmt]) -> None:
        cur_il, cur_im, cur_bi, cur_di = self._scopes[-1]
        next_scope = (set(cur_il), set(cur_im), set(cur_bi), set(cur_di))
        _collect_scope_import_aliases(stmts, *next_scope)
        _collect_assigned_import_aliases(stmts, *next_scope)
        self._scopes.append(next_scope)

    def _is_tiergate_adk(self, mod: str) -> bool:
        return _is_prefixed_module(mod, "tiergate.adapters.adk")

    def _resolve_relative(self, level: int, module: str | None) -> str | None:
        trim = level - 1
        if trim > len(self._pkg_parts):
            return None
        base_parts = self._pkg_parts if trim == 0 else self._pkg_parts[:-trim]
        sub_parts = tuple(module.split(".")) if module else ()
        return ".".join((*base_parts, *sub_parts))

    def _visit_body_scope(self, node: ast.AST, body: Sequence[ast.stmt]) -> None:
        self._push_scope(body)
        for child in ast.iter_child_nodes(node):
            self.visit(child)
        self._scopes.pop()

    def visit_Module(self, node: ast.Module) -> None:
        _collect_scope_import_aliases(node.body, *self._scopes[-1])
        _collect_assigned_import_aliases(node.body, *self._scopes[-1])
        for stmt in node.body:
            self.visit(stmt)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_body_scope(node, node.body)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_body_scope(node, node.body)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._visit_body_scope(node, node.body)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if self._is_tiergate_adk(alias.name):
                self.findings.append(
                    f"{self.rel}:{node.lineno}: [proxy-isolation] "
                    f"forbidden ADK adapter static import ({alias.name})"
                )

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        target = (
            node.module or ""
            if node.level == 0
            else self._resolve_relative(node.level, node.module)
        )
        if target is None:
            return
        if self._is_tiergate_adk(target):
            self.findings.append(
                f"{self.rel}:{node.lineno}: [proxy-isolation] "
                f"forbidden ADK adapter static import ({target})"
            )
        elif target == "tiergate.adapters" and any(alias.name == "adk" for alias in node.names):
            self.findings.append(
                f"{self.rel}:{node.lineno}: [proxy-isolation] "
                "forbidden ADK adapter static import (tiergate.adapters.adk)"
            )

    def visit_Call(self, node: ast.Call) -> None:
        importlib_mods, import_module_fns, builtins_mods, dunder_import_fns = self._scopes[-1]
        is_import_module = (
            isinstance(node.func, ast.Name) and node.func.id in import_module_fns
        ) or (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "import_module"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in importlib_mods
        )
        is_dunder_import = (
            isinstance(node.func, ast.Name) and node.func.id in dunder_import_fns
        ) or (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "__import__"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in (builtins_mods | importlib_mods)
        )
        if is_import_module or is_dunder_import:
            target = _extract_str_arg(node, 0, "name")
            package = _extract_str_arg(node, 1, "package") if is_import_module else None
            resolved = (
                _resolve_dynamic_import_target(target, package, is_import_module=is_import_module)
                if target is not None
                else None
            )
            if resolved is not None:
                if _is_adk_module(resolved) or self._is_tiergate_adk(resolved):
                    self.findings.append(
                        f"{self.rel}:{node.lineno}: [proxy-isolation] "
                        f"forbidden ADK dynamic import ({resolved})"
                    )
                elif is_dunder_import:
                    fl_names, fl_ok = _extract_fromlist_strs(_extract_call_arg(node, 3, "fromlist"))
                    if fl_ok and fl_names:
                        if resolved == "google" and "adk" in fl_names:
                            self.findings.append(
                                f"{self.rel}:{node.lineno}: [proxy-isolation] "
                                "forbidden ADK dynamic import (google.adk)"
                            )
                        elif resolved == "tiergate.adapters" and "adk" in fl_names:
                            self.findings.append(
                                f"{self.rel}:{node.lineno}: [proxy-isolation] "
                                "forbidden ADK dynamic import (tiergate.adapters.adk)"
                            )
        self.generic_visit(node)


def _collect_forbidden_call_aliases(
    stmts: Sequence[ast.stmt],
    os_mods: set[str],
    asyncio_mods: set[str],
    builtins_mods: set[str],
    bad_fns: set[str],
) -> None:
    assigns: list[tuple[list[str], ast.expr]] = []
    stack: list[ast.AST] = list(stmts)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "os" or (alias.name.startswith("os.") and alias.asname is None):
                    os_mods.add(alias.asname or "os")
                elif alias.name == "asyncio" or (
                    alias.name.startswith("asyncio.") and alias.asname is None
                ):
                    asyncio_mods.add(alias.asname or "asyncio")
                elif alias.name == "asyncio.subprocess" and alias.asname is not None:
                    asyncio_mods.add(alias.asname)
                elif alias.name == "builtins":
                    builtins_mods.add(alias.asname or "builtins")
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            if node.module == "os":
                for alias in node.names:
                    if alias.name in _FORBIDDEN_OS_CALLS:
                        bad_fns.add(alias.asname or alias.name)
            elif node.module in {"asyncio", "asyncio.subprocess"}:
                for alias in node.names:
                    if alias.name == "create_subprocess_shell":
                        bad_fns.add(alias.asname or alias.name)
            elif node.module == "builtins":
                for alias in node.names:
                    if alias.name in _FORBIDDEN_DIRECT_CALLS:
                        bad_fns.add(alias.asname or alias.name)
        elif isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if targets:
                assigns.append((targets, node.value))
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.value is not None
        ):
            assigns.append(([node.target.id], node.value))
        stack.extend(ast.iter_child_nodes(node))

    changed = True
    while changed:
        changed = False
        for target_names, rhs in assigns:
            if isinstance(rhs, ast.Name):
                for bucket in (os_mods, asyncio_mods, builtins_mods, bad_fns):
                    if rhs.id in bucket:
                        before = len(bucket)
                        bucket.update(target_names)
                        changed = changed or len(bucket) > before
            elif isinstance(rhs, ast.Attribute) and isinstance(rhs.value, ast.Name):
                is_bad_attr = (
                    (rhs.value.id in os_mods and rhs.attr in _FORBIDDEN_OS_CALLS)
                    or (rhs.value.id in asyncio_mods and rhs.attr == "create_subprocess_shell")
                    or (rhs.value.id in builtins_mods and rhs.attr in _FORBIDDEN_DIRECT_CALLS)
                )
                if is_bad_attr:
                    before = len(bad_fns)
                    bad_fns.update(target_names)
                    changed = changed or len(bad_fns) > before


class _BucketIsolationVisitor(ast.NodeVisitor):
    """Enforce [policy-tools-isolation] and [mcp-ext-isolation] imports and forbidden calls."""

    def __init__(self, rel: Path, *, tag: str, is_policy_tools: bool) -> None:
        self.rel = rel
        self._tag = tag
        self._is_policy_tools = is_policy_tools
        _, self._pkg_parts = _module_info(rel)
        self.findings: list[str] = []
        self._scope_stack: list[tuple[str, str]] = []
        self._scopes: list[tuple[set[str], set[str], set[str], set[str]]] = [
            (set(), set(), set(), {"__import__"})
        ]
        self._call_scopes: list[tuple[set[str], set[str], set[str], set[str]]] = [
            (set(), set(), set(), set(_FORBIDDEN_DIRECT_CALLS))
        ]

    def _push_scope(self, stmts: Sequence[ast.stmt]) -> None:
        cur_il, cur_im, cur_bi, cur_di = self._scopes[-1]
        next_scope = (set(cur_il), set(cur_im), set(cur_bi), set(cur_di))
        _collect_scope_import_aliases(stmts, *next_scope)
        _collect_assigned_import_aliases(stmts, *next_scope)
        self._scopes.append(next_scope)

        cur_os, cur_aio, cur_cbi, cur_bad = self._call_scopes[-1]
        next_call = (set(cur_os), set(cur_aio), set(cur_cbi), set(cur_bad))
        _collect_forbidden_call_aliases(stmts, *next_call)
        self._call_scopes.append(next_call)

    def _is_live_proxy_allowed(self) -> bool:
        return (
            self._is_policy_tools
            and len(self._scope_stack) == 1
            and self._scope_stack[0][0] in {"func", "async_func"}
            and self._scope_stack[0][1] in _POLICY_TOOLS_PROXY_ALLOWED_FUNCS
        )

    def _resolve_relative(self, level: int, module: str | None) -> str | None:
        trim = level - 1
        if trim > len(self._pkg_parts):
            return None
        base_parts = self._pkg_parts if trim == 0 else self._pkg_parts[:-trim]
        sub_parts = tuple(module.split(".")) if module else ()
        return ".".join((*base_parts, *sub_parts))

    def _check_target(self, target: str, lineno: int, *, kind: str, check_adk_dyn: bool) -> None:
        if check_adk_dyn and _is_adk_module(target):
            self.findings.append(
                f"{self.rel}:{lineno}: [{self._tag}] forbidden ADK {kind} import ({target})"
            )
        elif _is_prefixed_module(target, "tiergate.adapters.adk"):
            self.findings.append(
                f"{self.rel}:{lineno}: [{self._tag}] forbidden ADK adapter {kind} import ({target})"
            )
        elif self._is_policy_tools and _is_prefixed_module(target, "tiergate.mcp_ext"):
            self.findings.append(
                f"{self.rel}:{lineno}: [{self._tag}] forbidden mcp_ext {kind} import ({target})"
            )
        elif (
            self._is_policy_tools
            and _is_prefixed_module(target, "tiergate.proxy")
            and not self._is_live_proxy_allowed()
        ):
            self.findings.append(
                f"{self.rel}:{lineno}: [{self._tag}] "
                f"forbidden eager or non-live proxy {kind} import ({target})"
            )

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef, *, kind: str) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        for tp in node.type_params:
            self.visit(tp)
        self.visit(node.args)
        if node.returns is not None:
            self.visit(node.returns)
        self._scope_stack.append((kind, node.name))
        self._push_scope(node.body)
        for stmt in node.body:
            self.visit(stmt)
        self._call_scopes.pop()
        self._scopes.pop()
        self._scope_stack.pop()

    def visit_Module(self, node: ast.Module) -> None:
        _collect_scope_import_aliases(node.body, *self._scopes[-1])
        _collect_assigned_import_aliases(node.body, *self._scopes[-1])
        _collect_forbidden_call_aliases(node.body, *self._call_scopes[-1])
        for stmt in node.body:
            self.visit(stmt)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node, kind="func")

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node, kind="async_func")

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        for tp in node.type_params:
            self.visit(tp)
        for base in node.bases:
            self.visit(base)
        for kw in node.keywords:
            self.visit(kw)
        self._scope_stack.append(("class", node.name))
        self._push_scope(node.body)
        for stmt in node.body:
            self.visit(stmt)
        self._call_scopes.pop()
        self._scopes.pop()
        self._scope_stack.pop()

    def _visit_nested_expr_scope(self, node: ast.AST, kind: str, name: str) -> None:
        self._scope_stack.append((kind, name))
        self.generic_visit(node)
        self._scope_stack.pop()

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self._visit_nested_expr_scope(node, "lambda", "<lambda>")

    def visit_TypeAlias(self, node: ast.TypeAlias) -> None:
        self._visit_nested_expr_scope(node, "type_alias", node.name.id)

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._visit_nested_expr_scope(node, "genexp", "<genexp>")

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._visit_nested_expr_scope(node, "listcomp", "<listcomp>")

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._visit_nested_expr_scope(node, "setcomp", "<setcomp>")

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._visit_nested_expr_scope(node, "dictcomp", "<dictcomp>")

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._check_target(alias.name, node.lineno, kind="static", check_adk_dyn=False)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if (
            node.level == 0
            and node.module in {"os", "asyncio", "asyncio.subprocess", "builtins"}
            and any(alias.name == "*" for alias in node.names)
        ):
            self.findings.append(
                f"{self.rel}:{node.lineno}: [{self._tag}] "
                f"forbidden wildcard import from {node.module}"
            )
        target = (
            node.module or ""
            if node.level == 0
            else self._resolve_relative(node.level, node.module)
        )
        if target is None:
            return
        if target == "tiergate":
            for alias in node.names:
                self._check_target(
                    f"tiergate.{alias.name}", node.lineno, kind="static", check_adk_dyn=False
                )
        elif target == "tiergate.adapters" and any(alias.name == "adk" for alias in node.names):
            self._check_target(
                "tiergate.adapters.adk", node.lineno, kind="static", check_adk_dyn=False
            )
        else:
            self._check_target(target, node.lineno, kind="static", check_adk_dyn=False)

    def visit_Call(self, node: ast.Call) -> None:
        for kw in node.keywords:
            if kw.arg == "shell" and not (
                isinstance(kw.value, ast.Constant) and kw.value.value is False
            ):
                self.findings.append(
                    f"{self.rel}:{node.lineno}: [{self._tag}] forbidden shell=True call"
                )
        os_mods, asyncio_mods, c_builtins, bad_fns = self._call_scopes[-1]
        if isinstance(node.func, ast.Name) and node.func.id in bad_fns:
            self.findings.append(
                f"{self.rel}:{node.lineno}: [{self._tag}] forbidden call ({node.func.id})"
            )
        elif isinstance(node.func, ast.Attribute):
            is_bad_attr = (
                node.func.attr == "create_subprocess_shell"
                or (
                    isinstance(node.func.value, ast.Name)
                    and node.func.value.id in os_mods
                    and node.func.attr in _FORBIDDEN_OS_CALLS
                )
                or (
                    isinstance(node.func.value, ast.Name)
                    and node.func.value.id in asyncio_mods
                    and node.func.attr == "create_subprocess_shell"
                )
                or (
                    isinstance(node.func.value, ast.Name)
                    and node.func.value.id in c_builtins
                    and node.func.attr in _FORBIDDEN_DIRECT_CALLS
                )
            )
            if is_bad_attr:
                self.findings.append(
                    f"{self.rel}:{node.lineno}: [{self._tag}] forbidden call ({node.func.attr})"
                )

        importlib_mods, import_module_fns, builtins_mods, dunder_import_fns = self._scopes[-1]
        is_import_module = (
            isinstance(node.func, ast.Name) and node.func.id in import_module_fns
        ) or (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "import_module"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in importlib_mods
        )
        is_dunder_import = (
            isinstance(node.func, ast.Name) and node.func.id in dunder_import_fns
        ) or (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "__import__"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in (builtins_mods | importlib_mods)
        )
        if is_import_module or is_dunder_import:
            target = _extract_str_arg(node, 0, "name")
            package = _extract_str_arg(node, 1, "package") if is_import_module else None
            resolved = (
                _resolve_dynamic_import_target(target, package, is_import_module=is_import_module)
                if target is not None
                else None
            )
            if resolved is not None:
                self._check_target(resolved, node.lineno, kind="dynamic", check_adk_dyn=True)
                if is_dunder_import:
                    fl_names, fl_ok = _extract_fromlist_strs(_extract_call_arg(node, 3, "fromlist"))
                    if fl_ok and fl_names:
                        if resolved == "google" and "adk" in fl_names:
                            self._check_target(
                                "google.adk", node.lineno, kind="dynamic", check_adk_dyn=True
                            )
                        elif resolved == "tiergate.adapters" and "adk" in fl_names:
                            self._check_target(
                                "tiergate.adapters.adk",
                                node.lineno,
                                kind="dynamic",
                                check_adk_dyn=True,
                            )
                        elif resolved == "tiergate":
                            for name in fl_names:
                                self._check_target(
                                    f"tiergate.{name}",
                                    node.lineno,
                                    kind="dynamic",
                                    check_adk_dyn=True,
                                )
        self.generic_visit(node)


def _check_bucket_isolation(tree: ast.AST, rel: Path) -> list[str]:
    if _is_policy_tools_module(rel):
        visitor = _BucketIsolationVisitor(rel, tag="policy-tools-isolation", is_policy_tools=True)
        visitor.visit(tree)
        return visitor.findings
    if _is_mcp_ext_module(rel):
        visitor = _BucketIsolationVisitor(rel, tag="mcp-ext-isolation", is_policy_tools=False)
        visitor.visit(tree)
        return visitor.findings
    if _is_proxy_http_module(rel):
        visitor = _BucketIsolationVisitor(rel, tag="http-isolation", is_policy_tools=False)
        visitor.visit(tree)
        return visitor.findings
    return []


def _check_proxy_adk_imports(tree: ast.AST, rel: Path) -> list[str]:
    if not _is_proxy_module(rel):
        return []
    visitor = _ProxyAdkImportVisitor(rel)
    visitor.visit(tree)
    return visitor.findings


def _check_cli_imports(tree: ast.AST, rel: Path) -> list[str]:
    if not _is_cli_module(rel):
        return []
    visitor = _CliImportVisitor(rel)
    visitor.visit(tree)
    return visitor.findings


def _check_otel_imports(tree: ast.AST, rel: Path) -> list[str]:
    visitor = _ScopedDynamicImportVisitor(
        rel,
        tag="otel-isolation",
        label="OpenTelemetry",
        module_prefix="opentelemetry",
        loader_path=_OTEL_LOADER_PATH,
        loader_func=_OTEL_LOADER_FUNC,
        allowed_module=_OTEL_ALLOWED_MODULE,
    )
    visitor.visit(tree)
    return visitor.findings


def _check_yaml_imports(tree: ast.AST, rel: Path) -> list[str]:
    visitor = _ScopedDynamicImportVisitor(
        rel,
        tag="yaml-isolation",
        label="YAML",
        module_prefix="yaml",
        loader_path=_YAML_LOADER_PATH,
        loader_func=_YAML_LOADER_FUNC,
        allowed_module=_YAML_ALLOWED_MODULE,
    )
    visitor.visit(tree)
    return visitor.findings


def _check_mcp_imports(tree: ast.AST, rel: Path) -> list[str]:
    if _is_proxy_module(rel):
        allow_lazy, tag = True, "proxy-isolation"
    elif _is_policy_tools_module(rel):
        allow_lazy, tag = True, "policy-tools-isolation"
    elif _is_mcp_ext_module(rel):
        allow_lazy, tag = True, "mcp-ext-isolation"
    elif _is_mcp_adapter(rel):
        allow_lazy, tag = True, "mcp-isolation"
    else:
        allow_lazy, tag = False, "mcp-isolation"
    visitor = _McpImportVisitor(rel, allow_lazy_in_func=allow_lazy, tag=tag)
    visitor.visit(tree)
    return visitor.findings


def _check_http_imports(tree: ast.AST, rel: Path) -> list[str]:
    visitor = _McpImportVisitor(
        rel,
        allow_lazy_in_func=_is_proxy_http_module(rel),
        tag="http-isolation",
        matcher=_is_http_stack_module,
        label="HTTP stack",
    )
    visitor.visit(tree)
    return visitor.findings


def _check_adk_imports(tree: ast.AST, rel: Path) -> list[str]:
    findings: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _is_adk_module(alias.name):
                    findings.append(
                        f"{rel}:{node.lineno}: [adk-isolation] "
                        f"forbidden ADK import outside adapters/adk ({alias.name})"
                    )
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            mod = node.module or ""
            if _is_adk_module(mod):
                findings.append(
                    f"{rel}:{node.lineno}: [adk-isolation] "
                    f"forbidden ADK import outside adapters/adk ({mod})"
                )
            elif mod == "google" and any(alias.name == "adk" for alias in node.names):
                findings.append(
                    f"{rel}:{node.lineno}: [adk-isolation] "
                    "forbidden ADK import outside adapters/adk (google.adk)"
                )
    return findings


def _matches_symbol(expr: ast.expr | None, name: str) -> bool:
    return (isinstance(expr, ast.Name) and expr.id == name) or (
        isinstance(expr, ast.Attribute) and expr.attr == name
    )


def _is_protocol_base(base: ast.expr) -> bool:
    return _matches_symbol(base.value if isinstance(base, ast.Subscript) else base, "Protocol")


def _is_overload_decorator(dec: ast.expr) -> bool:
    return _matches_symbol(dec, "overload")


def _is_not_implemented_exc(exc: ast.expr | None) -> bool:
    return _matches_symbol(exc.func if isinstance(exc, ast.Call) else exc, "NotImplementedError")


def _direct_raises(body: list[ast.stmt]) -> list[ast.Raise]:
    raises: list[ast.Raise] = []
    stack: list[ast.AST] = list(body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(node, ast.Raise):
            raises.append(node)
        stack.extend(ast.iter_child_nodes(node))
    return raises


class _StubVisitor(ast.NodeVisitor):
    def __init__(self, rel: Path) -> None:
        self.rel = rel
        self.findings: list[str] = []
        self._in_protocol: list[bool] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._in_protocol.append(any(_is_protocol_base(base) for base in node.bases))
        self.generic_visit(node)
        self._in_protocol.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._check_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._check_function(node)

    def _check_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        is_exempt = (bool(self._in_protocol) and self._in_protocol[-1]) or any(
            _is_overload_decorator(dec) for dec in node.decorator_list
        )
        if not is_exempt:
            body = node.body
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                body = body[1:]

            if len(body) == 1:
                stmt = body[0]
                if isinstance(stmt, ast.Pass):
                    self.findings.append(
                        f"{self.rel}:{node.lineno}: [anti-stub] bare pass-only body in {node.name}"
                    )
                elif (
                    isinstance(stmt, ast.Expr)
                    and isinstance(stmt.value, ast.Constant)
                    and stmt.value.value is Ellipsis
                ):
                    self.findings.append(
                        f"{self.rel}:{node.lineno}: [anti-stub] "
                        f"bare ellipsis-only body in {node.name}"
                    )

            for raise_node in _direct_raises(node.body):
                if _is_not_implemented_exc(raise_node.exc):
                    self.findings.append(
                        f"{self.rel}:{raise_node.lineno}: [anti-stub] "
                        f"NotImplementedError in {node.name}"
                    )

        self._in_protocol.append(False)
        self.generic_visit(node)
        self._in_protocol.pop()


def _is_mark_skip(expr: ast.expr) -> bool:
    if not (isinstance(expr, ast.Attribute) and expr.attr in _SKIP_NAMES):
        return False
    owner = expr.value
    if (
        isinstance(owner, ast.Attribute)
        and owner.attr == "mark"
        and isinstance(owner.value, ast.Name)
        and owner.value.id == "pytest"
    ):
        return True
    return isinstance(owner, ast.Name) and owner.id == "mark"


def _is_direct_skip(expr: ast.expr) -> bool:
    return (
        isinstance(expr, ast.Attribute)
        and expr.attr in _SKIP_NAMES
        and isinstance(expr.value, ast.Name)
        and expr.value.id == "pytest"
    )


def _has_issue_reason(call: ast.Call) -> bool:
    for kw in call.keywords:
        if (
            kw.arg == "reason"
            and isinstance(kw.value, ast.Constant)
            and isinstance(kw.value.value, str)
            and _ISSUE_REF.search(kw.value.value)
        ):
            return True
    return False


class _SkipVisitor(ast.NodeVisitor):
    def __init__(self, rel: Path) -> None:
        self.rel = rel
        self.findings: list[str] = []

    def visit_Call(self, node: ast.Call) -> None:
        if _is_mark_skip(node.func) or _is_direct_skip(node.func):
            if not _has_issue_reason(node):
                self.findings.append(
                    f"{self.rel}:{node.lineno}: [anti-skip] "
                    "skip/xfail requires reason= with #<issue>"
                )
            for arg in node.args:
                self.visit(arg)
            for kw in node.keywords:
                self.visit(kw)
            return
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if _is_mark_skip(node):
            self.findings.append(
                f"{self.rel}:{node.lineno}: [anti-skip] "
                "bare skip/xfail marker requires reason= with #<issue>"
            )
            return
        self.generic_visit(node)


ConfigState = Literal["frozen", "none", "invalid"]


@dataclass(frozen=True)
class _ModuleScope:
    mod_name: str
    symbol_aliases: dict[str, tuple[str, str]]
    module_aliases: dict[str, str]


@dataclass(frozen=True)
class _ClassRecord:
    rel: Path
    lineno: int
    name: str
    bases: tuple[tuple[str, str], ...]
    config_state: ConfigState


def _module_info(rel: Path) -> tuple[str, tuple[str, ...]]:
    parts = rel.with_suffix("").parts[1:]
    if parts[-1] == "__init__":
        return ".".join(parts[:-1]), parts[:-1]
    return ".".join(parts), parts[:-1]


def _build_module_scope(rel: Path, tree: ast.AST) -> _ModuleScope:
    mod_name, pkg_parts = _module_info(rel)
    symbol_aliases: dict[str, tuple[str, str]] = {}
    module_aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    module_aliases[alias.asname] = alias.name
                else:
                    top = alias.name.split(".", 1)[0]
                    module_aliases[top] = top
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                target_mod = node.module or ""
            else:
                trim = node.level - 1
                if trim > len(pkg_parts):
                    continue
                base_parts = pkg_parts if trim == 0 else pkg_parts[:-trim]
                sub_parts = tuple(node.module.split(".")) if node.module else ()
                target_mod = ".".join((*base_parts, *sub_parts))
            for alias in node.names:
                if alias.name == "*":
                    continue
                local_name = alias.asname or alias.name
                symbol_aliases[local_name] = (target_mod, alias.name)
                if target_mod:
                    module_aliases[local_name] = f"{target_mod}.{alias.name}"
    return _ModuleScope(
        mod_name=mod_name,
        symbol_aliases=symbol_aliases,
        module_aliases=module_aliases,
    )


def _dotted_name(expr: ast.expr) -> list[str] | None:
    parts: list[str] = []
    current: ast.expr = expr
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if not isinstance(current, ast.Name):
        return None
    parts.append(current.id)
    parts.reverse()
    return parts


def _resolve_symbol(expr: ast.expr, scope: _ModuleScope) -> tuple[str, str] | None:
    target = expr.value if isinstance(expr, ast.Subscript) else expr
    parts = _dotted_name(target)
    if not parts:
        return None
    if len(parts) == 1:
        name = parts[0]
        if name in scope.symbol_aliases:
            return scope.symbol_aliases[name]
        if name == "BaseModel":
            return ("pydantic", "BaseModel")
        return (scope.mod_name, name)
    prefix = scope.module_aliases.get(parts[0], parts[0])
    target_mod = ".".join([prefix, *parts[1:-1]])
    return (target_mod, parts[-1])


def _is_pydantic_base_model(ref: tuple[str, str]) -> bool:
    return ref[1] == "BaseModel" and ref[0] in _BASE_MODEL_MODULES


def _is_config_dict_frozen(value: ast.expr, scope: _ModuleScope) -> bool:
    if not isinstance(value, ast.Call):
        return False
    resolved = _resolve_symbol(value.func, scope)
    is_unaliased_name = (
        isinstance(value.func, ast.Name)
        and value.func.id == "ConfigDict"
        and "ConfigDict" not in scope.symbol_aliases
    )
    is_config_dict = (
        resolved is not None and resolved[1] == "ConfigDict" and resolved[0] in _CONFIG_DICT_MODULES
    ) or is_unaliased_name
    if not is_config_dict:
        return False
    return any(
        kw.arg == "frozen" and isinstance(kw.value, ast.Constant) and kw.value.value is True
        for kw in value.keywords
    )


def _has_unsafe_class_keywords(node: ast.ClassDef) -> bool:
    for kw in node.keywords:
        if kw.arg is None:
            return True
        if kw.arg == "frozen" and not (
            isinstance(kw.value, ast.Constant) and kw.value.value is True
        ):
            return True
    return False


def _model_config_state(node: ast.ClassDef, scope: _ModuleScope) -> ConfigState:
    if _has_unsafe_class_keywords(node):
        return "invalid"
    rhs: ast.expr | None = None
    for stmt in node.body:
        if isinstance(stmt, ast.ClassDef) and stmt.name == "Config":
            return "invalid"
        if isinstance(stmt, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == "model_config" for t in stmt.targets):
                rhs = stmt.value
        elif (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and stmt.target.id == "model_config"
            and stmt.value is not None
        ):
            rhs = stmt.value
    if rhs is None:
        return "none"
    if _is_config_dict_frozen(rhs, scope):
        return "frozen"
    return "invalid"


def _build_class_record(rel: Path, node: ast.ClassDef, scope: _ModuleScope) -> _ClassRecord:
    bases = tuple(
        resolved for base in node.bases if (resolved := _resolve_symbol(base, scope)) is not None
    )
    return _ClassRecord(
        rel=rel,
        lineno=node.lineno,
        name=node.name,
        bases=bases,
        config_state=_model_config_state(node, scope),
    )


def _iter_class_defs(node: ast.AST) -> list[ast.ClassDef]:
    classes: list[ast.ClassDef] = []
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.ClassDef):
            classes.append(child)
        classes.extend(_iter_class_defs(child))
    return classes


def _check_frozen_models(
    root: Path,
    target_src_trees: dict[Path, ast.AST],
) -> list[str]:
    if not target_src_trees:
        return []

    all_src_trees: dict[Path, ast.AST] = dict(target_src_trees)
    src_root = root / "src" / "tiergate"
    if src_root.exists():
        for candidate in sorted(src_root.rglob("*.py")):
            rel = _relative_to_root(candidate, root)
            if rel in all_src_trees:
                continue
            try:
                all_src_trees[rel] = ast.parse(
                    candidate.read_text(encoding="utf-8"),
                    filename=str(rel),
                )
            except SyntaxError:
                continue

    module_imports: dict[str, dict[str, tuple[str, str]]] = {}
    class_index: dict[tuple[str, str], _ClassRecord] = {}
    target_classes: list[_ClassRecord] = []

    for rel, tree in all_src_trees.items():
        scope = _build_module_scope(rel, tree)
        module_imports[scope.mod_name] = scope.symbol_aliases

        if isinstance(tree, ast.Module):
            for stmt in tree.body:
                if isinstance(stmt, ast.ClassDef):
                    class_index[(scope.mod_name, stmt.name)] = _build_class_record(rel, stmt, scope)

        if rel in target_src_trees:
            for cls_node in _iter_class_defs(tree):
                target_classes.append(_build_class_record(rel, cls_node, scope))

    def _follow_ref(ref: tuple[str, str]) -> tuple[str, str]:
        current = ref
        seen: set[tuple[str, str]] = set()
        while (
            current not in class_index
            and not _is_pydantic_base_model(current)
            and current not in seen
        ):
            seen.add(current)
            next_ref = module_imports.get(current[0], {}).get(current[1])
            if next_ref is None:
                break
            current = next_ref
        return current

    def _is_basemodel(record: _ClassRecord, visiting: frozenset[tuple[str, str]]) -> bool:
        for base in record.bases:
            resolved = _follow_ref(base)
            if _is_pydantic_base_model(resolved):
                return True
            if (
                resolved in class_index
                and resolved not in visiting
                and _is_basemodel(class_index[resolved], visiting | {resolved})
            ):
                return True
        return False

    def _is_frozen(record: _ClassRecord, visiting: frozenset[tuple[str, str]]) -> bool:
        if record.config_state == "frozen":
            return True
        if record.config_state == "invalid":
            return False
        has_frozen_parent = False
        for base in record.bases:
            resolved = _follow_ref(base)
            if resolved in class_index and resolved not in visiting:
                parent = class_index[resolved]
                next_visiting = visiting | {resolved}
                if _is_basemodel(parent, next_visiting):
                    if not _is_frozen(parent, next_visiting):
                        return False
                    has_frozen_parent = True
        return has_frozen_parent

    findings: list[str] = []
    for cls in target_classes:
        if _is_basemodel(cls, frozenset()) and not _is_frozen(cls, frozenset()):
            findings.append(
                f"{cls.rel}:{cls.lineno}: [frozen-model] "
                f"BaseModel subclass {cls.name} must define model_config = ConfigDict(frozen=True)"
            )
    return findings


def check_paths(root: Path, raw_paths: list[str]) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    module_loc: dict[str, int] = {name: 0 for name in MODULE_LOC_LIMITS}
    target_src_trees: dict[Path, ast.AST] = {}

    for path in _collect_py_files(root, raw_paths):
        rel = _relative_to_root(path, root)
        source = path.read_text(encoding="utf-8")
        try:
            tree = ast.parse(source, filename=str(rel))
        except SyntaxError as exc:
            lineno = exc.lineno or 1
            errors.append(f"{rel}:{lineno}: [syntax-error] {exc.msg}")
            continue

        if _is_src(rel):
            module_name = _classify_module(rel)
            if module_name is None:
                errors.append(
                    f"{rel}:1: [unbucketed-module] file is outside "
                    f"ADR-0003/ADR-0005/ADR-0006/ADR-0007/ADR-0008/ADR-0009/ADR-0010 "
                    f"module ceilings ({', '.join(MODULE_LOC_LIMITS)})"
                )
            else:
                module_loc[module_name] += _count_code_lines(source)

            if not _is_adk_adapter(rel):
                errors.extend(_check_adk_imports(tree, rel))
            errors.extend(_check_otel_imports(tree, rel))
            errors.extend(_check_yaml_imports(tree, rel))
            errors.extend(_check_mcp_imports(tree, rel))
            errors.extend(_check_http_imports(tree, rel))
            errors.extend(_check_proxy_adk_imports(tree, rel))
            errors.extend(_check_bucket_isolation(tree, rel))
            errors.extend(_check_cli_imports(tree, rel))

            target_src_trees[rel] = tree
            stub_visitor = _StubVisitor(rel)
            stub_visitor.visit(tree)
            errors.extend(stub_visitor.findings)

        if _is_test(rel):
            skip_visitor = _SkipVisitor(rel)
            skip_visitor.visit(tree)
            errors.extend(skip_visitor.findings)

    errors.extend(_check_frozen_models(root, target_src_trees))

    core_loc = module_loc["core"]
    if core_loc > CORE_LOC_MAX:
        errors.append(
            f"src/tiergate:1: [core-loc] core LOC is {core_loc} (hard limit {CORE_LOC_MAX})"
        )
    elif core_loc > CORE_LOC_WARN:
        warnings.append(
            f"src/tiergate:1: [core-loc] core LOC is {core_loc} (warning threshold {CORE_LOC_WARN})"
        )

    for module_name, limit in MODULE_LOC_LIMITS.items():
        if module_name == "core":
            continue
        loc = module_loc[module_name]
        if loc > limit:
            errors.append(
                f"src/tiergate/{module_name}:1: [module-loc] "
                f"{module_name} LOC is {loc} (hard limit {limit})"
            )

    return errors, warnings


def _run_verify_hashes(root: Path, manifest_path: Path) -> int:
    try:
        raw_text = (
            sys.stdin.read()
            if str(manifest_path) == "-"
            else manifest_path.read_text(encoding="utf-8")
        )
        parsed: object = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
        print(
            f"{manifest_path}:1: [hash-drift] failed to load hash manifest: {exc}",
            file=sys.stderr,
        )
        return 1
    if not isinstance(parsed, dict):
        print(
            f"{manifest_path}:1: [hash-drift] hash manifest must be a JSON object of path->sha256",
            file=sys.stderr,
        )
        return 1
    parsed_dict = cast(dict[object, object], parsed)
    if not all(isinstance(k, str) for k in parsed_dict):
        print(
            f"{manifest_path}:1: [hash-drift] hash manifest must be a JSON object of path->sha256",
            file=sys.stderr,
        )
        return 1
    errors = verify_immutable_hashes(root, cast(Mapping[str, object], parsed_dict))
    for error in errors:
        print(error, file=sys.stderr)
    return 1 if errors else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="Repository root containing src/tiergate/ and tests/.",
    )
    hash_mode = parser.add_mutually_exclusive_group()
    hash_mode.add_argument(
        "--print-hashes",
        action="store_true",
        help="Print deterministic SHA-256 JSON digests for immutable optimizer targets.",
    )
    hash_mode.add_argument(
        "--verify-hashes",
        type=Path,
        default=None,
        help="Verify immutable optimizer targets against a JSON hash manifest (or '-' for stdin).",
    )
    parser.add_argument(
        "paths",
        nargs="*",
        help="Optional file or directory paths to scan.",
    )
    args = parser.parse_args(argv)

    if args.print_hashes:
        try:
            hashes = compute_immutable_hashes(args.root)
        except OSError as exc:
            print(f"{args.root}:1: [hash-drift] {exc}", file=sys.stderr)
            return 1
        print(json.dumps(hashes, indent=2, sort_keys=True))
        return 0

    if args.verify_hashes is not None:
        return _run_verify_hashes(args.root, args.verify_hashes)

    errors, warnings = check_paths(args.root, args.paths)

    for warning in warnings:
        print(warning, file=sys.stderr)
    for error in errors:
        print(error, file=sys.stderr)

    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
