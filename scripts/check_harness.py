#!/usr/bin/env python3
"""AST-based agent harness guard for ADR-0001 isolation, LOC budget, stubs, and skips."""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

CORE_LOC_WARN = 2000
CORE_LOC_MAX = 2500

_ISSUE_REF = re.compile(r"#\d+")
_SKIP_NAMES = frozenset({"skip", "xfail"})


def _relative_to_root(path: Path, root: Path) -> Path:
    try:
        return path.resolve().relative_to(root.resolve())
    except ValueError:
        return path


def _is_src(rel: Path) -> bool:
    return rel.parts[:2] == ("src", "tiergate")


def _is_core(rel: Path) -> bool:
    return _is_src(rel) and rel.parts[:3] != ("src", "tiergate", "adapters")


def _is_test(rel: Path) -> bool:
    return rel.parts[:1] == ("tests",)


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


def _check_adk_imports(tree: ast.AST, rel: Path) -> list[str]:
    findings: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _is_adk_module(alias.name):
                    findings.append(
                        f"{rel}:{node.lineno}: [adk-isolation] "
                        f"forbidden ADK import in core ({alias.name})"
                    )
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            mod = node.module or ""
            if _is_adk_module(mod):
                findings.append(
                    f"{rel}:{node.lineno}: [adk-isolation] forbidden ADK import in core ({mod})"
                )
            elif mod == "google" and any(alias.name == "adk" for alias in node.names):
                findings.append(
                    f"{rel}:{node.lineno}: [adk-isolation] "
                    "forbidden ADK import in core (google.adk)"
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


def check_paths(root: Path, raw_paths: list[str]) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    core_loc = 0

    for path in _collect_py_files(root, raw_paths):
        rel = _relative_to_root(path, root)
        source = path.read_text(encoding="utf-8")
        try:
            tree = ast.parse(source, filename=str(rel))
        except SyntaxError as exc:
            lineno = exc.lineno or 1
            errors.append(f"{rel}:{lineno}: [syntax-error] {exc.msg}")
            continue

        if _is_core(rel):
            core_loc += _count_code_lines(source)
            errors.extend(_check_adk_imports(tree, rel))

        if _is_src(rel):
            stub_visitor = _StubVisitor(rel)
            stub_visitor.visit(tree)
            errors.extend(stub_visitor.findings)

        if _is_test(rel):
            skip_visitor = _SkipVisitor(rel)
            skip_visitor.visit(tree)
            errors.extend(skip_visitor.findings)

    if core_loc > CORE_LOC_MAX:
        errors.append(
            f"src/tiergate:1: [core-loc] core LOC is {core_loc} (hard limit {CORE_LOC_MAX})"
        )
    elif core_loc > CORE_LOC_WARN:
        warnings.append(
            f"src/tiergate:1: [core-loc] core LOC is {core_loc} (warning threshold {CORE_LOC_WARN})"
        )

    return errors, warnings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="Repository root containing src/tiergate/ and tests/.",
    )
    parser.add_argument(
        "paths",
        nargs="*",
        help="Optional file or directory paths to scan.",
    )
    args = parser.parse_args(argv)
    errors, warnings = check_paths(args.root, args.paths)

    for warning in warnings:
        print(warning, file=sys.stderr)
    for error in errors:
        print(error, file=sys.stderr)

    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
