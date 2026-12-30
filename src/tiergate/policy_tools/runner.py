"""Offline Declarative Policy Test runner across tool, resource, and prompt surfaces (ADR-0009)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Annotated, Any, Literal, cast

from pydantic import BaseModel, BeforeValidator, ConfigDict, model_validator

from tiergate.guard import _eval_call, load_policy_bundle  # pyright: ignore[reportPrivateUsage]
from tiergate.guard.loader import (
    MAX_POLICY_DOC_BYTES,
    _check_depth,  # pyright: ignore[reportPrivateUsage]
    _parse_raw,  # pyright: ignore[reportPrivateUsage]
)
from tiergate.guard.surfaces import (
    DV,
    IV,
    SV,
    StrictStr,
    StrList,
    evaluate_prompt,
    evaluate_resource,
    is_clean_str,
    opt_val,
    req,
)
from tiergate.models import JsonValue, PolicyReasonCode

type _Fmt = Literal["json", "yaml"]
type _Surface = Literal["tool", "resource", "prompt"]
type _Verdict = Literal["allow", "deny", "require_approval"]

_SUFF: dict[str, _Fmt] = {".json": "json", ".yaml": "yaml", ".yml": "yaml"}
_OPT_STR = Annotated[str | None, BeforeValidator(partial(opt_val, SV))]
_OPT_DICT = Annotated[dict[str, Any] | None, BeforeValidator(partial(opt_val, DV))]
_REASON_CODES = frozenset(rc.value for rc in PolicyReasonCode)


class PolicyTestCase(BaseModel):
    """Frozen declarative policy test case for one tool, resource, or prompt invocation."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    id: StrictStr
    surface: Annotated[_Surface, BeforeValidator(SV)] = "tool"
    tool: _OPT_STR = None
    uri: _OPT_STR = None
    prompt: _OPT_STR = None
    args: _OPT_DICT = None
    expect_verdict: Annotated[_Verdict, BeforeValidator(SV)]
    expect_reason_code: _OPT_STR = None
    expect_unverified_text: _OPT_STR = None
    expect_readback_contains: StrList | None = None
    expect_readback_not_contains: StrList | None = None

    @model_validator(mode="after")
    def _validate_surface(self) -> PolicyTestCase:
        req(is_clean_str(self.id), f"Invalid test case id: {self.id!r}")
        rc = self.expect_reason_code
        req(rc is None or rc in _REASON_CODES, f"Unknown expect_reason_code: {rc!r}")
        has_tool_assert = (
            "expect_unverified_text" in self.model_fields_set
            or self.expect_readback_contains is not None
            or self.expect_readback_not_contains is not None
        )
        if self.surface == "tool":
            req(self.tool is not None, f"Case {self.id!r} requires 'tool'")
            req(self.uri is None and self.prompt is None, f"Case {self.id!r} forbids uri/prompt")
        else:
            req(self.expect_verdict != "require_approval", f"{self.id!r}: forbids require_approval")
            req(not has_tool_assert, f"{self.id!r}: forbids expect_unverified_text/readback")
            if self.surface == "resource":
                req(self.uri is not None, f"Case {self.id!r} requires 'uri'")
                req(self.tool is None and self.prompt is None and self.args is None, "Bad resource")
            else:
                req(self.prompt is not None, f"Case {self.id!r} requires 'prompt'")
                req(self.tool is None and self.uri is None, f"Case {self.id!r} forbids tool/uri")
        return self


class PolicyTestSuite(BaseModel):
    """Frozen schema_version: 1 Declarative Policy Test suite."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    schema_version: Annotated[Literal[1], BeforeValidator(IV)]
    cases: list[PolicyTestCase]

    @model_validator(mode="after")
    def _validate_cases(self) -> PolicyTestSuite:
        req(bool(self.cases), "Declarative test suite 'cases' must not be empty")
        ids = [c.id for c in self.cases]
        req(len(set(ids)) == len(ids), "Duplicate test case id in suite")
        return self


@dataclass(frozen=True)
class PolicyTestCaseResult:
    """Evaluation outcome for one declarative policy test case."""

    id: str
    surface: _Surface
    passed: bool
    actual_verdict: str
    actual_reason_code: str
    failures: tuple[str, ...] = ()


@dataclass(frozen=True)
class PolicyTestReport:
    """Aggregated declarative policy test report."""

    passed: bool
    policy_path: str
    cases_path: str
    total: int
    passed_count: int
    failed_count: int
    results: tuple[PolicyTestCaseResult, ...]


def load_policy_test_suite(path: Path | str) -> PolicyTestSuite:
    """Load and validate a schema_version: 1 JSON or YAML Declarative Policy Test file."""
    req(isinstance(cast(object, path), (Path, str)), "Cases path must be Path or str")
    p = Path(path)
    req((fmt := _SUFF.get(p.suffix.lower())) is not None, f"Unsupported suffix: {p.suffix!r}")
    with p.open("rb") as fh:
        raw_bytes = fh.read(MAX_POLICY_DOC_BYTES + 1)
    req(len(raw_bytes) <= MAX_POLICY_DOC_BYTES, f"Cases exceed 256 KiB ({MAX_POLICY_DOC_BYTES} B)")
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeError as exc:
        raise ValueError(f"Invalid UTF-8 in test cases: {exc}") from exc
    raw = _parse_raw(text, cast(_Fmt, fmt))
    _check_depth(raw)
    return PolicyTestSuite.model_validate(raw)


def run_policy_tests(policy_path: Path | str, cases_path: Path | str) -> PolicyTestReport:
    """Evaluate all declarative test cases against a schema_version: 1 Policy Document."""
    bundle = load_policy_bundle(policy_path)
    suite = load_policy_test_suite(cases_path)
    results: list[PolicyTestCaseResult] = []
    for case in suite.cases:
        failures: list[str] = []
        if case.surface == "tool":
            raw_tool = cast(str, case.tool)
            ok_n = is_clean_str(raw_tool)
            dec, _sjson, rb, ut, _sha = _eval_call(
                bundle.tools,
                None,
                raw_tool if ok_n else "<invalid>",
                ok_n,
                case.args or {},
                False,
                False,
            )
            verdict, rc = dec.verdict.value, dec.reason_code.value
            if (
                "expect_unverified_text" in case.model_fields_set
                and ut != case.expect_unverified_text
            ):
                exp = (
                    "null"
                    if case.expect_unverified_text is None
                    else repr(case.expect_unverified_text)
                )
                failures.append(f"expected unverified_agent_text {exp}, got {ut!r}")
            for needle in case.expect_readback_contains or ():
                if rb is None or needle not in rb:
                    failures.append(f"expected readback_summary to contain {needle!r}")
            for needle in case.expect_readback_not_contains or ():
                if rb is not None and needle in rb:
                    failures.append(f"expected readback_summary not to contain {needle!r}")
        elif case.surface == "resource":
            sd = evaluate_resource(case.uri, bundle.resources)
            verdict, rc = sd.verdict, sd.reason_code.value
        else:
            sd = evaluate_prompt(
                case.prompt, cast(Mapping[str, object] | None, case.args), bundle.prompts
            )
            verdict, rc = sd.verdict, sd.reason_code.value

        if verdict != case.expect_verdict:
            failures.insert(0, f"expected verdict {case.expect_verdict!r}, got {verdict!r}")
        if case.expect_reason_code is not None and rc != case.expect_reason_code:
            failures.append(f"expected reason_code {case.expect_reason_code!r}, got {rc!r}")
        results.append(
            PolicyTestCaseResult(
                id=case.id,
                surface=case.surface,
                passed=not failures,
                actual_verdict=verdict,
                actual_reason_code=rc,
                failures=tuple(failures),
            )
        )

    passed_count = sum(1 for r in results if r.passed)
    failed_count = len(results) - passed_count
    return PolicyTestReport(
        passed=(failed_count == 0),
        policy_path=str(policy_path),
        cases_path=str(cases_path),
        total=len(results),
        passed_count=passed_count,
        failed_count=failed_count,
        results=tuple(results),
    )


def format_test_report_json(report: PolicyTestReport) -> dict[str, JsonValue]:
    """Convert a PolicyTestReport to canonical JSON-serializable payload (Spec §5.3)."""
    return {
        "passed": report.passed,
        "policy_path": report.policy_path,
        "cases_path": report.cases_path,
        "total": report.total,
        "passed_count": report.passed_count,
        "failed_count": report.failed_count,
        "results": tuple(
            {
                "id": r.id,
                "surface": r.surface,
                "passed": r.passed,
                "actual_verdict": r.actual_verdict,
                "actual_reason_code": r.actual_reason_code,
                "failures": r.failures,
            }
            for r in report.results
        ),
    }


def format_test_report_human(report: PolicyTestReport) -> tuple[str, ...]:
    """Format a PolicyTestReport as concise human-readable lines."""
    lines: list[str] = []
    for r in report.results:
        st = "PASS" if r.passed else "FAIL"
        lines.append(
            f"[{st}] {r.id} ({r.surface}): verdict={r.actual_verdict} reason={r.actual_reason_code}"
        )
        lines.extend(f"  - {f}" for f in r.failures)
    summary = "PASS" if report.passed else "FAIL"
    lines.append(
        f"{summary}: {report.passed_count}/{report.total} passed, {report.failed_count} failed "
        f"(policy={report.policy_path}, cases={report.cases_path})"
    )
    return tuple(lines)
