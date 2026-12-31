"""Offline Declarative Policy Test runner across tool, resource, and prompt surfaces (ADR-0009)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Annotated, Any, Literal, cast

from pydantic import BaseModel, BeforeValidator, ConfigDict, model_validator

from tiergate.guard import _eval_call, load_policy_bundle  # pyright: ignore[reportPrivateUsage]
from tiergate.guard import loader as gl
from tiergate.guard import surfaces as sf
from tiergate.models import JsonValue, PolicyReasonCode

type _Fmt = Literal["json", "yaml"]
type _Surface = Literal["tool", "resource", "prompt"]
type _Verdict = Literal["allow", "deny", "require_approval"]
_SUFF: dict[str, _Fmt] = {".json": "json", ".yaml": "yaml", ".yml": "yaml"}
_OPT_STR = Annotated[str | None, BeforeValidator(partial(sf.opt_val, sf.SV))]
_OPT_DICT = Annotated[dict[str, Any] | None, BeforeValidator(partial(sf.opt_val, sf.DV))]
_REASON_CODES = frozenset(rc.value for rc in PolicyReasonCode)
_RKS = ("id", "surface", "passed", "actual_verdict", "actual_reason_code", "failures")
_JKS = ("passed", "policy_path", "cases_path", "total", "passed_count", "failed_count", "results")


class PolicyTestCase(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    id: sf.StrictStr
    surface: Annotated[_Surface, BeforeValidator(sf.SV)] = "tool"
    tool: _OPT_STR = None
    uri: _OPT_STR = None
    prompt: _OPT_STR = None
    args: _OPT_DICT = None
    expect_verdict: Annotated[_Verdict, BeforeValidator(sf.SV)]
    expect_reason_code: _OPT_STR = None
    expect_unverified_text: _OPT_STR = None
    expect_readback_contains: sf.StrList | None = None
    expect_readback_not_contains: sf.StrList | None = None

    @model_validator(mode="after")
    def _validate_surface(self) -> PolicyTestCase:
        sf.req(sf.is_clean_str(self.id), f"Invalid test case id: {self.id!r}")
        rc = self.expect_reason_code
        sf.req(rc is None or rc in _REASON_CODES, f"Unknown expect_reason_code: {rc!r}")
        rb = (self.expect_readback_contains, self.expect_readback_not_contains)
        ta = "expect_unverified_text" in self.model_fields_set or any(x is not None for x in rb)
        if self.surface == "tool":
            sf.req(self.tool is not None and self.uri is None and self.prompt is None, "Bad tool")
            return self
        sf.req(self.expect_verdict != "require_approval", f"{self.id!r}: no require_approval")
        sf.req(not ta, f"{self.id!r}: forbids expect_unverified_text/readback")
        if self.surface == "resource":
            ns = (self.tool, self.prompt, self.args)
            sf.req(self.uri is not None and all(x is None for x in ns), "Bad resource")
        else:
            sf.req(self.prompt is not None and self.tool is None and self.uri is None, "Bad prompt")
        return self


class PolicyTestSuite(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    schema_version: Annotated[Literal[1], BeforeValidator(sf.IV)]
    cases: list[PolicyTestCase]

    @model_validator(mode="after")
    def _validate_cases(self) -> PolicyTestSuite:
        sf.req(bool(self.cases), "Declarative test suite 'cases' must not be empty")
        sf.req(len({c.id for c in self.cases}) == len(self.cases), "Duplicate test case id")
        return self


@dataclass(frozen=True)
class PolicyTestCaseResult:
    id: str
    surface: _Surface
    passed: bool
    actual_verdict: str
    actual_reason_code: str
    failures: tuple[str, ...] = ()


@dataclass(frozen=True)
class PolicyTestReport:
    passed: bool
    policy_path: str
    cases_path: str
    total: int
    passed_count: int
    failed_count: int
    results: tuple[PolicyTestCaseResult, ...]


def load_policy_test_suite(path: Path | str) -> PolicyTestSuite:
    """Load and validate a schema_version: 1 JSON or YAML Declarative Policy Test file."""
    sf.req(isinstance(cast(object, path), (Path, str)), "Cases path must be Path or str")
    p = Path(path)
    sf.req((fmt := _SUFF.get(p.suffix.lower())) is not None, f"Unsupported suffix: {p.suffix!r}")
    with p.open("rb") as fh:
        raw_bytes = fh.read(gl.MAX_POLICY_DOC_BYTES + 1)
    sf.req(len(raw_bytes) <= gl.MAX_POLICY_DOC_BYTES, "Cases exceed 256 KiB")
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeError as exc:
        raise ValueError(f"Invalid UTF-8 in test cases: {exc}") from exc
    raw = gl._parse_raw(text, cast(_Fmt, fmt))  # pyright: ignore[reportPrivateUsage]
    gl._check_depth(raw)  # pyright: ignore[reportPrivateUsage]
    return PolicyTestSuite.model_validate(raw)


def run_policy_tests(policy_path: Path | str, cases_path: Path | str) -> PolicyTestReport:
    """Evaluate all declarative test cases against a schema_version: 1 Policy Document."""
    bundle, suite = load_policy_bundle(policy_path), load_policy_test_suite(cases_path)
    results: list[PolicyTestCaseResult] = []
    for c in suite.cases:
        fs: list[str] = []
        if c.surface == "tool":
            ok = sf.is_clean_str(rt := cast(str, c.tool))
            dec, _, rb, ut, _ = _eval_call(
                bundle.tools, None, rt if ok else "<invalid>", ok, c.args or {}, False, False
            )
            v, rc = dec.verdict.value, dec.reason_code.value
            if "expect_unverified_text" in c.model_fields_set and ut != c.expect_unverified_text:
                exp = "null" if c.expect_unverified_text is None else repr(c.expect_unverified_text)
                fs.append(f"expected unverified_agent_text {exp}, got {ut!r}")
            for n in c.expect_readback_contains or ():
                if rb is None or n not in rb:
                    fs.append(f"expected readback_summary to contain {n!r}")
            for n in c.expect_readback_not_contains or ():
                if rb is not None and n in rb:
                    fs.append(f"expected readback_summary not to contain {n!r}")
        elif c.surface == "resource":
            sd = sf.evaluate_resource(c.uri, bundle.resources)
            v, rc = sd.verdict, sd.reason_code.value
        else:
            am = cast(Mapping[str, object] | None, c.args)
            sd = sf.evaluate_prompt(c.prompt, am, bundle.prompts)
            v, rc = sd.verdict, sd.reason_code.value
        if v != c.expect_verdict:
            fs.insert(0, f"expected verdict {c.expect_verdict!r}, got {v!r}")
        if c.expect_reason_code is not None and rc != c.expect_reason_code:
            fs.append(f"expected reason_code {c.expect_reason_code!r}, got {rc!r}")
        results.append(PolicyTestCaseResult(c.id, c.surface, not fs, v, rc, tuple(fs)))
    pc = sum(r.passed for r in results)
    fc = len(results) - pc
    return PolicyTestReport(
        fc == 0, str(policy_path), str(cases_path), len(results), pc, fc, tuple(results)
    )


def _jrow(r: PolicyTestCaseResult) -> dict[str, JsonValue]:
    vals = (r.id, r.surface, r.passed, r.actual_verdict, r.actual_reason_code, r.failures)
    return dict(zip(_RKS, vals, strict=True))


def format_test_report_json(rep: PolicyTestReport) -> dict[str, JsonValue]:
    """Convert a PolicyTestReport to canonical JSON-serializable payload (Spec §5.3)."""
    res = tuple(_jrow(r) for r in rep.results)
    vs = (rep.passed, rep.policy_path, rep.cases_path, rep.total, rep.passed_count)
    return dict(zip(_JKS, (*vs, rep.failed_count, cast(JsonValue, res)), strict=True))


def format_test_report_human(rep: PolicyTestReport) -> tuple[str, ...]:
    """Format a PolicyTestReport as concise human-readable lines."""
    lines: list[str] = []
    for r in rep.results:
        st = "PASS" if r.passed else "FAIL"
        lines.append(
            f"[{st}] {r.id} ({r.surface}): verdict={r.actual_verdict} reason={r.actual_reason_code}"
        )
        lines.extend(f"  - {f}" for f in r.failures)
    sm, p, f = ("PASS" if rep.passed else "FAIL"), rep.passed_count, rep.failed_count
    tail = f"{sm}: {p}/{rep.total} passed, {f} failed"
    return (*lines, f"{tail} (policy={rep.policy_path}, cases={rep.cases_path})")
