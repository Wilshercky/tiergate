"""Pure SDK-free MCP resource and prompt policy models and evaluators (ADR-0009)."""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Callable, Mapping
from functools import partial
from types import MappingProxyType
from typing import Annotated, Any, Literal, cast
from urllib.parse import urlsplit

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

from tiergate.context.guard import quarantine_tool_output
from tiergate.context.models import ExternalToolOutput
from tiergate.models import PolicyReasonCode
from tiergate.policies.models import ToolPolicy

MAX_REGEX_LENGTH, UNSET, WILDCARDS = 256, object(), frozenset("*?[]")
type ScalarKind = Literal["str", "int", "float", "bool"]
type FieldKind = Literal["str", "int", "float", "bool", "list"]
type _Sf = Literal["resource", "prompt"]
SCALAR_MAP: dict[ScalarKind, type[Any]] = {"str": str, "int": int, "float": float, "bool": bool}
_SCH_RE, _RAW_SCH = re.compile(r"^[a-z][a-z0-9+.-]*$"), re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*$")
_SHA256_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_PORTS = MappingProxyType({"http": 80, "https": 443, "ws": 80, "wss": 443, "ftp": 21, "ssh": 22})
_RC, _NON_STR = PolicyReasonCode, ("items", "ge", "le", "gt", "lt", "min_items", "max_items")
RESERVED_FIELDS = frozenset({"model_config", "tool_context"})
_cat, _W = unicodedata.category, WILDCARDS


def req(cond: object, msg: str, exc: type[Exception] = ValueError) -> None:
    if not cond:
        raise exc(msg)


def is_clean_str(v: object) -> bool:
    return isinstance(v, str) and bool(v) and v == v.strip() and all(_cat(c)[0] != "C" for c in v)


def bad_name(v: object) -> bool:
    return type(v) is not str or not is_clean_str(v) or any(c.isspace() or c in _W for c in v)


def check_regex(pat: str, lbl: str) -> str:
    req(1 <= len(pat) <= MAX_REGEX_LENGTH, f"Pattern length > {MAX_REGEX_LENGTH}")
    try:
        re.compile(pat)
    except re.error as exc:
        raise ValueError(f"Invalid regex on {lbl}: {exc}") from exc
    return pat


def check_sha256(v: object) -> str:
    req(type(v) is str and _SHA256_RE.fullmatch(v) is not None, "Invalid schema_sha256")
    return cast(str, v)


def exact_type[T](t: type[T], v: object) -> T:
    req(type(v) is t, f"Expected {t.__name__}, got {type(v).__name__}")
    return cast(T, v)


def coerce_scalar(kind: ScalarKind, v: object) -> Any:
    if kind != "float":
        return exact_type(SCALAR_MAP[kind], v)
    req(type(v) in (int, float) and math.isfinite(cast(int | float, v)), f"Bad float: {v!r}")
    return float(cast(int | float, v))


def list_of(fn: Callable[[object], Any], v: object) -> list[Any]:
    return [fn(x) for x in cast(list[object], exact_type(list, v))]


def opt_val(fn: Callable[[object], Any], v: object) -> Any:
    return None if v is None else fn(v)


def _stuple(v: object) -> tuple[str, ...]:
    req(type(v) in (list, tuple), f"Expected str sequence, got {type(v).__name__}")
    return tuple(exact_type(str, x) for x in cast(list[object] | tuple[object, ...], v))


SV, IV, DV = partial(coerce_scalar, "str"), partial(coerce_scalar, "int"), partial(exact_type, dict)
type StrictStr = Annotated[str, BeforeValidator(SV)]
type StrictBool = Annotated[bool, BeforeValidator(partial(coerce_scalar, "bool"))]
type NonNegInt = Annotated[int, BeforeValidator(IV), Field(ge=0)]
type StrList = Annotated[list[str], BeforeValidator(partial(list_of, SV))]
type _ST = Annotated[tuple[str, ...], BeforeValidator(_stuple)]
_OL = Annotated[list[Any] | None, BeforeValidator(partial(opt_val, partial(exact_type, list)))]


class ArgFieldSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    type: Annotated[FieldKind, BeforeValidator(SV)] | None = None
    items: Annotated[ScalarKind, BeforeValidator(SV)] | None = None
    required: StrictBool = True
    nullable: StrictBool = False
    default: Any = UNSET
    enum: _OL = None
    min_length: NonNegInt | None = None
    max_length: NonNegInt | None = None
    pattern: StrictStr | None = None
    ge: Any = None
    le: Any = None
    gt: Any = None
    lt: Any = None
    min_items: NonNegInt | None = None
    max_items: NonNegInt | None = None


def canonicalize_uri(uri: str, *, is_prefix: bool = False) -> tuple[str, str]:
    """Validate and canonicalize a URI or prefix, returning (canonical_uri, scheme)."""
    ok = type(uri) is str and bool(uri) and uri.isascii() and "%" not in uri and "\\" not in uri
    req(ok and not any(c.isspace() or _cat(c)[0] == "C" for c in uri), "Bad URI")
    req(not is_prefix or not any(c in _W or c in "?#" for c in uri), "Invalid URI prefix")
    req((col := uri.find(":")) > 0 and _RAW_SCH.fullmatch(uri[:col]) is not None, "Invalid scheme")
    sch, auth, p, nl = uri[:col].lower(), uri[col + 1 :].startswith("//"), urlsplit(uri), ""
    if auth and p.netloc:
        ui, hp = p.netloc.rsplit("@", 1) if "@" in p.netloc else (None, p.netloc)
        req(not hp.endswith(":"), f"Empty port in {uri!r}")
        port, h = p.port, p.hostname or ""
        pp = "" if port is None or _PORTS.get(sch) == port else f":{port}"
        nl = f"{ui + '@' if ui is not None else ''}{f'[{h}]' if ':' in h else h}{pp}"
    np = "" if p.path in {"", "/"} else p.path.rstrip("/")
    req("//" not in p.path and not any(s in {".", ".."} for s in np.split("/") if s), "Bad path")
    req(not is_prefix or bool(nl) or bool(np), "Prefix needs authority or path")
    q = f"?{p.query}" if "?" in uri.split("#", 1)[0] else ""
    b = (f"{sch}://{nl}{np}" if auth else f"{sch}:{np}") + q
    return (f"{b}#{p.fragment}" if "#" in uri else b), sch


class ResourcePolicy(BaseModel):
    """Frozen fail-closed MCP resource allow/deny policy (schema_version: 1)."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    allowed_schemes: _ST = ("file", "https")
    allow_uris: _ST = ()
    allow_uri_prefixes: _ST = ()
    deny_uris: _ST = ()
    deny_uri_prefixes: _ST = ()
    allow_templates: StrictBool = False
    max_resource_bytes: Annotated[int, BeforeValidator(IV), Field(ge=256, le=10485760)] = 262_144

    @model_validator(mode="after")
    def _validate_entries(self) -> ResourcePolicy:
        ss = self.allowed_schemes
        req(bool(ss) and len(set(ss)) == len(ss) and all(_SCH_RE.fullmatch(s) for s in ss), "Sch")
        for a in ("allow_uris", "deny_uris", "allow_uri_prefixes", "deny_uri_prefixes"):
            ns = [canonicalize_uri(r, is_prefix=a.endswith("prefixes")) for r in getattr(self, a)]
            req(all(s in ss for _, s in ns), f"Undeclared URI scheme in {a}")
            object.__setattr__(self, a, tuple(c for c, _ in ns))
        return self


def _match_str(sp: ArgFieldSpec, v: object) -> bool:
    if type(v) is not str or (sp.enum is not None and v not in sp.enum):
        return False
    lo, hi = sp.min_length, sp.max_length
    ok = (lo is None or len(v) >= lo) and (hi is None or len(v) <= hi)
    return ok and (sp.pattern is None or re.search(sp.pattern, v) is not None)


class PromptRule(BaseModel):
    """Frozen allow/deny rule for one MCP prompt (string-only arguments)."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    verdict: Annotated[Literal["allow", "deny"], BeforeValidator(SV)]
    args: Mapping[str, ArgFieldSpec] | None = None

    @model_validator(mode="after")
    def _validate_args(self) -> PromptRule:
        for fn, sp in (self.args or {}).items():
            ok = is_clean_str(fn) and not fn.startswith("_") and fn not in RESERVED_FIELDS
            ok = ok and sp.type in (None, "str") and not sp.nullable and bool(sp.type or sp.enum)
            req(ok and all(getattr(sp, k) is None for k in _NON_STR), f"Bad prompt arg: {fn!r}")
            ev, lo, hi, dv = sp.enum, sp.min_length, sp.max_length, sp.default
            ok_e = ev is None or (bool(ev) and all(type(x) is str for x in ev))
            req(ok_e and (ev is None or len(set(ev)) == len(ev)), f"Bad enum: {fn!r}")
            req(lo is None or hi is None or lo <= hi, f"Bad len: {fn!r}")
            _ = None if sp.pattern is None else check_regex(sp.pattern, fn)
            req(dv is UNSET or (not sp.required and _match_str(sp, dv)), f"Bad default: {fn!r}")
        if self.args is not None:
            object.__setattr__(self, "args", MappingProxyType(dict(self.args)))
        return self


class PromptPolicy(BaseModel):
    """Frozen closed-world MCP prompt policy."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    rules: Mapping[str, PromptRule]

    @model_validator(mode="after")
    def _freeze_rules(self) -> PromptPolicy:
        req(not any(bad_name(n) for n in self.rules), "Invalid prompt name")
        object.__setattr__(self, "rules", MappingProxyType(dict(self.rules)))
        return self


class PolicyBundle(BaseModel):
    """Frozen additive schema_version: 1 bundle across tools, resources, and prompts."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    tools: ToolPolicy
    resources: ResourcePolicy | None = None
    prompts: PromptPolicy | None = None
    tool_schema_hashes: Mapping[StrictStr, StrictStr] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_hashes(self) -> PolicyBundle:
        h = self.tool_schema_hashes
        for k, v in h.items():
            req(k in self.tools.rules, f"Unknown tool in tool_schema_hashes: {k!r}")
            check_sha256(v)
        object.__setattr__(self, "tool_schema_hashes", MappingProxyType(dict(h)))
        return self


class SurfaceDecision(BaseModel):
    """Frozen evaluation decision for one resource or prompt surface request."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    surface: _Sf
    target: str
    verdict: Literal["allow", "deny"]
    reason_code: PolicyReasonCode
    canonical_uri: str | None = None
    validated_args: Mapping[str, str] | None = None


def _deny(sf: _Sf, t: str, rc: PolicyReasonCode, c: str | None = None) -> SurfaceDecision:
    return SurfaceDecision(surface=sf, target=t, verdict="deny", reason_code=rc, canonical_uri=c)


def _pfx(c: str, ps: tuple[str, ...]) -> bool:
    return any(c == p or c.startswith(f"{p}/") for p in ps)


def _tainted(k: str, v: str) -> bool:
    return quarantine_tool_output(ExternalToolOutput(tool_name=k, output_text=v)).is_tainted


def evaluate_resource(uri: object, policy: ResourcePolicy | None) -> SurfaceDecision:
    """Evaluate a candidate resource URI against a ResourcePolicy fail-closed."""
    t = cast(str, uri) if is_clean_str(uri) else "<invalid>"
    if policy is None:
        return _deny("resource", t, _RC.POLICY_DENIED)
    try:
        c, sch = canonicalize_uri(cast(str, uri), is_prefix=False)
    except ValueError:
        return _deny("resource", t, _RC.SCHEMA_VIOLATION)
    nq = "?" not in cast(str, uri) and "#" not in cast(str, uri)
    ok = sch in policy.allowed_schemes and c not in policy.deny_uris
    ok = ok and not (nq and _pfx(c, policy.deny_uri_prefixes))
    if ok and (c in policy.allow_uris or (nq and _pfx(c, policy.allow_uri_prefixes))):
        alw = partial(SurfaceDecision, surface="resource", verdict="allow")
        return alw(target=c, reason_code=_RC.ALLOWLISTED_READ_ONLY, canonical_uri=c)
    return _deny("resource", c, _RC.POLICY_DENIED, c)


def evaluate_prompt(
    name: object, arguments: Mapping[str, object] | None, policy: PromptPolicy | None
) -> SurfaceDecision:
    """Evaluate a candidate prompt name and arguments against a PromptPolicy fail-closed."""
    t = cast(str, name) if is_clean_str(name) else "<invalid>"
    if policy is None or bad_name(name):
        return _deny("prompt", t, _RC.POLICY_DENIED if policy is None else _RC.SCHEMA_VIOLATION)
    if (rule := policy.rules.get(pn := cast(str, name))) is None or rule.verdict == "deny":
        return _deny("prompt", pn, _RC.POLICY_DENIED)
    try:
        ra = cast(object, arguments)
        req(ra is None or isinstance(ra, Mapping), "bad args")
        raw: Mapping[object, object] = {} if ra is None else cast(Mapping[object, object], ra)
        specs, out = rule.args or {}, dict[str, str]()
        req(all(k in specs for k in raw), "extra arg")
        for fn, sp in specs.items():
            v = raw.get(fn, sp.default)
            req(v is not UNSET or not sp.required, "missing arg")
            if v is not UNSET:
                req(_match_str(sp, v), "bad arg")
                out[fn] = cast(str, v)
        if any(_tainted(k, v) for k, v in sorted(out.items())):
            return _deny("prompt", pn, _RC.PROMPT_INJECTION_DETECTED)
    except ValueError:
        return _deny("prompt", pn, _RC.SCHEMA_VIOLATION)
    alw = partial(SurfaceDecision, surface="prompt", target=pn, verdict="allow")
    return alw(reason_code=_RC.ALLOWLISTED_READ_ONLY, validated_args=MappingProxyType(out))
