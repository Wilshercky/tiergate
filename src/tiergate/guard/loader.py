"""Strict fail-closed declarative Policy Document loader (ADR-0007, schema_version: 1)."""

from __future__ import annotations

import importlib
import inspect
import json
import math
import re
import types
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Annotated, Any, Literal, Union, cast, get_args, get_origin, get_type_hints

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, TypeAdapter, create_model

from tiergate.models import PolicyGateVerdict
from tiergate.policies.models import ToolPolicy, ToolPolicyPredicate, ToolRule

MAX_POLICY_DOC_BYTES, MAX_POLICY_DOC_DEPTH, MAX_REGEX_LENGTH = 256 * 1024, 16, 256
type _Scalar = Literal["str", "int", "float", "bool"]
type _FType = Literal["str", "int", "float", "bool", "list"]
type _PType = tuple[_FType, _Scalar | tuple[object, ...] | None, bool]
_UNSET, _WILDCARDS = object(), frozenset("*?[]")
_SMAP: dict[_Scalar, type[Any]] = {"str": str, "int": int, "float": float, "bool": bool}
_TNAME: dict[type[Any], _Scalar] = {v: k for k, v in _SMAP.items()}
_SUFF: dict[str, Literal["json", "yaml"]] = {".json": "json", ".yaml": "yaml", ".yml": "yaml"}
_CFG = ConfigDict(frozen=True, extra="forbid", regex_engine="python-re")
_RK = (
    "args_model",
    "verdict",
    "target_arg_keys",
    "allow_untrusted_arg_keys",
    "unverified_text_arg_keys",
    "predicate",
)


def _load_yaml_module() -> Any:
    try:
        return importlib.import_module("yaml")
    except ImportError as exc:
        raise ImportError("YAML Policy Document requires tiergate[yaml]") from exc


def req(cond: object, msg: str, exc: type[Exception] = ValueError) -> None:
    if not cond:
        raise exc(msg)


def is_clean_str(v: object) -> bool:
    if not isinstance(v, str) or not v or v != v.strip():
        return False
    return all(unicodedata.category(c)[0] != "C" for c in v)


def _exact(t: type[Any], v: object) -> Any:
    req(type(v) is t, f"Expected {t.__name__}, got {type(v).__name__}")
    return v


def _scalar(kind: _Scalar, v: object) -> Any:
    if kind != "float":
        return _exact(_SMAP[kind], v)
    req(type(v) in (int, float) and math.isfinite(cast(int | float, v)), f"Bad float: {v!r}")
    return float(cast(int | float, v))


def _list_of(item_fn: Callable[[object], Any], v: object) -> list[Any]:
    return [item_fn(x) for x in cast(list[object], _exact(list, v))]


def _in_lit(allowed: tuple[object, ...], v: object) -> object:
    req(any(type(v) is type(m) and v == m for m in allowed), f"Value {v!r} not in enum")
    return v


def _opt(fn: Callable[[object], Any], v: object) -> Any:
    return None if v is None else fn(v)


_SV, _IV, _DV = partial(_scalar, "str"), partial(_scalar, "int"), partial(_exact, dict)
_Str = Annotated[str, BeforeValidator(_SV)]
_Bool = Annotated[bool, BeforeValidator(partial(_scalar, "bool"))]
_NonNeg = Annotated[int, BeforeValidator(_IV), Field(ge=0)]
_StrList = Annotated[list[str], BeforeValidator(partial(_list_of, _SV))]


class _ArgFieldSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    type: Annotated[_FType, BeforeValidator(_SV)] | None = None
    items: Annotated[_Scalar, BeforeValidator(_SV)] | None = None
    required: _Bool = True
    nullable: _Bool = False
    default: Any = _UNSET
    enum: Annotated[list[Any] | None, BeforeValidator(partial(_opt, partial(_exact, list)))] = None
    min_length: _NonNeg | None = None
    max_length: _NonNeg | None = None
    pattern: _Str | None = None
    ge: Any = None
    le: Any = None
    gt: Any = None
    lt: Any = None
    min_items: _NonNeg | None = None
    max_items: _NonNeg | None = None


class _RuleSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    verdict: Annotated[Literal["allow", "require_approval", "deny"], BeforeValidator(_SV)]
    args: Annotated[dict[str, _ArgFieldSpec] | None, BeforeValidator(partial(_opt, _DV))] = None
    target_arg_keys: _StrList = Field(default_factory=list)
    allow_untrusted_arg_keys: _StrList = Field(default_factory=list)
    unverified_text_arg_keys: _StrList = Field(default_factory=list)
    predicate: _Str | None = None


class _PolicyDoc(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    schema_version: Annotated[Literal[1], BeforeValidator(_IV)]
    rules: Annotated[dict[str, _RuleSpec], BeforeValidator(_DV)]


def _parse_raw(text: str, fmt: Literal["json", "yaml"]) -> dict[str, Any]:
    if fmt == "json":

        def _pairs(ps: list[tuple[str, Any]]) -> dict[str, Any]:
            req(len(out := dict(ps)) == len(ps), "Duplicate JSON key in Policy Document")
            return out

        bad_c: Callable[[str], Any] = lambda t: req(False, f"Non-finite JSON: {t}")  # noqa: E731
        try:
            data: object = json.loads(text, object_pairs_hook=_pairs, parse_constant=bad_c)
        except (json.JSONDecodeError, RecursionError) as exc:
            raise ValueError(f"Invalid JSON Policy Document: {exc}") from exc
        return cast(dict[str, Any], _exact(dict, data))
    ym = _load_yaml_module()

    class _StrictLoader(ym.SafeLoader):
        def compose_node(self, parent: Any, index: Any) -> Any:
            has_a = getattr(self.peek_event(), "anchor", None) is not None
            req(not self.check_event(ym.AliasEvent) and not has_a, "YAML anchors forbidden")
            return ym.SafeLoader.compose_node(self, parent, index)

        def construct_mapping(self, node: Any, deep: bool = False) -> dict[str, Any]:
            req(isinstance(node, ym.MappingNode), "Expected YAML mapping")
            out: dict[str, Any] = {}
            for kn, vn in node.value:
                req(kn.tag != "tag:yaml.org,2002:merge", "YAML merge keys forbidden")
                k = cast(str, _exact(str, self.construct_object(kn, deep=True)))
                req(k not in out, f"Duplicate YAML key: {k!r}")
                out[k] = self.construct_object(vn, deep=True)
            return out

    loader = _StrictLoader(text)
    try:
        return cast(dict[str, Any], _exact(dict, loader.get_single_data()))
    except (ym.YAMLError, RecursionError) as exc:
        raise ValueError(f"Invalid YAML Policy Document: {exc}") from exc
    finally:
        loader.dispose()


def _check_depth(obj: Any, depth: int = 0) -> None:
    if isinstance(obj, (dict, list, tuple)):
        req(depth < MAX_POLICY_DOC_DEPTH, f"Exceeds max depth ({MAX_POLICY_DOC_DEPTH})")
        for v in cast(Any, obj).values() if isinstance(obj, dict) else cast(Any, obj):
            _check_depth(v, depth + 1)


def _check_name(name: object, *, is_field: bool = False) -> str:
    s = cast(str, _exact(str, name))
    req(is_clean_str(s), f"Invalid name: {s!r}")
    if is_field:
        req(not s.startswith("_") and s not in {"model_config", "tool_context"}, f"Reserved: {s}")
        return s
    bad = s == "<lambda>" or any(c.isspace() or c in _WILDCARDS for c in s)
    req(not bad, f"Invalid declared tool name: {s!r}")
    return s


def _exact_eq(a: object, b: object) -> bool:
    if type(a) is not type(b):
        return False
    if type(a) is list:
        la, lb = cast(list[object], a), cast(list[object], b)
        return len(la) == len(lb) and all(_exact_eq(x, y) for x, y in zip(la, lb, strict=True))
    return (type(a) is not float or math.isfinite(a)) and bool(a == b)


def _val_enum(ms: Sequence[object], exp: _FType | None, lbl: str) -> tuple[_Scalar, tuple[Any]]:
    req(exp != "list" and bool(ms), f"Field {lbl} enum must be non-empty scalar list")
    ft, seen = cast(type[Any], type(ms[0])), set[tuple[type[Any], object]]()
    ok_t = (int, float) if exp == "float" else (ft if exp is None else _SMAP[cast(_Scalar, exp)],)
    for m in ms:
        mt = cast(type[Any], type(m))
        ok = mt in _TNAME and (mt is not float or math.isfinite(cast(float, m)))
        req(ok and mt in ok_t and (mt, m) not in seen, f"Invalid enum {m!r} on {lbl}")
        seen.add((mt, m))
    return (_TNAME[ft] if exp is None else cast(_Scalar, exp)), cast(tuple[Any], tuple(ms))


def _compile_ann(pt: _PType, kw: dict[str, Any]) -> Any:
    kind, sub, nullable = pt
    if kind == "list" and isinstance(sub, str):
        vfn, base = partial(_list_of, partial(_scalar, sub)), cast(Any, list[_SMAP[sub]])
    else:
        sk = cast(_Scalar, kind)
        vfn = partial(_in_lit, sub) if isinstance(sub, tuple) else partial(_scalar, sk)
        base = cast(Any, _SMAP[sk])
    inner: Any = Annotated[base, Field(**kw)] if kw else base
    vf = partial(_opt, vfn) if nullable else vfn
    return Annotated[inner | None if nullable else inner, BeforeValidator(vf)]


def _val_default(ann: Any, val: object, lbl: str) -> object:
    if val is not _UNSET:
        try:
            TypeAdapter(ann, config=ConfigDict(regex_engine="python-re")).validate_python(val)
        except Exception as exc:
            raise ValueError(f"Invalid default for {lbl}: {exc}") from exc
    return val


def _len_kw(lo: int | None, hi: int | None, lbl: str) -> dict[str, int]:
    req(lo is None or hi is None or lo <= hi, f"Inverted length/item bounds on {lbl}")
    return {k: v for k, v in (("min_length", lo), ("max_length", hi)) if v is not None}


def _compile_inline(tool: str, fname: str, s: _ArgFieldSpec) -> tuple[_PType, Any, object]:
    lbl = f"{tool}.{fname}"
    req(s.type is not None or s.enum is not None, f"Field {lbl} needs 'type' or 'enum'")
    eff, ev = _val_enum(s.enum, s.type, lbl) if s.enum is not None else (cast(_FType, s.type), None)
    req((eff == "list") == (s.items is not None), f"Field {lbl} 'items' is required iff list")
    kw: dict[str, Any] = {}
    if s.min_length is not None or s.max_length is not None or s.pattern is not None:
        req(eff == "str", f"String bounds forbidden on {lbl}")
        kw.update(_len_kw(s.min_length, s.max_length, lbl))
        if s.pattern is not None:
            req(1 <= len(s.pattern) <= MAX_REGEX_LENGTH, f"Pattern length > {MAX_REGEX_LENGTH}")
            try:
                re.compile(s.pattern)
            except re.error as exc:
                raise ValueError(f"Invalid regex on {lbl}: {exc}") from exc
            kw["pattern"] = s.pattern
    if nb := [(k, getattr(s, k)) for k in ("ge", "le", "gt", "lt") if getattr(s, k) is not None]:
        req(eff in ("int", "float"), f"Numeric bounds forbidden on {lbl}")
        b = {k: _scalar(cast(_Scalar, eff), v) for k, v in nb}
        a = max(((b[k], k == "gt") for k in ("ge", "gt") if k in b), default=None)
        z = min(((b[k], k == "le") for k in ("le", "lt") if k in b), default=None)
        if a and z:
            req(a[0] < z[0] or (not a[1] and z[1] and a[0] == z[0]), "Inverted numeric bounds")
            req(eff != "int" or int(a[0]) + a[1] < int(z[0]) + z[1], "Empty integer interval")
        kw.update(b)
    if s.min_items is not None or s.max_items is not None:
        req(eff == "list", f"List bounds forbidden on {lbl}")
        kw.update(_len_kw(s.min_items, s.max_items, lbl))
    pt: _PType = (eff, ev if ev is not None else s.items, s.nullable)
    ann = _compile_ann(pt, kw)
    dv = _UNSET if s.required else (None if s.default is _UNSET else s.default)
    req(not s.required or s.default is _UNSET, f"Field {lbl} forbids default when required=true")
    req(s.required or s.default is not _UNSET or s.nullable, f"Optional {lbl} needs nullable=true")
    return pt, ann, _val_default(ann, dv, lbl)


def _parse_ann(ann: Any, lbl: str) -> _PType:
    origin, args = get_origin(ann), get_args(ann)
    if origin in (types.UnionType, Union):
        nn = [a for a in args if a is not type(None)]
        req(len(args) == 2 and len(nn) == 1, f"Unsupported union on {lbl}: {ann!r}")
        ik, isub, inull = _parse_ann(nn[0], lbl)
        req(not inull, f"Nested nullable union on {lbl}")
        return (ik, isub, True)
    if ann in _TNAME:
        return (_TNAME[ann], None, False)
    if origin is list and len(args) == 1 and args[0] in _TNAME:
        return ("list", _TNAME[args[0]], False)
    req(origin is Literal, f"Unsupported annotation on {lbl}: {ann!r}")
    return (*_val_enum(args, None, lbl), False)


def _inspect_callable(tool: str, fn: Callable[..., object]) -> dict[str, tuple[_PType, object]]:
    empty = inspect.Parameter.empty
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Cannot inspect {tool!r}: {exc}") from exc
    params: list[inspect.Parameter] = []
    for p in sig.parameters.values():
        req(p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD), f"Forbids *args/**kwargs ({p.name})")
        if p.name != "tool_context":
            _check_name(p.name, is_field=True)
            req(p.annotation is not empty, f"{tool}.{p.name} must be annotated")
            params.append(p)
    u: object = inspect.unwrap(fn)
    t: object = getattr(u, "__func__", u if inspect.isfunction(u) else type(u).__call__)
    gns = cast(dict[str, Any], g) if isinstance(g := getattr(t, "__globals__", None), dict) else {}
    ns = types.SimpleNamespace(__annotations__={p.name: p.annotation for p in params})
    try:
        hints = get_type_hints(ns, globalns=gns, include_extras=True)
    except Exception as exc:
        raise ValueError(f"Cannot resolve hints for {tool!r}: {exc}") from exc
    d = {p.name: _UNSET if p.default is empty else p.default for p in params}
    return {k: (_parse_ann(hints[k], f"{tool}.{k}"), v) for k, v in d.items()}


def _compatible(il: _PType, fn: _PType) -> bool:
    if il[0] != fn[0] or il[2] != fn[2] or (il[0] == "list" and il[1] != fn[1]):
        return False
    if not isinstance(fn[1], tuple):
        return True
    s_il = {(type(x), x) for x in il[1]} if isinstance(il[1], tuple) else None
    return s_il == {(type(x), x) for x in fn[1]}


def _compile_doc(raw: dict[str, Any], functions: Any, predicates: Any) -> ToolPolicy:
    _check_depth(raw)
    doc = _PolicyDoc.model_validate(raw)
    req(doc.rules, "Policy Document 'rules' must not be empty")
    funcs: dict[str, Callable[..., object]] = {}
    req(not isinstance(functions, (str, bytes)), "bad functions")
    req(functions is None or isinstance(functions, Sequence), "bad functions")
    for entry in cast(Sequence[object], () if functions is None else functions):
        req(not isinstance(entry, partial), "Function entry must not be functools.partial")
        fn = cast(object, getattr(entry, "func", entry))
        req(callable(fn) and not inspect.isclass(fn), f"Expected callable, got {type(fn)}")
        n = getattr(entry, "name", None) if hasattr(entry, "func") else None
        name = _check_name(n if isinstance(n, str) and n.strip() else getattr(fn, "__name__", None))
        req(name not in funcs, f"Duplicate function {name!r}")
        req(name in doc.rules, f"Function {name!r} missing from rules")
        funcs[name] = cast(Callable[..., object], fn)
    req(predicates is None or isinstance(predicates, Mapping), "bad predicates")
    pmap = cast(Mapping[str, ToolPolicyPredicate], {} if predicates is None else predicates)
    rules: dict[str, ToolRule] = {}
    for tool, rspec in doc.rules.items():
        _check_name(tool)
        cp = _inspect_callable(tool, funcs[tool]) if tool in funcs else None
        defs: dict[str, Any] = {}
        if rspec.args is None:
            req(cp is not None, f"Rule {tool!r} requires inline 'args' or matching callable")
            for pn, (pt, dv) in (cp or {}).items():
                ann = _compile_ann(pt, {})
                v = _val_default(ann, dv, f"{tool}.{pn}")
                defs[pn] = (ann, ... if v is _UNSET else v)
        else:
            req(cp is None or set(rspec.args) == set(cp), f"Parameter name drift on {tool!r}")
            for fname, fspec in rspec.args.items():
                _check_name(fname, is_field=True)
                pt, ann, dv = _compile_inline(tool, fname, fspec)
                if cp is not None:
                    cpt, cdv = cp[fname]
                    ok_s = (dv is _UNSET) == (cdv is _UNSET) and _compatible(pt, cpt)
                    req(ok_s, f"Signature drift on {tool}.{fname}")
                    req(dv is _UNSET or _exact_eq(dv, cdv), f"Default drift on {tool}.{fname}")
                defs[fname] = (ann, ... if dv is _UNSET else dv)
        try:
            model = create_model(f"_{tool}_Args", __config__=_CFG, **defs)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Cannot build args model for {tool!r}: {exc}") from exc
        req(set(model.model_fields) == set(defs), f"Model fields drifted for {tool!r}")
        req(rspec.predicate is None or rspec.predicate in pmap, "Unknown predicate")
        pred = pmap[rspec.predicate] if rspec.predicate else None
        ut_list = [_check_name(k, is_field=True) for k in rspec.unverified_text_arg_keys]
        utk = frozenset(ut_list)
        req(len(utk) == len(ut_list), f"Duplicate unverified_text_arg_keys on {tool!r}")
        rk, uk = frozenset(rspec.target_arg_keys), frozenset(rspec.allow_untrusted_arg_keys)
        rv = (model, PolicyGateVerdict(rspec.verdict), rk, uk, utk, pred)
        rules[tool] = ToolRule.model_validate(dict(zip(_RK, rv, strict=True)))
    return ToolPolicy(rules=rules)


def loads_tool_policy(
    content: str | bytes,
    *,
    format: Literal["json", "yaml"] = "json",
    functions: Sequence[object] | None = None,
    predicates: Mapping[str, ToolPolicyPredicate] | None = None,
) -> ToolPolicy:
    """Parse and compile a schema_version: 1 JSON or YAML Policy Document into a ToolPolicy."""
    req(format in ("json", "yaml"), f"Unsupported format: {format!r}")
    req(isinstance(rc := cast(object, content), (bytes, str)), "Content must be str or bytes")
    try:
        raw = rc if isinstance(rc, bytes) else cast(str, rc).encode("utf-8")
        req(len(raw) <= MAX_POLICY_DOC_BYTES, f"Exceeds 256 KiB ({MAX_POLICY_DOC_BYTES} bytes)")
        return _compile_doc(_parse_raw(raw.decode("utf-8"), format), functions, predicates)
    except UnicodeError as exc:
        raise ValueError(f"Invalid UTF-8 Policy Document: {exc}") from exc


def load_tool_policy(
    path: Path | str,
    *,
    functions: Sequence[object] | None = None,
    predicates: Mapping[str, ToolPolicyPredicate] | None = None,
) -> ToolPolicy:
    """Load and compile a schema_version: 1 Policy Document file (.json, .yaml, .yml)."""
    req(isinstance(cast(object, path), (Path, str)), "Path must be Path or str")
    p = Path(path)
    req((fmt := _SUFF.get(p.suffix.lower())) is not None, f"Unsupported suffix: {p.suffix!r}")
    with p.open("rb") as fh:
        raw = fh.read(MAX_POLICY_DOC_BYTES + 1)
    return loads_tool_policy(raw, format=cast(Any, fmt), functions=functions, predicates=predicates)
