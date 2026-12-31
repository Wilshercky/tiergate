"""Strict fail-closed declarative Policy Document loader (ADR-0007, schema_version: 1)."""

from __future__ import annotations

import importlib
import inspect
import json
import math
import types
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Annotated, Any, Literal, Union, cast, get_args, get_origin, get_type_hints
from weakref import WeakKeyDictionary

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, TypeAdapter, create_model

from tiergate.guard import surfaces as sf
from tiergate.models import PolicyGateVerdict
from tiergate.policies.models import ToolPolicy, ToolPolicyPredicate, ToolRule

MAX_POLICY_DOC_BYTES, MAX_POLICY_DOC_DEPTH, MAX_REGEX_LENGTH = 256 * 1024, 16, sf.MAX_REGEX_LENGTH
is_clean_str, req = sf.is_clean_str, sf.req
type _PType = tuple[sf.FieldKind, sf.ScalarKind | tuple[object, ...] | None, bool]
type _Fn = Sequence[object] | None
type _Pr = Mapping[str, ToolPolicyPredicate] | None
type _Fmt = Literal["json", "yaml"]
type _PB = sf.PolicyBundle
type _TP = ToolPolicy
_UNSET, _SMAP, _exact, _scalar = sf.UNSET, sf.SCALAR_MAP, sf.exact_type, sf.coerce_scalar
_TNAME: dict[type[Any], sf.ScalarKind] = {v: k for k, v in _SMAP.items()}
_SUFF: dict[str, _Fmt] = {".json": "json", ".yaml": "yaml", ".yml": "yaml"}
_CFG = ConfigDict(frozen=True, extra="forbid", regex_engine="python-re")
_RK1 = "args_model verdict target_arg_keys allow_untrusted_arg_keys"
_RK = (*_RK1.split(), "unverified_text_arg_keys", "predicate")
_OMITTABLE_FIELDS: WeakKeyDictionary[type[BaseModel], frozenset[str]] = WeakKeyDictionary()
_OPT_DV = partial(sf.opt_val, sf.DV)
_OPT_SHA = partial(sf.opt_val, sf.check_sha256)


def get_omittable_fields(model: type[BaseModel]) -> frozenset[str]:
    return _OMITTABLE_FIELDS.get(model, frozenset())


def _load_yaml_module() -> Any:
    try:
        return importlib.import_module("yaml")
    except ImportError as exc:
        raise ImportError("YAML Policy Document requires tiergate[yaml]") from exc


def _in_lit(allowed: tuple[object, ...], v: object) -> object:
    req(any(type(v) is type(m) and v == m for m in allowed), f"Value {v!r} not in enum")
    return v


class _RuleSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    verdict: Annotated[Literal["allow", "require_approval", "deny"], BeforeValidator(sf.SV)]
    args: Annotated[dict[str, sf.ArgFieldSpec] | None, BeforeValidator(_OPT_DV)] = None
    target_arg_keys: sf.StrList = Field(default_factory=list)
    allow_untrusted_arg_keys: sf.StrList = Field(default_factory=list)
    unverified_text_arg_keys: sf.StrList = Field(default_factory=list)
    predicate: sf.StrictStr | None = None
    schema_sha256: Annotated[sf.StrictStr | None, BeforeValidator(_OPT_SHA)] = None


class _PolicyDoc(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    schema_version: Annotated[Literal[1], BeforeValidator(sf.IV)]
    rules: Annotated[dict[str, _RuleSpec], BeforeValidator(sf.DV)]
    resources: sf.ResourcePolicy | None = None
    prompts: sf.PromptPolicy | None = None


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

    class _SL(ym.SafeLoader):
        def compose_node(self, parent: Any, index: Any) -> Any:
            a = getattr(self.peek_event(), "anchor", None)
            req(not self.check_event(ym.AliasEvent) and a is None, "YAML anchors forbidden")
            return ym.SafeLoader.compose_node(self, parent, index)

        def construct_mapping(self, node: Any, deep: bool = False) -> dict[str, Any]:
            req(isinstance(node, ym.MappingNode), "Expected YAML mapping")
            out: dict[str, Any] = {}
            for kn, vn in node.value:
                req(kn.tag != "tag:yaml.org,2002:merge", "YAML merge keys forbidden")
                k = _exact(str, self.construct_object(kn, deep=True))
                req(k not in out, f"Duplicate YAML key: {k!r}")
                out[k] = self.construct_object(vn, deep=True)
            return out

    ld = _SL(text)
    try:
        return cast(dict[str, Any], _exact(dict, ld.get_single_data()))
    except (ym.YAMLError, RecursionError) as exc:
        raise ValueError(f"Invalid YAML Policy Document: {exc}") from exc
    finally:
        ld.dispose()


def _check_depth(obj: Any, depth: int = 0) -> None:
    if isinstance(obj, (dict, list, tuple)):
        req(depth < MAX_POLICY_DOC_DEPTH, f"Exceeds max depth ({MAX_POLICY_DOC_DEPTH})")
        for v in cast(Any, obj).values() if isinstance(obj, dict) else cast(Any, obj):
            _check_depth(v, depth + 1)


def _check_name(name: object, *, is_field: bool = False) -> str:
    s = _exact(str, name)
    if is_field:
        req(is_clean_str(s), f"Invalid name: {s!r}")
        req(not s.startswith("_") and s not in sf.RESERVED_FIELDS, f"Reserved: {s}")
    else:
        req(s != "<lambda>" and not sf.bad_name(s), f"Invalid declared tool name: {s!r}")
    return s


def _exact_eq(a: object, b: object) -> bool:
    if type(a) is not type(b):
        return False
    if type(a) is list:
        la, lb = cast(list[object], a), cast(list[object], b)
        return len(la) == len(lb) and all(_exact_eq(x, y) for x, y in zip(la, lb, strict=True))
    return (type(a) is not float or math.isfinite(a)) and bool(a == b)


def _val_enum(ms: Sequence[object], exp: Any, lbl: str) -> tuple[sf.ScalarKind, tuple[Any]]:
    req(exp != "list" and bool(ms), f"Field {lbl} enum must be non-empty scalar list")
    ft, seen = cast(type[Any], type(ms[0])), set[tuple[type[Any], object]]()
    ok_t = (int, float) if exp == "float" else (ft if exp is None else _SMAP[cast(Any, exp)],)
    for m in ms:
        mt = cast(type[Any], type(m))
        ok = mt in _TNAME and (mt is not float or math.isfinite(cast(float, m)))
        req(ok and mt in ok_t and (mt, m) not in seen, f"Invalid enum {m!r} on {lbl}")
        seen.add((mt, m))
    return (_TNAME[ft] if exp is None else cast(sf.ScalarKind, exp)), cast(tuple[Any], tuple(ms))


def _compile_ann(pt: _PType, kw: dict[str, Any], *, omittable: bool = False) -> Any:
    kind, sub, nullable = pt
    if kind == "list" and isinstance(sub, str):
        vfn, base = partial(sf.list_of, partial(_scalar, sub)), cast(Any, list[_SMAP[sub]])
    else:
        sk = cast(sf.ScalarKind, kind)
        vfn = partial(_in_lit, sub) if isinstance(sub, tuple) else partial(_scalar, sk)
        base = cast(Any, _SMAP[sk])
    inner: Any = Annotated[base, Field(**kw)] if kw else base
    vf = partial(sf.opt_val, vfn) if nullable else vfn
    return Annotated[inner | None if (nullable or omittable) else inner, BeforeValidator(vf)]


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


def _compile_inline(tool: str, fname: str, s: sf.ArgFieldSpec) -> tuple[_PType, Any, object, bool]:
    lbl = f"{tool}.{fname}"
    req(s.type is not None or s.enum is not None, f"Field {lbl} needs 'type' or 'enum'")
    eff, ev = _val_enum(s.enum, s.type, lbl) if s.enum is not None else (cast(Any, s.type), None)
    req((eff == "list") == (s.items is not None), f"Field {lbl} 'items' is required iff list")
    kw: dict[str, Any] = {}
    if s.min_length is not None or s.max_length is not None or s.pattern is not None:
        req(eff == "str", f"String bounds forbidden on {lbl}")
        kw.update(_len_kw(s.min_length, s.max_length, lbl))
        if s.pattern is not None:
            kw["pattern"] = sf.check_regex(s.pattern, lbl)
    if nb := [(k, getattr(s, k)) for k in ("ge", "le", "gt", "lt") if getattr(s, k) is not None]:
        req(eff in ("int", "float"), f"Numeric bounds forbidden on {lbl}")
        b = {k: _scalar(eff, v) for k, v in nb}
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
    if not s.required and s.default is _UNSET and not s.nullable:
        return pt, _compile_ann(pt, kw, omittable=True), None, True
    ann = _compile_ann(pt, kw)
    dv = _UNSET if s.required else (None if s.default is _UNSET else s.default)
    req(not s.required or s.default is _UNSET, f"Field {lbl} forbids default when required=true")
    return pt, ann, _val_default(ann, dv, lbl), False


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


def _compile_bundle(raw: dict[str, Any], functions: Any, predicates: Any) -> sf.PolicyBundle:
    _check_depth(raw)
    doc = _PolicyDoc.model_validate(raw)
    req(doc.rules, "Policy Document 'rules' must not be empty")
    funcs: dict[str, Callable[..., object]] = {}
    ok_fn = functions is None or isinstance(functions, Sequence)
    req(ok_fn and not isinstance(functions, (str, bytes)), "bad functions")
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
        defs, omittable = dict[str, Any](), set[str]()
        if rspec.args is None:
            req(cp is not None, f"Rule {tool!r} requires inline 'args' or matching callable")
            for pn, (pt, dv) in (cp or {}).items():
                v = _val_default(ann := _compile_ann(pt, {}), dv, f"{tool}.{pn}")
                defs[pn] = (ann, ... if v is _UNSET else v)
        else:
            req(cp is None or set(rspec.args) == set(cp), f"Parameter name drift on {tool!r}")
            for fname, fspec in rspec.args.items():
                _check_name(fname, is_field=True)
                pt, ann, dv, is_om = _compile_inline(tool, fname, fspec)
                if is_om:
                    omittable.add(fname)
                if cp is not None:
                    cpt, cdv = cp[fname]
                    ok_s = not is_om and (dv is _UNSET) == (cdv is _UNSET) and _compatible(pt, cpt)
                    req(ok_s, f"Signature drift on {tool}.{fname}")
                    req(dv is _UNSET or _exact_eq(dv, cdv), f"Default drift on {tool}.{fname}")
                defs[fname] = (ann, ... if dv is _UNSET else dv)
        try:
            model = create_model(f"_{tool}_Args", __config__=_CFG, **defs)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Cannot build args model for {tool!r}: {exc}") from exc
        req(set(model.model_fields) == set(defs), f"Model fields drifted for {tool!r}")
        if omittable:
            _OMITTABLE_FIELDS[model] = frozenset(omittable)
        req(rspec.predicate is None or rspec.predicate in pmap, "Unknown predicate")
        pred = pmap[rspec.predicate] if rspec.predicate else None
        ut = [_check_name(k, is_field=True) for k in rspec.unverified_text_arg_keys]
        req(len(utk := frozenset(ut)) == len(ut), f"Duplicate unverified_text_arg_keys on {tool!r}")
        rk, uk = frozenset(rspec.target_arg_keys), frozenset(rspec.allow_untrusted_arg_keys)
        rv = (model, PolicyGateVerdict(rspec.verdict), rk, uk, utk, pred)
        rules[tool] = ToolRule.model_validate(dict(zip(_RK, rv, strict=True)))
    tp, r, p = ToolPolicy(rules=rules), doc.resources, doc.prompts
    hs = {t: rs.schema_sha256 for t, rs in doc.rules.items() if rs.schema_sha256 is not None}
    return sf.PolicyBundle(tools=tp, resources=r, prompts=p, tool_schema_hashes=hs)


def loads_policy_bundle(
    content: str | bytes, *, format: _Fmt = "json", functions: _Fn = None, predicates: _Pr = None
) -> _PB:
    """Parse and compile a schema_version: 1 Policy Document into a PolicyBundle."""
    req(format in ("json", "yaml"), f"Unsupported format: {format!r}")
    req(isinstance(rc := cast(object, content), (bytes, str)), "Content must be str or bytes")
    try:
        raw = rc if isinstance(rc, bytes) else cast(str, rc).encode("utf-8")
        req(len(raw) <= MAX_POLICY_DOC_BYTES, f"Exceeds 256 KiB ({MAX_POLICY_DOC_BYTES} bytes)")
        return _compile_bundle(_parse_raw(raw.decode("utf-8"), format), functions, predicates)
    except UnicodeError as exc:
        raise ValueError(f"Invalid UTF-8 Policy Document: {exc}") from exc


def load_policy_bundle(path: Path | str, *, functions: _Fn = None, predicates: _Pr = None) -> _PB:
    """Load and compile a schema_version: 1 Policy Document file into a PolicyBundle."""
    req(isinstance(cast(object, path), (Path, str)), "Path must be Path or str")
    p = Path(path)
    req((fmt := _SUFF.get(p.suffix.lower())) is not None, f"Unsupported suffix: {p.suffix!r}")
    with p.open("rb") as fh:
        raw = fh.read(MAX_POLICY_DOC_BYTES + 1)
    f = cast(_Fmt, fmt)
    return loads_policy_bundle(raw, format=f, functions=functions, predicates=predicates)


def loads_tool_policy(
    content: str | bytes, *, format: _Fmt = "json", functions: _Fn = None, predicates: _Pr = None
) -> _TP:
    """Parse and compile a schema_version: 1 JSON or YAML Policy Document into a ToolPolicy."""
    b = loads_policy_bundle(content, format=format, functions=functions, predicates=predicates)
    return b.tools


def load_tool_policy(path: Path | str, *, functions: _Fn = None, predicates: _Pr = None) -> _TP:
    """Load and compile a schema_version: 1 Policy Document file (.json, .yaml, .yml)."""
    return load_policy_bundle(path, functions=functions, predicates=predicates).tools
