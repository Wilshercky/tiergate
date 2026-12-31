"""Offline fail-closed Policy Scaffolder for schema_version: 1 Policy Documents (ADR-0009)."""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import json
import math
import sys
import types
from collections.abc import Mapping, Sequence
from contextlib import AsyncExitStack, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from tiergate.guard import loader as gl
from tiergate.guard.loader import MAX_POLICY_DOC_BYTES, MAX_POLICY_DOC_DEPTH, loads_policy_bundle
from tiergate.guard.surfaces import bad_name, canonicalize_uri, check_regex, req
from tiergate.models import JsonValue, canonical_json_dumps

type ScaffoldVerdict = Literal["deny", "require_approval"]
type PolicyFormat = Literal["json", "yaml"]

_A1 = ("title", "description", "examples", "deprecated", "readOnly", "writeOnly")
_ANNOTATIONS = frozenset((*_A1, "$comment", "$schema", "$id"))
_ROOT_ALLOWED = frozenset(("type", "properties", "required", "additionalProperties")) | _ANNOTATIONS
_P1 = ("type", "items", "enum", "minLength", "maxLength", "pattern", "minimum", "maximum")
_P2 = ("exclusiveMinimum", "exclusiveMaximum", "minItems", "maxItems", "default", "anyOf")
_PROP_ALLOWED = frozenset((*_P1, *_P2)) | _ANNOTATIONS
_ITEM_ALLOWED = frozenset(("type",)) | _ANNOTATIONS
_SCALAR_MAP = {"string": "str", "integer": "int", "number": "float", "boolean": "bool"}
_STR_KEYS = frozenset(("minLength", "maxLength", "pattern"))
_NUM_KEYS = frozenset(("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"))
_LIST_KEYS = frozenset(("items", "minItems", "maxItems"))
_NM = (("minimum", "ge"), ("maximum", "le"), ("exclusiveMinimum", "gt"), ("exclusiveMaximum", "lt"))
_PY_SCALAR: dict[type[Any], str] = {str: "str", int: "int", float: "float", bool: "bool"}
_LIVE_TO, _TEARDOWN_TO, _MAX_PAGES, _METHOD_NOT_FOUND = 15.0, 4.8, 50, -32601


class _Degrade(ValueError):
    """Signal to degrade one tool rule fail-closed to deny."""


@dataclass(frozen=True)
class ScaffoldResult:
    """Scaffolded schema_version: 1 Policy Document and degradation warnings."""

    document: dict[str, Any]
    warnings: tuple[str, ...] = ()


def _exceeds_depth(obj: object, limit: int = MAX_POLICY_DOC_DEPTH, depth: int = 0) -> bool:
    if not isinstance(obj, (dict, list, tuple)):
        return False
    vs = cast(dict[object, object], obj).values() if isinstance(obj, dict) else cast(Any, obj)
    return depth >= limit or any(_exceeds_depth(v, limit, depth + 1) for v in vs)


def _validate_descriptors(descriptors: Sequence[Mapping[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for i, e in enumerate(descriptors):
        req(isinstance(cast(object, e), Mapping), f"Tool descriptor #{i} must be an object")
        rn = e.get("name")
        req(type(rn) is str and rn != "<lambda>" and not bad_name(rn), f"Invalid tool name: {rn!r}")
        req((name := cast(str, rn)) not in out, f"Duplicate tool name {name!r}")
        out[name] = e["inputSchema"] if "inputSchema" in e else e.get("input_schema")
    return out


def _surf_list(raw: object, key: str, field: str) -> list[str]:
    if raw is None:
        return []
    req(type(raw) is list, f"Expected '{key}' list in JSON object")
    out: list[str] = []
    for it in cast(list[object], raw):
        v = (
            it
            if type(it) is str
            else (cast(dict[str, object], it).get(field) if type(it) is dict else None)
        )
        req(type(v) is str, f"Invalid entry in '{key}' list")
        out.append(cast(str, v))
    return out


def load_tools_json(
    path: Path | str, *, include_resources: bool = True, include_prompts: bool = True
) -> tuple[list[dict[str, object]], list[str], list[str]]:
    """Read an offline tools JSON file (tools/list object or raw array) and optional surfaces."""
    src = f"--from-tools-json {path}"
    with Path(path).open("rb") as fh:
        raw = fh.read(MAX_POLICY_DOC_BYTES + 1)
    req(len(raw) <= MAX_POLICY_DOC_BYTES, f"{src} exceeds 256 KiB ({MAX_POLICY_DOC_BYTES} B)")
    try:
        text = raw.decode("utf-8")
    except UnicodeError as exc:
        raise ValueError(f"Invalid UTF-8 in {src}: {exc}") from exc

    def _nd(ps: list[tuple[str, object]]) -> dict[str, object]:
        req(len(o := dict(ps)) == len(ps), f"Duplicate JSON key in {src}")
        return o

    def _bc(tok: str) -> object:
        raise ValueError(f"Non-finite JSON constant in {src}: {tok}")

    try:
        parsed = cast(object, json.loads(text, object_pairs_hook=_nd, parse_constant=_bc))
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(f"Invalid JSON in {src}: {exc}") from exc
    if type(parsed) is dict:
        pm = cast(dict[str, object], parsed)
        req("tools" in pm and type(pm["tools"]) is list, "Expected 'tools' list in JSON object")
        rt = cast(list[object], pm["tools"])
        us = _surf_list(pm.get("resources"), "resources", "uri") if include_resources else []
        ps = _surf_list(pm.get("prompts"), "prompts", "name") if include_prompts else []
    elif type(parsed) is list:
        rt, us, ps = cast(list[object], parsed), [], []
    else:
        raise ValueError("Expected JSON array or {'tools': [...]} object")
    req(all(type(i) is dict for i in rt), "Each tool descriptor must be a JSON object")
    return cast(list[dict[str, object]], rt), us, ps


def _is_null_arm(arm: object) -> bool:
    if type(arm) is not dict:
        return False
    m = cast(dict[str, object], arm)
    return m.get("type") == "null" and set(m) - _ANNOTATIONS == {"type"}


def _unwrap_anyof(schema: dict[str, object]) -> tuple[dict[str, object], bool, bool]:
    if "anyOf" not in schema:
        return schema, False, False
    raw_arms = schema["anyOf"]
    req(type(raw_arms) is list, "unsupported 'anyOf'", _Degrade)
    arms = cast(list[object], raw_arms)
    req(len(arms) == 2, "unsupported 'anyOf' (only 2-arm nullable anyOf is supported)", _Degrade)
    nulls = [a for a in arms if _is_null_arm(a)]
    others = [a for a in arms if not _is_null_arm(a)]
    req(len(nulls) == 1 and len(others) == 1 and type(others[0]) is dict, "bad 'anyOf'", _Degrade)
    arm = cast(dict[str, object], others[0])
    extra = sorted(set(arm) - _PROP_ALLOWED)
    req(not extra, f"unallowlisted keyword {extra[0]!r} in anyOf" if extra else "", _Degrade)
    req("anyOf" not in arm, "nested 'anyOf' is unsupported", _Degrade)
    req("type" in arm or "enum" in arm, "nullable 'anyOf' arm requires 'type' or 'enum'", _Degrade)
    merged = {k: v for k, v in schema.items() if k != "anyOf"}
    req("type" not in merged, "outer 'type' conflicts with nullable 'anyOf'", _Degrade)
    for k, v in arm.items():
        if k not in _ANNOTATIONS:
            req(k not in merged, f"conflicting keyword {k!r} in anyOf", _Degrade)
            merged[k] = v
    return merged, True, ("enum" in arm)


def _extract_jtype(rt: object, nul: bool) -> tuple[str | None, bool]:
    if rt is None or type(rt) is str:
        req(rt is None or rt in _SCALAR_MAP or rt == "array", f"unsupported type {rt!r}", _Degrade)
        return (None if rt is None else str(rt)), nul
    req(type(rt) is list and not nul, "unsupported 'type'", _Degrade)
    ts = cast(list[object], rt)
    req(len(ts) == 2 and all(type(x) is str for x in ts), "unsupported 'type' union", _Degrade)
    sts = cast(list[str], ts)
    req("null" in sts and len(set(sts)) == 2, "unsupported 'type' union", _Degrade)
    nn = next(x for x in sts if x != "null")
    req(nn in _SCALAR_MAP or nn == "array", f"unsupported type {nn!r}", _Degrade)
    return nn, True


def _map_enum(raw_enum: object, jtype: str | None) -> tuple[str, list[object]]:
    req(type(raw_enum) is list and bool(raw_enum) and jtype != "array", "invalid 'enum'", _Degrade)
    vals = cast(list[object], raw_enum)
    ft = cast(type[Any], type(vals[0]))
    req(ft in _PY_SCALAR, "unsupported non-scalar 'enum' value", _Degrade)
    eff = _SCALAR_MAP[jtype] if jtype in _SCALAR_MAP else _PY_SCALAR[ft]
    ok_t: tuple[type[Any], ...] = (
        (int, float) if eff == "float" else (next(k for k, v in _PY_SCALAR.items() if v == eff),)
    )
    seen: set[tuple[type[Any], object]] = set()
    out: list[object] = []
    for item in vals:
        it = cast(type[Any], type(item))
        ok = it in ok_t and (it is not float or math.isfinite(cast(float, item)))
        req(ok and (it, item) not in seen, "invalid or duplicate 'enum' member", _Degrade)
        seen.add((it, item))
        out.append(item)
    return eff, out


def _map_property(raw_prop: object, *, is_required: bool) -> dict[str, Any]:
    req(type(raw_prop) is dict, "property schema must be an object", _Degrade)
    prop = cast(dict[str, object], raw_prop)
    if unknown := sorted(set(prop) - _PROP_ALLOWED):
        raise _Degrade(f"unallowlisted keyword {unknown[0]!r}")
    merged, from_anyof, enum_in_arm = _unwrap_anyof(prop)
    jtype, nullable = _extract_jtype(merged.get("type"), from_anyof)
    spec: dict[str, Any] = {}
    if "enum" in merged:
        req(not nullable or enum_in_arm, "nullable 'enum' is unsupported", _Degrade)
        spec["type"], spec["enum"] = _map_enum(merged["enum"], jtype)
    elif jtype == "array":
        raw_items = merged.get("items")
        req(type(raw_items) is dict, "array requires scalar 'items' schema", _Degrade)
        imap = cast(dict[str, object], raw_items)
        if extra_i := sorted(set(imap) - _ITEM_ALLOWED):
            raise _Degrade(f"unallowlisted keyword {extra_i[0]!r} in 'items'")
        it = imap.get("type")
        req(type(it) is str and it in _SCALAR_MAP, f"unsupported items type {it!r}", _Degrade)
        spec["type"], spec["items"] = "list", _SCALAR_MAP[cast(str, it)]
    elif jtype is not None:
        spec["type"] = _SCALAR_MAP[jtype]
    else:
        raise _Degrade("property missing 'type' or 'enum'")

    eff, present = str(spec["type"]), set(merged)
    if present & (_STR_KEYS | _LIST_KEYS):
        is_s = bool(present & _STR_KEYS)
        ok_m = not (is_s and (present & _LIST_KEYS)) and eff == ("str" if is_s else "list")
        req(ok_m, "type constraint mismatch", _Degrade)
        ks = (
            (("minLength", "min_length"), ("maxLength", "max_length"))
            if is_s
            else (("minItems", "min_items"), ("maxItems", "max_items"))
        )
        for jk, tk in ks:
            if jk in merged:
                req(type(v := merged[jk]) is int and v >= 0, f"bad {jk!r}", _Degrade)
                spec[tk] = v
        if is_s and "pattern" in merged:
            req(type(pat := merged["pattern"]) is str, "non-string 'pattern'", _Degrade)
            try:
                spec["pattern"] = check_regex(cast(str, pat), "pattern")
            except ValueError as exc:
                raise _Degrade(str(exc)) from exc
    if present & _NUM_KEYS:
        req(eff in ("int", "float"), "numeric constraints on non-numeric", _Degrade)
        for jk, tk in _NM:
            if jk in merged:
                v = merged[jk]
                ok = type(v) in (int, float) and (eff != "int" or type(v) is int)
                req(ok and (type(v) is not float or math.isfinite(v)), f"bad {jk!r}", _Degrade)
                spec[tk] = v
    if not is_required:
        spec["required"] = False
    if nullable:
        spec["nullable"] = True
    if not is_required and "default" in merged:
        dv = merged["default"]
        spec["default"] = list(cast(list[object], dv)) if type(dv) is list else dv
    return spec


def _map_tool_rule(
    name: str, raw: object, dv: ScaffoldVerdict
) -> tuple[dict[str, Any], str | None]:
    if _exceeds_depth(raw, MAX_POLICY_DOC_DEPTH):
        m = f"Tool {name!r} schema exceeds max depth ({MAX_POLICY_DOC_DEPTH}); degraded to deny"
        return {"verdict": "deny", "args": {}}, m
    schema: object = {"type": "object", "properties": {}} if raw is None else raw
    try:
        req(type(schema) is dict, "inputSchema must be a JSON object", _Degrade)
        if unk := sorted(set(sm := cast(dict[str, object], schema)) - _ROOT_ALLOWED):
            raise _Degrade(f"unallowlisted keyword {unk[0]!r}")
        req("type" not in sm or sm["type"] == "object", "root type must be 'object'", _Degrade)
        req(sm.get("additionalProperties", False) is False, "bad additionalProperties", _Degrade)
        req(type(rp := sm.get("properties", {})) is dict, "'properties' must be object", _Degrade)
        props = cast(dict[str, object], rp)
        req(type(rr := sm.get("required", [])) is list, "'required' must be list", _Degrade)
        ro = cast(list[object], rr)
        req(all(type(x) is str for x in ro), "'required' must be strings", _Degrade)
        rl = cast(list[str], ro)
        req(len(set(rl)) == len(rl) and all(k in props for k in rl), "'required' bad", _Degrade)
        rs = frozenset(rl)
        args = {k: _map_property(v, is_required=(k in rs)) for k, v in props.items()}
        cand: dict[str, Any] = {"verdict": dv, "args": args}
        loads_policy_bundle(json.dumps({"schema_version": 1, "rules": {name: cand}}))
        return cand, None
    except Exception as exc:
        return {"verdict": "deny", "args": {}}, f"Tool {name!r} degraded to deny: {exc}"


_MAX_SCHEMA_HASH_DEPTH = 256


def _norm_json(v: object, depth: int = 0) -> JsonValue:
    req(depth <= _MAX_SCHEMA_HASH_DEPTH, "Tool schema JSON exceeds max hash depth")
    if v is None or type(v) in (bool, int, str):
        return cast(JsonValue, v)
    if type(v) is float:
        req(math.isfinite(v), f"Non-finite float in schema: {v!r}")
        return v
    if isinstance(v, Mapping):
        out: dict[str, JsonValue] = {}
        for k, item in cast(Mapping[object, object], v).items():
            req(type(k) is str, f"Schema object keys must be str, got {type(k).__name__}")
            out[cast(str, k)] = _norm_json(item, depth + 1)
        return out
    if isinstance(v, (list, tuple)):
        return [_norm_json(x, depth + 1) for x in cast(list[object] | tuple[object, ...], v)]
    raise ValueError(f"Non-JSON-serializable value in tool schema: {type(v).__name__}")


def compute_tool_schema_sha256(raw_schema: object) -> str:
    """Return canonical lowercase SHA-256 hex digest of a tool's raw inputSchema."""
    try:
        payload: dict[str, JsonValue] = {"input_schema": _norm_json(raw_schema)}
        encoded = canonical_json_dumps(payload).encode("utf-8")
    except (TypeError, RecursionError) as exc:
        raise ValueError(f"Tool schema is not JSON-serializable: {exc}") from exc
    return hashlib.sha256(encoded).hexdigest()


def scaffold_policy_from_descriptors(
    descriptors: Sequence[Mapping[str, object]],
    *,
    default_verdict: ScaffoldVerdict = "deny",
    include_resources: bool = False,
    include_prompts: bool = False,
    resource_uris: Sequence[str] = (),
    prompt_names: Sequence[str] = (),
    include_schema_hashes: bool = True,
) -> ScaffoldResult:
    """Scaffold a validated schema_version: 1 Policy Document from tool descriptors."""
    req(default_verdict in ("deny", "require_approval"), "Invalid default_verdict")
    req(bool(descriptors), "Tool descriptor list must be non-empty")
    adv, warnings, rules = _validate_descriptors(descriptors), list[str](), dict[str, Any]()
    for name in sorted(adv):
        rule, warn = _map_tool_rule(name, adv[name], default_verdict)
        if warn is not None:
            warnings.append(warn)
        if include_schema_hashes:
            try:
                rule["schema_sha256"] = compute_tool_schema_sha256(adv[name])
            except ValueError as exc:
                rules[name] = {"verdict": "deny", "args": {}}
                warnings.append(f"Tool {name!r} degraded to deny (schema_sha256 omitted): {exc}")
                continue
        rules[name] = rule
    doc: dict[str, Any] = {"schema_version": 1, "rules": rules}
    if include_resources:
        sch, du = {"file", "https"}, set[str]()
        for ru in resource_uris:
            try:
                c, s = canonicalize_uri(ru, is_prefix=False)
                sch.add(s)
                du.add(c)
            except ValueError as exc:
                warnings.append(f"Skipped non-canonical resource URI: {exc}")
        rv: tuple[Any, ...] = (sorted(sch), [], [], sorted(du), [], False, 262_144)
        rk1 = ("allowed_schemes", "allow_uris", "allow_uri_prefixes", "deny_uris")
        rk = (*rk1, "deny_uri_prefixes", "allow_templates", "max_resource_bytes")
        doc["resources"] = dict(zip(rk, rv, strict=True))
    if include_prompts:
        pr: dict[str, dict[str, Any]] = {}
        for pn in sorted(set(prompt_names)):
            if bad_name(pn):
                warnings.append(f"Skipped invalid prompt name {pn!r}")
            else:
                pr[pn] = {"verdict": "deny", "args": {}}
        doc["prompts"] = {"rules": pr}
    loads_policy_bundle(json.dumps(doc), format="json")
    return ScaffoldResult(document=doc, warnings=tuple(warnings))


def scaffold_policy_from_tools_json(
    path: Path | str,
    *,
    default_verdict: ScaffoldVerdict = "deny",
    include_resources: bool = False,
    include_prompts: bool = False,
    include_schema_hashes: bool = True,
) -> ScaffoldResult:
    """Read an offline tools JSON file (tools/list object or raw array) and scaffold a policy."""
    ir, ip = include_resources, include_prompts
    rt, u, p = load_tools_json(path, include_resources=ir, include_prompts=ip)
    kw: dict[str, Any] = {
        "default_verdict": default_verdict,
        "include_resources": ir,
        "include_schema_hashes": include_schema_hashes,
    }
    return scaffold_policy_from_descriptors(
        rt, **kw, include_prompts=ip, resource_uris=u, prompt_names=p
    )


def format_policy_document(document: Mapping[str, Any], *, fmt: PolicyFormat = "json") -> str:
    """Serialize a scaffolded Policy Document to JSON or anchor-free YAML."""
    req(fmt in ("json", "yaml"), f"Unsupported format {fmt!r}")
    if fmt == "json":
        rendered = json.dumps(document, indent=2)
    else:
        ym = gl._load_yaml_module()  # pyright: ignore[reportPrivateUsage]

        class _NoAlias(ym.SafeDumper):
            def ignore_aliases(self, data: Any) -> bool:
                return True

        dumped = ym.dump(dict(document), Dumper=_NoAlias, sort_keys=False, default_flow_style=False)
        rendered = str(dumped).rstrip("\n")
    loads_policy_bundle(rendered, format=fmt)
    return rendered


def _load_live_mcp_sdk(err_msg: str) -> Any:
    mods = ("mcp.client.session", "mcp.client.stdio", "mcp.shared.exceptions", "mcp.types")
    try:
        m0, m1, m2, m3 = (importlib.import_module(m) for m in mods)
    except ImportError as exc:
        raise ImportError(err_msg) from exc
    d = {
        "ClientSession": getattr(m0, "ClientSession", None),
        "StdioServerParameters": getattr(m1, "StdioServerParameters", None),
        "stdio_client": getattr(m1, "stdio_client", None),
        "PaginatedRequestParams": getattr(m3, "PaginatedRequestParams", None),
        "McpError": getattr(m2, "MCPError", None) or getattr(m2, "McpError", None),
    }
    req(all(d.values()), err_msg, ImportError)
    return types.SimpleNamespace(**d)


async def _collect_paginated(
    fetch: Any, attr: str, pag_cls: Any, err_cls: Any, *, allow_missing: bool = False
) -> list[Any]:
    items, seen, cur = list[Any](), set[str](), cast(str | None, None)
    for _ in range(_MAX_PAGES):
        try:
            res = await (fetch(params=pag_cls(cursor=cur)) if cur is not None else fetch())
        except Exception as exc:
            code = getattr(exc, "code", None) or getattr(getattr(exc, "error", None), "code", None)
            if allow_missing and isinstance(exc, err_cls) and code == _METHOD_NOT_FOUND:
                return []
            raise
        batch = getattr(res, attr, None)
        req(isinstance(batch, Sequence) and not isinstance(batch, (str, bytes)), f"Bad {attr}")
        items.extend(cast(Sequence[Any], batch))
        if not (nxt := getattr(res, "next_cursor", None) or getattr(res, "nextCursor", None)):
            return items
        req(isinstance(nxt, str) and nxt not in seen, f"Invalid or cyclic cursor on {attr}")
        seen.add(cur := cast(str, nxt))
    raise ValueError(f"Pagination exceeded {_MAX_PAGES} pages on {attr}")


async def _inspect_live_stdio(
    argv_in: Sequence[str], scrub: bool, allow: Sequence[str], inc_r: bool, inc_p: bool, _sdk: Any
) -> tuple[list[dict[str, object]], list[str], list[str]]:
    from tiergate.proxy import MCP_INSTALL_ERROR, build_child_env, validate_upstream_argv
    from tiergate.proxy.stdio import _install_signal_handlers  # pyright: ignore[reportPrivateUsage]

    argv = validate_upstream_argv(argv_in)
    env = build_child_env(scrub_env=scrub, env_allowlist=allow)
    sdk = _load_live_mcp_sdk(MCP_INSTALL_ERROR) if _sdk is None else _sdk
    loop, stop_ev = asyncio.get_running_loop(), asyncio.Event()

    async def _run() -> tuple[list[dict[str, object]], list[str], list[str]]:
        stack = AsyncExitStack()
        try:
            async with asyncio.timeout(_LIVE_TO):
                p = sdk.StdioServerParameters(command=argv[0], args=list(argv[1:]), env=env)
                r, w = await stack.enter_async_context(sdk.stdio_client(p, errlog=sys.stderr))
                sess = await stack.enter_async_context(sdk.ClientSession(r, w))
                await sess.initialize()
                pc, ec = sdk.PaginatedRequestParams, sdk.McpError

                async def _pg(fn: Any, a: str, ok: bool = False) -> list[Any]:
                    return await _collect_paginated(fn, a, pc, ec, allow_missing=ok)

                rt = await _pg(sess.list_tools, "tools")
                ds: list[dict[str, object]] = [
                    {
                        "name": getattr(t, "name", None),
                        "inputSchema": getattr(t, "inputSchema", getattr(t, "input_schema", None)),
                    }
                    for t in rt
                ]
                rr = await _pg(sess.list_resources, "resources", True) if inc_r else []
                rp = await _pg(sess.list_prompts, "prompts", True) if inc_p else []
                us = [str(u) for x in rr if (u := getattr(x, "uri", None)) is not None]
                ps = [n for x in rp if isinstance(n := getattr(x, "name", None), str)]
                return ds, us, ps
        finally:
            with suppress(TimeoutError, Exception):
                async with asyncio.timeout(_TEARDOWN_TO):
                    await stack.aclose()

    with _install_signal_handlers(loop, stop_ev):
        it, st = asyncio.create_task(_run()), asyncio.create_task(stop_ev.wait())
        done, pend = await asyncio.wait({it, st}, return_when=asyncio.FIRST_COMPLETED)
        for task in pend:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        req(not (st in done and it not in done), "Live MCP inspection interrupted", RuntimeError)
        return it.result()


def inspect_live_stdio(
    upstream_argv: Sequence[str],
    *,
    scrub_env: bool = False,
    env_allowlist: Sequence[str] = (),
    include_resources: bool = False,
    include_prompts: bool = False,
    _sdk: Any | None = None,
) -> tuple[list[dict[str, object]], list[str], list[str]]:
    """Inspect a live local stdio MCP server via argv-only exec and return descriptors."""
    a = (upstream_argv, scrub_env, env_allowlist, include_resources, include_prompts, _sdk)
    try:
        return asyncio.run(_inspect_live_stdio(*a))
    except KeyboardInterrupt:
        raise RuntimeError("Live MCP inspection interrupted") from None
