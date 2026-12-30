"""Offline fail-closed Policy Scaffolder for schema_version: 1 Policy Documents (ADR-0009)."""

from __future__ import annotations

import asyncio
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

from tiergate.guard.loader import (
    MAX_POLICY_DOC_BYTES,
    MAX_POLICY_DOC_DEPTH,
    _load_yaml_module,  # pyright: ignore[reportPrivateUsage]
    loads_policy_bundle,
)
from tiergate.guard.surfaces import bad_name, canonicalize_uri, check_regex, req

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
_NUM_MAP = (
    ("minimum", "ge"),
    ("maximum", "le"),
    ("exclusiveMinimum", "gt"),
    ("exclusiveMaximum", "lt"),
)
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
    if depth >= limit:
        return True
    vals = cast(dict[object, object], obj).values() if isinstance(obj, dict) else cast(Any, obj)
    return any(_exceeds_depth(v, limit, depth + 1) for v in vals)


def _parse_tools_json(raw: bytes, source: str) -> object:
    req(len(raw) <= MAX_POLICY_DOC_BYTES, f"{source} exceeds 256 KiB ({MAX_POLICY_DOC_BYTES} B)")
    try:
        text = raw.decode("utf-8")
    except UnicodeError as exc:
        raise ValueError(f"Invalid UTF-8 in {source}: {exc}") from exc

    def _no_dupes(pairs: list[tuple[str, object]]) -> dict[str, object]:
        req(len(out := dict(pairs)) == len(pairs), f"Duplicate JSON key in {source}")
        return out

    def _bad_const(tok: str) -> object:
        raise ValueError(f"Non-finite JSON constant in {source}: {tok}")

    try:
        return cast(
            object, json.loads(text, object_pairs_hook=_no_dupes, parse_constant=_bad_const)
        )
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(f"Invalid JSON in {source}: {exc}") from exc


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


def _extract_jtype(raw_type: object, nullable: bool) -> tuple[str | None, bool]:
    if raw_type is None:
        return None, nullable
    if type(raw_type) is str:
        req(
            raw_type in _SCALAR_MAP or raw_type == "array",
            f"unsupported type {raw_type!r}",
            _Degrade,
        )
        return raw_type, nullable
    req(type(raw_type) is list and not nullable, "unsupported 'type'", _Degrade)
    ts = cast(list[object], raw_type)
    req(len(ts) == 2 and all(type(x) is str for x in ts), "unsupported 'type' union", _Degrade)
    sts = cast(list[str], ts)
    req("null" in sts and len(set(sts)) == 2, "unsupported 'type' union", _Degrade)
    non_null = next(x for x in sts if x != "null")
    req(non_null in _SCALAR_MAP or non_null == "array", f"unsupported type {non_null!r}", _Degrade)
    return non_null, True


def _check_num(val: object, jtype: str, kw: str) -> int | float:
    req(type(val) in (int, float), f"invalid numeric bound {kw!r}", _Degrade)
    req(jtype != "integer" or type(val) is int, f"non-integer bound {kw!r}", _Degrade)
    num = cast(int | float, val)
    req(type(num) is not float or math.isfinite(num), f"non-finite bound {kw!r}", _Degrade)
    return num


def _check_nonneg(val: object, kw: str) -> int:
    req(type(val) is int and val >= 0, f"invalid non-negative integer for {kw!r}", _Degrade)
    return cast(int, val)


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

    eff: str = spec["type"]
    present = set(merged)
    if present & _STR_KEYS:
        req(eff == "str", "string constraints on non-string property", _Degrade)
        if "minLength" in merged:
            spec["min_length"] = _check_nonneg(merged["minLength"], "minLength")
        if "maxLength" in merged:
            spec["max_length"] = _check_nonneg(merged["maxLength"], "maxLength")
        if "pattern" in merged:
            pat = merged["pattern"]
            req(type(pat) is str, "non-string 'pattern'", _Degrade)
            try:
                spec["pattern"] = check_regex(cast(str, pat), "pattern")
            except ValueError as exc:
                raise _Degrade(str(exc)) from exc
    if present & _NUM_KEYS:
        req(eff in ("int", "float"), "numeric constraints on non-numeric property", _Degrade)
        njt = "integer" if eff == "int" else "number"
        for jk, tk in _NUM_MAP:
            if jk in merged:
                spec[tk] = _check_num(merged[jk], njt, jk)
    if present & _LIST_KEYS:
        req(eff == "list", "array constraints on non-array property", _Degrade)
        if "minItems" in merged:
            spec["min_items"] = _check_nonneg(merged["minItems"], "minItems")
        if "maxItems" in merged:
            spec["max_items"] = _check_nonneg(merged["maxItems"], "maxItems")
    if not is_required:
        spec["required"] = False
    if nullable:
        spec["nullable"] = True
    if not is_required and "default" in merged:
        dv = merged["default"]
        spec["default"] = list(cast(list[object], dv)) if type(dv) is list else dv
    return spec


def _map_tool_rule(
    name: str, raw_schema: object, default_verdict: ScaffoldVerdict
) -> tuple[dict[str, Any], str | None]:
    if _exceeds_depth(raw_schema, MAX_POLICY_DOC_DEPTH):
        msg = f"Tool {name!r} schema exceeds max depth ({MAX_POLICY_DOC_DEPTH}); degraded to deny"
        return {"verdict": "deny", "args": {}}, msg
    schema: object = {"type": "object", "properties": {}} if raw_schema is None else raw_schema
    try:
        req(type(schema) is dict, "inputSchema must be a JSON object", _Degrade)
        smap = cast(dict[str, object], schema)
        if unknown := sorted(set(smap) - _ROOT_ALLOWED):
            raise _Degrade(f"unallowlisted keyword {unknown[0]!r}")
        req("type" not in smap or smap["type"] == "object", "root type must be 'object'", _Degrade)
        ap_ok = "additionalProperties" not in smap or smap["additionalProperties"] is False
        req(ap_ok, "additionalProperties must be false or omitted", _Degrade)
        raw_props = smap.get("properties", {})
        req(type(raw_props) is dict, "'properties' must be an object", _Degrade)
        props = cast(dict[str, object], raw_props)
        raw_req = smap.get("required", [])
        req(type(raw_req) is list, "'required' must be a list of strings", _Degrade)
        req_objs = cast(list[object], raw_req)
        req(all(type(x) is str for x in req_objs), "'required' must be strings", _Degrade)
        req_list = cast(list[str], req_objs)
        ok_req = len(set(req_list)) == len(req_list) and all(k in props for k in req_list)
        req(ok_req, "'required' contains duplicate or undeclared property", _Degrade)
        req_set = frozenset(req_list)
        args = {k: _map_property(v, is_required=(k in req_set)) for k, v in props.items()}
        candidate: dict[str, Any] = {"verdict": default_verdict, "args": args}
        loads_policy_bundle(json.dumps({"schema_version": 1, "rules": {name: candidate}}))
        return candidate, None
    except Exception as exc:
        return {"verdict": "deny", "args": {}}, f"Tool {name!r} degraded to deny: {exc}"


def scaffold_policy_from_descriptors(
    descriptors: Sequence[Mapping[str, object]],
    *,
    default_verdict: ScaffoldVerdict = "deny",
    include_resources: bool = False,
    include_prompts: bool = False,
    resource_uris: Sequence[str] = (),
    prompt_names: Sequence[str] = (),
) -> ScaffoldResult:
    """Scaffold a validated schema_version: 1 Policy Document from tool descriptors."""
    req(
        default_verdict in ("deny", "require_approval"),
        f"Invalid default_verdict: {default_verdict!r}",
    )
    req(bool(descriptors), "Tool descriptor list must be non-empty")
    warnings: list[str] = []
    rules: dict[str, dict[str, Any]] = {}
    for idx, entry in enumerate(descriptors):
        req(isinstance(cast(object, entry), Mapping), f"Tool descriptor #{idx} must be an object")
        rn = entry.get("name")
        req(type(rn) is str and rn != "<lambda>" and not bad_name(rn), f"Invalid tool name: {rn!r}")
        name = cast(str, rn)
        req(name not in rules, f"Duplicate tool name {name!r}")
        raw_schema = entry["inputSchema"] if "inputSchema" in entry else entry.get("input_schema")
        rule, warn = _map_tool_rule(name, raw_schema, default_verdict)
        rules[name] = rule
        if warn is not None:
            warnings.append(warn)

    doc: dict[str, Any] = {"schema_version": 1, "rules": {k: rules[k] for k in sorted(rules)}}
    if include_resources:
        schemes, deny_uris = {"file", "https"}, set[str]()
        for raw_uri in resource_uris:
            try:
                canon, scheme = canonicalize_uri(raw_uri, is_prefix=False)
            except ValueError as exc:
                warnings.append(f"Skipped non-canonical resource URI: {exc}")
                continue
            schemes.add(scheme)
            deny_uris.add(canon)
        doc["resources"] = {
            "allowed_schemes": sorted(schemes),
            "allow_uris": [],
            "allow_uri_prefixes": [],
            "deny_uris": sorted(deny_uris),
            "deny_uri_prefixes": [],
            "allow_templates": False,
            "max_resource_bytes": 262_144,
        }
    if include_prompts:
        prules: dict[str, dict[str, Any]] = {}
        for pname in sorted(set(prompt_names)):
            if bad_name(pname):
                warnings.append(f"Skipped invalid prompt name {pname!r}")
            else:
                prules[pname] = {"verdict": "deny", "args": {}}
        doc["prompts"] = {"rules": prules}

    loads_policy_bundle(json.dumps(doc), format="json")
    return ScaffoldResult(document=doc, warnings=tuple(warnings))


def scaffold_policy_from_tools_json(
    path: Path | str,
    *,
    default_verdict: ScaffoldVerdict = "deny",
    include_resources: bool = False,
    include_prompts: bool = False,
) -> ScaffoldResult:
    """Read an offline tools JSON file (tools/list object or raw array) and scaffold a policy."""
    with Path(path).open("rb") as fh:
        raw = fh.read(MAX_POLICY_DOC_BYTES + 1)
    parsed = _parse_tools_json(raw, f"--from-tools-json {path}")
    if type(parsed) is dict:
        pmap = cast(dict[str, object], parsed)
        req("tools" in pmap and type(pmap["tools"]) is list, "Expected 'tools' list in JSON object")
        raw_tools = cast(list[object], pmap["tools"])
    elif type(parsed) is list:
        raw_tools = cast(list[object], parsed)
    else:
        raise ValueError("Expected JSON array or {'tools': [...]} object")
    req(all(type(item) is dict for item in raw_tools), "Each tool descriptor must be a JSON object")
    return scaffold_policy_from_descriptors(
        cast(Sequence[Mapping[str, object]], raw_tools),
        default_verdict=default_verdict,
        include_resources=include_resources,
        include_prompts=include_prompts,
    )


def format_policy_document(document: Mapping[str, Any], *, fmt: PolicyFormat = "json") -> str:
    """Serialize a scaffolded Policy Document to JSON or anchor-free YAML."""
    req(fmt in ("json", "yaml"), f"Unsupported format {fmt!r}")
    if fmt == "json":
        rendered = json.dumps(document, indent=2)
    else:
        ym = _load_yaml_module()

        class _NoAliasSafeDumper(ym.SafeDumper):
            def ignore_aliases(self, data: Any) -> bool:
                return True

        dumped = ym.dump(
            dict(document), Dumper=_NoAliasSafeDumper, sort_keys=False, default_flow_style=False
        )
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
    upstream_argv: Sequence[str],
    scrub_env: bool,
    env_allowlist: Sequence[str],
    include_resources: bool,
    include_prompts: bool,
    _sdk: Any | None,
) -> tuple[list[dict[str, object]], list[str], list[str]]:
    from tiergate.proxy import MCP_INSTALL_ERROR, build_child_env, validate_upstream_argv
    from tiergate.proxy.stdio import (
        _install_signal_handlers,  # pyright: ignore[reportPrivateUsage]
    )

    argv = validate_upstream_argv(upstream_argv)
    env = build_child_env(scrub_env=scrub_env, env_allowlist=env_allowlist)
    sdk = _load_live_mcp_sdk(MCP_INSTALL_ERROR) if _sdk is None else _sdk
    loop, stop_ev = asyncio.get_running_loop(), asyncio.Event()

    async def _run_inspect() -> tuple[list[dict[str, object]], list[str], list[str]]:
        stack = AsyncExitStack()
        try:
            async with asyncio.timeout(_LIVE_TO):
                p = sdk.StdioServerParameters(command=argv[0], args=list(argv[1:]), env=env)
                r, w = await stack.enter_async_context(sdk.stdio_client(p, errlog=sys.stderr))
                sess = await stack.enter_async_context(sdk.ClientSession(r, w))
                await sess.initialize()
                pc, ec = sdk.PaginatedRequestParams, sdk.McpError
                rt = await _collect_paginated(sess.list_tools, "tools", pc, ec)
                descs: list[dict[str, object]] = [
                    {
                        "name": getattr(t, "name", None),
                        "inputSchema": s
                        if (s := getattr(t, "inputSchema", None)) is not None
                        else getattr(t, "input_schema", None),
                    }
                    for t in rt
                ]
                rr = (
                    await _collect_paginated(
                        sess.list_resources, "resources", pc, ec, allow_missing=True
                    )
                    if include_resources
                    else []
                )
                rp = (
                    await _collect_paginated(
                        sess.list_prompts, "prompts", pc, ec, allow_missing=True
                    )
                    if include_prompts
                    else []
                )
                uris = [str(u) for x in rr if (u := getattr(x, "uri", None)) is not None]
                prompts = [n for x in rp if isinstance(n := getattr(x, "name", None), str)]
                return descs, uris, prompts
        finally:
            with suppress(TimeoutError, Exception):
                async with asyncio.timeout(_TEARDOWN_TO):
                    await stack.aclose()

    with _install_signal_handlers(loop, stop_ev):
        inspect_t = asyncio.create_task(_run_inspect())
        stop_t = asyncio.create_task(stop_ev.wait())
        done, pend = await asyncio.wait({inspect_t, stop_t}, return_when=asyncio.FIRST_COMPLETED)
        for task in pend:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        if stop_t in done and inspect_t not in done:
            raise RuntimeError("Live MCP inspection interrupted by signal")
        return inspect_t.result()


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
    try:
        return asyncio.run(
            _inspect_live_stdio(
                upstream_argv, scrub_env, env_allowlist, include_resources, include_prompts, _sdk
            )
        )
    except KeyboardInterrupt:
        raise RuntimeError("Live MCP inspection interrupted") from None
