"""Offline and live MCP policy coverage & schema drift analyzer (ADR-0009)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, cast

from tiergate.guard.surfaces import PolicyBundle, canonicalize_uri
from tiergate.models import PolicyGateVerdict
from tiergate.policy_tools import scaffolder as sc


@dataclass(frozen=True)
class ToolSchemaDrift:
    tool: str
    undeclared_upstream_args: tuple[str, ...] = ()
    stale_policy_args: tuple[str, ...] = ()
    unsupported_schema_keywords: tuple[str, ...] = ()
    recorded_schema_sha256: str | None = None
    current_schema_sha256: str | None = None
    schema_hash_changed: bool = False


@dataclass(frozen=True)
class SurfaceCoverage:
    covered_count: int
    unmapped: tuple[str, ...] = ()
    stale_rules: tuple[str, ...] = ()


@dataclass(frozen=True)
class PolicyCoverageReport:
    strict_passed: bool
    covered_tools: tuple[tuple[str, str], ...]
    verdict_counts: Mapping[str, int]
    unmapped_tools: tuple[str, ...]
    stale_tools: tuple[str, ...]
    degraded_deny_tools: tuple[str, ...]
    schema_drift: tuple[ToolSchemaDrift, ...]
    resources: SurfaceCoverage | None = None
    prompts: SurfaceCoverage | None = None
    default_verdict: Literal["deny"] = "deny"


def _unsupported_keywords(raw: object) -> tuple[str, ...]:
    if raw is None or type(raw) is not dict:
        return () if raw is None else ("inputSchema",)
    if sc._exceeds_depth(sm := cast(dict[str, object], raw)):  # pyright: ignore[reportPrivateUsage]
        return ("max_depth",)
    kws = set(sm) - sc._ROOT_ALLOWED  # pyright: ignore[reportPrivateUsage]
    kws |= {f"type:{sm['type']}"} if "type" in sm and sm["type"] != "object" else set()
    kws |= {"additionalProperties"} if sm.get("additionalProperties", False) is not False else set()
    if type(rp := sm.get("properties", {})) is not dict:
        return tuple(sorted(kws | {"properties"}))
    for pv in cast(dict[object, object], rp).values():
        if type(pv) is not dict:
            kws.add("property_schema")
            continue
        kws.update(set(pm := cast(dict[str, object], pv)) - sc._PROP_ALLOWED)  # pyright: ignore[reportPrivateUsage]
        try:
            mg, fa, _ = sc._unwrap_anyof(pm)  # pyright: ignore[reportPrivateUsage]
        except sc._Degrade:  # pyright: ignore[reportPrivateUsage]
            kws.add("anyOf")
            mg, fa = pm, False
        try:
            jt, _ = sc._extract_jtype(mg.get("type"), fa)  # pyright: ignore[reportPrivateUsage]
        except sc._Degrade:  # pyright: ignore[reportPrivateUsage]
            kws.add(f"type:{rt}" if isinstance(rt := mg.get("type"), str) else "type")
            jt = None
        if jt == "array" or "items" in mg:
            if type(ri := mg.get("items")) is not dict:
                kws.add("items")
            else:
                kws.update(set(im := cast(dict[str, object], ri)) - sc._ITEM_ALLOWED)  # pyright: ignore[reportPrivateUsage]
                if not (type(it := im.get("type")) is str and it in sc._SCALAR_MAP):  # pyright: ignore[reportPrivateUsage]
                    kws.add(f"items.type:{it}" if isinstance(it, str) else "items.type")
    return tuple(sorted(kws))


def _res_cov(bundle: PolicyBundle, uris: Sequence[str]) -> SurfaceCoverage:
    rpol, adv_c, cov, unm = bundle.resources, set[str](), 0, set[str]()
    ps = (rpol.allow_uri_prefixes + rpol.deny_uri_prefixes) if rpol else ()
    for ru in uris:
        try:
            c, _ = canonicalize_uri(ru, is_prefix=False)
        except ValueError:
            unm.add(ru)
            continue
        adv_c.add(c)
        in_p = "?" not in ru and "#" not in ru and any(c == p or c.startswith(f"{p}/") for p in ps)
        hit = bool(rpol and (c in rpol.allow_uris or c in rpol.deny_uris or in_p))
        cov += int(hit)
        unm.update(() if hit else (c,))
    st = tuple(sorted((set(rpol.allow_uris) | set(rpol.deny_uris)) - adv_c)) if rpol else ()
    return SurfaceCoverage(cov, tuple(sorted(unm)), st)


def evaluate_policy_coverage(
    bundle: PolicyBundle,
    descriptors: Sequence[Mapping[str, object]],
    *,
    include_resources: bool = False,
    include_prompts: bool = False,
    resource_uris: Sequence[str] = (),
    prompt_names: Sequence[str] = (),
) -> PolicyCoverageReport:
    """Compare a PolicyBundle against advertised MCP tool/resource/prompt descriptors."""
    adv = sc._validate_descriptors(descriptors)  # pyright: ignore[reportPrivateUsage]
    rules, counts = bundle.tools.rules, {"allow": 0, "deny": 0, "require_approval": 0}
    cov, unm, deg, dr = list[tuple[str, str]](), list[str](), list[str](), list[ToolSchemaDrift]()
    for name in sorted(adv):
        if (rule := rules.get(name)) is None:
            unm.append(name)
            continue
        cov.append((name, v := rule.verdict.value))
        counts[v] += 1
        raw = adv[name]
        rec = bundle.tool_schema_hashes.get(name)
        cur: str | None = None
        if rec is not None:
            try:
                cur = sc.compute_tool_schema_sha256(raw)
            except ValueError:
                cur = None
        changed = rec is not None and rec != cur
        _, warn = sc._map_tool_rule(name, raw, "deny")  # pyright: ignore[reportPrivateUsage]
        pargs = set(rule.args_model.model_fields)
        if rule.verdict is PolicyGateVerdict.DENY and not pargs and warn is not None:
            deg.append(name)
            if changed:
                dr.append(ToolSchemaDrift(name, (), (), (), rec, cur, True))
            continue
        rp: object = cast(dict[str, object], raw).get("properties") if type(raw) is dict else None
        ua = {str(k) for k in cast(dict[object, object], rp)} if type(rp) is dict else set[str]()
        u, st = tuple(sorted(ua - pargs)), tuple(sorted(pargs - ua))
        uns = _unsupported_keywords(adv[name]) or (("unsupported_schema",) if warn else ())
        if u or st or uns or changed:
            dr.append(ToolSchemaDrift(name, u, st, uns, rec, cur, changed))
    stale = tuple(sorted(set(rules) - set(adv)))
    rc = _res_cov(bundle, resource_uris) if (include_resources or bundle.resources) else None
    pr: Mapping[str, object] = bundle.prompts.rules if bundle.prompts is not None else {}
    ap = sorted(set(prompt_names))
    p_u, p_s = tuple(p for p in ap if p not in pr), tuple(sorted(set(pr) - set(ap)))
    pc = SurfaceCoverage(sum(p in pr for p in ap), p_u, p_s) if (include_prompts or pr) else None
    pc = SurfaceCoverage(0, p_u, p_s) if (pc is None and bundle.prompts is not None) else pc
    bad = bool(unm or stale or dr) or any(s and (s.unmapped or s.stale_rules) for s in (rc, pc))
    r = (not bad, tuple(cov), counts, tuple(unm), stale, tuple(deg), tuple(dr), rc, pc)
    return PolicyCoverageReport(*r)
