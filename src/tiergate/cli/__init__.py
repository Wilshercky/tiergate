"""Zero-new-dependency stdlib Policy CLI (ADR-0008, Spec §3)."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Literal, NoReturn, cast

from tiergate.guard import (
    PolicyBundle,
    _eval_call,  # pyright: ignore[reportPrivateUsage]
    load_policy_bundle,
    load_tool_policy,
)
from tiergate.guard.loader import MAX_POLICY_DOC_BYTES, is_clean_str
from tiergate.models import JsonValue, PolicyGateVerdict, canonical_json_dumps
from tiergate.policies import ToolPolicy
from tiergate.policy_tools import (
    PolicyCoverageReport,
    evaluate_policy_coverage,
    format_policy_document,
    format_test_report_human,
    format_test_report_json,
    inspect_live_stdio,
    load_tools_json,
    run_policy_tests,
    scaffold_policy_from_descriptors,
    scaffold_policy_from_tools_json,
)

_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_DEFAULT_APPROVAL_TTL_SECONDS = 120.0
_DEFAULT_MAX_RESPONSE_CHARS = 16_384
_MIN_MAX_RESPONSE_CHARS = 256
_DEFAULT_SCENARIO_ID = "mcp-proxy"


@dataclass(frozen=True)
class McpProxyConfig:
    """Validated CLI configuration for tiergate mcp-proxy."""

    policy_path: str
    upstream_argv: tuple[str, ...]
    audit_jsonl: str | None = None
    audit_fail_closed: bool = True
    scrub_env: bool = False
    env_allowlist: tuple[str, ...] = ()
    enable_elicitation: bool = False
    approval_ttl_seconds: float | None = None
    quarantine_responses: bool = False
    quarantine_mode: Literal["wrap", "block"] = "wrap"
    max_response_chars: int = _DEFAULT_MAX_RESPONSE_CHARS
    allow_binary_responses: bool = False
    scenario_id: str = _DEFAULT_SCENARIO_ID
    enforce_schema_hashes: bool = True


class CliUsageError(ValueError):
    """Raised when CLI arguments fail stdlib argparse validation."""


class _StreamWriteError(OSError):
    """Raised when writing to stdout or stderr fails."""


class _TiergateArgumentParser(argparse.ArgumentParser):
    """ArgumentParser subclass raising CliUsageError instead of writing directly and exiting."""

    def error(self, message: str) -> NoReturn:
        if message.startswith("unrecognized arguments:"):
            raise CliUsageError("unrecognized arguments (check quoting and flag names)")
        raise CliUsageError(message)


def _write_line(text: str, *, err: bool = False) -> None:
    stream = sys.stderr if err else sys.stdout
    if stream is None:
        raise _StreamWriteError("Output stream is unavailable")
    try:
        print(text, file=stream)
    except OSError as exc:
        raise _StreamWriteError(str(exc)) from exc


def _print_json(payload: dict[str, JsonValue]) -> None:
    _write_line(canonical_json_dumps(payload))


def _format_error(exc: Exception) -> str:
    errors_fn = getattr(exc, "errors", None)
    if callable(errors_fn):
        try:
            raw_errors = errors_fn(include_input=False, include_url=False)
        except TypeError:
            raw_errors = None
        if isinstance(raw_errors, list):
            parts: list[str] = []
            for item in cast(list[object], raw_errors):
                if isinstance(item, dict):
                    err_map = cast(dict[str, object], item)
                    loc = err_map.get("loc", ())
                    loc_str = (
                        ".".join(str(p) for p in cast(tuple[object, ...], loc))
                        if isinstance(loc, (tuple, list))
                        else ""
                    )
                    msg = str(err_map.get("msg", "validation error"))
                    parts.append(f"{loc_str}: {msg}" if loc_str else msg)
            if parts:
                return "; ".join(parts)
    return str(exc)


def _emit_error(
    exc: Exception,
    *,
    as_json: bool = False,
    command: str | None = None,
    policy_path: str | None = None,
    cases_path: str | None = None,
) -> int:
    msg = " ".join(_format_error(exc).splitlines())
    if as_json:
        payload: dict[str, JsonValue] = {"error_type": type(exc).__name__, "error": msg}
        if command == "validate":
            payload["valid"] = False
            if policy_path is not None:
                payload["policy_path"] = policy_path
        elif command == "test":
            if policy_path is not None:
                payload["policy_path"] = policy_path
            if cases_path is not None:
                payload["cases_path"] = cases_path
        _print_json(payload)
    else:
        _write_line(f"tiergate: error ({type(exc).__name__}): {msg}", err=True)
    return 2


def _parse_json_object(raw_bytes: bytes, *, source_label: str) -> dict[str, object]:
    if len(raw_bytes) > MAX_POLICY_DOC_BYTES:
        raise ValueError(f"{source_label} exceeds 256 KiB ({MAX_POLICY_DOC_BYTES} bytes)")
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeError as exc:
        raise ValueError(f"Invalid UTF-8 in {source_label}: {exc}") from exc

    def _no_dupes(pairs: list[tuple[str, object]]) -> dict[str, object]:
        out = dict(pairs)
        if len(out) != len(pairs):
            raise ValueError(f"Duplicate JSON key in {source_label}")
        return out

    def _reject_constant(token: str) -> object:
        raise ValueError(f"Non-finite JSON constant in {source_label}: {token}")

    try:
        parsed: object = json.loads(
            text,
            object_pairs_hook=_no_dupes,
            parse_constant=_reject_constant,
        )
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(f"Invalid JSON in {source_label}: {exc}") from exc
    if type(parsed) is not dict:
        raise ValueError(f"{source_label} must be a JSON object")
    return cast(dict[str, object], parsed)


def _load_simulate_args(raw_args: str | None, args_file: str | None) -> dict[str, object]:
    if raw_args is not None:
        return _parse_json_object(raw_args.encode("utf-8"), source_label="--args")
    if args_file is None:
        return {}
    if args_file == "-":
        if sys.stdin is None or sys.stdin.closed:
            raise ValueError("--args-file - requires an open stdin stream")
        buf = getattr(sys.stdin, "buffer", None)
        if buf is not None:
            raw_bytes = cast(bytes, buf.read(MAX_POLICY_DOC_BYTES + 1))
        else:
            raw_bytes = sys.stdin.read(MAX_POLICY_DOC_BYTES + 1).encode("utf-8")
        return _parse_json_object(raw_bytes, source_label="--args-file -")
    with Path(args_file).open("rb") as fh:
        raw_bytes = fh.read(MAX_POLICY_DOC_BYTES + 1)
    return _parse_json_object(raw_bytes, source_label=f"--args-file {args_file}")


def _validate_env_allowlist(raw_values: Sequence[str] | None) -> tuple[str, ...]:
    if raw_values is None:
        return ()
    keys: list[str] = []
    seen: set[str] = set()
    pos = 0
    for entry in raw_values:
        for key in entry.split(","):
            pos += 1
            if not _ENV_KEY_RE.fullmatch(key):
                if "=" in key:
                    prefix = key.split("=", 1)[0][:32]
                    raise ValueError(
                        f"Invalid environment variable name at --env-allowlist position {pos} "
                        f"({prefix!r}=...; expected key name without '=value')"
                    )
                raise ValueError(
                    f"Invalid environment variable name at --env-allowlist position {pos}"
                )
            if key not in seen:
                seen.add(key)
                keys.append(key)
    return tuple(keys)


def _validate_approval_ttl(raw_ttl: float) -> float:
    if not math.isfinite(raw_ttl) or raw_ttl <= 0.0:
        raise ValueError("--approval-ttl-seconds must be a positive finite number")
    try:
        us = round(raw_ttl * 1_000_000)
        if us < 1:
            raise ValueError("--approval-ttl-seconds out of range")
        _ = timedelta(microseconds=us)
    except OverflowError as exc:
        raise ValueError("--approval-ttl-seconds out of range") from exc
    return raw_ttl


def _build_mcp_proxy_config(
    args: argparse.Namespace,
    *,
    has_sep: bool,
    upstream_argv: tuple[str, ...],
) -> McpProxyConfig:
    if not has_sep or not upstream_argv or not upstream_argv[0].strip():
        raise ValueError("mcp-proxy requires '-- <cmd> [args...]' with a non-empty command")
    if args.env_allowlist is not None and not args.scrub_env:
        raise ValueError("--env-allowlist requires --scrub-env")
    if args.approval_ttl_seconds is not None and not args.enable_elicitation:
        raise ValueError("--approval-ttl-seconds requires --enable-elicitation")
    if args.quarantine_mode is not None and not args.quarantine_responses:
        raise ValueError("--quarantine-mode requires --quarantine-responses")
    if args.max_response_chars is not None and not args.quarantine_responses:
        raise ValueError("--max-response-chars requires --quarantine-responses")
    if args.allow_binary_responses and not args.quarantine_responses:
        raise ValueError("--allow-binary-responses requires --quarantine-responses")

    env_allowlist = _validate_env_allowlist(args.env_allowlist)
    ttl: float | None = None
    if args.enable_elicitation:
        raw_ttl = (
            _DEFAULT_APPROVAL_TTL_SECONDS
            if args.approval_ttl_seconds is None
            else float(args.approval_ttl_seconds)
        )
        ttl = _validate_approval_ttl(raw_ttl)

    max_chars = (
        _DEFAULT_MAX_RESPONSE_CHARS
        if args.max_response_chars is None
        else int(args.max_response_chars)
    )
    if max_chars < _MIN_MAX_RESPONSE_CHARS:
        raise ValueError(f"--max-response-chars must be at least {_MIN_MAX_RESPONSE_CHARS}")

    scenario_id = _DEFAULT_SCENARIO_ID if args.scenario_id is None else str(args.scenario_id)
    if not is_clean_str(scenario_id):
        raise ValueError("--scenario-id must be a non-empty trimmed string without control chars")
    audit_jsonl = None if args.audit_jsonl is None else str(args.audit_jsonl)
    if audit_jsonl is not None and not is_clean_str(audit_jsonl):
        raise ValueError("--audit-jsonl must be a non-empty trimmed path without control chars")

    q_mode: Literal["wrap", "block"] = (
        "wrap"
        if args.quarantine_mode is None
        else cast(Literal["wrap", "block"], args.quarantine_mode)
    )
    audit_fc = True if args.audit_fail_closed is None else bool(args.audit_fail_closed)

    return McpProxyConfig(
        policy_path=str(args.policy),
        upstream_argv=upstream_argv,
        audit_jsonl=audit_jsonl,
        audit_fail_closed=audit_fc,
        scrub_env=bool(args.scrub_env),
        env_allowlist=env_allowlist,
        enable_elicitation=bool(args.enable_elicitation),
        approval_ttl_seconds=ttl,
        quarantine_responses=bool(args.quarantine_responses),
        quarantine_mode=q_mode,
        max_response_chars=max_chars,
        allow_binary_responses=bool(args.allow_binary_responses),
        scenario_id=scenario_id,
        enforce_schema_hashes=bool(args.enforce_schema_hashes),
    )


def _run_validate(args: argparse.Namespace) -> int:
    policy_path, as_json = str(args.policy), bool(args.as_json)
    bundle = load_policy_bundle(policy_path)
    policy = bundle.tools
    counts: dict[str, int] = {"allow": 0, "require_approval": 0, "deny": 0}
    tools: list[JsonValue] = []
    for name, rule in sorted(policy.rules.items()):
        verdict = rule.verdict.value
        counts[verdict] += 1
        tools.append(
            {
                "name": name,
                "verdict": verdict,
                "arg_keys": tuple(sorted(rule.args_model.model_fields)),
                "target_arg_keys": tuple(sorted(rule.target_arg_keys)),
                "unverified_text_arg_keys": tuple(sorted(rule.unverified_text_arg_keys)),
            }
        )
    if as_json:
        payload: dict[str, JsonValue] = {
            "valid": True,
            "policy_path": policy_path,
            "schema_version": 1,
            "tool_count": len(policy.rules),
            "verdict_counts": {k: v for k, v in counts.items()},
            "tools": tuple(tools),
        }
        if bundle.resources is not None:
            payload["resource_policy"] = True
        if bundle.prompts is not None:
            payload["prompt_count"] = len(bundle.prompts.rules)
        _print_json(payload)
    else:
        extras = (", resources=configured" if bundle.resources is not None else "") + (
            f", prompts={len(bundle.prompts.rules)}" if bundle.prompts is not None else ""
        )
        _write_line(
            f"Valid Policy Document: {policy_path} (schema_version=1, tools={len(policy.rules)}: "
            f"allow={counts['allow']}, require_approval={counts['require_approval']}, "
            f"deny={counts['deny']}{extras})"
        )
    return 0


def _run_simulate(args: argparse.Namespace) -> int:
    policy = load_tool_policy(str(args.policy))
    parsed_args = _load_simulate_args(args.args, args.args_file)
    raw_tool = str(args.tool)
    ok_n = is_clean_str(raw_tool)
    dec, _, rb, ut, sha = _eval_call(
        policy, None, raw_tool if ok_n else "<invalid>", ok_n, parsed_args, False, False
    )
    payload: dict[str, JsonValue] = {
        "tool_name": dec.tool_name,
        "verdict": dec.verdict.value,
        "reason_code": dec.reason_code.value,
        "detail": dec.detail,
        "readback_summary": rb,
        "unverified_agent_text": ut,
        "call_sha256": sha,
    }
    if args.as_json:
        _print_json(payload)
    else:
        for k, v in payload.items():
            _write_line(f"{k}: {v if v is not None else 'none'}")
    return (
        0
        if dec.verdict is PolicyGateVerdict.ALLOW
        else (4 if dec.verdict is PolicyGateVerdict.REQUIRE_APPROVAL else 3)
    )


def _write_output_file(path: Path, text: str, *, force: bool) -> None:
    if not path.parent.exists():
        raise FileNotFoundError(f"Output directory does not exist: {path.parent}")
    if not force:
        with path.open("x", encoding="utf-8") as fh:
            fh.write(text)
        return
    fd, tmp_name = tempfile.mkstemp(prefix=".tiergate-init-", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _run_init(args: argparse.Namespace, *, has_sep: bool, upstream_argv: tuple[str, ...]) -> int:
    from_json = cast(str | None, args.from_tools_json)
    if (from_json is not None) == has_sep:
        raise ValueError("init requires exactly one of '--from-tools-json <path>' or '-- <cmd>'")
    if args.force and args.output is None:
        raise ValueError("--force requires --output")
    verdict = cast(Literal["deny", "require_approval"], args.default_verdict)
    fmt = cast(Literal["json", "yaml"], args.format)
    inc_res, inc_prm = bool(args.include_resources), bool(args.include_prompts)
    inc_sha = not bool(args.no_schema_hashes)
    if from_json is not None:
        if args.scrub_env or args.env_allowlist is not None:
            raise ValueError("--scrub-env and --env-allowlist require '-- <cmd> [args...]'")
        kw_i = {
            "include_resources": inc_res,
            "include_prompts": inc_prm,
            "include_schema_hashes": inc_sha,
        }
        res = scaffold_policy_from_tools_json(from_json, default_verdict=verdict, **kw_i)
    else:
        if not upstream_argv or not upstream_argv[0].strip():
            raise ValueError("init '-- <cmd> [args...]' requires a non-empty command")
        if args.env_allowlist is not None and not args.scrub_env:
            raise ValueError("--env-allowlist requires --scrub-env")
        allowlist = _validate_env_allowlist(args.env_allowlist)
        descs, uris, prompts = inspect_live_stdio(
            upstream_argv,
            scrub_env=bool(args.scrub_env),
            env_allowlist=allowlist,
            include_resources=inc_res,
            include_prompts=inc_prm,
        )
        res = scaffold_policy_from_descriptors(
            descs,
            default_verdict=verdict,
            include_resources=inc_res,
            include_prompts=inc_prm,
            resource_uris=uris,
            prompt_names=prompts,
            include_schema_hashes=inc_sha,
        )
    rendered = format_policy_document(res.document, fmt=fmt)
    if args.output is not None:
        _write_output_file(Path(str(args.output)), rendered + "\n", force=bool(args.force))
    for warning in res.warnings:
        _write_line(f"tiergate init: warning: {warning}", err=True)
    if args.output is None:
        _write_line(rendered)
    return 0


def _run_test(args: argparse.Namespace) -> int:
    report = run_policy_tests(str(args.policy), str(args.cases))
    if args.as_json:
        _print_json(format_test_report_json(report))
    else:
        for line in format_test_report_human(report):
            _write_line(line)
    return 0 if report.passed else 1


def _format_coverage_json(rep: PolicyCoverageReport) -> dict[str, JsonValue]:
    dv = rep.default_verdict
    dr: list[JsonValue] = [
        {
            "tool": d.tool,
            "undeclared_upstream_args": d.undeclared_upstream_args,
            "stale_policy_args": d.stale_policy_args,
            "unsupported_schema_keywords": d.unsupported_schema_keywords,
            "recorded_schema_sha256": d.recorded_schema_sha256,
            "current_schema_sha256": d.current_schema_sha256,
            "schema_hash_changed": d.schema_hash_changed,
        }
        for d in rep.schema_drift
    ]
    out: dict[str, JsonValue] = {
        "strict_passed": rep.strict_passed,
        "default_verdict": dv,
        "verdict_counts": {k: rep.verdict_counts[k] for k in sorted(rep.verdict_counts)},
        "covered_tools": tuple({"name": n, "verdict": v} for n, v in rep.covered_tools),
        "unmapped_tools": tuple({"name": n, "default_verdict": dv} for n in rep.unmapped_tools),
        "stale_tools": rep.stale_tools,
        "degraded_deny_tools": rep.degraded_deny_tools,
        "schema_drift": tuple(dr),
    }
    for k, sf, uk in (
        ("resources", rep.resources, "unmapped_resources"),
        ("prompts", rep.prompts, "unmapped_prompts"),
    ):
        if sf is not None:
            ks = ("covered_count", "default_verdict", uk, "stale_rules")
            out[k] = dict(zip(ks, (sf.covered_count, dv, sf.unmapped, sf.stale_rules), strict=True))
    return out


def _run_coverage(
    args: argparse.Namespace, *, has_sep: bool, upstream_argv: tuple[str, ...]
) -> int:
    fj = cast(str | None, args.from_tools_json)
    if (fj is not None) == has_sep:
        raise ValueError("coverage needs one of '--from-tools-json <path>' or '-- <cmd>'")
    bundle = load_policy_bundle(str(args.policy))
    ir = bool(args.include_resources) or bundle.resources is not None
    ip = bool(args.include_prompts) or bundle.prompts is not None
    if fj is not None:
        descs, uris, prompts = load_tools_json(fj, include_resources=ir, include_prompts=ip)
    else:
        if not upstream_argv or not upstream_argv[0].strip():
            raise ValueError("coverage '-- <cmd> [args...]' requires a non-empty command")
        descs, uris, prompts = inspect_live_stdio(
            upstream_argv, include_resources=ir, include_prompts=ip
        )
    kw: dict[str, bool] = {"include_resources": ir, "include_prompts": ip}
    rep = evaluate_policy_coverage(bundle, descs, **kw, resource_uris=uris, prompt_names=prompts)
    if args.as_json:
        _print_json(_format_coverage_json(rep))
    else:
        vc = rep.verdict_counts
        cs = f"allow={vc['allow']}, require_approval={vc['require_approval']}, deny={vc['deny']}"
        ls = [
            f"covered_tools: {len(rep.covered_tools)} ({cs})",
            f"unmapped_tools: {len(rep.unmapped_tools)} (default_verdict={rep.default_verdict})",
            f"stale_tools: {len(rep.stale_tools)}\nschema_drift: {len(rep.schema_drift)}",
        ]
        for lbl, xs in (("unmapped", rep.unmapped_tools), ("stale", rep.stale_tools)):
            if xs:
                ls.append(f"  {lbl}: {', '.join(ascii(x)[1:-1] for x in xs)}")
        for d in rep.schema_drift:
            fs = (
                ("undeclared", d.undeclared_upstream_args),
                ("stale_args", d.stale_policy_args),
                ("unsupported", d.unsupported_schema_keywords),
            )
            pts = [f"{k}={','.join(ascii(x)[1:-1] for x in v)}" for k, v in fs if v]
            if d.schema_hash_changed:
                rs, ch = d.recorded_schema_sha256, d.current_schema_sha256
                r12 = "unhashable" if rs is None else rs[:12]
                c12 = "unhashable" if ch is None else ch[:12]
                pts.append(f"schema_hash_changed={r12}->{c12}")
            ls.append(f"  drift {ascii(d.tool)[1:-1]}: {'; '.join(pts)}")
        for lbl, sf in (("resources", rep.resources), ("prompts", rep.prompts)):
            if sf is not None:
                c, u, st = sf.covered_count, len(sf.unmapped), len(sf.stale_rules)
                ls.append(f"{lbl}: covered={c}, unmapped={u}, stale={st}")
        _write_line("\n".join((*ls, f"status: {'PASS' if rep.strict_passed else 'DRIFT'}")))
    return 1 if (args.strict and not rep.strict_passed) else 0


def _dispatch_mcp_proxy(config: McpProxyConfig, policy: ToolPolicy | PolicyBundle) -> int:
    from tiergate.proxy import run_stdio_proxy_sync

    return run_stdio_proxy_sync(config, policy)


def _dispatch_mcp_http_proxy(args: argparse.Namespace) -> int:
    from tiergate import proxy_http as ph

    red = ph.HeaderRedactor(())
    try:
        b_env = cast(str | None, args.upstream_bearer_env)
        if b_env is not None and not _ENV_KEY_RE.fullmatch(b_env):
            raise ValueError("Invalid --upstream-bearer-env variable name")
        h_envs: dict[str, str] = {}
        for raw in cast(list[str], args.upstream_header_env):
            hdr, sep, ev = raw.partition("=")
            low = hdr.lower()
            if not sep or not hdr or not _ENV_KEY_RE.fullmatch(ev) or low in h_envs:
                raise ValueError("Invalid or duplicate --upstream-header-env (HEADER=ENV_VAR)")
            h_envs[low] = ev
        auth = ph.UpstreamAuthConfig.from_env(
            bearer_env=b_env, header_envs=h_envs, forward_headers=tuple(args.forward_header)
        )
        red = ph.HeaderRedactor.from_config(auth)
        cfg = ph.HttpProxyConfig(
            listen_host=str(args.host),
            listen_port=int(args.port),
            upstream_url=str(args.upstream),
            endpoint_path=str(args.endpoint_path),
            allow_non_loopback=bool(args.allow_non_loopback),
            allow_hosts=tuple(args.allow_host),
            allow_origins=tuple(args.allow_origin),
            allow_insecure_http=bool(args.allow_insecure_http),
            auth_config=auth,
            audit_jsonl=cast(str | None, args.audit_log),
            enforce_schema_hashes=bool(args.enforce_schema_hashes),
            quarantine_responses=bool(args.quarantine_responses),
            verify_timeout_seconds=float(args.verify_timeout),
            upstream_timeout_seconds=float(args.upstream_timeout),
            session_ttl_seconds=float(args.session_ttl),
            max_sessions=int(args.max_sessions),
            max_body_bytes=int(args.max_body_bytes),
        )
        return ph.run_http_proxy_sync(cfg, load_policy_bundle(str(args.policy)))
    except (_StreamWriteError, BrokenPipeError):
        raise
    except Exception as exc:
        msg = " ".join(red.redact_text(_format_error(exc)).splitlines())
        _write_line(f"tiergate: error ({type(exc).__name__}): {msg}", err=True)
        return 2


def _run_mcp_proxy(
    args: argparse.Namespace,
    *,
    has_sep: bool,
    upstream_argv: tuple[str, ...],
) -> int:
    config = _build_mcp_proxy_config(args, has_sep=has_sep, upstream_argv=upstream_argv)
    bundle = load_policy_bundle(config.policy_path)
    return _dispatch_mcp_proxy(config, bundle)


def build_parser() -> argparse.ArgumentParser:
    """Construct the stdlib argparse parser for the tiergate Policy CLI."""
    parser = _TiergateArgumentParser(
        prog="tiergate",
        description="TierGate Policy CLI: validate, simulate, scaffold, test, cover, and proxy.",
        allow_abbrev=False,
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p_val = sub.add_parser(
        "validate", help="Validate a schema_version: 1 Policy Document.", allow_abbrev=False
    )
    p_val.add_argument("--policy", required=True, help="Path to JSON or YAML Policy Document.")
    p_val.add_argument("--json", dest="as_json", action="store_true", help="Emit canonical JSON.")

    p_sim = sub.add_parser("simulate", help="Simulate one tool call offline.", allow_abbrev=False)
    p_sim.add_argument("--policy", required=True, help="Path to JSON or YAML Policy Document.")
    p_sim.add_argument("--tool", required=True, help="Candidate tool name.")
    arg_src = p_sim.add_mutually_exclusive_group()
    arg_src.add_argument("--args", default=None, help="Candidate tool arguments as a JSON object.")
    arg_src.add_argument(
        "--args-file", default=None, help="JSON object file path or '-' for stdin."
    )
    p_sim.add_argument("--json", dest="as_json", action="store_true", help="Emit canonical JSON.")

    p_px = sub.add_parser(
        "mcp-proxy", help="Wrap a local stdio MCP server behind Policy Gate.", allow_abbrev=False
    )
    p_px.add_argument("--policy", required=True, help="Path to JSON or YAML Policy Document.")
    p_px.add_argument("--audit-jsonl", default=None, help="Optional 0o600 JSONL audit file.")
    am = p_px.add_mutually_exclusive_group()
    am.add_argument(
        "--audit-fail-closed", dest="audit_fail_closed", action="store_true", default=None
    )
    am.add_argument("--no-audit-fail-closed", dest="audit_fail_closed", action="store_false")
    p_px.add_argument("--scrub-env", action="store_true", help="Scrub child subprocess env.")
    p_px.add_argument("--env-allowlist", action="append", default=None, metavar="KEY[,KEY...]")
    p_px.add_argument("--enable-elicitation", action="store_true", help="Enable MCP Elicitation.")
    p_px.add_argument("--approval-ttl-seconds", type=float, default=None, help="Approval TTL (s).")
    p_px.add_argument(
        "--quarantine-responses", action="store_true", help="Enable Response Quarantine."
    )
    p_px.add_argument("--quarantine-mode", choices=("wrap", "block"), default=None)
    p_px.add_argument("--max-response-chars", type=int, default=None, help="Pre-wrap char budget.")
    p_px.add_argument("--allow-binary-responses", action="store_true")
    p_px.add_argument("--scenario-id", default=None, help="Audit scenario id (default: mcp-proxy).")
    p_px.add_argument(
        "--no-enforce-schema-hashes", dest="enforce_schema_hashes", action="store_false"
    )

    p_hp = sub.add_parser("mcp-http-proxy", help="Proxy HTTP MCP server.", allow_abbrev=False)
    p_hp.add_argument("--policy", required=True, help="Policy Document path.")
    p_hp.add_argument("--upstream", required=True, help="Upstream HTTP MCP URL.")
    p_hp.add_argument("--host", default="127.0.0.1", help="Listen host.")
    p_hp.add_argument("--port", type=int, default=8787, help="Listen port.")
    p_hp.add_argument("--endpoint-path", default="/mcp", help="Exact proxy endpoint path.")
    p_hp.add_argument("--allow-non-loopback", action="store_true", help="Allow non-loopback bind.")
    p_hp.add_argument("--allow-host", action="append", default=[], help="Allowed Host entry.")
    p_hp.add_argument("--allow-origin", action="append", default=[], help="Allowed Origin entry.")
    p_hp.add_argument("--allow-insecure-http", action="store_true", help="Allow http:// upstream.")
    p_hp.add_argument("--upstream-bearer-env", default=None, help="Env var for Bearer token.")
    p_hp.add_argument("--upstream-header-env", action="append", default=[], metavar="HEADER=ENV")
    p_hp.add_argument("--forward-header", action="append", default=[], help="Forward header name.")
    p_hp.add_argument("--audit-log", default=None, help="Optional 0o600 JSONL audit file.")
    p_hp.add_argument("--no-verify-schemas", dest="enforce_schema_hashes", action="store_false")
    p_hp.add_argument("--verify-timeout", type=float, default=10.0, help="Pin timeout (s).")
    p_hp.add_argument(
        "--no-quarantine-responses", dest="quarantine_responses", action="store_false"
    )
    p_hp.add_argument("--session-ttl", type=float, default=1800.0, help="Session TTL (s).")
    p_hp.add_argument("--max-sessions", type=int, default=64, help="Max live sessions.")
    p_hp.add_argument("--max-body-bytes", type=int, default=4 * 1024 * 1024, help="Max body bytes.")
    p_hp.add_argument("--upstream-timeout", type=float, default=30.0, help="Upstream timeout (s).")

    p_init = sub.add_parser(
        "init", help="Scaffold a fail-closed Policy Document.", allow_abbrev=False
    )
    p_init.add_argument("--from-tools-json", default=None, help="Offline MCP tools JSON path.")
    p_init.add_argument("--default-verdict", choices=("deny", "require_approval"), default="deny")
    p_init.add_argument("--format", choices=("json", "yaml"), default="json")
    p_init.add_argument("--output", default=None, help="Write Policy Document to path.")
    p_init.add_argument("--force", action="store_true", help="Overwrite existing --output file.")
    p_init.add_argument("--include-resources", action="store_true", help="Include resources stub.")
    p_init.add_argument("--include-prompts", action="store_true", help="Include prompts stub.")
    p_init.add_argument("--no-schema-hashes", action="store_true", help="Omit schema_sha256.")
    p_init.add_argument("--scrub-env", action="store_true", help="Scrub live subprocess env.")
    p_init.add_argument("--env-allowlist", action="append", default=None, metavar="KEY[,KEY...]")

    p_test = sub.add_parser(
        "test", help="Run Declarative Policy Test cases offline.", allow_abbrev=False
    )
    p_test.add_argument("--policy", required=True, help="Path to JSON or YAML Policy Document.")
    p_test.add_argument("--cases", required=True, help="Path to JSON or YAML test cases file.")
    p_test.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON report.")

    p_cov = sub.add_parser(
        "coverage",
        help="Audit tool/surface mapping, schema_sha256 drift, and unsupported schema keywords.",
        description=(
            "Compares tool/surface mapping, arg-name additions/removals, unsupported JSON Schema "
            "keywords, and per-tool schema_sha256 digests of inputSchema only (tool-level "
            "description, annotations, and outputSchema are not hashed). Legacy rules without "
            "schema_sha256 compare arg names and unsupported keywords only; resource templates "
            "and prompt args are not compared; raw-array tools JSON omits surface data."
        ),
        allow_abbrev=False,
    )
    p_cov.add_argument("--policy", required=True, help="Path to JSON or YAML Policy Document.")
    p_cov.add_argument("--from-tools-json", default=None, help="Offline MCP tools JSON path.")
    p_cov.add_argument("--json", dest="as_json", action="store_true", help="Emit canonical JSON.")
    p_cov.add_argument("--strict", action="store_true", help="Exit 1 on unmapped/stale/drift.")
    p_cov.add_argument("--include-resources", action="store_true", help="Check resource coverage.")
    p_cov.add_argument("--include-prompts", action="store_true", help="Check prompt coverage.")
    return parser


def _split_mcp_proxy_argv(raw_argv: Sequence[str]) -> tuple[list[str], bool, tuple[str, ...]]:
    argv_list = list(raw_argv)
    if argv_list and argv_list[0] in ("mcp-proxy", "init", "coverage"):
        rest = argv_list[1:]
        if "--" in rest:
            idx = rest.index("--")
            return [argv_list[0], *rest[:idx]], True, tuple(rest[idx + 1 :])
    return argv_list, False, ()


def _redirect_stream_to_devnull(stream: object) -> None:
    fileno = getattr(stream, "fileno", None)
    if not callable(fileno):
        return
    try:
        fd: object = fileno()
        if not isinstance(fd, int) or isinstance(fd, bool) or fd < 0:
            return
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(devnull_fd, fd)
        finally:
            os.close(devnull_fd)
    except (OSError, ValueError):
        return


def _main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    flag_argv, has_sep, upstream_argv = _split_mcp_proxy_argv(raw_argv)
    parsed_args: argparse.Namespace | None = None
    try:
        parser = build_parser()
        parsed_args = parser.parse_args(flag_argv)
        if parsed_args.command == "validate":
            return _run_validate(parsed_args)
        if parsed_args.command == "simulate":
            return _run_simulate(parsed_args)
        if parsed_args.command == "mcp-proxy":
            return _run_mcp_proxy(parsed_args, has_sep=has_sep, upstream_argv=upstream_argv)
        if parsed_args.command == "mcp-http-proxy":
            return _dispatch_mcp_http_proxy(parsed_args)
        if parsed_args.command == "init":
            return _run_init(parsed_args, has_sep=has_sep, upstream_argv=upstream_argv)
        if parsed_args.command == "test":
            return _run_test(parsed_args)
        if parsed_args.command == "coverage":
            return _run_coverage(parsed_args, has_sep=has_sep, upstream_argv=upstream_argv)
        raise ValueError(f"Unsupported command: {parsed_args.command!r}")
    except (_StreamWriteError, BrokenPipeError):
        raise
    except SystemExit as exc:
        return 0 if exc.code in (None, 0) else 2
    except Exception as exc:
        first_pos = next((t for t in flag_argv if not t.startswith("-")), None)
        command = (
            cast(str | None, getattr(parsed_args, "command", None))
            if parsed_args is not None
            else first_pos
        )
        as_json = (
            False
            if command in ("mcp-proxy", "mcp-http-proxy", "init")
            else (
                bool(getattr(parsed_args, "as_json", False))
                if parsed_args is not None
                else ("--json" in flag_argv)
            )
        )
        policy_path = (
            str(parsed_args.policy)
            if parsed_args is not None and hasattr(parsed_args, "policy")
            else None
        )
        cases_path = (
            str(parsed_args.cases)
            if parsed_args is not None and hasattr(parsed_args, "cases")
            else None
        )
        return _emit_error(
            exc, as_json=as_json, command=command, policy_path=policy_path, cases_path=cases_path
        )


def main(argv: Sequence[str] | None = None) -> int:
    """Console script entrypoint for the tiergate Policy CLI."""
    try:
        rc = _main(argv)
        for stream in (sys.stdout, sys.stderr):
            if stream is not None:
                stream.flush()
        return rc
    except OSError:
        for stream in (sys.stdout, sys.stderr):
            if stream is not None:
                try:
                    stream.flush()
                except OSError:
                    _redirect_stream_to_devnull(stream)
        return 2


__all__ = ["CliUsageError", "McpProxyConfig", "build_parser", "main"]
