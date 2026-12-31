#!/usr/bin/env python3
"""Opt-in offline 7-reference-server MCP compatibility & security verifier for TierGate."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from contextlib import AsyncExitStack, suppress
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast

PINNED_COMMIT = "aeb33c4a7f9761f1428760579209344cbb7cb997"
SERVER_NAMES = ("everything", "fetch", "filesystem", "git", "memory", "sequentialthinking", "time")


def _fs(items: Sequence[tuple[str, str, bool, int | None]]) -> dict[str, Any]:
    return {
        k: {"type": t, **({} if r else {"required": False}), **({} if g is None else {"ge": g})}
        for k, t, r, g in items
    }


_F_DEF = (("url", "str", True, None), ("max_length", "int", False, None))
_F_OPT = (("start_index", "int", False, None), ("raw", "bool", False, None))
_FETCH_S = _fs((*_F_DEF, *_F_OPT))
_S1 = (("thought", "str", True, None), ("nextThoughtNeeded", "bool", True, None))
_S2 = (("thoughtNumber", "int", True, 1), ("totalThoughts", "int", True, 1))
_S3 = (("isRevision", "bool", False, None), ("revisesThought", "int", False, 1))
_S4 = (("branchFromThought", "int", False, 1), ("branchId", "str", False, None))
_SEQ_S = _fs((*_S1, *_S2, *_S3, *_S4, ("needsMoreThoughts", "bool", False, None)))


@dataclass(frozen=True)
class ServerSpec:
    name: str
    cmd: tuple[str, ...]
    allow_tool: str
    allow_args: Mapping[str, Any]
    deny_tool: str
    env: Mapping[str, str] | None = None
    schema: Mapping[str, Any] | None = None
    approval: tuple[str, Mapping[str, Any]] | None = None
    res_check: tuple[Mapping[str, Any], str] | None = None


def _req(cond: object, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _start_loopback() -> tuple[ThreadingHTTPServer, str]:
    class _H(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            b = b"<html><body><h1>TierGate Local Loopback Fixture</h1></body></html>"
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def log_message(self, format: str, *args: Any) -> None:
            _ = (format, args)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/fixture"


def _cmd(root: Path, kind: str, name: str, *extra: str) -> tuple[str, ...]:
    if kind == "py":
        pkg = root / "src" / name
        if (exe := pkg / ".venv" / "bin" / f"mcp-server-{name}").is_file():
            return (str(exe), *extra)
        _req((uv := shutil.which("uv")) is not None, f"Missing {exe} and 'uv' not on PATH")
        return (str(uv), "--directory", str(pkg), "run", "--offline", f"mcp-server-{name}", *extra)
    node, entry = shutil.which("node"), root / "src" / name / "dist" / "index.js"
    _req(node is not None and entry.is_file(), f"Missing node or {entry}")
    return (str(node), str(entry), *extra)


def _build_specs(root: Path, work: Path, url: str) -> list[ServerSpec]:
    sb, repo, git = (work / "sandbox").resolve(), work / "repo", shutil.which("git")
    _req(git is not None, "'git' not on PATH")
    sb.mkdir(parents=True, exist_ok=True)
    repo.mkdir(parents=True, exist_ok=True)
    (sb / "hello.txt").write_text("hello from tiergate compat fixture\n", encoding="utf-8")
    (repo / "README.md").write_text("# compat repo\n", encoding="utf-8")
    g_ops = (("init", "-q"), ("config", "user.email", "c@e.io"), ("config", "user.name", "TG"))
    for st in (*g_ops, ("add", "."), ("commit", "-q", "-m", "init")):
        subprocess.run([str(git), *st], cwd=repo, check=True, timeout=20)  # noqa: S603
    ff = ("--ignore-robots-txt", "--allow-private-ips", "--allowed-hosts", "127.0.0.1")
    sq = {"thought": "step", "nextThoughtNeeded": False, "thoughtNumber": 1, "totalThoughts": 1}
    ev_p = {"allowed_schemes": ["demo"], "allow_uri_prefixes": ["demo://resource/static"]}
    fs_p = {"allowed_schemes": ["file"], "allow_uri_prefixes": [f"file://{sb}"]}
    mm_p = {"allowed_schemes": ["memory"], "allow_uris": ["memory://knowledge-graph"]}
    ev_r = (ev_p, "demo://resource/static/..%2fsecret.txt")
    fs_r, mm_r = (fs_p, f"file://{sb}/..%2fsecret.txt"), (mm_p, "memory://knowledge-graph/..%2f")
    sp, rp = ServerSpec, str(repo)
    c_ev = _cmd(root, "nd", "everything")
    c_fe = _cmd(root, "py", "fetch", *ff, "--no-readability-js")
    c_fs = _cmd(root, "nd", "filesystem", str(sb))
    c_gt = _cmd(root, "py", "git", "--repository", rp)
    c_mm, c_sq = _cmd(root, "nd", "memory"), _cmd(root, "nd", "sequentialthinking")
    c_tm = _cmd(root, "py", "time", "--local-timezone=UTC")
    ev_ap, gt_ap = ("get-sum", {"a": 2, "b": 3}), ("git_commit", {"repo_path": rp, "message": "x"})
    fs_ap = ("write_file", {"path": str(sb / "x.txt"), "content": "x"})
    m_env = {"MEMORY_FILE_PATH": str(work / "memory.jsonl")}
    fs_a, fe_a, gt_a = {"path": str(sb / "hello.txt")}, {"url": url, "raw": True}, {"repo_path": rp}
    return [
        sp("everything", c_ev, "echo", {"message": "ok"}, "get-env", None, None, ev_ap, ev_r),
        sp("fetch", c_fe, "fetch", fe_a, "undeclared_blocked", None, _FETCH_S),
        sp("filesystem", c_fs, "read_text_file", fs_a, "delete_file", None, None, fs_ap, fs_r),
        sp("git", c_gt, "git_status", gt_a, "git_reset", None, None, gt_ap),
        sp("memory", c_mm, "read_graph", {}, "delete_entities", m_env, None, None, mm_r),
        sp("sequentialthinking", c_sq, "sequentialthinking", sq, "undeclared", None, _SEQ_S),
        sp("time", c_tm, "get_current_time", {"timezone": "UTC"}, "convert_time"),
    ]


def _cli(args: Sequence[str], env: Mapping[str, str]) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, "-m", "tiergate.cli", *args]
    return subprocess.run(cmd, env=dict(env), capture_output=True, text=True, timeout=35)  # noqa: S603


def _sdk() -> tuple[Any, Any, Any, Any, str]:
    m = importlib.import_module
    c, p, e = m("mcp.client.session"), m("mcp.client.stdio"), m("mcp.shared.exceptions")
    err = getattr(e, "MCPError", None) or getattr(e, "McpError", None)
    ver = importlib.metadata.version("mcp")
    return c.ClientSession, p.StdioServerParameters, p.stdio_client, err, ver


def _txt(res: Any) -> str:
    items = cast(Sequence[Any], getattr(res, "content", None) or ())
    return next((t for i in items if isinstance(t := getattr(i, "text", None), str)), "")


async def _proxy(spec: ServerSpec, pol: Path, env: Mapping[str, str]) -> tuple[int, bool | None]:
    c_cls, p_cls, stdio_fn, err_cls, _ = _sdk()
    pa = ["-m", "tiergate.cli", "mcp-proxy", "--policy", str(pol), "--quarantine-responses", "--"]
    params = p_cls(command=sys.executable, args=[*pa, *spec.cmd], env=dict(env))
    stack = AsyncExitStack()
    try:
        async with asyncio.timeout(40.0):
            r, w = await stack.enter_async_context(stdio_fn(params, errlog=subprocess.DEVNULL))
            sess = await stack.enter_async_context(c_cls(r, w))
            await sess.initialize()
            listed = {getattr(t, "name", "") for t in getattr(await sess.list_tools(), "tools", [])}
            _req(spec.allow_tool in listed and spec.deny_tool not in listed, f"{spec.name} list")
            ar = await sess.call_tool(spec.allow_tool, dict(spec.allow_args))
            _req(not getattr(ar, "isError", getattr(ar, "is_error", False)), f"{spec.name} allow")
            _req("UNTRUSTED_TOOL_OUTPUT" in _txt(ar), f"{spec.name} quarantine")
            dr = await sess.call_tool(spec.deny_tool, {})
            _req(bool(getattr(dr, "isError", getattr(dr, "is_error", False))), f"{spec.name} deny")
            _req(json.loads(_txt(dr)).get("tiergate_blocked") is True, f"{spec.name} deny json")
            if spec.approval is not None:
                ap_r = await sess.call_tool(spec.approval[0], dict(spec.approval[1]))
                ap = json.loads(_txt(ap_r))
                _req(ap.get("tiergate_blocked") and ap.get("verdict") == "require_approval", "appr")
            uri_ok: bool | None = None
            if spec.res_check is not None:
                uri_ok = False
                try:
                    await sess.read_resource(spec.res_check[1])
                except Exception as exc:
                    low, ks = str(exc).lower(), ("denied", "schema", "invalid")
                    uri_ok = isinstance(exc, err_cls) or any(k in low for k in ks)
                _req(uri_ok, f"{spec.name} bad_uri")
            return len(listed), uri_ok
    finally:
        with suppress(TimeoutError, Exception):
            async with asyncio.timeout(5.0):
                await stack.aclose()


def _verify_one(spec: ServerSpec, work: Path, sdk_ver: str) -> dict[str, Any]:
    t0, env = time.monotonic(), {**os.environ, **(spec.env or {})}
    env.pop("GEMINI_API_KEY", None)
    ip, pp = work / f"{spec.name}_init.json", work / f"{spec.name}_proxy.json"
    ri = _cli(["init", "--output", str(ip), "--force", "--", *spec.cmd], env)
    _req(ri.returncode == 0, f"{spec.name} init: {ri.stderr}")
    rv = _cli(["validate", "--policy", str(ip), "--json"], env)
    _req(rv.returncode == 0 and json.loads(rv.stdout).get("valid") is True, "validate")
    rc = _cli(["coverage", "--policy", str(ip), "--strict", "--json", "--", *spec.cmd], env)
    _req(rc.returncode == 0, f"{spec.name} cov: {rc.stdout} {rc.stderr}")
    cov = cast(dict[str, Any], json.loads(rc.stdout))
    _req(not (cov["unmapped_tools"] or cov["stale_tools"] or cov["schema_drift"]), "cov drift")
    doc = cast(dict[str, Any], json.loads(ip.read_text(encoding="utf-8")))
    rules = cast(dict[str, Any], doc["rules"])
    al_r = {"verdict": "allow", "args": dict(spec.schema)} if spec.schema is not None else None
    rules[spec.allow_tool] = al_r or {**rules[spec.allow_tool], "verdict": "allow"}
    for t_name, verd in (
        (spec.deny_tool, "deny"),
        (spec.approval[0] if spec.approval else "", "require_approval"),
    ):
        if t_name in rules:
            rules[t_name]["verdict"] = verd
    if spec.res_check is not None:
        doc["resources"] = dict(spec.res_check[0])
    pp.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    _req(_cli(["validate", "--policy", str(pp), "--json"], env).returncode == 0, "proxy val")
    ln, uok = asyncio.run(_proxy(spec, pp, env))
    k1 = ("name", "sdk_version", "tool_count", "degraded_deny_count")
    ks = (*k1, "listed_tools_count", "uri_reject_ok", "elapsed_sec")
    tc, dc, dt = len(cov["covered_tools"]), len(cov["degraded_deny_tools"]), time.monotonic() - t0
    vs: tuple[Any, ...] = (spec.name, sdk_ver, tc, dc, ln, uok, round(dt, 2))
    return dict(zip(ks, vs, strict=True))


def _count_descendants(pid0: int) -> int:
    if (ps := shutil.which("ps")) is None:
        return 0
    cmd = [ps, "-o", "pid=,ppid="]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout  # noqa: S603
    kids: dict[int, list[int]] = {}
    for ln in out.splitlines():
        if len(p := ln.split()) == 2 and p[0].isdigit() and p[1].isdigit():
            kids.setdefault(int(p[1]), []).append(int(p[0]))
    seen, st = set[int](), list(kids.get(pid0, ()))
    while st:
        if (pid := st.pop()) not in seen:
            seen.add(pid)
            st.extend(kids.get(pid, ()))
    return len(seen)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Verify TierGate across 7 MCP reference servers.")
    p.add_argument("--servers-dir", default=os.environ.get("TIERGATE_MCP_SERVERS_DIR"))
    p.add_argument("--json", dest="as_json", action="store_true")
    args = p.parse_args(list(argv) if argv is not None else None)
    if not args.servers_dir:
        h = f"--servers-dir or TIERGATE_MCP_SERVERS_DIR ({PINNED_COMMIT})."
        print(f"Setup hint: {h}", file=sys.stderr)
        return 0
    if not ((sdir := Path(str(args.servers_dir)).resolve()) / "src").is_dir():
        print(f"Error: {sdir} missing src/ ({PINNED_COMMIT}).", file=sys.stderr)
        return 2
    try:
        _, _, _, _, sdk_ver = _sdk()
    except ImportError:
        print("Error: tiergate[mcp] is required.", file=sys.stderr)
        return 2
    srv, url = _start_loopback()
    res: list[dict[str, Any]] = []
    try:
        with tempfile.TemporaryDirectory(prefix="tiergate-7servers-") as tmp:
            for spec in _build_specs(sdir, Path(tmp), url):
                r = _verify_one(spec, Path(tmp), sdk_ver)
                res.append(r)
                if not args.as_json:
                    u = "n/a" if r["uri_reject_ok"] is None else "PASS"
                    t, d, ln = r["tool_count"], r["degraded_deny_count"], r["listed_tools_count"]
                    print(f"[PASS] {r['name']:18s} t={t:2d} d={d} l={ln:2d} uri={u}")
    finally:
        srv.shutdown()
        srv.server_close()
    time.sleep(0.2)
    if (orphans := _count_descendants(os.getpid())) != 0:
        print(f"Error: {orphans} orphan child process(es) still alive", file=sys.stderr)
        return 1
    ks = ("sdk_version", "pinned_commit", "passed", "total", "orphan_pids", "servers")
    vs = (sdk_ver, PINNED_COMMIT, len(res), len(SERVER_NAMES), orphans, res)
    if args.as_json:
        print(json.dumps(dict(zip(ks, vs, strict=True)), indent=2, sort_keys=True))
    else:
        print(f"SUMMARY: {len(res)}/{len(SERVER_NAMES)} PASS (mcp={sdk_ver}, orphans={orphans})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
