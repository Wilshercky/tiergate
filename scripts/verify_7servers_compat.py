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
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Mapping, Sequence
from contextlib import AsyncExitStack, suppress
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast

PINNED_COMMIT = "aeb33c4a7f9761f1428760579209344cbb7cb997"
SERVER_NAMES = ("everything", "fetch", "filesystem", "git", "memory", "sequentialthinking", "time")
PROXY_RESOURCE_DENIED_CODE = -32603
PROXY_RESOURCE_DENIED_MSG = "Resource denied by policy"
_PS_FMT = "pid=,ppid=,pgid=,command="


class VerifierSetupError(RuntimeError):
    """Raised on missing local build artifacts or required executables."""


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
    res_check: tuple[Mapping[str, Any], str, bool] | None = None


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
        if (uv := shutil.which("uv")) is None:
            raise VerifierSetupError(f"Missing {exe} and 'uv' not on PATH")
        return (uv, "--directory", str(pkg), "run", "--offline", f"mcp-server-{name}", *extra)
    node, entry = shutil.which("node"), root / "src" / name / "dist" / "index.js"
    if node is None:
        raise VerifierSetupError("'node' executable not found on PATH")
    if not entry.is_file():
        raise VerifierSetupError(f"Missing {entry}; run 'npm ci && npm run build --workspaces'")
    return (node, str(entry), *extra)


def _build_specs(root: Path, work: Path, url: str) -> list[ServerSpec]:
    sb, repo, git = (work / "sandbox").resolve(), work / "repo", shutil.which("git")
    if git is None:
        raise VerifierSetupError("'git' executable not found on PATH")
    ff = ("--ignore-robots-txt", "--allow-private-ips", "--allowed-hosts", "127.0.0.1")
    sp, rp = ServerSpec, str(repo)
    c_ev = _cmd(root, "nd", "everything")
    c_fe = _cmd(root, "py", "fetch", *ff, "--no-readability-js")
    c_fs = _cmd(root, "nd", "filesystem", str(sb))
    c_gt = _cmd(root, "py", "git", "--repository", rp)
    c_mm, c_sq = _cmd(root, "nd", "memory"), _cmd(root, "nd", "sequentialthinking")
    c_tm = _cmd(root, "py", "time", "--local-timezone=UTC")
    sb.mkdir(parents=True, exist_ok=True)
    repo.mkdir(parents=True, exist_ok=True)
    (sb / "hello.txt").write_text("hello from tiergate compat fixture\n", encoding="utf-8")
    (repo / "README.md").write_text("# compat repo\n", encoding="utf-8")
    g_env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    g_ops = (("init", "-q"), ("config", "user.email", "c@e.io"), ("config", "user.name", "TG"))
    for st in (*g_ops, ("add", "."), ("commit", "--no-verify", "-q", "-m", "init")):
        subprocess.run([git, *st], cwd=repo, env=g_env, check=True, timeout=20)  # noqa: S603
    sq = {"thought": "step", "nextThoughtNeeded": False, "thoughtNumber": 1, "totalThoughts": 1}
    ev_p = {"allowed_schemes": ["demo"], "allow_uri_prefixes": ["demo://resource/static"]}
    fs_p = {"allowed_schemes": ["file"], "allow_uri_prefixes": [f"file://{sb}"]}
    mm_p = {"allowed_schemes": ["memory"], "allow_uris": ["memory://knowledge-graph"]}
    ev_r = (ev_p, "demo://resource/static/..%2fsecret.txt", True)
    fs_r = (fs_p, f"file://{sb}/..%2fsecret.txt", False)
    mm_r = (mm_p, "memory://knowledge-graph/..%2f", False)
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


def _scan_ps(my_pid: int) -> tuple[list[tuple[int, int, int, str]], set[int]]:
    if (ps := shutil.which("ps")) is None:
        raise VerifierSetupError("'ps' not found on PATH; cannot verify orphan processes")
    try:
        res = subprocess.run(  # noqa: S603
            [ps, "-Ao", _PS_FMT],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        err_msg = " ".join(str(exc).split())
        raise VerifierSetupError(f"Failed to run 'ps' for orphan verification: {err_msg}") from exc
    if res.returncode != 0:
        detail = " ".join((res.stderr or "").split()) or f"exit code {res.returncode}"
        raise VerifierSetupError(f"'ps' failed during orphan verification: {detail}")
    out = res.stdout
    rows: list[tuple[int, int, int, str]] = []
    kids: dict[int, list[int]] = {}
    seen_self = False
    for ln in out.splitlines():
        parts = ln.strip().split(None, 3)
        if len(parts) != 4 or not all(p.isdigit() for p in parts[:3]):
            continue
        pid, ppid, pgid, cmd = int(parts[0]), int(parts[1]), int(parts[2]), parts[3]
        if pid == my_pid:
            seen_self = True
            continue
        if ppid == my_pid and _PS_FMT in cmd:
            continue
        rows.append((pid, ppid, pgid, cmd))
        kids.setdefault(ppid, []).append(pid)
    if not seen_self:
        raise VerifierSetupError("'ps' returned empty or incomplete process table")
    desc, st = set[int](), list(kids.get(my_pid, ()))
    while st:
        if (pid := st.pop()) not in desc:
            desc.add(pid)
            st.extend(kids.get(pid, ()))
    return rows, desc


def _snapshot_live(my_pid: int, tag: str, pids: set[int], pgids: set[int]) -> None:
    my_pgid = os.getpgrp()
    rows, desc = _scan_ps(my_pid)
    for pid, _ppid, pgid, cmd in rows:
        if pid in desc or (tag and tag in cmd):
            pids.add(pid)
            if pgid != my_pgid:
                pgids.add(pgid)


def _count_orphans(my_pid: int, pids: set[int], pgids: set[int], tag: str) -> int:
    my_pgid = os.getpgrp()
    rows, desc = _scan_ps(my_pid)
    return sum(
        pid in desc
        or pid in pids
        or (pgid != my_pgid and pgid in pgids)
        or (bool(tag) and tag in c)
        for pid, _ppid, pgid, c in rows
    )


def _cli(
    args: Sequence[str],
    env: Mapping[str, str],
    pids: set[int],
    pgids: set[int],
    tag: str = "",
) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, "-m", "tiergate.cli", *args]
    proc = subprocess.Popen(  # noqa: S603
        cmd,
        env=dict(env),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    pids.add(proc.pid)
    pgids.add(proc.pid)
    run_tag = tag or env.get("TIERGATE_COMPAT_RUN_TAG", "")
    done, lock = threading.Event(), threading.Lock()
    snap_pids, snap_pgids = set[int](), set[int]()
    snap_err: list[VerifierSetupError] = []
    my_pid = os.getpid()

    def _poll() -> None:
        while True:
            try:
                cur_pids, cur_pgids = set[int](), set[int]()
                _snapshot_live(my_pid, run_tag, cur_pids, cur_pgids)
                with lock:
                    snap_pids.update(cur_pids)
                    snap_pgids.update(cur_pgids)
            except VerifierSetupError as exc:
                with lock:
                    snap_err.append(exc)
                return
            if done.wait(0.03):
                return

    poller = threading.Thread(target=_poll, daemon=True)
    poller.start()
    try:
        out, err = proc.communicate(timeout=35)
    except subprocess.TimeoutExpired:
        with suppress(OSError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate(timeout=5)
        raise
    finally:
        done.set()
        poller.join(timeout=12.0)
        with lock:
            pids.update(snap_pids)
            pgids.update(snap_pgids)
            poll_err = snap_err[0] if snap_err else None
    if poll_err is not None:
        raise poll_err
    return subprocess.CompletedProcess(cmd, proc.returncode, out, err)


def _sdk() -> tuple[Any, Any, Any, Any, str]:
    m = importlib.import_module
    c, p, e = m("mcp.client.session"), m("mcp.client.stdio"), m("mcp.shared.exceptions")
    err = getattr(e, "MCPError", None) or getattr(e, "McpError", None)
    ver = importlib.metadata.version("mcp")
    return c.ClientSession, p.StdioServerParameters, p.stdio_client, err, ver


def _txt(res: Any) -> str:
    items = cast(Sequence[Any], getattr(res, "content", None) or ())
    return next((t for i in items if isinstance(t := getattr(i, "text", None), str)), "")


def _is_proxy_resource_denial(exc: BaseException, err_cls: Any) -> bool:
    if not isinstance(exc, err_cls):
        return False
    err = getattr(exc, "error", exc)
    code = getattr(err, "code", getattr(exc, "code", None))
    msg = getattr(err, "message", None) or str(exc)
    return code == PROXY_RESOURCE_DENIED_CODE and PROXY_RESOURCE_DENIED_MSG in str(msg)


async def _proxy(
    spec: ServerSpec,
    pol: Path,
    env: Mapping[str, str],
    tag: str,
    pids: set[int],
    pgids: set[int],
) -> tuple[int, bool | None, bool | None]:
    c_cls, p_cls, stdio_fn, err_cls, _ = _sdk()
    pa = ["-m", "tiergate.cli", "mcp-proxy", "--policy", str(pol), "--quarantine-responses", "--"]
    params = p_cls(command=sys.executable, args=[*pa, *spec.cmd], env=dict(env))
    stack = AsyncExitStack()
    try:
        async with asyncio.timeout(40.0):
            r, w = await stack.enter_async_context(stdio_fn(params, errlog=subprocess.DEVNULL))
            sess = await stack.enter_async_context(c_cls(r, w))
            await sess.initialize()
            _snapshot_live(os.getpid(), tag, pids, pgids)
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
            pos_ok: bool | None = None
            if spec.res_check is not None:
                _rpol, bad_uri, check_pos = spec.res_check
                if check_pos:
                    items = cast(
                        Sequence[Any], getattr(await sess.list_resources(), "resources", ())
                    )
                    ok_u = getattr(items[0], "uri", None) if items else None
                    _req(ok_u is not None, "pos uri")
                    _req(bool(getattr(await sess.read_resource(ok_u), "contents", ())), "pos read")
                    pos_ok = True
                uri_ok = False
                try:
                    await sess.read_resource(bad_uri)
                except Exception as exc:
                    uri_ok = _is_proxy_resource_denial(exc, err_cls)
                _req(uri_ok, f"{spec.name} bad_uri must fail with exact proxy policy denial")
            return len(listed), uri_ok, pos_ok
    finally:
        with suppress(TimeoutError, Exception):
            async with asyncio.timeout(5.0):
                await stack.aclose()


def _verify_one(
    spec: ServerSpec, work: Path, sdk_ver: str, tag: str, pids: set[int], pgids: set[int]
) -> dict[str, Any]:
    t0 = time.monotonic()
    env = {**os.environ, **(spec.env or {}), "TIERGATE_COMPAT_RUN_TAG": tag}
    env.pop("GEMINI_API_KEY", None)
    ip, pp = work / f"{spec.name}_init.json", work / f"{spec.name}_proxy.json"
    ri = _cli(["init", "--output", str(ip), "--force", "--", *spec.cmd], env, pids, pgids)
    _req(ri.returncode == 0, f"{spec.name} init: {ri.stderr}")
    rv = _cli(["validate", "--policy", str(ip), "--json"], env, pids, pgids)
    _req(rv.returncode == 0 and json.loads(rv.stdout).get("valid") is True, "validate")
    rc = _cli(
        ["coverage", "--policy", str(ip), "--strict", "--json", "--", *spec.cmd], env, pids, pgids
    )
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
    _req(_cli(["validate", "--policy", str(pp), "--json"], env, pids, pgids).returncode == 0, "val")
    ln, uok, pok = asyncio.run(_proxy(spec, pp, env, tag, pids, pgids))
    k1 = ("name", "sdk_version", "tool_count", "degraded_deny_count")
    ks = (*k1, "listed_tools_count", "uri_reject_ok", "resource_allow_ok", "elapsed_sec")
    tc, dc, dt = len(cov["covered_tools"]), len(cov["degraded_deny_tools"]), time.monotonic() - t0
    vs: tuple[Any, ...] = (spec.name, sdk_ver, tc, dc, ln, uok, pok, round(dt, 2))
    return dict(zip(ks, vs, strict=True))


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
    tag, pids, pgids = f"tiergate-7s-{uuid.uuid4().hex[:10]}", set[int](), set[int]()
    srv, url = _start_loopback()
    res: list[dict[str, Any]] = []
    orphans, setup_err = 0, cast(str | None, None)
    try:
        with tempfile.TemporaryDirectory(prefix=f"{tag}-") as tmp:
            for spec in _build_specs(sdir, Path(tmp), url):
                r = _verify_one(spec, Path(tmp), sdk_ver, tag, pids, pgids)
                res.append(r)
                if not args.as_json:
                    u = "n/a" if r["uri_reject_ok"] is None else "PASS"
                    pos = "n/a" if r["resource_allow_ok"] is None else "PASS"
                    t, d, ln = r["tool_count"], r["degraded_deny_count"], r["listed_tools_count"]
                    print(f"[PASS] {r['name']:18s} t={t:2d} d={d} l={ln:2d} uri={u} pos={pos}")
    except VerifierSetupError as exc:
        setup_err = str(exc)
    finally:
        srv.shutdown()
        srv.server_close()
        time.sleep(0.2)
        try:
            orphans = _count_orphans(os.getpid(), pids, pgids, tag)
        except VerifierSetupError as exc:
            if setup_err is None:
                setup_err = str(exc)
        else:
            if orphans != 0:
                print(f"Error: {orphans} orphan child process(es) still alive", file=sys.stderr)
    if setup_err is not None:
        print(f"Error: {setup_err}", file=sys.stderr)
        return 2
    if orphans != 0:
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
