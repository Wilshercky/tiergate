"""Runtime schema_sha256 rug-pull enforcement for tiergate mcp-proxy."""

from __future__ import annotations

import asyncio
import hmac
from collections.abc import Iterable, Mapping
from contextlib import suppress
from types import MappingProxyType
from typing import Any, TextIO, cast

from tiergate import audit as au
from tiergate import guard as gd
from tiergate import models as m
from tiergate.guard import is_clean_str
from tiergate.guard.surfaces import PolicyBundle
from tiergate.mcp_ext import surfaces as surf
from tiergate.policy_tools import compute_tool_schema_sha256

_MAX_PAGES, _MISSING, _NM = 64, object(), (None, None, None, None)
_AK, _V, _RC = au.AuditEventKind, m.PolicyGateVerdict, m.PolicyReasonCode
_D, _sf = au.REASON_CODE_DEFAULT_DETAILS, cast(Any, surf)
_DET = {
    "schema_drift": "Upstream tool inputSchema digest mismatch",
    "unhashable_schema": "Upstream tool inputSchema could not be hashed",
    "missing_tool": "Pinned tool missing from upstream tools/list",
    "duplicate_tool_name": "Duplicate pinned tool name in upstream tools/list",
    "pagination_error": "Upstream tools/list pagination failed verification",
    "upstream_error": "Upstream tools/list failed during schema verification",
    "audit_latched": au.DETAIL_AUDIT_LATCHED,
}


def _raw_schema(tool: Any) -> object:
    v = _sf._attr(tool, "inputSchema", _MISSING)
    return v if (v is not _MISSING and v is not None) else _sf._attr(tool, "input_schema")


def _hash_matches(raw: object, expected: str) -> str | None:
    try:
        actual = compute_tool_schema_sha256(raw)
    except (ValueError, TypeError, RecursionError):
        return "unhashable_schema"
    return None if hmac.compare_digest(actual, expected) else "schema_drift"


class SchemaPinGuard:
    """Enforces policy tool_schema_hashes on tools/list and before every pinned tools/call."""

    def __init__(self, pins: Mapping[str, str], gate: Any, up: Any, sdk: Any, **kw: Any) -> None:
        self._pins: Mapping[str, str] = MappingProxyType(dict(pins))
        self._gate, self._guard, self._up, self._sdk = gate, gate._guard, up, sdk
        self._err: TextIO | None = kw.get("err_stream")
        self._lock = asyncio.Lock()

    @classmethod
    def from_bundle(
        cls, b: PolicyBundle, gate: Any, up: Any, sdk: Any, err_stream: TextIO | None = None
    ) -> SchemaPinGuard | None:
        """Build a guard for non-DENY tools carrying schema_sha256, or return None."""
        rs = b.tools.rules
        pins = {k: v for k, v in b.tool_schema_hashes.items() if rs[k].verdict is not _V.DENY}
        return cls(pins, gate, up, sdk, err_stream=err_stream) if pins else None

    def _log(self, name: object, reason: str) -> None:
        if self._err is not None:
            lbl = (_sf._strip_ctrl(name)[:256] if isinstance(name, str) else "") or "<invalid>"
            with suppress(OSError, ValueError, AttributeError):
                self._err.write(f"tiergate mcp-proxy: schema_sha256 failed for {lbl} ({reason})\n")
                self._err.flush()

    def _deny(self, s: Any, name: str, rc: m.PolicyReasonCode, reason: str) -> Any:
        self._log(name, reason)
        n = name if is_clean_str(name) else "<invalid>"
        ok = self._guard._emit(s, _AK.POLICY_GATE, n, _V.DENY, rc, _NM, _DET[reason])
        erc = rc if ok else _RC.INTERNAL_ERROR
        dec = m.PolicyGateDecision(tool_name=n, verdict=_V.DENY, reason_code=erc, detail=_D[erc])
        return self._gate._blocked(gd.ToolPolicyDeniedError(dec))

    def filter_list_result(self, res: Any) -> Any:
        """Hide drifted, unhashable, or duplicated pinned tools from a tools/list page."""
        raw = _sf._attr(res, "tools")
        if not isinstance(raw, Iterable) or isinstance(raw, (str, bytes)):
            raise TypeError("list_tools result missing iterable 'tools'")
        counts, logged, kept = dict[str, int](), set[str](), list[Any]()
        items = list(cast(Iterable[Any], raw))
        for t in items:
            if isinstance(tn := _sf._attr(t, "name"), str) and tn in self._pins:
                counts[tn] = counts.get(tn, 0) + 1
        for t in items:
            tn = _sf._attr(t, "name")
            if not isinstance(tn, str) or tn not in self._pins:
                kept.append(t)
            elif counts[tn] > 1:
                _ = tn not in logged and (logged.add(tn), self._log(tn, "duplicate_tool_name"))
            elif (why := _hash_matches(_raw_schema(t), self._pins[tn])) is not None:
                self._log(tn, why)
            else:
                kept.append(t)
        return _sf._copy_clean(res, strip_extras=False, tools=kept)

    async def verify_before_call(self, name: Any) -> Any | None:
        """Verify pinned tool appears exactly once with matching schema_sha256 across all pages."""
        if not isinstance(name, str) or name not in self._pins:
            return None
        exp = self._pins[name]
        async with self._lock:
            s, ep = self._guard._acquire()
            try:
                if self._guard._fc and s.err is not None:
                    return self._deny(s, name, _RC.INTERNAL_ERROR, "audit_latched")
                hits, seen, cur = list[Any](), set[str](), cast(str | None, None)
                for _ in range(_MAX_PAGES):
                    try:
                        p = _sf._pag_params(self._sdk, cur) if cur is not None else None
                        res = await (self._up.list_tools(params=p) if p else self._up.list_tools())
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        return self._deny(s, name, _RC.INTERNAL_ERROR, "upstream_error")
                    raw = _sf._attr(res, "tools")
                    if not isinstance(raw, Iterable) or isinstance(raw, (str, bytes)):
                        return self._deny(s, name, _RC.INTERNAL_ERROR, "upstream_error")
                    for t in cast(Iterable[Any], raw):
                        if isinstance(tn := _sf._attr(t, "name"), str) and tn == name:
                            hits.append(t)
                    if (nxt := _sf._get_dual(res, "next_cursor")) in (None, ""):
                        break
                    if not isinstance(nxt, str) or nxt in seen:
                        return self._deny(s, name, _RC.INTERNAL_ERROR, "pagination_error")
                    seen.add(nxt)
                    cur = nxt
                else:
                    return self._deny(s, name, _RC.INTERNAL_ERROR, "pagination_error")
                if len(hits) != 1:
                    why = "missing_tool" if not hits else "duplicate_tool_name"
                    return self._deny(s, name, _RC.SCHEMA_VIOLATION, why)
                why = _hash_matches(_raw_schema(hits[0]), exp)
                return None if why is None else self._deny(s, name, _RC.SCHEMA_VIOLATION, why)
            finally:
                self._guard._close_call(s, ep)
