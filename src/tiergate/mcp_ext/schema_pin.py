"""Runtime schema_sha256 rug-pull enforcement for tiergate mcp-proxy."""

from __future__ import annotations

import asyncio
import hmac
from collections.abc import Iterable, Mapping
from contextlib import suppress
from types import MappingProxyType
from typing import Any, TextIO, cast

from tiergate import audit, guard, models
from tiergate.mcp_ext import surfaces as surf
from tiergate.policy_tools import compute_tool_schema_sha256

_MAX_PAGES, _VERIFY_TIMEOUT_S, _MISSING, _NM = 64, 10.0, object(), (None, None, None, None)
_AK, _V, _RC = audit.AuditEventKind, models.PolicyGateVerdict, models.PolicyReasonCode
_D, _GD, _sf = audit.REASON_CODE_DEFAULT_DETAILS, models.PolicyGateDecision, cast(Any, surf)
_DET = {
    "schema_drift": "Upstream tool inputSchema digest mismatch",
    "unhashable_schema": "Upstream tool inputSchema could not be hashed",
    "missing_tool": "Pinned tool missing from upstream tools/list",
    "duplicate_tool_name": "Duplicate pinned tool name in upstream tools/list",
    "pagination_error": "Upstream tools/list pagination failed verification",
    "upstream_error": "Upstream tools/list failed during schema verification",
    "upstream_timeout": "Upstream tools/list timed out during schema verification",
    "audit_latched": audit.DETAIL_AUDIT_LATCHED,
}


def _tools(res: Any) -> list[Any]:
    raw = _sf._attr(res, "tools")
    if not isinstance(raw, Iterable) or isinstance(raw, (str, bytes)):
        raise TypeError("list_tools result missing iterable 'tools'")
    return list(cast(Iterable[Any], raw))


def _hash_matches(tool: Any, expected: str) -> str | None:
    v = _sf._attr(tool, "inputSchema", _MISSING)
    raw = v if (v is not _MISSING and v is not None) else _sf._attr(tool, "input_schema")
    try:
        actual = compute_tool_schema_sha256(raw)
    except (ValueError, TypeError, RecursionError):
        return "unhashable_schema"
    return None if hmac.compare_digest(actual, expected) else "schema_drift"


class SchemaPinGuard:
    """Enforces policy tool_schema_hashes on tools/list and before every pinned tools/call."""

    def __init__(
        self,
        pins: Mapping[str, str],
        gate: Any,
        up: Any,
        sdk: Any,
        *,
        verify_timeout_seconds: float = _VERIFY_TIMEOUT_S,
        **kw: Any,
    ) -> None:
        t = verify_timeout_seconds
        if type(t) not in (int, float) or not (0.0 < t < float("inf")):
            raise ValueError("verify_timeout_seconds must be a positive finite number")
        self._pins: Mapping[str, str] = MappingProxyType(dict(pins))
        self._gate, self._guard, self._up, self._sdk = gate, gate._guard, up, sdk
        self._err, self._timeout = cast(TextIO | None, kw.get("err_stream")), float(t)

    @classmethod
    def from_bundle(
        cls, b: guard.PolicyBundle, gate: Any, up: Any, sdk: Any, err_stream: TextIO | None = None
    ) -> SchemaPinGuard | None:
        """Build a guard for non-DENY tools carrying schema_sha256, or return None."""
        p = {k: v for k, v in b.tool_schema_hashes.items() if b.tools.rules[k].verdict != _V.DENY}
        return cls(p, gate, up, sdk, err_stream=err_stream) if p else None

    def _log(self, name: object, reason: str) -> None:
        if self._err is not None:
            lbl = (_sf._strip_ctrl(name)[:256] if isinstance(name, str) else "") or "<invalid>"
            with suppress(OSError, ValueError, AttributeError):
                self._err.write(f"tiergate mcp-proxy: schema_sha256 failed for {lbl} ({reason})\n")
                self._err.flush()

    def _deny(self, s: Any, name: str, rc: models.PolicyReasonCode, reason: str) -> Any:
        self._log(name, reason)
        n = name if guard.is_clean_str(name) else "<invalid>"
        ok = self._guard._emit(s, _AK.POLICY_GATE, n, _V.DENY, rc, _NM, _DET[reason])
        erc = rc if ok else _RC.INTERNAL_ERROR
        dec = _GD(tool_name=n, verdict=_V.DENY, reason_code=erc, detail=_D[erc])
        return self._gate._blocked(guard.ToolPolicyDeniedError(dec))

    def filter_list_result(self, res: Any) -> Any:
        """Hide drifted, unhashable, or duplicated pinned tools from a tools/list page."""
        items = _tools(res)
        counts, logged, kept = dict[str, int](), set[str](), list[Any]()
        for t in items:
            if isinstance(tn := _sf._attr(t, "name"), str) and tn in self._pins:
                counts[tn] = counts.get(tn, 0) + 1
        for t in items:
            if not isinstance(tn := _sf._attr(t, "name"), str) or tn not in self._pins:
                kept.append(t)
            elif counts[tn] > 1:
                _ = tn not in logged and (logged.add(tn), self._log(tn, "duplicate_tool_name"))
            elif (why := _hash_matches(t, self._pins[tn])) is not None:
                self._log(tn, why)
            else:
                kept.append(t)
        return _sf._copy_clean(res, strip_extras=False, tools=kept)

    async def verify_before_call(self, name: Any) -> Any | None:
        """Verify pinned tool appears exactly once with matching schema_sha256 across all pages."""
        if not isinstance(name, str) or name not in self._pins:
            return None
        s, ep = self._guard._acquire()
        try:
            if self._guard._fc and s.err is not None:
                return self._deny(s, name, _RC.INTERNAL_ERROR, "audit_latched")
            hits, seen, cur, err = list[Any](), set[str](), cast(Any, None), "pagination_error"
            try:
                async with asyncio.timeout(self._timeout):
                    for _ in range(_MAX_PAGES):
                        p = _sf._pag_params(self._sdk, cur) if cur is not None else None
                        res = await (self._up.list_tools(params=p) if p else self._up.list_tools())
                        hits.extend(t for t in _tools(res) if _sf._attr(t, "name") == name)
                        if (nxt := _sf._get_dual(res, "next_cursor")) in (None, ""):
                            err = ""
                        if not err or not isinstance(nxt, str) or nxt in seen:
                            break
                        seen.add(cur := nxt)
            except asyncio.CancelledError:
                raise
            except TimeoutError:
                err = "upstream_timeout"
            except Exception:
                err = "upstream_error"
            if err:
                return self._deny(s, name, _RC.INTERNAL_ERROR, err)
            why = "duplicate_tool_name" if len(hits) > 1 else "missing_tool"
            if len(hits) == 1:
                why = _hash_matches(hits[0], self._pins[name])
            return None if why is None else self._deny(s, name, _RC.SCHEMA_VIOLATION, why)
        finally:
            self._guard._close_call(s, ep)
