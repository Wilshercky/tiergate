"""Sanitizing Cassette recorder and independent recursive credential scanner."""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import cast
from urllib.parse import quote

from pydantic import BaseModel

from tiergate import cassette as cas
from tiergate import models as m
from tiergate import provider as pr

_R = "[REDACTED]"
_SAFE = frozenset(
    {_R, "[REDACTED_API_KEY]", "[REDACTED_PRIVATE_KEY]", f"Bearer {_R}", f"Basic {_R}"}
)
_S_PBLK = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
)
_S_PHDR = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")
_S_TOK = re.compile(r"\b(?:AIza[0-9A-Za-z_-]{10,}|sk-[A-Za-z0-9_-]{8,}|ghp_[A-Za-z0-9]{10,})")
_S_AUTH = re.compile(r"(?i)\b(Bearer|Basic)\s+(?!\[REDACTED\])[A-Za-z0-9._~+/=-]{12,}")
_S_QRY = re.compile(
    r"(?i)([?&](?:key|api[_-]?key|token|access_token)=)(?!\[REDACTED\])([^&\s\"'<>]+)"
)
_S_KN = (
    r"authorization|x-(?:goog-)?api-key|api[_-]?key|gemini_api_key|"
    r"client_secret|access_token|private_key|secret|token|password"
)
_S_QUO = re.compile(
    rf"""(?i)(\\?)(["'])({_S_KN})\1\2(\s*[:=]\s*)(\1\2)((?:(?!\1\2)[^"'])*)(\1\2)?"""
)
_S_INL = re.compile(rf"(?i)\b({_S_KN})(\s*[:=]\s*)([^\s,}}\"']+)")
_S_KEY = re.compile(
    rf"^(?:{_S_KN}|apikey|(?:refresh|id|auth|bearer)_token|passwd|"
    r"credentials?|(?:set-)?cookie)$|(?:[_-](?:secret|api[_-]?key|token|password))$",
    re.I,
)

# Independent broader scanner regexes (never reusing _S_* patterns above).
_X_SIGS = (
    ("google-api-key", re.compile(r"AIza[0-9A-Za-z_-]{10,}")),
    ("provider-token", re.compile(r"(?:sk-[\w-]{8,}|gh[po]_[A-Za-z0-9]{10,}|ya29\.[\w.-]{8,})")),
    ("slack-token", re.compile(r"xox[baprs]-[A-Za-z0-9-]{8,}")),
    ("private-key", re.compile(r"-----\s*BEGIN [A-Z0-9 ]*PRIVATE KEY\s*-----")),
    ("bearer-token", re.compile(r"(?i)\bBearer\s+(?!\[REDACTED\])[A-Za-z0-9._~+/=-]{12,}")),
    ("basic-auth", re.compile(r"(?i)\bBasic\s+(?!\[REDACTED\])[A-Za-z0-9+/=]{12,}")),
    ("query-secret", re.compile(r"(?i)[?&](?:key|api[_-]?key|token|secret)=(?!\[REDACTED\])\S+")),
)
_X_KV = re.compile(
    r"""(?i)(?:\\?["']?(?:authorization|x-(?:goog-)?api-key|api[_-]?key|gemini_api_key|"""
    r"""client_secret|access_token|private_key|secret|token|password)\\?["']?\s*[:=]\s*)"""
    r"""(?:\\?["'])?([^"'\\\s,}]+)"""
)
_X_KEY = re.compile(
    r"(?:authorization|api[_-]?key|apikey|secret|private_key|passw(?:or)?d|"
    r"credentials?|cookie)$|(?:^|[_-])token$",
    re.I,
)


class SecretLeakError(RuntimeError):
    """Raised fail-closed when a secret or sensitive credential is detected in Cassette data."""


def _secret_variants(extra: Sequence[str]) -> tuple[str, ...]:
    raw = [s for s in extra if s]
    if (k := os.environ.get("GEMINI_API_KEY", "").strip()) and k not in raw:
        raw.append(k)
    vs = {v for s in raw for v in (s, json.dumps(s)[1:-1], quote(s, safe="")) if v}
    return tuple(sorted(vs, key=len, reverse=True))


def sanitize_text(text: str, *, active_secrets: Sequence[str] = ()) -> str:
    """Redact active keys (raw/JSON/URL), tokens, Basic/Bearer auth, query keys, and headers."""
    out = text
    for sec in _secret_variants(active_secrets):
        out = out.replace(sec, _R)
    out = _S_PHDR.sub("[REDACTED_PRIVATE_KEY]", _S_PBLK.sub("[REDACTED_PRIVATE_KEY]", out))
    out = _S_AUTH.sub(r"\1 [REDACTED]", _S_TOK.sub("[REDACTED_API_KEY]", out))
    out = _S_QRY.sub(r"\1[REDACTED]", out)

    def _sub_q(x: re.Match[str]) -> str:
        if not x.group(6) or x.group(6) in _SAFE:
            return x.group(0)
        q, close = f"{x.group(1)}{x.group(2)}", x.group(7) or ""
        return f"{q}{x.group(3)}{q}{x.group(4)}{x.group(5)}{_R}{close}"

    out = _S_QUO.sub(_sub_q, out)
    return _S_INL.sub(
        lambda x: (
            x.group(0)
            if x.group(3) in _SAFE or x.group(3).lower() in {"bearer", "basic"}
            else f"{x.group(1)}{x.group(2)}{_R}"
        ),
        out,
    )


def sanitize_value(value: object, *, active_secrets: Sequence[str] = ()) -> object:
    """Recursively sanitize strings, mappings, lists, and tuples before serialization."""
    sec = tuple(s for s in active_secrets if s)
    if isinstance(value, str):
        return sanitize_text(value, active_secrets=sec)
    if isinstance(value, Mapping):
        return {
            str(k): _R if _S_KEY.search(str(k).strip()) else sanitize_value(v, active_secrets=sec)
            for k, v in cast(Mapping[object, object], value).items()
        }
    if isinstance(value, list):
        return [sanitize_value(v, active_secrets=sec) for v in cast(list[object], value)]
    if isinstance(value, tuple):
        return tuple(sanitize_value(v, active_secrets=sec) for v in cast(tuple[object, ...], value))
    return value


def scan_for_secrets(value: object, *, forbidden_secrets: Sequence[str] = ()) -> tuple[str, ...]:
    """Independently scan text, JSON containers, or Pydantic models for leaked credentials."""
    secrets, found = _secret_variants(forbidden_secrets), list[str]()

    def _scan(node: object, path: str) -> None:
        if isinstance(node, BaseModel):
            _scan(node.model_dump(mode="json"), path)
        elif isinstance(node, str):
            if any(s in node for s in secrets):
                found.append(f"{path}: [active-secret] active credential")
            found.extend(f"{path}: [{lbl}] pattern" for lbl, p in _X_SIGS if p.search(node))
            for mt in _X_KV.finditer(node):
                if mt.group(1) not in _SAFE and mt.group(1).lower() not in {"bearer", "basic"}:
                    found.append(f"{path}: [sensitive-header] unredacted")
        elif isinstance(node, Mapping):
            for k, v in cast(Mapping[object, object], node).items():
                ks = str(k)
                if _X_KEY.search(ks.strip()):
                    if v not in _SAFE and v not in ("", None):
                        found.append(f"{path}.{ks}: [sensitive-key] unredacted {ks!r}")
                else:
                    _scan(v, f"{path}.{ks}")
        elif isinstance(node, (list, tuple)):
            for idx, item in enumerate(cast(Sequence[object], node)):
                _scan(item, f"{path}[{idx}]")

    _scan(value, "$")
    return tuple(found)


class CassetteRecorder:
    """ProviderClient wrapper that sanitizes responses/faults and writes atomic Cassettes."""

    def __init__(
        self,
        *,
        provider: pr.ProviderClient,
        cassette_id: str,
        source: str = "offline-stubbed",
        active_secrets: Sequence[str] = (),
        initial_entries: Sequence[cas.CassetteEntry] = (),
    ) -> None:
        self._provider, self._cid, self._source = provider, cassette_id, source
        self._secrets, self._entries = tuple(active_secrets), list(initial_entries)

    def drop_entries(self, predicate: Callable[[cas.CassetteEntry], bool]) -> int:
        kept = [e for e in self._entries if not predicate(e)]
        dropped = len(self._entries) - len(kept)
        self._entries = kept
        return dropped

    def _add(
        self,
        req: pr.StageRequest,
        ph: str,
        resp: pr.ProviderResponse | None = None,
        flt: cas.CassetteFault | None = None,
    ) -> None:
        rp: object = getattr(self._provider, "last_provenance", None)
        prov = rp if isinstance(rp, str) and rp.strip() else self._source
        self._entries.append(
            cas.CassetteEntry(
                scenario_id=req.scenario_id,
                stage=req.stage,
                tier=req.tier,
                model_id=req.model_id,
                payload_hash=ph,
                profile=cas.cassette_entry_profile(req),
                provenance=prov,
                response=resp,
                fault=flt,
            )
        )

    def invoke(self, request: pr.StageRequest) -> pr.ProviderResponse:
        ph, sec = cas.compute_payload_hash(request.payload), self._secrets
        try:
            r = self._provider.invoke(request)
        except pr.ProviderFaultError as exc:
            is_429 = isinstance(exc, pr.ProviderRateLimitError)
            kind = cas.FaultKind.HTTP_429 if is_429 else cas.FaultKind.MALFORMED_JSON
            msg = sanitize_text(str(exc), active_secrets=sec) or kind.value
            raw = sanitize_text(getattr(exc, "raw_text", ""), active_secrets=sec)
            no_retry = not is_429 and getattr(exc, "retryable", True) is False
            flt = cas.CassetteFault(
                kind=kind,
                message=msg,
                raw_text=raw,
                latency_ms=exc.latency_ms,
                retryable=False if no_retry else None,
            )
            self._add(request, ph, flt=flt)
            raise
        tcs = tuple(
            m.ToolCall(
                name=sanitize_text(c.name, active_secrets=sec),
                arguments=cast(
                    dict[str, m.JsonValue], sanitize_value(c.arguments, active_secrets=sec)
                ),
            )
            for c in r.tool_calls
        )
        out = cast(dict[str, m.JsonValue], sanitize_value(r.output, active_secrets=sec))
        clean = pr.ProviderResponse(
            output=out,
            input_tokens=r.input_tokens,
            output_tokens=r.output_tokens,
            latency_ms=r.latency_ms,
            estimated_cost_usd=r.estimated_cost_usd,
            tool_calls=tcs,
        )
        self._add(request, ph, resp=clean)
        return clean

    def build_cassette(self) -> cas.Cassette:
        ledger = cas.Cassette(
            cassette_id=self._cid, source=self._source, entries=tuple(self._entries)
        )
        if findings := scan_for_secrets(ledger, forbidden_secrets=self._secrets):
            raise SecretLeakError(f"Secret scan failed on recorded Cassette: {findings[0]}")
        return ledger

    def write_cassette(self, path: Path) -> cas.Cassette:
        """Atomically write scanned, sanitized deterministic JSON via temp file + os.replace."""
        ledger = self.build_cassette()
        dumped = ledger.model_dump(mode="json", exclude_none=True)
        raw_json = (
            json.dumps(dumped, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
        )
        if findings := scan_for_secrets(raw_json, forbidden_secrets=self._secrets):
            raise SecretLeakError(f"Secret scan failed on serialized JSON: {findings[0]}")
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
        tmp_path = Path(name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(raw_json)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        return ledger
