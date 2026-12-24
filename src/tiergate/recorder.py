"""Sanitizing Cassette recorder and recursive credential scanner."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

from pydantic import BaseModel

from tiergate.cassette import (
    Cassette,
    CassetteEntry,
    CassetteFault,
    FaultKind,
    compute_payload_hash,
)
from tiergate.models import JsonValue, ToolCall
from tiergate.provider import (
    ProviderClient,
    ProviderMalformedJsonError,
    ProviderRateLimitError,
    ProviderResponse,
    StageRequest,
)

_REDACTED = "[REDACTED]"
_SAFE_REDACTED = frozenset(
    {_REDACTED, "[REDACTED_API_KEY]", "[REDACTED_PRIVATE_KEY]", f"Bearer {_REDACTED}"}
)
_AIZA_RE = re.compile(r"AIza[0-9A-Za-z_-]{10,}")
_BEARER_RE = re.compile(r"(?i)\bBearer\s+(?!\[REDACTED\])[A-Za-z0-9._~+/=-]{4,}")
_PRIV_BLK_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
)
_PRIV_HDR_RE = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")
_INLINE_HDR_RE = re.compile(
    r"(?i)\b(authorization|x-(?:goog-)?api-key|api[_-]?key|gemini_api_key|"
    r"client_secret|access_token|secret|token)(\s*[:=]\s*)([^\s,}\"']+)"
)
_SENSITIVE_KEY_RE = re.compile(
    r"^(?:authorization|x-(?:goog-)?api-key|api[_-]?key|apikey|gemini_api_key|"
    r"secret|token|(?:access|refresh|id|auth|bearer)_token|client_secret|"
    r"private_key|passw(?:or)?d|credentials?|(?:set-)?cookie)$"
    r"|(?:[_-](?:secret|api[_-]?key|token|password))$",
    re.IGNORECASE,
)


class SecretLeakError(RuntimeError):
    """Raised fail-closed when a secret or sensitive credential is detected in Cassette data."""


def _is_sensitive_key(key: str) -> bool:
    return _SENSITIVE_KEY_RE.search(key.strip()) is not None


def _effective_secrets(extra: Sequence[str]) -> tuple[str, ...]:
    items = [s for s in extra if s]
    if (env_key := os.environ.get("GEMINI_API_KEY", "").strip()) and env_key not in items:
        items.append(env_key)
    return tuple(sorted(set(items), key=len, reverse=True))


def sanitize_text(text: str, *, active_secrets: Sequence[str] = ()) -> str:
    """Redact active keys, API keys, Bearer tokens, private keys, and auth headers."""
    out = text
    for secret in _effective_secrets(active_secrets):
        out = out.replace(secret, _REDACTED)
    out = _PRIV_HDR_RE.sub(
        "[REDACTED_PRIVATE_KEY]", _PRIV_BLK_RE.sub("[REDACTED_PRIVATE_KEY]", out)
    )
    out = _BEARER_RE.sub(f"Bearer {_REDACTED}", _AIZA_RE.sub("[REDACTED_API_KEY]", out))
    return _INLINE_HDR_RE.sub(
        lambda m: (
            m.group(0)
            if m.group(3) in _SAFE_REDACTED or m.group(3).lower() == "bearer"
            else f"{m.group(1)}{m.group(2)}{_REDACTED}"
        ),
        out,
    )


def sanitize_value(value: object, *, active_secrets: Sequence[str] = ()) -> object:
    """Recursively sanitize strings, mappings, lists, and tuples before serialization."""
    secrets = _effective_secrets(active_secrets)
    if isinstance(value, str):
        return sanitize_text(value, active_secrets=secrets)
    if isinstance(value, Mapping):
        return {
            str(k): _REDACTED
            if _is_sensitive_key(str(k))
            else sanitize_value(v, active_secrets=secrets)
            for k, v in cast(Mapping[object, object], value).items()
        }
    if isinstance(value, list):
        return [sanitize_value(v, active_secrets=secrets) for v in cast(list[object], value)]
    if isinstance(value, tuple):
        return tuple(
            sanitize_value(v, active_secrets=secrets) for v in cast(tuple[object, ...], value)
        )
    return value


def scan_for_secrets(value: object, *, forbidden_secrets: Sequence[str] = ()) -> tuple[str, ...]:
    """Recursively scan text, JSON containers, or Pydantic models for leaked credentials."""
    secrets, findings = _effective_secrets(forbidden_secrets), list[str]()

    def _scan(node: object, path: str) -> None:
        if isinstance(node, BaseModel):
            _scan(node.model_dump(mode="json"), path)
        elif isinstance(node, str):
            checks = (
                (any(s in node for s in secrets), "[active-secret] active API key"),
                (bool(_AIZA_RE.search(node)), "[google-api-key] AIza pattern"),
                (bool(_BEARER_RE.search(node)), "[bearer-token] unredacted Bearer"),
                (bool(_PRIV_HDR_RE.search(node)), "[private-key] private key header"),
            )
            findings.extend(f"{path}: {msg}" for hit, msg in checks if hit)
            for m in _INLINE_HDR_RE.finditer(node):
                if m.group(3) not in _SAFE_REDACTED and m.group(3).lower() != "bearer":
                    findings.append(f"{path}: [sensitive-header] unredacted {m.group(1)!r}")
        elif isinstance(node, Mapping):
            for k, v in cast(Mapping[object, object], node).items():
                ks = str(k)
                if _is_sensitive_key(ks):
                    if v not in _SAFE_REDACTED and v not in ("", None):
                        findings.append(f"{path}.{ks}: [sensitive-key] unredacted {ks!r}")
                else:
                    _scan(v, f"{path}.{ks}")
        elif isinstance(node, (list, tuple)):
            for idx, item in enumerate(cast(Sequence[object], node)):
                _scan(item, f"{path}[{idx}]")

    _scan(value, "$")
    return tuple(findings)


class CassetteRecorder:
    """ProviderClient wrapper that sanitizes every response/fault and writes clean Cassettes."""

    def __init__(
        self,
        *,
        provider: ProviderClient,
        cassette_id: str,
        source: str = "offline-stubbed",
        active_secrets: Sequence[str] = (),
    ) -> None:
        self._provider, self._cassette_id, self._source = provider, cassette_id, source
        self._active_secrets, self._entries = tuple(active_secrets), list[CassetteEntry]()

    @property
    def entry_count(self) -> int:
        return len(self._entries)

    def _append(
        self,
        req: StageRequest,
        p_hash: str,
        *,
        response: ProviderResponse | None = None,
        fault: CassetteFault | None = None,
    ) -> None:
        self._entries.append(
            CassetteEntry(
                scenario_id=req.scenario_id,
                stage=req.stage,
                tier=req.tier,
                model_id=req.model_id,
                payload_hash=p_hash,
                response=response,
                fault=fault,
            )
        )

    def invoke(self, request: StageRequest) -> ProviderResponse:
        p_hash, sec = compute_payload_hash(request.payload), self._active_secrets
        try:
            resp = self._provider.invoke(request)
        except ProviderRateLimitError as exc:
            msg = sanitize_text(str(exc), active_secrets=sec) or FaultKind.HTTP_429.value
            flt = CassetteFault(kind=FaultKind.HTTP_429, message=msg, latency_ms=exc.latency_ms)
            self._append(request, p_hash, fault=flt)
            raise
        except ProviderMalformedJsonError as exc:
            msg = sanitize_text(str(exc), active_secrets=sec) or FaultKind.MALFORMED_JSON.value
            raw = sanitize_text(exc.raw_text, active_secrets=sec)
            flt = CassetteFault(
                kind=FaultKind.MALFORMED_JSON, message=msg, raw_text=raw, latency_ms=exc.latency_ms
            )
            self._append(request, p_hash, fault=flt)
            raise
        clean = ProviderResponse(
            output=cast(dict[str, JsonValue], sanitize_value(resp.output, active_secrets=sec)),
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            latency_ms=resp.latency_ms,
            estimated_cost_usd=resp.estimated_cost_usd,
            tool_calls=tuple(
                ToolCall(
                    name=sanitize_text(c.name, active_secrets=sec),
                    arguments=cast(
                        dict[str, JsonValue], sanitize_value(c.arguments, active_secrets=sec)
                    ),
                )
                for c in resp.tool_calls
            ),
        )
        self._append(request, p_hash, response=clean)
        return clean

    def build_cassette(self) -> Cassette:
        cassette = Cassette(
            cassette_id=self._cassette_id, source=self._source, entries=tuple(self._entries)
        )
        if findings := scan_for_secrets(cassette, forbidden_secrets=self._active_secrets):
            raise SecretLeakError(f"Secret scan failed on recorded Cassette: {findings[0]}")
        return cassette

    def write_cassette(self, path: Path) -> Cassette:
        cassette = self.build_cassette()
        dumped = cassette.model_dump(mode="json", exclude_none=True)
        body = json.dumps(dumped, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)
        raw_json = f"{body}\n"
        if findings := scan_for_secrets(raw_json, forbidden_secrets=self._active_secrets):
            raise SecretLeakError(f"Secret scan failed on serialized JSON: {findings[0]}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(raw_json, encoding="utf-8")
        return cassette
