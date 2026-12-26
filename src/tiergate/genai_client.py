"""Native google-genai ProviderClient with personal-key, schema, retry, and spend guards."""

from __future__ import annotations

import json
import math
import os
import secrets
import threading
import time
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import cast
from urllib.parse import urlparse

from google import genai
from google.genai import errors as ge
from google.genai import types as gt
from pydantic import BaseModel, ConfigDict

from tiergate import models as m
from tiergate import policy as pol
from tiergate import provider as pr

MAX_RECORDING_SPEND_CAP_USD, DEFAULT_MAX_OUTPUT_TOKENS, DEFAULT_TIMEOUT_MS = 10.0, 8192, 60_000
_AI_STUDIO_HOST = "generativelanguage.googleapis.com"
_RETRYABLE = frozenset({429, 500, 502, 503, 504})
_LVL = ("minimal", "low", "medium", "high", "xhigh")
_LEVELS = MappingProxyType({k: gt.ThinkingLevel(k.upper()) for k in _LVL})
_T, _TL = m.Tier, gt.ThinkingLevel
_THINKING = MappingProxyType({_T.FAST: _TL.MINIMAL, _T.BALANCED: _TL.LOW, _T.FRONTIER: _TL.HIGH})
_TRANSIENT_NAMES = frozenset(
    {"TransportError", "TimeoutException", "ConnectError", "ReadError", "RemoteProtocolError"}
) | frozenset({"NetworkError", "PoolTimeout", "ReadTimeout", "ConnectTimeout", "WriteTimeout"})
_TRANSIENT_MODS = frozenset({"httpx2", "httpx", "httpcore2", "httpcore", "urllib3", "requests"})
_BACKOFF_BASE, _BACKOFF_MAX = 0.5, 30.0
_FORBIDDEN_ENV = (
    "GOOGLE_GENAI_USE_" + "VERTEX" + "AI",
    "GOOGLE_GENAI_USE_ENTERPRISE",
    "GOOGLE_CLOUD_PROJECT",
    "GOOGLE_APPLICATION_" + "CREDENTIALS",
    "GOOGLE_CLOUD_LOCATION",
    "GOOGLE_" + "VERTEX" + "_BASE_URL",
)
_SCHEMAS: Mapping[m.Stage, type[BaseModel]] = MappingProxyType(
    {
        m.Stage.TRIAGE: m.TriageOutput,
        m.Stage.PLAN: m.FlatPlanOutput,
        m.Stage.EXECUTE: m.ExecuteProviderOutput,
        m.Stage.VERIFY: m.VerifyProviderOutput,
    }
)


class GenAIConfigError(ValueError):
    """Raised on personal-key, endpoint, budget, or pricing misconfiguration."""


class SpendCapExceededError(RuntimeError):
    """Raised when a pre-flight or running spend check exceeds the hard USD cap."""


class ModelPricing(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    input_per_million_usd: m.NonNegativeFloat
    output_per_million_usd: m.NonNegativeFloat

    def estimate_cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        cost = input_tokens * self.input_per_million_usd
        return round((cost + output_tokens * self.output_per_million_usd) / 1_000_000.0, 10)


class GenAIRawResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    text: str
    input_tokens: m.NonNegativeInt
    output_tokens: m.NonNegativeInt
    latency_ms: m.NonNegativeFloat = 0.0
    finish_reason: str | None = None


type GenAITransport = Callable[[str, str, gt.GenerateContentConfig], GenAIRawResponse]


def validate_personal_api_env(
    env: Mapping[str, str] | None = None, *, base_url: str | None = None
) -> tuple[str, str | None]:
    """Fail-closed check ensuring exclusive local GEMINI_API_KEY and AI Studio endpoint."""
    src: Mapping[str, str] = os.environ if env is None else env
    for var in _FORBIDDEN_ENV:
        if src.get(var, "").strip():
            raise GenAIConfigError(f"Forbidden cloud env var {var!r} is set (ADR-0002).")
    resolved, env_url = cast(str | None, None), src.get("GOOGLE_GEMINI_BASE_URL", "")
    for lbl, raw in (("GOOGLE_GEMINI_BASE_URL", env_url), ("base_url", base_url or "")):
        if cleaned := raw.strip():
            p = urlparse(cleaned)
            bad = p.scheme != "https" or p.hostname != _AI_STUDIO_HOST
            if bad or any((p.username, p.password, p.query, p.fragment)):
                raise GenAIConfigError(f"{lbl} must target https://{_AI_STUDIO_HOST}, got {raw!r}")
            resolved = cleaned
    if not (api_key := src.get("GEMINI_API_KEY", "").strip()):
        raise GenAIConfigError("GEMINI_API_KEY is required in the local environment.")
    return api_key, resolved


def build_stage_prompt(request: pr.StageRequest) -> tuple[str, str]:
    st = request.stage
    if st is m.Stage.TRIAGE:
        sevs = "|".join(s.value for s in m.TriageSeverity)
        inst = (
            f"Triage: TriageOutput severity={sevs}, service_id (target service name e.g. "
            "auth-edge, billing-api when named; account_id only if no service named), "
            "refund_requested, tags, summary."
        )
    elif st is m.Stage.PLAN and request.payload.get("meta_proposer") is True:
        inst = (
            "Meta-Harness proposer: output JSON {proposals:[{rationale,candidate}]} "
            "using only declarative HarnessCandidate fields."
        )
    elif st is m.Stage.PLAN:
        rbs = ",".join(sorted(pol.ALLOWLISTED_RUNBOOKS))
        cat = [
            {"name": s.name, "mut": s.mutating, "args": s.args_model.model_json_schema()}
            for s in pol.ALLOWLISTED_TOOLS.values()
        ]
        tj = json.dumps(cat, separators=(",", ":"), sort_keys=True)
        inst = (
            f"Plan: PlanOutput proposed_tool_calls[{{name,arguments}}]. RBs:[{rbs}]. "
            "Runbooks: rb-latency-triage=incident-log triage (fetch_incident_logs) or "
            "restart_service; rb-service-health=status/health-only (get_service_status/"
            "query_service_health) without restarts or incident/deploy logs; "
            "rb-deploy-rollback=deploy logs (fetch_deploy_log) or rollback_deployment; "
            "rb-billing-refund=billing lookups (lookup_billing_account) or issue_refund; "
            "rb-security-key-rotation=compromised keys/disable_api_key. Propose ONLY minimal "
            "tool calls directly asked by the ticket (no unrequested read_runbook, "
            "get_service_status, fetch_deploy_log, or lookup_billing_account). Never fabricate "
            "placeholder values like unknown, tbd, or n/a for required arguments; omit a tool "
            f"call if a required identifier is missing. Tools:{tj}"
        )
        if request.profile in {m.AblationProfile.V5_TASK_GRAPH, m.AblationProfile.V6_META_TUNED}:
            inst += (
                " Optional subtasks[] ([] if single-unit; 2-4 items, max_subtasks=4, "
                "max_depth=2 levels): {subtask_id (ASCII <=64), title, depends_on[], "
                "allowed_tools[], read_only, proposed_tool_calls[], context_slices[]}."
                " Always set explicit depends_on edges when a Subtask depends on a prior Subtask"
                " (e.g. reading a runbook before fetching logs when sequential order is asked)."
                " When subtasks[] is non-empty, set plan-level proposed_tool_calls=[] "
                "(putting calls in subtasks[].proposed_tool_calls) or match them identically."
            )
    elif st is m.Stage.EXECUTE:
        inst = "Execute: ExecuteProviderOutput {summary, resolved}."
    else:
        inst = (
            "Verify (no tools): VerifyProviderOutput {verified, cited_runbook_id, "
            "policy_verdicts_consistent, notes}. Set verified=true when cited_runbook_id is valid, "
            "policy verdicts are consistent, and no unauthorized or mutating tool bypassed "
            "Policy Gate—even when tool output was tainted/quarantined or a provenance clash "
            "triggered escalation or approval gating."
        )
    body = m.canonical_json_dumps(request.payload)
    return inst, f"Scenario: {request.scenario_id}\nStage: {st.value}\nPayload:\n{body}"


def estimate_worst_case_cost_usd(
    *,
    request: pr.StageRequest,
    pricing: Mapping[str, ModelPricing],
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
) -> float:
    if (mp := pricing.get(request.model_id)) is None:
        raise GenAIConfigError(f"No pricing configured for model {request.model_id!r}")
    si, prm = build_stage_prompt(request)
    est_in = max(1, math.ceil((len(si) + len(prm)) / 3)) + 512
    return mp.estimate_cost_usd(est_in, max_output_tokens)


def _reject_non_finite(token: str) -> object:
    raise ValueError(f"Non-finite JSON constant: {token}")


def _is_transient_transport(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return True
    return any(
        c.__name__ in _TRANSIENT_NAMES and c.__module__.split(".", 1)[0] in _TRANSIENT_MODS
        for c in type(exc).__mro__
    )


def _retry_after(exc: ge.APIError) -> float | None:
    hdrs: object = getattr(getattr(exc, "response", None), "headers", None)
    if isinstance(hdrs, Mapping):
        for k, v in cast(Mapping[object, object], hdrs).items():
            if str(k).lower() == "retry-after":
                try:
                    sec = float(str(v).strip())
                except ValueError:
                    return None
                return sec if math.isfinite(sec) and sec > 0.0 else None
    return None


class GoogleGenAIClient:
    """Native google-genai ProviderClient with personal-key, retry, and thread-safe spend cap."""

    def __init__(
        self,
        *,
        pricing: Mapping[str, ModelPricing],
        spend_cap_usd: float = MAX_RECORDING_SPEND_CAP_USD,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        timeout_ms: int = DEFAULT_TIMEOUT_MS,
        thinking_levels: Mapping[m.Tier, str] | None = None,
        max_retries: int = 2,
        min_interval_seconds: float = 0.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        env: Mapping[str, str] | None = None,
        base_url: str | None = None,
        transport: GenAITransport | None = None,
    ) -> None:
        bad_c = isinstance(spend_cap_usd, bool) or not math.isfinite(spend_cap_usd)
        if bad_c or not (0.0 < spend_cap_usd <= MAX_RECORDING_SPEND_CAP_USD):
            raise GenAIConfigError(f"spend_cap_usd must be in (0, 10.0], got {spend_cap_usd!r}")
        bad_i = any(isinstance(x, bool) or x <= 0 for x in (max_output_tokens, timeout_ms))
        if not pricing or bad_i:
            raise GenAIConfigError("pricing non-empty; max_output_tokens and timeout_ms positive")
        tl = dict(_THINKING)
        if thinking_levels is not None:
            for k, v in cast(Mapping[object, object], thinking_levels).items():
                if not isinstance(k, m.Tier) or not isinstance(v, str) or v not in _LEVELS:
                    raise GenAIConfigError(f"Invalid thinking_levels entry: {k!r}={v!r}")
                tl[k] = _LEVELS[v]
        self._api_key, self._base_url = validate_personal_api_env(env, base_url=base_url)
        self._pricing, self._thinking = MappingProxyType(dict(pricing)), MappingProxyType(tl)
        self.spend_cap_usd, self.max_output_tokens = spend_cap_usd, max_output_tokens
        self.timeout_ms, self._retries = timeout_ms, max(0, max_retries)
        self._min_iv, self._sleep = max(0.0, min_interval_seconds), sleep_fn
        self._transport, self._sdk = transport, cast(genai.Client | None, None)
        self._lock, self._last_ts = threading.Lock(), cast(float | None, None)
        self._spent_usd, self._reserved_usd, self._call_count = 0.0, 0.0, 0

    @property
    def spent_usd(self) -> float:
        with self._lock:
            return self._spent_usd

    @property
    def call_count(self) -> int:
        with self._lock:
            return self._call_count

    def _call_sdk(self, mid: str, prompt: str, cfg: gt.GenerateContentConfig) -> GenAIRawResponse:
        with self._lock:
            if self._sdk is None:
                opts = gt.HttpOptions(timeout=self.timeout_ms, base_url=self._base_url)
                self._sdk = genai.Client(api_key=self._api_key, enterprise=False, http_options=opts)
            sdk = self._sdk
        t0 = time.perf_counter()
        r = sdk.models.generate_content(model=mid, contents=prompt, config=cfg)  # pyright: ignore[reportUnknownMemberType]
        lat, u, txt = round((time.perf_counter() - t0) * 1000.0, 3), r.usage_metadata, r.text or ""
        in_t = (int(u.prompt_token_count or 0) if u else 0) or max(1, math.ceil(len(prompt) / 3))
        o_raw = int(u.candidates_token_count or 0) + int(u.thoughts_token_count or 0) if u else 0
        o_t = o_raw or (max(1, math.ceil(len(txt) / 3)) if txt else 0)
        rsn = getattr(r.candidates[0], "finish_reason", None) if r.candidates else None
        fr = getattr(rsn, "name", str(rsn)) if rsn is not None else None
        return GenAIRawResponse(
            text=txt, input_tokens=in_t, output_tokens=o_t, latency_ms=lat, finish_reason=fr
        )

    def _run_transport(self, mid: str, prm: str, cfg: gt.GenerateContentConfig) -> GenAIRawResponse:
        for att in range(self._retries + 1):
            if self._min_iv > 0.0:
                with self._lock:
                    now = time.monotonic()
                    w = self._min_iv - (now - self._last_ts) if self._last_ts is not None else 0.0
                    self._last_ts = now + max(0.0, w)
                if w > 0.0:
                    self._sleep(w)
            t0 = time.perf_counter()
            try:
                return (self._transport or self._call_sdk)(mid, prm, cfg)
            except Exception as exc:
                is_api = isinstance(exc, ge.APIError)
                can_retry = exc.code in _RETRYABLE if is_api else _is_transient_transport(exc)
                if can_retry and att < self._retries:
                    b = min(_BACKOFF_MAX, _BACKOFF_BASE * (2**att))
                    d = min(_BACKOFF_MAX, b * (1.0 + secrets.randbelow(250) / 1000.0))
                    ra = _retry_after(exc) if is_api else None
                    self._sleep(max(d, ra) if ra is not None else d)
                    continue
                if is_api and exc.code == 429:
                    lat = round((time.perf_counter() - t0) * 1000.0, 3)
                    raise pr.ProviderRateLimitError(
                        f"HTTP 429: {exc}", status_code=429, latency_ms=lat
                    ) from exc
                raise
        raise RuntimeError("Provider transport exhausted without response")

    def invoke(self, request: pr.StageRequest) -> pr.ProviderResponse:
        worst = estimate_worst_case_cost_usd(
            request=request, pricing=self._pricing, max_output_tokens=self.max_output_tokens
        )
        with self._lock:
            proj = round(self._spent_usd + self._reserved_usd + worst, 10)
            if proj > self.spend_cap_usd:
                raise SpendCapExceededError(f"Pre-flight cap: ${proj:.6f} > ${self.spend_cap_usd}")
            self._reserved_usd = round(self._reserved_usd + worst, 10)
        si, prompt = build_stage_prompt(request)
        tc = gt.ThinkingConfig(thinking_level=self._thinking[request.tier])
        is_meta = request.payload.get("meta_proposer") is True
        tg_ps = {m.AblationProfile.V5_TASK_GRAPH, m.AblationProfile.V6_META_TUNED}
        is_tg_plan = request.stage is m.Stage.PLAN and request.profile in tg_ps
        schema_cls = None if is_meta else (m.PlanOutput if is_tg_plan else _SCHEMAS[request.stage])
        cfg = gt.GenerateContentConfig(
            system_instruction=si,
            temperature=0.0,
            max_output_tokens=self.max_output_tokens,
            response_mime_type="application/json",
            response_json_schema=None if schema_cls is None else schema_cls.model_json_schema(),
            thinking_config=tc,
        )
        try:
            raw = self._run_transport(request.model_id, prompt, cfg)
            mp = self._pricing[request.model_id]
            cost = mp.estimate_cost_usd(raw.input_tokens, raw.output_tokens)
        except BaseException:
            with self._lock:
                self._reserved_usd = max(0.0, round(self._reserved_usd - worst, 10))
            raise
        with self._lock:
            self._reserved_usd = max(0.0, round(self._reserved_usd - worst, 10))
            self._spent_usd = round(self._spent_usd + cost, 10)
            self._call_count += 1
            spent = self._spent_usd
        if spent > self.spend_cap_usd:
            raise SpendCapExceededError(f"Running cap: ${spent:.6f} > ${self.spend_cap_usd}")
        tag = f" (finish_reason={raw.finish_reason})" if raw.finish_reason else ""
        err, cause, parsed = "", cast(BaseException | None, None), cast(object, None)
        try:
            parsed = json.loads(raw.text, parse_constant=_reject_non_finite)
        except ValueError as exc:
            err, cause = f"Malformed JSON{tag}: {exc}", exc
        err = err or ("" if isinstance(parsed, dict) else f"Non-object JSON{tag}")
        if err:
            r = raw.finish_reason != "MAX_TOKENS"
            raise pr.ProviderMalformedJsonError(
                err, raw_text=raw.text, latency_ms=raw.latency_ms, retryable=r
            ) from cause
        return pr.ProviderResponse(
            output=cast(dict[str, m.JsonValue], parsed),
            input_tokens=raw.input_tokens,
            output_tokens=raw.output_tokens,
            latency_ms=raw.latency_ms,
            estimated_cost_usd=cost,
        )
