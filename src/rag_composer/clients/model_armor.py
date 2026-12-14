"""Google Cloud Model Armor REST v1 client (sync + async), strict response parser, and chunk wave screener.

Endpoints (regional REP host ``https://modelarmor.<location>.rep.googleapis.com``):
* ``POST /v1/projects/<p>/locations/<l>/templates/<t>:sanitizeUserPrompt``
* ``POST /v1/projects/<p>/locations/<l>/templates/<t>:sanitizeModelResponse``
* ``GET | POST /v1/projects/<p>/locations/<l>/templates``

Invariants:
* Zero local regex/keyword fallbacks — every screening call hits Google Cloud Model Armor REST v1.
* Retries are bounded (``<= MAX_ATTEMPTS``) and happen ONLY on transient ``429/500/502/503/504`` or timeouts.
* ``screen_chunks_async`` evaluates retrieved chunks in bounded concurrency waves (default ``max_concurrency=3``),
  deterministically picks the lowest-index matched chunk within a wave, and short-circuits subsequent waves.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import re
import time
from typing import Any, Awaitable, Callable, Sequence

import httpx

from rag_composer.clients.auth import (
    TokenCallable,
    TokenProvider,
    ensure_token_provider,
    resolve_token_async,
    resolve_token_sync,
)
from rag_composer.clients.registry import AsyncSendFn, ClientRegistry, SyncSendFn, send_async, send_sync

MODEL_ARMOR_SERVICE_LABEL = "Google Cloud Model Armor"
MODEL_ARMOR_PRICING_SOURCE = "https://cloud.google.com/security-command-center/pricing#model-armor"
MODEL_ARMOR_PRICE_AS_OF = "2026-11-17"
MODEL_ARMOR_TEMPLATE_MONTHLY_USD: float = 0.0
MODEL_ARMOR_FREE_TIER_TOKENS: int = 2_000_000
MODEL_ARMOR_USD_PER_1M_TOKENS: float = 1.50

RETRYABLE_STATUS: frozenset[int] = frozenset({429, 500, 502, 503, 504})
MAX_ATTEMPTS = 3
BACKOFF_BASE_SECONDS = 0.4
MAX_SANITIZE_TEXT_CHARS = 16_000
DEFAULT_MAX_CONCURRENCY = 3
_MIN_ATTEMPT_SECONDS = 0.5
_MAX_ERROR_BODY_CHARS = 500

_LOCATION_RE = re.compile(r"^[a-z][a-z0-9-]{1,30}$")
_SHORT_TEMPLATE_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,62}$")
_RESOURCE_TEMPLATE_RE = re.compile(
    r"^projects/[A-Za-z0-9._-]+/locations/[a-z][a-z0-9-]{1,30}/templates/([a-zA-Z0-9][a-zA-Z0-9_-]{0,62})$"
)
_PROJECT_NUMBER_RE = re.compile(r"projects/\d+")
_VALID_MATCH_STATES: frozenset[str] = frozenset({"NO_MATCH_FOUND", "MATCH_FOUND"})


class ModelArmorConfigurationError(RuntimeError):
    """Raised when Model Armor template configuration is missing or invalid."""


class ModelArmorHTTPError(RuntimeError):
    """Non-2xx HTTP response from Google Cloud Model Armor (after bounded retries if transient)."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


class ModelArmorResponseError(ValueError):
    """Raised when a 200 response from Model Armor violates the ``sanitizationResult`` contract."""


@dataclass(frozen=True)
class FilterVerdict:
    """Normalized execution + match verdict for one Model Armor filter family."""

    filter_name: str
    match_state: str
    execution_state: str = "EXECUTION_SUCCESS"
    confidence_level: str = ""
    details: tuple[str, ...] = ()

    @property
    def matched(self) -> bool:
        return self.match_state == "MATCH_FOUND"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "filter": self.filter_name,
            "match_state": self.match_state,
            "execution_state": self.execution_state,
        }
        if self.confidence_level:
            out["confidence_level"] = self.confidence_level
        if self.details:
            out["details"] = list(self.details)
        return out


@dataclass(frozen=True)
class SanitizationOutcome:
    """Parsed result of ``:sanitizeUserPrompt`` or ``:sanitizeModelResponse`` with measured call provenance."""

    match_state: str
    invocation_result: str
    matched_filters: tuple[str, ...]
    filter_verdicts: tuple[FilterVerdict, ...]
    tokens_screened: int = 0
    attempts: int = 1
    duration_ms: int = 0
    truncated: bool = False

    @property
    def matched(self) -> bool:
        return self.match_state == "MATCH_FOUND"

    def summary_dict(self) -> dict[str, Any]:
        return {
            "match_state": self.match_state,
            "matched": self.matched,
            "invocation_result": self.invocation_result,
            "matched_filters": list(self.matched_filters),
            "filter_verdicts": [v.to_dict() for v in self.filter_verdicts],
            "tokens_screened": self.tokens_screened,
            "cost_usd": model_armor_cost_usd(self.tokens_screened),
            "attempts": self.attempts,
            "latency_ms": self.duration_ms,
            "truncated": self.truncated,
        }


@dataclass(frozen=True)
class ChunkScreeningOutcome:
    """Aggregated result of bounded wave-based chunk screening."""

    blocked: bool
    matched_index: int | None
    matched_outcome: SanitizationOutcome | None
    outcomes: tuple[SanitizationOutcome, ...]
    chunks_screened: int
    waves_executed: int
    tokens_screened: int
    duration_ms: int

    @property
    def matched_filters(self) -> tuple[str, ...]:
        return self.matched_outcome.matched_filters if self.matched_outcome is not None else ()

    def summary_dict(self) -> dict[str, Any]:
        return {
            "blocked": self.blocked,
            "matched_index": self.matched_index,
            "matched_filters": list(self.matched_filters),
            "chunks_screened": self.chunks_screened,
            "waves_executed": self.waves_executed,
            "tokens_screened": self.tokens_screened,
            "cost_usd": model_armor_cost_usd(self.tokens_screened),
            "latency_ms": self.duration_ms,
        }


def validate_location(location: str) -> str:
    if not isinstance(location, str) or not _LOCATION_RE.fullmatch(location.strip()):
        raise ValueError(f"Model Armor location must be a valid GCP region (e.g. 'us-central1'), got {location!r}")
    return location.strip()


def extract_short_template_id(raw_template_id: str) -> str:
    """Accept either a short template ID or ``projects/<p>/locations/<l>/templates/<id>``; return ``<id>``."""
    if not isinstance(raw_template_id, str) or not raw_template_id.strip():
        raise ValueError("template_id must be a non-empty string")
    cleaned = raw_template_id.strip()
    if _SHORT_TEMPLATE_ID_RE.fullmatch(cleaned):
        return cleaned
    match = _RESOURCE_TEMPLATE_RE.fullmatch(cleaned)
    if match:
        return match.group(1)
    raise ValueError(
        "template_id must be a short template id ([a-zA-Z0-9_-]{1,63}) "
        f"or 'projects/<project>/locations/<location>/templates/<id>', got {raw_template_id!r}"
    )


def validate_model_armor_config(location: str, template_id: str) -> tuple[str, str]:
    """Validate regional location and template ID, raising ``ModelArmorConfigurationError`` when unset."""
    loc = validate_location(location)
    if not isinstance(template_id, str) or not template_id.strip():
        raise ModelArmorConfigurationError(
            "Model Armor template_id is required for live Google Cloud Model Armor screening."
        )
    return loc, extract_short_template_id(template_id)


def model_armor_host(location: str) -> str:
    loc = validate_location(location)
    return f"https://modelarmor.{loc}.rep.googleapis.com"


def templates_collection_url(project_id: str, location: str) -> str:
    if not isinstance(project_id, str) or not project_id.strip():
        raise ValueError("project_id must be a non-empty string")
    loc = validate_location(location)
    return f"{model_armor_host(loc)}/v1/projects/{project_id.strip()}/locations/{loc}/templates"


def template_resource_url(project_id: str, location: str, template_id: str) -> str:
    short_id = extract_short_template_id(template_id)
    return f"{templates_collection_url(project_id, location)}/{short_id}"


def sanitize_user_prompt_url(project_id: str, location: str, template_id: str) -> str:
    return f"{template_resource_url(project_id, location, template_id)}:sanitizeUserPrompt"


def sanitize_model_response_url(project_id: str, location: str, template_id: str) -> str:
    return f"{template_resource_url(project_id, location, template_id)}:sanitizeModelResponse"


def redact_model_armor_text(text: str, project_id: str = "", template_id: str = "") -> str:
    """Redact project ID, template ID, and project numbers from diagnostic/error strings."""
    out = str(text or "")
    for raw_val, placeholder in (
        (template_id.strip() if isinstance(template_id, str) else "", "${MODEL_ARMOR_TEMPLATE_ID}"),
        (project_id.strip() if isinstance(project_id, str) else "", "${GCP_PROJECT_ID}"),
    ):
        if raw_val:
            out = out.replace(raw_val, placeholder)
    return _PROJECT_NUMBER_RE.sub("projects/${GCP_PROJECT_NUMBER}", out)


def model_armor_tokens(text: str) -> int:
    """Published Model Armor token count: 4 non-whitespace UTF-8 code points per token (rounded up)."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    non_ws = sum(1 for ch in text if not ch.isspace())
    if non_ws == 0:
        return 0
    return -(-non_ws // 4)


def model_armor_cost_usd(tokens: int, *, apply_free_tier: bool = False) -> float:
    """USD cost of screening ``tokens`` via Google Cloud Model Armor ($0/mo template; $1.50 / 1M tokens list)."""
    if not isinstance(tokens, int) or isinstance(tokens, bool) or tokens < 0:
        raise ValueError(f"tokens must be an integer >= 0, got {tokens!r}")
    billable = max(0, tokens - MODEL_ARMOR_FREE_TIER_TOKENS) if apply_free_tier else tokens
    return round((billable / 1_000_000.0) * MODEL_ARMOR_USD_PER_1M_TOKENS, 8)


def model_armor_pricing_summary(tokens: int) -> dict[str, Any]:
    """Transparent pricing breakdown included in guardrail stage payloads."""
    return {
        "tokens_screened": tokens,
        "cost_usd": model_armor_cost_usd(tokens, apply_free_tier=False),
        "free_tier_adjusted_cost_usd": model_armor_cost_usd(tokens, apply_free_tier=True),
        "usd_per_1m_tokens": MODEL_ARMOR_USD_PER_1M_TOKENS,
        "free_tier_tokens_per_month": MODEL_ARMOR_FREE_TIER_TOKENS,
        "template_monthly_usd": MODEL_ARMOR_TEMPLATE_MONTHLY_USD,
        "pricing_source": MODEL_ARMOR_PRICING_SOURCE,
        "price_as_of": MODEL_ARMOR_PRICE_AS_OF,
    }


def _find_nested_dict(filter_results: dict[str, Any], target_key: str) -> dict[str, Any] | None:
    direct = filter_results.get(target_key)
    if isinstance(direct, dict):
        return direct
    for entry in filter_results.values():
        if isinstance(entry, dict) and isinstance(entry.get(target_key), dict):
            return entry[target_key]
    return None


def _parse_pi_verdict(block: dict[str, Any]) -> tuple[FilterVerdict, tuple[str, ...]]:
    state = str(block.get("matchState") or "NO_MATCH_FOUND")
    if state not in _VALID_MATCH_STATES:
        raise ModelArmorResponseError(f"Invalid piAndJailbreakFilterResult.matchState: {state!r}")
    conf = str(block.get("confidenceLevel") or "")
    exec_state = str(block.get("executionState") or "EXECUTION_SUCCESS")
    verdict = FilterVerdict("pi_and_jailbreak", state, exec_state, conf)
    return verdict, (("pi_and_jailbreak",) if verdict.matched else ())


def _parse_rai_verdict(block: dict[str, Any]) -> tuple[FilterVerdict, tuple[str, ...]]:
    state = str(block.get("matchState") or "NO_MATCH_FOUND")
    if state not in _VALID_MATCH_STATES:
        raise ModelArmorResponseError(f"Invalid raiFilterResult.matchState: {state!r}")
    exec_state = str(block.get("executionState") or "EXECUTION_SUCCESS")
    sub = block.get("raiFilterTypeResults")
    categories: list[str] = []
    items: list[Any] = []
    if isinstance(sub, dict):
        items = list(sub.values())
    elif isinstance(sub, list):
        items = sub
    for item in items[:32]:
        if isinstance(item, dict) and item.get("matchState") == "MATCH_FOUND":
            cat = str(item.get("filterType") or item.get("name") or "RAI").strip()
            if cat:
                categories.append(cat)
    if categories and state != "MATCH_FOUND":
        state = "MATCH_FOUND"
    matched_tags = tuple(f"rai:{c}" for c in categories) if categories else (("rai",) if state == "MATCH_FOUND" else ())
    return FilterVerdict("rai", state, exec_state, details=tuple(categories)), matched_tags


def _parse_sdp_verdict(block: dict[str, Any]) -> tuple[FilterVerdict, tuple[str, ...]]:
    inner = (
        block.get("inspectResult")
        if isinstance(block.get("inspectResult"), dict)
        else block.get("deidentifyResult")
        if isinstance(block.get("deidentifyResult"), dict)
        else block
    )
    state = str(inner.get("matchState") or block.get("matchState") or "NO_MATCH_FOUND")
    if state not in _VALID_MATCH_STATES:
        raise ModelArmorResponseError(f"Invalid sdpFilterResult.matchState: {state!r}")
    exec_state = str(inner.get("executionState") or block.get("executionState") or "EXECUTION_SUCCESS")
    info_types: list[str] = []
    findings = inner.get("findings")
    if isinstance(findings, list):
        for finding in findings[:32]:
            if isinstance(finding, dict):
                it = str(finding.get("infoType") or "").strip()
                if it and it not in info_types:
                    info_types.append(it)
    if info_types and state != "MATCH_FOUND":
        state = "MATCH_FOUND"
    matched_tags = tuple(f"sdp:{it}" for it in info_types) if info_types else (("sdp",) if state == "MATCH_FOUND" else ())
    return FilterVerdict("sdp", state, exec_state, details=tuple(info_types)), matched_tags


def _parse_malicious_uri_verdict(block: dict[str, Any]) -> tuple[FilterVerdict, tuple[str, ...]]:
    state = str(block.get("matchState") or "NO_MATCH_FOUND")
    if state not in _VALID_MATCH_STATES:
        raise ModelArmorResponseError(f"Invalid maliciousUriFilterResult.matchState: {state!r}")
    exec_state = str(block.get("executionState") or "EXECUTION_SUCCESS")
    matched_items = block.get("maliciousUriMatchedItems")
    count = len(matched_items) if isinstance(matched_items, list) else 0
    if count > 0 and state != "MATCH_FOUND":
        state = "MATCH_FOUND"
    details = (f"matched_uris={count}",) if count > 0 else ()
    return (
        FilterVerdict("malicious_uri", state, exec_state, details=details),
        ("malicious_uri",) if state == "MATCH_FOUND" else (),
    )


def parse_sanitization_response(
    doc: Any,
    *,
    tokens_screened: int = 0,
    attempts: int = 1,
    duration_ms: int = 0,
    truncated: bool = False,
) -> SanitizationOutcome:
    """Strictly validate and normalize a Model Armor ``SanitizeUserPrompt`` / ``SanitizeModelResponse`` payload."""
    if not isinstance(doc, dict) or not isinstance(doc.get("sanitizationResult"), dict):
        raise ModelArmorResponseError("Model Armor response is missing object field 'sanitizationResult'")
    sr = doc["sanitizationResult"]
    match_state = sr.get("filterMatchState")
    if not isinstance(match_state, str) or match_state not in _VALID_MATCH_STATES:
        raise ModelArmorResponseError(f"Invalid sanitizationResult.filterMatchState: {match_state!r}")
    invocation = str(sr.get("invocationResult") or "SUCCESS")
    if invocation == "FAILURE":
        raise ModelArmorResponseError("Model Armor reported invocationResult='FAILURE'; refusing to treat as safe")

    raw_filters = sr.get("filterResults", {})
    if raw_filters is None:
        raw_filters = {}
    if not isinstance(raw_filters, dict):
        raise ModelArmorResponseError("sanitizationResult.filterResults must be a JSON object")

    verdicts: list[FilterVerdict] = []
    matched_labels: list[str] = []
    parsers: tuple[tuple[str, Callable[[dict[str, Any]], tuple[FilterVerdict, tuple[str, ...]]]], ...] = (
        ("piAndJailbreakFilterResult", _parse_pi_verdict),
        ("raiFilterResult", _parse_rai_verdict),
        ("sdpFilterResult", _parse_sdp_verdict),
        ("maliciousUriFilterResult", _parse_malicious_uri_verdict),
    )
    for field_name, parser in parsers:
        block = _find_nested_dict(raw_filters, field_name)
        if block is not None:
            verdict, tags = parser(block)
            verdicts.append(verdict)
            for tag in tags:
                if tag not in matched_labels:
                    matched_labels.append(tag)

    effective_state = "MATCH_FOUND" if (match_state == "MATCH_FOUND" or bool(matched_labels)) else "NO_MATCH_FOUND"
    if effective_state == "MATCH_FOUND" and not matched_labels:
        matched_labels.append("policy_violation")

    return SanitizationOutcome(
        match_state=effective_state,
        invocation_result=invocation,
        matched_filters=tuple(matched_labels),
        filter_verdicts=tuple(verdicts),
        tokens_screened=tokens_screened,
        attempts=attempts,
        duration_ms=duration_ms,
        truncated=truncated,
    )


def _extract_chunk_text(chunk: Any, index: int) -> str:
    if isinstance(chunk, str):
        return chunk
    content = getattr(chunk, "content", None)
    if isinstance(content, str):
        return content
    raise TypeError(f"chunk[{index}] must be a str or have a str 'content' attribute, got {type(chunk).__name__}")


class ModelArmorClient:
    """Bounded-retry Google Cloud Model Armor REST v1 client (sync + native async)."""

    def __init__(
        self,
        *,
        template_id: str,
        project_id: str | None = None,
        location: str | None = None,
        token_provider: TokenProvider | TokenCallable | None = None,
        registry: ClientRegistry | None = None,
        attempt_timeout_seconds: float = 10.0,
        budget_seconds: float = 25.0,
        http_client: httpx.Client | None = None,
        async_client: httpx.AsyncClient | None = None,
        post: Callable[..., httpx.Response] | None = None,
        send: SyncSendFn | None = None,
        async_send: AsyncSendFn | None = None,
        sleep: Callable[[float], None] = time.sleep,
        async_sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        resolved_project = project_id if project_id is not None else (registry.project_id if registry is not None else "")
        resolved_location = location if location is not None else (registry.location if registry is not None else "us-central1")
        if not isinstance(resolved_project, str) or not resolved_project.strip():
            raise ValueError("project_id must be a non-empty string (or provided via registry)")
        if attempt_timeout_seconds <= 0 or budget_seconds <= 0:
            raise ValueError("attempt_timeout_seconds and budget_seconds must be > 0")
        if token_provider is not None and not isinstance(token_provider, TokenProvider) and not callable(token_provider):
            raise TypeError("token_provider must be a TokenProvider or callable")

        self.project_id = resolved_project.strip()
        self.location, self.template_id = validate_model_armor_config(resolved_location, template_id)
        self.user_prompt_url = sanitize_user_prompt_url(self.project_id, self.location, self.template_id)
        self.model_response_url = sanitize_model_response_url(self.project_id, self.location, self.template_id)
        self._attempt_timeout = float(attempt_timeout_seconds)
        self._budget = float(budget_seconds)
        if token_provider is not None:
            self._token_provider: TokenProvider | TokenCallable = token_provider
        elif registry is not None:
            self._token_provider = registry.token_provider
        else:
            self._token_provider = ensure_token_provider(None)
        self._registry = registry
        self._http_client = http_client
        self._async_client = async_client
        self._post = post
        self._send = send
        self._async_send = async_send
        self._sleep = sleep
        self._async_sleep = async_sleep
        self._clock = clock

    def _headers_from_token(self, token: str) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {token}",
            "x-goog-user-project": self.project_id,
            "Content-Type": "application/json",
        }

    def headers(self) -> dict[str, str]:
        return self._headers_from_token(resolve_token_sync(self._token_provider))

    def _prepare_text(self, text: str, field_name: str) -> tuple[str, bool]:
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{field_name} must be a non-empty string")
        body = text.strip()
        return body[:MAX_SANITIZE_TEXT_CHARS], len(body) > MAX_SANITIZE_TEXT_CHARS

    def _build_model_response_payload(
        self, text: str, *, user_prompt: str | None = None
    ) -> tuple[dict[str, Any], int, bool]:
        bounded, truncated = self._prepare_text(text, "model_response")
        tokens = model_armor_tokens(bounded)
        payload: dict[str, Any] = {"modelResponseData": {"text": bounded}}
        if isinstance(user_prompt, str) and user_prompt.strip():
            prompt_bounded = user_prompt.strip()[:MAX_SANITIZE_TEXT_CHARS]
            payload["userPrompt"] = prompt_bounded
            tokens += model_armor_tokens(prompt_bounded)
        return payload, tokens, truncated

    def _send_once_sync(self, method: str, url: str, body: dict[str, Any] | None, timeout: float) -> httpx.Response:
        headers = self._headers_from_token(resolve_token_sync(self._token_provider))
        if self._send is not None:
            return self._send(method, url, json=body, headers=headers, timeout=timeout)
        if method == "POST" and self._post is not None:
            return self._post(url, json=body, headers=headers, timeout=timeout)
        return send_sync(
            method,
            url,
            registry=self._registry,
            http_client=self._http_client,
            headers=headers,
            json=body,
            timeout=httpx.Timeout(timeout),
        )

    async def _send_once_async(self, method: str, url: str, body: dict[str, Any] | None, timeout: float) -> httpx.Response:
        token = await resolve_token_async(self._token_provider)
        headers = self._headers_from_token(token)
        return await send_async(
            method,
            url,
            registry=self._registry,
            async_client=self._async_client,
            async_send=self._async_send,
            headers=headers,
            json=body,
            timeout=httpx.Timeout(timeout),
        )

    def _http_error(self, response: httpx.Response) -> ModelArmorHTTPError:
        redacted = redact_model_armor_text(
            response.text[:_MAX_ERROR_BODY_CHARS], self.project_id, self.template_id
        )
        return ModelArmorHTTPError(response.status_code, f"Model Armor HTTP {response.status_code}: {redacted}")

    def request(self, method: str, url: str, *, body: dict[str, Any] | None = None) -> tuple[Any, int]:
        """Execute one synchronous REST request with bounded retries on transient 429/5xx/timeouts."""
        deadline = self._clock() + self._budget
        last_error: Exception | None = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            remaining = deadline - self._clock()
            if remaining < _MIN_ATTEMPT_SECONDS:
                break
            try:
                response = self._send_once_sync(method, url, body, min(self._attempt_timeout, remaining))
            except httpx.TimeoutException as exc:
                last_error = exc
            else:
                if 200 <= response.status_code < 300:
                    return response.json(), attempt
                last_error = self._http_error(response)
                if response.status_code not in RETRYABLE_STATUS:
                    raise last_error
            if attempt < MAX_ATTEMPTS:
                self._sleep(BACKOFF_BASE_SECONDS * (2 ** (attempt - 1)))
        if last_error is None:
            raise TimeoutError(f"Model Armor budget ({self._budget:.0f} s) exhausted before first attempt")
        raise last_error

    async def request_async(self, method: str, url: str, *, body: dict[str, Any] | None = None) -> tuple[Any, int]:
        """Execute one asynchronous REST request with bounded retries on transient 429/5xx/timeouts."""
        deadline = self._clock() + self._budget
        last_error: Exception | None = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            remaining = deadline - self._clock()
            if remaining < _MIN_ATTEMPT_SECONDS:
                break
            try:
                response = await self._send_once_async(method, url, body, min(self._attempt_timeout, remaining))
            except httpx.TimeoutException as exc:
                last_error = exc
            else:
                if 200 <= response.status_code < 300:
                    return response.json(), attempt
                last_error = self._http_error(response)
                if response.status_code not in RETRYABLE_STATUS:
                    raise last_error
            if attempt < MAX_ATTEMPTS:
                await self._async_sleep(BACKOFF_BASE_SECONDS * (2 ** (attempt - 1)))
        if last_error is None:
            raise TimeoutError(f"Model Armor budget ({self._budget:.0f} s) exhausted before first attempt")
        raise last_error

    def sanitize_user_prompt(self, text: str) -> SanitizationOutcome:
        """Synchronously screen untrusted user prompt or retrieved document text via ``:sanitizeUserPrompt``."""
        bounded, truncated = self._prepare_text(text, "user_prompt")
        tokens = model_armor_tokens(bounded)
        payload = {"userPromptData": {"text": bounded}}
        start = self._clock()
        doc, attempts = self.request("POST", self.user_prompt_url, body=payload)
        elapsed_ms = max(0, int((self._clock() - start) * 1000))
        return parse_sanitization_response(
            doc, tokens_screened=tokens, attempts=attempts, duration_ms=elapsed_ms, truncated=truncated
        )

    async def sanitize_user_prompt_async(self, text: str) -> SanitizationOutcome:
        """Asynchronously screen untrusted user prompt or retrieved document text via ``:sanitizeUserPrompt``."""
        bounded, truncated = self._prepare_text(text, "user_prompt")
        tokens = model_armor_tokens(bounded)
        payload = {"userPromptData": {"text": bounded}}
        start = self._clock()
        doc, attempts = await self.request_async("POST", self.user_prompt_url, body=payload)
        elapsed_ms = max(0, int((self._clock() - start) * 1000))
        return parse_sanitization_response(
            doc, tokens_screened=tokens, attempts=attempts, duration_ms=elapsed_ms, truncated=truncated
        )

    def sanitize_model_response(self, text: str, *, user_prompt: str | None = None) -> SanitizationOutcome:
        """Synchronously screen synthesized LLM output via ``:sanitizeModelResponse``."""
        payload, tokens, truncated = self._build_model_response_payload(text, user_prompt=user_prompt)
        start = self._clock()
        doc, attempts = self.request("POST", self.model_response_url, body=payload)
        elapsed_ms = max(0, int((self._clock() - start) * 1000))
        return parse_sanitization_response(
            doc, tokens_screened=tokens, attempts=attempts, duration_ms=elapsed_ms, truncated=truncated
        )

    async def sanitize_model_response_async(self, text: str, *, user_prompt: str | None = None) -> SanitizationOutcome:
        """Asynchronously screen synthesized LLM output via ``:sanitizeModelResponse``."""
        payload, tokens, truncated = self._build_model_response_payload(text, user_prompt=user_prompt)
        start = self._clock()
        doc, attempts = await self.request_async("POST", self.model_response_url, body=payload)
        elapsed_ms = max(0, int((self._clock() - start) * 1000))
        return parse_sanitization_response(
            doc, tokens_screened=tokens, attempts=attempts, duration_ms=elapsed_ms, truncated=truncated
        )

    def screen_chunks(self, chunks: Sequence[Any]) -> ChunkScreeningOutcome:
        """Synchronously screen retrieved chunks in order, short-circuiting on the first match."""
        if not chunks:
            return ChunkScreeningOutcome(
                blocked=False,
                matched_index=None,
                matched_outcome=None,
                outcomes=(),
                chunks_screened=0,
                waves_executed=0,
                tokens_screened=0,
                duration_ms=0,
            )
        texts = [_extract_chunk_text(chunk, idx) for idx, chunk in enumerate(chunks)]
        outcomes: list[SanitizationOutcome] = []
        tokens = 0
        duration_ms = 0
        for idx, text in enumerate(texts):
            verdict = self.sanitize_user_prompt(text)
            outcomes.append(verdict)
            tokens += verdict.tokens_screened
            duration_ms += verdict.duration_ms
            if verdict.matched:
                return ChunkScreeningOutcome(
                    blocked=True,
                    matched_index=idx,
                    matched_outcome=verdict,
                    outcomes=tuple(outcomes),
                    chunks_screened=len(outcomes),
                    waves_executed=len(outcomes),
                    tokens_screened=tokens,
                    duration_ms=duration_ms,
                )
        return ChunkScreeningOutcome(
            blocked=False,
            matched_index=None,
            matched_outcome=None,
            outcomes=tuple(outcomes),
            chunks_screened=len(outcomes),
            waves_executed=len(outcomes),
            tokens_screened=tokens,
            duration_ms=duration_ms,
        )

    async def screen_chunks_async(
        self,
        chunks: Sequence[Any],
        *,
        max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
    ) -> ChunkScreeningOutcome:
        """Screen chunks in bounded concurrent waves (default 3-way) with deterministic lowest-index short-circuit.

        Each wave dispatches at most ``max_concurrency`` concurrent ``:sanitizeUserPrompt`` calls. Within a wave,
        outcomes are inspected strictly in ascending index order so the lowest-index match always wins regardless
        of completion timing, and any match immediately halts execution before later waves are scheduled.
        """
        if not isinstance(max_concurrency, int) or isinstance(max_concurrency, bool) or max_concurrency < 1:
            raise ValueError("max_concurrency must be an integer >= 1")
        if not chunks:
            return ChunkScreeningOutcome(
                blocked=False,
                matched_index=None,
                matched_outcome=None,
                outcomes=(),
                chunks_screened=0,
                waves_executed=0,
                tokens_screened=0,
                duration_ms=0,
            )

        texts = [_extract_chunk_text(chunk, idx) for idx, chunk in enumerate(chunks)]
        sem = asyncio.Semaphore(max_concurrency)

        async def _screen_one(text: str) -> SanitizationOutcome:
            async with sem:
                return await self.sanitize_user_prompt_async(text)

        all_outcomes: list[SanitizationOutcome] = []
        tokens_screened = 0
        duration_ms = 0
        waves_executed = 0

        for wave_start in range(0, len(texts), max_concurrency):
            wave = texts[wave_start : wave_start + max_concurrency]
            waves_executed += 1
            wave_t0 = self._clock()
            if len(wave) == 1:
                wave_outcomes = [await _screen_one(wave[0])]
            else:
                wave_outcomes = list(await asyncio.gather(*(_screen_one(text) for text in wave)))
            wave_wall_ms = max(0, int((self._clock() - wave_t0) * 1000))
            wave_reported_ms = max((o.duration_ms for o in wave_outcomes), default=0)
            duration_ms += max(wave_wall_ms, wave_reported_ms)
            tokens_screened += sum(o.tokens_screened for o in wave_outcomes)
            all_outcomes.extend(wave_outcomes)

            for offset, outcome in enumerate(wave_outcomes):
                if outcome.matched:
                    return ChunkScreeningOutcome(
                        blocked=True,
                        matched_index=wave_start + offset,
                        matched_outcome=outcome,
                        outcomes=tuple(all_outcomes),
                        chunks_screened=len(all_outcomes),
                        waves_executed=waves_executed,
                        tokens_screened=tokens_screened,
                        duration_ms=duration_ms,
                    )

        return ChunkScreeningOutcome(
            blocked=False,
            matched_index=None,
            matched_outcome=None,
            outcomes=tuple(all_outcomes),
            chunks_screened=len(all_outcomes),
            waves_executed=waves_executed,
            tokens_screened=tokens_screened,
            duration_ms=duration_ms,
        )

    def get_or_none(self, url: str) -> dict[str, Any] | None:
        """Synchronously GET a Model Armor resource; return ``None`` only on HTTP 404."""
        try:
            doc, _ = self.request("GET", url)
        except ModelArmorHTTPError as exc:
            if exc.status_code == 404:
                return None
            raise
        if not isinstance(doc, dict):
            raise ModelArmorResponseError("Expected JSON object from Model Armor GET")
        return doc

    async def get_or_none_async(self, url: str) -> dict[str, Any] | None:
        """Asynchronously GET a Model Armor resource; return ``None`` only on HTTP 404."""
        try:
            doc, _ = await self.request_async("GET", url)
        except ModelArmorHTTPError as exc:
            if exc.status_code == 404:
                return None
            raise
        if not isinstance(doc, dict):
            raise ModelArmorResponseError("Expected JSON object from Model Armor GET")
        return doc


__all__ = [
    "BACKOFF_BASE_SECONDS",
    "ChunkScreeningOutcome",
    "DEFAULT_MAX_CONCURRENCY",
    "FilterVerdict",
    "MAX_ATTEMPTS",
    "MAX_SANITIZE_TEXT_CHARS",
    "MODEL_ARMOR_FREE_TIER_TOKENS",
    "MODEL_ARMOR_PRICE_AS_OF",
    "MODEL_ARMOR_PRICING_SOURCE",
    "MODEL_ARMOR_SERVICE_LABEL",
    "MODEL_ARMOR_TEMPLATE_MONTHLY_USD",
    "MODEL_ARMOR_USD_PER_1M_TOKENS",
    "ModelArmorClient",
    "ModelArmorConfigurationError",
    "ModelArmorHTTPError",
    "ModelArmorResponseError",
    "RETRYABLE_STATUS",
    "SanitizationOutcome",
    "extract_short_template_id",
    "model_armor_cost_usd",
    "model_armor_host",
    "model_armor_pricing_summary",
    "model_armor_tokens",
    "parse_sanitization_response",
    "redact_model_armor_text",
    "sanitize_model_response_url",
    "sanitize_user_prompt_url",
    "template_resource_url",
    "templates_collection_url",
    "validate_location",
    "validate_model_armor_config",
]
