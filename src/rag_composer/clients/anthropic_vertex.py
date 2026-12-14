"""Claude on Vertex AI over the partner-model ``:rawPredict`` REST endpoint.

Supports both synchronous (``complete`` / ``post_messages``) and native asynchronous
(``complete_async`` / ``post_messages_async``) execution over pooled HTTP/2 transports.

Key invariants:
* Supports ``location="global"`` (location-less host ``aiplatform.googleapis.com``) as well as regional endpoints.
* Omits ``temperature`` from the JSON request body whenever ``temperature is None`` (critical for Claude models
  on Vertex AI that reject ``temperature`` with HTTP 400).
* Retries are bounded (``<= MAX_ATTEMPTS``) with exponential backoff ONLY on ``429``/``5xx``/timeouts inside the
  caller's wall-clock budget; non-retryable errors raise immediately with project ID and project number redacted.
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

ANTHROPIC_VERTEX_VERSION = "vertex-2023-10-16"
RETRYABLE_STATUS: frozenset[int] = frozenset({429, 500, 502, 503, 504})
MAX_ATTEMPTS = 3
BACKOFF_BASE_SECONDS = 1.0
_MIN_ATTEMPT_SECONDS = 1.0
_MAX_ERROR_BODY_CHARS = 500
_MAX_CONTENT_BLOCKS = 16
_PROJECT_NUMBER_RE = re.compile(r"projects/\d+")


class RawPredictHTTPError(RuntimeError):
    """Non-2xx answer from Vertex ``:rawPredict`` (after bounded retries when the status is retryable)."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class AnthropicCompletionResult:
    """Normalized Anthropic Messages completion with measured token usage and provenance."""

    text: str
    input_tokens: int
    output_tokens: int
    response_id: str
    stop_reason: str
    attempts: int
    raw: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "response_id": self.response_id,
            "stop_reason": self.stop_reason,
            "attempts": self.attempts,
        }


def raw_predict_url(project_id: str, location: str, model: str) -> str:
    """Partner-model endpoint; ``global`` uses the location-less host ``aiplatform.googleapis.com``."""
    for name, value in (("project_id", project_id), ("location", location), ("model", model)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")
    pid = project_id.strip()
    loc = location.strip()
    mod = model.strip()
    host = "aiplatform.googleapis.com" if loc == "global" else f"{loc}-aiplatform.googleapis.com"
    return f"https://{host}/v1/projects/{pid}/locations/{loc}/publishers/anthropic/models/{mod}:rawPredict"


def redact_project(message: str, project_id: str) -> str:
    """Replace the project ID and ``projects/<digits>`` with safe placeholders."""
    out = str(message or "")
    project = (project_id or "").strip()
    if project:
        out = out.replace(project, "${GCP_PROJECT_ID}")
    return _PROJECT_NUMBER_RE.sub("projects/${GCP_PROJECT_NUMBER}", out)


def message_text(doc: Any) -> str:
    """Concatenate the ``text`` content blocks of an Anthropic Messages response (bounded)."""
    if not isinstance(doc, dict):
        raise ValueError("rawPredict response must be a JSON object")
    blocks = doc.get("content") if isinstance(doc.get("content"), list) else []
    return "".join(
        str(b.get("text", ""))
        for b in blocks[:_MAX_CONTENT_BLOCKS]
        if isinstance(b, dict) and b.get("type") == "text"
    )


def message_usage(doc: Any, *, required: bool = True) -> tuple[int, int]:
    """Return ``(input_tokens, output_tokens)`` from ``usage``; raise when ``required`` and absent."""
    usage = doc.get("usage") if isinstance(doc, dict) else None
    if not isinstance(usage, dict):
        if required:
            raise ValueError("rawPredict response carries no usage; cannot compute measured cost")
        return 0, 0
    return int(usage.get("input_tokens", 0) or 0), int(usage.get("output_tokens", 0) or 0)


class AnthropicVertexClient:
    """Sync + async client for Claude on Vertex AI via ``:rawPredict``."""

    def __init__(
        self,
        *,
        model: str,
        project_id: str | None = None,
        location: str = "global",
        attempt_timeout_seconds: float = 60.0,
        budget_seconds: float = 120.0,
        token_provider: TokenProvider | TokenCallable | None = None,
        registry: ClientRegistry | None = None,
        http_client: httpx.Client | None = None,
        async_client: httpx.AsyncClient | None = None,
        send: SyncSendFn | None = None,
        async_send: AsyncSendFn | None = None,
        sleep: Callable[[float], None] = time.sleep,
        async_sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
        error_cls: type[RawPredictHTTPError] = RawPredictHTTPError,
    ) -> None:
        resolved_project = project_id if project_id is not None else (registry.project_id if registry is not None else "")
        if not isinstance(resolved_project, str) or not resolved_project.strip():
            raise ValueError("project_id must be a non-empty string (or provided via registry)")
        if attempt_timeout_seconds <= 0 or budget_seconds <= 0:
            raise ValueError("attempt_timeout_seconds and budget_seconds must be > 0")
        if token_provider is not None and not isinstance(token_provider, TokenProvider) and not callable(token_provider):
            raise TypeError("token_provider must be a TokenProvider or callable")

        self.project_id = resolved_project.strip()
        self.model = model.strip() if isinstance(model, str) else model
        self.location = location.strip() if isinstance(location, str) else location
        self.endpoint_url = raw_predict_url(self.project_id, self.location, self.model)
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
        self._send = send
        self._async_send = async_send
        self._sleep = sleep
        self._async_sleep = async_sleep
        self._clock = clock
        self._error_cls = error_cls

    def _headers_from_token(self, token: str) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json; charset=utf-8",
        }

    def _http_error(self, response: httpx.Response) -> RawPredictHTTPError:
        text = redact_project(response.text[:_MAX_ERROR_BODY_CHARS], self.project_id)
        return self._error_cls(
            response.status_code,
            f"Vertex AI rawPredict ({self.model}) HTTP {response.status_code}: {text}",
        )

    def _sanitize_body(self, body: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(body, dict):
            raise TypeError("body must be a dict")
        cleaned = dict(body)
        if "temperature" in cleaned and cleaned["temperature"] is None:
            cleaned.pop("temperature")
        return cleaned

    def build_messages_body(
        self,
        prompt_or_messages: str | Sequence[dict[str, Any]],
        *,
        system: str | None = None,
        max_tokens: int = 2048,
        temperature: float | None = None,
        anthropic_version: str = ANTHROPIC_VERTEX_VERSION,
        extra_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build an Anthropic Messages JSON body, omitting ``temperature`` whenever it is ``None``."""
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        if isinstance(prompt_or_messages, str):
            if not prompt_or_messages.strip():
                raise ValueError("prompt must be a non-empty string")
            messages: list[dict[str, Any]] = [{"role": "user", "content": prompt_or_messages}]
        else:
            messages = list(prompt_or_messages)
            if not messages or any(not isinstance(m, dict) for m in messages):
                raise ValueError("messages must be a non-empty sequence of message dicts")

        body: dict[str, Any] = {
            "anthropic_version": anthropic_version,
            "max_tokens": max_tokens,
            "messages": messages,
        }
        if system is not None and system.strip():
            body["system"] = system
        if temperature is not None:
            if not isinstance(temperature, (int, float)) or isinstance(temperature, bool) or not 0.0 <= float(temperature) <= 1.0:
                raise ValueError("temperature must be a float in [0.0, 1.0] when provided")
            body["temperature"] = float(temperature)
        if extra_body:
            for key, value in extra_body.items():
                if key == "temperature" and value is None:
                    continue
                body[key] = value
        return body

    def _parse_completion(self, doc: dict[str, Any], attempts: int, *, require_usage: bool) -> AnthropicCompletionResult:
        text = message_text(doc).strip()
        if not text:
            raise ValueError(f"rawPredict ({self.model}) returned an empty text response")
        input_tokens, output_tokens = message_usage(doc, required=require_usage)
        return AnthropicCompletionResult(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            response_id=str(doc.get("id", "") or ""),
            stop_reason=str(doc.get("stop_reason", "") or ""),
            attempts=attempts,
            raw=doc,
        )

    def post_messages(self, body: dict[str, Any]) -> tuple[dict[str, Any], int]:
        """Synchronously POST to ``:rawPredict`` with bounded retries on 429/5xx/timeouts."""
        payload = self._sanitize_body(body)
        deadline = self._clock() + self._budget
        last_error: Exception | None = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            remaining = deadline - self._clock()
            if remaining < _MIN_ATTEMPT_SECONDS:
                break
            token = resolve_token_sync(self._token_provider)
            try:
                response = send_sync(
                    "POST",
                    self.endpoint_url,
                    registry=self._registry,
                    http_client=self._http_client,
                    send=self._send,
                    headers=self._headers_from_token(token),
                    json=payload,
                    timeout=httpx.Timeout(min(self._attempt_timeout, remaining)),
                )
            except httpx.TimeoutException as exc:
                last_error = exc
            else:
                if response.status_code == 200:
                    return response.json(), attempt
                last_error = self._http_error(response)
                if response.status_code not in RETRYABLE_STATUS:
                    raise last_error
            if attempt < MAX_ATTEMPTS:
                self._sleep(BACKOFF_BASE_SECONDS * (2 ** (attempt - 1)))
        if last_error is None:
            raise TimeoutError(f"rawPredict budget ({self._budget:.0f} s) exhausted before the first attempt")
        raise last_error

    async def post_messages_async(self, body: dict[str, Any]) -> tuple[dict[str, Any], int]:
        """Asynchronously POST to ``:rawPredict`` with bounded retries on 429/5xx/timeouts."""
        payload = self._sanitize_body(body)
        deadline = self._clock() + self._budget
        last_error: Exception | None = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            remaining = deadline - self._clock()
            if remaining < _MIN_ATTEMPT_SECONDS:
                break
            token = await resolve_token_async(self._token_provider)
            try:
                response = await send_async(
                    "POST",
                    self.endpoint_url,
                    registry=self._registry,
                    async_client=self._async_client,
                    async_send=self._async_send,
                    headers=self._headers_from_token(token),
                    json=payload,
                    timeout=httpx.Timeout(min(self._attempt_timeout, remaining)),
                )
            except httpx.TimeoutException as exc:
                last_error = exc
            else:
                if response.status_code == 200:
                    return response.json(), attempt
                last_error = self._http_error(response)
                if response.status_code not in RETRYABLE_STATUS:
                    raise last_error
            if attempt < MAX_ATTEMPTS:
                await self._async_sleep(BACKOFF_BASE_SECONDS * (2 ** (attempt - 1)))
        if last_error is None:
            raise TimeoutError(f"rawPredict budget ({self._budget:.0f} s) exhausted before the first attempt")
        raise last_error

    def complete(
        self,
        prompt_or_messages: str | Sequence[dict[str, Any]],
        *,
        system: str | None = None,
        max_tokens: int = 2048,
        temperature: float | None = None,
        require_usage: bool = True,
        anthropic_version: str = ANTHROPIC_VERTEX_VERSION,
        extra_body: dict[str, Any] | None = None,
    ) -> AnthropicCompletionResult:
        """Synchronously complete a prompt or message sequence via Vertex AI ``:rawPredict``."""
        body = self.build_messages_body(
            prompt_or_messages,
            system=system,
            max_tokens=max_tokens,
            temperature=temperature,
            anthropic_version=anthropic_version,
            extra_body=extra_body,
        )
        doc, attempts = self.post_messages(body)
        return self._parse_completion(doc, attempts, require_usage=require_usage)

    async def complete_async(
        self,
        prompt_or_messages: str | Sequence[dict[str, Any]],
        *,
        system: str | None = None,
        max_tokens: int = 2048,
        temperature: float | None = None,
        require_usage: bool = True,
        anthropic_version: str = ANTHROPIC_VERTEX_VERSION,
        extra_body: dict[str, Any] | None = None,
    ) -> AnthropicCompletionResult:
        """Asynchronously complete a prompt or message sequence via Vertex AI ``:rawPredict``."""
        body = self.build_messages_body(
            prompt_or_messages,
            system=system,
            max_tokens=max_tokens,
            temperature=temperature,
            anthropic_version=anthropic_version,
            extra_body=extra_body,
        )
        doc, attempts = await self.post_messages_async(body)
        return self._parse_completion(doc, attempts, require_usage=require_usage)


__all__ = [
    "ANTHROPIC_VERTEX_VERSION",
    "AnthropicCompletionResult",
    "AnthropicVertexClient",
    "BACKOFF_BASE_SECONDS",
    "MAX_ATTEMPTS",
    "RETRYABLE_STATUS",
    "RawPredictHTTPError",
    "message_text",
    "message_usage",
    "raw_predict_url",
    "redact_project",
]
