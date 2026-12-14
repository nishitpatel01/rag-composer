"""LLM-as-a-judge protocols, strict JSON verdict parsing, and Claude/Gemini judge implementations.

Design invariants:
* Zero third-party imports at module import time: pure-Python protocols, exceptions, data models,
  and ``parse_judge_verdict`` / ``parse_judge_json`` work with stdlib only (no ``httpx``, ``google.auth``,
  or ``google.genai`` required).
* ``ClaudeVertexJudge`` lazy-imports ``rag_composer.clients.anthropic_vertex.AnthropicVertexClient``
  inside live calls, omits ``temperature`` from ``:rawPredict`` payloads, and supports both
  synchronous ``score(...)`` and native asynchronous ``score_async(...)``.
* ``GeminiJudge`` lazy-imports ``google.genai`` only inside live calls when no ``genai_client`` is
  injected, and supports both ``score(...)`` and ``score_async(...)``.
* Never mutates ``os.environ`` and never falls back silently to another judge provider.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import math
import re
import threading
import time
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Protocol, runtime_checkable

from rag_composer.core.config import (
    DEFAULT_JUDGE_LOCATION,
    DEFAULT_JUDGE_MAX_TOKENS,
    DEFAULT_JUDGE_MODEL,
    DEFAULT_JUDGE_TIMEOUT_SECONDS,
    JudgeConfig,
)
from rag_composer.core.models import EvalMetrics, _SerializableMixin

if TYPE_CHECKING:
    import httpx

    from rag_composer.clients.auth import TokenCallable, TokenProvider
    from rag_composer.clients.registry import AsyncSendFn, ClientRegistry, SyncSendFn

ANTHROPIC_VERTEX_VERSION = "vertex-2023-10-16"
MAX_RATIONALE_CHARS = 600
METRIC_KEYS: tuple[str, ...] = ("groundedness", "qa_relevance", "context_precision")
JUDGE_KEYS: tuple[str, ...] = (*METRIC_KEYS, "rationale")
_MAX_RESPONSE_TEXT_CHARS = 20_000
_MAX_JSON_CANDIDATES = 50
_MAX_CONTENT_BLOCKS = 16
_CLAUDE_ID_RE = re.compile(r"claude-([a-z]+)-(\d+)(?:-(\d+))?")
_GEMINI_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {**{k: {"type": "number"} for k in METRIC_KEYS}, "rationale": {"type": "string"}},
    "required": list(JUDGE_KEYS),
}

PROVIDER_ANTHROPIC_VERTEX = "anthropic_vertex"
PROVIDER_VERTEX_GEMINI = "vertex_gemini"
PROVIDER_VERTEX_GENAI_EVAL = "vertex_genai_eval"
VERTEX_GENAI_EVAL_MODEL_ID = "vertex-genai-eval"
VERTEX_GENAI_EVAL_LABEL = "Vertex AI GenAI Eval Service"


# ---------------------------------------------------------------------------
# Exceptions & Data Models (zero third-party deps)
# ---------------------------------------------------------------------------


class JudgeError(RuntimeError):
    """Base exception for all LLM-as-a-judge and managed evaluation failures."""


class JudgeHTTPError(JudgeError):
    """Non-2xx response from a judge or evaluation endpoint (after bounded retries)."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = int(status_code)


class JudgeResponseError(JudgeError, ValueError):
    """Malformed, empty, missing-key, or out-of-range metric output from a judge."""


@dataclass(frozen=True)
class JudgeVerdict(_SerializableMixin):
    """One judge call: strict metrics + rationale + measured token usage and provenance."""

    metrics: EvalMetrics
    rationale: str
    input_tokens: int = 0
    output_tokens: int = 0
    response_id: str = ""
    attempts: int = 1
    cost_usd: float | None = None


@dataclass(frozen=True)
class VertexEvalResult(_SerializableMixin):
    """Structured result from Vertex AI GenAI Evaluation Service (``:evaluateInstances``)."""

    metrics: EvalMetrics
    groundedness: float
    qa_relevance: float
    context_precision: float
    rationale: str
    latency_ms: int
    input_tokens: int
    output_tokens: int
    eval_cost_usd: float
    metric_scores: dict[str, float]
    attempts: int
    response_id: str = ""

    def to_verdict(self) -> JudgeVerdict:
        """Convert to a provider-neutral ``JudgeVerdict`` carrying measured autorater cost."""
        return JudgeVerdict(
            metrics=self.metrics,
            rationale=self.rationale[:MAX_RATIONALE_CHARS],
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            response_id=self.response_id,
            attempts=self.attempts,
            cost_usd=self.eval_cost_usd,
        )


JudgeResult = VertexEvalResult


@runtime_checkable
class Judge(Protocol):
    """Synchronous judge protocol."""

    provider: str
    model: str
    location: str

    def score(self, system_prompt: str, user_prompt: str) -> JudgeVerdict: ...


@runtime_checkable
class AsyncJudge(Protocol):
    """Native asynchronous judge protocol."""

    provider: str
    model: str
    location: str

    async def score_async(self, system_prompt: str, user_prompt: str) -> JudgeVerdict: ...


# ---------------------------------------------------------------------------
# Strict JSON Verdict Parsing (zero third-party deps)
# ---------------------------------------------------------------------------


def _first_json_object(text: str) -> dict[str, Any]:
    """Return the first decodable JSON object in ``text`` (tolerates ```json fences and prose)."""
    decoder = json.JSONDecoder()
    start = text.find("{")
    for _ in range(_MAX_JSON_CANDIDATES):
        if start < 0:
            break
        try:
            parsed, _end = decoder.raw_decode(text, start)
        except ValueError:
            start = text.find("{", start + 1)
            continue
        if isinstance(parsed, dict):
            return parsed
        start = text.find("{", start + 1)
    raise JudgeResponseError(f"Judge output contains no JSON object: {text[:200]!r}")


def _metric(parsed: dict[str, Any], key: str) -> float:
    value = parsed.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise JudgeResponseError(f"Judge metric '{key}' must be a number, got {value!r}")
    num = float(value)
    if not math.isfinite(num) or not (0.0 <= num <= 1.0):
        raise JudgeResponseError(f"Judge metric '{key}' must be within [0, 1], got {value!r}")
    return round(num, 3)


def parse_judge_json(text: str) -> tuple[EvalMetrics, str]:
    """Strictly parse ``{groundedness, qa_relevance, context_precision, rationale}``; raise ``JudgeResponseError``."""
    if not isinstance(text, str) or not text.strip():
        raise JudgeResponseError("Judge returned empty output")
    parsed = _first_json_object(text[:_MAX_RESPONSE_TEXT_CHARS])
    missing = [k for k in JUDGE_KEYS if k not in parsed]
    if missing:
        raise JudgeResponseError(f"Judge JSON is missing keys {missing}")
    rationale = parsed["rationale"]
    if not isinstance(rationale, str) or not rationale.strip():
        raise JudgeResponseError("Judge 'rationale' must be a non-empty string")
    metrics = EvalMetrics(**{k: _metric(parsed, k) for k in METRIC_KEYS})
    return metrics, rationale.strip()[:MAX_RATIONALE_CHARS]


def parse_judge_verdict(
    text: str,
    *,
    input_tokens: int = 0,
    output_tokens: int = 0,
    response_id: str = "",
    attempts: int = 1,
    cost_usd: float | None = None,
) -> JudgeVerdict:
    """Strictly parse judge JSON output into a ``JudgeVerdict`` (zero third-party deps)."""
    metrics, rationale = parse_judge_json(text)
    return JudgeVerdict(
        metrics=metrics,
        rationale=rationale,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        response_id=response_id,
        attempts=attempts,
        cost_usd=cost_usd,
    )


# ---------------------------------------------------------------------------
# Display & Service Labels
# ---------------------------------------------------------------------------


def judge_display_name(model: str) -> str:
    """Human-readable label for a judge model id (e.g. ``claude-opus-5-5`` -> ``Claude Opus 5.5``)."""
    cleaned = model.strip()
    if cleaned == VERTEX_GENAI_EVAL_MODEL_ID:
        return VERTEX_GENAI_EVAL_LABEL
    match = _CLAUDE_ID_RE.fullmatch(cleaned)
    if not match:
        return cleaned
    family, major, minor = match.groups()
    version = f"{major}.{minor}" if minor else major
    return f"Claude {family.capitalize()} {version}"


def judge_service_label(config_or_model: JudgeConfig | str) -> str:
    """Stage ``service`` label for the evaluate stage built from ``JudgeConfig`` or model identifier."""
    if isinstance(config_or_model, JudgeConfig):
        model = config_or_model.model
    elif isinstance(config_or_model, str) and config_or_model.strip():
        model = config_or_model.strip()
    else:
        raise TypeError("config_or_model must be a JudgeConfig or non-empty model string")
    return f"Vertex AI · {judge_display_name(model)} (judge)"


def judge_service_label_for(label: str) -> str:
    """Per-run ``evaluate`` stage service label for a display label (e.g. ``Claude Opus 5.5``)."""
    if not isinstance(label, str) or not label.strip():
        raise ValueError("label must be a non-empty string")
    return f"Vertex AI · {label.strip()} (judge)"


# ---------------------------------------------------------------------------
# Helpers for Anthropic / Gemini responses (pure Python)
# ---------------------------------------------------------------------------


def _anthropic_endpoint_url(project_id: str, location: str, model: str) -> str:
    host = "aiplatform.googleapis.com" if location == "global" else f"{location}-aiplatform.googleapis.com"
    return f"https://{host}/v1/projects/{project_id}/locations/{location}/publishers/anthropic/models/{model}:rawPredict"


def _anthropic_text(doc: dict[str, Any]) -> str:
    blocks = doc.get("content") if isinstance(doc.get("content"), list) else []
    return "".join(
        str(b.get("text", ""))
        for b in blocks[:_MAX_CONTENT_BLOCKS]
        if isinstance(b, dict) and b.get("type") == "text"
    )


def _anthropic_usage(doc: dict[str, Any]) -> tuple[int, int]:
    usage = doc.get("usage")
    if not isinstance(usage, dict):
        return 0, 0
    return int(usage.get("input_tokens", 0) or 0), int(usage.get("output_tokens", 0) or 0)


def _validate_prompts(system_prompt: str, user_prompt: str) -> None:
    if not isinstance(system_prompt, str) or not system_prompt.strip():
        raise ValueError("system_prompt must be a non-empty string")
    if not isinstance(user_prompt, str) or not user_prompt.strip():
        raise ValueError("user_prompt must be a non-empty string")


# ---------------------------------------------------------------------------
# Claude on Vertex AI (:rawPredict) Judge — Sync & Native Async
# ---------------------------------------------------------------------------


class ClaudeVertexJudge:
    """Claude judge over Vertex AI ``:rawPredict`` backed by ``AnthropicVertexClient``.

    Lazy-imports ``rag_composer.clients.anthropic_vertex`` only on live calls so pure-Python
    consumers can import ``rag_composer.evaluation.judges`` without ``httpx`` installed.
    Supports both synchronous ``score(...)`` and native asynchronous ``score_async(...)``.
    """

    provider: str = PROVIDER_ANTHROPIC_VERTEX

    def __init__(
        self,
        *,
        project_id: str | None = None,
        model: str | None = None,
        location: str | None = None,
        max_tokens: int | None = None,
        attempt_timeout_seconds: float | None = None,
        budget_seconds: float = 90.0,
        config: JudgeConfig | None = None,
        registry: ClientRegistry | None = None,
        token_provider: TokenProvider | TokenCallable | None = None,
        http_client: httpx.Client | None = None,
        async_client: httpx.AsyncClient | None = None,
        send: SyncSendFn | None = None,
        async_send: AsyncSendFn | None = None,
        sleep: Callable[[float], None] = time.sleep,
        async_sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
        client: Any | None = None,
    ) -> None:
        if config is not None:
            if not isinstance(config, JudgeConfig):
                raise TypeError("config must be a JudgeConfig instance or None")
            if config.provider != self.provider:
                raise ValueError(f"ClaudeVertexJudge requires config.provider={self.provider!r}, got {config.provider!r}")

        resolved_model = model if model is not None else (config.model if config is not None else DEFAULT_JUDGE_MODEL)
        resolved_location = (
            location if location is not None else (config.location if config is not None else DEFAULT_JUDGE_LOCATION)
        )
        resolved_max_tokens = (
            max_tokens
            if max_tokens is not None
            else (config.max_tokens if config is not None else DEFAULT_JUDGE_MAX_TOKENS)
        )
        resolved_timeout = (
            attempt_timeout_seconds
            if attempt_timeout_seconds is not None
            else float(config.timeout_seconds if config is not None else DEFAULT_JUDGE_TIMEOUT_SECONDS)
        )

        if not isinstance(resolved_model, str) or not resolved_model.strip():
            raise ValueError("model must be a non-empty string")
        if not isinstance(resolved_location, str) or not resolved_location.strip():
            raise ValueError("location must be a non-empty string")
        if not isinstance(resolved_max_tokens, int) or isinstance(resolved_max_tokens, bool) or resolved_max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        if (
            isinstance(resolved_timeout, bool)
            or not isinstance(resolved_timeout, (int, float))
            or float(resolved_timeout) <= 0
        ):
            raise ValueError("attempt_timeout_seconds must be > 0")
        if (
            isinstance(budget_seconds, bool)
            or not isinstance(budget_seconds, (int, float))
            or float(budget_seconds) <= 0
        ):
            raise ValueError("budget_seconds must be > 0")

        resolved_project = (
            project_id
            if project_id is not None
            else (
                registry.project_id
                if registry is not None
                else (getattr(client, "project_id", None) if client is not None else None)
            )
        )
        if not isinstance(resolved_project, str) or not resolved_project.strip():
            raise ValueError("project_id must be a non-empty string (or provided via registry/client)")

        self.project_id: str = resolved_project.strip()
        self.model: str = resolved_model.strip()
        self.location: str = resolved_location.strip()
        self.max_tokens: int = resolved_max_tokens
        self._attempt_timeout: float = float(resolved_timeout)
        self._budget: float = float(budget_seconds)
        self._registry = registry
        self._token_provider = token_provider
        self._http_client = http_client
        self._async_client = async_client
        self._send = send
        self._async_send = async_send
        self._sleep = sleep
        self._async_sleep = async_sleep
        self._clock = clock
        self._client: Any | None = client
        self._client_lock = threading.Lock()

    @property
    def endpoint_url(self) -> str:
        """Target Vertex AI Anthropic ``:rawPredict`` URL."""
        if self._client is not None and hasattr(self._client, "endpoint_url"):
            return str(self._client.endpoint_url)
        return _anthropic_endpoint_url(self.project_id, self.location, self.model)

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        with self._client_lock:
            if self._client is None:
                try:
                    from rag_composer.clients.anthropic_vertex import AnthropicVertexClient
                except ImportError as exc:
                    raise RuntimeError(
                        "httpx and google-auth are required for ClaudeVertexJudge; "
                        "install with `pip install 'rag-composer[gcp-rest]'`"
                    ) from exc
                self._client = AnthropicVertexClient(
                    project_id=self.project_id,
                    model=self.model,
                    location=self.location,
                    attempt_timeout_seconds=self._attempt_timeout,
                    budget_seconds=self._budget,
                    token_provider=self._token_provider,
                    registry=self._registry,
                    http_client=self._http_client,
                    async_client=self._async_client,
                    send=self._send,
                    async_send=self._async_send,
                    sleep=self._sleep,
                    async_sleep=self._async_sleep,
                    clock=self._clock,
                    error_cls=JudgeHTTPError,  # type: ignore[arg-type]
                )
            return self._client

    def _body(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        # Omit ``temperature``: Claude Opus on Vertex AI rejects ``temperature`` with HTTP 400.
        return {
            "anthropic_version": ANTHROPIC_VERTEX_VERSION,
            "max_tokens": self.max_tokens,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }

    def _parse_doc(self, doc: Any, attempts: int) -> JudgeVerdict:
        if not isinstance(doc, dict):
            raise JudgeResponseError("rawPredict response must be a JSON object")
        input_tokens, output_tokens = _anthropic_usage(doc)
        return parse_judge_verdict(
            _anthropic_text(doc),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            response_id=str(doc.get("id", "") or ""),
            attempts=attempts,
        )

    def score(self, system_prompt: str, user_prompt: str) -> JudgeVerdict:
        """Synchronously score a case with Claude on Vertex AI (bounded retries on 429/5xx)."""
        _validate_prompts(system_prompt, user_prompt)
        doc, attempts = self._get_client().post_messages(self._body(system_prompt, user_prompt))
        return self._parse_doc(doc, attempts)

    async def score_async(self, system_prompt: str, user_prompt: str) -> JudgeVerdict:
        """Asynchronously score a case with Claude on Vertex AI (bounded retries on 429/5xx)."""
        _validate_prompts(system_prompt, user_prompt)
        doc, attempts = await self._get_client().post_messages_async(self._body(system_prompt, user_prompt))
        return self._parse_doc(doc, attempts)


# Backwards-compatible alias for rag-arena naming.
AnthropicVertexJudge = ClaudeVertexJudge


# ---------------------------------------------------------------------------
# Gemini Structured-Output Judge — Sync & Async (lazy google.genai)
# ---------------------------------------------------------------------------


class GeminiJudge:
    """Structured-output Gemini judge (``temperature=0``, ``thinking_level=LOW``).

    Lazy-imports ``google.genai`` ONLY inside live calls when no ``genai_client`` is injected.
    Supports both synchronous ``score(...)`` and asynchronous ``score_async(...)``.
    """

    provider: str = PROVIDER_VERTEX_GEMINI

    def __init__(
        self,
        *,
        project_id: str | None = None,
        model: str | None = None,
        location: str | None = None,
        max_tokens: int | None = None,
        config: JudgeConfig | None = None,
        genai_client: Any | None = None,
        credentials: Any | None = None,
    ) -> None:
        if config is not None:
            if not isinstance(config, JudgeConfig):
                raise TypeError("config must be a JudgeConfig instance or None")
            if config.provider != "gemini":
                raise ValueError(f"GeminiJudge requires config.provider='gemini', got {config.provider!r}")

        resolved_model = model if model is not None else (config.model if config is not None else "gemini-3.8-flash")
        resolved_location = (
            location if location is not None else (config.location if config is not None else DEFAULT_JUDGE_LOCATION)
        )
        resolved_max_tokens = (
            max_tokens
            if max_tokens is not None
            else (config.max_tokens if config is not None else DEFAULT_JUDGE_MAX_TOKENS)
        )

        if not isinstance(resolved_model, str) or not resolved_model.strip():
            raise ValueError("model must be a non-empty string")
        if not isinstance(resolved_location, str) or not resolved_location.strip():
            raise ValueError("location must be a non-empty string")
        if not isinstance(resolved_max_tokens, int) or isinstance(resolved_max_tokens, bool) or resolved_max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        if genai_client is None and (not isinstance(project_id, str) or not project_id.strip()):
            raise ValueError("Specify either genai_client or a non-empty project_id")

        self.project_id: str = project_id.strip() if isinstance(project_id, str) else ""
        self.model: str = resolved_model.strip()
        self.location: str = resolved_location.strip()
        self.max_tokens: int = resolved_max_tokens
        self._genai_client: Any | None = genai_client
        self._credentials = credentials
        self._client_lock = threading.Lock()

    def _get_genai_client(self) -> Any:
        if self._genai_client is not None:
            return self._genai_client
        with self._client_lock:
            if self._genai_client is None:
                try:
                    from google import genai
                except ImportError as exc:
                    raise RuntimeError(
                        "google-genai is required for GeminiJudge without an injected genai_client; "
                        "install with `pip install 'rag-composer[vertex]'`"
                    ) from exc
                kwargs: dict[str, Any] = {
                    "vertexai": True,
                    "project": self.project_id,
                    "location": self.location,
                }
                if self._credentials is not None:
                    kwargs["credentials"] = self._credentials
                self._genai_client = genai.Client(**kwargs)
            return self._genai_client

    def _generation_config(self, system_prompt: str) -> dict[str, Any]:
        return {
            "system_instruction": system_prompt,
            "temperature": 0.0,
            "max_output_tokens": self.max_tokens,
            "response_mime_type": "application/json",
            "response_schema": _GEMINI_SCHEMA,
            "thinking_config": {"thinking_level": "LOW"},
        }

    def _parse_response(self, response: Any) -> JudgeVerdict:
        meta = getattr(response, "usage_metadata", None)
        output = int(getattr(meta, "candidates_token_count", 0) or 0) + int(
            getattr(meta, "thoughts_token_count", 0) or 0
        )
        return parse_judge_verdict(
            str(getattr(response, "text", "") or ""),
            input_tokens=int(getattr(meta, "prompt_token_count", 0) or 0),
            output_tokens=output,
            response_id=str(getattr(response, "response_id", "") or ""),
            attempts=1,
        )

    def score(self, system_prompt: str, user_prompt: str) -> JudgeVerdict:
        """Synchronously score a case using Gemini structured JSON output."""
        _validate_prompts(system_prompt, user_prompt)
        response = self._get_genai_client().models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=self._generation_config(system_prompt),
        )
        return self._parse_response(response)

    async def score_async(self, system_prompt: str, user_prompt: str) -> JudgeVerdict:
        """Asynchronously score a case via ``client.aio`` when available, else a worker thread."""
        _validate_prompts(system_prompt, user_prompt)
        client = self._get_genai_client()
        aio = getattr(client, "aio", None)
        aio_models = getattr(aio, "models", None) if aio is not None else None
        aio_gen = getattr(aio_models, "generate_content", None) if aio_models is not None else None
        if callable(aio_gen):
            response = await aio_gen(
                model=self.model,
                contents=user_prompt,
                config=self._generation_config(system_prompt),
            )
            return self._parse_response(response)
        return await asyncio.to_thread(self.score, system_prompt, user_prompt)


__all__ = [
    "ANTHROPIC_VERTEX_VERSION",
    "AnthropicVertexJudge",
    "AsyncJudge",
    "ClaudeVertexJudge",
    "GeminiJudge",
    "JUDGE_KEYS",
    "Judge",
    "JudgeError",
    "JudgeHTTPError",
    "JudgeResponseError",
    "JudgeResult",
    "JudgeVerdict",
    "MAX_RATIONALE_CHARS",
    "METRIC_KEYS",
    "PROVIDER_ANTHROPIC_VERTEX",
    "PROVIDER_VERTEX_GEMINI",
    "PROVIDER_VERTEX_GENAI_EVAL",
    "VERTEX_GENAI_EVAL_LABEL",
    "VERTEX_GENAI_EVAL_MODEL_ID",
    "VertexEvalResult",
    "judge_display_name",
    "judge_service_label",
    "judge_service_label_for",
    "parse_judge_json",
    "parse_judge_verdict",
]
