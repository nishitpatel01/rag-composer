"""Discovery Engine (Vertex AI Search) Ranking API REST v1 client (sync + async).

``POST https://discoveryengine.googleapis.com/v1/projects/<p>/locations/global/rankingConfigs/default_ranking_config:rank``
with ``Authorization: Bearer <token>`` and ``x-goog-user-project: <p>``.

Invariants:
* Up to 1,000 records per request; explicit character bounds (title <= 200, content <= 3,600) with visible truncation flag.
* Strict response validation: every returned record ID must belong to the sent set and carry a numeric score.
* Bounded retries (``<= MAX_ATTEMPTS``) ONLY on transient ``429``/``5xx``/timeouts within the caller's budget.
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

RANKING_HOST = "https://discoveryengine.googleapis.com"
RANKING_CONFIG = "default_ranking_config"
DEFAULT_RANKING_MODEL = "semantic-ranker-default-004"
RETRYABLE_STATUS: frozenset[int] = frozenset({429, 500, 502, 503, 504})
MAX_ATTEMPTS = 3
BACKOFF_BASE_SECONDS = 0.5
MAX_RECORDS_PER_REQUEST = 1000
MAX_RECORD_CONTENT_CHARS = 3600
MAX_RECORD_TITLE_CHARS = 200
_MIN_ATTEMPT_SECONDS = 0.5
_MAX_ERROR_BODY_CHARS = 500
_MAX_QUERY_CHARS = 4000
_PROJECT_NUMBER_RE = re.compile(r"projects/\d+")


class RankingError(RuntimeError):
    """Base error raised by ``RankingClient`` on HTTP failures or malformed API payloads."""


class RankingHTTPError(RankingError):
    """Non-2xx answer from the Ranking API (after bounded retries when the status is retryable)."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


class RankingResponseError(RankingError, ValueError):
    """A 200 response that does not score exactly the records that were sent."""


@dataclass(frozen=True)
class RankRecord:
    """One record sent to ``rank`` (content already bounded to the documented per-record limit)."""

    id: str
    title: str
    content: str
    content_truncated: bool = False

    def to_body(self) -> dict[str, str]:
        return {"id": self.id, "title": self.title, "content": self.content}


@dataclass(frozen=True)
class RankResult:
    """Scores keyed by record id, in returned order (descending score), plus call provenance."""

    scores: tuple[tuple[str, float], ...]
    attempts: int
    duration_ms: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "scores": [{"id": rid, "score": score} for rid, score in self.scores],
            "attempts": self.attempts,
            "duration_ms": self.duration_ms,
        }


RankResponse = RankResult


def ranking_url(project_id: str) -> str:
    if not isinstance(project_id, str) or not project_id.strip():
        raise ValueError("project_id must be a non-empty string")
    return f"{RANKING_HOST}/v1/projects/{project_id.strip()}/locations/global/rankingConfigs/{RANKING_CONFIG}:rank"


def make_record(record_id: str, title: str, content: str) -> RankRecord:
    """Build a bounded record: title <= 200 chars, content <= 3,600 chars (truncation is flagged, never hidden)."""
    if not isinstance(record_id, str) or not record_id.strip():
        raise ValueError("record id must be a non-empty string")
    if not isinstance(content, str) or not content.strip():
        raise ValueError(f"record {record_id} has empty content")
    clean_title = " ".join(str(title or "").split())[:MAX_RECORD_TITLE_CHARS]
    body = content.strip()
    return RankRecord(
        id=record_id,
        title=clean_title,
        content=body[:MAX_RECORD_CONTENT_CHARS],
        content_truncated=len(body) > MAX_RECORD_CONTENT_CHARS,
    )


def redact_project(message: str, project_id: str) -> str:
    out = str(message or "")
    project = (project_id or "").strip()
    if project:
        out = out.replace(project, "${GCP_PROJECT_ID}")
    return _PROJECT_NUMBER_RE.sub("projects/${GCP_PROJECT_NUMBER}", out)


def parse_rank_response(doc: Any, *, sent_ids: Sequence[str], top_n: int) -> tuple[tuple[str, float], ...]:
    """Return ``((id, score), ...)`` in returned order; exactly ``top_n`` distinct sent ids with numeric scores."""
    if not isinstance(doc, dict) or not isinstance(doc.get("records"), list):
        raise RankingResponseError("Ranking API response has no 'records' list")
    allowed = set(sent_ids)
    out: list[tuple[str, float]] = []
    for rec in doc["records"][: len(sent_ids) + 1]:
        rid = rec.get("id") if isinstance(rec, dict) else None
        score = rec.get("score") if isinstance(rec, dict) else None
        if rid not in allowed:
            raise RankingResponseError(f"Ranking API returned an unknown record id {rid!r}")
        if not isinstance(score, (int, float)) or isinstance(score, bool):
            raise RankingResponseError(f"Ranking API returned no numeric score for record {rid!r}")
        out.append((str(rid), float(score)))
    if len(out) != top_n or len({rid for rid, _ in out}) != len(out):
        raise RankingResponseError(f"Ranking API scored {len(out)} records (distinct ids required) for topN={top_n}")
    return tuple(out)


class RankingClient:
    """Sync + async client for the Discovery Engine Semantic Ranking API."""

    def __init__(
        self,
        *,
        project_id: str | None = None,
        model: str = DEFAULT_RANKING_MODEL,
        attempt_timeout_seconds: float = 15.0,
        budget_seconds: float = 30.0,
        token_provider: TokenProvider | TokenCallable | None = None,
        registry: ClientRegistry | None = None,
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
        if not isinstance(resolved_project, str) or not resolved_project.strip():
            raise ValueError("project_id must be a non-empty string (or provided via registry)")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        if attempt_timeout_seconds <= 0 or budget_seconds <= 0:
            raise ValueError("attempt_timeout_seconds and budget_seconds must be > 0")
        if token_provider is not None and not isinstance(token_provider, TokenProvider) and not callable(token_provider):
            raise TypeError("token_provider must be a TokenProvider or callable")

        self.project_id = resolved_project.strip()
        self.model = model.strip()
        self.endpoint_url = ranking_url(self.project_id)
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

    def body(self, query: str, records: Sequence[RankRecord], top_n: int) -> dict[str, Any]:
        """Build and validate the JSON request body sent to ``:rank``."""
        if not isinstance(query, str) or not query.strip() or len(query) > _MAX_QUERY_CHARS:
            raise ValueError(f"query must be a non-empty string of at most {_MAX_QUERY_CHARS} characters")
        record_list = list(records)
        if not record_list or len(record_list) > MAX_RECORDS_PER_REQUEST:
            raise ValueError(f"records must contain 1..{MAX_RECORDS_PER_REQUEST} items, got {len(record_list)}")
        if len({r.id for r in record_list}) != len(record_list):
            raise ValueError("record ids must be unique")
        if not isinstance(top_n, int) or isinstance(top_n, bool) or not 1 <= top_n <= len(record_list):
            raise ValueError(f"top_n must be an integer in [1, {len(record_list)}]")
        return {
            "model": self.model,
            "query": query.strip(),
            "topN": top_n,
            "records": [r.to_body() for r in record_list],
            "ignoreRecordDetailsInResponse": True,
        }

    def _headers_from_token(self, token: str) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {token}",
            "x-goog-user-project": self.project_id,
            "Content-Type": "application/json",
        }

    def headers(self) -> dict[str, str]:
        return self._headers_from_token(resolve_token_sync(self._token_provider))

    def _http_error(self, response: httpx.Response) -> RankingHTTPError:
        text = redact_project(response.text[:_MAX_ERROR_BODY_CHARS], self.project_id)
        return RankingHTTPError(response.status_code, f"Ranking API HTTP {response.status_code}: {text}")

    def _post_once_sync(self, body: dict[str, Any], timeout: float) -> httpx.Response:
        headers = self._headers_from_token(resolve_token_sync(self._token_provider))
        if self._send is not None:
            return self._send("POST", self.endpoint_url, json=body, headers=headers, timeout=timeout)
        if self._post is not None:
            return self._post(self.endpoint_url, json=body, headers=headers, timeout=timeout)
        return send_sync(
            "POST",
            self.endpoint_url,
            registry=self._registry,
            http_client=self._http_client,
            headers=headers,
            json=body,
            timeout=httpx.Timeout(timeout),
        )

    async def _post_once_async(self, body: dict[str, Any], timeout: float) -> httpx.Response:
        token = await resolve_token_async(self._token_provider)
        headers = self._headers_from_token(token)
        return await send_async(
            "POST",
            self.endpoint_url,
            registry=self._registry,
            async_client=self._async_client,
            async_send=self._async_send,
            headers=headers,
            json=body,
            timeout=httpx.Timeout(timeout),
        )

    def _post_with_retries_sync(self, body: dict[str, Any]) -> tuple[Any, int]:
        deadline = self._clock() + self._budget
        last_error: Exception | None = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            remaining = deadline - self._clock()
            if remaining < _MIN_ATTEMPT_SECONDS:
                break
            try:
                response = self._post_once_sync(body, min(self._attempt_timeout, remaining))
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
            raise TimeoutError(f"Ranking API budget ({self._budget:.0f} s) exhausted before the first attempt")
        raise last_error

    async def _post_with_retries_async(self, body: dict[str, Any]) -> tuple[Any, int]:
        deadline = self._clock() + self._budget
        last_error: Exception | None = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            remaining = deadline - self._clock()
            if remaining < _MIN_ATTEMPT_SECONDS:
                break
            try:
                response = await self._post_once_async(body, min(self._attempt_timeout, remaining))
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
            raise TimeoutError(f"Ranking API budget ({self._budget:.0f} s) exhausted before the first attempt")
        raise last_error

    def rank(self, query: str, records: Sequence[RankRecord], top_n: int | None = None) -> RankResult:
        """Synchronously rerank ``records`` against ``query`` and validate all returned IDs and scores."""
        record_list = list(records)
        effective_top_n = len(record_list) if top_n is None else top_n
        payload = self.body(query, record_list, effective_top_n)
        start = self._clock()
        doc, attempts = self._post_with_retries_sync(payload)
        scores = parse_rank_response(doc, sent_ids=[r.id for r in record_list], top_n=effective_top_n)
        return RankResult(
            scores=scores,
            attempts=attempts,
            duration_ms=max(0, int((self._clock() - start) * 1000)),
        )

    async def rank_async(self, query: str, records: Sequence[RankRecord], top_n: int | None = None) -> RankResult:
        """Asynchronously rerank ``records`` against ``query`` and validate all returned IDs and scores."""
        record_list = list(records)
        effective_top_n = len(record_list) if top_n is None else top_n
        payload = self.body(query, record_list, effective_top_n)
        start = self._clock()
        doc, attempts = await self._post_with_retries_async(payload)
        scores = parse_rank_response(doc, sent_ids=[r.id for r in record_list], top_n=effective_top_n)
        return RankResult(
            scores=scores,
            attempts=attempts,
            duration_ms=max(0, int((self._clock() - start) * 1000)),
        )


__all__ = [
    "BACKOFF_BASE_SECONDS",
    "DEFAULT_RANKING_MODEL",
    "MAX_ATTEMPTS",
    "MAX_RECORDS_PER_REQUEST",
    "MAX_RECORD_CONTENT_CHARS",
    "MAX_RECORD_TITLE_CHARS",
    "RANKING_CONFIG",
    "RANKING_HOST",
    "RETRYABLE_STATUS",
    "RankRecord",
    "RankResponse",
    "RankResult",
    "RankingClient",
    "RankingError",
    "RankingHTTPError",
    "RankingResponseError",
    "make_record",
    "parse_rank_response",
    "ranking_url",
    "redact_project",
]
