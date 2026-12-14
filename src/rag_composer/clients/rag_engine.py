"""Vertex AI RAG Engine REST v1 client (sync + async) with regional singleton safety guards.

Supports ``:retrieveContexts``, ``RagCorpus`` CRUD, ``ragFiles:import``, ``ragFiles.list``, and bounded LRO
polling over pooled HTTP/2 transports — with zero heavy ``google-cloud-aiplatform`` dependency.

Invariants:
* Host: ``https://<loc>-aiplatform.googleapis.com`` (regional only; ``global`` is rejected at the boundary).
* Regional singleton safety guard: any ``POST``/``PATCH``/``DELETE`` against ``ragEngineConfig`` that either
  uses ``DELETE`` or carries an ``unprovisioned`` key anywhere in the JSON body (detected by
  ``_contains_unprovisioned_key``) is rejected BEFORE any HTTP call is sent, protecting existing corpora.
* Bounded retries (``<= MAX_ATTEMPTS``) ONLY on ``429``/``5xx``/timeouts inside the caller's budget.
* Every error message redacts ``${GCP_PROJECT_ID}`` and ``projects/${GCP_PROJECT_NUMBER}``.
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
from rag_composer.clients.vertex_search import (
    BACKOFF_BASE_SECONDS,
    MAX_ATTEMPTS,
    MAX_OPERATION_POLLS,
    OperationFailedError,
    OperationTimeoutError,
    RETRYABLE_STATUS,
    redact_resource_text,
)

MAX_URIS_PER_IMPORT = 25
MAX_CONTEXTS = 50
_MIN_ATTEMPT_SECONDS = 0.5
_MAX_ERROR_BODY_CHARS = 1500
_MAX_GUARD_DEPTH = 16
_REGION_RE = re.compile(r"[a-z]+-[a-z]+[0-9]+")
_ID_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,62}")
_MODEL_ID_RE = re.compile(r"[a-z0-9][a-z0-9._-]{0,110}(?:@[a-z0-9._-]{1,16})?")


class RagEngineHTTPError(RuntimeError):
    """Non-2xx answer from Vertex AI RAG Engine (after bounded retries when the status is retryable)."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


def aiplatform_host(location: str) -> str:
    """Regional Vertex AI endpoint host (``RagCorpus`` is regional; ``global`` is rejected)."""
    if not isinstance(location, str) or not _REGION_RE.fullmatch(location.strip()):
        raise ValueError(
            f"invalid regional Vertex AI RAG Engine location (expected e.g. 'us-central1'): {location!r}"
        )
    return f"https://{location.strip()}-aiplatform.googleapis.com"


def _short_id(value: str, name: str) -> str:
    if not isinstance(value, str) or not _ID_RE.fullmatch(value.strip()):
        raise ValueError(f"{name} must be a short RAG Engine id (not a full resource path), got {value!r}")
    return value.strip()


def _contains_unprovisioned_key(value: Any, _depth: int = 0) -> bool:
    """Return ``True`` when any nested dict in ``value`` carries the destructive ``unprovisioned`` tier key."""
    if _depth > _MAX_GUARD_DEPTH:
        raise ValueError("request body nesting exceeds guard bound")
    if isinstance(value, dict):
        if "unprovisioned" in value:
            return True
        return any(_contains_unprovisioned_key(v, _depth + 1) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_unprovisioned_key(item, _depth + 1) for item in value)
    return False


def classify_engine_config(doc: dict[str, Any] | None) -> str:
    """Classify a ``GoogleCloudAiplatformV1RagEngineConfig`` JSON payload into its active DB mode."""
    if not isinstance(doc, dict):
        return "unprovisioned"
    cfg = doc.get("ragManagedDbConfig")
    if not isinstance(cfg, dict) or not cfg or "unprovisioned" in cfg:
        return "unprovisioned"
    if "serverless" in cfg:
        return "serverless"
    if "enterprise" in cfg:
        return "enterprise"
    spanner = cfg.get("spanner")
    if isinstance(spanner, dict):
        if "unprovisioned" in spanner:
            return "unprovisioned"
        if "scaled" in spanner:
            return "spanner_scaled"
        if "basic" in spanner:
            return "spanner_basic"
        return "spanner"
    if "scaled" in cfg:
        return "scaled"
    if "basic" in cfg:
        return "basic"
    return sorted(str(k) for k in cfg.keys())[0]


def extract_short_corpus_id(resource_name: str) -> str:
    """Extract ``<short_id>`` from ``projects/<p>/locations/<loc>/ragCorpora/<short_id>``."""
    if not isinstance(resource_name, str) or "/ragCorpora/" not in resource_name:
        raise ValueError(f"expected a RagCorpus resource name (.../ragCorpora/<id>), got {resource_name!r}")
    short_id = resource_name.rsplit("/ragCorpora/", 1)[-1].strip().strip("/")
    if not short_id or "/" in short_id:
        raise ValueError(f"invalid RagCorpus resource name: {resource_name!r}")
    return _short_id(short_id, "corpus_id")


@dataclass(frozen=True)
class RagEngineResources:
    """Vertex AI RAG Engine paths for one project + region + optional short corpus id."""

    project_id: str
    location: str
    corpus_id: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.project_id, str) or not self.project_id.strip():
            raise ValueError("project_id must be a non-empty string")
        aiplatform_host(self.location)
        if self.corpus_id:
            _short_id(self.corpus_id, "corpus_id")

    @property
    def parent_path(self) -> str:
        return f"projects/{self.project_id.strip()}/locations/{self.location.strip()}"

    @property
    def engine_config_path(self) -> str:
        return f"{self.parent_path}/ragEngineConfig"

    @property
    def corpora_path(self) -> str:
        return f"{self.parent_path}/ragCorpora"

    @property
    def corpus_path(self) -> str:
        return f"{self.corpora_path}/{_short_id(self.corpus_id, 'corpus_id')}"

    @property
    def corpus_label(self) -> str:
        """Identity-free label: ``ragCorpora/<short_id>``."""
        return f"ragCorpora/{_short_id(self.corpus_id, 'corpus_id')}"

    def publisher_model_endpoint(self, model: str) -> str:
        if not isinstance(model, str) or not _MODEL_ID_RE.fullmatch(model.strip()):
            raise ValueError(f"invalid publisher model id: {model!r}")
        return f"{self.parent_path}/publishers/google/models/{model.strip()}"


def corpus_body(
    res: RagEngineResources,
    *,
    display_name: str,
    embedding_model: str = "text-embedding-005",
    description: str = "",
) -> dict[str, Any]:
    """REST v1 ``RagCorpus`` payload using managed KNN vector search and publisher embedding model."""
    if not isinstance(display_name, str) or not display_name.strip():
        raise ValueError("display_name must be non-empty")
    return {
        "displayName": display_name.strip(),
        "description": description,
        "vectorDbConfig": {
            "ragManagedDb": {"knn": {}},
            "ragEmbeddingModelConfig": {
                "vertexPredictionEndpoint": {
                    "endpoint": res.publisher_model_endpoint(embedding_model),
                }
            },
        },
    }


def build_retrieve_body(
    query: str,
    *,
    corpus_path: str,
    top_k: int = 10,
    rag_file_ids: Sequence[str] = (),
    vector_distance_threshold: float | None = None,
) -> dict[str, Any]:
    """Build a validated REST v1 ``RetrieveContextsRequest`` JSON body."""
    if not isinstance(query, str) or not query.strip() or len(query) > 4000:
        raise ValueError("query must be a non-empty string of at most 4000 characters")
    if not isinstance(corpus_path, str) or "/ragCorpora/" not in corpus_path:
        raise ValueError(f"corpus_path must be a full RagCorpus resource path, got {corpus_path!r}")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= MAX_CONTEXTS:
        raise ValueError(f"top_k must be in [1, {MAX_CONTEXTS}], got {top_k!r}")

    resource: dict[str, Any] = {"ragCorpus": corpus_path.strip()}
    if rag_file_ids:
        resource["ragFileIds"] = [str(fid).strip() for fid in rag_file_ids if str(fid).strip()]
    retrieval_cfg: dict[str, Any] = {"topK": top_k}
    if vector_distance_threshold is not None:
        retrieval_cfg["filter"] = {"vectorDistanceThreshold": float(vector_distance_threshold)}
    return {
        "vertexRagStore": {"ragResources": [resource]},
        "query": {
            "text": query.strip(),
            "ragRetrievalConfig": retrieval_cfg,
        },
    }


def import_rag_files_body(
    uris: Sequence[str],
    *,
    chunk_size: int = 512,
    chunk_overlap: int = 100,
    max_embedding_requests_per_min: int = 1000,
) -> dict[str, Any]:
    """Build a REST v1 ``ImportRagFilesRequest`` JSON body for 1..25 explicit ``gs://`` URIs."""
    uri_list = list(uris)
    if not uri_list or len(uri_list) > MAX_URIS_PER_IMPORT:
        raise ValueError(f"ragFiles:import batch needs 1..{MAX_URIS_PER_IMPORT} URIs, got {len(uri_list)}")
    if any(not isinstance(u, str) or not u.startswith("gs://") for u in uri_list):
        raise ValueError("every ragFiles:import URI must start with 'gs://'")
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or not 64 <= chunk_size <= 2048:
        raise ValueError(f"chunk_size must be in [64, 2048], got {chunk_size!r}")
    if not isinstance(chunk_overlap, int) or isinstance(chunk_overlap, bool) or not 0 <= chunk_overlap < chunk_size:
        raise ValueError(f"chunk_overlap must be in [0, chunk_size), got {chunk_overlap!r}")
    return {
        "importRagFilesConfig": {
            "gcsSource": {"uris": uri_list},
            "ragFileTransformationConfig": {
                "ragFileChunkingConfig": {
                    "fixedLengthChunking": {
                        "chunkSize": chunk_size,
                        "chunkOverlap": chunk_overlap,
                    }
                }
            },
            "maxEmbeddingRequestsPerMin": int(max_embedding_requests_per_min),
        }
    }


def _is_lro_payload(resp: Any) -> bool:
    return (
        isinstance(resp, dict)
        and isinstance(resp.get("name"), str)
        and ("done" in resp or "/operations/" in resp["name"])
    )


class VertexRagClient:
    """Sync + async bounded-retry REST v1 client for Vertex AI RAG Engine in one project/region."""

    def __init__(
        self,
        *,
        project_id: str | None = None,
        location: str | None = None,
        token_provider: TokenProvider | TokenCallable | None = None,
        registry: ClientRegistry | None = None,
        attempt_timeout_seconds: float = 30.0,
        budget_seconds: float = 90.0,
        http_client: httpx.Client | None = None,
        async_client: httpx.AsyncClient | None = None,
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
        self.location = resolved_location.strip() if isinstance(resolved_location, str) else resolved_location
        self.host = aiplatform_host(self.location)
        self.resources = RagEngineResources(project_id=self.project_id, location=self.location)
        if token_provider is not None:
            self._token_provider: TokenProvider | TokenCallable = token_provider
        elif registry is not None:
            self._token_provider = registry.token_provider
        else:
            self._token_provider = ensure_token_provider(None)
        self._attempt_timeout = float(attempt_timeout_seconds)
        self._budget = float(budget_seconds)
        self._registry = registry
        self._http_client = http_client
        self._async_client = async_client
        self._send = send
        self._async_send = async_send
        self._sleep = sleep
        self._async_sleep = async_sleep
        self._clock = clock

    def _headers_from_token(self, token: str) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {token}",
            "x-goog-user-project": self.project_id,
            "Content-Type": "application/json; charset=utf-8",
        }

    def headers(self) -> dict[str, str]:
        return self._headers_from_token(resolve_token_sync(self._token_provider))

    def _error(self, response: httpx.Response, method: str, path: str) -> RagEngineHTTPError:
        body = redact_resource_text(response.text[:_MAX_ERROR_BODY_CHARS], self.project_id)
        where = redact_resource_text(path, self.project_id)
        return RagEngineHTTPError(
            response.status_code,
            f"Vertex AI RAG Engine {method} {where} HTTP {response.status_code}: {body}",
        )

    def _enforce_safety_guards(self, method: str, path: str, body: dict[str, Any] | None) -> None:
        if method in ("POST", "PATCH", "DELETE") and "ragEngineConfig" in path:
            if method == "DELETE" or _contains_unprovisioned_key(body):
                raise ValueError(
                    "Refusing to unprovision or delete regional ragEngineConfig: "
                    "doing so destroys all RAG corpora in the region"
                )

    def _resolve_corpus_path(self, corpus_path: str | None = None, corpus_id: str | None = None) -> str:
        if corpus_path and "/ragCorpora/" in corpus_path:
            return corpus_path.strip().rstrip("/")
        if corpus_id:
            return RagEngineResources(self.project_id, self.location, corpus_id).corpus_path
        if corpus_path:
            return RagEngineResources(self.project_id, self.location, corpus_path).corpus_path
        raise ValueError("Either corpus_path or corpus_id must be provided")

    def request(
        self,
        method: str,
        path: str,
        *,
        body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], int]:
        """Synchronously issue one REST call under ``/v1/<path>``; returns ``(json_dict, attempts)``."""
        if method not in ("GET", "POST", "PATCH", "DELETE"):
            raise ValueError(f"unsupported method {method!r}")
        self._enforce_safety_guards(method, path, body)
        url = f"{self.host}/v1/{path.lstrip('/')}"
        deadline = self._clock() + self._budget
        last: Exception | None = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            remaining = deadline - self._clock()
            if remaining < _MIN_ATTEMPT_SECONDS:
                break
            token = resolve_token_sync(self._token_provider)
            try:
                response = send_sync(
                    method,
                    url,
                    registry=self._registry,
                    http_client=self._http_client,
                    send=self._send,
                    headers=self._headers_from_token(token),
                    json=body,
                    params=params,
                    timeout=httpx.Timeout(min(self._attempt_timeout, remaining)),
                )
            except httpx.TimeoutException as exc:
                last = exc
            else:
                if response.status_code in (200, 204):
                    return (response.json() if response.text.strip() else {}), attempt
                last = self._error(response, method, path)
                if response.status_code not in RETRYABLE_STATUS:
                    raise last
            if attempt < MAX_ATTEMPTS:
                self._sleep(BACKOFF_BASE_SECONDS * (2 ** (attempt - 1)))
        if last is None:
            raise TimeoutError(f"Vertex AI RAG Engine budget ({self._budget:.0f} s) exhausted before the first attempt")
        raise last

    async def request_async(
        self,
        method: str,
        path: str,
        *,
        body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], int]:
        """Asynchronously issue one REST call under ``/v1/<path>``; returns ``(json_dict, attempts)``."""
        if method not in ("GET", "POST", "PATCH", "DELETE"):
            raise ValueError(f"unsupported method {method!r}")
        self._enforce_safety_guards(method, path, body)
        url = f"{self.host}/v1/{path.lstrip('/')}"
        deadline = self._clock() + self._budget
        last: Exception | None = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            remaining = deadline - self._clock()
            if remaining < _MIN_ATTEMPT_SECONDS:
                break
            token = await resolve_token_async(self._token_provider)
            try:
                response = await send_async(
                    method,
                    url,
                    registry=self._registry,
                    async_client=self._async_client,
                    async_send=self._async_send,
                    headers=self._headers_from_token(token),
                    json=body,
                    params=params,
                    timeout=httpx.Timeout(min(self._attempt_timeout, remaining)),
                )
            except httpx.TimeoutException as exc:
                last = exc
            else:
                if response.status_code in (200, 204):
                    return (response.json() if response.text.strip() else {}), attempt
                last = self._error(response, method, path)
                if response.status_code not in RETRYABLE_STATUS:
                    raise last
            if attempt < MAX_ATTEMPTS:
                await self._async_sleep(BACKOFF_BASE_SECONDS * (2 ** (attempt - 1)))
        if last is None:
            raise TimeoutError(f"Vertex AI RAG Engine budget ({self._budget:.0f} s) exhausted before the first attempt")
        raise last

    def get_or_none(self, path: str) -> dict[str, Any] | None:
        """Synchronously GET a resource; return ``None`` only for HTTP 404."""
        try:
            doc, _ = self.request("GET", path)
        except RagEngineHTTPError as exc:
            if exc.status_code == 404:
                return None
            raise
        return doc

    async def get_or_none_async(self, path: str) -> dict[str, Any] | None:
        """Asynchronously GET a resource; return ``None`` only for HTTP 404."""
        try:
            doc, _ = await self.request_async("GET", path)
        except RagEngineHTTPError as exc:
            if exc.status_code == 404:
                return None
            raise
        return doc

    def retrieve_contexts(
        self,
        query: str,
        *,
        corpus_path: str | None = None,
        corpus_id: str | None = None,
        top_k: int = 10,
        rag_file_ids: Sequence[str] = (),
        vector_distance_threshold: float | None = None,
    ) -> tuple[dict[str, Any], int]:
        """Synchronously invoke ``POST <parent>:retrieveContexts``."""
        resolved = self._resolve_corpus_path(corpus_path, corpus_id)
        body = build_retrieve_body(
            query,
            corpus_path=resolved,
            top_k=top_k,
            rag_file_ids=rag_file_ids,
            vector_distance_threshold=vector_distance_threshold,
        )
        return self.request("POST", f"{self.resources.parent_path}:retrieveContexts", body=body)

    async def retrieve_contexts_async(
        self,
        query: str,
        *,
        corpus_path: str | None = None,
        corpus_id: str | None = None,
        top_k: int = 10,
        rag_file_ids: Sequence[str] = (),
        vector_distance_threshold: float | None = None,
    ) -> tuple[dict[str, Any], int]:
        """Asynchronously invoke ``POST <parent>:retrieveContexts``."""
        resolved = self._resolve_corpus_path(corpus_path, corpus_id)
        body = build_retrieve_body(
            query,
            corpus_path=resolved,
            top_k=top_k,
            rag_file_ids=rag_file_ids,
            vector_distance_threshold=vector_distance_threshold,
        )
        return await self.request_async("POST", f"{self.resources.parent_path}:retrieveContexts", body=body)

    def create_corpus(
        self,
        *,
        display_name: str,
        embedding_model: str = "text-embedding-005",
        description: str = "",
        wait: bool = False,
        deadline_seconds: float = 300.0,
        interval_seconds: float = 2.0,
    ) -> dict[str, Any]:
        """Synchronously create a ``RagCorpus`` (optionally polling its LRO to completion)."""
        payload = corpus_body(
            self.resources,
            display_name=display_name,
            embedding_model=embedding_model,
            description=description,
        )
        resp, _ = self.request("POST", self.resources.corpora_path, body=payload)
        if wait and _is_lro_payload(resp):
            return self.poll_operation(resp, deadline_seconds=deadline_seconds, interval_seconds=interval_seconds)
        return resp

    async def create_corpus_async(
        self,
        *,
        display_name: str,
        embedding_model: str = "text-embedding-005",
        description: str = "",
        wait: bool = False,
        deadline_seconds: float = 300.0,
        interval_seconds: float = 2.0,
    ) -> dict[str, Any]:
        """Asynchronously create a ``RagCorpus`` (optionally polling its LRO to completion)."""
        payload = corpus_body(
            self.resources,
            display_name=display_name,
            embedding_model=embedding_model,
            description=description,
        )
        resp, _ = await self.request_async("POST", self.resources.corpora_path, body=payload)
        if wait and _is_lro_payload(resp):
            return await self.poll_operation_async(
                resp, deadline_seconds=deadline_seconds, interval_seconds=interval_seconds
            )
        return resp

    def get_corpus(self, corpus_path_or_id: str) -> dict[str, Any] | None:
        """Synchronously fetch a ``RagCorpus`` by full path or short ID; return ``None`` on 404."""
        return self.get_or_none(self._resolve_corpus_path(corpus_path=corpus_path_or_id))

    async def get_corpus_async(self, corpus_path_or_id: str) -> dict[str, Any] | None:
        """Asynchronously fetch a ``RagCorpus`` by full path or short ID; return ``None`` on 404."""
        return await self.get_or_none_async(self._resolve_corpus_path(corpus_path=corpus_path_or_id))

    def delete_corpus_if_exists(
        self,
        corpus_path: str,
        *,
        deadline_seconds: float = 180.0,
        interval_seconds: float = 2.0,
    ) -> bool:
        """Synchronously DELETE a ``RagCorpus`` (polling its LRO); return ``False`` only on HTTP 404."""
        if "ragEngineConfig" in corpus_path or "/ragCorpora/" not in corpus_path:
            raise ValueError(f"delete_corpus_if_exists requires a .../ragCorpora/<id> path, got {corpus_path!r}")
        try:
            resp, _ = self.request("DELETE", corpus_path)
        except RagEngineHTTPError as exc:
            if exc.status_code == 404:
                return False
            raise
        if _is_lro_payload(resp):
            self.poll_operation(resp, deadline_seconds=deadline_seconds, interval_seconds=interval_seconds)
        return True

    async def delete_corpus_if_exists_async(
        self,
        corpus_path: str,
        *,
        deadline_seconds: float = 180.0,
        interval_seconds: float = 2.0,
    ) -> bool:
        """Asynchronously DELETE a ``RagCorpus`` (polling its LRO); return ``False`` only on HTTP 404."""
        if "ragEngineConfig" in corpus_path or "/ragCorpora/" not in corpus_path:
            raise ValueError(f"delete_corpus_if_exists requires a .../ragCorpora/<id> path, got {corpus_path!r}")
        try:
            resp, _ = await self.request_async("DELETE", corpus_path)
        except RagEngineHTTPError as exc:
            if exc.status_code == 404:
                return False
            raise
        if _is_lro_payload(resp):
            await self.poll_operation_async(resp, deadline_seconds=deadline_seconds, interval_seconds=interval_seconds)
        return True

    def list_corpora(self, corpora_path: str | None = None, *, max_pages: int = 20) -> list[dict[str, Any]]:
        """Synchronously list all ``RagCorpus`` items with bounded pagination."""
        if max_pages < 1 or max_pages > 100:
            raise ValueError("max_pages must be between 1 and 100")
        path = corpora_path or self.resources.corpora_path
        items: list[dict[str, Any]] = []
        token = ""
        for _ in range(max_pages):
            params: dict[str, Any] = {"pageSize": 100}
            if token:
                params["pageToken"] = token
            body, _ = self.request("GET", path, params=params)
            batch = body.get("ragCorpora")
            if isinstance(batch, list):
                items.extend(c for c in batch if isinstance(c, dict))
            token = str(body.get("nextPageToken") or "").strip()
            if not token:
                return items
        raise RuntimeError(f"ragCorpora pagination exceeded {max_pages} pages")

    async def list_corpora_async(self, corpora_path: str | None = None, *, max_pages: int = 20) -> list[dict[str, Any]]:
        """Asynchronously list all ``RagCorpus`` items with bounded pagination."""
        if max_pages < 1 or max_pages > 100:
            raise ValueError("max_pages must be between 1 and 100")
        path = corpora_path or self.resources.corpora_path
        items: list[dict[str, Any]] = []
        token = ""
        for _ in range(max_pages):
            params: dict[str, Any] = {"pageSize": 100}
            if token:
                params["pageToken"] = token
            body, _ = await self.request_async("GET", path, params=params)
            batch = body.get("ragCorpora")
            if isinstance(batch, list):
                items.extend(c for c in batch if isinstance(c, dict))
            token = str(body.get("nextPageToken") or "").strip()
            if not token:
                return items
        raise RuntimeError(f"ragCorpora pagination exceeded {max_pages} pages")

    def list_files(self, corpus_path: str, *, max_pages: int = 50) -> list[dict[str, Any]]:
        """Synchronously list all ``RagFile`` items in ``corpus_path`` with bounded pagination."""
        if max_pages < 1 or max_pages > 200:
            raise ValueError("max_pages must be between 1 and 200")
        items: list[dict[str, Any]] = []
        token = ""
        files_path = f"{self._resolve_corpus_path(corpus_path=corpus_path)}/ragFiles"
        for _ in range(max_pages):
            params: dict[str, Any] = {"pageSize": 100}
            if token:
                params["pageToken"] = token
            body, _ = self.request("GET", files_path, params=params)
            batch = body.get("ragFiles")
            if isinstance(batch, list):
                items.extend(f for f in batch if isinstance(f, dict))
            token = str(body.get("nextPageToken") or "").strip()
            if not token:
                return items
        raise RuntimeError(f"ragFiles pagination exceeded {max_pages} pages")

    async def list_files_async(self, corpus_path: str, *, max_pages: int = 50) -> list[dict[str, Any]]:
        """Asynchronously list all ``RagFile`` items in ``corpus_path`` with bounded pagination."""
        if max_pages < 1 or max_pages > 200:
            raise ValueError("max_pages must be between 1 and 200")
        items: list[dict[str, Any]] = []
        token = ""
        files_path = f"{self._resolve_corpus_path(corpus_path=corpus_path)}/ragFiles"
        for _ in range(max_pages):
            params: dict[str, Any] = {"pageSize": 100}
            if token:
                params["pageToken"] = token
            body, _ = await self.request_async("GET", files_path, params=params)
            batch = body.get("ragFiles")
            if isinstance(batch, list):
                items.extend(f for f in batch if isinstance(f, dict))
            token = str(body.get("nextPageToken") or "").strip()
            if not token:
                return items
        raise RuntimeError(f"ragFiles pagination exceeded {max_pages} pages")

    def import_files(
        self,
        corpus_path: str,
        gcs_uris: Sequence[str],
        *,
        chunk_size: int = 512,
        chunk_overlap: int = 100,
        max_embedding_requests_per_min: int = 1000,
        wait: bool = False,
        deadline_seconds: float = 600.0,
        interval_seconds: float = 5.0,
    ) -> dict[str, Any]:
        """Synchronously import 1..25 ``gs://`` URIs via ``ragFiles:import`` (optionally polling the LRO)."""
        resolved = self._resolve_corpus_path(corpus_path=corpus_path)
        body = import_rag_files_body(
            gcs_uris,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            max_embedding_requests_per_min=max_embedding_requests_per_min,
        )
        op, _ = self.request("POST", f"{resolved}/ragFiles:import", body=body)
        if wait and _is_lro_payload(op):
            return self.poll_operation(op, deadline_seconds=deadline_seconds, interval_seconds=interval_seconds)
        return op

    async def import_files_async(
        self,
        corpus_path: str,
        gcs_uris: Sequence[str],
        *,
        chunk_size: int = 512,
        chunk_overlap: int = 100,
        max_embedding_requests_per_min: int = 1000,
        wait: bool = False,
        deadline_seconds: float = 600.0,
        interval_seconds: float = 5.0,
    ) -> dict[str, Any]:
        """Asynchronously import 1..25 ``gs://`` URIs via ``ragFiles:import`` (optionally polling the LRO)."""
        resolved = self._resolve_corpus_path(corpus_path=corpus_path)
        body = import_rag_files_body(
            gcs_uris,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            max_embedding_requests_per_min=max_embedding_requests_per_min,
        )
        op, _ = await self.request_async("POST", f"{resolved}/ragFiles:import", body=body)
        if wait and _is_lro_payload(op):
            return await self.poll_operation_async(
                op, deadline_seconds=deadline_seconds, interval_seconds=interval_seconds
            )
        return op

    def poll_operation(
        self,
        operation: dict[str, Any],
        *,
        deadline_seconds: float = 300.0,
        interval_seconds: float = 5.0,
        on_poll: Callable[[dict[str, Any], int], None] | None = None,
    ) -> dict[str, Any]:
        """Synchronously poll ``GET /v1/<operation.name>`` until ``done`` within poll and wall-clock bounds."""
        if not isinstance(operation, dict) or not isinstance(operation.get("name"), str):
            raise ValueError("operation must be a JSON object with a 'name'")
        deadline = self._clock() + float(deadline_seconds)
        current = operation
        poll = 0
        for poll in range(MAX_OPERATION_POLLS + 1):
            if current.get("done"):
                error = current.get("error")
                if isinstance(error, dict) and error:
                    msg = redact_resource_text(str(error.get("message", error))[:_MAX_ERROR_BODY_CHARS], self.project_id)
                    raise OperationFailedError(f"operation failed (code {error.get('code')}): {msg}")
                return current
            if on_poll is not None:
                on_poll(current, poll)
            if self._clock() + interval_seconds > deadline:
                break
            self._sleep(interval_seconds)
            current, _ = self.request("GET", current["name"])
        name = redact_resource_text(str(operation.get("name")), self.project_id)
        raise OperationTimeoutError(f"operation {name} not done after {poll} polls / {deadline_seconds:.0f} s")

    async def poll_operation_async(
        self,
        operation: dict[str, Any],
        *,
        deadline_seconds: float = 300.0,
        interval_seconds: float = 5.0,
        on_poll: Callable[[dict[str, Any], int], Any] | None = None,
    ) -> dict[str, Any]:
        """Asynchronously poll ``GET /v1/<operation.name>`` until ``done`` within poll and wall-clock bounds."""
        if not isinstance(operation, dict) or not isinstance(operation.get("name"), str):
            raise ValueError("operation must be a JSON object with a 'name'")
        deadline = self._clock() + float(deadline_seconds)
        current = operation
        poll = 0
        for poll in range(MAX_OPERATION_POLLS + 1):
            if current.get("done"):
                error = current.get("error")
                if isinstance(error, dict) and error:
                    msg = redact_resource_text(str(error.get("message", error))[:_MAX_ERROR_BODY_CHARS], self.project_id)
                    raise OperationFailedError(f"operation failed (code {error.get('code')}): {msg}")
                return current
            if on_poll is not None:
                res = on_poll(current, poll)
                if asyncio.iscoroutine(res):
                    await res
            if self._clock() + interval_seconds > deadline:
                break
            await self._async_sleep(interval_seconds)
            current, _ = await self.request_async("GET", current["name"])
        name = redact_resource_text(str(operation.get("name")), self.project_id)
        raise OperationTimeoutError(f"operation {name} not done after {poll} polls / {deadline_seconds:.0f} s")


__all__ = [
    "MAX_CONTEXTS",
    "MAX_URIS_PER_IMPORT",
    "OperationFailedError",
    "OperationTimeoutError",
    "RagEngineHTTPError",
    "RagEngineResources",
    "VertexRagClient",
    "_contains_unprovisioned_key",
    "aiplatform_host",
    "build_retrieve_body",
    "classify_engine_config",
    "corpus_body",
    "extract_short_corpus_id",
    "import_rag_files_body",
    "redact_resource_text",
]
