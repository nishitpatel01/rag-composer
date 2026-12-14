"""Vertex AI Vector Search 2.0 (``vectorsearch.googleapis.com/v1beta``) REST client (sync + async).

Provides bounded, fail-loud HTTP calls over pooled HTTP/2 transports with project/number error redaction,
deterministic RFC1035 ``dataObjectId`` derivation, CRC32 sublinear-TF sparse token embeddings for hybrid
dense ScaNN + sparse Reciprocal Rank Fusion (``dataObjects:batchSearch``), ``$in`` ACL filter construction,
and idempotent ``upsert_data_objects`` (``batchCreate`` with automatic HTTP 409 ``batchUpdate`` fallback).
"""

from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
import re
import time
from typing import Any, Awaitable, Callable, Sequence
import urllib.parse
import zlib

import httpx

from rag_composer.clients.auth import (
    TokenCallable,
    TokenProvider,
    ensure_token_provider,
    resolve_token_async,
    resolve_token_sync,
)
from rag_composer.clients.registry import AsyncSendFn, ClientRegistry, SyncSendFn, send_async, send_sync

VVS2_HOST = "https://vectorsearch.googleapis.com"
VVS2_API_VERSION = "v1beta"
RETRYABLE_STATUS: frozenset[int] = frozenset({429, 500, 502, 503, 504})
MAX_ATTEMPTS = 3
BACKOFF_BASE_SECONDS = 0.5
MAX_SPARSE_DIMENSIONS = 128
MAX_UPSERT_BATCH_SIZE = 100
_MAX_ERROR_BODY_CHARS = 500
_LOCATION_RE = re.compile(r"^[a-z]+-[a-z]+[0-9]+$")
_ID_RE = re.compile(r"^[a-z][a-z0-9-]{0,62}$")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_PROJECT_NUMBER_RE = re.compile(r"projects/\d+")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "under",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "with",
    }
)


class Vvs2HttpError(RuntimeError):
    """Non-2xx response from ``vectorsearch.googleapis.com/v1beta`` (after bounded retries on transient statuses)."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


def redact_vvs2_text(message: str, project_id: str) -> str:
    """Redact project ID and project numbers from Vector Search 2.0 error and diagnostic strings."""
    out = str(message or "")
    project = (project_id or "").strip()
    if project:
        out = out.replace(project, "${GCP_PROJECT_ID}")
    return _PROJECT_NUMBER_RE.sub("projects/${GCP_PROJECT_NUMBER}", out)


@dataclass(frozen=True)
class Vvs2Resources:
    """Validated Vector Search 2.0 resource paths for a project, regional location, collection, and index."""

    project_id: str
    location: str
    collection_id: str
    index_id: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.project_id, str) or not self.project_id.strip():
            raise ValueError("project_id must be a non-empty string")
        if not isinstance(self.location, str) or not _LOCATION_RE.fullmatch(self.location.strip()):
            raise ValueError(
                f"location must be a regional location (e.g. 'us-central1', never 'global'), got {self.location!r}"
            )
        if not isinstance(self.collection_id, str) or not _ID_RE.fullmatch(self.collection_id.strip()):
            raise ValueError(f"collection_id must match {_ID_RE.pattern}, got {self.collection_id!r}")
        if self.index_id and not _ID_RE.fullmatch(self.index_id.strip()):
            raise ValueError(f"index_id must match {_ID_RE.pattern}, got {self.index_id!r}")

    @property
    def parent(self) -> str:
        return f"projects/{self.project_id.strip()}/locations/{self.location.strip()}"

    @property
    def collection_name(self) -> str:
        return f"{self.parent}/collections/{self.collection_id.strip()}"

    @property
    def index_name(self) -> str:
        if not self.index_id:
            raise ValueError("index_id is required to build index_name")
        return f"{self.collection_name}/indexes/{self.index_id.strip()}"

    @property
    def redacted_collection_name(self) -> str:
        return f"projects/${{GCP_PROJECT_ID}}/locations/{self.location.strip()}/collections/{self.collection_id.strip()}"

    @property
    def redacted_index_name(self) -> str:
        if not self.index_id:
            raise ValueError("index_id is required to build redacted_index_name")
        return f"{self.redacted_collection_name}/indexes/{self.index_id.strip()}"


def data_object_id(chunk_id: str) -> str:
    """Derive a deterministic RFC1035-compliant ``dataObjectId`` (``chk-<24hex>``) from an arbitrary ``chunk_id``."""
    if not isinstance(chunk_id, str) or not chunk_id.strip():
        raise ValueError("chunk_id must be a non-empty string")
    digest = hashlib.sha256(chunk_id.strip().encode("utf-8")).hexdigest()[:24]
    return f"chk-{digest}"


def build_sparse_token_embedding(text: str, *, max_dimensions: int = MAX_SPARSE_DIMENSIONS) -> dict[str, list[Any]]:
    """Build deterministic positive-int32 CRC32 sparse token weights (compound + split sub-tokens, sublinear TF)."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if max_dimensions < 1 or max_dimensions > 2048:
        raise ValueError("max_dimensions must be in [1, 2048]")
    counts: Counter[str] = Counter()
    for match in _TOKEN_RE.finditer(text.lower()):
        tok = match.group(0)
        if tok not in _STOPWORDS and len(tok) >= 2:
            counts[tok] += 1
        if "-" in tok:
            for part in tok.split("-"):
                if part and part not in _STOPWORDS and len(part) >= 2:
                    counts[part] += 1
    if not counts:
        return {"indices": [], "values": []}
    top_terms = counts.most_common(max_dimensions)
    merged: dict[int, float] = {}
    for term, tf in top_terms:
        idx = int(zlib.crc32(term.encode("utf-8")) & 0x7FFFFFFF)
        weight = 1.0 + math.log(float(tf))
        merged[idx] = merged.get(idx, 0.0) + weight
    ordered = sorted(merged.items(), key=lambda kv: kv[0])
    return {
        "indices": [idx for idx, _ in ordered],
        "values": [round(val, 6) for _, val in ordered],
    }


def build_acl_filter(
    *,
    caller_groups: Sequence[str] | None = None,
    solicitation_filter: str | None = None,
    filters: dict[str, Any] | None = None,
    acl_field: str = "allowed_groups",
) -> dict[str, Any] | None:
    """Build a Vector Search 2.0 JSON filter combining ``$in`` ACL group enforcement and optional equality clauses."""
    clauses: list[dict[str, Any]] = []
    if solicitation_filter and solicitation_filter.strip():
        clauses.append({"solicitation_id": {"$eq": solicitation_filter.strip()}})
    if filters:
        for field, value in filters.items():
            if not isinstance(field, str) or not field.strip():
                raise ValueError("filter field names must be non-empty strings")
            if isinstance(value, dict):
                clauses.append({field.strip(): value})
            else:
                clauses.append({field.strip(): {"$eq": value}})
    if caller_groups is not None:
        validated: list[str] = []
        for group in caller_groups:
            if not isinstance(group, str) or not group.strip():
                raise ValueError(f"caller_groups entries must be non-empty strings, got {group!r}")
            cleaned = group.strip()
            if cleaned not in validated:
                validated.append(cleaned)
        if not validated:
            raise ValueError("caller_groups must not be empty when provided")
        clauses.append({acl_field: {"$in": validated}})
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def collection_body(
    *,
    display_name: str,
    vector_dim: int = 3072,
    extra_properties: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build ``GoogleCloudVectorsearchV1betaCollection`` JSON payload (Draft-07 ``dataSchema`` + ``vectorSchema``)."""
    if not isinstance(display_name, str) or not display_name.strip():
        raise ValueError("display_name must be non-empty")
    if not isinstance(vector_dim, int) or isinstance(vector_dim, bool) or vector_dim < 1 or vector_dim > 8192:
        raise ValueError("vector_dim must be an integer in [1, 8192]")
    properties: dict[str, Any] = {
        "chunk_id": {"type": "string"},
        "doc_name": {"type": "string"},
        "doc_type": {"type": "string"},
        "solicitation_id": {"type": "string"},
        "section_id": {"type": "string"},
        "content": {"type": "string"},
        "element_type": {"type": "string"},
        "effective_date": {"type": "string"},
        "amends_section": {"type": "string"},
        "page_number": {"type": "integer"},
        "amendment_number": {"type": "integer"},
        "bbox_json": {"type": "string"},
        "allowed_groups": {"type": "array", "items": {"type": "string"}},
    }
    if extra_properties:
        properties.update(extra_properties)
    return {
        "displayName": display_name.strip(),
        "dataSchema": {"type": "object", "properties": properties},
        "vectorSchema": {
            "dense_embedding": {"denseVector": {"dimensions": vector_dim}},
            "sparse_embedding": {"sparseVector": {}},
        },
    }


def dense_scann_index_body(
    *,
    display_name: str,
    filter_fields: Sequence[str] = ("solicitation_id", "allowed_groups"),
) -> dict[str, Any]:
    """Build ``GoogleCloudVectorsearchV1betaIndex`` payload for a COSINE ScaNN ANN index on ``dense_embedding``."""
    if not isinstance(display_name, str) or not display_name.strip():
        raise ValueError("display_name must be non-empty")
    return {
        "displayName": display_name.strip(),
        "indexField": "dense_embedding",
        "distanceMetric": "COSINE_DISTANCE",
        "denseScann": {"featureNormType": "UNIT_L2_NORM"},
        "filterFields": list(filter_fields),
        "dedicatedInfrastructure": {
            "mode": "PERFORMANCE_OPTIMIZED",
            "autoscalingSpec": {"minReplicaCount": 1, "maxReplicaCount": 2},
        },
    }


def data_object_request(
    *,
    collection_name: str,
    chunk_row: dict[str, Any],
    dense_embedding: Sequence[float],
    default_allowed_groups: Sequence[str] = (),
) -> dict[str, Any]:
    """Build one ``CreateDataObjectRequest`` entry for ``dataObjects:batchCreate``."""
    if not collection_name or not dense_embedding:
        raise ValueError("collection_name and non-empty dense_embedding are required")
    cid = str(chunk_row.get("chunk_id") or "").strip()
    content = str(chunk_row.get("content") or "").strip()
    if not cid or not content:
        raise ValueError("chunk_row requires non-empty 'chunk_id' and 'content'")
    sparse_text = " ".join(
        p for p in (str(chunk_row.get("section_id") or ""), str(chunk_row.get("doc_name") or ""), content) if p
    )
    sparse = build_sparse_token_embedding(sparse_text)
    bbox = chunk_row.get("bbox")
    bbox_json = json.dumps(bbox, separators=(",", ":")) if isinstance(bbox, dict) else str(chunk_row.get("bbox_json") or "")
    raw_groups = chunk_row.get("allowed_groups")
    if isinstance(raw_groups, (list, tuple)) and raw_groups:
        groups = [str(g).strip() for g in raw_groups if isinstance(g, str) and g.strip()]
    else:
        groups = [str(g).strip() for g in default_allowed_groups if isinstance(g, str) and g.strip()]

    data: dict[str, Any] = {
        "chunk_id": cid,
        "doc_name": str(chunk_row.get("doc_name") or ""),
        "doc_type": str(chunk_row.get("doc_type") or ""),
        "solicitation_id": str(chunk_row.get("solicitation_id") or ""),
        "section_id": str(chunk_row.get("section_id") or ""),
        "content": content,
        "element_type": str(chunk_row.get("element_type") or "narrative_text"),
        "effective_date": str(chunk_row.get("effective_date") or ""),
        "amends_section": str(chunk_row.get("amends_section") or ""),
        "page_number": int(chunk_row.get("page_number") or 1),
        "amendment_number": int(chunk_row.get("amendment_number") or 0),
        "bbox_json": bbox_json,
        "allowed_groups": groups,
    }
    vectors: dict[str, Any] = {
        "dense_embedding": {"dense": {"values": [float(v) for v in dense_embedding]}},
    }
    if sparse["indices"]:
        vectors["sparse_embedding"] = {"sparse": sparse}
    return {
        "parent": collection_name,
        "dataObjectId": data_object_id(cid),
        "dataObject": {"data": data, "vectors": vectors},
    }


def batch_search_body(
    *,
    query_vector: Sequence[float],
    query_text: str,
    top_k: int,
    solicitation_filter: str | None = None,
    filters: dict[str, Any] | None = None,
    index_name: str | None = None,
    caller_groups: Sequence[str] | None = None,
    dense_only: bool = False,
) -> dict[str, Any]:
    """Build ``BatchSearchDataObjectsRequest`` fusing dense ScaNN + CRC32 sparse RRF (or dense-only)."""
    if not query_vector:
        raise ValueError("query_vector must be non-empty")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= 100:
        raise ValueError("top_k must be an integer in [1, 100]")

    flt = build_acl_filter(
        caller_groups=caller_groups,
        solicitation_filter=solicitation_filter,
        filters=filters,
    )

    dense_leg: dict[str, Any] = {
        "searchField": "dense_embedding",
        "vector": {"values": [float(v) for v in query_vector]},
        "distanceMetric": "COSINE_DISTANCE",
        "topK": top_k,
        "outputFields": {"dataFields": ["*"]},
    }
    if flt:
        dense_leg["filter"] = flt
    if index_name:
        dense_leg["searchHint"] = {"indexHint": {"name": index_name}}

    searches: list[dict[str, Any]] = [{"vectorSearch": dense_leg}]
    if not dense_only:
        sparse = build_sparse_token_embedding(query_text)
        if sparse["indices"]:
            sparse_leg: dict[str, Any] = {
                "searchField": "sparse_embedding",
                "sparseVector": sparse,
                "topK": top_k,
                "outputFields": {"dataFields": ["*"]},
                "searchHint": {"knnHint": {}},
            }
            if flt:
                sparse_leg["filter"] = flt
            searches.append({"vectorSearch": sparse_leg})

    body: dict[str, Any] = {
        "searches": searches,
        "metadataOptions": {"searchSignalsEnabled": True},
    }
    if len(searches) > 1:
        body["combine"] = {
            "ranker": {"rrf": {"weights": [1.0] * len(searches)}},
            "topK": top_k,
            "outputFields": {"dataFields": ["*"]},
        }
    return body


def _build_batch_update_requests(collection_name: str, create_requests: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    updates: list[dict[str, Any]] = []
    for req in create_requests:
        obj_id = req.get("dataObjectId")
        data_obj = req.get("dataObject")
        if not isinstance(obj_id, str) or not isinstance(data_obj, dict):
            raise ValueError("each upsert request must contain 'dataObjectId' and 'dataObject'")
        updates.append(
            {
                "dataObject": {
                    "name": f"{collection_name.rstrip('/')}/dataObjects/{obj_id}",
                    **data_obj,
                },
                "updateMask": "data,vectors",
            }
        )
    return updates


class VectorSearchV2Client:
    """Sync + async bounded-retry REST v1beta client for ``vectorsearch.googleapis.com``."""

    def __init__(
        self,
        *,
        project_id: str | None = None,
        location: str | None = None,
        token_provider: TokenProvider | TokenCallable | None = None,
        registry: ClientRegistry | None = None,
        timeout_seconds: float = 30.0,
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
        if not isinstance(resolved_location, str) or not _LOCATION_RE.fullmatch(resolved_location.strip()):
            raise ValueError(
                f"location must be a regional location (e.g. 'us-central1', never 'global'), got {resolved_location!r}"
            )
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be > 0")
        if token_provider is not None and not isinstance(token_provider, TokenProvider) and not callable(token_provider):
            raise TypeError("token_provider must be a TokenProvider or callable")

        self.project_id = resolved_project.strip()
        self.location = resolved_location.strip()
        self._timeout = float(timeout_seconds)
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

    def _headers_from_token(self, token: str) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "x-goog-user-project": self.project_id,
        }

    def _redact(self, message: str) -> str:
        return redact_vvs2_text(message, self.project_id)

    def _build_url(self, path: str, params: dict[str, str] | None) -> tuple[str, str]:
        clean_path = path.lstrip("/")
        if not clean_path.startswith(f"{VVS2_API_VERSION}/"):
            clean_path = f"{VVS2_API_VERSION}/{clean_path}"
        url = f"{VVS2_HOST}/{clean_path}"
        if params:
            url = f"{url}?{urllib.parse.urlencode(params)}"
        return clean_path, url

    def request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, str] | None = None,
        json_body: dict[str, Any] | None = None,
        timeout_seconds: float | None = None,
    ) -> tuple[dict[str, Any], int]:
        """Synchronously issue one v1beta REST call with bounded retries; returns ``(json_dict, attempts)``."""
        clean_path, url = self._build_url(path, params)
        payload = json.dumps(json_body).encode("utf-8") if json_body is not None else None
        timeout = float(timeout_seconds or self._timeout)
        last_err: Exception | None = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            token = resolve_token_sync(self._token_provider)
            try:
                response = send_sync(
                    method.upper(),
                    url,
                    registry=self._registry,
                    http_client=self._http_client,
                    send=self._send,
                    headers=self._headers_from_token(token),
                    content=payload,
                    timeout=httpx.Timeout(timeout),
                )
            except httpx.TimeoutException as exc:
                last_err = TimeoutError(self._redact(f"Vector Search 2.0 timeout on {method} {clean_path}: {exc}"))
            else:
                if 200 <= response.status_code < 300:
                    raw = response.content
                    doc = json.loads(raw.decode("utf-8")) if raw else {}
                    if not isinstance(doc, dict):
                        raise ValueError("Vector Search 2.0 returned a non-object JSON payload")
                    return doc, attempt
                snippet = self._redact(response.text[:_MAX_ERROR_BODY_CHARS])
                safe_path = self._redact(clean_path)
                last_err = Vvs2HttpError(
                    response.status_code,
                    f"Vector Search 2.0 HTTP {response.status_code} on {method} {safe_path}: {snippet}",
                )
                if response.status_code not in RETRYABLE_STATUS:
                    raise last_err
            if attempt < MAX_ATTEMPTS:
                self._sleep(BACKOFF_BASE_SECONDS * (2 ** (attempt - 1)))
        assert last_err is not None
        raise last_err

    async def request_async(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, str] | None = None,
        json_body: dict[str, Any] | None = None,
        timeout_seconds: float | None = None,
    ) -> tuple[dict[str, Any], int]:
        """Asynchronously issue one v1beta REST call with bounded retries; returns ``(json_dict, attempts)``."""
        clean_path, url = self._build_url(path, params)
        payload = json.dumps(json_body).encode("utf-8") if json_body is not None else None
        timeout = float(timeout_seconds or self._timeout)
        last_err: Exception | None = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            token = await resolve_token_async(self._token_provider)
            try:
                response = await send_async(
                    method.upper(),
                    url,
                    registry=self._registry,
                    async_client=self._async_client,
                    async_send=self._async_send,
                    headers=self._headers_from_token(token),
                    content=payload,
                    timeout=httpx.Timeout(timeout),
                )
            except httpx.TimeoutException as exc:
                last_err = TimeoutError(self._redact(f"Vector Search 2.0 timeout on {method} {clean_path}: {exc}"))
            else:
                if 200 <= response.status_code < 300:
                    raw = response.content
                    doc = json.loads(raw.decode("utf-8")) if raw else {}
                    if not isinstance(doc, dict):
                        raise ValueError("Vector Search 2.0 returned a non-object JSON payload")
                    return doc, attempt
                snippet = self._redact(response.text[:_MAX_ERROR_BODY_CHARS])
                safe_path = self._redact(clean_path)
                last_err = Vvs2HttpError(
                    response.status_code,
                    f"Vector Search 2.0 HTTP {response.status_code} on {method} {safe_path}: {snippet}",
                )
                if response.status_code not in RETRYABLE_STATUS:
                    raise last_err
            if attempt < MAX_ATTEMPTS:
                await self._async_sleep(BACKOFF_BASE_SECONDS * (2 ** (attempt - 1)))
        assert last_err is not None
        raise last_err

    def batch_search(
        self,
        collection_name: str,
        *,
        query_vector: Sequence[float],
        query_text: str = "",
        top_k: int = 10,
        solicitation_filter: str | None = None,
        filters: dict[str, Any] | None = None,
        index_name: str | None = None,
        caller_groups: Sequence[str] | None = None,
        dense_only: bool = False,
        timeout_seconds: float | None = None,
    ) -> tuple[dict[str, Any], int]:
        """Synchronously execute ``POST <collection>/dataObjects:batchSearch`` (dense ScaNN + sparse RRF)."""
        body = batch_search_body(
            query_vector=query_vector,
            query_text=query_text,
            top_k=top_k,
            solicitation_filter=solicitation_filter,
            filters=filters,
            index_name=index_name,
            caller_groups=caller_groups,
            dense_only=dense_only,
        )
        return self.request(
            "POST",
            f"{collection_name.rstrip('/')}/dataObjects:batchSearch",
            json_body=body,
            timeout_seconds=timeout_seconds,
        )

    async def batch_search_async(
        self,
        collection_name: str,
        *,
        query_vector: Sequence[float],
        query_text: str = "",
        top_k: int = 10,
        solicitation_filter: str | None = None,
        filters: dict[str, Any] | None = None,
        index_name: str | None = None,
        caller_groups: Sequence[str] | None = None,
        dense_only: bool = False,
        timeout_seconds: float | None = None,
    ) -> tuple[dict[str, Any], int]:
        """Asynchronously execute ``POST <collection>/dataObjects:batchSearch`` (dense ScaNN + sparse RRF)."""
        body = batch_search_body(
            query_vector=query_vector,
            query_text=query_text,
            top_k=top_k,
            solicitation_filter=solicitation_filter,
            filters=filters,
            index_name=index_name,
            caller_groups=caller_groups,
            dense_only=dense_only,
        )
        return await self.request_async(
            "POST",
            f"{collection_name.rstrip('/')}/dataObjects:batchSearch",
            json_body=body,
            timeout_seconds=timeout_seconds,
        )

    def upsert_data_objects(
        self,
        collection_name: str,
        requests: Sequence[dict[str, Any]],
        *,
        batch_size: int = MAX_UPSERT_BATCH_SIZE,
        timeout_seconds: float | None = None,
    ) -> dict[str, int]:
        """Synchronously upsert DataObjects via ``dataObjects:batchCreate`` (falling back to ``batchUpdate`` on 409)."""
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or not 1 <= batch_size <= MAX_UPSERT_BATCH_SIZE:
            raise ValueError(f"batch_size must be in [1, {MAX_UPSERT_BATCH_SIZE}]")
        req_list = list(requests)
        created_batches = 0
        updated_batches = 0
        clean_col = collection_name.rstrip("/")
        for start in range(0, len(req_list), batch_size):
            batch = req_list[start : start + batch_size]
            try:
                self.request(
                    "POST",
                    f"{clean_col}/dataObjects:batchCreate",
                    json_body={"requests": batch},
                    timeout_seconds=timeout_seconds,
                )
                created_batches += 1
            except Vvs2HttpError as exc:
                if exc.status_code != 409:
                    raise
                updates = _build_batch_update_requests(clean_col, batch)
                self.request(
                    "POST",
                    f"{clean_col}/dataObjects:batchUpdate",
                    json_body={"requests": updates},
                    timeout_seconds=timeout_seconds,
                )
                updated_batches += 1
        return {
            "created_batches": created_batches,
            "updated_batches": updated_batches,
            "total_objects": len(req_list),
        }

    async def upsert_data_objects_async(
        self,
        collection_name: str,
        requests: Sequence[dict[str, Any]],
        *,
        batch_size: int = MAX_UPSERT_BATCH_SIZE,
        timeout_seconds: float | None = None,
    ) -> dict[str, int]:
        """Asynchronously upsert DataObjects via ``dataObjects:batchCreate`` (falling back to ``batchUpdate`` on 409)."""
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or not 1 <= batch_size <= MAX_UPSERT_BATCH_SIZE:
            raise ValueError(f"batch_size must be in [1, {MAX_UPSERT_BATCH_SIZE}]")
        req_list = list(requests)
        created_batches = 0
        updated_batches = 0
        clean_col = collection_name.rstrip("/")
        for start in range(0, len(req_list), batch_size):
            batch = req_list[start : start + batch_size]
            try:
                await self.request_async(
                    "POST",
                    f"{clean_col}/dataObjects:batchCreate",
                    json_body={"requests": batch},
                    timeout_seconds=timeout_seconds,
                )
                created_batches += 1
            except Vvs2HttpError as exc:
                if exc.status_code != 409:
                    raise
                updates = _build_batch_update_requests(clean_col, batch)
                await self.request_async(
                    "POST",
                    f"{clean_col}/dataObjects:batchUpdate",
                    json_body={"requests": updates},
                    timeout_seconds=timeout_seconds,
                )
                updated_batches += 1
        return {
            "created_batches": created_batches,
            "updated_batches": updated_batches,
            "total_objects": len(req_list),
        }

    def wait_operation(
        self,
        operation_name: str,
        *,
        timeout_seconds: float = 900.0,
        poll_interval_seconds: float = 5.0,
    ) -> dict[str, Any]:
        """Synchronously poll a ``GoogleLongrunningOperation`` until ``done`` within an explicit deadline."""
        if not isinstance(operation_name, str) or not operation_name.strip():
            raise ValueError("operation_name must be non-empty")
        budget = max(1.0, float(timeout_seconds))
        deadline = self._clock() + budget
        while self._clock() < deadline:
            op, _ = self.request("GET", operation_name.strip())
            if op.get("done") is True:
                if "error" in op and op["error"]:
                    raise RuntimeError(self._redact(f"Vector Search 2.0 LRO failed: {json.dumps(op['error'])[:400]}"))
                return op
            self._sleep(poll_interval_seconds)
        raise TimeoutError(self._redact(f"Vector Search 2.0 LRO timed out after {timeout_seconds:.0f}s: {operation_name}"))

    async def wait_operation_async(
        self,
        operation_name: str,
        *,
        timeout_seconds: float = 900.0,
        poll_interval_seconds: float = 5.0,
    ) -> dict[str, Any]:
        """Asynchronously poll a ``GoogleLongrunningOperation`` until ``done`` within an explicit deadline."""
        if not isinstance(operation_name, str) or not operation_name.strip():
            raise ValueError("operation_name must be non-empty")
        budget = max(1.0, float(timeout_seconds))
        deadline = self._clock() + budget
        while self._clock() < deadline:
            op, _ = await self.request_async("GET", operation_name.strip())
            if op.get("done") is True:
                if "error" in op and op["error"]:
                    raise RuntimeError(self._redact(f"Vector Search 2.0 LRO failed: {json.dumps(op['error'])[:400]}"))
                return op
            await self._async_sleep(poll_interval_seconds)
        raise TimeoutError(self._redact(f"Vector Search 2.0 LRO timed out after {timeout_seconds:.0f}s: {operation_name}"))


Vvs2Client = VectorSearchV2Client


__all__ = [
    "BACKOFF_BASE_SECONDS",
    "MAX_ATTEMPTS",
    "MAX_SPARSE_DIMENSIONS",
    "MAX_UPSERT_BATCH_SIZE",
    "RETRYABLE_STATUS",
    "VVS2_API_VERSION",
    "VVS2_HOST",
    "VectorSearchV2Client",
    "Vvs2Client",
    "Vvs2HttpError",
    "Vvs2Resources",
    "batch_search_body",
    "build_acl_filter",
    "build_sparse_token_embedding",
    "collection_body",
    "data_object_id",
    "data_object_request",
    "dense_scann_index_body",
    "redact_vvs2_text",
]
