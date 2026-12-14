"""Discovery Engine (Vertex AI Search) REST v1 client (sync + async).

Supports searching (``servingConfigs/default_search:search``), document ingestion (``documents:import`` LRO),
document deletion, paginated listing, and bounded long-running operation polling over pooled HTTP/2 transports.

Invariants:
* Host: ``https://discoveryengine.googleapis.com`` for ``global``, ``https://<loc>-discoveryengine.googleapis.com``
  otherwise; always sends ``x-goog-user-project: <project>``.
* Bounded retries (``<= MAX_ATTEMPTS``) ONLY on transient ``429``/``5xx``/timeouts inside the caller's budget.
* Every error message and LRO error redacts ``project_id`` -> ``${GCP_PROJECT_ID}`` and ``projects/<digits>``
  -> ``projects/${GCP_PROJECT_NUMBER}``.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import re
import time
from typing import Any, Awaitable, Callable, Collection, Sequence

import httpx

from rag_composer.clients.auth import (
    TokenCallable,
    TokenProvider,
    ensure_token_provider,
    resolve_token_async,
    resolve_token_sync,
)
from rag_composer.clients.registry import AsyncSendFn, ClientRegistry, SyncSendFn, send_async, send_sync

COLLECTION = "default_collection"
DEFAULT_BRANCH = "default_branch"
SERVING_CONFIG = "default_search"
RETRYABLE_STATUS: frozenset[int] = frozenset({429, 500, 502, 503, 504})
MAX_ATTEMPTS = 3
BACKOFF_BASE_SECONDS = 1.0
MAX_OPERATION_POLLS = 400
MAX_IMPORT_URIS = 100
_MIN_ATTEMPT_SECONDS = 0.5
_MAX_ERROR_BODY_CHARS = 1500
_MAX_SEGMENTS_PER_RESULT = 10
_PROJECT_NUMBER_RE = re.compile(r"projects/\d+")
_LOCATION_RE = re.compile(r"[a-z][a-z0-9-]{1,30}")
_ID_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,62}")
_SAFE_GROUP_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@/-]{0,127}$")
_SAFE_WORKSPACE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_VALID_RECONCILIATION_MODES: frozenset[str] = frozenset({"INCREMENTAL", "FULL"})


class DiscoveryEngineHTTPError(RuntimeError):
    """Non-2xx answer from Discovery Engine (after bounded retries when the status is retryable)."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


class OperationFailedError(RuntimeError):
    """A long-running operation finished with ``error`` (message redacted)."""


class OperationTimeoutError(TimeoutError):
    """A long-running operation did not finish within the poll bound or deadline."""


def redact_resource_text(text: str, project_id: str) -> str:
    """Replace the project id and any ``projects/<number>`` with safe placeholders."""
    out = str(text or "")
    project = (project_id or "").strip()
    if project:
        out = out.replace(project, "${GCP_PROJECT_ID}")
    return _PROJECT_NUMBER_RE.sub("projects/${GCP_PROJECT_NUMBER}", out)


def discovery_host(location: str) -> str:
    if not isinstance(location, str) or not _LOCATION_RE.fullmatch(location.strip()):
        raise ValueError(f"invalid Discovery Engine location: {location!r}")
    loc = location.strip()
    return "https://discoveryengine.googleapis.com" if loc == "global" else f"https://{loc}-discoveryengine.googleapis.com"


def _short_id(value: str, name: str) -> str:
    if not isinstance(value, str) or not _ID_RE.fullmatch(value.strip()):
        raise ValueError(f"{name} must be a short Discovery Engine id, got {value!r}")
    return value.strip()


@dataclass(frozen=True)
class VaisResources:
    """Validated Discovery Engine resource paths for one project, location, data store, and engine."""

    project_id: str
    location: str
    data_store_id: str = ""
    engine_id: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.project_id, str) or not self.project_id.strip():
            raise ValueError("project_id must be a non-empty string")
        discovery_host(self.location)
        if self.data_store_id:
            _short_id(self.data_store_id, "data_store_id")
        if self.engine_id:
            _short_id(self.engine_id, "engine_id")

    @property
    def collection_path(self) -> str:
        return f"projects/{self.project_id.strip()}/locations/{self.location.strip()}/collections/{COLLECTION}"

    @property
    def data_store_path(self) -> str:
        return f"{self.collection_path}/dataStores/{_short_id(self.data_store_id, 'data_store_id')}"

    @property
    def engine_path(self) -> str:
        return f"{self.collection_path}/engines/{_short_id(self.engine_id, 'engine_id')}"

    @property
    def branch_path(self) -> str:
        return f"{self.data_store_path}/branches/{DEFAULT_BRANCH}"

    @property
    def serving_config_path(self) -> str:
        return f"{self.engine_path}/servingConfigs/{SERVING_CONFIG}"

    @property
    def serving_config_label(self) -> str:
        """Identity-free label: ``engines/<id>/servingConfigs/default_search``."""
        return f"engines/{_short_id(self.engine_id, 'engine_id')}/servingConfigs/{SERVING_CONFIG}"


def build_vais_acl_filter(
    caller_groups: Sequence[str] | None,
    *,
    workspace_id: str | None = None,
    allowed_groups: Collection[str] | None = None,
) -> str | None:
    """Build a safe Discovery Engine filter expression combining optional workspace and group ACLs."""
    parts: list[str] = []
    if workspace_id is not None and workspace_id.strip():
        ws = workspace_id.strip()
        if not _SAFE_WORKSPACE_RE.fullmatch(ws):
            raise ValueError(f"workspace_id contains unsafe characters: {workspace_id!r}")
        parts.append(f'workspace_id: ANY("{ws}")')
    if caller_groups:
        validated: list[str] = []
        allow_set = set(allowed_groups) if allowed_groups is not None else None
        for group in caller_groups:
            if not isinstance(group, str) or not _SAFE_GROUP_RE.fullmatch(group.strip()):
                raise ValueError(f"Invalid VAIS ACL group identifier: {group!r}")
            cleaned = group.strip()
            if allow_set is not None and cleaned not in allow_set:
                raise ValueError(f"ACL group {cleaned!r} is not in allowed_groups")
            if cleaned not in validated:
                validated.append(cleaned)
        quoted = ", ".join(f'"{g}"' for g in validated)
        parts.append(f"allowed_groups: ANY({quoted})")
    return " AND ".join(parts) if parts else None


def build_search_body(
    query: str,
    *,
    page_size: int = 10,
    max_segments: int = 3,
    summary_result_count: int | None = None,
    summary_model_version: str = "stable",
    filter_expr: str | None = None,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a validated Discovery Engine ``:search`` JSON request body."""
    if not isinstance(query, str) or not query.strip() or len(query) > 4000:
        raise ValueError("query must be a non-empty string of at most 4000 characters")
    if (
        not isinstance(page_size, int)
        or isinstance(page_size, bool)
        or not 1 <= page_size <= 20
    ):
        raise ValueError("page_size must be an integer in [1, 20]")
    if (
        not isinstance(max_segments, int)
        or isinstance(max_segments, bool)
        or not 1 <= max_segments <= _MAX_SEGMENTS_PER_RESULT
    ):
        raise ValueError(f"max_segments must be an integer in [1, {_MAX_SEGMENTS_PER_RESULT}]")
    if filter_expr is not None and (not isinstance(filter_expr, str) or not filter_expr.strip()):
        raise ValueError("filter_expr must be a non-empty string when given")

    spec: dict[str, Any] = {
        "snippetSpec": {"returnSnippet": True},
        "extractiveContentSpec": {
            "maxExtractiveSegmentCount": max_segments,
            "returnExtractiveSegmentScore": True,
        },
    }
    if summary_result_count is not None:
        if (
            not isinstance(summary_result_count, int)
            or isinstance(summary_result_count, bool)
            or not 1 <= summary_result_count <= min(10, page_size)
        ):
            raise ValueError("summary_result_count must be in [1, min(10, page_size)]")
        spec["summarySpec"] = {
            "summaryResultCount": summary_result_count,
            "includeCitations": True,
            "ignoreAdversarialQuery": True,
            "ignoreNonSummarySeekingQuery": False,
            "modelSpec": {"version": summary_model_version},
        }
    body: dict[str, Any] = {"query": query.strip(), "pageSize": page_size, "contentSearchSpec": spec}
    if filter_expr is not None:
        body["filter"] = filter_expr.strip()
    if extra_body:
        body.update(extra_body)
    return body


def _operation_result(operation: dict[str, Any], project_id: str) -> dict[str, Any]:
    error = operation.get("error")
    if isinstance(error, dict) and error:
        message = redact_resource_text(str(error.get("message", error))[:_MAX_ERROR_BODY_CHARS], project_id)
        raise OperationFailedError(f"operation failed (code {error.get('code')}): {message}")
    return operation


def _build_import_body(
    *,
    gcs_uris: Sequence[str] | None,
    inline_documents: Sequence[dict[str, Any]] | None,
    data_schema: str,
    reconciliation_mode: str,
) -> dict[str, Any]:
    if (gcs_uris is None) == (inline_documents is None):
        raise ValueError("Specify exactly one of gcs_uris or inline_documents")
    mode = reconciliation_mode.strip().upper()
    if mode not in _VALID_RECONCILIATION_MODES:
        raise ValueError(f"reconciliation_mode must be one of {sorted(_VALID_RECONCILIATION_MODES)}, got {reconciliation_mode!r}")
    body: dict[str, Any] = {"reconciliationMode": mode}
    if gcs_uris is not None:
        uris = list(gcs_uris)
        if not uris or len(uris) > MAX_IMPORT_URIS:
            raise ValueError(f"gcs_uris must contain 1..{MAX_IMPORT_URIS} URIs, got {len(uris)}")
        if any(not isinstance(u, str) or not u.startswith("gs://") for u in uris):
            raise ValueError("every gcs_uri must start with 'gs://'")
        body["gcsSource"] = {"inputUris": uris, "dataSchema": data_schema}
    else:
        docs = list(inline_documents or ())
        if not docs or any(not isinstance(d, dict) for d in docs):
            raise ValueError("inline_documents must be a non-empty sequence of document dicts")
        body["inlineSource"] = {"documents": docs}
    return body


class DiscoveryEngineClient:
    """Sync + async bounded-retry REST v1 client for Discovery Engine (Vertex AI Search)."""

    def __init__(
        self,
        *,
        project_id: str | None = None,
        location: str = "global",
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
        if not isinstance(resolved_project, str) or not resolved_project.strip():
            raise ValueError("project_id must be a non-empty string (or provided via registry)")
        if attempt_timeout_seconds <= 0 or budget_seconds <= 0:
            raise ValueError("attempt_timeout_seconds and budget_seconds must be > 0")
        if token_provider is not None and not isinstance(token_provider, TokenProvider) and not callable(token_provider):
            raise TypeError("token_provider must be a TokenProvider or callable")

        self.project_id = resolved_project.strip()
        self.location = location.strip() if isinstance(location, str) else location
        self.host = discovery_host(self.location)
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

    def _error(self, response: httpx.Response, method: str, path: str) -> DiscoveryEngineHTTPError:
        body = redact_resource_text(response.text[:_MAX_ERROR_BODY_CHARS], self.project_id)
        where = redact_resource_text(path, self.project_id)
        return DiscoveryEngineHTTPError(
            response.status_code,
            f"Discovery Engine {method} {where} HTTP {response.status_code}: {body}",
        )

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
            raise TimeoutError(f"Discovery Engine budget ({self._budget:.0f} s) exhausted before the first attempt")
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
            raise TimeoutError(f"Discovery Engine budget ({self._budget:.0f} s) exhausted before the first attempt")
        raise last

    def get_or_none(self, path: str) -> dict[str, Any] | None:
        """Synchronously GET a resource; return ``None`` only for HTTP 404."""
        try:
            doc, _ = self.request("GET", path)
        except DiscoveryEngineHTTPError as exc:
            if exc.status_code == 404:
                return None
            raise
        return doc

    async def get_or_none_async(self, path: str) -> dict[str, Any] | None:
        """Asynchronously GET a resource; return ``None`` only for HTTP 404."""
        try:
            doc, _ = await self.request_async("GET", path)
        except DiscoveryEngineHTTPError as exc:
            if exc.status_code == 404:
                return None
            raise
        return doc

    def delete_if_exists(self, path: str) -> bool:
        """Synchronously DELETE a resource; return ``False`` only on HTTP 404."""
        try:
            self.request("DELETE", path)
        except DiscoveryEngineHTTPError as exc:
            if exc.status_code == 404:
                return False
            raise
        return True

    async def delete_if_exists_async(self, path: str) -> bool:
        """Asynchronously DELETE a resource; return ``False`` only on HTTP 404."""
        try:
            await self.request_async("DELETE", path)
        except DiscoveryEngineHTTPError as exc:
            if exc.status_code == 404:
                return False
            raise
        return True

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
                return _operation_result(current, self.project_id)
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
                return _operation_result(current, self.project_id)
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

    def _resolve_serving_config_path(
        self, serving_config_path: str | None, resources: VaisResources | None
    ) -> str:
        if serving_config_path:
            return serving_config_path.strip().rstrip("/")
        if resources is not None:
            return resources.serving_config_path
        raise ValueError("Either serving_config_path or resources must be provided")

    def _resolve_branch_path(self, branch_path: str | None, resources: VaisResources | None) -> str:
        if branch_path:
            return branch_path.strip().rstrip("/")
        if resources is not None:
            return resources.branch_path
        raise ValueError("Either branch_path or resources must be provided")

    def search(
        self,
        query: str,
        *,
        serving_config_path: str | None = None,
        resources: VaisResources | None = None,
        page_size: int = 10,
        max_segments: int = 3,
        summary_result_count: int | None = None,
        summary_model_version: str = "stable",
        filter_expr: str | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], int]:
        """Synchronously execute ``POST <servingConfig>:search`` and return ``(json_response, attempts)``."""
        path = f"{self._resolve_serving_config_path(serving_config_path, resources)}:search"
        body = build_search_body(
            query,
            page_size=page_size,
            max_segments=max_segments,
            summary_result_count=summary_result_count,
            summary_model_version=summary_model_version,
            filter_expr=filter_expr,
            extra_body=extra_body,
        )
        return self.request("POST", path, body=body)

    async def search_async(
        self,
        query: str,
        *,
        serving_config_path: str | None = None,
        resources: VaisResources | None = None,
        page_size: int = 10,
        max_segments: int = 3,
        summary_result_count: int | None = None,
        summary_model_version: str = "stable",
        filter_expr: str | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], int]:
        """Asynchronously execute ``POST <servingConfig>:search`` and return ``(json_response, attempts)``."""
        path = f"{self._resolve_serving_config_path(serving_config_path, resources)}:search"
        body = build_search_body(
            query,
            page_size=page_size,
            max_segments=max_segments,
            summary_result_count=summary_result_count,
            summary_model_version=summary_model_version,
            filter_expr=filter_expr,
            extra_body=extra_body,
        )
        return await self.request_async("POST", path, body=body)

    def import_documents(
        self,
        *,
        branch_path: str | None = None,
        resources: VaisResources | None = None,
        gcs_uris: Sequence[str] | None = None,
        inline_documents: Sequence[dict[str, Any]] | None = None,
        data_schema: str = "content",
        reconciliation_mode: str = "INCREMENTAL",
        wait: bool = False,
        deadline_seconds: float = 600.0,
        interval_seconds: float = 5.0,
    ) -> dict[str, Any]:
        """Synchronously invoke ``documents:import`` and optionally poll the LRO to completion."""
        branch = self._resolve_branch_path(branch_path, resources)
        body = _build_import_body(
            gcs_uris=gcs_uris,
            inline_documents=inline_documents,
            data_schema=data_schema,
            reconciliation_mode=reconciliation_mode,
        )
        op, _ = self.request("POST", f"{branch}/documents:import", body=body)
        if wait:
            return self.poll_operation(op, deadline_seconds=deadline_seconds, interval_seconds=interval_seconds)
        return op

    async def import_documents_async(
        self,
        *,
        branch_path: str | None = None,
        resources: VaisResources | None = None,
        gcs_uris: Sequence[str] | None = None,
        inline_documents: Sequence[dict[str, Any]] | None = None,
        data_schema: str = "content",
        reconciliation_mode: str = "INCREMENTAL",
        wait: bool = False,
        deadline_seconds: float = 600.0,
        interval_seconds: float = 5.0,
    ) -> dict[str, Any]:
        """Asynchronously invoke ``documents:import`` and optionally poll the LRO to completion."""
        branch = self._resolve_branch_path(branch_path, resources)
        body = _build_import_body(
            gcs_uris=gcs_uris,
            inline_documents=inline_documents,
            data_schema=data_schema,
            reconciliation_mode=reconciliation_mode,
        )
        op, _ = await self.request_async("POST", f"{branch}/documents:import", body=body)
        if wait:
            return await self.poll_operation_async(
                op, deadline_seconds=deadline_seconds, interval_seconds=interval_seconds
            )
        return op

    def delete_document(self, document_path: str, *, ignore_missing: bool = True) -> bool:
        """Synchronously delete a document by resource path; returns ``False`` on 404 when ``ignore_missing=True``."""
        if not isinstance(document_path, str) or "/documents/" not in document_path:
            raise ValueError(f"document_path must be a Discovery Engine document path (.../documents/<id>), got {document_path!r}")
        if ignore_missing:
            return self.delete_if_exists(document_path)
        self.request("DELETE", document_path)
        return True

    async def delete_document_async(self, document_path: str, *, ignore_missing: bool = True) -> bool:
        """Asynchronously delete a document by resource path; returns ``False`` on 404 when ``ignore_missing=True``."""
        if not isinstance(document_path, str) or "/documents/" not in document_path:
            raise ValueError(f"document_path must be a Discovery Engine document path (.../documents/<id>), got {document_path!r}")
        if ignore_missing:
            return await self.delete_if_exists_async(document_path)
        await self.request_async("DELETE", document_path)
        return True

    def list_documents(
        self,
        *,
        branch_path: str | None = None,
        resources: VaisResources | None = None,
        page_size: int = 1000,
        max_pages: int = 20,
    ) -> list[dict[str, Any]]:
        """Synchronously list documents in a branch with bounded pagination."""
        if max_pages < 1 or max_pages > 100:
            raise ValueError("max_pages must be between 1 and 100")
        branch = self._resolve_branch_path(branch_path, resources)
        docs: list[dict[str, Any]] = []
        token = ""
        for _ in range(max_pages):
            params: dict[str, Any] = {"pageSize": page_size}
            if token:
                params["pageToken"] = token
            resp, _ = self.request("GET", f"{branch}/documents", params=params)
            batch = resp.get("documents")
            if isinstance(batch, list):
                docs.extend(d for d in batch if isinstance(d, dict))
            token = str(resp.get("nextPageToken") or "").strip()
            if not token:
                return docs
        raise RuntimeError(f"documents.list exceeded {max_pages} pages")

    async def list_documents_async(
        self,
        *,
        branch_path: str | None = None,
        resources: VaisResources | None = None,
        page_size: int = 1000,
        max_pages: int = 20,
    ) -> list[dict[str, Any]]:
        """Asynchronously list documents in a branch with bounded pagination."""
        if max_pages < 1 or max_pages > 100:
            raise ValueError("max_pages must be between 1 and 100")
        branch = self._resolve_branch_path(branch_path, resources)
        docs: list[dict[str, Any]] = []
        token = ""
        for _ in range(max_pages):
            params: dict[str, Any] = {"pageSize": page_size}
            if token:
                params["pageToken"] = token
            resp, _ = await self.request_async("GET", f"{branch}/documents", params=params)
            batch = resp.get("documents")
            if isinstance(batch, list):
                docs.extend(d for d in batch if isinstance(d, dict))
            token = str(resp.get("nextPageToken") or "").strip()
            if not token:
                return docs
        raise RuntimeError(f"documents.list exceeded {max_pages} pages")


__all__ = [
    "BACKOFF_BASE_SECONDS",
    "COLLECTION",
    "DEFAULT_BRANCH",
    "DiscoveryEngineClient",
    "DiscoveryEngineHTTPError",
    "MAX_ATTEMPTS",
    "MAX_IMPORT_URIS",
    "MAX_OPERATION_POLLS",
    "OperationFailedError",
    "OperationTimeoutError",
    "RETRYABLE_STATUS",
    "SERVING_CONFIG",
    "VaisResources",
    "build_search_body",
    "build_vais_acl_filter",
    "discovery_host",
    "redact_resource_text",
]
