"""Document AI REST v1 Layout Parser client (sync + async; zero heavy ``google-cloud-documentai`` SDK).

Endpoints:
* ``GET  https://{loc}-documentai.googleapis.com/v1/projects/{p}/locations/{loc}/processors`` (paged list)
* ``POST .../processors`` body ``{"type": "LAYOUT_PARSER_PROCESSOR", "displayName": ...}`` (create)
* ``POST .../processors/{id}:process`` (or ``.../processorVersions/{v}:process``)

Safety & retry invariants:
* The client never PATCHes, deletes, enables, or disables a processor.
* Online ``:process`` validates ``%PDF-`` magic header and the documented 20 MB online limit before sending.
* Retries are bounded (``<= MAX_ATTEMPTS``) ONLY on ``429/500/502/503/504`` or timeouts, with project ID and
  project number redacted from all error strings.
"""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass
import re
import time
from typing import Any, Awaitable, Callable
import urllib.parse

import httpx

from rag_composer.clients.auth import (
    TokenCallable,
    TokenProvider,
    ensure_token_provider,
    resolve_token_async,
    resolve_token_sync,
)
from rag_composer.clients.registry import AsyncSendFn, ClientRegistry, SyncSendFn, send_async, send_sync

RETRYABLE_STATUS: frozenset[int] = frozenset({429, 500, 502, 503, 504})
MAX_ATTEMPTS = 3
BACKOFF_BASE_SECONDS = 1.0
LIST_PAGE_SIZE = 100
MAX_LIST_PAGES = 10
MAX_PDF_BYTES = 20 * 1024 * 1024
LAYOUT_PARSER_DISPLAY_NAME = "rag-composer-layout-parser"
LAYOUT_PARSER_TYPE = "LAYOUT_PARSER_PROCESSOR"
_MAX_ERROR_BODY_CHARS = 600
_LOCATION_RE = re.compile(r"^[a-z][a-z0-9-]{1,30}$")
_PROCESSOR_ID_RE = re.compile(r"^[a-z0-9]{1,64}$")
_VERSION_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,127}$")
_PROJECT_NUMBER_RE = re.compile(r"projects/\d+")

Poster = Callable[..., httpx.Response]
Getter = Callable[..., httpx.Response]


class DocumentAIHTTPError(RuntimeError):
    """Non-2xx Document AI answer (after bounded retries when the status is retryable)."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class ProcessorInfo:
    """A listed Document AI processor reduced to non-identifying fields (short id only)."""

    processor_id: str
    display_name: str
    type: str
    state: str
    default_version: str

    def to_dict(self) -> dict[str, str]:
        return {
            "processor_id": self.processor_id,
            "display_name": self.display_name,
            "type": self.type,
            "state": self.state,
            "default_version": self.default_version,
        }


def validate_location(location: str) -> str:
    if not isinstance(location, str) or not _LOCATION_RE.match(location.strip()):
        raise ValueError(f"Invalid Document AI location {location!r} (expected e.g. 'us' or 'eu')")
    return location.strip()


def validate_processor_id(processor_id: str) -> str:
    if not isinstance(processor_id, str) or not _PROCESSOR_ID_RE.match(processor_id.strip()):
        raise ValueError("processor_id must be the short processor id (lowercase letters/digits, <= 64 chars)")
    return processor_id.strip()


def short_id(resource_name: str) -> str:
    """Return the last path segment of ``projects/.../locations/.../processors/<id>``."""
    if not isinstance(resource_name, str) or "/" not in resource_name:
        raise ValueError("resource name must be a slash-separated Document AI resource path")
    return resource_name.rstrip("/").rsplit("/", 1)[-1]


def processor_info(raw: dict[str, Any]) -> ProcessorInfo:
    """Map one Document AI ``Processor`` JSON object to ``ProcessorInfo``."""
    if not isinstance(raw, dict) or not raw.get("name"):
        raise ValueError("processor entry must be an object with a 'name'")
    version = str(raw.get("defaultProcessorVersion", "") or "")
    return ProcessorInfo(
        processor_id=short_id(str(raw["name"])),
        display_name=str(raw.get("displayName", "") or ""),
        type=str(raw.get("type", "") or ""),
        state=str(raw.get("state", "") or ""),
        default_version=short_id(version) if "/" in version else version,
    )


def _build_process_pdf_body(pdf_bytes: bytes, process_options: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(pdf_bytes, (bytes, bytearray)) or not bytes(pdf_bytes).startswith(b"%PDF-"):
        raise ValueError("pdf_bytes must be PDF bytes (starting with %PDF-)")
    if len(pdf_bytes) > MAX_PDF_BYTES:
        raise ValueError(f"PDF of {len(pdf_bytes)} bytes exceeds the 20 MB online limit")
    body: dict[str, Any] = {
        "rawDocument": {
            "content": base64.b64encode(bytes(pdf_bytes)).decode("ascii"),
            "mimeType": "application/pdf",
        }
    }
    if process_options is not None:
        body["processOptions"] = process_options
    return body


class DocumentAILayoutClient:
    """Sync + async bounded-retry REST v1 client for Document AI Layout Parser."""

    def __init__(
        self,
        *,
        project_id: str | None = None,
        location: str = "us",
        token_provider: TokenProvider | TokenCallable | None = None,
        registry: ClientRegistry | None = None,
        timeout_seconds: float = 120.0,
        http_client: httpx.Client | None = None,
        async_client: httpx.AsyncClient | None = None,
        post: Poster | None = None,
        get: Getter | None = None,
        send: SyncSendFn | None = None,
        async_send: AsyncSendFn | None = None,
        sleep: Callable[[float], None] = time.sleep,
        async_sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        resolved_project = project_id if project_id is not None else (registry.project_id if registry is not None else "")
        if not isinstance(resolved_project, str) or not resolved_project.strip():
            raise ValueError("project_id must be a non-empty string (or provided via registry)")
        if token_provider is not None and not isinstance(token_provider, TokenProvider) and not callable(token_provider):
            raise TypeError("token_provider must be a TokenProvider or callable")
        if (
            not isinstance(timeout_seconds, (int, float))
            or isinstance(timeout_seconds, bool)
            or not 1.0 <= float(timeout_seconds) <= 600.0
        ):
            raise ValueError("timeout_seconds must be within [1, 600]")

        self.project_id = resolved_project.strip()
        self.location = validate_location(location)
        if token_provider is not None:
            self._token_provider: TokenProvider | TokenCallable = token_provider
        elif registry is not None:
            self._token_provider = registry.token_provider
        else:
            self._token_provider = ensure_token_provider(None)
        self._timeout = float(timeout_seconds)
        self._registry = registry
        self._http_client = http_client
        self._async_client = async_client
        self._post = post
        self._get = get
        self._send = send
        self._async_send = async_send
        self._sleep = sleep
        self._async_sleep = async_sleep

    @property
    def base_url(self) -> str:
        return f"https://{self.location}-documentai.googleapis.com/v1/projects/{self.project_id}/locations/{self.location}"

    def redact(self, text: str) -> str:
        """Strip project ID and project numbers from any text that may reach logs, payloads, or errors."""
        return _PROJECT_NUMBER_RE.sub(
            "projects/${GCP_PROJECT_NUMBER}",
            str(text or "").replace(self.project_id, "${GCP_PROJECT_ID}"),
        )

    def _headers_from_token(self, token: str) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {token}",
            "x-goog-user-project": self.project_id,
            "Content-Type": "application/json",
        }

    def _send_once_sync(self, method: str, url: str, body: dict[str, Any] | None) -> httpx.Response:
        headers = self._headers_from_token(resolve_token_sync(self._token_provider))
        if self._send is not None:
            if body is not None:
                return self._send(method, url, headers=headers, json=body, timeout=self._timeout)
            return self._send(method, url, headers=headers, timeout=self._timeout)
        if method == "GET" and self._get is not None:
            return self._get(url, headers=headers, timeout=self._timeout)
        if method == "POST" and self._post is not None:
            return self._post(url, headers=headers, json=body, timeout=self._timeout)
        return send_sync(
            method,
            url,
            registry=self._registry,
            http_client=self._http_client,
            headers=headers,
            json=body,
            timeout=httpx.Timeout(self._timeout),
        )

    async def _send_once_async(self, method: str, url: str, body: dict[str, Any] | None) -> httpx.Response:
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
            timeout=httpx.Timeout(self._timeout),
        )

    def _request_sync(self, method: str, url: str, body: dict[str, Any] | None = None) -> tuple[dict[str, Any], int]:
        last_error = ""
        last_status = 503
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                resp = self._send_once_sync(method, url, body)
            except httpx.TimeoutException as exc:
                last_error = f"timeout after {self._timeout:g}s ({type(exc).__name__})"
                last_status = 504
            else:
                if 200 <= resp.status_code < 300:
                    return resp.json(), attempt
                message = self.redact(resp.text[:_MAX_ERROR_BODY_CHARS])
                if resp.status_code not in RETRYABLE_STATUS:
                    raise DocumentAIHTTPError(
                        resp.status_code,
                        f"Document AI {method} returned HTTP {resp.status_code}: {message}",
                    )
                last_status = resp.status_code
                last_error = f"HTTP {resp.status_code}: {message}"
            if attempt < MAX_ATTEMPTS:
                self._sleep(BACKOFF_BASE_SECONDS * (2 ** (attempt - 1)))
        raise DocumentAIHTTPError(last_status, f"Document AI {method} failed after {MAX_ATTEMPTS} attempts: {last_error}")

    async def _request_async(
        self, method: str, url: str, body: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], int]:
        last_error = ""
        last_status = 503
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                resp = await self._send_once_async(method, url, body)
            except httpx.TimeoutException as exc:
                last_error = f"timeout after {self._timeout:g}s ({type(exc).__name__})"
                last_status = 504
            else:
                if 200 <= resp.status_code < 300:
                    return resp.json(), attempt
                message = self.redact(resp.text[:_MAX_ERROR_BODY_CHARS])
                if resp.status_code not in RETRYABLE_STATUS:
                    raise DocumentAIHTTPError(
                        resp.status_code,
                        f"Document AI {method} returned HTTP {resp.status_code}: {message}",
                    )
                last_status = resp.status_code
                last_error = f"HTTP {resp.status_code}: {message}"
            if attempt < MAX_ATTEMPTS:
                await self._async_sleep(BACKOFF_BASE_SECONDS * (2 ** (attempt - 1)))
        raise DocumentAIHTTPError(last_status, f"Document AI {method} failed after {MAX_ATTEMPTS} attempts: {last_error}")

    def list_processors(self) -> list[ProcessorInfo]:
        """Synchronously list all processors in the location (<= MAX_LIST_PAGES pages); read-only."""
        out: list[ProcessorInfo] = []
        token = ""
        for _ in range(MAX_LIST_PAGES):
            encoded_token = urllib.parse.quote(token, safe="")
            url = f"{self.base_url}/processors?pageSize={LIST_PAGE_SIZE}" + (
                f"&pageToken={encoded_token}" if token else ""
            )
            doc, _ = self._request_sync("GET", url)
            out.extend(processor_info(p) for p in doc.get("processors", []) or [])
            token = str(doc.get("nextPageToken", "") or "")
            if not token:
                return out
        raise RuntimeError(f"processor listing exceeded {MAX_LIST_PAGES} pages; refusing to guess")

    async def list_processors_async(self) -> list[ProcessorInfo]:
        """Asynchronously list all processors in the location (<= MAX_LIST_PAGES pages); read-only."""
        out: list[ProcessorInfo] = []
        token = ""
        for _ in range(MAX_LIST_PAGES):
            encoded_token = urllib.parse.quote(token, safe="")
            url = f"{self.base_url}/processors?pageSize={LIST_PAGE_SIZE}" + (
                f"&pageToken={encoded_token}" if token else ""
            )
            doc, _ = await self._request_async("GET", url)
            out.extend(processor_info(p) for p in doc.get("processors", []) or [])
            token = str(doc.get("nextPageToken", "") or "")
            if not token:
                return out
        raise RuntimeError(f"processor listing exceeded {MAX_LIST_PAGES} pages; refusing to guess")

    def create_processor(
        self, *, display_name: str, processor_type: str = LAYOUT_PARSER_TYPE
    ) -> ProcessorInfo:
        """Synchronously invoke ``processors.create`` (the only mutating call this client supports)."""
        if not display_name or not processor_type:
            raise ValueError("display_name and processor_type must be non-empty")
        doc, _ = self._request_sync(
            "POST",
            f"{self.base_url}/processors",
            {"type": processor_type, "displayName": display_name},
        )
        return processor_info(doc)

    async def create_processor_async(
        self, *, display_name: str, processor_type: str = LAYOUT_PARSER_TYPE
    ) -> ProcessorInfo:
        """Asynchronously invoke ``processors.create`` (the only mutating call this client supports)."""
        if not display_name or not processor_type:
            raise ValueError("display_name and processor_type must be non-empty")
        doc, _ = await self._request_async(
            "POST",
            f"{self.base_url}/processors",
            {"type": processor_type, "displayName": display_name},
        )
        return processor_info(doc)

    def process_url(self, processor_id: str, version: str = "") -> str:
        pid = validate_processor_id(processor_id)
        if version:
            if not _VERSION_RE.match(version):
                raise ValueError(f"invalid processor version {version!r}")
            return f"{self.base_url}/processors/{pid}/processorVersions/{version}:process"
        return f"{self.base_url}/processors/{pid}:process"

    def process_pdf(
        self,
        processor_id: str,
        pdf_bytes: bytes,
        process_options: dict[str, Any] | None = None,
        version: str = "",
    ) -> tuple[dict[str, Any], int]:
        """Synchronously invoke online ``:process`` on raw PDF bytes; returns ``(document_json, attempts)``."""
        body = _build_process_pdf_body(pdf_bytes, process_options)
        doc, attempts = self._request_sync("POST", self.process_url(processor_id, version), body)
        document = doc.get("document")
        if not isinstance(document, dict):
            raise ValueError("Document AI :process response carries no 'document' object")
        return document, attempts

    async def process_pdf_async(
        self,
        processor_id: str,
        pdf_bytes: bytes,
        process_options: dict[str, Any] | None = None,
        version: str = "",
    ) -> tuple[dict[str, Any], int]:
        """Asynchronously invoke online ``:process`` on raw PDF bytes; returns ``(document_json, attempts)``."""
        body = _build_process_pdf_body(pdf_bytes, process_options)
        doc, attempts = await self._request_async("POST", self.process_url(processor_id, version), body)
        document = doc.get("document")
        if not isinstance(document, dict):
            raise ValueError("Document AI :process response carries no 'document' object")
        return document, attempts


DocumentAIClient = DocumentAILayoutClient


def find_layout_parser(
    processors: list[ProcessorInfo],
    *,
    display_name: str = LAYOUT_PARSER_DISPLAY_NAME,
) -> ProcessorInfo | None:
    """Match exact ``display_name`` AND ``LAYOUT_PARSER_TYPE``; fail loud on type conflict or duplicates."""
    named = [p for p in processors if p.display_name == display_name]
    wrong_type = [p for p in named if p.type != LAYOUT_PARSER_TYPE]
    if wrong_type:
        raise RuntimeError(
            f"a processor named {display_name!r} exists with type {wrong_type[0].type!r}; refusing to reuse it"
        )
    if len(named) > 1:
        raise RuntimeError(f"{len(named)} processors are named {display_name!r}; resolve the duplicate manually")
    return named[0] if named else None


def ensure_layout_parser(
    client: DocumentAILayoutClient,
    *,
    display_name: str = LAYOUT_PARSER_DISPLAY_NAME,
) -> tuple[ProcessorInfo, bool]:
    """Synchronously ensure the layout parser processor exists; returns ``(processor, created)``."""
    existing = find_layout_parser(client.list_processors(), display_name=display_name)
    if existing is not None:
        return existing, False
    created = client.create_processor(display_name=display_name, processor_type=LAYOUT_PARSER_TYPE)
    if created.display_name != display_name or created.type != LAYOUT_PARSER_TYPE:
        raise RuntimeError(
            f"processors.create returned an unexpected processor ({created.display_name!r}, {created.type!r})"
        )
    return created, True


async def ensure_layout_parser_async(
    client: DocumentAILayoutClient,
    *,
    display_name: str = LAYOUT_PARSER_DISPLAY_NAME,
) -> tuple[ProcessorInfo, bool]:
    """Asynchronously ensure the layout parser processor exists; returns ``(processor, created)``."""
    existing = find_layout_parser(await client.list_processors_async(), display_name=display_name)
    if existing is not None:
        return existing, False
    created = await client.create_processor_async(display_name=display_name, processor_type=LAYOUT_PARSER_TYPE)
    if created.display_name != display_name or created.type != LAYOUT_PARSER_TYPE:
        raise RuntimeError(
            f"processors.create returned an unexpected processor ({created.display_name!r}, {created.type!r})"
        )
    return created, True


__all__ = [
    "BACKOFF_BASE_SECONDS",
    "DocumentAIClient",
    "DocumentAIHTTPError",
    "DocumentAILayoutClient",
    "LAYOUT_PARSER_DISPLAY_NAME",
    "LAYOUT_PARSER_TYPE",
    "LIST_PAGE_SIZE",
    "MAX_ATTEMPTS",
    "MAX_LIST_PAGES",
    "MAX_PDF_BYTES",
    "ProcessorInfo",
    "RETRYABLE_STATUS",
    "ensure_layout_parser",
    "ensure_layout_parser_async",
    "find_layout_parser",
    "processor_info",
    "short_id",
    "validate_location",
    "validate_processor_id",
]
