"""Scoped HTTP/2 connection-pool registry and request transport helpers.

Replaces process-global HTTP/2 singletons with an explicit ``ClientRegistry`` that supports both:
* ``with ClientRegistry(...) as reg:`` -> pooled ``reg.http_client`` (``httpx.Client``)
* ``async with ClientRegistry(...) as reg:`` -> pooled ``reg.async_http_client`` (``httpx.AsyncClient``)

Zero module-global ``httpx.AsyncClient`` instances are ever created, preventing cross-event-loop crashes
across repeated ``asyncio.run()`` invocations and guaranteeing deterministic socket teardown.
"""

from __future__ import annotations

import asyncio
import importlib.util
import threading
from typing import Any, Awaitable, Callable, Sequence

import httpx

from rag_composer.clients.auth import (
    CLOUD_PLATFORM_SCOPE,
    TokenCallable,
    TokenProvider,
    ensure_token_provider,
)

DEFAULT_LOCATION = "us-central1"
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_LIMITS = httpx.Limits(
    max_connections=32,
    max_keepalive_connections=16,
    keepalive_expiry=60.0,
)

SyncSendFn = Callable[..., httpx.Response]
AsyncSendFn = Callable[..., Awaitable[httpx.Response]]


def h2_available() -> bool:
    """Return ``True`` when the optional ``h2`` HTTP/2 transport package is importable."""
    return importlib.util.find_spec("h2") is not None


class ClientRegistry:
    """Scoped owner of GCP project defaults, bearer token provider, and pooled sync/async HTTP/2 clients."""

    def __init__(
        self,
        *,
        project_id: str,
        location: str = DEFAULT_LOCATION,
        token_provider: TokenProvider | TokenCallable | None = None,
        credentials: Any | None = None,
        scopes: Sequence[str] = (CLOUD_PLATFORM_SCOPE,),
        limits: httpx.Limits | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        http2: bool | None = None,
        transport: httpx.BaseTransport | None = None,
        async_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not isinstance(project_id, str) or not project_id.strip():
            raise ValueError("project_id must be a non-empty string")
        if not isinstance(location, str) or not location.strip():
            raise ValueError("location must be a non-empty string")
        if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or float(timeout) <= 0:
            raise ValueError("timeout must be a positive number")

        self.project_id: str = project_id.strip()
        self.location: str = location.strip()
        self.token_provider: TokenProvider = ensure_token_provider(
            token_provider,
            credentials=credentials,
            scopes=scopes,
        )
        self.limits: httpx.Limits = limits if limits is not None else DEFAULT_LIMITS
        self.timeout: float = float(timeout)
        self._http2: bool = h2_available() if http2 is None else bool(http2)
        self._transport = transport
        self._async_transport = async_transport

        self._lock = threading.Lock()
        self._http_client: httpx.Client | None = None
        self._async_http_client: httpx.AsyncClient | None = None
        self._async_loop: asyncio.AbstractEventLoop | None = None

    @property
    def http2(self) -> bool:
        """Whether HTTP/2 is enabled on pooled clients created by this registry."""
        return self._http2

    @property
    def http_client(self) -> httpx.Client:
        """Lazily constructed, thread-safe pooled synchronous ``httpx.Client``."""
        with self._lock:
            if self._http_client is None or self._http_client.is_closed:
                kwargs: dict[str, Any] = {
                    "http2": self._http2,
                    "limits": self.limits,
                    "timeout": httpx.Timeout(self.timeout),
                }
                if self._transport is not None:
                    kwargs["transport"] = self._transport
                self._http_client = httpx.Client(**kwargs)
            return self._http_client

    @property
    def async_http_client(self) -> httpx.AsyncClient:
        """Lazily constructed pooled ``httpx.AsyncClient`` scoped to this registry and active event loop."""
        try:
            running_loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        stale_loop = (
            self._async_loop is not None
            and (self._async_loop.is_closed() or (running_loop is not None and self._async_loop is not running_loop))
        )
        if self._async_http_client is None or self._async_http_client.is_closed or stale_loop:
            kwargs: dict[str, Any] = {
                "http2": self._http2,
                "limits": self.limits,
                "timeout": httpx.Timeout(self.timeout),
            }
            if self._async_transport is not None:
                kwargs["transport"] = self._async_transport
            self._async_http_client = httpx.AsyncClient(**kwargs)
            self._async_loop = running_loop
        return self._async_http_client

    def close(self) -> None:
        """Close the synchronous HTTP client pool (idempotent)."""
        with self._lock:
            client = self._http_client
            self._http_client = None
        if client is not None and not client.is_closed:
            client.close()

    async def aclose(self) -> None:
        """Close the asynchronous HTTP client pool and any open sync client (idempotent)."""
        async_client = self._async_http_client
        self._async_http_client = None
        self._async_loop = None
        if async_client is not None and not async_client.is_closed:
            await async_client.aclose()
        self.close()

    def __enter__(self) -> ClientRegistry:
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    async def __aenter__(self) -> ClientRegistry:
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        await self.aclose()


def _request_kwargs(
    *,
    headers: dict[str, str] | None,
    json: Any | None,
    content: bytes | None,
    params: dict[str, Any] | None,
    timeout: float | httpx.Timeout | None,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if headers is not None:
        kwargs["headers"] = headers
    if json is not None:
        kwargs["json"] = json
    if content is not None:
        kwargs["content"] = content
    if params is not None:
        kwargs["params"] = params
    if timeout is not None:
        kwargs["timeout"] = timeout
    return kwargs


def send_sync(
    method: str,
    url: str,
    *,
    registry: ClientRegistry | None = None,
    http_client: httpx.Client | None = None,
    send: SyncSendFn | None = None,
    headers: dict[str, str] | None = None,
    json: Any | None = None,
    content: bytes | None = None,
    params: dict[str, Any] | None = None,
    timeout: float | httpx.Timeout | None = None,
) -> httpx.Response:
    """Issue a synchronous HTTP request via injected callable, client, registry, or ephemeral HTTP/2 client."""
    kwargs = _request_kwargs(headers=headers, json=json, content=content, params=params, timeout=timeout)
    if send is not None:
        return send(method, url, **kwargs)
    if http_client is not None:
        return http_client.request(method, url, **kwargs)
    if registry is not None:
        return registry.http_client.request(method, url, **kwargs)
    with httpx.Client(http2=h2_available(), limits=DEFAULT_LIMITS) as client:
        return client.request(method, url, **kwargs)


async def send_async(
    method: str,
    url: str,
    *,
    registry: ClientRegistry | None = None,
    async_client: httpx.AsyncClient | None = None,
    async_send: AsyncSendFn | None = None,
    headers: dict[str, str] | None = None,
    json: Any | None = None,
    content: bytes | None = None,
    params: dict[str, Any] | None = None,
    timeout: float | httpx.Timeout | None = None,
) -> httpx.Response:
    """Issue an asynchronous HTTP request via injected callable, client, registry, or ephemeral HTTP/2 client."""
    kwargs = _request_kwargs(headers=headers, json=json, content=content, params=params, timeout=timeout)
    if async_send is not None:
        return await async_send(method, url, **kwargs)
    if async_client is not None:
        return await async_client.request(method, url, **kwargs)
    if registry is not None:
        return await registry.async_http_client.request(method, url, **kwargs)
    async with httpx.AsyncClient(http2=h2_available(), limits=DEFAULT_LIMITS) as client:
        return await client.request(method, url, **kwargs)


__all__ = [
    "AsyncSendFn",
    "ClientRegistry",
    "DEFAULT_LIMITS",
    "DEFAULT_LOCATION",
    "DEFAULT_TIMEOUT_SECONDS",
    "SyncSendFn",
    "h2_available",
    "send_async",
    "send_sync",
]
