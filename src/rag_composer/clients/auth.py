"""Thread-safe, environment-clean Google Cloud bearer token management.

Supports three mutually clean authentication modes without ever mutating ``os.environ``:
1. Explicit ``token_provider`` callable (sync or async) returning a bearer token string.
2. Explicit ``google.auth.credentials.Credentials`` instance (refreshed under a lock).
3. Scoped Application Default Credentials via ``google.auth.default(scopes=...)``.
"""

from __future__ import annotations

import asyncio
import inspect
import threading
from typing import Any, Awaitable, Callable, Sequence

CLOUD_PLATFORM_SCOPE = "https://www.googleapis.com/auth/cloud-platform"

TokenCallable = Callable[[], str] | Callable[[], Awaitable[str]]


class TokenProvider:
    """Thread-safe OAuth2 bearer token provider supporting sync and async callers."""

    def __init__(
        self,
        *,
        token_provider: TokenCallable | None = None,
        credentials: Any | None = None,
        scopes: Sequence[str] = (CLOUD_PLATFORM_SCOPE,),
        refresh_request_factory: Callable[[], Any] | None = None,
    ) -> None:
        if token_provider is not None and credentials is not None:
            raise ValueError("Specify either token_provider or credentials, not both")
        if token_provider is not None and not callable(token_provider):
            raise TypeError("token_provider must be callable when provided")
        if refresh_request_factory is not None and not callable(refresh_request_factory):
            raise TypeError("refresh_request_factory must be callable when provided")

        scope_tuple = tuple(s.strip() for s in scopes if isinstance(s, str) and s.strip())
        if not scope_tuple or len(scope_tuple) != len(scopes):
            raise ValueError("scopes must be a non-empty sequence of non-empty strings")

        self._token_provider = token_provider
        self._explicit_credentials = credentials is not None
        self._credentials: Any | None = credentials
        self._scopes: tuple[str, ...] = scope_tuple
        self._refresh_request_factory = refresh_request_factory
        self._lock = threading.Lock()

    @property
    def scopes(self) -> tuple[str, ...]:
        """OAuth scopes requested when loading Application Default Credentials."""
        return self._scopes

    def _build_refresh_request(self) -> Any:
        if self._refresh_request_factory is not None:
            return self._refresh_request_factory()
        try:
            from google.auth.transport.requests import Request as AuthRequest
        except ImportError as exc:
            raise RuntimeError(
                "google-auth (with requests transport) is required to refresh credentials; "
                "install with `pip install 'rag-composer[gcp-rest]'`"
            ) from exc
        return AuthRequest()

    def _load_default_credentials(self) -> Any:
        try:
            import google.auth
        except ImportError as exc:
            raise RuntimeError(
                "google-auth is required for Application Default Credentials; "
                "install with `pip install 'rag-composer[gcp-rest]'`"
            ) from exc
        credentials, _ = google.auth.default(scopes=list(self._scopes))
        return credentials

    def get_token(self) -> str:
        """Return a valid bearer access token synchronously (thread-safe refresh)."""
        if self._token_provider is not None:
            if inspect.iscoroutinefunction(self._token_provider):
                raise TypeError("Async token_provider cannot be invoked from synchronous get_token()")
            raw = self._token_provider()
            if inspect.isawaitable(raw):
                raise TypeError("Async token_provider returned an awaitable in synchronous get_token()")
            token = str(raw or "").strip()
            if not token:
                raise RuntimeError("token_provider returned an empty access token")
            return token

        with self._lock:
            if self._credentials is None:
                self._credentials = self._load_default_credentials()
            if not getattr(self._credentials, "valid", False) or not getattr(self._credentials, "token", None):
                self._credentials.refresh(self._build_refresh_request())
            token = str(getattr(self._credentials, "token", "") or "").strip()
            if not token:
                raise RuntimeError("Google Cloud credentials returned an empty access token")
            return token

    async def get_token_async(self) -> str:
        """Return a valid bearer access token asynchronously without blocking the event loop."""
        if self._token_provider is not None and inspect.iscoroutinefunction(self._token_provider):
            raw = await self._token_provider()
            token = str(raw or "").strip()
            if not token:
                raise RuntimeError("token_provider returned an empty access token")
            return token
        return await asyncio.to_thread(self.get_token)

    def reset(self) -> None:
        """Drop cached ADC credentials (never clears an explicitly injected credentials object)."""
        with self._lock:
            if not self._explicit_credentials:
                self._credentials = None

    def __call__(self) -> str:
        return self.get_token()


def ensure_token_provider(
    token_provider: TokenProvider | TokenCallable | None = None,
    *,
    credentials: Any | None = None,
    scopes: Sequence[str] = (CLOUD_PLATFORM_SCOPE,),
) -> TokenProvider:
    """Normalize a callable, ``TokenProvider``, or explicit credentials into a ``TokenProvider``."""
    if isinstance(token_provider, TokenProvider):
        if credentials is not None:
            raise ValueError("Specify either token_provider or credentials, not both")
        return token_provider
    return TokenProvider(token_provider=token_provider, credentials=credentials, scopes=scopes)


def resolve_token_sync(provider: TokenProvider | TokenCallable) -> str:
    """Resolve a bearer token synchronously from a ``TokenProvider`` or callable."""
    if isinstance(provider, TokenProvider):
        return provider.get_token()
    if inspect.iscoroutinefunction(provider):
        raise TypeError("Async token_provider cannot be invoked synchronously")
    raw = provider()
    if inspect.isawaitable(raw):
        raise TypeError("Async token_provider returned an awaitable during synchronous call")
    token = str(raw or "").strip()
    if not token:
        raise RuntimeError("token_provider returned an empty access token")
    return token


async def resolve_token_async(provider: TokenProvider | TokenCallable) -> str:
    """Resolve a bearer token asynchronously from a ``TokenProvider`` or sync/async callable."""
    if isinstance(provider, TokenProvider):
        return await provider.get_token_async()
    if inspect.iscoroutinefunction(provider):
        raw = await provider()
    else:
        raw = await asyncio.to_thread(provider)
        if inspect.isawaitable(raw):
            raw = await raw
    token = str(raw or "").strip()
    if not token:
        raise RuntimeError("token_provider returned an empty access token")
    return token


__all__ = [
    "CLOUD_PLATFORM_SCOPE",
    "TokenCallable",
    "TokenProvider",
    "ensure_token_provider",
    "resolve_token_async",
    "resolve_token_sync",
]
