"""Offline unit tests for rag_composer.clients.auth and rag_composer.clients.registry."""

from __future__ import annotations

import ast
import asyncio
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any

import httpx
import pytest

from rag_composer.clients import (
    CLOUD_PLATFORM_SCOPE,
    ClientRegistry,
    TokenProvider,
    h2_available,
)
from rag_composer.clients.registry import send_async, send_sync

CLIENTS_DIR = Path(__file__).resolve().parents[1] / "src" / "rag_composer" / "clients"

FORBIDDEN_IMPORT_PREFIXES = (
    "google.genai",
    "google.cloud",
    "google.adk",
    "psycopg",
    "fitz",
    "pymupdf",
    "rag_composer.evaluation",
    "rag_composer.recording",
    "app",
)


def test_optional_extra_hygiene_and_zero_os_environ_usage() -> None:
    """Every module in clients/ respects [gcp-rest] extra hygiene and never accesses or mutates os.environ."""
    py_files = sorted(CLIENTS_DIR.glob("*.py"))
    assert len(py_files) == 10

    for path in py_files:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "os", f"{path.name} should not import os"
                    for forbidden in FORBIDDEN_IMPORT_PREFIXES:
                        assert not (
                            alias.name == forbidden or alias.name.startswith(f"{forbidden}.")
                        ), f"{path.name} has forbidden import {alias.name!r}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod != "os", f"{path.name} should not import from os"
                for forbidden in FORBIDDEN_IMPORT_PREFIXES:
                    assert not (
                        mod == forbidden or mod.startswith(f"{forbidden}.")
                    ), f"{path.name} has forbidden from-import {mod!r}"
            elif isinstance(node, ast.Attribute):
                assert node.attr not in ("environ", "putenv", "unsetenv"), (
                    f"{path.name} must never touch {node.attr}"
                )


def test_token_provider_explicit_sync_callable() -> None:
    calls = 0

    def _fetch() -> str:
        nonlocal calls
        calls += 1
        return f"tok-{calls}"

    tp = TokenProvider(token_provider=_fetch)
    assert tp.get_token() == "tok-1"
    assert tp() == "tok-2"
    assert asyncio.run(tp.get_token_async()) == "tok-3"


@pytest.mark.asyncio
async def test_token_provider_explicit_async_callable() -> None:
    async def _fetch_async() -> str:
        return "async-tok-42"

    tp = TokenProvider(token_provider=_fetch_async)
    assert await tp.get_token_async() == "async-tok-42"
    with pytest.raises(TypeError, match="Async token_provider"):
        tp.get_token()


def test_token_provider_rejects_empty_token_and_ambiguous_args() -> None:
    with pytest.raises(ValueError, match="not both"):
        TokenProvider(token_provider=lambda: "x", credentials=object())
    with pytest.raises(TypeError, match="callable"):
        TokenProvider(token_provider="not-callable")  # type: ignore[arg-type]

    empty_tp = TokenProvider(token_provider=lambda: "   ")
    with pytest.raises(RuntimeError, match="empty access token"):
        empty_tp.get_token()


def test_token_provider_thread_safe_credential_refresh() -> None:
    """Concurrent threads refreshing expired credentials trigger exactly one refresh()."""

    class _FakeCreds:
        def __init__(self) -> None:
            self.valid = False
            self.token: str | None = None
            self.refresh_calls = 0

        def refresh(self, request: Any) -> None:
            assert request == "fake-request"
            self.refresh_calls += 1
            time.sleep(0.03)
            self.token = "refreshed-bearer-token"
            self.valid = True

    creds = _FakeCreds()
    tp = TokenProvider(credentials=creds, refresh_request_factory=lambda: "fake-request")

    results: list[str] = []
    barrier = threading.Barrier(6)

    def _worker() -> None:
        barrier.wait()
        results.append(tp.get_token())

    threads = [threading.Thread(target=_worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert creds.refresh_calls == 1
    assert results == ["refreshed-bearer-token"] * 6


def test_token_provider_scoped_adc_never_mutates_os_environ(monkeypatch: pytest.MonkeyPatch) -> None:
    env_before = dict(os.environ)
    seen_scopes: list[list[str]] = []

    class _FakeAdcCreds:
        valid = False
        token: str | None = None

        def refresh(self, _req: Any) -> None:
            self.token = "adc-scoped-token"
            self.valid = True

    import google.auth

    def _fake_default(scopes: list[str] | None = None) -> tuple[Any, str]:
        seen_scopes.append(list(scopes or []))
        return _FakeAdcCreds(), "demo-proj"

    monkeypatch.setattr(google.auth, "default", _fake_default)

    tp = TokenProvider(refresh_request_factory=lambda: object())
    assert tp.get_token() == "adc-scoped-token"
    assert seen_scopes == [[CLOUD_PLATFORM_SCOPE]]
    assert dict(os.environ) == env_before

    # Reset drops ADC cache so next call reloads cleanly
    tp.reset()
    assert tp.get_token() == "adc-scoped-token"
    assert len(seen_scopes) == 2
    assert dict(os.environ) == env_before


def test_h2_available_and_http2_flag_on_registry_clients(monkeypatch: pytest.MonkeyPatch) -> None:
    assert h2_available() is True

    with ClientRegistry(project_id="demo-project", token_provider=lambda: "tok") as reg:
        assert reg.http2 is True
        sync_client = reg.http_client
        assert getattr(getattr(sync_client._transport, "_pool", None), "_http2", None) is True

    async def _check_async_h2() -> None:
        async with ClientRegistry(project_id="demo-project", token_provider=lambda: "tok") as reg:
            async_client = reg.async_http_client
            assert getattr(getattr(async_client._transport, "_pool", None), "_http2", None) is True

    asyncio.run(_check_async_h2())

    # Explicit override http2=False
    with ClientRegistry(project_id="demo-project", token_provider=lambda: "tok", http2=False) as reg:
        assert reg.http2 is False
        assert getattr(getattr(reg.http_client._transport, "_pool", None), "_http2", None) is False

    # Missing h2 package
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == "h2" else object())
    assert h2_available() is False


def test_registry_sync_context_manager_and_mock_transport() -> None:
    env_before = dict(os.environ)
    seen: list[tuple[str, str]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, str(request.url)))
        return httpx.Response(200, json={"ok": True})

    transport = httpx.MockTransport(_handler)
    with ClientRegistry(
        project_id="demo-project",
        location="us-central1",
        token_provider=lambda: "tok",
        transport=transport,
        limits=httpx.Limits(max_connections=8, max_keepalive_connections=4),
        timeout=12.0,
    ) as reg:
        c1 = reg.http_client
        c2 = reg.http_client
        assert c1 is c2
        assert not c1.is_closed
        resp = send_sync("GET", "https://example.test/v1/ping", registry=reg)
        assert resp.status_code == 200
        assert resp.json() == {"ok": True}

    assert c1.is_closed
    assert seen == [("GET", "https://example.test/v1/ping")]
    assert dict(os.environ) == env_before


@pytest.mark.asyncio
async def test_registry_async_context_manager_and_mock_transport() -> None:
    env_before = dict(os.environ)
    seen: list[tuple[str, str]] = []

    async def _handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, str(request.url)))
        return httpx.Response(200, json={"async_ok": True})

    transport = httpx.MockTransport(_handler)
    async with ClientRegistry(
        project_id="demo-project",
        token_provider=lambda: "tok",
        async_transport=transport,
    ) as reg:
        ac1 = reg.async_http_client
        ac2 = reg.async_http_client
        assert ac1 is ac2
        assert not ac1.is_closed
        resp = await send_async("POST", "https://example.test/v1/ping", registry=reg, json={"a": 1})
        assert resp.status_code == 200
        assert resp.json() == {"async_ok": True}

    assert ac1.is_closed
    assert seen == [("POST", "https://example.test/v1/ping")]
    assert dict(os.environ) == env_before


def test_registry_safe_across_repeated_asyncio_run_loops() -> None:
    """No module-global AsyncClient: sequential asyncio.run() calls never fail with closed event loop."""
    async def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"loop": "ok"})

    reg = ClientRegistry(
        project_id="demo-project",
        token_provider=lambda: "tok",
        async_transport=httpx.MockTransport(_handler),
    )

    async def _run_once() -> dict[str, Any]:
        resp = await send_async("GET", "https://example.test/v1/loop", registry=reg)
        await reg.aclose()
        return resp.json()

    assert asyncio.run(_run_once()) == {"loop": "ok"}
    assert asyncio.run(_run_once()) == {"loop": "ok"}

    # Even without explicit aclose() between loops, stale loop detection recreates cleanly
    async def _run_without_close() -> dict[str, Any]:
        resp = await send_async("GET", "https://example.test/v1/loop2", registry=reg)
        return resp.json()

    assert asyncio.run(_run_without_close()) == {"loop": "ok"}
    assert asyncio.run(_run_without_close()) == {"loop": "ok"}
    asyncio.run(reg.aclose())


def test_registry_validation() -> None:
    with pytest.raises(ValueError, match="project_id"):
        ClientRegistry(project_id="  ")
    with pytest.raises(ValueError, match="location"):
        ClientRegistry(project_id="demo", location="")
    with pytest.raises(ValueError, match="timeout"):
        ClientRegistry(project_id="demo", timeout=0)


def test_direct_clients_import_without_httpx_gives_actionable_install_guidance() -> None:
    """Direct `import rag_composer.clients` (and submodules) raises actionable [gcp-rest] error when httpx is absent."""
    script = """
import importlib, sys

class _BlockHttpx:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "httpx" or fullname.startswith("httpx."):
            raise ModuleNotFoundError("No module named 'httpx'", name="httpx")
        return None

sys.meta_path.insert(0, _BlockHttpx())
for target in ("rag_composer.clients", "rag_composer.clients.registry"):
    try:
        importlib.import_module(target)
    except ModuleNotFoundError as exc:
        assert exc.name == "httpx", f"unexpected exc.name={exc.name!r}"
        assert "rag-composer[gcp-rest]" in str(exc), f"missing install guidance: {exc}"
    else:
        raise AssertionError(f"expected ModuleNotFoundError for {target}")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"subprocess failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
