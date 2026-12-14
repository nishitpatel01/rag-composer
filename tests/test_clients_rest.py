"""Offline pytest suite for all Google Cloud REST clients (sync + native async via httpx.MockTransport)."""

from __future__ import annotations

import asyncio
import base64
import json
from typing import Any

import httpx
import pytest

from rag_composer.clients import (
    ANTHROPIC_VERTEX_VERSION,
    AnthropicVertexClient,
    ClientRegistry,
    DiscoveryEngineClient,
    DiscoveryEngineHTTPError,
    DocumentAIHTTPError,
    DocumentAILayoutClient,
    LAYOUT_PARSER_DISPLAY_NAME,
    LAYOUT_PARSER_TYPE,
    ModelArmorClient,
    ModelArmorConfigurationError,
    ModelArmorHTTPError,
    ModelArmorResponseError,
    OperationFailedError,
    OperationTimeoutError,
    RagEngineHTTPError,
    RagEngineResources,
    RankRecord,
    RankingClient,
    RankingError,
    RankingHTTPError,
    RankingResponseError,
    RawPredictHTTPError,
    VaisResources,
    VectorSearchV2Client,
    VertexRagClient,
    Vvs2HttpError,
    Vvs2Resources,
    aiplatform_host,
    batch_search_body,
    build_acl_filter,
    build_sparse_token_embedding,
    build_vais_acl_filter,
    classify_engine_config,
    data_object_id,
    data_object_request,
    ensure_layout_parser,
    ensure_layout_parser_async,
    make_record,
    model_armor_cost_usd,
    model_armor_tokens,
    raw_predict_url,
)
from rag_composer.clients.rag_engine import _contains_unprovisioned_key

PROJECT_ID = "demo-sdk-project-01"
PROJECT_NUMBER = "123456789012"
FAKE_TOKEN = "fake-offline-token"


async def _noop_async_sleep(_seconds: float) -> None:
    return None


def _noop_sleep(_seconds: float) -> None:
    return None


# ---------------------------------------------------------------------------
# 1. AnthropicVertexClient
# ---------------------------------------------------------------------------


def test_anthropic_global_and_regional_urls_and_no_temperature_sync() -> None:
    assert raw_predict_url(PROJECT_ID, "global", "claude-sonnet-4-6") == (
        f"https://aiplatform.googleapis.com/v1/projects/{PROJECT_ID}/locations/global/"
        "publishers/anthropic/models/claude-sonnet-4-6:rawPredict"
    )
    assert raw_predict_url(PROJECT_ID, "us-east5", "claude-sonnet-4-6") == (
        f"https://us-east5-aiplatform.googleapis.com/v1/projects/{PROJECT_ID}/locations/us-east5/"
        "publishers/anthropic/models/claude-sonnet-4-6:rawPredict"
    )

    captured_bodies: list[dict[str, Any]] = []
    captured_urls: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_urls.append(str(request.url))
        assert request.headers["authorization"] == f"Bearer {FAKE_TOKEN}"
        captured_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "id": "msg_sync_1",
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "Grounded answer."}],
                "usage": {"input_tokens": 120, "output_tokens": 30},
            },
        )

    with ClientRegistry(
        project_id=PROJECT_ID,
        token_provider=lambda: FAKE_TOKEN,
        transport=httpx.MockTransport(_handler),
    ) as reg:
        client = AnthropicVertexClient(model="claude-opus-4-6", location="global", registry=reg, sleep=_noop_sleep)
        res = client.complete("Explain hybrid retrieval.", system="Be concise.", temperature=None)
        assert res.text == "Grounded answer."
        assert res.input_tokens == 120
        assert res.output_tokens == 30
        assert res.attempts == 1
        assert "temperature" not in captured_bodies[0]
        assert captured_bodies[0]["anthropic_version"] == ANTHROPIC_VERTEX_VERSION
        assert captured_urls[0].startswith("https://aiplatform.googleapis.com/v1/")

        # Explicit non-None temperature IS sent
        client.complete("Explain again.", temperature=0.25)
        assert captured_bodies[1]["temperature"] == 0.25


@pytest.mark.asyncio
async def test_anthropic_async_retry_and_project_redaction() -> None:
    calls = 0

    async def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content.decode("utf-8"))
        assert "temperature" not in body
        if calls == 1:
            return httpx.Response(429, text=f"quota exceeded for projects/{PROJECT_NUMBER} ({PROJECT_ID})")
        if calls == 2:
            return httpx.Response(503, text="backend temporarily unavailable")
        return httpx.Response(
            200,
            json={
                "id": "msg_async_1",
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "Async retry succeeded."}],
                "usage": {"input_tokens": 45, "output_tokens": 12},
            },
        )

    async with ClientRegistry(
        project_id=PROJECT_ID,
        token_provider=lambda: FAKE_TOKEN,
        async_transport=httpx.MockTransport(_handler),
    ) as reg:
        client = AnthropicVertexClient(
            model="claude-sonnet-4-6",
            location="global",
            registry=reg,
            async_sleep=_noop_async_sleep,
        )
        res = await client.complete_async("Hello async")
        assert res.text == "Async retry succeeded."
        assert res.attempts == 3
        assert calls == 3

    # Non-retryable 400 fails immediately and redacts both project ID and project number
    async def _err_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            text=f"bad request on projects/{PROJECT_NUMBER} in {PROJECT_ID}",
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_err_handler)) as ac:
        client = AnthropicVertexClient(
            project_id=PROJECT_ID,
            model="claude-sonnet-4-6",
            location="global",
            token_provider=lambda: FAKE_TOKEN,
            async_client=ac,
            async_sleep=_noop_async_sleep,
        )
        with pytest.raises(RawPredictHTTPError) as exc_info:
            await client.complete_async("Fail fast")
        msg = str(exc_info.value)
        assert exc_info.value.status_code == 400
        assert PROJECT_ID not in msg
        assert PROJECT_NUMBER not in msg
        assert "${GCP_PROJECT_ID}" in msg
        assert "projects/${GCP_PROJECT_NUMBER}" in msg


# ---------------------------------------------------------------------------
# 2. ModelArmorClient
# ---------------------------------------------------------------------------


def _ma_response(match: bool, *, filter_name: str = "piAndJailbreakFilterResult") -> dict[str, Any]:
    state = "MATCH_FOUND" if match else "NO_MATCH_FOUND"
    return {
        "sanitizationResult": {
            "filterMatchState": state,
            "invocationResult": "SUCCESS",
            "filterResults": {
                "pi_and_jailbreak": {
                    filter_name: {
                        "executionState": "EXECUTION_SUCCESS",
                        "matchState": state,
                        "confidenceLevel": "HIGH" if match else "LOW_AND_ABOVE",
                    }
                }
            },
        }
    }


def test_model_armor_sync_prompt_response_and_error_redaction() -> None:
    seen_urls: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        if ":sanitizeUserPrompt" in str(request.url):
            assert "userPromptData" in body
            return httpx.Response(200, json=_ma_response(False))
        if ":sanitizeModelResponse" in str(request.url):
            assert body["modelResponseData"]["text"] == "Safe answer"
            assert body["userPrompt"] == "Original question"
            return httpx.Response(200, json=_ma_response(True))
        return httpx.Response(404, text=f"missing tpl-sec-01 in projects/{PROJECT_NUMBER}/{PROJECT_ID}")

    with httpx.Client(transport=httpx.MockTransport(_handler)) as hc:
        client = ModelArmorClient(
            project_id=PROJECT_ID,
            location="us-central1",
            template_id="tpl-sec-01",
            token_provider=lambda: FAKE_TOKEN,
            http_client=hc,
            sleep=_noop_sleep,
        )
        p_out = client.sanitize_user_prompt("What is the retention policy?")
        assert not p_out.matched
        assert p_out.tokens_screened == model_armor_tokens("What is the retention policy?")

        r_out = client.sanitize_model_response("Safe answer", user_prompt="Original question")
        assert r_out.matched
        assert "pi_and_jailbreak" in r_out.matched_filters
        assert model_armor_cost_usd(r_out.tokens_screened) >= 0.0

        assert client.get_or_none("https://modelarmor.us-central1.rep.googleapis.com/v1/missing") is None

    # Empty template fails loudly with ModelArmorConfigurationError
    with pytest.raises(ModelArmorConfigurationError):
        ModelArmorClient(project_id=PROJECT_ID, location="us-central1", template_id="", token_provider=lambda: FAKE_TOKEN)

    # Non-404 error redacts project ID, project number, and template ID
    def _forbidden(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(403, text=f"denied tpl-sec-01 on projects/{PROJECT_NUMBER} ({PROJECT_ID})")

    with httpx.Client(transport=httpx.MockTransport(_forbidden)) as hc:
        client = ModelArmorClient(
            project_id=PROJECT_ID,
            location="us-central1",
            template_id="tpl-sec-01",
            token_provider=lambda: FAKE_TOKEN,
            http_client=hc,
            sleep=_noop_sleep,
        )
        with pytest.raises(ModelArmorHTTPError) as exc_info:
            client.sanitize_user_prompt("hello")
        err_msg = str(exc_info.value)
        assert PROJECT_ID not in err_msg
        assert PROJECT_NUMBER not in err_msg
        assert "tpl-sec-01" not in err_msg
        assert "${MODEL_ARMOR_TEMPLATE_ID}" in err_msg


@pytest.mark.asyncio
async def test_model_armor_bounded_waves_deterministic_lowest_index_and_short_circuit() -> None:
    """Wave 1 (0, 1, 2) has index 2 finish BEFORE index 1; index 1 MUST win and Wave 2 (3..6) MUST NOT run."""
    in_flight = 0
    max_in_flight = 0
    screened_texts: list[str] = []

    async def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal in_flight, max_in_flight
        body = json.loads(request.content.decode("utf-8"))
        text = body["userPromptData"]["text"]
        screened_texts.append(text)
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        try:
            # Make chunk-2 return faster than chunk-1 to prove deterministic lowest-index ordering
            if text == "chunk-1":
                await asyncio.sleep(0.03)
                return httpx.Response(200, json=_ma_response(True))
            if text == "chunk-2":
                await asyncio.sleep(0.005)
                return httpx.Response(200, json=_ma_response(True))
            await asyncio.sleep(0.01)
            return httpx.Response(200, json=_ma_response(False))
        finally:
            in_flight -= 1

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as ac:
        client = ModelArmorClient(
            project_id=PROJECT_ID,
            location="us-central1",
            template_id="tpl-wave-01",
            token_provider=lambda: FAKE_TOKEN,
            async_client=ac,
            async_sleep=_noop_async_sleep,
        )
        chunks = [f"chunk-{i}" for i in range(7)]
        result = await client.screen_chunks_async(chunks, max_concurrency=3)

    assert result.blocked is True
    assert result.matched_index == 1  # Lowest index in wave 1, even though chunk-2 finished earlier
    assert result.waves_executed == 1
    assert result.chunks_screened == 3
    assert max_in_flight <= 3
    assert set(screened_texts) == {"chunk-0", "chunk-1", "chunk-2"}
    assert "chunk-3" not in screened_texts


@pytest.mark.asyncio
async def test_model_armor_waves_all_clean_respects_max_concurrency_3() -> None:
    in_flight = 0
    max_in_flight = 0

    class _ChunkObj:
        def __init__(self, content: str) -> None:
            self.content = content

    async def _handler(_request: httpx.Request) -> httpx.Response:
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        try:
            await asyncio.sleep(0.01)
            return httpx.Response(200, json=_ma_response(False))
        finally:
            in_flight -= 1

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as ac:
        client = ModelArmorClient(
            project_id=PROJECT_ID,
            location="us-central1",
            template_id="tpl-wave-02",
            token_provider=lambda: FAKE_TOKEN,
            async_client=ac,
            async_sleep=_noop_async_sleep,
        )
        chunks = [_ChunkObj(f"safe text {i}") for i in range(7)]
        result = await client.screen_chunks_async(chunks, max_concurrency=3)

    assert result.blocked is False
    assert result.matched_index is None
    assert result.chunks_screened == 7
    assert result.waves_executed == 3  # 3 + 3 + 1
    assert max_in_flight <= 3


def test_model_armor_failure_invocation_rejected() -> None:
    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"sanitizationResult": {"filterMatchState": "NO_MATCH_FOUND", "invocationResult": "FAILURE"}},
        )

    with httpx.Client(transport=httpx.MockTransport(_handler)) as hc:
        client = ModelArmorClient(
            project_id=PROJECT_ID,
            location="us-central1",
            template_id="tpl-sec-01",
            token_provider=lambda: FAKE_TOKEN,
            http_client=hc,
        )
        with pytest.raises(ModelArmorResponseError, match="FAILURE"):
            client.sanitize_user_prompt("hello")


# ---------------------------------------------------------------------------
# 3. RankingClient
# ---------------------------------------------------------------------------


def test_ranking_sync_and_truncation_and_errors() -> None:
    rec1 = make_record("r1", "Doc A", "x" * 4000)
    assert rec1.content_truncated is True
    assert len(rec1.content) == 3600
    rec2 = RankRecord(id="r2", title="Doc B", content="Exact match snippet.")

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-goog-user-project"] == PROJECT_ID
        body = json.loads(request.content.decode("utf-8"))
        assert body["topN"] == 2
        assert body["ignoreRecordDetailsInResponse"] is True
        return httpx.Response(200, json={"records": [{"id": "r2", "score": 0.94}, {"id": "r1", "score": 0.41}]})

    with httpx.Client(transport=httpx.MockTransport(_handler)) as hc:
        client = RankingClient(
            project_id=PROJECT_ID,
            token_provider=lambda: FAKE_TOKEN,
            http_client=hc,
            sleep=_noop_sleep,
        )
        res = client.rank("exact match", [rec1, rec2], top_n=2)
        assert res.scores == (("r2", 0.94), ("r1", 0.41))
        assert res.attempts == 1

    # Unknown record id fails with RankingResponseError (subclass of RankingError)
    def _bad_id(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"records": [{"id": "hallucinated", "score": 0.9}]})

    with httpx.Client(transport=httpx.MockTransport(_bad_id)) as hc:
        client = RankingClient(project_id=PROJECT_ID, token_provider=lambda: FAKE_TOKEN, http_client=hc)
        with pytest.raises(RankingResponseError) as exc_info:
            client.rank("query", [rec2], top_n=1)
        assert isinstance(exc_info.value, RankingError)


@pytest.mark.asyncio
async def test_ranking_async_retry_and_http_error() -> None:
    attempts = 0

    async def _handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503, text="try again")
        return httpx.Response(200, json={"records": [{"id": "c1", "score": 0.88}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as ac:
        client = RankingClient(
            project_id=PROJECT_ID,
            token_provider=lambda: FAKE_TOKEN,
            async_client=ac,
            async_sleep=_noop_async_sleep,
        )
        res = await client.rank_async("query", [RankRecord("c1", "T", "Body")])
        assert res.scores == (("c1", 0.88),)
        assert res.attempts == 2

    async def _err(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text=f"invalid for projects/{PROJECT_NUMBER}/{PROJECT_ID}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(_err)) as ac:
        client = RankingClient(project_id=PROJECT_ID, token_provider=lambda: FAKE_TOKEN, async_client=ac)
        with pytest.raises(RankingHTTPError) as exc_info:
            await client.rank_async("query", [RankRecord("c1", "T", "Body")])
        assert isinstance(exc_info.value, RankingError)
        assert PROJECT_ID not in str(exc_info.value)
        assert PROJECT_NUMBER not in str(exc_info.value)


# ---------------------------------------------------------------------------
# 4. DiscoveryEngineClient (Vertex AI Search)
# ---------------------------------------------------------------------------


def test_vertex_search_sync_search_import_lro_and_delete() -> None:
    res = VaisResources(project_id=PROJECT_ID, location="global", data_store_id="ds-01", engine_id="eng-01")
    acl_flt = build_vais_acl_filter(["group-eng", "group-sec"], workspace_id="ws_abc123")
    assert acl_flt == 'workspace_id: ANY("ws_abc123") AND allowed_groups: ANY("group-eng", "group-sec")'

    polls = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal polls
        url = str(request.url)
        if request.method == "POST" and url.endswith(":search"):
            body = json.loads(request.content.decode("utf-8"))
            assert body["filter"] == acl_flt
            assert body["contentSearchSpec"]["summarySpec"]["summaryResultCount"] == 3
            return httpx.Response(200, json={"results": [{"id": "d1"}], "totalSize": 1})
        if request.method == "POST" and url.endswith("/documents:import"):
            body = json.loads(request.content.decode("utf-8"))
            assert body["gcsSource"]["inputUris"] == ["gs://demo-bucket/doc1.pdf"]
            return httpx.Response(200, json={"name": f"{res.branch_path}/operations/op-1", "done": False})
        if request.method == "GET" and url.endswith("/operations/op-1"):
            polls += 1
            return httpx.Response(
                200,
                json={"name": f"{res.branch_path}/operations/op-1", "done": polls >= 2, "metadata": {"successCount": 1}},
            )
        if request.method == "DELETE" and url.endswith("/documents/missing"):
            return httpx.Response(404, text="not found")
        if request.method == "DELETE" and url.endswith("/documents/doc1"):
            return httpx.Response(204, text="")
        raise AssertionError(f"Unexpected request {request.method} {url}")

    with httpx.Client(transport=httpx.MockTransport(_handler)) as hc:
        client = DiscoveryEngineClient(
            project_id=PROJECT_ID,
            location="global",
            token_provider=lambda: FAKE_TOKEN,
            http_client=hc,
            sleep=_noop_sleep,
        )
        doc, attempts = client.search("sla requirements", resources=res, summary_result_count=3, filter_expr=acl_flt)
        assert attempts == 1
        assert doc["totalSize"] == 1

        op = client.import_documents(
            resources=res,
            gcs_uris=["gs://demo-bucket/doc1.pdf"],
            wait=True,
            deadline_seconds=60.0,
            interval_seconds=1.0,
        )
        assert op["done"] is True
        assert polls == 2

        assert client.delete_document(f"{res.branch_path}/documents/doc1") is True
        assert client.delete_document(f"{res.branch_path}/documents/missing", ignore_missing=True) is False
        with pytest.raises(DiscoveryEngineHTTPError) as exc_info:
            client.delete_document(f"{res.branch_path}/documents/missing", ignore_missing=False)
        assert exc_info.value.status_code == 404


@pytest.mark.asyncio
async def test_vertex_search_async_search_and_lro_errors() -> None:
    res = VaisResources(project_id=PROJECT_ID, location="us", data_store_id="ds-us", engine_id="eng-us")

    async def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        assert url.startswith("https://us-discoveryengine.googleapis.com/v1/")
        if url.endswith(":search"):
            return httpx.Response(200, json={"results": [{"id": "d2"}], "totalSize": 1})
        if url.endswith("/operations/fail-op"):
            return httpx.Response(
                200,
                json={
                    "name": f"{res.branch_path}/operations/fail-op",
                    "done": True,
                    "error": {"code": 3, "message": f"bad doc in projects/{PROJECT_NUMBER}/{PROJECT_ID}"},
                },
            )
        if url.endswith("/operations/slow-op"):
            return httpx.Response(200, json={"name": f"{res.branch_path}/operations/slow-op", "done": False})
        raise AssertionError(f"Unexpected {url}")

    clock_val = [0.0]

    def _clock() -> float:
        return clock_val[0]

    async def _advance_sleep(sec: float) -> None:
        clock_val[0] += sec

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as ac:
        client = DiscoveryEngineClient(
            project_id=PROJECT_ID,
            location="us",
            token_provider=lambda: FAKE_TOKEN,
            async_client=ac,
            async_sleep=_advance_sleep,
            clock=_clock,
        )
        doc, _ = await client.search_async("hello", resources=res)
        assert doc["results"][0]["id"] == "d2"

        with pytest.raises(OperationFailedError) as err:
            await client.poll_operation_async(
                {"name": f"{res.branch_path}/operations/fail-op", "done": False},
                deadline_seconds=10.0,
                interval_seconds=1.0,
            )
        assert PROJECT_ID not in str(err.value)
        assert PROJECT_NUMBER not in str(err.value)

        with pytest.raises(OperationTimeoutError):
            await client.poll_operation_async(
                {"name": f"{res.branch_path}/operations/slow-op", "done": False},
                deadline_seconds=2.0,
                interval_seconds=1.0,
            )


# ---------------------------------------------------------------------------
# 5. VertexRagClient (RAG Engine + regional unprovisioned safety guard)
# ---------------------------------------------------------------------------


def test_rag_engine_unprovisioned_safety_guard_blocks_before_http() -> None:
    with pytest.raises(ValueError, match="regional"):
        aiplatform_host("global")

    assert _contains_unprovisioned_key({"ragManagedDbConfig": {"unprovisioned": {}}}) is True
    assert _contains_unprovisioned_key({"ragManagedDbConfig": {"spanner": {"unprovisioned": {}}}}) is True
    assert _contains_unprovisioned_key({"ragManagedDbConfig": {"basic": {}}}) is False
    assert classify_engine_config({"ragManagedDbConfig": {"spanner": {"scaled": {}}}}) == "spanner_scaled"

    transport_calls = 0

    def _handler(_request: httpx.Request) -> httpx.Response:
        nonlocal transport_calls
        transport_calls += 1
        return httpx.Response(200, json={"ok": True})

    res = RagEngineResources(project_id=PROJECT_ID, location="us-central1", corpus_id="corpus-1")
    with httpx.Client(transport=httpx.MockTransport(_handler)) as hc:
        client = VertexRagClient(
            project_id=PROJECT_ID,
            location="us-central1",
            token_provider=lambda: FAKE_TOKEN,
            http_client=hc,
        )
        with pytest.raises(ValueError, match="Refusing to unprovision or delete"):
            client.request("PATCH", res.engine_config_path, body={"ragManagedDbConfig": {"unprovisioned": {}}})
        with pytest.raises(ValueError, match="Refusing to unprovision or delete"):
            client.request("POST", res.engine_config_path, body={"nested": [{"spanner": {"unprovisioned": {}}}]})
        with pytest.raises(ValueError, match="Refusing to unprovision or delete"):
            client.request("DELETE", res.engine_config_path)
        assert transport_calls == 0

        # Non-destructive ragEngineConfig PATCH IS permitted
        doc, _ = client.request("PATCH", res.engine_config_path, body={"ragManagedDbConfig": {"basic": {}}})
        assert doc == {"ok": True}
        assert transport_calls == 1


@pytest.mark.asyncio
async def test_rag_engine_sync_and_async_retrieve_crud_and_import() -> None:
    res = RagEngineResources(project_id=PROJECT_ID, location="us-central1", corpus_id="corp123")
    calls: list[tuple[str, str]] = []

    def _dispatch(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        calls.append((request.method, url))
        if request.method == "POST" and url.endswith(":retrieveContexts"):
            body = json.loads(request.content.decode("utf-8"))
            assert body["vertexRagStore"]["ragResources"][0]["ragCorpus"] == res.corpus_path
            return httpx.Response(200, json={"contexts": {"contexts": [{"text": "ctx-1"}]}})
        if request.method == "POST" and url.endswith("/ragCorpora"):
            return httpx.Response(200, json={"name": f"{res.parent_path}/operations/create-1", "done": True})
        if request.method == "GET" and "/ragCorpora?" in url:
            if "pageToken=p2" in url:
                return httpx.Response(200, json={"ragCorpora": [{"name": res.corpus_path}]})
            return httpx.Response(200, json={"ragCorpora": [{"name": f"{res.corpora_path}/c0"}], "nextPageToken": "p2"})
        if request.method == "POST" and url.endswith("/ragFiles:import"):
            body = json.loads(request.content.decode("utf-8"))
            assert body["importRagFilesConfig"]["gcsSource"]["uris"] == ["gs://bkt/f1.pdf"]
            return httpx.Response(200, json={"name": f"{res.parent_path}/operations/imp-1", "done": True})
        if request.method == "DELETE" and url.endswith(res.corpus_path):
            return httpx.Response(200, json={"name": f"{res.parent_path}/operations/del-1", "done": True})
        if request.method == "GET" and url.endswith("/ragCorpora/missing"):
            return httpx.Response(404, text="missing")
        raise AssertionError(f"Unexpected {request.method} {url}")

    # Sync path
    with httpx.Client(transport=httpx.MockTransport(_dispatch)) as hc:
        client = VertexRagClient(
            project_id=PROJECT_ID,
            location="us-central1",
            token_provider=lambda: FAKE_TOKEN,
            http_client=hc,
            sleep=_noop_sleep,
        )
        doc, attempts = client.retrieve_contexts("what is the sla?", corpus_id="corp123", top_k=5)
        assert attempts == 1
        assert doc["contexts"]["contexts"][0]["text"] == "ctx-1"
        assert len(client.list_corpora()) == 2
        assert client.get_corpus("missing") is None
        op = client.import_files(res.corpus_path, ["gs://bkt/f1.pdf"], wait=True)
        assert op["done"] is True
        assert client.delete_corpus_if_exists(res.corpus_path) is True

    # Native async path (including unprovisioned safety guard!)
    async def _async_dispatch(request: httpx.Request) -> httpx.Response:
        return _dispatch(request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_async_dispatch)) as ac:
        client = VertexRagClient(
            project_id=PROJECT_ID,
            location="us-central1",
            token_provider=lambda: FAKE_TOKEN,
            async_client=ac,
            async_sleep=_noop_async_sleep,
        )
        with pytest.raises(ValueError, match="Refusing to unprovision"):
            await client.request_async("PATCH", res.engine_config_path, body={"ragManagedDbConfig": {"unprovisioned": {}}})

        doc, _ = await client.retrieve_contexts_async("what is the sla?", corpus_path=res.corpus_path, top_k=3)
        assert doc["contexts"]["contexts"][0]["text"] == "ctx-1"
        created = await client.create_corpus_async(display_name="my-corpus", wait=True)
        assert created["done"] is True
        imp = await client.import_files_async(res.corpus_path, ["gs://bkt/f1.pdf"], wait=True)
        assert imp["done"] is True
        assert await client.delete_corpus_if_exists_async(res.corpus_path) is True


# ---------------------------------------------------------------------------
# 6. VectorSearchV2Client (Dense ScaNN + CRC32 Sparse RRF + $in ACL + Upsert)
# ---------------------------------------------------------------------------


def test_vvs2_sparse_rrf_acl_filter_and_sync_upsert() -> None:
    with pytest.raises(ValueError, match="regional"):
        Vvs2Resources(project_id=PROJECT_ID, location="global", collection_id="col-1")

    sparse = build_sparse_token_embedding("FAR-52-219 compliance and FAR-52-219 small-business rules")
    assert sparse["indices"]
    assert all(0 <= idx <= 0x7FFFFFFF for idx in sparse["indices"])
    assert sparse["indices"] == sorted(sparse["indices"])
    # Deterministic across repeated calls
    assert sparse == build_sparse_token_embedding("FAR-52-219 compliance and FAR-52-219 small-business rules")

    flt = build_acl_filter(caller_groups=["eng", "finance", "eng"], solicitation_filter="sol_01")
    assert flt == {
        "$and": [
            {"solicitation_id": {"$eq": "sol_01"}},
            {"allowed_groups": {"$in": ["eng", "finance"]}},
        ]
    }

    res = Vvs2Resources(project_id=PROJECT_ID, location="us-central1", collection_id="col-01", index_id="idx-01")
    body = batch_search_body(
        query_vector=[0.1, 0.2, 0.3],
        query_text="hybrid search query",
        top_k=5,
        index_name=res.index_name,
        caller_groups=["eng"],
    )
    assert len(body["searches"]) == 2
    assert body["searches"][0]["vectorSearch"]["searchField"] == "dense_embedding"
    assert body["searches"][0]["vectorSearch"]["filter"] == {"allowed_groups": {"$in": ["eng"]}}
    assert body["searches"][1]["vectorSearch"]["searchField"] == "sparse_embedding"
    assert body["searches"][1]["vectorSearch"]["filter"] == {"allowed_groups": {"$in": ["eng"]}}
    assert body["combine"]["ranker"]["rrf"]["weights"] == [1.0, 1.0]

    # Dense-only omits sparse leg & combine
    dense_body = batch_search_body(query_vector=[0.1, 0.2], query_text="hybrid", top_k=5, dense_only=True)
    assert len(dense_body["searches"]) == 1
    assert "combine" not in dense_body

    # data_object_id + data_object_request
    obj_req = data_object_request(
        collection_name=res.collection_name,
        chunk_row={"chunk_id": "doc1_c0", "content": "Zero trust security control", "allowed_groups": ["sec"]},
        dense_embedding=[0.5, 0.5],
    )
    assert obj_req["dataObjectId"] == data_object_id("doc1_c0")
    assert obj_req["dataObjectId"].startswith("chk-")
    assert obj_req["dataObject"]["data"]["allowed_groups"] == ["sec"]
    assert "sparse_embedding" in obj_req["dataObject"]["vectors"]

    # Sync batch_search + upsert_data_objects (409 -> batchUpdate fallback!)
    seen_paths: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        seen_paths.append(url)
        if url.endswith("/dataObjects:batchSearch"):
            return httpx.Response(200, json={"results": [{"results": []}]})
        if url.endswith("/dataObjects:batchCreate"):
            return httpx.Response(409, text="already exists")
        if url.endswith("/dataObjects:batchUpdate"):
            payload = json.loads(request.content.decode("utf-8"))
            assert payload["requests"][0]["updateMask"] == "data,vectors"
            assert payload["requests"][0]["dataObject"]["name"].endswith(f"/dataObjects/{obj_req['dataObjectId']}")
            return httpx.Response(200, json={"dataObjects": []})
        raise AssertionError(f"Unexpected {url}")

    with httpx.Client(transport=httpx.MockTransport(_handler)) as hc:
        client = VectorSearchV2Client(
            project_id=PROJECT_ID,
            location="us-central1",
            token_provider=lambda: FAKE_TOKEN,
            http_client=hc,
            sleep=_noop_sleep,
        )
        doc, attempts = client.batch_search(
            res.collection_name,
            query_vector=[0.1, 0.2],
            query_text="security control",
            top_k=5,
            caller_groups=["sec"],
        )
        assert attempts == 1
        assert "results" in doc

        summary = client.upsert_data_objects(res.collection_name, [obj_req])
        assert summary == {"created_batches": 0, "updated_batches": 1, "total_objects": 1}


@pytest.mark.asyncio
async def test_vvs2_async_batch_search_upsert_and_redaction() -> None:
    res = Vvs2Resources(project_id=PROJECT_ID, location="us-central1", collection_id="col-async")
    obj_req = data_object_request(
        collection_name=res.collection_name,
        chunk_row={"chunk_id": "c-async", "content": "Vector Search 2.0 hybrid RRF"},
        dense_embedding=[0.2, 0.8],
        default_allowed_groups=["all-employees"],
    )
    assert obj_req["dataObject"]["data"]["allowed_groups"] == ["all-employees"]

    async def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/dataObjects:batchSearch"):
            return httpx.Response(200, json={"results": [{"results": [{"dataObject": {"dataObjectId": "chk-1"}}]}]})
        if url.endswith("/dataObjects:batchCreate"):
            return httpx.Response(200, json={"dataObjects": []})
        return httpx.Response(403, text=f"denied projects/{PROJECT_NUMBER}/{PROJECT_ID}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as ac:
        client = VectorSearchV2Client(
            project_id=PROJECT_ID,
            location="us-central1",
            token_provider=lambda: FAKE_TOKEN,
            async_client=ac,
            async_sleep=_noop_async_sleep,
        )
        doc, _ = await client.batch_search_async(res.collection_name, query_vector=[0.2, 0.8], query_text="RRF", top_k=3)
        assert doc["results"][0]["results"][0]["dataObject"]["dataObjectId"] == "chk-1"

        summary = await client.upsert_data_objects_async(res.collection_name, [obj_req])
        assert summary == {"created_batches": 1, "updated_batches": 0, "total_objects": 1}

        with pytest.raises(Vvs2HttpError) as exc_info:
            await client.request_async("GET", f"{res.parent}/collections")
        assert PROJECT_ID not in str(exc_info.value)
        assert PROJECT_NUMBER not in str(exc_info.value)


# ---------------------------------------------------------------------------
# 7. DocumentAILayoutClient
# ---------------------------------------------------------------------------


def test_documentai_sync_list_create_process_and_validation() -> None:
    pdf_bytes = b"%PDF-1.7\n1 0 obj\n<<>>\nendobj\n%%EOF"
    created_called = False

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal created_called
        url = str(request.url)
        if request.method == "GET" and "/processors?" in url:
            if "pageToken=next1" in url:
                return httpx.Response(200, json={"processors": []})
            return httpx.Response(
                200,
                json={
                    "processors": [
                        {
                            "name": f"projects/{PROJECT_NUMBER}/locations/us/processors/other123",
                            "displayName": "unrelated-ocr",
                            "type": "OCR_PROCESSOR",
                            "state": "ENABLED",
                        }
                    ],
                    "nextPageToken": "next1",
                },
            )
        if request.method == "POST" and url.endswith("/processors"):
            created_called = True
            body = json.loads(request.content.decode("utf-8"))
            assert body["type"] == LAYOUT_PARSER_TYPE
            assert body["displayName"] == LAYOUT_PARSER_DISPLAY_NAME
            return httpx.Response(
                200,
                json={
                    "name": f"projects/{PROJECT_NUMBER}/locations/us/processors/proc999",
                    "displayName": LAYOUT_PARSER_DISPLAY_NAME,
                    "type": LAYOUT_PARSER_TYPE,
                    "state": "ENABLED",
                    "defaultProcessorVersion": "projects/1/locations/us/processors/proc999/processorVersions/pretrained-v1",
                },
            )
        if request.method == "POST" and url.endswith("/processors/proc999:process"):
            body = json.loads(request.content.decode("utf-8"))
            assert base64.b64decode(body["rawDocument"]["content"]) == pdf_bytes
            assert body["rawDocument"]["mimeType"] == "application/pdf"
            return httpx.Response(200, json={"document": {"documentLayout": {"blocks": [{"blockId": "1"}]}}})
        raise AssertionError(f"Unexpected {request.method} {url}")

    with httpx.Client(transport=httpx.MockTransport(_handler)) as hc:
        client = DocumentAILayoutClient(
            project_id=PROJECT_ID,
            location="us",
            token_provider=lambda: FAKE_TOKEN,
            http_client=hc,
            sleep=_noop_sleep,
        )
        proc, was_created = ensure_layout_parser(client)
        assert was_created is True
        assert created_called is True
        assert proc.processor_id == "proc999"
        assert proc.default_version == "pretrained-v1"

        document, attempts = client.process_pdf(proc.processor_id, pdf_bytes, {"layoutConfig": {}})
        assert attempts == 1
        assert document["documentLayout"]["blocks"][0]["blockId"] == "1"

        with pytest.raises(ValueError, match="%PDF-"):
            client.process_pdf("proc999", b"not a pdf")


@pytest.mark.asyncio
async def test_documentai_async_process_retry_and_redaction() -> None:
    pdf_bytes = b"%PDF-1.4\n%%EOF"
    attempts = 0

    async def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        url = str(request.url)
        if request.method == "GET" and "/processors?" in url:
            return httpx.Response(
                200,
                json={
                    "processors": [
                        {
                            "name": f"projects/{PROJECT_NUMBER}/locations/eu/processors/euproc1",
                            "displayName": LAYOUT_PARSER_DISPLAY_NAME,
                            "type": LAYOUT_PARSER_TYPE,
                            "state": "ENABLED",
                        }
                    ]
                },
            )
        if request.method == "POST" and url.endswith("/processorVersions/v1.0:process"):
            attempts += 1
            if attempts == 1:
                return httpx.Response(503, text="transient overload")
            return httpx.Response(200, json={"document": {"text": "parsed async"}})
        return httpx.Response(400, text=f"invalid projects/{PROJECT_NUMBER} in {PROJECT_ID}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as ac:
        client = DocumentAILayoutClient(
            project_id=PROJECT_ID,
            location="eu",
            token_provider=lambda: FAKE_TOKEN,
            async_client=ac,
            async_sleep=_noop_async_sleep,
        )
        proc, was_created = await ensure_layout_parser_async(client)
        assert was_created is False
        assert proc.processor_id == "euproc1"

        doc, n_attempts = await client.process_pdf_async("euproc1", pdf_bytes, version="v1.0")
        assert n_attempts == 2
        assert doc["text"] == "parsed async"

        with pytest.raises(DocumentAIHTTPError) as exc_info:
            await client.process_pdf_async("badproc", pdf_bytes)
        assert exc_info.value.status_code == 400
        assert PROJECT_ID not in str(exc_info.value)
        assert PROJECT_NUMBER not in str(exc_info.value)


# ---------------------------------------------------------------------------
# 8. Additional Edge-Case Coverage
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_model_armor_async_sanitize_and_wave2_short_circuit_and_all_filters() -> None:
    screened: list[str] = []

    async def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if ":sanitizeModelResponse" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "sanitizationResult": {
                        "filterMatchState": "MATCH_FOUND",
                        "invocationResult": "SUCCESS",
                        "filterResults": {
                            "rai": {
                                "raiFilterResult": {
                                    "matchState": "MATCH_FOUND",
                                    "raiFilterTypeResults": [{"filterType": "HATE_SPEECH", "matchState": "MATCH_FOUND"}],
                                }
                            },
                            "sdp": {
                                "sdpFilterResult": {
                                    "inspectResult": {
                                        "matchState": "MATCH_FOUND",
                                        "findings": [{"infoType": "US_SOCIAL_SECURITY_NUMBER"}],
                                    }
                                }
                            },
                            "malicious_uris": {
                                "maliciousUriFilterResult": {
                                    "matchState": "MATCH_FOUND",
                                    "maliciousUriMatchedItems": [{"uri": "https://evil.example"}],
                                }
                            },
                        },
                    }
                },
            )
        text = body["userPromptData"]["text"]
        screened.append(text)
        return httpx.Response(200, json=_ma_response(text == "item-4"))

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as ac:
        client = ModelArmorClient(
            project_id=PROJECT_ID,
            location="us-central1",
            template_id="tpl-all-filters",
            token_provider=lambda: FAKE_TOKEN,
            async_client=ac,
            async_sleep=_noop_async_sleep,
        )
        resp_out = await client.sanitize_model_response_async("unsafe output", user_prompt="prompt")
        assert resp_out.matched is True
        assert set(resp_out.matched_filters) == {
            "rai:HATE_SPEECH",
            "sdp:US_SOCIAL_SECURITY_NUMBER",
            "malicious_uri",
        }

        # Wave 1 (0,1,2) clean, Wave 2 (3,4,5) matches item-4 -> Wave 3 (6,7,8) never runs!
        chunks = [f"item-{i}" for i in range(9)]
        wave_out = await client.screen_chunks_async(chunks, max_concurrency=3)
        assert wave_out.blocked is True
        assert wave_out.matched_index == 4
        assert wave_out.waves_executed == 2
        assert wave_out.chunks_screened == 6
        assert "item-6" not in screened


def test_rag_engine_deep_nesting_guard_and_vvs2_wait_operation_and_docai_size_limit() -> None:
    # Excessive nesting in _contains_unprovisioned_key raises ValueError
    deep: Any = {"leaf": 1}
    for _ in range(20):
        deep = {"nest": deep}
    with pytest.raises(ValueError, match="nesting exceeds guard bound"):
        _contains_unprovisioned_key(deep)

    # VVS2 wait_operation success & failure redaction
    polls = 0

    def _vvs2_handler(request: httpx.Request) -> httpx.Response:
        nonlocal polls
        polls += 1
        if "fail-op" in str(request.url):
            return httpx.Response(
                200,
                json={"done": True, "error": {"code": 13, "message": f"boom projects/{PROJECT_NUMBER}/{PROJECT_ID}"}},
            )
        return httpx.Response(200, json={"done": polls >= 2, "response": {"ok": True}})

    with httpx.Client(transport=httpx.MockTransport(_vvs2_handler)) as hc:
        vvs2 = VectorSearchV2Client(
            project_id=PROJECT_ID,
            location="us-central1",
            token_provider=lambda: FAKE_TOKEN,
            http_client=hc,
            sleep=_noop_sleep,
        )
        done = vvs2.wait_operation(f"projects/{PROJECT_ID}/locations/us-central1/operations/ok-op", timeout_seconds=10.0)
        assert done["done"] is True
        assert polls == 2

        with pytest.raises(RuntimeError) as exc_info:
            vvs2.wait_operation(f"projects/{PROJECT_ID}/locations/us-central1/operations/fail-op", timeout_seconds=10.0)
        assert PROJECT_ID not in str(exc_info.value)
        assert PROJECT_NUMBER not in str(exc_info.value)

    # DocAI rejects >20 MB PDFs before sending HTTP
    docai = DocumentAILayoutClient(
        project_id=PROJECT_ID,
        location="us",
        token_provider=lambda: FAKE_TOKEN,
    )
    oversized = b"%PDF-1.7" + (b"0" * (20 * 1024 * 1024))
    with pytest.raises(ValueError, match="20 MB"):
        docai.process_pdf("proc1", oversized)


@pytest.mark.asyncio
async def test_documentai_list_processors_url_encodes_page_token() -> None:
    """Base64 page tokens containing '+', '/', '=' are percent-encoded in both sync and async list_processors."""
    raw_token = "page+2/part=1=="
    expected_encoded = "page%2B2%2Fpart%3D1%3D%3D"
    seen_raw_urls: list[str] = []

    def _make_response(request: httpx.Request) -> httpx.Response:
        raw_url = str(request.url)
        seen_raw_urls.append(raw_url)
        if "pageToken=" not in raw_url:
            return httpx.Response(
                200,
                json={
                    "processors": [
                        {
                            "name": f"projects/{PROJECT_NUMBER}/locations/us/processors/p1",
                            "displayName": "proc-1",
                            "type": LAYOUT_PARSER_TYPE,
                            "state": "ENABLED",
                        }
                    ],
                    "nextPageToken": raw_token,
                },
            )
        assert f"pageToken={expected_encoded}" in raw_url, f"pageToken was not URL-encoded: {raw_url}"
        return httpx.Response(
            200,
            json={
                "processors": [
                    {
                        "name": f"projects/{PROJECT_NUMBER}/locations/us/processors/p2",
                        "displayName": "proc-2",
                        "type": LAYOUT_PARSER_TYPE,
                        "state": "ENABLED",
                    }
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(_make_response)) as hc:
        client = DocumentAILayoutClient(
            project_id=PROJECT_ID,
            location="us",
            token_provider=lambda: FAKE_TOKEN,
            http_client=hc,
        )
        procs = client.list_processors()
        assert [p.processor_id for p in procs] == ["p1", "p2"]

    async def _async_handler(request: httpx.Request) -> httpx.Response:
        return _make_response(request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_async_handler)) as ac:
        client = DocumentAILayoutClient(
            project_id=PROJECT_ID,
            location="us",
            token_provider=lambda: FAKE_TOKEN,
            async_client=ac,
        )
        procs_async = await client.list_processors_async()
        assert [p.processor_id for p in procs_async] == ["p1", "p2"]

    assert sum(1 for u in seen_raw_urls if f"pageToken={expected_encoded}" in u) == 2
