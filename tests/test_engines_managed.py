"""Offline unit tests for managed GCP RAG engines (VAIS, RAG Engine, Vector Search 2.0)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from rag_composer.core.acl import (
    AclEnforcementUnsupportedError,
    AclValidationError,
    CallerAccessContext,
)
from rag_composer.core.config import RagEngineConfig, RankingConfig, VertexSearchConfig, Vvs2Config
from rag_composer.core.pricing import (
    ModelPrice,
    PriceRegistry,
    cost_from_usage,
    rank_billed_counts,
    rank_cost_usd,
    vais_query_cost_usd,
)
from rag_composer.core.telemetry import RecordingStageEmitter
from rag_composer.engines import managed, rag_engine, vertex_search, vvs2
from rag_composer.engines.base import BaseRAGEngine
from rag_composer.engines.synthesis import (
    PROVIDER_ANTHROPIC_VERTEX,
    PROVIDER_VERTEX_GEMINI,
    GeminiSynthesizer,
    SynthesisModelSpec,
    SynthesisOutput,
    SynthesisPrompt,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"

_PROJECT = "example-project"
_CORPUS_BUCKET = "example-corpus-bucket"
_UPLOAD_BUCKET = "example-upload-bucket"
_CORPUS_ID = "corpus-alpha-123"
_UPL_CORPUS_ID = "corpus-upload-456"
_WS = "upl_0123456789ab"
_SYNTHETIC_NUM = "123456789012"
_SYNTHETIC_NUM_ALT = "987654321"

_FORBIDDEN_THIRD_PARTY_PREFIXES: tuple[str, ...] = (
    "httpx",
    "httpcore",
    "h2",
    "google",
    "requests",
    "urllib3",
    "anyio",
    "pydantic",
    "pymupdf",
    "fitz",
    "psycopg",
)


class _FakeSynthesizer:
    def __init__(
        self,
        *,
        model_id: str = "gemini-4-neon",
        provider: str = PROVIDER_VERTEX_GEMINI,
        answer: str = "Synthesized answer grounded in retrieved context.",
        prompt_tokens: int = 500,
        output_tokens: int = 120,
        thinking_tokens: int = 0,
        error: Exception | None = None,
    ) -> None:
        self.spec = SynthesisModelSpec(id=model_id, provider=provider, label=model_id, location="global")
        self.answer = answer
        self.prompt_tokens = prompt_tokens
        self.output_tokens = output_tokens
        self.thinking_tokens = thinking_tokens
        self.error = error
        self.prompts: list[SynthesisPrompt] = []

    def request_summary(self, prompt: SynthesisPrompt, context_chunks: int) -> dict[str, Any]:
        return {"model": self.spec.id, "context_chunks": context_chunks, "prompt_len": len(prompt.combined)}

    def generate(self, prompt: SynthesisPrompt) -> SynthesisOutput:
        self.prompts.append(prompt)
        if self.error is not None:
            raise self.error
        return SynthesisOutput(
            answer=self.answer,
            prompt_tokens=self.prompt_tokens,
            output_tokens=self.output_tokens,
            thinking_tokens=self.thinking_tokens,
            response_id="resp-fake-1",
            stop_reason="STOP",
            attempts=1,
        )


class _FakeGenaiClient:
    def __init__(
        self,
        *,
        vector: list[float] | None = None,
        embed_tokens: int = 18,
        answer: str = "Grounded answer from Gemini.",
        prompt_tokens: int = 1000,
        output_tokens: int = 80,
        thinking_tokens: int = 20,
        grounding_chunks: int = 2,
        include_usage: bool = True,
        embed_error: Exception | None = None,
        generate_error: Exception | None = None,
    ) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        outer = self

        class _Models:
            def embed_content(self, **kwargs: Any) -> Any:
                outer.calls.append(("embed_content", kwargs))
                if embed_error is not None:
                    raise embed_error
                vals = vector if vector is not None else [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
                emb = SimpleNamespace(values=vals, statistics=SimpleNamespace(token_count=embed_tokens))
                return SimpleNamespace(embeddings=[emb])

            def generate_content(self, **kwargs: Any) -> Any:
                outer.calls.append(("generate_content", kwargs))
                if generate_error is not None:
                    raise generate_error
                meta = (
                    SimpleNamespace(
                        prompt_token_count=prompt_tokens,
                        candidates_token_count=output_tokens,
                        thoughts_token_count=thinking_tokens,
                    )
                    if include_usage
                    else None
                )
                gm = SimpleNamespace(grounding_chunks=[{"title": f"doc-{i}"} for i in range(grounding_chunks)])
                cand = SimpleNamespace(finish_reason="STOP", grounding_metadata=gm)
                return SimpleNamespace(text=answer, usage_metadata=meta, candidates=[cand], response_id="resp-genai-1")

        self.models = _Models()


class _FakeRestClient:
    def __init__(
        self,
        response: dict[str, Any] | None = None,
        *,
        attempts: int = 1,
        error: Exception | None = None,
        corpora: list[dict[str, Any]] | None = None,
        files: list[dict[str, Any]] | None = None,
    ) -> None:
        self.response = response or {}
        self.attempts = attempts
        self.error = error
        self.corpora = corpora or []
        self.files = files or []
        self.calls: list[tuple[str, str, dict[str, Any]]] = []

    def request(self, method: str, path: str, **kwargs: Any) -> tuple[dict[str, Any], int]:
        self.calls.append((method, path, kwargs))
        if self.error is not None:
            raise self.error
        return self.response, self.attempts

    def list_corpora(self, corpora_path: str) -> list[dict[str, Any]]:
        self.calls.append(("LIST_CORPORA", corpora_path, {}))
        return list(self.corpora)

    def list_files(self, corpus_path: str) -> list[dict[str, Any]]:
        self.calls.append(("LIST_FILES", corpus_path, {}))
        return list(self.files)


class _FakeRankingClient:
    def __init__(
        self,
        scores: list[tuple[str, float]] | None = None,
        *,
        duration_ms: int = 12,
        attempts: int = 1,
        error: Exception | None = None,
    ) -> None:
        self.scores = tuple(scores or ())
        self.duration_ms = duration_ms
        self.attempts = attempts
        self.error = error
        self.calls: list[tuple[str, list[Any], int | None]] = []

    def rank(self, query: str, records: list[Any], top_n: int | None = None) -> Any:
        self.calls.append((query, list(records), top_n))
        if self.error is not None:
            raise self.error
        return SimpleNamespace(scores=self.scores, duration_ms=self.duration_ms, attempts=self.attempts)


def _restricted_ctx(groups: tuple[str, ...] = ("group-public",)) -> CallerAccessContext:
    return CallerAccessContext(
        persona_id="viewer",
        label="Restricted Viewer",
        effective_groups=groups,
        caller_ceiling_groups=("group-public", "group-finance"),
        is_restricted=True,
    )


def _unrestricted_ctx() -> CallerAccessContext:
    return CallerAccessContext(
        persona_id="all_access",
        label="All Access",
        effective_groups=("group-public", "group-finance"),
        caller_ceiling_groups=("group-public", "group-finance"),
        is_restricted=False,
    )


def _emitter(engine: str) -> RecordingStageEmitter:
    return RecordingStageEmitter(run_id="run-test-1", engine=engine)


def _vais_doc(
    *,
    uri: str = f"gs://{_CORPUS_BUCKET}/docs/handbook.pdf",
    doc_id: str = "doc-001",
    page: int = 3,
    content: str = "Retention policy requires 90 days of audit logs.",
    summary_text: str | None = None,
    with_citation_metadata: bool = True,
    struct_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    doc_entry: dict[str, Any] = {
        "id": doc_id,
        "derivedStructData": {
            "link": uri,
            "title": "Handbook",
            "extractive_segments": [{"content": content, "pageNumber": str(page), "relevanceScore": 0.875}],
            "snippets": [{"snippet": "Retention policy requires 90 days."}],
        },
    }
    if struct_data is not None:
        doc_entry["structData"] = struct_data
    payload: dict[str, Any] = {
        "results": [{"id": doc_id, "document": doc_entry}],
        "totalSize": 1,
        "attributionToken": "attr-tok-1",
    }
    if summary_text is not None:
        meta: dict[str, Any] = {}
        if with_citation_metadata:
            meta = {
                "citationMetadata": {"citations": [{"sources": [{"referenceIndex": 0}]}]},
                "references": [
                    {
                        "title": "Handbook",
                        "document": f"projects/{_SYNTHETIC_NUM}/locations/global/documents/{doc_id}",
                        "uri": uri,
                    }
                ],
            }
        payload["summary"] = {"summaryText": summary_text, "summaryWithMetadata": meta}
    return payload


def _rag_doc(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {"contexts": {"contexts": items}}


def _vvs2_doc() -> dict[str, Any]:
    return {
        "results": [
            {
                "results": [
                    {
                        "distance": 0.0312,
                        "searchResultMetadata": {
                            "rrfRankerResult": {"rank": 1, "score": 0.0312},
                            "searchDistances": [
                                {"rank": 1, "distance": 0.14},
                                {"searchIndex": 1, "rank": 2, "distance": 6.5},
                            ],
                        },
                        "dataObject": {
                            "dataObjectId": "chk-aaaaaaaaaaaaaaaaaaaaaaaa",
                            "data": {
                                "chunk_id": "chk_01",
                                "doc_name": "guide.pdf",
                                "solicitation_id": "scope_01",
                                "section_id": "1.2",
                                "content": "Backup retention is 30 days by default.",
                                "element_type": "narrative_text",
                                "page_number": 2,
                                "amendment_number": 0,
                                "bbox_json": json.dumps({"page": 2, "x0": 0.1, "y0": 0.2, "x1": 0.8, "y1": 0.4}),
                            },
                        },
                    },
                    {
                        "distance": 0.025,
                        "dataObject": {
                            "dataObjectId": "chk-bbbbbbbbbbbbbbbbbbbbbbbb",
                            "data": {
                                "chunk_id": "chk_02",
                                "doc_name": "addendum.pdf",
                                "solicitation_id": "scope_01",
                                "section_id": "1.2",
                                "content": "Addendum increases backup retention to 90 days.",
                                "element_type": "table",
                                "page_number": 5,
                                "amendment_number": 1,
                            },
                        },
                    },
                ]
            }
        ]
    }


# ---------------------------------------------------------------------------
# Vertex AI Search tests
# ---------------------------------------------------------------------------


def test_vais_acl_filter_and_body_validation() -> None:
    assert vertex_search.build_vais_acl_filter(None) is None
    assert vertex_search.build_vais_acl_filter(()) is None
    assert (
        vertex_search.build_vais_acl_filter(["eng", "sec", "eng"], workspace_id="ws_1")
        == 'workspace_id: ANY("ws_1") AND allowed_groups: ANY("eng", "sec")'
    )
    assert (
        vertex_search.build_vais_acl_filter(["eng"], allowed_groups={"eng", "sec"})
        == 'allowed_groups: ANY("eng")'
    )
    with pytest.raises(AclValidationError):
        vertex_search.build_vais_acl_filter(["admin"], allowed_groups={"eng"})
    with pytest.raises(AclValidationError):
        vertex_search.build_vais_acl_filter(['bad" OR true'])
    with pytest.raises(AclValidationError):
        vertex_search.build_vais_acl_filter("eng")
    with pytest.raises(ValueError):
        vertex_search.build_vais_acl_filter(None, workspace_id='ws"bad')

    body = vertex_search.build_search_body(
        "retention policy",
        page_size=5,
        max_segments=2,
        summary_result_count=3,
        summary_model_version="stable",
        filter_expr='allowed_groups: ANY("eng")',
    )
    assert body["pageSize"] == 5
    assert body["filter"] == 'allowed_groups: ANY("eng")'
    assert body["contentSearchSpec"]["summarySpec"]["summaryResultCount"] == 3

    no_sum = vertex_search.build_search_body("retention policy", page_size=4, max_segments=1, summary_result_count=None)
    assert "summarySpec" not in no_sum["contentSearchSpec"]

    with pytest.raises(ValueError):
        vertex_search.build_search_body("   ")
    with pytest.raises(ValueError):
        vertex_search.build_search_body("q", page_size=21)
    with pytest.raises(ValueError):
        vertex_search.build_search_body("q", page_size=3, summary_result_count=4)
    with pytest.raises(ValueError):
        vertex_search.build_search_body("q", filter_expr="  ")


def test_vais_parse_response_and_strict_errors() -> None:
    outcome = vertex_search.parse_search_response(
        _vais_doc(summary_text="Logs are kept 90 days [1]."),
        summary_requested=True,
    )
    assert outcome.summary is not None
    assert outcome.summary.cited_ranks == (1,)
    # Project number stripped from reference document path
    assert outcome.summary.references[0]["document_id"] == "doc-001"
    assert _SYNTHETIC_NUM not in json.dumps(outcome.summary.references[0])

    # Fallback to [n] text markers when citationMetadata is absent
    marker_outcome = vertex_search.parse_search_response(
        _vais_doc(summary_text="Kept 90 days [1].", with_citation_metadata=False),
        summary_requested=True,
    )
    assert marker_outcome.summary is not None
    assert marker_outcome.summary.cited_ranks == (1,)

    # Redaction longest-first
    redacted = vertex_search.redact_vais_uri(
        "gs://bucket-uploads/a.pdf",
        corpus_bucket="bucket",
        upload_bucket="bucket-uploads",
    )
    assert redacted == "gs://${UPLOAD_BUCKET}/a.pdf"

    # Strict failures
    with pytest.raises(vertex_search.VaisResponseError):
        vertex_search.parse_search_response({"results": []}, summary_requested=False)
    with pytest.raises(vertex_search.VaisResponseError):
        vertex_search.parse_search_response(
            {"results": [{"document": {"id": "d1", "derivedStructData": {"link": "gs://b/a.pdf"}}}]},
            summary_requested=False,
        )
    with pytest.raises(vertex_search.VaisResponseError):
        vertex_search.parse_search_response(
            {
                "results": [
                    {
                        "document": {
                            "id": "d1",
                            "derivedStructData": {
                                "link": "gs://b/a.pdf",
                                "extractive_segments": [{"content": "hi", "pageNumber": "not-a-num"}],
                            },
                        }
                    }
                ]
            },
            summary_requested=False,
        )
    skipped = _vais_doc()
    skipped["summary"] = {"summaryText": "", "summarySkippedReasons": ["ADVERSARIAL_QUERY_IGNORED"]}
    with pytest.raises(vertex_search.VaisResponseError, match="ADVERSARIAL_QUERY_IGNORED"):
        vertex_search.parse_search_response(skipped, summary_requested=True)


async def test_vais_engine_summary_mode_cost_and_redaction() -> None:
    cfg = vertex_search.VertexAISearchConfig(
        project_id=_PROJECT,
        search=VertexSearchConfig(data_store_id="ds-main", engine_id="eng-main", page_size=5, summary_result_count=3),
        corpus_bucket=_CORPUS_BUCKET,
        use_summary=True,
    )
    client = _FakeRestClient(_vais_doc(summary_text="Retention is 90 days [1]."))
    engine = vertex_search.VertexAISearchEngine(cfg, client=client)
    assert engine.summary_mode is True

    emitter = _emitter("managed_vertex")
    result = await engine.run_query("What is the retention policy?", emitter=emitter)

    assert result.answer == "Retention is 90 days [1]."
    assert result.usage.model == "vertex-ai-search-summary"
    assert result.usage.prompt_tokens == 0
    assert result.cost_usd == vais_query_cost_usd(searches=1, summary_queries=1)
    assert result.flags.layout_source == "vertex_ai_search"
    assert [r.stage for r in result.stage_log] == ["query_prep", "retrieve", "synthesize"]
    assert len(result.citations) == 1
    assert result.citations[0].doc_name == "handbook.pdf"
    assert result.citations[0].page_number == 3
    assert "summarySpec" in client.calls[0][2]["body"]["contentSearchSpec"]

    dumped = json.dumps([r.to_dict() for r in result.stage_log])
    assert _PROJECT not in dumped
    assert _CORPUS_BUCKET not in dumped
    assert _SYNTHETIC_NUM not in dumped


async def test_vais_engine_external_synthesizer_and_custom_pricing() -> None:
    cfg = vertex_search.VertexAISearchConfig(
        project_id=_PROJECT,
        search=VertexSearchConfig(data_store_id="ds-main", engine_id="eng-main"),
    )
    client = _FakeRestClient(_vais_doc())
    synth = _FakeSynthesizer(
        model_id="claude-sonnet-4-6",
        provider=PROVIDER_ANTHROPIC_VERTEX,
        answer="Per handbook.pdf p.3, retention is 90 days.",
        prompt_tokens=1_000,
        output_tokens=200,
    )
    registry_prices = PriceRegistry()
    registry_prices.register(
        "claude-sonnet-4-6",
        ModelPrice(model="claude-sonnet-4-6", input_usd_per_1m=10.0, output_usd_per_1m=50.0),
    )
    engine = vertex_search.VertexAISearchEngine(
        cfg,
        client=client,
        synthesizer=synth,
        pricing=registry_prices,
        query_prep=lambda q: f"{q} (expanded)",
    )
    assert engine.summary_mode is False

    result = await engine.run_query("Retention policy?", emitter=_emitter("managed_vertex"))
    assert "summarySpec" not in client.calls[0][2]["body"]["contentSearchSpec"]
    assert client.calls[0][2]["body"]["query"] == "Retention policy? (expanded)"
    expected_cost = round(
        registry_prices.vais_query_cost_usd(searches=1, summary_queries=0)
        + registry_prices.cost_from_usage(result.usage, "claude-sonnet-4-6"),
        8,
    )
    assert result.cost_usd == expected_cost
    assert len(synth.prompts) == 1


async def test_vais_engine_acl_filter_and_restricted_zero_refusal() -> None:
    cfg = vertex_search.VertexAISearchConfig(
        project_id=_PROJECT,
        search=VertexSearchConfig(data_store_id="ds-main", engine_id="eng-main"),
        allowed_acl_groups=("group-public", "group-finance"),
        use_summary=True,
    )
    # Restricted with 1 hit -> sends filter
    ok_client = _FakeRestClient(_vais_doc(summary_text="Public retention is 90 days [1]."))
    ok_engine = vertex_search.VertexAISearchEngine(cfg, client=ok_client)
    res_ok = await ok_engine.run_query("Retention?", emitter=_emitter("managed_vertex"), caller_access=_restricted_ctx())
    assert ok_client.calls[0][2]["body"]["filter"] == 'allowed_groups: ANY("group-public")'
    retrieve_rec = next(r for r in res_ok.stage_log if r.stage == "retrieve")
    assert retrieve_rec.payload["acl_restricted"] is True
    assert retrieve_rec.payload["acl_access_denied"] is False

    # Restricted with 0 hits -> deterministic refusal, no VaisResponseError
    empty_client = _FakeRestClient({"results": [], "totalSize": 0})
    empty_engine = vertex_search.VertexAISearchEngine(cfg, client=empty_client)
    res_denied = await empty_engine.run_query(
        "Secret budget?", emitter=_emitter("managed_vertex"), caller_access=_restricted_ctx()
    )
    assert "Access restricted under row-level security" in res_denied.answer
    assert res_denied.citations == []
    assert res_denied.retrieved_chunks == []
    assert res_denied.cost_usd == vais_query_cost_usd(searches=1, summary_queries=1)
    synth_rec = next(r for r in res_denied.stage_log if r.stage == "synthesize")
    assert synth_rec.payload["acl_access_denied"] is True


async def test_vais_engine_upload_scope_isolation_and_error_redaction() -> None:
    cfg = vertex_search.VertexAISearchConfig(
        project_id=_PROJECT,
        search=VertexSearchConfig(data_store_id="ds-main", engine_id="eng-main"),
        uploads=VertexSearchConfig(data_store_id="ds-upl", engine_id="eng-upl", location="us"),
        corpus_bucket=_CORPUS_BUCKET,
        upload_bucket=_UPLOAD_BUCKET,
        use_summary=True,
        require_upload_scope=True,
    )
    upl_uri = f"gs://{_UPLOAD_BUCKET}/uploads/{_WS}/f_abcdef012345-spec.pdf"
    ok_client = _FakeRestClient(_vais_doc(uri=upl_uri, summary_text="Uploaded spec [1]."))
    engine = vertex_search.VertexAISearchEngine(cfg, client=ok_client)
    res = await engine.run_query("Spec?", solicitation_filter=_WS, emitter=_emitter("managed_vertex"))
    assert "engines/eng-upl/servingConfigs/default_search:search" in ok_client.calls[0][1]
    assert ok_client.calls[0][2]["body"]["filter"] == f'workspace_id: ANY("{_WS}")'
    assert res.citations[0].doc_name == "spec.pdf"

    # Cross-workspace hit fails loud
    leaked_uri = f"gs://{_UPLOAD_BUCKET}/uploads/upl_ffffffffffff/f_abcdef012345-other.pdf"
    bad_engine = vertex_search.VertexAISearchEngine(
        cfg, client=_FakeRestClient(_vais_doc(uri=leaked_uri, summary_text="Leak [1]."))
    )
    with pytest.raises(vertex_search.VaisResponseError, match="outside workspace"):
        await bad_engine.run_query("Leak?", solicitation_filter=_WS, emitter=_emitter("managed_vertex"))

    # require_upload_scope rejects non-upload scope
    with pytest.raises(ValueError, match="require_upload_scope"):
        await engine.run_query("Q?", solicitation_filter="scope_01", emitter=_emitter("managed_vertex"))

    # Malformed upl_ scope rejected
    with pytest.raises(ValueError, match="upload workspace id"):
        await engine.run_query("Q?", solicitation_filter="upl_bad", emitter=_emitter("managed_vertex"))

    # Error redaction
    err_emitter = _emitter("managed_vertex")
    err_engine = vertex_search.VertexAISearchEngine(
        cfg,
        client=_FakeRestClient(
            error=RuntimeError(f"boom on {_PROJECT} projects/{_SYNTHETIC_NUM} gs://{_CORPUS_BUCKET}/x")
        ),
    )
    with pytest.raises(RuntimeError) as exc_info:
        await err_engine.run_query("Fail?", emitter=err_emitter)
    msg = str(exc_info.value)
    assert _PROJECT not in msg and _SYNTHETIC_NUM not in msg and _CORPUS_BUCKET not in msg
    assert "${GCP_PROJECT_ID}" in msg and "projects/${GCP_PROJECT_NUMBER}" in msg
    failed_rec = next(r for r in err_emitter.records if r.stage == "retrieve" and r.status == "failed")
    assert _PROJECT not in (failed_rec.error or "") and _SYNTHETIC_NUM not in (failed_rec.error or "")

    # Unconfigured datastore/engine fails loud
    unconf = vertex_search.VertexAISearchEngine(vertex_search.VertexAISearchConfig(project_id=_PROJECT))
    with pytest.raises(RuntimeError, match="data_store_id"):
        await unconf.run_query("Q?", emitter=_emitter("managed_vertex"))


# ---------------------------------------------------------------------------
# Vertex AI RAG Engine tests
# ---------------------------------------------------------------------------


def test_rag_engine_parse_cosine_distance_and_validation() -> None:
    doc = _rag_doc(
        [
            {
                "sourceUri": f"gs://{_CORPUS_BUCKET}/a/doc1.pdf",
                "text": "Closest chunk",
                "score": 0.12345,
                "distance": None,
                "chunk": {"chunkId": "c1", "fileId": "f1", "pageSpan": {"firstPage": 4, "lastPage": 5}},
            },
            {
                "sourceUri": f"gs://{_CORPUS_BUCKET}/a/doc2.pdf",
                "text": "Exact match chunk",
                "score": 0.0,
                "distance": None,
                "chunk": {"chunkId": "c2", "fileId": "f2"},
            },
            {
                "sourceDisplayName": "doc3.pdf",
                "text": "Fallback distance chunk",
                "score": None,
                "distance": 0.456,
                "chunk": {},
            },
            {
                "sourceDisplayName": "doc4.pdf",
                "text": "Null distance chunk",
                "score": None,
                "distance": None,
            },
        ]
    )
    hits = rag_engine.parse_retrieve_response(doc)
    # Preserves API returned rank order (NOT re-sorted descending by cosine distance)
    assert [h.doc_name for h in hits] == ["doc1.pdf", "doc2.pdf", "doc3.pdf", "doc4.pdf"]
    assert hits[0].score == 0.1235 and hits[0].distance == 0.1235
    assert hits[0].page_number == 4 and hits[0].last_page == 5 and hits[0].page_source == "chunk.pageSpan"
    assert hits[1].score == 0.0 and hits[1].distance == 0.0 and hits[1].page_source == "document_default_page_1"
    assert hits[2].score == 0.456 and hits[2].distance == 0.456
    assert hits[3].score == 0.0 and hits[3].distance is None

    body = rag_engine.build_retrieve_body(
        "query",
        corpus_path=f"projects/{_PROJECT}/locations/us-central1/ragCorpora/{_CORPUS_ID}",
        top_k=8,
        rag_file_ids=("rf1", "rf2"),
        vector_distance_threshold=0.5,
    )
    assert body["vertexRagStore"]["ragResources"][0]["ragFileIds"] == ["rf1", "rf2"]
    assert body["query"]["ragRetrievalConfig"]["filter"] == {"vectorDistanceThreshold": 0.5}

    with pytest.raises(rag_engine.RagEngineResponseError):
        rag_engine.parse_retrieve_response(_rag_doc([]))
    with pytest.raises(rag_engine.RagEngineResponseError):
        rag_engine.parse_retrieve_response(_rag_doc([{"sourceDisplayName": "x.pdf", "text": "  "}]))
    with pytest.raises(rag_engine.RagEngineResponseError):
        rag_engine.parse_retrieve_response(_rag_doc([{"text": "orphan"}]))
    with pytest.raises(ValueError):
        rag_engine.VertexRagEngineConfig(project_id=_PROJECT, vector_distance_threshold=2.5)


async def test_rag_engine_fail_closed_on_restricted_acl() -> None:
    cfg = rag_engine.VertexRagEngineConfig(
        project_id=_PROJECT,
        rag=RagEngineConfig(corpus_id=_CORPUS_ID),
        use_grounded_mode=True,
    )
    client = _FakeRestClient()
    genai = _FakeGenaiClient()
    engine = rag_engine.VertexRagEngine(cfg, client=client, genai_client=genai)
    emitter = _emitter("rag_engine")

    with pytest.raises(AclEnforcementUnsupportedError, match="RagCorpus boundary"):
        await engine.run_query("Confidential?", emitter=emitter, caller_access=_restricted_ctx())

    assert client.calls == []
    assert genai.calls == []
    failed = [r for r in emitter.records if r.stage == "retrieve" and r.status == "failed"]
    assert len(failed) == 1 and failed[0].error_type == "AclEnforcementUnsupportedError"


async def test_rag_engine_external_synth_and_grounded_mode() -> None:
    uri = f"gs://{_CORPUS_BUCKET}/docs/solicitation_02_ops/policy.pdf"
    sample = _rag_doc(
        [
            {
                "sourceUri": uri,
                "text": "SLA uptime target is 99.95%.",
                "score": 0.142,
                "distance": None,
                "chunk": {"chunkId": "c1", "fileId": "f1", "pageSpan": {"firstPage": 2, "lastPage": 2}},
            }
        ]
    )
    cfg = rag_engine.VertexRagEngineConfig(
        project_id=_PROJECT,
        rag=RagEngineConfig(corpus_id=_CORPUS_ID, top_k=6),
        corpus_bucket=_CORPUS_BUCKET,
    )

    # External synth (with GeminiSynthesizer wrapping fake genai_client to confirm thinking_level preserved)
    fake_genai = _FakeGenaiClient(answer="Uptime target is 99.95%.", prompt_tokens=400, output_tokens=50)
    gemini_synth = GeminiSynthesizer(
        model="gemini-4-neon", project_id=_PROJECT, thinking_level="LOW", genai_client=fake_genai
    )
    ext_client = _FakeRestClient(sample)
    ext_engine = rag_engine.VertexRagEngine(cfg, client=ext_client, synthesizer=gemini_synth)
    ext_res = await ext_engine.run_query("SLA target?", emitter=_emitter("rag_engine"), caller_access=_unrestricted_ctx())
    assert ext_res.answer == "Uptime target is 99.95%."
    assert ext_res.cost_usd == cost_from_usage(ext_res.usage, "gemini-4-neon")
    assert ext_res.citations[0].doc_name == "policy.pdf" and ext_res.citations[0].page_number == 2
    ret_rec = next(r for r in ext_res.stage_log if r.stage == "retrieve")
    assert ret_rec.payload["score_semantics"] == rag_engine.SCORE_SEMANTICS
    syn_rec = next(r for r in ext_res.stage_log if r.stage == "synthesize")
    assert syn_rec.payload["thinking_level"] == "LOW"
    dumped = json.dumps([r.to_dict() for r in ext_res.stage_log])
    assert _PROJECT not in dumped and _CORPUS_ID not in dumped and _CORPUS_BUCKET not in dumped

    # Grounded VertexRagStore mode
    grounded_cfg = rag_engine.VertexRagEngineConfig(
        project_id=_PROJECT,
        rag=RagEngineConfig(corpus_id=_CORPUS_ID, top_k=5),
        grounded_base_model="gemini-4-neon",
        use_grounded_mode=True,
    )
    g_genai = _FakeGenaiClient(
        answer="Grounded: 99.95% SLA.",
        prompt_tokens=1200,
        output_tokens=60,
        thinking_tokens=40,
        grounding_chunks=3,
    )
    g_engine = rag_engine.VertexRagEngine(grounded_cfg, client=_FakeRestClient(sample), genai_client=g_genai)
    assert g_engine.grounded_mode is True
    g_res = await g_engine.run_query("SLA target?", emitter=_emitter("rag_engine"))
    assert g_res.answer == "Grounded: 99.95% SLA."
    assert g_res.usage.model == "vertex-rag-engine-grounded"
    assert g_res.usage.thinking_tokens == 40
    assert g_res.cost_usd == cost_from_usage(g_res.usage, "gemini-4-neon")
    assert g_genai.calls[0][0] == "generate_content"
    sent_cfg = g_genai.calls[0][1]["config"]
    cfg_dict = sent_cfg.model_dump(exclude_none=True) if hasattr(sent_cfg, "model_dump") else sent_cfg
    assert cfg_dict["tools"][0]["retrieval"]["vertex_rag_store"]["rag_resources"][0]["rag_corpus"].endswith(
        f"/ragCorpora/{_CORPUS_ID}"
    )

    # Empty answer / missing usage fail loud
    with pytest.raises(ValueError, match="empty answer"):
        bad_g = rag_engine.VertexRagEngine(
            grounded_cfg, client=_FakeRestClient(sample), genai_client=_FakeGenaiClient(answer="   ")
        )
        await bad_g.run_query("SLA?", emitter=_emitter("rag_engine"))
    with pytest.raises(ValueError, match="usage_metadata"):
        bad_u = rag_engine.VertexRagEngine(
            grounded_cfg, client=_FakeRestClient(sample), genai_client=_FakeGenaiClient(include_usage=False)
        )
        await bad_u.run_query("SLA?", emitter=_emitter("rag_engine"))


async def test_rag_engine_scopes_and_error_redaction() -> None:
    cfg = rag_engine.VertexRagEngineConfig(
        project_id=_PROJECT,
        rag=RagEngineConfig(corpus_id=_CORPUS_ID),
        upload_bucket=_UPLOAD_BUCKET,
        upload_corpus_prefix="ws-corpus-",
    )
    upl_uri = f"gs://{_UPLOAD_BUCKET}/uploads/{_WS}/f_abcdef012345-notes.pdf"
    upl_client = _FakeRestClient(
        _rag_doc([{"sourceUri": upl_uri, "text": "Upload note.", "score": 0.2, "distance": None}]),
        corpora=[
            {"name": f"projects/{_SYNTHETIC_NUM_ALT}/locations/us-central1/ragCorpora/{_UPL_CORPUS_ID}", "displayName": f"ws-corpus-{_WS}"},
        ],
    )
    engine = rag_engine.VertexRagEngine(cfg, client=upl_client, synthesizer=_FakeSynthesizer())
    res = await engine.run_query("Notes?", solicitation_filter=_WS, emitter=_emitter("rag_engine"))
    assert res.citations[0].doc_name == "notes.pdf"
    assert _UPL_CORPUS_ID not in json.dumps([r.to_dict() for r in res.stage_log])

    # Generic scope resolves ragFileIds via list_files
    scope_client = _FakeRestClient(
        _rag_doc([{"sourceUri": f"gs://{_CORPUS_BUCKET}/team_alpha/doc.pdf", "text": "Alpha.", "score": 0.1}]),
        files=[
            {"name": f"projects/{_SYNTHETIC_NUM_ALT}/locations/us-central1/ragCorpora/{_CORPUS_ID}/ragFiles/rf_a", "gcsSource": {"uris": [f"gs://{_CORPUS_BUCKET}/team_alpha/doc.pdf"]}},
            {"name": f"projects/{_SYNTHETIC_NUM_ALT}/locations/us-central1/ragCorpora/{_CORPUS_ID}/ragFiles/rf_b", "gcsSource": {"uris": [f"gs://{_CORPUS_BUCKET}/team_beta/doc.pdf"]}},
        ],
    )
    scope_engine = rag_engine.VertexRagEngine(cfg, client=scope_client, synthesizer=_FakeSynthesizer())
    await scope_engine.run_query("Alpha?", solicitation_filter="team_alpha", emitter=_emitter("rag_engine"))
    post_call = next(c for c in scope_client.calls if c[0] == "POST")
    assert post_call[2]["body"]["vertexRagStore"]["ragResources"][0]["ragFileIds"] == ["rf_a"]

    # Error redaction
    err_emitter = _emitter("rag_engine")
    err_engine = rag_engine.VertexRagEngine(
        cfg,
        client=_FakeRestClient(error=RuntimeError(f"err {_PROJECT} projects/{_SYNTHETIC_NUM_ALT} {_CORPUS_ID}")),
        synthesizer=_FakeSynthesizer(),
    )
    with pytest.raises(RuntimeError) as exc_info:
        await err_engine.run_query("Fail?", emitter=err_emitter)
    assert _PROJECT not in str(exc_info.value) and _SYNTHETIC_NUM_ALT not in str(exc_info.value)
    assert _CORPUS_ID not in str(exc_info.value)


# ---------------------------------------------------------------------------
# Vector Search 2.0 tests
# ---------------------------------------------------------------------------


def test_vvs2_parse_and_batch_search_body_invariants() -> None:
    cands = vvs2.parse_batch_search_candidates(_vvs2_doc())
    assert len(cands) == 2
    assert cands[0].vector_rank == 1 and cands[0].lexical_rank == 2
    assert cands[0].vector_distance == 0.14 and cands[0].lexical_score == 6.5
    assert cands[0].chunk.bbox_source == "pdf_text_layer"
    assert cands[1].chunk.bbox_source == "page"
    assert cands[1].chunk.doc_type == "DOCUMENT"

    # Malformed rows fail loud
    with pytest.raises(ValueError, match="dataObject"):
        vvs2.parse_batch_search_candidates({"results": [{}]})
    with pytest.raises(ValueError, match="outputFields"):
        vvs2.parse_batch_search_candidates({"results": [{"dataObject": {}}]})
    with pytest.raises(ValueError, match="bbox_json"):
        vvs2.parse_batch_search_candidates(
            {"results": [{"dataObject": {"data": {"chunk_id": "c1", "content": "hi", "bbox_json": "{bad"}}}]}
        )

    # Hybrid body preserves outputFields on BOTH legs + combine
    hybrid = vvs2.build_batch_search_body(
        query_vector=[0.1, 0.2],
        query_text="backup retention policy",
        top_k=10,
        caller_groups=("group-public",),
        index_name=f"projects/{_PROJECT}/locations/us-central1/collections/col-1/indexes/dense-scann",
    )
    assert len(hybrid["searches"]) == 2
    for leg in hybrid["searches"]:
        assert leg["vectorSearch"]["outputFields"] == {"dataFields": ["*"]}
        assert leg["vectorSearch"]["filter"] == {"allowed_groups": {"$in": ["group-public"]}}
    assert hybrid["combine"]["ranker"]["rrf"]["weights"] == [1.0, 1.0]
    assert hybrid["combine"]["outputFields"] == {"dataFields": ["*"]}

    # Dense-only body has 1 leg, outputFields, no combine
    dense = vvs2.build_batch_search_body(
        query_vector=[0.1, 0.2],
        query_text="backup retention policy",
        top_k=10,
        dense_only=True,
    )
    assert len(dense["searches"]) == 1
    assert dense["searches"][0]["vectorSearch"]["outputFields"] == {"dataFields": ["*"]}
    assert "combine" not in dense


async def test_vvs2_engine_hybrid_rerank_dense_only_and_no_rerank() -> None:
    cfg = vvs2.VectorSearchV2EngineConfig(
        project_id=_PROJECT,
        vvs2=Vvs2Config(collection_id="col-main", index_id="dense-scann", top_k=10),
        ranking=RankingConfig(top_n=2, candidate_k=20),
    )
    client = _FakeRestClient(_vvs2_doc())
    genai = _FakeGenaiClient(embed_tokens=20)
    ranker = _FakeRankingClient([("chk_02", 0.95), ("chk_01", 0.42)])
    synth = _FakeSynthesizer(answer="Addendum sets retention to 90 days.", prompt_tokens=600, output_tokens=80)
    engine = vvs2.VectorSearchV2Engine(
        cfg,
        client=client,
        genai_client=genai,
        ranking_client=ranker,
        synthesizer=synth,
        embed_config_factory=lambda task_type: {"task_type": task_type},
    )
    emitter = _emitter("vertex_vector_v2")
    res = await engine.run_query(
        "What is backup retention?",
        solicitation_filter="scope_01",
        emitter=emitter,
        caller_access=_restricted_ctx(),
    )

    assert [c.chunk_id for c in res.retrieved_chunks] == ["chk_02", "chk_01"]
    assert res.flags.reranker_used is True
    assert res.flags.layout_source == "vertex_vector_v2"
    assert [r.stage for r in res.stage_log] == ["query_prep", "embed_query", "retrieve", "rerank", "synthesize"]
    expected_cost = round(
        cost_from_usage(res.usage, "gemini-4-neon") + rank_cost_usd(rank_billed_counts(2)),
        8,
    )
    assert res.cost_usd == expected_cost
    sent_body = client.calls[0][2]["json_body"]
    assert len(sent_body["searches"]) == 2
    for leg in sent_body["searches"]:
        assert leg["vectorSearch"]["outputFields"] == {"dataFields": ["*"]}
        assert {"allowed_groups": {"$in": ["group-public"]}} in leg["vectorSearch"]["filter"]["$and"]

    # Dense-only + rerank disabled
    dense_cfg = vvs2.VectorSearchV2EngineConfig(
        project_id=_PROJECT,
        vvs2=Vvs2Config(collection_id="col-main", top_k=10),
        ranking=None,
        dense_only=True,
        top_n=1,
    )
    dense_client = _FakeRestClient(_vvs2_doc())
    dense_ranker = _FakeRankingClient()
    dense_engine = vvs2.VectorSearchV2Engine(
        dense_cfg,
        client=dense_client,
        genai_client=genai,
        ranking_client=dense_ranker,
        synthesizer=synth,
        embed_config_factory=lambda task_type: {"task_type": task_type},
    )
    d_res = await dense_engine.run_query("backup retention", emitter=_emitter("vertex_vector_v2"))
    assert len(dense_client.calls[0][2]["json_body"]["searches"]) == 1
    assert dense_ranker.calls == []
    assert d_res.flags.reranker_used is False
    assert [c.chunk_id for c in d_res.retrieved_chunks] == ["chk_01"]
    rerank_rec = next(r for r in d_res.stage_log if r.stage == "rerank")
    assert rerank_rec.status == "skipped"


async def test_vvs2_engine_acl_refusal_and_error_redaction() -> None:
    cfg = vvs2.VectorSearchV2EngineConfig(
        project_id=_PROJECT,
        vvs2=Vvs2Config(collection_id="col-main", top_k=10),
        reject_upload_scope=True,
    )
    genai = _FakeGenaiClient(embed_tokens=15)
    ranker = _FakeRankingClient()
    synth = _FakeSynthesizer()
    engine = vvs2.VectorSearchV2Engine(
        cfg,
        client=_FakeRestClient({"results": [{"results": []}]}),
        genai_client=genai,
        ranking_client=ranker,
        synthesizer=synth,
        embed_config_factory=lambda t: {"task_type": t},
    )

    # Restricted 0 candidates -> skips rerank, returns ACL refusal, charges embedding only
    denied = await engine.run_query("Secret?", emitter=_emitter("vertex_vector_v2"), caller_access=_restricted_ctx())
    assert "Access restricted under row-level security" in denied.answer
    assert denied.flags.reranker_used is False
    assert ranker.calls == []
    assert synth.prompts == []
    assert any(r.stage == "rerank" and r.status == "skipped" for r in denied.stage_log)
    assert denied.cost_usd == cost_from_usage(denied.usage, "gemini-4-neon")

    # Unrestricted 0 candidates -> fails loud
    with pytest.raises(RuntimeError, match="0 candidates"):
        await engine.run_query("Missing?", emitter=_emitter("vertex_vector_v2"))

    # reject_upload_scope rejects upl_*
    with pytest.raises(ValueError, match="reject_upload_scope"):
        await engine.run_query("Q?", solicitation_filter=_WS, emitter=_emitter("vertex_vector_v2"))

    # Error redaction across retrieve, rerank, and embed
    for label, eng in (
        (
            "retrieve",
            vvs2.VectorSearchV2Engine(
                cfg,
                client=_FakeRestClient(error=RuntimeError(f"fail {_PROJECT} projects/{_SYNTHETIC_NUM}")),
                genai_client=genai,
                ranking_client=ranker,
                synthesizer=synth,
                embed_config_factory=lambda t: {"task_type": t},
            ),
        ),
        (
            "rerank",
            vvs2.VectorSearchV2Engine(
                cfg,
                client=_FakeRestClient(_vvs2_doc()),
                genai_client=genai,
                ranking_client=_FakeRankingClient(error=RuntimeError(f"fail {_PROJECT} projects/{_SYNTHETIC_NUM}")),
                synthesizer=synth,
                embed_config_factory=lambda t: {"task_type": t},
            ),
        ),
        (
            "embed_query",
            vvs2.VectorSearchV2Engine(
                cfg,
                client=_FakeRestClient(_vvs2_doc()),
                genai_client=_FakeGenaiClient(embed_error=RuntimeError(f"fail {_PROJECT} projects/{_SYNTHETIC_NUM}")),
                ranking_client=ranker,
                synthesizer=synth,
                embed_config_factory=lambda t: {"task_type": t},
            ),
        ),
    ):
        em = _emitter("vertex_vector_v2")
        with pytest.raises(RuntimeError) as exc_info:
            await eng.run_query("backup retention", emitter=em)
        assert _PROJECT not in str(exc_info.value), label
        assert _SYNTHETIC_NUM not in str(exc_info.value), label
        failed = next(r for r in em.records if r.stage == label and r.status == "failed")
        assert _PROJECT not in (failed.error or ""), label
        assert _SYNTHETIC_NUM not in (failed.error or ""), label


# ---------------------------------------------------------------------------
# Barrel, registry passthrough, zero-dep import, and lazy-import hint tests
# ---------------------------------------------------------------------------


def test_managed_barrel_exports_and_registry_passthrough() -> None:
    assert managed.__all__ == sorted(set(managed.__all__))
    for name in managed.__all__:
        assert getattr(managed, name) is not None
    assert issubclass(managed.VertexAISearchEngine, BaseRAGEngine)
    assert issubclass(managed.VertexRagEngine, BaseRAGEngine)
    assert issubclass(managed.VectorSearchV2Engine, BaseRAGEngine)

    from rag_composer.clients.registry import ClientRegistry

    reg = ClientRegistry(project_id=_PROJECT, token_provider=lambda: "tok-test")
    vais_client = vertex_search.build_search_client(
        vertex_search.VertexAISearchConfig(project_id=_PROJECT), registry=reg
    )
    rag_client = rag_engine.build_rag_client(
        rag_engine.VertexRagEngineConfig(project_id=_PROJECT), registry=reg
    )
    vvs2_client = vvs2.build_vvs2_client(
        vvs2.VectorSearchV2EngineConfig(project_id=_PROJECT), registry=reg
    )
    rank_client = vvs2.build_ranking_client(
        vvs2.VectorSearchV2EngineConfig(project_id=_PROJECT), registry=reg
    )
    assert vais_client._registry is reg
    assert rag_client._registry is reg
    assert vvs2_client._registry is reg
    assert rank_client._registry is reg
    reg.close()


def test_managed_zero_third_party_import_in_fresh_subprocess() -> None:
    python_bin = shutil.which("python3") or sys.executable
    env = {**os.environ, "PYTHONPATH": str(SRC_DIR)}
    script = (
        "import json, sys\n"
        "import rag_composer.engines.managed\n"
        "print(json.dumps(sorted(sys.modules.keys())))\n"
    )
    proc = subprocess.run([python_bin, "-c", script], env=env, capture_output=True, text=True, check=True, timeout=30)
    loaded = json.loads(proc.stdout.strip())
    forbidden = [
        mod
        for mod in loaded
        if any(mod == prefix or mod.startswith(f"{prefix}.") for prefix in _FORBIDDEN_THIRD_PARTY_PREFIXES)
    ]
    assert forbidden == [], f"Unexpected third-party modules loaded: {forbidden}"


@pytest.mark.parametrize(
    ("blocked", "expected_extra", "snippet"),
    [
        (
            "httpx",
            "rag-composer[gcp-rest]",
            "from rag_composer.engines.vertex_search import VertexAISearchConfig, build_search_client; "
            "build_search_client(VertexAISearchConfig(project_id='example-project'))",
        ),
        (
            "httpx",
            "rag-composer[gcp-rest]",
            "from rag_composer.engines.rag_engine import VertexRagEngineConfig, build_rag_client; "
            "build_rag_client(VertexRagEngineConfig(project_id='example-project'))",
        ),
        (
            "httpx",
            "rag-composer[gcp-rest]",
            "from rag_composer.engines.vvs2 import VectorSearchV2EngineConfig, build_vvs2_client; "
            "build_vvs2_client(VectorSearchV2EngineConfig(project_id='example-project'))",
        ),
        (
            "httpx",
            "rag-composer[gcp-rest]",
            "from rag_composer.engines.vvs2 import build_batch_search_body; "
            "build_batch_search_body(query_vector=[0.1], query_text='hi', top_k=5)",
        ),
        (
            "httpx",
            "rag-composer[gcp-rest]",
            "from rag_composer.engines.vvs2 import VectorSearchV2EngineConfig, build_ranking_client; "
            "build_ranking_client(VectorSearchV2EngineConfig(project_id='example-project'))",
        ),
        (
            "google.genai",
            "rag-composer[vertex]",
            "import asyncio\n"
            "from rag_composer.core.config import RagEngineConfig\n"
            "from rag_composer.core.telemetry import RecordingStageEmitter\n"
            "from rag_composer.engines.rag_engine import VertexRagEngine, VertexRagEngineConfig\n"
            "class C:\n"
            "    def request(self, *a, **k):\n"
            "        return {'contexts': {'contexts': [{'sourceDisplayName': 'a.pdf', 'text': 'hi', 'score': 0.1}]}}, 1\n"
            "eng = VertexRagEngine(VertexRagEngineConfig(project_id='example-project', rag=RagEngineConfig(corpus_id='c1'), use_grounded_mode=True), client=C())\n"
            "asyncio.run(eng.run_query('hi', emitter=RecordingStageEmitter(run_id='r', engine='rag_engine')))",
        ),
        (
            "google.genai",
            "rag-composer[vertex]",
            "import asyncio\n"
            "from rag_composer.core.config import Vvs2Config\n"
            "from rag_composer.core.telemetry import RecordingStageEmitter\n"
            "from rag_composer.engines.vvs2 import VectorSearchV2Engine, VectorSearchV2EngineConfig\n"
            "eng = VectorSearchV2Engine(VectorSearchV2EngineConfig(project_id='example-project', vvs2=Vvs2Config(collection_id='c1')))\n"
            "asyncio.run(eng.run_query('hi', emitter=RecordingStageEmitter(run_id='r', engine='vertex_vector_v2')))",
        ),
    ],
)
def test_lazy_import_hints_when_optional_extras_missing(
    blocked: str, expected_extra: str, snippet: str
) -> None:
    env = {**os.environ, "PYTHONPATH": str(SRC_DIR)}
    script = (
        "import sys\n"
        f"sys.modules[{blocked!r}] = None\n"
        "try:\n"
        + "\n".join(f"    {line}" for line in snippet.splitlines())
        + "\nexcept ModuleNotFoundError as exc:\n"
        f"    assert {expected_extra!r} in str(exc), str(exc)\n"
        "else:\n"
        "    raise AssertionError('Expected ModuleNotFoundError')\n"
    )
    subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=True, timeout=30)


def test_injected_vais_and_rag_engine_run_without_httpx_or_genai() -> None:
    env = {**os.environ, "PYTHONPATH": str(SRC_DIR)}
    script = (
        "import asyncio, sys\n"
        "sys.modules['httpx'] = None\n"
        "sys.modules['google'] = None\n"
        "sys.modules['google.genai'] = None\n"
        "from rag_composer.core.config import RagEngineConfig, VertexSearchConfig\n"
        "from rag_composer.core.telemetry import RecordingStageEmitter\n"
        "from rag_composer.engines.managed import (\n"
        "    VertexAISearchConfig, VertexAISearchEngine, VertexRagEngine, VertexRagEngineConfig\n"
        ")\n"
        "from rag_composer.engines.synthesis import SynthesisModelSpec, SynthesisOutput\n"
        "class V:\n"
        "    def request(self, *a, **k):\n"
        "        return {'results': [{'id': 'd1', 'document': {'id': 'd1', 'derivedStructData': {"
        "'link': 'gs://b/a.pdf', 'extractive_segments': [{'content': 'ok', 'pageNumber': '1'}]}}}]"
        ", 'totalSize': 1, 'summary': {'summaryText': 'ok [1]'}}, 1\n"
        "class R:\n"
        "    def request(self, *a, **k):\n"
        "        return {'contexts': {'contexts': [{'sourceDisplayName': 'a.pdf', 'text': 'ok', 'score': 0.1}]}}, 1\n"
        "class S:\n"
        "    spec = SynthesisModelSpec(id='gemini-4-neon')\n"
        "    def request_summary(self, p, n): return {'n': n}\n"
        "    def generate(self, p): return SynthesisOutput('ok', 10, 5, 0, 'id', 'STOP', 1)\n"
        "async def main():\n"
        "    ve = VertexAISearchEngine(VertexAISearchConfig(project_id='example-project', search=VertexSearchConfig(data_store_id='d', engine_id='e'), use_summary=True), client=V())\n"
        "    vr = await ve.run_query('hi', emitter=RecordingStageEmitter(run_id='r', engine='managed_vertex'))\n"
        "    assert vr.answer == 'ok [1]'\n"
        "    re_ = VertexRagEngine(VertexRagEngineConfig(project_id='example-project', rag=RagEngineConfig(corpus_id='c1')), client=R(), synthesizer=S())\n"
        "    rr = await re_.run_query('hi', emitter=RecordingStageEmitter(run_id='r', engine='rag_engine'))\n"
        "    assert rr.answer == 'ok'\n"
        "asyncio.run(main())\n"
    )
    subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=True, timeout=30)
