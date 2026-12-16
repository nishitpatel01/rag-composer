"""Offline unit tests for ``rag_composer.engines.composable``."""

from __future__ import annotations

import asyncio
import itertools
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any, Sequence
from unittest.mock import patch

import httpx
import pytest

from rag_composer.clients.model_armor import ModelArmorClient
from rag_composer.clients.ranking import RankingClient
from rag_composer.core.acl import (
    AclEnforcementUnsupportedError,
    ArchitectureAclCapability,
    CallerAccessContext,
    acl_refusal_answer,
)
from rag_composer.core.config import GcpConfig, ModelArmorConfig, ModelArmorConfigurationError, RankingConfig
from rag_composer.core.models import (
    AgentStep,
    BoundingBox,
    DocumentChunk,
    EngineFlags,
    EngineResult,
    TokenUsage,
)
from rag_composer.core.pipeline_spec import (
    CONTEXT_ORDERS,
    PipelineSpec,
    PipelineSpecError,
    QuerySlots,
    active_query_stages,
)
from rag_composer.core.pricing import (
    ModelPrice,
    PriceRegistry,
    cost_from_usage,
    model_armor_cost_usd,
    rank_billed_counts,
    rank_cost_usd,
)
from rag_composer.core.telemetry import RecordingStageEmitter
from rag_composer.engines.base import BaseRAGEngine
from rag_composer.engines.composable import (
    AGENTIC_REASONING_MODES,
    BUILTIN_CONTEXT_ORDERERS,
    AgenticRunnerFn,
    AsyncRetriever,
    ChunkGuardrailReport,
    ComposableEngineConfig,
    ComposableRAGEngine,
    ContextOrderer,
    GuardrailBackend,
    GuardrailVerdict,
    ModelArmorGuardrail,
    QueryTransformFn,
    QueryTransformResult,
    RankingClientReranker,
    RerankerBackend,
    RerankResult,
    RetrievalResult,
    RetrieverFn,
    RetrieverNotFoundError,
    RetrieverRegistry,
    format_authority_context_block,
    order_authority_amendment_first,
    order_by_score,
)
from rag_composer.engines.synthesis import (
    PROVIDER_ANTHROPIC_VERTEX,
    PROVIDER_VERTEX_GEMINI,
    SynthesisModelSpec,
    SynthesisOutput,
    SynthesisPrompt,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_IMPORTS: tuple[str, ...] = (
    "httpx",
    "httpcore",
    "h2",
    "google",
    "requests",
    "urllib3",
    "anyio",
    "pydantic",
    "psycopg",
    "pymupdf",
    "fitz",
    "rag_composer.clients",
    "rag_composer.engines.bigquery",
    "rag_composer.engines.postgres",
    "rag_composer.engines.managed",
    "rag_composer.engines.adk",
)


def _chunk(
    cid: str = "c1",
    *,
    content: str = "Section content.",
    score: float = 0.8,
    doc_name: str = "doc.pdf",
    doc_type: str = "SPEC",
    element_type: str = "narrative_text",
    section_id: str | None = "SEC-1",
    amendment_number: int = 0,
    effective_date: str | None = None,
    amends_section: str | None = None,
    page_number: int = 1,
    layout_source: str = "pymupdf",
) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=cid,
        tier_profile="hybrid",
        solicitation_id="DOC-001",
        doc_name=doc_name,
        doc_type=doc_type,
        element_type=element_type,
        section_id=section_id,
        amendment_number=amendment_number,
        effective_date=effective_date,
        amends_section=amends_section,
        page_number=page_number,
        bbox=BoundingBox(page=page_number, x0=0.1, y0=0.1, x1=0.9, y1=0.3),
        content=content,
        score=score,
        layout_source=layout_source,
        bbox_source=layout_source,
    )


def _spec(
    *,
    index_profile: str = "naive",
    retrieval_mode: str | None = None,
    query_transform: str = "none",
    candidate_k: int = 10,
    top_k: int = 3,
    reranker: str = "none",
    context_order: str = "score_order",
    reasoning_mode: str = "single_pass",
    agent_tools: tuple[str, ...] = (),
    guardrail: str = "none",
    synthesis_model: str | None = "gemini-4-hydrogen",
    label: str = "",
) -> PipelineSpec:
    mode = retrieval_mode
    if mode is None:
        if index_profile in ("vertex_ai_search", "rag_engine"):
            mode = "managed_retrieval"
        elif index_profile in ("naive",):
            mode = "vector_cosine"
        else:
            mode = "hybrid_rrf"
    return PipelineSpec(
        index_profile=index_profile,
        slots=QuerySlots(
            query_transform=query_transform,
            retrieval_mode=mode,
            candidate_k=candidate_k,
            top_k=top_k,
            reranker=reranker,
            context_order=context_order,
            reasoning_mode=reasoning_mode,
            agent_tools=agent_tools,
        ),
        guardrail=guardrail,  # type: ignore[arg-type]
        synthesis_model=synthesis_model,
        label=label,
    )


class _FakeSynthesizer:
    def __init__(
        self,
        answer: str = "Grounded answer.",
        *,
        model: str = "gemini-4-hydrogen",
        prompt_tokens: int = 1000,
        output_tokens: int = 200,
        thinking_tokens: int = 0,
    ) -> None:
        self.spec = SynthesisModelSpec(id=model, provider=PROVIDER_VERTEX_GEMINI, label=model)
        self.answer = answer
        self.prompt_tokens = prompt_tokens
        self.output_tokens = output_tokens
        self.thinking_tokens = thinking_tokens
        self.prompts: list[SynthesisPrompt] = []

    def request_summary(self, prompt: SynthesisPrompt, context_chunks: int) -> dict[str, Any]:
        return {"model": self.spec.id, "context_chunks": context_chunks, "prompt_len": len(prompt.user)}

    def generate(self, prompt: SynthesisPrompt) -> SynthesisOutput:
        self.prompts.append(prompt)
        return SynthesisOutput(
            answer=self.answer,
            prompt_tokens=self.prompt_tokens,
            output_tokens=self.output_tokens,
            thinking_tokens=self.thinking_tokens,
            response_id="resp-1",
            stop_reason="STOP",
            attempts=1,
        )


class _FakeAsyncOnlySynthesizer:
    def __init__(self, answer: str = "Async answer.") -> None:
        self.spec = SynthesisModelSpec(id="claude-sonnet-4-6", provider=PROVIDER_ANTHROPIC_VERTEX, label="Claude")
        self.answer = answer
        self.calls = 0

    def request_summary(self, prompt: SynthesisPrompt, context_chunks: int) -> dict[str, Any]:
        return {"model": self.spec.id, "context_chunks": context_chunks}

    async def generate_async(self, prompt: SynthesisPrompt) -> SynthesisOutput:
        self.calls += 1
        return SynthesisOutput(
            answer=self.answer,
            prompt_tokens=100,
            output_tokens=50,
            thinking_tokens=0,
            response_id="msg-1",
            stop_reason="end_turn",
            attempts=1,
        )


def _emitter(run_id: str = "run-1", engine: str = "composable") -> RecordingStageEmitter:
    return RecordingStageEmitter(run_id=run_id, engine=engine)


def _ma_json(*, matched: bool, filter_name: str = "piAndJailbreakFilterResult") -> dict[str, Any]:
    state = "MATCH_FOUND" if matched else "NO_MATCH_FOUND"
    return {
        "sanitizationResult": {
            "filterMatchState": state,
            "invocationResult": "SUCCESS",
            "filterResults": {filter_name: {"matchState": state, "executionState": "EXECUTION_SUCCESS"}},
        }
    }


def _restricted(persona_id: str = "eng", groups: tuple[str, ...] = ("public", "engineering")) -> CallerAccessContext:
    return CallerAccessContext(
        persona_id=persona_id,
        label="Engineering",
        effective_groups=groups,
        caller_ceiling_groups=groups,
        is_restricted=True,
    )


def test_spec_validation_stages_and_config_bounds() -> None:
    assert BaseRAGEngine.run_query.__kwdefaults__ is None
    assert set(BUILTIN_CONTEXT_ORDERERS) == set(CONTEXT_ORDERS)

    spec = _spec(index_profile="hybrid", reranker="vertex_ranking_api", guardrail="model_armor", label="Custom")
    eng = ComposableRAGEngine(spec)
    assert eng.engine_id == spec.pipeline_id
    assert eng.engine_label == "Custom"
    assert eng.stages == active_query_stages(spec)
    assert eng.guardrail_mode == "full"
    assert eng.synthesis_model.id == "gemini-4-hydrogen"

    claude_eng = ComposableRAGEngine(_spec(synthesis_model="claude-sonnet-4-6"))
    assert claude_eng.synthesis_model.provider == PROVIDER_ANTHROPIC_VERTEX

    override = ComposableRAGEngine(_spec(), config=ComposableEngineConfig(engine_id="custom_id", engine_label="Lbl"))
    assert (override.engine_id, override.engine_label) == ("custom_id", "Lbl")

    with pytest.raises(TypeError, match="PipelineSpec"):
        ComposableRAGEngine("not-a-spec")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="ComposableEngineConfig"):
        ComposableRAGEngine(_spec(), config="bad")  # type: ignore[arg-type]

    with pytest.raises(PipelineSpecError, match="exceeds max"):
        _spec(index_profile="vertex_ai_search", candidate_k=25, top_k=5)

    adk_spec = _spec(reasoning_mode="adk_agent", agent_tools=("search",))
    with pytest.raises(PipelineSpecError, match="Unknown agent tool"):
        ComposableRAGEngine(adk_spec, config=ComposableEngineConfig(allowed_agent_tools=frozenset({"other"})))
    with pytest.raises(PipelineSpecError, match="requires tool"):
        ComposableRAGEngine(adk_spec, config=ComposableEngineConfig(required_agent_tools=frozenset({"search", "calc"})))

    for bad_kw in (
        {"max_guardrail_concurrency": 0},
        {"max_guardrail_concurrency": True},
        {"default_top_k": 0},
        {"default_top_k": 21},
        {"guardrail_mode": "invalid"},
        {"synthesis_instruction": "   "},
        {"max_context_chunk_chars": 0},
    ):
        with pytest.raises(ValueError):
            ComposableEngineConfig(**bad_kw)  # type: ignore[arg-type]
    for bad_type_kw in (
        {"pricing": {}},
        {"gcp": "proj"},
        {"block_on_guardrail_match": "yes"},
        {"drop_flagged_chunks": 1},
    ):
        with pytest.raises(TypeError):
            ComposableEngineConfig(**bad_type_kw)  # type: ignore[arg-type]


async def test_retriever_registry_dispatch_bounds_and_missing_profile() -> None:
    reg = RetrieverRegistry()
    seen: list[dict[str, Any]] = []

    def sync_ret(query: str, *, spec: PipelineSpec, top_k: int, solicitation_filter: str | None = None, **kw: Any) -> RetrievalResult:
        seen.append({"query": query, "top_k": top_k, "filter": solicitation_filter, "profile": spec.index_profile})
        return RetrievalResult(
            chunks=[_chunk(f"c{i}", score=1.0 - i * 0.01) for i in range(top_k + 5)],
            payload={"backend": "sync"},
            embedding_tokens=100,
            cost_usd=0.002,
            service="custom-sync",
        )

    assert reg.register("naive", sync_ret) is reg
    assert "naive" in reg and len(reg) == 1 and reg.profiles() == ("naive",)
    with pytest.raises(ValueError, match="already registered"):
        reg.register("naive", sync_ret, overwrite=False)
    with pytest.raises(ValueError, match="non-empty"):
        reg.register(" ", sync_ret)
    with pytest.raises(TypeError, match="callable"):
        reg.register("hybrid", "nope")  # type: ignore[arg-type]

    clone = reg.copy()
    clone.unregister("naive")
    assert "naive" not in clone and "naive" in reg
    with pytest.raises(RetrieverNotFoundError):
        clone.get("naive")

    synth = _FakeSynthesizer()
    spec = _spec(index_profile="vertex_ai_search", candidate_k=20, top_k=3)
    eng_missing = ComposableRAGEngine(spec, retrievers=reg, synthesizer=synth)
    with pytest.raises((RetrieverNotFoundError, KeyError), match="vertex_ai_search"):
        await eng_missing.run_query("What is covered?", emitter=_emitter())

    reg.register("vertex_ai_search", sync_ret)
    em = _emitter()
    eng = ComposableRAGEngine(spec, retrievers=reg, synthesizer=synth)
    res = await eng.run_query("What is covered?", solicitation_filter="DOC-001", emitter=em)
    assert seen[0] == {"query": "What is covered?", "top_k": 20, "filter": "DOC-001", "profile": "vertex_ai_search"}
    assert len(res.retrieved_chunks) == 3
    assert len(res.citations) == 3
    assert [r.stage for r in res.stage_log] == ["query_prep", "retrieve", "synthesize"]
    ret_rec = next(r for r in res.stage_log if r.stage == "retrieve")
    assert ret_rec.payload["rows_returned"] == 25 and ret_rec.payload["service_used"] == "custom-sync"

    # emits_stages=True prevents duplicate retrieve stage
    async def self_emitting(query: str, *, spec: PipelineSpec, top_k: int, emitter: Any = None, engine: Any = None, **kw: Any) -> RetrievalResult:
        async with engine.stage(emitter, "retrieve", label="Own", service="own-svc", request={"q": query}) as ctx:
            ctx.payload = {"custom": True}
        return RetrievalResult(chunks=[_chunk("c1")])

    reg2 = RetrieverRegistry().register("naive", self_emitting, emits_stages=True)
    em2 = _emitter()
    res2 = await ComposableRAGEngine(_spec(index_profile="naive"), retrievers=reg2, synthesizer=synth).run_query("hi", emitter=em2)
    assert [r.stage for r in res2.stage_log].count("retrieve") == 1
    assert next(r for r in res2.stage_log if r.stage == "retrieve").payload == {"custom": True}

    # Empty unrestricted retrieval: default synthesizes cleanly; strict raises
    empty_map = {"naive": lambda q, **kw: RetrievalResult(chunks=[])}
    res_empty = await ComposableRAGEngine(_spec(), retrievers=empty_map, synthesizer=synth).run_query("hi")
    assert res_empty.citations == [] and res_empty.retrieved_chunks == []
    with pytest.raises(RuntimeError, match="returned 0 chunks"):
        await ComposableRAGEngine(
            _spec(), retrievers=empty_map, synthesizer=synth, config=ComposableEngineConfig(fail_on_empty_unrestricted=True)
        ).run_query("hi", emitter=_emitter())


async def test_query_transform_sync_and_async() -> None:
    captured_ret: list[str] = []
    captured_rerank: list[str] = []

    async def ret(query: str, **kw: Any) -> RetrievalResult:
        captured_ret.append(query)
        return RetrievalResult(chunks=[_chunk("c1", content="Alpha")])

    class _RR:
        model = "r1"
        def rerank(self, query: str, chunks: Sequence[DocumentChunk], *, top_n: int) -> RerankResult:
            captured_rerank.append(query)
            return RerankResult(chunks=list(chunks[:top_n]), cost_usd=0.001, model="r1", billed_counts=1)

    async def xform(query: str, *, spec: PipelineSpec) -> QueryTransformResult:
        return QueryTransformResult(
            query=f"{query} expanded",
            metadata={"strategy": "hyde", "profile": spec.index_profile},
            sub_queries=("sub1", "sub2"),
            cost_usd=0.0005,
        )

    synth = _FakeSynthesizer(prompt_tokens=100, output_tokens=20)
    spec = _spec(index_profile="hybrid", query_transform="acronym", reranker="vertex_ranking_api")
    em = _emitter()
    eng = ComposableRAGEngine(spec, retrievers={"hybrid": ret}, synthesizer=synth, reranker=_RR(), query_transform=xform)
    res = await eng.run_query("  original query  ", emitter=em)
    assert captured_ret == ["original query expanded"]
    assert captured_rerank == ["original query"]
    assert "Question: original query" in synth.prompts[0].user
    qp = next(r for r in res.stage_log if r.stage == "query_prep")
    assert qp.payload["strategy"] == "hyde" and qp.payload["sub_queries"] == ["sub1", "sub2"]
    expected = round(cost_from_usage(res.usage, "gemini-4-hydrogen") + 0.0005 + 0.001, 8)
    assert res.cost_usd == expected

    # Sync transform + invalid return type
    eng_bad = ComposableRAGEngine(_spec(), retrievers={"naive": ret}, synthesizer=synth, query_transform=lambda q, *, spec: "bad")  # type: ignore[arg-type,return-value]
    with pytest.raises(TypeError, match="QueryTransformResult"):
        await eng_bad.run_query("q", emitter=_emitter())


async def test_reranking_and_ranking_client_adapter_cost() -> None:
    chunks = [_chunk("c1", content="First", score=0.9), _chunk("c2", content="Second", score=0.5), _chunk("c3", content="Third", score=0.2)]
    calls: list[dict[str, Any]] = []

    def fake_send(method: str, url: str, *, json: Any, headers: Any, timeout: float) -> httpx.Response:
        calls.append(json)
        return httpx.Response(200, json={"records": [{"id": "c3", "score": 0.99}, {"id": "c2", "score": 0.77}]})

    client = RankingClient(project_id="example-project", token_provider=lambda: "tok-test", send=fake_send)
    pricing = PriceRegistry({"discovery-engine-rank": ModelPrice(model="discovery-engine-rank", usd_per_1k_requests=2.50)})
    reranker = RankingClientReranker(client=client, pricing=pricing)
    synth = _FakeSynthesizer(prompt_tokens=1_000_000, output_tokens=0)
    spec = _spec(index_profile="hybrid", candidate_k=10, top_k=2, reranker="vertex_ranking_api")
    eng = ComposableRAGEngine(
        spec,
        retrievers={"hybrid": lambda q, **kw: RetrievalResult(chunks=chunks, cost_usd=0.004, embedding_tokens=500_000)},
        synthesizer=synth,
        reranker=reranker,
        config=ComposableEngineConfig(pricing=pricing),
    )
    res = await eng.run_query("which chunk?", emitter=_emitter())
    assert [c.chunk_id for c in res.retrieved_chunks] == ["c3", "c2"]
    assert [c.score for c in res.retrieved_chunks] == [0.99, 0.77]
    assert res.flags.reranker_used is True
    assert calls[0]["topN"] == 2 and len(calls[0]["records"]) == 3
    rr_rec = next(r for r in res.stage_log if r.stage == "rerank")
    assert rr_rec.payload["billed_counts"] == rank_billed_counts(3)
    assert rr_rec.payload["cost_usd"] == pricing.rank_cost_usd(1)
    expected_cost = round(1.50 + 0.10 + 0.004 + 0.0025, 8)
    assert res.cost_usd == expected_cost

    # Default module pricing + async_send
    async def fake_async_send(method: str, url: str, **kw: Any) -> httpx.Response:
        return httpx.Response(200, json={"records": [{"id": "c1", "score": 0.88}]})

    async_client = RankingClient(project_id="example-project", token_provider=lambda: "tok-test", async_send=fake_async_send)
    rr_out = await RankingClientReranker(client=async_client).rerank("q", [chunks[0]], top_n=1)
    assert rr_out.cost_usd == rank_cost_usd(1) and rr_out.chunks[0].chunk_id == "c1"

    # Unknown chunk_id from fake client fails loud
    bad_client = SimpleNamespace(model="m", rank=lambda q, recs, n: SimpleNamespace(scores=(("missing", 0.5),), attempts=1, duration_ms=1))
    with pytest.raises(ValueError, match="unknown chunk_id"):
        await RankingClientReranker(client=bad_client).rerank("q", [chunks[0]], top_n=1)

    # Empty candidates skips rerank stage
    em_empty = _emitter()
    res_empty = await ComposableRAGEngine(
        spec, retrievers={"hybrid": lambda q, **kw: RetrievalResult(chunks=[])}, synthesizer=synth, reranker=reranker
    ).run_query("q", emitter=em_empty)
    assert res_empty.flags.reranker_used is False
    assert next(r for r in res_empty.stage_log if r.stage == "rerank").status == "skipped"


async def test_context_ordering_determinism_and_custom_orderer() -> None:
    a = _chunk("a", score=0.8)
    b = _chunk("b", score=0.8)
    c = _chunk("c", score=0.95)
    for perm in itertools.permutations([a, b, c]):
        assert [x.chunk_id for x in order_by_score(perm)] == ["c", "a", "b"]

    base_hi = _chunk("base_hi", score=0.99, section_id="S1", content="Old terms")
    base_lo = _chunk("base_lo", score=0.50, section_id="S2", element_type="table", content="| k | v |")
    amd1_early = _chunk("amd1_e", score=0.9, amendment_number=1, effective_date="2026-01-01", amends_section="S1", content="Mid")
    amd1_late = _chunk("amd1_l", score=0.2, amendment_number=1, effective_date="2026-02-01", amends_section="S1", content="Newer")
    amd2 = _chunk("amd2", score=0.1, amendment_number=2, effective_date="2026-01-15", amends_section="S1", content="Latest")
    for perm in (
        [base_lo, amd1_early, base_hi, amd2, amd1_late],
        [amd2, amd1_late, amd1_early, base_hi, base_lo],
        [base_hi, amd1_late, base_lo, amd1_early, amd2],
    ):
        assert [x.chunk_id for x in order_authority_amendment_first(perm)] == ["amd2", "amd1_l", "amd1_e", "base_hi", "base_lo"]

    ordered = order_authority_amendment_first([base_hi, base_lo, amd1_late, amd2])
    block, headers, mix = format_authority_context_block(ordered)
    assert "[AMENDMENT 0002 · effective 2026-01-15 · SUPERSEDES S1]" in block
    assert "SUPERSEDED BY AMENDMENT 0002, 0001" in block
    assert "[TABLE]" in block and mix == {"narrative_text": 3, "table": 1}
    assert headers[0]["chunk_id"] == "amd2" and headers[2]["superseded_by"] == [2, 1]

    synth = _FakeSynthesizer()
    spec_auth = _spec(index_profile="multimodal", context_order="authority_amendment_first", top_k=2)
    eng_auth = ComposableRAGEngine(spec_auth, retrievers={"multimodal": lambda q, **kw: RetrievalResult(chunks=[base_hi, amd1_late])}, synthesizer=synth)
    res_auth = await eng_auth.run_query("terms?", emitter=_emitter())
    assert [x.chunk_id for x in res_auth.retrieved_chunks] == ["amd1_l", "base_hi"]
    assert "SUPERSEDES S1" in synth.prompts[0].user
    assert "SUPERSEDES" in synth.prompts[0].system

    # Custom 1-arg and 2-arg orderers
    eng_1 = ComposableRAGEngine(
        _spec(top_k=3),
        retrievers={"naive": lambda q, **kw: RetrievalResult(chunks=[a, b, c])},
        synthesizer=synth,
        context_orderer=lambda items: list(reversed(items)),
    )
    assert [x.chunk_id for x in (await eng_1.run_query("q")).retrieved_chunks] == ["c", "b", "a"]

    seen_q: list[str] = []
    def order_with_q(items: Sequence[DocumentChunk], *, query: str = "") -> list[DocumentChunk]:
        seen_q.append(query)
        return sorted(items, key=lambda x: x.chunk_id, reverse=True)

    eng_2 = ComposableRAGEngine(_spec(top_k=3), retrievers={"naive": lambda q, **kw: RetrievalResult(chunks=[a, b, c])}, synthesizer=synth, context_orderer=order_with_q)
    assert [x.chunk_id for x in (await eng_2.run_query("find me")).retrieved_chunks] == ["c", "b", "a"]
    assert seen_q == ["find me"]


class _RecordingGuardrail:
    location = "us-central1"
    service = "Google Cloud Model Armor"

    def __init__(self, *, block_prompts: set[str] | None = None, block_chunks: set[str] | None = None, block_responses: bool = False) -> None:
        self.block_prompts = block_prompts or set()
        self.block_chunks = block_chunks or set()
        self.block_responses = block_responses
        self.prompt_calls: list[str] = []
        self.response_calls: list[str] = []

    def screen_prompt(self, text: str) -> GuardrailVerdict:
        self.prompt_calls.append(text)
        matched = text in self.block_prompts or any(tok in text for tok in self.block_chunks)
        return GuardrailVerdict(matched=matched, matched_filters=("pi_and_jailbreak",) if matched else (), tokens_screened=100, duration_ms=2)

    def screen_response(self, text: str, *, user_prompt: str | None = None) -> GuardrailVerdict:
        self.response_calls.append(text)
        return GuardrailVerdict(matched=self.block_responses, matched_filters=("rai:hate",) if self.block_responses else (), tokens_screened=50, duration_ms=3)


async def test_guardrail_modes_off_input_output_both_full_and_audit() -> None:
    ret = {"naive": lambda q, **kw: RetrievalResult(chunks=[_chunk("c1", content="POISON payload")])}

    # off via spec.guardrail="none" -> stages omitted
    guard = _RecordingGuardrail()
    synth = _FakeSynthesizer()
    res_none = await ComposableRAGEngine(_spec(guardrail="none"), retrievers=ret, synthesizer=synth, guardrail=guard).run_query("hi", emitter=_emitter())
    assert "guardrail_in" not in [r.stage for r in res_none.stage_log]
    assert "guardrail_out" not in [r.stage for r in res_none.stage_log]
    assert guard.prompt_calls == [] and guard.response_calls == []

    # off override via config when spec.guardrail="model_armor" -> stages skipped, no template error
    res_off = await ComposableRAGEngine(
        _spec(guardrail="model_armor"), retrievers=ret, synthesizer=synth, config=ComposableEngineConfig(guardrail_mode="off")
    ).run_query("hi", emitter=_emitter())
    by_stage = {r.stage: r.status for r in res_off.stage_log}
    assert by_stage["guardrail_in"] == "skipped" and by_stage["guardrail_out"] == "skipped"

    # missing template fails loud BEFORE retriever runs
    ret_called = False
    def tracking_ret(q: str, **kw: Any) -> RetrievalResult:
        nonlocal ret_called
        ret_called = True
        return RetrievalResult(chunks=[])

    em_cfg = _emitter()
    with pytest.raises(ModelArmorConfigurationError, match="template_id"):
        await ComposableRAGEngine(_spec(guardrail="model_armor"), retrievers={"naive": tracking_ret}, synthesizer=synth).run_query("hi", emitter=em_cfg)
    assert ret_called is False and any(r.stage == "guardrail_in" and r.status == "failed" for r in em_cfg.records)

    # input mode: prompt only (chunk POISON not screened), guardrail_out skipped
    g_in = _RecordingGuardrail(block_chunks={"POISON"})
    res_in = await ComposableRAGEngine(
        _spec(guardrail="model_armor"), retrievers=ret, synthesizer=synth, guardrail=g_in, config=ComposableEngineConfig(guardrail_mode="input")
    ).run_query("clean prompt", emitter=_emitter())
    assert g_in.prompt_calls == ["clean prompt"] and g_in.response_calls == []
    assert next(r for r in res_in.stage_log if r.stage == "guardrail_out").status == "skipped"

    # input mode prompt block
    g_pblock = _RecordingGuardrail(block_prompts={"bad prompt"})
    synth_pb = _FakeSynthesizer()
    res_pb = await ComposableRAGEngine(
        _spec(guardrail="model_armor"), retrievers=ret, synthesizer=synth_pb, guardrail=g_pblock, config=ComposableEngineConfig(guardrail_mode="input")
    ).run_query("bad prompt", emitter=_emitter())
    assert "MATCH_FOUND" in res_pb.answer and "user_prompt" in res_pb.answer
    assert synth_pb.prompts == [] and res_pb.citations == [] and res_pb.retrieved_chunks == []
    assert {r.stage: r.status for r in res_pb.stage_log}["synthesize"] == "skipped"
    assert res_pb.cost_usd == model_armor_cost_usd(100)

    # output mode: skips guardrail_in, blocks response
    g_out = _RecordingGuardrail(block_responses=True)
    res_out = await ComposableRAGEngine(
        _spec(guardrail="model_armor"), retrievers=ret, synthesizer=_FakeSynthesizer(), guardrail=g_out, config=ComposableEngineConfig(guardrail_mode="output")
    ).run_query("hi", emitter=_emitter())
    assert g_out.prompt_calls == [] and len(g_out.response_calls) == 1
    assert "withheld" in res_out.answer and res_out.citations == [] and res_out.retrieved_chunks == []
    assert {r.stage: r.status for r in res_out.stage_log}["guardrail_in"] == "skipped"

    # both mode: screens prompt + response, skips chunks
    g_both = _RecordingGuardrail(block_chunks={"POISON"})
    res_both = await ComposableRAGEngine(
        _spec(guardrail="model_armor"), retrievers=ret, synthesizer=_FakeSynthesizer(), guardrail=g_both, config=ComposableEngineConfig(guardrail_mode="both")
    ).run_query("ok", emitter=_emitter())
    assert g_both.prompt_calls == ["ok"] and len(g_both.response_calls) == 1
    assert res_both.answer == "Grounded answer."

    # full mode audit (block_on_guardrail_match=False)
    g_audit = _RecordingGuardrail(block_prompts={"ok"}, block_chunks={"POISON"}, block_responses=True)
    res_audit = await ComposableRAGEngine(
        _spec(guardrail="model_armor"),
        retrievers=ret,
        synthesizer=_FakeSynthesizer(),
        guardrail=g_audit,
        config=ComposableEngineConfig(guardrail_mode="full", block_on_guardrail_match=False),
    ).run_query("ok", emitter=_emitter())
    assert res_audit.answer == "Grounded answer."
    assert next(r for r in res_audit.stage_log if r.stage == "guardrail_in").payload["blocked"] is False


async def test_guardrail_bounded_parallel_chunk_drop_and_block_preserve_order() -> None:
    chunks = [_chunk(f"c{i}", content=f"chunk-{i}", score=1.0 - i * 0.05) for i in range(7)]
    active = 0
    peak = 0
    screened: list[str] = []

    class _ParallelGuardrail:
        location = "us-central1"
        service = "Google Cloud Model Armor"
        def __init__(self, flagged: set[str]) -> None:
            self.flagged = flagged

        async def screen_prompt(self, text: str) -> GuardrailVerdict:
            nonlocal active, peak
            if text == "user-q":
                return GuardrailVerdict(matched=False, tokens_screened=10)
            active += 1
            peak = max(peak, active)
            screened.append(text)
            try:
                # Reverse completion delay so later chunks in a wave finish earlier.
                idx = int(text.split("-")[1])
                await asyncio.sleep(0.02 * (3 - (idx % 3)))
            finally:
                active -= 1
            bad = text in self.flagged
            return GuardrailVerdict(matched=bad, matched_filters=("pi_and_jailbreak",) if bad else (), tokens_screened=20, duration_ms=1)

        async def screen_response(self, text: str, *, user_prompt: str | None = None) -> GuardrailVerdict:
            return GuardrailVerdict(matched=False, tokens_screened=10)

    # drop_flagged_chunks=True: drop c1 and c4, preserve exact deterministic order [c0, c2, c3, c5, c6]
    # Also exercises spec.guardrail="none" + explicit guardrail_mode="full"
    synth = _FakeSynthesizer()
    eng_drop = ComposableRAGEngine(
        _spec(guardrail="none", top_k=7),
        retrievers={"naive": lambda q, **kw: RetrievalResult(chunks=chunks)},
        synthesizer=synth,
        guardrail=_ParallelGuardrail({"chunk-1", "chunk-4"}),
        config=ComposableEngineConfig(guardrail_mode="full", max_guardrail_concurrency=3, drop_flagged_chunks=True),
    )
    res_drop = await eng_drop.run_query("user-q", emitter=_emitter())
    assert peak == 3
    assert [c.chunk_id for c in res_drop.retrieved_chunks] == ["c0", "c2", "c3", "c5", "c6"]
    gi = next(r for r in res_drop.stage_log if r.stage == "guardrail_in")
    assert gi.payload["dropped_chunk_ids"] == ["c1", "c4"] and gi.payload["kept_chunks_count"] == 5

    # drop_flagged_chunks=True when ALL chunks flagged -> halts fail-closed
    eng_all_drop = ComposableRAGEngine(
        _spec(guardrail="model_armor", top_k=2),
        retrievers={"naive": lambda q, **kw: RetrievalResult(chunks=chunks[:2])},
        synthesizer=_FakeSynthesizer(),
        guardrail=_ParallelGuardrail({"chunk-0", "chunk-1"}),
        config=ComposableEngineConfig(drop_flagged_chunks=True),
    )
    res_all = await eng_all_drop.run_query("user-q", emitter=_emitter())
    assert "all retrieved chunks were dropped" in res_all.answer and res_all.retrieved_chunks == []

    # drop_flagged_chunks=False: lowest-index match in wave wins (chunk-1 beats chunk-2 even if chunk-2 finishes first)
    # and wave 2 (chunk-3..6) is NOT screened!
    screened.clear()
    eng_block = ComposableRAGEngine(
        _spec(guardrail="model_armor", top_k=7),
        retrievers={"naive": lambda q, **kw: RetrievalResult(chunks=chunks)},
        synthesizer=_FakeSynthesizer(),
        guardrail=_ParallelGuardrail({"chunk-1", "chunk-2"}),
        config=ComposableEngineConfig(max_guardrail_concurrency=3, drop_flagged_chunks=False),
    )
    res_block = await eng_block.run_query("user-q", emitter=_emitter())
    assert "chunk_id=c1" in res_block.answer
    assert set(screened) == {"chunk-0", "chunk-1", "chunk-2"}


async def test_model_armor_guardrail_adapter_async_and_sync_clients() -> None:
    chunks = [_chunk("c0", content="safe-0"), _chunk("c1", content="bad-1"), _chunk("c2", content="safe-2")]
    async_calls: list[str] = []

    async def fake_async_send(method: str, url: str, **kw: Any) -> httpx.Response:
        body = kw["json"]
        if "userPromptData" in body:
            txt = body["userPromptData"]["text"]
            async_calls.append(txt)
            return httpx.Response(200, json=_ma_json(matched=(txt == "bad-1")))
        return httpx.Response(200, json=_ma_json(matched=False))

    ma_async = ModelArmorClient(
        project_id="example-project", template_id="example-template", location="us-central1",
        token_provider=lambda: "tok-test", async_send=fake_async_send,
    )
    guard_async = ModelArmorGuardrail(client=ma_async)
    rep_stop = await guard_async.screen_chunks(chunks, max_concurrency=3, stop_on_match=True)
    assert rep_stop.blocked and rep_stop.matched_indices == (1,) and rep_stop.chunks_screened == 3

    # Sync transport runs bounded worker threads cleanly
    lock = threading.Lock()
    in_flight = 0
    max_in_flight = 0

    def fake_sync_send(method: str, url: str, *, json: Any, headers: Any, timeout: float) -> httpx.Response:
        nonlocal in_flight, max_in_flight
        with lock:
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
        try:
            time.sleep(0.01)
            txt = json["userPromptData"]["text"] if "userPromptData" in json else ""
            return httpx.Response(200, json=_ma_json(matched=(txt == "bad-1")))
        finally:
            with lock:
                in_flight -= 1

    ma_sync = ModelArmorClient(
        project_id="example-project", template_id="example-template", location="us-central1",
        token_provider=lambda: "tok-test", send=fake_sync_send,
    )
    guard_sync = ModelArmorGuardrail(client=ma_sync)
    rep_drop = await guard_sync.screen_chunks(chunks, max_concurrency=2, stop_on_match=False)
    assert rep_drop.matched_indices == (1,) and rep_drop.chunks_screened == 3 and max_in_flight <= 2
    resp_v = await guard_sync.screen_response("clean answer", user_prompt="hi")
    assert not resp_v.matched


async def test_acl_fail_closed_and_restricted_empty_refusal() -> None:
    restricted = _restricted()
    unrestricted = CallerAccessContext(
        persona_id="all_access", label="All", effective_groups=("public", "secret"),
        caller_ceiling_groups=("public", "secret"), is_restricted=False,
    )
    called = False

    def ret(q: str, **kw: Any) -> RetrievalResult:
        nonlocal called
        called = True
        return RetrievalResult(chunks=[_chunk("c1")])

    # rag_engine does not support chunk ACL -> fails closed before retriever
    em = _emitter()
    eng_rag = ComposableRAGEngine(_spec(index_profile="rag_engine"), retrievers={"rag_engine": ret}, synthesizer=_FakeSynthesizer())
    with pytest.raises(AclEnforcementUnsupportedError, match="rag_engine"):
        await eng_rag.run_query("secret?", caller_access=restricted, emitter=em)
    assert called is False and any(r.stage == "retrieve" and r.status == "failed" for r in em.records)

    # Unrestricted caller succeeds on rag_engine
    res_ok = await eng_rag.run_query("ok?", caller_access=unrestricted, emitter=_emitter())
    assert called is True and res_ok.answer == "Grounded answer."

    # Unknown capability fails closed
    eng_unk = ComposableRAGEngine(
        _spec(index_profile="naive"), retrievers={"naive": ret}, synthesizer=_FakeSynthesizer(),
        config=ComposableEngineConfig(acl_capabilities={}),
    )
    with pytest.raises(AclEnforcementUnsupportedError):
        await eng_unk.run_query("q?", caller_access=restricted, emitter=_emitter())

    # Restricted empty retrieval -> acl_refusal_answer, skips rerank/guardrails, no synthesizer call
    synth = _FakeSynthesizer()
    guard = _RecordingGuardrail()
    eng_hyb = ComposableRAGEngine(
        _spec(index_profile="hybrid", reranker="vertex_ranking_api", guardrail="model_armor"),
        retrievers={"hybrid": lambda q, **kw: RetrievalResult(chunks=[], embedding_tokens=1_000_000, cost_usd=0.001)},
        synthesizer=synth,
        guardrail=guard,
    )
    res_refusal = await eng_hyb.run_query("secret?", caller_access=restricted, emitter=_emitter())
    assert res_refusal.answer == acl_refusal_answer(restricted, "secret?")
    assert synth.prompts == [] and guard.prompt_calls == []
    assert res_refusal.citations == [] and res_refusal.retrieved_chunks == []
    statuses = {r.stage: r.status for r in res_refusal.stage_log}
    assert statuses["rerank"] == "skipped" and statuses["guardrail_in"] == "skipped" and statuses["guardrail_out"] == "skipped"
    assert next(r for r in res_refusal.stage_log if r.stage == "retrieve").payload["acl_access_denied"] is True
    assert next(r for r in res_refusal.stage_log if r.stage == "synthesize").payload["acl_access_denied"] is True
    assert res_refusal.cost_usd == round(0.20 + 0.001, 8)


async def test_agentic_reasoning_hook_guardrails_and_acl() -> None:
    adk_spec = _spec(index_profile="hybrid", reasoning_mode="adk_agent", agent_tools=("search",), guardrail="model_armor")
    with pytest.raises(ValueError, match="agentic_runner"):
        await ComposableRAGEngine(adk_spec, guardrail=_RecordingGuardrail()).run_query("hi", emitter=_emitter())

    seen: dict[str, Any] = {}
    async def runner(query: str, *, spec: PipelineSpec, prepared_query: str = "", emitter: Any, engine: ComposableRAGEngine, **kw: Any) -> EngineResult:
        seen.update({"query": query, "prepared": prepared_query, "engine": engine, "spec": spec})
        async with engine.stage(emitter, "agent_turn", label="Agent", service="ADK", request={}) as ctx:
            ctx.payload = {"turns": 1}
        async with engine.stage(emitter, "synthesize", label="Final", service="ADK", request={}) as ctx:
            ctx.payload = {"answer": "Agent answer"}
        ch = _chunk("c1")
        return EngineResult(
            engine_id=engine.engine_id, engine_label=engine.engine_label, answer="Agent answer",
            citations=engine.chunks_to_citations([ch]), retrieved_chunks=[ch],
            agent_steps=[AgentStep(step_number=1, tool_name="search", tool_args={"q": query}, result_summary="1 hit", latency_ms=5)],
            latency_ms=10, cost_usd=0.05, usage=TokenUsage(model="gemini-4-hydrogen"), flags=EngineFlags(),
        )

    guard = _RecordingGuardrail()
    eng = ComposableRAGEngine(
        adk_spec, agentic_runner=runner, guardrail=guard,
        query_transform=lambda q, *, spec: QueryTransformResult(query=f"{q}!", cost_usd=0.001),
    )
    res = await eng.run_query("solve", emitter=_emitter())
    assert seen["query"] == "solve" and seen["prepared"] == "solve!" and seen["engine"] is eng
    assert res.answer == "Agent answer" and res.flags.adk_runner_used is True and len(res.agent_steps) == 1
    assert res.cost_usd == round(0.05 + 0.001 + model_armor_cost_usd(100) + model_armor_cost_usd(100) + model_armor_cost_usd(50), 8)

    # Prompt block skips agent hook
    called_runner = False
    async def never_runner(q: str, **kw: Any) -> EngineResult:
        nonlocal called_runner
        called_runner = True
        raise AssertionError("should not run")

    res_blk = await ComposableRAGEngine(
        adk_spec, agentic_runner=never_runner, guardrail=_RecordingGuardrail(block_prompts={"bad"})
    ).run_query("bad", emitter=_emitter())
    assert called_runner is False
    assert {r.stage: r.status for r in res_blk.stage_log}["agent_turn"] == "skipped"

    # Output block withholds agent answer
    res_oblk = await ComposableRAGEngine(
        adk_spec, agentic_runner=runner, guardrail=_RecordingGuardrail(block_responses=True)
    ).run_query("ok", emitter=_emitter())
    assert "withheld" in res_oblk.answer and res_oblk.citations == [] and res_oblk.retrieved_chunks == []

    # ACL fail-closed on unsupported profile in agentic mode
    rag_adk = _spec(index_profile="rag_engine", reasoning_mode="adk_agent", agent_tools=("search",))
    with pytest.raises(AclEnforcementUnsupportedError):
        await ComposableRAGEngine(rag_adk, agentic_runner=never_runner).run_query("q", caller_access=_restricted(), emitter=_emitter())

    assert "agentic" in AGENTIC_REASONING_MODES


async def test_async_synthesizer_layout_sources_and_validation() -> None:
    synth = _FakeAsyncOnlySynthesizer("Async ok")
    chunks = [
        _chunk("c1", layout_source="documentai_layout"),
        _chunk("c2", layout_source="gemini_vision"),
    ]
    res = await ComposableRAGEngine(
        _spec(), retrievers={"naive": lambda q, **kw: RetrievalResult(chunks=chunks)}, synthesizer=synth
    ).run_query("hi")
    assert res.answer == "Async ok" and synth.calls == 1
    assert res.flags.layout_source == "documentai_layout+gemini_vision"

    # Explicit flags.layout_source wins
    res_flag = await ComposableRAGEngine(
        _spec(),
        retrievers={"naive": lambda q, **kw: RetrievalResult(chunks=[_chunk("c1")], flags={"layout_source": "alloydb_scann"})},
        synthesizer=synth,
    ).run_query("hi")
    assert res_flag.flags.layout_source == "alloydb_scann"

    with pytest.raises(ValueError, match="top_k"):
        await ComposableRAGEngine(_spec(), retrievers={"naive": lambda q, **kw: RetrievalResult(chunks=[])}, synthesizer=synth).run_query("hi", top_k=0)

    with pytest.raises(ValueError, match="embedding_tokens"):
        RetrievalResult(chunks=[], embedding_tokens=-1)
    with pytest.raises(ValueError, match="non-empty"):
        QueryTransformResult(query="  ")
    with pytest.raises(ValueError, match="cost_usd"):
        RerankResult(chunks=[], cost_usd=-0.1)
    with pytest.raises(ValueError, match="tokens_screened"):
        GuardrailVerdict(matched=False, tokens_screened=-5)

    assert isinstance(order_by_score, ContextOrderer)
    assert isinstance(ModelArmorGuardrail(), GuardrailBackend)
    assert isinstance(RankingClientReranker(), RerankerBackend)
    assert isinstance(lambda q, **kw: RetrievalResult(chunks=[]), RetrieverFn)
    assert isinstance(lambda q, *, spec: QueryTransformResult(query=q), QueryTransformFn)

    async def _async_ret(q: str, **kw: Any) -> RetrievalResult:
        return RetrievalResult(chunks=[])

    async def _agent_fn(q: str, **kw: Any) -> EngineResult:
        raise NotImplementedError

    assert isinstance(_async_ret, AsyncRetriever)
    assert isinstance(_agent_fn, AgenticRunnerFn)
    assert ChunkGuardrailReport((), False, (), 0, 0, 0, 0.0).blocked is False

    # Custom profile-keyed ACL capability override
    custom_cap = ArchitectureAclCapability("naive", False, "none", "None", "No ACL", "Disabled in test")
    eng_cap = ComposableRAGEngine(
        _spec(index_profile="naive"),
        retrievers={"naive": _async_ret},
        synthesizer=synth,
        config=ComposableEngineConfig(acl_capabilities={"naive": custom_cap}),
    )
    with pytest.raises(AclEnforcementUnsupportedError, match="Disabled in test"):
        await eng_cap.run_query("q", caller_access=_restricted(), emitter=_emitter())

    # RankingClientReranker fallback record builder when [gcp-rest] is absent + fake client injected
    fake_rank_client = SimpleNamespace(
        model="fake-rank",
        rank=lambda q, recs, n: SimpleNamespace(scores=((recs[0].id, 0.7),), attempts=1, duration_ms=2),
    )
    with patch.dict("sys.modules", {"rag_composer.clients.ranking": None}):
        out = await RankingClientReranker(client=fake_rank_client).rerank("q", [_chunk("c1")], top_n=1)
    assert out.chunks[0].score == 0.7 and out.billed_counts == 1

    # Config-based default ModelArmorGuardrail & RankingClientReranker factories fail loud without [gcp-rest]
    cfg = ComposableEngineConfig(
        gcp=GcpConfig(project_id="example-project"),
        model_armor=ModelArmorConfig(template_id="example-template", location="us-central1"),
        ranking=RankingConfig(model="semantic-ranker-default@latest"),
    )
    with pytest.raises(ModelArmorConfigurationError, match="project_id"):
        ModelArmorGuardrail(template_id="example-template").ensure_configured()

    eng_ma = ComposableRAGEngine(
        _spec(guardrail="model_armor"),
        retrievers={"naive": lambda q, **kw: RetrievalResult(chunks=[_chunk("c1")])},
        synthesizer=synth,
        config=cfg,
    )
    with patch.dict("sys.modules", {"rag_composer.clients.model_armor": None}):
        with pytest.raises(ModuleNotFoundError, match=r"rag-composer\[gcp-rest\]"):
            await eng_ma.run_query("hi", emitter=_emitter())


def test_zero_dep_import_and_missing_gcp_rest_errors() -> None:
    script = (
        "import json, sys\n"
        "import rag_composer.engines.composable\n"
        "print(json.dumps(sorted(sys.modules.keys())))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script], cwd=str(REPO_ROOT), capture_output=True, text=True, check=True, timeout=30
    )
    loaded = json.loads(proc.stdout.strip())
    bad = [m for m in loaded if any(m == p or m.startswith(f"{p}.") for p in FORBIDDEN_IMPORTS)]
    assert bad == [], f"Unexpected modules eagerly loaded: {bad}"

    guard_snippet = (
        "import asyncio, sys\n"
        "sys.modules['httpx'] = None\n"
        "from rag_composer.engines.composable import ModelArmorGuardrail\n"
        "g = ModelArmorGuardrail(project_id='example-project', template_id='tpl')\n"
        "try:\n"
        "    asyncio.run(g.screen_prompt('hello'))\n"
        "except ModuleNotFoundError as exc:\n"
        "    assert 'rag-composer[gcp-rest]' in str(exc), str(exc)\n"
        "else:\n"
        "    raise AssertionError('Expected ModuleNotFoundError')\n"
    )
    subprocess.run([sys.executable, "-c", guard_snippet], cwd=str(REPO_ROOT), capture_output=True, text=True, check=True, timeout=30)

    rank_snippet = (
        "import asyncio, sys\n"
        "sys.modules['httpx'] = None\n"
        "from rag_composer.core.models import BoundingBox, DocumentChunk\n"
        "from rag_composer.engines.composable import RankingClientReranker\n"
        "ch = DocumentChunk('c1','hybrid','D1','d.pdf','S','text',None,0,None,None,1,BoundingBox(1,0,0,1,1),'body')\n"
        "r = RankingClientReranker(project_id='example-project')\n"
        "try:\n"
        "    asyncio.run(r.rerank('q', [ch], top_n=1))\n"
        "except ModuleNotFoundError as exc:\n"
        "    assert 'rag-composer[gcp-rest]' in str(exc), str(exc)\n"
        "else:\n"
        "    raise AssertionError('Expected ModuleNotFoundError')\n"
    )
    subprocess.run([sys.executable, "-c", rank_snippet], cwd=str(REPO_ROOT), capture_output=True, text=True, check=True, timeout=30)
