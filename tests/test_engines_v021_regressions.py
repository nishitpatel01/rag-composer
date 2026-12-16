"""Regression tests for all 11 rag-composer v0.2.1 fixes (5 dogfooding bugs + 6 deferred audit P2s)."""

from __future__ import annotations

import asyncio
import functools
import importlib.util
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

from rag_composer.clients.model_armor import (
    FilterVerdict,
    ModelArmorConfigurationError as ClientModelArmorConfigurationError,
    SanitizationOutcome,
)
from rag_composer.core.config import ModelArmorConfigurationError, RagEngineConfig, VertexSearchConfig
from rag_composer.core.models import (
    AgentStep,
    BoundingBox,
    DocumentChunk,
    EngineFlags,
    EngineResult,
    StageRecord,
    TokenUsage,
)
from rag_composer.core.pipeline_spec import PipelineSpec, QuerySlots
from rag_composer.core.pricing import model_armor_cost_usd
from rag_composer.core.telemetry import NullStageEmitter, RecordingStageEmitter
from rag_composer.engines.adk import (
    AgentRuntime,
    AgentTimeoutError,
    AgentToolDeps,
    AgentToolRegistry,
    AgenticConfig,
    ToolOutput,
)
from rag_composer.engines.bigquery_hybrid import build_hybrid_rrf_sql
from rag_composer.engines.bigquery_naive import ACL_PREDICATE_SQL
from rag_composer.engines.composable import (
    AUTHORITY_SYNTHESIS_INSTRUCTION,
    ComposableEngineConfig,
    ComposableRAGEngine,
    GuardrailVerdict,
    ModelArmorGuardrail,
    RetrievalResult,
    _to_verdict,
)
from rag_composer.engines.postgres import (
    AlloyDBScannEngine,
    CloudSQLPgvectorEngine,
    build_alloydb_scann_ddl,
    build_cloudsql_pgvector_ddl,
)
from rag_composer.engines.rag_engine import (
    VertexRagEngine,
    VertexRagEngineConfig,
    grounded_model_spec,
)
from rag_composer.engines.synthesis import (
    PROVIDER_VERTEX_GEMINI,
    SynthesisOutput,
    SynthesisModelSpec,
    SynthesisPrompt,
)
from rag_composer.engines.vertex_search import VertexAISearchConfig, VertexAISearchEngine
from rag_composer.tools.ledger import AgentLedger

REPO_ROOT = Path(__file__).resolve().parents[1]
_WS = "upl_abcdef012345"


def _chunk(cid: str, content: str = "Clean text", *, amendment: int = 0) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=cid,
        tier_profile="hybrid",
        solicitation_id="doc_01",
        doc_name=f"{cid}.pdf",
        doc_type="AMENDMENT" if amendment else "DOCUMENT",
        element_type="narrative_text",
        section_id="S1",
        amendment_number=amendment,
        effective_date="2026-01-10" if amendment else None,
        amends_section="S1" if amendment else None,
        page_number=1,
        bbox=BoundingBox(page=1, x0=0.0, y0=0.0, x1=1.0, y1=1.0),
        content=content,
        score=0.9,
    )


class _FakeSynth:
    def __init__(self, answer: str = "ok") -> None:
        self.spec = SynthesisModelSpec(id="gemini-4-hydrogen", provider=PROVIDER_VERTEX_GEMINI, location="global")
        self.answer = answer
        self.prompts: list[SynthesisPrompt] = []

    def generate(self, prompt: SynthesisPrompt) -> SynthesisOutput:
        self.prompts.append(prompt)
        return SynthesisOutput(
            answer=self.answer,
            prompt_tokens=10,
            output_tokens=5,
            thinking_tokens=0,
            stop_reason="STOP",
            response_id="r1",
            attempts=1,
        )

    def request_summary(self, prompt: SynthesisPrompt, chunk_count: int) -> dict[str, Any]:
        return {"model": self.spec.id, "chunks": chunk_count}


class _TrackingGuardrail:
    location = "us-central1"
    service = "Google Cloud Model Armor"

    def __init__(self, *, block_chunks: set[str] | None = None, block_responses: bool = False) -> None:
        self.block_chunks = block_chunks or set()
        self.block_responses = block_responses
        self.prompt_calls: list[str] = []
        self.response_calls: list[str] = []

    def screen_prompt(self, text: str) -> GuardrailVerdict:
        self.prompt_calls.append(text)
        matched = any(tok in text for tok in self.block_chunks)
        return GuardrailVerdict(
            matched=matched,
            matched_filters=("pi_and_jailbreak",) if matched else (),
            tokens_screened=100,
            duration_ms=2,
        )

    def screen_response(self, text: str, *, user_prompt: str | None = None) -> GuardrailVerdict:
        self.response_calls.append(text)
        return GuardrailVerdict(
            matched=self.block_responses,
            matched_filters=("rai:hate",) if self.block_responses else (),
            tokens_screened=50,
            duration_ms=3,
        )


def _adk_spec(*, guardrail: str = "model_armor") -> PipelineSpec:
    return PipelineSpec(
        index_profile="hybrid",
        slots=QuerySlots(
            query_transform="none",
            retrieval_mode="hybrid_rrf",
            candidate_k=10,
            top_k=2,
            reranker="none",
            context_order="score_order",
            reasoning_mode="adk_agent",
            agent_tools=("search",),
        ),
        guardrail=guardrail,
    )


# ------------------------------------------------------------------ Bug 1: VAIS upload_scope=True without uploads


async def test_bug1_vais_resolve_target_fails_closed_when_uploads_is_none() -> None:
    called = False

    class _NeverClient:
        def search(self, *args: Any, **kwargs: Any) -> Any:
            nonlocal called
            called = True
            raise AssertionError("search must not be called when uploads config is missing")

    cfg = VertexAISearchConfig(
        project_id="example-project",
        search=VertexSearchConfig(data_store_id="ds-main", engine_id="eng-main"),
        uploads=None,
    )
    engine = VertexAISearchEngine(cfg, client=_NeverClient())
    resolved_cfg, _, _ = engine._resolve_target(upload_scope=False)
    assert resolved_cfg.engine_id == "eng-main"

    with pytest.raises(RuntimeError, match="uploads config when upload_scope=True"):
        engine._resolve_target(upload_scope=True)

    em = RecordingStageEmitter(run_id="r-b1", engine="managed_vertex")
    with pytest.raises(RuntimeError, match="uploads config when upload_scope=True"):
        await engine.run_query("Spec?", solicitation_filter=_WS, emitter=em)
    assert called is False


# ------------------------------------------------------------------ Bug 2: RAG Engine grounded location


async def test_bug2_rag_engine_grounded_synthesis_location_resolution() -> None:
    seen_locations: list[str] = []

    class _RecordingRagEngine(VertexRagEngine):
        def _get_genai_client(self, location: str) -> Any:
            seen_locations.append(location)
            resp = SimpleNamespace(
                text="Grounded answer.",
                usage_metadata=SimpleNamespace(prompt_token_count=10, candidates_token_count=5, thoughts_token_count=0),
                candidates=[SimpleNamespace(finish_reason="STOP", grounding_metadata=SimpleNamespace(grounding_chunks=[]))],
                response_id="resp-1",
            )
            return SimpleNamespace(models=SimpleNamespace(generate_content=lambda **kw: resp))

    # Regional genai_location must not be masked by default grounded_model_spec(location="global")
    cfg_regional = VertexRagEngineConfig(
        project_id="example-project",
        rag=RagEngineConfig(corpus_id="12345"),
        genai_location="us-central1",
        use_grounded_mode=True,
    )
    eng_regional = _RecordingRagEngine(cfg_regional)
    await eng_regional._synthesize_grounded(
        "q", "12345", (), "corpus", 3, grounded_model_spec(location="global"), RecordingStageEmitter(run_id="b2a", engine="rag_engine")
    )
    assert seen_locations[-1] == "us-central1"

    # Explicit non-global spec location wins when grounded_base_model is not pinned
    await eng_regional._synthesize_grounded(
        "q", "12345", (), "corpus", 3, grounded_model_spec(location="europe-west4"), RecordingStageEmitter(run_id="b2b", engine="rag_engine")
    )
    assert seen_locations[-1] == "europe-west4"

    # When grounded_base_model is pinned, genai_location wins over corpus-region pseudo-model location
    cfg_base = VertexRagEngineConfig(
        project_id="example-project",
        rag=RagEngineConfig(corpus_id="12345", location="us-east4"),
        grounded_base_model="gemini-4-hydrogen",
        genai_location="global",
        use_grounded_mode=True,
    )
    eng_base = _RecordingRagEngine(cfg_base)
    await eng_base._synthesize_grounded(
        "q", "12345", (), "corpus", 3, grounded_model_spec(location="us-east4"), RecordingStageEmitter(run_id="b2c", engine="rag_engine")
    )
    assert seen_locations[-1] == "global"


# ------------------------------------------------------------------ Bug 3 & P2-4: Composable _run_agentic guardrails


async def test_bug3_agentic_runner_blocked_skips_output_guardrail() -> None:
    guard = _TrackingGuardrail()
    ch = _chunk("c-poison", "POISON")

    async def blocked_runner(query: str, *, emitter: Any, engine: ComposableRAGEngine, **kw: Any) -> EngineResult:
        async with engine.stage(emitter, "agent_turn", label="Agent", service="ADK", request={}) as ctx:
            ctx.payload = {"blocked": True, "blocked_target": "retrieved_chunk", "match_state": "MATCH_FOUND"}
        await emitter.skipped("synthesize", reason="Halted on blocked chunk")
        return EngineResult(
            engine_id=engine.engine_id,
            engine_label=engine.engine_label,
            answer="Halted on blocked chunk.",
            citations=[],
            retrieved_chunks=[ch],
            agent_steps=[],
            latency_ms=5,
            cost_usd=0.01,
            usage=TokenUsage(model="gemini-4-hydrogen"),
            flags=EngineFlags(),
        )

    em = RecordingStageEmitter(run_id="b3a", engine="composable")
    res = await ComposableRAGEngine(_adk_spec(), agentic_runner=blocked_runner, guardrail=guard).run_query("hi", emitter=em)
    assert res.answer == "Halted on blocked chunk."
    assert res.citations == [] and res.retrieved_chunks == []
    assert res.flags.adk_runner_used is True
    assert guard.prompt_calls == ["hi"]  # prompt screened; no redundant chunk screening
    assert guard.response_calls == []  # NO wasted sanitizeModelResponse call
    gout = [r for r in res.stage_log if r.stage == "guardrail_out"]
    assert len(gout) == 1 and gout[0].status == "skipped"

    # If runner already emitted guardrail_out skipped, do not duplicate it
    guard2 = _TrackingGuardrail()

    async def blocked_runner_with_skip(query: str, *, emitter: Any, engine: ComposableRAGEngine, **kw: Any) -> EngineResult:
        async with engine.stage(emitter, "agent_turn", label="Agent", service="ADK", request={}) as ctx:
            ctx.payload = {"blocked": True, "blocked_target": "retrieved_chunk"}
        await emitter.skipped("synthesize", reason="Halted")
        await emitter.skipped("guardrail_out", reason="Already skipped")
        return EngineResult(
            engine_id=engine.engine_id,
            engine_label=engine.engine_label,
            answer="Halted.",
            citations=[],
            retrieved_chunks=[],
            agent_steps=[],
            latency_ms=3,
            cost_usd=0.0,
            usage=TokenUsage(model="gemini-4-hydrogen"),
            flags=EngineFlags(),
        )

    res2 = await ComposableRAGEngine(_adk_spec(), agentic_runner=blocked_runner_with_skip, guardrail=guard2).run_query(
        "hi", emitter=RecordingStageEmitter(run_id="b3b", engine="composable")
    )
    assert guard2.response_calls == []
    assert len([r for r in res2.stage_log if r.stage == "guardrail_out"]) == 1

    # Also honored via raw.stage_log even when using NullStageEmitter
    guard3 = _TrackingGuardrail()

    def blocked_runner_null(query: str, *, engine: ComposableRAGEngine, **kw: Any) -> EngineResult:
        rec = StageRecord(
            stage="agent_turn",
            label="Agent",
            service="ADK",
            status="completed",
            started_at="2026-01-01T00:00:00Z",
            duration_ms=1,
            payload={"blocked": True, "blocked_target": "retrieved_chunk"},
        )
        return EngineResult(
            engine_id=engine.engine_id,
            engine_label=engine.engine_label,
            answer="Halted via stage_log.",
            citations=[],
            retrieved_chunks=[],
            agent_steps=[],
            latency_ms=1,
            cost_usd=0.0,
            stage_log=(rec,),
            usage=TokenUsage(model="gemini-4-hydrogen"),
            flags=EngineFlags(),
        )

    res3 = await ComposableRAGEngine(_adk_spec(), agentic_runner=blocked_runner_null, guardrail=guard3).run_query(
        "hi", emitter=NullStageEmitter(run_id="b3c", engine="composable")
    )
    assert res3.answer == "Halted via stage_log." and guard3.response_calls == []


async def test_p2_4_agentic_full_mode_screens_returned_chunks() -> None:
    clean = _chunk("c-ok", "Safe content")
    poison = _chunk("c-bad", "POISON payload")

    def make_runner(chunks: list[DocumentChunk]) -> Any:
        async def runner(query: str, *, emitter: Any, engine: ComposableRAGEngine, **kw: Any) -> EngineResult:
            async with engine.stage(emitter, "agent_turn", label="Agent", service="ADK", request={}) as ctx:
                ctx.payload = {"turns": 1}
            async with engine.stage(emitter, "synthesize", label="Final", service="ADK", request={}) as ctx:
                ctx.payload = {"answer": "Draft"}
            return EngineResult(
                engine_id=engine.engine_id,
                engine_label=engine.engine_label,
                answer="Draft",
                citations=engine.chunks_to_citations(chunks),
                retrieved_chunks=chunks,
                agent_steps=[AgentStep(step_number=1, tool_name="search", tool_args={"q": query}, result_summary="ok", latency_ms=1)],
                latency_ms=5,
                cost_usd=0.02,
                usage=TokenUsage(model="gemini-4-hydrogen"),
                flags=EngineFlags(),
            )
        return runner

    # full mode blocks poisoned chunk and skips output screening
    guard_blk = _TrackingGuardrail(block_chunks={"POISON"})
    res_blk = await ComposableRAGEngine(
        _adk_spec(), agentic_runner=make_runner([poison]), guardrail=guard_blk
    ).run_query("hi", emitter=RecordingStageEmitter(run_id="p24a", engine="composable"))
    assert "MATCH_FOUND" in res_blk.answer and "retrieved_chunk" in res_blk.answer
    assert res_blk.citations == [] and res_blk.retrieved_chunks == []
    assert guard_blk.prompt_calls == ["hi", "POISON payload"]
    assert guard_blk.response_calls == []
    assert res_blk.cost_usd == round(0.02 + model_armor_cost_usd(100) + model_armor_cost_usd(100), 8)

    # drop_flagged_chunks=True retains only clean chunk and its citation
    guard_drop = _TrackingGuardrail(block_chunks={"POISON"})
    res_drop = await ComposableRAGEngine(
        _adk_spec(),
        agentic_runner=make_runner([clean, poison]),
        guardrail=guard_drop,
        config=ComposableEngineConfig(drop_flagged_chunks=True),
    ).run_query("hi", emitter=RecordingStageEmitter(run_id="p24b", engine="composable"))
    assert res_drop.answer == "Draft"
    assert [c.chunk_id for c in res_drop.retrieved_chunks] == ["c-ok"]
    assert [c.chunk_id for c in res_drop.citations] == ["c-ok"]
    assert guard_drop.response_calls == ["Draft"]

    # guardrail_mode="both" does not screen chunks
    guard_both = _TrackingGuardrail(block_chunks={"POISON"})
    res_both = await ComposableRAGEngine(
        _adk_spec(),
        agentic_runner=make_runner([poison]),
        guardrail=guard_both,
        config=ComposableEngineConfig(guardrail_mode="both"),
    ).run_query("hi", emitter=RecordingStageEmitter(run_id="p24c", engine="composable"))
    assert res_both.answer == "Draft"
    assert guard_both.prompt_calls == ["hi"]
    assert guard_both.response_calls == ["Draft"]


# ------------------------------------------------------------------ Bug 4: authority_amendment_first instruction


async def test_bug4_synthesis_instruction_does_not_override_authority_instruction() -> None:
    synth_score = _FakeSynth()
    spec_score = PipelineSpec(
        index_profile="hybrid",
        slots=QuerySlots(
            query_transform="none",
            retrieval_mode="hybrid_rrf",
            candidate_k=10,
            top_k=2,
            reranker="none",
            context_order="score_order",
            reasoning_mode="single_pass",
        ),
    )
    eng_score = ComposableRAGEngine(
        spec_score,
        retrievers={"hybrid": lambda q, **kw: RetrievalResult(chunks=[_chunk("c1")])},
        synthesizer=synth_score,
        config=ComposableEngineConfig(synthesis_instruction="CUSTOM DEFAULT INSTRUCTION"),
    )
    await eng_score.run_query("q")
    assert "CUSTOM DEFAULT INSTRUCTION" in synth_score.prompts[0].system

    synth_auth = _FakeSynth()
    spec_auth = PipelineSpec(
        index_profile="multimodal",
        slots=QuerySlots(
            query_transform="none",
            retrieval_mode="hybrid_rrf",
            candidate_k=10,
            top_k=2,
            reranker="none",
            context_order="authority_amendment_first",
            reasoning_mode="single_pass",
        ),
    )
    eng_auth = ComposableRAGEngine(
        spec_auth,
        retrievers={"multimodal": lambda q, **kw: RetrievalResult(chunks=[_chunk("c1"), _chunk("c2", amendment=1)])},
        synthesizer=synth_auth,
        config=ComposableEngineConfig(synthesis_instruction="CUSTOM DEFAULT INSTRUCTION"),
    )
    await eng_auth.run_query("q")
    assert AUTHORITY_SYNTHESIS_INSTRUCTION in synth_auth.prompts[0].system
    assert "CUSTOM DEFAULT INSTRUCTION" not in synth_auth.prompts[0].system

    synth_auth_custom = _FakeSynth()
    eng_auth_custom = ComposableRAGEngine(
        spec_auth,
        retrievers={"multimodal": lambda q, **kw: RetrievalResult(chunks=[_chunk("c1"), _chunk("c2", amendment=1)])},
        synthesizer=synth_auth_custom,
        config=ComposableEngineConfig(
            synthesis_instruction="CUSTOM DEFAULT INSTRUCTION",
            authority_synthesis_instruction="CUSTOM AUTHORITY INSTRUCTION",
        ),
    )
    await eng_auth_custom.run_query("q")
    assert "CUSTOM AUTHORITY INSTRUCTION" in synth_auth_custom.prompts[0].system

    with pytest.raises(ValueError, match="authority_synthesis_instruction"):
        ComposableEngineConfig(authority_synthesis_instruction="   ")


# ------------------------------------------------------------------ Bug 5: ModelArmorConfigurationError & _to_verdict


def test_bug5_model_armor_config_error_and_verdict_details() -> None:
    assert ModelArmorConfigurationError is ClientModelArmorConfigurationError

    with pytest.raises(ModelArmorConfigurationError, match="template_id"):
        ModelArmorGuardrail().ensure_configured()
    with pytest.raises(ModelArmorConfigurationError, match="project_id"):
        ModelArmorGuardrail(template_id="tpl-1").ensure_configured()

    # Works even without httpx installed (zero-dep core)
    script = (
        "import sys\n"
        "sys.modules['httpx'] = None\n"
        "from rag_composer.core.config import ModelArmorConfigurationError\n"
        "from rag_composer.engines.composable import ModelArmorGuardrail\n"
        "try:\n"
        "    ModelArmorGuardrail().ensure_configured()\n"
        "except ModelArmorConfigurationError:\n"
        "    pass\n"
        "else:\n"
        "    raise AssertionError('Expected ModelArmorConfigurationError')\n"
    )
    subprocess.run([sys.executable, "-c", script], cwd=str(REPO_ROOT), check=True, timeout=30)

    outcome = SanitizationOutcome(
        match_state="MATCH_FOUND",
        invocation_result="SUCCESS",
        matched_filters=("pi_and_jailbreak",),
        filter_verdicts=(FilterVerdict(filter_name="pi_and_jailbreak", match_state="MATCH_FOUND", confidence_level="HIGH"),),
        tokens_screened=250,
        attempts=2,
        duration_ms=17,
        truncated=True,
    )
    verdict = _to_verdict(outcome)
    assert verdict.cost_usd is None  # combined cost stays token-summed to avoid rounding drift
    assert verdict.details["attempts"] == 2
    assert verdict.details["truncated"] is True
    assert verdict.details["cost_usd"] == model_armor_cost_usd(250)
    assert verdict.details["invocation_result"] == "SUCCESS"
    assert verdict.details["filter_verdicts"] == [
        {"filter": "pi_and_jailbreak", "match_state": "MATCH_FOUND", "execution_state": "EXECUTION_SUCCESS", "confidence_level": "HIGH"}
    ]
    assert verdict.to_dict() == outcome.summary_dict()


# ------------------------------------------------------------------ P2-1 & P2-2: Postgres autocommit & FORCE RLS


@pytest.mark.parametrize("bad_autocommit", [True, None, 1, "false", "MISSING"])
def test_p2_1_postgres_conn_factory_rejects_non_false_autocommit(bad_autocommit: Any) -> None:
    class _BareConn:
        pass

    conn = _BareConn()
    if bad_autocommit != "MISSING":
        conn.autocommit = bad_autocommit  # type: ignore[attr-defined]

    for engine in (CloudSQLPgvectorEngine(conn_factory=lambda: conn), AlloyDBScannEngine(conn_factory=lambda: conn)):
        with pytest.raises(RuntimeError, match="autocommit=False"):
            engine._execute_sql("SELECT 1", {}, filtered=False)


def test_p2_2_postgres_ddl_includes_force_rls_before_final_index() -> None:
    for ddl, idx_marker in (
        (build_cloudsql_pgvector_ddl(table="document_chunks"), "USING hnsw"),
        (build_alloydb_scann_ddl(table="document_chunks"), "USING scann"),
    ):
        enable_i = next(i for i, s in enumerate(ddl) if "ENABLE ROW LEVEL SECURITY" in s)
        force_i = next(i for i, s in enumerate(ddl) if 'ALTER TABLE "document_chunks" FORCE ROW LEVEL SECURITY;' in s)
        policy_i = next(i for i, s in enumerate(ddl) if "CREATE POLICY" in s)
        assert enable_i < force_i < policy_i < len(ddl) - 1
        assert idx_marker in ddl[-1]


# ------------------------------------------------------------------ P2-3: BigQuery hybrid QUALIFY


def test_p2_3_bigquery_hybrid_sql_qualify_dedupes_outer_join() -> None:
    sql = build_hybrid_rrf_sql(
        "example-project",
        "dataset_id",
        "document_chunks",
        include_acl_filter=True,
        top_k=20,
    )
    qualify_pos = sql.index("QUALIFY ROW_NUMBER() OVER (")
    assert "PARTITION BY c.chunk_id" in sql[qualify_pos : qualify_pos + 160]
    order_pos = sql.index("ORDER BY f.rrf_score DESC, f.chunk_id")
    limit_pos = sql.index("LIMIT 20;")
    assert qualify_pos < order_pos < limit_pos
    assert sql.count(ACL_PREDICATE_SQL) == 2


# ------------------------------------------------------------------ P2-5: ADK sync to_thread wrapping


async def test_p2_5_adk_sync_tools_and_run_fn_offloaded_to_thread() -> None:
    loop_tid = threading.get_ident()
    observed: dict[str, int] = {}

    def sync_tool(x: str) -> ToolOutput:
        observed["custom_sync"] = threading.get_ident()
        return ToolOutput(response={"status": "ok", "x": x}, summary="ok")

    async def async_tool(x: str, prefix: str = "") -> dict[str, Any]:
        observed["custom_async"] = threading.get_ident()
        return {"x": f"{prefix}{x}"}

    def sync_returns_coro(x: str) -> Any:
        async def _inner() -> dict[str, Any]:
            observed["coro_inner"] = threading.get_ident()
            return {"x": x}
        return _inner()

    def slow_sync_tool(x: str) -> dict[str, Any]:
        time.sleep(0.3)
        return {"x": x}

    def sync_search(query: str) -> list[DocumentChunk]:
        observed["search_sync"] = threading.get_ident()
        return [_chunk("c1")]

    def sync_amend(solicitation_id: str, section_id: str) -> list[DocumentChunk]:
        observed["amend_sync"] = threading.get_ident()
        return []

    reg = AgentToolRegistry()
    reg.register(sync_tool, name="sync_tool", description="sync")
    reg.register(functools.partial(async_tool, prefix="p:"), name="async_partial", description="async")
    reg.register(sync_returns_coro, name="sync_coro", description="sync wrapper")
    reg.register(slow_sync_tool, name="slow_sync", description="slow sync")

    deps = AgentToolDeps(ledger=AgentLedger("r-p25"), search_fn=sync_search, amendment_fn=sync_amend)
    bound = {fn.__name__: fn for fn in reg.bind(deps)}

    await bound["sync_tool"]("a")
    res_async = await bound["async_partial"]("b")
    assert res_async["x"] == "p:b"
    res_coro = await bound["sync_coro"]("c")
    assert res_coro["x"] == "c"
    await bound["search_corpus"]("q")
    await bound["check_amendments"]("doc_01", "S1")

    assert observed["custom_sync"] != loop_tid
    assert observed["search_sync"] != loop_tid
    assert observed["amend_sync"] != loop_tid
    assert observed["custom_async"] == loop_tid
    assert observed["coro_inner"] == loop_tid

    # Blocking sync tool is interruptible by wait_for without stalling the event loop
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(bound["slow_sync"]("z"), timeout=0.05)

    # Sync run_fn also runs off the event loop and honors timeout
    def sync_run_fn(user_message: str) -> dict[str, Any]:
        observed["run_fn_sync"] = threading.get_ident()
        return {"final_text": f"ok:{user_message}", "prompt_tokens": 1, "output_tokens": 1}

    out = await AgentRuntime(run_fn=sync_run_fn).run("hi", tools=[], ledger=AgentLedger("r-p25-rf1"))  # type: ignore[arg-type]
    assert out.final_text == "ok:hi" and observed["run_fn_sync"] != loop_tid

    def slow_sync_run_fn(user_message: str) -> dict[str, Any]:
        time.sleep(0.3)
        return {"final_text": "late", "prompt_tokens": 1, "output_tokens": 1}

    with pytest.raises(AgentTimeoutError):
        await AgentRuntime(AgenticConfig(timeout_seconds=0.05), run_fn=slow_sync_run_fn).run(  # type: ignore[arg-type]
            "hi", tools=[], ledger=AgentLedger("r-p25-rf2")
        )


# ------------------------------------------------------------------ P2-6: OAuth access token leak-gate regex


def test_p2_6_hygiene_gates_catch_gcp_oauth_access_token() -> None:
    pkg_test_path = REPO_ROOT / "tests" / "test_packaging_and_imports.py"
    spec = importlib.util.spec_from_file_location("_pkg_hygiene_mod", pkg_test_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _find_hygiene_hits = mod._find_hygiene_hits

    synthetic = "Bearer " + "ya29" + ".a0AfB_byFakeToken12345"
    assert _find_hygiene_hits("sample.txt", synthetic) == ["sample.txt matched gcp_oauth_access_token"]
    assert _find_hygiene_hits("clean.txt", "normal bearer placeholder token") == []

    for wf in (".github/workflows/ci.yml", ".github/workflows/publish.yml"):
        text = (REPO_ROOT / wf).read_text(encoding="utf-8")
        assert "gcp_oauth_access_token" in text, f"{wf} missing gcp_oauth_access_token hygiene rule"
