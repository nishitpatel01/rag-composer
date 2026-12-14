"""Unit tests for rag_composer.core.models, telemetry, config, and package hygiene."""

from __future__ import annotations

import ast
import asyncio
from dataclasses import FrozenInstanceError
import math
import os
from pathlib import Path
import sys

import pytest

from rag_composer.core import (
    AgentStep,
    BaseStageEmitter,
    BoundingBox,
    Citation,
    DocAIConfig,
    DocumentChunk,
    EngineFlags,
    EngineResult,
    EvalMetrics,
    EvalOutcome,
    GcpConfig,
    JudgeConfig,
    MAX_PAYLOAD_STRING_CHARS,
    ModelArmorConfig,
    NullStageEmitter,
    QueueStageEmitter,
    RagEngineConfig,
    RankingConfig,
    RecordingStageEmitter,
    StageContext,
    StageHandle,
    StageRecord,
    StageScope,
    StageTelemetryError,
    TokenUsage,
    VertexSearchConfig,
    Vvs2Config,
    bound_payload,
    stage_scope,
    utc_now_iso,
)

CORE_DIR = Path(__file__).resolve().parents[1] / "src" / "rag_composer" / "core"


# --------------------------------------------------------------------------- Hygiene guards


def test_core_has_zero_third_party_imports() -> None:
    """Every module under src/rag_composer/core/ must import only Python stdlib or relative modules."""
    stdlib = sys.stdlib_module_names
    py_files = sorted(CORE_DIR.glob("*.py"))
    assert len(py_files) == 8

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top in stdlib, f"{py_file.name} imports non-stdlib module {alias.name!r}"
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    continue
                assert node.module is not None
                top = node.module.split(".")[0]
                assert top in stdlib, f"{py_file.name} imports non-stdlib module {node.module!r}"


def test_core_has_zero_env_repo_root_or_domain_hardcoding() -> None:
    """Core modules must contain zero repo-root/.env assumptions, emails, gs:// URIs, or domain hardcoding."""
    import re

    forbidden_patterns = (
        re.compile(r"\bArenaSettings\b"),
        re.compile(r"\.parents\[\d+\]"),
        re.compile(r"gs://[a-z0-9._-]+"),
        re.compile(r"projects/\d{6,}"),
        re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"),
        re.compile(r"\b(?:search_procurement_corpus|calculate_contract_pricing|procurement_pricing)\b", re.IGNORECASE),
        re.compile(r"\b(?:engineering_analyst|master_services_agreement)\b", re.IGNORECASE),
        re.compile(r"\bos\.environ\b"),
    )
    for py_file in sorted(CORE_DIR.glob("*.py")):
        text = py_file.read_text(encoding="utf-8")
        for pat in forbidden_patterns:
            match = pat.search(text)
            assert match is None, f"Forbidden pattern {pat.pattern!r} matched {match.group(0)!r} in {py_file.name}"
        tree = ast.parse(text, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "os", f"{py_file.name} must not import os"
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                assert node.module != "os", f"{py_file.name} must not import from os"


# --------------------------------------------------------------------------- Models


def _sample_bbox() -> BoundingBox:
    return BoundingBox(page=1, x0=0.1, y0=0.2, x1=0.8, y1=0.9)


def _sample_chunk() -> DocumentChunk:
    return DocumentChunk(
        chunk_id="chunk-001",
        tier_profile="multimodal",
        solicitation_id="DOC-100",
        doc_name="guide.pdf",
        doc_type="SPEC",
        element_type="table",
        section_id="SEC-2.1",
        amendment_number=1,
        effective_date="2026-01-15",
        amends_section="SEC-2.0",
        page_number=2,
        bbox=_sample_bbox(),
        content="Table contents",
        score=0.91,
        layout_source="documentai_layout",
        bbox_source="documentai",
    )


def test_bounding_box_validation_and_immutability() -> None:
    bbox = _sample_bbox()
    assert bbox.to_dict() == {"page": 1, "x0": 0.1, "y0": 0.2, "x1": 0.8, "y1": 0.9}
    assert bbox.model_dump() == bbox.to_dict()

    with pytest.raises(FrozenInstanceError):
        bbox.page = 2  # type: ignore[misc]

    for kwargs in (
        {"page": 0, "x0": 0.1, "y0": 0.1, "x1": 0.5, "y1": 0.5},
        {"page": True, "x0": 0.1, "y0": 0.1, "x1": 0.5, "y1": 0.5},
        {"page": 1, "x0": 0.5, "y0": 0.1, "x1": 0.5, "y1": 0.5},
        {"page": 1, "x0": -0.1, "y0": 0.1, "x1": 0.5, "y1": 0.5},
        {"page": 1, "x0": 0.1, "y0": 0.1, "x1": 1.1, "y1": 0.5},
        {"page": 1, "x0": 0.1, "y0": 0.8, "x1": 0.5, "y1": 0.2},
        {"page": 1, "x0": math.nan, "y0": 0.1, "x1": 0.5, "y1": 0.5},
    ):
        with pytest.raises(ValueError):
            BoundingBox(**kwargs)  # type: ignore[arg-type]


def test_document_chunk_and_citation_serialization() -> None:
    chunk = _sample_chunk()
    d = chunk.to_dict()
    assert d["chunk_id"] == "chunk-001"
    assert d["bbox"]["page"] == 1
    assert d["layout_source"] == "documentai_layout"

    cit_basic = Citation(
        chunk_id="chunk-001",
        doc_name="guide.pdf",
        solicitation_id="DOC-100",
        page_number=1,
        section_id="SEC-1",
        element_type="paragraph",
        bbox=_sample_bbox(),
        excerpt="Snippet",
    )
    basic_dict = cit_basic.to_dict()
    assert "layout_source" not in basic_dict
    assert "bbox_source" not in basic_dict

    cit_rich = Citation(
        chunk_id="chunk-001",
        doc_name="guide.pdf",
        solicitation_id="DOC-100",
        page_number=1,
        section_id=None,
        element_type="table",
        bbox=_sample_bbox(),
        excerpt="Snippet",
        layout_source="documentai_layout",
        bbox_source="documentai",
    )
    rich_dict = cit_rich.to_dict()
    assert rich_dict["layout_source"] == "documentai_layout"
    assert rich_dict["bbox_source"] == "documentai"


def test_document_chunk_validation_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError):
        DocumentChunk(
            chunk_id=" ",
            tier_profile="naive",
            solicitation_id="S1",
            doc_name="a.pdf",
            doc_type="DOC",
            element_type="text",
            section_id=None,
            amendment_number=0,
            effective_date=None,
            amends_section=None,
            page_number=1,
            bbox=_sample_bbox(),
            content="hi",
        )
    with pytest.raises(TypeError):
        DocumentChunk(
            chunk_id="c1",
            tier_profile="naive",
            solicitation_id="S1",
            doc_name="a.pdf",
            doc_type="DOC",
            element_type="text",
            section_id=None,
            amendment_number=0,
            effective_date=None,
            amends_section=None,
            page_number=1,
            bbox={"page": 1},  # type: ignore[arg-type]
            content="hi",
        )
    with pytest.raises(ValueError):
        DocumentChunk(
            chunk_id="c1",
            tier_profile="naive",
            solicitation_id="S1",
            doc_name="a.pdf",
            doc_type="DOC",
            element_type="text",
            section_id=None,
            amendment_number=-1,
            effective_date=None,
            amends_section=None,
            page_number=1,
            bbox=_sample_bbox(),
            content="hi",
        )


def test_agent_step_token_usage_flags_eval_and_engine_result() -> None:
    step = AgentStep(step_number=1, tool_name="search_docs", tool_args={"q": "sla"}, result_summary="3 hits", latency_ms=42)
    assert step.to_dict()["tool_name"] == "search_docs"

    with pytest.raises(ValueError):
        AgentStep(step_number=0, tool_name="search", tool_args={}, result_summary="")
    with pytest.raises(ValueError):
        AgentStep(step_number=1, tool_name="search", tool_args={}, result_summary="", latency_ms=-5)

    usage = TokenUsage(prompt_tokens=100, output_tokens=50, embedding_tokens=10, thinking_tokens=20, model="gemini-4-neon")
    assert usage.to_dict()["thinking_tokens"] == 20
    with pytest.raises(ValueError):
        TokenUsage(prompt_tokens=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TokenUsage(output_tokens=-1)

    flags = EngineFlags(reranker_used=True, adk_runner_used=False, layout_source="documentai_layout")
    assert flags.to_dict()["reranker_used"] is True
    with pytest.raises(ValueError):
        EngineFlags(layout_source="unknown_source")
    with pytest.raises(TypeError):
        EngineFlags(reranker_used="yes")  # type: ignore[arg-type]

    metrics = EvalMetrics(groundedness=0.9, qa_relevance=0.85, context_precision=1.0)
    outcome = EvalOutcome(
        metrics=metrics,
        judge_model="claude-opus-5-5",
        reference_answer_used=True,
        duration_ms=320,
        judge_provider="anthropic_vertex",
        judge_location="global",
        input_tokens=400,
        output_tokens=120,
        judge_cost_usd=0.004,
        rationale="Grounded.",
        judge_response_id="resp-1",
    )
    assert outcome[0] == metrics
    assert outcome.to_dict()["judge_model"] == "claude-opus-5-5"

    with pytest.raises(ValueError):
        EvalMetrics(groundedness=1.2, qa_relevance=0.5, context_precision=0.5)
    with pytest.raises(ValueError):
        EvalMetrics(groundedness=True, qa_relevance=0.5, context_precision=0.5)  # type: ignore[arg-type]

    rec = StageRecord(
        stage="retrieve",
        label="Retrieve",
        service="BigQuery",
        status="completed",
        started_at="2026-11-01T00:00:00.000Z",
        duration_ms=15,
        payload={"hits": 5},
    )
    res = EngineResult(
        engine_id="hybrid_v1",
        engine_label="Hybrid",
        answer="The SLA is 99.9%.",
        citations=[],
        retrieved_chunks=[_sample_chunk()],
        agent_steps=[step],
        latency_ms=120,
        cost_usd=0.0012,
        stage_log=(rec,),
        usage=usage,
        flags=flags,
    )
    assert res.to_dict()["engine_id"] == "hybrid_v1"
    with pytest.raises(ValueError):
        EngineResult(
            engine_id="e1",
            engine_label="E",
            answer="ok",
            citations=[],
            retrieved_chunks=[],
            agent_steps=[],
            latency_ms=-1,
            cost_usd=0.0,
        )
    with pytest.raises(TypeError):
        EngineResult(
            engine_id="e1",
            engine_label="E",
            answer="ok",
            citations=[],
            retrieved_chunks=[],
            agent_steps=[],
            latency_ms=1,
            cost_usd=0.0,
            stage_log=[rec],  # type: ignore[arg-type]
        )


# --------------------------------------------------------------------------- Telemetry


def test_utc_now_iso_and_bound_payload() -> None:
    ts = utc_now_iso()
    assert ts.endswith("Z") and "T" in ts

    huge = "x" * (MAX_PAYLOAD_STRING_CHARS + 500)
    bounded = bound_payload({"text": huge, "nested": {"ok": 1}})
    assert len(bounded["text"]) == MAX_PAYLOAD_STRING_CHARS
    assert bounded["truncated"] is True

    deep: dict = {}
    cur = deep
    for _ in range(10):
        nxt: dict = {}
        cur["a"] = nxt
        cur = nxt
    bounded_deep = bound_payload(deep)
    assert bounded_deep["truncated"] is True

    with pytest.raises(TypeError):
        bound_payload(["not-a-dict"])  # type: ignore[arg-type]


async def test_recording_emitter_stage_scope_and_failure() -> None:
    assert StageContext is StageScope
    emitter = RecordingStageEmitter(run_id="run-1", engine="hybrid")

    async with stage_scope(emitter, "retrieve", label="Retrieve", service="BigQuery", request={"k": 10}) as ctx:
        assert isinstance(ctx, StageContext)
        assert emitter.open_stage == "retrieve"
        ctx.payload["hits"] = 4

    assert emitter.open_stage is None
    assert len(emitter.records) == 1
    assert emitter.records[0].status == "completed"
    assert emitter.records[0].payload == {"hits": 4}
    assert [e["event"] for e in emitter.events] == ["stage_started", "stage_completed"]

    await emitter.skipped("rerank", reason="disabled")
    assert emitter.records[-1].status == "skipped"
    assert emitter.records[-1].payload == {"reason": "disabled"}

    with pytest.raises(RuntimeError, match="boom"):
        async with stage_scope(emitter, "synthesize", label="Synth", service="Vertex", request={}):
            raise RuntimeError("boom")

    assert emitter.records[-1].status == "failed"
    assert emitter.records[-1].error_type == "RuntimeError"
    assert emitter.records[-1].error == "boom"

    await emitter.agent_turn(turn=1, tool="search_docs")
    assert emitter.events[-1]["event"] == "agent_turn"


async def test_queue_null_replay_and_contract_errors() -> None:
    q: asyncio.Queue[dict] = asyncio.Queue()
    q_emitter = QueueStageEmitter(q, run_id="run-q", engine="eng-q")

    handle = await q_emitter.started("embed", label="Embed", service="Vertex", request={"chars": 20})
    await q_emitter.completed(handle, payload={"dims": 3072})

    first = await q.get()
    second = await q.get()
    assert first["event"] == "stage_started"
    assert second["event"] == "stage_completed"
    assert second["duration_ms"] >= 0

    with pytest.raises(StageTelemetryError):
        await q_emitter.completed(handle, payload={})

    fake = StageHandle("bogus", "embed", "Embed", "Vertex", utc_now_iso(), 0.0)
    with pytest.raises(StageTelemetryError):
        await q_emitter.failed(fake, error=ValueError("bad"))

    # Replay recorded event preserves recorded duration_ms and stamps replayed=True
    replayer = RecordingStageEmitter(run_id="run-replay", engine="eng-r")
    await replayer.replay_recorded(
        {
            "event": "stage_completed",
            "stage": "retrieve",
            "label": "Retrieve",
            "service": "BigQuery",
            "duration_ms": 345,
            "payload": {"hits": 2},
            "ts": "2026-10-01T12:00:00.000Z",
        }
    )
    assert replayer.events[0]["replayed"] is True
    assert replayer.events[0]["duration_ms"] == 345
    assert replayer.records[0].duration_ms == 345

    with pytest.raises(StageTelemetryError):
        await replayer.replay_recorded({"event": "unknown_event"})

    # NullStageEmitter keeps records but drops events
    null_em = NullStageEmitter(run_id="run-null", engine="eng-n")
    async with stage_scope(null_em, "s1", label="S1", service="Svc", request={}) as ctx:
        ctx.payload["ok"] = True
    assert len(null_em.records) == 1
    assert null_em.events == ()

    # BaseStageEmitter requires subclassing _emit
    base = BaseStageEmitter(run_id="run-b", engine="eng-b")
    with pytest.raises(NotImplementedError):
        await base.started("s", label="S", service="Svc", request={})


async def test_telemetry_open_handle_and_payload_item_bounds() -> None:
    many = bound_payload({"items": list(range(250))})
    assert len(many["items"]) == 200
    assert many["truncated"] is True

    emitter = RecordingStageEmitter(run_id="run-cap", engine="eng-cap")
    for idx in range(64):
        await emitter.started(f"s{idx}", label=f"S{idx}", service="svc", request={})
    with pytest.raises(StageTelemetryError, match="Too many open stages"):
        await emitter.started("s64", label="S64", service="svc", request={})


def test_core_package_all_exports_resolve() -> None:
    import rag_composer.core as core_pkg

    assert len(core_pkg.__all__) >= 80
    assert set(core_pkg.__all__).issubset(set(dir(core_pkg)))
    for name in core_pkg.__all__:
        assert hasattr(core_pkg, name), f"Missing exported symbol {name!r}"
    with pytest.raises(AttributeError):
        getattr(core_pkg, "nonexistent_core_symbol")


def test_core_lazy_import_does_not_load_sibling_submodules() -> None:
    """Importing rag_composer.core.models must NOT eagerly import acl/config/pipeline_spec/pricing/tco/telemetry."""
    import subprocess

    script = (
        "import sys; "
        "import rag_composer.core.models; "
        "loaded = sorted(m for m in sys.modules if m.startswith('rag_composer.core.')); "
        "assert loaded == ['rag_composer.core.models'], f'Unexpected eager imports: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


# --------------------------------------------------------------------------- Config


def test_composable_configs_validation_and_zero_env_mutation() -> None:
    env_before = dict(os.environ)

    gcp = GcpConfig(project_id="sample-enterprise-proj")
    assert gcp.location == "us-central1"
    assert gcp.genai_location == "global"
    assert gcp.to_dict()["project_id"] == "sample-enterprise-proj"

    with pytest.raises(ValueError):
        GcpConfig(project_id="")
    with pytest.raises(ValueError):
        GcpConfig(project_id="BAD PROJECT!")
    with pytest.raises(ValueError):
        GcpConfig(project_id="demo-proj", thinking_level="extreme")
    with pytest.raises(ValueError):
        GcpConfig(project_id="demo-proj", query_timeout_seconds=True)  # type: ignore[arg-type]

    ma_short = ModelArmorConfig(template_id="guardrail-v1", location="us-central1")
    assert ma_short.is_configured is True
    assert ma_short.short_template_id == "guardrail-v1"
    ma_full = ModelArmorConfig(
        template_id="projects/demo-proj/locations/us-central1/templates/guardrail-v2",
        location="us-central1",
    )
    assert ma_full.short_template_id == "guardrail-v2"
    assert ModelArmorConfig().is_configured is False
    with pytest.raises(ValueError):
        ModelArmorConfig(location="global")
    with pytest.raises(ValueError):
        ModelArmorConfig(template_id="bad template/id")
    with pytest.raises(ValueError):
        ModelArmorConfig(attempt_timeout_seconds=0.0)

    rank = RankingConfig(candidate_k=40, top_n=10)
    assert rank.top_n == 10
    with pytest.raises(ValueError):
        RankingConfig(candidate_k=5, top_n=10)

    vais = VertexSearchConfig(data_store_id="ds_1", engine_id="eng-1")
    assert vais.location == "global"
    with pytest.raises(ValueError):
        VertexSearchConfig(data_store_id="projects/p/locations/global/dataStores/ds")
    with pytest.raises(ValueError):
        VertexSearchConfig(page_size=25)

    rag = RagEngineConfig(corpus_id="corpus-1", location="us-central1")
    assert rag.chunk_overlap < rag.chunk_size
    with pytest.raises(ValueError):
        RagEngineConfig(location="global")
    with pytest.raises(ValueError):
        RagEngineConfig(chunk_size=256, chunk_overlap=256)

    vvs2 = Vvs2Config(collection_id="docs-col", index_id="dense-scann", location="us-central1")
    assert vvs2.top_k == 25
    with pytest.raises(ValueError):
        Vvs2Config(location="global")
    with pytest.raises(ValueError):
        Vvs2Config(collection_id="UPPER_INVALID")

    docai = DocAIConfig(processor_id="abc123def", location="us", vision_model="gemini-4-neon")
    assert docai.timeout_seconds == 120
    with pytest.raises(ValueError):
        DocAIConfig(vision_model="claude-sonnet-4-6")
    with pytest.raises(ValueError):
        DocAIConfig(processor_id="not-hex-with-dashes!")

    judge = JudgeConfig(provider="anthropic_vertex", model="claude-opus-5-5")
    judge.validate_distinct_from("gemini-4-neon", "gemini-4-hydrogen")
    with pytest.raises(ValueError, match="must differ"):
        judge.validate_distinct_from("claude-opus-5-5")
    with pytest.raises(ValueError):
        JudgeConfig(provider="anthropic_vertex", model="gemini-4-neon")
    with pytest.raises(ValueError):
        JudgeConfig(provider="gemini", model="claude-opus-5-5")
    assert JudgeConfig(provider="vertex_genai_eval", model="vertex-genai-eval", location="us-central1").provider == "vertex_genai_eval"

    # Zero os.environ mutation across all config constructions
    assert dict(os.environ) == env_before
