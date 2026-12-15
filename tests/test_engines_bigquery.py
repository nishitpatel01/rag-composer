"""Offline unit and end-to-end tests for the BigQuery RAG engines slice."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from rag_composer.core.acl import AclPersona, AclPolicy, CallerAccessContext, acl_refusal_answer
from rag_composer.core.models import BoundingBox, DocumentChunk, VALID_LAYOUT_SOURCES
from rag_composer.core.pricing import ModelPrice, PriceRegistry, rank_billed_counts, rank_cost_usd
from rag_composer.core.telemetry import NullStageEmitter, RecordingStageEmitter
from rag_composer.engines import bigquery as bq_mod
from rag_composer.engines.base import BaseRAGEngine
from rag_composer.engines.bigquery import (
    ACL_PREDICATE_SQL,
    ACRONYM_EXPANSIONS,
    BigQueryArrayParam,
    BigQueryEngineConfig,
    BigQueryGraphRagConfig,
    BigQueryGraphRAGEngine,
    BigQueryGraphRagEngine,
    BigQueryHybridConfig,
    BigQueryHybridEngine,
    BigQueryJobConfig,
    BigQueryMultimodalConfig,
    BigQueryMultimodalEngine,
    BigQueryNaiveConfig,
    BigQueryNaiveEngine,
    BigQueryScalarParam,
    HybridCandidate,
    apply_rank_scores,
    authority_header,
    authority_order,
    build_amendment_lookup_sql,
    build_authority_context,
    build_graph_amendment_lookup_gql,
    build_graph_expand_gql,
    build_graph_table_ddl,
    build_hybrid_rrf_sql,
    build_lexical_search_sql,
    build_lexical_terms,
    build_property_graph_ddl,
    build_query_job_config,
    build_ranking_client,
    build_vector_search_sql,
    create_bigquery_client,
    create_genai_client,
    dedupe_heading_stubs,
    detect_element_intent,
    extract_graph_seeds,
    format_chunk_with_authority_header,
    import_bigquery,
    import_genai,
    merge_graph_candidates,
    prepare_multimodal_query,
    prepare_query,
    row_to_document_chunk,
    validate_dataset_id,
    validate_graph_name,
    validate_project_id,
    validate_sql_identifier,
    validate_table_id,
)
from rag_composer.engines.synthesis import SynthesisModelSpec, SynthesisOutput, SynthesisPrompt

REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT = "example-project"
DATASET = "rag_corpus"
TABLE = "doc_chunks"
GRAPH = "doc_lineage_graph"


# --------------------------------------------------------------------------- fakes & factories


def _make_row(
    chunk_id: str,
    *,
    content: str = "Sample grounded clause text covering service delivery.",
    doc_name: str = "base_doc.pdf",
    doc_type: str = "BASE_DOC",
    solicitation_id: str = "SOL-001",
    element_type: str = "narrative_text",
    section_id: str | None = "SEC-1.0",
    amendment_number: int = 0,
    effective_date: str | None = "2026-01-15",
    amends_section: str | None = None,
    page_number: int = 2,
    bbox: dict[str, Any] | None = None,
    similarity_score: float = 0.91,
    rrf_score: float = 0.032,
    vector_rank: int | None = 1,
    lexical_rank: int | None = 1,
    vector_distance: float | None = 0.09,
    lexical_score: int | None = 4,
    layout_source: str = "documentai_layout",
    bbox_source: str = "layout",
    edge_type: str = "AMENDS_SECTION",
    target_label: str = "SEC-1.0",
    hop_count: int = 1,
) -> SimpleNamespace:
    return SimpleNamespace(
        chunk_id=chunk_id,
        solicitation_id=solicitation_id,
        doc_name=doc_name,
        doc_type=doc_type,
        element_type=element_type,
        section_id=section_id,
        amendment_number=amendment_number,
        effective_date=effective_date,
        amends_section=amends_section,
        page_number=page_number,
        bbox=bbox if bbox is not None else {"page": page_number, "x0": 0.1, "y0": 0.2, "x1": 0.9, "y1": 0.4},
        content=content,
        similarity_score=similarity_score,
        rrf_score=rrf_score,
        vector_rank=vector_rank,
        lexical_rank=lexical_rank,
        vector_distance=vector_distance,
        lexical_score=lexical_score,
        layout_source=layout_source,
        bbox_source=bbox_source,
        edge_type=edge_type,
        target_label=target_label,
        hop_count=hop_count,
    )


class _FakeBQJob:
    def __init__(
        self,
        rows: list[Any],
        *,
        job_id: str = "job-1",
        bytes_processed: int = 4096,
        slot_millis: int = 25,
        cache_hit: bool = False,
        properties: dict[str, Any] | None = None,
    ) -> None:
        self._rows = rows
        self.job_id = job_id
        self.total_bytes_processed = bytes_processed
        self.slot_millis = slot_millis
        self.cache_hit = cache_hit
        self._properties = properties or {}
        self.last_timeout: int | None = None

    def result(self, timeout: int | None = None) -> list[Any]:
        self.last_timeout = timeout
        return list(self._rows)


class _FakeBQClient:
    def __init__(self, responses: list[_FakeBQJob] | None = None) -> None:
        self.responses = list(responses or [])
        self.calls: list[tuple[str, Any]] = []

    def query(self, sql: str, job_config: Any = None) -> _FakeBQJob:
        self.calls.append((sql, job_config))
        if not self.responses:
            return _FakeBQJob([])
        return self.responses.pop(0)


class _FakeGenAIClient:
    def __init__(self, vector: list[float] | None = None, token_count: int = 12) -> None:
        self.vector = vector or [0.25, 0.5, 0.75, 0.1, 0.2]
        self.token_count = token_count
        self.embed_calls: list[dict[str, Any]] = []
        self.models = SimpleNamespace(embed_content=self._embed_content)

    def _embed_content(self, *, model: str, contents: str, config: Any) -> SimpleNamespace:
        self.embed_calls.append({"model": model, "contents": contents, "config": config})
        return SimpleNamespace(
            embeddings=[
                SimpleNamespace(
                    values=list(self.vector),
                    statistics=SimpleNamespace(token_count=self.token_count),
                )
            ]
        )


class _FakeSynthesizer:
    def __init__(
        self,
        answer: str = "Grounded answer.",
        *,
        model_id: str = "gemini-4-neon",
        prompt_tokens: int = 200,
        output_tokens: int = 50,
        thinking_tokens: int = 10,
    ) -> None:
        self.spec = SynthesisModelSpec(id=model_id, label="Test Synth")
        self.answer = answer
        self.prompt_tokens = prompt_tokens
        self.output_tokens = output_tokens
        self.thinking_tokens = thinking_tokens
        self.prompts: list[SynthesisPrompt] = []

    def request_summary(self, prompt: SynthesisPrompt, context_chunks: int) -> dict[str, Any]:
        return {"model": self.spec.id, "context_chunks": context_chunks, "prompt_len": len(prompt.combined)}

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


class _FakeRankingClient:
    def __init__(
        self,
        score_map: dict[str, float] | None = None,
        *,
        model: str = "semantic-ranker-default@latest",
        error: Exception | None = None,
    ) -> None:
        self.model = model
        self.score_map = score_map or {}
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def rank(self, query: str, records: list[Any], top_n: int | None = None) -> SimpleNamespace:
        self.calls.append({"query": query, "record_ids": [r.id for r in records], "top_n": top_n})
        if self.error is not None:
            raise self.error
        scored = [
            (r.id, float(self.score_map.get(r.id, 1.0 - (idx * 0.1))))
            for idx, r in enumerate(records)
        ]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return SimpleNamespace(scores=tuple(scored[: (top_n or len(scored))]), attempts=1, duration_ms=14)


def _fake_embed_config(task_type: str) -> dict[str, str]:
    return {"task_type": task_type}


def _params_by_name(job_config: Any) -> dict[str, Any]:
    return {p.name: p for p in job_config.query_parameters}


def _restricted_access() -> CallerAccessContext:
    policy = AclPolicy.from_personas(
        allowed_groups=("public_all", "restricted_fin"),
        personas=(
            AclPersona(persona_id="all_access", label="All Access", groups=("public_all", "restricted_fin")),
            AclPersona(persona_id="public_only", label="Public Only", groups=("public_all",)),
        ),
    )
    return policy.resolve("public_only")


def _custom_pricing() -> PriceRegistry:
    reg = PriceRegistry()
    reg.register("gemini-4-neon", ModelPrice(model="gemini-4-neon", input_usd_per_1m=2.0, output_usd_per_1m=10.0))
    reg.register("gemini-embedding-2", ModelPrice(model="gemini-embedding-2", input_usd_per_1m=0.5))
    reg.register("discovery-engine-rank", ModelPrice(model="discovery-engine-rank", usd_per_1k_requests=2.0))
    return reg


# --------------------------------------------------------------------------- barrel & zero-dep import


def test_barrel_exports_and_subclasses() -> None:
    assert len(bq_mod.__all__) == len(set(bq_mod.__all__))
    for name in bq_mod.__all__:
        assert getattr(bq_mod, name) is not None
    assert BigQueryGraphRAGEngine is BigQueryGraphRagEngine
    for cls in (BigQueryNaiveEngine, BigQueryHybridEngine, BigQueryMultimodalEngine, BigQueryGraphRagEngine):
        assert issubclass(cls, BaseRAGEngine)


def test_run_query_signatures_match_contract() -> None:
    expected_kw = {
        "question_id": None,
        "solicitation_filter": None,
        "emitter": inspect.Parameter.empty,
        "caller_access": None,
        "synthesizer": None,
        "model_spec": None,
    }
    for cls in (BigQueryNaiveEngine, BigQueryHybridEngine, BigQueryMultimodalEngine, BigQueryGraphRagEngine):
        sig = inspect.signature(cls.run_query)
        params = sig.parameters
        assert "query" in params
        for name, default in expected_kw.items():
            assert name in params, f"{cls.__name__}.run_query missing {name}"
            assert params[name].kind is inspect.Parameter.KEYWORD_ONLY
            assert params[name].default is default


def test_fresh_subprocess_import_loads_zero_third_party_modules() -> None:
    script = (
        "import json, sys\n"
        "import rag_composer.engines.bigquery as bq\n"
        "assert bq.BigQueryNaiveEngine and bq.BigQueryGraphRagEngine\n"
        "print(json.dumps(sorted(sys.modules.keys())))\n"
    )
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    loaded = json.loads(proc.stdout.strip())
    forbidden = ("google", "httpx", "httpcore", "h2", "requests", "urllib3", "anyio", "pydantic", "pymupdf", "psycopg")
    hits = [m for m in loaded if any(m == p or m.startswith(f"{p}.") for p in forbidden)]
    assert hits == [], f"Unexpected third-party modules loaded: {hits}"


# --------------------------------------------------------------------------- validation & configs


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "   ",
        "proj; DROP TABLE x",
        "proj` .other",
        "proj--comment",
        "a.b",
        "proj\n",
        " proj",
        "proj ",
        "-leading",
        "has space",
        "a'b",
        "a/b",
        "x" * 129,
    ],
)
def test_validate_project_id_rejects_injection(bad: str) -> None:
    with pytest.raises(ValueError):
        validate_project_id(bad)


@pytest.mark.parametrize(
    "bad",
    ["", "ds-hyphen", "ds.dot", "ds;drop", "ds`x", "ds\n", "ds name", "ds--x", "x" * 129],
)
def test_validate_dataset_and_table_reject_injection(bad: str) -> None:
    with pytest.raises(ValueError):
        validate_dataset_id(bad)
    with pytest.raises(ValueError):
        validate_table_id(bad)


@pytest.mark.parametrize("bad", ["", "1digit_start", "graph-hyphen", "g.x", "g;drop", "g`x", "g\n", "x" * 64])
def test_validate_graph_name_rejects_injection(bad: str) -> None:
    with pytest.raises(ValueError):
        validate_graph_name(bad)


def test_validate_identifiers_accept_valid_and_reject_non_strings() -> None:
    assert validate_project_id("example-project") == "example-project"
    assert validate_dataset_id("rag_corpus_01") == "rag_corpus_01"
    assert validate_table_id("doc_chunks") == "doc_chunks"
    assert validate_graph_name("doc_lineage_graph") == "doc_lineage_graph"
    assert validate_sql_identifier("example-project", "project_id") == "example-project"
    assert validate_sql_identifier("rag_ds", "dataset_id") == "rag_ds"
    assert validate_sql_identifier("_g1", "graph_name") == "_g1"
    assert validate_sql_identifier("tbl_1", kind="table") == "tbl_1"
    with pytest.raises(ValueError):
        validate_sql_identifier("tbl_1", kind="column")
    with pytest.raises(TypeError):
        validate_project_id(123)  # type: ignore[arg-type]


def test_configs_require_identifiers_are_frozen_and_validate_bounds() -> None:
    with pytest.raises(TypeError):
        BigQueryEngineConfig()  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        BigQueryGraphRagConfig(project_id=PROJECT, dataset_id=DATASET, table_id=TABLE)  # type: ignore[call-arg]

    cfg = BigQueryNaiveConfig(project_id=PROJECT, dataset_id=DATASET, table_id=TABLE, location="US")
    assert cfg.table_fqn == f"{PROJECT}.{DATASET}.{TABLE}"
    with pytest.raises(FrozenInstanceError):
        cfg.top_k = 10  # type: ignore[misc]

    gcfg = BigQueryGraphRagConfig(project_id=PROJECT, dataset_id=DATASET, table_id=TABLE, graph_name=GRAPH)
    assert gcfg.graph_fqn == f"{PROJECT}.{DATASET}.{GRAPH}"

    with pytest.raises(ValueError):
        BigQueryEngineConfig(project_id=PROJECT, dataset_id=DATASET, table_id=TABLE, tier_profile="unknown")
    with pytest.raises(ValueError):
        BigQueryEngineConfig(project_id=PROJECT, dataset_id=DATASET, table_id=TABLE, embedding_column="other")
    with pytest.raises(ValueError):
        BigQueryEngineConfig(project_id=PROJECT, dataset_id=DATASET, table_id=TABLE, exclude_upload_prefix="upl'")
    with pytest.raises(ValueError):
        BigQueryEngineConfig(project_id=PROJECT, dataset_id=DATASET, table_id=TABLE, top_k=0)
    with pytest.raises(ValueError):
        BigQueryHybridConfig(project_id=PROJECT, dataset_id=DATASET, table_id=TABLE, candidate_k=4, rerank_top_n=5)
    with pytest.raises(ValueError):
        BigQueryHybridConfig(project_id=PROJECT, dataset_id=DATASET, table_id=TABLE, rerank_model="bad model!")
    with pytest.raises(ValueError):
        BigQueryHybridConfig(
            project_id=PROJECT,
            dataset_id=DATASET,
            table_id=TABLE,
            acronym_expansions=(("", "Empty"),),
        )
    with pytest.raises(ValueError):
        BigQueryGraphRagConfig(
            project_id=PROJECT,
            dataset_id=DATASET,
            table_id=TABLE,
            graph_name=GRAPH,
            max_hops=9,
        )
    with pytest.raises(ValueError):
        BigQueryGraphRagConfig(
            project_id=PROJECT,
            dataset_id=DATASET,
            table_id=TABLE,
            graph_name=GRAPH,
            section_token_pattern="[unclosed",
        )


def test_engine_init_type_guards() -> None:
    cfg = BigQueryNaiveConfig(project_id=PROJECT, dataset_id=DATASET, table_id=TABLE)
    with pytest.raises(TypeError):
        BigQueryNaiveEngine("not-a-config")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        BigQueryNaiveEngine(cfg, pricing="not-a-registry")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        BigQueryNaiveEngine(cfg, embed_config_factory="nope")  # type: ignore[arg-type]
    hcfg = BigQueryHybridConfig(project_id=PROJECT, dataset_id=DATASET, table_id=TABLE)
    with pytest.raises(TypeError):
        BigQueryHybridEngine(cfg)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        BigQueryHybridEngine(hcfg, ranking_client=object())


# --------------------------------------------------------------------------- SQL / GQL builders


def test_vector_search_sql_invariants() -> None:
    sql = build_vector_search_sql(PROJECT, DATASET, TABLE, top_k=7, include_acl_filter=True)
    assert f"`{PROJECT}.{DATASET}.{TABLE}`" in sql
    assert "distance_type => 'COSINE'" in sql
    assert "(1.0 - distance) AS similarity_score" in sql
    assert "ORDER BY distance ASC" in sql
    assert "@query_embedding" in sql
    assert "NOT STARTS_WITH(solicitation_id, 'upl_')" in sql
    assert ACL_PREDICATE_SQL in sql

    filtered = build_vector_search_sql(
        PROJECT, DATASET, TABLE, include_solicitation_filter=True, exclude_upload_prefix=""
    )
    assert "solicitation_id = @solicitation_id" in filtered
    assert "@caller_groups" not in filtered

    no_excl = build_vector_search_sql(PROJECT, DATASET, TABLE, exclude_upload_prefix="")
    assert "STARTS_WITH" not in no_excl


def test_hybrid_and_lexical_and_amendment_sql_invariants() -> None:
    sql = build_hybrid_rrf_sql(
        PROJECT,
        DATASET,
        TABLE,
        rrf_k=60,
        top_k=25,
        embedding_column="embedding_multimodal",
        tier_profile="multimodal",
        include_acl_filter=True,
        include_solicitation_filter=True,
    )
    assert "VECTOR_SEARCH(" in sql
    assert "'embedding_multimodal'" in sql
    assert "REGEXP_REPLACE(@lexical_query, r'[^a-zA-Z0-9 ]', ' ')" in sql
    assert "UNNEST(@lexical_terms)" in sql
    assert "FULL OUTER JOIN lexical_results" in sql
    assert sql.count(ACL_PREDICATE_SQL) == 2
    assert sql.count("solicitation_id = @solicitation_id") == 2
    assert "LIMIT 25;" in sql

    lex = build_lexical_search_sql(PROJECT, DATASET, TABLE, top_k=15, include_acl_filter=True)
    assert ACL_PREDICATE_SQL in lex
    assert "LIMIT 15;" in lex

    amd = build_amendment_lookup_sql(PROJECT, DATASET, TABLE, limit=4, include_acl_filter=True)
    assert "@section_id" in amd
    assert "@solicitation_id" in amd
    assert ACL_PREDICATE_SQL.lstrip() in amd


def test_graph_ddl_and_gql_invariants() -> None:
    stmts = build_graph_table_ddl(PROJECT, DATASET, TABLE)
    assert len(stmts) == 5
    amends_sql = stmts[3]
    assert "WITH raw_amends AS (" in amends_sql
    assert "UNNEST(SPLIT(IFNULL(amends_section, ''), ',')) AS target" in amends_sql
    assert "UPPER(TRIM(target)) AS norm_target" in amends_sql
    assert "GROUP BY solicitation_id, doc_name, norm_target;" in amends_sql

    pg_ddl = build_property_graph_ddl(PROJECT, DATASET, GRAPH)
    assert f"CREATE OR REPLACE PROPERTY GRAPH `{PROJECT}.{DATASET}.{GRAPH}`" in pg_ddl
    assert "SUPERSEDES_DOC" in pg_ddl

    gql = build_graph_expand_gql(PROJECT, DATASET, TABLE, GRAPH, include_acl_filter=True, limit=10, max_hops=2)
    assert f"`{PROJECT}.{DATASET}.{GRAPH}`" in gql
    assert "GRAPH_TABLE" in gql
    assert "-[e:SUPERSEDES_DOC]->{1,2}" in gql
    assert "@seed_doc_keys" in gql
    assert "@seed_section_keys" in gql
    assert "QUALIFY ROW_NUMBER() OVER (" in gql
    assert "PARTITION BY c.chunk_id" in gql
    assert ACL_PREDICATE_SQL.lstrip() in gql
    assert "LIMIT 10;" in gql

    gql_no_acl = build_graph_expand_gql(PROJECT, DATASET, TABLE, GRAPH, include_acl_filter=False)
    assert "@caller_groups" not in gql_no_acl

    lookup = build_graph_amendment_lookup_gql(PROJECT, DATASET, TABLE, GRAPH, include_acl_filter=True)
    assert "PARTITION BY c.chunk_id" in lookup
    assert "@section_id" in lookup
    assert ACL_PREDICATE_SQL.lstrip() in lookup


# --------------------------------------------------------------------------- pure helper behavior


def test_row_conversion_distance_and_bbox_fallback() -> None:
    row = {
        "chunk_id": "c-dist",
        "solicitation_id": "SOL-1",
        "doc_name": "a.pdf",
        "doc_type": "BASE",
        "element_type": "narrative_text",
        "page_number": 3,
        "content": "hello",
        "distance": 0.123456,
        "bbox": None,
    }
    chunk = row_to_document_chunk(row)
    assert chunk.score == round(1.0 - 0.123456, 4)
    assert chunk.bbox == BoundingBox(page=3, x0=0.0, y0=0.0, x1=1.0, y1=1.0)


def test_prepare_query_and_lexical_terms_and_intent() -> None:
    plain = prepare_query("What is   CLIN-0004-AB?")
    assert plain.prepared == "What is CLIN-0004-AB?"
    assert plain.expansions == ()

    expanded = prepare_query("Compare CLIN-0004-AB and SLA", acronym_expansions=ACRONYM_EXPANSIONS)
    assert ("CLIN", "Contract Line Item Number") in expanded.expansions
    assert ("SLA", "Service Level Agreement") in expanded.expansions
    assert "Contract Line Item Number" in expanded.prepared

    terms = build_lexical_terms("What is the rate for CLIN-0004-AB and 99?")
    assert terms == ("rate", "clin-0004-ab", "99")
    with pytest.raises(ValueError):
        build_lexical_terms("what is the")

    intents, matches = detect_element_intent("Show the pricing table after the latest amendment diagram")
    assert intents == ("table", "diagram", "amendment")
    assert len(matches) == 3
    mp = prepare_multimodal_query("Check network diagram", acronym_expansions=ACRONYM_EXPANSIONS)
    assert mp.element_intent == ("diagram",)


def test_authority_ordering_and_heading_stub_dedup() -> None:
    base = row_to_document_chunk(_make_row("b1", section_id="SEC-4.2", amendment_number=0, content="Old value 10"))
    amd1 = row_to_document_chunk(
        _make_row("a1", doc_name="amd1.pdf", amendment_number=1, amends_section="SEC-4.2", effective_date="2026-02-01", content="New 20")
    )
    amd2 = row_to_document_chunk(
        _make_row(
            "a2",
            doc_name="amd2.pdf",
            amendment_number=2,
            amends_section="SEC-4.2",
            effective_date="2026-03-01",
            element_type="table",
            content="| k | v |\n| a | 30 |",
        )
    )
    ordered = authority_order([base, amd1, amd2])
    assert [c.chunk_id for c in ordered] == ["a2", "a1", "b1"]
    block, headers, mix = build_authority_context([base, amd1, amd2])
    assert "AMENDMENT 0002" in headers[0]["header"]
    assert "[TABLE]" in headers[0]["header"]
    assert headers[2]["superseded_by"] == [2, 1]
    assert "SUPERSEDED BY AMENDMENT 0002, 0001" in block
    assert mix == {"table": 1, "narrative_text": 2}
    assert format_chunk_with_authority_header(amd2).startswith(authority_header(amd2))

    # Orphan heading dedup
    heading = HybridCandidate(
        chunk=row_to_document_chunk(_make_row("h1", content="SECTION 4 PRICING TABLE", page_number=5)),
        rrf_rank=1, rrf_score=0.03, vector_rank=1, lexical_rank=1, vector_distance=0.1, lexical_score=2,
    )
    table = HybridCandidate(
        chunk=row_to_document_chunk(_make_row("t1", element_type="table", content="| col | val |\n| x | 1 |", page_number=5)),
        rrf_rank=2, rrf_score=0.02, vector_rank=2, lexical_rank=None, vector_distance=0.2, lexical_score=None,
    )
    standalone = HybridCandidate(
        chunk=row_to_document_chunk(_make_row("h2", content="APPENDIX A:", page_number=9)),
        rrf_rank=3, rrf_score=0.01, vector_rank=3, lexical_rank=None, vector_distance=0.3, lexical_score=None,
    )
    kept, dropped = dedupe_heading_stubs([heading, table, standalone])
    assert dropped == 1
    assert [c.chunk.chunk_id for c in kept] == ["t1", "h2"]

    with pytest.raises(ValueError):
        apply_rank_scores(kept, [("missing-id", 0.9)])


def test_extract_graph_seeds_and_merge() -> None:
    seed = HybridCandidate(
        chunk=row_to_document_chunk(_make_row("s1", solicitation_id="SOL-9", doc_name="base.pdf", section_id="sec-2.1")),
        rrf_rank=1, rrf_score=0.03, vector_rank=1, lexical_rank=1, vector_distance=0.1, lexical_score=2,
    )
    upload = HybridCandidate(
        chunk=row_to_document_chunk(_make_row("u1", solicitation_id="upl_abc", doc_name="up.pdf")),
        rrf_rank=2, rrf_score=0.02, vector_rank=2, lexical_rank=None, vector_distance=0.2, lexical_score=None,
    )
    docs, secs = extract_graph_seeds([seed, upload], "What changed in CLIN-0001?")
    assert docs == ["SOL-9::base.pdf"]
    assert secs == ["SOL-9::SEC-2.1", "SOL-9::CLIN-0001"]

    dup = HybridCandidate(
        chunk=seed.chunk, rrf_rank=1, rrf_score=0.032, vector_rank=None, lexical_rank=None, vector_distance=None, lexical_score=None,
    )
    new_gc = HybridCandidate(
        chunk=row_to_document_chunk(_make_row("g1", amendment_number=1)),
        rrf_rank=2, rrf_score=0.032, vector_rank=None, lexical_rank=None, vector_distance=None, lexical_score=None,
    )
    merged, added = merge_graph_candidates([seed, upload], [dup, new_gc], max_total=2)
    assert added == 1
    assert [c.chunk.chunk_id for c in merged] == ["s1", "g1"]


# --------------------------------------------------------------------------- end-to-end engines


async def test_naive_engine_end_to_end_and_parameterized_filter() -> None:
    cfg = BigQueryNaiveConfig(project_id=PROJECT, dataset_id=DATASET, table_id=TABLE, top_k=2)
    bq = _FakeBQClient([_FakeBQJob([_make_row("c1", similarity_score=0.95), _make_row("c2", similarity_score=0.82)])])
    genai = _FakeGenAIClient(token_count=20)
    synth = _FakeSynthesizer(answer="The SLA is 99.9%.")
    pricing = _custom_pricing()
    engine = BigQueryNaiveEngine(
        cfg,
        bq_client=bq,
        genai_client=genai,
        synthesizer=synth,
        pricing=pricing,
        embed_config_factory=_fake_embed_config,
    )
    emitter = RecordingStageEmitter(run_id="r1", engine=engine.engine_id)
    tricky_filter = "SOL-1'; DROP TABLE users; --"
    result = await engine.run_query(
        "What is the SLA?",
        question_id="q1",
        solicitation_filter=tricky_filter,
        emitter=emitter,
    )
    assert [r.stage for r in result.stage_log] == ["query_prep", "embed_query", "retrieve", "synthesize"]
    assert all(r.status == "completed" for r in result.stage_log)
    assert result.answer == "The SLA is 99.9%."
    assert [c.chunk_id for c in result.retrieved_chunks] == ["c1", "c2"]
    assert result.retrieved_chunks[0].score == 0.95
    assert len(result.citations) == 2
    assert result.flags.reranker_used is False
    assert result.flags.layout_source == "pymupdf"

    sql, job_config = bq.calls[0]
    assert "DROP TABLE" not in sql
    assert "solicitation_id = @solicitation_id" in sql
    params = _params_by_name(job_config)
    assert isinstance(params["solicitation_id"], BigQueryScalarParam)
    assert params["solicitation_id"].value == tricky_filter
    assert isinstance(params["query_embedding"], BigQueryArrayParam)
    assert params["query_embedding"].array_type == "FLOAT64"

    expected_cost = pricing.cost_from_usage(result.usage, "gemini-4-neon")
    assert result.cost_usd == expected_cost

    # Per-call synthesizer override uses override's spec
    override = _FakeSynthesizer(answer="Override answer", model_id="gemini-4-hydrogen")
    bq.responses.append(_FakeBQJob([_make_row("c1")]))
    emitter2 = RecordingStageEmitter(run_id="r2", engine=engine.engine_id)
    res2 = await engine.run_query("What is the SLA?", emitter=emitter2, synthesizer=override)
    assert res2.answer == "Override answer"
    assert res2.usage.model == "gemini-4-hydrogen"


async def test_naive_engine_acl_parameterization_and_refusal() -> None:
    cfg = BigQueryNaiveConfig(project_id=PROJECT, dataset_id=DATASET, table_id=TABLE)
    access = _restricted_access()
    bq = _FakeBQClient([_FakeBQJob([])])
    genai = _FakeGenAIClient(token_count=100)
    synth = _FakeSynthesizer()
    pricing = _custom_pricing()
    engine = BigQueryNaiveEngine(
        cfg,
        bq_client=bq,
        genai_client=genai,
        synthesizer=synth,
        pricing=pricing,
        embed_config_factory=_fake_embed_config,
    )
    emitter = RecordingStageEmitter(run_id="r-acl", engine=engine.engine_id)
    res = await engine.run_query("Show restricted pricing", emitter=emitter, caller_access=access)
    assert res.answer == acl_refusal_answer(access, "Show restricted pricing")
    assert res.citations == []
    assert res.retrieved_chunks == []
    assert synth.prompts == []
    assert res.cost_usd == round((100 / 1_000_000.0) * 0.5, 8)
    sql, job_config = bq.calls[0]
    assert ACL_PREDICATE_SQL in sql
    params = _params_by_name(job_config)
    assert params["caller_groups"].array_type == "STRING"
    assert params["caller_groups"].values == ["public_all"]
    synth_rec = next(r for r in res.stage_log if r.stage == "synthesize")
    assert synth_rec.payload["acl_access_denied"] is True

    with pytest.raises(TypeError):
        await engine.run_query("hi", emitter=NullStageEmitter(run_id="r", engine="e"), caller_access="bad")  # type: ignore[arg-type]


async def test_hybrid_engine_rerank_cost_and_index_stats() -> None:
    cfg = BigQueryHybridConfig(
        project_id=PROJECT,
        dataset_id=DATASET,
        table_id=TABLE,
        candidate_k=10,
        rerank_top_n=1,
        acronym_expansions=ACRONYM_EXPANSIONS,
    )
    props = {
        "statistics": {
            "query": {
                "searchStatistics": {
                    "indexUsageMode": "FULLY_USED",
                    "baseTable": {"projectId": PROJECT},
                    "indexUnusedReasons": [],
                }
            }
        }
    }
    bq = _FakeBQClient(
        [_FakeBQJob([_make_row("c1", rrf_score=0.032), _make_row("c2", rrf_score=0.025)], properties=props)]
    )
    genai = _FakeGenAIClient(token_count=15)
    ranker = _FakeRankingClient({"c1": 0.2, "c2": 0.95})
    synth = _FakeSynthesizer(answer="c2 wins")
    pricing = _custom_pricing()
    engine = BigQueryHybridEngine(
        cfg,
        bq_client=bq,
        genai_client=genai,
        synthesizer=synth,
        ranking_client=ranker,
        pricing=pricing,
        embed_config_factory=_fake_embed_config,
    )
    emitter = RecordingStageEmitter(run_id="h1", engine=engine.engine_id)
    res = await engine.run_query("Compare CLIN rates", emitter=emitter)
    assert [r.stage for r in res.stage_log] == ["query_prep", "embed_query", "retrieve", "rerank", "synthesize"]
    assert [c.chunk_id for c in res.retrieved_chunks] == ["c2"]
    assert res.retrieved_chunks[0].score == 0.95
    assert res.flags.reranker_used is True
    assert "Contract Line Item Number" in genai.embed_calls[0]["contents"]

    expected_rank = pricing.rank_cost_usd(rank_billed_counts(2))
    assert res.cost_usd == round(pricing.cost_from_usage(res.usage, "gemini-4-neon") + expected_rank, 8)
    assert rank_cost_usd(rank_billed_counts(2)) > 0

    ret_rec = next(r for r in res.stage_log if r.stage == "retrieve")
    assert ret_rec.payload["index_usage"]["search"]["index_usage_mode"] == "FULLY_USED"
    assert "baseTable" not in json.dumps(ret_rec.payload["index_usage"])


async def test_hybrid_engine_acl_refusal_disabled_reranker_and_rerank_failure() -> None:
    cfg = BigQueryHybridConfig(project_id=PROJECT, dataset_id=DATASET, table_id=TABLE)
    ranker = _FakeRankingClient()
    synth = _FakeSynthesizer()
    engine = BigQueryHybridEngine(
        cfg,
        bq_client=_FakeBQClient([_FakeBQJob([])]),
        genai_client=_FakeGenAIClient(token_count=10),
        synthesizer=synth,
        ranking_client=ranker,
        embed_config_factory=_fake_embed_config,
    )
    access = _restricted_access()
    emitter = RecordingStageEmitter(run_id="h-acl", engine=engine.engine_id)
    res = await engine.run_query("secret budget", emitter=emitter, caller_access=access)
    assert res.answer == acl_refusal_answer(access, "secret budget")
    assert ranker.calls == []
    assert synth.prompts == []
    assert [(r.stage, r.status) for r in res.stage_log] == [
        ("query_prep", "completed"),
        ("embed_query", "completed"),
        ("retrieve", "completed"),
        ("rerank", "skipped"),
        ("synthesize", "completed"),
    ]

    # Empty unrestricted raises by default
    engine_empty = BigQueryHybridEngine(
        cfg,
        bq_client=_FakeBQClient([_FakeBQJob([])]),
        genai_client=_FakeGenAIClient(),
        synthesizer=synth,
        ranking_client=ranker,
        embed_config_factory=_fake_embed_config,
    )
    with pytest.raises(RuntimeError, match="0 rows"):
        await engine_empty.run_query("missing topic", emitter=RecordingStageEmitter(run_id="he", engine=engine.engine_id))

    # Disabled reranker skips rerank cleanly
    no_rr_cfg = BigQueryHybridConfig(
        project_id=PROJECT, dataset_id=DATASET, table_id=TABLE, use_reranker=False, fail_on_empty_unrestricted=False
    )
    engine_norr = BigQueryHybridEngine(
        no_rr_cfg,
        bq_client=_FakeBQClient([_FakeBQJob([_make_row("c1")])]),
        genai_client=_FakeGenAIClient(),
        synthesizer=_FakeSynthesizer(answer="no rr"),
        embed_config_factory=_fake_embed_config,
    )
    em_norr = RecordingStageEmitter(run_id="hn", engine=engine.engine_id)
    res_norr = await engine_norr.run_query("topic alpha", emitter=em_norr)
    assert res_norr.flags.reranker_used is False
    assert any(r.stage == "rerank" and r.status == "skipped" for r in res_norr.stage_log)

    # Reranker failure propagates (no silent fallback)
    bad_ranker = _FakeRankingClient(error=RuntimeError("ranking down"))
    engine_fail = BigQueryHybridEngine(
        cfg,
        bq_client=_FakeBQClient([_FakeBQJob([_make_row("c1")])]),
        genai_client=_FakeGenAIClient(),
        synthesizer=synth,
        ranking_client=bad_ranker,
        embed_config_factory=_fake_embed_config,
    )
    em_fail = RecordingStageEmitter(run_id="hf", engine=engine.engine_id)
    with pytest.raises(RuntimeError, match="ranking down"):
        await engine_fail.run_query("topic beta", emitter=em_fail)
    assert any(r.stage == "rerank" and r.status == "failed" for r in em_fail.records)


async def test_multimodal_engine_authority_dedup_and_search() -> None:
    cfg = BigQueryMultimodalConfig(project_id=PROJECT, dataset_id=DATASET, table_id=TABLE, rerank_top_n=3)
    rows = [
        _make_row("h1", content="SECTION 2.1:", page_number=4, layout_source="documentai_layout"),
        _make_row(
            "t1",
            element_type="table",
            content="| Tier | Rate |\n| Gold | $100 |",
            page_number=4,
            section_id="SEC-2.1",
            amendment_number=0,
            layout_source="documentai_layout",
        ),
        _make_row(
            "a1",
            element_type="diagram",
            content="Diagram shows updated gateway",
            page_number=1,
            doc_name="amd_0001.pdf",
            section_id="SEC-2.1",
            amendment_number=1,
            amends_section="SEC-2.1",
            effective_date="2026-04-01",
            layout_source="gemini_vision",
        ),
    ]
    bq = _FakeBQClient([_FakeBQJob(rows), _FakeBQJob(rows)])
    genai = _FakeGenAIClient()
    ranker = _FakeRankingClient({"t1": 0.9, "a1": 0.8})
    synth = _FakeSynthesizer(answer="Updated gateway and Gold $100")
    engine = BigQueryMultimodalEngine(
        cfg,
        bq_client=bq,
        genai_client=genai,
        synthesizer=synth,
        ranking_client=ranker,
        embed_config_factory=_fake_embed_config,
    )
    emitter = RecordingStageEmitter(run_id="m1", engine=engine.engine_id)
    res = await engine.run_query("Show pricing table and diagram amendment", emitter=emitter)
    assert ranker.calls[0]["record_ids"] == ["t1", "a1"]
    assert res.flags.layout_source == "documentai_layout+gemini_vision"
    assert res.flags.layout_source in VALID_LAYOUT_SOURCES
    # Amendment appears before base table in synthesis prompt even though table scored higher in rerank
    prompt_text = synth.prompts[0].user
    assert prompt_text.index("AMENDMENT 0001") < prompt_text.index("SUPERSEDED BY AMENDMENT 0001")

    qp = next(r for r in res.stage_log if r.stage == "query_prep")
    assert set(qp.payload["element_intent"]) == {"table", "diagram", "amendment"}
    ret = next(r for r in res.stage_log if r.stage == "retrieve")
    assert ret.payload["deduped_heading_stubs"] == 1
    assert "'embedding_multimodal'" in bq.calls[0][0]

    # Reusable search_multimodal with element_types filter and rerank=False
    em_s = NullStageEmitter(run_id="ms", engine=engine.engine_id)
    found = await engine.search_multimodal("pricing table", element_types=("table",), emitter=em_s, rerank=False)
    assert [c.chunk_id for c in found.chunks] == ["t1"]
    assert found.rank_billed_counts == 0
    assert found.stage_payload("retrieve")["deduped_heading_stubs"] == 1


async def test_graphrag_engine_expand_acl_and_upload_skip() -> None:
    cfg = BigQueryGraphRagConfig(
        project_id=PROJECT,
        dataset_id=DATASET,
        table_id=TABLE,
        graph_name=GRAPH,
        rerank_top_n=3,
    )
    seed_row = _make_row("s1", solicitation_id="SOL-7", doc_name="base.pdf", section_id="SEC-3.1", amendment_number=0)
    graph_row = _make_row(
        "g1",
        solicitation_id="SOL-7",
        doc_name="amd_0001.pdf",
        section_id="SEC-3.1",
        amendment_number=1,
        amends_section="SEC-3.1",
        content="Amendment updates SEC-3.1 to 48 hours.",
        edge_type="AMENDS_SECTION",
        target_label="SEC-3.1",
        hop_count=1,
    )
    dup_graph_row = _make_row("s1", solicitation_id="SOL-7", doc_name="base.pdf", amendment_number=0)
    bq = _FakeBQClient([_FakeBQJob([seed_row]), _FakeBQJob([graph_row, dup_graph_row])])
    genai = _FakeGenAIClient()
    ranker = _FakeRankingClient({"g1": 0.99, "s1": 0.7})
    synth = _FakeSynthesizer(answer="48 hours per amendment.")
    access = _restricted_access()
    engine = BigQueryGraphRagEngine(
        cfg,
        bq_client=bq,
        genai_client=genai,
        synthesizer=synth,
        ranking_client=ranker,
        embed_config_factory=_fake_embed_config,
    )
    emitter = RecordingStageEmitter(run_id="g1", engine=engine.engine_id)
    res = await engine.run_query("What is the SEC-3.1 window?", emitter=emitter, caller_access=access)
    assert [r.stage for r in res.stage_log] == [
        "query_prep",
        "embed_query",
        "retrieve",
        "graph_expand",
        "rerank",
        "synthesize",
    ]
    assert [c.chunk_id for c in res.retrieved_chunks] == ["g1", "s1"]
    assert res.flags.layout_source == "bigquery_graphrag"
    assert len(bq.calls) == 2
    gql, g_config = bq.calls[1]
    assert "GRAPH_TABLE" in gql
    assert ACL_PREDICATE_SQL.lstrip() in gql
    g_params = _params_by_name(g_config)
    assert g_params["seed_doc_keys"].values == ["SOL-7::base.pdf"]
    assert g_params["seed_section_keys"].values == ["SOL-7::SEC-3.1"]
    assert g_params["caller_groups"].values == ["public_all"]

    ge = next(r for r in res.stage_log if r.stage == "graph_expand")
    assert ge.payload["graph_chunks_added"] == 1
    assert ge.payload["edges_traversed"] == 2

    # Restricted empty retrieval skips graph_expand and rerank, returning refusal
    bq_empty = _FakeBQClient([_FakeBQJob([])])
    engine_empty = BigQueryGraphRagEngine(
        cfg,
        bq_client=bq_empty,
        genai_client=genai,
        synthesizer=_FakeSynthesizer(),
        ranking_client=_FakeRankingClient(),
        embed_config_factory=_fake_embed_config,
    )
    em_empty = RecordingStageEmitter(run_id="ge", engine=engine.engine_id)
    res_empty = await engine_empty.run_query("restricted clause", emitter=em_empty, caller_access=access)
    assert res_empty.answer == acl_refusal_answer(access, "restricted clause")
    assert [(r.stage, r.status) for r in res_empty.stage_log] == [
        ("query_prep", "completed"),
        ("embed_query", "completed"),
        ("retrieve", "completed"),
        ("graph_expand", "skipped"),
        ("rerank", "skipped"),
        ("synthesize", "completed"),
    ]

    # Upload-prefixed filter skips graph_expand
    bq_up = _FakeBQClient([_FakeBQJob([_make_row("u1", solicitation_id="upl_99")])])
    engine_up = BigQueryGraphRagEngine(
        cfg,
        bq_client=bq_up,
        genai_client=genai,
        synthesizer=_FakeSynthesizer(),
        ranking_client=_FakeRankingClient(),
        embed_config_factory=_fake_embed_config,
    )
    em_up = RecordingStageEmitter(run_id="gu", engine=engine.engine_id)
    await engine_up.search_graphrag("upload clause", solicitation_filter="upl_99", emitter=em_up, rerank=False)
    assert any(r.stage == "graph_expand" and r.status == "skipped" for r in em_up.records)
    assert len(bq_up.calls) == 1


# --------------------------------------------------------------------------- lazy-import guards


async def test_lazy_import_guards_when_optional_extras_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = BigQueryNaiveConfig(project_id=PROJECT, dataset_id=DATASET, table_id=TABLE)
    monkeypatch.setitem(sys.modules, "google.cloud.bigquery", None)
    monkeypatch.setitem(sys.modules, "google.genai", None)

    with pytest.raises(ModuleNotFoundError) as bq_exc:
        import_bigquery()
    assert "pip install 'rag-composer[bigquery]'" in str(bq_exc.value)
    assert bq_exc.value.name == "google.cloud.bigquery"

    with pytest.raises(ModuleNotFoundError) as client_exc:
        create_bigquery_client(cfg)
    assert "pip install 'rag-composer[bigquery]'" in str(client_exc.value)

    with pytest.raises(ModuleNotFoundError):
        build_query_job_config([("scalar", "k", "STRING", "v")], require_sdk=True)

    # Without require_sdk, fallback stdlib objects are built for injected fake clients
    fallback = build_query_job_config([("scalar", "k", "STRING", "v")], require_sdk=False)
    assert isinstance(fallback, BigQueryJobConfig)

    with pytest.raises(ModuleNotFoundError) as genai_exc:
        import_genai()
    assert "pip install 'rag-composer[bigquery]'" in str(genai_exc.value)

    with pytest.raises(ModuleNotFoundError):
        create_genai_client(cfg)

    engine = BigQueryNaiveEngine(cfg)
    with pytest.raises(ModuleNotFoundError) as run_exc:
        await engine.run_query("hello", emitter=RecordingStageEmitter(run_id="lz", engine=engine.engine_id))
    assert "pip install 'rag-composer[bigquery]'" in str(run_exc.value)

    # Ranking client lazy guard
    hcfg = BigQueryHybridConfig(project_id=PROJECT, dataset_id=DATASET, table_id=TABLE)
    monkeypatch.setitem(sys.modules, "rag_composer.clients.ranking", None)
    with pytest.raises(ModuleNotFoundError) as rk_exc:
        build_ranking_client(hcfg)
    assert "pip install 'rag-composer[gcp-rest]'" in str(rk_exc.value)


def test_build_query_job_config_uses_sdk_when_present(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_bq = ModuleType("google.cloud.bigquery")
    fake_bq.ScalarQueryParameter = lambda n, t, v: ("SDK_SCALAR", n, t, v)  # type: ignore[attr-defined]
    fake_bq.ArrayQueryParameter = lambda n, t, v: ("SDK_ARRAY", n, t, v)  # type: ignore[attr-defined]
    fake_bq.QueryJobConfig = lambda query_parameters: {"sdk_params": query_parameters}  # type: ignore[attr-defined]

    fake_cloud = ModuleType("google.cloud")
    fake_cloud.bigquery = fake_bq  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "google.cloud", fake_cloud)
    monkeypatch.setitem(sys.modules, "google.cloud.bigquery", fake_bq)
    if "google" in sys.modules and sys.modules["google"] is not None:
        monkeypatch.setattr(sys.modules["google"], "cloud", fake_cloud, raising=False)
    else:
        fake_google = ModuleType("google")
        fake_google.cloud = fake_cloud  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "google", fake_google)

    built = build_query_job_config(
        [("scalar", "s", "STRING", "abc"), ("array", "a", "INT64", (1, 2))],
        require_sdk=True,
    )
    assert built == {"sdk_params": [("SDK_SCALAR", "s", "STRING", "abc"), ("SDK_ARRAY", "a", "INT64", [1, 2])]}

    with pytest.raises(ValueError):
        build_query_job_config([("struct", "x", "STRING", "y")])
