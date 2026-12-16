"""PostgreSQL RAG engines: Cloud SQL pgvector (HNSW ``halfvec``) and AlloyDB ScaNN.

Both engines are domain-agnostic, subclass :class:`rag_composer.engines.base.BaseRAGEngine`,
execute exclusively parameterized SQL inside explicit transactions with transaction-scoped
PostgreSQL Row-Level Security (``set_config(..., true)``), and load zero third-party packages
at import time. ``psycopg``, ``psycopg_pool``, ``google.genai``, and
``rag_composer.clients.ranking`` (``httpx``) are imported lazily only when live execution
requires them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
import inspect
import json
import math
import re
import threading
import time
from typing import Any, Callable, Generic, TypeVar

from rag_composer.core.acl import CallerAccessContext, acl_refusal_answer, acl_stage_metadata
from rag_composer.core.config import DEFAULT_EMBEDDING_MODEL, DEFAULT_GEMINI_MODEL
from rag_composer.core.models import BoundingBox, DocumentChunk, EngineFlags, EngineResult, TokenUsage
from rag_composer.core.pricing import PriceRegistry, rank_billed_counts
from rag_composer.core.telemetry import StageEmitter
from rag_composer.engines.base import BaseRAGEngine
from rag_composer.engines.common_stages import embed_query_stage, synthesize_stage
from rag_composer.engines.embeddings import embed_config
from rag_composer.engines.postgres_pool import (
    DEFAULT_RLS_SETTING_NAME,
    REDACTED_CONNINFO,
    PostgresPoolConfig,
    RlsConnectionPool,
    format_caller_groups_setting,
    normalize_caller_groups,
    redact_conninfo,
    validate_rls_group,
    validate_rls_setting_name,
)
from rag_composer.engines.synthesis import (
    GeminiSynthesizer,
    ModelSpecLike,
    SynthesisModelSpec,
    Synthesizer,
)

CLOUDSQL_LAYOUT_SOURCE = "cloudsql_pgvector"
CLOUDSQL_RETRIEVE_SERVICE = "Cloud SQL PostgreSQL 16 · pgvector 0.8.5 HNSW + GIN FTS (RRF)"
CLOUDSQL_DENSE_RETRIEVE_SERVICE = "Cloud SQL PostgreSQL 16 · pgvector 0.8.5 HNSW (Dense-Only)"
HNSW_DEFAULT_M = 16
HNSW_DEFAULT_EF_CONSTRUCTION = 64
HNSW_DEFAULT_EF_SEARCH = 40

ALLOYDB_LAYOUT_SOURCE = "alloydb_scann"
ALLOYDB_RETRIEVE_SERVICE = "AlloyDB for PostgreSQL · ScaNN ANN + GIN FTS (RRF)"
ALLOYDB_DENSE_RETRIEVE_SERVICE = "AlloyDB for PostgreSQL · ScaNN ANN (Dense-Only)"
SCANN_DEFAULT_NUM_LEAVES = 24
SCANN_DEFAULT_LEAVES_TO_SEARCH = 8

RRF_K = 60
DEFAULT_RANKING_MODEL = "semantic-ranker-default-004"
DEFAULT_ALLOWED_GROUPS: tuple[str, ...] = ("corp_all", "exec_admin")
PG_IDENT_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]{0,62}$")

_RANKING_HOST = "https://discoveryengine.googleapis.com"
_RANKING_CONFIG = "default_ranking_config"
_MAX_RECORD_TITLE_CHARS = 200
_MAX_RECORD_CONTENT_CHARS = 3600
_EMBEDDING_PREVIEW_DIMS = 4
_MAX_CONTEXT_CHUNK_CHARS = 2400
_MAX_QUERY_CHARS = 4000
_DEFAULT_PRICING = PriceRegistry()
_MISSING = object()


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def validate_pg_identifier(name: str, field_name: str = "table") -> str:
    """Strictly validate an unqualified PostgreSQL identifier (``[a-zA-Z_][a-zA-Z0-9_]{0,62}``)."""
    if not isinstance(name, str) or not PG_IDENT_RE.fullmatch(name):
        raise ValueError(
            f"Unsafe PostgreSQL identifier for {field_name}: {name!r}; expected [a-zA-Z_][a-zA-Z0-9_]{{0,62}}"
        )
    return name


def _quote_relation(table: str, schema: str | None = None) -> tuple[str, str]:
    table_ident = validate_pg_identifier(table, "table")
    if schema is None:
        return table_ident, f'"{table_ident}"'
    schema_ident = validate_pg_identifier(schema, "schema")
    return table_ident, f'"{schema_ident}"."{table_ident}"'


def format_pgvector_literal(values: Sequence[float]) -> str:
    """Format validated finite floats as a compact pgvector literal ``[v1,v2,...]``."""
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence) or not values:
        raise ValueError("query_vector must be a non-empty sequence of finite numbers")
    formatted: list[str] = []
    for raw in values:
        if not _is_finite_number(raw):
            raise ValueError(f"query_vector contains non-finite or non-numeric value: {raw!r}")
        formatted.append(f"{float(raw):.8g}")
    return "[" + ",".join(formatted) + "]"


def _format_default_groups_array(groups: Sequence[str]) -> str:
    if isinstance(groups, (str, bytes)) or not isinstance(groups, Sequence) or not groups:
        raise ValueError("default_allowed_groups must be a non-empty sequence of group identifiers")
    validated = [validate_rls_group(g) for g in groups]
    return "ARRAY[" + ", ".join(f"'{g}'" for g in validated) + "]"


def _build_base_table_and_rls_ddl(
    *,
    table: str,
    schema: str | None,
    vector_type_sql: str,
    rls_setting_name: str,
    default_allowed_groups: Sequence[str],
) -> tuple[str, str, tuple[str, ...]]:
    ident, quoted_tbl = _quote_relation(table, schema)
    setting = validate_rls_setting_name(rls_setting_name, field_name="rls_setting_name")
    groups_sql = _format_default_groups_array(default_allowed_groups)
    fts_idx = validate_pg_identifier(f"idx_{ident[:40]}_fts", "fts_index")
    sol_idx = validate_pg_identifier(f"idx_{ident[:40]}_tier_sol", "filter_index")
    acl_idx = validate_pg_identifier(f"idx_{ident[:40]}_acl", "acl_index")
    rls_policy = validate_pg_identifier(f"rls_{ident[:40]}_acl", "rls_policy")
    stmts = (
        f"""CREATE TABLE IF NOT EXISTS {quoted_tbl} (
    chunk_id TEXT PRIMARY KEY,
    tier_profile TEXT NOT NULL DEFAULT 'hybrid',
    solicitation_id TEXT NOT NULL,
    doc_name TEXT NOT NULL,
    doc_type TEXT NOT NULL DEFAULT 'SOLICITATION',
    element_type TEXT NOT NULL DEFAULT 'narrative_text',
    section_id TEXT,
    amendment_number INTEGER NOT NULL DEFAULT 0,
    effective_date TEXT,
    amends_section TEXT,
    page_number INTEGER NOT NULL DEFAULT 1,
    bbox_json JSONB,
    content TEXT NOT NULL,
    allowed_groups TEXT[] NOT NULL DEFAULT {groups_sql},
    embedding {vector_type_sql} NOT NULL
);""",
        f'CREATE INDEX IF NOT EXISTS "{sol_idx}" ON {quoted_tbl} (tier_profile, solicitation_id);',
        f'CREATE INDEX IF NOT EXISTS "{acl_idx}" ON {quoted_tbl} USING GIN (allowed_groups);',
        f"CREATE INDEX IF NOT EXISTS \"{fts_idx}\" ON {quoted_tbl} USING GIN (to_tsvector('english', content));",
        f"ALTER TABLE {quoted_tbl} ENABLE ROW LEVEL SECURITY;",
        f"ALTER TABLE {quoted_tbl} FORCE ROW LEVEL SECURITY;",
        f'DROP POLICY IF EXISTS "{rls_policy}" ON {quoted_tbl};',
        f"""CREATE POLICY "{rls_policy}" ON {quoted_tbl} FOR SELECT
USING (
    COALESCE(current_setting('{setting}', true), '') = ''
    OR allowed_groups && string_to_array(current_setting('{setting}', true), ',')
);""",
    )
    return ident, quoted_tbl, stmts


def build_cloudsql_pgvector_ddl(
    *,
    table: str = "document_chunks",
    schema: str | None = None,
    vector_dim: int = 3072,
    hnsw_m: int = HNSW_DEFAULT_M,
    hnsw_ef_construction: int = HNSW_DEFAULT_EF_CONSTRUCTION,
    rls_setting_name: str = DEFAULT_RLS_SETTING_NAME,
    default_allowed_groups: Sequence[str] = DEFAULT_ALLOWED_GROUPS,
) -> tuple[str, ...]:
    """Return DDL initializing ``vector``, ``halfvec`` table, GIN FTS, RLS policy, and final HNSW index."""
    if not _is_strict_int(vector_dim) or not 1 <= vector_dim <= 4000:
        raise ValueError("vector_dim must be in [1, 4000] for pgvector halfvec HNSW")
    if not _is_strict_int(hnsw_m) or not 4 <= hnsw_m <= 64:
        raise ValueError("hnsw_m must be in [4, 64]")
    if not _is_strict_int(hnsw_ef_construction) or not 16 <= hnsw_ef_construction <= 512:
        raise ValueError("hnsw_ef_construction must be in [16, 512]")
    ident, quoted_tbl, base_stmts = _build_base_table_and_rls_ddl(
        table=table,
        schema=schema,
        vector_type_sql=f"halfvec({vector_dim})",
        rls_setting_name=rls_setting_name,
        default_allowed_groups=default_allowed_groups,
    )
    hnsw_idx = validate_pg_identifier(f"idx_{ident[:40]}_hnsw", "hnsw_index")
    return (
        "CREATE EXTENSION IF NOT EXISTS vector;",
        *base_stmts,
        (
            f'CREATE INDEX IF NOT EXISTS "{hnsw_idx}" ON {quoted_tbl} '
            f"USING hnsw (embedding halfvec_cosine_ops) WITH (m = {hnsw_m}, ef_construction = {hnsw_ef_construction});"
        ),
    )


def build_alloydb_scann_ddl(
    *,
    table: str = "document_chunks",
    schema: str | None = None,
    vector_dim: int = 3072,
    num_leaves: int = SCANN_DEFAULT_NUM_LEAVES,
    rls_setting_name: str = DEFAULT_RLS_SETTING_NAME,
    default_allowed_groups: Sequence[str] = DEFAULT_ALLOWED_GROUPS,
) -> tuple[str, ...]:
    """Return DDL initializing ``vector`` + ``alloydb_scann``, table, GIN FTS, RLS, and final ScaNN index."""
    if not _is_strict_int(vector_dim) or not 1 <= vector_dim <= 8192:
        raise ValueError("vector_dim must be in [1, 8192]")
    if not _is_strict_int(num_leaves) or not 1 <= num_leaves <= 10000:
        raise ValueError("num_leaves must be in [1, 10000]")
    ident, quoted_tbl, base_stmts = _build_base_table_and_rls_ddl(
        table=table,
        schema=schema,
        vector_type_sql=f"vector({vector_dim})",
        rls_setting_name=rls_setting_name,
        default_allowed_groups=default_allowed_groups,
    )
    scann_idx = validate_pg_identifier(f"idx_{ident[:40]}_scann", "scann_index")
    return (
        "CREATE EXTENSION IF NOT EXISTS vector;",
        "CREATE EXTENSION IF NOT EXISTS alloydb_scann;",
        *base_stmts,
        (
            f'CREATE INDEX IF NOT EXISTS "{scann_idx}" ON {quoted_tbl} '
            f"USING scann (embedding cosine) WITH (num_leaves = {num_leaves});"
        ),
    )


def _validate_search_bounds(candidate_k: int, rrf_k: int | None = None) -> None:
    if not _is_strict_int(candidate_k) or not 1 <= candidate_k <= 100:
        raise ValueError("candidate_k must be an integer in [1, 100]")
    if rrf_k is not None and (not _is_strict_int(rrf_k) or rrf_k < 1):
        raise ValueError("rrf_k must be an integer >= 1")


def _build_where_clauses(
    *,
    alias_prefix: str,
    solicitation_filter: str | None,
    caller_groups: Sequence[str] | None,
    tier_profile_filter: str | None,
) -> tuple[str, dict[str, Any]]:
    if solicitation_filter is not None and not isinstance(solicitation_filter, str):
        raise TypeError("solicitation_filter must be a string or None")
    if tier_profile_filter is not None and (not isinstance(tier_profile_filter, str) or not tier_profile_filter.strip()):
        raise ValueError("tier_profile_filter must be a non-empty string or None")
    groups = normalize_caller_groups(caller_groups)
    clauses: list[str] = []
    params: dict[str, Any] = {}
    if tier_profile_filter is not None:
        clauses.append(f"{alias_prefix}tier_profile = %(tier_profile)s")
        params["tier_profile"] = tier_profile_filter.strip()
    if solicitation_filter and solicitation_filter.strip():
        clauses.append(f"{alias_prefix}solicitation_id = %(solicitation_id)s")
        params["solicitation_id"] = solicitation_filter.strip()
    if groups:
        clauses.append(f"{alias_prefix}allowed_groups && %(caller_groups)s::text[]")
        params["caller_groups"] = list(groups)
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else "WHERE TRUE"
    return where_sql, params


def _build_hybrid_search_sql(
    *,
    table: str,
    schema: str | None,
    vector_cast: str,
    query_vector: Sequence[float],
    query_text: str,
    candidate_k: int,
    solicitation_filter: str | None,
    rrf_k: int,
    caller_groups: Sequence[str] | None,
    tier_profile_filter: str | None,
) -> tuple[str, dict[str, Any]]:
    _, quoted_tbl = _quote_relation(table, schema)
    if not isinstance(query_text, str) or not query_text.strip():
        raise ValueError("query_text must be a non-empty string")
    _validate_search_bounds(candidate_k, rrf_k)
    where_sql, filter_params = _build_where_clauses(
        alias_prefix="",
        solicitation_filter=solicitation_filter,
        caller_groups=caller_groups,
        tier_profile_filter=tier_profile_filter,
    )
    sql_text = f"""WITH vec_leg AS (
    SELECT
        chunk_id,
        (embedding <=> %(query_vector)s::{vector_cast}) AS vec_distance,
        ROW_NUMBER() OVER (ORDER BY embedding <=> %(query_vector)s::{vector_cast} ASC, chunk_id ASC) AS vec_rank
    FROM {quoted_tbl}
    {where_sql}
    ORDER BY embedding <=> %(query_vector)s::{vector_cast} ASC
    LIMIT %(candidate_k)s
),
lex_leg AS (
    SELECT
        chunk_id,
        ts_rank_cd(to_tsvector('english', content), websearch_to_tsquery('english', %(query_text)s)) AS lex_score,
        ROW_NUMBER() OVER (
            ORDER BY ts_rank_cd(to_tsvector('english', content), websearch_to_tsquery('english', %(query_text)s)) DESC,
            chunk_id ASC
        ) AS lex_rank
    FROM {quoted_tbl}
    {where_sql}
      AND to_tsvector('english', content) @@ websearch_to_tsquery('english', %(query_text)s)
    ORDER BY ts_rank_cd(to_tsvector('english', content), websearch_to_tsquery('english', %(query_text)s)) DESC, chunk_id ASC
    LIMIT %(candidate_k)s
),
fused AS (
    SELECT
        COALESCE(v.chunk_id, l.chunk_id) AS chunk_id,
        v.vec_distance,
        v.vec_rank,
        l.lex_score,
        l.lex_rank,
        (COALESCE(1.0 / (%(rrf_k)s + v.vec_rank), 0.0) + COALESCE(1.0 / (%(rrf_k)s + l.lex_rank), 0.0)) AS rrf_score
    FROM vec_leg v
    FULL OUTER JOIN lex_leg l ON v.chunk_id = l.chunk_id
)
SELECT
    c.chunk_id,
    c.doc_name,
    c.solicitation_id,
    c.doc_type,
    c.page_number,
    c.section_id,
    c.content,
    c.element_type,
    c.amendment_number,
    c.effective_date,
    c.amends_section,
    c.bbox_json,
    f.vec_distance,
    f.vec_rank,
    f.lex_score,
    f.lex_rank,
    f.rrf_score
FROM fused f
JOIN {quoted_tbl} c ON c.chunk_id = f.chunk_id
ORDER BY f.rrf_score DESC, COALESCE(f.vec_rank, 9999) ASC, c.chunk_id ASC
LIMIT %(candidate_k)s;"""
    params: dict[str, Any] = {
        "query_vector": format_pgvector_literal(query_vector),
        "query_text": query_text.strip(),
        "candidate_k": candidate_k,
        "rrf_k": rrf_k,
        **filter_params,
    }
    return sql_text, params


def _build_vector_search_sql(
    *,
    table: str,
    schema: str | None,
    vector_cast: str,
    query_vector: Sequence[float],
    candidate_k: int,
    solicitation_filter: str | None,
    caller_groups: Sequence[str] | None,
    tier_profile_filter: str | None,
) -> tuple[str, dict[str, Any]]:
    _, quoted_tbl = _quote_relation(table, schema)
    _validate_search_bounds(candidate_k)
    where_sql, filter_params = _build_where_clauses(
        alias_prefix="c.",
        solicitation_filter=solicitation_filter,
        caller_groups=caller_groups,
        tier_profile_filter=tier_profile_filter,
    )
    sql_text = f"""SELECT
    c.chunk_id,
    c.doc_name,
    c.solicitation_id,
    c.doc_type,
    c.page_number,
    c.section_id,
    c.content,
    c.element_type,
    c.amendment_number,
    c.effective_date,
    c.amends_section,
    c.bbox_json,
    (c.embedding <=> %(query_vector)s::{vector_cast}) AS vec_distance,
    ROW_NUMBER() OVER (ORDER BY c.embedding <=> %(query_vector)s::{vector_cast} ASC, c.chunk_id ASC) AS vec_rank,
    CAST(NULL AS DOUBLE PRECISION) AS lex_score,
    CAST(NULL AS BIGINT) AS lex_rank,
    (1.0 - (c.embedding <=> %(query_vector)s::{vector_cast})) AS rrf_score
FROM {quoted_tbl} c
{where_sql}
ORDER BY c.embedding <=> %(query_vector)s::{vector_cast} ASC, c.chunk_id ASC
LIMIT %(candidate_k)s;"""
    params: dict[str, Any] = {
        "query_vector": format_pgvector_literal(query_vector),
        "candidate_k": candidate_k,
        **filter_params,
    }
    return sql_text, params


def build_cloudsql_hybrid_search_sql(
    *,
    table: str,
    query_vector: Sequence[float],
    query_text: str,
    candidate_k: int = 25,
    solicitation_filter: str | None = None,
    rrf_k: int = RRF_K,
    caller_groups: Sequence[str] | None = None,
    schema: str | None = None,
    tier_profile_filter: str | None = "hybrid",
) -> tuple[str, dict[str, Any]]:
    """Build parameterized Cloud SQL pgvector ``halfvec`` HNSW cosine + GIN FTS RRF SQL."""
    return _build_hybrid_search_sql(
        table=table,
        schema=schema,
        vector_cast="halfvec",
        query_vector=query_vector,
        query_text=query_text,
        candidate_k=candidate_k,
        solicitation_filter=solicitation_filter,
        rrf_k=rrf_k,
        caller_groups=caller_groups,
        tier_profile_filter=tier_profile_filter,
    )


def build_cloudsql_vector_search_sql(
    *,
    table: str,
    query_vector: Sequence[float],
    candidate_k: int = 25,
    solicitation_filter: str | None = None,
    caller_groups: Sequence[str] | None = None,
    schema: str | None = None,
    tier_profile_filter: str | None = "hybrid",
) -> tuple[str, dict[str, Any]]:
    """Build parameterized dense-only Cloud SQL pgvector ``halfvec`` HNSW cosine SQL."""
    return _build_vector_search_sql(
        table=table,
        schema=schema,
        vector_cast="halfvec",
        query_vector=query_vector,
        candidate_k=candidate_k,
        solicitation_filter=solicitation_filter,
        caller_groups=caller_groups,
        tier_profile_filter=tier_profile_filter,
    )


def build_alloydb_hybrid_search_sql(
    *,
    table: str,
    query_vector: Sequence[float],
    query_text: str,
    candidate_k: int = 25,
    solicitation_filter: str | None = None,
    rrf_k: int = RRF_K,
    caller_groups: Sequence[str] | None = None,
    schema: str | None = None,
    tier_profile_filter: str | None = "hybrid",
) -> tuple[str, dict[str, Any]]:
    """Build parameterized AlloyDB ScaNN cosine + GIN FTS RRF SQL."""
    return _build_hybrid_search_sql(
        table=table,
        schema=schema,
        vector_cast="vector",
        query_vector=query_vector,
        query_text=query_text,
        candidate_k=candidate_k,
        solicitation_filter=solicitation_filter,
        rrf_k=rrf_k,
        caller_groups=caller_groups,
        tier_profile_filter=tier_profile_filter,
    )


def build_alloydb_vector_search_sql(
    *,
    table: str,
    query_vector: Sequence[float],
    candidate_k: int = 25,
    solicitation_filter: str | None = None,
    caller_groups: Sequence[str] | None = None,
    schema: str | None = None,
    tier_profile_filter: str | None = "hybrid",
) -> tuple[str, dict[str, Any]]:
    """Build parameterized dense-only AlloyDB ScaNN cosine SQL."""
    return _build_vector_search_sql(
        table=table,
        schema=schema,
        vector_cast="vector",
        query_vector=query_vector,
        candidate_k=candidate_k,
        solicitation_filter=solicitation_filter,
        caller_groups=caller_groups,
        tier_profile_filter=tier_profile_filter,
    )


@dataclass(frozen=True)
class PreparedQuery:
    """Normalized query text and any deterministic acronym expansions applied."""

    original: str
    prepared: str
    expansions: tuple[tuple[str, str], ...] = ()

    def payload(self) -> dict[str, Any]:
        return {
            "original_query": self.original,
            "prepared_query": self.prepared,
            "expansions": [{"term": term, "expansion": expansion} for term, expansion in self.expansions],
        }


def prepare_query(
    query: str,
    *,
    acronyms: Mapping[str, str] | Sequence[tuple[str, str]] = (),
) -> PreparedQuery:
    """Normalize whitespace and optionally expand caller-supplied whole-token acronyms."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if len(query) > _MAX_QUERY_CHARS:
        raise ValueError(f"query exceeds {_MAX_QUERY_CHARS} character bound")
    original = " ".join(query.split())
    pairs = list(acronyms.items()) if isinstance(acronyms, Mapping) else list(acronyms)
    found: list[tuple[str, str]] = []
    for term, expansion in pairs:
        pattern = re.compile(rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z])")
        if pattern.search(original):
            found.append((term, expansion))
    if not found:
        return PreparedQuery(original=original, prepared=original, expansions=())
    glossary = "; ".join(f"{term} = {expansion}" for term, expansion in found)
    return PreparedQuery(original=original, prepared=f"{original} ({glossary})", expansions=tuple(found))


@dataclass(frozen=True)
class HybridCandidate:
    """One fused retrieval row: the chunk plus per-leg ranks and scores."""

    chunk: DocumentChunk
    rrf_rank: int
    rrf_score: float
    vector_rank: int | None
    lexical_rank: int | None
    vector_distance: float | None
    lexical_score: int | None

    def summary(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk.chunk_id,
            "doc_name": self.chunk.doc_name,
            "page_number": self.chunk.page_number,
            "section_id": self.chunk.section_id,
            "vector_rank": self.vector_rank,
            "lexical_rank": self.lexical_rank,
            "vector_distance": self.vector_distance,
            "rrf_score": self.rrf_score,
        }


@dataclass(frozen=True)
class RerankedCandidate:
    """One candidate after cross-encoder reranking."""

    candidate: HybridCandidate
    rerank_rank: int
    rerank_score: float

    def summary(self) -> dict[str, Any]:
        cand = self.candidate
        return {
            "chunk_id": cand.chunk.chunk_id,
            "doc_name": cand.chunk.doc_name,
            "page_number": cand.chunk.page_number,
            "rrf_rank": cand.rrf_rank,
            "rrf_score": cand.rrf_score,
            "rerank_rank": self.rerank_rank,
            "rerank_score": self.rerank_score,
        }


@dataclass(frozen=True)
class _FallbackRankRecord:
    id: str
    title: str
    content: str
    content_truncated: bool = False

    def to_body(self) -> dict[str, str]:
        return {"id": self.id, "title": self.title, "content": self.content}


def _make_rank_record(record_id: str, title: str, content: str) -> Any:
    try:
        from rag_composer.clients.ranking import make_record
    except ImportError:
        clean_title = " ".join(str(title or "").split())[:_MAX_RECORD_TITLE_CHARS]
        body = str(content or "").strip()
        if not body:
            raise ValueError(f"record {record_id} has empty content")
        return _FallbackRankRecord(
            id=record_id,
            title=clean_title,
            content=body[:_MAX_RECORD_CONTENT_CHARS],
            content_truncated=len(body) > _MAX_RECORD_CONTENT_CHARS,
        )
    return make_record(record_id, title, content)


def build_rank_records(candidates: Sequence[HybridCandidate]) -> list[Any]:
    """Convert retrieved candidates into bounded Ranking API records."""
    records: list[Any] = []
    for cand in candidates:
        chunk = cand.chunk
        title = f"{chunk.doc_name} {chunk.section_id}" if chunk.section_id else chunk.doc_name
        records.append(_make_rank_record(chunk.chunk_id, title, chunk.content))
    return records


def apply_rank_scores(
    candidates: Sequence[HybridCandidate],
    scores: Sequence[tuple[str, float]],
) -> list[RerankedCandidate]:
    """Order ``candidates`` by ``scores`` (``(chunk_id, score)``); fail loud on unknown IDs."""
    by_id = {cand.chunk.chunk_id: cand for cand in candidates}
    out: list[RerankedCandidate] = []
    for idx, (rid, score) in enumerate(scores, start=1):
        if rid not in by_id:
            raise ValueError(f"Ranking API returned unknown candidate id {rid!r}")
        out.append(RerankedCandidate(candidate=by_id[rid], rerank_rank=idx, rerank_score=round(float(score), 6)))
    return out


def rows_to_candidates(
    rows: Sequence[Mapping[str, Any]],
    *,
    tier_profile: str,
    layout_source: str,
) -> list[HybridCandidate]:
    """Map PostgreSQL retrieval result rows to :class:`HybridCandidate` objects."""
    out: list[HybridCandidate] = []
    for idx, row in enumerate(rows, start=1):
        page_num = max(1, int(row.get("page_number") or 1))
        rrf_score = round(float(row.get("rrf_score") or 0.0), 6)
        raw_bbox = row.get("bbox_json")
        if isinstance(raw_bbox, str) and raw_bbox.strip():
            raw_bbox = json.loads(raw_bbox)
        bbox = (
            BoundingBox(
                page=int(raw_bbox.get("page", page_num)),
                x0=float(raw_bbox.get("x0", 0.0)),
                y0=float(raw_bbox.get("y0", 0.0)),
                x1=float(raw_bbox.get("x1", 1.0)),
                y1=float(raw_bbox.get("y1", 1.0)),
            )
            if isinstance(raw_bbox, dict)
            else BoundingBox(page=page_num, x0=0.0, y0=0.0, x1=1.0, y1=1.0)
        )
        is_subpage = isinstance(raw_bbox, dict) and not (
            bbox.x0 <= 0.0 and bbox.y0 <= 0.0 and bbox.x1 >= 1.0 and bbox.y1 >= 1.0
        )
        chunk = DocumentChunk(
            chunk_id=str(row["chunk_id"]),
            tier_profile=tier_profile,
            solicitation_id=str(row.get("solicitation_id") or ""),
            doc_name=str(row.get("doc_name") or "unknown.pdf"),
            doc_type=str(row.get("doc_type") or "DOCUMENT"),
            element_type=str(row.get("element_type") or "narrative_text"),
            section_id=str(row["section_id"]) if row.get("section_id") else None,
            amendment_number=int(row.get("amendment_number") or 0),
            effective_date=str(row["effective_date"]) if row.get("effective_date") else None,
            amends_section=str(row["amends_section"]) if row.get("amends_section") else None,
            page_number=page_num,
            bbox=bbox,
            content=str(row["content"]),
            score=rrf_score,
            layout_source=layout_source,
            bbox_source="pdf_text_layer" if is_subpage else "page",
        )
        vec_rank = int(row["vec_rank"]) if row.get("vec_rank") is not None else None
        lex_rank = int(row["lex_rank"]) if row.get("lex_rank") is not None else None
        vec_dist = round(float(row["vec_distance"]), 6) if row.get("vec_distance") is not None else None
        lex_score = round(float(row["lex_score"]), 6) if row.get("lex_score") is not None else None
        out.append(
            HybridCandidate(
                chunk=chunk,
                rrf_rank=idx,
                rrf_score=rrf_score,
                vector_rank=vec_rank,
                lexical_rank=lex_rank,
                vector_distance=vec_dist,
                lexical_score=int(round(lex_score * 1000)) if lex_score is not None else None,
            )
        )
    return out


def _validate_common_engine_config(cfg: Any) -> None:
    validate_pg_identifier(cfg.table, "table")
    if cfg.schema is not None:
        validate_pg_identifier(cfg.schema, "schema")
    if not isinstance(cfg.conninfo, str) or "\x00" in cfg.conninfo:
        raise ValueError("conninfo must be a string without NUL bytes")
    if not isinstance(cfg.project_id, str):
        raise TypeError("project_id must be a string")
    if not isinstance(cfg.genai_location, str) or not cfg.genai_location.strip():
        raise ValueError("genai_location must be a non-empty string")
    if not isinstance(cfg.embedding_model, str) or not cfg.embedding_model.strip():
        raise ValueError("embedding_model must be a non-empty string")
    if not isinstance(cfg.synthesis_model, str) or not cfg.synthesis_model.strip():
        raise ValueError("synthesis_model must be a non-empty string")
    if not isinstance(cfg.thinking_level, str) or not cfg.thinking_level.strip():
        raise ValueError("thinking_level must be a non-empty string")
    _validate_search_bounds(cfg.candidate_k, cfg.rrf_k)
    if not isinstance(cfg.dense_only, bool) or not isinstance(cfg.enable_rerank, bool):
        raise TypeError("dense_only and enable_rerank must be booleans")
    if not isinstance(cfg.reranker_model, str) or not cfg.reranker_model.strip():
        raise ValueError("reranker_model must be a non-empty string")
    if not _is_strict_int(cfg.rerank_top_n) or not 1 <= cfg.rerank_top_n <= cfg.candidate_k:
        raise ValueError(f"rerank_top_n must be an integer in [1, {cfg.candidate_k}], got {cfg.rerank_top_n!r}")
    if not _is_finite_number(cfg.ranking_timeout_seconds) or float(cfg.ranking_timeout_seconds) <= 0.0:
        raise ValueError("ranking_timeout_seconds must be a finite number > 0")
    validate_rls_setting_name(cfg.rls_setting_name, field_name="rls_setting_name")
    if cfg.tier_profile_filter is not None and (
        not isinstance(cfg.tier_profile_filter, str) or not cfg.tier_profile_filter.strip()
    ):
        raise ValueError("tier_profile_filter must be a non-empty string or None")
    if not isinstance(cfg.acronym_expansions, tuple) or any(
        not isinstance(item, tuple)
        or len(item) != 2
        or not isinstance(item[0], str)
        or not item[0]
        or not isinstance(item[1], str)
        or not item[1]
        for item in cfg.acronym_expansions
    ):
        raise ValueError("acronym_expansions must be a tuple of (term, expansion) non-empty string pairs")
    if not isinstance(cfg.raise_on_empty_unrestricted, bool) or not isinstance(cfg.use_pool, bool):
        raise TypeError("raise_on_empty_unrestricted and use_pool must be booleans")
    if not _is_strict_int(cfg.pool_min_size) or cfg.pool_min_size < 0:
        raise ValueError(f"pool_min_size must be an integer >= 0, got {cfg.pool_min_size!r}")
    if not _is_strict_int(cfg.pool_max_size) or cfg.pool_max_size < max(1, cfg.pool_min_size):
        raise ValueError(f"pool_max_size must be >= max(1, pool_min_size), got {cfg.pool_max_size!r}")
    for field_name in ("pool_timeout", "pool_max_idle", "pool_max_lifetime"):
        val = getattr(cfg, field_name)
        if not _is_finite_number(val) or float(val) <= 0.0:
            raise ValueError(f"{field_name} must be a finite number > 0, got {val!r}")
    if not _is_strict_int(cfg.statement_timeout_ms) or cfg.statement_timeout_ms < 1:
        raise ValueError("statement_timeout_ms must be an integer >= 1")
    if cfg.synthesis_instruction is not None and (
        not isinstance(cfg.synthesis_instruction, str) or not cfg.synthesis_instruction.strip()
    ):
        raise ValueError("synthesis_instruction must be a non-empty string or None")


def _common_to_pool_config(cfg: Any) -> PostgresPoolConfig:
    return PostgresPoolConfig(
        conninfo=cfg.conninfo,
        min_size=cfg.pool_min_size,
        max_size=cfg.pool_max_size,
        timeout=float(cfg.pool_timeout),
        max_idle=float(cfg.pool_max_idle),
        max_lifetime=float(cfg.pool_max_lifetime),
        statement_timeout_ms=cfg.statement_timeout_ms,
        rls_setting_name=cfg.rls_setting_name,
        autocommit=False,
    )


def _common_config_dict(cfg: Any) -> dict[str, Any]:
    return {
        "table": cfg.table,
        "schema": cfg.schema,
        "conninfo": REDACTED_CONNINFO if cfg.conninfo else "",
        "project_id": cfg.project_id,
        "genai_location": cfg.genai_location,
        "embedding_model": cfg.embedding_model,
        "synthesis_model": cfg.synthesis_model,
        "thinking_level": cfg.thinking_level,
        "vector_dim": cfg.vector_dim,
        "candidate_k": cfg.candidate_k,
        "rrf_k": cfg.rrf_k,
        "dense_only": cfg.dense_only,
        "enable_rerank": cfg.enable_rerank,
        "reranker_model": cfg.reranker_model,
        "rerank_top_n": cfg.rerank_top_n,
        "ranking_timeout_seconds": float(cfg.ranking_timeout_seconds),
        "rls_setting_name": cfg.rls_setting_name,
        "tier_profile_filter": cfg.tier_profile_filter,
        "acronym_expansions": list(cfg.acronym_expansions),
        "raise_on_empty_unrestricted": cfg.raise_on_empty_unrestricted,
        "pool_min_size": cfg.pool_min_size,
        "pool_max_size": cfg.pool_max_size,
        "pool_timeout": float(cfg.pool_timeout),
        "pool_max_idle": float(cfg.pool_max_idle),
        "pool_max_lifetime": float(cfg.pool_max_lifetime),
        "statement_timeout_ms": cfg.statement_timeout_ms,
        "use_pool": cfg.use_pool,
        "synthesis_instruction": cfg.synthesis_instruction,
    }


@dataclass(frozen=True)
class CloudSQLPgvectorConfig:
    """Immutable, domain-agnostic configuration for :class:`CloudSQLPgvectorEngine`."""

    table: str = "document_chunks"
    schema: str | None = None
    conninfo: str = field(default="", repr=False)
    project_id: str = ""
    genai_location: str = "global"
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    synthesis_model: str = DEFAULT_GEMINI_MODEL
    thinking_level: str = "HIGH"
    vector_dim: int = 3072
    hnsw_m: int = HNSW_DEFAULT_M
    hnsw_ef_construction: int = HNSW_DEFAULT_EF_CONSTRUCTION
    hnsw_ef_search: int = HNSW_DEFAULT_EF_SEARCH
    candidate_k: int = 25
    rrf_k: int = RRF_K
    dense_only: bool = False
    enable_rerank: bool = True
    reranker_model: str = DEFAULT_RANKING_MODEL
    rerank_top_n: int = 5
    ranking_timeout_seconds: float = 30.0
    rls_setting_name: str = DEFAULT_RLS_SETTING_NAME
    tier_profile_filter: str | None = "hybrid"
    acronym_expansions: tuple[tuple[str, str], ...] = ()
    raise_on_empty_unrestricted: bool = True
    pool_min_size: int = 0
    pool_max_size: int = 8
    pool_timeout: float = 15.0
    pool_max_idle: float = 300.0
    pool_max_lifetime: float = 1800.0
    statement_timeout_ms: int = 30_000
    use_pool: bool = True
    synthesis_instruction: str | None = None

    def __post_init__(self) -> None:
        _validate_common_engine_config(self)
        if not _is_strict_int(self.vector_dim) or not 1 <= self.vector_dim <= 4000:
            raise ValueError("vector_dim must be in [1, 4000] for pgvector halfvec HNSW")
        if not _is_strict_int(self.hnsw_m) or not 4 <= self.hnsw_m <= 64:
            raise ValueError("hnsw_m must be in [4, 64]")
        if not _is_strict_int(self.hnsw_ef_construction) or not 16 <= self.hnsw_ef_construction <= 512:
            raise ValueError("hnsw_ef_construction must be in [16, 512]")
        if not _is_strict_int(self.hnsw_ef_search) or not 1 <= self.hnsw_ef_search <= 1000:
            raise ValueError("hnsw_ef_search must be in [1, 1000]")

    def to_pool_config(self) -> PostgresPoolConfig:
        """Build a fail-closed :class:`PostgresPoolConfig` (``autocommit=False``) from this config."""
        return _common_to_pool_config(self)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration with ``conninfo`` redacted."""
        out = _common_config_dict(self)
        out.update(
            {
                "hnsw_m": self.hnsw_m,
                "hnsw_ef_construction": self.hnsw_ef_construction,
                "hnsw_ef_search": self.hnsw_ef_search,
            }
        )
        return out

    def model_dump(self) -> dict[str, Any]:
        """Alias for :meth:`to_dict`."""
        return self.to_dict()


@dataclass(frozen=True)
class AlloyDBScannConfig:
    """Immutable, domain-agnostic configuration for :class:`AlloyDBScannEngine`."""

    table: str = "document_chunks"
    schema: str | None = None
    conninfo: str = field(default="", repr=False)
    project_id: str = ""
    genai_location: str = "global"
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    synthesis_model: str = DEFAULT_GEMINI_MODEL
    thinking_level: str = "HIGH"
    vector_dim: int = 3072
    num_leaves: int = SCANN_DEFAULT_NUM_LEAVES
    num_leaves_to_search: int = SCANN_DEFAULT_LEAVES_TO_SEARCH
    candidate_k: int = 25
    rrf_k: int = RRF_K
    dense_only: bool = False
    enable_rerank: bool = True
    reranker_model: str = DEFAULT_RANKING_MODEL
    rerank_top_n: int = 5
    ranking_timeout_seconds: float = 30.0
    rls_setting_name: str = DEFAULT_RLS_SETTING_NAME
    tier_profile_filter: str | None = "hybrid"
    acronym_expansions: tuple[tuple[str, str], ...] = ()
    raise_on_empty_unrestricted: bool = True
    pool_min_size: int = 0
    pool_max_size: int = 8
    pool_timeout: float = 15.0
    pool_max_idle: float = 300.0
    pool_max_lifetime: float = 1800.0
    statement_timeout_ms: int = 30_000
    use_pool: bool = True
    synthesis_instruction: str | None = None

    def __post_init__(self) -> None:
        _validate_common_engine_config(self)
        if not _is_strict_int(self.vector_dim) or not 1 <= self.vector_dim <= 8192:
            raise ValueError("vector_dim must be in [1, 8192]")
        if not _is_strict_int(self.num_leaves) or not 1 <= self.num_leaves <= 10000:
            raise ValueError("num_leaves must be in [1, 10000]")
        if not _is_strict_int(self.num_leaves_to_search) or not 1 <= self.num_leaves_to_search <= 10000:
            raise ValueError("num_leaves_to_search must be in [1, 10000]")

    def to_pool_config(self) -> PostgresPoolConfig:
        """Build a fail-closed :class:`PostgresPoolConfig` (``autocommit=False``) from this config."""
        return _common_to_pool_config(self)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration with ``conninfo`` redacted."""
        out = _common_config_dict(self)
        out.update(
            {
                "num_leaves": self.num_leaves,
                "num_leaves_to_search": self.num_leaves_to_search,
            }
        )
        return out

    def model_dump(self) -> dict[str, Any]:
        """Alias for :meth:`to_dict`."""
        return self.to_dict()


def _import_psycopg() -> Any:
    try:
        import psycopg
    except ImportError as exc:
        raise ModuleNotFoundError(
            "PostgreSQL live execution requires the [pgvector] extra: pip install 'rag-composer[pgvector]'",
            name="psycopg",
        ) from exc
    return psycopg


def _import_genai() -> Any:
    try:
        from google import genai
    except ImportError as exc:
        raise ModuleNotFoundError(
            "PostgreSQL engines require the [vertex] extra for default embeddings/synthesis: "
            "pip install 'rag-composer[vertex]'",
            name="google.genai",
        ) from exc
    return genai


def _import_ranking_client_cls() -> Any:
    try:
        from rag_composer.clients.ranking import RankingClient
    except ImportError as exc:
        raise ModuleNotFoundError(
            "Default RankingClient requires the [gcp-rest] extra: pip install 'rag-composer[gcp-rest]'",
            name="httpx",
        ) from exc
    return RankingClient


def _call_conn_factory(factory: Callable[..., Any], config: Any) -> Any:
    sig = inspect.signature(factory)
    positional = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
    required = [p for p in positional if p.default is inspect.Parameter.empty]
    if not required and not positional and not has_varargs:
        return factory()
    if len(required) == 0:
        return factory()
    return factory(config)


def _column_names(description: Any) -> list[str]:
    if not description:
        return []
    return [col.name if hasattr(col, "name") else str(col[0]) for col in description]


def _redacted_ranking_endpoint(project_id: str) -> str:
    clean = project_id.strip() or "example-project"
    url = f"{_RANKING_HOST}/v1/projects/{clean}/locations/global/rankingConfigs/{_RANKING_CONFIG}:rank"
    if project_id.strip():
        return redact_conninfo(url, project_id=project_id.strip())
    return f"{_RANKING_HOST}/v1/projects/${{GCP_PROJECT_ID}}/locations/global/rankingConfigs/{_RANKING_CONFIG}:rank"


_CfgT = TypeVar("_CfgT", CloudSQLPgvectorConfig, AlloyDBScannConfig)


class _BasePostgresRAGEngine(BaseRAGEngine, Generic[_CfgT]):
    """Shared execution lifecycle for PostgreSQL-backed RAG engines."""

    stages: tuple[str, ...] = ("query_prep", "embed_query", "retrieve", "rerank", "synthesize", "evaluate")
    _dsn_placeholder: str = "postgresql://${POSTGRES_DSN}"
    _hybrid_label: str = ""
    _dense_label: str = ""
    _hybrid_service: str = ""
    _dense_service: str = ""
    _context_source: str = ""

    def __init__(
        self,
        config: _CfgT,
        *,
        pool: RlsConnectionPool | None = None,
        conn_factory: Callable[..., Any] | None = None,
        genai_client: Any | None = None,
        synthesizer: Synthesizer | None = None,
        ranking_client: Any | None = None,
        pricing: PriceRegistry | None = None,
        embed_config_factory: Callable[[str], Any] | None = None,
        synthesis_model: ModelSpecLike | None = None,
    ) -> None:
        super().__init__(config=config)
        self.config: _CfgT = config
        if pool is not None and conn_factory is not None:
            raise ValueError("Specify at most one of 'pool' or 'conn_factory'")
        if pool is not None and not isinstance(pool, RlsConnectionPool):
            raise TypeError("pool must be an RlsConnectionPool or None")
        if conn_factory is not None and not callable(conn_factory):
            raise TypeError("conn_factory must be callable or None")
        if synthesizer is not None and not isinstance(synthesizer, Synthesizer):
            raise TypeError("synthesizer must satisfy the Synthesizer protocol or be None")
        if pricing is not None and not isinstance(pricing, PriceRegistry):
            raise TypeError("pricing must be a PriceRegistry or None")
        if embed_config_factory is not None and not callable(embed_config_factory):
            raise TypeError("embed_config_factory must be callable or None")
        if synthesis_model is not None and not isinstance(synthesis_model, ModelSpecLike):
            raise TypeError("synthesis_model must satisfy ModelSpecLike or be None")

        self._pool: RlsConnectionPool | None = pool
        self._owns_pool = False
        self._conn_factory = conn_factory
        self._genai_client = genai_client
        self._synthesizer = synthesizer
        self._ranking_client = ranking_client
        self._pricing: PriceRegistry = pricing or _DEFAULT_PRICING
        self._embed_config_factory: Callable[[str], Any] = embed_config_factory or embed_config
        self.synthesis_model: ModelSpecLike = (
            synthesis_model
            or (synthesizer.spec if synthesizer is not None else None)
            or SynthesisModelSpec(id=config.synthesis_model, location=config.genai_location)
        )
        self._lock = threading.Lock()
        self._conn_lock = threading.Lock()

    def close(self) -> None:
        """Close the internally managed pool (never closes a caller-injected ``pool``)."""
        with self._lock:
            pool = self._pool if self._owns_pool else None
            if self._owns_pool:
                self._pool = None
                self._owns_pool = False
        if pool is not None:
            pool.close()

    def __enter__(self) -> _BasePostgresRAGEngine[_CfgT]:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _redact(self, message: str) -> str:
        pool_conninfo = self._pool.config.conninfo if self._pool is not None else ""
        text = redact_conninfo(message, self.config.conninfo, project_id=self.config.project_id)
        if pool_conninfo and pool_conninfo != self.config.conninfo:
            text = redact_conninfo(text, pool_conninfo, project_id=self.config.project_id)
        return text

    def _get_or_create_pool(self) -> RlsConnectionPool:
        if self._pool is not None:
            return self._pool
        with self._lock:
            if self._pool is None:
                if not self.config.conninfo.strip():
                    raise RuntimeError(
                        f"{self.engine_label} conninfo is not configured; provide config.conninfo, pool, or conn_factory"
                    )
                self._pool = RlsConnectionPool(self.config.to_pool_config())
                self._owns_pool = True
            return self._pool

    def _get_genai_client(self) -> Any:
        if self._genai_client is not None:
            return self._genai_client
        with self._lock:
            if self._genai_client is None:
                if not self.config.project_id.strip():
                    raise ValueError(
                        f"Specify config.project_id or inject genai_client for {self.engine_label}"
                    )
                genai = _import_genai()
                self._genai_client = genai.Client(
                    vertexai=True,
                    project=self.config.project_id.strip(),
                    location=self.config.genai_location,
                )
            return self._genai_client

    def _get_synthesizer(self, override: Synthesizer | None, spec: ModelSpecLike) -> Synthesizer:
        if override is not None:
            return override
        if self._synthesizer is not None:
            return self._synthesizer
        return GeminiSynthesizer(
            spec,
            project_id=self.config.project_id or None,
            thinking_level=self.config.thinking_level,
            genai_client=self._genai_client,
        )

    def _get_ranking_client(self) -> Any:
        if self._ranking_client is not None:
            return self._ranking_client
        with self._lock:
            if self._ranking_client is None:
                if not self.config.project_id.strip():
                    raise ValueError(
                        f"Specify config.project_id or inject ranking_client when enable_rerank=True for {self.engine_label}"
                    )
                ranking_cls = _import_ranking_client_cls()
                budget = float(self.config.ranking_timeout_seconds)
                self._ranking_client = ranking_cls(
                    project_id=self.config.project_id.strip(),
                    model=self.config.reranker_model,
                    attempt_timeout_seconds=budget,
                    budget_seconds=budget,
                )
            return self._ranking_client

    def _build_search_sql(
        self,
        *,
        vector: list[float],
        query_text: str,
        candidate_k: int,
        solicitation_filter: str | None,
        caller_groups: tuple[str, ...] | None,
        dense_only: bool,
    ) -> tuple[str, dict[str, Any]]:
        raise NotImplementedError

    def _tuning_statements(self, *, filtered: bool, has_acl: bool) -> list[tuple[str, tuple[Any, ...] | None]]:
        raise NotImplementedError

    def _tuning_stage_params(self, *, filtered: bool, has_acl: bool) -> dict[str, Any]:
        raise NotImplementedError

    def _index_type_label(self, *, dense_only: bool) -> str:
        raise NotImplementedError

    def _run_cursor_query(
        self,
        conn: Any,
        sql_text: str,
        params: dict[str, Any],
        *,
        filtered: bool,
        has_acl: bool,
        set_rls_locally: bool,
        caller_groups: tuple[str, ...] | None,
    ) -> list[dict[str, Any]]:
        with conn.cursor() as cur:
            if set_rls_locally:
                groups_value = format_caller_groups_setting(caller_groups)
                cur.execute(
                    "SELECT set_config(%s, %s, true);",
                    (self.config.rls_setting_name, groups_value),
                )
                cur.execute(
                    "SELECT set_config('statement_timeout', %s, true);",
                    (f"{self.config.statement_timeout_ms}ms",),
                )
            for stmt, stmt_params in self._tuning_statements(filtered=filtered, has_acl=has_acl):
                if stmt_params is None:
                    cur.execute(stmt)
                else:
                    cur.execute(stmt, stmt_params)
            cur.execute(sql_text, params)
            cols = _column_names(getattr(cur, "description", None))
            raw_rows = cur.fetchall()
        return [dict(zip(cols, row)) for row in raw_rows]

    def _execute_sql(
        self,
        sql_text: str,
        params: dict[str, Any],
        *,
        filtered: bool,
        caller_groups: tuple[str, ...] | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        has_acl = bool(caller_groups)
        try:
            t0 = time.perf_counter()
            if self._conn_factory is None and (self._pool is not None or self.config.use_pool):
                pool = self._get_or_create_pool()
                with pool.rls_transaction(caller_groups) as conn:
                    rows = self._run_cursor_query(
                        conn,
                        sql_text,
                        params,
                        filtered=filtered,
                        has_acl=has_acl,
                        set_rls_locally=False,
                        caller_groups=caller_groups,
                    )
            else:
                close_conn = False
                if self._conn_factory is not None:
                    conn = _call_conn_factory(self._conn_factory, self.config)
                else:
                    if not self.config.conninfo.strip():
                        raise RuntimeError(
                            f"{self.engine_label} conninfo is not configured; provide config.conninfo, pool, or conn_factory"
                        )
                    psycopg = _import_psycopg()
                    conn = psycopg.connect(self.config.conninfo, autocommit=False)
                    close_conn = True
                try:
                    with self._conn_lock:
                        if getattr(conn, "autocommit", _MISSING) is not False:
                            raise RuntimeError(
                                "conn_factory connection must have autocommit=False; SET LOCAL / set_config(..., true) "
                                "requires an explicit transaction"
                            )
                        tx_fn = getattr(conn, "transaction", None)
                        if callable(tx_fn):
                            with tx_fn():
                                rows = self._run_cursor_query(
                                    conn,
                                    sql_text,
                                    params,
                                    filtered=filtered,
                                    has_acl=has_acl,
                                    set_rls_locally=True,
                                    caller_groups=caller_groups,
                                )
                        else:
                            try:
                                rows = self._run_cursor_query(
                                    conn,
                                    sql_text,
                                    params,
                                    filtered=filtered,
                                    has_acl=has_acl,
                                    set_rls_locally=True,
                                    caller_groups=caller_groups,
                                )
                            except Exception:
                                conn.rollback()
                                raise
                            conn.commit()
                finally:
                    if close_conn:
                        conn.close()
            db_ms = max(1, int((time.perf_counter() - t0) * 1000))
        except ModuleNotFoundError:
            raise
        except Exception as exc:
            safe_msg = self._redact(str(exc))
            raise RuntimeError(f"{self.engine_label} query failed: {safe_msg}") from None
        return rows, db_ms

    async def _query_prep(self, query: str, emitter: StageEmitter) -> PreparedQuery:
        async with self.stage(
            emitter,
            "query_prep",
            label="Query preparation",
            service="Engine (local)",
            request={
                "query": query,
                "acronym_map": [{"term": t, "expansion": e} for t, e in self.config.acronym_expansions],
            },
        ) as ctx:
            prepared = prepare_query(query, acronyms=self.config.acronym_expansions)
            ctx.payload = prepared.payload()
        return prepared

    async def retrieve_candidates(
        self,
        vector: list[float],
        original_query: str,
        solicitation_filter: str | None,
        emitter: StageEmitter,
        *,
        candidate_k: int | None = None,
        caller_access: CallerAccessContext | None = None,
        dense_only: bool | None = None,
    ) -> list[HybridCandidate]:
        """Run the parameterized PostgreSQL retrieval query and emit the ``retrieve`` stage."""
        eff_k = self.config.candidate_k if candidate_k is None else candidate_k
        eff_dense = self.config.dense_only if dense_only is None else dense_only
        restricted = bool(caller_access and caller_access.is_restricted)
        caller_groups = caller_access.effective_groups if restricted and caller_access is not None else None
        filtered = bool(solicitation_filter and solicitation_filter.strip())
        sql_text, params = self._build_search_sql(
            vector=vector,
            query_text=original_query,
            candidate_k=eff_k,
            solicitation_filter=solicitation_filter,
            caller_groups=caller_groups,
            dense_only=eff_dense,
        )
        shown_params: dict[str, Any] = {
            "query_vector": {"dimensions": len(vector), "preview": vector[:_EMBEDDING_PREVIEW_DIMS]},
            "candidate_k": eff_k,
            **self._tuning_stage_params(filtered=filtered, has_acl=bool(caller_groups)),
        }
        if not eff_dense:
            shown_params["query_text"] = original_query
            shown_params["rrf_k"] = self.config.rrf_k
        if filtered and solicitation_filter is not None:
            shown_params["solicitation_id"] = solicitation_filter.strip()
        if caller_groups:
            shown_params["caller_groups"] = list(caller_groups)

        async with self.stage(
            emitter,
            "retrieve",
            label=self._dense_label if eff_dense else self._hybrid_label,
            service=self._dense_service if eff_dense else self._hybrid_service,
            request={
                "dsn": self._dsn_placeholder,
                "table": self.config.table,
                **({"schema": self.config.schema} if self.config.schema is not None else {}),
                "sql": sql_text,
                "parameters": shown_params,
            },
        ) as ctx:
            rows, db_ms = await self.blocking(
                self._execute_sql,
                sql_text,
                params,
                filtered=filtered,
                caller_groups=caller_groups,
            )
            candidates = rows_to_candidates(rows, tier_profile=self.tier_profile, layout_source=self.tier_profile)
            if not candidates and not restricted and self.config.raise_on_empty_unrestricted:
                raise RuntimeError(
                    f"{self.engine_label} table '{self.config.table}' returned 0 rows"
                )
            ctx.payload = {
                "table": self.config.table,
                "index_type": self._index_type_label(dense_only=eff_dense),
                "fusion": "dense_only" if eff_dense else f"RRF(k={self.config.rrf_k})",
                "candidate_k": eff_k,
                "rows_returned": len(candidates),
                "db_exec_ms": db_ms,
                "candidates": [cand.summary() for cand in candidates],
                **(
                    {**acl_stage_metadata(self.engine_id, caller_access), "acl_access_denied": len(candidates) == 0}
                    if restricted
                    else {}
                ),
            }
        return candidates

    _retrieve_candidates = retrieve_candidates

    async def _rerank(
        self,
        query: str,
        candidates: list[HybridCandidate],
        emitter: StageEmitter,
        *,
        top_n: int | None = None,
    ) -> list[RerankedCandidate]:
        requested_top_n = self.config.rerank_top_n if top_n is None else top_n
        if not _is_strict_int(requested_top_n) or requested_top_n < 1:
            raise ValueError(f"top_n must be an integer >= 1, got {requested_top_n!r}")
        eff_top_n = min(requested_top_n, len(candidates))
        client = self._get_ranking_client()
        records = build_rank_records(candidates)
        endpoint = _redacted_ranking_endpoint(self.config.project_id)
        async with self.stage(
            emitter,
            "rerank",
            label="Cross-encoder reranking",
            service=f"Discovery Engine Ranking API · {self.config.reranker_model}",
            request={
                "endpoint": endpoint,
                "model": self.config.reranker_model,
                "top_n": eff_top_n,
                "records_sent": len(records),
                "query": query,
            },
        ) as ctx:
            try:
                response = await self.blocking(client.rank, query, records, len(records))
            except ModuleNotFoundError:
                raise
            except Exception as exc:
                safe_msg = self._redact(str(exc))
                if safe_msg != str(exc):
                    raise RuntimeError(f"Ranking API call failed: {safe_msg}") from None
                raise
            ranked = apply_rank_scores(candidates, response.scores)
            counts = rank_billed_counts(len(records))
            ctx.payload = {
                "model": self.config.reranker_model,
                "candidates_in": len(candidates),
                "candidates_out": eff_top_n,
                "results": [item.summary() for item in ranked],
                "rank_api_ms": response.duration_ms,
                "attempts": response.attempts,
                "records_truncated": sum(1 for rec in records if rec.content_truncated),
                "billed_counts": counts,
                "cost_usd": self._pricing.rank_cost_usd(counts),
            }
        return ranked

    async def run_query(
        self,
        query: str,
        *,
        question_id: str | None = None,
        solicitation_filter: str | None = None,
        emitter: StageEmitter,
        caller_access: CallerAccessContext | None = None,
        synthesizer: Synthesizer | None = None,
        model_spec: ModelSpecLike | None = None,
        dense_only: bool | None = None,
        enable_rerank: bool | None = None,
        candidate_k: int | None = None,
        top_n: int | None = None,
    ) -> EngineResult:
        """Execute ``query_prep -> embed_query -> retrieve -> [rerank] -> synthesize``."""
        _ = question_id
        cleaned = self.validate_query_inputs(query, solicitation_filter)
        if synthesizer is not None and not isinstance(synthesizer, Synthesizer):
            raise TypeError("synthesizer must satisfy the Synthesizer protocol or be None")
        if model_spec is not None and not isinstance(model_spec, ModelSpecLike):
            raise TypeError("model_spec must satisfy ModelSpecLike or be None")
        resolved_spec = model_spec or (synthesizer.spec if synthesizer is not None else self.synthesis_model)
        eff_rerank = self.config.enable_rerank if enable_rerank is None else enable_rerank
        requested_top_n = self.config.rerank_top_n if top_n is None else top_n
        if not _is_strict_int(requested_top_n) or requested_top_n < 1:
            raise ValueError(f"top_n must be an integer >= 1, got {requested_top_n!r}")

        start = time.perf_counter()
        genai_client = self._get_genai_client()
        prepared = await self._query_prep(cleaned, emitter)
        vector, embedding_tokens = await embed_query_stage(
            self,
            prepared.prepared,
            genai_client,
            emitter,
            model=self.config.embedding_model,
            config_factory=self._embed_config_factory,
        )
        candidates = await self.retrieve_candidates(
            vector,
            prepared.original,
            solicitation_filter,
            emitter,
            candidate_k=candidate_k,
            caller_access=caller_access,
            dense_only=dense_only,
        )
        if not candidates and caller_access is not None and caller_access.is_restricted:
            await emitter.skipped("rerank", reason=f"0 authorized rows after PostgreSQL RLS ({caller_access.persona_id})")
            refusal = acl_refusal_answer(caller_access, cleaned)
            async with self.stage(
                emitter,
                "synthesize",
                label="Row-level security refusal (0 authorized rows)",
                service="ACL Policy (local)",
                request={"query": cleaned, "context_chunks": 0, **acl_stage_metadata(self.engine_id, caller_access)},
            ) as ctx:
                ctx.payload = {
                    "model": resolved_spec.id,
                    "answer": refusal,
                    "prompt_tokens": 0,
                    "output_tokens": 0,
                    "acl_access_denied": True,
                    **acl_stage_metadata(self.engine_id, caller_access),
                }
            usage = TokenUsage(
                embedding_tokens=embedding_tokens,
                model=resolved_spec.id,
                embedding_model=self.config.embedding_model,
            )
            return EngineResult(
                engine_id=self.engine_id,
                engine_label=self.engine_label,
                answer=refusal,
                citations=[],
                retrieved_chunks=[],
                agent_steps=[],
                latency_ms=max(1, int((time.perf_counter() - start) * 1000)),
                cost_usd=round(self._pricing.cost_from_usage(usage, resolved_spec.id), 8),
                stage_log=self.stage_log_of(emitter),
                usage=usage,
                flags=EngineFlags(reranker_used=False, adk_runner_used=False, layout_source=self.tier_profile),
            )

        rank_cost = 0.0
        reranker_used = False
        if not candidates:
            await emitter.skipped("rerank", reason="0 candidate rows retrieved")
            top: list[DocumentChunk] = []
        elif eff_rerank:
            ranked = await self._rerank(prepared.original, candidates, emitter, top_n=requested_top_n)
            top = [replace(item.candidate.chunk, score=round(item.rerank_score, 4)) for item in ranked[:requested_top_n]]
            rank_cost = self._pricing.rank_cost_usd(rank_billed_counts(len(candidates)))
            reranker_used = True
        else:
            await emitter.skipped("rerank", reason="Reranking disabled by configuration")
            top = [cand.chunk for cand in candidates[:requested_top_n]]

        context_block = "\n\n".join(
            f"[{c.doc_name} | Sec: {c.section_id or 'GENERAL'} | p.{c.page_number}]: {c.content[:_MAX_CONTEXT_CHUNK_CHARS]}"
            for c in top
        )
        active_synth = self._get_synthesizer(synthesizer, resolved_spec)
        answer, usage = await synthesize_stage(
            self,
            resolved_spec,
            active_synth,
            cleaned,
            context_block,
            len(top),
            emitter,
            embedding_tokens,
            instruction=self.config.synthesis_instruction,
            embedding_model=self.config.embedding_model,
            extra_payload={
                "context_source": self._context_source,
                "context_chunks": len(top),
            },
        )
        return EngineResult(
            engine_id=self.engine_id,
            engine_label=self.engine_label,
            answer=answer,
            citations=self.chunks_to_citations(top, max_citations=min(len(top), 50)) if top else [],
            retrieved_chunks=top,
            agent_steps=[],
            latency_ms=max(1, int((time.perf_counter() - start) * 1000)),
            cost_usd=round(self._pricing.cost_from_usage(usage, resolved_spec.id) + rank_cost, 8),
            stage_log=self.stage_log_of(emitter),
            usage=usage,
            flags=EngineFlags(reranker_used=reranker_used, adk_runner_used=False, layout_source=self.tier_profile),
        )


class CloudSQLPgvectorEngine(_BasePostgresRAGEngine[CloudSQLPgvectorConfig]):
    """Cloud SQL PostgreSQL 16 + pgvector 0.8.5 HNSW (``halfvec``) + GIN FTS RRF + RLS engine."""

    engine_id: str = CLOUDSQL_LAYOUT_SOURCE
    engine_label: str = "Cloud SQL PostgreSQL + pgvector"
    tier_profile: str = CLOUDSQL_LAYOUT_SOURCE
    _dsn_placeholder: str = "postgresql://${CLOUDSQL_DSN}"
    _hybrid_label: str = "Cloud SQL pgvector HNSW + GIN FTS (in-DB RRF)"
    _dense_label: str = "Cloud SQL pgvector HNSW cosine (dense-only)"
    _hybrid_service: str = CLOUDSQL_RETRIEVE_SERVICE
    _dense_service: str = CLOUDSQL_DENSE_RETRIEVE_SERVICE
    _context_source: str = "Cloud SQL PostgreSQL 16 (pgvector 0.8.5 HNSW + GIN FTS RRF)"

    def __init__(
        self,
        config: CloudSQLPgvectorConfig | None = None,
        *,
        pool: RlsConnectionPool | None = None,
        conn_factory: Callable[..., Any] | None = None,
        genai_client: Any | None = None,
        synthesizer: Synthesizer | None = None,
        ranking_client: Any | None = None,
        pricing: PriceRegistry | None = None,
        embed_config_factory: Callable[[str], Any] | None = None,
        synthesis_model: ModelSpecLike | None = None,
    ) -> None:
        resolved = config if config is not None else CloudSQLPgvectorConfig()
        if not isinstance(resolved, CloudSQLPgvectorConfig):
            raise TypeError("config must be a CloudSQLPgvectorConfig or None")
        super().__init__(
            resolved,
            pool=pool,
            conn_factory=conn_factory,
            genai_client=genai_client,
            synthesizer=synthesizer,
            ranking_client=ranking_client,
            pricing=pricing,
            embed_config_factory=embed_config_factory,
            synthesis_model=synthesis_model,
        )

    def _build_search_sql(
        self,
        *,
        vector: list[float],
        query_text: str,
        candidate_k: int,
        solicitation_filter: str | None,
        caller_groups: tuple[str, ...] | None,
        dense_only: bool,
    ) -> tuple[str, dict[str, Any]]:
        if dense_only:
            return build_cloudsql_vector_search_sql(
                table=self.config.table,
                schema=self.config.schema,
                query_vector=vector,
                candidate_k=candidate_k,
                solicitation_filter=solicitation_filter,
                caller_groups=caller_groups,
                tier_profile_filter=self.config.tier_profile_filter,
            )
        return build_cloudsql_hybrid_search_sql(
            table=self.config.table,
            schema=self.config.schema,
            query_vector=vector,
            query_text=query_text,
            candidate_k=candidate_k,
            solicitation_filter=solicitation_filter,
            rrf_k=self.config.rrf_k,
            caller_groups=caller_groups,
            tier_profile_filter=self.config.tier_profile_filter,
        )

    def _tuning_statements(self, *, filtered: bool, has_acl: bool) -> list[tuple[str, tuple[Any, ...] | None]]:
        stmts: list[tuple[str, tuple[Any, ...] | None]] = [
            ("SELECT set_config('hnsw.ef_search', %s, true);", (str(self.config.hnsw_ef_search),)),
        ]
        if filtered or has_acl:
            stmts.append(("SET LOCAL hnsw.iterative_scan = 'relaxed_order';", None))
        return stmts

    def _tuning_stage_params(self, *, filtered: bool, has_acl: bool) -> dict[str, Any]:
        out: dict[str, Any] = {"hnsw.ef_search": self.config.hnsw_ef_search}
        if filtered or has_acl:
            out["hnsw.iterative_scan"] = "relaxed_order"
        return out

    def _index_type_label(self, *, dense_only: bool) -> str:
        base = (
            f"pgvector HNSW (halfvec {self.config.vector_dim}-d, m={self.config.hnsw_m}, "
            f"ef_search={self.config.hnsw_ef_search})"
        )
        return base if dense_only else f"{base} + GIN FTS"


class AlloyDBScannEngine(_BasePostgresRAGEngine[AlloyDBScannConfig]):
    """AlloyDB for PostgreSQL + ScaNN cosine ANN + GIN FTS RRF + RLS engine."""

    engine_id: str = ALLOYDB_LAYOUT_SOURCE
    engine_label: str = "AlloyDB PostgreSQL + ScaNN"
    tier_profile: str = ALLOYDB_LAYOUT_SOURCE
    _dsn_placeholder: str = "postgresql://${ALLOYDB_DSN}"
    _hybrid_label: str = "AlloyDB ScaNN cosine + GIN FTS (in-DB RRF)"
    _dense_label: str = "AlloyDB ScaNN cosine ANN (dense-only)"
    _hybrid_service: str = ALLOYDB_RETRIEVE_SERVICE
    _dense_service: str = ALLOYDB_DENSE_RETRIEVE_SERVICE
    _context_source: str = "AlloyDB for PostgreSQL (ScaNN + GIN FTS RRF)"

    def __init__(
        self,
        config: AlloyDBScannConfig | None = None,
        *,
        pool: RlsConnectionPool | None = None,
        conn_factory: Callable[..., Any] | None = None,
        genai_client: Any | None = None,
        synthesizer: Synthesizer | None = None,
        ranking_client: Any | None = None,
        pricing: PriceRegistry | None = None,
        embed_config_factory: Callable[[str], Any] | None = None,
        synthesis_model: ModelSpecLike | None = None,
    ) -> None:
        resolved = config if config is not None else AlloyDBScannConfig()
        if not isinstance(resolved, AlloyDBScannConfig):
            raise TypeError("config must be an AlloyDBScannConfig or None")
        super().__init__(
            resolved,
            pool=pool,
            conn_factory=conn_factory,
            genai_client=genai_client,
            synthesizer=synthesizer,
            ranking_client=ranking_client,
            pricing=pricing,
            embed_config_factory=embed_config_factory,
            synthesis_model=synthesis_model,
        )

    def _build_search_sql(
        self,
        *,
        vector: list[float],
        query_text: str,
        candidate_k: int,
        solicitation_filter: str | None,
        caller_groups: tuple[str, ...] | None,
        dense_only: bool,
    ) -> tuple[str, dict[str, Any]]:
        if dense_only:
            return build_alloydb_vector_search_sql(
                table=self.config.table,
                schema=self.config.schema,
                query_vector=vector,
                candidate_k=candidate_k,
                solicitation_filter=solicitation_filter,
                caller_groups=caller_groups,
                tier_profile_filter=self.config.tier_profile_filter,
            )
        return build_alloydb_hybrid_search_sql(
            table=self.config.table,
            schema=self.config.schema,
            query_vector=vector,
            query_text=query_text,
            candidate_k=candidate_k,
            solicitation_filter=solicitation_filter,
            rrf_k=self.config.rrf_k,
            caller_groups=caller_groups,
            tier_profile_filter=self.config.tier_profile_filter,
        )

    def _tuning_statements(self, *, filtered: bool, has_acl: bool) -> list[tuple[str, tuple[Any, ...] | None]]:
        stmts: list[tuple[str, tuple[Any, ...] | None]] = [
            ("SELECT set_config('scann.num_leaves_to_search', %s, true);", (str(self.config.num_leaves_to_search),)),
        ]
        if filtered or has_acl:
            stmts.append(("SET LOCAL scann.satisfy_limit = 'relaxed_order';", None))
        return stmts

    def _tuning_stage_params(self, *, filtered: bool, has_acl: bool) -> dict[str, Any]:
        out: dict[str, Any] = {"scann.num_leaves_to_search": self.config.num_leaves_to_search}
        if filtered or has_acl:
            out["scann.satisfy_limit"] = "relaxed_order"
        return out

    def _index_type_label(self, *, dense_only: bool) -> str:
        base = (
            f"alloydb_scann (cosine, num_leaves={self.config.num_leaves}, "
            f"num_leaves_to_search={self.config.num_leaves_to_search})"
        )
        return base if dense_only else f"{base} + GIN FTS"


__all__ = [
    "ALLOYDB_DENSE_RETRIEVE_SERVICE",
    "ALLOYDB_LAYOUT_SOURCE",
    "ALLOYDB_RETRIEVE_SERVICE",
    "AlloyDBScannConfig",
    "AlloyDBScannEngine",
    "CLOUDSQL_DENSE_RETRIEVE_SERVICE",
    "CLOUDSQL_LAYOUT_SOURCE",
    "CLOUDSQL_RETRIEVE_SERVICE",
    "CloudSQLPgvectorConfig",
    "CloudSQLPgvectorEngine",
    "DEFAULT_ALLOWED_GROUPS",
    "DEFAULT_RANKING_MODEL",
    "HNSW_DEFAULT_EF_CONSTRUCTION",
    "HNSW_DEFAULT_EF_SEARCH",
    "HNSW_DEFAULT_M",
    "HybridCandidate",
    "PG_IDENT_RE",
    "PreparedQuery",
    "RRF_K",
    "RerankedCandidate",
    "SCANN_DEFAULT_LEAVES_TO_SEARCH",
    "SCANN_DEFAULT_NUM_LEAVES",
    "apply_rank_scores",
    "build_alloydb_hybrid_search_sql",
    "build_alloydb_scann_ddl",
    "build_alloydb_vector_search_sql",
    "build_cloudsql_hybrid_search_sql",
    "build_cloudsql_pgvector_ddl",
    "build_cloudsql_vector_search_sql",
    "build_rank_records",
    "format_pgvector_literal",
    "prepare_query",
    "rows_to_candidates",
    "validate_pg_identifier",
]
