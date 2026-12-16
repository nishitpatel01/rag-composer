"""BigQuery Hybrid RAG engine (``VECTOR_SEARCH`` + ``SEARCH()`` RRF) + optional semantic rerank.

Pure Python stdlib at import time — zero third-party imports. ``RankingClient`` (and its ``httpx``
dependency) is imported lazily only when default ranking is invoked or when building records while
``httpx`` is installed.

Stages: ``query_prep -> embed_query -> retrieve -> rerank -> synthesize`` (``evaluate`` is owned by
the evaluator). Every failure — including a Ranking API error — surfaces as ``stage_failed`` and
propagates; there is no silent fallback ranker.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import re
import time
from typing import Any, Callable, Sequence

from rag_composer.core.acl import CallerAccessContext, acl_stage_metadata
from rag_composer.core.config import RankingConfig
from rag_composer.core.models import DocumentChunk, EngineFlags, EngineResult, TokenUsage
from rag_composer.core.pricing import PriceRegistry, rank_billed_counts, rank_cost_usd
from rag_composer.core.telemetry import StageEmitter
from rag_composer.engines.bigquery_naive import (
    ACL_PREDICATE_SQL,
    BQ_TIERS,
    VALID_EMBEDDING_COLUMNS,
    BigQueryEngineConfig,
    BigQueryNaiveEngine,
    _require_bounded_int,
    build_query_job_config,
    job_stats,
    normalize_solicitation_filter,
    row_bbox,
    row_get,
    scope_predicate_sql,
    validate_table_fqn,
)
from rag_composer.engines.common_stages import embed_query_stage, format_context_block, synthesize_stage
from rag_composer.engines.synthesis import ModelSpecLike, Synthesizer

RRF_K = 60
VECTOR_K = 50
LEXICAL_K = 50
MAX_LEXICAL_TERMS = 32
AMENDMENT_LOOKUP_LIMIT = 6
RANKING_SERVICE = "Discovery Engine Ranking API"
_DEFAULT_RANKING_MODEL = "semantic-ranker-default@latest"
_MAX_RECORD_TITLE_CHARS = 200
_MAX_RECORD_CONTENT_CHARS = 3600
_EMBEDDING_PREVIEW_DIMS = 4
_MAX_CONTEXT_CHUNK_CHARS = 6000
_MAX_CANDIDATES_IN_PAYLOAD = 50
_MAX_INDEX_REASONS = 8
_MAX_SEARCH_TOKENS = 64

_SEARCH_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:[-.][A-Za-z0-9]+)*")
_IDENTIFIER_DIGIT_RE = re.compile(r"[0-9]")

# Optional cloud/enterprise acronym reference map (off by default on BigQueryHybridConfig; pass explicitly to opt in).
ACRONYM_EXPANSIONS: tuple[tuple[str, str], ...] = (
    ("CLIN", "Contract Line Item Number"),
    ("SLA", "Service Level Agreement"),
    ("RTO", "Recovery Time Objective"),
    ("RPO", "Recovery Point Objective"),
    ("QASP", "Quality Assurance Surveillance Plan"),
    ("PEP", "Policy Enforcement Point"),
    ("SOW", "Statement of Work"),
    ("RFP", "Request for Proposal"),
    ("MSA", "Master Services Agreement"),
    ("ZTA", "Zero Trust Architecture"),
    ("VPC", "Virtual Private Cloud"),
    ("VPN", "Virtual Private Network"),
    ("BGP", "Border Gateway Protocol"),
    ("ASN", "Autonomous System Number"),
    ("KMS", "Key Management Service"),
    ("GKE", "Google Kubernetes Engine"),
)

LEXICAL_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "are", "was", "were", "with", "from", "that", "this", "what", "when", "where", "which",
        "who", "whom", "whose", "how", "does", "did", "under", "between", "compare", "calculate", "into", "onto",
        "per", "any", "all", "its", "our", "their", "there", "than", "then", "also", "about", "after", "before",
        "should", "would", "could", "will", "shall", "can", "may", "must", "has", "have", "had", "been", "being",
        "is", "of", "to", "in", "on", "at", "by", "an", "or", "as", "be", "it", "if", "do", "a",
    }
)


@dataclass(frozen=True)
class PreparedQuery:
    """Normalized query text plus any applied acronym expansions."""

    original: str
    prepared: str
    expansions: tuple[tuple[str, str], ...]

    def payload(self) -> dict[str, Any]:
        return {
            "original_query": self.original,
            "prepared_query": self.prepared,
            "expansions": [{"term": t, "expansion": e} for t, e in self.expansions],
        }


@dataclass(frozen=True)
class HybridCandidate:
    """One fused RRF row: the chunk (``score = rrf_score``) plus its measured per-leg ranks."""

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
    """A ``HybridCandidate`` paired with its measured semantic reranker rank and score."""

    candidate: HybridCandidate
    rerank_rank: int
    rerank_score: float

    def summary(self) -> dict[str, Any]:
        c = self.candidate
        return {
            "chunk_id": c.chunk.chunk_id,
            "doc_name": c.chunk.doc_name,
            "page_number": c.chunk.page_number,
            "rrf_rank": c.rrf_rank,
            "rrf_score": c.rrf_score,
            "rerank_rank": self.rerank_rank,
            "rerank_score": self.rerank_score,
        }


@dataclass(frozen=True)
class _FallbackRankRecord:
    """Stdlib fallback matching ``rag_composer.clients.ranking.RankRecord`` when ``httpx`` is absent."""

    id: str
    title: str
    content: str
    content_truncated: bool = False

    def to_body(self) -> dict[str, str]:
        return {"id": self.id, "title": self.title, "content": self.content}


def _make_fallback_record(record_id: str, title: str, content: str) -> _FallbackRankRecord:
    if not isinstance(record_id, str) or not record_id.strip():
        raise ValueError("record id must be a non-empty string")
    if not isinstance(content, str) or not content.strip():
        raise ValueError(f"record {record_id} has empty content")
    clean_title = " ".join(str(title or "").split())[:_MAX_RECORD_TITLE_CHARS]
    body = content.strip()
    return _FallbackRankRecord(
        id=record_id,
        title=clean_title,
        content=body[:_MAX_RECORD_CONTENT_CHARS],
        content_truncated=len(body) > _MAX_RECORD_CONTENT_CHARS,
    )


def prepare_query(
    query: str,
    *,
    acronym_expansions: Sequence[tuple[str, str]] = (),
) -> PreparedQuery:
    """Normalize whitespace and optionally expand configured whole-token upper-case acronyms."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if len(query) > 4000:
        raise ValueError("query exceeds 4000 character bound")
    original = " ".join(query.split())
    found: list[tuple[str, str]] = []
    for acr, full in acronym_expansions:
        pattern = re.compile(rf"(?<![A-Za-z0-9]){re.escape(acr)}(?![A-Za-z])")
        if pattern.search(original):
            found.append((acr, full))
    if not found:
        return PreparedQuery(original=original, prepared=original, expansions=())
    glossary = "; ".join(f"{acr} = {full}" for acr, full in found)
    return PreparedQuery(original=original, prepared=f"{original} ({glossary})", expansions=tuple(found))


def sanitize_search_query(query: str) -> str:
    """Sanitize a user query into safe alphanumeric/clause tokens for BigQuery ``SEARCH()``."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if len(query) > 4000:
        raise ValueError("query exceeds 4000 character bound")
    tokens = [
        tok
        for tok in _SEARCH_TOKEN_PATTERN.findall(query)
        if len(tok) >= 2 or tok.isdigit()
    ][:_MAX_SEARCH_TOKENS]
    if not tokens:
        raise ValueError("query must contain at least one searchable alphanumeric token")
    return " ".join(tokens)


def build_lexical_terms(
    query: str,
    *,
    stopwords: frozenset[str] = LEXICAL_STOPWORDS,
) -> tuple[str, ...]:
    """Lower-cased, deduplicated lexical terms for the ``SEARCH()`` leg (hyphen/dot-joined IDs kept whole)."""
    tokens = sanitize_search_query(query).lower().split()
    terms: list[str] = []
    for tok in tokens:
        keep = len(tok) >= 3 or bool(_IDENTIFIER_DIGIT_RE.search(tok))
        if keep and tok not in stopwords and tok not in terms:
            terms.append(tok)
        if len(terms) >= MAX_LEXICAL_TERMS:
            break
    if not terms:
        raise ValueError("query has no lexical terms after stopword removal")
    return tuple(terms)


_HYBRID_SQL_TEMPLATE = """WITH vector_results AS (
  SELECT
    base.chunk_id,
    distance AS vector_distance,
    ROW_NUMBER() OVER (ORDER BY distance ASC, base.chunk_id) AS vector_rank
  FROM VECTOR_SEARCH(
    (SELECT chunk_id, {col} FROM `{fqn}` WHERE {where}),
    '{col}',
    (SELECT @query_embedding AS {col}),
    top_k => {vector_k},
    distance_type => 'COSINE'
  )
),
lexical_scored AS (
  SELECT
    chunk_id,
    SEARCH(content, REGEXP_REPLACE(@lexical_query, r'[^a-zA-Z0-9 ]', ' ')) AS all_terms_match,
    (
      SELECT SUM(IF(STRPOS(LOWER(content), term) > 0, IF(REGEXP_CONTAINS(term, r'[0-9]'), 3, 1), 0))
      FROM UNNEST(@lexical_terms) AS term
    ) AS lexical_score
  FROM `{fqn}`
  WHERE {where}
),
lexical_results AS (
  SELECT chunk_id, lexical_score, lexical_rank
  FROM (
    SELECT
      chunk_id,
      lexical_score,
      ROW_NUMBER() OVER (ORDER BY all_terms_match DESC, lexical_score DESC, chunk_id) AS lexical_rank
    FROM lexical_scored
    WHERE all_terms_match OR lexical_score > 0
  )
  WHERE lexical_rank <= {lexical_k}
),
fused AS (
  SELECT
    COALESCE(v.chunk_id, l.chunk_id) AS chunk_id,
    v.vector_rank,
    v.vector_distance,
    l.lexical_rank,
    l.lexical_score,
    COALESCE(1.0 / ({rrf_k} + v.vector_rank), 0.0) + COALESCE(1.0 / ({rrf_k} + l.lexical_rank), 0.0) AS rrf_score
  FROM vector_results v
  FULL OUTER JOIN lexical_results l
    ON v.chunk_id = l.chunk_id
)
SELECT
  f.chunk_id,
  c.solicitation_id,
  c.doc_name,
  c.doc_type,
  c.element_type,
  c.section_id,
  c.amendment_number,
  c.effective_date,
  c.amends_section,
  c.page_number,
  c.bbox,
  c.content,
  c.layout_source,
  c.bbox_source,
  f.vector_rank,
  f.vector_distance,
  f.lexical_rank,
  f.lexical_score,
  f.rrf_score
FROM fused f
JOIN `{fqn}` c
  ON c.chunk_id = f.chunk_id
WHERE c.tier_profile = '{tier}'
QUALIFY ROW_NUMBER() OVER (
  PARTITION BY c.chunk_id
  ORDER BY f.rrf_score DESC, c.amendment_number DESC, c.effective_date DESC, LENGTH(c.content) DESC
) = 1
ORDER BY f.rrf_score DESC, f.chunk_id
LIMIT {top_k};
"""


def build_hybrid_rrf_sql(
    project_id: str,
    dataset_id: str,
    table_id: str,
    rrf_k: int = RRF_K,
    top_k: int = 50,
    include_solicitation_filter: bool = False,
    embedding_column: str = "embedding",
    *,
    tier_profile: str = "hybrid",
    vector_k: int = VECTOR_K,
    lexical_k: int = LEXICAL_K,
    include_acl_filter: bool = False,
    exclude_upload_prefix: str = "upl_",
) -> str:
    """Build parameterized ``VECTOR_SEARCH`` + ``SEARCH()`` RRF SQL (pre-filtered per leg)."""
    proj, dataset, table = validate_table_fqn(project_id, dataset_id, table_id)
    for name, value, hi in (
        ("rrf_k", rrf_k, 1000),
        ("top_k", top_k, 500),
        ("vector_k", vector_k, 500),
        ("lexical_k", lexical_k, 500),
    ):
        _require_bounded_int(name, value, 1, hi)
    if embedding_column not in VALID_EMBEDDING_COLUMNS:
        raise ValueError(f"embedding_column must be one of {VALID_EMBEDDING_COLUMNS}, got {embedding_column!r}")
    if tier_profile not in BQ_TIERS:
        raise ValueError(f"tier_profile must be one of {BQ_TIERS}, got {tier_profile!r}")
    fqn = f"{proj}.{dataset}.{table}"
    scope_clause = scope_predicate_sql(
        include_solicitation_filter=include_solicitation_filter,
        exclude_upload_prefix=exclude_upload_prefix,
    )
    acl_clause = ACL_PREDICATE_SQL if include_acl_filter else ""
    where = f"tier_profile = '{tier_profile}'{scope_clause}{acl_clause}"
    return _HYBRID_SQL_TEMPLATE.format(
        fqn=fqn,
        where=where,
        tier=tier_profile,
        col=embedding_column,
        rrf_k=rrf_k,
        top_k=top_k,
        vector_k=vector_k,
        lexical_k=lexical_k,
    )


def build_lexical_search_sql(
    project_id: str,
    dataset_id: str,
    table_id: str,
    *,
    top_k: int = 50,
    include_solicitation_filter: bool = False,
    tier_profile: str = "hybrid",
    include_acl_filter: bool = False,
    exclude_upload_prefix: str = "upl_",
) -> str:
    """Build parameterized BigQuery ``SEARCH()`` + exact-term lexical ranking SQL."""
    proj, dataset, table = validate_table_fqn(project_id, dataset_id, table_id)
    _require_bounded_int("top_k", top_k, 1, 500)
    if tier_profile not in BQ_TIERS:
        raise ValueError(f"tier_profile must be one of {BQ_TIERS}, got {tier_profile!r}")
    fqn = f"{proj}.{dataset}.{table}"
    scope_clause = scope_predicate_sql(
        include_solicitation_filter=include_solicitation_filter,
        exclude_upload_prefix=exclude_upload_prefix,
    )
    acl_clause = ACL_PREDICATE_SQL if include_acl_filter else ""
    where = f"tier_profile = '{tier_profile}'{scope_clause}{acl_clause}"
    return f"""WITH lexical_scored AS (
  SELECT
    chunk_id,
    solicitation_id,
    doc_name,
    doc_type,
    element_type,
    section_id,
    amendment_number,
    effective_date,
    amends_section,
    page_number,
    bbox,
    content,
    layout_source,
    bbox_source,
    SEARCH(content, REGEXP_REPLACE(@lexical_query, r'[^a-zA-Z0-9 ]', ' ')) AS all_terms_match,
    (
      SELECT SUM(IF(STRPOS(LOWER(content), term) > 0, IF(REGEXP_CONTAINS(term, r'[0-9]'), 3, 1), 0))
      FROM UNNEST(@lexical_terms) AS term
    ) AS lexical_score
  FROM `{fqn}`
  WHERE {where}
)
SELECT
  chunk_id,
  solicitation_id,
  doc_name,
  doc_type,
  element_type,
  section_id,
  amendment_number,
  effective_date,
  amends_section,
  page_number,
  bbox,
  content,
  layout_source,
  bbox_source,
  lexical_score,
  ROW_NUMBER() OVER (ORDER BY all_terms_match DESC, lexical_score DESC, chunk_id) AS lexical_rank
FROM lexical_scored
WHERE all_terms_match OR lexical_score > 0
ORDER BY lexical_rank ASC
LIMIT {top_k};
"""


def build_amendment_lookup_sql(
    project_id: str,
    dataset_id: str,
    table_id: str,
    *,
    limit: int = AMENDMENT_LOOKUP_LIMIT,
    tier_profile: str = "multimodal",
    include_acl_filter: bool = False,
) -> str:
    """Build parameterized SQL for amendment rows matching ``@section_id`` (exact or parent/child clause)."""
    proj, dataset, table = validate_table_fqn(project_id, dataset_id, table_id)
    _require_bounded_int("limit", limit, 1, 20)
    if tier_profile not in BQ_TIERS:
        raise ValueError(f"tier_profile must be one of {BQ_TIERS}, got {tier_profile!r}")
    acl_clause = f"\n  {ACL_PREDICATE_SQL.lstrip()}" if include_acl_filter else ""
    return f"""SELECT
  chunk_id, solicitation_id, doc_name, doc_type, element_type, section_id, amendment_number,
  effective_date, amends_section, page_number, bbox, content, layout_source, bbox_source
FROM `{proj}.{dataset}.{table}`
WHERE tier_profile = '{tier_profile}'
  AND solicitation_id = @solicitation_id
  AND amendment_number > 0{acl_clause}
  AND EXISTS (
    SELECT 1 FROM UNNEST(SPLIT(IFNULL(amends_section, ''), ',')) AS target
    WHERE TRIM(target) != ''
      AND (UPPER(TRIM(target)) = UPPER(@section_id)
        OR STARTS_WITH(UPPER(TRIM(target)), CONCAT(UPPER(@section_id), '.'))
        OR STARTS_WITH(UPPER(@section_id), CONCAT(UPPER(TRIM(target)), '.')))
  )
ORDER BY amendment_number DESC, effective_date DESC, LENGTH(content) DESC, chunk_id
LIMIT {limit}"""


def _opt_int(value: Any) -> int | None:
    return None if value is None else int(value)


def _opt_float(value: Any, digits: int = 6) -> float | None:
    return None if value is None else round(float(value), digits)


def row_to_candidate(row: Any, rrf_rank: int, tier_profile: str = "hybrid") -> HybridCandidate:
    """Convert one RRF result row into a ``HybridCandidate`` (``None`` leg rank = leg missed)."""
    page_num = max(1, int(row_get(row, "page_number", 1) or 1))
    effective = row_get(row, "effective_date", None)
    rrf_score = round(float(row_get(row, "rrf_score", 0.0) or 0.0), 6)
    section = row_get(row, "section_id", None)
    amends = row_get(row, "amends_section", None)
    chunk = DocumentChunk(
        chunk_id=str(row_get(row, "chunk_id")),
        tier_profile=tier_profile,
        solicitation_id=str(row_get(row, "solicitation_id", "") or ""),
        doc_name=str(row_get(row, "doc_name")),
        doc_type=str(row_get(row, "doc_type", "") or ""),
        element_type=str(row_get(row, "element_type", "narrative_text") or "narrative_text"),
        section_id=str(section) if section else None,
        amendment_number=int(row_get(row, "amendment_number", 0) or 0),
        effective_date=str(effective) if effective else None,
        amends_section=str(amends) if amends else None,
        page_number=page_num,
        bbox=row_bbox(row, page_num),
        content=str(row_get(row, "content", "") or ""),
        score=rrf_score,
        layout_source=str(row_get(row, "layout_source", "") or ""),
        bbox_source=str(row_get(row, "bbox_source", "") or ""),
    )
    return HybridCandidate(
        chunk=chunk,
        rrf_rank=rrf_rank,
        rrf_score=rrf_score,
        vector_rank=_opt_int(row_get(row, "vector_rank", None)),
        lexical_rank=_opt_int(row_get(row, "lexical_rank", None)),
        vector_distance=_opt_float(row_get(row, "vector_distance", None)),
        lexical_score=_opt_int(row_get(row, "lexical_score", None)),
    )


def _index_stats(raw: Any) -> dict[str, Any] | None:
    """Keep ``indexUsageMode`` and unused reasons; drop ``baseTable`` to avoid echoing project IDs."""
    if not isinstance(raw, dict):
        return None
    reasons = raw.get("indexUnusedReasons") if isinstance(raw.get("indexUnusedReasons"), list) else []
    return {
        "index_usage_mode": raw.get("indexUsageMode"),
        "index_unused_reasons": [
            {k: r.get(k) for k in ("code", "message", "indexName") if k in r}
            for r in reasons[:_MAX_INDEX_REASONS]
            if isinstance(r, dict)
        ],
    }


def _index_usage(job: Any) -> dict[str, Any]:
    props = getattr(job, "_properties", None)
    stats = props.get("statistics", {}).get("query", {}) if isinstance(props, dict) else {}
    stats = stats if isinstance(stats, dict) else {}
    return {
        "search": _index_stats(stats.get("searchStatistics")),
        "vector_search": _index_stats(stats.get("vectorSearchStatistics")),
    }


def run_hybrid_query_job(
    bq_client: Any,
    sql: str,
    embedding_vec: list[float],
    lexical_terms: tuple[str, ...],
    solicitation_filter: str | None,
    timeout_seconds: int,
    *,
    caller_groups: tuple[str, ...] | None = None,
    require_sdk: bool = False,
) -> tuple[list[Any], dict[str, Any]]:
    """Execute a parameterized hybrid RRF query and return ``(rows, job_stats)``."""
    cleaned_filter = normalize_solicitation_filter(solicitation_filter)
    specs: list[tuple[str, str, str, Any]] = [
        ("array", "query_embedding", "FLOAT64", [float(v) for v in embedding_vec]),
        ("scalar", "lexical_query", "STRING", " ".join(lexical_terms)),
        ("array", "lexical_terms", "STRING", list(lexical_terms)),
    ]
    if cleaned_filter:
        specs.append(("scalar", "solicitation_id", "STRING", cleaned_filter))
    if caller_groups:
        specs.append(("array", "caller_groups", "STRING", list(caller_groups)))
    job_config = build_query_job_config(specs, require_sdk=require_sdk)
    job = bq_client.query(sql, job_config=job_config)
    rows = list(job.result(timeout=timeout_seconds))
    stats = {**job_stats(job), "index_usage": _index_usage(job)}
    return rows, stats


def rank_title(chunk: DocumentChunk) -> str:
    return f"{chunk.doc_name} {chunk.section_id}" if chunk.section_id else chunk.doc_name


def build_rank_records(candidates: Sequence[HybridCandidate]) -> list[Any]:
    """Build bounded ranking records (uses ``rag_composer.clients.ranking.make_record`` when installed)."""
    try:
        from rag_composer.clients.ranking import make_record
    except ModuleNotFoundError:
        make_record = _make_fallback_record  # type: ignore[assignment]
    return [make_record(c.chunk.chunk_id, rank_title(c.chunk), c.chunk.content) for c in candidates]


def build_ranking_client(
    config: BigQueryHybridConfig,
    *,
    registry: Any | None = None,
    token_provider: Any | None = None,
) -> Any:
    """Lazily construct a ``rag_composer.clients.ranking.RankingClient`` for ``config``."""
    try:
        from rag_composer.clients.ranking import RankingClient
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Semantic reranking requires the [gcp-rest] (or [bigquery]) extra: pip install 'rag-composer[gcp-rest]'",
            name=exc.name or "httpx",
        ) from exc
    budget = float(config.ranking_timeout_seconds)
    return RankingClient(
        project_id=config.project_id,
        model=config.rerank_model,
        attempt_timeout_seconds=budget,
        budget_seconds=budget,
        registry=registry,
        token_provider=token_provider,
    )


def apply_rank_scores(
    candidates: Sequence[HybridCandidate],
    scores: Sequence[tuple[str, float]],
) -> list[RerankedCandidate]:
    """Order ``candidates`` by validated ``(chunk_id, score)`` pairs returned from the reranker."""
    by_id = {c.chunk.chunk_id: c for c in candidates}
    out: list[RerankedCandidate] = []
    for idx, (rid, score) in enumerate(scores, start=1):
        if rid not in by_id:
            raise ValueError(f"Reranker returned unknown chunk_id {rid!r}")
        out.append(RerankedCandidate(candidate=by_id[rid], rerank_rank=idx, rerank_score=round(float(score), 6)))
    return out


@dataclass(frozen=True)
class BigQueryHybridConfig(BigQueryEngineConfig):
    """Domain-agnostic configuration for ``BigQueryHybridEngine`` (RRF + optional rerank)."""

    tier_profile: str = "hybrid"
    embedding_column: str = "embedding"
    top_k: int = 5
    candidate_k: int = 50
    vector_k: int = VECTOR_K
    lexical_k: int = LEXICAL_K
    rrf_k: int = RRF_K
    rerank_top_n: int = 5
    rerank_model: str = _DEFAULT_RANKING_MODEL
    ranking_timeout_seconds: int = 30
    use_reranker: bool = True
    acronym_expansions: tuple[tuple[str, str], ...] = ()
    fail_on_empty_unrestricted: bool = True

    def __post_init__(self) -> None:
        super().__post_init__()
        _require_bounded_int("candidate_k", self.candidate_k, 1, 500)
        _require_bounded_int("vector_k", self.vector_k, 1, 500)
        _require_bounded_int("lexical_k", self.lexical_k, 1, 500)
        _require_bounded_int("rrf_k", self.rrf_k, 1, 1000)
        _require_bounded_int("rerank_top_n", self.rerank_top_n, 1, 100)
        if self.rerank_top_n > self.candidate_k:
            raise ValueError(
                f"rerank_top_n ({self.rerank_top_n}) must not exceed candidate_k ({self.candidate_k})"
            )
        RankingConfig(
            model=self.rerank_model,
            candidate_k=min(self.candidate_k, 200),
            top_n=min(self.rerank_top_n, min(self.candidate_k, 200)),
            timeout_seconds=self.ranking_timeout_seconds,
        )
        if not isinstance(self.use_reranker, bool):
            raise TypeError("use_reranker must be a boolean")
        if not isinstance(self.fail_on_empty_unrestricted, bool):
            raise TypeError("fail_on_empty_unrestricted must be a boolean")
        if not isinstance(self.acronym_expansions, tuple):
            raise TypeError("acronym_expansions must be a tuple of (acronym, expansion) string pairs")
        for pair in self.acronym_expansions:
            if (
                not isinstance(pair, tuple)
                or len(pair) != 2
                or not all(isinstance(item, str) and item.strip() for item in pair)
            ):
                raise ValueError(f"Each acronym expansion must be a pair of non-empty strings, got {pair!r}")


class BigQueryHybridEngine(BigQueryNaiveEngine):
    """Hybrid ``VECTOR_SEARCH`` + ``SEARCH()`` RRF engine with optional Ranking API reranking."""

    engine_id: str = "level2_hybrid"
    engine_label: str = "BigQuery Hybrid + Reranker"
    tier_profile: str = "hybrid"
    stages: tuple[str, ...] = ("query_prep", "embed_query", "retrieve", "rerank", "synthesize", "evaluate")

    def __init__(
        self,
        config: BigQueryHybridConfig,
        *,
        bq_client: Any | None = None,
        genai_client: Any | None = None,
        synthesizer: Synthesizer | None = None,
        model_spec: ModelSpecLike | None = None,
        ranking_client: Any | None = None,
        pricing: PriceRegistry | None = None,
        embed_config_factory: Callable[[str], Any] | None = None,
        credentials: Any | None = None,
        registry: Any | None = None,
        token_provider: Any | None = None,
    ) -> None:
        if not isinstance(config, BigQueryHybridConfig):
            raise TypeError(f"config must be a BigQueryHybridConfig instance, got {type(config).__name__}")
        if ranking_client is not None and not callable(getattr(ranking_client, "rank", None)):
            raise TypeError("ranking_client must provide a callable .rank(query, records, top_n) method")
        super().__init__(
            config,
            bq_client=bq_client,
            genai_client=genai_client,
            synthesizer=synthesizer,
            model_spec=model_spec,
            pricing=pricing,
            embed_config_factory=embed_config_factory,
            credentials=credentials,
        )
        self.config: BigQueryHybridConfig = config
        self._ranking_client = ranking_client
        self._registry = registry
        self._token_provider = token_provider

    def _get_ranking_client(self) -> Any:
        if self._ranking_client is not None:
            return self._ranking_client
        with self._client_lock:
            if self._ranking_client is None:
                self._ranking_client = build_ranking_client(
                    self.config,
                    registry=self._registry,
                    token_provider=self._token_provider,
                )
            return self._ranking_client

    def _rank_cost(self, billed_counts: int) -> float:
        if self._pricing is not None:
            return self._pricing.rank_cost_usd(billed_counts)
        return rank_cost_usd(billed_counts)

    async def _query_prep_hybrid(self, query: str, emitter: StageEmitter) -> PreparedQuery:
        expansions = self.config.acronym_expansions
        async with self.stage(
            emitter,
            "query_prep",
            label="Query preparation (acronym expansion)",
            service="Engine (local)",
            request={"query": query, "acronym_map": [{"term": t, "expansion": e} for t, e in expansions]},
        ) as ctx:
            prepared = prepare_query(query, acronym_expansions=expansions)
            ctx.payload = prepared.payload()
        return prepared

    def _retrieve_request(
        self,
        vector: list[float],
        terms: tuple[str, ...],
        solicitation_filter: str | None,
        *,
        caller_access: CallerAccessContext | None = None,
    ) -> tuple[str, dict[str, Any]]:
        cleaned_filter = normalize_solicitation_filter(solicitation_filter)
        restricted = bool(caller_access is not None and caller_access.is_restricted)
        sql = build_hybrid_rrf_sql(
            self.config.project_id,
            self.config.dataset_id,
            self.config.table_id,
            rrf_k=self.config.rrf_k,
            top_k=self.config.candidate_k,
            include_solicitation_filter=bool(cleaned_filter),
            embedding_column=self.config.embedding_column,
            tier_profile=self.config.tier_profile,
            vector_k=self.config.vector_k,
            lexical_k=self.config.lexical_k,
            include_acl_filter=restricted,
            exclude_upload_prefix=self.config.exclude_upload_prefix,
        )
        params: dict[str, Any] = {
            "query_embedding": {"dimensions": len(vector), "preview": vector[:_EMBEDDING_PREVIEW_DIMS]},
            "lexical_query": " ".join(terms),
            "lexical_terms": list(terms),
        }
        if cleaned_filter:
            params["solicitation_id"] = cleaned_filter
        if restricted and caller_access is not None:
            params["caller_groups"] = list(caller_access.effective_groups)
        return sql, params

    async def _retrieve_hybrid(
        self,
        vector: list[float],
        original_query: str,
        solicitation_filter: str | None,
        bq_client: Any,
        emitter: StageEmitter,
        *,
        caller_access: CallerAccessContext | None = None,
    ) -> list[HybridCandidate]:
        cleaned_filter = normalize_solicitation_filter(solicitation_filter)
        restricted = bool(caller_access is not None and caller_access.is_restricted)
        caller_groups = caller_access.effective_groups if restricted and caller_access is not None else None
        terms = build_lexical_terms(original_query)
        sql, params = self._retrieve_request(vector, terms, cleaned_filter, caller_access=caller_access)
        candidate_k = self.config.candidate_k
        async with self.stage(
            emitter,
            "retrieve",
            label="BigQuery VECTOR_SEARCH + SEARCH() -> RRF",
            service="BigQuery",
            request={"sql": sql, "params": params, "candidate_k": candidate_k},
        ) as ctx:
            rows, stats = await self.blocking(
                run_hybrid_query_job,
                bq_client,
                sql,
                vector,
                terms,
                cleaned_filter,
                self.config.query_timeout_seconds,
                caller_groups=caller_groups,
            )
            candidates = [
                row_to_candidate(r, idx, tier_profile=self.config.tier_profile)
                for idx, r in enumerate(rows[:candidate_k], start=1)
            ]
            if not candidates and not restricted and self.config.fail_on_empty_unrestricted:
                raise RuntimeError(f"Hybrid retrieval returned 0 rows for tier {self.config.tier_profile!r}")
            ctx.payload = {
                "rows_returned": len(rows),
                "candidate_k": candidate_k,
                **stats,
                "rrf_k": self.config.rrf_k,
                "vector_k": self.config.vector_k,
                "lexical_k": self.config.lexical_k,
                "with_both_ranks": sum(1 for c in candidates if c.vector_rank and c.lexical_rank),
                "candidates": [c.summary() for c in candidates[:_MAX_CANDIDATES_IN_PAYLOAD]],
                **(
                    {**acl_stage_metadata(self.engine_id, caller_access), "acl_access_denied": len(candidates) == 0}
                    if restricted
                    else {}
                ),
            }
        return candidates

    async def _rerank(
        self,
        query: str,
        candidates: list[HybridCandidate],
        emitter: StageEmitter,
    ) -> list[RerankedCandidate]:
        client = self._get_ranking_client()
        model_name = str(getattr(client, "model", self.config.rerank_model) or self.config.rerank_model)
        records = build_rank_records(candidates)
        top_n = len(records)
        async with self.stage(
            emitter,
            "rerank",
            label="Semantic rerank (cross-encoder)",
            service=RANKING_SERVICE,
            request={
                "service": RANKING_SERVICE,
                "model": model_name,
                "top_n": top_n,
                "records_sent": len(records),
                "query": query,
                "method": "rankingConfigs.rank",
                "ranking_config": "default_ranking_config",
                "record_content_max_chars": max((len(r.content) for r in records), default=0),
                "context_k": self.config.rerank_top_n,
            },
        ) as ctx:
            response = await self.blocking(client.rank, query, records, top_n)
            ranked = apply_rank_scores(candidates, response.scores)
            counts = rank_billed_counts(len(records))
            ctx.payload = {
                "service_used": RANKING_SERVICE,
                "model": model_name,
                "candidates_in": len(candidates),
                "candidates_out": min(self.config.rerank_top_n, len(ranked)),
                "results": [r.summary() for r in ranked],
                "rank_api_ms": int(getattr(response, "duration_ms", 0) or 0),
                "attempts": int(getattr(response, "attempts", 1) or 1),
                "records_truncated": sum(1 for r in records if getattr(r, "content_truncated", False)),
                "billed_counts": counts,
                "cost_usd": self._rank_cost(counts),
            }
        return ranked

    async def _select_top_chunks(
        self,
        query: str,
        candidates: list[HybridCandidate],
        emitter: StageEmitter,
    ) -> tuple[list[DocumentChunk], bool, float]:
        if not candidates:
            await emitter.skipped("rerank", reason="0 candidate chunks to rerank")
            return [], False, 0.0
        if not self.config.use_reranker:
            await emitter.skipped("rerank", reason="Semantic reranker disabled by config")
            return [c.chunk for c in candidates[: self.config.rerank_top_n]], False, 0.0
        ranked = await self._rerank(query, candidates, emitter)
        top = [replace(r.candidate.chunk, score=round(r.rerank_score, 4)) for r in ranked[: self.config.rerank_top_n]]
        cost = self._rank_cost(rank_billed_counts(len(candidates)))
        return top, True, cost

    async def _synthesize_hybrid(
        self,
        query: str,
        chunks: list[DocumentChunk],
        emitter: StageEmitter,
        embedding_tokens: int,
        *,
        synthesizer: Synthesizer,
        spec: ModelSpecLike,
    ) -> tuple[str, TokenUsage]:
        context_block = format_context_block(chunks, max_chunk_chars=_MAX_CONTEXT_CHUNK_CHARS)
        return await synthesize_stage(
            self,
            spec,
            synthesizer,
            query,
            context_block,
            len(chunks),
            emitter,
            embedding_tokens,
            instruction=self.config.synthesis_instruction,
            embedding_model=self.config.embedding_model,
        )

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
    ) -> EngineResult:
        """Execute ``query_prep -> embed_query -> retrieve -> rerank -> synthesize``."""
        _ = question_id
        cleaned = self.validate_query_inputs(query, solicitation_filter)
        if caller_access is not None and not isinstance(caller_access, CallerAccessContext):
            raise TypeError("caller_access must be a CallerAccessContext or None")
        cleaned_filter = normalize_solicitation_filter(solicitation_filter)
        start = time.perf_counter()

        bq_client = self._get_bigquery_client()
        genai_client = self._get_genai_client()

        prepared = await self._query_prep_hybrid(cleaned, emitter)
        vector, embedding_tokens = await embed_query_stage(
            self,
            prepared.prepared,
            genai_client,
            emitter,
            model=self.config.embedding_model,
            config_factory=self._embed_config_factory,
        )
        candidates = await self._retrieve_hybrid(
            vector,
            prepared.original,
            cleaned_filter,
            bq_client,
            emitter,
            caller_access=caller_access,
        )
        if not candidates and caller_access is not None and caller_access.is_restricted:
            spec = self._resolve_model_spec(synthesizer=synthesizer, model_spec=model_spec)
            return await self._acl_refusal_result(
                query=cleaned,
                caller_access=caller_access,
                embedding_tokens=embedding_tokens,
                spec=spec,
                emitter=emitter,
                start_perf=start,
                layout_source="pymupdf",
                skip_rerank_reason=f"0 authorized chunks after BigQuery RLS ({caller_access.persona_id})",
            )

        top, reranker_used, rank_cost = await self._select_top_chunks(prepared.original, candidates, emitter)
        synth, spec = self._resolve_synthesis(
            synthesizer=synthesizer,
            model_spec=model_spec,
            genai_client=genai_client,
        )
        answer, usage = await self._synthesize_hybrid(
            cleaned,
            top,
            emitter,
            embedding_tokens,
            synthesizer=synth,
            spec=spec,
        )
        max_cit = max(1, min(self.config.max_citations, len(top)))
        return EngineResult(
            engine_id=self.engine_id,
            engine_label=self.engine_label,
            answer=answer,
            citations=self.chunks_to_citations(top, max_citations=max_cit),
            retrieved_chunks=top,
            agent_steps=[],
            latency_ms=max(1, int((time.perf_counter() - start) * 1000)),
            cost_usd=round(self._usage_cost(usage, spec.id) + rank_cost, 8),
            stage_log=self.stage_log_of(emitter),
            usage=usage,
            flags=EngineFlags(reranker_used=reranker_used, adk_runner_used=False, layout_source="pymupdf"),
        )


__all__ = [
    "ACRONYM_EXPANSIONS",
    "AMENDMENT_LOOKUP_LIMIT",
    "BigQueryHybridConfig",
    "BigQueryHybridEngine",
    "HybridCandidate",
    "LEXICAL_K",
    "LEXICAL_STOPWORDS",
    "MAX_LEXICAL_TERMS",
    "PreparedQuery",
    "RANKING_SERVICE",
    "RRF_K",
    "RerankedCandidate",
    "VECTOR_K",
    "apply_rank_scores",
    "build_amendment_lookup_sql",
    "build_hybrid_rrf_sql",
    "build_lexical_search_sql",
    "build_lexical_terms",
    "build_rank_records",
    "build_ranking_client",
    "prepare_query",
    "rank_title",
    "row_to_candidate",
    "run_hybrid_query_job",
    "sanitize_search_query",
]
