"""BigQuery GraphRAG engine (Property Graph · ISO GQL ``GRAPH_TABLE``) + DDL/GQL builders.

Pure Python stdlib at import time — zero third-party imports. Extends ``BigQueryMultimodalEngine``
with a parameterized BigQuery Property Graph ``graph_expand`` stage traversing 1..N hop
supersession chains and section-amendment edges, deduplicating multi-edge joins with
``QUALIFY ROW_NUMBER() OVER (PARTITION BY c.chunk_id ...) = 1``, and enforcing ``@caller_groups``
ACL filtering on both seed retrieval and graph-traversed chunks.

Stages: ``query_prep -> embed_query -> retrieve -> graph_expand -> rerank -> synthesize``
(``evaluate`` is owned by the evaluator).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import re
import time
from typing import Any, Callable, Sequence

from rag_composer.core.acl import CallerAccessContext, acl_stage_metadata
from rag_composer.core.models import DocumentChunk, EngineFlags, EngineResult
from rag_composer.core.pricing import PriceRegistry, rank_billed_counts
from rag_composer.core.telemetry import StageEmitter
from rag_composer.engines.bigquery_hybrid import HybridCandidate
from rag_composer.engines.bigquery_multimodal import (
    BigQueryMultimodalConfig,
    BigQueryMultimodalEngine,
    MultimodalSearch,
    dedupe_heading_stubs,
    prepare_multimodal_query,
)
from rag_composer.engines.bigquery_naive import (
    ACL_PREDICATE_SQL,
    BQ_TIERS,
    _require_bounded_int,
    _validate_upload_prefix,
    build_query_job_config,
    job_stats,
    normalize_solicitation_filter,
    row_bbox,
    row_get,
    validate_dataset_id,
    validate_graph_name,
    validate_project_id,
    validate_table_fqn,
    validate_table_id,
)
from rag_composer.engines.common_stages import embed_query_stage
from rag_composer.engines.synthesis import ModelSpecLike, Synthesizer

LAYOUT_SOURCE = "bigquery_graphrag"
GRAPH_SERVICE = "BigQuery Property Graph · ISO GQL (GRAPH_TABLE)"
GRAPH_DOCS_TABLE = "graph_contract_docs"
GRAPH_SECTIONS_TABLE = "graph_contract_sections"
GRAPH_DEFINES_TABLE = "graph_defines_section_edges"
GRAPH_AMENDS_TABLE = "graph_amends_section_edges"
GRAPH_SUPERSEDES_TABLE = "graph_supersedes_doc_edges"
GRAPH_TABLE_NAMES: tuple[str, ...] = (
    GRAPH_DOCS_TABLE,
    GRAPH_SECTIONS_TABLE,
    GRAPH_DEFINES_TABLE,
    GRAPH_AMENDS_TABLE,
    GRAPH_SUPERSEDES_TABLE,
)
DEFAULT_SECTION_TOKEN_PATTERN = r"\b(?:CLIN|SEC|SLA|DATA-SLA|AMD|ZTA|CTRL)-[A-Za-z0-9.\-]+\b"
_DEFAULT_SECTION_TOKEN_RE = re.compile(DEFAULT_SECTION_TOKEN_PATTERN, re.IGNORECASE)
_DEFAULT_MAX_SEED_DOCS = 24
_DEFAULT_MAX_SEED_SECTIONS = 24
_DEFAULT_MAX_GRAPH_CHUNKS = 12
_DEFAULT_MAX_HOPS = 3


@dataclass(frozen=True)
class GraphHopEdge:
    """One traversed BigQuery Property Graph edge recorded in ``graph_expand`` telemetry."""

    edge_type: str
    source_doc: str
    target_label: str
    hop_count: int
    amendment_number: int
    effective_date: str | None
    chunk_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_type": self.edge_type,
            "source_doc": self.source_doc,
            "target_label": self.target_label,
            "hop_count": self.hop_count,
            "amendment_number": self.amendment_number,
            "effective_date": self.effective_date,
            "chunk_id": self.chunk_id,
        }


def build_graph_table_ddl(
    project_id: str,
    dataset_id: str,
    chunks_table_id: str,
    *,
    tier_profile: str = "multimodal",
    exclude_upload_prefix: str = "upl_",
    docs_table_id: str = GRAPH_DOCS_TABLE,
    sections_table_id: str = GRAPH_SECTIONS_TABLE,
    defines_table_id: str = GRAPH_DEFINES_TABLE,
    amends_table_id: str = GRAPH_AMENDS_TABLE,
    supersedes_table_id: str = GRAPH_SUPERSEDES_TABLE,
) -> tuple[str, ...]:
    """Return 5 idempotent SQL statements materializing graph node and edge tables.

    Preserves the BigQuery CTE projection invariant for ``UNNEST(SPLIT(...))`` (``raw_amends``
    projects ``norm_target`` before ``GROUP BY``).
    """
    proj, dataset, chunks_tbl = validate_table_fqn(project_id, dataset_id, chunks_table_id)
    if tier_profile not in BQ_TIERS:
        raise ValueError(f"tier_profile must be one of {BQ_TIERS}, got {tier_profile!r}")
    prefix = _validate_upload_prefix(exclude_upload_prefix)
    upload_filter = f"\n  AND NOT STARTS_WITH(solicitation_id, '{prefix}')" if prefix else ""
    docs_id = validate_table_id(docs_table_id)
    secs_id = validate_table_id(sections_table_id)
    def_id = validate_table_id(defines_table_id)
    amd_id = validate_table_id(amends_table_id)
    sup_id = validate_table_id(supersedes_table_id)

    src = f"`{proj}.{dataset}.{chunks_tbl}`"
    docs_tbl = f"`{proj}.{dataset}.{docs_id}`"
    secs_tbl = f"`{proj}.{dataset}.{secs_id}`"
    def_tbl = f"`{proj}.{dataset}.{def_id}`"
    amd_tbl = f"`{proj}.{dataset}.{amd_id}`"
    sup_tbl = f"`{proj}.{dataset}.{sup_id}`"

    docs_sql = f"""CREATE OR REPLACE TABLE {docs_tbl} AS
SELECT
  CONCAT(solicitation_id, '::', doc_name) AS doc_key,
  solicitation_id,
  doc_name,
  ANY_VALUE(doc_type) AS doc_type,
  MAX(COALESCE(amendment_number, 0)) AS amendment_number,
  CAST(MAX(effective_date) AS STRING) AS effective_date,
  ANY_VALUE(allowed_groups) AS allowed_groups
FROM {src}
WHERE tier_profile = '{tier_profile}'{upload_filter}
GROUP BY solicitation_id, doc_name;"""

    secs_sql = f"""CREATE OR REPLACE TABLE {secs_tbl} AS
WITH base_sections AS (
  SELECT DISTINCT
    solicitation_id,
    UPPER(TRIM(section_id)) AS section_id
  FROM {src}
  WHERE tier_profile = '{tier_profile}'{upload_filter}
    AND section_id IS NOT NULL
    AND TRIM(section_id) != ''
),
amended_sections AS (
  SELECT DISTINCT
    solicitation_id,
    UPPER(TRIM(target)) AS section_id
  FROM {src},
  UNNEST(SPLIT(IFNULL(amends_section, ''), ',')) AS target
  WHERE tier_profile = '{tier_profile}'{upload_filter}
    AND TRIM(target) != ''
),
all_sections AS (
  SELECT solicitation_id, section_id FROM base_sections
  UNION DISTINCT
  SELECT solicitation_id, section_id FROM amended_sections
)
SELECT
  CONCAT(solicitation_id, '::', section_id) AS section_key,
  solicitation_id,
  section_id
FROM all_sections;"""

    defines_sql = f"""CREATE OR REPLACE TABLE {def_tbl} AS
SELECT DISTINCT
  CONCAT(solicitation_id, '::', doc_name, '->DEF->', solicitation_id, '::', UPPER(TRIM(section_id))) AS edge_id,
  CONCAT(solicitation_id, '::', doc_name) AS doc_key,
  CONCAT(solicitation_id, '::', UPPER(TRIM(section_id))) AS section_key,
  solicitation_id
FROM {src}
WHERE tier_profile = '{tier_profile}'{upload_filter}
  AND COALESCE(amendment_number, 0) = 0
  AND section_id IS NOT NULL
  AND TRIM(section_id) != '';"""

    amends_sql = f"""CREATE OR REPLACE TABLE {amd_tbl} AS
WITH raw_amends AS (
  SELECT
    solicitation_id,
    doc_name,
    UPPER(TRIM(target)) AS norm_target,
    COALESCE(amendment_number, 0) AS amendment_number,
    effective_date,
    chunk_id
  FROM {src},
  UNNEST(SPLIT(IFNULL(amends_section, ''), ',')) AS target
  WHERE tier_profile = '{tier_profile}'{upload_filter}
    AND COALESCE(amendment_number, 0) > 0
    AND TRIM(target) != ''
)
SELECT
  CONCAT(solicitation_id, '::', doc_name, '->AMD->', solicitation_id, '::', norm_target) AS edge_id,
  CONCAT(solicitation_id, '::', doc_name) AS doc_key,
  CONCAT(solicitation_id, '::', norm_target) AS section_key,
  solicitation_id,
  MAX(amendment_number) AS amendment_number,
  CAST(MAX(effective_date) AS STRING) AS effective_date,
  ANY_VALUE(chunk_id) AS source_chunk_id
FROM raw_amends
GROUP BY solicitation_id, doc_name, norm_target;"""

    supersedes_sql = f"""CREATE OR REPLACE TABLE {sup_tbl} AS
WITH section_supersedes AS (
  SELECT DISTINCT
    a.doc_key AS amendment_doc_key,
    d.doc_key AS base_doc_key,
    s.section_id,
    a.solicitation_id,
    a.amendment_number,
    a.effective_date
  FROM {amd_tbl} a
  JOIN {def_tbl} d
    ON d.section_key = a.section_key
   AND d.solicitation_id = a.solicitation_id
  JOIN {secs_tbl} s
    ON s.section_key = a.section_key
  WHERE a.doc_key != d.doc_key
),
sequential_amendments AS (
  SELECT DISTINCT
    newer.doc_key AS amendment_doc_key,
    older.doc_key AS base_doc_key,
    CONCAT('AMENDMENT_', CAST(older.amendment_number AS STRING)) AS section_id,
    newer.solicitation_id,
    newer.amendment_number,
    newer.effective_date
  FROM {docs_tbl} newer
  JOIN {docs_tbl} older
    ON newer.solicitation_id = older.solicitation_id
   AND newer.amendment_number = older.amendment_number + 1
   AND older.amendment_number > 0
),
combined AS (
  SELECT * FROM section_supersedes
  UNION DISTINCT
  SELECT * FROM sequential_amendments
)
SELECT
  CONCAT(amendment_doc_key, '->SUP(', section_id, ')->', base_doc_key) AS edge_id,
  amendment_doc_key,
  base_doc_key,
  section_id,
  solicitation_id,
  amendment_number,
  effective_date
FROM combined;"""

    return (docs_sql, secs_sql, defines_sql, amends_sql, supersedes_sql)


def build_property_graph_ddl(
    project_id: str,
    dataset_id: str,
    graph_name: str,
    *,
    docs_table_id: str = GRAPH_DOCS_TABLE,
    sections_table_id: str = GRAPH_SECTIONS_TABLE,
    defines_table_id: str = GRAPH_DEFINES_TABLE,
    amends_table_id: str = GRAPH_AMENDS_TABLE,
    supersedes_table_id: str = GRAPH_SUPERSEDES_TABLE,
) -> str:
    """Return ``CREATE OR REPLACE PROPERTY GRAPH`` DDL mapping ``ContractDoc`` / ``ContractSection`` nodes & edges."""
    proj = validate_project_id(project_id)
    dataset = validate_dataset_id(dataset_id)
    gname = validate_graph_name(graph_name)
    docs_id = validate_table_id(docs_table_id)
    secs_id = validate_table_id(sections_table_id)
    def_id = validate_table_id(defines_table_id)
    amd_id = validate_table_id(amends_table_id)
    sup_id = validate_table_id(supersedes_table_id)
    return f"""CREATE OR REPLACE PROPERTY GRAPH `{proj}.{dataset}.{gname}`
NODE TABLES (
  `{proj}.{dataset}.{docs_id}` AS ContractDoc
    KEY (doc_key)
    LABEL ContractDoc
    PROPERTIES (doc_key, solicitation_id, doc_name, doc_type, amendment_number, effective_date),
  `{proj}.{dataset}.{secs_id}` AS ContractSection
    KEY (section_key)
    LABEL ContractSection
    PROPERTIES (section_key, solicitation_id, section_id)
)
EDGE TABLES (
  `{proj}.{dataset}.{def_id}` AS DEFINES_SECTION
    KEY (edge_id)
    SOURCE KEY (doc_key) REFERENCES ContractDoc (doc_key)
    DESTINATION KEY (section_key) REFERENCES ContractSection (section_key)
    LABEL DEFINES_SECTION
    PROPERTIES (edge_id, solicitation_id),
  `{proj}.{dataset}.{amd_id}` AS AMENDS_SECTION
    KEY (edge_id)
    SOURCE KEY (doc_key) REFERENCES ContractDoc (doc_key)
    DESTINATION KEY (section_key) REFERENCES ContractSection (section_key)
    LABEL AMENDS_SECTION
    PROPERTIES (edge_id, solicitation_id, amendment_number, effective_date, source_chunk_id),
  `{proj}.{dataset}.{sup_id}` AS SUPERSEDES_DOC
    KEY (edge_id)
    SOURCE KEY (amendment_doc_key) REFERENCES ContractDoc (doc_key)
    DESTINATION KEY (base_doc_key) REFERENCES ContractDoc (doc_key)
    LABEL SUPERSEDES_DOC
    PROPERTIES (edge_id, solicitation_id, section_id, amendment_number, effective_date)
);"""


def build_graph_expand_gql(
    project_id: str,
    dataset_id: str,
    chunks_table_id: str,
    graph_name: str,
    *,
    include_acl_filter: bool = False,
    limit: int = _DEFAULT_MAX_GRAPH_CHUNKS,
    max_hops: int = _DEFAULT_MAX_HOPS,
    tier_profile: str = "multimodal",
    exclude_upload_prefix: str = "upl_",
) -> str:
    """Build parameterized BigQuery ISO GQL ``GRAPH_TABLE`` query traversing 1..``max_hops`` edges.

    Deduplicates multi-edge joins via ``QUALIFY ROW_NUMBER() OVER (PARTITION BY c.chunk_id ...) = 1``.
    """
    proj, dataset, chunks_tbl = validate_table_fqn(project_id, dataset_id, chunks_table_id)
    gname = validate_graph_name(graph_name)
    _require_bounded_int("limit", limit, 1, 50)
    _require_bounded_int("max_hops", max_hops, 1, 5)
    if tier_profile not in BQ_TIERS:
        raise ValueError(f"tier_profile must be one of {BQ_TIERS}, got {tier_profile!r}")
    prefix = _validate_upload_prefix(exclude_upload_prefix)
    upload_clause = f"\n  AND NOT STARTS_WITH(c.solicitation_id, '{prefix}')" if prefix else ""
    acl_clause = f"\n  {ACL_PREDICATE_SQL.lstrip()}" if include_acl_filter else ""
    graph_fqn = f"`{proj}.{dataset}.{gname}`"
    chunks_fqn = f"`{proj}.{dataset}.{chunks_tbl}`"
    return f"""WITH doc_hops AS (
  SELECT
    amd_doc_key,
    amd_doc_name,
    amd_solicitation_id,
    base_doc_key,
    base_doc_name,
    hop_count,
    amd_number,
    amd_effective_date,
    'SUPERSEDES_DOC' AS edge_type,
    base_doc_name AS target_label
  FROM GRAPH_TABLE (
    {graph_fqn}
    MATCH p = (amd:ContractDoc)-[e:SUPERSEDES_DOC]->{{1,{max_hops}}}(base:ContractDoc)
    COLUMNS (
      amd.doc_key AS amd_doc_key,
      amd.doc_name AS amd_doc_name,
      amd.solicitation_id AS amd_solicitation_id,
      base.doc_key AS base_doc_key,
      base.doc_name AS base_doc_name,
      PATH_LENGTH(p) AS hop_count,
      amd.amendment_number AS amd_number,
      amd.effective_date AS amd_effective_date
    )
  )
  WHERE base_doc_key IN UNNEST(@seed_doc_keys)
),
section_hops AS (
  SELECT
    amd_doc_key,
    amd_doc_name,
    amd_solicitation_id,
    sec_key AS base_doc_key,
    sec_id AS base_doc_name,
    1 AS hop_count,
    amd_number,
    amd_effective_date,
    'AMENDS_SECTION' AS edge_type,
    sec_id AS target_label
  FROM GRAPH_TABLE (
    {graph_fqn}
    MATCH (amd:ContractDoc)-[a:AMENDS_SECTION]->(sec:ContractSection)
    COLUMNS (
      amd.doc_key AS amd_doc_key,
      amd.doc_name AS amd_doc_name,
      amd.solicitation_id AS amd_solicitation_id,
      sec.section_key AS sec_key,
      sec.section_id AS sec_id,
      a.amendment_number AS amd_number,
      a.effective_date AS amd_effective_date
    )
  )
  WHERE sec_key IN UNNEST(@seed_section_keys)
),
discovered AS (
  SELECT
    amd_doc_key,
    amd_doc_name,
    amd_solicitation_id,
    edge_type,
    target_label,
    MIN(hop_count) AS hop_count,
    MAX(amd_number) AS graph_amendment_number,
    MAX(amd_effective_date) AS graph_effective_date
  FROM (
    SELECT * FROM doc_hops
    UNION ALL
    SELECT * FROM section_hops
  )
  GROUP BY amd_doc_key, amd_doc_name, amd_solicitation_id, edge_type, target_label
)
SELECT
  c.chunk_id,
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
  d.edge_type,
  d.target_label,
  d.hop_count
FROM discovered d
JOIN {chunks_fqn} c
  ON c.solicitation_id = d.amd_solicitation_id
 AND c.doc_name = d.amd_doc_name
WHERE c.tier_profile = '{tier_profile}'{upload_clause}
  AND COALESCE(c.amendment_number, 0) > 0{acl_clause}
QUALIFY ROW_NUMBER() OVER (
  PARTITION BY c.chunk_id
  ORDER BY d.hop_count ASC, d.edge_type ASC, d.target_label ASC
) = 1
ORDER BY c.amendment_number DESC, d.hop_count ASC, c.page_number ASC, c.chunk_id ASC
LIMIT {limit};"""


def build_graph_amendment_lookup_gql(
    project_id: str,
    dataset_id: str,
    chunks_table_id: str,
    graph_name: str,
    *,
    limit: int = 6,
    include_acl_filter: bool = False,
    tier_profile: str = "multimodal",
) -> str:
    """Parameterized ISO GQL ``GRAPH_TABLE`` lookup for amendment chunks targeting ``@section_id``."""
    proj, dataset, chunks_tbl = validate_table_fqn(project_id, dataset_id, chunks_table_id)
    gname = validate_graph_name(graph_name)
    _require_bounded_int("limit", limit, 1, 20)
    if tier_profile not in BQ_TIERS:
        raise ValueError(f"tier_profile must be one of {BQ_TIERS}, got {tier_profile!r}")
    acl_clause = f"\n  {ACL_PREDICATE_SQL.lstrip()}" if include_acl_filter else ""
    graph_fqn = f"`{proj}.{dataset}.{gname}`"
    chunks_fqn = f"`{proj}.{dataset}.{chunks_tbl}`"
    return f"""WITH matched_amendments AS (
  SELECT DISTINCT
    amd_solicitation_id,
    amd_doc_name,
    sec_id,
    amd_number,
    amd_effective_date
  FROM GRAPH_TABLE (
    {graph_fqn}
    MATCH (amd:ContractDoc)-[a:AMENDS_SECTION]->(sec:ContractSection)
    COLUMNS (
      amd.solicitation_id AS amd_solicitation_id,
      amd.doc_name AS amd_doc_name,
      sec.section_id AS sec_id,
      a.amendment_number AS amd_number,
      a.effective_date AS amd_effective_date
    )
  )
  WHERE amd_solicitation_id = @solicitation_id
    AND (
      UPPER(sec_id) = UPPER(@section_id)
      OR STARTS_WITH(UPPER(sec_id), CONCAT(UPPER(@section_id), '.'))
      OR STARTS_WITH(UPPER(@section_id), CONCAT(UPPER(sec_id), '.'))
    )
)
SELECT
  c.chunk_id,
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
  c.bbox_source
FROM matched_amendments m
JOIN {chunks_fqn} c
  ON c.solicitation_id = m.amd_solicitation_id
 AND c.doc_name = m.amd_doc_name
WHERE c.tier_profile = '{tier_profile}'
  AND COALESCE(c.amendment_number, 0) > 0{acl_clause}
QUALIFY ROW_NUMBER() OVER (
  PARTITION BY c.chunk_id
  ORDER BY m.amd_number DESC, m.sec_id ASC
) = 1
ORDER BY c.amendment_number DESC, c.effective_date DESC, LENGTH(c.content) DESC, c.chunk_id
LIMIT {limit};"""


def extract_graph_seeds(
    candidates: Sequence[HybridCandidate],
    query: str,
    *,
    max_seed_docs: int = _DEFAULT_MAX_SEED_DOCS,
    max_seed_sections: int = _DEFAULT_MAX_SEED_SECTIONS,
    exclude_upload_prefix: str = "upl_",
    section_token_re: re.Pattern[str] = _DEFAULT_SECTION_TOKEN_RE,
) -> tuple[list[str], list[str]]:
    """Extract deterministic bounded ``(seed_doc_keys, seed_section_keys)`` from candidates and query."""
    doc_keys: list[str] = []
    seen_docs: set[str] = set()
    section_keys: list[str] = []
    seen_secs: set[str] = set()
    solicitations: list[str] = []
    seen_sols: set[str] = set()

    for cand in candidates:
        ch = cand.chunk
        sol = (ch.solicitation_id or "").strip()
        if not sol or (exclude_upload_prefix and sol.startswith(exclude_upload_prefix)):
            continue
        if sol not in seen_sols:
            seen_sols.add(sol)
            solicitations.append(sol)
        dkey = f"{sol}::{ch.doc_name}"
        if dkey not in seen_docs and len(doc_keys) < max_seed_docs:
            seen_docs.add(dkey)
            doc_keys.append(dkey)
        if ch.section_id and ch.section_id.strip():
            skey = f"{sol}::{ch.section_id.strip().upper()}"
            if skey not in seen_secs and len(section_keys) < max_seed_sections:
                seen_secs.add(skey)
                section_keys.append(skey)

    query_sections = [m.group(0).upper() for m in section_token_re.finditer(query or "")]
    for sol in solicitations[:4]:
        for sec in query_sections:
            skey = f"{sol}::{sec}"
            if skey not in seen_secs and len(section_keys) < max_seed_sections:
                seen_secs.add(skey)
                section_keys.append(skey)
    return doc_keys, section_keys


def run_graph_expand_job(
    bq_client: Any,
    sql: str,
    seed_doc_keys: Sequence[str],
    seed_section_keys: Sequence[str],
    timeout_seconds: int,
    *,
    caller_groups: tuple[str, ...] | None = None,
    require_sdk: bool = False,
) -> tuple[list[Any], dict[str, Any]]:
    """Execute a parameterized BigQuery Property Graph ISO GQL ``GRAPH_TABLE`` query."""
    specs: list[tuple[str, str, str, Any]] = [
        ("array", "seed_doc_keys", "STRING", list(seed_doc_keys)),
        ("array", "seed_section_keys", "STRING", list(seed_section_keys)),
    ]
    if caller_groups:
        specs.append(("array", "caller_groups", "STRING", list(caller_groups)))
    job_config = build_query_job_config(specs, require_sdk=require_sdk)
    job = bq_client.query(sql, job_config=job_config)
    rows = list(job.result(timeout=timeout_seconds))
    return rows, job_stats(job)


def row_to_graph_candidate(
    row: Any,
    rank: int,
    *,
    tier_profile: str = "multimodal",
) -> tuple[HybridCandidate, GraphHopEdge]:
    """Convert one GQL ``GRAPH_TABLE`` joined chunk row into ``(HybridCandidate, GraphHopEdge)``."""
    page = max(1, int(row_get(row, "page_number", 1) or 1))
    eff = row_get(row, "effective_date", None)
    amend_num = int(row_get(row, "amendment_number", 0) or 0)
    hop_count = max(1, int(row_get(row, "hop_count", 1) or 1))
    graph_rrf = round(0.032 / hop_count, 6)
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
        amendment_number=amend_num,
        effective_date=str(eff) if eff else None,
        amends_section=str(amends) if amends else None,
        page_number=page,
        bbox=row_bbox(row, page),
        content=str(row_get(row, "content", "") or ""),
        score=graph_rrf,
        layout_source=str(row_get(row, "layout_source", "") or LAYOUT_SOURCE),
        bbox_source=str(row_get(row, "bbox_source", "") or "page"),
    )
    cand = HybridCandidate(
        chunk=chunk,
        rrf_rank=rank,
        rrf_score=graph_rrf,
        vector_rank=None,
        lexical_rank=None,
        vector_distance=None,
        lexical_score=None,
    )
    edge = GraphHopEdge(
        edge_type=str(row_get(row, "edge_type", "AMENDS_SECTION") or "AMENDS_SECTION"),
        source_doc=chunk.doc_name,
        target_label=str(row_get(row, "target_label", "") or chunk.amends_section or ""),
        hop_count=hop_count,
        amendment_number=amend_num,
        effective_date=chunk.effective_date,
        chunk_id=chunk.chunk_id,
    )
    return cand, edge


def merge_graph_candidates(
    seed_candidates: Sequence[HybridCandidate],
    graph_candidates: Sequence[HybridCandidate],
    *,
    max_total: int = 50,
) -> tuple[list[HybridCandidate], int]:
    """Merge GQL-discovered amendment chunks ahead of lower-ranked seeds, deduplicating by ``chunk_id``."""
    seeds = list(seed_candidates)
    seen: set[str] = {c.chunk.chunk_id for c in seeds}
    added: list[HybridCandidate] = []
    for gc in graph_candidates:
        if gc.chunk.chunk_id not in seen:
            seen.add(gc.chunk.chunk_id)
            added.append(gc)
    if not added:
        return seeds[:max_total], 0
    kept_added = added[:max_total]
    head_keep = max(0, max_total - len(kept_added))
    return seeds[:head_keep] + kept_added, len(kept_added)


@dataclass(frozen=True)
class BigQueryGraphRagConfig(BigQueryMultimodalConfig):
    """Domain-agnostic configuration for ``BigQueryGraphRagEngine`` (``graph_name`` is required)."""

    graph_name: str = field(kw_only=True)
    max_graph_chunks: int = _DEFAULT_MAX_GRAPH_CHUNKS
    max_seed_docs: int = _DEFAULT_MAX_SEED_DOCS
    max_seed_sections: int = _DEFAULT_MAX_SEED_SECTIONS
    max_hops: int = _DEFAULT_MAX_HOPS
    section_token_pattern: str = DEFAULT_SECTION_TOKEN_PATTERN
    docs_table_id: str = GRAPH_DOCS_TABLE
    sections_table_id: str = GRAPH_SECTIONS_TABLE
    defines_table_id: str = GRAPH_DEFINES_TABLE
    amends_table_id: str = GRAPH_AMENDS_TABLE
    supersedes_table_id: str = GRAPH_SUPERSEDES_TABLE

    def __post_init__(self) -> None:
        super().__post_init__()
        validate_graph_name(self.graph_name)
        _require_bounded_int("max_graph_chunks", self.max_graph_chunks, 1, 50)
        _require_bounded_int("max_seed_docs", self.max_seed_docs, 1, 100)
        _require_bounded_int("max_seed_sections", self.max_seed_sections, 1, 100)
        _require_bounded_int("max_hops", self.max_hops, 1, 5)
        if not isinstance(self.section_token_pattern, str) or not self.section_token_pattern:
            raise ValueError("section_token_pattern must be a non-empty regex string")
        try:
            re.compile(self.section_token_pattern, re.IGNORECASE)
        except re.error as exc:
            raise ValueError(f"section_token_pattern is not a valid regex: {exc}") from exc
        for tbl in (
            self.docs_table_id,
            self.sections_table_id,
            self.defines_table_id,
            self.amends_table_id,
            self.supersedes_table_id,
        ):
            validate_table_id(tbl)

    @property
    def graph_fqn(self) -> str:
        """Return ``project_id.dataset_id.graph_name``."""
        return f"{self.project_id}.{self.dataset_id}.{self.graph_name}"


class BigQueryGraphRagEngine(BigQueryMultimodalEngine):
    """BigQuery Property Graph (ISO GQL) + Multimodal Hybrid RRF + Rerank RAG engine."""

    engine_id: str = "bigquery_graphrag"
    engine_label: str = "BigQuery GraphRAG (Property Graph · GQL)"
    tier_profile: str = "multimodal"
    stages: tuple[str, ...] = (
        "query_prep",
        "embed_query",
        "retrieve",
        "graph_expand",
        "rerank",
        "synthesize",
        "evaluate",
    )

    def __init__(
        self,
        config: BigQueryGraphRagConfig,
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
        if not isinstance(config, BigQueryGraphRagConfig):
            raise TypeError(f"config must be a BigQueryGraphRagConfig instance, got {type(config).__name__}")
        super().__init__(
            config,
            bq_client=bq_client,
            genai_client=genai_client,
            synthesizer=synthesizer,
            model_spec=model_spec,
            ranking_client=ranking_client,
            pricing=pricing,
            embed_config_factory=embed_config_factory,
            credentials=credentials,
            registry=registry,
            token_provider=token_provider,
        )
        self.config: BigQueryGraphRagConfig = config
        self._section_token_re = re.compile(config.section_token_pattern, re.IGNORECASE)

    async def _graph_expand(
        self,
        candidates: list[HybridCandidate],
        query: str,
        solicitation_filter: str | None,
        bq_client: Any,
        emitter: StageEmitter,
        *,
        caller_access: CallerAccessContext | None = None,
        max_total: int | None = None,
    ) -> tuple[list[HybridCandidate], list[GraphHopEdge], int]:
        cleaned_filter = normalize_solicitation_filter(solicitation_filter)
        upload_prefix = self.config.exclude_upload_prefix
        if cleaned_filter and upload_prefix and cleaned_filter.startswith(upload_prefix):
            await emitter.skipped(
                "graph_expand",
                reason="Upload-prefixed scope uses dynamic hybrid retrieval (no pre-built property graph)",
            )
            return candidates, [], 0

        seed_docs, seed_secs = extract_graph_seeds(
            candidates,
            query,
            max_seed_docs=self.config.max_seed_docs,
            max_seed_sections=self.config.max_seed_sections,
            exclude_upload_prefix=upload_prefix,
            section_token_re=self._section_token_re,
        )
        if not seed_docs and not seed_secs:
            await emitter.skipped("graph_expand", reason="0 seed document/section keys available for GQL traversal")
            return candidates, [], 0

        restricted = bool(caller_access is not None and caller_access.is_restricted)
        caller_groups = caller_access.effective_groups if restricted and caller_access is not None else None
        gql = build_graph_expand_gql(
            self.config.project_id,
            self.config.dataset_id,
            self.config.table_id,
            self.config.graph_name,
            include_acl_filter=restricted,
            limit=self.config.max_graph_chunks,
            max_hops=self.config.max_hops,
            tier_profile=self.config.tier_profile,
            exclude_upload_prefix=upload_prefix,
        )
        req_params: dict[str, Any] = {
            "seed_doc_keys": seed_docs,
            "seed_section_keys": seed_secs,
        }
        if caller_groups:
            req_params["caller_groups"] = list(caller_groups)

        async with self.stage(
            emitter,
            "graph_expand",
            label="BigQuery Property Graph expansion (ISO GQL)",
            service=GRAPH_SERVICE,
            request={
                "graph": f"{self.config.dataset_id}.{self.config.graph_name}",
                "sql": gql,
                "parameters": req_params,
            },
        ) as ctx:
            rows, stats = await self.blocking(
                run_graph_expand_job,
                bq_client,
                gql,
                seed_docs,
                seed_secs,
                self.config.query_timeout_seconds,
                caller_groups=caller_groups,
            )
            parsed = [
                row_to_graph_candidate(r, idx, tier_profile=self.config.tier_profile)
                for idx, r in enumerate(rows, start=1)
            ]
            graph_cands = [pair[0] for pair in parsed]
            edges = [pair[1] for pair in parsed]
            cap = int(max_total or self.config.candidate_k)
            merged, added_count = merge_graph_candidates(candidates, graph_cands, max_total=cap)
            ctx.payload = {
                "graph_name": f"{self.config.dataset_id}.{self.config.graph_name}",
                "query_language": "ISO GQL (GRAPH_TABLE)",
                "seed_docs_count": len(seed_docs),
                "seed_sections_count": len(seed_secs),
                "seed_docs": seed_docs[:12],
                "seed_sections": seed_secs[:12],
                "edges_traversed": len(edges),
                "traversed_edges": [e.to_dict() for e in edges],
                "graph_chunks_returned": len(graph_cands),
                "graph_chunks_added": added_count,
                "merged_candidates": len(merged),
                **stats,
                **(
                    {**acl_stage_metadata(self.engine_id, caller_access), "acl_access_denied": len(merged) == 0}
                    if restricted
                    else {}
                ),
            }
        return merged, edges, added_count

    async def search_graphrag(
        self,
        query: str,
        *,
        solicitation_filter: str | None = None,
        element_types: tuple[str, ...] = (),
        genai_client: Any | None = None,
        bq_client: Any | None = None,
        emitter: StageEmitter,
        caller_access: CallerAccessContext | None = None,
        candidate_k: int | None = None,
        top_k: int | None = None,
        rerank: bool | None = None,
    ) -> MultimodalSearch:
        """Reusable GraphRAG retrieval pipeline without synthesis."""
        cleaned = self.validate_query_inputs(query, solicitation_filter)
        cleaned_filter = normalize_solicitation_filter(solicitation_filter)
        bq = bq_client if bq_client is not None else self._get_bigquery_client()
        genai = genai_client if genai_client is not None else self._get_genai_client()
        prepared = prepare_multimodal_query(
            cleaned,
            acronym_expansions=self.config.acronym_expansions,
            intent_keywords=self.config.element_intent_keywords,
        )
        vector, emb_tokens = await embed_query_stage(
            self,
            prepared.base.prepared,
            genai,
            emitter,
            model=self.config.embedding_model,
            config_factory=self._embed_config_factory,
        )
        seeds = await self._retrieve_multimodal(
            vector,
            prepared.base.original,
            cleaned_filter,
            bq,
            emitter,
            caller_access=caller_access,
        )
        merged, _, _ = await self._graph_expand(
            seeds,
            prepared.base.original,
            cleaned_filter,
            bq,
            emitter,
            caller_access=caller_access,
            max_total=candidate_k,
        )
        kept = [c for c in merged if not element_types or c.chunk.element_type in element_types]
        if self.config.dedupe_headings:
            kept, _ = dedupe_heading_stubs(kept)
        eff_top = int(top_k or self.config.rerank_top_n)
        do_rerank = self.config.use_reranker if rerank is None else bool(rerank)
        if do_rerank and kept:
            ranked = await self._rerank(prepared.base.original, kept, emitter)
            top = tuple(replace(r.candidate.chunk, score=round(r.rerank_score, 4)) for r in ranked[:eff_top])
            billed = rank_billed_counts(len(kept))
        else:
            top = tuple(c.chunk for c in kept[:eff_top])
            billed = 0
        return MultimodalSearch(
            chunks=top,
            candidates=len(merged),
            filtered_candidates=len(kept),
            embedding_tokens=emb_tokens,
            rank_billed_counts=billed,
            stage_records=self.stage_log_of(emitter),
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
        """Execute ``query_prep -> embed_query -> retrieve -> graph_expand -> rerank -> synthesize``."""
        _ = question_id
        cleaned = self.validate_query_inputs(query, solicitation_filter)
        if caller_access is not None and not isinstance(caller_access, CallerAccessContext):
            raise TypeError("caller_access must be a CallerAccessContext or None")
        cleaned_filter = normalize_solicitation_filter(solicitation_filter)
        start = time.perf_counter()

        bq_client = self._get_bigquery_client()
        genai_client = self._get_genai_client()

        prepared = await self._query_prep_multimodal(cleaned, emitter)
        vector, embedding_tokens = await embed_query_stage(
            self,
            prepared.base.prepared,
            genai_client,
            emitter,
            model=self.config.embedding_model,
            config_factory=self._embed_config_factory,
        )
        seeds = await self._retrieve_multimodal(
            vector,
            prepared.base.original,
            cleaned_filter,
            bq_client,
            emitter,
            caller_access=caller_access,
        )
        merged, edges, added_count = await self._graph_expand(
            seeds,
            prepared.base.original,
            cleaned_filter,
            bq_client,
            emitter,
            caller_access=caller_access,
        )
        if not merged and caller_access is not None and caller_access.is_restricted:
            spec = self._resolve_model_spec(synthesizer=synthesizer, model_spec=model_spec)
            return await self._acl_refusal_result(
                query=cleaned,
                caller_access=caller_access,
                embedding_tokens=embedding_tokens,
                spec=spec,
                emitter=emitter,
                start_perf=start,
                layout_source=LAYOUT_SOURCE,
                skip_rerank_reason=f"0 authorized chunks after BigQuery RLS + GQL ({caller_access.persona_id})",
            )

        deduped = dedupe_heading_stubs(merged)[0] if self.config.dedupe_headings else merged
        top, reranker_used, rank_cost = await self._select_top_chunks(prepared.base.original, deduped, emitter)
        synth, spec = self._resolve_synthesis(
            synthesizer=synthesizer,
            model_spec=model_spec,
            genai_client=genai_client,
        )
        answer, usage = await self._synthesize_multimodal(
            cleaned,
            top,
            emitter,
            embedding_tokens,
            synthesizer=synth,
            spec=spec,
            extra_payload={
                "context_order": "authority_amendment_first",
                "graph_edges_traversed": len(edges),
                "graph_chunks_added": added_count,
            },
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
            flags=EngineFlags(reranker_used=reranker_used, adk_runner_used=False, layout_source=LAYOUT_SOURCE),
        )


BigQueryGraphRAGEngine = BigQueryGraphRagEngine

__all__ = [
    "BigQueryGraphRAGEngine",
    "BigQueryGraphRagConfig",
    "BigQueryGraphRagEngine",
    "DEFAULT_SECTION_TOKEN_PATTERN",
    "GRAPH_AMENDS_TABLE",
    "GRAPH_DEFINES_TABLE",
    "GRAPH_DOCS_TABLE",
    "GRAPH_SECTIONS_TABLE",
    "GRAPH_SERVICE",
    "GRAPH_SUPERSEDES_TABLE",
    "GRAPH_TABLE_NAMES",
    "GraphHopEdge",
    "LAYOUT_SOURCE",
    "build_graph_amendment_lookup_gql",
    "build_graph_expand_gql",
    "build_graph_table_ddl",
    "build_property_graph_ddl",
    "extract_graph_seeds",
    "merge_graph_candidates",
    "row_to_graph_candidate",
    "run_graph_expand_job",
]
