"""BigQuery Naive Vector RAG engine (``VECTOR_SEARCH`` COSINE) and shared BigQuery helpers.

Pure Python stdlib at import time — zero third-party imports. ``google.cloud.bigquery`` and
``google.genai`` are imported lazily only inside default client helpers (or SDK-backed parameter
builders), raising an actionable ``ModuleNotFoundError`` pointing at
``pip install 'rag-composer[bigquery]'`` when missing.

Stages: ``query_prep -> embed_query -> retrieve -> synthesize`` (``evaluate`` is owned by the
evaluator). All user inputs enter strictly through parameterized BigQuery query parameters; SQL
identifiers are validated eagerly against strict regex allowlists.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import re
import threading
import time
from typing import Any, Callable

from rag_composer.core.acl import CallerAccessContext, acl_refusal_answer, acl_stage_metadata
from rag_composer.core.config import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_THINKING_LEVEL,
    VALID_THINKING_LEVELS,
)
from rag_composer.core.models import (
    BoundingBox,
    DocumentChunk,
    EngineFlags,
    EngineResult,
    TokenUsage,
    _SerializableMixin,
)
from rag_composer.core.pricing import PriceRegistry, cost_from_usage
from rag_composer.core.telemetry import StageEmitter
from rag_composer.engines.base import BaseRAGEngine
from rag_composer.engines.common_stages import embed_query_stage, format_context_block, synthesize_stage
from rag_composer.engines.embeddings import embed_config
from rag_composer.engines.synthesis import (
    PROVIDER_VERTEX_GEMINI,
    ModelSpecLike,
    SynthesisModelSpec,
    Synthesizer,
    build_synthesizer,
)

BQ_TIERS: tuple[str, ...] = ("naive", "hybrid", "multimodal")
VALID_EMBEDDING_COLUMNS: tuple[str, ...] = ("embedding", "embedding_multimodal")
ACL_PREDICATE_SQL: str = (
    " AND EXISTS(SELECT 1 FROM UNNEST(allowed_groups) AS acl_g WHERE acl_g IN UNNEST(@caller_groups))"
)

_DEFAULT_TOP_K = 5
_EMBEDDING_PREVIEW_DIMS = 4
_MAX_CONTEXT_CHUNK_CHARS = 2400

_PROJECT_ID_RE = re.compile(r"(?!.*--)[A-Za-z0-9][A-Za-z0-9_-]{0,127}")
_DATASET_ID_RE = re.compile(r"[A-Za-z0-9_]{1,128}")
_TABLE_ID_RE = re.compile(r"[A-Za-z0-9_]{1,128}")
_GRAPH_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,62}")
_BQ_LOCATION_RE = re.compile(r"[A-Za-z][A-Za-z0-9-]{0,31}")
_GENAI_LOCATION_RE = re.compile(r"[a-z][a-z0-9-]{1,30}")
_MODEL_ID_RE = re.compile(r"[a-z0-9][a-z0-9._-]{0,110}(?:@[a-z0-9._-]{1,16})?")
_UPLOAD_PREFIX_RE = re.compile(r"[A-Za-z0-9_]{1,32}")


def _require_bounded_int(name: str, value: Any, low: int, high: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or not (low <= value <= high):
        raise ValueError(f"{name} must be an integer between {low} and {high}, got {value!r}")


def _require_pattern(value: Any, name: str, pattern: re.Pattern[str], hint: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, got {type(value).__name__}")
    if not value or not pattern.fullmatch(value):
        raise ValueError(f"Invalid SQL identifier for {name}: {value!r} ({hint})")
    return value


def validate_project_id(value: str) -> str:
    """Validate a GCP/BigQuery project identifier with a strict regex allowlist."""
    return _require_pattern(
        value,
        "project_id",
        _PROJECT_ID_RE,
        "expected [A-Za-z0-9][A-Za-z0-9_-]{0,127} without '--'",
    )


def validate_dataset_id(value: str) -> str:
    """Validate a BigQuery dataset identifier with a strict regex allowlist."""
    return _require_pattern(value, "dataset_id", _DATASET_ID_RE, "expected [A-Za-z0-9_]{1,128}")


def validate_table_id(value: str) -> str:
    """Validate a BigQuery table identifier with a strict regex allowlist."""
    return _require_pattern(value, "table_id", _TABLE_ID_RE, "expected [A-Za-z0-9_]{1,128}")


def validate_graph_name(value: str) -> str:
    """Validate a BigQuery Property Graph identifier with a strict regex allowlist."""
    return _require_pattern(value, "graph_name", _GRAPH_NAME_RE, "expected [A-Za-z_][A-Za-z0-9_]{0,62}")


def validate_sql_identifier(value: str, name: str = "identifier", *, kind: str | None = None) -> str:
    """Validate a BigQuery SQL identifier (``project``, ``dataset``, ``table``, or ``graph``)."""
    resolved_kind = kind
    if resolved_kind is None:
        if name == "project_id":
            resolved_kind = "project"
        elif name == "dataset_id":
            resolved_kind = "dataset"
        elif name in ("graph_name", "graph_id"):
            resolved_kind = "graph"
        else:
            resolved_kind = "table"
    if resolved_kind == "project":
        return _require_pattern(value, name, _PROJECT_ID_RE, "expected [A-Za-z0-9][A-Za-z0-9_-]{0,127} without '--'")
    if resolved_kind == "dataset":
        return _require_pattern(value, name, _DATASET_ID_RE, "expected [A-Za-z0-9_]{1,128}")
    if resolved_kind == "graph":
        return _require_pattern(value, name, _GRAPH_NAME_RE, "expected [A-Za-z_][A-Za-z0-9_]{0,62}")
    if resolved_kind == "table":
        return _require_pattern(value, name, _TABLE_ID_RE, "expected [A-Za-z0-9_]{1,128}")
    raise ValueError(f"Unsupported identifier kind {resolved_kind!r}; expected project, dataset, table, or graph")


def validate_table_fqn(project_id: str, dataset_id: str, table_id: str) -> tuple[str, str, str]:
    """Validate and return ``(project_id, dataset_id, table_id)``."""
    return validate_project_id(project_id), validate_dataset_id(dataset_id), validate_table_id(table_id)


def _validate_upload_prefix(prefix: str) -> str:
    if not isinstance(prefix, str):
        raise TypeError("exclude_upload_prefix must be a string")
    if prefix == "":
        return ""
    if not _UPLOAD_PREFIX_RE.fullmatch(prefix):
        raise ValueError(f"exclude_upload_prefix must match [A-Za-z0-9_]{{1,32}} or be empty, got {prefix!r}")
    return prefix


def normalize_solicitation_filter(solicitation_filter: str | None) -> str | None:
    """Strip an optional solicitation filter, returning ``None`` when absent or blank."""
    if solicitation_filter is None:
        return None
    if not isinstance(solicitation_filter, str):
        raise TypeError("solicitation_filter must be a string or None")
    cleaned = solicitation_filter.strip()
    return cleaned or None


def scope_predicate_sql(
    *,
    include_solicitation_filter: bool,
    exclude_upload_prefix: str = "upl_",
    alias: str = "",
) -> str:
    """Build the SQL predicate fragment restricting ``solicitation_id`` (parameterized when filtered)."""
    if alias:
        validate_sql_identifier(alias, "alias")
    col = f"{alias}.solicitation_id" if alias else "solicitation_id"
    if include_solicitation_filter:
        return f" AND {col} = @solicitation_id"
    prefix = _validate_upload_prefix(exclude_upload_prefix)
    if not prefix:
        return ""
    return f" AND NOT STARTS_WITH({col}, '{prefix}')"


@dataclass(frozen=True)
class BigQueryScalarParam:
    """Pure-stdlib fallback matching ``google.cloud.bigquery.ScalarQueryParameter`` for injected fakes."""

    name: str
    type_: str
    value: Any


@dataclass(frozen=True)
class BigQueryArrayParam:
    """Pure-stdlib fallback matching ``google.cloud.bigquery.ArrayQueryParameter`` for injected fakes."""

    name: str
    array_type: str
    values: list[Any]


@dataclass(frozen=True)
class BigQueryJobConfig:
    """Pure-stdlib fallback matching ``google.cloud.bigquery.QueryJobConfig`` for injected fakes."""

    query_parameters: list[Any]


def import_bigquery() -> Any:
    """Lazily import ``google.cloud.bigquery``, raising actionable install guidance if absent."""
    try:
        from google.cloud import bigquery
    except ImportError as exc:
        raise ModuleNotFoundError(
            "BigQuery engines require the [bigquery] extra: pip install 'rag-composer[bigquery]'",
            name="google.cloud.bigquery",
        ) from exc
    return bigquery


def import_genai() -> Any:
    """Lazily import ``google.genai``, raising actionable install guidance if absent."""
    try:
        from google import genai
    except ImportError as exc:
        raise ModuleNotFoundError(
            "BigQuery engines require the [bigquery] extra (includes google-genai): pip install 'rag-composer[bigquery]'",
            name="google.genai",
        ) from exc
    return genai


def build_query_job_config(
    param_specs: list[tuple[str, str, str, Any]],
    *,
    require_sdk: bool = False,
) -> Any:
    """Build a BigQuery ``QueryJobConfig`` from ``(kind, name, bq_type, value)`` tuples.

    Uses real ``google.cloud.bigquery`` objects whenever installed. When ``require_sdk=False``
    and the SDK is absent (for example, unit tests with an injected fake ``bq_client``), returns
    attribute-compatible stdlib dataclasses instead.
    """
    try:
        bigquery = import_bigquery()
    except ModuleNotFoundError:
        if require_sdk:
            raise
        bigquery = None

    params: list[Any] = []
    for kind, name, bq_type, value in param_specs:
        if kind == "scalar":
            params.append(
                bigquery.ScalarQueryParameter(name, bq_type, value)
                if bigquery is not None
                else BigQueryScalarParam(name=name, type_=bq_type, value=value)
            )
        elif kind == "array":
            values = list(value)
            params.append(
                bigquery.ArrayQueryParameter(name, bq_type, values)
                if bigquery is not None
                else BigQueryArrayParam(name=name, array_type=bq_type, values=values)
            )
        else:
            raise ValueError(f"Unsupported parameter kind {kind!r}; expected 'scalar' or 'array'")
    return bigquery.QueryJobConfig(query_parameters=params) if bigquery is not None else BigQueryJobConfig(params)


def create_bigquery_client(
    config: BigQueryEngineConfig,
    *,
    credentials: Any | None = None,
) -> Any:
    """Construct a live ``google.cloud.bigquery.Client`` lazily from ``config``."""
    bigquery = import_bigquery()
    kwargs: dict[str, Any] = {"project": config.project_id}
    if config.location:
        kwargs["location"] = config.location
    if credentials is not None:
        kwargs["credentials"] = credentials
    return bigquery.Client(**kwargs)


def create_genai_client(
    config: BigQueryEngineConfig,
    *,
    credentials: Any | None = None,
) -> Any:
    """Construct a live Vertex AI ``google.genai.Client`` lazily from ``config``."""
    genai = import_genai()
    kwargs: dict[str, Any] = {
        "vertexai": True,
        "project": config.project_id,
        "location": config.genai_location,
    }
    if credentials is not None:
        kwargs["credentials"] = credentials
    return genai.Client(**kwargs)


def job_stats(job: Any) -> dict[str, Any]:
    """Extract measured BigQuery job statistics from a completed query job."""
    return {
        "job_id": str(getattr(job, "job_id", "") or ""),
        "bytes_processed": int(getattr(job, "total_bytes_processed", 0) or 0),
        "slot_millis": int(getattr(job, "slot_millis", 0) or 0),
        "cache_hit": bool(getattr(job, "cache_hit", False)),
    }


def row_get(row: Any, key: str, default: Any = None) -> Any:
    """Read a column from either a mapping/BigQuery ``Row`` or an attribute-bearing object."""
    if isinstance(row, Mapping):
        return row.get(key, default)
    return getattr(row, key, default)


def row_bbox(row: Any, page_num: int) -> BoundingBox:
    """Read the STRUCT ``bbox`` from a row; a missing/NULL bbox maps to the full normalized page."""
    raw = row_get(row, "bbox", None)
    if isinstance(raw, Mapping) and raw:
        return BoundingBox(
            page=int(raw.get("page", page_num)),
            x0=float(raw["x0"]),
            y0=float(raw["y0"]),
            x1=float(raw["x1"]),
            y1=float(raw["y1"]),
        )
    return BoundingBox(page=page_num, x0=0.0, y0=0.0, x1=1.0, y1=1.0)


def row_to_document_chunk(row: Any, *, tier_profile: str = "naive") -> DocumentChunk:
    """Convert a BigQuery ``VECTOR_SEARCH`` row into a validated ``DocumentChunk``."""
    page_num = max(1, int(row_get(row, "page_number", 1) or 1))
    effective = row_get(row, "effective_date", None)
    similarity = row_get(row, "similarity_score", None)
    if similarity is None:
        distance = row_get(row, "distance", None)
        similarity = (1.0 - float(distance)) if distance is not None else 0.0
    section = row_get(row, "section_id", None)
    amends = row_get(row, "amends_section", None)
    return DocumentChunk(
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
        score=round(float(similarity), 4),
        layout_source=str(row_get(row, "layout_source", "") or ""),
        bbox_source=str(row_get(row, "bbox_source", "") or ""),
    )


@dataclass(frozen=True)
class BigQueryEngineConfig(_SerializableMixin):
    """Domain-agnostic base configuration for BigQuery-backed RAG engines."""

    project_id: str
    dataset_id: str
    table_id: str
    location: str | None = None
    genai_location: str = "global"
    default_model: str = DEFAULT_GEMINI_MODEL
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    thinking_level: str = DEFAULT_THINKING_LEVEL
    query_timeout_seconds: int = 90
    tier_profile: str = "naive"
    embedding_column: str = "embedding"
    top_k: int = _DEFAULT_TOP_K
    max_citations: int = _DEFAULT_TOP_K
    exclude_upload_prefix: str = "upl_"
    synthesis_instruction: str | None = None

    def __post_init__(self) -> None:
        validate_project_id(self.project_id)
        validate_dataset_id(self.dataset_id)
        validate_table_id(self.table_id)
        if self.location is not None:
            _require_pattern(self.location, "location", _BQ_LOCATION_RE, "expected e.g. 'US', 'EU', or 'us-central1'")
        _require_pattern(self.genai_location, "genai_location", _GENAI_LOCATION_RE, "expected e.g. 'global'")
        _require_pattern(self.default_model, "default_model", _MODEL_ID_RE, "expected valid publisher model id")
        _require_pattern(self.embedding_model, "embedding_model", _MODEL_ID_RE, "expected valid embedding model id")
        if not isinstance(self.thinking_level, str) or self.thinking_level.lower() not in VALID_THINKING_LEVELS:
            raise ValueError(
                f"thinking_level must be one of {VALID_THINKING_LEVELS}, got {self.thinking_level!r}"
            )
        _require_bounded_int("query_timeout_seconds", self.query_timeout_seconds, 1, 300)
        if self.tier_profile not in BQ_TIERS:
            raise ValueError(f"tier_profile must be one of {BQ_TIERS}, got {self.tier_profile!r}")
        if self.embedding_column not in VALID_EMBEDDING_COLUMNS:
            raise ValueError(
                f"embedding_column must be one of {VALID_EMBEDDING_COLUMNS}, got {self.embedding_column!r}"
            )
        _require_bounded_int("top_k", self.top_k, 1, 100)
        _require_bounded_int("max_citations", self.max_citations, 1, 50)
        _validate_upload_prefix(self.exclude_upload_prefix)
        if self.synthesis_instruction is not None and (
            not isinstance(self.synthesis_instruction, str) or not self.synthesis_instruction.strip()
        ):
            raise ValueError("synthesis_instruction must be a non-empty string or None")

    @property
    def table_fqn(self) -> str:
        """Return ``project_id.dataset_id.table_id``."""
        return f"{self.project_id}.{self.dataset_id}.{self.table_id}"


@dataclass(frozen=True)
class BigQueryNaiveConfig(BigQueryEngineConfig):
    """Configuration for ``BigQueryNaiveEngine`` (dense COSINE ``VECTOR_SEARCH``)."""

    tier_profile: str = "naive"
    embedding_column: str = "embedding"
    top_k: int = _DEFAULT_TOP_K


def build_vector_search_sql(
    project_id: str,
    dataset_id: str,
    table_id: str,
    top_k: int = _DEFAULT_TOP_K,
    include_solicitation_filter: bool = False,
    *,
    tier_profile: str = "naive",
    embedding_column: str = "embedding",
    include_acl_filter: bool = False,
    exclude_upload_prefix: str = "upl_",
) -> str:
    """Build parameterized BigQuery ``VECTOR_SEARCH`` SQL for pre-filtered dense COSINE retrieval."""
    proj, dataset, table = validate_table_fqn(project_id, dataset_id, table_id)
    _require_bounded_int("top_k", top_k, 1, 100)
    if tier_profile not in BQ_TIERS:
        raise ValueError(f"tier_profile must be one of {BQ_TIERS}, got {tier_profile!r}")
    if embedding_column not in VALID_EMBEDDING_COLUMNS:
        raise ValueError(f"embedding_column must be one of {VALID_EMBEDDING_COLUMNS}, got {embedding_column!r}")

    fqn = f"{proj}.{dataset}.{table}"
    sol_predicate = scope_predicate_sql(
        include_solicitation_filter=include_solicitation_filter,
        exclude_upload_prefix=exclude_upload_prefix,
    )
    acl_predicate = ACL_PREDICATE_SQL if include_acl_filter else ""
    base_subquery = f"(SELECT * FROM `{fqn}` WHERE tier_profile = '{tier_profile}'{sol_predicate}{acl_predicate})"
    return f"""SELECT
  base.chunk_id,
  base.solicitation_id,
  base.doc_name,
  base.doc_type,
  base.element_type,
  base.section_id,
  base.amendment_number,
  base.effective_date,
  base.amends_section,
  base.page_number,
  base.bbox,
  base.content,
  base.layout_source,
  base.bbox_source,
  (1.0 - distance) AS similarity_score
FROM VECTOR_SEARCH(
  {base_subquery},
  '{embedding_column}',
  (SELECT @query_embedding AS {embedding_column}),
  top_k => {top_k},
  distance_type => 'COSINE'
)
ORDER BY distance ASC
LIMIT {top_k};
"""


def run_vector_search_job(
    bq_client: Any,
    sql: str,
    embedding_vec: list[float],
    solicitation_filter: str | None,
    timeout_seconds: int,
    *,
    caller_groups: tuple[str, ...] | None = None,
    require_sdk: bool = False,
) -> tuple[list[Any], dict[str, Any]]:
    """Execute a parameterized ``VECTOR_SEARCH`` query and return ``(rows, job_stats)``."""
    cleaned_filter = normalize_solicitation_filter(solicitation_filter)
    specs: list[tuple[str, str, str, Any]] = [
        ("array", "query_embedding", "FLOAT64", [float(v) for v in embedding_vec]),
    ]
    if cleaned_filter:
        specs.append(("scalar", "solicitation_id", "STRING", cleaned_filter))
    if caller_groups:
        specs.append(("array", "caller_groups", "STRING", list(caller_groups)))
    job_config = build_query_job_config(specs, require_sdk=require_sdk)
    job = bq_client.query(sql, job_config=job_config)
    rows = list(job.result(timeout=timeout_seconds))
    return rows, job_stats(job)


class BigQueryNaiveEngine(BaseRAGEngine):
    """Naive Vector RAG engine backed by BigQuery ``VECTOR_SEARCH`` (COSINE)."""

    engine_id: str = "level1_naive"
    engine_label: str = "BigQuery Naive Vector RAG"
    tier_profile: str = "naive"
    stages: tuple[str, ...] = ("query_prep", "embed_query", "retrieve", "synthesize", "evaluate")

    def __init__(
        self,
        config: BigQueryEngineConfig,
        *,
        bq_client: Any | None = None,
        genai_client: Any | None = None,
        synthesizer: Synthesizer | None = None,
        model_spec: ModelSpecLike | None = None,
        pricing: PriceRegistry | None = None,
        embed_config_factory: Callable[[str], Any] | None = None,
        credentials: Any | None = None,
    ) -> None:
        if not isinstance(config, BigQueryEngineConfig):
            raise TypeError(f"config must be a BigQueryEngineConfig instance, got {type(config).__name__}")
        if pricing is not None and not isinstance(pricing, PriceRegistry):
            raise TypeError(f"pricing must be a PriceRegistry or None, got {type(pricing).__name__}")
        if embed_config_factory is not None and not callable(embed_config_factory):
            raise TypeError("embed_config_factory must be callable or None")
        if model_spec is not None and not isinstance(model_spec, ModelSpecLike):
            raise TypeError("model_spec must provide id, provider, label, and location attributes")
        super().__init__(config=config)
        self.config: BigQueryEngineConfig = config
        self._bq_client = bq_client
        self._genai_client = genai_client
        self._synthesizer = synthesizer
        self._model_spec = model_spec
        self._pricing = pricing
        self._embed_config_factory: Callable[[str], Any] = embed_config_factory or embed_config
        self._credentials = credentials
        self._client_lock = threading.Lock()

    def _get_bigquery_client(self) -> Any:
        if self._bq_client is not None:
            return self._bq_client
        with self._client_lock:
            if self._bq_client is None:
                self._bq_client = create_bigquery_client(self.config, credentials=self._credentials)
            return self._bq_client

    def _get_genai_client(self) -> Any:
        if self._genai_client is not None:
            return self._genai_client
        with self._client_lock:
            if self._genai_client is None:
                self._genai_client = create_genai_client(self.config, credentials=self._credentials)
            return self._genai_client

    def _resolve_model_spec(
        self,
        *,
        synthesizer: Synthesizer | None = None,
        model_spec: ModelSpecLike | None = None,
    ) -> ModelSpecLike:
        if model_spec is not None:
            return model_spec
        if synthesizer is not None:
            return synthesizer.spec
        if self._model_spec is not None:
            return self._model_spec
        if self._synthesizer is not None:
            return self._synthesizer.spec
        return SynthesisModelSpec(
            id=self.config.default_model,
            provider=PROVIDER_VERTEX_GEMINI,
            location=self.config.genai_location,
        )

    def _resolve_synthesis(
        self,
        *,
        synthesizer: Synthesizer | None = None,
        model_spec: ModelSpecLike | None = None,
        genai_client: Any | None = None,
    ) -> tuple[Synthesizer, ModelSpecLike]:
        spec = self._resolve_model_spec(synthesizer=synthesizer, model_spec=model_spec)
        synth = synthesizer if synthesizer is not None else self._synthesizer
        if synth is not None:
            return synth, spec
        if spec.provider == PROVIDER_VERTEX_GEMINI:
            built = build_synthesizer(
                spec,
                project_id=self.config.project_id,
                thinking_level=self.config.thinking_level.upper(),
                genai_client=genai_client if genai_client is not None else self._genai_client,
                credentials=self._credentials,
            )
        else:
            built = build_synthesizer(spec, project_id=self.config.project_id)
        return built, spec

    def _usage_cost(self, usage: TokenUsage, model_id: str) -> float:
        if self._pricing is not None:
            return self._pricing.cost_from_usage(usage, model_id)
        return cost_from_usage(usage, model_id)

    async def _acl_refusal_result(
        self,
        *,
        query: str,
        caller_access: CallerAccessContext,
        embedding_tokens: int,
        spec: ModelSpecLike,
        emitter: StageEmitter,
        start_perf: float,
        layout_source: str,
        skip_rerank_reason: str | None = None,
    ) -> EngineResult:
        if skip_rerank_reason is not None:
            await emitter.skipped("rerank", reason=skip_rerank_reason)
        refusal = acl_refusal_answer(caller_access, query)
        acl_meta = acl_stage_metadata(self.engine_id, caller_access)
        async with self.stage(
            emitter,
            "synthesize",
            label="Row-level security refusal (0 authorized chunks)",
            service="ACL Policy (local)",
            request={"query": query, "context_chunks": 0, **acl_meta},
        ) as ctx:
            ctx.payload = {
                "model": spec.id,
                "answer": refusal,
                "prompt_tokens": 0,
                "output_tokens": 0,
                "acl_access_denied": True,
                **acl_meta,
            }
        usage = TokenUsage(
            embedding_tokens=embedding_tokens,
            model=spec.id,
            embedding_model=self.config.embedding_model,
        )
        return EngineResult(
            engine_id=self.engine_id,
            engine_label=self.engine_label,
            answer=refusal,
            citations=[],
            retrieved_chunks=[],
            agent_steps=[],
            latency_ms=max(1, int((time.perf_counter() - start_perf) * 1000)),
            cost_usd=round(self._usage_cost(usage, spec.id), 8),
            stage_log=self.stage_log_of(emitter),
            usage=usage,
            flags=EngineFlags(reranker_used=False, adk_runner_used=False, layout_source=layout_source),
        )

    async def _query_prep(self, query: str, emitter: StageEmitter) -> str:
        async with self.stage(
            emitter,
            "query_prep",
            label="Query preparation",
            service="Engine (local)",
            request={"query": query},
        ) as ctx:
            prepared = " ".join(query.split())
            ctx.payload = {"original_query": query, "prepared_query": prepared, "expansions": []}
        return prepared

    async def _embed_query(self, prepared: str, genai_client: Any, emitter: StageEmitter) -> tuple[list[float], int]:
        return await embed_query_stage(
            self,
            prepared,
            genai_client,
            emitter,
            model=self.config.embedding_model,
            config_factory=self._embed_config_factory,
        )

    async def _retrieve(
        self,
        vector: list[float],
        solicitation_filter: str | None,
        bq_client: Any,
        emitter: StageEmitter,
        *,
        caller_access: CallerAccessContext | None = None,
    ) -> list[DocumentChunk]:
        cleaned_filter = normalize_solicitation_filter(solicitation_filter)
        restricted = bool(caller_access is not None and caller_access.is_restricted)
        caller_groups = caller_access.effective_groups if restricted and caller_access is not None else None
        sql = build_vector_search_sql(
            project_id=self.config.project_id,
            dataset_id=self.config.dataset_id,
            table_id=self.config.table_id,
            top_k=self.config.top_k,
            include_solicitation_filter=bool(cleaned_filter),
            tier_profile=self.config.tier_profile,
            embedding_column=self.config.embedding_column,
            include_acl_filter=restricted,
            exclude_upload_prefix=self.config.exclude_upload_prefix,
        )
        params: dict[str, Any] = {
            "query_embedding": {"dimensions": len(vector), "preview": vector[:_EMBEDDING_PREVIEW_DIMS]},
        }
        if cleaned_filter:
            params["solicitation_id"] = cleaned_filter
        if caller_groups:
            params["caller_groups"] = list(caller_groups)

        async with self.stage(
            emitter,
            "retrieve",
            label="BigQuery VECTOR_SEARCH",
            service="BigQuery",
            request={"sql": sql, "params": params, "top_k": self.config.top_k},
        ) as ctx:
            rows, stats = await self.blocking(
                run_vector_search_job,
                bq_client,
                sql,
                vector,
                cleaned_filter,
                self.config.query_timeout_seconds,
                caller_groups=caller_groups,
            )
            chunks = [
                row_to_document_chunk(r, tier_profile=self.config.tier_profile)
                for r in rows[: self.config.top_k]
            ]
            ctx.payload = {
                "sql": sql,
                "params": params,
                "rows_returned": len(rows),
                "top_k": self.config.top_k,
                "scores": [c.score for c in chunks],
                "chunk_ids": [c.chunk_id for c in chunks],
                **stats,
                **(
                    {**acl_stage_metadata(self.engine_id, caller_access), "acl_access_denied": len(chunks) == 0}
                    if restricted
                    else {}
                ),
            }
        return chunks

    async def _synthesize(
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
        """Execute ``query_prep -> embed_query -> retrieve -> synthesize`` with measured stages."""
        _ = question_id
        cleaned = self.validate_query_inputs(query, solicitation_filter)
        if caller_access is not None and not isinstance(caller_access, CallerAccessContext):
            raise TypeError("caller_access must be a CallerAccessContext or None")
        cleaned_filter = normalize_solicitation_filter(solicitation_filter)
        start = time.perf_counter()

        bq_client = self._get_bigquery_client()
        genai_client = self._get_genai_client()

        prepared = await self._query_prep(cleaned, emitter)
        vector, embedding_tokens = await self._embed_query(prepared, genai_client, emitter)
        chunks = await self._retrieve(vector, cleaned_filter, bq_client, emitter, caller_access=caller_access)

        if not chunks and caller_access is not None and caller_access.is_restricted:
            spec = self._resolve_model_spec(synthesizer=synthesizer, model_spec=model_spec)
            return await self._acl_refusal_result(
                query=cleaned,
                caller_access=caller_access,
                embedding_tokens=embedding_tokens,
                spec=spec,
                emitter=emitter,
                start_perf=start,
                layout_source="pymupdf",
            )

        synth, spec = self._resolve_synthesis(
            synthesizer=synthesizer,
            model_spec=model_spec,
            genai_client=genai_client,
        )
        answer, usage = await self._synthesize(
            cleaned,
            chunks,
            emitter,
            embedding_tokens,
            synthesizer=synth,
            spec=spec,
        )
        return EngineResult(
            engine_id=self.engine_id,
            engine_label=self.engine_label,
            answer=answer,
            citations=self.chunks_to_citations(chunks, max_citations=self.config.max_citations),
            retrieved_chunks=chunks,
            agent_steps=[],
            latency_ms=max(1, int((time.perf_counter() - start) * 1000)),
            cost_usd=round(self._usage_cost(usage, spec.id), 8),
            stage_log=self.stage_log_of(emitter),
            usage=usage,
            flags=EngineFlags(reranker_used=False, adk_runner_used=False, layout_source="pymupdf"),
        )


__all__ = [
    "ACL_PREDICATE_SQL",
    "BQ_TIERS",
    "BigQueryArrayParam",
    "BigQueryEngineConfig",
    "BigQueryJobConfig",
    "BigQueryNaiveConfig",
    "BigQueryNaiveEngine",
    "BigQueryScalarParam",
    "VALID_EMBEDDING_COLUMNS",
    "build_query_job_config",
    "build_vector_search_sql",
    "create_bigquery_client",
    "create_genai_client",
    "import_bigquery",
    "import_genai",
    "job_stats",
    "normalize_solicitation_filter",
    "row_bbox",
    "row_get",
    "row_to_document_chunk",
    "run_vector_search_job",
    "scope_predicate_sql",
    "validate_dataset_id",
    "validate_graph_name",
    "validate_project_id",
    "validate_sql_identifier",
    "validate_table_fqn",
    "validate_table_id",
]
