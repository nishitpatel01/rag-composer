"""Managed Vertex AI Vector Search 2.0 (``vertex_vector_v2``) RAG engine.

Executes hybrid search over ``vectorsearch.googleapis.com/v1beta`` ``dataObjects:batchSearch``
combining dense ScaNN ANN and deterministic CRC32 sparse token vectors via server-side Reciprocal
Rank Fusion (or ``dense_only``), followed by optional Discovery Engine Ranking API reranking and
grounded LLM synthesis.

Pure Python stdlib at import time — ``rag_composer.clients.vvs2`` (``VectorSearchV2Client``,
``batch_search_body``), ``rag_composer.clients.ranking`` (``RankingClient``, ``make_record``),
and ``google.genai`` are imported lazily with actionable ``[gcp-rest]`` / ``[vertex]`` hints.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
import importlib
import json
import math
import re
import threading
import time
from typing import TYPE_CHECKING, Any, NoReturn

from rag_composer.core.acl import CallerAccessContext, acl_refusal_answer, acl_stage_metadata
from rag_composer.core.config import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_THINKING_LEVEL,
    VALID_THINKING_LEVELS,
    RankingConfig,
    Vvs2Config,
)
from rag_composer.core.models import (
    BoundingBox,
    DocumentChunk,
    EngineFlags,
    EngineResult,
    TokenUsage,
    _SerializableMixin,
)
from rag_composer.core.pricing import PriceRegistry, cost_from_usage, rank_billed_counts, rank_cost_usd
from rag_composer.core.telemetry import StageEmitter
from rag_composer.engines.base import BaseRAGEngine
from rag_composer.engines.common_stages import embed_query_stage, format_context_block, synthesize_stage
from rag_composer.engines.synthesis import (
    PROVIDER_ANTHROPIC_VERTEX,
    PROVIDER_VERTEX_GEMINI,
    GeminiSynthesizer,
    ModelSpecLike,
    SynthesisModelSpec,
    Synthesizer,
    build_synthesizer,
)

if TYPE_CHECKING:
    from rag_composer.clients.ranking import RankingClient
    from rag_composer.clients.registry import ClientRegistry
    from rag_composer.clients.vvs2 import VectorSearchV2Client

LAYOUT_SOURCE = "vertex_vector_v2"
RETRIEVE_SERVICE = "Vertex AI Vector Search 2.0 (REST v1beta · ScaNN + Sparse RRF)"
DENSE_RETRIEVE_SERVICE = "Vertex AI Vector Search 2.0 (REST v1beta · Dense ScaNN)"
_RANKING_ENDPOINT_REDACTED = (
    "https://discoveryengine.googleapis.com/v1/projects/${GCP_PROJECT_ID}"
    "/locations/global/rankingConfigs/default_ranking_config:rank"
)
_EMBEDDING_PREVIEW_DIMS = 4
_MAX_CONTEXT_CHUNK_CHARS = 2400
_PROJECT_NUMBER_RE = re.compile(r"projects/\d+")


@dataclass(frozen=True)
class HybridCandidate:
    """Single Vector Search 2.0 candidate with fused RRF metadata and optional per-leg ranks."""

    chunk: DocumentChunk
    rrf_rank: int
    rrf_score: float
    vector_rank: int | None
    lexical_rank: int | None
    vector_distance: float | None
    lexical_score: float | None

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
    """Candidate scored and ordered by the Discovery Engine Ranking API."""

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
class VectorSearchV2EngineConfig(_SerializableMixin):
    """Engine configuration wrapping ``Vvs2Config`` and optional ``RankingConfig``."""

    project_id: str
    vvs2: Vvs2Config = field(default_factory=Vvs2Config)
    ranking: RankingConfig | None = field(default_factory=RankingConfig)
    rerank_enabled: bool = True
    dense_only: bool = False
    default_model: str = DEFAULT_GEMINI_MODEL
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    genai_location: str = "global"
    thinking_level: str = DEFAULT_THINKING_LEVEL
    query_timeout_seconds: int = 90
    top_n: int | None = None
    reject_upload_scope: bool = False
    engine_label: str = "Vertex AI Vector Search 2.0"

    def __post_init__(self) -> None:
        if not isinstance(self.project_id, str) or not self.project_id.strip():
            raise ValueError("project_id must be a non-empty string")
        object.__setattr__(self, "project_id", self.project_id.strip())
        if not isinstance(self.vvs2, Vvs2Config):
            raise TypeError("vvs2 must be a Vvs2Config instance")
        if self.ranking is not None and not isinstance(self.ranking, RankingConfig):
            raise TypeError("ranking must be a RankingConfig instance or None")
        for flag in ("rerank_enabled", "dense_only", "reject_upload_scope"):
            if not isinstance(getattr(self, flag), bool):
                raise TypeError(f"{flag} must be a boolean")
        for name in ("default_model", "embedding_model", "genai_location", "engine_label"):
            val = getattr(self, name)
            if not isinstance(val, str) or (name != "engine_label" and not val.strip()):
                raise ValueError(f"{name} must be a non-empty string")
        if not isinstance(self.thinking_level, str) or self.thinking_level.strip().lower() not in VALID_THINKING_LEVELS:
            raise ValueError(
                f"thinking_level must be one of {VALID_THINKING_LEVELS}, got {self.thinking_level!r}"
            )
        object.__setattr__(self, "thinking_level", self.thinking_level.strip().lower())
        if (
            not isinstance(self.query_timeout_seconds, int)
            or isinstance(self.query_timeout_seconds, bool)
            or not 1 <= self.query_timeout_seconds <= 300
        ):
            raise ValueError("query_timeout_seconds must be an integer between 1 and 300")
        if self.top_n is not None:
            if not isinstance(self.top_n, int) or isinstance(self.top_n, bool) or not 1 <= self.top_n <= 100:
                raise ValueError("top_n must be an integer between 1 and 100")

    @property
    def use_rerank(self) -> bool:
        """True when reranking is both enabled and backed by a ``RankingConfig``."""
        return self.rerank_enabled and self.ranking is not None


def _import_gcp_rest(symbol: str, module_name: str, attr: str) -> Any:
    try:
        module = importlib.import_module(module_name)
        return getattr(module, attr)
    except ModuleNotFoundError as exc:
        if "rag-composer[gcp-rest]" in str(exc):
            raise
        if exc.name in {"httpx", "google", "google.auth"} or (exc.name or "").startswith("google.auth."):
            raise ModuleNotFoundError(
                f"{symbol} requires the [gcp-rest] extra: pip install 'rag-composer[gcp-rest]'",
                name=exc.name or "httpx",
            ) from exc
        raise


def _import_genai(caller: str) -> Any:
    try:
        from google import genai
    except ImportError as exc:
        raise ModuleNotFoundError(
            f"{caller} requires the [vertex] extra: pip install 'rag-composer[vertex]'",
            name="google.genai",
        ) from exc
    return genai


def _redact_text(text: str, project_id: str) -> str:
    out = str(text or "")
    project = (project_id or "").strip()
    if project:
        out = out.replace(project, "${GCP_PROJECT_ID}")
    return _PROJECT_NUMBER_RE.sub("projects/${GCP_PROJECT_NUMBER}", out)


def _reraise_redacted(exc: Exception, redact_fn: Callable[[str], str]) -> NoReturn:
    raw_msg = str(exc)
    safe_msg = redact_fn(raw_msg)
    if safe_msg == raw_msg:
        raise exc
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        try:
            raise type(exc)(status_code, safe_msg) from None
        except TypeError:
            pass
    try:
        raise type(exc)(safe_msg) from None
    except TypeError:
        raise RuntimeError(safe_msg) from None


class _RedactingGenaiModels:
    def __init__(self, inner: Any, redact_fn: Callable[[str], str]) -> None:
        self._inner = inner
        self._redact = redact_fn

    def embed_content(self, *args: Any, **kwargs: Any) -> Any:
        try:
            return self._inner.embed_content(*args, **kwargs)
        except ModuleNotFoundError:
            raise
        except Exception as exc:
            _reraise_redacted(exc, self._redact)


class _RedactingGenaiClient:
    def __init__(self, inner: Any, redact_fn: Callable[[str], str]) -> None:
        self.models = _RedactingGenaiModels(inner.models, redact_fn)


class _RedactingSynthesizer:
    def __init__(self, inner: Synthesizer, redact_fn: Callable[[str], str]) -> None:
        self._inner = inner
        self._redact = redact_fn
        self.spec = inner.spec

    def request_summary(self, prompt: Any, context_chunks: int) -> dict[str, Any]:
        return self._inner.request_summary(prompt, context_chunks)

    def generate(self, prompt: Any) -> Any:
        try:
            return self._inner.generate(prompt)
        except Exception as exc:
            _reraise_redacted(exc, self._redact)


def _coerce_spec(spec: ModelSpecLike) -> SynthesisModelSpec:
    if not isinstance(spec, ModelSpecLike):
        raise TypeError("synthesis_model must provide id, provider, label, and location attributes")
    return SynthesisModelSpec(
        id=spec.id,
        provider=spec.provider,
        label=spec.label or spec.id,
        location=spec.location,
    )


def _is_finite_num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _parse_bbox(raw_bbox_json: Any, page_num: int) -> tuple[BoundingBox, str]:
    if isinstance(raw_bbox_json, str) and raw_bbox_json.strip():
        try:
            parsed = json.loads(raw_bbox_json)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed bbox_json in Vector Search 2.0 DataObject: {exc}") from exc
        if isinstance(parsed, dict):
            box = BoundingBox(
                page=int(parsed.get("page", page_num)),
                x0=float(parsed.get("x0", 0.0)),
                y0=float(parsed.get("y0", 0.0)),
                x1=float(parsed.get("x1", 1.0)),
                y1=float(parsed.get("y1", 1.0)),
            )
            subpage = not (box.x0 <= 0.0 and box.y0 <= 0.0 and box.x1 >= 1.0 and box.y1 >= 1.0)
            return box, ("pdf_text_layer" if subpage else "page")
    return BoundingBox(page=page_num, x0=0.0, y0=0.0, x1=1.0, y1=1.0), "page"


def parse_batch_search_candidates(
    doc: dict[str, Any],
    *,
    tier_profile: str = LAYOUT_SOURCE,
) -> list[HybridCandidate]:
    """Parse ``BatchSearchDataObjectsResponse`` into ``HybridCandidate`` records; fail loud on malformed rows."""
    if not isinstance(doc, dict):
        raise ValueError("Vector Search 2.0 response must be a JSON object")
    outer = doc.get("results")
    if not isinstance(outer, list):
        return []
    inner_hits: list[dict[str, Any]] = []
    if outer and isinstance(outer[0], dict) and "results" in outer[0]:
        raw_inner = outer[0].get("results")
        if isinstance(raw_inner, list):
            inner_hits = [item for item in raw_inner if isinstance(item, dict)]
    else:
        inner_hits = [item for item in outer if isinstance(item, dict)]

    candidates: list[HybridCandidate] = []
    for idx, hit in enumerate(inner_hits, start=1):
        data_obj = hit.get("dataObject")
        if not isinstance(data_obj, dict):
            raise ValueError(f"Vector Search 2.0 hit #{idx} missing 'dataObject'")
        data = data_obj.get("data")
        if not isinstance(data, dict):
            raise ValueError(
                f"Vector Search 2.0 hit #{idx} missing 'dataObject.data' (ensure outputFields.dataFields=['*'])"
            )
        chunk_id = str(data.get("chunk_id") or data_obj.get("dataObjectId") or "").strip()
        content = str(data.get("content") or "").strip()
        if not chunk_id or not content:
            raise ValueError(f"Vector Search 2.0 hit #{idx} has empty chunk_id or content")
        page_num = max(1, int(data.get("page_number") or 1))
        meta = hit.get("searchResultMetadata") if isinstance(hit.get("searchResultMetadata"), dict) else {}
        rrf_meta = meta.get("rrfRankerResult") if isinstance(meta.get("rrfRankerResult"), dict) else {}
        rrf_rank = int(rrf_meta.get("rank") or idx)
        raw_score = rrf_meta.get("score") if rrf_meta.get("score") is not None else hit.get("distance")
        score_val = round(float(raw_score), 6) if _is_finite_num(raw_score) else 0.0
        vec_rank: int | None = None
        vec_dist: float | None = None
        lex_rank: int | None = None
        lex_score: float | None = None
        raw_sds = meta.get("searchDistances")
        if isinstance(raw_sds, list) and raw_sds:
            for sd in raw_sds:
                if not isinstance(sd, dict):
                    continue
                s_idx = int(sd.get("searchIndex", 0) or 0)
                s_rank = int(sd.get("rank") or 0) or None
                raw_d = sd.get("distance")
                s_dist = round(float(raw_d), 6) if _is_finite_num(raw_d) else None
                if s_idx == 0:
                    vec_rank = s_rank
                    vec_dist = s_dist
                elif s_idx == 1:
                    lex_rank = s_rank
                    lex_score = s_dist
        else:
            vec_rank = idx
            vec_dist = score_val
        effective = str(data.get("effective_date") or "").strip() or None
        amends = str(data.get("amends_section") or "").strip() or None
        section_id = str(data.get("section_id") or "").strip() or None
        bbox, bbox_src = _parse_bbox(data.get("bbox_json"), page_num)
        chunk = DocumentChunk(
            chunk_id=chunk_id,
            tier_profile=tier_profile,
            solicitation_id=str(data.get("solicitation_id") or ""),
            doc_name=str(data.get("doc_name") or "unknown.pdf"),
            doc_type=str(data.get("doc_type") or "DOCUMENT"),
            element_type=str(data.get("element_type") or "narrative_text"),
            section_id=section_id,
            amendment_number=max(0, int(data.get("amendment_number") or 0)),
            effective_date=effective,
            amends_section=amends,
            page_number=page_num,
            bbox=bbox,
            content=content,
            score=score_val,
            layout_source=LAYOUT_SOURCE,
            bbox_source=bbox_src,
        )
        candidates.append(
            HybridCandidate(
                chunk=chunk,
                rrf_rank=rrf_rank,
                rrf_score=score_val,
                vector_rank=vec_rank,
                lexical_rank=lex_rank,
                vector_distance=vec_dist,
                lexical_score=lex_score,
            )
        )
    return candidates


def rank_title(chunk: DocumentChunk) -> str:
    """Build the record title submitted to the Discovery Engine Ranking API."""
    return f"{chunk.doc_name} {chunk.section_id}" if chunk.section_id else chunk.doc_name


def build_batch_search_body(
    *,
    query_vector: Sequence[float],
    query_text: str,
    top_k: int,
    solicitation_filter: str | None = None,
    filters: dict[str, Any] | None = None,
    index_name: str | None = None,
    caller_groups: Sequence[str] | None = None,
    dense_only: bool = False,
) -> dict[str, Any]:
    """Build ``BatchSearchDataObjectsRequest`` via ``rag_composer.clients.vvs2.batch_search_body`` (lazy)."""
    fn = _import_gcp_rest("batch_search_body", "rag_composer.clients.vvs2", "batch_search_body")
    body: dict[str, Any] = fn(
        query_vector=query_vector,
        query_text=query_text,
        top_k=top_k,
        solicitation_filter=solicitation_filter,
        filters=filters,
        index_name=index_name,
        caller_groups=caller_groups,
        dense_only=dense_only,
    )
    # Preserve outputFields on every sub-search leg so dataObject.data is always returned.
    for leg in body.get("searches", ()):
        vs = leg.get("vectorSearch") if isinstance(leg, dict) else None
        if isinstance(vs, dict) and "outputFields" not in vs:
            vs["outputFields"] = {"dataFields": ["*"]}
    return body


def redacted_search_request(
    *,
    redacted_collection_name: str,
    redacted_index_name: str | None,
    query_vector: Sequence[float],
    query_text: str,
    top_k: int,
    solicitation_filter: str | None = None,
    filters: dict[str, Any] | None = None,
    caller_groups: Sequence[str] | None = None,
    dense_only: bool = False,
) -> dict[str, Any]:
    """Build a bounded, project-redacted preview of the ``dataObjects:batchSearch`` request."""
    raw = build_batch_search_body(
        query_vector=list(query_vector)[:_EMBEDDING_PREVIEW_DIMS],
        query_text=query_text,
        top_k=top_k,
        solicitation_filter=solicitation_filter,
        filters=filters,
        index_name=redacted_index_name,
        caller_groups=caller_groups,
        dense_only=dense_only,
    )
    raw["collection"] = redacted_collection_name
    raw["query_vector_dimensions"] = len(query_vector)
    searches = raw.get("searches", [])
    if len(searches) > 1 and "sparseVector" in searches[1].get("vectorSearch", {}):
        sp = searches[1]["vectorSearch"]["sparseVector"]
        searches[1]["vectorSearch"]["sparseVector"] = {
            "non_zero_dimensions": len(sp.get("indices", [])),
            "indices_preview": sp.get("indices", [])[:8],
            "values_preview": sp.get("values", [])[:8],
        }
    return raw


def build_vvs2_client(
    config: VectorSearchV2EngineConfig,
    *,
    registry: ClientRegistry | None = None,
    token_provider: Any | None = None,
) -> VectorSearchV2Client:
    """Construct a bounded-retry ``VectorSearchV2Client`` (lazy-imports ``[gcp-rest]`` extra)."""
    if not isinstance(config, VectorSearchV2EngineConfig):
        raise TypeError("config must be a VectorSearchV2EngineConfig instance")
    client_cls = _import_gcp_rest("VectorSearchV2Client", "rag_composer.clients.vvs2", "VectorSearchV2Client")
    return client_cls(
        project_id=config.project_id,
        location=config.vvs2.location,
        token_provider=token_provider,
        registry=registry,
        timeout_seconds=float(config.vvs2.timeout_seconds),
    )


def build_ranking_client(
    config: VectorSearchV2EngineConfig,
    *,
    registry: ClientRegistry | None = None,
    token_provider: Any | None = None,
) -> RankingClient:
    """Construct a bounded-retry ``RankingClient`` (lazy-imports ``[gcp-rest]`` extra)."""
    if not isinstance(config, VectorSearchV2EngineConfig):
        raise TypeError("config must be a VectorSearchV2EngineConfig instance")
    if config.ranking is None:
        raise ValueError("Cannot build RankingClient when config.ranking is None")
    client_cls = _import_gcp_rest("RankingClient", "rag_composer.clients.ranking", "RankingClient")
    budget = float(config.ranking.timeout_seconds)
    return client_cls(
        project_id=config.project_id,
        model=config.ranking.model,
        attempt_timeout_seconds=budget,
        budget_seconds=budget,
        token_provider=token_provider,
        registry=registry,
    )


def build_rank_records(candidates: Sequence[HybridCandidate]) -> list[Any]:
    """Build bounded ``RankRecord`` entries via ``rag_composer.clients.ranking.make_record`` (lazy)."""
    make_record_fn = _import_gcp_rest("make_record", "rag_composer.clients.ranking", "make_record")
    return [make_record_fn(c.chunk.chunk_id, rank_title(c.chunk), c.chunk.content) for c in candidates]


def apply_rank_scores(
    candidates: Sequence[HybridCandidate],
    scores: Sequence[tuple[str, float]],
) -> list[RerankedCandidate]:
    """Order ``candidates`` according to validated ``(chunk_id, score)`` pairs from the Ranking API."""
    by_id = {c.chunk.chunk_id: c for c in candidates}
    out: list[RerankedCandidate] = []
    for idx, (rid, score) in enumerate(scores, start=1):
        if rid not in by_id:
            raise ValueError(f"Unknown ranked candidate id {rid!r}")
        out.append(RerankedCandidate(candidate=by_id[rid], rerank_rank=idx, rerank_score=round(float(score), 6)))
    return out


class VectorSearchV2Engine(BaseRAGEngine):
    """Vertex AI Vector Search 2.0 engine (ScaNN ANN + optional sparse RRF + optional Ranking API)."""

    engine_id: str = "vertex_vector_v2"
    engine_label: str = "Vertex AI Vector Search 2.0"
    tier_profile: str = LAYOUT_SOURCE
    stages: tuple[str, ...] = ("query_prep", "embed_query", "retrieve", "rerank", "synthesize", "evaluate")

    def __init__(
        self,
        config: VectorSearchV2EngineConfig,
        *,
        synthesis_model: ModelSpecLike | None = None,
        client: Any | None = None,
        genai_client: Any | None = None,
        synthesizer: Synthesizer | None = None,
        ranking_client: Any | None = None,
        registry: ClientRegistry | None = None,
        token_provider: Any | None = None,
        pricing: PriceRegistry | None = None,
        embed_config_factory: Callable[[str], Any] | None = None,
        query_prep: Callable[[str], str] | None = None,
        instruction: str | None = None,
    ) -> None:
        if not isinstance(config, VectorSearchV2EngineConfig):
            raise TypeError("config must be a VectorSearchV2EngineConfig instance")
        if pricing is not None and not isinstance(pricing, PriceRegistry):
            raise TypeError("pricing must be a PriceRegistry instance or None")
        if embed_config_factory is not None and not callable(embed_config_factory):
            raise TypeError("embed_config_factory must be callable or None")
        if query_prep is not None and not callable(query_prep):
            raise TypeError("query_prep must be callable or None")
        if config.engine_label.strip():
            self.engine_label = config.engine_label.strip()
        super().__init__(config=config)
        self.config: VectorSearchV2EngineConfig = config

        if synthesis_model is not None:
            self.synthesis_model: SynthesisModelSpec = _coerce_spec(synthesis_model)
        elif synthesizer is not None:
            self.synthesis_model = _coerce_spec(synthesizer.spec)
        else:
            self.synthesis_model = SynthesisModelSpec(
                id=config.default_model,
                provider=PROVIDER_VERTEX_GEMINI,
                location=config.genai_location,
            )

        self._client = client
        self._genai_client = genai_client
        self._synthesizer = synthesizer
        self._ranking_client = ranking_client
        self._registry = registry
        self._token_provider = token_provider
        self._pricing = pricing
        self._embed_config_factory = embed_config_factory
        self._query_prep_fn = query_prep
        self._instruction = instruction
        self._lock = threading.Lock()

    def _redact(self, text: str) -> str:
        return _redact_text(text, self.config.project_id)

    def _resource_paths(self) -> tuple[str, str | None, str, str | None]:
        collection_id = self.config.vvs2.collection_id.strip()
        if not collection_id:
            raise RuntimeError("VectorSearchV2Engine requires vvs2.collection_id to be configured")
        location = self.config.vvs2.location
        collection_name = f"projects/{self.config.project_id}/locations/{location}/collections/{collection_id}"
        redacted_collection = f"projects/${{GCP_PROJECT_ID}}/locations/{location}/collections/{collection_id}"
        index_id = self.config.vvs2.index_id.strip()
        index_name = f"{collection_name}/indexes/{index_id}" if index_id else None
        redacted_index = f"{redacted_collection}/indexes/{index_id}" if index_id else None
        return collection_name, index_name, redacted_collection, redacted_index

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        with self._lock:
            if self._client is None:
                self._client = build_vvs2_client(
                    self.config,
                    registry=self._registry,
                    token_provider=self._token_provider,
                )
            return self._client

    def _get_genai_client(self) -> Any:
        if self._genai_client is not None:
            return self._genai_client
        with self._lock:
            if self._genai_client is None:
                genai = _import_genai("VectorSearchV2Engine")
                self._genai_client = genai.Client(
                    vertexai=True,
                    project=self.config.project_id,
                    location=self.config.genai_location,
                )
            return self._genai_client

    def _get_ranking_client(self) -> Any:
        if self._ranking_client is not None:
            return self._ranking_client
        with self._lock:
            if self._ranking_client is None:
                self._ranking_client = build_ranking_client(
                    self.config,
                    registry=self._registry,
                    token_provider=self._token_provider,
                )
            return self._ranking_client

    def _resolve_synthesizer(self, spec: SynthesisModelSpec, override: Synthesizer | None) -> Synthesizer:
        if override is not None:
            return override
        if self._synthesizer is not None and self._synthesizer.spec.id == spec.id:
            return self._synthesizer
        if spec.provider == PROVIDER_VERTEX_GEMINI:
            return build_synthesizer(
                spec,
                project_id=self.config.project_id,
                thinking_level=self.config.thinking_level.upper(),
                genai_client=self._genai_client,
            )
        if spec.provider == PROVIDER_ANTHROPIC_VERTEX:
            return build_synthesizer(
                spec,
                project_id=self.config.project_id,
                registry=self._registry,
                token_provider=self._token_provider,
            )
        return build_synthesizer(spec, project_id=self.config.project_id)

    def _cost_from_usage(self, usage: TokenUsage, model_id: str) -> float:
        fn = self._pricing.cost_from_usage if self._pricing is not None else cost_from_usage
        return fn(usage, model_id)

    def _rank_cost_usd(self, billed_counts: int) -> float:
        fn = self._pricing.rank_cost_usd if self._pricing is not None else rank_cost_usd
        return fn(billed_counts)

    def _default_top_n(self) -> int:
        if self.config.top_n is not None:
            return self.config.top_n
        if self.config.ranking is not None:
            return self.config.ranking.top_n
        return self.config.vvs2.top_k

    async def _query_prep(self, query: str, emitter: StageEmitter) -> tuple[str, str]:
        original = " ".join(query.split())
        async with self.stage(
            emitter,
            "query_prep",
            label="Query preparation",
            service="Engine (local)",
            request={"query": original},
        ) as ctx:
            prepared = self._query_prep_fn(original).strip() if self._query_prep_fn is not None else original
            if not prepared:
                raise ValueError("query_prep returned an empty query")
            ctx.payload = {"original_query": original, "prepared_query": prepared}
        return original, prepared

    async def _retrieve_candidates(
        self,
        vector: list[float],
        original_query: str,
        solicitation_filter: str | None,
        emitter: StageEmitter,
        *,
        candidate_k: int,
        caller_access: CallerAccessContext | None,
        dense_only: bool,
        filters: dict[str, Any] | None,
    ) -> list[HybridCandidate]:
        collection_name, index_name, redacted_collection, redacted_index = self._resource_paths()
        client = self._get_client()
        restricted = bool(caller_access and caller_access.is_restricted)
        caller_groups = caller_access.effective_groups if restricted and caller_access is not None else None
        req_body = build_batch_search_body(
            query_vector=vector,
            query_text=original_query,
            top_k=candidate_k,
            solicitation_filter=solicitation_filter,
            filters=filters,
            index_name=index_name,
            caller_groups=caller_groups,
            dense_only=dense_only,
        )
        shown_req = redacted_search_request(
            redacted_collection_name=redacted_collection,
            redacted_index_name=redacted_index,
            query_vector=vector,
            query_text=original_query,
            top_k=candidate_k,
            solicitation_filter=solicitation_filter,
            filters=filters,
            caller_groups=caller_groups,
            dense_only=dense_only,
        )
        async with self.stage(
            emitter,
            "retrieve",
            label=(
                "Dense ScaNN ANN (dataObjects:batchSearch)"
                if dense_only
                else "Hybrid ScaNN ANN + sparse RRF (dataObjects:batchSearch)"
            ),
            service=DENSE_RETRIEVE_SERVICE if dense_only else RETRIEVE_SERVICE,
            request=shown_req,
        ) as ctx:
            t0 = time.perf_counter()
            try:
                doc, attempts = await self.blocking(
                    client.request,
                    "POST",
                    f"{collection_name}/dataObjects:batchSearch",
                    json_body=req_body,
                )
            except Exception as exc:
                _reraise_redacted(exc, self._redact)
            api_ms = max(1, int((time.perf_counter() - t0) * 1000))
            candidates = parse_batch_search_candidates(doc, tier_profile=self.tier_profile)
            if not candidates and not restricted:
                raise RuntimeError(
                    f"Vector Search 2.0 collection '{self.config.vvs2.collection_id}' returned 0 candidates"
                )
            is_hybrid = len(req_body.get("searches", ())) > 1 and not dense_only
            ctx.payload = {
                "collection": redacted_collection,
                "index": redacted_index,
                "location": self.config.vvs2.location,
                "fusion": "RRF(weights=[1.0, 1.0])" if is_hybrid else "dense_only",
                "candidate_k": candidate_k,
                "rows_returned": len(candidates),
                "api_ms": api_ms,
                "attempts": attempts,
                "candidates": [c.summary() for c in candidates],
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
        *,
        top_n: int,
    ) -> list[RerankedCandidate]:
        assert self.config.ranking is not None
        eff_top_n = min(top_n, len(candidates))
        client = self._get_ranking_client()
        records = build_rank_records(candidates)
        async with self.stage(
            emitter,
            "rerank",
            label="Cross-encoder reranking",
            service=f"Discovery Engine Ranking API · {self.config.ranking.model}",
            request={
                "endpoint": _RANKING_ENDPOINT_REDACTED,
                "model": self.config.ranking.model,
                "top_n": eff_top_n,
                "records_sent": len(records),
                "query": query,
            },
        ) as ctx:
            try:
                response = await self.blocking(client.rank, query, records, len(records))
            except Exception as exc:
                _reraise_redacted(exc, self._redact)
            ranked = apply_rank_scores(candidates, response.scores)
            counts = rank_billed_counts(len(records))
            ctx.payload = {
                "model": self.config.ranking.model,
                "candidates_in": len(candidates),
                "candidates_out": eff_top_n,
                "results": [r.summary() for r in ranked],
                "rank_api_ms": response.duration_ms,
                "attempts": response.attempts,
                "records_truncated": sum(1 for r in records if r.content_truncated),
                "billed_counts": counts,
                "cost_usd": self._rank_cost_usd(counts),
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
        candidate_k: int | None = None,
        top_n: int | None = None,
        filters: dict[str, Any] | None = None,
    ) -> EngineResult:
        """Execute ``query_prep -> embed_query -> retrieve -> [rerank] -> synthesize``."""
        _ = question_id
        cleaned = self.validate_query_inputs(query, solicitation_filter)
        stripped_filter = solicitation_filter.strip() if solicitation_filter else ""
        if (
            self.config.reject_upload_scope
            and stripped_filter
            and (stripped_filter.startswith("upl_") or stripped_filter.startswith("upload_"))
        ):
            raise ValueError(
                f"Upload scope {solicitation_filter!r} is rejected when reject_upload_scope=True"
            )
        if not self.config.vvs2.collection_id.strip():
            raise RuntimeError("VectorSearchV2Engine requires vvs2.collection_id to be configured")

        eff_dense_only = self.config.dense_only if dense_only is None else bool(dense_only)
        eff_candidate_k = self.config.vvs2.top_k if candidate_k is None else candidate_k
        eff_top_n = self._default_top_n() if top_n is None else top_n
        if not isinstance(eff_candidate_k, int) or isinstance(eff_candidate_k, bool) or not 1 <= eff_candidate_k <= 100:
            raise ValueError("candidate_k must be an integer between 1 and 100")
        if not isinstance(eff_top_n, int) or isinstance(eff_top_n, bool) or not 1 <= eff_top_n <= 100:
            raise ValueError("top_n must be an integer between 1 and 100")

        spec = (
            _coerce_spec(model_spec)
            if model_spec is not None
            else (_coerce_spec(synthesizer.spec) if synthesizer is not None else self.synthesis_model)
        )

        start = time.perf_counter()
        genai_client = _RedactingGenaiClient(self._get_genai_client(), self._redact)
        original, prepared = await self._query_prep(cleaned, emitter)
        embed_kwargs: dict[str, Any] = {"model": self.config.embedding_model}
        if self._embed_config_factory is not None:
            embed_kwargs["config_factory"] = self._embed_config_factory
        vector, embedding_tokens = await embed_query_stage(
            self, prepared, genai_client, emitter, **embed_kwargs
        )
        candidates = await self._retrieve_candidates(
            vector,
            original,
            solicitation_filter,
            emitter,
            candidate_k=eff_candidate_k,
            caller_access=caller_access,
            dense_only=eff_dense_only,
            filters=filters,
        )

        if not candidates and caller_access is not None and caller_access.is_restricted:
            await emitter.skipped(
                "rerank",
                reason=f"0 authorized DataObjects after VVS2 filterFields ({caller_access.persona_id})",
            )
            refusal = acl_refusal_answer(caller_access, cleaned)
            async with self.stage(
                emitter,
                "synthesize",
                label="Row-level security refusal (0 authorized results)",
                service="ACL Policy (local)",
                request={"query": cleaned, "context_chunks": 0, **acl_stage_metadata(self.engine_id, caller_access)},
            ) as ctx:
                ctx.payload = {
                    "model": spec.id,
                    "answer": refusal,
                    "prompt_tokens": 0,
                    "output_tokens": 0,
                    "acl_access_denied": True,
                    **acl_stage_metadata(self.engine_id, caller_access),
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
                latency_ms=max(1, int((time.perf_counter() - start) * 1000)),
                cost_usd=round(self._cost_from_usage(usage, spec.id), 8),
                stage_log=self.stage_log_of(emitter),
                usage=usage,
                flags=EngineFlags(reranker_used=False, adk_runner_used=False, layout_source=LAYOUT_SOURCE),
            )

        if self.config.use_rerank:
            ranked = await self._rerank(original, candidates, emitter, top_n=eff_top_n)
            top = [replace(r.candidate.chunk, score=round(r.rerank_score, 4)) for r in ranked[:eff_top_n]]
            rank_cost = self._rank_cost_usd(rank_billed_counts(len(candidates)))
            reranker_used = True
        else:
            await emitter.skipped("rerank", reason="reranking disabled in config")
            top = [replace(c.chunk, score=round(c.rrf_score, 4)) for c in candidates[:eff_top_n]]
            rank_cost = 0.0
            reranker_used = False

        context_block = format_context_block(top, max_chunk_chars=_MAX_CONTEXT_CHUNK_CHARS)
        inner_synth = self._resolve_synthesizer(spec, synthesizer)
        extra_payload: dict[str, Any] = {
            "context_source": (
                "Vertex AI Vector Search 2.0 (Dense ScaNN)"
                if eff_dense_only
                else "Vertex AI Vector Search 2.0 (ScaNN + Sparse RRF)"
            ),
            "context_chunks": len(top),
            "reranker_used": reranker_used,
        }
        if isinstance(inner_synth, GeminiSynthesizer):
            extra_payload["thinking_level"] = inner_synth.thinking_level
        answer, usage = await synthesize_stage(
            self,
            spec,
            _RedactingSynthesizer(inner_synth, self._redact),
            cleaned,
            context_block,
            len(top),
            emitter,
            embedding_tokens,
            instruction=self._instruction,
            embedding_model=self.config.embedding_model,
            extra_payload=extra_payload,
        )
        return EngineResult(
            engine_id=self.engine_id,
            engine_label=self.engine_label,
            answer=answer,
            citations=self.chunks_to_citations(top, max_citations=min(len(top), 50)) if top else [],
            retrieved_chunks=top,
            agent_steps=[],
            latency_ms=max(1, int((time.perf_counter() - start) * 1000)),
            cost_usd=round(self._cost_from_usage(usage, spec.id) + rank_cost, 8),
            stage_log=self.stage_log_of(emitter),
            usage=usage,
            flags=EngineFlags(reranker_used=reranker_used, adk_runner_used=False, layout_source=LAYOUT_SOURCE),
        )


__all__ = [
    "DENSE_RETRIEVE_SERVICE",
    "HybridCandidate",
    "LAYOUT_SOURCE",
    "RETRIEVE_SERVICE",
    "RerankedCandidate",
    "VectorSearchV2Engine",
    "VectorSearchV2EngineConfig",
    "apply_rank_scores",
    "build_batch_search_body",
    "build_rank_records",
    "build_ranking_client",
    "build_vvs2_client",
    "parse_batch_search_candidates",
    "rank_title",
    "redacted_search_request",
]
