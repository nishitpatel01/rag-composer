"""Managed Vertex AI RAG Engine (``RagCorpus`` + ``:retrieveContexts`` + ``VertexRagStore``).

Pure Python stdlib at import time — ``rag_composer.clients.rag_engine.VertexRagClient``
(``[gcp-rest]`` extra) and ``google.genai`` (``[vertex]`` extra) are imported lazily only when
needed to construct live clients.

Invariants:
* **Fail-closed ACLs**: ``RagCorpus`` enforces IAM at the corpus boundary only (not per-document
  chunk ACLs). Any call with ``caller_access is not None and caller_access.is_restricted`` raises
  ``AclEnforcementUnsupportedError`` inside a failed ``retrieve`` stage before any network call.
* **Cosine distance semantics**: Vertex AI RAG Engine REST v1 ``:retrieveContexts`` returns cosine
  *distance* inside the ``"score"`` field (lower = closer) and may leave ``"distance"`` as
  ``null``. Returned rank order is preserved (never re-sorted descending), ``score`` keeps the
  numeric distance (falling back to ``"distance"`` only when ``"score"`` is null), and ``distance``
  stores the nullable numeric value explicitly.
* **Redaction**: project IDs, ``projects/<number>``, corpus IDs, and bucket names are redacted
  from stage payloads and propagated error messages.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import importlib
import json
import math
from pathlib import PurePosixPath
import re
import threading
import time
from typing import TYPE_CHECKING, Any, NoReturn

from rag_composer.core.acl import (
    AclEnforcementUnsupportedError,
    CallerAccessContext,
    acl_stage_metadata,
)
from rag_composer.core.config import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_THINKING_LEVEL,
    VALID_THINKING_LEVELS,
    RagEngineConfig,
)
from rag_composer.core.models import (
    BoundingBox,
    DocumentChunk,
    EngineFlags,
    EngineResult,
    TokenUsage,
    _SerializableMixin,
)
from rag_composer.core.pipeline_spec import RAG_ENGINE_GROUNDED_MODEL_ID
from rag_composer.core.pricing import PriceRegistry, cost_from_usage
from rag_composer.core.telemetry import StageEmitter
from rag_composer.engines.base import BaseRAGEngine
from rag_composer.engines.common_stages import synthesize_stage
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
    from rag_composer.clients.rag_engine import VertexRagClient
    from rag_composer.clients.registry import ClientRegistry

RETRIEVE_SERVICE = "Vertex AI RAG Engine · retrieveContexts"
TIER_PROFILE = "rag_engine"
LAYOUT_SOURCE = "vertex_ai_rag_engine"
BBOX_SOURCE = "page"
PROVIDER_VERTEX_RAG_ENGINE = "vertex_rag_engine"
GROUNDED_MODEL_ID = RAG_ENGINE_GROUNDED_MODEL_ID
SCORE_SEMANTICS = "cosine_distance_lower_is_closer"
MODEL_INSTRUCTION = (
    "Answer the question using ONLY the retrieved Vertex AI RAG Engine chunks below. Each chunk "
    "is headed by its document and page. Cite the document name and page for every claim. If the "
    "chunks do not contain the answer, say so."
)

_MAX_CONTEXTS = 50
_MAX_TEXT_CHARS = 8000
_UPLOAD_FILE_PREFIX_RE = re.compile(r"^f_[0-9a-f]{12}-")
_UPLOAD_WS_RE = re.compile(r"^upl_[0-9a-f]{12}$")
_SAFE_SCOPE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,62}$")
_PROJECT_NUMBER_RE = re.compile(r"projects/\d+")


class RagEngineResponseError(ValueError):
    """``:retrieveContexts`` or ``VertexRagStore`` returned an empty, malformed, or cross-scope payload."""


@dataclass(frozen=True)
class RetrievedContextHit:
    """Single retrieved context from ``:retrieveContexts``.

    Note: ``score`` holds the API's cosine *distance* (lower = closer, reported under ``"score"``
    by Vertex AI RAG Engine v1 while ``"distance"`` may be ``null``). ``distance`` is ``None``
    only when neither ``"score"`` nor ``"distance"`` carried a finite numeric value.
    """

    rank: int
    chunk_id: str
    file_id: str
    doc_name: str
    uri: str
    solicitation_id: str
    page_number: int
    last_page: int
    page_source: str
    score: float
    text: str
    distance: float | None = None


@dataclass(frozen=True)
class VertexRagEngineConfig(_SerializableMixin):
    """Engine configuration wrapping ``rag_composer.core.config.RagEngineConfig``."""

    project_id: str
    rag: RagEngineConfig = field(default_factory=RagEngineConfig)
    corpus_bucket: str = ""
    upload_bucket: str = ""
    upload_corpus_prefix: str = "rag-corpus-"
    default_model: str = DEFAULT_GEMINI_MODEL
    grounded_base_model: str = ""
    genai_location: str = "global"
    thinking_level: str = DEFAULT_THINKING_LEVEL
    query_timeout_seconds: int = 90
    use_grounded_mode: bool = False
    vector_distance_threshold: float | None = None
    engine_label: str = "Managed Vertex AI RAG Engine"

    def __post_init__(self) -> None:
        if not isinstance(self.project_id, str) or not self.project_id.strip():
            raise ValueError("project_id must be a non-empty string")
        object.__setattr__(self, "project_id", self.project_id.strip())
        if not isinstance(self.rag, RagEngineConfig):
            raise TypeError("rag must be a RagEngineConfig instance")
        for name in (
            "corpus_bucket",
            "upload_bucket",
            "upload_corpus_prefix",
            "default_model",
            "grounded_base_model",
            "genai_location",
            "engine_label",
        ):
            if not isinstance(getattr(self, name), str):
                raise TypeError(f"{name} must be a string")
        if not self.default_model.strip():
            raise ValueError("default_model must be a non-empty string")
        if not self.genai_location.strip():
            raise ValueError("genai_location must be a non-empty string")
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
        if not isinstance(self.use_grounded_mode, bool):
            raise TypeError("use_grounded_mode must be a boolean")
        if self.vector_distance_threshold is not None:
            raw = self.vector_distance_threshold
            if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
                raise ValueError(f"vector_distance_threshold must be a finite number or None, got {raw!r}")
            if not 0.0 <= float(raw) <= 2.0:
                raise ValueError(f"vector_distance_threshold must be in [0.0, 2.0], got {raw!r}")

    @property
    def embedding_model(self) -> str:
        """Corpus embedding model reported in ``TokenUsage``."""
        return self.rag.embedding_model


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


def _redact_uri(uri: str, *, corpus_bucket: str = "", upload_bucket: str = "") -> str:
    out = str(uri or "")
    pairs = [
        (b.strip(), label)
        for b, label in ((upload_bucket, "${UPLOAD_BUCKET}"), (corpus_bucket, "${GCS_CORPUS_BUCKET}"))
        if isinstance(b, str) and b.strip()
    ]
    for bucket, label in sorted(pairs, key=lambda item: -len(item[0])):
        out = out.replace(bucket, label)
    return out


def _redact_all(
    text: str,
    *,
    project_id: str,
    corpus_id: str = "",
    extra_corpus_id: str = "",
    corpus_bucket: str = "",
    upload_bucket: str = "",
) -> str:
    pairs = [
        (upload_bucket.strip(), "${UPLOAD_BUCKET}"),
        (corpus_bucket.strip(), "${GCS_CORPUS_BUCKET}"),
        (corpus_id.strip(), "${RAG_ENGINE_CORPUS_ID}"),
        (extra_corpus_id.strip(), "${UPLOAD_RAG_CORPUS_ID}"),
        (project_id.strip(), "${GCP_PROJECT_ID}"),
    ]
    out = str(text or "")
    for raw, placeholder in sorted((p for p in pairs if p[0]), key=lambda item: -len(item[0])):
        out = out.replace(raw, placeholder)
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


class _RedactingSynthesizer:
    """Thin proxy ensuring synthesis exceptions are redacted before stage telemetry records them."""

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


def grounded_model_spec(
    *,
    location: str = "global",
    label: str = "Vertex AI RAG Engine Grounded (Gemini)",
) -> SynthesisModelSpec:
    """Return the ``SynthesisModelSpec`` for native ``VertexRagStore`` grounded Gemini synthesis."""
    return SynthesisModelSpec(
        id=RAG_ENGINE_GROUNDED_MODEL_ID,
        provider=PROVIDER_VERTEX_RAG_ENGINE,
        label=label,
        location=location,
    )


def _coerce_spec(spec: ModelSpecLike) -> SynthesisModelSpec:
    if not isinstance(spec, ModelSpecLike):
        raise TypeError("synthesis_model must provide id, provider, label, and location attributes")
    return SynthesisModelSpec(
        id=spec.id,
        provider=spec.provider,
        label=spec.label or spec.id,
        location=spec.location,
    )


def _clean_doc_name(raw_name: str) -> str:
    return _UPLOAD_FILE_PREFIX_RE.sub("", raw_name)


def _scope_of(uri: str) -> str:
    parent = PurePosixPath(uri.split("://", 1)[-1]).parent.name
    if parent.startswith("solicitation_"):
        return "_".join(parent.split("_")[:2])
    if _UPLOAD_WS_RE.match(parent):
        return parent
    return "unknown"


def _is_finite_num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def extract_short_corpus_id(resource_name: str) -> str:
    """Extract ``<short_id>`` from ``projects/<project>/locations/<loc>/ragCorpora/<short_id>``."""
    if not isinstance(resource_name, str) or "/ragCorpora/" not in resource_name:
        raise ValueError(f"expected a RagCorpus resource name (.../ragCorpora/<id>), got {resource_name!r}")
    short_id = resource_name.rsplit("/ragCorpora/", 1)[-1].strip().strip("/")
    if not short_id or "/" in short_id or not _ID_RE.fullmatch(short_id):
        raise ValueError(f"invalid RagCorpus resource name: {resource_name!r}")
    return short_id


def build_retrieve_body(
    query: str,
    *,
    corpus_path: str,
    top_k: int = 10,
    rag_file_ids: Sequence[str] = (),
    vector_distance_threshold: float | None = None,
) -> dict[str, Any]:
    """Build a validated REST v1 ``RetrieveContextsRequest`` JSON body."""
    if not isinstance(query, str) or not query.strip() or len(query) > 4000:
        raise ValueError("query must be a non-empty string of at most 4000 characters")
    if not isinstance(corpus_path, str) or "/ragCorpora/" not in corpus_path:
        raise ValueError(f"corpus_path must be a full RagCorpus resource path, got {corpus_path!r}")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= _MAX_CONTEXTS:
        raise ValueError(f"top_k must be in [1, {_MAX_CONTEXTS}], got {top_k!r}")
    resource: dict[str, Any] = {"ragCorpus": corpus_path.strip()}
    if rag_file_ids:
        resource["ragFileIds"] = [str(fid).strip() for fid in rag_file_ids if str(fid).strip()]
    retrieval_cfg: dict[str, Any] = {"topK": top_k}
    if vector_distance_threshold is not None:
        if not _is_finite_num(vector_distance_threshold) or not 0.0 <= float(vector_distance_threshold) <= 2.0:
            raise ValueError(f"vector_distance_threshold must be in [0.0, 2.0], got {vector_distance_threshold!r}")
        retrieval_cfg["filter"] = {"vectorDistanceThreshold": float(vector_distance_threshold)}
    return {
        "vertexRagStore": {"ragResources": [resource]},
        "query": {
            "text": query.strip(),
            "ragRetrievalConfig": retrieval_cfg,
        },
    }


def _parse_page_span(chunk_obj: dict[str, Any]) -> tuple[int, int, str]:
    span = chunk_obj.get("pageSpan") if isinstance(chunk_obj.get("pageSpan"), dict) else {}
    first = span.get("firstPage")
    last = span.get("lastPage")
    if isinstance(first, int) and not isinstance(first, bool) and first >= 1:
        end = int(last) if isinstance(last, int) and not isinstance(last, bool) and last >= first else first
        return first, end, "chunk.pageSpan"
    return 1, 1, "document_default_page_1"


def parse_retrieve_response(doc: Any) -> tuple[RetrievedContextHit, ...]:
    """Parse ``RetrieveContextsResponse`` into ``RetrievedContextHit`` rows; fail loud on 0 contexts.

    Preserves the API's returned order (``:retrieveContexts`` returns cosine *distance* inside
    ``"score"`` where lower = closer, and may leave ``"distance"`` as ``null``).
    """
    if not isinstance(doc, dict):
        raise RagEngineResponseError("retrieveContexts response is not a JSON object")
    outer = doc.get("contexts") if isinstance(doc.get("contexts"), dict) else {}
    raw_items = outer.get("contexts") if isinstance(outer.get("contexts"), list) else []
    if not raw_items:
        raise RagEngineResponseError("Vertex AI RAG Engine returned 0 contexts")
    hits: list[RetrievedContextHit] = []
    for rank, item in enumerate(raw_items[:_MAX_CONTEXTS], start=1):
        if not isinstance(item, dict):
            raise RagEngineResponseError(f"context {rank}: item is not an object")
        chunk_obj = item.get("chunk") if isinstance(item.get("chunk"), dict) else {}
        text = str(item.get("text") or chunk_obj.get("text") or "").strip()
        if not text:
            raise RagEngineResponseError(f"context {rank}: empty chunk text")
        uri = str(item.get("sourceUri") or "").strip()
        display = str(item.get("sourceDisplayName") or "").strip()
        raw_file_name = PurePosixPath(uri).name if uri else display
        doc_name = _clean_doc_name(raw_file_name or display)
        if not doc_name:
            raise RagEngineResponseError(f"context {rank}: missing sourceUri and sourceDisplayName")
        scope_id = _scope_of(uri) if uri else "unknown"
        first_page, last_page, page_source = _parse_page_span(chunk_obj)
        raw_score = item.get("score")
        raw_distance = item.get("distance")
        resolved: float | None
        if _is_finite_num(raw_score):
            resolved = round(float(raw_score), 4)
        elif _is_finite_num(raw_distance):
            resolved = round(float(raw_distance), 4)
        else:
            resolved = None
        score = resolved if resolved is not None else 0.0
        file_id = str(chunk_obj.get("fileId") or f"f{rank}").strip()
        raw_cid = str(chunk_obj.get("chunkId") or f"c{rank}").strip()
        hits.append(
            RetrievedContextHit(
                rank=rank,
                chunk_id=f"rag_{file_id[:16]}_p{first_page}_{raw_cid[:16]}",
                file_id=file_id,
                doc_name=doc_name,
                uri=uri,
                solicitation_id=scope_id,
                page_number=first_page,
                last_page=last_page,
                page_source=page_source,
                score=score,
                text=text[:_MAX_TEXT_CHARS],
                distance=resolved,
            )
        )
    return tuple(hits)


def hits_to_chunks(hits: Sequence[RetrievedContextHit], *, tier_profile: str = TIER_PROFILE) -> list[DocumentChunk]:
    """Convert retrieved RAG Engine contexts into ``DocumentChunk`` instances."""
    chunks: list[DocumentChunk] = []
    for hit in hits:
        doc_type = "UPLOADED_DOCUMENT" if hit.solicitation_id.startswith("upl_") else "UNKNOWN"
        chunks.append(
            DocumentChunk(
                chunk_id=hit.chunk_id,
                tier_profile=tier_profile,
                solicitation_id=hit.solicitation_id,
                doc_name=hit.doc_name,
                doc_type=doc_type,
                element_type="rag_chunk",
                section_id=None,
                amendment_number=0,
                effective_date=None,
                amends_section=None,
                page_number=hit.page_number,
                bbox=BoundingBox(page=hit.page_number, x0=0.0, y0=0.0, x1=1.0, y1=1.0),
                content=hit.text,
                score=hit.score,
                layout_source=LAYOUT_SOURCE,
                bbox_source=BBOX_SOURCE,
            )
        )
    return chunks


def chunks_context(chunks: Sequence[DocumentChunk]) -> str:
    """Format retrieved chunks for external synthesis prompts."""
    return "\n\n".join(f"[{c.doc_name} · p.{c.page_number} · {c.chunk_id}]\n{c.content}" for c in chunks)


def build_rag_client(
    config: VertexRagEngineConfig,
    *,
    registry: ClientRegistry | None = None,
    token_provider: Any | None = None,
) -> VertexRagClient:
    """Construct a bounded-retry ``VertexRagClient`` (lazy-imports ``[gcp-rest]`` extra)."""
    if not isinstance(config, VertexRagEngineConfig):
        raise TypeError("config must be a VertexRagEngineConfig instance")
    client_cls = _import_gcp_rest(
        "VertexRagClient",
        "rag_composer.clients.rag_engine",
        "VertexRagClient",
    )
    attempt = float(config.rag.timeout_seconds)
    budget = float(min(attempt * 2.0, float(config.query_timeout_seconds)))
    return client_cls(
        project_id=config.project_id,
        location=config.rag.location,
        token_provider=token_provider,
        registry=registry,
        attempt_timeout_seconds=attempt,
        budget_seconds=budget,
    )


def _build_grounded_config(
    *,
    instruction: str,
    corpus_path: str,
    file_ids: tuple[str, ...],
    top_k: int,
    thinking_level: str,
) -> Any:
    """Build ``GenerateContentConfig`` (``google.genai.types`` when installed, else canonical dict)."""
    try:
        from google.genai import types
    except ImportError:
        rag_resource: dict[str, Any] = {"rag_corpus": corpus_path}
        if file_ids:
            rag_resource["rag_file_ids"] = list(file_ids)
        return {
            "system_instruction": instruction,
            "tools": [
                {
                    "retrieval": {
                        "vertex_rag_store": {
                            "rag_resources": [rag_resource],
                            "rag_retrieval_config": {"top_k": top_k},
                        }
                    }
                }
            ],
            "thinking_config": {"thinking_level": thinking_level},
        }
    rag_res = types.VertexRagStoreRagResource(
        rag_corpus=corpus_path,
        rag_file_ids=list(file_ids) if file_ids else None,
    )
    rag_tool = types.Tool(
        retrieval=types.Retrieval(
            vertex_rag_store=types.VertexRagStore(
                rag_resources=[rag_res],
                rag_retrieval_config=types.RagRetrievalConfig(top_k=top_k),
            )
        )
    )
    return types.GenerateContentConfig(
        system_instruction=instruction,
        tools=[rag_tool],
        thinking_config=types.ThinkingConfig(thinking_level=thinking_level),
    )


class VertexRagEngine(BaseRAGEngine):
    """Managed Vertex AI RAG Engine (``:retrieveContexts`` + external LLM or ``VertexRagStore``)."""

    engine_id: str = "rag_engine"
    engine_label: str = "Managed Vertex AI RAG Engine"
    tier_profile: str = TIER_PROFILE
    stages: tuple[str, ...] = ("query_prep", "retrieve", "synthesize", "evaluate")

    def __init__(
        self,
        config: VertexRagEngineConfig,
        *,
        synthesis_model: ModelSpecLike | None = None,
        client: Any | None = None,
        genai_client: Any | None = None,
        synthesizer: Synthesizer | None = None,
        registry: ClientRegistry | None = None,
        token_provider: Any | None = None,
        pricing: PriceRegistry | None = None,
        query_prep: Callable[[str], str] | None = None,
        instruction: str = MODEL_INSTRUCTION,
    ) -> None:
        if not isinstance(config, VertexRagEngineConfig):
            raise TypeError("config must be a VertexRagEngineConfig instance")
        if pricing is not None and not isinstance(pricing, PriceRegistry):
            raise TypeError("pricing must be a PriceRegistry instance or None")
        if query_prep is not None and not callable(query_prep):
            raise TypeError("query_prep must be callable or None")
        if config.engine_label.strip():
            self.engine_label = config.engine_label.strip()
        super().__init__(config=config)
        self.config: VertexRagEngineConfig = config

        if synthesis_model is not None:
            self.synthesis_model: SynthesisModelSpec = _coerce_spec(synthesis_model)
        elif config.use_grounded_mode:
            self.synthesis_model = grounded_model_spec(location=config.genai_location)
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
        self._registry = registry
        self._token_provider = token_provider
        self._pricing = pricing
        self._query_prep_fn = query_prep
        self._instruction = instruction
        self._lock = threading.Lock()

    @staticmethod
    def _is_grounded_mode(spec: ModelSpecLike) -> bool:
        return spec.provider == PROVIDER_VERTEX_RAG_ENGINE or spec.id == RAG_ENGINE_GROUNDED_MODEL_ID

    @property
    def grounded_mode(self) -> bool:
        """True when configured to ground Gemini natively with ``VertexRagStore``."""
        return self._is_grounded_mode(self.synthesis_model)

    def _redact(self, text: str, extra_corpus_id: str = "") -> str:
        return _redact_all(
            text,
            project_id=self.config.project_id,
            corpus_id=self.config.rag.corpus_id,
            extra_corpus_id=extra_corpus_id,
            corpus_bucket=self.config.corpus_bucket,
            upload_bucket=self.config.upload_bucket,
        )

    def _parent_path(self) -> str:
        return f"projects/{self.config.project_id}/locations/{self.config.rag.location}"

    def _corpus_path(self, corpus_id: str) -> str:
        return f"{self._parent_path()}/ragCorpora/{corpus_id}"

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        with self._lock:
            if self._client is None:
                self._client = build_rag_client(
                    self.config,
                    registry=self._registry,
                    token_provider=self._token_provider,
                )
            return self._client

    def _get_genai_client(self, location: str) -> Any:
        if self._genai_client is not None:
            return self._genai_client
        genai = _import_genai("VertexRagEngine grounded synthesis")
        return genai.Client(vertexai=True, project=self.config.project_id, location=location)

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
            ctx.payload = {
                "original_query": original,
                "prepared_query": prepared,
                "sent_to": "Vertex AI RAG Engine query.text",
            }
        return original, prepared

    def _resolve_target_corpus(
        self,
        client: Any,
        solicitation_filter: str | None,
        explicit_file_ids: Sequence[str] | None,
    ) -> tuple[str, tuple[str, ...], str]:
        if explicit_file_ids is not None:
            if not self.config.rag.corpus_id:
                raise RuntimeError("VertexRagEngine requires rag.corpus_id to be configured")
            cleaned_ids = tuple(str(fid).strip() for fid in explicit_file_ids if str(fid).strip())
            return self.config.rag.corpus_id, cleaned_ids, "ragCorpora/${RAG_ENGINE_CORPUS_ID}"

        if not solicitation_filter or not solicitation_filter.strip():
            if not self.config.rag.corpus_id:
                raise RuntimeError("VertexRagEngine requires rag.corpus_id to be configured")
            return self.config.rag.corpus_id, (), "ragCorpora/${RAG_ENGINE_CORPUS_ID}"

        scope = solicitation_filter.strip()
        if scope.startswith("upl_"):
            if not _UPLOAD_WS_RE.fullmatch(scope):
                raise ValueError(f"upload workspace id must match {_UPLOAD_WS_RE.pattern}, got {solicitation_filter!r}")
            display_name = f"{self.config.upload_corpus_prefix}{scope}"
            corpora_path = f"{self._parent_path()}/ragCorpora"
            for item in client.list_corpora(corpora_path):
                if isinstance(item, dict) and item.get("displayName") == display_name:
                    short_id = extract_short_corpus_id(str(item.get("name") or ""))
                    return short_id, (), f"ragCorpora/{display_name}"
            raise RuntimeError(
                f"upload workspace {scope} has no Vertex AI RAG Engine corpus '{display_name}'"
            )

        if not _SAFE_SCOPE_RE.fullmatch(scope):
            raise ValueError(f"invalid solicitation_filter for rag_engine: {solicitation_filter!r}")
        if not self.config.rag.corpus_id:
            raise RuntimeError("VertexRagEngine requires rag.corpus_id to be configured")
        corpus_id = self.config.rag.corpus_id
        matched_ids: list[str] = []
        needles = (f"/{scope}_", f"/{scope}/")
        for rf in client.list_files(self._corpus_path(corpus_id)):
            if not isinstance(rf, dict):
                continue
            uris = (rf.get("gcsSource") or {}).get("uris") or []
            if any(any(needle in str(u) for needle in needles) for u in uris):
                rf_id = str(rf.get("name") or "").rsplit("/", 1)[-1].strip()
                if rf_id:
                    matched_ids.append(rf_id)
        if not matched_ids:
            raise RagEngineResponseError(f"0 RagFiles matched solicitation_filter={scope!r}")
        return corpus_id, tuple(matched_ids), "ragCorpora/${RAG_ENGINE_CORPUS_ID}"

    async def _retrieve(
        self,
        prepared: str,
        emitter: StageEmitter,
        *,
        solicitation_filter: str | None,
        rag_file_ids: Sequence[str] | None,
        top_k: int,
        vector_distance_threshold: float | None,
    ) -> tuple[tuple[RetrievedContextHit, ...], str, tuple[str, ...], str]:
        client = self._get_client()
        endpoint_label = f"locations/{self.config.rag.location}:retrieveContexts"
        try:
            corpus_id, file_ids, corpus_label = await self.blocking(
                self._resolve_target_corpus, client, solicitation_filter, rag_file_ids
            )
        except Exception as exc:
            _reraise_redacted(exc, self._redact)

        corpus_path = self._corpus_path(corpus_id)
        body = build_retrieve_body(
            prepared,
            corpus_path=corpus_path,
            top_k=top_k,
            rag_file_ids=file_ids,
            vector_distance_threshold=vector_distance_threshold,
        )
        redact_fn = lambda text: self._redact(text, corpus_id)  # noqa: E731
        shown_body = json.loads(redact_fn(json.dumps(body)))
        async with self.stage(
            emitter,
            "retrieve",
            label="Vertex AI RAG Engine (:retrieveContexts)",
            service=RETRIEVE_SERVICE,
            request={"method": "POST", "endpoint": endpoint_label, "corpus": corpus_label, "body": shown_body},
        ) as ctx:
            t0 = time.perf_counter()
            try:
                doc, attempts = await self.blocking(
                    client.request, "POST", f"{self._parent_path()}:retrieveContexts", body=body
                )
            except Exception as exc:
                _reraise_redacted(exc, redact_fn)
            api_ms = max(1, int((time.perf_counter() - t0) * 1000))
            hits = parse_retrieve_response(doc)
            if solicitation_filter and solicitation_filter.strip().startswith("upl_"):
                scope = solicitation_filter.strip()
                outside = [h.doc_name for h in hits if h.solicitation_id != scope]
                if outside:
                    raise RagEngineResponseError(
                        f"Vertex AI RAG Engine returned chunk(s) outside workspace {scope}: {outside[:5]}"
                    )
            ctx.payload = {
                "api_request": shown_body,
                "corpus": corpus_label,
                "location": self.config.rag.location,
                "embedding_model": self.config.rag.embedding_model,
                "score_semantics": SCORE_SEMANTICS,
                "rows_returned": len(hits),
                "api_ms": api_ms,
                "attempts": attempts,
                "retrieval_api_fee_usd": 0.0,
                "query_embedding_tokens": "managed internally by Vertex AI RAG Engine",
                "solicitation_filter": solicitation_filter or "all corpus files",
                "contexts": [
                    {
                        "rank": h.rank,
                        "chunk_id": h.chunk_id,
                        "doc_name": h.doc_name,
                        "solicitation_id": h.solicitation_id,
                        "uri": _redact_uri(
                            h.uri,
                            corpus_bucket=self.config.corpus_bucket,
                            upload_bucket=self.config.upload_bucket,
                        ),
                        "page_number": h.page_number,
                        "last_page": h.last_page,
                        "page_source": h.page_source,
                        "score": h.score,
                        "distance": h.distance,
                        "text": h.text[:1200],
                    }
                    for h in hits
                ],
            }
        return hits, corpus_id, file_ids, corpus_label

    async def _synthesize_grounded(
        self,
        query: str,
        corpus_id: str,
        file_ids: tuple[str, ...],
        corpus_label: str,
        top_k: int,
        spec: SynthesisModelSpec,
        emitter: StageEmitter,
    ) -> tuple[str, TokenUsage, str]:
        base_model = (self.config.grounded_base_model or self.config.default_model).strip()
        spec_loc = (spec.location or "").strip()
        cfg_loc = self.config.genai_location.strip()
        if self.config.grounded_base_model.strip() or (
            self._is_grounded_mode(spec) and (not spec_loc or spec_loc == "global")
        ):
            location = cfg_loc or spec_loc or "global"
        else:
            location = spec_loc or cfg_loc or "global"
        thinking = self.config.thinking_level.upper()
        corpus_path = self._corpus_path(corpus_id)
        redact_fn = lambda text: self._redact(text, corpus_id)  # noqa: E731
        req_summary = {
            "model": base_model,
            "pseudo_model": RAG_ENGINE_GROUNDED_MODEL_ID,
            "location": location,
            "corpus": corpus_label,
            "top_k": top_k,
            "thinking_level": thinking,
            "method": "models.generate_content (VertexRagStore tool)",
        }
        async with self.stage(
            emitter,
            "synthesize",
            label="VertexRagStore grounded synthesis",
            service=f"Vertex AI · {base_model} + VertexRagStore",
            request=req_summary,
        ) as ctx:
            def _call() -> Any:
                genai = self._get_genai_client(location)
                gen_cfg = _build_grounded_config(
                    instruction=self._instruction,
                    corpus_path=corpus_path,
                    file_ids=file_ids,
                    top_k=top_k,
                    thinking_level=thinking,
                )
                return genai.models.generate_content(model=base_model, contents=query, config=gen_cfg)

            try:
                resp = await self.blocking(_call)
            except ModuleNotFoundError:
                raise
            except Exception as exc:
                _reraise_redacted(exc, redact_fn)

            answer = str(getattr(resp, "text", "") or "").strip()
            if not answer:
                raise ValueError(f"VertexRagStore generate_content ({base_model}) returned an empty answer")
            meta = getattr(resp, "usage_metadata", None)
            if meta is None:
                raise ValueError("VertexRagStore generate_content returned no usage_metadata")
            candidates = getattr(resp, "candidates", None) or []
            cand0 = candidates[0] if candidates else None
            finish = getattr(cand0, "finish_reason", "") if cand0 else ""
            gm = getattr(cand0, "grounding_metadata", None) if cand0 else None
            g_chunks = getattr(gm, "grounding_chunks", None) or []
            usage = TokenUsage(
                prompt_tokens=int(getattr(meta, "prompt_token_count", 0) or 0),
                output_tokens=int(getattr(meta, "candidates_token_count", 0) or 0),
                thinking_tokens=int(getattr(meta, "thoughts_token_count", 0) or 0),
                embedding_tokens=0,
                model=spec.id,
                embedding_model=self.config.rag.embedding_model,
            )
            ctx.payload = {
                "model": spec.id,
                "underlying_gemini_model": base_model,
                "provider": spec.provider,
                "corpus": corpus_label,
                "thinking_level": thinking,
                "prompt_tokens": usage.prompt_tokens,
                "output_tokens": usage.output_tokens,
                "thinking_tokens": usage.thinking_tokens,
                "grounding_chunks_count": len(g_chunks),
                "stop_reason": str(getattr(finish, "name", finish) or ""),
                "response_id": str(getattr(resp, "response_id", "") or ""),
                "answer": answer,
            }
        return answer, usage, base_model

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
        rag_file_ids: Sequence[str] | None = None,
        top_k: int | None = None,
        vector_distance_threshold: float | None = None,
    ) -> EngineResult:
        """Execute ``query_prep -> :retrieveContexts -> (external LLM | VertexRagStore Gemini)``."""
        _ = question_id
        cleaned = self.validate_query_inputs(query, solicitation_filter)
        eff_top_k = self.config.rag.top_k if top_k is None else top_k
        eff_threshold = (
            self.config.vector_distance_threshold
            if vector_distance_threshold is None
            else vector_distance_threshold
        )
        spec = (
            _coerce_spec(model_spec)
            if model_spec is not None
            else (_coerce_spec(synthesizer.spec) if synthesizer is not None else self.synthesis_model)
        )
        grounded = self._is_grounded_mode(spec)

        start = time.perf_counter()
        _, prepared = await self._query_prep(cleaned, emitter)

        # CRITICAL invariant: RagCorpus enforces IAM at the corpus boundary only — fail closed!
        if caller_access is not None and caller_access.is_restricted:
            async with self.stage(
                emitter,
                "retrieve",
                label="Vertex AI RAG Engine (:retrieveContexts)",
                service=RETRIEVE_SERVICE,
                request={"query": prepared, **acl_stage_metadata(self.engine_id, caller_access)},
            ):
                raise AclEnforcementUnsupportedError(
                    "Vertex AI RAG Engine enforces IAM at the RagCorpus boundary, not per-document chunk ACLs "
                    f"(cannot safely restrict persona '{caller_access.persona_id}' inside a shared corpus; "
                    "isolate sensitive groups into dedicated corpora or use a store with per-chunk ACL filtering)."
                )

        hits, corpus_id, file_ids, corpus_label = await self._retrieve(
            prepared,
            emitter,
            solicitation_filter=solicitation_filter,
            rag_file_ids=rag_file_ids,
            top_k=eff_top_k,
            vector_distance_threshold=eff_threshold,
        )
        chunks = hits_to_chunks(hits)
        redact_fn = lambda text: self._redact(text, corpus_id)  # noqa: E731
        if grounded:
            answer, usage, priced_model_id = await self._synthesize_grounded(
                cleaned, corpus_id, file_ids, corpus_label, eff_top_k, spec, emitter
            )
        else:
            inner_synth = self._resolve_synthesizer(spec, synthesizer)
            extra_payload: dict[str, Any] = {
                "context_source": "Vertex AI RAG Engine RetrieveContexts",
                "context_chunks": len(chunks),
                "corpus": corpus_label,
            }
            if isinstance(inner_synth, GeminiSynthesizer):
                extra_payload["thinking_level"] = inner_synth.thinking_level
            answer, usage = await synthesize_stage(
                self,
                spec,
                _RedactingSynthesizer(inner_synth, redact_fn),
                cleaned,
                chunks_context(chunks),
                len(chunks),
                emitter,
                0,
                instruction=self._instruction,
                embedding_model=self.config.rag.embedding_model,
                extra_payload=extra_payload,
            )
            priced_model_id = spec.id

        return EngineResult(
            engine_id=self.engine_id,
            engine_label=self.engine_label,
            answer=answer,
            citations=self.chunks_to_citations(chunks, max_citations=min(len(chunks), 50)),
            retrieved_chunks=chunks,
            agent_steps=[],
            latency_ms=max(1, int((time.perf_counter() - start) * 1000)),
            cost_usd=self._cost_from_usage(usage, priced_model_id),
            stage_log=self.stage_log_of(emitter),
            usage=usage,
            flags=EngineFlags(reranker_used=False, adk_runner_used=False, layout_source=LAYOUT_SOURCE),
        )


__all__ = [
    "BBOX_SOURCE",
    "GROUNDED_MODEL_ID",
    "LAYOUT_SOURCE",
    "MODEL_INSTRUCTION",
    "PROVIDER_VERTEX_RAG_ENGINE",
    "RAG_ENGINE_GROUNDED_MODEL_ID",
    "RETRIEVE_SERVICE",
    "RagEngineResponseError",
    "RetrievedContextHit",
    "SCORE_SEMANTICS",
    "TIER_PROFILE",
    "VertexRagEngine",
    "VertexRagEngineConfig",
    "build_rag_client",
    "build_retrieve_body",
    "chunks_context",
    "extract_short_corpus_id",
    "grounded_model_spec",
    "hits_to_chunks",
    "parse_retrieve_response",
]
