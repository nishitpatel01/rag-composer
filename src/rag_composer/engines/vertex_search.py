"""Managed Vertex AI Search (Discovery Engine REST v1) RAG engine and pure parsing helpers.

Pure Python stdlib at import time — ``rag_composer.clients.vertex_search.DiscoveryEngineClient``
(``[gcp-rest]`` extra) is imported lazily only when constructing a default live client, and
``google.genai`` (``[vertex]`` extra) is imported lazily only when constructing a default Gemini
synthesizer.

Supports two synthesis modes:
* Managed summary pseudo-model (``vertex-ai-search-summary``): attaches ``summarySpec`` to the
  same ``:search`` request (one billable search + generative summary add-on; no second call).
* External synthesizer (Gemini or Claude via ``Synthesizer``): retrieves extractive segments and
  runs ``synthesize_stage`` ("buy retrieval, build generation").

Response parsing is strict (no fabrication): missing ``derivedStructData``, missing
``extractive_segments``, invalid ``pageNumber``, or skipped summaries raise ``VaisResponseError``.
When a restricted ``CallerAccessContext`` receives 0 search results, the engine returns a
deterministic ``acl_refusal_answer`` instead of failing or leaking content to synthesis.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
import importlib
import math
from pathlib import PurePosixPath
import re
import threading
import time
from typing import TYPE_CHECKING, Any, NoReturn

from rag_composer.core.acl import (
    AclValidationError,
    CallerAccessContext,
    acl_refusal_answer,
    acl_stage_metadata,
)
from rag_composer.core.config import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_THINKING_LEVEL,
    VALID_THINKING_LEVELS,
    VertexSearchConfig,
)
from rag_composer.core.models import (
    BoundingBox,
    DocumentChunk,
    EngineFlags,
    EngineResult,
    TokenUsage,
    _SerializableMixin,
)
from rag_composer.core.pipeline_spec import VAIS_SUMMARY_MODEL_ID
from rag_composer.core.pricing import PriceRegistry, cost_from_usage, vais_query_cost_usd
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
    from rag_composer.clients.registry import ClientRegistry
    from rag_composer.clients.vertex_search import DiscoveryEngineClient

LAYOUT_SOURCE = "vertex_ai_search"
BBOX_SOURCE = "page"
PROVIDER_VERTEX_AI_SEARCH = "vertex_ai_search"
SUMMARY_MODEL_ID = VAIS_SUMMARY_MODEL_ID
SEARCH_SERVICE = "Vertex AI Search · search"
MODEL_INSTRUCTION = (
    "Answer the question using ONLY the extractive segments below (returned by Vertex AI Search). "
    "Each segment is headed by its document and page. Cite the document name and page for every "
    "claim. If the segments do not contain the answer, say so."
)

_MAX_RESULTS = 50
_MAX_SEGMENTS_PER_RESULT = 10
_MAX_SNIPPETS = 3
_MAX_TEXT_CHARS = 8000
_MARKER_RE = re.compile(r"\[(\d{1,2}(?:\s*,\s*\d{1,2})*)\]")
_UPLOAD_FILE_PREFIX_RE = re.compile(r"^f_[0-9a-f]{12}-")
_UPLOAD_WS_RE = re.compile(r"^upl_[0-9a-f]{12}$")
_SAFE_GROUP_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@/-]{0,127}$")
_SAFE_WORKSPACE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_SAFE_FIELD_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_PROJECT_NUMBER_RE = re.compile(r"projects/\d+")


class VaisResponseError(ValueError):
    """The search response lacks a required field (no fabrication; preserves service fields)."""


@dataclass(frozen=True)
class Segment:
    """Single extractive segment returned by Vertex AI Search."""

    content: str
    page_number: int
    relevance_score: float | None


@dataclass(frozen=True)
class SearchHit:
    """Single parsed document hit with its extractive segments and snippets."""

    rank: int
    document_id: str
    doc_name: str
    uri: str
    title: str
    solicitation_id: str
    segments: tuple[Segment, ...]
    snippets: tuple[str, ...]


@dataclass(frozen=True)
class SummaryOutcome:
    """Parsed managed Vertex AI Search generative summary and citation metadata."""

    text: str
    skipped_reasons: tuple[str, ...]
    safety_attributes: dict[str, Any] | None
    cited_ranks: tuple[int, ...]
    references: tuple[dict[str, Any], ...]
    citation_metadata: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class SearchOutcome:
    """Parsed ``:search`` response (hits, total size, attribution token, optional summary)."""

    hits: tuple[SearchHit, ...]
    total_size: int
    attribution_token: str
    summary: SummaryOutcome | None


@dataclass(frozen=True)
class VertexAISearchConfig(_SerializableMixin):
    """Engine configuration wrapping ``rag_composer.core.config.VertexSearchConfig``."""

    project_id: str
    search: VertexSearchConfig = field(default_factory=VertexSearchConfig)
    uploads: VertexSearchConfig | None = None
    corpus_bucket: str = ""
    upload_bucket: str = ""
    default_model: str = DEFAULT_GEMINI_MODEL
    genai_location: str = "global"
    thinking_level: str = DEFAULT_THINKING_LEVEL
    query_timeout_seconds: int = 90
    use_summary: bool = False
    allowed_acl_groups: tuple[str, ...] | None = None
    acl_field: str = "allowed_groups"
    workspace_field: str = "workspace_id"
    require_upload_scope: bool = False
    engine_label: str = "Managed Vertex AI Search"

    def __post_init__(self) -> None:
        if not isinstance(self.project_id, str) or not self.project_id.strip():
            raise ValueError("project_id must be a non-empty string")
        object.__setattr__(self, "project_id", self.project_id.strip())
        if not isinstance(self.search, VertexSearchConfig):
            raise TypeError("search must be a VertexSearchConfig instance")
        if self.uploads is not None and not isinstance(self.uploads, VertexSearchConfig):
            raise TypeError("uploads must be a VertexSearchConfig instance or None")
        for name in ("corpus_bucket", "upload_bucket", "default_model", "genai_location", "engine_label"):
            val = getattr(self, name)
            if not isinstance(val, str):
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
        if not isinstance(self.use_summary, bool):
            raise TypeError("use_summary must be a boolean")
        if not isinstance(self.require_upload_scope, bool):
            raise TypeError("require_upload_scope must be a boolean")
        if not isinstance(self.acl_field, str) or not _SAFE_FIELD_RE.fullmatch(self.acl_field):
            raise ValueError(f"acl_field must match {_SAFE_FIELD_RE.pattern}, got {self.acl_field!r}")
        if not isinstance(self.workspace_field, str) or not _SAFE_FIELD_RE.fullmatch(self.workspace_field):
            raise ValueError(f"workspace_field must match {_SAFE_FIELD_RE.pattern}, got {self.workspace_field!r}")
        if self.allowed_acl_groups is not None:
            if isinstance(self.allowed_acl_groups, (str, bytes)):
                raise AclValidationError("allowed_acl_groups must be a sequence of group strings or None")
            normalized: list[str] = []
            for group in self.allowed_acl_groups:
                if not isinstance(group, str) or not _SAFE_GROUP_RE.fullmatch(group.strip()):
                    raise AclValidationError(f"Invalid ACL group identifier: {group!r}")
                cleaned = group.strip()
                if cleaned not in normalized:
                    normalized.append(cleaned)
            object.__setattr__(self, "allowed_acl_groups", tuple(normalized))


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


def _redact_text(text: str, *, project_id: str, corpus_bucket: str = "", upload_bucket: str = "") -> str:
    out = str(text or "")
    pairs = [
        (upload_bucket.strip(), "${UPLOAD_BUCKET}"),
        (corpus_bucket.strip(), "${GCS_CORPUS_BUCKET}"),
        (project_id.strip(), "${GCP_PROJECT_ID}"),
    ]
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


def summary_model_spec(
    *,
    location: str = "global",
    label: str = "Vertex AI Search summary",
) -> SynthesisModelSpec:
    """Return the ``SynthesisModelSpec`` for managed Vertex AI Search grounded summaries."""
    return SynthesisModelSpec(
        id=SUMMARY_MODEL_ID,
        provider=PROVIDER_VERTEX_AI_SEARCH,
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


def is_upload_scope(solicitation_filter: str | None, *, require_upload: bool = False) -> bool:
    """Return ``True`` for a valid ``upl_<12hex>`` workspace id, ``False`` for None/empty or other scopes."""
    if not solicitation_filter:
        return False
    cleaned = solicitation_filter.strip()
    if not cleaned:
        return False
    if cleaned.startswith("upl_"):
        if not _UPLOAD_WS_RE.fullmatch(cleaned):
            raise ValueError(f"upload workspace id must match {_UPLOAD_WS_RE.pattern}, got {solicitation_filter!r}")
        return True
    if require_upload:
        raise ValueError(
            "VertexAISearchEngine is configured with require_upload_scope=True and does not allow "
            f"non-upload filter {solicitation_filter!r}"
        )
    if not _SAFE_WORKSPACE_RE.fullmatch(cleaned):
        raise ValueError(f"solicitation_filter contains unsafe characters: {solicitation_filter!r}")
    return False


def workspace_filter_expr(workspace_id: str, *, workspace_field: str = "workspace_id") -> str:
    """Build a validated ``<workspace_field>: ANY("<id>")`` Discovery Engine filter clause."""
    if not isinstance(workspace_field, str) or not _SAFE_FIELD_RE.fullmatch(workspace_field):
        raise ValueError(f"workspace_field must match {_SAFE_FIELD_RE.pattern}, got {workspace_field!r}")
    if not isinstance(workspace_id, str) or not _SAFE_WORKSPACE_RE.fullmatch(workspace_id.strip()):
        raise ValueError(f"workspace_id contains unsafe characters: {workspace_id!r}")
    return f'{workspace_field}: ANY("{workspace_id.strip()}")'


def build_vais_acl_filter(
    caller_groups: Sequence[str] | None,
    *,
    workspace_id: str | None = None,
    allowed_groups: Collection[str] | None = None,
    acl_field: str = "allowed_groups",
    workspace_field: str = "workspace_id",
) -> str | None:
    """Build a safe Discovery Engine filter combining optional workspace scope and group ACLs."""
    if not isinstance(acl_field, str) or not _SAFE_FIELD_RE.fullmatch(acl_field):
        raise ValueError(f"acl_field must match {_SAFE_FIELD_RE.pattern}, got {acl_field!r}")
    if not isinstance(workspace_field, str) or not _SAFE_FIELD_RE.fullmatch(workspace_field):
        raise ValueError(f"workspace_field must match {_SAFE_FIELD_RE.pattern}, got {workspace_field!r}")
    parts: list[str] = []
    if workspace_id is not None and workspace_id.strip():
        parts.append(workspace_filter_expr(workspace_id, workspace_field=workspace_field))
    if caller_groups is not None:
        if isinstance(caller_groups, (str, bytes)):
            raise AclValidationError("caller_groups must be a sequence of group strings, not a bare string")
        if caller_groups:
            allow_set = set(allowed_groups) if allowed_groups is not None else None
            validated: list[str] = []
            for group in caller_groups:
                if not isinstance(group, str) or not _SAFE_GROUP_RE.fullmatch(group.strip()):
                    raise AclValidationError(f"Invalid VAIS ACL group identifier: {group!r}")
                cleaned = group.strip()
                if allow_set is not None and cleaned not in allow_set:
                    raise AclValidationError(
                        f"Invalid VAIS ACL group {cleaned!r}; allowed: {sorted(allow_set)}"
                    )
                if cleaned not in validated:
                    validated.append(cleaned)
            quoted = ", ".join(f'"{g}"' for g in validated)
            parts.append(f"{acl_field}: ANY({quoted})")
    return " AND ".join(parts) if parts else None


def build_search_body(
    query: str,
    *,
    page_size: int = 10,
    max_segments: int = 3,
    summary_result_count: int | None = None,
    summary_model_version: str = "stable",
    filter_expr: str | None = None,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a validated Discovery Engine ``:search`` JSON request body."""
    if not isinstance(query, str) or not query.strip() or len(query) > 4000:
        raise ValueError("query must be a non-empty string of at most 4000 characters")
    if not isinstance(page_size, int) or isinstance(page_size, bool) or not 1 <= page_size <= 20:
        raise ValueError("page_size must be an integer in [1, 20]")
    if (
        not isinstance(max_segments, int)
        or isinstance(max_segments, bool)
        or not 1 <= max_segments <= _MAX_SEGMENTS_PER_RESULT
    ):
        raise ValueError(f"max_segments must be an integer in [1, {_MAX_SEGMENTS_PER_RESULT}]")
    if filter_expr is not None and (not isinstance(filter_expr, str) or not filter_expr.strip()):
        raise ValueError("filter_expr must be a non-empty string when given")

    spec: dict[str, Any] = {
        "snippetSpec": {"returnSnippet": True},
        "extractiveContentSpec": {
            "maxExtractiveSegmentCount": max_segments,
            "returnExtractiveSegmentScore": True,
        },
    }
    if summary_result_count is not None:
        if (
            not isinstance(summary_result_count, int)
            or isinstance(summary_result_count, bool)
            or not 1 <= summary_result_count <= min(10, page_size)
        ):
            raise ValueError("summary_result_count must be in [1, min(10, page_size)]")
        spec["summarySpec"] = {
            "summaryResultCount": summary_result_count,
            "includeCitations": True,
            "ignoreAdversarialQuery": True,
            "ignoreNonSummarySeekingQuery": False,
            "modelSpec": {"version": summary_model_version},
        }
    body: dict[str, Any] = {"query": query.strip(), "pageSize": page_size, "contentSearchSpec": spec}
    if filter_expr is not None:
        body["filter"] = filter_expr.strip()
    if extra_body:
        body.update(extra_body)
    return body


def _int_page(raw: Any, where: str) -> int:
    try:
        page = int(str(raw).strip())
    except (TypeError, ValueError) as exc:
        raise VaisResponseError(f"{where}: extractive segment has no numeric pageNumber (got {raw!r})") from exc
    if page < 1:
        raise VaisResponseError(f"{where}: pageNumber must be >= 1 (got {page})")
    return page


def _segment(raw: Any, where: str) -> Segment:
    if not isinstance(raw, dict):
        raise VaisResponseError(f"{where}: extractive segment is not an object")
    content = str(raw.get("content") or "").strip()
    if not content:
        raise VaisResponseError(f"{where}: extractive segment has empty content")
    score = raw.get("relevanceScore", raw.get("relevance_score"))
    valid_score = (
        float(score)
        if isinstance(score, (int, float)) and not isinstance(score, bool) and math.isfinite(float(score))
        else None
    )
    return Segment(
        content=content[:_MAX_TEXT_CHARS],
        page_number=_int_page(raw.get("pageNumber", raw.get("page_number")), where),
        relevance_score=valid_score,
    )


def solicitation_of(uri: str) -> str:
    """Derive a scope/workspace prefix from a URI parent directory when present, else ``unknown``."""
    parent = PurePosixPath(uri.split("://", 1)[-1]).parent.name
    if parent.startswith("solicitation_"):
        return "_".join(parent.split("_")[:2])
    if _UPLOAD_WS_RE.match(parent):
        return parent
    return "unknown"


def _clean_doc_name(raw_name: str) -> str:
    return _UPLOAD_FILE_PREFIX_RE.sub("", raw_name)


def _hit(rank: int, raw: Any) -> SearchHit:
    doc = raw.get("document") if isinstance(raw, dict) else None
    data = doc.get("derivedStructData") if isinstance(doc, dict) else None
    if not isinstance(data, dict):
        raise VaisResponseError(f"result {rank}: document.derivedStructData missing")
    struct_data = doc.get("structData") if isinstance(doc, dict) and isinstance(doc.get("structData"), dict) else {}
    doc_id = str(doc.get("id") or raw.get("id") or "").strip()
    uri = str(data.get("link") or "").strip()
    where = f"result {rank} (document {doc_id or '?'})"
    if not doc_id or not uri:
        raise VaisResponseError(f"{where}: missing document id or link")
    segments = [_segment(s, where) for s in (data.get("extractive_segments") or [])[:_MAX_SEGMENTS_PER_RESULT]]
    if not segments:
        raise VaisResponseError(f"{where}: returned no extractive_segments")
    snippets = tuple(
        str(s.get("snippet", "")) for s in (data.get("snippets") or [])[:_MAX_SNIPPETS] if isinstance(s, dict)
    )
    doc_name = str(struct_data.get("doc_name") or "").strip() or _clean_doc_name(PurePosixPath(uri).name)
    scope_id = str(struct_data.get("workspace_id") or "").strip() or solicitation_of(uri)
    title = _UPLOAD_FILE_PREFIX_RE.sub("", str(data.get("title") or ""))
    return SearchHit(
        rank=rank,
        document_id=doc_id,
        doc_name=doc_name,
        uri=uri,
        title=title,
        solicitation_id=scope_id,
        segments=tuple(segments),
        snippets=snippets,
    )


def _cited_ranks(
    text: str,
    metadata: list[dict[str, Any]],
    references: list[dict[str, Any]],
    hits: tuple[SearchHit, ...],
) -> tuple[int, ...]:
    """Result ranks cited by ``summaryWithMetadata`` references or by ``[n]`` markers in text."""
    by_doc = {h.document_id: h.rank for h in hits}
    ranks: list[int] = []
    for cite in metadata:
        if not isinstance(cite, dict):
            continue
        for source in cite.get("sources", []) or []:
            idx = int(source.get("referenceIndex", -1) or 0) if isinstance(source, dict) else -1
            ref = references[idx] if 0 <= idx < len(references) else {}
            doc_id = str(ref.get("document", "")).rsplit("/", 1)[-1]
            if doc_id in by_doc:
                ranks.append(by_doc[doc_id])
    if not ranks:
        for group in _MARKER_RE.findall(text):
            ranks.extend(int(n) for n in group.split(",") if 1 <= int(n) <= len(hits))
    return tuple(dict.fromkeys(ranks))


def _reference(ref: Any, by_doc: dict[str, SearchHit]) -> dict[str, Any]:
    """Summary reference stripped of the full resource path (which embeds project number)."""
    ref = ref if isinstance(ref, dict) else {}
    doc_id = str(ref.get("document", "")).rsplit("/", 1)[-1]
    title = _UPLOAD_FILE_PREFIX_RE.sub("", str(ref.get("title", "")))
    out: dict[str, Any] = {"title": title, "document_id": doc_id, "uri": str(ref.get("uri", ""))}
    matched = by_doc.get(doc_id)
    if matched is not None and matched.solicitation_id.startswith("upl_"):
        out["doc_name"] = matched.doc_name
    return out


def parse_summary(raw: Any, hits: tuple[SearchHit, ...]) -> SummaryOutcome:
    """Parse summary text, skipped reasons, and citations; skipped or empty summaries fail loud."""
    if not isinstance(raw, dict):
        raise VaisResponseError("summarySpec was sent but the response has no 'summary' object")
    reasons = tuple(str(r) for r in raw.get("summarySkippedReasons", []) or [])
    text = str(raw.get("summaryText") or "").strip()
    meta = raw.get("summaryWithMetadata") if isinstance(raw.get("summaryWithMetadata"), dict) else {}
    citations = list((meta.get("citationMetadata") or {}).get("citations", []) or [])
    references = list(meta.get("references", []) or [])
    if reasons or not text:
        raise VaisResponseError(
            f"Vertex AI Search summary skipped: summarySkippedReasons={list(reasons)} summaryText={text[:300]!r}"
        )
    by_doc = {h.document_id: h for h in hits}
    return SummaryOutcome(
        text=text[:_MAX_TEXT_CHARS],
        skipped_reasons=reasons,
        safety_attributes=raw.get("safetyAttributes"),
        cited_ranks=_cited_ranks(text, citations, references, hits),
        references=tuple(_reference(r, by_doc) for r in references[:20]),
        citation_metadata=tuple(citations[:50]),
    )


def parse_search_response(doc: Any, *, summary_requested: bool) -> SearchOutcome:
    """Parse ``SearchResponse`` into ``SearchOutcome``; fail loud on 0 results or missing fields."""
    if not isinstance(doc, dict):
        raise VaisResponseError("search response is not a JSON object")
    results = doc.get("results", []) or []
    if not results:
        raise VaisResponseError(f"Vertex AI Search returned 0 results (totalSize={doc.get('totalSize', 0)})")
    hits = tuple(_hit(rank, raw) for rank, raw in enumerate(results[:_MAX_RESULTS], start=1))
    summary = parse_summary(doc.get("summary"), hits) if summary_requested else None
    return SearchOutcome(
        hits=hits,
        total_size=int(doc.get("totalSize", 0) or 0),
        attribution_token=str(doc.get("attributionToken", "")),
        summary=summary,
    )


def segment_chunks(hits: Sequence[SearchHit], *, tier_profile: str = LAYOUT_SOURCE) -> list[DocumentChunk]:
    """Map extractive segments to ``DocumentChunk`` items (hit order, then segment order)."""
    chunks: list[DocumentChunk] = []
    for hit in hits:
        doc_type = "UPLOADED_DOCUMENT" if hit.solicitation_id.startswith("upl_") else "UNKNOWN"
        for idx, seg in enumerate(hit.segments, start=1):
            chunks.append(
                DocumentChunk(
                    chunk_id=f"vais_{hit.document_id[:24]}_p{seg.page_number}_s{idx}",
                    tier_profile=tier_profile,
                    solicitation_id=hit.solicitation_id,
                    doc_name=hit.doc_name,
                    doc_type=doc_type,
                    element_type="extractive_segment",
                    section_id=None,
                    amendment_number=0,
                    effective_date=None,
                    amends_section=None,
                    page_number=seg.page_number,
                    bbox=BoundingBox(page=seg.page_number, x0=0.0, y0=0.0, x1=1.0, y1=1.0),
                    content=seg.content,
                    score=round(seg.relevance_score, 4) if seg.relevance_score is not None else 0.0,
                    layout_source=LAYOUT_SOURCE,
                    bbox_source=BBOX_SOURCE,
                )
            )
    return chunks


def segments_context(chunks: Sequence[DocumentChunk]) -> str:
    """Format extractive segment chunks for external synthesis prompts."""
    return "\n\n".join(f"[{c.doc_name} · p.{c.page_number} · {c.chunk_id}]\n{c.content}" for c in chunks)


def redact_vais_uri(uri: str, *, corpus_bucket: str = "", upload_bucket: str = "") -> str:
    """Replace corpus/upload bucket names with placeholders (longest non-empty token first)."""
    out = str(uri or "")
    pairs = [
        (b.strip(), label)
        for b, label in ((upload_bucket, "${UPLOAD_BUCKET}"), (corpus_bucket, "${GCS_CORPUS_BUCKET}"))
        if isinstance(b, str) and b.strip()
    ]
    for bucket, label in sorted(pairs, key=lambda item: -len(item[0])):
        out = out.replace(bucket, label)
    return out


def hit_payload(hit: SearchHit, bucket: str = "", *, upload_bucket: str = "") -> dict[str, Any]:
    """Build a retrieve-stage payload row with bucket names redacted and no resource names."""
    uri = redact_vais_uri(hit.uri, corpus_bucket=bucket, upload_bucket=upload_bucket)
    return {
        "rank": hit.rank,
        "document_id": hit.document_id,
        "doc_name": hit.doc_name,
        "uri": uri,
        "title": hit.title,
        "solicitation_id": hit.solicitation_id,
        "snippets": list(hit.snippets),
        "extractive_segments": [
            {"content": s.content[:1200], "page_number": s.page_number, "relevance_score": s.relevance_score}
            for s in hit.segments
        ],
    }


def build_search_client(
    config: VertexAISearchConfig,
    *,
    location: str | None = None,
    timeout_seconds: float | None = None,
    registry: ClientRegistry | None = None,
    token_provider: Any | None = None,
) -> DiscoveryEngineClient:
    """Construct a bounded-retry ``DiscoveryEngineClient`` (lazy-imports ``[gcp-rest]`` extra)."""
    if not isinstance(config, VertexAISearchConfig):
        raise TypeError("config must be a VertexAISearchConfig instance")
    client_cls = _import_gcp_rest(
        "DiscoveryEngineClient",
        "rag_composer.clients.vertex_search",
        "DiscoveryEngineClient",
    )
    attempt = float(config.search.timeout_seconds if timeout_seconds is None else timeout_seconds)
    budget = float(min(attempt * 2.0, float(config.query_timeout_seconds)))
    return client_cls(
        project_id=config.project_id,
        location=location or config.search.location,
        token_provider=token_provider,
        registry=registry,
        attempt_timeout_seconds=attempt,
        budget_seconds=budget,
    )


def _validate_balanced_filter_expr(expr: str) -> None:
    """Reject unbalanced parentheses, unclosed double quotes, or control chars in ``filter_expr``."""
    depth = 0
    in_quote = False
    escaped = False
    for ch in expr:
        if ord(ch) < 0x20 or ord(ch) == 0x7F:
            raise ValueError("filter_expr must not contain control characters")
        if in_quote:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_quote = False
            continue
        if ch == '"':
            in_quote = True
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                raise ValueError("filter_expr contains an unmatched closing parenthesis")
    if in_quote:
        raise ValueError("filter_expr contains an unclosed double quote")
    if depth != 0:
        raise ValueError("filter_expr contains an unclosed parenthesis")


class VertexAISearchEngine(BaseRAGEngine):
    """Managed Vertex AI Search engine (extractive segments + managed summary or external LLM)."""

    engine_id: str = "managed_vertex"
    engine_label: str = "Managed Vertex AI Search"
    tier_profile: str = LAYOUT_SOURCE
    stages: tuple[str, ...] = ("query_prep", "retrieve", "synthesize", "evaluate")

    def __init__(
        self,
        config: VertexAISearchConfig,
        *,
        synthesis_model: ModelSpecLike | None = None,
        client: Any | None = None,
        synthesizer: Synthesizer | None = None,
        genai_client: Any | None = None,
        registry: ClientRegistry | None = None,
        token_provider: Any | None = None,
        pricing: PriceRegistry | None = None,
        query_prep: Callable[[str], str] | None = None,
        instruction: str = MODEL_INSTRUCTION,
    ) -> None:
        if not isinstance(config, VertexAISearchConfig):
            raise TypeError("config must be a VertexAISearchConfig instance")
        if pricing is not None and not isinstance(pricing, PriceRegistry):
            raise TypeError("pricing must be a PriceRegistry instance or None")
        if query_prep is not None and not callable(query_prep):
            raise TypeError("query_prep must be callable or None")
        if config.engine_label.strip():
            self.engine_label = config.engine_label.strip()
        super().__init__(config=config)
        self.config: VertexAISearchConfig = config

        if synthesis_model is not None:
            self.synthesis_model: SynthesisModelSpec = _coerce_spec(synthesis_model)
        elif config.use_summary:
            self.synthesis_model = summary_model_spec(location=config.search.location)
        elif synthesizer is not None:
            self.synthesis_model = _coerce_spec(synthesizer.spec)
        else:
            self.synthesis_model = SynthesisModelSpec(
                id=config.default_model,
                provider=PROVIDER_VERTEX_GEMINI,
                location=config.genai_location,
            )

        self._client = client
        self._clients_by_location: dict[str, Any] = {}
        self._client_lock = threading.Lock()
        self._synthesizer = synthesizer
        self._genai_client = genai_client
        self._registry = registry
        self._token_provider = token_provider
        self._pricing = pricing
        self._query_prep_fn = query_prep
        self._instruction = instruction

    @staticmethod
    def _is_summary_mode(spec: ModelSpecLike) -> bool:
        return spec.provider == PROVIDER_VERTEX_AI_SEARCH or spec.id == SUMMARY_MODEL_ID

    @property
    def summary_mode(self) -> bool:
        """True when configured to return Vertex AI Search's built-in generative summary."""
        return self._is_summary_mode(self.synthesis_model)

    def _redact(self, text: str) -> str:
        return _redact_text(
            text,
            project_id=self.config.project_id,
            corpus_bucket=self.config.corpus_bucket,
            upload_bucket=self.config.upload_bucket,
        )

    def _get_client(self, search_cfg: VertexSearchConfig) -> Any:
        if self._client is not None:
            return self._client
        loc = search_cfg.location
        with self._client_lock:
            cached = self._clients_by_location.get(loc)
            if cached is None:
                cached = build_search_client(
                    self.config,
                    location=loc,
                    timeout_seconds=float(search_cfg.timeout_seconds),
                    registry=self._registry,
                    token_provider=self._token_provider,
                )
                self._clients_by_location[loc] = cached
            return cached

    def _resolve_target(self, *, upload_scope: bool) -> tuple[VertexSearchConfig, str, str]:
        if upload_scope:
            if self.config.uploads is None:
                raise RuntimeError("VertexAISearchEngine requires uploads config when upload_scope=True")
            cfg, target = self.config.uploads, "uploads"
        else:
            cfg, target = self.config.search, "search"
        if not cfg.engine_id or not cfg.data_store_id:
            raise RuntimeError(
                f"VertexAISearchEngine requires non-empty {target}.data_store_id and {target}.engine_id"
            )
        serving_path = (
            f"projects/{self.config.project_id}/locations/{cfg.location}/collections/{cfg.collection}"
            f"/engines/{cfg.engine_id}/servingConfigs/{cfg.serving_config}"
        )
        serving_label = f"engines/{cfg.engine_id}/servingConfigs/{cfg.serving_config}"
        return cfg, serving_path, serving_label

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

    def _vais_cost(self, *, summary_mode: bool) -> float:
        fn = self._pricing.vais_query_cost_usd if self._pricing is not None else vais_query_cost_usd
        return fn(searches=1, summary_queries=1 if summary_mode else 0)

    def _total_cost(self, usage: TokenUsage, spec: ModelSpecLike, *, summary_mode: bool) -> float:
        search_cost = self._vais_cost(summary_mode=summary_mode)
        if summary_mode:
            return round(search_cost, 8)
        gen_fn = self._pricing.cost_from_usage if self._pricing is not None else cost_from_usage
        return round(search_cost + gen_fn(usage, spec.id), 8)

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
                "sent_to": "Vertex AI Search search.query",
            }
        return original, prepared

    def _build_filter(
        self,
        *,
        solicitation_filter: str | None,
        caller_access: CallerAccessContext | None,
        extra_filter: str | None,
    ) -> str | None:
        restricted = bool(caller_access and caller_access.is_restricted)
        caller_groups = caller_access.effective_groups if restricted and caller_access is not None else None
        base = build_vais_acl_filter(
            caller_groups,
            workspace_id=solicitation_filter.strip() if solicitation_filter and solicitation_filter.strip() else None,
            allowed_groups=self.config.allowed_acl_groups,
            acl_field=self.config.acl_field,
            workspace_field=self.config.workspace_field,
        )
        if extra_filter is not None:
            if not isinstance(extra_filter, str) or not extra_filter.strip():
                raise ValueError("filter_expr must be a non-empty string when given")
            cleaned_extra = extra_filter.strip()
            _validate_balanced_filter_expr(cleaned_extra)
            return f"({base}) AND ({cleaned_extra})" if base else cleaned_extra
        return base

    def _search_body(
        self,
        prepared: str,
        search_cfg: VertexSearchConfig,
        *,
        summary_mode: bool,
        filter_expr: str | None = None,
    ) -> dict[str, Any]:
        return build_search_body(
            prepared,
            page_size=search_cfg.page_size,
            max_segments=search_cfg.max_segments,
            summary_result_count=(
                min(search_cfg.summary_result_count, search_cfg.page_size) if summary_mode else None
            ),
            summary_model_version=search_cfg.summary_model_version,
            filter_expr=filter_expr,
        )

    def _context_hits(self, outcome: SearchOutcome, search_cfg: VertexSearchConfig) -> tuple[SearchHit, ...]:
        return outcome.hits[: min(search_cfg.summary_result_count, len(outcome.hits))]

    async def _retrieve(
        self,
        prepared: str,
        emitter: StageEmitter,
        *,
        upload_scope: bool,
        solicitation_filter: str | None,
        caller_access: CallerAccessContext | None,
        extra_filter: str | None,
        summary_mode: bool,
    ) -> tuple[SearchOutcome, VertexSearchConfig, dict[str, Any]]:
        search_cfg, serving_path, serving_label = self._resolve_target(upload_scope=upload_scope)
        filter_expr = self._build_filter(
            solicitation_filter=solicitation_filter,
            caller_access=caller_access,
            extra_filter=extra_filter,
        )
        body = self._search_body(prepared, search_cfg, summary_mode=summary_mode, filter_expr=filter_expr)
        client = self._get_client(search_cfg)
        service = SEARCH_SERVICE + (" + summary" if summary_mode else "")
        restricted = bool(caller_access and caller_access.is_restricted)
        async with self.stage(
            emitter,
            "retrieve",
            label="Vertex AI Search (extractive segments)",
            service=service,
            request={"method": "POST", "endpoint": f"{serving_label}:search", "body": body},
        ) as ctx:
            t0 = time.perf_counter()
            try:
                doc, attempts = await self.blocking(client.request, "POST", f"{serving_path}:search", body=body)
            except Exception as exc:
                _reraise_redacted(exc, self._redact)
            api_ms = max(1, int((time.perf_counter() - t0) * 1000))
            if restricted and isinstance(doc, dict) and not doc.get("results"):
                outcome = SearchOutcome(
                    hits=(),
                    total_size=0,
                    attribution_token=str(doc.get("attributionToken") or ""),
                    summary=None,
                )
            else:
                outcome = parse_search_response(doc, summary_requested=summary_mode)
            if upload_scope and solicitation_filter:
                scope_id = solicitation_filter.strip()
                outside = [h.document_id for h in outcome.hits if h.solicitation_id != scope_id]
                if outside:
                    raise VaisResponseError(
                        f"Vertex AI Search returned document(s) outside workspace {scope_id}: {outside[:5]}"
                    )
            ctx.payload = {
                "api_request": body,
                "serving_config": serving_label,
                "location": search_cfg.location,
                "total_size": outcome.total_size,
                "rows_returned": len(outcome.hits),
                "results": [
                    hit_payload(h, self.config.corpus_bucket, upload_bucket=self.config.upload_bucket)
                    for h in outcome.hits
                ],
                "segments_returned": sum(len(h.segments) for h in outcome.hits),
                "attribution_token": outcome.attribution_token,
                "api_ms": api_ms,
                "attempts": attempts,
                "summary_requested": summary_mode,
                "solicitation_filter": solicitation_filter or "none",
                **(
                    {**acl_stage_metadata(self.engine_id, caller_access), "acl_access_denied": len(outcome.hits) == 0}
                    if restricted
                    else {}
                ),
            }
        return outcome, search_cfg, body

    async def _synthesize_summary(
        self,
        outcome: SearchOutcome,
        search_cfg: VertexSearchConfig,
        request_body: dict[str, Any],
        spec: SynthesisModelSpec,
        emitter: StageEmitter,
    ) -> tuple[str, TokenUsage, list[DocumentChunk], str]:
        summary = outcome.summary
        cited_hits = tuple(h for h in outcome.hits if h.rank in set(summary.cited_ranks)) if summary else ()
        async with self.stage(
            emitter,
            "synthesize",
            label="Vertex AI Search summary",
            service=f"Vertex AI Search · summary ({spec.label})",
            request={
                "source": "summarySpec on the retrieve search call (same request, no second call)",
                "summarySpec": request_body.get("contentSearchSpec", {}).get("summarySpec", {}),
            },
        ) as ctx:
            if summary is None:
                raise RuntimeError("summary mode requested but the retrieve call returned no summary")
            cites = segment_chunks(cited_hits) if cited_hits else segment_chunks(self._context_hits(outcome, search_cfg))
            source = "summary_citations" if cited_hits else "summary_input_results (no citation markers returned)"
            refs = [
                {
                    **ref,
                    "uri": redact_vais_uri(
                        ref.get("uri", ""),
                        corpus_bucket=self.config.corpus_bucket,
                        upload_bucket=self.config.upload_bucket,
                    ),
                }
                for ref in summary.references
            ]
            ctx.payload = {
                "model": spec.id,
                "provider": spec.provider,
                "answer": summary.text,
                "generated_in_stage": "retrieve",
                "model_version_requested": search_cfg.summary_model_version,
                "model_version_used": "not returned by the API",
                "summary_skipped_reasons": list(summary.skipped_reasons),
                "safety_attributes": summary.safety_attributes,
                "cited_result_ranks": list(summary.cited_ranks),
                "citation_metadata": list(summary.citation_metadata),
                "references": refs,
                "citation_source": source,
                "prompt_tokens": 0,
                "output_tokens": 0,
            }
        return summary.text, TokenUsage(model=spec.id), cites, source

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
        filter_expr: str | None = None,
    ) -> EngineResult:
        """Execute ``query_prep -> retrieve -> synthesize`` (managed summary or external LLM)."""
        _ = question_id
        cleaned = self.validate_query_inputs(query, solicitation_filter)
        upload_scope = is_upload_scope(solicitation_filter, require_upload=self.config.require_upload_scope)
        spec = (
            _coerce_spec(model_spec)
            if model_spec is not None
            else (_coerce_spec(synthesizer.spec) if synthesizer is not None else self.synthesis_model)
        )
        summary_mode = self._is_summary_mode(spec)

        start = time.perf_counter()
        _, prepared = await self._query_prep(cleaned, emitter)
        outcome, search_cfg, request_body = await self._retrieve(
            prepared,
            emitter,
            upload_scope=upload_scope,
            solicitation_filter=solicitation_filter,
            caller_access=caller_access,
            extra_filter=filter_expr,
            summary_mode=summary_mode,
        )

        if not outcome.hits and caller_access is not None and caller_access.is_restricted:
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
            usage = TokenUsage(model=spec.id)
            return EngineResult(
                engine_id=self.engine_id,
                engine_label=self.engine_label,
                answer=refusal,
                citations=[],
                retrieved_chunks=[],
                agent_steps=[],
                latency_ms=max(1, int((time.perf_counter() - start) * 1000)),
                cost_usd=self._vais_cost(summary_mode=summary_mode),
                stage_log=self.stage_log_of(emitter),
                usage=usage,
                flags=EngineFlags(reranker_used=False, adk_runner_used=False, layout_source=LAYOUT_SOURCE),
            )

        context_hits = self._context_hits(outcome, search_cfg)
        context_chunks = segment_chunks(context_hits)
        if summary_mode:
            answer, usage, cites, _ = await self._synthesize_summary(
                outcome, search_cfg, request_body, spec, emitter
            )
        else:
            inner_synth = self._resolve_synthesizer(spec, synthesizer)
            extra_payload: dict[str, Any] = {
                "context_source": "Vertex AI Search extractive segments",
                "context_segments": len(context_chunks),
                "context_results": len(context_hits),
            }
            if isinstance(inner_synth, GeminiSynthesizer):
                extra_payload["thinking_level"] = inner_synth.thinking_level
            answer, usage = await synthesize_stage(
                self,
                spec,
                _RedactingSynthesizer(inner_synth, self._redact),
                cleaned,
                segments_context(context_chunks),
                len(context_chunks),
                emitter,
                0,
                instruction=self._instruction,
                extra_payload=extra_payload,
            )
            cites = context_chunks

        return EngineResult(
            engine_id=self.engine_id,
            engine_label=self.engine_label,
            answer=answer,
            citations=self.chunks_to_citations(cites, max_citations=min(len(cites), 50)) if cites else [],
            retrieved_chunks=context_chunks,
            agent_steps=[],
            latency_ms=max(1, int((time.perf_counter() - start) * 1000)),
            cost_usd=self._total_cost(usage, spec, summary_mode=summary_mode),
            stage_log=self.stage_log_of(emitter),
            usage=usage,
            flags=EngineFlags(reranker_used=False, adk_runner_used=False, layout_source=LAYOUT_SOURCE),
        )


__all__ = [
    "BBOX_SOURCE",
    "LAYOUT_SOURCE",
    "MODEL_INSTRUCTION",
    "PROVIDER_VERTEX_AI_SEARCH",
    "SEARCH_SERVICE",
    "SUMMARY_MODEL_ID",
    "SearchHit",
    "SearchOutcome",
    "Segment",
    "SummaryOutcome",
    "VAIS_SUMMARY_MODEL_ID",
    "VaisResponseError",
    "VertexAISearchConfig",
    "VertexAISearchEngine",
    "build_search_body",
    "build_search_client",
    "build_vais_acl_filter",
    "hit_payload",
    "is_upload_scope",
    "parse_search_response",
    "parse_summary",
    "redact_vais_uri",
    "segment_chunks",
    "segments_context",
    "solicitation_of",
    "summary_model_spec",
    "workspace_filter_expr",
]
