"""Immutable data models and schemas for ``rag_composer.core``."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, NamedTuple


class _SerializableMixin:
    """Mixin providing deterministic dictionary serialization methods."""

    def to_dict(self) -> dict[str, Any]:
        """Serialize dataclass instance to a standard Python dictionary."""
        return asdict(self)  # type: ignore[arg-type]

    def model_dump(self) -> dict[str, Any]:
        """Alias for Pydantic v2 compatibility."""
        return self.to_dict()


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


@dataclass(frozen=True)
class BoundingBox(_SerializableMixin):
    """Normalized page bounding box coordinates in [0.0, 1.0]."""

    page: int
    x0: float
    y0: float
    x1: float
    y1: float

    def __post_init__(self) -> None:
        if not _is_strict_int(self.page) or self.page < 1:
            raise ValueError(f"BoundingBox page must be an int >= 1, got {self.page!r}")
        for coord_name in ("x0", "y0", "x1", "y1"):
            if not _is_finite_number(getattr(self, coord_name)):
                raise ValueError(f"BoundingBox.{coord_name} must be a finite number, got {getattr(self, coord_name)!r}")
        if not (0.0 <= float(self.x0) < float(self.x1) <= 1.0):
            raise ValueError(
                f"BoundingBox x coordinates must satisfy 0.0 <= x0 < x1 <= 1.0, got ({self.x0}, {self.x1})"
            )
        if not (0.0 <= float(self.y0) < float(self.y1) <= 1.0):
            raise ValueError(
                f"BoundingBox y coordinates must satisfy 0.0 <= y0 < y1 <= 1.0, got ({self.y0}, {self.y1})"
            )


@dataclass(frozen=True)
class DocumentChunk(_SerializableMixin):
    """Indexed document chunk with provenance, lineage, and normalized bounding-box metadata."""

    chunk_id: str
    tier_profile: str
    solicitation_id: str
    doc_name: str
    doc_type: str
    element_type: str
    section_id: str | None
    amendment_number: int
    effective_date: str | None
    amends_section: str | None
    page_number: int
    bbox: BoundingBox
    content: str
    score: float = 0.0
    layout_source: str = ""
    bbox_source: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.chunk_id, str) or not self.chunk_id.strip():
            raise ValueError("chunk_id must be a non-empty string")
        if not isinstance(self.doc_name, str) or not self.doc_name.strip():
            raise ValueError("doc_name must be a non-empty string")
        if not _is_strict_int(self.page_number) or self.page_number < 1:
            raise ValueError("page_number must be an integer >= 1")
        if not _is_strict_int(self.amendment_number) or self.amendment_number < 0:
            raise ValueError("amendment_number must be an integer >= 0")
        if not isinstance(self.bbox, BoundingBox):
            raise TypeError("bbox must be a BoundingBox instance")
        if not _is_finite_number(self.score):
            raise ValueError(f"score must be a finite number, got {self.score!r}")
        if not isinstance(self.layout_source, str) or not isinstance(self.bbox_source, str):
            raise TypeError("layout_source and bbox_source must be strings")


@dataclass(frozen=True)
class AgentStep(_SerializableMixin):
    """Single tool invocation trace in an agentic retrieval/reasoning workflow."""

    step_number: int
    tool_name: str
    tool_args: dict[str, Any]
    result_summary: str
    latency_ms: int = 0

    def __post_init__(self) -> None:
        if not _is_strict_int(self.step_number) or self.step_number < 1:
            raise ValueError("step_number must be an integer >= 1")
        if not isinstance(self.tool_name, str) or not self.tool_name.strip():
            raise ValueError("tool_name must be a non-empty string")
        if not isinstance(self.tool_args, dict):
            raise TypeError("tool_args must be a dictionary")
        if not _is_strict_int(self.latency_ms) or self.latency_ms < 0:
            raise ValueError("latency_ms must be an integer >= 0")


@dataclass(frozen=True)
class Citation(_SerializableMixin):
    """Verifiable document citation with normalized bounding box."""

    chunk_id: str
    doc_name: str
    solicitation_id: str
    page_number: int
    section_id: str | None
    element_type: str
    bbox: BoundingBox
    excerpt: str
    layout_source: str = ""
    bbox_source: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.chunk_id, str) or not self.chunk_id.strip():
            raise ValueError("Citation chunk_id must be a non-empty string")
        if not isinstance(self.doc_name, str) or not self.doc_name.strip():
            raise ValueError("Citation doc_name must be a non-empty string")
        if not _is_strict_int(self.page_number) or self.page_number < 1:
            raise ValueError("Citation page_number must be an integer >= 1")
        if not isinstance(self.bbox, BoundingBox):
            raise TypeError("Citation bbox must be a BoundingBox instance")
        if not isinstance(self.layout_source, str) or not isinstance(self.bbox_source, str):
            raise TypeError("Citation layout_source and bbox_source must be strings")

    def to_dict(self) -> dict[str, Any]:
        """Serialize; ``layout_source``/``bbox_source`` are emitted only when recorded."""
        out = asdict(self)
        for key in ("layout_source", "bbox_source"):
            if not out[key]:
                out.pop(key)
        return out


@dataclass(frozen=True)
class EvalMetrics(_SerializableMixin):
    """Triad RAG evaluation metrics in [0.0, 1.0]."""

    groundedness: float
    qa_relevance: float
    context_precision: float

    def __post_init__(self) -> None:
        for field_name in ("groundedness", "qa_relevance", "context_precision"):
            raw = getattr(self, field_name)
            if not _is_finite_number(raw):
                raise ValueError(f"{field_name} must be a finite number in [0.0, 1.0], got {raw!r}")
            val = float(raw)
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"{field_name} must be in [0.0, 1.0], got {val}")


class EvalOutcome(NamedTuple):
    """Result of one LLM-judge evaluation: metrics plus measured provenance. Tuple-compatible."""

    metrics: EvalMetrics
    judge_model: str
    reference_answer_used: bool
    duration_ms: int
    judge_provider: str = ""
    judge_location: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    judge_cost_usd: float = 0.0
    rationale: str = ""
    judge_response_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a standard Python dictionary."""
        return {
            "metrics": self.metrics.to_dict(),
            "judge_model": self.judge_model,
            "reference_answer_used": self.reference_answer_used,
            "duration_ms": self.duration_ms,
            "judge_provider": self.judge_provider,
            "judge_location": self.judge_location,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "judge_cost_usd": self.judge_cost_usd,
            "rationale": self.rationale,
            "judge_response_id": self.judge_response_id,
        }


@dataclass(frozen=True)
class TokenUsage(_SerializableMixin):
    """Measured token usage for one engine run, read from provider usage metadata (never estimated)."""

    prompt_tokens: int = 0
    output_tokens: int = 0
    embedding_tokens: int = 0
    thinking_tokens: int = 0
    model: str = ""
    embedding_model: str = ""

    def __post_init__(self) -> None:
        for field_name in ("prompt_tokens", "output_tokens", "embedding_tokens", "thinking_tokens"):
            val = getattr(self, field_name)
            if not _is_strict_int(val) or val < 0:
                raise ValueError(f"{field_name} must be an integer >= 0, got {val!r}")
        if not isinstance(self.model, str) or not isinstance(self.embedding_model, str):
            raise TypeError("model and embedding_model must be strings")


VALID_LAYOUT_SOURCES: tuple[str, ...] = (
    "",
    "pymupdf",
    "pdf_stream_regex",
    "documentai_layout",
    "gemini_vision",
    "documentai_layout+gemini_vision",
    "vertex_ai_search",
    "vertex_ai_rag_engine",
    "cloudsql_pgvector",
    "alloydb_scann",
    "vertex_vector_v2",
    "bigquery_graphrag",
)
_VALID_LAYOUT_SOURCES: tuple[str, ...] = VALID_LAYOUT_SOURCES


@dataclass(frozen=True)
class EngineFlags(_SerializableMixin):
    """Honest capability flags: true only when the named service actually executed."""

    reranker_used: bool = False
    adk_runner_used: bool = False
    layout_source: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.reranker_used, bool) or not isinstance(self.adk_runner_used, bool):
            raise TypeError("reranker_used and adk_runner_used must be booleans")
        if self.layout_source not in VALID_LAYOUT_SOURCES:
            raise ValueError(f"layout_source must be one of {VALID_LAYOUT_SOURCES}, got {self.layout_source!r}")


VALID_STAGE_STATUSES: tuple[str, ...] = ("completed", "failed", "skipped")
_VALID_STAGE_STATUSES: tuple[str, ...] = VALID_STAGE_STATUSES


@dataclass(frozen=True)
class StageRecord(_SerializableMixin):
    """One measured pipeline stage: what ran, where, for how long, with bounded request/payload."""

    stage: str
    label: str
    service: str
    status: str
    started_at: str
    duration_ms: int
    request: dict[str, Any] = field(default_factory=dict)
    payload: dict[str, Any] = field(default_factory=dict)
    error_type: str | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.stage, str) or not self.stage.strip():
            raise ValueError("StageRecord.stage must be a non-empty string")
        if self.status not in VALID_STAGE_STATUSES:
            raise ValueError(f"StageRecord.status must be one of {VALID_STAGE_STATUSES}, got {self.status!r}")
        if not _is_strict_int(self.duration_ms) or self.duration_ms < 0:
            raise ValueError("StageRecord.duration_ms must be an integer >= 0")
        if not isinstance(self.request, dict) or not isinstance(self.payload, dict):
            raise TypeError("StageRecord.request and payload must be dictionaries")


@dataclass(frozen=True)
class EngineResult(_SerializableMixin):
    """Complete execution result for a single RAG engine run (evaluation metrics are stored separately)."""

    engine_id: str
    engine_label: str
    answer: str
    citations: list[Citation]
    retrieved_chunks: list[DocumentChunk]
    agent_steps: list[AgentStep]
    latency_ms: int
    cost_usd: float
    stage_log: tuple[StageRecord, ...] = ()
    usage: TokenUsage = field(default_factory=TokenUsage)
    flags: EngineFlags = field(default_factory=EngineFlags)

    def __post_init__(self) -> None:
        if not isinstance(self.engine_id, str) or not self.engine_id.strip():
            raise ValueError("engine_id must be a non-empty string")
        if not isinstance(self.answer, str):
            raise TypeError("answer must be a string")
        if not _is_strict_int(self.latency_ms) or self.latency_ms < 0:
            raise ValueError("latency_ms must be an integer >= 0")
        if not _is_finite_number(self.cost_usd) or float(self.cost_usd) < 0.0:
            raise ValueError("cost_usd must be a finite number >= 0.0")
        if not isinstance(self.stage_log, tuple) or not all(isinstance(s, StageRecord) for s in self.stage_log):
            raise TypeError("stage_log must be a tuple of StageRecord instances")
        if not isinstance(self.usage, TokenUsage):
            raise TypeError("usage must be a TokenUsage instance")
        if not isinstance(self.flags, EngineFlags):
            raise TypeError("flags must be an EngineFlags instance")


__all__ = [
    "AgentStep",
    "BoundingBox",
    "Citation",
    "DocumentChunk",
    "EngineFlags",
    "EngineResult",
    "EvalMetrics",
    "EvalOutcome",
    "StageRecord",
    "TokenUsage",
    "VALID_LAYOUT_SOURCES",
    "VALID_STAGE_STATUSES",
]
