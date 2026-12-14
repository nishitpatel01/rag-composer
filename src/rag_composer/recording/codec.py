"""Bounded JSON codec for ``EngineResult``, ``StageRecord``, and ``EvalOutcome`` round-trips."""

from __future__ import annotations

from typing import Any

from rag_composer.core.models import (
    AgentStep,
    BoundingBox,
    Citation,
    DocumentChunk,
    EngineFlags,
    EngineResult,
    EvalMetrics,
    EvalOutcome,
    StageRecord,
    TokenUsage,
)

_MAX_LIST_ITEMS = 100


class RecordingCodecError(ValueError):
    """Raised when a recording document does not deserialize into valid domain models."""


def _require_dict(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise RecordingCodecError(f"{name} must be a JSON object, got {type(value).__name__}")
    return value


def _require_list(value: Any, name: str) -> list[Any]:
    if not isinstance(value, (list, tuple)):
        raise RecordingCodecError(f"{name} must be a JSON array, got {type(value).__name__}")
    return list(value)[:_MAX_LIST_ITEMS]


def _require_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise RecordingCodecError(f"{name} must be an integer, got bool")
    return int(value)


def _require_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise RecordingCodecError(f"{name} must be a number, got bool")
    return float(value)


def _bbox_from_dict(raw: Any) -> BoundingBox:
    d = _require_dict(raw, "bbox")
    return BoundingBox(
        page=_require_int(d["page"], "bbox.page"),
        x0=_require_float(d["x0"], "bbox.x0"),
        y0=_require_float(d["y0"], "bbox.y0"),
        x1=_require_float(d["x1"], "bbox.x1"),
        y1=_require_float(d["y1"], "bbox.y1"),
    )


def _chunk_from_dict(raw: Any) -> DocumentChunk:
    d = _require_dict(raw, "retrieved_chunks[]")
    return DocumentChunk(
        chunk_id=str(d["chunk_id"]),
        tier_profile=str(d["tier_profile"]),
        solicitation_id=str(d["solicitation_id"]),
        doc_name=str(d["doc_name"]),
        doc_type=str(d["doc_type"]),
        element_type=str(d["element_type"]),
        section_id=str(d["section_id"]) if d.get("section_id") else None,
        amendment_number=_require_int(d.get("amendment_number", 0), "amendment_number"),
        effective_date=str(d["effective_date"]) if d.get("effective_date") else None,
        amends_section=str(d["amends_section"]) if d.get("amends_section") else None,
        page_number=_require_int(d["page_number"], "page_number"),
        bbox=_bbox_from_dict(d["bbox"]),
        content=str(d["content"]),
        score=_require_float(d.get("score", 0.0), "score"),
        layout_source=str(d.get("layout_source") or ""),
        bbox_source=str(d.get("bbox_source") or ""),
    )


def _citation_from_dict(raw: Any) -> Citation:
    d = _require_dict(raw, "citations[]")
    return Citation(
        chunk_id=str(d["chunk_id"]),
        doc_name=str(d["doc_name"]),
        solicitation_id=str(d["solicitation_id"]),
        page_number=_require_int(d["page_number"], "page_number"),
        section_id=str(d["section_id"]) if d.get("section_id") else None,
        element_type=str(d["element_type"]),
        bbox=_bbox_from_dict(d["bbox"]),
        excerpt=str(d.get("excerpt", "")),
        layout_source=str(d.get("layout_source") or ""),
        bbox_source=str(d.get("bbox_source") or ""),
    )


def _agent_step_from_dict(raw: Any) -> AgentStep:
    d = _require_dict(raw, "agent_steps[]")
    raw_args = d.get("tool_args")
    tool_args = {} if raw_args is None else _require_dict(raw_args, "agent_steps[].tool_args")
    return AgentStep(
        step_number=_require_int(d["step_number"], "step_number"),
        tool_name=str(d["tool_name"]),
        tool_args=dict(tool_args),
        result_summary=str(d.get("result_summary", "")),
        latency_ms=_require_int(d.get("latency_ms", 0), "latency_ms"),
    )


def stage_record_from_dict(raw: Any) -> StageRecord:
    """Deserialize one ``StageRecord``."""
    d = _require_dict(raw, "stage_log[]")
    raw_req = d.get("request")
    raw_payload = d.get("payload")
    req = {} if raw_req is None else _require_dict(raw_req, "stage_log[].request")
    payload = {} if raw_payload is None else _require_dict(raw_payload, "stage_log[].payload")
    return StageRecord(
        stage=str(d["stage"]),
        label=str(d.get("label", d["stage"])),
        service=str(d.get("service", "")),
        status=str(d["status"]),
        started_at=str(d.get("started_at", "")),
        duration_ms=_require_int(d.get("duration_ms", 0), "duration_ms"),
        request=dict(req),
        payload=dict(payload),
        error_type=str(d["error_type"]) if d.get("error_type") else None,
        error=str(d["error"]) if d.get("error") else None,
    )


def engine_result_to_dict(result: EngineResult) -> dict[str, Any]:
    """Serialize an ``EngineResult`` into a JSON-ready dictionary."""
    if not isinstance(result, EngineResult):
        raise TypeError("result must be an EngineResult")
    return {
        "engine_id": result.engine_id,
        "engine_label": result.engine_label,
        "answer": result.answer,
        "citations": [c.to_dict() for c in result.citations],
        "retrieved_chunks": [c.to_dict() for c in result.retrieved_chunks],
        "agent_steps": [s.to_dict() for s in result.agent_steps],
        "latency_ms": result.latency_ms,
        "cost_usd": result.cost_usd,
        "stage_log": [s.to_dict() for s in result.stage_log],
        "usage": result.usage.to_dict(),
        "flags": result.flags.to_dict(),
    }


def engine_result_from_dict(raw: Any) -> EngineResult:
    """Deserialize an ``EngineResult`` dictionary; raises ``RecordingCodecError`` on malformed input."""
    d = _require_dict(raw, "result")
    try:
        usage_d = _require_dict(d.get("usage", {}), "usage")
        flags_d = _require_dict(d.get("flags", {}), "flags")
        citations = [_citation_from_dict(c) for c in _require_list(d.get("citations", []), "citations")]
        chunks = [_chunk_from_dict(c) for c in _require_list(d.get("retrieved_chunks", []), "retrieved_chunks")]
        steps = [_agent_step_from_dict(s) for s in _require_list(d.get("agent_steps", []), "agent_steps")]
        stage_log = tuple(
            stage_record_from_dict(s) for s in _require_list(d.get("stage_log", []), "stage_log")
        )
        return EngineResult(
            engine_id=str(d["engine_id"]),
            engine_label=str(d["engine_label"]),
            answer=str(d["answer"]),
            citations=citations,
            retrieved_chunks=chunks,
            agent_steps=steps,
            latency_ms=_require_int(d["latency_ms"], "latency_ms"),
            cost_usd=_require_float(d["cost_usd"], "cost_usd"),
            stage_log=stage_log,
            usage=TokenUsage(**{k: usage_d[k] for k in TokenUsage.__dataclass_fields__ if k in usage_d}),
            flags=EngineFlags(**{k: flags_d[k] for k in EngineFlags.__dataclass_fields__ if k in flags_d}),
        )
    except RecordingCodecError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise RecordingCodecError(f"Malformed EngineResult document: {exc}") from exc


def eval_outcome_from_dict(raw: Any) -> EvalOutcome:
    """Deserialize a recorded ``EvalOutcome``; raises ``RecordingCodecError`` on malformed input."""
    d = _require_dict(raw, "evaluation")
    try:
        m = _require_dict(d["metrics"], "evaluation.metrics")
        return EvalOutcome(
            metrics=EvalMetrics(
                groundedness=_require_float(m["groundedness"], "metrics.groundedness"),
                qa_relevance=_require_float(m["qa_relevance"], "metrics.qa_relevance"),
                context_precision=_require_float(m["context_precision"], "metrics.context_precision"),
            ),
            judge_model=str(d["judge_model"]),
            reference_answer_used=bool(d["reference_answer_used"]),
            duration_ms=_require_int(d["duration_ms"], "duration_ms"),
            judge_provider=str(d.get("judge_provider", "")),
            judge_location=str(d.get("judge_location", "")),
            input_tokens=_require_int(d.get("input_tokens", 0), "input_tokens"),
            output_tokens=_require_int(d.get("output_tokens", 0), "output_tokens"),
            judge_cost_usd=_require_float(d.get("judge_cost_usd", 0.0), "judge_cost_usd"),
            rationale=str(d.get("rationale", "")),
            judge_response_id=str(d.get("judge_response_id", "")),
        )
    except RecordingCodecError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise RecordingCodecError(f"Malformed evaluation document: {exc}") from exc


def eval_outcome_to_dict(outcome: EvalOutcome) -> dict[str, Any]:
    """Serialize an ``EvalOutcome`` for recordings and streaming evaluation frames."""
    if not isinstance(outcome, EvalOutcome):
        raise TypeError("outcome must be an EvalOutcome")
    return {
        "metrics": outcome.metrics.to_dict(),
        "judge_model": outcome.judge_model,
        "reference_answer_used": outcome.reference_answer_used,
        "duration_ms": outcome.duration_ms,
        "judge_provider": outcome.judge_provider,
        "judge_location": outcome.judge_location,
        "input_tokens": outcome.input_tokens,
        "output_tokens": outcome.output_tokens,
        "judge_cost_usd": outcome.judge_cost_usd,
        "rationale": outcome.rationale,
        "judge_response_id": outcome.judge_response_id,
    }


__all__ = [
    "RecordingCodecError",
    "_MAX_LIST_ITEMS",
    "engine_result_from_dict",
    "engine_result_to_dict",
    "eval_outcome_from_dict",
    "eval_outcome_to_dict",
    "stage_record_from_dict",
]
