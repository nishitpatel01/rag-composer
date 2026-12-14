"""Battle Score and diagnostics derived solely from measured metrics, latency, cost, and stage logs.

Battle Score (0–100) = 40% QA Relevance + 35% Groundedness + 15% Context Precision + 10% Efficiency
(customizable via :class:`ScoringWeights`).

Efficiency is computed from measured engine latency (vs ``EFFICIENCY_LATENCY_REF_MS`` = 60 s) and
operational **Engine Cost** (vs ``EFFICIENCY_COST_REF_USD`` = $0.20), excluding external LLM-judge /
evaluation overhead so expensive autoraters never penalize fast architectures.

Zero third-party dependencies — pure Python stdlib plus ``rag_composer.core`` / ``recording.codec``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from rag_composer.core.models import EngineFlags, EvalMetrics, StageRecord, _SerializableMixin
from rag_composer.recording.codec import stage_record_from_dict

EFFICIENCY_LATENCY_REF_MS: float = 60_000.0
EFFICIENCY_COST_REF_USD: float = 0.20
_LATENCY_REFERENCE_MS: float = EFFICIENCY_LATENCY_REF_MS
_COST_REFERENCE_USD: float = EFFICIENCY_COST_REF_USD
_LOW_METRIC_THRESHOLD: float = 0.6
_MAX_DIAGNOSTICS: int = 8


def _validate_non_negative_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")
    num = float(value)
    if not math.isfinite(num) or num < 0.0:
        raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")
    return num


def _validate_positive_number(value: Any, name: str) -> float:
    num = _validate_non_negative_number(value, name)
    if num <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return num


@dataclass(frozen=True)
class ScoringWeights(_SerializableMixin):
    """Normalized non-negative weights for composite Battle Score calculation (must sum to 1.0)."""

    qa_relevance: float = 0.40
    groundedness: float = 0.35
    context_precision: float = 0.15
    efficiency: float = 0.10

    def __post_init__(self) -> None:
        total = 0.0
        for field_name in ("qa_relevance", "groundedness", "context_precision", "efficiency"):
            total += _validate_non_negative_number(getattr(self, field_name), field_name)
        if not math.isclose(total, 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(f"ScoringWeights must sum to 1.0, got {total:.8f}")


DEFAULT_WEIGHTS: ScoringWeights = ScoringWeights()
SCORE_WEIGHTS: dict[str, float] = DEFAULT_WEIGHTS.to_dict()


def resolve_engine_cost_usd(
    cost_usd: float | None,
    *,
    engine_cost_usd: float | None = None,
    judge_cost_usd: float | None = None,
) -> float | None:
    """Resolve scored operational engine cost, falling back to ``max(0, cost_usd - judge_cost_usd)`` when needed."""
    if engine_cost_usd is not None:
        return round(_validate_non_negative_number(engine_cost_usd, "engine_cost_usd"), 8)
    if cost_usd is None:
        return None
    total = _validate_non_negative_number(cost_usd, "cost_usd")
    if judge_cost_usd is not None:
        judge = _validate_non_negative_number(judge_cost_usd, "judge_cost_usd")
        return round(max(0.0, total - judge), 8)
    return round(total, 8)


@dataclass(frozen=True)
class ScoreBreakdown(_SerializableMixin):
    """Composite Battle Score with its measured components (``cost_usd`` = scored operational engine cost)."""

    battle_score: float
    efficiency: float
    qa_relevance: float
    groundedness: float
    context_precision: float
    latency_ms: int
    cost_usd: float
    engine_cost_usd: float | None = None
    judge_cost_usd: float | None = None

    def to_dict(self) -> dict[str, Any]:
        engine_cost = round(float(self.cost_usd if self.engine_cost_usd is None else self.engine_cost_usd), 8)
        out: dict[str, Any] = {
            "battle_score": self.battle_score,
            "efficiency": self.efficiency,
            "qa_relevance": self.qa_relevance,
            "groundedness": self.groundedness,
            "context_precision": self.context_precision,
            "latency_ms": self.latency_ms,
            "cost_usd": self.cost_usd,
            "engine_cost_usd": engine_cost,
        }
        if self.judge_cost_usd is not None:
            judge_cost = round(float(self.judge_cost_usd), 8)
            out["judge_cost_usd"] = judge_cost
            out["total_cost_usd"] = round(engine_cost + judge_cost, 8)
        return out


def efficiency_score(
    latency_ms: int,
    cost_usd: float,
    *,
    latency_ref_ms: float = EFFICIENCY_LATENCY_REF_MS,
    cost_ref_usd: float = EFFICIENCY_COST_REF_USD,
) -> float:
    """Efficiency in [0, 1]: 1 minus half-weight latency (vs 60 s) minus engine cost share (vs $0.20), clamped."""
    if not isinstance(latency_ms, int) or isinstance(latency_ms, bool) or latency_ms < 0:
        raise ValueError("latency_ms must be an integer >= 0")
    engine_cost = _validate_non_negative_number(cost_usd, "cost_usd")
    lat_ref = _validate_positive_number(latency_ref_ms, "latency_ref_ms")
    cost_ref = _validate_positive_number(cost_ref_usd, "cost_ref_usd")
    penalty = (latency_ms / lat_ref) * 0.5 + min(0.5, (engine_cost / cost_ref) * 0.5)
    return round(max(0.0, min(1.0, 1.0 - penalty)), 3)


def battle_score(
    metrics: EvalMetrics,
    latency_ms: int,
    cost_usd: float,
    *,
    judge_cost_usd: float | None = None,
    weights: ScoringWeights = DEFAULT_WEIGHTS,
    latency_ref_ms: float = EFFICIENCY_LATENCY_REF_MS,
    cost_ref_usd: float = EFFICIENCY_COST_REF_USD,
) -> ScoreBreakdown:
    """Weighted composite of judge metrics and engine-only operational efficiency, scaled to 0–100."""
    if not isinstance(metrics, EvalMetrics):
        raise TypeError("metrics must be an EvalMetrics instance")
    if not isinstance(weights, ScoringWeights):
        raise TypeError("weights must be a ScoringWeights instance")
    engine_cost = _validate_non_negative_number(cost_usd, "cost_usd")
    judge_cost = (
        None if judge_cost_usd is None else _validate_non_negative_number(judge_cost_usd, "judge_cost_usd")
    )
    eff = efficiency_score(latency_ms, engine_cost, latency_ref_ms=latency_ref_ms, cost_ref_usd=cost_ref_usd)
    score = (
        metrics.qa_relevance * weights.qa_relevance
        + metrics.groundedness * weights.groundedness
        + metrics.context_precision * weights.context_precision
        + eff * weights.efficiency
    ) * 100.0
    return ScoreBreakdown(
        battle_score=round(score, 1),
        efficiency=eff,
        qa_relevance=metrics.qa_relevance,
        groundedness=metrics.groundedness,
        context_precision=metrics.context_precision,
        latency_ms=latency_ms,
        cost_usd=engine_cost,
        engine_cost_usd=engine_cost,
        judge_cost_usd=judge_cost,
    )


def _flag_diagnostics(flags: EngineFlags) -> list[str]:
    lines = [
        "Reranker ran (Discovery Engine Ranking API)." if flags.reranker_used else "No reranking stage ran.",
        "Google ADK runner produced the tool trace." if flags.adk_runner_used else "No ADK runner turn was executed.",
    ]
    if flags.layout_source:
        lines.append(f"Chunks were parsed with layout_source='{flags.layout_source}'.")
    return lines


def _stage_diagnostics(stage_log: tuple[StageRecord, ...]) -> list[str]:
    lines: list[str] = []
    failed = [s for s in stage_log if s.status == "failed"]
    skipped = [s for s in stage_log if s.status == "skipped"]
    completed = [s for s in stage_log if s.status == "completed"]
    if failed:
        lines.append("Failed stages: " + ", ".join(f"{s.stage} ({s.error_type})" for s in failed[:4]) + ".")
    if skipped:
        lines.append("Skipped stages: " + ", ".join(s.stage for s in skipped[:6]) + ".")
    if completed:
        slowest = max(completed, key=lambda s: s.duration_ms)
        total = sum(s.duration_ms for s in completed)
        share = round(100.0 * slowest.duration_ms / total) if total > 0 else 0
        lines.append(f"Slowest stage: {slowest.stage} at {slowest.duration_ms} ms ({share}% of {total} ms measured).")
    return lines


def _metric_diagnostics(metrics: EvalMetrics) -> list[str]:
    lines: list[str] = []
    for name in ("groundedness", "qa_relevance", "context_precision"):
        value = getattr(metrics, name)
        if value < _LOW_METRIC_THRESHOLD:
            lines.append(f"Low {name}: judge scored {value:.2f} (< {_LOW_METRIC_THRESHOLD:.1f}).")
    return lines


def diagnostics(flags: EngineFlags, stage_log: tuple[StageRecord, ...], metrics: EvalMetrics) -> tuple[str, ...]:
    """Diagnostic sentences generated from measured inputs only (bounded)."""
    if not isinstance(flags, EngineFlags) or not isinstance(metrics, EvalMetrics):
        raise TypeError("flags must be EngineFlags and metrics must be EvalMetrics")
    if not isinstance(stage_log, tuple):
        raise TypeError("stage_log must be a tuple of StageRecord")
    lines = [*_flag_diagnostics(flags), *_stage_diagnostics(stage_log), *_metric_diagnostics(metrics)]
    return tuple(lines[:_MAX_DIAGNOSTICS])


def stage_log_from_dicts(raw: list[dict[str, Any]]) -> tuple[StageRecord, ...]:
    """Deserialize serialized stage logs (e.g. query_runs rows or recordings) with strict bounds."""
    return tuple(stage_record_from_dict(item) for item in list(raw)[:100])


__all__ = [
    "DEFAULT_WEIGHTS",
    "EFFICIENCY_COST_REF_USD",
    "EFFICIENCY_LATENCY_REF_MS",
    "SCORE_WEIGHTS",
    "ScoreBreakdown",
    "ScoringWeights",
    "battle_score",
    "diagnostics",
    "efficiency_score",
    "resolve_engine_cost_usd",
    "stage_log_from_dicts",
]
