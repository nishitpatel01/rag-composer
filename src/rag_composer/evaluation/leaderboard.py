"""Leaderboard aggregation shared across recording stores and live run logs.

All sources reduce to ``RunSample`` values and flow through one deterministic aggregator producing:
``{source, generated_at, filters, notes, stats, groups: [{synthesis_model, judge_model, pair_known, note, rows}]}``.

Design invariants:
* Zero third-party dependencies — pure Python stdlib plus ``rag_composer.core`` / ``recording`` / ``scoring``.
* Rows are grouped per ``(synthesis_model, judge_model)`` pair and never averaged across judges.
* Each run's Battle Score uses operational **Engine Cost** (``engine_cost_usd``, falling back to
  ``max(0, cost_usd - judge_cost_usd)``) so expensive autoraters never distort engine efficiency,
  while ``avg_engine_cost_usd``, ``avg_judge_cost_usd``, and ``avg_cost_usd`` are all reported.
* ``leaderboard_from_recordings`` consumes ``RecordingStore.list_recording_summaries(...)`` for
  low-memory cached aggregation with byte-for-byte parity against full ``Recording`` reads and
  never aggregates synthetic development fixtures.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Iterable, Mapping

from rag_composer.core.models import EvalMetrics
from rag_composer.core.telemetry import utc_now_iso
from rag_composer.evaluation.scoring import (
    DEFAULT_WEIGHTS,
    ScoringWeights,
    battle_score,
    resolve_engine_cost_usd,
)
from rag_composer.recording.codec import eval_outcome_from_dict
from rag_composer.recording.store import RecordingInvalid, RecordingStore, RecordingSummary

SOURCES: tuple[str, ...] = ("recordings", "query_runs")
SCOPES: tuple[str, ...] = ("golden", "uploads")
UNKNOWN_MODEL: str = "unknown"
UNKNOWN_PAIR_NOTE: str = (
    "These runs have no recorded synthesis/judge model (written before the columns existed); "
    "they are kept apart because scores from different judges are not comparable."
)
RECORDINGS_UPLOADS_NOTE: str = (
    "Recordings capture the fixed golden benchmark corpus only; switch source to Live runs to view upload runs."
)
MAX_GIT_SHAS: int = 20
MAX_SAMPLES: int = 10_000
_ENGINE_RE = re.compile(r"^[a-z0-9_]{1,64}$")
_QUESTION_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,128}$")


@dataclass(frozen=True)
class LeaderboardFilters:
    """Validated exact-match leaderboard filters (safe for parameterized queries)."""

    question_id: str | None = None
    engine: str | None = None
    scope: str = "golden"

    def to_dict(self) -> dict[str, str | None]:
        return {"question_id": self.question_id, "engine": self.engine, "scope": self.scope}


def parse_filters(
    question_id: str | None,
    engine: str | None,
    scope: str | None = None,
) -> LeaderboardFilters:
    """Normalize and validate filter inputs; empty strings become ``None`` (or ``'golden'`` for scope)."""
    qid = (question_id or "").strip() or None
    eng = (engine or "").strip() or None
    scp = (scope or "").strip() or "golden"
    if qid is not None and not _QUESTION_RE.match(qid):
        raise ValueError(f"Invalid question_id {qid[:140]!r}: allowed letters, digits, '_', '-', '.' (max 128)")
    if eng is not None and not _ENGINE_RE.match(eng):
        raise ValueError(f"Invalid engine {eng[:80]!r}: allowed lowercase letters, digits, '_' (max 64)")
    if scp not in SCOPES:
        raise ValueError(f"scope must be one of {', '.join(SCOPES)}, got {scp[:40]!r}")
    return LeaderboardFilters(question_id=qid, engine=eng, scope=scp)


@dataclass(frozen=True)
class RunSample:
    """One measured run from either source; ``metrics is None`` marks a run without judge scores."""

    engine: str
    synthesis_model: str | None
    judge_model: str | None
    question_id: str | None
    run_at: str | None
    git_sha: str | None
    demo_mode: str | None
    latency_ms: int | None
    cost_usd: float | None
    metrics: EvalMetrics | None
    engine_cost_usd: float | None = None
    judge_cost_usd: float | None = None

    @property
    def resolved_engine_cost_usd(self) -> float | None:
        return resolve_engine_cost_usd(
            self.cost_usd,
            engine_cost_usd=self.engine_cost_usd,
            judge_cost_usd=self.judge_cost_usd,
        )

    @property
    def resolved_judge_cost_usd(self) -> float | None:
        if self.judge_cost_usd is not None:
            return round(float(self.judge_cost_usd), 8)
        if self.cost_usd is not None and self.engine_cost_usd is not None:
            return round(max(0.0, float(self.cost_usd) - float(self.engine_cost_usd)), 8)
        return None

    @property
    def resolved_total_cost_usd(self) -> float | None:
        if self.cost_usd is not None:
            return round(float(self.cost_usd), 8)
        if self.engine_cost_usd is not None:
            return round(float(self.engine_cost_usd) + float(self.judge_cost_usd or 0.0), 8)
        return None

    @property
    def scored(self) -> bool:
        return (
            self.metrics is not None
            and self.latency_ms is not None
            and self.resolved_engine_cost_usd is not None
        )


def _pair_of(sample: RunSample) -> tuple[str, str, bool]:
    synthesis, judge = sample.synthesis_model, sample.judge_model
    if synthesis and judge:
        return synthesis, judge, True
    return UNKNOWN_MODEL, UNKNOWN_MODEL, False


def _row_provenance(source: str, samples: list[RunSample], table: str | None) -> dict[str, Any]:
    shas = sorted({s.git_sha for s in samples if s.git_sha})[:MAX_GIT_SHAS]
    if source == "recordings":
        stamps = sorted(s.run_at for s in samples if s.run_at)
        recorded_at = {"first": stamps[0], "last": stamps[-1]} if stamps else None
        return {"kind": "recording", "files": len(samples), "recorded_at": recorded_at, "git_shas": shas}
    modes: dict[str, int] = {}
    for s in samples:
        key = s.demo_mode or "unknown"
        modes[key] = modes.get(key, 0) + 1
    return {"kind": "query_runs", "table": table, "demo_modes": dict(sorted(modes.items())), "git_shas": shas}


def _avg(values: list[float], digits: int) -> float | None:
    return round(sum(values) / len(values), digits) if values else None


def _aggregate_row(
    engine: str,
    samples: list[RunSample],
    *,
    source: str,
    label: str,
    table: str | None,
    weights: ScoringWeights,
) -> dict[str, Any]:
    scores = []
    engine_costs: list[float] = []
    judge_costs: list[float] = []
    total_costs: list[float] = []
    questions: set[str] = set()
    for s in samples:
        if s.metrics is None or s.latency_ms is None:
            continue
        eng_cost = s.resolved_engine_cost_usd
        if eng_cost is None:
            continue
        jud_cost = s.resolved_judge_cost_usd
        tot_cost = s.resolved_total_cost_usd
        scores.append(
            battle_score(
                s.metrics,
                int(s.latency_ms),
                float(eng_cost),
                judge_cost_usd=jud_cost,
                weights=weights,
            )
        )
        engine_costs.append(float(eng_cost))
        if jud_cost is not None:
            judge_costs.append(float(jud_cost))
        if tot_cost is not None:
            total_costs.append(float(tot_cost))
        if s.question_id:
            questions.add(s.question_id)
    stamps = sorted(s.run_at for s in samples if s.run_at)
    return {
        "engine": engine,
        "level_label": label,
        "runs": len(scores),
        "avg_battle_score": _avg([b.battle_score for b in scores], 1),
        "avg_efficiency": _avg([b.efficiency for b in scores], 3),
        "avg_groundedness": _avg([b.groundedness for b in scores], 3),
        "avg_qa_relevance": _avg([b.qa_relevance for b in scores], 3),
        "avg_context_precision": _avg([b.context_precision for b in scores], 3),
        "avg_latency_ms": _avg([float(b.latency_ms) for b in scores], 1),
        "avg_engine_cost_usd": _avg(engine_costs, 6),
        "avg_judge_cost_usd": _avg(judge_costs, 6),
        "avg_cost_usd": _avg(total_costs, 6),
        "questions_covered": len(questions),
        "failures": len(samples) - len(scores),
        "first_run_at": stamps[0] if stamps else None,
        "last_run_at": stamps[-1] if stamps else None,
        "provenance": _row_provenance(source, samples, table),
    }


def _row_sort_key(row: dict[str, Any]) -> tuple[bool, float, str]:
    score = row["avg_battle_score"]
    return (score is None, -(score or 0.0), row["engine"])


def aggregate_leaderboard(
    samples: Iterable[RunSample],
    *,
    source: str,
    filters: LeaderboardFilters | None = None,
    level_labels: Mapping[str, str] | None = None,
    table: str | None = None,
    notes: Iterable[str] = (),
    stats: Mapping[str, Any] | None = None,
    weights: ScoringWeights = DEFAULT_WEIGHTS,
) -> dict[str, Any]:
    """Group by ``(synthesis, judge)`` then engine; rows sorted by avg Battle Score desc (unscored last)."""
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}")
    if not isinstance(weights, ScoringWeights):
        raise TypeError("weights must be a ScoringWeights instance")
    flt = filters or LeaderboardFilters()
    labels = level_labels or {}
    buckets: dict[tuple[str, str, bool], dict[str, list[RunSample]]] = {}
    for idx, sample in enumerate(samples):
        if idx >= MAX_SAMPLES:
            raise ValueError(f"leaderboard refuses more than {MAX_SAMPLES} runs in one aggregation")
        buckets.setdefault(_pair_of(sample), {}).setdefault(sample.engine, []).append(sample)
    groups = []
    for synthesis, judge, known in sorted(buckets, key=lambda k: (not k[2], k[0], k[1])):
        rows = [
            _aggregate_row(
                engine,
                runs,
                source=source,
                label=labels.get(engine, engine),
                table=table,
                weights=weights,
            )
            for engine, runs in buckets[(synthesis, judge, known)].items()
        ]
        rows.sort(key=_row_sort_key)
        groups.append(
            {
                "synthesis_model": synthesis,
                "judge_model": judge,
                "pair_known": known,
                "note": None if known else UNKNOWN_PAIR_NOTE,
                "rows": rows,
            }
        )
    return {
        "source": source,
        "generated_at": utc_now_iso(),
        "filters": flt.to_dict(),
        "notes": list(notes),
        "stats": dict(stats or {}),
        "groups": groups,
    }


def _recording_sample(rec: Any) -> RunSample:
    try:
        synthesis, judge = rec.pair
    except RecordingInvalid:
        synthesis, judge = None, None
    metrics, latency, total_cost, engine_cost, judge_cost = None, None, None, None, None
    if isinstance(rec, RecordingSummary):
        if rec.has_evaluation:
            if rec._malformed_evaluation is not None:
                outcome = eval_outcome_from_dict(rec._malformed_evaluation)
                metrics = outcome.metrics
                judge_cost = round(float(outcome.judge_cost_usd), 8)
            else:
                metrics = EvalMetrics(
                    groundedness=float(rec.groundedness),  # type: ignore[arg-type]
                    qa_relevance=float(rec.qa_relevance),  # type: ignore[arg-type]
                    context_precision=float(rec.context_precision),  # type: ignore[arg-type]
                )
                judge_cost = round(float(rec.judge_cost_usd or 0.0), 8)
            latency = 0 if rec.latency_ms is None else rec.latency_ms
            if rec.engine_cost_usd is not None:
                engine_cost = rec.engine_cost_usd
                total_cost = round(engine_cost + judge_cost, 8)
        return RunSample(
            engine=rec.engine,
            synthesis_model=synthesis,
            judge_model=judge,
            question_id=rec.question_id,
            run_at=rec.recorded_at,
            git_sha=rec.git_sha,
            demo_mode=rec.demo_mode,
            latency_ms=latency,
            cost_usd=total_cost,
            metrics=metrics,
            engine_cost_usd=engine_cost,
            judge_cost_usd=judge_cost,
        )
    if rec.evaluation is not None:
        outcome = eval_outcome_from_dict(rec.evaluation)
        metrics = outcome.metrics
        latency = int(rec.result.get("latency_ms", 0))
        raw_engine_cost = rec.result.get("cost_usd")
        judge_cost = round(float(outcome.judge_cost_usd), 8)
        if raw_engine_cost is not None:
            engine_cost = round(float(raw_engine_cost), 8)
            total_cost = round(engine_cost + judge_cost, 8)
    return RunSample(
        engine=rec.engine,
        synthesis_model=synthesis,
        judge_model=judge,
        question_id=rec.question_id,
        run_at=rec.header.get("recorded_at"),
        git_sha=rec.header.get("git_sha"),
        demo_mode=rec.header.get("demo_mode"),
        latency_ms=latency,
        cost_usd=total_cost,
        metrics=metrics,
        engine_cost_usd=engine_cost,
        judge_cost_usd=judge_cost,
    )


def leaderboard_from_recordings(
    store: RecordingStore,
    filters: LeaderboardFilters | None = None,
    level_labels: Mapping[str, str] | None = None,
    *,
    weights: ScoringWeights = DEFAULT_WEIGHTS,
) -> dict[str, Any]:
    """Aggregate recorded live runs via lightweight cached summaries; dev fixtures are never aggregated."""
    if not isinstance(store, RecordingStore):
        raise TypeError("store must be a RecordingStore")
    flt = filters or LeaderboardFilters()
    if flt.scope == "uploads":
        stats = {"rows_read": 0, "rows_matching": 0, "max_rows": None, "bytes_processed": None}
        return aggregate_leaderboard(
            [],
            source="recordings",
            filters=flt,
            level_labels=level_labels or {},
            notes=[RECORDINGS_UPLOADS_NOTE],
            stats=stats,
            weights=weights,
        )
    samples = []
    for rec in store.list_recording_summaries(include_dev=store.allow_dev_fixtures):
        if rec.is_dev_fixture:
            continue
        if (flt.engine and rec.engine != flt.engine) or (flt.question_id and rec.question_id != flt.question_id):
            continue
        samples.append(_recording_sample(rec))
    stats = {"rows_read": len(samples), "rows_matching": len(samples), "max_rows": None, "bytes_processed": None}
    notes = ["Recordings are captured live runs; synthetic dev fixtures are never aggregated."]
    return aggregate_leaderboard(
        samples,
        source="recordings",
        filters=flt,
        level_labels=level_labels or {},
        notes=notes,
        stats=stats,
        weights=weights,
    )


__all__ = [
    "LeaderboardFilters",
    "MAX_GIT_SHAS",
    "MAX_SAMPLES",
    "RECORDINGS_UPLOADS_NOTE",
    "RunSample",
    "SCOPES",
    "SOURCES",
    "UNKNOWN_MODEL",
    "UNKNOWN_PAIR_NOTE",
    "aggregate_leaderboard",
    "leaderboard_from_recordings",
    "parse_filters",
]
