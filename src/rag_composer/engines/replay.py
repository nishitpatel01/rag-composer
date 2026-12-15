"""Zero-dependency replay engine: streams recorded stage events with original relative timing.

No credentials and no improvised answers. Recorded ``duration_ms`` values are forwarded verbatim via
``emitter.replay_recorded`` (never re-measured).
"""

from __future__ import annotations

import asyncio
import math
from typing import Any, Mapping

from rag_composer.core.acl import (
    ARCHITECTURE_ACL_CAPABILITIES,
    AclEnforcementUnsupportedError,
    ArchitectureAclCapability,
    CallerAccessContext,
    acl_recording_question_id,
)
from rag_composer.core.models import EngineResult, EvalOutcome
from rag_composer.core.telemetry import BaseStageEmitter, StageEmitter
from rag_composer.engines.base import BaseRAGEngine
from rag_composer.recording.codec import engine_result_from_dict, eval_outcome_from_dict
from rag_composer.recording.store import Recording, RecordingError, RecordingNotFound, RecordingStore

_MAX_SINGLE_SLEEP_SECONDS = 30.0
_MAX_TOTAL_SLEEP_SECONDS = 600.0
_EVALUATE_STAGE = "evaluate"
_REPLAYABLE_EVENTS: tuple[str, ...] = ("stage_started", "stage_completed", "stage_failed", "stage_skipped", "agent_turn")


class ReplayUnavailableError(RuntimeError):
    """Raised when replay cannot serve a question (missing, refused, or invalid recording)."""


def load_recording_or_raise(
    store: RecordingStore,
    engine_id: str,
    question_id: str | None,
    *,
    pair: tuple[str, str],
) -> Recording:
    """Load a recording for ``pair``, mapping store failures to ``ReplayUnavailableError``."""
    if not question_id:
        raise ReplayUnavailableError("No recording for this question in replay mode (question_id missing)")
    try:
        return store.load(engine_id, question_id, pair=pair)
    except RecordingNotFound as exc:
        raise ReplayUnavailableError(
            f"No recording for question {question_id} with synthesis={pair[0]}, judge={pair[1]} in replay mode"
        ) from exc
    except (RecordingError, ValueError) as exc:
        raise ReplayUnavailableError(f"Recording unusable in replay mode: {exc}") from exc


async def replay_events(
    events: tuple[dict[str, Any], ...],
    emitter: StageEmitter,
    *,
    replay_speed: float,
) -> None:
    """Forward recorded events through ``emitter.replay_recorded`` honoring ``t_rel_ms / replay_speed``."""
    if not isinstance(emitter, BaseStageEmitter):
        raise TypeError("replay requires a BaseStageEmitter (supports replay_recorded)")
    if not isinstance(replay_speed, (int, float)) or isinstance(replay_speed, bool) or not math.isfinite(float(replay_speed)) or replay_speed <= 0:
        raise ValueError("replay_speed must be > 0")
    prev_t = events[0]["t_rel_ms"] if events else 0
    slept = 0.0
    for event in events:
        if event.get("event") not in _REPLAYABLE_EVENTS:
            continue
        delta_s = max(0, int(event["t_rel_ms"]) - prev_t) / 1000.0 / float(replay_speed)
        prev_t = int(event["t_rel_ms"])
        wait = min(delta_s, _MAX_SINGLE_SLEEP_SECONDS, max(0.0, _MAX_TOTAL_SLEEP_SECONDS - slept))
        if wait > 0:
            await asyncio.sleep(wait)
            slept += wait
        await emitter.replay_recorded(event)


def split_engine_and_eval_events(
    events: tuple[dict[str, Any], ...],
) -> tuple[tuple[dict[str, Any], ...], tuple[dict[str, Any], ...]]:
    """Separate engine-owned stage events from ``evaluate`` stage events."""
    engine_events = tuple(e for e in events if e.get("stage") != _EVALUATE_STAGE)
    eval_events = tuple(e for e in events if e.get("stage") == _EVALUATE_STAGE)
    return engine_events, eval_events


class ReplayRAGEngine(BaseRAGEngine):
    """Plays back a recorded run for a given engine; zero third-party dependencies."""

    def __init__(
        self,
        *,
        engine_id: str,
        engine_label: str,
        stages: tuple[str, ...],
        tier_profile: str = "naive",
        store: RecordingStore,
        pair: tuple[str, str],
        replay_speed: float = 1.0,
        acl_capabilities: Mapping[str, ArchitectureAclCapability] = ARCHITECTURE_ACL_CAPABILITIES,
        config: Any | None = None,
    ) -> None:
        if not isinstance(engine_id, str) or not engine_id.strip():
            raise ValueError("engine_id must be a non-empty string")
        if not isinstance(store, RecordingStore):
            raise TypeError("store must be a RecordingStore instance")
        if not isinstance(pair, tuple) or len(pair) != 2 or not all(isinstance(p, str) and p.strip() for p in pair):
            raise ValueError("pair must be a (synthesis_model, judge_model) tuple of non-empty strings")
        if not isinstance(replay_speed, (int, float)) or isinstance(replay_speed, bool) or not math.isfinite(float(replay_speed)) or replay_speed <= 0:
            raise ValueError("replay_speed must be > 0")
        self.engine_id = engine_id
        self.engine_label = engine_label
        self.stages = tuple(stages)
        self.tier_profile = tier_profile
        super().__init__(config=config)
        self.store = store
        self.pair = pair
        self.replay_speed = float(replay_speed)
        self._acl_capabilities = acl_capabilities

    async def run_query(
        self,
        query: str,
        *,
        question_id: str | None,
        solicitation_filter: str | None,
        emitter: StageEmitter,
        caller_access: CallerAccessContext | None = None,
    ) -> EngineResult:
        """Replay engine-owned stage events and return the recorded ``EngineResult``."""
        self.validate_query_inputs(query, solicitation_filter)
        cap = self._acl_capabilities.get(self.engine_id)
        if caller_access is not None and caller_access.is_restricted and cap is not None and not cap.supports_chunk_acl:
            raise AclEnforcementUnsupportedError(
                f"{self.engine_label} ({self.engine_id}) enforces IAM at the RagCorpus boundary only — "
                f"{cap.honest_note}"
            )
        lookup_qid = acl_recording_question_id(question_id, caller_access) if question_id else None
        recording = load_recording_or_raise(self.store, self.engine_id, lookup_qid, pair=self.pair)
        engine_events, _ = split_engine_and_eval_events(recording.events)
        await replay_events(engine_events, emitter, replay_speed=self.replay_speed)
        try:
            recorded = engine_result_from_dict(recording.result)
        except ValueError as exc:
            raise ReplayUnavailableError(f"Recorded result is malformed: {exc}") from exc
        return EngineResult(
            engine_id=recorded.engine_id,
            engine_label=self.engine_label,
            answer=recorded.answer,
            citations=recorded.citations,
            retrieved_chunks=recorded.retrieved_chunks,
            agent_steps=recorded.agent_steps,
            latency_ms=recorded.latency_ms,
            cost_usd=recorded.cost_usd,
            stage_log=self.stage_log_of(emitter),
            usage=recorded.usage,
            flags=recorded.flags,
        )


async def replay_evaluation(
    store: RecordingStore,
    *,
    engine_id: str,
    question_id: str | None,
    emitter: StageEmitter,
    replay_speed: float,
    pair: tuple[str, str],
) -> EvalOutcome:
    """Replay recorded ``evaluate`` stage events and return the recorded judge outcome (never re-judged)."""
    recording = load_recording_or_raise(store, engine_id, question_id, pair=pair)
    if recording.evaluation is None:
        raise ReplayUnavailableError("Recording has no evaluation; the live run did not reach the judge")
    _, eval_events = split_engine_and_eval_events(recording.events)
    await replay_events(eval_events, emitter, replay_speed=replay_speed)
    try:
        return eval_outcome_from_dict(recording.evaluation)
    except ValueError as exc:
        raise ReplayUnavailableError(f"Recorded evaluation is malformed: {exc}") from exc


__all__ = [
    "ReplayRAGEngine",
    "ReplayUnavailableError",
    "load_recording_or_raise",
    "replay_evaluation",
    "replay_events",
    "split_engine_and_eval_events",
]
