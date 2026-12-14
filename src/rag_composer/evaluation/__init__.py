"""RAG Triad evaluation, Battle Score, managed/LLM judges, and leaderboard aggregation.

Uses PEP 562 lazy module attribute loading so importing pure-Python submodules such as
``rag_composer.evaluation.scoring`` or ``rag_composer.evaluation.leaderboard`` never triggers
imports of optional third-party libraries (``httpx``, ``google.auth``, ``google.genai``).
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    # scoring
    "DEFAULT_WEIGHTS": ("rag_composer.evaluation.scoring", "DEFAULT_WEIGHTS"),
    "EFFICIENCY_COST_REF_USD": ("rag_composer.evaluation.scoring", "EFFICIENCY_COST_REF_USD"),
    "EFFICIENCY_LATENCY_REF_MS": ("rag_composer.evaluation.scoring", "EFFICIENCY_LATENCY_REF_MS"),
    "SCORE_WEIGHTS": ("rag_composer.evaluation.scoring", "SCORE_WEIGHTS"),
    "ScoreBreakdown": ("rag_composer.evaluation.scoring", "ScoreBreakdown"),
    "ScoringWeights": ("rag_composer.evaluation.scoring", "ScoringWeights"),
    "battle_score": ("rag_composer.evaluation.scoring", "battle_score"),
    "diagnostics": ("rag_composer.evaluation.scoring", "diagnostics"),
    "efficiency_score": ("rag_composer.evaluation.scoring", "efficiency_score"),
    "resolve_engine_cost_usd": ("rag_composer.evaluation.scoring", "resolve_engine_cost_usd"),
    "stage_log_from_dicts": ("rag_composer.evaluation.scoring", "stage_log_from_dicts"),
    # judges
    "ANTHROPIC_VERTEX_VERSION": ("rag_composer.evaluation.judges", "ANTHROPIC_VERTEX_VERSION"),
    "AnthropicVertexJudge": ("rag_composer.evaluation.judges", "AnthropicVertexJudge"),
    "AsyncJudge": ("rag_composer.evaluation.judges", "AsyncJudge"),
    "ClaudeVertexJudge": ("rag_composer.evaluation.judges", "ClaudeVertexJudge"),
    "GeminiJudge": ("rag_composer.evaluation.judges", "GeminiJudge"),
    "JUDGE_KEYS": ("rag_composer.evaluation.judges", "JUDGE_KEYS"),
    "Judge": ("rag_composer.evaluation.judges", "Judge"),
    "JudgeError": ("rag_composer.evaluation.judges", "JudgeError"),
    "JudgeHTTPError": ("rag_composer.evaluation.judges", "JudgeHTTPError"),
    "JudgeResponseError": ("rag_composer.evaluation.judges", "JudgeResponseError"),
    "JudgeResult": ("rag_composer.evaluation.judges", "JudgeResult"),
    "JudgeVerdict": ("rag_composer.evaluation.judges", "JudgeVerdict"),
    "MAX_RATIONALE_CHARS": ("rag_composer.evaluation.judges", "MAX_RATIONALE_CHARS"),
    "METRIC_KEYS": ("rag_composer.evaluation.judges", "METRIC_KEYS"),
    "PROVIDER_ANTHROPIC_VERTEX": ("rag_composer.evaluation.judges", "PROVIDER_ANTHROPIC_VERTEX"),
    "PROVIDER_VERTEX_GEMINI": ("rag_composer.evaluation.judges", "PROVIDER_VERTEX_GEMINI"),
    "PROVIDER_VERTEX_GENAI_EVAL": ("rag_composer.evaluation.judges", "PROVIDER_VERTEX_GENAI_EVAL"),
    "VERTEX_GENAI_EVAL_LABEL": ("rag_composer.evaluation.judges", "VERTEX_GENAI_EVAL_LABEL"),
    "VERTEX_GENAI_EVAL_MODEL_ID": ("rag_composer.evaluation.judges", "VERTEX_GENAI_EVAL_MODEL_ID"),
    "VertexEvalResult": ("rag_composer.evaluation.judges", "VertexEvalResult"),
    "judge_display_name": ("rag_composer.evaluation.judges", "judge_display_name"),
    "judge_service_label": ("rag_composer.evaluation.judges", "judge_service_label"),
    "judge_service_label_for": ("rag_composer.evaluation.judges", "judge_service_label_for"),
    "parse_judge_json": ("rag_composer.evaluation.judges", "parse_judge_json"),
    "parse_judge_verdict": ("rag_composer.evaluation.judges", "parse_judge_verdict"),
    # vertex_eval
    "EVAL_METRIC_NAMES": ("rag_composer.evaluation.vertex_eval", "EVAL_METRIC_NAMES"),
    "VertexEvalClient": ("rag_composer.evaluation.vertex_eval", "VertexEvalClient"),
    "VertexGenAIEvalJudge": ("rag_composer.evaluation.vertex_eval", "VertexGenAIEvalJudge"),
    "build_evaluate_instance_requests": ("rag_composer.evaluation.vertex_eval", "build_evaluate_instance_requests"),
    "evaluate_instances_url": ("rag_composer.evaluation.vertex_eval", "evaluate_instances_url"),
    "normalize_groundedness_score": ("rag_composer.evaluation.vertex_eval", "normalize_groundedness_score"),
    "normalize_likert_score": ("rag_composer.evaluation.vertex_eval", "normalize_likert_score"),
    "parse_case_from_judge_prompts": ("rag_composer.evaluation.vertex_eval", "parse_case_from_judge_prompts"),
    "redact_eval_error": ("rag_composer.evaluation.vertex_eval", "redact_eval_error"),
    # evaluator
    "build_judge_system_prompt": ("rag_composer.evaluation.evaluator", "build_judge_system_prompt"),
    "build_judge_user_prompt": ("rag_composer.evaluation.evaluator", "build_judge_user_prompt"),
    "evaluate_engine_result": ("rag_composer.evaluation.evaluator", "evaluate_engine_result"),
    "evaluate_engine_result_async": ("rag_composer.evaluation.evaluator", "evaluate_engine_result_async"),
    # leaderboard
    "LeaderboardFilters": ("rag_composer.evaluation.leaderboard", "LeaderboardFilters"),
    "MAX_GIT_SHAS": ("rag_composer.evaluation.leaderboard", "MAX_GIT_SHAS"),
    "MAX_SAMPLES": ("rag_composer.evaluation.leaderboard", "MAX_SAMPLES"),
    "RECORDINGS_UPLOADS_NOTE": ("rag_composer.evaluation.leaderboard", "RECORDINGS_UPLOADS_NOTE"),
    "RunSample": ("rag_composer.evaluation.leaderboard", "RunSample"),
    "SCOPES": ("rag_composer.evaluation.leaderboard", "SCOPES"),
    "SOURCES": ("rag_composer.evaluation.leaderboard", "SOURCES"),
    "UNKNOWN_MODEL": ("rag_composer.evaluation.leaderboard", "UNKNOWN_MODEL"),
    "UNKNOWN_PAIR_NOTE": ("rag_composer.evaluation.leaderboard", "UNKNOWN_PAIR_NOTE"),
    "aggregate_leaderboard": ("rag_composer.evaluation.leaderboard", "aggregate_leaderboard"),
    "leaderboard_from_recordings": ("rag_composer.evaluation.leaderboard", "leaderboard_from_recordings"),
    "parse_filters": ("rag_composer.evaluation.leaderboard", "parse_filters"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = importlib.import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
