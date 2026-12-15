"""rag-composer: composable, measured, enterprise-grade RAG primitives and Google Cloud clients.

Top-level imports are resolved lazily via PEP 562 (``__getattr__`` / ``__dir__``) so
``import rag_composer`` imports zero third-party packages and stays fast even when optional
extras such as ``rag-composer[gcp-rest]`` or ``rag-composer[vertex]`` are not installed.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

__version__ = "0.2.0"

_SUBMODULES: frozenset[str] = frozenset(
    {
        "clients",
        "core",
        "engines",
        "evaluation",
        "recording",
        "tools",
    }
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # core — models
    "BoundingBox": ("rag_composer.core", "BoundingBox"),
    "DocumentChunk": ("rag_composer.core", "DocumentChunk"),
    "Citation": ("rag_composer.core", "Citation"),
    "AgentStep": ("rag_composer.core", "AgentStep"),
    "StageRecord": ("rag_composer.core", "StageRecord"),
    "TokenUsage": ("rag_composer.core", "TokenUsage"),
    "EngineFlags": ("rag_composer.core", "EngineFlags"),
    "EngineResult": ("rag_composer.core", "EngineResult"),
    "EvalMetrics": ("rag_composer.core", "EvalMetrics"),
    "EvalOutcome": ("rag_composer.core", "EvalOutcome"),
    # core — telemetry
    "StageEmitter": ("rag_composer.core", "StageEmitter"),
    "BaseStageEmitter": ("rag_composer.core", "BaseStageEmitter"),
    "QueueStageEmitter": ("rag_composer.core", "QueueStageEmitter"),
    "RecordingStageEmitter": ("rag_composer.core", "RecordingStageEmitter"),
    "NullStageEmitter": ("rag_composer.core", "NullStageEmitter"),
    "stage_scope": ("rag_composer.core", "stage_scope"),
    # core — pricing
    "ModelPrice": ("rag_composer.core", "ModelPrice"),
    "PriceRegistry": ("rag_composer.core", "PriceRegistry"),
    "cost_from_usage": ("rag_composer.core", "cost_from_usage"),
    # core — config
    "GcpConfig": ("rag_composer.core", "GcpConfig"),
    "ModelArmorConfig": ("rag_composer.core", "ModelArmorConfig"),
    "RankingConfig": ("rag_composer.core", "RankingConfig"),
    "VertexSearchConfig": ("rag_composer.core", "VertexSearchConfig"),
    "RagEngineConfig": ("rag_composer.core", "RagEngineConfig"),
    "Vvs2Config": ("rag_composer.core", "Vvs2Config"),
    "DocAIConfig": ("rag_composer.core", "DocAIConfig"),
    "JudgeConfig": ("rag_composer.core", "JudgeConfig"),
    # core — ACL
    "AclPolicy": ("rag_composer.core", "AclPolicy"),
    "AclPersona": ("rag_composer.core", "AclPersona"),
    "CallerAccessContext": ("rag_composer.core", "CallerAccessContext"),
    "AclValidationError": ("rag_composer.core", "AclValidationError"),
    "AclEnforcementUnsupportedError": ("rag_composer.core", "AclEnforcementUnsupportedError"),
    # core — pipeline spec
    "PipelineSpec": ("rag_composer.core", "PipelineSpec"),
    "PipelineSpecError": ("rag_composer.core", "PipelineSpecError"),
    "QuerySlots": ("rag_composer.core", "QuerySlots"),
    "IndexProfile": ("rag_composer.core", "IndexProfile"),
    "pipeline_id": ("rag_composer.core", "pipeline_id"),
    "validate_pipeline_spec": ("rag_composer.core", "validate_pipeline_spec"),
    # core — TCO
    "TcoWorkload": ("rag_composer.core", "TcoWorkload"),
    "EnterpriseTcoEstimate": ("rag_composer.core", "EnterpriseTcoEstimate"),
    "estimate_enterprise_tco": ("rag_composer.core", "estimate_enterprise_tco"),
    # tools
    "evaluate_expression": ("rag_composer.tools", "evaluate_expression"),
    "CalculationResult": ("rag_composer.tools", "CalculationResult"),
    "CalculatorError": ("rag_composer.tools", "CalculatorError"),
    "verify_claims": ("rag_composer.tools", "verify_claims"),
    "VerificationReport": ("rag_composer.tools", "VerificationReport"),
    "AgentLedger": ("rag_composer.tools", "AgentLedger"),
    "ToolCallRecord": ("rag_composer.tools", "ToolCallRecord"),
    # recording
    "Redactor": ("rag_composer.recording", "Redactor"),
    "redact_value": ("rag_composer.recording", "redact_value"),
    "assert_redacted": ("rag_composer.recording", "assert_redacted"),
    "Recording": ("rag_composer.recording", "Recording"),
    "RecordingSummary": ("rag_composer.recording", "RecordingSummary"),
    "RecordingStore": ("rag_composer.recording", "RecordingStore"),
    "build_recording": ("rag_composer.recording", "build_recording"),
    "engine_result_to_dict": ("rag_composer.recording", "engine_result_to_dict"),
    "engine_result_from_dict": ("rag_composer.recording", "engine_result_from_dict"),
    # clients ([gcp-rest] extra)
    "TokenProvider": ("rag_composer.clients", "TokenProvider"),
    "ClientRegistry": ("rag_composer.clients", "ClientRegistry"),
    "h2_available": ("rag_composer.clients", "h2_available"),
    "AnthropicVertexClient": ("rag_composer.clients", "AnthropicVertexClient"),
    "ModelArmorClient": ("rag_composer.clients", "ModelArmorClient"),
    "RankingClient": ("rag_composer.clients", "RankingClient"),
    "DiscoveryEngineClient": ("rag_composer.clients", "DiscoveryEngineClient"),
    "VertexRagClient": ("rag_composer.clients", "VertexRagClient"),
    "VectorSearchV2Client": ("rag_composer.clients", "VectorSearchV2Client"),
    "DocumentAILayoutClient": ("rag_composer.clients", "DocumentAILayoutClient"),
    # evaluation
    "battle_score": ("rag_composer.evaluation", "battle_score"),
    "resolve_engine_cost_usd": ("rag_composer.evaluation", "resolve_engine_cost_usd"),
    "Judge": ("rag_composer.evaluation", "Judge"),
    "AsyncJudge": ("rag_composer.evaluation", "AsyncJudge"),
    "JudgeVerdict": ("rag_composer.evaluation", "JudgeVerdict"),
    "ClaudeVertexJudge": ("rag_composer.evaluation", "ClaudeVertexJudge"),
    "GeminiJudge": ("rag_composer.evaluation", "GeminiJudge"),
    "VertexEvalClient": ("rag_composer.evaluation", "VertexEvalClient"),
    "VertexGenAIEvalJudge": ("rag_composer.evaluation", "VertexGenAIEvalJudge"),
    "evaluate_engine_result": ("rag_composer.evaluation", "evaluate_engine_result"),
    "evaluate_engine_result_async": ("rag_composer.evaluation", "evaluate_engine_result_async"),
    "RunSample": ("rag_composer.evaluation", "RunSample"),
    "aggregate_leaderboard": ("rag_composer.evaluation", "aggregate_leaderboard"),
    "leaderboard_from_recordings": ("rag_composer.evaluation", "leaderboard_from_recordings"),
    # engines (zero-dep lazy imports; provider SDKs loaded on live execution)
    "BaseRAGEngine": ("rag_composer.engines", "BaseRAGEngine"),
    "ReplayRAGEngine": ("rag_composer.engines", "ReplayRAGEngine"),
    "ReplayUnavailableError": ("rag_composer.engines", "ReplayUnavailableError"),
    "SynthesisModelSpec": ("rag_composer.engines", "SynthesisModelSpec"),
    "GeminiSynthesizer": ("rag_composer.engines", "GeminiSynthesizer"),
    "AnthropicVertexSynthesizer": ("rag_composer.engines", "AnthropicVertexSynthesizer"),
    "build_synthesizer": ("rag_composer.engines", "build_synthesizer"),
    "BigQueryNaiveConfig": ("rag_composer.engines", "BigQueryNaiveConfig"),
    "BigQueryNaiveEngine": ("rag_composer.engines", "BigQueryNaiveEngine"),
    "BigQueryHybridConfig": ("rag_composer.engines", "BigQueryHybridConfig"),
    "BigQueryHybridEngine": ("rag_composer.engines", "BigQueryHybridEngine"),
    "BigQueryMultimodalConfig": ("rag_composer.engines", "BigQueryMultimodalConfig"),
    "BigQueryMultimodalEngine": ("rag_composer.engines", "BigQueryMultimodalEngine"),
    "BigQueryGraphRagConfig": ("rag_composer.engines", "BigQueryGraphRagConfig"),
    "BigQueryGraphRagEngine": ("rag_composer.engines", "BigQueryGraphRagEngine"),
    "PostgresPoolConfig": ("rag_composer.engines", "PostgresPoolConfig"),
    "RlsConnectionPool": ("rag_composer.engines", "RlsConnectionPool"),
    "CloudSQLPgvectorConfig": ("rag_composer.engines", "CloudSQLPgvectorConfig"),
    "CloudSQLPgvectorEngine": ("rag_composer.engines", "CloudSQLPgvectorEngine"),
    "AlloyDBScannConfig": ("rag_composer.engines", "AlloyDBScannConfig"),
    "AlloyDBScannEngine": ("rag_composer.engines", "AlloyDBScannEngine"),
    "VertexAISearchConfig": ("rag_composer.engines", "VertexAISearchConfig"),
    "VertexAISearchEngine": ("rag_composer.engines", "VertexAISearchEngine"),
    "VertexRagEngineConfig": ("rag_composer.engines", "VertexRagEngineConfig"),
    "VertexRagEngine": ("rag_composer.engines", "VertexRagEngine"),
    "VectorSearchV2EngineConfig": ("rag_composer.engines", "VectorSearchV2EngineConfig"),
    "VectorSearchV2Engine": ("rag_composer.engines", "VectorSearchV2Engine"),
    "ComposableEngineConfig": ("rag_composer.engines", "ComposableEngineConfig"),
    "ComposableRAGEngine": ("rag_composer.engines", "ComposableRAGEngine"),
    "RetrieverRegistry": ("rag_composer.engines", "RetrieverRegistry"),
    "RetrievalResult": ("rag_composer.engines", "RetrievalResult"),
    "ModelArmorGuardrail": ("rag_composer.engines", "ModelArmorGuardrail"),
    "RankingClientReranker": ("rag_composer.engines", "RankingClientReranker"),
    "AgenticConfig": ("rag_composer.engines", "AgenticConfig"),
    "AgentToolDeps": ("rag_composer.engines", "AgentToolDeps"),
    "AgentToolSpec": ("rag_composer.engines", "AgentToolSpec"),
    "AgentToolRegistry": ("rag_composer.engines", "AgentToolRegistry"),
    "AgentRuntime": ("rag_composer.engines", "AgentRuntime"),
    "AgenticRAGEngine": ("rag_composer.engines", "AgenticRAGEngine"),
}

__all__: list[str] = ["__version__", *sorted(_LAZY_EXPORTS)]

if TYPE_CHECKING:
    from rag_composer.clients import (
        AnthropicVertexClient,
        ClientRegistry,
        DiscoveryEngineClient,
        DocumentAILayoutClient,
        ModelArmorClient,
        RankingClient,
        TokenProvider,
        VectorSearchV2Client,
        VertexRagClient,
        h2_available,
    )
    from rag_composer.core import (
        AclEnforcementUnsupportedError,
        AclPersona,
        AclPolicy,
        AclValidationError,
        AgentStep,
        BaseStageEmitter,
        BoundingBox,
        CallerAccessContext,
        Citation,
        DocAIConfig,
        DocumentChunk,
        EngineFlags,
        EngineResult,
        EnterpriseTcoEstimate,
        EvalMetrics,
        EvalOutcome,
        GcpConfig,
        IndexProfile,
        JudgeConfig,
        ModelArmorConfig,
        ModelPrice,
        NullStageEmitter,
        PipelineSpec,
        PipelineSpecError,
        PriceRegistry,
        QuerySlots,
        QueueStageEmitter,
        RagEngineConfig,
        RankingConfig,
        RecordingStageEmitter,
        StageEmitter,
        StageRecord,
        TcoWorkload,
        TokenUsage,
        VertexSearchConfig,
        Vvs2Config,
        cost_from_usage,
        estimate_enterprise_tco,
        pipeline_id,
        stage_scope,
        validate_pipeline_spec,
    )
    from rag_composer.engines import (
        AgentRuntime,
        AgentToolDeps,
        AgentToolRegistry,
        AgentToolSpec,
        AgenticConfig,
        AgenticRAGEngine,
        AlloyDBScannConfig,
        AlloyDBScannEngine,
        AnthropicVertexSynthesizer,
        BaseRAGEngine,
        BigQueryGraphRagConfig,
        BigQueryGraphRagEngine,
        BigQueryHybridConfig,
        BigQueryHybridEngine,
        BigQueryMultimodalConfig,
        BigQueryMultimodalEngine,
        BigQueryNaiveConfig,
        BigQueryNaiveEngine,
        CloudSQLPgvectorConfig,
        CloudSQLPgvectorEngine,
        ComposableEngineConfig,
        ComposableRAGEngine,
        GeminiSynthesizer,
        ModelArmorGuardrail,
        PostgresPoolConfig,
        RankingClientReranker,
        ReplayRAGEngine,
        ReplayUnavailableError,
        RetrievalResult,
        RetrieverRegistry,
        RlsConnectionPool,
        SynthesisModelSpec,
        VectorSearchV2Engine,
        VectorSearchV2EngineConfig,
        VertexAISearchConfig,
        VertexAISearchEngine,
        VertexRagEngine,
        VertexRagEngineConfig,
        build_synthesizer,
    )
    from rag_composer.evaluation import (
        AsyncJudge,
        ClaudeVertexJudge,
        GeminiJudge,
        Judge,
        JudgeVerdict,
        RunSample,
        VertexEvalClient,
        VertexGenAIEvalJudge,
        aggregate_leaderboard,
        battle_score,
        evaluate_engine_result,
        evaluate_engine_result_async,
        leaderboard_from_recordings,
        resolve_engine_cost_usd,
    )
    from rag_composer.recording import (
        Recording,
        RecordingStore,
        RecordingSummary,
        Redactor,
        assert_redacted,
        build_recording,
        engine_result_from_dict,
        engine_result_to_dict,
        redact_value,
    )
    from rag_composer.tools import (
        AgentLedger,
        CalculationResult,
        CalculatorError,
        ToolCallRecord,
        VerificationReport,
        evaluate_expression,
        verify_claims,
    )


def _import_module_with_extra_hint(module_name: str, requested: str) -> Any:
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if (
            module_name.startswith("rag_composer.clients")
            and exc.name in {"httpx", "google", "google.auth"}
            and "rag-composer[gcp-rest]" not in str(exc)
        ):
            raise ModuleNotFoundError(
                f"{requested!r} requires optional dependencies from the 'gcp-rest' extra: "
                "pip install 'rag-composer[gcp-rest]'",
                name=exc.name,
            ) from exc
        raise


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        module_name = f"{__name__}.{name}"
        module = _import_module_with_extra_hint(module_name, module_name)
        globals()[name] = module
        return module
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = _import_module_with_extra_hint(module_name, name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__, *_SUBMODULES})
