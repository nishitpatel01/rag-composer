"""Composable, managed, and agentic RAG engines for ``rag_composer``.

All engine modules and symbols are resolved lazily via PEP 562 (``__getattr__`` / ``__dir__``) so
importing ``rag_composer.engines`` loads zero third-party packages. Optional provider SDKs
(``google-genai``, ``google-cloud-bigquery``, ``psycopg``, ``psycopg-pool``, ``google-adk``,
``httpx``, ``google-auth``) are imported only inside live execution paths with actionable install
hints pointing to the corresponding ``rag-composer[...]`` extra.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

_SUBMODULES: frozenset[str] = frozenset(
    {
        "adk",
        "base",
        "bigquery",
        "bigquery_graphrag",
        "bigquery_hybrid",
        "bigquery_multimodal",
        "bigquery_naive",
        "common_stages",
        "composable",
        "embeddings",
        "managed",
        "postgres",
        "postgres_pool",
        "rag_engine",
        "replay",
        "synthesis",
        "vertex_search",
        "vvs2",
    }
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # base
    "BaseRAGEngine": ("rag_composer.engines.base", "BaseRAGEngine"),
    "StageContext": ("rag_composer.engines.base", "StageContext"),
    # embeddings
    "DOCUMENT_PREFIX": ("rag_composer.engines.embeddings", "DOCUMENT_PREFIX"),
    "DOCUMENT_TASK_TYPE": ("rag_composer.engines.embeddings", "DOCUMENT_TASK_TYPE"),
    "QUERY_PREFIX": ("rag_composer.engines.embeddings", "QUERY_PREFIX"),
    "QUERY_TASK_TYPE": ("rag_composer.engines.embeddings", "QUERY_TASK_TYPE"),
    "embed_config": ("rag_composer.engines.embeddings", "embed_config"),
    "format_document_for_embedding": ("rag_composer.engines.embeddings", "format_document_for_embedding"),
    "format_query_for_embedding": ("rag_composer.engines.embeddings", "format_query_for_embedding"),
    "single_vector": ("rag_composer.engines.embeddings", "single_vector"),
    # synthesis
    "AnthropicVertexSynthesizer": ("rag_composer.engines.synthesis", "AnthropicVertexSynthesizer"),
    "AsyncSynthesizer": ("rag_composer.engines.synthesis", "AsyncSynthesizer"),
    "GeminiSynthesizer": ("rag_composer.engines.synthesis", "GeminiSynthesizer"),
    "ModelSpecLike": ("rag_composer.engines.synthesis", "ModelSpecLike"),
    "SYNTHESIS_INSTRUCTION": ("rag_composer.engines.synthesis", "SYNTHESIS_INSTRUCTION"),
    "SynthesisHTTPError": ("rag_composer.engines.synthesis", "SynthesisHTTPError"),
    "SynthesisModelSpec": ("rag_composer.engines.synthesis", "SynthesisModelSpec"),
    "SynthesisOutput": ("rag_composer.engines.synthesis", "SynthesisOutput"),
    "SynthesisPrompt": ("rag_composer.engines.synthesis", "SynthesisPrompt"),
    "Synthesizer": ("rag_composer.engines.synthesis", "Synthesizer"),
    "build_prompt": ("rag_composer.engines.synthesis", "build_prompt"),
    "build_synthesizer": ("rag_composer.engines.synthesis", "build_synthesizer"),
    # common_stages
    "embed_query_stage": ("rag_composer.engines.common_stages", "embed_query_stage"),
    "embedding_token_count": ("rag_composer.engines.common_stages", "embedding_token_count"),
    "format_context_block": ("rag_composer.engines.common_stages", "format_context_block"),
    "synthesize_stage": ("rag_composer.engines.common_stages", "synthesize_stage"),
    # replay
    "ReplayRAGEngine": ("rag_composer.engines.replay", "ReplayRAGEngine"),
    "ReplayUnavailableError": ("rag_composer.engines.replay", "ReplayUnavailableError"),
    "load_recording_or_raise": ("rag_composer.engines.replay", "load_recording_or_raise"),
    "replay_evaluation": ("rag_composer.engines.replay", "replay_evaluation"),
    "replay_events": ("rag_composer.engines.replay", "replay_events"),
    "split_engine_and_eval_events": ("rag_composer.engines.replay", "split_engine_and_eval_events"),
    # bigquery ([bigquery] extra at runtime)
    "BigQueryEngineConfig": ("rag_composer.engines.bigquery", "BigQueryEngineConfig"),
    "BigQueryNaiveConfig": ("rag_composer.engines.bigquery", "BigQueryNaiveConfig"),
    "BigQueryNaiveEngine": ("rag_composer.engines.bigquery", "BigQueryNaiveEngine"),
    "BigQueryHybridConfig": ("rag_composer.engines.bigquery", "BigQueryHybridConfig"),
    "BigQueryHybridEngine": ("rag_composer.engines.bigquery", "BigQueryHybridEngine"),
    "BigQueryMultimodalConfig": ("rag_composer.engines.bigquery", "BigQueryMultimodalConfig"),
    "BigQueryMultimodalEngine": ("rag_composer.engines.bigquery", "BigQueryMultimodalEngine"),
    "BigQueryGraphRagConfig": ("rag_composer.engines.bigquery", "BigQueryGraphRagConfig"),
    "BigQueryGraphRagEngine": ("rag_composer.engines.bigquery", "BigQueryGraphRagEngine"),
    "BigQueryGraphRAGEngine": ("rag_composer.engines.bigquery", "BigQueryGraphRAGEngine"),
    # postgres / alloydb ([pgvector] extra at runtime)
    "PostgresPoolConfig": ("rag_composer.engines.postgres_pool", "PostgresPoolConfig"),
    "RlsConnectionPool": ("rag_composer.engines.postgres_pool", "RlsConnectionPool"),
    "CloudSQLPgvectorConfig": ("rag_composer.engines.postgres", "CloudSQLPgvectorConfig"),
    "CloudSQLPgvectorEngine": ("rag_composer.engines.postgres", "CloudSQLPgvectorEngine"),
    "AlloyDBScannConfig": ("rag_composer.engines.postgres", "AlloyDBScannConfig"),
    "AlloyDBScannEngine": ("rag_composer.engines.postgres", "AlloyDBScannEngine"),
    "build_cloudsql_pgvector_ddl": ("rag_composer.engines.postgres", "build_cloudsql_pgvector_ddl"),
    "build_alloydb_scann_ddl": ("rag_composer.engines.postgres", "build_alloydb_scann_ddl"),
    # managed ([gcp-rest] / [vertex] extra at runtime)
    "VertexAISearchConfig": ("rag_composer.engines.managed", "VertexAISearchConfig"),
    "VertexAISearchEngine": ("rag_composer.engines.managed", "VertexAISearchEngine"),
    "VertexRagEngineConfig": ("rag_composer.engines.managed", "VertexRagEngineConfig"),
    "VertexRagEngine": ("rag_composer.engines.managed", "VertexRagEngine"),
    "VectorSearchV2EngineConfig": ("rag_composer.engines.managed", "VectorSearchV2EngineConfig"),
    "VectorSearchV2Engine": ("rag_composer.engines.managed", "VectorSearchV2Engine"),
    # composable
    "ComposableEngineConfig": ("rag_composer.engines.composable", "ComposableEngineConfig"),
    "ComposableRAGEngine": ("rag_composer.engines.composable", "ComposableRAGEngine"),
    "RetrieverRegistry": ("rag_composer.engines.composable", "RetrieverRegistry"),
    "RetrieverNotFoundError": ("rag_composer.engines.composable", "RetrieverNotFoundError"),
    "RetrievalResult": ("rag_composer.engines.composable", "RetrievalResult"),
    "QueryTransformResult": ("rag_composer.engines.composable", "QueryTransformResult"),
    "RerankResult": ("rag_composer.engines.composable", "RerankResult"),
    "GuardrailVerdict": ("rag_composer.engines.composable", "GuardrailVerdict"),
    "ChunkGuardrailReport": ("rag_composer.engines.composable", "ChunkGuardrailReport"),
    "ModelArmorGuardrail": ("rag_composer.engines.composable", "ModelArmorGuardrail"),
    "RankingClientReranker": ("rag_composer.engines.composable", "RankingClientReranker"),
    "RetrieverFn": ("rag_composer.engines.composable", "RetrieverFn"),
    "AsyncRetriever": ("rag_composer.engines.composable", "AsyncRetriever"),
    "QueryTransformFn": ("rag_composer.engines.composable", "QueryTransformFn"),
    "ContextOrderer": ("rag_composer.engines.composable", "ContextOrderer"),
    "GuardrailBackend": ("rag_composer.engines.composable", "GuardrailBackend"),
    "RerankerBackend": ("rag_composer.engines.composable", "RerankerBackend"),
    "AgenticRunnerFn": ("rag_composer.engines.composable", "AgenticRunnerFn"),
    # adk ([adk] extra at runtime)
    "AgenticConfig": ("rag_composer.engines.adk", "AgenticConfig"),
    "AgentToolDeps": ("rag_composer.engines.adk", "AgentToolDeps"),
    "AgentToolSpec": ("rag_composer.engines.adk", "AgentToolSpec"),
    "AgentToolRegistry": ("rag_composer.engines.adk", "AgentToolRegistry"),
    "AgentRuntime": ("rag_composer.engines.adk", "AgentRuntime"),
    "AgenticRAGEngine": ("rag_composer.engines.adk", "AgenticRAGEngine"),
    "AgentOutcome": ("rag_composer.engines.adk", "AgentOutcome"),
    "AgentLimitError": ("rag_composer.engines.adk", "AgentLimitError"),
    "AgentTimeoutError": ("rag_composer.engines.adk", "AgentTimeoutError"),
    "AgentProtocolError": ("rag_composer.engines.adk", "AgentProtocolError"),
    "ToolArgumentError": ("rag_composer.engines.adk", "ToolArgumentError"),
    "ToolOutput": ("rag_composer.engines.adk", "ToolOutput"),
    "ResolvedCitations": ("rag_composer.engines.adk", "ResolvedCitations"),
    "resolve_citations": ("rag_composer.engines.adk", "resolve_citations"),
}

__all__: list[str] = sorted(_LAZY_EXPORTS)

if TYPE_CHECKING:
    from rag_composer.engines.adk import (
        AgentLimitError,
        AgentOutcome,
        AgentProtocolError,
        AgentRuntime,
        AgentToolDeps,
        AgentToolRegistry,
        AgentToolSpec,
        AgenticConfig,
        AgenticRAGEngine,
        ResolvedCitations,
        ToolArgumentError,
        ToolOutput,
        resolve_citations,
    )
    from rag_composer.engines.base import BaseRAGEngine, StageContext
    from rag_composer.engines.bigquery import (
        BigQueryEngineConfig,
        BigQueryGraphRAGEngine,
        BigQueryGraphRagConfig,
        BigQueryGraphRagEngine,
        BigQueryHybridConfig,
        BigQueryHybridEngine,
        BigQueryMultimodalConfig,
        BigQueryMultimodalEngine,
        BigQueryNaiveConfig,
        BigQueryNaiveEngine,
    )
    from rag_composer.engines.common_stages import (
        embed_query_stage,
        embedding_token_count,
        format_context_block,
        synthesize_stage,
    )
    from rag_composer.engines.composable import (
        AgenticRunnerFn,
        AsyncRetriever,
        ChunkGuardrailReport,
        ComposableEngineConfig,
        ComposableRAGEngine,
        ContextOrderer,
        GuardrailBackend,
        GuardrailVerdict,
        ModelArmorGuardrail,
        QueryTransformFn,
        QueryTransformResult,
        RankingClientReranker,
        RerankResult,
        RerankerBackend,
        RetrievalResult,
        RetrieverFn,
        RetrieverNotFoundError,
        RetrieverRegistry,
    )
    from rag_composer.engines.embeddings import (
        DOCUMENT_PREFIX,
        DOCUMENT_TASK_TYPE,
        QUERY_PREFIX,
        QUERY_TASK_TYPE,
        embed_config,
        format_document_for_embedding,
        format_query_for_embedding,
        single_vector,
    )
    from rag_composer.engines.managed import (
        VectorSearchV2Engine,
        VectorSearchV2EngineConfig,
        VertexAISearchConfig,
        VertexAISearchEngine,
        VertexRagEngine,
        VertexRagEngineConfig,
    )
    from rag_composer.engines.postgres import (
        AlloyDBScannConfig,
        AlloyDBScannEngine,
        CloudSQLPgvectorConfig,
        CloudSQLPgvectorEngine,
        build_alloydb_scann_ddl,
        build_cloudsql_pgvector_ddl,
    )
    from rag_composer.engines.postgres_pool import PostgresPoolConfig, RlsConnectionPool
    from rag_composer.engines.replay import (
        ReplayRAGEngine,
        ReplayUnavailableError,
        load_recording_or_raise,
        replay_evaluation,
        replay_events,
        split_engine_and_eval_events,
    )
    from rag_composer.engines.synthesis import (
        SYNTHESIS_INSTRUCTION,
        AnthropicVertexSynthesizer,
        AsyncSynthesizer,
        GeminiSynthesizer,
        ModelSpecLike,
        SynthesisHTTPError,
        SynthesisModelSpec,
        SynthesisOutput,
        SynthesisPrompt,
        Synthesizer,
        build_prompt,
        build_synthesizer,
    )


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = importlib.import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__, *_SUBMODULES})
