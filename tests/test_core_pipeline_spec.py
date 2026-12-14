"""Unit tests for rag_composer.core.pipeline_spec."""

from __future__ import annotations

import pytest

from rag_composer.core.pipeline_spec import (
    BQ_INDEX_PROFILES,
    MANAGED_INDEX_PROFILES,
    PipelineSpec,
    PipelineSpecError,
    QuerySlots,
    RAG_ENGINE_GROUNDED_MODEL_ID,
    SCANN_INDEX_PROFILES,
    VAIS_SUMMARY_MODEL_ID,
    active_query_stages,
    pipeline_id,
    validate_pipeline_spec,
    validate_slot_id,
)


def test_single_pass_pipeline_spec_id_and_roundtrip() -> None:
    slots = QuerySlots(
        query_transform="acronym",
        retrieval_mode="hybrid_rrf",
        candidate_k=50,
        top_k=5,
        reranker="vertex_ranking_api",
        context_order="score_order",
        reasoning_mode="single_pass",
    )
    spec = PipelineSpec(
        index_profile="hybrid",
        slots=slots,
        synthesis_model="gemini-4-neon",
        judge_model="claude-opus-5-5",
        label="Hybrid BQ + Rerank",
    )
    pid = pipeline_id(spec)
    assert pid == spec.pipeline_id
    assert pid.startswith("pipe_") and len(pid) == 17
    assert spec.backing_level_id == "level2_hybrid"
    assert spec.summary_label() == "Hybrid BQ + Rerank"

    # Round-trip via dict preserves pipeline_id and all fields
    parsed = PipelineSpec.from_dict(spec.to_dict())
    assert parsed == spec
    assert pipeline_id(parsed) == pid

    # Changing guardrail changes pipeline_id
    armored = PipelineSpec(index_profile="hybrid", slots=slots, guardrail="model_armor")
    assert pipeline_id(armored) != pid


def test_generic_agent_tools_and_configurable_allowlist() -> None:
    # Open/generic custom tool identifiers work without any hardcoded domain allow-list
    slots_a = QuerySlots(
        query_transform="acronym_plus_intent",
        retrieval_mode="hybrid_rrf",
        candidate_k=40,
        top_k=8,
        reranker="vertex_ranking_api",
        context_order="authority_amendment_first",
        reasoning_mode="adk_agent",
        agent_tools=("run_dosage_math", "lookup_ehr_corpus", "verify_sources"),
    )
    slots_b = QuerySlots(
        query_transform="acronym_plus_intent",
        retrieval_mode="hybrid_rrf",
        candidate_k=40,
        top_k=8,
        reranker="vertex_ranking_api",
        context_order="authority_amendment_first",
        reasoning_mode="adk_agent",
        agent_tools=("verify_sources", "run_dosage_math", "lookup_ehr_corpus"),
    )
    # Canonical sorted ordering guarantees deterministic pipeline_id regardless of input order
    assert slots_a.agent_tools == ("lookup_ehr_corpus", "run_dosage_math", "verify_sources")
    spec_a = PipelineSpec(index_profile="multimodal", slots=slots_a)
    spec_b = PipelineSpec(index_profile="multimodal", slots=slots_b)
    assert pipeline_id(spec_a) == pipeline_id(spec_b)

    # Explicit domain allow-list enforced via validate_pipeline_spec and from_dict
    allowed = frozenset({"lookup_ehr_corpus", "run_dosage_math", "verify_sources"})
    assert validate_pipeline_spec(spec_a, allowed_agent_tools=allowed) is spec_a

    narrow_allowed = frozenset({"lookup_ehr_corpus", "verify_sources"})
    with pytest.raises(PipelineSpecError, match="Unknown agent tool"):
        validate_pipeline_spec(spec_a, allowed_agent_tools=narrow_allowed)

    with pytest.raises(PipelineSpecError, match="Unknown agent tool"):
        PipelineSpec.from_dict(spec_a.to_dict(), allowed_agent_tools=narrow_allowed)

    # Required tools & profile requirements enforced cleanly
    with pytest.raises(PipelineSpecError, match="requires tool"):
        validate_pipeline_spec(spec_a, required_agent_tools=frozenset({"mandatory_audit_tool"}))

    spec_vvs2_agent = PipelineSpec(
        index_profile="vertex_vector_v2",
        slots=QuerySlots(
            query_transform="none",
            retrieval_mode="hybrid_rrf",
            candidate_k=25,
            top_k=5,
            reranker="none",
            context_order="score_order",
            reasoning_mode="adk_agent",
            agent_tools=("bq_graph_hop", "search_kb"),
        ),
    )
    with pytest.raises(PipelineSpecError, match="requires index_profile"):
        validate_pipeline_spec(
            spec_vvs2_agent,
            tool_profile_requirements={"bq_graph_hop": frozenset(BQ_INDEX_PROFILES)},
        )


def test_cross_slot_and_model_invariants() -> None:
    # Single-pass forbids agent_tools
    with pytest.raises(PipelineSpecError):
        QuerySlots("none", "vector_cosine", 10, 5, "none", "score_order", "single_pass", ("search",))

    # adk_agent requires >= 1 tool, no duplicates, valid identifiers
    with pytest.raises(PipelineSpecError):
        QuerySlots("none", "vector_cosine", 10, 5, "none", "score_order", "adk_agent", ())
    with pytest.raises(PipelineSpecError):
        QuerySlots("none", "vector_cosine", 10, 5, "none", "score_order", "adk_agent", ("t1", "t1"))
    with pytest.raises(PipelineSpecError):
        QuerySlots("none", "vector_cosine", 10, 5, "none", "score_order", "adk_agent", ("bad tool!",))

    # candidate_k >= top_k
    with pytest.raises(PipelineSpecError):
        QuerySlots("none", "vector_cosine", 3, 5, "none", "score_order", "single_pass")

    # Profile <-> retrieval_mode compatibility
    for bq_prof in BQ_INDEX_PROFILES:
        with pytest.raises(PipelineSpecError):
            PipelineSpec(bq_prof, QuerySlots("none", "managed_retrieval", 10, 5, "none", "score_order", "single_pass"))

    for managed_prof in MANAGED_INDEX_PROFILES:
        with pytest.raises(PipelineSpecError):
            PipelineSpec(managed_prof, QuerySlots("none", "vector_cosine", 10, 5, "none", "score_order", "single_pass"))

    for scann_prof in SCANN_INDEX_PROFILES:
        with pytest.raises(PipelineSpecError):
            PipelineSpec(scann_prof, QuerySlots("none", "lexical_bm25", 10, 5, "none", "score_order", "single_pass"))

    # candidate_k profile ceiling (VAIS max is 20)
    with pytest.raises(PipelineSpecError):
        PipelineSpec("vertex_ai_search", QuerySlots("none", "managed_retrieval", 25, 5, "none", "score_order", "single_pass"))

    # Model compatibility invariants
    with pytest.raises(PipelineSpecError, match="must differ"):
        PipelineSpec(
            "naive",
            QuerySlots("none", "vector_cosine", 5, 5, "none", "score_order", "single_pass"),
            synthesis_model="gemini-4-neon",
            judge_model="gemini-4-neon",
        )
    with pytest.raises(PipelineSpecError):
        PipelineSpec(
            "naive",
            QuerySlots("none", "vector_cosine", 5, 5, "none", "score_order", "single_pass"),
            synthesis_model=VAIS_SUMMARY_MODEL_ID,
        )
    with pytest.raises(PipelineSpecError):
        PipelineSpec(
            "vertex_ai_search",
            QuerySlots("none", "managed_retrieval", 10, 5, "vertex_ranking_api", "score_order", "single_pass"),
            synthesis_model=VAIS_SUMMARY_MODEL_ID,
        )
    with pytest.raises(PipelineSpecError):
        PipelineSpec(
            "rag_engine",
            QuerySlots("none", "managed_retrieval", 10, 5, "none", "score_order", "single_pass"),
            synthesis_model=RAG_ENGINE_GROUNDED_MODEL_ID,
            guardrail="model_armor",
        )

    # Guardrail conflict in from_dict
    with pytest.raises(PipelineSpecError, match="Conflicting guardrail"):
        PipelineSpec.from_dict(
            {
                "index_profile": "naive",
                "guardrail": "model_armor",
                "slots": {
                    "query_transform": "none",
                    "retrieval_mode": "vector_cosine",
                    "candidate_k": 5,
                    "top_k": 5,
                    "reranker": "none",
                    "context_order": "score_order",
                    "reasoning_mode": "single_pass",
                    "guardrail": "none",
                },
            }
        )


def test_active_query_stages_and_slot_id() -> None:
    bq_graph = PipelineSpec(
        "bigquery_graphrag",
        QuerySlots("acronym_plus_intent", "hybrid_rrf", 50, 5, "vertex_ranking_api", "authority_amendment_first", "single_pass"),
        guardrail="model_armor",
    )
    assert active_query_stages(bq_graph) == (
        "query_prep",
        "embed_query",
        "retrieve",
        "graph_expand",
        "rerank",
        "guardrail_in",
        "synthesize",
        "guardrail_out",
        "evaluate",
    )

    bq_lexical = PipelineSpec(
        "hybrid",
        QuerySlots("none", "lexical_bm25", 20, 5, "none", "score_order", "single_pass"),
    )
    assert active_query_stages(bq_lexical) == ("query_prep", "retrieve", "synthesize", "evaluate")

    managed = PipelineSpec(
        "vertex_ai_search",
        QuerySlots("acronym", "managed_retrieval", 10, 5, "none", "score_order", "single_pass"),
    )
    assert active_query_stages(managed) == ("query_prep", "retrieve", "synthesize", "evaluate")

    agent_armored = PipelineSpec(
        "alloydb_scann",
        QuerySlots("acronym", "hybrid_rrf", 25, 5, "vertex_ranking_api", "score_order", "adk_agent", ("search_db",)),
        guardrail="model_armor",
    )
    assert active_query_stages(agent_armored) == (
        "query_prep",
        "guardrail_in",
        "agent_turn",
        "synthesize",
        "guardrail_out",
        "evaluate",
    )

    assert validate_slot_id("recipe_A-1") == "recipe_A-1"
    with pytest.raises(PipelineSpecError):
        validate_slot_id("bad slot!")
