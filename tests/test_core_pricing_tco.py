"""Unit tests for rag_composer.core.pricing and rag_composer.core.tco."""

from __future__ import annotations

import pytest

from rag_composer.core.models import TokenUsage
from rag_composer.core.pricing import (
    MODEL_ARMOR_FREE_TIER_TOKENS,
    ModelPrice,
    PRICE_TABLE,
    PriceRegistry,
    PricingError,
    cost_from_usage,
    judge_cost_usd,
    model_armor_cost_usd,
    model_armor_pricing_summary,
    model_armor_tokens,
    price_for_model,
    rank_billed_counts,
    rank_cost_usd,
    vais_query_cost_usd,
)
from rag_composer.core.tco import (
    ALLOYDB_BASE_MONTHLY_USD,
    CLOUDSQL_BASE_MONTHLY_USD,
    DEFAULT_WORKLOAD,
    ENTERPRISE_SCENARIO_PRESETS,
    RecordedCohortSnapshot,
    TCO_ARCHITECTURE_IDS,
    TcoValidationError,
    TcoWorkload,
    VVS2_BASE_REPLICA_MONTHLY_USD,
    estimate_enterprise_tco,
    parse_tco_workload,
    pricing_basis_metadata,
)


# --------------------------------------------------------------------------- Pricing


def test_pricing_table_and_measured_cost_helpers() -> None:
    neon = price_for_model("gemini-4-neon")
    assert neon.input_usd_per_1m == 3.00
    assert neon.output_usd_per_1m == 15.00
    assert neon.to_dict()["model"] == "gemini-4-neon"

    usage = TokenUsage(
        prompt_tokens=100_000,
        output_tokens=20_000,
        thinking_tokens=10_000,
        embedding_tokens=50_000,
        model="gemini-4-neon",
        embedding_model="gemini-embedding-2",
    )
    # 0.1 * 3.00 + 0.03 * 15.00 + 0.05 * 0.20 = 0.30 + 0.45 + 0.01 = 0.76
    assert cost_from_usage(usage, "gemini-4-neon") == pytest.approx(0.76)
    # Fallback to usage.model when model arg omitted
    assert cost_from_usage(usage) == pytest.approx(0.76)

    assert judge_cost_usd("claude-opus-5-5", input_tokens=50_000, output_tokens=10_000) == pytest.approx(0.4)

    assert rank_billed_counts(1) == 1
    assert rank_billed_counts(100) == 1
    assert rank_billed_counts(101) == 2
    assert rank_billed_counts(132) == 2
    assert rank_cost_usd(2) == pytest.approx(0.002)

    assert vais_query_cost_usd(searches=2, summary_queries=1) == pytest.approx(0.012)
    with pytest.raises(ValueError):
        vais_query_cost_usd(searches=1, summary_queries=2)
    with pytest.raises(ValueError):
        rank_billed_counts(0)
    with pytest.raises(ValueError):
        rank_cost_usd(True)  # type: ignore[arg-type]


def test_model_armor_pricing_helpers() -> None:
    assert model_armor_tokens("") == 0
    assert model_armor_tokens("   \n\t ") == 0
    assert model_armor_tokens("abcd") == 1
    assert model_armor_tokens("abcde") == 2
    assert model_armor_tokens("a b c d e") == 2

    assert model_armor_cost_usd(1_000_000) == pytest.approx(1.50)
    assert model_armor_cost_usd(MODEL_ARMOR_FREE_TIER_TOKENS, apply_free_tier=True) == 0.0
    assert model_armor_cost_usd(MODEL_ARMOR_FREE_TIER_TOKENS + 1_000_000, apply_free_tier=True) == pytest.approx(1.50)

    summary = model_armor_pricing_summary(10_000)
    assert summary["tokens_screened"] == 10_000
    assert summary["cost_usd"] == pytest.approx(0.015)
    assert summary["free_tier_adjusted_cost_usd"] == 0.0
    assert summary["template_monthly_usd"] == 0.0


def test_price_registry_extensible_and_isolated() -> None:
    baseline_keys = set(PRICE_TABLE.keys())
    reg = PriceRegistry()
    assert "gemini-4-neon" in reg

    custom_price = ModelPrice(
        model="custom-enterprise-llm",
        input_usd_per_1m=1.00,
        output_usd_per_1m=4.00,
        source="internal-rate-card",
        price_as_of="2026-12-01",
    )
    reg.register("custom-enterprise-llm", custom_price)
    assert "custom-enterprise-llm" in reg
    assert "custom-enterprise-llm" not in PRICE_TABLE  # module global untouched
    assert set(PRICE_TABLE.keys()) == baseline_keys

    usage = TokenUsage(prompt_tokens=1_000_000, output_tokens=500_000, model="custom-enterprise-llm")
    assert reg.cost_from_usage(usage) == pytest.approx(3.0)
    assert reg.judge_cost_usd("custom-enterprise-llm", input_tokens=500_000, output_tokens=250_000) == pytest.approx(1.5)

    # Copy isolation
    cloned = reg.copy()
    cloned.register("only-in-clone", ModelPrice(model="only-in-clone", input_usd_per_1m=0.5, output_usd_per_1m=1.0))
    assert "only-in-clone" in cloned
    assert "only-in-clone" not in reg

    # Empty registry without defaults
    empty = PriceRegistry(include_defaults=False)
    assert empty.models() == ()
    with pytest.raises(PricingError):
        empty.get("gemini-4-neon")

    with pytest.raises(PricingError):
        ModelPrice(model="", input_usd_per_1m=1.0)
    with pytest.raises(PricingError):
        ModelPrice(model="neg", input_usd_per_1m=-0.01)


# --------------------------------------------------------------------------- TCO


def test_tco_workload_validation_and_presets() -> None:
    assert parse_tco_workload(None) == DEFAULT_WORKLOAD

    with pytest.raises(TcoValidationError, match="Unknown workload"):
        parse_tco_workload({"unknown_key": 1})
    with pytest.raises(TcoValidationError):
        parse_tco_workload({"monthly_queries": True})
    with pytest.raises(TcoValidationError):
        parse_tco_workload({"monthly_queries": 100})
    with pytest.raises(TcoValidationError):
        parse_tco_workload({"corpus_pages": 999_999})
    with pytest.raises(TcoValidationError):
        parse_tco_workload({"synthesis_model": "unlisted-model"})
    with pytest.raises(TcoValidationError):
        TcoWorkload(synthesis_model="INVALID MODEL!")

    # Every scenario preset computes cleanly and deterministically
    for preset in ENTERPRISE_SCENARIO_PRESETS:
        est_a = estimate_enterprise_tco(preset.workload)
        est_b = estimate_enterprise_tco(preset.workload)
        assert est_a == est_b
        assert tuple(row.level_id for row in est_a.architectures) == TCO_ARCHITECTURE_IDS
        assert est_a.recommended_level_id != "level1_naive"
        assert est_a.recommended_level_id != est_a.runner_up_level_id
        assert all(row.recorded_cohort is None and row.alternate_cohort is None for row in est_a.architectures)


def test_tco_crossover_regimes_acls_and_cohorts() -> None:
    # Low query volume favors serverless
    low_est = estimate_enterprise_tco(TcoWorkload(monthly_queries=5_000, corpus_pages=2_000))
    assert low_est.crossover.regime == "serverless_favorable"
    rows_low = {r.level_id: r for r in low_est.architectures}
    assert rows_low["level2_hybrid"].standing_monthly_usd == 0.0
    assert rows_low["cloudsql_pgvector"].standing_monthly_usd == pytest.approx(round(CLOUDSQL_BASE_MONTHLY_USD, 2))
    assert rows_low["alloydb_scann"].standing_monthly_usd == pytest.approx(round(ALLOYDB_BASE_MONTHLY_USD, 2))
    assert rows_low["vertex_vector_v2"].standing_monthly_usd == pytest.approx(round(VVS2_BASE_REPLICA_MONTHLY_USD, 2))

    # High query volume favors dedicated ScaNN and scales capacity units
    high_est = estimate_enterprise_tco(
        TcoWorkload(
            data_gravity="postgres_oltp",
            monthly_queries=4_000_000,
            corpus_pages=100_000,
            latency_sla="sub_second_retrieval",
            compliance_posture="cmek_vpc",
            doc_complexity="plain_text",
        )
    )
    assert high_est.crossover.regime == "dedicated_scann_favorable"
    assert high_est.recommended_level_id in ("alloydb_scann", "cloudsql_pgvector", "vertex_vector_v2")
    rows_high = {r.level_id: r for r in high_est.architectures}
    assert rows_high["alloydb_scann"].capacity_units == 2
    assert rows_high["vertex_vector_v2"].capacity_units == 2

    # Strict ACLs penalize rag_engine relative to RLS-capable stores
    acl_est = estimate_enterprise_tco(
        TcoWorkload(
            data_gravity="bigquery_warehouse",
            compliance_posture="strict_document_acls",
            doc_complexity="tables_diagrams",
        )
    )
    rows_acl = {r.level_id: r for r in acl_est.architectures}
    assert rows_acl["level3_multimodal"].fit_score > rows_acl["rag_engine"].fit_score

    # Recorded cohort joining (exact vs fallback)
    exact_snap = RecordedCohortSnapshot(
        synthesis_model="gemini-4-hydrogen",
        judge_model="claude-opus-5-5",
        runs=12,
        questions_covered=12,
        avg_qa_relevance=0.92,
        avg_groundedness=0.95,
        avg_context_precision=0.88,
        avg_battle_score=0.91,
        avg_latency_ms=4200.0,
        avg_cost_usd=0.012,
    )
    fallback_snap = RecordedCohortSnapshot(
        synthesis_model="gemini-4-neon",
        judge_model="claude-opus-5-5",
        runs=10,
        questions_covered=10,
        avg_qa_relevance=0.89,
        avg_groundedness=0.91,
        avg_context_precision=0.85,
        avg_battle_score=0.88,
        avg_latency_ms=5100.0,
        avg_cost_usd=0.025,
    )
    joined = estimate_enterprise_tco(
        DEFAULT_WORKLOAD,
        recorded_cohorts={("level3_multimodal", "gemini-4-hydrogen"): exact_snap},
        fallback_cohorts={"level2_hybrid": fallback_snap},
    )
    rows_joined = {r.level_id: r for r in joined.architectures}
    assert rows_joined["level3_multimodal"].recorded_cohort == exact_snap
    assert rows_joined["level3_multimodal"].alternate_cohort is None
    assert rows_joined["level2_hybrid"].recorded_cohort is None
    assert rows_joined["level2_hybrid"].alternate_cohort == fallback_snap


def test_tco_accepts_custom_price_registry() -> None:
    custom_reg = PriceRegistry()
    custom_reg.register(
        "acme-fast-llm",
        ModelPrice(
            model="acme-fast-llm",
            input_usd_per_1m=0.50,
            output_usd_per_1m=2.00,
            source="negotiated-enterprise-sku",
            price_as_of="2026-12-10",
        ),
    )

    workload = parse_tco_workload(
        {"synthesis_model": "acme-fast-llm", "monthly_queries": 50_000},
        allowed_models=custom_reg.models(),
    )
    est_custom = estimate_enterprise_tco(workload, pricing=custom_reg)
    est_default_neon = estimate_enterprise_tco(
        TcoWorkload(synthesis_model="gemini-4-neon", monthly_queries=50_000)
    )

    rows_custom = {r.level_id: r for r in est_custom.architectures}
    rows_neon = {r.level_id: r for r in est_default_neon.architectures}
    assert rows_custom["level2_hybrid"].synthesis_monthly_usd < rows_neon["level2_hybrid"].synthesis_monthly_usd

    # Unregistered model fails closed when default registry is used
    with pytest.raises(PricingError):
        estimate_enterprise_tco(workload)

    meta = pricing_basis_metadata(pricing=custom_reg)
    assert "acme-fast-llm" in meta["models"]
    assert meta["models"]["acme-fast-llm"]["input_usd_per_1m"] == 0.50
    assert meta["infrastructure"]["bigquery_scan_usd_per_tib"] == 6.25

    # Overriding VAIS rate in a custom PriceRegistry shifts crossover math without mutating PRICE_TABLE
    discounted_vais_reg = PriceRegistry()
    discounted_vais_reg.register(
        "vertex-ai-search-enterprise",
        ModelPrice(model="vertex-ai-search-enterprise", usd_per_1k_requests=2.00),
    )
    est_base = estimate_enterprise_tco(DEFAULT_WORKLOAD)
    est_disc = estimate_enterprise_tco(DEFAULT_WORKLOAD, pricing=discounted_vais_reg)
    assert est_disc.crossover.vvs2_vs_vais_queries > est_base.crossover.vvs2_vs_vais_queries
    assert PRICE_TABLE["vertex-ai-search-enterprise"].usd_per_1k_requests == 4.00
