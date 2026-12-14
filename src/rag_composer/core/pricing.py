"""Published per-model prices, extensible ``PriceRegistry``, and measured cost derivation.

Prices are auditable metadata: USD per 1M tokens (models) or USD per 1k requests (APIs). Each
entry records the pricing page URL and verification date (``price_as_of``). SDK callers can
register custom or newly released models via ``PriceRegistry`` without mutating module globals.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping

from .models import TokenUsage, _SerializableMixin


class PricingError(ValueError):
    """Raised for unknown models or invalid usage/price inputs."""


def _is_strict_non_neg_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


@dataclass(frozen=True)
class ModelPrice(_SerializableMixin):
    """Price card for one billable model or API."""

    model: str
    input_usd_per_1m: float = 0.0
    output_usd_per_1m: float = 0.0
    usd_per_1k_requests: float = 0.0
    source: str = ""
    price_as_of: str = ""
    note: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise PricingError("ModelPrice.model must be a non-empty string")
        for name in ("input_usd_per_1m", "output_usd_per_1m", "usd_per_1k_requests"):
            raw = getattr(self, name)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
                raise PricingError(f"{name} must be a finite number >= 0, got {raw!r}")
            if float(raw) < 0.0:
                raise PricingError(f"{name} must be >= 0")


_VERTEX_PRICING_URL = "https://cloud.google.com/vertex-ai/generative-ai/pricing"
_DISCOVERY_PRICING_URL = "https://cloud.google.com/generative-ai-app-builder/pricing"

MODEL_ARMOR_PRICING_SOURCE = "https://cloud.google.com/security-command-center/pricing#model-armor"
MODEL_ARMOR_PRICE_AS_OF = "2026-11-17"
MODEL_ARMOR_TEMPLATE_MONTHLY_USD: float = 0.0
MODEL_ARMOR_FREE_TIER_TOKENS: int = 2_000_000
MODEL_ARMOR_USD_PER_1M_TOKENS: float = 1.50

RANK_DOCUMENTS_PER_COUNT = 100

PRICE_TABLE: dict[str, ModelPrice] = {
    "gemini-4-neon": ModelPrice(
        model="gemini-4-neon",
        input_usd_per_1m=3.00,
        output_usd_per_1m=15.00,
        source=_VERTEX_PRICING_URL,
        price_as_of="2026-11-23",
        note=(
            "Gemini 4 Neon frontier global-endpoint rate ($3.00 / $15.00 per 1M in/out); "
            "output rate includes reasoning/thinking tokens."
        ),
    ),
    "gemini-4-hydrogen": ModelPrice(
        model="gemini-4-hydrogen",
        input_usd_per_1m=1.50,
        output_usd_per_1m=7.50,
        source=_VERTEX_PRICING_URL,
        price_as_of="2026-11-18",
        note="Gemini 4 fast-tier global-endpoint rate; output rate includes thinking tokens.",
    ),
    "gemini-4-carbon": ModelPrice(
        model="gemini-4-carbon",
        input_usd_per_1m=2.00,
        output_usd_per_1m=10.00,
        source=_VERTEX_PRICING_URL,
        price_as_of="2026-11-18",
        note=(
            "Introductory global-endpoint rate ($2.00 / $10.00 per 1M in/out; standard $4.00 / $20.00 "
            "post-introductory); output rate includes thinking tokens."
        ),
    ),
    "claude-sonnet-4-6": ModelPrice(
        model="claude-sonnet-4-6",
        input_usd_per_1m=3.00,
        output_usd_per_1m=15.00,
        source=_VERTEX_PRICING_URL,
        price_as_of="2026-11-18",
        note=(
            "Anthropic Claude Sonnet 4.6 partner model on Vertex AI, Global endpoint, <= 200K input tokens; "
            "regional/multi-region endpoints are priced separately."
        ),
    ),
    "gemini-embedding-2": ModelPrice(
        model="gemini-embedding-2",
        input_usd_per_1m=0.20,
        output_usd_per_1m=0.0,
        source=_VERTEX_PRICING_URL,
        price_as_of="2026-10-20",
        note="Text input rate; multimodal (image/file) inputs are billed at a separate rate.",
    ),
    "text-embedding-005": ModelPrice(
        model="text-embedding-005",
        input_usd_per_1m=0.10,
        output_usd_per_1m=0.0,
        source=_VERTEX_PRICING_URL,
        price_as_of="2026-11-03",
        note=(
            "Vertex AI text-embedding-005 input rate ($0.0001 / 1,000 tokens = $0.10 / 1M tokens); "
            "native default embedding model for Vertex AI RAG Engine corpora."
        ),
    ),
    "claude-opus-5-5": ModelPrice(
        model="claude-opus-5-5",
        input_usd_per_1m=4.00,
        output_usd_per_1m=20.00,
        source=_VERTEX_PRICING_URL,
        price_as_of="2026-10-21",
        note=(
            "Anthropic Claude Opus 5.5 partner model on Vertex AI, Global endpoint, <= 200K input tokens; "
            "regional/multi-region endpoints are priced separately."
        ),
    ),
    "claude-fable-5-2": ModelPrice(
        model="claude-fable-5-2",
        input_usd_per_1m=10.00,
        output_usd_per_1m=50.00,
        source=_VERTEX_PRICING_URL,
        price_as_of="2026-11-18",
        note="Anthropic Claude Fable 5.2 partner model on Vertex AI, Global endpoint.",
    ),
    "gemini-3.8-flash": ModelPrice(
        model="gemini-3.8-flash",
        input_usd_per_1m=0.75,
        output_usd_per_1m=3.75,
        source=_VERTEX_PRICING_URL,
        price_as_of="2026-10-21",
        note=(
            "Recorded fast-tier global-endpoint rate through 2026-12-31 (standard $1.50 / $7.50 from 2027-01-01); "
            "output rate includes reasoning tokens."
        ),
    ),
    "vertex-genai-eval": ModelPrice(
        model="vertex-genai-eval",
        input_usd_per_1m=0.75,
        output_usd_per_1m=3.75,
        source=_VERTEX_PRICING_URL,
        price_as_of="2026-11-18",
        note="Vertex AI GenAI Evaluation Service (:evaluateInstances) autorater billing rate.",
    ),
    "claude-fable-5-1": ModelPrice(
        model="claude-fable-5-1",
        input_usd_per_1m=10.00,
        output_usd_per_1m=50.00,
        source=_VERTEX_PRICING_URL,
        price_as_of="2026-10-21",
        note="Anthropic Claude Fable 5.1 partner model, Global endpoint; regional/multi-region endpoints are $11 / $55.",
    ),
    "discovery-engine-rank": ModelPrice(
        model="discovery-engine-rank",
        usd_per_1k_requests=1.00,
        source=_DISCOVERY_PRICING_URL,
        price_as_of="2026-10-21",
        note=(
            "Ranking API 'Ranking' SKU: $1.00 per 1,000 count (pay-as-you-go list price). One count = one rank query "
            "of up to 100 documents; each further started block of 100 documents is another count (132 docs = 2)."
        ),
    ),
    "vertex-ai-search-enterprise": ModelPrice(
        model="vertex-ai-search-enterprise",
        usd_per_1k_requests=4.00,
        source=_DISCOVERY_PRICING_URL,
        price_as_of="2026-10-23",
        note=(
            "Search Enterprise Edition list price: $4.00 / 1,000 queries (pay-as-you-go list price; "
            "the monthly free-trial credit is not deducted)."
        ),
    ),
    "vertex-ai-search-summary": ModelPrice(
        model="vertex-ai-search-summary",
        usd_per_1k_requests=4.00,
        source=_DISCOVERY_PRICING_URL,
        price_as_of="2026-10-23",
        note=(
            "Generative summary add-on (+$4.00 / 1,000 summary-requesting queries). No per-token charges."
        ),
    ),
    "vertex-rag-engine-grounded": ModelPrice(
        model="vertex-rag-engine-grounded",
        input_usd_per_1m=2.00,
        output_usd_per_1m=10.00,
        source=_VERTEX_PRICING_URL,
        price_as_of="2026-11-03",
        note=(
            "Grounded Gemini synthesis via Vertex AI RAG Engine VertexRagStore retrieval tool "
            "($0 retrieval API fee; billed at the underlying token rate)."
        ),
    ),
}


class PriceRegistry:
    """Extensible, isolated price registry seeded with ``PRICE_TABLE`` without mutating module globals."""

    def __init__(
        self,
        initial: Mapping[str, ModelPrice] | None = None,
        *,
        include_defaults: bool = True,
    ) -> None:
        self._prices: dict[str, ModelPrice] = dict(PRICE_TABLE) if include_defaults else {}
        if initial is not None:
            if not isinstance(initial, Mapping):
                raise TypeError("initial must be a Mapping[str, ModelPrice] or None")
            for model_id, price in initial.items():
                self.register(model_id, price)

    def register(self, model_id: str, price: ModelPrice) -> None:
        """Register or override a ``ModelPrice`` under ``model_id`` on this registry instance."""
        if not isinstance(model_id, str) or not model_id.strip():
            raise PricingError("model_id must be a non-empty string")
        if not isinstance(price, ModelPrice):
            raise TypeError("price must be a ModelPrice instance")
        self._prices[model_id.strip()] = price

    def get(self, model_id: str) -> ModelPrice:
        """Return the registered ``ModelPrice`` for ``model_id`` or raise ``PricingError``."""
        if not isinstance(model_id, str) or not model_id.strip():
            raise PricingError("model must be a non-empty string")
        key = model_id.strip()
        if key not in self._prices:
            raise PricingError(f"No published price configured for model '{key}'; register it in PriceRegistry")
        return self._prices[key]

    def __contains__(self, model_id: object) -> bool:
        return isinstance(model_id, str) and model_id.strip() in self._prices

    def models(self) -> tuple[str, ...]:
        """Return all registered model identifiers in insertion order."""
        return tuple(self._prices.keys())

    def snapshot(self) -> dict[str, ModelPrice]:
        """Return a shallow copy of the current price mapping."""
        return dict(self._prices)

    def copy(self) -> PriceRegistry:
        """Return an independent clone of this registry."""
        return PriceRegistry(self._prices, include_defaults=False)

    def cost_from_usage(self, usage: TokenUsage, model: str | None = None) -> float:
        """USD cost of a run: generation tokens at ``model`` (or ``usage.model``), embeddings at ``usage.embedding_model``."""
        if not isinstance(usage, TokenUsage):
            raise PricingError("usage must be a TokenUsage instance")
        gen_model = usage.model if model is None else model
        gen = self.get(gen_model)
        total = (usage.prompt_tokens / 1_000_000.0) * gen.input_usd_per_1m
        total += ((usage.output_tokens + usage.thinking_tokens) / 1_000_000.0) * gen.output_usd_per_1m
        if usage.embedding_tokens > 0:
            emb = self.get(usage.embedding_model)
            total += (usage.embedding_tokens / 1_000_000.0) * emb.input_usd_per_1m
        return round(total, 8)

    def judge_cost_usd(self, model: str, *, input_tokens: int, output_tokens: int) -> float:
        """USD cost of one LLM-as-a-judge call from its measured input/output token counts."""
        for name, value in (("input_tokens", input_tokens), ("output_tokens", output_tokens)):
            if not _is_strict_non_neg_int(value):
                raise ValueError(f"{name} must be an integer >= 0, got {value!r}")
        price = self.get(model)
        total = (input_tokens / 1_000_000.0) * price.input_usd_per_1m + (
            output_tokens / 1_000_000.0
        ) * price.output_usd_per_1m
        return round(total, 8)

    def vais_query_cost_usd(self, *, searches: int, summary_queries: int) -> float:
        """USD of Vertex AI Search calls: Enterprise per search + generative summary add-on."""
        for name, value in (("searches", searches), ("summary_queries", summary_queries)):
            if not _is_strict_non_neg_int(value):
                raise ValueError(f"{name} must be an integer >= 0, got {value!r}")
        if summary_queries > searches:
            raise ValueError("summary_queries cannot exceed searches")
        total = searches * self.get("vertex-ai-search-enterprise").usd_per_1k_requests
        total += summary_queries * self.get("vertex-ai-search-summary").usd_per_1k_requests
        return round(total / 1000.0, 8)

    def rank_cost_usd(self, requests: int) -> float:
        """USD cost of ``requests`` billable Ranking API counts (see ``rank_billed_counts``)."""
        if not _is_strict_non_neg_int(requests):
            raise ValueError("requests must be an integer >= 0")
        return round((requests / 1000.0) * self.get("discovery-engine-rank").usd_per_1k_requests, 8)


def price_for_model(model: str) -> ModelPrice:
    """Return the price card for ``model`` from ``PRICE_TABLE`` or raise ``PricingError``."""
    if not isinstance(model, str) or not model.strip():
        raise PricingError("model must be a non-empty string")
    key = model.strip()
    if key not in PRICE_TABLE:
        raise PricingError(f"No published price configured for model '{key}'; add it via PriceRegistry")
    return PRICE_TABLE[key]


def cost_from_usage(usage: TokenUsage, model: str | None = None) -> float:
    """USD cost of a run using ``PRICE_TABLE``."""
    if not isinstance(usage, TokenUsage):
        raise PricingError("usage must be a TokenUsage instance")
    gen_model = usage.model if model is None else model
    gen = price_for_model(gen_model)
    total = (usage.prompt_tokens / 1_000_000.0) * gen.input_usd_per_1m
    total += ((usage.output_tokens + usage.thinking_tokens) / 1_000_000.0) * gen.output_usd_per_1m
    if usage.embedding_tokens > 0:
        emb = price_for_model(usage.embedding_model)
        total += (usage.embedding_tokens / 1_000_000.0) * emb.input_usd_per_1m
    return round(total, 8)


def judge_cost_usd(model: str, *, input_tokens: int, output_tokens: int) -> float:
    """USD cost of one LLM-as-a-judge call from its measured input/output token counts."""
    for name, value in (("input_tokens", input_tokens), ("output_tokens", output_tokens)):
        if not _is_strict_non_neg_int(value):
            raise ValueError(f"{name} must be an integer >= 0, got {value!r}")
    price = price_for_model(model)
    total = (input_tokens / 1_000_000.0) * price.input_usd_per_1m + (
        output_tokens / 1_000_000.0
    ) * price.output_usd_per_1m
    return round(total, 8)


def vais_query_cost_usd(*, searches: int, summary_queries: int) -> float:
    """USD of Vertex AI Search calls: Enterprise per search + the generative add-on per summary search."""
    for name, value in (("searches", searches), ("summary_queries", summary_queries)):
        if not _is_strict_non_neg_int(value):
            raise ValueError(f"{name} must be an integer >= 0, got {value!r}")
    if summary_queries > searches:
        raise ValueError("summary_queries cannot exceed searches")
    total = searches * PRICE_TABLE["vertex-ai-search-enterprise"].usd_per_1k_requests
    total += summary_queries * PRICE_TABLE["vertex-ai-search-summary"].usd_per_1k_requests
    return round(total / 1000.0, 8)


def rank_cost_usd(requests: int) -> float:
    """USD cost of ``requests`` billable Ranking API counts (see ``rank_billed_counts``)."""
    if not _is_strict_non_neg_int(requests):
        raise ValueError("requests must be an integer >= 0")
    return round((requests / 1000.0) * PRICE_TABLE["discovery-engine-rank"].usd_per_1k_requests, 8)


def rank_billed_counts(records: int) -> int:
    """Billable counts for one rank call with ``records`` documents: ``ceil(records / 100)``."""
    if not isinstance(records, int) or isinstance(records, bool) or records < 1:
        raise ValueError("records must be an integer >= 1")
    return -(-records // RANK_DOCUMENTS_PER_COUNT)


def model_armor_tokens(text: str) -> int:
    """Published Model Armor token count: 4 non-whitespace UTF-8 code points per token (rounded up)."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    non_ws = sum(1 for ch in text if not ch.isspace())
    if non_ws == 0:
        return 0
    return -(-non_ws // 4)


def model_armor_cost_usd(tokens: int, *, apply_free_tier: bool = False) -> float:
    """USD cost of screening ``tokens`` via Google Cloud Model Armor ($0/mo template; $1.50 / 1M tokens list)."""
    if not _is_strict_non_neg_int(tokens):
        raise ValueError(f"tokens must be an integer >= 0, got {tokens!r}")
    billable = max(0, tokens - MODEL_ARMOR_FREE_TIER_TOKENS) if apply_free_tier else tokens
    return round((billable / 1_000_000.0) * MODEL_ARMOR_USD_PER_1M_TOKENS, 8)


def model_armor_pricing_summary(tokens: int) -> dict[str, Any]:
    """Transparent pricing breakdown included in guardrail stage payloads."""
    return {
        "tokens_screened": tokens,
        "cost_usd": model_armor_cost_usd(tokens, apply_free_tier=False),
        "free_tier_adjusted_cost_usd": model_armor_cost_usd(tokens, apply_free_tier=True),
        "usd_per_1m_tokens": MODEL_ARMOR_USD_PER_1M_TOKENS,
        "free_tier_tokens_per_month": MODEL_ARMOR_FREE_TIER_TOKENS,
        "template_monthly_usd": MODEL_ARMOR_TEMPLATE_MONTHLY_USD,
        "pricing_source": MODEL_ARMOR_PRICING_SOURCE,
        "price_as_of": MODEL_ARMOR_PRICE_AS_OF,
    }


__all__ = [
    "MODEL_ARMOR_FREE_TIER_TOKENS",
    "MODEL_ARMOR_PRICE_AS_OF",
    "MODEL_ARMOR_PRICING_SOURCE",
    "MODEL_ARMOR_TEMPLATE_MONTHLY_USD",
    "MODEL_ARMOR_USD_PER_1M_TOKENS",
    "ModelPrice",
    "PRICE_TABLE",
    "PriceRegistry",
    "PricingError",
    "RANK_DOCUMENTS_PER_COUNT",
    "cost_from_usage",
    "judge_cost_usd",
    "model_armor_cost_usd",
    "model_armor_pricing_summary",
    "model_armor_tokens",
    "price_for_model",
    "rank_billed_counts",
    "rank_cost_usd",
    "vais_query_cost_usd",
]
