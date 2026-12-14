"""Canonical ``PipelineSpec`` (``IndexProfile`` + ``QuerySlots``), deterministic IDs, and validators.

Design invariants:
- Pure Python stdlib only — zero third-party dependencies, zero global settings monolith.
- Domain-agnostic agent tools: by default any non-empty, identifier-safe tool names are accepted
  when ``reasoning_mode == "adk_agent"``, and callers can enforce a strict allow-list via
  ``allowed_agent_tools`` / ``validate_pipeline_spec(...)``.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
from typing import Any, Literal, Mapping

IndexProfile = Literal[
    "vertex_ai_search",
    "rag_engine",
    "naive",
    "hybrid",
    "cloudsql_pgvector",
    "alloydb_scann",
    "vertex_vector_v2",
    "multimodal",
    "bigquery_graphrag",
]

INDEX_PROFILES: tuple[str, ...] = (
    "vertex_ai_search",
    "rag_engine",
    "naive",
    "hybrid",
    "cloudsql_pgvector",
    "alloydb_scann",
    "vertex_vector_v2",
    "multimodal",
    "bigquery_graphrag",
)
BQ_INDEX_PROFILES: tuple[str, ...] = ("naive", "hybrid", "multimodal", "bigquery_graphrag")
MANAGED_INDEX_PROFILES: tuple[str, ...] = ("vertex_ai_search", "rag_engine")
SCANN_INDEX_PROFILES: tuple[str, ...] = ("cloudsql_pgvector", "alloydb_scann", "vertex_vector_v2")
SCANN_RETRIEVAL_MODES: tuple[str, ...] = ("hybrid_rrf", "vector_cosine")

BACKING_LEVEL_BY_PROFILE: dict[str, str] = {
    "naive": "level1_naive",
    "hybrid": "level2_hybrid",
    "multimodal": "level3_multimodal",
    "bigquery_graphrag": "bigquery_graphrag",
    "vertex_ai_search": "managed_vertex",
    "rag_engine": "rag_engine",
    "cloudsql_pgvector": "cloudsql_pgvector",
    "alloydb_scann": "alloydb_scann",
    "vertex_vector_v2": "vertex_vector_v2",
}
PROFILE_LABELS: dict[str, str] = {
    "naive": "BigQuery · Naive chunks",
    "hybrid": "BigQuery · Lineage chunks",
    "multimodal": "BigQuery · DocAI + Vision multimodal",
    "bigquery_graphrag": "BigQuery · Property Graph (ISO GQL) + Multimodal",
    "vertex_ai_search": "Vertex AI Search · Extractive segments",
    "rag_engine": "Vertex AI RAG Engine · RagCorpus",
    "cloudsql_pgvector": "Cloud SQL PostgreSQL 16 · pgvector HNSW + GIN FTS",
    "alloydb_scann": "AlloyDB PostgreSQL · ScaNN + GIN FTS",
    "vertex_vector_v2": "Vector Search 2.0 · ScaNN + Sparse",
}
MAX_CANDIDATE_K_BY_PROFILE: dict[str, int] = {
    "naive": 100,
    "hybrid": 100,
    "multimodal": 100,
    "bigquery_graphrag": 100,
    "rag_engine": 50,
    "vertex_ai_search": 20,
    "cloudsql_pgvector": 100,
    "alloydb_scann": 100,
    "vertex_vector_v2": 100,
}

QUERY_TRANSFORMS: tuple[str, ...] = ("none", "acronym", "acronym_plus_intent")
RETRIEVAL_MODES: tuple[str, ...] = ("vector_cosine", "lexical_bm25", "hybrid_rrf", "managed_retrieval")
BQ_RETRIEVAL_MODES: tuple[str, ...] = ("vector_cosine", "lexical_bm25", "hybrid_rrf")
RERANKERS: tuple[str, ...] = ("none", "vertex_ranking_api")
CONTEXT_ORDERS: tuple[str, ...] = ("score_order", "authority_amendment_first")
REASONING_MODES: tuple[str, ...] = ("single_pass", "adk_agent")
GUARDRAIL_MODES: tuple[str, ...] = ("none", "model_armor")
GuardrailMode = Literal["none", "model_armor"]

VAIS_SUMMARY_MODEL_ID = "vertex-ai-search-summary"
RAG_ENGINE_GROUNDED_MODEL_ID = "vertex-rag-engine-grounded"

TOP_K_RANGE: tuple[int, int] = (1, 20)
_SLOT_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,48}$")
_TOOL_NAME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9_.-]{0,63}$")
_MAX_AGENT_TOOLS = 32
_MAX_LABEL_CHARS = 80


class PipelineSpecError(ValueError):
    """Raised when a ``PipelineSpec`` or slot value violates domain invariants."""


def _require_choice(value: Any, allowed: tuple[str, ...], field_name: str) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise PipelineSpecError(f"Field '{field_name}' must be one of {list(allowed)}, got {value!r}")
    return value


def _require_bounded_int(value: Any, lo: int, hi: int, field_name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not lo <= value <= hi:
        raise PipelineSpecError(f"Field '{field_name}' must be an integer in [{lo}, {hi}], got {value!r}")
    return value


def _canonicalize_agent_tools(
    raw_tools: Any,
    reasoning_mode: str,
    *,
    allowed_agent_tools: frozenset[str] | None = None,
) -> tuple[str, ...]:
    if raw_tools is None:
        items: list[Any] = []
    elif isinstance(raw_tools, (list, tuple)):
        items = list(raw_tools)
    else:
        raise PipelineSpecError("Field 'agent_tools' must be a list or tuple of tool name strings")

    if reasoning_mode == "single_pass":
        if items:
            raise PipelineSpecError("agent_tools must be empty when reasoning_mode is 'single_pass'")
        return ()

    if not items or len(items) > _MAX_AGENT_TOOLS:
        raise PipelineSpecError(
            f"reasoning_mode 'adk_agent' requires 1..{_MAX_AGENT_TOOLS} agent_tools"
        )

    seen: set[str] = set()
    for item in items:
        if not isinstance(item, str) or not _TOOL_NAME_RE.fullmatch(item):
            raise PipelineSpecError(
                f"Invalid agent tool name {item!r}; must match ^[a-zA-Z][a-zA-Z0-9_.-]{{0,63}}$"
            )
        if allowed_agent_tools is not None and item not in allowed_agent_tools:
            raise PipelineSpecError(
                f"Unknown agent tool {item!r}; allowed: {sorted(allowed_agent_tools)}"
            )
        if item in seen:
            raise PipelineSpecError(f"Duplicate agent tool {item!r}")
        seen.add(item)

    return tuple(sorted(seen))


def validate_slot_id(raw: Any) -> str:
    """Validate a caller-supplied recipe ``slot_id`` against ``^[a-zA-Z0-9_-]{1,48}$``."""
    if not isinstance(raw, str) or not _SLOT_ID_RE.fullmatch(raw):
        raise PipelineSpecError("Field 'slot_id' must match ^[a-zA-Z0-9_-]{1,48}$")
    return raw


@dataclass(frozen=True)
class QuerySlots:
    """Composable query-time slots layered over an ``index_profile``."""

    query_transform: str
    retrieval_mode: str
    candidate_k: int
    top_k: int
    reranker: str
    context_order: str
    reasoning_mode: str
    agent_tools: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_choice(self.query_transform, QUERY_TRANSFORMS, "query_transform")
        _require_choice(self.retrieval_mode, RETRIEVAL_MODES, "retrieval_mode")
        _require_bounded_int(self.top_k, TOP_K_RANGE[0], TOP_K_RANGE[1], "top_k")
        _require_bounded_int(self.candidate_k, 1, 100, "candidate_k")
        if self.candidate_k < self.top_k:
            raise PipelineSpecError(
                f"candidate_k ({self.candidate_k}) must be >= top_k ({self.top_k})"
            )
        _require_choice(self.reranker, RERANKERS, "reranker")
        _require_choice(self.context_order, CONTEXT_ORDERS, "context_order")
        _require_choice(self.reasoning_mode, REASONING_MODES, "reasoning_mode")
        if not isinstance(self.agent_tools, tuple):
            raise PipelineSpecError("QuerySlots.agent_tools must be a tuple of strings")
        canonical = _canonicalize_agent_tools(self.agent_tools, self.reasoning_mode)
        if self.agent_tools != canonical:
            object.__setattr__(self, "agent_tools", canonical)

    def to_dict(self) -> dict[str, Any]:
        """Serialize slots to a JSON-compatible dictionary."""
        return {
            "query_transform": self.query_transform,
            "retrieval_mode": self.retrieval_mode,
            "candidate_k": self.candidate_k,
            "top_k": self.top_k,
            "reranker": self.reranker,
            "context_order": self.context_order,
            "reasoning_mode": self.reasoning_mode,
            "agent_tools": list(self.agent_tools),
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        allowed_agent_tools: frozenset[str] | None = None,
    ) -> QuerySlots:
        """Parse and validate a ``QuerySlots`` payload with optional tool allow-list enforcement."""
        if not isinstance(data, Mapping):
            raise PipelineSpecError("Field 'slots' must be a JSON object")
        reasoning = _require_choice(data.get("reasoning_mode"), REASONING_MODES, "reasoning_mode")
        tools = _canonicalize_agent_tools(
            data.get("agent_tools"),
            reasoning,
            allowed_agent_tools=allowed_agent_tools,
        )
        return cls(
            query_transform=data.get("query_transform"),  # type: ignore[arg-type]
            retrieval_mode=data.get("retrieval_mode"),  # type: ignore[arg-type]
            candidate_k=data.get("candidate_k"),  # type: ignore[arg-type]
            top_k=data.get("top_k"),  # type: ignore[arg-type]
            reranker=data.get("reranker"),  # type: ignore[arg-type]
            context_order=data.get("context_order"),  # type: ignore[arg-type]
            reasoning_mode=reasoning,
            agent_tools=tools,
        )


def _check_cross_slot_invariants(index_profile: str, slots: QuerySlots) -> None:
    max_cand = MAX_CANDIDATE_K_BY_PROFILE[index_profile]
    if slots.candidate_k > max_cand:
        raise PipelineSpecError(
            f"candidate_k ({slots.candidate_k}) exceeds max {max_cand} for index_profile '{index_profile}'"
        )
    if index_profile in BQ_INDEX_PROFILES and slots.retrieval_mode not in BQ_RETRIEVAL_MODES:
        raise PipelineSpecError(
            f"BigQuery index_profile '{index_profile}' requires retrieval_mode in {list(BQ_RETRIEVAL_MODES)}, "
            f"got '{slots.retrieval_mode}'"
        )
    if index_profile in MANAGED_INDEX_PROFILES and slots.retrieval_mode != "managed_retrieval":
        raise PipelineSpecError(
            f"Managed index_profile '{index_profile}' requires retrieval_mode 'managed_retrieval', "
            f"got '{slots.retrieval_mode}'"
        )
    if index_profile in SCANN_INDEX_PROFILES and slots.retrieval_mode not in SCANN_RETRIEVAL_MODES:
        raise PipelineSpecError(
            f"Operational/ANN index_profile '{index_profile}' requires retrieval_mode in {list(SCANN_RETRIEVAL_MODES)}, "
            f"got '{slots.retrieval_mode}'"
        )


def _check_model_id_compatibility(spec: PipelineSpec, synth_id: str, judge_id: str | None = None) -> None:
    if judge_id and synth_id == judge_id:
        raise PipelineSpecError(f"judge_model must differ from synthesis_model (both '{synth_id}')")
    if synth_id == VAIS_SUMMARY_MODEL_ID:
        if spec.index_profile != "vertex_ai_search":
            raise PipelineSpecError(
                f"Model '{VAIS_SUMMARY_MODEL_ID}' requires index_profile 'vertex_ai_search'"
            )
        if spec.slots.reranker != "none" or spec.slots.reasoning_mode != "single_pass" or spec.guardrail != "none":
            raise PipelineSpecError(
                f"Model '{VAIS_SUMMARY_MODEL_ID}' generates inside the managed search call and requires "
                "reranker='none', reasoning_mode='single_pass', and guardrail='none'"
            )
    if synth_id == RAG_ENGINE_GROUNDED_MODEL_ID:
        if spec.index_profile != "rag_engine":
            raise PipelineSpecError(f"Model '{RAG_ENGINE_GROUNDED_MODEL_ID}' requires index_profile 'rag_engine'")
        if spec.slots.reranker != "none" or spec.slots.reasoning_mode != "single_pass" or spec.guardrail != "none":
            raise PipelineSpecError(
                f"Model '{RAG_ENGINE_GROUNDED_MODEL_ID}' retrieves inside VertexRagStore and requires "
                "reranker='none', reasoning_mode='single_pass', and guardrail='none'"
            )


@dataclass(frozen=True)
class PipelineSpec:
    """Validated, immutable composable RAG pipeline specification."""

    index_profile: str
    slots: QuerySlots
    synthesis_model: str | None = None
    judge_model: str | None = None
    label: str = ""
    guardrail: GuardrailMode = "none"

    def __post_init__(self) -> None:
        _require_choice(self.index_profile, INDEX_PROFILES, "index_profile")
        if not isinstance(self.slots, QuerySlots):
            raise PipelineSpecError("Field 'slots' must be a QuerySlots instance")
        _require_choice(self.guardrail, GUARDRAIL_MODES, "guardrail")
        _check_cross_slot_invariants(self.index_profile, self.slots)
        for field_name, val in (("synthesis_model", self.synthesis_model), ("judge_model", self.judge_model)):
            if val is not None and (not isinstance(val, str) or not val.strip() or len(val.strip()) > 128):
                raise PipelineSpecError(f"Field '{field_name}' must be a non-empty model id string or null")
        if not isinstance(self.label, str) or len(self.label.strip()) > _MAX_LABEL_CHARS:
            raise PipelineSpecError(f"Field 'label' must be a string of at most {_MAX_LABEL_CHARS} chars")
        if self.synthesis_model is not None:
            object.__setattr__(self, "synthesis_model", self.synthesis_model.strip())
        if self.judge_model is not None:
            object.__setattr__(self, "judge_model", self.judge_model.strip())
        object.__setattr__(self, "label", self.label.strip())
        if self.synthesis_model:
            _check_model_id_compatibility(self, self.synthesis_model, self.judge_model)

    @property
    def backing_level_id(self) -> str:
        """Backing index/storage tier identifier for this pipeline."""
        return BACKING_LEVEL_BY_PROFILE[self.index_profile]

    def structural_dict(self) -> dict[str, Any]:
        """Canonical structural dictionary hashed by ``pipeline_id``."""
        out: dict[str, Any] = {"index_profile": self.index_profile, "slots": self.slots.to_dict()}
        if self.guardrail != "none":
            out["guardrail"] = self.guardrail
        return out

    @property
    def pipeline_id(self) -> str:
        """Deterministic ``pipe_<12hex>`` identifier over canonical structural JSON."""
        canonical = json.dumps(self.structural_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return "pipe_" + hashlib.sha256(canonical).hexdigest()[:12]

    def summary_label(self) -> str:
        """Concise human-readable recipe label."""
        if self.label:
            return self.label
        parts = [self.index_profile, self.slots.retrieval_mode, f"k={self.slots.top_k}"]
        if self.slots.reranker != "none":
            parts.append("rerank")
        if self.slots.reasoning_mode == "adk_agent":
            parts.append(f"adk({len(self.slots.agent_tools)}t)")
        if self.guardrail != "none":
            parts.append(self.guardrail)
        return " · ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        out: dict[str, Any] = {
            "pipeline_id": self.pipeline_id,
            "index_profile": self.index_profile,
            "slots": self.slots.to_dict(),
            "guardrail": self.guardrail,
        }
        if self.synthesis_model is not None:
            out["synthesis_model"] = self.synthesis_model
        if self.judge_model is not None:
            out["judge_model"] = self.judge_model
        if self.label:
            out["label"] = self.label
        return out

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        allowed_agent_tools: frozenset[str] | None = None,
    ) -> PipelineSpec:
        """Parse and validate a ``PipelineSpec`` payload with optional tool allow-list enforcement."""
        if not isinstance(data, Mapping):
            raise PipelineSpecError("PipelineSpec payload must be a JSON object")
        profile = _require_choice(data.get("index_profile"), INDEX_PROFILES, "index_profile")
        raw_slots = data.get("slots")
        slots = QuerySlots.from_dict(raw_slots, allowed_agent_tools=allowed_agent_tools)  # type: ignore[arg-type]
        raw_guard = data.get("guardrail")
        slot_guard = raw_slots.get("guardrail") if isinstance(raw_slots, Mapping) else None
        if raw_guard is not None and slot_guard is not None and raw_guard != slot_guard:
            raise PipelineSpecError(f"Conflicting guardrail values {raw_guard!r} vs {slot_guard!r}")
        eff_guard = raw_guard if raw_guard is not None else (slot_guard if slot_guard is not None else "none")
        guardrail = _require_choice(eff_guard, GUARDRAIL_MODES, "guardrail")
        return cls(
            index_profile=profile,
            slots=slots,
            synthesis_model=data.get("synthesis_model"),
            judge_model=data.get("judge_model"),
            label=str(data.get("label") or ""),
            guardrail=guardrail,  # type: ignore[arg-type]
        )


def pipeline_id(spec: PipelineSpec) -> str:
    """Return the deterministic ``pipe_<12hex>`` identifier for ``spec``."""
    if not isinstance(spec, PipelineSpec):
        raise TypeError("spec must be a PipelineSpec instance")
    return spec.pipeline_id


def validate_pipeline_spec(
    spec: PipelineSpec,
    *,
    allowed_agent_tools: frozenset[str] | None = None,
    required_agent_tools: frozenset[str] | None = None,
    tool_profile_requirements: Mapping[str, frozenset[str]] | None = None,
) -> PipelineSpec:
    """Validate ``spec`` against structural invariants and optional domain tool policies.

    When ``allowed_agent_tools`` is ``None`` (the default), any non-empty identifier-safe tool names
    are permitted for ``reasoning_mode == "adk_agent"``. Pass an explicit ``allowed_agent_tools``
    frozenset (plus optional ``required_agent_tools`` / ``tool_profile_requirements``) to enforce
    application-specific agent tool policies.
    """
    if not isinstance(spec, PipelineSpec):
        raise TypeError("spec must be a PipelineSpec instance")
    _check_cross_slot_invariants(spec.index_profile, spec.slots)
    if spec.synthesis_model:
        _check_model_id_compatibility(spec, spec.synthesis_model, spec.judge_model)

    if spec.slots.reasoning_mode == "adk_agent":
        _canonicalize_agent_tools(
            spec.slots.agent_tools,
            spec.slots.reasoning_mode,
            allowed_agent_tools=allowed_agent_tools,
        )
        if required_agent_tools is not None:
            missing = sorted(required_agent_tools - frozenset(spec.slots.agent_tools))
            if missing:
                raise PipelineSpecError(
                    f"reasoning_mode 'adk_agent' requires tool(s) {missing} in agent_tools"
                )
        if tool_profile_requirements is not None:
            for tool in spec.slots.agent_tools:
                req_profiles = tool_profile_requirements.get(tool)
                if req_profiles is not None and spec.index_profile not in req_profiles:
                    raise PipelineSpecError(
                        f"Agent tool {tool!r} requires index_profile in {sorted(req_profiles)}, "
                        f"got '{spec.index_profile}'"
                    )
    return spec


def active_query_stages(spec: PipelineSpec) -> tuple[str, ...]:
    """Return the ordered tuple of pipeline stages executed by ``spec``."""
    if not isinstance(spec, PipelineSpec):
        raise TypeError("spec must be a PipelineSpec instance")
    armored = spec.guardrail == "model_armor"
    if spec.slots.reasoning_mode == "adk_agent":
        if armored:
            return ("query_prep", "guardrail_in", "agent_turn", "synthesize", "guardrail_out", "evaluate")
        return ("query_prep", "agent_turn", "synthesize", "evaluate")
    stages: list[str] = ["query_prep"]
    if (
        spec.index_profile in BQ_INDEX_PROFILES or spec.index_profile in SCANN_INDEX_PROFILES
    ) and spec.slots.retrieval_mode in ("vector_cosine", "hybrid_rrf"):
        stages.append("embed_query")
    stages.append("retrieve")
    if spec.index_profile == "bigquery_graphrag":
        stages.append("graph_expand")
    if spec.slots.reranker == "vertex_ranking_api":
        stages.append("rerank")
    if armored:
        stages.append("guardrail_in")
    stages.append("synthesize")
    if armored:
        stages.append("guardrail_out")
    stages.append("evaluate")
    return tuple(stages)


__all__ = [
    "BACKING_LEVEL_BY_PROFILE",
    "BQ_INDEX_PROFILES",
    "BQ_RETRIEVAL_MODES",
    "CONTEXT_ORDERS",
    "GUARDRAIL_MODES",
    "GuardrailMode",
    "INDEX_PROFILES",
    "IndexProfile",
    "MANAGED_INDEX_PROFILES",
    "MAX_CANDIDATE_K_BY_PROFILE",
    "PROFILE_LABELS",
    "PipelineSpec",
    "PipelineSpecError",
    "QUERY_TRANSFORMS",
    "QuerySlots",
    "RAG_ENGINE_GROUNDED_MODEL_ID",
    "REASONING_MODES",
    "RERANKERS",
    "RETRIEVAL_MODES",
    "SCANN_INDEX_PROFILES",
    "SCANN_RETRIEVAL_MODES",
    "TOP_K_RANGE",
    "VAIS_SUMMARY_MODEL_ID",
    "active_query_stages",
    "pipeline_id",
    "validate_pipeline_spec",
    "validate_slot_id",
]
