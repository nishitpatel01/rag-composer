"""Composable, strictly validated configuration dataclasses for ``rag_composer``.

Design invariants:
- Pure Python stdlib only — zero third-party dependencies.
- Zero ``.env`` file loading, zero repository-root path assumptions, and zero environment-variable mutations.
- Each GCP capability owns a small, immutable frozen dataclass that validates its identifiers and
  bounds eagerly in ``__post_init__``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any

from .models import _SerializableMixin

DEFAULT_GEMINI_MODEL: str = "gemini-4-neon"
DEFAULT_EMBEDDING_MODEL: str = "gemini-embedding-2"
DEFAULT_THINKING_LEVEL: str = "high"
VALID_THINKING_LEVELS: tuple[str, ...] = ("low", "medium", "high")

JUDGE_PROVIDERS: tuple[str, ...] = ("anthropic_vertex", "gemini", "vertex_genai_eval")
DEFAULT_JUDGE_PROVIDER: str = "anthropic_vertex"
DEFAULT_JUDGE_MODEL: str = "claude-opus-5-5"
DEFAULT_JUDGE_LOCATION: str = "global"
DEFAULT_JUDGE_MAX_TOKENS: int = 1024
DEFAULT_JUDGE_TIMEOUT_SECONDS: int = 60

_GCP_IDENTIFIER_RE = re.compile(r"[a-z0-9][a-z0-9._-]{0,127}")
_LOCATION_RE = re.compile(r"[a-z][a-z0-9-]{1,30}")
_REGIONAL_LOCATION_RE = re.compile(r"[a-z]+-[a-z]+[0-9]+")
_MODEL_ID_RE = re.compile(r"[a-z0-9][a-z0-9._-]{0,110}(?:@[a-z0-9._-]{1,16})?")
_SHORT_TEMPLATE_ID_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,62}")
_RESOURCE_TEMPLATE_RE = re.compile(
    r"projects/[A-Za-z0-9._-]+/locations/[a-z][a-z0-9-]{1,30}/templates/([a-zA-Z0-9][a-zA-Z0-9_-]{0,62})"
)
_VAIS_ID_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,62}")
_VAIS_MODEL_VERSION_RE = re.compile(r"[a-z0-9][a-z0-9._/@-]{0,80}")
_RAG_ENGINE_CORPUS_ID_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,62}")
_VVS2_ID_RE = re.compile(r"[a-z][a-z0-9-]{0,62}")
_DOCAI_PROCESSOR_ID_RE = re.compile(r"[a-z0-9]{1,64}")
_DOCAI_VERSION_RE = re.compile(r"[a-z0-9][a-z0-9._-]{0,127}")


def _require_bounded_int(name: str, value: Any, low: int, high: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or not (low <= value <= high):
        raise ValueError(f"{name} must be an integer between {low} and {high}, got {value!r}")


def _require_bounded_float(name: str, value: Any, low: float, high: float) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or not (low < float(value) <= high)
    ):
        raise ValueError(f"{name} must be a finite number in ({low}, {high}], got {value!r}")


def _require_regex(name: str, value: Any, pattern: re.Pattern[str], hint: str, *, allow_empty: bool = False) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, got {type(value).__name__}")
    if allow_empty and value == "":
        return
    if not value or not pattern.fullmatch(value):
        raise ValueError(f"{name} {hint}, got {value!r}")


@dataclass(frozen=True)
class GcpConfig(_SerializableMixin):
    """Core Google Cloud project, location, and default Vertex AI model settings."""

    project_id: str
    location: str = "us-central1"
    genai_location: str = "global"
    default_model: str = DEFAULT_GEMINI_MODEL
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    thinking_level: str = DEFAULT_THINKING_LEVEL
    query_timeout_seconds: int = 90

    def __post_init__(self) -> None:
        _require_regex("project_id", self.project_id, _GCP_IDENTIFIER_RE, "must be a valid GCP project id")
        _require_regex("location", self.location, _LOCATION_RE, "must be a valid GCP location (e.g. 'us-central1')")
        _require_regex(
            "genai_location", self.genai_location, _LOCATION_RE, "must be a valid Vertex GenAI location (e.g. 'global')"
        )
        _require_regex("default_model", self.default_model, _MODEL_ID_RE, "must be a valid model id")
        _require_regex("embedding_model", self.embedding_model, _MODEL_ID_RE, "must be a valid embedding model id")
        if self.thinking_level not in VALID_THINKING_LEVELS:
            raise ValueError(
                f"thinking_level must be one of {VALID_THINKING_LEVELS}, got {self.thinking_level!r}"
            )
        _require_bounded_int("query_timeout_seconds", self.query_timeout_seconds, 1, 300)


@dataclass(frozen=True)
class ModelArmorConfig(_SerializableMixin):
    """Google Cloud Model Armor regional endpoint and template configuration."""

    template_id: str = ""
    location: str = "us-central1"
    attempt_timeout_seconds: float = 10.0
    budget_seconds: float = 25.0

    def __post_init__(self) -> None:
        _require_regex("location", self.location, _LOCATION_RE, "must be a valid regional Model Armor location")
        if self.location == "global":
            raise ValueError("ModelArmorConfig.location must be regional (e.g. 'us-central1'), never 'global'")
        if not isinstance(self.template_id, str):
            raise TypeError("template_id must be a string")
        if self.template_id and not (
            _SHORT_TEMPLATE_ID_RE.fullmatch(self.template_id) or _RESOURCE_TEMPLATE_RE.fullmatch(self.template_id)
        ):
            raise ValueError(
                "template_id must be a short template id or "
                f"'projects/<project>/locations/<location>/templates/<id>', got {self.template_id!r}"
            )
        _require_bounded_float("attempt_timeout_seconds", self.attempt_timeout_seconds, 0.0, 120.0)
        _require_bounded_float("budget_seconds", self.budget_seconds, 0.0, 300.0)

    @property
    def is_configured(self) -> bool:
        """True when a template ID is configured."""
        return bool(self.template_id)

    @property
    def short_template_id(self) -> str:
        """Extract the short template ID whether configured as short ID or full resource path."""
        if not self.template_id:
            return ""
        match = _RESOURCE_TEMPLATE_RE.fullmatch(self.template_id)
        return match.group(1) if match else self.template_id


class ModelArmorConfigurationError(RuntimeError):
    """Raised when Model Armor template configuration is missing or invalid."""


@dataclass(frozen=True)
class RankingConfig(_SerializableMixin):
    """Discovery Engine Ranking API semantic reranker settings."""

    model: str = "semantic-ranker-default@latest"
    location: str = "global"
    candidate_k: int = 50
    top_n: int = 5
    timeout_seconds: int = 30

    def __post_init__(self) -> None:
        _require_regex("model", self.model, _MODEL_ID_RE, "must be a valid ranking model id")
        _require_regex("location", self.location, _LOCATION_RE, "must be a valid Discovery Engine location")
        _require_bounded_int("candidate_k", self.candidate_k, 1, 200)
        _require_bounded_int("top_n", self.top_n, 1, 100)
        if self.top_n > self.candidate_k:
            raise ValueError(f"top_n ({self.top_n}) must not exceed candidate_k ({self.candidate_k})")
        _require_bounded_int("timeout_seconds", self.timeout_seconds, 2, 120)


@dataclass(frozen=True)
class VertexSearchConfig(_SerializableMixin):
    """Vertex AI Search (Discovery Engine REST v1) datastore and search settings."""

    data_store_id: str = ""
    engine_id: str = ""
    location: str = "global"
    collection: str = "default_collection"
    serving_config: str = "default_search"
    page_size: int = 10
    max_segments: int = 3
    summary_result_count: int = 5
    summary_model_version: str = "stable"
    timeout_seconds: int = 30

    def __post_init__(self) -> None:
        _require_regex("location", self.location, _LOCATION_RE, "must be a valid Discovery Engine location")
        _require_regex(
            "data_store_id", self.data_store_id, _VAIS_ID_RE, "must be a short Discovery Engine id", allow_empty=True
        )
        _require_regex(
            "engine_id", self.engine_id, _VAIS_ID_RE, "must be a short Discovery Engine id", allow_empty=True
        )
        _require_regex("collection", self.collection, _VAIS_ID_RE, "must be a valid Discovery Engine collection id")
        _require_regex(
            "serving_config", self.serving_config, _VAIS_ID_RE, "must be a valid Discovery Engine serving config id"
        )
        _require_bounded_int("page_size", self.page_size, 1, 20)
        _require_bounded_int("max_segments", self.max_segments, 1, 10)
        _require_bounded_int("summary_result_count", self.summary_result_count, 1, 10)
        _require_regex(
            "summary_model_version",
            self.summary_model_version,
            _VAIS_MODEL_VERSION_RE,
            "must be a valid summary model version",
        )
        _require_bounded_int("timeout_seconds", self.timeout_seconds, 2, 120)


@dataclass(frozen=True)
class RagEngineConfig(_SerializableMixin):
    """Vertex AI RAG Engine regional corpus and chunking settings."""

    corpus_id: str = ""
    location: str = "us-central1"
    embedding_model: str = "text-embedding-005"
    top_k: int = 10
    chunk_size: int = 512
    chunk_overlap: int = 100
    timeout_seconds: int = 30

    def __post_init__(self) -> None:
        _require_regex(
            "location",
            self.location,
            _REGIONAL_LOCATION_RE,
            "must be a regional Vertex AI location (e.g. 'us-central1', never 'global')",
        )
        _require_regex(
            "corpus_id",
            self.corpus_id,
            _RAG_ENGINE_CORPUS_ID_RE,
            "must be a short corpus id (not a resource path)",
            allow_empty=True,
        )
        _require_regex("embedding_model", self.embedding_model, _MODEL_ID_RE, "must be a valid embedding model id")
        _require_bounded_int("top_k", self.top_k, 1, 50)
        _require_bounded_int("chunk_size", self.chunk_size, 128, 2048)
        _require_bounded_int("chunk_overlap", self.chunk_overlap, 0, 512)
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be strictly smaller than chunk_size")
        _require_bounded_int("timeout_seconds", self.timeout_seconds, 2, 120)


@dataclass(frozen=True)
class Vvs2Config(_SerializableMixin):
    """Vertex AI Vector Search 2.0 collection and dense/sparse ScaNN index settings."""

    collection_id: str = ""
    index_id: str = "dense-scann"
    location: str = "us-central1"
    top_k: int = 25
    timeout_seconds: int = 30

    def __post_init__(self) -> None:
        _require_regex(
            "location",
            self.location,
            _REGIONAL_LOCATION_RE,
            "must be a regional location (e.g. 'us-central1', never 'global')",
        )
        _require_regex(
            "collection_id",
            self.collection_id,
            _VVS2_ID_RE,
            "must match [a-z][a-z0-9-]{0,62} (or empty when unprovisioned)",
            allow_empty=True,
        )
        _require_regex("index_id", self.index_id, _VVS2_ID_RE, "must match [a-z][a-z0-9-]{0,62}")
        _require_bounded_int("top_k", self.top_k, 1, 100)
        _require_bounded_int("timeout_seconds", self.timeout_seconds, 2, 120)


@dataclass(frozen=True)
class DocAIConfig(_SerializableMixin):
    """Google Cloud Document AI Layout Parser and multimodal vision transcription settings."""

    processor_id: str = ""
    processor_version: str = ""
    location: str = "us"
    vision_model: str = DEFAULT_GEMINI_MODEL
    timeout_seconds: int = 120

    def __post_init__(self) -> None:
        _require_regex("location", self.location, _LOCATION_RE, "must be a valid Document AI location (e.g. 'us')")
        _require_regex(
            "processor_id",
            self.processor_id,
            _DOCAI_PROCESSOR_ID_RE,
            "must be a short lowercase alphanumeric processor id (<= 64 chars)",
            allow_empty=True,
        )
        _require_regex(
            "processor_version",
            self.processor_version,
            _DOCAI_VERSION_RE,
            "must be a valid processor version id",
            allow_empty=True,
        )
        _require_regex("vision_model", self.vision_model, _MODEL_ID_RE, "must be a valid model id")
        if not self.vision_model.startswith("gemini-"):
            raise ValueError(f"vision_model must be a 'gemini-*' multimodal model, got {self.vision_model!r}")
        _require_bounded_int("timeout_seconds", self.timeout_seconds, 10, 600)


@dataclass(frozen=True)
class JudgeConfig(_SerializableMixin):
    """Cross-family LLM-as-a-judge configuration."""

    provider: str = DEFAULT_JUDGE_PROVIDER
    model: str = DEFAULT_JUDGE_MODEL
    location: str = DEFAULT_JUDGE_LOCATION
    max_tokens: int = DEFAULT_JUDGE_MAX_TOKENS
    timeout_seconds: int = DEFAULT_JUDGE_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        if self.provider not in JUDGE_PROVIDERS:
            raise ValueError(f"provider must be one of {JUDGE_PROVIDERS}, got {self.provider!r}")
        _require_regex("model", self.model, _MODEL_ID_RE, "must be a valid publisher model id")
        if self.provider == "anthropic_vertex" and not self.model.startswith("claude-"):
            raise ValueError(f"provider='anthropic_vertex' requires a 'claude-*' model, got {self.model!r}")
        if self.provider == "gemini" and not self.model.startswith("gemini-"):
            raise ValueError(f"provider='gemini' requires a 'gemini-*' model, got {self.model!r}")
        _require_regex("location", self.location, _GCP_IDENTIFIER_RE, "must be a valid GCP location")
        _require_bounded_int("max_tokens", self.max_tokens, 64, 8192)
        _require_bounded_int("timeout_seconds", self.timeout_seconds, 5, 120)

    def validate_distinct_from(self, *synthesis_models: str) -> None:
        """Raise ``ValueError`` if the judge model matches any synthesis model (no self-grading)."""
        normalized = {m.strip() for m in synthesis_models if isinstance(m, str) and m.strip()}
        if self.model in normalized:
            raise ValueError(
                f"Judge model '{self.model}' must differ from synthesis model(s) {sorted(normalized)}: "
                "a model must not grade its own answers"
            )


__all__ = [
    "DEFAULT_EMBEDDING_MODEL",
    "DEFAULT_GEMINI_MODEL",
    "DEFAULT_JUDGE_LOCATION",
    "DEFAULT_JUDGE_MAX_TOKENS",
    "DEFAULT_JUDGE_MODEL",
    "DEFAULT_JUDGE_PROVIDER",
    "DEFAULT_JUDGE_TIMEOUT_SECONDS",
    "DEFAULT_THINKING_LEVEL",
    "DocAIConfig",
    "GcpConfig",
    "JUDGE_PROVIDERS",
    "JudgeConfig",
    "ModelArmorConfig",
    "ModelArmorConfigurationError",
    "RagEngineConfig",
    "RankingConfig",
    "VALID_THINKING_LEVELS",
    "VertexSearchConfig",
    "Vvs2Config",
]
