"""Shared ``gemini-embedding-2`` request shaping for ingestion (documents) and engines (queries).

Vertex AI ``embed_content(contents=[str, ...])`` returns one aggregated vector per list, so callers
that need distinct vectors issue one call per text. Both ``task_type`` and asymmetric retrieval
prefixes are applied so query and document spaces stay aligned.

``google.genai`` is imported lazily only inside ``embed_config`` when the ``[vertex]`` extra is used.
"""

from __future__ import annotations

from typing import Any

DOCUMENT_TASK_TYPE = "RETRIEVAL_DOCUMENT"
QUERY_TASK_TYPE = "RETRIEVAL_QUERY"
QUERY_PREFIX = "task: question answering | query: "
DOCUMENT_PREFIX = "title: none | text: "


def _require_text(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("embedding input must be a non-empty string")
    return text.strip()


def format_query_for_embedding(text: str) -> str:
    """Asymmetric retrieval query format for ``gemini-embedding-2``."""
    return QUERY_PREFIX + _require_text(text)


def format_document_for_embedding(text: str, title: str | None = None) -> str:
    """Asymmetric retrieval document format for ``gemini-embedding-2``; ``title`` defaults to ``none``."""
    if title is None:
        return DOCUMENT_PREFIX + _require_text(text)
    clean_title = " ".join(str(title).replace("|", " ").split())[:200] or "none"
    return f"title: {clean_title} | text: " + _require_text(text)


def embed_config(task_type: str) -> Any:
    """Build ``google.genai.types.EmbedContentConfig`` for ``task_type`` (lazy SDK import)."""
    if task_type not in (DOCUMENT_TASK_TYPE, QUERY_TASK_TYPE):
        raise ValueError(f"task_type must be {DOCUMENT_TASK_TYPE} or {QUERY_TASK_TYPE}, got {task_type!r}")
    try:
        from google.genai import types
    except ImportError as exc:
        raise ModuleNotFoundError(
            "embed_config requires the [vertex] extra: pip install 'rag-composer[vertex]'",
            name="google.genai",
        ) from exc
    return types.EmbedContentConfig(task_type=task_type)


def single_vector(response: Any) -> list[float]:
    """Return the single embedding of a one-content response; fail loud on aggregated or empty responses."""
    embeddings = list(getattr(response, "embeddings", None) or [])
    if len(embeddings) != 1:
        raise ValueError(f"embed_content must return exactly one embedding per call, got {len(embeddings)}")
    values = [float(v) for v in (getattr(embeddings[0], "values", None) or [])]
    if not values:
        raise ValueError("embed_content returned an empty embedding vector")
    return values


__all__ = [
    "DOCUMENT_PREFIX",
    "DOCUMENT_TASK_TYPE",
    "QUERY_PREFIX",
    "QUERY_TASK_TYPE",
    "embed_config",
    "format_document_for_embedding",
    "format_query_for_embedding",
    "single_vector",
]
