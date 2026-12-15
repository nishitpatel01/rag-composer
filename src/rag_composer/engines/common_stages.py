"""Shared measured stage helpers (query embedding, context formatting, and answer synthesis).

Pure Python stdlib only; each helper opens its stage through ``engine.stage`` (so the stage id
must be declared in ``engine.stages``) and runs blocking SDK calls via ``engine.blocking``.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

from rag_composer.core.models import DocumentChunk, TokenUsage
from rag_composer.core.telemetry import StageEmitter
from rag_composer.engines.embeddings import QUERY_TASK_TYPE, embed_config, format_query_for_embedding, single_vector
from rag_composer.engines.synthesis import (
    GeminiSynthesizer,
    ModelSpecLike,
    Synthesizer,
    build_prompt,
)

DEFAULT_EMBEDDING_MODEL = "gemini-embedding-2"
_MAX_CHUNK_CONTEXT_CHARS = 3200


def embedding_token_count(embed_response: Any) -> int | None:
    """Read ``embeddings[0].statistics.token_count`` when the SDK returns it."""
    embeddings = getattr(embed_response, "embeddings", None) or []
    stats = getattr(embeddings[0], "statistics", None) if embeddings else None
    count = getattr(stats, "token_count", None) if stats is not None else None
    return int(count) if isinstance(count, (int, float)) else None


def format_context_block(
    chunks: Sequence[DocumentChunk],
    *,
    max_chunk_chars: int = _MAX_CHUNK_CONTEXT_CHARS,
    include_metadata: bool = True,
) -> str:
    """Format retrieved chunks into a deterministic, bounded text block for grounded synthesis."""
    parts: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        body = chunk.content.strip()[:max_chunk_chars]
        if include_metadata:
            header = f"[{idx}] doc={chunk.doc_name} page={chunk.page_number}"
            if chunk.section_id:
                header += f" section={chunk.section_id}"
            parts.append(f"{header}\n{body}")
        else:
            parts.append(body)
    return "\n\n---\n\n".join(parts)


async def embed_query_stage(
    engine: Any,
    prepared: str,
    genai_client: Any,
    emitter: StageEmitter,
    model: str | None = None,
    *,
    config_factory: Callable[[str], Any] = embed_config,
) -> tuple[list[float], int]:
    """Embed ``prepared`` with asymmetric ``RETRIEVAL_QUERY`` framing and emit ``embed_query``."""
    resolved_model = model or getattr(getattr(engine, "config", None), "embedding_model", None) or DEFAULT_EMBEDDING_MODEL
    contents = format_query_for_embedding(prepared)
    async with engine.stage(
        emitter,
        "embed_query",
        label="Query embedding",
        service=f"Vertex AI · {resolved_model}",
        request={
            "model": resolved_model,
            "contents": contents,
            "task_type": QUERY_TASK_TYPE,
            "method": "models.embed_content",
        },
    ) as ctx:
        resp = await engine.blocking(
            genai_client.models.embed_content,
            model=resolved_model,
            contents=contents,
            config=config_factory(QUERY_TASK_TYPE),
        )
        vector = single_vector(resp)
        token_count = embedding_token_count(resp)
        ctx.payload = {
            "model": resolved_model,
            "dimensions": len(vector),
            "token_count": token_count,
            "task_type": QUERY_TASK_TYPE,
        }
    return vector, token_count or 0


async def synthesize_stage(
    engine: Any,
    spec: ModelSpecLike,
    synthesizer: Synthesizer,
    query: str,
    context_block: str,
    context_chunks: int,
    emitter: StageEmitter,
    embedding_tokens: int,
    *,
    instruction: str | None = None,
    embedding_model: str | None = None,
    extra_payload: dict[str, Any] | None = None,
) -> tuple[str, TokenUsage]:
    """Execute grounded answer synthesis with ``synthesizer`` and emit the ``synthesize`` stage."""
    prompt = build_prompt(context_block, query, instruction) if instruction else build_prompt(context_block, query)
    resolved_embedding_model = (
        embedding_model
        or getattr(getattr(engine, "config", None), "embedding_model", None)
        or DEFAULT_EMBEDDING_MODEL
    )
    async with engine.stage(
        emitter,
        "synthesize",
        label="Answer synthesis",
        service=f"Vertex AI · {spec.label or spec.id}",
        request=synthesizer.request_summary(prompt, context_chunks),
    ) as ctx:
        out = await engine.blocking(synthesizer.generate, prompt)
        usage = TokenUsage(
            prompt_tokens=out.prompt_tokens,
            output_tokens=out.output_tokens,
            thinking_tokens=out.thinking_tokens,
            embedding_tokens=embedding_tokens,
            model=spec.id,
            embedding_model=resolved_embedding_model,
        )
        ctx.payload = {
            "model": spec.id,
            "provider": spec.provider,
            "prompt_tokens": usage.prompt_tokens,
            "output_tokens": usage.output_tokens,
            "thinking_tokens": usage.thinking_tokens,
            "stop_reason": out.stop_reason,
            "response_id": out.response_id,
            "attempts": out.attempts,
            "answer": out.answer,
        }
        if isinstance(synthesizer, GeminiSynthesizer):
            ctx.payload["thinking_level"] = synthesizer.thinking_level
        if extra_payload:
            ctx.payload.update(extra_payload)
    return out.answer, usage


__all__ = [
    "DEFAULT_EMBEDDING_MODEL",
    "embed_query_stage",
    "embedding_token_count",
    "format_context_block",
    "synthesize_stage",
]
