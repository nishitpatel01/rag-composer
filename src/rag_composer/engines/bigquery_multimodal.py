"""BigQuery Layout-Aware Multimodal RAG engine (hybrid RRF + heading dedup + authority context).

Pure Python stdlib at import time — zero third-party imports. Extends ``BigQueryHybridEngine``
with multimodal embedding column targeting (``embedding_multimodal``), deterministic element-intent
detection, orphan heading-stub deduplication, and authority-ordered synthesis headers (latest
amendment first, plus ``[TABLE]`` / ``[DIAGRAM transcription]`` / ``[TEXT]`` tags).

Stages: ``query_prep -> embed_query -> retrieve -> rerank -> synthesize`` (``evaluate`` is owned by
the evaluator).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import re
import time
from typing import Any, Callable, Sequence

from rag_composer.core.acl import CallerAccessContext, acl_stage_metadata
from rag_composer.core.models import (
    VALID_LAYOUT_SOURCES,
    DocumentChunk,
    EngineFlags,
    EngineResult,
    StageRecord,
    TokenUsage,
)
from rag_composer.core.pricing import PriceRegistry, rank_billed_counts
from rag_composer.core.telemetry import StageEmitter
from rag_composer.engines.bigquery_hybrid import (
    BigQueryHybridConfig,
    BigQueryHybridEngine,
    HybridCandidate,
    PreparedQuery,
    build_lexical_terms,
    prepare_query,
    row_to_candidate,
    run_hybrid_query_job,
)
from rag_composer.engines.bigquery_naive import normalize_solicitation_filter, row_get
from rag_composer.engines.common_stages import embed_query_stage, synthesize_stage
from rag_composer.engines.synthesis import SYNTHESIS_INSTRUCTION, ModelSpecLike, Synthesizer

EMBEDDING_COLUMN = "embedding_multimodal"
_MAX_CONTEXT_CHUNK_CHARS = 6000
_MAX_CANDIDATES_IN_PAYLOAD = 50
_MAX_HEADING_STUB_CHARS = 160

ELEMENT_INTENT_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "table",
        (
            "table", "rate", "rates", "price", "pricing", "cost", "clin", "matrix", "tier", "tiers",
            "hourly", "labor", "credit", "credits", "volume", "schedule", "penalty", "percentage", "fee",
        ),
    ),
    (
        "diagram",
        (
            "diagram", "topology", "architecture", "flow", "component", "components", "connected",
            "connects", "failover", "exhibit", "pep", "control plane", "network", "pipeline", "medallion",
        ),
    ),
    (
        "amendment",
        (
            "amendment", "amendments", "amend", "amended", "supersede", "supersedes", "superseded",
            "revised", "revision", "current", "latest", "effective", "updated", "change", "changed",
        ),
    ),
)

MULTIMODAL_SYNTHESIS_INSTRUCTION = (
    SYNTHESIS_INSTRUCTION
    + " Each chunk starts with an authority header. When an [AMENDMENT ...] chunk SUPERSEDES a section, the amendment's"
    " terms govern over the base document for that section — state the superseded value and the governing value."
    " [TABLE] chunks are Markdown tables (read values by row and column header). [DIAGRAM transcription] chunks list"
    " the components and connections a vision model transcribed from the diagram image."
)
L3_INSTRUCTION = MULTIMODAL_SYNTHESIS_INSTRUCTION
_ELEMENT_TAGS = {"table": "[TABLE]", "diagram": "[DIAGRAM transcription]"}
_HEADING_PREFIX_RE = re.compile(
    r"^(?:exhibit|schedule|appendix|article|section|clause|table|figure|part|contents)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class MultimodalSearch:
    """Outcome of ``search_multimodal`` / ``search_graphrag`` (measured counts + stage records)."""

    chunks: tuple[DocumentChunk, ...]
    candidates: int
    filtered_candidates: int
    embedding_tokens: int
    rank_billed_counts: int
    stage_records: tuple[StageRecord, ...]

    def stage_payload(self, stage: str) -> dict[str, Any]:
        for record in self.stage_records:
            if record.stage == stage and record.status == "completed":
                return dict(record.payload)
        return {}


@dataclass(frozen=True)
class MultimodalPreparedQuery:
    """Base prepared query augmented with detected element intents."""

    base: PreparedQuery
    element_intent: tuple[str, ...]
    intent_matches: tuple[tuple[str, tuple[str, ...]], ...]

    def payload(self) -> dict[str, Any]:
        return {
            **self.base.payload(),
            "element_intent": list(self.element_intent),
            "intent_matches": {intent: list(words) for intent, words in self.intent_matches},
        }


L3PreparedQuery = MultimodalPreparedQuery


def detect_element_intent(
    query: str,
    *,
    intent_keywords: Sequence[tuple[str, Sequence[str]]] = ELEMENT_INTENT_KEYWORDS,
) -> tuple[tuple[str, ...], tuple[tuple[str, tuple[str, ...]], ...]]:
    """Return ``(intents, matches)`` for whole-word/phrase keywords found in ``query`` (case-insensitive)."""
    lowered = " ".join(query.lower().split())
    matches: list[tuple[str, tuple[str, ...]]] = []
    for intent, words in intent_keywords:
        hit = tuple(w for w in words if re.search(rf"(?<![a-z0-9]){re.escape(w)}(?![a-z0-9])", lowered))
        if hit:
            matches.append((intent, hit))
    return tuple(i for i, _ in matches), tuple(matches)


def prepare_multimodal_query(
    query: str,
    *,
    acronym_expansions: Sequence[tuple[str, str]] = (),
    intent_keywords: Sequence[tuple[str, Sequence[str]]] = ELEMENT_INTENT_KEYWORDS,
) -> MultimodalPreparedQuery:
    """Prepare a query with optional acronym expansion and deterministic element-intent detection."""
    base = prepare_query(query, acronym_expansions=acronym_expansions)
    intents, matches = detect_element_intent(base.original, intent_keywords=intent_keywords)
    return MultimodalPreparedQuery(base=base, element_intent=intents, intent_matches=matches)


prepare_l3_query = prepare_multimodal_query


def _split_sections(value: str | None) -> tuple[str, ...]:
    return tuple(s.strip() for s in (value or "").split(",") if s.strip())


def authority_order(chunks: Sequence[DocumentChunk]) -> list[DocumentChunk]:
    """Order latest amendment first (``amendment_number`` desc, ``effective_date`` desc), then base chunks."""
    amendments = [c for c in chunks if c.amendment_number > 0]
    base = [c for c in chunks if c.amendment_number <= 0]
    amendments.sort(key=lambda c: (c.amendment_number, c.effective_date or ""), reverse=True)
    return amendments + base


def authority_header(chunk: DocumentChunk, superseded_by: tuple[int, ...] = ()) -> str:
    """Format an authority header marking amendment supersession and element type."""
    eff = f" · effective {chunk.effective_date}" if chunk.effective_date else ""
    if chunk.amendment_number > 0:
        targets = ",".join(_split_sections(chunk.amends_section)) or "UNSPECIFIED SECTION"
        head = f"[AMENDMENT {chunk.amendment_number:04d}{eff} · SUPERSEDES {targets}]"
    else:
        head = f"[BASE · {chunk.doc_type}{eff}]"
        if superseded_by:
            head = head[:-1] + " · SUPERSEDED BY AMENDMENT " + ", ".join(f"{n:04d}" for n in superseded_by) + "]"
    tag = _ELEMENT_TAGS.get(chunk.element_type, "[TEXT]")
    section = chunk.section_id or "GENERAL"
    return f"{head} {tag} {chunk.doc_name} · p.{chunk.page_number} · {section}"


def build_authority_context(
    chunks: Sequence[DocumentChunk],
) -> tuple[str, list[dict[str, Any]], dict[str, int]]:
    """Return ``(context_block, authority_headers, element_mix)`` in authority order."""
    ordered = authority_order(chunks)
    amended: dict[str, list[int]] = {}
    for c in ordered:
        for section in _split_sections(c.amends_section) if c.amendment_number > 0 else ():
            amended.setdefault(section, []).append(c.amendment_number)
    blocks: list[str] = []
    headers: list[dict[str, Any]] = []
    mix: dict[str, int] = {}
    for c in ordered:
        superseded_by = (
            tuple(sorted(set(amended.get(c.section_id or "", [])), reverse=True)) if c.amendment_number <= 0 else ()
        )
        header = authority_header(c, superseded_by)
        blocks.append(f"{header}\n{c.content[:_MAX_CONTEXT_CHUNK_CHARS]}")
        headers.append(
            {
                "chunk_id": c.chunk_id,
                "header": header,
                "amendment_number": c.amendment_number,
                "effective_date": c.effective_date,
                "supersedes": list(_split_sections(c.amends_section)) if c.amendment_number > 0 else [],
                "superseded_by": list(superseded_by),
                "element_type": c.element_type,
                "layout_source": c.layout_source,
            }
        )
        mix[c.element_type] = mix.get(c.element_type, 0) + 1
    return "\n\n".join(blocks), headers, mix


def format_chunk_with_authority_header(chunk: DocumentChunk) -> str:
    """Format a single validated ``DocumentChunk`` prefixed with its authority header."""
    if not isinstance(chunk, DocumentChunk):
        raise TypeError("chunk must be a DocumentChunk instance")
    if not chunk.content.strip():
        raise ValueError("chunk.content must be a non-empty string")
    return f"{authority_header(chunk)}\n{chunk.content}"


def candidate_summary(candidate: HybridCandidate) -> dict[str, Any]:
    return {
        **candidate.summary(),
        "element_type": candidate.chunk.element_type,
        "layout_source": candidate.chunk.layout_source,
        "bbox_source": candidate.chunk.bbox_source,
        "amendment_number": candidate.chunk.amendment_number,
        "amends_section": candidate.chunk.amends_section,
        "effective_date": candidate.chunk.effective_date,
        "doc_type": candidate.chunk.doc_type,
    }


def _norm_ws(text: str) -> str:
    return " ".join(text.split()).lower()


def _looks_like_heading_banner(raw: str) -> bool:
    stripped = raw.strip()
    if not stripped or len(stripped) > _MAX_HEADING_STUB_CHARS or "\n" in stripped:
        return False
    if stripped.endswith(":"):
        return True
    if _HEADING_PREFIX_RE.match(stripped):
        return True
    alpha = [ch for ch in stripped if ch.isalpha()]
    return len(alpha) >= 4 and (sum(1 for ch in alpha if ch.isupper()) / len(alpha)) >= 0.75


def dedupe_heading_stubs(candidates: Sequence[HybridCandidate]) -> tuple[list[HybridCandidate], int]:
    """Drop short single-line orphan heading stubs when the same ``(doc_name, page_number)`` has a richer sibling."""
    by_page: dict[tuple[str, int], list[HybridCandidate]] = {}
    for cand in candidates:
        by_page.setdefault((cand.chunk.doc_name, cand.chunk.page_number), []).append(cand)

    kept: list[HybridCandidate] = []
    dropped = 0
    for cand in candidates:
        chunk = cand.chunk
        stripped = chunk.content.strip()
        if chunk.element_type == "narrative_text" and len(stripped) <= _MAX_HEADING_STUB_CHARS and "\n" not in stripped:
            siblings = [s for s in by_page[(chunk.doc_name, chunk.page_number)] if s.chunk.chunk_id != chunk.chunk_id]
            norm_self = _norm_ws(stripped)
            subsumed = bool(norm_self) and any(
                len(s.chunk.content.strip()) > len(stripped) and norm_self in _norm_ws(s.chunk.content)
                for s in siblings
            )
            has_richer_sibling = any(
                s.chunk.element_type in ("table", "diagram")
                or len(s.chunk.content.strip()) >= max(160, len(stripped) * 2)
                for s in siblings
            )
            if subsumed or (has_richer_sibling and _looks_like_heading_banner(stripped)):
                dropped += 1
                continue
        kept.append(cand)
    return kept, dropped


def row_to_multimodal_candidate(row: Any, rrf_rank: int, *, tier_profile: str = "multimodal") -> HybridCandidate:
    """Convert an RRF row into a multimodal ``HybridCandidate`` preserving layout provenance."""
    base = row_to_candidate(row, rrf_rank, tier_profile=tier_profile)
    chunk = replace(
        base.chunk,
        layout_source=str(row_get(row, "layout_source", "") or ""),
        bbox_source=str(row_get(row, "bbox_source", "") or ""),
    )
    return replace(base, chunk=chunk)


row_to_l3_candidate = row_to_multimodal_candidate


def _resolve_layout_source(chunks: Sequence[DocumentChunk], *, default: str = "documentai_layout") -> str:
    unique = sorted({c.layout_source for c in chunks if c.layout_source})
    if not unique:
        return default
    combined = "+".join(unique)
    if combined in VALID_LAYOUT_SOURCES:
        return combined
    for candidate in unique:
        if candidate in VALID_LAYOUT_SOURCES:
            return candidate
    return default


@dataclass(frozen=True)
class BigQueryMultimodalConfig(BigQueryHybridConfig):
    """Domain-agnostic configuration for ``BigQueryMultimodalEngine``."""

    tier_profile: str = "multimodal"
    embedding_column: str = EMBEDDING_COLUMN
    dedupe_headings: bool = True
    element_intent_keywords: tuple[tuple[str, tuple[str, ...]], ...] = ELEMENT_INTENT_KEYWORDS

    def __post_init__(self) -> None:
        super().__post_init__()
        if not isinstance(self.dedupe_headings, bool):
            raise TypeError("dedupe_headings must be a boolean")
        if not isinstance(self.element_intent_keywords, tuple):
            raise TypeError("element_intent_keywords must be a tuple of (intent, keywords_tuple) pairs")
        for entry in self.element_intent_keywords:
            if (
                not isinstance(entry, tuple)
                or len(entry) != 2
                or not isinstance(entry[0], str)
                or not entry[0].strip()
                or not isinstance(entry[1], tuple)
                or not all(isinstance(w, str) and w.strip() for w in entry[1])
            ):
                raise ValueError(f"Invalid element_intent_keywords entry: {entry!r}")


class BigQueryMultimodalEngine(BigQueryHybridEngine):
    """Layout-aware multimodal hybrid RRF engine with heading dedup and authority-headed synthesis."""

    engine_id: str = "level3_multimodal"
    engine_label: str = "BigQuery Layout-Aware Multimodal RAG"
    tier_profile: str = "multimodal"
    stages: tuple[str, ...] = ("query_prep", "embed_query", "retrieve", "rerank", "synthesize", "evaluate")

    def __init__(
        self,
        config: BigQueryMultimodalConfig,
        *,
        bq_client: Any | None = None,
        genai_client: Any | None = None,
        synthesizer: Synthesizer | None = None,
        model_spec: ModelSpecLike | None = None,
        ranking_client: Any | None = None,
        pricing: PriceRegistry | None = None,
        embed_config_factory: Callable[[str], Any] | None = None,
        credentials: Any | None = None,
        registry: Any | None = None,
        token_provider: Any | None = None,
    ) -> None:
        if not isinstance(config, BigQueryMultimodalConfig):
            raise TypeError(f"config must be a BigQueryMultimodalConfig instance, got {type(config).__name__}")
        super().__init__(
            config,
            bq_client=bq_client,
            genai_client=genai_client,
            synthesizer=synthesizer,
            model_spec=model_spec,
            ranking_client=ranking_client,
            pricing=pricing,
            embed_config_factory=embed_config_factory,
            credentials=credentials,
            registry=registry,
            token_provider=token_provider,
        )
        self.config: BigQueryMultimodalConfig = config

    async def _query_prep_multimodal(self, query: str, emitter: StageEmitter) -> MultimodalPreparedQuery:
        expansions = self.config.acronym_expansions
        keywords = self.config.element_intent_keywords
        async with self.stage(
            emitter,
            "query_prep",
            label="Query preparation (acronyms + element intent)",
            service="Engine (local)",
            request={
                "query": query,
                "acronym_map": [{"term": t, "expansion": e} for t, e in expansions],
                "intent_keywords": {i: list(w) for i, w in keywords},
            },
        ) as ctx:
            prepared = prepare_multimodal_query(
                query,
                acronym_expansions=expansions,
                intent_keywords=keywords,
            )
            ctx.payload = prepared.payload()
        return prepared

    def _retrieve_payload(
        self,
        rows: list[Any],
        candidates: list[HybridCandidate],
        stats: dict[str, Any],
        *,
        deduped_heading_stubs: int = 0,
    ) -> dict[str, Any]:
        def count(attr: str) -> dict[str, int]:
            out: dict[str, int] = {}
            for c in candidates:
                key = str(getattr(c.chunk, attr) or "")
                out[key] = out.get(key, 0) + 1
            return out

        return {
            "rows_returned": len(rows),
            "candidate_k": self.config.candidate_k,
            **stats,
            "deduped_heading_stubs": deduped_heading_stubs,
            "rrf_k": self.config.rrf_k,
            "vector_k": self.config.vector_k,
            "lexical_k": self.config.lexical_k,
            "embedding_column": self.config.embedding_column,
            "with_both_ranks": sum(1 for c in candidates if c.vector_rank and c.lexical_rank),
            "element_types": count("element_type"),
            "layout_sources": count("layout_source"),
            "amendment_candidates": sum(1 for c in candidates if c.chunk.amendment_number > 0),
            "candidates": [candidate_summary(c) for c in candidates[:_MAX_CANDIDATES_IN_PAYLOAD]],
        }

    async def _retrieve_multimodal(
        self,
        vector: list[float],
        original_query: str,
        solicitation_filter: str | None,
        bq_client: Any,
        emitter: StageEmitter,
        *,
        caller_access: CallerAccessContext | None = None,
    ) -> list[HybridCandidate]:
        cleaned_filter = normalize_solicitation_filter(solicitation_filter)
        restricted = bool(caller_access is not None and caller_access.is_restricted)
        caller_groups = caller_access.effective_groups if restricted and caller_access is not None else None
        terms = build_lexical_terms(original_query)
        sql, params = self._retrieve_request(vector, terms, cleaned_filter, caller_access=caller_access)
        k = self.config.candidate_k
        async with self.stage(
            emitter,
            "retrieve",
            label=f"BigQuery VECTOR_SEARCH({self.config.embedding_column}) + SEARCH() -> RRF",
            service="BigQuery",
            request={
                "sql": sql,
                "params": params,
                "candidate_k": k,
                "embedding_column": self.config.embedding_column,
                "tier_profile": self.config.tier_profile,
                "pre_filter": {"solicitation_id": cleaned_filter},
            },
        ) as ctx:
            rows, stats = await self.blocking(
                run_hybrid_query_job,
                bq_client,
                sql,
                vector,
                terms,
                cleaned_filter,
                self.config.query_timeout_seconds,
                caller_groups=caller_groups,
            )
            raw_candidates = [
                row_to_multimodal_candidate(r, idx, tier_profile=self.config.tier_profile)
                for idx, r in enumerate(rows[:k], start=1)
            ]
            if not raw_candidates and not restricted and self.config.fail_on_empty_unrestricted:
                raise RuntimeError(f"Multimodal retrieval returned 0 rows for tier {self.config.tier_profile!r}")
            if self.config.dedupe_headings:
                candidates, deduped_stubs = dedupe_heading_stubs(raw_candidates)
            else:
                candidates, deduped_stubs = raw_candidates, 0
            payload = self._retrieve_payload(rows, candidates, stats, deduped_heading_stubs=deduped_stubs)
            if restricted:
                payload.update(
                    {**acl_stage_metadata(self.engine_id, caller_access), "acl_access_denied": len(candidates) == 0}
                )
            ctx.payload = payload
        return candidates

    async def search_multimodal(
        self,
        query: str,
        *,
        solicitation_filter: str | None = None,
        element_types: tuple[str, ...] = (),
        genai_client: Any | None = None,
        bq_client: Any | None = None,
        emitter: StageEmitter,
        caller_access: CallerAccessContext | None = None,
        top_k: int | None = None,
        rerank: bool | None = None,
    ) -> MultimodalSearch:
        """Reusable multimodal retrieval pipeline without synthesis."""
        cleaned = self.validate_query_inputs(query, solicitation_filter)
        cleaned_filter = normalize_solicitation_filter(solicitation_filter)
        bq = bq_client if bq_client is not None else self._get_bigquery_client()
        genai = genai_client if genai_client is not None else self._get_genai_client()
        prepared = prepare_multimodal_query(
            cleaned,
            acronym_expansions=self.config.acronym_expansions,
            intent_keywords=self.config.element_intent_keywords,
        )
        vector, embedding_tokens = await embed_query_stage(
            self,
            prepared.base.prepared,
            genai,
            emitter,
            model=self.config.embedding_model,
            config_factory=self._embed_config_factory,
        )
        candidates = await self._retrieve_multimodal(
            vector,
            prepared.base.original,
            cleaned_filter,
            bq,
            emitter,
            caller_access=caller_access,
        )
        kept = [c for c in candidates if not element_types or c.chunk.element_type in element_types]
        eff_top = int(top_k or self.config.rerank_top_n)
        do_rerank = self.config.use_reranker if rerank is None else bool(rerank)
        if do_rerank and kept:
            ranked = await self._rerank(prepared.base.original, kept, emitter)
            top = tuple(replace(r.candidate.chunk, score=round(r.rerank_score, 4)) for r in ranked[:eff_top])
            billed = rank_billed_counts(len(kept))
        else:
            top = tuple(c.chunk for c in kept[:eff_top])
            billed = 0
        return MultimodalSearch(
            chunks=top,
            candidates=len(candidates),
            filtered_candidates=len(kept),
            embedding_tokens=embedding_tokens,
            rank_billed_counts=billed,
            stage_records=self.stage_log_of(emitter),
        )

    async def _synthesize_multimodal(
        self,
        query: str,
        chunks: list[DocumentChunk],
        emitter: StageEmitter,
        embedding_tokens: int,
        *,
        synthesizer: Synthesizer,
        spec: ModelSpecLike,
        extra_payload: dict[str, Any] | None = None,
    ) -> tuple[str, TokenUsage]:
        context_block, headers, mix = build_authority_context(chunks)
        payload: dict[str, Any] = {
            "authority_headers": headers,
            "element_mix": mix,
            "context_order": "latest amendment first, then rerank order",
        }
        if extra_payload:
            payload.update(extra_payload)
        instruction = self.config.synthesis_instruction or MULTIMODAL_SYNTHESIS_INSTRUCTION
        return await synthesize_stage(
            self,
            spec,
            synthesizer,
            query,
            context_block,
            len(chunks),
            emitter,
            embedding_tokens,
            instruction=instruction,
            embedding_model=self.config.embedding_model,
            extra_payload=payload,
        )

    async def run_query(
        self,
        query: str,
        *,
        question_id: str | None = None,
        solicitation_filter: str | None = None,
        emitter: StageEmitter,
        caller_access: CallerAccessContext | None = None,
        synthesizer: Synthesizer | None = None,
        model_spec: ModelSpecLike | None = None,
    ) -> EngineResult:
        """Execute ``query_prep -> embed_query -> retrieve -> rerank -> authority synthesize``."""
        _ = question_id
        cleaned = self.validate_query_inputs(query, solicitation_filter)
        if caller_access is not None and not isinstance(caller_access, CallerAccessContext):
            raise TypeError("caller_access must be a CallerAccessContext or None")
        cleaned_filter = normalize_solicitation_filter(solicitation_filter)
        start = time.perf_counter()

        bq_client = self._get_bigquery_client()
        genai_client = self._get_genai_client()

        prepared = await self._query_prep_multimodal(cleaned, emitter)
        vector, embedding_tokens = await embed_query_stage(
            self,
            prepared.base.prepared,
            genai_client,
            emitter,
            model=self.config.embedding_model,
            config_factory=self._embed_config_factory,
        )
        candidates = await self._retrieve_multimodal(
            vector,
            prepared.base.original,
            cleaned_filter,
            bq_client,
            emitter,
            caller_access=caller_access,
        )
        if not candidates and caller_access is not None and caller_access.is_restricted:
            spec = self._resolve_model_spec(synthesizer=synthesizer, model_spec=model_spec)
            return await self._acl_refusal_result(
                query=cleaned,
                caller_access=caller_access,
                embedding_tokens=embedding_tokens,
                spec=spec,
                emitter=emitter,
                start_perf=start,
                layout_source="documentai_layout",
                skip_rerank_reason=f"0 authorized chunks after BigQuery RLS ({caller_access.persona_id})",
            )

        top, reranker_used, rank_cost = await self._select_top_chunks(prepared.base.original, candidates, emitter)
        synth, spec = self._resolve_synthesis(
            synthesizer=synthesizer,
            model_spec=model_spec,
            genai_client=genai_client,
        )
        answer, usage = await self._synthesize_multimodal(
            cleaned,
            top,
            emitter,
            embedding_tokens,
            synthesizer=synth,
            spec=spec,
        )
        max_cit = max(1, min(self.config.max_citations, len(top)))
        return EngineResult(
            engine_id=self.engine_id,
            engine_label=self.engine_label,
            answer=answer,
            citations=self.chunks_to_citations(top, max_citations=max_cit),
            retrieved_chunks=top,
            agent_steps=[],
            latency_ms=max(1, int((time.perf_counter() - start) * 1000)),
            cost_usd=round(self._usage_cost(usage, spec.id) + rank_cost, 8),
            stage_log=self.stage_log_of(emitter),
            usage=usage,
            flags=EngineFlags(
                reranker_used=reranker_used,
                adk_runner_used=False,
                layout_source=_resolve_layout_source(top),
            ),
        )


__all__ = [
    "BigQueryMultimodalConfig",
    "BigQueryMultimodalEngine",
    "ELEMENT_INTENT_KEYWORDS",
    "EMBEDDING_COLUMN",
    "L3PreparedQuery",
    "L3_INSTRUCTION",
    "MULTIMODAL_SYNTHESIS_INSTRUCTION",
    "MultimodalPreparedQuery",
    "MultimodalSearch",
    "authority_header",
    "authority_order",
    "build_authority_context",
    "candidate_summary",
    "dedupe_heading_stubs",
    "detect_element_intent",
    "format_chunk_with_authority_header",
    "prepare_l3_query",
    "prepare_multimodal_query",
    "row_to_l3_candidate",
    "row_to_multimodal_candidate",
]
