"""Domain-agnostic composable RAG pipeline executor driven by ``PipelineSpec`` and ``QuerySlots``."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace
import importlib
import inspect
import math
import time
from types import SimpleNamespace
from typing import Any, Awaitable, Callable, Literal, Mapping, Protocol, Sequence, runtime_checkable

from rag_composer.core.acl import ARCHITECTURE_ACL_CAPABILITIES, AclEnforcementUnsupportedError, ArchitectureAclCapability, CallerAccessContext, acl_refusal_answer, acl_stage_metadata
from rag_composer.core.config import DEFAULT_GEMINI_MODEL, GcpConfig, ModelArmorConfig, ModelArmorConfigurationError, RankingConfig
from rag_composer.core.models import VALID_LAYOUT_SOURCES, DocumentChunk, EngineFlags, EngineResult, TokenUsage
from rag_composer.core.pipeline_spec import MAX_CANDIDATE_K_BY_PROFILE, TOP_K_RANGE, PipelineSpec, active_query_stages, validate_pipeline_spec
from rag_composer.core.pricing import PriceRegistry, cost_from_usage, model_armor_cost_usd, model_armor_pricing_summary, price_for_model, rank_billed_counts, rank_cost_usd
from rag_composer.core.telemetry import BaseStageEmitter, NullStageEmitter, StageEmitter
from rag_composer.engines.base import BaseRAGEngine
from rag_composer.engines.common_stages import DEFAULT_EMBEDDING_MODEL, format_context_block, synthesize_stage
from rag_composer.engines.synthesis import PROVIDER_ANTHROPIC_VERTEX, PROVIDER_VERTEX_GEMINI, SYNTHESIS_INSTRUCTION, AsyncSynthesizer, ModelSpecLike, SynthesisModelSpec, Synthesizer, build_prompt, build_synthesizer

DEFAULT_GUARDRAIL_CONCURRENCY = 3
DEFAULT_TOP_K = 5
_DEFAULT_MAX_CONTEXT_CHUNK_CHARS = 3200
_MAX_SANITIZE_TEXT_CHARS = 16_000
_MAX_RECORD_TITLE_CHARS = 200
_MAX_RECORD_CONTENT_CHARS = 3600
MODEL_ARMOR_SERVICE_LABEL = "Google Cloud Model Armor"
RANKING_SERVICE_LABEL = "Discovery Engine Ranking API"
DEFAULT_RANKING_MODEL = "semantic-ranker-default-004"

GuardrailScope = Literal["off", "input", "output", "both", "full"]
GUARDRAIL_SCOPES: tuple[str, ...] = ("off", "input", "output", "both", "full")
AGENTIC_REASONING_MODES: frozenset[str] = frozenset({"adk_agent", "agentic"})
_ELEMENT_TAGS: dict[str, str] = {"table": "[TABLE]", "diagram": "[DIAGRAM transcription]"}
AUTHORITY_SYNTHESIS_INSTRUCTION = (
    SYNTHESIS_INSTRUCTION
    + " Each chunk starts with an authority header. When an [AMENDMENT ...] chunk SUPERSEDES a section,"
    " the amendment's terms govern over the base document for that section — state both the superseded"
    " and governing values. [TABLE] chunks contain Markdown tables and [DIAGRAM transcription] chunks"
    " contain transcribed visual components and connections."
)


class RetrieverNotFoundError(KeyError):
    """Raised when no retriever is registered for a requested ``index_profile``."""

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else "RetrieverNotFoundError"


def _is_int(v: Any) -> bool: return isinstance(v, int) and not isinstance(v, bool)
def _infer_provider(model_id: str) -> str: return PROVIDER_ANTHROPIC_VERTEX if model_id.startswith("claude-") else PROVIDER_VERTEX_GEMINI


def _req_non_neg(name: str, v: Any, *, integer: bool = False) -> None:
    if integer:
        if not _is_int(v) or v < 0:
            raise ValueError(f"{name} must be an integer >= 0, got {v!r}")
    elif isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or v < 0:
        raise ValueError(f"{name} must be a finite number >= 0.0, got {v!r}")
def _req_chunks(name: str, chunks: Any) -> None:
    if not isinstance(chunks, list) or not all(isinstance(c, DocumentChunk) for c in chunks):
        raise TypeError(f"{name} must be a list of DocumentChunk instances")
def _req_type(name: str, v: Any, expected: type[Any]) -> None:
    if not isinstance(v, expected):
        raise TypeError(f"{name} must be a {expected.__name__}")


def _import_gcp_rest_attr(module_name: str, attr_name: str) -> Any:
    try:
        return getattr(importlib.import_module(module_name), attr_name)
    except ModuleNotFoundError as exc:
        if "rag-composer[gcp-rest]" in str(exc):
            raise
        raise ModuleNotFoundError(f"{attr_name} requires the [gcp-rest] extra: pip install 'rag-composer[gcp-rest]'", name=exc.name or "httpx") from exc


def _use_async_client(client: Any) -> bool:
    if getattr(client, "_async_send", None) is not None or getattr(client, "_async_client", None) is not None:
        return True
    return not any(getattr(client, a, None) is not None for a in ("_send", "_post", "_http_client"))
async def _call_client(client: Any, async_name: str, sync_name: str, *args: Any, **kwargs: Any) -> Any:
    async_fn = getattr(client, async_name, None) if _use_async_client(client) else None
    return await async_fn(*args, **kwargs) if callable(async_fn) else await asyncio.to_thread(getattr(client, sync_name), *args, **kwargs)
async def _call_maybe_async(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    if inspect.iscoroutinefunction(fn) or inspect.iscoroutinefunction(getattr(fn, "__call__", None)):
        return await fn(*args, **kwargs)
    res = await asyncio.to_thread(fn, *args, **kwargs)
    return await res if inspect.isawaitable(res) else res





@dataclass(frozen=True)
class RetrievalResult:
    """Output of a single pluggable retriever invocation."""

    chunks: list[DocumentChunk]
    payload: dict[str, Any] = field(default_factory=dict)
    embedding_tokens: int = 0
    cost_usd: float = 0.0
    flags: dict[str, Any] = field(default_factory=dict)
    service: str = ""

    def __post_init__(self) -> None:
        _req_chunks("RetrievalResult.chunks", self.chunks)
        _req_type("RetrievalResult.payload", self.payload, dict)
        _req_type("RetrievalResult.flags", self.flags, dict)
        _req_type("RetrievalResult.service", self.service, str)
        _req_non_neg("RetrievalResult.embedding_tokens", self.embedding_tokens, integer=True)
        _req_non_neg("RetrievalResult.cost_usd", self.cost_usd)


@dataclass(frozen=True)
class QueryTransformResult:
    """Output of a query transform step (rewrite, acronym expansion, HyDE, or multi-query)."""

    query: str
    metadata: dict[str, Any] = field(default_factory=dict)
    sub_queries: tuple[str, ...] = ()
    cost_usd: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.query, str) or not self.query.strip():
            raise ValueError("QueryTransformResult.query must be a non-empty string")
        _req_type("QueryTransformResult.metadata", self.metadata, dict)
        if not isinstance(self.sub_queries, tuple) or not all(isinstance(q, str) for q in self.sub_queries):
            raise TypeError("QueryTransformResult.sub_queries must be a tuple of strings")
        _req_non_neg("QueryTransformResult.cost_usd", self.cost_usd)


@dataclass(frozen=True)
class RerankResult:
    """Output of a reranker backend invocation."""

    chunks: list[DocumentChunk]
    cost_usd: float = 0.0
    model: str = ""
    service: str = RANKING_SERVICE_LABEL
    billed_counts: int = 0
    attempts: int = 1
    duration_ms: int = 0
    payload: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _req_chunks("RerankResult.chunks", self.chunks)
        _req_non_neg("RerankResult.cost_usd", self.cost_usd)
        for name in ("billed_counts", "attempts", "duration_ms"):
            _req_non_neg(f"RerankResult.{name}", getattr(self, name), integer=True)
        _req_type("RerankResult.payload", self.payload, dict)


@dataclass(frozen=True)
class GuardrailVerdict:
    """Normalized screening verdict for a prompt, retrieved chunk, or synthesized response."""

    matched: bool
    match_state: str = ""
    matched_filters: tuple[str, ...] = ()
    tokens_screened: int = 0
    duration_ms: int = 0
    cost_usd: float | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _req_type("GuardrailVerdict.matched", self.matched, bool)
        if not self.match_state:
            object.__setattr__(self, "match_state", "MATCH_FOUND" if self.matched else "NO_MATCH_FOUND")
        _req_type("GuardrailVerdict.matched_filters", self.matched_filters, tuple)
        _req_non_neg("GuardrailVerdict.tokens_screened", self.tokens_screened, integer=True)
        _req_non_neg("GuardrailVerdict.duration_ms", self.duration_ms, integer=True)
        if self.cost_usd is not None:
            _req_non_neg("GuardrailVerdict.cost_usd", self.cost_usd)

    def to_dict(self) -> dict[str, Any]:
        return {"match_state": self.match_state, "matched": self.matched, "matched_filters": list(self.matched_filters), "tokens_screened": self.tokens_screened, "latency_ms": self.duration_ms, **self.details}


@dataclass(frozen=True)
class ChunkGuardrailReport:
    """Aggregated outcome of bounded concurrent retrieved-chunk screening."""

    verdicts: tuple[GuardrailVerdict, ...]
    blocked: bool
    matched_indices: tuple[int, ...]
    chunks_screened: int
    tokens_screened: int
    duration_ms: int
    cost_usd: float | None = None


@runtime_checkable
class RetrieverFn(Protocol):
    def __call__(self, query: str, *, spec: PipelineSpec, top_k: int, solicitation_filter: str | None = None, caller_access: CallerAccessContext | None = None, emitter: StageEmitter | None = None, engine: Any = None) -> RetrievalResult | Awaitable[RetrievalResult]: ...

@runtime_checkable
class AsyncRetriever(Protocol):
    async def __call__(self, query: str, *, spec: PipelineSpec, top_k: int, solicitation_filter: str | None = None, caller_access: CallerAccessContext | None = None, emitter: StageEmitter | None = None, engine: Any = None) -> RetrievalResult: ...

@runtime_checkable
class QueryTransformFn(Protocol):
    def __call__(self, query: str, *, spec: PipelineSpec) -> QueryTransformResult | Awaitable[QueryTransformResult]: ...

@runtime_checkable
class ContextOrderer(Protocol):
    def __call__(self, chunks: Sequence[DocumentChunk], *, query: str = "") -> list[DocumentChunk]: ...

@runtime_checkable
class GuardrailBackend(Protocol):
    location: str
    service: str
    def screen_prompt(self, text: str) -> GuardrailVerdict | Awaitable[GuardrailVerdict]: ...
    def screen_response(self, text: str, *, user_prompt: str | None = None) -> GuardrailVerdict | Awaitable[GuardrailVerdict]: ...

@runtime_checkable
class RerankerBackend(Protocol):
    model: str
    def rerank(self, query: str, chunks: Sequence[DocumentChunk], *, top_n: int) -> RerankResult | Awaitable[RerankResult]: ...

@runtime_checkable
class AgenticRunnerFn(Protocol):
    def __call__(self, query: str, *, spec: PipelineSpec, question_id: str | None = None, solicitation_filter: str | None = None, caller_access: CallerAccessContext | None = None, emitter: StageEmitter, engine: ComposableRAGEngine, prepared_query: str = "") -> EngineResult | Awaitable[EngineResult]: ...


def order_by_score(chunks: Sequence[DocumentChunk], *, query: str = "") -> list[DocumentChunk]:
    """Deterministically sort chunks by descending ``score``, breaking ties by ascending ``chunk_id``."""
    _ = query
    return sorted(chunks, key=lambda c: (-float(c.score), c.chunk_id))


def order_authority_amendment_first(chunks: Sequence[DocumentChunk], *, query: str = "") -> list[DocumentChunk]:
    """Place amendments first (``amendment_number`` desc, ``effective_date`` desc), then base chunks by score."""
    _ = query
    amendments = order_by_score([c for c in chunks if c.amendment_number > 0])
    amendments.sort(key=lambda c: (c.amendment_number, c.effective_date or ""), reverse=True)
    return amendments + order_by_score([c for c in chunks if c.amendment_number <= 0])


BUILTIN_CONTEXT_ORDERERS: dict[str, ContextOrderer] = {"score_order": order_by_score, "authority_amendment_first": order_authority_amendment_first}


def format_authority_context_block(chunks: Sequence[DocumentChunk], *, max_chunk_chars: int = _DEFAULT_MAX_CONTEXT_CHUNK_CHARS) -> tuple[str, list[dict[str, Any]], dict[str, int]]:
    """Format already-ordered chunks with amendment/base authority headers and supersession markers."""
    amended: dict[str, list[int]] = {}
    for c in chunks:
        if c.amendment_number > 0:
            for sec in (p.strip() for p in (c.amends_section or "").split(",") if p.strip()):
                amended.setdefault(sec, []).append(c.amendment_number)
    blocks: list[str] = []
    headers: list[dict[str, Any]] = []
    mix: dict[str, int] = {}
    for c in chunks:
        targets = [p.strip() for p in (c.amends_section or "").split(",") if p.strip()] if c.amendment_number > 0 else []
        sup = sorted(set(amended.get(c.section_id or "", [])), reverse=True) if c.amendment_number <= 0 else []
        eff = f" · effective {c.effective_date}" if c.effective_date else ""
        if c.amendment_number > 0:
            head = f"[AMENDMENT {c.amendment_number:04d}{eff} · SUPERSEDES {','.join(targets) or 'UNSPECIFIED SECTION'}]"
        else:
            head = f"[BASE · {c.doc_type}{eff}" + (f" · SUPERSEDED BY AMENDMENT {', '.join(f'{n:04d}' for n in sup)}" if sup else "") + "]"
        header = f"{head} {_ELEMENT_TAGS.get(c.element_type, '[TEXT]')} {c.doc_name} · p.{c.page_number} · {c.section_id or 'GENERAL'}"
        blocks.append(f"{header}\n{c.content.strip()[:max_chunk_chars]}")
        headers.append({"chunk_id": c.chunk_id, "header": header, "amendment_number": c.amendment_number, "effective_date": c.effective_date, "element_type": c.element_type, "layout_source": c.layout_source, "supersedes": targets, "superseded_by": sup})
        mix[c.element_type] = mix.get(c.element_type, 0) + 1
    return "\n\n".join(blocks), headers, mix


def _invoke_orderer(orderer: Callable[..., Any], chunks: Sequence[DocumentChunk], query: str) -> list[DocumentChunk]:
    try:
        params = inspect.signature(orderer).parameters
        has_q = "query" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        has_q = False
    ordered = orderer(chunks, query=query) if has_q else orderer(chunks)
    _req_chunks("ContextOrderer return value", ordered)
    return ordered


def _to_verdict(outcome: Any) -> GuardrailVerdict:
    if isinstance(outcome, GuardrailVerdict):
        return outcome
    summary_fn = getattr(outcome, "summary_dict", None)
    details = dict(summary_fn()) if callable(summary_fn) else {}
    details.setdefault("invocation_result", str(getattr(outcome, "invocation_result", "SUCCESS")))
    for key in ("match_state", "matched", "matched_filters", "tokens_screened", "latency_ms"):
        details.pop(key, None)
    return GuardrailVerdict(matched=bool(outcome.matched), match_state=str(outcome.match_state), matched_filters=tuple(outcome.matched_filters), tokens_screened=int(outcome.tokens_screened), duration_ms=int(outcome.duration_ms), details=details)


def _sum_verdict_costs(verdicts: Sequence[GuardrailVerdict]) -> float | None:
    if not verdicts:
        return 0.0
    if all(v.cost_usd is None for v in verdicts):
        return None
    return round(sum(v.cost_usd if v.cost_usd is not None else model_armor_cost_usd(v.tokens_screened) for v in verdicts), 8)


async def _screen_chunks_in_waves(chunks: Sequence[DocumentChunk], screen_one: Callable[[DocumentChunk], Awaitable[GuardrailVerdict]], *, max_concurrency: int, stop_on_match: bool) -> ChunkGuardrailReport:
    """Screen chunks in bounded concurrent waves, preserving strict ascending original chunk order."""
    if not _is_int(max_concurrency) or max_concurrency < 1:
        raise ValueError("max_concurrency must be an integer >= 1")
    if not chunks:
        return ChunkGuardrailReport((), False, (), 0, 0, 0, 0.0)
    sem = asyncio.Semaphore(max_concurrency)
    async def _guarded(chunk: DocumentChunk) -> GuardrailVerdict:
        async with sem:
            return await screen_one(chunk)
    verdicts: list[GuardrailVerdict] = []
    matched: list[int] = []
    tokens = duration_ms = 0
    for start_i in range(0, len(chunks), max_concurrency):
        wave = chunks[start_i : start_i + max_concurrency]
        t0 = time.perf_counter()
        batch = [await _guarded(wave[0])] if len(wave) == 1 else list(await asyncio.gather(*(_guarded(c) for c in wave)))
        duration_ms += max(max(0, int((time.perf_counter() - t0) * 1000)), max((v.duration_ms for v in batch), default=0))
        for offset, v in enumerate(batch):
            _req_type("GuardrailBackend verdict", v, GuardrailVerdict)
            verdicts.append(v)
            tokens += v.tokens_screened
            if v.matched:
                matched.append(start_i + offset)
        if stop_on_match and matched:
            matched = [matched[0]]
            break
    return ChunkGuardrailReport(tuple(verdicts), bool(matched), tuple(matched), len(verdicts), tokens, duration_ms, _sum_verdict_costs(verdicts))


class ModelArmorGuardrail:
    """Default ``GuardrailBackend`` adapter wrapping ``rag_composer.clients.model_armor.ModelArmorClient``."""

    service: str = MODEL_ARMOR_SERVICE_LABEL

    def __init__(self, client: Any | None = None, *, project_id: str | None = None, template_id: str = "", location: str = "us-central1", config: ModelArmorConfig | None = None, **client_kwargs: Any) -> None:
        self._client, self._config, self._client_kwargs = client, config, dict(client_kwargs)
        self._project_id = project_id.strip() if isinstance(project_id, str) else ""
        self._template_id = config.template_id if config is not None else template_id.strip()
        self.location = str(getattr(client, "location", "")) or (config.location if config else location.strip() or "us-central1")

    def ensure_configured(self) -> None:
        if self._client is None and not self._template_id:
            raise ModelArmorConfigurationError("Model Armor template_id is required when guardrails are enabled")
        if self._client is None and not self._project_id and "registry" not in self._client_kwargs:
            raise ModelArmorConfigurationError("Model Armor project_id (or client/registry) is required when guardrails are enabled")

    def _resolve_client(self) -> Any:
        if self._client is None:
            self.ensure_configured()
            cls = _import_gcp_rest_attr("rag_composer.clients.model_armor", "ModelArmorClient")
            kw = dict(self._client_kwargs)
            if self._config is not None:
                kw.setdefault("attempt_timeout_seconds", self._config.attempt_timeout_seconds)
                kw.setdefault("budget_seconds", self._config.budget_seconds)
            self._client = cls(project_id=self._project_id or None, location=self.location, template_id=self._template_id, **kw)
        return self._client
    async def screen_prompt(self, text: str) -> GuardrailVerdict:
        return _to_verdict(await _call_client(self._resolve_client(), "sanitize_user_prompt_async", "sanitize_user_prompt", text))
    async def screen_response(self, text: str, *, user_prompt: str | None = None) -> GuardrailVerdict:
        return _to_verdict(await _call_client(self._resolve_client(), "sanitize_model_response_async", "sanitize_model_response", text, user_prompt=user_prompt))

    async def screen_chunks(self, chunks: Sequence[DocumentChunk], *, max_concurrency: int = DEFAULT_GUARDRAIL_CONCURRENCY, stop_on_match: bool = True) -> ChunkGuardrailReport:
        if not chunks:
            return ChunkGuardrailReport((), False, (), 0, 0, 0, 0.0)
        client = self._resolve_client()
        screen_async = getattr(client, "screen_chunks_async", None)
        if stop_on_match and _use_async_client(client) and callable(screen_async):
            out = await screen_async(chunks, max_concurrency=max_concurrency)
            matched = (int(out.matched_index),) if out.matched_index is not None else ()
            return ChunkGuardrailReport(tuple(_to_verdict(o) for o in out.outcomes), bool(out.blocked), matched, int(out.chunks_screened), int(out.tokens_screened), int(out.duration_ms), None)
        return await _screen_chunks_in_waves(chunks, lambda c: self.screen_prompt(c.content[:_MAX_SANITIZE_TEXT_CHARS]), max_concurrency=max_concurrency, stop_on_match=stop_on_match)


class RankingClientReranker:
    """Default ``RerankerBackend`` adapter wrapping ``rag_composer.clients.ranking.RankingClient``."""

    service: str = RANKING_SERVICE_LABEL

    def __init__(self, client: Any | None = None, *, project_id: str | None = None, model: str | None = None, config: RankingConfig | None = None, pricing: PriceRegistry | None = None, **client_kwargs: Any) -> None:
        self._client, self._config, self._pricing, self._client_kwargs = client, config, pricing, dict(client_kwargs)
        self._project_id = project_id.strip() if isinstance(project_id, str) else ""
        self.model = (model.strip() if isinstance(model, str) and model.strip() else "") or str(getattr(client, "model", "") or "") or (config.model if config else DEFAULT_RANKING_MODEL)

    def _resolve_client(self) -> Any:
        if self._client is None:
            cls = _import_gcp_rest_attr("rag_composer.clients.ranking", "RankingClient")
            kw = dict(self._client_kwargs)
            if self._config is not None:
                kw.setdefault("attempt_timeout_seconds", float(self._config.timeout_seconds))
                kw.setdefault("budget_seconds", float(self._config.timeout_seconds))
            self._client = cls(project_id=self._project_id or None, model=self.model, **kw)
            self.model = str(getattr(self._client, "model", self.model))
        return self._client

    def _build_records(self, chunks: Sequence[DocumentChunk]) -> list[Any]:
        try:
            mk: Callable[[str, str, str], Any] | None = _import_gcp_rest_attr("rag_composer.clients.ranking", "make_record")
        except ModuleNotFoundError:
            mk = None
        def _one(c: DocumentChunk) -> Any:
            title = f"{c.doc_name} {c.section_id}" if c.section_id else c.doc_name
            if mk is not None:
                return mk(c.chunk_id, title, c.content)
            ct, body = " ".join(title.split())[:_MAX_RECORD_TITLE_CHARS], c.content.strip()
            tr = body[:_MAX_RECORD_CONTENT_CHARS]
            return SimpleNamespace(id=c.chunk_id, title=ct, content=tr, content_truncated=len(body) > _MAX_RECORD_CONTENT_CHARS, to_body=lambda: {"id": c.chunk_id, "title": ct, "content": tr})
        return [_one(c) for c in chunks]

    async def rerank(self, query: str, chunks: Sequence[DocumentChunk], *, top_n: int) -> RerankResult:
        if not chunks:
            return RerankResult(chunks=[], model=self.model, service=self.service)
        eff_n = min(max(1, int(top_n)), len(chunks))
        client = self._resolve_client()
        records = self._build_records(chunks)
        resp = await _call_client(client, "rank_async", "rank", query, records, eff_n)
        by_id = {c.chunk_id: c for c in chunks}
        ranked: list[DocumentChunk] = []
        summary: list[dict[str, Any]] = []
        for rank_idx, (cid, score) in enumerate(resp.scores, start=1):
            if (chunk := by_id.get(cid)) is None:
                raise ValueError(f"Reranker returned unknown chunk_id {cid!r}")
            rounded = round(float(score), 4)
            ranked.append(replace(chunk, score=rounded))
            summary.append({"chunk_id": cid, "rerank_rank": rank_idx, "rerank_score": rounded})
        billed = rank_billed_counts(len(records))
        cost = self._pricing.rank_cost_usd(billed) if self._pricing is not None else rank_cost_usd(billed)
        return RerankResult(chunks=ranked[:eff_n], cost_usd=cost, model=self.model, service=self.service, billed_counts=billed, attempts=int(getattr(resp, "attempts", 1)), duration_ms=int(getattr(resp, "duration_ms", 0)), payload={"results": summary})


class RetrieverRegistry:
    """Registry mapping ``index_profile`` identifiers to pluggable ``RetrieverFn`` callables."""

    def __init__(self, initial: Mapping[str, RetrieverFn] | None = None) -> None:
        self._entries: dict[str, tuple[RetrieverFn, bool]] = {}
        if initial is not None:
            _req_type("initial", initial, Mapping)
            for profile, fn in initial.items():
                self.register(profile, fn)

    def register(self, index_profile: str, retriever: RetrieverFn, *, emits_stages: bool = False, overwrite: bool = True) -> RetrieverRegistry:
        if not isinstance(index_profile, str) or not index_profile.strip():
            raise ValueError("index_profile must be a non-empty string")
        if not callable(retriever):
            raise TypeError(f"retriever for '{index_profile}' must be callable")
        key = index_profile.strip()
        if not overwrite and key in self._entries:
            raise ValueError(f"Retriever already registered for index_profile '{key}'")
        self._entries[key] = (retriever, bool(emits_stages))
        return self

    def _lookup(self, profile: str) -> tuple[RetrieverFn, bool]:
        entry = self._entries.get(profile.strip() if isinstance(profile, str) else "")
        if entry is None:
            raise RetrieverNotFoundError(f"No retriever registered for index_profile {profile!r}; registered profiles: {sorted(self._entries)}")
        return entry

    def unregister(self, index_profile: str) -> None:
        self._lookup(index_profile)
        del self._entries[index_profile.strip()]
    def get(self, index_profile: str) -> RetrieverFn: return self._lookup(index_profile)[0]
    def emits_stages(self, index_profile: str) -> bool: return self._lookup(index_profile)[1]
    def profiles(self) -> tuple[str, ...]: return tuple(self._entries.keys())
    def copy(self) -> RetrieverRegistry:
        clone = RetrieverRegistry()
        clone._entries = dict(self._entries)
        return clone
    def __contains__(self, index_profile: object) -> bool: return isinstance(index_profile, str) and index_profile.strip() in self._entries
    def __len__(self) -> int: return len(self._entries)


@dataclass(frozen=True)
class ComposableEngineConfig:
    """Immutable configuration for ``ComposableRAGEngine`` (zero global settings or ``.env`` state)."""

    max_guardrail_concurrency: int = DEFAULT_GUARDRAIL_CONCURRENCY
    default_top_k: int = DEFAULT_TOP_K
    pricing: PriceRegistry | None = None
    synthesis_instruction: str | None = None
    authority_synthesis_instruction: str | None = None
    block_on_guardrail_match: bool = True
    drop_flagged_chunks: bool = False
    guardrail_mode: GuardrailScope | None = None
    fail_on_empty_unrestricted: bool = False
    max_context_chunk_chars: int = _DEFAULT_MAX_CONTEXT_CHUNK_CHARS
    embedding_model: str = ""
    gcp: GcpConfig | None = None
    model_armor: ModelArmorConfig | None = None
    ranking: RankingConfig | None = None
    acl_capabilities: Mapping[str, ArchitectureAclCapability] | None = None
    allowed_agent_tools: frozenset[str] | None = None
    required_agent_tools: frozenset[str] | None = None
    tool_profile_requirements: Mapping[str, frozenset[str]] | None = None
    engine_id: str | None = None
    engine_label: str | None = None

    def __post_init__(self) -> None:
        if not _is_int(self.max_guardrail_concurrency) or self.max_guardrail_concurrency < 1:
            raise ValueError("max_guardrail_concurrency must be an integer >= 1")
        if not _is_int(self.default_top_k) or not (TOP_K_RANGE[0] <= self.default_top_k <= TOP_K_RANGE[1]):
            raise ValueError(f"default_top_k must be an integer in [{TOP_K_RANGE[0]}, {TOP_K_RANGE[1]}]")
        if self.synthesis_instruction is not None and (not isinstance(self.synthesis_instruction, str) or not self.synthesis_instruction.strip()):
            raise ValueError("synthesis_instruction must be a non-empty string or None")
        if self.authority_synthesis_instruction is not None and (not isinstance(self.authority_synthesis_instruction, str) or not self.authority_synthesis_instruction.strip()):
            raise ValueError("authority_synthesis_instruction must be a non-empty string or None")
        if self.guardrail_mode is not None and self.guardrail_mode not in GUARDRAIL_SCOPES:
            raise ValueError(f"guardrail_mode must be one of {list(GUARDRAIL_SCOPES)} or None")
        if not _is_int(self.max_context_chunk_chars) or self.max_context_chunk_chars < 1:
            raise ValueError("max_context_chunk_chars must be an integer >= 1")
        _req_type("embedding_model", self.embedding_model, str)
        for flag in ("block_on_guardrail_match", "drop_flagged_chunks", "fail_on_empty_unrestricted"):
            _req_type(flag, getattr(self, flag), bool)
        for attr, cls in (("pricing", PriceRegistry), ("gcp", GcpConfig), ("model_armor", ModelArmorConfig), ("ranking", RankingConfig)):
            if (val := getattr(self, attr)) is not None:
                _req_type(attr, val, cls)


def _resolve_stages(spec: PipelineSpec, guardrail_mode: GuardrailScope) -> tuple[str, ...]:
    base = list(active_query_stages(spec))
    if spec.guardrail == "model_armor" or guardrail_mode == "off":
        return tuple(base)
    if guardrail_mode in ("input", "both", "full") and "guardrail_in" not in base:
        base.insert(base.index("agent_turn" if "agent_turn" in base else "synthesize"), "guardrail_in")
    if guardrail_mode in ("output", "both", "full") and "guardrail_out" not in base:
        base.insert(base.index("synthesize") + 1, "guardrail_out")
    return tuple(base)


def _resolve_layout_source(chunks: Sequence[DocumentChunk], flags: Mapping[str, Any]) -> str:
    if flags.get("layout_source") is not None:
        return str(flags["layout_source"])
    unique = sorted({c.layout_source for c in chunks if c.layout_source})
    if not unique:
        return ""
    joined = "+".join(unique)
    return joined if joined in VALID_LAYOUT_SOURCES else (unique[0] if unique[0] in VALID_LAYOUT_SOURCES else "")


def _guardrail_payload(service: str, tokens: int, cost: float, latency_ms: int, calls: int, *, match_state: str, blocked: bool, matched_filters: list[str], blocked_target: str | None = None, **extra: Any) -> dict[str, Any]:
    return {**model_armor_pricing_summary(tokens), "cost_usd": cost, "service_used": service, "match_state": match_state, "blocked": blocked, "blocked_target": blocked_target, "matched_filters": matched_filters, "calls": calls, "latency_ms": max(0, latency_ms), **extra}
def _halt_msg(service: str, target: str, detail: str, *, post: bool = False) -> str:
    prefix = f"Model response withheld by {service} post-synthesis guardrail" if post else f"Synthesis halted by {service} before LLM invocation"
    return f"{prefix} (filterMatchState=MATCH_FOUND; target={target}; {detail})."
def _combined_guardrail_cost(prompt_v: GuardrailVerdict, report: ChunkGuardrailReport | None, total_tokens: int) -> float:
    if prompt_v.cost_usd is None and (report is None or report.cost_usd is None):
        return model_armor_cost_usd(total_tokens)
    p_cost = prompt_v.cost_usd if prompt_v.cost_usd is not None else model_armor_cost_usd(prompt_v.tokens_screened)
    if report is None:
        return round(p_cost, 8)
    return round(p_cost + (report.cost_usd if report.cost_usd is not None else model_armor_cost_usd(report.tokens_screened)), 8)


def _resolve_chunk_report(service: str, targets: list[DocumentChunk], prompt_v: GuardrailVerdict, report: ChunkGuardrailReport, tokens: int, cost: float, latency_ms: int, calls: int, *, drop_flagged: bool, block_on_match: bool) -> tuple[bool, str, list[DocumentChunk], dict[str, Any]]:
    if drop_flagged:
        dropped = set(report.matched_indices)
        kept = [c for i, c in enumerate(targets) if i not in dropped]
        dropped_ids = [targets[i].chunk_id for i in report.matched_indices]
        filters = sorted({f for i in report.matched_indices if i < len(report.verdicts) for f in report.verdicts[i].matched_filters})
        halt = not kept and block_on_match
        payload = _guardrail_payload(service, tokens, cost, latency_ms, calls, match_state="MATCH_FOUND", blocked=halt, matched_filters=filters, blocked_target="retrieved_chunk" if halt else None, prompt_verdict=prompt_v.to_dict(), chunks_screened=report.chunks_screened, dropped_chunk_ids=dropped_ids, dropped_chunks_count=len(dropped_ids), kept_chunks_count=len(kept))
        return halt, (_halt_msg(service, "retrieved_chunk", "all retrieved chunks were dropped") if halt else ""), ([] if halt else kept), payload
    idx = report.matched_indices[0]
    bad, cv = targets[idx], (report.verdicts[idx] if idx < len(report.verdicts) else GuardrailVerdict(True))
    filters = list(cv.matched_filters)
    payload = _guardrail_payload(service, tokens, cost, latency_ms, calls, match_state="MATCH_FOUND", blocked=block_on_match, matched_filters=filters, blocked_target="retrieved_chunk" if block_on_match else None, blocked_chunk_id=bad.chunk_id, blocked_doc_name=bad.doc_name, prompt_verdict=prompt_v.to_dict(), chunk_verdict=cv.to_dict(), chunks_screened=report.chunks_screened)
    msg = _halt_msg(service, "retrieved_chunk", f"chunk_id={bad.chunk_id}; doc={bad.doc_name}; matched_filters={', '.join(filters)}") if block_on_match else ""
    return block_on_match, msg, ([] if block_on_match else list(targets)), payload


class ComposableRAGEngine(BaseRAGEngine):
    """Modular, zero-dependency RAG pipeline executor driven by ``PipelineSpec``."""

    def __init__(self, spec: PipelineSpec, *, retrievers: RetrieverRegistry | Mapping[str, RetrieverFn] | None = None, synthesizer: Synthesizer | AsyncSynthesizer | None = None, synthesis_model: ModelSpecLike | None = None, config: ComposableEngineConfig | None = None, reranker: RerankerBackend | None = None, guardrail: GuardrailBackend | None = None, query_transform: QueryTransformFn | None = None, context_orderer: Callable[..., list[DocumentChunk]] | None = None, agentic_runner: AgenticRunnerFn | None = None) -> None:
        _req_type("spec", spec, PipelineSpec)
        cfg = ComposableEngineConfig() if config is None else config
        _req_type("config", cfg, ComposableEngineConfig)
        validate_pipeline_spec(spec, allowed_agent_tools=cfg.allowed_agent_tools, required_agent_tools=cfg.required_agent_tools, tool_profile_requirements=cfg.tool_profile_requirements)
        self.spec = spec
        self.guardrail_mode: GuardrailScope = cfg.guardrail_mode if cfg.guardrail_mode is not None else ("full" if spec.guardrail == "model_armor" else "off")
        self.engine_id, self.engine_label, self.tier_profile = cfg.engine_id or spec.pipeline_id, cfg.engine_label or spec.summary_label(), spec.index_profile
        self.stages = _resolve_stages(spec, self.guardrail_mode)
        super().__init__(config=cfg)
        self.config: ComposableEngineConfig = cfg
        self.retrievers = retrievers if isinstance(retrievers, RetrieverRegistry) else RetrieverRegistry(retrievers)
        if synthesis_model is None:
            mid = spec.synthesis_model or (cfg.gcp.default_model if cfg.gcp else DEFAULT_GEMINI_MODEL)
            synthesis_model = synthesizer.spec if synthesizer is not None else SynthesisModelSpec(id=mid, provider=_infer_provider(mid), location=cfg.gcp.genai_location if cfg.gcp else "global")
        self.synthesis_model: ModelSpecLike = synthesis_model
        self._synthesizer, self._reranker, self._guardrail = synthesizer, reranker, guardrail
        self._query_transform, self._context_orderer, self._agentic_runner = query_transform, context_orderer, agentic_runner
        self._acl_capabilities = cfg.acl_capabilities if cfg.acl_capabilities is not None else ARCHITECTURE_ACL_CAPABILITIES

    @property
    def _embedding_model(self) -> str:
        return self.config.embedding_model or (self.config.gcp.embedding_model if self.config.gcp else "") or DEFAULT_EMBEDDING_MODEL
    def _acl_cap(self) -> tuple[str, ArchitectureAclCapability | None]:
        return (self.spec.index_profile, self._acl_capabilities[self.spec.index_profile]) if self.spec.index_profile in self._acl_capabilities else (self.spec.backing_level_id, self._acl_capabilities.get(self.spec.backing_level_id))
    def _get_reranker(self) -> RerankerBackend:
        if self._reranker is None:
            self._reranker = RankingClientReranker(project_id=self.config.gcp.project_id if self.config.gcp else None, config=self.config.ranking, pricing=self.config.pricing)
        return self._reranker
    def _get_guardrail(self) -> GuardrailBackend:
        if self._guardrail is None:
            self._guardrail = ModelArmorGuardrail(project_id=self.config.gcp.project_id if self.config.gcp else None, config=self.config.model_armor)
        return self._guardrail

    def _usage_cost(self, usage: TokenUsage) -> float:
        gen = usage.prompt_tokens + usage.output_tokens + usage.thinking_tokens
        if gen == 0 and usage.embedding_tokens == 0:
            return 0.0
        pricing = self.config.pricing
        if gen == 0:
            card = pricing.get(usage.embedding_model) if pricing is not None else price_for_model(usage.embedding_model)
            return round((usage.embedding_tokens / 1_000_000.0) * card.input_usd_per_1m, 8)
        return pricing.cost_from_usage(usage, self.synthesis_model.id) if pricing is not None else cost_from_usage(usage, self.synthesis_model.id)

    def _effective_top_k(self, top_k: int | None) -> int:
        if top_k is None:
            return self.spec.slots.top_k
        if not _is_int(top_k) or not (TOP_K_RANGE[0] <= top_k <= TOP_K_RANGE[1]):
            raise ValueError(f"top_k must be an integer in [{TOP_K_RANGE[0]}, {TOP_K_RANGE[1]}], got {top_k!r}")
        return top_k
    def _halted_result(self, answer: str, *, emb_tokens: int, extra_cost: float, reranked: bool, layout: str, start: float, emitter: StageEmitter) -> EngineResult:
        usage = TokenUsage(embedding_tokens=emb_tokens, model=self.synthesis_model.id, embedding_model=self._embedding_model if emb_tokens > 0 else "")
        return EngineResult(engine_id=self.engine_id, engine_label=self.engine_label, answer=answer, citations=[], retrieved_chunks=[], agent_steps=[], latency_ms=max(1, int((time.perf_counter() - start) * 1000)), cost_usd=round(self._usage_cost(usage) + extra_cost, 8), stage_log=self.stage_log_of(emitter), usage=usage, flags=EngineFlags(reranker_used=reranked, adk_runner_used=False, layout_source=layout))
    async def _skip_if_declared(self, emitter: StageEmitter, stage_id: str, reason: str) -> None:
        if stage_id in self.stages:
            await emitter.skipped(stage_id, reason=reason)

    async def _check_acl_supported(self, caller_access: CallerAccessContext | None, query: str, emitter: StageEmitter) -> None:
        if caller_access is None or not caller_access.is_restricted:
            return
        level_id, cap = self._acl_cap()
        if cap is not None and cap.supports_chunk_acl:
            return
        note = cap.honest_note if cap is not None else "No chunk-level ACL capability declared for this profile."
        exc = AclEnforcementUnsupportedError(f"Profile '{self.spec.index_profile}' does not support per-document chunk ACL enforcement (persona '{caller_access.persona_id}'): {note}")
        if "retrieve" in self.stages:
            async with self.stage(emitter, "retrieve", label=f"Retrieve ({self.spec.index_profile})", service="ACL Policy (local)", request={"query": query, **acl_stage_metadata(level_id, caller_access, capabilities=self._acl_capabilities)}):
                raise exc
        raise exc

    async def _ensure_guardrail_ready(self, emitter: StageEmitter) -> None:
        if self.guardrail_mode == "off":
            return
        backend = self._get_guardrail()
        ensure_fn = getattr(backend, "ensure_configured", None)
        if not callable(ensure_fn):
            return
        try:
            ensure_fn()
        except Exception:
            stage_id = "guardrail_in" if "guardrail_in" in self.stages else "guardrail_out"
            async with self.stage(emitter, stage_id, label="Guardrail readiness check", service=backend.service, request={"location": backend.location, "configured": False}):
                ensure_fn()

    async def _run_query_prep(self, query: str, emitter: StageEmitter) -> tuple[str, float]:
        mode = self.spec.slots.query_transform
        async with self.stage(emitter, "query_prep", label=f"Query preparation ({mode})", service="Engine (local)", request={"query": query, "query_transform": mode}) as ctx:
            if self._query_transform is not None:
                out = await _call_maybe_async(self._query_transform, query, spec=self.spec)
                _req_type("QueryTransformFn return value", out, QueryTransformResult)
                prepared = out.query.strip()
                payload: dict[str, Any] = {"original_query": query, "prepared_query": prepared, "query_transform": mode, **out.metadata}
                if out.sub_queries:
                    payload["sub_queries"] = list(out.sub_queries)
                ctx.payload = payload
                return prepared, float(out.cost_usd)
            normalized = " ".join(query.split())
            ctx.payload = {"original_query": normalized, "prepared_query": normalized, "query_transform": mode}
            return normalized, 0.0

    async def retrieve_chunks(self, query: str, *, top_k: int | None = None, solicitation_filter: str | None = None, caller_access: CallerAccessContext | None = None, emitter: StageEmitter | None = None) -> RetrievalResult:
        """Dispatch retrieval for ``self.spec.index_profile`` through ``self.retrievers``."""
        if caller_access is not None and caller_access.is_restricted:
            if emitter is not None:
                await self._check_acl_supported(caller_access, query, emitter)
            else:
                _, cap = self._acl_cap()
                if cap is None or not cap.supports_chunk_acl:
                    note = cap.honest_note if cap is not None else "No chunk-level ACL capability declared for this profile."
                    raise AclEnforcementUnsupportedError(
                        f"Profile '{self.spec.index_profile}' does not support per-document chunk ACL enforcement "
                        f"(persona '{caller_access.persona_id}'): {note}"
                    )
        cand_k = min(max(self.spec.slots.candidate_k, self._effective_top_k(top_k)), MAX_CANDIDATE_K_BY_PROFILE.get(self.spec.index_profile, 100))
        retriever = self.retrievers.get(self.spec.index_profile)
        async def _invoke() -> RetrievalResult:
            raw = await _call_maybe_async(retriever, query, spec=self.spec, top_k=cand_k, solicitation_filter=solicitation_filter, caller_access=caller_access, emitter=emitter, engine=self)
            _req_type("RetrieverFn return value", raw, RetrievalResult)
            return raw
        if self.retrievers.emits_stages(self.spec.index_profile) or emitter is None or "retrieve" not in self.stages:
            result = await _invoke()
        else:
            restricted = bool(caller_access and caller_access.is_restricted)
            acl_meta = acl_stage_metadata(self._acl_cap()[0], caller_access, capabilities=self._acl_capabilities) if restricted else {}
            req: dict[str, Any] = {"query": query, "index_profile": self.spec.index_profile, "retrieval_mode": self.spec.slots.retrieval_mode, "candidate_k": cand_k, **acl_meta}
            if solicitation_filter:
                req["solicitation_filter"] = solicitation_filter
            async with self.stage(emitter, "retrieve", label=f"Retrieve ({self.spec.index_profile} · {self.spec.slots.retrieval_mode})", service=self.spec.index_profile, request=req) as ctx:
                result = await _invoke()
                payload: dict[str, Any] = {"rows_returned": len(result.chunks), "candidate_k": cand_k, **result.payload}
                if result.service:
                    payload.setdefault("service_used", result.service)
                if restricted:
                    payload.update({**acl_meta, "acl_access_denied": len(result.chunks) == 0})
                ctx.payload = payload
        return replace(result, chunks=result.chunks[:cand_k]) if len(result.chunks) > cand_k else result

    async def _rerank_chunks(self, query: str, chunks: list[DocumentChunk], *, top_k: int, emitter: StageEmitter) -> tuple[list[DocumentChunk], float, bool]:
        if self.spec.slots.reranker == "none":
            return chunks[:top_k], 0.0, False
        if not chunks:
            await self._skip_if_declared(emitter, "rerank", "0 candidate chunks to rerank")
            return [], 0.0, False
        backend = self._get_reranker()
        service, top_n = str(getattr(backend, "service", RANKING_SERVICE_LABEL) or RANKING_SERVICE_LABEL), min(top_k, len(chunks))
        async with self.stage(emitter, "rerank", label="Semantic rerank (cross-encoder)", service=service, request={"service": service, "model": backend.model, "top_n": top_n, "records_sent": len(chunks), "query": query}) as ctx:
            result = await _call_maybe_async(backend.rerank, query, chunks, top_n=top_n)
            _req_type("RerankerBackend return value", result, RerankResult)
            ctx.payload = {"service_used": result.service or service, "model": result.model or backend.model, "candidates_in": len(chunks), "candidates_out": len(result.chunks), "rank_api_ms": result.duration_ms, "attempts": result.attempts, "billed_counts": result.billed_counts, "cost_usd": result.cost_usd, **result.payload}
        return result.chunks[:top_k], float(result.cost_usd), True

    async def _screen_input_and_chunks(self, cleaned_prompt: str, chunks: list[DocumentChunk], emitter: StageEmitter) -> tuple[bool, str, list[DocumentChunk], float]:
        if self.guardrail_mode not in ("input", "both", "full"):
            await self._skip_if_declared(emitter, "guardrail_in", f"Guardrail mode is '{self.guardrail_mode}'")
            return False, "", list(chunks), 0.0
        backend = self._get_guardrail()
        targets = list(chunks) if self.guardrail_mode == "full" else []
        req = {"service": backend.service, "location": backend.location, "method": "sanitizeUserPrompt", "guardrail_mode": self.guardrail_mode, "chunks_to_screen": len(targets), "max_concurrency": self.config.max_guardrail_concurrency}
        async with self.stage(emitter, "guardrail_in", label="Input & context guardrail", service=backend.service, request=req) as ctx:
            prompt_v = _to_verdict(await _call_maybe_async(backend.screen_prompt, cleaned_prompt))
            if prompt_v.matched and self.config.block_on_guardrail_match:
                filters = list(prompt_v.matched_filters)
                cost = prompt_v.cost_usd if prompt_v.cost_usd is not None else model_armor_cost_usd(prompt_v.tokens_screened)
                ctx.payload = _guardrail_payload(backend.service, prompt_v.tokens_screened, cost, prompt_v.duration_ms, 1, match_state="MATCH_FOUND", blocked=True, matched_filters=filters, blocked_target="user_prompt", prompt_verdict=prompt_v.to_dict(), chunks_screened=0)
                return True, _halt_msg(backend.service, "user_prompt", f"matched_filters={', '.join(filters)}"), [], cost
            report: ChunkGuardrailReport | None = None
            if targets:
                stop_on_match, fn = not self.config.drop_flagged_chunks, getattr(backend, "screen_chunks", None)
                if callable(fn):
                    report = await _call_maybe_async(fn, targets, max_concurrency=self.config.max_guardrail_concurrency, stop_on_match=stop_on_match)
                else:
                    async def _one(c: DocumentChunk) -> GuardrailVerdict:
                        return _to_verdict(await _call_maybe_async(backend.screen_prompt, c.content[:_MAX_SANITIZE_TEXT_CHARS]))
                    report = await _screen_chunks_in_waves(targets, _one, max_concurrency=self.config.max_guardrail_concurrency, stop_on_match=stop_on_match)
            tokens = prompt_v.tokens_screened + (report.tokens_screened if report else 0)
            latency_ms = prompt_v.duration_ms + (report.duration_ms if report else 0)
            calls = 1 + (report.chunks_screened if report else 0)
            total_cost = _combined_guardrail_cost(prompt_v, report, tokens)
            if report and report.blocked:
                halted, msg, kept, ctx.payload = _resolve_chunk_report(backend.service, targets, prompt_v, report, tokens, total_cost, latency_ms, calls, drop_flagged=self.config.drop_flagged_chunks, block_on_match=self.config.block_on_guardrail_match)
                return halted, msg, kept, total_cost
            ctx.payload = _guardrail_payload(backend.service, tokens, total_cost, latency_ms, calls, match_state="MATCH_FOUND" if prompt_v.matched else "NO_MATCH_FOUND", blocked=False, matched_filters=list(prompt_v.matched_filters), prompt_verdict=prompt_v.to_dict(), chunks_screened=report.chunks_screened if report else 0)
            return False, "", list(chunks), total_cost

    async def _screen_model_output(self, answer: str, cleaned_prompt: str, emitter: StageEmitter) -> tuple[bool, str, float]:
        if self.guardrail_mode not in ("output", "both", "full"):
            await self._skip_if_declared(emitter, "guardrail_out", f"Guardrail mode is '{self.guardrail_mode}'")
            return False, answer, 0.0
        backend = self._get_guardrail()
        async with self.stage(emitter, "guardrail_out", label="Output guardrail", service=backend.service, request={"service": backend.service, "location": backend.location, "method": "sanitizeModelResponse"}) as ctx:
            verdict = _to_verdict(await _call_maybe_async(backend.screen_response, answer, user_prompt=cleaned_prompt))
            filters = list(verdict.matched_filters)
            cost = verdict.cost_usd if verdict.cost_usd is not None else model_armor_cost_usd(verdict.tokens_screened)
            blocked = verdict.matched and self.config.block_on_guardrail_match
            ctx.payload = _guardrail_payload(backend.service, verdict.tokens_screened, cost, verdict.duration_ms, 1, match_state=verdict.match_state, blocked=blocked, matched_filters=filters, blocked_target="model_response" if blocked else None, response_verdict=verdict.to_dict())
            return (True, _halt_msg(backend.service, "model_response", f"matched_filters={', '.join(filters)}", post=True), cost) if blocked else (False, answer, cost)

    async def _synthesize_chunks(self, query: str, chunks: list[DocumentChunk], emitter: StageEmitter, emb_tokens: int) -> tuple[str, TokenUsage]:
        if self._synthesizer is None:
            synth_kwargs: dict[str, Any] = {"project_id": self.config.gcp.project_id if self.config.gcp else None}
            if self.config.gcp is not None and self.synthesis_model.provider == PROVIDER_VERTEX_GEMINI:
                synth_kwargs["thinking_level"] = self.config.gcp.thinking_level
            self._synthesizer = build_synthesizer(self.synthesis_model, **synth_kwargs)
        synthesizer, order_name = self._synthesizer, self.spec.slots.context_order
        if order_name == "authority_amendment_first":
            block, headers, mix = format_authority_context_block(chunks, max_chunk_chars=self.config.max_context_chunk_chars)
            instruction, extra = self.config.authority_synthesis_instruction or AUTHORITY_SYNTHESIS_INSTRUCTION, {"context_order": order_name, "authority_headers": headers, "element_mix": mix}
        else:
            block, instruction, extra = format_context_block(chunks, max_chunk_chars=self.config.max_context_chunk_chars), self.config.synthesis_instruction, {"context_order": order_name}
        inner_client = getattr(synthesizer, "_client", None)
        prefer_async = isinstance(synthesizer, AsyncSynthesizer) and (
            not isinstance(synthesizer, Synthesizer)
            or _use_async_client(synthesizer)
            and (inner_client is None or _use_async_client(inner_client))
        )
        if not prefer_async and isinstance(synthesizer, Synthesizer):
            return await synthesize_stage(self, self.synthesis_model, synthesizer, query, block, len(chunks), emitter, emb_tokens, instruction=instruction, embedding_model=self._embedding_model, extra_payload=extra)
        prompt = build_prompt(block, query, instruction) if instruction else build_prompt(block, query)
        async with self.stage(emitter, "synthesize", label="Answer synthesis", service=f"Vertex AI · {self.synthesis_model.label or self.synthesis_model.id}", request=synthesizer.request_summary(prompt, len(chunks))) as ctx:
            out = await synthesizer.generate_async(prompt)
            usage = TokenUsage(prompt_tokens=out.prompt_tokens, output_tokens=out.output_tokens, thinking_tokens=out.thinking_tokens, embedding_tokens=emb_tokens, model=self.synthesis_model.id, embedding_model=self._embedding_model)
            ctx.payload = {"model": self.synthesis_model.id, "provider": self.synthesis_model.provider, "prompt_tokens": usage.prompt_tokens, "output_tokens": usage.output_tokens, "thinking_tokens": usage.thinking_tokens, "stop_reason": out.stop_reason, "response_id": out.response_id, "attempts": out.attempts, "answer": out.answer, **extra}
            if getattr(synthesizer, "thinking_level", None) is not None:
                ctx.payload["thinking_level"] = synthesizer.thinking_level
        return out.answer, usage

    async def _acl_zero_result(self, *, cleaned: str, caller_access: CallerAccessContext, emb_tokens: int, base_cost: float, layout: str, start: float, emitter: StageEmitter) -> EngineResult:
        await self._skip_if_declared(emitter, "rerank", f"0 authorized chunks after ACL filtering ({caller_access.persona_id})")
        await self._skip_if_declared(emitter, "guardrail_in", "0 authorized chunks after ACL filtering")
        refusal, acl_meta = acl_refusal_answer(caller_access, cleaned), acl_stage_metadata(self._acl_cap()[0], caller_access, capabilities=self._acl_capabilities)
        async with self.stage(emitter, "synthesize", label="Row-level security refusal (0 authorized chunks)", service="ACL Policy (local)", request={"query": cleaned, "context_chunks": 0, **acl_meta}) as ctx:
            ctx.payload = {"model": self.synthesis_model.id, "answer": refusal, "prompt_tokens": 0, "output_tokens": 0, "acl_access_denied": True, **acl_meta}
        await self._skip_if_declared(emitter, "guardrail_out", "Deterministic ACL refusal (no synthesized LLM output)")
        return self._halted_result(refusal, emb_tokens=emb_tokens, extra_cost=base_cost, reranked=False, layout=layout, start=start, emitter=emitter)

    def _agentic_runner_halted(self, raw: EngineResult, emitter: StageEmitter) -> tuple[bool, bool]:
        """Return ``(blocked_by_guardrail, guardrail_out_recorded)`` from result and emitter stage logs."""
        records = (*raw.stage_log, *self.stage_log_of(emitter))
        blocked = any(
            r.stage in ("agent_turn", "guardrail_in")
            and isinstance(r.payload, Mapping)
            and r.payload.get("blocked") is True
            for r in records
        )
        guardrail_out_done = any(r.stage == "guardrail_out" and r.status in ("completed", "skipped") for r in records)
        return blocked, guardrail_out_done

    async def _screen_agentic_chunks(self, chunks: list[DocumentChunk], emitter: StageEmitter) -> tuple[bool, str, list[DocumentChunk], float]:
        if self.guardrail_mode != "full" or not chunks:
            return False, "", list(chunks), 0.0
        backend = self._get_guardrail()
        targets = list(chunks)
        req = {"service": backend.service, "location": backend.location, "method": "sanitizeUserPrompt", "guardrail_mode": self.guardrail_mode, "chunks_to_screen": len(targets), "max_concurrency": self.config.max_guardrail_concurrency}
        async with self.stage(emitter, "guardrail_in", label="Retrieved context guardrail (agentic)", service=backend.service, request=req) as ctx:
            stop_on_match, fn = not self.config.drop_flagged_chunks, getattr(backend, "screen_chunks", None)
            if callable(fn):
                report = await _call_maybe_async(fn, targets, max_concurrency=self.config.max_guardrail_concurrency, stop_on_match=stop_on_match)
            else:
                async def _one(c: DocumentChunk) -> GuardrailVerdict:
                    return _to_verdict(await _call_maybe_async(backend.screen_prompt, c.content[:_MAX_SANITIZE_TEXT_CHARS]))
                report = await _screen_chunks_in_waves(targets, _one, max_concurrency=self.config.max_guardrail_concurrency, stop_on_match=stop_on_match)
            cost = report.cost_usd if report.cost_usd is not None else model_armor_cost_usd(report.tokens_screened)
            if report.blocked:
                halted, msg, kept, payload = _resolve_chunk_report(backend.service, targets, GuardrailVerdict(False), report, report.tokens_screened, cost, report.duration_ms, report.chunks_screened, drop_flagged=self.config.drop_flagged_chunks, block_on_match=self.config.block_on_guardrail_match)
                payload.pop("prompt_verdict", None)
                ctx.payload = payload
                return halted, msg, kept, cost
            ctx.payload = _guardrail_payload(backend.service, report.tokens_screened, cost, report.duration_ms, report.chunks_screened, match_state="NO_MATCH_FOUND", blocked=False, matched_filters=[], chunks_screened=report.chunks_screened)
            return False, "", targets, cost

    async def _run_agentic(self, cleaned: str, *, question_id: str | None, solicitation_filter: str | None, caller_access: CallerAccessContext | None, start: float, emitter: StageEmitter) -> EngineResult:
        if self._agentic_runner is None:
            raise ValueError(f"reasoning_mode '{self.spec.slots.reasoning_mode}' requires an agentic_runner hook")
        prepared, transform_cost = await self._run_query_prep(cleaned, emitter)
        blocked_in, blocked_answer, _, in_cost = await self._screen_input_and_chunks(cleaned, [], emitter)
        if blocked_in:
            await self._skip_if_declared(emitter, "agent_turn", "Halted by guardrail (MATCH_FOUND on user prompt)")
            await emitter.skipped("synthesize", reason="Halted by guardrail (MATCH_FOUND before agent loop)")
            await self._skip_if_declared(emitter, "guardrail_out", "Agent loop skipped due to pre-synthesis guardrail block")
            return self._halted_result(blocked_answer, emb_tokens=0, extra_cost=transform_cost + in_cost, reranked=False, layout="", start=start, emitter=emitter)
        raw = await _call_maybe_async(self._agentic_runner, cleaned, spec=self.spec, question_id=question_id, solicitation_filter=solicitation_filter, caller_access=caller_access, emitter=emitter, engine=self, prepared_query=prepared)
        _req_type("AgenticRunnerFn return value", raw, EngineResult)
        runner_blocked, guardrail_out_done = self._agentic_runner_halted(raw, emitter)
        if runner_blocked:
            if not guardrail_out_done:
                await self._skip_if_declared(emitter, "guardrail_out", "Output guardrail skipped due to agentic guardrail block")
            return EngineResult(engine_id=self.engine_id, engine_label=self.engine_label, answer=raw.answer, citations=[], retrieved_chunks=[], agent_steps=list(raw.agent_steps), latency_ms=max(raw.latency_ms, 1, int((time.perf_counter() - start) * 1000)), cost_usd=round(raw.cost_usd + transform_cost + in_cost, 8), stage_log=self.stage_log_of(emitter), usage=raw.usage, flags=replace(raw.flags, adk_runner_used=True))
        blocked_chunks, blocked_chunk_answer, safe_chunks, chunk_cost = await self._screen_agentic_chunks(list(raw.retrieved_chunks), emitter)
        if blocked_chunks:
            if not guardrail_out_done:
                await self._skip_if_declared(emitter, "guardrail_out", "Output guardrail skipped due to retrieved-chunk guardrail block")
            return EngineResult(engine_id=self.engine_id, engine_label=self.engine_label, answer=blocked_chunk_answer, citations=[], retrieved_chunks=[], agent_steps=list(raw.agent_steps), latency_ms=max(raw.latency_ms, 1, int((time.perf_counter() - start) * 1000)), cost_usd=round(raw.cost_usd + transform_cost + in_cost + chunk_cost, 8), stage_log=self.stage_log_of(emitter), usage=raw.usage, flags=replace(raw.flags, adk_runner_used=True))
        safe_ids = {c.chunk_id for c in safe_chunks}
        kept_citations = [c for c in raw.citations if c.chunk_id in safe_ids] if len(safe_chunks) < len(raw.retrieved_chunks) else list(raw.citations)
        if guardrail_out_done:
            blocked_out, final_answer, out_cost = False, raw.answer, 0.0
        else:
            blocked_out, final_answer, out_cost = await self._screen_model_output(raw.answer, cleaned, emitter)
        return EngineResult(engine_id=self.engine_id, engine_label=self.engine_label, answer=final_answer, citations=[] if blocked_out else kept_citations, retrieved_chunks=[] if blocked_out else safe_chunks, agent_steps=list(raw.agent_steps), latency_ms=max(raw.latency_ms, 1, int((time.perf_counter() - start) * 1000)), cost_usd=round(raw.cost_usd + transform_cost + in_cost + chunk_cost + out_cost, 8), stage_log=self.stage_log_of(emitter), usage=raw.usage, flags=replace(raw.flags, adk_runner_used=True))

    async def run_query(self, query: str, *, question_id: str | None = None, solicitation_filter: str | None = None, emitter: StageEmitter | None = None, caller_access: CallerAccessContext | None = None, top_k: int | None = None) -> EngineResult:
        """Execute ``self.spec`` end-to-end across all configured stages with structured telemetry."""
        cleaned = self.validate_query_inputs(query, solicitation_filter)
        if caller_access is not None:
            _req_type("caller_access", caller_access, CallerAccessContext)
        resolved_top_k = self._effective_top_k(top_k)
        active_emitter: StageEmitter = NullStageEmitter(run_id=question_id or "run", engine=self.engine_id) if emitter is None else emitter
        _req_type("emitter", active_emitter, BaseStageEmitter)
        start = time.perf_counter()
        await self._check_acl_supported(caller_access, cleaned, active_emitter)
        await self._ensure_guardrail_ready(active_emitter)
        if self.spec.slots.reasoning_mode in AGENTIC_REASONING_MODES:
            return await self._run_agentic(cleaned, question_id=question_id, solicitation_filter=solicitation_filter, caller_access=caller_access, start=start, emitter=active_emitter)

        prepared, transform_cost = await self._run_query_prep(cleaned, active_emitter)
        retrieval = await self.retrieve_chunks(prepared, top_k=resolved_top_k, solicitation_filter=solicitation_filter, caller_access=caller_access, emitter=active_emitter)
        base_cost, layout = transform_cost + float(retrieval.cost_usd), _resolve_layout_source(retrieval.chunks, retrieval.flags)
        if not retrieval.chunks:
            if caller_access is not None and caller_access.is_restricted:
                return await self._acl_zero_result(cleaned=cleaned, caller_access=caller_access, emb_tokens=retrieval.embedding_tokens, base_cost=base_cost, layout=layout, start=start, emitter=active_emitter)
            if self.config.fail_on_empty_unrestricted:
                raise RuntimeError(f"{self.spec.slots.retrieval_mode} retrieval returned 0 chunks for profile '{self.spec.index_profile}'")

        selected, rank_cost, reranked_flag = await self._rerank_chunks(cleaned, retrieval.chunks, top_k=resolved_top_k, emitter=active_emitter)
        ordered = _invoke_orderer(self._context_orderer or BUILTIN_CONTEXT_ORDERERS[self.spec.slots.context_order], selected, cleaned)
        blocked_in, blocked_answer, safe_chunks, in_cost = await self._screen_input_and_chunks(cleaned, ordered, active_emitter)
        if blocked_in:
            await active_emitter.skipped("synthesize", reason="Halted by guardrail (MATCH_FOUND before synthesis)")
            await self._skip_if_declared(active_emitter, "guardrail_out", "Synthesis skipped due to pre-synthesis guardrail block")
            return self._halted_result(blocked_answer, emb_tokens=retrieval.embedding_tokens, extra_cost=base_cost + rank_cost + in_cost, reranked=reranked_flag, layout=layout, start=start, emitter=active_emitter)

        answer, usage = await self._synthesize_chunks(cleaned, safe_chunks, active_emitter, retrieval.embedding_tokens)
        blocked_out, final_answer, out_cost = await self._screen_model_output(answer, cleaned, active_emitter)
        citations = self.chunks_to_citations(safe_chunks, max_citations=min(len(safe_chunks), 50)) if (safe_chunks and not blocked_out) else []
        return EngineResult(engine_id=self.engine_id, engine_label=self.engine_label, answer=final_answer, citations=citations, retrieved_chunks=[] if blocked_out else safe_chunks, agent_steps=[], latency_ms=max(1, int((time.perf_counter() - start) * 1000)), cost_usd=round(self._usage_cost(usage) + base_cost + rank_cost + in_cost + out_cost, 8), stage_log=self.stage_log_of(active_emitter), usage=usage, flags=EngineFlags(reranker_used=reranked_flag, adk_runner_used=False, layout_source=_resolve_layout_source(safe_chunks, retrieval.flags) or layout))


__all__ = [
    "AGENTIC_REASONING_MODES", "AUTHORITY_SYNTHESIS_INSTRUCTION", "BUILTIN_CONTEXT_ORDERERS",
    "DEFAULT_GUARDRAIL_CONCURRENCY", "DEFAULT_RANKING_MODEL", "DEFAULT_TOP_K", "GUARDRAIL_SCOPES",
    "MODEL_ARMOR_SERVICE_LABEL", "RANKING_SERVICE_LABEL", "AgenticRunnerFn", "AsyncRetriever",
    "ChunkGuardrailReport", "ComposableEngineConfig", "ComposableRAGEngine", "ContextOrderer",
    "GuardrailBackend", "GuardrailScope", "GuardrailVerdict", "ModelArmorGuardrail",
    "QueryTransformFn", "QueryTransformResult", "RankingClientReranker", "RerankResult",
    "RerankerBackend", "RetrievalResult", "RetrieverFn", "RetrieverNotFoundError", "RetrieverRegistry",
    "format_authority_context_block", "order_authority_amendment_first", "order_by_score",
]
