# rag-composer

Composable, measured, enterprise-grade RAG primitives, guardrails, evaluation, and async HTTP/2 Google Cloud clients for Python 3.11+.

`rag-composer` separates zero-dependency RAG domain primitives (ACLs, pipeline specifications, deterministic TCO modeling, AST-safe agent tools, redacted run recordings, and Battle Score / leaderboard aggregation) from optional Google Cloud REST and SDK extras so every service pays only for what it uses.

## Installation & Optional Extras

The base package installs with **zero third-party runtime dependencies**:

```bash
pip install rag-composer
```

Install optional extras as needed:

| Extra | Command | Includes | Purpose |
| :--- | :--- | :--- | :--- |
| Base (core) | `pip install rag-composer` | Python 3.11+ stdlib only | `core` (models, telemetry, pricing, configs, ACLs, `PipelineSpec`, TCO), `tools` (AST calculator, claim verifier, thread-safe ledger), `recording` (redaction, codec, filesystem store), `evaluation.scoring` & `evaluation.leaderboard` |
| `[gcp-rest]` | `pip install "rag-composer[gcp-rest]"` | `httpx[http2]`, `google-auth[requests]` | Scoped HTTP/2 `ClientRegistry`, `ModelArmorClient`, `RankingClient`, `DiscoveryEngineClient`, `VertexRagClient`, `VectorSearchV2Client`, `DocumentAILayoutClient`, `AnthropicVertexClient`, `VertexEvalClient` |
| `[vertex]` | `pip install "rag-composer[vertex]"` | `[gcp-rest]` + `google-genai` | `GeminiJudge` and Vertex Gemini SDK integration |
| `[bigquery]` | `pip install "rag-composer[bigquery]"` | `[vertex]` + `google-cloud-bigquery` | `BigQueryNaiveEngine`, `BigQueryHybridEngine`, `BigQueryMultimodalEngine`, `BigQueryGraphRagEngine` (ISO GQL) |
| `[pgvector]` | `pip install "rag-composer[pgvector]"` | `[vertex]` + `psycopg[binary]`, `psycopg-pool` | Transaction-safe `RlsConnectionPool` (`autocommit=False`, `min_size=0`, `open=False`), `CloudSQLPgvectorEngine` (`halfvec`), `AlloyDBScannEngine` |
| `[adk]` | `pip install "rag-composer[adk]"` | `[vertex]` + `google-adk` | Pluggable `AgenticRAGEngine`, `AgentRuntime`, and closure-pinned `AgentToolRegistry` |
| `[pdf]` | `pip install "rag-composer[pdf]"` | `pymupdf` | Local PDF text/layout extraction |
| `[all]` | `pip install "rag-composer[all]"` | `[bigquery,pgvector,adk,pdf]` | All optional extras combined |

## Quickstart

### 1. Zero-Dependency Core: ACLs, `PipelineSpec`, TCO & Redacted Recordings

Works immediately with `pip install rag-composer` and loads zero third-party packages:

```python
from pathlib import Path
from rag_composer import (
    AclPersona,
    AclPolicy,
    EngineResult,
    PipelineSpec,
    QuerySlots,
    RecordingStore,
    Redactor,
    TcoWorkload,
    TokenUsage,
    build_recording,
    estimate_enterprise_tco,
    pipeline_id,
)

# 1. Fail-closed, narrowing-only document ACL resolution (ceiling & persona)
policy = AclPolicy.from_personas(
    allowed_groups=("public", "finance", "legal"),
    personas=(
        AclPersona("analyst", "Finance Analyst", groups=("public", "finance")),
        AclPersona("executive", "Executive", groups=("public", "finance", "legal")),
    ),
)
ctx = policy.resolve("executive", ceiling_groups=("public", "finance"))
assert ctx.effective_groups == ("finance", "public")  # never escalates above ceiling

# 2. Validated composable RAG recipe with deterministic pipeline_id
spec = PipelineSpec(
    index_profile="hybrid",
    slots=QuerySlots(
        query_transform="acronym_plus_intent",
        retrieval_mode="hybrid_rrf",
        candidate_k=40,
        top_k=8,
        reranker="vertex_ranking_api",
        context_order="authority_amendment_first",
        reasoning_mode="single_pass",
    ),
    guardrail="model_armor",
)
recipe_id = pipeline_id(spec)

# 3. Pure deterministic GCP RAG TCO & serverless-vs-ScaNN crossover modeling
estimate = estimate_enterprise_tco(
    TcoWorkload(
        data_gravity="bigquery_warehouse",
        monthly_queries=250_000,
        corpus_pages=25_000,
    )
)
print(estimate.recommended_level_id, estimate.crossover.regime)

# 4. Redacted, provenance-stamped run recording
result = EngineResult(
    engine_id=recipe_id,
    engine_label=spec.summary_label(),
    answer="Net payment terms are 45 days.",
    citations=[],
    retrieved_chunks=[],
    agent_steps=[],
    latency_ms=820,
    cost_usd=0.0031,
    usage=TokenUsage(prompt_tokens=1200, output_tokens=140, model="gemini-4-neon"),
)
recording = build_recording(
    engine_id=recipe_id,
    question_id="q01",
    query="What are the net payment terms?",
    run_id="run-001",
    events=[{"event": "stage_end", "t_rel_ms": 820, "stage": "synthesize"}],
    result=result,
    synthesis_model="gemini-4-neon",
    judge_model="claude-sonnet-4-6",
    redactor=Redactor({"my-internal-project": "${GCP_PROJECT_ID}"}),
)
store = RecordingStore(Path("./recordings"))
store.save(recording)
```

### 2. Async HTTP/2 `ClientRegistry` & `ModelArmorClient` (`[gcp-rest]`)

`ClientRegistry` manages scoped sync (`with`) and async (`async with`) HTTP/2 connection pools with deterministic teardown and zero module-global clients:

```python
import asyncio
from rag_composer import ClientRegistry, ModelArmorClient


async def screen_request() -> None:
    async with ClientRegistry(
        project_id="your-gcp-project",
        location="us-central1",
    ) as registry:
        armor = ModelArmorClient(
            template_id="your-model-armor-template",
            registry=registry,
        )

        # Screen incoming user prompt via Google Cloud Model Armor REST v1
        prompt_outcome = await armor.sanitize_user_prompt_async(
            "Summarize the active vendor SLA clauses."
        )
        if prompt_outcome.matched:
            print("Blocked prompt:", prompt_outcome.matched_filters)
            return

        # Screen retrieved chunks in bounded concurrency waves (deterministic lowest-index match)
        chunks = ["Clause 4.1: 99.9% uptime SLA.", "Clause 4.2: Quarterly credit schedule."]
        chunk_outcome = await armor.screen_chunks_async(chunks, max_concurrency=3)
        print("Chunks blocked:", chunk_outcome.blocked, "waves:", chunk_outcome.waves_executed)


asyncio.run(screen_request())
```

### 3. Managed Evaluation with `VertexEvalClient` & `battle_score` (`[gcp-rest]`)

Evaluate groundedness, QA relevance, and fulfillment concurrently via Vertex AI GenAI Evaluation (`:evaluateInstances`), then compute a composite 0–100 `battle_score`:

```python
import asyncio
from rag_composer import ClientRegistry, VertexEvalClient, battle_score


async def score_answer() -> None:
    async with ClientRegistry(
        project_id="your-gcp-project",
        location="us-central1",
    ) as registry:
        evaluator = VertexEvalClient(registry=registry)
        eval_result = await evaluator.evaluate_async(
            query="What is the SLA uptime commitment?",
            context="Clause 4.1 guarantees 99.9% monthly service uptime.",
            candidate_answer="The agreement guarantees 99.9% monthly uptime under Clause 4.1.",
        )

        breakdown = battle_score(
            eval_result.metrics,
            latency_ms=1_450,
            cost_usd=0.0042,
            judge_cost_usd=eval_result.eval_cost_usd,
        )
        print(f"Battle Score: {breakdown.battle_score}/100 (efficiency={breakdown.efficiency:.2f})")


asyncio.run(score_answer())
```

### 4. Composable, RLS-Pooled & Agentic Engines (`v0.2.0`)

`rag_composer.engines` ships lazy-loaded, domain-agnostic engines (`BaseRAGEngine` subclasses) across BigQuery (`[bigquery]`), Cloud SQL `pgvector` / AlloyDB ScaNN (`[pgvector]`), Vertex AI Search / RAG Engine / Vector Search 2.0 (`[gcp-rest]`/`[vertex]`), `ComposableRAGEngine`, `ReplayRAGEngine` (zero-dep), and a pluggable Google ADK `AgenticRAGEngine` (`[adk]`):

```python
from rag_composer import (
    AgentToolRegistry,
    AgenticConfig,
    AgenticRAGEngine,
    ComposableRAGEngine,
    PipelineSpec,
    PostgresPoolConfig,
    QuerySlots,
    RetrieverRegistry,
    RlsConnectionPool,
)

# 1. Transaction-scoped PostgreSQL RLS pool (open=False, min_size=0, autocommit=False enforced)
pool = RlsConnectionPool(
    PostgresPoolConfig(conninfo="postgresql://user@host/db", rls_setting_name="app.caller_groups")
)

# 2. Composable RAG engine with pluggable retriever registry & Model Armor guardrails
retrievers = RetrieverRegistry()
# retrievers.register("hybrid", my_hybrid_retriever)
spec = PipelineSpec(
    index_profile="hybrid",
    slots=QuerySlots(
        query_transform="none",
        retrieval_mode="hybrid_rrf",
        candidate_k=20,
        top_k=5,
        reranker="none",
        context_order="score_order",
        reasoning_mode="single_pass",
    ),
)
engine = ComposableRAGEngine(spec=spec, retrievers=retrievers)

# 3. Pluggable ADK agentic engine with closure-pinned caller ACLs
tools = AgentToolRegistry()
agent_engine = AgenticRAGEngine(config=AgenticConfig(project_id="your-gcp-project"), registry=tools)
```

## Architecture Principles

- **Zero-dependency core**: `rag_composer.core`, `rag_composer.tools`, `rag_composer.recording`, `rag_composer.evaluation.scoring`, and `rag_composer.evaluation.leaderboard` rely strictly on the Python 3.11+ standard library.
- **PEP 562 lazy top-level imports**: `import rag_composer` resolves exports lazily on first attribute access, loading zero third-party libraries at import time and keeping cold imports fast (`< 35 ms`).
- **Async-first and sync-friendly**: Every REST client and evaluation judge exposes native `async` and `sync` entrypoints backed by scoped `ClientRegistry` HTTP/2 pools — never module-global `httpx.AsyncClient` singletons.
- **Zero global `os.environ` mutations**: Authentication uses explicit `TokenProvider` callbacks, passed credentials, or scoped `google.auth.default(scopes=...)` without modifying process environment variables.
- **Fail-loud contracts**: Strict dataclass and response validation, bounded transient retries, recursive redaction assertions, and narrowing-only ACL resolution ensure errors surface immediately instead of degrading silently.

## Companion Showcase

`rag-composer` powers **`rag-arena`**, an interactive RAG architecture benchmarking and comparison showcase covering ten Google Cloud retrieval and reasoning patterns side by side.

## License

MIT License — Copyright (c) 2026 The rag-composer contributors. See [LICENSE](LICENSE) for details.
