"""Offline unit tests for ``rag_composer.engines.postgres_pool`` and ``rag_composer.engines.postgres``."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from rag_composer.core.acl import CallerAccessContext
from rag_composer.core.pricing import ModelPrice, PriceRegistry, cost_from_usage, rank_cost_usd
from rag_composer.core.telemetry import RecordingStageEmitter
from rag_composer.engines.postgres import (
    ALLOYDB_LAYOUT_SOURCE,
    CLOUDSQL_LAYOUT_SOURCE,
    AlloyDBScannConfig,
    AlloyDBScannEngine,
    CloudSQLPgvectorConfig,
    CloudSQLPgvectorEngine,
    apply_rank_scores,
    build_alloydb_hybrid_search_sql,
    build_alloydb_scann_ddl,
    build_alloydb_vector_search_sql,
    build_cloudsql_hybrid_search_sql,
    build_cloudsql_pgvector_ddl,
    build_cloudsql_vector_search_sql,
    format_pgvector_literal,
    prepare_query,
    validate_pg_identifier,
)
from rag_composer.engines.postgres_pool import (
    REDACTED_CONNINFO,
    PostgresPoolConfig,
    RlsConnectionPool,
    format_caller_groups_setting,
    redact_conninfo,
    validate_rls_setting_name,
)
from rag_composer.engines.synthesis import GeminiSynthesizer, SynthesisModelSpec

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SECRET_PASS = "TopSecretPgPass99"
SECRET_DSN = f"postgresql://app_user:{SECRET_PASS}@127.0.0.1:15432/rag_db"
SECRET_KV_CONNINFO = f"host=127.0.0.1 port=5432 dbname=rag_db user=app_user password={SECRET_PASS}"

_ROW_COLUMNS = (
    "chunk_id",
    "doc_name",
    "solicitation_id",
    "doc_type",
    "page_number",
    "section_id",
    "content",
    "element_type",
    "amendment_number",
    "effective_date",
    "amends_section",
    "bbox_json",
    "vec_distance",
    "vec_rank",
    "lex_score",
    "lex_rank",
    "rrf_score",
)


def _sample_row(
    chunk_id: str,
    *,
    doc_name: str = "handbook.pdf",
    scope_id: str = "DOC-100",
    section_id: str = "2.1",
    content: str = "Standard SLA target is 99.9 percent uptime.",
    page_number: int = 1,
    bbox_json: Any = None,
    vec_distance: float = 0.12,
    vec_rank: int | None = 1,
    lex_score: float | None = 0.75,
    lex_rank: int | None = 1,
    rrf_score: float = 0.032,
) -> dict[str, Any]:
    return {
        "chunk_id": chunk_id,
        "doc_name": doc_name,
        "solicitation_id": scope_id,
        "doc_type": "POLICY",
        "page_number": page_number,
        "section_id": section_id,
        "content": content,
        "element_type": "narrative_text",
        "amendment_number": 0,
        "effective_date": "2026-01-15",
        "amends_section": None,
        "bbox_json": bbox_json if bbox_json is not None else {"page": page_number, "x0": 0.1, "y0": 0.2, "x1": 0.8, "y1": 0.4},
        "vec_distance": vec_distance,
        "vec_rank": vec_rank,
        "lex_score": lex_score,
        "lex_rank": lex_rank,
        "rrf_score": rrf_score,
    }


class _FakeCursor:
    def __init__(self, conn: _FakeConn) -> None:
        self._conn = conn
        self._rows: list[tuple[Any, ...]] = []
        self.description: list[Any] = []

    def __enter__(self) -> _FakeCursor:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def execute(self, sql: str, params: Any = None) -> None:
        if not self._conn.in_tx and self._conn.implicit_tx and self._conn.autocommit is False:
            self._conn.in_tx = True
        self._conn.executed.append((sql, params, self._conn.in_tx))
        if self._conn.fail_on_select and "FROM " in sql and "set_config" not in sql:
            raise RuntimeError(self._conn.fail_on_select)
        norm = " ".join(sql.strip().lower().split())
        if norm.startswith("select set_config(%s, %s, true)"):
            assert self._conn.in_tx, "set_config(..., true) must execute inside an explicit transaction"
            key, val = params
            self._conn.tx_local[str(key)] = str(val)
            self._conn.set_config_calls.append((str(key), str(val), True, self._conn.in_tx))
            self._rows = [(val,)]
            self.description = [SimpleNamespace(name="set_config")]
            return
        if norm.startswith("select set_config('statement_timeout', %s, true)"):
            assert self._conn.in_tx
            (val,) = params
            self._conn.tx_local["statement_timeout"] = str(val)
            self._conn.set_config_calls.append(("statement_timeout", str(val), True, self._conn.in_tx))
            self._rows = [(val,)]
            self.description = [SimpleNamespace(name="set_config")]
            return
        if norm.startswith("select set_config('"):
            assert self._conn.in_tx
            key = norm.split("'", 2)[1]
            (val,) = params
            self._conn.tx_local[key] = str(val)
            self._conn.set_config_calls.append((key, str(val), True, self._conn.in_tx))
            self._rows = [(val,)]
            self.description = [SimpleNamespace(name="set_config")]
            return
        if norm.startswith("set local "):
            assert self._conn.in_tx
            self._rows = []
            self.description = []
            return
        self.description = [SimpleNamespace(name=col) for col in _ROW_COLUMNS]
        self._rows = [tuple(row.get(col) for col in _ROW_COLUMNS) for row in self._conn.seed_rows]

    def fetchall(self) -> list[tuple[Any, ...]]:
        return list(self._rows)


class _FakeConn:
    """Simulates a psycopg 3 connection with transaction-local GUC reset on commit/rollback."""

    def __init__(
        self,
        seed_rows: list[dict[str, Any]] | None = None,
        *,
        autocommit: Any = False,
        fail_on_select: str | None = None,
        include_transaction_ctx: bool = True,
    ) -> None:
        self.seed_rows = list(seed_rows or [])
        self.autocommit = autocommit
        self.fail_on_select = fail_on_select
        self.in_tx = False
        self.tx_local: dict[str, str] = {}
        self.executed: list[tuple[str, Any, bool]] = []
        self.set_config_calls: list[tuple[str, str, bool, bool]] = []
        self.committed = 0
        self.rolled_back = 0
        self.tx_entered = 0
        self.closed = False
        self.implicit_tx = not include_transaction_ctx
        if not include_transaction_ctx:
            self.transaction = None  # type: ignore[assignment]

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self)

    @contextmanager
    def transaction(self) -> Iterator[None]:
        self.tx_entered += 1
        self.in_tx = True
        try:
            yield
        except BaseException:
            self.in_tx = False
            self.tx_local.clear()
            self.rolled_back += 1
            raise
        self.in_tx = False
        self.tx_local.clear()
        self.committed += 1

    def commit(self) -> None:
        self.in_tx = False
        self.tx_local.clear()
        self.committed += 1

    def rollback(self) -> None:
        self.in_tx = False
        self.tx_local.clear()
        self.rolled_back += 1

    def close(self) -> None:
        self.closed = True


class _SingleConnFakePool:
    """Always hands out the exact same connection object to prove zero cross-caller leakage."""

    def __init__(self, conn: _FakeConn) -> None:
        self.conn = conn
        self.open_calls = 0
        self.close_calls = 0
        self.acquire_calls = 0
        self.checked_out = False

    def open(self) -> None:
        self.open_calls += 1

    def close(self) -> None:
        self.close_calls += 1

    @contextmanager
    def connection(self, timeout: float | None = None) -> Iterator[_FakeConn]:
        _ = timeout
        self.acquire_calls += 1
        self.checked_out = True
        try:
            yield self.conn
        finally:
            self.checked_out = False

    def get_stats(self) -> dict[str, Any]:
        return {
            "pool_size": 1,
            "pool_available": 0 if self.checked_out else 1,
            "conninfo": "should-be-filtered",
        }


def _fake_genai(answer: str = "Grounded answer.", vector: list[float] | None = None, emb_tokens: int = 10) -> Any:
    vec = vector if vector is not None else [0.25, -0.5, 0.75]
    return SimpleNamespace(
        models=SimpleNamespace(
            embed_content=lambda **kw: SimpleNamespace(
                embeddings=[SimpleNamespace(values=vec, statistics=SimpleNamespace(token_count=emb_tokens))]
            ),
            generate_content=lambda **kw: SimpleNamespace(
                text=answer,
                usage_metadata=SimpleNamespace(prompt_token_count=100, candidates_token_count=40, thoughts_token_count=5),
                response_id="resp-pg-1",
                candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name="STOP"))],
            ),
        )
    )


def _fake_ranker(scores: list[tuple[str, float]]) -> Any:
    return SimpleNamespace(
        rank=lambda query, records, top_n: SimpleNamespace(
            scores=tuple(scores),
            attempts=1,
            duration_ms=12,
        )
    )


def _synthesizer(genai_client: Any, model: str = "gemini-4-neon") -> GeminiSynthesizer:
    return GeminiSynthesizer(SynthesisModelSpec(id=model, label=model), genai_client=genai_client)


def test_pool_config_validation_rejects_autocommit_and_redacts_conninfo() -> None:
    cfg = PostgresPoolConfig(conninfo=SECRET_DSN)
    assert cfg.min_size == 0
    assert cfg.max_size == 8
    assert cfg.autocommit is False
    assert SECRET_PASS not in repr(cfg)
    assert SECRET_DSN not in repr(cfg)
    assert REDACTED_CONNINFO in repr(cfg)
    dumped = cfg.to_dict()
    assert dumped["conninfo"] == REDACTED_CONNINFO
    assert SECRET_PASS not in json.dumps(dumped)
    assert cfg.model_dump() == dumped

    with pytest.raises(ValueError, match="autocommit=True"):
        PostgresPoolConfig(conninfo=SECRET_DSN, autocommit=True)
    with pytest.raises(TypeError, match="autocommit"):
        PostgresPoolConfig(conninfo=SECRET_DSN, autocommit="false")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty"):
        PostgresPoolConfig(conninfo="   ")
    with pytest.raises(ValueError, match="NUL") as nul_exc:
        PostgresPoolConfig(conninfo=f"{SECRET_DSN}\x00")
    assert SECRET_PASS not in str(nul_exc.value)
    with pytest.raises(ValueError, match="min_size"):
        PostgresPoolConfig(conninfo=SECRET_DSN, min_size=-1)
    with pytest.raises(ValueError, match="max_size"):
        PostgresPoolConfig(conninfo=SECRET_DSN, min_size=4, max_size=3)
    with pytest.raises(ValueError, match="max_size"):
        PostgresPoolConfig(conninfo=SECRET_DSN, min_size=0, max_size=0)
    with pytest.raises(ValueError, match="statement_timeout_ms"):
        PostgresPoolConfig(conninfo=SECRET_DSN, statement_timeout_ms=0)
    with pytest.raises(ValueError, match="timeout"):
        PostgresPoolConfig(conninfo=SECRET_DSN, timeout=float("nan"))

    for bad_setting in ("role", "search_path", "APP.groups", "1app.groups", "app.bad;drop", "app.a.b", ""):
        with pytest.raises(ValueError):
            PostgresPoolConfig(conninfo=SECRET_DSN, rls_setting_name=bad_setting)
    assert validate_rls_setting_name("app.caller_groups") == "app.caller_groups"


def test_rls_pool_lazy_open_factory_args_idempotent_close_and_stats() -> None:
    created: list[dict[str, Any]] = []
    conn = _FakeConn()
    inner_pool = _SingleConnFakePool(conn)

    def _factory(**kwargs: Any) -> _SingleConnFakePool:
        created.append(kwargs)
        return inner_pool

    cfg = PostgresPoolConfig(conninfo=SECRET_DSN, min_size=0, max_size=6, timeout=12.0, statement_timeout_ms=5000)
    pool = RlsConnectionPool(cfg, pool_factory=_factory)

    # Not constructed or opened yet; stats() must not trigger construction.
    assert created == []
    assert pool.is_open is False
    pre_stats = pool.stats()
    assert pre_stats["opened"] is False and pre_stats["min_size"] == 0 and created == []
    assert SECRET_PASS not in repr(pool)

    # First open() builds with open=False, min_size=0, kwargs={"autocommit": False}.
    with pool:
        pool.open()  # idempotent
        assert len(created) == 1
        assert created[0]["open"] is False
        assert created[0]["min_size"] == 0
        assert created[0]["max_size"] == 6
        assert created[0]["kwargs"] == {"autocommit": False}
        assert inner_pool.open_calls == 1
        stats = pool.stats()
        assert stats["opened"] is True and stats["pool_size"] == 1
        assert "conninfo" not in stats

    # Idempotent & thread-safe close().
    assert inner_pool.close_calls == 1
    assert pool.is_closed is True
    pool.close()
    assert inner_pool.close_calls == 1

    # Re-opening a closed pool fails loudly.
    with pytest.raises(RuntimeError, match="closed"):
        pool.open()

    # Closing an unopened pool does not import psycopg_pool.
    with patch.dict("sys.modules", {"psycopg_pool": None}):
        unopened = RlsConnectionPool(cfg)
        unopened.close()


def test_rls_pool_thread_safe_concurrent_open_and_close() -> None:
    created_count = 0
    count_lock = threading.Lock()
    inner = _SingleConnFakePool(_FakeConn())

    def _factory(**kwargs: Any) -> _SingleConnFakePool:
        nonlocal created_count
        with count_lock:
            created_count += 1
        return inner

    pool = RlsConnectionPool(PostgresPoolConfig(conninfo=SECRET_DSN), pool_factory=_factory)
    barrier = threading.Barrier(8)
    errors: list[BaseException] = []

    def _worker() -> None:
        try:
            barrier.wait()
            pool.open()
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert created_count == 1
    assert inner.open_calls == 1
    pool.close()
    pool.close()
    assert inner.close_calls == 1


def test_rls_pool_rejects_autocommit_connection_fail_closed() -> None:
    for bad_autocommit in (True, None, 1, "false"):
        conn = _FakeConn(autocommit=bad_autocommit)
        pool = RlsConnectionPool(PostgresPoolConfig(conninfo=SECRET_DSN), pool=_SingleConnFakePool(conn))
        with pytest.raises(RuntimeError, match="autocommit=False"):
            with pool.rls_transaction(["finance"]):
                pass
        assert conn.tx_entered == 0
        assert conn.set_config_calls == []

    # Missing autocommit attribute also fails closed.
    bare_conn = SimpleNamespace(cursor=lambda: None, transaction=lambda: None)
    pool = RlsConnectionPool(PostgresPoolConfig(conninfo=SECRET_DSN), pool=_SingleConnFakePool(bare_conn))  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="autocommit=False"):
        with pool.rls_transaction(["finance"]):
            pass


def test_rls_pool_isolation_across_callers_reusing_same_connection() -> None:
    """Caller A (['finance'], raises) -> Caller B (['public']) -> Caller C ([]) reuse 1 conn with 0 leakage."""
    shared_conn = _FakeConn()
    inner = _SingleConnFakePool(shared_conn)
    pool = RlsConnectionPool(
        PostgresPoolConfig(conninfo=SECRET_DSN, statement_timeout_ms=7500),
        pool=inner,
    )

    # Caller A sets finance + tenant extra setting, then aborts with an exception -> rollback clears tx_local.
    with pytest.raises(ValueError, match="simulated caller A failure"):
        with pool.rls_transaction(["finance"], extra_settings={"app.tenant_id": "tenant-a"}) as conn_a:
            assert conn_a is shared_conn
            assert conn_a.in_tx is True
            assert conn_a.tx_local["app.caller_groups"] == "finance"
            assert conn_a.tx_local["statement_timeout"] == "7500ms"
            assert conn_a.tx_local["app.tenant_id"] == "tenant-a"
            raise ValueError("simulated caller A failure")

    assert shared_conn.rolled_back == 1
    assert shared_conn.committed == 0
    assert shared_conn.in_tx is False
    assert shared_conn.tx_local == {}

    # Caller B reuses the exact same connection; no finance or tenant-a state survives.
    with pool.rls_transaction(["public"]) as conn_b:
        assert conn_b is shared_conn
        assert conn_b.tx_local == {"app.caller_groups": "public", "statement_timeout": "7500ms"}
        assert "app.tenant_id" not in conn_b.tx_local

    assert shared_conn.committed == 1
    assert shared_conn.tx_local == {}

    # Caller C passes empty groups [] -> set_config explicitly called with "" inside the tx.
    with pool.rls_transaction([]) as conn_c:
        assert conn_c is shared_conn
        assert conn_c.tx_local == {"app.caller_groups": "", "statement_timeout": "7500ms"}

    # Caller D passes None -> also explicitly resets to "".
    with pool.rls_transaction(None) as conn_d:
        assert conn_d is shared_conn
        assert conn_d.tx_local == {"app.caller_groups": "", "statement_timeout": "7500ms"}

    assert shared_conn.committed == 3
    assert shared_conn.rolled_back == 1
    assert inner.acquire_calls == 4

    rls_calls = [c for c in shared_conn.set_config_calls if c[0] == "app.caller_groups"]
    assert rls_calls == [
        ("app.caller_groups", "finance", True, True),
        ("app.caller_groups", "public", True, True),
        ("app.caller_groups", "", True, True),
        ("app.caller_groups", "", True, True),
    ]

    # Validation guards for group injection & extra_settings overrides.
    assert format_caller_groups_setting(["public", "finance", "public"]) == "public,finance"
    for bad_groups in (["public,admin"], ["public; DROP"], [""], [" has_space"]):
        with pytest.raises(ValueError, match="Invalid RLS group"):
            with pool.rls_transaction(bad_groups):
                pass
    with pytest.raises(TypeError, match="sequence"):
        with pool.rls_transaction("finance"):  # type: ignore[arg-type]
            pass
    with pytest.raises(ValueError, match="cannot override"):
        with pool.rls_transaction(["public"], extra_settings={"app.caller_groups": "admin"}):
            pass
    with pytest.raises(ValueError, match="extra_settings key"):
        with pool.rls_transaction(["public"], extra_settings={"role": "postgres"}):
            pass


def test_rls_pool_redacts_conninfo_in_factory_and_connection_errors() -> None:
    def _boom_factory(**kwargs: Any) -> Any:
        raise OSError(f"cannot connect using {SECRET_DSN} and {SECRET_KV_CONNINFO}")

    pool = RlsConnectionPool(PostgresPoolConfig(conninfo=SECRET_DSN), pool_factory=_boom_factory)
    with pytest.raises(RuntimeError) as exc_info:
        pool.open()
    msg = str(exc_info.value)
    assert SECRET_PASS not in msg
    assert SECRET_DSN not in msg
    assert exc_info.value.__cause__ is None

    # Direct redaction helper scrubs project IDs, synthetic project numbers, DSNs, and key=value passwords.
    redacted = redact_conninfo(
        f"fail {SECRET_DSN} projects/example-secret-proj {'projects/' + '123456789012'} password='inlineSecretValue'",
        SECRET_DSN,
        project_id="example-secret-proj",
    )
    assert SECRET_PASS not in redacted
    assert "example-secret-proj" not in redacted
    assert "123456789012" not in redacted
    assert "inlineSecretValue" not in redacted
    assert "${GCP_PROJECT_ID}" in redacted
    assert "projects/${GCP_PROJECT_NUMBER}" in redacted


def test_sql_identifier_validation_and_injection_rejection() -> None:
    assert validate_pg_identifier("document_chunks") == "document_chunks"
    assert validate_pg_identifier("_valid_Table_2") == "_valid_Table_2"
    for bad in ("", "1bad", "chunks; DROP TABLE users;--", "public.chunks", "chunks-v3", 'a"b', "x" * 64, "a\nb"):
        with pytest.raises(ValueError, match="Unsafe PostgreSQL identifier"):
            validate_pg_identifier(bad)
        with pytest.raises(ValueError):
            build_cloudsql_pgvector_ddl(table=bad)
        with pytest.raises(ValueError):
            build_alloydb_scann_ddl(table=bad)
        with pytest.raises(ValueError):
            build_cloudsql_hybrid_search_sql(table=bad, query_vector=[0.1], query_text="test")
        with pytest.raises(ValueError):
            build_alloydb_hybrid_search_sql(table=bad, query_vector=[0.1], query_text="test")

    with pytest.raises(ValueError):
        build_cloudsql_pgvector_ddl(schema="public; DROP", table="document_chunks")
    with pytest.raises(ValueError):
        build_alloydb_scann_ddl(default_allowed_groups=["ok,injected"])
    with pytest.raises(ValueError):
        format_pgvector_literal([])
    with pytest.raises(ValueError):
        format_pgvector_literal([0.1, float("nan")])
    with pytest.raises(ValueError):
        format_pgvector_literal([float("inf")])
    with pytest.raises(ValueError):
        format_pgvector_literal([True])  # type: ignore[list-item]
    assert format_pgvector_literal([0.125, -0.5, 0.25]) == "[0.125,-0.5,0.25]"

    # User-supplied values stay in params dict, never interpolated into SQL.
    inj_query = "rate'; DROP TABLE document_chunks;--"
    inj_filter = "DOC-1' OR '1'='1"
    sql_text, params = build_alloydb_hybrid_search_sql(
        table="document_chunks",
        schema="rag",
        query_vector=[0.1, 0.2],
        query_text=inj_query,
        solicitation_filter=inj_filter,
        caller_groups=("finance", "public"),
    )
    assert '"rag"."document_chunks"' in sql_text
    assert "DROP TABLE" not in sql_text
    assert "OR '1'='1" not in sql_text
    assert "%(query_vector)s::vector" in sql_text
    assert "%(query_text)s" in sql_text
    assert "%(solicitation_id)s" in sql_text
    assert "%(caller_groups)s::text[]" in sql_text
    assert params["query_text"] == inj_query
    assert params["solicitation_id"] == inj_filter
    assert params["caller_groups"] == ["finance", "public"]


def test_cloudsql_and_alloydb_ddl_invariants() -> None:
    cs_ddl = build_cloudsql_pgvector_ddl(table="document_chunks", vector_dim=3072, hnsw_m=16, hnsw_ef_construction=64)
    assert cs_ddl[0] == "CREATE EXTENSION IF NOT EXISTS vector;"
    cs_joined = "\n".join(cs_ddl)
    assert "halfvec(3072)" in cs_joined
    assert "ENABLE ROW LEVEL SECURITY" in cs_joined
    assert "CREATE POLICY" in cs_joined
    assert "string_to_array(current_setting('app.caller_groups', true), ',')" in cs_joined
    assert "USING hnsw (embedding halfvec_cosine_ops) WITH (m = 16, ef_construction = 64)" in cs_ddl[-1]
    assert cs_ddl[-1].startswith("CREATE INDEX IF NOT EXISTS")
    rls_idx_cs = next(i for i, s in enumerate(cs_ddl) if "CREATE POLICY" in s)
    assert rls_idx_cs < len(cs_ddl) - 1

    # AlloyDB DDL: RLS precedes the final CREATE INDEX ... USING scann so ddl[-1] is the ScaNN index.
    ad_ddl = build_alloydb_scann_ddl(table="document_chunks", vector_dim=3072, num_leaves=24)
    assert ad_ddl[0] == "CREATE EXTENSION IF NOT EXISTS vector;"
    assert ad_ddl[1] == "CREATE EXTENSION IF NOT EXISTS alloydb_scann;"
    ad_joined = "\n".join(ad_ddl)
    assert "vector(3072)" in ad_joined
    assert "ENABLE ROW LEVEL SECURITY" in ad_joined
    assert "CREATE POLICY" in ad_joined
    assert ad_ddl[-1].startswith("CREATE INDEX IF NOT EXISTS")
    assert "USING scann (embedding cosine) WITH (num_leaves = 24)" in ad_ddl[-1]
    enable_rls_idx = next(i for i, s in enumerate(ad_ddl) if "ENABLE ROW LEVEL SECURITY" in s)
    create_policy_idx = next(i for i, s in enumerate(ad_ddl) if "CREATE POLICY" in s)
    assert enable_rls_idx < create_policy_idx < len(ad_ddl) - 1

    # Vector dim & bool bounds.
    with pytest.raises(ValueError, match="vector_dim"):
        build_cloudsql_pgvector_ddl(vector_dim=4001)
    with pytest.raises(ValueError, match="vector_dim"):
        build_cloudsql_pgvector_ddl(vector_dim=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="vector_dim"):
        build_alloydb_scann_ddl(vector_dim=8193)
    with pytest.raises(ValueError, match="num_leaves"):
        build_alloydb_scann_ddl(num_leaves=0)

    # Dense-only builders omit websearch_to_tsquery and preserve ::halfvec vs ::vector casts.
    cs_dense, _ = build_cloudsql_vector_search_sql(table="document_chunks", query_vector=[0.1, 0.2])
    assert "::halfvec" in cs_dense and "websearch_to_tsquery" not in cs_dense
    ad_dense, _ = build_alloydb_vector_search_sql(table="document_chunks", query_vector=[0.1, 0.2])
    assert "::vector" in ad_dense and "websearch_to_tsquery" not in ad_dense


def test_engine_configs_redact_conninfo_and_validate() -> None:
    cs_cfg = CloudSQLPgvectorConfig(conninfo=SECRET_DSN, project_id="example-project")
    ad_cfg = AlloyDBScannConfig(conninfo=SECRET_DSN, project_id="example-project")
    for cfg in (cs_cfg, ad_cfg):
        assert SECRET_PASS not in repr(cfg)
        assert cfg.to_dict()["conninfo"] == REDACTED_CONNINFO
        assert cfg.model_dump()["conninfo"] == REDACTED_CONNINFO
        assert cfg.to_pool_config().autocommit is False

    with pytest.raises(ValueError, match="rerank_top_n"):
        CloudSQLPgvectorConfig(candidate_k=5, rerank_top_n=6)
    with pytest.raises(ValueError, match="Unsafe PostgreSQL identifier"):
        AlloyDBScannConfig(table="bad;table")

    with pytest.raises(ValueError, match="at most one"):
        CloudSQLPgvectorEngine(
            pool=RlsConnectionPool(PostgresPoolConfig(conninfo=SECRET_DSN)),
            conn_factory=lambda: _FakeConn(),
        )


async def test_cloudsql_engine_iterative_scan_dense_only_and_e2e_with_rerank() -> None:
    rows = [
        _sample_row("c1", doc_name="doc_a.pdf", content="First chunk about SLA."),
        _sample_row("c2", doc_name="doc_b.pdf", content="Second chunk about SLA target 99.9%.", vec_rank=2, lex_rank=2),
    ]
    conn = _FakeConn(rows)
    pool = RlsConnectionPool(PostgresPoolConfig(conninfo=SECRET_DSN), pool=_SingleConnFakePool(conn))
    genai = _fake_genai(answer="SLA target is 99.9% [c2].")
    ranker = _fake_ranker([("c2", 0.94), ("c1", 0.41)])
    pricing = PriceRegistry(
        {
            "gemini-4-neon": ModelPrice(model="gemini-4-neon", input_usd_per_1m=2.0, output_usd_per_1m=10.0),
            "gemini-embedding-2": ModelPrice(model="gemini-embedding-2", input_usd_per_1m=0.2),
            "discovery-engine-rank": ModelPrice(model="discovery-engine-rank", usd_per_1k_requests=1.0),
        },
        include_defaults=False,
    )
    cfg = CloudSQLPgvectorConfig(
        table="document_chunks",
        project_id="example-project",
        acronym_expansions=(("SLA", "Service Level Agreement"),),
        rerank_top_n=2,
    )
    engine = CloudSQLPgvectorEngine(
        cfg,
        pool=pool,
        genai_client=genai,
        synthesizer=_synthesizer(genai),
        ranking_client=ranker,
        pricing=pricing,
        embed_config_factory=lambda t: {"task_type": t},
    )

    # 1. Unfiltered, unrestricted -> NO hnsw.iterative_scan.
    emitter_u = RecordingStageEmitter(run_id="r-cs-u", engine="cloudsql_pgvector")
    res_u = await engine.run_query("What is the SLA?", question_id="q1", solicitation_filter=None, emitter=emitter_u)
    assert res_u.engine_id == "cloudsql_pgvector"
    assert res_u.flags.layout_source == CLOUDSQL_LAYOUT_SOURCE
    assert res_u.flags.reranker_used is True
    assert [c.chunk_id for c in res_u.retrieved_chunks] == ["c2", "c1"]
    assert res_u.retrieved_chunks[0].score == pytest.approx(0.94)
    assert res_u.cost_usd == pytest.approx(round(pricing.cost_from_usage(res_u.usage) + pricing.rank_cost_usd(1), 8))
    sqls_u = [s for s, _, _ in conn.executed]
    assert any("hnsw.ef_search" in s for s in sqls_u)
    assert any("::halfvec" in s and "websearch_to_tsquery" in s for s in sqls_u)
    assert not any("hnsw.iterative_scan" in s for s in sqls_u)
    assert SECRET_PASS not in json.dumps(list(emitter_u.events))
    assert any(
        e["stage"] == "query_prep" and e["payload"]["expansions"] == [{"term": "SLA", "expansion": "Service Level Agreement"}]
        for e in emitter_u.events
        if e["event"] == "stage_completed"
    )

    # 2. Filtered by solicitation_filter -> hnsw.iterative_scan = 'relaxed_order' IS set.
    conn.executed.clear()
    emitter_f = RecordingStageEmitter(run_id="r-cs-f", engine="cloudsql_pgvector")
    await engine.retrieve_candidates([0.1, 0.2], "SLA", "DOC-100", emitter_f)
    assert any("hnsw.iterative_scan = 'relaxed_order'" in s for s, _, _ in conn.executed)

    # 3. Restricted RLS (even without solicitation_filter) -> hnsw.iterative_scan = 'relaxed_order' IS set.
    conn.executed.clear()
    conn.set_config_calls.clear()
    restricted = CallerAccessContext(
        persona_id="eng",
        label="Engineering",
        effective_groups=("engineering", "public"),
        caller_ceiling_groups=("engineering", "public"),
        is_restricted=True,
    )
    emitter_rls = RecordingStageEmitter(run_id="r-cs-rls", engine="cloudsql_pgvector")
    await engine.retrieve_candidates([0.1, 0.2], "SLA", None, emitter_rls, caller_access=restricted)
    assert any("hnsw.iterative_scan = 'relaxed_order'" in s for s, _, _ in conn.executed)
    assert ("app.caller_groups", "engineering,public", True, True) in conn.set_config_calls

    # 4. Dense-only + rerank disabled skips websearch_to_tsquery and rerank stage (no rank fee).
    conn.executed.clear()
    emitter_d = RecordingStageEmitter(run_id="r-cs-d", engine="cloudsql_pgvector")
    res_d = await engine.run_query(
        "What is the SLA?",
        emitter=emitter_d,
        dense_only=True,
        enable_rerank=False,
    )
    assert res_d.flags.reranker_used is False
    assert [c.chunk_id for c in res_d.retrieved_chunks] == ["c1", "c2"]
    assert res_d.cost_usd == pytest.approx(pricing.cost_from_usage(res_d.usage))
    assert not any("websearch_to_tsquery" in s for s, _, _ in conn.executed)
    assert any(e["event"] == "stage_skipped" and e["stage"] == "rerank" for e in emitter_d.events)

    # Closing engine does NOT close caller-injected pool.
    engine.close()
    assert pool.is_closed is False


async def test_alloydb_engine_e2e_conn_factory_and_acl_refusal() -> None:
    rows = [
        _sample_row("a1", doc_name="spec.pdf", scope_id="DOC-9", content="Base value 10.", bbox_json='{"page":1,"x0":0.0,"y0":0.0,"x1":1.0,"y1":1.0}'),
        _sample_row("a2", doc_name="amend.pdf", scope_id="DOC-9", content="Updated value 20.", vec_rank=2, lex_rank=1),
    ]
    # Test compatibility with legacy conn_factory connection lacking transaction() context manager.
    legacy_conn = _FakeConn(rows, include_transaction_ctx=False)
    genai = _fake_genai(answer="Updated value is 20.")
    ranker = _fake_ranker([("a2", 0.99), ("a1", 0.30)])
    cfg = AlloyDBScannConfig(conninfo=SECRET_DSN, project_id="example-project", rerank_top_n=2)
    engine = AlloyDBScannEngine(
        cfg,
        conn_factory=lambda _c: legacy_conn,
        genai_client=genai,
        synthesizer=_synthesizer(genai),
        ranking_client=ranker,
        embed_config_factory=lambda t: {"task_type": t},
    )
    emitter = RecordingStageEmitter(run_id="r-ad-1", engine="alloydb_scann")
    res = await engine.run_query("What is the updated value?", solicitation_filter="DOC-9", emitter=emitter)
    assert res.engine_id == "alloydb_scann"
    assert res.flags.layout_source == ALLOYDB_LAYOUT_SOURCE
    assert res.flags.reranker_used is True
    assert [c.chunk_id for c in res.retrieved_chunks] == ["a2", "a1"]
    assert res.retrieved_chunks[1].bbox_source == "page"
    assert res.retrieved_chunks[0].bbox_source == "pdf_text_layer"
    assert legacy_conn.committed == 1
    assert any("scann.num_leaves_to_search" in s for s, _, _ in legacy_conn.executed)
    assert any("scann.satisfy_limit = 'relaxed_order'" in s for s, _, _ in legacy_conn.executed)
    expected_cost = round(cost_from_usage(res.usage, "gemini-4-neon") + rank_cost_usd(1), 8)
    assert res.cost_usd == pytest.approx(expected_cost)
    assert SECRET_PASS not in json.dumps(list(emitter.events))

    # ACL restricted 0-row refusal: skips rerank, does NOT call synthesizer, returns deterministic refusal.
    empty_conn = _FakeConn([])
    synth_called = False

    class _GuardSynth:
        spec = SynthesisModelSpec(id="gemini-4-neon", label="Gemini 4 Neon")

        def request_summary(self, prompt: Any, context_chunks: int) -> dict[str, Any]:
            return {}

        def generate(self, prompt: Any) -> Any:
            nonlocal synth_called
            synth_called = True
            raise AssertionError("Synthesizer must not be called on restricted 0-row ACL refusal")

    restricted = CallerAccessContext(
        persona_id="contractor",
        label="External Contractor",
        effective_groups=("public",),
        caller_ceiling_groups=("public",),
        is_restricted=True,
    )
    eng_rls = AlloyDBScannEngine(
        cfg,
        conn_factory=lambda: empty_conn,
        genai_client=genai,
        synthesizer=_GuardSynth(),
        ranking_client=ranker,
        embed_config_factory=lambda t: {"task_type": t},
    )
    em_rls = RecordingStageEmitter(run_id="r-ad-rls", engine="alloydb_scann")
    res_rls = await eng_rls.run_query("Show secret budget", emitter=em_rls, caller_access=restricted)
    assert synth_called is False
    assert res_rls.retrieved_chunks == []
    assert res_rls.citations == []
    assert res_rls.flags.reranker_used is False
    assert "External Contractor" in res_rls.answer and "restricted" in res_rls.answer.lower()
    assert any(e["event"] == "stage_skipped" and e["stage"] == "rerank" for e in em_rls.events)
    assert any(
        e["event"] == "stage_completed" and e["stage"] == "retrieve" and e["payload"].get("acl_access_denied") is True
        for e in em_rls.events
    )

    # Unrestricted 0-row query fails loud by default.
    em_empty = RecordingStageEmitter(run_id="r-ad-empty", engine="alloydb_scann")
    with pytest.raises(RuntimeError, match="returned 0 rows"):
        await eng_rls.run_query("Show anything", emitter=em_empty)

    # conn_factory returning autocommit=True fails closed.
    bad_conn = _FakeConn([], autocommit=True)
    eng_bad = CloudSQLPgvectorEngine(conn_factory=lambda: bad_conn)
    with pytest.raises(RuntimeError, match="autocommit=False"):
        eng_bad._execute_sql("SELECT 1", {}, filtered=False)


async def test_engine_redacts_dsn_and_project_in_errors_and_rolls_back() -> None:
    boom = f"FATAL connecting to {SECRET_DSN} for projects/example-secret-proj {'projects/' + '123456789012'}"
    conn = _FakeConn(fail_on_select=boom)
    pool = RlsConnectionPool(PostgresPoolConfig(conninfo=SECRET_DSN), pool=_SingleConnFakePool(conn))
    engine = CloudSQLPgvectorEngine(
        CloudSQLPgvectorConfig(conninfo=SECRET_DSN, project_id="example-secret-proj"),
        pool=pool,
    )
    with pytest.raises(RuntimeError) as exc_info:
        engine._execute_sql("SELECT chunk_id FROM \"document_chunks\"", {}, filtered=False)
    msg = str(exc_info.value)
    assert SECRET_PASS not in msg
    assert SECRET_DSN not in msg
    assert "example-secret-proj" not in msg
    assert "123456789012" not in msg
    assert conn.rolled_back == 1
    assert conn.tx_local == {}

    # Legacy conn_factory connection without transaction() rolls back and clears tx_local on error.
    failing_legacy = _FakeConn(fail_on_select=f"boom {SECRET_DSN}", include_transaction_ctx=False)
    eng_leg_fail = AlloyDBScannEngine(
        AlloyDBScannConfig(conninfo=SECRET_DSN),
        conn_factory=lambda: failing_legacy,
    )
    with pytest.raises(RuntimeError) as leg_exc:
        eng_leg_fail._execute_sql('SELECT chunk_id FROM "document_chunks"', {}, filtered=False)
    assert SECRET_PASS not in str(leg_exc.value)
    assert failing_legacy.rolled_back == 1 and failing_legacy.tx_local == {}

    # Engine-owned pool is closed on context exit; direct psycopg.connect passes autocommit=False and closes.
    owned_inner = _SingleConnFakePool(_FakeConn())
    with patch("rag_composer.engines.postgres_pool._import_psycopg_pool", return_value=lambda **kw: owned_inner):
        with CloudSQLPgvectorEngine(CloudSQLPgvectorConfig(conninfo=SECRET_DSN, use_pool=True)) as owned_eng:
            owned_eng._execute_sql('SELECT chunk_id FROM "document_chunks"', {}, filtered=False)
            assert owned_inner.open_calls == 1
        assert owned_inner.close_calls == 1

    direct_calls: list[tuple[str, dict[str, Any]]] = []
    direct_conn = _FakeConn()
    fake_psycopg = SimpleNamespace(
        connect=lambda dsn, **kw: (direct_calls.append((dsn, kw)), direct_conn)[1]
    )
    with patch.dict("sys.modules", {"psycopg": fake_psycopg}):
        eng_dir = AlloyDBScannEngine(AlloyDBScannConfig(conninfo=SECRET_DSN, use_pool=False))
        eng_dir._execute_sql('SELECT chunk_id FROM "document_chunks"', {}, filtered=False)
    assert direct_calls == [(SECRET_DSN, {"autocommit": False})]
    assert direct_conn.closed is True
    assert direct_conn.committed == 1

    # Query prep and unknown rank id guard.
    pq = prepare_query("  check   SLA   and   RTO  ", acronyms={"SLA": "Service Level Agreement"})
    assert pq.original == "check SLA and RTO"
    assert pq.expansions == (("SLA", "Service Level Agreement"),)
    with pytest.raises(ValueError, match="unknown candidate id"):
        apply_rank_scores([], [("missing", 0.5)])


async def test_lazy_import_guards_and_zero_third_party_subprocess_import() -> None:
    cfg = PostgresPoolConfig(conninfo=SECRET_DSN)
    with patch.dict("sys.modules", {"psycopg_pool": None}):
        pool = RlsConnectionPool(cfg)
        with pytest.raises(ModuleNotFoundError, match=r"rag-composer\[pgvector\]"):
            pool.open()

    with patch.dict("sys.modules", {"psycopg": None}):
        eng_direct = CloudSQLPgvectorEngine(CloudSQLPgvectorConfig(conninfo=SECRET_DSN, use_pool=False))
        with pytest.raises(ModuleNotFoundError, match=r"rag-composer\[pgvector\]"):
            eng_direct._execute_sql("SELECT 1", {}, filtered=False)

    with patch.dict("sys.modules", {"psycopg_pool": None}):
        eng_pooled = AlloyDBScannEngine(AlloyDBScannConfig(conninfo=SECRET_DSN, use_pool=True))
        with pytest.raises(ModuleNotFoundError, match=r"rag-composer\[pgvector\]"):
            eng_pooled._execute_sql("SELECT 1", {}, filtered=False)

    with patch.dict("sys.modules", {"google": None, "google.genai": None}):
        eng_no_genai = CloudSQLPgvectorEngine(CloudSQLPgvectorConfig(project_id="example-project"))
        with pytest.raises(ModuleNotFoundError, match=r"rag-composer\[vertex\]"):
            eng_no_genai._get_genai_client()

    with patch.dict("sys.modules", {"httpx": None, "rag_composer.clients.ranking": None}):
        eng_no_rank = CloudSQLPgvectorEngine(CloudSQLPgvectorConfig(project_id="example-project"))
        with pytest.raises(ModuleNotFoundError, match=r"rag-composer\[gcp-rest\]"):
            eng_no_rank._get_ranking_client()

        # Injected fake ranking_client still works without httpx via the stdlib fallback record.
        conn = _FakeConn([_sample_row("r1", content="Fallback rank record content.")])
        genai = _fake_genai(answer="Ranked offline.")
        eng_offline_rank = CloudSQLPgvectorEngine(
            CloudSQLPgvectorConfig(project_id="example-project"),
            conn_factory=lambda: conn,
            genai_client=genai,
            synthesizer=_synthesizer(genai),
            ranking_client=_fake_ranker([("r1", 0.88)]),
            embed_config_factory=lambda t: {"task": t},
        )
        em = RecordingStageEmitter(run_id="r-off", engine="cloudsql_pgvector")
        res = await eng_offline_rank.run_query("rank offline", emitter=em)
        assert res.answer == "Ranked offline." and res.flags.reranker_used is True

    # Fresh /usr/bin/python3 (or sys.executable fallback) subprocess loads zero third-party packages.
    script = (
        "import json, sys\n"
        "import rag_composer.engines.postgres_pool\n"
        "import rag_composer.engines.postgres\n"
        "print(json.dumps(sorted(sys.modules.keys())))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        env={"PYTHONPATH": str(SRC_DIR), "PATH": ""},
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    loaded = json.loads(proc.stdout.strip())
    forbidden = ("psycopg", "psycopg_pool", "google", "httpx", "httpcore", "anyio", "requests", "urllib3", "pydantic")
    hits = [m for m in loaded if any(m == p or m.startswith(f"{p}.") for p in forbidden)]
    assert hits == [], f"Unexpected third-party modules loaded: {hits}"
