"""Offline unit tests for ``rag_composer.recording`` (redaction, codec, store, recorder)."""

from __future__ import annotations

import ast
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import tracemalloc
from typing import Any
from unittest.mock import patch

import pytest

from rag_composer.core.models import (
    AgentStep,
    BoundingBox,
    Citation,
    DocumentChunk,
    EngineFlags,
    EngineResult,
    EvalMetrics,
    EvalOutcome,
    StageRecord,
    TokenUsage,
)
from rag_composer.recording import (
    DEFAULT_ACL_MARKER,
    MAX_REDACTION_DEPTH,
    POSTGRES_DSN_PLACEHOLDER,
    PROJECT_NUMBER_PLACEHOLDER,
    RECORDING_FORMAT_VERSION,
    Recording,
    RecordingCodecError,
    RecordingInvalid,
    RecordingNotFound,
    RecordingRefused,
    RecordingStore,
    RecordingSummary,
    RedactionError,
    Redactor,
    assert_redacted,
    build_recording,
    clear_recording_summary_cache,
    engine_result_from_dict,
    engine_result_to_dict,
    eval_outcome_from_dict,
    eval_outcome_to_dict,
    is_acl_recording_question_id,
    pair_dirname,
    read_git_sha,
    record_run,
    redact_text,
    redact_value,
    stage_record_from_dict,
    validate_recording_document,
    validate_recording_id,
)
from rag_composer.recording.codec import _MAX_LIST_ITEMS

_PAIR = ("synth-model-a", "judge-model-b")


def _sample_result(*, model: str = "synth-model-a", answer: str = "Final answer.") -> EngineResult:
    bbox = BoundingBox(page=2, x0=0.1, y0=0.2, x1=0.8, y1=0.6)
    chunk = DocumentChunk(
        chunk_id="chunk_1",
        tier_profile="multimodal",
        solicitation_id="docset_01",
        doc_name="Exhibit_A.pdf",
        doc_type="TECHNICAL",
        element_type="diagram",
        section_id="SEC-2.1",
        amendment_number=1,
        effective_date="2026-04-01",
        amends_section="SEC-2.0",
        page_number=2,
        bbox=bbox,
        content="Diagram showing active-active failover across regions.",
        score=0.92,
        layout_source="gemini_vision",
        bbox_source="page",
    )
    citation = Citation(
        chunk_id="chunk_1",
        doc_name="Exhibit_A.pdf",
        solicitation_id="docset_01",
        page_number=2,
        section_id="SEC-2.1",
        element_type="diagram",
        bbox=bbox,
        excerpt="Active-active failover",
        layout_source="gemini_vision",
        bbox_source="page",
    )
    step = AgentStep(
        step_number=1,
        tool_name="search_corpus",
        tool_args={"query": "failover"},
        result_summary="1 chunk retrieved",
        latency_ms=45,
    )
    stage = StageRecord(
        stage="retrieve",
        label="Retrieve chunks",
        service="vector_index",
        status="completed",
        started_at="2026-04-01T12:00:00.000Z",
        duration_ms=45,
        request={"top_k": 5},
        payload={"returned": 1},
    )
    return EngineResult(
        engine_id="engine_alpha",
        engine_label="Engine Alpha",
        answer=answer,
        citations=[citation],
        retrieved_chunks=[chunk],
        agent_steps=[step],
        latency_ms=120,
        cost_usd=0.0025,
        stage_log=(stage,),
        usage=TokenUsage(
            prompt_tokens=300,
            output_tokens=60,
            embedding_tokens=18,
            thinking_tokens=12,
            model=model,
            embedding_model="embed-model-v1",
        ),
        flags=EngineFlags(reranker_used=True, adk_runner_used=False, layout_source="gemini_vision"),
    )


def _sample_outcome(*, judge_model: str = "judge-model-b") -> EvalOutcome:
    return EvalOutcome(
        metrics=EvalMetrics(groundedness=0.95, qa_relevance=0.9, context_precision=0.85),
        judge_model=judge_model,
        reference_answer_used=True,
        duration_ms=210,
        judge_provider="vertex",
        judge_location="global",
        input_tokens=450,
        output_tokens=80,
        judge_cost_usd=0.004,
        rationale="Well grounded answer.",
        judge_response_id="resp_12345",
    )


def _make_recording(
    *,
    engine: str = "engine_alpha",
    question_id: str = "q01",
    synthesis_model: str | None = "synth-model-a",
    judge_model: str | None = "judge-model-b",
    latency_ms: int = 1234,
    engine_cost_usd: float = 0.005,
    judge_cost_usd: float = 0.01,
    dev: bool = False,
    access_persona: str | None = None,
    caller_groups: list[str] | None = None,
    chunk_padding_chars: int = 200,
) -> Recording:
    model_ids: dict[str, Any] = {}
    if synthesis_model:
        model_ids["generation"] = synthesis_model
    if judge_model:
        model_ids["judge"] = judge_model
    header: dict[str, Any] = {
        "format_version": RECORDING_FORMAT_VERSION,
        "recorded_at": "2026-04-01T10:00:00.000Z",
        "project_id": "${GCP_PROJECT_ID}",
        "demo_mode": "record",
        "model_ids": model_ids,
        "git_sha": "deadbeef" * 5,
        "app_version": "0.1.0",
        "engine": engine,
        "question_id": question_id,
    }
    if synthesis_model:
        header["synthesis_model"] = synthesis_model
    if judge_model:
        header["judge_model"] = judge_model
    if dev:
        header["synthetic_dev_fixture"] = True
    if access_persona is not None:
        header["access_persona"] = access_persona
    if caller_groups is not None:
        header["caller_groups"] = caller_groups

    return Recording(
        header=header,
        events=(
            {"event": "stage_started", "stage": "retrieve", "t_rel_ms": 0},
            {"event": "stage_completed", "stage": "retrieve", "t_rel_ms": latency_ms, "duration_ms": latency_ms},
        ),
        result={
            "engine_id": engine,
            "engine_label": "Engine Alpha",
            "answer": "Example answer",
            "citations": [],
            "retrieved_chunks": [{"chunk_id": "c1", "content": "X" * chunk_padding_chars}],
            "agent_steps": [],
            "latency_ms": latency_ms,
            "cost_usd": engine_cost_usd,
            "stage_log": [],
            "usage": {},
            "flags": {},
        },
        evaluation={
            "metrics": {"groundedness": 0.9, "qa_relevance": 0.85, "context_precision": 0.8},
            "judge_model": judge_model or "unknown",
            "reference_answer_used": True,
            "duration_ms": 200,
            "input_tokens": 120,
            "output_tokens": 30,
            "judge_cost_usd": judge_cost_usd,
            "rationale": "Long rationale " * 20,
        },
    )


# ---------------------------------------------------------------- 0. Packaging & stdlib hygiene


def test_recording_package_uses_zero_third_party_imports() -> None:
    rec_dir = Path(__file__).resolve().parents[1] / "src" / "rag_composer" / "recording"
    py_files = sorted(rec_dir.glob("*.py"))
    assert len(py_files) == 5
    allowed_roots = set(sys.stdlib_module_names) | {"rag_composer"}
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    assert root in allowed_roots, f"{path.name} imports non-stdlib module {root!r}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".", 1)[0]
                assert root in allowed_roots, f"{path.name} imports non-stdlib module {root!r}"


# ---------------------------------------------------------------- 1. Redactor & functional helpers


def test_redactor_longest_first_recursive_and_assert_redacted() -> None:
    tokens = {
        "acme-secret-proj": "${GCP_PROJECT_ID}",
        "acme-secret-proj-corpus": "${GCS_CORPUS_BUCKET}",
        "acme-secret-proj-uploads": "${UPLOAD_BUCKET}",
        "/home/example-user/.config/gcloud-custom": "${CLOUDSDK_CONFIG}",
        "/home/example-user": "${HOME}",
    }
    redactor = Redactor(tokens)
    assert [t for t, _ in redactor.tokens] == sorted(tokens.keys(), key=len, reverse=True)

    doc = {
        "sql": "SELECT * FROM `acme-secret-proj.ds.tbl`",
        "resource": f"projects/{'123456' + '789012'}/locations/us-central1/processors/abc",
        "dsn": "postgresql://db_admin:SuperSecretPass@10.0.0.10:5432/prod_db",
        "nested": [
            {"uri": "gs://acme-secret-proj-corpus/docs/a.pdf"},
            {"upload": "gs://acme-secret-proj-uploads/u1/b.pdf"},
            ("cfg", "/home/example-user/.config/gcloud-custom/creds.json", "/home/example-user/tmp/x"),
        ],
        "acme-secret-proj": 42,
        "flag": True,
        "none_val": None,
    }
    out = redactor.redact_value(doc)
    assert out["sql"] == "SELECT * FROM `${GCP_PROJECT_ID}.ds.tbl`"
    assert out["resource"] == f"{PROJECT_NUMBER_PLACEHOLDER}/locations/us-central1/processors/abc"
    assert out["dsn"] == POSTGRES_DSN_PLACEHOLDER
    assert out["nested"][0]["uri"] == "gs://${GCS_CORPUS_BUCKET}/docs/a.pdf"
    assert out["nested"][1]["upload"] == "gs://${UPLOAD_BUCKET}/u1/b.pdf"
    assert out["nested"][2] == ["cfg", "${CLOUDSDK_CONFIG}/creds.json", "${HOME}/tmp/x"]
    assert out["${GCP_PROJECT_ID}"] == 42 and out["flag"] is True and out["none_val"] is None

    redactor.assert_redacted(out)

    # Functional helpers match Redactor behavior
    func_out = redact_value(doc, tokens)
    assert func_out == out
    assert_redacted(func_out, tokens)
    assert redact_text(f"projects/{'98765' + '4321'} in acme-secret-proj", tokens) == (
        f"{PROJECT_NUMBER_PLACEHOLDER} in ${{GCP_PROJECT_ID}}"
    )


def test_redactor_assert_redacted_detects_leaks_and_respects_toggles_and_depth() -> None:
    redactor = Redactor({"acme-secret-proj": "${GCP_PROJECT_ID}"})

    with pytest.raises(RedactionError, match="GCP_PROJECT_ID"):
        redactor.assert_redacted({"leak": "acme-secret-proj"})
    with pytest.raises(RedactionError, match="GCP_PROJECT_NUMBER"):
        redactor.assert_redacted({"leak": f"projects/{'12345' + '6789'}/locations/global"})
    with pytest.raises(RedactionError, match="POSTGRES_DSN"):
        redactor.assert_redacted({"leak": "postgres://user:pass@127.0.0.1:5432/db"})

    # Opt-out flags disable regex scrubbers and corresponding leak assertions
    minimal = Redactor(
        {"acme-secret-proj": "${GCP_PROJECT_ID}"},
        redact_gcp_project_numbers=False,
        redact_postgres_dsns=False,
    )
    proj_ref = f"projects/{'12345' + '6789'}"
    sample = {"res": proj_ref, "dsn": "postgresql://u:p@localhost/db", "p": "acme-secret-proj"}
    redacted = minimal.redact_value(sample)
    assert redacted == {"res": proj_ref, "dsn": "postgresql://u:p@localhost/db", "p": "${GCP_PROJECT_ID}"}
    minimal.assert_redacted(redacted)

    # Depth bound (> 64 raises RedactionError)
    nested: Any = "leaf"
    for _ in range(MAX_REDACTION_DEPTH + 2):
        nested = [nested]
    with pytest.raises(RedactionError, match=f"{MAX_REDACTION_DEPTH} levels"):
        redactor.redact_value(nested)

    # Unsupported value types fail loud
    with pytest.raises(RedactionError, match="unsupported value type"):
        redactor.redact_value({"bad": {1, 2, 3}})

    # Short tokens (< 4 chars) skipped by default to avoid corrupting JSON syntax
    short_redactor = Redactor({"ab": "${SHORT}", "acme-secret-proj": "${GCP_PROJECT_ID}"})
    assert short_redactor.redact_text("ab acme-secret-proj") == "ab ${GCP_PROJECT_ID}"

    # Custom Postgres DSN placeholder & escaped backslash tokens
    custom_redactor = Redactor(
        {"C:\\Users\\secret-user": "${USER_HOME}"},
        postgres_dsn_placeholder="postgresql://${CUSTOM_DB_DSN}",
    )
    redacted_custom = custom_redactor.redact_value(
        {"path": "C:\\Users\\secret-user\\file.txt", "dsn": "postgres://u:pw@10.0.0.2:5432/app"}
    )
    assert redacted_custom == {"path": "${USER_HOME}\\file.txt", "dsn": "postgresql://${CUSTOM_DB_DSN}"}
    custom_redactor.assert_redacted(redacted_custom)
    with pytest.raises(RedactionError, match="USER_HOME"):
        custom_redactor.assert_redacted({"path": "C:\\Users\\secret-user\\file.txt"})
    with pytest.raises(RedactionError, match="CUSTOM_DB_DSN"):
        custom_redactor.assert_redacted({"dsn": "postgresql://u:pw@10.0.0.2:5432/app"})


# ---------------------------------------------------------------- 2. Codec round-trips & bounds


def test_codec_round_trips_engine_result_and_eval_outcome() -> None:
    res = _sample_result()
    as_dict = engine_result_to_dict(res)
    assert isinstance(as_dict["stage_log"], list)
    assert as_dict["citations"][0]["layout_source"] == "gemini_vision"
    assert as_dict["citations"][0]["bbox_source"] == "page"
    restored = engine_result_from_dict(as_dict)
    assert restored == res

    # Legacy citation/chunk without layout_source/bbox_source defaults cleanly
    legacy = json.loads(json.dumps(as_dict))
    legacy["citations"][0].pop("layout_source", None)
    legacy["citations"][0].pop("bbox_source", None)
    legacy["retrieved_chunks"][0].pop("layout_source", None)
    legacy["retrieved_chunks"][0].pop("bbox_source", None)
    restored_legacy = engine_result_from_dict(legacy)
    assert restored_legacy.citations[0].layout_source == ""
    assert restored_legacy.retrieved_chunks[0].bbox_source == ""

    outcome = _sample_outcome()
    out_dict = eval_outcome_to_dict(outcome)
    assert eval_outcome_from_dict(out_dict) == outcome

    # Pre-provenance evaluation documents still deserialize with safe defaults
    minimal_eval = {
        "metrics": {"groundedness": 0.8, "qa_relevance": 0.7, "context_precision": 0.6},
        "judge_model": "judge-v1",
        "reference_answer_used": False,
        "duration_ms": 50,
    }
    restored_min = eval_outcome_from_dict(minimal_eval)
    assert restored_min.input_tokens == 0 and restored_min.output_tokens == 0 and restored_min.judge_cost_usd == 0.0


def test_codec_enforces_list_bounds_and_rejects_malformed_documents() -> None:
    res = _sample_result()
    raw = engine_result_to_dict(res)
    raw["citations"] = [raw["citations"][0]] * (_MAX_LIST_ITEMS + 25)
    raw["retrieved_chunks"] = [raw["retrieved_chunks"][0]] * (_MAX_LIST_ITEMS + 10)
    raw["agent_steps"] = [raw["agent_steps"][0]] * (_MAX_LIST_ITEMS + 5)
    raw["stage_log"] = [raw["stage_log"][0]] * (_MAX_LIST_ITEMS + 5)
    bounded = engine_result_from_dict(raw)
    assert len(bounded.citations) == _MAX_LIST_ITEMS
    assert len(bounded.retrieved_chunks) == _MAX_LIST_ITEMS
    assert len(bounded.agent_steps) == _MAX_LIST_ITEMS
    assert len(bounded.stage_log) == _MAX_LIST_ITEMS

    with pytest.raises(RecordingCodecError):
        engine_result_from_dict("not_a_dict")
    with pytest.raises(RecordingCodecError):
        engine_result_from_dict({"engine_id": "x"})
    with pytest.raises(RecordingCodecError):
        engine_result_from_dict({**engine_result_to_dict(res), "latency_ms": True})
    with pytest.raises(RecordingCodecError):
        engine_result_from_dict({**engine_result_to_dict(res), "citations": "not_a_list"})
    with pytest.raises(RecordingCodecError):
        stage_record_from_dict("not_a_dict")
    with pytest.raises(RecordingCodecError):
        eval_outcome_from_dict({"metrics": {"groundedness": 1.5, "qa_relevance": 0.5, "context_precision": 0.5}})
    with pytest.raises(RecordingCodecError):
        eval_outcome_from_dict({**eval_outcome_to_dict(_sample_outcome()), "input_tokens": "bad"})
    with pytest.raises(RecordingCodecError):
        eval_outcome_from_dict({**eval_outcome_to_dict(_sample_outcome()), "output_tokens": True})


# ---------------------------------------------------------------- 3. RecordingStore & hardened cache


def test_recording_store_save_load_dev_isolation_and_validation() -> None:
    with tempfile.TemporaryDirectory(prefix="rag_composer_store_") as tmp:
        root = Path(tmp)
        strict = RecordingStore(root, allow_dev_fixtures=False)
        rec = _make_recording(question_id="q01")
        saved_path = strict.save(rec)
        assert saved_path == root / "engine_alpha" / "synth-model-a__judge-model-b" / "q01.json"

        loaded = strict.load("engine_alpha", "q01", pair=_PAIR)
        assert loaded.question_id == "q01" and loaded.pair == _PAIR

        with pytest.raises(RecordingNotFound):
            strict.load("engine_alpha", "missing_q", pair=_PAIR)

        dev_rec = _make_recording(question_id="dev_q01", dev=True)
        strict.save(dev_rec, dev=True)
        with pytest.raises(RecordingRefused):
            strict.load("engine_alpha", "dev_q01", pair=_PAIR)
        permissive = RecordingStore(root, allow_dev_fixtures=True)
        assert permissive.load("engine_alpha", "dev_q01", pair=_PAIR).is_dev_fixture is True

        # Dev recording missing synthetic_dev_fixture flag fails loud on save and on load
        with pytest.raises(ValueError, match="synthetic_dev_fixture"):
            strict.save(rec, dev=True)
        bad_dev = permissive.path_for("engine_alpha", "bad_dev_q", pair=_PAIR, dev=True)
        bad_dev.parent.mkdir(parents=True, exist_ok=True)
        bad_dev.write_text(json.dumps(_make_recording(question_id="bad_dev_q", dev=False).to_json_dict()), encoding="utf-8")
        with pytest.raises(RecordingInvalid, match="lacks synthetic_dev_fixture=true"):
            permissive.load("engine_alpha", "bad_dev_q", pair=_PAIR)
        bad_dev.unlink()

        # list_recordings respects include_dev and include_acl
        assert [r.question_id for r in strict.list_recordings()] == ["q01"]
        assert sorted(r.question_id for r in permissive.list_recordings(include_dev=True)) == ["dev_q01", "q01"]

        # Pair mismatch in file vs directory fails loud
        wrong_pair_path = strict.path_for("engine_alpha", "q_wrong_pair", pair=("other-synth", "judge-model-b"))
        wrong_pair_path.parent.mkdir(parents=True, exist_ok=True)
        wrong_pair_path.write_text(json.dumps(rec.to_json_dict()), encoding="utf-8")
        with pytest.raises(RecordingInvalid, match="not the requested pair"):
            strict.load("engine_alpha", "q_wrong_pair", pair=("other-synth", "judge-model-b"))

        # Path traversal & bad ids rejected
        with pytest.raises(ValueError):
            validate_recording_id("../escape", "engine")
        with pytest.raises(ValueError):
            pair_dirname(("bad__name", "judge"))

        # Document validation rejects missing headers and decreasing event times
        with pytest.raises(RecordingInvalid):
            validate_recording_document({"events": []})
        with pytest.raises(RecordingInvalid, match="decreasing t_rel_ms"):
            validate_recording_document(
                {
                    "header": rec.header,
                    "events": [
                        {"event": "stage_started", "t_rel_ms": 10},
                        {"event": "stage_completed", "t_rel_ms": 5},
                    ],
                    "result": {},
                }
            )
        with pytest.raises(RecordingInvalid, match="int 't_rel_ms'"):
            validate_recording_document(
                {"header": rec.header, "events": [{"event": "stage_started", "t_rel_ms": True}], "result": {}}
            )


def test_recording_store_cache_invalidation_memory_budget_and_custom_acl_marker() -> None:
    with tempfile.TemporaryDirectory(prefix="rag_composer_cache_") as tmp:
        root = Path(tmp)
        store = RecordingStore(root, allow_dev_fixtures=False)
        rec1 = _make_recording(question_id="q01", latency_ms=1111)
        target1 = store.save(rec1)
        assert store.recorded_pairs() == [
            {"engine": "engine_alpha", "synthesis_model": _PAIR[0], "judge_model": _PAIR[1], "question_ids": ["q01"]}
        ]

        # Warm hit through a fresh RecordingStore instance must NOT re-read JSON
        with patch.object(RecordingStore, "_read", side_effect=AssertionError("warm cache must not re-read JSON")):
            assert RecordingStore(root).recorded_pairs()[0]["question_ids"] == ["q01"]

        # Direct nested write 3 levels deep invalidates leaf fingerprint even when root dir mtime is unchanged
        rec2 = _make_recording(question_id="q02", latency_ms=2222)
        target2 = store.path_for("engine_alpha", "q02", pair=_PAIR)
        root_mtime_before = root.stat().st_mtime_ns
        target2.write_text(json.dumps(rec2.to_json_dict()), encoding="utf-8")
        assert root.stat().st_mtime_ns == root_mtime_before
        assert store.recorded_pairs()[0]["question_ids"] == ["q01", "q02"]

        # Direct nested modification updates cached summary
        rec2_mod = _make_recording(question_id="q02", latency_ms=3333)
        target2.write_text(json.dumps(rec2_mod.to_json_dict()), encoding="utf-8")
        st = target2.stat()
        os.utime(target2, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
        assert {s.question_id: s.latency_ms for s in store.list_recording_summaries()}["q02"] == 3333

        # Direct nested delete invalidates cache
        target2.unlink()
        assert store.recorded_pairs()[0]["question_ids"] == ["q01"]

        # save() invalidation works even when size and mtime_ns are identical
        orig_stat = target1.stat()
        store.save(_make_recording(question_id="q01", latency_ms=9999))
        os.utime(target1, ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns))
        assert target1.stat().st_size == orig_stat.st_size
        assert store.list_recording_summaries()[0].latency_ms == 9999

        # Default ACL marker (__acl_) and custom ACL marker isolation (zero core.acl dependency!)
        assert DEFAULT_ACL_MARKER == "__acl_"
        assert is_acl_recording_question_id("q01__acl_analyst") is True
        assert is_acl_recording_question_id("q01") is False
        acl_rec = _make_recording(
            question_id="q01__acl_analyst", access_persona="analyst", caller_groups=["group_a"]
        )
        store.save(acl_rec)
        assert [s.question_id for s in store.list_recording_summaries()] == ["q01"]
        assert len(store.list_recording_summaries(include_acl=True)) == 2
        demos = store.recorded_acl_demos()
        assert demos == [
            {
                "engine": "engine_alpha",
                "synthesis_model": _PAIR[0],
                "judge_model": _PAIR[1],
                "question_id": "q01",
                "access_persona": "analyst",
                "caller_groups": ["group_a"],
            }
        ]

        # Custom ACL marker works independently without cross-imports
        custom_store = RecordingStore(root, acl_marker="__tenant_")
        tenant_rec = _make_recording(question_id="q01__tenant_finance", access_persona="finance")
        custom_store.save(tenant_rec)
        assert "q01__tenant_finance" not in [s.question_id for s in custom_store.list_recording_summaries()]
        custom_demos = custom_store.recorded_acl_demos()
        assert len(custom_demos) == 1 and custom_demos[0]["access_persona"] == "finance"


def test_recording_store_metadata_cache_retains_under_500kib_for_200_recordings() -> None:
    with tempfile.TemporaryDirectory(prefix="rag_composer_mem_") as tmp:
        root = Path(tmp)
        store = RecordingStore(root)
        for i in range(200):
            rec = _make_recording(question_id=f"q{i:03d}", chunk_padding_chars=4000)
            target = store.path_for("engine_alpha", f"q{i:03d}", pair=_PAIR)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(rec.to_json_dict()), encoding="utf-8")

        clear_recording_summary_cache(root)
        gc.collect()
        tracemalloc.start()
        try:
            before, _ = tracemalloc.get_traced_memory()
            summaries = store.list_recording_summaries()
            gc.collect()
            after, _ = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        assert len(summaries) == 200
        assert all(isinstance(s, RecordingSummary) for s in summaries)
        assert not hasattr(summaries[0], "events")
        assert not hasattr(summaries[0], "retrieved_chunks")
        retained = after - before
        assert retained < 500 * 1024, f"Expected <500 KiB retained metadata, got {retained} bytes"


def test_recording_store_cold_cache_race_and_eval_token_validation() -> None:
    # (a) Cold-cache race: concurrent save() during an unlocked cold read prevents stale v1 commit.
    with tempfile.TemporaryDirectory(prefix="rag_composer_cold_race_") as tmp:
        root = Path(tmp)
        target = RecordingStore(root).path_for("engine_alpha", "q01", pair=_PAIR)
        target.parent.mkdir(parents=True, exist_ok=True)
        rec_v1 = _make_recording(question_id="q01", latency_ms=1111)
        target.write_text(json.dumps(rec_v1.to_json_dict(), indent=2, sort_keys=False), encoding="utf-8")
        orig_stat = target.stat()
        clear_recording_summary_cache(root)

        reader_paused = threading.Event()
        save_done = threading.Event()
        orig_read = RecordingStore._read

        def _slow_read(self: RecordingStore, path: Path) -> Recording:
            rec = orig_read(self, path)
            reader_paused.set()
            assert save_done.wait(timeout=5.0)
            return rec

        cold_results: list[list[RecordingSummary]] = []

        def _cold_reader() -> None:
            with patch.object(RecordingStore, "_read", _slow_read):
                cold_results.append(RecordingStore(root).list_recording_summaries())

        reader = threading.Thread(target=_cold_reader)
        reader.start()
        assert reader_paused.wait(timeout=5.0)

        rec_v2 = _make_recording(question_id="q01", latency_ms=9999)
        RecordingStore(root).save(rec_v2)
        os.utime(target, ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns))
        assert target.stat().st_size == orig_stat.st_size
        save_done.set()
        reader.join(timeout=5.0)
        assert not reader.is_alive()
        assert cold_results and cold_results[0][0].latency_ms == 1111

        # Next read MUST observe fresh v2 (9999), never stale v1 (1111)
        fresh = RecordingStore(root).list_recording_summaries()
        assert len(fresh) == 1 and fresh[0].latency_ms == 9999

    # (a2) Pre-lock scan race: save() completing between _scan_recording_leaves() and lock acquisition
    # must prevent the stale scan from committing to _SUMMARY_CACHES.
    with tempfile.TemporaryDirectory(prefix="rag_composer_scan_race_") as tmp:
        from rag_composer.recording import store as store_mod

        root = Path(tmp)
        target = RecordingStore(root).path_for("engine_alpha", "q01", pair=_PAIR)
        target.parent.mkdir(parents=True, exist_ok=True)
        rec_v1 = _make_recording(question_id="q01", latency_ms=1111)
        target.write_text(json.dumps(rec_v1.to_json_dict(), indent=2, sort_keys=False), encoding="utf-8")
        orig_stat = target.stat()
        clear_recording_summary_cache(root)

        scan_paused = threading.Event()
        save_done = threading.Event()
        orig_scan = store_mod._scan_recording_leaves

        def _slow_scan(scan_root: Path, *, include_dev: bool) -> list[tuple[str, int, int, str]]:
            leaves = orig_scan(scan_root, include_dev=include_dev)
            scan_paused.set()
            assert save_done.wait(timeout=5.0)
            return leaves

        def _scan_reader() -> None:
            with patch.object(store_mod, "_scan_recording_leaves", _slow_scan):
                RecordingStore(root).list_recording_summaries()

        reader = threading.Thread(target=_scan_reader)
        reader.start()
        assert scan_paused.wait(timeout=5.0)

        rec_v2 = _make_recording(question_id="q01", latency_ms=8888)
        RecordingStore(root).save(rec_v2)
        os.utime(target, ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns))
        assert target.stat().st_size == orig_stat.st_size
        save_done.set()
        reader.join(timeout=5.0)
        assert not reader.is_alive()

        # Because observed_gen was captured BEFORE _scan_recording_leaves, the raced reader did NOT commit a cache entry.
        assert store_mod._root_cache_key(root) not in store_mod._SUMMARY_CACHES
        fresh = RecordingStore(root).list_recording_summaries()
        assert len(fresh) == 1 and fresh[0].latency_ms == 8888

    # (b) input_tokens / output_tokens int validation parity with eval_outcome_from_dict
    for bad_key in ("input_tokens", "output_tokens"):
        for bad_val in ("not_an_int", True):
            with tempfile.TemporaryDirectory(prefix="rag_composer_bad_tok_") as tmp:
                root = Path(tmp)
                rec = _make_recording(question_id="q_bad")
                doc = rec.to_json_dict()
                doc["evaluation"][bad_key] = bad_val
                target = RecordingStore(root).path_for("engine_alpha", "q_bad", pair=_PAIR)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps(doc), encoding="utf-8")

                summary = RecordingStore(root).list_recording_summaries()[0]
                assert summary._malformed_evaluation is not None
                assert summary.evaluation is not None and summary.evaluation[bad_key] == bad_val
                with pytest.raises(RecordingCodecError):
                    eval_outcome_from_dict(summary.evaluation)


# ---------------------------------------------------------------- 4. Recorder & read_git_sha


def test_read_git_sha_handles_none_non_git_direct_ref_packed_and_reftable() -> None:
    assert read_git_sha() == "unknown"
    assert read_git_sha(None) == "unknown"
    with pytest.raises(TypeError):
        read_git_sha("/tmp")  # type: ignore[arg-type]

    with tempfile.TemporaryDirectory(prefix="rag_composer_git_") as tmp:
        root = Path(tmp)
        assert read_git_sha(root) == "unknown"

        git_dir = root / ".git"
        (git_dir / "refs" / "heads").mkdir(parents=True)
        sha_main = "a" * 40
        (git_dir / "refs" / "heads" / "main").write_text(f"{sha_main}\n", encoding="utf-8")
        (git_dir / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
        assert read_git_sha(root) == sha_main

        # Detached HEAD direct SHA
        sha_detached = "b" * 40
        (git_dir / "HEAD").write_text(f"{sha_detached}\n", encoding="utf-8")
        assert read_git_sha(root) == sha_detached

        # Packed refs fallback
        sha_packed = "c" * 40
        (git_dir / "HEAD").write_text("ref: refs/heads/release\n", encoding="utf-8")
        (git_dir / "packed-refs").write_text(f"# pack-refs\n{sha_packed} refs/heads/release\n", encoding="utf-8")
        assert read_git_sha(root) == sha_packed

        # Reftable HEAD delegates to bounded git rev-parse HEAD
        sha_reftable = "d" * 40
        (git_dir / "HEAD").write_text("ref: refs/heads/.invalid\n", encoding="utf-8")
        fake_proc = subprocess.CompletedProcess(args=["git"], returncode=0, stdout=f"{sha_reftable}\n", stderr="")
        with patch("rag_composer.recording.recorder.subprocess.run", return_value=fake_proc) as run_mock:
            assert read_git_sha(root) == sha_reftable
            assert run_mock.call_count == 1


def test_build_recording_redacts_and_persists_through_record_run() -> None:
    redactor = Redactor(
        {
            "acme-secret-proj": "${GCP_PROJECT_ID}",
            "acme-secret-proj-corpus": "${GCS_CORPUS_BUCKET}",
            "/home/example-user": "${HOME}",
        }
    )
    result = _sample_result(
        model="synth-model-a",
        answer=f"Found gs://acme-secret-proj-corpus/doc.pdf under /home/example-user and projects/{'12345' + '67890'}.",
    )
    outcome = _sample_outcome(judge_model="judge-model-b")
    events = (
        {
            "event": "stage_started",
            "stage": "retrieve",
            "t_rel_ms": 0,
            "request": {"dsn": "postgresql://u:SecretPass@10.0.0.1:5432/db"},
        },
        {
            "event": "stage_completed",
            "stage": "retrieve",
            "t_rel_ms": 45,
            "payload": {"sql": "FROM `acme-secret-proj.ds.chunks`"},
        },
    )
    rec = build_recording(
        engine_id="engine_alpha",
        question_id="q_redacted",
        query="Summarize acme-secret-proj architecture",
        run_id="run_42",
        events=events,
        result=result,
        evaluation=outcome,
        synthesis_model="synth-model-a",
        judge_model="judge-model-b",
        app_version="0.1.0",
        demo_mode="record",
        project_id="acme-secret-proj",
        redactor=redactor,
        access_persona="analyst",
        caller_groups=("corp_all",),
    )
    assert rec.header["project_id"] == "${GCP_PROJECT_ID}"
    assert rec.header["git_sha"] == "unknown"
    assert rec.header["app_version"] == "0.1.0"
    assert rec.header["demo_mode"] == "record"
    assert rec.header["access_persona"] == "analyst"
    assert rec.header["caller_groups"] == ["corp_all"]
    assert rec.pair == _PAIR

    with tempfile.TemporaryDirectory(prefix="rag_composer_rec_run_") as tmp:
        store = RecordingStore(Path(tmp))
        written = record_run(store, rec)
        raw = written.read_text(encoding="utf-8")
        for forbidden in ("acme-secret-proj", "/home/example-user", "SecretPass", "1234567890"):
            assert forbidden not in raw
        loaded = store.load("engine_alpha", "q_redacted", pair=_PAIR)
        assert loaded.header["query"] == "Summarize ${GCP_PROJECT_ID} architecture"
        assert loaded.events[0]["request"]["dsn"] == POSTGRES_DSN_PLACEHOLDER
        assert loaded.events[1]["payload"]["sql"] == "FROM `${GCP_PROJECT_ID}.ds.chunks`"
        assert engine_result_from_dict(loaded.result).answer == (
            f"Found gs://${{GCS_CORPUS_BUCKET}}/doc.pdf under ${{HOME}} and {PROJECT_NUMBER_PLACEHOLDER}."
        )
        assert eval_outcome_from_dict(loaded.evaluation) == outcome


def test_build_recording_rejects_contradictory_models_and_bad_events() -> None:
    result = _sample_result(model="synth-model-a")
    outcome = _sample_outcome(judge_model="judge-model-b")
    events = ({"event": "stage_started", "t_rel_ms": 0},)

    with pytest.raises(ValueError, match="not the selected"):
        build_recording(
            engine_id="engine_alpha",
            question_id="q1",
            query="q",
            run_id="r1",
            events=events,
            result=result,
            evaluation=outcome,
            synthesis_model="different-model",
            judge_model="judge-model-b",
        )
    with pytest.raises(ValueError, match="not the selected"):
        build_recording(
            engine_id="engine_alpha",
            question_id="q1",
            query="q",
            run_id="r1",
            events=events,
            result=result,
            evaluation=outcome,
            synthesis_model="synth-model-a",
            judge_model="different-judge",
        )
    with pytest.raises(ValueError, match="t_rel_ms"):
        build_recording(
            engine_id="engine_alpha",
            question_id="q1",
            query="q",
            run_id="r1",
            events=({"event": "stage_started"},),
            result=result,
            evaluation=outcome,
        )

    # Default redactor (redactor=None) still scrubs project numbers & Postgres DSNs and supports repo_dir + dev fixture
    with tempfile.TemporaryDirectory(prefix="rag_composer_rec_default_") as tmp:
        repo = Path(tmp)
        (repo / ".git" / "refs" / "heads").mkdir(parents=True)
        sha = "f" * 40
        (repo / ".git" / "refs" / "heads" / "main").write_text(f"{sha}\n", encoding="utf-8")
        (repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
        default_rec = build_recording(
            engine_id="engine_alpha",
            question_id="dev_q99",
            query=f"check projects/{'99988' + '8777'}",
            run_id="r_default",
            events=({"event": "stage_started", "t_rel_ms": 0, "dsn": "postgres://u:pw@10.0.0.9/db"},),
            result=result,
            evaluation=None,
            synthesis_model="synth-model-a",
            judge_model="judge-model-b",
            repo_dir=repo,
            synthetic_dev_fixture=True,
        )
        assert default_rec.header["git_sha"] == sha
        assert default_rec.is_dev_fixture is True
        assert default_rec.header["query"] == f"check {PROJECT_NUMBER_PLACEHOLDER}"
        assert default_rec.events[0]["dsn"] == POSTGRES_DSN_PLACEHOLDER
        assert default_rec.evaluation is None
