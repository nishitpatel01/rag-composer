"""Offline unit tests for ``rag_composer.tools`` (calculator, verifier, thread-safe ledger)."""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import threading

import pytest

from rag_composer.core.models import BoundingBox, DocumentChunk
from rag_composer.tools import (
    MAX_ABS_VALUE,
    MAX_AST_NODES,
    MAX_CLAIMS,
    MAX_DEPTH,
    MAX_EXPRESSION_CHARS,
    MAX_LEDGER_CHUNKS,
    MAX_SUMMARY_CHARS,
    MAX_TOOL_RECORDS,
    MAX_VARIABLES,
    AgentLedger,
    AgentLedgerError,
    CalcResult,
    CalculationResult,
    CalculatorError,
    Claim,
    ClaimCheck,
    RetrievalUsage,
    ToolCallRecord,
    ToolRecord,
    VerificationReport,
    bounded_summary,
    check_claims,
    evaluate_expression,
    extract_claims,
    numbers_in,
    verify_against_chunks,
    verify_claims,
)

_BBOX = BoundingBox(page=1, x0=0.05, y0=0.1, x1=0.9, y1=0.4)


def _chunk(
    chunk_id: str,
    content: str,
    *,
    section_id: str | None = None,
    amends_section: str | None = None,
    amendment_number: int = 0,
) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        tier_profile="multimodal",
        solicitation_id="docset_01",
        doc_name="schedule.pdf",
        doc_type="SCHEDULE",
        element_type="table",
        section_id=section_id,
        amendment_number=amendment_number,
        effective_date="2026-03-01",
        amends_section=amends_section,
        page_number=1,
        bbox=_BBOX,
        content=content,
    )


# ---------------------------------------------------------------- 0. Packaging & stdlib hygiene


def test_tools_package_uses_zero_third_party_imports() -> None:
    tools_dir = Path(__file__).resolve().parents[1] / "src" / "rag_composer" / "tools"
    py_files = sorted(tools_dir.glob("*.py"))
    assert len(py_files) == 4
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


# ---------------------------------------------------------------- 1. AST-safe calculator


def test_calculator_evaluates_arithmetic_and_normalizes_expressions() -> None:
    res = evaluate_expression("hours * rate * (1 - discount)", {"hours": 2000, "rate": 245, "discount": 0.05})
    assert isinstance(res, CalculationResult)
    assert CalcResult is CalculationResult
    assert res.value == 465500.0
    assert res.normalized_expression == "hours * rate * (1 - discount)"
    assert res.substituted_expression == "2000.0 * 245.0 * (1 - 0.05)"
    assert res.variables == (("discount", 0.05), ("hours", 2000.0), ("rate", 245.0))
    assert res.to_dict() == {
        "status": "ok",
        "value": 465500.0,
        "normalized_expression": "hours * rate * (1 - discount)",
        "substituted_expression": "2000.0 * 245.0 * (1 - 0.05)",
        "variables": {"discount": 0.05, "hours": 2000.0, "rate": 245.0},
    }

    # Unary +, unary -, rounding, unused variables omitted from result.variables, -0.0 normalized
    assert evaluate_expression("-(3 + 4) / 2").value == -3.5
    assert evaluate_expression("+5.5 - 2.25").value == 3.25
    assert evaluate_expression("1 / 3").value == 0.333333
    assert evaluate_expression("-0").value == 0.0
    assert str(evaluate_expression("-0").value) == "0.0"
    partial = evaluate_expression("a + 1", {"a": 2, "unused": 999})
    assert partial.value == 3.0
    assert partial.variables == (("a", 2.0),)


@pytest.mark.parametrize(
    ("expression", "variables"),
    [
        ("unknown_var * 10", {"known": 5}),
        ("__import__('os').system('ls')", None),
        ("(1).__class__.__mro__", None),
        ("abs(-3)", None),
        ("eval('1+1')", None),
        ("2 ** 100000", None),
        ("9 ** 9 ** 9", None),
        ("7 % 3", None),
        ("7 // 3", None),
        ("1 < 2", None),
        ("1 == 1", None),
        ("x[0]", {"x": 1}),
        ("'a' * 3", None),
        ("b'abc'", None),
        ("None", None),
        ("1 + 2j", None),
        ("lambda: 1", None),
        ("[1, 2]", None),
        ("{1: 2}", None),
        ("True + 1", None),
        ("False", None),
        ("a + 1", {"a": True}),
        ("a + 1", {"a": "10"}),
        ("a + 1", {"__a": 1}),
        ("a + 1", {"1bad": 1}),
        ("a", {"a": float("inf")}),
        ("a", {"a": float("nan")}),
        ("a", {"a": MAX_ABS_VALUE * 2}),
        ("1 / 0", None),
        ("10 / (5 - 5)", None),
        ("1e14", None),
        ("1e309", None),
        ("1e10 * 1e10", None),
        ("", None),
        ("   ", None),
        ("1 + * 2", None),
        ("1" + " + 1" * 200, None),
        ("-" * (MAX_DEPTH + 5) + "1", None),
        ("(1 + " * (MAX_DEPTH + 2) + "1" + ")" * (MAX_DEPTH + 2), None),
        ("1" + " + 1" * (MAX_AST_NODES // 2), None),
    ],
)
def test_calculator_rejects_unsafe_or_out_of_bounds_inputs(expression: str, variables: dict | None) -> None:
    with pytest.raises(CalculatorError):
        evaluate_expression(expression, variables)


def test_calculator_rejects_bad_container_and_too_many_variables() -> None:
    with pytest.raises(CalculatorError, match="non-empty string"):
        evaluate_expression(123)  # type: ignore[arg-type]
    with pytest.raises(CalculatorError, match=f"{MAX_EXPRESSION_CHARS} characters"):
        evaluate_expression("1" + " " * MAX_EXPRESSION_CHARS)
    with pytest.raises(CalculatorError, match="mapping"):
        evaluate_expression("1 + 1", [("a", 1)])  # type: ignore[arg-type]
    too_many = {f"v{i}": i for i in range(MAX_VARIABLES + 1)}
    with pytest.raises(CalculatorError, match=f"{MAX_VARIABLES} variables"):
        evaluate_expression("v0", too_many)


# ---------------------------------------------------------------- 2. Claim verifier


def test_extract_claims_and_numbers_in_cover_clauses_currency_percent_and_quantities() -> None:
    draft = (
        "Under ITEM-0004-AB and SEC-4.2.1 the rate is $245.00/hr, with a 5% discount "
        "for 2,000 hours ($465,500.00) and budget $1.5M across 12 nodes; CTRL-SOC2-CC6.1 applies."
    )
    claims = extract_claims(draft)
    by_pair = {(c.kind, c.text): c.value for c in claims}
    assert by_pair[("clause", "ITEM-0004-AB")] is None
    assert by_pair[("clause", "SEC-4.2.1")] is None
    assert by_pair[("clause", "CTRL-SOC2-CC6.1")] is None
    assert by_pair[("money", "$245.00")] == 245.0
    assert by_pair[("money", "$465,500.00")] == 465500.0
    assert by_pair[("money", "$1.5M")] == 1_500_000.0
    assert by_pair[("percent", "5%")] == 5.0
    assert by_pair[("quantity", "2,000 hours")] == 2000.0
    assert by_pair[("quantity", "12 nodes")] == 12.0

    nums = numbers_in(["Discount is 5% on $1.5 million for 2,000 hours."])
    assert 5.0 in nums
    assert 0.05 in nums
    assert 1_500_000.0 in nums
    assert 2000.0 in nums


def test_extract_claims_bounds_and_deduplication() -> None:
    many_clauses = " ".join(f"SEC-{i}.1" for i in range(MAX_CLAIMS + 25))
    claims = extract_claims(many_clauses)
    assert len(claims) == MAX_CLAIMS

    dupes = extract_claims("SEC-4.2.1 and sec-4.2.1 and $100 and $100")
    assert len([c for c in dupes if c.kind == "clause"]) == 1
    assert len([c for c in dupes if c.kind == "money"]) == 1

    with pytest.raises(TypeError, match="string"):
        extract_claims(None)  # type: ignore[arg-type]


def test_verify_claims_and_check_claims_alias_support_strings_and_document_chunks() -> None:
    assert check_claims is verify_claims

    cited_texts = [
        "Revision 1 updates ITEM-0004-AB ($210.00/hr) to $245.00/hr with a 0.05 discount; 2,000 hours estimated."
    ]
    draft = "ITEM-0004-AB: $245.00/hr, 5%, 2,000 hours, total $465,500.00, cap $999.00, ITEM-9999."
    checks = verify_claims(draft, cited_texts, calculator_values=[465500.0])
    assert all(isinstance(c, ClaimCheck) for c in checks)
    assert {c.claim.text: c.supported_by for c in checks} == {
        "ITEM-0004-AB": "chunk",
        "$245.00": "chunk",
        "5%": "chunk",
        "2,000 hours": "chunk",
        "$465,500.00": "calculator",
        "$999.00": "",
        "ITEM-9999": "",
    }

    # Direct DocumentChunk input also checks section_id and amends_section metadata!
    chunk = _chunk(
        "c_rev1",
        "Updated rate is $245.00/hr for 2,000 hours.",
        section_id="REV-0001",
        amends_section="SEC-4.2.1,ITEM-0004-AB",
        amendment_number=1,
    )
    chunk_checks = verify_claims("Per REV-0001 and SEC-4.2.1, ITEM-0004-AB is $245.00/hr for 2,000 hours.", [chunk])
    assert all(c.supported_by == "chunk" for c in chunk_checks)

    # Bare string rejected instead of silently iterating character-by-character.
    with pytest.raises(TypeError, match="bare str/bytes"):
        verify_claims("Rate is $245.00", "Rate is $245.00")


def test_verify_against_chunks_builds_verification_report() -> None:
    c1 = _chunk("c1", "SLA-3.1 uptime is 99.9% with $245.00/hr support.", section_id="SLA-3.1")
    report_ok = verify_against_chunks(
        "Under SLA-3.1 uptime is 99.9% and total is $490.00.",
        [c1],
        cited_chunk_ids=["c1", "c1"],
        calculator_values=[490.0],
    )
    assert isinstance(report_ok, VerificationReport)
    assert report_ok.verified is True
    assert report_ok.cited_chunk_ids == ("c1",)
    assert report_ok.unknown_chunk_ids == ()
    assert report_ok.unsupported == ()
    payload = report_ok.to_dict()
    assert payload["verified"] is True
    assert payload["supported_by_chunk"] == 2
    assert payload["supported_by_calculator"] == 1
    assert payload["unsupported_claims"] == []

    report_bad = verify_against_chunks(
        "Under SLA-3.1 rate is $245.00/hr, cap $999.00.",
        {"c1": c1},
        cited_chunk_ids=["c1", "fabricated_id"],
    )
    assert report_bad.verified is False
    assert [c.text for c in report_bad.unsupported] == ["$999.00"]
    assert report_bad.unknown_chunk_ids == ("fabricated_id",)
    assert report_bad.to_dict()["unsupported_claims"] == [{"claim": "$999.00", "kind": "money"}]

    # Empty cited chunks is never verified even with zero claims.
    empty_report = VerificationReport(checks=(), unknown_chunk_ids=(), cited_chunk_ids=())
    assert empty_report.verified is False


# ---------------------------------------------------------------- 3. Thread-safe AgentLedger


def test_agent_ledger_basics_bounds_and_aliases() -> None:
    assert ToolRecord is ToolCallRecord
    ledger = AgentLedger("run_01")
    c1 = _chunk("c1", "alpha")
    c2 = _chunk("c2", "beta")
    assert ledger.register_chunks([c1, c2, c1]) == ("c1", "c2", "c1")
    assert [c.chunk_id for c in ledger.chunks] == ["c1", "c2"]
    assert ledger.chunk("c1") == c1
    assert ledger.chunk("missing") is None

    rec2 = ToolCallRecord(
        call_id="fc2", tool_name="calc", args={"expression": "2+2"}, summary="2 + 2 = 4.0", duration_ms=3, status="ok", seq=2
    )
    rec1 = ToolCallRecord(
        call_id="fc1", tool_name="search", args={"q": "x"}, summary="2 chunks", duration_ms=12, status="ok", chunk_ids=("c1", "c2"), seq=1
    )
    ledger.record_tool(rec2)
    ledger.record_tool(rec1)
    assert [r.call_id for r in ledger.tool_records] == ["fc1", "fc2"]
    assert ledger.tool_record("fc2") == rec2

    ledger.add_usage(embedding_tokens=10, rank_counts=2, bq_bytes=4096, bq_jobs=1, search=True)
    ledger.add_usage(embedding_tokens=5, bq_bytes=1024, bq_jobs=1, search=False)
    assert ledger.usage == RetrievalUsage(
        embedding_tokens=15, rank_billed_counts=2, bigquery_bytes=5120, bigquery_jobs=2, search_calls=1
    )

    ledger.add_calc_value(42)
    assert ledger.calc_values == (42.0,)

    vr = VerificationReport(
        checks=(ClaimCheck(Claim("$42.00", "money", 42.0), "calculator"),),
        unknown_chunk_ids=(),
        cited_chunk_ids=("c1",),
    )
    ledger.add_verification(vr)
    assert ledger.verifications == (vr,)

    long_text = "word " * 300
    summary = bounded_summary(long_text)
    assert len(summary) == MAX_SUMMARY_CHARS and summary.endswith("…")


def test_agent_ledger_enforces_bounds_atomically() -> None:
    small = AgentLedger("run_small", max_chunks=2, max_tool_records=2)
    small.register_chunks([_chunk("c1", "a")])
    # Batch of 2 new chunks would exceed max_chunks=2 -> atomic rejection leaves ledger at 1 chunk.
    with pytest.raises(AgentLedgerError):
        small.register_chunks([_chunk("c2", "b"), _chunk("c3", "c")])
    assert [c.chunk_id for c in small.chunks] == ["c1"]

    # Tool record limit
    for i in range(2):
        small.record_tool(
            ToolCallRecord(call_id=f"c{i}", tool_name="t", args={}, summary="ok", duration_ms=1, status="ok", seq=i + 1)
        )
    with pytest.raises(AgentLedgerError):
        small.record_tool(
            ToolCallRecord(call_id="c2", tool_name="t", args={}, summary="ok", duration_ms=1, status="ok", seq=3)
        )

    # Validation errors
    with pytest.raises(ValueError):
        AgentLedger("")
    with pytest.raises(TypeError):
        small.register_chunks(["not_a_chunk"])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        small.add_calc_value(float("nan"))
    with pytest.raises(TypeError):
        small.add_usage(embedding_tokens=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ToolCallRecord(call_id="", tool_name="t", args={}, summary="s", duration_ms=0, status="ok")
    with pytest.raises(ValueError):
        ToolCallRecord(call_id="c", tool_name="t", args={}, summary="s", duration_ms=0, status="invalid")
    with pytest.raises(ValueError):
        ToolCallRecord(call_id="c", tool_name="t", args={}, summary="s", duration_ms=-1, status="ok")
    with pytest.raises(ValueError):
        ToolCallRecord(call_id="c", tool_name="t", args={}, summary="s", duration_ms=0, status="ok", seq=True)  # type: ignore[arg-type]


def test_agent_ledger_is_thread_safe_under_concurrent_workers() -> None:
    ledger = AgentLedger("run_parallel", max_chunks=MAX_LEDGER_CHUNKS, max_tool_records=MAX_TOOL_RECORDS)
    workers = 8
    per_worker = 8  # 64 total tool calls == MAX_TOOL_RECORDS
    barrier = threading.Barrier(workers, timeout=5.0)

    def _worker(worker_id: int) -> None:
        barrier.wait()
        for j in range(per_worker):
            seq = ledger.next_seq()
            cid = f"w{worker_id}_c{j}"
            ledger.register_chunks([_chunk(cid, f"text {worker_id}-{j}"), _chunk("shared_chunk", "shared")])
            ledger.record_tool(
                ToolCallRecord(
                    call_id=f"call_{worker_id}_{j}",
                    tool_name="parallel_tool",
                    args={"worker": worker_id, "idx": j},
                    summary=bounded_summary(f"worker {worker_id} step {j}"),
                    duration_ms=j,
                    status="ok",
                    chunk_ids=(cid, "shared_chunk"),
                    seq=seq,
                )
            )
            ledger.add_usage(embedding_tokens=10, rank_counts=1, bq_bytes=100, bq_jobs=1, search=True)
            ledger.add_calc_value(float(worker_id * 100 + j))
            ledger.add_verification(
                VerificationReport(checks=(), unknown_chunk_ids=(), cited_chunk_ids=(cid,))
            )
            # Interleave snapshot reads with concurrent writes.
            _ = ledger.chunks
            _ = ledger.tool_records
            _ = ledger.usage

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_worker, w) for w in range(workers)]
        for fut in futures:
            fut.result()

    total = workers * per_worker
    assert len(ledger.chunks) == total + 1  # 64 distinct worker chunks + 1 shared chunk
    assert len(ledger.tool_records) == total
    assert [r.seq for r in ledger.tool_records] == list(range(1, total + 1))
    assert ledger.usage == RetrievalUsage(
        embedding_tokens=total * 10,
        rank_billed_counts=total,
        bigquery_bytes=total * 100,
        bigquery_jobs=total,
        search_calls=total,
    )
    assert len(ledger.calc_values) == total
    assert len(ledger.verifications) == total
