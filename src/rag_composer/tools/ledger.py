"""Thread-safe per-run agent ledger for tool calls, retrieved chunks, and usage.

One ``AgentLedger`` is instantiated per agent run and passed into tool handlers.
All mutations and snapshot reads are protected by a ``threading.RLock`` so
parallel tool executions (across worker threads or async threadpools) never
race. Collections are strictly bounded and fail loud via ``AgentLedgerError``
instead of silently dropping records.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import math
import threading
from typing import Any

from rag_composer.core.models import DocumentChunk
from rag_composer.tools.verifier import VerificationReport

MAX_LEDGER_CHUNKS = 200
MAX_TOOL_RECORDS = 64
MAX_SUMMARY_CHARS = 600


class AgentLedgerError(RuntimeError):
    """Raised when a per-run ledger bound is exceeded (too many chunks or tool calls)."""


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class ToolCallRecord:
    """One measured tool invocation, keyed by call id and ordered by sequence number."""

    call_id: str
    tool_name: str
    args: dict[str, Any]
    summary: str
    duration_ms: int
    status: str  # "ok" | "error"
    chunk_ids: tuple[str, ...] = ()
    seq: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.call_id, str) or not self.call_id.strip():
            raise ValueError("call_id must be a non-empty string")
        if not isinstance(self.tool_name, str) or not self.tool_name.strip():
            raise ValueError("tool_name must be a non-empty string")
        if not isinstance(self.args, dict):
            raise TypeError("args must be a dictionary")
        if not isinstance(self.summary, str):
            raise TypeError("summary must be a string")
        if not _is_strict_int(self.duration_ms) or self.duration_ms < 0:
            raise ValueError("duration_ms must be an integer >= 0")
        if self.status not in ("ok", "error"):
            raise ValueError(f"status must be 'ok' or 'error', got {self.status!r}")
        if not isinstance(self.chunk_ids, tuple) or not all(isinstance(cid, str) for cid in self.chunk_ids):
            raise TypeError("chunk_ids must be a tuple of strings")
        if not _is_strict_int(self.seq) or self.seq < 0:
            raise ValueError("seq must be an integer >= 0")


# Backwards-compatible alias for downstream adopters.
ToolRecord = ToolCallRecord


@dataclass(frozen=True)
class RetrievalUsage:
    """Accumulated billable side effects of tool invocations during a run."""

    embedding_tokens: int = 0
    rank_billed_counts: int = 0
    bigquery_bytes: int = 0
    bigquery_jobs: int = 0
    search_calls: int = 0


class AgentLedger:
    """Thread-safe, bounded per-run accumulator for tool state and provenance."""

    def __init__(
        self,
        run_id: str,
        *,
        max_chunks: int = MAX_LEDGER_CHUNKS,
        max_tool_records: int = MAX_TOOL_RECORDS,
    ) -> None:
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must be a non-empty string")
        if not _is_strict_int(max_chunks) or max_chunks < 1:
            raise ValueError("max_chunks must be an integer >= 1")
        if not _is_strict_int(max_tool_records) or max_tool_records < 1:
            raise ValueError("max_tool_records must be an integer >= 1")
        self.run_id = run_id
        self._max_chunks = max_chunks
        self._max_tool_records = max_tool_records
        self._lock = threading.RLock()
        self._seq = 0
        self._chunks: dict[str, DocumentChunk] = {}
        self._records: dict[str, ToolCallRecord] = {}
        self._usage = RetrievalUsage()
        self._calc_values: list[float] = []
        self._verifications: list[VerificationReport] = []

    # ---------------------------------------------------------------- chunks
    def register_chunks(self, chunks: Iterable[DocumentChunk]) -> tuple[str, ...]:
        """Atomically register retrieved chunks in first-seen order; raises ``AgentLedgerError`` on overflow."""
        batch = list(chunks)
        for chunk in batch:
            if not isinstance(chunk, DocumentChunk):
                raise TypeError("register_chunks expects DocumentChunk instances")
        with self._lock:
            new_unique: set[str] = set()
            for chunk in batch:
                if chunk.chunk_id not in self._chunks:
                    new_unique.add(chunk.chunk_id)
            if len(self._chunks) + len(new_unique) > self._max_chunks:
                raise AgentLedgerError(
                    f"more than {self._max_chunks} distinct chunks returned by tools in one run"
                )
            ids: list[str] = []
            for chunk in batch:
                self._chunks.setdefault(chunk.chunk_id, chunk)
                ids.append(chunk.chunk_id)
            return tuple(ids)

    def chunk(self, chunk_id: str) -> DocumentChunk | None:
        """Look up one registered chunk by ``chunk_id``."""
        with self._lock:
            return self._chunks.get(chunk_id)

    @property
    def chunks(self) -> tuple[DocumentChunk, ...]:
        """Every distinct chunk returned by any tool, in first-returned order."""
        with self._lock:
            return tuple(self._chunks.values())

    # ---------------------------------------------------------------- tool calls
    def next_seq(self) -> int:
        """Atomically allocate and return the next 1-based tool invocation sequence number."""
        with self._lock:
            self._seq += 1
            return self._seq

    def record_tool(self, record: ToolCallRecord) -> None:
        """Record one tool execution; raises ``AgentLedgerError`` when the per-run limit is exceeded."""
        if not isinstance(record, ToolCallRecord):
            raise TypeError("record must be a ToolCallRecord")
        with self._lock:
            if record.call_id not in self._records and len(self._records) >= self._max_tool_records:
                raise AgentLedgerError(f"more than {self._max_tool_records} tool calls in one run")
            self._records[record.call_id] = record

    def tool_record(self, call_id: str) -> ToolCallRecord | None:
        """Look up a recorded tool call by ``call_id``."""
        with self._lock:
            return self._records.get(call_id)

    @property
    def tool_records(self) -> tuple[ToolCallRecord, ...]:
        """Snapshot of executed tool calls ordered by ``seq``."""
        with self._lock:
            return tuple(sorted(self._records.values(), key=lambda r: r.seq))

    # ---------------------------------------------------------------- usage / calculator / verification
    def add_usage(
        self,
        *,
        embedding_tokens: int = 0,
        rank_counts: int = 0,
        bq_bytes: int = 0,
        bq_jobs: int = 0,
        search: bool = False,
    ) -> None:
        """Atomically accumulate retrieval/tool usage counters."""
        for name, val in (
            ("embedding_tokens", embedding_tokens),
            ("rank_counts", rank_counts),
            ("bq_bytes", bq_bytes),
            ("bq_jobs", bq_jobs),
        ):
            if not _is_strict_int(val):
                raise TypeError(f"{name} must be an integer, got {val!r}")
        if not isinstance(search, bool):
            raise TypeError("search must be a boolean")
        with self._lock:
            u = self._usage
            self._usage = RetrievalUsage(
                embedding_tokens=u.embedding_tokens + embedding_tokens,
                rank_billed_counts=u.rank_billed_counts + rank_counts,
                bigquery_bytes=u.bigquery_bytes + bq_bytes,
                bigquery_jobs=u.bigquery_jobs + bq_jobs,
                search_calls=u.search_calls + (1 if search else 0),
            )

    @property
    def usage(self) -> RetrievalUsage:
        """Current accumulated retrieval usage snapshot."""
        with self._lock:
            return self._usage

    def add_calc_value(self, value: float) -> None:
        """Record a finite calculator output value for downstream claim verification."""
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"calculator value must be a finite number, got {value!r}")
        with self._lock:
            if len(self._calc_values) >= self._max_tool_records:
                raise AgentLedgerError("too many calculator results in one run")
            self._calc_values.append(float(value))

    @property
    def calc_values(self) -> tuple[float, ...]:
        """Snapshot of recorded calculator outputs."""
        with self._lock:
            return tuple(self._calc_values)

    def add_verification(self, report: VerificationReport) -> None:
        """Record a claim verification report."""
        if not isinstance(report, VerificationReport):
            raise TypeError("report must be a VerificationReport")
        with self._lock:
            if len(self._verifications) >= self._max_tool_records:
                raise AgentLedgerError("too many verification calls in one run")
            self._verifications.append(report)

    @property
    def verifications(self) -> tuple[VerificationReport, ...]:
        """Snapshot of recorded verification reports."""
        with self._lock:
            return tuple(self._verifications)


def bounded_summary(text: str) -> str:
    """Normalize whitespace and cap a tool result summary to ``MAX_SUMMARY_CHARS``."""
    collapsed = " ".join(str(text).split())
    return collapsed if len(collapsed) <= MAX_SUMMARY_CHARS else collapsed[: MAX_SUMMARY_CHARS - 1] + "…"


__all__ = [
    "AgentLedger",
    "AgentLedgerError",
    "MAX_LEDGER_CHUNKS",
    "MAX_SUMMARY_CHARS",
    "MAX_TOOL_RECORDS",
    "RetrievalUsage",
    "ToolCallRecord",
    "ToolRecord",
    "bounded_summary",
]
