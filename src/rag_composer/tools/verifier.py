"""Deterministic claim extraction and verification against retrieved chunks.

Extracts structured claims from a draft answer and verifies each one against the
text and metadata of cited chunks (and optional calculator outputs for derived
numeric figures):

* Identifier / clause claims (e.g. ``SEC-4.2.1``, ``SLA-3.1``, ``CTRL-SOC2-CC6.1``)
  are supported when the identifier occurs (case-insensitive) in a cited chunk's
  content, ``section_id``, or ``amends_section``.
* Numeric claims (currency amounts such as ``$465,500.00`` or ``$1.5M``,
  percentages such as ``5%``, and unit quantities such as ``2,000 hours`` or
  ``6,000 TB``) are supported when an equivalent value occurs in the cited chunks
  or matches a calculator output.

Pure functions with bounded input sizes; zero third-party dependencies.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import math
import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from rag_composer.core.models import DocumentChunk

MAX_DRAFT_CHARS = 20000
MAX_CLAIMS = 80
_MULTIPLIERS: dict[str, float] = {
    "k": 1e3,
    "thousand": 1e3,
    "m": 1e6,
    "million": 1e6,
    "b": 1e9,
    "billion": 1e9,
}
CLAUSE_RE = re.compile(r"\b(?:[A-Z][A-Z0-9]{1,9}-)+(?:\d+(?:\.\d+)*|[A-Z]{1,3}\d+(?:\.\d+)*)(?:-[A-Z]{2})?\b")
_MONEY_RE = re.compile(r"\$\s?(\d[\d,]*(?:\.\d+)?)(?:\s?(k|m|b|thousand|million|billion)\b)?", re.IGNORECASE)
_PERCENT_RE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s?%")
_QUANTITY_RE = re.compile(
    r"(?<![\w.$-])(\d[\d,]*(?:\.\d+)?)\s?(hours?|hrs?|hr|TB|PB|GB|nodes?|slots?|minutes?|mins?|seconds?|days?|months?|years?)\b",
    re.IGNORECASE,
)
_ANY_NUMBER_RE = re.compile(r"(?<![A-Za-z])(\d[\d,]*(?:\.\d+)?)")


@dataclass(frozen=True)
class Claim:
    """Single verifiable claim extracted from a draft answer."""

    text: str
    kind: str  # "clause" | "money" | "percent" | "quantity"
    value: float | None = None


@dataclass(frozen=True)
class ClaimCheck:
    """Verification outcome for a single extracted claim."""

    claim: Claim
    supported_by: str  # "chunk" | "calculator" | ""


@dataclass(frozen=True)
class VerificationReport:
    """Structured report of verified, unsupported, and unknown citation claims."""

    checks: tuple[ClaimCheck, ...]
    unknown_chunk_ids: tuple[str, ...]
    cited_chunk_ids: tuple[str, ...]

    @property
    def unsupported(self) -> tuple[Claim, ...]:
        """All extracted claims lacking support in cited chunks or calculator outputs."""
        return tuple(c.claim for c in self.checks if not c.supported_by)

    @property
    def verified(self) -> bool:
        """True only when at least one valid chunk was cited and every claim is supported."""
        return bool(self.cited_chunk_ids) and not self.unsupported and not self.unknown_chunk_ids

    def to_dict(self) -> dict[str, Any]:
        """Serialize the verification report to a JSON-ready dictionary."""
        return {
            "status": "ok",
            "verified": self.verified,
            "checked_claims": len(self.checks),
            "supported_by_chunk": sum(1 for c in self.checks if c.supported_by == "chunk"),
            "supported_by_calculator": sum(1 for c in self.checks if c.supported_by == "calculator"),
            "unsupported_claims": [{"claim": c.text, "kind": c.kind} for c in self.unsupported],
            "unknown_chunk_ids": list(self.unknown_chunk_ids),
            "cited_chunk_ids": list(self.cited_chunk_ids),
        }


def _to_float(raw: str, suffix: str | None = None) -> float | None:
    """Parse a regex-matched number (with optional scale suffix) into a finite float."""
    value = float(raw.replace(",", ""))
    if suffix:
        value *= _MULTIPLIERS.get(suffix.lower(), 1.0)
    return value if math.isfinite(value) else None


def _spans_overlap(span: tuple[int, int], taken: list[tuple[int, int]]) -> bool:
    return any(span[0] < end and start < span[1] for start, end in taken)


def _source_text(item: str | DocumentChunk) -> str:
    if isinstance(item, str):
        return item
    content = getattr(item, "content", None)
    if isinstance(content, str):
        section_id = getattr(item, "section_id", None) or ""
        amends_section = getattr(item, "amends_section", None) or ""
        return f"{content}\n{section_id}\n{amends_section}"
    raise TypeError(f"cited source must be a str or DocumentChunk, got {type(item).__name__}")


def extract_claims(draft: str) -> tuple[Claim, ...]:
    """Extract distinct clause ids, currency amounts, percentages, and quantities (up to ``MAX_CLAIMS``)."""
    if not isinstance(draft, str):
        raise TypeError("draft must be a string")
    text = draft[:MAX_DRAFT_CHARS]
    claims: list[Claim] = []
    taken: list[tuple[int, int]] = []
    for kind, pattern in (
        ("clause", CLAUSE_RE),
        ("money", _MONEY_RE),
        ("percent", _PERCENT_RE),
        ("quantity", _QUANTITY_RE),
    ):
        for match in pattern.finditer(text):
            if _spans_overlap(match.span(), taken):
                continue
            taken.append(match.span())
            if kind == "clause":
                claims.append(Claim(text=match.group(0), kind=kind))
                continue
            suffix = match.group(2) if kind == "money" and match.lastindex and match.lastindex >= 2 else None
            value = _to_float(match.group(1), suffix)
            if value is not None:
                claims.append(Claim(text=match.group(0).strip(), kind=kind, value=value))
    unique = list({(c.kind, c.text.upper()): c for c in claims}.values())
    return tuple(unique[:MAX_CLAIMS])


def numbers_in(texts: Iterable[str]) -> frozenset[float]:
    """Extract every number present in ``texts`` (including decimal forms of percentages and scaled currency)."""
    out: set[float] = set()
    for text in texts:
        for match in _ANY_NUMBER_RE.finditer(text):
            value = _to_float(match.group(1))
            if value is not None:
                out.add(round(value, 6))
        for match in _PERCENT_RE.finditer(text):
            value = _to_float(match.group(1))
            if value is not None:
                out.add(round(value / 100.0, 6))
        for match in _MONEY_RE.finditer(text):
            suffix = match.group(2) if match.lastindex and match.lastindex >= 2 else None
            if suffix:
                value = _to_float(match.group(1), suffix)
                if value is not None:
                    out.add(round(value, 6))
    return frozenset(out)


def _matches(value: float, pool: Iterable[float]) -> bool:
    return any(math.isclose(value, p, rel_tol=1e-9, abs_tol=0.005) for p in pool)


def _clause_supported(claim: Claim, haystack_upper: str) -> bool:
    return claim.text.upper() in haystack_upper


def verify_claims(
    draft: str,
    cited_texts: Sequence[str | DocumentChunk],
    calculator_values: Iterable[float] = (),
) -> tuple[ClaimCheck, ...]:
    """Check every claim in ``draft`` against ``cited_texts`` (strings or ``DocumentChunk``s) and calculator outputs."""
    if isinstance(cited_texts, (str, bytes)):
        raise TypeError("cited_texts must be a sequence of strings or DocumentChunk instances, not a bare str/bytes")
    resolved_texts = [_source_text(item) for item in cited_texts]
    haystack = "\n".join(resolved_texts).upper()
    chunk_numbers = numbers_in(resolved_texts)
    calc = tuple(round(float(v), 6) for v in calculator_values)
    checks: list[ClaimCheck] = []
    for claim in extract_claims(draft):
        if claim.kind == "clause":
            checks.append(ClaimCheck(claim, "chunk" if _clause_supported(claim, haystack) else ""))
            continue
        assert claim.value is not None
        candidates = (claim.value, claim.value / 100.0) if claim.kind == "percent" else (claim.value,)
        if any(_matches(v, chunk_numbers) for v in candidates):
            checks.append(ClaimCheck(claim, "chunk"))
        elif any(_matches(v, calc) for v in candidates):
            checks.append(ClaimCheck(claim, "calculator"))
        else:
            checks.append(ClaimCheck(claim, ""))
    return tuple(checks)


# Backwards-compatible alias for downstream adopters.
check_claims = verify_claims


def verify_against_chunks(
    draft: str,
    chunks: Sequence[DocumentChunk] | Mapping[str, DocumentChunk],
    cited_chunk_ids: Sequence[str] | None = None,
    *,
    calculator_values: Iterable[float] = (),
) -> VerificationReport:
    """Verify ``draft`` against retrieved ``DocumentChunk`` objects and return a ``VerificationReport``."""
    if not isinstance(draft, str):
        raise TypeError("draft must be a string")
    if isinstance(chunks, Mapping):
        by_id: dict[str, DocumentChunk] = dict(chunks)
    else:
        if isinstance(chunks, (str, bytes)):
            raise TypeError("chunks must be a sequence or mapping of DocumentChunk instances")
        by_id = {}
        for chunk in chunks:
            cid = getattr(chunk, "chunk_id", None)
            if not isinstance(cid, str) or not cid:
                raise TypeError("chunks must contain DocumentChunk instances with a non-empty chunk_id")
            by_id.setdefault(cid, chunk)

    if cited_chunk_ids is None:
        known = tuple(by_id.keys())
        unknown: tuple[str, ...] = ()
    else:
        if isinstance(cited_chunk_ids, (str, bytes)):
            raise TypeError("cited_chunk_ids must be a sequence of chunk_id strings")
        deduped = tuple(dict.fromkeys(str(cid).strip() for cid in cited_chunk_ids if str(cid).strip()))
        known = tuple(cid for cid in deduped if cid in by_id)
        unknown = tuple(cid for cid in deduped if cid not in by_id)

    cited_chunks = [by_id[cid] for cid in known]
    checks = verify_claims(draft, cited_chunks, calculator_values)
    return VerificationReport(checks=checks, unknown_chunk_ids=unknown, cited_chunk_ids=known)


__all__ = [
    "CLAUSE_RE",
    "Claim",
    "ClaimCheck",
    "MAX_CLAIMS",
    "MAX_DRAFT_CHARS",
    "VerificationReport",
    "check_claims",
    "extract_claims",
    "numbers_in",
    "verify_against_chunks",
    "verify_claims",
]
