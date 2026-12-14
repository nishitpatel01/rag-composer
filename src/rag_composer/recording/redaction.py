"""Recursive secret and identity redaction for recordings and telemetry artifacts.

Replaces configured secret tokens (longest-first, so nested values such as
``<project>-bucket`` redact before ``<project>``) across strings, dictionary keys,
lists, and tuples up to a strict nesting bound, with optional regex scrubbing for
GCP project numbers (``projects/<digits>``) and PostgreSQL DSNs.
``assert_redacted`` verifies that none of the configured secrets or patterns
survive in the serialized output.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import re
from typing import Any

_MAX_DEPTH = 64
MAX_REDACTION_DEPTH = _MAX_DEPTH
_MIN_TOKEN_CHARS = 4
_PROJECT_NUMBER_RE = re.compile(r"projects/\d{6,}")
_DEFAULT_POSTGRES_DSN_RE = re.compile(
    r"postgres(?:ql)?://(?!\$\{(?:POSTGRES|ALLOYDB|CLOUDSQL)_DSN\})[^\s\"'`]+",
    re.IGNORECASE,
)
PROJECT_NUMBER_PLACEHOLDER = "projects/${GCP_PROJECT_NUMBER}"
POSTGRES_DSN_PLACEHOLDER = "postgresql://${POSTGRES_DSN}"


class RedactionError(RuntimeError):
    """Raised when a secret value survives redaction or an input exceeds safety bounds."""


def normalize_tokens(
    secret_tokens: Mapping[str, str] | Sequence[tuple[str, str]] | None,
    *,
    min_token_chars: int = _MIN_TOKEN_CHARS,
) -> tuple[tuple[str, str], ...]:
    """Normalize ``secret_tokens`` into unique ``(token, placeholder)`` pairs sorted longest-token-first."""
    if not isinstance(min_token_chars, int) or isinstance(min_token_chars, bool) or min_token_chars < 1:
        raise ValueError("min_token_chars must be an integer >= 1")
    if secret_tokens is None:
        return ()
    if isinstance(secret_tokens, Mapping):
        items = list(secret_tokens.items())
    elif isinstance(secret_tokens, Sequence) and not isinstance(secret_tokens, (str, bytes)):
        items = list(secret_tokens)
    else:
        raise TypeError("secret_tokens must be a Mapping[str, str] or sequence of (token, placeholder) pairs")

    pairs: dict[str, str] = {}
    for entry in items:
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise TypeError("each secret token entry must be a (token, placeholder) 2-tuple")
        raw_token, raw_placeholder = entry
        if raw_token is None:
            continue
        if not isinstance(raw_token, str) or not isinstance(raw_placeholder, str):
            raise TypeError("secret tokens and placeholders must be strings")
        token = raw_token.strip()
        if len(token) < min_token_chars:
            continue
        pairs[token] = raw_placeholder
    return tuple(sorted(pairs.items(), key=lambda kv: len(kv[0]), reverse=True))


def _build_postgres_dsn_re(placeholder: str) -> re.Pattern[str]:
    lower = placeholder.lower()
    suffix: str | None = None
    if lower.startswith("postgresql://"):
        suffix = placeholder[len("postgresql://") :]
    elif lower.startswith("postgres://"):
        suffix = placeholder[len("postgres://") :]
    if not suffix:
        return _DEFAULT_POSTGRES_DSN_RE
    return re.compile(
        rf"postgres(?:ql)?://(?!\$\{{(?:POSTGRES|ALLOYDB|CLOUDSQL)_DSN\}})(?!{re.escape(suffix)})[^\s\"'`]+",
        re.IGNORECASE,
    )


def _placeholder_label(placeholder: str, fallback: str) -> str:
    match = re.search(r"\$\{[^}]+\}", placeholder)
    return match.group(0) if match else fallback


class Redactor:
    """Reusable recursive redactor configured with explicit secret token mappings."""

    def __init__(
        self,
        secret_tokens: Mapping[str, str] | Sequence[tuple[str, str]] | None = None,
        *,
        redact_gcp_project_numbers: bool = True,
        redact_postgres_dsns: bool = True,
        min_token_chars: int = _MIN_TOKEN_CHARS,
        max_depth: int = _MAX_DEPTH,
        project_number_placeholder: str = PROJECT_NUMBER_PLACEHOLDER,
        postgres_dsn_placeholder: str = POSTGRES_DSN_PLACEHOLDER,
    ) -> None:
        if not isinstance(redact_gcp_project_numbers, bool):
            raise TypeError("redact_gcp_project_numbers must be a boolean")
        if not isinstance(redact_postgres_dsns, bool):
            raise TypeError("redact_postgres_dsns must be a boolean")
        if not isinstance(max_depth, int) or isinstance(max_depth, bool) or max_depth < 1:
            raise ValueError("max_depth must be an integer >= 1")
        if not isinstance(project_number_placeholder, str) or not project_number_placeholder:
            raise ValueError("project_number_placeholder must be a non-empty string")
        if not isinstance(postgres_dsn_placeholder, str) or not postgres_dsn_placeholder:
            raise ValueError("postgres_dsn_placeholder must be a non-empty string")

        self._tokens = normalize_tokens(secret_tokens, min_token_chars=min_token_chars)
        self.redact_gcp_project_numbers = redact_gcp_project_numbers
        self.redact_postgres_dsns = redact_postgres_dsns
        self.max_depth = max_depth
        self.project_number_placeholder = project_number_placeholder
        self.postgres_dsn_placeholder = postgres_dsn_placeholder
        self._postgres_dsn_re = _build_postgres_dsn_re(postgres_dsn_placeholder)

    @property
    def tokens(self) -> tuple[tuple[str, str], ...]:
        """Normalized ``(token, placeholder)`` pairs ordered longest-token-first."""
        return self._tokens

    def _redact_str(self, text: str) -> str:
        for token, placeholder in self._tokens:
            text = text.replace(token, placeholder)
        if self.redact_postgres_dsns:
            text = self._postgres_dsn_re.sub(self.postgres_dsn_placeholder, text)
        if self.redact_gcp_project_numbers:
            text = _PROJECT_NUMBER_RE.sub(self.project_number_placeholder, text)
        return text

    def redact_text(self, text: str) -> str:
        """Redact a single string."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        return self._redact_str(text)

    def redact_value(self, value: Any, *, _depth: int = 0) -> Any:
        """Recursively redact strings, dict keys, lists, and tuples (tuples become lists for JSON)."""
        if _depth > self.max_depth:
            raise RedactionError(
                f"recording nesting exceeds {self.max_depth} levels; refusing to write an unscanned document"
            )
        if isinstance(value, str):
            return self._redact_str(value)
        if isinstance(value, dict):
            return {
                self._redact_str(str(k)): self.redact_value(v, _depth=_depth + 1)
                for k, v in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [self.redact_value(v, _depth=_depth + 1) for v in value]
        if value is None or isinstance(value, (bool, int, float)):
            return value
        raise RedactionError(f"unsupported value type in recording: {type(value).__name__}")

    def redact(self, value: Any) -> Any:
        """Alias for ``redact_value``."""
        return self.redact_value(value)

    def assert_redacted(self, value: Any) -> None:
        """Raise ``RedactionError`` naming the placeholder of any configured secret still present."""
        try:
            blob = json.dumps(value, ensure_ascii=False)
        except TypeError as exc:
            raise RedactionError(f"unsupported value type in recording: {exc}") from exc

        leaked: list[str] = []
        for token, placeholder in self._tokens:
            escaped = json.dumps(token, ensure_ascii=False)[1:-1]
            if token in blob or escaped in blob:
                if placeholder not in leaked:
                    leaked.append(placeholder)
        if self.redact_postgres_dsns and self._postgres_dsn_re.search(blob):
            dsn_label = _placeholder_label(self.postgres_dsn_placeholder, "${POSTGRES_DSN}")
            if dsn_label not in leaked:
                leaked.append(dsn_label)
        if self.redact_gcp_project_numbers and _PROJECT_NUMBER_RE.search(blob):
            proj_label = _placeholder_label(self.project_number_placeholder, "${GCP_PROJECT_NUMBER}")
            if proj_label not in leaked:
                leaked.append(proj_label)
        if leaked:
            raise RedactionError(f"recording still contains identity values for {leaked}")


def redact_text(
    text: str,
    tokens: Mapping[str, str] | Sequence[tuple[str, str]] | None = (),
    *,
    redact_gcp_project_numbers: bool = True,
    redact_postgres_dsns: bool = True,
) -> str:
    """Functional helper: redact a single string with explicit tokens and optional regex scrubbers."""
    redactor = Redactor(
        tokens,
        redact_gcp_project_numbers=redact_gcp_project_numbers,
        redact_postgres_dsns=redact_postgres_dsns,
    )
    return redactor.redact_text(text)


def redact_value(
    value: Any,
    tokens: Mapping[str, str] | Sequence[tuple[str, str]] | None = (),
    _depth: int = 0,
    *,
    redact_gcp_project_numbers: bool = True,
    redact_postgres_dsns: bool = True,
) -> Any:
    """Functional helper: recursively redact strings, dict keys, lists, and tuples."""
    redactor = Redactor(
        tokens,
        redact_gcp_project_numbers=redact_gcp_project_numbers,
        redact_postgres_dsns=redact_postgres_dsns,
    )
    return redactor.redact_value(value, _depth=_depth)


def assert_redacted(
    value: Any,
    tokens: Mapping[str, str] | Sequence[tuple[str, str]] | None = (),
    *,
    redact_gcp_project_numbers: bool = True,
    redact_postgres_dsns: bool = True,
) -> None:
    """Functional helper: raise ``RedactionError`` if any configured secret or pattern survives in ``value``."""
    redactor = Redactor(
        tokens,
        redact_gcp_project_numbers=redact_gcp_project_numbers,
        redact_postgres_dsns=redact_postgres_dsns,
    )
    redactor.assert_redacted(value)


__all__ = [
    "MAX_REDACTION_DEPTH",
    "POSTGRES_DSN_PLACEHOLDER",
    "PROJECT_NUMBER_PLACEHOLDER",
    "RedactionError",
    "Redactor",
    "assert_redacted",
    "normalize_tokens",
    "redact_text",
    "redact_value",
]
