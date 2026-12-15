"""Thread-safe PostgreSQL connection pool with transaction-scoped Row-Level Security (RLS).

Wraps ``psycopg_pool.ConnectionPool`` behind a lazy import (``[pgvector]`` extra) so importing
this module loads zero third-party dependencies.

Security invariants:
* ``autocommit=False`` is enforced unconditionally at both config validation and connection
  acquisition time (fail-closed ``RuntimeError``), because PostgreSQL ``SET LOCAL`` and
  ``set_config(name, value, true)`` only scope to an explicit transaction block.
* Every ``rls_transaction`` enters an explicit ``with conn.transaction():`` block and executes
  parameterized ``SELECT set_config(%s, %s, true)`` for the configured RLS setting,
  ``statement_timeout``, and any validated caller-supplied ``extra_settings``. On exception,
  the transaction rolls back cleanly so zero transaction-local state can leak across pooled callers.
* ``conninfo`` (including embedded credentials) is never rendered in ``__repr__``, ``to_dict()``,
  ``stats()``, or raised error messages.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
import math
import re
import threading
from typing import Any, Callable
from urllib.parse import unquote, urlsplit

from rag_composer.recording.redaction import redact_text

DEFAULT_RLS_SETTING_NAME = "app.caller_groups"
REDACTED_CONNINFO = "<REDACTED>"
_MISSING = object()
_MIN_EXTRACTED_SECRET_LEN = 4

RLS_SETTING_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*$")
RLS_GROUP_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_KV_PASSWORD_RE = re.compile(r"\b(password\s*=\s*)(?:'(?:\\.|[^'])*'|\"(?:\\.|[^\"])*\"|\S+)", re.IGNORECASE)
_PROJECT_NUMBER_RE = re.compile(r"projects/\d+")


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def validate_rls_setting_name(name: str, *, field_name: str = "rls_setting_name") -> str:
    """Validate a two-part custom/extension PostgreSQL GUC name (``prefix.name``)."""
    if not isinstance(name, str) or not RLS_SETTING_NAME_RE.fullmatch(name):
        raise ValueError(
            f"{field_name} must match '^[a-z][a-z0-9_]*\\.[a-z][a-z0-9_]*$', got {name!r}"
        )
    prefix, suffix = name.split(".", 1)
    if len(prefix) > 63 or len(suffix) > 63:
        raise ValueError(f"{field_name} segments must each be <= 63 characters, got {name!r}")
    return name


def validate_rls_group(group: str) -> str:
    """Validate a single ACL group identifier safe for comma-joined ``string_to_array`` RLS policies."""
    if not isinstance(group, str) or not RLS_GROUP_RE.fullmatch(group):
        raise ValueError(
            f"Invalid RLS group identifier {group!r}; expected [A-Za-z0-9][A-Za-z0-9_.:-]{{0,127}} (no commas or whitespace)"
        )
    return group


def normalize_caller_groups(caller_groups: Sequence[str] | None) -> tuple[str, ...]:
    """Validate and deduplicate (order-preserving) caller ACL groups; ``None`` or empty -> ``()``."""
    if caller_groups is None:
        return ()
    if isinstance(caller_groups, (str, bytes)) or not isinstance(caller_groups, Sequence):
        raise TypeError("caller_groups must be a sequence of group name strings or None")
    return tuple(dict.fromkeys(validate_rls_group(g) for g in caller_groups))


def format_caller_groups_setting(caller_groups: Sequence[str] | None) -> str:
    """Serialize validated caller groups to comma-joined text (``""`` when empty/unrestricted)."""
    return ",".join(normalize_caller_groups(caller_groups))


def _extract_conninfo_secrets(conninfo: str) -> tuple[str, ...]:
    raw = conninfo.strip()
    if not raw:
        return ()
    secrets: list[str] = [raw]
    if "://" in raw:
        try:
            parsed = urlsplit(raw)
        except ValueError:
            parsed = None
        if parsed is not None and parsed.password:
            for candidate in (parsed.password, unquote(parsed.password)):
                if len(candidate) >= _MIN_EXTRACTED_SECRET_LEN:
                    secrets.append(candidate)
    for match in _KV_PASSWORD_RE.finditer(raw):
        full_val = match.group(0).split("=", 1)[1].strip()
        if len(full_val) >= 2 and full_val[0] == full_val[-1] and full_val[0] in ("'", '"'):
            full_val = full_val[1:-1]
        elif "&" in full_val and "://" in raw:
            full_val = full_val.split("&", 1)[0]
        for candidate in (full_val, unquote(full_val)):
            if len(candidate) >= _MIN_EXTRACTED_SECRET_LEN:
                secrets.append(candidate)
    return tuple(dict.fromkeys(secrets))


def redact_conninfo(
    message: str,
    conninfo: str = "",
    *,
    project_id: str = "",
    extra_tokens: Sequence[str] = (),
) -> str:
    """Scrub PostgreSQL DSNs, embedded passwords, key=value passwords, and GCP project IDs/numbers."""
    text = str(message or "")
    raw_conn = conninfo.strip() if isinstance(conninfo, str) else ""
    if raw_conn:
        text = text.replace(raw_conn, "postgresql://${POSTGRES_DSN}")
    token_pairs: list[tuple[str, str]] = []
    for secret in _extract_conninfo_secrets(raw_conn):
        if secret != raw_conn:
            token_pairs.append((secret, REDACTED_CONNINFO))
    clean_project = project_id.strip() if isinstance(project_id, str) else ""
    if clean_project:
        token_pairs.append((clean_project, "${GCP_PROJECT_ID}"))
    for tok in extra_tokens:
        if isinstance(tok, str) and tok.strip():
            token_pairs.append((tok.strip(), REDACTED_CONNINFO))
    text = redact_text(text, token_pairs, redact_gcp_project_numbers=True, redact_postgres_dsns=True)
    text = _KV_PASSWORD_RE.sub(rf"\1{REDACTED_CONNINFO}", text)
    text = _PROJECT_NUMBER_RE.sub("projects/${GCP_PROJECT_NUMBER}", text)
    return text


def _import_psycopg_pool() -> Any:
    try:
        from psycopg_pool import ConnectionPool
    except ImportError as exc:
        raise ModuleNotFoundError(
            "RlsConnectionPool requires the [pgvector] extra: pip install 'rag-composer[pgvector]'",
            name="psycopg_pool",
        ) from exc
    return ConnectionPool


@dataclass(frozen=True)
class PostgresPoolConfig:
    """Immutable, validated configuration for :class:`RlsConnectionPool`.

    ``conninfo`` is redacted in ``__repr__``, ``to_dict()``, and validation errors.
    """

    conninfo: str = field(repr=False)
    min_size: int = 0
    max_size: int = 8
    timeout: float = 15.0
    max_idle: float = 300.0
    max_lifetime: float = 1800.0
    statement_timeout_ms: int = 30_000
    rls_setting_name: str = DEFAULT_RLS_SETTING_NAME
    autocommit: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.conninfo, str) or not self.conninfo.strip():
            raise ValueError("conninfo must be a non-empty string")
        if "\x00" in self.conninfo:
            raise ValueError("conninfo must not contain NUL bytes")
        if not _is_strict_int(self.min_size) or self.min_size < 0:
            raise ValueError(f"min_size must be an integer >= 0, got {self.min_size!r}")
        if not _is_strict_int(self.max_size) or self.max_size < max(1, self.min_size):
            raise ValueError(
                f"max_size must be an integer >= max(1, min_size) ({max(1, self.min_size)}), got {self.max_size!r}"
            )
        for field_name in ("timeout", "max_idle", "max_lifetime"):
            val = getattr(self, field_name)
            if not _is_finite_number(val) or float(val) <= 0.0:
                raise ValueError(f"{field_name} must be a finite number > 0, got {val!r}")
        if not _is_strict_int(self.statement_timeout_ms) or self.statement_timeout_ms < 1:
            raise ValueError(
                f"statement_timeout_ms must be an integer >= 1, got {self.statement_timeout_ms!r}"
            )
        validate_rls_setting_name(self.rls_setting_name, field_name="rls_setting_name")
        if not isinstance(self.autocommit, bool):
            raise TypeError(f"autocommit must be a bool, got {type(self.autocommit).__name__}")
        if self.autocommit:
            raise ValueError(
                "autocommit=True is forbidden for PostgresPoolConfig; "
                "SET LOCAL / set_config(..., true) requires an explicit transaction"
            )

    def __repr__(self) -> str:
        return (
            f"PostgresPoolConfig(conninfo={REDACTED_CONNINFO!r}, min_size={self.min_size}, "
            f"max_size={self.max_size}, timeout={self.timeout}, max_idle={self.max_idle}, "
            f"max_lifetime={self.max_lifetime}, statement_timeout_ms={self.statement_timeout_ms}, "
            f"rls_setting_name={self.rls_setting_name!r}, autocommit={self.autocommit})"
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration with ``conninfo`` redacted."""
        return {
            "conninfo": REDACTED_CONNINFO,
            "min_size": self.min_size,
            "max_size": self.max_size,
            "timeout": float(self.timeout),
            "max_idle": float(self.max_idle),
            "max_lifetime": float(self.max_lifetime),
            "statement_timeout_ms": self.statement_timeout_ms,
            "rls_setting_name": self.rls_setting_name,
            "autocommit": self.autocommit,
        }

    def model_dump(self) -> dict[str, Any]:
        """Alias for :meth:`to_dict`."""
        return self.to_dict()


class RlsConnectionPool:
    """Lazy, thread-safe PostgreSQL connection pool enforcing transaction-scoped RLS settings."""

    def __init__(
        self,
        config: PostgresPoolConfig,
        *,
        pool: Any | None = None,
        pool_factory: Callable[..., Any] | None = None,
    ) -> None:
        if not isinstance(config, PostgresPoolConfig):
            raise TypeError("config must be a PostgresPoolConfig instance")
        if pool is not None and pool_factory is not None:
            raise ValueError("Specify at most one of 'pool' or 'pool_factory'")
        if pool_factory is not None and not callable(pool_factory):
            raise TypeError("pool_factory must be callable or None")
        self._config = config
        self._pool: Any | None = pool
        self._pool_factory = pool_factory
        self._opened = False
        self._closed = False
        self._lock = threading.Lock()

    @property
    def config(self) -> PostgresPoolConfig:
        """Return the immutable pool configuration."""
        return self._config

    @property
    def is_open(self) -> bool:
        """True once the underlying pool has been opened and not yet closed."""
        with self._lock:
            return self._opened and not self._closed

    @property
    def is_closed(self) -> bool:
        """True after :meth:`close` has been called."""
        with self._lock:
            return self._closed

    def redact(self, message: str, *, project_id: str = "") -> str:
        """Redact this pool's ``conninfo`` and credentials from ``message``."""
        return redact_conninfo(message, self._config.conninfo, project_id=project_id)

    def _raise_sanitized(self, exc: Exception) -> None:
        raw = str(exc)
        safe = self.redact(raw)
        if safe != raw:
            raise RuntimeError(safe) from None
        raise exc

    def _ensure_open(self) -> Any:
        with self._lock:
            if self._closed:
                raise RuntimeError("RlsConnectionPool is closed")
            if self._pool is None:
                factory = self._pool_factory or _import_psycopg_pool()
                try:
                    self._pool = factory(
                        conninfo=self._config.conninfo,
                        min_size=self._config.min_size,
                        max_size=self._config.max_size,
                        open=False,
                        timeout=float(self._config.timeout),
                        max_idle=float(self._config.max_idle),
                        max_lifetime=float(self._config.max_lifetime),
                        kwargs={"autocommit": False},
                    )
                except ModuleNotFoundError:
                    raise
                except Exception as exc:
                    self._raise_sanitized(exc)
            if not self._opened:
                open_fn = getattr(self._pool, "open", None)
                if callable(open_fn):
                    try:
                        open_fn()
                    except ModuleNotFoundError:
                        raise
                    except Exception as exc:
                        self._raise_sanitized(exc)
                self._opened = True
            return self._pool

    def open(self) -> None:
        """Construct (with ``open=False``) and open the underlying pool (idempotent, thread-safe)."""
        self._ensure_open()

    def close(self) -> None:
        """Close the underlying pool if open (idempotent, thread-safe; never imports ``psycopg_pool``)."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            pool = self._pool
            self._opened = False
        if pool is not None:
            close_fn = getattr(pool, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception as exc:
                    self._raise_sanitized(exc)

    def __enter__(self) -> RlsConnectionPool:
        self.open()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @contextmanager
    def connection(self, timeout: float | None = None) -> Iterator[Any]:
        """Acquire a connection from the pool, opening lazily on first use."""
        if timeout is not None and (not _is_finite_number(timeout) or float(timeout) <= 0.0):
            raise ValueError(f"timeout must be a finite number > 0 or None, got {timeout!r}")
        pool = self._ensure_open()
        try:
            ctx = pool.connection() if timeout is None else pool.connection(timeout=float(timeout))
        except ModuleNotFoundError:
            raise
        except Exception as exc:
            self._raise_sanitized(exc)
        try:
            with ctx as conn:
                yield conn
        except ModuleNotFoundError:
            raise
        except Exception as exc:
            self._raise_sanitized(exc)

    @contextmanager
    def rls_transaction(
        self,
        caller_groups: Sequence[str] | None = None,
        *,
        extra_settings: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> Iterator[Any]:
        """Acquire a connection inside an explicit transaction with transaction-local RLS GUCs set.

        Raises ``RuntimeError`` fail-closed if the acquired connection does not have ``autocommit is False``.
        """
        groups_value = format_caller_groups_setting(caller_groups)
        normalized_extra: list[tuple[str, str]] = []
        if extra_settings is not None:
            if not isinstance(extra_settings, Mapping):
                raise TypeError("extra_settings must be a Mapping[str, str] or None")
            for raw_key, raw_val in extra_settings.items():
                key = validate_rls_setting_name(raw_key, field_name="extra_settings key")
                if key == self._config.rls_setting_name:
                    raise ValueError(
                        f"extra_settings cannot override rls_setting_name ({self._config.rls_setting_name!r}); "
                        "pass caller_groups instead"
                    )
                if not isinstance(raw_val, str) or "\x00" in raw_val:
                    raise ValueError(f"extra_settings[{key!r}] must be a string without NUL bytes")
                normalized_extra.append((key, raw_val))

        timeout_value = f"{self._config.statement_timeout_ms}ms"
        with self.connection(timeout=timeout) as conn:
            if getattr(conn, "autocommit", _MISSING) is not False:
                raise RuntimeError(
                    "RlsConnectionPool requires autocommit=False on every acquired connection "
                    "so SET LOCAL / set_config(..., true) remains strictly scoped to the transaction"
                )
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute("SELECT set_config(%s, %s, true);", (self._config.rls_setting_name, groups_value))
                    cur.execute("SELECT set_config('statement_timeout', %s, true);", (timeout_value,))
                    for key, val in normalized_extra:
                        cur.execute("SELECT set_config(%s, %s, true);", (key, val))
                yield conn

    def stats(self) -> dict[str, Any]:
        """Return pool metadata and driver statistics without opening the pool or exposing ``conninfo``."""
        with self._lock:
            pool = self._pool
            opened = self._opened
            closed = self._closed
        out: dict[str, Any] = {
            "opened": opened,
            "closed": closed,
            "min_size": self._config.min_size,
            "max_size": self._config.max_size,
            "rls_setting_name": self._config.rls_setting_name,
        }
        if pool is not None:
            get_stats = getattr(pool, "get_stats", None)
            if callable(get_stats):
                raw_stats = get_stats()
                if isinstance(raw_stats, Mapping):
                    for key, val in raw_stats.items():
                        low = str(key).lower()
                        if "conninfo" in low or "password" in low or "dsn" in low:
                            continue
                        out[str(key)] = val
        return out

    def __repr__(self) -> str:
        with self._lock:
            opened = self._opened
            closed = self._closed
        return (
            f"RlsConnectionPool(min_size={self._config.min_size}, max_size={self._config.max_size}, "
            f"opened={opened}, closed={closed}, rls_setting_name={self._config.rls_setting_name!r})"
        )


__all__ = [
    "DEFAULT_RLS_SETTING_NAME",
    "PostgresPoolConfig",
    "REDACTED_CONNINFO",
    "RLS_GROUP_RE",
    "RLS_SETTING_NAME_RE",
    "RlsConnectionPool",
    "format_caller_groups_setting",
    "normalize_caller_groups",
    "redact_conninfo",
    "validate_rls_group",
    "validate_rls_setting_name",
]
