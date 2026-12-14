"""Filesystem-backed recording store with lightweight metadata caching.

Recordings live at ``<root>/<engine>/<synthesis_model>__<judge_model>/<question_id>.json``
(or under ``<root>/_dev/...`` for synthetic development fixtures) and follow the
envelope::

    {
        "header": {...provenance...},
        "events": [stage events with monotonic integer t_rel_ms],
        "result": EngineResult dict,
        "evaluation": EvalOutcome dict or null,
    }

Synthetic development fixtures (``header.synthetic_dev_fixture = true``) are
refused unless ``allow_dev_fixtures=True`` is explicitly enabled. Restricted ACL
persona recordings are identified by a configurable ``acl_marker`` substring
(default ``"__acl_"``) with zero cross-package imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import sys
import threading
from typing import Any

_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}$")
_REQUIRED_HEADER_KEYS: tuple[str, ...] = (
    "format_version",
    "recorded_at",
    "project_id",
    "demo_mode",
    "model_ids",
    "git_sha",
    "app_version",
    "engine",
    "question_id",
)
_MAX_RECORDING_BYTES = 8 * 1024 * 1024
_MAX_EVENTS = 2000
_MAX_LISTED_FILES = 2000
_MAX_CACHED_ROOTS = 32
DEV_FIXTURES_DIRNAME = "_dev"
PAIR_SEPARATOR = "__"
RECORDING_FORMAT_VERSION = 1
DEFAULT_ACL_MARKER = "__acl_"


class RecordingError(RuntimeError):
    """Base class for recording store failures."""


class RecordingNotFound(RecordingError):
    """No recording exists for the requested ``(engine, pair, question_id)``."""


class RecordingRefused(RecordingError):
    """A recording exists but is refused (synthetic dev fixture without opt-in)."""


class RecordingInvalid(RecordingError):
    """A recording file or payload is malformed."""


def is_acl_recording_question_id(question_id: str, acl_marker: str = DEFAULT_ACL_MARKER) -> bool:
    """Return True when ``question_id`` encodes a restricted ACL persona recording."""
    return isinstance(question_id, str) and bool(acl_marker) and acl_marker in question_id


@dataclass(frozen=True)
class Recording:
    """One recorded engine execution and optional evaluation."""

    header: dict[str, Any]
    events: tuple[dict[str, Any], ...]
    result: dict[str, Any]
    evaluation: dict[str, Any] | None
    path: str = ""

    @property
    def engine(self) -> str:
        return str(self.header["engine"])

    @property
    def question_id(self) -> str:
        return str(self.header["question_id"])

    @property
    def is_dev_fixture(self) -> bool:
        return bool(self.header.get("synthetic_dev_fixture", False))

    @property
    def pair(self) -> tuple[str, str]:
        """``(synthesis_model, judge_model)`` pair that produced this recording."""
        ids = self.header.get("model_ids") if isinstance(self.header.get("model_ids"), dict) else {}
        synthesis = self.header.get("synthesis_model") or ids.get("generation")
        judge = self.header.get("judge_model") or ids.get("judge")
        if not isinstance(synthesis, str) or not synthesis or not isinstance(judge, str) or not judge:
            raise RecordingInvalid(f"Recording {self.path} header names no synthesis/judge model pair")
        return synthesis, judge

    def to_json_dict(self) -> dict[str, Any]:
        """Serialize the recording envelope to a JSON-ready dictionary."""
        return {
            "header": self.header,
            "events": list(self.events),
            "result": self.result,
            "evaluation": self.evaluation,
        }


@dataclass(frozen=True, slots=True)
class RecordingSummary:
    """Lightweight metadata index entry for one recording (no full ``events`` or ``retrieved_chunks``)."""

    engine: str
    question_id: str
    synthesis_model: str | None
    judge_model: str | None
    is_dev_fixture: bool
    recorded_at: str | None
    git_sha: str | None
    demo_mode: str | None
    access_persona: str | None
    caller_groups: tuple[str, ...]
    latency_ms: int | None
    cost_usd: float | None
    engine_cost_usd: float | None
    judge_cost_usd: float | None
    groundedness: float | None = None
    qa_relevance: float | None = None
    context_precision: float | None = None
    eval_judge_model: str | None = None
    eval_reference_answer_used: bool | None = None
    eval_duration_ms: int | None = None
    has_evaluation: bool = False
    _malformed_evaluation: dict[str, Any] | None = None
    path: str = ""

    @property
    def pair(self) -> tuple[str, str]:
        """``(synthesis_model, judge_model)`` pair that produced this recording."""
        if not self.synthesis_model or not self.judge_model:
            raise RecordingInvalid(f"Recording {self.path} header names no synthesis/judge model pair")
        return self.synthesis_model, self.judge_model

    @property
    def header(self) -> dict[str, Any]:
        """Compact header dictionary reconstructed on demand without retaining full recording JSON."""
        out: dict[str, Any] = {
            "engine": self.engine,
            "question_id": self.question_id,
            "recorded_at": self.recorded_at,
            "git_sha": self.git_sha,
            "demo_mode": self.demo_mode,
        }
        if self.synthesis_model:
            out["synthesis_model"] = self.synthesis_model
        if self.judge_model:
            out["judge_model"] = self.judge_model
        if self.is_dev_fixture:
            out["synthetic_dev_fixture"] = True
        if self.access_persona is not None:
            out["access_persona"] = self.access_persona
        if self.caller_groups:
            out["caller_groups"] = list(self.caller_groups)
        return out

    @property
    def evaluation(self) -> dict[str, Any] | None:
        """Compact evaluation summary reconstructed on demand."""
        if not self.has_evaluation:
            return None
        if self._malformed_evaluation is not None:
            return self._malformed_evaluation
        return {
            "metrics": {
                "groundedness": self.groundedness,
                "qa_relevance": self.qa_relevance,
                "context_precision": self.context_precision,
            },
            "judge_model": self.eval_judge_model,
            "reference_answer_used": self.eval_reference_answer_used,
            "duration_ms": self.eval_duration_ms,
            "judge_cost_usd": self.judge_cost_usd or 0.0,
        }


_LeafFingerprint = tuple[tuple[str, int, int], ...]


@dataclass
class _RootSummaryCache:
    by_file: dict[str, tuple[int, int, RecordingSummary]]
    snapshots: dict[bool, tuple[_LeafFingerprint, tuple[RecordingSummary, ...]]]


_SUMMARY_CACHE_LOCK = threading.RLock()
_SUMMARY_CACHES: dict[str, _RootSummaryCache] = {}
_SUMMARY_CACHE_GENERATION: int = 0


def _intern_opt(value: Any) -> str | None:
    if isinstance(value, str) and value:
        return sys.intern(value)
    return None


def _root_cache_key(root: Path) -> str:
    try:
        return str(root.resolve())
    except OSError:
        return os.path.abspath(str(root))


def clear_recording_summary_cache(root: Path | None = None) -> None:
    """Clear the cached lightweight recording summaries (all roots or a specific ``root``)."""
    global _SUMMARY_CACHE_GENERATION
    with _SUMMARY_CACHE_LOCK:
        _SUMMARY_CACHE_GENERATION += 1
        if root is None:
            _SUMMARY_CACHES.clear()
        else:
            _SUMMARY_CACHES.pop(_root_cache_key(root), None)


def _summarize_recording(rec: Recording) -> RecordingSummary:
    """Reduce a validated ``Recording`` to its compact metadata summary, dropping ``events`` and chunks."""
    header = rec.header
    ids = header.get("model_ids") if isinstance(header.get("model_ids"), dict) else {}
    synthesis = _intern_opt(header.get("synthesis_model") or ids.get("generation"))
    judge = _intern_opt(header.get("judge_model") or ids.get("judge"))
    raw_groups = header.get("caller_groups")
    caller_groups = (
        tuple(sys.intern(str(g)) for g in raw_groups)
        if isinstance(raw_groups, (list, tuple))
        else ()
    )

    raw_latency = rec.result.get("latency_ms")
    latency_ms: int | None = None
    if raw_latency is not None and not isinstance(raw_latency, bool):
        try:
            latency_ms = int(raw_latency)
        except (TypeError, ValueError):
            latency_ms = None

    raw_engine_cost = rec.result.get("cost_usd")
    engine_cost_usd: float | None = None
    if raw_engine_cost is not None and not isinstance(raw_engine_cost, bool):
        try:
            engine_cost_usd = round(float(raw_engine_cost), 8)
        except (TypeError, ValueError):
            engine_cost_usd = None

    has_evaluation = rec.evaluation is not None
    groundedness: float | None = None
    qa_relevance: float | None = None
    context_precision: float | None = None
    eval_judge_model: str | None = None
    eval_reference_answer_used: bool | None = None
    eval_duration_ms: int | None = None
    judge_cost_usd: float | None = None
    cost_usd: float | None = None
    malformed_evaluation: dict[str, Any] | None = None

    if rec.evaluation is not None:
        ev = rec.evaluation
        m = ev.get("metrics")
        try:
            if not isinstance(m, dict):
                raise TypeError("evaluation.metrics must be an object")
            raw_g, raw_qa, raw_cp = m["groundedness"], m["qa_relevance"], m["context_precision"]
            if any(isinstance(v, bool) for v in (raw_g, raw_qa, raw_cp)):
                raise TypeError("evaluation metrics must be numeric")
            g = float(raw_g)
            qa = float(raw_qa)
            cp = float(raw_cp)
            if not (0.0 <= g <= 1.0 and 0.0 <= qa <= 1.0 and 0.0 <= cp <= 1.0):
                raise ValueError("evaluation metrics out of [0, 1]")
            ev_judge = sys.intern(str(ev["judge_model"]))
            ev_ref = bool(ev["reference_answer_used"])
            raw_dur = ev["duration_ms"]
            if isinstance(raw_dur, bool):
                raise TypeError("evaluation.duration_ms must be an integer")
            ev_dur = int(raw_dur)
            raw_in_tok = ev.get("input_tokens", 0)
            raw_out_tok = ev.get("output_tokens", 0)
            if isinstance(raw_in_tok, bool) or isinstance(raw_out_tok, bool):
                raise TypeError("evaluation token counts must be integers")
            int(raw_in_tok)
            int(raw_out_tok)
            raw_jcost = ev.get("judge_cost_usd", 0.0)
            if isinstance(raw_jcost, bool):
                raise TypeError("evaluation.judge_cost_usd must be numeric")
            ev_cost = round(float(raw_jcost), 8)
        except (KeyError, TypeError, ValueError):
            malformed_evaluation = dict(ev)
        else:
            groundedness, qa_relevance, context_precision = g, qa, cp
            eval_judge_model = ev_judge
            eval_reference_answer_used = ev_ref
            eval_duration_ms = ev_dur
            judge_cost_usd = ev_cost
            if engine_cost_usd is not None:
                cost_usd = round(engine_cost_usd + judge_cost_usd, 8)
    elif engine_cost_usd is not None:
        cost_usd = engine_cost_usd

    raw_recorded_at = header.get("recorded_at")
    return RecordingSummary(
        engine=sys.intern(rec.engine),
        question_id=sys.intern(rec.question_id),
        synthesis_model=synthesis,
        judge_model=judge,
        is_dev_fixture=rec.is_dev_fixture,
        recorded_at=str(raw_recorded_at) if isinstance(raw_recorded_at, str) and raw_recorded_at else None,
        git_sha=_intern_opt(header.get("git_sha")),
        demo_mode=_intern_opt(header.get("demo_mode")),
        access_persona=_intern_opt(header.get("access_persona")),
        caller_groups=caller_groups,
        latency_ms=latency_ms,
        cost_usd=cost_usd,
        engine_cost_usd=engine_cost_usd,
        judge_cost_usd=judge_cost_usd,
        groundedness=groundedness,
        qa_relevance=qa_relevance,
        context_precision=context_precision,
        eval_judge_model=eval_judge_model,
        eval_reference_answer_used=eval_reference_answer_used,
        eval_duration_ms=eval_duration_ms,
        has_evaluation=has_evaluation,
        _malformed_evaluation=malformed_evaluation,
        path=rec.path,
    )


def _scan_recording_leaves(root: Path, *, include_dev: bool) -> list[tuple[str, int, int, str]]:
    """Fast leaf-stat DFS across the recording tree in exact ``sorted(root.rglob('*.json'))`` order."""
    if not root.is_dir():
        return []
    leaves: list[tuple[str, int, int, str]] = []

    def _walk(dir_path: str, rel_prefix: str) -> None:
        if len(leaves) >= _MAX_LISTED_FILES:
            return
        try:
            with os.scandir(dir_path) as it:
                entries = sorted(it, key=lambda e: e.name)
        except FileNotFoundError:
            return
        for entry in entries:
            if len(leaves) >= _MAX_LISTED_FILES:
                return
            name = entry.name
            if entry.is_dir(follow_symlinks=False):
                if not include_dev and name == DEV_FIXTURES_DIRNAME:
                    continue
                _walk(entry.path, f"{rel_prefix}{name}/")
            elif name.endswith(".json"):
                try:
                    if not entry.is_file():
                        continue
                    st = entry.stat()
                except FileNotFoundError:
                    continue
                leaves.append((f"{rel_prefix}{name}", st.st_mtime_ns, st.st_size, entry.path))

    _walk(str(root), "")
    return leaves


def validate_recording_id(value: str, name: str) -> str:
    """Ensure engine, model, or question ids are safe path components."""
    if not isinstance(value, str) or not _SAFE_ID_RE.match(value):
        raise ValueError(f"{name} must match {_SAFE_ID_RE.pattern}, got {value!r}")
    return value


def pair_dirname(pair: tuple[str, str]) -> str:
    """Format ``(synthesis_model, judge_model)`` as ``<synthesis>__<judge>`` after strict validation."""
    if not isinstance(pair, tuple) or len(pair) != 2:
        raise ValueError(f"pair must be a (synthesis_model, judge_model) tuple, got {pair!r}")
    synthesis = validate_recording_id(pair[0], "synthesis_model")
    judge = validate_recording_id(pair[1], "judge_model")
    if PAIR_SEPARATOR in synthesis or PAIR_SEPARATOR in judge:
        raise ValueError(f"model ids must not contain '{PAIR_SEPARATOR}'")
    return f"{synthesis}{PAIR_SEPARATOR}{judge}"


def validate_recording_document(doc: Any, path: str = "") -> Recording:
    """Validate the JSON structure of a recording document and return a ``Recording``."""
    if not isinstance(doc, dict):
        raise RecordingInvalid(f"Recording {path} must be a JSON object")
    header = doc.get("header")
    if not isinstance(header, dict):
        raise RecordingInvalid(f"Recording {path} has no header object")
    missing = [k for k in _REQUIRED_HEADER_KEYS if k not in header]
    if missing:
        raise RecordingInvalid(f"Recording {path} header is missing provenance keys {missing}")
    events = doc.get("events")
    if not isinstance(events, list) or len(events) > _MAX_EVENTS:
        raise RecordingInvalid(f"Recording {path} events must be a list of at most {_MAX_EVENTS} items")
    last_t = -1
    for idx, ev in enumerate(events):
        t_rel = ev.get("t_rel_ms") if isinstance(ev, dict) else None
        if not isinstance(ev, dict) or "event" not in ev or not isinstance(t_rel, int) or isinstance(t_rel, bool):
            raise RecordingInvalid(f"Recording {path} event #{idx} must be an object with 'event' and int 't_rel_ms'")
        if t_rel < last_t:
            raise RecordingInvalid(f"Recording {path} event #{idx} has decreasing t_rel_ms")
        last_t = t_rel
    result = doc.get("result")
    if not isinstance(result, dict):
        raise RecordingInvalid(f"Recording {path} has no result object")
    evaluation = doc.get("evaluation")
    if evaluation is not None and not isinstance(evaluation, dict):
        raise RecordingInvalid(f"Recording {path} evaluation must be an object or null")
    return Recording(header=header, events=tuple(events), result=result, evaluation=evaluation, path=path)


class RecordingStore:
    """Filesystem-backed store of recordings under ``root``."""

    def __init__(
        self,
        root: Path,
        *,
        allow_dev_fixtures: bool = False,
        acl_marker: str = DEFAULT_ACL_MARKER,
    ) -> None:
        if not isinstance(root, Path):
            raise TypeError("root must be a pathlib.Path")
        if not isinstance(allow_dev_fixtures, bool):
            raise TypeError("allow_dev_fixtures must be a boolean")
        if not isinstance(acl_marker, str) or not acl_marker:
            raise ValueError("acl_marker must be a non-empty string")
        self.root = root
        self.allow_dev_fixtures = allow_dev_fixtures
        self.acl_marker = acl_marker

    def _resolve_acl_marker(self, acl_marker: str | None) -> str:
        if acl_marker is None:
            return self.acl_marker
        if not isinstance(acl_marker, str) or not acl_marker:
            raise ValueError("acl_marker must be a non-empty string")
        return acl_marker

    def path_for(self, engine: str, question_id: str, *, pair: tuple[str, str], dev: bool = False) -> Path:
        """Compute the validated filesystem path for ``(engine, pair, question_id)``."""
        engine_id = validate_recording_id(engine, "engine")
        qid = validate_recording_id(question_id, "question_id")
        base = self.root / DEV_FIXTURES_DIRNAME if dev else self.root
        return base / engine_id / pair_dirname(pair) / f"{qid}.json"

    def _read(self, path: Path) -> Recording:
        size = path.stat().st_size
        if size > _MAX_RECORDING_BYTES:
            raise RecordingInvalid(f"Recording {path} exceeds {_MAX_RECORDING_BYTES} bytes")
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise RecordingInvalid(f"Recording {path} is not valid JSON: {exc}") from exc
        return validate_recording_document(doc, path=str(path))

    def _read_pair(self, path: Path, pair: tuple[str, str]) -> Recording:
        rec = self._read(path)
        if rec.pair != pair:
            raise RecordingInvalid(f"Recording {path} was produced by {rec.pair}, not the requested pair {pair}")
        return rec

    def load(self, engine: str, question_id: str, *, pair: tuple[str, str]) -> Recording:
        """Load the recording for ``(engine, pair, question_id)``; dev fixtures require ``allow_dev_fixtures=True``."""
        primary = self.path_for(engine, question_id, pair=pair)
        if primary.is_file():
            rec = self._read_pair(primary, pair)
            if rec.is_dev_fixture and not self.allow_dev_fixtures:
                raise RecordingRefused(
                    f"{primary} is a synthetic dev fixture; enable allow_dev_fixtures=True to replay it"
                )
            return rec
        dev_path = self.path_for(engine, question_id, pair=pair, dev=True)
        if dev_path.is_file():
            if not self.allow_dev_fixtures:
                raise RecordingRefused(
                    f"Only a synthetic dev fixture exists for {engine}/{question_id}; enable allow_dev_fixtures=True"
                )
            rec = self._read_pair(dev_path, pair)
            if not rec.is_dev_fixture:
                raise RecordingInvalid(
                    f"{dev_path} lives under {DEV_FIXTURES_DIRNAME}/ but lacks synthetic_dev_fixture=true"
                )
            return rec
        raise RecordingNotFound(
            f"No recording for question '{question_id}' with synthesis={pair[0]}, judge={pair[1]} and engine '{engine}'"
        )

    def _read_summary(self, path: Path) -> RecordingSummary:
        return _summarize_recording(self._read(path))

    def invalidate_cache(self, target: Path | None = None) -> None:
        """Explicitly invalidate cached metadata snapshots for this store root (and optionally one file)."""
        global _SUMMARY_CACHE_GENERATION
        root_key = _root_cache_key(self.root)
        rel_target: str | None = None
        if target is not None:
            try:
                rel_target = "/".join(target.resolve().relative_to(self.root.resolve()).parts)
            except (OSError, ValueError):
                rel_target = None
        with _SUMMARY_CACHE_LOCK:
            _SUMMARY_CACHE_GENERATION += 1
            root_cache = _SUMMARY_CACHES.get(root_key)
            if root_cache is None:
                return
            root_cache.snapshots.clear()
            if rel_target is not None:
                root_cache.by_file.pop(rel_target, None)
            else:
                root_cache.by_file.clear()

    def save(self, recording: Recording, *, dev: bool = False) -> Path:
        """Atomically write a recording (temp file + ``os.replace``) under its own ``(synthesis, judge)`` pair."""
        if not isinstance(recording, Recording):
            raise TypeError("recording must be a Recording")
        if dev and not recording.is_dev_fixture:
            raise ValueError("dev recordings must set header.synthetic_dev_fixture = true")
        target = self.path_for(recording.engine, recording.question_id, pair=recording.pair, dev=dev)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            tmp.write_text(json.dumps(recording.to_json_dict(), indent=2, sort_keys=False), encoding="utf-8")
            os.replace(tmp, target)
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        self.invalidate_cache(target)
        return target

    def list_recording_summaries(
        self,
        include_dev: bool = False,
        include_acl: bool = False,
        *,
        acl_marker: str | None = None,
    ) -> list[RecordingSummary]:
        """Return lightweight metadata summaries backed by a thread-safe leaf-fingerprinted cache."""
        marker = self._resolve_acl_marker(acl_marker)
        if not self.root.is_dir():
            return []
        effective_dev = bool(include_dev and self.allow_dev_fixtures)
        with _SUMMARY_CACHE_LOCK:
            observed_gen = _SUMMARY_CACHE_GENERATION
        leaves = _scan_recording_leaves(self.root, include_dev=effective_dev)
        fingerprint: _LeafFingerprint = tuple((rel_path, mtime_ns, size) for rel_path, mtime_ns, size, _ in leaves)
        root_key = _root_cache_key(self.root)

        with _SUMMARY_CACHE_LOCK:
            root_cache = _SUMMARY_CACHES.get(root_key)
            if root_cache is not None and _SUMMARY_CACHE_GENERATION == observed_gen:
                cached_snap = root_cache.snapshots.get(effective_dev)
                if cached_snap is not None and cached_snap[0] == fingerprint:
                    summaries = cached_snap[1]
                    return (
                        list(summaries)
                        if include_acl
                        else [s for s in summaries if not is_acl_recording_question_id(s.question_id, marker)]
                    )
                existing_by_file = dict(root_cache.by_file)
            else:
                existing_by_file = {}

        parsed_updates: dict[str, tuple[int, int, RecordingSummary]] = {}
        result_list: list[RecordingSummary] = []
        for rel_path, mtime_ns, size, abs_path in leaves:
            cached_entry = existing_by_file.get(rel_path)
            if cached_entry is not None and cached_entry[0] == mtime_ns and cached_entry[1] == size:
                summary = cached_entry[2]
            else:
                summary = self._read_summary(Path(abs_path))
                parsed_updates[rel_path] = (mtime_ns, size, summary)
            result_list.append(summary)

        summaries_tuple = tuple(result_list)
        live_paths = {rel_path for rel_path, _, _, _ in leaves}

        with _SUMMARY_CACHE_LOCK:
            if _SUMMARY_CACHE_GENERATION == observed_gen:
                root_cache = _SUMMARY_CACHES.get(root_key)
                if root_cache is None:
                    if len(_SUMMARY_CACHES) >= _MAX_CACHED_ROOTS:
                        oldest_key = next(iter(_SUMMARY_CACHES))
                        _SUMMARY_CACHES.pop(oldest_key, None)
                    root_cache = _RootSummaryCache(by_file={}, snapshots={})
                    _SUMMARY_CACHES[root_key] = root_cache
                root_cache.by_file.update(parsed_updates)
                for stale in [
                    k
                    for k in root_cache.by_file
                    if k not in live_paths and (effective_dev or not k.startswith(f"{DEV_FIXTURES_DIRNAME}/"))
                ]:
                    root_cache.by_file.pop(stale, None)
                root_cache.snapshots[effective_dev] = (fingerprint, summaries_tuple)

        return (
            list(summaries_tuple)
            if include_acl
            else [s for s in summaries_tuple if not is_acl_recording_question_id(s.question_id, marker)]
        )

    def list_recordings(
        self,
        *,
        include_dev: bool = False,
        include_acl: bool = False,
        acl_marker: str | None = None,
    ) -> list[Recording]:
        """Return full recordings (bounded), skipping ``_dev`` unless allowed and ACL runs unless requested."""
        marker = self._resolve_acl_marker(acl_marker)
        if not self.root.is_dir():
            return []
        files = sorted(self.root.rglob("*.json"))[:_MAX_LISTED_FILES]
        out: list[Recording] = []
        for path in files:
            is_dev = DEV_FIXTURES_DIRNAME in path.relative_to(self.root).parts
            if is_dev and not (include_dev and self.allow_dev_fixtures):
                continue
            rec = self._read(path)
            if not include_acl and is_acl_recording_question_id(rec.question_id, marker):
                continue
            out.append(rec)
        return out

    def recorded_acl_demos(self, *, acl_marker: str | None = None) -> list[dict[str, Any]]:
        """List recorded restricted-persona ACL runs with engine, model pair, question, and persona metadata."""
        marker = self._resolve_acl_marker(acl_marker)
        demos: list[dict[str, Any]] = []
        for rec in self.list_recording_summaries(include_dev=False, include_acl=True, acl_marker=marker):
            if not is_acl_recording_question_id(rec.question_id, marker):
                continue
            base_qid, persona_id = rec.question_id.split(marker, 1)
            synth, judge = rec.pair
            demos.append(
                {
                    "engine": rec.engine,
                    "synthesis_model": synth,
                    "judge_model": judge,
                    "question_id": base_qid,
                    "access_persona": rec.access_persona or persona_id,
                    "caller_groups": list(rec.caller_groups),
                }
            )
        return demos

    def recorded_pairs(self) -> list[dict[str, Any]]:
        """Return ``[{engine, synthesis_model, judge_model, question_ids}]`` available for replay."""
        grouped: dict[tuple[str, str, str], set[str]] = {}
        for rec in self.list_recording_summaries(include_dev=self.allow_dev_fixtures):
            synthesis, judge = rec.pair
            grouped.setdefault((rec.engine, synthesis, judge), set()).add(rec.question_id)
        return [
            {"engine": engine, "synthesis_model": synthesis, "judge_model": judge, "question_ids": sorted(qids)}
            for (engine, synthesis, judge), qids in sorted(grouped.items())
        ]


__all__ = [
    "DEFAULT_ACL_MARKER",
    "DEV_FIXTURES_DIRNAME",
    "PAIR_SEPARATOR",
    "RECORDING_FORMAT_VERSION",
    "Recording",
    "RecordingError",
    "RecordingInvalid",
    "RecordingNotFound",
    "RecordingRefused",
    "RecordingStore",
    "RecordingSummary",
    "clear_recording_summary_cache",
    "is_acl_recording_question_id",
    "pair_dirname",
    "validate_recording_document",
    "validate_recording_id",
]
