"""Recorder: turns a finished engine run (events + result + evaluation) into a redacted Recording."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
import re
import subprocess
from typing import Any

from rag_composer.core.models import EngineResult, EvalOutcome
from rag_composer.recording.codec import engine_result_to_dict, eval_outcome_to_dict
from rag_composer.recording.redaction import Redactor
from rag_composer.recording.store import (
    RECORDING_FORMAT_VERSION,
    Recording,
    RecordingStore,
    validate_recording_document,
)

_MAX_REF_DEPTH = 3
_REFTABLE_HEAD = "ref: refs/heads/.invalid"  # placeholder written when git refs live in a reftable
_GIT_TIMEOUT_SECONDS = 5
_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _git_rev_parse(repo_dir: Path) -> str:
    """Bounded ``git rev-parse HEAD`` for reftable repositories (binary ref storage); fails loud."""
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        timeout=_GIT_TIMEOUT_SECONDS,
        check=True,
    )
    sha = proc.stdout.strip()
    if not _SHA_RE.match(sha):
        raise RuntimeError(f"git rev-parse HEAD returned an unexpected value: {sha[:80]!r}")
    return sha


def read_git_sha(repo_dir: Path | None = None) -> str:
    """Resolve HEAD from ``repo_dir / '.git'`` with bounded reads; reftable repos use bounded ``git rev-parse``.

    Returns ``"unknown"`` when ``repo_dir`` is ``None`` or is not a git checkout root.
    """
    if repo_dir is None:
        return "unknown"
    if not isinstance(repo_dir, Path):
        raise TypeError("repo_dir must be a pathlib.Path or None")
    git_dir = repo_dir / ".git"
    head = git_dir / "HEAD"
    if not head.is_file():
        return "unknown"
    ref = head.read_text(encoding="utf-8").strip()
    if ref == _REFTABLE_HEAD:
        return _git_rev_parse(repo_dir)
    resolved_git_dir = git_dir.resolve()
    for _ in range(_MAX_REF_DEPTH):
        if not ref.startswith("ref:"):
            return ref[:40] or "unknown"
        needle = ref[4:].strip()
        ref_path = (git_dir / needle).resolve()
        if ref_path.is_relative_to(resolved_git_dir) and ref_path.is_file():
            ref = ref_path.read_text(encoding="utf-8").strip()
            continue
        packed = git_dir / "packed-refs"
        if packed.is_file():
            for line in packed.read_text(encoding="utf-8").splitlines()[:5000]:
                if line.endswith(" " + needle):
                    return line.split(" ", 1)[0][:40]
        return "unknown"
    return "unknown"


def _resolve_model_pair(
    *,
    result: EngineResult,
    evaluation: EvalOutcome | None,
    synthesis_model: str | None,
    judge_model: str | None,
    judge_provider: str,
) -> tuple[str, str, str]:
    """Validate and resolve ``(synthesis_model, judge_model, judge_provider)`` without contradicting measured usage."""
    if synthesis_model is not None and not isinstance(synthesis_model, str):
        raise TypeError("synthesis_model must be a string or None")
    if judge_model is not None and not isinstance(judge_model, str):
        raise TypeError("judge_model must be a string or None")
    if not isinstance(judge_provider, str):
        raise TypeError("judge_provider must be a string")

    measured_synthesis = result.usage.model.strip()
    selected_synthesis = (synthesis_model or "").strip()
    if selected_synthesis and measured_synthesis and measured_synthesis != selected_synthesis:
        raise ValueError(
            f"result was synthesized by {measured_synthesis}, not the selected {selected_synthesis}"
        )
    resolved_synthesis = selected_synthesis or measured_synthesis

    measured_judge = evaluation.judge_model.strip() if evaluation is not None else ""
    selected_judge = (judge_model or "").strip()
    if selected_judge and measured_judge and measured_judge != selected_judge:
        raise ValueError(
            f"evaluation was judged by {measured_judge}, not the selected {selected_judge}"
        )
    resolved_judge = selected_judge or measured_judge

    if not resolved_synthesis or not resolved_judge:
        raise ValueError("synthesis_model and judge_model must be non-empty strings")

    resolved_provider = judge_provider.strip() or (
        evaluation.judge_provider.strip() if evaluation is not None else ""
    )
    return resolved_synthesis, resolved_judge, resolved_provider


def build_recording(
    *,
    engine_id: str,
    question_id: str,
    query: str,
    run_id: str,
    events: Sequence[dict[str, Any]],
    result: EngineResult,
    evaluation: EvalOutcome | None = None,
    synthesis_model: str | None = None,
    judge_model: str | None = None,
    judge_provider: str = "",
    reasoning_model: str = "",
    embedding_model: str = "",
    app_version: str = "0.1.0",
    demo_mode: str = "record",
    project_id: str = "${GCP_PROJECT_ID}",
    redactor: Redactor | None = None,
    repo_dir: Path | None = None,
    git_sha: str | None = None,
    recorded_at: str | None = None,
    synthetic_dev_fixture: bool = False,
    access_persona: str | None = None,
    caller_groups: Sequence[str] | None = None,
    extra_header: Mapping[str, Any] | None = None,
) -> Recording:
    """Assemble a provenance-stamped ``Recording``, recursively redacted and verified via ``Redactor``."""
    if not isinstance(result, EngineResult):
        raise TypeError("result must be an EngineResult")
    if evaluation is not None and not isinstance(evaluation, EvalOutcome):
        raise TypeError("evaluation must be an EvalOutcome or None")
    if redactor is not None and not isinstance(redactor, Redactor):
        raise TypeError("redactor must be a Redactor or None")
    if isinstance(events, (str, bytes)) or not isinstance(events, Sequence):
        raise ValueError("events must be a sequence of emitter event dicts carrying t_rel_ms")
    event_list = list(events)
    if not all(
        isinstance(e, dict)
        and "event" in e
        and isinstance(e.get("t_rel_ms"), int)
        and not isinstance(e.get("t_rel_ms"), bool)
        for e in event_list
    ):
        raise ValueError("events must be a sequence of emitter event dicts carrying 'event' and integer 't_rel_ms'")

    resolved_synthesis, resolved_judge, resolved_provider = _resolve_model_pair(
        result=result,
        evaluation=evaluation,
        synthesis_model=synthesis_model,
        judge_model=judge_model,
        judge_provider=judge_provider,
    )
    resolved_sha = git_sha if isinstance(git_sha, str) and git_sha.strip() else read_git_sha(repo_dir)
    resolved_ts = recorded_at if isinstance(recorded_at, str) and recorded_at.strip() else _utc_now_iso()

    header: dict[str, Any] = {}
    if extra_header is not None:
        if not isinstance(extra_header, Mapping):
            raise TypeError("extra_header must be a Mapping")
        header.update(extra_header)

    model_ids: dict[str, str] = {
        "generation": resolved_synthesis,
        "embedding": result.usage.embedding_model or embedding_model,
        "judge": resolved_judge,
        "judge_provider": resolved_provider,
    }
    if reasoning_model:
        model_ids["reasoning"] = reasoning_model

    header.update(
        {
            "format_version": RECORDING_FORMAT_VERSION,
            "recorded_at": resolved_ts,
            "project_id": project_id,
            "demo_mode": demo_mode,
            "synthesis_model": resolved_synthesis,
            "judge_model": resolved_judge,
            "model_ids": model_ids,
            "git_sha": resolved_sha,
            "app_version": app_version,
            "engine": engine_id,
            "question_id": question_id,
            "query": query,
            "run_id": run_id,
        }
    )
    if access_persona is not None and str(access_persona).strip():
        header["access_persona"] = str(access_persona).strip()
    if caller_groups is not None:
        if isinstance(caller_groups, (str, bytes)):
            raise TypeError("caller_groups must be a sequence of group strings")
        groups = [str(g) for g in caller_groups if str(g)]
        if groups:
            header["caller_groups"] = groups
    if synthetic_dev_fixture:
        header["synthetic_dev_fixture"] = True
        header["note"] = "SYNTHETIC development fixture generated with mocked clients; not a measured live run."

    effective_redactor = redactor if redactor is not None else Redactor()
    doc = effective_redactor.redact_value(
        {
            "header": header,
            "events": event_list,
            "result": engine_result_to_dict(result),
            "evaluation": eval_outcome_to_dict(evaluation) if evaluation is not None else None,
        }
    )
    effective_redactor.assert_redacted(doc)
    return validate_recording_document(doc)


def record_run(store: RecordingStore, recording: Recording) -> Path:
    """Persist a ``Recording`` through ``store`` (respecting ``recording.is_dev_fixture``)."""
    if not isinstance(store, RecordingStore):
        raise TypeError("store must be a RecordingStore")
    if not isinstance(recording, Recording):
        raise TypeError("recording must be a Recording")
    return store.save(recording, dev=recording.is_dev_fixture)


__all__ = ["build_recording", "read_git_sha", "record_run"]
