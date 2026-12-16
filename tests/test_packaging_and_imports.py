"""Packaging, PEP 562 lazy import, wheel/sdist hygiene, and secret/PII safety tests."""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tarfile
import zipfile

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

# Generic OSS secret, credential, local-path, and PII hygiene patterns.
_HYGIENE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private_key_pem", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("sa_private_key_id", re.compile(r'"private_key_id"\s*:\s*"')),
    ("sa_json_type", re.compile(r'"type"\s*:\s*"service_account"')),
    ("adc_credentials_file", re.compile(r"application_default_" + r"credentials\.json", re.IGNORECASE)),
    ("gcp_oauth_access_token", re.compile(r"\bya29" + r"\.[A-Za-z0-9._-]{10,}")),
    ("local_usr_local_path", re.compile(r"/usr/local/[a-z]+/[a-z]+/")),
    ("local_home_path", re.compile(r"(?:^|[\s'\"(=])/home/[A-Za-z0-9._-]+/")),
    ("local_users_path", re.compile(r"(?:^|[\s'\"(=])/Users/[A-Za-z0-9._-]+/")),
    ("concrete_run_app_url", re.compile(r"https?://[A-Za-z0-9.-]+\.run\.app\b", re.IGNORECASE)),
    ("gcp_project_number", re.compile(r"projects/[0-9]{6,}\b")),
    ("email_address", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
)

# Synthetic redaction test fixtures allowed exclusively inside unit test files.
_SYNTHETIC_TEST_PROJECT_DIGITS: frozenset[str] = frozenset(
    {
        "123456789",
        "1234567890",
        "123456789012",
        "987654321",
        "999888777",
    }
)
_ADC_FILENAME_RE = re.compile(r"^application_default_" + r"credentials\.json$", re.IGNORECASE)

_FORBIDDEN_THIRD_PARTY_PREFIXES: tuple[str, ...] = (
    "httpx",
    "httpcore",
    "h2",
    "google",
    "requests",
    "urllib3",
    "anyio",
    "pydantic",
    "pymupdf",
    "fitz",
    "psycopg",
)

_SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        "dist",
        "build",
    }
)


def _is_forbidden_filename(path_str: str) -> bool:
    name = PurePosixPath(path_str).name
    return (
        name == ".env"
        or (name.startswith(".env.") and name != ".env.example")
        or bool(_ADC_FILENAME_RE.match(name))
        or name.endswith((".pem", ".key"))
    )


def _find_hygiene_hits(label: str, text: str, *, is_test_file: bool = False) -> list[str]:
    hits: list[str] = []
    for rule_name, rx in _HYGIENE_PATTERNS:
        for match in rx.finditer(text):
            matched = match.group(0)
            if is_test_file and rule_name == "local_home_path" and matched.rstrip("/").rsplit("/", 1)[-1] == "example-user":
                continue
            if is_test_file and rule_name == "gcp_project_number" and matched.split("/", 1)[1] in _SYNTHETIC_TEST_PROJECT_DIGITS:
                continue
            hits.append(f"{label} matched {rule_name}")
            break
    return hits


def test_fresh_subprocess_import_is_lazy_fast_and_zero_third_party() -> None:
    """`import rag_composer` must load zero third-party packages and complete quickly."""
    script = (
        "import json, sys, time\n"
        "t0 = time.perf_counter()\n"
        "import rag_composer\n"
        "elapsed_ms = (time.perf_counter() - t0) * 1000.0\n"
        "loaded = sorted(sys.modules.keys())\n"
        "print(json.dumps({'version': rag_composer.__version__, 'elapsed_ms': elapsed_ms, 'loaded': loaded}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    payload = json.loads(proc.stdout.strip())
    assert payload["version"] == "0.2.1"
    assert payload["elapsed_ms"] < 150.0, f"Cold import too slow: {payload['elapsed_ms']:.2f} ms"

    loaded_forbidden = [
        mod
        for mod in payload["loaded"]
        if any(mod == prefix or mod.startswith(f"{prefix}.") for prefix in _FORBIDDEN_THIRD_PARTY_PREFIXES)
    ]
    assert loaded_forbidden == [], f"Third-party modules eagerly loaded by `import rag_composer`: {loaded_forbidden}"


def test_fresh_subprocess_zero_dep_symbols_never_load_third_party() -> None:
    """Importing core, tools, recording, and scoring/leaderboard symbols must load zero third-party packages."""
    script = (
        "import json, sys\n"
        "from rag_composer import (\n"
        "    AclPersona, AclPolicy, AgentLedger, PipelineSpec, PriceRegistry, QuerySlots,\n"
        "    RecordingStore, Redactor, RunSample, TcoWorkload, aggregate_leaderboard,\n"
        "    battle_score, estimate_enterprise_tco, evaluate_expression,\n"
        "    leaderboard_from_recordings, pipeline_id, resolve_engine_cost_usd, verify_claims,\n"
        ")\n"
        "assert evaluate_expression('6 * 7').value == 42\n"
        "print(json.dumps(sorted(sys.modules.keys())))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    loaded = json.loads(proc.stdout.strip())
    loaded_forbidden = [
        mod
        for mod in loaded
        if any(mod == prefix or mod.startswith(f"{prefix}.") for prefix in _FORBIDDEN_THIRD_PARTY_PREFIXES)
    ]
    assert loaded_forbidden == [], f"Third-party modules loaded by zero-dep SDK symbols: {loaded_forbidden}"


@pytest.mark.parametrize(
    "snippet",
    [
        "import rag_composer; _ = rag_composer.ClientRegistry",
        "import rag_composer; _ = rag_composer.clients",
        "import rag_composer.clients",
        "from rag_composer.clients import ClientRegistry",
    ],
)
def test_missing_gcp_rest_extra_raises_actionable_module_not_found(snippet: str) -> None:
    """Importing client symbols or `rag_composer.clients` without `httpx` fails loud with install guidance."""
    script = (
        "import sys\n"
        "sys.modules['httpx'] = None\n"
        "try:\n"
        f"    {snippet}\n"
        "except ModuleNotFoundError as exc:\n"
        "    assert 'rag-composer[gcp-rest]' in str(exc), str(exc)\n"
        "    assert exc.name == 'httpx', exc.name\n"
        "else:\n"
        "    raise AssertionError('Expected ModuleNotFoundError when httpx is unavailable')\n"
    )
    subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )


def test_every_name_in_all_resolves_and_dir_and_unknown_attr() -> None:
    """Every symbol listed in `rag_composer.__all__` must resolve cleanly via PEP 562 `__getattr__`."""
    import rag_composer

    assert isinstance(rag_composer.__all__, list)
    assert "__version__" in rag_composer.__all__
    assert len(rag_composer.__all__) == len(set(rag_composer.__all__)), "Duplicate names in __all__"

    required_top_level = {
        # core
        "BoundingBox",
        "DocumentChunk",
        "Citation",
        "AgentStep",
        "StageRecord",
        "TokenUsage",
        "EngineFlags",
        "EngineResult",
        "EvalMetrics",
        "EvalOutcome",
        "StageEmitter",
        "BaseStageEmitter",
        "QueueStageEmitter",
        "RecordingStageEmitter",
        "stage_scope",
        "ModelPrice",
        "PriceRegistry",
        "cost_from_usage",
        "GcpConfig",
        "ModelArmorConfig",
        "RankingConfig",
        "VertexSearchConfig",
        "RagEngineConfig",
        "Vvs2Config",
        "DocAIConfig",
        "JudgeConfig",
        "AclPolicy",
        "AclPersona",
        "CallerAccessContext",
        "AclValidationError",
        "AclEnforcementUnsupportedError",
        "PipelineSpec",
        "QuerySlots",
        "IndexProfile",
        "pipeline_id",
        "validate_pipeline_spec",
        "estimate_enterprise_tco",
        # tools
        "evaluate_expression",
        "CalculationResult",
        "CalculatorError",
        "verify_claims",
        "VerificationReport",
        "AgentLedger",
        "ToolCallRecord",
        # recording
        "Redactor",
        "redact_value",
        "assert_redacted",
        "Recording",
        "RecordingSummary",
        "RecordingStore",
        "build_recording",
        "engine_result_to_dict",
        "engine_result_from_dict",
        # clients
        "TokenProvider",
        "ClientRegistry",
        "h2_available",
        "AnthropicVertexClient",
        "ModelArmorClient",
        "RankingClient",
        "DiscoveryEngineClient",
        "VertexRagClient",
        "VectorSearchV2Client",
        "DocumentAILayoutClient",
        # evaluation
        "battle_score",
        "resolve_engine_cost_usd",
        "Judge",
        "AsyncJudge",
        "JudgeVerdict",
        "ClaudeVertexJudge",
        "GeminiJudge",
        "VertexEvalClient",
        "VertexGenAIEvalJudge",
        "evaluate_engine_result",
        "evaluate_engine_result_async",
        "RunSample",
        "aggregate_leaderboard",
        "leaderboard_from_recordings",
    }
    missing = sorted(required_top_level - set(rag_composer.__all__))
    assert not missing, f"Missing required exports from rag_composer.__all__: {missing}"

    for name in rag_composer.__all__:
        resolved = getattr(rag_composer, name)
        assert resolved is not None, f"rag_composer.{name} resolved to None"

    # Cached attribute identity
    assert getattr(rag_composer, "AclPolicy") is rag_composer.AclPolicy

    # Submodule lazy access
    for submod in ("core", "tools", "recording", "clients", "evaluation", "engines"):
        assert getattr(rag_composer, submod) is not None

    # __dir__ includes every public export
    exported_dir = dir(rag_composer)
    assert exported_dir == sorted(set(exported_dir))
    for name in rag_composer.__all__:
        assert name in exported_dir

    # Unknown attributes fail loud with AttributeError
    with pytest.raises(AttributeError):
        _ = getattr(rag_composer, "_nonexistent_rag_composer_symbol")


def test_build_wheel_and_sdist_hygiene(tmp_path: Path) -> None:
    """`python -m build --no-isolation` must produce a clean, typed, <400 KiB wheel and clean archives."""
    proc = subprocess.run(
        [sys.executable, "-m", "build", "--no-isolation", "--outdir", str(tmp_path)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"python -m build failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    wheels = sorted(tmp_path.glob("*.whl"))
    sdists = sorted(tmp_path.glob("*.tar.gz"))
    assert len(wheels) == 1, f"Expected exactly 1 wheel, got {wheels}"
    assert len(sdists) == 1, f"Expected exactly 1 sdist, got {sdists}"

    wheel = wheels[0]
    sdist = sdists[0]
    assert wheel.name == "rag_composer-0.2.1-py3-none-any.whl"
    assert sdist.name == "rag_composer-0.2.1.tar.gz"

    wheel_size = wheel.stat().st_size
    assert wheel_size < 400 * 1024, f"Wheel size {wheel_size} bytes exceeds 400 KiB budget"

    archive_hits: list[str] = []
    with zipfile.ZipFile(wheel) as zf:
        names = zf.namelist()
        assert "rag_composer/py.typed" in names, "PEP 561 marker rag_composer/py.typed missing from wheel"
        assert "rag_composer/__init__.py" in names
        assert not any(n.startswith("tests/") or "/tests/" in n for n in names), f"Tests leaked into wheel: {names}"
        assert not any(_is_forbidden_filename(n) for n in names), "Secret or dotenv file leaked into wheel"
        assert not any("__pycache__/" in n for n in names), "__pycache__ leaked into wheel"

        metadata_names = [n for n in names if n.endswith(".dist-info/METADATA")]
        assert len(metadata_names) == 1
        metadata_text = zf.read(metadata_names[0]).decode("utf-8")
        assert "Requires-Python: >=3.11" in metadata_text
        unconditional_deps = [
            line
            for line in metadata_text.splitlines()
            if line.startswith("Requires-Dist:") and "; extra ==" not in line
        ]
        assert unconditional_deps == [], f"Base wheel must have zero unconditional deps: {unconditional_deps}"

        for name in names:
            if not name.endswith("/"):
                content = zf.read(name).decode("utf-8", errors="ignore")
                archive_hits.extend(_find_hygiene_hits(f"wheel:{name}", content))

    with tarfile.open(sdist, "r:gz") as tf:
        sdist_names = tf.getnames()
        assert any(n.endswith("/LICENSE") for n in sdist_names)
        assert any(n.endswith("/README.md") for n in sdist_names)
        assert any(n.endswith("/pyproject.toml") for n in sdist_names)
        for member in tf.getmembers():
            if member.isfile():
                if _is_forbidden_filename(member.name):
                    archive_hits.append(f"sdist:{member.name} forbidden filename")
                    continue
                extracted = tf.extractfile(member)
                if extracted is not None:
                    content = extracted.read().decode("utf-8", errors="ignore")
                    is_test = "/tests/" in f"/{member.name}"
                    archive_hits.extend(_find_hygiene_hits(f"sdist:{member.name}", content, is_test_file=is_test))

    assert archive_hits == [], "Secret/PII hygiene violations in built distributions:\n" + "\n".join(archive_hits)


def test_repo_files_pass_secret_and_pii_hygiene() -> None:
    """All source, workflow, README, packaging, and test files must pass generic OSS secret/PII hygiene checks."""
    hits: list[str] = []
    files_scanned = 0
    for path in sorted(REPO_ROOT.rglob("*")):
        if any(
            part in _SKIP_DIR_NAMES or part.startswith(".venv") or part.endswith(".egg-info")
            for part in path.parts
        ):
            continue
        if not path.is_file():
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        files_scanned += 1
        if _is_forbidden_filename(rel):
            hits.append(f"{rel} forbidden filename")
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        hits.extend(_find_hygiene_hits(rel, text, is_test_file=rel.startswith("tests/")))

    assert files_scanned >= 20, f"Expected to scan repository files, only found {files_scanned}"
    assert hits == [], "Secret/PII hygiene violations detected in repository:\n" + "\n".join(hits)


def test_github_workflows_hardened_and_valid() -> None:
    """Verify CI and PyPI Trusted Publishing workflows enforce least privilege, pinned actions, and safe shell."""
    ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    publish_path = REPO_ROOT / ".github" / "workflows" / "publish.yml"
    assert ci_path.is_file()
    assert publish_path.is_file()

    ci_text = ci_path.read_text(encoding="utf-8")
    publish_text = publish_path.read_text(encoding="utf-8")

    for name, text in (("ci.yml", ci_text), ("publish.yml", publish_text)):
        assert "permissions:\n  contents: read" in text, f"{name} must declare top-level contents: read"
        assert "ubuntu-24.04" in text, f"{name} must pin ubuntu-24.04"
        assert "ubuntu-latest" not in text, f"{name} must not use mutable ubuntu-latest"
        assert "persist-credentials: false" in text, f"{name} must disable checkout credential persistence"
        assert "set -euo pipefail" in text, f"{name} must enforce strict bash mode"
        assert "concurrency:" in text, f"{name} must declare concurrency group"
        assert "timeout-minutes:" in text, f"{name} must bound job timeouts"

        # Ensure zero ${{ expression interpolation inside any run: block
        lines = text.splitlines()
        in_run_block = False
        run_indent = 0
        for lineno, line in enumerate(lines, start=1):
            stripped = line.lstrip()
            indent = len(line) - len(stripped)
            if in_run_block:
                if stripped and indent <= run_indent:
                    in_run_block = False
                elif "${{" in line:
                    pytest.fail(f"{name}:{lineno} interpolates '${{{{' inside a run: block")
            if stripped.startswith("run:"):
                after = stripped[4:].strip()
                if after in ("|", "|-", "|+", ">", ">-", ">+"):
                    in_run_block = True
                    run_indent = indent
                elif "${{" in after:
                    pytest.fail(f"{name}:{lineno} interpolates '${{{{' in inline run:")

    # CI matrix and jobs
    for py_ver in ('"3.11"', '"3.12"', '"3.13"'):
        assert py_ver in ci_text
    assert "zero-dep-core-check:" in ci_text
    assert "build-and-leak-gate:" in ci_text

    # PyPI OIDC Trusted Publishing (zero API tokens!)
    assert "id-token: write" in publish_text
    assert "pypa/gh-action-pypi-publish@" in publish_text
    assert "PYPI_API_TOKEN" not in publish_text
    assert "TESTPYPI_API_TOKEN" not in publish_text
    assert "testpypi" in publish_text
    assert "release:" in publish_text
