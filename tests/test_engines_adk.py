"""Unit tests for ``rag_composer.engines.adk`` (100% offline, zero third-party deps)."""

from __future__ import annotations

import asyncio
from dataclasses import FrozenInstanceError
import inspect
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from typing import Any, Optional, get_type_hints

import pytest

from rag_composer.core.acl import CallerAccessContext
from rag_composer.core.models import (
    AgentStep,
    BoundingBox,
    DocumentChunk,
    EngineResult,
)
from rag_composer.core.pricing import ModelPrice, PriceRegistry
from rag_composer.core.telemetry import NullStageEmitter, RecordingStageEmitter
from rag_composer.engines.adk import (
    AMENDMENTS_TOOL,
    BUILTIN_TOOL_NAMES,
    CALCULATOR_TOOL,
    DEFAULT_SYSTEM_INSTRUCTION,
    MAX_RUNNER_EVENTS,
    SEARCH_TOOL,
    VERIFY_TOOL,
    AgenticConfig,
    AgenticRAGEngine,
    AgentLimitError,
    AgentOutcome,
    AgentProtocolError,
    AgentRuntime,
    AgentTimeoutError,
    AgentToolDeps,
    AgentToolRegistry,
    AgentToolSpec,
    ModelTurn,
    ToolOutput,
    TurnTokens,
    TurnTranslator,
    _load_adk,
    build_system_instruction,
    resolve_citations,
)
from rag_composer.tools.ledger import AgentLedger

REPO_ROOT = Path(__file__).resolve().parents[1]
_BBOX = BoundingBox(page=1, x0=0.1, y0=0.1, x1=0.9, y1=0.2)


def _chunk(
    chunk_id: str,
    content: str = "Standard rate is $200 per hour under SEC-4.2.1.",
    *,
    solicitation_id: str = "scope_01",
    doc_name: str = "policy_guide.pdf",
    doc_type: str = "policy",
    element_type: str = "narrative_text",
    section_id: str | None = "SEC-4.2.1",
    amendment_number: int = 0,
    effective_date: str | None = None,
    amends_section: str | None = None,
    page_number: int = 1,
    score: float = 0.9,
    layout_source: str = "",
) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        tier_profile="hybrid",
        solicitation_id=solicitation_id,
        doc_name=doc_name,
        doc_type=doc_type,
        element_type=element_type,
        section_id=section_id,
        amendment_number=amendment_number,
        effective_date=effective_date,
        amends_section=amends_section,
        page_number=page_number,
        bbox=BoundingBox(page=page_number, x0=0.1, y0=0.1, x1=0.9, y1=0.2),
        content=content,
        score=score,
        layout_source=layout_source,
    )


def _access(
    persona_id: str,
    groups: tuple[str, ...],
    *,
    is_restricted: bool,
    ceiling: tuple[str, ...] | None = None,
) -> CallerAccessContext:
    return CallerAccessContext(
        persona_id=persona_id,
        label=f"Persona {persona_id}",
        effective_groups=groups,
        caller_ceiling_groups=ceiling or groups,
        is_restricted=is_restricted,
    )


class _FakeEvent:
    """Minimal ADK-compatible event for offline TurnTranslator and AgentRuntime tests."""

    def __init__(
        self,
        *,
        author: str = "rag_agent",
        text: str = "",
        thought_text: str = "",
        calls: list[Any] | None = None,
        responses: list[Any] | None = None,
        prompt_tokens: int = 100,
        output_tokens: int = 20,
        thinking_tokens: int = 5,
        include_usage: bool = True,
        partial: bool = False,
        final: bool = True,
    ) -> None:
        self.author = author
        self.partial = partial
        self._calls = list(calls or [])
        self._responses = list(responses or [])
        self._final = final
        parts: list[Any] = []
        if thought_text:
            parts.append(SimpleNamespace(text=thought_text, thought=True))
        if text:
            parts.append(SimpleNamespace(text=text, thought=False))
        self.content = SimpleNamespace(parts=parts)
        self.usage_metadata = (
            SimpleNamespace(
                prompt_token_count=prompt_tokens,
                candidates_token_count=output_tokens,
                thoughts_token_count=thinking_tokens,
            )
            if include_usage
            else None
        )

    def get_function_calls(self) -> list[Any]:
        return list(self._calls)

    def get_function_responses(self) -> list[Any]:
        return list(self._responses)

    def is_final_response(self) -> bool:
        return self._final


# ------------------------------------------------------------------ zero-dep import & _load_adk


def test_fresh_subprocess_import_loads_zero_third_party_modules() -> None:
    """Importing ``rag_composer.engines.adk`` must not import ``google.adk`` or any third-party package."""
    script = (
        "import json, sys\n"
        "import rag_composer.engines.adk\n"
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
    forbidden = ("google", "httpx", "httpcore", "pydantic", "requests", "anyio", "psycopg", "fitz", "pymupdf")
    hits = [m for m in loaded if any(m == p or m.startswith(f"{p}.") for p in forbidden)]
    assert hits == [], f"Unexpected third-party modules loaded: {hits}"


async def test_missing_adk_extra_raises_actionable_module_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "google.adk", None)
    monkeypatch.setitem(sys.modules, "google.adk.agents", None)

    with pytest.raises(ModuleNotFoundError, match=r"pip install 'rag-composer\[adk\]'") as exc_info:
        _load_adk()
    assert exc_info.value.name == "google.adk"

    runtime = AgentRuntime(AgenticConfig())
    with pytest.raises(ModuleNotFoundError, match=r"pip install 'rag-composer\[adk\]'"):
        runtime.build_agent([])

    with pytest.raises(ModuleNotFoundError, match=r"pip install 'rag-composer\[adk\]'"):
        await runtime.run("Hello?", tools=[], ledger=AgentLedger("run_missing_adk"))


async def test_load_adk_and_real_runner_wiring_with_fake_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ``_load_adk`` + ``AgentRuntime.run`` wire ADK 2.x classes cleanly when installed."""
    captured: dict[str, Any] = {}

    class _FakeLlmAgent:
        def __init__(self, **kwargs: Any) -> None:
            captured["agent_kwargs"] = kwargs
            self.name = kwargs["name"]

    class _FakeGemini:
        def __init__(self, **kwargs: Any) -> None:
            captured["gemini_kwargs"] = kwargs

    class _FakeBuiltInPlanner:
        def __init__(self, **kwargs: Any) -> None:
            captured["planner_kwargs"] = kwargs

    class _FakeRunConfig:
        def __init__(self, **kwargs: Any) -> None:
            captured["run_config_kwargs"] = kwargs

    class _FakeSessionService:
        async def create_session(self, *, app_name: str, user_id: str) -> Any:
            captured["session_req"] = (app_name, user_id)
            return SimpleNamespace(id="adk_sess_1")

    class _FakeRunner:
        def __init__(self, **kwargs: Any) -> None:
            captured["runner_kwargs"] = kwargs

        async def run_async(self, **kwargs: Any) -> Any:
            captured["run_async_kwargs"] = kwargs
            yield _FakeEvent(author="custom_agent", text="Done.\nCITED_CHUNK_IDS: c1", prompt_tokens=50, output_tokens=10, thinking_tokens=2)

    class _FakeTypes:
        @staticmethod
        def HttpOptions(**kwargs: Any) -> dict[str, Any]:
            return {"kind": "HttpOptions", **kwargs}

        @staticmethod
        def HttpRetryOptions(**kwargs: Any) -> dict[str, Any]:
            return {"kind": "HttpRetryOptions", **kwargs}

        @staticmethod
        def ThinkingConfig(**kwargs: Any) -> dict[str, Any]:
            return {"kind": "ThinkingConfig", **kwargs}

        @staticmethod
        def GenerateContentConfig(**kwargs: Any) -> dict[str, Any]:
            return {"kind": "GenerateContentConfig", **kwargs}

        class Part:
            @staticmethod
            def from_text(*, text: str) -> dict[str, str]:
                return {"text": text}

        @staticmethod
        def Content(**kwargs: Any) -> dict[str, Any]:
            return kwargs

    modules: dict[str, ModuleType] = {}
    for mod_name in (
        "google",
        "google.adk",
        "google.adk.agents",
        "google.adk.agents.run_config",
        "google.adk.models",
        "google.adk.models.google_llm",
        "google.adk.planners",
        "google.adk.runners",
        "google.adk.sessions",
        "google.genai",
    ):
        modules[mod_name] = ModuleType(mod_name)
    modules["google.adk.agents"].LlmAgent = _FakeLlmAgent  # type: ignore[attr-defined]
    modules["google.adk.agents.run_config"].RunConfig = _FakeRunConfig  # type: ignore[attr-defined]
    modules["google.adk.models.google_llm"].Gemini = _FakeGemini  # type: ignore[attr-defined]
    modules["google.adk.planners"].BuiltInPlanner = _FakeBuiltInPlanner  # type: ignore[attr-defined]
    modules["google.adk.runners"].Runner = _FakeRunner  # type: ignore[attr-defined]
    modules["google.adk.sessions"].InMemorySessionService = _FakeSessionService  # type: ignore[attr-defined]
    modules["google.genai"].types = _FakeTypes  # type: ignore[attr-defined]
    for mod_name, mod in modules.items():
        monkeypatch.setitem(sys.modules, mod_name, mod)

    cfg = AgenticConfig(
        model="gemini-4-neon",
        location="us-central1",
        project_id="demo-project",
        thinking_level="low",
        max_llm_calls=4,
        app_name="demo_app",
        agent_name="custom_agent",
    )
    runtime = AgentRuntime(cfg)
    emitter = RecordingStageEmitter(run_id="r_adk", engine="agentic_rag")
    outcome = await runtime.run("Summarize policy", tools=[], ledger=AgentLedger("r_adk"), emitter=emitter)
    assert outcome.final_text == "Done.\nCITED_CHUNK_IDS: c1"
    assert outcome.tokens() == TurnTokens(prompt=50, output=10, thinking=2)
    assert captured["gemini_kwargs"]["model"] == "gemini-4-neon"
    assert captured["gemini_kwargs"]["client_kwargs"]["vertexai"] is True
    assert captured["gemini_kwargs"]["client_kwargs"]["project"] == "demo-project"
    assert captured["gemini_kwargs"]["client_kwargs"]["location"] == "us-central1"
    assert captured["planner_kwargs"]["thinking_config"]["thinking_level"] == "LOW"
    assert captured["run_config_kwargs"]["max_llm_calls"] == 4
    assert captured["session_req"] == ("demo_app", "rag_composer_user")


# ------------------------------------------------------------------ AgenticConfig


def test_agentic_config_defaults_and_immutability() -> None:
    cfg = AgenticConfig()
    assert cfg.model == "gemini-4-neon"
    assert cfg.location == "global"
    assert cfg.project_id == ""
    assert cfg.thinking_level == "HIGH"
    assert cfg.max_tool_calls == 8
    assert cfg.max_llm_calls == 6
    assert cfg.timeout_seconds == 90.0
    assert cfg.app_name == "rag_composer"
    assert cfg.agent_name == "rag_agent"
    assert cfg.system_instruction == ""
    assert cfg.embedding_model == "gemini-embedding-2"
    assert cfg.effective_system_instruction == DEFAULT_SYSTEM_INSTRUCTION

    with pytest.raises(FrozenInstanceError):
        cfg.model = "other"  # type: ignore[misc]

    custom = AgenticConfig(thinking_level="medium", system_instruction="  Be concise.  ")
    assert custom.thinking_level == "MEDIUM"
    assert custom.effective_system_instruction == "Be concise."


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model": ""},
        {"location": "   "},
        {"thinking_level": ""},
        {"max_tool_calls": 0},
        {"max_tool_calls": True},
        {"max_tool_calls": 257},
        {"max_llm_calls": 0},
        {"max_llm_calls": False},
        {"max_llm_calls": 65},
        {"timeout_seconds": 0},
        {"timeout_seconds": -1.5},
        {"timeout_seconds": float("nan")},
        {"timeout_seconds": float("inf")},
        {"timeout_seconds": 601.0},
        {"app_name": ""},
        {"agent_name": "bad-name-with-dash"},
        {"embedding_model": ""},
    ],
)
def test_agentic_config_rejects_invalid_values(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        AgenticConfig(**kwargs)


def test_build_system_instruction_tailors_to_tools() -> None:
    text = build_system_instruction(enabled_tools=(SEARCH_TOOL, CALCULATOR_TOOL), max_tool_calls=5)
    assert SEARCH_TOOL in text
    assert CALCULATOR_TOOL in text
    assert AMENDMENTS_TOOL not in text
    assert "5 tool call" in text


# ------------------------------------------------------------------ AgentToolRegistry & typing.get_type_hints


async def test_registry_builtins_custom_registration_and_type_hints() -> None:
    c1 = _chunk("c1", "Hourly rate is $125.00 under SEC-1.1.")
    amend_chunk = _chunk("a1", "Updated rate is $140.00.", amendment_number=2, amends_section="SEC-1.1")
    events: list[dict[str, Any]] = []

    async def fake_search(
        query: str,
        *,
        caller_access: CallerAccessContext | None = None,
        solicitation_filter: str | None = None,
        element_types: tuple[str, ...] | None = None,
        top_k: int | None = None,
    ) -> list[DocumentChunk]:
        return [c1]

    def fake_amend(solicitation_id: str, section_id: str, *, caller_access: Any = None) -> list[DocumentChunk]:
        return [amend_chunk]

    def lookup_status(record_id: str, include_history: bool = False) -> dict[str, Any]:
        """Look up record lifecycle status."""
        return {"record_id": record_id, "state": "active", "history": [] if not include_history else ["created"]}

    async def format_tag(label: str, tool_context: Any = None) -> str:
        """Format a canonical tag."""
        cid = getattr(tool_context, "function_call_id", "none")
        return f"{label}:{cid}"

    def compute_with_extra(key: str, *, deps: AgentToolDeps) -> ToolOutput:
        val = deps.extra.get(key, "missing")
        return ToolOutput(response={"status": "ok", "value": val}, summary=f"{key}={val}")

    registry = AgentToolRegistry()
    assert registry.builtin_names == BUILTIN_TOOL_NAMES
    registry.register(lookup_status)
    registry.register(AgentToolSpec(name="format_tag", description="Format a tag", handler=format_tag))
    registry.register(compute_with_extra)

    with pytest.raises(ValueError, match="already registered"):
        registry.register(lookup_status)
    with pytest.raises(ValueError, match="already registered"):
        registry.register(lambda x: x, name=CALCULATOR_TOOL)
    with pytest.raises(ValueError, match="explicit 'name'"):
        registry.register(lambda x: x)

    ledger = AgentLedger("run_reg")
    deps = AgentToolDeps(
        ledger=ledger,
        search_fn=fake_search,
        amendment_fn=fake_amend,
        on_tool_event=lambda ev: events.append(ev),
        extra={"region": "west"},
    )
    bound = registry.bind(deps)
    by_name = {fn.__name__: fn for fn in bound}
    assert set(by_name) == {
        SEARCH_TOOL,
        AMENDMENTS_TOOL,
        CALCULATOR_TOOL,
        VERIFY_TOOL,
        "lookup_status",
        "format_tag",
        "compute_with_extra",
    }

    # CRITICAL ADK invariant: typing.get_type_hints MUST succeed on every bound tool at runtime.
    for tool_fn in bound:
        hints = get_type_hints(tool_fn)
        assert "tool_context" in hints
        assert hints["tool_context"] is Any
        assert "return" in hints

    s_res = await by_name[SEARCH_TOOL]("hourly rate", element_types=["narrative_text"], top_k=3)
    assert s_res["status"] == "ok" and s_res["count"] == 1
    assert "c1" in deps.seen_chunks

    a_res = await by_name[AMENDMENTS_TOOL]("scope_01", "SEC-1.1")
    assert a_res["has_amendment"] is True
    assert "a1" in deps.seen_chunks

    calc_res = await by_name[CALCULATOR_TOOL]("hours * rate", {"hours": 10, "rate": 140})
    assert calc_res["value"] == 1400.0
    assert ledger.calc_values == (1400.0,)

    ver_res = await by_name[VERIFY_TOOL]("Under SEC-1.1 the total is $1,400.00.", ["c1", "a1"])
    assert ver_res["verified"] is True

    cust_res = await by_name["lookup_status"]("rec-9", include_history=True)
    assert cust_res == {"record_id": "rec-9", "state": "active", "history": ["created"], "status": "ok"}

    tag_res = await by_name["format_tag"]("v1", tool_context=SimpleNamespace(function_call_id="call_42"))
    assert tag_res == {"status": "ok", "result": "v1:call_42"}

    extra_res = await by_name["compute_with_extra"]("region")
    assert extra_res == {"status": "ok", "value": "west"}

    assert len(ledger.tool_records) == 7
    assert ledger.tool_record("call_42") is not None
    assert len(events) == 7
    assert events[-2]["call_id"] == "call_42"


async def test_registry_omits_unconfigured_hooks_and_supports_filtering_and_replace() -> None:
    registry = AgentToolRegistry()
    deps = AgentToolDeps(ledger=AgentLedger("run_min"))
    names = [fn.__name__ for fn in registry.bind(deps)]
    assert names == [CALCULATOR_TOOL, VERIFY_TOOL]

    with pytest.raises(ValueError, match="requires deps.search_fn"):
        registry.bind(deps, enabled_tools=[SEARCH_TOOL])
    with pytest.raises(ValueError, match="requires deps.amendment_fn"):
        registry.bind(deps, enabled_tools=[AMENDMENTS_TOOL])
    with pytest.raises(ValueError, match="Unknown tool"):
        registry.bind(deps, enabled_tools=["nonexistent"])

    registry.register(lambda x: {"x": x}, name="echo", description="Echo input")
    custom_only = registry.bind(deps, include_builtins=False)
    assert [fn.__name__ for fn in custom_only] == ["echo"]
    with pytest.raises(ValueError, match="include_builtins=False"):
        registry.bind(deps, include_builtins=False, enabled_tools=[CALCULATOR_TOOL])

    registry.register(lambda x: {"x2": x}, name="echo", description="Echo v2", replace=True)
    assert registry.get("echo") is not None
    assert registry.get("echo").description == "Echo v2"  # type: ignore[union-attr]
    assert registry.unregister("echo") is True
    assert registry.unregister("echo") is False


def test_custom_tool_with_unresolvable_annotation_fails_loud_at_bind() -> None:
    def bad_tool(x: str, tool_context: Any = None) -> dict[str, Any]:
        return {"x": x}

    # Simulate a TYPE_CHECKING-only annotation string left unresolved.
    bad_tool.__annotations__["tool_context"] = "MissingToolContext"
    registry = AgentToolRegistry()
    registry.register(bad_tool)
    deps = AgentToolDeps(ledger=AgentLedger("run_bad_ann"))
    with pytest.raises(NameError, match=r"tool_context: Any = None"):
        registry.bind(deps, include_builtins=False)


async def test_search_corpus_caps_seen_chunks_and_extracts_usage_metadata() -> None:
    class _SearchResult:
        def __init__(self, chunks: list[DocumentChunk]) -> None:
            self.chunks = chunks
            self.embedding_tokens = 32
            self.rank_billed_counts = 1

        def stage_payload(self, stage: str) -> dict[str, Any]:
            return {"bytes_processed": 1024} if stage == "retrieve" else {}

    chunks = [_chunk(f"c{i}", f"Chunk number {i}") for i in range(6)]
    ledger = AgentLedger("run_cap")
    deps = AgentToolDeps(ledger=ledger, search_fn=lambda q, **kw: _SearchResult(chunks), max_seen_chunks=3)
    search_fn = {fn.__name__: fn for fn in AgentToolRegistry().bind(deps)}[SEARCH_TOOL]
    res = await search_fn("test")
    assert res["count"] == 6
    assert list(deps.seen_chunks.keys()) == ["c0", "c1", "c2"]
    assert len(ledger.chunks) == 6
    assert ledger.usage.embedding_tokens == 32
    assert ledger.usage.rank_billed_counts == 1
    assert ledger.usage.bigquery_bytes == 1024
    assert ledger.usage.search_calls == 1


async def test_builtin_argument_errors_return_error_dicts_not_exceptions() -> None:
    ledger = AgentLedger("run_err")
    deps = AgentToolDeps(
        ledger=ledger,
        search_fn=lambda q, **kw: [],
        amendment_fn=lambda s, sec, **kw: [],
    )
    by_name = {fn.__name__: fn for fn in AgentToolRegistry().bind(deps)}

    assert (await by_name[CALCULATOR_TOOL]("1 / 0"))["status"] == "error"
    assert (await by_name[CALCULATOR_TOOL]("2 ** 10"))["status"] == "error"
    assert (await by_name[SEARCH_TOOL]("   "))["status"] == "error"
    assert (await by_name[SEARCH_TOOL]("ok", top_k=0))["status"] == "error"
    assert (await by_name[AMENDMENTS_TOOL]("", "SEC-1"))["status"] == "error"
    assert (await by_name[AMENDMENTS_TOOL]("scope_01", ""))["status"] == "error"
    assert (await by_name[VERIFY_TOOL]("", ["c1"]))["status"] == "error"
    assert (await by_name[VERIFY_TOOL]("draft", []))["status"] == "error"
    assert all(rec.status == "error" for rec in ledger.tool_records)


async def test_verify_claims_uses_prepopulated_seen_chunks_and_reports_unknowns() -> None:
    c1 = _chunk("c1", "Annual SLA is 99.9%.")
    deps = AgentToolDeps(ledger=AgentLedger("run_seen"), seen_chunks={"c1": c1})
    verify_fn = {fn.__name__: fn for fn in AgentToolRegistry().bind(deps)}[VERIFY_TOOL]
    res = await verify_fn("Annual SLA is 99.9%.", ["c1", "missing_id"])
    assert res["verified"] is False
    assert res["unknown_chunk_ids"] == ["missing_id"]
    assert res["cited_chunk_ids"] == ["c1"]
    assert res["unsupported_claims"] == []


async def test_check_amendments_supports_dict_and_scalar_returns() -> None:
    c1 = _chunk("a_dict", "Superseding clause", amendment_number=1)
    deps_dict = AgentToolDeps(
        ledger=AgentLedger("r_d"),
        amendment_fn=lambda s, sec, **kw: {"chunks": [c1], "source": "graph"},
    )
    fn_d = {fn.__name__: fn for fn in AgentToolRegistry().bind(deps_dict)}[AMENDMENTS_TOOL]
    out_d = await fn_d("scope_01", "SEC-2")
    assert out_d["status"] == "ok" and out_d["source"] == "graph"
    assert "a_dict" in deps_dict.seen_chunks

    deps_scalar = AgentToolDeps(
        ledger=AgentLedger("r_s"),
        amendment_fn=lambda s, sec, **kw: ["note-1"],
    )
    fn_s = {fn.__name__: fn for fn in AgentToolRegistry().bind(deps_scalar)}[AMENDMENTS_TOOL]
    out_s = await fn_s("scope_01", "SEC-2")
    assert out_s["result"] == ["note-1"]


# ------------------------------------------------------------------ closure-pinned ACL & scope


async def test_caller_access_and_scope_are_closure_pinned_and_unspoofable() -> None:
    restricted = _access("public_reader", ("public",), is_restricted=True)
    admin = _access("admin", ("public", "confidential"), is_restricted=False)
    observed: list[tuple[str, Any, Any]] = []

    def fake_search(query: str, *, caller_access: Any = None, solicitation_filter: Any = None) -> list[DocumentChunk]:
        observed.append(("search", caller_access, solicitation_filter))
        return []

    def fake_amend(solicitation_id: str, section_id: str, *, caller_access: Any = None) -> list[DocumentChunk]:
        observed.append(("amend", caller_access, solicitation_id))
        return []

    def custom_with_access(item: str, *, caller_access: Any = None) -> dict[str, Any]:
        observed.append(("custom_access", caller_access, item))
        return {"ok": True}

    def custom_with_deps(item: str, *, deps: Any) -> dict[str, Any]:
        observed.append(("custom_deps", deps.caller_access, deps.solicitation_filter))
        return {"ok": True}

    def custom_with_kwargs(item: str, **kwargs: Any) -> dict[str, Any]:
        return {"item": item, "extra": kwargs}

    registry = AgentToolRegistry()
    registry.register(custom_with_access)
    registry.register(custom_with_deps)
    registry.register(custom_with_kwargs)

    deps = AgentToolDeps(
        ledger=AgentLedger("run_acl"),
        caller_access=restricted,
        solicitation_filter="tenant_a",
        search_fn=fake_search,
        amendment_fn=fake_amend,
    )
    by_name = {fn.__name__: fn for fn in registry.bind(deps)}

    # None of the exposed signatures may advertise caller_access or deps.
    for fn in by_name.values():
        params = inspect.signature(fn).parameters
        assert "caller_access" not in params
        assert "deps" not in params

    # LLM-supplied caller_access kwargs MUST fail with TypeError.
    with pytest.raises(TypeError, match="caller_access"):
        await by_name[SEARCH_TOOL]("secrets", caller_access=admin)
    with pytest.raises(TypeError, match="caller_access"):
        await by_name[AMENDMENTS_TOOL]("tenant_a", "SEC-1", caller_access=admin)
    with pytest.raises(TypeError, match="caller_access"):
        await by_name["custom_with_access"]("x", caller_access=admin)
    with pytest.raises(TypeError, match="deps"):
        await by_name["custom_with_deps"]("x", deps=deps)
    with pytest.raises(TypeError, match="caller_access"):
        await by_name["custom_with_kwargs"]("x", caller_access=admin)

    # Mutating deps after bind() must NOT affect already-bound tool closures.
    deps.caller_access = admin
    deps.solicitation_filter = "tenant_b"

    await by_name[SEARCH_TOOL]("pricing")
    await by_name[AMENDMENTS_TOOL]("", "SEC-1")
    await by_name["custom_with_access"]("k")
    await by_name["custom_with_deps"]("k")

    assert observed == [
        ("search", restricted, "tenant_a"),
        ("amend", restricted, "tenant_a"),
        ("custom_access", restricted, "k"),
        ("custom_deps", restricted, "tenant_a"),
    ]

    # Cross-scope solicitation_id returns tool error without invoking backend.
    err_search = await by_name[SEARCH_TOOL]("pricing", solicitation_id="tenant_b")
    assert err_search["status"] == "error" and "forbidden" in err_search["error"]
    err_amend = await by_name[AMENDMENTS_TOOL]("tenant_b", "SEC-1")
    assert err_amend["status"] == "error" and "forbidden" in err_amend["error"]
    assert len(observed) == 4


async def test_hooks_missing_caller_access_param_fail_closed() -> None:
    restricted = _access("reader", ("public",), is_restricted=True)
    deps = AgentToolDeps(
        ledger=AgentLedger("run_fail_closed"),
        caller_access=restricted,
        search_fn=lambda query: [],  # type: ignore[misc]
        amendment_fn=lambda sol, sec: [],
    )
    by_name = {fn.__name__: fn for fn in AgentToolRegistry().bind(deps)}
    with pytest.raises(TypeError, match="caller_access"):
        await by_name[SEARCH_TOOL]("test")
    with pytest.raises(TypeError, match="caller_access"):
        await by_name[AMENDMENTS_TOOL]("scope_01", "SEC-1")


# ------------------------------------------------------------------ budget & ledger


async def test_max_tool_calls_budget_enforced_sequentially_and_concurrently() -> None:
    executed = 0

    async def slow_tool(label: str) -> str:
        nonlocal executed
        executed += 1
        await asyncio.sleep(0.01)
        return label

    registry = AgentToolRegistry()
    registry.register(slow_tool)
    deps = AgentToolDeps(ledger=AgentLedger("run_budget"))
    tool = registry.bind(deps, include_builtins=False, max_tool_calls=2)[0]

    results = await asyncio.gather(tool("a"), tool("b"), tool("c"), return_exceptions=True)
    ok = [r for r in results if isinstance(r, dict)]
    errs = [r for r in results if isinstance(r, AgentLimitError)]
    assert len(ok) == 2
    assert len(errs) == 1
    assert executed == 2
    assert len(deps.ledger.tool_records) == 2


# ------------------------------------------------------------------ resolve_citations


def test_resolve_citations_line_inline_ledger_and_abstention() -> None:
    c1 = _chunk("chunk_1")
    c2 = _chunk("chunk_2")
    c3 = _chunk("chunk_3")
    seen = {"chunk_1": c1, "chunk_2": c2, "chunk_3": c3}

    res = resolve_citations(
        "The rate is $200.\nCITED_CHUNK_IDS: `chunk_2`, fake_9, chunk_1, chunk_2, chunk_3",
        seen,
        max_citations=2,
    )
    assert res.answer == "The rate is $200."
    assert [c.chunk_id for c in res.chunks] == ["chunk_2", "chunk_1"]
    assert res.rejected_ids == ("fake_9",)
    assert res.source == "cited_chunk_ids_line"

    inline = resolve_citations("See chunk_1 for details.", seen)
    assert [c.chunk_id for c in inline.chunks] == ["chunk_1"]
    assert inline.source == "inline_chunk_ids"

    ledger = AgentLedger("r_cit")
    ledger.register_chunks([c1])
    from_ledger = resolve_citations("Verified.\nCITED_CHUNK_IDS: chunk_1", ledger)
    assert [c.chunk_id for c in from_ledger.chunks] == ["chunk_1"]

    with pytest.raises(AgentProtocolError, match="empty"):
        resolve_citations("CITED_CHUNK_IDS: chunk_1", seen)

    with pytest.raises(AgentProtocolError, match="cites no chunk"):
        resolve_citations("Unsupported answer.", seen)

    with pytest.raises(AgentProtocolError, match="cites no chunk"):
        resolve_citations("No access.\nCITED_CHUNK_IDS: none", seen, allow_empty_abstention=False)

    for marker in ("none", "N/A", "null", "[]"):
        abstain = resolve_citations(
            f"Access restricted.\nCITED_CHUNK_IDS: {marker}",
            {},
            allow_empty_abstention=True,
        )
        assert abstain.answer == "Access restricted."
        assert abstain.chunks == ()
        assert abstain.source == "acl_abstention"

    abstain_plain = resolve_citations("Access restricted.", {}, allow_empty_abstention=True)
    assert abstain_plain.source == "acl_abstention" and abstain_plain.chunks == ()

    # Fabricated chunk IDs are rejected even when allow_empty_abstention=True.
    with pytest.raises(AgentProtocolError, match="cites no chunk"):
        resolve_citations("Claim.\nCITED_CHUNK_IDS: fabricated_1", {}, allow_empty_abstention=True)


# ------------------------------------------------------------------ AgentRuntime & TurnTranslator


async def test_runtime_with_fake_runner_emits_agent_turn_and_tracks_repair() -> None:
    c1 = _chunk("c1", "Base rate is $100 per hour.")
    ledger = AgentLedger("run_rt")
    deps = AgentToolDeps(ledger=ledger, search_fn=lambda q, **kw: [c1])
    tools = AgentToolRegistry().bind(deps)

    class _FakeRunner:
        def __init__(self, *, agent: Any, app_name: str, session_service: Any) -> None:
            self.agent = agent
            self.session_service = session_service

        async def run_async(self, **kwargs: Any) -> Any:
            by_name = {fn.__name__: fn for fn in self.agent.tools}
            # Partial & other-author events must be ignored.
            yield _FakeEvent(text="partial", partial=True)
            yield _FakeEvent(author="user", text="ignored")

            # Turn 1: model requests search_corpus.
            call1 = SimpleNamespace(id="fc_1", name=SEARCH_TOOL, args={"query": "rate"})
            yield _FakeEvent(calls=[call1], prompt_tokens=100, output_tokens=15, thinking_tokens=10)
            res1 = await by_name[SEARCH_TOOL]("rate", tool_context=SimpleNamespace(function_call_id="fc_1"))
            yield _FakeEvent(responses=[SimpleNamespace(id="fc_1", name=SEARCH_TOOL, response=res1)])

            # Turn 2: model calls verify_claims with an unsupported amount ($999).
            call2 = SimpleNamespace(id="fc_2", name=VERIFY_TOOL, args={"draft_answer": "$999", "cited_chunk_ids": ["c1"]})
            yield _FakeEvent(calls=[call2], prompt_tokens=120, output_tokens=20, thinking_tokens=5)
            res2 = await by_name[VERIFY_TOOL]("$999", ["c1"], tool_context=SimpleNamespace(function_call_id="fc_2"))
            yield _FakeEvent(responses=[SimpleNamespace(id="fc_2", name=VERIFY_TOOL, response=res2)])

            # Turn 3 (repair turn): model emits final answer (with a thought part excluded from final_text).
            yield _FakeEvent(
                thought_text="internal reasoning",
                text="The base rate is $100 per hour.\nCITED_CHUNK_IDS: c1",
                prompt_tokens=150,
                output_tokens=25,
                thinking_tokens=8,
            )

    runtime = AgentRuntime(AgenticConfig(), runner_factory=_FakeRunner)
    emitter = RecordingStageEmitter(run_id="run_rt", engine="agentic_rag")
    outcome = await runtime.run("What is the base rate?", tools=tools, ledger=ledger, emitter=emitter)

    assert outcome.final_text == "The base rate is $100 per hour.\nCITED_CHUNK_IDS: c1"
    assert len(outcome.turns) == 3
    assert outcome.tokens() == TurnTokens(prompt=370, output=60, thinking=23)
    assert len(outcome.steps) == 2
    assert all(isinstance(s, AgentStep) for s in outcome.steps)

    turn_events = [e for e in emitter.events if e["event"] == "agent_turn"]
    assert [e["kind"] for e in turn_events] == [
        "model",
        "tool_call",
        "tool_result",
        "model",
        "tool_call",
        "tool_result",
        "model",
    ]
    assert [e["seq"] for e in turn_events] == [1, 2, 3, 4, 5, 6, 7]
    assert turn_events[-1]["repair"] is True
    assert turn_events[0]["repair"] is False


async def test_runtime_enforces_timeout_and_closes_stream() -> None:
    closed = False

    class _SlowRunner:
        def __init__(self, *, agent: Any, app_name: str) -> None:
            pass

        async def run_async(self, **kwargs: Any) -> Any:
            nonlocal closed
            try:
                await asyncio.sleep(5.0)
                yield _FakeEvent(text="late")
            finally:
                closed = True

    runtime = AgentRuntime(AgenticConfig(timeout_seconds=0.05), runner_factory=_SlowRunner)
    with pytest.raises(AgentTimeoutError, match="timeout"):
        await runtime.run("slow query", tools=[], ledger=AgentLedger("run_to"))
    assert closed is True


async def test_runtime_enforces_llm_and_tool_call_limits_and_protocol() -> None:
    class _TooManyTurnsRunner:
        def __init__(self, *, agent: Any, app_name: str) -> None:
            pass

        async def run_async(self, **kwargs: Any) -> Any:
            yield _FakeEvent(calls=[SimpleNamespace(id="1", name=CALCULATOR_TOOL, args={"expression": "1"})])
            yield _FakeEvent(calls=[SimpleNamespace(id="2", name=CALCULATOR_TOOL, args={"expression": "2"})])

    rt_turns = AgentRuntime(AgenticConfig(max_llm_calls=1), runner_factory=_TooManyTurnsRunner)
    with pytest.raises(AgentLimitError, match="max_llm_calls"):
        await rt_turns.run("q", tools=[], ledger=AgentLedger("r1"))

    class _TooManyToolsRunner:
        def __init__(self, *, agent: Any, app_name: str) -> None:
            pass

        async def run_async(self, **kwargs: Any) -> Any:
            calls = [SimpleNamespace(id=str(i), name=CALCULATOR_TOOL, args={}) for i in range(3)]
            yield _FakeEvent(calls=calls)

    rt_tools = AgentRuntime(AgenticConfig(max_tool_calls=2), runner_factory=_TooManyToolsRunner)
    with pytest.raises(AgentLimitError, match="max_tool_calls"):
        await rt_tools.run("q", tools=[], ledger=AgentLedger("r2"))

    class _NoUsageRunner:
        def __init__(self, *, agent: Any, app_name: str) -> None:
            pass

        async def run_async(self, **kwargs: Any) -> Any:
            yield _FakeEvent(text="hi", include_usage=False)

    rt_usage = AgentRuntime(AgenticConfig(), runner_factory=_NoUsageRunner)
    with pytest.raises(AgentProtocolError, match="usage_metadata"):
        await rt_usage.run("q", tools=[], ledger=AgentLedger("r3"))

    class _NoFinalTextRunner:
        def __init__(self, *, agent: Any, app_name: str) -> None:
            pass

        async def run_async(self, **kwargs: Any) -> Any:
            yield _FakeEvent(text="draft", final=False)

    rt_empty = AgentRuntime(AgenticConfig(), runner_factory=_NoFinalTextRunner)
    with pytest.raises(AgentProtocolError, match="without a final text"):
        await rt_empty.run("q", tools=[], ledger=AgentLedger("r4"))

    class _FloodRunner:
        def __init__(self, *, agent: Any, app_name: str) -> None:
            pass

        async def run_async(self, **kwargs: Any) -> Any:
            for _ in range(MAX_RUNNER_EVENTS + 5):
                yield _FakeEvent(partial=True)

    rt_flood = AgentRuntime(AgenticConfig(), runner_factory=_FloodRunner)
    with pytest.raises(AgentLimitError, match="more than"):
        await rt_flood.run("q", tools=[], ledger=AgentLedger("r5"))

    class _AdkLimitRunner:
        def __init__(self, *, agent: Any, app_name: str) -> None:
            pass

        async def run_async(self, **kwargs: Any) -> Any:
            class LlmCallsLimitExceededError(RuntimeError):
                pass

            if False:
                yield _FakeEvent()
            raise LlmCallsLimitExceededError("limit reached")

    rt_adk_lim = AgentRuntime(AgenticConfig(), runner_factory=_AdkLimitRunner)
    with pytest.raises(AgentLimitError, match="max_llm_calls"):
        await rt_adk_lim.run("q", tools=[], ledger=AgentLedger("r6"))


async def test_runtime_run_fn_variants_and_timeout() -> None:
    async def fn_dict(user_message: str) -> dict[str, Any]:
        return {"final_text": f"Echo: {user_message}", "prompt_tokens": 10, "output_tokens": 5}

    out1 = await AgentRuntime(run_fn=fn_dict).run("hello", tools=[], ledger=AgentLedger("rf1"))
    assert out1.final_text == "Echo: hello"
    assert out1.tokens() == TurnTokens(prompt=10, output=5, thinking=0)

    async def fn_outcome() -> AgentOutcome:
        return AgentOutcome(
            turns=[ModelTurn(1, 2, TurnTokens(20, 10, 0), (), "ok")],
            final_text="ok",
            final_turn_index=1,
        )

    out2 = await AgentRuntime(run_fn=fn_outcome).run("hello", tools=[], ledger=AgentLedger("rf2"))
    assert out2.final_text == "ok"

    async def fn_gen():
        yield _FakeEvent(text="streamed", prompt_tokens=11, output_tokens=7, thinking_tokens=0)

    out3 = await AgentRuntime(run_fn=fn_gen).run("hello", tools=[], ledger=AgentLedger("rf3"))
    assert out3.final_text == "streamed"

    async def fn_missing_tokens() -> dict[str, Any]:
        return {"final_text": "nope"}

    with pytest.raises(AgentProtocolError, match="token counts"):
        await AgentRuntime(run_fn=fn_missing_tokens).run("hello", tools=[], ledger=AgentLedger("rf4"))

    async def fn_slow() -> dict[str, Any]:
        await asyncio.sleep(5.0)
        return {"final_text": "late", "prompt_tokens": 1, "output_tokens": 1}

    with pytest.raises(AgentTimeoutError):
        await AgentRuntime(AgenticConfig(timeout_seconds=0.05), run_fn=fn_slow).run(
            "hello", tools=[], ledger=AgentLedger("rf5")
        )


def test_turn_translator_max_tool_calls_per_turn() -> None:
    translator = TurnTranslator(AgentLedger("rt_pt"), max_llm_calls=4, max_tool_calls=8, max_tool_calls_per_turn=1)
    calls = [SimpleNamespace(id="1", name=CALCULATOR_TOOL, args={}), SimpleNamespace(id="2", name=CALCULATOR_TOOL, args={})]
    with pytest.raises(AgentLimitError, match="max_tool_calls_per_turn"):
        translator.translate(_FakeEvent(calls=calls))


# ------------------------------------------------------------------ AgenticRAGEngine end-to-end


async def test_agentic_rag_engine_end_to_end() -> None:
    c1 = _chunk("c1", "Storage tier costs $50 per TB under SEC-9.1.", layout_source="documentai_layout")
    c2 = _chunk("c2", "Diagram of failover topology.", element_type="diagram", layout_source="gemini_vision")
    seen_filters: list[tuple[Any, Any]] = []

    async def search_fn(query: str, *, caller_access: Any = None, solicitation_filter: Any = None) -> list[DocumentChunk]:
        seen_filters.append((caller_access, solicitation_filter))
        return [c1, c2]

    class _Runner:
        def __init__(self, *, agent: Any, app_name: str) -> None:
            self.agent = agent

        async def run_async(self, **kwargs: Any) -> Any:
            by_name = {fn.__name__: fn for fn in self.agent.tools}
            yield _FakeEvent(calls=[SimpleNamespace(id="s1", name=SEARCH_TOOL, args={"query": "storage"})], prompt_tokens=1_000, output_tokens=50, thinking_tokens=0)
            s_out = await by_name[SEARCH_TOOL]("storage", tool_context=SimpleNamespace(function_call_id="s1"))
            yield _FakeEvent(responses=[SimpleNamespace(id="s1", name=SEARCH_TOOL, response=s_out)])
            yield _FakeEvent(calls=[SimpleNamespace(id="k1", name=CALCULATOR_TOOL, args={"expression": "50 * 4"})], prompt_tokens=1_000, output_tokens=50, thinking_tokens=0)
            k_out = await by_name[CALCULATOR_TOOL]("50 * 4", tool_context=SimpleNamespace(function_call_id="k1"))
            yield _FakeEvent(responses=[SimpleNamespace(id="k1", name=CALCULATOR_TOOL, response=k_out)])
            yield _FakeEvent(
                text="4 TB costs $200 under SEC-9.1.\nCITED_CHUNK_IDS: c1",
                prompt_tokens=2_000,
                output_tokens=100,
                thinking_tokens=0,
            )

    prices = PriceRegistry()
    prices.register("gemini-4-neon", ModelPrice(model="gemini-4-neon", input_usd_per_1m=2.0, output_usd_per_1m=10.0))

    engine = AgenticRAGEngine(
        AgenticConfig(model="gemini-4-neon"),
        search_fn=search_fn,
        runner_factory=_Runner,
        price_registry=prices,
        query_prep_fn=lambda q: q.strip(),
    )
    assert engine.engine_id == "agentic_rag"
    assert engine.engine_label == "Agentic RAG (ADK)"
    assert engine.tier_profile == "agentic"
    assert engine.stages == ("query_prep", "agent_turn", "synthesize", "evaluate")

    emitter = RecordingStageEmitter(run_id="run_e2e", engine=engine.engine_id)
    result = await engine.run_query(
        "What does 4 TB cost?",
        question_id="q_01",
        solicitation_filter="scope_01",
        emitter=emitter,
    )
    assert isinstance(result, EngineResult)
    assert result.answer == "4 TB costs $200 under SEC-9.1."
    assert [c.chunk_id for c in result.citations] == ["c1"]
    assert len(result.retrieved_chunks) == 2
    assert len(result.agent_steps) == 2
    assert result.usage.prompt_tokens == 4_000
    assert result.usage.output_tokens == 200
    # 4000/1e6 * 2.0 + 200/1e6 * 10.0 = 0.008 + 0.002 = 0.01
    assert result.cost_usd == pytest.approx(0.01)
    assert result.flags.adk_runner_used is True
    assert result.flags.layout_source == "documentai_layout+gemini_vision"
    assert [rec.stage for rec in result.stage_log] == ["query_prep", "agent_turn", "synthesize"]
    assert seen_filters == [(None, "scope_01")]


async def test_agentic_rag_engine_restricted_acl_abstention_and_pinning() -> None:
    restricted = _access("analyst_limited", ("public",), is_restricted=True)
    observed_access: list[Any] = []

    def search_fn(query: str, *, caller_access: Any = None, solicitation_filter: Any = None) -> list[DocumentChunk]:
        observed_access.append(caller_access)
        return []

    class _AbstainRunner:
        def __init__(self, *, agent: Any, app_name: str) -> None:
            self.agent = agent

        async def run_async(self, **kwargs: Any) -> Any:
            by_name = {fn.__name__: fn for fn in self.agent.tools}
            yield _FakeEvent(calls=[SimpleNamespace(id="s1", name=SEARCH_TOOL, args={"query": "restricted"})])
            out = await by_name[SEARCH_TOOL]("restricted", tool_context=SimpleNamespace(function_call_id="s1"))
            yield _FakeEvent(responses=[SimpleNamespace(id="s1", name=SEARCH_TOOL, response=out)])
            yield _FakeEvent(text="No authorized documents matched.\nCITED_CHUNK_IDS: none")

    engine = AgenticRAGEngine(AgenticConfig(), search_fn=search_fn, runner_factory=_AbstainRunner)
    emitter = RecordingStageEmitter(run_id="run_acl_e2e", engine=engine.engine_id)
    res = await engine.run_query(
        "Show restricted appendix",
        question_id=None,
        solicitation_filter=None,
        emitter=emitter,
        caller_access=restricted,
    )
    assert res.citations == []
    assert res.answer == "No authorized documents matched."
    assert observed_access == [restricted]
    agent_rec = next(r for r in res.stage_log if r.stage == "agent_turn")
    assert agent_rec.payload["citation_source"] == "acl_abstention"
    assert agent_rec.payload["acl_restricted"] is True
    assert agent_rec.payload["acl_groups"] == ["public"]

    # Same runner when UNRESTRICTED must fail loud because no citation was returned.
    emitter_unres = NullStageEmitter(run_id="run_unres", engine=engine.engine_id)
    with pytest.raises(AgentProtocolError, match="cites no chunk"):
        await engine.run_query(
            "Show restricted appendix",
            question_id=None,
            solicitation_filter=None,
            emitter=emitter_unres,
            caller_access=None,
        )
    failed = [r for r in emitter_unres.records if r.status == "failed"]
    assert len(failed) == 1 and failed[0].stage == "agent_turn"


async def test_agentic_rag_engine_validation() -> None:
    with pytest.raises(ValueError, match="either runtime or runner_factory"):
        AgenticRAGEngine(runtime=AgentRuntime(), runner_factory=lambda **kw: None)

    engine = AgenticRAGEngine(runner_factory=lambda **kw: None)
    with pytest.raises(TypeError, match="BaseStageEmitter"):
        await engine.run_query("hi", question_id=None, solicitation_filter=None, emitter=object())  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="CallerAccessContext"):
        await engine.run_query(
            "hi",
            question_id=None,
            solicitation_filter=None,
            emitter=NullStageEmitter(run_id="r", engine="agentic_rag"),
            caller_access="admin",  # type: ignore[arg-type]
        )
