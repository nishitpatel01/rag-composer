"""Unit tests for rag_composer.core.acl (generic narrowing-only AclPolicy & helpers)."""

from __future__ import annotations

import pytest

from rag_composer.core.acl import (
    ACL_RECORDING_MARKER,
    ALL_ACCESS_PERSONA_ID,
    ARCHITECTURE_ACL_CAPABILITIES,
    AclEnforcementUnsupportedError,
    AclPersona,
    AclPolicy,
    AclValidationError,
    ArchitectureAclCapability,
    CallerAccessContext,
    acl_recording_question_id,
    acl_refusal_answer,
    acl_stage_metadata,
    is_acl_recording_question_id,
)


def _sample_policy() -> AclPolicy:
    groups = frozenset({"public_kb", "clinical_notes", "billing_ops", "exec_board"})
    personas = (
        AclPersona(
            persona_id=ALL_ACCESS_PERSONA_ID,
            label="All Access",
            short_label="All",
            description="Full organizational read scope",
            groups=("public_kb", "clinical_notes", "billing_ops", "exec_board"),
        ),
        AclPersona(
            persona_id="support_agent",
            label="Support Agent",
            short_label="Support",
            groups=("public_kb",),
        ),
        AclPersona(
            persona_id="clinician",
            label="Clinician",
            short_label="Clinical",
            groups=("public_kb", "clinical_notes"),
        ),
        AclPersona(
            persona_id="revenue_analyst",
            label="Revenue Analyst",
            short_label="Billing",
            groups=("public_kb", "billing_ops"),
        ),
    )

    def classify(doc_name: str) -> tuple[str, ...]:
        lower = doc_name.lower()
        if "chart" in lower:
            return ("clinical_notes", "exec_board")
        if "invoice" in lower:
            return ("billing_ops", "exec_board")
        return ("public_kb", "exec_board")

    return AclPolicy.from_personas(groups, personas, doc_classifier=classify)


def test_acl_policy_narrowing_and_never_escalates() -> None:
    policy = _sample_policy()

    # Unrestricted default resolves all_access with full ceiling
    ctx_all = policy.resolve()
    assert ctx_all.persona_id == ALL_ACCESS_PERSONA_ID
    assert set(ctx_all.effective_groups) == policy.allowed_groups
    assert ctx_all.is_restricted is False

    # Caller ceiling strictly narrows even all_access
    ctx_narrowed = policy.resolve(ALL_ACCESS_PERSONA_ID, ceiling_groups=("public_kb", "billing_ops"))
    assert ctx_narrowed.effective_groups == ("billing_ops", "public_kb")
    assert ctx_narrowed.caller_ceiling_groups == ("billing_ops", "public_kb")
    assert ctx_narrowed.is_restricted is True

    # Persona further narrows caller ceiling (intersection)
    ctx_clinician = policy.resolve("clinician", ceiling_groups=("clinical_notes", "billing_ops"))
    assert ctx_clinician.effective_groups == ("clinical_notes",)
    assert ctx_clinician.is_restricted is True

    # Alias resolve_caller_access matches resolve
    assert policy.resolve_caller_access("support_agent") == policy.resolve("support_agent")

    # Zero overlap between ceiling and persona fails closed
    with pytest.raises(AclValidationError, match="zero group overlap"):
        policy.resolve("support_agent", ceiling_groups=("billing_ops",))


def test_acl_policy_fail_closed_validation() -> None:
    policy = _sample_policy()

    # Personas mapping is immutable
    with pytest.raises(TypeError):
        policy.personas["injected"] = AclPersona("injected", "Injected", ("public_kb",))  # type: ignore[index]

    # Unknown persona / empty persona rejected
    with pytest.raises(AclValidationError):
        policy.resolve("nonexistent_persona")
    with pytest.raises(AclValidationError):
        policy.resolve("   ")

    # Unknown group in ceiling rejected
    with pytest.raises(AclValidationError):
        policy.resolve("support_agent", ceiling_groups=("public_kb", "shadow_admin"))
    with pytest.raises(AclValidationError):
        policy.resolve("support_agent", ceiling_groups=())
    with pytest.raises(AclValidationError):
        policy.resolve("support_agent", ceiling_groups="public_kb")  # type: ignore[arg-type]

    # Invalid policy construction rejected
    with pytest.raises(AclValidationError):
        AclPolicy(allowed_groups=frozenset(), personas={})
    with pytest.raises(AclValidationError):
        AclPolicy(
            allowed_groups=frozenset({"public_kb"}),
            personas={"p1": AclPersona("p1", "P1", ("public_kb", "unknown_grp"))},
        )
    with pytest.raises(AclValidationError):
        AclPolicy(
            allowed_groups=frozenset({"public_kb"}),
            personas={"wrong_key": AclPersona("p1", "P1", ("public_kb",))},
        )
    with pytest.raises(AclValidationError):
        AclPersona(persona_id="p1", label="P1", groups=("dup", "dup"))

    # Policy without all_access or default_persona_id fails closed on resolve(None)
    custom = AclPolicy(
        allowed_groups=frozenset({"g1", "g2"}),
        personas={"worker": AclPersona("worker", "Worker", ("g1",))},
    )
    assert custom.resolve("worker").effective_groups == ("g1",)
    with pytest.raises(AclValidationError):
        custom.resolve(None)

    # Policy with explicit default_persona_id resolves None to that default
    custom_default = AclPolicy(
        allowed_groups=frozenset({"g1", "g2"}),
        personas={"worker": AclPersona("worker", "Worker", ("g1",))},
        default_persona_id="worker",
    )
    ctx_def = custom_default.resolve(None)
    assert ctx_def.persona_id == "worker"
    assert ctx_def.is_restricted is True


def test_acl_policy_doc_classification_authorization_and_summary() -> None:
    policy = _sample_policy()
    ctx_support = policy.resolve("support_agent")
    ctx_clinician = policy.resolve("clinician")
    ctx_all = policy.resolve(ALL_ACCESS_PERSONA_ID)

    assert policy.classify_doc("patient_chart_01.pdf") == ("clinical_notes", "exec_board")
    assert policy.is_doc_authorized("faq.pdf", ctx_support) is True
    assert policy.is_doc_authorized("patient_chart_01.pdf", ctx_support) is False
    assert policy.is_doc_authorized("patient_chart_01.pdf", ctx_clinician) is True
    assert policy.is_doc_authorized("invoice_q4.pdf", ctx_clinician) is False
    assert policy.is_doc_authorized("invoice_q4.pdf", ctx_all) is True
    assert policy.is_doc_authorized("invoice_q4.pdf", None) is True

    # Explicit doc_groups bypasses classifier while still validating against allowed_groups
    assert policy.is_doc_authorized("any.pdf", ctx_support, doc_groups=("public_kb",)) is True
    assert policy.is_doc_authorized("any.pdf", ctx_support, doc_groups=("billing_ops",)) is False
    with pytest.raises(AclValidationError):
        policy.is_doc_authorized("any.pdf", ctx_support, doc_groups=("rogue_group",))

    # Context minted from another policy with unknown group fails closed
    foreign_ctx = CallerAccessContext(
        persona_id="foreign",
        label="Foreign",
        effective_groups=("other_tenant",),
        caller_ceiling_groups=("other_tenant",),
        is_restricted=True,
    )
    with pytest.raises(AclValidationError):
        policy.is_doc_authorized("faq.pdf", foreign_ctx)

    summary = policy.corpus_summary(["faq.pdf", "patient_chart_01.pdf", "invoice_q4.pdf"])
    assert summary["total_docs"] == 3
    assert summary["authorized_by_persona"]["support_agent"] == 1
    assert summary["authorized_by_persona"]["clinician"] == 2
    assert summary["authorized_by_persona"]["revenue_analyst"] == 2
    assert summary["authorized_by_persona"][ALL_ACCESS_PERSONA_ID] == 3

    # Classifier returning unknown group fails closed
    bad_policy = AclPolicy(
        allowed_groups=frozenset({"g1"}),
        personas={"p1": AclPersona("p1", "P1", ("g1",))},
        doc_classifier=lambda _: ("not_allowed",),
    )
    with pytest.raises(AclValidationError):
        bad_policy.classify_doc("doc.pdf")

    # Missing classifier fails closed when classify_doc is invoked
    no_clf = AclPolicy(
        allowed_groups=frozenset({"g1"}),
        personas={"p1": AclPersona("p1", "P1", ("g1",))},
    )
    with pytest.raises(AclValidationError):
        no_clf.classify_doc("doc.pdf")


def test_caller_access_context_and_helpers() -> None:
    # Cannot construct CallerAccessContext whose effective_groups exceed ceiling
    with pytest.raises(AclValidationError, match="cannot exceed"):
        CallerAccessContext(
            persona_id="p1",
            label="P1",
            effective_groups=("g1", "g2"),
            caller_ceiling_groups=("g1",),
            is_restricted=True,
        )

    policy = _sample_policy()
    ctx = policy.resolve("clinician")
    ctx_all = policy.resolve(ALL_ACCESS_PERSONA_ID)

    assert acl_recording_question_id("q1", None) == "q1"
    assert acl_recording_question_id("q1", ctx_all) == "q1"
    stem = acl_recording_question_id("q1", ctx)
    assert stem == f"q1{ACL_RECORDING_MARKER}clinician"
    assert is_acl_recording_question_id(stem) is True
    assert is_acl_recording_question_id("q1") is False

    refusal = acl_refusal_answer(ctx, "Show billing rates")
    assert "Clinician" in refusal
    assert "clinical_notes" in refusal
    assert "Show billing rates" not in refusal

    meta = acl_stage_metadata("level2_hybrid", ctx)
    assert meta == {
        "acl_persona": "clinician",
        "acl_label": "Clinician",
        "acl_groups": ["clinical_notes", "public_kb"],
        "acl_restricted": True,
        "acl_enforcement": "bigquery_parameterized_rls",
        "acl_supports_chunk_rls": True,
    }

    meta_unrestricted = acl_stage_metadata("rag_engine", None)
    assert meta_unrestricted["acl_restricted"] is False
    assert meta_unrestricted["acl_supports_chunk_rls"] is False
    assert meta_unrestricted["acl_enforcement"] == "corpus_boundary_only"

    # Honest capability matrix: rag_engine is corpus_boundary_only; custom capability maps supported
    assert ARCHITECTURE_ACL_CAPABILITIES["rag_engine"].supports_chunk_acl is False
    custom_caps = {
        "custom_store": ArchitectureAclCapability(
            level_id="custom_store",
            supports_chunk_acl=True,
            enforcement_mode="custom_filter",
            mechanism_label="Custom filter",
            summary="Filters chunks.",
            honest_note="Enforced pre-synthesis.",
        )
    }
    assert acl_stage_metadata("custom_store", ctx, capabilities=custom_caps)["acl_enforcement"] == "custom_filter"

    # Error class hierarchy sanity check
    err = AclEnforcementUnsupportedError("RagCorpus lacks chunk ACLs")
    assert isinstance(err, RuntimeError)
