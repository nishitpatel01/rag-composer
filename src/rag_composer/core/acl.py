"""Pure identity-aware document ACL & row-level security domain primitives.

Design invariants:
- Pure Python stdlib only — zero I/O, zero clocks, zero network calls.
- Fail-closed authorization: unknown persona IDs or unknown groups raise ``AclValidationError``;
  caller identity ceiling strictly narrows (``ceiling_groups & persona.groups``) so callers can
  never escalate privileges.
- Domain-agnostic: callers supply their own enterprise ``allowed_groups``, ``personas``, and
  optional ``doc_classifier`` via ``AclPolicy`` — zero hardcoded domain filenames or persona names.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Iterable, Mapping

from .models import _SerializableMixin

ALL_ACCESS_PERSONA_ID = "all_access"
ACL_RECORDING_MARKER = "__acl_"


class AclValidationError(ValueError):
    """Raised when an access persona, policy, or ACL group list fails strict allow-list validation."""


class AclEnforcementUnsupportedError(RuntimeError):
    """Raised fail-closed when a store cannot enforce per-document chunk ACLs (e.g. shared RagCorpus)."""


@dataclass(frozen=True)
class AclPersona(_SerializableMixin):
    """Named enterprise access persona used to narrow caller group membership."""

    persona_id: str
    label: str
    groups: tuple[str, ...]
    short_label: str = ""
    description: str = ""
    blocked_summary: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.persona_id, str) or not self.persona_id.strip():
            raise AclValidationError("persona_id must be a non-empty string")
        if not isinstance(self.label, str) or not self.label.strip():
            raise AclValidationError("label must be a non-empty string")
        if not isinstance(self.groups, tuple) or not self.groups:
            raise AclValidationError(f"persona {self.persona_id!r} must declare a non-empty tuple of groups")
        seen: set[str] = set()
        for group in self.groups:
            if not isinstance(group, str) or not group.strip():
                raise AclValidationError(
                    f"persona {self.persona_id!r} contains an invalid group entry: {group!r}"
                )
            if group != group.strip():
                raise AclValidationError(
                    f"persona {self.persona_id!r} group {group!r} must not have leading/trailing whitespace"
                )
            if group in seen:
                raise AclValidationError(f"persona {self.persona_id!r} contains duplicate group {group!r}")
            seen.add(group)


@dataclass(frozen=True)
class CallerAccessContext(_SerializableMixin):
    """Resolved, fail-closed access context attached to a query or document view request."""

    persona_id: str
    label: str
    effective_groups: tuple[str, ...]
    caller_ceiling_groups: tuple[str, ...]
    is_restricted: bool

    def __post_init__(self) -> None:
        if not isinstance(self.persona_id, str) or not self.persona_id.strip():
            raise AclValidationError("persona_id must be a non-empty string")
        if not isinstance(self.label, str) or not self.label.strip():
            raise AclValidationError("label must be a non-empty string")
        if not isinstance(self.effective_groups, tuple) or not self.effective_groups:
            raise AclValidationError("effective_groups must be a non-empty tuple of group names")
        if not isinstance(self.caller_ceiling_groups, tuple) or not self.caller_ceiling_groups:
            raise AclValidationError("caller_ceiling_groups must be a non-empty tuple of group names")
        for field_name, items in (
            ("effective_groups", self.effective_groups),
            ("caller_ceiling_groups", self.caller_ceiling_groups),
        ):
            if any(not isinstance(g, str) or not g.strip() for g in items):
                raise AclValidationError(f"{field_name} must contain only non-empty strings")
        if not set(self.effective_groups).issubset(set(self.caller_ceiling_groups)):
            raise AclValidationError("effective_groups cannot exceed caller_ceiling_groups")
        if not isinstance(self.is_restricted, bool):
            raise TypeError("is_restricted must be a boolean")


@dataclass(frozen=True)
class ArchitectureAclCapability(_SerializableMixin):
    """Honest per-architecture ACL enforcement declaration (never fake unsupported features)."""

    level_id: str
    supports_chunk_acl: bool
    enforcement_mode: str
    mechanism_label: str
    summary: str
    honest_note: str


ARCHITECTURE_ACL_CAPABILITIES: dict[str, ArchitectureAclCapability] = {
    "managed_vertex": ArchitectureAclCapability(
        level_id="managed_vertex",
        supports_chunk_acl=True,
        enforcement_mode="vais_filter_expression",
        mechanism_label="Vertex AI Search filter expression",
        summary=(
            "Filters documents via Discovery Engine structData allowed_groups: ANY(...) "
            "(enterprise IdP aclConfig supported)."
        ),
        honest_note="Corpus imports with structured allowed_groups metadata enforce pre-synthesis filtering at search time.",
    ),
    "rag_engine": ArchitectureAclCapability(
        level_id="rag_engine",
        supports_chunk_acl=False,
        enforcement_mode="corpus_boundary_only",
        mechanism_label="RagCorpus IAM boundary only",
        summary="Vertex AI RAG Engine enforces IAM per RagCorpus, not per-document chunk ACLs inside a shared corpus.",
        honest_note=(
            "Restricted personas fail closed on a shared RagCorpus; isolate sensitive groups into dedicated "
            "corpora or use BigQuery / PostgreSQL / VAIS / Vector Search 2.0."
        ),
    ),
    "level1_naive": ArchitectureAclCapability(
        level_id="level1_naive",
        supports_chunk_acl=True,
        enforcement_mode="bigquery_parameterized_rls",
        mechanism_label="BigQuery parameterized RLS (@caller_groups)",
        summary=(
            "Pre-filters chunks inside VECTOR_SEARCH via UNNEST(allowed_groups) IN UNNEST(@caller_groups) "
            "+ optional ROW ACCESS POLICY."
        ),
        honest_note="Unauthorized rows never leave BigQuery and never enter the synthesis prompt.",
    ),
    "level2_hybrid": ArchitectureAclCapability(
        level_id="level2_hybrid",
        supports_chunk_acl=True,
        enforcement_mode="bigquery_parameterized_rls",
        mechanism_label="BigQuery parameterized RLS (@caller_groups)",
        summary="Pre-filters both VECTOR_SEARCH and SEARCH() RRF legs inside BigQuery via @caller_groups before reranking.",
        honest_note="Unauthorized chunks are excluded before RRF fusion, reranking, and synthesis.",
    ),
    "cloudsql_pgvector": ArchitectureAclCapability(
        level_id="cloudsql_pgvector",
        supports_chunk_acl=True,
        enforcement_mode="postgres_rls_policy",
        mechanism_label="PostgreSQL Row-Level Security + GIN",
        summary=(
            "Enforces PostgreSQL CREATE POLICY (allowed_groups && current_setting('app.caller_groups')::text[]) "
            "and parameterized %(caller_groups)s on pgvector HNSW + FTS legs."
        ),
        honest_note="Database-layer RLS enforces row visibility on Cloud SQL PostgreSQL before HNSW/RRF fusion.",
    ),
    "alloydb_scann": ArchitectureAclCapability(
        level_id="alloydb_scann",
        supports_chunk_acl=True,
        enforcement_mode="postgres_rls_policy",
        mechanism_label="PostgreSQL Row-Level Security + GIN",
        summary=(
            "Enforces PostgreSQL CREATE POLICY (allowed_groups && current_setting('app.caller_groups')::text[]) "
            "and parameterized %(caller_groups)s on ScaNN + FTS legs."
        ),
        honest_note="Database-layer RLS enforces row visibility even against direct SQL connections.",
    ),
    "vertex_vector_v2": ArchitectureAclCapability(
        level_id="vertex_vector_v2",
        supports_chunk_acl=True,
        enforcement_mode="vvs2_filter_fields",
        mechanism_label="Vector Search 2.0 filterFields ($in)",
        summary="Applies pre-filtered {'allowed_groups': {'$in': [...]}} on both dense ScaNN and sparse RRF legs.",
        honest_note="Indexed filterFields prune unauthorized DataObjects before RRF scoring.",
    ),
    "level3_multimodal": ArchitectureAclCapability(
        level_id="level3_multimodal",
        supports_chunk_acl=True,
        enforcement_mode="bigquery_parameterized_rls",
        mechanism_label="BigQuery parameterized RLS (@caller_groups)",
        summary="Pre-filters multimodal tables, diagrams, and lineage chunks inside BigQuery VECTOR_SEARCH + SEARCH() via @caller_groups.",
        honest_note="Unauthorized tables and visual diagrams are excluded before rerank and synthesis.",
    ),
    "bigquery_graphrag": ArchitectureAclCapability(
        level_id="bigquery_graphrag",
        supports_chunk_acl=True,
        enforcement_mode="bigquery_parameterized_rls",
        mechanism_label="BigQuery RLS + GQL graph-hop pre-filter",
        summary=(
            "Pre-filters multimodal retrieval and BigQuery Property Graph ISO GQL GRAPH_TABLE hops via "
            "@caller_groups so restricted linked nodes never surface."
        ),
        honest_note="Both hybrid seed chunks and GQL-traversed linked chunks enforce UNNEST(allowed_groups) IN UNNEST(@caller_groups).",
    ),
    "level4_agentic": ArchitectureAclCapability(
        level_id="level4_agentic",
        supports_chunk_acl=True,
        enforcement_mode="bigquery_parameterized_rls",
        mechanism_label="ADK closure-pinned BigQuery RLS",
        summary="Closure-pins @caller_groups inside retrieval and graph-lookup tools so prompt-injected documents cannot widen access.",
        honest_note="Tool arguments cannot override caller_groups; every tool query inherits the caller's effective groups.",
    ),
}


@dataclass(frozen=True)
class AclPolicy:
    """Reusable, narrowing-only enterprise ACL policy with fail-closed group and persona validation."""

    allowed_groups: frozenset[str]
    personas: Mapping[str, AclPersona]
    doc_classifier: Callable[[str], tuple[str, ...]] | None = None
    default_persona_id: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.allowed_groups, (str, bytes)) or not isinstance(self.allowed_groups, Iterable):
            raise AclValidationError("allowed_groups must be a non-empty frozenset of group strings")
        normalized_groups: set[str] = set()
        for group in self.allowed_groups:
            if not isinstance(group, str) or not group.strip() or group != group.strip():
                raise AclValidationError(f"Invalid ACL group identifier: {group!r}")
            normalized_groups.add(group)
        if not normalized_groups:
            raise AclValidationError("allowed_groups must be non-empty")
        frozen_groups = frozenset(normalized_groups)
        object.__setattr__(self, "allowed_groups", frozen_groups)

        if not isinstance(self.personas, Mapping) or not self.personas:
            raise AclValidationError("personas must be a non-empty Mapping[str, AclPersona]")
        copied_personas: dict[str, AclPersona] = {}
        for pid, persona in self.personas.items():
            if not isinstance(pid, str) or not isinstance(persona, AclPersona):
                raise AclValidationError("personas entries must map string persona_id to AclPersona")
            if pid != persona.persona_id:
                raise AclValidationError(
                    f"personas key {pid!r} does not match AclPersona.persona_id {persona.persona_id!r}"
                )
            unknown = [g for g in persona.groups if g not in frozen_groups]
            if unknown:
                raise AclValidationError(
                    f"persona {pid!r} references groups not in allowed_groups: {unknown!r}"
                )
            copied_personas[pid] = persona
        object.__setattr__(self, "personas", MappingProxyType(copied_personas))

        if self.doc_classifier is not None and not callable(self.doc_classifier):
            raise TypeError("doc_classifier must be callable or None")
        if self.default_persona_id is not None:
            if not isinstance(self.default_persona_id, str) or self.default_persona_id not in copied_personas:
                raise AclValidationError(
                    f"default_persona_id {self.default_persona_id!r} must be a key in personas"
                )

    @classmethod
    def from_personas(
        cls,
        allowed_groups: Iterable[str],
        personas: Iterable[AclPersona],
        *,
        doc_classifier: Callable[[str], tuple[str, ...]] | None = None,
        default_persona_id: str | None = None,
    ) -> AclPolicy:
        """Convenience constructor accepting an iterable of ``AclPersona`` objects."""
        persona_map: dict[str, AclPersona] = {}
        for persona in personas:
            if not isinstance(persona, AclPersona):
                raise AclValidationError(f"Expected AclPersona, got {type(persona).__name__}")
            if persona.persona_id in persona_map:
                raise AclValidationError(f"Duplicate persona_id {persona.persona_id!r}")
            persona_map[persona.persona_id] = persona
        return cls(
            allowed_groups=frozenset(allowed_groups),
            personas=persona_map,
            doc_classifier=doc_classifier,
            default_persona_id=default_persona_id,
        )

    def _normalize_groups(self, groups: Iterable[str]) -> tuple[str, ...]:
        if isinstance(groups, (str, bytes)) or not isinstance(groups, Iterable):
            raise AclValidationError("ACL groups must be an iterable of group name strings")
        seen: set[str] = set()
        for raw in groups:
            if not isinstance(raw, str) or raw not in self.allowed_groups:
                raise AclValidationError(
                    f"Unknown ACL group {raw!r}; allowed: {sorted(self.allowed_groups)}"
                )
            seen.add(raw)
        if not seen:
            raise AclValidationError("ACL group set must be non-empty")
        return tuple(sorted(seen))

    def list_personas(self) -> tuple[AclPersona, ...]:
        """Return configured personas in registration order."""
        return tuple(self.personas.values())

    def resolve(
        self,
        requested_persona: str | None = None,
        *,
        ceiling_groups: Iterable[str] | None = None,
    ) -> CallerAccessContext:
        """Resolve and strictly narrow caller access (``ceiling_groups & persona.groups``; fail-closed)."""
        ceiling = (
            tuple(sorted(self.allowed_groups))
            if ceiling_groups is None
            else self._normalize_groups(ceiling_groups)
        )
        default_pid = self.default_persona_id or (
            ALL_ACCESS_PERSONA_ID if ALL_ACCESS_PERSONA_ID in self.personas else None
        )
        if requested_persona is None:
            if default_pid is None:
                raise AclValidationError(
                    "No default persona configured on AclPolicy; provide an explicit persona_id"
                )
            persona = self.personas[default_pid]
        else:
            if not isinstance(requested_persona, str) or not requested_persona.strip():
                raise AclValidationError("requested_persona must be a non-empty persona id or None")
            pid = requested_persona.strip()
            if pid not in self.personas:
                raise AclValidationError(
                    f"Unknown access_persona {pid!r}; allowed: {list(self.personas.keys())}"
                )
            persona = self.personas[pid]

        persona_group_set = frozenset(persona.groups)
        effective = tuple(g for g in ceiling if g in persona_group_set)
        if not effective:
            raise AclValidationError(
                f"Requested persona {persona.persona_id!r} has zero group overlap with caller ceiling {list(ceiling)}"
            )
        is_restricted = (
            frozenset(effective) != self.allowed_groups
            or (default_pid is not None and persona.persona_id != default_pid)
        )
        return CallerAccessContext(
            persona_id=persona.persona_id,
            label=persona.label,
            effective_groups=effective,
            caller_ceiling_groups=ceiling,
            is_restricted=is_restricted,
        )

    resolve_caller_access = resolve

    def classify_doc(self, doc_name: str) -> tuple[str, ...]:
        """Return validated ``allowed_groups`` for ``doc_name`` using the configured ``doc_classifier``."""
        if self.doc_classifier is None:
            raise AclValidationError("AclPolicy has no doc_classifier configured")
        if not isinstance(doc_name, str):
            raise TypeError("doc_name must be a string")
        raw_groups = self.doc_classifier(doc_name)
        return self._normalize_groups(raw_groups)

    def is_doc_authorized(
        self,
        doc_name: str,
        access: CallerAccessContext | None,
        *,
        doc_groups: Iterable[str] | None = None,
    ) -> bool:
        """True when ``access`` is unrestricted or intersects the document's allowed groups (fail-closed)."""
        if access is not None:
            self._normalize_groups(access.effective_groups)
        if access is None or not access.is_restricted:
            if doc_groups is not None:
                self._normalize_groups(doc_groups)
            return True
        resolved_doc_groups = (
            self._normalize_groups(doc_groups) if doc_groups is not None else self.classify_doc(doc_name)
        )
        return bool(frozenset(resolved_doc_groups) & frozenset(access.effective_groups))

    def corpus_summary(self, doc_names: Iterable[str]) -> dict[str, Any]:
        """Summarize document visibility across all configured groups and personas."""
        names = list(doc_names)
        by_group: dict[str, int] = {g: 0 for g in sorted(self.allowed_groups)}
        for name in names:
            for g in self.classify_doc(name):
                by_group[g] += 1
        by_persona: dict[str, int] = {}
        for persona in self.personas.values():
            ctx = self.resolve(persona.persona_id)
            by_persona[persona.persona_id] = sum(1 for name in names if self.is_doc_authorized(name, ctx))
        return {
            "total_docs": len(names),
            "authorized_by_group": by_group,
            "authorized_by_persona": by_persona,
        }


def acl_recording_question_id(question_id: str, access: CallerAccessContext | None) -> str:
    """Map ``(question_id, access)`` to a recording stem (unchanged for unrestricted runs)."""
    if access is None or not access.is_restricted:
        return question_id
    return f"{question_id}{ACL_RECORDING_MARKER}{access.persona_id}"


def is_acl_recording_question_id(question_id: str) -> bool:
    """True when a recording ``question_id`` encodes a restricted ACL persona run."""
    return isinstance(question_id, str) and ACL_RECORDING_MARKER in question_id


def acl_refusal_answer(access: CallerAccessContext, query: str = "") -> str:
    """Deterministic zero-leak refusal emitted when row-level security filters out all candidate rows."""
    _ = query
    groups_str = ", ".join(access.effective_groups)
    return (
        f"Access restricted under row-level security ({access.label}; authorized groups: {groups_str}). "
        "Zero authorized document chunks matched this request after database/index ACL filtering, "
        "so no restricted content was passed to synthesis."
    )


def acl_stage_metadata(
    level_id: str,
    access: CallerAccessContext | None,
    *,
    capabilities: Mapping[str, ArchitectureAclCapability] | None = None,
) -> dict[str, Any]:
    """Structured ACL telemetry merged into retrieve/stage payloads (honest labels, zero secrets)."""
    cap_map = ARCHITECTURE_ACL_CAPABILITIES if capabilities is None else capabilities
    cap = cap_map.get(level_id)
    if access is None:
        return {
            "acl_persona": ALL_ACCESS_PERSONA_ID,
            "acl_label": "Unrestricted",
            "acl_groups": [],
            "acl_restricted": False,
            "acl_enforcement": cap.enforcement_mode if cap else "none",
            "acl_supports_chunk_rls": cap.supports_chunk_acl if cap else False,
        }
    return {
        "acl_persona": access.persona_id,
        "acl_label": access.label,
        "acl_groups": list(access.effective_groups),
        "acl_restricted": access.is_restricted,
        "acl_enforcement": cap.enforcement_mode if cap else "none",
        "acl_supports_chunk_rls": cap.supports_chunk_acl if cap else False,
    }


__all__ = [
    "ACL_RECORDING_MARKER",
    "ALL_ACCESS_PERSONA_ID",
    "ARCHITECTURE_ACL_CAPABILITIES",
    "AclEnforcementUnsupportedError",
    "AclPersona",
    "AclPolicy",
    "AclValidationError",
    "ArchitectureAclCapability",
    "CallerAccessContext",
    "acl_recording_question_id",
    "acl_refusal_answer",
    "acl_stage_metadata",
    "is_acl_recording_question_id",
]
