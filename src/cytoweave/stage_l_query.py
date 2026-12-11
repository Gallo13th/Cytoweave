"""Stage L-5 context query and Stage H/I/K pure-data seam.

Design authority: ``docs/design/stage-l-pathway-catalog-and-cell-superclasses.md``
§3 (evidence grades, conflicts and missing items), §5 (``CellContextSpec`` and
superclass semantics), §6 (query response, readiness defaults and the Stage
H/I/K seam) and §9 (risk and stop conditions).

Stage L exposes a **query skeleton**, never an executable model.  This module
combines the validated Stage L-3 context (:mod:`cytoweave.stage_l_context`) with
the read-only Stage L-2 structure catalog (:mod:`cytoweave.stage_l_catalog`) and
returns frozen, content-addressed data objects:

``resolve_context`` / ``resolve_context_batch``
    Validate one context against the context registry *and* the catalog species
    scope, then return the Stage L-3 :class:`ContextResolution`.  Only NCBI
    Taxonomy 9606 (*Homo sapiens*) and 4932 (*Saccharomyces cerevisiae*) are
    admitted; mixed-species batches are refused as ``CROSS_SPECIES_CONTEXT``.
``query_candidates(context, catalog, filters)``
    Return a :class:`CandidateSet` with the structural candidates, evidence
    grades (E0–E2), missing items, conflicts, the ``matched_via_superclass``
    retrieval flag and the context refusal reasons.  A ``catalog_only`` evidence
    scope never admits SGD evidence; a refused context returns an empty
    candidate set with the machine-readable refusal codes; the human
    schema-only context returns status/missing only and no fabricated
    candidates (design §5).
``explain_candidate(id)``
    Return a :class:`CandidateExplanation` built from the *exact* catalog rows
    stored on the candidate: stable source identifiers, hierarchy, mapping
    method, grade, missing items, conflicts, license and source records.  No
    evidence row is invented; refused/unmapped evidence keeps its status.
``StructuralCandidate`` / ``OverlaySkeleton`` / ``AdmissionProposal``
    The Stage H/I/K seam is pure data.  A Reactome structure can be exported
    only as an unexecuted ``StructuralCandidate``; the Stage H overlay skeleton
    explicitly lists missing ``direction``/``parameters``/``context``; the
    Stage I admission proposal is always ``NO_GO`` (an upstream G4 ``GO`` claim
    is neither asserted nor accepted by Stage L) and the Stage K seam never
    treats a phenotype observation as a relative phosphorylation measurement.
``audit_pure_data`` / ``refuse_numeric_entry``
    Re-check the closed readiness flags and raise *before* touching a supplied
    numeric entry point, so no Stage L object can reach compile/simulate/fit/
    identify/candidate scoring.

Every response carries the design §6 readiness record: only
``catalog_query_ready`` may be true (and only for a successful catalog query);
``overlay_ready``, ``g4_ready``, ``fit_ready``, ``identify_ready`` and
``execute_ready`` are permanently false.  ``executable``,
``evidence_admitted`` and ``numeric_entry_allowed`` are always false and the
responses are structure-only.

Offline only: this module performs no network access, opens no database for
writing and reads only the committed synthetic fixtures by default.  The
optional ``evidence_index`` argument adapts a Stage L-4 normalized evidence
index (a mapping ``pathway_id -> evidence records``, or an object exposing
``by_pathway``/``pathway_evidence``) without importing the concurrent module.

Run from the repository root (offline only)::

    PYTHONPATH=src python3 -m cytoweave.stage_l_query check --offline --fixture
    PYTHONPATH=src python3 -m cytoweave.stage_l_query candidates --taxon-id 4932
    PYTHONPATH=src python3 -m cytoweave.stage_l_query explain --pathway-id R-SYN-2002
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any

from .errors import ContractError, contract_fail
from .specs import FrozenSpec, stable_digest
from . import stage_l_catalog as _catalog
from . import stage_l_context as _context
from .stage_l_catalog import Catalog, CatalogError
from .stage_l_context import CellContextSpec, ContextResolution, OntologyRegistry


# ---------------------------------------------------------------------------
# Schema identity, fixed vocabulary and readiness defaults

#: Candidate-set response schema tag.
CANDIDATE_SET_SCHEMA = "cytoweave.stage_l.candidate_set/v1"

#: Candidate explanation schema tag.
EXPLANATION_SCHEMA = "cytoweave.stage_l.candidate_explanation/v1"

#: Stage H seam: unexecuted structural candidate schema tag.
STRUCTURAL_CANDIDATE_SCHEMA = "cytoweave.stage_l.structural_candidate/v1"

#: Stage H seam: overlay skeleton schema tag.
OVERLAY_SKELETON_SCHEMA = "cytoweave.stage_l.overlay_skeleton/v1"

#: Stage I seam: admission proposal schema tag.
ADMISSION_PROPOSAL_SCHEMA = "cytoweave.stage_l.admission_proposal/v1"

#: Pure-data audit schema tag.
PURE_DATA_AUDIT_SCHEMA = "cytoweave.stage_l.pure_data_audit/v1"

#: Offline query fixture schema tag.
QUERY_FIXTURE_SCHEMA = "cytoweave.stage_l.query_fixture/v1"

#: Offline query fixture check-report schema tag.
QUERY_FIXTURE_CHECK_SCHEMA = "cytoweave.stage_l.query_fixture_check/v1"

#: Query fixture identity/version (self-authored synthetic derived expectations).
FIXTURE_ID = "stage_l_query_synthetic"
FIXTURE_VERSION = "1.0.0"
CREATED_AT = "2026-12-11"
FIXTURE_LICENSE_ID = "CC0-1.0"

#: Design §6 readiness record for a *successful catalog query*.  Every numeric
#: overlay/G4/fit/identify/execute gate is permanently closed in Stage L.
READINESS: dict[str, bool] = {
    "catalog_query_ready": True,
    "overlay_ready": False,
    "g4_ready": False,
    "fit_ready": False,
    "identify_ready": False,
    "execute_ready": False,
}

#: The context registry keeps ``catalog_query_ready`` closed too; a candidate
#: set that did not execute a catalog query uses this record.
CLOSED_READINESS: dict[str, bool] = {key: False for key in _context.READINESS_KEYS}

#: Structure-only response flags.  Stage L never admits evidence and never
#: opens a numeric entry point (design §6/§9).
STRUCTURE_ONLY_FLAGS: dict[str, bool] = {
    "structure_only": True,
    "executable": False,
    "evidence_admitted": False,
    "numeric_entry_allowed": False,
}

#: Evidence grade order (design §3).  E0 is the floor; nothing may claim E3/G4.
EVIDENCE_GRADES: tuple[str, ...] = ("E0", "E1", "E2")
EVIDENCE_GRADE_RANK: Mapping[str, int] = {grade: rank for rank, grade in enumerate(EVIDENCE_GRADES)}

#: Evidence->pathway statuses admitted by the catalog (design §3/§4).
EVIDENCE_PATHWAY_STATUSES: tuple[str, ...] = ("accepted", "rejected", "conflicted")

#: Evidence scopes (design §5): ``catalog_only`` never admits SGD evidence.
EVIDENCE_CATALOG_ONLY = _context.EVIDENCE_CATALOG_ONLY
EVIDENCE_SGD = _context.EVIDENCE_SGD
EVIDENCE_SCOPES: tuple[str, ...] = _context.EVIDENCE_SCOPES

#: Stage H overlay fields that are always missing from a Stage L structure
#: (canonical sorted order; every one is required by :class:`OverlaySkeleton`).
OVERLAY_MISSING: tuple[str, ...] = ("context", "direction", "parameters")

#: Stage I admission decisions; only ``NO_GO`` is constructible from Stage L.
ADMISSION_DECISION_GO = "GO"
ADMISSION_DECISION_NO_GO = "NO_GO"
ADMISSION_DECISIONS: tuple[str, ...] = (ADMISSION_DECISION_GO, ADMISSION_DECISION_NO_GO)
ADMISSION_G4_NOT_PERFORMED = "not_performed"

#: Candidate filters accepted by ``query_candidates``.
FILTER_KEYS: frozenset[str] = frozenset({"search", "pathway_ids", "top_level_only", "limit"})

#: Default evidence-index provenance labels.
EVIDENCE_INDEX_CATALOG = "catalog_tables"
EVIDENCE_INDEX_SUPPLIED = "supplied"

#: Context-missing reason reported for the human schema-only skeleton.
MISSING_SPECIFIC_CL = "specific_cl_cell_class_required"
#: Missing reason for a catalog-only evidence scope (no SGD evidence admitted).
MISSING_EVIDENCE_SCOPE = "evidence_scope_catalog_only"
#: Missing reasons for structural gaps and the human schema (design §3/§7).
MISSING_SGD_EVIDENCE = "sgd_evidence_not_admitted"
MISSING_EVENT_STRUCTURE = "reactome_event_structure_unverified"
MISSING_ENTITY_STRUCTURE = "reactome_entity_structure_unverified"
MISSING_HUMAN_EVIDENCE = "human_evidence_missing"
MISSING_HUMAN_BULK_EVIDENCE = "human_bulk_evidence_not_admitted"
MISSING_SUPPLIED_INDEX = "supplied_evidence_index_missing_pathway"

#: Admission blockers: Stage L can never clear them.
ADMISSION_BLOCKERS: tuple[str, ...] = (
    "overlay_incomplete",
    "g4_not_performed",
    "evidence_not_admitted",
    "numeric_entry_closed",
)

#: Overlay blockers reported by the Stage H skeleton (canonical sorted order).
OVERLAY_BLOCKERS: tuple[str, ...] = (
    "context_missing",
    "direction_missing",
    "g4_not_performed",
    "overlay_not_authored",
    "parameters_missing",
)

#: Exit codes mirroring the Stage L-1/L-2 convention.
EXIT_OK = 0
EXIT_MISMATCH = 1
EXIT_REFUSED = 2

#: Repository root and committed Stage L fixtures.
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "stage_l_query"
DEFAULT_CATALOG_DB = _catalog.DEFAULT_FIXTURE_DIR / _catalog.FIXTURE_DATABASE_NAME
DEFAULT_CATALOG_MANIFEST = _catalog.DEFAULT_FIXTURE_DIR / "catalog.manifest.json"
DEFAULT_ONTOLOGY_DIR = _context.default_fixture_dir()

#: Committed query fixture members.
FIXTURE_README_FILE = "README.md"
FIXTURE_EXPECTATIONS_FILE = "query_expectations.json"
FIXTURE_FILES: tuple[str, ...] = (FIXTURE_README_FILE, FIXTURE_EXPECTATIONS_FILE)

#: Ancestor record keys.
_ANCESTOR_KEYS = frozenset({"pathway_id", "name"})
#: Catalog-record keys.
_SOURCE_KEYS = frozenset(
    {
        "catalog_format",
        "catalog_release",
        "catalog_schema_version",
        "catalog_content_digest",
        "catalog_database_filename",
        "evidence_index",
    }
)


def _wrong(code: str, path: str, expected: Any, actual: Any, *, remedy: str = "") -> None:
    contract_fail(
        code,
        path,
        expected,
        actual,
        stage="schema",
        object_ref=("stage_l_query",),
        remedy=remedy,
    )


class StageLQueryError(Exception):
    """Machine-readable Stage L-5 query-layer failure (catalog/query state)."""

    def __init__(self, code: str, message: str, *, exit_code: int = EXIT_REFUSED) -> None:
        self.code = code
        self.message = message
        self.exit_code = exit_code
        super().__init__(f"{code}: {message}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": False,
            "schema": CANDIDATE_SET_SCHEMA,
            "code": self.code,
            "message": self.message,
            "network_used": False,
            "executable": False,
            "evidence_admitted": False,
            "numeric_entry_allowed": False,
        }


class StageLExecutabilityError(RuntimeError):
    """Raised when a caller tries to reach a numeric entry through Stage L."""


# ---------------------------------------------------------------------------
# Strict-schema helpers


def _text(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        _wrong("E-SCHEMA-001", path, "a non-empty UTF-8 string", repr(value))
    if "\x00" in value:
        _wrong("E-SCHEMA-001", path, "a string without NUL bytes", "a NUL byte")
    return value


def _optional_text(value: Any, path: str) -> str | None:
    if value is None or value == "":
        return None
    return _text(value, path)


def _boolean(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        _wrong("E-SCHEMA-001", path, "a boolean", type(value).__name__)
    return value


def _integer(value: Any, path: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _wrong("E-SCHEMA-001", path, "an integer", type(value).__name__)
    number = int(value)
    if number < minimum:
        _wrong("E-SCHEMA-001", path, f"an integer >= {minimum}", number)
    return number


def _taxon_id(value: Any, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _wrong("E-SCHEMA-001", path, "a NCBI Taxonomy integer", type(value).__name__)
    number = int(value)
    if number not in _catalog.ALLOWED_TAXA:
        _wrong(
            "E-SCHEMA-001",
            path,
            f"one of the Stage L species {list(_catalog.ALLOWED_TAXA)}",
            number,
            remedy="Stage L admits only Homo sapiens (9606) and budding yeast (4932).",
        )
    return number


def _enum(value: Any, path: str, allowed: Sequence[str]) -> str:
    text = _text(value, path)
    if text not in allowed:
        _wrong("E-SCHEMA-001", path, f"one of {list(allowed)}", text)
    return text


def _mapping(value: Any, path: str, keys: frozenset[str] | None = None) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _wrong("E-SCHEMA-001", path, "an object", type(value).__name__)
    if keys is not None and set(value) != keys:
        _wrong("E-SCHEMA-001", path, f"exactly the keys {sorted(keys)}", sorted(value))
    return value


def _sequence(value: Any, path: str) -> tuple[Any, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        _wrong("E-SCHEMA-001", path, "an array", type(value).__name__)
    return tuple(value)


def _text_tuple(value: Any, path: str) -> tuple[str, ...]:
    items = tuple(_text(item, path) for item in _sequence(value, path))
    if tuple(sorted(set(items))) != items:
        _wrong("E-SCHEMA-001", path, "canonically sorted unique strings", list(items))
    return items


def _sha256_text(value: Any, path: str) -> str:
    text = _text(value, path)
    if len(text) != 64 or any(character not in "0123456789abcdef" for character in text):
        _wrong("E-SCHEMA-001", path, "a lowercase hex SHA-256 digest", text)
    return text


def _plain(value: Any) -> Any:
    """Recursively convert frozen containers into JSON-safe plain values."""

    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def _closed_readiness() -> dict[str, bool]:
    return {key: False for key in _context.READINESS_KEYS}


def _query_readiness() -> dict[str, bool]:
    return dict(READINESS)


def _validate_readiness(readiness: Any, path: str, *, catalog_query_ready: bool) -> Mapping[str, bool]:
    payload = _mapping(readiness, path)
    if set(payload) != set(_context.READINESS_KEYS):
        _wrong(
            "E-SCHEMA-001",
            path,
            f"exactly the keys {list(_context.READINESS_KEYS)}",
            sorted(payload),
        )
    for key in _context.READINESS_KEYS:
        if not isinstance(payload[key], bool):
            _wrong("E-SCHEMA-001", path + "/" + key, "a boolean", type(payload[key]).__name__)
    for key in _context.READINESS_KEYS:
        if key == "catalog_query_ready":
            if payload[key] is not catalog_query_ready:
                _wrong(
                    "E-REF-001",
                    path + "/catalog_query_ready",
                    catalog_query_ready,
                    payload[key],
                )
        elif payload[key] is not False:
            _wrong(
                "E-CLAIM-001",
                path + "/" + key,
                "False (every Stage L numeric/evidence/execution gate is closed)",
                payload[key],
                remedy="Stage L only discovers and explains structure; it never opens a fit/identify/execute gate.",
            )
    return payload


def _validate_structure_only(obj: Any, path: str) -> None:
    if getattr(obj, "structure_only", None) is not True:
        _wrong("E-CLAIM-001", path + "/structure_only", True, getattr(obj, "structure_only", None))
    for name in ("executable", "evidence_admitted", "numeric_entry_allowed"):
        if getattr(obj, name, None) is not False:
            _wrong(
                "E-CLAIM-001",
                path + "/" + name,
                False,
                getattr(obj, name, None),
                remedy="Stage L data is never executable evidence and never opens numeric entry.",
            )


# ---------------------------------------------------------------------------
# Evidence references (exact catalog rows, never fabricated)


@dataclass(frozen=True)
class EvidenceRef(FrozenSpec):
    """One exact evidence row exactly as stored by the catalog (design §3/§4).

    ``status`` keeps the catalog vocabulary ``accepted``/``rejected``/
    ``conflicted``; a rejected or conflicted row is never promoted.  The Stage
    L-4 normalized index may be adapted into these references, but every field
    still originates from a source record.
    """

    evidence_id: str
    source: str
    accession: str | None
    grade: str
    citation: str | None
    conditions: str | None
    conflict_group: str | None
    method: str | None
    confidence: float | None
    status: str

    def __post_init__(self) -> None:
        evidence_id = _text(self.evidence_id, "/evidence_id")
        source = _text(self.source, "/source")
        accession = _optional_text(self.accession, "/accession")
        grade = _enum(self.grade, "/grade", EVIDENCE_GRADES)
        citation = _optional_text(self.citation, "/citation")
        conditions = _optional_text(self.conditions, "/conditions")
        conflict_group = _optional_text(self.conflict_group, "/conflict_group")
        method = _optional_text(self.method, "/method")
        confidence = self.confidence
        if confidence is not None:
            if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
                _wrong("E-SCHEMA-001", "/confidence", "a finite number or null", type(confidence).__name__)
            confidence = float(confidence)
            if confidence != confidence or confidence in (float("inf"), float("-inf")):
                _wrong("E-SCHEMA-001", "/confidence", "a finite number or null", confidence)
        status = _enum(self.status, "/status", EVIDENCE_PATHWAY_STATUSES)
        object.__setattr__(self, "evidence_id", evidence_id)
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "accession", accession)
        object.__setattr__(self, "grade", grade)
        object.__setattr__(self, "citation", citation)
        object.__setattr__(self, "conditions", conditions)
        object.__setattr__(self, "conflict_group", conflict_group)
        object.__setattr__(self, "method", method)
        object.__setattr__(self, "confidence", confidence)
        object.__setattr__(self, "status", status)
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "source": self.source,
            "accession": self.accession,
            "grade": self.grade,
            "citation": self.citation,
            "conditions": self.conditions,
            "conflict_group": self.conflict_group,
            "method": self.method,
            "confidence": self.confidence,
            "status": self.status,
        }


_EVIDENCE_KEYS = frozenset(
    {
        "evidence_id",
        "source",
        "accession",
        "grade",
        "citation",
        "conditions",
        "conflict_group",
        "method",
        "confidence",
        "status",
    }
)


_CATALOG_EVIDENCE_KEYS = frozenset(
    {
        "evidence_id",
        "source",
        "accession",
        "grade",
        "citation",
        "conditions_json",
        "conflict_group",
        "method",
        "confidence",
        "status",
    }
)


def _evidence_ref_from_row(row: Mapping[str, Any]) -> EvidenceRef:
    """Adapt one catalog ``evidence``/``evidence_pathway`` row verbatim."""

    payload = _mapping(row, "/evidence_row", keys=_CATALOG_EVIDENCE_KEYS)
    return EvidenceRef(
        evidence_id=payload["evidence_id"],
        source=payload["source"],
        accession=payload["accession"],
        grade=payload["grade"],
        citation=payload["citation"],
        conditions=payload["conditions_json"],
        conflict_group=payload["conflict_group"],
        method=payload["method"],
        confidence=payload["confidence"],
        status=payload["status"],
    )


def _evidence_ref_from_value(value: Any) -> EvidenceRef:
    """Adapt one Stage L-4 evidence-index record (mapping or attribute object)."""

    if isinstance(value, EvidenceRef):
        return value
    if isinstance(value, Mapping):
        payload = dict(value)
    else:
        payload = {
            name: getattr(value, name, None)
            for name in (
                "evidence_id",
                "source",
                "accession",
                "grade",
                "citation",
                "conditions",
                "conflict_group",
                "method",
                "confidence",
                "status",
            )
        }
    # The catalog stores the condition summary under ``conditions_json``; a
    # normalized L-4 index may expose either spelling.  Adapt it explicitly and
    # drop the alias so the strict record schema stays exact.
    if "conditions" not in payload and "conditions_json" in payload:
        payload["conditions"] = payload["conditions_json"]
    payload.pop("conditions_json", None)
    if set(payload) != set(_EVIDENCE_KEYS):
        _wrong(
            "E-SCHEMA-001",
            "/evidence_index",
            f"evidence records with exactly the keys {sorted(_EVIDENCE_KEYS)}",
            sorted(payload),
        )
    return EvidenceRef(
        evidence_id=payload["evidence_id"],
        source=payload["source"],
        accession=payload["accession"],
        grade=payload["grade"],
        citation=payload["citation"],
        conditions=payload["conditions"],
        conflict_group=payload["conflict_group"],
        method=payload["method"],
        confidence=payload["confidence"],
        status=payload["status"],
    )


def _evidence_records_by_pathway(records: Sequence[Any]) -> Mapping[str, list[EvidenceRef]]:
    """Adapt Stage L-4 ``EvidenceIndex.records`` (record -> pathway links).

    A Stage L-4 :class:`EvidenceRecord` carries ``conditions_json`` and a tuple
    of ``pathway_links`` with ``method``/``confidence``/``status``; each link
    becomes one per-pathway :class:`EvidenceRef`.  The concurrent module is
    duck-typed and never imported.
    """

    grouped: dict[str, list[EvidenceRef]] = {}
    for record in records:
        links = getattr(record, "pathway_links", None)
        if links is None or isinstance(links, (str, bytes)) or not isinstance(links, Sequence):
            _wrong(
                "E-SCHEMA-001",
                "/evidence_index/records",
                "evidence records with a pathway_links sequence",
                type(record).__name__,
            )
        for link in links:
            pathway_id = getattr(link, "pathway_st_id", None)
            if not isinstance(pathway_id, str) or not pathway_id.strip():
                _wrong(
                    "E-SCHEMA-001",
                    "/evidence_index/records/pathway_links",
                    "a stable pathway id on every link",
                    repr(pathway_id),
                )
            grouped.setdefault(pathway_id, []).append(
                EvidenceRef(
                    evidence_id=getattr(record, "evidence_id", None),
                    source=getattr(record, "source", None),
                    accession=getattr(record, "accession", None),
                    grade=getattr(record, "grade", None),
                    citation=getattr(record, "citation", None),
                    conditions=getattr(record, "conditions_json", None),
                    conflict_group=getattr(record, "conflict_group", None),
                    method=getattr(link, "method", None),
                    confidence=getattr(link, "confidence", None),
                    status=getattr(link, "status", None),
                )
            )
    return grouped


def _normalise_evidence_index(
    evidence_index: Any,
    pathway_ids: Sequence[str],
) -> tuple[Mapping[str, tuple[EvidenceRef, ...]], frozenset[str]]:
    """Adapt an optional Stage L-4 evidence index into per-pathway references.

    Accepted shapes (the concurrent Stage L-4 module is never imported here):

    * a mapping ``pathway_id -> sequence of evidence records``;
    * an object exposing a ``by_pathway`` mapping;
    * an object exposing ``pathway_evidence(pathway_id)``;
    * a Stage L-4 ``EvidenceIndex``-shaped object exposing ``records`` (each
      record carries ``pathway_links``).

    Missing pathways stay explicitly empty and are reported by the caller; no
    record is ever invented.  Returns ``(normalised, present_ids)`` where
    ``present_ids`` distinguishes an explicitly empty pathway entry from an
    absent one.
    """

    ordered = tuple(_text(item, "/pathway_ids") for item in pathway_ids)
    if isinstance(evidence_index, Mapping):
        raw: Mapping[str, Any] = evidence_index
    elif isinstance(getattr(evidence_index, "by_pathway", None), Mapping):
        raw = evidence_index.by_pathway
    elif callable(getattr(evidence_index, "pathway_evidence", None)):
        raw = {pathway_id: evidence_index.pathway_evidence(pathway_id) for pathway_id in ordered}
    elif isinstance(getattr(evidence_index, "records", None), Sequence):
        raw = _evidence_records_by_pathway(evidence_index.records)
    else:
        _wrong(
            "E-SCHEMA-001",
            "/evidence_index",
            "a mapping, an object with by_pathway/pathway_evidence/records",
            type(evidence_index).__name__,
        )
    normalised: dict[str, tuple[EvidenceRef, ...]] = {}
    for key in raw:
        if not isinstance(key, str):
            _wrong(
                "E-SCHEMA-001",
                "/evidence_index",
                "string pathway ids as keys",
                type(key).__name__,
            )
    for pathway_id in ordered:
        records = _sequence(raw.get(pathway_id, ()), "/evidence_index/" + pathway_id)
        refs = [_evidence_ref_from_value(record) for record in records]
        refs.sort(key=lambda ref: (ref.evidence_id, ref.status))
        normalised[pathway_id] = tuple(refs)
    present_ids = frozenset(str(key) for key in raw)
    return normalised, present_ids


# ---------------------------------------------------------------------------
# Candidate filters


@dataclass(frozen=True)
class CandidateFilters(FrozenSpec):
    """Validated, frozen structural-candidate filters (design §6)."""

    search: str | None = None
    pathway_ids: tuple[str, ...] | None = None
    top_level_only: bool = False
    limit: int | None = None

    def __post_init__(self) -> None:
        search = _optional_text(self.search, "/search")
        if search is not None:
            search = search.strip() or None
        pathway_ids = self.pathway_ids
        if pathway_ids is not None:
            if isinstance(pathway_ids, (str, bytes)) or not isinstance(pathway_ids, Sequence):
                _wrong("E-SCHEMA-001", "/pathway_ids", "an array of stable ids", type(pathway_ids).__name__)
            values = tuple(_text(item, "/pathway_ids") for item in pathway_ids)
            pathway_ids = tuple(sorted(set(values)))
        top_level_only = _boolean(self.top_level_only, "/top_level_only")
        limit = self.limit
        if limit is not None:
            limit = _integer(limit, "/limit")
        object.__setattr__(self, "search", search)
        object.__setattr__(self, "pathway_ids", pathway_ids)
        object.__setattr__(self, "top_level_only", top_level_only)
        object.__setattr__(self, "limit", limit)
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return {
            "search": self.search,
            "pathway_ids": None if self.pathway_ids is None else list(self.pathway_ids),
            "top_level_only": self.top_level_only,
            "limit": self.limit,
        }


def _coerce_filters(value: Any) -> CandidateFilters:
    if value is None:
        return CandidateFilters()
    if isinstance(value, CandidateFilters):
        return value
    if not isinstance(value, Mapping):
        _wrong(
            "E-SCHEMA-001",
            "/filters",
            "a CandidateFilters, a mapping of filters, or null",
            type(value).__name__,
        )
    payload = dict(value)
    unknown = sorted(set(payload) - FILTER_KEYS)
    if unknown:
        _wrong("E-SCHEMA-001", "/filters", f"only the keys {sorted(FILTER_KEYS)}", unknown)
    return CandidateFilters(**payload)


# ---------------------------------------------------------------------------
# Candidate and candidate-set response objects


@dataclass(frozen=True)
class Candidate(FrozenSpec):
    """One structural pathway candidate with its evidence summary (design §6).

    ``evidence`` contains only *accepted* evidence ids, ``conflicts`` only
    conflicted ids and ``evidence_rows`` every exact catalog row used to build
    the summary.  The three are cross-checked in ``__post_init__`` so a caller
    cannot inject an evidence id that has no row behind it.
    """

    pathway_id: str
    name: str
    taxon_id: int
    is_top_level: bool
    source_release: str
    ancestors: tuple[Mapping[str, Any], ...]
    child_ids: tuple[str, ...]
    evidence: tuple[str, ...]
    grade: str
    missing: tuple[str, ...]
    conflicts: tuple[str, ...]
    mapping_methods: tuple[str, ...]
    matched_via_superclass: bool
    evidence_rows: tuple[EvidenceRef, ...]

    def __post_init__(self) -> None:
        pathway_id = _text(self.pathway_id, "/pathway_id")
        name = _text(self.name, "/name")
        taxon_id = _taxon_id(self.taxon_id, "/taxon_id")
        is_top_level = _boolean(self.is_top_level, "/is_top_level")
        source_release = _text(self.source_release, "/source_release")
        ancestors: list[Mapping[str, Any]] = []
        for index, item in enumerate(_sequence(self.ancestors, "/ancestors")):
            ancestors.append(_mapping(item, f"/ancestors/{index}", keys=_ANCESTOR_KEYS))
        child_ids = _text_tuple(self.child_ids, "/child_ids")
        evidence = _text_tuple(self.evidence, "/evidence")
        grade = _enum(self.grade, "/grade", EVIDENCE_GRADES)
        missing = _text_tuple(self.missing, "/missing")
        conflicts = _text_tuple(self.conflicts, "/conflicts")
        mapping_methods = _text_tuple(self.mapping_methods, "/mapping_methods")
        matched = _boolean(self.matched_via_superclass, "/matched_via_superclass")
        rows = _sequence(self.evidence_rows, "/evidence_rows")
        for row in rows:
            if not isinstance(row, EvidenceRef):
                _wrong("E-SCHEMA-001", "/evidence_rows", "EvidenceRef entries", type(row).__name__)
        refs = tuple(rows)
        accepted = tuple(sorted(ref.evidence_id for ref in refs if ref.status == "accepted"))
        conflicted = tuple(sorted(ref.evidence_id for ref in refs if ref.status == "conflicted"))
        if evidence != accepted:
            _wrong(
                "E-REF-001",
                "/evidence",
                "exactly the accepted evidence rows",
                {"evidence": list(evidence), "rows": list(accepted)},
            )
        if conflicts != conflicted:
            _wrong(
                "E-REF-001",
                "/conflicts",
                "exactly the conflicted evidence rows",
                {"conflicts": list(conflicts), "rows": list(conflicted)},
            )
        expected_grade = (
            max((ref.grade for ref in refs if ref.status == "accepted"), key=EVIDENCE_GRADE_RANK.__getitem__)
            if accepted
            else "E0"
        )
        if grade != expected_grade:
            _wrong("E-REF-001", "/grade", expected_grade, grade)
        expected_methods = tuple(
            sorted(
                {
                    ref.method
                    for ref in refs
                    if ref.status in ("accepted", "conflicted") and ref.method is not None
                }
            )
        )
        if mapping_methods != expected_methods:
            _wrong(
                "E-REF-001",
                "/mapping_methods",
                "the mapping methods of accepted/conflicted rows",
                {"mapping_methods": list(mapping_methods), "rows": list(expected_methods)},
            )
        object.__setattr__(self, "pathway_id", pathway_id)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "taxon_id", taxon_id)
        object.__setattr__(self, "is_top_level", is_top_level)
        object.__setattr__(self, "source_release", source_release)
        object.__setattr__(self, "ancestors", tuple(ancestors))
        object.__setattr__(self, "child_ids", child_ids)
        object.__setattr__(self, "evidence", evidence)
        object.__setattr__(self, "grade", grade)
        object.__setattr__(self, "missing", missing)
        object.__setattr__(self, "conflicts", conflicts)
        object.__setattr__(self, "mapping_methods", mapping_methods)
        object.__setattr__(self, "matched_via_superclass", matched)
        object.__setattr__(self, "evidence_rows", refs)
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return {
            "pathway_id": self.pathway_id,
            "name": self.name,
            "taxon_id": self.taxon_id,
            "is_top_level": self.is_top_level,
            "source_release": self.source_release,
            "hierarchy": [dict(item) for item in self.ancestors],
            "children": list(self.child_ids),
            "evidence": list(self.evidence),
            "grade": self.grade,
            "missing": list(self.missing),
            "conflicts": list(self.conflicts),
            "mapping_methods": list(self.mapping_methods),
            "matched_via_superclass": self.matched_via_superclass,
        }


@dataclass(frozen=True)
class CandidateSet(FrozenSpec):
    """The frozen Stage L-5 query response (design §6).

    It carries the context status, structural candidates, evidence grades,
    missing items, conflicts, the superclass retrieval flag and the context
    refusal reasons.  Readiness is exactly the design §6 record: only
    ``catalog_query_ready`` may be true, and only when a catalog query actually
    ran.
    """

    schema: str
    context_status: str
    taxon_id: int | None
    context_digest: str
    catalog_release: str
    catalog_content_digest: str
    evidence_scope: str
    candidates: tuple[Candidate, ...]
    context_missing: tuple[str, ...]
    missing: tuple[str, ...]
    matched_via_superclass: bool
    expanded_cell_class_ids: tuple[str, ...]
    superclass_matches: tuple[Mapping[str, Any], ...]
    refusal_reasons: tuple[str, ...]
    refusals: tuple[Mapping[str, Any], ...]
    filters: Mapping[str, Any]
    evidence_index: str
    source: Mapping[str, Any]
    license: Mapping[str, Any]
    readiness: Mapping[str, bool]
    truncated: bool
    structure_only: bool = True
    executable: bool = False
    evidence_admitted: bool = False
    numeric_entry_allowed: bool = False

    def __post_init__(self) -> None:
        if self.schema != CANDIDATE_SET_SCHEMA:
            _wrong("E-SCHEMA-001", "/schema", CANDIDATE_SET_SCHEMA, self.schema)
        status = _enum(
            self.context_status,
            "/context_status",
            _context.STATUS_VALUES,
        )
        taxon = self.taxon_id
        if taxon is not None:
            taxon = _taxon_id(taxon, "/taxon_id")
        context_digest = _sha256_text(self.context_digest, "/context_digest")
        catalog_digest = _sha256_text(self.catalog_content_digest, "/catalog_content_digest")
        catalog_release = _text(self.catalog_release, "/catalog_release")
        evidence_scope = _enum(self.evidence_scope, "/evidence_scope", EVIDENCE_SCOPES)
        candidates = _sequence(self.candidates, "/candidates")
        for candidate in candidates:
            if not isinstance(candidate, Candidate):
                _wrong("E-SCHEMA-001", "/candidates", "Candidate entries", type(candidate).__name__)
        candidate_tuple = tuple(candidates)
        if tuple(item.pathway_id for item in candidate_tuple) != tuple(
            sorted(item.pathway_id for item in candidate_tuple)
        ):
            _wrong("E-SCHEMA-001", "/candidates", "candidates sorted by pathway id", "unsorted")
        if len({item.pathway_id for item in candidate_tuple}) != len(candidate_tuple):
            _wrong("E-REF-001", "/candidates", "unique candidate pathway ids", "duplicates")
        context_missing = _text_tuple(self.context_missing, "/context_missing")
        missing = _text_tuple(self.missing, "/missing")
        expected_missing = tuple(
            sorted(set(context_missing) | {item for candidate in candidate_tuple for item in candidate.missing})
        )
        if missing != expected_missing:
            _wrong(
                "E-REF-001",
                "/missing",
                "the sorted union of the context and candidate missing items",
                {"missing": list(missing), "expected": list(expected_missing)},
            )
        matched = _boolean(self.matched_via_superclass, "/matched_via_superclass")
        expanded = _text_tuple(self.expanded_cell_class_ids, "/expanded_cell_class_ids")
        if matched != bool(expanded):
            _wrong(
                "E-REF-001",
                "/matched_via_superclass",
                "true exactly when the context retrieval closure expanded",
                {"matched_via_superclass": matched, "expanded": list(expanded)},
            )
        superclass_matches: list[Mapping[str, Any]] = []
        for index, item in enumerate(_sequence(self.superclass_matches, "/superclass_matches")):
            payload = _mapping(item, f"/superclass_matches/{index}")
            expected_keys = {
                "ontology",
                "term_id",
                "label",
                "parent_id",
                "matched_via_superclass",
                "executable",
            }
            if set(payload) != expected_keys:
                _wrong(
                    "E-SCHEMA-001",
                    f"/superclass_matches/{index}",
                    f"exactly the keys {sorted(expected_keys)}",
                    sorted(payload),
                )
            if payload["executable"] is not False:
                _wrong("E-CLAIM-001", f"/superclass_matches/{index}/executable", False, payload["executable"])
            superclass_matches.append(payload)
        if superclass_matches:
            # The requested term always comes first with the superclass flag
            # false; the tail must be exactly the expanded term ids.
            if superclass_matches[0]["matched_via_superclass"] is not False:
                _wrong(
                    "E-REF-001",
                    "/superclass_matches/0/matched_via_superclass",
                    False,
                    superclass_matches[0]["matched_via_superclass"],
                )
            tail = tuple(str(item["term_id"]) for item in superclass_matches[1:])
            if tail != expanded:
                _wrong(
                    "E-REF-001",
                    "/superclass_matches",
                    list(expanded),
                    list(tail),
                )
        refusal_reasons = _text_tuple(self.refusal_reasons, "/refusal_reasons")
        refusals: list[Mapping[str, Any]] = []
        for index, item in enumerate(_sequence(self.refusals, "/refusals")):
            payload = _mapping(item, f"/refusals/{index}")
            expected_keys = {"code", "path", "detail"}
            if set(payload) != expected_keys:
                _wrong(
                    "E-SCHEMA-001",
                    f"/refusals/{index}",
                    f"exactly the keys {sorted(expected_keys)}",
                    sorted(payload),
                )
            if payload["code"] not in _context.REFUSAL_ORDER:
                _wrong("E-SCHEMA-001", f"/refusals/{index}/code", "a Stage L refusal code", payload["code"])
            refusals.append(payload)
        if refusal_reasons != tuple(str(item["code"]) for item in refusals):
            _wrong(
                "E-REF-001",
                "/refusal_reasons",
                "the refusal codes in refusal order",
                {"refusal_reasons": list(refusal_reasons), "refusals": [item["code"] for item in refusals]},
            )
        filters = _mapping(self.filters, "/filters", keys=FILTER_KEYS)
        evidence_index = _enum(self.evidence_index, "/evidence_index", (EVIDENCE_INDEX_CATALOG, EVIDENCE_INDEX_SUPPLIED))
        source = _mapping(self.source, "/source", keys=_SOURCE_KEYS)
        if source["evidence_index"] != evidence_index:
            _wrong(
                "E-REF-001",
                "/source/evidence_index",
                evidence_index,
                source["evidence_index"],
            )
        if source["catalog_content_digest"] != catalog_digest:
            _wrong(
                "E-REF-001",
                "/source/catalog_content_digest",
                catalog_digest,
                source["catalog_content_digest"],
            )
        license_payload = _mapping(self.license, "/license")
        if "status" not in license_payload:
            _wrong("E-SCHEMA-001", "/license", "a record with a status", sorted(license_payload))
        if license_payload["status"] not in ("verified", "unverified"):
            _wrong("E-SCHEMA-001", "/license/status", "verified or unverified", license_payload["status"])
        readiness = _validate_readiness(
            self.readiness,
            "/readiness",
            catalog_query_ready=status == _context.STATUS_VALID,
        )
        truncated = _boolean(self.truncated, "/truncated")
        _validate_structure_only(self, "")
        if status == _context.STATUS_SCHEMA_ONLY:
            if candidate_tuple:
                _wrong(
                    "E-REF-001",
                    "/candidates",
                    "no fabricated candidates on the human schema-only skeleton",
                    len(candidate_tuple),
                )
            if MISSING_SPECIFIC_CL not in context_missing:
                _wrong("E-REF-001", "/context_missing", MISSING_SPECIFIC_CL, list(context_missing))
        if status in (_context.STATUS_REFUSED, _context.STATUS_UNRESOLVED):
            if candidate_tuple:
                _wrong("E-REF-001", "/candidates", "an empty candidate set for a refused context", len(candidate_tuple))
            if not refusal_reasons:
                _wrong("E-REF-001", "/refusal_reasons", "at least one refusal reason", [])
        if status == _context.STATUS_VALID and not isinstance(taxon, int):
            _wrong("E-SCHEMA-001", "/taxon_id", "the queried taxon", taxon)
        object.__setattr__(self, "context_status", status)
        object.__setattr__(self, "taxon_id", taxon)
        object.__setattr__(self, "context_digest", context_digest)
        object.__setattr__(self, "catalog_content_digest", catalog_digest)
        object.__setattr__(self, "catalog_release", catalog_release)
        object.__setattr__(self, "evidence_scope", evidence_scope)
        object.__setattr__(self, "candidates", candidate_tuple)
        object.__setattr__(self, "context_missing", context_missing)
        object.__setattr__(self, "missing", missing)
        object.__setattr__(self, "matched_via_superclass", matched)
        object.__setattr__(self, "expanded_cell_class_ids", expanded)
        object.__setattr__(self, "superclass_matches", tuple(superclass_matches))
        object.__setattr__(self, "refusal_reasons", refusal_reasons)
        object.__setattr__(self, "refusals", tuple(refusals))
        object.__setattr__(self, "filters", filters)
        object.__setattr__(self, "evidence_index", evidence_index)
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "license", license_payload)
        object.__setattr__(self, "readiness", readiness)
        object.__setattr__(self, "truncated", truncated)
        super().__post_init__()

    @property
    def candidate_count(self) -> int:
        return len(self.candidates)

    @property
    def candidate_ids(self) -> tuple[str, ...]:
        return tuple(candidate.pathway_id for candidate in self.candidates)

    def candidate(self, candidate_id: str) -> Candidate:
        """Return one candidate by stable pathway id."""

        candidate_id = _text(candidate_id, "/candidate_id")
        for candidate in self.candidates:
            if candidate.pathway_id == candidate_id:
                return candidate
        _wrong(
            "E-REF-001",
            "/candidate_id",
            "a pathway id present in this candidate set",
            candidate_id,
            remedy="Query the same context/catalog and use one of the returned candidate ids.",
        )

    def explain_candidate(self, candidate_id: str) -> "CandidateExplanation":
        """Explain one candidate from the exact rows frozen in this response."""

        return _explain(self.candidate(candidate_id), self)

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "context_status": self.context_status,
            "taxon_id": self.taxon_id,
            "context_digest": self.context_digest,
            "catalog_release": self.catalog_release,
            "catalog_content_digest": self.catalog_content_digest,
            "evidence_scope": self.evidence_scope,
            "candidate_count": self.candidate_count,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "context_missing": list(self.context_missing),
            "missing": list(self.missing),
            "matched_via_superclass": self.matched_via_superclass,
            "expanded_cell_class_ids": list(self.expanded_cell_class_ids),
            "superclass_matches": [dict(item) for item in self.superclass_matches],
            "refusal_reasons": list(self.refusal_reasons),
            "refusals": [dict(item) for item in self.refusals],
            "filters": _plain(dict(self.filters)),
            "evidence_index": self.evidence_index,
            "source": _plain(dict(self.source)),
            "license": _plain(dict(self.license)),
            "readiness": {key: self.readiness[key] for key in _context.READINESS_KEYS},
            "truncated": self.truncated,
            "structure_only": self.structure_only,
            "executable": self.executable,
            "evidence_admitted": self.evidence_admitted,
            "numeric_entry_allowed": self.numeric_entry_allowed,
        }

    @property
    def digest(self) -> str:
        return stable_digest(self._payload())

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["digest"] = self.digest
        return payload


@dataclass(frozen=True)
class CandidateExplanation(FrozenSpec):
    """One candidate explained from exact catalog rows (design §6).

    Every evidence entry is a frozen :class:`EvidenceRef` copied verbatim from
    the catalog (or the adapted L-4 index); no evidence, method, grade, license
    or source is ever fabricated.  The response is structure-only and keeps all
    readiness gates closed.
    """

    schema: str
    pathway_id: str
    name: str
    taxon_id: int
    is_top_level: bool
    hierarchy: Mapping[str, Any]
    mapping_methods: tuple[str, ...]
    grade: str
    evidence: tuple[Mapping[str, Any], ...]
    missing: tuple[str, ...]
    conflicts: tuple[str, ...]
    source: Mapping[str, Any]
    license: Mapping[str, Any]
    readiness: Mapping[str, bool]
    matched_via_superclass: bool
    structure_only: bool = True
    executable: bool = False
    evidence_admitted: bool = False
    numeric_entry_allowed: bool = False

    def __post_init__(self) -> None:
        if self.schema != EXPLANATION_SCHEMA:
            _wrong("E-SCHEMA-001", "/schema", EXPLANATION_SCHEMA, self.schema)
        pathway_id = _text(self.pathway_id, "/pathway_id")
        name = _text(self.name, "/name")
        taxon_id = _taxon_id(self.taxon_id, "/taxon_id")
        is_top_level = _boolean(self.is_top_level, "/is_top_level")
        hierarchy = _mapping(self.hierarchy, "/hierarchy", keys=frozenset({"ancestors", "children", "path"}))
        ancestors = _sequence(hierarchy["ancestors"], "/hierarchy/ancestors")
        for index, item in enumerate(ancestors):
            _mapping(item, f"/hierarchy/ancestors/{index}", keys=_ANCESTOR_KEYS)
        _text_tuple(hierarchy["children"], "/hierarchy/children")
        path = _text_tuple(hierarchy["path"], "/hierarchy/path")
        if not path or path[-1] != pathway_id:
            _wrong("E-REF-001", "/hierarchy/path", "a root-to-candidate path ending at the candidate", list(path))
        mapping_methods = _text_tuple(self.mapping_methods, "/mapping_methods")
        grade = _enum(self.grade, "/grade", EVIDENCE_GRADES)
        evidence: list[Mapping[str, Any]] = []
        for index, item in enumerate(_sequence(self.evidence, "/evidence")):
            payload = _mapping(item, f"/evidence/{index}", keys=_EVIDENCE_KEYS)
            grade_value = _enum(payload["grade"], f"/evidence/{index}/grade", EVIDENCE_GRADES)
            status = _enum(payload["status"], f"/evidence/{index}/status", EVIDENCE_PATHWAY_STATUSES)
            if status == "accepted" and EVIDENCE_GRADE_RANK[grade_value] > EVIDENCE_GRADE_RANK[grade]:
                _wrong(
                    "E-REF-001",
                    f"/evidence/{index}/grade",
                    f"an accepted grade no higher than the candidate grade {grade}",
                    grade_value,
                )
            evidence.append(payload)
        accepted_ids = tuple(sorted(str(item["evidence_id"]) for item in evidence if item["status"] == "accepted"))
        conflict_ids = tuple(sorted(str(item["evidence_id"]) for item in evidence if item["status"] == "conflicted"))
        expected_grade = (
            max(
                (str(item["grade"]) for item in evidence if item["status"] == "accepted"),
                key=EVIDENCE_GRADE_RANK.__getitem__,
            )
            if accepted_ids
            else "E0"
        )
        if grade != expected_grade:
            _wrong("E-REF-001", "/grade", expected_grade, grade)
        expected_methods = tuple(
            sorted(
                {
                    str(item["method"])
                    for item in evidence
                    if item["status"] in ("accepted", "conflicted") and item["method"] is not None
                }
            )
        )
        if mapping_methods != expected_methods:
            _wrong("E-REF-001", "/mapping_methods", list(expected_methods), list(mapping_methods))
        missing = _text_tuple(self.missing, "/missing")
        conflicts = _text_tuple(self.conflicts, "/conflicts")
        if conflicts != conflict_ids:
            _wrong("E-REF-001", "/conflicts", "exactly the conflicted evidence ids", list(conflicts))
        _sha256_text(self.source.get("catalog_content_digest"), "/source/catalog_content_digest")
        if self.license.get("status") not in ("verified", "unverified"):
            _wrong("E-SCHEMA-001", "/license/status", "verified or unverified", self.license.get("status"))
        readiness = _validate_readiness(self.readiness, "/readiness", catalog_query_ready=True)
        matched = _boolean(self.matched_via_superclass, "/matched_via_superclass")
        _validate_structure_only(self, "")
        _ = accepted_ids
        object.__setattr__(self, "pathway_id", pathway_id)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "taxon_id", taxon_id)
        object.__setattr__(self, "is_top_level", is_top_level)
        object.__setattr__(self, "hierarchy", hierarchy)
        object.__setattr__(self, "mapping_methods", mapping_methods)
        object.__setattr__(self, "grade", grade)
        object.__setattr__(self, "evidence", tuple(evidence))
        object.__setattr__(self, "missing", missing)
        object.__setattr__(self, "conflicts", conflicts)
        object.__setattr__(self, "source", self.source)
        object.__setattr__(self, "license", self.license)
        object.__setattr__(self, "readiness", readiness)
        object.__setattr__(self, "matched_via_superclass", matched)
        super().__post_init__()

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "pathway_id": self.pathway_id,
            "name": self.name,
            "taxon_id": self.taxon_id,
            "is_top_level": self.is_top_level,
            "hierarchy": _plain(dict(self.hierarchy)),
            "mapping_methods": list(self.mapping_methods),
            "grade": self.grade,
            "evidence": [dict(item) for item in self.evidence],
            "missing": list(self.missing),
            "conflicts": list(self.conflicts),
            "source": _plain(dict(self.source)),
            "license": _plain(dict(self.license)),
            "readiness": {key: self.readiness[key] for key in _context.READINESS_KEYS},
            "matched_via_superclass": self.matched_via_superclass,
            "structure_only": self.structure_only,
            "executable": self.executable,
            "evidence_admitted": self.evidence_admitted,
            "numeric_entry_allowed": self.numeric_entry_allowed,
            "no_fabricated_evidence": True,
        }

    @property
    def digest(self) -> str:
        return stable_digest(self._payload())

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["digest"] = self.digest
        return payload


def explain_candidate(candidate_id: str, candidate_set: CandidateSet) -> CandidateExplanation:
    """Explain one candidate of an already-frozen :class:`CandidateSet`.

    ``explain_candidate(id)`` in the design notation: the candidate set holds
    the exact catalog rows, hierarchy and source/license records, so the
    explanation never re-opens a database and never invents an evidence row.
    """

    if not isinstance(candidate_set, CandidateSet):
        _wrong(
            "E-SCHEMA-001",
            "/candidate_set",
            "a CandidateSet",
            type(candidate_set).__name__,
        )
    return candidate_set.explain_candidate(candidate_id)


def _explain(candidate: Candidate, candidate_set: CandidateSet) -> CandidateExplanation:
    ancestors = [dict(item) for item in candidate.ancestors]
    path = tuple(str(item["pathway_id"]) for item in ancestors) + (candidate.pathway_id,)
    hierarchy = {
        "ancestors": ancestors,
        "children": list(candidate.child_ids),
        "path": list(path),
    }
    return CandidateExplanation(
        schema=EXPLANATION_SCHEMA,
        pathway_id=candidate.pathway_id,
        name=candidate.name,
        taxon_id=candidate.taxon_id,
        is_top_level=candidate.is_top_level,
        hierarchy=hierarchy,
        mapping_methods=candidate.mapping_methods,
        grade=candidate.grade,
        evidence=tuple(ref.to_dict() for ref in candidate.evidence_rows),
        missing=candidate.missing,
        conflicts=candidate.conflicts,
        source=candidate_set.source,
        license=candidate_set.license,
        readiness=candidate_set.readiness,
        matched_via_superclass=candidate.matched_via_superclass,
    )


# ---------------------------------------------------------------------------
# Catalog validation and context resolution


def _ensure_catalog(catalog: Catalog | str | Path | None) -> Catalog:
    if isinstance(catalog, Catalog):
        return catalog
    if catalog is None:
        try:
            return Catalog.open(DEFAULT_CATALOG_DB)
        except CatalogError as exc:  # pragma: no cover - fixture corruption path
            raise StageLQueryError("CATALOG_NOT_VERIFIED", str(exc)) from exc
    if isinstance(catalog, (str, Path)):
        try:
            return Catalog.open(catalog)
        except CatalogError as exc:
            raise StageLQueryError("CATALOG_NOT_VERIFIED", str(exc)) from exc
    _wrong(
        "E-SCHEMA-001",
        "/catalog",
        "a Catalog, a SQLite database path, or null (committed fixture)",
        type(catalog).__name__,
    )
    raise AssertionError("unreachable")  # pragma: no cover


def _ensure_registry(registry: OntologyRegistry | str | Path | None) -> OntologyRegistry:
    if isinstance(registry, OntologyRegistry):
        return registry
    if registry is None:
        return _context.load_registry()
    if isinstance(registry, (str, Path)):
        return _context.load_registry(registry)
    _wrong(
        "E-SCHEMA-001",
        "/registry",
        "an OntologyRegistry, a fixture directory path, or null",
        type(registry).__name__,
    )
    raise AssertionError("unreachable")  # pragma: no cover


def _validate_catalog_scope(catalog: Catalog) -> Mapping[str, Any]:
    """Re-check the opened catalog before any query (design §4/§10)."""

    report = getattr(catalog, "_report", None)
    if not isinstance(report, Mapping) or report.get("ok") is not True:
        raise StageLQueryError(
            "CATALOG_NOT_VERIFIED",
            "the catalog failed its integrity verification and is refused for query",
        )
    species = tuple(catalog.species())
    taxa = tuple(sorted(int(item["taxon_id"]) for item in species))
    names = {int(item["taxon_id"]): str(item["scientific_name"]) for item in species}
    if taxa != tuple(sorted(_catalog.ALLOWED_TAXA)):
        raise StageLQueryError(
            "CATALOG_SPECIES_SCOPE_VIOLATION",
            f"catalog species {list(taxa)} differ from the Stage L scope {list(_catalog.ALLOWED_TAXA)}",
        )
    for taxon in _catalog.ALLOWED_TAXA:
        if names.get(taxon) != _catalog.SPECIES_BY_TAXON[taxon]:
            raise StageLQueryError(
                "CATALOG_SPECIES_SCOPE_VIOLATION",
                f"catalog species name for taxon {taxon} differs from the pinned Stage L name",
            )
    return {"taxa": taxa, **report}


def _validate_resolution_taxon(resolution: ContextResolution, catalog: Catalog) -> None:
    taxa = {int(item["taxon_id"]) for item in catalog.species()}
    if resolution.spec.taxon_id not in taxa:
        raise StageLQueryError(
            "CONTEXT_TAXON_MISMATCH",
            f"context taxon {resolution.spec.taxon_id} is not covered by the catalog species scope",
        )


def resolve_context(
    spec: CellContextSpec,
    catalog: Catalog | str | Path | None = None,
    *,
    registry: OntologyRegistry | str | Path | None = None,
    include_subclasses: bool = False,
) -> ContextResolution:
    """Validate one context against the ontology registry *and* the catalog.

    The returned object is the frozen Stage L-3 :class:`ContextResolution`; this
    wrapper only adds the catalog species-scope check.  ``include_subclasses``
    widens retrieval through the cell-class hierarchy and marks every expanded
    term with ``matched_via_superclass=true``; it never inherits evidence or
    executability.
    """

    if not isinstance(spec, CellContextSpec):
        _wrong("E-SCHEMA-001", "/spec", "a CellContextSpec", type(spec).__name__)
    if not isinstance(include_subclasses, bool):
        _wrong(
            "E-SCHEMA-001",
            "/include_subclasses",
            "a boolean",
            type(include_subclasses).__name__,
        )
    resolved_catalog = _ensure_catalog(catalog)
    _validate_catalog_scope(resolved_catalog)
    resolved_registry = _ensure_registry(registry)
    resolution = _context.resolve_context(
        spec, resolved_registry, include_subclasses=include_subclasses
    )
    _validate_resolution_taxon(resolution, resolved_catalog)
    return resolution


def resolve_context_batch(
    specs: Sequence[CellContextSpec],
    catalog: Catalog | str | Path | None = None,
    *,
    registry: OntologyRegistry | str | Path | None = None,
    include_subclasses: bool = False,
) -> tuple[ContextResolution, ...]:
    """Validate several contexts; a mixed-species batch is refused (design §5)."""

    if isinstance(specs, (str, bytes)) or not isinstance(specs, Sequence):
        _wrong("E-SCHEMA-001", "/specs", "an array of CellContextSpec", type(specs).__name__)
    batch = tuple(specs)
    if not batch:
        _wrong("E-SCHEMA-001", "/specs", "a non-empty array", 0)
    resolved_catalog = _ensure_catalog(catalog)
    _validate_catalog_scope(resolved_catalog)
    resolved_registry = _ensure_registry(registry)
    resolutions = _context.resolve_contexts(
        batch, resolved_registry, include_subclasses=include_subclasses
    )
    for resolution in resolutions:
        _validate_resolution_taxon(resolution, resolved_catalog)
    return resolutions


# ---------------------------------------------------------------------------
# Read-only structural helpers (no writes; the catalog connection is read-only)


def _read_rows(catalog: Catalog, sql: str, params: Sequence[Any]) -> tuple[Any, ...]:
    connection = getattr(catalog, "_connection", None)
    if connection is None:  # pragma: no cover - verified Catalog always has one
        raise StageLQueryError(
            "CATALOG_CONNECTION_UNAVAILABLE",
            "the catalog has no read-only connection for structural queries",
        )
    return tuple(connection.execute(sql, tuple(params)))


def _lineage(catalog: Catalog, pathway_id: str) -> tuple[dict[str, Any], ...]:
    """Return the ancestor records root-first (never including ``pathway_id``)."""

    rows = _read_rows(
        catalog,
        "WITH RECURSIVE chain(st_id, depth) AS ("
        " SELECT ?, 0"
        " UNION ALL"
        " SELECT pp.parent_st_id, chain.depth + 1 FROM pathway_parent pp"
        " JOIN chain ON pp.child_st_id = chain.st_id)"
        " SELECT p.st_id, p.name, p.taxon_id, chain.depth FROM chain"
        " JOIN pathway p ON p.st_id = chain.st_id"
        " ORDER BY chain.depth DESC",
        (pathway_id,),
    )
    ancestors = [
        {"pathway_id": str(row[0]), "name": str(row[1])}
        for row in rows
        if str(row[0]) != pathway_id
    ]
    return tuple(ancestors)


def _event_ids(catalog: Catalog, pathway_id: str) -> tuple[str, ...]:
    rows = _read_rows(
        catalog,
        "SELECT event_st_id FROM event_pathway WHERE pathway_st_id = ? ORDER BY event_st_id",
        (pathway_id,),
    )
    return tuple(str(row[0]) for row in rows)


def _compartment_ids(catalog: Catalog, pathway_id: str) -> tuple[str, ...]:
    rows = _read_rows(
        catalog,
        "SELECT DISTINCT c.st_id FROM participant pa"
        " JOIN compartment c ON c.st_id = pa.compartment_st_id"
        " JOIN event_pathway ep ON ep.event_st_id = pa.event_st_id"
        " WHERE ep.pathway_st_id = ? ORDER BY c.st_id",
        (pathway_id,),
    )
    return tuple(str(row[0]) for row in rows)


def _child_ids(catalog: Catalog, pathway_id: str) -> tuple[str, ...]:
    return tuple(record.st_id for record in catalog.pathway_children(pathway_id))


def _structural_missing(
    catalog: Catalog,
    pathway_id: str,
    *,
    taxon_id: int,
    accepted: Sequence[EvidenceRef],
) -> list[str]:
    missing: list[str] = []
    if not accepted:
        missing.append(MISSING_SGD_EVIDENCE)
    if not _event_ids(catalog, pathway_id):
        missing.append(MISSING_EVENT_STRUCTURE)
    if not catalog.pathway_entities(pathway_id):
        missing.append(MISSING_ENTITY_STRUCTURE)
    if taxon_id == _catalog.HUMAN_TAXON_ID:
        missing.append(MISSING_HUMAN_EVIDENCE)
        missing.append(MISSING_HUMAN_BULK_EVIDENCE)
    return missing


def _evidence_sources(candidates: Sequence[Candidate]) -> tuple[str, ...]:
    return tuple(sorted({ref.source for candidate in candidates for ref in candidate.evidence_rows}))


def _catalog_source_payload(catalog: Catalog, evidence_index: str) -> dict[str, Any]:
    return {
        "catalog_format": _catalog.CATALOG_FORMAT,
        "catalog_release": catalog.reactome_release,
        "catalog_schema_version": catalog.schema_version,
        "catalog_content_digest": catalog.content_digest,
        "catalog_database_filename": catalog.database_filename,
        "evidence_index": evidence_index,
    }


def _catalog_license_payload(
    catalog: Catalog, evidence_sources: Sequence[str]
) -> dict[str, Any]:
    """Read the optional sidecar manifest license records (never guessed).

    When no sidecar manifest is available the catalog license stays explicitly
    ``unverified``.  Evidence-source licenses are likewise ``unverified``
    unless the pinned manifest declares them; Stage L never assumes that an
    SGD input is redistributable.
    """

    path = getattr(catalog, "_path", None)
    status = "unverified"
    license_ids: list[str] = []
    attributions: list[str] = []
    sidecar: str | None = None
    detail = "no pinned sidecar catalog manifest is available for the license record"
    if isinstance(path, Path):
        manifest_path = path.parent / "catalog.manifest.json"
        if manifest_path.is_file() and not manifest_path.is_symlink():
            sidecar = manifest_path.name
            try:
                payload = json.loads(manifest_path.read_bytes().decode("utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                detail = "the sidecar catalog manifest is not valid UTF-8 JSON; license stays unverified"
            else:
                sources = payload.get("sources") if isinstance(payload, Mapping) else None
                declared = isinstance(sources, list) and bool(sources)
                ids: set[str] = set()
                attributes: set[str] = set()
                complete = declared
                if isinstance(sources, list):
                    for record in sources:
                        licence = record.get("license") if isinstance(record, Mapping) else None
                        if not isinstance(licence, Mapping) or not licence.get("id"):
                            complete = False
                            continue
                        ids.add(str(licence["id"]))
                        if licence.get("attribution"):
                            attributes.add(str(licence["attribution"]))
                if complete and ids:
                    status = "verified"
                    license_ids = sorted(ids)
                    attributions = sorted(attributes)
                    detail = "every pinned catalog source declares a license record"
                else:
                    detail = "at least one pinned catalog source lacks a declared license record"
    evidence_licenses = [
        {
            "source": source,
            "license_id": None,
            "status": "unverified",
            "detail": "evidence-source license is not declared by the pinned catalog manifest",
        }
        for source in evidence_sources
    ]
    return {
        "status": status,
        "license_ids": license_ids,
        "attributions": attributions,
        "sidecar": sidecar,
        "detail": detail,
        "evidence_source_licenses": evidence_licenses,
    }


def _candidate_from(
    catalog: Catalog,
    record: _catalog.PathwayRecord,
    rows: Sequence[EvidenceRef],
    *,
    resolution: ContextResolution,
    evidence_index: str,
    index_has_pathway: bool,
) -> Candidate:
    effective_rows: tuple[EvidenceRef, ...]
    missing: list[str] = []
    if resolution.evidence_scope == EVIDENCE_CATALOG_ONLY:
        effective_rows = ()
        missing.append(MISSING_EVIDENCE_SCOPE)
    else:
        effective_rows = tuple(rows)
        if evidence_index == EVIDENCE_INDEX_SUPPLIED and not index_has_pathway:
            missing.append(MISSING_SUPPLIED_INDEX)
    accepted = tuple(sorted((ref for ref in effective_rows if ref.status == "accepted"), key=lambda ref: ref.evidence_id))
    missing.extend(
        _structural_missing(
            catalog,
            record.st_id,
            taxon_id=record.taxon_id,
            accepted=accepted,
        )
    )
    return Candidate(
        pathway_id=record.st_id,
        name=record.name,
        taxon_id=record.taxon_id,
        is_top_level=record.is_top_level,
        source_release=record.source_release,
        ancestors=_lineage(catalog, record.st_id),
        child_ids=_child_ids(catalog, record.st_id),
        evidence=tuple(sorted(ref.evidence_id for ref in accepted)),
        grade=(
            max((ref.grade for ref in accepted), key=EVIDENCE_GRADE_RANK.__getitem__)
            if accepted
            else "E0"
        ),
        missing=tuple(sorted(set(missing))),
        conflicts=tuple(sorted(ref.evidence_id for ref in effective_rows if ref.status == "conflicted")),
        mapping_methods=tuple(
            sorted(
                {
                    ref.method
                    for ref in effective_rows
                    if ref.status in ("accepted", "conflicted") and ref.method is not None
                }
            )
        ),
        matched_via_superclass=resolution.matched_via_superclass,
        evidence_rows=effective_rows,
    )


def _superclass_match_records(resolution: ContextResolution) -> tuple[Mapping[str, Any], ...]:
    return tuple(match.to_dict() for match in resolution.superclass_matches)


def _refusal_records(resolution: ContextResolution) -> tuple[Mapping[str, Any], ...]:
    return tuple(refusal.to_dict() for refusal in resolution.refusals)


def _candidate_set(
    *,
    resolution: ContextResolution,
    catalog: Catalog,
    candidates: Sequence[Candidate],
    context_missing: Sequence[str],
    evidence_index: str,
    truncated: bool,
    filters: CandidateFilters,
) -> CandidateSet:
    ready = resolution.status == _context.STATUS_VALID
    sorted_candidates = tuple(sorted(candidates, key=lambda candidate: candidate.pathway_id))
    sorted_context_missing = tuple(sorted(set(context_missing)))
    missing = tuple(
        sorted(
            set(sorted_context_missing)
            | {item for candidate in sorted_candidates for item in candidate.missing}
        )
    )
    return CandidateSet(
        schema=CANDIDATE_SET_SCHEMA,
        context_status=resolution.status,
        taxon_id=resolution.spec.taxon_id,
        context_digest=resolution.digest,
        catalog_release=catalog.reactome_release,
        catalog_content_digest=catalog.content_digest,
        evidence_scope=resolution.evidence_scope,
        candidates=sorted_candidates,
        context_missing=sorted_context_missing,
        missing=missing,
        matched_via_superclass=resolution.matched_via_superclass,
        expanded_cell_class_ids=resolution.context_scope.expanded_cell_class_ids,
        superclass_matches=_superclass_match_records(resolution),
        refusal_reasons=resolution.refusal_codes,
        refusals=_refusal_records(resolution),
        filters=filters.to_dict(),
        evidence_index=evidence_index,
        source=_catalog_source_payload(catalog, evidence_index),
        license=_catalog_license_payload(catalog, _evidence_sources(candidates)),
        readiness=_query_readiness() if ready else _closed_readiness(),
        truncated=truncated,
    )


# ---------------------------------------------------------------------------
# Query entry point


def query_candidates(
    context: ContextResolution | CellContextSpec,
    catalog: Catalog | str | Path | None = None,
    filters: CandidateFilters | Mapping[str, Any] | None = None,
    *,
    registry: OntologyRegistry | str | Path | None = None,
    evidence_index: Any = None,
    include_subclasses: bool = False,
) -> CandidateSet:
    """Return the frozen structural candidate set for one context (design §6).

    ``context`` is a validated :class:`ContextResolution` or a
    :class:`CellContextSpec` that this function resolves against ``catalog`` and
    the ontology registry.  A refused/unresolved context returns an empty
    candidate set with its machine-readable refusal codes; the human
    schema-only skeleton returns status and missing items only; only a valid
    context runs the read-only catalog query and may report
    ``catalog_query_ready=true``.

    ``evidence_index`` is the optional Stage L-4 adapter (see
    :func:`_normalise_evidence_index`).  Without it the exact evidence rows
    already attached to the catalog are used.
    """

    parsed_filters = _coerce_filters(filters)
    resolved_catalog = _ensure_catalog(catalog)
    _validate_catalog_scope(resolved_catalog)
    if isinstance(context, ContextResolution):
        if include_subclasses:
            _wrong(
                "E-SCHEMA-001",
                "/include_subclasses",
                "a CellContextSpec when the superclass closure still has to be resolved",
                {"context": "ContextResolution", "include_subclasses": True},
            )
        resolution = context
        _validate_resolution_taxon(resolution, resolved_catalog)
    elif isinstance(context, CellContextSpec):
        resolution = resolve_context(
            context,
            resolved_catalog,
            registry=registry,
            include_subclasses=include_subclasses,
        )
    else:
        _wrong(
            "E-SCHEMA-001",
            "/context",
            "a ContextResolution or a CellContextSpec",
            type(context).__name__,
        )
        raise AssertionError("unreachable")  # pragma: no cover

    status = resolution.status
    if status == _context.STATUS_SCHEMA_ONLY:
        return _candidate_set(
            resolution=resolution,
            catalog=resolved_catalog,
            candidates=(),
            context_missing=(MISSING_SPECIFIC_CL,),
            evidence_index=EVIDENCE_INDEX_CATALOG,
            truncated=False,
            filters=parsed_filters,
        )
    if status in (_context.STATUS_REFUSED, _context.STATUS_UNRESOLVED):
        return _candidate_set(
            resolution=resolution,
            catalog=resolved_catalog,
            candidates=(),
            context_missing=(),
            evidence_index=EVIDENCE_INDEX_CATALOG,
            truncated=False,
            filters=parsed_filters,
        )

    # A valid context: the read-only structural catalog query runs here.
    response = resolved_catalog.context_candidates(
        resolution.spec.taxon_id,
        search=parsed_filters.search,
        pathway_ids=parsed_filters.pathway_ids,
        top_level_only=parsed_filters.top_level_only,
        limit=parsed_filters.limit,
    )
    selected_ids = tuple(str(item["pathway_id"]) for item in response["candidates"])
    truncated = bool(response.get("truncated", False))
    evidence_index_label = EVIDENCE_INDEX_CATALOG
    supplied: Mapping[str, tuple[EvidenceRef, ...]] | None = None
    supplied_ids: frozenset[str] = frozenset()
    if evidence_index is not None:
        supplied, supplied_ids = _normalise_evidence_index(evidence_index, selected_ids)
        evidence_index_label = EVIDENCE_INDEX_SUPPLIED
    candidates: list[Candidate] = []
    for pathway_id in selected_ids:
        record = resolved_catalog.get_pathway(pathway_id)
        if record is None:  # pragma: no cover - the catalog query just returned it
            raise StageLQueryError(
                "CATALOG_PATHWAY_MISSING",
                f"pathway {pathway_id} disappeared between the candidate query and its record lookup",
            )
        if supplied is None:
            rows = tuple(
                _evidence_ref_from_row(row)
                for row in resolved_catalog.pathway_evidence(pathway_id)
            )
            index_has_pathway = True
        else:
            rows = supplied[pathway_id]
            index_has_pathway = pathway_id in supplied_ids
        candidates.append(
            _candidate_from(
                resolved_catalog,
                record,
                rows,
                resolution=resolution,
                evidence_index=evidence_index_label,
                index_has_pathway=index_has_pathway or supplied is None,
            )
        )
    return _candidate_set(
        resolution=resolution,
        catalog=resolved_catalog,
        candidates=candidates,
        context_missing=(),
        evidence_index=evidence_index_label,
        truncated=truncated,
        filters=parsed_filters,
    )


# ---------------------------------------------------------------------------
# Stage H/I/K pure-data seam


@dataclass(frozen=True)
class StructuralCandidate(FrozenSpec):
    """An unexecuted structure seam for Stage H (design §6).

    Reactome reaction/entity/compartment rows may be exported only as this
    structure-only data object.  It carries no direction, parameters, context or
    evidence admission; every readiness and executability field is closed.
    """

    schema: str
    pathway_id: str
    name: str
    taxon_id: int
    source_release: str
    ancestors: tuple[Mapping[str, Any], ...]
    child_ids: tuple[str, ...]
    event_ids: tuple[str, ...]
    entity_ids: tuple[str, ...]
    compartment_ids: tuple[str, ...]
    catalog_content_digest: str
    context_digest: str | None
    readiness: Mapping[str, bool]
    structure_only: bool = True
    executable: bool = False
    evidence_admitted: bool = False
    numeric_entry_allowed: bool = False

    def __post_init__(self) -> None:
        if self.schema != STRUCTURAL_CANDIDATE_SCHEMA:
            _wrong("E-SCHEMA-001", "/schema", STRUCTURAL_CANDIDATE_SCHEMA, self.schema)
        pathway_id = _text(self.pathway_id, "/pathway_id")
        name = _text(self.name, "/name")
        taxon_id = _taxon_id(self.taxon_id, "/taxon_id")
        source_release = _text(self.source_release, "/source_release")
        ancestors = tuple(
            _mapping(item, f"/ancestors/{index}", keys=_ANCESTOR_KEYS)
            for index, item in enumerate(_sequence(self.ancestors, "/ancestors"))
        )
        child_ids = _text_tuple(self.child_ids, "/child_ids")
        event_ids = _text_tuple(self.event_ids, "/event_ids")
        entity_ids = _text_tuple(self.entity_ids, "/entity_ids")
        compartment_ids = _text_tuple(self.compartment_ids, "/compartment_ids")
        catalog_digest = _sha256_text(self.catalog_content_digest, "/catalog_content_digest")
        context_digest = self.context_digest
        if context_digest is not None:
            context_digest = _sha256_text(context_digest, "/context_digest")
        readiness = _validate_readiness(self.readiness, "/readiness", catalog_query_ready=True)
        _validate_structure_only(self, "")
        object.__setattr__(self, "pathway_id", pathway_id)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "taxon_id", taxon_id)
        object.__setattr__(self, "source_release", source_release)
        object.__setattr__(self, "ancestors", ancestors)
        object.__setattr__(self, "child_ids", child_ids)
        object.__setattr__(self, "event_ids", event_ids)
        object.__setattr__(self, "entity_ids", entity_ids)
        object.__setattr__(self, "compartment_ids", compartment_ids)
        object.__setattr__(self, "catalog_content_digest", catalog_digest)
        object.__setattr__(self, "context_digest", context_digest)
        object.__setattr__(self, "readiness", readiness)
        super().__post_init__()

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "pathway_id": self.pathway_id,
            "name": self.name,
            "taxon_id": self.taxon_id,
            "source_release": self.source_release,
            "ancestors": [dict(item) for item in self.ancestors],
            "child_ids": list(self.child_ids),
            "event_ids": list(self.event_ids),
            "entity_ids": list(self.entity_ids),
            "compartment_ids": list(self.compartment_ids),
            "catalog_content_digest": self.catalog_content_digest,
            "context_digest": self.context_digest,
            "readiness": {key: self.readiness[key] for key in _context.READINESS_KEYS},
            "structure_only": self.structure_only,
            "executable": self.executable,
            "evidence_admitted": self.evidence_admitted,
            "numeric_entry_allowed": self.numeric_entry_allowed,
        }

    @property
    def digest(self) -> str:
        return stable_digest(self._payload())

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["digest"] = self.digest
        return payload


@dataclass(frozen=True)
class OverlaySkeleton(FrozenSpec):
    """The Stage H overlay skeleton: structure with direction/params/context missing.

    ``missing`` always contains ``direction``, ``parameters`` and ``context``
    (design §6); the skeleton is never complete and never overlay-ready.
    """

    schema: str
    structural: StructuralCandidate
    missing: tuple[str, ...]
    blockers: tuple[str, ...]
    readiness: Mapping[str, bool]
    complete: bool = False
    overlay_ready: bool = False
    structure_only: bool = True
    executable: bool = False
    evidence_admitted: bool = False
    numeric_entry_allowed: bool = False

    def __post_init__(self) -> None:
        if self.schema != OVERLAY_SKELETON_SCHEMA:
            _wrong("E-SCHEMA-001", "/schema", OVERLAY_SKELETON_SCHEMA, self.schema)
        if not isinstance(self.structural, StructuralCandidate):
            _wrong(
                "E-SCHEMA-001",
                "/structural",
                "a StructuralCandidate",
                type(self.structural).__name__,
            )
        missing = _text_tuple(self.missing, "/missing")
        for field_name in OVERLAY_MISSING:
            if field_name not in missing:
                _wrong(
                    "E-CLAIM-001",
                    "/missing",
                    f"the {field_name!r} overlay field stays missing for Stage L",
                    list(missing),
                )
        blockers = _text_tuple(self.blockers, "/blockers")
        if _boolean(self.complete, "/complete") or _boolean(self.overlay_ready, "/overlay_ready"):
            _wrong(
                "E-CLAIM-001",
                "/complete",
                "False (a Stage L skeleton never becomes a reviewed overlay)",
                {"complete": self.complete, "overlay_ready": self.overlay_ready},
            )
        readiness = _validate_readiness(self.readiness, "/readiness", catalog_query_ready=False)
        _validate_structure_only(self, "")
        object.__setattr__(self, "missing", missing)
        object.__setattr__(self, "blockers", blockers)
        object.__setattr__(self, "readiness", readiness)
        super().__post_init__()

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "structural": self.structural.to_dict(),
            "missing": list(self.missing),
            "blockers": list(self.blockers),
            "readiness": {key: self.readiness[key] for key in _context.READINESS_KEYS},
            "complete": self.complete,
            "overlay_ready": self.overlay_ready,
            "structure_only": self.structure_only,
            "executable": self.executable,
            "evidence_admitted": self.evidence_admitted,
            "numeric_entry_allowed": self.numeric_entry_allowed,
        }

    @property
    def digest(self) -> str:
        return stable_digest(self._payload())

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["digest"] = self.digest
        return payload


@dataclass(frozen=True)
class AdmissionProposal(FrozenSpec):
    """The Stage I admission seam: always ``NO_GO`` for Stage L data.

    Stage L never asserts a G4 pass.  A caller-supplied G4 ``GO`` claim is
    recorded as not admitted (blocker ``g4_pass_not_asserted_by_stage_l``)
    rather than turning this proposal into a pass.
    """

    schema: str
    candidate_id: str
    source: Mapping[str, Any]
    decision: str
    g4_status: str
    blockers: tuple[str, ...]
    readiness: Mapping[str, bool]
    structure_only: bool = True
    executable: bool = False
    evidence_admitted: bool = False
    numeric_entry_allowed: bool = False

    def __post_init__(self) -> None:
        if self.schema != ADMISSION_PROPOSAL_SCHEMA:
            _wrong("E-SCHEMA-001", "/schema", ADMISSION_PROPOSAL_SCHEMA, self.schema)
        candidate_id = _text(self.candidate_id, "/candidate_id")
        source = _mapping(self.source, "/source")
        for key in ("pathway_id", "taxon_id", "source_release", "catalog_content_digest"):
            if key not in source:
                _wrong("E-SCHEMA-001", "/source", f"a source record with {key!r}", sorted(source))
        if source["pathway_id"] != candidate_id:
            _wrong("E-REF-001", "/source/pathway_id", candidate_id, source["pathway_id"])
        decision = _enum(self.decision, "/decision", ADMISSION_DECISIONS)
        if decision != ADMISSION_DECISION_NO_GO:
            _wrong(
                "E-CLAIM-001",
                "/decision",
                ADMISSION_DECISION_NO_GO,
                decision,
                remedy=(
                    "Stage L never fabricates a G4 pass; only Stage I may decide GO after a "
                    "reviewed G4 admission."
                ),
            )
        g4_status = _text(self.g4_status, "/g4_status")
        blockers = _text_tuple(self.blockers, "/blockers")
        readiness = _validate_readiness(self.readiness, "/readiness", catalog_query_ready=False)
        _validate_structure_only(self, "")
        object.__setattr__(self, "candidate_id", candidate_id)
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "decision", decision)
        object.__setattr__(self, "g4_status", g4_status)
        object.__setattr__(self, "blockers", blockers)
        object.__setattr__(self, "readiness", readiness)
        super().__post_init__()

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "candidate_id": self.candidate_id,
            "source": _plain(dict(self.source)),
            "decision": self.decision,
            "g4_status": self.g4_status,
            "blockers": list(self.blockers),
            "readiness": {key: self.readiness[key] for key in _context.READINESS_KEYS},
            "structure_only": self.structure_only,
            "executable": self.executable,
            "evidence_admitted": self.evidence_admitted,
            "numeric_entry_allowed": self.numeric_entry_allowed,
        }

    @property
    def digest(self) -> str:
        return stable_digest(self._payload())

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["digest"] = self.digest
        return payload


def build_structural_candidate(
    catalog: Catalog | str | Path | None,
    pathway_id: str,
    *,
    context: ContextResolution | None = None,
) -> StructuralCandidate:
    """Export one catalog pathway as an unexecuted :class:`StructuralCandidate`."""

    resolved_catalog = _ensure_catalog(catalog)
    _validate_catalog_scope(resolved_catalog)
    pathway_id = _text(pathway_id, "/pathway_id")
    record = resolved_catalog.get_pathway(pathway_id)
    if record is None:
        _wrong(
            "E-REF-001",
            "/pathway_id",
            "a pathway declared in the catalog",
            pathway_id,
            remedy="Use a pathway id returned by the same catalog.",
        )
    context_digest: str | None = None
    if context is not None:
        if not isinstance(context, ContextResolution):
            _wrong("E-SCHEMA-001", "/context", "a ContextResolution or null", type(context).__name__)
        if context.spec.taxon_id != record.taxon_id:
            raise StageLQueryError(
                "CONTEXT_TAXON_MISMATCH",
                "the context taxon differs from the pathway taxon; cross-species export is refused",
            )
        context_digest = context.digest
    entities = resolved_catalog.pathway_entities(record.st_id)
    return StructuralCandidate(
        schema=STRUCTURAL_CANDIDATE_SCHEMA,
        pathway_id=record.st_id,
        name=record.name,
        taxon_id=record.taxon_id,
        source_release=record.source_release,
        ancestors=_lineage(resolved_catalog, record.st_id),
        child_ids=_child_ids(resolved_catalog, record.st_id),
        event_ids=_event_ids(resolved_catalog, record.st_id),
        entity_ids=tuple(entity.st_id for entity in entities),
        compartment_ids=_compartment_ids(resolved_catalog, record.st_id),
        catalog_content_digest=resolved_catalog.content_digest,
        context_digest=context_digest,
        readiness=_query_readiness(),
    )


def build_overlay_skeleton(structural: StructuralCandidate) -> OverlaySkeleton:
    """Build the Stage H overlay skeleton with direction/params/context missing."""

    if not isinstance(structural, StructuralCandidate):
        _wrong(
            "E-SCHEMA-001",
            "/structural",
            "a StructuralCandidate",
            type(structural).__name__,
        )
    return OverlaySkeleton(
        schema=OVERLAY_SKELETON_SCHEMA,
        structural=structural,
        missing=OVERLAY_MISSING,
        blockers=OVERLAY_BLOCKERS,
        readiness=_closed_readiness(),
    )


def _g4_decision(g4_report: Any) -> str:
    if isinstance(g4_report, Mapping):
        decision = g4_report.get("decision")
    else:
        decision = getattr(g4_report, "decision", None)
    if decision not in ADMISSION_DECISIONS:
        _wrong(
            "E-SCHEMA-001",
            "/g4_report",
            f"a record with a decision in {list(ADMISSION_DECISIONS)}",
            repr(decision),
        )
    return str(decision)


def build_admission_proposal(
    candidate: StructuralCandidate | OverlaySkeleton,
    *,
    g4_report: Any = None,
) -> AdmissionProposal:
    """Wrap a structure/skeleton as a Stage I admission proposal (always NO_GO).

    A caller can pass a G4 record for traceability, but Stage L still returns
    ``NO_GO``: only Stage I may assert a G4 pass after its reviewed admission.
    """

    if isinstance(candidate, OverlaySkeleton):
        structural = candidate.structural
    elif isinstance(candidate, StructuralCandidate):
        structural = candidate
    else:
        _wrong(
            "E-SCHEMA-001",
            "/candidate",
            "a StructuralCandidate or an OverlaySkeleton",
            type(candidate).__name__,
        )
        raise AssertionError("unreachable")  # pragma: no cover
    blockers = list(ADMISSION_BLOCKERS)
    g4_status = ADMISSION_G4_NOT_PERFORMED
    if g4_report is not None:
        decision = _g4_decision(g4_report)
        if decision == ADMISSION_DECISION_GO:
            g4_status = "caller_claimed_go_not_admitted_by_stage_l"
            blockers.append("g4_pass_not_asserted_by_stage_l")
        else:
            g4_status = "no_go"
            blockers.append("g4_decision_no_go")
    return AdmissionProposal(
        schema=ADMISSION_PROPOSAL_SCHEMA,
        candidate_id=structural.pathway_id,
        source={
            "pathway_id": structural.pathway_id,
            "taxon_id": structural.taxon_id,
            "source_release": structural.source_release,
            "catalog_content_digest": structural.catalog_content_digest,
        },
        decision=ADMISSION_DECISION_NO_GO,
        g4_status=g4_status,
        blockers=tuple(sorted(set(blockers))),
        readiness=_closed_readiness(),
    )


# ---------------------------------------------------------------------------
# Closed-gate audit and numeric-entry refusal


def audit_pure_data(obj: Any) -> Mapping[str, Any]:
    """Return a machine-readable audit that a Stage L object stays pure data."""

    if not isinstance(obj, (CandidateSet, StructuralCandidate, OverlaySkeleton, AdmissionProposal)):
        _wrong(
            "E-SCHEMA-001",
            "/object",
            "a CandidateSet, StructuralCandidate, OverlaySkeleton or AdmissionProposal",
            type(obj).__name__,
        )
    _validate_structure_only(obj, "")
    readiness = {key: bool(obj.readiness[key]) for key in _context.READINESS_KEYS}
    return {
        "schema": PURE_DATA_AUDIT_SCHEMA,
        "object_type": type(obj).__name__,
        "pure_data": True,
        "structure_only": True,
        "executable": False,
        "evidence_admitted": False,
        "numeric_entry_allowed": False,
        "numeric_entry_available": False,
        "readiness": readiness,
        "open_readiness": sorted(key for key, value in readiness.items() if value),
        "admissible_operations": [],
        "network_used": False,
        "database_writes": False,
    }


def refuse_numeric_entry(response: Any, operation: Any = None, *args: Any, **kwargs: Any) -> Any:
    """Always refuse numeric entry; ``operation`` is never called (design §6/§9).

    The Stage L response is checked first so a caller cannot smuggle a numeric
    entry point through an open readiness flag.  ``operation`` is validated as
    callable and then deliberately never invoked.
    """

    audit = audit_pure_data(response)
    if operation is not None and not callable(operation):
        _wrong("E-SCHEMA-001", "/operation", "a callable or null", type(operation).__name__)
    raise StageLExecutabilityError(
        "Stage L data is discovery/explanation only: "
        f"object={audit['object_type']}, open_readiness={audit['open_readiness']}, "
        "executable=False, evidence_admitted=False, numeric_entry_allowed=False"
    )


# ---------------------------------------------------------------------------
# Offline query fixture (derived expectations over the committed L-2/L-3 data)


def default_fixture_dir() -> Path:
    """Return the committed Stage L-5 query fixture directory."""

    return DEFAULT_FIXTURE_DIR


_FIXTURE_README = """# Stage L-5 query fixture (derived expectations)

This directory is a **self-authored, synthetic** Stage L-5 fixture (CC0 1.0).
It stores only **derived expectations** computed offline from the committed
Stage L-2 catalog fixture (`tests/fixtures/stage_l_catalog/`) and the Stage L-3
ontology projection fixture (`tests/fixtures/stage_l_context/`).  It contains no
real Reactome or SGD bytes and no ontology release bytes.

`query_expectations.json` pins, for the fixed synthetic contexts:

* the queried species and candidate pathways with their E0-E2 grades, accepted
  evidence ids, conflicts and missing items;
* the superclass retrieval-closure flag (`matched_via_superclass`) and expanded
  cell-class ids;
* the human schema-only status and the refused human-evidence / cross-species
  contexts;
* the Stage H/I/K seam objects (missing direction/parameters/context, always
  `NO_GO` admission) and the permanently closed readiness record;
* the deterministic response digests of the main queries.

Everything here is generated by `cytoweave.stage_l_query.write_fixture()` and is
checked offline by `python3 -m cytoweave.stage_l_query check --offline --fixture`.
Regenerating the fixture requires review of the digest change.
"""


def _fixture_observations() -> dict[str, Any]:
    """Run the deterministic offline queries that the fixture pins."""

    catalog = Catalog.open(DEFAULT_CATALOG_DB)
    try:
        registry = _context.load_registry(DEFAULT_ONTOLOGY_DIR)
        versions = dict(registry.versions)
        yeast_spec = CellContextSpec(
            taxon_id=_catalog.YEAST_TAXON_ID,
            cell_class=registry.lookup(_context.ONTOLOGY_INTERNAL, _context.YEAST_CELL_SCOPE),
            anatomy=None,
            strain_or_line=None,
            evidence_scope=EVIDENCE_SGD,
            ontology_versions=versions,
        )
        yeast_fungal_spec = CellContextSpec(
            taxon_id=_catalog.YEAST_TAXON_ID,
            cell_class=registry.lookup(_context.ONTOLOGY_INTERNAL, _context.FUNGAL_CELL_SCOPE),
            anatomy=None,
            strain_or_line=None,
            evidence_scope=EVIDENCE_SGD,
            ontology_versions=versions,
        )
        yeast_catalog_only_spec = CellContextSpec(
            taxon_id=_catalog.YEAST_TAXON_ID,
            cell_class=registry.lookup(_context.ONTOLOGY_INTERNAL, _context.YEAST_CELL_SCOPE),
            anatomy=None,
            strain_or_line=None,
            evidence_scope=EVIDENCE_CATALOG_ONLY,
            ontology_versions=versions,
        )
        human_spec = CellContextSpec(
            taxon_id=_catalog.HUMAN_TAXON_ID,
            cell_class=registry.lookup(_context.ONTOLOGY_CL, "CL:9000001"),
            anatomy=registry.lookup(_context.ONTOLOGY_UBERON, "UBERON:9000001"),
            strain_or_line=None,
            evidence_scope=EVIDENCE_CATALOG_ONLY,
            ontology_versions=versions,
        )
        human_schema_spec = CellContextSpec(
            taxon_id=_catalog.HUMAN_TAXON_ID,
            cell_class=registry.lookup(_context.ONTOLOGY_CL, _context.CL_SCHEMA_PLACEHOLDER),
            anatomy=None,
            strain_or_line=None,
            evidence_scope=EVIDENCE_CATALOG_ONLY,
            ontology_versions=versions,
        )
        human_evidence_spec = CellContextSpec(
            taxon_id=_catalog.HUMAN_TAXON_ID,
            cell_class=registry.lookup(_context.ONTOLOGY_CL, "CL:9000001"),
            anatomy=None,
            strain_or_line=None,
            evidence_scope=EVIDENCE_SGD,
            ontology_versions=versions,
        )
        yeast = query_candidates(yeast_spec, catalog, registry=registry)
        yeast_superclass = query_candidates(
            yeast_fungal_spec, catalog, registry=registry, include_subclasses=True
        )
        yeast_catalog_only = query_candidates(yeast_catalog_only_spec, catalog, registry=registry)
        human = query_candidates(human_spec, catalog, registry=registry)
        human_schema = query_candidates(human_schema_spec, catalog, registry=registry)
        human_evidence = query_candidates(human_evidence_spec, catalog, registry=registry)
        batch = resolve_context_batch([yeast_spec, human_spec], catalog, registry=registry)
        cross_species = query_candidates(batch[0], catalog)
        structural = build_structural_candidate(
            catalog,
            "R-SYN-2002",
            context=resolve_context(yeast_spec, catalog, registry=registry),
        )
        overlay = build_overlay_skeleton(structural)
        admission = build_admission_proposal(overlay)

        def summarise(candidate_set: CandidateSet) -> dict[str, Any]:
            return {
                "context_status": candidate_set.context_status,
                "taxon_id": candidate_set.taxon_id,
                "candidate_ids": list(candidate_set.candidate_ids),
                "candidates": [
                    {
                        "pathway_id": candidate.pathway_id,
                        "grade": candidate.grade,
                        "evidence": list(candidate.evidence),
                        "conflicts": list(candidate.conflicts),
                        "missing": list(candidate.missing),
                        "matched_via_superclass": candidate.matched_via_superclass,
                    }
                    for candidate in candidate_set.candidates
                ],
                "context_missing": list(candidate_set.context_missing),
                "matched_via_superclass": candidate_set.matched_via_superclass,
                "expanded_cell_class_ids": list(candidate_set.expanded_cell_class_ids),
                "refusal_reasons": list(candidate_set.refusal_reasons),
                "readiness": dict(candidate_set.readiness),
                "digest": candidate_set.digest,
            }

        explanation = yeast.explain_candidate("R-SYN-2002")
        return {
            "schema": QUERY_FIXTURE_SCHEMA,
            "fixture_id": FIXTURE_ID,
            "fixture_version": FIXTURE_VERSION,
            "created_at": CREATED_AT,
            "license": FIXTURE_LICENSE_ID,
            "synthetic": True,
            "no_real_data": True,
            "network_used": False,
            "dependencies": {
                "catalog": {
                    "fixture_id": _catalog.FIXTURE_ID,
                    "fixture_version": _catalog.FIXTURE_VERSION,
                    "database_filename": catalog.database_filename,
                    "database_sha256": _catalog.sha256_file(DEFAULT_CATALOG_DB),
                    "content_digest": catalog.content_digest,
                    "reactome_release": catalog.reactome_release,
                },
                "ontology": {
                    "fixture_id": _context.FIXTURE_ID,
                    "fixture_version": _context.FIXTURE_VERSION,
                    "registry_digest": registry.digest,
                    "term_count": len(registry.terms),
                },
            },
            "expectations": {
                "yeast": summarise(yeast),
                "yeast_superclass": summarise(yeast_superclass),
                "yeast_catalog_only": summarise(yeast_catalog_only),
                "human": summarise(human),
                "human_schema": summarise(human_schema),
                "human_evidence": summarise(human_evidence),
                "cross_species": summarise(cross_species),
                "explanation": {
                    "pathway_id": explanation.pathway_id,
                    "grade": explanation.grade,
                    "mapping_methods": list(explanation.mapping_methods),
                    "evidence_ids": [item["evidence_id"] for item in explanation.evidence],
                    "evidence_statuses": {item["evidence_id"]: item["status"] for item in explanation.evidence},
                    "conflicts": list(explanation.conflicts),
                    "hierarchy_path": list(explanation.hierarchy["path"]),
                    "license_status": dict(explanation.license)["status"],
                    "no_fabricated_evidence": True,
                    "digest": explanation.digest,
                },
                "structural": {
                    "pathway_id": structural.pathway_id,
                    "event_ids": list(structural.event_ids),
                    "entity_ids": list(structural.entity_ids),
                    "compartment_ids": list(structural.compartment_ids),
                    "ancestor_ids": [item["pathway_id"] for item in structural.ancestors],
                    "structure_only": structural.structure_only,
                    "executable": structural.executable,
                    "readiness": dict(structural.readiness),
                    "digest": structural.digest,
                },
                "overlay": {
                    "missing": list(overlay.missing),
                    "blockers": list(overlay.blockers),
                    "complete": overlay.complete,
                    "overlay_ready": overlay.overlay_ready,
                    "readiness": dict(overlay.readiness),
                    "digest": overlay.digest,
                },
                "admission": {
                    "decision": admission.decision,
                    "g4_status": admission.g4_status,
                    "blockers": list(admission.blockers),
                    "readiness": dict(admission.readiness),
                    "digest": admission.digest,
                },
                "readiness": dict(READINESS),
                "closed_readiness": dict(CLOSED_READINESS),
            },
        }
    finally:
        catalog.close()


def build_fixture_payload() -> dict[str, bytes]:
    """Return the complete deterministic query-fixture payload (name -> bytes)."""

    payload = _fixture_observations()
    return {
        FIXTURE_README_FILE: _FIXTURE_README.encode("utf-8"),
        FIXTURE_EXPECTATIONS_FILE: (
            json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        ).encode("utf-8"),
    }


def fixture_digests(directory: str | Path | None = None) -> Mapping[str, str]:
    """Return the SHA-256 digest of every flat member of the query fixture."""

    base = Path(directory) if directory is not None else DEFAULT_FIXTURE_DIR
    if not base.is_dir():
        _wrong("E-REF-001", "/fixture", "a readable fixture directory", base.name)
    return {
        item.name: _catalog.sha256_bytes(item.read_bytes())
        for item in sorted(base.iterdir())
        if item.is_file()
    }


def write_fixture(directory: str | Path | None = None) -> Mapping[str, str]:
    """Write the committed Stage L-5 query fixture deterministically."""

    base = Path(directory) if directory is not None else DEFAULT_FIXTURE_DIR
    payload = build_fixture_payload()
    base.mkdir(parents=True, exist_ok=True)
    for name in sorted(payload):
        (base / name).write_bytes(payload[name])
    return {name: _catalog.sha256_bytes(payload[name]) for name in sorted(payload)}


def check_fixture(directory: str | Path | None = None) -> dict[str, Any]:
    """Rebuild the query fixture in memory and compare it byte-for-byte."""

    base = Path(directory) if directory is not None else DEFAULT_FIXTURE_DIR
    if not base.is_dir():
        _wrong("E-REF-001", "/fixture", "a readable fixture directory", base.name)
    expected = build_fixture_payload()
    actual_names = sorted(item.name for item in base.iterdir() if item.is_file())
    differences: list[str] = []
    expected_names = sorted(expected)
    if actual_names != expected_names:
        differences.append(
            f"fixture members differ: expected {expected_names}, found {actual_names}"
        )
    for name in expected_names:
        path = base / name
        if not path.is_file():
            continue
        if path.read_bytes() != expected[name]:
            differences.append(f"{name} bytes differ from the rebuilt fixture")
    files: dict[str, str] = {}
    for name in expected_names:
        path = base / name
        if path.is_file():
            files[name] = _catalog.sha256_bytes(path.read_bytes())
    return {
        "schema": QUERY_FIXTURE_CHECK_SCHEMA,
        "fixture_id": FIXTURE_ID,
        "fixture_version": FIXTURE_VERSION,
        "ok": not differences,
        "digest": stable_digest(files),
        "files": files,
        "differences": differences,
        "network_used": False,
        "database_writes": False,
    }


# ---------------------------------------------------------------------------
# Offline CLI


def _term_from_id(registry: OntologyRegistry, term_id: str) -> _context.OntologyTerm:
    term_id = _text(term_id, "/cell_class")
    if term_id.startswith("CYTOWEAVE:"):
        ontology = _context.ONTOLOGY_INTERNAL
    elif term_id.startswith("CLO:"):
        ontology = _context.ONTOLOGY_CLO
    elif term_id.startswith("CL:"):
        ontology = _context.ONTOLOGY_CL
    elif term_id.startswith("UBERON:"):
        ontology = _context.ONTOLOGY_UBERON
    else:
        _wrong("E-SCHEMA-001", "/cell_class", "a CL/CLO/Uberon/internal scope term id", term_id)
    term = registry.lookup(ontology, term_id)
    if term is None:
        _wrong("E-REF-001", "/cell_class", "a term declared in the pinned projection", term_id)
    return term


def _cli_spec(args: argparse.Namespace, registry: OntologyRegistry) -> CellContextSpec:
    if args.cell_class is None:
        term_id = (
            _context.YEAST_CELL_SCOPE
            if args.taxon_id == _catalog.YEAST_TAXON_ID
            else _context.CL_SCHEMA_PLACEHOLDER
        )
    else:
        term_id = args.cell_class
    cell_class = _term_from_id(registry, term_id)
    if args.evidence_scope is not None:
        evidence_scope = args.evidence_scope
    elif args.taxon_id == _catalog.YEAST_TAXON_ID:
        evidence_scope = EVIDENCE_SGD
    else:
        evidence_scope = EVIDENCE_CATALOG_ONLY
    return CellContextSpec(
        taxon_id=args.taxon_id,
        cell_class=cell_class,
        anatomy=None,
        strain_or_line=None,
        evidence_scope=evidence_scope,
        ontology_versions=dict(registry.versions),
    )


def _cli_catalog(args: argparse.Namespace) -> Catalog:
    return _ensure_catalog(args.catalog)


def _cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m cytoweave.stage_l_query",
        description=(
            "Stage L-5 offline context query and Stage H/I/K pure-data seam. "
            "No network access and no database writes are ever performed."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    check = subparsers.add_parser("check", help="verify the committed query fixture offline")
    check.add_argument("--fixture", action="store_true", help="verify the committed fixture")
    check.add_argument("--fixture-dir", default=None, help="fixture directory override")
    check.add_argument("--offline", action="store_true", help="accepted no-op: checks are always offline")

    candidates = subparsers.add_parser("candidates", help="query structural candidates for one context")
    candidates.add_argument("--taxon-id", type=int, choices=list(_catalog.ALLOWED_TAXA), required=True)
    candidates.add_argument("--cell-class", default=None, help="CL/CLO/Uberon/internal scope term id")
    candidates.add_argument("--evidence-scope", default=None, choices=list(EVIDENCE_SCOPES))
    candidates.add_argument("--include-subclasses", action="store_true")
    candidates.add_argument("--search", default=None)
    candidates.add_argument("--limit", type=int, default=None)
    candidates.add_argument("--catalog", default=None, help="SQLite catalog path (default: fixture)")
    candidates.add_argument("--ontology-dir", default=None, help="ontology projection fixture directory")
    candidates.add_argument("--offline", action="store_true", help="accepted no-op: queries are always offline")

    explain = subparsers.add_parser("explain", help="explain one candidate of one context")
    explain.add_argument("--pathway-id", required=True)
    explain.add_argument("--taxon-id", type=int, choices=list(_catalog.ALLOWED_TAXA), required=True)
    explain.add_argument("--cell-class", default=None)
    explain.add_argument("--evidence-scope", default=None, choices=list(EVIDENCE_SCOPES))
    explain.add_argument("--include-subclasses", action="store_true")
    explain.add_argument("--catalog", default=None)
    explain.add_argument("--ontology-dir", default=None)
    explain.add_argument("--offline", action="store_true", help="accepted no-op: queries are always offline")

    seam = subparsers.add_parser("seam", help="show the Stage H/I/K pure-data seam for one pathway")
    seam.add_argument("--pathway-id", required=True)
    seam.add_argument("--taxon-id", type=int, choices=list(_catalog.ALLOWED_TAXA), required=True)
    seam.add_argument("--cell-class", default=None)
    seam.add_argument("--evidence-scope", default=None, choices=list(EVIDENCE_SCOPES))
    seam.add_argument("--catalog", default=None)
    seam.add_argument("--ontology-dir", default=None)
    seam.add_argument("--offline", action="store_true", help="accepted no-op: queries are always offline")
    return parser


def _normalise_argv(argv: Sequence[str]) -> list[str]:
    values = list(argv)
    if not values or values[0] in ("check", "candidates", "explain", "seam"):
        return values
    if "--check" in values:
        remainder = [value for value in values if value != "--check"]
        return ["check", *remainder]
    return values


def _report_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(_plain(payload), ensure_ascii=False, sort_keys=True, indent=2)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _cli_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(_normalise_argv(raw_argv))
    catalog: Catalog | None = None
    try:
        if args.command == "check":
            report = check_fixture(args.fixture_dir)
            print(_report_json(report))
            return EXIT_OK if report["ok"] else EXIT_MISMATCH
        registry = _context.load_registry(args.ontology_dir)
        catalog = _cli_catalog(args)
        if args.command == "candidates":
            spec = _cli_spec(args, registry)
            filters = {
                "search": args.search,
                "limit": args.limit,
                "pathway_ids": None,
                "top_level_only": False,
            }
            response = query_candidates(
                spec,
                catalog,
                filters,
                registry=registry,
                include_subclasses=args.include_subclasses,
            )
            print(_report_json({"ok": True, "response": response.to_dict(), "network_used": False}))
            return EXIT_OK
        if args.command == "explain":
            spec = _cli_spec(args, registry)
            response = query_candidates(
                spec, catalog, registry=registry, include_subclasses=args.include_subclasses
            )
            explanation = explain_candidate(args.pathway_id, response)
            print(_report_json({"ok": True, "explanation": explanation.to_dict(), "network_used": False}))
            return EXIT_OK
        if args.command == "seam":
            spec = _cli_spec(args, registry)
            context = resolve_context(spec, catalog, registry=registry)
            structural = build_structural_candidate(catalog, args.pathway_id, context=context)
            overlay = build_overlay_skeleton(structural)
            admission = build_admission_proposal(overlay)
            print(
                _report_json(
                    {
                        "ok": True,
                        "structural": structural.to_dict(),
                        "overlay": overlay.to_dict(),
                        "admission": admission.to_dict(),
                        "audit": audit_pure_data(overlay),
                        "network_used": False,
                    }
                )
            )
            return EXIT_OK
        parser.error("unknown command")  # pragma: no cover
        return EXIT_REFUSED  # pragma: no cover
    except StageLQueryError as exc:
        print(_report_json(exc.to_dict()))
        return exc.exit_code
    except CatalogError as exc:
        print(_report_json({"ok": False, "error": str(exc), "network_used": False}))
        return EXIT_MISMATCH
    except ContractError as exc:
        print(_report_json({"ok": False, "error": str(exc), "network_used": False}))
        return EXIT_REFUSED
    except (OSError, ValueError) as exc:  # pragma: no cover - defensive CLI path
        print(_report_json({"ok": False, "error": str(exc), "network_used": False}))
        return EXIT_REFUSED
    finally:
        if catalog is not None and args.command != "check":
            catalog.close()


__all__ = [
    "ADMISSION_BLOCKERS",
    "ADMISSION_DECISIONS",
    "ADMISSION_DECISION_GO",
    "ADMISSION_DECISION_NO_GO",
    "ADMISSION_G4_NOT_PERFORMED",
    "ADMISSION_PROPOSAL_SCHEMA",
    "AdmissionProposal",
    "CANDIDATE_SET_SCHEMA",
    "CLOSED_READINESS",
    "CREATED_AT",
    "Candidate",
    "CandidateExplanation",
    "CandidateFilters",
    "CandidateSet",
    "DEFAULT_FIXTURE_DIR",
    "EVIDENCE_CATALOG_ONLY",
    "EVIDENCE_GRADES",
    "EVIDENCE_INDEX_CATALOG",
    "EVIDENCE_INDEX_SUPPLIED",
    "EVIDENCE_SCOPES",
    "EVIDENCE_SGD",
    "EXIT_MISMATCH",
    "EXIT_OK",
    "EXIT_REFUSED",
    "EXPLANATION_SCHEMA",
    "EvidenceRef",
    "FILTER_KEYS",
    "FIXTURE_ID",
    "FIXTURE_VERSION",
    "MISSING_ENTITY_STRUCTURE",
    "MISSING_EVENT_STRUCTURE",
    "MISSING_EVIDENCE_SCOPE",
    "MISSING_HUMAN_BULK_EVIDENCE",
    "MISSING_HUMAN_EVIDENCE",
    "MISSING_SGD_EVIDENCE",
    "MISSING_SPECIFIC_CL",
    "MISSING_SUPPLIED_INDEX",
    "OVERLAY_BLOCKERS",
    "OVERLAY_MISSING",
    "OVERLAY_SKELETON_SCHEMA",
    "OverlaySkeleton",
    "PURE_DATA_AUDIT_SCHEMA",
    "QUERY_FIXTURE_CHECK_SCHEMA",
    "QUERY_FIXTURE_SCHEMA",
    "READINESS",
    "STRUCTURAL_CANDIDATE_SCHEMA",
    "STRUCTURE_ONLY_FLAGS",
    "StageLExecutabilityError",
    "StageLQueryError",
    "StructuralCandidate",
    "audit_pure_data",
    "build_admission_proposal",
    "build_fixture_payload",
    "build_overlay_skeleton",
    "build_structural_candidate",
    "check_fixture",
    "default_fixture_dir",
    "explain_candidate",
    "fixture_digests",
    "main",
    "query_candidates",
    "refuse_numeric_entry",
    "resolve_context",
    "resolve_context_batch",
    "stable_digest",
    "write_fixture",
]


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
