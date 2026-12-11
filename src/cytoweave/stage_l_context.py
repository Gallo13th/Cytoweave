"""Stage L-3 cell context and superclass registry (ontology projection).

Design authority: ``docs/design/stage-l-pathway-catalog-and-cell-superclasses.md``
§2.3 (cell/anatomy ontologies), §5 (``CellContextSpec`` and superclass
semantics), §6 (query seams and permanently closed readiness flags) and §9
(risk and stop conditions).

Stage L admits exactly two species: *Homo sapiens* (NCBI Taxonomy 9606) and
budding yeast *Saccharomyces cerevisiae* (4932).  This module is a declaration
and validation layer.  It reads one small, byte-pinned, self-authored ontology
projection from the repository fixture, validates a frozen
:class:`CellContextSpec`, and returns a frozen :class:`ContextResolution`.  It
never queries the network, never opens a database, never downloads or copies an
ontology release and never fabricates an accession.

Responsibilities
----------------
``OntologyTerm``
    Frozen stable-ID projection of one CL, CLO, Uberon or internally named
    Cytoweave scope term (``ontology``, ``term_id``, ``label``, ``parent_id``,
    ``taxon_scope``).
``CellContextSpec``
    Frozen context request (``taxon_id``, ``cell_class``, ``anatomy``,
    ``strain_or_line``, ``evidence_scope``, ``ontology_versions``) with strict
    schema validation and a canonical JSON digest.
``OntologyRegistry`` / ``load_registry``
    Deterministic loader for the committed fixture.  It verifies the fixture
    manifest, per-ontology version/license/attribution metadata, file SHA-256
    digests, stable IDs/labels/parents, parent existence and hierarchy cycles.
``resolve_context``
    Input validation only (design §5): taxon/ontology compatibility, the yeast
    fungal/yeast scope requirement, the human schema-only skeleton, CL vs CLO
    material semantics, anatomy applicability, explicit ontology version pins
    and unknown-term handling.  A refusal is machine readable; an unknown
    ontology term stays explicitly unresolved.
``resolve_contexts``
    Batch entry point.  One request may name one species only; a batch that
    mixes 9606 and 4932 is refused as ``CROSS_SPECIES_CONTEXT`` and must be
    split into independent contexts (design §5).
``SuperclassMatch``
    Retrieval-only expansion of a cell-class scope.  Every term added by the
    expansion carries ``matched_via_superclass=true``; the requested term keeps
    ``matched_via_superclass=false``.  Expansion only widens candidate
    retrieval.  It never inherits evidence, never opens a readiness flag and is
    never executable.

Refusal codes (design §5, machine readable)::

    UNKNOWN_ONTOLOGY_TERM
    ONTOLOGY_TERM_MISMATCH
    ONTOLOGY_VERSION_MISSING
    ONTOLOGY_VERSION_MISMATCH
    CROSS_SPECIES_CONTEXT
    CONTEXT_TAXON_MISMATCH
    ANATOMY_TAXON_MISMATCH
    AMBIGUOUS_CELL_CONTEXT
    YEAST_SCOPE_REQUIRED
    HUMAN_EVIDENCE_WITHOUT_SPECIFIC_CL
    HUMAN_EVIDENCE_UNSUPPORTED

Every resolution keeps ``readiness`` all ``false``, reports
``evidence_admitted=false`` and ``executable=false`` and is content-addressed.
``audit_executability`` re-checks the closed flags and ``refuse_execution``
raises before touching any supplied operation, so no Stage L context can reach
a numeric entry point.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any, NoReturn

from .errors import FrozenMap, contract_fail
from .specs import FrozenSpec, canonical_json, stable_digest


# ---------------------------------------------------------------------------
# Schema identity and fixed vocabulary

#: Ontology projection schema tag.
ONTOLOGY_PROJECTION_SCHEMA = "cytoweave.stage_l.ontology_projection/v1"

#: Ontology term schema tag (used by the committed ``terms.json`` file).
ONTOLOGY_TERMS_SCHEMA = "cytoweave.stage_l.ontology_terms/v1"

#: Committed fixture manifest schema tag.
ONTOLOGY_FIXTURE_SCHEMA = "cytoweave.stage_l.ontology_fixture/v1"

#: Fixture check-report schema tag.
ONTOLOGY_FIXTURE_CHECK_SCHEMA = "cytoweave.stage_l.ontology_fixture_check/v1"

#: Frozen ``CellContextSpec`` schema tag.
CELL_CONTEXT_SPEC_SCHEMA = "cytoweave.stage_l.cell_context_spec/v1"

#: Frozen ``ContextResolution`` schema tag.
CONTEXT_RESOLUTION_SCHEMA = "cytoweave.stage_l.context_resolution/v1"

#: Executability audit schema tag.
EXECUTABILITY_AUDIT_SCHEMA = "cytoweave.stage_l.executability_audit/v1"

#: Committed fixture identity/version.
FIXTURE_ID = "stage_l_cell_context_ontology"
FIXTURE_VERSION = "1.0.0"
CREATED_AT = "2026-12-11"
FIXTURE_LICENSE_ID = "CC0-1.0"

#: The only species Stage L admits, ascending (design §5).
HUMAN_TAXON_ID = 9606
YEAST_TAXON_ID = 4932
ALLOWED_TAXA: tuple[int, ...] = (YEAST_TAXON_ID, HUMAN_TAXON_ID)

#: Ontology names.  CL/Uberon/CLO must be explicitly pinned together and the
#: internally named Cytoweave scope is pinned alongside them (design §2.3/§5).
ONTOLOGY_CL = "CL"
ONTOLOGY_CLO = "CLO"
ONTOLOGY_UBERON = "UBERON"
ONTOLOGY_INTERNAL = "cytoweave_scope"

#: Canonical ontology order for every serialized projection.
ONTOLOGY_ORDER: tuple[str, ...] = (
    ONTOLOGY_CL,
    ONTOLOGY_CLO,
    ONTOLOGY_UBERON,
    ONTOLOGY_INTERNAL,
)
ONTOLOGY_NAMES = frozenset(ONTOLOGY_ORDER)

#: ``cell_class`` may be a CL cell type, a CLO cell line or an internal scope.
CELL_CLASS_ONTOLOGIES: tuple[str, ...] = (
    ONTOLOGY_CL,
    ONTOLOGY_CLO,
    ONTOLOGY_INTERNAL,
)

#: ``anatomy`` must be Uberon; Uberon is not a cell type (design §2.3/§5).
ANATOMY_ONTOLOGIES: tuple[str, ...] = (ONTOLOGY_UBERON,)

#: Evidence scopes admitted by design §5.
EVIDENCE_CATALOG_ONLY = "catalog_only"
EVIDENCE_SGD = "sgd_evidence"
EVIDENCE_SCOPES: tuple[str, ...] = (EVIDENCE_CATALOG_ONLY, EVIDENCE_SGD)

#: Context resolution statuses.
STATUS_VALID = "valid"
STATUS_SCHEMA_ONLY = "schema_only"
STATUS_UNRESOLVED = "unresolved"
STATUS_REFUSED = "refused"
STATUS_VALUES: tuple[str, ...] = (
    STATUS_VALID,
    STATUS_SCHEMA_ONLY,
    STATUS_UNRESOLVED,
    STATUS_REFUSED,
)

#: Ontology mapping status of a projected term.
ONTOLOGY_MAPPING_RESOLVED = "resolved"
ONTOLOGY_MAPPING_UNRESOLVED = "unresolved"

#: The non-specific human schema placeholder named by the design (§5).
CL_SCHEMA_PLACEHOLDER = "CL:0000000"

#: Internally named pilot superclass/subclass scope IDs.  CL has no reviewed
#: fungal/yeast cell term in this projection, so no CL accession is fabricated.
FUNGAL_CELL_SCOPE = "CYTOWEAVE:fungal_cell"
YEAST_CELL_SCOPE = "CYTOWEAVE:yeast_cell"
GENERIC_EUKARYOTIC_SCOPE = "CYTOWEAVE:generic_eukaryotic_cell"
INTERNAL_SCOPE_IDS: tuple[str, ...] = (
    FUNGAL_CELL_SCOPE,
    YEAST_CELL_SCOPE,
    GENERIC_EUKARYOTIC_SCOPE,
)

#: Readiness fields that must stay ``false`` for every resolution (design §6).
READINESS_KEYS: tuple[str, ...] = (
    "catalog_query_ready",
    "overlay_ready",
    "g4_ready",
    "fit_ready",
    "identify_ready",
    "execute_ready",
)

#: Refusal codes, in canonical report order.
REFUSAL_UNKNOWN_ONTOLOGY_TERM = "UNKNOWN_ONTOLOGY_TERM"
REFUSAL_ONTOLOGY_TERM_MISMATCH = "ONTOLOGY_TERM_MISMATCH"
REFUSAL_ONTOLOGY_VERSION_MISSING = "ONTOLOGY_VERSION_MISSING"
REFUSAL_ONTOLOGY_VERSION_MISMATCH = "ONTOLOGY_VERSION_MISMATCH"
REFUSAL_CROSS_SPECIES_CONTEXT = "CROSS_SPECIES_CONTEXT"
REFUSAL_CONTEXT_TAXON_MISMATCH = "CONTEXT_TAXON_MISMATCH"
REFUSAL_ANATOMY_TAXON_MISMATCH = "ANATOMY_TAXON_MISMATCH"
REFUSAL_AMBIGUOUS_CELL_CONTEXT = "AMBIGUOUS_CELL_CONTEXT"
REFUSAL_YEAST_SCOPE_REQUIRED = "YEAST_SCOPE_REQUIRED"
REFUSAL_HUMAN_EVIDENCE_WITHOUT_SPECIFIC_CL = "HUMAN_EVIDENCE_WITHOUT_SPECIFIC_CL"
REFUSAL_HUMAN_EVIDENCE_UNSUPPORTED = "HUMAN_EVIDENCE_UNSUPPORTED"

REFUSAL_CODES: tuple[str, ...] = (
    REFUSAL_UNKNOWN_ONTOLOGY_TERM,
    REFUSAL_ONTOLOGY_TERM_MISMATCH,
    REFUSAL_ONTOLOGY_VERSION_MISSING,
    REFUSAL_ONTOLOGY_VERSION_MISMATCH,
    REFUSAL_CROSS_SPECIES_CONTEXT,
    REFUSAL_CONTEXT_TAXON_MISMATCH,
    REFUSAL_ANATOMY_TAXON_MISMATCH,
    REFUSAL_AMBIGUOUS_CELL_CONTEXT,
    REFUSAL_YEAST_SCOPE_REQUIRED,
    REFUSAL_HUMAN_EVIDENCE_WITHOUT_SPECIFIC_CL,
    REFUSAL_HUMAN_EVIDENCE_UNSUPPORTED,
)
REFUSAL_ORDER = {code: index for index, code in enumerate(REFUSAL_CODES)}

#: Committed fixture members (relative POSIX names).
FIXTURE_TERMS_FILE = "terms.json"
FIXTURE_MANIFEST_FILE = "manifest.json"
FIXTURE_README_FILE = "README.md"
FIXTURE_DATA_FILES: tuple[str, ...] = (FIXTURE_README_FILE, FIXTURE_TERMS_FILE)
FIXTURE_ALL_FILES: frozenset[str] = frozenset(
    (FIXTURE_MANIFEST_FILE, *FIXTURE_DATA_FILES)
)

#: Manifest claims that must hold for the self-authored, offline fixture.
FIXTURE_CLAIMS: Mapping[str, bool] = {
    "synthetic": True,
    "real_ontology_export": False,
    "network_used": False,
    "database_used": False,
    "large_ontology_dump": False,
    "executable": False,
}

#: Hard cap on hierarchy traversal (the loader rejects cycles, this is defence
#: in depth against a forged registry).
MAX_HIERARCHY_DEPTH = 64

#: Term-ID syntax per ontology.  The ``9xxxxxx`` identifiers in the fixture are
#: synthetic placeholders, never real accessions.
_TERM_ID_PATTERNS: Mapping[str, re.Pattern[str]] = {
    ONTOLOGY_CL: re.compile(r"^CL:[0-9]{7}$"),
    ONTOLOGY_CLO: re.compile(r"^CLO:[0-9]{7}$"),
    ONTOLOGY_UBERON: re.compile(r"^UBERON:[0-9]{7}$"),
    ONTOLOGY_INTERNAL: re.compile(r"^CYTOWEAVE:[a-z][a-z0-9_]*$"),
}
_SHA256_TEXT = re.compile(r"^[0-9a-f]{64}$")
_ISO_DATE_TEXT = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
_RELATIVE_POSIX_PATH = re.compile(r"^[A-Za-z0-9_.][A-Za-z0-9._-]*$")



def _wrong(code: str, path: str, expected: Any, actual: Any, *, remedy: str = "") -> None:
    contract_fail(
        code,
        path,
        expected,
        actual,
        stage="schema",
        object_ref=("stage_l_context",),
        remedy=remedy,
    )


# ---------------------------------------------------------------------------
# Strict-schema helpers


def _text(value: Any, path: str, *, nonempty: bool = True) -> str:
    if not isinstance(value, str):
        _wrong("E-SCHEMA-001", path, "a UTF-8 string", type(value).__name__)
    if "\x00" in value:
        _wrong("E-SCHEMA-001", path, "a string without NUL bytes", "a NUL byte")
    if nonempty and not value.strip():
        _wrong("E-SCHEMA-001", path, "a non-empty string", value)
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
    if number not in ALLOWED_TAXA:
        _wrong(
            "E-SCHEMA-001",
            path,
            f"one of the Stage L species {list(ALLOWED_TAXA)}",
            number,
            remedy="Stage L admits only Homo sapiens (9606) and budding yeast (4932).",
        )
    return number


def _ontology_name(value: Any, path: str) -> str:
    text = _text(value, path)
    if text not in ONTOLOGY_NAMES:
        _wrong("E-SCHEMA-001", path, f"one of {sorted(ONTOLOGY_NAMES)}", text)
    return text


def _term_id(value: Any, path: str, ontology: str) -> str:
    text = _text(value, path)
    pattern = _TERM_ID_PATTERNS[ontology]
    if pattern.fullmatch(text) is None:
        _wrong(
            "E-SCHEMA-001",
            path,
            f"a stable {ontology} identifier matching {pattern.pattern}",
            text,
        )
    return text


def _any_term_id(value: Any, path: str) -> str:
    text = _text(value, path)
    for pattern in _TERM_ID_PATTERNS.values():
        if pattern.fullmatch(text) is not None:
            return text
    _wrong(
        "E-SCHEMA-001",
        path,
        "a stable CL/CLO/Uberon or internal Cytoweave scope identifier",
        text,
    )
    raise AssertionError("unreachable")  # pragma: no cover


def _sha256_text(value: Any, path: str) -> str:
    text = _text(value, path)
    if _SHA256_TEXT.fullmatch(text) is None:
        _wrong("E-SCHEMA-001", path, "a lowercase hex SHA-256 digest", text)
    return text


def _enum(value: Any, path: str, allowed: Sequence[str]) -> str:
    text = _text(value, path)
    if text not in allowed:
        _wrong("E-SCHEMA-001", path, f"one of {list(allowed)}", text)
    return text


def _mapping(
    value: Any, path: str, keys: frozenset[str] | None = None
) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _wrong("E-SCHEMA-001", path, "an object", type(value).__name__)
    if keys is not None and set(value) != keys:
        _wrong("E-SCHEMA-001", path, f"exactly the keys {sorted(keys)}", sorted(value))
    return value


def _sequence(value: Any, path: str, *, nonempty: bool = False) -> tuple[Any, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        _wrong("E-SCHEMA-001", path, "an array", type(value).__name__)
    items = tuple(value)
    if nonempty and not items:
        _wrong("E-SCHEMA-001", path, "a non-empty array", items)
    return items


def _text_tuple(
    value: Any, path: str, *, nonempty: bool = False
) -> tuple[str, ...]:
    items = _sequence(value, path, nonempty=nonempty)
    resolved = tuple(_any_term_id(item, path) for item in items)
    if len(set(resolved)) != len(resolved):
        _wrong("E-SCHEMA-001", path, "unique entries", resolved)
    return resolved


def _fold(text: str) -> str:
    return " ".join(text.split()).casefold()


def _content_digest(value: Mapping[str, Any]) -> str:
    return stable_digest(dict(value))


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _pretty_json(payload: Any) -> bytes:
    return (
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def _read_bytes(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError:
        _wrong("E-REF-001", "/fixture", "readable fixture bytes", path.name)


# ---------------------------------------------------------------------------
# Frozen ontology term and cell-context specification


@dataclass(frozen=True)
class OntologyTerm(FrozenSpec):
    """One stable ontology projection term (design §2.3/§5).

    The term is a *projection*: only the stable identifier, label, parent link
    and taxon scope are retained, never ontology release bytes.  Internal
    Cytoweave scope terms live in the ``cytoweave_scope`` pseudo-ontology and
    are marked ``ontology_mapping=unresolved`` by
    :class:`OntologyRegistry`/``ContextScope``; they are not fabricated CL
    accessions.
    """

    ontology: str
    term_id: str
    label: str
    parent_id: str | None
    taxon_scope: int | None

    def __post_init__(self) -> None:
        ontology = _ontology_name(self.ontology, "/ontology")
        term_id = _term_id(self.term_id, "/term_id", ontology)
        label = _text(self.label, "/label")
        parent = _optional_text(self.parent_id, "/parent_id")
        if parent is not None:
            parent = _term_id(parent, "/parent_id", ontology)
        taxon = None if self.taxon_scope is None else _taxon_id(self.taxon_scope, "/taxon_scope")
        object.__setattr__(self, "ontology", ontology)
        object.__setattr__(self, "term_id", term_id)
        object.__setattr__(self, "label", label)
        object.__setattr__(self, "parent_id", parent)
        object.__setattr__(self, "taxon_scope", taxon)
        super().__post_init__()

    @property
    def mapped(self) -> bool:
        """Whether this term is a real mapped ontology term (not internal scope)."""

        return self.ontology != ONTOLOGY_INTERNAL

    @property
    def digest(self) -> str:
        return _content_digest(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "ontology": self.ontology,
            "term_id": self.term_id,
            "label": self.label,
            "parent_id": self.parent_id,
            "taxon_scope": self.taxon_scope,
        }


_TERM_KEYS = frozenset({"ontology", "term_id", "label", "parent_id", "taxon_scope"})


def _term_from_dict(value: Any, path: str) -> OntologyTerm:
    payload = _mapping(value, path, keys=_TERM_KEYS)
    return OntologyTerm(
        ontology=payload["ontology"],
        term_id=payload["term_id"],
        label=payload["label"],
        parent_id=payload["parent_id"],
        taxon_scope=payload["taxon_scope"],
    )


_SPEC_KEYS = frozenset(
    {
        "schema",
        "taxon_id",
        "cell_class",
        "anatomy",
        "strain_or_line",
        "evidence_scope",
        "ontology_versions",
    }
)


@dataclass(frozen=True)
class CellContextSpec(FrozenSpec):
    """Frozen Stage L cell-context request (design §5).

    ``cell_class`` is a CL cell type, a CLO cell line or an internally named
    Cytoweave scope; ``anatomy`` is a Uberon tissue slot and only applies to
    the human schema.  ``ontology_versions`` must pin every ontology the request
    actually references; the registry compares those pins with its own release
    metadata.  An :class:`OntologyTerm` here is only a *reference*: the registry
    projection is authoritative and a label/taxon mismatch is refused.
    """

    taxon_id: int
    cell_class: OntologyTerm | None
    anatomy: OntologyTerm | None
    strain_or_line: str | None
    evidence_scope: str
    ontology_versions: Mapping[str, str]

    def __post_init__(self) -> None:
        taxon = _taxon_id(self.taxon_id, "/taxon_id")
        cell = self.cell_class
        if cell is not None:
            if not isinstance(cell, OntologyTerm):
                _wrong(
                    "E-SCHEMA-001",
                    "/cell_class",
                    "an OntologyTerm or null",
                    type(cell).__name__,
                )
            if cell.ontology not in CELL_CLASS_ONTOLOGIES:
                _wrong(
                    "E-SCHEMA-001",
                    "/cell_class/ontology",
                    f"a CL, CLO or internal scope term, not {cell.ontology}",
                    cell.ontology,
                    remedy="Uberon describes anatomy; it is not a cell type.",
                )
        anatomy = self.anatomy
        if anatomy is not None:
            if not isinstance(anatomy, OntologyTerm):
                _wrong(
                    "E-SCHEMA-001",
                    "/anatomy",
                    "an OntologyTerm or null",
                    type(anatomy).__name__,
                )
            if anatomy.ontology not in ANATOMY_ONTOLOGIES:
                _wrong(
                    "E-SCHEMA-001",
                    "/anatomy/ontology",
                    f"a Uberon anatomy term, not {anatomy.ontology}",
                    anatomy.ontology,
                    remedy="Only Uberon tissue terms may fill the anatomy slot.",
                )
        strain = _optional_text(self.strain_or_line, "/strain_or_line")
        evidence = _enum(self.evidence_scope, "/evidence_scope", EVIDENCE_SCOPES)
        versions = _mapping(self.ontology_versions, "/ontology_versions")
        resolved_versions: dict[str, str] = {}
        for key, value in versions.items():
            name = _ontology_name(key, "/ontology_versions")
            resolved_versions[name] = _text(
                value, "/ontology_versions/" + name
            )
        object.__setattr__(self, "taxon_id", taxon)
        object.__setattr__(self, "cell_class", cell)
        object.__setattr__(self, "anatomy", anatomy)
        object.__setattr__(self, "strain_or_line", strain)
        object.__setattr__(self, "evidence_scope", evidence)
        object.__setattr__(self, "ontology_versions", resolved_versions)
        super().__post_init__()

    @property
    def referenced_ontologies(self) -> tuple[str, ...]:
        """Ontologies this request must pin explicitly, in canonical order."""

        referenced: set[str] = set()
        if self.cell_class is not None:
            referenced.add(self.cell_class.ontology)
        if self.anatomy is not None:
            referenced.add(self.anatomy.ontology)
        return tuple(name for name in ONTOLOGY_ORDER if name in referenced)

    @property
    def digest(self) -> str:
        return _content_digest(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": CELL_CONTEXT_SPEC_SCHEMA,
            "taxon_id": self.taxon_id,
            "cell_class": None if self.cell_class is None else self.cell_class.to_dict(),
            "anatomy": None if self.anatomy is None else self.anatomy.to_dict(),
            "strain_or_line": self.strain_or_line,
            "evidence_scope": self.evidence_scope,
            "ontology_versions": dict(self.ontology_versions),
        }

    @classmethod
    def from_dict(cls, value: Any) -> "CellContextSpec":
        payload = _mapping(value, "/spec", keys=_SPEC_KEYS)
        if payload["schema"] != CELL_CONTEXT_SPEC_SCHEMA:
            _wrong(
                "E-SCHEMA-001",
                "/spec/schema",
                CELL_CONTEXT_SPEC_SCHEMA,
                payload["schema"],
            )
        cell = payload["cell_class"]
        anatomy = payload["anatomy"]
        return cls(
            taxon_id=payload["taxon_id"],
            cell_class=None if cell is None else _term_from_dict(cell, "/cell_class"),
            anatomy=None if anatomy is None else _term_from_dict(anatomy, "/anatomy"),
            strain_or_line=payload["strain_or_line"],
            evidence_scope=payload["evidence_scope"],
            ontology_versions=payload["ontology_versions"],
        )


# ---------------------------------------------------------------------------
# Refusals, scope and superclass retrieval closure


@dataclass(frozen=True)
class ContextRefusal(FrozenSpec):
    """One machine-readable Stage L context refusal."""

    code: str
    path: str
    detail: str

    def __post_init__(self) -> None:
        code = _text(self.code, "/code")
        if code not in REFUSAL_ORDER:
            _wrong("E-SCHEMA-001", "/code", f"one of {list(REFUSAL_CODES)}", code)
        path = _text(self.path, "/path")
        if not path.startswith("/"):
            _wrong("E-SCHEMA-001", "/path", "a JSON pointer path", path)
        detail = _text(self.detail, "/detail")
        object.__setattr__(self, "code", code)
        object.__setattr__(self, "path", path)
        object.__setattr__(self, "detail", detail)
        super().__post_init__()

    @property
    def sort_key(self) -> tuple[int, str, str]:
        return (REFUSAL_ORDER[self.code], self.path, self.detail)

    @property
    def digest(self) -> str:
        return _content_digest(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "path": self.path, "detail": self.detail}


def _refusal_sort_key(refusal: ContextRefusal) -> tuple[int, str, str]:
    return refusal.sort_key


@dataclass(frozen=True)
class SuperclassMatch(FrozenSpec):
    """One retrieval-closure match returned by a superclass query.

    ``matched_via_superclass`` is ``false`` for the requested term and ``true``
    for every term added by parent/child expansion.  ``executable`` is always
    ``false``: Stage L never inherits executability through a hierarchy edge.
    """

    ontology: str
    term_id: str
    label: str
    parent_id: str | None
    matched_via_superclass: bool
    executable: bool = False

    def __post_init__(self) -> None:
        ontology = _ontology_name(self.ontology, "/ontology")
        term_id = _term_id(self.term_id, "/term_id", ontology)
        label = _text(self.label, "/label")
        parent = _optional_text(self.parent_id, "/parent_id")
        if parent is not None:
            parent = _term_id(parent, "/parent_id", ontology)
        matched = _boolean(self.matched_via_superclass, "/matched_via_superclass")
        executable = _boolean(self.executable, "/executable")
        if executable:
            _wrong(
                "E-SCHEMA-001",
                "/executable",
                "False (Stage L never inherits executability)",
                executable,
            )
        if matched and parent is None:
            _wrong(
                "E-REF-001",
                "/matched_via_superclass",
                "a superclass match with a parent link",
                None,
            )
        object.__setattr__(self, "ontology", ontology)
        object.__setattr__(self, "term_id", term_id)
        object.__setattr__(self, "label", label)
        object.__setattr__(self, "parent_id", parent)
        object.__setattr__(self, "matched_via_superclass", matched)
        object.__setattr__(self, "executable", executable)
        super().__post_init__()

    @classmethod
    def from_term(cls, term: OntologyTerm, *, matched_via_superclass: bool) -> "SuperclassMatch":
        return cls(
            ontology=term.ontology,
            term_id=term.term_id,
            label=term.label,
            parent_id=term.parent_id,
            matched_via_superclass=matched_via_superclass,
            executable=False,
        )

    @property
    def digest(self) -> str:
        return _content_digest(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "ontology": self.ontology,
            "term_id": self.term_id,
            "label": self.label,
            "parent_id": self.parent_id,
            "matched_via_superclass": self.matched_via_superclass,
            "executable": self.executable,
        }


@dataclass(frozen=True)
class ContextScope(FrozenSpec):
    """The validated (or partially resolved) scope of one context request."""

    taxon_id: int
    cell_class: str | None
    cell_class_ontology: str | None
    cell_class_mapping: str | None
    anatomy: str | None
    anatomy_ontology: str | None
    strain_or_line: str | None
    schema_only: bool
    superclass_queried: bool
    matched_via_superclass: bool
    expanded_cell_class_ids: tuple[str, ...]
    ontology_versions: Mapping[str, str]

    def __post_init__(self) -> None:
        taxon = _taxon_id(self.taxon_id, "/taxon_id")
        cell = _optional_text(self.cell_class, "/cell_class")
        cell_ontology = _optional_text(self.cell_class_ontology, "/cell_class_ontology")
        mapping = _optional_text(self.cell_class_mapping, "/cell_class_mapping")
        if cell is None:
            if cell_ontology is not None or mapping is not None:
                _wrong(
                    "E-SCHEMA-001",
                    "/cell_class",
                    "null cell_class with null ontology/mapping slots",
                    {"cell_class_ontology": cell_ontology, "mapping": mapping},
                )
        else:
            if cell_ontology is None:
                _wrong("E-SCHEMA-001", "/cell_class_ontology", "a cell-class ontology", None)
            cell_ontology = _ontology_name(cell_ontology, "/cell_class_ontology")
            if cell_ontology not in CELL_CLASS_ONTOLOGIES:
                _wrong(
                    "E-SCHEMA-001",
                    "/cell_class_ontology",
                    f"one of {list(CELL_CLASS_ONTOLOGIES)}",
                    cell_ontology,
                )
            cell = _term_id(cell, "/cell_class", cell_ontology)
            expected_mapping = (
                ONTOLOGY_MAPPING_UNRESOLVED
                if cell_ontology == ONTOLOGY_INTERNAL
                else ONTOLOGY_MAPPING_RESOLVED
            )
            if mapping != expected_mapping:
                _wrong(
                    "E-REF-001",
                    "/cell_class_mapping",
                    expected_mapping,
                    mapping,
                    remedy="Internal scope IDs stay unresolved; no CL accession is invented.",
                )
            mapping = expected_mapping
        anatomy = _optional_text(self.anatomy, "/anatomy")
        anatomy_ontology = _optional_text(self.anatomy_ontology, "/anatomy_ontology")
        if anatomy is None:
            if anatomy_ontology is not None:
                _wrong(
                    "E-SCHEMA-001",
                    "/anatomy",
                    "null anatomy with a null ontology slot",
                    anatomy_ontology,
                )
        else:
            if anatomy_ontology != ONTOLOGY_UBERON:
                _wrong(
                    "E-SCHEMA-001",
                    "/anatomy_ontology",
                    ONTOLOGY_UBERON,
                    anatomy_ontology,
                )
            anatomy = _term_id(anatomy, "/anatomy", ONTOLOGY_UBERON)
        strain = _optional_text(self.strain_or_line, "/strain_or_line")
        schema_only = _boolean(self.schema_only, "/schema_only")
        queried = _boolean(self.superclass_queried, "/superclass_queried")
        matched = _boolean(self.matched_via_superclass, "/matched_via_superclass")
        expanded = _text_tuple(
            self.expanded_cell_class_ids, "/expanded_cell_class_ids"
        )
        if tuple(sorted(expanded)) != expanded:
            _wrong(
                "E-SCHEMA-001",
                "/expanded_cell_class_ids",
                "canonically sorted term ids",
                list(expanded),
            )
        if matched != bool(expanded):
            _wrong(
                "E-REF-001",
                "/matched_via_superclass",
                "true exactly when the retrieval closure expanded",
                {"matched_via_superclass": matched, "expanded": list(expanded)},
            )
        if expanded and cell is None:
            _wrong(
                "E-REF-001",
                "/expanded_cell_class_ids",
                "an empty expansion without a cell class",
                list(expanded),
            )
        versions = _mapping(self.ontology_versions, "/ontology_versions")
        resolved_versions: dict[str, str] = {}
        for key, value in versions.items():
            name = _ontology_name(key, "/ontology_versions")
            resolved_versions[name] = _text(value, "/ontology_versions/" + name)
        object.__setattr__(self, "taxon_id", taxon)
        object.__setattr__(self, "cell_class", cell)
        object.__setattr__(self, "cell_class_ontology", cell_ontology)
        object.__setattr__(self, "cell_class_mapping", mapping)
        object.__setattr__(self, "anatomy", anatomy)
        object.__setattr__(self, "anatomy_ontology", anatomy_ontology)
        object.__setattr__(self, "strain_or_line", strain)
        object.__setattr__(self, "schema_only", schema_only)
        object.__setattr__(self, "superclass_queried", queried)
        object.__setattr__(self, "matched_via_superclass", matched)
        object.__setattr__(self, "expanded_cell_class_ids", expanded)
        object.__setattr__(self, "ontology_versions", resolved_versions)
        super().__post_init__()

    @property
    def digest(self) -> str:
        return _content_digest(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "taxon_id": self.taxon_id,
            "cell_class": self.cell_class,
            "cell_class_ontology": self.cell_class_ontology,
            "cell_class_mapping": self.cell_class_mapping,
            "anatomy": self.anatomy,
            "anatomy_ontology": self.anatomy_ontology,
            "strain_or_line": self.strain_or_line,
            "schema_only": self.schema_only,
            "superclass_queried": self.superclass_queried,
            "matched_via_superclass": self.matched_via_superclass,
            "expanded_cell_class_ids": list(self.expanded_cell_class_ids),
            "ontology_versions": dict(self.ontology_versions),
        }


@dataclass(frozen=True)
class ContextResolution(FrozenSpec):
    """Frozen Stage L-3 validation result (design §5/§6).

    ``resolve_context`` performs input validation only.  Every readiness flag
    stays ``false``, ``evidence_admitted`` stays ``false`` and
    ``executable`` stays ``false`` even when a superclass query widens the
    retrieval closure; nothing in this object is inherited by a child/parent
    class or by a downstream Stage H/I/K entry point.
    """

    schema: str
    spec: CellContextSpec
    status: str
    refusals: tuple[ContextRefusal, ...]
    context_scope: ContextScope
    evidence_scope: str
    readiness: Mapping[str, bool]
    superclass_matches: tuple[SuperclassMatch, ...]
    unresolved_term_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.schema != CONTEXT_RESOLUTION_SCHEMA:
            _wrong("E-SCHEMA-001", "/schema", CONTEXT_RESOLUTION_SCHEMA, self.schema)
        spec = self.spec
        if not isinstance(spec, CellContextSpec):
            _wrong("E-SCHEMA-001", "/spec", "a CellContextSpec", type(spec).__name__)
        status = _enum(self.status, "/status", STATUS_VALUES)
        refusals = tuple(self.refusals)
        for refusal in refusals:
            if not isinstance(refusal, ContextRefusal):
                _wrong(
                    "E-SCHEMA-001",
                    "/refusals",
                    "ContextRefusal entries",
                    type(refusal).__name__,
                )
        if refusals != tuple(sorted(refusals, key=_refusal_sort_key)):
            _wrong(
                "E-SCHEMA-001",
                "/refusals",
                "refusals in canonical code/path order",
                [refusal.code for refusal in refusals],
            )
        seen: set[tuple[str, str]] = set()
        for refusal in refusals:
            key = (refusal.code, refusal.path)
            if key in seen:
                _wrong("E-SCHEMA-001", "/refusals", "unique refusal code/path pairs", key)
            seen.add(key)
        codes = {refusal.code for refusal in refusals}
        unknown_codes = codes - {REFUSAL_UNKNOWN_ONTOLOGY_TERM}
        if status in (STATUS_VALID, STATUS_SCHEMA_ONLY):
            if refusals:
                _wrong(
                    "E-REF-001",
                    "/refusals",
                    "an empty refusal set for a non-refused context",
                    [refusal.code for refusal in refusals],
                )
        elif status == STATUS_UNRESOLVED:
            if not codes or unknown_codes:
                _wrong(
                    "E-REF-001",
                    "/refusals",
                    "only UNKNOWN_ONTOLOGY_TERM refusals for an unresolved context",
                    sorted(codes),
                )
        else:  # STATUS_REFUSED
            if not refusals or not unknown_codes:
                _wrong(
                    "E-REF-001",
                    "/refusals",
                    "at least one hard refusal for a refused context",
                    sorted(codes),
                )
        scope = self.context_scope
        if not isinstance(scope, ContextScope):
            _wrong(
                "E-SCHEMA-001",
                "/context_scope",
                "a ContextScope",
                type(scope).__name__,
            )
        if scope.taxon_id != spec.taxon_id:
            _wrong(
                "E-REF-001",
                "/context_scope/taxon_id",
                spec.taxon_id,
                scope.taxon_id,
            )
        evidence = _enum(self.evidence_scope, "/evidence_scope", EVIDENCE_SCOPES)
        if evidence != spec.evidence_scope:
            _wrong(
                "E-REF-001",
                "/evidence_scope",
                "the requested evidence scope (never upgraded)",
                evidence,
            )
        readiness = _mapping(self.readiness, "/readiness")
        if set(readiness) != set(READINESS_KEYS):
            _wrong(
                "E-SCHEMA-001",
                "/readiness",
                f"exactly the keys {list(READINESS_KEYS)}",
                sorted(readiness),
            )
        for key in READINESS_KEYS:
            if readiness[key] is not False:
                _wrong(
                    "E-REF-001",
                    "/readiness/" + key,
                    "False (Stage L readiness never opens)",
                    readiness[key],
                )
        matches = tuple(self.superclass_matches)
        for match in matches:
            if not isinstance(match, SuperclassMatch):
                _wrong(
                    "E-SCHEMA-001",
                    "/superclass_matches",
                    "SuperclassMatch entries",
                    type(match).__name__,
                )
        if matches:
            primary = matches[0]
            if primary.matched_via_superclass:
                _wrong(
                    "E-REF-001",
                    "/superclass_matches/0/matched_via_superclass",
                    "False for the requested term",
                    True,
                )
            if scope.cell_class is None or primary.term_id != scope.cell_class:
                _wrong(
                    "E-REF-001",
                    "/superclass_matches/0",
                    "the resolved requested cell class",
                    primary.term_id,
                )
            if primary.ontology != scope.cell_class_ontology:
                _wrong(
                    "E-REF-001",
                    "/superclass_matches/0/ontology",
                    scope.cell_class_ontology,
                    primary.ontology,
                )
            expanded = tuple(match.term_id for match in matches[1:])
            if any(not match.matched_via_superclass for match in matches[1:]):
                _wrong(
                    "E-REF-001",
                    "/superclass_matches",
                    "matched_via_superclass=true for every expanded term",
                    [match.term_id for match in matches[1:]],
                )
            if any(match.ontology != primary.ontology for match in matches):
                _wrong(
                    "E-REF-001",
                    "/superclass_matches",
                    "one ontology for the retrieval closure",
                    sorted({match.ontology for match in matches}),
                )
            if expanded != scope.expanded_cell_class_ids:
                _wrong(
                    "E-REF-001",
                    "/superclass_matches",
                    list(scope.expanded_cell_class_ids),
                    list(expanded),
                )
        elif scope.expanded_cell_class_ids:
            _wrong(
                "E-REF-001",
                "/superclass_matches",
                "a match entry for every expanded term",
                list(scope.expanded_cell_class_ids),
            )
        unresolved = _text_tuple(
            self.unresolved_term_ids, "/unresolved_term_ids"
        )
        if tuple(sorted(unresolved)) != unresolved:
            _wrong(
                "E-SCHEMA-001",
                "/unresolved_term_ids",
                "canonically sorted term ids",
                list(unresolved),
            )
        has_unknown = REFUSAL_UNKNOWN_ONTOLOGY_TERM in codes
        if status == STATUS_UNRESOLVED and not unresolved:
            _wrong(
                "E-REF-001",
                "/unresolved_term_ids",
                "the requested unknown term ids",
                list(unresolved),
            )
        if has_unknown != bool(unresolved):
            _wrong(
                "E-REF-001",
                "/unresolved_term_ids",
                "term ids exactly when an UNKNOWN_ONTOLOGY_TERM refusal is present",
                {"has_unknown": has_unknown, "unresolved": list(unresolved)},
            )
        if scope.schema_only != (status == STATUS_SCHEMA_ONLY):
            _wrong(
                "E-REF-001",
                "/context_scope/schema_only",
                status == STATUS_SCHEMA_ONLY,
                scope.schema_only,
            )
        if status in (STATUS_REFUSED, STATUS_UNRESOLVED):
            if matches or scope.expanded_cell_class_ids:
                _wrong(
                    "E-REF-001",
                    "/superclass_matches",
                    "no retrieval expansion for a refused/unresolved context",
                    [match.term_id for match in matches],
                )
        if status == STATUS_SCHEMA_ONLY:
            if spec.taxon_id != HUMAN_TAXON_ID:
                _wrong(
                    "E-REF-001",
                    "/status",
                    "schema_only only for the human schema skeleton",
                    spec.taxon_id,
                )
            if spec.evidence_scope != EVIDENCE_CATALOG_ONLY:
                _wrong(
                    "E-REF-001",
                    "/evidence_scope",
                    EVIDENCE_CATALOG_ONLY,
                    spec.evidence_scope,
                )
            if _is_specific_cl(scope.cell_class_ontology, scope.cell_class):
                _wrong(
                    "E-REF-001",
                    "/context_scope/cell_class",
                    "no specific CL term on a schema-only context",
                    scope.cell_class,
                )
        elif status == STATUS_VALID:
            if spec.taxon_id == HUMAN_TAXON_ID:
                if spec.evidence_scope != EVIDENCE_CATALOG_ONLY:
                    _wrong(
                        "E-REF-001",
                        "/evidence_scope",
                        EVIDENCE_CATALOG_ONLY,
                        spec.evidence_scope,
                    )
                if not _is_specific_cl(scope.cell_class_ontology, scope.cell_class):
                    _wrong(
                        "E-REF-001",
                        "/context_scope/cell_class",
                        "a specific CL term for a valid human context",
                        scope.cell_class,
                    )
            elif scope.cell_class is None:
                _wrong(
                    "E-REF-001",
                    "/context_scope/cell_class",
                    "a yeast cell scope for a valid yeast context",
                    None,
                )
        object.__setattr__(self, "schema", self.schema)
        object.__setattr__(self, "spec", spec)
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "refusals", refusals)
        object.__setattr__(self, "context_scope", scope)
        object.__setattr__(self, "evidence_scope", evidence)
        object.__setattr__(self, "readiness", readiness)
        object.__setattr__(self, "superclass_matches", matches)
        object.__setattr__(self, "unresolved_term_ids", unresolved)
        super().__post_init__()

    @property
    def refusal_codes(self) -> tuple[str, ...]:
        return tuple(refusal.code for refusal in self.refusals)

    @property
    def matched_via_superclass(self) -> bool:
        return self.context_scope.matched_via_superclass

    @property
    def executable(self) -> bool:
        """Stage L resolutions are never executable."""

        return False

    @property
    def evidence_admitted(self) -> bool:
        """Stage L resolutions never admit evidence."""

        return False

    @property
    def digest(self) -> str:
        return _content_digest(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "spec": self.spec.to_dict(),
            "status": self.status,
            "refusals": [refusal.to_dict() for refusal in self.refusals],
            "context_scope": self.context_scope.to_dict(),
            "evidence_scope": self.evidence_scope,
            "ontology_versions": dict(self.spec.ontology_versions),
            "readiness": {key: self.readiness[key] for key in READINESS_KEYS},
            "superclass_matches": [match.to_dict() for match in self.superclass_matches],
            "unresolved_term_ids": list(self.unresolved_term_ids),
            "matched_via_superclass": self.context_scope.matched_via_superclass,
            "evidence_admitted": False,
            "executable": False,
        }


class ContextExecutabilityError(RuntimeError):
    """Raised when a caller tries to execute a Stage L context resolution."""


def _closed_readiness() -> dict[str, bool]:
    return {key: False for key in READINESS_KEYS}


def audit_executability(resolution: ContextResolution) -> Mapping[str, Any]:
    """Return a machine-readable audit proving the resolution stays closed."""

    if not isinstance(resolution, ContextResolution):
        _wrong(
            "E-SCHEMA-001",
            "/resolution",
            "a ContextResolution",
            type(resolution).__name__,
        )
    readiness = {key: resolution.readiness[key] for key in READINESS_KEYS}
    return {
        "schema": EXECUTABILITY_AUDIT_SCHEMA,
        "status": resolution.status,
        "executable": False,
        "evidence_admitted": False,
        "readiness": readiness,
        "open_readiness": sorted(key for key, value in readiness.items() if value),
        "superclass_matches_executable": [
            match.term_id for match in resolution.superclass_matches if match.executable
        ],
        "admissible_operations": [],
        "numeric_entry_available": False,
    }


def refuse_execution(
    resolution: ContextResolution, operation: Any = None, *args: Any, **kwargs: Any
) -> NoReturn:
    """Always refuse execution; ``operation`` is never called.

    Stage L provides discovery and explanation objects only (design §6/§9).
    Any caller that supplies a numeric entry point receives
    :class:`ContextExecutabilityError` before the operation is touched.
    """

    if not isinstance(resolution, ContextResolution):
        _wrong(
            "E-SCHEMA-001",
            "/resolution",
            "a ContextResolution",
            type(resolution).__name__,
        )
    if operation is not None and not callable(operation):
        _wrong("E-SCHEMA-001", "/operation", "a callable or None", type(operation).__name__)
    raise ContextExecutabilityError(
        "Stage L context resolutions are never executable: "
        f"status={resolution.status!r}, "
        f"readiness_open={sorted(key for key, value in resolution.readiness.items() if value)}, "
        "and superclass expansion does not inherit executability"
    )


# ---------------------------------------------------------------------------
# Ontology projection registry


@dataclass(frozen=True)
class OntologySource(FrozenSpec):
    """Pinned metadata of one ontology projection source (design §2.3)."""

    ontology: str
    version: str
    license_id: str
    attribution: str
    provenance: str
    terms_sha256: str
    term_count: int

    def __post_init__(self) -> None:
        ontology = _ontology_name(self.ontology, "/ontology")
        version = _text(self.version, "/version")
        license_id = _text(self.license_id, "/license_id")
        attribution = _text(self.attribution, "/attribution")
        provenance = _text(self.provenance, "/provenance")
        terms_sha256 = _sha256_text(self.terms_sha256, "/terms_sha256")
        term_count = _integer(self.term_count, "/term_count")
        object.__setattr__(self, "ontology", ontology)
        object.__setattr__(self, "version", version)
        object.__setattr__(self, "license_id", license_id)
        object.__setattr__(self, "attribution", attribution)
        object.__setattr__(self, "provenance", provenance)
        object.__setattr__(self, "terms_sha256", terms_sha256)
        object.__setattr__(self, "term_count", term_count)
        super().__post_init__()

    @property
    def digest(self) -> str:
        return _content_digest(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "ontology": self.ontology,
            "version": self.version,
            "license_id": self.license_id,
            "attribution": self.attribution,
            "provenance": self.provenance,
            "terms_sha256": self.terms_sha256,
            "term_count": self.term_count,
        }


def _term_order_key(term: OntologyTerm) -> tuple[int, str]:
    return (ONTOLOGY_ORDER.index(term.ontology), term.term_id)


def _ontology_terms_sha256(terms: Iterable[OntologyTerm]) -> str:
    payload = [term.to_dict() for term in terms]
    return _sha256_bytes(canonical_json(payload).encode("utf-8"))


@dataclass(frozen=True)
class OntologyRegistry(FrozenSpec):
    """A loaded, byte-verified Stage L ontology projection.

    The registry is the authoritative source for term identity: a
    :class:`CellContextSpec` carries only references, and a caller cannot widen
    a taxon scope or relabel a term by editing the embedded
    :class:`OntologyTerm` (that is ``ONTOLOGY_TERM_MISMATCH``).
    """

    schema: str
    fixture_id: str
    fixture_version: str
    sources: tuple[OntologySource, ...]
    terms: tuple[OntologyTerm, ...]
    file_digests: Mapping[str, str]
    base_dir: Path

    def __post_init__(self) -> None:
        if self.schema != ONTOLOGY_PROJECTION_SCHEMA:
            _wrong("E-SCHEMA-001", "/schema", ONTOLOGY_PROJECTION_SCHEMA, self.schema)
        fixture_id = _text(self.fixture_id, "/fixture_id")
        fixture_version = _text(self.fixture_version, "/fixture_version")
        sources = tuple(self.sources)
        for source in sources:
            if not isinstance(source, OntologySource):
                _wrong(
                    "E-SCHEMA-001",
                    "/sources",
                    "OntologySource entries",
                    type(source).__name__,
                )
        if tuple(source.ontology for source in sources) != ONTOLOGY_ORDER:
            _wrong(
                "E-SCHEMA-001",
                "/sources",
                f"one source per ontology in {list(ONTOLOGY_ORDER)}",
                [source.ontology for source in sources],
            )
        terms = tuple(self.terms)
        for term in terms:
            if not isinstance(term, OntologyTerm):
                _wrong(
                    "E-SCHEMA-001",
                    "/terms",
                    "OntologyTerm entries",
                    type(term).__name__,
                )
        canonical = tuple(sorted(terms, key=_term_order_key))
        if canonical != terms:
            _wrong(
                "E-SCHEMA-001",
                "/terms",
                "terms in canonical (ontology, term_id) order",
                [term.term_id for term in terms],
            )
        seen_keys: set[tuple[str, str]] = set()
        seen_ids: set[str] = set()
        for term in terms:
            key = (term.ontology, term.term_id)
            if key in seen_keys or term.term_id in seen_ids:
                _wrong("E-REF-001", "/terms", "unique stable term identifiers", term.term_id)
            seen_keys.add(key)
            seen_ids.add(term.term_id)
        by_ontology: dict[str, list[OntologyTerm]] = {name: [] for name in ONTOLOGY_ORDER}
        for term in terms:
            by_ontology[term.ontology].append(term)
            if term.parent_id is None:
                continue
            parent = _lookup_tuple(terms, term.ontology, term.parent_id)
            if parent is None:
                _wrong(
                    "E-REF-001",
                    "/terms/" + term.term_id + "/parent_id",
                    "a declared parent term in the same ontology",
                    term.parent_id,
                )
        for source in sources:
            ontology_terms = tuple(by_ontology[source.ontology])
            if len(ontology_terms) != source.term_count:
                _wrong(
                    "E-SERIAL-001",
                    "/sources/" + source.ontology + "/term_count",
                    len(ontology_terms),
                    source.term_count,
                )
            if _ontology_terms_sha256(ontology_terms) != source.terms_sha256:
                _wrong(
                    "E-SERIAL-001",
                    "/sources/" + source.ontology + "/terms_sha256",
                    "the declared projection digest",
                    source.terms_sha256,
                )
        _reject_hierarchy_cycles(terms)
        digests = _mapping(self.file_digests, "/file_digests")
        if set(digests) != set(FIXTURE_DATA_FILES):
            _wrong(
                "E-SCHEMA-001",
                "/file_digests",
                f"exactly the keys {list(FIXTURE_DATA_FILES)}",
                sorted(digests),
            )
        resolved_digests: dict[str, str] = {}
        for name in sorted(digests):
            resolved_digests[name] = _sha256_text(digests[name], "/file_digests/" + name)
        base_dir = self.base_dir
        if not isinstance(base_dir, Path):
            _wrong("E-SCHEMA-001", "/base_dir", "a Path", type(base_dir).__name__)
        object.__setattr__(self, "fixture_id", fixture_id)
        object.__setattr__(self, "fixture_version", fixture_version)
        object.__setattr__(self, "sources", sources)
        object.__setattr__(self, "terms", terms)
        object.__setattr__(self, "file_digests", resolved_digests)
        object.__setattr__(self, "base_dir", Path(base_dir))
        super().__post_init__()

    # -- pinned metadata ---------------------------------------------------

    @property
    def versions(self) -> Mapping[str, str]:
        return FrozenMap({source.ontology: source.version for source in self.sources})

    @property
    def license_ids(self) -> Mapping[str, str]:
        return FrozenMap({source.ontology: source.license_id for source in self.sources})

    @property
    def attributions(self) -> Mapping[str, str]:
        return FrozenMap({source.ontology: source.attribution for source in self.sources})

    # -- term lookup -------------------------------------------------------

    def lookup(self, ontology: str, term_id: str) -> OntologyTerm | None:
        """Return the projected term, or ``None`` when it is not declared."""

        ontology = _ontology_name(ontology, "/ontology")
        term_id = _term_id(term_id, "/term_id", ontology)
        return _lookup_tuple(self.terms, ontology, term_id)

    def term(self, term_id: str) -> OntologyTerm | None:
        """Return a term by stable identifier across the projection."""

        term_id = _any_term_id(term_id, "/term_id")
        for term in self.terms:
            if term.term_id == term_id:
                return term
        return None

    def children(self, term_id: str) -> tuple[OntologyTerm, ...]:
        parent = self._require_term(term_id)
        return tuple(term for term in self.terms if term.parent_id == parent.term_id)

    def ancestors(self, term_id: str) -> tuple[OntologyTerm, ...]:
        """Return the parent chain nearest-first (never includes ``term_id``)."""

        term = self._require_term(term_id)
        chain: list[OntologyTerm] = []
        seen = {term.term_id}
        current = term
        for _ in range(MAX_HIERARCHY_DEPTH):
            if current.parent_id is None:
                return tuple(chain)
            parent = _lookup_tuple(self.terms, current.ontology, current.parent_id)
            if parent is None:  # pragma: no cover - registry construction rejects this
                return tuple(chain)
            if parent.term_id in seen:  # pragma: no cover - cycles are rejected
                return tuple(chain)
            seen.add(parent.term_id)
            chain.append(parent)
            current = parent
        return tuple(chain)

    def descendants(self, term_id: str) -> tuple[OntologyTerm, ...]:
        """Return the descendant closure in deterministic breadth-first order."""

        self._require_term(term_id)
        discovered: list[OntologyTerm] = []
        seen = {term_id}
        frontier: tuple[str, ...] = (term_id,)
        for _ in range(MAX_HIERARCHY_DEPTH):
            next_frontier: list[str] = []
            for parent_id in frontier:
                for child in self.children(parent_id):
                    if child.term_id in seen:
                        continue
                    seen.add(child.term_id)
                    discovered.append(child)
                    next_frontier.append(child.term_id)
            if not next_frontier:
                break
            frontier = tuple(next_frontier)
        return tuple(discovered)

    def expansion(self, term_id: str) -> tuple[SuperclassMatch, ...]:
        """Return the retrieval closure of a cell-class scope.

        The requested term comes first with ``matched_via_superclass=false``;
        every descendant follows with ``matched_via_superclass=true``.
        """

        term = self._require_term(term_id)
        matches = [SuperclassMatch.from_term(term, matched_via_superclass=False)]
        matches.extend(
            SuperclassMatch.from_term(child, matched_via_superclass=True)
            for child in self.descendants(term.term_id)
        )
        return tuple(matches)

    def _require_term(self, term_id: str) -> OntologyTerm:
        term = self.term(term_id)
        if term is None:
            _wrong("E-REF-001", "/term_id", "a declared ontology term", term_id)
        return term

    # -- serialization -----------------------------------------------------

    @property
    def digest(self) -> str:
        return _content_digest(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "fixture_id": self.fixture_id,
            "fixture_version": self.fixture_version,
            "sources": [source.to_dict() for source in self.sources],
            "terms": [term.to_dict() for term in self.terms],
            "file_digests": dict(sorted(self.file_digests.items())),
        }


def _lookup_tuple(
    terms: Sequence[OntologyTerm], ontology: str, term_id: str
) -> OntologyTerm | None:
    for term in terms:
        if term.ontology == ontology and term.term_id == term_id:
            return term
    return None


def _reject_hierarchy_cycles(terms: Sequence[OntologyTerm]) -> None:
    parents = {(term.ontology, term.term_id): term.parent_id for term in terms}
    for term in terms:
        path = {term.term_id}
        current = term.parent_id
        depth = 0
        while current is not None:
            depth += 1
            if depth > MAX_HIERARCHY_DEPTH:
                _wrong(
                    "E-REF-001",
                    "/terms/" + term.term_id + "/parent_id",
                    "an acyclic parent hierarchy",
                    "depth limit exceeded",
                )
            if current in path:
                _wrong(
                    "E-REF-001",
                    "/terms/" + term.term_id + "/parent_id",
                    "an acyclic parent hierarchy",
                    current,
                )
            path.add(current)
            current = parents.get((term.ontology, current))


# ---------------------------------------------------------------------------
# Context validation helpers


def _is_specific_cl(ontology: str | None, term_id: str | None) -> bool:
    """Whether a term is a specific CL cell type (design §5 human schema rule).

    ``CL:0000000`` is the non-specific schema placeholder named by the design,
    so only a different CL term counts as a specific cell type.  Evidence-scope
    checks use the resolved projection term, never a caller-supplied string.
    """

    if ontology != ONTOLOGY_CL or term_id is None:
        return False
    if term_id == CL_SCHEMA_PLACEHOLDER:
        return False
    return True


def _is_fungal_or_yeast_scope(term: OntologyTerm, registry: OntologyRegistry) -> bool:
    """Whether a term belongs to the pilot fungal/yeast superclass scope."""

    if term.ontology == ONTOLOGY_INTERNAL:
        if term.term_id in (FUNGAL_CELL_SCOPE, YEAST_CELL_SCOPE):
            return True
        return any(
            ancestor.term_id in (FUNGAL_CELL_SCOPE, YEAST_CELL_SCOPE)
            for ancestor in registry.ancestors(term.term_id)
        )
    return any(
        ancestor.term_id == FUNGAL_CELL_SCOPE for ancestor in registry.ancestors(term.term_id)
    )


def _classify_strain_or_line(
    value: str | None, registry: OntologyRegistry
) -> tuple[OntologyTerm | None, bool, str | None]:
    """Classify ``strain_or_line`` as a CLO line term, an ambiguity or unknown ID.

    Returns ``(line_term, ambiguous, unresolved_term_id)``.  A plain strain or
    line name that is not an ontology identifier stays a free-text annotation.
    """

    if value is None:
        return None, False, None
    text = value.strip()
    if _TERM_ID_PATTERNS[ONTOLOGY_CLO].fullmatch(text) is not None:
        term = registry.lookup(ONTOLOGY_CLO, text)
        if term is None:
            return None, False, text
        return term, False, None
    if _TERM_ID_PATTERNS[ONTOLOGY_CL].fullmatch(text) is not None:
        term = registry.lookup(ONTOLOGY_CL, text)
        if term is None:
            return None, False, text
        return term, False, None
    folded = _fold(text)
    label_matches = [
        term
        for term in registry.terms
        if term.ontology == ONTOLOGY_CLO and _fold(term.label) == folded
    ]
    if len(label_matches) == 1:
        return label_matches[0], False, None
    if len(label_matches) > 1:
        return None, True, None
    return None, False, None


def _resolved_cell_scope(
    cell: OntologyTerm | None,
) -> tuple[str | None, str | None, str | None]:
    if cell is None:
        return None, None, None
    mapping = (
        ONTOLOGY_MAPPING_UNRESOLVED
        if cell.ontology == ONTOLOGY_INTERNAL
        else ONTOLOGY_MAPPING_RESOLVED
    )
    return cell.term_id, cell.ontology, mapping


def _resolution(
    *,
    spec: CellContextSpec,
    status: str,
    refusals: Sequence[ContextRefusal],
    cell: OntologyTerm | None,
    anatomy: OntologyTerm | None,
    schema_only: bool,
    superclass_queried: bool,
    superclass_matches: Sequence[SuperclassMatch],
    unresolved_term_ids: Sequence[str],
) -> ContextResolution:
    cell_id, cell_ontology, cell_mapping = _resolved_cell_scope(cell)
    expanded = tuple(
        match.term_id for match in superclass_matches if match.matched_via_superclass
    )
    scope = ContextScope(
        taxon_id=spec.taxon_id,
        cell_class=cell_id,
        cell_class_ontology=cell_ontology,
        cell_class_mapping=cell_mapping,
        anatomy=None if anatomy is None else anatomy.term_id,
        anatomy_ontology=None if anatomy is None else anatomy.ontology,
        strain_or_line=spec.strain_or_line,
        schema_only=schema_only,
        superclass_queried=superclass_queried,
        matched_via_superclass=bool(expanded),
        expanded_cell_class_ids=expanded,
        ontology_versions=spec.ontology_versions,
    )
    return ContextResolution(
        schema=CONTEXT_RESOLUTION_SCHEMA,
        spec=spec,
        status=status,
        refusals=tuple(sorted(refusals, key=_refusal_sort_key)),
        context_scope=scope,
        evidence_scope=spec.evidence_scope,
        readiness=_closed_readiness(),
        superclass_matches=tuple(superclass_matches),
        unresolved_term_ids=tuple(sorted(set(unresolved_term_ids))),
    )


def resolve_context(
    spec: CellContextSpec,
    registry: OntologyRegistry,
    *,
    include_subclasses: bool = False,
) -> ContextResolution:
    """Validate one frozen context request against one ontology projection.

    Validation only: no network, no database, no evidence query, no execution.
    ``include_subclasses`` widens *retrieval* through the hierarchy and marks
    every added term with ``matched_via_superclass=true``; it never inherits
    evidence or executability.
    """

    if not isinstance(spec, CellContextSpec):
        _wrong("E-SCHEMA-001", "/spec", "a CellContextSpec", type(spec).__name__)
    if not isinstance(registry, OntologyRegistry):
        _wrong(
            "E-SCHEMA-001",
            "/registry",
            "an OntologyRegistry",
            type(registry).__name__,
        )
    if not isinstance(include_subclasses, bool):
        _wrong(
            "E-SCHEMA-001",
            "/include_subclasses",
            "a boolean",
            type(include_subclasses).__name__,
        )

    refusals: list[ContextRefusal] = []
    refusal_keys: set[tuple[str, str]] = set()

    def refuse(code: str, path: str, detail: str) -> None:
        key = (code, path)
        if key in refusal_keys:
            return
        refusal_keys.add(key)
        refusals.append(ContextRefusal(code=code, path=path, detail=detail))

    unresolved: list[str] = []

    cell = (
        None
        if spec.cell_class is None
        else registry.lookup(spec.cell_class.ontology, spec.cell_class.term_id)
    )
    anatomy = (
        None
        if spec.anatomy is None
        else registry.lookup(spec.anatomy.ontology, spec.anatomy.term_id)
    )
    line, line_ambiguous, line_unresolved = _classify_strain_or_line(
        spec.strain_or_line, registry
    )

    # 1. Term identity: the frozen projection is authoritative; never trust a
    #    caller-supplied label/taxon scope and never invent a missing term.
    if spec.cell_class is not None:
        if cell is None:
            unresolved.append(spec.cell_class.term_id)
            refuse(
                REFUSAL_UNKNOWN_ONTOLOGY_TERM,
                "/cell_class/term_id",
                f"cell class {spec.cell_class.term_id} is not declared in the pinned projection",
            )
        elif cell != spec.cell_class:
            refuse(
                REFUSAL_ONTOLOGY_TERM_MISMATCH,
                "/cell_class",
                f"embedded cell class does not match the pinned projection for {cell.term_id}",
            )
    if spec.anatomy is not None:
        if anatomy is None:
            unresolved.append(spec.anatomy.term_id)
            refuse(
                REFUSAL_UNKNOWN_ONTOLOGY_TERM,
                "/anatomy/term_id",
                f"anatomy {spec.anatomy.term_id} is not declared in the pinned projection",
            )
        elif anatomy != spec.anatomy:
            refuse(
                REFUSAL_ONTOLOGY_TERM_MISMATCH,
                "/anatomy",
                f"embedded anatomy does not match the pinned projection for {anatomy.term_id}",
            )
    if line_unresolved is not None:
        unresolved.append(line_unresolved)
        refuse(
            REFUSAL_UNKNOWN_ONTOLOGY_TERM,
            "/strain_or_line",
            f"cell-line identifier {line_unresolved} is not declared in the pinned projection",
        )
    if line_ambiguous:
        refuse(
            REFUSAL_AMBIGUOUS_CELL_CONTEXT,
            "/strain_or_line",
            "more than one CLO cell-line label matches strain_or_line",
        )

    # 2. Explicit ontology version pins for every referenced ontology.
    referenced = set(spec.referenced_ontologies)
    if spec.cell_class is not None:
        referenced.add(spec.cell_class.ontology)
    if line is not None:
        referenced.add(line.ontology)
    for ontology in ONTOLOGY_ORDER:
        if ontology not in referenced:
            continue
        pinned = registry.versions.get(ontology)
        if ontology not in spec.ontology_versions:
            refuse(
                REFUSAL_ONTOLOGY_VERSION_MISSING,
                "/ontology_versions",
                f"{ontology} is referenced but its version is not pinned",
            )
        elif pinned is None:  # pragma: no cover - the registry pins every ontology
            refuse(
                REFUSAL_ONTOLOGY_VERSION_MISSING,
                "/ontology_versions/" + ontology,
                f"the projection does not pin a {ontology} version",
            )
        elif spec.ontology_versions[ontology] != pinned:
            refuse(
                REFUSAL_ONTOLOGY_VERSION_MISMATCH,
                "/ontology_versions/" + ontology,
                f"{ontology} pin {spec.ontology_versions[ontology]!r} != projection "
                f"version {pinned!r}",
            )

    # 3. Taxon compatibility.  A cell class or cell line must match the context
    #    species; Uberon anatomy only applies to the human schema.
    if cell is not None and cell.taxon_scope not in (None, spec.taxon_id):
        refuse(
            REFUSAL_CONTEXT_TAXON_MISMATCH,
            "/cell_class/taxon_scope",
            f"cell class {cell.term_id} is scoped to taxon {cell.taxon_scope}, "
            f"not {spec.taxon_id}",
        )
    if line is not None and line.taxon_scope not in (None, spec.taxon_id):
        refuse(
            REFUSAL_CONTEXT_TAXON_MISMATCH,
            "/strain_or_line",
            f"cell line {line.term_id} is scoped to taxon {line.taxon_scope}, "
            f"not {spec.taxon_id}",
        )
    if anatomy is not None:
        if spec.taxon_id != HUMAN_TAXON_ID:
            refuse(
                REFUSAL_ANATOMY_TAXON_MISMATCH,
                "/anatomy",
                "Uberon anatomy is only admitted for the human schema (9606)",
            )
        elif anatomy.taxon_scope not in (None, HUMAN_TAXON_ID):
            refuse(
                REFUSAL_ANATOMY_TAXON_MISMATCH,
                "/anatomy/taxon_scope",
                f"anatomy {anatomy.term_id} is scoped to taxon {anatomy.taxon_scope}, "
                f"not {HUMAN_TAXON_ID}",
            )

    # 4. CL vs CLO: a cell type and a cell line are different materials and
    #    require an explicit relation, which the frozen spec does not carry.
    if line is not None and cell is not None:
        if cell.ontology == ONTOLOGY_CL:
            refuse(
                REFUSAL_AMBIGUOUS_CELL_CONTEXT,
                "/strain_or_line",
                f"CL cell type {cell.term_id} and CLO cell line {line.term_id} "
                "are different materials without an explicit relation",
            )
        elif cell.ontology == ONTOLOGY_CLO and cell.term_id != line.term_id:
            refuse(
                REFUSAL_AMBIGUOUS_CELL_CONTEXT,
                "/strain_or_line",
                f"two different CLO cell lines: {cell.term_id} and {line.term_id}",
            )

    # 5. Yeast requests must declare the pilot fungal/yeast scope; the species
    #    constraint is enforced by taxon ID, never by name.  An unknown cell
    #    class stays explicitly unresolved instead of adding a scope refusal.
    if spec.taxon_id == YEAST_TAXON_ID and not (
        spec.cell_class is not None and cell is None
    ):
        if cell is None:
            refuse(
                REFUSAL_YEAST_SCOPE_REQUIRED,
                "/cell_class",
                "a yeast context requires the fungal/yeast cell scope",
            )
        elif not _is_fungal_or_yeast_scope(cell, registry):
            refuse(
                REFUSAL_YEAST_SCOPE_REQUIRED,
                "/cell_class",
                f"cell class {cell.term_id} is not in the pilot fungal/yeast scope",
            )

    # 6. Human evidence.  Phase 1 admits no human cell evidence and a human
    #    context request needs a specific CL term before evidence is even
    #    considered (design §5).  An unknown term stays unresolved instead.
    if (
        spec.taxon_id == HUMAN_TAXON_ID
        and spec.evidence_scope == EVIDENCE_SGD
        and not (spec.cell_class is not None and cell is None)
    ):
        if cell is None or not _is_specific_cl(cell.ontology, cell.term_id):
            refuse(
                REFUSAL_HUMAN_EVIDENCE_WITHOUT_SPECIFIC_CL,
                "/cell_class",
                "human evidence requires a specific CL cell type, not a schema placeholder",
            )
        else:
            refuse(
                REFUSAL_HUMAN_EVIDENCE_UNSUPPORTED,
                "/evidence_scope",
                "human cell evidence is not admitted in Stage L phase 1",
            )

    codes = {refusal.code for refusal in refusals}
    hard = codes - {REFUSAL_UNKNOWN_ONTOLOGY_TERM}
    if hard:
        status = STATUS_REFUSED
    elif REFUSAL_UNKNOWN_ONTOLOGY_TERM in codes:
        status = STATUS_UNRESOLVED
    elif spec.taxon_id == HUMAN_TAXON_ID and not _is_specific_cl(
        scope_ontology(cell), None if cell is None else cell.term_id
    ):
        status = STATUS_SCHEMA_ONLY
    else:
        status = STATUS_VALID

    matches: tuple[SuperclassMatch, ...] = ()
    if (
        include_subclasses
        and status in (STATUS_VALID, STATUS_SCHEMA_ONLY)
        and cell is not None
    ):
        matches = registry.expansion(cell.term_id)

    return _resolution(
        spec=spec,
        status=status,
        refusals=refusals,
        cell=cell,
        anatomy=anatomy,
        schema_only=status == STATUS_SCHEMA_ONLY,
        superclass_queried=include_subclasses,
        superclass_matches=matches,
        unresolved_term_ids=unresolved,
    )


def scope_ontology(cell: OntologyTerm | None) -> str | None:
    return None if cell is None else cell.ontology


def resolve_contexts(
    specs: Sequence[CellContextSpec],
    registry: OntologyRegistry,
    *,
    include_subclasses: bool = False,
) -> tuple[ContextResolution, ...]:
    """Validate several contexts that must belong to one species.

    Design §5: one request may name only one species.  A mixed 9606/4932 batch
    is refused as ``CROSS_SPECIES_CONTEXT`` and must be split into independent
    contexts before it is queried again.
    """

    if not isinstance(registry, OntologyRegistry):
        _wrong(
            "E-SCHEMA-001",
            "/registry",
            "an OntologyRegistry",
            type(registry).__name__,
        )
    if not isinstance(include_subclasses, bool):
        _wrong(
            "E-SCHEMA-001",
            "/include_subclasses",
            "a boolean",
            type(include_subclasses).__name__,
        )
    if isinstance(specs, (str, bytes)) or not isinstance(specs, Sequence):
        _wrong("E-SCHEMA-001", "/specs", "an array of CellContextSpec", type(specs).__name__)
    batch = tuple(specs)
    if not batch:
        _wrong("E-SCHEMA-001", "/specs", "a non-empty array", 0)
    for spec in batch:
        if not isinstance(spec, CellContextSpec):
            _wrong("E-SCHEMA-001", "/specs", "CellContextSpec entries", type(spec).__name__)
    taxa = tuple(sorted({spec.taxon_id for spec in batch}))
    if len(taxa) > 1:
        refusal = ContextRefusal(
            code=REFUSAL_CROSS_SPECIES_CONTEXT,
            path="/taxon_id",
            detail=f"one request may name one species only; split taxa {list(taxa)}",
        )
        resolutions = []
        for spec in batch:
            cell = (
                None
                if spec.cell_class is None
                else registry.lookup(spec.cell_class.ontology, spec.cell_class.term_id)
            )
            anatomy = (
                None
                if spec.anatomy is None
                else registry.lookup(spec.anatomy.ontology, spec.anatomy.term_id)
            )
            resolutions.append(
                _resolution(
                    spec=spec,
                    status=STATUS_REFUSED,
                    refusals=(refusal,),
                    cell=cell,
                    anatomy=anatomy,
                    schema_only=False,
                    superclass_queried=include_subclasses,
                    superclass_matches=(),
                    unresolved_term_ids=(),
                )
            )
        return tuple(resolutions)
    return tuple(
        resolve_context(spec, registry, include_subclasses=include_subclasses)
        for spec in batch
    )


# ---------------------------------------------------------------------------
# Committed synthetic ontology projection fixture


def _fixture_terms() -> tuple[OntologyTerm, ...]:
    """Return the deterministic self-authored fixture terms.

    Identifiers in the synthetic ``9xxxxxx`` range (and the internal
    ``CYTOWEAVE:`` scope IDs) are fixture placeholders, not real accessions.
    ``CL:0000000`` is used only as the non-specific schema placeholder named by
    the design.  Term list order is canonical ``(ontology, term_id)``.
    """

    terms = (
        OntologyTerm(
            ontology=ONTOLOGY_CL,
            term_id=CL_SCHEMA_PLACEHOLDER,
            label="cell (non-specific schema placeholder)",
            parent_id=None,
            taxon_scope=HUMAN_TAXON_ID,
        ),
        OntologyTerm(
            ontology=ONTOLOGY_CL,
            term_id="CL:9000001",
            label="synthetic human epithelial cell",
            parent_id=CL_SCHEMA_PLACEHOLDER,
            taxon_scope=HUMAN_TAXON_ID,
        ),
        OntologyTerm(
            ontology=ONTOLOGY_CL,
            term_id="CL:9000002",
            label="synthetic human T cell",
            parent_id=CL_SCHEMA_PLACEHOLDER,
            taxon_scope=HUMAN_TAXON_ID,
        ),
        OntologyTerm(
            ontology=ONTOLOGY_CLO,
            term_id="CLO:9000001",
            label="synthetic human epithelial cell line",
            parent_id=None,
            taxon_scope=HUMAN_TAXON_ID,
        ),
        OntologyTerm(
            ontology=ONTOLOGY_CLO,
            term_id="CLO:9000002",
            label="synthetic human T cell line",
            parent_id=None,
            taxon_scope=HUMAN_TAXON_ID,
        ),
        OntologyTerm(
            ontology=ONTOLOGY_UBERON,
            term_id="UBERON:9000001",
            label="synthetic human tissue",
            parent_id=None,
            taxon_scope=HUMAN_TAXON_ID,
        ),
        OntologyTerm(
            ontology=ONTOLOGY_UBERON,
            term_id="UBERON:9000002",
            label="synthetic non-human anatomical term",
            parent_id=None,
            taxon_scope=YEAST_TAXON_ID,
        ),
        OntologyTerm(
            ontology=ONTOLOGY_INTERNAL,
            term_id=FUNGAL_CELL_SCOPE,
            label="fungal cell",
            parent_id=None,
            taxon_scope=YEAST_TAXON_ID,
        ),
        OntologyTerm(
            ontology=ONTOLOGY_INTERNAL,
            term_id=YEAST_CELL_SCOPE,
            label="yeast cell",
            parent_id=FUNGAL_CELL_SCOPE,
            taxon_scope=YEAST_TAXON_ID,
        ),
        OntologyTerm(
            ontology=ONTOLOGY_INTERNAL,
            term_id=GENERIC_EUKARYOTIC_SCOPE,
            label="generic eukaryotic cell",
            parent_id=None,
            taxon_scope=YEAST_TAXON_ID,
        ),
    )
    return tuple(sorted(terms, key=_term_order_key))


_FIXTURE_README = """# Stage L-3 ontology projection fixture

Self-authored, deterministic, CC0-1.0 metadata fixture for the Stage L-3 cell
context and superclass registry
(design `docs/design/stage-l-pathway-catalog-and-cell-superclasses.md` §2.3, §5).

This fixture lets offline CI exercise the ontology projection loader and the
`CellContextSpec` validation rules without downloading or redistributing a Cell
Ontology (CL), Uberon or Cell Line Ontology (CLO) release.  No real ontology
release bytes are present and the fixture is not a curated biological resource.

## Synthetic identifiers

CL, CLO and Uberon term identifiers in `terms.json` use a reserved synthetic
`9xxxxxx` range, except `CL:0000000`, which is used only as the non-specific
schema placeholder named by the design.  They are fixture placeholders and must
never be read as real accessions or used as biological evidence.

`CYTOWEAVE:fungal_cell` and `CYTOWEAVE:yeast_cell` are internally named
Cytoweave scope identifiers: CL has no reviewed fungal/yeast cell term in this
projection, so the pilot superclass stays `ontology_mapping=unresolved` instead
of fabricating a CL accession.  Translating it to a real ontology release
requires a reviewed L-1 source update and a schema/fixture version bump.

## Contents

* `terms.json` - 10 frozen CL/CLO/Uberon/internal terms with stable IDs,
  labels, parent links and taxon scopes.
* `manifest.json` - fixture identity, per-ontology version/license/attribution,
  term counts, SHA-256 of every member and the synthetic/offline claims.
* `README.md` - this file.

Fixture bytes are pinned by `tests/test_stage_l_context.py`; regenerate with
`cytoweave.stage_l_context.write_fixture()` and review the digest change.
"""


def _ontology_sources(
    terms: Sequence[OntologyTerm],
) -> tuple[OntologySource, ...]:
    by_ontology: dict[str, list[OntologyTerm]] = {name: [] for name in ONTOLOGY_ORDER}
    for term in terms:
        by_ontology[term.ontology].append(term)
    versions = {
        ONTOLOGY_CL: "cytoweave-synthetic-cl/1.0",
        ONTOLOGY_CLO: "cytoweave-synthetic-clo/1.0",
        ONTOLOGY_UBERON: "cytoweave-synthetic-uberon/1.0",
        ONTOLOGY_INTERNAL: "cytoweave-internal-scope/1",
    }
    attributions = {
        ONTOLOGY_CL: "Self-authored synthetic Stage L projection; no Cell Ontology release bytes.",
        ONTOLOGY_CLO: "Self-authored synthetic Stage L projection; no Cell Line Ontology release bytes.",
        ONTOLOGY_UBERON: "Self-authored synthetic Stage L projection; no Uberon release bytes.",
        ONTOLOGY_INTERNAL: "Internally named Cytoweave scope ids; not an ontology release.",
    }
    return tuple(
        OntologySource(
            ontology=name,
            version=versions[name],
            license_id=FIXTURE_LICENSE_ID,
            attribution=attributions[name],
            provenance="synthetic_fixture",
            terms_sha256=_ontology_terms_sha256(by_ontology[name]),
            term_count=len(by_ontology[name]),
        )
        for name in ONTOLOGY_ORDER
    )


def _fixture_counts(terms: Sequence[OntologyTerm]) -> dict[str, Any]:
    by_ontology = {name: 0 for name in ONTOLOGY_ORDER}
    parent_edges = 0
    for term in terms:
        by_ontology[term.ontology] += 1
        if term.parent_id is not None:
            parent_edges += 1
    return {
        "terms": len(terms),
        "parent_edges": parent_edges,
        "by_ontology": by_ontology,
    }


def build_fixture_payload(
    terms: Sequence[OntologyTerm] | None = None,
) -> dict[str, bytes]:
    """Return the complete deterministic fixture payload (name -> bytes)."""

    resolved_terms = _fixture_terms() if terms is None else tuple(terms)
    for term in resolved_terms:
        if not isinstance(term, OntologyTerm):
            _wrong("E-SCHEMA-001", "/terms", "OntologyTerm entries", type(term).__name__)
    canonical_terms = tuple(sorted(resolved_terms, key=_term_order_key))
    terms_bytes = _pretty_json(
        {
            "schema": ONTOLOGY_TERMS_SCHEMA,
            "terms": [term.to_dict() for term in canonical_terms],
        }
    )
    readme_bytes = _FIXTURE_README.encode("utf-8")
    file_payloads = {
        FIXTURE_README_FILE: readme_bytes,
        FIXTURE_TERMS_FILE: terms_bytes,
    }
    files = []
    for name in sorted(file_payloads):
        raw = file_payloads[name]
        files.append(
            {
                "path": name,
                "role": "documentation" if name == FIXTURE_README_FILE else "ontology_terms",
                "schema": None if name == FIXTURE_README_FILE else ONTOLOGY_TERMS_SCHEMA,
                "bytes": len(raw),
                "sha256": _sha256_bytes(raw),
            }
        )
    manifest = {
        "schema": ONTOLOGY_FIXTURE_SCHEMA,
        "fixture_id": FIXTURE_ID,
        "fixture_version": FIXTURE_VERSION,
        "created_at": CREATED_AT,
        "data_provenance": "self_authored_synthetic",
        "real_ontology_export": False,
        "fixture_license": FIXTURE_LICENSE_ID,
        "description": (
            "Self-authored synthetic Stage L-3 ontology projection for offline "
            "cell-context validation; no real ontology release bytes."
        ),
        "claims": dict(FIXTURE_CLAIMS),
        "ontologies": [source.to_dict() for source in _ontology_sources(canonical_terms)],
        "counts": _fixture_counts(canonical_terms),
        "files": files,
    }
    payload = dict(file_payloads)
    payload[FIXTURE_MANIFEST_FILE] = _pretty_json(manifest)
    return payload


def default_fixture_dir() -> Path:
    """Return the committed Stage L-3 fixture directory."""

    return Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "stage_l_context"


def fixture_digests(directory: str | Path | None = None) -> Mapping[str, str]:
    """Return the SHA-256 digest of every flat member of a fixture directory."""

    base = Path(directory) if directory is not None else default_fixture_dir()
    if not base.is_dir():
        _wrong("E-REF-001", "/fixture", "a readable fixture directory", base.name)
    digests: dict[str, str] = {}
    for item in sorted(base.iterdir()):
        if item.is_file():
            digests[item.name] = _sha256_bytes(_read_bytes(item))
    return digests


def write_fixture(
    directory: str | Path | None = None,
    *,
    terms: Sequence[OntologyTerm] | None = None,
) -> Mapping[str, str]:
    """Write the committed Stage L-3 fixture deterministically."""

    base = Path(directory) if directory is not None else default_fixture_dir()
    payload = build_fixture_payload(terms)
    base.mkdir(parents=True, exist_ok=True)
    for name in sorted(payload):
        (base / name).write_bytes(payload[name])
    return {name: _sha256_bytes(payload[name]) for name in sorted(payload)}


def check_fixture(directory: str | Path | None = None) -> Mapping[str, Any]:
    """Rebuild the fixture in memory and compare it byte-for-byte."""

    base = Path(directory) if directory is not None else default_fixture_dir()
    if not base.is_dir():
        _wrong("E-REF-001", "/fixture", "a readable fixture directory", base.name)
    expected = build_fixture_payload()
    actual_names = sorted(
        item.name for item in base.iterdir() if item.is_file()
    )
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
        raw = _read_bytes(path)
        if raw != expected[name]:
            differences.append(f"{name} bytes differ from the rebuilt fixture")
    files = {
        name: _sha256_bytes((base / name).read_bytes())
        for name in expected_names
        if (base / name).is_file()
    }
    return {
        "schema": ONTOLOGY_FIXTURE_CHECK_SCHEMA,
        "fixture_id": FIXTURE_ID,
        "fixture_version": FIXTURE_VERSION,
        "ok": not differences,
        "digest": stable_digest(files),
        "files": files,
        "differences": differences,
    }


def _load_json(path: Path) -> Any:
    raw = _read_bytes(path)
    if raw.startswith(b"\xef\xbb\xbf"):
        _wrong("E-SCHEMA-001", "/fixture/" + path.name, "UTF-8 without BOM", "BOM")
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        _wrong(
            "E-SCHEMA-001",
            "/fixture/" + path.name,
            "valid UTF-8 JSON",
            path.name,
        )


_MANIFEST_KEYS = frozenset(
    {
        "schema",
        "fixture_id",
        "fixture_version",
        "created_at",
        "data_provenance",
        "real_ontology_export",
        "fixture_license",
        "description",
        "claims",
        "ontologies",
        "counts",
        "files",
    }
)
_FILE_RECORD_KEYS = frozenset({"path", "role", "schema", "bytes", "sha256"})
_ONTOLOGY_RECORD_KEYS = frozenset(
    {
        "ontology",
        "version",
        "license_id",
        "attribution",
        "provenance",
        "terms_sha256",
        "term_count",
    }
)
_COUNT_KEYS = frozenset({"terms", "parent_edges", "by_ontology"})


def _validate_fixture_manifest(
    value: Any, base_dir: Path
) -> tuple[tuple[OntologyTerm, ...], tuple[OntologySource, ...], Mapping[str, str]]:
    manifest = _mapping(value, "/manifest", keys=_MANIFEST_KEYS)
    if manifest["schema"] != ONTOLOGY_FIXTURE_SCHEMA:
        _wrong(
            "E-SCHEMA-001",
            "/manifest/schema",
            ONTOLOGY_FIXTURE_SCHEMA,
            manifest["schema"],
        )
    if manifest["fixture_id"] != FIXTURE_ID:
        _wrong("E-REF-001", "/manifest/fixture_id", FIXTURE_ID, manifest["fixture_id"])
    if manifest["fixture_version"] != FIXTURE_VERSION:
        _wrong(
            "E-REF-001",
            "/manifest/fixture_version",
            FIXTURE_VERSION,
            manifest["fixture_version"],
        )
    created_at = _text(manifest["created_at"], "/manifest/created_at")
    if _ISO_DATE_TEXT.fullmatch(created_at) is None:
        _wrong(
            "E-SCHEMA-001",
            "/manifest/created_at",
            "an ISO-8601 date",
            created_at,
        )
    if manifest["data_provenance"] != "self_authored_synthetic":
        _wrong(
            "E-REF-001",
            "/manifest/data_provenance",
            "self_authored_synthetic",
            manifest["data_provenance"],
        )
    if manifest["real_ontology_export"] is not False:
        _wrong(
            "E-REF-001",
            "/manifest/real_ontology_export",
            "False (the repository fixture never redistributes a release)",
            manifest["real_ontology_export"],
        )
    if manifest["fixture_license"] != FIXTURE_LICENSE_ID:
        _wrong(
            "E-REF-001",
            "/manifest/fixture_license",
            FIXTURE_LICENSE_ID,
            manifest["fixture_license"],
        )
    _text(manifest["description"], "/manifest/description")
    claims = _mapping(manifest["claims"], "/manifest/claims")
    if set(claims) != set(FIXTURE_CLAIMS):
        _wrong(
            "E-SCHEMA-001",
            "/manifest/claims",
            f"exactly the keys {sorted(FIXTURE_CLAIMS)}",
            sorted(claims),
        )
    for name, expected in FIXTURE_CLAIMS.items():
        if claims[name] is not expected:
            _wrong(
                "E-REF-001",
                "/manifest/claims/" + name,
                expected,
                claims[name],
            )
    ontologies = _sequence(manifest["ontologies"], "/manifest/ontologies", nonempty=True)
    if len(ontologies) != len(ONTOLOGY_ORDER):
        _wrong(
            "E-SCHEMA-001",
            "/manifest/ontologies",
            f"one pinned source for each of {list(ONTOLOGY_ORDER)}",
            len(ontologies),
        )
    sources: list[OntologySource] = []
    for index, record in enumerate(ontologies):
        path = f"/manifest/ontologies/{index}"
        entry = _mapping(record, path, keys=_ONTOLOGY_RECORD_KEYS)
        sources.append(OntologySource(**entry))
    sources_tuple = tuple(sources)
    if tuple(source.ontology for source in sources_tuple) != ONTOLOGY_ORDER:
        _wrong(
            "E-SCHEMA-001",
            "/manifest/ontologies",
            f"one source per ontology in {list(ONTOLOGY_ORDER)}",
            [source.ontology for source in sources_tuple],
        )
    files = _sequence(manifest["files"], "/manifest/files", nonempty=True)
    records = []
    seen_paths: set[str] = set()
    for index, record in enumerate(files):
        path = f"/manifest/files/{index}"
        entry = _mapping(record, path, keys=_FILE_RECORD_KEYS)
        name = _text(entry["path"], path + "/path")
        if _RELATIVE_POSIX_PATH.fullmatch(name) is None:
            _wrong("E-SCHEMA-001", path + "/path", "a safe relative file name", name)
        if name in seen_paths:
            _wrong("E-SCHEMA-001", path + "/path", "unique fixture members", name)
        seen_paths.add(name)
        _text(entry["role"], path + "/role")
        if entry["schema"] is not None:
            _text(entry["schema"], path + "/schema")
        size = _integer(entry["bytes"], path + "/bytes")
        digest = _sha256_text(entry["sha256"], path + "/sha256")
        file_path = base_dir / name
        if not file_path.is_file():
            _wrong("E-REF-001", path + "/path", "a declared fixture member", name)
        expected_schema = (
            None
            if name == FIXTURE_README_FILE
            else ONTOLOGY_TERMS_SCHEMA
        )
        expected_role = (
            "documentation"
            if name == FIXTURE_README_FILE
            else "ontology_terms"
        )
        if entry["role"] != expected_role:
            _wrong(
                "E-REF-001",
                path + "/role",
                expected_role,
                entry["role"],
            )
        if entry["schema"] != expected_schema:
            _wrong(
                "E-REF-001",
                path + "/schema",
                expected_schema,
                entry["schema"],
            )
        raw = _read_bytes(file_path)
        if len(raw) != size:
            _wrong("E-SERIAL-001", path + "/bytes", len(raw), size)
        if _sha256_bytes(raw) != digest:
            _wrong("E-SERIAL-001", path + "/sha256", "byte-pinned fixture content", digest)
        records.append(entry)
    if set(seen_paths) != set(FIXTURE_DATA_FILES):
        _wrong(
            "E-SCHEMA-001",
            "/manifest/files",
            f"exactly the members {list(FIXTURE_DATA_FILES)}",
            sorted(seen_paths),
        )
    terms_payload = _mapping(
        _load_json(base_dir / FIXTURE_TERMS_FILE),
        "/terms",
        keys=frozenset({"schema", "terms"}),
    )
    if terms_payload["schema"] != ONTOLOGY_TERMS_SCHEMA:
        _wrong(
            "E-SCHEMA-001",
            "/terms/schema",
            ONTOLOGY_TERMS_SCHEMA,
            terms_payload["schema"],
        )
    raw_terms = _sequence(terms_payload["terms"], "/terms/terms", nonempty=True)
    terms = tuple(
        _term_from_dict(item, f"/terms/{index}") for index, item in enumerate(raw_terms)
    )
    canonical = tuple(sorted(terms, key=_term_order_key))
    if canonical != terms:
        _wrong(
            "E-SERIAL-001",
            "/terms/terms",
            "terms in canonical (ontology, term_id) order",
            [term.term_id for term in terms],
        )
    counts = _mapping(manifest["counts"], "/manifest/counts", keys=_COUNT_KEYS)
    expected_counts = _fixture_counts(terms)
    if counts["terms"] != expected_counts["terms"]:
        _wrong(
            "E-SERIAL-001",
            "/manifest/counts/terms",
            expected_counts["terms"],
            counts["terms"],
        )
    if counts["parent_edges"] != expected_counts["parent_edges"]:
        _wrong(
            "E-SERIAL-001",
            "/manifest/counts/parent_edges",
            expected_counts["parent_edges"],
            counts["parent_edges"],
        )
    by_ontology = _mapping(
        counts["by_ontology"],
        "/manifest/counts/by_ontology",
        keys=frozenset(ONTOLOGY_ORDER),
    )
    for name in ONTOLOGY_ORDER:
        declared = _integer(
            by_ontology[name], "/manifest/counts/by_ontology/" + name
        )
        if declared != expected_counts["by_ontology"][name]:
            _wrong(
                "E-SERIAL-001",
                "/manifest/counts/by_ontology/" + name,
                expected_counts["by_ontology"][name],
                declared,
            )
    return terms, sources_tuple, {
        FIXTURE_README_FILE: _sha256_text(
            next(record["sha256"] for record in records if record["path"] == FIXTURE_README_FILE),
            "/manifest/files",
        ),
        FIXTURE_TERMS_FILE: _sha256_text(
            next(record["sha256"] for record in records if record["path"] == FIXTURE_TERMS_FILE),
            "/manifest/files",
        ),
    }


def load_registry(directory: str | Path | None = None) -> OntologyRegistry:
    """Load and verify the committed Stage L-3 ontology projection.

    Offline and deterministic: only local fixture bytes are read.  The loader
    verifies the manifest schema, the per-ontology version/license/attribution
    pins, every file SHA-256, canonical term order, parent existence and
    hierarchy acyclicity; it rejects a tampered or incomplete fixture.
    """

    base = Path(directory) if directory is not None else default_fixture_dir()
    if not base.is_dir():
        _wrong("E-REF-001", "/fixture", "a readable fixture directory", base.name)
    actual = sorted(item.name for item in base.iterdir() if item.is_file())
    if set(actual) != set(FIXTURE_ALL_FILES):
        _wrong(
            "E-SCHEMA-001",
            "/fixture",
            f"exactly the fixture members {sorted(FIXTURE_ALL_FILES)}",
            actual,
        )
    terms, sources, file_digests = _validate_fixture_manifest(
        _load_json(base / FIXTURE_MANIFEST_FILE), base
    )
    return OntologyRegistry(
        schema=ONTOLOGY_PROJECTION_SCHEMA,
        fixture_id=FIXTURE_ID,
        fixture_version=FIXTURE_VERSION,
        sources=sources,
        terms=terms,
        file_digests=file_digests,
        base_dir=base,
    )


__all__ = [
    "ALLOWED_TAXA",
    "ANATOMY_ONTOLOGIES",
    "CELL_CLASS_ONTOLOGIES",
    "CELL_CONTEXT_SPEC_SCHEMA",
    "CL_SCHEMA_PLACEHOLDER",
    "CONTEXT_RESOLUTION_SCHEMA",
    "CREATED_AT",
    "CellContextSpec",
    "ContextExecutabilityError",
    "ContextRefusal",
    "ContextResolution",
    "ContextScope",
    "EVIDENCE_CATALOG_ONLY",
    "EVIDENCE_SCOPES",
    "EVIDENCE_SGD",
    "EXECUTABILITY_AUDIT_SCHEMA",
    "FIXTURE_CLAIMS",
    "FIXTURE_ID",
    "FIXTURE_LICENSE_ID",
    "FIXTURE_VERSION",
    "FUNGAL_CELL_SCOPE",
    "GENERIC_EUKARYOTIC_SCOPE",
    "HUMAN_TAXON_ID",
    "INTERNAL_SCOPE_IDS",
    "MAX_HIERARCHY_DEPTH",
    "ONTOLOGY_CL",
    "ONTOLOGY_CLO",
    "ONTOLOGY_FIXTURE_CHECK_SCHEMA",
    "ONTOLOGY_FIXTURE_SCHEMA",
    "ONTOLOGY_INTERNAL",
    "ONTOLOGY_MAPPING_RESOLVED",
    "ONTOLOGY_MAPPING_UNRESOLVED",
    "ONTOLOGY_NAMES",
    "ONTOLOGY_ORDER",
    "ONTOLOGY_PROJECTION_SCHEMA",
    "ONTOLOGY_TERMS_SCHEMA",
    "ONTOLOGY_UBERON",
    "OntologyRegistry",
    "OntologySource",
    "OntologyTerm",
    "READINESS_KEYS",
    "REFUSAL_AMBIGUOUS_CELL_CONTEXT",
    "REFUSAL_ANATOMY_TAXON_MISMATCH",
    "REFUSAL_CODES",
    "REFUSAL_CONTEXT_TAXON_MISMATCH",
    "REFUSAL_CROSS_SPECIES_CONTEXT",
    "REFUSAL_HUMAN_EVIDENCE_UNSUPPORTED",
    "REFUSAL_HUMAN_EVIDENCE_WITHOUT_SPECIFIC_CL",
    "REFUSAL_ONTOLOGY_TERM_MISMATCH",
    "REFUSAL_ONTOLOGY_VERSION_MISMATCH",
    "REFUSAL_ONTOLOGY_VERSION_MISSING",
    "REFUSAL_UNKNOWN_ONTOLOGY_TERM",
    "REFUSAL_YEAST_SCOPE_REQUIRED",
    "STATUS_REFUSED",
    "STATUS_SCHEMA_ONLY",
    "STATUS_UNRESOLVED",
    "STATUS_VALID",
    "STATUS_VALUES",
    "SuperclassMatch",
    "YEAST_CELL_SCOPE",
    "YEAST_TAXON_ID",
    "audit_executability",
    "build_fixture_payload",
    "check_fixture",
    "default_fixture_dir",
    "fixture_digests",
    "load_registry",
    "refuse_execution",
    "resolve_context",
    "resolve_contexts",
    "write_fixture",
]
