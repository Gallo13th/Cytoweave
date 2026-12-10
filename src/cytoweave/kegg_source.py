"""KEGG E4: synthetic CC0 structure fixture and local-only user bundles.

The adapter deliberately implements the narrowest useful slice of KEGG-style
pathway structure:

* a project-authored, CC0, KEGG-*like* synthetic bundle (no real KEGG data);
* a **local-only** user export directory whose ``manifest.json`` declares the
  release, license acknowledgment, and SHA-256/byte size of every documented
  TSV file.

The loader never opens a network connection, never writes to the bundle, and
never carries raw KEGG rows into a diagnostic or report: reports only reference
table aliases, release, digests and record identifiers.  Structure adaptation
never invents rate laws.  It requires exact entity mappings, an explicitly
chosen reaction direction, a single closed compartment and honest enzyme/EC
evidence, and it returns a ``PathwayModuleSpec`` that is *structure-ready but
not executable*: ``kinetic_overlay_required`` is true and ``simulate_ready`` is
false.  Binding an independent kinetic overlay is Stage H-3's contract and is
not accepted here.

Design authority: ``docs/design/stage-h-executable-pathways.md`` §4.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, NoReturn

from .errors import ContractError, ValidationReport, contract_fail
from .pathway import (
    EvidenceRecord,
    PathwayKind,
    PathwayModuleSpec,
    ProvenanceRecord,
    validate_pathway_module,
)
from .specs import EntitySpec, FrozenSpec, ModelBlock, ModelSpec, VariableSpec, stable_digest
from .units import UnitParseError, parse_unit


#: Versioned schema of a local bundle ``manifest.json``.
SCHEMA = "cytoweave.kegg.bundle/v1"
#: Versioned schema of the derived structural projection description.
PROJECTION_SCHEMA = "cytoweave.kegg.projection/v1"

BUNDLE_KINDS = ("synthetic_cc0", "local_user_export")
ENTITY_MAP_SOURCES = {
    "synthetic_cc0": "kegg_like_cc0",
    "local_user_export": "KEGG_local_user_export",
}
SOURCE_LABELS = {
    "synthetic_cc0": "kegg_like_cc0_synthetic_fixture",
    "local_user_export": "kegg_local_only_user_export",
}

REQUIRED_TABLES = (
    "pathway.tsv",
    "compound.tsv",
    "reaction.tsv",
    "participant.tsv",
    "enzyme.tsv",
    "entity_map.tsv",
)
OPTIONAL_TABLES = ("regulation.tsv",)

#: The documented local TSV contract.  Headers are exact and ordered.
TABLE_SCHEMAS: Mapping[str, tuple[str, tuple[str, ...]]] = {
    "pathway.tsv": (
        "cytoweave.kegg.table.pathway/v1",
        ("pathway_id", "name", "organism_code", "taxon_id"),
    ),
    "compound.tsv": (
        "cytoweave.kegg.table.compound/v1",
        ("compound_id", "name", "entity_kind", "compartment", "is_currency", "chebi_id"),
    ),
    "reaction.tsv": (
        "cytoweave.kegg.table.reaction/v1",
        (
            "reaction_id", "equation", "direction", "compartments", "transport",
            "pathway_ids", "presence", "ec_numbers", "ko_ids", "glycan_ids",
            "drug_ids", "enzyme_scope",
        ),
    ),
    "participant.tsv": (
        "cytoweave.kegg.table.participant/v1",
        ("reaction_id", "side", "compound_id", "role", "coefficient"),
    ),
    "enzyme.tsv": (
        "cytoweave.kegg.table.enzyme/v1",
        ("reaction_id", "accession", "ec_number", "gene", "evidence", "review_status"),
    ),
    "entity_map.tsv": (
        "cytoweave.kegg.table.entity_map/v1",
        ("source_id", "canonical_id", "relation", "evidence"),
    ),
    "regulation.tsv": (
        "cytoweave.kegg.table.regulation/v1",
        ("reaction_id", "regulator_id", "mechanism", "evidence"),
    ),
}

ENTITY_KINDS = ("compound", "glycan", "drug", "ko")
PARTICIPANT_SIDES = ("reactant", "product")
PARTICIPANT_ROLES = ("substrate", "product", "cofactor", "currency")
DIRECTIONS = ("", "left-to-right", "right-to-left", "reversible")
CHOSEN_DIRECTIONS = ("left-to-right", "right-to-left")
PRESENCE_STATES = ("present", "not_detected", "absent")
ENZYME_SCOPES = ("", "evidence_only", "ec_to_single_enzyme")
REGULATION_MECHANISMS = ("inhibition", "activation", "expression")
EQUATION_ARROWS = ("<=>", "->", "<-")

IDENTIFIER = re.compile(r"[A-Za-z][A-Za-z0-9_.:-]{1,63}")
PATHWAY_ID = re.compile(r"[A-Za-z][A-Za-z0-9_.:-]{1,63}")
ORGANISM_CODE = re.compile(r"[a-z][a-z0-9_]{1,7}")
SHA256 = re.compile(r"[0-9a-f]{64}")
EC_NUMBER = re.compile(r"[1-9][0-9]*\.[0-9]+\.[0-9]+\.[0-9]+")
CHEBI_ID = re.compile(r"CHEBI:[1-9][0-9]*")
KO_ID = re.compile(r"K[0-9]{5}")
POSITIVE_INTEGER = re.compile(r"[1-9][0-9]*")
#: Loader-level token shape; semantic EC/KO classification happens in the adapter.
ENZYME_ACCESSION_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{1,63}")
#: Synthetic fixtures must not reuse real KEGG identifier namespaces.
REAL_KEGG_ENTITY = re.compile(r"[CGDR][0-9]{5}")
REAL_KEGG_PATHWAY = re.compile(r"(?:map|ko|[a-z]{3,4})[0-9]{5}")

MANIFEST_KEYS = frozenset({
    "schema", "release", "bundle_kind", "source", "retrieved_at",
    "contains_real_kegg_data", "license", "organism", "pathway_ids", "projection",
    "entity_map", "files", "notes",
})
LICENSE_KEYS = frozenset({"id", "acknowledged", "url"})
ORGANISM_KEYS = frozenset({"code", "name", "taxon_id"})
ENTITY_MAP_DECLARATION_KEYS = frozenset({"version", "source"})
FILE_KEYS = frozenset({"schema", "sha256", "bytes"})

_MODULE_PROJECTION = "cytoweave.kegg.snapshot/v1"

_fail = partial(contract_fail, stage="compile")


def _text(value: Any) -> str:
    return value if isinstance(value, str) and bool(value.strip()) else ""


def _identifier(value: Any, pattern: re.Pattern[str], path: str) -> str:
    text = _text(value)
    if not pattern.fullmatch(text):
        _fail("E-SCHEMA-001", path, pattern.pattern, value)
    return text


def _require_mapping(value: Any, path: str, expected: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _fail("E-SCHEMA-001", path, expected, type(value).__name__)
    return value


def _check_keys(value: Mapping[str, Any], allowed: frozenset[str], path: str) -> None:
    unknown = sorted(set(value) - allowed)
    if unknown:
        _fail("E-SCHEMA-001", path, f"only documented fields {sorted(allowed)}", tuple(unknown))


def _required_text(value: Mapping[str, Any], key: str, path: str) -> str:
    text = _text(value.get(key))
    if not text:
        _fail("E-SCHEMA-001", f"{path}/{key}", "non-empty string", value.get(key))
    return text


def _required_bool(value: Mapping[str, Any], key: str, path: str) -> bool:
    item = value.get(key)
    if not isinstance(item, bool):
        _fail("E-SCHEMA-001", f"{path}/{key}", "boolean", item)
    return item


def _optional_positive_integer(cell: str, path: str) -> int | None:
    if cell == "":
        return None
    if not POSITIVE_INTEGER.fullmatch(cell):
        _fail("E-SCHEMA-001", path, "positive integer or empty cell", cell)
    return int(cell)


def _strict_json(raw: bytes, path: str) -> Any:
    """Parse UTF-8 JSON while rejecting duplicate keys and non-finite numbers."""

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        _fail("E-SCHEMA-001", path, "UTF-8 JSON", type(error).__name__)

    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in items:
            if key in result:
                _fail("E-SCHEMA-001", f"{path}/{key}", "unique JSON object keys", "duplicate key")
            result[key] = value
        return result

    def constant(name: str) -> NoReturn:
        _fail("E-SCHEMA-001", path, "finite JSON numbers", name)

    def finite_float(value: str) -> float:
        number = float(value)
        if not math.isfinite(number):
            _fail("E-SCHEMA-001", path, "finite JSON numbers", value)
        return number

    try:
        return json.loads(
            text, object_pairs_hook=pairs, parse_constant=constant, parse_float=finite_float,
        )
    except json.JSONDecodeError as error:
        _fail("E-SCHEMA-001", path, "valid JSON object", f"invalid JSON at line {error.lineno}")


# ---------------------------------------------------------------------------
# Frozen structure objects


@dataclass(frozen=True)
class KeggFileRecord(FrozenSpec):
    """One documented local table pinned by SHA-256 and byte size."""

    alias: str
    sha256: str
    byte_size: int
    table_schema: str


@dataclass(frozen=True)
class KeggCompound(FrozenSpec):
    compound_id: str
    name: str
    entity_kind: str
    compartment: str
    is_currency: bool
    chebi_id: str | None


@dataclass(frozen=True)
class KeggEnzymeEvidence(FrozenSpec):
    """Many-to-many enzyme annotation; an EC number is never an enzyme ID."""

    reaction_id: str
    accession: str
    ec_number: str | None
    gene: str | None
    evidence: str
    review_status: str | None


@dataclass(frozen=True)
class KeggParticipant(FrozenSpec):
    compound_id: str
    name: str
    side: str
    role: str
    coefficient: int


@dataclass(frozen=True)
class KeggReaction(FrozenSpec):
    reaction_id: str
    equation: str
    direction: str
    compartments: tuple[str, ...]
    is_transport: bool
    pathway_ids: tuple[str, ...]
    presence: str
    participants: tuple[KeggParticipant, ...]
    enzymes: tuple[KeggEnzymeEvidence, ...]
    ec_numbers: tuple[str, ...]
    ko_ids: tuple[str, ...]
    glycan_ids: tuple[str, ...]
    drug_ids: tuple[str, ...]
    enzyme_scope: str

    @property
    def structure_digest(self) -> str:
        return stable_digest(self)


@dataclass(frozen=True)
class KeggPathway(FrozenSpec):
    pathway_id: str
    name: str
    organism_code: str
    taxon_id: int | None


@dataclass(frozen=True)
class KeggRegulationArc(FrozenSpec):
    """A KEGG/ KGML-like regulation arc: evidence only, never a reaction."""

    reaction_id: str
    regulator_id: str
    mechanism: str
    evidence: str


@dataclass(frozen=True)
class KeggEntityMapEntry(FrozenSpec):
    source_id: str
    canonical_id: str
    relation: str
    evidence: str


@dataclass(frozen=True)
class KeggEntityMapSpec(FrozenSpec):
    map_version: str
    source_release: str
    entries: tuple[KeggEntityMapEntry, ...]
    source: str

    def __post_init__(self) -> None:
        if any(not isinstance(item, KeggEntityMapEntry) for item in self.entries):
            _fail("E-SCHEMA-001", "/entity_map/entries", "KeggEntityMapEntry entries", self.entries)
        ordered = tuple(sorted(
            self.entries,
            key=lambda item: (item.source_id, item.canonical_id, item.relation, item.evidence),
        ))
        object.__setattr__(self, "entries", ordered)
        super().__post_init__()

    @property
    def map_digest(self) -> str:
        return stable_digest(self)


@dataclass(frozen=True)
class KeggSnapshot(FrozenSpec):
    """A byte-pinned local KEGG-like bundle, including only parsed structure."""

    schema: str
    bundle_kind: str
    release: str
    retrieved_at: str
    source_statement: str
    contains_real_kegg_data: bool
    license_id: str
    license_url: str
    organism_code: str
    organism_name: str
    taxon_id: int | None
    pathway_ids: tuple[str, ...]
    pathways: tuple[KeggPathway, ...]
    compounds: tuple[KeggCompound, ...]
    reactions: tuple[KeggReaction, ...]
    regulation_arcs: tuple[KeggRegulationArc, ...]
    entity_map: KeggEntityMapSpec
    source_files: Mapping[str, KeggFileRecord]
    snapshot_digest: str
    projection: str = _MODULE_PROJECTION


@dataclass(frozen=True)
class KeggExclusion(FrozenSpec):
    """A declared record deliberately kept outside the executable structure."""

    record_type: str
    record_id: str
    disposition: str
    reason: str


@dataclass(frozen=True)
class KeggConflict(FrozenSpec):
    """A source-data or mapping conflict; blocking conflicts prevent a module."""

    code: str
    path: str
    expected: Any
    actual: Any
    blocking: bool = True
    resolution: str = "unresolved"


@dataclass(frozen=True)
class KeggPathwayProjection(FrozenSpec):
    """Exact structural projection of a local bundle; contains no rate laws."""

    release: str
    bundle_kind: str
    snapshot_digest: str
    map_digest: str
    organism_code: str
    taxon_id: int | None
    pathway_ids: tuple[str, ...]
    reactions: tuple[KeggReaction, ...]
    compounds: tuple[KeggCompound, ...]
    canonical_by_compound: Mapping[str, str]
    regulation_evidence_only: tuple[KeggRegulationArc, ...]
    readiness: Mapping[str, bool]

    @property
    def projection_digest(self) -> str:
        return stable_digest(self)


@dataclass(frozen=True)
class KeggAdaptationReport(FrozenSpec):
    source: str
    bundle_kind: str
    release: str
    organism_code: str
    taxon_id: int | None
    snapshot_digest: str
    entity_map_digest: str
    module_digest: str | None
    projection_digest: str | None
    records_read: int
    records_adapted: int
    records_excluded: int
    conflicts: tuple[KeggConflict, ...]
    exclusions: tuple[KeggExclusion, ...]
    validation: ValidationReport
    readiness: Mapping[str, bool]
    kinetic_overlay_required: bool = True

    @property
    def blocking_conflicts(self) -> tuple[KeggConflict, ...]:
        return tuple(item for item in self.conflicts if item.blocking)

    @property
    def module_ready(self) -> bool:
        return self.readiness.get("module_ready", False)


@dataclass(frozen=True)
class KeggAdaptationResult(FrozenSpec):
    module: PathwayModuleSpec | None
    projection: KeggPathwayProjection | None
    report: KeggAdaptationReport


# ---------------------------------------------------------------------------
# Strict local table reader


def _table_rows(alias: str, raw: bytes, path: str) -> tuple[Mapping[str, str], ...]:
    _table_schema, columns = TABLE_SCHEMAS[alias]
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        _fail("E-SCHEMA-001", path, "UTF-8 TSV", type(error).__name__)
    if "\x00" in text:
        _fail("E-SCHEMA-001", path, "UTF-8 TSV without NUL bytes", "NUL byte present")
    if "\r" in text:
        _fail("E-SCHEMA-001", path, "LF line endings", "carriage return present")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    if not lines:
        _fail("E-SCHEMA-001", path, "header line and data rows", "empty table")
    header = tuple(lines[0].split("\t"))
    if header != columns:
        _fail("E-SCHEMA-001", path + "/header", columns, header)
    rows: list[Mapping[str, str]] = []
    for line_index, line in enumerate(lines[1:], start=1):
        line_path = f"{path}/{line_index}"
        if line == "":
            _fail("E-SCHEMA-001", line_path, "no blank data rows", "blank line")
        cells = line.split("\t")
        if len(cells) != len(header):
            _fail(
                "E-SCHEMA-001", line_path,
                f"{len(header)} tab-separated cells per documented header",
                len(cells),
            )
        for column, cell in zip(header, cells):
            if cell != cell.strip():
                _fail("E-SCHEMA-001", f"{line_path}/{column}", "cell without surrounding whitespace", "padded cell")
        if all(cell == "" for cell in cells):
            _fail("E-SCHEMA-001", line_path, "a non-empty declared record", "empty record")
        rows.append(dict(zip(header, cells)))
    if not rows and alias != "regulation.tsv":
        _fail("E-SCHEMA-001", path, "at least one declared record", "header-only table")
    return tuple(rows)


def _multi(
    cell: str, path: str, pattern: re.Pattern[str] = IDENTIFIER,
) -> tuple[str, ...]:
    if cell == "":
        return ()
    items = tuple(cell.split(";"))
    for item in items:
        if not item:
            _fail("E-SCHEMA-001", path, "non-empty ';'-separated values", cell)
        if not pattern.fullmatch(item):
            _fail("E-SCHEMA-001", path, pattern.pattern, item)
    if len(set(items)) != len(items):
        _fail("E-SOURCE-003", path, "unique declared values", items)
    return items


def _parse_equation(equation: str, path: str) -> tuple[str, tuple[tuple[str, int], ...], tuple[tuple[str, int], ...]]:
    found = [arrow for arrow in EQUATION_ARROWS if arrow in equation]
    if len(found) != 1:
        _fail("E-SCHEMA-001", path, "exactly one of '->', '<-', '<=>'", equation)
    arrow = found[0]
    left, right = equation.split(arrow)

    def side(text: str, side_path: str) -> tuple[tuple[str, int], ...]:
        tokens = []
        for raw_token in text.split(" + "):
            token = raw_token.strip()
            match = re.fullmatch(r"(?:([1-9][0-9]*) )?(.+)", token)
            if not token or match is None:
                _fail("E-SCHEMA-001", side_path, "participant token '(coefficient )?ID'", raw_token)
            coefficient = int(match.group(1)) if match.group(1) else 1
            identifier = match.group(2).strip()
            if not IDENTIFIER.fullmatch(identifier):
                _fail("E-SCHEMA-001", side_path, IDENTIFIER.pattern, identifier)
            tokens.append((identifier, coefficient))
        if len({item[0] for item in tokens}) != len(tokens):
            _fail("E-SOURCE-003", side_path, "unique declared participants", tokens)
        return tuple(sorted(tokens))

    return arrow, side(left, path + "/left"), side(right, path + "/right")


# ---------------------------------------------------------------------------
# Bundle loading (local-only, no network, no write-back)


def _load_manifest_files(
    directory: Path, files: Mapping[str, Any],
) -> tuple[dict[str, bytes], dict[str, KeggFileRecord]]:
    declared = set(files)
    missing_required = sorted(set(REQUIRED_TABLES) - declared)
    if missing_required:
        _fail("E-SCHEMA-001", "/files", "declared required tables", tuple(missing_required))
    unknown = sorted(declared - set(REQUIRED_TABLES) - set(OPTIONAL_TABLES))
    if unknown:
        _fail("E-SCHEMA-001", "/files", "documented table aliases", tuple(unknown))
    payloads: dict[str, bytes] = {}
    records: dict[str, KeggFileRecord] = {}
    for alias in sorted(declared):
        declaration = _require_mapping(files[alias], f"/files/{alias}", "file digest declaration")
        _check_keys(declaration, FILE_KEYS, f"/files/{alias}")
        if (
            not isinstance(alias, str)
            or alias != Path(alias).name
            or "\\" in alias
            or alias.startswith(".")
            or not alias.endswith(".tsv")
        ):
            _fail("E-SCHEMA-001", f"/files/{alias}", "bare documented table filename", alias)
        table_schema, _columns = TABLE_SCHEMAS[alias]
        if declaration.get("schema") != table_schema:
            _fail("E-SCHEMA-001", f"/files/{alias}/schema", table_schema, declaration.get("schema"))
        expected_sha = declaration.get("sha256")
        if not isinstance(expected_sha, str) or not SHA256.fullmatch(expected_sha):
            _fail("E-SCHEMA-001", f"/files/{alias}/sha256", "lowercase SHA-256", expected_sha)
        expected_bytes = declaration.get("bytes")
        if isinstance(expected_bytes, bool) or not isinstance(expected_bytes, int) or expected_bytes < 0:
            _fail("E-SCHEMA-001", f"/files/{alias}/bytes", "non-negative byte size", expected_bytes)
        file_path = directory / alias
        if not file_path.is_file():
            _fail("E-SOURCE-001", f"/files/{alias}", "declared local table file", "missing")
        payload = file_path.read_bytes()
        if len(payload) != expected_bytes:
            _fail("E-SOURCE-001", f"/files/{alias}/bytes", expected_bytes, len(payload))
        actual_sha = hashlib.sha256(payload).hexdigest()
        if actual_sha != expected_sha:
            _fail("E-SOURCE-001", f"/files/{alias}/sha256", expected_sha, actual_sha)
        payloads[alias] = payload
        records[alias] = KeggFileRecord(alias, expected_sha, expected_bytes, table_schema)
    entries = sorted(item.name for item in directory.iterdir())
    undeclared = sorted(set(entries) - declared - {"manifest.json"})
    if undeclared:
        _fail("E-SOURCE-003", "/files", "every local bundle file declared in the manifest", tuple(undeclared))
    return payloads, records


def _parse_manifest(
    manifest: Mapping[str, Any], expected_release: str,
) -> dict[str, Any]:
    if manifest.get("schema") != SCHEMA:
        _fail("E-SCHEMA-001", "/schema", SCHEMA, manifest.get("schema"))
    release = _required_text(manifest, "release", "")
    if release != expected_release:
        _fail("E-SOURCE-002", "/release", expected_release, release)
    bundle_kind = _required_text(manifest, "bundle_kind", "")
    if bundle_kind not in BUNDLE_KINDS:
        _fail("E-SOURCE-003", "/bundle_kind", BUNDLE_KINDS, bundle_kind)
    source_statement = _required_text(manifest, "source", "")
    retrieved_at = _required_text(manifest, "retrieved_at", "")
    contains_real = _required_bool(manifest, "contains_real_kegg_data", "")
    if manifest.get("projection") != PROJECTION_SCHEMA:
        _fail("E-SCHEMA-001", "/projection", PROJECTION_SCHEMA, manifest.get("projection"))

    license_declaration = _require_mapping(manifest.get("license"), "/license", "license declaration")
    _check_keys(license_declaration, LICENSE_KEYS, "/license")
    license_id = _required_text(license_declaration, "id", "/license")
    license_url = _required_text(license_declaration, "url", "/license")
    acknowledged = _required_bool(license_declaration, "acknowledged", "/license")
    if not acknowledged:
        _fail(
            "E-SOURCE-003", "/license/acknowledged",
            "explicit license acknowledgment before reading the bundle", acknowledged,
        )

    organism = _require_mapping(manifest.get("organism"), "/organism", "organism declaration")
    _check_keys(organism, ORGANISM_KEYS, "/organism")
    organism_code = _required_text(organism, "code", "/organism")
    if not ORGANISM_CODE.fullmatch(organism_code):
        _fail("E-SCHEMA-001", "/organism/code", ORGANISM_CODE.pattern, organism_code)
    organism_name = _required_text(organism, "name", "/organism")
    taxon_id = organism.get("taxon_id")
    if taxon_id is not None and (isinstance(taxon_id, bool) or not isinstance(taxon_id, int) or taxon_id < 1):
        _fail("E-SCHEMA-001", "/organism/taxon_id", "positive NCBI taxon ID or null", taxon_id)

    if bundle_kind == "synthetic_cc0":
        if license_id != "CC0-1.0":
            _fail("E-SOURCE-003", "/license/id", "CC0-1.0 for a project-authored synthetic bundle", license_id)
        if contains_real:
            _fail(
                "E-SOURCE-003", "/contains_real_kegg_data",
                "false for a project-authored synthetic bundle", contains_real,
            )
        if taxon_id is not None:
            _fail(
                "E-SOURCE-003", "/organism/taxon_id",
                "null for a synthetic fixture that must not impersonate a real organism", taxon_id,
            )
    else:
        if not license_id:
            _fail("E-SOURCE-003", "/license/id", "user-declared license identifier", license_id)
        if not contains_real:
            _fail(
                "E-SOURCE-003", "/contains_real_kegg_data",
                "true for a local user KEGG export", contains_real,
            )

    entity_map_declaration = _require_mapping(manifest.get("entity_map"), "/entity_map", "entity map declaration")
    _check_keys(entity_map_declaration, ENTITY_MAP_DECLARATION_KEYS, "/entity_map")
    map_version = _required_text(entity_map_declaration, "version", "/entity_map")
    map_source = _required_text(entity_map_declaration, "source", "/entity_map")
    if map_source != ENTITY_MAP_SOURCES[bundle_kind]:
        _fail(
            "E-SOURCE-002", "/entity_map/source",
            ENTITY_MAP_SOURCES[bundle_kind], map_source,
        )

    pathway_ids = manifest.get("pathway_ids")
    if not isinstance(pathway_ids, list) or not pathway_ids:
        _fail("E-SCHEMA-001", "/pathway_ids", "non-empty declared pathway ID array", pathway_ids)
    declared_pathways = []
    for index, pathway_id in enumerate(pathway_ids):
        declared_pathways.append(_identifier(pathway_id, PATHWAY_ID, f"/pathway_ids/{index}"))
    if len(set(declared_pathways)) != len(declared_pathways):
        _fail("E-SOURCE-003", "/pathway_ids", "unique declared pathway IDs", tuple(declared_pathways))

    notes = manifest.get("notes", [])
    if not isinstance(notes, list) or any(not _text(item) for item in notes):
        _fail("E-SCHEMA-001", "/notes", "array of non-empty notes", notes)

    files = _require_mapping(manifest.get("files"), "/files", "per-file digest declarations")
    if not files:
        _fail("E-SCHEMA-001", "/files", "non-empty per-file digest declarations", files)
    return {
        "release": release,
        "bundle_kind": bundle_kind,
        "source_statement": source_statement,
        "retrieved_at": retrieved_at,
        "contains_real_kegg_data": contains_real,
        "license_id": license_id,
        "license_url": license_url,
        "organism_code": organism_code,
        "organism_name": organism_name,
        "taxon_id": taxon_id,
        "pathway_ids": tuple(sorted(declared_pathways)),
        "map_version": map_version,
        "map_source": map_source,
        "files": files,
    }


def _build_snapshot(
    parsed: Mapping[str, Any],
    payloads: Mapping[str, bytes],
    file_records: Mapping[str, KeggFileRecord],
    digest: str,
) -> KeggSnapshot:
    tables = {
        alias: _table_rows(alias, payloads[alias], f"/{alias}")
        for alias in TABLE_SCHEMAS
        if alias in payloads
    }

    pathways = []
    for index, row in enumerate(tables["pathway.tsv"]):
        path = f"/pathway.tsv/{index}"
        pathways.append(KeggPathway(
            pathway_id=_identifier(row["pathway_id"], PATHWAY_ID, path + "/pathway_id"),
            name=_required_text(row, "name", path),
            organism_code=_required_text(row, "organism_code", path),
            taxon_id=_optional_positive_integer(row["taxon_id"], path + "/taxon_id"),
        ))
    pathway_ids = tuple(sorted(item.pathway_id for item in pathways))
    if len(set(pathway_ids)) != len(pathway_ids):
        _fail("E-SOURCE-003", "/pathway.tsv", "unique pathway records", pathway_ids)
    if pathway_ids != parsed["pathway_ids"]:
        _fail("E-REF-001", "/pathway.tsv", parsed["pathway_ids"], pathway_ids)
    for pathway in pathways:
        if pathway.organism_code != parsed["organism_code"]:
            _fail(
                "E-CONTEXT-001", f"/pathway.tsv/{pathway.pathway_id}/organism_code",
                parsed["organism_code"], pathway.organism_code,
            )
        if (
            parsed["taxon_id"] is not None
            and pathway.taxon_id is not None
            and pathway.taxon_id != parsed["taxon_id"]
        ):
            _fail(
                "E-CONTEXT-001", f"/pathway.tsv/{pathway.pathway_id}/taxon_id",
                parsed["taxon_id"], pathway.taxon_id,
            )

    compounds = []
    for index, row in enumerate(tables["compound.tsv"]):
        path = f"/compound.tsv/{index}"
        compound_id = _identifier(row["compound_id"], IDENTIFIER, path + "/compound_id")
        if parsed["bundle_kind"] == "synthetic_cc0" and REAL_KEGG_ENTITY.fullmatch(compound_id):
            _fail("E-SOURCE-003", path + "/compound_id", "synthetic identifier namespace", compound_id)
        entity_kind = row["entity_kind"]
        if entity_kind not in ENTITY_KINDS:
            _fail("E-SCHEMA-001", path + "/entity_kind", ENTITY_KINDS, entity_kind)
        compartment = _required_text(row, "compartment", path)
        if row["is_currency"] not in {"0", "1"}:
            _fail("E-SCHEMA-001", path + "/is_currency", "'0' or '1'", row["is_currency"])
        chebi_id = row["chebi_id"]
        if chebi_id:
            if not CHEBI_ID.fullmatch(chebi_id):
                _fail("E-SCHEMA-001", path + "/chebi_id", CHEBI_ID.pattern, chebi_id)
        compounds.append(KeggCompound(
            compound_id=compound_id,
            name=_required_text(row, "name", path),
            entity_kind=entity_kind,
            compartment=compartment,
            is_currency=row["is_currency"] == "1",
            chebi_id=chebi_id or None,
        ))
    compound_by_id = {item.compound_id: item for item in compounds}
    if len(compound_by_id) != len(compounds):
        _fail("E-SOURCE-003", "/compound.tsv", "unique compound records", len(compounds))

    participants: dict[str, list[KeggParticipant]] = {}
    participant_keys: set[tuple[str, str, str]] = set()
    for index, row in enumerate(tables["participant.tsv"]):
        path = f"/participant.tsv/{index}"
        reaction_id = _identifier(row["reaction_id"], IDENTIFIER, path + "/reaction_id")
        side = row["side"]
        if side not in PARTICIPANT_SIDES:
            _fail("E-SCHEMA-001", path + "/side", PARTICIPANT_SIDES, side)
        compound_id = _identifier(row["compound_id"], IDENTIFIER, path + "/compound_id")
        compound = compound_by_id.get(compound_id)
        if compound is None:
            _fail("E-REF-001", path + "/compound_id", "declared compound record", compound_id)
        role = row["role"]
        if role not in PARTICIPANT_ROLES:
            _fail("E-SCHEMA-001", path + "/role", PARTICIPANT_ROLES, role)
        coefficient = _optional_positive_integer(row["coefficient"], path + "/coefficient")
        if coefficient is None:
            _fail("E-SCHEMA-001", path + "/coefficient", "positive stoichiometric coefficient", row["coefficient"])
        key = (reaction_id, side, compound_id)
        if key in participant_keys:
            _fail("E-SOURCE-003", path, "unique participant declaration per reaction side", key)
        participant_keys.add(key)
        participants.setdefault(reaction_id, []).append(KeggParticipant(
            compound_id=compound_id,
            name=compound.name,
            side=side,
            role=role,
            coefficient=coefficient,
        ))

    enzymes: dict[str, list[KeggEnzymeEvidence]] = {}
    for index, row in enumerate(tables["enzyme.tsv"]):
        path = f"/enzyme.tsv/{index}"
        reaction_id = _identifier(row["reaction_id"], IDENTIFIER, path + "/reaction_id")
        accession = _identifier(row["accession"], ENZYME_ACCESSION_TOKEN, path + "/accession")
        ec_number = row["ec_number"]
        if ec_number and not EC_NUMBER.fullmatch(ec_number):
            _fail("E-SCHEMA-001", path + "/ec_number", EC_NUMBER.pattern, ec_number)
        enzymes.setdefault(reaction_id, []).append(KeggEnzymeEvidence(
            reaction_id=reaction_id,
            accession=accession,
            ec_number=ec_number or None,
            gene=row["gene"] or None,
            evidence=_required_text(row, "evidence", path),
            review_status=row["review_status"] or None,
        ))

    reactions = []
    for index, row in enumerate(tables["reaction.tsv"]):
        path = f"/reaction.tsv/{index}"
        reaction_id = _identifier(row["reaction_id"], IDENTIFIER, path + "/reaction_id")
        equation = _required_text(row, "equation", path)
        _parse_equation(equation, path + "/equation")
        direction = row["direction"]
        if direction not in DIRECTIONS:
            _fail("E-SCHEMA-001", path + "/direction", DIRECTIONS, direction)
        compartments = _multi(row["compartments"], path + "/compartments")
        if row["transport"] not in {"0", "1"}:
            _fail("E-SCHEMA-001", path + "/transport", "'0' or '1'", row["transport"])
        membership = _multi(row["pathway_ids"], path + "/pathway_ids")
        if not membership:
            _fail("E-REF-001", path + "/pathway_ids", "declared pathway membership", membership)
        missing = sorted(set(membership) - set(parsed["pathway_ids"]))
        if missing:
            _fail("E-REF-001", path + "/pathway_ids", "declared pathway records", tuple(missing))
        presence = row["presence"]
        if presence not in PRESENCE_STATES:
            _fail("E-SCHEMA-001", path + "/presence", PRESENCE_STATES, presence)
        ec_numbers = _multi(row["ec_numbers"], path + "/ec_numbers", EC_NUMBER)
        ko_ids = _multi(row["ko_ids"], path + "/ko_ids")
        for ko_id in ko_ids:
            if not KO_ID.fullmatch(ko_id):
                _fail("E-SCHEMA-001", path + "/ko_ids", KO_ID.pattern, ko_id)
        enzyme_scope = row["enzyme_scope"]
        if enzyme_scope not in ENZYME_SCOPES:
            _fail("E-SCHEMA-001", path + "/enzyme_scope", ENZYME_SCOPES, enzyme_scope)
        reactions.append(KeggReaction(
            reaction_id=reaction_id,
            equation=equation,
            direction=direction,
            compartments=compartments,
            is_transport=row["transport"] == "1",
            pathway_ids=membership,
            presence=presence,
            participants=tuple(sorted(participants.get(reaction_id, ()), key=lambda item: (item.side, item.compound_id))),
            enzymes=tuple(sorted(enzymes.get(reaction_id, ()), key=lambda item: (item.accession, item.ec_number or ""))),
            ec_numbers=ec_numbers,
            ko_ids=ko_ids,
            glycan_ids=_multi(row["glycan_ids"], path + "/glycan_ids"),
            drug_ids=_multi(row["drug_ids"], path + "/drug_ids"),
            enzyme_scope=enzyme_scope,
        ))
    reaction_ids = tuple(sorted(item.reaction_id for item in reactions))
    if len(set(reaction_ids)) != len(reaction_ids):
        _fail("E-SOURCE-003", "/reaction.tsv", "unique reaction records", reaction_ids)
    for reaction_id in sorted(set(enzymes) - set(reaction_ids)):
        _fail("E-REF-001", "/enzyme.tsv", "declared reaction record", reaction_id)
    for reaction_id in sorted(set(participants) - set(reaction_ids)):
        _fail("E-REF-001", "/participant.tsv", "declared reaction record", reaction_id)
    for reaction in reactions:
        if not reaction.participants:
            _fail("E-SCHEMA-001", f"/participant.tsv/{reaction.reaction_id}", "declared participants", ())

    regulation_arcs = []
    for index, row in enumerate(tables.get("regulation.tsv", ())):
        path = f"/regulation.tsv/{index}"
        reaction_id = _identifier(row["reaction_id"], IDENTIFIER, path + "/reaction_id")
        regulator_id = _identifier(row["regulator_id"], IDENTIFIER, path + "/regulator_id")
        if reaction_id not in set(reaction_ids):
            _fail("E-REF-001", path + "/reaction_id", "declared reaction record", reaction_id)
        if regulator_id not in compound_by_id:
            _fail("E-REF-001", path + "/regulator_id", "declared compound record", regulator_id)
        mechanism = row["mechanism"]
        if mechanism not in REGULATION_MECHANISMS:
            _fail("E-SCHEMA-001", path + "/mechanism", REGULATION_MECHANISMS, mechanism)
        regulation_arcs.append(KeggRegulationArc(
            reaction_id=reaction_id,
            regulator_id=regulator_id,
            mechanism=mechanism,
            evidence=_required_text(row, "evidence", path),
        ))
    arc_keys = [(item.reaction_id, item.regulator_id, item.mechanism) for item in regulation_arcs]
    if len(set(arc_keys)) != len(arc_keys):
        _fail("E-SOURCE-003", "/regulation.tsv", "unique regulation arcs", len(arc_keys))

    map_entries = []
    for index, row in enumerate(tables["entity_map.tsv"]):
        path = f"/entity_map.tsv/{index}"
        source_id = _identifier(row["source_id"], IDENTIFIER, path + "/source_id")
        if source_id not in compound_by_id:
            _fail("E-REF-001", path + "/source_id", "declared compound record", source_id)
        map_entries.append(KeggEntityMapEntry(
            source_id=source_id,
            canonical_id=_identifier(row["canonical_id"], IDENTIFIER, path + "/canonical_id"),
            relation=_required_text(row, "relation", path),
            evidence=_required_text(row, "evidence", path),
        ))
    entity_map = KeggEntityMapSpec(
        map_version=parsed["map_version"],
        source_release=parsed["release"],
        entries=tuple(map_entries),
        source=parsed["map_source"],
    )

    return KeggSnapshot(
        schema=SCHEMA,
        bundle_kind=parsed["bundle_kind"],
        release=parsed["release"],
        retrieved_at=parsed["retrieved_at"],
        source_statement=parsed["source_statement"],
        contains_real_kegg_data=parsed["contains_real_kegg_data"],
        license_id=parsed["license_id"],
        license_url=parsed["license_url"],
        organism_code=parsed["organism_code"],
        organism_name=parsed["organism_name"],
        taxon_id=parsed["taxon_id"],
        pathway_ids=parsed["pathway_ids"],
        pathways=tuple(sorted(pathways, key=lambda item: item.pathway_id)),
        compounds=tuple(sorted(compounds, key=lambda item: item.compound_id)),
        reactions=tuple(sorted(reactions, key=lambda item: item.reaction_id)),
        regulation_arcs=tuple(sorted(
            regulation_arcs,
            key=lambda item: (item.reaction_id, item.regulator_id, item.mechanism),
        )),
        entity_map=entity_map,
        source_files=file_records,
        snapshot_digest=digest,
        projection=_MODULE_PROJECTION,
    )


def load_kegg_bundle(
    path: str | Path,
    *,
    expected_release: str,
    expected_digest: str,
) -> KeggSnapshot:
    """Load one explicit local bundle; no network access and no write-back.

    ``expected_digest`` is the SHA-256 of ``manifest.json`` itself; every other
    file is pinned by the digest and byte size the manifest declares.
    """

    if not _text(expected_release):
        _fail("E-SCHEMA-001", "/expected_release", "explicit release pin", expected_release)
    if not isinstance(expected_digest, str) or not SHA256.fullmatch(expected_digest):
        _fail("E-SCHEMA-001", "/expected_digest", "lowercase SHA-256", expected_digest)
    directory = Path(path)
    if not directory.is_dir():
        _fail(
            "E-SOURCE-001", "/manifest.json",
            "explicit local bundle directory containing manifest.json", "missing directory",
        )
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        _fail("E-SOURCE-001", "/manifest.json", "manifest.json in the local bundle", "missing")
    raw = manifest_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_digest:
        _fail("E-SOURCE-001", "/bundle_digest", expected_digest, digest)
    manifest = _strict_json(raw, "/manifest.json")
    _require_mapping(manifest, "/manifest.json", "JSON manifest object")
    _check_keys(manifest, MANIFEST_KEYS, "")
    parsed = _parse_manifest(manifest, expected_release)
    payloads, file_records = _load_manifest_files(directory, parsed["files"])
    return _build_snapshot(parsed, payloads, file_records, digest)


# ---------------------------------------------------------------------------
# Structure adaptation (exact map + explicit direction; never rates)


def _conflict(
    conflicts: list[KeggConflict], code: str, path: str, expected: Any, actual: Any,
) -> None:
    conflicts.append(KeggConflict(code, path, expected, actual))


def _equation_sides(reaction: KeggReaction) -> tuple[tuple[str, int], ...]:
    """Return the multisets (reactants, products) for the declared direction."""

    arrow, left, right = _parse_equation(
        reaction.equation, f"/reactions/{reaction.reaction_id}/equation",
    )
    if reaction.direction == "right-to-left":
        return right, left
    if arrow == "->":
        return left, right
    if arrow == "<-":
        return right, left
    return left, right


def _participant_sides(reaction: KeggReaction) -> tuple[tuple[str, int], ...]:
    def side(name: str) -> tuple[tuple[str, int], ...]:
        return tuple(sorted(
            (item.compound_id, item.coefficient)
            for item in reaction.participants if item.side == name
        ))
    return side("reactant"), side("product")


def _check_reaction(
    reaction: KeggReaction,
    compound_by_id: Mapping[str, KeggCompound],
    conflicts: list[KeggConflict],
) -> bool:
    """Return True when the reaction is structurally executable (no conflict)."""

    before = len(conflicts)
    base = f"/reactions/{reaction.reaction_id}"
    direction = reaction.direction
    arrow, left, right = _parse_equation(reaction.equation, base + "/equation")
    if direction not in CHOSEN_DIRECTIONS:
        _conflict(
            conflicts, "E-DIRECTION-001", base + "/direction",
            "a single explicitly chosen direction (left-to-right or right-to-left)",
            direction or "not declared",
        )
    elif arrow == "->" and direction != "left-to-right":
        _conflict(conflicts, "E-DIRECTION-001", base + "/direction", "left-to-right for '->' equation", direction)
    elif arrow == "<-" and direction != "right-to-left":
        _conflict(conflicts, "E-DIRECTION-001", base + "/direction", "right-to-left for '<-' equation", direction)

    if reaction.is_transport:
        _conflict(
            conflicts, "E-COMPARTMENT-001", base + "/transport",
            "first version excludes transport (closed-compartment policy)", True,
        )
    if len(reaction.compartments) != 1:
        _conflict(
            conflicts, "E-COMPARTMENT-001", base + "/compartments",
            "exactly one declared compartment", reaction.compartments,
        )
    if reaction.presence != "present":
        _conflict(
            conflicts, "E-EVIDENCE-001", base + "/presence",
            "mechanistic reaction record; observation absence must not delete a reaction",
            reaction.presence,
        )
    if reaction.ko_ids:
        _conflict(
            conflicts, "E-REGULATION-001", base + "/ko_ids",
            "no KO orthology expansion into concrete entities", reaction.ko_ids,
        )
    if reaction.glycan_ids or reaction.drug_ids:
        _conflict(
            conflicts, "E-SCHEMA-001", base,
            "compound participants from the supported entity namespace",
            {"glycan_ids": reaction.glycan_ids, "drug_ids": reaction.drug_ids},
        )
    if reaction.enzyme_scope == "ec_to_single_enzyme":
        _conflict(
            conflicts, "E-EVIDENCE-001", base + "/enzyme_scope",
            "many-to-many EC/enzyme evidence; never an EC-to-single-enzyme resolution",
            reaction.enzyme_scope,
        )
    for enzyme in reaction.enzymes:
        if EC_NUMBER.fullmatch(enzyme.accession):
            _conflict(
                conflicts, "E-EVIDENCE-001", base + f"/enzymes/{enzyme.accession}",
                "explicit enzyme accession; an EC number is not a single enzyme identity", enzyme.accession,
            )
        elif KO_ID.fullmatch(enzyme.accession):
            _conflict(
                conflicts, "E-REGULATION-001", base + f"/enzymes/{enzyme.accession}",
                "explicit enzyme accession; KO orthology is not auto-expanded", enzyme.accession,
            )
        elif not IDENTIFIER.fullmatch(enzyme.accession):
            _conflict(
                conflicts, "E-EVIDENCE-001", base + f"/enzymes/{enzyme.accession}",
                "explicit enzyme accession with evidence provenance", enzyme.accession,
            )

    expected_reactants, expected_products = _equation_sides(reaction)
    declared_reactants, declared_products = _participant_sides(reaction)
    if declared_reactants != expected_reactants or declared_products != expected_products:
        _conflict(
            conflicts, "E-STOICH-001", base + "/participants",
            {
                "reactants": expected_reactants,
                "products": expected_products,
            },
            {
                "reactants": declared_reactants,
                "products": declared_products,
            },
        )

    for participant in reaction.participants:
        compound = compound_by_id[participant.compound_id]
        if compound.entity_kind == "ko":
            _conflict(
                conflicts, "E-REGULATION-001", base + f"/participants/{participant.compound_id}",
                "concrete compound entity", compound.entity_kind,
            )
        elif compound.entity_kind in {"glycan", "drug"}:
            _conflict(
                conflicts, "E-SCHEMA-001", base + f"/participants/{participant.compound_id}",
                "compound entity kind", compound.entity_kind,
            )
        if compound.is_currency and participant.role != "currency":
            _conflict(
                conflicts, "E-STOICH-001", base + f"/participants/{participant.compound_id}/role",
                "currency metabolite declared with its currency role (never silently dropped)",
                participant.role,
            )
        if participant.role == "currency" and not compound.is_currency:
            _conflict(
                conflicts, "E-STOICH-001", base + f"/participants/{participant.compound_id}/role",
                "currency role for a compound declared as currency", participant.role,
            )
        if participant.role == "substrate" and participant.side != "reactant":
            _conflict(
                conflicts, "E-STOICH-001", base + f"/participants/{participant.compound_id}/side",
                "substrate on the reactant side", participant.side,
            )
        if participant.role == "product" and participant.side != "product":
            _conflict(
                conflicts, "E-STOICH-001", base + f"/participants/{participant.compound_id}/side",
                "product on the product side", participant.side,
            )
        if len(reaction.compartments) == 1 and compound.compartment != reaction.compartments[0]:
            _conflict(
                conflicts, "E-COMPARTMENT-001", base + f"/participants/{participant.compound_id}",
                reaction.compartments[0], compound.compartment,
            )
    return len(conflicts) == before


def _structure(compounds: Sequence[KeggCompound], reactions: Sequence[KeggReaction], mapping: Mapping[str, str]) -> tuple[dict[str, Any], ...]:
    return tuple(
        {
            "reaction_id": reaction.reaction_id,
            "equation": reaction.equation,
            "direction": reaction.direction,
            "compartments": reaction.compartments,
            "transport": reaction.is_transport,
            "pathway_ids": reaction.pathway_ids,
            "presence": reaction.presence,
            "participants": tuple(
                {
                    "compound_id": participant.compound_id,
                    "canonical_id": mapping[participant.compound_id],
                    "side": participant.side,
                    "role": participant.role,
                    "coefficient": participant.coefficient,
                }
                for participant in reaction.participants
            ),
            "enzymes": tuple(
                {
                    "accession": enzyme.accession,
                    "ec_number": enzyme.ec_number,
                    "gene": enzyme.gene,
                    "evidence": enzyme.evidence,
                    "review_status": enzyme.review_status,
                }
                for enzyme in reaction.enzymes
            ),
            "enzyme_scope": reaction.enzyme_scope,
            "ec_numbers": reaction.ec_numbers,
            "structure_digest": reaction.structure_digest,
        }
        for reaction in reactions
    )


def _readiness(module_ready: bool) -> dict[str, bool]:
    return {
        "structure_ready": module_ready,
        "mapping_ready": module_ready,
        "module_ready": module_ready,
        # Executable assembly needs an independent Stage H-3 overlay binding.
        "assembly_ready": False,
        "simulate_ready": False,
        "fit_ready": False,
        "identify_ready": False,
        "kinetic_overlay_required": True,
    }


def adapt_kegg_snapshot(
    snapshot: KeggSnapshot,
    *,
    module_id: str,
    module_version: str,
    variable_unit: str,
    owner: str = "kegg_structure",
    kind: PathwayKind | str = PathwayKind.BIOCHEMICAL,
) -> KeggAdaptationResult:
    """Project an exact, direction-resolved KEGG-like structure into a module.

    The adapter accepts **no** kinetic overlay: the returned module is a
    structure-only ``PathwayModuleSpec`` (states and exact entity mappings, no
    rate channels and no parameters).  ``simulate_ready`` is always false.
    """

    if not isinstance(snapshot, KeggSnapshot):
        _fail("E-SCHEMA-001", "/snapshot", "KeggSnapshot", type(snapshot).__name__)
    for name, value in (
        ("module_id", module_id), ("module_version", module_version), ("owner", owner),
    ):
        if not _text(value):
            _fail("E-SCHEMA-001", "/" + name, "non-empty identifier", value)
    try:
        parse_unit(variable_unit)
    except (UnitParseError, TypeError, ValueError) as error:
        _fail(
            "E-UNIT-001", "/variable_unit", "explicit declared variable unit", variable_unit,
            remedy=str(error),
        )

    conflicts: list[KeggConflict] = []
    compound_by_id = {item.compound_id: item for item in snapshot.compounds}
    entity_map = snapshot.entity_map
    if entity_map.source != ENTITY_MAP_SOURCES.get(snapshot.bundle_kind, entity_map.source):
        _conflict(
            conflicts, "E-SOURCE-002", "/entity_map/source",
            ENTITY_MAP_SOURCES.get(snapshot.bundle_kind), entity_map.source,
        )
    if entity_map.source_release != snapshot.release:
        _conflict(conflicts, "E-SOURCE-002", "/entity_map/source_release", snapshot.release, entity_map.source_release)
    if not _text(entity_map.map_version):
        _conflict(conflicts, "E-SOURCE-002", "/entity_map/map_version", "explicit map version", entity_map.map_version)

    mapping: dict[str, str] = {}
    canonical_sources: dict[str, str] = {}
    for index, entry in enumerate(entity_map.entries):
        path = f"/entity_map/entries/{entry.source_id}"
        if entry.relation != "exact":
            _conflict(conflicts, "E-SOURCE-004", path + "/relation", "exact relation", entry.relation)
        if not entry.canonical_id or not entry.evidence:
            _conflict(conflicts, "E-SOURCE-004", path, "canonical ID and mapping evidence", entry.relation)
        if entry.source_id in mapping:
            _conflict(conflicts, "E-SOURCE-004", path, "one-to-one entity mapping", entry.source_id)
        if entry.canonical_id in canonical_sources:
            _conflict(
                conflicts, "E-SOURCE-004", path + "/canonical_id",
                "one-to-one canonical identity", entry.canonical_id,
            )
        mapping[entry.source_id] = entry.canonical_id
        canonical_sources[entry.canonical_id] = entry.source_id

    retained = tuple(
        reaction for reaction in snapshot.reactions
        if _check_reaction(reaction, compound_by_id, conflicts)
    )
    participating = {
        participant.compound_id
        for reaction in snapshot.reactions
        for participant in reaction.participants
    }
    for compound_id in sorted(participating):
        if compound_id not in mapping:
            _conflict(
                conflicts, "E-SOURCE-004", f"/entity_map/{compound_id}",
                "exact entity map entry for every reaction participant", "missing",
            )
    unused = sorted(set(mapping) - participating)
    if unused:
        _conflict(
            conflicts, "E-SOURCE-004", "/entity_map/entries",
            "every map entry used by a declared reaction participant", tuple(unused),
        )
    compartments = sorted(
        {item.compartment for item in snapshot.compounds}
        | {compartment for reaction in snapshot.reactions for compartment in reaction.compartments}
    )
    if len(compartments) != 1:
        _conflict(
            conflicts, "E-COMPARTMENT-001", "/bundle/compartments",
            "one closed compartment for the first-version slice", tuple(compartments),
        )

    exclusions = [
        KeggExclusion(
            "compound", compound.compound_id, "unreferenced",
            "declared compound is not a participant of any declared reaction; excluded from the "
            "structural module and never silently mapped",
        )
        for compound in snapshot.compounds
        if compound.compound_id not in participating
    ]
    exclusions.extend(
        KeggExclusion(
            "regulation_arc", f"{arc.reaction_id}<-{arc.regulator_id}", "evidence_only",
            "KEGG/KGML-like regulation arc retained as evidence only; it is not converted into a "
            "reaction or a rate law",
        )
        for arc in snapshot.regulation_arcs
    )

    records_read = len(snapshot.compounds) + len(snapshot.reactions) + len(snapshot.regulation_arcs)
    blocking = any(item.blocking for item in conflicts)
    module: PathwayModuleSpec | None = None
    projection: KeggPathwayProjection | None = None
    validation = ValidationReport(())
    readiness = _readiness(False)
    if not blocking:
        adapted_compounds = tuple(
            compound for compound in snapshot.compounds if compound.compound_id in participating
        )
        state_order = tuple(sorted(mapping[compound.compound_id] for compound in adapted_compounds))
        entities = tuple(
            EntitySpec(
                id=mapping[compound.compound_id],
                kind="small_molecule",
                name=compound.name,
                compartment=compound.compartment,
                metadata={
                    "source_record_id": compound.compound_id,
                    "source_namespace": SOURCE_LABELS[snapshot.bundle_kind],
                    "currency_metabolite": compound.is_currency,
                    "chebi_id": compound.chebi_id,
                },
                provenance=({
                    "source": SOURCE_LABELS[snapshot.bundle_kind],
                    "release": snapshot.release,
                    "snapshot_digest": snapshot.snapshot_digest,
                },),
            )
            for compound in adapted_compounds
        )
        variables = tuple(
            VariableSpec(
                id=variable_id,
                entity_id=variable_id,
                role="state",
                owner=owner,
                axes=(),
                shape=(),
                unit=variable_unit,
                domain="nonnegative_real",
            )
            for variable_id in state_order
        )
        structure = _structure(adapted_compounds, retained, mapping)
        structure_digest = stable_digest(structure)
        evidence = EvidenceRecord(
            evidence_id=f"kegg-{snapshot.bundle_kind}-{snapshot.release}-{snapshot.snapshot_digest[:12]}",
            source=SOURCE_LABELS[snapshot.bundle_kind],
            version=snapshot.release,
            evidence_level=(
                "project_authored_synthetic_structure"
                if snapshot.bundle_kind == "synthetic_cc0" else "curated_database_structure"
            ),
            statement=(
                "Reaction direction, participants, stoichiometry, compartments and enzyme/EC evidence "
                "only; no kinetic, flux, concentration, cell-type or regulatory-rate claim is inherited."
            ),
            metadata={
                "structure": structure,
                "structure_digest": structure_digest,
                "regulation_evidence_only": tuple(
                    {
                        "reaction_id": arc.reaction_id,
                        "regulator_id": arc.regulator_id,
                        "mechanism": arc.mechanism,
                        "evidence": arc.evidence,
                    }
                    for arc in snapshot.regulation_arcs
                ),
                "contains_real_kegg_data": snapshot.contains_real_kegg_data,
                "kinetic_overlay_required": True,
                "kinetic_source": "external Stage H-3 overlay registry; not accepted by this adapter",
                "source_files": {
                    alias: {"sha256": record.sha256, "bytes": record.byte_size}
                    for alias, record in snapshot.source_files.items()
                },
            },
        )
        module = PathwayModuleSpec(
            spec_version="1.0",
            module_id=module_id,
            module_version=module_version,
            kind=kind,
            model=ModelSpec(
                blocks=(ModelBlock(owner, variables=state_order, contributions=()),),
                entities=entities,
                variables=variables,
                parameters=(),
                channels=(),
                constraints=(),
                state_order=state_order,
                channel_order=(),
                provenance=({
                    "source": SOURCE_LABELS[snapshot.bundle_kind],
                    "release": snapshot.release,
                    "snapshot_digest": snapshot.snapshot_digest,
                },),
            ),
            entity_map_ref={
                "version": entity_map.map_version,
                "digest": entity_map.map_digest,
                "source": entity_map.source,
                "release": snapshot.release,
                "pathway_ids": snapshot.pathway_ids,
                "reaction_ids": tuple(reaction.reaction_id for reaction in retained),
                "structure_digest": structure_digest,
            },
            evidence=(evidence,),
            validation={
                "status": "structure_adapted",
                "structure_only": True,
                "rate_laws": "absent",
                "channels": 0,
                "parameters": 0,
                "database_kinetics_claimed": False,
                "kinetic_overlay_required": True,
                "simulate_ready": False,
                "compartment_policy": "closed_single_compartment",
                "declared_variable_unit": variable_unit,
                "structure_digest": structure_digest,
                "source_files": tuple(sorted(snapshot.source_files)),
            },
            provenance=(ProvenanceRecord(
                f"kegg-{snapshot.bundle_kind}-{snapshot.release}", SOURCE_LABELS[snapshot.bundle_kind],
                snapshot.release,
                {
                    "snapshot_digest": snapshot.snapshot_digest,
                    "retrieved_at": snapshot.retrieved_at,
                    "license_id": snapshot.license_id,
                    "license_url": snapshot.license_url,
                    "contains_real_kegg_data": snapshot.contains_real_kegg_data,
                    "organism_code": snapshot.organism_code,
                    "taxon_id": snapshot.taxon_id,
                },
            ),),
        )
        validation = validate_pathway_module(module)
        if not validation.ok:
            for diagnostic in validation.errors:
                _conflict(conflicts, diagnostic.code, diagnostic.path, diagnostic.expected, diagnostic.actual)
            module = None
        else:
            projection = KeggPathwayProjection(
                release=snapshot.release,
                bundle_kind=snapshot.bundle_kind,
                snapshot_digest=snapshot.snapshot_digest,
                map_digest=entity_map.map_digest,
                organism_code=snapshot.organism_code,
                taxon_id=snapshot.taxon_id,
                pathway_ids=snapshot.pathway_ids,
                reactions=retained,
                compounds=adapted_compounds,
                canonical_by_compound={key: mapping[key] for key in sorted(mapping) if key in participating},
                regulation_evidence_only=snapshot.regulation_arcs,
                readiness={"structure_ready": True, "module_ready": True, "simulate_ready": False},
            )
        readiness = _readiness(module is not None)

    blocking = any(item.blocking for item in conflicts)
    module_ready = module is not None and not blocking and validation.ok
    if not module_ready:
        module = None
        projection = None
        readiness = _readiness(False)

    unique_conflicts: dict[str, KeggConflict] = {}
    for item in conflicts:
        key = stable_digest({
            "code": item.code, "path": item.path,
            "expected": item.expected, "actual": item.actual,
        })
        unique_conflicts.setdefault(key, item)
    ordered_conflicts = tuple(
        sorted(unique_conflicts.values(), key=lambda item: (item.path, item.code, str(item.actual)))
    )
    adapted_count = 0
    if module is not None:
        adapted_count = len(module.model.variables) + len(projection.reactions) if projection is not None else 0
    report = KeggAdaptationReport(
        source=SOURCE_LABELS[snapshot.bundle_kind],
        bundle_kind=snapshot.bundle_kind,
        release=snapshot.release,
        organism_code=snapshot.organism_code,
        taxon_id=snapshot.taxon_id,
        snapshot_digest=snapshot.snapshot_digest,
        entity_map_digest=entity_map.map_digest,
        module_digest=module.module_digest if module is not None else None,
        projection_digest=projection.projection_digest if projection is not None else None,
        records_read=records_read,
        records_adapted=adapted_count,
        records_excluded=len(exclusions),
        conflicts=ordered_conflicts,
        exclusions=tuple(exclusions),
        validation=validation,
        readiness=readiness,
        kinetic_overlay_required=True,
    )
    return KeggAdaptationResult(module=module, projection=projection, report=report)


__all__ = [
    "BUNDLE_KINDS",
    "KeggAdaptationReport",
    "KeggAdaptationResult",
    "KeggCompound",
    "KeggConflict",
    "KeggEnzymeEvidence",
    "KeggEntityMapEntry",
    "KeggEntityMapSpec",
    "KeggExclusion",
    "KeggFileRecord",
    "KeggParticipant",
    "KeggPathway",
    "KeggPathwayProjection",
    "KeggReaction",
    "KeggRegulationArc",
    "KeggSnapshot",
    "OPTIONAL_TABLES",
    "PROJECTION_SCHEMA",
    "REQUIRED_TABLES",
    "SCHEMA",
    "SOURCE_LABELS",
    "TABLE_SCHEMAS",
    "adapt_kegg_snapshot",
    "load_kegg_bundle",
]
