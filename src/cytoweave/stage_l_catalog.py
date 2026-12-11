"""Stage L-2 pathway catalog: deterministic SQLite builder, manifest and query API.

Design authority: ``docs/design/stage-l-pathway-catalog-and-cell-superclasses.md``
§2 (Reactome release 98 sources), §4 (SQLite catalog schema and JSON manifest),
§6 (structure-only query seams and permanently closed readiness flags) and §9
(risk and stop conditions).

Stage L admits exactly two species: *Homo sapiens* (NCBI Taxonomy 9606) and
budding yeast *Saccharomyces cerevisiae* (4932).  This module builds a
**local-only** SQLite catalog from an offline directory that contains the pinned
Reactome release 98 files, writes a deterministic JSON sidecar manifest, checks
catalog integrity, and exposes a read-only structure query API.  It never uses
the network, never downloads a source, never invents a count or a stable ID and
never opens a fit/identify/execute gate.

Responsibilities
----------------
``build_catalog(reactome_dir, output)``
    Offline deterministic builder.  Required inputs are
    ``ReactomePathways.txt`` and ``ReactomePathwaysRelation.txt``; optional
    inputs are ``UniProt2Reactome_All_Levels.txt`` and
    ``NCBI2Reactome_All_Levels.txt`` (entity/pathway mappings) plus
    ``stage_l_*.tsv`` structure-overlay files (events, event/pathway links,
    compartments, participants, evidence, cell classes, context mappings)
    produced offline from BioPAX/SBML or a self-authored synthetic fixture.
    Rows outside taxa 9606/4932 are filtered and accounted for.  When the
    optional structure overlay is absent, event/participant/compartment counts
    stay explicitly ``unverified`` and the corresponding tables stay empty --
    the builder never fabricates events or entities.
JSON sidecar manifest contract
    The manifest (written by ``build_catalog``) carries input URL/actual
    URL/bytes/SHA-256/ETag/Last-Modified/
    release/license/row counts/rejections/parser version, database SHA-256,
    integrity report and explicitly-``unverified`` fields.  The build timestamp
    lives only in the sidecar manifest and is excluded from the content digest;
    nothing non-deterministic (time, host path, iteration order) enters SQLite.
``check_catalog`` / ``verify_catalog``
    Read-only integrity verification: ``PRAGMA integrity_check``,
    ``PRAGMA foreign_key_check``, schema/column identity, required species,
    illegal taxa, duplicate stable IDs, orphan relations, hierarchy cycles and
    self-loops, grade/status vocabularies, content-digest recomputation,
    manifest cross-check and a no-path/no-timestamp byte scan.
``Catalog``
    Read-only query API: ``list_pathways``, ``pathway_tree``,
    ``pathway_entities``, ``search`` and ``context_candidates``.  Every
    response is structure-only: ``executable``/``evidence_admitted`` are false
    and only ``catalog_query_ready`` is true; overlay/G4/fit/identify/execute
    stay closed (design §6).
``write_fixture`` / ``check_fixture``
    Tiny self-authored CC0 fixture (synthetic TSVs plus a tiny SQLite build)
    and its offline deterministic checker.  No real Reactome slices are ever
    committed.

Schema version 1 is independent of the Reactome release number.  The design §4
schema has no entity->pathway relation, but the official All-Levels mapping
files *are* entity->pathway associations; L-2 therefore adds one documented
additive table ``entity_pathway`` instead of fabricating events.  The addition
is listed in ``schema_additions`` in every manifest.

Run from the repository root (offline only)::

    PYTHONPATH=src python3 -m cytoweave.stage_l_catalog check --fixture
    PYTHONPATH=src python3 -m cytoweave.stage_l_catalog build \\
        --reactome-dir "$HOME/aivc_data/reactome_98" \\
        --output "$HOME/aivc_data/stage_l/catalog.sqlite"

Exit codes: ``0`` ok, ``1`` byte/digest/tamper mismatch, ``2`` schema/policy or
build refusal.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import tempfile
from typing import Any, Iterable, Iterator, Mapping, Sequence

from .specs import canonical_json, stable_digest


__all__ = [
    "ALLOWED_TAXA",
    "CATALOG_FORMAT",
    "CATALOG_SCHEMA_VERSION",
    "Catalog",
    "CatalogBuildResult",
    "CatalogError",
    "CHECK_REPORT_SCHEMA",
    "DEFAULT_FIXTURE_DIR",
    "EntityRecord",
    "FIXTURE_ID",
    "FIXTURE_RELEASE",
    "HUMAN_TAXON_ID",
    "MANIFEST_SCHEMA",
    "PARSER_VERSION",
    "PathwayNode",
    "PathwayRecord",
    "READINESS",
    "REACTOME_RELEASE",
    "STRUCTURE_ONLY_FLAGS",
    "YEAST_TAXON_ID",
    "build_catalog",
    "check_catalog",
    "check_fixture",
    "load_catalog",
    "main",
    "sha256_bytes",
    "sha256_file",
    "verify_catalog",
    "write_fixture",
]


# ---------------------------------------------------------------------------
# Identity, fixed vocabulary and repository policy

#: SQLite catalog format tag (design §4 manifest example).
CATALOG_FORMAT = "cytoweave-pathway-catalog"

#: Independent catalog schema version (not the Reactome release).
CATALOG_SCHEMA_VERSION = 1

#: Sidecar build-manifest schema tag.
MANIFEST_SCHEMA = "cytoweave.stage_l.catalog_manifest/v1"

#: Catalog check-report schema tag.
CHECK_REPORT_SCHEMA = "cytoweave.stage_l.catalog_check/v1"

#: Committed fixture manifest schema tag.
FIXTURE_MANIFEST_SCHEMA = "cytoweave.stage_l.catalog_fixture_manifest/v1"

#: Committed fixture check-report schema tag.
FIXTURE_CHECK_REPORT_SCHEMA = "cytoweave.stage_l.catalog_fixture_check/v1"

#: Structure-only candidate-response schema tag.
CANDIDATE_RESPONSE_SCHEMA = "cytoweave.stage_l.catalog_candidates/v1"

#: Search-response schema tag.
SEARCH_RESPONSE_SCHEMA = "cytoweave.stage_l.catalog_search/v1"

#: Parser version recorded in every manifest (bumped on parser change).
PARSER_VERSION = "stage_l/catalog/1"

#: Pinned Reactome release for the first reproducible build.
REACTOME_RELEASE = "98"

#: Stage L admits exactly human and budding yeast (design §1/§5).
HUMAN_TAXON_ID = 9606
YEAST_TAXON_ID = 4932
ALLOWED_TAXA: tuple[int, ...] = (YEAST_TAXON_ID, HUMAN_TAXON_ID)
ALLOWED_TAXON_SET = frozenset(ALLOWED_TAXA)

#: Reactome species labels -> NCBI taxon IDs.  Anything else is out of scope.
SPECIES_BY_TAXON: dict[int, str] = {
    YEAST_TAXON_ID: "Saccharomyces cerevisiae",
    HUMAN_TAXON_ID: "Homo sapiens",
}
TAXON_BY_SPECIES: dict[str, int] = {name: taxon for taxon, name in SPECIES_BY_TAXON.items()}

#: Required and optional local input file names.
PATHWAYS_FILE = "ReactomePathways.txt"
RELATIONS_FILE = "ReactomePathwaysRelation.txt"
UNIPROT_MAPPING_FILE = "UniProt2Reactome_All_Levels.txt"
NCBI_MAPPING_FILE = "NCBI2Reactome_All_Levels.txt"
REQUIRED_INPUT_FILES: tuple[str, ...] = (PATHWAYS_FILE, RELATIONS_FILE)
OPTIONAL_MAPPING_FILES: tuple[str, ...] = (UNIPROT_MAPPING_FILE, NCBI_MAPPING_FILE)

#: Self-authored structure-overlay TSVs (a BioPAX/SBML parser or a synthetic
#: fixture may produce them; they are never confused with official files).
OVERLAY_COMPARTMENTS_FILE = "stage_l_compartments.tsv"
OVERLAY_EVENTS_FILE = "stage_l_events.tsv"
OVERLAY_EVENT_PATHWAYS_FILE = "stage_l_event_pathways.tsv"
OVERLAY_PARTICIPANTS_FILE = "stage_l_participants.tsv"
OVERLAY_EVIDENCE_FILE = "stage_l_evidence.tsv"
OVERLAY_EVIDENCE_ENTITIES_FILE = "stage_l_evidence_entities.tsv"
OVERLAY_EVIDENCE_PATHWAYS_FILE = "stage_l_evidence_pathways.tsv"
OVERLAY_CELL_CLASSES_FILE = "stage_l_cell_classes.tsv"
OVERLAY_CONTEXT_MAPPINGS_FILE = "stage_l_context_mappings.tsv"
STRUCTURE_OVERLAY_FILES: tuple[str, ...] = (
    OVERLAY_COMPARTMENTS_FILE,
    OVERLAY_EVENTS_FILE,
    OVERLAY_EVENT_PATHWAYS_FILE,
    OVERLAY_PARTICIPANTS_FILE,
    OVERLAY_EVIDENCE_FILE,
    OVERLAY_EVIDENCE_ENTITIES_FILE,
    OVERLAY_EVIDENCE_PATHWAYS_FILE,
    OVERLAY_CELL_CLASSES_FILE,
    OVERLAY_CONTEXT_MAPPINGS_FILE,
)

#: Pinned release-98 source metadata (verified 2026-12-11, design §2.1).  Only
#: metadata lives here; bytes and SHA-256 are always measured from the caller's
#: local files at build time.
_DECLARED_SOURCES: dict[str, dict[str, Any]] = {
    PATHWAYS_FILE: {
        "source_id": "reactome_release_98_pathways",
        "url": "https://download.reactome.org/98/ReactomePathways.txt",
        "actual_url": "https://download.reactome.org/98/ReactomePathways.txt",
        "etag": "587a5eb3582ae3eb4604761e99ca147d",
        "last_modified": "2026-10-22T03:51:47Z",
        "declared_bytes": 1596703,
        "declared_sha256": "b8103a50d625ffb6acd18cddffcce0ceb0fdf36b19392d104c32bb1fcc7e2f9f",
        "row_count_semantics": (
            "pathway rows across all species; Homo sapiens 2889 and Saccharomyces "
            "cerevisiae 851. These are pathway rows, not reaction/event counts."
        ),
        "parser_version": "stage_l/reactome_pathways/1",
        "optional": False,
    },
    RELATIONS_FILE: {
        "source_id": "reactome_release_98_pathways_relation",
        "url": "https://download.reactome.org/98/ReactomePathwaysRelation.txt",
        "actual_url": "https://download.reactome.org/98/ReactomePathwaysRelation.txt",
        "etag": "90fcb137d0fe0da8e55d9e1ae1119bce",
        "last_modified": "2026-10-22T03:51:47Z",
        "declared_bytes": 635604,
        "declared_sha256": "aa3609ee852442899b400bf4817b36311d820883ecd75259ed77531d93d8f1dc",
        "row_count_semantics": "parent-child hierarchy rows; not a pathway or reaction count",
        "parser_version": "stage_l/reactome_relations/1",
        "optional": False,
    },
    UNIPROT_MAPPING_FILE: {
        "source_id": "reactome_release_98_uniprot_mapping",
        "url": "https://download.reactome.org/98/UniProt2Reactome_All_Levels.txt",
        "actual_url": "https://download.reactome.org/98/UniProt2Reactome_All_Levels.txt",
        "etag": "49686a75b291435cebf383e1d27e2325-15",
        "last_modified": "2026-10-22T03:51:50Z",
        "declared_bytes": 118295910,
        "declared_sha256": "b56bdfeeece937ff12de31ad637fe4b5443ec091915776044850f4c0f31235fb",
        "row_count_semantics": (
            "All-Levels protein->pathway mapping rows across all species; only "
            "Homo sapiens and Saccharomyces cerevisiae rows are ingested."
        ),
        "parser_version": "stage_l/reactome_mapping/1",
        "optional": True,
    },
    NCBI_MAPPING_FILE: {
        "source_id": "reactome_release_98_ncbi_mapping",
        "url": "https://download.reactome.org/98/NCBI2Reactome_All_Levels.txt",
        "actual_url": "https://download.reactome.org/98/NCBI2Reactome_All_Levels.txt",
        "etag": "b4e9f753c6a33cbea7cd8f734cf9a3cb-12",
        "last_modified": "2026-10-22T03:51:37Z",
        "declared_bytes": 97248132,
        "declared_sha256": "272ca73c16eb285be1698e07c81912335a1d3804e125f789f5160dff150be243",
        "row_count_semantics": (
            "All-Levels NCBI Gene ID -> pathway mapping rows across all species; "
            "only Homo sapiens and Saccharomyces cerevisiae rows are ingested."
        ),
        "parser_version": "stage_l/reactome_mapping/1",
        "optional": True,
    },
}

#: Creative Commons CC0 1.0 record for Reactome knowledgebase data (design §2.1).
_REACTOME_LICENSE: dict[str, str] = {
    "id": "CC0-1.0",
    "uri": "https://creativecommons.org/publicdomain/zero/1.0/",
    "attribution": (
        "Reactome (https://reactome.org), release 98. The knowledgebase data are "
        "CC0 1.0; the source citation and release number are retained for "
        "traceability even though attribution is not legally required."
    ),
    "status": "verified",
}

#: Self-authored fixture licence.
_FIXTURE_LICENSE: dict[str, str] = {
    "id": "CC0-1.0",
    "uri": "https://creativecommons.org/publicdomain/zero/1.0/",
    "attribution": "Self-authored synthetic Stage L-2 catalog fixture; not derived from any real release.",
    "status": "verified",
}

#: Fixture identity, release label and frozen build timestamp (fixture only).
FIXTURE_ID = "stage_l_catalog_synthetic"
FIXTURE_VERSION = "1.0.0"
FIXTURE_CREATED_AT = "2026-12-11"
FIXTURE_RELEASE = "fixture-reactome-98"
FIXTURE_BUILD_TIMESTAMP = "2026-12-11T00:00:00Z"
FIXTURE_DATABASE_NAME = "catalog.sqlite"
FIXTURE_CATALOG_MANIFEST_NAME = "catalog.manifest.json"
FIXTURE_MANIFEST_NAME = "manifest.json"
FIXTURE_README_NAME = "README.md"

#: Exit codes (mirroring the L-1 source-tool convention).
EXIT_OK = 0
EXIT_MISMATCH = 1
EXIT_REFUSED = 2

#: Repository root: the full catalog database is local-only and never written
#: below this directory unless the self-authored fixture is being regenerated.
REPO_ROOT = Path(__file__).resolve().parents[2]

#: Default committed fixture directory.
DEFAULT_FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "stage_l_catalog"

#: Readiness contract (design §6): catalog queries are ready, every numeric /
#: evidence / execution gate is permanently closed for Stage L.
READINESS: dict[str, bool] = {
    "catalog_query_ready": True,
    "overlay_ready": False,
    "g4_ready": False,
    "fit_ready": False,
    "identify_ready": False,
    "execute_ready": False,
}

#: Structure-only response flags: catalog rows are never executable evidence.
STRUCTURE_ONLY_FLAGS: dict[str, bool] = {
    "executable": False,
    "evidence_admitted": False,
    "numeric_entry_allowed": False,
    "matched_via_superclass": False,
}

#: The documented additive table (the design §4 schema has no entity->pathway
#: relation; the official All-Levels mapping files are entity->pathway).
SCHEMA_ADDITIONS: tuple[dict[str, str], ...] = (
    {
        "table": "entity_pathway",
        "reason": (
            "The design §4 schema has no entity->pathway relation, while the "
            "official All-Levels mapping files are entity->pathway associations. "
            "This additive table stores them without fabricating events."
        ),
    },
)

#: A stable Reactome identifier: ``R-<species code>-<digits>``.  Synthetic IDs
#: such as ``R-SYN-1001`` are accepted; the builder never invents an ID.
_STABLE_ID_RE = re.compile(r"^R-[A-Z0-9]{2,12}-[0-9]{1,12}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
#: Absolute host path markers that must never be embedded in a catalog database.
_FORBIDDEN_DB_MARKERS: tuple[bytes, ...] = (
    b"/Users/",
    b"/home/",
    b"/tmp/",
    b"/private/",
    b"/var/",
    b"\\\\Users\\\\",
    b"C:\\\\",
    b"build_timestamp",
    b"created_at",
)

#: Participant roles admitted by the L-2 structure overlay.
PARTICIPANT_ROLES: tuple[str, ...] = ("input", "output", "catalyst", "regulator")
#: Evidence grades (design §3): E0-E2 only; nothing can claim E3/G4.
EVIDENCE_GRADES: tuple[str, ...] = ("E0", "E1", "E2")
#: Evidence->pathway mapping status (design §3/§4).
EVIDENCE_PATHWAY_STATUSES: tuple[str, ...] = ("accepted", "rejected", "conflicted")
#: Context mapping status vocabulary (design §4/§5).
MAPPING_STATUSES: tuple[str, ...] = ("resolved", "unresolved", "rejected")


# ---------------------------------------------------------------------------
# Errors


class CatalogError(Exception):
    """A build refusal, schema failure or tamper/mismatch detection.

    ``diagnostics`` is a tuple of machine-readable ``{"path", "code",
    "message"}`` records.  No absolute host path is ever placed in a
    diagnostic (design §4: the database and reports are path-free).
    """

    def __init__(
        self,
        diagnostics: Sequence[Mapping[str, str]],
        *,
        message: str,
        exit_code: int = EXIT_REFUSED,
    ) -> None:
        super().__init__(message)
        self.diagnostics = tuple(dict(item) for item in diagnostics)
        self.message = message
        self.exit_code = int(exit_code)

    def codes(self) -> tuple[str, ...]:
        return tuple(item["code"] for item in self.diagnostics)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": False,
            "error": self.message,
            "exit_code": self.exit_code,
            "diagnostics": [dict(item) for item in self.diagnostics],
        }


def _diagnostic(path: str, code: str, message: str) -> dict[str, str]:
    return {"path": path, "code": code, "message": message}


def _raise_build(
    code: str,
    message: str,
    *,
    path: str = "/",
    exit_code: int = EXIT_REFUSED,
) -> None:
    raise CatalogError([_diagnostic(path, code, message)], message=message, exit_code=exit_code)


# ---------------------------------------------------------------------------
# Small deterministic helpers


def sha256_bytes(raw: bytes) -> str:
    """Return the lowercase hex SHA-256 of ``raw``."""

    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_bytes(path: Path) -> bytes:
    return path.read_bytes()


def _pretty_json(payload: Any) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode("utf-8")


def _is_within(path: Path, ancestor: Path) -> bool:
    try:
        path.resolve().relative_to(ancestor.resolve())
    except ValueError:
        return False
    return True


def _require_regular_file(path: Path, *, code: str) -> None:
    if path.is_symlink():
        _raise_build(code, "input must not be a symlink", path=path.name)
    if not path.is_file():
        _raise_build(code, "required file is missing", path=path.name)


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# SQLite schema (design §4) -- fixed DDL order, UTF-8 text, deterministic keys
#
# Paths never appear in the database; ``built_digest`` is a content digest of
# the logical table payload (not of the file bytes), so a rebuilt database is
# byte-identical when the logical content is identical.  The only additive
# table is ``entity_pathway`` (see SCHEMA_ADDITIONS).

SCHEMA_DDL: tuple[str, ...] = (
    """
    CREATE TABLE catalog_meta (
        schema_version INTEGER NOT NULL PRIMARY KEY CHECK (schema_version >= 1),
        reactome_release TEXT NOT NULL CHECK (length(reactome_release) > 0),
        built_digest TEXT NOT NULL CHECK (length(built_digest) = 64),
        species_scope_json TEXT NOT NULL CHECK (length(species_scope_json) > 0)
    )
    """.strip(),
    """
    CREATE TABLE species (
        taxon_id INTEGER NOT NULL PRIMARY KEY CHECK (taxon_id IN (9606, 4932)),
        scientific_name TEXT NOT NULL UNIQUE CHECK (length(scientific_name) > 0)
    )
    """.strip(),
    """
    CREATE TABLE pathway (
        st_id TEXT NOT NULL PRIMARY KEY CHECK (length(st_id) > 0),
        name TEXT NOT NULL CHECK (length(name) > 0),
        taxon_id INTEGER NOT NULL REFERENCES species(taxon_id),
        is_top_level INTEGER NOT NULL CHECK (is_top_level IN (0, 1)),
        source_release TEXT NOT NULL CHECK (length(source_release) > 0)
    )
    """.strip(),
    """
    CREATE TABLE pathway_parent (
        parent_st_id TEXT NOT NULL REFERENCES pathway(st_id),
        child_st_id TEXT NOT NULL REFERENCES pathway(st_id),
        PRIMARY KEY (parent_st_id, child_st_id),
        CHECK (parent_st_id <> child_st_id)
    )
    """.strip(),
    """
    CREATE TABLE event (
        st_id TEXT NOT NULL PRIMARY KEY CHECK (length(st_id) > 0),
        display_name TEXT NOT NULL CHECK (length(display_name) > 0),
        class TEXT NOT NULL CHECK (length(class) > 0),
        taxon_id INTEGER NOT NULL REFERENCES species(taxon_id),
        stable_id_version TEXT NOT NULL CHECK (length(stable_id_version) > 0)
    )
    """.strip(),
    """
    CREATE TABLE event_pathway (
        event_st_id TEXT NOT NULL REFERENCES event(st_id),
        pathway_st_id TEXT NOT NULL REFERENCES pathway(st_id),
        PRIMARY KEY (event_st_id, pathway_st_id)
    )
    """.strip(),
    """
    CREATE TABLE entity (
        st_id TEXT NOT NULL PRIMARY KEY CHECK (length(st_id) > 0),
        name TEXT CHECK (name IS NULL OR length(name) > 0),
        entity_class TEXT NOT NULL CHECK (length(entity_class) > 0),
        taxon_id INTEGER REFERENCES species(taxon_id)
    )
    """.strip(),
    """
    CREATE TABLE entity_pathway (
        entity_st_id TEXT NOT NULL REFERENCES entity(st_id),
        pathway_st_id TEXT NOT NULL REFERENCES pathway(st_id),
        source TEXT NOT NULL CHECK (length(source) > 0),
        evidence_code TEXT,
        PRIMARY KEY (entity_st_id, pathway_st_id, source)
    )
    """.strip(),
    """
    CREATE TABLE compartment (
        st_id TEXT NOT NULL PRIMARY KEY CHECK (length(st_id) > 0),
        name TEXT NOT NULL CHECK (length(name) > 0),
        go_id TEXT
    )
    """.strip(),
    """
    CREATE TABLE participant (
        event_st_id TEXT NOT NULL REFERENCES event(st_id),
        entity_st_id TEXT NOT NULL REFERENCES entity(st_id),
        role TEXT NOT NULL CHECK (role IN ('input', 'output', 'catalyst', 'regulator')),
        compartment_st_id TEXT NOT NULL REFERENCES compartment(st_id),
        PRIMARY KEY (event_st_id, entity_st_id, role, compartment_st_id)
    )
    """.strip(),
    """
    CREATE TABLE xref (
        entity_st_id TEXT NOT NULL REFERENCES entity(st_id),
        db TEXT NOT NULL CHECK (length(db) > 0),
        id TEXT NOT NULL CHECK (length(id) > 0),
        PRIMARY KEY (entity_st_id, db, id)
    )
    """.strip(),
    """
    CREATE TABLE evidence (
        evidence_id TEXT NOT NULL PRIMARY KEY CHECK (length(evidence_id) > 0),
        source TEXT NOT NULL CHECK (length(source) > 0),
        accession TEXT NOT NULL CHECK (length(accession) > 0),
        grade TEXT NOT NULL CHECK (grade IN ('E0', 'E1', 'E2')),
        citation TEXT,
        conditions_json TEXT,
        conflict_group TEXT
    )
    """.strip(),
    """
    CREATE TABLE evidence_entity (
        evidence_id TEXT NOT NULL REFERENCES evidence(evidence_id),
        entity_st_id TEXT NOT NULL REFERENCES entity(st_id),
        PRIMARY KEY (evidence_id, entity_st_id)
    )
    """.strip(),
    """
    CREATE TABLE evidence_pathway (
        evidence_id TEXT NOT NULL REFERENCES evidence(evidence_id),
        pathway_st_id TEXT NOT NULL REFERENCES pathway(st_id),
        method TEXT NOT NULL CHECK (length(method) > 0),
        confidence REAL NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),
        status TEXT NOT NULL CHECK (status IN ('accepted', 'rejected', 'conflicted')),
        PRIMARY KEY (evidence_id, pathway_st_id)
    )
    """.strip(),
    """
    CREATE TABLE cell_class (
        ontology TEXT NOT NULL CHECK (length(ontology) > 0),
        term_id TEXT NOT NULL CHECK (length(term_id) > 0),
        label TEXT NOT NULL CHECK (length(label) > 0),
        parent_id TEXT,
        PRIMARY KEY (ontology, term_id)
    )
    """.strip(),
    """
    CREATE TABLE context_mapping (
        context_id TEXT NOT NULL CHECK (length(context_id) > 0),
        ontology TEXT NOT NULL,
        term_id TEXT NOT NULL,
        scope TEXT NOT NULL CHECK (length(scope) > 0),
        mapping_status TEXT NOT NULL CHECK (mapping_status IN ('resolved', 'unresolved', 'rejected')),
        PRIMARY KEY (context_id, ontology, term_id),
        FOREIGN KEY (ontology, term_id) REFERENCES cell_class(ontology, term_id)
    )
    """.strip(),
)

INDEX_DDL: tuple[str, ...] = (
    "CREATE INDEX idx_pathway_taxon_name ON pathway(taxon_id, name)",
    "CREATE INDEX idx_pathway_parent_child ON pathway_parent(child_st_id)",
    "CREATE INDEX idx_event_taxon_class ON event(taxon_id, class)",
    "CREATE INDEX idx_event_pathway_pathway ON event_pathway(pathway_st_id)",
    "CREATE INDEX idx_entity_taxon_class ON entity(taxon_id, entity_class)",
    "CREATE INDEX idx_entity_pathway_pathway ON entity_pathway(pathway_st_id)",
    "CREATE INDEX idx_participant_entity ON participant(entity_st_id)",
    "CREATE INDEX idx_xref_db_id ON xref(db, id)",
    "CREATE INDEX idx_evidence_grade_source ON evidence(grade, source)",
    "CREATE INDEX idx_evidence_pathway_pathway_status ON evidence_pathway(pathway_st_id, status)",
    "CREATE INDEX idx_context_mapping_term ON context_mapping(term_id)",
)

#: Expected table inventory: design §4 tables plus the documented addition.
TABLE_ORDER: tuple[str, ...] = (
    "catalog_meta",
    "species",
    "pathway",
    "pathway_parent",
    "event",
    "event_pathway",
    "entity",
    "entity_pathway",
    "compartment",
    "participant",
    "xref",
    "evidence",
    "evidence_entity",
    "evidence_pathway",
    "cell_class",
    "context_mapping",
)

#: Logical data tables (everything except the meta singleton) hashed into
#: ``built_digest`` in this fixed order.
DATA_TABLE_ORDER: tuple[str, ...] = tuple(
    name for name in TABLE_ORDER if name != "catalog_meta"
)

#: Expected column inventory, verified with ``PRAGMA table_info``.
TABLE_COLUMNS: dict[str, tuple[str, ...]] = {
    "catalog_meta": ("schema_version", "reactome_release", "built_digest", "species_scope_json"),
    "species": ("taxon_id", "scientific_name"),
    "pathway": ("st_id", "name", "taxon_id", "is_top_level", "source_release"),
    "pathway_parent": ("parent_st_id", "child_st_id"),
    "event": ("st_id", "display_name", "class", "taxon_id", "stable_id_version"),
    "event_pathway": ("event_st_id", "pathway_st_id"),
    "entity": ("st_id", "name", "entity_class", "taxon_id"),
    "entity_pathway": ("entity_st_id", "pathway_st_id", "source", "evidence_code"),
    "compartment": ("st_id", "name", "go_id"),
    "participant": ("event_st_id", "entity_st_id", "role", "compartment_st_id"),
    "xref": ("entity_st_id", "db", "id"),
    "evidence": (
        "evidence_id",
        "source",
        "accession",
        "grade",
        "citation",
        "conditions_json",
        "conflict_group",
    ),
    "evidence_entity": ("evidence_id", "entity_st_id"),
    "evidence_pathway": ("evidence_id", "pathway_st_id", "method", "confidence", "status"),
    "cell_class": ("ontology", "term_id", "label", "parent_id"),
    "context_mapping": ("context_id", "ontology", "term_id", "scope", "mapping_status"),
}


# ---------------------------------------------------------------------------
# Parsed content model


@dataclass
class _Content:
    """Mutable in-memory representation of one catalog build.

    Parsing fills the tables; validation fails closed before anything is
    written.  Every collection is emitted in a fixed sorted order by the
    builder so database bytes never depend on dict/set iteration order.
    """

    release: str = ""
    pathways: dict[str, tuple[str, int, int, str]] = field(default_factory=dict)
    # st_id -> (name, taxon_id, is_top_level, source_release); is_top_level is
    # filled by validation.
    edges: set[tuple[str, str]] = field(default_factory=set)
    events: dict[str, tuple[str, str, int, str]] = field(default_factory=dict)
    event_pathways: set[tuple[str, str]] = field(default_factory=set)
    entities: dict[str, tuple[str | None, str, int | None]] = field(default_factory=dict)
    entity_pathways: dict[tuple[str, str, str], str] = field(default_factory=dict)
    compartments: dict[str, tuple[str, str | None]] = field(default_factory=dict)
    participants: set[tuple[str, str, str, str]] = field(default_factory=set)
    xrefs: set[tuple[str, str, str]] = field(default_factory=set)
    evidence: dict[str, tuple[str, str, str, str | None, str | None, str | None]] = field(
        default_factory=dict
    )
    evidence_entities: set[tuple[str, str]] = field(default_factory=set)
    evidence_pathways: dict[tuple[str, str], tuple[str, float, str]] = field(default_factory=dict)
    cell_classes: dict[tuple[str, str], tuple[str, str | None]] = field(default_factory=dict)
    context_mappings: dict[tuple[str, str, str], tuple[str, str]] = field(default_factory=dict)
    top_level_depth: int = 0

    # -- logical payload -----------------------------------------------------

    def pathway_rows(self) -> list[tuple[str, str, int, int, str]]:
        return [
            (st_id, name, taxon, is_top, release)
            for st_id, (name, taxon, is_top, release) in sorted(
                self.pathways.items(), key=lambda item: item[0]
            )
        ]

    def table_rows(self) -> dict[str, list[tuple[Any, ...]]]:
        """Return every logical table as deterministically ordered rows."""

        return {
            "species": sorted(
                (taxon, name) for taxon, name in SPECIES_BY_TAXON.items()
            ),
            "pathway": self.pathway_rows(),
            "pathway_parent": sorted(self.edges),
            "event": [
                (st_id, *values) for st_id, values in sorted(self.events.items())
            ],
            "event_pathway": sorted(self.event_pathways),
            "entity": [
                (st_id, *values) for st_id, values in sorted(self.entities.items())
            ],
            "entity_pathway": [
                (entity, pathway, source, code)
                for (entity, pathway, source), code in sorted(self.entity_pathways.items())
            ],
            "compartment": [
                (st_id, *values) for st_id, values in sorted(self.compartments.items())
            ],
            "participant": sorted(self.participants),
            "xref": sorted(self.xrefs),
            "evidence": [
                (evidence_id, *values) for evidence_id, values in sorted(self.evidence.items())
            ],
            "evidence_entity": sorted(self.evidence_entities),
            "evidence_pathway": [
                (evidence_id, pathway, method, confidence, status)
                for (evidence_id, pathway), (method, confidence, status) in sorted(
                    self.evidence_pathways.items()
                )
            ],
            "cell_class": [
                (ontology, term_id, label, parent_id)
                for (ontology, term_id), (label, parent_id) in sorted(
                    self.cell_classes.items()
                )
            ],
            "context_mapping": [
                (context_id, ontology, term_id, scope, status)
                for (context_id, ontology, term_id), (scope, status) in sorted(
                    self.context_mappings.items()
                )
            ],
        }

    def content_payload(self) -> dict[str, Any]:
        """Canonical, path-free, timestamp-free payload hashed into the digest."""

        return {
            "catalog_format": CATALOG_FORMAT,
            "schema_version": CATALOG_SCHEMA_VERSION,
            "reactome_release": self.release,
            "species_taxa": list(ALLOWED_TAXA),
            "tables": self.table_rows(),
        }

    def content_digest(self) -> str:
        return stable_digest(self.content_payload())


# ---------------------------------------------------------------------------
# TSV parsing helpers


def _iter_tsv(
    path: Path,
    *,
    expected_fields: int,
    source: str,
    stats: dict[str, Any],
) -> Iterator[tuple[int, list[str]]]:
    """Yield ``(line_number, fields)`` for data rows, counting comments/blanks.

    A malformed row (wrong field count / invalid UTF-8 / NUL byte) is counted
    as a rejection and never silently dropped: required-file callers turn that
    into a hard failure, optional-file callers record the rejection in the
    manifest.  Comment lines start with ``#``.
    """

    try:
        raw = path.read_bytes()
    except OSError as exc:  # pragma: no cover - defensive
        _raise_build("STARTUP_INPUT_UNREADABLE", f"cannot read input: {exc}", path=source)
    if b"\x00" in raw:
        _raise_build("INPUT_NUL_BYTE", "input contains a NUL byte", path=source)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        _raise_build("INPUT_NOT_UTF8", "input is not valid UTF-8", path=source)
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line:
            stats["blank_lines"] = stats.get("blank_lines", 0) + 1
            continue
        if line.startswith("#"):
            stats["comment_lines"] = stats.get("comment_lines", 0) + 1
            continue
        stats["rows_read"] = stats.get("rows_read", 0) + 1
        fields = line.split("\t")
        if len(fields) != expected_fields:
            stats.setdefault("rejection_reasons", {})
            reason = "wrong_field_count"
            stats["rejection_reasons"][reason] = (
                stats["rejection_reasons"].get(reason, 0) + 1
            )
            stats["rows_rejected"] = stats.get("rows_rejected", 0) + 1
            samples = stats.setdefault("rejected_samples", [])
            if len(samples) < 10:
                samples.append({"source": source, "line": line_number, "reason": reason})
            continue
        yield line_number, fields


def _normalise_name(
    raw: str,
    *,
    field_name: str,
    source: str,
    line: int,
    stats: dict[str, Any],
) -> str:
    """Strip surrounding whitespace from a display name and account for it.

    Official Reactome release-98 names contain a handful of trailing spaces;
    stable identifiers are never modified, names are trimmed for querying and
    every trim is counted in the manifest (``normalisations``).
    """

    value = raw.strip()
    if not value:
        _raise_build(
            "MALFORMED_FIELD",
            f"{field_name} is empty (line {line})",
            path=source,
        )
    if value != raw:
        normalisations = stats.setdefault("normalisations", {})
        key = f"{field_name}_stripped"
        normalisations[key] = normalisations.get(key, 0) + 1
    return value


def _new_file_stats() -> dict[str, Any]:
    return {
        "rows_read": 0,
        "rows_accepted": 0,
        "rows_filtered": 0,
        "rows_rejected": 0,
        "comment_lines": 0,
        "blank_lines": 0,
        "rejection_reasons": {},
        "rejected_samples": [],
    }


def _reject_row(stats: dict[str, Any], reason: str, *, source: str, line: int) -> None:
    stats["rows_rejected"] = stats.get("rows_rejected", 0) + 1
    reasons = stats.setdefault("rejection_reasons", {})
    reasons[reason] = reasons.get(reason, 0) + 1
    samples = stats.setdefault("rejected_samples", [])
    if len(samples) < 10:
        samples.append({"source": source, "line": line, "reason": reason})


def _require_stable_id(value: str, *, source: str, line: int) -> str:
    if not _STABLE_ID_RE.fullmatch(value):
        _raise_build(
            "MALFORMED_STABLE_ID",
            f"malformed stable identifier (line {line})",
            path=source,
        )
    return value


def _require_text(value: str, *, field_name: str, source: str, line: int) -> str:
    if not value or value != value.strip():
        _raise_build(
            "MALFORMED_FIELD",
            f"{field_name} is empty or has surrounding whitespace (line {line})",
            path=source,
        )
    return value


#: A generic opaque identifier (entity/compartment/xref): no whitespace, no tabs.
_OPAQUE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9:_.\-]{0,127}$")


def _require_opaque_id(value: str, *, field_name: str, source: str, line: int) -> str:
    if not _OPAQUE_ID_RE.fullmatch(value):
        _raise_build(
            "MALFORMED_IDENTIFIER",
            f"{field_name} is not a well-formed opaque identifier (line {line})",
            path=source,
        )
    return value


# ---------------------------------------------------------------------------
# Parsing the required Reactome files


def _parse_pathways(
    path: Path,
    content: _Content,
    *,
    source: str,
    stats: dict[str, Any],
) -> None:
    for line_number, fields in _iter_tsv(
        path, expected_fields=3, source=source, stats=stats
    ):
        stable_id, raw_name, species = fields
        _require_stable_id(stable_id, source=source, line=line_number)
        _require_text(species, field_name="species", source=source, line=line_number)
        taxon = TAXON_BY_SPECIES.get(species)
        if taxon is None:
            # Out-of-scope species are filtered, not "rejected": the real
            # release-98 file contains 18 other species and the design fixes
            # exactly two.  Only accepted rows are name-normalised so the
            # manifest accounts for stored data.
            stats["rows_filtered"] = stats.get("rows_filtered", 0) + 1
            continue
        name = _normalise_name(
            raw_name,
            field_name="pathway name",
            source=source,
            line=line_number,
            stats=stats,
        )
        if stable_id in content.pathways:
            _raise_build(
                "DUPLICATE_PATHWAY_ID",
                f"duplicate pathway stable identifier (line {line_number})",
                path=source,
            )
        content.pathways[stable_id] = (name, taxon, 0, content.release)
        stats["rows_accepted"] = stats.get("rows_accepted", 0) + 1
    if stats["rows_accepted"] == 0:
        _raise_build("SOURCE_EMPTY_AFTER_FILTER", "no in-scope pathway rows", path=source)


def _parse_relations(
    path: Path,
    content: _Content,
    *,
    source: str,
    stats: dict[str, Any],
) -> None:
    for line_number, fields in _iter_tsv(
        path, expected_fields=2, source=source, stats=stats
    ):
        parent, child = fields
        _require_stable_id(parent, source=source, line=line_number)
        _require_stable_id(child, source=source, line=line_number)
        if parent == child:
            _raise_build(
                "HIERARCHY_SELF_LOOP",
                f"hierarchy edge is a self-loop (line {line_number})",
                path=source,
            )
        parent_known = parent in content.pathways
        child_known = child in content.pathways
        if not parent_known and not child_known:
            # Both endpoints are out-of-scope species (or unknown): filtered.
            stats["rows_filtered"] = stats.get("rows_filtered", 0) + 1
            continue
        if not parent_known or not child_known:
            # One in-scope endpoint and one missing/out-of-scope endpoint cannot
            # be classified: fail closed instead of silently orphaning a node.
            _raise_build(
                "ORPHAN_HIERARCHY_EDGE",
                f"hierarchy edge references a pathway outside the catalog (line {line_number})",
                path=source,
            )
        edge = (parent, child)
        if edge in content.edges:
            _raise_build(
                "DUPLICATE_HIERARCHY_EDGE",
                f"duplicate hierarchy edge (line {line_number})",
                path=source,
            )
        content.edges.add(edge)
        stats["rows_accepted"] = stats.get("rows_accepted", 0) + 1
    if not content.pathways:
        _raise_build("SOURCE_EMPTY_AFTER_FILTER", "no in-scope pathways", path=source)


def _parse_mapping_file(
    path: Path,
    content: _Content,
    *,
    source: str,
    source_label: str,
    entity_namespace: str,
    entity_class: str,
    stats: dict[str, Any],
) -> None:
    """Parse an official All-Levels mapping file (6 TSV columns).

    Entity names are not present in these files; they are stored as SQL NULL
    rather than fabricated.  Duplicate (entity, pathway) rows with different
    evidence codes are collapsed into one row with the sorted, comma-joined
    code set and counted in ``duplicate_rows``.  Rows whose pathway target is
    absent from the catalog are rejected and counted (the real release-98
    mapping files do contain one such known yeast target).
    """

    seen: dict[tuple[str, str], set[str]] = {}
    for line_number, fields in _iter_tsv(
        path, expected_fields=6, source=source, stats=stats
    ):
        identifier, pathway_id, _url, _name, evidence_code, species = fields
        _require_text(identifier, field_name="identifier", source=source, line=line_number)
        _require_stable_id(pathway_id, source=source, line=line_number)
        _require_text(evidence_code, field_name="evidence code", source=source, line=line_number)
        _require_text(species, field_name="species", source=source, line=line_number)
        taxon = TAXON_BY_SPECIES.get(species)
        if taxon is None:
            stats["rows_filtered"] = stats.get("rows_filtered", 0) + 1
            continue
        if pathway_id not in content.pathways:
            _reject_row(
                stats,
                "pathway_target_not_in_catalog",
                source=source,
                line=line_number,
            )
            continue
        key = (identifier, pathway_id)
        seen.setdefault(key, set()).add(evidence_code)
        stats["rows_accepted"] = stats.get("rows_accepted", 0) + 1
    for (identifier, pathway_id), codes in sorted(seen.items()):
        entity_st_id = f"{entity_namespace}:{identifier}"
        if entity_st_id not in content.entities:
            content.entities[entity_st_id] = (None, entity_class, _taxon_of_pathway(content, pathway_id))
        elif content.entities[entity_st_id][1] != entity_class:
            _raise_build(
                "ENTITY_CLASS_CONFLICT",
                "entity identifier collides across mapping sources",
                path=source,
            )
        content.xrefs.add((entity_st_id, entity_namespace, identifier))
        evidence_code = ",".join(sorted(codes))
        content.entity_pathways[(entity_st_id, pathway_id, source_label)] = evidence_code
    duplicates = stats["rows_accepted"] - len(seen)
    if duplicates:
        stats["rows_collapsed_duplicates"] = duplicates
    stats["rows_accepted"] = len(seen)


def _taxon_of_pathway(content: _Content, pathway_id: str) -> int | None:
    pathway = content.pathways.get(pathway_id)
    return pathway[1] if pathway is not None else None


# ---------------------------------------------------------------------------
# Parsing the optional self-authored structure overlay


def _overlay_path(directory: Path, name: str) -> Path | None:
    candidate = directory / name
    if not candidate.exists():
        return None
    _require_regular_file(candidate, code="OVERLAY_FILE_INVALID")
    return candidate


def _parse_overlay(
    directory: Path,
    content: _Content,
    *,
    sources: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Parse the optional structure overlay; absent files stay ``unverified``."""

    present: list[str] = []
    for name in STRUCTURE_OVERLAY_FILES:
        if _overlay_path(directory, name) is not None:
            present.append(name)
    if not present:
        return {
            "status": "absent",
            "files": [],
            "note": (
                "No structure overlay was supplied. Event, participant and "
                "compartment structure is explicitly unverified; no event, "
                "participant or compartment row was fabricated."
            ),
        }

    stats_by_file: dict[str, dict[str, Any]] = {}

    # Compartments.
    if _overlay_path(directory, OVERLAY_COMPARTMENTS_FILE) is not None:
        stats = _new_file_stats()
        stats_by_file[OVERLAY_COMPARTMENTS_FILE] = stats
        for line_number, fields in _iter_tsv(
            directory / OVERLAY_COMPARTMENTS_FILE,
            expected_fields=3,
            source=OVERLAY_COMPARTMENTS_FILE,
            stats=stats,
        ):
            st_id, raw_name, go_id = fields
            _require_opaque_id(st_id, field_name="compartment id", source=OVERLAY_COMPARTMENTS_FILE, line=line_number)
            name = _normalise_name(
                raw_name,
                field_name="compartment name",
                source=OVERLAY_COMPARTMENTS_FILE,
                line=line_number,
                stats=stats,
            )
            if st_id in content.compartments:
                _raise_build("DUPLICATE_COMPARTMENT_ID", "duplicate compartment id", path=OVERLAY_COMPARTMENTS_FILE)
            content.compartments[st_id] = (name, go_id or None)
            stats["rows_accepted"] = stats.get("rows_accepted", 0) + 1

    # Events.
    if _overlay_path(directory, OVERLAY_EVENTS_FILE) is not None:
        stats = _new_file_stats()
        stats_by_file[OVERLAY_EVENTS_FILE] = stats
        for line_number, fields in _iter_tsv(
            directory / OVERLAY_EVENTS_FILE,
            expected_fields=5,
            source=OVERLAY_EVENTS_FILE,
            stats=stats,
        ):
            st_id, raw_display_name, event_class, taxon_text, version = fields
            _require_stable_id(st_id, source=OVERLAY_EVENTS_FILE, line=line_number)
            display_name = _normalise_name(
                raw_display_name,
                field_name="event name",
                source=OVERLAY_EVENTS_FILE,
                line=line_number,
                stats=stats,
            )
            _require_text(event_class, field_name="event class", source=OVERLAY_EVENTS_FILE, line=line_number)
            _require_text(version, field_name="stable id version", source=OVERLAY_EVENTS_FILE, line=line_number)
            try:
                taxon = int(taxon_text)
            except ValueError:
                _raise_build("ILLEGAL_TAXON", "event taxon is not an integer", path=OVERLAY_EVENTS_FILE)
            if taxon not in ALLOWED_TAXON_SET:
                _raise_build("ILLEGAL_TAXON", "event taxon is outside the fixed species scope", path=OVERLAY_EVENTS_FILE)
            if st_id in content.events:
                _raise_build("DUPLICATE_EVENT_ID", "duplicate event id", path=OVERLAY_EVENTS_FILE)
            content.events[st_id] = (display_name, event_class, taxon, version)
            stats["rows_accepted"] = stats.get("rows_accepted", 0) + 1

    # Event -> pathway membership.
    if _overlay_path(directory, OVERLAY_EVENT_PATHWAYS_FILE) is not None:
        stats = _new_file_stats()
        stats_by_file[OVERLAY_EVENT_PATHWAYS_FILE] = stats
        for line_number, fields in _iter_tsv(
            directory / OVERLAY_EVENT_PATHWAYS_FILE,
            expected_fields=2,
            source=OVERLAY_EVENT_PATHWAYS_FILE,
            stats=stats,
        ):
            event_st_id, pathway_st_id = fields
            if event_st_id not in content.events:
                _raise_build("ORPHAN_EVENT_PATHWAY", "event/pathway row references an unknown event", path=OVERLAY_EVENT_PATHWAYS_FILE)
            if pathway_st_id not in content.pathways:
                _raise_build("ORPHAN_EVENT_PATHWAY", "event/pathway row references an unknown pathway", path=OVERLAY_EVENT_PATHWAYS_FILE)
            content.event_pathways.add((event_st_id, pathway_st_id))
            stats["rows_accepted"] = stats.get("rows_accepted", 0) + 1

    # Participants.
    if _overlay_path(directory, OVERLAY_PARTICIPANTS_FILE) is not None:
        stats = _new_file_stats()
        stats_by_file[OVERLAY_PARTICIPANTS_FILE] = stats
        for line_number, fields in _iter_tsv(
            directory / OVERLAY_PARTICIPANTS_FILE,
            expected_fields=4,
            source=OVERLAY_PARTICIPANTS_FILE,
            stats=stats,
        ):
            event_st_id, entity_st_id, role, compartment_st_id = fields
            if role not in PARTICIPANT_ROLES:
                _raise_build("ILLEGAL_PARTICIPANT_ROLE", "participant role is not admitted", path=OVERLAY_PARTICIPANTS_FILE)
            if event_st_id not in content.events:
                _raise_build("ORPHAN_PARTICIPANT", "participant references an unknown event", path=OVERLAY_PARTICIPANTS_FILE)
            if entity_st_id not in content.entities:
                _raise_build("ORPHAN_PARTICIPANT", "participant references an unknown entity", path=OVERLAY_PARTICIPANTS_FILE)
            if compartment_st_id not in content.compartments:
                _raise_build("ORPHAN_PARTICIPANT", "participant references an unknown compartment", path=OVERLAY_PARTICIPANTS_FILE)
            content.participants.add((event_st_id, entity_st_id, role, compartment_st_id))
            stats["rows_accepted"] = stats.get("rows_accepted", 0) + 1

    # Evidence (design §3/§4 evidence index; SGD normalisation belongs to L-4,
    # but the schema and integrity checks live here).
    if _overlay_path(directory, OVERLAY_EVIDENCE_FILE) is not None:
        stats = _new_file_stats()
        stats_by_file[OVERLAY_EVIDENCE_FILE] = stats
        for line_number, fields in _iter_tsv(
            directory / OVERLAY_EVIDENCE_FILE,
            expected_fields=7,
            source=OVERLAY_EVIDENCE_FILE,
            stats=stats,
        ):
            evidence_id, evidence_source, accession, grade, citation, conditions_json, conflict_group = fields
            _require_text(evidence_id, field_name="evidence id", source=OVERLAY_EVIDENCE_FILE, line=line_number)
            _require_text(evidence_source, field_name="evidence source", source=OVERLAY_EVIDENCE_FILE, line=line_number)
            _require_text(accession, field_name="evidence accession", source=OVERLAY_EVIDENCE_FILE, line=line_number)
            if grade not in EVIDENCE_GRADES:
                _raise_build("ILLEGAL_EVIDENCE_GRADE", "evidence grade is not E0/E1/E2", path=OVERLAY_EVIDENCE_FILE)
            canonical_conditions: str | None = None
            if conditions_json:
                try:
                    parsed = json.loads(conditions_json)
                except json.JSONDecodeError:
                    _raise_build("MALFORMED_CONDITIONS_JSON", "conditions_json is not valid JSON", path=OVERLAY_EVIDENCE_FILE)
                canonical_conditions = canonical_json(parsed)
            if evidence_id in content.evidence:
                _raise_build("DUPLICATE_EVIDENCE_ID", "duplicate evidence id", path=OVERLAY_EVIDENCE_FILE)
            content.evidence[evidence_id] = (
                evidence_source,
                accession,
                grade,
                citation or None,
                canonical_conditions,
                conflict_group or None,
            )
            stats["rows_accepted"] = stats.get("rows_accepted", 0) + 1

    if _overlay_path(directory, OVERLAY_EVIDENCE_ENTITIES_FILE) is not None:
        stats = _new_file_stats()
        stats_by_file[OVERLAY_EVIDENCE_ENTITIES_FILE] = stats
        for line_number, fields in _iter_tsv(
            directory / OVERLAY_EVIDENCE_ENTITIES_FILE,
            expected_fields=2,
            source=OVERLAY_EVIDENCE_ENTITIES_FILE,
            stats=stats,
        ):
            evidence_id, entity_st_id = fields
            if evidence_id not in content.evidence:
                _raise_build("ORPHAN_EVIDENCE_ENTITY", "evidence/entity row references unknown evidence", path=OVERLAY_EVIDENCE_ENTITIES_FILE)
            if entity_st_id not in content.entities:
                _raise_build("ORPHAN_EVIDENCE_ENTITY", "evidence/entity row references unknown entity", path=OVERLAY_EVIDENCE_ENTITIES_FILE)
            content.evidence_entities.add((evidence_id, entity_st_id))
            stats["rows_accepted"] = stats.get("rows_accepted", 0) + 1

    if _overlay_path(directory, OVERLAY_EVIDENCE_PATHWAYS_FILE) is not None:
        stats = _new_file_stats()
        stats_by_file[OVERLAY_EVIDENCE_PATHWAYS_FILE] = stats
        for line_number, fields in _iter_tsv(
            directory / OVERLAY_EVIDENCE_PATHWAYS_FILE,
            expected_fields=5,
            source=OVERLAY_EVIDENCE_PATHWAYS_FILE,
            stats=stats,
        ):
            evidence_id, pathway_st_id, method, confidence_text, status = fields
            if evidence_id not in content.evidence:
                _raise_build("ORPHAN_EVIDENCE_PATHWAY", "evidence/pathway row references unknown evidence", path=OVERLAY_EVIDENCE_PATHWAYS_FILE)
            if pathway_st_id not in content.pathways:
                _raise_build("ORPHAN_EVIDENCE_PATHWAY", "evidence/pathway row references unknown pathway", path=OVERLAY_EVIDENCE_PATHWAYS_FILE)
            if not method:
                _raise_build("MALFORMED_FIELD", "evidence/pathway method is empty", path=OVERLAY_EVIDENCE_PATHWAYS_FILE)
            try:
                confidence = float(confidence_text)
            except ValueError:
                _raise_build("MALFORMED_CONFIDENCE", "confidence is not a number", path=OVERLAY_EVIDENCE_PATHWAYS_FILE)
            if not 0.0 <= confidence <= 1.0:
                _raise_build("MALFORMED_CONFIDENCE", "confidence must lie in [0, 1]", path=OVERLAY_EVIDENCE_PATHWAYS_FILE)
            if status not in EVIDENCE_PATHWAY_STATUSES:
                _raise_build("ILLEGAL_EVIDENCE_STATUS", "evidence/pathway status is not admitted", path=OVERLAY_EVIDENCE_PATHWAYS_FILE)
            content.evidence_pathways[(evidence_id, pathway_st_id)] = (method, confidence, status)
            stats["rows_accepted"] = stats.get("rows_accepted", 0) + 1

    if _overlay_path(directory, OVERLAY_CELL_CLASSES_FILE) is not None:
        stats = _new_file_stats()
        stats_by_file[OVERLAY_CELL_CLASSES_FILE] = stats
        for line_number, fields in _iter_tsv(
            directory / OVERLAY_CELL_CLASSES_FILE,
            expected_fields=4,
            source=OVERLAY_CELL_CLASSES_FILE,
            stats=stats,
        ):
            ontology, term_id, raw_label, parent_id = fields
            _require_text(ontology, field_name="ontology", source=OVERLAY_CELL_CLASSES_FILE, line=line_number)
            _require_text(term_id, field_name="term id", source=OVERLAY_CELL_CLASSES_FILE, line=line_number)
            label = _normalise_name(
                raw_label,
                field_name="label",
                source=OVERLAY_CELL_CLASSES_FILE,
                line=line_number,
                stats=stats,
            )
            key = (ontology, term_id)
            if key in content.cell_classes:
                _raise_build("DUPLICATE_CELL_CLASS", "duplicate cell class term", path=OVERLAY_CELL_CLASSES_FILE)
            content.cell_classes[key] = (label, parent_id or None)
            stats["rows_accepted"] = stats.get("rows_accepted", 0) + 1

    if _overlay_path(directory, OVERLAY_CONTEXT_MAPPINGS_FILE) is not None:
        stats = _new_file_stats()
        stats_by_file[OVERLAY_CONTEXT_MAPPINGS_FILE] = stats
        for line_number, fields in _iter_tsv(
            directory / OVERLAY_CONTEXT_MAPPINGS_FILE,
            expected_fields=5,
            source=OVERLAY_CONTEXT_MAPPINGS_FILE,
            stats=stats,
        ):
            context_id, ontology, term_id, scope, status = fields
            _require_text(context_id, field_name="context id", source=OVERLAY_CONTEXT_MAPPINGS_FILE, line=line_number)
            _require_text(scope, field_name="scope", source=OVERLAY_CONTEXT_MAPPINGS_FILE, line=line_number)
            if status not in MAPPING_STATUSES:
                _raise_build("ILLEGAL_MAPPING_STATUS", "context mapping status is not admitted", path=OVERLAY_CONTEXT_MAPPINGS_FILE)
            if (ontology, term_id) not in content.cell_classes:
                _raise_build("ORPHAN_CONTEXT_MAPPING", "context mapping references an unknown cell class", path=OVERLAY_CONTEXT_MAPPINGS_FILE)
            content.context_mappings[(context_id, ontology, term_id)] = (scope, status)
            stats["rows_accepted"] = stats.get("rows_accepted", 0) + 1

    for name, stats in sorted(stats_by_file.items()):
        sources[name] = stats
    return {
        "status": "provided",
        "files": sorted(present),
        "note": (
            "Self-authored/offline structure overlay. It is the only way L-2 may "
            "populate event/participant/compartment rows; a real BioPAX/SBML "
            "parse must produce the same documented TSV contract."
        ),
    }


# ---------------------------------------------------------------------------
# Validation (fail closed before anything is written)


def _hierarchy_cycle(edges: Iterable[tuple[str, str]], nodes: Iterable[str]) -> list[str] | None:
    """Return a deterministic cycle path if the hierarchy has one."""

    adjacency: dict[str, list[str]] = {node: [] for node in sorted(nodes)}
    for parent, child in sorted(edges):
        adjacency.setdefault(parent, []).append(child)
        adjacency.setdefault(child, [])
    state: dict[str, int] = {}
    stack: list[str] = []

    def visit(node: str) -> list[str] | None:
        state[node] = 1
        stack.append(node)
        for child in adjacency.get(node, ()):  # already sorted
            colour = state.get(child, 0)
            if colour == 1:
                start = stack.index(child)
                return stack[start:] + [child]
            if colour == 0:
                found = visit(child)
                if found is not None:
                    return found
        stack.pop()
        state[node] = 2
        return None

    for node in sorted(adjacency):
        if state.get(node, 0) == 0:
            found = visit(node)
            if found is not None:
                return found
    return None


def _validate_content(content: _Content) -> None:
    """Fail-closed validation of all parsed tables."""

    # Species: exactly the two fixed taxa, both present.
    if set(SPECIES_BY_TAXON) != set(ALLOWED_TAXA):  # pragma: no cover - constant guard
        _raise_build("SPECIES_SCOPE_DRIFT", "species table constants diverged")
    if not content.pathways:
        _raise_build("CATALOG_EMPTY", "catalog has no pathways")

    # Pathway taxa and entity taxa must stay in scope (defence in depth: the
    # DDL CHECK/foreign keys also enforce this).
    for st_id, (_name, taxon, _top, _release) in content.pathways.items():
        if taxon not in ALLOWED_TAXON_SET:
            _raise_build("ILLEGAL_TAXON", "pathway taxon is outside the fixed scope", path=st_id)
    for st_id, (_name, _class, taxon) in content.entities.items():
        if taxon is not None and taxon not in ALLOWED_TAXON_SET:
            _raise_build("ILLEGAL_TAXON", "entity taxon is outside the fixed scope", path=st_id)

    # Hierarchy: endpoints, species consistency, cycles, top-level derivation.
    for parent, child in content.edges:
        if parent not in content.pathways or child not in content.pathways:
            _raise_build("ORPHAN_HIERARCHY_EDGE", "hierarchy edge endpoint is missing")
        if content.pathways[parent][1] != content.pathways[child][1]:
            _raise_build("CROSS_SPECIES_HIERARCHY_EDGE", "hierarchy edge crosses species")
    cycle = _hierarchy_cycle(content.edges, content.pathways)
    if cycle is not None:
        _raise_build(
            "HIERARCHY_CYCLE",
            "hierarchy contains a cycle: " + " -> ".join(cycle),
        )
    children = {child for _parent, child in content.edges}
    for st_id, (name, taxon, _is_top, release) in content.pathways.items():
        is_top = 0 if st_id in children else 1
        content.pathways[st_id] = (name, taxon, is_top, release)
    content.top_level_depth = _max_hierarchy_depth(content.edges, content.pathways)

    # Referential checks the foreign keys also enforce, repeated here so a
    # malformed input fails before a database file is even created.
    for event_st_id, pathway_st_id in content.event_pathways:
        if event_st_id not in content.events or pathway_st_id not in content.pathways:
            _raise_build("ORPHAN_EVENT_PATHWAY", "event/pathway row is orphaned")
    for event_st_id, entity_st_id, role, compartment_st_id in content.participants:
        if (
            event_st_id not in content.events
            or entity_st_id not in content.entities
            or compartment_st_id not in content.compartments
        ):
            _raise_build("ORPHAN_PARTICIPANT", "participant row is orphaned")
        if role not in PARTICIPANT_ROLES:
            _raise_build("ILLEGAL_PARTICIPANT_ROLE", "participant role is not admitted")
    for entity_st_id, db, identifier in content.xrefs:
        if entity_st_id not in content.entities:
            _raise_build("ORPHAN_XREF", "xref row is orphaned")
        if not db or not identifier:
            _raise_build("MALFORMED_XREF", "xref db/id is empty")
    for (entity_st_id, pathway_st_id, mapping_source), _code in content.entity_pathways.items():
        if entity_st_id not in content.entities or pathway_st_id not in content.pathways:
            _raise_build("ORPHAN_ENTITY_PATHWAY", "entity/pathway row is orphaned")
        if not mapping_source:
            _raise_build("MALFORMED_ENTITY_PATHWAY", "entity/pathway source is empty")
    for evidence_id, (_source, _accession, grade, _citation, conditions, _conflict) in content.evidence.items():
        if grade not in EVIDENCE_GRADES:
            _raise_build("ILLEGAL_EVIDENCE_GRADE", "evidence grade is not E0/E1/E2", path=evidence_id)
        if conditions is not None:
            try:
                json.loads(conditions)
            except json.JSONDecodeError:
                _raise_build("MALFORMED_CONDITIONS_JSON", "conditions_json is not valid JSON", path=evidence_id)
    for (evidence_id, entity_st_id) in content.evidence_entities:
        if evidence_id not in content.evidence or entity_st_id not in content.entities:
            _raise_build("ORPHAN_EVIDENCE_ENTITY", "evidence/entity row is orphaned")
    for (evidence_id, pathway_st_id), (method, confidence, status) in content.evidence_pathways.items():
        if evidence_id not in content.evidence or pathway_st_id not in content.pathways:
            _raise_build("ORPHAN_EVIDENCE_PATHWAY", "evidence/pathway row is orphaned")
        if not method or status not in EVIDENCE_PATHWAY_STATUSES:
            _raise_build("ILLEGAL_EVIDENCE_STATUS", "evidence/pathway row is malformed")
        if not 0.0 <= float(confidence) <= 1.0:
            _raise_build("MALFORMED_CONFIDENCE", "confidence must lie in [0, 1]")
    for (context_id, ontology, term_id), (scope, status) in content.context_mappings.items():
        if (ontology, term_id) not in content.cell_classes:
            _raise_build("ORPHAN_CONTEXT_MAPPING", "context mapping references an unknown cell class")
        _ = context_id, scope
    for (ontology, term_id), (label, _parent) in content.cell_classes.items():
        if not ontology or not term_id or not label:
            _raise_build("MALFORMED_CELL_CLASS", "cell class row is malformed")


def _max_hierarchy_depth(edges: Iterable[tuple[str, str]], pathways: Mapping[str, Any]) -> int:
    parents: dict[str, list[str]] = {st_id: [] for st_id in pathways}
    for parent, child in edges:
        parents.setdefault(child, []).append(parent)
    memo: dict[str, int] = {}

    def depth(node: str, seen: frozenset[str]) -> int:
        if node in memo:
            return memo[node]
        if node in seen:  # defensive; cycles already rejected
            return 0
        candidates = parents.get(node, ())
        value = 0 if not candidates else 1 + max(depth(parent, seen | {node}) for parent in candidates)
        memo[node] = value
        return value

    return max((depth(st_id, frozenset()) for st_id in pathways), default=0)


# ---------------------------------------------------------------------------
# Build


@dataclass(frozen=True)
class CatalogBuildResult:
    """Paths and digests produced by one deterministic catalog build."""

    database_path: Path
    manifest_path: Path
    manifest: Mapping[str, Any]
    content_digest: str
    database_sha256: str
    database_bytes: int


def _load_source_lock(value: str | Path | Mapping[str, Any] | None) -> dict[str, dict[str, Any]] | None:
    """Load an L-1 source lock (path or mapping) into ``source_id -> record``."""

    if value is None:
        return None
    if isinstance(value, Mapping):
        payload = dict(value)
    else:
        path = Path(value)
        if path.is_symlink() or not path.is_file():
            _raise_build("SOURCE_LOCK_INVALID", "source lock file is missing", path=path.name)
        try:
            payload = json.loads(path.read_bytes().decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            _raise_build("SOURCE_LOCK_INVALID", "source lock is not valid UTF-8 JSON", path=path.name)
    schema = payload.get("schema")
    if not isinstance(schema, str) or not schema.endswith("source_lock/v1"):
        _raise_build("SOURCE_LOCK_INVALID", "source lock schema tag is missing or unsupported")
    records: dict[str, dict[str, Any]] = {}
    for source in payload.get("sources", ()):  # type: ignore[union-attr]
        if not isinstance(source, Mapping):
            continue
        source_id = source.get("source_id")
        if isinstance(source_id, str):
            records[source_id] = dict(source)
    return records


def _license_record(lock_record: Mapping[str, Any] | None) -> dict[str, Any]:
    if lock_record is not None:
        license_value = lock_record.get("license")
        if isinstance(license_value, Mapping) and license_value.get("id"):
            return {
                "id": license_value["id"],
                "uri": license_value.get("uri"),
                "attribution": license_value.get("attribution"),
                "status": license_value.get("status", "unverified"),
            }
    return dict(_REACTOME_LICENSE)


def _source_record(
    *,
    name: str,
    role: str,
    path: Path,
    stats: Mapping[str, Any],
    release: str,
    lock_record: Mapping[str, Any] | None,
    synthetic: bool,
    parser_version: str,
) -> dict[str, Any]:
    declared = _DECLARED_SOURCES.get(name, {})
    raw = path.read_bytes()
    if synthetic:
        url = f"synthetic://stage_l_catalog/{name}"
        actual_url = url
        etag = None
        last_modified = None
        license_value: dict[str, Any] = dict(_FIXTURE_LICENSE)
        source_id = f"synthetic_{Path(name).stem.lower()}"
        row_count_semantics = "self-authored synthetic fixture rows; not real data"
    else:
        url = lock_record.get("url") if lock_record else declared.get("url")
        actual_url = (lock_record.get("actual_url") if lock_record else declared.get("actual_url")) or url
        etag = lock_record.get("etag") if lock_record else declared.get("etag")
        last_modified = lock_record.get("last_modified") if lock_record else declared.get("last_modified")
        if lock_record is not None and lock_record.get("release") not in (None, release):
            _raise_build("SOURCE_RELEASE_MISMATCH", "source lock release differs from the pinned release", path=name)
        license_value = _license_record(lock_record)
        source_id = str((lock_record or {}).get("source_id") or declared.get("source_id") or Path(name).stem)
        row_count_semantics = str(declared.get("row_count_semantics", ""))
        if not url:
            _raise_build("SOURCE_METADATA_MISSING", "source URL is not declared or locked", path=name)
        declared_bytes = (lock_record or {}).get("bytes", declared.get("declared_bytes"))
        declared_sha = (lock_record or {}).get("sha256", declared.get("declared_sha256"))
        if declared_bytes is not None and int(declared_bytes) != len(raw):
            _raise_build(
                "SOURCE_BYTES_MISMATCH",
                "local source bytes do not match the pinned declaration",
                path=name,
                exit_code=EXIT_MISMATCH,
            )
        if declared_sha is not None and str(declared_sha) != sha256_bytes(raw):
            _raise_build(
                "SOURCE_SHA256_MISMATCH",
                "local source SHA-256 does not match the pinned declaration",
                path=name,
                exit_code=EXIT_MISMATCH,
            )
    record: dict[str, Any] = {
        "source_id": source_id,
        "name": name,
        "role": role,
        "url": url,
        "actual_url": actual_url,
        "bytes": len(raw),
        "sha256": sha256_bytes(raw),
        "etag": etag,
        "last_modified": last_modified,
        "release": release,
        "license": license_value,
        "parser_version": parser_version,
        "row_count_semantics": row_count_semantics,
        "rows_read": int(stats.get("rows_read", 0)),
        "rows_accepted": int(stats.get("rows_accepted", 0)),
        "rows_filtered": int(stats.get("rows_filtered", 0)),
        "rows_rejected": int(stats.get("rows_rejected", 0)),
        "rows_collapsed_duplicates": int(stats.get("rows_collapsed_duplicates", 0)),
        "rejection_reasons": dict(sorted(stats.get("rejection_reasons", {}).items())),
        "normalisations": dict(sorted(stats.get("normalisations", {}).items())),
        "rejected_samples": list(stats.get("rejected_samples", ())),
        "optional": bool(declared.get("optional", False)) if not synthetic else False,
        "availability": "synthetic" if synthetic else "local_file",
    }
    return record


def _parse_inputs(
    reactome_dir: Path,
    *,
    release: str,
    lock_records: Mapping[str, dict[str, Any]] | None,
    synthetic: bool,
) -> tuple[_Content, list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Parse every local input, returning content, source records and counts."""

    content = _Content(release=release)
    sources: list[dict[str, Any]] = []
    file_stats: dict[str, dict[str, Any]] = {}

    for name in REQUIRED_INPUT_FILES:
        path = reactome_dir / name
        if not path.exists():
            _raise_build("MISSING_REQUIRED_SOURCE", "required source file is missing", path=name)
        _require_regular_file(path, code="MISSING_REQUIRED_SOURCE")
        stats = _new_file_stats()
        file_stats[name] = stats
        declared = _DECLARED_SOURCES.get(name, {})
        lock_record = (lock_records or {}).get(declared.get("source_id"))
        parser_version = declared.get("parser_version", PARSER_VERSION)
        if name == PATHWAYS_FILE:
            _parse_pathways(path, content, source=name, stats=stats)
        else:
            _parse_relations(path, content, source=name, stats=stats)
        sources.append(
            _source_record(
                name=name,
                role="pathways" if name == PATHWAYS_FILE else "pathways_relation",
                path=path,
                stats=stats,
                release=release,
                lock_record=lock_record,
                synthetic=synthetic,
                parser_version=parser_version,
            )
        )

    for name in OPTIONAL_MAPPING_FILES:
        path = reactome_dir / name
        if not path.exists():
            continue
        _require_regular_file(path, code="OPTIONAL_SOURCE_INVALID")
        stats = _new_file_stats()
        file_stats[name] = stats
        declared = _DECLARED_SOURCES.get(name, {})
        lock_record = (lock_records or {}).get(declared.get("source_id"))
        if name == UNIPROT_MAPPING_FILE:
            _parse_mapping_file(
                path,
                content,
                source=name,
                source_label="UniProt2Reactome",
                entity_namespace="UniProt",
                entity_class="protein",
                stats=stats,
            )
            role = "uniprot_pathway_mapping"
        else:
            _parse_mapping_file(
                path,
                content,
                source=name,
                source_label="NCBI2Reactome",
                entity_namespace="NCBI",
                entity_class="gene",
                stats=stats,
            )
            role = "ncbi_pathway_mapping"
        sources.append(
            _source_record(
                name=name,
                role=role,
                path=path,
                stats=stats,
                release=release,
                lock_record=lock_record,
                synthetic=synthetic,
                parser_version=declared.get("parser_version", PARSER_VERSION),
            )
        )

    overlay_sources: dict[str, dict[str, Any]] = {}
    structure = _parse_overlay(reactome_dir, content, sources=overlay_sources)
    for name, stats in sorted(overlay_sources.items()):
        path = reactome_dir / name
        sources.append(
            _source_record(
                name=name,
                role="structure_overlay",
                path=path,
                stats=stats,
                release=release,
                lock_record=None,
                synthetic=synthetic,
                parser_version="stage_l/structure_overlay/1",
            )
        )
    return content, sources, structure, file_stats


def _counts(content: _Content, structure: Mapping[str, Any]) -> dict[str, Any]:
    per_taxon_pathways: dict[int, int] = {taxon: 0 for taxon in ALLOWED_TAXA}
    per_taxon_top: dict[int, int] = {taxon: 0 for taxon in ALLOWED_TAXA}
    for _st_id, (_name, taxon, is_top, _release) in content.pathways.items():
        per_taxon_pathways[taxon] = per_taxon_pathways.get(taxon, 0) + 1
        if is_top:
            per_taxon_top[taxon] = per_taxon_top.get(taxon, 0) + 1
    overlay_present = structure.get("status") == "provided"
    entity_classes: dict[str, int] = {}
    entity_by_taxon: dict[int, int] = {taxon: 0 for taxon in ALLOWED_TAXA}
    for _st_id, (_name, entity_class, taxon) in content.entities.items():
        entity_classes[entity_class] = entity_classes.get(entity_class, 0) + 1
        if taxon is not None:
            entity_by_taxon[taxon] = entity_by_taxon.get(taxon, 0) + 1
    by_source: dict[str, int] = {}
    for (_entity, _pathway, mapping_source) in content.entity_pathways:
        by_source[mapping_source] = by_source.get(mapping_source, 0) + 1
    grades: dict[str, int] = {grade: 0 for grade in EVIDENCE_GRADES}
    for _evidence_id, row in content.evidence.items():
        grades[row[2]] = grades.get(row[2], 0) + 1
    return {
        "species": len(ALLOWED_TAXA),
        "pathway_total": len(content.pathways),
        "pathway_hsapiens": per_taxon_pathways.get(HUMAN_TAXON_ID, 0),
        "pathway_scerevisiae": per_taxon_pathways.get(YEAST_TAXON_ID, 0),
        "pathway_hierarchy_edges": len(content.edges),
        "pathway_top_level_total": sum(per_taxon_top.values()),
        "pathway_top_level_hsapiens": per_taxon_top.get(HUMAN_TAXON_ID, 0),
        "pathway_top_level_scerevisiae": per_taxon_top.get(YEAST_TAXON_ID, 0),
        "max_hierarchy_depth": content.top_level_depth,
        "event_total": len(content.events) if overlay_present else "unverified",
        "event_hsapiens": (
            sum(1 for row in content.events.values() if row[2] == HUMAN_TAXON_ID)
            if overlay_present
            else "unverified"
        ),
        "event_scerevisiae": (
            sum(1 for row in content.events.values() if row[2] == YEAST_TAXON_ID)
            if overlay_present
            else "unverified"
        ),
        "entity_total": len(content.entities),
        "entity_by_class": dict(sorted(entity_classes.items())),
        "entity_hsapiens": entity_by_taxon.get(HUMAN_TAXON_ID, 0),
        "entity_scerevisiae": entity_by_taxon.get(YEAST_TAXON_ID, 0),
        "entity_pathway_total": len(content.entity_pathways),
        "entity_pathway_by_source": dict(sorted(by_source.items())),
        "xref_total": len(content.xrefs),
        "reaction_hsapiens": "unverified",
        "reaction_scerevisiae": "unverified",
        "reactome_physical_entity_counts": "unverified",
        "compartment_total": len(content.compartments) if overlay_present else "unverified",
        "participant_total": len(content.participants) if overlay_present else "unverified",
        "evidence_total": len(content.evidence),
        "evidence_by_grade": dict(sorted(grades.items())),
        "cell_class_total": len(content.cell_classes),
        "context_mapping_total": len(content.context_mappings),
    }


def _manifest_unverified(structure: Mapping[str, Any], content: _Content) -> list[str]:
    unverified: list[str] = []
    if structure.get("status") != "provided":
        unverified.extend(
            [
                "event_counts",
                "participant_counts",
                "compartment_counts",
            ]
        )
    if not content.entities:
        unverified.append("entity_structure_counts")
    unverified.append("reactome_physical_entity_counts")
    unverified.append("reaction_counts")
    return sorted(unverified)


def _aggregate_rejections(sources: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_reason: dict[str, int] = {}
    samples: list[dict[str, Any]] = []
    for source in sources:
        for reason, count in source.get("rejection_reasons", {}).items():
            by_reason[reason] = by_reason.get(reason, 0) + int(count)
        samples.extend(source.get("rejected_samples", ()))
    samples.sort(key=lambda item: (item["source"], item["line"], item["reason"]))
    collapsed = sum(int(source.get("rows_collapsed_duplicates", 0)) for source in sources)
    return {
        "total": sum(by_reason.values()),
        "by_reason": dict(sorted(by_reason.items())),
        "rows_collapsed_duplicates": collapsed,
        "samples": samples[:10],
    }


def _build_manifest(
    *,
    content: _Content,
    sources: Sequence[Mapping[str, Any]],
    structure: Mapping[str, Any],
    release: str,
    database_filename: str,
    database_bytes: int,
    database_sha256: str,
    content_digest: str,
    build_timestamp_utc: str,
    integrity: Mapping[str, Any],
    synthetic: bool,
) -> dict[str, Any]:
    counts = _counts(content, structure)
    distribution = "repository_fixture" if synthetic else "local_only"
    manifest: dict[str, Any] = {
        "catalog_format": CATALOG_FORMAT,
        "manifest_schema": MANIFEST_SCHEMA,
        "schema_version": CATALOG_SCHEMA_VERSION,
        "schema_additions": [dict(item) for item in SCHEMA_ADDITIONS],
        "reactome_release": release,
        "species_taxa": list(ALLOWED_TAXA),
        "species": [
            {"taxon_id": taxon, "scientific_name": SPECIES_BY_TAXON[taxon]}
            for taxon in ALLOWED_TAXA
        ],
        "database": {
            "filename": database_filename,
            "bytes": database_bytes,
            "sha256": database_sha256,
            "content_digest": content_digest,
        },
        # Design §4 example exposes the database digest at the top level too.
        "database_filename": database_filename,
        "database_bytes": database_bytes,
        "database_sha256": database_sha256,
        "content_digest": content_digest,
        "counts": counts,
        "sources": [dict(source) for source in sources],
        "structure_overlay": dict(structure),
        "rejections": _aggregate_rejections(sources),
        "unverified": _manifest_unverified(structure, content),
        "integrity": {"status": "ok", "checks": dict(integrity)},
        "distribution": distribution,
        "local_only": not synthetic,
        "synthetic": synthetic,
        "no_real_data": synthetic,
        "parser_version": PARSER_VERSION,
        "build_timestamp_utc": build_timestamp_utc,
        "content_digest_excludes": ["build_timestamp_utc"],
        "readiness": dict(READINESS),
        **dict(STRUCTURE_ONLY_FLAGS),
    }
    return manifest


# ---------------------------------------------------------------------------
# SQLite writing and reading


def _connect(path: Path, *, readonly: bool = False) -> sqlite3.Connection:
    if readonly:
        uri = f"file:{path.as_posix()}?mode=ro"
        connection = sqlite3.connect(uri, uri=True)
    else:
        connection = sqlite3.connect(str(path))
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def _write_database(path: Path, content: _Content, *, content_digest: str) -> None:
    """Create the SQLite file deterministically from validated content.

    Inserts run in one transaction in sorted primary-key order after fixed
    PRAGMAs; the file is then VACUUMed and replaced into place.  Nothing here
    reads the clock, the host path or the input directory order.
    """

    temporary = path.with_name(f".{path.name}.building")
    if temporary.exists():
        temporary.unlink()
    connection = sqlite3.connect(str(temporary))
    try:
        connection.execute("PRAGMA page_size = 4096")
        connection.execute("PRAGMA journal_mode = OFF")
        connection.execute("PRAGMA synchronous = OFF")
        connection.execute("PRAGMA temp_store = MEMORY")
        connection.execute("PRAGMA locking_mode = EXCLUSIVE")
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("BEGIN")
        for statement in SCHEMA_DDL:
            connection.execute(statement)
        for statement in INDEX_DDL:
            connection.execute(statement)

        rows = content.table_rows()
        connection.execute(
            "INSERT INTO catalog_meta "
            "(schema_version, reactome_release, built_digest, species_scope_json) "
            "VALUES (?, ?, ?, ?)",
            (
                CATALOG_SCHEMA_VERSION,
                content.release,
                content_digest,
                canonical_json(list(ALLOWED_TAXA)),
            ),
        )
        connection.executemany(
            "INSERT INTO species (taxon_id, scientific_name) VALUES (?, ?)",
            rows["species"],
        )
        connection.executemany(
            "INSERT INTO pathway (st_id, name, taxon_id, is_top_level, source_release) "
            "VALUES (?, ?, ?, ?, ?)",
            rows["pathway"],
        )
        connection.executemany(
            "INSERT INTO pathway_parent (parent_st_id, child_st_id) VALUES (?, ?)",
            rows["pathway_parent"],
        )
        connection.executemany(
            "INSERT INTO event (st_id, display_name, class, taxon_id, stable_id_version) "
            "VALUES (?, ?, ?, ?, ?)",
            rows["event"],
        )
        connection.executemany(
            "INSERT INTO event_pathway (event_st_id, pathway_st_id) VALUES (?, ?)",
            rows["event_pathway"],
        )
        connection.executemany(
            "INSERT INTO entity (st_id, name, entity_class, taxon_id) VALUES (?, ?, ?, ?)",
            rows["entity"],
        )
        connection.executemany(
            "INSERT INTO entity_pathway (entity_st_id, pathway_st_id, source, evidence_code) "
            "VALUES (?, ?, ?, ?)",
            rows["entity_pathway"],
        )
        connection.executemany(
            "INSERT INTO compartment (st_id, name, go_id) VALUES (?, ?, ?)",
            rows["compartment"],
        )
        connection.executemany(
            "INSERT INTO participant "
            "(event_st_id, entity_st_id, role, compartment_st_id) VALUES (?, ?, ?, ?)",
            rows["participant"],
        )
        connection.executemany(
            "INSERT INTO xref (entity_st_id, db, id) VALUES (?, ?, ?)",
            rows["xref"],
        )
        connection.executemany(
            "INSERT INTO evidence "
            "(evidence_id, source, accession, grade, citation, conditions_json, conflict_group) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            rows["evidence"],
        )
        connection.executemany(
            "INSERT INTO evidence_entity (evidence_id, entity_st_id) VALUES (?, ?)",
            rows["evidence_entity"],
        )
        connection.executemany(
            "INSERT INTO evidence_pathway "
            "(evidence_id, pathway_st_id, method, confidence, status) "
            "VALUES (?, ?, ?, ?, ?)",
            rows["evidence_pathway"],
        )
        connection.executemany(
            "INSERT INTO cell_class (ontology, term_id, label, parent_id) VALUES (?, ?, ?, ?)",
            rows["cell_class"],
        )
        connection.executemany(
            "INSERT INTO context_mapping "
            "(context_id, ontology, term_id, scope, mapping_status) VALUES (?, ?, ?, ?, ?)",
            rows["context_mapping"],
        )
        connection.execute("COMMIT")
        connection.execute("VACUUM")
    except Exception:
        connection.close()
        if temporary.exists():
            temporary.unlink()
        raise
    finally:
        try:
            connection.close()
        except sqlite3.Error:  # pragma: no cover - defensive
            pass
    os.replace(temporary, path)


def build_catalog(
    reactome_dir: str | Path,
    output: str | Path,
    *,
    manifest_path: str | Path | None = None,
    source_lock: str | Path | Mapping[str, Any] | None = None,
    build_timestamp_utc: str | None = None,
    fixture_mode: bool = False,
    overwrite: bool = False,
) -> CatalogBuildResult:
    """Build the deterministic Stage L-2 SQLite catalog from local sources.

    ``reactome_dir`` must contain the pinned Reactome release 98
    ``ReactomePathways.txt`` and ``ReactomePathwaysRelation.txt``; optional
    mapping/overlay files are ingested when present and otherwise reported as
    explicitly unverified.  ``output`` is the SQLite file path; the JSON
    manifest defaults to ``<output-stem>.manifest.json`` beside it.

    The output may not be written inside the Cytoweave repository unless
    ``fixture_mode=True`` (which is only for regenerating the self-authored
    CC0 fixture).  No network access is ever performed.
    """

    source_dir = Path(reactome_dir)
    if not source_dir.is_dir():
        _raise_build("INPUT_DIRECTORY_MISSING", "reactome_dir is not a directory")
    output_path = Path(output)
    manifest_target = (
        Path(manifest_path)
        if manifest_path is not None
        else output_path.with_name(f"{output_path.stem}.manifest.json")
    )
    if not fixture_mode:
        for candidate, code in (
            (output_path, "OUTPUT_INSIDE_REPOSITORY"),
            (manifest_target, "OUTPUT_INSIDE_REPOSITORY"),
        ):
            if _is_within(candidate, REPO_ROOT):
                _raise_build(
                    code,
                    "the full catalog database is local-only; writing it inside the repository is refused",
                )
    if output_path.exists() and not overwrite:
        _raise_build("OUTPUT_EXISTS", "output already exists; pass overwrite=True to replace it")
    if manifest_target.exists() and not overwrite:
        _raise_build("OUTPUT_EXISTS", "manifest already exists; pass overwrite=True to replace it")

    synthetic = bool(fixture_mode)
    release = FIXTURE_RELEASE if synthetic else REACTOME_RELEASE
    lock_records = _load_source_lock(source_lock)
    if lock_records is not None and not synthetic:
        locked = lock_records.get(
            _DECLARED_SOURCES.get(PATHWAYS_FILE, {}).get("source_id", "")
        ) or lock_records.get(_DECLARED_SOURCES.get(RELATIONS_FILE, {}).get("source_id", ""))
        if locked is not None and locked.get("release") not in (None, REACTOME_RELEASE):
            _raise_build("SOURCE_RELEASE_MISMATCH", "source lock pins a different Reactome release")

    content, sources, structure, _file_stats = _parse_inputs(
        source_dir, release=release, lock_records=lock_records, synthetic=synthetic
    )
    _validate_content(content)
    content_digest = content.content_digest()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    _write_database(output_path, content, content_digest=content_digest)
    database_bytes = output_path.stat().st_size
    database_sha256 = sha256_file(output_path)

    integrity_report = check_catalog(output_path, expected_content_digest=content_digest)
    if not integrity_report["ok"]:
        first = integrity_report["errors"][0] if integrity_report["errors"] else {}
        _raise_build(
            "BUILT_DATABASE_FAILED_INTEGRITY",
            "the freshly built database failed its own integrity check",
            path=str(first.get("code", "/")),
        )

    timestamp = build_timestamp_utc
    if timestamp is None:
        timestamp = FIXTURE_BUILD_TIMESTAMP if synthetic else _utc_now()
    manifest = _build_manifest(
        content=content,
        sources=sources,
        structure=structure,
        release=release,
        database_filename=output_path.name,
        database_bytes=database_bytes,
        database_sha256=database_sha256,
        content_digest=content_digest,
        build_timestamp_utc=timestamp,
        integrity=integrity_report["integrity"],
        synthetic=synthetic,
    )
    manifest_target.parent.mkdir(parents=True, exist_ok=True)
    manifest_target.write_bytes(_pretty_json(manifest))
    return CatalogBuildResult(
        database_path=output_path,
        manifest_path=manifest_target,
        manifest=manifest,
        content_digest=content_digest,
        database_sha256=database_sha256,
        database_bytes=database_bytes,
    )


# ---------------------------------------------------------------------------
# Integrity verification


def _check_row(check: str, code: str, message: str) -> dict[str, str]:
    return {"check": check, "code": code, "message": message}


def _db_scan_for_forbidden_markers(path: Path) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []
    raw = path.read_bytes()
    for marker in _FORBIDDEN_DB_MARKERS:
        if marker in raw:
            errors.append(
                _check_row(
                    "no_paths_or_timestamps",
                    "FORBIDDEN_DATABASE_CONTENT",
                    f"database bytes contain a forbidden non-deterministic marker ({marker.decode('ascii', 'replace')})",
                )
            )
    repo_bytes = str(REPO_ROOT).encode("utf-8")
    if repo_bytes in raw:
        errors.append(
            _check_row(
                "no_paths_or_timestamps",
                "FORBIDDEN_DATABASE_CONTENT",
                "database bytes contain the repository path",
            )
        )
    return errors


def _schema_errors(connection: sqlite3.Connection) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []
    actual_tables = {
        row[0]
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        )
    }
    expected_tables = set(TABLE_ORDER)
    for missing in sorted(expected_tables - actual_tables):
        errors.append(_check_row("schema", "MISSING_TABLE", f"missing table {missing}"))
    for extra in sorted(actual_tables - expected_tables):
        errors.append(_check_row("schema", "UNEXPECTED_TABLE", f"unexpected table {extra}"))
    for table in TABLE_ORDER:
        if table not in actual_tables:
            continue
        columns = tuple(
            row[1] for row in connection.execute(f"PRAGMA table_info({table})")
        )
        if columns != TABLE_COLUMNS[table]:
            errors.append(
                _check_row("schema", "COLUMN_MISMATCH", f"table {table} columns differ from schema v1")
            )
    actual_indexes = {
        row[0]
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'index' AND name NOT LIKE 'sqlite_%'"
        )
    }
    for statement in INDEX_DDL:
        index_name = statement.split()[2]
        if index_name not in actual_indexes:
            errors.append(_check_row("schema", "MISSING_INDEX", f"missing index {index_name}"))
    return errors


def _meta_errors(connection: sqlite3.Connection, expected_content_digest: str | None) -> tuple[list[dict[str, str]], dict[str, Any]]:
    errors: list[dict[str, str]] = []
    rows = list(connection.execute("SELECT * FROM catalog_meta"))
    if len(rows) != 1:
        errors.append(
            _check_row("meta", "META_ROW_COUNT", f"catalog_meta must contain exactly one row, found {len(rows)}")
        )
        return errors, {}
    row = rows[0]
    meta = {
        "schema_version": row["schema_version"],
        "reactome_release": row["reactome_release"],
        "built_digest": row["built_digest"],
        "species_scope_json": row["species_scope_json"],
    }
    if meta["schema_version"] != CATALOG_SCHEMA_VERSION:
        errors.append(_check_row("meta", "SCHEMA_VERSION_MISMATCH", "catalog_meta schema_version differs"))
    if not meta["reactome_release"]:
        errors.append(_check_row("meta", "RELEASE_MISSING", "catalog_meta reactome_release is empty"))
    digest = meta["built_digest"]
    if not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
        errors.append(_check_row("meta", "DIGEST_MALFORMED", "catalog_meta built_digest is not a SHA-256"))
    try:
        scope = json.loads(meta["species_scope_json"])
    except (TypeError, json.JSONDecodeError):
        errors.append(_check_row("meta", "SPECIES_SCOPE_MALFORMED", "species_scope_json is not JSON"))
        scope = None
    if scope is not None and sorted(scope) != sorted(ALLOWED_TAXA):
        errors.append(_check_row("meta", "SPECIES_SCOPE_MISMATCH", "species_scope_json is not the fixed species scope"))
    if expected_content_digest is not None and digest != expected_content_digest:
        errors.append(_check_row("meta", "EXPECTED_DIGEST_MISMATCH", "built_digest differs from the expected digest"))
    return errors, meta


def _content_digest_from_database(
    connection: sqlite3.Connection, release: str
) -> tuple[str, list[dict[str, str]]]:
    errors: list[dict[str, str]] = []
    tables: dict[str, list[tuple[Any, ...]]] = {}
    queries = {
        "species": "SELECT taxon_id, scientific_name FROM species ORDER BY taxon_id",
        "pathway": "SELECT st_id, name, taxon_id, is_top_level, source_release FROM pathway ORDER BY st_id",
        "pathway_parent": "SELECT parent_st_id, child_st_id FROM pathway_parent ORDER BY parent_st_id, child_st_id",
        "event": "SELECT st_id, display_name, class, taxon_id, stable_id_version FROM event ORDER BY st_id",
        "event_pathway": "SELECT event_st_id, pathway_st_id FROM event_pathway ORDER BY event_st_id, pathway_st_id",
        "entity": "SELECT st_id, name, entity_class, taxon_id FROM entity ORDER BY st_id",
        "entity_pathway": "SELECT entity_st_id, pathway_st_id, source, evidence_code FROM entity_pathway ORDER BY entity_st_id, pathway_st_id, source",
        "compartment": "SELECT st_id, name, go_id FROM compartment ORDER BY st_id",
        "participant": "SELECT event_st_id, entity_st_id, role, compartment_st_id FROM participant ORDER BY event_st_id, entity_st_id, role, compartment_st_id",
        "xref": "SELECT entity_st_id, db, id FROM xref ORDER BY entity_st_id, db, id",
        "evidence": "SELECT evidence_id, source, accession, grade, citation, conditions_json, conflict_group FROM evidence ORDER BY evidence_id",
        "evidence_entity": "SELECT evidence_id, entity_st_id FROM evidence_entity ORDER BY evidence_id, entity_st_id",
        "evidence_pathway": "SELECT evidence_id, pathway_st_id, method, confidence, status FROM evidence_pathway ORDER BY evidence_id, pathway_st_id",
        "cell_class": "SELECT ontology, term_id, label, parent_id FROM cell_class ORDER BY ontology, term_id",
        "context_mapping": "SELECT context_id, ontology, term_id, scope, mapping_status FROM context_mapping ORDER BY context_id, ontology, term_id",
    }
    for table in DATA_TABLE_ORDER:
        try:
            rows = [tuple(row) for row in connection.execute(queries[table])]
        except sqlite3.Error:
            errors.append(_check_row("content_digest", "TABLE_UNREADABLE", f"table {table} cannot be read"))
            rows = []
        tables[table] = rows
    payload = {
        "catalog_format": CATALOG_FORMAT,
        "schema_version": CATALOG_SCHEMA_VERSION,
        "reactome_release": release,
        "species_taxa": list(ALLOWED_TAXA),
        "tables": tables,
    }
    return stable_digest(payload), errors


def _semantic_errors(connection: sqlite3.Connection) -> tuple[list[dict[str, str]], dict[str, Any]]:
    errors: list[dict[str, str]] = []
    counts: dict[str, Any] = {}

    # Required species and illegal taxa (defence in depth over the CHECK/FK).
    species_rows = list(connection.execute("SELECT taxon_id, scientific_name FROM species"))
    actual_species = {int(row["taxon_id"]): str(row["scientific_name"]) for row in species_rows}
    if actual_species != SPECIES_BY_TAXON:
        errors.append(_check_row("species", "SPECIES_SET_MISMATCH", "species table is not exactly the two fixed taxa"))
    for label, query in (
        ("pathway", "SELECT COUNT(*) FROM pathway WHERE taxon_id NOT IN (9606, 4932)"),
        ("event", "SELECT COUNT(*) FROM event WHERE taxon_id NOT IN (9606, 4932)"),
        ("entity", "SELECT COUNT(*) FROM entity WHERE taxon_id IS NOT NULL AND taxon_id NOT IN (9606, 4932)"),
    ):
        illegal = int(connection.execute(query).fetchone()[0])
        if illegal:
            errors.append(_check_row("species", "ILLEGAL_TAXON", f"{label} table contains {illegal} out-of-scope taxa"))

    # Duplicate stable IDs across the stable-ID tables.
    duplicate_ids = list(
        connection.execute(
            "SELECT st_id, COUNT(*) AS n FROM ("
            " SELECT st_id FROM pathway"
            " UNION ALL SELECT st_id FROM event"
            " UNION ALL SELECT st_id FROM entity"
            " UNION ALL SELECT st_id FROM compartment) "
            "GROUP BY st_id HAVING n > 1 ORDER BY st_id"
        )
    )
    if duplicate_ids:
        errors.append(
            _check_row(
                "duplicates",
                "DUPLICATE_STABLE_ID",
                f"{len(duplicate_ids)} stable identifiers occur in more than one row",
            )
        )

    # Orphan hierarchy edges (foreign_key_check also reports these).
    orphan_edges = int(
        connection.execute(
            "SELECT COUNT(*) FROM pathway_parent pp"
            " WHERE NOT EXISTS (SELECT 1 FROM pathway p WHERE p.st_id = pp.parent_st_id)"
            " OR NOT EXISTS (SELECT 1 FROM pathway c WHERE c.st_id = pp.child_st_id)"
        ).fetchone()[0]
    )
    if orphan_edges:
        errors.append(_check_row("orphans", "ORPHAN_HIERARCHY_EDGE", f"{orphan_edges} orphan hierarchy edges"))
    self_loops = int(
        connection.execute("SELECT COUNT(*) FROM pathway_parent WHERE parent_st_id = child_st_id").fetchone()[0]
    )
    if self_loops:
        errors.append(_check_row("hierarchy", "HIERARCHY_SELF_LOOP", f"{self_loops} hierarchy self-loops"))
    cross_species = int(
        connection.execute(
            "SELECT COUNT(*) FROM pathway_parent pp"
            " JOIN pathway p ON p.st_id = pp.parent_st_id"
            " JOIN pathway c ON c.st_id = pp.child_st_id"
            " WHERE p.taxon_id <> c.taxon_id"
        ).fetchone()[0]
    )
    if cross_species:
        errors.append(_check_row("hierarchy", "CROSS_SPECIES_HIERARCHY_EDGE", f"{cross_species} cross-species hierarchy edges"))

    # Cycles.
    edges = [
        (row["parent_st_id"], row["child_st_id"])
        for row in connection.execute("SELECT parent_st_id, child_st_id FROM pathway_parent")
    ]
    nodes = [row["st_id"] for row in connection.execute("SELECT st_id FROM pathway")]
    cycle = _hierarchy_cycle(edges, nodes)
    if cycle is not None:
        errors.append(_check_row("hierarchy", "HIERARCHY_CYCLE", "hierarchy cycle: " + " -> ".join(cycle)))

    # is_top_level consistency in both directions.
    mislabelled = int(
        connection.execute(
            "SELECT COUNT(*) FROM pathway p WHERE"
            " (NOT EXISTS (SELECT 1 FROM pathway_parent pp WHERE pp.child_st_id = p.st_id) AND p.is_top_level <> 1)"
            " OR (EXISTS (SELECT 1 FROM pathway_parent pp WHERE pp.child_st_id = p.st_id) AND p.is_top_level <> 0)"
        ).fetchone()[0]
    )
    if mislabelled:
        errors.append(_check_row("hierarchy", "TOP_LEVEL_MISLABEL", f"{mislabelled} pathways have an inconsistent is_top_level flag"))

    # Vocabulary checks (the CHECK constraints also enforce these on write).
    bad_grades = int(
        connection.execute("SELECT COUNT(*) FROM evidence WHERE grade NOT IN ('E0', 'E1', 'E2')").fetchone()[0]
    )
    if bad_grades:
        errors.append(_check_row("vocabulary", "ILLEGAL_EVIDENCE_GRADE", f"{bad_grades} illegal evidence grades"))
    bad_statuses = int(
        connection.execute(
            "SELECT COUNT(*) FROM evidence_pathway WHERE status NOT IN ('accepted', 'rejected', 'conflicted')"
        ).fetchone()[0]
    )
    if bad_statuses:
        errors.append(_check_row("vocabulary", "ILLEGAL_EVIDENCE_STATUS", f"{bad_statuses} illegal evidence/pathway statuses"))
    bad_confidences = int(
        connection.execute(
            "SELECT COUNT(*) FROM evidence_pathway WHERE confidence < 0.0 OR confidence > 1.0"
        ).fetchone()[0]
    )
    if bad_confidences:
        errors.append(_check_row("vocabulary", "MALFORMED_CONFIDENCE", f"{bad_confidences} out-of-range confidence values"))
    bad_mapping_statuses = int(
        connection.execute(
            "SELECT COUNT(*) FROM context_mapping WHERE mapping_status NOT IN ('resolved', 'unresolved', 'rejected')"
        ).fetchone()[0]
    )
    if bad_mapping_statuses:
        errors.append(_check_row("vocabulary", "ILLEGAL_MAPPING_STATUS", f"{bad_mapping_statuses} illegal mapping statuses"))
    bad_roles = int(
        connection.execute(
            "SELECT COUNT(*) FROM participant WHERE role NOT IN ('input', 'output', 'catalyst', 'regulator')"
        ).fetchone()[0]
    )
    if bad_roles:
        errors.append(_check_row("vocabulary", "ILLEGAL_PARTICIPANT_ROLE", f"{bad_roles} illegal participant roles"))
    for row in connection.execute("SELECT evidence_id, conditions_json FROM evidence WHERE conditions_json IS NOT NULL"):
        try:
            json.loads(row["conditions_json"])
        except (TypeError, json.JSONDecodeError):
            errors.append(
                _check_row(
                    "vocabulary",
                    "MALFORMED_CONDITIONS_JSON",
                    f"evidence {row['evidence_id']} has invalid conditions_json",
                )
            )

    # Counts, used by the manifest cross-check.
    per_taxon = {taxon: 0 for taxon in ALLOWED_TAXA}
    top_per_taxon = {taxon: 0 for taxon in ALLOWED_TAXA}
    for row in connection.execute("SELECT taxon_id, is_top_level FROM pathway"):
        per_taxon[int(row["taxon_id"])] = per_taxon.get(int(row["taxon_id"]), 0) + 1
        if int(row["is_top_level"]):
            top_per_taxon[int(row["taxon_id"])] = top_per_taxon.get(int(row["taxon_id"]), 0) + 1
    counts.update(
        {
            "species": len(actual_species),
            "pathway_total": int(connection.execute("SELECT COUNT(*) FROM pathway").fetchone()[0]),
            "pathway_hsapiens": per_taxon.get(HUMAN_TAXON_ID, 0),
            "pathway_scerevisiae": per_taxon.get(YEAST_TAXON_ID, 0),
            "pathway_hierarchy_edges": int(connection.execute("SELECT COUNT(*) FROM pathway_parent").fetchone()[0]),
            "pathway_top_level_total": sum(top_per_taxon.values()),
            "pathway_top_level_hsapiens": top_per_taxon.get(HUMAN_TAXON_ID, 0),
            "pathway_top_level_scerevisiae": top_per_taxon.get(YEAST_TAXON_ID, 0),
            "event_total": int(connection.execute("SELECT COUNT(*) FROM event").fetchone()[0]),
            "entity_total": int(connection.execute("SELECT COUNT(*) FROM entity").fetchone()[0]),
            "entity_pathway_total": int(connection.execute("SELECT COUNT(*) FROM entity_pathway").fetchone()[0]),
            "xref_total": int(connection.execute("SELECT COUNT(*) FROM xref").fetchone()[0]),
            "compartment_total": int(connection.execute("SELECT COUNT(*) FROM compartment").fetchone()[0]),
            "participant_total": int(connection.execute("SELECT COUNT(*) FROM participant").fetchone()[0]),
            "evidence_total": int(connection.execute("SELECT COUNT(*) FROM evidence").fetchone()[0]),
            "cell_class_total": int(connection.execute("SELECT COUNT(*) FROM cell_class").fetchone()[0]),
            "context_mapping_total": int(connection.execute("SELECT COUNT(*) FROM context_mapping").fetchone()[0]),
        }
    )
    return errors, counts


def check_catalog(
    catalog_path: str | Path,
    manifest: str | Path | Mapping[str, Any] | None = None,
    *,
    expected_content_digest: str | None = None,
) -> dict[str, Any]:
    """Verify a catalog database and (optionally) its sidecar manifest.

    Returns a deterministic, path-free report.  A tampered database produces
    ``ok: False`` with machine-readable errors; :class:`Catalog` then refuses
    to open it.
    """

    path = Path(catalog_path)
    errors: list[dict[str, str]] = []
    report: dict[str, Any] = {
        "schema": CHECK_REPORT_SCHEMA,
        "ok": False,
        "database": {"filename": path.name},
        "network_used": False,
        "manifest_checked": False,
        "errors": errors,
        "integrity": {},
        "counts": {},
    }
    if path.is_symlink():
        errors.append(_check_row("file", "SYMLINK_REFUSED", "catalog database must not be a symlink"))
        return report
    if not path.is_file():
        errors.append(_check_row("file", "FILE_MISSING", "catalog database is missing"))
        return report
    raw = path.read_bytes()
    report["database"].update({"bytes": len(raw), "sha256": sha256_bytes(raw)})
    if not raw.startswith(b"SQLite format 3\x00"):
        errors.append(_check_row("file", "NOT_A_SQLITE_DATABASE", "file is not a SQLite 3 database"))
        return report
    errors.extend(_db_scan_for_forbidden_markers(path))

    try:
        connection = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    except sqlite3.Error as exc:  # pragma: no cover - defensive
        errors.append(_check_row("file", "DATABASE_UNREADABLE", f"cannot open database: {exc}"))
        return report
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        integrity_rows = [row[0] for row in connection.execute("PRAGMA integrity_check")]
        foreign_key_rows = [tuple(row) for row in connection.execute("PRAGMA foreign_key_check")]
        report["integrity"] = {
            "integrity_check": "ok" if integrity_rows == ["ok"] else "failed",
            "foreign_key_check": "ok" if not foreign_key_rows else "failed",
        }
        if integrity_rows != ["ok"]:
            errors.append(_check_row("integrity", "INTEGRITY_CHECK_FAILED", "PRAGMA integrity_check did not return ok"))
        if foreign_key_rows:
            errors.append(
                _check_row(
                    "integrity",
                    "FOREIGN_KEY_CHECK_FAILED",
                    f"PRAGMA foreign_key_check reported {len(foreign_key_rows)} violations",
                )
            )

        schema_errors = _schema_errors(connection)
        errors.extend(schema_errors)
        schema_broken = any(
            item["code"] in {"MISSING_TABLE", "COLUMN_MISMATCH"} for item in schema_errors
        )
        if not schema_broken:
            try:
                meta_errors, meta = _meta_errors(connection, expected_content_digest)
                errors.extend(meta_errors)
                release = str(meta.get("reactome_release", ""))
                digest, digest_errors = _content_digest_from_database(connection, release)
                errors.extend(digest_errors)
                report["content_digest"] = digest
                report["schema_version"] = meta.get("schema_version")
                report["reactome_release"] = release
                if meta.get("built_digest") and digest != meta.get("built_digest"):
                    errors.append(
                        _check_row(
                            "content_digest",
                            "CONTENT_DIGEST_MISMATCH",
                            "recomputed logical content digest differs from catalog_meta.built_digest",
                        )
                    )
                semantic_errors, counts = _semantic_errors(connection)
                errors.extend(semantic_errors)
                report["counts"] = counts
            except sqlite3.Error:
                errors.append(
                    _check_row("integrity", "DATABASE_QUERY_FAILED", "database queries failed during verification")
                )
    finally:
        connection.close()

    if manifest is not None:
        report["manifest_checked"] = True
        manifest_payload = _load_manifest(manifest)
        errors.extend(_manifest_mismatch_errors(manifest_payload, report))
    report["ok"] = not errors
    return report


def _load_manifest(value: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    path = Path(value)
    if path.is_symlink() or not path.is_file():
        _raise_build("MANIFEST_INVALID", "catalog manifest is missing", path=path.name, exit_code=EXIT_MISMATCH)
    try:
        payload = json.loads(path.read_bytes().decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        _raise_build("MANIFEST_INVALID", "catalog manifest is not valid UTF-8 JSON", path=path.name, exit_code=EXIT_MISMATCH)
    if not isinstance(payload, dict):
        _raise_build("MANIFEST_INVALID", "catalog manifest is not a JSON object", path=path.name, exit_code=EXIT_MISMATCH)
    return payload


def _manifest_mismatch_errors(
    manifest: Mapping[str, Any],
    report: Mapping[str, Any],
) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []
    if manifest.get("catalog_format") != CATALOG_FORMAT:
        errors.append(_check_row("manifest", "FORMAT_MISMATCH", "manifest catalog_format differs"))
    if manifest.get("manifest_schema") != MANIFEST_SCHEMA:
        errors.append(_check_row("manifest", "SCHEMA_TAG_MISMATCH", "manifest schema tag differs"))
    if manifest.get("schema_version") != CATALOG_SCHEMA_VERSION:
        errors.append(_check_row("manifest", "SCHEMA_VERSION_MISMATCH", "manifest schema_version differs"))
    if manifest.get("reactome_release") != report.get("reactome_release"):
        errors.append(_check_row("manifest", "RELEASE_MISMATCH", "manifest release differs from the database"))
    if sorted(manifest.get("species_taxa", [])) != sorted(ALLOWED_TAXA):
        errors.append(_check_row("manifest", "SPECIES_SCOPE_MISMATCH", "manifest species scope differs"))
    database = manifest.get("database")
    if not isinstance(database, Mapping):
        errors.append(_check_row("manifest", "DATABASE_RECORD_MISSING", "manifest has no database record"))
    else:
        recorded = report.get("database", {})
        if database.get("sha256") != recorded.get("sha256"):
            errors.append(_check_row("manifest", "DATABASE_SHA256_MISMATCH", "database SHA-256 differs from the manifest"))
        if database.get("bytes") != recorded.get("bytes"):
            errors.append(_check_row("manifest", "DATABASE_BYTES_MISMATCH", "database bytes differ from the manifest"))
        if database.get("content_digest") != report.get("content_digest"):
            errors.append(_check_row("manifest", "CONTENT_DIGEST_MISMATCH", "content digest differs from the manifest"))
        for alias in ("database_sha256", "database_bytes", "content_digest"):
            if manifest.get(alias) != database.get(alias.replace("database_", "")):
                errors.append(
                    _check_row("manifest", "TOP_LEVEL_ALIAS_MISMATCH", f"top-level {alias} differs from the database record")
                )
    manifest_counts = manifest.get("counts")
    if not isinstance(manifest_counts, Mapping):
        errors.append(_check_row("manifest", "COUNTS_MISSING", "manifest has no counts record"))
    else:
        actual_counts = report.get("counts", {})
        for key, value in manifest_counts.items():
            if not isinstance(value, int):
                continue  # explicitly unverified fields are never fabricated
            if key in actual_counts and actual_counts[key] != value:
                errors.append(
                    _check_row(
                        "manifest",
                        "COUNT_MISMATCH",
                        f"manifest count {key} differs from the database",
                    )
                )
    distribution = manifest.get("distribution")
    if distribution not in ("local_only", "repository_fixture"):
        errors.append(_check_row("manifest", "DISTRIBUTION_INVALID", "manifest distribution is not admitted"))
    if manifest.get("synthetic") is True and manifest.get("no_real_data") is not True:
        errors.append(_check_row("manifest", "SYNTHETIC_FLAG_INCONSISTENT", "synthetic manifest must declare no_real_data"))
    readiness = manifest.get("readiness")
    if not isinstance(readiness, Mapping):
        errors.append(_check_row("manifest", "READINESS_MISSING", "manifest has no readiness record"))
    else:
        for key, value in READINESS.items():
            if readiness.get(key) is not value:
                errors.append(_check_row("manifest", "READINESS_MISMATCH", f"readiness flag {key} differs"))
        if readiness.get("catalog_query_ready") is not True:
            errors.append(_check_row("manifest", "READINESS_MISMATCH", "catalog_query_ready must be true"))
    for key, expected in STRUCTURE_ONLY_FLAGS.items():
        if manifest.get(key) is not expected:
            errors.append(_check_row("manifest", "STRUCTURE_ONLY_FLAG_MISMATCH", f"{key} must be false"))
    return errors


def verify_catalog(
    catalog_path: str | Path,
    manifest: str | Path | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Alias for :func:`check_catalog` (explicit verification naming)."""

    return check_catalog(catalog_path, manifest)


# ---------------------------------------------------------------------------
# Read-only query API (structure only; readiness closed)


@dataclass(frozen=True)
class PathwayRecord:
    st_id: str
    name: str
    taxon_id: int
    is_top_level: bool
    source_release: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "pathway_id": self.st_id,
            "name": self.name,
            "taxon_id": self.taxon_id,
            "is_top_level": self.is_top_level,
            "source_release": self.source_release,
        }


@dataclass(frozen=True)
class XrefRecord:
    db: str
    id: str

    def to_dict(self) -> dict[str, str]:
        return {"db": self.db, "id": self.id}


@dataclass(frozen=True)
class EntityRecord:
    st_id: str
    name: str | None
    entity_class: str
    taxon_id: int | None
    xrefs: tuple[XrefRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.st_id,
            "name": self.name,
            "entity_class": self.entity_class,
            "taxon_id": self.taxon_id,
            "xrefs": [xref.to_dict() for xref in self.xrefs],
        }


@dataclass(frozen=True)
class PathwayNode:
    pathway: PathwayRecord
    children: tuple["PathwayNode", ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.pathway.to_dict(),
            "children": [child.to_dict() for child in self.children],
        }


def _pathway_from_row(row: sqlite3.Row) -> PathwayRecord:
    return PathwayRecord(
        st_id=str(row["st_id"]),
        name=str(row["name"]),
        taxon_id=int(row["taxon_id"]),
        is_top_level=bool(row["is_top_level"]),
        source_release=str(row["source_release"]),
    )


def _entity_from_row(row: sqlite3.Row, xrefs: tuple[XrefRecord, ...]) -> EntityRecord:
    taxon = row["taxon_id"]
    return EntityRecord(
        st_id=str(row["st_id"]),
        name=None if row["name"] is None else str(row["name"]),
        entity_class=str(row["entity_class"]),
        taxon_id=None if taxon is None else int(taxon),
        xrefs=xrefs,
    )


class Catalog:
    """Read-only, structure-only view over one verified catalog database.

    Opening a database runs :func:`check_catalog` first; a tampered database is
    refused instead of being queried.  Every response is a plain JSON-safe
    object with permanently closed readiness flags (design §6).
    """

    def __init__(self, path: Path, connection: sqlite3.Connection, report: Mapping[str, Any]) -> None:
        self._path = path
        self._connection = connection
        self._report = report

    @classmethod
    def open(cls, catalog_path: str | Path, *, verify: bool = True) -> "Catalog":
        path = Path(catalog_path)
        report = check_catalog(path)
        if verify and not report["ok"]:
            first = report["errors"][0] if report["errors"] else {}
            raise CatalogError(
                [
                    _diagnostic(
                        "/database",
                        str(first.get("code", "CATALOG_INVALID")),
                        str(first.get("message", "catalog database failed verification")),
                    )
                ],
                message="catalog database failed integrity verification",
                exit_code=EXIT_MISMATCH,
            )
        connection = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return cls(path, connection, report)

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> "Catalog":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # -- metadata -----------------------------------------------------------

    def _meta(self) -> sqlite3.Row:
        return self._connection.execute("SELECT * FROM catalog_meta").fetchone()

    @property
    def schema_version(self) -> int:
        return int(self._meta()["schema_version"])

    @property
    def reactome_release(self) -> str:
        return str(self._meta()["reactome_release"])

    @property
    def content_digest(self) -> str:
        return str(self._meta()["built_digest"])

    @property
    def database_filename(self) -> str:
        return self._path.name

    def species(self) -> tuple[dict[str, Any], ...]:
        return tuple(
            {"taxon_id": int(row["taxon_id"]), "scientific_name": str(row["scientific_name"])}
            for row in self._connection.execute(
                "SELECT taxon_id, scientific_name FROM species ORDER BY taxon_id"
            )
        )

    # -- pathways -----------------------------------------------------------

    def list_pathways(self, taxon_id: int | None = None) -> tuple[PathwayRecord, ...]:
        if taxon_id is None:
            rows = self._connection.execute("SELECT * FROM pathway ORDER BY st_id")
        else:
            self._require_taxon(taxon_id)
            rows = self._connection.execute(
                "SELECT * FROM pathway WHERE taxon_id = ? ORDER BY st_id", (taxon_id,)
            )
        return tuple(_pathway_from_row(row) for row in rows)

    def get_pathway(self, pathway_st_id: str) -> PathwayRecord | None:
        row = self._connection.execute(
            "SELECT * FROM pathway WHERE st_id = ?", (pathway_st_id,)
        ).fetchone()
        return None if row is None else _pathway_from_row(row)

    def pathway_children(self, pathway_st_id: str) -> tuple[PathwayRecord, ...]:
        rows = self._connection.execute(
            "SELECT p.* FROM pathway p JOIN pathway_parent pp ON pp.child_st_id = p.st_id "
            "WHERE pp.parent_st_id = ? ORDER BY p.st_id",
            (pathway_st_id,),
        )
        return tuple(_pathway_from_row(row) for row in rows)

    def pathway_ancestors(self, pathway_st_id: str) -> tuple[PathwayRecord, ...]:
        rows = self._connection.execute(
            "WITH RECURSIVE ancestors(st_id) AS ("
            " SELECT parent_st_id FROM pathway_parent WHERE child_st_id = ?"
            " UNION SELECT pp.parent_st_id FROM pathway_parent pp"
            " JOIN ancestors a ON pp.child_st_id = a.st_id) "
            "SELECT p.* FROM pathway p JOIN ancestors a ON p.st_id = a.st_id ORDER BY p.st_id",
            (pathway_st_id,),
        )
        return tuple(_pathway_from_row(row) for row in rows)

    def pathway_tree(self, taxon_id: int) -> tuple[PathwayNode, ...]:
        self._require_taxon(taxon_id)
        pathways = self.list_pathways(taxon_id)
        by_id = {record.st_id: record for record in pathways}
        children: dict[str, list[str]] = {st_id: [] for st_id in by_id}
        has_parent: set[str] = set()
        for row in self._connection.execute(
            "SELECT pp.parent_st_id, pp.child_st_id FROM pathway_parent pp"
            " JOIN pathway p ON p.st_id = pp.child_st_id WHERE p.taxon_id = ?",
            (taxon_id,),
        ):
            parent, child = str(row[0]), str(row[1])
            if parent in by_id and child in by_id:
                children.setdefault(parent, []).append(child)
                has_parent.add(child)
        for children_list in children.values():
            children_list.sort()

        def build(st_id: str, seen: frozenset[str]) -> PathwayNode:
            if st_id in seen:  # pragma: no cover - verification rejects cycles first
                raise CatalogError(
                    [_diagnostic("/pathway_tree", "HIERARCHY_CYCLE", "hierarchy cycle at query time")],
                    message="hierarchy cycle detected",
                )
            return PathwayNode(
                pathway=by_id[st_id],
                children=tuple(
                    build(child, seen | {st_id}) for child in children.get(st_id, ())
                ),
            )

        roots = sorted(
            st_id for st_id in by_id if st_id not in has_parent
        )
        return tuple(build(root, frozenset()) for root in roots)

    # -- entities -----------------------------------------------------------

    def _pathway_ids(self, pathway_st_id: str, include_descendants: bool) -> tuple[str, ...]:
        if not include_descendants:
            return (pathway_st_id,)
        rows = self._connection.execute(
            "WITH RECURSIVE subtree(st_id) AS ("
            " SELECT ? UNION SELECT pp.child_st_id FROM pathway_parent pp"
            " JOIN subtree s ON pp.parent_st_id = s.st_id) "
            "SELECT st_id FROM subtree ORDER BY st_id",
            (pathway_st_id,),
        )
        return tuple(str(row[0]) for row in rows)

    def pathway_entities(
        self, pathway_st_id: str, *, include_descendants: bool = False
    ) -> tuple[EntityRecord, ...]:
        pathway_ids = self._pathway_ids(pathway_st_id, include_descendants)
        placeholders = ",".join("?" for _ in pathway_ids)
        entity_ids: set[str] = set()
        for row in self._connection.execute(
            f"SELECT DISTINCT entity_st_id FROM entity_pathway WHERE pathway_st_id IN ({placeholders})",
            pathway_ids,
        ):
            entity_ids.add(str(row[0]))
        for row in self._connection.execute(
            "SELECT DISTINCT pa.entity_st_id FROM participant pa"
            " JOIN event_pathway ep ON ep.event_st_id = pa.event_st_id"
            f" WHERE ep.pathway_st_id IN ({placeholders})",
            pathway_ids,
        ):
            entity_ids.add(str(row[0]))
        return self._entities_by_id(entity_ids)

    def _entities_by_id(self, entity_ids: Iterable[str]) -> tuple[EntityRecord, ...]:
        ordered = sorted(set(entity_ids))
        if not ordered:
            return ()
        placeholders = ",".join("?" for _ in ordered)
        xrefs: dict[str, list[XrefRecord]] = {entity_id: [] for entity_id in ordered}
        for row in self._connection.execute(
            f"SELECT entity_st_id, db, id FROM xref WHERE entity_st_id IN ({placeholders})"
            " ORDER BY entity_st_id, db, id",
            ordered,
        ):
            xrefs[str(row[0])].append(XrefRecord(db=str(row[1]), id=str(row[2])))
        records: list[EntityRecord] = []
        for row in self._connection.execute(
            f"SELECT * FROM entity WHERE st_id IN ({placeholders}) ORDER BY st_id", ordered
        ):
            entity_id = str(row["st_id"])
            records.append(_entity_from_row(row, tuple(xrefs.get(entity_id, ()))))
        return tuple(records)

    def entity_pathways(self, entity_st_id: str) -> tuple[PathwayRecord, ...]:
        rows = self._connection.execute(
            "SELECT p.* FROM pathway p JOIN entity_pathway ep ON ep.pathway_st_id = p.st_id"
            " WHERE ep.entity_st_id = ? ORDER BY p.st_id",
            (entity_st_id,),
        )
        return tuple(_pathway_from_row(row) for row in rows)

    # -- search -------------------------------------------------------------

    def search(
        self,
        query: str,
        *,
        taxon_id: int | None = None,
        limit: int | None = None,
    ) -> dict[str, Any]:
        if not isinstance(query, str) or not query.strip():
            _raise_build("SEARCH_QUERY_EMPTY", "search query must be a non-empty string")
        if taxon_id is not None:
            self._require_taxon(taxon_id)
        if limit is not None and limit < 0:
            _raise_build("SEARCH_LIMIT_INVALID", "search limit must be non-negative")
        pattern = f"%{_escape_like(query.strip().lower())}%"
        pathway_params: list[Any] = []
        pathway_sql = "SELECT * FROM pathway WHERE lower(name) LIKE ? ESCAPE '\\'"
        pathway_params.append(pattern)
        if taxon_id is not None:
            pathway_sql += " AND taxon_id = ?"
            pathway_params.append(taxon_id)
        pathway_sql += " ORDER BY st_id"
        pathways = [
            _pathway_from_row(row) for row in self._connection.execute(pathway_sql, pathway_params)
        ]
        entity_sql = (
            "SELECT DISTINCT e.* FROM entity e WHERE ("
            " lower(COALESCE(e.name, '')) LIKE ? ESCAPE '\\'"
            " OR lower(e.st_id) LIKE ? ESCAPE '\\'"
            " OR EXISTS (SELECT 1 FROM xref x WHERE x.entity_st_id = e.st_id"
            " AND lower(x.id) LIKE ? ESCAPE '\\'))"
        )
        entity_params: list[Any] = [pattern, pattern, pattern]
        if taxon_id is not None:
            entity_sql += " AND e.taxon_id = ?"
            entity_params.append(taxon_id)
        entity_sql += " ORDER BY e.st_id"
        entity_rows = list(self._connection.execute(entity_sql, entity_params))
        entity_records = self._entities_by_id([str(row["st_id"]) for row in entity_rows])
        if taxon_id is not None:
            entity_records = tuple(item for item in entity_records if item.taxon_id == taxon_id)
        truncated = False
        if limit is not None:
            total = len(pathways) + len(entity_records)
            pathways = pathways[:limit]
            remaining = max(limit - len(pathways), 0)
            entity_records = entity_records[:remaining]
            truncated = total > len(pathways) + len(entity_records)
        return {
            "schema": SEARCH_RESPONSE_SCHEMA,
            "query": query,
            "taxon_id": taxon_id,
            "pathways": [record.to_dict() for record in pathways],
            "entities": [record.to_dict() for record in entity_records],
            "truncated": truncated,
            "catalog_content_digest": self.content_digest,
            "structure_only": True,
            "readiness": dict(READINESS),
            **dict(STRUCTURE_ONLY_FLAGS),
        }

    # -- evidence and context candidates ------------------------------------

    def pathway_evidence(self, pathway_st_id: str) -> tuple[dict[str, Any], ...]:
        rows = self._connection.execute(
            "SELECT e.*, ep.method, ep.confidence, ep.status FROM evidence_pathway ep"
            " JOIN evidence e ON e.evidence_id = ep.evidence_id"
            " WHERE ep.pathway_st_id = ? ORDER BY e.evidence_id",
            (pathway_st_id,),
        )
        return tuple(
            {
                "evidence_id": str(row["evidence_id"]),
                "source": str(row["source"]),
                "accession": str(row["accession"]),
                "grade": str(row["grade"]),
                "citation": row["citation"],
                "conditions_json": row["conditions_json"],
                "conflict_group": row["conflict_group"],
                "method": str(row["method"]),
                "confidence": float(row["confidence"]),
                "status": str(row["status"]),
            }
            for row in rows
        )

    def context_candidates(
        self,
        context: int | Mapping[str, Any],
        *,
        search: str | None = None,
        pathway_ids: Iterable[str] | None = None,
        top_level_only: bool = False,
        limit: int | None = None,
    ) -> dict[str, Any]:
        """Return structural candidate pathways for one context (design §6).

        L-2 performs structural taxon filtering only; ontology/superclass
        resolution and evidence admission belong to L-3/L-4/L-5.  The response
        always carries the permanently closed readiness flags.
        """

        refusal_reasons: list[str] = []
        requested = _context_taxa(context, refusal_reasons)
        if refusal_reasons:
            return _candidate_response(
                content_digest=self.content_digest,
                context_status="refused",
                taxon_id=requested[0] if len(requested) == 1 else None,
                candidates=[],
                refusal_reasons=refusal_reasons,
            )
        taxon_id = requested[0]
        selected = list(self.list_pathways(taxon_id))
        if pathway_ids is not None:
            wanted = {str(item) for item in pathway_ids}
            selected = [record for record in selected if record.st_id in wanted]
        if top_level_only:
            selected = [record for record in selected if record.is_top_level]
        if search is not None:
            needle = search.strip().lower()
            selected = [record for record in selected if needle in record.name.lower()]
        selected.sort(key=lambda record: record.st_id)
        truncated = False
        if limit is not None:
            truncated = len(selected) > limit
            selected = selected[: max(limit, 0)]
        evidence_by_pathway = self._evidence_index([record.st_id for record in selected])
        candidates = [
            self._candidate_for(record, evidence_by_pathway.get(record.st_id, ()))
            for record in selected
        ]
        response = _candidate_response(
            content_digest=self.content_digest,
            context_status="valid",
            taxon_id=taxon_id,
            candidates=candidates,
            refusal_reasons=[],
        )
        response["truncated"] = truncated
        return response

    def _evidence_index(
        self, pathway_ids: Sequence[str]
    ) -> dict[str, list[dict[str, Any]]]:
        if not pathway_ids:
            return {}
        placeholders = ",".join("?" for _ in pathway_ids)
        index: dict[str, list[dict[str, Any]]] = {pathway_id: [] for pathway_id in pathway_ids}
        for row in self._connection.execute(
            f"SELECT ep.pathway_st_id, e.evidence_id, e.grade, ep.status FROM evidence_pathway ep"
            f" JOIN evidence e ON e.evidence_id = ep.evidence_id"
            f" WHERE ep.pathway_st_id IN ({placeholders}) ORDER BY e.evidence_id",
            list(pathway_ids),
        ):
            index[str(row["pathway_st_id"])].append(
                {
                    "evidence_id": str(row["evidence_id"]),
                    "grade": str(row["grade"]),
                    "status": str(row["status"]),
                }
            )
        return index

    def _candidate_for(
        self,
        record: PathwayRecord,
        evidence_rows: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        accepted = [
            str(row["evidence_id"]) for row in evidence_rows if row["status"] == "accepted"
        ]
        conflicts = sorted(
            str(row["evidence_id"]) for row in evidence_rows if row["status"] == "conflicted"
        )
        grade = "E0"
        accepted_rows = [row for row in evidence_rows if row["status"] == "accepted"]
        if accepted_rows:
            grade = max(str(row["grade"]) for row in accepted_rows)
        missing: list[str] = []
        if not accepted_rows:
            missing.append("sgd_evidence_not_admitted")
        event_count = int(
            self._connection.execute(
                "SELECT COUNT(*) FROM event_pathway WHERE pathway_st_id = ?",
                (record.st_id,),
            ).fetchone()[0]
        )
        if event_count == 0:
            missing.append("reactome_event_structure_unverified")
        entity_count = int(
            self._connection.execute(
                "SELECT COUNT(*) FROM entity_pathway WHERE pathway_st_id = ?",
                (record.st_id,),
            ).fetchone()[0]
        )
        if entity_count == 0:
            missing.append("reactome_entity_structure_unverified")
        if record.taxon_id == HUMAN_TAXON_ID:
            missing.append("human_bulk_evidence_not_admitted")
        missing = sorted(set(missing))
        return {
            "pathway_id": record.st_id,
            "name": record.name,
            "taxon_id": record.taxon_id,
            "is_top_level": record.is_top_level,
            "evidence": accepted,
            "grade": grade,
            "missing": missing,
            "conflicts": conflicts,
            "matched_via_superclass": False,
        }

    # -- guards -------------------------------------------------------------

    def _require_taxon(self, taxon_id: int) -> None:
        if taxon_id not in ALLOWED_TAXON_SET:
            _raise_build("ILLEGAL_TAXON", "taxon_id is outside the fixed species scope")

    def audit_structure_only(self, response: Mapping[str, Any]) -> None:
        """Refuse any response that opens a numeric/evidence/execution gate."""

        readiness = response.get("readiness")
        if not isinstance(readiness, Mapping):
            _raise_build("RESPONSE_NOT_STRUCTURE_ONLY", "response has no readiness record")
        for key in ("overlay_ready", "g4_ready", "fit_ready", "identify_ready", "execute_ready"):
            if readiness.get(key):
                _raise_build("RESPONSE_NOT_STRUCTURE_ONLY", f"readiness flag {key} must stay false")
        if response.get("executable") or response.get("evidence_admitted"):
            _raise_build("RESPONSE_NOT_STRUCTURE_ONLY", "structural catalog responses are never executable evidence")


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _context_taxa(context: int | Mapping[str, Any], refusal_reasons: list[str]) -> list[int]:
    taxa: list[Any] = []
    if isinstance(context, bool) or not isinstance(context, (int, Mapping)):
        refusal_reasons.append("CONTEXT_SCHEMA_INVALID")
        return []
    if isinstance(context, int):
        taxa = [context]
    else:
        if "taxon_ids" in context:
            candidate = context["taxon_ids"]
            if not isinstance(candidate, (list, tuple)):
                refusal_reasons.append("CONTEXT_SCHEMA_INVALID")
                return []
            taxa = list(candidate)
        elif "taxon_id" in context:
            taxa = [context["taxon_id"]]
        else:
            refusal_reasons.append("CONTEXT_SCHEMA_INVALID")
            return []
    normalised: list[int] = []
    for taxon in taxa:
        if isinstance(taxon, bool) or not isinstance(taxon, int):
            refusal_reasons.append("CONTEXT_SCHEMA_INVALID")
            return []
        normalised.append(int(taxon))
    distinct = sorted(set(normalised))
    if len(distinct) > 1:
        refusal_reasons.append("CROSS_SPECIES_CONTEXT")
        return distinct
    if not distinct:
        refusal_reasons.append("CONTEXT_SCHEMA_INVALID")
        return []
    if distinct[0] not in ALLOWED_TAXON_SET:
        refusal_reasons.append("CONTEXT_TAXON_MISMATCH")
        return distinct
    return distinct


def _candidate_response(
    *,
    content_digest: str,
    context_status: str,
    taxon_id: int | None,
    candidates: Sequence[Mapping[str, Any]],
    refusal_reasons: Sequence[str],
) -> dict[str, Any]:
    return {
        "schema": CANDIDATE_RESPONSE_SCHEMA,
        "context_status": context_status,
        "taxon_id": taxon_id,
        "candidates": [dict(candidate) for candidate in candidates],
        "candidate_count": len(candidates),
        "refusal_reasons": list(refusal_reasons),
        "catalog_content_digest": content_digest,
        "structure_only": True,
        "readiness": dict(READINESS),
        **dict(STRUCTURE_ONLY_FLAGS),
    }


def load_catalog(catalog_path: str | Path, *, verify: bool = True) -> Catalog:
    """Open a verified read-only catalog (convenience wrapper)."""

    return Catalog.open(catalog_path, verify=verify)


# ---------------------------------------------------------------------------
# Committed self-authored fixture
#
# The fixture is metadata plus tiny, clearly synthetic TSV rows and a tiny
# SQLite build.  It contains no real Reactome slice: no real pathway ID, no
# real UniProt/NCBI accession and no real ontology term appears here.

_FIXTURE_README = """# Stage L-2 synthetic pathway-catalog fixture

This directory is a **self-authored, synthetic** Stage L-2 fixture (CC0 1.0).
It contains **no real Reactome slices**: every pathway stable ID, UniProt/NCBI
accession, Ontology term and evidence accession below is fabricated on purpose
and must never be used as real data.

Contents:

* `ReactomePathways.txt`, `ReactomePathwaysRelation.txt` -- tiny synthetic
  TSV files with the same column contract as the pinned official files.
* `UniProt2Reactome_All_Levels.txt`, `NCBI2Reactome_All_Levels.txt` -- tiny
  synthetic entity/pathway mapping files (including one duplicate pair with
  two evidence codes and one deliberately orphaned pathway target so the
  rejection accounting is exercised).
* `stage_l_*.tsv` -- the documented structure-overlay TSV contract (events,
  event/pathway links, compartments, participants, evidence, cell classes and
  context mappings).  A real build reads the same contract when an offline
  BioPAX/SBML parser produces it.
* `catalog.sqlite` -- the tiny built catalog.
* `catalog.manifest.json` -- the deterministic build manifest for that database.
* `manifest.json` -- this fixture manifest, pinning every file by byte length
  and SHA-256.

Everything here is generated by
`cytoweave.stage_l_catalog.write_fixture()` and checked offline by
`python3 -m cytoweave.stage_l_catalog check --fixture`.
"""


def _tsv_bytes(*, header: Sequence[str], rows: Sequence[Sequence[str]]) -> bytes:
    lines = [
        "# SYNTHETIC FIXTURE: self-authored by Cytoweave; CC0-1.0; never use as real data."
    ]
    lines.extend(header)
    lines.extend("\t".join(row) for row in rows)
    return ("\n".join(lines) + "\n").encode("utf-8")


def _fixture_input_files() -> dict[str, bytes]:
    """Return the self-authored synthetic input files as ``name -> bytes``."""

    pathways = [
        ("R-SYN-1001", "Synthetic human pathway root A", "Homo sapiens"),
        ("R-SYN-1002", "Synthetic human pathway child A1", "Homo sapiens"),
        ("R-SYN-1003", "Synthetic human pathway child A2", "Homo sapiens"),
        ("R-SYN-1004", "Synthetic human pathway leaf A1a", "Homo sapiens"),
        ("R-SYN-2001", "Synthetic yeast pathway root B", "Saccharomyces cerevisiae"),
        ("R-SYN-2002", "Synthetic yeast pathway child B1", "Saccharomyces cerevisiae"),
        ("R-SYN-2003", "Synthetic yeast pathway child B2", "Saccharomyces cerevisiae"),
        ("R-SYN-9001", "Synthetic out-of-scope pathway", "Drosophila melanogaster"),
        ("R-SYN-9002", "Synthetic out-of-scope pathway 2", "Mus musculus"),
    ]
    relations = [
        ("R-SYN-1001", "R-SYN-1002"),
        ("R-SYN-1001", "R-SYN-1003"),
        ("R-SYN-1002", "R-SYN-1004"),
        ("R-SYN-2001", "R-SYN-2002"),
        ("R-SYN-2001", "R-SYN-2003"),
        ("R-SYN-9001", "R-SYN-9002"),
    ]
    uniprot = [
        ("P0SYN001", "R-SYN-1002", "https://example.invalid/PathwayBrowser/#/R-SYN-1002", "Synthetic human pathway child A1", "TAS", "Homo sapiens"),
        ("P0SYN001", "R-SYN-1002", "https://example.invalid/PathwayBrowser/#/R-SYN-1002", "Synthetic human pathway child A1", "IEA", "Homo sapiens"),
        ("P0SYN001", "R-SYN-1001", "https://example.invalid/PathwayBrowser/#/R-SYN-1001", "Synthetic human pathway root A", "IEA", "Homo sapiens"),
        ("P0SYN002", "R-SYN-1003", "https://example.invalid/PathwayBrowser/#/R-SYN-1003", "Synthetic human pathway child A2", "IEA", "Homo sapiens"),
        ("P0SYN003", "R-SYN-2002", "https://example.invalid/PathwayBrowser/#/R-SYN-2002", "Synthetic yeast pathway child B1", "TAS", "Saccharomyces cerevisiae"),
        ("P0SYN003", "R-SYN-2001", "https://example.invalid/PathwayBrowser/#/R-SYN-2001", "Synthetic yeast pathway root B", "IEA", "Saccharomyces cerevisiae"),
        ("P0SYN004", "R-SYN-3001", "https://example.invalid/PathwayBrowser/#/R-SYN-3001", "Synthetic missing pathway", "IEA", "Homo sapiens"),
        ("P0SYN005", "R-SYN-9001", "https://example.invalid/PathwayBrowser/#/R-SYN-9001", "Synthetic out-of-scope pathway", "IEA", "Drosophila melanogaster"),
    ]
    ncbi = [
        ("10001", "R-SYN-1002", "https://example.invalid/PathwayBrowser/#/R-SYN-1002", "Synthetic human pathway child A1", "TAS", "Homo sapiens"),
        ("10001", "R-SYN-1003", "https://example.invalid/PathwayBrowser/#/R-SYN-1003", "Synthetic human pathway child A2", "IEA", "Homo sapiens"),
        ("10002", "R-SYN-2002", "https://example.invalid/PathwayBrowser/#/R-SYN-2002", "Synthetic yeast pathway child B1", "IEA", "Saccharomyces cerevisiae"),
        ("10003", "R-SYN-2003", "https://example.invalid/PathwayBrowser/#/R-SYN-2003", "Synthetic yeast pathway child B2", "TAS", "Saccharomyces cerevisiae"),
        ("10004", "R-SYN-3002", "https://example.invalid/PathwayBrowser/#/R-SYN-3002", "Synthetic missing pathway 2", "IEA", "Saccharomyces cerevisiae"),
        ("10005", "R-SYN-9002", "https://example.invalid/PathwayBrowser/#/R-SYN-9002", "Synthetic out-of-scope pathway 2", "IEA", "Mus musculus"),
    ]
    compartments = [
        ("R-SYN-C-1", "Synthetic compartment C1", "SYNTHETIC:GO:1"),
        ("R-SYN-C-2", "Synthetic compartment C2", ""),
    ]
    events = [
        ("R-SYN-4001", "Synthetic event alpha", "Reaction", "9606", "v1"),
        ("R-SYN-4002", "Synthetic event beta", "Reaction", "9606", "v1"),
        ("R-SYN-4003", "Synthetic event gamma", "Reaction", "4932", "v1"),
    ]
    event_pathways = [
        ("R-SYN-4001", "R-SYN-1002"),
        ("R-SYN-4002", "R-SYN-1003"),
        ("R-SYN-4003", "R-SYN-2002"),
    ]
    participants = [
        ("R-SYN-4001", "UniProt:P0SYN001", "input", "R-SYN-C-1"),
        ("R-SYN-4002", "UniProt:P0SYN002", "catalyst", "R-SYN-C-1"),
        ("R-SYN-4003", "UniProt:P0SYN003", "regulator", "R-SYN-C-2"),
    ]
    evidence = [
        ("E-SYN-1", "SGD", "S0000001", "E1", "PMID:99999991", '{"condition":"synthetic condition 1"}', ""),
        ("E-SYN-2", "SGD", "S0000002", "E2", "PMID:99999992", '{"condition":"synthetic condition 2"}', ""),
        ("E-SYN-3", "SGD", "S0000003", "E1", "", "", "CG-SYN-1"),
        ("E-SYN-4", "SGD", "S0000004", "E1", "PMID:99999994", "", "CG-SYN-1"),
    ]
    evidence_entities = [
        ("E-SYN-1", "UniProt:P0SYN003"),
        ("E-SYN-2", "UniProt:P0SYN003"),
        ("E-SYN-3", "UniProt:P0SYN003"),
        ("E-SYN-4", "UniProt:P0SYN003"),
    ]
    evidence_pathways = [
        ("E-SYN-1", "R-SYN-2002", "gene_entity_membership", "0.8", "accepted"),
        ("E-SYN-2", "R-SYN-2001", "gene_entity_membership", "0.9", "accepted"),
        ("E-SYN-3", "R-SYN-2002", "pathway_name_match", "0.2", "rejected"),
        ("E-SYN-4", "R-SYN-2002", "gene_entity_membership", "0.5", "conflicted"),
    ]
    cell_classes = [
        ("CL", "CL:9999001", "Synthetic cell type", ""),
        ("UBERON", "UBERON:9999001", "Synthetic anatomy", ""),
        ("cytoweave_scope", "CYTOWEAVE:synthetic_cell", "Synthetic internal scope", ""),
    ]
    context_mappings = [
        ("ctx-syn-human", "CL", "CL:9999001", "schema_skeleton", "resolved"),
        ("ctx-syn-yeast", "cytoweave_scope", "CYTOWEAVE:synthetic_cell", "synthetic_scope", "unresolved"),
    ]
    return {
        PATHWAYS_FILE: _tsv_bytes(
            header=("# columns: stable_id<TAB>name<TAB>species",), rows=pathways
        ),
        RELATIONS_FILE: _tsv_bytes(
            header=("# columns: parent_stable_id<TAB>child_stable_id",), rows=relations
        ),
        UNIPROT_MAPPING_FILE: _tsv_bytes(
            header=(
                "# columns: uniprot_id<TAB>pathway_stable_id<TAB>url<TAB>pathway_name<TAB>evidence_code<TAB>species",
            ),
            rows=uniprot,
        ),
        NCBI_MAPPING_FILE: _tsv_bytes(
            header=(
                "# columns: ncbi_gene_id<TAB>pathway_stable_id<TAB>url<TAB>pathway_name<TAB>evidence_code<TAB>species",
            ),
            rows=ncbi,
        ),
        OVERLAY_COMPARTMENTS_FILE: _tsv_bytes(
            header=("# columns: stable_id<TAB>name<TAB>go_id",), rows=compartments
        ),
        OVERLAY_EVENTS_FILE: _tsv_bytes(
            header=(
                "# columns: stable_id<TAB>display_name<TAB>class<TAB>taxon_id<TAB>stable_id_version",
            ),
            rows=events,
        ),
        OVERLAY_EVENT_PATHWAYS_FILE: _tsv_bytes(
            header=("# columns: event_stable_id<TAB>pathway_stable_id",), rows=event_pathways
        ),
        OVERLAY_PARTICIPANTS_FILE: _tsv_bytes(
            header=(
                "# columns: event_stable_id<TAB>entity_stable_id<TAB>role<TAB>compartment_stable_id",
            ),
            rows=participants,
        ),
        OVERLAY_EVIDENCE_FILE: _tsv_bytes(
            header=(
                "# columns: evidence_id<TAB>source<TAB>accession<TAB>grade<TAB>citation<TAB>conditions_json<TAB>conflict_group",
            ),
            rows=evidence,
        ),
        OVERLAY_EVIDENCE_ENTITIES_FILE: _tsv_bytes(
            header=("# columns: evidence_id<TAB>entity_stable_id",), rows=evidence_entities
        ),
        OVERLAY_EVIDENCE_PATHWAYS_FILE: _tsv_bytes(
            header=(
                "# columns: evidence_id<TAB>pathway_stable_id<TAB>method<TAB>confidence<TAB>status",
            ),
            rows=evidence_pathways,
        ),
        OVERLAY_CELL_CLASSES_FILE: _tsv_bytes(
            header=("# columns: ontology<TAB>term_id<TAB>label<TAB>parent_id",), rows=cell_classes
        ),
        OVERLAY_CONTEXT_MAPPINGS_FILE: _tsv_bytes(
            header=(
                "# columns: context_id<TAB>ontology<TAB>term_id<TAB>scope<TAB>mapping_status",
            ),
            rows=context_mappings,
        ),
    }


def write_fixture(
    directory: str | Path | None = None,
    *,
    force: bool = False,
) -> dict[str, str]:
    """Write the whole self-authored Stage L-2 fixture deterministically.

    Returns a ``relative path -> sha256`` mapping for every managed file
    (including the fixture manifest itself is excluded, as it pins the others).
    """

    target = Path(directory) if directory is not None else DEFAULT_FIXTURE_DIR
    target.mkdir(parents=True, exist_ok=True)
    managed: dict[str, bytes] = _fixture_input_files()
    managed[FIXTURE_README_NAME] = _FIXTURE_README.encode("utf-8")
    catalog_manifest = target / FIXTURE_CATALOG_MANIFEST_NAME
    database = target / FIXTURE_DATABASE_NAME
    managed_names = set(managed) | {
        FIXTURE_MANIFEST_NAME,
        FIXTURE_DATABASE_NAME,
        FIXTURE_CATALOG_MANIFEST_NAME,
    }
    unexpected = sorted(
        item.name
        for item in target.iterdir()
        if item.is_file() and item.name not in managed_names
    )
    if unexpected and not force:
        _raise_build(
            "FIXTURE_DIRECTORY_NOT_EMPTY",
            "fixture directory contains files this fixture does not own",
            path=unexpected[0],
        )
    for name, payload in sorted(managed.items()):
        (target / name).write_bytes(payload)
    build_catalog(
        target,
        database,
        manifest_path=catalog_manifest,
        build_timestamp_utc=FIXTURE_BUILD_TIMESTAMP,
        fixture_mode=True,
        overwrite=True,
    )
    files = []
    for name in sorted([*managed, FIXTURE_DATABASE_NAME, FIXTURE_CATALOG_MANIFEST_NAME]):
        payload = (target / name).read_bytes()
        files.append(
            {
                "path": name,
                "role": _fixture_role(name),
                "bytes": len(payload),
                "sha256": sha256_bytes(payload),
            }
        )
    fixture_manifest = {
        "schema": FIXTURE_MANIFEST_SCHEMA,
        "fixture_id": FIXTURE_ID,
        "fixture_version": FIXTURE_VERSION,
        "created_at": FIXTURE_CREATED_AT,
        "license": dict(_FIXTURE_LICENSE),
        "synthetic": True,
        "no_real_data": True,
        "network_used": False,
        "catalog_format": CATALOG_FORMAT,
        "catalog_schema_version": CATALOG_SCHEMA_VERSION,
        "reactome_release": FIXTURE_RELEASE,
        "species_taxa": list(ALLOWED_TAXA),
        "generator": "cytoweave.stage_l_catalog.write_fixture",
        "files": files,
    }
    (target / FIXTURE_MANIFEST_NAME).write_bytes(_pretty_json(fixture_manifest))
    return {record["path"]: record["sha256"] for record in files}


def _fixture_role(name: str) -> str:
    if name == FIXTURE_README_NAME:
        return "documentation"
    if name == FIXTURE_DATABASE_NAME:
        return "catalog_database"
    if name == FIXTURE_CATALOG_MANIFEST_NAME:
        return "catalog_manifest"
    if name in STRUCTURE_OVERLAY_FILES:
        return "synthetic_structure_overlay"
    return "synthetic_source_bytes"


def _verify_fixture_manifest(
    directory: Path,
) -> tuple[dict[str, Any] | None, list[dict[str, str]]]:
    path = directory / FIXTURE_MANIFEST_NAME
    errors: list[dict[str, str]] = []
    if path.is_symlink() or not path.is_file():
        errors.append(_check_row("fixture", "FIXTURE_MANIFEST_MISSING", "fixture manifest is missing"))
        return None, errors
    try:
        payload = json.loads(path.read_bytes().decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        errors.append(_check_row("fixture", "FIXTURE_MANIFEST_INVALID", "fixture manifest is not valid UTF-8 JSON"))
        return None, errors
    if not isinstance(payload, dict):
        errors.append(_check_row("fixture", "FIXTURE_MANIFEST_INVALID", "fixture manifest is not a JSON object"))
        return None, errors
    expected_keys = {
        "schema",
        "fixture_id",
        "fixture_version",
        "created_at",
        "license",
        "synthetic",
        "no_real_data",
        "network_used",
        "catalog_format",
        "catalog_schema_version",
        "reactome_release",
        "species_taxa",
        "generator",
        "files",
    }
    if set(payload) != expected_keys:
        errors.append(_check_row("fixture", "FIXTURE_MANIFEST_KEYS", "fixture manifest keys differ from schema"))
    if payload.get("schema") != FIXTURE_MANIFEST_SCHEMA:
        errors.append(_check_row("fixture", "FIXTURE_MANIFEST_SCHEMA", "fixture manifest schema tag differs"))
    if payload.get("synthetic") is not True or payload.get("no_real_data") is not True:
        errors.append(_check_row("fixture", "FIXTURE_NOT_SYNTHETIC", "fixture must be synthetic and contain no real data"))
    if payload.get("network_used") is not False:
        errors.append(_check_row("fixture", "FIXTURE_NETWORK_CLAIM", "fixture manifest must declare no network use"))
    if payload.get("catalog_format") != CATALOG_FORMAT:
        errors.append(_check_row("fixture", "FIXTURE_CATALOG_FORMAT", "fixture catalog format differs"))
    if payload.get("catalog_schema_version") != CATALOG_SCHEMA_VERSION:
        errors.append(_check_row("fixture", "FIXTURE_SCHEMA_VERSION", "fixture catalog schema version differs"))
    if payload.get("reactome_release") != FIXTURE_RELEASE:
        errors.append(_check_row("fixture", "FIXTURE_RELEASE", "fixture release label differs"))
    if sorted(payload.get("species_taxa", [])) != sorted(ALLOWED_TAXA):
        errors.append(_check_row("fixture", "FIXTURE_SPECIES_SCOPE", "fixture species scope differs"))
    files = payload.get("files")
    if not isinstance(files, list) or not files:
        errors.append(_check_row("fixture", "FIXTURE_FILES_MISSING", "fixture manifest has no file records"))
        return None, errors

    declared: dict[str, Mapping[str, Any]] = {}
    for record in files:
        if not isinstance(record, Mapping) or set(record) != {"path", "role", "bytes", "sha256"}:
            errors.append(_check_row("fixture", "FIXTURE_FILE_RECORD", "fixture file record is malformed"))
            continue
        declared[str(record["path"])] = record
    actual_names = {
        item.name
        for item in directory.iterdir()
        if item.name != FIXTURE_MANIFEST_NAME and not item.is_dir()
    }
    for missing in sorted(set(declared) - actual_names):
        errors.append(_check_row("fixture", "FIXTURE_FILE_MISSING", f"declared fixture file is missing: {missing}"))
    for extra in sorted(actual_names - set(declared)):
        errors.append(_check_row("fixture", "FIXTURE_FILE_UNDECLARED", f"undeclared file in fixture directory: {extra}"))
    for name in sorted(set(declared) & actual_names):
        record = declared[name]
        payload_bytes = (directory / name).read_bytes()
        if len(payload_bytes) != record["bytes"]:
            errors.append(_check_row("fixture", "FIXTURE_BYTES_MISMATCH", f"byte length differs for {name}"))
        if sha256_bytes(payload_bytes) != record["sha256"]:
            errors.append(_check_row("fixture", "FIXTURE_SHA256_MISMATCH", f"SHA-256 differs for {name}"))
    return payload, errors


def check_fixture(directory: str | Path | None = None) -> dict[str, Any]:
    """Offline deterministic check of the committed Stage L-2 fixture."""

    target = Path(directory) if directory is not None else DEFAULT_FIXTURE_DIR
    errors: list[dict[str, str]] = []
    report: dict[str, Any] = {
        "schema": FIXTURE_CHECK_REPORT_SCHEMA,
        "ok": False,
        "fixture_id": FIXTURE_ID,
        "fixture_version": FIXTURE_VERSION,
        "network_used": False,
        "files_verified": 0,
        "rebuild_deterministic": False,
        "catalog_ok": False,
        "errors": errors,
    }
    fixture_manifest, manifest_errors = _verify_fixture_manifest(target)
    errors.extend(manifest_errors)
    if fixture_manifest is None:
        return report
    report["files_verified"] = len(fixture_manifest["files"])

    database = target / FIXTURE_DATABASE_NAME
    catalog_manifest = target / FIXTURE_CATALOG_MANIFEST_NAME
    catalog_report = check_catalog(database, catalog_manifest)
    report["catalog_ok"] = bool(catalog_report["ok"])
    if not catalog_report["ok"]:
        first = catalog_report["errors"][0] if catalog_report["errors"] else {}
        errors.append(
            _check_row(
                "catalog",
                "FIXTURE_CATALOG_INVALID",
                f"fixture catalog failed integrity: {first.get('code', 'unknown')}",
            )
        )
    try:
        catalog_manifest_payload = _load_manifest(catalog_manifest)
    except CatalogError:
        catalog_manifest_payload = None
    if catalog_manifest_payload is not None:
        if catalog_manifest_payload.get("synthetic") is not True:
            errors.append(_check_row("catalog", "FIXTURE_CATALOG_NOT_SYNTHETIC", "fixture catalog manifest must be synthetic"))
        if catalog_manifest_payload.get("distribution") != "repository_fixture":
            errors.append(_check_row("catalog", "FIXTURE_DISTRIBUTION", "fixture catalog must be a repository fixture"))
        if catalog_manifest_payload.get("reactome_release") != FIXTURE_RELEASE:
            errors.append(_check_row("catalog", "FIXTURE_RELEASE", "fixture catalog release label differs"))

    with tempfile.TemporaryDirectory(prefix="stage_l_catalog_rebuild_") as temporary:
        rebuilt = Path(temporary)
        try:
            rebuilt_hashes = write_fixture(rebuilt)
        except CatalogError as exc:
            errors.append(
                _check_row(
                    "rebuild",
                    "FIXTURE_REBUILD_FAILED",
                    f"fixture rebuild failed: {exc.codes()[0] if exc.codes() else 'unknown'}",
                )
            )
            rebuilt_hashes = {}
        if rebuilt_hashes:
            manifest_errors_rebuild = _fixture_rebuild_errors(target, rebuilt, rebuilt_hashes)
            errors.extend(manifest_errors_rebuild)
            report["rebuild_deterministic"] = not manifest_errors_rebuild
    report["ok"] = not errors
    return report


def _fixture_rebuild_errors(
    committed: Path,
    rebuilt: Path,
    rebuilt_hashes: Mapping[str, str],
) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []
    committed_manifest, manifest_errors = _verify_fixture_manifest(committed)
    if committed_manifest is None:
        return manifest_errors
    committed_hashes = {
        record["path"]: record["sha256"] for record in committed_manifest["files"]
    }
    for name in sorted(set(committed_hashes) | set(rebuilt_hashes)):
        if name not in rebuilt_hashes:
            errors.append(_check_row("rebuild", "REBUILD_FILE_MISSING", f"rebuilt fixture is missing {name}"))
            continue
        if name not in committed_hashes:
            errors.append(_check_row("rebuild", "REBUILD_EXTRA_FILE", f"rebuilt fixture has extra file {name}"))
            continue
        if committed_hashes[name] == rebuilt_hashes[name]:
            continue
        if name == FIXTURE_DATABASE_NAME:
            # SQLite file bytes may be environment-dependent; the logical
            # content digest must still match exactly.
            committed_catalog = _load_manifest(committed / FIXTURE_CATALOG_MANIFEST_NAME)
            rebuilt_catalog = _load_manifest(rebuilt / FIXTURE_CATALOG_MANIFEST_NAME)
            if committed_catalog.get("database", {}).get("content_digest") == rebuilt_catalog.get(
                "database", {}
            ).get("content_digest"):
                continue
            errors.append(_check_row("rebuild", "REBUILD_DIGEST_MISMATCH", "rebuilt database content digest differs"))
            continue
        if name == FIXTURE_CATALOG_MANIFEST_NAME:
            committed_catalog = _load_manifest(committed / FIXTURE_CATALOG_MANIFEST_NAME)
            rebuilt_catalog = _load_manifest(rebuilt / FIXTURE_CATALOG_MANIFEST_NAME)
            normalised = _normalise_catalog_manifest(committed_catalog)
            if normalised == _normalise_catalog_manifest(rebuilt_catalog):
                continue
        errors.append(_check_row("rebuild", "REBUILD_DETERMINISM", f"rebuilt fixture file differs: {name}"))
    return errors


def _normalise_catalog_manifest(payload: Mapping[str, Any]) -> dict[str, Any]:
    normalised = dict(payload)
    database = dict(normalised.get("database", {}))
    database.pop("sha256", None)
    database.pop("bytes", None)
    normalised["database"] = database
    return normalised


# ---------------------------------------------------------------------------
# CLI


def _report_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2)


def _cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m cytoweave.stage_l_catalog",
        description=(
            "Stage L-2 deterministic pathway catalog builder and offline verifier. "
            "No network access is ever performed."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser("build", help="build a local-only SQLite catalog")
    build.add_argument("--reactome-dir", required=True, help="offline directory with pinned release-98 inputs")
    build.add_argument("--output", required=True, help="SQLite database path (must be outside the repository)")
    build.add_argument("--manifest", default=None, help="JSON manifest path (default: <output>.manifest.json)")
    build.add_argument("--source-lock", default=None, help="optional L-1 source-lock JSON path")
    build.add_argument("--offline", action="store_true", help="accepted no-op: builds are always offline")
    build.add_argument("--overwrite", action="store_true", help="replace existing output files")
    build.add_argument(
        "--fixture-mode",
        action="store_true",
        help="synthetic fixture mode: permits repository output and fixes the release label/timestamp",
    )

    check = subparsers.add_parser("check", help="verify a catalog database or the committed fixture")
    group = check.add_mutually_exclusive_group(required=True)
    group.add_argument("--catalog", default=None, help="SQLite catalog path to verify")
    group.add_argument("--fixture", action="store_true", help="verify the committed synthetic fixture")
    check.add_argument("--manifest", default=None, help="JSON manifest path to cross-check")
    check.add_argument("--fixture-dir", default=None, help="fixture directory override")
    check.add_argument("--offline", action="store_true", help="accepted no-op: checks are always offline")
    return parser


def _normalise_argv(argv: Sequence[str]) -> list[str]:
    """Accept the documented flat CLI forms in addition to subcommands.

    ``--check --fixture`` becomes ``check --fixture`` and ``--build ...``
    becomes ``build ...``; both spellings are offline.
    """

    values = list(argv)
    if not values or values[0] in ("build", "check"):
        return values
    flat_flags = {"--check", "--build"}
    command: str | None = None
    if "--check" in values:
        command = "check"
    elif "--build" in values:
        command = "build"
    if command is None:
        return values
    remainder = [value for value in values if value not in flat_flags]
    return [command, *remainder]


def main(argv: Sequence[str] | None = None) -> int:
    parser = _cli_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(_normalise_argv(raw_argv))
    try:
        if args.command == "build":
            result = build_catalog(
                args.reactome_dir,
                args.output,
                manifest_path=args.manifest,
                source_lock=args.source_lock,
                fixture_mode=args.fixture_mode,
                overwrite=args.overwrite,
            )
            print(
                _report_json(
                    {
                        "ok": True,
                        "database_filename": result.database_path.name,
                        "database_bytes": result.database_bytes,
                        "database_sha256": result.database_sha256,
                        "content_digest": result.content_digest,
                        "manifest_filename": result.manifest_path.name,
                        "counts": result.manifest["counts"],
                        "unverified": result.manifest["unverified"],
                        "network_used": False,
                    }
                )
            )
            return EXIT_OK
        if args.fixture:
            report = check_fixture(args.fixture_dir)
            print(_report_json(report))
            return EXIT_OK if report["ok"] else EXIT_MISMATCH
        report = check_catalog(args.catalog, args.manifest)
        print(_report_json(report))
        return EXIT_OK if report["ok"] else EXIT_MISMATCH
    except CatalogError as exc:
        print(_report_json(exc.to_dict()))
        return exc.exit_code
    except sqlite3.Error as exc:  # pragma: no cover - defensive
        print(_report_json({"ok": False, "error": f"sqlite error: {exc}"}))
        return EXIT_MISMATCH


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
