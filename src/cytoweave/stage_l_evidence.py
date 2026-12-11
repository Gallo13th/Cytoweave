"""Stage L-4 SGD evidence index: E0-E2 normalisation, mapping, conflict and licence gates.

Design authority: ``docs/design/stage-l-pathway-catalog-and-cell-superclasses.md``
§3 (evidence grades E0-E2, two-step mapping, missing/conflict rules and the
refusal conditions) and §4 (``evidence`` / ``evidence_entity`` /
``evidence_pathway`` SQLite tables and the JSON manifest contract), with the
source-pinning rules of §2.2 and the stop conditions of §9.

This module turns an **offline local-only** SGD phenotype table (and optional
SGD GO-Slim mapping table) into a deterministic evidence index.  It never uses
the network, never downloads a source, never fabricates a record, a citation or
a mapping and never opens a fit/identify/execute gate.

Local input contract
--------------------
The committed repository only carries a **self-authored synthetic fixture**
(``tests/fixtures/stage_l_evidence/``).  Real SGD tables stay outside the
repository (``local_only``) and must be pinned by the Stage L-1 source lock
(``tools/data/stage_l_sources.py``): every input is verified against the lock's
declared byte length, SHA-256 and verified licence before anything is parsed.
A digest mismatch is a hard refusal (``EXIT_MISMATCH``); an unverified or missing
licence is a hard refusal (``EXIT_REFUSED``), because design §3 makes "licence
unknown" and "input digest mismatch" reasons to reject every E1/E2 claim.

``phenotype_data.tab`` (SGD archive, no header line)
    Fourteen TAB-separated columns, verified against the file's companion
    ``phenotype_data.README`` (SGD, last modified 2024-08-07) and the local
    2026-12 snapshot.  The loader is strict (LF only, UTF-8, no NUL byte, one
    trailing newline, exactly 14 fields per data row); comment lines starting
    with ``#`` and blank lines are counted and never treated as data::

        col 0  Feature Name          systematic/feature name (mandatory)
        col 1  Feature Type          ORF, tRNA gene, ... (mandatory in README,
                                     empty in 5 real rows -> recorded missing)
        col 2  Gene Name             standard name (optional)
        col 3  SGDID                 S000000001-style stable identifier (mandatory)
        col 4  Reference             SGD_REF:S...|PMID:... pipe separated
        col 5  Experiment Type       assay method (mandatory)
        col 6  Mutant Type           null/overexpression/... (mandatory)
        col 7  Allele                mutant/allele description (optional)
        col 8  Strain Background     S288C/W303/... (optional in README)
        col 9  Phenotype             "observable: qualifier" (mandatory)
        col 10 Chemical              chemical context (optional)
        col 11 Condition             growth condition (optional)
        col 12 Details               free-text details (optional)
        col 13 Reporter              reporter protein/RNA (optional)

``go_slim_mapping.tab`` (optional functional-annotation aid, no header line)
    Seven TAB-separated columns; it is annotation-level data only and is never
    presented as experimental evidence::

        col 0  feature name (systematic / complex name)
        col 1  standard name (may be empty)
        col 2  SGDID                             S000000001-style stable identifier
        col 3  GO aspect                         P, F or C
        col 4  GO-Slim term name
        col 5  GO identifier                     GO:0000001-style
        col 6  feature type                      ORF|Verified, protein complex, ...

Two-step mapping (design §3)
----------------------------
SGD rows are never mapped by display name.  A phenotype/GO row is mapped to a
catalog entity only through **stable identifiers**::

    SGDID / systematic feature name --(explicit local gene map)--> UniProt|NCBI xref
    (or a catalog xref in the "SGD" namespace) --(catalog xref)--> entity st_id
    entity st_id --(catalog entity_pathway)--> pathway st_id

Name strings (standard gene names, pathway names, GO term names) are recorded
but never used to create equivalence.  An ambiguous or unmapped gene, a gene
mapped only to an out-of-scope taxon, or a gene map without a catalog target
yields an E0 record plus an explicit missing reason; it is never forced to a
single entity and it never reaches E1/E2.

The SGD-to-Reactome bridge is a **local-only supplemental input**, not a
fabricated table: a ``gene_map.tsv`` with
``db<TAB>xref_id<TAB>sgd_id<TAB>systematic_name`` rows plus a
``supplemental_sources.json`` binding its URL, retrieval date, byte length,
SHA-256 and verified licence (Stage L-1 lock shape).  The committed fixture
uses a CC0 synthetic map; for a real local run the map may be derived offline
from e.g. the UniProt REST ``xref_sgd`` field (CC BY 4.0) and must stay outside
the repository.  Without a gene map (or a catalog ``SGD`` xref) every row is
E0 with ``gene_unmapped``: the module never invents a bridge.

Grades (design §3)
------------------
``E2``
    One traceable SGD phenotype observation with citation, mapped gene entity,
    strain background, mutant type, chemical/condition context and a parsed
    phenotype direction.  It is an **observation**, never pathway activation.
``E1``
    One traceable SGD GO-Slim functional annotation (annotation level only)
    for a mapped gene.  GO-Slim is never treated as GO experimental evidence
    and never as pathway equivalence.
``E0``
    No auditable observation: any fatal missing item downgrades the record to
    E0 while preserving the row, its citation and the reason (design §3:
    "默认降级为 E0 并报告拒绝原因").  E0 records are not admitted to the
    evidence tables by default.

Conflict handling
-----------------
Phenotype observations are grouped by ``(gene, observable, chemical,
condition, strain, mutant type, allele)``.  Two directions in one group that are
strictly opposite (increased/decreased, normal/decreased, normal/abnormal) mark
the whole group ``conflicted``: the observations are kept side by side, the
evidence/pathway status becomes ``conflicted`` and design §3 forbids the
candidate from entering any executable path.

Public API
----------
``load_source_lock`` / ``load_supplemental_sources``
    Load and validate an L-1 ``cytoweave.stage_l.source_lock/v1`` JSON (or a
    mapping) and the supplemental binding file for optional local inputs.
``parse_phenotype_table`` / ``parse_go_slim_table``
    Strict standalone parsers, returning immutable observations plus row stats.
``load_gene_map`` / ``load_catalog_index``
    Offline stable-identifier mapping inputs and a verified catalog view.
``build_evidence``
    The deterministic builder: verifies every source binding, parses, maps,
    grades, groups conflicts and returns an :class:`EvidenceIndex`.
``attach_to_catalog``
    Optional copy-and-insert into a verified catalog SQLite database with
    integrity checks and a standalone attach manifest.
``write_fixture`` / ``check_fixture``
    Tiny self-authored CC0 synthetic fixture and its offline deterministic
    checker.  No real SGD row, citation or accession is ever committed.

Run from the repository root (offline only)::

    PYTHONPATH=src python3 -m cytoweave.stage_l_evidence --check --offline --fixture
    PYTHONPATH=src python3 -m cytoweave.stage_l_evidence --build --offline \\
        --phenotype "$HOME/aivc_data/sgd/phenotype_data.tab" \\
        --go-slim "$HOME/aivc_data/sgd/go_slim_mapping.tab" \\
        --lock "$HOME/aivc_data/stage_l/source_lock.json" \\
        --catalog "$HOME/aivc_data/stage_l/catalog.sqlite" \\
        --gene-map "$HOME/aivc_data/sgd/gene_map.tsv" \\
        --supplemental-sources "$HOME/aivc_data/sgd/gene_map.sources.json" \\
        --output "$HOME/aivc_data/stage_l/evidence"

Exit codes: ``0`` ok, ``1`` byte/digest/tamper mismatch, ``2`` schema/policy or
build refusal.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys
import tempfile
from typing import Any, Iterable, Iterator, Mapping, Sequence

from . import stage_l_catalog as catalog_module
from .specs import canonical_json, stable_digest


__all__ = [
    "ALLOWED_TAXON",
    "ATTACH_MANIFEST_SCHEMA",
    "CATALOG_EVIDENCE_INDEX_SCHEMA",
    "DEFAULT_FIXTURE_DIR",
    "EVIDENCE_FORMAT",
    "EVIDENCE_GRADES",
    "EVIDENCE_INDEX_SCHEMA",
    "EVIDENCE_SCHEMA_VERSION",
    "EXIT_MISMATCH",
    "EXIT_OK",
    "EXIT_REFUSED",
    "EvidenceBuildResult",
    "EvidenceError",
    "EvidenceIndex",
    "EvidenceRecord",
    "FIXTURE_ID",
    "GeneMap",
    "GoSlimAnnotation",
    "L1_LOCK_SCHEMA",
    "MISSING_REASONS",
    "PATHWAY_LINK_STATUSES",
    "PARSER_VERSION",
    "PhenotypeObservation",
    "SUPPLEMENTAL_SOURCES_SCHEMA",
    "SourceBinding",
    "attach_to_catalog",
    "build_evidence",
    "check_fixture",
    "load_catalog_index",
    "load_gene_map",
    "load_source_lock",
    "load_supplemental_sources",
    "main",
    "parse_go_slim_table",
    "parse_phenotype_table",
    "sha256_bytes",
    "sha256_file",
    "write_fixture",
    "write_report",
]


# ---------------------------------------------------------------------------
# Constants


REPO_ROOT = Path(__file__).resolve().parents[2]

#: Default committed fixture directory.
DEFAULT_FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "stage_l_evidence"

#: The only species admitted by Stage L evidence mapping (design §2.2/§3).
ALLOWED_TAXON = 4932

#: Evidence vocabulary (design §3): E0-E2 only.  There is no E3/G4 in Stage L.
EVIDENCE_GRADES: tuple[str, ...] = ("E0", "E1", "E2")
GRADE_E0 = "E0"
GRADE_E1 = "E1"
GRADE_E2 = "E2"

#: Evidence->pathway statuses admitted by the L-2 schema (design §4).
PATHWAY_LINK_STATUSES: tuple[str, ...] = ("accepted", "rejected", "conflicted")
LINK_ACCEPTED = "accepted"
LINK_CONFLICTED = "conflicted"

EVIDENCE_FORMAT = "cytoweave-stage-l-evidence-index"
EVIDENCE_SCHEMA_VERSION = 1
EVIDENCE_INDEX_SCHEMA = "cytoweave.stage_l.evidence_index/v1"
EVIDENCE_REPORT_SCHEMA = "cytoweave.stage_l.evidence_report/v1"
EVIDENCE_FIXTURE_SCHEMA = "cytoweave.stage_l.evidence_fixture/v1"
EVIDENCE_FIXTURE_CHECK_SCHEMA = "cytoweave.stage_l.evidence_fixture_check/v1"
ATTACH_MANIFEST_SCHEMA = "cytoweave.stage_l.evidence_attach/v1"
CATALOG_EVIDENCE_INDEX_SCHEMA = "cytoweave.stage_l.evidence_catalog_binding/v1"
SUPPLEMENTAL_SOURCES_SCHEMA = "cytoweave.stage_l.evidence_supplemental_sources/v1"
L1_LOCK_SCHEMA = "cytoweave.stage_l.source_lock/v1"

#: Parser version recorded in every source binding (design §4).
PARSER_VERSION = "stage_l/evidence/1"
PHENOTYPE_PARSER_VERSION = "stage_l/sgd_phenotype_normalised/1"
GO_SLIM_PARSER_VERSION = "stage_l/sgd_go_slim_annotation/1"
GENE_MAP_PARSER_VERSION = "stage_l/local_sgd_gene_map/1"

PHENOTYPE_SOURCE_ID = "sgd_phenotype_data"
GO_SLIM_SOURCE_ID = "sgd_go_slim_mapping"
GENE_MAP_SOURCE_ID = "local_gene_map"

DESIGN_AUTHORITY = "docs/design/stage-l-pathway-catalog-and-cell-superclasses.md"

#: Exit codes shared with Stage L-1/L-2.
EXIT_OK = 0
EXIT_MISMATCH = 1
EXIT_REFUSED = 2

#: Phenotype TSV contract (see module docstring).
PHENOTYPE_COLUMN_COUNT = 14
PHENOTYPE_COLUMNS: tuple[str, ...] = (
    "feature_name",
    "feature_type",
    "standard_name",
    "sgd_id",
    "reference",
    "experiment_type",
    "mutant_type",
    "mutant_description",
    "strain_background",
    "phenotype",
    "chemical",
    "condition",
    "details",
    "reporter",
)

#: GO-Slim TSV contract (see module docstring).
GO_SLIM_COLUMN_COUNT = 7
GO_SLIM_COLUMNS: tuple[str, ...] = (
    "feature_name",
    "standard_name",
    "sgd_id",
    "aspect",
    "go_slim_term",
    "go_id",
    "feature_type",
)
GENE_MAP_COLUMN_COUNT = 4
GENE_MAP_COLUMNS: tuple[str, ...] = ("db", "xref_id", "sgd_id", "systematic_name")
GENE_MAP_DATABASES: tuple[str, ...] = ("UniProt", "NCBI", "SGD")

GO_ASPECTS: tuple[str, ...] = ("P", "F", "C")
GO_ASPECT_NAMES: Mapping[str, str] = {
    "P": "biological_process",
    "F": "molecular_function",
    "C": "cellular_component",
}

#: Strain backgrounds present in the pinned SGD 2026-12 snapshot.  A background
#: outside this reviewed set is a `non_standard_strain` missing item (design
#: §3) and downgrades the observation to E0 instead of silently accepting it.
STANDARD_STRAINS: frozenset[str] = frozenset(
    {
        "S288C",
        "XJ24-24a",
        "W303",
        "Sigma1278b",
        "SK1",
        "SEY6210",
        "CEN.PK",
        "X2180-1A",
        "D273-10B",
        "JK9-3d",
        "FL100",
        "Y55",
        "RM11-1a",
    }
)

#: Feature types present in the pinned snapshot.  Unknown/missing feature types
#: are recorded as a non-fatal missing item: they do not carry mapping identity.
STANDARD_FEATURE_TYPES: frozenset[str] = frozenset(
    {
        "ORF",
        "tRNA gene",
        "snoRNA gene",
        "ncRNA gene",
        "pseudogene",
        "rRNA gene",
        "transposable element gene",
        "disabled reading frame",
        "snRNA gene",
        "protein complex",
    }
)

#: Mutant types present in the pinned snapshot.  `unspecified` is only admitted
#: when the allele column supplies a description.
STANDARD_MUTANT_TYPES: frozenset[str] = frozenset(
    {
        "null",
        "overexpression",
        "conditional",
        "reduction of function",
        "unspecified",
        "repressible",
        "activation",
        "dominant negative",
        "gain of function",
        "misexpression",
    }
)

#: Phenotype qualifier -> normalised direction (design §3 direction/qualifier).
QUALIFIER_DIRECTIONS: Mapping[str, str] = {
    "increased": "increased",
    "increased rate": "increased",
    "increased duration": "increased",
    "delayed": "increased",
    "decreased": "decreased",
    "decreased rate": "decreased",
    "decreased duration": "decreased",
    "absent": "absent",
    "arrested": "decreased",
    "premature": "decreased",
    "normal": "normal",
    "normal rate": "normal",
    "abnormal": "abnormal",
}

#: Qualifier-free phenotype terms present in the pinned snapshot.
NOUN_DIRECTIONS: Mapping[str, str] = {
    "viable": "normal",
    "inviable": "absent",
    "haploinsufficient": "abnormal",
    "haploproficient": "abnormal",
    "auxotrophy": "abnormal",
    "petite": "abnormal",
    "petite-negative": "abnormal",
    "sterile": "abnormal",
    "resistance to chemicals": "abnormal",
    "chemical compound accumulation": "abnormal",
}

#: Direction classes used for the strict opposite-direction conflict rule.
DIRECTION_CLASSES: Mapping[str, int] = {
    "increased": 1,
    "decreased": -1,
    "absent": -1,
    "normal": 0,
    "abnormal": 2,
}
CONFLICT_DIRECTION_PAIRS: tuple[frozenset[int], ...] = (
    frozenset({1, -1}),
    frozenset({0, -1}),
    frozenset({0, 2}),
)

_SGD_ID_RE = re.compile(r"^S[0-9]{9}$")
_FEATURE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9:_.\-]{0,63}$")
_SGD_REF_RE = re.compile(r"^SGD_REF:S[0-9]{6,12}$")
_PMID_RE = re.compile(r"^PMID:[0-9]{4,9}$")
_GO_ID_RE = re.compile(r"^GO:[0-9]{7}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_GENE_MAP_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9:_.\-]{0,63}$")

#: Missing items recorded on evidence records (design §3: unmapped genes,
#: missing citation, unspecified condition, non-standard strain, unexplained
#: terms).  Fatal items cap the record at E0; non-fatal items are recorded but
#: do not by themselves reject an otherwise auditable observation.
MISSING_REASONS: Mapping[str, str] = {
    "catalog_absent": "no catalog was supplied; no gene can be mapped to an entity",
    "citation_missing": "no SGD_REF/PMID citation token is present",
    "condition_unspecified": "neither a chemical nor a growth condition is recorded",
    "entity_taxon_mismatch": "the mapped catalog entity is outside taxon 4932",
    "experiment_type_unrecognized": "the experiment type is outside the reviewed vocabulary",
    "feature_type_missing": "the feature type column is empty",
    "feature_type_unrecognized": "the feature type is outside the reviewed vocabulary",
    "gene_ambiguous": "the stable identifier maps to more than one catalog entity in one namespace",
    "gene_entity_not_in_catalog": "the local gene map names no catalog entity for this gene",
    "gene_key_unrecognised": "the SGDID/feature name is not a well-formed stable identifier",
    "gene_mapping_conflict": "the local gene map contains conflicting rows for this gene",
    "gene_unmapped": "no stable identifier maps this SGD gene to a catalog entity",
    "mutant_type_unrecognized": "the mutant type is outside the reviewed vocabulary",
    "mutant_unspecified": "the mutant is unspecified and the allele column is empty",
    "no_pathway_membership": "the mapped entity has no in-catalog pathway membership",
    "non_standard_strain": "the strain background is outside the reviewed standard set",
    "phenotype_term_unexplained": "the phenotype term/direction is not in the reviewed vocabulary",
    "pmid_missing": "the citation carries an SGD_REF but no PMID",
    "strain_missing": "the strain background column is empty",
    "systematic_name_mismatch": "the gene map systematic name disagrees with the observed feature name",
}

#: Missing reasons that cap a phenotype record at E0 (design §3 refusal list).
FATAL_MISSING: frozenset[str] = frozenset(
    {
        "catalog_absent",
        "citation_missing",
        "entity_taxon_mismatch",
        "gene_ambiguous",
        "gene_entity_not_in_catalog",
        "gene_key_unrecognised",
        "gene_mapping_conflict",
        "gene_unmapped",
        "mutant_type_unrecognized",
        "mutant_unspecified",
        "non_standard_strain",
        "phenotype_term_unexplained",
        "strain_missing",
        "systematic_name_mismatch",
    }
)

#: Missing reasons that also block a GO-Slim E1 annotation.
E1_BLOCKING_MISSING: frozenset[str] = frozenset(
    {
        "catalog_absent",
        "entity_taxon_mismatch",
        "gene_ambiguous",
        "gene_entity_not_in_catalog",
        "gene_key_unrecognised",
        "gene_mapping_conflict",
        "gene_unmapped",
        "systematic_name_mismatch",
    }
)

#: Readiness contract: every numeric / execution gate stays permanently closed.
READINESS: Mapping[str, bool] = {
    "catalog_query_ready": True,
    "evidence_index_ready": True,
    "overlay_ready": False,
    "g4_ready": False,
    "fit_ready": False,
    "identify_ready": False,
    "execute_ready": False,
}

#: Non-executability flags embedded in every report (design §6/§9).
CLAIM_FLAGS: Mapping[str, bool] = {
    "executable": False,
    "evidence_admitted_for_numeric_use": False,
    "numeric_entry_allowed": False,
    "pathway_activation_claimed": False,
    "kinetics_claimed": False,
    "causal_claimed": False,
    "matched_via_superclass": False,
}

FIXTURE_ID = "stage_l_evidence_synthetic"
FIXTURE_VERSION = "1.0.0"
FIXTURE_CREATED_AT = "2026-12-11"
FIXTURE_RELEASE = "synthetic-v1"
FIXTURE_LICENSE: Mapping[str, Any] = {
    "id": "CC0-1.0",
    "uri": "https://creativecommons.org/publicdomain/zero/1.0/",
    "status": "verified",
    "attribution": "Cytoweave self-authored synthetic fixture; no third-party bytes",
    "redistribution": "allowed",
    "basis": "self-authored fixture; the project dedication is CC0-1.0",
    "scope": "Stage L-4 synthetic evidence fixture",
}
FIXTURE_MANIFEST_NAME = "manifest.json"
FIXTURE_README_NAME = "README.md"
FIXTURE_CATALOG_DIR = "catalog"
FIXTURE_DATABASE_NAME = "catalog.sqlite"
FIXTURE_CATALOG_MANIFEST_NAME = "catalog.manifest.json"
FIXTURE_PHENOTYPE_NAME = "phenotype_sample.tsv"
FIXTURE_GO_SLIM_NAME = "go_slim_sample.tsv"
FIXTURE_GENE_MAP_NAME = "gene_map_sample.tsv"
FIXTURE_LOCK_NAME = "source_lock.json"
FIXTURE_SUPPLEMENTAL_NAME = "supplemental_sources.json"

#: Absolute host-path markers that must never be embedded in a committed
#: fixture or a local report (design §4: the database and reports are path-free).
FORBIDDEN_REPORT_MARKERS: tuple[str, ...] = (
    "/Users/",
    "/home/",
    "/tmp/",
    "/private/",
    "/var/",
    "\\Users\\",
    "C:\\",
)


# ---------------------------------------------------------------------------
# Errors


class EvidenceError(Exception):
    """A build refusal or a tamper/digest mismatch.

    ``diagnostics`` is a tuple of machine-readable ``{"path", "code",
    "message"}`` records and never contains an absolute host path.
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
        return tuple(str(item.get("code", "")) for item in self.diagnostics)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": False,
            "error": self.message,
            "exit_code": self.exit_code,
            "diagnostics": [dict(item) for item in self.diagnostics],
        }


def _diagnostic(path: str, code: str, message: str) -> dict[str, str]:
    return {"path": path, "code": code, "message": message}


def _refuse(
    code: str,
    message: str,
    *,
    path: str = "/",
    exit_code: int = EXIT_REFUSED,
) -> None:
    raise EvidenceError([_diagnostic(path, code, message)], message=message, exit_code=exit_code)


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


def _pretty_json(payload: Any) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def _is_within(path: Path, ancestor: Path) -> bool:
    try:
        path.resolve().relative_to(ancestor.resolve())
    except ValueError:
        return False
    return True


def _require_local_source(path: Path, *, code: str, name: str) -> None:
    if path.is_symlink():
        _refuse(code, "local source must not be a symlink", path=name)
    if not path.is_file():
        _refuse(code, "local source file is missing", path=name)


def _is_text_clean(value: str) -> bool:
    return "\x00" not in value


def _entity_namespace(entity_st_id: str) -> str:
    return entity_st_id.split(":", 1)[0]


# ---------------------------------------------------------------------------
# Strict TSV reader
#
# Required/optional locked sources are pinned by byte length and SHA-256, so a
# structural violation (CRLF, NUL, invalid UTF-8, missing final newline, wrong
# field count) means the parser contract is broken -- the build refuses instead
# of silently dropping rows from an admitted snapshot (design §9 fail closed).


@dataclass
class _TsvStats:
    rows_read: int = 0
    rows_accepted: int = 0
    comment_lines: int = 0
    blank_lines: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "rows_read": self.rows_read,
            "rows_accepted": self.rows_accepted,
            "comment_lines": self.comment_lines,
            "blank_lines": self.blank_lines,
        }


def _decode_strict(raw: bytes, *, source: str) -> str:
    if not raw:
        _refuse("SOURCE_EMPTY", "source file is empty", path=source)
    if b"\x00" in raw:
        _refuse("SOURCE_NUL_BYTE", "source file contains a NUL byte", path=source)
    if b"\r" in raw:
        _refuse("SOURCE_LINE_TERMINATOR", "source file is not LF-only (CR byte present)", path=source)
    if not raw.endswith(b"\n"):
        _refuse(
            "SOURCE_LINE_TERMINATOR",
            "source file does not end with a single LF (truncated or re-encoded)",
            path=source,
        )
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        _refuse("SOURCE_NOT_UTF8", "source file is not valid UTF-8", path=source)
    raise AssertionError("unreachable")  # pragma: no cover - static typing aid


def _iter_raw_rows(
    text: str,
    *,
    source: str,
    expected_fields: int,
    stats: _TsvStats,
) -> Iterator[tuple[int, str, list[str]]]:
    """Yield ``(line_number, raw_line, fields)`` for non-comment, non-blank rows.

    The raw line is kept so a caller can de-duplicate full rows without holding
    fourteen Python string objects per row in memory.
    """

    for line_number, line in enumerate(text.split("\n")[:-1], start=1):
        if line == "":
            stats.blank_lines += 1
            continue
        if line.startswith("#"):
            stats.comment_lines += 1
            continue
        stats.rows_read += 1
        fields = line.split("\t")
        if len(fields) != expected_fields:
            _refuse(
                "SOURCE_ROW_WIDTH",
                f"data row has {len(fields)} fields instead of {expected_fields} (line {line_number})",
                path=source,
            )
        if not _is_text_clean(line):  # pragma: no cover - NUL already refused
            _refuse("SOURCE_NUL_BYTE", "source row contains a NUL byte", path=source)
        yield line_number, line, fields


def _iter_data_rows(
    text: str,
    *,
    source: str,
    expected_fields: int,
    stats: _TsvStats,
) -> Iterator[tuple[int, list[str]]]:
    """Yield ``(line_number, fields)`` for non-comment, non-blank rows."""

    for line_number, _line, fields in _iter_raw_rows(
        text, source=source, expected_fields=expected_fields, stats=stats
    ):
        yield line_number, fields


# ---------------------------------------------------------------------------
# Frozen value objects


@dataclass(frozen=True, slots=True)
class SourceBinding:
    """One verified offline source bound to a known byte length and SHA-256."""

    source_id: str
    role: str
    name: str
    url: str
    actual_url: str
    bytes: int
    sha256: str
    etag: str | None
    last_modified: str | None
    release: str | None
    snapshot: str
    license_id: str
    license_uri: str | None
    license_status: str
    attribution: str | None
    redistribution: str
    local_only: bool
    parser_version: str
    row_count: int | None
    synthetic: bool
    row_count_semantics: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "role": self.role,
            "name": self.name,
            "url": self.url,
            "actual_url": self.actual_url,
            "bytes": self.bytes,
            "sha256": self.sha256,
            "etag": self.etag,
            "last_modified": self.last_modified,
            "release": self.release,
            "snapshot": self.snapshot,
            "license": {
                "id": self.license_id,
                "uri": self.license_uri,
                "status": self.license_status,
                "attribution": self.attribution,
                "redistribution": self.redistribution,
            },
            "local_only": self.local_only,
            "parser_version": self.parser_version,
            "row_count": self.row_count,
            "row_count_semantics": self.row_count_semantics,
            "synthetic": self.synthetic,
        }

    def digest_payload(self) -> dict[str, Any]:
        payload = self.to_dict()
        return payload


@dataclass(frozen=True, slots=True)
class CatalogRecord:
    """Verified Stage L-2 catalog binding for one evidence build."""

    filename: str
    bytes: int
    sha256: str
    content_digest: str
    reactome_release: str
    schema_version: int
    manifest_sha256: str | None
    evidence_rows_before: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "filename": self.filename,
            "bytes": self.bytes,
            "sha256": self.sha256,
            "content_digest": self.content_digest,
            "reactome_release": self.reactome_release,
            "schema_version": self.schema_version,
            "manifest_sha256": self.manifest_sha256,
            "evidence_rows_before": self.evidence_rows_before,
            "integrity": "ok",
        }

    def digest_payload(self) -> dict[str, Any]:
        return {
            "sha256": self.sha256,
            "content_digest": self.content_digest,
            "reactome_release": self.reactome_release,
            "schema_version": self.schema_version,
        }


@dataclass(frozen=True, slots=True)
class GeneMapping:
    """Stable-identifier mapping of one SGD gene to catalog entities."""

    sgd_id: str
    entities: tuple[str, ...]
    reasons: tuple[str, ...]
    methods: tuple[tuple[str, str], ...]
    detail: str

    @property
    def mapped(self) -> bool:
        return not self.reasons and bool(self.entities)


@dataclass(frozen=True, slots=True)
class PhenotypeObservation:
    """One parsed (not necessarily admitted) SGD phenotype data row."""

    line: int
    feature_name: str
    feature_type: str
    standard_name: str | None
    sgd_id: str
    reference: str
    experiment_type: str
    mutant_type: str
    mutant_description: str
    strain_background: str
    phenotype: str
    chemical: str
    condition: str
    details: str
    reporter: str
    observable: str
    qualifier: str | None
    direction: str
    pmids: tuple[str, ...]

    def conditions_payload(self) -> dict[str, Any]:
        return {
            "feature_name": self.feature_name,
            "feature_type": self.feature_type or None,
            "standard_name": self.standard_name,
            "sgd_id": self.sgd_id,
            "reference": self.reference,
            "pmids": list(self.pmids),
            "experiment_type": self.experiment_type,
            "mutant_type": self.mutant_type,
            "mutant_description": self.mutant_description or None,
            "strain_background": self.strain_background,
            "observable": self.observable,
            "qualifier": self.qualifier,
            "direction": self.direction,
            "phenotype": self.phenotype,
            "chemical": self.chemical or None,
            "condition": self.condition or None,
            "details": self.details or None,
            "reporter": self.reporter or None,
            "evidence_scope": "phenotype_observation",
            "claim_scope": "observational_association_only",
        }


@dataclass(frozen=True, slots=True)
class GoSlimAnnotation:
    """One parsed SGD GO-Slim functional annotation row (E1 at most)."""

    line: int
    feature_name: str
    standard_name: str | None
    sgd_id: str
    aspect: str
    go_slim_term: str
    go_id: str
    feature_type: str

    def conditions_payload(self) -> dict[str, Any]:
        return {
            "feature_name": self.feature_name,
            "standard_name": self.standard_name,
            "sgd_id": self.sgd_id,
            "aspect": self.aspect,
            "aspect_name": GO_ASPECT_NAMES[self.aspect],
            "go_slim_term": self.go_slim_term,
            "go_id": self.go_id,
            "feature_type": self.feature_type or None,
            "annotation_level": "go_slim",
            "claim_scope": "functional_annotation_only",
        }


@dataclass(frozen=True, slots=True)
class PathwayLink:
    """One evidence -> pathway association with method, confidence and status."""

    pathway_st_id: str
    method: str
    confidence: float
    status: str


@dataclass(frozen=True, slots=True)
class EvidenceRecord:
    """One E0/E1/E2 record with its entity and pathway associations."""

    evidence_id: str
    source: str
    accession: str
    grade: str
    citation: str | None
    conditions_json: str
    conflict_group: str | None
    missing: tuple[str, ...]
    entity_st_ids: tuple[str, ...]
    pathway_links: tuple[PathwayLink, ...]
    line: int

    @property
    def accepted(self) -> bool:
        return self.grade != GRADE_E0

    @property
    def record_class(self) -> str:
        return "accepted" if self.accepted else "rejected"

    def evidence_row(self) -> tuple[Any, ...]:
        return (
            self.evidence_id,
            self.source,
            self.accession,
            self.grade,
            self.citation,
            self.conditions_json,
            self.conflict_group,
        )

    def entity_rows(self) -> list[tuple[str, str]]:
        return [(self.evidence_id, entity) for entity in self.entity_st_ids]

    def pathway_rows(self) -> list[tuple[str, str, str, float, str]]:
        return [
            (self.evidence_id, link.pathway_st_id, link.method, link.confidence, link.status)
            for link in self.pathway_links
        ]


class GeneMap:
    """Strict local SGDID -> (db, xref id) map with per-gene conflict detection."""

    def __init__(
        self,
        entries: Mapping[str, Mapping[str, frozenset[str]]],
        systematic_names: Mapping[str, frozenset[str]],
        binding: SourceBinding,
        *,
        stats: Mapping[str, int],
    ) -> None:
        self._entries = {sgd: {db: frozenset(ids) for db, ids in by_db.items()} for sgd, by_db in entries.items()}
        self._systematic = {sgd: frozenset(names) for sgd, names in systematic_names.items()}
        self.binding = binding
        self.stats = dict(stats)

    def __len__(self) -> int:
        return len(self._entries)

    def entries_for(self, sgd_id: str) -> Mapping[str, frozenset[str]]:
        return self._entries.get(sgd_id, {})

    def systematic_names_for(self, sgd_id: str) -> frozenset[str]:
        return self._systematic.get(sgd_id, frozenset())


class CatalogIndex:
    """Verified stable-identifier view of a Stage L-2 catalog database."""

    def __init__(
        self,
        record: CatalogRecord,
        *,
        xrefs: Mapping[tuple[str, str], tuple[str, ...]],
        entity_taxon: Mapping[str, int | None],
        entity_pathways: Mapping[str, tuple[str, ...]],
        pathway_taxon: Mapping[str, int],
        leaf_pathways: frozenset[str],
    ) -> None:
        self.record = record
        self.xrefs = dict(xrefs)
        self.entity_taxon = dict(entity_taxon)
        self.entity_pathways = dict(entity_pathways)
        self.pathway_taxon = dict(pathway_taxon)
        self.leaf_pathways = frozenset(leaf_pathways)

    def entities_for_xref(self, db: str, identifier: str) -> tuple[str, ...]:
        return self.xrefs.get((db, identifier), ())

    def pathways_for(self, entity_st_id: str) -> tuple[str, ...]:
        return self.entity_pathways.get(entity_st_id, ())


class EvidenceIndex:
    """Deterministic evidence index returned by :func:`build_evidence`.

    Records are immutable and sorted by ``evidence_id``.  The index carries the
    verified source bindings, the catalog binding, the aggregate report and the
    content digest of the exact evidence/entity/pathway rows an attach would
    insert.
    """

    def __init__(
        self,
        *,
        records: Sequence[EvidenceRecord],
        sources: Sequence[SourceBinding],
        catalog: CatalogRecord | None,
        counts: Mapping[str, Any],
        missing: Mapping[str, Any],
        rejections: Mapping[str, Any],
        conflicts: Mapping[str, Any],
        citations: Mapping[str, Any],
        payload_digest: str,
        sources_digest: str,
        catalog_digest: str,
        synthetic: bool,
    ) -> None:
        self.records: tuple[EvidenceRecord, ...] = tuple(
            sorted(records, key=lambda item: item.evidence_id)
        )
        self.sources: tuple[SourceBinding, ...] = tuple(
            sorted(sources, key=lambda item: item.source_id)
        )
        self.catalog = catalog
        self.counts = dict(counts)
        self.missing = dict(missing)
        self.rejections = dict(rejections)
        self.conflicts = dict(conflicts)
        self.citations = dict(citations)
        self.payload_digest = payload_digest
        self.sources_digest = sources_digest
        self.catalog_digest = catalog_digest
        self.synthetic = bool(synthetic)

    # -- table payloads -----------------------------------------------------

    def evidence_rows(self, *, include_e0: bool = False) -> list[tuple[Any, ...]]:
        return [record.evidence_row() for record in self.records if include_e0 or record.accepted]

    def entity_rows(self, *, include_e0: bool = False) -> list[tuple[str, str]]:
        rows: list[tuple[str, str]] = []
        for record in self.records:
            if not include_e0 and not record.accepted:
                continue
            rows.extend(record.entity_rows())
        return rows

    def pathway_rows(self, *, include_e0: bool = False) -> list[tuple[str, str, str, float, str]]:
        rows: list[tuple[str, str, str, float, str]] = []
        for record in self.records:
            if not include_e0 and not record.accepted:
                continue
            rows.extend(record.pathway_rows())
        return rows

    def accepted_records(self) -> tuple[EvidenceRecord, ...]:
        return tuple(record for record in self.records if record.accepted)

    # -- report -------------------------------------------------------------

    def report(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema": EVIDENCE_REPORT_SCHEMA,
            "evidence_format": EVIDENCE_FORMAT,
            "schema_version": EVIDENCE_SCHEMA_VERSION,
            "design_authority": DESIGN_AUTHORITY,
            "synthetic": self.synthetic,
            "no_real_data": self.synthetic,
            "local_only": True,
            "network_used": False,
            "cache_used": False,
            "sources": [binding.to_dict() for binding in self.sources],
            "catalog": None if self.catalog is None else self.catalog.to_dict(),
            "counts": dict(self.counts),
            "missing": dict(self.missing),
            "rejections": dict(self.rejections),
            "conflicts": dict(self.conflicts),
            "citations": dict(self.citations),
            "digests": {
                "evidence_payload": self.payload_digest,
                "sources": self.sources_digest,
                "catalog_content": self.catalog_digest,
            },
            "content_digest": self.payload_digest,
            "readiness": dict(READINESS),
            "claims": dict(CLAIM_FLAGS),
            "limitations": [
                "Evidence grades are E0-E2 only; there is no E3/G4 and no pathway activation claim.",
                "Phenotype observations are observational associations, never kinetics or causality.",
                "GO-Slim rows are annotation-level functional labels, never GO experimental evidence.",
                "Pathway associations use the mapped entity's most specific catalog memberships and are association evidence only.",
                "Conflicted evidence is kept side by side and must not enter an executable path.",
                "Full SGD tables stay local_only; only the self-authored fixture is committed.",
            ],
        }
        return payload

    def digest(self) -> str:
        return self.payload_digest


@dataclass(frozen=True, slots=True)
class EvidenceBuildResult:
    """Convenience wrapper for a build plus its optional report path."""

    index: EvidenceIndex
    report_path: Path | None
    report: Mapping[str, Any]

    @property
    def payload_digest(self) -> str:
        return self.index.payload_digest


# ---------------------------------------------------------------------------
# Source lock and supplemental source bindings


def _load_json(path: str | Path, *, code: str, name: str) -> Any:
    target = Path(path)
    if target.is_symlink() or not target.is_file():
        _refuse(code, "JSON file is missing", path=name)
    try:
        return json.loads(target.read_bytes().decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        _refuse(code, "file is not valid UTF-8 JSON", path=name)
    raise AssertionError("unreachable")  # pragma: no cover


def _validate_license_value(value: Any, *, path: str, require_verified: bool = True) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        _refuse("LICENSE_RECORD_INVALID", "license record must be an object", path=path)
    license_id = value.get("id")
    status = value.get("status")
    if not isinstance(status, str) or not status:
        _refuse("LICENSE_RECORD_INVALID", "license status is missing", path=path)
    redistribution = value.get("redistribution")
    if not isinstance(redistribution, str) or redistribution not in ("allowed", "not_allowed", "unknown"):
        _refuse("LICENSE_RECORD_INVALID", "license redistribution state is missing or invalid", path=path)
    uri = value.get("uri")
    attribution = value.get("attribution")
    basis = value.get("basis")
    scope = value.get("scope")
    for field_name, field_value in (("uri", uri), ("attribution", attribution), ("basis", basis), ("scope", scope)):
        if field_value is not None and not isinstance(field_value, str):
            _refuse("LICENSE_RECORD_INVALID", f"license {field_name} is not text", path=path)
    if require_verified:
        if status != "verified":
            _refuse(
                "SOURCE_LICENSE_UNVERIFIED",
                "the source licence is not verified; design §3 refuses every E1/E2 claim",
                path=path,
            )
        if not isinstance(license_id, str) or not license_id:
            _refuse("SOURCE_LICENSE_UNVERIFIED", "the verified licence has no identifier", path=path)
        if not attribution:
            _refuse("SOURCE_LICENSE_UNVERIFIED", "the verified licence has no attribution text", path=path)
    return {
        "id": license_id if isinstance(license_id, str) else None,
        "uri": uri,
        "status": status,
        "attribution": attribution,
        "redistribution": redistribution,
        "basis": basis,
        "scope": scope,
    }


def load_source_lock(value: str | Path | Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Load an L-1 ``cytoweave.stage_l.source_lock/v1`` lock into records."""

    if value is None:
        _refuse("SOURCE_LOCK_REQUIRED", "an L-1 source lock is required to bind bytes, SHA-256 and licence")
    if isinstance(value, Mapping):
        payload: Any = dict(value)
    else:
        payload = _load_json(value, code="SOURCE_LOCK_INVALID", name="source_lock.json")
    if not isinstance(payload, Mapping):
        _refuse("SOURCE_LOCK_INVALID", "source lock root must be an object")
    schema = payload.get("schema")
    if not isinstance(schema, str) or not schema.endswith("source_lock/v1"):
        _refuse("SOURCE_LOCK_INVALID", "source lock schema tag is missing or unsupported")
    sources = payload.get("sources")
    if not isinstance(sources, Sequence) or isinstance(sources, (str, bytes)) or not sources:
        _refuse("SOURCE_LOCK_INVALID", "source lock has no source records")
    records: dict[str, dict[str, Any]] = {}
    for index, source in enumerate(sources):
        if not isinstance(source, Mapping):
            _refuse("SOURCE_LOCK_INVALID", "source lock record must be an object", path=f"sources[{index}]")
        source_id = source.get("source_id")
        if not isinstance(source_id, str) or not source_id:
            _refuse("SOURCE_LOCK_INVALID", "source id is missing", path=f"sources[{index}]")
        if source_id in records:
            _refuse("SOURCE_LOCK_INVALID", "duplicate source id in source lock", path=source_id)
        records[source_id] = dict(source)
    return records


def _bind_source(
    record: Mapping[str, Any],
    *,
    path: Path,
    source_id: str,
    role: str,
    synthetic: bool,
) -> SourceBinding:
    """Verify a local file against its lock record and return a binding."""

    name = path.name
    declared_bytes = record.get("bytes")
    declared_sha = record.get("sha256")
    if declared_bytes is None or declared_sha is None:
        _refuse(
            "SOURCE_BYTES_UNPINNED",
            "the source lock does not pin both byte length and SHA-256",
            path=source_id,
        )
    if not isinstance(declared_bytes, int) or declared_bytes <= 0:
        _refuse("SOURCE_LOCK_INVALID", "declared byte length is invalid", path=source_id)
    if not isinstance(declared_sha, str) or not _SHA256_RE.fullmatch(declared_sha):
        _refuse("SOURCE_LOCK_INVALID", "declared SHA-256 is invalid", path=source_id)
    _require_local_source(path, code="SOURCE_FILE_MISSING", name=name)
    raw = path.read_bytes()
    actual_sha = sha256_bytes(raw)
    if len(raw) != declared_bytes:
        _refuse(
            "SOURCE_BYTES_MISMATCH",
            "local source byte length differs from the pinned lock; source drift",
            path=source_id,
            exit_code=EXIT_MISMATCH,
        )
    if actual_sha != declared_sha:
        _refuse(
            "SOURCE_SHA256_MISMATCH",
            "local source SHA-256 differs from the pinned lock; source drift",
            path=source_id,
            exit_code=EXIT_MISMATCH,
        )
    license_value = _validate_license_value(record.get("license"), path=source_id)
    license_status = str(license_value["status"])
    url = record.get("url")
    if not isinstance(url, str) or not url:
        _refuse("SOURCE_LOCK_INVALID", "source URL is missing", path=source_id)
    actual_url = record.get("actual_url")
    if actual_url is not None and not isinstance(actual_url, str):
        _refuse("SOURCE_LOCK_INVALID", "source actual_url is not text", path=source_id)
    release = record.get("release")
    if release is not None and not isinstance(release, str):
        _refuse("SOURCE_LOCK_INVALID", "source release is not text", path=source_id)
    last_modified = record.get("last_modified")
    if last_modified is not None and not isinstance(last_modified, str):
        _refuse("SOURCE_LOCK_INVALID", "source last_modified is not text", path=source_id)
    etag = record.get("etag")
    if etag is not None and not isinstance(etag, str):
        _refuse("SOURCE_LOCK_INVALID", "source etag is not text", path=source_id)
    local_only = record.get("local_only")
    if local_only is not None and not isinstance(local_only, bool):
        _refuse("SOURCE_LOCK_INVALID", "source local_only flag is not boolean", path=source_id)
    synthetic_source = isinstance(url, str) and url.startswith("fixture://")
    if synthetic and not synthetic_source:
        _refuse(
            "FIXTURE_SOURCE_INVALID",
            "a synthetic fixture build requires fixture:// source URLs",
            path=source_id,
        )
    if not synthetic and synthetic_source:
        _refuse(
            "FIXTURE_SOURCE_IN_REAL_BUILD",
            "fixture:// sources may not enter a real (non-fixture) evidence build",
            path=source_id,
        )
    row_count = record.get("row_count")
    if row_count is not None and not isinstance(row_count, int):
        _refuse("SOURCE_LOCK_INVALID", "source row_count is not an integer", path=source_id)
    row_count_semantics = record.get("row_count_semantics")
    if row_count_semantics is not None and not isinstance(row_count_semantics, str):
        _refuse("SOURCE_LOCK_INVALID", "source row_count_semantics is not text", path=source_id)
    parser_version = record.get("parser_version")
    if not isinstance(parser_version, str) or not parser_version:
        parser_version = PARSER_VERSION
    snapshot = (
        release
        or last_modified
        or etag
        or f"sha256:{actual_sha[:16]}"
    )
    return SourceBinding(
        source_id=source_id,
        role=role,
        name=name,
        url=url,
        actual_url=actual_url or url,
        bytes=len(raw),
        sha256=actual_sha,
        etag=etag,
        last_modified=last_modified,
        release=release,
        snapshot=snapshot,
        license_id=str(license_value["id"] or ""),
        license_uri=license_value["uri"],
        license_status=license_status,
        attribution=license_value["attribution"],
        redistribution=str(license_value["redistribution"]),
        local_only=bool(local_only) if local_only is not None else True,
        parser_version=parser_version,
        row_count=row_count,
        synthetic=synthetic_source,
        row_count_semantics=row_count_semantics,
    )


def load_supplemental_sources(
    value: str | Path | Mapping[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    """Load the supplemental binding file for optional local-only inputs."""

    if value is None:
        return {}
    if isinstance(value, Mapping):
        payload: Any = dict(value)
    else:
        payload = _load_json(value, code="SUPPLEMENTAL_SOURCES_INVALID", name="supplemental_sources.json")
    if not isinstance(payload, Mapping):
        _refuse("SUPPLEMENTAL_SOURCES_INVALID", "supplemental sources root must be an object")
    if payload.get("schema") != SUPPLEMENTAL_SOURCES_SCHEMA:
        _refuse(
            "SUPPLEMENTAL_SOURCES_INVALID",
            f"supplemental sources schema must be exactly {SUPPLEMENTAL_SOURCES_SCHEMA!r}",
        )
    sources = payload.get("sources")
    if not isinstance(sources, Sequence) or isinstance(sources, (str, bytes)) or not sources:
        _refuse("SUPPLEMENTAL_SOURCES_INVALID", "supplemental sources has no source records")
    records: dict[str, dict[str, Any]] = {}
    for index, source in enumerate(sources):
        if not isinstance(source, Mapping):
            _refuse("SUPPLEMENTAL_SOURCES_INVALID", "source record must be an object", path=f"sources[{index}]")
        source_id = source.get("source_id")
        if not isinstance(source_id, str) or not source_id:
            _refuse("SUPPLEMENTAL_SOURCES_INVALID", "source id is missing", path=f"sources[{index}]")
        if source_id in records:
            _refuse("SUPPLEMENTAL_SOURCES_INVALID", "duplicate supplemental source id", path=source_id)
        records[source_id] = dict(source)
    return records


def _bind_supplemental(
    records: Mapping[str, Mapping[str, Any]],
    *,
    source_id: str,
    path: Path,
    role: str,
    synthetic: bool,
) -> SourceBinding:
    record = records.get(source_id)
    if record is None:
        _refuse(
            "SUPPLEMENTAL_SOURCE_BINDING_REQUIRED",
            f"optional local input {path.name!r} requires a supplemental source binding",
            path=source_id,
        )
    declared_name = record.get("path")
    if isinstance(declared_name, str) and Path(declared_name).name != path.name:
        _refuse(
            "SUPPLEMENTAL_PATH_MISMATCH",
            "the supplemental record names a different file",
            path=source_id,
        )
    return _bind_source(record, path=path, source_id=source_id, role=role, synthetic=synthetic)


# ---------------------------------------------------------------------------
# Parsers


def _cite_parts(reference: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Split a reference field into ``(sgd_refs, pmids)``.

    ``SGD_REF`` is mandatory in the SGD contract while ``PMID`` is optional
    (``phenotype_data.README``); both are preserved verbatim.
    """

    sgd_refs: list[str] = []
    pmids: list[str] = []
    for part in reference.split("|"):
        token = part.strip()
        if not token:
            continue
        if _SGD_REF_RE.fullmatch(token):
            sgd_refs.append(token)
        elif _PMID_RE.fullmatch(token):
            pmids.append(token)
    return tuple(sgd_refs), tuple(pmids)


def _normalise_phenotype(phenotype: str) -> tuple[str, str | None, str, str]:
    """Return ``(observable, qualifier, direction, reason)``.

    ``reason`` is ``"ok"`` or ``phenotype_term_unexplained``; the observable is
    used only for conflict grouping, never for pathway matching.
    """

    text = phenotype.strip()
    if ": " in text:
        observable, qualifier = text.rsplit(": ", 1)
        observable = observable.strip()
        qualifier = qualifier.strip()
        direction = QUALIFIER_DIRECTIONS.get(qualifier)
        if direction is not None and observable:
            return observable, qualifier, direction, "ok"
        lowered = text.casefold()
        fallback = NOUN_DIRECTIONS.get(lowered)
        if fallback is not None:
            return text, None, fallback, "ok"
        return text, None, "unknown", "phenotype_term_unexplained"
    direction = NOUN_DIRECTIONS.get(text.casefold())
    if direction is not None:
        return text, None, direction, "ok"
    return text, None, "unknown", "phenotype_term_unexplained"


def _parse_phenotype_fields(line: int, fields: Sequence[str]) -> PhenotypeObservation:
    feature_name = fields[0].strip()
    feature_type = fields[1].strip()
    standard_name = fields[2].strip() or None
    sgd_id = fields[3].strip()
    reference = fields[4].strip()
    experiment_type = fields[5].strip()
    mutant_type = fields[6].strip()
    mutant_description = fields[7].strip()
    strain = fields[8].strip()
    phenotype = fields[9].strip()
    observable, qualifier, direction, _reason = _normalise_phenotype(phenotype)
    _sgd_refs, pmids = _cite_parts(reference)
    return PhenotypeObservation(
        line=line,
        feature_name=feature_name,
        feature_type=feature_type,
        standard_name=standard_name,
        sgd_id=sgd_id,
        reference=reference,
        experiment_type=experiment_type,
        mutant_type=mutant_type,
        mutant_description=mutant_description,
        strain_background=strain,
        phenotype=phenotype,
        chemical=fields[10].strip(),
        condition=fields[11].strip(),
        details=fields[12].strip(),
        reporter=fields[13].strip(),
        observable=observable,
        qualifier=qualifier,
        direction=direction,
        pmids=pmids,
    )


def parse_phenotype_table(
    path: str | Path,
    *,
    binding: SourceBinding | None = None,
) -> tuple[tuple[PhenotypeObservation, ...], dict[str, int]]:
    """Strictly parse one local SGD ``phenotype_data.tab`` file.

    The file is verified structurally only; source byte/SHA/licence binding is
    the caller's responsibility (:func:`build_evidence` always binds first).
    """

    target = Path(path)
    _require_local_source(target, code="SOURCE_FILE_MISSING", name=target.name)
    raw = target.read_bytes()
    if binding is not None:
        if len(raw) != binding.bytes or sha256_bytes(raw) != binding.sha256:
            _refuse(
                "SOURCE_SHA256_MISMATCH",
                "local source bytes differ from the verified binding",
                path=binding.source_id,
                exit_code=EXIT_MISMATCH,
            )
    text = _decode_strict(raw, source=target.name)
    stats = _TsvStats()
    observations: list[PhenotypeObservation] = []
    for line_number, fields in _iter_data_rows(
        text,
        source=target.name,
        expected_fields=PHENOTYPE_COLUMN_COUNT,
        stats=stats,
    ):
        observations.append(_parse_phenotype_fields(line_number, fields))
        stats.rows_accepted += 1
    return tuple(observations), stats.as_dict()


def _parse_go_slim_fields(line: int, fields: Sequence[str]) -> GoSlimAnnotation:
    return GoSlimAnnotation(
        line=line,
        feature_name=fields[0].strip(),
        standard_name=fields[1].strip() or None,
        sgd_id=fields[2].strip(),
        aspect=fields[3].strip(),
        go_slim_term=fields[4].strip(),
        go_id=fields[5].strip(),
        feature_type=fields[6].strip(),
    )


def parse_go_slim_table(
    path: str | Path,
    *,
    binding: SourceBinding | None = None,
) -> tuple[tuple[GoSlimAnnotation, ...], dict[str, int]]:
    """Strictly parse one local SGD ``go_slim_mapping.tab`` file (optional)."""

    target = Path(path)
    _require_local_source(target, code="SOURCE_FILE_MISSING", name=target.name)
    raw = target.read_bytes()
    if binding is not None:
        if len(raw) != binding.bytes or sha256_bytes(raw) != binding.sha256:
            _refuse(
                "SOURCE_SHA256_MISMATCH",
                "local source bytes differ from the verified binding",
                path=binding.source_id,
                exit_code=EXIT_MISMATCH,
            )
    text = _decode_strict(raw, source=target.name)
    stats = _TsvStats()
    annotations: list[GoSlimAnnotation] = []
    for line_number, fields in _iter_data_rows(
        text,
        source=target.name,
        expected_fields=GO_SLIM_COLUMN_COUNT,
        stats=stats,
    ):
        annotation = _parse_go_slim_fields(line_number, fields)
        if not annotation.sgd_id or not annotation.go_id or not annotation.go_slim_term:
            _refuse(
                "GO_SLIM_ROW_INCOMPLETE",
                f"GO-Slim row misses a mandatory field (line {line_number})",
                path=target.name,
            )
        if annotation.aspect not in GO_ASPECTS:
            _refuse(
                "GO_SLIM_ASPECT_INVALID",
                f"GO-Slim aspect is not P/F/C (line {line_number})",
                path=target.name,
            )
        if not _GO_ID_RE.fullmatch(annotation.go_id):
            _refuse(
                "GO_SLIM_GO_ID_INVALID",
                f"GO-Slim identifier is malformed (line {line_number})",
                path=target.name,
            )
        annotations.append(annotation)
        stats.rows_accepted += 1
    return tuple(annotations), stats.as_dict()


def load_gene_map(
    path: str | Path,
    *,
    binding: SourceBinding | None = None,
) -> GeneMap:
    """Load a strict local ``SGDID -> (db, xref id)`` map.

    The map is the *only* admitted bridge from an SGD stable identifier to a
    Reactome entity identifier; display names are never used for mapping.
    Conflicting rows for one ``(sgd_id, db)`` pair are preserved so the mapping
    step can fail closed as ``gene_mapping_conflict``.
    """

    target = Path(path)
    _require_local_source(target, code="SUPPLEMENTAL_FILE_MISSING", name=target.name)
    raw = target.read_bytes()
    if binding is not None:
        if len(raw) != binding.bytes or sha256_bytes(raw) != binding.sha256:
            _refuse(
                "SUPPLEMENTAL_SHA256_MISMATCH",
                "local supplemental input bytes differ from the verified binding",
                path=binding.source_id,
                exit_code=EXIT_MISMATCH,
            )
    text = _decode_strict(raw, source=target.name)
    stats = _TsvStats()
    entries: dict[str, dict[str, set[str]]] = {}
    systematic: dict[str, set[str]] = {}
    for line_number, fields in _iter_data_rows(
        text,
        source=target.name,
        expected_fields=GENE_MAP_COLUMN_COUNT,
        stats=stats,
    ):
        db = fields[0].strip()
        xref_id = fields[1].strip()
        sgd_id = fields[2].strip()
        systematic_name = fields[3].strip()
        if db not in GENE_MAP_DATABASES:
            _refuse(
                "GENE_MAP_DATABASE_INVALID",
                f"gene map database namespace is not admitted (line {line_number})",
                path=target.name,
            )
        if not _GENE_MAP_ID_RE.fullmatch(xref_id):
            _refuse("GENE_MAP_XREF_INVALID", f"gene map xref id is malformed (line {line_number})", path=target.name)
        if not _SGD_ID_RE.fullmatch(sgd_id):
            _refuse("GENE_MAP_SGD_ID_INVALID", f"gene map SGDID is malformed (line {line_number})", path=target.name)
        if systematic_name and not all(
            _FEATURE_NAME_RE.fullmatch(part) for part in systematic_name.split("|")
        ):
            _refuse(
                "GENE_MAP_SYSTEMATIC_INVALID",
                f"gene map systematic name is malformed (line {line_number})",
                path=target.name,
            )
        entries.setdefault(sgd_id, {}).setdefault(db, set()).add(xref_id)
        if systematic_name:
            systematic.setdefault(sgd_id, set()).update(systematic_name.split("|"))
        stats.rows_accepted += 1
    if binding is not None and stats.rows_read != stats.rows_accepted:
        _refuse("GENE_MAP_ROW_ACCOUNTING", "gene map row accounting is inconsistent", path=target.name)
    frozen_entries = {
        sgd_id: {db: frozenset(ids) for db, ids in by_db.items()}
        for sgd_id, by_db in entries.items()
    }
    frozen_systematic = {sgd_id: frozenset(names) for sgd_id, names in systematic.items()}
    resolved_binding = binding
    if resolved_binding is None:
        resolved_binding = SourceBinding(
            source_id=GENE_MAP_SOURCE_ID,
            role="gene_map",
            name=target.name,
            url="local://gene_map",
            actual_url="local://gene_map",
            bytes=len(raw),
            sha256=sha256_bytes(raw),
            etag=None,
            last_modified=None,
            release=None,
            snapshot=f"sha256:{sha256_bytes(raw)[:16]}",
            license_id="",
            license_uri=None,
            license_status="unverified",
            attribution=None,
            redistribution="unknown",
            local_only=True,
            parser_version=GENE_MAP_PARSER_VERSION,
            row_count=stats.rows_accepted,
            synthetic=False,
            row_count_semantics="local stable-identifier gene map rows",
        )
    return GeneMap(
        frozen_entries,
        frozen_systematic,
        resolved_binding,
        stats={
            **stats.as_dict(),
            "genes": len(frozen_entries),
            "genes_with_conflicting_rows": sum(
                1
                for by_db in frozen_entries.values()
                for ids in by_db.values()
                if len(ids) > 1
            ),
        },
    )


# ---------------------------------------------------------------------------
# Catalog view


def _catalog_pathways_and_xrefs(connection: sqlite3.Connection) -> dict[str, Any]:
    xrefs: dict[tuple[str, str], list[str]] = {}
    for row in connection.execute(
        "SELECT entity_st_id, db, id FROM xref ORDER BY entity_st_id, db, id"
    ):
        xrefs.setdefault((str(row["db"]), str(row["id"])), []).append(str(row["entity_st_id"]))
    entity_taxon: dict[str, int | None] = {}
    for row in connection.execute("SELECT st_id, taxon_id FROM entity ORDER BY st_id"):
        taxon = row["taxon_id"]
        entity_taxon[str(row["st_id"])] = None if taxon is None else int(taxon)
    pathway_taxon: dict[str, int] = {}
    for row in connection.execute("SELECT st_id, taxon_id FROM pathway ORDER BY st_id"):
        pathway_taxon[str(row["st_id"])] = int(row["taxon_id"])
    parents = {
        str(row["parent_st_id"])
        for row in connection.execute("SELECT DISTINCT parent_st_id FROM pathway_parent")
    }
    leaf_pathways = frozenset(
        pathway_id
        for pathway_id, taxon in pathway_taxon.items()
        if taxon == ALLOWED_TAXON and pathway_id not in parents
    )
    memberships: dict[str, list[str]] = {}
    for row in connection.execute(
        "SELECT entity_st_id, pathway_st_id FROM entity_pathway"
    ):
        entity = str(row["entity_st_id"])
        pathway = str(row["pathway_st_id"])
        if pathway_taxon.get(pathway) != ALLOWED_TAXON:
            continue
        memberships.setdefault(entity, []).append(pathway)
    entity_pathways: dict[str, tuple[str, ...]] = {}
    for entity, pathways in memberships.items():
        leaves = sorted({pathway for pathway in pathways if pathway in leaf_pathways})
        # Prefer the most specific (leaf) memberships; fall back to the recorded
        # memberships when every membership is an ancestor node.
        chosen = leaves if leaves else sorted(set(pathways))
        entity_pathways[entity] = tuple(chosen)
    evidence_total = int(connection.execute("SELECT COUNT(*) FROM evidence").fetchone()[0])
    return {
        "xrefs": {key: tuple(sorted(values)) for key, values in xrefs.items()},
        "entity_taxon": entity_taxon,
        "entity_pathways": entity_pathways,
        "pathway_taxon": pathway_taxon,
        "leaf_pathways": leaf_pathways,
        "evidence_total": evidence_total,
    }


def load_catalog_index(
    catalog_path: str | Path,
    *,
    manifest: str | Path | Mapping[str, Any] | None = None,
    verify: bool = True,
) -> CatalogIndex:
    """Open and verify a Stage L-2 catalog, returning a stable-ID mapping view."""

    path = Path(catalog_path)
    if path.is_symlink():
        _refuse("CATALOG_SYMLINK", "catalog database must not be a symlink", path=path.name)
    if not path.is_file():
        _refuse("CATALOG_MISSING", "catalog database is missing", path=path.name)
    try:
        report = catalog_module.check_catalog(path, manifest)
    except sqlite3.Error:
        _refuse(
            "CATALOG_UNREADABLE",
            "catalog database cannot be verified (malformed SQLite image)",
            path=path.name,
            exit_code=EXIT_MISMATCH,
        )
    if verify and not report["ok"]:
        first = report["errors"][0] if report["errors"] else {}
        _refuse(
            str(first.get("code", "CATALOG_INVALID")),
            "catalog database failed integrity verification",
            path=path.name,
            exit_code=EXIT_MISMATCH,
        )
    manifest_sha: str | None = None
    if manifest is not None and not isinstance(manifest, Mapping):
        manifest_sha = sha256_file(manifest)
    elif isinstance(manifest, Mapping):
        manifest_sha = stable_digest(dict(manifest))
    connection = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        meta = connection.execute("SELECT * FROM catalog_meta").fetchone()
        details = _catalog_pathways_and_xrefs(connection)
        species = {
            int(row["taxon_id"])
            for row in connection.execute("SELECT taxon_id FROM species")
        }
        if ALLOWED_TAXON not in species:
            _refuse(
                "CATALOG_SPECIES_SCOPE",
                "catalog does not cover Saccharomyces cerevisiae (taxon 4932)",
                path=path.name,
            )
        record = CatalogRecord(
            filename=path.name,
            bytes=len(path.read_bytes()),
            sha256=sha256_file(path),
            content_digest=str(report.get("content_digest", "")),
            reactome_release=str(report.get("reactome_release", "")),
            schema_version=int(report.get("schema_version", 0)),
            manifest_sha256=manifest_sha,
            evidence_rows_before=int(details["evidence_total"]),
        )
    finally:
        connection.close()
    return CatalogIndex(
        record,
        xrefs=details["xrefs"],
        entity_taxon=details["entity_taxon"],
        entity_pathways=details["entity_pathways"],
        pathway_taxon=details["pathway_taxon"],
        leaf_pathways=details["leaf_pathways"],
    )


# ---------------------------------------------------------------------------
# Grading helpers


def _mapping_for(
    sgd_id: str,
    feature_name: str,
    gene_map: GeneMap | None,
    catalog: CatalogIndex | None,
) -> GeneMapping:
    """Map one SGD stable identifier to catalog entities through stable IDs only."""

    reasons: list[str] = []
    methods: dict[str, str] = {}
    if not _SGD_ID_RE.fullmatch(sgd_id):
        return GeneMapping(sgd_id, (), ("gene_key_unrecognised",), (), "malformed SGDID")
    if catalog is None:
        return GeneMapping(sgd_id, (), ("catalog_absent",), (), "no catalog supplied")
    entities: set[str] = set()

    # Direct catalog cross-reference in the SGD namespace (a catalog may carry
    # SGDID/systematic-name xrefs; no display-name matching is ever performed).
    for identifier in dict.fromkeys([sgd_id, feature_name]):
        if not identifier:
            continue
        for entity in catalog.entities_for_xref("SGD", identifier):
            entities.add(entity)
            methods[entity] = "catalog_xref:SGD"

    if gene_map is not None:
        by_db = gene_map.entries_for(sgd_id)
        declared_systematic = gene_map.systematic_names_for(sgd_id)
        if declared_systematic and feature_name and feature_name not in declared_systematic:
            reasons.append("systematic_name_mismatch")
        for db in sorted(by_db):
            ids = by_db[db]
            if len(ids) > 1:
                reasons.append("gene_mapping_conflict")
                continue
            for identifier in ids:
                matches = catalog.entities_for_xref(db, identifier)
                if not matches:
                    continue
                for entity in matches:
                    entities.add(entity)
                    methods[entity] = f"gene_map:{db}"
        if not by_db and not declared_systematic and not entities:
            reasons.append("gene_unmapped")
        elif by_db and not entities and "gene_mapping_conflict" not in reasons:
            reasons.append("gene_entity_not_in_catalog")
    elif not entities:
        reasons.append("gene_unmapped")

    if "gene_mapping_conflict" in reasons or "systematic_name_mismatch" in reasons:
        return GeneMapping(sgd_id, (), tuple(reasons), (), "conflicting stable-identifier mapping")
    if not entities:
        if "gene_entity_not_in_catalog" in reasons or "gene_unmapped" in reasons:
            return GeneMapping(sgd_id, (), tuple(dict.fromkeys(reasons)), (), "no catalog entity")
        return GeneMapping(sgd_id, (), ("gene_unmapped",), (), "no catalog entity")

    taxon_bad = sorted(entity for entity in entities if catalog.entity_taxon.get(entity) != ALLOWED_TAXON)
    if taxon_bad:
        return GeneMapping(
            sgd_id,
            (),
            ("entity_taxon_mismatch",),
            tuple((entity, methods[entity]) for entity in taxon_bad),
            "mapped catalog entity is outside taxon 4932",
        )
    by_namespace: dict[str, set[str]] = {}
    for entity in entities:
        namespace = _entity_namespace(entity)
        by_namespace.setdefault(namespace, set()).add(entity)
    ambiguous = [namespace for namespace, members in by_namespace.items() if len(members) > 1]
    if ambiguous:
        return GeneMapping(
            sgd_id,
            (),
            ("gene_ambiguous",),
            tuple(sorted(methods.items())),
            "more than one catalog entity in one namespace",
        )
    ordered = tuple(sorted(entities))
    return GeneMapping(
        sgd_id,
        ordered,
        tuple(dict.fromkeys(reasons)),
        tuple((entity, methods[entity]) for entity in ordered),
        "stable-identifier catalog mapping",
    )


def _phenotype_missing(
    observation: PhenotypeObservation,
    mapping: GeneMapping,
) -> tuple[str, ...]:
    reasons: list[str] = list(mapping.reasons)
    sgd_refs, pmids = _cite_parts(observation.reference)
    if not sgd_refs and not pmids:
        reasons.append("citation_missing")
    elif not pmids:
        reasons.append("pmid_missing")
    if not observation.strain_background:
        reasons.append("strain_missing")
    elif observation.strain_background not in STANDARD_STRAINS:
        reasons.append("non_standard_strain")
    if observation.mutant_type not in STANDARD_MUTANT_TYPES:
        reasons.append("mutant_type_unrecognized")
    elif observation.mutant_type == "unspecified" and not observation.mutant_description:
        reasons.append("mutant_unspecified")
    if observation.feature_type not in STANDARD_FEATURE_TYPES:
        if not observation.feature_type:
            reasons.append("feature_type_missing")
        else:
            reasons.append("feature_type_unrecognized")
    if not observation.experiment_type:
        reasons.append("experiment_type_unrecognized")
    _observable, _qualifier, _direction, phenotype_reason = _normalise_phenotype(observation.phenotype)
    if phenotype_reason != "ok":
        reasons.append(phenotype_reason)
    if not observation.chemical and not observation.condition:
        reasons.append("condition_unspecified")
    if mapping.mapped and not any(
        True for _entity in mapping.entities
    ):  # pragma: no cover - defensive
        reasons.append("gene_unmapped")
    return tuple(dict.fromkeys(reasons))


def _phenotype_pathway_links(
    mapping: GeneMapping,
    catalog: CatalogIndex | None,
    *,
    conflicted: bool,
) -> tuple[tuple[PathwayLink, ...], bool]:
    if catalog is None or not mapping.mapped:
        return (), False
    pathways: set[str] = set()
    for entity in mapping.entities:
        pathways.update(catalog.pathways_for(entity))
    if not pathways:
        return (), False
    status = LINK_CONFLICTED if conflicted else LINK_ACCEPTED
    links = tuple(
        PathwayLink(
            pathway_st_id=pathway,
            method="gene_entity_membership",
            confidence=0.6 if pathway in catalog.leaf_pathways else 0.3,
            status=status,
        )
        for pathway in sorted(pathways)
    )
    return links, True


def _conditions_json(payload: Mapping[str, Any]) -> str:
    return canonical_json(dict(payload))


def _conflict_group_id(group_key: tuple[str, ...]) -> str:
    payload = {
        "group": list(group_key),
        "schema": "cytoweave.stage_l.evidence_conflict_group/v1",
    }
    return "CG-" + stable_digest(payload)[:16]


def _is_conflicting_directions(directions: Iterable[str]) -> bool:
    classes = {DIRECTION_CLASSES[direction] for direction in directions if direction in DIRECTION_CLASSES}
    for pair in CONFLICT_DIRECTION_PAIRS:
        if pair <= classes:
            return True
    return False


# ---------------------------------------------------------------------------
# Build


@dataclass
class _Counters:
    phenotype_rows_read: int = 0
    phenotype_rows_accepted: int = 0
    phenotype_duplicates_collapsed: int = 0
    go_slim_rows_read: int = 0
    go_slim_rows_accepted: int = 0
    go_slim_duplicates_collapsed: int = 0
    evidence_e0: int = 0
    evidence_e1: int = 0
    evidence_e2: int = 0
    evidence_entity_links: int = 0
    evidence_pathway_links: int = 0
    links_accepted: int = 0
    links_conflicted: int = 0
    links_rejected: int = 0
    conflict_groups: int = 0
    conflicted_evidence: int = 0
    citations_total: int = 0
    pmids_total: int = 0
    go_slim_not_admitted: int = 0
    evidence_source_phenotype: int = 0
    evidence_source_go_slim: int = 0
    phenotype_e2: int = 0
    phenotype_e0: int = 0

    def by_grade(self) -> dict[str, int]:
        return {"E0": self.evidence_e0, "E1": self.evidence_e1, "E2": self.evidence_e2}


def build_evidence(
    phenotype: str | Path,
    *,
    source_lock: str | Path | Mapping[str, Any],
    catalog: str | Path | None = None,
    catalog_manifest: str | Path | Mapping[str, Any] | None = None,
    go_slim: str | Path | None = None,
    gene_map: str | Path | None = None,
    supplemental_sources: str | Path | Mapping[str, Any] | None = None,
    phenotype_source_id: str = PHENOTYPE_SOURCE_ID,
    go_slim_source_id: str = GO_SLIM_SOURCE_ID,
    gene_map_source_id: str = GENE_MAP_SOURCE_ID,
    synthetic: bool = False,
) -> EvidenceIndex:
    """Build a deterministic Stage L-4 evidence index from local-only sources.

    Every source is verified against its lock/binding record before parsing.
    No network access is performed and no record is fabricated.  The returned
    :class:`EvidenceIndex` carries accepted E1/E2 records plus E0 downgrades and
    the aggregate report; :func:`attach_to_catalog` can optionally insert the
    accepted rows into a copy of a verified catalog.
    """

    phenotype_path = Path(phenotype)
    lock_records = load_source_lock(source_lock)
    phenotype_record = lock_records.get(phenotype_source_id)
    if phenotype_record is None:
        _refuse(
            "SOURCE_NOT_IN_LOCK",
            "the SGD phenotype source is not present in the L-1 source lock",
            path=phenotype_source_id,
        )
    phenotype_binding = _bind_source(
        phenotype_record,
        path=phenotype_path,
        source_id=phenotype_source_id,
        role="phenotype_observation",
        synthetic=synthetic,
    )
    bindings: list[SourceBinding] = [phenotype_binding]

    go_binding: SourceBinding | None = None
    go_raw_text: str | None = None
    go_annotations: tuple[GoSlimAnnotation, ...] = ()
    if go_slim is not None:
        go_path = Path(go_slim)
        go_record = lock_records.get(go_slim_source_id)
        if go_record is None:
            _refuse(
                "SOURCE_NOT_IN_LOCK",
                "the SGD GO-Slim source is not present in the L-1 source lock",
                path=go_slim_source_id,
            )
        go_binding = _bind_source(
            go_record,
            path=go_path,
            source_id=go_slim_source_id,
            role="go_slim_annotation",
            synthetic=synthetic,
        )
        bindings.append(go_binding)
        go_raw_text = _decode_strict(go_path.read_bytes(), source=go_path.name)

    resolved_gene_map: GeneMap | None = None
    if gene_map is not None:
        supplemental = load_supplemental_sources(supplemental_sources)
        gene_binding = _bind_supplemental(
            supplemental,
            source_id=gene_map_source_id,
            path=Path(gene_map),
            role="gene_map",
            synthetic=synthetic,
        )
        bindings.append(gene_binding)
        resolved_gene_map = load_gene_map(gene_map, binding=gene_binding)

    catalog_index: CatalogIndex | None = None
    if catalog is not None:
        catalog_index = load_catalog_index(catalog, manifest=catalog_manifest)

    # -- phenotype pass 1: de-duplicate + map + conflict grouping -----------
    phenotype_raw = phenotype_path.read_bytes()
    if len(phenotype_raw) != phenotype_binding.bytes or sha256_bytes(phenotype_raw) != phenotype_binding.sha256:
        _refuse(
            "SOURCE_SHA256_MISMATCH",
            "phenotype bytes changed after the binding was verified",
            path=phenotype_source_id,
            exit_code=EXIT_MISMATCH,
        )
    phenotype_text = _decode_strict(phenotype_raw, source=phenotype_path.name)
    phenotype_stats = _TsvStats()
    counters = _Counters()
    # Exact duplicate rows are collapsed: a repeated observation must never
    # double-count evidence (design §3).  Only the raw unique lines are kept so
    # the second pass does not carry fourteen string objects per row.
    seen_lines: set[str] = set()
    unique_lines: list[tuple[int, str]] = []
    for line_number, raw_line, _fields in _iter_raw_rows(
        phenotype_text,
        source=phenotype_path.name,
        expected_fields=PHENOTYPE_COLUMN_COUNT,
        stats=phenotype_stats,
    ):
        if raw_line in seen_lines:
            counters.phenotype_duplicates_collapsed += 1
            continue
        seen_lines.add(raw_line)
        unique_lines.append((line_number, raw_line))
    counters.phenotype_rows_read = phenotype_stats.rows_read
    counters.phenotype_rows_accepted = phenotype_stats.rows_read

    mapping_cache: dict[str, GeneMapping] = {}
    group_directions: dict[tuple[str, ...], list[str]] = {}
    for line_number, raw_line in unique_lines:
        observation = _parse_phenotype_fields(line_number, raw_line.split("\t"))
        if observation.sgd_id not in mapping_cache:
            mapping_cache[observation.sgd_id] = _mapping_for(
                observation.sgd_id,
                observation.feature_name,
                resolved_gene_map,
                catalog_index,
            )
        mapping = mapping_cache[observation.sgd_id]
        reasons = _phenotype_missing(observation, mapping)
        fatal = any(reason in FATAL_MISSING for reason in reasons)
        if fatal:
            continue
        group_key = (
            observation.sgd_id,
            observation.observable.casefold(),
            observation.chemical.casefold(),
            observation.condition.casefold(),
            observation.strain_background,
            observation.mutant_type,
            observation.mutant_description,
        )
        group_directions.setdefault(group_key, []).append(observation.direction)

    conflict_lookup: dict[tuple[str, ...], str] = {}
    for group_key, directions in group_directions.items():
        if _is_conflicting_directions(directions):
            conflict_lookup[group_key] = _conflict_group_id(group_key)
    counters.conflict_groups = len(conflict_lookup)

    # -- phenotype pass 2: grade + emit -------------------------------------
    records: list[EvidenceRecord] = []
    missing_counter: dict[str, int] = {}
    rejection_counter: dict[str, int] = {}
    rejection_samples: list[dict[str, Any]] = []
    conflict_members: dict[str, list[EvidenceRecord]] = {}
    citations: set[str] = set()
    pmids: set[str] = set()

    for line_number, raw_line in unique_lines:
        observation = _parse_phenotype_fields(line_number, raw_line.split("\t"))
        mapping = mapping_cache[observation.sgd_id]
        reasons = _phenotype_missing(observation, mapping)
        fatal = [reason for reason in reasons if reason in FATAL_MISSING]
        grade = GRADE_E0 if fatal else GRADE_E2
        group_key = (
            observation.sgd_id,
            observation.observable.casefold(),
            observation.chemical.casefold(),
            observation.condition.casefold(),
            observation.strain_background,
            observation.mutant_type,
            observation.mutant_description,
        )
        conflict_group = conflict_lookup.get(group_key)
        if grade == GRADE_E2:
            links, has_membership = _phenotype_pathway_links(
                mapping,
                catalog_index,
                conflicted=conflict_group is not None,
            )
            if not has_membership:
                reasons = tuple(dict.fromkeys([*reasons, "no_pathway_membership"]))
            admitted_entities: tuple[str, ...] = mapping.entities
        else:
            # E0 records keep the candidate mapping in the report/conditions
            # JSON for audit but are never admitted to evidence_entity or
            # evidence_pathway (design §3: E0 is structure/mapping candidate
            # only, not an auditable observation).
            links = ()
            admitted_entities = ()
        conditions = observation.conditions_payload()
        conditions.update(
            {
                "source_release": phenotype_binding.snapshot,
                "mapping_status": "mapped" if mapping.mapped else "unmapped",
                "mapping_methods": {entity: method for entity, method in mapping.methods},
                "candidate_entities": list(mapping.entities),
                "missing": list(reasons),
                "grade": grade,
            }
        )
        citation = observation.reference if any(_cite_parts(observation.reference)) else None
        record = EvidenceRecord(
            evidence_id=f"SGD-PHENO-{line_number:09d}",
            source=phenotype_source_id,
            accession=observation.sgd_id,
            grade=grade,
            citation=citation,
            conditions_json=_conditions_json(conditions),
            conflict_group=conflict_group,
            missing=reasons,
            entity_st_ids=admitted_entities,
            pathway_links=links,
            line=line_number,
        )
        records.append(record)
        counters.evidence_source_phenotype += 1
        if grade == GRADE_E0:
            counters.evidence_e0 += 1
            counters.phenotype_e0 += 1
            for reason in fatal:
                rejection_counter[reason] = rejection_counter.get(reason, 0) + 1
            if len(rejection_samples) < 10:
                rejection_samples.append(
                    {
                        "evidence_id": record.evidence_id,
                        "reasons": sorted(fatal),
                        "accession": record.accession,
                    }
                )
        else:
            counters.evidence_e2 += 1
            counters.phenotype_e2 += 1
            counters.citations_total += 1
            citations.add(citation or "")
            pmids.update(observation.pmids)
            counters.pmids_total += len(observation.pmids)
        for reason in reasons:
            missing_counter[reason] = missing_counter.get(reason, 0) + 1
        counters.evidence_entity_links += len(record.entity_st_ids)
        for link in record.pathway_links:
            counters.evidence_pathway_links += 1
            if link.status == LINK_ACCEPTED:
                counters.links_accepted += 1
            elif link.status == LINK_CONFLICTED:
                counters.links_conflicted += 1
            else:  # pragma: no cover - vocabulary guard
                counters.links_rejected += 1
        if conflict_group is not None and grade == GRADE_E2:
            counters.conflicted_evidence += 1
            conflict_members.setdefault(conflict_group, []).append(record)

    # -- GO-Slim pass: E1 annotation-level evidence -------------------------
    go_missing_counter: dict[str, int] = {}
    go_rejection_counter: dict[str, int] = {}
    go_rejection_samples: list[dict[str, Any]] = []
    if go_binding is not None and go_raw_text is not None:
        go_stats = _TsvStats()
        go_rows = list(
            _iter_data_rows(
                go_raw_text,
                source=go_binding.name,
                expected_fields=GO_SLIM_COLUMN_COUNT,
                stats=go_stats,
            )
        )
        counters.go_slim_rows_read = go_stats.rows_read
        counters.go_slim_rows_accepted = go_stats.rows_read
        seen_go: set[tuple[str, str, str]] = set()
        unique_go: list[tuple[int, list[str]]] = []
        for line_number, fields in go_rows:
            annotation = _parse_go_slim_fields(line_number, fields)
            key = (annotation.sgd_id, annotation.aspect, annotation.go_id)
            if key in seen_go:
                counters.go_slim_duplicates_collapsed += 1
                continue
            seen_go.add(key)
            unique_go.append((line_number, fields))
        go_citation = f"SGD:go_slim_mapping.tab@sha256:{go_binding.sha256[:16]}"
        for line_number, fields in unique_go:
            annotation = _parse_go_slim_fields(line_number, fields)
            if not _SGD_ID_RE.fullmatch(annotation.sgd_id):
                reasons: tuple[str, ...] = ("gene_key_unrecognised",)
                mapping = GeneMapping(annotation.sgd_id, (), reasons, (), "malformed SGDID")
            else:
                if annotation.sgd_id not in mapping_cache:
                    mapping_cache[annotation.sgd_id] = _mapping_for(
                        annotation.sgd_id,
                        annotation.feature_name,
                        resolved_gene_map,
                        catalog_index,
                    )
                mapping = mapping_cache[annotation.sgd_id]
                reasons = tuple(reason for reason in mapping.reasons if reason in E1_BLOCKING_MISSING)
            if reasons:
                counters.go_slim_not_admitted += 1
                for reason in reasons:
                    go_rejection_counter[reason] = go_rejection_counter.get(reason, 0) + 1
                    go_missing_counter[reason] = go_missing_counter.get(reason, 0) + 1
                if len(go_rejection_samples) < 10:
                    go_rejection_samples.append(
                        {
                            "line": line_number,
                            "accession": annotation.sgd_id,
                            "go_id": annotation.go_id,
                            "reasons": sorted(reasons),
                        }
                    )
                continue
            links: list[PathwayLink] = []
            if catalog_index is not None:
                pathways: set[str] = set()
                for entity in mapping.entities:
                    pathways.update(catalog_index.pathways_for(entity))
                links = [
                    PathwayLink(
                        pathway_st_id=pathway,
                        method="gene_entity_membership",
                        confidence=0.6 if pathway in catalog_index.leaf_pathways else 0.3,
                        status=LINK_ACCEPTED,
                    )
                    for pathway in sorted(pathways)
                ]
            reasons = () if links else ("no_pathway_membership",)
            conditions = annotation.conditions_payload()
            conditions.update(
                {
                    "source_release": go_binding.snapshot,
                    "mapping_status": "mapped",
                    "mapping_methods": {entity: method for entity, method in mapping.methods},
                    "missing": list(reasons),
                    "grade": GRADE_E1,
                }
            )
            record = EvidenceRecord(
                evidence_id=f"SGD-GOSLIM-{line_number:07d}",
                source=go_slim_source_id,
                accession=annotation.go_id,
                grade=GRADE_E1,
                citation=go_citation,
                conditions_json=_conditions_json(conditions),
                conflict_group=None,
                missing=reasons,
                entity_st_ids=mapping.entities,
                pathway_links=tuple(links),
                line=line_number,
            )
            records.append(record)
            counters.evidence_e1 += 1
            counters.evidence_source_go_slim += 1
            counters.citations_total += 1
            citations.add(go_citation)
            for reason in reasons:
                missing_counter[reason] = missing_counter.get(reason, 0) + 1
            counters.evidence_entity_links += len(record.entity_st_ids)
            for link in record.pathway_links:
                counters.evidence_pathway_links += 1
                counters.links_accepted += 1

    # Missing reasons that originate in GO-Slim rows are reported separately so
    # phenotype and annotation-level accounting never blur together.
    if go_missing_counter:
        for reason, count in go_missing_counter.items():
            missing_counter[reason] = missing_counter.get(reason, 0) + count

    # -- conflict report ----------------------------------------------------
    conflict_samples: list[dict[str, Any]] = []
    for conflict_group in sorted(conflict_members)[:10]:
        members = sorted(conflict_members[conflict_group], key=lambda item: item.evidence_id)
        conflict_samples.append(
            {
                "conflict_group": conflict_group,
                "evidence_ids": [member.evidence_id for member in members],
                "directions": sorted({_direction_of(member) for member in members}),
                "accessions": sorted({member.accession for member in members}),
            }
        )

    conflict_report = {
        "groups": counters.conflict_groups,
        "conflicted_evidence": counters.conflicted_evidence,
        "samples": conflict_samples,
        "rule": (
            "same (gene, observable, chemical, condition, strain, mutant type, allele) "
            "with strictly opposite normalised directions"
        ),
    }

    # -- aggregate counts, digests and report -------------------------------
    sources_sorted = tuple(sorted(bindings, key=lambda item: item.source_id))
    sources_digest = stable_digest(
        {"schema": CATALOG_EVIDENCE_INDEX_SCHEMA, "sources": [item.digest_payload() for item in sources_sorted]}
    )
    catalog_digest = (
        "none"
        if catalog_index is None
        else stable_digest(catalog_index.record.digest_payload())
    )
    records.sort(key=lambda item: item.evidence_id)
    payload_digest = _payload_digest(records, sources_digest, catalog_digest)

    missing_report = {
        "total": sum(missing_counter.values()),
        "by_reason": dict(sorted(missing_counter.items())),
        "reasons": {reason: MISSING_REASONS[reason] for reason in sorted(missing_counter)},
    }
    rejection_report = {
        "rows": counters.evidence_e0,
        "by_reason": dict(sorted(rejection_counter.items())),
        "samples": rejection_samples,
        "go_slim_not_admitted": counters.go_slim_not_admitted,
        "go_slim_by_reason": dict(sorted(go_rejection_counter.items())),
        "go_slim_samples": go_rejection_samples,
        "duplicates_collapsed": {
            "phenotype_rows": counters.phenotype_duplicates_collapsed,
            "go_slim_rows": counters.go_slim_duplicates_collapsed,
        },
    }
    citations_report = {
        "total": counters.citations_total,
        "distinct": len(citations),
        "pmids_total": counters.pmids_total,
        "pmids_distinct": len(pmids),
        "sha256": sha256_bytes("\n".join(sorted(citations)).encode("utf-8")),
        "samples": sorted(citations)[:10],
    }
    evidence_by_source = {
        phenotype_source_id: {
            "E0": counters.phenotype_e0,
            "E1": 0,
            "E2": counters.phenotype_e2,
            "records": counters.evidence_source_phenotype,
        },
        go_slim_source_id: {
            "E0": 0,
            "E1": counters.evidence_e1,
            "E2": 0,
            "records": counters.evidence_source_go_slim,
        },
    }
    if go_binding is None:
        evidence_by_source.pop(go_slim_source_id, None)
    counts = {
        "phenotype_rows_read": counters.phenotype_rows_read,
        "phenotype_rows_accepted": counters.phenotype_rows_accepted,
        "phenotype_comment_lines": phenotype_stats.comment_lines,
        "phenotype_blank_lines": phenotype_stats.blank_lines,
        "phenotype_rows_duplicates_collapsed": counters.phenotype_duplicates_collapsed,
        "phenotype_rows_unique": len(unique_lines),
        "go_slim_rows_read": counters.go_slim_rows_read,
        "go_slim_rows_accepted": counters.go_slim_rows_accepted,
        "go_slim_rows_duplicates_collapsed": counters.go_slim_duplicates_collapsed,
        "gene_map_rows": 0 if resolved_gene_map is None else int(resolved_gene_map.stats.get("rows_accepted", 0)),
        "gene_map_genes": 0 if resolved_gene_map is None else len(resolved_gene_map),
        "mapping": _mapping_counts(mapping_cache, records),
        "evidence_total": len(records),
        "evidence_by_grade": counters.by_grade(),
        "evidence_by_source": {source: record["records"] for source, record in evidence_by_source.items()},
        "evidence_by_grade_source": evidence_by_source,
        "evidence_accepted": counters.evidence_e1 + counters.evidence_e2,
        "evidence_rejected": counters.evidence_e0,
        "evidence_entity_links": counters.evidence_entity_links,
        "evidence_pathway_links": counters.evidence_pathway_links,
        "evidence_pathway_by_status": {
            "accepted": counters.links_accepted,
            "rejected": counters.links_rejected,
            "conflicted": counters.links_conflicted,
        },
        "conflict_groups": counters.conflict_groups,
        "conflicted_evidence": counters.conflicted_evidence,
        "citations_total": counters.citations_total,
        "citations_distinct": len(citations),
        "pmids_total": counters.pmids_total,
        "pmids_distinct": len(pmids),
        "missing_total": missing_report["total"],
        "rejection_total": counters.evidence_e0,
        "go_slim_not_admitted": counters.go_slim_not_admitted,
    }
    index = EvidenceIndex(
        records=records,
        sources=sources_sorted,
        catalog=None if catalog_index is None else catalog_index.record,
        counts=counts,
        missing=missing_report,
        rejections=rejection_report,
        conflicts=conflict_report,
        citations=citations_report,
        payload_digest=payload_digest,
        sources_digest=sources_digest,
        catalog_digest=catalog_digest,
        synthetic=synthetic,
    )
    return index


def _direction_of(record: EvidenceRecord) -> str:
    try:
        payload = json.loads(record.conditions_json)
    except (TypeError, json.JSONDecodeError):  # pragma: no cover - defensive
        return "unknown"
    value = payload.get("direction")
    return str(value) if isinstance(value, str) else "unknown"


def _mapping_counts(
    mapping_cache: Mapping[str, GeneMapping],
    records: Sequence[EvidenceRecord],
) -> dict[str, Any]:
    mapped = sum(1 for mapping in mapping_cache.values() if mapping.mapped)
    reasons: dict[str, int] = {}
    for mapping in mapping_cache.values():
        for reason in mapping.reasons:
            reasons[reason] = reasons.get(reason, 0) + 1
    mapped_entities = {
        entity
        for record in records
        for entity in record.entity_st_ids
    }
    return {
        "genes_seen": len(mapping_cache),
        "genes_mapped": mapped,
        "genes_unmapped": len(mapping_cache) - mapped,
        "mapped_entities": len(mapped_entities),
        "by_reason": dict(sorted(reasons.items())),
    }


def _payload_digest(
    records: Sequence[EvidenceRecord],
    sources_digest: str,
    catalog_digest: str,
) -> str:
    """Streaming content digest of the exact evidence/entity/pathway rows.

    Sorting is fixed by ``evidence_id`` (records) and by primary-key order for
    the child rows, so the digest is independent of file order, hash iteration
    order or wall-clock time (design §4 determinism rule).
    """

    digest = hashlib.sha256()
    digest.update(EVIDENCE_INDEX_SCHEMA.encode("utf-8"))
    digest.update(b"\n")
    digest.update(sources_digest.encode("utf-8"))
    digest.update(b"\n")
    digest.update(catalog_digest.encode("utf-8"))
    digest.update(b"\n")
    def emit(section: str, rows: Iterable[Sequence[Any]]) -> None:
        digest.update(f"section:{section}\n".encode("utf-8"))
        count = 0
        for row in rows:
            digest.update(canonical_json(list(row)).encode("utf-8"))
            digest.update(b"\n")
            count += 1
        digest.update(f"rows:{count}\n".encode("utf-8"))

    emit("evidence", (record.evidence_row() for record in records))
    emit("evidence_entity", (row for record in records for row in record.entity_rows()))
    emit("evidence_pathway", (row for record in records for row in record.pathway_rows()))
    return digest.hexdigest()


def write_report(index: EvidenceIndex, path: str | Path, *, synthetic: bool = False) -> Path:
    """Write the deterministic JSON evidence report (no timestamp, no paths)."""

    target = Path(path)
    if not synthetic and _is_within(target, REPO_ROOT):
        _refuse(
            "OUTPUT_INSIDE_REPOSITORY",
            "full evidence reports are local-only; writing inside the repository is refused",
            path=target.name,
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(_pretty_json(index.report()))
    return target


# ---------------------------------------------------------------------------
# Optional attach to a catalog copy


def _catalog_evidence_counts(connection: sqlite3.Connection) -> dict[str, int]:
    return {
        "evidence": int(connection.execute("SELECT COUNT(*) FROM evidence").fetchone()[0]),
        "evidence_entity": int(connection.execute("SELECT COUNT(*) FROM evidence_entity").fetchone()[0]),
        "evidence_pathway": int(connection.execute("SELECT COUNT(*) FROM evidence_pathway").fetchone()[0]),
    }


def _validate_rows_against_catalog(
    connection: sqlite3.Connection,
    *,
    evidence_rows: Sequence[Sequence[Any]],
    entity_rows: Sequence[tuple[str, str]],
    pathway_rows: Sequence[tuple[str, str, str, float, str]],
) -> None:
    errors: list[dict[str, str]] = []
    evidence_ids = {str(row[0]) for row in evidence_rows}
    grades = {str(row[0]): str(row[3]) for row in evidence_rows}
    if len(evidence_ids) != len(evidence_rows):
        errors.append(_diagnostic("evidence", "DUPLICATE_EVIDENCE_ID", "duplicate evidence ids"))
    linked_entities: set[str] = set()
    for evidence_id, entity_st_id in entity_rows:
        if evidence_id not in evidence_ids:
            errors.append(_diagnostic(evidence_id, "ORPHAN_EVIDENCE_ENTITY", "evidence/entity row references unknown evidence"))
        linked_entities.add(evidence_id)
        if connection.execute("SELECT 1 FROM entity WHERE st_id = ?", (entity_st_id,)).fetchone() is None:
            errors.append(_diagnostic(evidence_id, "ORPHAN_EVIDENCE_ENTITY", "evidence/entity row references unknown entity"))
    linked_pathways: set[str] = set()
    pathway_taxa: dict[str, int] = {}
    for evidence_id, pathway_st_id, _method, confidence, status in pathway_rows:
        if evidence_id not in evidence_ids:
            errors.append(_diagnostic(evidence_id, "ORPHAN_EVIDENCE_PATHWAY", "evidence/pathway row references unknown evidence"))
        linked_pathways.add(evidence_id)
        if pathway_st_id not in pathway_taxa:
            row = connection.execute(
                "SELECT taxon_id FROM pathway WHERE st_id = ?", (pathway_st_id,)
            ).fetchone()
            pathway_taxa[pathway_st_id] = -1 if row is None else int(row["taxon_id"])
        taxon = pathway_taxa[pathway_st_id]
        if taxon < 0:
            errors.append(_diagnostic(evidence_id, "ORPHAN_EVIDENCE_PATHWAY", "evidence/pathway row references unknown pathway"))
        elif taxon != ALLOWED_TAXON:
            errors.append(_diagnostic(evidence_id, "EVIDENCE_PATHWAY_TAXON", "evidence/pathway target is not taxon 4932"))
        if status not in PATHWAY_LINK_STATUSES:
            errors.append(_diagnostic(evidence_id, "ILLEGAL_EVIDENCE_STATUS", "evidence/pathway status is not admitted"))
        if not 0.0 <= float(confidence) <= 1.0:
            errors.append(_diagnostic(evidence_id, "MALFORMED_CONFIDENCE", "confidence must lie in [0, 1]"))
    for evidence_id, grade in grades.items():
        if grade not in EVIDENCE_GRADES:
            errors.append(_diagnostic(evidence_id, "ILLEGAL_EVIDENCE_GRADE", "evidence grade is not E0/E1/E2"))
        if grade == GRADE_E0 and evidence_id in linked_pathways:
            errors.append(_diagnostic(evidence_id, "E0_PATHWAY_LINK", "E0 evidence must not be linked to a pathway"))
        if grade in (GRADE_E1, GRADE_E2) and evidence_id not in linked_entities:
            errors.append(_diagnostic(evidence_id, "ADMITTED_EVIDENCE_WITHOUT_ENTITY", "E1/E2 evidence needs an entity link"))
    if errors:
        raise EvidenceError(errors, message="inserted evidence failed attach validation")


def attach_to_catalog(
    catalog_path: str | Path,
    index: EvidenceIndex,
    output: str | Path,
    *,
    manifest: str | Path | Mapping[str, Any] | None = None,
    attach_manifest: str | Path | None = None,
    replace_evidence: bool = False,
    include_e0: bool = False,
    fixture_mode: bool = False,
) -> dict[str, Any]:
    """Copy a verified catalog and insert the evidence rows with integrity checks.

    The catalog is never modified in place: bytes are copied to ``output``
    (outside the repository unless ``fixture_mode``), rows are inserted inside a
    single transaction with ``PRAGMA foreign_keys=ON``, the logical content
    digest in ``catalog_meta`` is recomputed, and the result is re-verified with
    :func:`cytoweave.stage_l_catalog.check_catalog`.  A standalone, deterministic
    attach manifest is written beside the output.
    """

    source_path = Path(catalog_path)
    target = Path(output)
    if not fixture_mode and (_is_within(target, REPO_ROOT) or _is_within(Path(str(target) + ".attach.json"), REPO_ROOT)):
        _refuse(
            "OUTPUT_INSIDE_REPOSITORY",
            "the attached catalog is local-only; writing inside the repository is refused",
            path=target.name,
        )
    if target.exists():
        _refuse("OUTPUT_EXISTS", "attach output already exists", path=target.name)
    try:
        report = catalog_module.check_catalog(source_path, manifest)
    except sqlite3.Error:
        _refuse(
            "CATALOG_UNREADABLE",
            "catalog database cannot be verified (malformed SQLite image)",
            path=source_path.name,
            exit_code=EXIT_MISMATCH,
        )
    if not report["ok"]:
        first = report["errors"][0] if report["errors"] else {}
        _refuse(
            str(first.get("code", "CATALOG_INVALID")),
            "catalog failed integrity verification before attach",
            path=source_path.name,
            exit_code=EXIT_MISMATCH,
        )
    before_sha = sha256_file(source_path)
    before_digest = str(report.get("content_digest", ""))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(source_path.read_bytes())
    connection = sqlite3.connect(target.as_posix())
    connection.row_factory = sqlite3.Row
    inserted = {"evidence": 0, "evidence_entity": 0, "evidence_pathway": 0}
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        existing = _catalog_evidence_counts(connection)
        if any(existing.values()) and not replace_evidence:
            _refuse(
                "CATALOG_EVIDENCE_NOT_EMPTY",
                "catalog already contains evidence rows; pass replace_evidence=True deliberately",
                path=target.name,
            )
        connection.execute("BEGIN")
        if replace_evidence:
            connection.execute("DELETE FROM evidence_pathway")
            connection.execute("DELETE FROM evidence_entity")
            connection.execute("DELETE FROM evidence")
        evidence_rows = index.evidence_rows(include_e0=include_e0)
        entity_rows = index.entity_rows(include_e0=include_e0)
        pathway_rows = index.pathway_rows(include_e0=include_e0)
        _validate_rows_against_catalog(
            connection,
            evidence_rows=evidence_rows,
            entity_rows=entity_rows,
            pathway_rows=pathway_rows,
        )
        connection.executemany(
            "INSERT INTO evidence (evidence_id, source, accession, grade, citation, conditions_json, conflict_group)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            evidence_rows,
        )
        connection.executemany(
            "INSERT INTO evidence_entity (evidence_id, entity_st_id) VALUES (?, ?)",
            sorted(entity_rows),
        )
        connection.executemany(
            "INSERT INTO evidence_pathway (evidence_id, pathway_st_id, method, confidence, status)"
            " VALUES (?, ?, ?, ?, ?)",
            sorted(pathway_rows),
        )
        inserted = {
            "evidence": len(evidence_rows),
            "evidence_entity": len(entity_rows),
            "evidence_pathway": len(pathway_rows),
        }
        meta = connection.execute("SELECT reactome_release FROM catalog_meta").fetchone()
        release = str(meta["reactome_release"])
        new_digest, digest_errors = catalog_module._content_digest_from_database(  # noqa: SLF001 - documented L-2 digest contract
            connection, release
        )
        if digest_errors:
            _refuse(
                "ATTACH_DIGEST_FAILED",
                "could not recompute the catalog logical content digest after attach",
                path=target.name,
            )
        connection.execute(
            "UPDATE catalog_meta SET built_digest = ?", (new_digest,)
        )
        connection.execute("COMMIT")
    except sqlite3.Error as exc:
        connection.execute("ROLLBACK")
        target.unlink(missing_ok=True)
        raise EvidenceError(
            [_diagnostic(target.name, "ATTACH_SQLITE_ERROR", f"SQLite attach failed: {exc}")],
            message="the evidence attach failed and the copied catalog was removed",
            exit_code=EXIT_REFUSED,
        ) from None
    finally:
        connection.close()

    try:
        verification = catalog_module.check_catalog(target)
    except sqlite3.Error:
        target.unlink(missing_ok=True)
        _refuse(
            "ATTACH_INTEGRITY_FAILED",
            "the attached catalog cannot be verified (malformed SQLite image)",
            path=target.name,
            exit_code=EXIT_MISMATCH,
        )
    if not verification["ok"]:
        first = verification["errors"][0] if verification["errors"] else {}
        target.unlink(missing_ok=True)
        _refuse(
            str(first.get("code", "ATTACH_INTEGRITY_FAILED")),
            "the attached catalog failed its own integrity verification",
            path=target.name,
        )
    after_sha = sha256_file(target)
    after_digest = str(verification.get("content_digest", ""))
    _counts_connection = sqlite3.connect(f"file:{target.as_posix()}?mode=ro", uri=True)
    try:
        counts_after = _catalog_evidence_counts(_counts_connection)
    finally:
        _counts_connection.close()
    attach_payload: dict[str, Any] = {
        "schema": ATTACH_MANIFEST_SCHEMA,
        "evidence_format": EVIDENCE_FORMAT,
        "schema_version": EVIDENCE_SCHEMA_VERSION,
        "catalog_binding": {
            "schema": CATALOG_EVIDENCE_INDEX_SCHEMA,
            "filename": source_path.name,
            "sha256_before": before_sha,
            "content_digest_before": before_digest,
            "sha256_after": after_sha,
            "content_digest_after": after_digest,
            "evidence_rows_before": existing["evidence"],
        },
        "evidence": {
            "payload_digest": index.payload_digest,
            "sources_digest": index.sources_digest,
            "include_e0": bool(include_e0),
            "accepted_only": not include_e0,
            "counts": dict(inserted),
            "counts_after": counts_after,
            "by_grade": dict(index.counts.get("evidence_by_grade", {})),
        },
        "integrity": {
            "status": "ok",
            "integrity_check": "ok",
            "foreign_key_check": "ok",
            "evidence_table_rows": counts_after["evidence"],
            "evidence_entity_rows": counts_after["evidence_entity"],
            "evidence_pathway_rows": counts_after["evidence_pathway"],
        },
        "synthetic": index.synthetic,
        "no_real_data": index.synthetic,
        "local_only": True,
        "network_used": False,
        "readiness": dict(READINESS),
        "claims": dict(CLAIM_FLAGS),
    }
    manifest_target = (
        Path(attach_manifest)
        if attach_manifest is not None
        else target.with_name(f"{target.name}.attach.json")
    )
    manifest_target.write_bytes(_pretty_json(attach_payload))
    return attach_payload


# ---------------------------------------------------------------------------
# Committed self-authored fixture


def _tsv_bytes(*, header: Sequence[str], rows: Sequence[Sequence[str]]) -> bytes:
    lines = [
        "# SYNTHETIC FIXTURE: self-authored by Cytoweave; CC0-1.0; never use as real data."
    ]
    lines.extend(header)
    lines.extend("\t".join(row) for row in rows)
    return ("\n".join(lines) + "\n").encode("utf-8")


def _fixture_catalog_inputs() -> dict[str, bytes]:
    pathways = [
        ("R-SYN-1001", "Synthetic human pathway root A", "Homo sapiens"),
        ("R-SYN-2001", "Synthetic yeast pathway root B", "Saccharomyces cerevisiae"),
        ("R-SYN-2002", "Synthetic yeast pathway child B1", "Saccharomyces cerevisiae"),
        ("R-SYN-2003", "Synthetic yeast pathway child B2", "Saccharomyces cerevisiae"),
        ("R-SYN-9001", "Synthetic out-of-scope pathway", "Drosophila melanogaster"),
    ]
    relations = [
        ("R-SYN-2001", "R-SYN-2002"),
        ("R-SYN-2001", "R-SYN-2003"),
    ]
    uniprot = [
        ("P0SYN001", "R-SYN-1001", "https://example.invalid/PathwayBrowser/#/R-SYN-1001", "Synthetic human pathway root A", "IEA", "Homo sapiens"),
        ("P0SYN003", "R-SYN-2001", "https://example.invalid/PathwayBrowser/#/R-SYN-2001", "Synthetic yeast pathway root B", "IEA", "Saccharomyces cerevisiae"),
        ("P0SYN003", "R-SYN-2002", "https://example.invalid/PathwayBrowser/#/R-SYN-2002", "Synthetic yeast pathway child B1", "TAS", "Saccharomyces cerevisiae"),
        ("P0SYN004", "R-SYN-2003", "https://example.invalid/PathwayBrowser/#/R-SYN-2003", "Synthetic yeast pathway child B2", "TAS", "Saccharomyces cerevisiae"),
        ("P0SYN005", "R-SYN-2002", "https://example.invalid/PathwayBrowser/#/R-SYN-2002", "Synthetic yeast pathway child B1", "IEA", "Saccharomyces cerevisiae"),
        ("P0SYN006", "R-SYN-2003", "https://example.invalid/PathwayBrowser/#/R-SYN-2003", "Synthetic yeast pathway child B2", "IEA", "Saccharomyces cerevisiae"),
    ]
    ncbi = [
        ("10001", "R-SYN-1001", "https://example.invalid/PathwayBrowser/#/R-SYN-1001", "Synthetic human pathway root A", "IEA", "Homo sapiens"),
        ("10002", "R-SYN-2002", "https://example.invalid/PathwayBrowser/#/R-SYN-2002", "Synthetic yeast pathway child B1", "TAS", "Saccharomyces cerevisiae"),
        ("10003", "R-SYN-2003", "https://example.invalid/PathwayBrowser/#/R-SYN-2003", "Synthetic yeast pathway child B2", "TAS", "Saccharomyces cerevisiae"),
    ]
    return {
        "ReactomePathways.txt": _tsv_bytes(
            header=("# columns: stable_id<TAB>name<TAB>species",), rows=pathways
        ),
        "ReactomePathwaysRelation.txt": _tsv_bytes(
            header=("# columns: parent_stable_id<TAB>child_stable_id",), rows=relations
        ),
        "UniProt2Reactome_All_Levels.txt": _tsv_bytes(
            header=(
                "# columns: uniprot_id<TAB>pathway_stable_id<TAB>url<TAB>pathway_name<TAB>evidence_code<TAB>species",
            ),
            rows=uniprot,
        ),
        "NCBI2Reactome_All_Levels.txt": _tsv_bytes(
            header=(
                "# columns: ncbi_gene_id<TAB>pathway_stable_id<TAB>url<TAB>pathway_name<TAB>evidence_code<TAB>species",
            ),
            rows=ncbi,
        ),
    }


def _fixture_phenotype_rows() -> list[tuple[str, ...]]:
    ref = "SGD_REF:S000900001|PMID:99990001"
    return [
        # mapped E2 (UniProt entity, leaf pathway R-SYN-2002)
        ("SYN0001C", "ORF", "SYNTFC3", "S000900001", ref, "classical genetics", "null", "syn0001c-Δ", "S288C",
         "respiratory growth: absent", "", "synthetic minimal medium", "synthetic detail", ""),
        # mapped E2 through an NCBI xref
        ("SYN0002W", "ORF", "SYNVPS8", "S000900002", "SGD_REF:S000900002|PMID:99990002", "classical genetics", "null",
         "syn0002w-Δ", "S288C", "competitive fitness: decreased", "", "", "", ""),
        # mapped E2 through two namespaces at once (multi-namespace mapping is
        # preserved, never forced to one entity)
        ("SYN0003W", "ORF", "SYNEFB1", "S000900003", "SGD_REF:S000900003|PMID:99990003",
         "homozygous diploid, competitive growth", "null", "syn0003w-Δ", "W303",
         "resistance to chemicals: decreased", "synthetic compound X (1mM)", "synthetic rich medium", "", "ReporterX"),
        # conflict pair: same gene/observable/chemical/condition/strain/mutant
        ("SYN0001C", "ORF", "SYNTFC3", "S000900001", "SGD_REF:S000900005|PMID:99990005", "classical genetics", "null",
         "syn0001c-Δ", "S288C", "resistance to chemicals: decreased", "synthetic compound Y (2mM)",
         "synthetic minimal medium", "", ""),
        ("SYN0001C", "ORF", "SYNTFC3", "S000900001", "SGD_REF:S000900006|PMID:99990006", "classical genetics", "null",
         "syn0001c-Δ", "S288C", "resistance to chemicals: increased", "synthetic compound Y (2mM)",
         "synthetic minimal medium", "", ""),
        # ambiguous stable mapping: two UniProt identifiers for one gene
        ("SYN0004W", "ORF", "", "S000900004", "SGD_REF:S000900004|PMID:99990004", "classical genetics", "null",
         "syn0004w-Δ", "S288C", "viable", "", "", "", ""),
        # unmapped gene
        ("SYN0005C", "ORF", "SYNSSA1", "S000900006", "SGD_REF:S000900007|PMID:99990007", "classical genetics", "null",
         "syn0005c-Δ", "S288C", "respiratory growth: absent", "", "", "", ""),
        # gene mapped only to human entity -> taxon mismatch
        ("SYN0006W", "ORF", "", "S000900005", "SGD_REF:S000900008|PMID:99990008", "classical genetics", "null",
         "syn0006w-Δ", "S288C", "respiratory growth: absent", "", "", "", ""),
        # gene map names no catalog entity
        ("SYN0007W", "ORF", "", "S000900007", "SGD_REF:S000900009|PMID:99990009", "classical genetics", "null",
         "syn0007w-Δ", "S288C", "viable", "", "", "", ""),
        # citation token missing
        ("SYN0008W", "ORF", "", "S000900008", "synthetic reference without accession", "classical genetics", "null",
         "syn0008w-Δ", "S288C", "viable", "", "", "", ""),
        # non-standard strain background
        ("SYN0009W", "ORF", "", "S000900009", "SGD_REF:S000900010|PMID:99990010", "classical genetics", "null",
         "syn0009w-Δ", "SYNTH-STRAIN-9", "viable", "", "", "", ""),
        # unspecified mutant without allele description
        ("SYN0010C", "ORF", "", "S000900010", "SGD_REF:S000900011|PMID:99990011", "classical genetics",
         "unspecified", "", "S288C", "viable", "", "", "", ""),
        # unexplained phenotype term
        ("SYN0011W", "ORF", "", "S000900011", "SGD_REF:S000900012|PMID:99990012", "classical genetics", "null",
         "syn0011w-Δ", "S288C", "synthetic unparsed phenotype", "", "", "", ""),
        # mapped E2 with no chemical/condition recorded (non-fatal missing item)
        ("SYN0012C", "ORF", "", "S000900012", "SGD_REF:S000900013|PMID:99990013", "phenotype assays", "null",
         "syn0012c-Δ", "S288C", "viable", "", "", "", ""),
        # unknown feature type is a non-fatal missing item (identity is stable)
        ("SYN0013W", "synthetic feature type", "", "S000900013", "SGD_REF:S000900014|PMID:99990014",
         "classical genetics", "null", "syn0013w-Δ", "S288C", "viable", "", "", "", ""),
        # unknown mutant type cannot be interpreted: E0
        ("SYN0014C", "ORF", "", "S000900014", "SGD_REF:S000900017|PMID:99990017", "classical genetics",
         "synthetic mutant type", "syn0014c-ALT", "S288C", "viable", "", "", "", ""),
        # SGD_REF without PMID: citation present, pmid recorded missing
        ("SYN0002W", "ORF", "SYNVPS8", "S000900002", "SGD_REF:S000900015", "classical genetics", "null",
         "syn0002w-Δ", "S288C", "competitive fitness: decreased", "", "", "", ""),
        # duplicate of the first row: collapsed and never double-counted
        ("SYN0001C", "ORF", "SYNTFC3", "S000900001", ref, "classical genetics", "null", "syn0001c-Δ", "S288C",
         "respiratory growth: absent", "", "synthetic minimal medium", "synthetic detail", ""),
        # qualifier-free reviewed direction
        ("SYN0001C", "ORF", "SYNTFC3", "S000900001", "SGD_REF:S000900016|PMID:99990016",
         "homozygous diploid", "null", "syn0001c-Δ", "S288C", "haploinsufficient", "", "", "", ""),
    ]


def _fixture_go_slim_rows() -> list[tuple[str, ...]]:
    return [
        ("SYN0001C", "SYNTFC3", "S000900001", "P", "biological process", "GO:0008150", "ORF|Verified"),
        ("SYN0001C", "SYNTFC3", "S000900001", "F", "molecular function", "GO:0003674", "ORF|Verified"),
        ("SYN0002W", "SYNVPS8", "S000900002", "C", "cytoplasm", "GO:0005737", "ORF|Verified"),
        ("SYN0003W", "SYNEFB1", "S000900003", "P", "biosynthetic process", "GO:0009058", "ORF|Verified"),
        ("SYN0001C", "SYNTFC3", "S000900001", "P", "biological process", "GO:0008150", "ORF|Verified"),
        ("SYN0004W", "", "S000900004", "P", "biological process", "GO:0008150", "ORF|Dubious"),
        ("SYN0005C", "SYNSSA1", "S000900006", "P", "biological process", "GO:0008150", "ORF|Verified"),
        ("CPX-1015", "synthetic complex", "S000917642", "C", "organelle", "GO:0043226", "protein complex"),
        ("SYN0012C", "", "S000900012", "C", "nucleus", "GO:0005634", "ORF|Verified"),
    ]


def _fixture_gene_map_rows() -> list[tuple[str, ...]]:
    return [
        ("UniProt", "P0SYN003", "S000900001", "SYN0001C"),
        ("NCBI", "10002", "S000900002", "SYN0002W"),
        ("UniProt", "P0SYN004", "S000900003", "SYN0003W"),
        ("NCBI", "10003", "S000900003", "SYN0003W"),
        ("UniProt", "P0SYN005", "S000900004", "SYN0004W"),
        ("UniProt", "P0SYN006", "S000900004", "SYN0004W"),
        ("UniProt", "P0SYN001", "S000900005", "SYN0006W"),
        ("UniProt", "P0SYN777", "S000900007", "SYN0007W"),
        ("UniProt", "P0SYN003", "S000900012", "SYN0012C"),
        ("UniProt", "P0SYN003", "S000900013", "SYN0013W"),
        ("UniProt", "P0SYN003", "S000900014", "SYN0014C"),
    ]


_README = """# Stage L-4 synthetic SGD evidence fixture

This directory is a **self-authored, synthetic** Stage L-4 fixture (CC0 1.0).
It contains **no real SGD rows, no real citations and no real UniProt/NCBI
accessions**: every SGDID, PMID, strain, chemical, GO term and accession below
is fabricated on purpose and must never be used as real data.

Contents:

* `phenotype_sample.tsv` -- 14-column synthetic `phenotype_data.tab`-shaped
  rows (mapped E2 observations, a same-condition conflict pair, E0 downgrades
  for ambiguous/unmapped/taxon-mismatched genes, a non-standard strain, an
  unspecified mutant, an unexplained phenotype term, an SGD_REF without PMID
  and a duplicated row).
* `go_slim_sample.tsv` -- 7-column synthetic `go_slim_mapping.tab`-shaped rows
  (annotation-level E1 evidence plus unmapped/dedup/not-admitted rows).
* `gene_map_sample.tsv` -- the explicit stable-identifier
  `SGDID -> (db, xref id)` bridge; no display name is ever used for mapping.
* `source_lock.json` -- a synthetic Stage L-1 `source_lock/v1` binding the
  phenotype and GO-Slim fixture bytes by byte length, SHA-256 and CC0 licence.
* `supplemental_sources.json` -- the binding for the local gene-map input.
* `catalog/` -- tiny synthetic Reactome-shaped mapping inputs used to build the
  fixture catalog.
* `catalog.sqlite` / `catalog.manifest.json` -- the tiny verified Stage L-2
  catalog (no events, no real Reactome identifier).
* `manifest.json` -- this fixture manifest pinning every file by byte length and
  SHA-256 plus the expected evidence payload digest and counts.

Everything is generated by `cytoweave.stage_l_evidence.write_fixture()` and
checked offline by `python3 -m cytoweave.stage_l_evidence --check --offline
--fixture`.  Real SGD tables stay outside the repository (`local_only`); the
module only accepts them when an L-1 lock pins their bytes, SHA-256 and licence.
"""


def _fixture_source_lock(phenotype_bytes: bytes, go_bytes: bytes) -> dict[str, Any]:
    def source(source_id: str, name: str, raw: bytes, role: str, row_count: int) -> dict[str, Any]:
        return {
            "source_id": source_id,
            "layer": "sgd",
            "kind": "data_file",
            "name": name,
            "url": f"fixture://stage_l_evidence/{name}",
            "actual_url": f"fixture://stage_l_evidence/{name}",
            "alternate_urls": [],
            "bytes": len(raw),
            "sha256": sha256_bytes(raw),
            "etag": None,
            "last_modified": None,
            "release": FIXTURE_RELEASE,
            "license": dict(FIXTURE_LICENSE),
            "row_count": row_count,
            "row_count_semantics": "self-authored synthetic fixture rows; no real data",
            "parser_version": (
                PHENOTYPE_PARSER_VERSION if role == "phenotype_observation" else GO_SLIM_PARSER_VERSION
            ),
            "availability": {
                "status": "synthetic",
                "method": "SYNTHETIC",
                "checked_at": FIXTURE_CREATED_AT,
                "http_status": None,
                "note": "self-authored synthetic fixture; no network probe and no real source bytes",
            },
            "fixture_file": name,
            "optional": role != "phenotype_observation",
            "local_only": False,
            "notes": "Fabricated rows; never cite as SGD evidence outside fixture tests.",
        }

    return {
        "schema": L1_LOCK_SCHEMA,
        "schema_version": 1,
        "lock_id": "stage_l_evidence_synthetic_v1",
        "lock_kind": "synthetic_fixture",
        "design_authority": DESIGN_AUTHORITY,
        "retrieved_at": FIXTURE_CREATED_AT,
        "species_taxa": [ALLOWED_TAXON],
        "template_sha256": None,
        "policy": {
            "full_data_local_only": True,
            "network_default": False,
            "no_fabricated_bytes": True,
            "no_fabricated_licenses": True,
            "offline_check_deterministic": True,
            "repository_payload": ["source_lock_template", "synthetic_fixture", "builder"],
            "unknown_license_forces_local_only": True,
        },
        "sources": [
            source(
                PHENOTYPE_SOURCE_ID,
                FIXTURE_PHENOTYPE_NAME,
                phenotype_bytes,
                "phenotype_observation",
                len(_fixture_phenotype_rows()),
            ),
            source(
                GO_SLIM_SOURCE_ID,
                FIXTURE_GO_SLIM_NAME,
                go_bytes,
                "go_slim_annotation",
                len(_fixture_go_slim_rows()),
            ),
        ],
    }


def _fixture_supplemental_sources(gene_map_bytes: bytes) -> dict[str, Any]:
    return {
        "schema": SUPPLEMENTAL_SOURCES_SCHEMA,
        "schema_version": 1,
        "created_at": FIXTURE_CREATED_AT,
        "synthetic": True,
        "no_real_data": True,
        "network_used": False,
        "sources": [
            {
                "source_id": GENE_MAP_SOURCE_ID,
                "role": "gene_map",
                "path": FIXTURE_GENE_MAP_NAME,
                "url": f"fixture://stage_l_evidence/{FIXTURE_GENE_MAP_NAME}",
                "actual_url": f"fixture://stage_l_evidence/{FIXTURE_GENE_MAP_NAME}",
                "bytes": len(gene_map_bytes),
                "sha256": sha256_bytes(gene_map_bytes),
                "release": FIXTURE_RELEASE,
                "last_modified": None,
                "license": dict(FIXTURE_LICENSE),
                "parser_version": GENE_MAP_PARSER_VERSION,
                "row_count": len(_fixture_gene_map_rows()),
                "row_count_semantics": "self-authored synthetic stable-identifier mapping rows",
                "local_only": False,
                "notes": "Synthetic SGDID -> UniProt/NCBI bridge used only by the fixture.",
            }
        ],
    }


def _fixture_evidence_inputs() -> dict[str, bytes]:
    phenotype_bytes = _tsv_bytes(
        header=(
            "# columns: feature_name<TAB>feature_type<TAB>standard_name<TAB>sgd_id<TAB>reference<TAB>"
            "experiment_type<TAB>mutant_type<TAB>mutant_description<TAB>strain_background<TAB>phenotype<TAB>"
            "chemical<TAB>condition<TAB>details<TAB>reporter",
        ),
        rows=_fixture_phenotype_rows(),
    )
    go_bytes = _tsv_bytes(
        header=(
            "# columns: feature_name<TAB>standard_name<TAB>sgd_id<TAB>aspect<TAB>go_slim_term<TAB>go_id<TAB>feature_type",
        ),
        rows=_fixture_go_slim_rows(),
    )
    gene_map_bytes = _tsv_bytes(
        header=("# columns: db<TAB>xref_id<TAB>sgd_id<TAB>systematic_name",),
        rows=_fixture_gene_map_rows(),
    )
    return {
        FIXTURE_PHENOTYPE_NAME: phenotype_bytes,
        FIXTURE_GO_SLIM_NAME: go_bytes,
        FIXTURE_GENE_MAP_NAME: gene_map_bytes,
        FIXTURE_LOCK_NAME: _pretty_json(_fixture_source_lock(phenotype_bytes, go_bytes)),
        FIXTURE_SUPPLEMENTAL_NAME: _pretty_json(_fixture_supplemental_sources(gene_map_bytes)),
        FIXTURE_README_NAME: _README.encode("utf-8"),
    }


def write_fixture(directory: str | Path | None = None, *, force: bool = False) -> dict[str, str]:
    """Write the whole self-authored Stage L-4 fixture deterministically.

    Returns a ``relative path -> sha256`` mapping for every managed file except
    ``manifest.json`` (which pins the others).
    """

    target = Path(directory) if directory is not None else DEFAULT_FIXTURE_DIR
    target.mkdir(parents=True, exist_ok=True)
    managed = _fixture_evidence_inputs()
    catalog_dir = target / FIXTURE_CATALOG_DIR
    managed_catalog = {
        f"{FIXTURE_CATALOG_DIR}/{name}": payload
        for name, payload in _fixture_catalog_inputs().items()
    }
    known = set(managed) | set(managed_catalog) | {
        FIXTURE_MANIFEST_NAME,
        f"{FIXTURE_CATALOG_DIR}/{FIXTURE_DATABASE_NAME}",
        f"{FIXTURE_CATALOG_DIR}/{FIXTURE_CATALOG_MANIFEST_NAME}",
    }
    for item in sorted(target.rglob("*")):
        if item.is_file() and item.relative_to(target).as_posix() not in known and not force:
            _refuse(
                "FIXTURE_DIRECTORY_NOT_EMPTY",
                "fixture directory contains files this fixture does not own",
                path=item.relative_to(target).as_posix(),
            )
    for name, payload in sorted(managed.items()):
        (target / name).write_bytes(payload)
    catalog_dir.mkdir(parents=True, exist_ok=True)
    for name, payload in sorted(_fixture_catalog_inputs().items()):
        (catalog_dir / name).write_bytes(payload)
    catalog_module.build_catalog(
        catalog_dir,
        catalog_dir / FIXTURE_DATABASE_NAME,
        manifest_path=catalog_dir / FIXTURE_CATALOG_MANIFEST_NAME,
        build_timestamp_utc=catalog_module.FIXTURE_BUILD_TIMESTAMP,
        fixture_mode=True,
        overwrite=True,
    )
    index = build_evidence(
        target / FIXTURE_PHENOTYPE_NAME,
        source_lock=target / FIXTURE_LOCK_NAME,
        catalog=catalog_dir / FIXTURE_DATABASE_NAME,
        catalog_manifest=catalog_dir / FIXTURE_CATALOG_MANIFEST_NAME,
        go_slim=target / FIXTURE_GO_SLIM_NAME,
        gene_map=target / FIXTURE_GENE_MAP_NAME,
        supplemental_sources=target / FIXTURE_SUPPLEMENTAL_NAME,
        synthetic=True,
    )
    report = index.report()
    files: list[dict[str, Any]] = []
    for path in sorted(target.rglob("*")):
        if not path.is_file() or path.name == FIXTURE_MANIFEST_NAME:
            continue
        relative = path.relative_to(target).as_posix()
        if relative not in known:
            continue
        payload = path.read_bytes()
        files.append(
            {
                "path": relative,
                "role": _fixture_role(relative),
                "bytes": len(payload),
                "sha256": sha256_bytes(payload),
            }
        )
    expected_counts = {
        key: report["counts"][key]
        for key in (
            "evidence_total",
            "evidence_by_grade",
            "evidence_by_source",
            "evidence_accepted",
            "evidence_rejected",
            "evidence_entity_links",
            "evidence_pathway_links",
            "evidence_pathway_by_status",
            "conflict_groups",
            "conflicted_evidence",
            "citations_total",
            "citations_distinct",
            "pmids_total",
            "pmids_distinct",
            "missing_total",
            "go_slim_not_admitted",
        )
    }
    fixture_manifest = {
        "schema": EVIDENCE_FIXTURE_SCHEMA,
        "fixture_id": FIXTURE_ID,
        "fixture_version": FIXTURE_VERSION,
        "created_at": FIXTURE_CREATED_AT,
        "license": dict(FIXTURE_LICENSE),
        "synthetic": True,
        "no_real_data": True,
        "network_used": False,
        "evidence_format": EVIDENCE_FORMAT,
        "evidence_schema_version": EVIDENCE_SCHEMA_VERSION,
        "species_taxon": ALLOWED_TAXON,
        "generator": "cytoweave.stage_l_evidence.write_fixture",
        "expected": {
            "evidence_payload_digest": index.payload_digest,
            "sources_digest": index.sources_digest,
            "catalog_content_digest": report["catalog"]["content_digest"],
            "counts": expected_counts,
            "missing_by_reason": report["missing"]["by_reason"],
            "conflict_groups": report["conflicts"]["groups"],
        },
        "files": files,
    }
    (target / FIXTURE_MANIFEST_NAME).write_bytes(_pretty_json(fixture_manifest))
    return {record["path"]: record["sha256"] for record in files}


def _fixture_role(relative: str) -> str:
    if relative == FIXTURE_README_NAME:
        return "documentation"
    if relative == FIXTURE_PHENOTYPE_NAME:
        return "synthetic_phenotype_table"
    if relative == FIXTURE_GO_SLIM_NAME:
        return "synthetic_go_slim_table"
    if relative == FIXTURE_GENE_MAP_NAME:
        return "synthetic_gene_map"
    if relative == FIXTURE_LOCK_NAME:
        return "synthetic_source_lock"
    if relative == FIXTURE_SUPPLEMENTAL_NAME:
        return "synthetic_supplemental_sources"
    if relative.endswith(f"/{FIXTURE_DATABASE_NAME}"):
        return "catalog_database"
    if relative.endswith(f"/{FIXTURE_CATALOG_MANIFEST_NAME}"):
        return "catalog_manifest"
    return "catalog_synthetic_input"


def _fixture_check_row(check: str, code: str, message: str) -> dict[str, str]:
    return {"check": check, "code": code, "message": message}


def _verify_fixture_manifest(
    directory: Path,
) -> tuple[dict[str, Any] | None, list[dict[str, str]]]:
    path = directory / FIXTURE_MANIFEST_NAME
    errors: list[dict[str, str]] = []
    if path.is_symlink() or not path.is_file():
        errors.append(_fixture_check_row("fixture", "FIXTURE_MANIFEST_MISSING", "fixture manifest is missing"))
        return None, errors
    try:
        payload = json.loads(path.read_bytes().decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        errors.append(
            _fixture_check_row("fixture", "FIXTURE_MANIFEST_INVALID", "fixture manifest is not valid UTF-8 JSON")
        )
        return None, errors
    if not isinstance(payload, dict):
        errors.append(
            _fixture_check_row("fixture", "FIXTURE_MANIFEST_INVALID", "fixture manifest is not a JSON object")
        )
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
        "evidence_format",
        "evidence_schema_version",
        "species_taxon",
        "generator",
        "expected",
        "files",
    }
    if set(payload) != expected_keys:
        errors.append(
            _fixture_check_row("fixture", "FIXTURE_MANIFEST_KEYS", "fixture manifest keys differ from schema")
        )
    if payload.get("schema") != EVIDENCE_FIXTURE_SCHEMA:
        errors.append(
            _fixture_check_row("fixture", "FIXTURE_MANIFEST_SCHEMA", "fixture manifest schema tag differs")
        )
    if payload.get("synthetic") is not True or payload.get("no_real_data") is not True:
        errors.append(
            _fixture_check_row("fixture", "FIXTURE_NOT_SYNTHETIC", "fixture must be synthetic with no real data")
        )
    if payload.get("network_used") is not False:
        errors.append(
            _fixture_check_row("fixture", "FIXTURE_NETWORK_CLAIM", "fixture manifest must declare no network use")
        )
    if payload.get("evidence_format") != EVIDENCE_FORMAT:
        errors.append(_fixture_check_row("fixture", "FIXTURE_FORMAT", "fixture evidence format differs"))
    if payload.get("evidence_schema_version") != EVIDENCE_SCHEMA_VERSION:
        errors.append(
            _fixture_check_row("fixture", "FIXTURE_SCHEMA_VERSION", "fixture evidence schema version differs")
        )
    if payload.get("species_taxon") != ALLOWED_TAXON:
        errors.append(_fixture_check_row("fixture", "FIXTURE_TAXON", "fixture species taxon differs"))
    files = payload.get("files")
    if not isinstance(files, list) or not files:
        errors.append(_fixture_check_row("fixture", "FIXTURE_FILES_MISSING", "fixture manifest has no file records"))
        return None, errors
    declared: dict[str, Mapping[str, Any]] = {}
    for record in files:
        if not isinstance(record, Mapping) or set(record) != {"path", "role", "bytes", "sha256"}:
            errors.append(_fixture_check_row("fixture", "FIXTURE_FILE_RECORD", "fixture file record is malformed"))
            continue
        declared[str(record["path"])] = record
    actual_names = {
        item.relative_to(directory).as_posix()
        for item in directory.rglob("*")
        if item.is_file() and item.name != FIXTURE_MANIFEST_NAME
    }
    for missing in sorted(set(declared) - actual_names):
        errors.append(
            _fixture_check_row("fixture", "FIXTURE_FILE_MISSING", f"declared fixture file is missing: {missing}")
        )
    for extra in sorted(actual_names - set(declared)):
        errors.append(
            _fixture_check_row("fixture", "FIXTURE_FILE_UNDECLARED", f"undeclared file in fixture directory: {extra}")
        )
    for name in sorted(set(declared) & actual_names):
        record = declared[name]
        payload_bytes = (directory / name).read_bytes()
        if len(payload_bytes) != record["bytes"]:
            errors.append(_fixture_check_row("fixture", "FIXTURE_BYTES_MISMATCH", f"byte length differs for {name}"))
        if sha256_bytes(payload_bytes) != record["sha256"]:
            errors.append(_fixture_check_row("fixture", "FIXTURE_SHA256_MISMATCH", f"SHA-256 differs for {name}"))
    expected = payload.get("expected")
    if not isinstance(expected, Mapping):
        errors.append(_fixture_check_row("fixture", "FIXTURE_EXPECTED_MISSING", "fixture manifest has no expected record"))
    return payload, errors


def _fixture_paths(directory: Path) -> tuple[Path, Path, Path, Path, Path, Path]:
    catalog_dir = directory / FIXTURE_CATALOG_DIR
    return (
        directory / FIXTURE_PHENOTYPE_NAME,
        directory / FIXTURE_LOCK_NAME,
        catalog_dir / FIXTURE_DATABASE_NAME,
        catalog_dir / FIXTURE_CATALOG_MANIFEST_NAME,
        directory / FIXTURE_GO_SLIM_NAME,
        directory / FIXTURE_GENE_MAP_NAME,
    )


def _fixture_index(directory: Path) -> EvidenceIndex:
    phenotype, lock, catalog, catalog_manifest, go_slim, gene_map = _fixture_paths(directory)
    return build_evidence(
        phenotype,
        source_lock=lock,
        catalog=catalog,
        catalog_manifest=catalog_manifest,
        go_slim=go_slim,
        gene_map=gene_map,
        supplemental_sources=directory / FIXTURE_SUPPLEMENTAL_NAME,
        synthetic=True,
    )


def _fixture_report_is_path_free(report: Mapping[str, Any]) -> list[str]:
    text = json.dumps(report, ensure_ascii=False)
    return [marker for marker in FORBIDDEN_REPORT_MARKERS if marker in text]


def _fixture_counts(report: Mapping[str, Any]) -> dict[str, Any]:
    counts = report["counts"]
    return {
        key: counts[key]
        for key in (
            "evidence_total",
            "evidence_by_grade",
            "evidence_by_source",
            "evidence_accepted",
            "evidence_rejected",
            "evidence_entity_links",
            "evidence_pathway_links",
            "evidence_pathway_by_status",
            "conflict_groups",
            "conflicted_evidence",
            "citations_total",
            "citations_distinct",
            "pmids_total",
            "pmids_distinct",
            "missing_total",
            "go_slim_not_admitted",
        )
    }


def check_fixture(directory: str | Path | None = None) -> dict[str, Any]:
    """Offline deterministic check of the committed Stage L-4 fixture."""

    target = Path(directory) if directory is not None else DEFAULT_FIXTURE_DIR
    errors: list[dict[str, str]] = []
    report: dict[str, Any] = {
        "schema": EVIDENCE_FIXTURE_CHECK_SCHEMA,
        "ok": False,
        "fixture_id": FIXTURE_ID,
        "fixture_version": FIXTURE_VERSION,
        "network_used": False,
        "files_verified": 0,
        "rebuild_deterministic": False,
        "catalog_ok": False,
        "evidence_deterministic": False,
        "evidence_payload_digest": None,
        "counts": {},
        "errors": errors,
    }
    fixture_manifest, manifest_errors = _verify_fixture_manifest(target)
    errors.extend(manifest_errors)
    if fixture_manifest is None:
        return report
    report["files_verified"] = len(fixture_manifest["files"])
    phenotype, lock, catalog, catalog_manifest, go_slim, gene_map = _fixture_paths(target)
    try:
        catalog_report = catalog_module.check_catalog(catalog, catalog_manifest)
    except sqlite3.Error:
        catalog_report = {"ok": False, "errors": [{"code": "CATALOG_UNREADABLE"}]}
    report["catalog_ok"] = bool(catalog_report["ok"])
    if not catalog_report["ok"]:
        first = catalog_report["errors"][0] if catalog_report["errors"] else {}
        errors.append(
            _fixture_check_row(
                "catalog",
                "FIXTURE_CATALOG_INVALID",
                f"fixture catalog failed integrity: {first.get('code', 'unknown')}",
            )
        )
    try:
        index = _fixture_index(target)
    except EvidenceError as exc:  # tampered fixture: report, never crash
        errors.append(
            _fixture_check_row(
                "evidence",
                "FIXTURE_EVIDENCE_BUILD_FAILED",
                f"fixture evidence build failed: {exc.codes()[0] if exc.codes() else 'unknown'}",
            )
        )
        report["ok"] = False
        return report
    evidence_report = index.report()
    report["evidence_payload_digest"] = index.payload_digest
    report["counts"] = _fixture_counts(evidence_report)
    expected = fixture_manifest["expected"]
    if expected.get("evidence_payload_digest") != index.payload_digest:
        errors.append(
            _fixture_check_row(
                "evidence",
                "FIXTURE_EVIDENCE_DIGEST_MISMATCH",
                "rebuilt evidence payload digest differs from the fixture manifest",
            )
        )
    if expected.get("sources_digest") != index.sources_digest:
        errors.append(
            _fixture_check_row("evidence", "FIXTURE_SOURCES_DIGEST_MISMATCH", "rebuilt sources digest differs")
        )
    if expected.get("catalog_content_digest") != evidence_report["catalog"]["content_digest"]:
        errors.append(
            _fixture_check_row("evidence", "FIXTURE_CATALOG_DIGEST_MISMATCH", "catalog content digest differs")
        )
    if expected.get("counts") != report["counts"]:
        errors.append(
            _fixture_check_row("evidence", "FIXTURE_COUNTS_MISMATCH", "rebuilt evidence counts differ")
        )
    if expected.get("missing_by_reason") != evidence_report["missing"]["by_reason"]:
        errors.append(
            _fixture_check_row("evidence", "FIXTURE_MISSING_MISMATCH", "rebuilt missing reasons differ")
        )
    if expected.get("conflict_groups") != evidence_report["conflicts"]["groups"]:
        errors.append(
            _fixture_check_row("evidence", "FIXTURE_CONFLICT_MISMATCH", "rebuilt conflict groups differ")
        )
    for marker in _fixture_report_is_path_free(evidence_report):
        errors.append(
            _fixture_check_row(
                "evidence",
                "FIXTURE_REPORT_PATH_LEAK",
                f"evidence report contains a host path marker: {marker}",
            )
        )
    if evidence_report["counts"]["evidence_by_grade"].get("E2", 0) <= 0:
        errors.append(
            _fixture_check_row("evidence", "FIXTURE_NO_E2", "fixture must exercise at least one E2 record")
        )
    if evidence_report["counts"]["evidence_by_grade"].get("E1", 0) <= 0:
        errors.append(
            _fixture_check_row("evidence", "FIXTURE_NO_E1", "fixture must exercise at least one E1 record")
        )
    if evidence_report["counts"]["conflict_groups"] <= 0:
        errors.append(
            _fixture_check_row("evidence", "FIXTURE_NO_CONFLICT", "fixture must exercise a conflict group")
        )
    with tempfile.TemporaryDirectory(prefix="stage_l_evidence_rebuild_") as temporary:
        rebuilt = Path(temporary)
        try:
            rebuilt_hashes = write_fixture(rebuilt)
        except EvidenceError as exc:
            errors.append(
                _fixture_check_row(
                    "rebuild",
                    "FIXTURE_REBUILD_FAILED",
                    f"fixture rebuild failed: {exc.codes()[0] if exc.codes() else 'unknown'}",
                )
            )
            rebuilt_hashes = {}
        if rebuilt_hashes:
            for name, digest in sorted(rebuilt_hashes.items()):
                committed = target / name
                rebuilt_path = rebuilt / name
                if not rebuilt_path.is_file():
                    errors.append(
                        _fixture_check_row("rebuild", "FIXTURE_REBUILD_MISSING", f"rebuilt file is missing: {name}")
                    )
                    continue
                if sha256_file(rebuilt_path) != digest:
                    errors.append(
                        _fixture_check_row("rebuild", "FIXTURE_REBUILD_DRIFT", f"rebuilt file drifted: {name}")
                    )
                if committed.is_file() and committed.read_bytes() != rebuilt_path.read_bytes():
                    errors.append(
                        _fixture_check_row(
                            "rebuild", "FIXTURE_REBUILD_NONDETERMINISTIC", f"rebuilt bytes differ: {name}"
                        )
                    )
            report["rebuild_deterministic"] = True
    try:
        second = _fixture_index(target)
    except EvidenceError:
        report["evidence_deterministic"] = False
        errors.append(
            _fixture_check_row("evidence", "FIXTURE_NONDETERMINISTIC", "second fixture build failed")
        )
        second = None
    if second is not None:
        report["evidence_deterministic"] = second.payload_digest == index.payload_digest
    if not report["evidence_deterministic"]:
        errors.append(
            _fixture_check_row("evidence", "FIXTURE_NONDETERMINISTIC", "two fixture builds produced different digests")
        )
    report["ok"] = not errors
    return report


# ---------------------------------------------------------------------------
# CLI


def _emit(payload: Any) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n")


def _cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m cytoweave.stage_l_evidence",
        description=(
            "Stage L-4 deterministic SGD evidence index builder and offline verifier. "
            "No network access is ever performed."
        ),
    )
    parser.add_argument("--check", action="store_true", help="verify the committed synthetic fixture")
    parser.add_argument("--build", action="store_true", help="build a local-only evidence index")
    parser.add_argument("--offline", action="store_true", help="required: this tool is always offline")
    parser.add_argument("--fixture", action="store_true", help="check the committed synthetic fixture")
    parser.add_argument("--fixture-dir", default=None, help="fixture directory override")
    parser.add_argument("--phenotype", default=None, help="local SGD phenotype_data.tab path")
    parser.add_argument("--go-slim", default=None, help="optional local SGD go_slim_mapping.tab path")
    parser.add_argument("--gene-map", default=None, help="optional local SGDID -> xref gene map path")
    parser.add_argument("--lock", default=None, help="L-1 source-lock JSON path")
    parser.add_argument("--catalog", default=None, help="verified Stage L-2 catalog SQLite path")
    parser.add_argument("--catalog-manifest", default=None, help="optional catalog manifest path")
    parser.add_argument("--supplemental-sources", default=None, help="supplemental source binding JSON path")
    parser.add_argument("--output", default=None, help="output directory outside the repository")
    parser.add_argument("--report", default=None, help="explicit report JSON path outside the repository")
    parser.add_argument("--attach", action="store_true", help="also attach evidence to a catalog copy")
    parser.add_argument("--attach-output", default=None, help="attached catalog SQLite path")
    parser.add_argument("--attach-manifest", default=None, help="attach manifest JSON path")
    parser.add_argument("--include-e0", action="store_true", help="insert E0 downgrades as well (default: no)")
    parser.add_argument("--replace-evidence", action="store_true", help="allow replacing existing catalog evidence")
    parser.add_argument("--fixture-mode", action="store_true", help="fixture mode: permit repository output paths")
    parser.add_argument("--overwrite", action="store_true", help="replace existing output files")
    return parser


def _normalise_argv(argv: Sequence[str]) -> list[str]:
    values = list(argv)
    if not values:
        return values
    # Accepted flat spellings: ``--check --offline --fixture`` and ``--build ...``.
    if "--check" in values:
        values = [value for value in values if value != "--check"]
        return ["--check", *values]
    return values


def main(argv: Sequence[str] | None = None) -> int:
    parser = _cli_parser()
    raw = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(_normalise_argv(raw))
    try:
        if not args.offline:
            _refuse(
                "OFFLINE_REQUIRED",
                "this tool never uses the network; pass --offline explicitly",
            )
        if args.check:
            if not args.fixture:
                _refuse("CHECK_TARGET_MISSING", "--check requires --fixture in this Stage L-4 tool")
            report = check_fixture(args.fixture_dir)
            _emit(report)
            return EXIT_OK if report["ok"] else EXIT_MISMATCH
        if not args.build:
            _refuse("COMMAND_REQUIRED", "pass --check --fixture or --build")
        if not args.phenotype or not args.lock:
            _refuse("BUILD_INPUT_MISSING", "--build requires --phenotype and --lock")
        output_dir = Path(args.output) if args.output else None
        if output_dir is not None and not args.fixture_mode and _is_within(output_dir, REPO_ROOT):
            _refuse(
                "OUTPUT_INSIDE_REPOSITORY",
                "full evidence output is local-only; writing inside the repository is refused",
            )
        index = build_evidence(
            args.phenotype,
            source_lock=args.lock,
            catalog=args.catalog,
            catalog_manifest=args.catalog_manifest,
            go_slim=args.go_slim,
            gene_map=args.gene_map,
            supplemental_sources=args.supplemental_sources,
            synthetic=args.fixture_mode,
        )
        report_path: Path | None = None
        if args.report is not None or output_dir is not None:
            target = Path(args.report) if args.report is not None else output_dir / "evidence_report.json"  # type: ignore[union-attr]
            if not args.fixture_mode and _is_within(target, REPO_ROOT):
                _refuse(
                    "OUTPUT_INSIDE_REPOSITORY",
                    "evidence reports are local-only; writing inside the repository is refused",
                )
            if target.exists() and not args.overwrite:
                _refuse("OUTPUT_EXISTS", "report output already exists; pass --overwrite", path=target.name)
            report_path = write_report(index, target, synthetic=args.fixture_mode)
        result: dict[str, Any] = {
            "ok": True,
            "network_used": False,
            "synthetic": index.synthetic,
            "evidence_payload_digest": index.payload_digest,
            "sources_digest": index.sources_digest,
            "catalog_content_digest": index.catalog_digest,
            "counts": index.counts,
            "report_filename": None if report_path is None else report_path.name,
        }
        if args.attach:
            attach_dir = Path(args.attach_output) if args.attach_output else (
                output_dir / "catalog_with_evidence.sqlite" if output_dir is not None else None
            )
            if attach_dir is None:
                _refuse("ATTACH_OUTPUT_MISSING", "--attach needs --attach-output or --output")
            if not args.catalog:
                _refuse("ATTACH_CATALOG_MISSING", "--attach needs --catalog")
            attach_payload = attach_to_catalog(
                args.catalog,
                index,
                attach_dir,
                manifest=args.catalog_manifest,
                attach_manifest=args.attach_manifest,
                replace_evidence=args.replace_evidence,
                include_e0=args.include_e0,
                fixture_mode=args.fixture_mode,
            )
            result["attach"] = attach_payload["evidence"]
            result["attach_manifest"] = (
                Path(args.attach_manifest).name
                if args.attach_manifest is not None
                else Path(str(attach_dir) + ".attach.json").name
            )
        _emit(result)
        return EXIT_OK
    except EvidenceError as exc:
        _emit(exc.to_dict())
        return exc.exit_code
    except sqlite3.Error as exc:  # pragma: no cover - defensive
        _emit({"ok": False, "error": f"sqlite error: {exc}", "network_used": False})
        return EXIT_MISMATCH


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
