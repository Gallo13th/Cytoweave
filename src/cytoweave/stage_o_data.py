"""Stage O-1 PRISM/DepMap 19Q4 data loading, long response table and splits.

Design authority: ``docs/design/stage-o-multi-module-pathways.md`` §2 (local
data and connection audit) and §6 (O-1 work package).  The module is a **data
and split layer**, not a fitting layer:

* it reads the six local-only PRISM 19Q4 / DepMap 19Q4 inputs the design names:
  the secondary-screen replicate-collapsed log2 fold-change matrix, the
  replicate-collapsed treatment info, the PRISM cell-line info and the DepMap
  ``sample_info`` / ``CCLE_expression`` / ``CCLE_mutations`` tables;
* the matrix is joined to the treatment annotation **by ``column_name``**; the
  dose is never guessed from the column-name text (the fixture includes a
  deliberate mismatch that would break such a guess);
* the response long table uses the frozen key
  ``(depmap_id, compound_id, screen_id, dose_uM)``.  ``compound_id`` is the
  chemical entity (the Broad ID core), not a Broad batch: batch, salt and lot
  provenance are retained, and replicate matrix columns that share one
  canonical key (for example the five compound plates of the MTS010 redo) are
  median-collapsed with their contributing Broad IDs/plates recorded;
* control barcodes, rows whose STR profiling did not pass, ambiguous
  identities, non-finite or non-positive doses and cell lines/conditions with
  no observed value (43 all-NA published columns in the audited release) are
  excluded with a per-reason audit count.  ``NA`` stays missing and is
  never zero-filled: the long table keeps one row for every included
  cell-line x condition pair, with ``NaN`` for a missing value;
* the cell-line split is grouped by DepMap ID and stratified by tissue plus the
  frozen BRAF/KRAS/NRAS/PIK3CA/RB1/TP53 status.  A mutation-table absence is
  **not** wild type: the status ``NO_RECORD`` is kept as its own level and the
  records carry ``mutation_coverage_known=False`` because the release has no
  explicit per-gene coverage table.  The drug split is grouped by canonical
  compound, so every alias/batch/salt/screen of one entity lands in the same
  fold.  Two different Broad cores that share one declared display name form
  one conservative alias-aware split group (reported, never merged into a
  compound record), so a name alias can never straddle the drug fold.  Both
  splits are deterministic hash assignments, report their strata and counts,
  and their train/validation intersections are zero (enforced);
* real PRISM/DepMap bytes are local-only and never committed.  The fixture
  loader reads a self-authored deterministic CC0 synthetic fixture; real paths
  inside the repository and any URL are refused and no loader opens a network
  connection;
* no black-box model, no fitted parameter and no fabricated response value is
  produced here.  Fitting belongs to O-3; module structure/adjudication
  belongs to O-2.

Fixed public API: :func:`load_treatment_info`, :func:`load_cell_line_info`,
:func:`load_sample_info`, :func:`load_expression`, :func:`load_mutations`,
:func:`load_lfc_matrix`, :func:`build_long_table`, :func:`plan_cell_split`,
:func:`plan_drug_split`, :func:`build_splits`, :func:`load_dataset`,
:func:`load_real_dataset`, :func:`load_fixture_dataset`,
:func:`audit_dataset`, the frozen dataset/table/split objects, the deterministic
fixture writer :func:`write_synthetic_fixture` and the local-only CLI
(:func:`main`).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any
import warnings

import numpy as np

from .errors import contract_fail
from .specs import stable_digest


# ---------------------------------------------------------------------------
# Schema identity, snapshot and declared vocabulary

MODULE_ID = "cytoweave.stage_o_data"
READER_VERSION = "1.0.0"
SNAPSHOT_ID = "prism-repurposing-19q4+depmap-public-19q4"
SNAPSHOT_DATE = "2026-12-12"
SNAPSHOT_RELEASE = "PRISM Repurposing 19Q4 secondary screen + DepMap Public 19Q4"

DATASET_SCHEMA = "cytoweave.stage_o.dataset/v1"
LONG_TABLE_SCHEMA = "cytoweave.stage_o.long_table/v1"
TREATMENT_SCHEMA = "cytoweave.stage_o.prism_treatment/v1"
MATRIX_SCHEMA = "cytoweave.stage_o.prism_lfc_matrix/v1"
CELL_LINE_SCHEMA = "cytoweave.stage_o.prism_cell_line_info/v1"
SAMPLE_INFO_SCHEMA = "cytoweave.stage_o.depmap_sample_info/v1"
EXPRESSION_SCHEMA = "cytoweave.stage_o.depmap_expression/v1"
MUTATION_SCHEMA = "cytoweave.stage_o.depmap_mutations/v1"
SPLIT_SCHEMA = "cytoweave.stage_o.splits/v1"
PROVENANCE_SCHEMA = "cytoweave.stage_o.provenance/v1"
AUDIT_SCHEMA = "cytoweave.stage_o.audit/v1"
FIXTURE_SCHEMA = "cytoweave.stage_o.fixture/v1"

#: Frozen snapshot release files (design §2); local-only, never redistributed.
MATRIX_FILENAME = "secondary-screen-replicate-collapsed-logfold-change.csv"
TREATMENT_FILENAME = "secondary-screen-replicate-collapsed-treatment-info.csv"
CELL_LINE_FILENAME = "secondary-screen-cell-line-info.csv"
PRISM_README_FILENAME = "secondary-screen-readme.txt"
SAMPLE_INFO_FILENAME = "sample_info.csv"
EXPRESSION_FILENAME = "CCLE_expression.csv"
MUTATIONS_FILENAME = "CCLE_mutations.csv"
DEPMAP_README_FILENAME = "README"

TREATMENT_COLUMNS: tuple[str, ...] = (
    "column_name",
    "broad_id",
    "dose",
    "screen_id",
    "compound_plate",
    "name",
    "moa",
    "target",
    "disease.area",
    "indication",
    "smiles",
    "phase",
)
CELL_LINE_COLUMNS: tuple[str, ...] = (
    "row_name",
    "depmap_id",
    "ccle_name",
    "primary_tissue",
    "secondary_tissue",
    "tertiary_tissue",
    "passed_str_profiling",
)
SAMPLE_INFO_COLUMNS: tuple[str, ...] = (
    "DepMap_ID",
    "stripped_cell_line_name",
    "CCLE_Name",
    "alias",
    "COSMIC_ID",
    "lineage",
    "lineage_subtype",
    "lineage_sub_subtype",
    "lineage_molecular_subtype",
    "sex",
    "source",
    "Achilles_n_replicates",
    "cell_line_NNMD",
    "culture_type",
    "culture_medium",
    "cas9_activity",
    "RRID",
    "sample_collection_site",
    "primary_or_metastasis",
    "disease",
    "disease_subtype",
    "age",
    "Sanger_model_ID",
    "additional_info",
)
MUTATION_COLUMNS: tuple[str, ...] = (
    "",
    "Hugo_Symbol",
    "Entrez_Gene_Id",
    "NCBI_Build",
    "Chromosome",
    "Start_position",
    "End_position",
    "Strand",
    "Variant_Classification",
    "Variant_Type",
    "Reference_Allele",
    "Tumor_Seq_Allele1",
    "dbSNP_RS",
    "dbSNP_Val_Status",
    "Genome_Change",
    "Annotation_Transcript",
    "Tumor_Sample_Barcode",
    "cDNA_Change",
    "Codon_Change",
    "Protein_Change",
    "isDeleterious",
    "isTCGAhotspot",
    "TCGAhsCnt",
    "isCOSMIChotspot",
    "COSMIChsCnt",
    "ExAC_AF",
    "CGA_WES_AC",
    "SangerWES_AC",
    "SangerRecalibWES_AC",
    "RNAseq_AC",
    "HC_AC",
    "RD_AC",
    "WGS_AC",
    "Variant_annotation",
    "DepMap_ID",
)

#: Frozen status/feature genes of the O-1 stratification (design §2/§5).
STATE_GENES: tuple[str, ...] = ("BRAF", "KRAS", "NRAS", "PIK3CA", "RB1", "TP53")
EXPRESSION_GENES: tuple[str, ...] = STATE_GENES

#: Gene roles used only for the reported interpretation, never to guess a call.
ACTIVATING_GENES: tuple[str, ...] = ("BRAF", "KRAS", "NRAS", "PIK3CA")
LOSS_GENES: tuple[str, ...] = ("RB1", "TP53")
GENE_ROLES: Mapping[str, str] = MappingProxyType(
    {
        "BRAF": "ACTIVATING_ONCOGENE",
        "KRAS": "ACTIVATING_ONCOGENE",
        "NRAS": "ACTIVATING_ONCOGENE",
        "PIK3CA": "ACTIVATING_ONCOGENE",
        "RB1": "TUMOUR_SUPPRESSOR_LOSS",
        "TP53": "TUMOUR_SUPPRESSOR_LOSS",
    }
)

HOTSPOT = "HOTSPOT"
DELETERIOUS = "DELETERIOUS"
VARIANT = "VARIANT"
NO_RECORD = "NO_RECORD"
GENE_STATUSES: tuple[str, ...] = (HOTSPOT, DELETERIOUS, VARIANT, NO_RECORD)
STATUS_PRECEDENCE: Mapping[str, int] = MappingProxyType(
    {HOTSPOT: 3, DELETERIOUS: 2, VARIANT: 1, NO_RECORD: 0}
)
SILENT_VARIANT_CLASSES = frozenset({"Silent", "Intron", "IGR", "3'UTR", "5'UTR"})

#: The design's redo-screen preference (MTS010 when available, whole curve).
REDO_SCREEN_ID = "MTS010"
SCREEN_PRIORITY: tuple[str, ...] = ("MTS010", "MTS006", "HTS002", "MTS005")
SCREEN_SELECTION_POLICY = (
    "whole_curve_screen_priority_MTS010_first; screens are never pooled pointwise"
)

TRAIN = "train"
VALIDATION = "validation"
SPLIT_ROLES: tuple[str, ...] = (TRAIN, VALIDATION)
CELL_SPLIT_STRATEGY = (
    "depmap_id_grouped_stratified_by_tissue_and_frozen_gene_status"
)
DRUG_SPLIT_STRATEGY = "canonical_compound_grouped_hash_holdout"
DRUG_STRATUM_STRATEGY = "moa_class_reporting_only"
DEFAULT_SEED = 20261212
DEFAULT_VALIDATION_FRACTION = 0.25

#: Declared long-table columns (canonical key + response).
LONG_TABLE_COLUMNS: tuple[str, ...] = (
    "depmap_id",
    "compound_id",
    "screen_id",
    "dose_uM",
    "log2_fold_change",
)
#: Retained per-condition provenance columns.
LONG_TABLE_PROVENANCE_COLUMNS: tuple[str, ...] = (
    "broad_ids",
    "compound_plates",
)

#: Exclusion vocabulary (one reason per excluded row/column).
CELL_EXCLUSION_REASONS = frozenset(
    {
        "control_barcode",
        "failed_str_profiling",
        "missing_cell_line_info",
        "missing_depmap_id",
        "ambiguous_identity",
        "ambiguous_str_profiling",
        "no_observation",
    }
)
COLUMN_EXCLUSION_REASONS = frozenset(
    {
        "control_barcode",
        "missing_treatment_info",
        "missing_dose",
        "nonfinite_dose",
        "nonpositive_dose",
        "no_observation",
    }
)
MISSING_DOSE_REASONS = frozenset({"missing_dose", "nonfinite_dose", "nonpositive_dose"})

#: Declared boundary of the Stage O-1 data layer.
FORBIDDEN_CLAIMS = frozenset(
    {"absolute_potency", "black_box_prediction", "causal_effect", "patient_prediction"}
)
FORBIDDEN_NETWORK_MODULES = frozenset(
    {"socket", "urllib", "http", "requests", "ftplib", "smtplib", "ssl", "aiohttp", "httpx"}
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_ROOT = REPO_ROOT / "tests" / "fixtures" / "stage_o_data"


# ---------------------------------------------------------------------------
# Strict-schema helpers

_BROAD_ID = re.compile(r"^BRD-[A-Za-z0-9][A-Za-z0-9-]{2,63}$")
_DEPMAP_ID = re.compile(r"^ACH-[0-9]{6}$")
_TEXT = re.compile(r"^[^\t\r\n]+$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_DATE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
_FLOAT_TEXT = re.compile(r"^-?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][-+]?[0-9]+)?$")
_MISSING_TOKENS = frozenset({"", "NA"})
_NONFINITE_TOKENS = frozenset(
    {"Inf", "-Inf", "inf", "-inf", "Infinity", "-Infinity", "NaN", "nan"}
)

_FAIL = partial(contract_fail, stage="schema", object_ref=("stage_o_data",))


def _pointer(path: str) -> str:
    text = str(path)
    if not text:
        return "/"
    return text if text.startswith("/") else "/" + text


def _wrong(code: str, path: str, expected: Any, actual: Any, *, remedy: str = "") -> None:
    _FAIL(code, _pointer(path), expected, actual, remedy=remedy)


def _text(value: Any, path: str, *, pattern: re.Pattern[str] | None = None,
          expected: str = "a non-empty single-line string") -> str:
    if not isinstance(value, str) or not value or not _TEXT.fullmatch(value):
        _wrong("E-SCHEMA-001", path, expected, value)
    if pattern is not None and not pattern.fullmatch(value):
        _wrong("E-SCHEMA-001", path, expected, value)
    return value


def _optional_text(value: Any, path: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        _wrong("E-SCHEMA-001", path, "a text value or None", value)
    normalized = value.strip()
    if normalized in _MISSING_TOKENS:
        return None
    if not _TEXT.fullmatch(normalized):
        _wrong("E-SCHEMA-001", path, "a non-empty single-line string or NA", value)
    return normalized


def _number(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _wrong("E-NUM-001", path, "a finite real number", value)
    number = float(value)
    if not math.isfinite(number):
        _wrong("E-NUM-001", path, "a finite real number", value)
    return number


def _integer(value: Any, path: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _wrong("E-SCHEMA-001", path, "an integer", value)
    if value < minimum:
        _wrong("E-SCHEMA-001", path, f"an integer >= {minimum}", value)
    return value


def _sha256(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        _wrong("E-SCHEMA-001", path, "a lowercase hexadecimal SHA-256 digest", value)
    return value


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sha256_path(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _format_float(value: float) -> str:
    if not math.isfinite(value):
        raise ValueError("cannot format a non-finite value")
    if value == 0.0:
        value = 0.0
    return f"{value:.6f}"


def _number_token(token: str, path: str) -> tuple[float | None, str]:
    """Return ``(value, kind)`` with kind ``value``/``missing``/``nonfinite``."""

    text = token.strip()
    if text in _MISSING_TOKENS:
        return None, "missing"
    if text in _NONFINITE_TOKENS:
        return None, "nonfinite"
    if not _FLOAT_TEXT.fullmatch(text):
        _wrong(
            "E-NUM-001",
            path,
            "a finite decimal number or the missing token NA",
            token,
            remedy="Missing values stay NA; they are never zero-filled.",
        )
    value = float(text)
    if not math.isfinite(value):
        return None, "nonfinite"
    return value, "value"


def _matrix_value_token(token: str) -> tuple[float, str]:
    """Fast path for the dense log2 fold-change matrix (millions of cells).

    The matrix is schema-checked by the loader header/width rules; a token is
    either a finite decimal, the missing token ``NA`` or a non-finite token.
    A malformed token is reported by the surrounding loader with its row path.
    """

    if token == "NA" or token == "":
        return float("nan"), "missing"
    if token in _NONFINITE_TOKENS:
        return float("nan"), "nonfinite"
    try:
        value = float(token)
    except ValueError:
        return float("nan"), "invalid"
    if not math.isfinite(value):
        return float("nan"), "nonfinite"
    return value, "value"


def _dose_token(token: str, path: str) -> tuple[float | None, str | None]:
    """Return ``(dose_uM, exclusion_reason)``; the dose is never guessed."""

    value, kind = _number_token(token, path)
    if kind == "missing":
        return None, "missing_dose"
    if kind == "nonfinite":
        return None, "nonfinite_dose"
    assert value is not None
    if value <= 0.0:
        return None, "nonpositive_dose"
    return value, None


def _bool_token(token: str, path: str) -> bool | None:
    text = token.strip()
    if text in _MISSING_TOKENS:
        return None
    upper = text.upper()
    if upper == "TRUE":
        return True
    if upper == "FALSE":
        return False
    _wrong("E-SCHEMA-001", path, "TRUE, FALSE or NA", token)


def _round_half_up(value: float) -> int:
    return int(math.floor(value + 0.5))


def _combine_status(left: str, right: str) -> str:
    return left if STATUS_PRECEDENCE[left] >= STATUS_PRECEDENCE[right] else right


def _stable_score(seed: int, namespace: str, key: str) -> int:
    digest = hashlib.sha256(f"{seed}|{namespace}|{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


# ---------------------------------------------------------------------------
# Canonical Broad ID helpers


def split_broad_id(broad_id: str) -> tuple[str, str, str, str]:
    """Return ``(compound_id, batch, salt, lot)`` from a Broad ID.

    ``compound_id`` is the chemical-entity core (``BRD-<letter><digits>``); the
    remaining dash segments are the Broad batch, salt and lot provenance the
    design requires us to retain instead of treating them as new compounds.
    """

    if not isinstance(broad_id, str) or not _BROAD_ID.fullmatch(broad_id):
        _wrong("E-SCHEMA-001", "broad_id", "a Broad compound identifier", broad_id)
    parts = broad_id.split("-")
    if len(parts) < 5:
        _wrong(
            "E-SCHEMA-001",
            "broad_id",
            "BRD-<core>-<batch>-<salt>-<lot>",
            broad_id,
            remedy="A canonical chemical entity needs the batch/salt provenance suffix.",
        )
    compound_id = "-".join(parts[:2])
    batch = parts[2]
    salt = parts[3]
    lot = "-".join(parts[4:])
    return compound_id, batch, salt, lot


def canonical_compound_id(broad_id: str) -> str:
    return split_broad_id(broad_id)[0]


# ---------------------------------------------------------------------------
# CSV helpers


@contextmanager
def _csv_stream(path: Path, name: str) -> Iterator[tuple[list[str], Iterator[list[str]]]]:
    if not path.is_file():
        _wrong("E-REF-001", f"{name}/path", "an existing local CSV file", str(path))
    try:
        handle = path.open("r", encoding="utf-8", newline="")
    except OSError as exc:  # pragma: no cover - defensive
        _wrong("E-REF-001", f"{name}/path", "a readable UTF-8 CSV file", str(exc))
        raise AssertionError("unreachable")
    try:
        reader = csv.reader(handle, strict=True)
        try:
            header = next(reader)
        except StopIteration:
            _wrong("E-SCHEMA-001", f"{name}/header", "a non-empty header row", "empty file")
            raise AssertionError("unreachable")
        if header and header[0].startswith("\ufeff"):
            _wrong(
                "E-SCHEMA-001",
                f"{name}/header",
                "a header without a UTF-8 byte-order mark",
                header[0],
            )
        yield header, reader
    finally:
        handle.close()


def _exact_header(header: Sequence[str], columns: Sequence[str], name: str) -> None:
    if list(header) != list(columns):
        _wrong("E-SCHEMA-001", f"{name}/header", list(columns), list(header))


def _expect_width(row: Sequence[str], offset: int, width: int, name: str) -> None:
    if len(row) != width:
        _wrong("E-SCHEMA-001", f"{name}/row[{offset}]", f"{width} fields", len(row))


def _row_offset(reader: Iterator[list[str]]) -> Iterator[tuple[int, list[str]]]:
    return enumerate(reader, start=2)


def _latest_release_note(path: Path, name: str) -> str | None:
    if not path.is_file():
        return None
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):  # pragma: no cover - defensive
        return None
    first = raw.strip().splitlines()[0] if raw.strip() else ""
    return first or None


# ---------------------------------------------------------------------------
# Frozen provenance and input records


@dataclass(frozen=True)
class SourceFile:
    """One declared input file of the frozen local snapshot."""

    role: str
    path: str
    bytes: int
    sha256: str
    rows: int | None = None
    columns: int | None = None

    def __post_init__(self) -> None:
        _text(self.role, "source/role")
        _text(self.path, "source/path")
        _integer(self.bytes, "source/bytes")
        _sha256(self.sha256, "source/sha256")
        if self.rows is not None:
            _integer(self.rows, "source/rows")
        if self.columns is not None:
            _integer(self.columns, "source/columns")

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "path": self.path,
            "bytes": self.bytes,
            "sha256": self.sha256,
            "rows": self.rows,
            "columns": self.columns,
        }

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())


@dataclass(frozen=True)
class Provenance:
    """Frozen snapshot provenance: release, file hashes and the offline boundary."""

    schema: str
    snapshot_id: str
    snapshot_date: str
    release: str
    reader_version: str
    real_data: bool
    network_used: bool
    license_id: str
    license_uri: str
    files: tuple[SourceFile, ...]
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.schema != PROVENANCE_SCHEMA:
            _wrong("E-SCHEMA-001", "provenance/schema", PROVENANCE_SCHEMA, self.schema)
        _text(self.snapshot_id, "provenance/snapshot_id")
        if not _DATE.fullmatch(self.snapshot_date):
            _wrong("E-SCHEMA-001", "provenance/snapshot_date", "YYYY-MM-DD", self.snapshot_date)
        _text(self.release, "provenance/release")
        _text(self.reader_version, "provenance/reader_version")
        if not isinstance(self.real_data, bool):
            _wrong("E-SCHEMA-001", "provenance/real_data", "a boolean", self.real_data)
        if self.network_used is not False:
            _wrong(
                "E-SCHEMA-001",
                "provenance/network_used",
                False,
                self.network_used,
                remedy="Stage O-1 loaders are offline-only.",
            )
        _text(self.license_id, "provenance/license_id")
        _text(self.license_uri, "provenance/license_uri")
        if not self.files:
            _wrong("E-SCHEMA-001", "provenance/files", "at least one source file", ())
        roles = [item.role for item in self.files]
        if len(set(roles)) != len(roles):
            _wrong("E-MAP-001", "provenance/files", "unique roles", roles)
        if tuple(sorted(roles)) != tuple(roles):
            _wrong("E-SCHEMA-001", "provenance/files", "ascending role order", roles)
        for note in self.notes:
            _text(note, "provenance/notes")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "snapshot_id": self.snapshot_id,
            "snapshot_date": self.snapshot_date,
            "release": self.release,
            "reader_version": self.reader_version,
            "real_data": self.real_data,
            "network_used": self.network_used,
            "license_id": self.license_id,
            "license_uri": self.license_uri,
            "files": [item.to_dict() for item in self.files],
            "notes": list(self.notes),
        }

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())


@dataclass(frozen=True)
class TreatmentRecord:
    """One PRISM per-dose treatment annotation row (one matrix column)."""

    column_name: str
    broad_id: str
    compound_id: str | None
    batch: str | None
    salt: str | None
    lot: str | None
    dose_token: str
    dose_uM: float | None
    dose_status: str | None
    screen_id: str
    compound_plate: str
    name: str
    moa: str | None
    targets: tuple[str, ...]
    disease_area: str | None
    indication: str | None
    smiles: str | None
    phase: str | None

    def __post_init__(self) -> None:
        _text(self.column_name, "treatment/column_name")
        _text(self.broad_id, "treatment/broad_id")
        if self.compound_id is not None:
            _text(self.compound_id, "treatment/compound_id", pattern=_BROAD_ID)
        if self.dose_status is not None and self.dose_status not in COLUMN_EXCLUSION_REASONS:
            _wrong(
                "E-SCHEMA-001",
                "treatment/dose_status",
                sorted(COLUMN_EXCLUSION_REASONS),
                self.dose_status,
            )
        if self.dose_status is None:
            if self.dose_uM is None or not math.isfinite(self.dose_uM) or self.dose_uM <= 0.0:
                _wrong("E-NUM-001", "treatment/dose_uM", "a positive finite dose", self.dose_uM)
        _text(self.screen_id, "treatment/screen_id")
        _text(self.compound_plate, "treatment/compound_plate")
        _text(self.name, "treatment/name")
        for value, label in (
            (self.moa, "moa"),
            (self.disease_area, "disease.area"),
            (self.indication, "indication"),
            (self.smiles, "smiles"),
            (self.phase, "phase"),
        ):
            _optional_text(value, f"treatment/{label}")
        for gene in self.targets:
            _text(gene, "treatment/targets")

    @property
    def is_usable(self) -> bool:
        return self.compound_id is not None and self.dose_status is None

    def annotation_fields(self) -> tuple[Any, ...]:
        return (
            self.broad_id,
            self.name,
            self.moa,
            self.targets,
            self.disease_area,
            self.indication,
            self.smiles,
            self.phase,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "column_name": self.column_name,
            "broad_id": self.broad_id,
            "compound_id": self.compound_id,
            "batch": self.batch,
            "salt": self.salt,
            "lot": self.lot,
            "dose_token": self.dose_token,
            "dose_uM": self.dose_uM,
            "dose_status": self.dose_status,
            "screen_id": self.screen_id,
            "compound_plate": self.compound_plate,
            "name": self.name,
            "moa": self.moa,
            "targets": list(self.targets),
            "disease_area": self.disease_area,
            "indication": self.indication,
            "smiles": self.smiles,
            "phase": self.phase,
        }


@dataclass(frozen=True)
class TreatmentTable:
    """Frozen PRISM treatment table keyed by the matrix ``column_name``."""

    schema: str
    records: tuple[TreatmentRecord, ...]
    row_count: int

    def __post_init__(self) -> None:
        if self.schema != TREATMENT_SCHEMA:
            _wrong("E-SCHEMA-001", "treatment/schema", TREATMENT_SCHEMA, self.schema)
        if not isinstance(self.records, tuple) or len(self.records) != self.row_count:
            _wrong("E-SCHEMA-001", "treatment/records", "one record per row", len(self.records))
        _integer(self.row_count, "treatment/row_count")
        column_names = [item.column_name for item in self.records]
        if len(set(column_names)) != len(column_names):
            _wrong("E-MAP-001", "treatment/column_name", "unique column_name values", column_names)
        if column_names != sorted(column_names):
            _wrong("E-SCHEMA-001", "treatment/records", "ascending column_name order", None)
        annotations: dict[str, tuple[Any, ...]] = {}
        for record in self.records:
            previous = annotations.get(record.broad_id)
            if previous is not None and previous != record.annotation_fields():
                _wrong(
                    "E-MAP-001",
                    f"treatment/{record.broad_id}",
                    "one consistent annotation per Broad ID",
                    {"previous": previous, "current": record.annotation_fields()},
                    remedy="Per-dose rows must repeat identical name/MOA/target metadata.",
                )
            annotations[record.broad_id] = record.annotation_fields()

    @property
    def by_column(self) -> Mapping[str, TreatmentRecord]:
        return MappingProxyType({item.column_name: item for item in self.records})

    @property
    def digest(self) -> str:
        return stable_digest(
            {"schema": self.schema, "row_count": self.row_count,
             "records": [item.to_dict() for item in self.records]}
        )


def load_treatment_info(path: str | Path) -> TreatmentTable:
    """Load the PRISM per-dose treatment table with an exact closed header.

    The dose is read from the ``dose`` column only: the column-name text is not
    a dose source.  Missing and non-positive doses are kept as records with an
    exclusion status so the audit can count them instead of silently dropping
    the columns.
    """

    resolved = Path(path)
    with _csv_stream(resolved, "treatment_info") as (header, reader):
        _exact_header(header, TREATMENT_COLUMNS, "treatment_info")
        records: list[TreatmentRecord] = []
        for offset, row in _row_offset(reader):
            _expect_width(row, offset, len(TREATMENT_COLUMNS), "treatment_info")
            (
                column_name,
                broad_id,
                dose_token,
                screen_id,
                compound_plate,
                name,
                moa,
                target,
                disease_area,
                indication,
                smiles,
                phase,
            ) = row
            path_ref = f"treatment_info/row[{offset}]"
            _text(column_name, f"{path_ref}/column_name")
            _text(broad_id, f"{path_ref}/broad_id")
            if _BROAD_ID.fullmatch(broad_id):
                compound_id, batch, salt, lot = split_broad_id(broad_id)
                dose_uM, dose_status = _dose_token(dose_token, f"{path_ref}/dose")
                record_name = _text(name, f"{path_ref}/name")
            else:
                compound_id, batch, salt, lot = None, None, None, None
                dose_uM, dose_status = _dose_token(dose_token, f"{path_ref}/dose")
                record_name = _text(name, f"{path_ref}/name")
                dose_status = "control_barcode"
            records.append(
                TreatmentRecord(
                    column_name=column_name,
                    broad_id=broad_id,
                    compound_id=compound_id,
                    batch=batch,
                    salt=salt,
                    lot=lot,
                    dose_token=dose_token,
                    dose_uM=dose_uM,
                    dose_status=dose_status,
                    screen_id=_text(screen_id, f"{path_ref}/screen_id"),
                    compound_plate=_text(compound_plate, f"{path_ref}/compound_plate"),
                    name=record_name,
                    moa=_optional_text(moa, f"{path_ref}/moa"),
                    targets=_parse_target_text(target, f"{path_ref}/target"),
                    disease_area=_optional_text(disease_area, f"{path_ref}/disease.area"),
                    indication=_optional_text(indication, f"{path_ref}/indication"),
                    smiles=_optional_text(smiles, f"{path_ref}/smiles"),
                    phase=_optional_text(phase, f"{path_ref}/phase"),
                )
            )
    return TreatmentTable(
        schema=TREATMENT_SCHEMA,
        records=tuple(sorted(records, key=lambda item: item.column_name)),
        row_count=len(records),
    )


def _parse_target_text(text: str, path: str) -> tuple[str, ...]:
    genes: list[str] = []
    for token in text.split(","):
        gene = token.strip()
        if not gene:
            continue
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9-]{0,15}", gene):
            _wrong("E-SCHEMA-001", path, "comma-separated gene symbols", text)
        if gene in genes:
            _wrong("E-MAP-001", path, "unique target genes", gene)
        genes.append(gene)
    return tuple(genes)


@dataclass(frozen=True)
class MatrixTable:
    """Frozen PRISM replicate-collapsed log2 fold-change matrix."""

    schema: str
    row_names: tuple[str, ...]
    column_names: tuple[str, ...]
    values: np.ndarray
    missing_count: int
    nonfinite_count: int
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != MATRIX_SCHEMA:
            _wrong("E-SCHEMA-001", "matrix/schema", MATRIX_SCHEMA, self.schema)
        if not isinstance(self.row_names, tuple) or not isinstance(self.column_names, tuple):
            _wrong("E-SCHEMA-001", "matrix/names", "tuples of row/column names", None)
        if not self.row_names or not self.column_names:
            _wrong("E-SCHEMA-001", "matrix/shape", "a non-empty matrix", None)
        if len(set(self.row_names)) != len(self.row_names):
            _wrong("E-MAP-001", "matrix/row_names", "unique row names", None)
        if len(set(self.column_names)) != len(self.column_names):
            _wrong("E-MAP-001", "matrix/column_names", "unique column names", None)
        values = self.values
        if not isinstance(values, np.ndarray) or values.dtype != np.float64:
            _wrong("E-SCHEMA-001", "matrix/values", "a float64 numpy array", None)
        if values.shape != (len(self.row_names), len(self.column_names)):
            _wrong("E-SCHEMA-001", "matrix/values/shape",
                   (len(self.row_names), len(self.column_names)), values.shape)
        if np.isinf(values).any():
            _wrong("E-NUM-001", "matrix/values", "finite values or NA", "infinite value")
        _integer(self.missing_count, "matrix/missing_count")
        _integer(self.nonfinite_count, "matrix/nonfinite_count")
        if int(np.isnan(values).sum()) != self.missing_count:
            _wrong("E-REF-001", "matrix/missing_count", int(np.isnan(values).sum()),
                   self.missing_count)
        values = np.ascontiguousarray(values, dtype=np.float64)
        values.flags.writeable = False
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "digest_value", stable_digest({
            "schema": self.schema,
            "rows": list(self.row_names),
            "columns": self.column_names,
            "values": _array_digest(values),
            "missing": self.missing_count,
            "nonfinite": self.nonfinite_count,
        }))

    @property
    def digest(self) -> str:
        return self.digest_value

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "rows": len(self.row_names),
            "columns": len(self.column_names),
            "values_digest": _array_digest(self.values),
            "missing_count": self.missing_count,
            "nonfinite_count": self.nonfinite_count,
        }


def _array_digest(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array, dtype="<f8")
    digest = hashlib.sha256(b"numpy-float64-c-order")
    digest.update(json.dumps(list(contiguous.shape)).encode("utf-8"))
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


def load_lfc_matrix(path: str | Path) -> MatrixTable:
    """Load the replicate-collapsed log2 fold-change matrix (NA preserved)."""

    resolved = Path(path)
    with _csv_stream(resolved, "logfold_change") as (header, reader):
        if not header or header[0] != "":
            _wrong(
                "E-SCHEMA-001",
                "logfold_change/header",
                "an empty row-index column followed by treatment column names",
                header[:2],
            )
        column_names = tuple(header[1:])
        if len(set(column_names)) != len(column_names):
            _wrong("E-MAP-001", "logfold_change/header", "unique treatment columns", None)
        row_names: list[str] = []
        values: list[np.ndarray] = []
        missing_count = 0
        nonfinite_count = 0
        for offset, row in _row_offset(reader):
            _expect_width(row, offset, len(header), "logfold_change")
            row_name = row[0]
            _text(row_name, f"logfold_change/row[{offset}]/row_name")
            row_names.append(row_name)
            parsed = np.empty(len(column_names), dtype=np.float64)
            for index, token in enumerate(row[1:]):
                parsed[index], kind = _matrix_value_token(token)
                if kind == "invalid":
                    _wrong(
                        "E-NUM-001",
                        f"logfold_change/row[{offset}]/column[{index}]",
                        "a finite decimal number or the missing token NA",
                        token,
                        remedy="Missing values stay NA; they are never zero-filled.",
                    )
                if kind == "missing":
                    missing_count += 1
                elif kind == "nonfinite":
                    nonfinite_count += 1
            values.append(parsed)
        if not row_names:
            _wrong("E-SCHEMA-001", "logfold_change/rows", "at least one cell line row", 0)
        matrix = np.vstack(values)
    return MatrixTable(
        schema=MATRIX_SCHEMA,
        row_names=tuple(row_names),
        column_names=column_names,
        values=matrix,
        missing_count=missing_count,
        nonfinite_count=nonfinite_count,
    )


@dataclass(frozen=True)
class CellLineInfoRecord:
    """One PRISM cell-line-info row (PRISM row_name -> DepMap ID)."""

    row_name: str
    depmap_id: str | None
    ccle_name: str | None
    primary_tissue: str | None
    secondary_tissue: str | None
    tertiary_tissue: str | None
    passed_str_profiling: bool | None
    passed_token: str

    def __post_init__(self) -> None:
        _text(self.row_name, "cell_line_info/row_name")
        if self.depmap_id is not None:
            _text(self.depmap_id, "cell_line_info/depmap_id", pattern=_DEPMAP_ID)
        for value, label in (
            (self.ccle_name, "ccle_name"),
            (self.primary_tissue, "primary_tissue"),
            (self.secondary_tissue, "secondary_tissue"),
            (self.tertiary_tissue, "tertiary_tissue"),
        ):
            _optional_text(value, f"cell_line_info/{label}")
        if self.passed_str_profiling is not None and not isinstance(
            self.passed_str_profiling, bool
        ):
            _wrong("E-SCHEMA-001", "cell_line_info/passed_str_profiling",
                   "a boolean or NA", self.passed_str_profiling)

    def to_dict(self) -> dict[str, Any]:
        return {
            "row_name": self.row_name,
            "depmap_id": self.depmap_id,
            "ccle_name": self.ccle_name,
            "primary_tissue": self.primary_tissue,
            "secondary_tissue": self.secondary_tissue,
            "tertiary_tissue": self.tertiary_tissue,
            "passed_str_profiling": self.passed_str_profiling,
            "passed_token": self.passed_token,
        }


@dataclass(frozen=True)
class CellLineInfoTable:
    """Frozen PRISM cell-line-info table."""

    schema: str
    records: tuple[CellLineInfoRecord, ...]
    row_count: int

    def __post_init__(self) -> None:
        if self.schema != CELL_LINE_SCHEMA:
            _wrong("E-SCHEMA-001", "cell_line_info/schema", CELL_LINE_SCHEMA, self.schema)
        if len(self.records) != self.row_count:
            _wrong("E-SCHEMA-001", "cell_line_info/records", self.row_count, len(self.records))
        names = [item.row_name for item in self.records]
        if len(set(names)) != len(names):
            _wrong("E-MAP-001", "cell_line_info/row_name", "unique row names", None)
        depmap_ids = [item.depmap_id for item in self.records if item.depmap_id is not None]
        if len(set(depmap_ids)) != len(depmap_ids):
            _wrong("E-MAP-001", "cell_line_info/depmap_id", "unique DepMap IDs", None)

    @property
    def by_row(self) -> Mapping[str, CellLineInfoRecord]:
        return MappingProxyType({item.row_name: item for item in self.records})

    @property
    def by_depmap(self) -> Mapping[str, CellLineInfoRecord]:
        return MappingProxyType(
            {item.depmap_id: item for item in self.records if item.depmap_id is not None}
        )

    @property
    def digest(self) -> str:
        return stable_digest(
            {"schema": self.schema, "row_count": self.row_count,
             "records": [item.to_dict() for item in self.records]}
        )


def load_cell_line_info(path: str | Path) -> CellLineInfoTable:
    """Load the PRISM cell-line-info table (STR pass/fail and DepMap IDs)."""

    resolved = Path(path)
    with _csv_stream(resolved, "cell_line_info") as (header, reader):
        _exact_header(header, CELL_LINE_COLUMNS, "cell_line_info")
        records: list[CellLineInfoRecord] = []
        for offset, row in _row_offset(reader):
            _expect_width(row, offset, len(CELL_LINE_COLUMNS), "cell_line_info")
            row_name, depmap_id, ccle_name, p_tissue, s_tissue, t_tissue, passed = row
            path_ref = f"cell_line_info/row[{offset}]"
            depmap_text = depmap_id.strip()
            if depmap_text in _MISSING_TOKENS:
                parsed_depmap: str | None = None
            else:
                parsed_depmap = _text(
                    depmap_text, f"{path_ref}/depmap_id", pattern=_DEPMAP_ID
                )
            passed_text = passed.strip()
            records.append(
                CellLineInfoRecord(
                    row_name=_text(row_name, f"{path_ref}/row_name"),
                    depmap_id=parsed_depmap,
                    ccle_name=_optional_text(ccle_name, f"{path_ref}/ccle_name"),
                    primary_tissue=_optional_text(p_tissue, f"{path_ref}/primary_tissue"),
                    secondary_tissue=_optional_text(s_tissue, f"{path_ref}/secondary_tissue"),
                    tertiary_tissue=_optional_text(t_tissue, f"{path_ref}/tertiary_tissue"),
                    passed_str_profiling=_bool_token(passed_text, f"{path_ref}/passed_str_profiling"),
                    passed_token=passed_text,
                )
            )
    return CellLineInfoTable(
        schema=CELL_LINE_SCHEMA,
        records=tuple(records),
        row_count=len(records),
    )


@dataclass(frozen=True)
class SampleInfoRecord:
    """The DepMap ``sample_info`` fields this stage uses."""

    depmap_id: str
    stripped_cell_line_name: str | None
    ccle_name: str | None
    lineage: str | None
    disease: str | None
    sex: str | None
    source: str | None

    def __post_init__(self) -> None:
        _text(self.depmap_id, "sample_info/depmap_id", pattern=_DEPMAP_ID)
        for value, label in (
            (self.stripped_cell_line_name, "stripped_cell_line_name"),
            (self.ccle_name, "CCLE_Name"),
            (self.lineage, "lineage"),
            (self.disease, "disease"),
            (self.sex, "sex"),
            (self.source, "source"),
        ):
            _optional_text(value, f"sample_info/{label}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "depmap_id": self.depmap_id,
            "stripped_cell_line_name": self.stripped_cell_line_name,
            "ccle_name": self.ccle_name,
            "lineage": self.lineage,
            "disease": self.disease,
            "sex": self.sex,
            "source": self.source,
        }


@dataclass(frozen=True)
class SampleInfoTable:
    """Frozen DepMap sample info (identity and tissue/lineage context)."""

    schema: str
    records: tuple[SampleInfoRecord, ...]
    row_count: int

    def __post_init__(self) -> None:
        if self.schema != SAMPLE_INFO_SCHEMA:
            _wrong("E-SCHEMA-001", "sample_info/schema", SAMPLE_INFO_SCHEMA, self.schema)
        if len(self.records) != self.row_count:
            _wrong("E-SCHEMA-001", "sample_info/records", self.row_count, len(self.records))
        ids = [item.depmap_id for item in self.records]
        if len(set(ids)) != len(ids):
            _wrong("E-MAP-001", "sample_info/DepMap_ID", "unique DepMap IDs", None)

    @property
    def by_depmap(self) -> Mapping[str, SampleInfoRecord]:
        return MappingProxyType({item.depmap_id: item for item in self.records})

    @property
    def digest(self) -> str:
        return stable_digest(
            {"schema": self.schema, "row_count": self.row_count,
             "records": [item.to_dict() for item in self.records]}
        )


def load_sample_info(path: str | Path) -> SampleInfoTable:
    """Load the DepMap ``sample_info`` table with the frozen release header."""

    resolved = Path(path)
    with _csv_stream(resolved, "sample_info") as (header, reader):
        _exact_header(header, SAMPLE_INFO_COLUMNS, "sample_info")
        index = {name: position for position, name in enumerate(SAMPLE_INFO_COLUMNS)}
        records: list[SampleInfoRecord] = []
        for offset, row in _row_offset(reader):
            _expect_width(row, offset, len(SAMPLE_INFO_COLUMNS), "sample_info")
            path_ref = f"sample_info/row[{offset}]"
            depmap_text = row[index["DepMap_ID"]].strip()
            records.append(
                SampleInfoRecord(
                    depmap_id=_text(depmap_text, f"{path_ref}/DepMap_ID", pattern=_DEPMAP_ID),
                    stripped_cell_line_name=_optional_text(
                        row[index["stripped_cell_line_name"]], f"{path_ref}/stripped_cell_line_name"
                    ),
                    ccle_name=_optional_text(row[index["CCLE_Name"]], f"{path_ref}/CCLE_Name"),
                    lineage=_optional_text(row[index["lineage"]], f"{path_ref}/lineage"),
                    disease=_optional_text(row[index["disease"]], f"{path_ref}/disease"),
                    sex=_optional_text(row[index["sex"]], f"{path_ref}/sex"),
                    source=_optional_text(row[index["source"]], f"{path_ref}/source"),
                )
            )
    return SampleInfoTable(
        schema=SAMPLE_INFO_SCHEMA,
        records=tuple(records),
        row_count=len(records),
    )


@dataclass(frozen=True, eq=False)
class ExpressionTable:
    """Frozen DepMap ``CCLE_expression`` slice for the declared gene set."""

    schema: str
    genes: tuple[str, ...]
    cell_ids: tuple[str, ...]
    values: np.ndarray
    missing_count: int
    file_columns: int
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != EXPRESSION_SCHEMA:
            _wrong("E-SCHEMA-001", "expression/schema", EXPRESSION_SCHEMA, self.schema)
        if not self.genes or not self.cell_ids:
            _wrong("E-SCHEMA-001", "expression/shape", "a non-empty gene/cell table", None)
        if len(set(self.cell_ids)) != len(self.cell_ids):
            _wrong("E-MAP-001", "expression/cell_ids", "unique DepMap IDs", None)
        if self.values.dtype != np.float64:
            _wrong("E-SCHEMA-001", "expression/values", "a float64 numpy array", None)
        if self.values.shape != (len(self.cell_ids), len(self.genes)):
            _wrong("E-SCHEMA-001", "expression/values/shape",
                   (len(self.cell_ids), len(self.genes)), self.values.shape)
        if np.isinf(self.values).any():
            _wrong("E-NUM-001", "expression/values", "finite log-scale values or NA", "infinite value")
        _integer(self.file_columns, "expression/file_columns", minimum=2)
        values = np.ascontiguousarray(self.values, dtype=np.float64)
        values.flags.writeable = False
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "digest_value", stable_digest({
            "schema": self.schema,
            "genes": list(self.genes),
            "cell_ids": list(self.cell_ids),
            "values": _array_digest(values),
            "missing_count": self.missing_count,
            "file_columns": self.file_columns,
        }))

    @property
    def digest(self) -> str:
        return self.digest_value

    def lookup(self, depmap_id: str, gene: str) -> float | None:
        row = self.cell_ids.index(depmap_id)
        column = self.genes.index(gene)
        value = float(self.values[row, column])
        return None if math.isnan(value) else value


def load_expression(path: str | Path, genes: Sequence[str] = EXPRESSION_GENES) -> ExpressionTable:
    """Load selected gene columns from the DepMap ``CCLE_expression`` matrix.

    ``CCLE_expression`` is already on a log scale (log2(TPM+1)); the loader
    never takes a second logarithm and never zero-fills an NA.
    """

    resolved = Path(path)
    gene_list = tuple(genes)
    if not gene_list or len(set(gene_list)) != len(gene_list):
        _wrong("E-SCHEMA-001", "expression/genes", "unique gene symbols", gene_list)
    with _csv_stream(resolved, "expression") as (header, reader):
        if not header or header[0] != "":
            _wrong("E-SCHEMA-001", "expression/header",
                   "an empty index column followed by '<GENE> (<Entrez>)' columns", header[:2])
        positions: dict[str, int] = {}
        for gene in gene_list:
            matches = [
                index for index, name in enumerate(header)
                if index > 0 and name.startswith(f"{gene} (") and name.endswith(")")
            ]
            if not matches:
                _wrong("E-REF-001", f"expression/column/{gene}",
                       "exactly one expression column", matches)
            if len(matches) > 1:
                _wrong("E-MAP-001", f"expression/column/{gene}",
                       "exactly one expression column", matches)
            positions[gene] = matches[0]
        cell_ids: list[str] = []
        rows: list[np.ndarray] = []
        missing_count = 0
        for offset, row in _row_offset(reader):
            _expect_width(row, offset, len(header), "expression")
            path_ref = f"expression/row[{offset}]"
            cell_ids.append(_text(row[0], f"{path_ref}/DepMap_ID", pattern=_DEPMAP_ID))
            parsed = np.empty(len(gene_list), dtype=np.float64)
            for index, gene in enumerate(gene_list):
                value, kind = _number_token(row[positions[gene]], f"{path_ref}/{gene}")
                if value is None:
                    missing_count += 1
                parsed[index] = np.nan if value is None else value
            rows.append(parsed)
        if not cell_ids:
            _wrong("E-SCHEMA-001", "expression/rows", "at least one cell line", 0)
        matrix = np.vstack(rows)
    order = np.argsort(np.asarray(cell_ids), kind="stable")
    return ExpressionTable(
        schema=EXPRESSION_SCHEMA,
        genes=gene_list,
        cell_ids=tuple(cell_ids[int(index)] for index in order),
        values=matrix[order, :],
        missing_count=missing_count,
        file_columns=len(header),
    )


@dataclass(frozen=True)
class MutationVariant:
    """One CCLE mutation row restricted to the declared status genes."""

    depmap_id: str
    gene: str
    variant_classification: str
    protein_change: str | None
    is_deleterious: bool | None
    is_tcga_hotspot: bool | None
    is_cosmic_hotspot: bool | None

    def __post_init__(self) -> None:
        _text(self.depmap_id, "mutations/depmap_id", pattern=_DEPMAP_ID)
        _text(self.gene, "mutations/gene")
        _optional_text(self.variant_classification, "mutations/Variant_Classification")
        _optional_text(self.protein_change, "mutations/Protein_Change")
        for value, label in (
            (self.is_deleterious, "isDeleterious"),
            (self.is_tcga_hotspot, "isTCGAhotspot"),
            (self.is_cosmic_hotspot, "isCOSMIChotspot"),
        ):
            if value is not None and not isinstance(value, bool):
                _wrong("E-SCHEMA-001", f"mutations/{label}", "a boolean or NA", value)

    @property
    def is_silent(self) -> bool:
        return self.variant_classification in SILENT_VARIANT_CLASSES

    @property
    def is_hotspot(self) -> bool:
        return bool(self.is_tcga_hotspot) or bool(self.is_cosmic_hotspot)

    def to_dict(self) -> dict[str, Any]:
        return {
            "depmap_id": self.depmap_id,
            "gene": self.gene,
            "variant_classification": self.variant_classification,
            "protein_change": self.protein_change,
            "is_deleterious": self.is_deleterious,
            "is_tcga_hotspot": self.is_tcga_hotspot,
            "is_cosmic_hotspot": self.is_cosmic_hotspot,
        }


@dataclass(frozen=True)
class MutationTable:
    """Frozen DepMap ``CCLE_mutations`` slice for the status genes."""

    schema: str
    records: tuple[MutationVariant, ...]
    rows_scanned: int
    gene_rows: int

    def __post_init__(self) -> None:
        if self.schema != MUTATION_SCHEMA:
            _wrong("E-SCHEMA-001", "mutations/schema", MUTATION_SCHEMA, self.schema)
        for offset, record in enumerate(self.records):
            if record.gene not in STATE_GENES:
                _wrong("E-MAP-001", f"mutations/record[{offset}]/gene", list(STATE_GENES), record.gene)
        _integer(self.rows_scanned, "mutations/rows_scanned")
        _integer(self.gene_rows, "mutations/gene_rows")

    @property
    def digest(self) -> str:
        return stable_digest(
            {"schema": self.schema, "rows_scanned": self.rows_scanned,
             "gene_rows": self.gene_rows,
             "records": [item.to_dict() for item in self.records]}
        )


def load_mutations(path: str | Path, genes: Sequence[str] = STATE_GENES) -> MutationTable:
    """Load the frozen status-gene slice of ``CCLE_mutations``.

    Only the declared genes are retained (the full table is ~1.25M variants);
    the ``DepMap_ID`` column is the identity source and is cross-checked against
    ``Tumor_Sample_Barcode`` when the latter is populated.
    """

    resolved = Path(path)
    gene_set = frozenset(genes)
    with _csv_stream(resolved, "mutations") as (header, reader):
        _exact_header(header, MUTATION_COLUMNS, "mutations")
        index = {name: position for position, name in enumerate(MUTATION_COLUMNS)}
        records: list[MutationVariant] = []
        rows_scanned = 0
        gene_rows = 0
        for offset, row in _row_offset(reader):
            rows_scanned += 1
            _expect_width(row, offset, len(MUTATION_COLUMNS), "mutations")
            gene = row[index["Hugo_Symbol"]].strip()
            if gene not in gene_set:
                continue
            gene_rows += 1
            path_ref = f"mutations/row[{offset}]"
            depmap_text = row[index["DepMap_ID"]].strip()
            barcode = row[index["Tumor_Sample_Barcode"]].strip()
            if depmap_text in _MISSING_TOKENS:
                depmap_text = barcode
            depmap_id = _text(depmap_text, f"{path_ref}/DepMap_ID", pattern=_DEPMAP_ID)
            if barcode not in _MISSING_TOKENS and barcode != depmap_id:
                _wrong("E-MAP-001", f"{path_ref}/Tumor_Sample_Barcode",
                       "the row DepMap_ID", barcode)
            records.append(
                MutationVariant(
                    depmap_id=depmap_id,
                    gene=gene,
                    variant_classification=_optional_text(
                        row[index["Variant_Classification"]], f"{path_ref}/Variant_Classification"
                    ) or "",
                    protein_change=_optional_text(
                        row[index["Protein_Change"]], f"{path_ref}/Protein_Change"
                    ),
                    is_deleterious=_bool_token(
                        row[index["isDeleterious"]], f"{path_ref}/isDeleterious"
                    ),
                    is_tcga_hotspot=_bool_token(
                        row[index["isTCGAhotspot"]], f"{path_ref}/isTCGAhotspot"
                    ),
                    is_cosmic_hotspot=_bool_token(
                        row[index["isCOSMIChotspot"]], f"{path_ref}/isCOSMIChotspot"
                    ),
                )
            )
    return MutationTable(
        schema=MUTATION_SCHEMA,
        records=tuple(sorted(
            records,
            key=lambda item: (
                item.depmap_id, item.gene, item.variant_classification,
                item.protein_change or "",
            ),
        )),
        rows_scanned=rows_scanned,
        gene_rows=gene_rows,
    )


def gene_statuses_from_mutations(
    mutations: MutationTable,
    cell_ids: Sequence[str],
) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, int]]]:
    """Return per-cell frozen gene statuses and the non-silent variant counts.

    A mutation-table absence is reported as ``NO_RECORD`` and never promoted to
    wild type.  ``HOTSPOT``/``DELETERIOUS`` are frozen annotations from the
    release flags; no new LOF interpretation is invented here (RB1/TP53 zygosity
    is unknown in this release).
    """

    records_by_cell: dict[str, dict[str, list[MutationVariant]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for record in mutations.records:
        records_by_cell[record.depmap_id][record.gene].append(record)
    statuses: dict[str, dict[str, str]] = {}
    variants: dict[str, dict[str, int]] = {}
    for cell_id in cell_ids:
        per_gene: dict[str, str] = {}
        counts: dict[str, int] = {}
        for gene in STATE_GENES:
            gene_records = records_by_cell.get(cell_id, {}).get(gene, [])
            non_silent = [item for item in gene_records if not item.is_silent]
            counts[gene] = len(non_silent)
            if any(item.is_hotspot for item in non_silent):
                per_gene[gene] = HOTSPOT
            elif any(bool(item.is_deleterious) for item in non_silent):
                per_gene[gene] = DELETERIOUS
            elif non_silent:
                per_gene[gene] = VARIANT
            else:
                per_gene[gene] = NO_RECORD
        statuses[cell_id] = per_gene
        variants[cell_id] = counts
    return statuses, variants


# ---------------------------------------------------------------------------
# Frozen dataset records


@dataclass(frozen=True)
class CellLineRecord:
    """One included cell line with its frozen genotype/expression inputs."""

    depmap_id: str
    ccle_name: str
    tissue: str
    sample_lineage: str
    gene_statuses: Mapping[str, str]
    expression: Mapping[str, float | None]
    expression_available: bool
    mutation_coverage_known: bool = False

    def __post_init__(self) -> None:
        _text(self.depmap_id, "cell_line/depmap_id", pattern=_DEPMAP_ID)
        _text(self.ccle_name, "cell_line/ccle_name")
        _text(self.tissue, "cell_line/tissue")
        _text(self.sample_lineage, "cell_line/sample_lineage")
        if tuple(self.gene_statuses) != STATE_GENES:
            _wrong("E-MAP-001", "cell_line/gene_statuses",
                   list(STATE_GENES), list(self.gene_statuses))
        for gene, status in self.gene_statuses.items():
            if status not in GENE_STATUSES:
                _wrong("E-SCHEMA-001", f"cell_line/gene_statuses/{gene}",
                       list(GENE_STATUSES), status)
        if tuple(self.expression) != STATE_GENES:
            _wrong("E-MAP-001", "cell_line/expression", list(STATE_GENES), list(self.expression))
        for gene, value in self.expression.items():
            if value is not None:
                _number(value, f"cell_line/expression/{gene}")
        for value, label in (
            (self.expression_available, "expression_available"),
            (self.mutation_coverage_known, "mutation_coverage_known"),
        ):
            if not isinstance(value, bool):
                _wrong("E-SCHEMA-001", f"cell_line/{label}", "a boolean", value)
        if self.mutation_coverage_known:
            _wrong(
                "E-SCHEMA-001",
                "cell_line/mutation_coverage_known",
                False,
                True,
                remedy="The 19Q4 release has no per-gene coverage table; absence is not wild type.",
            )

    @property
    def hotspot_genes(self) -> tuple[str, ...]:
        return tuple(gene for gene in STATE_GENES if self.gene_statuses[gene] == HOTSPOT)

    @property
    def loss_suspected_genes(self) -> tuple[str, ...]:
        return tuple(
            gene for gene in LOSS_GENES
            if self.gene_statuses[gene] in (HOTSPOT, DELETERIOUS)
        )

    def gene_status(self, gene: str) -> str:
        return self.gene_statuses[gene]

    def to_dict(self) -> dict[str, Any]:
        return {
            "depmap_id": self.depmap_id,
            "ccle_name": self.ccle_name,
            "tissue": self.tissue,
            "sample_lineage": self.sample_lineage,
            "gene_statuses": dict(self.gene_statuses),
            "expression": dict(self.expression),
            "expression_available": self.expression_available,
            "mutation_coverage_known": self.mutation_coverage_known,
        }

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())


@dataclass(frozen=True)
class DrugCondition:
    """One canonical (compound, screen, dose) condition of the long table."""

    compound_id: str
    screen_id: str
    dose_uM: float
    broad_ids: tuple[str, ...]
    compound_plates: tuple[str, ...]
    moa: str | None
    moa_class: str
    targets: tuple[str, ...]
    is_redo: bool
    column_count: int

    def __post_init__(self) -> None:
        _text(self.compound_id, "condition/compound_id", pattern=_BROAD_ID)
        _text(self.screen_id, "condition/screen_id")
        if not isinstance(self.dose_uM, float) or not math.isfinite(self.dose_uM) or self.dose_uM <= 0.0:
            _wrong("E-NUM-001", "condition/dose_uM", "a positive finite dose", self.dose_uM)
        if not self.broad_ids or not self.compound_plates:
            _wrong("E-SCHEMA-001", "condition/provenance",
                   "at least one Broad ID and compound plate", None)
        if self.broad_ids != tuple(sorted(set(self.broad_ids))):
            _wrong("E-SCHEMA-001", "condition/broad_ids", "sorted unique Broad IDs", self.broad_ids)
        if self.compound_plates != tuple(sorted(set(self.compound_plates))):
            _wrong("E-SCHEMA-001", "condition/compound_plates",
                   "sorted unique compound plates", self.compound_plates)
        _optional_text(self.moa, "condition/moa")
        _text(self.moa_class, "condition/moa_class")
        if not isinstance(self.is_redo, bool):
            _wrong("E-SCHEMA-001", "condition/is_redo", "a boolean", self.is_redo)
        if self.column_count < 1:
            _wrong("E-SCHEMA-001", "condition/column_count", ">= 1", self.column_count)
        if self.is_redo != (self.screen_id == REDO_SCREEN_ID):
            _wrong("E-SCHEMA-001", "condition/is_redo",
                   f"screen_id == {REDO_SCREEN_ID}", self.is_redo)

    @property
    def key(self) -> tuple[str, str, float]:
        return (self.compound_id, self.screen_id, self.dose_uM)

    def to_dict(self) -> dict[str, Any]:
        return {
            "compound_id": self.compound_id,
            "screen_id": self.screen_id,
            "dose_uM": self.dose_uM,
            "broad_ids": list(self.broad_ids),
            "compound_plates": list(self.compound_plates),
            "moa": self.moa,
            "moa_class": self.moa_class,
            "targets": list(self.targets),
            "is_redo": self.is_redo,
            "column_count": self.column_count,
        }

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())


def _moa_class(moa: str | None) -> str:
    if moa is None:
        return "UNADJUDICATED"
    tokens = [" ".join(token.strip().lower().split()) for token in moa.split(",")]
    tokens = [token for token in tokens if token]
    return tokens[0] if tokens else "UNADJUDICATED"


@dataclass(frozen=True)
class CompoundRecord:
    """One chemical entity (Broad ID core) and its alias/batch/salt provenance."""

    compound_id: str
    name: str
    names: tuple[str, ...]
    broad_ids: tuple[str, ...]
    batches: tuple[str, ...]
    salts: tuple[str, ...]
    lots: tuple[str, ...]
    screens: tuple[str, ...]
    moa: str | None
    moa_class: str
    targets: tuple[str, ...]
    condition_count: int
    is_redo: bool

    def __post_init__(self) -> None:
        _text(self.compound_id, "compound/compound_id", pattern=_BROAD_ID)
        _text(self.name, "compound/name")
        _text(self.moa_class, "compound/moa_class")
        _optional_text(self.moa, "compound/moa")
        for values, label in (
            (self.names, "names"),
            (self.broad_ids, "broad_ids"),
            (self.batches, "batches"),
            (self.salts, "salts"),
            (self.lots, "lots"),
            (self.screens, "screens"),
            (self.targets, "targets"),
        ):
            if values != tuple(sorted(set(values))):
                _wrong("E-SCHEMA-001", f"compound/{label}", "sorted unique values", values)
        if not self.broad_ids:
            _wrong("E-SCHEMA-001", "compound/broad_ids", "at least one Broad ID", ())
        if not self.screens:
            _wrong("E-SCHEMA-001", "compound/screens", "at least one screen", ())
        _integer(self.condition_count, "compound/condition_count", minimum=1)
        if not isinstance(self.is_redo, bool):
            _wrong("E-SCHEMA-001", "compound/is_redo", "a boolean", self.is_redo)

    def to_dict(self) -> dict[str, Any]:
        return {
            "compound_id": self.compound_id,
            "name": self.name,
            "names": list(self.names),
            "broad_ids": list(self.broad_ids),
            "batches": list(self.batches),
            "salts": list(self.salts),
            "lots": list(self.lots),
            "screens": list(self.screens),
            "moa": self.moa,
            "moa_class": self.moa_class,
            "targets": list(self.targets),
            "condition_count": self.condition_count,
            "is_redo": self.is_redo,
        }

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())


# ---------------------------------------------------------------------------
# Long response table


@dataclass(frozen=True, eq=False)
class ResponseLongTable:
    """Long-form response table over included cell lines x canonical conditions.

    ``values`` has shape ``(len(cell_ids), len(conditions))``; a missing
    published value is ``NaN`` (never zero).  One row of the long form is a
    ``(depmap_id, compound_id, screen_id, dose_uM)`` key with its
    ``log2_fold_change`` and the per-condition Broad ID/plate provenance.
    """

    schema: str
    cell_ids: tuple[str, ...]
    conditions: tuple[DrugCondition, ...]
    values: np.ndarray
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != LONG_TABLE_SCHEMA:
            _wrong("E-SCHEMA-001", "long_table/schema", LONG_TABLE_SCHEMA, self.schema)
        if not self.cell_ids or not self.conditions:
            _wrong("E-SCHEMA-001", "long_table/shape", "a non-empty table", None)
        if self.cell_ids != tuple(sorted(self.cell_ids)):
            _wrong("E-SCHEMA-001", "long_table/cell_ids", "sorted DepMap IDs", None)
        if len(set(self.cell_ids)) != len(self.cell_ids):
            _wrong("E-MAP-001", "long_table/cell_ids", "unique DepMap IDs", None)
        keys = [item.key for item in self.conditions]
        if len(set(keys)) != len(keys):
            _wrong("E-MAP-001", "long_table/conditions",
                   "unique (compound_id, screen_id, dose_uM) keys", None)
        if keys != sorted(keys):
            _wrong("E-SCHEMA-001", "long_table/conditions", "sorted canonical keys", None)
        values = self.values
        if not isinstance(values, np.ndarray) or values.dtype != np.float64:
            _wrong("E-SCHEMA-001", "long_table/values", "a float64 numpy array", None)
        if values.shape != (len(self.cell_ids), len(self.conditions)):
            _wrong("E-SCHEMA-001", "long_table/values/shape",
                   (len(self.cell_ids), len(self.conditions)), values.shape)
        if np.isinf(values).any():
            _wrong("E-NUM-001", "long_table/values", "finite values or NA", "infinite value")
        values = np.ascontiguousarray(values, dtype=np.float64)
        values.flags.writeable = False
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "digest_value", stable_digest({
            "schema": self.schema,
            "cell_ids": list(self.cell_ids),
            "conditions": [item.to_dict() for item in self.conditions],
            "values": _array_digest(values),
        }))

    # -- shape and accessors -------------------------------------------------

    @property
    def shape(self) -> tuple[int, int]:
        return self.values.shape

    @property
    def row_count(self) -> int:
        return int(self.values.size)

    @property
    def observed_count(self) -> int:
        return int(np.isfinite(self.values).sum())

    @property
    def missing_count(self) -> int:
        return int(np.isnan(self.values).sum())

    @property
    def digest(self) -> str:
        return self.digest_value

    @property
    def compound_ids(self) -> tuple[str, ...]:
        return tuple(sorted({item.compound_id for item in self.conditions}))

    @property
    def screen_ids(self) -> tuple[str, ...]:
        return tuple(sorted({item.screen_id for item in self.conditions}))

    @property
    def doses_uM(self) -> tuple[float, ...]:
        return tuple(sorted({item.dose_uM for item in self.conditions}))

    def cell_index(self, depmap_id: str) -> int:
        try:
            return self.cell_ids.index(depmap_id)
        except ValueError:
            _wrong("E-REF-001", "long_table/cell", "an included DepMap ID", depmap_id)

    def condition_index(self, compound_id: str, screen_id: str, dose_uM: float) -> int:
        key = (compound_id, screen_id, float(dose_uM))
        for index, condition in enumerate(self.conditions):
            if condition.key == key:
                return index
        _wrong("E-REF-001", "long_table/condition",
               "an included (compound_id, screen_id, dose_uM) key", key)

    def lookup(self, depmap_id: str, compound_id: str, screen_id: str,
               dose_uM: float) -> float:
        return float(self.values[
            self.cell_index(depmap_id),
            self.condition_index(compound_id, screen_id, dose_uM),
        ])

    def iter_rows(self) -> Iterator[tuple[str, str, str, float, float]]:
        for cell_row, depmap_id in enumerate(self.cell_ids):
            for column, condition in enumerate(self.conditions):
                yield (
                    depmap_id,
                    condition.compound_id,
                    condition.screen_id,
                    condition.dose_uM,
                    float(self.values[cell_row, column]),
                )

    def to_records(self) -> tuple[dict[str, Any], ...]:
        """Return the full long form as dictionaries (``NaN`` -> ``None``)."""

        records: list[dict[str, Any]] = []
        for depmap_id, compound_id, screen_id, dose_uM, value in self.iter_rows():
            records.append({
                "depmap_id": depmap_id,
                "compound_id": compound_id,
                "screen_id": screen_id,
                "dose_uM": dose_uM,
                "log2_fold_change": None if math.isnan(value) else value,
            })
        return tuple(records)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "columns": list(LONG_TABLE_COLUMNS),
            "provenance_columns": list(LONG_TABLE_PROVENANCE_COLUMNS),
            "cell_ids": list(self.cell_ids),
            "conditions": [item.to_dict() for item in self.conditions],
            "rows": self.row_count,
            "observed": self.observed_count,
            "missing": self.missing_count,
            "values_digest": _array_digest(self.values),
        }


# ---------------------------------------------------------------------------
# Splits


@dataclass(frozen=True)
class StratumAllocation:
    """One cell-line stratification stratum of the declared split."""

    key: str
    n_cells: int
    n_validation: int

    def __post_init__(self) -> None:
        _text(self.key, "allocation/key")
        _integer(self.n_cells, "allocation/n_cells", minimum=1)
        _integer(self.n_validation, "allocation/n_validation")
        if self.n_validation > self.n_cells:
            _wrong("E-NUM-001", "allocation/n_validation", "<= n_cells", self.n_validation)
        if self.n_cells == 1 and self.n_validation != 0:
            _wrong("E-NUM-001", "allocation/n_validation",
                   "0 for a single-cell stratum", self.n_validation)

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "n_cells": self.n_cells,
            "n_validation": self.n_validation,
        }


@dataclass(frozen=True)
class CellSplit:
    """Cell-line-grouped, tissue/genotype-stratified train/validation split."""

    schema: str
    seed: int
    validation_fraction: float
    strategy: str
    train_ids: tuple[str, ...]
    validation_ids: tuple[str, ...]
    strata: Mapping[str, str]
    allocations: tuple[StratumAllocation, ...]
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != SPLIT_SCHEMA:
            _wrong("E-SCHEMA-001", "cell_split/schema", SPLIT_SCHEMA, self.schema)
        _integer(self.seed, "cell_split/seed")
        _fraction(self.validation_fraction, "cell_split/validation_fraction")
        if self.strategy != CELL_SPLIT_STRATEGY:
            _wrong("E-SCHEMA-001", "cell_split/strategy", CELL_SPLIT_STRATEGY, self.strategy)
        for values, label in (
            (self.train_ids, "train_ids"), (self.validation_ids, "validation_ids")
        ):
            if values != tuple(sorted(set(values))):
                _wrong("E-SCHEMA-001", f"cell_split/{label}", "sorted unique IDs", values)
        train, validation = set(self.train_ids), set(self.validation_ids)
        if not train or not validation:
            _wrong("E-NUM-001", "cell_split/ids",
                   "a non-empty train and validation side", (len(train), len(validation)))
        if train & validation:
            _wrong("E-SPLIT-001", "cell_split/intersection",
                   "zero held-out/train cell-line overlap", sorted(train & validation))
        if set(self.strata) != train | validation:
            _wrong("E-MAP-001", "cell_split/strata",
                   "one stratum per assigned cell line", len(self.strata))
        if not self.allocations:
            _wrong("E-SCHEMA-001", "cell_split/allocations", "at least one stratum", ())
        keys = [item.key for item in self.allocations]
        if keys != sorted(keys):
            _wrong("E-SCHEMA-001", "cell_split/allocations", "ascending stratum order", None)
        if sum(item.n_cells for item in self.allocations) != len(train | validation):
            _wrong("E-REF-001", "cell_split/allocations", "one row per cell line",
                   sum(item.n_cells for item in self.allocations))
        if sum(item.n_validation for item in self.allocations) != len(validation):
            _wrong("E-REF-001", "cell_split/allocations", len(validation),
                   sum(item.n_validation for item in self.allocations))
        object.__setattr__(
            self, "digest_value", stable_digest(self._payload()),
        )

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "seed": self.seed,
            "validation_fraction": self.validation_fraction,
            "strategy": self.strategy,
            "train_ids": list(self.train_ids),
            "validation_ids": list(self.validation_ids),
            "strata": dict(self.strata),
            "allocations": [item.to_dict() for item in self.allocations],
        }

    @property
    def digest(self) -> str:
        return self.digest_value

    @property
    def n_train(self) -> int:
        return len(self.train_ids)

    @property
    def n_validation(self) -> int:
        return len(self.validation_ids)

    @property
    def actual_validation_fraction(self) -> float:
        return self.n_validation / (self.n_train + self.n_validation)

    def to_dict(self) -> dict[str, Any]:
        return self._payload()


@dataclass(frozen=True)
class DrugSplit:
    """Canonical-compound-grouped train/validation drug split."""

    schema: str
    seed: int
    validation_fraction: float
    strategy: str
    train_compounds: tuple[str, ...]
    validation_compounds: tuple[str, ...]
    strata: Mapping[str, str]
    groups: tuple[tuple[str, ...], ...] = ()
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != SPLIT_SCHEMA:
            _wrong("E-SCHEMA-001", "drug_split/schema", SPLIT_SCHEMA, self.schema)
        _integer(self.seed, "drug_split/seed")
        _fraction(self.validation_fraction, "drug_split/validation_fraction")
        if self.strategy != DRUG_SPLIT_STRATEGY:
            _wrong("E-SCHEMA-001", "drug_split/strategy", DRUG_SPLIT_STRATEGY, self.strategy)
        for values, label in (
            (self.train_compounds, "train_compounds"),
            (self.validation_compounds, "validation_compounds"),
        ):
            if values != tuple(sorted(set(values))):
                _wrong("E-SCHEMA-001", f"drug_split/{label}", "sorted unique compounds", values)
        train, validation = set(self.train_compounds), set(self.validation_compounds)
        if not train or not validation:
            _wrong("E-NUM-001", "drug_split/compounds",
                   "a non-empty train and validation side", (len(train), len(validation)))
        if train & validation:
            _wrong("E-SPLIT-001", "drug_split/intersection",
                   "zero held-out/train compound overlap", sorted(train & validation))
        if set(self.strata) != train | validation:
            _wrong("E-MAP-001", "drug_split/strata",
                   "one reporting stratum per compound", len(self.strata))
        seen: set[str] = set()
        for group in self.groups:
            if not isinstance(group, tuple) or not group:
                _wrong("E-SCHEMA-001", "drug_split/groups", "non-empty tuples", group)
            if group != tuple(sorted(set(group))):
                _wrong("E-SCHEMA-001", "drug_split/groups",
                       "sorted unique compound IDs inside a group", group)
            if seen & set(group):
                _wrong("E-SPLIT-001", "drug_split/groups",
                       "a partition of compounds into split groups", sorted(seen & set(group)))
            seen.update(group)
            if set(group) & validation and set(group) & train:
                _wrong(
                    "E-SPLIT-001",
                    "drug_split/groups",
                    "every alias group wholly on one side",
                    sorted(group),
                )
        if seen != train | validation:
            _wrong("E-SPLIT-001", "drug_split/groups",
                   "the groups cover exactly the split compounds", sorted((train | validation) - seen))
        object.__setattr__(self, "digest_value", stable_digest(self._payload()))

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "seed": self.seed,
            "validation_fraction": self.validation_fraction,
            "strategy": self.strategy,
            "train_compounds": list(self.train_compounds),
            "validation_compounds": list(self.validation_compounds),
            "strata": dict(self.strata),
            "groups": [list(group) for group in self.groups],
        }

    @property
    def digest(self) -> str:
        return self.digest_value

    @property
    def n_train(self) -> int:
        return len(self.train_compounds)

    @property
    def n_validation(self) -> int:
        return len(self.validation_compounds)

    @property
    def n_train_groups(self) -> int:
        return sum(1 for group in self.groups if set(group) <= set(self.train_compounds))

    @property
    def n_validation_groups(self) -> int:
        return len(self.groups) - self.n_train_groups

    @property
    def alias_groups(self) -> tuple[tuple[str, ...], ...]:
        return tuple(group for group in self.groups if len(group) > 1)

    @property
    def actual_validation_fraction(self) -> float:
        return self.n_validation / (self.n_train + self.n_validation)

    def to_dict(self) -> dict[str, Any]:
        return self._payload()


def _fraction(value: Any, path: str) -> float:
    number = _number(value, path)
    if not 0.0 < number < 1.0:
        _wrong("E-NUM-001", path, "a value in (0, 1)", value)
    return number


def cell_line_stratum(cell: CellLineRecord) -> str:
    """Declared cell-line stratification key (tissue + six frozen statuses)."""

    ras = _combine_status(cell.gene_status("KRAS"), cell.gene_status("NRAS"))
    return (
        f"tissue={cell.tissue}"
        f"|BRAF={cell.gene_status('BRAF')}"
        f"|RAS={ras}"
        f"|PIK3CA={cell.gene_status('PIK3CA')}"
        f"|RB1={cell.gene_status('RB1')}"
        f"|TP53={cell.gene_status('TP53')}"
    )


def plan_cell_split(
    cells: Sequence[CellLineRecord],
    *,
    seed: int = DEFAULT_SEED,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
) -> CellSplit:
    """Deterministic DepMap-ID-grouped, stratified cell-line split.

    A stratum of one cell line is training-only (it cannot be split without
    breaking the grouped/stratified claim); a larger stratum contributes
    ``max(1, round_half_up(fraction * n))`` validation cell lines, capped at
    ``n - 1``.  The within-stratum order is the SHA-256 score of the seed and
    the DepMap ID, so the split does not depend on input order.
    """

    if not isinstance(cells, Sequence) or not cells:
        _wrong("E-SCHEMA-001", "cell_split/cells", "a non-empty cell-line sequence", None)
    seed = _integer(seed, "cell_split/seed")
    _fraction(validation_fraction, "cell_split/validation_fraction")
    ids = [cell.depmap_id for cell in cells]
    if len(set(ids)) != len(ids):
        _wrong("E-MAP-001", "cell_split/cells", "unique DepMap IDs", None)
    strata: dict[str, list[str]] = defaultdict(list)
    stratum_of: dict[str, str] = {}
    for cell in cells:
        key = cell_line_stratum(cell)
        strata[key].append(cell.depmap_id)
        stratum_of[cell.depmap_id] = key
    train: list[str] = []
    validation: list[str] = []
    allocations: list[StratumAllocation] = []
    for key in sorted(strata):
        members = sorted(
            strata[key],
            key=lambda depmap_id: (_stable_score(seed, "cell_line", depmap_id), depmap_id),
        )
        count = len(members)
        if count == 1:
            n_validation = 0
        else:
            n_validation = min(count - 1, max(1, _round_half_up(validation_fraction * count)))
        validation.extend(members[:n_validation])
        train.extend(members[n_validation:])
        allocations.append(
            StratumAllocation(key=key, n_cells=count, n_validation=n_validation)
        )
    return CellSplit(
        schema=SPLIT_SCHEMA,
        seed=seed,
        validation_fraction=validation_fraction,
        strategy=CELL_SPLIT_STRATEGY,
        train_ids=tuple(sorted(train)),
        validation_ids=tuple(sorted(validation)),
        strata=MappingProxyType(stratum_of),
        allocations=tuple(allocations),
    )


def alias_compound_groups(
    compounds: Sequence[CompoundRecord],
) -> tuple[tuple[str, ...], ...]:
    """Return the alias-aware drug split groups.

    The primary split unit is the canonical chemical entity (Broad ID core).
    When two different cores share one declared display name, they cannot be
    told apart from the frozen identity columns alone; the conservative split
    policy keeps them on one side so a name alias can never leak across folds.
    The group is reported, never silently merged into a compound record.
    """

    by_name: dict[str, list[str]] = defaultdict(list)
    for compound in compounds:
        by_name[compound.name.strip().lower()].append(compound.compound_id)
    parent: dict[str, str] = {item.compound_id: item.compound_id for item in compounds}

    def find(item: str) -> str:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[max(left_root, right_root)] = min(left_root, right_root)

    for ids in by_name.values():
        for other in ids[1:]:
            union(ids[0], other)
    groups: dict[str, list[str]] = defaultdict(list)
    for compound in compounds:
        groups[find(compound.compound_id)].append(compound.compound_id)
    return tuple(tuple(sorted(members)) for _root, members in sorted(groups.items()))


def plan_drug_split(
    compounds: Sequence[CompoundRecord],
    *,
    seed: int = DEFAULT_SEED,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
) -> DrugSplit:
    """Deterministic alias-aware, canonical-compound-grouped drug split.

    Each alias-aware group (usually one compound) is assigned as a whole: all
    aliases, Broad batches, salts, screens and doses of one entity land on one
    side.  Groups are visited in a seeded hash order until the requested
    validation compound count is reached, so the split is independent of input
    order and never leaves an empty side.
    """

    if not isinstance(compounds, Sequence) or not compounds:
        _wrong("E-SCHEMA-001", "drug_split/compounds",
               "a non-empty compound sequence", None)
    seed = _integer(seed, "drug_split/seed")
    _fraction(validation_fraction, "drug_split/validation_fraction")
    ids = [item.compound_id for item in compounds]
    if len(set(ids)) != len(ids):
        _wrong("E-MAP-001", "drug_split/compounds", "unique compound IDs", None)
    if len(ids) < 2:
        _wrong("E-NUM-001", "drug_split/compounds", "at least two compounds", len(ids))
    groups = alias_compound_groups(compounds)
    ordered = sorted(
        groups,
        key=lambda group: (
            _stable_score(seed, "compound_group", "|".join(group)),
            "|".join(group),
        ),
    )
    target = min(len(ids) - 1, max(1, _round_half_up(validation_fraction * len(ids))))
    validation: set[str] = set()
    train: set[str] = set()
    for group in ordered:
        if len(validation) < target and len(validation) + len(group) <= len(ids) - 1:
            validation.update(group)
        else:
            train.update(group)
    if not validation:  # pragma: no cover - only a single all-alias group
        validation.update(ordered[-1])
        train.difference_update(ordered[-1])
    if not train:  # pragma: no cover - defensive
        _wrong("E-NUM-001", "drug_split/train", "at least one training compound", 0)
    strata = {
        item.compound_id: item.moa_class
        for item in sorted(compounds, key=lambda record: record.compound_id)
    }
    return DrugSplit(
        schema=SPLIT_SCHEMA,
        seed=seed,
        validation_fraction=validation_fraction,
        strategy=DRUG_SPLIT_STRATEGY,
        train_compounds=tuple(sorted(train)),
        validation_compounds=tuple(sorted(validation)),
        strata=MappingProxyType(strata),
        groups=tuple(sorted(groups)),
    )


@dataclass(frozen=True)
class SplitPlan:
    """The two declared outer splits plus the zero-intersection guarantee."""

    schema: str
    seed: int
    validation_fraction: float
    cell: CellSplit
    drug: DrugSplit
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != SPLIT_SCHEMA:
            _wrong("E-SCHEMA-001", "splits/schema", SPLIT_SCHEMA, self.schema)
        if not isinstance(self.cell, CellSplit) or not isinstance(self.drug, DrugSplit):
            _wrong("E-SCHEMA-001", "splits/parts", "CellSplit and DrugSplit", None)
        if self.cell.seed != self.seed or self.drug.seed != self.seed:
            _wrong("E-REF-001", "splits/seed", self.seed, (self.cell.seed, self.drug.seed))
        if (
            self.cell.validation_fraction != self.validation_fraction
            or self.drug.validation_fraction != self.validation_fraction
        ):
            _wrong("E-REF-001", "splits/validation_fraction", self.validation_fraction,
                   (self.cell.validation_fraction, self.drug.validation_fraction))
        if self.cell_intersection or self.drug_intersection:
            _wrong("E-SPLIT-001", "splits/intersection",
                   "zero train/validation overlap in both outer splits",
                   {"cell": self.cell_intersection, "drug": self.drug_intersection})
        object.__setattr__(self, "digest_value", stable_digest(self._payload()))

    @property
    def cell_intersection(self) -> int:
        return len(set(self.cell.train_ids) & set(self.cell.validation_ids))

    @property
    def drug_intersection(self) -> int:
        return len(set(self.drug.train_compounds) & set(self.drug.validation_compounds))

    @property
    def digest(self) -> str:
        return self.digest_value

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "seed": self.seed,
            "validation_fraction": self.validation_fraction,
            "cell": self.cell.to_dict(),
            "drug": self.drug.to_dict(),
        }

    def to_dict(self) -> dict[str, Any]:
        return self._payload()


def build_splits(
    cells: Sequence[CellLineRecord],
    compounds: Sequence[CompoundRecord],
    *,
    seed: int = DEFAULT_SEED,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
) -> SplitPlan:
    """Build both outer splits and verify their zero intersections."""

    return SplitPlan(
        schema=SPLIT_SCHEMA,
        seed=seed,
        validation_fraction=validation_fraction,
        cell=plan_cell_split(cells, seed=seed, validation_fraction=validation_fraction),
        drug=plan_drug_split(compounds, seed=seed, validation_fraction=validation_fraction),
    )


# ---------------------------------------------------------------------------
# Dataset assembly


@dataclass(frozen=True)
class StageODataset:
    """Frozen O-1 dataset: cells, compounds, long response table and splits."""

    schema: str
    snapshot_id: str
    provenance: Provenance
    cells: tuple[CellLineRecord, ...]
    compounds: tuple[CompoundRecord, ...]
    table: ResponseLongTable
    splits: SplitPlan
    audit: Mapping[str, Any]
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != DATASET_SCHEMA:
            _wrong("E-SCHEMA-001", "dataset/schema", DATASET_SCHEMA, self.schema)
        _text(self.snapshot_id, "dataset/snapshot_id")
        if not isinstance(self.provenance, Provenance):
            _wrong("E-SCHEMA-001", "dataset/provenance", "a Provenance", None)
        if not self.cells or not self.compounds:
            _wrong("E-SCHEMA-001", "dataset/content", "cells and compounds", None)
        cell_ids = tuple(item.depmap_id for item in self.cells)
        if cell_ids != tuple(sorted(cell_ids)):
            _wrong("E-SCHEMA-001", "dataset/cells", "ascending DepMap ID order", None)
        compound_ids = tuple(item.compound_id for item in self.compounds)
        if compound_ids != tuple(sorted(compound_ids)):
            _wrong("E-SCHEMA-001", "dataset/compounds", "ascending compound order", None)
        if self.table.cell_ids != cell_ids:
            _wrong("E-REF-001", "dataset/table/cell_ids", cell_ids, self.table.cell_ids)
        if set(self.table.compound_ids) != set(compound_ids):
            _wrong("E-REF-001", "dataset/table/compound_ids",
                   list(compound_ids), list(self.table.compound_ids))
        if set(self.splits.cell.train_ids) | set(self.splits.cell.validation_ids) != set(cell_ids):
            _wrong("E-REF-001", "dataset/splits/cell",
                   "every dataset cell line in exactly one fold", None)
        if (set(self.splits.drug.train_compounds) | set(self.splits.drug.validation_compounds)
                != set(compound_ids)):
            _wrong("E-REF-001", "dataset/splits/drug",
                   "every dataset compound in exactly one fold", None)
        if not isinstance(self.audit, Mapping):
            _wrong("E-SCHEMA-001", "dataset/audit", "a mapping of audit counts", None)
        object.__setattr__(
            self, "digest_value", stable_digest(
                {
                    "schema": self.schema,
                    "snapshot_id": self.snapshot_id,
                    "provenance": self.provenance.to_dict(),
                    "cells": [item.to_dict() for item in self.cells],
                    "compounds": [item.to_dict() for item in self.compounds],
                    "table": self.table.to_dict(),
                    "splits": self.splits.to_dict(),
                    "audit": dict(self.audit),
                }
            ),
        )

    @property
    def digest(self) -> str:
        return self.digest_value

    @property
    def n_cells(self) -> int:
        return len(self.cells)

    @property
    def n_compounds(self) -> int:
        return len(self.compounds)

    @property
    def n_conditions(self) -> int:
        return len(self.table.conditions)

    def cell_map(self) -> Mapping[str, CellLineRecord]:
        return MappingProxyType({item.depmap_id: item for item in self.cells})

    def compound_map(self) -> Mapping[str, CompoundRecord]:
        return MappingProxyType({item.compound_id: item for item in self.compounds})

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "snapshot_id": self.snapshot_id,
            "provenance": self.provenance.to_dict(),
            "cells": [item.to_dict() for item in self.cells],
            "compounds": [item.to_dict() for item in self.compounds],
            "table": self.table.to_dict(),
            "splits": self.splits.to_dict(),
            "audit": dict(self.audit),
            "digest": self.digest,
        }


def audit_dataset(dataset: StageODataset) -> dict[str, Any]:
    """Return the JSON-serializable audit counts of a loaded dataset."""

    if not isinstance(dataset, StageODataset):
        _wrong("E-SCHEMA-001", "audit/dataset", "a StageODataset", type(dataset).__name__)
    return json.loads(json.dumps(dict(dataset.audit), sort_keys=True))


# ---------------------------------------------------------------------------
# Build pipeline


def _resolve_root(root: str | Path, *, allow_repository_path: bool) -> Path:
    text = str(root)
    if "://" in text or text.startswith(("http:", "https:", "ftp:", "s3:", "gs:")):
        _wrong(
            "E-SCHEMA-001",
            "load/root",
            "a local filesystem directory (no network URL)",
            text,
            remedy="Stage O-1 loaders are offline-only and never fetch a URL.",
        )
    resolved = Path(text).expanduser().resolve()
    if not resolved.is_dir():
        _wrong("E-REF-001", "load/root", "an existing local data directory", text)
    if not allow_repository_path:
        repository = REPO_ROOT.resolve()
        if resolved == repository or repository in resolved.parents:
            _wrong(
                "E-SCHEMA-001",
                "load/root",
                "a local-only directory outside the repository",
                text,
                remedy=(
                    "Real PRISM/DepMap bytes are local-only and never committed; "
                    "the committed synthetic fixture uses load_fixture_dataset()."
                ),
            )
    return resolved


def _source_file(
    role: str,
    path: Path,
    *,
    relative_to: Path,
    rows: int | None = None,
    columns: int | None = None,
) -> SourceFile:
    try:
        relative = path.relative_to(relative_to).as_posix()
    except ValueError:  # pragma: no cover - both paths derive from the root
        relative = path.name
    return SourceFile(
        role=role,
        path=relative,
        bytes=path.stat().st_size,
        sha256=_sha256_path(path),
        rows=rows,
        columns=columns,
    )


def _audit_float(value: float | None) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return round(float(value), 6)


def _load_inputs(
    root: Path,
) -> tuple[
    MatrixTable,
    TreatmentTable,
    CellLineInfoTable,
    SampleInfoTable,
    ExpressionTable,
    MutationTable,
]:
    prism_dir = root / "prism"
    depmap_dir = root / "depmap"
    for directory, label in ((prism_dir, "prism"), (depmap_dir, "depmap")):
        if not directory.is_dir():
            _wrong("E-REF-001", f"load/{label}_directory",
                   "an existing PRISM/DepMap subdirectory", str(directory))
    matrix_path = prism_dir / MATRIX_FILENAME
    treatment_path = prism_dir / TREATMENT_FILENAME
    cell_line_path = prism_dir / CELL_LINE_FILENAME
    sample_path = depmap_dir / SAMPLE_INFO_FILENAME
    expression_path = depmap_dir / EXPRESSION_FILENAME
    mutations_path = depmap_dir / MUTATIONS_FILENAME
    return (
        load_lfc_matrix(matrix_path),
        load_treatment_info(treatment_path),
        load_cell_line_info(cell_line_path),
        load_sample_info(sample_path),
        load_expression(expression_path),
        load_mutations(mutations_path),
    )


def _build_dataset(
    root: Path,
    *,
    real_data: bool,
    seed: int,
    validation_fraction: float,
) -> StageODataset:
    matrix, treatment, cell_info, sample_info, expression, mutations = _load_inputs(root)
    treatment_by_column = treatment.by_column
    cell_by_row = cell_info.by_row
    cell_by_depmap = cell_info.by_depmap

    # -- matrix rows: identity, STR pass and unused/control barcodes --------
    cell_reasons: Counter = Counter()
    cell_reasons_points: Counter = Counter()
    row_positions: dict[str, int] = {}
    row_depmap: dict[int, str] = {}
    total_columns = len(matrix.column_names)
    for position, row_name in enumerate(matrix.row_names):
        reason: str | None = None
        depmap_id: str | None = None
        if not _DEPMAP_ID.fullmatch(row_name):
            reason = (
                "failed_str_profiling"
                if "FAILED_STR" in row_name.upper()
                else "control_barcode"
            )
        else:
            depmap_id = row_name
            record = cell_by_row.get(row_name) or cell_by_depmap.get(row_name)
            if record is None:
                reason = "missing_cell_line_info"
            elif record.depmap_id is None:
                reason = "missing_depmap_id"
            elif record.depmap_id != row_name:
                reason = "ambiguous_identity"
            elif record.passed_str_profiling is None:
                reason = "ambiguous_str_profiling"
            elif record.passed_str_profiling is False:
                reason = "failed_str_profiling"
        if reason is not None:
            cell_reasons[reason] += 1
            cell_reasons_points[reason] += total_columns
            continue
        assert depmap_id is not None
        row_positions[depmap_id] = position
        row_depmap[position] = depmap_id
    if not row_positions:
        _wrong("E-REF-001", "load/cell_rows", "at least one included cell line", 0)

    # -- matrix columns: treatment join and dose validity -------------------
    column_reasons: Counter = Counter()
    column_reasons_points: Counter = Counter()
    valid_columns_by_key: dict[tuple[str, str, float], list[int]] = defaultdict(list)
    included_rows = len(row_positions)
    for index, column_name in enumerate(matrix.column_names):
        record = treatment_by_column.get(column_name)
        reason: str | None = None
        if record is None:
            reason = "missing_treatment_info"
        elif record.dose_status is not None:
            reason = record.dose_status
        elif record.compound_id is None:  # pragma: no cover - dose guard above
            reason = "control_barcode"
        if reason is not None:
            column_reasons[reason] += 1
            column_reasons_points[reason] += included_rows
            continue
        assert record.compound_id is not None and record.dose_uM is not None
        key = (record.compound_id, record.screen_id, record.dose_uM)
        valid_columns_by_key[key].append(index)
    if not valid_columns_by_key:
        _wrong("E-REF-001", "load/columns", "at least one valid treatment column", 0)

    ordered_row_positions = sorted(row_positions.values(), key=lambda pos: row_depmap[pos])
    valid_cells = [row_depmap[pos] for pos in ordered_row_positions]
    all_valid_columns = [index for indices in valid_columns_by_key.values() for index in indices]
    valid_column_positions = {index: position for position, index in enumerate(all_valid_columns)}
    submatrix = matrix.values[np.ix_(ordered_row_positions, all_valid_columns)]

    # -- cells without any observation under the included columns -----------
    observed_per_row = np.isfinite(submatrix).sum(axis=1)
    keep_row = observed_per_row > 0
    cell_no_observation = int((~keep_row).sum())
    if cell_no_observation:
        cell_reasons["no_observation"] += cell_no_observation
        # The dropped rows are not charged an additional point count: their
        # missing points are already the NA cells the audit reports later.
    keep_rows_indices = np.nonzero(keep_row)[0]
    kept_depmap_ids = [valid_cells[int(index)] for index in keep_rows_indices]
    if not kept_depmap_ids:
        _wrong("E-REF-001", "load/cells", "at least one cell line with an observation", 0)
    submatrix = submatrix[keep_rows_indices, :]

    # -- collapse replicate matrix columns onto canonical conditions --------
    condition_keys = sorted(valid_columns_by_key)
    collapsed = np.full((len(kept_depmap_ids), len(condition_keys)), np.nan, dtype=np.float64)
    within_group_spreads: list[float] = []
    parallel_conditions = 0
    parallel_columns = 0
    for column, key in enumerate(condition_keys):
        indices = valid_columns_by_key[key]
        block = submatrix[
            :, [valid_column_positions[index] for index in indices]
        ]
        if block.shape[1] == 1:
            collapsed[:, column] = block[:, 0]
            continue
        parallel_conditions += 1
        parallel_columns += block.shape[1]
        finite = np.isfinite(block)
        counts = finite.sum(axis=1)
        multiple = counts >= 2
        if multiple.any():
            rows = np.nonzero(multiple)[0]
            values = block[rows]
            masked = np.where(np.isfinite(values), values, np.nan)
            spread = np.nanmax(masked, axis=1) - np.nanmin(masked, axis=1)
            within_group_spreads.extend(float(item) for item in spread)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            collapsed[:, column] = np.nanmedian(block, axis=1)

    # -- empty conditions (no observed cell) are excluded -------------------
    condition_observed = np.isfinite(collapsed).sum(axis=0)
    keep_condition = condition_observed > 0
    empty_conditions = int((~keep_condition).sum())
    keep_condition_indices = np.nonzero(keep_condition)[0]
    collapsed = collapsed[:, keep_condition_indices]
    kept_condition_keys = [condition_keys[int(index)] for index in keep_condition_indices]
    if not kept_condition_keys:
        _wrong("E-REF-001", "load/conditions", "at least one condition with data", 0)

    # Re-filter cells against the retained conditions (an empty-condition
    # removal cannot create an empty cell, but the guard is kept explicit).
    observed_after = np.isfinite(collapsed).sum(axis=1)
    if (observed_after == 0).any():
        _wrong("E-REF-001", "load/cells", "a cell line with no observation", None)

    # -- condition and compound provenance ---------------------------------
    conditions = tuple(
        _condition_record(
            key,
            valid_columns_by_key[key],
            treatment_by_column,
            matrix.column_names,
        )
        for key in kept_condition_keys
    )
    collapsed_columns = int(len(all_valid_columns) - len(condition_keys))
    broad_id_names = {item.broad_id: item.name for item in treatment.records}
    compounds = _compound_records(conditions, broad_id_names)
    if not compounds:
        _wrong("E-REF-001", "load/compounds", "at least one compound with data", 0)

    # -- cell records: mutation statuses and expression --------------------
    statuses, _variant_counts = gene_statuses_from_mutations(mutations, kept_depmap_ids)
    expression_by_cell = {
        depmap_id: {
            gene: expression.lookup(depmap_id, gene)
            for gene in EXPRESSION_GENES
        }
        for depmap_id in expression.cell_ids
    }
    cell_records = tuple(
        _cell_record(
            depmap_id,
            cell_info,
            sample_info,
            statuses[depmap_id],
            expression_by_cell,
        )
        for depmap_id in sorted(kept_depmap_ids)
    )
    if tuple(record.depmap_id for record in cell_records) != tuple(sorted(kept_depmap_ids)):
        _wrong("E-REF-001", "load/cells", "sorted cell records", None)
    # Reorder the dense matrix rows to the sorted cell order.
    order = np.argsort(np.asarray(kept_depmap_ids), kind="stable")
    sorted_depmap_ids = [kept_depmap_ids[int(index)] for index in order]
    long_values = collapsed[order, :]

    table = ResponseLongTable(
        schema=LONG_TABLE_SCHEMA,
        cell_ids=tuple(sorted_depmap_ids),
        conditions=conditions,
        values=long_values,
    )
    splits = build_splits(
        cell_records,
        compounds,
        seed=seed,
        validation_fraction=validation_fraction,
    )
    provenance = _provenance(
        root, matrix, treatment, cell_info, sample_info, expression, mutations,
        real_data=real_data,
    )
    audit = _build_audit(
        provenance=provenance,
        matrix=matrix,
        treatment=treatment,
        cell_info=cell_info,
        sample_info=sample_info,
        expression=expression,
        mutations=mutations,
        cell_reasons=cell_reasons,
        cell_reasons_points=cell_reasons_points,
        cell_included=len(cell_records),
        cell_no_observation=cell_no_observation,
        column_reasons=column_reasons,
        column_reasons_points=column_reasons_points,
        column_included=len(all_valid_columns),
        column_condition_count=len(kept_condition_keys),
        collapsed_columns=collapsed_columns,
        parallel_conditions=parallel_conditions,
        parallel_columns=parallel_columns,
        within_group_spreads=within_group_spreads,
        empty_conditions=empty_conditions,
        cells=cell_records,
        compounds=compounds,
        table=table,
        splits=splits,
    )
    return StageODataset(
        schema=DATASET_SCHEMA,
        snapshot_id=SNAPSHOT_ID,
        provenance=provenance,
        cells=cell_records,
        compounds=compounds,
        table=table,
        splits=splits,
        audit=audit,
    )


def _condition_record(
    key: tuple[str, str, float],
    column_indices: Sequence[int],
    treatment_by_column: Mapping[str, TreatmentRecord],
    matrix_columns: Sequence[str],
) -> DrugCondition:
    compound_id, screen_id, dose_uM = key
    records = [
        treatment_by_column[matrix_columns[index]] for index in column_indices
    ]
    broad_ids = tuple(sorted({item.broad_id for item in records}))
    plates = tuple(sorted({item.compound_plate for item in records}))
    moas = sorted({item.moa for item in records if item.moa is not None})
    if not moas:
        moa: str | None = None
    elif len(moas) == 1:
        moa = moas[0]
    else:
        moa = None
    targets = tuple(sorted({gene for item in records for gene in item.targets}))
    return DrugCondition(
        compound_id=compound_id,
        screen_id=screen_id,
        dose_uM=float(dose_uM),
        broad_ids=broad_ids,
        compound_plates=plates,
        moa=moa,
        moa_class=_moa_class(moa),
        targets=targets,
        is_redo=screen_id == REDO_SCREEN_ID,
        column_count=len(column_indices),
    )


def _compound_records(
    conditions: Sequence[DrugCondition],
    broad_id_names: Mapping[str, str],
) -> tuple[CompoundRecord, ...]:
    by_compound: dict[str, list[DrugCondition]] = defaultdict(list)
    for condition in conditions:
        by_compound[condition.compound_id].append(condition)
    records: list[CompoundRecord] = []
    for compound_id in sorted(by_compound):
        group = by_compound[compound_id]
        broad_id_set = {broad_id for item in group for broad_id in item.broad_ids}
        names = {broad_id_names[broad_id] for broad_id in broad_id_set}
        batches: set[str] = set()
        salts: set[str] = set()
        lots: set[str] = set()
        for broad_id in broad_id_set:
            _, batch, salt, lot = split_broad_id(broad_id)
            batches.add(batch)
            salts.add(salt)
            lots.add(lot)
        moas = {item.moa for item in group if item.moa is not None}
        moa_values = sorted(moas)
        moa = moa_values[0] if len(moa_values) == 1 else None
        canonical_names = tuple(sorted(names))
        records.append(
            CompoundRecord(
                compound_id=compound_id,
                name=canonical_names[0],
                names=canonical_names,
                broad_ids=tuple(sorted(broad_id_set)),
                batches=tuple(sorted(batches)),
                salts=tuple(sorted(salts)),
                lots=tuple(sorted(lots)),
                screens=tuple(sorted({item.screen_id for item in group})),
                moa=moa,
                moa_class=_moa_class(moa),
                targets=tuple(sorted({gene for item in group for gene in item.targets})),
                condition_count=len(group),
                is_redo=any(item.is_redo for item in group),
            )
        )
    return tuple(records)


def _cell_record(
    depmap_id: str,
    cell_info: CellLineInfoTable,
    sample_info: SampleInfoTable,
    statuses: Mapping[str, str],
    expression_by_cell: Mapping[str, Mapping[str, float | None]],
) -> CellLineRecord:
    info = cell_info.by_depmap[depmap_id]
    sample = sample_info.by_depmap.get(depmap_id)
    tissue_candidates = [
        info.primary_tissue,
        info.secondary_tissue,
        info.tertiary_tissue,
        None if sample is None else sample.lineage,
    ]
    tissue = next(
        (value for value in tissue_candidates if value), "unknown"
    )
    lineage = (
        sample.lineage
        or (sample.disease if sample is not None else None)
        or tissue
    )
    expression_values = expression_by_cell.get(depmap_id)
    expression_missing = expression_values is None
    clean_expression: dict[str, float | None] = {}
    for gene in EXPRESSION_GENES:
        value = None if expression_values is None else expression_values.get(gene)
        if value is None:
            clean_expression[gene] = None
        else:
            number = float(value)
            clean_expression[gene] = None if math.isnan(number) else number
    return CellLineRecord(
        depmap_id=depmap_id,
        ccle_name=info.ccle_name or (sample.ccle_name if sample else None) or depmap_id.replace("-", "_"),
        tissue=tissue,
        sample_lineage=lineage,
        gene_statuses={gene: statuses[gene] for gene in STATE_GENES},
        expression={gene: clean_expression[gene] for gene in STATE_GENES},
        expression_available=not expression_missing,
        mutation_coverage_known=False,
    )


def _provenance(
    root: Path,
    matrix: MatrixTable,
    treatment: TreatmentTable,
    cell_info: CellLineInfoTable,
    sample_info: SampleInfoTable,
    expression: ExpressionTable,
    mutations: MutationTable,
    *,
    real_data: bool,
) -> Provenance:
    prism_dir = root / "prism"
    depmap_dir = root / "depmap"
    files = [
        _source_file(
            "depmap_expression", depmap_dir / EXPRESSION_FILENAME, relative_to=root,
            rows=len(expression.cell_ids), columns=expression.file_columns,
        ),
        _source_file(
            "depmap_mutations", depmap_dir / MUTATIONS_FILENAME, relative_to=root,
            rows=mutations.rows_scanned, columns=len(MUTATION_COLUMNS),
        ),
        _source_file(
            "depmap_sample_info", depmap_dir / SAMPLE_INFO_FILENAME, relative_to=root,
            rows=sample_info.row_count, columns=len(SAMPLE_INFO_COLUMNS),
        ),
        _source_file(
            "prism_cell_line_info", prism_dir / CELL_LINE_FILENAME, relative_to=root,
            rows=cell_info.row_count, columns=len(CELL_LINE_COLUMNS),
        ),
        _source_file(
            "prism_logfold_change", prism_dir / MATRIX_FILENAME, relative_to=root,
            rows=len(matrix.row_names), columns=len(matrix.column_names) + 1,
        ),
        _source_file(
            "prism_treatment_info", prism_dir / TREATMENT_FILENAME, relative_to=root,
            rows=treatment.row_count, columns=len(TREATMENT_COLUMNS),
        ),
    ]
    prism_readme = prism_dir / PRISM_README_FILENAME
    depmap_readme = depmap_dir / DEPMAP_README_FILENAME
    if prism_readme.is_file():
        files.append(_source_file("prism_readme", prism_readme, relative_to=root))
    if depmap_readme.is_file():
        files.append(_source_file("depmap_readme", depmap_readme, relative_to=root))
    files.sort(key=lambda item: item.role)
    release_note = _latest_release_note(prism_readme, "prism_readme")
    notes = [
        "Matrix columns join the treatment annotation by column_name; the dose "
        "is never parsed from the column-name text.",
        f"Screen selection policy: {SCREEN_SELECTION_POLICY}.",
        "The long table median-collapses replicate matrix columns that share a "
        "canonical (compound_id, screen_id, dose_uM) key and records the "
        "contributing Broad IDs and compound plates.",
        "Missing values stay NA/NaN; they are never zero-filled.",
        "A mutation-table absence is NO_RECORD, not wild type; 19Q4 has no "
        "per-gene coverage table, so mutation_coverage_known is False.",
        "CCLE_expression is already log-scale (log2(TPM+1)); no second "
        "logarithm and no per-cell renormalisation is applied here.",
        "Copy-number interpretation and scaffold-level drug-split sensitivity "
        "are outside O-1 and are not claimed.",
    ]
    if release_note:
        notes.append(f"PRISM readme first line: {release_note}")
    return Provenance(
        schema=PROVENANCE_SCHEMA,
        snapshot_id=SNAPSHOT_ID,
        snapshot_date=SNAPSHOT_DATE,
        release=SNAPSHOT_RELEASE,
        reader_version=READER_VERSION,
        real_data=real_data,
        network_used=False,
        license_id="CC-BY-4.0" if real_data else "CC0-1.0",
        license_uri=(
            "https://creativecommons.org/licenses/by/4.0/"
            if real_data
            else "https://creativecommons.org/publicdomain/zero/1.0/"
        ),
        files=tuple(files),
        notes=tuple(notes),
    )


def _count_mapping(counter: Mapping[str, int]) -> dict[str, int]:
    return {str(key): int(counter[key]) for key in sorted(counter) if counter[key]}


def _build_audit(
    *,
    provenance: Provenance,
    matrix: MatrixTable,
    treatment: TreatmentTable,
    cell_info: CellLineInfoTable,
    sample_info: SampleInfoTable,
    expression: ExpressionTable,
    mutations: MutationTable,
    cell_reasons: Counter,
    cell_reasons_points: Counter,
    cell_included: int,
    cell_no_observation: int,
    column_reasons: Counter,
    column_reasons_points: Counter,
    column_included: int,
    column_condition_count: int,
    collapsed_columns: int,
    parallel_conditions: int,
    parallel_columns: int,
    within_group_spreads: Sequence[float],
    empty_conditions: int,
    cells: Sequence[CellLineRecord],
    compounds: Sequence[CompoundRecord],
    table: ResponseLongTable,
    splits: SplitPlan,
) -> dict[str, Any]:
    matrix_rows = len(matrix.row_names)
    matrix_columns = len(matrix.column_names)
    treatment_column_names = set(treatment.by_column)
    matrix_column_names = set(matrix.column_names)
    tissue_counts = Counter(cell.tissue for cell in cells)
    status_counts = {
        gene: Counter(cell.gene_statuses[gene] for cell in cells)
        for gene in STATE_GENES
    }
    variant_cells = {
        gene: sum(1 for cell in cells if cell.gene_statuses[gene] != NO_RECORD)
        for gene in STATE_GENES
    }
    expression_missing = sum(
        1 for cell in cells for gene in STATE_GENES if cell.expression[gene] is None
    )
    screen_conditions = Counter(item.screen_id for item in table.conditions)
    screen_compounds: dict[str, set[str]] = defaultdict(set)
    for item in table.conditions:
        screen_compounds[item.screen_id].add(item.compound_id)
    compound_names: dict[str, list[str]] = defaultdict(list)
    for compound in compounds:
        compound_names[compound.name].append(compound.compound_id)
    alias_groups = {
        name: sorted(ids) for name, ids in sorted(compound_names.items()) if len(ids) > 1
    }
    multi_broad = sum(1 for item in compounds if len(item.broad_ids) > 1)
    missing_moa = sum(1 for item in compounds if item.moa is None)
    spreads = [item for item in within_group_spreads if math.isfinite(item)]
    spread_summary = {
        "median_absolute_within_group_spread": _audit_float(
            float(np.median(spreads)) if spreads else None
        ),
        "max_absolute_within_group_spread": _audit_float(
            float(max(spreads)) if spreads else None
        ),
        "spread_cells": len(spreads),
    }
    observed = table.observed_count
    row_count = table.row_count
    cell_train, cell_validation = set(splits.cell.train_ids), set(splits.cell.validation_ids)
    compound_train = set(splits.drug.train_compounds)
    compound_validation = set(splits.drug.validation_compounds)
    finite = np.isfinite(table.values)
    train_row_mask = np.array([cid in cell_train for cid in table.cell_ids])
    validation_row_mask = ~train_row_mask
    validation_columns = np.array(
        [item.compound_id in compound_validation for item in table.conditions]
    )
    train_columns = ~validation_columns
    cell_split_observations = {
        "train_observations": int(finite[train_row_mask, :].sum()),
        "validation_observations": int(finite[validation_row_mask, :].sum()),
    }
    drug_split_observations = {
        "train_observations": int(finite[:, train_columns].sum()),
        "validation_observations": int(finite[:, validation_columns].sum()),
    }
    cell_moa = {item.compound_id: item.moa_class for item in compounds}
    drug_moa_distribution = {
        role: _count_mapping(Counter(
            cell_moa[item] for item in sorted(group)
        ))
        for role, group in (
            (TRAIN, splits.drug.train_compounds),
            (VALIDATION, splits.drug.validation_compounds),
        )
    }
    cell_split = {
        "strategy": splits.cell.strategy,
        "seed": splits.cell.seed,
        "validation_fraction": splits.cell.validation_fraction,
        "actual_validation_fraction": round(splits.cell.actual_validation_fraction, 6),
        "train_cells": splits.cell.n_train,
        "validation_cells": splits.cell.n_validation,
        "train_observations": cell_split_observations["train_observations"],
        "validation_observations": cell_split_observations["validation_observations"],
        "intersection": splits.cell_intersection,
        "strata": len(splits.cell.allocations),
        "single_cell_strata": sum(
            1 for item in splits.cell.allocations if item.n_cells == 1
        ),
        "allocations": [item.to_dict() for item in splits.cell.allocations],
    }
    drug_split = {
        "strategy": splits.drug.strategy,
        "seed": splits.drug.seed,
        "validation_fraction": splits.drug.validation_fraction,
        "actual_validation_fraction": round(splits.drug.actual_validation_fraction, 6),
        "train_compounds": splits.drug.n_train,
        "validation_compounds": splits.drug.n_validation,
        "train_groups": splits.drug.n_train_groups,
        "validation_groups": splits.drug.n_validation_groups,
        "alias_groups": [list(group) for group in splits.drug.alias_groups],
        "alias_merged_compounds": sum(len(group) for group in splits.drug.alias_groups),
        "train_conditions": int(train_columns.sum()),
        "validation_conditions": int(validation_columns.sum()),
        "train_observations": drug_split_observations["train_observations"],
        "validation_observations": drug_split_observations["validation_observations"],
        "intersection": splits.drug_intersection,
        "moa_distribution": drug_moa_distribution,
    }
    return {
        "schema": AUDIT_SCHEMA,
        "snapshot_id": SNAPSHOT_ID,
        "snapshot_date": SNAPSHOT_DATE,
        "reader_version": READER_VERSION,
        "matrix": {
            "rows": matrix_rows,
            "columns": matrix_columns,
            "points": matrix_rows * matrix_columns,
            "missing_values": matrix.missing_count,
            "nonfinite_values": matrix.nonfinite_count,
        },
        "cell_rows": {
            "total": matrix_rows,
            "excluded": _count_mapping(cell_reasons),
            "excluded_total": int(sum(cell_reasons.values())),
            "excluded_points": _count_mapping(cell_reasons_points),
            "included": cell_included,
            "no_observation": cell_no_observation,
        },
        "treatment_columns": {
            "total": treatment.row_count,
            "excluded": _count_mapping(column_reasons),
            "excluded_total": int(sum(column_reasons.values())),
            "excluded_points": _count_mapping(column_reasons_points),
            "included": column_included,
            "absent_from_matrix": int(
                len(treatment_column_names - matrix_column_names)
            ),
            "matrix_columns_without_treatment": int(
                len(matrix_column_names - treatment_column_names)
            ),
        },
        "conditions": {
            "included_columns": column_included,
            "conditions": column_condition_count,
            "collapsed_columns": collapsed_columns,
            "parallel_measurement_conditions": parallel_conditions,
            "parallel_measurement_columns": parallel_columns,
            "empty_conditions": empty_conditions,
            **spread_summary,
        },
        "observations": {
            "long_rows": row_count,
            "observed": observed,
            "missing": table.missing_count,
            "missing_fraction": round(table.missing_count / row_count, 6) if row_count else None,
        },
        "cells": {
            "included": len(cells),
            "by_tissue": _count_mapping(tissue_counts),
            "by_gene_status": {
                gene: _count_mapping(status_counts[gene]) for gene in STATE_GENES
            },
            "cells_with_state_variant": variant_cells,
            "expression_available": sum(1 for cell in cells if cell.expression_available),
            "expression_missing_values": expression_missing,
            "mutation_coverage_known": False,
        },
        "compounds": {
            "included": len(compounds),
            "broad_ids": int(sum(len(item.broad_ids) for item in compounds)),
            "multi_broad_compounds": multi_broad,
            "with_moa": len(compounds) - missing_moa,
            "missing_moa": missing_moa,
            "redo_compounds": sum(1 for item in compounds if item.is_redo),
            "name_alias_groups": alias_groups,
        },
        "screens": {
            "conditions": _count_mapping(screen_conditions),
            "compounds": {
                screen: len(ids) for screen, ids in sorted(screen_compounds.items())
            },
            "redo_conditions": sum(1 for item in table.conditions if item.is_redo),
            "priority": list(SCREEN_PRIORITY),
            "selection_policy": SCREEN_SELECTION_POLICY,
        },
        "splits": {
            "seed": splits.seed,
            "validation_fraction": splits.validation_fraction,
            "cell": cell_split,
            "drug": drug_split,
        },
        "expression": {
            "cells_in_file": len(expression.cell_ids),
            "genes": list(EXPRESSION_GENES),
            "missing_values": expression.missing_count,
        },
        "mutations": {
            "rows_scanned": mutations.rows_scanned,
            "state_gene_rows": mutations.gene_rows,
            "distinct_cell_lines": len({item.depmap_id for item in mutations.records}),
        },
        "cell_line_info": {
            "rows": cell_info.row_count,
            "rows_not_in_matrix": int(
                len(set(cell_info.by_row) - set(matrix.row_names))
            ),
        },
        "sample_info": {"rows": sample_info.row_count},
        "input_files": {
            item.role: {
                "path": item.path,
                "bytes": item.bytes,
                "sha256": item.sha256,
                "rows": item.rows,
                "columns": item.columns,
            }
            for item in provenance.files
        },
    }


# ---------------------------------------------------------------------------
# Public loaders


def load_dataset(
    root: str | Path,
    *,
    real_data: bool = True,
    allow_repository_path: bool = False,
    seed: int = DEFAULT_SEED,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
) -> StageODataset:
    """Load a local PRISM/DepMap snapshot and build the O-1 dataset.

    ``real_data=False`` is reserved for the self-authored synthetic fixture;
    the default refuses repository paths because real PRISM/DepMap bytes are
    never committed.  No loader opens a network connection.
    """

    resolved = _resolve_root(root, allow_repository_path=allow_repository_path)
    seed = _integer(seed, "load/seed")
    _fraction(validation_fraction, "load/validation_fraction")
    return _build_dataset(
        resolved,
        real_data=real_data,
        seed=seed,
        validation_fraction=validation_fraction,
    )


def load_real_dataset(
    data_dir: str | Path,
    *,
    seed: int = DEFAULT_SEED,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
) -> StageODataset:
    """Load the local-only real PRISM/DepMap directory (offline, no writes)."""

    return load_dataset(
        data_dir,
        real_data=True,
        allow_repository_path=False,
        seed=seed,
        validation_fraction=validation_fraction,
    )


def load_fixture_dataset(root: str | Path | None = None) -> StageODataset:
    """Load the committed self-authored synthetic O-1 fixture."""

    target = FIXTURE_ROOT if root is None else Path(root)
    return load_dataset(
        target,
        real_data=False,
        allow_repository_path=True,
    )


def build_long_table(
    root: str | Path,
    *,
    real_data: bool = True,
    allow_repository_path: bool = False,
    seed: int = DEFAULT_SEED,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
) -> ResponseLongTable:
    """Load a dataset and return only its frozen long response table."""

    return load_dataset(
        root,
        real_data=real_data,
        allow_repository_path=allow_repository_path,
        seed=seed,
        validation_fraction=validation_fraction,
    ).table


# ---------------------------------------------------------------------------
# Synthetic fixture (self-authored CC0; no PRISM/DepMap bytes)


FIXTURE_ID = "stage_o_data_synthetic"
FIXTURE_VERSION = "1.0.0"
CREATED_AT = SNAPSHOT_DATE
FIXTURE_LICENSE_ID = "CC0-1.0"
FIXTURE_LICENSE_URI = "https://creativecommons.org/publicdomain/zero/1.0/"
FIXTURE_ATTRIBUTION = (
    "Self-authored deterministic synthetic Stage O-1 PRISM/DepMap-schema "
    "fixture. No PRISM or DepMap data bytes are included or redistributed; "
    "cell-line, DepMap, compound and gene identifiers are synthetic "
    "placeholders or public nomenclature."
)
FIXTURE_MANIFEST_NAME = "manifest.json"
FIXTURE_README_NAME = "README.md"

#: Synthetic cell lines: (depmap_id, ccle_name, tissue, disease).
_FIXTURE_CELLS: tuple[tuple[str, str, str, str], ...] = (
    ("ACH-900001", "SYN_LUNG_01", "lung", "synthetic lung carcinoma"),
    ("ACH-900002", "SYN_LUNG_02", "lung", "synthetic lung carcinoma"),
    ("ACH-900003", "SYN_LUNG_03", "lung", "synthetic lung carcinoma"),
    ("ACH-900004", "SYN_LUNG_04", "lung", "synthetic lung carcinoma"),
    ("ACH-900005", "SYN_SKIN_01", "skin", "synthetic melanoma"),
    ("ACH-900006", "SYN_SKIN_02", "skin", "synthetic melanoma"),
    ("ACH-900007", "SYN_SKIN_03", "skin", "synthetic melanoma"),
    ("ACH-900008", "SYN_COLON_01", "colorectal", "synthetic colorectal carcinoma"),
    ("ACH-900009", "SYN_COLON_02", "colorectal", "synthetic colorectal carcinoma"),
    ("ACH-900010", "SYN_LUNG_05", "lung", "synthetic lung carcinoma"),
    ("ACH-900011", "SYN_LUNG_06", "lung", "synthetic lung carcinoma"),
    ("ACH-900012", "SYN_PANCREAS_01", "pancreas", "synthetic pancreatic carcinoma"),
    ("ACH-900013", "SYN_PANCREAS_02", "pancreas", "synthetic pancreatic carcinoma"),
    ("ACH-900014", "SYN_OVARY_01", "ovary", "synthetic ovarian carcinoma"),
    ("ACH-900015", "SYN_CNS_01", "central_nervous_system", "synthetic glioma"),
    ("ACH-900016", "SYN_BREAST_01", "breast", "synthetic breast carcinoma"),
    ("ACH-900017", "SYN_LUNG_07", "lung", "synthetic lung carcinoma"),
    ("ACH-900018", "SYN_COLON_03", "colorectal", "synthetic colorectal carcinoma"),
    ("ACH-900019", "SYN_LUNG_08", "lung", "synthetic lung carcinoma"),
)
_FIXTURE_FAILED_CELL = ("ACH-900090", "SYN_FAILED_01", "lung", "FALSE")
_FIXTURE_EXTRA_CELL = ("ACH-900099", "SYN_EXTRA_01", "breast")

#: Synthetic genotypes: (gene -> (classification, protein change, kind)).
#: kind is HOTSPOT / DELETERIOUS / VARIANT / SILENT; flags are derived from it.
_FIXTURE_GENOTYPES: Mapping[str, Mapping[str, tuple[str, str, str]]] = MappingProxyType(
    {
        "ACH-900001": {"KRAS": ("Missense_Mutation", "p.G12D", HOTSPOT)},
        "ACH-900002": {"KRAS": ("Missense_Mutation", "p.G12V", HOTSPOT)},
        "ACH-900003": {"KRAS": ("Missense_Mutation", "p.G13D", HOTSPOT)},
        "ACH-900004": {"KRAS": ("Missense_Mutation", "p.G12C", HOTSPOT)},
        "ACH-900005": {"BRAF": ("Missense_Mutation", "p.V600E", HOTSPOT)},
        "ACH-900006": {"BRAF": ("Missense_Mutation", "p.V600E", HOTSPOT)},
        "ACH-900007": {"BRAF": ("Missense_Mutation", "p.V600K", HOTSPOT)},
        "ACH-900008": {
            "KRAS": ("Missense_Mutation", "p.G12D", HOTSPOT),
            "PIK3CA": ("Missense_Mutation", "p.E545K", HOTSPOT),
        },
        "ACH-900009": {
            "KRAS": ("Missense_Mutation", "p.G12D", HOTSPOT),
            "PIK3CA": ("Missense_Mutation", "p.H1047R", HOTSPOT),
        },
        "ACH-900010": {
            "NRAS": ("Missense_Mutation", "p.Q61K", HOTSPOT),
            "TP53": ("Missense_Mutation", "p.R175H", HOTSPOT),
        },
        "ACH-900011": {
            "NRAS": ("Missense_Mutation", "p.Q61L", HOTSPOT),
            "TP53": ("Missense_Mutation", "p.R248Q", HOTSPOT),
        },
        "ACH-900012": {
            "KRAS": ("Missense_Mutation", "p.G12D", HOTSPOT),
            "TP53": ("Missense_Mutation", "p.R175H", HOTSPOT),
        },
        "ACH-900013": {
            "KRAS": ("Missense_Mutation", "p.G12V", HOTSPOT),
            "TP53": ("Missense_Mutation", "p.R273H", HOTSPOT),
        },
        "ACH-900014": {
            "RB1": ("Nonsense_Mutation", "p.R445*", DELETERIOUS),
            "TP53": ("Frame_Shift_Del", "p.C238fs", DELETERIOUS),
        },
        "ACH-900015": {"TP53": ("Missense_Mutation", "p.A159V", VARIANT)},
        "ACH-900016": {
            "BRAF": ("Frame_Shift_Del", "p.E586fs", DELETERIOUS),
            "KRAS": ("Missense_Mutation", "p.A146T", VARIANT),
        },
        "ACH-900017": {
            "BRAF": ("Missense_Mutation", "p.G466V", VARIANT),
            "KRAS": ("Silent", "p.G12G", "SILENT"),
        },
        "ACH-900018": {
            "RB1": ("Missense_Mutation", "p.R661W", HOTSPOT),
            "TP53": ("Nonsense_Mutation", "p.R213*", DELETERIOUS),
        },
        "ACH-900011_SILENT": {},
    }
)

#: Synthetic PRISM treatment rows per compound/screen.
_FIXTURE_DOSES: tuple[tuple[str, str], ...] = (
    ("0.01", "0.01"),
    ("0.1", "0.1"),
    ("1", "1.0"),
    ("10", "10.0"),
)
_FIXTURE_DRUGS: tuple[dict[str, Any], ...] = (
    {
        "broad_id": "BRD-K90000001-001-01-1",
        "name": "syn-erk-inhibitor-1",
        "moa": "MEK inhibitor",
        "target": "MAP2K1, MAP2K2",
        "screen": "HTS900",
        "plate": "SYN_PLATE_1",
    },
    {
        "broad_id": "BRD-K90000001-002-01-1",
        "name": "syn-erk-inhibitor-1",
        "moa": "MEK inhibitor",
        "target": "MAP2K1, MAP2K2",
        "screen": "HTS900",
        "plate": "SYN_PLATE_2",
    },
    {
        "broad_id": "BRD-K90000002-001-01-1",
        "name": "syn-raf-inhibitor-1",
        "moa": "RAF inhibitor",
        "target": "BRAF",
        "screen": "HTS900",
        "plate": "SYN_PLATE_1",
    },
    {
        "broad_id": "BRD-K90000003-001-01-1",
        "name": "syn-pi3k-inhibitor-1",
        "moa": "PI3K inhibitor",
        "target": "PIK3CA",
        "screen": "HTS900",
        "plate": "SYN_PLATE_1",
    },
    {
        "broad_id": "BRD-K90000004-001-01-1",
        "name": "syn-cdk-inhibitor-1",
        "moa": "CDK4/6 inhibitor",
        "target": "CDK4, CDK6",
        "screen": "HTS900",
        "plate": "SYN_PLATE_1",
    },
    {
        "broad_id": "BRD-K90000005-001-01-1",
        "name": "syn-top1-inhibitor-1",
        "moa": "TOP1 inhibitor",
        "target": "TOP1",
        "screen": "HTS900",
        "plate": "SYN_PLATE_1",
        "doses": (("0.01", "0.01"), ("0.1", "0.1"), ("1", "1.0"), ("999", "10.0")),
    },
    {
        "broad_id": "BRD-K90000006-001-01-1",
        "name": "syn-erk-inhibitor-2",
        "moa": "MEK inhibitor",
        "target": "MAP2K1",
        "screen": "HTS900",
        "plate": "SYN_PLATE_3",
    },
    {
        "broad_id": "BRD-K90000006-001-02-2",
        "name": "syn-erk-inhibitor-2",
        "moa": "MEK inhibitor",
        "target": "MAP2K1",
        "screen": "MTS010",
        "plate": "REDO_PLATE",
    },
    {
        "broad_id": "BRD-K90000007-001-01-1",
        "name": "syn-invalid-dose",
        "moa": "MEK inhibitor",
        "target": "MAP2K1",
        "screen": "HTS900",
        "plate": "SYN_PLATE_4",
        "doses": (("0", "0"), ("-1", "-1"), ("NA", "NA"), ("0.1", "0.1")),
    },
    {
        "broad_id": "BRD-K90000008-001-01-1",
        "name": "syn-alias-compound",
        "moa": "EGFR inhibitor",
        "target": "EGFR",
        "screen": "HTS900",
        "plate": "SYN_PLATE_5",
        "doses": (("0.1", "0.1"), ("1", "1.0")),
    },
    {
        "broad_id": "BRD-K90000009-001-01-1",
        "name": "syn-alias-compound",
        "moa": "EGFR inhibitor",
        "target": "EGFR",
        "screen": "HTS900",
        "plate": "SYN_PLATE_6",
        "doses": (("0.1", "0.1"), ("1", "1.0")),
    },
    {
        "broad_id": "BRD-K90000010-001-01-1",
        "name": "syn-unannotated",
        "moa": "NA",
        "target": "NA",
        "screen": "HTS900",
        "plate": "SYN_PLATE_7",
        "doses": (("0.1", "0.1"), ("1", "1.0")),
    },
)
_FIXTURE_CONTROL_COLUMN = "CONTROL_DMSO::10::HTS900"
_FIXTURE_CONTROL_BROAD_ID = "CONTROL_DMSO"
_FIXTURE_EXPRESSION_DECOY_GENES: tuple[tuple[str, str], ...] = (
    ("TSPAN6", "7105"),
    ("EGFR", "1956"),
)
_FIXTURE_EXPRESSION_GENE_IDS: Mapping[str, str] = MappingProxyType(
    {
        "BRAF": "673",
        "KRAS": "3845",
        "NRAS": "4893",
        "PIK3CA": "5290",
        "RB1": "5925",
        "TP53": "7157",
        **{gene: entrez for gene, entrez in _FIXTURE_EXPRESSION_DECOY_GENES},
    }
)
_FIXTURE_EXPRESSION_MISSING_CELL = "ACH-900018"
_FIXTURE_EXPRESSION_NA: Mapping[tuple[str, str], bool] = MappingProxyType(
    {("ACH-900001", "BRAF"): True, ("ACH-900002", "TP53"): True}
)


def _fixture_score(namespace: str, key: str) -> float:
    digest = hashlib.sha256(f"fixture|{namespace}|{key}".encode("utf-8")).digest()
    raw = int.from_bytes(digest[:8], "big")
    return ((raw % 2001) - 1000) / 1000.0


def _fixture_column_name(broad_id: str, column_dose: str, screen_id: str,
                         plate: str) -> str:
    if screen_id == REDO_SCREEN_ID:
        return f"{broad_id}::{column_dose}::{screen_id}::{plate}"
    return f"{broad_id}::{column_dose}::{screen_id}"


def _fixture_treatment_rows() -> list[list[str]]:
    rows: list[list[str]] = []
    for drug in _FIXTURE_DRUGS:
        doses = drug.get("doses", _FIXTURE_DOSES)
        for column_dose, dose_value in doses:
            column_name = _fixture_column_name(
                drug["broad_id"], column_dose, drug["screen"], drug["plate"]
            )
            rows.append([
                column_name,
                drug["broad_id"],
                dose_value,
                drug["screen"],
                drug["plate"],
                drug["name"],
                drug["moa"],
                drug["target"],
                "oncology",
                "synthetic indication",
                "C",
                "Launched",
            ])
    rows.append([
        _FIXTURE_CONTROL_COLUMN,
        _FIXTURE_CONTROL_BROAD_ID,
        "10",
        "HTS900",
        "CONTROL_PLATE",
        "syn-dmso-control",
        "NA",
        "NA",
        "NA",
        "NA",
        "NA",
        "NA",
    ])
    return rows


def _fixture_cell_line_rows() -> list[list[str]]:
    rows: list[list[str]] = []
    for depmap_id, ccle_name, tissue, _disease in _FIXTURE_CELLS:
        rows.append([depmap_id, depmap_id, ccle_name, tissue, "", "", "TRUE"])
    failed_id, failed_name, failed_tissue, passed = _FIXTURE_FAILED_CELL
    rows.append([failed_id, "NA", failed_name, failed_tissue, "", "", passed])
    extra_id, extra_name, extra_tissue = _FIXTURE_EXTRA_CELL
    rows.append([extra_id, extra_id, extra_name, extra_tissue, "", "", "TRUE"])
    return rows


def _fixture_sample_info_rows() -> list[list[str]]:
    rows: list[list[str]] = []
    cell_specs = list(_FIXTURE_CELLS) + [
        (f"{_FIXTURE_EXTRA_CELL[0]}", _FIXTURE_EXTRA_CELL[1],
         _FIXTURE_EXTRA_CELL[2], "synthetic carcinoma"),
    ]
    for depmap_id, ccle_name, tissue, disease in cell_specs:
        rows.append([
            depmap_id,
            ccle_name.replace("SYN_", ""),
            ccle_name,
            "NA",
            "0",
            tissue,
            "synthetic_subtype",
            "NA",
            "NA",
            "Female",
            "ATCC",
            "0",
            "NA",
            "NA",
            "NA",
            "NA",
            "NA",
            "NA",
            "Primary",
            disease,
            "NA",
            "40",
            "NA",
            "NA",
        ])
    return rows


def _fixture_expression_gene_names() -> tuple[str, ...]:
    return EXPRESSION_GENES + tuple(
        gene for gene, _entrez in _FIXTURE_EXPRESSION_DECOY_GENES
    )


def _fixture_expression_rows() -> tuple[list[str], list[list[str]]]:
    gene_names = _fixture_expression_gene_names()
    header = [""] + [
        f"{gene} ({_FIXTURE_EXPRESSION_GENE_IDS[gene]})" for gene in gene_names
    ]
    rows: list[list[str]] = []
    for depmap_id, *_rest in _FIXTURE_CELLS:
        if depmap_id == _FIXTURE_EXPRESSION_MISSING_CELL:
            continue
        values: list[str] = [depmap_id]
        for gene in gene_names:
            if _FIXTURE_EXPRESSION_NA.get((depmap_id, gene)):
                values.append("NA")
                continue
            raw = _fixture_score(f"expression|{gene}", depmap_id)
            values.append(_format_float(3.0 + 2.0 * raw))
        rows.append(values)
    return header, rows  # type: ignore[return-value]


_FIXTURE_MUTATION_FLAGS: Mapping[str, tuple[str, str, str, str, str]] = MappingProxyType(
    {
        HOTSPOT: ("False", "True", "1", "True", "1"),
        DELETERIOUS: ("True", "False", "0", "False", "0"),
        VARIANT: ("False", "False", "0", "False", "0"),
        "SILENT": ("False", "False", "0", "False", "0"),
    }
)


def _fixture_mutation_rows() -> list[list[str]]:
    rows: list[list[str]] = []
    for cell_index, (depmap_id, *_rest) in enumerate(_FIXTURE_CELLS):
        for gene, (classification, protein_change, kind) in sorted(
            _FIXTURE_GENOTYPES.get(depmap_id, {}).items()
        ):
            flags = _FIXTURE_MUTATION_FLAGS[kind]
            row = [""] * len(MUTATION_COLUMNS)
            positions = {name: index for index, name in enumerate(MUTATION_COLUMNS)}
            row[positions[""]] = str(len(rows))
            row[positions["Hugo_Symbol"]] = gene
            row[positions["Entrez_Gene_Id"]] = _FIXTURE_EXPRESSION_GENE_IDS.get(gene, "0")
            row[positions["NCBI_Build"]] = "37"
            row[positions["Chromosome"]] = str(1 + (cell_index % 22))
            row[positions["Start_position"]] = str(100000 + len(rows))
            row[positions["End_position"]] = str(100000 + len(rows))
            row[positions["Strand"]] = "+"
            row[positions["Variant_Classification"]] = classification
            row[positions["Variant_Type"]] = (
                "SNP" if classification in {"Missense_Mutation", "Nonsense_Mutation", "Silent"}
                else "DEL"
            )
            row[positions["Reference_Allele"]] = "A"
            row[positions["Tumor_Seq_Allele1"]] = "T"
            row[positions["Genome_Change"]] = "g.chr1:100000A>T"
            row[positions["Annotation_Transcript"]] = "ENST00000000000.1"
            row[positions["Tumor_Sample_Barcode"]] = depmap_id
            row[positions["Protein_Change"]] = protein_change
            row[positions["isDeleterious"]] = flags[0]
            row[positions["isTCGAhotspot"]] = flags[1]
            row[positions["TCGAhsCnt"]] = flags[2]
            row[positions["isCOSMIChotspot"]] = flags[3]
            row[positions["COSMIChsCnt"]] = flags[4]
            row[positions["Variant_annotation"]] = (
                "silent" if kind == "SILENT" else "damaging"
            )
            row[positions["DepMap_ID"]] = depmap_id
            rows.append(row)
    return rows


def _fixture_matrix_rows(
    treatment_rows: Sequence[Sequence[str]],
) -> tuple[list[str], list[list[str]]]:
    column_names = [row[0] for row in treatment_rows]
    row_names = [depmap_id for depmap_id, *_rest in _FIXTURE_CELLS]
    row_names.append(f"{_FIXTURE_FAILED_CELL[0]}_FAILED_STR")
    row_names.append("CONTROL_POOL")
    alias_columns = [
        _fixture_column_name(drug["broad_id"], "0.01", drug["screen"], drug["plate"])
        for drug in _FIXTURE_DRUGS[:2]
    ]
    top1_last_column = _fixture_column_name(
        _FIXTURE_DRUGS[5]["broad_id"], "999", _FIXTURE_DRUGS[5]["screen"],
        _FIXTURE_DRUGS[5]["plate"],
    )
    raf_ten_column = _fixture_column_name(
        _FIXTURE_DRUGS[2]["broad_id"], "10", _FIXTURE_DRUGS[2]["screen"],
        _FIXTURE_DRUGS[2]["plate"],
    )
    overrides: dict[tuple[str, str], str] = {
        ("ACH-900001", alias_columns[0]): "0.200000",
        ("ACH-900001", alias_columns[1]): "0.400000",
        ("ACH-900002", alias_columns[0]): "0.600000",
        ("ACH-900002", alias_columns[1]): "NA",
        ("ACH-900003", alias_columns[0]): "NA",
        ("ACH-900003", alias_columns[1]): "NA",
        ("ACH-900002", raf_ten_column): "NA",
        ("ACH-900004", top1_last_column): "0.123456",
    }
    rows: list[list[str]] = []
    for row_name in row_names:
        values: list[str] = [row_name]
        for column_name in column_names:
            override = overrides.get((row_name, column_name))
            if override is not None:
                values.append(override)
                continue
            values.append(_format_float(_fixture_score("lfc", f"{row_name}|{column_name}")))
        rows.append(values)
    return [""] + column_names, rows


def _fixture_csv_bytes(columns: Sequence[str], rows: Iterable[Sequence[str]]) -> bytes:
    import io as io_module

    buffer = io_module.StringIO()
    writer = csv.writer(buffer, delimiter=",", lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow(row)
    return buffer.getvalue().encode("utf-8")


def _fixture_json_bytes(payload: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")


_FIXTURE_README = """# Stage O-1 synthetic data fixture

Self-authored deterministic synthetic data with the PRISM 19Q4 / DepMap 19Q4
file schemas.  No PRISM or DepMap bytes are included or redistributed.  All
DepMap IDs (``ACH-9xxxxx``), Broad IDs (``BRD-K9xxxxxxx``), compound names and
cell-line names are synthetic placeholders; gene symbols are public
nomenclature.

The fixture deliberately contains the cases O-1 must audit:

* a matrix control barcode row (``CONTROL_POOL``) and an ``_FAILED_STR`` row;
* a cell-line-info row whose DepMap ID is missing and whose STR profiling
  failed, plus a valid DepMap ID that never appears in the matrix;
* a treatment control barcode (``CONTROL_DMSO``) and non-positive/missing doses
  (``0``, ``-1``, ``NA``);
* five replicate compound plates of the MTS010 redo versus the original HTS900
  screen for the same compound (whole-curve screen provenance is retained);
* two Broad batches of one chemical entity (median-collapsed, provenance
  recorded) and two different Broad cores that share one display name (the
  name-alias group is kept on one side of the drug split, never merged into a
  single compound record);
* one column whose column-name dose segment (``999``) deliberately differs from
  the ``dose`` field (``10.0``) to prove the dose is joined from the treatment
  table, never parsed from the column name;
* NA log2 fold changes, a cell line absent from CCLE_expression and a cell
  line with no mutation record (reported ``NO_RECORD``, never wild type).
"""

_FIXTURE_MANIFEST_KEYS = frozenset(
    {
        "schema",
        "fixture_id",
        "fixture_version",
        "created_at",
        "license",
        "license_uri",
        "attribution",
        "data_provenance",
        "network_used",
        "real_data",
        "semantics",
        "counts",
        "files",
        "content_digest",
    }
)


def _fixture_semantics() -> dict[str, Any]:
    return {
        "assay": "PRISM Repurposing secondary screen (synthetic schema replica)",
        "response": "log2 fold change relative to the same-plate negative control",
        "long_table_key": list(LONG_TABLE_COLUMNS[:4]),
        "compound_identity": "Broad ID core (chemical entity); batch/salt/lot retained",
        "missing_values": "NA/NaN preserved; never zero-filled",
        "screen_policy": SCREEN_SELECTION_POLICY,
        "cell_split": CELL_SPLIT_STRATEGY,
        "drug_split": DRUG_SPLIT_STRATEGY,
        "mutation_absence": "NO_RECORD, not wild type (no coverage table in 19Q4)",
        "expression_scale": "log2(TPM+1) CCLE scale; no second logarithm",
        "seed": DEFAULT_SEED,
        "validation_fraction": DEFAULT_VALIDATION_FRACTION,
    }


def write_synthetic_fixture(
    directory: str | Path,
    *,
    write_manifest: bool = True,
) -> dict[str, Any]:
    """Write the deterministic self-authored O-1 fixture and return its manifest.

    The bytes are a pure function of this module; a deliberate regeneration
    must update the pinned digests in ``tests/test_stage_o_data.py`` in the
    same change.
    """

    target = Path(directory)
    prism_dir = target / "prism"
    depmap_dir = target / "depmap"
    prism_dir.mkdir(parents=True, exist_ok=True)
    depmap_dir.mkdir(parents=True, exist_ok=True)
    treatment_rows = _fixture_treatment_rows()
    matrix_header, matrix_rows = _fixture_matrix_rows(treatment_rows)
    expression_header, expression_rows = _fixture_expression_rows()
    files: dict[str, bytes] = {
        f"prism/{MATRIX_FILENAME}": _fixture_csv_bytes(matrix_header, matrix_rows),
        f"prism/{TREATMENT_FILENAME}": _fixture_csv_bytes(
            TREATMENT_COLUMNS, treatment_rows
        ),
        f"prism/{CELL_LINE_FILENAME}": _fixture_csv_bytes(
            CELL_LINE_COLUMNS, _fixture_cell_line_rows()
        ),
        f"depmap/{SAMPLE_INFO_FILENAME}": _fixture_csv_bytes(
            SAMPLE_INFO_COLUMNS, _fixture_sample_info_rows()
        ),
        f"depmap/{EXPRESSION_FILENAME}": _fixture_csv_bytes(
            expression_header, expression_rows
        ),
        f"depmap/{MUTATIONS_FILENAME}": _fixture_csv_bytes(
            MUTATION_COLUMNS, _fixture_mutation_rows()
        ),
        f"prism/{PRISM_README_FILENAME}": (
            "prism_repurposing_synthetic_fixture\n"
            "Synthetic Stage O-1 fixture; no real PRISM bytes are included.\n"
        ).encode("utf-8"),
        f"depmap/{DEPMAP_README_FILENAME}": (
            "# Synthetic DepMap Public 19Q4 schema fixture\n"
            "No real DepMap bytes are included.\n"
        ).encode("utf-8"),
        FIXTURE_README_NAME: _FIXTURE_README.encode("utf-8"),
    }
    for relative, raw in files.items():
        path = target / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    manifest: dict[str, Any] = {
        "schema": FIXTURE_SCHEMA,
        "fixture_id": FIXTURE_ID,
        "fixture_version": FIXTURE_VERSION,
        "created_at": CREATED_AT,
        "license": FIXTURE_LICENSE_ID,
        "license_uri": FIXTURE_LICENSE_URI,
        "attribution": FIXTURE_ATTRIBUTION,
        "data_provenance": "self-authored synthetic; no real PRISM/DepMap bytes",
        "network_used": False,
        "real_data": False,
        "semantics": _fixture_semantics(),
    }
    dataset = load_fixture_dataset(target)
    manifest["files"] = [
        {
            "path": relative,
            "role": role,
            "bytes": len(files[relative]),
            "sha256": _sha256_bytes(files[relative]),
            "rows": item.rows,
            "columns": item.columns,
        }
        for relative, role, item in _fixture_file_entries(dataset, files)
    ]
    manifest["counts"] = _fixture_counts(dataset)
    manifest["content_digest"] = stable_digest({
        "files": [
            {"path": item["path"], "bytes": item["bytes"], "sha256": item["sha256"]}
            for item in manifest["files"]
        ]
    })
    if write_manifest:
        (target / FIXTURE_MANIFEST_NAME).write_bytes(_fixture_json_bytes(manifest))
    return manifest


def _fixture_file_entries(
    dataset: StageODataset,
    files: Mapping[str, bytes],
) -> list[tuple[str, str, SourceFile]]:
    by_role = {item.role: item for item in dataset.provenance.files}
    roles = {
        f"prism/{MATRIX_FILENAME}": "prism_logfold_change",
        f"prism/{TREATMENT_FILENAME}": "prism_treatment_info",
        f"prism/{CELL_LINE_FILENAME}": "prism_cell_line_info",
        f"depmap/{SAMPLE_INFO_FILENAME}": "depmap_sample_info",
        f"depmap/{EXPRESSION_FILENAME}": "depmap_expression",
        f"depmap/{MUTATIONS_FILENAME}": "depmap_mutations",
        f"prism/{PRISM_README_FILENAME}": "prism_readme",
        f"depmap/{DEPMAP_README_FILENAME}": "depmap_readme",
        FIXTURE_README_NAME: "documentation",
    }
    entries: list[tuple[str, str, SourceFile]] = []
    for relative in sorted(files):
        role = roles[relative]
        item = by_role.get(role)
        if item is None:
            item = SourceFile(
                role=role,
                path=relative,
                bytes=len(files[relative]),
                sha256=_sha256_bytes(files[relative]),
            )
        entries.append((relative, role, item))
    return entries


def _fixture_counts(dataset: StageODataset) -> dict[str, Any]:
    audit = audit_dataset(dataset)
    return {
        "matrix_points": audit["matrix"]["points"],
        "cell_rows": audit["cell_rows"]["total"],
        "cell_rows_included": audit["cell_rows"]["included"],
        "cell_rows_excluded": audit["cell_rows"]["excluded_total"],
        "treatment_columns": audit["treatment_columns"]["total"],
        "treatment_columns_included": audit["treatment_columns"]["included"],
        "conditions": audit["conditions"]["conditions"],
        "collapsed_columns": audit["conditions"]["collapsed_columns"],
        "cells": audit["cells"]["included"],
        "compounds": audit["compounds"]["included"],
        "long_rows": audit["observations"]["long_rows"],
        "observed": audit["observations"]["observed"],
        "missing": audit["observations"]["missing"],
        "cell_split_train": audit["splits"]["cell"]["train_cells"],
        "cell_split_validation": audit["splits"]["cell"]["validation_cells"],
        "drug_split_train": audit["splits"]["drug"]["train_compounds"],
        "drug_split_validation": audit["splits"]["drug"]["validation_compounds"],
    }


# ---------------------------------------------------------------------------
# Command-line local-only audit runner


def _cli_parser() -> Any:
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Stage O-1 local PRISM/DepMap data and split audit "
            "(offline, read-only)."
        ),
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="local data root containing prism/ and depmap/ (or the fixture root)",
    )
    parser.add_argument(
        "--fixture",
        action="store_true",
        help="load the committed self-authored synthetic fixture instead of real data",
    )
    parser.add_argument(
        "--audit",
        action="store_true",
        help="print the complete JSON audit counts to stdout",
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        help="write the complete JSON audit counts to this file",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=DEFAULT_VALIDATION_FRACTION,
    )
    parser.add_argument(
        "--allow-repository-path",
        action="store_true",
        help="allow a non-fixture synthetic root inside the repository (tests only)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Local-only CLI: build the O-1 dataset and report its audit counts."""

    parser = _cli_parser()
    arguments = parser.parse_args(argv)
    if arguments.fixture:
        dataset = load_fixture_dataset(arguments.root)
    else:
        if arguments.root is None:
            parser.error("--root is required unless --fixture is given")
        dataset = load_dataset(
            arguments.root,
            real_data=True,
            allow_repository_path=arguments.allow_repository_path,
            seed=arguments.seed,
            validation_fraction=arguments.validation_fraction,
        )
    audit = audit_dataset(dataset)
    if arguments.json is not None:
        arguments.json.parent.mkdir(parents=True, exist_ok=True)
        arguments.json.write_text(
            json.dumps(audit, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    if arguments.audit:
        print(json.dumps(audit, indent=2, sort_keys=True))
    else:
        summary = {
            "snapshot_id": dataset.snapshot_id,
            "digest": dataset.digest,
            "matrix": audit["matrix"],
            "cells": audit["cells"]["included"],
            "compounds": audit["compounds"]["included"],
            "conditions": audit["conditions"]["conditions"],
            "observations": audit["observations"],
            "splits": {
                "cell": {
                    "train": audit["splits"]["cell"]["train_cells"],
                    "validation": audit["splits"]["cell"]["validation_cells"],
                    "intersection": audit["splits"]["cell"]["intersection"],
                },
                "drug": {
                    "train": audit["splits"]["drug"]["train_compounds"],
                    "validation": audit["splits"]["drug"]["validation_compounds"],
                    "intersection": audit["splits"]["drug"]["intersection"],
                },
            },
        }
        print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


__all__ = [
    "ACTIVATING_GENES",
    "AUDIT_SCHEMA",
    "CELL_EXCLUSION_REASONS",
    "CELL_LINE_COLUMNS",
    "CELL_SPLIT_STRATEGY",
    "COLUMN_EXCLUSION_REASONS",
    "CompoundRecord",
    "CellLineInfoRecord",
    "CellLineInfoTable",
    "CellLineRecord",
    "CellSplit",
    "DATASET_SCHEMA",
    "DEFAULT_SEED",
    "DEFAULT_VALIDATION_FRACTION",
    "DELETERIOUS",
    "DEPMAP_README_FILENAME",
    "DrugCondition",
    "DrugSplit",
    "EXPRESSION_FILENAME",
    "EXPRESSION_GENES",
    "EXPRESSION_SCHEMA",
    "ExpressionTable",
    "FIXTURE_ID",
    "FIXTURE_ROOT",
    "FIXTURE_SCHEMA",
    "FIXTURE_VERSION",
    "GENE_ROLES",
    "GENE_STATUSES",
    "HOTSPOT",
    "LONG_TABLE_COLUMNS",
    "LONG_TABLE_PROVENANCE_COLUMNS",
    "LONG_TABLE_SCHEMA",
    "LOSS_GENES",
    "MATRIX_FILENAME",
    "MATRIX_SCHEMA",
    "MODULE_ID",
    "MUTATION_COLUMNS",
    "MUTATION_SCHEMA",
    "MutationTable",
    "MutationVariant",
    "NO_RECORD",
    "PROVENANCE_SCHEMA",
    "Provenance",
    "READER_VERSION",
    "REDO_SCREEN_ID",
    "ResponseLongTable",
    "SAMPLE_INFO_COLUMNS",
    "SAMPLE_INFO_FILENAME",
    "SAMPLE_INFO_SCHEMA",
    "SCREEN_PRIORITY",
    "SCREEN_SELECTION_POLICY",
    "SNAPSHOT_DATE",
    "SNAPSHOT_ID",
    "SPLIT_SCHEMA",
    "STATE_GENES",
    "SampleInfoRecord",
    "SampleInfoTable",
    "SourceFile",
    "SplitPlan",
    "StageODataset",
    "StratumAllocation",
    "TRAIN",
    "TREATMENT_COLUMNS",
    "TREATMENT_FILENAME",
    "TREATMENT_SCHEMA",
    "VALIDATION",
    "VARIANT",
    "audit_dataset",
    "build_long_table",
    "build_splits",
    "canonical_compound_id",
    "cell_line_stratum",
    "gene_statuses_from_mutations",
    "load_cell_line_info",
    "load_dataset",
    "load_expression",
    "load_fixture_dataset",
    "load_lfc_matrix",
    "load_mutations",
    "load_real_dataset",
    "load_sample_info",
    "load_treatment_info",
    "main",
    "plan_cell_split",
    "plan_drug_split",
    "split_broad_id",
    "write_synthetic_fixture",
]


if __name__ == "__main__":  # pragma: no cover - local-only CLI
    raise SystemExit(main())
