"""Stage K-1 relative data ingestion, aggregation and deterministic rebuild.

Design authority: ``docs/design/stage-k-relative-data-discovery.md`` §1 (data
products and the relative observation model), §1.1 (replayable preprocessing),
§1.2 (response scale and gauge) and §6 (the K-1 acceptance row).  Support rules
come from ``docs/data-sources.md`` (fixture, license and redistribution rules).

The single reviewed source for the K-1 main measurement is Supplementary
Dataset EV2 of PRIDE **PXD062515** (CC0 1.0): the author-processed
``MOESM4.xlsx`` workbook, byte-for-byte pinned here by size and SHA-256.  The
K-1 main measurement is worksheet ``9 pept - EGF temporal R2HaPpY``: 87,027
peptide rows over 30 samples (HeLa, EGF 160 ng/mL, 0/1/3/5/15 min x 6
replicates, untreated = 0 min).  Worksheet ``8 pept - EGF temporal FeIMAC`` is
an optional, sensitivity-only measurement and is never mixed into the main
dataset or treated as independent replicates.

This module is an **ingestion and preprocessing layer**, not an admission
gate.  It:

* verifies a caller-pinned local path, byte count, SHA-256 and an explicit
  dataset license acknowledgement *before* reading any workbook content;
* parses the fixed worksheets read-only and streaming, never executing
  formulas, macros or external resources, and never writing to the source
  workbook;
* rebuilds a strict 5-timepoint x 6-replicate sample map from the workbook's
  ``sample key`` sheet (matched untreated baseline per replicate), rejecting
  missing, duplicated, cross-condition or unverifiable sample mappings instead
  of guessing;
* aggregates peptide rows to one ``UniProt accession + residue + position +
  enrichment method`` site key per sample with the frozen **max positive
  peptide intensity** rule (duplicate charge-state readings with the same
  intensity never double-count), and records the number of peptide rows,
  positive readings and distinct intensities;
* records ``observed`` / ``missing_unknown`` semantics with explicit reasons
  and never zero-fills, imputes, or substitutes a minimum value; censoring is
  emitted only when a declared, provenance-bearing detection or saturation
  limit exists (EV2 provides none, so zeros and markers stay unknown);
* applies ``log2`` to the author-processed intensities (the EV2 median
  normalization is preserved; no second global normalization is applied) and
  subtracts the matched untreated log2 baseline of the same replicate;
* projects the frozen relative panel of design §3 (EGFR Y1110/Y1172, SHC1
  Y427, MAPK1 Y187, MAPK3 Y204, GAB1 Y659, PTPN11 Y542, CBL Y674 as required
  members plus auxiliary PLCG1 Y783), records the untreated-origin gauge and
  keeps ``protein_adjusted = false`` because no same-sample total-protein
  table exists;
* emits deterministic UTF-8/LF outputs with stable ordering and fixed float
  formatting, plus per-file SHA-256 digests, for the local-only path.

The module never opens a network connection, never downloads anything, never
commits real intensity bytes and never writes inside the repository.  The
committed repository fixture (``tests/fixtures/stage_k_data``) is entirely
self-authored synthetic data; the frozen panel table contains public UniProt
accession/position metadata only.  Real EV2 intensity products are written by
:func:`rebuild_local` (through :mod:`tools.data.stage_k_rebuild`) to a
caller-supplied local-only directory outside the repository.

Deterministic rebuild verification (offline, no real data):

    PYTHONPATH=src python3 tools/data/stage_k_rebuild.py --check --synthetic
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
from types import MappingProxyType
from typing import Any

from .errors import contract_fail


# ---------------------------------------------------------------------------
# Schema identity, source lock and fixed vocabulary

#: Strict local-evidence source-lock schema tag (design §6.1 ``source_lock.json``).
SOURCE_LOCK_SCHEMA = "cytoweave.stage_k.source_lock/v1"

#: Strict qc-manifest schema tag.
QC_MANIFEST_SCHEMA = "cytoweave.stage_k.qc_manifest/v1"

#: Committed frozen relative panel table schema tag.
PANEL_SCHEMA = "cytoweave.stage_k.relative_panel/v1"

#: Rebuilt relative panel dataset schema tag.
NORMALIZED_PANEL_SCHEMA = "cytoweave.stage_k.normalized_panel/v1"

#: Rebuilt site-observation table schema tag.
SITE_OBSERVATION_SCHEMA = "cytoweave.stage_k.site_observations/v1"

#: Rebuilt sample-map table schema tag.
SAMPLE_MAP_SCHEMA = "cytoweave.stage_k.sample_map/v1"

#: Rebuilt exclusion-ledger table schema tag.
EXCLUSION_LEDGER_SCHEMA = "cytoweave.stage_k.exclusion_ledger/v1"

#: Committed synthetic fixture manifest schema tag.
FIXTURE_SCHEMA = "cytoweave.stage_k.synthetic_fixture/v1"

#: Deterministic rebuild check report schema tag.
CHECK_REPORT_SCHEMA = "cytoweave.stage_k.synthetic_check_report/v1"

#: Rebuilt local dataset report schema tag.
LOCAL_REPORT_SCHEMA = "cytoweave.stage_k.local_rebuild_report/v1"

#: Fixture identity and version.
FIXTURE_ID = "stage_k_synthetic"
FIXTURE_VERSION = "1.0.0"
CREATED_AT = "2026-12-10"

#: Parser identity recorded in every product.
PARSER_ID = "cytoweave.stage_k.ev2_parser/v1"
PARSER_VERSION = "1.0.0"

#: Pinned evidence file identity (design §1: Supplementary Dataset EV2).
EVIDENCE_ID = "PRIDE_PXD062515_Dataset_EV2"
EVIDENCE_FILE_NAME = "MOESM4.xlsx"
EVIDENCE_BYTES = 115_987_868
EVIDENCE_SHA256 = "dc0ed9f2738726221424cc779fa1ec6762234b8fa5224307178d1ca8944db454"
EVIDENCE_SHEET_PEPTIDES = "9 pept - EGF temporal R2HaPpY"
EVIDENCE_SHEET_SITES = "9 sites - EGF temporal R2HaPpY"
EVIDENCE_SHEET_SAMPLE_KEY = "sample key"
FEIMAC_SHEET_PEPTIDES = "8 pept - EGF temporal FeIMAC"
FEIMAC_SHEET_SITES = "8 sites - EGF temporal FeIMAC"

#: Public study metadata (provenance only; no data bytes).
STUDY_ID = "PXD062515"
STUDY_DESCRIPTION = (
    "HeLa EGF time course, 0/1/3/5/15 min, 6 biological replicates per condition, "
    "R2HaPpY pTyr enrichment; Chang et al., EMBO Journal (2026)"
)
STUDY_DOI = "10.1038/s44318-026-00843-8"
STUDY_PMC = "PMC13434655"
PRIDE_URL = "https://www.ebi.ac.uk/pride/archive/projects/PXD062515"

#: Dataset EV2 license (file-level CC0 1.0) and the acknowledgement token the
#: caller must pass before real local parsing is allowed.
LICENSE_ID = "CC0-1.0"
LICENSE_URI = "https://creativecommons.org/publicdomain/zero/1.0/"
LICENSE_SCOPE = "Supplementary Dataset EV2 (MOESM4.xlsx) of PRIDE PXD062515"

#: Main-measurement context (design §1).  Cross-study or cross-cell-line
#: stitching is out of scope by construction: a single context is declared.
CELL_LINE = "HeLa"
STIMULUS = "EGF"
DOSE_NG_PER_ML = 160.0
ENRICHMENT_METHOD = "R2HaPpY"
ENRICHMENT_FRACTION = "pTyr"

#: The fixed 5 x 6 relative grid (design §1/§2 REPLICATES).
TIME_POINTS_MIN: tuple[int, ...] = (0, 1, 3, 5, 15)
REPLICATES: tuple[str, ...] = ("rep1", "rep2", "rep3", "rep4", "rep5", "rep6")
CONDITION_BY_TIME_MIN: Mapping[int, str] = MappingProxyType(
    {0: "untreated", 1: "EGF1min", 3: "EGF3min", 5: "EGF5min", 15: "EGF15min"}
)
CONDITION_TO_TIME_MIN: Mapping[str, int] = MappingProxyType(
    {
        "untreated": 0,
        "EGF0min": 0,
        "EGF1min": 1,
        "EGF3min": 3,
        "EGF5min": 5,
        "EGF15min": 15,
    }
)
#: Sites-sheet spelling of the untreated condition (design §1 table uses it).
SITES_CONDITION_BY_TIME_MIN: Mapping[int, str] = MappingProxyType(
    {0: "EGF0min", 1: "EGF1min", 3: "EGF3min", 5: "EGF5min", 15: "EGF15min"}
)

#: Sample/matrix status vocabulary (design §1.1 missingness row).
STATUS_OBSERVED = "observed"
STATUS_MISSING_UNKNOWN = "missing_unknown"
STATUS_LEFT_CENSORED = "left_censored"
STATUS_RIGHT_CENSORED = "right_censored"
STATUS_VALUES = frozenset(
    {STATUS_OBSERVED, STATUS_MISSING_UNKNOWN, STATUS_LEFT_CENSORED, STATUS_RIGHT_CENSORED}
)

#: Relative-status vocabulary.  ``baseline_missing`` means the matched
#: untreated cell itself was not observed, so no relative value may be formed.
RELATIVE_OBSERVED = "observed"
RELATIVE_BASELINE_MISSING = "baseline_missing"
RELATIVE_CENSORED_NOT_IMPUTED = "censored_not_imputed"
RELATIVE_STATUS_VALUES = frozenset(
    {RELATIVE_OBSERVED, RELATIVE_BASELINE_MISSING, RELATIVE_CENSORED_NOT_IMPUTED}
)

#: Missingness reasons (design §1.1: blanks, zeros and unavailable markers are
#: listed separately; no zero-fill, pseudo-count or minimum substitution).
MISSING_SITE_NOT_REPORTED = "site_not_reported_for_sample"
MISSING_ZERO_INTENSITY = "zero_intensity_no_reported_limit"
MISSING_EMPTY_CELL = "empty_intensity_cell"
MISSING_UNAVAILABLE_MARKER = "unavailable_intensity_marker"
MISSING_NEGATIVE_INTENSITY = "nonpositive_intensity_no_reported_limit"
MISSING_NONFINITE = "nonfinite_intensity_no_reported_limit"
MISSING_MIXED_REASONS = "mixed_missing_reasons_no_limit"
MISSING_MIXED_CENSORED = "mixed_censored_limits_no_single_limit"
MISSING_VALUES = frozenset(
    {
        MISSING_SITE_NOT_REPORTED,
        MISSING_ZERO_INTENSITY,
        MISSING_EMPTY_CELL,
        MISSING_UNAVAILABLE_MARKER,
        MISSING_NEGATIVE_INTENSITY,
        MISSING_NONFINITE,
        MISSING_MIXED_REASONS,
        MISSING_MIXED_CENSORED,
    }
)

#: Intensity markers that EV2-style tables use for "not available"; they stay
#: unknown missing values, never censored and never imputed.
UNAVAILABLE_MARKERS = frozenset({"na", "n/a", "nan", "null", "none", "-", "nd"})

#: Exclusion-ledger reasons for peptide rows that never enter the main dataset.
EXCLUSION_NON_PY = "non_pY_residue_excluded"
EXCLUSION_ZERO = "zero_intensity_no_reported_limit"
EXCLUSION_EMPTY = "empty_intensity_cell"
EXCLUSION_MARKER = "unavailable_intensity_marker"
EXCLUSION_NEGATIVE = "nonpositive_intensity_no_reported_limit"
EXCLUSION_NONFINITE = "nonfinite_intensity_no_reported_limit"
EXCLUSION_RULES: Mapping[str, str] = MappingProxyType(
    {
        EXCLUSION_NON_PY: (
            "The main measurement is a pTyr relative dataset: only Y site assignments enter the "
            "accepted site table; S/T rows are ledgered and never coerced into the pY matrix."
        ),
        EXCLUSION_ZERO: (
            "A zero intensity cell without a declared, provenance-bearing detection limit is "
            "unknown missing data, not an observation and not censoring; it is never imputed."
        ),
        EXCLUSION_EMPTY: (
            "An empty intensity cell is unknown missing data; it is never filled with zero, a "
            "pseudo-count or the table minimum."
        ),
        EXCLUSION_MARKER: (
            "An unavailable marker token is unknown missing data; it is never parsed as a number."
        ),
        EXCLUSION_NEGATIVE: (
            "A nonpositive intensity without a declared limit is unknown missing data, not "
            "left censoring."
        ),
        EXCLUSION_NONFINITE: (
            "A non-finite intensity value cannot carry a relative ratio and is unknown missing data."
        ),
    }
)

#: Frozen site-intensity aggregation rule (design §1.1 replicate-row row).
AGGREGATION_RULE = "max_of_positive_peptide_intensities"
AGGREGATION_NOTE = (
    "Per sample and site key, the site intensity is the maximum positive peptide intensity. "
    "Multiple charge-state rows carrying the same intensity therefore never double-count; the "
    "ledger keeps peptide-row, positive-reading and distinct-intensity counts for traceability."
)

#: Gauge metadata (design §1.2): untreated origin fixed at relative change zero.
GAUGE_ID = "cytoweave.stage_k.gauge/untreated_origin/v1"
GAUGE_ORIGIN = "matched_untreated_log2_center_zero"
GAUGE_EDGE = "shared_untreated_origin_per_replicate"
GAUGE_UNIT = "log2_relative_intensity"
GAUGE_SEMANTICS = (
    "y[s,i] = a[s,i] - b[s,g(i)] with a = log2(intensity) and b = the matched untreated log2 "
    "intensity of the same replicate. The untreated origin is fixed at zero and only relative "
    "log ratios are defined; the gauge fixes scale up to a declared reference gain and is not a "
    "physical calibration, absolute concentration, occupancy, stoichiometry or flux."
)

#: Author normalization is preserved verbatim; no second global correction.
NORMALIZATION_PROTOCOL = (
    "max_of_positive_peptide_intensities -> log2 -> subtract matched untreated log2 baseline. "
    "EV2 is already an author median-normalized relative intensity table: no second global "
    "median correction, no batch correction and no protein adjustment are applied."
)
SECOND_NORMALIZATION_APPLIED = False
PROTEIN_ADJUSTED = False
RELATIVE_CLAIM_SCOPE = "RELATIVE_ONLY"

#: The rank-4 relative-admission check the local products feed (design §2).
LINEAR_RANGE_QC_STATUS = "NOT_EVALUATED_AT_K1"
LINEAR_RANGE_QC_NOTE = (
    "Dataset EV2 is an author-processed table with no per-input peptide intensity series, so "
    "K-1 cannot verify relative linearity or a response-scale gauge gain. The K-2 "
    "CALIBRATION/LINEAR_RANGE_QC sub-item must adjudicate this or return NO_GO; K-1 never "
    "pretends the panel is IN_RANGE."
)

#: Repository root, used to refuse writing real local products inside the repo.
REPO_ROOT = Path(__file__).resolve().parents[2]

#: Column layout of the EV2 peptide worksheet (fixed mapping, design §1.1).
PEPTIDE_COLUMNS: tuple[str, ...] = (
    "condition",
    "replicate",
    "ascore_sequence",
    "charge",
    "ascore",
    "intensity",
    "reference",
    "sample_name",
    "gene",
    "mod_position_in_protein",
    "ref",
)

#: Column layout of the EV2 site worksheet.  K-1 reads it only for an optional
#: inventory cross-check; the intensity source is always the peptide worksheet.
SITE_COLUMNS: tuple[str, ...] = (
    "condition",
    "replicate",
    "sample_id",
    "reference",
    "mod_protein_location",
    "mod_res",
)

#: Column layout of the EV2 ``sample key`` worksheet (header includes unnamed
#: and Notes columns, so extras are allowed and required names are looked up).
SAMPLE_KEY_COLUMNS: tuple[str, ...] = (
    "experiment",
    "condition",
    "replicate",
    "enrichment/fraction",
    "search_set_id",
    "filename_1",
    "filename_2",
    "xlsx tab name",
)

#: Committed panel-table layout.
PANEL_COLUMNS: tuple[str, ...] = (
    "panel_id",
    "gene",
    "accession",
    "residue",
    "position",
    "role",
    "site_key",
    "design_use",
    "caveat",
)

#: Sample-map layout.
SAMPLE_MAP_COLUMNS: tuple[str, ...] = (
    "sample_key",
    "condition",
    "time_min",
    "replicate",
    "replicate_index",
    "baseline_sample_key",
    "study",
    "cell_line",
    "enrichment_method",
    "enrichment_fraction",
    "stimulus",
    "dose_ng_per_ml",
    "sample_name",
    "run_id",
    "search_set_id",
    "xlsx_tab",
    "source_row",
)

#: Normalized relative panel layout.
NORMALIZED_PANEL_COLUMNS: tuple[str, ...] = (
    "panel_id",
    "panel_role",
    "gene",
    "accession",
    "site_key",
    "residue",
    "position",
    "sample_key",
    "condition",
    "time_min",
    "replicate",
    "baseline_sample_key",
    "status",
    "missing_reason",
    "relative_status",
    "relative_missing_reason",
    "source_rows",
    "log2_intensity",
    "baseline_log2",
    "relative_log2",
    "n_peptide_rows",
    "n_positive_peptides",
    "n_distinct_intensities",
    "protein_adjusted",
    "gauge_id",
    "enrichment_method",
    "relative_unit",
)

#: Site-observation layout (descriptive support table for QC).
SITE_OBSERVATION_COLUMNS: tuple[str, ...] = (
    "site_key",
    "accession",
    "gene",
    "residue",
    "position",
    "enrichment_method",
    "sample_key",
    "condition",
    "time_min",
    "replicate",
    "status",
    "missing_reason",
    "source_rows",
    "intensity",
    "log2_intensity",
    "n_peptide_rows",
    "n_positive_peptides",
    "n_distinct_intensities",
)

#: Exclusion-ledger layout.
EXCLUSION_LEDGER_COLUMNS: tuple[str, ...] = (
    "scope",
    "reason",
    "residue",
    "n_peptide_rows",
    "n_sites",
    "example_site_keys",
    "rule",
)

#: Output file names of a K-1 rebuild (data products plus provenance).
OUTPUT_FILES: tuple[str, ...] = (
    "exclusions.tsv",
    "normalized_panel.tsv",
    "qc_manifest.json",
    "sample_map.tsv",
    "site_observations.tsv",
    "source_lock.json",
)

#: Data products covered by ``dataset_sha256``; ``source_lock.json`` embeds the
#: caller-local evidence path and is provenance only, so it is excluded.
DATASET_FILES: tuple[str, ...] = (
    "exclusions.tsv",
    "normalized_panel.tsv",
    "qc_manifest.json",
    "sample_map.tsv",
    "site_observations.tsv",
)

#: Output roles recorded in the source lock.
OUTPUT_ROLES: Mapping[str, str] = MappingProxyType(
    {
        "exclusions.tsv": "exclusion_ledger",
        "normalized_panel.tsv": "normalized_relative_panel",
        "qc_manifest.json": "qc_manifest",
        "sample_map.tsv": "sample_map",
        "site_observations.tsv": "site_observations",
        "source_lock.json": "source_lock",
    }
)

OUTPUT_SCHEMAS: Mapping[str, str] = MappingProxyType(
    {
        "exclusions.tsv": EXCLUSION_LEDGER_SCHEMA,
        "normalized_panel.tsv": NORMALIZED_PANEL_SCHEMA,
        "qc_manifest.json": QC_MANIFEST_SCHEMA,
        "sample_map.tsv": SAMPLE_MAP_SCHEMA,
        "site_observations.tsv": SITE_OBSERVATION_SCHEMA,
        "source_lock.json": SOURCE_LOCK_SCHEMA,
    }
)

#: Error/diagnostic codes reused from the registered base catalogs.
_FAIL = partial(contract_fail, stage="schema", object_ref=("stage_k_data",))

_ACCESSION = re.compile(r"^[A-Z0-9]{6,10}$")
_SITE_REF = re.compile(r"^(?P<accession>[A-Z0-9]{6,10})_(?P<residue>[A-Z])(?P<position>[0-9]{1,6})$")
_POSITION = re.compile(r"^[0-9]{1,6}$")
_REPLICATE = re.compile(r"^rep([1-9])$")
_SHA256_TEXT = re.compile(r"^[0-9a-f]{64}$")
_SITE_KEY = re.compile(r"^[A-Z0-9]{6,10}_[A-Z][0-9]{1,6}$")


# ---------------------------------------------------------------------------
# Strict-schema helpers


def _wrong(code: str, path: str, expected: Any, actual: Any, *, remedy: str = "") -> None:
    _FAIL(code, path, expected, actual, remedy=remedy)


def _text(value: Any, path: str, *, nonempty: bool = True) -> str:
    if not isinstance(value, str):
        _wrong("E-SCHEMA-001", path, "a string", value)
    text = value.strip()
    if nonempty and not text:
        _wrong("E-SCHEMA-001", path, "a non-empty string", value)
    return text


def _scalar_text(value: Any, path: str) -> str:
    """Coerce a scalar provenance cell (string or number) to a non-empty string."""

    if isinstance(value, bool):
        _wrong("E-SCHEMA-001", path, "a string or numeric scalar", value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, str) and value.strip():
        return value.strip()
    _wrong("E-SCHEMA-001", path, "a string or numeric scalar", value)


def _optional_text(value: Any, path: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        _wrong("E-SCHEMA-001", path, "a string or null", value)
    text = value.strip()
    return text or None


def _positive_int(value: Any, path: str, *, maximum: int = 1_000_000) -> int:
    if isinstance(value, bool):
        _wrong("E-SCHEMA-001", path, "a positive integer", value)
    number: int | None = None
    if isinstance(value, int):
        number = value
    elif isinstance(value, float) and float(value).is_integer():
        number = int(value)
    elif isinstance(value, str) and _POSITION.match(value.strip()):
        number = int(value.strip())
    if number is None or not 1 <= number <= maximum:
        _wrong("E-SCHEMA-001", path, "a positive integer", value)
    return number


def _number(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _wrong("E-SCHEMA-001", path, "a finite real number", value)
    number = float(value)
    if not math.isfinite(number):
        _wrong("E-NUM-001", path, "a finite real number", value)
    return number


def _sha256_text(value: Any, path: str) -> str:
    text = _text(value, path)
    if not _SHA256_TEXT.match(text):
        _wrong("E-REF-001", path, "a lowercase SHA-256 hex digest", value)
    return text


def _format_float(value: float | None, decimals: int = 6) -> str:
    if value is None:
        return ""
    if not math.isfinite(value):
        _wrong("E-NUM-001", "/value", "a finite number", value)
    return f"{value:.{decimals}f}"


def _round_float(value: float, decimals: int = 6) -> float:
    return round(float(value), decimals)


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf-8")


def _tsv_bytes(columns: Sequence[str], rows: Iterable[Sequence[str]]) -> bytes:
    lines: list[str] = ["\t".join(columns)]
    for row in rows:
        cells = tuple(str(cell) for cell in row)
        if len(cells) != len(columns):
            _wrong("E-SCHEMA-001", "/table", f"{len(columns)} columns", len(cells))
        for cell in cells:
            if "\t" in cell or "\n" in cell or "\r" in cell:
                _wrong("E-SCHEMA-001", "/table", "a tab/newline-free cell", cell)
        lines.append("\t".join(cells))
    return ("\n".join(lines) + "\n").encode("utf-8")


def _dataset_digest(digests: Mapping[str, str]) -> str:
    payload = {name: digests[name] for name in sorted(digests)}
    return _sha256_bytes(_canonical_json_bytes(payload))


# ---------------------------------------------------------------------------
# Frozen relative panel (design §3 table)

_REQUIRED_ROLE = "required"
_AUXILIARY_ROLE = "auxiliary"
PANEL_ROLES = frozenset({_REQUIRED_ROLE, _AUXILIARY_ROLE})


@dataclass(frozen=True)
class PanelMember:
    """One frozen relative-panel site (public UniProt/design metadata only)."""

    panel_id: str
    gene: str
    accession: str
    residue: str
    position: int
    role: str
    design_use: str
    caveat: str

    @property
    def site_key(self) -> str:
        return f"{self.accession}_{self.residue}{self.position}"

    def to_row(self) -> tuple[str, ...]:
        return (
            self.panel_id,
            self.gene,
            self.accession,
            self.residue,
            str(self.position),
            self.role,
            self.site_key,
            self.design_use,
            self.caveat,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "panel_id": self.panel_id,
            "gene": self.gene,
            "accession": self.accession,
            "residue": self.residue,
            "position": self.position,
            "role": self.role,
            "site_key": self.site_key,
            "design_use": self.design_use,
            "caveat": self.caveat,
        }


#: Frozen relative panel of design §3.  Eight required members cover the
#: receptor, adaptor, ERK terminal and conditional branch proxies; PLCG1 Y783
#: is a frozen auxiliary readout that is excluded from the RAF feedback score.
PANEL_MEMBERS: tuple[PanelMember, ...] = (
    PanelMember(
        panel_id="K1-P01",
        gene="EGFR",
        accession="P00533",
        residue="Y",
        position=1110,
        role=_REQUIRED_ROLE,
        design_use="required receptor pY proxy (independent site, one of two)",
        caveat="Neither EGFR site yields a membrane/endosomal fraction or absolute activity.",
    ),
    PanelMember(
        panel_id="K1-P02",
        gene="EGFR",
        accession="P00533",
        residue="Y",
        position=1172,
        role=_REQUIRED_ROLE,
        design_use="required receptor pY proxy (independent site, one of two)",
        caveat="Neither EGFR site yields a membrane/endosomal fraction or absolute activity.",
    ),
    PanelMember(
        panel_id="K1-P03",
        gene="SHC1",
        accession="P29353",
        residue="Y",
        position=427,
        role=_REQUIRED_ROLE,
        design_use="required proximal adaptor pY proxy",
        caveat="SHC1 phosphorylation is not the GRB2:SOS recruitment amount.",
    ),
    PanelMember(
        panel_id="K1-P04",
        gene="MAPK1",
        accession="P28482",
        residue="Y",
        position=187,
        role=_REQUIRED_ROLE,
        design_use="required ERK terminal-response proxy (MAPK1 member)",
        caveat="A single pY readout does not determine dual-site phosphorylation or catalytic activity.",
    ),
    PanelMember(
        panel_id="K1-P05",
        gene="MAPK3",
        accession="P27361",
        residue="Y",
        position=204,
        role=_REQUIRED_ROLE,
        design_use="required ERK terminal-response proxy (MAPK3 member)",
        caveat="A single pY readout does not determine dual-site phosphorylation or catalytic activity.",
    ),
    PanelMember(
        panel_id="K1-P06",
        gene="GAB1",
        accession="Q13480",
        residue="Y",
        position=659,
        role=_REQUIRED_ROLE,
        design_use="conditionally required GAB1/SHP2 candidate proxy",
        caveat="One GAB1 site and SHP2 phosphorylation do not prove dual-site docking or phosphatase activity.",
    ),
    PanelMember(
        panel_id="K1-P07",
        gene="PTPN11",
        accession="Q06124",
        residue="Y",
        position=542,
        role=_REQUIRED_ROLE,
        design_use="conditionally required SHP2 candidate proxy",
        caveat="One SHP2 site does not prove phosphatase activity or positive-loop closure.",
    ),
    PanelMember(
        panel_id="K1-P08",
        gene="CBL",
        accession="P22681",
        residue="Y",
        position=674,
        role=_REQUIRED_ROLE,
        design_use="conditionally required CBL candidate proxy",
        caveat="Only constrains CBL-related relative response, not E3 activity, receptor ubiquitination or degradation.",
    ),
    PanelMember(
        panel_id="K1-P09",
        gene="PLCG1",
        accession="P19174",
        residue="Y",
        position=783,
        role=_AUXILIARY_ROLE,
        design_use="frozen auxiliary proximal-branch readout",
        caveat="Excluded from the RAF feedback primary score; failure blocks only its dependent claims.",
    ),
)

PANEL_BY_SITE_KEY: Mapping[str, PanelMember] = MappingProxyType(
    {member.site_key: member for member in PANEL_MEMBERS}
)

REQUIRED_PANEL_SITE_KEYS: tuple[str, ...] = tuple(
    member.site_key for member in PANEL_MEMBERS if member.role == _REQUIRED_ROLE
)
AUXILIARY_PANEL_SITE_KEYS: tuple[str, ...] = tuple(
    member.site_key for member in PANEL_MEMBERS if member.role == _AUXILIARY_ROLE
)


@dataclass(frozen=True)
class Panel:
    """A validated frozen relative panel plus its table digest."""

    members: tuple[PanelMember, ...]
    sha256: str
    source: str

    @property
    def site_keys(self) -> tuple[str, ...]:
        return tuple(member.site_key for member in self.members)

    def by_site_key(self) -> Mapping[str, PanelMember]:
        return MappingProxyType({member.site_key: member for member in self.members})

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": PANEL_SCHEMA,
            "members": [member.to_dict() for member in self.members],
            "required_members": list(REQUIRED_PANEL_SITE_KEYS),
            "auxiliary_members": list(AUXILIARY_PANEL_SITE_KEYS),
        }


def panel_payload() -> bytes:
    """Return the canonical committed panel-table bytes (self-authored metadata)."""

    return _tsv_bytes(PANEL_COLUMNS, (member.to_row() for member in PANEL_MEMBERS))


def validate_panel(panel: Panel) -> Panel:
    """Validate the frozen panel contract (completeness, roles, uniqueness)."""

    if not isinstance(panel, Panel):
        _wrong("E-SCHEMA-001", "/panel", "a Panel", type(panel).__name__)
    members = panel.members
    if not members:
        _wrong("E-SCHEMA-001", "/panel/members", "at least one panel member", len(members))
    ids: set[str] = set()
    site_keys: set[str] = set()
    for member in members:
        if not isinstance(member, PanelMember):
            _wrong("E-SCHEMA-001", "/panel/members", "PanelMember records", type(member).__name__)
        if member.panel_id in ids:
            _wrong("E-SCHEMA-001", "/panel/members/panel_id", "unique panel ids", member.panel_id)
        ids.add(member.panel_id)
        if member.role not in PANEL_ROLES:
            _wrong("E-SCHEMA-001", "/panel/members/role", f"one of {sorted(PANEL_ROLES)}", member.role)
        if not _ACCESSION.match(member.accession):
            _wrong("E-SCHEMA-001", "/panel/members/accession", "a UniProt accession", member.accession)
        if member.residue not in {"S", "T", "Y"}:
            _wrong("E-SCHEMA-001", "/panel/members/residue", "one of S/T/Y", member.residue)
        _positive_int(member.position, "/panel/members/position")
        if member.site_key in site_keys:
            _wrong("E-SCHEMA-001", "/panel/members/site_key", "unique panel site keys", member.site_key)
        site_keys.add(member.site_key)
        _text(member.gene, "/panel/members/gene")
        _text(member.design_use, "/panel/members/design_use")
        _text(member.caveat, "/panel/members/caveat")
    expected_required = tuple(
        member.site_key for member in PANEL_MEMBERS if member.role == _REQUIRED_ROLE
    )
    actual_required = tuple(member.site_key for member in members if member.role == _REQUIRED_ROLE)
    if actual_required != expected_required:
        _wrong(
            "E-SCHEMA-001",
            "/panel/members/required",
            f"the frozen required panel {list(expected_required)}",
            list(actual_required),
        )
    actual_auxiliary = tuple(member.site_key for member in members if member.role == _AUXILIARY_ROLE)
    if actual_auxiliary != AUXILIARY_PANEL_SITE_KEYS:
        _wrong(
            "E-SCHEMA-001",
            "/panel/members/auxiliary",
            f"the frozen auxiliary panel {list(AUXILIARY_PANEL_SITE_KEYS)}",
            list(actual_auxiliary),
        )
    return panel


def load_panel(path: str | Path) -> Panel:
    """Load and validate a committed frozen panel TSV table."""

    panel_path = Path(path)
    if not isinstance(panel_path, Path):
        _wrong("E-REF-001", "/panel", "a panel table path", path)
    if not panel_path.is_file():
        _wrong(
            "E-REF-001",
            "/panel",
            "a readable frozen panel TSV",
            panel_path.name,
            remedy="pass --panel with the committed tests/fixtures/stage_k_data/panel.tsv",
        )
    raw = panel_path.read_bytes()
    rows = _read_tsv_rows(raw, PANEL_COLUMNS, "/panel", allow_extra_columns=False)
    members: list[PanelMember] = []
    for table_row in rows:
        row_number = table_row.row_number
        values = table_row.values
        member = PanelMember(
            panel_id=_text(values["panel_id"], f"/panel/row{row_number}/panel_id"),
            gene=_text(values["gene"], f"/panel/row{row_number}/gene"),
            accession=_text(values["accession"], f"/panel/row{row_number}/accession"),
            residue=_text(values["residue"], f"/panel/row{row_number}/residue"),
            position=_positive_int(values["position"], f"/panel/row{row_number}/position"),
            role=_text(values["role"], f"/panel/row{row_number}/role"),
            design_use=_text(values["design_use"], f"/panel/row{row_number}/design_use"),
            caveat=_text(values["caveat"], f"/panel/row{row_number}/caveat"),
        )
        expected_key = f"{member.accession}_{member.residue}{member.position}"
        if _text(values["site_key"], f"/panel/row{row_number}/site_key") != expected_key:
            _wrong(
                "E-SCHEMA-001",
                f"/panel/row{row_number}/site_key",
                expected_key,
                values["site_key"],
            )
        members.append(member)
    panel = Panel(
        members=tuple(members),
        sha256=_sha256_bytes(raw),
        source="committed_panel_table",
    )
    return validate_panel(panel)


def embedded_panel() -> Panel:
    """Return the frozen panel carried by this module (used for the synthetic fixture)."""

    raw = panel_payload()
    return Panel(members=PANEL_MEMBERS, sha256=_sha256_bytes(raw), source="embedded_frozen_panel")


def default_panel_path() -> Path:
    """Return the committed frozen panel table path."""

    return Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "stage_k_data" / "panel.tsv"


# ---------------------------------------------------------------------------
# Table readers (xlsx read-only streaming and committed TSV)


@dataclass(frozen=True)
class TableRow:
    row_number: int
    values: Mapping[str, Any]


def _column_index(
    header: Sequence[str],
    required: Sequence[str],
    *,
    path: str,
    allow_extra_columns: bool,
) -> Mapping[str, int]:
    names = tuple(header)
    seen: dict[str, int] = {}
    for index, name in enumerate(names):
        if not name:
            continue
        if name in seen:
            _wrong("E-SCHEMA-001", f"{path}/header", "unique column names", name)
        seen[name] = index
    missing = [name for name in required if name not in seen]
    if missing:
        _wrong(
            "E-SCHEMA-001",
            f"{path}/header",
            f"columns {list(required)}",
            f"missing {missing}",
        )
    if not allow_extra_columns:
        extras = [name for name in names if name not in required]
        if extras:
            _wrong("E-SCHEMA-001", f"{path}/header", "no undeclared columns", extras)
    return MappingProxyType({name: seen[name] for name in required})


def _iter_mapped_rows(
    raw_rows: Iterable[Sequence[Any]],
    *,
    required: Sequence[str],
    path: str,
    allow_extra_columns: bool = False,
) -> Iterator[TableRow]:
    index: Mapping[str, int] | None = None
    row_number = 0
    for values in raw_rows:
        row_number += 1
        cells = tuple(values)
        if all(cell is None or (isinstance(cell, str) and not cell.strip()) for cell in cells):
            continue
        if index is None:
            header = tuple("" if cell is None else str(cell).strip() for cell in cells)
            index = _column_index(
                header, required, path=path, allow_extra_columns=allow_extra_columns
            )
            continue
        yield TableRow(
            row_number=row_number,
            values=MappingProxyType({name: cells[position] for name, position in index.items()}),
        )
    if index is None:
        _wrong("E-SCHEMA-001", f"{path}/header", f"columns {list(required)}", "no header row")


def _iter_tsv_raw(raw: bytes, path: str) -> Iterator[tuple[Any, ...]]:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        _wrong("E-SCHEMA-001", f"{path}/header", "UTF-8 encoded TSV bytes", str(exc))
    for line in text.split("\n"):
        if not line.strip():
            continue
        yield tuple(line.split("\t"))


def _read_tsv_rows(
    raw: bytes,
    required: Sequence[str],
    path: str,
    *,
    allow_extra_columns: bool = False,
) -> tuple[TableRow, ...]:
    return tuple(
        _iter_mapped_rows(
            _iter_tsv_raw(raw, path),
            required=required,
            path=path,
            allow_extra_columns=allow_extra_columns,
        )
    )


def read_tsv_table(
    path: str | Path,
    columns: Sequence[str],
    *,
    allow_extra_columns: bool = False,
) -> tuple[TableRow, ...]:
    """Read a committed UTF-8 TSV table with the fixed column mapping."""

    table_path = Path(path)
    if not table_path.is_file():
        _wrong("E-REF-001", "/table", "a readable UTF-8 TSV table", table_path.name)
    return _read_tsv_rows(
        table_path.read_bytes(),
        columns,
        f"/table/{table_path.name}",
        allow_extra_columns=allow_extra_columns,
    )


def _iter_xlsx_raw(path: Path, sheet: str) -> Iterator[tuple[Any, ...]]:
    try:
        from openpyxl import load_workbook
    except ImportError as exc:  # pragma: no cover - depends on the local venv
        _wrong(
            "E-REF-001",
            "/evidence",
            "the openpyxl reader for the EV2 workbook",
            "openpyxl is not installed",
            remedy="install 'openpyxl>=3.1,<4' in the local analysis environment",
        )
    try:
        workbook = load_workbook(path, read_only=True, data_only=True)
    except OSError as exc:
        _wrong("E-REF-001", "/evidence", "a readable EV2 workbook", type(exc).__name__)
    except Exception as exc:  # noqa: BLE001 - malformed zip/xlsx is a source failure
        _wrong(
            "E-REF-001",
            "/evidence",
            "a readable .xlsx (Office Open XML) workbook",
            f"{type(exc).__name__}: {exc}",
        )
    try:
        if sheet not in workbook.sheetnames:
            _wrong(
                "E-REF-001",
                "/evidence/sheets",
                f"a workbook containing {sheet!r}",
                f"missing; sheets are {list(workbook.sheetnames)[:6]}...",
            )
        worksheet = workbook[sheet]
        for values in worksheet.iter_rows(values_only=True):
            yield tuple(values)
    finally:
        workbook.close()


def iter_evidence_rows(
    path: str | Path,
    *,
    sheet: str,
    columns: Sequence[str],
    allow_extra_columns: bool = False,
) -> Iterator[TableRow]:
    """Stream one fixed EV2 worksheet read-only; formulas/macros are never executed."""

    evidence_path = Path(path)
    yield from _iter_mapped_rows(
        _iter_xlsx_raw(evidence_path, sheet),
        required=columns,
        path=f"/evidence/{sheet}",
        allow_extra_columns=allow_extra_columns,
    )


def read_evidence_table(
    path: str | Path,
    *,
    sheet: str,
    columns: Sequence[str],
    allow_extra_columns: bool = False,
) -> tuple[TableRow, ...]:
    """Read one small EV2 worksheet fully (used for the ``sample key`` sheet)."""

    return tuple(
        iter_evidence_rows(
            path,
            sheet=sheet,
            columns=columns,
            allow_extra_columns=allow_extra_columns,
        )
    )


# ---------------------------------------------------------------------------
# Source lock: path, bytes, SHA-256 and license acknowledgement


@dataclass(frozen=True)
class EvidenceFingerprint:
    """A caller-pinned, byte-verified local evidence file."""

    path: str
    bytes: int
    sha256: str


def verify_evidence_file(
    path: str | Path | None,
    *,
    expected_sha256: str | None,
    expected_bytes: int | None = None,
) -> EvidenceFingerprint:
    """Verify a caller-pinned local EV2 path, byte count and SHA-256.

    All three are mandatory local-mode admission inputs: a missing path, a
    missing caller-pinned digest, a size mismatch or a digest mismatch refuses
    before any workbook content is read.
    """

    if path is None or (isinstance(path, str) and not path.strip()):
        _wrong(
            "E-REF-001",
            "/evidence/path",
            "a caller-provided local EV2 workbook path",
            path,
            remedy="pass --evidence PATH; K-1 never downloads by default",
        )
    evidence_path = Path(path).expanduser()
    if not evidence_path.is_file():
        _wrong(
            "E-REF-001",
            "/evidence/path",
            "an existing readable regular file",
            evidence_path.name,
        )
    if expected_sha256 is None or (isinstance(expected_sha256, str) and not expected_sha256.strip()):
        _wrong(
            "E-REF-001",
            "/evidence/sha256",
            "a caller-pinned expected SHA-256 (the source lock digest)",
            expected_sha256,
            remedy="pass --sha256 with the reviewed EV2 digest",
        )
    pinned = _sha256_text(expected_sha256, "/evidence/sha256")
    actual_bytes = evidence_path.stat().st_size
    if expected_bytes is not None:
        if isinstance(expected_bytes, bool) or not isinstance(expected_bytes, int) or expected_bytes < 0:
            _wrong("E-REF-001", "/evidence/bytes", "a non-negative integer byte count", expected_bytes)
        if actual_bytes != expected_bytes:
            _wrong(
                "E-REF-001",
                "/evidence/bytes",
                expected_bytes,
                actual_bytes,
                remedy="the evidence file is not the reviewed EV2 revision; stop",
            )
    actual_sha = _sha256_path(evidence_path)
    if actual_sha != pinned:
        _wrong(
            "E-REF-001",
            "/evidence/sha256",
            pinned,
            actual_sha,
            remedy="the evidence bytes differ from the reviewed EV2 digest; stop",
        )
    return EvidenceFingerprint(path=str(evidence_path), bytes=actual_bytes, sha256=actual_sha)


def require_license_ack(license_ack: str | None) -> str:
    """Require the explicit CC0 1.0 acknowledgement token for local parsing."""

    if license_ack is None or (isinstance(license_ack, str) and not license_ack.strip()):
        _wrong(
            "E-REF-001",
            "/license/acknowledged",
            f"an explicit {LICENSE_ID} dataset license acknowledgement",
            license_ack,
            remedy="pass --ack-license CC0-1.0 after reviewing the Dataset EV2 file-level license",
        )
    acknowledged = _text(license_ack, "/license/acknowledged")
    if acknowledged != LICENSE_ID:
        _wrong(
            "E-REF-001",
            "/license/acknowledged",
            LICENSE_ID,
            acknowledged,
            remedy="the reviewed Dataset EV2 license is CC0-1.0; no other acknowledgement is accepted",
        )
    return acknowledged


# ---------------------------------------------------------------------------
# Sample map: strict 5 x 6 grid with matched untreated baseline

EV2_POLICY_ID = "ev2_hela_egf_timecourse"
SYNTHETIC_POLICY_ID = "stage_k_synthetic"


@dataclass(frozen=True)
class SampleMapPolicy:
    """The declared study/plate context a sample key sheet must match."""

    policy_id: str
    experiment: str
    enrichment_fraction: str
    tab_marker: str
    study: str
    cell_line: str
    enrichment_method: str
    stimulus: str
    dose_ng_per_ml: float


#: Reviewed EV2 context (design §1: single HeLa EGF time course, pTyr R2HaPpY).
EV2_POLICY = SampleMapPolicy(
    policy_id=EV2_POLICY_ID,
    experiment="HeLaEGFtimecourse",
    enrichment_fraction=ENRICHMENT_FRACTION,
    tab_marker="9 - EGF temporal",
    study=STUDY_ID,
    cell_line=CELL_LINE,
    enrichment_method=ENRICHMENT_METHOD,
    stimulus=STIMULUS,
    dose_ng_per_ml=DOSE_NG_PER_ML,
)

#: Fixture policy: same pipeline shape, explicitly synthetic provenance.
SYNTHETIC_POLICY = SampleMapPolicy(
    policy_id=SYNTHETIC_POLICY_ID,
    experiment="stage_k_synthetic",
    enrichment_fraction="pTyr",
    tab_marker="9 - EGF temporal",
    study="stage_k_synthetic",
    cell_line="SYNTHETIC",
    enrichment_method="SYNTHETIC_R2HaPpY",
    stimulus="EGF",
    dose_ng_per_ml=DOSE_NG_PER_ML,
)


def sample_key_for(time_min: int, replicate_index: int) -> str:
    """Return the anonymized deterministic sample key for one grid cell."""

    if time_min not in TIME_POINTS_MIN:
        _wrong("E-MAP-001", "/sample_key", f"one of {list(TIME_POINTS_MIN)}", time_min)
    if not 1 <= replicate_index <= len(REPLICATES):
        _wrong("E-MAP-001", "/sample_key", f"1..{len(REPLICATES)}", replicate_index)
    return f"k1.t{time_min:02d}.r{replicate_index}"


@dataclass(frozen=True)
class SampleRecord:
    """One verified grid cell, resolved to its raw EV2 sample identity."""

    sample_key: str
    condition: str
    time_min: int
    replicate: str
    replicate_index: int
    baseline_sample_key: str
    sample_name: str
    run_id: str
    search_set_id: str
    xlsx_tab: str
    source_row: int
    study: str
    cell_line: str
    enrichment_method: str
    enrichment_fraction: str
    stimulus: str
    dose_ng_per_ml: float

    def to_row(self) -> tuple[str, ...]:
        return (
            self.sample_key,
            self.condition,
            str(self.time_min),
            self.replicate,
            str(self.replicate_index),
            self.baseline_sample_key,
            self.study,
            self.cell_line,
            self.enrichment_method,
            self.enrichment_fraction,
            self.stimulus,
            _format_float(self.dose_ng_per_ml),
            self.sample_name,
            self.run_id,
            self.search_set_id,
            self.xlsx_tab,
            str(self.source_row),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_key": self.sample_key,
            "condition": self.condition,
            "time_min": self.time_min,
            "replicate": self.replicate,
            "replicate_index": self.replicate_index,
            "baseline_sample_key": self.baseline_sample_key,
            "sample_name": self.sample_name,
        }


@dataclass(frozen=True)
class SampleMap:
    """A strictly verified sample grid plus matching diagnostics."""

    policy: SampleMapPolicy
    records: tuple[SampleRecord, ...]
    by_sample_name: Mapping[str, SampleRecord]
    ignored_rows: int
    candidate_rows: int

    @property
    def records_by_key(self) -> Mapping[str, SampleRecord]:
        return MappingProxyType({record.sample_key: record for record in self.records})

    def baseline_of(self, record: SampleRecord) -> SampleRecord:
        return self.by_key(record.baseline_sample_key)

    def by_key(self, sample_key: str) -> SampleRecord:
        for record in self.records:
            if record.sample_key == sample_key:
                return record
        _wrong("E-MAP-001", "/sample_map", "a declared sample key", sample_key)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SAMPLE_MAP_SCHEMA,
            "policy_id": self.policy.policy_id,
            "count": len(self.records),
            "ignored_sample_key_rows": self.ignored_rows,
            "candidate_sample_key_rows": self.candidate_rows,
            "records": [record.to_dict() for record in self.records],
        }

    def tsv_bytes(self) -> bytes:
        return _tsv_bytes(SAMPLE_MAP_COLUMNS, (record.to_row() for record in self.records))


def _sample_name_matches(filename: str, sample_name: str) -> bool:
    """Return true when ``sample_name`` occurs as a delimited token in ``filename``."""

    start = filename.find(sample_name)
    while start != -1:
        before = filename[start - 1] if start > 0 else ""
        end = start + len(sample_name)
        after = filename[end] if end < len(filename) else ""
        if (not before or not before.isalnum()) and (not after or not after.isalnum()):
            return True
        start = filename.find(sample_name, start + 1)
    return False


def _parse_replicate(value: Any, path: str) -> tuple[str, int]:
    text = _text(value, path)
    match = _REPLICATE.match(text)
    if match is None:
        _wrong("E-MAP-001", path, "a replicate label rep1..rep6", text)
    return text, int(match.group(1))


def build_sample_map(
    sample_key_rows: Sequence[TableRow],
    *,
    observed_sample_names: Mapping[str, Any],
    policy: SampleMapPolicy,
) -> SampleMap:
    """Rebuild and verify the strict 5 x 6 sample map from a ``sample key`` sheet.

    Rows outside the declared experiment, enrichment fraction or target
    worksheet are counted as ignored; exactly one candidate must exist for each
    of the 30 (time, replicate) cells, and every observed peptide-table
    ``sample_name`` must resolve to exactly one candidate through its
    ``filename_2`` token (a bijection).  Missing, duplicated, cross-condition or
    unverifiable mappings fail instead of being guessed.
    """

    if not isinstance(policy, SampleMapPolicy):
        _wrong("E-MAP-001", "/sample_key/policy", "a SampleMapPolicy", type(policy).__name__)
    candidates: dict[tuple[int, int], dict[str, Any]] = {}
    ignored = 0
    for row in sample_key_rows:
        values = row.values
        experiment = _optional_text(values.get("experiment"), "/sample_key/experiment")
        fraction = _optional_text(values.get("enrichment/fraction"), "/sample_key/enrichment")
        tab = _optional_text(values.get("xlsx tab name"), "/sample_key/xlsx_tab")
        if experiment != policy.experiment or fraction != policy.enrichment_fraction:
            ignored += 1
            continue
        if tab is None or policy.tab_marker not in tab:
            ignored += 1
            continue
        condition = _text(values.get("condition"), f"/sample_key/row{row.row_number}/condition")
        time_min = CONDITION_TO_TIME_MIN.get(condition)
        if time_min is None:
            _wrong(
                "E-MAP-001",
                f"/sample_key/row{row.row_number}/condition",
                f"a declared condition {sorted(CONDITION_TO_TIME_MIN)}",
                condition,
            )
        replicate, replicate_index = _parse_replicate(
            values.get("replicate"), f"/sample_key/row{row.row_number}/replicate"
        )
        cell = (time_min, replicate_index)
        if cell in candidates:
            _wrong(
                "E-MAP-001",
                "/sample_key/grid",
                "exactly one sample-key record per (time, replicate) cell",
                f"duplicate cell {cell} at rows {candidates[cell]['row']} and {row.row_number}",
            )
        candidates[cell] = {
            "condition": condition,
            "time_min": time_min,
            "replicate": replicate,
            "replicate_index": replicate_index,
            "search_set_id": _scalar_text(
                values.get("search_set_id"), f"/sample_key/row{row.row_number}/search_set_id"
            ),
            "run_id": _text(values.get("filename_1"), f"/sample_key/row{row.row_number}/filename_1"),
            "filename_2": _text(values.get("filename_2"), f"/sample_key/row{row.row_number}/filename_2"),
            "xlsx_tab": tab,
            "row": row.row_number,
        }
    expected_cells = {
        (time_min, replicate_index)
        for time_min in TIME_POINTS_MIN
        for replicate_index in range(1, len(REPLICATES) + 1)
    }
    missing_cells = sorted(expected_cells - set(candidates))
    if missing_cells:
        _wrong(
            "E-MAP-001",
            "/sample_key/grid",
            "a complete 5 x 6 sample grid",
            f"missing cells {missing_cells}",
            remedy="the sample key cannot be verified; stop instead of guessing a mapping",
        )
    extra_cells = sorted(set(candidates) - expected_cells)
    if extra_cells:  # pragma: no cover - expected_cells is the 5 x 6 grid itself
        _wrong("E-MAP-001", "/sample_key/grid", "a 5 x 6 sample grid", f"extra cells {extra_cells}")

    observed_names = set(observed_sample_names)
    name_to_cell: dict[str, tuple[int, int]] = {}
    cell_to_name: dict[tuple[int, int], str] = {}
    for cell in sorted(candidates):
        record = candidates[cell]
        matches = sorted(
            name for name in observed_names if _sample_name_matches(record["filename_2"], name)
        )
        if len(matches) != 1:
            _wrong(
                "E-MAP-001",
                f"/sample_key/row{record['row']}/filename_2",
                "exactly one peptide-table sample_name token",
                f"matched {matches}",
                remedy=(
                    "the peptide-table sample name cannot be resolved unambiguously from the "
                    "sample key; stop instead of stitching samples"
                ),
            )
        name = matches[0]
        if name in name_to_cell:
            _wrong(
                "E-MAP-001",
                "/sample_key/sample_name",
                "a bijection between sample-key records and peptide sample names",
                f"{name} matched cells {name_to_cell[name]} and {cell}",
            )
        name_to_cell[name] = cell
        cell_to_name[cell] = name
    unmapped_names = sorted(observed_names - set(name_to_cell))
    if unmapped_names:
        _wrong(
            "E-MAP-001",
            "/sample_key/sample_name",
            "every peptide-table sample_name mapped by the sample key",
            f"unmapped {unmapped_names}",
        )

    records: list[SampleRecord] = []
    untreated: dict[int, str] = {}
    for cell in sorted(candidates):
        record = candidates[cell]
        time_min, replicate_index = cell
        if time_min == 0:
            untreated[replicate_index] = sample_key_for(0, replicate_index)
    for cell in sorted(candidates):
        record = candidates[cell]
        time_min, replicate_index = cell
        sample_key = sample_key_for(time_min, replicate_index)
        baseline_key = untreated.get(replicate_index)
        if baseline_key is None:  # pragma: no cover - grid completeness checked above
            _wrong("E-MAP-001", "/sample_key/grid", "a matched untreated cell", replicate_index)
        observed_metadata = observed_sample_names[cell_to_name[cell]]
        expected_metadata = {(record["time_min"], record["replicate"])}
        if observed_metadata != expected_metadata:
            _wrong(
                "E-MAP-001",
                f"/sample_key/row{record['row']}",
                (
                    f"peptide rows matching time/replicate "
                    f"{record['time_min']}/{record['replicate']}"
                ),
                sorted(observed_metadata),
                remedy="the peptide rows contradict the sample key; stop instead of stitching samples",
            )
        records.append(
            SampleRecord(
                sample_key=sample_key,
                condition=record["condition"],
                time_min=time_min,
                replicate=record["replicate"],
                replicate_index=replicate_index,
                baseline_sample_key=baseline_key,
                sample_name=cell_to_name[cell],
                run_id=record["run_id"],
                search_set_id=record["search_set_id"],
                xlsx_tab=record["xlsx_tab"],
                source_row=record["row"],
                study=policy.study,
                cell_line=policy.cell_line,
                enrichment_method=policy.enrichment_method,
                enrichment_fraction=policy.enrichment_fraction,
                stimulus=policy.stimulus,
                dose_ng_per_ml=policy.dose_ng_per_ml,
            )
        )
    records.sort(key=lambda record: (record.time_min, record.replicate_index))
    return SampleMap(
        policy=policy,
        records=tuple(records),
        by_sample_name=MappingProxyType(
            {record.sample_name: record for record in records}
        ),
        ignored_rows=ignored,
        candidate_rows=len(candidates),
    )


# ---------------------------------------------------------------------------
# Intensity semantics and peptide -> site aggregation


@dataclass(frozen=True)
class DetectionLimit:
    """A declared, provenance-bearing detection or saturation limit.

    Censoring is only ever emitted when a limit is declared with traceable
    provenance; EV2 declares none, so zeros and markers stay unknown missing.
    """

    value: float
    provenance: str

    def __post_init__(self) -> None:
        if not isinstance(self.value, (int, float)) or isinstance(self.value, bool):
            raise TypeError("DetectionLimit.value must be a real number")
        if not math.isfinite(float(self.value)) or float(self.value) <= 0.0:
            raise ValueError("DetectionLimit.value must be finite and strictly positive")
        if not isinstance(self.provenance, str) or not self.provenance.strip():
            raise ValueError("DetectionLimit.provenance must be a non-empty string")


@dataclass(frozen=True)
class IntensityCell:
    """One classified raw intensity cell."""

    status: str
    reason: str | None
    intensity: float | None
    limit: float | None = None
    limit_provenance: str | None = None


def _classify_numeric(value: float, *, detection_limit: DetectionLimit | None, saturation_limit: DetectionLimit | None) -> IntensityCell:
    if not math.isfinite(value):
        return IntensityCell(STATUS_MISSING_UNKNOWN, MISSING_NONFINITE, None)
    if detection_limit is not None and value <= detection_limit.value:
        return IntensityCell(
            STATUS_LEFT_CENSORED,
            None,
            None,
            limit=detection_limit.value,
            limit_provenance=detection_limit.provenance,
        )
    if saturation_limit is not None and value >= saturation_limit.value:
        return IntensityCell(
            STATUS_RIGHT_CENSORED,
            None,
            None,
            limit=saturation_limit.value,
            limit_provenance=saturation_limit.provenance,
        )
    if value > 0.0:
        return IntensityCell(STATUS_OBSERVED, None, value)
    if value == 0.0:
        return IntensityCell(STATUS_MISSING_UNKNOWN, MISSING_ZERO_INTENSITY, None)
    return IntensityCell(STATUS_MISSING_UNKNOWN, MISSING_NEGATIVE_INTENSITY, None)


def classify_intensity_cell(
    value: Any,
    *,
    detection_limit: DetectionLimit | None = None,
    saturation_limit: DetectionLimit | None = None,
) -> IntensityCell:
    """Classify one raw EV2 intensity cell under the frozen missing semantics.

    Empty cells, unavailable markers and zeros stay ``missing_unknown`` with
    distinct reasons; they are never zero-filled or replaced by the minimum.
    Left/right censoring requires a declared :class:`DetectionLimit` with
    provenance, otherwise a nonpositive or out-of-range value stays unknown.
    """

    if value is None:
        return IntensityCell(STATUS_MISSING_UNKNOWN, MISSING_EMPTY_CELL, None)
    if isinstance(value, bool):
        _wrong("E-SCHEMA-001", "/intensity", "a numeric, blank or marker intensity cell", value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return IntensityCell(STATUS_MISSING_UNKNOWN, MISSING_EMPTY_CELL, None)
        if text.lower() in UNAVAILABLE_MARKERS:
            return IntensityCell(STATUS_MISSING_UNKNOWN, MISSING_UNAVAILABLE_MARKER, None)
        try:
            number = float(text)
        except ValueError:
            _wrong(
                "E-SCHEMA-001",
                "/intensity",
                "a numeric, blank or unavailable-marker intensity cell",
                value,
            )
        return _classify_numeric(
            number, detection_limit=detection_limit, saturation_limit=saturation_limit
        )
    if isinstance(value, (int, float)):
        return _classify_numeric(
            float(value), detection_limit=detection_limit, saturation_limit=saturation_limit
        )
    _wrong("E-SCHEMA-001", "/intensity", "a numeric, blank or marker intensity cell", value)


@dataclass(frozen=True)
class SiteRecord:
    """One accepted site key and its traceable entity mapping."""

    site_key: str
    accession: str
    gene: str
    residue: str
    position: int
    enrichment_method: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "site_key": self.site_key,
            "accession": self.accession,
            "gene": self.gene,
            "residue": self.residue,
            "position": self.position,
            "enrichment_method": self.enrichment_method,
        }


@dataclass
class _PairAccumulator:
    n_rows: int = 0
    n_positive: int = 0
    positives: list[float] = field(default_factory=list)
    missing_reasons: list[str] = field(default_factory=list)
    censored: list[tuple[str, float, str]] = field(default_factory=list)
    source_rows: list[int] = field(default_factory=list)


@dataclass(frozen=True)
class AggregatedCell:
    """A resolved site x sample cell."""

    status: str
    reason: str | None
    intensity: float | None
    n_peptide_rows: int
    n_positive_peptides: int
    n_distinct_intensities: int
    limit: float | None = None
    limit_provenance: str | None = None
    source_rows: tuple[int, ...] = ()


def _resolve_pair(accumulator: _PairAccumulator) -> AggregatedCell:
    positives = accumulator.positives
    if positives:
        distinct = len(set(positives))
        return AggregatedCell(
            status=STATUS_OBSERVED,
            reason=None,
            intensity=max(positives),
            n_peptide_rows=accumulator.n_rows,
            n_positive_peptides=accumulator.n_positive,
            n_distinct_intensities=distinct,
            source_rows=tuple(sorted(accumulator.source_rows)),
        )
    if accumulator.censored:
        limits = {(status, value, provenance) for status, value, provenance in accumulator.censored}
        if len(limits) == 1:
            status, value, provenance = next(iter(limits))
            return AggregatedCell(
                status=status,
                reason=None,
                intensity=None,
                n_peptide_rows=accumulator.n_rows,
                n_positive_peptides=0,
                n_distinct_intensities=0,
                limit=value,
                limit_provenance=provenance,
                source_rows=tuple(sorted(accumulator.source_rows)),
            )
        reason = MISSING_MIXED_CENSORED
    elif accumulator.missing_reasons:
        unique = set(accumulator.missing_reasons)
        reason = unique.pop() if len(unique) == 1 else MISSING_MIXED_REASONS
    else:  # pragma: no cover - an accumulator always records something
        reason = MISSING_MIXED_REASONS
    return AggregatedCell(
        status=STATUS_MISSING_UNKNOWN,
        reason=reason,
        intensity=None,
        n_peptide_rows=accumulator.n_rows,
        n_positive_peptides=0,
        n_distinct_intensities=0,
        source_rows=tuple(sorted(accumulator.source_rows)),
    )


@dataclass(frozen=True)
class ExclusionRecord:
    """One aggregated exclusion-ledger row."""

    scope: str
    reason: str
    residue: str
    n_peptide_rows: int
    site_keys: tuple[str, ...]

    def to_row(self) -> tuple[str, ...]:
        return (
            self.scope,
            self.reason,
            self.residue,
            str(self.n_peptide_rows),
            str(len(self.site_keys)),
            ";".join(self.site_keys[:5]),
            EXCLUSION_RULES[self.reason],
        )


@dataclass(frozen=True)
class AggregatedEvidence:
    """Accepted site registry, resolved cells, sample metadata and exclusions."""

    site_registry: Mapping[str, SiteRecord]
    pairs: Mapping[tuple[str, str], AggregatedCell]
    sample_metadata: Mapping[str, frozenset[tuple[int, str]]]
    exclusions: tuple[ExclusionRecord, ...]
    counts: Mapping[str, int]
    non_py_site_keys: tuple[str, ...]

    def cell(self, sample_name: str, site_key: str) -> AggregatedCell | None:
        return self.pairs.get((sample_name, site_key))


def _parse_site_ref(row: TableRow, *, path: str) -> tuple[str, str, str, int]:
    accession = _text(row.values.get("reference"), f"{path}/reference")
    if not _ACCESSION.match(accession):
        _wrong("E-SCHEMA-001", f"{path}/reference", "a UniProt accession", accession)
    position = _positive_int(row.values.get("mod_position_in_protein"), f"{path}/mod_position_in_protein")
    site_ref = _text(row.values.get("ref"), f"{path}/ref")
    match = _SITE_REF.match(site_ref)
    if match is None:
        _wrong("E-SCHEMA-001", f"{path}/ref", "an accession_residue+position site key", site_ref)
    if match.group("accession") != accession:
        _wrong("E-SCHEMA-001", f"{path}/ref", f"accession {accession}", site_ref)
    if int(match.group("position")) != position:
        _wrong(
            "E-SCHEMA-001",
            f"{path}/ref",
            f"position {position} from mod_position_in_protein",
            site_ref,
        )
    residue = match.group("residue")
    if residue not in {"S", "T", "Y"}:
        _wrong("E-SCHEMA-001", f"{path}/ref", "an S/T/Y site residue", site_ref)
    return accession, residue, site_key_for_ref(accession, residue, position), position


def site_key_for_ref(accession: str, residue: str, position: int) -> str:
    """Return the canonical ``accession_residue+position`` site key."""

    return f"{accession}_{residue}{position}"


def aggregate_peptides(
    peptide_rows: Iterable[TableRow],
    *,
    policy: SampleMapPolicy = EV2_POLICY,
    declared_limits: Mapping[str, DetectionLimit] | None = None,
) -> AggregatedEvidence:
    """Stream peptide rows into accepted pY sites and per-sample site cells.

    Only rows whose site reference parses to an unambiguous
    ``accession + residue + position`` enter the pY matrix; S/T rows are
    ledgered as excluded.  Rendering, molecular weight and formula columns are
    never inspected.  Intensity cells are classified once with the frozen
    missing semantics and then resolved per (sample, site) with the frozen
    ``max_of_positive_peptide_intensities`` rule.
    """

    limits = dict(declared_limits or {})
    for site_key, limit in limits.items():
        if not isinstance(limit, DetectionLimit):
            _wrong("E-SCHEMA-001", "/declared_limits", "DetectionLimit records", site_key)
    site_registry: dict[str, SiteRecord] = {}
    accession_gene: dict[str, str] = {}
    pairs: dict[tuple[str, str], _PairAccumulator] = {}
    sample_metadata: dict[str, set[tuple[int, str]]] = {}
    exclusions: dict[tuple[str, str], list[str]] = {}
    non_py_sites: set[str] = set()
    counts = {
        "peptide_rows_read": 0,
        "peptide_rows_excluded_non_pY": 0,
        "peptide_rows_accepted_pY": 0,
        "peptide_rows_observed": 0,
        "peptide_rows_missing": 0,
        "peptide_rows_censored": 0,
        "duplicate_charge_rows": 0,
    }
    seen_features: set[tuple[str, str, str, str]] = set()
    for row in peptide_rows:
        path = f"/peptides/row{row.row_number}"
        counts["peptide_rows_read"] += 1
        condition = _text(row.values.get("condition"), f"{path}/condition")
        if condition not in CONDITION_TO_TIME_MIN:
            _wrong("E-SCHEMA-001", f"{path}/condition", f"a declared condition {sorted(CONDITION_TO_TIME_MIN)}", condition)
        replicate, _ = _parse_replicate(row.values.get("replicate"), f"{path}/replicate")
        sample_name = _text(row.values.get("sample_name"), f"{path}/sample_name")
        gene = _text(row.values.get("gene"), f"{path}/gene")
        accession, residue, site_key, position = _parse_site_ref(row, path=path)
        sample_metadata.setdefault(sample_name, set()).add(
            (CONDITION_TO_TIME_MIN[condition], replicate)
        )
        existing_gene = accession_gene.get(accession)
        if existing_gene is None:
            accession_gene[accession] = gene
        elif existing_gene != gene:
            _wrong(
                "E-SCHEMA-001",
                f"{path}/gene",
                f"one gene symbol per accession ({existing_gene})",
                gene,
            )
        if residue != "Y":
            counts["peptide_rows_excluded_non_pY"] += 1
            non_py_sites.add(site_key)
            exclusions.setdefault((EXCLUSION_NON_PY, residue), []).append(site_key)
            continue
        record = site_registry.get(site_key)
        if record is None:
            site_registry[site_key] = SiteRecord(
                site_key=site_key,
                accession=accession,
                gene=gene,
                residue=residue,
                position=position,
                enrichment_method=policy.enrichment_method,
            )
        elif record.accession != accession or record.position != position or record.gene != gene:
            _wrong("E-SCHEMA-001", path, f"one consistent entity for {site_key}", record.to_dict())
        counts["peptide_rows_accepted_pY"] += 1
        cell = classify_intensity_cell(
            row.values.get("intensity"),
            detection_limit=limits.get(site_key),
        )
        if cell.status == STATUS_OBSERVED:
            counts["peptide_rows_observed"] += 1
        elif cell.status in {STATUS_LEFT_CENSORED, STATUS_RIGHT_CENSORED}:
            counts["peptide_rows_censored"] += 1
        else:
            counts["peptide_rows_missing"] += 1
        key = (sample_name, site_key)
        accumulator = pairs.get(key)
        if accumulator is None:
            accumulator = _PairAccumulator()
            pairs[key] = accumulator
        accumulator.n_rows += 1
        accumulator.source_rows.append(row.row_number)
        if cell.status == STATUS_OBSERVED:
            accumulator.n_positive += 1
            assert cell.intensity is not None
            accumulator.positives.append(cell.intensity)
        elif cell.status in {STATUS_LEFT_CENSORED, STATUS_RIGHT_CENSORED}:
            assert cell.limit is not None and cell.limit_provenance is not None
            accumulator.censored.append((cell.status, cell.limit, cell.limit_provenance))
        else:
            assert cell.reason is not None
            accumulator.missing_reasons.append(cell.reason)
            exclusions.setdefault((_exclusion_reason(cell.reason), "Y"), []).append(site_key)
        feature = (
            sample_name,
            site_key,
            str(row.values.get("ascore_sequence", "")),
            str(row.values.get("charge", "")),
        )
        if feature in seen_features:
            counts["duplicate_charge_rows"] += 1
        else:
            seen_features.add(feature)
    resolved = {key: _resolve_pair(accumulator) for key, accumulator in pairs.items()}
    records = tuple(
        ExclusionRecord(
            scope="peptide_row",
            reason=reason,
            residue=residue,
            n_peptide_rows=len(site_keys),
            site_keys=tuple(sorted(set(site_keys))),
        )
        for (reason, residue), site_keys in sorted(exclusions.items())
    )
    counts["unique_sites_accepted_pY"] = len(site_registry)
    counts["unique_sites_all_residues"] = len(site_registry) + len(non_py_sites)
    counts["unique_non_pY_sites"] = len(non_py_sites)
    counts["site_sample_cells"] = len(resolved)
    return AggregatedEvidence(
        site_registry=MappingProxyType(dict(site_registry)),
        pairs=MappingProxyType(dict(resolved)),
        sample_metadata=MappingProxyType(
            {name: frozenset(cells) for name, cells in sample_metadata.items()}
        ),
        exclusions=records,
        counts=MappingProxyType(dict(counts)),
        non_py_site_keys=tuple(sorted(non_py_sites)),
    )


def _exclusion_reason(missing_reason: str) -> str:
    mapping = {
        MISSING_ZERO_INTENSITY: EXCLUSION_ZERO,
        MISSING_EMPTY_CELL: EXCLUSION_EMPTY,
        MISSING_UNAVAILABLE_MARKER: EXCLUSION_MARKER,
        MISSING_NEGATIVE_INTENSITY: EXCLUSION_NEGATIVE,
        MISSING_NONFINITE: EXCLUSION_NONFINITE,
    }
    return mapping.get(missing_reason, EXCLUSION_ZERO)


# ---------------------------------------------------------------------------
# Site-observation and normalized-panel rows


@dataclass(frozen=True)
class SiteObservationRow:
    site: SiteRecord
    sample: SampleRecord
    cell: AggregatedCell

    def to_row(self) -> tuple[str, ...]:
        return (
            self.site.site_key,
            self.site.accession,
            self.site.gene,
            self.site.residue,
            str(self.site.position),
            self.site.enrichment_method,
            self.sample.sample_key,
            self.sample.condition,
            str(self.sample.time_min),
            self.sample.replicate,
            self.cell.status,
            self.cell.reason or "",
            ";".join(str(number) for number in self.cell.source_rows),
            _format_float(self.cell.intensity),
            _format_float(None if self.cell.intensity is None else math.log2(self.cell.intensity)),
            str(self.cell.n_peptide_rows),
            str(self.cell.n_positive_peptides),
            str(self.cell.n_distinct_intensities),
        )


@dataclass(frozen=True)
class PanelObservationRow:
    member: PanelMember
    sample: SampleRecord
    cell: AggregatedCell
    baseline_sample: SampleRecord
    baseline_cell: AggregatedCell
    relative_status: str
    relative_missing_reason: str | None
    log2_intensity: float | None
    baseline_log2: float | None
    relative_log2: float | None

    def to_row(self) -> tuple[str, ...]:
        return (
            self.member.panel_id,
            self.member.role,
            self.member.gene,
            self.member.accession,
            self.member.site_key,
            self.member.residue,
            str(self.member.position),
            self.sample.sample_key,
            self.sample.condition,
            str(self.sample.time_min),
            self.sample.replicate,
            self.baseline_sample.sample_key,
            self.cell.status,
            self.cell.reason or "",
            self.relative_status,
            self.relative_missing_reason or "",
            ";".join(str(number) for number in self.cell.source_rows),
            _format_float(self.log2_intensity),
            _format_float(self.baseline_log2),
            _format_float(self.relative_log2),
            str(self.cell.n_peptide_rows),
            str(self.cell.n_positive_peptides),
            str(self.cell.n_distinct_intensities),
            "false",
            GAUGE_ID,
            self.sample.enrichment_method,
            GAUGE_UNIT,
        )


def _missing_cell(reason: str) -> AggregatedCell:
    return AggregatedCell(
        status=STATUS_MISSING_UNKNOWN,
        reason=reason,
        intensity=None,
        n_peptide_rows=0,
        n_positive_peptides=0,
        n_distinct_intensities=0,
    )


def _site_observation_rows(
    aggregated: AggregatedEvidence, sample_map: SampleMap
) -> tuple[SiteObservationRow, ...]:
    rows: list[SiteObservationRow] = []
    for site_key in sorted(aggregated.site_registry):
        site = aggregated.site_registry[site_key]
        for record in sample_map.records:
            cell = aggregated.cell(record.sample_name, site_key)
            if cell is None:
                cell = _missing_cell(MISSING_SITE_NOT_REPORTED)
            rows.append(SiteObservationRow(site=site, sample=record, cell=cell))
    return tuple(rows)


def _panel_observation_rows(
    panel: Panel,
    aggregated: AggregatedEvidence,
    sample_map: SampleMap,
) -> tuple[PanelObservationRow, ...]:
    rows: list[PanelObservationRow] = []
    for member in panel.members:
        for record in sample_map.records:
            cell = aggregated.cell(record.sample_name, member.site_key)
            if cell is None:
                cell = _missing_cell(MISSING_SITE_NOT_REPORTED)
            baseline = sample_map.by_key(record.baseline_sample_key)
            baseline_cell = aggregated.cell(baseline.sample_name, member.site_key)
            if baseline_cell is None:
                baseline_cell = _missing_cell(MISSING_SITE_NOT_REPORTED)
            log2_intensity = (
                math.log2(cell.intensity) if cell.status == STATUS_OBSERVED and cell.intensity else None
            )
            baseline_log2 = (
                math.log2(baseline_cell.intensity)
                if baseline_cell.status == STATUS_OBSERVED and baseline_cell.intensity
                else None
            )
            if cell.status == STATUS_OBSERVED and log2_intensity is not None:
                if baseline_log2 is None:
                    relative_status = RELATIVE_BASELINE_MISSING
                    relative_missing_reason = baseline_cell.reason or MISSING_MIXED_REASONS
                    relative_log2 = None
                else:
                    relative_status = RELATIVE_OBSERVED
                    relative_missing_reason = None
                    relative_log2 = log2_intensity - baseline_log2
            elif cell.status in {STATUS_LEFT_CENSORED, STATUS_RIGHT_CENSORED}:
                relative_status = RELATIVE_CENSORED_NOT_IMPUTED
                relative_missing_reason = None
                relative_log2 = None
            else:
                relative_status = cell.status
                relative_missing_reason = cell.reason
                relative_log2 = None
            rows.append(
                PanelObservationRow(
                    member=member,
                    sample=record,
                    cell=cell,
                    baseline_sample=baseline,
                    baseline_cell=baseline_cell,
                    relative_status=relative_status,
                    relative_missing_reason=relative_missing_reason,
                    log2_intensity=log2_intensity,
                    baseline_log2=baseline_log2,
                    relative_log2=relative_log2,
                )
            )
    return tuple(rows)


# ---------------------------------------------------------------------------
# Product assembly, QC manifest and source lock


@dataclass(frozen=True)
class EvidenceDescriptor:
    """The declared evidence identity recorded in the source lock."""

    evidence_id: str
    kind: str
    file_name: str | None
    path: str | None
    bytes: int | None
    sha256: str | None
    real_data: bool
    sheet_peptides: str = EVIDENCE_SHEET_PEPTIDES
    sheet_sites: str = EVIDENCE_SHEET_SITES
    sheet_sample_key: str = EVIDENCE_SHEET_SAMPLE_KEY

    def to_source_dict(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "kind": self.kind,
            "file_name": self.file_name,
            "path": self.path,
            "bytes": self.bytes,
            "sha256": self.sha256,
            "real_data": self.real_data,
            "sheets": {
                "peptides": self.sheet_peptides,
                "sites_inventory": self.sheet_sites,
                "sample_key": self.sheet_sample_key,
            },
        }


#: The synthetic fixture evidence descriptor (no real bytes, no network).
SYNTHETIC_EVIDENCE = EvidenceDescriptor(
    evidence_id="stage_k_synthetic",
    kind="synthetic",
    file_name=None,
    path=None,
    bytes=None,
    sha256=None,
    real_data=False,
)


@dataclass(frozen=True)
class BuiltDataset:
    """A complete deterministic K-1 rebuild payload."""

    files: Mapping[str, bytes]
    counts: Mapping[str, int]
    digests: Mapping[str, str]
    dataset_sha256: str
    source_lock: Mapping[str, Any]
    qc_manifest: Mapping[str, Any]
    panel: Panel
    sample_map: SampleMap
    panel_rows: tuple[PanelObservationRow, ...]
    site_rows: tuple[SiteObservationRow, ...]


@dataclass(frozen=True)
class LocalRebuildReport:
    """The result of a successful local-only EV2 rebuild."""

    output_dir: str
    files: tuple[str, ...]
    digests: Mapping[str, str]
    dataset_sha256: str
    counts: Mapping[str, int]
    real_data: bool = True
    local_only: bool = True
    network_used: bool = False
    license_acknowledged: str = LICENSE_ID


def _require_license_descriptor(evidence: EvidenceDescriptor) -> None:
    if not isinstance(evidence, EvidenceDescriptor):
        _wrong("E-SCHEMA-001", "/evidence", "an EvidenceDescriptor", type(evidence).__name__)
    if evidence.kind not in {"synthetic", "local_file"}:
        _wrong("E-SCHEMA-001", "/evidence/kind", "synthetic or local_file", evidence.kind)
    if evidence.kind == "local_file" and not (evidence.path and evidence.sha256):
        _wrong("E-REF-001", "/evidence", "a path and SHA-256 for local evidence", evidence.to_source_dict())


def _panel_qc(
    panel: Panel,
    aggregated: AggregatedEvidence,
    panel_rows: Sequence[PanelObservationRow],
) -> dict[str, Any]:
    by_site: dict[str, Any] = {}
    for member in panel.members:
        rows = [row for row in panel_rows if row.member.site_key == member.site_key]
        observed = sum(1 for row in rows if row.cell.status == STATUS_OBSERVED)
        missing = sum(1 for row in rows if row.cell.status == STATUS_MISSING_UNKNOWN)
        censored = len(rows) - observed - missing
        relative_observed = sum(1 for row in rows if row.relative_status == RELATIVE_OBSERVED)
        baseline_missing = sum(1 for row in rows if row.relative_status == RELATIVE_BASELINE_MISSING)
        by_time: dict[str, dict[str, int]] = {}
        for time_min in TIME_POINTS_MIN:
            time_rows = [row for row in rows if row.sample.time_min == time_min]
            by_time[str(time_min)] = {
                "observed": sum(1 for row in time_rows if row.cell.status == STATUS_OBSERVED),
                "missing_unknown": sum(
                    1 for row in time_rows if row.cell.status == STATUS_MISSING_UNKNOWN
                ),
                "relative_observed": sum(
                    1 for row in time_rows if row.relative_status == RELATIVE_OBSERVED
                ),
            }
        observed_gene = (
            aggregated.site_registry[member.site_key].gene
            if member.site_key in aggregated.site_registry
            else None
        )
        by_site[member.site_key] = {
            "panel_id": member.panel_id,
            "role": member.role,
            "gene": member.gene,
            "observed_gene": observed_gene,
            "cells": len(rows),
            "observed": observed,
            "missing_unknown": missing,
            "censored_not_imputed": censored,
            "relative_observed": relative_observed,
            "baseline_missing": baseline_missing,
            "observed_by_time_min": by_time,
            "minimum_observations_per_condition": 3,
            "minimum_observations_met": all(
                by_time[str(time_min)]["observed"] >= 3 for time_min in TIME_POINTS_MIN
            ),
            "conditions_below_minimum": [
                str(time_min)
                for time_min in TIME_POINTS_MIN
                if by_time[str(time_min)]["observed"] < 3
            ],
        }
    required_observed = sum(
        1 for site_key in REQUIRED_PANEL_SITE_KEYS if by_site[site_key]["observed"] > 0
    )
    return {
        "panel_id": "stage_k_relative_panel_v1",
        "members": len(panel.members),
        "required_members": len(REQUIRED_PANEL_SITE_KEYS),
        "auxiliary_members": len(AUXILIARY_PANEL_SITE_KEYS),
        "required_sites_present": required_observed,
        "required_completeness": required_observed == len(REQUIRED_PANEL_SITE_KEYS),
        "by_site_key": by_site,
    }


def _missingness_qc(
    sample_map: SampleMap,
    site_rows: Sequence[SiteObservationRow],
    panel_rows: Sequence[PanelObservationRow],
) -> dict[str, Any]:
    status_counts: dict[str, int] = {STATUS_OBSERVED: 0, STATUS_MISSING_UNKNOWN: 0}
    reason_counts: dict[str, int] = {reason: 0 for reason in sorted(MISSING_VALUES)}
    by_sample: dict[str, Any] = {}
    for record in sample_map.records:
        by_sample[record.sample_key] = {
            "observed": 0,
            "missing_unknown": 0,
            "reasons": {reason: 0 for reason in sorted(MISSING_VALUES)},
        }
    for row in site_rows:
        status_counts[row.cell.status] = status_counts.get(row.cell.status, 0) + 1
        sample_bucket = by_sample[row.sample.sample_key]
        if row.cell.status == STATUS_OBSERVED:
            sample_bucket["observed"] += 1
        else:
            sample_bucket["missing_unknown"] += 1
        if row.cell.reason is not None:
            reason_counts[row.cell.reason] = reason_counts.get(row.cell.reason, 0) + 1
            sample_bucket["reasons"][row.cell.reason] = (
                sample_bucket["reasons"].get(row.cell.reason, 0) + 1
            )
    relative_counts: dict[str, int] = {status: 0 for status in sorted(RELATIVE_STATUS_VALUES)}
    relative_reasons: dict[str, int] = {reason: 0 for reason in sorted(MISSING_VALUES)}
    for row in panel_rows:
        relative_counts[row.relative_status] = relative_counts.get(row.relative_status, 0) + 1
        if row.relative_missing_reason is not None:
            relative_reasons[row.relative_missing_reason] = (
                relative_reasons.get(row.relative_missing_reason, 0) + 1
            )
    return {
        "status_counts": status_counts,
        "reason_counts": reason_counts,
        "relative_status_counts": relative_counts,
        "relative_missing_reason_counts": relative_reasons,
        "by_sample": by_sample,
    }


def _descriptive_normalization(site_rows: Sequence[SiteObservationRow]) -> dict[str, Any]:
    by_sample: dict[str, list[float]] = {}
    for row in site_rows:
        if row.cell.status == STATUS_OBSERVED and row.cell.intensity:
            by_sample.setdefault(row.sample.sample_key, []).append(math.log2(row.cell.intensity))
    centers = {
        key: {
            "n_observed": len(values),
            "median_log2": _round_float(statistics.median(values)) if values else None,
        }
        for key, values in sorted(by_sample.items())
    }
    return {
        "protocol": NORMALIZATION_PROTOCOL,
        "second_global_median_correction_applied": SECOND_NORMALIZATION_APPLIED,
        "author_normalization_preserved": True,
        "descriptive_log2_center_by_sample": centers,
    }


def _exclusion_ledger_bytes(exclusions: Sequence[ExclusionRecord]) -> bytes:
    return _tsv_bytes(EXCLUSION_LEDGER_COLUMNS, (record.to_row() for record in exclusions))


def _site_observation_bytes(rows: Sequence[SiteObservationRow]) -> bytes:
    return _tsv_bytes(SITE_OBSERVATION_COLUMNS, (row.to_row() for row in rows))


def _normalized_panel_bytes(rows: Sequence[PanelObservationRow]) -> bytes:
    return _tsv_bytes(NORMALIZED_PANEL_COLUMNS, (row.to_row() for row in rows))


def build_products(
    *,
    evidence: EvidenceDescriptor,
    peptide_rows: Iterable[TableRow],
    sample_key_rows: Sequence[TableRow],
    panel: Panel,
    policy: SampleMapPolicy = EV2_POLICY,
    declared_limits: Mapping[str, DetectionLimit] | None = None,
    feimac_sensitivity: Mapping[str, Any] | None = None,
) -> BuiltDataset:
    """Assemble the deterministic K-1 products from parsed evidence rows.

    This is the single shared pipeline for the local EV2 path and the
    committed synthetic fixture, so the offline fixture exercises the exact
    production aggregation, normalization, QC and serialization code.
    """

    validate_panel(panel)
    _require_license_descriptor(evidence)
    aggregated = aggregate_peptides(
        peptide_rows, policy=policy, declared_limits=declared_limits
    )
    sample_map = build_sample_map(
        sample_key_rows,
        observed_sample_names=aggregated.sample_metadata,
        policy=policy,
    )
    missing_panel = [
        member.site_key
        for member in panel.members
        if member.site_key not in aggregated.site_registry
    ]
    if missing_panel:
        _wrong(
            "E-OBS-001",
            "/panel/members",
            "every frozen panel site observed at least once in the evidence",
            missing_panel,
            remedy="the panel cannot be projected from this evidence; stop instead of emitting a partial panel",
        )
    for member in panel.members:
        observed_gene = aggregated.site_registry[member.site_key].gene
        if observed_gene != member.gene:
            _wrong(
                "E-MAP-001",
                f"/panel/members/{member.panel_id}/gene",
                member.gene,
                observed_gene,
                remedy="the panel accession/gene mapping does not match the evidence; stop",
            )
    panel_rows = _panel_observation_rows(panel, aggregated, sample_map)
    site_rows = _site_observation_rows(aggregated, sample_map)
    missingness = _missingness_qc(sample_map, site_rows, panel_rows)
    normalization = _descriptive_normalization(site_rows)

    status_counts = missingness["status_counts"]
    observed_cells = status_counts.get(STATUS_OBSERVED, 0)
    missing_cells = status_counts.get(STATUS_MISSING_UNKNOWN, 0)
    censored_cells = len(site_rows) - observed_cells - missing_cells
    panel_observed = sum(1 for row in panel_rows if row.cell.status == STATUS_OBSERVED)
    panel_missing = sum(1 for row in panel_rows if row.cell.status == STATUS_MISSING_UNKNOWN)
    panel_censored = len(panel_rows) - panel_observed - panel_missing
    panel_baseline_missing = sum(
        1 for row in panel_rows if row.relative_status == RELATIVE_BASELINE_MISSING
    )
    counts: dict[str, int] = {
        "samples": len(sample_map.records),
        "time_points": len(TIME_POINTS_MIN),
        "replicates": len(REPLICATES),
        "sample_key_ignored_rows": sample_map.ignored_rows,
        "panel_members": len(panel.members),
        "panel_required_members": len(REQUIRED_PANEL_SITE_KEYS),
        "panel_auxiliary_members": len(AUXILIARY_PANEL_SITE_KEYS),
        "panel_cells": len(panel_rows),
        "panel_observed": panel_observed,
        "panel_missing_unknown": panel_missing,
        "panel_censored_not_imputed": panel_censored,
        "panel_relative_observed": sum(
            1 for row in panel_rows if row.relative_status == RELATIVE_OBSERVED
        ),
        "panel_baseline_missing": panel_baseline_missing,
        "site_observation_rows": len(site_rows),
        "site_sample_cells": observed_cells + missing_cells + censored_cells,
        "site_sample_cells_observed": observed_cells,
        "site_sample_cells_missing_unknown": missing_cells,
        "site_sample_cells_censored": censored_cells,
        "exclusion_rows": len(aggregated.exclusions),
        "peptide_rows_read": aggregated.counts["peptide_rows_read"],
        "peptide_rows_excluded_non_pY": aggregated.counts["peptide_rows_excluded_non_pY"],
        "peptide_rows_accepted_pY": aggregated.counts["peptide_rows_accepted_pY"],
        "peptide_rows_observed": aggregated.counts["peptide_rows_observed"],
        "peptide_rows_missing": aggregated.counts["peptide_rows_missing"],
        "peptide_rows_censored": aggregated.counts["peptide_rows_censored"],
        "duplicate_charge_rows": aggregated.counts["duplicate_charge_rows"],
        "unique_sites_all_residues": aggregated.counts["unique_sites_all_residues"],
        "unique_sites_accepted_pY": aggregated.counts["unique_sites_accepted_pY"],
        "unique_non_pY_sites": aggregated.counts["unique_non_pY_sites"],
    }

    panel_qc = _panel_qc(panel, aggregated, panel_rows)
    sensitivity: dict[str, Any] = {
        "feimac": {
            "used_in_main_dataset": False,
            "independent_replicates": False,
            "evaluated": False,
            "note": (
                "FeIMAC (worksheet 8) is a sensitivity-only measurement; its samples overlap the "
                "R2HaPpY samples and are never counted as independent replicates."
            ),
        }
    }
    if feimac_sensitivity is not None:
        sensitivity["feimac"].update(dict(feimac_sensitivity))
        sensitivity["feimac"]["evaluated"] = True

    qc_manifest: dict[str, Any] = {
        "schema": QC_MANIFEST_SCHEMA,
        "parser": {"id": PARSER_ID, "version": PARSER_VERSION, "network_used": False},
        "evidence": evidence.to_source_dict(),
        "claim_scope": RELATIVE_CLAIM_SCOPE,
        "protein_adjusted": PROTEIN_ADJUSTED,
        "gauge": {
            "gauge_id": GAUGE_ID,
            "origin": GAUGE_ORIGIN,
            "edge": GAUGE_EDGE,
            "unit": GAUGE_UNIT,
            "semantics": GAUGE_SEMANTICS,
            "physical_calibration": False,
        },
        "normalization": normalization,
        "aggregation": {
            "rule": AGGREGATION_RULE,
            "note": AGGREGATION_NOTE,
            "source_rows_recorded": True,
            "statuses": sorted(STATUS_VALUES),
            "relative_statuses": sorted(RELATIVE_STATUS_VALUES),
            "missing_reasons": sorted(MISSING_VALUES),
            "unavailable_markers": sorted(UNAVAILABLE_MARKERS),
        },
        "baseline": {
            "strategy": "per_replicate_matched_untreated",
            "origin_time_min": 0,
            "origin_condition": CONDITION_BY_TIME_MIN[0],
            "matched_on": ["study", "cell_line", "enrichment_method", "replicate"],
            "cross_study_stitching": False,
        },
        "panel": panel_qc,
        "samples": {
            "count": len(sample_map.records),
            "grid": {
                "time_points_min": list(TIME_POINTS_MIN),
                "replicates": list(REPLICATES),
                "conditions": [CONDITION_BY_TIME_MIN[time] for time in TIME_POINTS_MIN],
            },
            "policy_id": sample_map.policy.policy_id,
            "baseline_strategy": "per_replicate_matched_untreated",
            "ignored_sample_key_rows": sample_map.ignored_rows,
        },
        "counts": counts,
        "missingness": missingness,
        "linear_range_qc": {
            "status": LINEAR_RANGE_QC_STATUS,
            "per_input_series_available": False,
            "in_range_mask": None,
            "note": LINEAR_RANGE_QC_NOTE,
            "required_by": "CALIBRATION/LINEAR_RANGE_QC",
        },
        "sensitivity": sensitivity,
        "claims": {
            "claim_scope": RELATIVE_CLAIM_SCOPE,
            "absolute_concentration": False,
            "occupancy_or_stoichiometry": False,
            "protein_adjusted": False,
            "gauge_is_physical_calibration": False,
            "network_used": False,
            "real_data": evidence.real_data,
            "note": (
                "K-1 emits relative log2 panel observations only. It is not a G4 admission, a fit, "
                "an identification or a discovery claim; absolute kinetics, occupancy and flux "
                "remain out of scope."
            ),
        },
    }

    sample_map_bytes = sample_map.tsv_bytes()
    panel_bytes = panel_payload() if panel.source == "embedded_frozen_panel" else None
    # The panel table itself is a committed input; its digest is recorded, and no
    # second copy is emitted into the data products.
    if panel_bytes is not None:
        panel_sha = _sha256_bytes(panel_bytes)
    else:
        panel_sha = panel.sha256
    files: dict[str, bytes] = {
        "sample_map.tsv": sample_map_bytes,
        "normalized_panel.tsv": _normalized_panel_bytes(panel_rows),
        "site_observations.tsv": _site_observation_bytes(site_rows),
        "exclusions.tsv": _exclusion_ledger_bytes(aggregated.exclusions),
        "qc_manifest.json": _canonical_json_bytes(qc_manifest),
    }
    digests = {name: _sha256_bytes(raw) for name, raw in sorted(files.items())}
    dataset_sha256 = _dataset_digest({name: digests[name] for name in DATASET_FILES})
    source_lock: dict[str, Any] = {
        "schema": SOURCE_LOCK_SCHEMA,
        "lock_id": "stage_k_relative_v1",
        "evidence": evidence.to_source_dict(),
        "license": {
            "id": LICENSE_ID if evidence.real_data else "CC0-1.0",
            "uri": LICENSE_URI,
            "acknowledged": True,
            "scope": LICENSE_SCOPE if evidence.real_data else "self-authored synthetic fixture",
        },
        "study": {
            "study_id": STUDY_ID if evidence.real_data else "stage_k_synthetic",
            "description": STUDY_DESCRIPTION if evidence.real_data else "self-authored synthetic grid",
            "doi": STUDY_DOI if evidence.real_data else None,
            "pmc": STUDY_PMC if evidence.real_data else None,
            "pride_url": PRIDE_URL if evidence.real_data else None,
        },
        "parser": {"id": PARSER_ID, "version": PARSER_VERSION, "network_used": False},
        "context": {
            "cell_line": policy.cell_line,
            "stimulus": policy.stimulus,
            "dose_ng_per_ml": policy.dose_ng_per_ml,
            "enrichment_method": policy.enrichment_method,
            "enrichment_fraction": policy.enrichment_fraction,
            "cross_study_stitching": False,
        },
        "site_key": {
            "format": "UniProt_accession + residue + position + enrichment_method",
            "enrichment_method": policy.enrichment_method,
            "enrichment_fraction": policy.enrichment_fraction,
            "position_numbering": (
                "EV2 mod_position_in_protein (1-based on the UniProt canonical sequence supplied by "
                "the workbook); no mature-chain historical numbering is applied"
            ),
            "reference_sequence_version": (
                "as supplied by the pinned EV2 workbook revision (SHA-256 recorded above)"
            ),
            "isoform_resolution": "not attempted beyond the EV2 accession",
            "original_ref_recorded": True,
        },
        "panel": {
            "schema": PANEL_SCHEMA,
            "sha256": panel_sha,
            "members": len(panel.members),
            "required_members": list(REQUIRED_PANEL_SITE_KEYS),
            "auxiliary_members": list(AUXILIARY_PANEL_SITE_KEYS),
        },
        "preprocessing": {
            "aggregation_rule": AGGREGATION_RULE,
            "normalization": NORMALIZATION_PROTOCOL,
            "second_normalization_applied": SECOND_NORMALIZATION_APPLIED,
            "baseline_strategy": "per_replicate_matched_untreated",
            "log2_unit": GAUGE_UNIT,
            "gauge_id": GAUGE_ID,
            "protein_adjusted": PROTEIN_ADJUSTED,
            "claim_scope": RELATIVE_CLAIM_SCOPE,
        },
        "data_files": [
            {
                "path": name,
                "bytes": len(files[name]),
                "sha256": digests[name],
                "schema": OUTPUT_SCHEMAS[name],
                "role": OUTPUT_ROLES[name],
            }
            for name in DATASET_FILES
        ],
        "dataset_sha256": dataset_sha256,
        "real_data": evidence.real_data,
        "contains_real_intensities": evidence.real_data,
        "network_used": False,
        "local_only": True,
    }
    lock_bytes = _canonical_json_bytes(source_lock)
    all_files = dict(files)
    all_files["source_lock.json"] = lock_bytes
    all_digests = {name: _sha256_bytes(raw) for name, raw in sorted(all_files.items())}
    return BuiltDataset(
        files=MappingProxyType(dict(sorted(all_files.items()))),
        counts=MappingProxyType(dict(counts)),
        digests=MappingProxyType(all_digests),
        dataset_sha256=dataset_sha256,
        source_lock=MappingProxyType(source_lock),
        qc_manifest=MappingProxyType(qc_manifest),
        panel=panel,
        sample_map=sample_map,
        panel_rows=panel_rows,
        site_rows=site_rows,
    )


# ---------------------------------------------------------------------------
# Real local EV2 mode: verify, stream, rebuild, write local-only products


def scan_feimac_sensitivity(evidence_path: str | Path) -> dict[str, Any]:
    """Count the optional FeIMAC sensitivity worksheets without using intensities.

    Only row, site-key and site-table counts are recorded; intensity cells are
    never parsed, merged into the main dataset or treated as independent
    replicates.  The shared FeIMAC samples overlap the R2HaPpY samples, so the
    counts are sensitivity metadata for a separately registered analysis.
    """

    path = Path(evidence_path)
    peptide_sites: set[str] = set()
    peptide_rows = 0
    for row in _iter_mapped_rows(
        _iter_xlsx_raw(path, FEIMAC_SHEET_PEPTIDES),
        required=("ref",),
        path=f"/evidence/{FEIMAC_SHEET_PEPTIDES}",
        allow_extra_columns=True,
    ):
        peptide_rows += 1
        peptide_sites.add(_text(row.values.get("ref"), "/evidence/feimac/ref"))
    site_table_rows = 0
    site_table_sites: set[tuple[str, str]] = set()
    for row in _iter_mapped_rows(
        _iter_xlsx_raw(path, FEIMAC_SHEET_SITES),
        required=("reference", "mod_protein_location"),
        path=f"/evidence/{FEIMAC_SHEET_SITES}",
        allow_extra_columns=True,
    ):
        site_table_rows += 1
        site_table_sites.add(
            (
                _text(row.values.get("reference"), "/evidence/feimac/reference"),
                str(row.values.get("mod_protein_location")),
            )
        )
    return {
        "sheet_peptides": FEIMAC_SHEET_PEPTIDES,
        "sheet_sites": FEIMAC_SHEET_SITES,
        "peptide_rows": peptide_rows,
        "peptide_unique_site_keys": len(peptide_sites),
        "site_table_rows": site_table_rows,
        "site_unique_site_keys": len(site_table_sites),
        "note": (
            "FeIMAC (worksheet 8) is a sensitivity-only measurement; its samples overlap the "
            "R2HaPpY samples and are never counted as independent replicates."
        ),
    }


def _guard_output_directory(output_dir: str | Path | None) -> Path:
    if output_dir is None or (isinstance(output_dir, str) and not output_dir.strip()):
        _wrong(
            "E-REF-001",
            "/output",
            "a caller-provided local-only output directory",
            output_dir,
        )
    target = Path(output_dir).expanduser()
    resolved = target.resolve()
    try:
        inside_repo = resolved == REPO_ROOT.resolve() or REPO_ROOT.resolve() in resolved.parents
    except OSError:  # pragma: no cover - defensive
        inside_repo = False
    if inside_repo:
        _wrong(
            "E-REF-001",
            "/output",
            "a local-only output directory outside the repository",
            str(resolved),
            remedy=(
                "committing real EV2-derived intensity products is forbidden; write them to an "
                "authorized local directory outside the repository and keep only synthetic fixtures here"
            ),
        )
    return resolved


def write_outputs(
    files: Mapping[str, bytes],
    output_dir: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Write deterministic product bytes into a local-only output directory."""

    target = Path(output_dir)
    if target.exists():
        if not target.is_dir():
            _wrong("E-REF-001", "/output", "a directory path", target.name)
        entries = [entry for entry in target.iterdir() if entry.name != ".DS_Store"]
        if entries and not overwrite:
            _wrong(
                "E-REF-001",
                "/output",
                "an empty or absent output directory",
                f"{len(entries)} existing members",
                remedy="pass --force to overwrite a previous local rebuild",
            )
    else:
        target.mkdir(parents=True, exist_ok=True)
    for name, raw in sorted(files.items()):
        if Path(name).name != name:
            _wrong("E-REF-001", "/output/files", "a flat output file name", name)
        (target / name).write_bytes(raw)
    return target


def rebuild_local(
    evidence_path: str | Path | None,
    *,
    output_dir: str | Path | None,
    license_ack: str | None,
    expected_sha256: str | None,
    expected_bytes: int | None = EVIDENCE_BYTES,
    panel_path: str | Path | None = None,
    include_feimac_sensitivity: bool = False,
    overwrite: bool = False,
) -> LocalRebuildReport:
    """Verify a caller-authorized local EV2 workbook and rebuild local-only products.

    Refusal order is deliberate and happens before any workbook parsing:

    1. explicit CC0 1.0 license acknowledgement;
    2. a caller-provided local path and a caller-pinned SHA-256;
    3. the output directory policy (outside the repository, empty unless forced);
    4. byte-count and SHA-256 verification of the source file;
    5. strict sample mapping, site aggregation and panel projection.

    Nothing is downloaded, nothing is written back to the workbook, no dataset
    row is printed to stdout, and the emitted products stay in the caller's
    local-only directory.
    """

    require_license_ack(license_ack)
    target_dir = _guard_output_directory(output_dir)
    fingerprint = verify_evidence_file(
        evidence_path, expected_sha256=expected_sha256, expected_bytes=expected_bytes
    )
    if panel_path is None:
        panel = embedded_panel()
    else:
        panel = load_panel(panel_path)
    if target_dir.exists():
        entries = [entry for entry in target_dir.iterdir() if entry.name != ".DS_Store"]
        if entries and not overwrite:
            _wrong(
                "E-REF-001",
                "/output",
                "an empty or absent output directory",
                f"{len(entries)} existing members",
                remedy="pass --force to overwrite a previous local rebuild",
            )
    evidence = EvidenceDescriptor(
        evidence_id=EVIDENCE_ID,
        kind="local_file",
        file_name=fingerprint.path.rsplit("/", 1)[-1],
        path=fingerprint.path,
        bytes=fingerprint.bytes,
        sha256=fingerprint.sha256,
        real_data=True,
    )
    sample_key_rows = read_evidence_table(
        fingerprint.path,
        sheet=EVIDENCE_SHEET_SAMPLE_KEY,
        columns=SAMPLE_KEY_COLUMNS,
        allow_extra_columns=True,
    )
    peptide_rows = iter_evidence_rows(
        fingerprint.path,
        sheet=EVIDENCE_SHEET_PEPTIDES,
        columns=PEPTIDE_COLUMNS,
    )
    sensitivity = scan_feimac_sensitivity(fingerprint.path) if include_feimac_sensitivity else None
    built = build_products(
        evidence=evidence,
        peptide_rows=peptide_rows,
        sample_key_rows=sample_key_rows,
        panel=panel,
        policy=EV2_POLICY,
        feimac_sensitivity=sensitivity,
    )
    written = write_outputs(built.files, target_dir, overwrite=overwrite)
    for name, raw in built.files.items():
        actual = (written / name).read_bytes()
        if actual != raw:
            _wrong(
                "E-REF-001",
                f"/output/{name}",
                "the byte-identical rebuilt product",
                "written bytes differ",
            )
    return LocalRebuildReport(
        output_dir=str(written),
        files=tuple(sorted(built.files)),
        digests=MappingProxyType(dict(built.digests)),
        dataset_sha256=built.dataset_sha256,
        counts=built.counts,
        real_data=True,
        local_only=True,
        network_used=False,
        license_acknowledged=LICENSE_ID,
    )


# ---------------------------------------------------------------------------
# Committed synthetic fixture (self-authored; no real bytes, no network)

#: Synthetic per-sample base intensities for the 9 panel sites plus two
#: off-panel pY sites and one excluded S site.  Every value is self-authored.
SYNTHETIC_BASE_INTENSITIES: Mapping[str, float] = MappingProxyType(
    {
        "P00533_Y1110": 10_000.0,
        "P00533_Y1172": 12_000.0,
        "P29353_Y427": 8_000.0,
        "P28482_Y187": 20_000.0,
        "P27361_Y204": 18_000.0,
        "Q13480_Y659": 6_000.0,
        "Q06124_Y542": 7_500.0,
        "P22681_Y674": 5_000.0,
        "P19174_Y783": 9_000.0,
        "SYN0001_Y101": 4_000.0,
        "SYN0002_Y202": 3_000.0,
    }
)
SYNTHETIC_GENES: Mapping[str, str] = MappingProxyType(
    {
        "P00533": "EGFR",
        "P29353": "SHC1",
        "P28482": "MAPK1",
        "P27361": "MAPK3",
        "Q13480": "GAB1",
        "Q06124": "PTPN11",
        "P22681": "CBL",
        "P19174": "PLCG1",
        "SYN0001": "SYNGENE1",
        "SYN0002": "SYNGENE2",
        "SYN0003": "SYNGENE3",
    }
)
SYNTHETIC_EXCLUDED_SITE = "SYN0003_S33"
SYNTHETIC_README = """# Stage K-1 synthetic data fixture

This directory is a **self-authored, deterministic, CC0 synthetic fixture** for
the Stage K-1 relative data ingestion and rebuild layer.  It contains **no real
data bytes, no third-party tables, no spectra and no intensity values derived
from a real dataset**, and it is produced without any network access.

The only real-world content is `panel.tsv`: the frozen relative panel of
`docs/design/stage-k-relative-data-discovery.md` §3, which carries public
UniProt accession/position metadata (EGFR, SHC1, MAPK1, MAPK3, GAB1, PTPN11,
CBL, PLCG1) and the design's declared use/caveat strings.  No measurement of
those proteins is included.

Rebuild or verify the fixture from the repository root:

```bash
PYTHONPATH=src python3 tools/data/stage_k_rebuild.py --check --synthetic
PYTHONPATH=src python3 tools/data/stage_k_rebuild.py --synthetic --force   # maintainer rebuild
```

A deliberate regeneration must update the pinned digests in
`tests/test_stage_k_data.py` in the same change.  The loader rejects any silent
byte change, undeclared member, non-flat member or tampered input table.

Fixture inputs: `panel.tsv`, `synthetic_peptides.tsv`, `synthetic_sample_key.tsv`.
Rebuilt deterministic products: `sample_map.tsv`, `normalized_panel.tsv`,
`site_observations.tsv`, `exclusions.tsv`, `qc_manifest.json`, `source_lock.json`.
`manifest.json` records every member's role, schema, byte count and SHA-256.
"""


def _synthetic_condition(time_min: int) -> str:
    return CONDITION_BY_TIME_MIN[time_min]


def _synthetic_sample_name(time_min: int, replicate_index: int) -> str:
    return f"SYN-{_synthetic_condition(time_min)}-rep{replicate_index}"


def _synthetic_intensity(site_key: str, time_min: int, replicate_index: int) -> float:
    replicate_multiplier = 1.0 + 0.05 * (replicate_index - 1)
    return SYNTHETIC_BASE_INTENSITIES[site_key] * (1 + time_min) * replicate_multiplier


def _synthetic_peptide_row(
    *,
    condition: str,
    replicate: str,
    sample_name: str,
    reference: str,
    gene: str,
    position: int,
    site_key: str,
    intensity: Any,
    charge: int,
    sequence: str,
    ascore: str,
) -> dict[str, Any]:
    return {
        "condition": condition,
        "replicate": replicate,
        "ascore_sequence": sequence,
        "charge": charge,
        "ascore": ascore,
        "intensity": intensity,
        "reference": reference,
        "sample_name": sample_name,
        "gene": gene,
        "mod_position_in_protein": position,
        "ref": site_key,
    }


def _synthetic_peptide_rows() -> tuple[dict[str, Any], ...]:
    rows: list[dict[str, Any]] = []
    for time_min in TIME_POINTS_MIN:
        condition = _synthetic_condition(time_min)
        for replicate_index, replicate in enumerate(REPLICATES, start=1):
            sample_name = _synthetic_sample_name(time_min, replicate_index)
            for site_key, base in SYNTHETIC_BASE_INTENSITIES.items():
                accession = site_key.split("_")[0]
                residue_position = site_key.split("_")[1]
                position = int(residue_position[1:])
                gene = SYNTHETIC_GENES[accession]
                intensity: Any = _synthetic_intensity(site_key, time_min, replicate_index)
                if site_key == "P22681_Y674" and time_min == 15 and replicate == "rep5":
                    intensity = 0
                elif site_key == "Q06124_Y542" and time_min == 1 and replicate == "rep3":
                    continue
                elif site_key == "Q13480_Y659" and time_min == 5 and replicate == "rep2":
                    intensity = ""
                elif site_key == "P00533_Y1172" and time_min == 3 and replicate == "rep4":
                    intensity = "-"
                elif site_key == "P19174_Y783" and time_min == 0 and replicate == "rep1":
                    intensity = 0
                elif site_key == "P28482_Y187" and time_min == 15 and replicate == "rep2":
                    intensity = -5.0
                rows.append(
                    _synthetic_peptide_row(
                        condition=condition,
                        replicate=replicate,
                        sample_name=sample_name,
                        reference=accession,
                        gene=gene,
                        position=position,
                        site_key=site_key,
                        intensity=intensity,
                        charge=3,
                        sequence=f"SYNPEP{position}Y@",
                        ascore="48.0",
                    )
                )
                if site_key == "P29353_Y427":
                    # Same intensity at another charge: must not double-count.
                    rows.append(
                        _synthetic_peptide_row(
                            condition=condition,
                            replicate=replicate,
                            sample_name=sample_name,
                            reference=accession,
                            gene=gene,
                            position=position,
                            site_key=site_key,
                            intensity=intensity,
                            charge=2,
                            sequence=f"SYNPEP{position}Y@",
                            ascore="51.0",
                        )
                    )
                    # A genuinely distinct peptide with twice the intensity:
                    # the max rule must pick this value in every sample.
                    rows.append(
                        _synthetic_peptide_row(
                            condition=condition,
                            replicate=replicate,
                            sample_name=sample_name,
                            reference=accession,
                            gene=gene,
                            position=position,
                            site_key=site_key,
                            intensity=2.0 * float(_synthetic_intensity(site_key, time_min, replicate_index)),
                            charge=3,
                            sequence=f"SYNPEPLONG{position}Y@",
                            ascore="44.0",
                        )
                    )
            # One excluded non-pY row per sample.
            rows.append(
                _synthetic_peptide_row(
                    condition=condition,
                    replicate=replicate,
                    sample_name=sample_name,
                    reference="SYN0003",
                    gene="SYNGENE3",
                    position=33,
                    site_key=SYNTHETIC_EXCLUDED_SITE,
                    intensity=500.0 * (1 + time_min),
                    charge=2,
                    sequence="SYNSERPEP33@",
                    ascore="30.0",
                )
            )
    rows.sort(
        key=lambda row: (
            CONDITION_TO_TIME_MIN[row["condition"]],
            REPLICATES.index(row["replicate"]),
            row["ref"],
            row["charge"],
        )
    )
    return tuple(rows)


def _synthetic_sample_key_rows() -> tuple[dict[str, Any], ...]:
    rows: list[dict[str, Any]] = []
    index = 0
    for time_min in TIME_POINTS_MIN:
        for replicate_index, replicate in enumerate(REPLICATES, start=1):
            index += 1
            sample_name = _synthetic_sample_name(time_min, replicate_index)
            rows.append(
                {
                    "experiment": SYNTHETIC_POLICY.experiment,
                    "condition": _synthetic_condition(time_min),
                    "replicate": replicate,
                    "enrichment/fraction": "pTyr",
                    "search_set_id": f"SYN-SET-{index:03d}",
                    "filename_1": f"SYN_RUN_{index:03d}",
                    "filename_2": f"SYN_x{index:03d}_{sample_name}_90mDDA",
                    "xlsx tab name": "9 - EGF temporal - R2HaPpY (sites and peptides)",
                }
            )
    # Four non-candidate rows exercise the strict filter (two experiments, one
    # enrichment fraction, one worksheet marker).
    rows.append(
        {
            "experiment": "stage_k_synthetic_other",
            "condition": "untreated",
            "replicate": "rep1",
            "enrichment/fraction": "pTyr",
            "search_set_id": "SYN-SET-901",
            "filename_1": "SYN_RUN_901",
            "filename_2": "SYN_x901_SYN-untreated-rep1_other",
            "xlsx tab name": "9 - EGF temporal - R2HaPpY (sites and peptides)",
        }
    )
    rows.append(
        {
            "experiment": "stage_k_synthetic_other",
            "condition": "EGF1min",
            "replicate": "rep2",
            "enrichment/fraction": "pTyr",
            "search_set_id": "SYN-SET-902",
            "filename_1": "SYN_RUN_902",
            "filename_2": "SYN_x902_SYN-EGF1min-rep2_other",
            "xlsx tab name": "9 - EGF temporal - R2HaPpY (sites and peptides)",
        }
    )
    rows.append(
        {
            "experiment": SYNTHETIC_POLICY.experiment,
            "condition": "untreated",
            "replicate": "rep1",
            "enrichment/fraction": "FeIMAC",
            "search_set_id": "SYN-SET-903",
            "filename_1": "SYN_RUN_903",
            "filename_2": "SYN_x903_SYN-untreated-rep1_feimac",
            "xlsx tab name": "8 pept - EGF temporal FeIMAC",
        }
    )
    rows.append(
        {
            "experiment": SYNTHETIC_POLICY.experiment,
            "condition": "EGF3min",
            "replicate": "rep1",
            "enrichment/fraction": "pTyr",
            "search_set_id": "SYN-SET-904",
            "filename_1": "SYN_RUN_904",
            "filename_2": "SYN_x904_SYN-EGF3min-rep1_offtarget",
            "xlsx tab name": "8 pept - EGF temporal FeIMAC",
        }
    )
    return tuple(rows)


def _table_bytes_from_rows(columns: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> bytes:
    return _tsv_bytes(columns, ([str(row[column]) for column in columns] for row in rows))


def synthetic_inputs() -> Mapping[str, bytes]:
    """Return the canonical synthetic fixture input bytes (code-generated)."""

    peptide_rows = _synthetic_peptide_rows()
    sample_key_rows = _synthetic_sample_key_rows()
    return MappingProxyType(
        {
            "panel.tsv": panel_payload(),
            "synthetic_peptides.tsv": _table_bytes_from_rows(PEPTIDE_COLUMNS, peptide_rows),
            "synthetic_sample_key.tsv": _table_bytes_from_rows(
                SAMPLE_KEY_COLUMNS, sample_key_rows
            ),
        }
    )


def _build_from_input_bytes(
    inputs: Mapping[str, bytes],
    *,
    evidence: EvidenceDescriptor,
    policy: SampleMapPolicy,
    panel: Panel,
) -> BuiltDataset:
    peptide_rows = _read_tsv_rows(
        inputs["synthetic_peptides.tsv"], PEPTIDE_COLUMNS, "/fixture/synthetic_peptides.tsv"
    )
    sample_key_rows = _read_tsv_rows(
        inputs["synthetic_sample_key.tsv"],
        SAMPLE_KEY_COLUMNS,
        "/fixture/synthetic_sample_key.tsv",
    )
    return build_products(
        evidence=evidence,
        peptide_rows=peptide_rows,
        sample_key_rows=sample_key_rows,
        panel=panel,
        policy=policy,
    )


def build_synthetic_products() -> tuple[Mapping[str, bytes], Mapping[str, int], Panel]:
    """Rebuild the committed synthetic fixture products from code-generated inputs."""

    inputs = synthetic_inputs()
    panel = load_panel_from_bytes(inputs["panel.tsv"])
    built = _build_from_input_bytes(
        inputs, evidence=SYNTHETIC_EVIDENCE, policy=SYNTHETIC_POLICY, panel=panel
    )
    return MappingProxyType(dict(built.files)), MappingProxyType(dict(built.counts)), panel


def load_panel_from_bytes(raw: bytes) -> Panel:
    """Validate a panel table supplied as bytes (used for fixture reconstruction)."""

    rows = _read_tsv_rows(raw, PANEL_COLUMNS, "/panel", allow_extra_columns=False)
    members: list[PanelMember] = []
    for table_row in rows:
        row_number = table_row.row_number
        values = table_row.values
        member = PanelMember(
            panel_id=_text(values["panel_id"], f"/panel/row{row_number}/panel_id"),
            gene=_text(values["gene"], f"/panel/row{row_number}/gene"),
            accession=_text(values["accession"], f"/panel/row{row_number}/accession"),
            residue=_text(values["residue"], f"/panel/row{row_number}/residue"),
            position=_positive_int(values["position"], f"/panel/row{row_number}/position"),
            role=_text(values["role"], f"/panel/row{row_number}/role"),
            design_use=_text(values["design_use"], f"/panel/row{row_number}/design_use"),
            caveat=_text(values["caveat"], f"/panel/row{row_number}/caveat"),
        )
        expected_key = f"{member.accession}_{member.residue}{member.position}"
        if _text(values["site_key"], f"/panel/row{row_number}/site_key") != expected_key:
            _wrong("E-SCHEMA-001", f"/panel/row{row_number}/site_key", expected_key, values["site_key"])
        members.append(member)
    return validate_panel(Panel(members=tuple(members), sha256=_sha256_bytes(raw), source="fixture_panel_table"))


def _fixture_file_records(files: Mapping[str, bytes]) -> list[dict[str, Any]]:
    roles = {
        "panel.tsv": "frozen_relative_panel_metadata",
        "synthetic_peptides.tsv": "synthetic_peptide_input",
        "synthetic_sample_key.tsv": "synthetic_sample_key_input",
        "sample_map.tsv": "sample_map",
        "normalized_panel.tsv": "normalized_relative_panel",
        "site_observations.tsv": "site_observations",
        "exclusions.tsv": "exclusion_ledger",
        "qc_manifest.json": "qc_manifest",
        "source_lock.json": "source_lock",
        "README.md": "documentation",
    }
    schemas = {
        "panel.tsv": PANEL_SCHEMA,
        "synthetic_peptides.tsv": PEPTIDE_COLUMNS,
        "synthetic_sample_key.tsv": SAMPLE_KEY_COLUMNS,
        "sample_map.tsv": SAMPLE_MAP_SCHEMA,
        "normalized_panel.tsv": NORMALIZED_PANEL_SCHEMA,
        "site_observations.tsv": SITE_OBSERVATION_SCHEMA,
        "exclusions.tsv": EXCLUSION_LEDGER_SCHEMA,
        "qc_manifest.json": QC_MANIFEST_SCHEMA,
        "source_lock.json": SOURCE_LOCK_SCHEMA,
        "README.md": None,
    }
    return [
        {
            "path": name,
            "bytes": len(files[name]),
            "sha256": _sha256_bytes(files[name]),
            "role": roles[name],
            "schema": schemas[name],
        }
        for name in sorted(files)
    ]


def _fixture_manifest(
    inputs: Mapping[str, bytes],
    outputs: Mapping[str, bytes],
    counts: Mapping[str, int],
    panel: Panel,
) -> bytes:
    files: dict[str, bytes] = dict(inputs)
    files.update(outputs)
    files["README.md"] = SYNTHETIC_README.encode("utf-8")
    manifest = {
        "schema": FIXTURE_SCHEMA,
        "fixture_id": FIXTURE_ID,
        "fixture_version": FIXTURE_VERSION,
        "created_at": CREATED_AT,
        "license": "CC0-1.0",
        "license_uri": LICENSE_URI,
        "real_data": False,
        "network_used": False,
        "data_provenance": "self_authored_synthetic",
        "attribution": (
            "Self-authored deterministic synthetic Stage K-1 fixture. No third-party data bytes "
            "are included or redistributed. panel.tsv carries public UniProt accession/position "
            "metadata from the design's frozen relative panel only."
        ),
        "parser": {"id": PARSER_ID, "version": PARSER_VERSION},
        "panel": {
            "schema": PANEL_SCHEMA,
            "sha256": panel.sha256,
            "members": len(panel.members),
            "required_members": list(REQUIRED_PANEL_SITE_KEYS),
            "auxiliary_members": list(AUXILIARY_PANEL_SITE_KEYS),
        },
        "sample_grid": {
            "time_points_min": list(TIME_POINTS_MIN),
            "replicates": list(REPLICATES),
            "conditions": [CONDITION_BY_TIME_MIN[time] for time in TIME_POINTS_MIN],
            "samples": len(TIME_POINTS_MIN) * len(REPLICATES),
        },
        "counts": dict(counts),
        "files": _fixture_file_records(files),
        "outputs": list(DATASET_FILES) + ["source_lock.json"],
        "claims": {
            "relative_only": True,
            "real_data": False,
            "g4_evaluated": False,
            "fit_evaluated": False,
            "absolute_kinetics": False,
            "note": (
                "This fixture exercises the Stage K-1 ingestion/rebuild pipeline only; it is not "
                "an admission report, a fit, an identification or a discovery claim."
            ),
        },
    }
    return _canonical_json_bytes(manifest)


def _fixture_parts() -> tuple[Mapping[str, bytes], Mapping[str, int], Panel]:
    inputs = synthetic_inputs()
    panel = load_panel_from_bytes(inputs["panel.tsv"])
    built = _build_from_input_bytes(
        inputs, evidence=SYNTHETIC_EVIDENCE, policy=SYNTHETIC_POLICY, panel=panel
    )
    files: dict[str, bytes] = dict(inputs)
    files.update(built.files)
    files["README.md"] = SYNTHETIC_README.encode("utf-8")
    files["manifest.json"] = _fixture_manifest(inputs, built.files, built.counts, panel)
    return MappingProxyType(dict(sorted(files.items()))), MappingProxyType(dict(built.counts)), panel


def default_fixture_dir() -> Path:
    """Return the committed Stage K-1 synthetic fixture directory."""

    return Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "stage_k_data"


def fixture_digests(directory: str | Path | None = None) -> Mapping[str, str]:
    """Return the SHA-256 digest of every flat member of a fixture directory."""

    base = Path(directory) if directory is not None else default_fixture_dir()
    if not base.is_dir():
        _wrong("E-REF-001", "/fixture", "a readable fixture directory", base.name)
    return MappingProxyType(
        {
            path.name: _sha256_bytes(path.read_bytes())
            for path in sorted(base.iterdir())
            if path.is_file()
        }
    )


def fixture_counts() -> Mapping[str, int]:
    """Return the declared counts of the deterministic synthetic rebuild."""

    return _fixture_parts()[1]


def fixture_manifest_payload() -> bytes:
    """Return the canonical synthetic fixture manifest bytes."""

    return _fixture_parts()[0]["manifest.json"]


def load_fixture_manifest(directory: str | Path | None = None) -> Mapping[str, Any]:
    """Load a fixture manifest after verifying every declared member's bytes."""

    base = Path(directory) if directory is not None else default_fixture_dir()
    manifest_path = base / "manifest.json"
    if not manifest_path.is_file():
        _wrong("E-REF-001", "/fixture/manifest.json", "a fixture manifest", base.name)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("schema") != FIXTURE_SCHEMA:
        _wrong("E-SCHEMA-001", "/fixture/schema", FIXTURE_SCHEMA, payload.get("schema"))
    if payload.get("fixture_id") != FIXTURE_ID:
        _wrong("E-SCHEMA-001", "/fixture/fixture_id", FIXTURE_ID, payload.get("fixture_id"))
    if payload.get("real_data") is not False:
        _wrong("E-SCHEMA-001", "/fixture/real_data", False, payload.get("real_data"))
    if payload.get("network_used") is not False:
        _wrong("E-SCHEMA-001", "/fixture/network_used", False, payload.get("network_used"))
    target = base / "manifest.json"
    if _sha256_bytes(target.read_bytes()) != _sha256_bytes(fixture_manifest_payload()):
        _wrong(
            "E-REF-001",
            "/fixture/manifest.json",
            "the canonical deterministic manifest bytes",
            "tampered or stale manifest",
        )
    records = payload.get("files")
    if not isinstance(records, list) or not records:
        _wrong("E-SCHEMA-001", "/fixture/files", "a non-empty file-record list", records)
    for record in records:
        if not isinstance(record, dict):
            _wrong("E-SCHEMA-001", "/fixture/files", "file record objects", record)
        name = _text(record.get("path"), "/fixture/files/path")
        if Path(name).name != name:
            _wrong("E-SCHEMA-001", "/fixture/files/path", "a flat declared member name", name)
        member = base / name
        if not member.is_file():
            _wrong("E-REF-001", f"/fixture/files/{name}", "a declared fixture member", "missing")
        raw = member.read_bytes()
        if len(raw) != record.get("bytes"):
            _wrong(
                "E-REF-001",
                f"/fixture/files/{name}/bytes",
                record.get("bytes"),
                len(raw),
            )
        actual_sha = _sha256_bytes(raw)
        if actual_sha != record.get("sha256"):
            _wrong(
                "E-REF-001",
                f"/fixture/files/{name}/sha256",
                record.get("sha256"),
                actual_sha,
            )
    return MappingProxyType(payload)


def write_synthetic_fixture(directory: str | Path | None = None) -> Mapping[str, str]:
    """Write the committed synthetic fixture deterministically."""

    base = Path(directory) if directory is not None else default_fixture_dir()
    files, _, _ = _fixture_parts()
    base.mkdir(parents=True, exist_ok=True)
    for name, raw in files.items():
        (base / name).write_bytes(raw)
    return MappingProxyType({name: _sha256_bytes(raw) for name, raw in files.items()})


def check_synthetic(directory: str | Path | None = None) -> Mapping[str, Any]:
    """Rebuild the synthetic fixture in memory and compare it byte-for-byte.

    Returns a deterministic machine-readable report; ``status == "ok"`` means
    every reconstructed member is present with identical bytes and no
    undeclared member exists.  The check never writes to the inspected
    directory and names it only by basename.
    """

    base = Path(directory) if directory is not None else default_fixture_dir()
    expected, counts, panel = _fixture_parts()
    expected_names = sorted(expected)
    missing: list[str] = []
    undeclared: list[str] = []
    mismatched: list[str] = []
    errors: list[str] = []
    actual_names: list[str] = []
    if not base.is_dir():
        errors.append("fixture directory is missing")
        missing = expected_names
    else:
        try:
            entries = sorted(base.iterdir())
        except OSError as exc:  # pragma: no cover - unreadable filesystem
            entries = []
            errors.append(f"fixture directory is unreadable: {type(exc).__name__}")
        for entry in entries:
            if entry.is_symlink() or entry.is_dir():
                undeclared.append(entry.name)
                errors.append(f"non-flat or symlinked member: {entry.name}")
                continue
            actual_names.append(entry.name)
            if entry.name not in expected:
                undeclared.append(entry.name)
        for name in expected_names:
            if name not in actual_names:
                missing.append(name)
                continue
            try:
                actual = (base / name).read_bytes()
            except OSError as exc:  # pragma: no cover - unreadable member
                mismatched.append(name)
                errors.append(f"unreadable member {name}: {type(exc).__name__}")
                continue
            if actual != expected[name]:
                mismatched.append(name)
    status = "ok" if not (missing or undeclared or mismatched or errors) else "mismatch"
    report = {
        "schema": CHECK_REPORT_SCHEMA,
        "fixture_id": FIXTURE_ID,
        "fixture_version": FIXTURE_VERSION,
        "status": status,
        "fixture_dir": base.name,
        "files": len(expected_names),
        "file_names": expected_names,
        "missing": missing,
        "undeclared": undeclared,
        "mismatched": mismatched,
        "errors": errors,
        "counts": dict(counts),
        "panel_sha256": panel.sha256,
        "digests": {name: _sha256_bytes(raw) for name, raw in expected.items()},
        "dataset_sha256": json.loads(expected["source_lock.json"].decode("utf-8"))["dataset_sha256"],
        "network_used": False,
        "writes_data": False,
    }
    return MappingProxyType(report)


def read_fixture_input_tables(
    directory: str | Path | None = None,
) -> tuple[tuple[TableRow, ...], tuple[TableRow, ...]]:
    """Read the committed synthetic fixture input tables (for tests/verification)."""

    base = Path(directory) if directory is not None else default_fixture_dir()
    peptide_rows = read_tsv_table(base / "synthetic_peptides.tsv", PEPTIDE_COLUMNS)
    sample_key_rows = read_tsv_table(base / "synthetic_sample_key.tsv", SAMPLE_KEY_COLUMNS)
    return peptide_rows, sample_key_rows


__all__ = [
    "AGGREGATION_RULE",
    "AUXILIARY_PANEL_SITE_KEYS",
    "AggregatedCell",
    "AggregatedEvidence",
    "BuiltDataset",
    "CHECK_REPORT_SCHEMA",
    "CONDITION_BY_TIME_MIN",
    "CONDITION_TO_TIME_MIN",
    "CREATED_AT",
    "CELL_LINE",
    "DOSE_NG_PER_ML",
    "DATASET_FILES",
    "DetectionLimit",
    "EV2_POLICY",
    "EVIDENCE_BYTES",
    "EVIDENCE_ID",
    "EVIDENCE_SHA256",
    "EVIDENCE_SHEET_PEPTIDES",
    "EVIDENCE_SHEET_SAMPLE_KEY",
    "EVIDENCE_SHEET_SITES",
    "EvidenceDescriptor",
    "EvidenceFingerprint",
    "EXCLUSION_LEDGER_COLUMNS",
    "EXCLUSION_RULES",
    "ExclusionRecord",
    "FIXTURE_ID",
    "FIXTURE_SCHEMA",
    "FIXTURE_VERSION",
    "GAUGE_ID",
    "GAUGE_UNIT",
    "IntensityCell",
    "LOCAL_REPORT_SCHEMA",
    "LICENSE_ID",
    "LICENSE_URI",
    "LocalRebuildReport",
    "MISSING_VALUES",
    "NORMALIZATION_PROTOCOL",
    "OUTPUT_FILES",
    "PANEL_COLUMNS",
    "PANEL_MEMBERS",
    "PANEL_SCHEMA",
    "PARSER_ID",
    "PARSER_VERSION",
    "PEPTIDE_COLUMNS",
    "PROTEIN_ADJUSTED",
    "Panel",
    "PanelMember",
    "QC_MANIFEST_SCHEMA",
    "RELATIVE_CLAIM_SCOPE",
    "RELATIVE_OBSERVED",
    "RELATIVE_BASELINE_MISSING",
    "REPLICATES",
    "REQUIRED_PANEL_SITE_KEYS",
    "SAMPLE_KEY_COLUMNS",
    "SAMPLE_MAP_COLUMNS",
    "SOURCE_LOCK_SCHEMA",
    "STATUS_MISSING_UNKNOWN",
    "STATUS_OBSERVED",
    "STATUS_VALUES",
    "SYNTHETIC_EVIDENCE",
    "SYNTHETIC_POLICY",
    "SampleMap",
    "SampleMapPolicy",
    "SampleRecord",
    "SiteObservationRow",
    "SiteRecord",
    "TableRow",
    "TIME_POINTS_MIN",
    "UNAVAILABLE_MARKERS",
    "aggregate_peptides",
    "build_products",
    "build_sample_map",
    "build_synthetic_products",
    "check_synthetic",
    "classify_intensity_cell",
    "default_fixture_dir",
    "default_panel_path",
    "embedded_panel",
    "fixture_counts",
    "fixture_digests",
    "fixture_manifest_payload",
    "iter_evidence_rows",
    "load_fixture_manifest",
    "load_panel",
    "load_panel_from_bytes",
    "panel_payload",
    "read_evidence_table",
    "read_fixture_input_tables",
    "read_tsv_table",
    "rebuild_local",
    "require_license_ack",
    "sample_key_for",
    "scan_feimac_sensitivity",
    "site_key_for_ref",
    "synthetic_inputs",
    "validate_panel",
    "verify_evidence_file",
    "write_outputs",
    "write_synthetic_fixture",
]
