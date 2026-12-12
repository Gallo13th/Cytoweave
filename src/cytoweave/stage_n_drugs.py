"""Stage N-1 PRISM treatment/dose-response loading and RAF/MEK drug mapping.

Design authority: ``docs/design/stage-n-erk-mechanistic.md`` §2 (drug
target/MOA classes and parameter ownership), §3 (drug potency/efficacy
parameters) and §4-§5 (PRISM tables, RAF/MEK subset and ``UNADJUDICATED``
semantics).  Data audit: ``docs/reports/stage-n-n0-data-audit.md`` §1 and §4.

This module is a **data and annotation layer**, not a fitting layer:

* it parses the two PRISM tables the design names
  (``secondary-screen-replicate-collapsed-treatment-info.csv`` and
  ``secondary-screen-dose-response-curve-parameters.csv``) with strict,
  closed schemas, exact headers, LF/UTF-8 checks, unique keys and finite
  numeric values; missing numbers use ``NA`` and are never zero-filled;
* it derives one annotation per ``broad_id`` from the per-dose treatment rows
  and requires the repeated annotation fields to agree across doses;
* it classifies RAF and MEK inhibitors by **MOA token** (the design's
  ``RAF inhibitor`` / ``MEK inhibitor`` strings) and records the declared
  target genes.  A drug without an MOA is ``UNADJUDICATED``: an incidental
  target hit (for example an Abl/Src inhibitor that also lists MAP2K1) is
  **not** promoted to the ERK module.  This is the design's "no forced
  mapping" rule, and it keeps the real-data RAF/MEK subset at the design's
  38 drugs instead of expanding it with off-target annotations;
* a classified drug with no dose-response rows is reported ``UNADJUDICATED``
  with the ``no_dose_response_data`` reason rather than silently dropped;
* real PRISM bytes are **local-only** and are never committed: the fixture
  loader reads the committed self-authored CC0 synthetic fixture, while
  :func:`load_prism_directory` refuses a repository path and never opens a
  network connection;
* no black-box model, no fitted parameter and no fabricated target/MOA value
  is produced here.  Fitting belongs to Stage N-2; the module only exposes the
  declared ``UNADJUDICATED`` policy and the RAF/MEK target genes.

Fixed public API: :func:`load_treatment_info`, :func:`load_dose_response`,
:func:`join_treatment_and_dose_response`, :func:`load_drug_fixture`,
:func:`load_prism_directory`, the frozen dataset/annotation objects and the
deterministic writer :func:`write_synthetic_fixture`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import csv
from dataclasses import dataclass, field
from functools import partial
import hashlib
import io
import json
import math
from pathlib import Path
from types import MappingProxyType
import re
from typing import Any

from .errors import contract_fail
from .specs import stable_digest


# ---------------------------------------------------------------------------
# Schema identity, status vocabulary and target-gene declarations

TREATMENT_SCHEMA = "cytoweave.stage_n.prism_treatment_info/v1"
DOSE_RESPONSE_SCHEMA = "cytoweave.stage_n.prism_dose_response/v1"
DRUG_DATASET_SCHEMA = "cytoweave.stage_n.drug_dataset/v1"
MODULE_DRUG_TABLE_SCHEMA = "cytoweave.stage_n.module_drug_table/v1"
FIXTURE_SCHEMA = "cytoweave.stage_n.drugs_fixture/v1"

#: The design's frozen RAF/MEK classification vocabulary.
CLASSIFIED = "CLASSIFIED"
UNADJUDICATED = "UNADJUDICATED"
NOT_MODULE = "NOT_MODULE"
CLASSIFICATION_STATUSES = frozenset({CLASSIFIED, UNADJUDICATED, NOT_MODULE})

ADJUDICATED = "ADJUDICATED"
ADJUDICATION_STATUSES = frozenset({ADJUDICATED, UNADJUDICATED})

RAF_INHIBITOR = "RAF_INHIBITOR"
MEK_INHIBITOR = "MEK_INHIBITOR"
MODULE_CLASSES: tuple[str, ...] = (RAF_INHIBITOR, MEK_INHIBITOR)

#: MOA token (normalised) -> module class.  Only exact declared tokens count;
#: "mTOR inhibitor" or "BRAF inhibitor" is never silently treated as RAF.
MOA_CLASS_TOKENS: Mapping[str, str] = MappingProxyType(
    {
        "raf inhibitor": RAF_INHIBITOR,
        "mek inhibitor": MEK_INHIBITOR,
    }
)

#: Declared RAF/MEK target genes of the ERK module (drug targets only).
MODULE_TARGET_GENES: tuple[str, ...] = ("BRAF", "RAF1", "MAP2K1", "MAP2K2")

#: Gene target -> implied module class, exposed for audit only (targets never
#: classify a drug on their own).
TARGET_GENE_CLASSES: Mapping[str, str] = MappingProxyType(
    {
        "BRAF": RAF_INHIBITOR,
        "RAF1": RAF_INHIBITOR,
        "MAP2K1": MEK_INHIBITOR,
        "MAP2K2": MEK_INHIBITOR,
    }
)

#: Reason vocabulary used by classification and adjudication.
#: Reasons a real PRISM dose-response row is excluded from the cell-line table.
EXCLUSION_REASONS = frozenset({"missing_depmap_id"})

REASONS = frozenset(
    {
        "missing_moa",
        "moa_not_raf_or_mek",
        "module_target_without_moa",
        "incidental_module_target",
        "target_annotation_missing",
        "no_dose_response_data",
        "missing_treatment_annotation",
    }
)

#: Real PRISM file names (design §4); local-only, never redistributed.
TREATMENT_FILENAME = "secondary-screen-replicate-collapsed-treatment-info.csv"
DOSE_RESPONSE_FILENAME = "secondary-screen-dose-response-curve-parameters.csv"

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
DOSE_RESPONSE_COLUMNS: tuple[str, ...] = (
    "broad_id",
    "depmap_id",
    "ccle_name",
    "screen_id",
    "upper_limit",
    "lower_limit",
    "slope",
    "r2",
    "auc",
    "ec50",
    "ic50",
    "name",
    "moa",
    "target",
    "disease.area",
    "indication",
    "smiles",
    "phase",
    "passed_str_profiling",
    "row_name",
)

#: Declared mapping scope (no network, local-only, no black box).
FORBIDDEN_CLAIMS = frozenset(
    {"black_box_prediction", "forced_target_mapping", "absolute_potency"}
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_ROOT = REPO_ROOT / "tests" / "fixtures" / "stage_n_data"
FIXTURE_DIR = FIXTURE_ROOT / "drugs"


@dataclass(frozen=True)
class DrugMappingScope:
    """Declared boundary of the Stage N-1 drug-mapping layer."""

    local_only: bool = True
    network_access: bool = False
    black_box: bool = False
    raf_mek_only: bool = True
    target_or_moa_required: bool = True

    def __post_init__(self) -> None:
        for name in (
            "local_only",
            "network_access",
            "black_box",
            "raf_mek_only",
            "target_or_moa_required",
        ):
            value = getattr(self, name)
            if not isinstance(value, bool):
                _wrong("E-SCHEMA-001", f"scope/{name}", "a boolean", value)
        required = {
            "local_only": True,
            "network_access": False,
            "black_box": False,
            "raf_mek_only": True,
            "target_or_moa_required": True,
        }
        for name, expected in required.items():
            if getattr(self, name) is not expected:
                _wrong(
                    "E-EVIDENCE-001",
                    f"scope/{name}",
                    expected,
                    getattr(self, name),
                    remedy="The Stage N-1 drug mapping scope is fixed.",
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "local_only": self.local_only,
            "network_access": self.network_access,
            "black_box": self.black_box,
            "raf_mek_only": self.raf_mek_only,
            "target_or_moa_required": self.target_or_moa_required,
        }


DRUG_MAPPING_SCOPE = DrugMappingScope()


# ---------------------------------------------------------------------------
# Strict-schema helpers

_BROAD_ID = re.compile(r"^BRD-[A-Za-z0-9][A-Za-z0-9-]{2,63}$")
_DEPMAP_ID = re.compile(r"^ACH-[0-9]{6}$")
_GENE = re.compile(r"^[A-Za-z][A-Za-z0-9-]{0,15}$")
_TEXT = re.compile(r"^[^\t\r\n]+$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_DATE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
_FLOAT_TEXT = re.compile(r"^-?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][-+]?[0-9]+)?$")
_MISSING_TOKENS = frozenset({"NA"})
#: Non-estimable numeric outcomes published as infinities (for example an
#: ``Inf`` IC50) are mapped to missing, never to a fabricated finite value.
_NONFINITE_TOKENS = frozenset({"Inf", "-Inf", "inf", "-inf", "Infinity", "-Infinity", "NaN", "nan"})
_PASSED_TOKENS = frozenset({"TRUE", "FALSE"})

_FAIL = partial(contract_fail, stage="schema", object_ref=("stage_n_drugs",))


def _pointer(path: str) -> str:
    text = str(path)
    if not text:
        return "/"
    return text if text.startswith("/") else "/" + text


def _wrong(code: str, path: str, expected: Any, actual: Any, *, remedy: str = "") -> None:
    _FAIL(code, _pointer(path), expected, actual, remedy=remedy)


def _text(
    value: Any,
    path: str,
    *,
    pattern: re.Pattern[str] | None = None,
    expected: str = "a non-empty string",
) -> str:
    if not isinstance(value, str) or not value:
        _wrong("E-SCHEMA-001", path, expected, value)
    if pattern is not None and not pattern.fullmatch(value):
        _wrong("E-SCHEMA-001", path, expected, value)
    return value


def _optional_text(value: Any, path: str) -> str | None:
    if value is None or value in _MISSING_TOKENS or value == "":
        return None
    if not isinstance(value, str) or not _TEXT.fullmatch(value):
        _wrong("E-SCHEMA-001", path, "a non-empty text value or NA", value)
    return value


def _number(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _wrong("E-NUM-001", path, "a finite real number", value)
    number = float(value)
    if not math.isfinite(number):
        _wrong("E-NUM-001", path, "a finite real number", value)
    return number


def _float_token(token: str, path: str) -> float | None:
    if token in _MISSING_TOKENS or token in _NONFINITE_TOKENS:
        return None
    if not isinstance(token, str) or not _FLOAT_TEXT.fullmatch(token):
        _wrong(
            "E-NUM-001",
            path,
            "a finite decimal number or the missing token NA",
            token,
            remedy="Missing values stay NA; they are never zero-filled.",
        )
    value = float(token)
    if not math.isfinite(value):
        _wrong("E-NUM-001", path, "a finite decimal number", token)
    return value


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
        raise ValueError("cannot format a non-finite fixture value")
    if value == 0.0:
        value = 0.0
    return f"{value:.6f}"


# ---------------------------------------------------------------------------
# Frozen annotations, classifications and tables


def parse_target_text(text: str | None, path: str = "target") -> tuple[str, ...]:
    """Return declared target genes from the PRISM comma-separated field."""

    if text is None:
        return ()
    genes: list[str] = []
    for token in text.split(","):
        gene = token.strip()
        if not gene:
            _wrong("E-SCHEMA-001", path, "non-empty comma-separated gene symbols", text)
        if not _GENE.fullmatch(gene):
            _wrong("E-SCHEMA-001", path, "gene-symbol targets", gene)
        if gene in genes:
            _wrong("E-MAP-001", path, "unique target genes", gene)
        genes.append(gene)
    return tuple(genes)


@dataclass(frozen=True)
class DrugAnnotation:
    """One declared PRISM drug annotation (derived from the per-dose rows)."""

    broad_id: str
    name: str
    moa: str | None
    target: str | None
    disease_area: str | None
    indication: str | None
    phase: str | None
    targets: tuple[str, ...] = field(init=False)

    def __post_init__(self) -> None:
        _text(self.broad_id, "annotation/broad_id", pattern=_BROAD_ID)
        _text(self.name, "annotation/name")
        for value, name in (
            (self.moa, "moa"),
            (self.target, "target"),
            (self.disease_area, "disease_area"),
            (self.indication, "indication"),
            (self.phase, "phase"),
        ):
            _optional_text(value, f"annotation/{name}")
        object.__setattr__(self, "targets", parse_target_text(self.target, "annotation/target"))

    @property
    def module_targets(self) -> tuple[str, ...]:
        return tuple(gene for gene in self.targets if gene in MODULE_TARGET_GENES)

    @property
    def other_targets(self) -> tuple[str, ...]:
        return tuple(gene for gene in self.targets if gene not in MODULE_TARGET_GENES)

    @property
    def target_classes(self) -> tuple[str, ...]:
        implied = {TARGET_GENE_CLASSES[gene] for gene in self.module_targets}
        return tuple(item for item in MODULE_CLASSES if item in implied)

    def to_dict(self) -> dict[str, Any]:
        return {
            "broad_id": self.broad_id,
            "name": self.name,
            "moa": self.moa,
            "target": self.target,
            "targets": list(self.targets),
            "disease_area": self.disease_area,
            "indication": self.indication,
            "phase": self.phase,
        }

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())


def normalize_moa_tokens(moa: str | None) -> tuple[str, ...]:
    """Return normalised comma-separated MOA tokens (lowercase, single-spaced)."""

    if moa is None:
        return ()
    tokens: list[str] = []
    for token in moa.split(","):
        normalized = " ".join(token.strip().lower().split())
        if normalized:
            tokens.append(normalized)
    return tuple(tokens)


@dataclass(frozen=True)
class DrugClassification:
    """Frozen RAF/MEK classification of one drug annotation."""

    broad_id: str
    status: str
    classes: tuple[str, ...]
    targets_in_module: tuple[str, ...]
    targets_other: tuple[str, ...]
    moa_evidence: bool
    target_evidence: bool
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        _text(self.broad_id, "classification/broad_id", pattern=_BROAD_ID)
        if self.status not in CLASSIFICATION_STATUSES:
            _wrong("E-SCHEMA-001", "classification/status", sorted(CLASSIFICATION_STATUSES), self.status)
        for item in self.classes:
            if item not in MODULE_CLASSES:
                _wrong("E-SCHEMA-001", "classification/classes", list(MODULE_CLASSES), item)
        if len(set(self.classes)) != len(self.classes):
            _wrong("E-MAP-001", "classification/classes", "unique evidence classes", self.classes)
        if tuple(item for item in MODULE_CLASSES if item in self.classes) != self.classes:
            _wrong("E-SCHEMA-001", "classification/classes", "canonical class order", self.classes)
        for gene in self.targets_in_module:
            if gene not in MODULE_TARGET_GENES:
                _wrong("E-MAP-001", "classification/targets_in_module", list(MODULE_TARGET_GENES), gene)
        for reason in self.reasons:
            if reason not in REASONS:
                _wrong("E-SCHEMA-001", "classification/reasons", sorted(REASONS), reason)
        if not isinstance(self.moa_evidence, bool):
            _wrong("E-SCHEMA-001", "classification/moa_evidence", "a boolean", self.moa_evidence)
        if not isinstance(self.target_evidence, bool):
            _wrong("E-SCHEMA-001", "classification/target_evidence", "a boolean", self.target_evidence)
        if self.status == CLASSIFIED:
            if not self.classes:
                _wrong("E-SCHEMA-001", "classification/classes", "at least one class", self.classes)
            if self.reasons:
                unexpected = tuple(reason for reason in self.reasons if reason != "target_annotation_missing")
                if unexpected:
                    _wrong(
                        "E-SCHEMA-001",
                        "classification/reasons",
                        "only target_annotation_missing is compatible with CLASSIFIED",
                        self.reasons,
                    )
        if self.status != CLASSIFIED and self.classes:
            _wrong("E-SCHEMA-001", "classification/classes", "no class unless CLASSIFIED", self.classes)

    @property
    def is_classified(self) -> bool:
        return self.status == CLASSIFIED

    def to_dict(self) -> dict[str, Any]:
        return {
            "broad_id": self.broad_id,
            "status": self.status,
            "classes": list(self.classes),
            "targets_in_module": list(self.targets_in_module),
            "targets_other": list(self.targets_other),
            "moa_evidence": self.moa_evidence,
            "target_evidence": self.target_evidence,
            "reasons": list(self.reasons),
        }

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())


def classify_annotation(annotation: DrugAnnotation) -> DrugClassification:
    """Classify one drug by declared MOA tokens, never by targets alone.

    Missing MOA => ``UNADJUDICATED`` even when the target list names a module
    gene: a target hit is not an MOA and must not force a mapping.  Present but
    unrelated MOA => ``NOT_MODULE``, with an audit reason when the target list
    contains a module gene (incidental off-target binding).
    """

    if not isinstance(annotation, DrugAnnotation):
        _wrong(
            "E-SCHEMA-001",
            "classification/annotation",
            "a DrugAnnotation",
            type(annotation).__name__,
        )
    module_targets = annotation.module_targets
    other_targets = annotation.other_targets
    target_evidence = annotation.target is not None
    tokens = normalize_moa_tokens(annotation.moa)
    found: set[str] = set()
    for token in tokens:
        target_class = MOA_CLASS_TOKENS.get(token)
        if target_class is not None:
            found.add(target_class)
    if not tokens:
        reasons: list[str] = ["missing_moa"]
        if module_targets:
            reasons.append("module_target_without_moa")
        return DrugClassification(
            broad_id=annotation.broad_id,
            status=UNADJUDICATED,
            classes=(),
            targets_in_module=module_targets,
            targets_other=other_targets,
            moa_evidence=False,
            target_evidence=target_evidence,
            reasons=tuple(reasons),
        )
    if found:
        reasons = ()
        if not target_evidence:
            reasons = ("target_annotation_missing",)
        return DrugClassification(
            broad_id=annotation.broad_id,
            status=CLASSIFIED,
            classes=tuple(item for item in MODULE_CLASSES if item in found),
            targets_in_module=module_targets,
            targets_other=other_targets,
            moa_evidence=True,
            target_evidence=target_evidence,
            reasons=reasons,
        )
    reasons = ["moa_not_raf_or_mek"]
    if module_targets:
        reasons.append("incidental_module_target")
    return DrugClassification(
        broad_id=annotation.broad_id,
        status=NOT_MODULE,
        classes=(),
        targets_in_module=module_targets,
        targets_other=other_targets,
        moa_evidence=True,
        target_evidence=target_evidence,
        reasons=tuple(reasons),
    )


@dataclass(frozen=True)
class TreatmentInfoTable:
    """Frozen derived annotations from the per-dose PRISM treatment table."""

    schema: str
    annotations: tuple[DrugAnnotation, ...]
    dose_counts: Mapping[str, int]
    row_count: int

    def __post_init__(self) -> None:
        if self.schema != TREATMENT_SCHEMA:
            _wrong("E-SCHEMA-001", "treatment/schema", TREATMENT_SCHEMA, self.schema)
        if not isinstance(self.annotations, tuple) or not self.annotations:
            _wrong("E-SCHEMA-001", "treatment/annotations", "a non-empty tuple", self.annotations)
        ids = [annotation.broad_id for annotation in self.annotations]
        if len(set(ids)) != len(ids):
            _wrong("E-MAP-001", "treatment/annotations", "unique broad_id values", ids)
        if tuple(sorted(ids)) != tuple(ids):
            _wrong("E-SCHEMA-001", "treatment/annotations", "ascending broad_id order", ids)
        _integer(self.row_count, "treatment/row_count")
        if not isinstance(self.dose_counts, Mapping) or set(self.dose_counts) != set(ids):
            _wrong(
                "E-MAP-001",
                "treatment/dose_counts",
                "one dose count per annotation",
                dict(self.dose_counts) if isinstance(self.dose_counts, Mapping) else self.dose_counts,
            )
        counts = {broad_id: _integer(self.dose_counts[broad_id], f"treatment/dose_counts/{broad_id}", minimum=1) for broad_id in ids}
        if sum(counts.values()) != self.row_count:
            _wrong(
                "E-REF-001",
                "treatment/row_count",
                sum(counts.values()),
                self.row_count,
            )
        object.__setattr__(self, "dose_counts", MappingProxyType(counts))

    @property
    def broad_ids(self) -> tuple[str, ...]:
        return tuple(annotation.broad_id for annotation in self.annotations)

    @property
    def annotation_map(self) -> Mapping[str, DrugAnnotation]:
        return MappingProxyType({annotation.broad_id: annotation for annotation in self.annotations})

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "annotations": [annotation.to_dict() for annotation in self.annotations],
            "dose_counts": dict(self.dose_counts),
            "row_count": self.row_count,
        }

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())


@dataclass(frozen=True)
class DoseResponseRecord:
    """One PRISM secondary-screen dose-response parameter row."""

    broad_id: str
    depmap_id: str
    ccle_name: str
    screen_id: str
    upper_limit: float | None
    lower_limit: float | None
    slope: float | None
    r2: float | None
    auc: float | None
    ec50: float | None
    ic50: float | None
    name: str
    moa: str | None
    target: str | None
    disease_area: str | None
    indication: str | None
    phase: str | None
    passed_str_profiling: bool
    row_name: str

    def __post_init__(self) -> None:
        _text(self.broad_id, "dose_response/broad_id", pattern=_BROAD_ID)
        _text(self.depmap_id, "dose_response/depmap_id", pattern=_DEPMAP_ID)
        _text(self.ccle_name, "dose_response/ccle_name")
        _text(self.screen_id, "dose_response/screen_id")
        _text(self.name, "dose_response/name")
        for value, name in (
            (self.upper_limit, "upper_limit"),
            (self.lower_limit, "lower_limit"),
            (self.slope, "slope"),
            (self.r2, "r2"),
            (self.auc, "auc"),
            (self.ec50, "ec50"),
            (self.ic50, "ic50"),
        ):
            if value is not None:
                _number(value, f"dose_response/{name}")
        for value, name in (
            (self.moa, "moa"),
            (self.target, "target"),
            (self.disease_area, "disease_area"),
            (self.indication, "indication"),
            (self.phase, "phase"),
        ):
            _optional_text(value, f"dose_response/{name}")
        if not isinstance(self.passed_str_profiling, bool):
            _wrong(
                "E-SCHEMA-001",
                "dose_response/passed_str_profiling",
                "a boolean",
                self.passed_str_profiling,
            )
        _text(self.row_name, "dose_response/row_name")

    def to_dict(self) -> dict[str, Any]:
        return {
            "broad_id": self.broad_id,
            "depmap_id": self.depmap_id,
            "ccle_name": self.ccle_name,
            "screen_id": self.screen_id,
            "upper_limit": self.upper_limit,
            "lower_limit": self.lower_limit,
            "slope": self.slope,
            "r2": self.r2,
            "auc": self.auc,
            "ec50": self.ec50,
            "ic50": self.ic50,
            "name": self.name,
            "moa": self.moa,
            "target": self.target,
            "disease_area": self.disease_area,
            "indication": self.indication,
            "phase": self.phase,
            "passed_str_profiling": self.passed_str_profiling,
            "row_name": self.row_name,
        }

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())


@dataclass(frozen=True)
class DoseResponseExclusion:
    """One real PRISM row that is not a cell-line-level dose-response record.

    The published secondary-screen table contains aggregate rows whose
    ``depmap_id`` is ``NA`` (10,812 of 701,004 rows in the audited release).
    They cannot be joined to a DepMap cell-line feature and are surfaced here
    with a reason instead of being silently dropped or force-mapped.
    """

    broad_id: str
    depmap_id_raw: str
    reason: str
    count: int = 1

    def __post_init__(self) -> None:
        _text(self.broad_id, "exclusion/broad_id", pattern=_BROAD_ID)
        if not isinstance(self.depmap_id_raw, str) or not self.depmap_id_raw:
            _wrong("E-SCHEMA-001", "exclusion/depmap_id_raw", "the raw depmap_id token", self.depmap_id_raw)
        if self.reason not in EXCLUSION_REASONS:
            _wrong("E-SCHEMA-001", "exclusion/reason", sorted(EXCLUSION_REASONS), self.reason)
        _integer(self.count, "exclusion/count", minimum=1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "broad_id": self.broad_id,
            "depmap_id_raw": self.depmap_id_raw,
            "reason": self.reason,
            "count": self.count,
        }


@dataclass(frozen=True)
class DoseResponseTable:
    """Frozen secondary-screen dose-response table."""

    schema: str
    records: tuple[DoseResponseRecord, ...]
    excluded_rows: tuple[DoseResponseExclusion, ...] = ()

    def __post_init__(self) -> None:
        if self.schema != DOSE_RESPONSE_SCHEMA:
            _wrong("E-SCHEMA-001", "dose_response/schema", DOSE_RESPONSE_SCHEMA, self.schema)
        if not isinstance(self.records, tuple):
            _wrong(
                "E-SCHEMA-001",
                "dose_response/records",
                "a tuple (empty is allowed: a classified drug may have no rows)",
                self.records,
            )
        keys = [
            (record.broad_id, record.depmap_id, record.screen_id)
            for record in self.records
        ]
        if len(set(keys)) != len(keys):
            _wrong(
                "E-MAP-001",
                "dose_response/records",
                "unique (broad_id, depmap_id, screen_id) rows",
                keys,
            )
        if tuple(sorted(keys)) != tuple(keys):
            _wrong(
                "E-SCHEMA-001",
                "dose_response/records",
                "sorted (broad_id, depmap_id, screen_id) order",
                keys,
            )
        if not isinstance(self.excluded_rows, tuple):
            _wrong(
                "E-SCHEMA-001",
                "dose_response/excluded_rows",
                "a tuple of DoseResponseExclusion",
                type(self.excluded_rows).__name__,
            )
        exclusion_keys = [
            (item.broad_id, item.depmap_id_raw, item.reason) for item in self.excluded_rows
        ]
        if len(set(exclusion_keys)) != len(exclusion_keys):
            _wrong(
                "E-MAP-001",
                "dose_response/excluded_rows",
                "unique (broad_id, depmap_id_raw, reason) exclusions",
                exclusion_keys,
            )
        if tuple(sorted(exclusion_keys)) != tuple(exclusion_keys):
            _wrong(
                "E-SCHEMA-001",
                "dose_response/excluded_rows",
                "sorted (broad_id, depmap_id_raw, reason) order",
                exclusion_keys,
            )

    @property
    def broad_ids(self) -> tuple[str, ...]:
        return tuple(sorted({record.broad_id for record in self.records}))

    @property
    def cell_lines(self) -> tuple[str, ...]:
        return tuple(sorted({record.depmap_id for record in self.records}))

    def summaries(self) -> Mapping[str, "DoseResponseSummary"]:
        grouped: dict[str, list[DoseResponseRecord]] = {}
        for record in self.records:
            grouped.setdefault(record.broad_id, []).append(record)
        return MappingProxyType(
            {
                broad_id: DoseResponseSummary(
                    broad_id=broad_id,
                    rows=len(rows),
                    cell_line_ids=tuple(sorted({record.depmap_id for record in rows})),
                    screen_ids=tuple(sorted({record.screen_id for record in rows})),
                    auc_missing=sum(1 for record in rows if record.auc is None),
                    passed_rows=sum(1 for record in rows if record.passed_str_profiling),
                )
                for broad_id, rows in sorted(grouped.items())
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "records": [record.to_dict() for record in self.records],
            "excluded_rows": [item.to_dict() for item in self.excluded_rows],
        }

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())


@dataclass(frozen=True)
class DoseResponseSummary:
    """Per-drug dose-response availability summary.

    ``rows`` counts long-format screen rows; ``cell_line_ids`` counts the
    distinct cell lines, i.e. the unique cell-drug pairs used by the design §4
    "cell-drug AUC" accounting.  A drug measured in two screens therefore has
    more rows than pairs, which is surfaced rather than hidden.
    """

    broad_id: str
    rows: int
    cell_line_ids: tuple[str, ...]
    screen_ids: tuple[str, ...]
    auc_missing: int
    passed_rows: int

    def __post_init__(self) -> None:
        _text(self.broad_id, "summary/broad_id", pattern=_BROAD_ID)
        _integer(self.rows, "summary/rows", minimum=1)
        _integer(self.auc_missing, "summary/auc_missing")
        _integer(self.passed_rows, "summary/passed_rows")
        if self.auc_missing > self.rows:
            _wrong("E-NUM-001", "summary/auc_missing", "<= rows", self.auc_missing)
        if self.passed_rows > self.rows:
            _wrong("E-NUM-001", "summary/passed_rows", "<= rows", self.passed_rows)
        for name, values in (
            ("cell_line_ids", self.cell_line_ids),
            ("screen_ids", self.screen_ids),
        ):
            if not isinstance(values, tuple) or not values:
                _wrong("E-SCHEMA-001", f"summary/{name}", "a non-empty tuple", values)
            if tuple(sorted(values)) != values:
                _wrong("E-SCHEMA-001", f"summary/{name}", "ascending order", values)
            if len(set(values)) != len(values):
                _wrong("E-MAP-001", f"summary/{name}", "unique values", values)
        if len(self.cell_line_ids) > self.rows:
            _wrong(
                "E-MAP-001",
                "summary/cell_line_ids",
                "at most one distinct cell line per row",
                {"cell_lines": len(self.cell_line_ids), "rows": self.rows},
            )
        if len(self.screen_ids) > self.rows:
            _wrong(
                "E-MAP-001",
                "summary/screen_ids",
                "at most one distinct screen per row",
                {"screens": len(self.screen_ids), "rows": self.rows},
            )

    @property
    def pairs(self) -> int:
        """Distinct cell-drug pairs (design §4 accounting)."""

        return len(self.cell_line_ids)

    def to_dict(self) -> dict[str, Any]:
        return {
            "broad_id": self.broad_id,
            "rows": self.rows,
            "cell_line_ids": list(self.cell_line_ids),
            "screen_ids": list(self.screen_ids),
            "pairs": self.pairs,
            "auc_missing": self.auc_missing,
            "passed_rows": self.passed_rows,
        }


@dataclass(frozen=True)
class ModuleDrug:
    """One RAF/MEK drug with classification and adjudication status."""

    annotation: DrugAnnotation
    classification: DrugClassification
    summary: DoseResponseSummary | None
    adjudication: str
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.annotation, DrugAnnotation):
            _wrong("E-SCHEMA-001", "module_drug/annotation", "a DrugAnnotation", type(self.annotation).__name__)
        if not isinstance(self.classification, DrugClassification):
            _wrong(
                "E-SCHEMA-001",
                "module_drug/classification",
                "a DrugClassification",
                type(self.classification).__name__,
            )
        if self.annotation.broad_id != self.classification.broad_id:
            _wrong(
                "E-MAP-001",
                "module_drug/broad_id",
                "annotation and classification share a broad_id",
                (self.annotation.broad_id, self.classification.broad_id),
            )
        if self.classification.status != CLASSIFIED:
            _wrong(
                "E-SCHEMA-001",
                "module_drug/classification/status",
                CLASSIFIED,
                self.classification.status,
            )
        if self.adjudication not in ADJUDICATION_STATUSES:
            _wrong("E-SCHEMA-001", "module_drug/adjudication", sorted(ADJUDICATION_STATUSES), self.adjudication)
        if self.summary is not None:
            if not isinstance(self.summary, DoseResponseSummary):
                _wrong(
                    "E-SCHEMA-001",
                    "module_drug/summary",
                    "a DoseResponseSummary or None",
                    type(self.summary).__name__,
                )
            if self.summary.broad_id != self.annotation.broad_id:
                _wrong(
                    "E-MAP-001",
                    "module_drug/summary/broad_id",
                    self.annotation.broad_id,
                    self.summary.broad_id,
                )
        if self.adjudication == ADJUDICATED:
            if self.summary is None:
                _wrong(
                    "E-SCHEMA-001",
                    "module_drug/adjudication",
                    "a dose-response summary for ADJUDICATED",
                    None,
                )
            if self.reasons:
                _wrong("E-SCHEMA-001", "module_drug/reasons", "no reasons for ADJUDICATED", self.reasons)
        else:
            if not self.reasons:
                _wrong(
                    "E-SCHEMA-001",
                    "module_drug/reasons",
                    "a reason for UNADJUDICATED",
                    (),
                )
            for reason in self.reasons:
                if reason not in REASONS:
                    _wrong("E-SCHEMA-001", "module_drug/reasons", sorted(REASONS), reason)
            if self.summary is not None and "no_dose_response_data" in self.reasons:
                _wrong(
                    "E-SCHEMA-001",
                    "module_drug/reasons",
                    "no no_dose_response_data reason when rows exist",
                    self.reasons,
                )

    @property
    def broad_id(self) -> str:
        return self.annotation.broad_id

    def to_dict(self) -> dict[str, Any]:
        return {
            "broad_id": self.annotation.broad_id,
            "name": self.annotation.name,
            "classes": list(self.classification.classes),
            "status": self.classification.status,
            "targets_in_module": list(self.classification.targets_in_module),
            "adjudication": self.adjudication,
            "reasons": list(self.reasons),
            "dose_response": None if self.summary is None else self.summary.to_dict(),
        }

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())


@dataclass(frozen=True)
class ModuleDrugTable:
    """Frozen RAF/MEK subset table."""

    schema: str
    drugs: tuple[ModuleDrug, ...]

    def __post_init__(self) -> None:
        if self.schema != MODULE_DRUG_TABLE_SCHEMA:
            _wrong("E-SCHEMA-001", "module_table/schema", MODULE_DRUG_TABLE_SCHEMA, self.schema)
        if not isinstance(self.drugs, tuple):
            _wrong(
                "E-SCHEMA-001",
                "module_table/drugs",
                "a tuple (empty when no RAF/MEK drug is declared)",
                self.drugs,
            )
        ids = [drug.broad_id for drug in self.drugs]
        if len(set(ids)) != len(ids):
            _wrong("E-MAP-001", "module_table/drugs", "unique broad_id values", ids)
        if tuple(sorted(ids)) != tuple(ids):
            _wrong("E-SCHEMA-001", "module_table/drugs", "ascending broad_id order", ids)

    @property
    def classified(self) -> tuple[ModuleDrug, ...]:
        return tuple(self.drugs)

    @property
    def adjudicated(self) -> tuple[ModuleDrug, ...]:
        return tuple(drug for drug in self.drugs if drug.adjudication == ADJUDICATED)

    @property
    def unadjudicated(self) -> tuple[ModuleDrug, ...]:
        return tuple(drug for drug in self.drugs if drug.adjudication == UNADJUDICATED)

    @property
    def raf_drugs(self) -> tuple[ModuleDrug, ...]:
        return tuple(drug for drug in self.drugs if RAF_INHIBITOR in drug.classification.classes)

    @property
    def mek_drugs(self) -> tuple[ModuleDrug, ...]:
        return tuple(drug for drug in self.drugs if MEK_INHIBITOR in drug.classification.classes)

    @property
    def dual_drugs(self) -> tuple[ModuleDrug, ...]:
        return tuple(
            drug
            for drug in self.drugs
            if RAF_INHIBITOR in drug.classification.classes
            and MEK_INHIBITOR in drug.classification.classes
        )

    @property
    def target_genes(self) -> tuple[str, ...]:
        return MODULE_TARGET_GENES

    @property
    def cell_lines(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                {
                    cell_line
                    for drug in self.drugs
                    if drug.summary is not None
                    for cell_line in drug.summary.cell_line_ids
                }
            )
        )

    @property
    def dose_response_rows(self) -> int:
        return sum(drug.summary.rows for drug in self.drugs if drug.summary is not None)

    @property
    def dose_response_pairs(self) -> int:
        """Distinct cell-drug pairs of the RAF/MEK subset (design §4)."""

        return sum(drug.summary.pairs for drug in self.drugs if drug.summary is not None)

    @property
    def screen_ids(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                {
                    screen_id
                    for drug in self.drugs
                    if drug.summary is not None
                    for screen_id in drug.summary.screen_ids
                }
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "target_genes": list(MODULE_TARGET_GENES),
            "drugs": [drug.to_dict() for drug in self.drugs],
        }

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())


@dataclass(frozen=True)
class DrugDataset:
    """Frozen PRISM-derived dataset: annotations, classes and module subset."""

    schema: str
    treatment: TreatmentInfoTable
    dose_response: DoseResponseTable
    classifications: tuple[DrugClassification, ...]
    module_drugs: ModuleDrugTable
    unannotated_dose_broad_ids: tuple[str, ...]
    fixture_manifest_digest: str = ""
    content_digest: str = ""

    def __post_init__(self) -> None:
        if self.schema != DRUG_DATASET_SCHEMA:
            _wrong("E-SCHEMA-001", "dataset/schema", DRUG_DATASET_SCHEMA, self.schema)
        for value, name in (
            (self.treatment, "treatment"),
            (self.dose_response, "dose_response"),
            (self.module_drugs, "module_drugs"),
        ):
            if value is None:
                _wrong("E-SCHEMA-001", f"dataset/{name}", "a parsed table", None)
        classification_ids = tuple(item.broad_id for item in self.classifications)
        if len(set(classification_ids)) != len(classification_ids):
            _wrong("E-MAP-001", "dataset/classifications", "unique broad_id values", classification_ids)
        if tuple(sorted(classification_ids)) != classification_ids:
            _wrong("E-SCHEMA-001", "dataset/classifications", "ascending broad_id order", classification_ids)
        if set(classification_ids) != set(self.treatment.broad_ids):
            _wrong(
                "E-MAP-001",
                "dataset/classifications",
                "one classification per treatment annotation",
                sorted(set(classification_ids) ^ set(self.treatment.broad_ids)),
            )
        if self.unannotated_dose_broad_ids:
            if tuple(sorted(self.unannotated_dose_broad_ids)) != self.unannotated_dose_broad_ids:
                _wrong(
                    "E-SCHEMA-001",
                    "dataset/unannotated_dose_broad_ids",
                    "ascending broad_id order",
                    self.unannotated_dose_broad_ids,
                )
            if len(set(self.unannotated_dose_broad_ids)) != len(self.unannotated_dose_broad_ids):
                _wrong(
                    "E-MAP-001",
                    "dataset/unannotated_dose_broad_ids",
                    "unique broad_id values",
                    self.unannotated_dose_broad_ids,
                )
        if self.fixture_manifest_digest:
            _sha256(self.fixture_manifest_digest, "dataset/fixture_manifest_digest")
        computed = stable_digest(self._content_payload())
        if self.content_digest and self.content_digest != computed:
            _wrong(
                "E-REF-001",
                "dataset/content_digest",
                computed,
                self.content_digest,
            )
        object.__setattr__(self, "content_digest", computed)

    def _content_payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "treatment": self.treatment.to_dict(),
            "dose_response": self.dose_response.to_dict(),
            "classifications": [item.to_dict() for item in self.classifications],
            "module_drugs": self.module_drugs.to_dict(),
            "unannotated_dose_broad_ids": list(self.unannotated_dose_broad_ids),
            "counts": self.counts,
        }

    @property
    def digest(self) -> str:
        return self.content_digest

    @property
    def classifications_map(self) -> Mapping[str, DrugClassification]:
        return MappingProxyType({item.broad_id: item for item in self.classifications})

    @property
    def unadjudicated_classifications(self) -> tuple[DrugClassification, ...]:
        return tuple(item for item in self.classifications if item.status == UNADJUDICATED)

    @property
    def not_module_classifications(self) -> tuple[DrugClassification, ...]:
        return tuple(item for item in self.classifications if item.status == NOT_MODULE)

    @property
    def counts(self) -> dict[str, int]:
        summaries = self.dose_response.summaries()
        return {
            "treatment_rows": self.treatment.row_count,
            "treatment_drugs": len(self.treatment.annotations),
            "dose_response_rows": len(self.dose_response.records),
            "dose_response_drugs": len(self.dose_response.broad_ids),
            "dose_response_cell_lines": len(self.dose_response.cell_lines),
            "dose_response_pairs": sum(
                len(summary.cell_line_ids)
                for summary in self.dose_response.summaries().values()
            ),
            "dose_response_screens": len(
                {
                    record.screen_id
                    for record in self.dose_response.records
                }
            ),
            "dose_response_excluded_rows": sum(
                item.count for item in self.dose_response.excluded_rows
            ),
            "dose_response_missing_auc": sum(
                1 for record in self.dose_response.records if record.auc is None
            ),
            "dose_response_passed": sum(
                1 for record in self.dose_response.records if record.passed_str_profiling
            ),
            "classified_module_drugs": len(self.module_drugs.drugs),
            "adjudicated_module_drugs": len(self.module_drugs.adjudicated),
            "unadjudicated_module_drugs": len(self.module_drugs.unadjudicated),
            "raf_inhibitors": len(self.module_drugs.raf_drugs),
            "mek_inhibitors": len(self.module_drugs.mek_drugs),
            "dual_raf_mek": len(self.module_drugs.dual_drugs),
            "unannotated_drugs": len(self.unadjudicated_classifications),
            "not_module_drugs": len(self.not_module_classifications),
            "unannotated_dose_broad_ids": len(self.unannotated_dose_broad_ids),
            "module_dose_response_rows": self.module_drugs.dose_response_rows,
        }

    def to_dict(self) -> dict[str, Any]:
        return self._content_payload()


# ---------------------------------------------------------------------------
# Table parsing and joining


def _require_local_file(path: str | Path, *, repo_root: Path | None, allow_repository_path: bool) -> Path:
    text = str(path)
    if "://" in text or text.startswith(("http:", "https:", "ftp:", "s3:", "gs:")):
        _wrong(
            "E-SCHEMA-001",
            "load/path",
            "a local filesystem path (no network URL)",
            text,
            remedy="Stage N-1 loaders are offline-only and never fetch a URL.",
        )
    resolved = Path(text).resolve()
    if not resolved.is_file():
        _wrong("E-REF-001", "load/path", "an existing local file", text)
    if not allow_repository_path and repo_root is not None:
        root = Path(repo_root).resolve()
        if resolved == root or root in resolved.parents:
            _wrong(
                "E-SCHEMA-001",
                "load/path",
                "a local-only directory outside the repository",
                text,
                remedy="Real PRISM bytes are local-only and never written inside the repository.",
            )
    return resolved


def _read_csv_text(raw: bytes, name: str) -> tuple[list[str], list[tuple[int, list[str]]]]:
    """Decode a PRISM CSV payload as UTF-8 with LF or CRLF line endings.

    Real PRISM releases use comma-separated rows with CRLF endings and quoted
    fields that contain commas (for example the SMILES and indication columns),
    so a tab split would silently corrupt them.  The parser is the standard
    ``csv`` reader (strict mode): only comma delimiters are admitted, a bare CR
    or mixed line ending is rejected, and the header/row widths are validated by
    the caller.  The synthetic fixture uses the same reader with LF endings.
    """

    if raw.startswith(b"\xef\xbb\xbf"):
        _wrong("E-SCHEMA-001", name, "no UTF-8 byte-order mark", "BOM")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        _wrong("E-SCHEMA-001", name, "valid UTF-8 text", "invalid UTF-8")
        raise AssertionError("unreachable")
    if "\r" in text:
        if text.count("\r\n") != text.count("\r"):
            _wrong(
                "E-SCHEMA-001",
                name,
                "LF or CRLF line endings only",
                "a bare carriage return",
            )
        if text.count("\r\n") != text.count("\n"):
            _wrong(
                "E-SCHEMA-001",
                name,
                "consistent LF or CRLF line endings",
                "mixed line endings",
            )
        text = text.replace("\r\n", "\n")
    if not text.endswith("\n"):
        _wrong("E-SCHEMA-001", name, "a trailing newline", "no trailing newline")
    reader = csv.reader(io.StringIO(text), delimiter=",", strict=True)
    try:
        header = next(reader)
        rows: list[tuple[int, list[str]]] = [
            (offset, row) for offset, row in enumerate(reader, start=2)
        ]
    except csv.Error as exc:
        _wrong("E-SCHEMA-001", name, "valid comma-separated CSV", str(exc))
        raise AssertionError("unreachable")
    return header, rows


def _read_tsv_file(path: Path, name: str) -> tuple[list[str], list[tuple[int, list[str]]]]:
    return _read_csv_text(path.read_bytes(), name)


def _exact_header(header: Sequence[str], columns: Sequence[str], name: str) -> None:
    if list(header) != list(columns):
        _wrong("E-SCHEMA-001", f"{name}/header", list(columns), list(header))


def _row_width(rows: Sequence[tuple[int, list[str]]], width: int, name: str) -> None:
    for offset, row in rows:
        if len(row) != width:
            _wrong("E-SCHEMA-001", f"{name}/row[{offset}]", f"{width} columns", len(row))


def _annotation_fields_from_treatment(row: Sequence[str]) -> tuple[Any, ...]:
    column_name, broad_id, dose, screen_id, compound_plate, name, moa, target, disease, indication, smiles, phase = row
    _text(column_name, "treatment/column_name")
    _text(broad_id, "treatment/broad_id", pattern=_BROAD_ID)
    dose_value = _float_token(dose, "treatment/dose")
    if dose_value is None or dose_value <= 0.0:
        _wrong("E-NUM-001", "treatment/dose", "a positive finite dose", dose)
    _text(screen_id, "treatment/screen_id")
    _text(compound_plate, "treatment/compound_plate")
    _text(name, "treatment/name")
    return (
        broad_id,
        column_name,
        dose_value,
        screen_id,
        compound_plate,
        name,
        _optional_text(moa, "treatment/moa"),
        _optional_text(target, "treatment/target"),
        _optional_text(disease, "treatment/disease.area"),
        _optional_text(indication, "treatment/indication"),
        _optional_text(smiles, "treatment/smiles"),
        _optional_text(phase, "treatment/phase"),
    )


def load_treatment_info(path: str | Path | None = None) -> TreatmentInfoTable:
    """Load the PRISM per-dose treatment info table with a strict schema.

    ``path`` defaults to the committed synthetic fixture file when ``None``.
    The loader never fetches a URL; the real PRISM table is local-only and is
    loaded through :func:`load_prism_directory`.
    """

    if path is None:
        path = FIXTURE_DIR / TREATMENT_FIXTURE_NAME
    resolved = _require_local_file(path, repo_root=None, allow_repository_path=True)
    header, rows = _read_tsv_file(resolved, "treatment_info")
    _exact_header(header, TREATMENT_COLUMNS, "treatment_info")
    _row_width(rows, len(TREATMENT_COLUMNS), "treatment_info")
    annotation_fields: dict[str, tuple[Any, ...]] = {}
    column_names: set[str] = set()
    dose_counts: dict[str, int] = {}
    for offset, row in rows:
        fields = _annotation_fields_from_treatment(row)
        broad_id, column_name = fields[0], fields[1]
        if column_name in column_names:
            _wrong(
                "E-MAP-001",
                f"treatment_info/row[{offset}]/column_name",
                "a unique column_name",
                column_name,
            )
        column_names.add(column_name)
        stable_fields = (fields[0], *fields[5:])
        previous = annotation_fields.get(broad_id)
        if previous is not None and previous != stable_fields:
            _wrong(
                "E-MAP-001",
                f"treatment_info/row[{offset}]",
                "one consistent annotation per broad_id",
                {"broad_id": broad_id, "previous": previous, "current": stable_fields},
                remedy="Per-dose rows must repeat identical name/MOA/target metadata.",
            )
        annotation_fields[broad_id] = stable_fields
        dose_counts[broad_id] = dose_counts.get(broad_id, 0) + 1
    annotations = tuple(
        DrugAnnotation(
            broad_id=fields[0],
            name=fields[1],
            moa=fields[2],
            target=fields[3],
            disease_area=fields[4],
            indication=fields[5],
            phase=fields[7],
        )
        for _broad_id, fields in sorted(annotation_fields.items())
    )
    return TreatmentInfoTable(
        schema=TREATMENT_SCHEMA,
        annotations=annotations,
        dose_counts=MappingProxyType(dose_counts),
        row_count=len(rows),
    )


def load_dose_response(path: str | Path | None = None) -> DoseResponseTable:
    """Load the PRISM secondary-screen dose-response parameter table strictly."""

    if path is None:
        path = FIXTURE_DIR / DOSE_RESPONSE_FIXTURE_NAME
    resolved = _require_local_file(path, repo_root=None, allow_repository_path=True)
    header, rows = _read_tsv_file(resolved, "dose_response")
    _exact_header(header, DOSE_RESPONSE_COLUMNS, "dose_response")
    _row_width(rows, len(DOSE_RESPONSE_COLUMNS), "dose_response")
    records: list[DoseResponseRecord] = []
    excluded_counts: dict[tuple[str, str, str], int] = {}
    seen: set[tuple[str, str, str]] = set()
    for offset, row in rows:
        (
            broad_id,
            depmap_id,
            ccle_name,
            screen_id,
            upper_limit,
            lower_limit,
            slope,
            r2,
            auc,
            ec50,
            ic50,
            name,
            moa,
            target,
            disease,
            indication,
            _smiles,
            phase,
            passed,
            row_name,
        ) = row
        if depmap_id in _MISSING_TOKENS or depmap_id == "":
            _text(broad_id, f"dose_response/row[{offset}]/broad_id", pattern=_BROAD_ID)
            exclusion_key = (broad_id, depmap_id or "NA", "missing_depmap_id")
            if exclusion_key in excluded_counts:
                excluded_counts[exclusion_key] += 1
            else:
                excluded_counts[exclusion_key] = 1
            continue
        key = (broad_id, depmap_id, screen_id)
        if key in seen:
            _wrong(
                "E-MAP-001",
                f"dose_response/row[{offset}]",
                "a unique (broad_id, depmap_id, screen_id) row",
                key,
            )
        seen.add(key)
        if passed not in _PASSED_TOKENS:
            _wrong(
                "E-SCHEMA-001",
                f"dose_response/row[{offset}]/passed_str_profiling",
                sorted(_PASSED_TOKENS),
                passed,
            )
        records.append(
            DoseResponseRecord(
                broad_id=broad_id,
                depmap_id=depmap_id,
                ccle_name=ccle_name,
                screen_id=screen_id,
                upper_limit=_float_token(upper_limit, f"dose_response/row[{offset}]/upper_limit"),
                lower_limit=_float_token(lower_limit, f"dose_response/row[{offset}]/lower_limit"),
                slope=_float_token(slope, f"dose_response/row[{offset}]/slope"),
                r2=_float_token(r2, f"dose_response/row[{offset}]/r2"),
                auc=_float_token(auc, f"dose_response/row[{offset}]/auc"),
                ec50=_float_token(ec50, f"dose_response/row[{offset}]/ec50"),
                ic50=_float_token(ic50, f"dose_response/row[{offset}]/ic50"),
                name=name,
                moa=_optional_text(moa, f"dose_response/row[{offset}]/moa"),
                target=_optional_text(target, f"dose_response/row[{offset}]/target"),
                disease_area=_optional_text(disease, f"dose_response/row[{offset}]/disease.area"),
                indication=_optional_text(indication, f"dose_response/row[{offset}]/indication"),
                phase=_optional_text(phase, f"dose_response/row[{offset}]/phase"),
                passed_str_profiling=passed == "TRUE",
                row_name=row_name,
            )
        )
    return DoseResponseTable(
        schema=DOSE_RESPONSE_SCHEMA,
        records=tuple(
            sorted(
                records,
                key=lambda record: (record.broad_id, record.depmap_id, record.screen_id),
            )
        ),
        excluded_rows=tuple(
            DoseResponseExclusion(
                broad_id=broad_id,
                depmap_id_raw=depmap_id_raw,
                reason=reason,
                count=count,
            )
            for (broad_id, depmap_id_raw, reason), count in sorted(excluded_counts.items())
        ),
    )


def _compatible(left: Any, right: Any) -> bool:
    return left == right or left is None or right is None


def join_treatment_and_dose_response(
    treatment: TreatmentInfoTable,
    dose_response: DoseResponseTable,
) -> DrugDataset:
    """Join annotations and dose response, classify drugs and build the module table."""

    if not isinstance(treatment, TreatmentInfoTable):
        _wrong(
            "E-SCHEMA-001",
            "join/treatment",
            "a TreatmentInfoTable",
            type(treatment).__name__,
        )
    if not isinstance(dose_response, DoseResponseTable):
        _wrong(
            "E-SCHEMA-001",
            "join/dose_response",
            "a DoseResponseTable",
            type(dose_response).__name__,
        )
    annotations = treatment.annotation_map
    summaries = dose_response.summaries()
    for record in dose_response.records:
        annotation = annotations.get(record.broad_id)
        if annotation is None:
            continue
        if record.name != annotation.name:
            _wrong(
                "E-MAP-001",
                f"dose_response/{record.broad_id}/name",
                annotation.name,
                record.name,
                remedy="The dose-response annotation must agree with the treatment table.",
            )
        if not _compatible(record.moa, annotation.moa):
            _wrong(
                "E-MAP-001",
                f"dose_response/{record.broad_id}/moa",
                annotation.moa,
                record.moa,
            )
        if not _compatible(record.target, annotation.target):
            _wrong(
                "E-MAP-001",
                f"dose_response/{record.broad_id}/target",
                annotation.target,
                record.target,
            )
    classifications = tuple(
        classify_annotation(annotation) for annotation in treatment.annotations
    )
    unannotated_dose_ids = tuple(
        sorted(
            {
                record.broad_id
                for record in dose_response.records
                if record.broad_id not in annotations
            }
        )
    )
    module_drugs: list[ModuleDrug] = []
    for classification in classifications:
        if classification.status != CLASSIFIED:
            continue
        annotation = annotations[classification.broad_id]
        summary = summaries.get(classification.broad_id)
        if summary is None:
            adjudication = UNADJUDICATED
            reasons = ("no_dose_response_data",)
        else:
            adjudication = ADJUDICATED
            reasons = ()
        module_drugs.append(
            ModuleDrug(
                annotation=annotation,
                classification=classification,
                summary=summary,
                adjudication=adjudication,
                reasons=reasons,
            )
        )
    module_table = ModuleDrugTable(
        schema=MODULE_DRUG_TABLE_SCHEMA,
        drugs=tuple(sorted(module_drugs, key=lambda drug: drug.broad_id)),
    )
    return DrugDataset(
        schema=DRUG_DATASET_SCHEMA,
        treatment=treatment,
        dose_response=dose_response,
        classifications=classifications,
        module_drugs=module_table,
        unannotated_dose_broad_ids=unannotated_dose_ids,
    )


def load_prism_pair(
    treatment_path: str | Path,
    dose_response_path: str | Path,
    *,
    repo_root: Path | None = REPO_ROOT,
    allow_repository_path: bool = False,
) -> DrugDataset:
    """Load a local-only PRISM pair and join it.

    ``allow_repository_path=True`` is reserved for tests of throw-away copies;
    the default refuses repository paths because real PRISM bytes are never
    committed.  No network access is possible: both loaders require local files.
    """

    treatment_file = _require_local_file(
        treatment_path,
        repo_root=repo_root,
        allow_repository_path=allow_repository_path,
    )
    dose_response_file = _require_local_file(
        dose_response_path,
        repo_root=repo_root,
        allow_repository_path=allow_repository_path,
    )
    return join_treatment_and_dose_response(
        load_treatment_info(treatment_file),
        load_dose_response(dose_response_file),
    )


def load_prism_directory(
    directory: str | Path,
    *,
    repo_root: Path = REPO_ROOT,
) -> DrugDataset:
    """Load the real PRISM directory (local-only, outside the repository)."""

    root = Path(directory).resolve()
    if not root.is_dir():
        _wrong("E-REF-001", "load/directory", "an existing local PRISM directory", str(directory))
    resolved_root = root.resolve()
    repository = Path(repo_root).resolve()
    if resolved_root == repository or repository in resolved_root.parents:
        _wrong(
            "E-SCHEMA-001",
            "load/directory",
            "a local-only directory outside the repository",
            str(directory),
            remedy="Real PRISM bytes are local-only and never committed or read from the repo.",
        )
    treatment_path = resolved_root / TREATMENT_FILENAME
    dose_response_path = resolved_root / DOSE_RESPONSE_FILENAME
    return load_prism_pair(
        treatment_path,
        dose_response_path,
        repo_root=repo_root,
        allow_repository_path=False,
    )


# ---------------------------------------------------------------------------
# Synthetic fixture (self-authored CC0; no PRISM bytes)


FIXTURE_ID = "stage_n_drugs_synthetic"
FIXTURE_VERSION = "1.0.0"
CREATED_AT = "2026-12-12"
FIXTURE_LICENSE_ID = "CC0-1.0"
FIXTURE_LICENSE_URI = "https://creativecommons.org/publicdomain/zero/1.0/"
FIXTURE_ATTRIBUTION = (
    "Self-authored deterministic synthetic Stage N-1 PRISM-schema fixture. "
    "No PRISM or DepMap data bytes are included or redistributed; broad_id, "
    "drug and gene names are synthetic placeholders or public nomenclature."
)
FIXTURE_MANIFEST_NAME = "manifest.json"
TREATMENT_FIXTURE_NAME = "treatment_info.csv"
DOSE_RESPONSE_FIXTURE_NAME = "dose_response.csv"

_TABLE_SCHEMAS: Mapping[str, str] = MappingProxyType(
    {
        TREATMENT_FIXTURE_NAME: "cytoweave.stage_n.prism_treatment_info_fixture/v1",
        DOSE_RESPONSE_FIXTURE_NAME: "cytoweave.stage_n.prism_dose_response_fixture/v1",
    }
)
_FIXTURE_MEMBERS: tuple[tuple[str, str], ...] = (
    (TREATMENT_FIXTURE_NAME, "treatment_info_table"),
    (DOSE_RESPONSE_FIXTURE_NAME, "dose_response_table"),
    ("README.md", "documentation"),
)

#: Synthetic drugs: (broad_id, name, moa, target, phase).
_FIXTURE_DRUGS: tuple[tuple[str, str, str, str, str], ...] = (
    ("BRD-K00000001-001-01-1", "syn-raf-inhibitor-1", "RAF inhibitor", "BRAF, RAF1", "Launched"),
    ("BRD-K00000002-001-01-1", "syn-raf-inhibitor-2", "RAF inhibitor", "BRAF", "Phase 2"),
    ("BRD-K00000003-001-01-1", "syn-mek-inhibitor-1", "MEK inhibitor", "MAP2K1, MAP2K2", "Launched"),
    ("BRD-K00000004-001-01-1", "syn-mek-inhibitor-2", "MEK inhibitor", "MAP2K1", "Phase 1"),
    ("BRD-K00000005-001-01-1", "syn-mek-inhibitor-3", "MEK inhibitor", "NA", "Phase 2"),
    ("BRD-K00000006-001-01-1", "syn-unannotated-1", "NA", "NA", "Preclinical"),
    ("BRD-K00000007-001-01-1", "syn-egfr-inhibitor-1", "EGFR inhibitor", "EGFR", "Launched"),
    ("BRD-K00000008-001-01-1", "syn-src-inhibitor-1", "SRC inhibitor", "MAP2K1, SRC", "Phase 1"),
    ("BRD-K00000009-001-01-1", "syn-dual-inhibitor-1", "MEK inhibitor, RAF inhibitor", "BRAF, MAP2K1", "Phase 1"),
    ("BRD-K00000010-001-01-1", "syn-unknown-moa-1", "NA", "BRAF", "Preclinical"),
    ("BRD-K00000011-001-01-1", "syn-mek-inhibitor-4", "MEK inhibitor", "MAP2K2", "Preclinical"),
)

#: Synthetic fixture cell lines reused from the pathways fixture.
_FIXTURE_CELL_LINES: tuple[tuple[str, str], ...] = (
    ("ACH-000001", "SYN_LUNG_A"),
    ("ACH-000002", "SYN_COLON_A"),
    ("ACH-000003", "SYN_MELANOMA_A"),
    ("ACH-000004", "SYN_THYROID_A"),
    ("ACH-000005", "SYN_LUNG_B"),
    ("ACH-000006", "SYN_PANCREAS_A"),
)

_TREATMENT_DOSES: tuple[str, ...] = ("0.001", "0.01", "0.1")
_SCREEN_ID = "MTS999"
_COMPOUND_PLATE = "SYN_PLATE"

#: Synthetic dose-response rows: (broad_id, depmap_id, auc, ic50, ec50, passed).
#: ``BRD-K00000011-001-01-1`` deliberately has no rows (classified, no data).
_FIXTURE_DOSE_RESPONSE: tuple[tuple[str, str, float | None, float | None, float | None, bool], ...] = (
    ("BRD-K00000001-001-01-1", "ACH-000001", 0.82, 0.021, 0.031, True),
    ("BRD-K00000001-001-01-1", "ACH-000002", 0.91, 0.150, 0.220, True),
    ("BRD-K00000001-001-01-1", "ACH-000003", 0.77, 0.031, 0.045, True),
    ("BRD-K00000001-001-01-1", "ACH-000004", 0.69, 0.011, 0.018, True),
    ("BRD-K00000001-001-01-1", "ACH-000005", 0.93, 0.260, 0.380, True),
    ("BRD-K00000001-001-01-1", "ACH-000006", 0.88, 0.090, 0.140, False),
    ("BRD-K00000002-001-01-1", "ACH-000001", 0.80, 0.018, 0.027, True),
    ("BRD-K00000002-001-01-1", "ACH-000002", 0.90, 0.120, 0.190, True),
    ("BRD-K00000002-001-01-1", "ACH-000003", 0.84, 0.060, 0.090, True),
    ("BRD-K00000002-001-01-1", "ACH-000004", 0.72, 0.015, 0.024, True),
    ("BRD-K00000002-001-01-1", "ACH-000005", 0.95, 0.310, 0.450, True),
    ("BRD-K00000002-001-01-1", "ACH-000006", 0.86, 0.075, 0.120, True),
    ("BRD-K00000003-001-01-1", "ACH-000001", 0.79, 0.020, 0.030, True),
    ("BRD-K00000003-001-01-1", "ACH-000002", 0.94, 0.180, 0.270, True),
    ("BRD-K00000003-001-01-1", "ACH-000003", 0.81, 0.050, 0.075, True),
    ("BRD-K00000003-001-01-1", "ACH-000004", 0.74, 0.014, 0.022, True),
    ("BRD-K00000003-001-01-1", "ACH-000005", 0.92, 0.220, 0.330, True),
    ("BRD-K00000003-001-01-1", "ACH-000006", 0.87, 0.080, 0.125, True),
    ("BRD-K00000004-001-01-1", "ACH-000001", 0.84, 0.033, 0.050, True),
    ("BRD-K00000004-001-01-1", "ACH-000002", 0.92, 0.160, 0.240, True),
    ("BRD-K00000004-001-01-1", "ACH-000003", 0.78, 0.028, 0.042, True),
    ("BRD-K00000004-001-01-1", "ACH-000004", 0.71, 0.013, 0.021, True),
    ("BRD-K00000004-001-01-1", "ACH-000005", None, None, None, False),
    ("BRD-K00000004-001-01-1", "ACH-000006", 0.89, 0.100, 0.155, True),
    ("BRD-K00000005-001-01-1", "ACH-000001", 0.83, 0.025, 0.038, True),
    ("BRD-K00000005-001-01-1", "ACH-000002", 0.93, 0.170, 0.250, True),
    ("BRD-K00000005-001-01-1", "ACH-000003", 0.80, 0.045, 0.068, True),
    ("BRD-K00000005-001-01-1", "ACH-000004", 0.73, 0.016, 0.025, True),
    ("BRD-K00000005-001-01-1", "ACH-000005", 0.94, 0.290, 0.420, True),
    ("BRD-K00000005-001-01-1", "ACH-000006", 0.90, 0.110, 0.170, True),
    ("BRD-K00000006-001-01-1", "ACH-000001", 0.88, 0.070, 0.105, True),
    ("BRD-K00000006-001-01-1", "ACH-000002", 0.96, 0.400, 0.560, True),
    ("BRD-K00000006-001-01-1", "ACH-000003", 0.85, 0.095, 0.140, True),
    ("BRD-K00000006-001-01-1", "ACH-000004", 0.81, 0.055, 0.085, True),
    ("BRD-K00000006-001-01-1", "ACH-000005", 0.97, 0.450, 0.610, True),
    ("BRD-K00000006-001-01-1", "ACH-000006", 0.91, 0.130, 0.200, True),
    ("BRD-K00000007-001-01-1", "ACH-000001", 0.90, 0.100, 0.150, True),
    ("BRD-K00000007-001-01-1", "ACH-000002", 0.95, 0.300, 0.430, True),
    ("BRD-K00000007-001-01-1", "ACH-000003", 0.87, 0.130, 0.190, True),
    ("BRD-K00000007-001-01-1", "ACH-000004", 0.83, 0.070, 0.110, True),
    ("BRD-K00000007-001-01-1", "ACH-000005", 0.96, 0.350, 0.500, True),
    ("BRD-K00000007-001-01-1", "ACH-000006", 0.92, 0.160, 0.240, True),
    ("BRD-K00000008-001-01-1", "ACH-000001", 0.86, 0.060, 0.090, True),
    ("BRD-K00000008-001-01-1", "ACH-000002", 0.94, 0.240, 0.350, True),
    ("BRD-K00000008-001-01-1", "ACH-000003", 0.82, 0.040, 0.060, True),
    ("BRD-K00000008-001-01-1", "ACH-000004", 0.78, 0.030, 0.048, True),
    ("BRD-K00000008-001-01-1", "ACH-000005", 0.95, 0.280, 0.410, True),
    ("BRD-K00000008-001-01-1", "ACH-000006", 0.89, 0.105, 0.160, True),
    ("BRD-K00000009-001-01-1", "ACH-000001", 0.76, 0.017, 0.026, True),
    ("BRD-K00000009-001-01-1", "ACH-000002", 0.90, 0.140, 0.210, True),
    ("BRD-K00000009-001-01-1", "ACH-000003", 0.79, 0.035, 0.052, True),
    ("BRD-K00000009-001-01-1", "ACH-000004", 0.70, 0.010, 0.016, True),
    ("BRD-K00000009-001-01-1", "ACH-000005", 0.91, 0.200, 0.300, True),
    ("BRD-K00000009-001-01-1", "ACH-000006", 0.85, 0.070, 0.110, True),
    ("BRD-K00000010-001-01-1", "ACH-000001", 0.81, 0.023, 0.034, True),
    ("BRD-K00000010-001-01-1", "ACH-000002", 0.93, 0.190, 0.280, True),
    ("BRD-K00000010-001-01-1", "ACH-000003", 0.86, 0.065, 0.098, True),
    ("BRD-K00000010-001-01-1", "ACH-000004", 0.75, 0.019, 0.029, True),
    ("BRD-K00000010-001-01-1", "ACH-000005", 0.94, 0.260, 0.370, True),
    ("BRD-K00000010-001-01-1", "ACH-000006", 0.88, 0.095, 0.145, True),
)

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
_MANIFEST_FILE_KEYS = frozenset({"path", "role", "schema", "bytes", "sha256", "rows", "columns"})


def _treatment_rows() -> list[tuple[str, ...]]:
    rows: list[tuple[str, ...]] = []
    for broad_id, name, moa, target, phase in _FIXTURE_DRUGS:
        for dose in _TREATMENT_DOSES:
            rows.append(
                (
                    f"{broad_id}::{dose}::{_SCREEN_ID}::{_COMPOUND_PLATE}",
                    broad_id,
                    dose,
                    _SCREEN_ID,
                    _COMPOUND_PLATE,
                    name,
                    moa,
                    target,
                    "oncology",
                    "synthetic indication",
                    "C",
                    phase,
                )
            )
    return rows


_CELL_LINE_NAMES = {cell_line: name for cell_line, name in _FIXTURE_CELL_LINES}


def _dose_response_rows() -> list[tuple[str, ...]]:
    annotation = {row[0]: row for row in _FIXTURE_DRUGS}
    rows: list[tuple[str, ...]] = []
    for broad_id, depmap_id, auc, ic50, ec50, passed in _FIXTURE_DOSE_RESPONSE:
        _broad, name, moa, target, phase = annotation[broad_id]
        rows.append(
            (
                broad_id,
                depmap_id,
                _CELL_LINE_NAMES[depmap_id],
                "HTS999",
                "1.000000",
                "2.000000",
                "-0.020000",
                "0.900000",
                "NA" if auc is None else _format_float(auc),
                "NA" if ec50 is None else _format_float(ec50),
                "NA" if ic50 is None else _format_float(ic50),
                name,
                moa,
                target,
                "oncology",
                "synthetic indication",
                "C",
                phase,
                "TRUE" if passed else "FALSE",
                depmap_id,
            )
        )
    return rows


def _csv_bytes(columns: Sequence[str], rows: Iterable[Sequence[str]]) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer, delimiter=",", lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow(row)
    return buffer.getvalue().encode("utf-8")


def _json_bytes(payload: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")


def _write_tables(directory: Path) -> None:
    (directory / TREATMENT_FIXTURE_NAME).write_bytes(
        _csv_bytes(TREATMENT_COLUMNS, _treatment_rows())
    )
    (directory / DOSE_RESPONSE_FIXTURE_NAME).write_bytes(
        _csv_bytes(DOSE_RESPONSE_COLUMNS, _dose_response_rows())
    )


def _build_dataset_from_files(directory: Path) -> DrugDataset:
    treatment = load_treatment_info(directory / TREATMENT_FIXTURE_NAME)
    dose_response = load_dose_response(directory / DOSE_RESPONSE_FIXTURE_NAME)
    return join_treatment_and_dose_response(treatment, dose_response)


def _fixture_readme(counts: Mapping[str, int]) -> str:
    return (
        "# Stage N-1 PRISM-schema synthetic fixture\n"
        "\n"
        "Self-authored deterministic synthetic data, CC0 1.0.  It contains **no**\n"
        "PRISM or DepMap bytes; broad ids, drug names and doses are synthetic.\n"
        "The tables mirror the PRISM secondary-screen treatment-info and\n"
        "dose-response column schemas so the strict real-data loaders and the\n"
        "RAF/MEK classification policy are exercised offline.\n"
        "\n"
        "Semantics: missing values use `NA` and are never zero-filled; a drug with\n"
        "no MOA is `UNADJUDICATED` (targets never classify on their own); a drug\n"
        "with an MOA unrelated to RAF/MEK is `NOT_MODULE`; a classified drug with\n"
        "no dose-response rows is `UNADJUDICATED` with `no_dose_response_data`.\n"
        "\n"
        f"Declared counts: {counts['treatment_rows']} treatment rows over "
        f"{counts['treatment_drugs']} drugs, {counts['dose_response_rows']} dose-response "
        f"rows over {counts['dose_response_drugs']} drugs and "
        f"{counts['dose_response_cell_lines']} cell lines; "
        f"{counts['classified_module_drugs']} classified RAF/MEK drugs "
        f"({counts['adjudicated_module_drugs']} adjudicated, "
        f"{counts['unadjudicated_module_drugs']} unadjudicated); "
        f"{counts['unannotated_drugs']} unannotated drugs, "
        f"{counts['not_module_drugs']} not-module drugs.\n"
        "\n"
        "Regenerate deterministically from the repository root:\n"
        "\n"
        "```bash\n"
        "PYTHONPATH=src python3 -c \"from cytoweave.stage_n_drugs import "
        "write_synthetic_fixture; write_synthetic_fixture(force=True)\"\n"
        "PYTHONPATH=src python3 -m pytest -q tests/test_stage_n_drugs.py\n"
        "```\n"
        "\n"
        "A deliberate regeneration must update the pinned digests in\n"
        "`tests/test_stage_n_drugs.py` in the same change; the loader rejects\n"
        "silent byte drift.\n"
    )


def _member_payload(members: Mapping[str, bytes], counts: Mapping[str, int]) -> list[dict[str, Any]]:
    columns_by_name: dict[str, list[str]] = {
        TREATMENT_FIXTURE_NAME: list(TREATMENT_COLUMNS),
        DOSE_RESPONSE_FIXTURE_NAME: list(DOSE_RESPONSE_COLUMNS),
        "README.md": [],
    }
    rows_by_name: dict[str, int | None] = {
        TREATMENT_FIXTURE_NAME: counts["treatment_rows"],
        DOSE_RESPONSE_FIXTURE_NAME: counts["dose_response_rows"],
        "README.md": None,
    }
    payload: list[dict[str, Any]] = []
    for name, role in _FIXTURE_MEMBERS:
        raw = members[name]
        payload.append(
            {
                "path": name,
                "role": role,
                "schema": _TABLE_SCHEMAS.get(name),
                "bytes": len(raw),
                "sha256": _sha256_bytes(raw),
                "rows": rows_by_name[name],
                "columns": columns_by_name[name],
            }
        )
    return payload


def write_synthetic_fixture(
    destination: str | Path = FIXTURE_DIR, *, force: bool = False
) -> Path:
    """Write the deterministic self-authored CC0 PRISM-schema fixture."""

    target = Path(destination)
    if target.exists():
        if not target.is_dir():
            _wrong("E-SCHEMA-001", "fixture/destination", "a directory", str(target))
        if any(target.iterdir()) and not force:
            _wrong(
                "E-SCHEMA-001",
                "fixture/destination",
                "an empty directory or force=True",
                "existing members",
                remedy="Regenerating overwrites pinned fixture bytes; opt in explicitly.",
            )
    target.mkdir(parents=True, exist_ok=True)
    _write_tables(target)
    dataset = _build_dataset_from_files(target)
    counts = dataset.counts
    members: dict[str, bytes] = {
        TREATMENT_FIXTURE_NAME: (target / TREATMENT_FIXTURE_NAME).read_bytes(),
        DOSE_RESPONSE_FIXTURE_NAME: (target / DOSE_RESPONSE_FIXTURE_NAME).read_bytes(),
        "README.md": _fixture_readme(counts).encode("utf-8"),
    }
    (target / "README.md").write_bytes(members["README.md"])
    manifest = {
        "schema": FIXTURE_SCHEMA,
        "fixture_id": FIXTURE_ID,
        "fixture_version": FIXTURE_VERSION,
        "created_at": CREATED_AT,
        "license": FIXTURE_LICENSE_ID,
        "license_uri": FIXTURE_LICENSE_URI,
        "attribution": FIXTURE_ATTRIBUTION,
        "data_provenance": "self_authored_deterministic_synthetic",
        "network_used": False,
        "real_data": False,
        "semantics": {
            "missing_token": "NA",
            "zero_fill": False,
            "classification_policy": "moa_required_targets_audited",
            "unannotated_status": UNADJUDICATED,
        },
        "counts": counts,
        "files": _member_payload(members, counts),
        "content_digest": dataset.content_digest,
    }
    (target / FIXTURE_MANIFEST_NAME).write_bytes(_json_bytes(manifest))
    return target / FIXTURE_MANIFEST_NAME


def _safe_member_name(path: Any, path_ref: str) -> str:
    if not isinstance(path, str) or not path:
        _wrong("E-SCHEMA-001", path_ref, "a non-empty member path", path)
    if path in {".", ".."} or "/" in path or "\\" in path or path.startswith("."):
        _wrong("E-SCHEMA-001", path_ref, "a flat relative member name", path)
    return path


def _read_json_bytes(raw: bytes, name: str) -> Any:
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        _wrong("E-SCHEMA-001", name, "valid UTF-8 JSON", "invalid JSON")
        raise AssertionError("unreachable")


def _read_member_tsv(raw: bytes, name: str) -> tuple[list[str], list[tuple[int, list[str]]]]:
    return _read_csv_text(raw, name)


def _verify_member_shape(member: Mapping[str, Any], raw: bytes) -> None:
    name = member["path"]
    if name == "README.md":
        if member["rows"] is not None:
            _wrong("E-SCHEMA-001", f"manifest/files/{name}/rows", None, member["rows"])
        return
    header, rows = _read_member_tsv(raw, name)
    if member["rows"] != len(rows):
        _wrong("E-REF-001", f"manifest/files/{name}/rows", len(rows), member["rows"])
    if list(member["columns"]) != header:
        _wrong("E-REF-001", f"manifest/files/{name}/columns", header, list(member["columns"]))


def _load_verified_members(
    directory: str | Path,
) -> tuple[dict[str, bytes], Mapping[str, Any]]:
    root = Path(directory)
    if not root.is_dir():
        _wrong("E-REF-001", "fixture/directory", "an existing fixture directory", str(root))
    manifest_path = root / FIXTURE_MANIFEST_NAME
    if not manifest_path.is_file():
        _wrong("E-REF-001", "fixture/manifest", "the fixture manifest", FIXTURE_MANIFEST_NAME)
    manifest = _read_json_bytes(manifest_path.read_bytes(), FIXTURE_MANIFEST_NAME)
    if not isinstance(manifest, Mapping):
        _wrong("E-SCHEMA-001", FIXTURE_MANIFEST_NAME, "a JSON object", type(manifest).__name__)
    extra = sorted(set(manifest) - _FIXTURE_MANIFEST_KEYS)
    missing = sorted(_FIXTURE_MANIFEST_KEYS - set(manifest))
    if extra or missing:
        _wrong(
            "E-SCHEMA-001",
            FIXTURE_MANIFEST_NAME,
            f"exactly the declared keys {sorted(_FIXTURE_MANIFEST_KEYS)}",
            {"extra": extra, "missing": missing},
        )
    if manifest["schema"] != FIXTURE_SCHEMA:
        _wrong("E-SCHEMA-001", "manifest/schema", FIXTURE_SCHEMA, manifest["schema"])
    if manifest["fixture_id"] != FIXTURE_ID:
        _wrong("E-SCHEMA-001", "manifest/fixture_id", FIXTURE_ID, manifest["fixture_id"])
    if manifest["fixture_version"] != FIXTURE_VERSION:
        _wrong("E-SCHEMA-001", "manifest/fixture_version", FIXTURE_VERSION, manifest["fixture_version"])
    if not isinstance(manifest["created_at"], str) or not _DATE.fullmatch(manifest["created_at"]):
        _wrong("E-SCHEMA-001", "manifest/created_at", "an ISO-8601 date", manifest["created_at"])
    if manifest["license"] != FIXTURE_LICENSE_ID:
        _wrong("E-SCHEMA-001", "manifest/license", FIXTURE_LICENSE_ID, manifest["license"])
    if manifest["license_uri"] != FIXTURE_LICENSE_URI:
        _wrong("E-SCHEMA-001", "manifest/license_uri", FIXTURE_LICENSE_URI, manifest["license_uri"])
    if manifest["data_provenance"] != "self_authored_deterministic_synthetic":
        _wrong(
            "E-SCHEMA-001",
            "manifest/data_provenance",
            "self_authored_deterministic_synthetic",
            manifest["data_provenance"],
        )
    if manifest["network_used"] is not False:
        _wrong("E-SCHEMA-001", "manifest/network_used", False, manifest["network_used"])
    if manifest["real_data"] is not False:
        _wrong(
            "E-SCHEMA-001",
            "manifest/real_data",
            False,
            manifest["real_data"],
            remedy="The committed N-1 fixture is synthetic; real PRISM data stays local-only.",
        )
    semantics = manifest["semantics"]
    if not isinstance(semantics, Mapping):
        _wrong("E-SCHEMA-001", "manifest/semantics", "a JSON object", type(semantics).__name__)
    expected_semantics = {
        "missing_token": "NA",
        "zero_fill": False,
        "classification_policy": "moa_required_targets_audited",
        "unannotated_status": UNADJUDICATED,
    }
    if dict(semantics) != expected_semantics:
        _wrong("E-SCHEMA-001", "manifest/semantics", expected_semantics, dict(semantics))
    files = manifest["files"]
    if not isinstance(files, list) or not files:
        _wrong("E-SCHEMA-001", "manifest/files", "a non-empty array", files)
    declared: list[str] = []
    for index, entry in enumerate(files):
        if not isinstance(entry, Mapping):
            _wrong("E-SCHEMA-001", f"manifest/files[{index}]", "a JSON object", type(entry).__name__)
        entry_extra = sorted(set(entry) - _MANIFEST_FILE_KEYS)
        entry_missing = sorted(_MANIFEST_FILE_KEYS - set(entry))
        if entry_extra or entry_missing:
            _wrong(
                "E-SCHEMA-001",
                f"manifest/files[{index}]",
                f"exactly the declared keys {sorted(_MANIFEST_FILE_KEYS)}",
                {"extra": entry_extra, "missing": entry_missing},
            )
        name = _safe_member_name(entry["path"], f"manifest/files[{index}]/path")
        if name in declared:
            _wrong("E-SCHEMA-001", f"manifest/files[{index}]/path", "a unique member path", name)
        declared.append(name)
        expected_role = dict(_FIXTURE_MEMBERS)[name]
        if entry["role"] != expected_role:
            _wrong("E-SCHEMA-001", f"manifest/files[{index}]/role", expected_role, entry["role"])
        expected_schema = _TABLE_SCHEMAS.get(name)
        if entry["schema"] != expected_schema:
            _wrong(
                "E-SCHEMA-001",
                f"manifest/files[{index}]/schema",
                expected_schema,
                entry["schema"],
            )
        _integer(entry["bytes"], f"manifest/files[{index}]/bytes")
        _sha256(entry["sha256"], f"manifest/files[{index}]/sha256")
    if tuple(declared) != tuple(name for name, _role in _FIXTURE_MEMBERS):
        _wrong(
            "E-SCHEMA-001",
            "manifest/files",
            [name for name, _role in _FIXTURE_MEMBERS],
            declared,
        )
    members: dict[str, bytes] = {}
    for entry in files:
        name = entry["path"]
        path = root / name
        if not path.is_file():
            _wrong("E-REF-001", f"fixture/{name}", "an existing member file", name)
        raw = path.read_bytes()
        if len(raw) != entry["bytes"]:
            _wrong("E-REF-001", f"manifest/files/{name}/bytes", len(raw), entry["bytes"])
        digest = _sha256_bytes(raw)
        if digest != entry["sha256"]:
            _wrong(
                "E-REF-001",
                f"manifest/files/{name}/sha256",
                digest,
                entry["sha256"],
                remedy="Fixture bytes are pinned; silent drift is rejected.",
            )
        _verify_member_shape(entry, raw)
        members[name] = raw
    _sha256(manifest["content_digest"], "manifest/content_digest")
    return members, manifest


def _parse_treatment_bytes(raw: bytes) -> TreatmentInfoTable:
    path = "<fixture>"
    header, rows = _read_member_tsv(raw, TREATMENT_FIXTURE_NAME)
    _exact_header(header, TREATMENT_COLUMNS, TREATMENT_FIXTURE_NAME)
    _row_width(rows, len(TREATMENT_COLUMNS), TREATMENT_FIXTURE_NAME)
    # Reuse the exact real loader semantics by writing nothing: parse in place.
    annotation_fields: dict[str, tuple[Any, ...]] = {}
    column_names: set[str] = set()
    dose_counts: dict[str, int] = {}
    for offset, row in rows:
        fields = _annotation_fields_from_treatment(row)
        broad_id, column_name = fields[0], fields[1]
        if column_name in column_names:
            _wrong(
                "E-MAP-001",
                f"treatment_info/row[{offset}]/column_name",
                "a unique column_name",
                column_name,
            )
        column_names.add(column_name)
        stable_fields = (fields[0], *fields[5:])
        previous = annotation_fields.get(broad_id)
        if previous is not None and previous != stable_fields:
            _wrong(
                "E-MAP-001",
                f"treatment_info/row[{offset}]",
                "one consistent annotation per broad_id",
                {"broad_id": broad_id, "previous": previous, "current": stable_fields},
            )
        annotation_fields[broad_id] = stable_fields
        dose_counts[broad_id] = dose_counts.get(broad_id, 0) + 1
    annotations = tuple(
        DrugAnnotation(
            broad_id=fields[0],
            name=fields[1],
            moa=fields[2],
            target=fields[3],
            disease_area=fields[4],
            indication=fields[5],
            phase=fields[7],
        )
        for _broad_id, fields in sorted(annotation_fields.items())
    )
    return TreatmentInfoTable(
        schema=TREATMENT_SCHEMA,
        annotations=annotations,
        dose_counts=MappingProxyType(dose_counts),
        row_count=len(rows),
    )


def _parse_dose_response_bytes(raw: bytes) -> DoseResponseTable:
    header, rows = _read_member_tsv(raw, DOSE_RESPONSE_FIXTURE_NAME)
    _exact_header(header, DOSE_RESPONSE_COLUMNS, DOSE_RESPONSE_FIXTURE_NAME)
    _row_width(rows, len(DOSE_RESPONSE_COLUMNS), DOSE_RESPONSE_FIXTURE_NAME)
    records: list[DoseResponseRecord] = []
    excluded_counts: dict[tuple[str, str, str], int] = {}
    seen: set[tuple[str, str, str]] = set()
    for offset, row in rows:
        (
            broad_id,
            depmap_id,
            ccle_name,
            screen_id,
            upper_limit,
            lower_limit,
            slope,
            r2,
            auc,
            ec50,
            ic50,
            name,
            moa,
            target,
            disease,
            indication,
            _smiles,
            phase,
            passed,
            row_name,
        ) = row
        if depmap_id in _MISSING_TOKENS or depmap_id == "":
            _text(broad_id, f"dose_response/row[{offset}]/broad_id", pattern=_BROAD_ID)
            exclusion_key = (broad_id, depmap_id or "NA", "missing_depmap_id")
            if exclusion_key in excluded_counts:
                excluded_counts[exclusion_key] += 1
            else:
                excluded_counts[exclusion_key] = 1
            continue
        key = (broad_id, depmap_id, screen_id)
        if key in seen:
            _wrong(
                "E-MAP-001",
                f"dose_response/row[{offset}]",
                "a unique (broad_id, depmap_id, screen_id) row",
                key,
            )
        seen.add(key)
        if passed not in _PASSED_TOKENS:
            _wrong(
                "E-SCHEMA-001",
                f"dose_response/row[{offset}]/passed_str_profiling",
                sorted(_PASSED_TOKENS),
                passed,
            )
        records.append(
            DoseResponseRecord(
                broad_id=broad_id,
                depmap_id=depmap_id,
                ccle_name=ccle_name,
                screen_id=screen_id,
                upper_limit=_float_token(upper_limit, f"dose_response/row[{offset}]/upper_limit"),
                lower_limit=_float_token(lower_limit, f"dose_response/row[{offset}]/lower_limit"),
                slope=_float_token(slope, f"dose_response/row[{offset}]/slope"),
                r2=_float_token(r2, f"dose_response/row[{offset}]/r2"),
                auc=_float_token(auc, f"dose_response/row[{offset}]/auc"),
                ec50=_float_token(ec50, f"dose_response/row[{offset}]/ec50"),
                ic50=_float_token(ic50, f"dose_response/row[{offset}]/ic50"),
                name=name,
                moa=_optional_text(moa, f"dose_response/row[{offset}]/moa"),
                target=_optional_text(target, f"dose_response/row[{offset}]/target"),
                disease_area=_optional_text(disease, f"dose_response/row[{offset}]/disease.area"),
                indication=_optional_text(indication, f"dose_response/row[{offset}]/indication"),
                phase=_optional_text(phase, f"dose_response/row[{offset}]/phase"),
                passed_str_profiling=passed == "TRUE",
                row_name=row_name,
            )
        )
    return DoseResponseTable(
        schema=DOSE_RESPONSE_SCHEMA,
        records=tuple(
            sorted(
                records,
                key=lambda record: (record.broad_id, record.depmap_id, record.screen_id),
            )
        ),
        excluded_rows=tuple(
            DoseResponseExclusion(
                broad_id=broad_id,
                depmap_id_raw=depmap_id_raw,
                reason=reason,
                count=count,
            )
            for (broad_id, depmap_id_raw, reason), count in sorted(excluded_counts.items())
        ),
    )


def load_drug_fixture(
    directory: str | Path = FIXTURE_DIR,
    *,
    expected_digest: str | None = None,
) -> DrugDataset:
    """Load the committed synthetic PRISM-schema fixture after byte verification."""

    members, manifest = _load_verified_members(directory)
    treatment = _parse_treatment_bytes(members[TREATMENT_FIXTURE_NAME])
    dose_response = _parse_dose_response_bytes(members[DOSE_RESPONSE_FIXTURE_NAME])
    dataset = join_treatment_and_dose_response(treatment, dose_response)
    manifest_digest = _sha256_path(Path(directory) / FIXTURE_MANIFEST_NAME)
    dataset = DrugDataset(
        schema=dataset.schema,
        treatment=dataset.treatment,
        dose_response=dataset.dose_response,
        classifications=dataset.classifications,
        module_drugs=dataset.module_drugs,
        unannotated_dose_broad_ids=dataset.unannotated_dose_broad_ids,
        fixture_manifest_digest=manifest_digest,
        content_digest=dataset.content_digest,
    )
    if dict(manifest["counts"]) != dataset.counts:
        _wrong(
            "E-REF-001",
            "manifest/counts",
            dataset.counts,
            dict(manifest["counts"]),
            remedy="Manifest counts must match the parsed fixture exactly.",
        )
    if dataset.content_digest != manifest["content_digest"]:
        _wrong(
            "E-REF-001",
            "manifest/content_digest",
            dataset.content_digest,
            manifest["content_digest"],
        )
    if expected_digest is not None:
        _sha256(expected_digest, "load/expected_digest")
        if expected_digest != dataset.content_digest:
            _wrong("E-REF-001", "load/expected_digest", dataset.content_digest, expected_digest)
    return dataset


__all__ = [
    "ADJUDICATED",
    "ADJUDICATION_STATUSES",
    "CLASSIFICATION_STATUSES",
    "CLASSIFIED",
    "CREATED_AT",
    "DOSE_RESPONSE_COLUMNS",
    "DOSE_RESPONSE_FILENAME",
    "DRUG_DATASET_SCHEMA",
    "DRUG_MAPPING_SCOPE",
    "DoseResponseExclusion",
    "DoseResponseRecord",
    "DoseResponseSummary",
    "DoseResponseTable",
    "DrugAnnotation",
    "DrugClassification",
    "DrugDataset",
    "DrugMappingScope",
    "FIXTURE_ATTRIBUTION",
    "FIXTURE_DIR",
    "FIXTURE_ID",
    "FIXTURE_LICENSE_ID",
    "FIXTURE_LICENSE_URI",
    "FIXTURE_MANIFEST_NAME",
    "FIXTURE_ROOT",
    "FIXTURE_SCHEMA",
    "FIXTURE_VERSION",
    "FORBIDDEN_CLAIMS",
    "MEK_INHIBITOR",
    "MODULE_CLASSES",
    "MODULE_DRUG_TABLE_SCHEMA",
    "EXCLUSION_REASONS",
    "MODULE_TARGET_GENES",
    "ModuleDrug",
    "ModuleDrugTable",
    "NOT_MODULE",
    "RAF_INHIBITOR",
    "REASONS",
    "REPO_ROOT",
    "TARGET_GENE_CLASSES",
    "TREATMENT_COLUMNS",
    "TREATMENT_FILENAME",
    "TreatmentInfoTable",
    "UNADJUDICATED",
    "classify_annotation",
    "join_treatment_and_dose_response",
    "load_dose_response",
    "load_drug_fixture",
    "load_prism_directory",
    "load_prism_pair",
    "load_treatment_info",
    "normalize_moa_tokens",
    "parse_target_text",
    "write_synthetic_fixture",
]
