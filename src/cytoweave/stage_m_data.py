"""Stage M-2 cell-line multi-omics ingestion, alignment, views and splits.

Design authority: ``docs/design/stage-m-cell-state-multiomics.md`` §2 (data
resources and license), §3 (pre-registered literature claims and validation
sets), §4 (cell-state model data views, leakage rules and baselines) and §6
(admission/readiness boundaries).  Fixture and redistribution rules follow
``docs/data-sources.md``; the real DepMap/PRISM bytes are **local-only** and are
never redistributed.

This module is a **data layer**, not a model layer.  It:

* reads one strict, byte-pinned synthetic fixture
  (``tests/fixtures/stage_m_data``) that is entirely self-authored, deterministic
  and CC0 1.0: no DepMap, CCLE or PRISM byte is included, and nothing is
  downloaded;
* verifies the fixture manifest member set, per-member byte counts and SHA-256
  digests before parsing any table, and rejects an undeclared, non-flat or
  tampered member;
* parses the five declared tables (``cell_lines.tsv``, ``rna.tsv``,
  ``mutations.tsv``, ``cn.tsv``, ``drug_response.tsv``) and the pre-registered
  ``claims.json``, enforcing exact headers, unique primary keys, identifier
  patterns, finite numeric values and one declared response unit/direction;
* aligns cell lines across the RNA matrix, mutation, copy-number and
  drug-response views by ``model_id`` and reports coverage/missingness; unknown
  cell lines are rejected instead of silently dropped;
* preserves missingness: ``NA`` is parsed to ``None``/``NaN`` and never
  zero-filled or imputed here.  Mutation absence is an explicit declared
  semantics (``not_called_mutated``), not a missing-value fill;
* builds the design §4 feature views: ``rna`` (top-variable genes selected
  **within the caller-declared training cell lines only**), ``mutation`` (the
  pre-registered hotspot binary matrix), ``cn`` (pre-registered gene-level
  copy-number focus set), ``combined`` (RNA + mutation + CN) and
  ``tissue_baseline`` (tissue one-hot confounder baseline).  No model is fitted;
  standardization/imputation belongs to the model layer and must be fitted on
  the training fold only;
* produces a deterministic train/holdout (or grouped K-fold) split by cell
  line, stratified by tissue where possible, so **all drugs of one cell line
  stay on one side** and no random row split can leak;
* reports coverage/missingness and a deterministic content digest.

Optional local real-data path: a caller-supplied directory **outside the
repository** plus a ``source_lock.json`` declaring each member's bytes and
SHA-256, a fixed license with attribution, and explicit ``license_acknowledged``
and ``expected_digest`` bindings.  The loader refuses repository paths, missing
acknowledgements, digest drift, RPPA/protein members and any lock that declares
network use or RPPA inclusion.  It never opens a network connection.

Fixed public API:

``load_dataset`` / ``build_views`` / ``group_splits`` / ``coverage_report`` /
``digest`` plus the frozen dataclasses they return, the pre-registered
``HOTSPOT_REGISTRY`` / ``CN_FOCUS_GENES`` tables and
``write_synthetic_fixture`` for deterministic fixture regeneration.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
from types import MappingProxyType
import re
from typing import Any

import numpy as np

from .errors import contract_fail
from .specs import stable_digest


# ---------------------------------------------------------------------------
# Schema identity, fixture identity and fixed vocabulary

#: Strict dataset schema tag.
DATASET_SCHEMA = "cytoweave.stage_m.dataset/v1"

#: Strict synthetic-fixture manifest schema tag.
FIXTURE_SCHEMA = "cytoweave.stage_m.synthetic_fixture/v1"

#: Strict pre-registered-claims document schema tag.
CLAIMS_SCHEMA = "cytoweave.stage_m.preregistered_claims/v1"

#: Strict local real-data lock schema tag.
LOCAL_LOCK_SCHEMA = "cytoweave.stage_m.local_source_lock/v1"

#: Built feature views schema tag.
VIEWS_SCHEMA = "cytoweave.stage_m.feature_views/v1"

#: Group split plan schema tag.
SPLIT_SCHEMA = "cytoweave.stage_m.group_splits/v1"

#: Coverage report schema tag.
COVERAGE_SCHEMA = "cytoweave.stage_m.coverage_report/v1"

#: Per-table schema tags, also recorded in the fixture manifest.
TABLE_SCHEMAS: Mapping[str, str] = MappingProxyType(
    {
        "cell_lines.tsv": "cytoweave.stage_m.cell_lines/v1",
        "rna.tsv": "cytoweave.stage_m.rna_expression/v1",
        "mutations.tsv": "cytoweave.stage_m.mutations/v1",
        "cn.tsv": "cytoweave.stage_m.copy_number/v1",
        "drug_response.tsv": "cytoweave.stage_m.drug_response/v1",
        "claims.json": CLAIMS_SCHEMA,
    }
)

#: Synthetic fixture identity and version.
FIXTURE_ID = "stage_m_synthetic"
FIXTURE_VERSION = "1.0.0"
CREATED_AT = "2026-12-11"
FIXTURE_LICENSE_ID = "CC0-1.0"
FIXTURE_LICENSE_URI = "https://creativecommons.org/publicdomain/zero/1.0/"
FIXTURE_ATTRIBUTION = (
    "Self-authored deterministic synthetic Stage M-2 cell-line multi-omics "
    "fixture. No DepMap, CCLE or PRISM data bytes are included or "
    "redistributed; gene symbols and drug names are public nomenclature only."
)

#: Deterministic seed of the committed synthetic fixture.
SYNTHETIC_SEED = 20261211

#: Declared response semantics (PRISM-style relative viability, not absolute
#: IC50; the module never recomputes an absolute potency).
RESPONSE_UNIT = "log2_relative_viability_lfc"
RESPONSE_UNITS = frozenset({RESPONSE_UNIT})
RESPONSE_DIRECTION = "lower_is_more_sensitive"
RESPONSE_DIRECTIONS = frozenset(
    {RESPONSE_DIRECTION, "higher_is_more_sensitive"}
)
RESPONSE_SCALE = "relative_viability"

#: Mutation-absence semantics: a cell line with no row for a hotspot gene was
#: not called mutated.  This is a declared structural zero, never a missing
#: value.fill.
MUTATION_ABSENCE_SEMANTICS = "not_called_mutated"
CN_UNIT = "gene_level_copy_number_call"

#: Declared missing-value policy, repeated in every view/report payload.
MISSING_POLICY: tuple[tuple[str, str], ...] = (
    ("representation", "NaN"),
    ("missing_token", "NA"),
    ("zero_fill", "forbidden"),
    ("imputation", "outside_this_module_train_fold_only"),
    ("rna_missing", "not_reported_for_cell_line"),
    ("cn_missing", "not_reported_for_cell_line"),
    ("drug_response_missing", "retained_as_missing_not_a_training_label"),
    ("mutation_absence", MUTATION_ABSENCE_SEMANTICS),
)

#: Declared table headers; a fixture/local table must match exactly.
CELL_LINE_COLUMNS: tuple[str, ...] = ("model_id", "name", "tissue", "lineage", "ACH")
MUTATION_COLUMNS: tuple[str, ...] = ("cell_line", "gene", "variant", "hotspot")
CN_COLUMNS: tuple[str, ...] = ("cell_line", "gene", "copy_number")
DRUG_COLUMNS: tuple[str, ...] = ("cell_line", "drug", "response_value", "unit")
RNA_INDEX_COLUMN = "gene"

#: Pre-registered hotspot registry of design §3/§4.  The mutation view is fixed
#: by this table, not selected from the data, so it is stable across folds.
HOTSPOT_REGISTRY: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "BRAF": ("V600E",),
        "EGFR": ("L858R", "T790M"),
        "KRAS": ("G12C", "G12D", "G12V"),
        "NRAS": ("Q61K", "Q61R"),
        "ERBB2": ("S310F",),
        "MAP2K1": ("K57N",),
        "PIK3CA": ("H1047R", "E545K"),
        "PTEN": ("R130Q",),
        "TP53": ("R175H",),
    }
)
HOTSPOT_GENES: tuple[str, ...] = tuple(HOTSPOT_REGISTRY)

#: Pre-registered gene-level copy-number focus set (oncogenes/tumour
#: suppressors of design §3/§4).  The CN view keeps registry order.
CN_FOCUS_GENES: tuple[str, ...] = (
    "ERBB2",
    "EGFR",
    "MET",
    "MYC",
    "CCND1",
    "CDKN2A",
    "PTEN",
    "RB1",
    "MDM2",
    "FGFR1",
    "ESR1",
    "AR",
    "PIK3CA",
    "KRAS",
    "BRAF",
    "APC",
    "BRCA1",
    "BRCA2",
    "JAK2",
    "KIT",
)

#: View names and the default RNA-selection parameters.
VIEW_NAMES: tuple[str, ...] = (
    "rna",
    "mutation",
    "cn",
    "combined",
    "tissue_baseline",
)
DEFAULT_N_TOP_GENES = 10
DEFAULT_MIN_OBSERVED_FRACTION = 0.5
DEFAULT_HOLDOUT_FRACTION = 0.2
DEFAULT_N_FOLDS = 5

#: Claim vocabulary of design §3.
ALTERATION_KINDS = frozenset(
    {"hotspot_mutation", "activating_mutation", "amplification", "fusion", "lineage"}
)
CLAIM_DIRECTIONS = frozenset({"sensitive", "resistant", "non_specific"})
CLAIM_VIEWS = frozenset({"mutation", "cn", "tissue_baseline"})
CLAIM_ROLES = frozenset(
    {
        "primary_positive",
        "conditional_positive",
        "negative_resistance",
        "confounder",
        "negative_control",
    }
)
CLAIM_EVIDENCE_STATUSES = frozenset(
    {"cited", "unverified_requires_m1_review", "pre_registered_negative_control"}
)

#: Fixture member declarations (name, role).  Order is the manifest order.
_FIXTURE_MEMBERS: tuple[tuple[str, str], ...] = (
    ("cell_lines.tsv", "cell_line_manifest"),
    ("rna.tsv", "rna_expression_matrix"),
    ("mutations.tsv", "mutation_table"),
    ("cn.tsv", "copy_number_table"),
    ("drug_response.tsv", "drug_response_table"),
    ("claims.json", "preregistered_claims"),
    ("README.md", "documentation"),
)
_REQUIRED_DATA_MEMBERS: tuple[str, ...] = tuple(
    name for name, role in _FIXTURE_MEMBERS if name != "README.md"
)
_MANIFEST_NAME = "manifest.json"
_LOCK_NAME = "source_lock.json"

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_ROOT = REPO_ROOT / "tests" / "fixtures" / "stage_m_data"


# ---------------------------------------------------------------------------
# Identifier patterns and strict-schema helpers

_MODEL_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{1,63}$")
_ACH_ID = re.compile(r"^ACH-[A-Za-z0-9-]{2,32}$")
_CELL_LINE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:+-]{0,63}$")
_LABEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 .,+/_-]{0,63}$")
_GENE = re.compile(r"^[A-Z][A-Z0-9-]{0,15}$")
_VARIANT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9*_.:+-]{0,63}$")
_DRUG = re.compile(r"^[a-z][a-z0-9_.:-]{1,63}$")
_CLAIM_ID = re.compile(r"^M-C[0-9]{2}$")
_PMID = re.compile(r"^[1-9][0-9]{6,8}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_DATE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
_FLOAT_TEXT = re.compile(r"^-?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][-+]?[0-9]+)?$")

_MISSING_TOKENS = frozenset({"NA"})

_FAIL = partial(contract_fail, stage="schema", object_ref=("stage_m_data",))


def _json_pointer(path: str) -> str:
    """Normalise a human path into a valid diagnostic JSON Pointer."""

    text = str(path).replace("~", "~0")
    if not text:
        return "/"
    return text if text.startswith("/") else "/" + text


def _wrong(code: str, path: str, expected: Any, actual: Any, *, remedy: str = "") -> None:
    _FAIL(code, _json_pointer(path), expected, actual, remedy=remedy)


def _mapping(value: Any, path: str, keys: frozenset[str]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _wrong("E-SCHEMA-001", path, "a JSON object", type(value).__name__)
    extra = sorted(set(value) - keys)
    missing = sorted(keys - set(value))
    if extra:
        _wrong(
            "E-SCHEMA-001", path, f"only declared keys {sorted(keys)}", extra,
            remedy="Unknown fields are rejected instead of silently ignored.",
        )
    if missing:
        _wrong("E-SCHEMA-001", path, f"all declared keys {sorted(keys)}", missing)
    return value


def _sequence(value: Any, path: str, *, minimum: int = 0) -> Sequence[Any]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        _wrong("E-SCHEMA-001", path, "a JSON array", type(value).__name__)
    if len(value) < minimum:
        _wrong("E-SCHEMA-001", path, f"an array of at least {minimum} items", len(value))
    return value


def _text(value: Any, path: str, *, pattern: re.Pattern[str] | None = None,
          expected: str = "a non-empty string") -> str:
    if not isinstance(value, str) or not value:
        _wrong("E-SCHEMA-001", path, expected, value)
    if pattern is not None and not pattern.fullmatch(value):
        _wrong("E-SCHEMA-001", path, expected, value)
    return value


def _text_or_none(value: Any, path: str, *, pattern: re.Pattern[str] | None = None,
                  expected: str = "a string or null") -> str | None:
    if value is None:
        return None
    return _text(value, path, pattern=pattern, expected=expected)


def _sha256(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        _wrong(
            "E-SCHEMA-001", path, "a lowercase hexadecimal SHA-256 digest", value,
            remedy="Digests bind exact bytes; empty or symbolic digests are rejected.",
        )
    return value


def _integer(value: Any, path: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _wrong("E-SCHEMA-001", path, "an integer", value)
    if value < minimum:
        _wrong("E-SCHEMA-001", path, f"an integer >= {minimum}", value)
    return value


def _boolean(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        _wrong("E-SCHEMA-001", path, "a JSON boolean", type(value).__name__)
    return value


def _number(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _wrong("E-SCHEMA-001", path, "a real number", value)
    number = float(value)
    if not math.isfinite(number):
        _wrong("E-SCHEMA-001", path, "a finite real number", value)
    return number


def _none_or_number(value: Any, path: str) -> float | None:
    if value is None:
        return None
    return _number(value, path)


def _float_token(token: str, path: str) -> float | None:
    if token in _MISSING_TOKENS:
        return None
    if not _FLOAT_TEXT.fullmatch(token):
        _wrong(
            "E-NUM-001", path, "a finite decimal number or the missing token NA",
            token, remedy="Missing values stay NA; they are never zero-filled.",
        )
    value = float(token)
    if not math.isfinite(value):
        _wrong("E-NUM-001", path, "a finite decimal number", token)
    return value


def _bool_token(token: str, path: str) -> bool:
    if token == "true":
        return True
    if token == "false":
        return False
    _wrong("E-SCHEMA-001", path, "'true' or 'false'", token)


def _json_float(value: float | None) -> float | None:
    if value is None:
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    if number == 0.0:
        return 0.0
    return number


def _float_matrix_payload(values: np.ndarray) -> list[list[float | None]]:
    return [[_json_float(item) for item in row] for row in values.tolist()]


def _format_float(value: float) -> str:
    if not math.isfinite(value):
        raise ValueError("cannot format a non-finite fixture value")
    if value == 0.0:
        value = 0.0
    return f"{value:.6f}"


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sha256_path(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _tsv_bytes(columns: Sequence[str], rows: Iterable[Sequence[str]]) -> bytes:
    lines = ["\t".join(columns)]
    for row in rows:
        lines.append("\t".join(row))
    return ("\n".join(lines) + "\n").encode("utf-8")


def _json_bytes(payload: Any) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode(
        "utf-8"
    )


# ---------------------------------------------------------------------------
# Frozen records


@dataclass(frozen=True)
class CellLineProfile:
    """One reviewed cell line: stable model id, name, tissue, lineage and ACH."""

    model_id: str
    name: str
    tissue: str
    lineage: str
    ach: str

    def __post_init__(self) -> None:
        _text(self.model_id, "cell_line/model_id", pattern=_MODEL_ID,
              expected="a model identifier matching [A-Za-z0-9][A-Za-z0-9_.:-]{1,63}")
        _text(self.name, "cell_line/name", pattern=_CELL_LINE_NAME,
              expected="a cell-line name")
        _text(self.tissue, "cell_line/tissue", pattern=_LABEL, expected="a tissue label")
        _text(self.lineage, "cell_line/lineage", pattern=_LABEL, expected="a lineage label")
        _text(self.ach, "cell_line/ACH", pattern=_ACH_ID,
              expected="an ACH identifier matching ACH-[A-Za-z0-9-]{2,32}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "name": self.name,
            "tissue": self.tissue,
            "lineage": self.lineage,
            "ACH": self.ach,
        }


@dataclass(frozen=True)
class MutationRecord:
    """One mutation call; ``hotspot`` marks the pre-registered driver variants."""

    cell_line: str
    gene: str
    variant: str
    hotspot: bool

    def __post_init__(self) -> None:
        _text(self.cell_line, "mutation/cell_line", pattern=_MODEL_ID,
              expected="a known model identifier")
        _text(self.gene, "mutation/gene", pattern=_GENE, expected="an upper-case gene symbol")
        _text(self.variant, "mutation/variant", pattern=_VARIANT, expected="a variant label")
        _boolean(self.hotspot, "mutation/hotspot")
        _validate_hotspot_flag(self.gene, self.variant, self.hotspot)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cell_line": self.cell_line,
            "gene": self.gene,
            "variant": self.variant,
            "hotspot": self.hotspot,
        }


@dataclass(frozen=True)
class CopyNumberRecord:
    """One gene-level copy-number call; ``None`` means not reported."""

    cell_line: str
    gene: str
    copy_number: float | None

    def __post_init__(self) -> None:
        _text(self.cell_line, "cn/cell_line", pattern=_MODEL_ID,
              expected="a known model identifier")
        _text(self.gene, "cn/gene", pattern=_GENE, expected="an upper-case gene symbol")
        if self.copy_number is not None:
            _number(self.copy_number, "cn/copy_number")

    def to_dict(self) -> dict[str, Any]:
        return {
            "cell_line": self.cell_line,
            "gene": self.gene,
            "copy_number": _json_float(self.copy_number),
        }


@dataclass(frozen=True)
class DrugResponseRecord:
    """One PRISM-style relative-viability response; ``None`` means missing."""

    cell_line: str
    drug: str
    response_value: float | None
    unit: str

    def __post_init__(self) -> None:
        _text(self.cell_line, "drug_response/cell_line", pattern=_MODEL_ID,
              expected="a known model identifier")
        _text(self.drug, "drug_response/drug", pattern=_DRUG, expected="a lower-case drug name")
        if self.response_value is not None:
            _number(self.response_value, "drug_response/response_value")
        if self.unit not in RESPONSE_UNITS:
            _wrong(
                "E-UNIT-001", "drug_response/unit", f"one of {sorted(RESPONSE_UNITS)}",
                self.unit,
                remedy="PRISM-style relative viability only; no absolute IC50 recomputation.",
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "cell_line": self.cell_line,
            "drug": self.drug,
            "response_value": _json_float(self.response_value),
            "unit": self.unit,
        }


@dataclass(frozen=True)
class ClaimRecord:
    """One frozen, pre-registered literature claim of design §3."""

    claim_id: str
    biomarker_gene: str | None
    alteration_kind: str
    alteration_detail: str | None
    drug: str | None
    drug_class: str | None
    expected_direction: str
    data_view: str
    tissue_scope: tuple[str, ...]
    pmid: str | None
    evidence_status: str
    role: str
    mapped: bool
    mapping_note: str

    def __post_init__(self) -> None:
        _text(self.claim_id, "claim/claim_id", pattern=_CLAIM_ID,
              expected="a claim identifier M-CNN")
        _text(self.alteration_kind, "claim/alteration_kind",
              expected="an alteration kind")
        if self.alteration_kind not in ALTERATION_KINDS:
            _wrong("E-CLAIM-001", "claim/alteration_kind", sorted(ALTERATION_KINDS),
                   self.alteration_kind)
        _text(self.data_view, "claim/data_view", expected="a data view")
        if self.data_view not in CLAIM_VIEWS:
            _wrong("E-CLAIM-001", "claim/data_view", sorted(CLAIM_VIEWS), self.data_view)
        _text(self.expected_direction, "claim/expected_direction",
              expected="an expected direction")
        if self.expected_direction not in CLAIM_DIRECTIONS:
            _wrong("E-CLAIM-001", "claim/expected_direction", sorted(CLAIM_DIRECTIONS),
                   self.expected_direction)
        _text(self.role, "claim/role", expected="a claim role")
        if self.role not in CLAIM_ROLES:
            _wrong("E-CLAIM-001", "claim/role", sorted(CLAIM_ROLES), self.role)
        _text(self.evidence_status, "claim/evidence_status",
              expected="an evidence status")
        if self.evidence_status not in CLAIM_EVIDENCE_STATUSES:
            _wrong("E-CLAIM-001", "claim/evidence_status",
                   sorted(CLAIM_EVIDENCE_STATUSES), self.evidence_status)
        if self.alteration_detail is not None:
            _text(self.alteration_detail, "claim/alteration_detail", pattern=_LABEL,
                  expected="an alteration label or null")
        if self.drug_class is not None:
            _text(self.drug_class, "claim/drug_class", pattern=_LABEL,
                  expected="a drug-class label or null")
        if not isinstance(self.mapped, bool):
            _wrong("E-CLAIM-001", "claim/mapped", "a JSON boolean",
                   type(self.mapped).__name__)
        if not isinstance(self.mapping_note, str):
            _wrong("E-CLAIM-001", "claim/mapping_note", "a string",
                   type(self.mapping_note).__name__)
        if not isinstance(self.tissue_scope, (tuple, list)):
            _wrong("E-CLAIM-001", "claim/tissue_scope", "an array of tissue labels",
                   type(self.tissue_scope).__name__)
        if not self.tissue_scope:
            _wrong("E-CLAIM-001", "claim/tissue_scope", "a non-empty tissue scope", ())
        for index, scope in enumerate(self.tissue_scope):
            if scope != "*":
                _text(scope, f"claim/tissue_scope[{index}]", pattern=_LABEL,
                      expected="a tissue label or '*'")
        if self.evidence_status == "cited":
            if self.pmid is None or not isinstance(self.pmid, str) or not _PMID.fullmatch(
                self.pmid
            ):
                _wrong(
                    "E-CLAIM-001", "claim/pmid", "a verified numeric PMID for a cited claim",
                    self.pmid, remedy="Unverified claims stay unverified with a null PMID.",
                )
        elif self.pmid is not None:
            _wrong(
                "E-CLAIM-001", "claim/pmid", "null while the claim is not verified by M-1",
                self.pmid,
                remedy="Do not attach a citation that has not been checked.",
            )
        if self.role in {"confounder", "negative_control"}:
            if self.expected_direction != "non_specific":
                _wrong("E-CLAIM-001", "claim/expected_direction", "non_specific",
                       self.expected_direction)
        elif self.expected_direction == "non_specific":
            _wrong("E-CLAIM-001", "claim/expected_direction",
                   "sensitive or resistant for a non-control claim", self.expected_direction)
        if self.alteration_kind == "lineage":
            if self.biomarker_gene is not None or self.drug is not None:
                _wrong("E-CLAIM-001", "claim",
                       "a null biomarker_gene and drug for a lineage claim",
                       {"biomarker_gene": self.biomarker_gene, "drug": self.drug})
            if self.data_view != "tissue_baseline":
                _wrong("E-CLAIM-001", "claim/data_view", "tissue_baseline", self.data_view)
        else:
            _text(self.biomarker_gene, "claim/biomarker_gene", pattern=_GENE,
                  expected="an upper-case gene symbol")
            if self.drug is not None:
                _text(self.drug, "claim/drug", pattern=_DRUG,
                      expected="a lower-case drug name or null")
        if not self.mapped and not self.mapping_note:
            _wrong(
                "E-CLAIM-001", "claim/mapping_note",
                "a non-empty reason for an unmapped (UNADJUDICATED) claim", "",
                remedy="An unmapped claim must state why the data cannot adjudicate it.",
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "biomarker_gene": self.biomarker_gene,
            "alteration_kind": self.alteration_kind,
            "alteration_detail": self.alteration_detail,
            "drug": self.drug,
            "drug_class": self.drug_class,
            "expected_direction": self.expected_direction,
            "data_view": self.data_view,
            "tissue_scope": list(self.tissue_scope),
            "pmid": self.pmid,
            "evidence_status": self.evidence_status,
            "role": self.role,
            "mapped": self.mapped,
            "mapping_note": self.mapping_note,
        }


def _validate_hotspot_flag(gene: str, variant: str, hotspot: bool) -> None:
    """Reject a hotspot flag that disagrees with the pre-registered registry."""

    registered = HOTSPOT_REGISTRY.get(gene)
    if hotspot:
        if registered is None:
            _wrong(
                "E-SCHEMA-001", "mutation/gene",
                "a gene of the pre-registered hotspot registry",
                gene,
                remedy="Pre-filter local mutation tables to the declared Stage M registry.",
            )
        if variant not in registered:
            _wrong(
                "E-SCHEMA-001", "mutation/variant",
                f"a pre-registered {gene} hotspot {list(registered)}", variant,
            )
    elif registered is not None and variant in registered:
        _wrong(
            "E-SCHEMA-001", "mutation/variant",
            f"hotspot=true for the pre-registered {gene} hotspot", variant,
            remedy="The hotspot flag must agree with the frozen registry.",
        )


@dataclass(frozen=True, eq=False)
class ExpressionMatrix:
    """RNA expression matrix: genes x cell lines, ``NaN`` marks missing."""

    genes: tuple[str, ...]
    model_ids: tuple[str, ...]
    values: np.ndarray

    def __post_init__(self) -> None:
        if not self.genes:
            _wrong("E-SCHEMA-001", "rna/genes", "at least one gene", 0)
        for gene in self.genes:
            _text(gene, "rna/gene", pattern=_GENE, expected="an upper-case gene symbol")
        if tuple(sorted(self.genes)) != self.genes or len(set(self.genes)) != len(self.genes):
            _wrong("E-SCHEMA-001", "rna/genes", "unique genes in ascending order", self.genes)
        if tuple(sorted(self.model_ids)) != self.model_ids:
            _wrong("E-SCHEMA-001", "rna/cell_lines", "cell lines in ascending model_id order",
                   self.model_ids)
        values = np.asarray(self.values, dtype=np.float64)
        expected_shape = (len(self.genes), len(self.model_ids))
        if values.shape != expected_shape:
            _wrong("E-SCHEMA-001", "rna/values", f"a matrix of shape {expected_shape}",
                   values.shape)
        if np.isinf(values).any():
            _wrong("E-NUM-001", "rna/values", "finite values or NaN", "infinity")
        values = values.copy()
        values.setflags(write=False)
        object.__setattr__(self, "values", values)

    @property
    def missing_count(self) -> int:
        return int(np.isnan(self.values).sum())

    def to_dict(self) -> dict[str, Any]:
        return {
            "genes": list(self.genes),
            "cell_lines": list(self.model_ids),
            "values": _float_matrix_payload(self.values),
        }


@dataclass(frozen=True, eq=False)
class MultiOmicsDataset:
    """Aligned, immutable Stage M-2 dataset; carries no real-data bytes."""

    schema: str
    fixture_id: str
    version: str
    source_kind: str
    cell_lines: tuple[CellLineProfile, ...]
    rna: ExpressionMatrix
    mutations: tuple[MutationRecord, ...]
    cn: tuple[CopyNumberRecord, ...]
    drug_response: tuple[DrugResponseRecord, ...]
    claims: tuple[ClaimRecord, ...]
    response_unit: str
    response_direction: str
    license_id: str
    license_uri: str
    attribution: str
    network_access: bool
    rppa_included: bool
    fixture_manifest_digest: str = ""
    content_digest: str = ""

    def __post_init__(self) -> None:
        if self.schema != DATASET_SCHEMA:
            _wrong("E-SCHEMA-001", "dataset/schema", DATASET_SCHEMA, self.schema)
        _text(self.fixture_id, "dataset/fixture_id", expected="a dataset identifier")
        _text(self.version, "dataset/version", expected="a dataset version")
        if self.source_kind not in {"synthetic", "local"}:
            _wrong("E-SCHEMA-001", "dataset/source_kind", ["synthetic", "local"],
                   self.source_kind)
        if not self.cell_lines:
            _wrong("E-SCHEMA-001", "dataset/cell_lines", "at least one cell line", 0)
        ids = tuple(profile.model_id for profile in self.cell_lines)
        if len(set(ids)) != len(ids):
            _wrong("E-MAP-001", "dataset/cell_lines", "unique model_id values", ids,
                   remedy="Cell lines are aligned by model_id; duplicates are rejected.")
        if tuple(sorted(ids)) != ids:
            _wrong("E-SCHEMA-001", "dataset/cell_lines",
                   "cell lines in ascending model_id order", ids)
        achs = tuple(profile.ach for profile in self.cell_lines)
        if len(set(achs)) != len(achs):
            _wrong("E-MAP-001", "dataset/cell_lines", "unique ACH identifiers", achs)
        if self.rna.model_ids != ids:
            _wrong("E-MAP-001", "dataset/rna", "RNA columns aligned to the cell lines",
                   {"rna": len(self.rna.model_ids), "cell_lines": len(ids)},
                   remedy="RNA columns must be exactly the declared cell lines.")
        if self.response_unit not in RESPONSE_UNITS:
            _wrong("E-UNIT-001", "dataset/response_unit", sorted(RESPONSE_UNITS),
                   self.response_unit)
        if self.response_direction not in RESPONSE_DIRECTIONS:
            _wrong("E-SCHEMA-001", "dataset/response_direction",
                   sorted(RESPONSE_DIRECTIONS), self.response_direction)
        _text(self.license_id, "dataset/license_id", expected="a license identifier")
        _text(self.license_uri, "dataset/license_uri", expected="a license URI")
        _text(self.attribution, "dataset/attribution", expected="an attribution string")
        _boolean(self.network_access, "dataset/network_access")
        _boolean(self.rppa_included, "dataset/rppa_included")
        if self.network_access:
            _wrong(
                "E-SCHEMA-001", "dataset/network_access", "false", True,
                remedy="Stage M-2 loaders are offline-only; a network access is not admitted.",
            )
        if self.rppa_included:
            _wrong(
                "E-SCHEMA-001", "dataset/rppa_included", "false", True,
                remedy="RPPA/proteomics is not part of Stage M phase 1 (license not inherited).",
            )
        if self.fixture_manifest_digest and not _SHA256.fullmatch(self.fixture_manifest_digest):
            _wrong("E-SCHEMA-001", "dataset/fixture_manifest_digest",
                   "a lowercase SHA-256 digest", self.fixture_manifest_digest)
        _validate_records(self, ids)
        _validate_claims(self, ids)
        payload = self.to_dict()
        computed = stable_digest(payload)
        if self.content_digest and self.content_digest != computed:
            _wrong(
                "E-REF-001", "dataset/content_digest", computed, self.content_digest,
                remedy="Content digests bind the parsed dataset; a mismatch means drift.",
            )
        object.__setattr__(self, "content_digest", computed)

    @property
    def digest(self) -> str:
        return self.content_digest

    @property
    def cell_line_ids(self) -> tuple[str, ...]:
        return tuple(profile.model_id for profile in self.cell_lines)

    @property
    def tissues(self) -> tuple[str, ...]:
        return tuple(sorted({profile.tissue for profile in self.cell_lines}))

    @property
    def lineages(self) -> tuple[str, ...]:
        return tuple(sorted({profile.lineage for profile in self.cell_lines}))

    @property
    def drugs(self) -> tuple[str, ...]:
        return tuple(sorted({record.drug for record in self.drug_response}))

    @property
    def cell_line_map(self) -> Mapping[str, CellLineProfile]:
        return MappingProxyType({profile.model_id: profile for profile in self.cell_lines})

    def hotspots_by_cell_line(self) -> Mapping[str, frozenset[str]]:
        """Return ``model_id -> genes with a pre-registered hotspot call``."""

        result: dict[str, set[str]] = {model_id: set() for model_id in self.cell_line_ids}
        for record in self.mutations:
            if record.hotspot:
                result[record.cell_line].add(record.gene)
        return MappingProxyType({key: frozenset(value) for key, value in result.items()})

    def cn_matrix(self) -> tuple[tuple[str, ...], np.ndarray]:
        """Return pre-registered CN focus genes and their line x gene matrix."""

        genes = _cn_genes(self)
        values = np.full((len(self.cell_line_ids), len(genes)), np.nan, dtype=np.float64)
        index = {gene: position for position, gene in enumerate(genes)}
        line_index = {model_id: position for position, model_id in enumerate(self.cell_line_ids)}
        for record in self.cn:
            if record.gene in index and record.copy_number is not None:
                values[line_index[record.cell_line], index[record.gene]] = record.copy_number
        values.setflags(write=False)
        return genes, values

    def to_dict(self) -> dict[str, Any]:
        # The content digest binds data semantics only (tables, claims and the
        # declared response unit/direction), so the same tables loaded from the
        # synthetic fixture or a locked local projection share a digest.
        return {
            "schema": self.schema,
            "response_unit": self.response_unit,
            "response_direction": self.response_direction,
            "cell_lines": [profile.to_dict() for profile in self.cell_lines],
            "rna": self.rna.to_dict(),
            "mutations": [record.to_dict() for record in self.mutations],
            "cn": [record.to_dict() for record in self.cn],
            "drug_response": [record.to_dict() for record in self.drug_response],
            "claims": [claim.to_dict() for claim in self.claims],
        }


def _validate_records(dataset: MultiOmicsDataset, ids: tuple[str, ...]) -> None:
    known = set(ids)
    mutation_keys: set[tuple[str, str, str]] = set()
    for record in dataset.mutations:
        if record.cell_line not in known:
            _wrong("E-MAP-001", "dataset/mutations", "a declared cell line", record.cell_line)
        key = (record.cell_line, record.gene, record.variant)
        if key in mutation_keys:
            _wrong("E-SCHEMA-001", "dataset/mutations", "unique (cell_line, gene, variant)",
                   key)
        mutation_keys.add(key)
    if tuple((r.cell_line, r.gene, r.variant) for r in dataset.mutations) != tuple(
        sorted(mutation_keys)
    ):
        _wrong("E-SCHEMA-001", "dataset/mutations",
               "mutation rows in canonical (cell_line, gene, variant) order", "unordered")
    cn_keys: set[tuple[str, str]] = set()
    for record in dataset.cn:
        if record.cell_line not in known:
            _wrong("E-MAP-001", "dataset/cn", "a declared cell line", record.cell_line)
        key = (record.cell_line, record.gene)
        if key in cn_keys:
            _wrong("E-SCHEMA-001", "dataset/cn", "unique (cell_line, gene)", key)
        cn_keys.add(key)
    if tuple((r.cell_line, r.gene) for r in dataset.cn) != tuple(sorted(cn_keys)):
        _wrong("E-SCHEMA-001", "dataset/cn",
               "CN rows in canonical (cell_line, gene) order", "unordered")
    response_keys: set[tuple[str, str]] = set()
    for record in dataset.drug_response:
        if record.cell_line not in known:
            _wrong("E-MAP-001", "dataset/drug_response", "a declared cell line",
                   record.cell_line)
        if record.unit != dataset.response_unit:
            _wrong("E-UNIT-001", "dataset/drug_response/unit", dataset.response_unit,
                   record.unit)
        key = (record.cell_line, record.drug)
        if key in response_keys:
            _wrong("E-SCHEMA-001", "dataset/drug_response", "unique (cell_line, drug)", key)
        response_keys.add(key)
    if tuple((r.cell_line, r.drug) for r in dataset.drug_response) != tuple(
        sorted(response_keys)
    ):
        _wrong("E-SCHEMA-001", "dataset/drug_response",
               "response rows in canonical (cell_line, drug) order", "unordered")


def _validate_claims(dataset: MultiOmicsDataset, ids: tuple[str, ...]) -> None:
    if not dataset.claims:
        _wrong("E-CLAIM-001", "dataset/claims", "at least one pre-registered claim", 0)
    seen: set[str] = set()
    genes = set(dataset.rna.genes)
    drugs = set(dataset.drugs)
    tissues = set(dataset.tissues)
    for claim in dataset.claims:
        if claim.claim_id in seen:
            _wrong("E-CLAIM-001", "dataset/claims", "unique claim_id values", claim.claim_id)
        seen.add(claim.claim_id)
        for index, scope in enumerate(claim.tissue_scope):
            if scope != "*" and scope not in tissues:
                _wrong("E-CLAIM-001", f"dataset/claims/{claim.claim_id}/tissue_scope[{index}]",
                       "a declared tissue or '*'", scope)
        if claim.alteration_kind == "lineage":
            continue
        if claim.biomarker_gene not in genes:
            _wrong("E-CLAIM-001", f"dataset/claims/{claim.claim_id}/biomarker_gene",
                   "a gene present in the RNA view", claim.biomarker_gene,
                   remedy="A claim can only be adjudicated on an available data column.")
        if claim.mapped:
            if claim.drug not in drugs:
                _wrong("E-CLAIM-001", f"dataset/claims/{claim.claim_id}/drug",
                       "a drug present in the drug-response table", claim.drug)
            if claim.data_view == "mutation" and claim.biomarker_gene not in HOTSPOT_REGISTRY:
                _wrong("E-CLAIM-001", f"dataset/claims/{claim.claim_id}/biomarker_gene",
                       "a pre-registered hotspot gene", claim.biomarker_gene)
            if claim.data_view == "cn" and claim.biomarker_gene not in CN_FOCUS_GENES:
                _wrong("E-CLAIM-001", f"dataset/claims/{claim.claim_id}/biomarker_gene",
                       "a pre-registered CN focus gene", claim.biomarker_gene)


@dataclass(frozen=True, eq=False)
class FeatureView:
    """One cell-line x feature matrix; ``NaN`` marks missing and is never filled."""

    name: str
    cell_lines: tuple[str, ...]
    features: tuple[str, ...]
    values: np.ndarray
    missing_policy: tuple[tuple[str, str], ...] = MISSING_POLICY
    selection: Mapping[str, Any] = field(default_factory=dict)
    digest: str = ""

    def __post_init__(self) -> None:
        _text(self.name, "view/name", expected="a view name")
        if len(set(self.features)) != len(self.features):
            _wrong("E-SCHEMA-001", f"views/{self.name}/features", "unique feature names",
                   self.features)
        values = np.asarray(self.values, dtype=np.float64)
        expected_shape = (len(self.cell_lines), len(self.features))
        if values.shape != expected_shape:
            _wrong("E-SCHEMA-001", f"views/{self.name}/values",
                   f"a matrix of shape {expected_shape}", values.shape)
        if np.isinf(values).any():
            _wrong("E-NUM-001", f"views/{self.name}/values", "finite values or NaN", "infinity")
        values = values.copy()
        values.setflags(write=False)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "missing_policy", tuple(self.missing_policy))
        object.__setattr__(self, "selection", MappingProxyType(dict(self.selection)))
        if self.digest and self.digest != stable_digest(self.to_dict()):
            _wrong("E-REF-001", f"views/{self.name}/digest",
                   stable_digest(self.to_dict()), self.digest)
        object.__setattr__(self, "digest", stable_digest(self.to_dict()))

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.cell_lines), len(self.features))

    @property
    def missing_count(self) -> int:
        return int(np.isnan(self.values).sum())

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "cell_lines": list(self.cell_lines),
            "features": list(self.features),
            "values": _float_matrix_payload(self.values),
            "missing_policy": dict(self.missing_policy),
            "selection": dict(self.selection),
        }


@dataclass(frozen=True, eq=False)
class GeneSelection:
    """Training-fold-only top-variable RNA gene selection report."""

    n_top_genes: int
    min_observed_fraction: float
    training_cell_lines: tuple[str, ...]
    selection_scope: str
    eligible_genes: tuple[str, ...]
    selected_genes: tuple[str, ...]
    variances: tuple[tuple[str, float], ...]
    excluded_low_observed: tuple[tuple[str, int], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_top_genes": self.n_top_genes,
            "min_observed_fraction": self.min_observed_fraction,
            "training_cell_lines": list(self.training_cell_lines),
            "selection_scope": self.selection_scope,
            "eligible_genes": list(self.eligible_genes),
            "selected_genes": list(self.selected_genes),
            "variances": [[gene, value] for gene, value in self.variances],
            "excluded_low_observed": [
                [gene, observed] for gene, observed in self.excluded_low_observed
            ],
        }


@dataclass(frozen=True, eq=False)
class FeatureViews:
    """The design §4 views built for one dataset and one declared training set."""

    schema: str
    dataset_digest: str
    cell_lines: tuple[str, ...]
    training_cell_lines: tuple[str, ...] | None
    fold_safe: bool
    n_top_genes: int
    min_observed_fraction: float
    view_names: tuple[str, ...]
    views: Mapping[str, FeatureView]
    missing_policy: tuple[tuple[str, str], ...] = MISSING_POLICY
    digest: str = ""

    def __post_init__(self) -> None:
        if self.schema != VIEWS_SCHEMA:
            _wrong("E-SCHEMA-001", "views/schema", VIEWS_SCHEMA, self.schema)
        _sha256(self.dataset_digest, "views/dataset_digest")
        if tuple(sorted(self.cell_lines)) != tuple(self.cell_lines):
            _wrong("E-SCHEMA-001", "views/cell_lines", "ascending model ids", self.cell_lines)
        if self.training_cell_lines is not None:
            if tuple(sorted(self.training_cell_lines)) != tuple(self.training_cell_lines):
                _wrong("E-SCHEMA-001", "views/training_cell_lines", "ascending model ids",
                       self.training_cell_lines)
            unknown = set(self.training_cell_lines) - set(self.cell_lines)
            if unknown:
                _wrong("E-MAP-001", "views/training_cell_lines", "declared cell lines",
                       sorted(unknown))
        if tuple(self.views) != tuple(self.view_names):
            _wrong("E-SCHEMA-001", "views/views", "one view per declared view name",
                   {"declared": list(self.view_names), "built": list(self.views)})
        object.__setattr__(self, "views", MappingProxyType(dict(self.views)))
        object.__setattr__(self, "missing_policy", tuple(self.missing_policy))
        if self.digest and self.digest != stable_digest(self.to_dict()):
            _wrong("E-REF-001", "views/digest", stable_digest(self.to_dict()), self.digest)
        object.__setattr__(self, "digest", stable_digest(self.to_dict()))

    def __getitem__(self, name: str) -> FeatureView:
        return self.views[name]

    def get(self, name: str) -> FeatureView | None:
        return self.views.get(name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "dataset_digest": self.dataset_digest,
            "cell_lines": list(self.cell_lines),
            "training_cell_lines": (
                None if self.training_cell_lines is None else list(self.training_cell_lines)
            ),
            "fold_safe": self.fold_safe,
            "n_top_genes": self.n_top_genes,
            "min_observed_fraction": self.min_observed_fraction,
            "view_names": list(self.view_names),
            "missing_policy": dict(self.missing_policy),
            "views": {name: view.to_dict() for name, view in self.views.items()},
        }


@dataclass(frozen=True)
class GroupFold:
    """One train/holdout partition; a cell line never spans both sides."""

    index: int
    training_cell_lines: tuple[str, ...]
    holdout_cell_lines: tuple[str, ...]
    training_response_rows: tuple[int, ...]
    holdout_response_rows: tuple[int, ...]
    training_tissues: tuple[str, ...]
    holdout_tissues: tuple[str, ...]
    holdout_tissue_counts: tuple[tuple[str, int], ...]
    digest: str = ""

    def __post_init__(self) -> None:
        _integer(self.index, "fold/index")
        if not self.training_cell_lines:
            _wrong("E-SPLIT-001", f"folds/{self.index}/training_cell_lines",
                   "a non-empty training side", ())
        if not self.holdout_cell_lines:
            _wrong("E-SPLIT-001", f"folds/{self.index}/holdout_cell_lines",
                   "a non-empty holdout side", ())
        overlap = set(self.training_cell_lines) & set(self.holdout_cell_lines)
        if overlap:
            _wrong(
                "E-SPLIT-001", f"folds/{self.index}",
                "disjoint training and holdout cell lines", sorted(overlap),
                remedy="Splits are grouped by cell line; the same line is never on both sides.",
            )
        if tuple(sorted(self.training_cell_lines)) != self.training_cell_lines:
            _wrong("E-SCHEMA-001", f"folds/{self.index}/training_cell_lines",
                   "ascending model ids", self.training_cell_lines)
        if tuple(sorted(self.holdout_cell_lines)) != self.holdout_cell_lines:
            _wrong("E-SCHEMA-001", f"folds/{self.index}/holdout_cell_lines",
                   "ascending model ids", self.holdout_cell_lines)
        train_rows = tuple(self.training_response_rows)
        holdout_rows = tuple(self.holdout_response_rows)
        if len(set(train_rows)) != len(train_rows) or tuple(sorted(train_rows)) != train_rows:
            _wrong("E-SCHEMA-001", f"folds/{self.index}/training_response_rows",
                   "unique ascending row indices", train_rows)
        if len(set(holdout_rows)) != len(holdout_rows) or tuple(sorted(holdout_rows)) != (
            holdout_rows
        ):
            _wrong("E-SCHEMA-001", f"folds/{self.index}/holdout_response_rows",
                   "unique ascending row indices", holdout_rows)
        if set(train_rows) & set(holdout_rows):
            _wrong(
                "E-SPLIT-001", f"folds/{self.index}",
                "disjoint training and holdout response rows",
                sorted(set(train_rows) & set(holdout_rows)),
                remedy="Each drug-response row belongs to exactly one side of the split.",
            )
        if tuple(self.training_tissues) != tuple(sorted(set(self.training_tissues))):
            _wrong("E-SCHEMA-001", f"folds/{self.index}/training_tissues",
                   "unique ascending tissue labels", self.training_tissues)
        if tuple(self.holdout_tissues) != tuple(sorted(set(self.holdout_tissues))):
            _wrong("E-SCHEMA-001", f"folds/{self.index}/holdout_tissues",
                   "unique ascending tissue labels", self.holdout_tissues)
        counts = tuple((str(tissue), int(count)) for tissue, count in self.holdout_tissue_counts)
        if counts != tuple(sorted(counts)):
            _wrong("E-SCHEMA-001", f"folds/{self.index}/holdout_tissue_counts",
                   "tissue counts in ascending tissue order", counts)
        object.__setattr__(self, "training_response_rows", train_rows)
        object.__setattr__(self, "holdout_response_rows", holdout_rows)
        object.__setattr__(self, "holdout_tissue_counts", counts)
        if self.digest and self.digest != stable_digest(self.to_dict()):
            _wrong("E-REF-001", f"folds/{self.index}/digest", stable_digest(self.to_dict()),
                   self.digest)
        object.__setattr__(self, "digest", stable_digest(self.to_dict()))

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "training_cell_lines": list(self.training_cell_lines),
            "holdout_cell_lines": list(self.holdout_cell_lines),
            "training_response_rows": list(self.training_response_rows),
            "holdout_response_rows": list(self.holdout_response_rows),
            "training_tissues": list(self.training_tissues),
            "holdout_tissues": list(self.holdout_tissues),
            "holdout_tissue_counts": [[tissue, count] for tissue, count in (
                self.holdout_tissue_counts
            )],
        }


@dataclass(frozen=True)
class SplitPlan:
    """Deterministic cell-line-grouped train/holdout or K-fold plan."""

    schema: str
    dataset_digest: str
    scheme: str
    seed: int
    n_folds: int
    stratify_tissue: bool
    cell_lines: tuple[str, ...]
    folds: tuple[GroupFold, ...]
    missing_policy: tuple[tuple[str, str], ...] = MISSING_POLICY
    digest: str = ""

    def __post_init__(self) -> None:
        if self.schema != SPLIT_SCHEMA:
            _wrong("E-SCHEMA-001", "splits/schema", SPLIT_SCHEMA, self.schema)
        _sha256(self.dataset_digest, "splits/dataset_digest")
        if self.scheme not in {"holdout", "kfold"}:
            _wrong("E-SPLIT-001", "splits/scheme", ["holdout", "kfold"], self.scheme)
        _integer(self.seed, "splits/seed")
        _integer(self.n_folds, "splits/n_folds", minimum=1)
        if not self.folds:
            _wrong("E-SPLIT-001", "splits/folds", "at least one fold", 0)
        if self.scheme == "holdout" and len(self.folds) != 1:
            _wrong("E-SPLIT-001", "splits/folds", "exactly one holdout fold", len(self.folds))
        if self.scheme == "kfold" and len(self.folds) != self.n_folds:
            _wrong("E-SPLIT-001", "splits/folds", f"{self.n_folds} folds", len(self.folds))
        if tuple(sorted(self.cell_lines)) != tuple(self.cell_lines):
            _wrong("E-SCHEMA-001", "splits/cell_lines", "ascending model ids", self.cell_lines)
        holdout_union: set[str] = set()
        for fold in self.folds:
            for model_id in (*fold.training_cell_lines, *fold.holdout_cell_lines):
                if model_id not in self.cell_lines:
                    _wrong("E-MAP-001", "splits/folds", "declared cell lines", model_id)
            holdout_union |= set(fold.holdout_cell_lines)
        if self.scheme == "kfold" and holdout_union != set(self.cell_lines):
            _wrong("E-SPLIT-001", "splits/folds",
                   "K-fold holdout union equals every cell line", sorted(
                       set(self.cell_lines) - holdout_union))
        if self.digest and self.digest != stable_digest(self.to_dict()):
            _wrong("E-REF-001", "splits/digest", stable_digest(self.to_dict()), self.digest)
        object.__setattr__(self, "missing_policy", tuple(self.missing_policy))
        object.__setattr__(self, "digest", stable_digest(self.to_dict()))

    def fold(self, index: int) -> GroupFold:
        return self.folds[index]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "dataset_digest": self.dataset_digest,
            "scheme": self.scheme,
            "seed": self.seed,
            "n_folds": self.n_folds,
            "stratify_tissue": self.stratify_tissue,
            "cell_lines": list(self.cell_lines),
            "folds": [fold.to_dict() for fold in self.folds],
            "missing_policy": dict(self.missing_policy),
        }


@dataclass(frozen=True)
class ViewCoverage:
    """Observed/missing cell counts of one derived view."""

    view: str
    cell_lines_total: int
    cell_lines_with_any_observed: int
    cell_lines_missing: int
    cells: int
    observed: int
    missing: int
    missing_fraction: float
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "view": self.view,
            "cell_lines_total": self.cell_lines_total,
            "cell_lines_with_any_observed": self.cell_lines_with_any_observed,
            "cell_lines_missing": self.cell_lines_missing,
            "cells": self.cells,
            "observed": self.observed,
            "missing": self.missing,
            "missing_fraction": self.missing_fraction,
            "note": self.note,
        }


@dataclass(frozen=True)
class DrugCoverage:
    """Observed/missing response rows of one drug."""

    drug: str
    rows: int
    observed: int
    missing: int
    cell_lines: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "drug": self.drug,
            "rows": self.rows,
            "observed": self.observed,
            "missing": self.missing,
            "cell_lines": self.cell_lines,
        }


@dataclass(frozen=True)
class CellLineCoverage:
    """Per-cell-line observed/missing coverage across all views."""

    model_id: str
    tissue: str
    rna_observed: int
    rna_missing: int
    cn_observed: int
    cn_missing: int
    hotspot_genes: int
    response_rows: int
    response_observed: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "tissue": self.tissue,
            "rna_observed": self.rna_observed,
            "rna_missing": self.rna_missing,
            "cn_observed": self.cn_observed,
            "cn_missing": self.cn_missing,
            "hotspot_genes": self.hotspot_genes,
            "response_rows": self.response_rows,
            "response_observed": self.response_observed,
        }


@dataclass(frozen=True)
class CoverageReport:
    """Alignment, coverage and missingness report for one dataset."""

    schema: str
    dataset_digest: str
    cell_lines: int
    tissues: tuple[tuple[str, int], ...]
    lineages: tuple[tuple[str, int], ...]
    genes_rna: int
    hotspot_genes: tuple[str, ...]
    cn_genes: tuple[str, ...]
    view_coverage: tuple[ViewCoverage, ...]
    drug_count: int
    drug_coverage: tuple[DrugCoverage, ...]
    response_rows: int
    response_observed: int
    response_missing: int
    response_unit: str
    response_direction: str
    claims_total: int
    claims_mapped: int
    claims_unmapped: int
    claims_by_role: tuple[tuple[str, int], ...]
    per_cell_line: tuple[CellLineCoverage, ...]
    missing_policy: tuple[tuple[str, str], ...] = MISSING_POLICY
    digest: str = ""

    def __post_init__(self) -> None:
        if self.schema != COVERAGE_SCHEMA:
            _wrong("E-SCHEMA-001", "coverage/schema", COVERAGE_SCHEMA, self.schema)
        _sha256(self.dataset_digest, "coverage/dataset_digest")
        if self.response_observed + self.response_missing != self.response_rows:
            _wrong("E-SCHEMA-001", "coverage/response_rows",
                   "observed + missing == rows",
                   {"observed": self.response_observed,
                    "missing": self.response_missing,
                    "rows": self.response_rows})
        if self.claims_mapped + self.claims_unmapped != self.claims_total:
            _wrong("E-SCHEMA-001", "coverage/claims",
                   "mapped + unmapped == total",
                   {"mapped": self.claims_mapped, "unmapped": self.claims_unmapped,
                    "total": self.claims_total})
        object.__setattr__(self, "missing_policy", tuple(self.missing_policy))
        if self.digest and self.digest != stable_digest(self.to_dict()):
            _wrong("E-REF-001", "coverage/digest", stable_digest(self.to_dict()), self.digest)
        object.__setattr__(self, "digest", stable_digest(self.to_dict()))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "dataset_digest": self.dataset_digest,
            "cell_lines": self.cell_lines,
            "tissues": [[tissue, count] for tissue, count in self.tissues],
            "lineages": [[lineage, count] for lineage, count in self.lineages],
            "genes_rna": self.genes_rna,
            "hotspot_genes": list(self.hotspot_genes),
            "cn_genes": list(self.cn_genes),
            "view_coverage": [item.to_dict() for item in self.view_coverage],
            "drug_count": self.drug_count,
            "drug_coverage": [item.to_dict() for item in self.drug_coverage],
            "response_rows": self.response_rows,
            "response_observed": self.response_observed,
            "response_missing": self.response_missing,
            "response_unit": self.response_unit,
            "response_direction": self.response_direction,
            "claims_total": self.claims_total,
            "claims_mapped": self.claims_mapped,
            "claims_unmapped": self.claims_unmapped,
            "claims_by_role": [[role, count] for role, count in self.claims_by_role],
            "per_cell_line": [item.to_dict() for item in self.per_cell_line],
            "missing_policy": dict(self.missing_policy),
        }


# ---------------------------------------------------------------------------
# TSV / JSON readers and per-table parsers


def _read_raw_tsv(path: Path, name: str) -> tuple[list[str], list[tuple[int, list[str]]]]:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        _wrong("E-REF-001", name, "a readable UTF-8 TSV file", type(exc).__name__)
    if raw.startswith(b"\xef\xbb\xbf"):
        _wrong("E-SCHEMA-001", name, "no UTF-8 byte-order mark", "BOM")
    if b"\r" in raw:
        _wrong("E-SCHEMA-001", name, "LF line endings", "CR")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        _wrong("E-SCHEMA-001", name, "valid UTF-8 text", "invalid UTF-8")
    if not text.endswith("\n"):
        _wrong("E-SCHEMA-001", name, "a trailing LF newline", "no trailing newline")
    lines = text[:-1].split("\n")
    if not lines or lines == [""]:
        _wrong("E-SCHEMA-001", name, "a header row", "empty file")
    header = lines[0].split("\t")
    if any(not value for value in header):
        _wrong("E-SCHEMA-001", f"{name}/header", "non-empty column names", header)
    rows: list[tuple[int, list[str]]] = []
    for offset, line in enumerate(lines[1:], start=2):
        if line == "":
            _wrong("E-SCHEMA-001", f"{name}[{offset}]", "a non-empty data row", "blank row")
        cells = line.split("\t")
        if len(cells) != len(header):
            _wrong(
                "E-SCHEMA-001", f"{name}[{offset}]", f"{len(header)} tab-separated cells",
                len(cells), remedy="Every row must match the exact declared header width.",
            )
        rows.append((offset, cells))
    return header, rows


def _read_tsv(path: Path, name: str, columns: Sequence[str]) -> list[tuple[int, list[str]]]:
    header, rows = _read_raw_tsv(path, name)
    if tuple(header) != tuple(columns):
        _wrong("E-SCHEMA-001", f"{name}/header", list(columns), header)
    return rows


def _read_json(path: Path, name: str) -> Any:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        _wrong("E-REF-001", name, "a readable UTF-8 JSON file", type(exc).__name__)
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        _wrong("E-SCHEMA-001", name, "valid UTF-8 JSON", "invalid JSON")


def _parse_cell_lines(path: Path, name: str) -> tuple[CellLineProfile, ...]:
    rows = _read_tsv(path, name, CELL_LINE_COLUMNS)
    profiles: list[CellLineProfile] = []
    seen_ids: set[str] = set()
    seen_ach: set[str] = set()
    for offset, cells in rows:
        profile = CellLineProfile(
            model_id=cells[0], name=cells[1], tissue=cells[2], lineage=cells[3], ach=cells[4]
        )
        if profile.model_id in seen_ids:
            _wrong(
                "E-SCHEMA-001", f"{name}[{offset}]/model_id",
                "a unique model identifier", profile.model_id,
                remedy="Cell lines are aligned by model_id; duplicates are rejected.",
            )
        if profile.ach in seen_ach:
            _wrong(
                "E-SCHEMA-001", f"{name}[{offset}]/ACH",
                "a unique ACH identifier", profile.ach,
            )
        seen_ids.add(profile.model_id)
        seen_ach.add(profile.ach)
        profiles.append(profile)
    if not profiles:
        _wrong("E-SCHEMA-001", name, "at least one cell line", 0)
    return tuple(sorted(profiles, key=lambda profile: profile.model_id))


def _parse_rna(
    path: Path, name: str, model_ids: tuple[str, ...]
) -> ExpressionMatrix:
    header, rows = _read_raw_tsv(path, name)
    if not header or header[0] != RNA_INDEX_COLUMN:
        _wrong("E-SCHEMA-001", f"{name}/header", f"first column {RNA_INDEX_COLUMN!r}", header)
    columns = tuple(header[1:])
    if len(set(columns)) != len(columns):
        _wrong("E-MAP-001", f"{name}/header", "unique cell-line columns", columns)
    if set(columns) != set(model_ids):
        missing = sorted(set(model_ids) - set(columns))
        extra = sorted(set(columns) - set(model_ids))
        _wrong(
            "E-MAP-001", f"{name}/header",
            "exactly the declared cell lines as RNA columns",
            {"missing": missing, "extra": extra},
            remedy="RNA columns are aligned to cell_lines.tsv; mismatches are rejected.",
        )
    column_index = {model_id: position for position, model_id in enumerate(columns)}
    parsed: dict[str, list[float | None]] = {}
    for offset, cells in rows:
        gene = _text(cells[0], f"{name}[{offset}]/gene", pattern=_GENE,
                     expected="an upper-case gene symbol")
        if gene in parsed:
            _wrong("E-SCHEMA-001", f"{name}[{offset}]/gene", "a unique gene row", gene)
        values: list[float | None] = [None] * len(model_ids)
        for model_id, position in column_index.items():
            values[position] = _float_token(cells[1 + position], f"{name}[{offset}]/{model_id}")
        parsed[gene] = values
    if not parsed:
        _wrong("E-SCHEMA-001", name, "at least one gene row", 0)
    genes = tuple(sorted(parsed))
    matrix = np.full((len(genes), len(model_ids)), np.nan, dtype=np.float64)
    for row_index, gene in enumerate(genes):
        for column_index_, value in enumerate(parsed[gene]):
            if value is not None:
                matrix[row_index, column_index_] = value
    return ExpressionMatrix(genes=genes, model_ids=model_ids, values=matrix)


def _parse_mutations(
    path: Path, name: str, cell_lines: tuple[str, ...]
) -> tuple[MutationRecord, ...]:
    known = set(cell_lines)
    rows = _read_tsv(path, name, MUTATION_COLUMNS)
    records: list[MutationRecord] = []
    seen: set[tuple[str, str, str]] = set()
    for offset, cells in rows:
        if cells[0] not in known:
            _wrong("E-MAP-001", f"{name}[{offset}]/cell_line", "a declared cell line",
                   cells[0], remedy="Unknown cell lines are rejected, never dropped.")
        record = MutationRecord(
            cell_line=cells[0], gene=cells[1], variant=cells[2],
            hotspot=_bool_token(cells[3], f"{name}[{offset}]/hotspot"),
        )
        key = (record.cell_line, record.gene, record.variant)
        if key in seen:
            _wrong("E-SCHEMA-001", f"{name}[{offset}]",
                   "a unique (cell_line, gene, variant) row", list(key))
        seen.add(key)
        records.append(record)
    return tuple(sorted(records, key=lambda record: (
        record.cell_line, record.gene, record.variant)))


def _parse_cn(
    path: Path, name: str, cell_lines: tuple[str, ...]
) -> tuple[CopyNumberRecord, ...]:
    known = set(cell_lines)
    rows = _read_tsv(path, name, CN_COLUMNS)
    records: list[CopyNumberRecord] = []
    seen: set[tuple[str, str]] = set()
    for offset, cells in rows:
        if cells[0] not in known:
            _wrong("E-MAP-001", f"{name}[{offset}]/cell_line", "a declared cell line",
                   cells[0], remedy="Unknown cell lines are rejected, never dropped.")
        record = CopyNumberRecord(
            cell_line=cells[0],
            gene=_text(cells[1], f"{name}[{offset}]/gene", pattern=_GENE,
                       expected="an upper-case gene symbol"),
            copy_number=_float_token(cells[2], f"{name}[{offset}]/copy_number"),
        )
        key = (record.cell_line, record.gene)
        if key in seen:
            _wrong("E-SCHEMA-001", f"{name}[{offset}]",
                   "a unique (cell_line, gene) row", list(key))
        seen.add(key)
        records.append(record)
    return tuple(sorted(records, key=lambda record: (record.cell_line, record.gene)))


def _parse_drug_response(
    path: Path, name: str, cell_lines: tuple[str, ...], response_unit: str
) -> tuple[DrugResponseRecord, ...]:
    known = set(cell_lines)
    rows = _read_tsv(path, name, DRUG_COLUMNS)
    records: list[DrugResponseRecord] = []
    seen: set[tuple[str, str]] = set()
    for offset, cells in rows:
        if cells[0] not in known:
            _wrong("E-MAP-001", f"{name}[{offset}]/cell_line", "a declared cell line",
                   cells[0], remedy="Response rows without a cell line are rejected.")
        unit = cells[3]
        if unit != response_unit:
            if unit not in RESPONSE_UNITS:
                _wrong(
                    "E-UNIT-001", f"{name}[{offset}]/unit", sorted(RESPONSE_UNITS), unit,
                    remedy="PRISM-style relative viability only; no absolute IC50 field.",
                )
            _wrong("E-UNIT-001", f"{name}[{offset}]/unit", response_unit, unit)
        record = DrugResponseRecord(
            cell_line=cells[0],
            drug=_text(cells[1], f"{name}[{offset}]/drug", pattern=_DRUG,
                       expected="a lower-case drug name"),
            response_value=_float_token(cells[2], f"{name}[{offset}]/response_value"),
            unit=unit,
        )
        key = (record.cell_line, record.drug)
        if key in seen:
            _wrong("E-SCHEMA-001", f"{name}[{offset}]",
                   "a unique (cell_line, drug) row", list(key))
        seen.add(key)
        records.append(record)
    return tuple(sorted(records, key=lambda record: (record.cell_line, record.drug)))


_CLAIM_KEYS = frozenset(
    {
        "claim_id",
        "biomarker_gene",
        "alteration_kind",
        "alteration_detail",
        "drug",
        "drug_class",
        "expected_direction",
        "data_view",
        "tissue_scope",
        "pmid",
        "evidence_status",
        "role",
        "mapped",
        "mapping_note",
    }
)


def _parse_claims(path: Path, name: str) -> tuple[ClaimRecord, ...]:
    payload = _read_json(path, name)
    document = _mapping(payload, name, frozenset({"schema", "claims"}))
    if document["schema"] != CLAIMS_SCHEMA:
        _wrong("E-SCHEMA-001", f"{name}/schema", CLAIMS_SCHEMA, document["schema"])
    entries = _sequence(document["claims"], f"{name}/claims", minimum=1)
    claims: list[ClaimRecord] = []
    seen: set[str] = set()
    for index, entry in enumerate(entries):
        item = _mapping(entry, f"{name}/claims[{index}]", _CLAIM_KEYS)
        scope = _sequence(item["tissue_scope"], f"{name}/claims[{index}]/tissue_scope",
                          minimum=1)
        claim = ClaimRecord(
            claim_id=item["claim_id"],
            biomarker_gene=item["biomarker_gene"],
            alteration_kind=item["alteration_kind"],
            alteration_detail=item["alteration_detail"],
            drug=item["drug"],
            drug_class=item["drug_class"],
            expected_direction=item["expected_direction"],
            data_view=item["data_view"],
            tissue_scope=tuple(scope),
            pmid=item["pmid"],
            evidence_status=item["evidence_status"],
            role=item["role"],
            mapped=item["mapped"],
            mapping_note=item["mapping_note"],
        )
        if claim.claim_id in seen:
            _wrong("E-CLAIM-001", f"{name}/claims[{index}]/claim_id",
                   "a unique claim identifier", claim.claim_id)
        seen.add(claim.claim_id)
        claims.append(claim)
    return tuple(sorted(claims, key=lambda claim: claim.claim_id))


# ---------------------------------------------------------------------------
# Dataset assembly and coverage


def _cn_genes(dataset: MultiOmicsDataset) -> tuple[str, ...]:
    present = {record.gene for record in dataset.cn}
    return tuple(gene for gene in CN_FOCUS_GENES if gene in present)


def _dataset_counts(dataset: MultiOmicsDataset) -> dict[str, int]:
    cn_genes = _cn_genes(dataset)
    cn_pairs = {
        (record.cell_line, record.gene): record.copy_number
        for record in dataset.cn
        if record.gene in set(cn_genes)
    }
    cn_missing = sum(
        1
        for model_id in dataset.cell_line_ids
        for gene in cn_genes
        if cn_pairs.get((model_id, gene)) is None
    )
    hotspot_rows = sum(1 for record in dataset.mutations if record.hotspot)
    return {
        "cell_lines": len(dataset.cell_lines),
        "tissues": len(dataset.tissues),
        "lineages": len(dataset.lineages),
        "genes_rna": len(dataset.rna.genes),
        "rna_cells": int(dataset.rna.values.size),
        "rna_missing": dataset.rna.missing_count,
        "mutation_rows": len(dataset.mutations),
        "hotspot_rows": hotspot_rows,
        "non_hotspot_rows": len(dataset.mutations) - hotspot_rows,
        "hotspot_genes": len(HOTSPOT_GENES),
        "cn_rows": len(dataset.cn),
        "cn_genes": len(cn_genes),
        "cn_cells": len(dataset.cell_line_ids) * len(cn_genes),
        "cn_missing": cn_missing,
        "drug_response_rows": len(dataset.drug_response),
        "drug_response_missing": sum(
            1 for record in dataset.drug_response if record.response_value is None
        ),
        "drugs": len(dataset.drugs),
        "claims": len(dataset.claims),
        "claims_mapped": sum(1 for claim in dataset.claims if claim.mapped),
        "claims_unmapped": sum(1 for claim in dataset.claims if not claim.mapped),
    }


def _build_dataset(
    *,
    fixture_id: str,
    version: str,
    source_kind: str,
    cell_lines: tuple[CellLineProfile, ...],
    rna: ExpressionMatrix,
    mutations: tuple[MutationRecord, ...],
    cn: tuple[CopyNumberRecord, ...],
    drug_response: tuple[DrugResponseRecord, ...],
    claims: tuple[ClaimRecord, ...],
    response_unit: str,
    response_direction: str,
    license_id: str,
    license_uri: str,
    attribution: str,
    fixture_manifest_digest: str = "",
) -> MultiOmicsDataset:
    return MultiOmicsDataset(
        schema=DATASET_SCHEMA,
        fixture_id=fixture_id,
        version=version,
        source_kind=source_kind,
        cell_lines=cell_lines,
        rna=rna,
        mutations=mutations,
        cn=cn,
        drug_response=drug_response,
        claims=claims,
        response_unit=response_unit,
        response_direction=response_direction,
        license_id=license_id,
        license_uri=license_uri,
        attribution=attribution,
        network_access=False,
        rppa_included=False,
        fixture_manifest_digest=fixture_manifest_digest,
    )


def coverage_report(dataset: MultiOmicsDataset) -> CoverageReport:
    """Return a deterministic alignment/coverage/missingness report."""

    if not isinstance(dataset, MultiOmicsDataset):
        _wrong("E-SCHEMA-001", "coverage/dataset", "a MultiOmicsDataset",
               type(dataset).__name__)
    ids = dataset.cell_line_ids
    profiles = dataset.cell_line_map
    hotspot_genes = HOTSPOT_GENES
    cn_genes = _cn_genes(dataset)
    rna_missing_by_line = np.isnan(dataset.rna.values).sum(axis=0)
    observed_by_line = np.isnan(dataset.rna.values).sum(axis=0)
    rna_observed = len(dataset.rna.genes) - observed_by_line
    cn_missing_by_line: dict[str, int] = {model_id: 0 for model_id in ids}
    cn_observed_by_line: dict[str, int] = {model_id: 0 for model_id in ids}
    cn_known = {
        (record.cell_line, record.gene): record.copy_number is not None
        for record in dataset.cn
        if record.gene in set(cn_genes)
    }
    for model_id in ids:
        observed = sum(1 for gene in cn_genes if cn_known.get((model_id, gene)))
        cn_observed_by_line[model_id] = observed
        cn_missing_by_line[model_id] = len(cn_genes) - observed
    response_by_line = {model_id: [0, 0] for model_id in ids}
    for record in dataset.drug_response:
        response_by_line[record.cell_line][0] += 1
        if record.response_value is not None:
            response_by_line[record.cell_line][1] += 1
    hotspots = dataset.hotspots_by_cell_line()

    view_coverage = [
        ViewCoverage(
            view="rna",
            cell_lines_total=len(ids),
            cell_lines_with_any_observed=sum(
                1 for model_id in ids if rna_observed[ids.index(model_id)] > 0
            ),
            cell_lines_missing=sum(
                1 for model_id in ids if rna_observed[ids.index(model_id)] == 0
            ),
            cells=len(dataset.rna.genes) * len(ids),
            observed=int(dataset.rna.values.size - dataset.rna.missing_count),
            missing=dataset.rna.missing_count,
            missing_fraction=(
                dataset.rna.missing_count / dataset.rna.values.size
                if dataset.rna.values.size
                else 0.0
            ),
            note="NaN cells are not reported; no zero fill",
        ),
        ViewCoverage(
            view="mutation",
            cell_lines_total=len(ids),
            cell_lines_with_any_observed=len(ids),
            cell_lines_missing=0,
            cells=len(ids) * len(hotspot_genes),
            observed=len(ids) * len(hotspot_genes),
            missing=0,
            missing_fraction=0.0,
            note=(
                "structural binary matrix; absent row means "
                f"{MUTATION_ABSENCE_SEMANTICS}, not a missing value"
            ),
        ),
        ViewCoverage(
            view="cn",
            cell_lines_total=len(ids),
            cell_lines_with_any_observed=sum(
                1 for model_id in ids if cn_observed_by_line[model_id] > 0
            ),
            cell_lines_missing=sum(
                1 for model_id in ids if cn_observed_by_line[model_id] == 0
            ),
            cells=len(ids) * len(cn_genes),
            observed=sum(cn_observed_by_line.values()),
            missing=sum(cn_missing_by_line.values()),
            missing_fraction=(
                sum(cn_missing_by_line.values()) / (len(ids) * len(cn_genes))
                if ids and cn_genes
                else 0.0
            ),
            note="pre-registered gene-level focus set; missing values stay NaN",
        ),
        ViewCoverage(
            view="tissue_baseline",
            cell_lines_total=len(ids),
            cell_lines_with_any_observed=len(ids),
            cell_lines_missing=0,
            cells=len(ids) * len(dataset.tissues),
            observed=len(ids) * len(dataset.tissues),
            missing=0,
            missing_fraction=0.0,
            note="tissue one-hot confounder baseline; structural zeros only",
        ),
    ]

    drug_rows: dict[str, list[int]] = {drug: [0, 0] for drug in dataset.drugs}
    drug_cell_lines: dict[str, set[str]] = {drug: set() for drug in dataset.drugs}
    response_observed = 0
    for record in dataset.drug_response:
        drug_rows[record.drug][0] += 1
        drug_cell_lines[record.drug].add(record.cell_line)
        if record.response_value is not None:
            drug_rows[record.drug][1] += 1
            response_observed += 1
    drug_coverage = tuple(
        DrugCoverage(
            drug=drug,
            rows=drug_rows[drug][0],
            observed=drug_rows[drug][1],
            missing=drug_rows[drug][0] - drug_rows[drug][1],
            cell_lines=len(drug_cell_lines[drug]),
        )
        for drug in dataset.drugs
    )

    claims_by_role: dict[str, int] = {}
    for claim in dataset.claims:
        claims_by_role[claim.role] = claims_by_role.get(claim.role, 0) + 1

    per_cell_line = tuple(
        CellLineCoverage(
            model_id=model_id,
            tissue=profiles[model_id].tissue,
            rna_observed=int(rna_observed[index]),
            rna_missing=int(rna_missing_by_line[index]),
            cn_observed=cn_observed_by_line[model_id],
            cn_missing=cn_missing_by_line[model_id],
            hotspot_genes=len(hotspots[model_id]),
            response_rows=response_by_line[model_id][0],
            response_observed=response_by_line[model_id][1],
        )
        for index, model_id in enumerate(ids)
    )

    tissue_counts: dict[str, int] = {}
    lineage_counts: dict[str, int] = {}
    for profile in dataset.cell_lines:
        tissue_counts[profile.tissue] = tissue_counts.get(profile.tissue, 0) + 1
        lineage_counts[profile.lineage] = lineage_counts.get(profile.lineage, 0) + 1

    return CoverageReport(
        schema=COVERAGE_SCHEMA,
        dataset_digest=dataset.content_digest,
        cell_lines=len(ids),
        tissues=tuple(sorted(tissue_counts.items())),
        lineages=tuple(sorted(lineage_counts.items())),
        genes_rna=len(dataset.rna.genes),
        hotspot_genes=hotspot_genes,
        cn_genes=cn_genes,
        view_coverage=tuple(view_coverage),
        drug_count=len(dataset.drugs),
        drug_coverage=drug_coverage,
        response_rows=len(dataset.drug_response),
        response_observed=response_observed,
        response_missing=len(dataset.drug_response) - response_observed,
        response_unit=dataset.response_unit,
        response_direction=dataset.response_direction,
        claims_total=len(dataset.claims),
        claims_mapped=sum(1 for claim in dataset.claims if claim.mapped),
        claims_unmapped=sum(1 for claim in dataset.claims if not claim.mapped),
        claims_by_role=tuple(sorted(claims_by_role.items())),
        per_cell_line=per_cell_line,
    )


# ---------------------------------------------------------------------------
# Feature views


def _training_selection(
    dataset: MultiOmicsDataset,
    training_cell_lines: tuple[str, ...] | None,
    n_top_genes: int,
    min_observed_fraction: float,
) -> GeneSelection:
    ids = dataset.cell_line_ids
    if training_cell_lines is None:
        training = ids
        scope = "all_cell_lines"
    else:
        unknown = set(training_cell_lines) - set(ids)
        if unknown:
            _wrong("E-MAP-001", "views/training_cell_lines", "declared cell lines",
                   sorted(unknown))
        if len(training_cell_lines) < 2:
            _wrong(
                "E-NUM-001", "views/training_cell_lines",
                "at least 2 training cell lines for a variance-based selection",
                len(training_cell_lines),
                remedy="A fold with fewer than two cell lines cannot select genes.",
            )
        training = tuple(sorted(training_cell_lines))
        scope = "training_fold"
    positions = [ids.index(model_id) for model_id in training]
    values = dataset.rna.values[:, positions]
    observed = np.isfinite(values)
    observed_count = observed.sum(axis=1)
    variances: list[tuple[str, float]] = []
    excluded: list[tuple[str, int]] = []
    for row, gene in enumerate(dataset.rna.genes):
        count = int(observed_count[row])
        if count < 2 or count / len(training) < min_observed_fraction:
            excluded.append((gene, count))
            continue
        column = values[row][observed[row]]
        variances.append((gene, float(np.var(column, ddof=0))))
    if not variances:
        _wrong(
            "E-NUM-001", "views/rna",
            "at least one gene observed in the declared training cell lines", 0,
            remedy="Check the missingness of the RNA view before selecting genes.",
        )
    variances.sort(key=lambda item: (-item[1], item[0]))
    eligible = tuple(gene for gene, _ in variances)
    selected = eligible[:n_top_genes]
    return GeneSelection(
        n_top_genes=n_top_genes,
        min_observed_fraction=min_observed_fraction,
        training_cell_lines=training,
        selection_scope=scope,
        eligible_genes=eligible,
        selected_genes=selected,
        variances=tuple(variances),
        excluded_low_observed=tuple(excluded),
    )


def _rna_view(
    dataset: MultiOmicsDataset, selection: GeneSelection
) -> FeatureView:
    genes = selection.selected_genes
    index = {gene: position for position, gene in enumerate(dataset.rna.genes)}
    values = dataset.rna.values[[index[gene] for gene in genes], :].T.copy()
    return FeatureView(
        name="rna",
        cell_lines=dataset.cell_line_ids,
        features=genes,
        values=values,
        selection={
            "gene_selection": selection.to_dict(),
            "fold_safe": selection.selection_scope == "training_fold",
            "note": "top-variable genes; variance uses training cell lines only",
        },
    )


def _mutation_view(dataset: MultiOmicsDataset) -> FeatureView:
    ids = dataset.cell_line_ids
    hotspots = dataset.hotspots_by_cell_line()
    values = np.zeros((len(ids), len(HOTSPOT_GENES)), dtype=np.float64)
    line_index = {model_id: position for position, model_id in enumerate(ids)}
    for model_id, genes in hotspots.items():
        for gene in genes:
            values[line_index[model_id], HOTSPOT_GENES.index(gene)] = 1.0
    return FeatureView(
        name="mutation",
        cell_lines=ids,
        features=HOTSPOT_GENES,
        values=values,
        selection={
            "hotspot_registry": {gene: list(variants) for gene, variants in (
                HOTSPOT_REGISTRY.items()
            )},
            "absence_semantics": MUTATION_ABSENCE_SEMANTICS,
            "note": "binary pre-registered hotspot matrix; fixed before any fold",
        },
    )


def _cn_view(dataset: MultiOmicsDataset) -> FeatureView:
    genes, values = dataset.cn_matrix()
    if not genes:
        _wrong(
            "E-MAP-001", "views/cn",
            "at least one pre-registered CN focus gene in the CN table", 0,
            remedy="A CN view requires the declared CN focus genes; do not widen the set.",
        )
    return FeatureView(
        name="cn",
        cell_lines=dataset.cell_line_ids,
        features=genes,
        values=values,
        selection={
            "cn_focus_genes": list(CN_FOCUS_GENES),
            "cn_unit": CN_UNIT,
            "note": "gene-level copy-number calls; missing stays NaN",
        },
    )


def _tissue_baseline_view(dataset: MultiOmicsDataset) -> FeatureView:
    tissues = dataset.tissues
    profiles = dataset.cell_line_map
    values = np.zeros((len(dataset.cell_line_ids), len(tissues)), dtype=np.float64)
    index = {tissue: position for position, tissue in enumerate(tissues)}
    for row, model_id in enumerate(dataset.cell_line_ids):
        values[row, index[profiles[model_id].tissue]] = 1.0
    return FeatureView(
        name="tissue_baseline",
        cell_lines=dataset.cell_line_ids,
        features=tissues,
        values=values,
        selection={
            "categories": list(tissues),
            "note": "tissue one-hot confounder baseline; no lineage encoding",
        },
    )


def _combined_view(
    dataset: MultiOmicsDataset,
    rna: FeatureView,
    mutation: FeatureView,
    cn: FeatureView,
) -> FeatureView:
    values = np.hstack([rna.values, mutation.values, cn.values])
    features = tuple(
        [f"rna:{gene}" for gene in rna.features]
        + [f"mutation:{gene}" for gene in mutation.features]
        + [f"cn:{gene}" for gene in cn.features]
    )
    return FeatureView(
        name="combined",
        cell_lines=dataset.cell_line_ids,
        features=features,
        values=values,
        selection={
            "components": ["rna", "mutation", "cn"],
            "component_sizes": {
                "rna": len(rna.features),
                "mutation": len(mutation.features),
                "cn": len(cn.features),
            },
            "note": "column-wise concatenation; NaN missingness is preserved",
        },
    )


def build_views(
    dataset: MultiOmicsDataset,
    training_cell_lines: Sequence[str] | None = None,
    *,
    n_top_genes: int = DEFAULT_N_TOP_GENES,
    min_observed_fraction: float = DEFAULT_MIN_OBSERVED_FRACTION,
    views: Sequence[str] = VIEW_NAMES,
) -> FeatureViews:
    """Build design §4 views; RNA selection uses ``training_cell_lines`` only.

    ``training_cell_lines=None`` selects genes on all cell lines and marks the
    result ``fold_safe=False``.  A fold-safe pipeline must pass the split's
    training cell lines for every fold; standardisation/imputation is still the
    model layer's train-fold-only responsibility.
    """

    if not isinstance(dataset, MultiOmicsDataset):
        _wrong("E-SCHEMA-001", "views/dataset", "a MultiOmicsDataset",
               type(dataset).__name__)
    _integer(n_top_genes, "views/n_top_genes", minimum=1)
    if not isinstance(min_observed_fraction, (int, float)) or isinstance(
        min_observed_fraction, bool
    ):
        _wrong("E-SCHEMA-001", "views/min_observed_fraction", "a real number",
               min_observed_fraction)
    fraction = float(min_observed_fraction)
    if not math.isfinite(fraction) or not 0.0 < fraction <= 1.0:
        _wrong("E-NUM-001", "views/min_observed_fraction", "a value in (0, 1]", fraction)
    requested = tuple(views)
    if not requested:
        _wrong("E-SCHEMA-001", "views/views", "at least one view name", ())
    if len(set(requested)) != len(requested):
        _wrong("E-SCHEMA-001", "views/views", "unique view names", requested)
    unknown_views = set(requested) - set(VIEW_NAMES)
    if unknown_views:
        _wrong("E-SCHEMA-001", "views/views", f"view names among {list(VIEW_NAMES)}",
               sorted(unknown_views),
               remedy="RPPA/protein views are not part of Stage M phase 1.")
    selection = _training_selection(
        dataset, None if training_cell_lines is None else tuple(training_cell_lines),
        n_top_genes, fraction,
    )
    rna = _rna_view(dataset, selection)
    mutation = _mutation_view(dataset)
    cn = _cn_view(dataset)
    builders: dict[str, FeatureView] = {
        "rna": rna,
        "mutation": mutation,
        "cn": cn,
        "combined": _combined_view(dataset, rna, mutation, cn),
        "tissue_baseline": _tissue_baseline_view(dataset),
    }
    return FeatureViews(
        schema=VIEWS_SCHEMA,
        dataset_digest=dataset.content_digest,
        cell_lines=dataset.cell_line_ids,
        training_cell_lines=selection.training_cell_lines
        if selection.selection_scope == "training_fold"
        else None,
        fold_safe=selection.selection_scope == "training_fold",
        n_top_genes=n_top_genes,
        min_observed_fraction=fraction,
        view_names=requested,
        views={name: builders[name] for name in requested},
    )


# ---------------------------------------------------------------------------
# Cell-line-grouped, tissue-stratified splits


def _rank_key(seed: int, model_id: str) -> str:
    return hashlib.sha256(f"{seed}:{model_id}".encode("utf-8")).hexdigest()


def _response_row_indices(
    dataset: MultiOmicsDataset, cell_lines: Iterable[str]
) -> tuple[int, ...]:
    selected = set(cell_lines)
    return tuple(
        index
        for index, record in enumerate(dataset.drug_response)
        if record.cell_line in selected
    )


def _fold(
    dataset: MultiOmicsDataset,
    index: int,
    training_cell_lines: tuple[str, ...],
    holdout_cell_lines: tuple[str, ...],
) -> GroupFold:
    profiles = dataset.cell_line_map
    holdout_counts: dict[str, int] = {}
    for model_id in holdout_cell_lines:
        tissue = profiles[model_id].tissue
        holdout_counts[tissue] = holdout_counts.get(tissue, 0) + 1
    return GroupFold(
        index=index,
        training_cell_lines=tuple(sorted(training_cell_lines)),
        holdout_cell_lines=tuple(sorted(holdout_cell_lines)),
        training_response_rows=_response_row_indices(dataset, training_cell_lines),
        holdout_response_rows=_response_row_indices(dataset, holdout_cell_lines),
        training_tissues=tuple(sorted({profiles[model_id].tissue
                                       for model_id in training_cell_lines})),
        holdout_tissues=tuple(sorted({profiles[model_id].tissue
                                      for model_id in holdout_cell_lines})),
        holdout_tissue_counts=tuple(sorted(holdout_counts.items())),
    )


def group_splits(
    dataset: MultiOmicsDataset,
    *,
    scheme: str = "holdout",
    n_folds: int = DEFAULT_N_FOLDS,
    holdout_fraction: float = DEFAULT_HOLDOUT_FRACTION,
    seed: int = 0,
    stratify_tissue: bool = True,
) -> SplitPlan:
    """Return a deterministic cell-line-grouped split plan.

    ``holdout`` produces one train/holdout fold; ``kfold`` produces
    ``n_folds`` grouped folds.  Allocation is stratified by tissue when
    ``stratify_tissue`` is set (a singleton tissue stays in the training side of
    the holdout scheme and is reported, never randomly assigned to both sides).
    All drugs of one cell line always land on the same side.
    """

    if not isinstance(dataset, MultiOmicsDataset):
        _wrong("E-SCHEMA-001", "splits/dataset", "a MultiOmicsDataset",
               type(dataset).__name__)
    if scheme not in {"holdout", "kfold"}:
        _wrong("E-SPLIT-001", "splits/scheme", ["holdout", "kfold"], scheme)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        _wrong("E-SCHEMA-001", "splits/seed", "a non-negative integer seed", seed)
    if isinstance(n_folds, bool) or not isinstance(n_folds, int):
        _wrong("E-SCHEMA-001", "splits/n_folds", "an integer", n_folds)
    profiles = dataset.cell_line_map
    ids = dataset.cell_line_ids
    grouped: dict[str, list[str]] = {}
    for model_id in ids:
        grouped.setdefault(profiles[model_id].tissue, []).append(model_id)
    for tissue in grouped:
        grouped[tissue].sort(key=lambda model_id: _rank_key(seed, model_id))
    tissues = tuple(sorted(grouped))

    if scheme == "holdout":
        if not isinstance(holdout_fraction, (int, float)) or isinstance(
            holdout_fraction, bool
        ):
            _wrong("E-SCHEMA-001", "splits/holdout_fraction", "a real number",
                   holdout_fraction)
        fraction = float(holdout_fraction)
        if not math.isfinite(fraction) or not 0.0 < fraction < 1.0:
            _wrong("E-NUM-001", "splits/holdout_fraction", "a value in (0, 1)", fraction)
        holdout: list[str] = []
        training: list[str] = []
        for tissue in tissues:
            members = grouped[tissue]
            if len(members) == 1:
                training.extend(members)
                continue
            count = max(1, int(round(fraction * len(members))))
            count = min(count, len(members) - 1)
            if stratify_tissue:
                holdout.extend(members[:count])
                training.extend(members[count:])
            else:
                training.extend(members[: len(members) - count])
                holdout.extend(members[len(members) - count:])
        if not holdout:
            _wrong(
                "E-SPLIT-001", "splits/holdout",
                "at least one holdout cell line", 0,
                remedy="A grouped split cannot hold out a singleton tissue; add cell lines.",
            )
        folds = (_fold(dataset, 0, tuple(training), tuple(holdout)),)
        plan = SplitPlan(
            schema=SPLIT_SCHEMA,
            dataset_digest=dataset.content_digest,
            scheme="holdout",
            seed=seed,
            n_folds=1,
            stratify_tissue=bool(stratify_tissue),
            cell_lines=ids,
            folds=folds,
        )
    else:
        if n_folds < 2:
            _wrong("E-SPLIT-001", "splits/n_folds", "at least 2 folds for kfold", n_folds)
        if n_folds > len(ids):
            _wrong("E-SPLIT-001", "splits/n_folds",
                   f"at most one fold per cell line ({len(ids)})", n_folds)
        assignment: dict[str, int] = {}
        for tissue in tissues:
            for position, model_id in enumerate(grouped[tissue]):
                assignment[model_id] = position % n_folds
        folds = []
        for index in range(n_folds):
            holdout_lines = tuple(
                model_id for model_id in ids if assignment[model_id] == index
            )
            training_lines = tuple(
                model_id for model_id in ids if assignment[model_id] != index
            )
            if not holdout_lines:
                _wrong(
                    "E-SPLIT-001", f"splits/folds/{index}",
                    "a non-empty holdout fold", 0,
                    remedy="Reduce the fold count or add cell lines.",
                )
            folds.append(_fold(dataset, index, training_lines, holdout_lines))
        plan = SplitPlan(
            schema=SPLIT_SCHEMA,
            dataset_digest=dataset.content_digest,
            scheme="kfold",
            seed=seed,
            n_folds=n_folds,
            stratify_tissue=bool(stratify_tissue),
            cell_lines=ids,
            folds=tuple(folds),
        )
    issues = check_split_leakage(dataset, plan)
    if issues:
        _wrong(
            "E-SPLIT-001", "splits", "a leakage-free grouped split plan", list(issues),
            remedy="Grouped splits keep every drug of one cell line on one side.",
        )
    return plan


def check_split_leakage(
    dataset: MultiOmicsDataset, plan: SplitPlan
) -> tuple[str, ...]:
    """Return stable leakage issue strings; an empty tuple means clean."""

    if not isinstance(dataset, MultiOmicsDataset):
        _wrong("E-SCHEMA-001", "splits/dataset", "a MultiOmicsDataset",
               type(dataset).__name__)
    if not isinstance(plan, SplitPlan):
        _wrong("E-SCHEMA-001", "splits/plan", "a SplitPlan", type(plan).__name__)
    issues: list[str] = []
    if plan.dataset_digest != dataset.content_digest:
        issues.append("dataset_digest_mismatch")
    if plan.cell_lines != dataset.cell_line_ids:
        issues.append("cell_line_set_mismatch")
    known = set(dataset.cell_line_ids)
    row_cell_line = tuple(record.cell_line for record in dataset.drug_response)
    all_rows = set(range(len(row_cell_line)))
    holdout_by_fold: dict[int, set[int]] = {}
    for fold in plan.folds:
        prefix = f"fold_{fold.index}"
        if set(fold.training_cell_lines) & set(fold.holdout_cell_lines):
            issues.append(f"{prefix}:cell_line_overlap")
        unknown = (set(fold.training_cell_lines) | set(fold.holdout_cell_lines)) - known
        if unknown:
            issues.append(f"{prefix}:unknown_cell_lines:{','.join(sorted(unknown))}")
        expected_training_cell_lines = known - set(fold.holdout_cell_lines)
        if set(fold.training_cell_lines) != expected_training_cell_lines:
            issues.append(f"{prefix}:training_side_not_complementary")
        for row in fold.training_response_rows:
            if row not in all_rows:
                issues.append(f"{prefix}:training_row_out_of_range:{row}")
            elif row_cell_line[row] not in set(fold.training_cell_lines):
                issues.append(f"{prefix}:training_row_cell_line_not_on_training_side:{row}")
        for row in fold.holdout_response_rows:
            if row not in all_rows:
                issues.append(f"{prefix}:holdout_row_out_of_range:{row}")
            elif row_cell_line[row] not in set(fold.holdout_cell_lines):
                issues.append(f"{prefix}:holdout_row_cell_line_not_on_holdout_side:{row}")
        expected_training_rows = {
            row for row, cell_line in enumerate(row_cell_line)
            if cell_line in set(fold.training_cell_lines)
        }
        if set(fold.training_response_rows) != expected_training_rows:
            issues.append(f"{prefix}:training_response_rows_not_exact")
        expected_holdout_rows = {
            row for row, cell_line in enumerate(row_cell_line)
            if cell_line in set(fold.holdout_cell_lines)
        }
        if set(fold.holdout_response_rows) != expected_holdout_rows:
            issues.append(f"{prefix}:holdout_response_rows_not_exact")
        holdout_by_fold[fold.index] = set(fold.holdout_response_rows)
    if plan.scheme == "kfold":
        counted: list[int] = []
        for rows in holdout_by_fold.values():
            counted.extend(rows)
        if sorted(counted) != sorted(all_rows):
            issues.append("kfold:holdout_rows_do_not_partition_all_rows")
    else:
        fold = plan.folds[0]
        if set(fold.training_response_rows) | set(fold.holdout_response_rows) != all_rows:
            issues.append("holdout:response_rows_do_not_cover_all_rows")
    return tuple(issues)


# ---------------------------------------------------------------------------
# Synthetic fixture writer (deterministic; self-authored CC0)


def _synthetic_gene_set() -> tuple[str, ...]:
    return tuple(
        sorted(
            {
                "ACTB", "AKT1", "ALK", "APC", "AR", "BRAF", "BRCA1", "BRCA2",
                "CCND1", "CDKN2A", "EGFR", "ERBB2", "ESR1", "FGFR1", "FOXA1",
                "GATA3", "IDH1", "JAK2", "KIT", "KRAS", "MAP2K1", "MDM2", "MET",
                "MTOR", "MYC", "NRAS", "PDGFRA", "PIK3CA", "PTEN", "RB1",
                "RPLP0", "SMAD4", "STAT3", "TP53",
            }
        )
    )


_TISSUE_SPECS: tuple[tuple[str, str, int], ...] = (
    ("lung", "NSCLC", 5),
    ("skin", "melanoma", 5),
    ("colorectal", "CRC", 4),
    ("breast", "TNBC", 2),
    ("breast", "ER+", 2),
    ("pancreas", "PDAC", 3),
    ("ovary", "HGSOC", 3),
)

_TISSUE_PROGRAMS: Mapping[str, Mapping[str, float]] = MappingProxyType(
    {
        "lung": {"EGFR": 0.8, "KRAS": 0.6},
        "skin": {"KIT": 1.6, "BRAF": 0.5},
        "colorectal": {"APC": -1.2, "SMAD4": -0.8},
        "breast": {"ESR1": 1.4, "GATA3": 1.2, "FOXA1": 1.1},
        "pancreas": {"KRAS": 1.0, "SMAD4": -0.9},
        "ovary": {"BRCA1": -0.7},
    }
)

_SYNTHETIC_DRUGS: tuple[str, ...] = (
    "crizotinib",
    "dabrafenib",
    "erlotinib",
    "lapatinib",
    "trametinib",
    "vemurafenib",
)

_DRUG_BASE: Mapping[str, float] = MappingProxyType(
    {
        "crizotinib": 0.08,
        "dabrafenib": 0.25,
        "erlotinib": 0.18,
        "lapatinib": 0.12,
        "trametinib": 0.10,
        "vemurafenib": 0.20,
    }
)


def _synthetic_missing(label: str, modulus: int) -> bool:
    return int(hashlib.sha256(label.encode("utf-8")).hexdigest()[:8], 16) % modulus == 0


def _synthetic_cell_lines() -> tuple[CellLineProfile, ...]:
    profiles: list[CellLineProfile] = []
    counter = 0
    for tissue, lineage, count in _TISSUE_SPECS:
        code = {
            "lung": "LUNG",
            "skin": "SKIN",
            "colorectal": "CRC",
            "breast": "BRCA",
            "pancreas": "PANC",
            "ovary": "OV",
        }[tissue]
        for position in range(1, count + 1):
            counter += 1
            profiles.append(
                CellLineProfile(
                    model_id=f"MODEL-{counter:04d}",
                    name=f"SYN-{code}-{position:02d}",
                    tissue=tissue,
                    lineage=lineage,
                    ach=f"ACH-SYN-{counter:04d}",
                )
            )
    return tuple(sorted(profiles, key=lambda profile: profile.model_id))


def _synthetic_rna(
    cell_lines: tuple[CellLineProfile, ...], rng: np.random.Generator
) -> ExpressionMatrix:
    genes = _synthetic_gene_set()
    ids = tuple(profile.model_id for profile in cell_lines)
    base = rng.normal(6.0, 1.5, size=len(genes))
    offset = rng.normal(0.0, 0.4, size=len(ids))
    noise = rng.normal(0.0, 0.6, size=(len(genes), len(ids)))
    values = base[:, None] + offset[None, :] + noise
    gene_index = {gene: position for position, gene in enumerate(genes)}
    for column, profile in enumerate(cell_lines):
        for gene, effect in _TISSUE_PROGRAMS.get(profile.tissue, {}).items():
            if gene in gene_index:
                values[gene_index[gene], column] += effect
    for housekeeping in ("ACTB", "RPLP0"):
        values[gene_index[housekeeping], :] = 5.5
    for row, gene in enumerate(genes):
        for column, model_id in enumerate(ids):
            if _synthetic_missing(f"rna|{gene}|{model_id}", 43):
                values[row, column] = np.nan
    return ExpressionMatrix(genes=genes, model_ids=ids, values=values)


def _synthetic_cn(
    cell_lines: tuple[CellLineProfile, ...], rng: np.random.Generator
) -> tuple[CopyNumberRecord, ...]:
    choices = np.array([-2.0, -1.0, 0.0, 0.0, 0.0, 1.0, 2.0])
    records: list[CopyNumberRecord] = []
    profiles = {profile.model_id: profile for profile in cell_lines}
    ordered = tuple(profile.model_id for profile in cell_lines)
    overrides: dict[tuple[str, str], float] = {}
    for model_id in ordered:
        profile = profiles[model_id]
        if profile.tissue == "breast":
            overrides[(model_id, "ERBB2")] = 2.0
        if profile.tissue == "ovary" and profile.name.endswith("-01"):
            overrides[(model_id, "ERBB2")] = 2.0
    lung = [model_id for model_id in ordered if profiles[model_id].tissue == "lung"]
    colorectal = [m for m in ordered if profiles[m].tissue == "colorectal"]
    breast = [m for m in ordered if profiles[m].tissue == "breast"]
    pancreas = [m for m in ordered if profiles[m].tissue == "pancreas"]
    ovary = [m for m in ordered if profiles[m].tissue == "ovary"]
    overrides[(lung[0], "MET")] = 2.0
    overrides[(lung[3], "RB1")] = -2.0
    overrides[(colorectal[2], "MYC")] = 2.0
    overrides[(breast[3], "CCND1")] = 2.0
    overrides[(pancreas[1], "CDKN2A")] = -2.0
    overrides[(ovary[1], "PTEN")] = -2.0
    for model_id in ordered:
        for gene in CN_FOCUS_GENES:
            if _synthetic_missing(f"cn|{model_id}|{gene}", 37):
                value: float | None = None
            elif (model_id, gene) in overrides:
                value = overrides[(model_id, gene)]
            else:
                value = float(choices[int(rng.integers(0, len(choices)))])
            records.append(
                CopyNumberRecord(cell_line=model_id, gene=gene, copy_number=value)
            )
    return tuple(sorted(records, key=lambda record: (record.cell_line, record.gene)))


def _synthetic_mutations(
    cell_lines: tuple[CellLineProfile, ...]
) -> tuple[MutationRecord, ...]:
    by_tissue: dict[str, list[str]] = {}
    for profile in cell_lines:
        by_tissue.setdefault(profile.tissue, []).append(profile.model_id)
    for tissue in by_tissue:
        by_tissue[tissue].sort()
    skin = by_tissue["skin"]
    colorectal = by_tissue["colorectal"]
    lung = by_tissue["lung"]
    breast = by_tissue["breast"]
    pancreas = by_tissue["pancreas"]
    ovary = by_tissue["ovary"]
    rows: list[tuple[str, str, str, bool]] = []
    for model_id in skin:
        rows.append((model_id, "BRAF", "V600E", True))
    rows.append((skin[4], "MAP2K1", "K57N", True))
    rows.append((colorectal[0], "BRAF", "V600E", True))
    for model_id in colorectal:
        rows.append((model_id, "APC", "R1114*", False))
    rows.append((colorectal[1], "KRAS", "G12D", True))
    rows.append((colorectal[2], "NRAS", "Q61K", True))
    rows.append((colorectal[3], "PIK3CA", "H1047R", True))
    rows.append((lung[0], "EGFR", "L858R", True))
    rows.append((lung[1], "EGFR", "L858R", True))
    rows.append((lung[1], "EGFR", "T790M", True))
    for index in (0, 3, 4):
        rows.append((lung[index], "KRAS", "G12C", True))
    rows.append((lung[3], "BRAF", "G469A", False))
    rows.append((lung[4], "ALK", "EML4-ALK", False))
    rows.append((breast[0], "ERBB2", "S310F", True))
    rows.append((breast[1], "PIK3CA", "H1047R", True))
    rows.append((breast[2], "TP53", "R175H", True))
    rows.append((pancreas[0], "KRAS", "G12D", True))
    rows.append((pancreas[2], "KRAS", "G12D", True))
    rows.append((pancreas[1], "TP53", "R175H", True))
    rows.append((ovary[0], "KRAS", "G12V", True))
    rows.append((ovary[1], "TP53", "R175H", True))
    rows.append((ovary[2], "NRAS", "Q61K", True))
    rows.append((ovary[2], "PTEN", "R130Q", True))
    records = [
        MutationRecord(cell_line=model_id, gene=gene, variant=variant, hotspot=hotspot)
        for model_id, gene, variant, hotspot in rows
    ]
    return tuple(sorted(records, key=lambda record: (
        record.cell_line, record.gene, record.variant)))


def _synthetic_claims() -> tuple[ClaimRecord, ...]:
    claims = (
        ClaimRecord(
            claim_id="M-C01", biomarker_gene="BRAF", alteration_kind="hotspot_mutation",
            alteration_detail="V600E", drug="dabrafenib", drug_class="BRAF_inhibitor",
            expected_direction="sensitive", data_view="mutation",
            tissue_scope=("skin",), pmid="21639808", evidence_status="cited",
            role="primary_positive", mapped=True, mapping_note="",
        ),
        ClaimRecord(
            claim_id="M-C02", biomarker_gene="BRAF", alteration_kind="hotspot_mutation",
            alteration_detail="V600E", drug="trametinib", drug_class="MEK_inhibitor",
            expected_direction="sensitive", data_view="mutation",
            tissue_scope=("skin",), pmid=None,
            evidence_status="unverified_requires_m1_review", role="primary_positive",
            mapped=True, mapping_note="",
        ),
        ClaimRecord(
            claim_id="M-C03", biomarker_gene="EGFR", alteration_kind="activating_mutation",
            alteration_detail="kinase_domain", drug="erlotinib", drug_class="EGFR_TKI",
            expected_direction="sensitive", data_view="mutation",
            tissue_scope=("lung",), pmid="15118073", evidence_status="cited",
            role="primary_positive", mapped=True, mapping_note="",
        ),
        ClaimRecord(
            claim_id="M-C04", biomarker_gene="ERBB2", alteration_kind="amplification",
            alteration_detail="copy_number_gain", drug="lapatinib",
            drug_class="HER2_inhibitor", expected_direction="sensitive",
            data_view="cn", tissue_scope=("breast", "ovary"), pmid="11248153",
            evidence_status="cited", role="conditional_positive", mapped=True,
            mapping_note="",
        ),
        ClaimRecord(
            claim_id="M-C05", biomarker_gene="KRAS", alteration_kind="hotspot_mutation",
            alteration_detail="G12/G13", drug="trametinib", drug_class="MEK_inhibitor",
            expected_direction="resistant", data_view="mutation",
            tissue_scope=("lung", "colorectal", "pancreas", "ovary"), pmid="23714689",
            evidence_status="cited", role="negative_resistance", mapped=True,
            mapping_note="",
        ),
        ClaimRecord(
            claim_id="M-C06", biomarker_gene="ALK", alteration_kind="fusion",
            alteration_detail="EML4-ALK", drug="crizotinib", drug_class="ALK_inhibitor",
            expected_direction="sensitive", data_view="mutation",
            tissue_scope=("lung",), pmid="20979469", evidence_status="cited",
            role="conditional_positive", mapped=False,
            mapping_note=(
                "The fixture mutation table carries no fusion-call annotation; the "
                "pre-registered hotspot matrix cannot represent ALK fusions, so the "
                "claim stays UNADJUDICATED at M-2."
            ),
        ),
        ClaimRecord(
            claim_id="M-C07", biomarker_gene=None, alteration_kind="lineage",
            alteration_detail=None, drug=None, drug_class=None,
            expected_direction="non_specific", data_view="tissue_baseline",
            tissue_scope=("*",), pmid=None,
            evidence_status="pre_registered_negative_control", role="confounder",
            mapped=True, mapping_note="",
        ),
    )
    return tuple(sorted(claims, key=lambda claim: claim.claim_id))


def _synthetic_drug_response(
    cell_lines: tuple[CellLineProfile, ...],
    mutations: tuple[MutationRecord, ...],
    cn: tuple[CopyNumberRecord, ...],
    rng: np.random.Generator,
) -> tuple[DrugResponseRecord, ...]:
    ids = tuple(profile.model_id for profile in cell_lines)
    profiles = {profile.model_id: profile for profile in cell_lines}
    hotspot = {(record.cell_line, record.gene) for record in mutations if record.hotspot}
    fusion = {record.cell_line for record in mutations if record.variant == "EML4-ALK"}
    cn_values = {(record.cell_line, record.gene): record.copy_number for record in cn}
    records: list[DrugResponseRecord] = []
    for model_id in ids:
        tissue = profiles[model_id].tissue
        braf = (model_id, "BRAF") in hotspot
        egfr = (model_id, "EGFR") in hotspot
        kras = (model_id, "KRAS") in hotspot
        nras = (model_id, "NRAS") in hotspot
        erbb2_amp = (cn_values.get((model_id, "ERBB2")) or 0.0) >= 2.0
        alk = model_id in fusion
        for drug in _SYNTHETIC_DRUGS:
            value = _DRUG_BASE[drug] + rng.normal(0.0, 0.15)
            if drug in {"dabrafenib", "vemurafenib"}:
                if braf:
                    value -= 1.6
                if nras:
                    value += 0.55
            elif drug == "trametinib":
                if braf:
                    value -= 1.25
                if kras:
                    value += 0.85
                if nras:
                    value += 0.70
            elif drug == "erlotinib":
                if egfr:
                    value -= 1.30
            elif drug == "lapatinib":
                if erbb2_amp:
                    value -= 1.15
            elif drug == "crizotinib":
                if alk:
                    value -= 1.00
            if _synthetic_missing(f"response|{model_id}|{drug}", 17):
                response: float | None = None
            else:
                response = round(float(value), 6)
            records.append(
                DrugResponseRecord(
                    cell_line=model_id, drug=drug, response_value=response,
                    unit=RESPONSE_UNIT,
                )
            )
    return tuple(sorted(records, key=lambda record: (record.cell_line, record.drug)))


def _synthetic_tables() -> MultiOmicsDataset:
    rng = np.random.Generator(np.random.PCG64(SYNTHETIC_SEED))
    cell_lines = _synthetic_cell_lines()
    rna = _synthetic_rna(cell_lines, rng)
    mutations = _synthetic_mutations(cell_lines)
    cn = _synthetic_cn(cell_lines, rng)
    claims = _synthetic_claims()
    drug_response = _synthetic_drug_response(cell_lines, mutations, cn, rng)
    return _build_dataset(
        fixture_id=FIXTURE_ID,
        version=FIXTURE_VERSION,
        source_kind="synthetic",
        cell_lines=cell_lines,
        rna=rna,
        mutations=mutations,
        cn=cn,
        drug_response=drug_response,
        claims=claims,
        response_unit=RESPONSE_UNIT,
        response_direction=RESPONSE_DIRECTION,
        license_id=FIXTURE_LICENSE_ID,
        license_uri=FIXTURE_LICENSE_URI,
        attribution=FIXTURE_ATTRIBUTION,
    )


def _fixture_readme(counts: Mapping[str, int]) -> str:
    return (
        "# Stage M-2 synthetic cell-line multi-omics fixture\n"
        "\n"
        "This directory is a **self-authored, deterministic, CC0 1.0 synthetic\n"
        "fixture** for the Stage M-2 multi-omics loading, alignment, feature-view\n"
        "and split layer.  It contains **no DepMap, CCLE or PRISM data bytes**, no\n"
        "real cell-line measurements and no third-party tables; gene symbols,\n"
        "tissue labels and drug names are public nomenclature only.  The fixture is\n"
        "produced without any network access from the deterministic generator in\n"
        "`src/cytoweave/stage_m_data.py`.\n"
        "\n"
        "Contents: `cell_lines.tsv`, `rna.tsv`, `mutations.tsv`, `cn.tsv`,\n"
        "`drug_response.tsv`, `claims.json` (frozen pre-registered claims of\n"
        "`docs/design/stage-m-cell-state-multiomics.md` §3) and `manifest.json`,\n"
        "which records every member's role, schema, byte count, row count and\n"
        "SHA-256.  Missing values use the token `NA` and are never zero-filled;\n"
        "mutation absence means `not_called_mutated`.\n"
        "\n"
        f"Declared counts: {counts['cell_lines']} cell lines, "
        f"{counts['genes_rna']} RNA genes, {counts['mutation_rows']} mutation rows "
        f"({counts['hotspot_rows']} hotspot), {counts['cn_rows']} CN rows, "
        f"{counts['drug_response_rows']} response rows over {counts['drugs']} drugs, "
        f"{counts['claims']} claims ({counts['claims_unmapped']} unadjudicated).\n"
        "\n"
        "Regenerate or verify deterministically from the repository root:\n"
        "\n"
        "```bash\n"
        "PYTHONPATH=src python3 -c \"from cytoweave.stage_m_data import "
        "write_synthetic_fixture; write_synthetic_fixture("
        "'tests/fixtures/stage_m_data', force=True)\"\n"
        "PYTHONPATH=src python3 -m pytest -q tests/test_stage_m_data.py\n"
        "```\n"
        "\n"
        "A deliberate regeneration must update the pinned digests in\n"
        "`tests/test_stage_m_data.py` in the same change; the loader rejects silent\n"
        "byte drift.\n"
    )


def _fixture_member_payload(
    dataset: MultiOmicsDataset, members: Mapping[str, bytes]
) -> list[dict[str, Any]]:
    counts = _dataset_counts(dataset)
    columns_by_name: dict[str, list[str]] = {
        "cell_lines.tsv": list(CELL_LINE_COLUMNS),
        "rna.tsv": [RNA_INDEX_COLUMN, *dataset.cell_line_ids],
        "mutations.tsv": list(MUTATION_COLUMNS),
        "cn.tsv": list(CN_COLUMNS),
        "drug_response.tsv": list(DRUG_COLUMNS),
        "claims.json": ["schema", "claims"],
        "README.md": [],
    }
    rows_by_name: dict[str, int | None] = {
        "cell_lines.tsv": counts["cell_lines"],
        "rna.tsv": counts["genes_rna"],
        "mutations.tsv": counts["mutation_rows"],
        "cn.tsv": counts["cn_rows"],
        "drug_response.tsv": counts["drug_response_rows"],
        "claims.json": counts["claims"],
        "README.md": None,
    }
    schema_by_name: dict[str, str | None] = {
        name: TABLE_SCHEMAS.get(name) for name in columns_by_name
    }
    payload: list[dict[str, Any]] = []
    for name, role in _FIXTURE_MEMBERS:
        raw = members[name]
        payload.append(
            {
                "path": name,
                "role": role,
                "schema": schema_by_name[name],
                "bytes": len(raw),
                "sha256": _sha256_bytes(raw),
                "rows": rows_by_name[name],
                "columns": columns_by_name[name],
            }
        )
    return payload


def write_synthetic_fixture(
    destination: str | Path = FIXTURE_ROOT, *, force: bool = False
) -> Path:
    """Write the deterministic self-authored CC0 synthetic fixture.

    Returns the manifest path.  Existing non-empty destinations require
    ``force=True``; the committed fixture must only be regenerated together with
    an update of the pinned digests in ``tests/test_stage_m_data.py``.
    """

    target = Path(destination)
    if target.exists():
        if not target.is_dir():
            _wrong("E-SCHEMA-001", "fixture/destination", "a directory", str(target))
        existing = [item for item in target.iterdir()]
        if existing and not force:
            _wrong(
                "E-SCHEMA-001", "fixture/destination",
                "an empty directory or force=True", f"{len(existing)} existing members",
                remedy="Regenerating overwrites pinned fixture bytes; opt in explicitly.",
            )
    target.mkdir(parents=True, exist_ok=True)
    dataset = _synthetic_tables()
    counts = _dataset_counts(dataset)
    records = {
        "cell_lines.tsv": _tsv_bytes(
            CELL_LINE_COLUMNS,
            (
                (profile.model_id, profile.name, profile.tissue, profile.lineage, profile.ach)
                for profile in dataset.cell_lines
            ),
        ),
        "rna.tsv": _tsv_bytes(
            (RNA_INDEX_COLUMN, *dataset.cell_line_ids),
            (
                (
                    gene,
                    *(
                        "NA" if _json_float(value) is None else _format_float(float(value))
                        for value in dataset.rna.values[row]
                    ),
                )
                for row, gene in enumerate(dataset.rna.genes)
            ),
        ),
        "mutations.tsv": _tsv_bytes(
            MUTATION_COLUMNS,
            (
                (
                    record.cell_line,
                    record.gene,
                    record.variant,
                    "true" if record.hotspot else "false",
                )
                for record in dataset.mutations
            ),
        ),
        "cn.tsv": _tsv_bytes(
            CN_COLUMNS,
            (
                (
                    record.cell_line,
                    record.gene,
                    "NA" if record.copy_number is None else f"{record.copy_number:.1f}",
                )
                for record in dataset.cn
            ),
        ),
        "drug_response.tsv": _tsv_bytes(
            DRUG_COLUMNS,
            (
                (
                    record.cell_line,
                    record.drug,
                    "NA"
                    if record.response_value is None
                    else _format_float(record.response_value),
                    record.unit,
                )
                for record in dataset.drug_response
            ),
        ),
        "claims.json": _json_bytes(
            {
                "schema": CLAIMS_SCHEMA,
                "claims": [claim.to_dict() for claim in dataset.claims],
            }
        ),
    }
    # Write the data members first, then reload them through the exact loader
    # parsers: the manifest content digest must bind the *parsed* rounds, not an
    # in-memory intermediate, so writer and reader can never drift.
    for name in _REQUIRED_DATA_MEMBERS:
        (target / name).write_bytes(records[name])
    cell_lines, rna, mutations, cn, drug_response, claims = _load_tables(
        target, response_unit=RESPONSE_UNIT
    )
    parsed = _build_dataset(
        fixture_id=FIXTURE_ID,
        version=FIXTURE_VERSION,
        source_kind="synthetic",
        cell_lines=cell_lines,
        rna=rna,
        mutations=mutations,
        cn=cn,
        drug_response=drug_response,
        claims=claims,
        response_unit=RESPONSE_UNIT,
        response_direction=RESPONSE_DIRECTION,
        license_id=FIXTURE_LICENSE_ID,
        license_uri=FIXTURE_LICENSE_URI,
        attribution=FIXTURE_ATTRIBUTION,
    )
    counts = _dataset_counts(parsed)
    records["README.md"] = _fixture_readme(counts).encode("utf-8")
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
        "rppa_included": False,
        "source_kind": "synthetic",
        "semantics": {
            "missing_token": "NA",
            "zero_fill": False,
            "mutation_absence": MUTATION_ABSENCE_SEMANTICS,
            "cn_unit": CN_UNIT,
        },
        "response": {
            "unit": RESPONSE_UNIT,
            "direction": RESPONSE_DIRECTION,
            "scale": RESPONSE_SCALE,
            "absolute_ic50": False,
        },
        "content_digest": parsed.content_digest,
        "counts": counts,
        "files": _fixture_member_payload(parsed, records),
    }
    (target / "README.md").write_bytes(records["README.md"])
    (target / _MANIFEST_NAME).write_bytes(_json_bytes(manifest))
    return target / _MANIFEST_NAME


# ---------------------------------------------------------------------------
# Fixture / local loader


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
        "rppa_included",
        "source_kind",
        "semantics",
        "response",
        "counts",
        "content_digest",
        "files",
    }
)
_FIXTURE_FILE_KEYS = frozenset(
    {"path", "role", "schema", "bytes", "sha256", "rows", "columns"}
)
_FIXTURE_SEMANTICS_KEYS = frozenset(
    {"missing_token", "zero_fill", "mutation_absence", "cn_unit"}
)
_FIXTURE_RESPONSE_KEYS = frozenset({"unit", "direction", "scale", "absolute_ic50"})
_COUNT_KEYS = frozenset(
    {
        "cell_lines",
        "tissues",
        "lineages",
        "genes_rna",
        "rna_cells",
        "rna_missing",
        "mutation_rows",
        "hotspot_rows",
        "non_hotspot_rows",
        "hotspot_genes",
        "cn_rows",
        "cn_genes",
        "cn_cells",
        "cn_missing",
        "drug_response_rows",
        "drug_response_missing",
        "drugs",
        "claims",
        "claims_mapped",
        "claims_unmapped",
    }
)


def _safe_member_name(path: str, path_ref: str) -> str:
    text = _text(path, f"{path_ref}/files/path", expected="a flat member file name")
    if PurePosixPath(text).name != text or "/" in text or "\\" in text or text in {
        ".", ".."
    }:
        _wrong(
            "E-SCHEMA-001", f"{path_ref}/files/path", "a flat member file name", text,
            remedy="Subdirectories and path traversal are rejected.",
        )
    lowered = text.lower()
    if "rppa" in lowered or "protein" in lowered:
        _wrong(
            "E-SCHEMA-001", f"{path_ref}/files", "no RPPA/protein member", text,
            remedy="RPPA is not part of Stage M phase 1 (license is not inherited).",
        )
    return text


def _validate_fixture_manifest(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    manifest = _mapping(payload, _MANIFEST_NAME, _FIXTURE_MANIFEST_KEYS)
    if manifest["schema"] != FIXTURE_SCHEMA:
        _wrong("E-SCHEMA-001", f"{_MANIFEST_NAME}/schema", FIXTURE_SCHEMA,
               manifest["schema"])
    if manifest["fixture_id"] != FIXTURE_ID:
        _wrong("E-SCHEMA-001", f"{_MANIFEST_NAME}/fixture_id", FIXTURE_ID,
               manifest["fixture_id"])
    if manifest["fixture_version"] != FIXTURE_VERSION:
        _wrong("E-SCHEMA-001", f"{_MANIFEST_NAME}/fixture_version", FIXTURE_VERSION,
               manifest["fixture_version"])
    if not _DATE.fullmatch(str(manifest["created_at"])):
        _wrong("E-SCHEMA-001", f"{_MANIFEST_NAME}/created_at", "an ISO-8601 date",
               manifest["created_at"])
    if manifest["license"] != FIXTURE_LICENSE_ID:
        _wrong("E-SCHEMA-001", f"{_MANIFEST_NAME}/license", FIXTURE_LICENSE_ID,
               manifest["license"])
    if manifest["license_uri"] != FIXTURE_LICENSE_URI:
        _wrong("E-SCHEMA-001", f"{_MANIFEST_NAME}/license_uri", FIXTURE_LICENSE_URI,
               manifest["license_uri"])
    _text(manifest["attribution"], f"{_MANIFEST_NAME}/attribution",
          expected="an attribution string")
    if manifest["data_provenance"] != "self_authored_deterministic_synthetic":
        _wrong("E-SCHEMA-001", f"{_MANIFEST_NAME}/data_provenance",
               "self_authored_deterministic_synthetic", manifest["data_provenance"])
    if manifest["network_used"] is not False:
        _wrong("E-SCHEMA-001", f"{_MANIFEST_NAME}/network_used", False,
               manifest["network_used"])
    if manifest["real_data"] is not False:
        _wrong("E-SCHEMA-001", f"{_MANIFEST_NAME}/real_data", False,
               manifest["real_data"])
    if manifest["rppa_included"] is not False:
        _wrong("E-SCHEMA-001", f"{_MANIFEST_NAME}/rppa_included", False,
               manifest["rppa_included"])
    if manifest["source_kind"] != "synthetic":
        _wrong("E-SCHEMA-001", f"{_MANIFEST_NAME}/source_kind", "synthetic",
               manifest["source_kind"])
    semantics = _mapping(manifest["semantics"], f"{_MANIFEST_NAME}/semantics",
                         _FIXTURE_SEMANTICS_KEYS)
    expected_semantics = {
        "missing_token": "NA",
        "zero_fill": False,
        "mutation_absence": MUTATION_ABSENCE_SEMANTICS,
        "cn_unit": CN_UNIT,
    }
    if dict(semantics) != expected_semantics:
        _wrong("E-SCHEMA-001", f"{_MANIFEST_NAME}/semantics", expected_semantics,
               dict(semantics))
    response = _mapping(manifest["response"], f"{_MANIFEST_NAME}/response",
                        _FIXTURE_RESPONSE_KEYS)
    expected_response = {
        "unit": RESPONSE_UNIT,
        "direction": RESPONSE_DIRECTION,
        "scale": RESPONSE_SCALE,
        "absolute_ic50": False,
    }
    if dict(response) != expected_response:
        _wrong("E-SCHEMA-001", f"{_MANIFEST_NAME}/response", expected_response,
               dict(response))
    _sha256(manifest["content_digest"], f"{_MANIFEST_NAME}/content_digest")
    counts = _mapping(manifest["counts"], f"{_MANIFEST_NAME}/counts", _COUNT_KEYS)
    for key, value in counts.items():
        _integer(value, f"{_MANIFEST_NAME}/counts/{key}", minimum=0)
    files = _sequence(manifest["files"], f"{_MANIFEST_NAME}/files", minimum=1)
    declared: dict[str, Mapping[str, Any]] = {}
    for index, entry in enumerate(files):
        member = _mapping(entry, f"{_MANIFEST_NAME}/files[{index}]", _FIXTURE_FILE_KEYS)
        name = _safe_member_name(member["path"], f"{_MANIFEST_NAME}/files[{index}]")
        if name in declared:
            _wrong("E-SCHEMA-001", f"{_MANIFEST_NAME}/files[{index}]/path",
                   "a unique member path", name)
        if name not in {member_name for member_name, _ in _FIXTURE_MEMBERS}:
            _wrong("E-SCHEMA-001", f"{_MANIFEST_NAME}/files[{index}]/path",
                   "a declared fixture member", name)
        _text(member["role"], f"{_MANIFEST_NAME}/files[{index}]/role",
              expected="a member role")
        roles = {role for _, role in _FIXTURE_MEMBERS}
        if member["role"] not in roles:
            _wrong("E-SCHEMA-001", f"{_MANIFEST_NAME}/files[{index}]/role", sorted(roles),
                   member["role"])
        expected_schema = TABLE_SCHEMAS.get(name)
        if member["schema"] != expected_schema:
            _wrong("E-SCHEMA-001", f"{_MANIFEST_NAME}/files[{index}]/schema",
                   expected_schema, member["schema"])
        _integer(member["bytes"], f"{_MANIFEST_NAME}/files[{index}]/bytes", minimum=0)
        _sha256(member["sha256"], f"{_MANIFEST_NAME}/files[{index}]/sha256")
        if member["rows"] is not None:
            _integer(member["rows"], f"{_MANIFEST_NAME}/files[{index}]/rows", minimum=0)
        columns = _sequence(member["columns"], f"{_MANIFEST_NAME}/files[{index}]/columns")
        for position, column in enumerate(columns):
            _text(column, f"{_MANIFEST_NAME}/files[{index}]/columns[{position}]",
                  expected="a column name")
        declared[name] = member
    expected_names = {name for name, _ in _FIXTURE_MEMBERS}
    if set(declared) != expected_names:
        _wrong(
            "E-SCHEMA-001", f"{_MANIFEST_NAME}/files",
            "exactly the declared fixture members", sorted(expected_names ^ set(declared)),
            remedy="Undeclared or missing members are rejected instead of ignored.",
        )
    return manifest


def _member_bytes(root: Path, member: Mapping[str, Any]) -> bytes:
    name = member["path"]
    path = root / name
    if path.is_symlink() or path.is_dir():
        _wrong("E-SCHEMA-001", name, "a regular flat file", "symlink or directory")
    try:
        raw = path.read_bytes()
    except OSError as exc:
        _wrong("E-REF-001", name, "a readable fixture member", type(exc).__name__)
    if len(raw) != member["bytes"]:
        _wrong(
            "E-REF-001", name, f"{member['bytes']} bytes", len(raw),
            remedy="Fixture members are byte-pinned; regenerate with force=True deliberately.",
        )
    digest = _sha256_bytes(raw)
    if digest != member["sha256"]:
        _wrong("E-REF-001", name, member["sha256"], digest,
               remedy="A tampered or drifted fixture member is rejected.")
    return raw


def _load_tables(
    root: Path,
    *,
    response_unit: str,
) -> tuple[
    tuple[CellLineProfile, ...],
    ExpressionMatrix,
    tuple[MutationRecord, ...],
    tuple[CopyNumberRecord, ...],
    tuple[DrugResponseRecord, ...],
    tuple[ClaimRecord, ...],
]:
    cell_lines = _parse_cell_lines(root / "cell_lines.tsv", "cell_lines.tsv")
    ids = tuple(profile.model_id for profile in cell_lines)
    rna = _parse_rna(root / "rna.tsv", "rna.tsv", ids)
    mutations = _parse_mutations(root / "mutations.tsv", "mutations.tsv", ids)
    cn = _parse_cn(root / "cn.tsv", "cn.tsv", ids)
    drug_response = _parse_drug_response(
        root / "drug_response.tsv", "drug_response.tsv", ids, response_unit
    )
    claims = _parse_claims(root / "claims.json", "claims.json")
    return cell_lines, rna, mutations, cn, drug_response, claims


def _load_synthetic(root: Path, expected_digest: str | None) -> MultiOmicsDataset:
    root = Path(root)
    if not root.is_dir():
        _wrong("E-REF-001", "fixture/root", "an existing fixture directory", str(root))
    manifest_path = root / _MANIFEST_NAME
    if not manifest_path.is_file():
        _wrong("E-REF-001", _MANIFEST_NAME, "the fixture manifest", "missing")
    manifest_raw = manifest_path.read_bytes()
    manifest = _validate_fixture_manifest(_read_json(manifest_path, _MANIFEST_NAME))
    actual_members = {item.name for item in root.iterdir()}
    declared = {member["path"] for member in manifest["files"]} | {_MANIFEST_NAME}
    extra = sorted(actual_members - declared)
    missing = sorted(declared - actual_members)
    if extra:
        _wrong(
            "E-SCHEMA-001", "fixture/root", "only declared fixture members", extra,
            remedy="Undeclared files are rejected; the fixture is a closed member set.",
        )
    if missing:
        _wrong("E-REF-001", "fixture/root", "all declared fixture members", missing)
    for item in root.iterdir():
        if item.is_dir() or item.is_symlink():
            _wrong("E-SCHEMA-001", item.name, "a regular flat file",
                   "directory or symlink")
    for member in manifest["files"]:
        raw = _member_bytes(root, member)
        _verify_member_shape(member, raw)
    cell_lines, rna, mutations, cn, drug_response, claims = _load_tables(
        root, response_unit=manifest["response"]["unit"]
    )
    dataset = _build_dataset(
        fixture_id=manifest["fixture_id"],
        version=manifest["fixture_version"],
        source_kind="synthetic",
        cell_lines=cell_lines,
        rna=rna,
        mutations=mutations,
        cn=cn,
        drug_response=drug_response,
        claims=claims,
        response_unit=manifest["response"]["unit"],
        response_direction=manifest["response"]["direction"],
        license_id=manifest["license"],
        license_uri=manifest["license_uri"],
        attribution=manifest["attribution"],
        fixture_manifest_digest=_sha256_bytes(manifest_raw),
    )
    counts = _dataset_counts(dataset)
    if dict(manifest["counts"]) != counts:
        _wrong(
            "E-REF-001", f"{_MANIFEST_NAME}/counts", counts, dict(manifest["counts"]),
            remedy="Manifest counts must match the parsed fixture exactly.",
        )
    if dataset.content_digest != manifest["content_digest"]:
        _wrong(
            "E-REF-001", f"{_MANIFEST_NAME}/content_digest",
            dataset.content_digest, manifest["content_digest"],
            remedy="The fixture content digest binds the parsed tables and claims.",
        )
    if expected_digest is not None:
        _sha256(expected_digest, "load/expected_digest")
        if expected_digest != dataset.content_digest:
            _wrong("E-REF-001", "load/expected_digest", dataset.content_digest,
                   expected_digest)
    return dataset


def _verify_member_shape(member: Mapping[str, Any], raw: bytes) -> None:
    name = member["path"]
    if name == "README.md":
        if member["rows"] is not None:
            _wrong("E-SCHEMA-001", f"{_MANIFEST_NAME}/files/README.md/rows", None,
                   member["rows"])
        return
    if name == "claims.json":
        payload = _read_json_from_bytes(raw, name)
        document = _mapping(payload, name, frozenset({"schema", "claims"}))
        if document["schema"] != CLAIMS_SCHEMA:
            _wrong("E-SCHEMA-001", f"{name}/schema", CLAIMS_SCHEMA, document["schema"])
        rows = len(_sequence(document["claims"], f"{name}/claims", minimum=1))
        columns = ["schema", "claims"]
    else:
        header, data = _read_raw_tsv_bytes(raw, name)
        rows = len(data)
        columns = header
    if member["rows"] != rows:
        _wrong("E-REF-001", f"{_MANIFEST_NAME}/files/{name}/rows", rows, member["rows"])
    if list(member["columns"]) != columns:
        _wrong("E-REF-001", f"{_MANIFEST_NAME}/files/{name}/columns", columns,
               list(member["columns"]))


def _read_json_from_bytes(raw: bytes, name: str) -> Any:
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        _wrong("E-SCHEMA-001", name, "valid UTF-8 JSON", "invalid JSON")


def _read_raw_tsv_bytes(
    raw: bytes, name: str
) -> tuple[list[str], list[tuple[int, list[str]]]]:
    if raw.startswith(b"\xef\xbb\xbf"):
        _wrong("E-SCHEMA-001", name, "no UTF-8 byte-order mark", "BOM")
    if b"\r" in raw:
        _wrong("E-SCHEMA-001", name, "LF line endings", "CR")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        _wrong("E-SCHEMA-001", name, "valid UTF-8 text", "invalid UTF-8")
    if not text.endswith("\n"):
        _wrong("E-SCHEMA-001", name, "a trailing LF newline", "no trailing newline")
    lines = text[:-1].split("\n")
    header = lines[0].split("\t")
    rows = []
    for offset, line in enumerate(lines[1:], start=2):
        rows.append((offset, line.split("\t")))
    return header, rows


_LOCK_KEYS = frozenset(
    {
        "schema",
        "dataset_id",
        "release",
        "license",
        "network_access",
        "rppa_included",
        "response",
        "files",
        "content_digest",
    }
)
_LOCK_LICENSE_KEYS = frozenset({"id", "uri", "attribution"})
_LOCK_FILE_KEYS = frozenset({"path", "bytes", "sha256"})


def _validate_local_lock(payload: Mapping[str, Any], lock_path: Path) -> Mapping[str, Any]:
    lock = _mapping(payload, _LOCK_NAME, _LOCK_KEYS)
    if lock["schema"] != LOCAL_LOCK_SCHEMA:
        _wrong("E-SCHEMA-001", f"{_LOCK_NAME}/schema", LOCAL_LOCK_SCHEMA, lock["schema"])
    _text(lock["dataset_id"], f"{_LOCK_NAME}/dataset_id", expected="a dataset identifier")
    _text(lock["release"], f"{_LOCK_NAME}/release", expected="a release identifier")
    license_ = _mapping(lock["license"], f"{_LOCK_NAME}/license", _LOCK_LICENSE_KEYS)
    license_id = _text(license_["id"], f"{_LOCK_NAME}/license/id",
                       expected="an effective license identifier")
    if license_id.upper() in {"UNKNOWN", "UNVERIFIED", "NONE"}:
        _wrong(
            "E-SCHEMA-001", f"{_LOCK_NAME}/license/id",
            "a verified effective license", license_id,
            remedy="Local real data is admitted only with a traceable license and attribution.",
        )
    _text(license_["uri"], f"{_LOCK_NAME}/license/uri", expected="a license URI")
    _text(license_["attribution"], f"{_LOCK_NAME}/license/attribution",
          expected="an attribution string")
    if lock["network_access"] is not False:
        _wrong("E-SCHEMA-001", f"{_LOCK_NAME}/network_access", False,
               lock["network_access"])
    if lock["rppa_included"] is not False:
        _wrong(
            "E-SCHEMA-001", f"{_LOCK_NAME}/rppa_included", False,
            lock["rppa_included"],
            remedy="RPPA/proteomics is not admitted in Stage M phase 1.",
        )
    response = _mapping(lock["response"], f"{_LOCK_NAME}/response",
                        frozenset({"unit", "direction"}))
    if response["unit"] not in RESPONSE_UNITS:
        _wrong("E-UNIT-001", f"{_LOCK_NAME}/response/unit", sorted(RESPONSE_UNITS),
               response["unit"])
    if response["direction"] not in RESPONSE_DIRECTIONS:
        _wrong("E-SCHEMA-001", f"{_LOCK_NAME}/response/direction",
               sorted(RESPONSE_DIRECTIONS), response["direction"])
    _sha256(lock["content_digest"], f"{_LOCK_NAME}/content_digest")
    files = _sequence(lock["files"], f"{_LOCK_NAME}/files", minimum=1)
    declared: dict[str, Mapping[str, Any]] = {}
    for index, entry in enumerate(files):
        member = _mapping(entry, f"{_LOCK_NAME}/files[{index}]", _LOCK_FILE_KEYS)
        name = _safe_member_name(member["path"], f"{_LOCK_NAME}/files[{index}]")
        if name in declared:
            _wrong("E-SCHEMA-001", f"{_LOCK_NAME}/files[{index}]/path",
                   "a unique member path", name)
        if name not in _REQUIRED_DATA_MEMBERS:
            _wrong(
                "E-SCHEMA-001", f"{_LOCK_NAME}/files[{index}]/path",
                "a declared Stage M-2 data member", name,
                remedy="Only the declared projection tables are admitted.",
            )
        _integer(member["bytes"], f"{_LOCK_NAME}/files[{index}]/bytes", minimum=0)
        _sha256(member["sha256"], f"{_LOCK_NAME}/files[{index}]/sha256")
        declared[name] = member
    expected_names = set(_REQUIRED_DATA_MEMBERS)
    if set(declared) != expected_names:
        _wrong("E-SCHEMA-001", f"{_LOCK_NAME}/files",
               "exactly the declared data members", sorted(expected_names ^ set(declared)))
    return lock


def _load_local(
    root: Path,
    lock_path: Path,
    *,
    license_acknowledged: bool,
    expected_digest: str | None,
) -> MultiOmicsDataset:
    if license_acknowledged is not True:
        _wrong(
            "E-SCHEMA-001", "load/license_acknowledged", True, license_acknowledged,
            remedy="Local real data requires an explicit license acknowledgement.",
        )
    root = Path(root).resolve()
    if not root.is_dir():
        _wrong("E-REF-001", "load/root", "an existing local data directory", str(root))
    if root == REPO_ROOT or REPO_ROOT in root.parents:
        _wrong(
            "E-SCHEMA-001", "load/root",
            "a local-only directory outside the repository", str(root),
            remedy="Real data is local-only and never written inside the repository.",
        )
    if not lock_path.is_file():
        _wrong("E-REF-001", _LOCK_NAME, "the local source lock file",
               str(lock_path.name))
    lock = _validate_local_lock(_read_json(lock_path, _LOCK_NAME), lock_path)
    for member in lock["files"]:
        raw = _member_bytes(root, member)
        if member["path"] == "claims.json":
            payload = _read_json_from_bytes(raw, member["path"])
            document = _mapping(payload, member["path"], frozenset({"schema", "claims"}))
            if document["schema"] != CLAIMS_SCHEMA:
                _wrong("E-SCHEMA-001", f"{member['path']}/schema", CLAIMS_SCHEMA,
                       document["schema"])
    cell_lines, rna, mutations, cn, drug_response, claims = _load_tables(
        root, response_unit=lock["response"]["unit"]
    )
    license_ = lock["license"]
    dataset = _build_dataset(
        fixture_id=lock["dataset_id"],
        version=lock["release"],
        source_kind="local",
        cell_lines=cell_lines,
        rna=rna,
        mutations=mutations,
        cn=cn,
        drug_response=drug_response,
        claims=claims,
        response_unit=lock["response"]["unit"],
        response_direction=lock["response"]["direction"],
        license_id=license_["id"],
        license_uri=license_["uri"],
        attribution=license_["attribution"],
        fixture_manifest_digest=_sha256_path(lock_path),
    )
    if dataset.content_digest != lock["content_digest"]:
        _wrong(
            "E-REF-001", f"{_LOCK_NAME}/content_digest", dataset.content_digest,
            lock["content_digest"],
            remedy="The local lock binds the parsed dataset content.",
        )
    if expected_digest is not None:
        _sha256(expected_digest, "load/expected_digest")
        if expected_digest != dataset.content_digest:
            _wrong("E-REF-001", "load/expected_digest", dataset.content_digest,
                   expected_digest)
    return dataset


def load_dataset(
    path: str | Path | None = None,
    *,
    source: str = "synthetic",
    lock_path: str | Path | None = None,
    expected_digest: str | None = None,
    license_acknowledged: bool = False,
) -> MultiOmicsDataset:
    """Load the synthetic fixture (default) or a locked local real dataset.

    ``source="synthetic"`` reads the committed CC0 fixture and requires its
    manifest, deleting nothing and writing nothing.  ``source="local"`` requires
    a data directory outside the repository, ``lock_path`` and
    ``license_acknowledged=True``; bytes are verified before parsing.  The
    loader never opens a network connection and rejects RPPA/protein members.
    """

    if source not in {"synthetic", "local"}:
        _wrong("E-SCHEMA-001", "load/source", ["synthetic", "local"], source)
    if expected_digest is not None:
        _sha256(expected_digest, "load/expected_digest")
    if source == "synthetic":
        if lock_path is not None:
            _wrong("E-SCHEMA-001", "load/lock_path",
                   "no lock for the synthetic fixture", str(lock_path))
        if license_acknowledged:
            _wrong("E-SCHEMA-001", "load/license_acknowledged",
                   "no acknowledgement needed for the CC0 synthetic fixture", True)
        root = FIXTURE_ROOT if path is None else Path(path)
        return _load_synthetic(root, expected_digest)
    if path is None:
        _wrong("E-REF-001", "load/path", "a local real-data directory", None)
    local_root = Path(path)
    local_lock = Path(lock_path) if lock_path is not None else local_root / _LOCK_NAME
    return _load_local(
        local_root, local_lock, license_acknowledged=license_acknowledged,
        expected_digest=expected_digest,
    )


# ---------------------------------------------------------------------------
# Digest API


def digest(
    value: MultiOmicsDataset
    | CoverageReport
    | FeatureViews
    | FeatureView
    | SplitPlan
    | GroupFold
    | bytes
    | bytearray
    | Path
    | str,
) -> str:
    """Return the canonical SHA-256 digest of a dataset/report or raw content.

    Our frozen objects carry a pre-computed content digest (``digest``); bytes,
    paths and strings hash their exact content (a path hashes the file bytes).
    """

    if isinstance(
        value,
        (MultiOmicsDataset, CoverageReport, FeatureViews, FeatureView, SplitPlan, GroupFold),
    ):
        return value.digest
    if isinstance(value, Path):
        if not value.is_file():
            _wrong("E-REF-001", "digest/path", "an existing regular file", str(value))
        return _sha256_path(value)
    if isinstance(value, (bytes, bytearray)):
        return _sha256_bytes(bytes(value))
    if isinstance(value, str):
        return _sha256_bytes(value.encode("utf-8"))
    raise TypeError(f"digest() does not support {type(value).__name__}")


__all__ = [
    "ALTERATION_KINDS",
    "CELL_LINE_COLUMNS",
    "CLAIMS_SCHEMA",
    "CN_COLUMNS",
    "CN_FOCUS_GENES",
    "COVERAGE_SCHEMA",
    "CellLineCoverage",
    "CellLineProfile",
    "ClaimRecord",
    "CopyNumberRecord",
    "CoverageReport",
    "DATASET_SCHEMA",
    "DEFAULT_HOLDOUT_FRACTION",
    "DEFAULT_MIN_OBSERVED_FRACTION",
    "DEFAULT_N_FOLDS",
    "DEFAULT_N_TOP_GENES",
    "DRUG_COLUMNS",
    "DrugCoverage",
    "DrugResponseRecord",
    "ExpressionMatrix",
    "FIXTURE_ROOT",
    "FIXTURE_ID",
    "FIXTURE_LICENSE_ID",
    "FIXTURE_LICENSE_URI",
    "FIXTURE_SCHEMA",
    "FIXTURE_VERSION",
    "FeatureView",
    "FeatureViews",
    "GeneSelection",
    "GroupFold",
    "HOTSPOT_GENES",
    "HOTSPOT_REGISTRY",
    "LOCAL_LOCK_SCHEMA",
    "MISSING_POLICY",
    "MUTATION_ABSENCE_SEMANTICS",
    "MUTATION_COLUMNS",
    "MultiOmicsDataset",
    "MutationRecord",
    "RESPONSE_DIRECTION",
    "RESPONSE_UNIT",
    "RNA_INDEX_COLUMN",
    "SPLIT_SCHEMA",
    "SYNTHETIC_SEED",
    "SplitPlan",
    "TABLE_SCHEMAS",
    "VIEW_NAMES",
    "VIEWS_SCHEMA",
    "ViewCoverage",
    "build_views",
    "check_split_leakage",
    "coverage_report",
    "digest",
    "group_splits",
    "load_dataset",
    "write_synthetic_fixture",
]
