"""Stage O-3b-1 frozen two-arm amplitude-revision contract.

Design authority: ``docs/design/stage-o-3b-amplitude-revision.md`` §1 (the
two-arm revision: arm A historical ``e_j = 1`` versus arm B anchored drug-level
``e_j``), §2 (the sealed prospective-to-revision inner split, the explicit
historical exposure disclosure, the still-sealed 111 outer fold, and the
training-only admission gate) and §4 (the O-3b-1 work-package acceptance):
identity, evidence, drug window, anchor, seal and training-only admission must
be frozen before any response column of the new blind side is opened; alias,
same-drug/same-cell leakage or the absence of an independent target-inhibition
anchor stops the revision.

What this module freezes
------------------------
* **Data snapshot** - byte length and SHA-256 of the eight declared
  PRISM/DepMap source members plus the O-1 reader version and frozen dataset
  digest.  Only relative member paths are recorded; a report never carries a
  local absolute path and no URL is ever resolved.
* **EMA / claim identity** - the Effect-Measure Assertion is the frozen claim
  identity: one claim id/version/statement, the declared effect measure
  (``log2_fold_change`` of relative viability), the sign policy that keeps
  every observed positive *and* negative LFC in the score without sign-based
  exclusion, the frozen ERK structure digest and the forbidden-claim list.
* **Drug candidate window** - the RAF/MEK chemical entities admitted by the
  frozen O-2 MOA/target/dose-window policy on the O-1 *drug training* side,
  their full alias set (representative name *and* every declared ``names``
  entry, plus every Broad ID), their pre-registered training potency reference
  (``K_ref``) and their independent anchor reference.  The window is built
  before any holdout observation is read; it has no holdout field and it never
  changes because of holdout coverage.
* **Independent target-inhibition anchor table** - the drug-level
  ``e_j`` provenance.  An anchor must be an independent target-engagement or
  biochemical measurement (never the viability readout), verified, with
  concentration, background and a measured maximal inhibition fraction in
  ``(0, 1]``.  Without an anchor ``G * e_j`` is not separable from the shared
  readout amplitude, so the contract refuses arm B (``E-EVIDENCE-001``): the
  design's ``NOT_TESTABLE`` outcome, not a fabricated complete inhibition.
* **Sealed prospective-to-revision inner split** - the old 72-cell inner
  holdout and the entire original 297-cell training side were already seen;
  the revision therefore carves a *new* sealed inner side from the original
  297 training cells with an explicit ``HistoricallyExposedProspectiveSeal``
  disclosure.  The 111 O-1 outer validation cells stay sealed and unused.  The
  split is a deterministic stratified hash assignment and never claims to be
  virgin.
* **Arm A/B algorithm, mask and decision-rule hashes** - both arms share one
  observation mask (whole-curve MTS010 preference, equal within-curve weights,
  all finite signs retained, missing values dropped and never imputed) and one
  pre-registered G2b decision rule (R/D/T margins, all-AND, cell-block
  bootstrap 2000, unrounded).  They differ only in ``e_j`` provenance
  (``fixed_complete_inhibition`` versus ``anchored_maximum_inhibition``), and
  are unsealed once on the same sealed list.
* **Training-only admission** - candidate gating uses the revision *fit*
  cells only: at least ``10`` independent cells per drug, at least ``4`` doses
  with one strictly below and one strictly above the pre-registered ``K_ref``.
  Holdout coverage is computed, reported and never feeds back into the
  candidate set or the per-drug training status.  Missing training curves,
  zero-width curves and holdout floors make the report ``NOT_TESTABLE``
  instead of silently shrinking the scientific question.

Identity rules across *all* names
---------------------------------
The O-1 audit found that the wave-1 alias grouping only compared the
representative ``name``.  This contract groups compounds by every declared
``name``/``names`` entry (normalised by NFKC, case folding and whitespace
collapsing) and by canonical Broad ID; a group is the split unit.  A candidate
whose alias group spans the drug folds, a cell id that appears on both cell
folds, an ambiguous name reference, a missing exact key or a duplicate identity
is refused, never silently merged.

Boundaries
----------
Real PRISM/DepMap bytes are local-only, never committed and never echoed; the
committed O-1 fixture is used by the offline tests.  No network module is
imported.  This module performs no fit, no gate evaluation and no O-4/O-5
consumption: it freezes the contract the O-3b-3 fit and O-3b-4 gate must obey.

Fixed public API: :data:`SOURCE_FILES`, :data:`PROFILES`,
:class:`SourceFileHash`, :class:`DataSnapshot`, :func:`hash_source_files`,
:func:`freeze_data_snapshot`, :func:`verify_data_snapshot`,
:class:`EffectMeasureAssertion`, :func:`build_ema_claim`,
:func:`normalise_drug_name`, :func:`compound_alias_names`,
:func:`alias_groups`, :func:`resolve_compound`,
:class:`IdentityAudit`, :func:`audit_dataset_identity`,
:class:`DrugCandidate`, :class:`DrugExclusion`, :class:`DrugCandidateWindow`,
:func:`build_candidate_window`, :class:`TargetInhibitionAnchor`,
:class:`TargetInhibitionAnchorTable`, :func:`build_anchor_table`,
:class:`HistoricalExposure`, :class:`SealedInnerSplit`,
:func:`build_sealed_inner_split`, :func:`seal_inner_split_from_dataset`,
:func:`development_cell_split`,
:class:`ArmMask`, :class:`ArmAlgorithm`, :class:`GateCriterion`,
:class:`ArmDecisionRule`, :class:`ArmSpec`, :class:`ArmPair`,
:func:`build_arms`, :class:`AdmissionThresholds`, :data:`DEFAULT_THRESHOLDS`,
:class:`StageO3bContract`, :func:`build_contract`,
:func:`build_contract_from_dataset`, :class:`ContractLock`,
:func:`lock_contract`, :func:`verify_contract`,
:class:`AdmissionReport`, :class:`DrugAdmission`, :class:`HoldoutCoverage`,
:class:`ExactKeyReport`, :func:`admit_candidates`, :func:`training_admission`,
:func:`holdout_coverage`, :func:`training_exact_keys`,
:class:`DatasetVerification`, :func:`verify_against_dataset` and
:func:`contract_sections`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from functools import partial
import hashlib
import math
from pathlib import Path
import re
import unicodedata
from types import MappingProxyType
from typing import Any

import numpy as np

from . import stage_o_data
from . import stage_o_graph
from . import stage_o_registry
from .errors import ContractError, contract_fail
from .specs import stable_digest


# ---------------------------------------------------------------------------
# Schema identity and declared vocabulary

MODULE_ID = "cytoweave.stage_o_3b_contract"
CONTRACT_SCHEMA = "cytoweave.stage_o.3b_contract/v1"
SNAPSHOT_SCHEMA = "cytoweave.stage_o.3b_data_snapshot/v1"
EMA_SCHEMA = "cytoweave.stage_o.3b_ema_claim/v1"
CANDIDATE_SCHEMA = "cytoweave.stage_o.3b_drug_candidate/v1"
CANDIDATE_WINDOW_SCHEMA = "cytoweave.stage_o.3b_candidate_window/v1"
ANCHOR_TABLE_SCHEMA = "cytoweave.stage_o.3b_anchor_table/v1"
SPLIT_SCHEMA = "cytoweave.stage_o.3b_sealed_split/v1"
ARM_SCHEMA = "cytoweave.stage_o.3b_arm_pair/v1"
LOCK_SCHEMA = "cytoweave.stage_o.3b_contract_lock/v1"
VERIFICATION_SCHEMA = "cytoweave.stage_o.3b_verification/v1"
ADMISSION_SCHEMA = "cytoweave.stage_o.3b_admission/v1"
CONTRACT_VERSION = "1.0.0"
CREATED_AT = "2026-12-12"
DEFAULT_CLAIM_ID = "o3b-erk-amplitude-two-arm"
CONTRACT_ID = "o3b-erk-amplitude-revision"

#: The two declared data profiles.  The real profile is local-only.
PROFILE_REAL = "real_local_prism_depmap_19q4"
PROFILE_SYNTHETIC = "synthetic_fixture"
PROFILES: tuple[str, ...] = (PROFILE_REAL, PROFILE_SYNTHETIC)

#: The frozen O-1 cell split this revision inherits: 297 training cells and
#: 111 outer-sealed validation cells on the real 19Q4 snapshot.
ORIGINAL_TRAIN_CELL_COUNT = 297
OUTER_SEALED_CELL_COUNT = 111
DEVELOPMENT_INNER_FRACTION = 0.25
DEFAULT_SEED = stage_o_data.DEFAULT_SEED
DEFAULT_INNER_FRACTION = 0.2
MIN_INNER_FRACTION = 0.05
MAX_INNER_FRACTION = 0.5
SPLIT_STRATEGY = "o3b_prospective_revision_seal_from_original_o1_train_side"
SPLIT_HASH_RULE = "sha256(seed|namespace|cell_id)_round_half_up_stratified"
EXPOSURE_STATE = "historically_exposed_prospective_seal"

ADMITTED_DRUG_CLASSES: tuple[str, ...] = ("raf_inhibitor", "mek_inhibitor")
TARGET_NODE_BY_CLASS: Mapping[str, str] = MappingProxyType(
    {
        drug_class: stage_o_registry.DRUG_CLASS_MAP[drug_class].target_node
        for drug_class in ADMITTED_DRUG_CLASSES
    }
)
CLASS_TARGET_GENES: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        drug_class: frozenset(stage_o_registry.DRUG_CLASS_MAP[drug_class].target_genes)
        for drug_class in ADMITTED_DRUG_CLASSES
    }
)
MOA_TOKEN_BY_CLASS: Mapping[str, str] = MappingProxyType(
    {
        drug_class: stage_o_registry.DRUG_CLASS_MAP[drug_class].moa_token
        for drug_class in ADMITTED_DRUG_CLASSES
    }
)
CLASS_BY_MOA_TOKEN: Mapping[str, str] = MappingProxyType(
    {
        token: drug_class
        for token, drug_class in stage_o_registry.MOA_TOKENS.items()
        if drug_class in ADMITTED_DRUG_CLASSES
    }
)

#: Reasons a dataset compound is not a frozen RAF/MEK candidate.
CANDIDATE_EXCLUSION_REASONS: tuple[str, ...] = (
    "dose_interval_out_of_range",
    "drug_fold_validation_side",
    "moa_not_declared",
    "moa_token_not_erk_class",
    "multi_moa_annotation",
    "target_annotation_missing",
    "target_class_conflict",
)

#: Reasons a frozen candidate fails the training-only admission gate.
ADMISSION_REJECT_REASONS: tuple[str, ...] = (
    "insufficient_training_cells",
    "insufficient_training_doses",
    "missing_independent_target_inhibition_anchor",
    "missing_potency_reference",
    "no_training_dose_above_k",
    "no_training_dose_below_k",
)

#: Overall admission readiness states (no silent answer between them).
STATUS_READY = "READY"
STATUS_NOT_TESTABLE = "NOT_TESTABLE"
ADMISSION_STATUSES: tuple[str, ...] = (STATUS_READY, STATUS_NOT_TESTABLE)

POTENCY_REFERENCE_SOURCES: tuple[str, ...] = (
    "o3_historical_training_fit",
    "training_profile_logistic_fit",
    "unavailable",
)

ANCHOR_SOURCE_KINDS: tuple[str, ...] = (
    "independent_biochemical_assay",
    "independent_literature_reference",
    "independent_target_engagement_assay",
)

ARM_IDS: tuple[str, ...] = ("A", "B")
E_RULES: tuple[str, ...] = (
    "anchored_maximum_inhibition",
    "fixed_complete_inhibition",
)
E_SOURCE_BY_ARM: Mapping[str, str] = MappingProxyType(
    {
        "A": "historical_complete_inhibition",
        "B": "independent_target_inhibition_anchor",
    }
)
MODEL_ID = "cytoweave.stage_o.erk_amplitude_two_arm"

#: The pre-registered G2b metrics (design §3).  ``b0`` is the fit-drug x exact
#: micro-molar arithmetic mean baseline; arm B must beat B0 by the declared
#: margin and must not degrade against arm A.
G2B_CRITERIA: tuple[tuple[str, str, str, float, float], ...] = (
    (
        "R",
        "weighted_rmse_log2_fold_change",
        "lower_is_better",
        0.02,
        0.02,
    ),
    (
        "D",
        "abs_predicted_over_observed_q90_q10_width_minus_one",
        "lower_is_better",
        0.05,
        0.0,
    ),
    (
        "T",
        "lower_tail_weighted_mae_log2_fold_change",
        "lower_is_better",
        0.05,
        0.0,
    ),
)

FORBIDDEN_CLAIMS: frozenset[str] = frozenset(
    {
        "absolute_potency",
        "black_box_prediction",
        "causal_effect",
        "clinical_benefit",
        "per_cell_parameter",
        "per_drug_intercept",
        "time_resolved_dynamics",
    }
)
FORBIDDEN_NETWORK_MODULES: frozenset[str] = frozenset(
    {
        "aiohttp",
        "ftplib",
        "http",
        "httpx",
        "requests",
        "socket",
        "smtplib",
        "ssl",
        "urllib",
    }
)

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_DATE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
_LOWER_ID = re.compile(r"^[a-z][a-z0-9_]*$")
_RELATIVE_PATH = re.compile(r"^[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+$")
_BROAD_ID = re.compile(r"^BRD-[A-Za-z0-9][A-Za-z0-9-]{2,63}$")
_DEPMAP_ID = re.compile(r"^ACH-[0-9]{6}$")
_NODE_ID = re.compile(r"^[A-Z][A-Z0-9_]*$")
_GENE = re.compile(r"^[A-Z][A-Z0-9-]{0,15}$")
_TEXT = re.compile(r"^[^\t\r\n]+$")

_FAIL = partial(contract_fail, stage="schema", object_ref=("stage_o_3b_contract",))


def _wrong(code: str, path: str, expected: Any, actual: Any, *, remedy: str = "") -> None:
    pointer = path if path.startswith("/") else f"/{path}"
    _FAIL(code, pointer, expected, actual, remedy=remedy)


def _text(value: Any, path: str, *, pattern: re.Pattern[str] | None = None,
          expected: str = "a non-empty string") -> str:
    if not isinstance(value, str) or not value.strip() or not _TEXT.match(value):
        _wrong("E-SCHEMA-001", path, expected,
               type(value).__name__ if not isinstance(value, str) else value)
    if pattern is not None and not pattern.fullmatch(value):
        _wrong("E-SCHEMA-001", path, f"a string matching {pattern.pattern}", value)
    return value


def _optional_text(value: Any, path: str) -> str | None:
    if value is None:
        return None
    return _text(value, path)


def _number(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _wrong("E-SCHEMA-001", path, "a finite number", type(value).__name__)
    number = float(value)
    if not math.isfinite(number):
        _wrong("E-NUM-001", path, "a finite number", value)
    return number


def _positive(value: Any, path: str) -> float:
    number = _number(value, path)
    if number <= 0.0:
        _wrong("E-NUM-001", path, "a positive number", number)
    return number


def _fraction(value: Any, path: str) -> float:
    number = _number(value, path)
    if not 0.0 <= number <= 1.0:
        _wrong("E-NUM-001", path, "a value in [0, 1]", number)
    return number


def _integer(value: Any, path: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _wrong("E-SCHEMA-001", path, "an integer", type(value).__name__)
    if value < minimum:
        _wrong("E-NUM-001", path, f"an integer >= {minimum}", value)
    return value


def _boolean(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        _wrong("E-SCHEMA-001", path, "a boolean", type(value).__name__)
    return value


def _sha256(value: Any, path: str) -> str:
    return _text(value, path, pattern=_SHA256, expected="a lowercase hexadecimal SHA-256 digest")


def _date(value: Any, path: str) -> str:
    text = _text(value, path, pattern=_DATE, expected="a YYYY-MM-DD date")
    try:
        date.fromisoformat(text)
    except ValueError:
        _wrong("E-SCHEMA-001", path, "a calendar date", text)
    return text


def _sequence_of_text(
    values: Any,
    path: str,
    *,
    minimum: int = 0,
    pattern: re.Pattern[str] | None = None,
) -> tuple[str, ...]:
    if not isinstance(values, tuple) or not all(isinstance(item, str) for item in values):
        _wrong("E-SCHEMA-001", path, "a tuple of strings",
               type(values).__name__ if not isinstance(values, tuple) else values)
    if len(values) < minimum:
        _wrong("E-NUM-001", path, f"at least {minimum} entries", len(values))
    for item in values:
        _text(item, path, pattern=pattern)
    if values != tuple(sorted(set(values))):
        _wrong("E-SCHEMA-001", path, "sorted unique entries", values)
    return values


def _stable_score(seed: int, namespace: str, key: str) -> int:
    digest = hashlib.sha256(f"{seed}|{namespace}|{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _round_half_up(value: float) -> int:
    return int(math.floor(value + 0.5))


def _sha256_file(path: Path) -> tuple[int, str]:
    hasher = hashlib.sha256()
    total = 0
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
            total += len(block)
    return total, hasher.hexdigest()


# ---------------------------------------------------------------------------
# Data snapshot


@dataclass(frozen=True)
class SourceFileSpec:
    """One declared source member of the local PRISM/DepMap snapshot."""

    path: str
    role: str

    def __post_init__(self) -> None:
        _text(self.path, "source_file/path", pattern=_RELATIVE_PATH)
        if ".." in self.path or "\\" in self.path:
            _wrong("E-SCHEMA-001", "source_file/path", "a normalised relative path", self.path)
        _text(self.role, "source_file/role", pattern=_LOWER_ID)


SOURCE_FILES: tuple[SourceFileSpec, ...] = (
    SourceFileSpec(f"prism/{stage_o_data.MATRIX_FILENAME}", "prism_logfold_change"),
    SourceFileSpec(f"prism/{stage_o_data.TREATMENT_FILENAME}", "prism_treatment_info"),
    SourceFileSpec(f"prism/{stage_o_data.CELL_LINE_FILENAME}", "prism_cell_line_info"),
    SourceFileSpec(f"depmap/{stage_o_data.SAMPLE_INFO_FILENAME}", "depmap_sample_info"),
    SourceFileSpec(f"depmap/{stage_o_data.EXPRESSION_FILENAME}", "depmap_expression"),
    SourceFileSpec(f"depmap/{stage_o_data.MUTATIONS_FILENAME}", "depmap_mutations"),
    SourceFileSpec(f"prism/{stage_o_data.PRISM_README_FILENAME}", "prism_readme"),
    SourceFileSpec(f"depmap/{stage_o_data.DEPMAP_README_FILENAME}", "depmap_readme"),
)
SOURCE_FILE_ROLES: frozenset[str] = frozenset(spec.role for spec in SOURCE_FILES)
_SOURCE_FILE_BY_PATH: Mapping[str, SourceFileSpec] = MappingProxyType(
    {spec.path: spec for spec in SOURCE_FILES}
)
_REQUIRED_SOURCE_ROLES: frozenset[str] = frozenset(
    spec.role for spec in SOURCE_FILES if not spec.role.endswith("readme")
)


def _validate_local_root(root: str | Path) -> Path:
    text = str(root)
    if "://" in text or text.startswith(("http:", "https:", "ftp:", "s3:", "gs:")):
        _wrong(
            "E-REF-001",
            "snapshot/root",
            "a local filesystem directory (no network URL)",
            text,
            remedy="Stage O-3b snapshot hashing is offline-only and never fetches a URL.",
        )
    path = Path(root)
    if not path.is_dir():
        _wrong("E-REF-001", "snapshot/root", "an existing local data root", text)
    return path


@dataclass(frozen=True)
class SourceFileHash:
    """One hashed source member: relative path, role, bytes and SHA-256."""

    path: str
    role: str
    bytes: int
    sha256: str

    def __post_init__(self) -> None:
        _text(self.path, "source_file/path", pattern=_RELATIVE_PATH)
        _text(self.role, "source_file/role", pattern=_LOWER_ID)
        if self.role not in SOURCE_FILE_ROLES:
            _wrong("E-SCHEMA-001", "source_file/role", sorted(SOURCE_FILE_ROLES), self.role)
        spec = _SOURCE_FILE_BY_PATH.get(self.path)
        if spec is None or spec.role != self.role:
            _wrong("E-MAP-001", "source_file/path", "a declared source member path", self.path)
        if isinstance(self.bytes, bool) or not isinstance(self.bytes, int) or self.bytes <= 0:
            _wrong("E-NUM-001", "source_file/bytes", "a positive byte length", self.bytes)
        _sha256(self.sha256, "source_file/sha256")

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "role": self.role,
            "bytes": self.bytes,
            "sha256": self.sha256,
        }


def hash_source_files(
    root: str | Path,
    *,
    files: Sequence[SourceFileSpec] = SOURCE_FILES,
) -> tuple[SourceFileHash, ...]:
    """Hash every declared local source member; never resolves a URL.

    Missing members, empty members and undeclared paths are refused with
    ``E-REF-001`` / ``E-MAP-001``.  The returned tuple is sorted by relative
    path so the snapshot digest is independent of the declaration order.
    """

    path = _validate_local_root(root)
    if not isinstance(files, Sequence) or not files:
        _wrong("E-SCHEMA-001", "snapshot/files", "a non-empty sequence", None)
    members: list[SourceFileHash] = []
    for spec in files:
        if not isinstance(spec, SourceFileSpec):
            _wrong("E-SCHEMA-001", "snapshot/files", "SourceFileSpec instances",
                   type(spec).__name__)
        target = path / spec.path
        if not target.is_file():
            _wrong("E-REF-001", f"snapshot/{spec.path}", "a present local source file", None)
        length, digest = _sha256_file(target)
        if length <= 0:
            _wrong("E-REF-001", f"snapshot/{spec.path}", "a non-empty local source file", length)
        members.append(
            SourceFileHash(path=spec.path, role=spec.role, bytes=length, sha256=digest)
        )
    return tuple(sorted(members, key=lambda member: member.path))


@dataclass(frozen=True)
class DataSnapshot:
    """Frozen byte identity of the local PRISM/DepMap snapshot and reader layer."""

    schema: str
    snapshot_id: str
    release: str
    reader_version: str
    profile: str
    files: tuple[SourceFileHash, ...]
    dataset_digest: str
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != SNAPSHOT_SCHEMA:
            _wrong("E-SCHEMA-001", "snapshot/schema", SNAPSHOT_SCHEMA, self.schema)
        _text(self.snapshot_id, "snapshot/snapshot_id")
        _text(self.release, "snapshot/release")
        _text(self.reader_version, "snapshot/reader_version")
        if self.profile not in PROFILES:
            _wrong("E-SCHEMA-001", "snapshot/profile", list(PROFILES), self.profile)
        if not isinstance(self.files, tuple) or not self.files:
            _wrong("E-SCHEMA-001", "snapshot/files", "a non-empty tuple", self.files)
        for member in self.files:
            if not isinstance(member, SourceFileHash):
                _wrong("E-SCHEMA-001", "snapshot/files", "SourceFileHash instances",
                       type(member).__name__)
        if [member.path for member in self.files] != sorted(
            member.path for member in self.files
        ):
            _wrong("E-SCHEMA-001", "snapshot/files", "path-sorted members",
                   [member.path for member in self.files])
        roles = {member.role for member in self.files}
        if not roles >= _REQUIRED_SOURCE_ROLES:
            _wrong("E-REF-001", "snapshot/files",
                   f"members covering {sorted(_REQUIRED_SOURCE_ROLES)}",
                   sorted(_REQUIRED_SOURCE_ROLES - roles))
        if len({member.path for member in self.files}) != len(self.files):
            _wrong("E-MAP-001", "snapshot/files", "unique member paths",
                   [member.path for member in self.files])
        _sha256(self.dataset_digest, "snapshot/dataset_digest")
        object.__setattr__(self, "digest_value", stable_digest(self._payload()))

    @property
    def digest(self) -> str:
        return self.digest_value

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "snapshot_id": self.snapshot_id,
            "release": self.release,
            "reader_version": self.reader_version,
            "profile": self.profile,
            "files": [member.to_dict() for member in self.files],
            "dataset_digest": self.dataset_digest,
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["digest"] = self.digest
        return payload


def freeze_data_snapshot(
    root: str | Path,
    *,
    profile: str,
    dataset_digest: str,
    files: Sequence[SourceFileSpec] = SOURCE_FILES,
) -> DataSnapshot:
    """Hash the declared local source members into a frozen snapshot record."""

    if profile not in PROFILES:
        _wrong("E-SCHEMA-001", "snapshot/profile", list(PROFILES), profile)
    _sha256(dataset_digest, "snapshot/dataset_digest")
    members = hash_source_files(root, files=files)
    return DataSnapshot(
        schema=SNAPSHOT_SCHEMA,
        snapshot_id=stage_o_data.SNAPSHOT_ID,
        release=stage_o_data.SNAPSHOT_RELEASE,
        reader_version=stage_o_data.READER_VERSION,
        profile=profile,
        files=members,
        dataset_digest=dataset_digest,
    )


def verify_data_snapshot(snapshot: DataSnapshot, root: str | Path) -> tuple[str, ...]:
    """Return drift/absence codes for one snapshot against a local root."""

    if not isinstance(snapshot, DataSnapshot):
        return ("snapshot_invalid",)
    path = Path(str(root))
    violations: list[str] = []
    for member in snapshot.files:
        target = path / member.path
        if not target.is_file():
            violations.append(f"source_file_missing:{member.path}")
            continue
        length, digest = _sha256_file(target)
        if length != member.bytes or digest != member.sha256:
            violations.append(f"source_file_drift:{member.path}")
    if snapshot.digest != stable_digest(snapshot._payload()):
        violations.append("snapshot_digest_invalid")
    return tuple(sorted(set(violations)))


# ---------------------------------------------------------------------------
# EMA / claim identity


EFFECT_MEASURES: tuple[str, ...] = ("log2_fold_change",)
ENDPOINTS: tuple[str, ...] = ("relative_viability",)
DIRECTION_POLICIES: tuple[str, ...] = ("retain_all_observed_signs",)
LFC_SIGN_POLICIES: tuple[str, ...] = ("scored_without_sign_exclusion",)
EMA_STATEMENT = (
    "Two-arm revision of the ERK amplitude claim: arm A fixes the drug-level "
    "effective maximum inhibition at e_j = 1 (historical complete-inhibition "
    "reference); arm B uses an independent target-engagement anchor to pin "
    "e_j per drug and tests whether the shared readout amplitude G and the "
    "drug amplitudes reproduce observed dose-level log2 viability fold "
    "changes. Positive and negative LFC are scored without sign exclusion."
)


def erk_structure_digest() -> str:
    """Return the frozen ERK structure digest a claim is bound to."""

    module = stage_o_graph.ERK_MODULE
    return stable_digest(
        {
            "module_id": module.module_id,
            "version": module.version,
            "nodes": [node.node_id for node in module.nodes],
            "edges": [edge.to_dict() for edge in module.edges],
            "readouts": [readout.to_dict() for readout in module.readouts],
            "feedback_solutions": [
                solution.to_dict() for solution in module.feedback_solutions
            ],
        }
    )


@dataclass(frozen=True)
class EffectMeasureAssertion:
    """The EMA / claim identity frozen before the sealed inner side is opened."""

    schema: str
    claim_id: str
    claim_version: str
    statement: str
    effect_measure: str
    endpoint: str
    direction_policy: str
    positive_lfc_policy: str
    data_snapshot_digest: str
    structure_digest: str
    frozen_before_unseal: bool
    forbidden_claims: tuple[str, ...]
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != EMA_SCHEMA:
            _wrong("E-SCHEMA-001", "ema/schema", EMA_SCHEMA, self.schema)
        _text(self.claim_id, "ema/claim_id", pattern=re.compile(r"^[a-z0-9][a-z0-9_.:-]{2,63}$"))
        _text(self.claim_version, "ema/claim_version")
        _text(self.statement, "ema/statement")
        if self.effect_measure not in EFFECT_MEASURES:
            _wrong("E-SCHEMA-001", "ema/effect_measure", list(EFFECT_MEASURES),
                   self.effect_measure)
        if self.endpoint not in ENDPOINTS:
            _wrong("E-SCHEMA-001", "ema/endpoint", list(ENDPOINTS), self.endpoint)
        if self.direction_policy not in DIRECTION_POLICIES:
            _wrong("E-SCHEMA-001", "ema/direction_policy", list(DIRECTION_POLICIES),
                   self.direction_policy)
        if self.positive_lfc_policy not in LFC_SIGN_POLICIES:
            _wrong("E-SCHEMA-001", "ema/positive_lfc_policy", list(LFC_SIGN_POLICIES),
                   self.positive_lfc_policy)
        _sha256(self.data_snapshot_digest, "ema/data_snapshot_digest")
        _sha256(self.structure_digest, "ema/structure_digest")
        if self.frozen_before_unseal is not True:
            _wrong(
                "E-CLAIM-001",
                "ema/frozen_before_unseal",
                True,
                self.frozen_before_unseal,
                remedy="A claim identity must be frozen before any sealed-side observation is read.",
            )
        _sequence_of_text(self.forbidden_claims, "ema/forbidden_claims", minimum=1)
        unknown = set(self.forbidden_claims) - FORBIDDEN_CLAIMS
        if unknown:
            _wrong("E-CLAIM-001", "ema/forbidden_claims", sorted(FORBIDDEN_CLAIMS), sorted(unknown))
        object.__setattr__(self, "digest_value", stable_digest(self._payload()))

    @property
    def digest(self) -> str:
        return self.digest_value

    def claim_identity(self) -> Mapping[str, Any]:
        """Return the immutable claim identity tuple used by downstream reports."""

        return MappingProxyType(
            {
                "claim_id": self.claim_id,
                "claim_version": self.claim_version,
                "effect_measure": self.effect_measure,
                "endpoint": self.endpoint,
                "data_snapshot_digest": self.data_snapshot_digest,
                "structure_digest": self.structure_digest,
            }
        )

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "claim_id": self.claim_id,
            "claim_version": self.claim_version,
            "statement": self.statement,
            "effect_measure": self.effect_measure,
            "endpoint": self.endpoint,
            "direction_policy": self.direction_policy,
            "positive_lfc_policy": self.positive_lfc_policy,
            "data_snapshot_digest": self.data_snapshot_digest,
            "structure_digest": self.structure_digest,
            "frozen_before_unseal": self.frozen_before_unseal,
            "forbidden_claims": list(self.forbidden_claims),
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["digest"] = self.digest
        return payload


def build_ema_claim(
    data: DataSnapshot,
    *,
    claim_id: str = DEFAULT_CLAIM_ID,
    claim_version: str = CONTRACT_VERSION,
    statement: str = EMA_STATEMENT,
) -> EffectMeasureAssertion:
    """Build the frozen EMA / claim identity from a frozen data snapshot."""

    if not isinstance(data, DataSnapshot):
        _wrong("E-SCHEMA-001", "ema/data", "a DataSnapshot", type(data).__name__)
    return EffectMeasureAssertion(
        schema=EMA_SCHEMA,
        claim_id=claim_id,
        claim_version=claim_version,
        statement=statement,
        effect_measure="log2_fold_change",
        endpoint="relative_viability",
        direction_policy="retain_all_observed_signs",
        positive_lfc_policy="scored_without_sign_exclusion",
        data_snapshot_digest=data.digest,
        structure_digest=erk_structure_digest(),
        frozen_before_unseal=True,
        forbidden_claims=tuple(sorted(FORBIDDEN_CLAIMS)),
    )


# ---------------------------------------------------------------------------
# Identity and alias resolution


def normalise_drug_name(value: str) -> str:
    """Normalise a drug name without dropping any declared alias variant.

    NFKC normalisation, whitespace collapsing and case folding are the only
    transforms; salt/batch tokens are *not* stripped, so a genuine chemical
    difference is never silently merged into another entity.
    """

    text = _text(value, "identity/drug_name")
    text = unicodedata.normalize("NFKC", text).strip().casefold()
    return " ".join(text.split())


def compound_alias_names(compound: stage_o_data.CompoundRecord) -> tuple[str, ...]:
    """Return every declared normalised name alias of one O-1 compound."""

    if not isinstance(compound, stage_o_data.CompoundRecord):
        _wrong("E-SCHEMA-001", "identity/compound", "a CompoundRecord",
               type(compound).__name__)
    names = {normalise_drug_name(compound.name)}
    for name in compound.names:
        names.add(normalise_drug_name(name))
    names.discard("")
    return tuple(sorted(names))


def alias_groups(
    compounds: Sequence[stage_o_data.CompoundRecord],
) -> tuple[tuple[str, ...], ...]:
    """Group compounds by every declared alias and by canonical Broad ID core.

    The O-1 audit's alias finding is fixed here: the representative ``name`` is
    not the only identity column.  Two canonical entities that share any
    declared name (or are the same canonical entity) are one conservative split
    group, so an alias can never leak a drug across folds.
    """

    if not isinstance(compounds, Sequence) or not compounds:
        _wrong("E-SCHEMA-001", "identity/compounds", "a non-empty compound sequence", None)
    ids = [compound.compound_id for compound in compounds]
    if len(set(ids)) != len(ids):
        _wrong("E-MAP-001", "identity/compounds", "unique canonical compound ids", None)
    parent: dict[str, str] = {compound_id: compound_id for compound_id in ids}

    def find(item: str) -> str:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[max(left_root, right_root)] = min(left_root, right_root)

    by_alias: dict[str, list[str]] = {}
    for compound in compounds:
        for alias in compound_alias_names(compound):
            by_alias.setdefault(alias, []).append(compound.compound_id)
    for members in by_alias.values():
        for other in members[1:]:
            union(members[0], other)
    grouped: dict[str, list[str]] = {}
    for compound_id in ids:
        grouped.setdefault(find(compound_id), []).append(compound_id)
    return tuple(tuple(sorted(members)) for members in sorted(grouped.values()))


def resolve_compound(
    reference: str,
    compounds: Sequence[stage_o_data.CompoundRecord],
) -> stage_o_data.CompoundRecord:
    """Resolve an exact canonical id or a unique declared name alias.

    A missing reference raises ``E-REF-001``; a reference that resolves to more
    than one canonical entity raises ``E-MAP-001`` because the contract never
    guesses which chemical entity an ambiguous name meant.
    """

    text = _text(reference, "identity/reference")
    exact = [compound for compound in compounds if compound.compound_id == text]
    if exact:
        return exact[0]
    normalised = normalise_drug_name(text)
    matches = [
        compound
        for compound in compounds
        if normalised in compound_alias_names(compound)
    ]
    if not matches:
        _wrong("E-REF-001", "identity/reference", "a declared canonical id or name alias", text)
    if len(matches) > 1:
        _wrong(
            "E-MAP-001",
            "identity/reference",
            "a reference resolving to one canonical chemical entity",
            sorted(compound.compound_id for compound in matches),
            remedy="An ambiguous alias is refused instead of merged across entities.",
        )
    return matches[0]


@dataclass(frozen=True)
class IdentityAudit:
    """Frozen identity/alias audit of the O-1 dataset and its two outer folds."""

    schema: str
    alias_groups: tuple[tuple[str, ...], ...]
    missing_identity: tuple[str, ...]
    alias_collisions: tuple[str, ...]
    same_drug_cross_fold: tuple[tuple[str, ...], ...]
    same_cell_cross_fold: tuple[str, ...]
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != "cytoweave.stage_o.3b_identity/v1":
            _wrong("E-SCHEMA-001", "identity/schema",
                   "cytoweave.stage_o.3b_identity/v1", self.schema)
        for group in self.alias_groups:
            _sequence_of_text(group, "identity/alias_groups", minimum=1,
                              pattern=_BROAD_ID)
        for values, label, pattern in (
            (self.missing_identity, "identity/missing_identity", _BROAD_ID),
            (self.same_cell_cross_fold, "identity/same_cell_cross_fold", _DEPMAP_ID),
            (self.alias_collisions, "identity/alias_collisions", None),
        ):
            _sequence_of_text(values, label, pattern=pattern)
        for group in self.same_drug_cross_fold:
            _sequence_of_text(group, "identity/same_drug_cross_fold", minimum=2,
                              pattern=_BROAD_ID)
        object.__setattr__(self, "digest_value", stable_digest(self._payload()))

    @property
    def digest(self) -> str:
        return self.digest_value

    @property
    def ok(self) -> bool:
        return not (
            self.missing_identity
            or self.alias_collisions
            or self.same_drug_cross_fold
            or self.same_cell_cross_fold
        )

    def violations(self) -> tuple[str, ...]:
        payload: list[str] = []
        payload.extend(f"missing_identity:{item}" for item in self.missing_identity)
        payload.extend(f"alias_collision:{item}" for item in self.alias_collisions)
        payload.extend(
            "same_drug_cross_fold:" + "|".join(group) for group in self.same_drug_cross_fold
        )
        payload.extend(
            f"same_cell_cross_fold:{item}" for item in self.same_cell_cross_fold
        )
        return tuple(sorted(set(payload)))

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "alias_groups": [list(group) for group in self.alias_groups],
            "missing_identity": list(self.missing_identity),
            "alias_collisions": list(self.alias_collisions),
            "same_drug_cross_fold": [list(group) for group in self.same_drug_cross_fold],
            "same_cell_cross_fold": list(self.same_cell_cross_fold),
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["ok"] = self.ok
        payload["violations"] = list(self.violations())
        payload["digest"] = self.digest
        return payload


def audit_dataset_identity(dataset: stage_o_data.StageODataset) -> IdentityAudit:
    """Audit the O-1 dataset identity columns and the two outer folds."""

    if not isinstance(dataset, stage_o_data.StageODataset):
        _wrong("E-SCHEMA-001", "identity/dataset", "a StageODataset",
               type(dataset).__name__)
    groups = alias_groups(dataset.compounds)
    group_of: dict[str, tuple[str, ...]] = {}
    for group in groups:
        for compound_id in group:
            group_of[compound_id] = group
    alias_collisions: list[str] = []
    missing_identity: list[str] = []
    for compound in dataset.compounds:
        raw_names = {compound.name} | set(compound.names)
        normalised = {normalise_drug_name(name) for name in raw_names}
        normalised.discard("")
        if not normalised:
            missing_identity.append(compound.compound_id)
        if len(normalised) != len(raw_names - {""}):
            alias_collisions.append(compound.compound_id)
    train = set(dataset.splits.drug.train_compounds)
    cross_fold: list[tuple[str, ...]] = []
    seen_groups: set[tuple[str, ...]] = set()
    for group in groups:
        if group in seen_groups:
            continue
        seen_groups.add(group)
        sides = {compound_id in train for compound_id in group}
        if len(sides) > 1:
            cross_fold.append(group)
    cell_train = set(dataset.splits.cell.train_ids)
    cell_validation = set(dataset.splits.cell.validation_ids)
    same_cell = tuple(sorted(cell_train & cell_validation))
    return IdentityAudit(
        schema="cytoweave.stage_o.3b_identity/v1",
        alias_groups=groups,
        missing_identity=tuple(sorted(set(missing_identity))),
        alias_collisions=tuple(sorted(set(alias_collisions))),
        same_drug_cross_fold=tuple(cross_fold),
        same_cell_cross_fold=same_cell,
    )


# ---------------------------------------------------------------------------
# Drug candidate window


def _declared_moa_tokens(moa: str | None) -> tuple[str, ...]:
    if moa is None:
        return ()
    tokens = [" ".join(token.strip().lower().split()) for token in moa.split(",")]
    return tuple(token for token in tokens if token)


def _declared_targets(compound: stage_o_data.CompoundRecord) -> tuple[str, ...]:
    return tuple(sorted({gene for gene in compound.targets if gene and gene != "NA"}))


def _compound_doses(
    dataset: stage_o_data.StageODataset, compound_id: str
) -> tuple[float, ...]:
    return tuple(
        sorted(
            {
                condition.dose_uM
                for condition in dataset.table.conditions
                if condition.compound_id == compound_id
            }
        )
    )


def classify_compound(
    dataset: stage_o_data.StageODataset,
    compound: stage_o_data.CompoundRecord,
) -> tuple[str | None, tuple[str, ...]]:
    """Return ``(drug_class, exclusion_reasons)`` under the frozen O-2 policy.

    Only exact O-2 MOA tokens are admitted; multi-token MOA, missing/conflicting
    targets and doses outside the O-2 admissible micro-molar window are
    excluded with an auditable reason.  No response value and no holdout cell
    is read here.
    """

    tokens = _declared_moa_tokens(compound.moa)
    targets = _declared_targets(compound)
    doses = _compound_doses(dataset, compound.compound_id)
    lower, upper = stage_o_registry.ADMISSIBLE_DOSE_INTERVAL_UM
    reasons: list[str] = []
    drug_class: str | None = None
    if not tokens:
        reasons.append("moa_not_declared")
    elif len(tokens) > 1:
        reasons.append("multi_moa_annotation")
        drug_class = CLASS_BY_MOA_TOKEN.get(tokens[0])
    else:
        drug_class = CLASS_BY_MOA_TOKEN.get(tokens[0])
        if drug_class is None:
            reasons.append("moa_token_not_erk_class")
    if not targets:
        reasons.append("target_annotation_missing")
    elif drug_class is not None and not set(targets) <= CLASS_TARGET_GENES[drug_class]:
        reasons.append("target_class_conflict")
    if not doses or any(not (lower < dose <= upper) for dose in doses):
        reasons.append("dose_interval_out_of_range")
    return drug_class, tuple(sorted(set(reasons)))


@dataclass(frozen=True)
class DrugCandidate:
    """One frozen RAF/MEK candidate with full aliases and pre-registered anchors."""

    compound_id: str
    name: str
    aliases: tuple[str, ...]
    broad_ids: tuple[str, ...]
    drug_class: str
    target_node: str
    admissible_dose_interval_uM: tuple[float, float]
    training_potency_reference_uM: float | None
    potency_reference_source: str
    anchor_id: str | None
    digest_value: str = ""

    def __post_init__(self) -> None:
        _text(self.compound_id, "candidate/compound_id", pattern=_BROAD_ID)
        _text(self.name, "candidate/name")
        _sequence_of_text(self.aliases, "candidate/aliases", minimum=1)
        for alias in self.aliases:
            if alias != normalise_drug_name(alias):
                _wrong("E-SCHEMA-001", "candidate/aliases", "normalised aliases", alias)
        if normalise_drug_name(self.name) not in self.aliases:
            _wrong("E-MAP-001", "candidate/aliases",
                   "the representative name inside the alias set", self.name)
        _sequence_of_text(self.broad_ids, "candidate/broad_ids", minimum=1,
                          pattern=_BROAD_ID)
        if self.drug_class not in ADMITTED_DRUG_CLASSES:
            _wrong("E-SCHEMA-001", "candidate/drug_class",
                   list(ADMITTED_DRUG_CLASSES), self.drug_class)
        if self.target_node != TARGET_NODE_BY_CLASS[self.drug_class]:
            _wrong("E-MAP-001", "candidate/target_node",
                   TARGET_NODE_BY_CLASS[self.drug_class], self.target_node)
        if (
            not isinstance(self.admissible_dose_interval_uM, tuple)
            or len(self.admissible_dose_interval_uM) != 2
        ):
            _wrong("E-SCHEMA-001", "candidate/admissible_dose_interval_uM",
                   "(lower, upper)", self.admissible_dose_interval_uM)
        lower = _number(self.admissible_dose_interval_uM[0],
                        "candidate/admissible_dose_interval_uM/lower")
        upper = _number(self.admissible_dose_interval_uM[1],
                        "candidate/admissible_dose_interval_uM/upper")
        declared = stage_o_registry.ADMISSIBLE_DOSE_INTERVAL_UM
        if not (declared[0] <= lower < upper <= declared[1]):
            _wrong("E-NUM-001", "candidate/admissible_dose_interval_uM",
                   f"an ordered interval inside {declared}", (lower, upper))
        object.__setattr__(self, "admissible_dose_interval_uM", (lower, upper))
        if self.potency_reference_source not in POTENCY_REFERENCE_SOURCES:
            _wrong("E-SCHEMA-001", "candidate/potency_reference_source",
                   list(POTENCY_REFERENCE_SOURCES), self.potency_reference_source)
        if self.training_potency_reference_uM is None:
            if self.potency_reference_source != "unavailable":
                _wrong("E-MAP-001", "candidate/potency_reference_source",
                       "'unavailable' when no reference is declared",
                       self.potency_reference_source)
        else:
            reference = _positive(self.training_potency_reference_uM,
                                  "candidate/training_potency_reference_uM")
            object.__setattr__(self, "training_potency_reference_uM", reference)
            if self.potency_reference_source == "unavailable":
                _wrong("E-MAP-001", "candidate/potency_reference_source",
                       "a declared reference source", self.potency_reference_source)
        _optional_text(self.anchor_id, "candidate/anchor_id")
        if self.anchor_id is not None and not _LOWER_ID.fullmatch(self.anchor_id):
            _wrong("E-SCHEMA-001", "candidate/anchor_id", "a lowercase identifier",
                   self.anchor_id)
        object.__setattr__(self, "digest_value", stable_digest(self._payload()))

    @property
    def digest(self) -> str:
        return self.digest_value

    @property
    def anchored(self) -> bool:
        return self.anchor_id is not None

    def _payload(self) -> dict[str, Any]:
        return {
            "compound_id": self.compound_id,
            "name": self.name,
            "aliases": list(self.aliases),
            "broad_ids": list(self.broad_ids),
            "drug_class": self.drug_class,
            "target_node": self.target_node,
            "admissible_dose_interval_uM": list(self.admissible_dose_interval_uM),
            "training_potency_reference_uM": self.training_potency_reference_uM,
            "potency_reference_source": self.potency_reference_source,
            "anchor_id": self.anchor_id,
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["digest"] = self.digest
        return payload


def build_drug_candidate(
    compound: stage_o_data.CompoundRecord,
    *,
    drug_class: str,
    training_potency_reference_uM: float | None = None,
    potency_reference_source: str = "unavailable",
    anchor_id: str | None = None,
) -> DrugCandidate:
    """Build one candidate from an O-1 compound record and its frozen fields."""

    if not isinstance(compound, stage_o_data.CompoundRecord):
        _wrong("E-SCHEMA-001", "candidate/compound", "a CompoundRecord",
               type(compound).__name__)
    aliases = compound_alias_names(compound)
    spec = stage_o_registry.DRUG_CLASS_MAP.get(drug_class)
    if spec is None:
        _wrong("E-MAP-001", "candidate/drug_class", list(ADMITTED_DRUG_CLASSES), drug_class)
    return DrugCandidate(
        compound_id=compound.compound_id,
        name=compound.name,
        aliases=aliases,
        broad_ids=compound.broad_ids,
        drug_class=drug_class,
        target_node=spec.target_node,
        admissible_dose_interval_uM=tuple(
            stage_o_registry.ADMISSIBLE_DOSE_INTERVAL_UM
        ),
        training_potency_reference_uM=training_potency_reference_uM,
        potency_reference_source=potency_reference_source,
        anchor_id=anchor_id,
    )


@dataclass(frozen=True)
class DrugExclusion:
    """One O-1 compound excluded from the frozen candidate window with reasons."""

    compound_id: str
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        _text(self.compound_id, "exclusion/compound_id", pattern=_BROAD_ID)
        _sequence_of_text(self.reasons, "exclusion/reasons", minimum=1)
        unknown = set(self.reasons) - set(CANDIDATE_EXCLUSION_REASONS)
        if unknown:
            _wrong("E-SCHEMA-001", "exclusion/reasons",
                   list(CANDIDATE_EXCLUSION_REASONS), sorted(unknown))

    def to_dict(self) -> dict[str, Any]:
        return {"compound_id": self.compound_id, "reasons": list(self.reasons)}


@dataclass(frozen=True)
class DrugCandidateWindow:
    """The frozen RAF/MEK candidate window, built before any holdout read."""

    schema: str
    snapshot_digest: str
    profile: str
    fold_scope: str
    candidates: tuple[DrugCandidate, ...]
    exclusions: tuple[DrugExclusion, ...]
    holdout_used: bool
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != CANDIDATE_WINDOW_SCHEMA:
            _wrong("E-SCHEMA-001", "window/schema", CANDIDATE_WINDOW_SCHEMA, self.schema)
        _sha256(self.snapshot_digest, "window/snapshot_digest")
        if self.profile not in PROFILES:
            _wrong("E-SCHEMA-001", "window/profile", list(PROFILES), self.profile)
        if self.fold_scope != "o1_drug_train_side_known":
            _wrong("E-SCHEMA-001", "window/fold_scope",
                   "o1_drug_train_side_known", self.fold_scope)
        if not isinstance(self.candidates, tuple) or not self.candidates:
            _wrong("E-SCHEMA-001", "window/candidates", "a non-empty tuple", self.candidates)
        ids = [candidate.compound_id for candidate in self.candidates]
        if ids != sorted(set(ids)):
            _wrong("E-MAP-001", "window/candidates", "sorted unique compound ids", ids)
        alias_owner: dict[str, str] = {}
        for candidate in self.candidates:
            if not isinstance(candidate, DrugCandidate):
                _wrong("E-SCHEMA-001", "window/candidates", "DrugCandidate instances",
                       type(candidate).__name__)
            for alias in candidate.aliases:
                owner = alias_owner.setdefault(alias, candidate.compound_id)
                if owner != candidate.compound_id:
                    _wrong(
                        "E-MAP-001",
                        "window/aliases",
                        "one candidate per normalised alias",
                        f"{alias!r} -> {owner!r} and {candidate.compound_id!r}",
                        remedy="An alias that names two candidate entities is refused.",
                    )
        if not isinstance(self.exclusions, tuple):
            _wrong("E-SCHEMA-001", "window/exclusions", "a tuple", type(self.exclusions).__name__)
        exclusion_ids = [item.compound_id for item in self.exclusions]
        if exclusion_ids != sorted(set(exclusion_ids)):
            _wrong("E-MAP-001", "window/exclusions", "sorted unique compound ids",
                   exclusion_ids)
        for item in self.exclusions:
            if not isinstance(item, DrugExclusion):
                _wrong("E-SCHEMA-001", "window/exclusions", "DrugExclusion instances",
                       type(item).__name__)
        if set(ids) & set(exclusion_ids):
            _wrong("E-MAP-001", "window/exclusions",
                   "candidates and exclusions are disjoint", sorted(set(ids) & set(exclusion_ids)))
        if not self.holdout_used:
            pass
        else:
            _wrong(
                "E-SPLIT-001",
                "window/holdout_used",
                False,
                True,
                remedy="The frozen candidate window never reads a holdout observation.",
            )
        object.__setattr__(self, "digest_value", stable_digest(self._payload()))

    @property
    def digest(self) -> str:
        return self.digest_value

    @property
    def compound_ids(self) -> tuple[str, ...]:
        return tuple(candidate.compound_id for candidate in self.candidates)

    @property
    def unanchored_compound_ids(self) -> tuple[str, ...]:
        return tuple(candidate.compound_id for candidate in self.candidates
                     if not candidate.anchored)

    def candidate(self, compound_id: str) -> DrugCandidate:
        for item in self.candidates:
            if item.compound_id == compound_id:
                return item
        _wrong("E-REF-001", "window/candidate", "a declared candidate compound id",
               compound_id)

    def by_class(self, drug_class: str) -> tuple[DrugCandidate, ...]:
        if drug_class not in ADMITTED_DRUG_CLASSES:
            _wrong("E-MAP-001", "window/drug_class", list(ADMITTED_DRUG_CLASSES), drug_class)
        return tuple(item for item in self.candidates if item.drug_class == drug_class)

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "snapshot_digest": self.snapshot_digest,
            "profile": self.profile,
            "fold_scope": self.fold_scope,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "exclusions": [exclusion.to_dict() for exclusion in self.exclusions],
            "holdout_used": self.holdout_used,
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["digest"] = self.digest
        payload["unanchored_compound_ids"] = list(self.unanchored_compound_ids)
        return payload


def build_candidate_window(
    dataset: stage_o_data.StageODataset,
    *,
    snapshot_digest: str,
    profile: str,
    potency_reference: Mapping[str, float] | None = None,
    train_compound_ids: Iterable[str] | None = None,
    anchors: Mapping[str, str] | None = None,
) -> DrugCandidateWindow:
    """Freeze the RAF/MEK candidate window on the O-1 drug training side.

    No response value and no holdout cell is consulted: classification uses the
    frozen O-2 MOA/target/dose-interval policy and the O-1 drug split.  The
    ``potency_reference`` mapping is the pre-registered training-profile
    ``K_ref`` per compound (used only by the admission gate); ``anchors`` maps
    a compound to its frozen anchor id.  A candidate without any of these stays
    explicit (``None``) so the contract can stop instead of inventing one.
    """

    if not isinstance(dataset, stage_o_data.StageODataset):
        _wrong("E-SCHEMA-001", "window/dataset", "a StageODataset",
               type(dataset).__name__)
    if profile not in PROFILES:
        _wrong("E-SCHEMA-001", "window/profile", list(PROFILES), profile)
    _sha256(snapshot_digest, "window/snapshot_digest")
    train_ids = (
        set(dataset.splits.drug.train_compounds)
        if train_compound_ids is None
        else set(train_compound_ids)
    )
    if not train_ids <= set(dataset.splits.drug.train_compounds):
        _wrong("E-SPLIT-001", "window/train_compound_ids",
               "the frozen O-1 drug training fold",
               sorted(train_ids - set(dataset.splits.drug.train_compounds)))
    references = dict(potency_reference or {})
    anchor_map = dict(anchors or {})
    for compound_id, value in references.items():
        _text(compound_id, "window/potency_reference/key", pattern=_BROAD_ID)
        _positive(value, f"window/potency_reference/{compound_id}")
    for compound_id, anchor_id in anchor_map.items():
        _text(compound_id, "window/anchors/key", pattern=_BROAD_ID)
        _text(anchor_id, f"window/anchors/{compound_id}", pattern=_LOWER_ID)
    candidates: list[DrugCandidate] = []
    exclusions: list[DrugExclusion] = []
    for compound in dataset.compounds:
        drug_class, reasons = classify_compound(dataset, compound)
        if compound.compound_id not in train_ids:
            reasons = tuple(sorted(set(reasons) | {"drug_fold_validation_side"}))
            exclusions.append(DrugExclusion(compound_id=compound.compound_id,
                                            reasons=reasons))
            continue
        if reasons or drug_class is None:
            exclusions.append(DrugExclusion(compound_id=compound.compound_id,
                                            reasons=reasons or ("moa_not_declared",)))
            continue
        reference = references.get(compound.compound_id)
        source = "training_profile_logistic_fit" if reference is not None else "unavailable"
        candidates.append(
            build_drug_candidate(
                compound,
                drug_class=drug_class,
                training_potency_reference_uM=reference,
                potency_reference_source=source,
                anchor_id=anchor_map.get(compound.compound_id),
            )
        )
    return DrugCandidateWindow(
        schema=CANDIDATE_WINDOW_SCHEMA,
        snapshot_digest=snapshot_digest,
        profile=profile,
        fold_scope="o1_drug_train_side_known",
        candidates=tuple(sorted(candidates, key=lambda item: item.compound_id)),
        exclusions=tuple(sorted(exclusions, key=lambda item: item.compound_id)),
        holdout_used=False,
    )


# ---------------------------------------------------------------------------
# Independent target-inhibition anchors


@dataclass(frozen=True)
class TargetInhibitionAnchor:
    """One independent, verified target-inhibition measurement pinning ``e_j``.

    The anchor is the only admissible source of an absolute drug-level
    ``e_j``: it must be independent of the frozen viability readout, verified,
    and it records the concentration, background and context of the measured
    maximal inhibition fraction.  ``G * e_j`` is not separable without it.
    """

    anchor_id: str
    compound_id: str
    target_node: str
    target_genes: tuple[str, ...]
    source_kind: str
    source_reference: str
    verified: bool
    independent_of_viability_readout: bool
    concentration_uM: float
    measured_inhibition_fraction: float
    inhibition_interval: tuple[float, float]
    background: str
    context: str
    measured_at: str
    digest_value: str = ""

    def __post_init__(self) -> None:
        _text(self.anchor_id, "anchor/anchor_id", pattern=_LOWER_ID)
        _text(self.compound_id, "anchor/compound_id", pattern=_BROAD_ID)
        if self.target_node not in TARGET_NODE_BY_CLASS.values():
            _wrong("E-MAP-001", "anchor/target_node",
                   sorted(set(TARGET_NODE_BY_CLASS.values())), self.target_node)
        _sequence_of_text(self.target_genes, "anchor/target_genes", minimum=1,
                          pattern=_GENE)
        expected_genes = next(
            genes
            for drug_class, genes in CLASS_TARGET_GENES.items()
            if TARGET_NODE_BY_CLASS[drug_class] == self.target_node
        )
        if not set(self.target_genes) <= expected_genes:
            _wrong("E-MAP-001", "anchor/target_genes", sorted(expected_genes),
                   sorted(self.target_genes))
        if self.source_kind not in ANCHOR_SOURCE_KINDS:
            _wrong("E-SCHEMA-001", "anchor/source_kind", list(ANCHOR_SOURCE_KINDS),
                   self.source_kind)
        _text(self.source_reference, "anchor/source_reference")
        if self.verified is not True:
            _wrong(
                "E-EVIDENCE-001",
                "anchor/verified",
                True,
                self.verified,
                remedy="An unverified anchor cannot pin e_j; arm B is NOT_TESTABLE.",
            )
        if self.independent_of_viability_readout is not True:
            _wrong(
                "E-EVIDENCE-001",
                "anchor/independent_of_viability_readout",
                True,
                self.independent_of_viability_readout,
                remedy="The PRISM viability readout cannot serve as its own target-inhibition anchor.",
            )
        concentration = _positive(self.concentration_uM, "anchor/concentration_uM")
        lower_bound, upper_bound = stage_o_registry.ADMISSIBLE_DOSE_INTERVAL_UM
        if not lower_bound < concentration <= upper_bound:
            _wrong("E-NUM-001", "anchor/concentration_uM",
                   f"a concentration inside {stage_o_registry.ADMISSIBLE_DOSE_INTERVAL_UM}",
                   concentration)
        fraction = _fraction(self.measured_inhibition_fraction,
                             "anchor/measured_inhibition_fraction")
        if not 0.0 < fraction <= 1.0:
            _wrong("E-NUM-001", "anchor/measured_inhibition_fraction",
                   "a fraction in (0, 1]", fraction)
        if (
            not isinstance(self.inhibition_interval, tuple)
            or len(self.inhibition_interval) != 2
        ):
            _wrong("E-SCHEMA-001", "anchor/inhibition_interval", "(lower, upper)",
                   self.inhibition_interval)
        interval_lower = _fraction(self.inhibition_interval[0],
                                   "anchor/inhibition_interval/lower")
        interval_upper = _fraction(self.inhibition_interval[1],
                                   "anchor/inhibition_interval/upper")
        if not interval_lower <= fraction <= interval_upper:
            _wrong("E-NUM-001", "anchor/inhibition_interval",
                   "an interval containing the measured fraction",
                   (interval_lower, interval_upper, fraction))
        object.__setattr__(self, "inhibition_interval", (interval_lower, interval_upper))
        object.__setattr__(self, "concentration_uM", concentration)
        object.__setattr__(self, "measured_inhibition_fraction", fraction)
        _text(self.background, "anchor/background")
        _text(self.context, "anchor/context")
        _date(self.measured_at, "anchor/measured_at")
        object.__setattr__(self, "digest_value", stable_digest(self._payload()))

    @property
    def digest(self) -> str:
        return self.digest_value

    @property
    def e_max(self) -> float:
        """Return the anchored effective maximum inhibition ``e_j``."""

        return self.measured_inhibition_fraction

    def _payload(self) -> dict[str, Any]:
        return {
            "anchor_id": self.anchor_id,
            "compound_id": self.compound_id,
            "target_node": self.target_node,
            "target_genes": list(self.target_genes),
            "source_kind": self.source_kind,
            "source_reference": self.source_reference,
            "verified": self.verified,
            "independent_of_viability_readout": self.independent_of_viability_readout,
            "concentration_uM": self.concentration_uM,
            "measured_inhibition_fraction": self.measured_inhibition_fraction,
            "inhibition_interval": list(self.inhibition_interval),
            "background": self.background,
            "context": self.context,
            "measured_at": self.measured_at,
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["e_max"] = self.e_max
        payload["digest"] = self.digest
        return payload


def build_target_inhibition_anchor(
    compound_id: str,
    target_node: str,
    *,
    anchor_id: str,
    source_kind: str = "independent_target_engagement_assay",
    source_reference: str,
    concentration_uM: float,
    measured_inhibition_fraction: float,
    inhibition_interval: tuple[float, float] | None = None,
    target_genes: tuple[str, ...] | None = None,
    background: str = "isogenic target-engagement dilution series",
    context: str = "generic",
    measured_at: str = CREATED_AT,
) -> TargetInhibitionAnchor:
    """Build one verified independent anchor with declared defaults."""

    node = _text(target_node, "anchor/target_node")
    genes = target_genes
    if genes is None:
        genes = next(
            tuple(stage_o_registry.DRUG_CLASS_MAP[drug_class].target_genes)
            for drug_class in ADMITTED_DRUG_CLASSES
            if TARGET_NODE_BY_CLASS[drug_class] == node
        )
    fraction = _fraction(measured_inhibition_fraction,
                         "anchor/measured_inhibition_fraction")
    interval = (
        (0.0, 1.0)
        if inhibition_interval is None
        else inhibition_interval
    )
    return TargetInhibitionAnchor(
        anchor_id=anchor_id,
        compound_id=compound_id,
        target_node=node,
        target_genes=tuple(sorted(genes)),
        source_kind=source_kind,
        source_reference=source_reference,
        verified=True,
        independent_of_viability_readout=True,
        concentration_uM=concentration_uM,
        measured_inhibition_fraction=fraction,
        inhibition_interval=interval,
        background=background,
        context=context,
        measured_at=measured_at,
    )


@dataclass(frozen=True)
class TargetInhibitionAnchorTable:
    """The frozen independent target-inhibition anchor table."""

    schema: str
    snapshot_digest: str
    anchors: tuple[TargetInhibitionAnchor, ...]
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != ANCHOR_TABLE_SCHEMA:
            _wrong("E-SCHEMA-001", "anchors/schema", ANCHOR_TABLE_SCHEMA, self.schema)
        _sha256(self.snapshot_digest, "anchors/snapshot_digest")
        if not isinstance(self.anchors, tuple):
            _wrong("E-SCHEMA-001", "anchors/anchors", "a tuple", type(self.anchors).__name__)
        for anchor in self.anchors:
            if not isinstance(anchor, TargetInhibitionAnchor):
                _wrong("E-SCHEMA-001", "anchors/anchors", "TargetInhibitionAnchor instances",
                       type(anchor).__name__)
        ids = [anchor.anchor_id for anchor in self.anchors]
        if len(set(ids)) != len(ids):
            _wrong("E-MAP-001", "anchors/anchor_ids", "unique anchor ids", ids)
        compounds = [anchor.compound_id for anchor in self.anchors]
        if compounds != sorted(set(compounds)):
            _wrong("E-MAP-001", "anchors/compound_ids",
                   "one anchor per compound (sorted unique)", compounds)
        object.__setattr__(self, "digest_value", stable_digest(self._payload()))

    @property
    def digest(self) -> str:
        return self.digest_value

    @property
    def compound_ids(self) -> tuple[str, ...]:
        return tuple(anchor.compound_id for anchor in self.anchors)

    def anchor_for(self, compound_id: str) -> TargetInhibitionAnchor:
        for anchor in self.anchors:
            if anchor.compound_id == compound_id:
                return anchor
        _wrong(
            "E-EVIDENCE-001",
            "anchors/anchor_for",
            "an independent target-inhibition anchor for this compound",
            compound_id,
            remedy="Without an anchor G*e_j is not separable; arm B is NOT_TESTABLE.",
        )

    def e_max(self, compound_id: str) -> float:
        return self.anchor_for(compound_id).e_max

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "snapshot_digest": self.snapshot_digest,
            "anchors": [anchor.to_dict() for anchor in self.anchors],
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["digest"] = self.digest
        return payload


def build_anchor_table(
    anchors: Sequence[TargetInhibitionAnchor],
    *,
    snapshot_digest: str,
) -> TargetInhibitionAnchorTable:
    """Build a frozen anchor table from declared, verified anchors."""

    _sha256(snapshot_digest, "anchors/snapshot_digest")
    items = tuple(sorted(anchors, key=lambda anchor: anchor.compound_id))
    return TargetInhibitionAnchorTable(
        schema=ANCHOR_TABLE_SCHEMA,
        snapshot_digest=snapshot_digest,
        anchors=items,
    )


# ---------------------------------------------------------------------------
# Sealed prospective-to-revision inner split


@dataclass(frozen=True)
class HistoricalExposure:
    """Explicit disclosure that the revision inner side is not virgin.

    The old 72-cell inner holdout and the full original 297-cell training side
    were already examined by the wave-1 pilot; a new seal carved from those
    cells is a *prospective seal for the revision*, never an independent blind
    sample.  ``virgin_claim_allowed`` is frozen ``False`` so no downstream
    report can call the revision holdout a virgin blind test.
    """

    schema: str
    exposure_state: str
    prior_development_side_exposed: bool
    prior_inner_holdout_exposed: bool
    prior_inner_holdout_cell_ids: tuple[str, ...]
    disclosure: str
    virgin_claim_allowed: bool
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != "cytoweave.stage_o.3b_historical_exposure/v1":
            _wrong("E-SCHEMA-001", "exposure/schema",
                   "cytoweave.stage_o.3b_historical_exposure/v1", self.schema)
        if self.exposure_state != EXPOSURE_STATE:
            _wrong("E-SCHEMA-001", "exposure/exposure_state", EXPOSURE_STATE,
                   self.exposure_state)
        _boolean(self.prior_development_side_exposed,
                 "exposure/prior_development_side_exposed")
        if self.prior_development_side_exposed is not True:
            _wrong("E-SPLIT-001", "exposure/prior_development_side_exposed",
                   True, self.prior_development_side_exposed,
                   remedy="The original 297 training side was already examined.")
        _boolean(self.prior_inner_holdout_exposed, "exposure/prior_inner_holdout_exposed")
        _sequence_of_text(self.prior_inner_holdout_cell_ids,
                          "exposure/prior_inner_holdout_cell_ids",
                          pattern=_DEPMAP_ID)
        if self.prior_inner_holdout_exposed != bool(self.prior_inner_holdout_cell_ids):
            _wrong("E-SPLIT-001", "exposure/prior_inner_holdout_exposed",
                   "True exactly when prior inner holdout ids are disclosed",
                   (self.prior_inner_holdout_exposed,
                    len(self.prior_inner_holdout_cell_ids)))
        _text(self.disclosure, "exposure/disclosure")
        _boolean(self.virgin_claim_allowed, "exposure/virgin_claim_allowed")
        if self.virgin_claim_allowed is not False:
            _wrong(
                "E-SPLIT-001",
                "exposure/virgin_claim_allowed",
                False,
                self.virgin_claim_allowed,
                remedy="The revision inner seal was historically exposed; it is not virgin.",
            )
        object.__setattr__(self, "digest_value", stable_digest(self._payload()))

    @property
    def digest(self) -> str:
        return self.digest_value

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "exposure_state": self.exposure_state,
            "prior_development_side_exposed": self.prior_development_side_exposed,
            "prior_inner_holdout_exposed": self.prior_inner_holdout_exposed,
            "prior_inner_holdout_cell_ids": list(self.prior_inner_holdout_cell_ids),
            "disclosure": self.disclosure,
            "virgin_claim_allowed": self.virgin_claim_allowed,
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["digest"] = self.digest
        return payload


def build_historical_exposure(
    prior_inner_holdout_cell_ids: Sequence[str] = (),
    *,
    disclosure: str = (
        "The original 297-cell O-1 training side and the old 72-cell inner "
        "holdout were already examined by the wave-1 ERK pilot; the revision "
        "seal is prospective relative to the revision only and is not an "
        "independent blind sample."
    ),
) -> HistoricalExposure:
    """Build the explicit historical-exposure disclosure."""

    ids = tuple(sorted(set(prior_inner_holdout_cell_ids)))
    for cell_id in ids:
        _text(cell_id, "exposure/prior_inner_holdout_cell_ids", pattern=_DEPMAP_ID)
    return HistoricalExposure(
        schema="cytoweave.stage_o.3b_historical_exposure/v1",
        exposure_state=EXPOSURE_STATE,
        prior_development_side_exposed=True,
        prior_inner_holdout_exposed=bool(ids),
        prior_inner_holdout_cell_ids=ids,
        disclosure=disclosure,
        virgin_claim_allowed=False,
    )


@dataclass(frozen=True)
class SealedInnerSplit:
    """The sealed prospective-to-revision inner split and the untouched 111 outer."""

    schema: str
    seed: int
    inner_fraction: float
    profile: str
    strategy: str
    hash_rule: str
    source_snapshot_digest: str
    original_train_cell_ids: tuple[str, ...]
    outer_sealed_cell_ids: tuple[str, ...]
    revision_fit_cell_ids: tuple[str, ...]
    revision_sealed_cell_ids: tuple[str, ...]
    strata: Mapping[str, str]
    historical_exposure: HistoricalExposure
    outer_sealed_used: bool
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != SPLIT_SCHEMA:
            _wrong("E-SCHEMA-001", "split/schema", SPLIT_SCHEMA, self.schema)
        _integer(self.seed, "split/seed")
        fraction = _fraction(self.inner_fraction, "split/inner_fraction")
        if not MIN_INNER_FRACTION <= fraction <= MAX_INNER_FRACTION:
            _wrong("E-NUM-001", "split/inner_fraction",
                   f"a value in [{MIN_INNER_FRACTION}, {MAX_INNER_FRACTION}]", fraction)
        object.__setattr__(self, "inner_fraction", fraction)
        if self.profile not in PROFILES:
            _wrong("E-SCHEMA-001", "split/profile", list(PROFILES), self.profile)
        if self.strategy != SPLIT_STRATEGY:
            _wrong("E-SCHEMA-001", "split/strategy", SPLIT_STRATEGY, self.strategy)
        if self.hash_rule != SPLIT_HASH_RULE:
            _wrong("E-SCHEMA-001", "split/hash_rule", SPLIT_HASH_RULE, self.hash_rule)
        _sha256(self.source_snapshot_digest, "split/source_snapshot_digest")
        for values, label in (
            (self.original_train_cell_ids, "split/original_train_cell_ids"),
            (self.outer_sealed_cell_ids, "split/outer_sealed_cell_ids"),
            (self.revision_fit_cell_ids, "split/revision_fit_cell_ids"),
            (self.revision_sealed_cell_ids, "split/revision_sealed_cell_ids"),
        ):
            _sequence_of_text(values, label, pattern=_DEPMAP_ID)
        if not self.original_train_cell_ids or not self.revision_fit_cell_ids:
            _wrong("E-NUM-001", "split/cells",
                   "non-empty original training and revision fit sides", None)
        if not self.revision_sealed_cell_ids:
            _wrong("E-NUM-001", "split/cells", "a non-empty revision sealed side", None)
        original = set(self.original_train_cell_ids)
        outer = set(self.outer_sealed_cell_ids)
        fit = set(self.revision_fit_cell_ids)
        sealed = set(self.revision_sealed_cell_ids)
        if original & outer:
            _wrong("E-SPLIT-001", "split/outer_sealed_cell_ids",
                   "the outer sealed fold is disjoint from the original training side",
                   sorted(original & outer))
        if fit & sealed:
            _wrong("E-SPLIT-001", "split/revision_sealed_cell_ids",
                   "zero fit/sealed overlap", sorted(fit & sealed))
        if fit | sealed != original:
            _wrong("E-SPLIT-001", "split/revision_sealed_cell_ids",
                   "a partition of the original training side",
                   sorted((fit | sealed) ^ original))
        if self.profile == PROFILE_REAL:
            if len(self.original_train_cell_ids) != ORIGINAL_TRAIN_CELL_COUNT:
                _wrong("E-NUM-001", "split/original_train_cell_ids",
                       f"exactly {ORIGINAL_TRAIN_CELL_COUNT} frozen O-1 training cells",
                       len(self.original_train_cell_ids))
            if len(self.outer_sealed_cell_ids) != OUTER_SEALED_CELL_COUNT:
                _wrong("E-NUM-001", "split/outer_sealed_cell_ids",
                       f"exactly {OUTER_SEALED_CELL_COUNT} frozen O-1 outer-sealed cells",
                       len(self.outer_sealed_cell_ids))
        if not isinstance(self.strata, Mapping):
            _wrong("E-SCHEMA-001", "split/strata", "a mapping", type(self.strata).__name__)
        if set(self.strata) != fit | sealed:
            _wrong("E-MAP-001", "split/strata",
                   "one stratum per revision cell",
                   sorted(set(self.strata) ^ (fit | sealed)))
        normalised: dict[str, str] = {}
        for cell_id, stratum in self.strata.items():
            _text(cell_id, "split/strata/key", pattern=_DEPMAP_ID)
            normalised[cell_id] = _text(stratum, f"split/strata/{cell_id}")
        object.__setattr__(self, "strata", MappingProxyType(dict(sorted(normalised.items()))))
        if not isinstance(self.historical_exposure, HistoricalExposure):
            _wrong("E-SCHEMA-001", "split/historical_exposure",
                   "a HistoricalExposure", type(self.historical_exposure).__name__)
        prior = set(self.historical_exposure.prior_inner_holdout_cell_ids)
        if prior & original:
            _wrong(
                "E-SPLIT-001",
                "split/historical_exposure/prior_inner_holdout_cell_ids",
                "the historical 72-cell inner holdout disjoint from the revision base",
                sorted(prior & original),
                remedy=(
                    "The revision seal is carved from the historical 297-cell "
                    "fit side; the old 72-cell inner holdout is only a "
                    "historical reproduction target."
                ),
            )
        if self.outer_sealed_used is not False:
            _wrong(
                "E-SPLIT-001",
                "split/outer_sealed_used",
                False,
                self.outer_sealed_used,
                remedy="The 111 O-1 outer validation cells stay sealed through O-3b.",
            )
        object.__setattr__(self, "digest_value", stable_digest(self._payload()))

    @property
    def digest(self) -> str:
        return self.digest_value

    @property
    def revision_fit_set(self) -> frozenset[str]:
        return frozenset(self.revision_fit_cell_ids)

    @property
    def revision_sealed_set(self) -> frozenset[str]:
        return frozenset(self.revision_sealed_cell_ids)

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "seed": self.seed,
            "inner_fraction": self.inner_fraction,
            "profile": self.profile,
            "strategy": self.strategy,
            "hash_rule": self.hash_rule,
            "source_snapshot_digest": self.source_snapshot_digest,
            "original_train_cell_ids": list(self.original_train_cell_ids),
            "outer_sealed_cell_ids": list(self.outer_sealed_cell_ids),
            "revision_fit_cell_ids": list(self.revision_fit_cell_ids),
            "revision_sealed_cell_ids": list(self.revision_sealed_cell_ids),
            "strata": dict(self.strata),
            "historical_exposure": self.historical_exposure.to_dict(),
            "outer_sealed_used": self.outer_sealed_used,
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["n_original_train_cells"] = len(self.original_train_cell_ids)
        payload["n_outer_sealed_cells"] = len(self.outer_sealed_cell_ids)
        payload["n_revision_fit_cells"] = len(self.revision_fit_cell_ids)
        payload["n_revision_sealed_cells"] = len(self.revision_sealed_cell_ids)
        payload["digest"] = self.digest
        return payload


def _seal_cells(
    original_train_cell_ids: tuple[str, ...],
    *,
    seed: int,
    inner_fraction: float,
    strata: Mapping[str, str] | None,
) -> tuple[tuple[str, ...], tuple[str, ...], Mapping[str, str]]:
    """Deterministically assign the revision sealed side (stratified when given)."""

    ids = tuple(original_train_cell_ids)
    if strata is None:
        ordered = sorted(
            ids,
            key=lambda cell_id: (
                _stable_score(seed, "o3b_revision_inner", cell_id),
                cell_id,
            ),
        )
        target = max(1, _round_half_up(inner_fraction * len(ordered)))
        target = min(target, len(ordered) - 1)
        sealed = tuple(sorted(ordered[:target]))
        fit = tuple(sorted(set(ids) - set(sealed)))
        return fit, sealed, MappingProxyType({cell_id: "unstratified" for cell_id in ids})
    if set(strata) != set(ids):
        _wrong("E-MAP-001", "split/strata", "one stratum for every original training cell",
               sorted(set(strata) ^ set(ids)))
    members: dict[str, list[str]] = {}
    for cell_id in ids:
        members.setdefault(strata[cell_id], []).append(cell_id)
    sealed: list[str] = []
    for stratum in sorted(members):
        ordered = sorted(
            members[stratum],
            key=lambda cell_id: (
                _stable_score(seed, f"o3b_revision_inner|{stratum}", cell_id),
                cell_id,
            ),
        )
        count = len(ordered)
        if count < 2:
            continue
        take = max(1, _round_half_up(inner_fraction * count))
        take = min(take, count - 1)
        sealed.extend(ordered[:take])
    if not sealed:
        _wrong("E-NUM-001", "split/revision_sealed_cell_ids",
               "at least one sealable stratum with two or more cells", None)
    sealed_tuple = tuple(sorted(sealed))
    fit_tuple = tuple(sorted(set(ids) - set(sealed)))
    if not fit_tuple:
        _wrong("E-NUM-001", "split/revision_fit_cell_ids", "a non-empty fit side", None)
    return (
        fit_tuple,
        sealed_tuple,
        MappingProxyType({cell_id: strata[cell_id] for cell_id in ids}),
    )


def development_cell_split(
    dataset: stage_o_data.StageODataset,
    *,
    seed: int = DEFAULT_SEED,
    development_inner_fraction: float = DEVELOPMENT_INNER_FRACTION,
) -> stage_o_data.CellSplit:
    """Reproduce the historical O-3 development split from the O-1 train side.

    The wave-1 pilot re-split the O-1 training cells into the 297-cell fit side
    and the 72-cell inner holdout with the O-1 grouped/stratified policy.  That
    exact split is the *historically exposed* development side the design calls
    "原开发训练侧（297）": the revision seal is carved from its 297 fit cells,
    and the 72-cell inner holdout stays a historical reproduction target only.
    """

    if not isinstance(dataset, stage_o_data.StageODataset):
        _wrong("E-SCHEMA-001", "development/dataset", "a StageODataset",
               type(dataset).__name__)
    seed = _integer(seed, "development/seed")
    fraction = _fraction(development_inner_fraction, "development/inner_fraction")
    train_ids = set(dataset.splits.cell.train_ids)
    dev_cells = [cell for cell in dataset.cells if cell.depmap_id in train_ids]
    if len(dev_cells) < 4:
        _wrong("E-NUM-001", "development/cells",
               "at least four O-1 train-side cell lines", len(dev_cells))
    return stage_o_data.plan_cell_split(
        dev_cells, seed=seed, validation_fraction=fraction
    )


def build_sealed_inner_split(
    original_train_cell_ids: Sequence[str],
    outer_sealed_cell_ids: Sequence[str],
    *,
    source_snapshot_digest: str,
    profile: str,
    seed: int = DEFAULT_SEED,
    inner_fraction: float = DEFAULT_INNER_FRACTION,
    strata: Mapping[str, str] | None = None,
    prior_inner_holdout_cell_ids: Sequence[str] = (),
    historical_exposure: HistoricalExposure | None = None,
) -> SealedInnerSplit:
    """Carve the prospective revision seal from the original training side."""

    _sha256(source_snapshot_digest, "split/source_snapshot_digest")
    seed = _integer(seed, "split/seed")
    fraction = _fraction(inner_fraction, "split/inner_fraction")
    train = tuple(
        _sequence_of_text(
            tuple(sorted(set(original_train_cell_ids))),
            "split/original_train_cell_ids",
            pattern=_DEPMAP_ID,
        )
    )
    outer = tuple(
        _sequence_of_text(
            tuple(sorted(set(outer_sealed_cell_ids))),
            "split/outer_sealed_cell_ids",
            pattern=_DEPMAP_ID,
        )
    )
    if not train:
        _wrong("E-SCHEMA-001", "split/original_train_cell_ids", "a non-empty sequence", ())
    if set(train) & set(outer):
        _wrong("E-SPLIT-001", "split/outer_sealed_cell_ids",
               "an outer fold disjoint from the training side",
               sorted(set(train) & set(outer)))
    fit, sealed, all_strata = _seal_cells(
        train, seed=seed, inner_fraction=fraction, strata=strata
    )
    exposure = historical_exposure
    if exposure is None:
        exposure = build_historical_exposure(prior_inner_holdout_cell_ids)
    return SealedInnerSplit(
        schema=SPLIT_SCHEMA,
        seed=seed,
        inner_fraction=fraction,
        profile=profile,
        strategy=SPLIT_STRATEGY,
        hash_rule=SPLIT_HASH_RULE,
        source_snapshot_digest=source_snapshot_digest,
        original_train_cell_ids=train,
        outer_sealed_cell_ids=outer,
        revision_fit_cell_ids=fit,
        revision_sealed_cell_ids=sealed,
        strata=all_strata,
        historical_exposure=exposure,
        outer_sealed_used=False,
    )


def seal_inner_split_from_dataset(
    dataset: stage_o_data.StageODataset,
    *,
    source_snapshot_digest: str,
    profile: str,
    seed: int = DEFAULT_SEED,
    inner_fraction: float = DEFAULT_INNER_FRACTION,
    development_inner_fraction: float = DEVELOPMENT_INNER_FRACTION,
    prior_inner_holdout_cell_ids: Sequence[str] | None = None,
    historical_exposure: HistoricalExposure | None = None,
) -> SealedInnerSplit:
    """Carve the revision seal from the historical 297-cell development fit side.

    The O-1 train side is first re-split exactly as the wave-1 O-3 pilot did;
    its fit side (297 cells on the real snapshot) is the original development
    training side the revision seal is carved from, its 72-cell holdout is
    recorded as historically exposed, and the O-1 outer validation fold (111
    cells) stays sealed.  The revision inner seal is a fresh deterministic
    stratified carve of the 297 side, explicitly *not* virgin.
    """

    if not isinstance(dataset, stage_o_data.StageODataset):
        _wrong("E-SCHEMA-001", "split/dataset", "a StageODataset",
               type(dataset).__name__)
    development = development_cell_split(
        dataset,
        seed=seed,
        development_inner_fraction=development_inner_fraction,
    )
    prior = tuple(sorted(development.validation_ids))
    if prior_inner_holdout_cell_ids is not None:
        declared = tuple(sorted(set(prior_inner_holdout_cell_ids)))
        if declared != prior:
            _wrong(
                "E-REF-001",
                "split/prior_inner_holdout_cell_ids",
                "the historical O-3 inner holdout reproduced from the O-1 train side",
                sorted(set(declared) ^ set(prior)),
            )
    strata = {
        cell.depmap_id: stage_o_data.cell_line_stratum(cell)
        for cell in dataset.cells
        if cell.depmap_id in set(development.train_ids)
    }
    return build_sealed_inner_split(
        development.train_ids,
        dataset.splits.cell.validation_ids,
        source_snapshot_digest=source_snapshot_digest,
        profile=profile,
        seed=seed,
        inner_fraction=inner_fraction,
        strata=strata,
        prior_inner_holdout_cell_ids=prior,
        historical_exposure=historical_exposure,
    )


# ---------------------------------------------------------------------------
# Arm A/B algorithm, mask and decision-rule hashes


@dataclass(frozen=True)
class ArmMask:
    """The one observation mask both arms share (fair, frozen before unseal)."""

    schema: str
    curve_selection: str
    inclusion_rule: str
    weighting: str
    sign_policy: str
    missing_policy: str
    duplicate_policy: str
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != "cytoweave.stage_o.3b_arm_mask/v1":
            _wrong("E-SCHEMA-001", "mask/schema",
                   "cytoweave.stage_o.3b_arm_mask/v1", self.schema)
        for name in (
            "curve_selection",
            "inclusion_rule",
            "weighting",
            "sign_policy",
            "missing_policy",
            "duplicate_policy",
        ):
            _text(getattr(self, name), f"mask/{name}")
        object.__setattr__(self, "digest_value", stable_digest(self._payload()))

    @property
    def digest(self) -> str:
        return self.digest_value

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "curve_selection": self.curve_selection,
            "inclusion_rule": self.inclusion_rule,
            "weighting": self.weighting,
            "sign_policy": self.sign_policy,
            "missing_policy": self.missing_policy,
            "duplicate_policy": self.duplicate_policy,
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["digest"] = self.digest
        return payload


def build_arm_mask() -> ArmMask:
    """Return the frozen shared observation mask."""

    return ArmMask(
        schema="cytoweave.stage_o.3b_arm_mask/v1",
        curve_selection="MTS010_redo_whole_curve_preferred_else_original_whole_curve",
        inclusion_rule="all_finite_observed_log2_fold_change_values",
        weighting="each_(cell,drug)_curve_weight_1_over_n_curves; equal_weight_within_curve",
        sign_policy="retain_positive_and_negative_observations_without_sign_exclusion",
        missing_policy="drop_missing_observation_never_impute_never_penalise",
        duplicate_policy="one_whole_curve_per_(cell,drug); no point splicing across screens",
    )


@dataclass(frozen=True)
class ArmAlgorithm:
    """One arm's frozen algorithmic declaration (hash differs only in e_j rule)."""

    schema: str
    arm_id: str
    e_rule: str
    model_id: str
    estimated_parameters: tuple[str, ...]
    fixed_parameters: tuple[tuple[str, str], ...]
    loss: str
    aggregation: str
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != "cytoweave.stage_o.3b_arm_algorithm/v1":
            _wrong("E-SCHEMA-001", "algorithm/schema",
                   "cytoweave.stage_o.3b_arm_algorithm/v1", self.schema)
        if self.arm_id not in ARM_IDS:
            _wrong("E-SCHEMA-001", "algorithm/arm_id", list(ARM_IDS), self.arm_id)
        if self.e_rule not in E_RULES:
            _wrong("E-SCHEMA-001", "algorithm/e_rule", list(E_RULES), self.e_rule)
        _text(self.model_id, "algorithm/model_id")
        _sequence_of_text(self.estimated_parameters, "algorithm/estimated_parameters",
                          minimum=1, pattern=_LOWER_ID)
        for name, value in self.fixed_parameters:
            _text(name, "algorithm/fixed_parameters/key", pattern=_LOWER_ID)
            _text(value, f"algorithm/fixed_parameters/{name}")
        if self.fixed_parameters != tuple(sorted(self.fixed_parameters)):
            _wrong("E-SCHEMA-001", "algorithm/fixed_parameters", "sorted entries",
                   self.fixed_parameters)
        _text(self.loss, "algorithm/loss")
        _text(self.aggregation, "algorithm/aggregation")
        object.__setattr__(self, "digest_value", stable_digest(self._payload()))

    @property
    def digest(self) -> str:
        return self.digest_value

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "arm_id": self.arm_id,
            "e_rule": self.e_rule,
            "model_id": self.model_id,
            "estimated_parameters": list(self.estimated_parameters),
            "fixed_parameters": [[name, value] for name, value in self.fixed_parameters],
            "loss": self.loss,
            "aggregation": self.aggregation,
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["digest"] = self.digest
        return payload


_COMMON_ESTIMATED_PARAMETERS: tuple[str, ...] = (
    "b_features",
    "g_p",
    "gamma",
    "hill_by_class",
    "log10_potency_by_drug",
)


def build_arm_algorithm(arm_id: str) -> ArmAlgorithm:
    """Return the frozen algorithm declaration of arm A or B."""

    if arm_id == "A":
        e_rule = "fixed_complete_inhibition"
        fixed = (("e_j", "fixed_complete_inhibition_exactly_one"),)
    elif arm_id == "B":
        e_rule = "anchored_maximum_inhibition"
        fixed = (("e_j", "anchor_pinned_independent_target_inhibition"),)
    else:
        _wrong("E-SCHEMA-001", "algorithm/arm_id", list(ARM_IDS), arm_id)
    return ArmAlgorithm(
        schema="cytoweave.stage_o.3b_arm_algorithm/v1",
        arm_id=arm_id,
        e_rule=e_rule,
        model_id=MODEL_ID,
        estimated_parameters=_COMMON_ESTIMATED_PARAMETERS,
        fixed_parameters=fixed,
        loss="weighted_huber_least_squares",
        aggregation="pooled_weighted_by_curve_no_per_drug_intercept_no_per_cell_parameter",
    )


@dataclass(frozen=True)
class GateCriterion:
    """One pre-registered G2b metric comparison."""

    metric_id: str
    definition: str
    direction: str
    min_improvement_vs_b0: float
    min_improvement_vs_a: float

    def __post_init__(self) -> None:
        _text(self.metric_id, "criterion/metric_id")
        _text(self.definition, "criterion/definition")
        if self.direction != "lower_is_better":
            _wrong("E-SCHEMA-001", "criterion/direction", "lower_is_better", self.direction)
        b0 = _number(self.min_improvement_vs_b0, "criterion/min_improvement_vs_b0")
        vs_a = _number(self.min_improvement_vs_a, "criterion/min_improvement_vs_a")
        if b0 < 0.0 or vs_a < 0.0:
            _wrong("E-NUM-001", "criterion/margins", "non-negative improvement margins",
                   (b0, vs_a))
        object.__setattr__(self, "min_improvement_vs_b0", b0)
        object.__setattr__(self, "min_improvement_vs_a", vs_a)

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_id": self.metric_id,
            "definition": self.definition,
            "direction": self.direction,
            "min_improvement_vs_b0": self.min_improvement_vs_b0,
            "min_improvement_vs_a": self.min_improvement_vs_a,
        }


@dataclass(frozen=True)
class ArmDecisionRule:
    """The frozen G2b decision rule shared by both arms."""

    schema: str
    gate_id: str
    criteria: tuple[GateCriterion, ...]
    all_and: bool
    bootstrap_unit: str
    bootstrap_replicates: int
    bootstrap_seed: int
    rounding: str
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != "cytoweave.stage_o.3b_arm_rule/v1":
            _wrong("E-SCHEMA-001", "rule/schema", "cytoweave.stage_o.3b_arm_rule/v1",
                   self.schema)
        if self.gate_id != "G2b":
            _wrong("E-SCHEMA-001", "rule/gate_id", "G2b", self.gate_id)
        if not isinstance(self.criteria, tuple) or not self.criteria:
            _wrong("E-SCHEMA-001", "rule/criteria", "a non-empty tuple", self.criteria)
        ids = [criterion.metric_id for criterion in self.criteria]
        if ids != ["R", "D", "T"]:
            _wrong("E-MAP-001", "rule/criteria", ["R", "D", "T"], ids)
        if self.all_and is not True:
            _wrong("E-CLAIM-001", "rule/all_and", True, self.all_and)
        if self.bootstrap_unit != "cell_line_block":
            _wrong("E-SCHEMA-001", "rule/bootstrap_unit", "cell_line_block",
                   self.bootstrap_unit)
        _integer(self.bootstrap_replicates, "rule/bootstrap_replicates", minimum=1)
        _integer(self.bootstrap_seed, "rule/bootstrap_seed")
        if self.rounding != "unrounded":
            _wrong("E-SCHEMA-001", "rule/rounding", "unrounded", self.rounding)
        object.__setattr__(self, "digest_value", stable_digest(self._payload()))

    @property
    def digest(self) -> str:
        return self.digest_value

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "gate_id": self.gate_id,
            "criteria": [criterion.to_dict() for criterion in self.criteria],
            "all_and": self.all_and,
            "bootstrap_unit": self.bootstrap_unit,
            "bootstrap_replicates": self.bootstrap_replicates,
            "bootstrap_seed": self.bootstrap_seed,
            "rounding": self.rounding,
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["digest"] = self.digest
        return payload


def build_arm_decision_rule() -> ArmDecisionRule:
    """Return the pre-registered G2b decision rule (design §3)."""

    return ArmDecisionRule(
        schema="cytoweave.stage_o.3b_arm_rule/v1",
        gate_id="G2b",
        criteria=tuple(
            GateCriterion(
                metric_id=metric_id,
                definition=definition,
                direction=direction,
                min_improvement_vs_b0=b0,
                min_improvement_vs_a=vs_a,
            )
            for metric_id, definition, direction, b0, vs_a in G2B_CRITERIA
        ),
        all_and=True,
        bootstrap_unit="cell_line_block",
        bootstrap_replicates=2000,
        bootstrap_seed=DEFAULT_SEED,
        rounding="unrounded",
    )


@dataclass(frozen=True)
class ArmSpec:
    """One arm: algorithm, shared mask, shared decision rule and e_j source."""

    schema: str
    arm_id: str
    algorithm: ArmAlgorithm
    mask: ArmMask
    decision_rule: ArmDecisionRule
    e_source: str
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != "cytoweave.stage_o.3b_arm/v1":
            _wrong("E-SCHEMA-001", "arm/schema", "cytoweave.stage_o.3b_arm/v1", self.schema)
        if self.arm_id not in ARM_IDS:
            _wrong("E-SCHEMA-001", "arm/arm_id", list(ARM_IDS), self.arm_id)
        if not isinstance(self.algorithm, ArmAlgorithm):
            _wrong("E-SCHEMA-001", "arm/algorithm", "an ArmAlgorithm",
                   type(self.algorithm).__name__)
        if self.algorithm.arm_id != self.arm_id:
            _wrong("E-MAP-001", "arm/algorithm/arm_id", self.arm_id,
                   self.algorithm.arm_id)
        if not isinstance(self.mask, ArmMask) or not isinstance(
            self.decision_rule, ArmDecisionRule
        ):
            _wrong("E-SCHEMA-001", "arm/parts", "ArmMask and ArmDecisionRule", None)
        if self.e_source != E_SOURCE_BY_ARM[self.arm_id]:
            _wrong("E-MAP-001", "arm/e_source", E_SOURCE_BY_ARM[self.arm_id], self.e_source)
        expected_rule = (
            "fixed_complete_inhibition" if self.arm_id == "A" else "anchored_maximum_inhibition"
        )
        if self.algorithm.e_rule != expected_rule:
            _wrong("E-MAP-001", "arm/algorithm/e_rule", expected_rule,
                   self.algorithm.e_rule)
        object.__setattr__(self, "digest_value", stable_digest(self._payload()))

    @property
    def digest(self) -> str:
        return self.digest_value

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "arm_id": self.arm_id,
            "algorithm": self.algorithm.digest,
            "mask": self.mask.digest,
            "decision_rule": self.decision_rule.digest,
            "e_source": self.e_source,
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["algorithm_detail"] = self.algorithm.to_dict()
        payload["mask_detail"] = self.mask.to_dict()
        payload["rule_detail"] = self.decision_rule.to_dict()
        payload["digest"] = self.digest
        return payload


@dataclass(frozen=True)
class ArmPair:
    """The two arms unsealed once on the same sealed list."""

    schema: str
    split_digest: str
    arms: tuple[ArmSpec, ...]
    single_unseal: bool
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != ARM_SCHEMA:
            _wrong("E-SCHEMA-001", "arms/schema", ARM_SCHEMA, self.schema)
        _sha256(self.split_digest, "arms/split_digest")
        if not isinstance(self.arms, tuple) or len(self.arms) != 2:
            _wrong("E-SCHEMA-001", "arms/arms", "exactly two ArmSpec objects", None)
        ids = [arm.arm_id for arm in self.arms]
        if ids != list(ARM_IDS):
            _wrong("E-MAP-001", "arms/arms", list(ARM_IDS), ids)
        if self.arms[0].mask.digest != self.arms[1].mask.digest:
            _wrong(
                "E-SPLIT-001",
                "arms/mask",
                "both arms share one observation mask",
                (self.arms[0].mask.digest, self.arms[1].mask.digest),
                remedy="A/B must be compared on the exact same observations and weights.",
            )
        if self.arms[0].decision_rule.digest != self.arms[1].decision_rule.digest:
            _wrong(
                "E-CLAIM-001",
                "arms/decision_rule",
                "both arms share one pre-registered decision rule",
                (self.arms[0].decision_rule.digest,
                 self.arms[1].decision_rule.digest),
            )
        if self.single_unseal is not True:
            _wrong("E-SPLIT-001", "arms/single_unseal", True, self.single_unseal,
                   remedy="Both arms are unsealed once on the same sealed list.")
        object.__setattr__(self, "digest_value", stable_digest(self._payload()))

    @property
    def digest(self) -> str:
        return self.digest_value

    def arm(self, arm_id: str) -> ArmSpec:
        for arm in self.arms:
            if arm.arm_id == arm_id:
                return arm
        _wrong("E-REF-001", "arms/arm", list(ARM_IDS), arm_id)

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "split_digest": self.split_digest,
            "arms": [arm._payload() for arm in self.arms],
            "single_unseal": self.single_unseal,
        }

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "schema": self.schema,
            "split_digest": self.split_digest,
            "single_unseal": self.single_unseal,
            "arms": [arm.to_dict() for arm in self.arms],
            "same_mask": self.arms[0].mask.digest == self.arms[1].mask.digest,
            "same_decision_rule": (
                self.arms[0].decision_rule.digest
                == self.arms[1].decision_rule.digest
            ),
            "digest": self.digest,
        }
        return payload


def build_arms(split_digest: str) -> ArmPair:
    """Build the frozen A/B pair for one sealed split digest."""

    _sha256(split_digest, "arms/split_digest")
    mask = build_arm_mask()
    rule = build_arm_decision_rule()
    arms = tuple(
        ArmSpec(
            schema="cytoweave.stage_o.3b_arm/v1",
            arm_id=arm_id,
            algorithm=build_arm_algorithm(arm_id),
            mask=mask,
            decision_rule=rule,
            e_source=E_SOURCE_BY_ARM[arm_id],
        )
        for arm_id in ARM_IDS
    )
    return ArmPair(
        schema=ARM_SCHEMA,
        split_digest=split_digest,
        arms=arms,
        single_unseal=True,
    )


# ---------------------------------------------------------------------------
# Training-only admission thresholds


@dataclass(frozen=True)
class AdmissionThresholds:
    """Pre-registered admission floors; gating uses the revision fit side only."""

    min_training_cells_per_drug: int = 10
    min_training_doses_per_drug: int = 4
    require_training_dose_each_side_of_k: bool = True
    min_admitted_drugs: int = 2
    min_holdout_cells: int = 10
    min_holdout_drugs: int = 2
    min_holdout_observations: int = 100
    require_complete_holdout_coverage: bool = True

    def __post_init__(self) -> None:
        for name, minimum in (
            ("min_training_cells_per_drug", 1),
            ("min_training_doses_per_drug", 1),
            ("min_admitted_drugs", 1),
            ("min_holdout_cells", 1),
            ("min_holdout_drugs", 1),
            ("min_holdout_observations", 1),
        ):
            _integer(getattr(self, name), f"thresholds/{name}", minimum=minimum)
        for name in (
            "require_training_dose_each_side_of_k",
            "require_complete_holdout_coverage",
        ):
            _boolean(getattr(self, name), f"thresholds/{name}")

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_training_cells_per_drug": self.min_training_cells_per_drug,
            "min_training_doses_per_drug": self.min_training_doses_per_drug,
            "require_training_dose_each_side_of_k": (
                self.require_training_dose_each_side_of_k
            ),
            "min_admitted_drugs": self.min_admitted_drugs,
            "min_holdout_cells": self.min_holdout_cells,
            "min_holdout_drugs": self.min_holdout_drugs,
            "min_holdout_observations": self.min_holdout_observations,
            "require_complete_holdout_coverage": self.require_complete_holdout_coverage,
        }


DEFAULT_THRESHOLDS = AdmissionThresholds()


# ---------------------------------------------------------------------------
# The frozen contract and its lock


@dataclass(frozen=True)
class StageO3bContract:
    """The complete frozen O-3b contract consumed by fit and gate."""

    schema: str
    contract_id: str
    contract_version: str
    created_at: str
    profile: str
    data: DataSnapshot
    ema: EffectMeasureAssertion
    candidates: DrugCandidateWindow
    anchors: TargetInhibitionAnchorTable
    split: SealedInnerSplit
    arms: ArmPair
    thresholds: AdmissionThresholds
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != CONTRACT_SCHEMA:
            _wrong("E-SCHEMA-001", "contract/schema", CONTRACT_SCHEMA, self.schema)
        _text(self.contract_id, "contract/contract_id",
              pattern=re.compile(r"^[a-z0-9][a-z0-9_.:-]{2,63}$"))
        _text(self.contract_version, "contract/contract_version")
        _date(self.created_at, "contract/created_at")
        if self.profile not in PROFILES:
            _wrong("E-SCHEMA-001", "contract/profile", list(PROFILES), self.profile)
        for name, expected in (
            ("data", DataSnapshot),
            ("ema", EffectMeasureAssertion),
            ("candidates", DrugCandidateWindow),
            ("anchors", TargetInhibitionAnchorTable),
            ("split", SealedInnerSplit),
            ("arms", ArmPair),
            ("thresholds", AdmissionThresholds),
        ):
            value = getattr(self, name)
            if not isinstance(value, expected):
                _wrong("E-SCHEMA-001", f"contract/{name}", expected.__name__,
                       type(value).__name__)
        if self.data.profile != self.profile:
            _wrong("E-REF-001", "contract/data/profile", self.profile, self.data.profile)
        if self.ema.data_snapshot_digest != self.data.digest:
            _wrong("E-REF-001", "contract/ema/data_snapshot_digest", self.data.digest,
                   self.ema.data_snapshot_digest)
        if self.ema.structure_digest != erk_structure_digest():
            _wrong("E-REF-001", "contract/ema/structure_digest",
                   erk_structure_digest(), self.ema.structure_digest)
        if self.candidates.snapshot_digest != self.data.digest:
            _wrong("E-REF-001", "contract/candidates/snapshot_digest", self.data.digest,
                   self.candidates.snapshot_digest)
        if self.candidates.profile != self.profile:
            _wrong("E-REF-001", "contract/candidates/profile", self.profile,
                   self.candidates.profile)
        if self.anchors.snapshot_digest != self.data.digest:
            _wrong("E-REF-001", "contract/anchors/snapshot_digest", self.data.digest,
                   self.anchors.snapshot_digest)
        if self.split.source_snapshot_digest != self.data.digest:
            _wrong("E-REF-001", "contract/split/source_snapshot_digest", self.data.digest,
                   self.split.source_snapshot_digest)
        if self.split.profile != self.profile:
            _wrong("E-REF-001", "contract/split/profile", self.profile,
                   self.split.profile)
        if self.arms.split_digest != self.split.digest:
            _wrong("E-REF-001", "contract/arms/split_digest", self.split.digest,
                   self.arms.split_digest)
        anchor_ids = set(self.anchors.compound_ids)
        candidate_ids = set(self.candidates.compound_ids)
        extra = anchor_ids - candidate_ids
        if extra:
            _wrong(
                "E-REF-001",
                "contract/anchors",
                "anchors exactly for the frozen candidate window compounds",
                sorted(extra),
            )
        missing = [
            candidate.compound_id
            for candidate in self.candidates.candidates
            if not candidate.anchored
        ]
        if missing:
            _wrong(
                "E-EVIDENCE-001",
                "contract/anchors",
                "an independent target-inhibition anchor for every arm-B candidate",
                missing,
                remedy=(
                    "Without a verified independent anchor G*e_j is not "
                    "separable; arm B is NOT_TESTABLE and the revision stops."
                ),
            )
        for candidate in self.candidates.candidates:
            anchor = self.anchors.anchor_for(candidate.compound_id)
            if anchor.anchor_id != candidate.anchor_id:
                _wrong("E-REF-001", f"contract/anchors/{candidate.compound_id}",
                       candidate.anchor_id, anchor.anchor_id)
            if anchor.target_node != candidate.target_node:
                _wrong("E-MAP-001", f"contract/anchors/{candidate.compound_id}/target_node",
                       candidate.target_node, anchor.target_node)
        object.__setattr__(
            self,
            "digest_value",
            stable_digest(
                {
                    "contract_id": self.contract_id,
                    "contract_version": self.contract_version,
                    "created_at": self.created_at,
                    "profile": self.profile,
                    "data": self.data.digest,
                    "ema": self.ema.digest,
                    "candidates": self.candidates.digest,
                    "anchors": self.anchors.digest,
                    "split": self.split.digest,
                    "arms": self.arms.digest,
                    "thresholds": self.thresholds.digest,
                }
            ),
        )

    @property
    def digest(self) -> str:
        return self.digest_value

    def e_max(self, compound_id: str) -> float:
        return self.anchors.e_max(compound_id)

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "contract_id": self.contract_id,
            "contract_version": self.contract_version,
            "created_at": self.created_at,
            "profile": self.profile,
            "data": self.data.digest,
            "ema": self.ema.digest,
            "candidates": self.candidates.digest,
            "anchors": self.anchors.digest,
            "split": self.split.digest,
            "arms": self.arms.digest,
            "thresholds": self.thresholds.digest,
        }

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "schema": self.schema,
            "contract_id": self.contract_id,
            "contract_version": self.contract_version,
            "created_at": self.created_at,
            "profile": self.profile,
            "synthetic_only": self.profile == PROFILE_SYNTHETIC,
            "data": self.data.to_dict(),
            "ema": self.ema.to_dict(),
            "candidates": self.candidates.to_dict(),
            "anchors": self.anchors.to_dict(),
            "split": self.split.to_dict(),
            "arms": self.arms.to_dict(),
            "thresholds": self.thresholds.to_dict(),
            "digest": self.digest,
        }
        return payload


def contract_sections(contract: StageO3bContract) -> Mapping[str, str]:
    """Return the per-section frozen digests the lock commits to."""

    if not isinstance(contract, StageO3bContract):
        _wrong("E-SCHEMA-001", "contract/sections", "a StageO3bContract",
               type(contract).__name__)
    return MappingProxyType(
        {
            "snapshot": contract.data.digest,
            "ema": contract.ema.digest,
            "candidate_window": contract.candidates.digest,
            "anchors": contract.anchors.digest,
            "sealed_split": contract.split.digest,
            "arms": contract.arms.digest,
            "thresholds": contract.thresholds.digest,
        }
    )


def _contract_identity(contract: StageO3bContract) -> str:
    """Return the full contract digest including its declared identity fields."""

    return stable_digest(
        {
            "contract_id": contract.contract_id,
            "contract_version": contract.contract_version,
            "created_at": contract.created_at,
            "profile": contract.profile,
            "data": contract.data.digest,
            "ema": contract.ema.digest,
            "candidates": contract.candidates.digest,
            "anchors": contract.anchors.digest,
            "split": contract.split.digest,
            "arms": contract.arms.digest,
            "thresholds": contract.thresholds.digest,
        }
    )


@dataclass(frozen=True)
class ContractLock:
    """The signed lock over one frozen contract and its per-section digests."""

    schema: str
    contract_id: str
    contract_digest: str
    section_digests: Mapping[str, str]
    locked_at: str
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != LOCK_SCHEMA:
            _wrong("E-SCHEMA-001", "lock/schema", LOCK_SCHEMA, self.schema)
        _text(self.contract_id, "lock/contract_id")
        _sha256(self.contract_digest, "lock/contract_digest")
        if not isinstance(self.section_digests, Mapping) or not self.section_digests:
            _wrong("E-SCHEMA-001", "lock/section_digests", "a non-empty mapping", None)
        normalised: dict[str, str] = {}
        for name, digest in self.section_digests.items():
            _text(name, "lock/section_digests/key", pattern=_LOWER_ID)
            normalised[name] = _sha256(digest, f"lock/section_digests/{name}")
        object.__setattr__(self, "section_digests",
                           MappingProxyType(dict(sorted(normalised.items()))))
        _date(self.locked_at, "lock/locked_at")
        object.__setattr__(self, "digest_value", stable_digest(self._payload()))

    @property
    def digest(self) -> str:
        return self.digest_value

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "contract_id": self.contract_id,
            "contract_digest": self.contract_digest,
            "section_digests": dict(self.section_digests),
            "locked_at": self.locked_at,
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["digest"] = self.digest
        return payload


def lock_contract(
    contract: StageO3bContract,
    *,
    locked_at: str = CREATED_AT,
) -> ContractLock:
    """Freeze the contract digest and every section digest as one lock."""

    if not isinstance(contract, StageO3bContract):
        _wrong("E-SCHEMA-001", "lock/contract", "a StageO3bContract",
               type(contract).__name__)
    return ContractLock(
        schema=LOCK_SCHEMA,
        contract_id=contract.contract_id,
        contract_digest=_contract_identity(contract),
        section_digests=contract_sections(contract),
        locked_at=locked_at,
    )


@dataclass(frozen=True)
class VerificationReport:
    """Frozen section/claim verification result (empty violations means frozen)."""

    schema: str
    ok: bool
    contract_id: str
    contract_digest: str
    violations: tuple[str, ...]
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != VERIFICATION_SCHEMA:
            _wrong("E-SCHEMA-001", "verification/schema", VERIFICATION_SCHEMA, self.schema)
        _text(self.contract_id, "verification/contract_id")
        _sha256(self.contract_digest, "verification/contract_digest")
        _boolean(self.ok, "verification/ok")
        _sequence_of_text(self.violations, "verification/violations")
        if self.ok != (not self.violations):
            _wrong("E-SCHEMA-001", "verification/ok",
                   "True exactly when no violations are present", self.ok)
        object.__setattr__(self, "digest_value", stable_digest(self._payload()))

    @property
    def digest(self) -> str:
        return self.digest_value

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "ok": self.ok,
            "contract_id": self.contract_id,
            "contract_digest": self.contract_digest,
            "violations": list(self.violations),
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["digest"] = self.digest
        return payload


def verify_contract(
    contract: StageO3bContract,
    *,
    lock: ContractLock | None = None,
    root: str | Path | None = None,
) -> VerificationReport:
    """Verify a contract lock, its section digests and (optionally) its bytes.

    With no lock the function revalidates the internal digest identity only;
    with a lock it compares every declared section digest and the full contract
    identity.  With ``root`` it also re-hashes the declared source members.
    Violations are stable code strings; a report is frozen even when not ``ok``.
    """

    if not isinstance(contract, StageO3bContract):
        _wrong("E-SCHEMA-001", "verify/contract", "a StageO3bContract",
               type(contract).__name__)
    violations: list[str] = []
    expected_identity = _contract_identity(contract)
    if expected_identity != contract.digest:
        violations.append("contract_identity_self_check")
    if lock is not None:
        if not isinstance(lock, ContractLock):
            _wrong("E-SCHEMA-001", "verify/lock", "a ContractLock", type(lock).__name__)
        if lock.contract_id != contract.contract_id:
            violations.append("lock_contract_id_mismatch")
        if lock.contract_digest != expected_identity:
            violations.append("contract_digest_drift")
        sections = dict(contract_sections(contract))
        for name, digest in lock.section_digests.items():
            if name not in sections:
                violations.append(f"section_unknown:{name}")
            elif sections[name] != digest:
                violations.append(f"section_digest_drift:{name}")
        for name in sections:
            if name not in lock.section_digests:
                violations.append(f"section_missing:{name}")
    if root is not None:
        violations.extend(verify_data_snapshot(contract.data, root))
    ordered = tuple(sorted(set(violations)))
    return VerificationReport(
        schema=VERIFICATION_SCHEMA,
        ok=not ordered,
        contract_id=contract.contract_id,
        contract_digest=expected_identity,
        violations=ordered,
    )


# ---------------------------------------------------------------------------
# Training-only admission and holdout coverage


def select_published_curve(
    conditions: Sequence[stage_o_data.DrugCondition],
) -> tuple[stage_o_data.DrugCondition, ...]:
    """Return the declared whole-curve condition set for one compound.

    The MTS010 redo screen is the declared preference when present (its whole
    curve is used, never spliced with the original screen); otherwise the
    original published conditions are used.  The function is pure and touches
    no response value.
    """

    if not isinstance(conditions, Sequence) or not conditions:
        _wrong("E-SCHEMA-001", "admission/conditions", "a non-empty condition sequence", None)
    for condition in conditions:
        if not isinstance(condition, stage_o_data.DrugCondition):
            _wrong("E-SCHEMA-001", "admission/conditions", "DrugCondition instances",
                   type(condition).__name__)
    redo = tuple(condition for condition in conditions if condition.is_redo)
    return redo if redo else tuple(conditions)


@dataclass(frozen=True)
class _CurveBlock:
    """Internal finite-value summary of a cell x condition block."""

    row_count: int
    column_count: int
    n_cells: int
    n_observations: int
    doses_uM: tuple[float, ...]
    observed_cell_ids: tuple[str, ...]
    legal_keys: int
    observed_keys: int


def _curve_block(
    dataset: stage_o_data.StageODataset,
    conditions: Sequence[stage_o_data.DrugCondition],
    cell_ids: Sequence[str],
) -> _CurveBlock:
    table = dataset.table
    cell_index = {cell_id: index for index, cell_id in enumerate(table.cell_ids)}
    rows: list[int] = []
    for cell_id in cell_ids:
        index = cell_index.get(cell_id)
        if index is None:
            _wrong("E-REF-001", "admission/cell", "a dataset cell id", cell_id)
        rows.append(index)
    columns: list[int] = []
    for condition in conditions:
        columns.append(table.condition_index(
            condition.compound_id, condition.screen_id, condition.dose_uM
        ))
    if not rows or not columns:
        return _CurveBlock(
            row_count=len(rows),
            column_count=len(columns),
            n_cells=0,
            n_observations=0,
            doses_uM=(),
            observed_cell_ids=(),
            legal_keys=len(rows) * len(columns),
            observed_keys=0,
        )
    block = table.values[np.ix_(rows, columns)]
    finite = np.isfinite(block)
    observed = int(finite.sum())
    n_cells = int(finite.any(axis=1).sum())
    doses = tuple(
        sorted(
            {
                float(conditions[column].dose_uM)
                for column in range(len(conditions))
                if finite[:, column].any()
            }
        )
    )
    observed_cell_ids = tuple(
        sorted(cell_ids[row] for row in range(len(rows)) if finite[row].any())
    )
    return _CurveBlock(
        row_count=len(rows),
        column_count=len(columns),
        n_cells=n_cells,
        n_observations=observed,
        doses_uM=doses,
        observed_cell_ids=observed_cell_ids,
        legal_keys=len(rows) * len(columns),
        observed_keys=observed,
    )


@dataclass(frozen=True)
class DrugAdmission:
    """One candidate's training-only admission decision and holdout role."""

    compound_id: str
    drug_class: str
    target_node: str
    anchor_id: str
    potency_reference_uM: float | None
    n_training_cells: int
    n_training_doses: int
    training_doses_uM: tuple[float, ...]
    n_training_observations: int
    dose_below_reference: bool
    dose_above_reference: bool
    status: str
    reasons: tuple[str, ...]
    digest_value: str = ""

    def __post_init__(self) -> None:
        _text(self.compound_id, "admission/compound_id", pattern=_BROAD_ID)
        if self.drug_class not in ADMITTED_DRUG_CLASSES:
            _wrong("E-SCHEMA-001", "admission/drug_class",
                   list(ADMITTED_DRUG_CLASSES), self.drug_class)
        _text(self.target_node, "admission/target_node", pattern=_NODE_ID)
        _text(self.anchor_id, "admission/anchor_id", pattern=_LOWER_ID)
        if self.potency_reference_uM is not None:
            _positive(self.potency_reference_uM, "admission/potency_reference_uM")
        for name in ("n_training_cells", "n_training_doses", "n_training_observations"):
            _integer(getattr(self, name), f"admission/{name}")
        for dose in self.training_doses_uM:
            _positive(dose, "admission/training_doses_uM")
        if self.training_doses_uM != tuple(sorted(set(self.training_doses_uM))):
            _wrong("E-SCHEMA-001", "admission/training_doses_uM",
                   "sorted unique doses", self.training_doses_uM)
        _boolean(self.dose_below_reference, "admission/dose_below_reference")
        _boolean(self.dose_above_reference, "admission/dose_above_reference")
        if self.status not in ("ADMITTED", "REFUSED"):
            _wrong("E-SCHEMA-001", "admission/status", ["ADMITTED", "REFUSED"], self.status)
        _sequence_of_text(self.reasons, "admission/reasons")
        unknown = set(self.reasons) - set(ADMISSION_REJECT_REASONS)
        if unknown:
            _wrong("E-SCHEMA-001", "admission/reasons",
                   list(ADMISSION_REJECT_REASONS), sorted(unknown))
        if self.status == "ADMITTED" and self.reasons:
            _wrong("E-SCHEMA-001", "admission/reasons",
                   "no reasons for an admitted drug", self.reasons)
        if self.status == "REFUSED" and not self.reasons:
            _wrong("E-SCHEMA-001", "admission/reasons",
                   "a non-empty reason tuple for a refused drug", ())
        object.__setattr__(self, "digest_value", stable_digest(self._payload()))

    @property
    def digest(self) -> str:
        return self.digest_value

    @property
    def admitted(self) -> bool:
        return self.status == "ADMITTED"

    def _payload(self) -> dict[str, Any]:
        return {
            "compound_id": self.compound_id,
            "drug_class": self.drug_class,
            "target_node": self.target_node,
            "anchor_id": self.anchor_id,
            "potency_reference_uM": self.potency_reference_uM,
            "n_training_cells": self.n_training_cells,
            "n_training_doses": self.n_training_doses,
            "training_doses_uM": list(self.training_doses_uM),
            "n_training_observations": self.n_training_observations,
            "dose_below_reference": self.dose_below_reference,
            "dose_above_reference": self.dose_above_reference,
            "status": self.status,
            "reasons": list(self.reasons),
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["digest"] = self.digest
        return payload


@dataclass(frozen=True)
class HoldoutCoverage:
    """Report-only revision-sealed-side coverage (never feeds the candidate set)."""

    n_cells: int
    n_drugs: int
    n_observations: int
    legal_keys: int
    observed_keys: int
    coverage_fraction: float
    coverage_complete: bool
    min_cells_pass: bool
    min_drugs_pass: bool
    min_observations_pass: bool
    digest_value: str = ""

    def __post_init__(self) -> None:
        for name in ("n_cells", "n_drugs", "n_observations", "legal_keys", "observed_keys"):
            _integer(getattr(self, name), f"coverage/{name}")
        _fraction(self.coverage_fraction, "coverage/coverage_fraction")
        for name in (
            "coverage_complete",
            "min_cells_pass",
            "min_drugs_pass",
            "min_observations_pass",
        ):
            _boolean(getattr(self, name), f"coverage/{name}")
        if self.observed_keys > self.legal_keys:
            _wrong("E-NUM-001", "coverage/observed_keys",
                   "at most the legal key count", (self.observed_keys, self.legal_keys))
        expected = (
            0.0
            if self.legal_keys == 0
            else self.observed_keys / self.legal_keys
        )
        if self.coverage_fraction != expected:
            _wrong("E-REF-001", "coverage/coverage_fraction", expected,
                   self.coverage_fraction)
        object.__setattr__(self, "digest_value", stable_digest(self._payload()))

    @property
    def digest(self) -> str:
        return self.digest_value

    def _payload(self) -> dict[str, Any]:
        return {
            "n_cells": self.n_cells,
            "n_drugs": self.n_drugs,
            "n_observations": self.n_observations,
            "legal_keys": self.legal_keys,
            "observed_keys": self.observed_keys,
            "coverage_fraction": self.coverage_fraction,
            "coverage_complete": self.coverage_complete,
            "min_cells_pass": self.min_cells_pass,
            "min_drugs_pass": self.min_drugs_pass,
            "min_observations_pass": self.min_observations_pass,
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["digest"] = self.digest
        return payload


@dataclass(frozen=True)
class ExactKeyReport:
    """Training-side exact-key completeness (missing/zero-width curves refused)."""

    compound_ids: tuple[str, ...]
    n_expected_keys: int
    n_observed_keys: int
    n_missing_keys: int
    n_missing_curves: int
    n_zero_width_curves: int
    digest_value: str = ""

    def __post_init__(self) -> None:
        _sequence_of_text(self.compound_ids, "exact_keys/compound_ids",
                          pattern=_BROAD_ID)
        for name in (
            "n_expected_keys",
            "n_observed_keys",
            "n_missing_keys",
            "n_missing_curves",
            "n_zero_width_curves",
        ):
            _integer(getattr(self, name), f"exact_keys/{name}")
        if self.n_expected_keys != self.n_observed_keys + self.n_missing_keys:
            _wrong("E-REF-001", "exact_keys/n_expected_keys",
                   "observed + missing", self.n_expected_keys)
        object.__setattr__(self, "digest_value", stable_digest(self._payload()))

    @property
    def digest(self) -> str:
        return self.digest_value

    @property
    def ok(self) -> bool:
        return self.n_missing_curves == 0 and self.n_zero_width_curves == 0

    def _payload(self) -> dict[str, Any]:
        return {
            "compound_ids": list(self.compound_ids),
            "n_expected_keys": self.n_expected_keys,
            "n_observed_keys": self.n_observed_keys,
            "n_missing_keys": self.n_missing_keys,
            "n_missing_curves": self.n_missing_curves,
            "n_zero_width_curves": self.n_zero_width_curves,
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["ok"] = self.ok
        payload["digest"] = self.digest
        return payload


@dataclass(frozen=True)
class AdmissionReport:
    """Frozen training-only admission plus separately reported holdout coverage."""

    schema: str
    profile: str
    dataset_digest: str
    split_digest: str
    candidate_window_digest: str
    anchor_table_digest: str
    thresholds_digest: str
    training_only: bool
    holdout_role: str
    candidates_independent_of_holdout: bool
    dataset_digest_matches: bool
    drug_admissions: tuple[DrugAdmission, ...]
    admitted_compound_ids: tuple[str, ...]
    refused_compound_ids: tuple[str, ...]
    holdout_coverage: HoldoutCoverage
    exact_keys: ExactKeyReport
    status: str
    reasons: tuple[str, ...]
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != ADMISSION_SCHEMA:
            _wrong("E-SCHEMA-001", "admission_report/schema", ADMISSION_SCHEMA,
                   self.schema)
        if self.profile not in PROFILES:
            _wrong("E-SCHEMA-001", "admission_report/profile", list(PROFILES),
                   self.profile)
        for name in (
            "dataset_digest",
            "split_digest",
            "candidate_window_digest",
            "anchor_table_digest",
            "thresholds_digest",
        ):
            _sha256(getattr(self, name), f"admission_report/{name}")
        if self.training_only is not True:
            _wrong("E-SPLIT-001", "admission_report/training_only", True,
                   self.training_only)
        if self.holdout_role != "report_only":
            _wrong("E-SPLIT-001", "admission_report/holdout_role",
                   "report_only", self.holdout_role)
        if self.candidates_independent_of_holdout is not True:
            _wrong("E-SPLIT-001", "admission_report/candidates_independent_of_holdout",
                   True, self.candidates_independent_of_holdout)
        _boolean(self.dataset_digest_matches, "admission_report/dataset_digest_matches")
        if not isinstance(self.drug_admissions, tuple) or not self.drug_admissions:
            _wrong("E-SCHEMA-001", "admission_report/drug_admissions",
                   "a non-empty tuple", None)
        ids = [item.compound_id for item in self.drug_admissions]
        if ids != sorted(set(ids)):
            _wrong("E-MAP-001", "admission_report/drug_admissions",
                   "sorted unique compound ids", ids)
        for item in self.drug_admissions:
            if not isinstance(item, DrugAdmission):
                _wrong("E-SCHEMA-001", "admission_report/drug_admissions",
                       "DrugAdmission instances", type(item).__name__)
        admitted = tuple(
            item.compound_id for item in self.drug_admissions if item.admitted
        )
        refused = tuple(
            item.compound_id for item in self.drug_admissions if not item.admitted
        )
        if admitted != self.admitted_compound_ids:
            _wrong("E-REF-001", "admission_report/admitted_compound_ids",
                   admitted, self.admitted_compound_ids)
        if refused != self.refused_compound_ids:
            _wrong("E-REF-001", "admission_report/refused_compound_ids",
                   refused, self.refused_compound_ids)
        if not isinstance(self.holdout_coverage, HoldoutCoverage):
            _wrong("E-SCHEMA-001", "admission_report/holdout_coverage",
                   "a HoldoutCoverage", type(self.holdout_coverage).__name__)
        if not isinstance(self.exact_keys, ExactKeyReport):
            _wrong("E-SCHEMA-001", "admission_report/exact_keys",
                   "an ExactKeyReport", type(self.exact_keys).__name__)
        if self.status not in ADMISSION_STATUSES:
            _wrong("E-SCHEMA-001", "admission_report/status",
                   list(ADMISSION_STATUSES), self.status)
        _sequence_of_text(self.reasons, "admission_report/reasons")
        unknown = set(self.reasons) - set(_REPORT_REASONS)
        if unknown:
            _wrong("E-SCHEMA-001", "admission_report/reasons",
                   list(_REPORT_REASONS), sorted(unknown))
        object.__setattr__(self, "digest_value", stable_digest(self._payload()))

    @property
    def digest(self) -> str:
        return self.digest_value

    @property
    def training_admission_digest(self) -> str:
        """Digest of the training-only gating, independent of holdout coverage."""

        return stable_digest(
            {
                "drug_admissions": [item.to_dict() for item in self.drug_admissions],
                "admitted_compound_ids": list(self.admitted_compound_ids),
                "refused_compound_ids": list(self.refused_compound_ids),
                "exact_keys": self.exact_keys.to_dict(),
            }
        )

    @property
    def ready(self) -> bool:
        return self.status == STATUS_READY

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "profile": self.profile,
            "dataset_digest": self.dataset_digest,
            "split_digest": self.split_digest,
            "candidate_window_digest": self.candidate_window_digest,
            "anchor_table_digest": self.anchor_table_digest,
            "thresholds_digest": self.thresholds_digest,
            "training_only": self.training_only,
            "holdout_role": self.holdout_role,
            "candidates_independent_of_holdout": self.candidates_independent_of_holdout,
            "dataset_digest_matches": self.dataset_digest_matches,
            "drug_admissions": [item.to_dict() for item in self.drug_admissions],
            "admitted_compound_ids": list(self.admitted_compound_ids),
            "refused_compound_ids": list(self.refused_compound_ids),
            "holdout_coverage": self.holdout_coverage.to_dict(),
            "exact_keys": self.exact_keys.to_dict(),
            "status": self.status,
            "reasons": list(self.reasons),
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["training_admission_digest"] = self.training_admission_digest
        payload["ready"] = self.ready
        payload["digest"] = self.digest
        return payload


_REPORT_REASONS: tuple[str, ...] = (
    "dataset_digest_drift",
    "holdout_below_floor",
    "holdout_coverage_incomplete",
    "insufficient_admitted_drugs",
    "missing_training_curve",
    "zero_width_training_curve",
)


def _selected_conditions_by_drug(
    dataset: stage_o_data.StageODataset,
) -> dict[str, tuple[stage_o_data.DrugCondition, ...]]:
    grouped: dict[str, list[stage_o_data.DrugCondition]] = {}
    for condition in dataset.table.conditions:
        grouped.setdefault(condition.compound_id, []).append(condition)
    return {
        compound_id: select_published_curve(tuple(conditions))
        for compound_id, conditions in grouped.items()
    }


def training_admission(
    dataset: stage_o_data.StageODataset,
    *,
    split: SealedInnerSplit,
    candidates: DrugCandidateWindow,
    thresholds: AdmissionThresholds = DEFAULT_THRESHOLDS,
) -> tuple[DrugAdmission, ...]:
    """Pure training-only per-drug admission (no holdout value is read).

    This is the invariant surface the design requires: the per-drug decisions
    depend only on the revision fit cells, the declared potency reference and
    the frozen anchor presence.  It deliberately does not require a frozen
    contract or a dataset digest, so a holdout-mask change can be audited
    without re-freezing the contract.
    """

    if not isinstance(dataset, stage_o_data.StageODataset):
        _wrong("E-SCHEMA-001", "admission/dataset", "a StageODataset",
               type(dataset).__name__)
    if not isinstance(split, SealedInnerSplit):
        _wrong("E-SCHEMA-001", "admission/split", "a SealedInnerSplit",
               type(split).__name__)
    if not isinstance(candidates, DrugCandidateWindow):
        _wrong("E-SCHEMA-001", "admission/candidates", "a DrugCandidateWindow",
               type(candidates).__name__)
    if not isinstance(thresholds, AdmissionThresholds):
        _wrong("E-SCHEMA-001", "admission/thresholds", "an AdmissionThresholds",
               type(thresholds).__name__)
    selected = _selected_conditions_by_drug(dataset)
    admissions: list[DrugAdmission] = []
    for candidate in candidates.candidates:
        conditions = selected.get(candidate.compound_id, ())
        training = _curve_block(dataset, conditions, split.revision_fit_cell_ids)
        reference = candidate.training_potency_reference_uM
        below = reference is not None and any(
            dose < reference for dose in training.doses_uM
        )
        above = reference is not None and any(
            dose > reference for dose in training.doses_uM
        )
        reasons: list[str] = []
        if reference is None:
            reasons.append("missing_potency_reference")
        if training.n_cells < thresholds.min_training_cells_per_drug:
            reasons.append("insufficient_training_cells")
        if len(training.doses_uM) < thresholds.min_training_doses_per_drug:
            reasons.append("insufficient_training_doses")
        if thresholds.require_training_dose_each_side_of_k:
            if not below:
                reasons.append("no_training_dose_below_k")
            if not above:
                reasons.append("no_training_dose_above_k")
        if not candidate.anchored:
            reasons.append("missing_independent_target_inhibition_anchor")
        ordered = tuple(sorted(set(reasons)))
        admissions.append(
            DrugAdmission(
                compound_id=candidate.compound_id,
                drug_class=candidate.drug_class,
                target_node=candidate.target_node,
                anchor_id=candidate.anchor_id or "missing_anchor",
                potency_reference_uM=reference,
                n_training_cells=training.n_cells,
                n_training_doses=len(training.doses_uM),
                training_doses_uM=training.doses_uM,
                n_training_observations=training.n_observations,
                dose_below_reference=below,
                dose_above_reference=above,
                status="REFUSED" if ordered else "ADMITTED",
                reasons=ordered,
            )
        )
    return tuple(admissions)


def holdout_coverage(
    dataset: stage_o_data.StageODataset,
    *,
    split: SealedInnerSplit,
    candidates: DrugCandidateWindow,
    thresholds: AdmissionThresholds = DEFAULT_THRESHOLDS,
) -> HoldoutCoverage:
    """Report-only revision-sealed-side coverage (never a gating input)."""

    if not isinstance(split, SealedInnerSplit) or not isinstance(
        candidates, DrugCandidateWindow
    ):
        _wrong("E-SCHEMA-001", "coverage/parts",
               "a SealedInnerSplit and a DrugCandidateWindow", None)
    if not isinstance(thresholds, AdmissionThresholds):
        _wrong("E-SCHEMA-001", "coverage/thresholds", "an AdmissionThresholds",
               type(thresholds).__name__)
    selected = _selected_conditions_by_drug(dataset)
    coverage_cells: set[str] = set()
    coverage_drugs: list[str] = []
    coverage_observations = 0
    legal_keys = 0
    observed_keys = 0
    for candidate in candidates.candidates:
        conditions = selected.get(candidate.compound_id, ())
        block = _curve_block(dataset, conditions, split.revision_sealed_cell_ids)
        legal_keys += block.legal_keys
        observed_keys += block.observed_keys
        coverage_observations += block.n_observations
        if block.n_cells:
            coverage_drugs.append(candidate.compound_id)
            coverage_cells.update(block.observed_cell_ids)
    coverage_fraction = 0.0 if legal_keys == 0 else observed_keys / legal_keys
    return HoldoutCoverage(
        n_cells=len(coverage_cells),
        n_drugs=len(coverage_drugs),
        n_observations=coverage_observations,
        legal_keys=legal_keys,
        observed_keys=observed_keys,
        coverage_fraction=coverage_fraction,
        coverage_complete=legal_keys > 0 and observed_keys == legal_keys,
        min_cells_pass=len(coverage_cells) >= thresholds.min_holdout_cells,
        min_drugs_pass=len(coverage_drugs) >= thresholds.min_holdout_drugs,
        min_observations_pass=(
            coverage_observations >= thresholds.min_holdout_observations
        ),
    )


def training_exact_keys(
    dataset: stage_o_data.StageODataset,
    *,
    split: SealedInnerSplit,
    admitted: Sequence[DrugAdmission],
) -> ExactKeyReport:
    """Training-side exact-key completeness over the admitted drugs."""

    if not isinstance(split, SealedInnerSplit):
        _wrong("E-SCHEMA-001", "exact_keys/split", "a SealedInnerSplit",
               type(split).__name__)
    selected = _selected_conditions_by_drug(dataset)
    table = dataset.table
    cell_index = {cell_id: index for index, cell_id in enumerate(table.cell_ids)}
    rows = [cell_index[cell_id] for cell_id in split.revision_fit_cell_ids]
    expected = 0
    observed = 0
    missing_curves = 0
    zero_width = 0
    for admission in admitted:
        conditions = selected.get(admission.compound_id, ())
        columns = [
            table.condition_index(
                condition.compound_id, condition.screen_id, condition.dose_uM
            )
            for condition in conditions
        ]
        if not columns:
            expected += len(rows)
            missing_curves += len(rows)
            continue
        block = table.values[np.ix_(rows, columns)]
        finite = np.isfinite(block)
        expected += block.size
        observed += int(finite.sum())
        for row in range(block.shape[0]):
            count = int(finite[row].sum())
            if count == 0:
                missing_curves += 1
            elif count >= 2:
                values = block[row][finite[row]]
                if float(values.max()) == float(values.min()):
                    zero_width += 1
    return ExactKeyReport(
        compound_ids=tuple(item.compound_id for item in admitted),
        n_expected_keys=expected,
        n_observed_keys=observed,
        n_missing_keys=expected - observed,
        n_missing_curves=missing_curves,
        n_zero_width_curves=zero_width,
    )


def _admission_reasons(
    admissions: Sequence[DrugAdmission],
    coverage: HoldoutCoverage,
    exact_keys: ExactKeyReport,
    thresholds: AdmissionThresholds,
    *,
    dataset_digest_matches: bool,
) -> tuple[str, ...]:
    reasons: list[str] = []
    if not dataset_digest_matches:
        reasons.append("dataset_digest_drift")
    admitted = [item for item in admissions if item.admitted]
    if len(admitted) < thresholds.min_admitted_drugs:
        reasons.append("insufficient_admitted_drugs")
    if exact_keys.n_missing_curves:
        reasons.append("missing_training_curve")
    if exact_keys.n_zero_width_curves:
        reasons.append("zero_width_training_curve")
    if not (
        coverage.min_cells_pass
        and coverage.min_drugs_pass
        and coverage.min_observations_pass
    ):
        reasons.append("holdout_below_floor")
    if thresholds.require_complete_holdout_coverage and not coverage.coverage_complete:
        reasons.append("holdout_coverage_incomplete")
    return tuple(sorted(set(reasons)))


def _assemble_admission_report(
    contract: StageO3bContract,
    dataset: stage_o_data.StageODataset,
    thresholds: AdmissionThresholds,
) -> AdmissionReport:
    """Assemble the frozen admission report from the pure helpers."""

    split = contract.split
    admissions = training_admission(
        dataset, split=split, candidates=contract.candidates, thresholds=thresholds
    )
    coverage = holdout_coverage(
        dataset, split=split, candidates=contract.candidates, thresholds=thresholds
    )
    admitted = tuple(item for item in admissions if item.admitted)
    exact_keys = training_exact_keys(dataset, split=split, admitted=admitted)
    dataset_digest_matches = dataset.digest == contract.data.dataset_digest
    reasons = _admission_reasons(
        admissions,
        coverage,
        exact_keys,
        thresholds,
        dataset_digest_matches=dataset_digest_matches,
    )
    status = STATUS_READY if not reasons else STATUS_NOT_TESTABLE
    return AdmissionReport(
        schema=ADMISSION_SCHEMA,
        profile=contract.profile,
        dataset_digest=dataset.digest,
        split_digest=split.digest,
        candidate_window_digest=contract.candidates.digest,
        anchor_table_digest=contract.anchors.digest,
        thresholds_digest=thresholds.digest,
        training_only=True,
        holdout_role="report_only",
        candidates_independent_of_holdout=True,
        dataset_digest_matches=dataset_digest_matches,
        drug_admissions=admissions,
        admitted_compound_ids=tuple(item.compound_id for item in admitted),
        refused_compound_ids=tuple(
            item.compound_id for item in admissions if not item.admitted
        ),
        holdout_coverage=coverage,
        exact_keys=exact_keys,
        status=status,
        reasons=reasons,
    )


def admit_candidates(
    contract: StageO3bContract,
    dataset: stage_o_data.StageODataset,
    *,
    thresholds: AdmissionThresholds | None = None,
) -> AdmissionReport:
    """Freeze training-only admission and report holdout coverage separately.

    Every per-drug decision uses only the revision fit cells.  The revision
    sealed cells feed only the ``HoldoutCoverage`` report (``report_only``), so
    a change in a holdout value or mask can never change the admitted set; the
    report records ``dataset_digest_matches`` (and refuses ``READY`` when the
    dataset bytes drifted) while ``training_admission_digest`` stays the
    invariant downstream code compares.  The pure helpers
    :func:`training_admission`, :func:`holdout_coverage` and
    :func:`training_exact_keys` expose the same computation directly.
    """

    if not isinstance(contract, StageO3bContract):
        _wrong("E-SCHEMA-001", "admission/contract", "a StageO3bContract",
               type(contract).__name__)
    if not isinstance(dataset, stage_o_data.StageODataset):
        _wrong("E-SCHEMA-001", "admission/dataset", "a StageODataset",
               type(dataset).__name__)
    declared = contract.thresholds if thresholds is None else thresholds
    if not isinstance(declared, AdmissionThresholds):
        _wrong("E-SCHEMA-001", "admission/thresholds", "an AdmissionThresholds",
               type(declared).__name__)
    if _contract_identity(contract) != contract.digest:
        _wrong("E-CLAIM-001", "admission/contract", "an intact contract identity",
               contract.digest)
    split = contract.split
    development = development_cell_split(dataset, seed=split.seed)
    if set(split.original_train_cell_ids) != set(development.train_ids):
        _wrong("E-SPLIT-001", "admission/split",
               "the frozen historical 297-cell development fit side",
               sorted(set(split.original_train_cell_ids)
                      ^ set(development.train_ids)))
    if set(split.historical_exposure.prior_inner_holdout_cell_ids) != set(
        development.validation_ids
    ):
        _wrong("E-SPLIT-001", "admission/historical_exposure",
               "the historical 72-cell inner holdout",
               sorted(set(split.historical_exposure.prior_inner_holdout_cell_ids)
                      ^ set(development.validation_ids)))
    if set(split.outer_sealed_cell_ids) != set(dataset.splits.cell.validation_ids):
        _wrong("E-SPLIT-001", "admission/outer_split",
               "the frozen O-1 outer-sealed side",
               sorted(set(split.outer_sealed_cell_ids)
                      ^ set(dataset.splits.cell.validation_ids)))
    return _assemble_admission_report(contract, dataset, declared)


# ---------------------------------------------------------------------------
# Contract construction and dataset verification


def build_contract(
    *,
    data: DataSnapshot,
    candidates: DrugCandidateWindow,
    anchors: TargetInhibitionAnchorTable,
    split: SealedInnerSplit,
    profile: str,
    ema: EffectMeasureAssertion | None = None,
    arms: ArmPair | None = None,
    thresholds: AdmissionThresholds = DEFAULT_THRESHOLDS,
    contract_id: str = CONTRACT_ID,
    contract_version: str = CONTRACT_VERSION,
    created_at: str = CREATED_AT,
) -> StageO3bContract:
    """Assemble and validate the frozen contract from its declared sections."""

    if not isinstance(data, DataSnapshot):
        _wrong("E-SCHEMA-001", "contract/data", "a DataSnapshot", type(data).__name__)
    if not isinstance(candidates, DrugCandidateWindow):
        _wrong("E-SCHEMA-001", "contract/candidates", "a DrugCandidateWindow",
               type(candidates).__name__)
    if not isinstance(anchors, TargetInhibitionAnchorTable):
        _wrong("E-SCHEMA-001", "contract/anchors", "a TargetInhibitionAnchorTable",
               type(anchors).__name__)
    if not isinstance(split, SealedInnerSplit):
        _wrong("E-SCHEMA-001", "contract/split", "a SealedInnerSplit",
               type(split).__name__)
    if profile not in PROFILES:
        _wrong("E-SCHEMA-001", "contract/profile", list(PROFILES), profile)
    claim = build_ema_claim(data) if ema is None else ema
    if arms is None:
        arms = build_arms(split.digest)
    return StageO3bContract(
        schema=CONTRACT_SCHEMA,
        contract_id=contract_id,
        contract_version=contract_version,
        created_at=created_at,
        profile=profile,
        data=data,
        ema=claim,
        candidates=candidates,
        anchors=anchors,
        split=split,
        arms=arms,
        thresholds=thresholds,
    )


def build_contract_from_dataset(
    dataset: stage_o_data.StageODataset,
    *,
    profile: str,
    root: str | Path | None = None,
    snapshot: DataSnapshot | None = None,
    anchors: Sequence[TargetInhibitionAnchor] = (),
    potency_reference: Mapping[str, float] | None = None,
    thresholds: AdmissionThresholds = DEFAULT_THRESHOLDS,
    seed: int = DEFAULT_SEED,
    inner_fraction: float = DEFAULT_INNER_FRACTION,
    development_inner_fraction: float = DEVELOPMENT_INNER_FRACTION,
    prior_inner_holdout_cell_ids: Sequence[str] | None = None,
    contract_id: str = CONTRACT_ID,
    created_at: str = CREATED_AT,
    train_compound_ids: Iterable[str] | None = None,
) -> StageO3bContract:
    """Freeze a complete contract from a loaded dataset and declared anchors.

    The builder never opens a response value for the split/window: the split
    uses the O-1 cell split plus a deterministic hash, and the window uses the
    O-2 MOA/target/dose policy on the drug training side.  A candidate without
    an anchor (or a non-empty window with an empty anchor table) raises
    ``E-EVIDENCE-001``: the design's stop, never an invented ``e_j = 1``.
    """

    if not isinstance(dataset, stage_o_data.StageODataset):
        _wrong("E-SCHEMA-001", "contract/dataset", "a StageODataset",
               type(dataset).__name__)
    if profile not in PROFILES:
        _wrong("E-SCHEMA-001", "contract/profile", list(PROFILES), profile)
    if snapshot is None:
        if root is None:
            _wrong("E-REF-001", "contract/snapshot",
                   "a frozen DataSnapshot or a local data root", None)
        snapshot = freeze_data_snapshot(
            root, profile=profile, dataset_digest=dataset.digest
        )
    anchor_table = build_anchor_table(anchors, snapshot_digest=snapshot.digest)
    anchor_map = {
        anchor.compound_id: anchor.anchor_id for anchor in anchor_table.anchors
    }
    split = seal_inner_split_from_dataset(
        dataset,
        source_snapshot_digest=snapshot.digest,
        profile=profile,
        seed=seed,
        inner_fraction=inner_fraction,
        development_inner_fraction=development_inner_fraction,
        prior_inner_holdout_cell_ids=prior_inner_holdout_cell_ids,
    )
    window = build_candidate_window(
        dataset,
        snapshot_digest=snapshot.digest,
        profile=profile,
        potency_reference=potency_reference,
        train_compound_ids=train_compound_ids,
        anchors=anchor_map,
    )
    return build_contract(
        data=snapshot,
        candidates=window,
        anchors=anchor_table,
        split=split,
        profile=profile,
        thresholds=thresholds,
        contract_id=contract_id,
        created_at=created_at,
    )


@dataclass(frozen=True)
class DatasetVerification:
    """Frozen lock/identity/admission verification against a loaded dataset."""

    schema: str
    ok: bool
    contract_digest: str
    dataset_digest: str
    identity: IdentityAudit
    admission: AdmissionReport
    violations: tuple[str, ...]
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != "cytoweave.stage_o.3b_dataset_verification/v1":
            _wrong("E-SCHEMA-001", "dataset_verification/schema",
                   "cytoweave.stage_o.3b_dataset_verification/v1", self.schema)
        _boolean(self.ok, "dataset_verification/ok")
        _sha256(self.contract_digest, "dataset_verification/contract_digest")
        _sha256(self.dataset_digest, "dataset_verification/dataset_digest")
        if not isinstance(self.identity, IdentityAudit):
            _wrong("E-SCHEMA-001", "dataset_verification/identity",
                   "an IdentityAudit", type(self.identity).__name__)
        if not isinstance(self.admission, AdmissionReport):
            _wrong("E-SCHEMA-001", "dataset_verification/admission",
                   "an AdmissionReport", type(self.admission).__name__)
        _sequence_of_text(self.violations, "dataset_verification/violations")
        object.__setattr__(self, "digest_value", stable_digest(self._payload()))

    @property
    def digest(self) -> str:
        return self.digest_value

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "ok": self.ok,
            "contract_digest": self.contract_digest,
            "dataset_digest": self.dataset_digest,
            "identity": self.identity.digest,
            "admission": self.admission.digest,
            "violations": list(self.violations),
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["identity_detail"] = self.identity.to_dict()
        payload["admission_detail"] = self.admission.to_dict()
        payload["digest"] = self.digest
        return payload


def verify_against_dataset(
    contract: StageO3bContract,
    dataset: stage_o_data.StageODataset,
    *,
    lock: ContractLock | None = None,
    thresholds: AdmissionThresholds | None = None,
) -> DatasetVerification:
    """Verify the frozen contract against a loaded O-1 dataset.

    The verification combines the section lock drift check, the alias-aware
    identity audit, the candidate/drug-fold separation, the frozen cell splits
    and the training-only admission report.  It never opens the 111 outer
    cells and never changes the frozen candidate set.
    """

    if not isinstance(contract, StageO3bContract):
        _wrong("E-SCHEMA-001", "verify/contract", "a StageO3bContract",
               type(contract).__name__)
    if not isinstance(dataset, stage_o_data.StageODataset):
        _wrong("E-SCHEMA-001", "verify/dataset", "a StageODataset",
               type(dataset).__name__)
    report = verify_contract(contract, lock=lock)
    violations: list[str] = list(report.violations)
    if dataset.digest != contract.data.dataset_digest:
        violations.append("dataset_digest_drift")
    development = development_cell_split(dataset, seed=contract.split.seed)
    if set(contract.split.original_train_cell_ids) != set(development.train_ids):
        violations.append("cell_split_drift")
    if set(contract.split.historical_exposure.prior_inner_holdout_cell_ids) != set(
        development.validation_ids
    ):
        violations.append("historical_exposure_drift")
    if set(contract.split.outer_sealed_cell_ids) != set(
        dataset.splits.cell.validation_ids
    ):
        violations.append("outer_split_drift")
    identity = audit_dataset_identity(dataset)
    violations.extend(identity.violations())
    train_compounds = set(dataset.splits.drug.train_compounds)
    compound_groups = {
        compound_id: group
        for group in identity.alias_groups
        for compound_id in group
    }
    for candidate in contract.candidates.candidates:
        if candidate.compound_id not in {
            compound.compound_id for compound in dataset.compounds
        }:
            violations.append(f"candidate_compound_missing:{candidate.compound_id}")
            continue
        group = compound_groups.get(candidate.compound_id, (candidate.compound_id,))
        if not set(group) <= train_compounds:
            violations.append(f"candidate_on_validation_drug_fold:{candidate.compound_id}")
    declared = contract.thresholds if thresholds is None else thresholds
    try:
        admission = admit_candidates(contract, dataset, thresholds=thresholds)
    except ContractError as exc:
        code = (
            exc.report.errors[0].code
            if getattr(exc, "report", None) is not None and exc.report.errors
            else "contract_error"
        )
        violations.append(f"admission_refused:{code}")
        admission = _assemble_admission_report(contract, dataset, declared)
    if not admission.ready:
        violations.append("admission_not_testable")
        violations.extend(f"admission_reason:{reason}" for reason in admission.reasons)
    ordered = tuple(sorted(set(violations)))
    return DatasetVerification(
        schema="cytoweave.stage_o.3b_dataset_verification/v1",
        ok=not ordered,
        contract_digest=report.contract_digest,
        dataset_digest=dataset.digest,
        identity=identity,
        admission=admission,
        violations=ordered,
    )


__all__ = [
    "MODULE_ID",
    "CONTRACT_SCHEMA",
    "SNAPSHOT_SCHEMA",
    "EMA_SCHEMA",
    "CANDIDATE_SCHEMA",
    "CANDIDATE_WINDOW_SCHEMA",
    "ANCHOR_TABLE_SCHEMA",
    "SPLIT_SCHEMA",
    "ARM_SCHEMA",
    "LOCK_SCHEMA",
    "VERIFICATION_SCHEMA",
    "ADMISSION_SCHEMA",
    "CONTRACT_VERSION",
    "CREATED_AT",
    "DEFAULT_CLAIM_ID",
    "CONTRACT_ID",
    "PROFILE_REAL",
    "PROFILE_SYNTHETIC",
    "PROFILES",
    "ORIGINAL_TRAIN_CELL_COUNT",
    "OUTER_SEALED_CELL_COUNT",
    "DEVELOPMENT_INNER_FRACTION",
    "DEFAULT_SEED",
    "DEFAULT_INNER_FRACTION",
    "MIN_INNER_FRACTION",
    "MAX_INNER_FRACTION",
    "SPLIT_STRATEGY",
    "SPLIT_HASH_RULE",
    "EXPOSURE_STATE",
    "ADMITTED_DRUG_CLASSES",
    "TARGET_NODE_BY_CLASS",
    "CLASS_TARGET_GENES",
    "CLASS_BY_MOA_TOKEN",
    "CANDIDATE_EXCLUSION_REASONS",
    "ADMISSION_REJECT_REASONS",
    "STATUS_READY",
    "STATUS_NOT_TESTABLE",
    "ADMISSION_STATUSES",
    "POTENCY_REFERENCE_SOURCES",
    "ANCHOR_SOURCE_KINDS",
    "ARM_IDS",
    "E_RULES",
    "E_SOURCE_BY_ARM",
    "MODEL_ID",
    "G2B_CRITERIA",
    "FORBIDDEN_CLAIMS",
    "FORBIDDEN_NETWORK_MODULES",
    "SourceFileSpec",
    "SOURCE_FILES",
    "SOURCE_FILE_ROLES",
    "SourceFileHash",
    "hash_source_files",
    "DataSnapshot",
    "freeze_data_snapshot",
    "verify_data_snapshot",
    "EFFECT_MEASURES",
    "ENDPOINTS",
    "DIRECTION_POLICIES",
    "LFC_SIGN_POLICIES",
    "EMA_STATEMENT",
    "erk_structure_digest",
    "EffectMeasureAssertion",
    "build_ema_claim",
    "normalise_drug_name",
    "compound_alias_names",
    "alias_groups",
    "resolve_compound",
    "IdentityAudit",
    "audit_dataset_identity",
    "classify_compound",
    "DrugCandidate",
    "build_drug_candidate",
    "DrugExclusion",
    "DrugCandidateWindow",
    "build_candidate_window",
    "TargetInhibitionAnchor",
    "build_target_inhibition_anchor",
    "TargetInhibitionAnchorTable",
    "build_anchor_table",
    "HistoricalExposure",
    "build_historical_exposure",
    "SealedInnerSplit",
    "build_sealed_inner_split",
    "development_cell_split",
    "seal_inner_split_from_dataset",
    "ArmMask",
    "build_arm_mask",
    "ArmAlgorithm",
    "build_arm_algorithm",
    "GateCriterion",
    "ArmDecisionRule",
    "build_arm_decision_rule",
    "ArmSpec",
    "ArmPair",
    "build_arms",
    "AdmissionThresholds",
    "DEFAULT_THRESHOLDS",
    "StageO3bContract",
    "contract_sections",
    "ContractLock",
    "lock_contract",
    "VerificationReport",
    "verify_contract",
    "select_published_curve",
    "DrugAdmission",
    "HoldoutCoverage",
    "ExactKeyReport",
    "AdmissionReport",
    "admit_candidates",
    "training_admission",
    "holdout_coverage",
    "training_exact_keys",
    "DatasetVerification",
    "verify_against_dataset",
    "build_contract",
    "build_contract_from_dataset",
]
