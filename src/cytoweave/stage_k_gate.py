"""Stage K-2 relative admission gate, preregistration freeze and evaluation lock.

Design authority: ``docs/design/stage-k-relative-data-discovery.md`` §2, §2.1,
§3.1, §4 and §6 (Stage K-2).  Stage K re-evaluates the Stage J/v1 G4 checks in
their canonical order and adds exactly one fixed policy::

    CALIBRATION mode = RELATIVE_ONLY

with four machine-verifiable sub-checks that must *all* be ``PASS``:

``MATCHED_UNTREATED``
    The matched untreated baseline group, the control raw keys and the
    per-site available-control counts are declared and agree with the K-1
    sample map; every required panel site has a matched control for every
    treated sample.
``NORMALIZATION_PROTOCOL``
    The frozen transform order, intensity column/unit, total-protein strategy
    (``protein_adjusted=false``), fold-fit strategy, panel mapping SHA and the
    replayed normalized-panel output SHA are declared and agree with the K-1
    products.  No second global normalization is claimed.
``LINEAR_RANGE_QC``
    Per required panel site, per-input (or reviewed-proxy) intensity series are
    supplied; the gate re-computes the slope, ``R2``, within-level CV and input
    range from the raw series and verifies the thresholds, the in-range mask and
    the out-of-range ledger.  Missing per-input evidence is ``NOT_TESTABLE``
    (and therefore ``NO_GO``) by design; the K-1 products never pretend the
    panel is ``IN_RANGE``.
``REPLICATE_STRUCTURE``
    The sample -> culture/batch/technical mapping, the frozen 5 x 6 raw grid,
    the replicate/time holdout split summary and the declared cross-fold
    dependency blocks are verified; a shared biological unit crossing the
    train/replicate-holdout boundary is leakage and cannot pass.

The gate consumes the K-1 products (:mod:`cytoweave.stage_k_data`:
``sample_map.tsv``, ``normalized_panel.tsv``, ``qc_manifest.json``,
``source_lock.json`` and the byte-pinned data files) and the frozen K-3
structures (:mod:`cytoweave.stage_k_model`: candidates ``K-M0..K-M7``, panel
sites, split plan, masked training view, validation edge table and the E05
evaluation lock).  It never fabricates an absolute ``GO``: ``fit_ready`` /
``identify_ready`` stay permanently ``false`` and the only readiness flag it can
open is ``relative_fit_ready`` for this exact reviewed relative request.
``relative_edge_claim_ready`` stays ``false`` until a separate G3 claim process.

Numeric entry (compile / simulate / likelihood / candidates / fit / ranking /
design ordering) is disabled for every non-``GO`` report: the guarded
:class:`StageKNumericEntry` raises before calling any supplied operation, so a
refused path cannot reach a numeric call.  Reports bind content digests only and
never carry a local path, raw payload row, network use or a hidden E05 truth.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
from types import MappingProxyType
from typing import Any

from .errors import FrozenMap, TestStatus, contract_fail
from .specs import FrozenSpec, canonical_json, stable_digest
from .stage_i_admission import (
    CHECK_IDS as G4_CHECK_IDS,
    DECISION_GO,
    DECISION_NO_GO,
    DECISIONS,
)
from .stage_k_data import (
    AUXILIARY_PANEL_SITE_KEYS,
    CELL_LINE,
    CONDITION_BY_TIME_MIN,
    DATASET_FILES,
    DOSE_NG_PER_ML,
    ENRICHMENT_METHOD,
    EVIDENCE_BYTES,
    EVIDENCE_FILE_NAME,
    EVIDENCE_ID,
    EVIDENCE_SHA256,
    GAUGE_ID,
    GAUGE_UNIT,
    LICENSE_ID,
    LICENSE_URI,
    LINEAR_RANGE_QC_STATUS,
    NORMALIZED_PANEL_COLUMNS,
    NORMALIZED_PANEL_SCHEMA,
    NORMALIZATION_PROTOCOL,
    OUTPUT_FILES,
    OUTPUT_ROLES,
    OUTPUT_SCHEMAS,
    PANEL_SCHEMA,
    PANEL_MEMBERS,
    PROTEIN_ADJUSTED,
    QC_MANIFEST_SCHEMA,
    RELATIVE_BASELINE_MISSING,
    RELATIVE_CENSORED_NOT_IMPUTED,
    RELATIVE_CLAIM_SCOPE,
    RELATIVE_OBSERVED,
    RELATIVE_STATUS_VALUES,
    REPLICATES,
    REQUIRED_PANEL_SITE_KEYS,
    SAMPLE_MAP_COLUMNS,
    SAMPLE_MAP_SCHEMA,
    SECOND_NORMALIZATION_APPLIED,
    SOURCE_LOCK_SCHEMA,
    STATUS_MISSING_UNKNOWN,
    STATUS_OBSERVED,
    STATUS_VALUES,
    STIMULUS,
    STUDY_ID,
    TIME_POINTS_MIN,
    build_synthetic_products,
)
from .stage_k_model import (
    CANDIDATE_IDS,
    EDGE_TABLE_SCHEMA,
    EVALUATION_LOCK_SCHEMA,
    HIDDEN_EDGE_ID,
    REPLICATE_BATCHES,
    SAMPLES,
    SITE_IDS,
    SPLITS,
    STRUCTURE_IDS,
    TRAINING_VIEW_MASKED_FIELDS,
    EvaluationLock,
    TrainingView,
    edge_table_tsv,
    evaluation_lock as frozen_evaluation_lock,
    hidden_truth_digest,
    public_candidates_digest,
    public_evidence_digest,
    training_view,
)


# ---------------------------------------------------------------------------
# Schema identity and fixed vocabulary

#: Relative admission report schema tag (design §2 suggests this exact name).
ADMISSION_REPORT_SCHEMA = "cytoweave.stage_k.relative_admission/v1"

#: Frozen preregistration artifact schema tag (design §2.1).
PREREGISTRATION_SCHEMA = "cytoweave.stage_k.preregistration/v1"

#: Reviewed relative request schema tag.
RELATIVE_REQUEST_SCHEMA = "cytoweave.stage_k.relative_request/v1"

#: Reviewed relative evidence schema tag (the four CALIBRATION inputs).
RELATIVE_EVIDENCE_SCHEMA = "cytoweave.stage_k.relative_evidence/v1"

#: Controlled first-run receipt schema tag.
START_RECEIPT_SCHEMA = "cytoweave.stage_k.start_receipt/v1"

#: K-1 product bundle schema tag.
PRODUCTS_SCHEMA = "cytoweave.stage_k.relative_products/v1"

#: K-3 network-context schema tag.
NETWORK_CONTEXT_SCHEMA = "cytoweave.stage_k.network_context/v1"

#: Per-request admission input container schema tag.
ADMISSION_INPUTS_SCHEMA = "cytoweave.stage_k.relative_admission_inputs/v1"

#: Committed Stage K-2 fixture schema tag.
FIXTURE_SCHEMA = "cytoweave.stage_k.admission_fixture/v1"

#: Deterministic fixture check-report schema tag.
FIXTURE_CHECK_SCHEMA = "cytoweave.stage_k.admission_fixture_check/v1"

#: Fixture identity/version.
FIXTURE_ID = "stage_k_relative_admission"
FIXTURE_VERSION = "1.0.0"
CREATED_AT = "2026-12-10"

#: Code version bound into every report (kept in sync with the package version).
CODE_VERSION = "0.1.0"

#: Canonical Stage J/v1 G4 check order (Stage K re-uses it unchanged).
CHECK_IDS: tuple[str, ...] = G4_CHECK_IDS

#: Fixed check that receives the ``RELATIVE_ONLY`` policy.
CALIBRATION_CHECK_ID = "CALIBRATION"

#: The four ``CALIBRATION=RELATIVE_ONLY`` sub-checks, in canonical order.
CALIBRATION_SUBCHECK_IDS: tuple[str, ...] = (
    "MATCHED_UNTREATED",
    "NORMALIZATION_PROTOCOL",
    "LINEAR_RANGE_QC",
    "REPLICATE_STRUCTURE",
)

#: The only claim scope this gate may ever open.
CLAIM_SCOPE = RELATIVE_CLAIM_SCOPE

#: The fixed calibration mode of this branch.
CALIBRATION_MODE = "RELATIVE_ONLY"

#: Absolute gates that stay permanently closed, on GO and on NO_GO alike.
DISABLED_ABSOLUTE_GATES: tuple[str, ...] = (
    "absolute_calibration",
    "absolute_concentration",
    "absolute_kinetics",
    "flux",
    "occupancy_or_stoichiometry",
    "fit_ready",
    "identify_ready",
    "mechanism_claim_ready",
)

#: Numeric-entry actions disabled unless the report is a fresh relative GO.
NUMERIC_ENTRY_ACTIONS: tuple[str, ...] = (
    "compile",
    "simulate",
    "likelihood",
    "candidates",
    "fit",
    "rank",
    "design_order",
)

#: Frozen normalization transform identity declared by the reviewed evidence.
NORMALIZATION_TRANSFORM_VERSION = "cytoweave.stage_k.normalization/matched_untreated/v1"

#: Frozen transform order (design §1.1).
NORMALIZATION_TRANSFORM_ORDER: tuple[str, ...] = (
    "max_of_positive_peptide_intensities",
    "log2",
    "matched_untreated_subtraction",
)

#: Total-protein strategy of the relative release (no protein adjustment).
TOTAL_PROTEIN_STRATEGY = "not_adjusted_declared_proxy"

#: Frozen intensity unit of the author-processed relative release (design §1.2).
INTENSITY_UNIT = "author_relative_intensity"

#: Fold-fit strategy: the training-fold reference is locked before scoring.
FOLD_FIT_STRATEGY = "train_fold_locked_reference"

#: Linear-range QC threshold identity and values (design §1.2).
LINEAR_RANGE_THRESHOLD_VERSION = "cytoweave.stage_k.linear_range_qc/thresholds/v1"
LINEAR_RANGE_THRESHOLDS: Mapping[str, Any] = FrozenMap(
    {
        "min_input_levels": 3,
        "min_readings_per_level": 2,
        "slope_low": 0.8,
        "slope_high": 1.2,
        "min_r_squared": 0.90,
        "max_within_level_cv": 0.25,
    }
)

#: Allowed per-input series provenance kinds.
LINEAR_SOURCE_KINDS: tuple[str, ...] = ("per_input_intensity_series", "reviewed_proxy")

#: Out-of-range disposition accepted from the reviewed linearity evidence.
OUT_OF_RANGE_DISPOSITION = "excluded_from_relative_fit"

#: Minimum observations per required site and sampling condition after the
#: in-range mask (design §2.1 recommends at least three biological observations).
MIN_REQUIRED_OBSERVATIONS_PER_CONDITION = 3

#: The replicate-holdout plan: two of six independent cultures per treated time.
REPLICATE_HOLDOUT_COUNT = 2

#: Declared cross-fold dependency bases (design §4).
DEPENDENCY_BASES: tuple[str, ...] = (
    "time_holdout_shares_training_culture",
    "paired_untreated_baseline_frozen_input",
    "holdout_pair_isolation",
)

#: Evidence provenance tags.
EVIDENCE_PROVENANCE = ("synthetic_fixture", "reviewed_local")

#: Requested intervention vocabulary; the K request records only the EGF input.
INTERVENTION_KINDS = ("input_event", "chemical", "genetic", "vehicle")

#: Accepted license redistribution terms states.
LICENSE_TERMS_STATUSES = ("effective", "pending", "unknown")
LICENSE_REDISTRIBUTION = ("allowed", "not_allowed")

#: Local-path markers that must never appear in a report or fixture member.
LOCAL_PATH_MARKERS: tuple[str, ...] = (
    "/Users/",
    "/home/",
    "/private/",
    "file://",
    "C:\\",
    "D:\\",
)

#: Real-data markers that must never appear in the self-authored fixture.
REAL_DATA_MARKERS: tuple[str, ...] = (
    "PXD062515",
    "dc0ed9f2",
    "MOESM4",
    "PRIDE",
    "R2HaPpY",
    "FeIMAC",
    "EMBO",
    "HeLa",
)

_REPLICATE_LABEL = re.compile(r"^rep([1-9])$")
_K3_SAMPLE_ID = re.compile(r"^sk\.rep([0-9]{2})\.t([0-9]{2})$")
_SHA256_TEXT = re.compile(r"^[0-9a-f]{64}$")

#: The K-1 product site key (accession + residue + position) and the K-3 panel
#: site id (gene + residue + position) name the same frozen sites.  The gate
#: keeps the K-1 raw namespace for product lookups and the K-3 namespace for the
#: preregistered panel/evidence declarations, translating at the boundary.
K1_TO_K3_SITE: Mapping[str, str] = MappingProxyType(
    {
        member.site_key: f"{member.gene}_{member.residue}{member.position}"
        for member in PANEL_MEMBERS
    }
)
K3_TO_K1_SITE: Mapping[str, str] = MappingProxyType(
    {value: key for key, value in K1_TO_K3_SITE.items()}
)


def _k3_site_id(site_key: str) -> str:
    resolved = K1_TO_K3_SITE.get(site_key)
    if resolved is None:
        _wrong("E-REF-001", "/site_key", "a frozen K-1 panel site key", site_key)
    return resolved


def _k1_site_key(site_id: str) -> str:
    resolved = K3_TO_K1_SITE.get(site_id)
    if resolved is None:
        _wrong("E-REF-001", "/site_id", "a frozen K-3 panel site id", site_id)
    return resolved


#: Required panel members in the K-3 site-id namespace.
REQUIRED_PANEL_SITE_IDS: tuple[str, ...] = tuple(
    _k3_site_id(key) for key in REQUIRED_PANEL_SITE_KEYS
)

_fail = partial(contract_fail, stage="claim", object_ref=("stage_k_gate",))


def _wrong(code: str, path: str, expected: Any, actual: Any, *, remedy: str = "") -> None:
    contract_fail(
        code,
        path,
        expected,
        actual,
        stage="schema",
        object_ref=("stage_k_gate",),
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


def _sha256(value: Any, path: str) -> str:
    text = _text(value, path)
    if _SHA256_TEXT.fullmatch(text) is None:
        _wrong("E-SCHEMA-001", path, "a lowercase hex SHA-256 digest", text)
    return text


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


def _number(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _wrong("E-NUM-001", path, "a finite real number", value)
    number = float(value)
    if not math.isfinite(number):
        _wrong("E-NUM-001", path, "a finite real number", value)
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
        _wrong(
            "E-SCHEMA-001",
            path,
            f"exactly the keys {sorted(keys)}",
            sorted(value),
        )
    return value


def _sequence(value: Any, path: str) -> tuple[Any, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        _wrong("E-SCHEMA-001", path, "an array", type(value).__name__)
    return tuple(value)


def _text_tuple(value: Any, path: str, *, nonempty: bool = True) -> tuple[str, ...]:
    items = _sequence(value, path)
    if nonempty and not items:
        _wrong("E-SCHEMA-001", path, "a non-empty array", items)
    resolved = tuple(_text(item, path) for item in items)
    if len(set(resolved)) != len(resolved):
        _wrong("E-SCHEMA-001", path, "unique entries", resolved)
    return resolved


def _parse_instant(value: Any, path: str) -> datetime:
    text = _text(value, path)
    try:
        return datetime.fromisoformat(text)
    except (TypeError, ValueError):
        _wrong("E-SCHEMA-001", path, "an ISO-8601 zoned instant", text)
    raise AssertionError("unreachable")  # pragma: no cover


def _canonical_json_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf-8")


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _plain(value: Any) -> Any:
    return json.loads(canonical_json(value))


def _read_canonical_json(path: str | Path, label: str) -> Mapping[str, Any]:
    target = Path(path)
    if not target.is_file():
        _wrong("E-REF-001", label, "a readable JSON artifact", target.name)
    raw = target.read_bytes()
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        _wrong("E-SCHEMA-001", label, "UTF-8 canonical JSON", type(exc).__name__)
    if not isinstance(payload, Mapping):
        _wrong("E-SCHEMA-001", label, "a JSON object", type(payload).__name__)
    if _canonical_json_bytes(payload) != raw:
        _wrong(
            "E-SERIAL-001",
            label,
            "the canonical deterministic JSON bytes",
            "non-canonical or tampered artifact",
            remedy="Regenerate the artifact; never edit a frozen declaration in place.",
        )
    return payload


def _read_tsv_bytes(raw: bytes, columns: Sequence[str], path: str) -> tuple[Mapping[str, str], ...]:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        _wrong("E-SCHEMA-001", path, "UTF-8 encoded TSV bytes", str(exc))
    if "\r" in text:
        _wrong("E-SCHEMA-001", path, "UTF-8 LF line endings", "a carriage return")
    if not text.endswith("\n"):
        _wrong("E-SCHEMA-001", path, "a trailing newline", "a truncated table")
    lines = text.split("\n")[:-1]
    if not lines:
        _wrong("E-SCHEMA-001", path, "a header line", "an empty table")
    header = lines[0].split("\t")
    if header != list(columns):
        _wrong("E-SCHEMA-001", f"{path}/header", list(columns), header)
    rows: list[Mapping[str, str]] = []
    for index, line in enumerate(lines[1:], start=1):
        if line == "":
            _wrong("E-SCHEMA-001", f"{path}/row{index}", "a non-empty row", "a blank row")
        cells = line.split("\t")
        if len(cells) != len(columns):
            _wrong(
                "E-SCHEMA-001",
                f"{path}/row{index}",
                f"{len(columns)} tab-separated fields",
                len(cells),
            )
        rows.append(FrozenMap(zip(columns, cells)))
    return tuple(rows)


def _optional_float(token: str, path: str) -> float | None:
    if token == "":
        return None
    try:
        number = float(token)
    except ValueError:
        _wrong("E-NUM-001", path, "an empty cell or a finite number", token)
    if not math.isfinite(number):
        _wrong("E-NUM-001", path, "a finite number", token)
    return number


def _optional_int(token: str, path: str) -> int | None:
    if token == "":
        return None
    try:
        return int(token)
    except ValueError:
        _wrong("E-SCHEMA-001", path, "an empty cell or an integer", token)


def _bool_token(token: str, path: str) -> bool:
    if token == "true":
        return True
    if token == "false":
        return False
    _wrong("E-SCHEMA-001", path, "true or false", token)


def _close(left: float, right: float, *, tolerance: float = 1e-6) -> bool:
    return math.isclose(left, right, rel_tol=0.0, abs_tol=tolerance)


def _aggregate_status(statuses: Sequence[TestStatus]) -> TestStatus:
    values = set(statuses)
    if TestStatus.FAIL in values:
        return TestStatus.FAIL
    if TestStatus.NUMERICALLY_UNRESOLVED in values:
        return TestStatus.NUMERICALLY_UNRESOLVED
    if TestStatus.NOT_TESTABLE in values:
        return TestStatus.NOT_TESTABLE
    return TestStatus.PASS


# ---------------------------------------------------------------------------
# Frozen gate check results


@dataclass(frozen=True)
class RelativeCheck(FrozenSpec):
    """One re-verifiable Stage K relative admission check.

    A ``PASS`` binds the content digest it evaluated and carries no blocker; any
    other status names the gap and the material that would unblock it.  A check
    derived from evidence may carry only IDs, digests and summary numbers, never
    a raw payload row or a local absolute path.
    """

    check_id: str
    status: TestStatus | str
    observed: Mapping[str, Any] = FrozenMap()
    required: Mapping[str, Any] = FrozenMap()
    evidence_digest: str | None = None
    blocker: str = ""
    remedy: str = ""

    def __post_init__(self) -> None:
        if self.check_id not in CHECK_IDS:
            _wrong(
                "E-SCHEMA-001",
                "/check_id",
                f"one of the canonical Stage J/v1 check IDs {list(CHECK_IDS)}",
                self.check_id,
            )
        try:
            status = TestStatus(self.status)
        except ValueError:
            _wrong("E-SCHEMA-001", "/status", [item.value for item in TestStatus], self.status)
        object.__setattr__(self, "status", status)
        if not isinstance(self.observed, Mapping) or not isinstance(self.required, Mapping):
            _wrong("E-SCHEMA-001", "/observed", "summary objects", type(self.observed).__name__)
        if self.evidence_digest is not None:
            _sha256(self.evidence_digest, "/evidence_digest")
        for name in ("blocker", "remedy"):
            if not isinstance(getattr(self, name), str):
                _wrong("E-SCHEMA-001", f"/{name}", "a string", getattr(self, name))
        if status is TestStatus.PASS:
            if self.evidence_digest is None:
                _wrong(
                    "E-REF-001",
                    "/evidence_digest",
                    "a content digest for a PASS check",
                    None,
                    remedy="A PASS must bind the records it evaluated.",
                )
            if self.blocker or self.remedy:
                _wrong("E-SCHEMA-001", "/blocker", "no blocker on a PASS check", self.blocker)
        elif not self.blocker.strip() or not self.remedy.strip():
            _wrong(
                "E-SCHEMA-001",
                "/blocker",
                "a blocker and remedy for every non-PASS check",
                [self.blocker, self.remedy],
            )
        super().__post_init__()

    @property
    def passed(self) -> bool:
        return self.status is TestStatus.PASS

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "check_id": self.check_id,
            "status": self.status.value,
            "observed": _plain(self.observed),
            "required": _plain(self.required),
            "evidence_digest": self.evidence_digest,
            "blocker": self.blocker,
            "remedy": self.remedy,
        }


@dataclass(frozen=True)
class CalibrationSubcheck(FrozenSpec):
    """One ``CALIBRATION=RELATIVE_ONLY`` sub-check result."""

    subcheck_id: str
    status: TestStatus | str
    observed: Mapping[str, Any] = FrozenMap()
    required: Mapping[str, Any] = FrozenMap()
    evidence_digest: str | None = None
    blocker: str = ""
    remedy: str = ""

    def __post_init__(self) -> None:
        if self.subcheck_id not in CALIBRATION_SUBCHECK_IDS:
            _wrong(
                "E-SCHEMA-001",
                "/subcheck_id",
                f"one of {list(CALIBRATION_SUBCHECK_IDS)}",
                self.subcheck_id,
            )
        try:
            status = TestStatus(self.status)
        except ValueError:
            _wrong("E-SCHEMA-001", "/status", [item.value for item in TestStatus], self.status)
        object.__setattr__(self, "status", status)
        if not isinstance(self.observed, Mapping) or not isinstance(self.required, Mapping):
            _wrong("E-SCHEMA-001", "/observed", "summary objects", type(self.observed).__name__)
        if self.evidence_digest is not None:
            _sha256(self.evidence_digest, "/evidence_digest")
        if status is TestStatus.PASS:
            if self.evidence_digest is None:
                _wrong("E-REF-001", "/evidence_digest", "a digest for a PASS sub-check", None)
            if self.blocker or self.remedy:
                _wrong("E-SCHEMA-001", "/blocker", "no blocker on a PASS sub-check", self.blocker)
        elif not self.blocker.strip() or not self.remedy.strip():
            _wrong(
                "E-SCHEMA-001",
                "/blocker",
                "a blocker and remedy for every non-PASS sub-check",
                [self.blocker, self.remedy],
            )
        super().__post_init__()

    @property
    def passed(self) -> bool:
        return self.status is TestStatus.PASS

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "subcheck_id": self.subcheck_id,
            "status": self.status.value,
            "observed": _plain(self.observed),
            "required": _plain(self.required),
            "evidence_digest": self.evidence_digest,
            "blocker": self.blocker,
            "remedy": self.remedy,
        }


def _make_check(
    check_id: str,
    status: TestStatus,
    observed: Mapping[str, Any],
    required: Mapping[str, Any],
    *,
    evidence_digest: str,
    blocker: str = "",
    remedy: str = "",
) -> RelativeCheck:
    common = {
        "check_id": check_id,
        "status": status,
        "observed": _plain(observed),
        "required": _plain(required),
        "evidence_digest": evidence_digest,
    }
    if status is TestStatus.PASS:
        return RelativeCheck(**common)
    return RelativeCheck(**common, blocker=blocker, remedy=remedy)


def _make_subcheck(
    subcheck_id: str,
    status: TestStatus,
    observed: Mapping[str, Any],
    required: Mapping[str, Any],
    *,
    evidence_digest: str,
    blocker: str = "",
    remedy: str = "",
) -> CalibrationSubcheck:
    common = {
        "subcheck_id": subcheck_id,
        "status": status,
        "observed": _plain(observed),
        "required": _plain(required),
        "evidence_digest": evidence_digest,
    }
    if status is TestStatus.PASS:
        return CalibrationSubcheck(**common)
    return CalibrationSubcheck(**common, blocker=blocker, remedy=remedy)


# ---------------------------------------------------------------------------
# K-1 product bundle


@dataclass(frozen=True)
class RelativeProducts(FrozenSpec):
    """A verified K-1 relative data product bundle.

    The six K-1 output files are parsed strictly and the full digest chain is
    recomputed: every data file byte count and SHA-256, the canonical
    ``source_lock.json`` data-file records, the dataset digest, and the
    ``qc_manifest.json`` cross-references.  The serialized TSV tables must be
    byte-identical to their declared schema columns, so a tampered or stale
    product bundle is rejected here rather than partially trusted later.
    """

    files: Mapping[str, bytes]
    schema: str = PRODUCTS_SCHEMA
    digests: Mapping[str, str] = FrozenMap()
    dataset_sha256: str = ""
    source_lock_sha256: str = ""
    qc_manifest_sha256: str = ""
    sample_map_sha256: str = ""
    normalized_panel_sha256: str = ""
    source_lock: Mapping[str, Any] = FrozenMap()
    qc_manifest: Mapping[str, Any] = FrozenMap()
    sample_rows: tuple[Mapping[str, Any], ...] = ()
    panel_rows: tuple[Mapping[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if self.schema != PRODUCTS_SCHEMA:
            _wrong("E-SCHEMA-001", "/schema", PRODUCTS_SCHEMA, self.schema)
        if not isinstance(self.files, Mapping):
            _wrong("E-SCHEMA-001", "/files", "a mapping of product file bytes", type(self.files).__name__)
        names = tuple(sorted(self.files))
        expected = tuple(sorted(OUTPUT_FILES))
        if names != expected:
            _wrong(
                "E-SCHEMA-001",
                "/files",
                f"exactly the K-1 product files {list(expected)}",
                list(names),
            )
        raw_files: dict[str, bytes] = {}
        for name in expected:
            raw = self.files[name]
            if not isinstance(raw, (bytes, bytearray)):
                _wrong("E-SCHEMA-001", f"/files/{name}", "UTF-8 bytes", type(raw).__name__)
            raw_files[name] = bytes(raw)
        digests = {name: _sha256_bytes(raw) for name, raw in raw_files.items()}

        lock = _read_canonical_json_bytes(raw_files["source_lock.json"], "/source_lock.json")
        if lock.get("schema") != SOURCE_LOCK_SCHEMA:
            _wrong("E-SCHEMA-001", "/source_lock.json/schema", SOURCE_LOCK_SCHEMA, lock.get("schema"))
        qc = _read_canonical_json_bytes(raw_files["qc_manifest.json"], "/qc_manifest.json")
        if qc.get("schema") != QC_MANIFEST_SCHEMA:
            _wrong("E-SCHEMA-001", "/qc_manifest.json/schema", QC_MANIFEST_SCHEMA, qc.get("schema"))
        records = lock.get("data_files")
        if not isinstance(records, list):
            _wrong("E-SCHEMA-001", "/source_lock.json/data_files", "a list of file records", records)
        record_by_name: dict[str, Mapping[str, Any]] = {}
        for record in records:
            if not isinstance(record, Mapping):
                _wrong("E-SCHEMA-001", "/source_lock.json/data_files", "file record objects", record)
            path = _text(record.get("path"), "/source_lock.json/data_files/path")
            if path not in DATASET_FILES:
                _wrong(
                    "E-SCHEMA-001",
                    "/source_lock.json/data_files/path",
                    f"one of the declared data products {list(DATASET_FILES)}",
                    path,
                )
            if Path(path).name != path:
                _wrong("E-SCHEMA-001", "/source_lock.json/data_files/path", "a flat file name", path)
            record_by_name[path] = record
        if tuple(sorted(record_by_name)) != tuple(sorted(DATASET_FILES)):
            _wrong(
                "E-SCHEMA-001",
                "/source_lock.json/data_files",
                f"one record per data product {list(DATASET_FILES)}",
                sorted(record_by_name),
            )
        for name in DATASET_FILES:
            record = record_by_name[name]
            if not _integer(record.get("bytes"), f"/source_lock.json/data_files/{name}/bytes"):
                _wrong("E-SCHEMA-001", f"/source_lock.json/data_files/{name}/bytes", "positive", 0)
            if record.get("bytes") != len(raw_files[name]):
                _wrong(
                    "E-REF-001",
                    f"/source_lock.json/data_files/{name}/bytes",
                    record.get("bytes"),
                    len(raw_files[name]),
                )
            if _sha256(record.get("sha256"), f"/source_lock.json/data_files/{name}/sha256") != digests[name]:
                _wrong(
                    "E-REF-001",
                    f"/source_lock.json/data_files/{name}/sha256",
                    "the recomputed product digest",
                    digests[name],
                    remedy="A tampered K-1 product cannot be consumed by the K-2 gate.",
                )
            expected_schema = OUTPUT_SCHEMAS[name]
            if record.get("schema") != expected_schema:
                _wrong(
                    "E-SCHEMA-001",
                    f"/source_lock.json/data_files/{name}/schema",
                    expected_schema,
                    record.get("schema"),
                )
            expected_role = OUTPUT_ROLES[name]
            if record.get("role") != expected_role:
                _wrong(
                    "E-SCHEMA-001",
                    f"/source_lock.json/data_files/{name}/role",
                    expected_role,
                    record.get("role"),
                )
        dataset_sha256 = _sha256_bytes(
            _canonical_json_bytes({name: digests[name] for name in sorted(DATASET_FILES)})
        )
        if lock.get("dataset_sha256") != dataset_sha256:
            _wrong(
                "E-REF-001",
                "/source_lock.json/dataset_sha256",
                dataset_sha256,
                lock.get("dataset_sha256"),
            )
        _validate_source_lock(lock)
        _validate_qc_manifest(qc)
        sample_rows = _parse_sample_rows(raw_files["sample_map.tsv"])
        panel_rows = _parse_panel_rows(raw_files["normalized_panel.tsv"])
        _validate_grid(lock, qc, sample_rows)
        _validate_panel_rows(panel_rows, sample_rows)
        _validate_qc_counts(qc, sample_rows, panel_rows)
        object.__setattr__(self, "files", MappingProxyType(dict(sorted(raw_files.items()))))
        object.__setattr__(self, "digests", MappingProxyType(dict(sorted(digests.items()))))
        object.__setattr__(self, "dataset_sha256", dataset_sha256)
        object.__setattr__(self, "source_lock_sha256", digests["source_lock.json"])
        object.__setattr__(self, "qc_manifest_sha256", digests["qc_manifest.json"])
        object.__setattr__(self, "sample_map_sha256", digests["sample_map.tsv"])
        object.__setattr__(self, "normalized_panel_sha256", digests["normalized_panel.tsv"])
        object.__setattr__(self, "source_lock", lock)
        object.__setattr__(self, "qc_manifest", qc)
        object.__setattr__(self, "sample_rows", sample_rows)
        object.__setattr__(self, "panel_rows", panel_rows)
        super().__post_init__()

    @classmethod
    def from_files(cls, files: Mapping[str, bytes]) -> "RelativeProducts":
        return cls(files=files)

    @classmethod
    def from_directory(cls, directory: str | Path) -> "RelativeProducts":
        base = Path(directory)
        if not base.is_dir():
            _wrong("E-REF-001", "/products", "an existing K-1 product directory", base.name)
        files: dict[str, bytes] = {}
        for name in OUTPUT_FILES:
            target = base / name
            if not target.is_file():
                _wrong("E-REF-001", f"/products/{name}", "a K-1 product file", "missing")
            files[name] = target.read_bytes()
        return cls(files=files)

    @property
    def real_data(self) -> bool:
        return bool(self.source_lock["real_data"])

    @property
    def sample_by_key(self) -> Mapping[str, Mapping[str, Any]]:
        return MappingProxyType({row["sample_key"]: row for row in self.sample_rows})

    @property
    def panel_site_keys(self) -> tuple[str, ...]:
        present = {row["site_key"] for row in self.panel_rows}
        ordered = tuple(member.site_key for member in PANEL_MEMBERS)
        if set(ordered) != present:  # pragma: no cover - validated in __post_init__
            _wrong("E-REF-001", "/panel", "the frozen K-1 panel", sorted(present))
        return ordered

    @property
    def panel_site_ids(self) -> tuple[str, ...]:
        return tuple(_k3_site_id(key) for key in self.panel_site_keys)

    @property
    def sample_keys(self) -> tuple[str, ...]:
        return tuple(sorted(row["sample_key"] for row in self.sample_rows))

    @property
    def products_digest(self) -> str:
        return stable_digest(
            {"dataset_sha256": self.dataset_sha256, "source_lock_sha256": self.source_lock_sha256}
        )

    def cell(self, site_key: str, sample_key: str) -> Mapping[str, Any]:
        for row in self.panel_rows:
            if row["site_key"] == site_key and row["sample_key"] == sample_key:
                return row
        raise KeyError((site_key, sample_key))


def _read_canonical_json_bytes(raw: bytes, label: str) -> Mapping[str, Any]:
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        _wrong("E-SCHEMA-001", label, "UTF-8 canonical JSON", type(exc).__name__)
    if not isinstance(payload, Mapping):
        _wrong("E-SCHEMA-001", label, "a JSON object", type(payload).__name__)
    if _canonical_json_bytes(payload) != raw:
        _wrong(
            "E-SERIAL-001",
            label,
            "the canonical deterministic JSON bytes",
            "non-canonical or tampered product",
        )
    return payload


def _validate_source_lock(lock: Mapping[str, Any]) -> None:
    required = (
        "schema",
        "lock_id",
        "evidence",
        "license",
        "study",
        "parser",
        "context",
        "panel",
        "preprocessing",
        "data_files",
        "dataset_sha256",
        "real_data",
        "contains_real_intensities",
        "network_used",
        "local_only",
    )
    missing = [name for name in required if name not in lock]
    if missing:
        _wrong("E-SCHEMA-001", "/source_lock.json", f"keys {list(required)}", f"missing {missing}")
    if lock.get("network_used") is not False:
        _wrong("E-SCHEMA-001", "/source_lock.json/network_used", False, lock.get("network_used"))
    if lock.get("local_only") is not True:
        _wrong("E-SCHEMA-001", "/source_lock.json/local_only", True, lock.get("local_only"))
    real = _boolean(lock.get("real_data"), "/source_lock.json/real_data")
    if lock.get("contains_real_intensities") is not real:
        _wrong(
            "E-SCHEMA-001",
            "/source_lock.json/contains_real_intensities",
            real,
            lock.get("contains_real_intensities"),
        )
    parser = _mapping(lock.get("parser"), "/source_lock.json/parser")
    if parser.get("network_used") is not False:
        _wrong("E-SCHEMA-001", "/source_lock.json/parser/network_used", False, parser.get("network_used"))
    evidence = _mapping(lock.get("evidence"), "/source_lock.json/evidence")
    kind = _enum(evidence.get("kind"), "/source_lock.json/evidence/kind", ("synthetic", "local_file"))
    if evidence.get("real_data") is not real:
        _wrong("E-SCHEMA-001", "/source_lock.json/evidence/real_data", real, evidence.get("real_data"))
    if real:
        if kind != "local_file":
            _wrong("E-SCHEMA-001", "/source_lock.json/evidence/kind", "local_file", kind)
        _sha256(evidence.get("sha256"), "/source_lock.json/evidence/sha256")
        if not _integer(evidence.get("bytes"), "/source_lock.json/evidence/bytes"):
            _wrong("E-SCHEMA-001", "/source_lock.json/evidence/bytes", "a positive byte count", 0)
    else:
        if kind != "synthetic":
            _wrong("E-SCHEMA-001", "/source_lock.json/evidence/kind", "synthetic", kind)
        for name in ("file_name", "path", "sha256", "bytes"):
            if evidence.get(name) is not None:
                _wrong(
                    "E-SCHEMA-001",
                    f"/source_lock.json/evidence/{name}",
                    "null for the synthetic fixture",
                    evidence.get(name),
                    remedy="A synthetic self-authored product carries no local path or real digest.",
                )
    license_record = _mapping(lock.get("license"), "/source_lock.json/license")
    _text(license_record.get("id"), "/source_lock.json/license/id")
    _text(license_record.get("uri"), "/source_lock.json/license/uri")
    if license_record.get("acknowledged") is not True:
        _wrong(
            "E-CLAIM-001",
            "/source_lock.json/license/acknowledged",
            "an explicit license acknowledgement",
            license_record.get("acknowledged"),
        )
    context = _mapping(lock.get("context"), "/source_lock.json/context")
    for name in ("cell_line", "stimulus", "enrichment_method", "enrichment_fraction"):
        _text(context.get(name), f"/source_lock.json/context/{name}")
    _number(context.get("dose_ng_per_ml"), "/source_lock.json/context/dose_ng_per_ml")
    if context.get("cross_study_stitching") is not False:
        _wrong(
            "E-SCHEMA-001",
            "/source_lock.json/context/cross_study_stitching",
            False,
            context.get("cross_study_stitching"),
        )
    study = _mapping(lock.get("study"), "/source_lock.json/study")
    _text(study.get("study_id"), "/source_lock.json/study/study_id")
    panel = _mapping(lock.get("panel"), "/source_lock.json/panel")
    if panel.get("schema") != PANEL_SCHEMA:
        _wrong("E-SCHEMA-001", "/source_lock.json/panel/schema", PANEL_SCHEMA, panel.get("schema"))
    _sha256(panel.get("sha256"), "/source_lock.json/panel/sha256")
    if tuple(panel.get("required_members", ())) != REQUIRED_PANEL_SITE_KEYS:
        _wrong(
            "E-REF-001",
            "/source_lock.json/panel/required_members",
            list(REQUIRED_PANEL_SITE_KEYS),
            panel.get("required_members"),
        )
    preprocessing = _mapping(lock.get("preprocessing"), "/source_lock.json/preprocessing")
    if preprocessing.get("normalization") != NORMALIZATION_PROTOCOL:
        _wrong(
            "E-REF-001",
            "/source_lock.json/preprocessing/normalization",
            "the frozen K-1 normalization protocol",
            preprocessing.get("normalization"),
        )
    if preprocessing.get("second_normalization_applied") is not SECOND_NORMALIZATION_APPLIED:
        _wrong(
            "E-CLAIM-001",
            "/source_lock.json/preprocessing/second_normalization_applied",
            SECOND_NORMALIZATION_APPLIED,
            preprocessing.get("second_normalization_applied"),
        )
    if preprocessing.get("protein_adjusted") is not PROTEIN_ADJUSTED:
        _wrong(
            "E-CLAIM-001",
            "/source_lock.json/preprocessing/protein_adjusted",
            PROTEIN_ADJUSTED,
            preprocessing.get("protein_adjusted"),
        )
    if preprocessing.get("claim_scope") != RELATIVE_CLAIM_SCOPE:
        _wrong(
            "E-SCHEMA-001",
            "/source_lock.json/preprocessing/claim_scope",
            RELATIVE_CLAIM_SCOPE,
            preprocessing.get("claim_scope"),
        )


def _validate_qc_manifest(qc: Mapping[str, Any]) -> None:
    if qc.get("claim_scope") != RELATIVE_CLAIM_SCOPE:
        _wrong("E-SCHEMA-001", "/qc_manifest.json/claim_scope", RELATIVE_CLAIM_SCOPE, qc.get("claim_scope"))
    if qc.get("protein_adjusted") is not False:
        _wrong("E-CLAIM-001", "/qc_manifest.json/protein_adjusted", False, qc.get("protein_adjusted"))
    parser = _mapping(qc.get("parser"), "/qc_manifest.json/parser")
    if parser.get("network_used") is not False:
        _wrong("E-SCHEMA-001", "/qc_manifest.json/parser/network_used", False, parser.get("network_used"))
    gauge = _mapping(qc.get("gauge"), "/qc_manifest.json/gauge")
    if gauge.get("gauge_id") != GAUGE_ID:
        _wrong("E-SCHEMA-001", "/qc_manifest.json/gauge/gauge_id", GAUGE_ID, gauge.get("gauge_id"))
    if gauge.get("physical_calibration") is not False:
        _wrong(
            "E-CLAIM-001",
            "/qc_manifest.json/gauge/physical_calibration",
            False,
            gauge.get("physical_calibration"),
        )
    baseline = _mapping(qc.get("baseline"), "/qc_manifest.json/baseline")
    if baseline.get("strategy") != "per_replicate_matched_untreated":
        _wrong(
            "E-SCHEMA-001",
            "/qc_manifest.json/baseline/strategy",
            "per_replicate_matched_untreated",
            baseline.get("strategy"),
        )
    if baseline.get("origin_time_min") != 0:
        _wrong("E-SCHEMA-001", "/qc_manifest.json/baseline/origin_time_min", 0, baseline.get("origin_time_min"))
    if baseline.get("origin_condition") != CONDITION_BY_TIME_MIN[0]:
        _wrong(
            "E-SCHEMA-001",
            "/qc_manifest.json/baseline/origin_condition",
            CONDITION_BY_TIME_MIN[0],
            baseline.get("origin_condition"),
        )
    if baseline.get("cross_study_stitching") is not False:
        _wrong(
            "E-SCHEMA-001",
            "/qc_manifest.json/baseline/cross_study_stitching",
            False,
            baseline.get("cross_study_stitching"),
        )
    matched_on = tuple(baseline.get("matched_on", ()))
    for name in ("study", "cell_line", "enrichment_method", "replicate"):
        if name not in matched_on:
            _wrong(
                "E-SCHEMA-001",
                "/qc_manifest.json/baseline/matched_on",
                f"the matching condition {name!r}",
                list(matched_on),
            )
    normalization = _mapping(qc.get("normalization"), "/qc_manifest.json/normalization")
    if normalization.get("protocol") != NORMALIZATION_PROTOCOL:
        _wrong(
            "E-REF-001",
            "/qc_manifest.json/normalization/protocol",
            "the frozen K-1 normalization protocol",
            normalization.get("protocol"),
        )
    if normalization.get("second_global_median_correction_applied") is not False:
        _wrong(
            "E-CLAIM-001",
            "/qc_manifest.json/normalization/second_global_median_correction_applied",
            False,
            normalization.get("second_global_median_correction_applied"),
        )
    samples = _mapping(qc.get("samples"), "/qc_manifest.json/samples")
    grid = _mapping(samples.get("grid"), "/qc_manifest.json/samples/grid")
    if tuple(grid.get("time_points_min", ())) != TIME_POINTS_MIN:
        _wrong(
            "E-SCHEMA-001",
            "/qc_manifest.json/samples/grid/time_points_min",
            list(TIME_POINTS_MIN),
            grid.get("time_points_min"),
        )
    if tuple(grid.get("replicates", ())) != REPLICATES:
        _wrong(
            "E-SCHEMA-001",
            "/qc_manifest.json/samples/grid/replicates",
            list(REPLICATES),
            grid.get("replicates"),
        )
    linear = _mapping(qc.get("linear_range_qc"), "/qc_manifest.json/linear_range_qc")
    if linear.get("status") != LINEAR_RANGE_QC_STATUS:
        _wrong(
            "E-SCHEMA-001",
            "/qc_manifest.json/linear_range_qc/status",
            LINEAR_RANGE_QC_STATUS,
            linear.get("status"),
        )
    if linear.get("per_input_series_available") is not False:
        _wrong(
            "E-SCHEMA-001",
            "/qc_manifest.json/linear_range_qc/per_input_series_available",
            False,
            linear.get("per_input_series_available"),
        )
    claims = _mapping(qc.get("claims"), "/qc_manifest.json/claims")
    if claims.get("claim_scope") != RELATIVE_CLAIM_SCOPE:
        _wrong("E-SCHEMA-001", "/qc_manifest.json/claims/claim_scope", RELATIVE_CLAIM_SCOPE, claims.get("claim_scope"))
    for name in ("absolute_concentration", "occupancy_or_stoichiometry", "protein_adjusted",
                 "gauge_is_physical_calibration", "network_used"):
        if claims.get(name) is not False:
            _wrong("E-CLAIM-001", f"/qc_manifest.json/claims/{name}", False, claims.get(name))


def _parse_sample_rows(raw: bytes) -> tuple[Mapping[str, Any], ...]:
    rows = _read_tsv_bytes(raw, SAMPLE_MAP_COLUMNS, "/products/sample_map.tsv")
    parsed: list[Mapping[str, Any]] = []
    for table_row in rows:
        path = "/products/sample_map.tsv"
        sample_key = _text(table_row["sample_key"], f"{path}/sample_key")
        condition = _text(table_row["condition"], f"{path}/condition")
        time_min = _optional_int(table_row["time_min"], f"{path}/time_min")
        replicate = _text(table_row["replicate"], f"{path}/replicate")
        replicate_index = _optional_int(table_row["replicate_index"], f"{path}/replicate_index")
        match = _REPLICATE_LABEL.fullmatch(replicate)
        if match is None:
            _wrong("E-MAP-001", f"{path}/replicate", "rep1..rep6", replicate)
        if time_min is None or replicate_index is None:
            _wrong("E-MAP-001", path, "a complete grid row", [time_min, replicate_index])
        if replicate_index != int(match.group(1)):
            _wrong("E-MAP-001", f"{path}/replicate_index", int(match.group(1)), replicate_index)
        if time_min not in TIME_POINTS_MIN:
            _wrong("E-SCHEMA-001", f"{path}/time_min", f"one of {list(TIME_POINTS_MIN)}", time_min)
        if condition != CONDITION_BY_TIME_MIN[time_min]:
            _wrong(
                "E-SCHEMA-001",
                f"{path}/condition",
                CONDITION_BY_TIME_MIN[time_min],
                condition,
            )
        baseline_key = _text(table_row["baseline_sample_key"], f"{path}/baseline_sample_key")
        if time_min == 0:
            if baseline_key != sample_key:
                _wrong("E-MAP-001", f"{path}/baseline_sample_key", sample_key, baseline_key)
        else:
            expected_baseline = f"k1.t00.r{replicate_index}"
            if baseline_key != expected_baseline:
                _wrong(
                    "E-MAP-001",
                    f"{path}/baseline_sample_key",
                    expected_baseline,
                    baseline_key,
                )
        parsed.append(
            FrozenMap(
                {
                    "sample_key": sample_key,
                    "condition": condition,
                    "time_min": time_min,
                    "replicate": replicate,
                    "replicate_index": replicate_index,
                    "baseline_sample_key": baseline_key,
                    "study": _text(table_row["study"], f"{path}/study"),
                    "cell_line": _text(table_row["cell_line"], f"{path}/cell_line"),
                    "enrichment_method": _text(table_row["enrichment_method"], f"{path}/enrichment_method"),
                    "enrichment_fraction": _text(table_row["enrichment_fraction"], f"{path}/enrichment_fraction"),
                    "stimulus": _text(table_row["stimulus"], f"{path}/stimulus"),
                    "dose_ng_per_ml": _number(
                        float(table_row["dose_ng_per_ml"]), f"{path}/dose_ng_per_ml"
                    ),
                    "sample_name": _text(table_row["sample_name"], f"{path}/sample_name"),
                    "run_id": _text(table_row["run_id"], f"{path}/run_id"),
                    "search_set_id": _text(table_row["search_set_id"], f"{path}/search_set_id"),
                    "xlsx_tab": _text(table_row["xlsx_tab"], f"{path}/xlsx_tab"),
                    "source_row": _optional_int(table_row["source_row"], f"{path}/source_row"),
                }
            )
        )
    return tuple(parsed)


def _parse_panel_rows(raw: bytes) -> tuple[Mapping[str, Any], ...]:
    rows = _read_tsv_bytes(raw, NORMALIZED_PANEL_COLUMNS, "/products/normalized_panel.tsv")
    parsed: list[Mapping[str, Any]] = []
    for table_row in rows:
        path = "/products/normalized_panel.tsv"
        parsed.append(
            FrozenMap(
                {
                    "panel_id": _text(table_row["panel_id"], f"{path}/panel_id"),
                    "panel_role": _text(table_row["panel_role"], f"{path}/panel_role"),
                    "gene": _text(table_row["gene"], f"{path}/gene"),
                    "accession": _text(table_row["accession"], f"{path}/accession"),
                    "site_key": _text(table_row["site_key"], f"{path}/site_key"),
                    "residue": _text(table_row["residue"], f"{path}/residue"),
                    "position": _optional_int(table_row["position"], f"{path}/position"),
                    "sample_key": _text(table_row["sample_key"], f"{path}/sample_key"),
                    "condition": _text(table_row["condition"], f"{path}/condition"),
                    "time_min": _optional_int(table_row["time_min"], f"{path}/time_min"),
                    "replicate": _text(table_row["replicate"], f"{path}/replicate"),
                    "baseline_sample_key": _text(
                        table_row["baseline_sample_key"], f"{path}/baseline_sample_key"
                    ),
                    "status": _text(table_row["status"], f"{path}/status"),
                    "missing_reason": _optional_text(table_row["missing_reason"], f"{path}/missing_reason"),
                    "relative_status": _text(table_row["relative_status"], f"{path}/relative_status"),
                    "relative_missing_reason": _optional_text(
                        table_row["relative_missing_reason"], f"{path}/relative_missing_reason"
                    ),
                    "source_rows": table_row["source_rows"],
                    "log2_intensity": _optional_float(table_row["log2_intensity"], f"{path}/log2_intensity"),
                    "baseline_log2": _optional_float(table_row["baseline_log2"], f"{path}/baseline_log2"),
                    "relative_log2": _optional_float(table_row["relative_log2"], f"{path}/relative_log2"),
                    "n_peptide_rows": _optional_int(
                        table_row["n_peptide_rows"], f"{path}/n_peptide_rows"
                    ),
                    "n_positive_peptides": _optional_int(
                        table_row["n_positive_peptides"], f"{path}/n_positive_peptides"
                    ),
                    "n_distinct_intensities": _optional_int(
                        table_row["n_distinct_intensities"], f"{path}/n_distinct_intensities"
                    ),
                    "protein_adjusted": _bool_token(table_row["protein_adjusted"], f"{path}/protein_adjusted"),
                    "gauge_id": _text(table_row["gauge_id"], f"{path}/gauge_id"),
                    "enrichment_method": _text(table_row["enrichment_method"], f"{path}/enrichment_method"),
                    "relative_unit": _text(table_row["relative_unit"], f"{path}/relative_unit"),
                }
            )
        )
    return tuple(parsed)


def _validate_grid(
    lock: Mapping[str, Any],
    qc: Mapping[str, Any],
    sample_rows: Sequence[Mapping[str, Any]],
) -> None:
    if len(sample_rows) != len(TIME_POINTS_MIN) * len(REPLICATES):
        _wrong(
            "E-OBS-001",
            "/products/sample_map.tsv",
            f"{len(TIME_POINTS_MIN) * len(REPLICATES)} grid samples",
            len(sample_rows),
        )
    keys = [row["sample_key"] for row in sample_rows]
    if len(set(keys)) != len(keys):
        _wrong("E-OBS-001", "/products/sample_map.tsv", "unique sample keys", len(keys) - len(set(keys)))
    cells = {(row["time_min"], row["replicate"]) for row in sample_rows}
    expected_cells = {(time, replicate) for time in TIME_POINTS_MIN for replicate in REPLICATES}
    if cells != expected_cells:
        _wrong(
            "E-OBS-001",
            "/products/sample_map.tsv",
            "exactly one sample per (time, replicate) cell",
            sorted(expected_cells - cells),
        )
    names = [row["sample_name"] for row in sample_rows]
    if len(set(names)) != len(names):
        _wrong("E-OBS-001", "/products/sample_map.tsv", "unique raw sample names", len(names))
    context = lock["context"]
    uniformity = {
        (
            row["study"],
            row["cell_line"],
            row["enrichment_method"],
            row["enrichment_fraction"],
            row["stimulus"],
            round(row["dose_ng_per_ml"], 6),
        )
        for row in sample_rows
    }
    if len(uniformity) != 1:
        _wrong(
            "E-CONTEXT-001",
            "/products/sample_map.tsv",
            "one study/cell-line/enrichment/stimulus context",
            sorted(uniformity),
        )
    (study, cell_line, method, fraction, stimulus, dose) = next(iter(uniformity))
    if study != lock["study"]["study_id"]:
        _wrong("E-CONTEXT-001", "/products/sample_map.tsv/study", lock["study"]["study_id"], study)
    for actual, expected, name in (
        (cell_line, context["cell_line"], "cell_line"),
        (method, context["enrichment_method"], "enrichment_method"),
        (fraction, context["enrichment_fraction"], "enrichment_fraction"),
        (stimulus, context["stimulus"], "stimulus"),
    ):
        if actual != expected:
            _wrong("E-CONTEXT-001", f"/products/sample_map.tsv/{name}", expected, actual)
    if not _close(dose, float(context["dose_ng_per_ml"])):
        _wrong(
            "E-CONTEXT-001",
            "/products/sample_map.tsv/dose_ng_per_ml",
            context["dose_ng_per_ml"],
            dose,
        )
    if qc["samples"]["count"] != len(sample_rows):
        _wrong("E-OBS-001", "/qc_manifest.json/samples/count", len(sample_rows), qc["samples"]["count"])


def _validate_panel_rows(
    panel_rows: Sequence[Mapping[str, Any]],
    sample_rows: Sequence[Mapping[str, Any]],
) -> None:
    samples = {row["sample_key"]: row for row in sample_rows}
    members = {member.site_key: member for member in PANEL_MEMBERS}
    expected = {(site, key) for site in members for key in samples}
    seen: set[tuple[str, str]] = set()
    for row in panel_rows:
        key = (row["site_key"], row["sample_key"])
        if key in seen:
            _wrong("E-OBS-001", "/products/normalized_panel.tsv", "one row per (site, sample)", key)
        seen.add(key)
        member = members.get(row["site_key"])
        if member is None:
            _wrong(
                "E-OBS-001",
                "/products/normalized_panel.tsv/site_key",
                "a frozen K-1 panel site",
                row["site_key"],
            )
        if row["panel_role"] != member.role:
            _wrong("E-OBS-001", "/products/normalized_panel.tsv/panel_role", member.role, row["panel_role"])
        sample = samples.get(row["sample_key"])
        if sample is None:
            _wrong("E-MAP-001", "/products/normalized_panel.tsv/sample_key", "a declared sample", row["sample_key"])
        for name in ("condition", "time_min", "replicate", "baseline_sample_key", "enrichment_method"):
            if row[name] != sample[name]:
                _wrong(
                    "E-MAP-001",
                    f"/products/normalized_panel.tsv/{name}",
                    sample[name],
                    row[name],
                )
        status = row["status"]
        if status not in STATUS_VALUES:
            _wrong("E-SCHEMA-001", "/products/normalized_panel.tsv/status", sorted(STATUS_VALUES), status)
        relative_status = row["relative_status"]
        allowed_relative = set(RELATIVE_STATUS_VALUES) | set(STATUS_VALUES)
        if relative_status not in allowed_relative:
            _wrong(
                "E-SCHEMA-001",
                "/products/normalized_panel.tsv/relative_status",
                sorted(allowed_relative),
                relative_status,
            )
        if row["protein_adjusted"] is not False:
            _wrong("E-CLAIM-001", "/products/normalized_panel.tsv/protein_adjusted", False, row["protein_adjusted"])
        if row["gauge_id"] != GAUGE_ID:
            _wrong("E-SCHEMA-001", "/products/normalized_panel.tsv/gauge_id", GAUGE_ID, row["gauge_id"])
        if row["relative_unit"] != GAUGE_UNIT:
            _wrong("E-SCHEMA-001", "/products/normalized_panel.tsv/relative_unit", GAUGE_UNIT, row["relative_unit"])
        relative = row["relative_log2"]
        if status == STATUS_OBSERVED:
            if row["log2_intensity"] is None:
                _wrong("E-OBS-001", "/products/normalized_panel.tsv/log2_intensity", "a finite value", None)
        else:
            if row["missing_reason"] is None and row["status"] == STATUS_MISSING_UNKNOWN:
                _wrong("E-OBS-001", "/products/normalized_panel.tsv/missing_reason", "a reason", None)
        if relative_status == RELATIVE_OBSERVED:
            if status != STATUS_OBSERVED or relative is None:
                _wrong("E-OBS-001", "/products/normalized_panel.tsv/relative_log2", "a relative value", None)
            if row["log2_intensity"] is None or row["baseline_log2"] is None:
                _wrong("E-OBS-001", "/products/normalized_panel.tsv/baseline_log2", "a baseline value", None)
            if not _close(
                relative,
                float(row["log2_intensity"]) - float(row["baseline_log2"]),
                tolerance=2e-6,
            ):
                _wrong(
                    "E-SERIAL-001",
                    "/products/normalized_panel.tsv/relative_log2",
                    "log2_intensity - baseline_log2",
                    relative,
                )
        else:
            if relative is not None:
                _wrong(
                    "E-CLAIM-001",
                    "/products/normalized_panel.tsv/relative_log2",
                    "no relative value for a non-observed status",
                    relative,
                )
        if relative_status == RELATIVE_BASELINE_MISSING and row["baseline_log2"] is not None:
            _wrong(
                "E-OBS-001",
                "/products/normalized_panel.tsv/baseline_log2",
                "no baseline value when the matched baseline is missing",
                row["baseline_log2"],
            )
        if relative_status == RELATIVE_CENSORED_NOT_IMPUTED and status not in (
            "left_censored",
            "right_censored",
        ):
            _wrong(
                "E-OBS-001",
                "/products/normalized_panel.tsv/relative_status",
                "a censored status",
                status,
            )
    if seen != expected:
        _wrong(
            "E-OBS-001",
            "/products/normalized_panel.tsv",
            "one row per frozen panel site x sample",
            sorted(expected - seen),
        )


def _validate_qc_counts(
    qc: Mapping[str, Any],
    sample_rows: Sequence[Mapping[str, Any]],
    panel_rows: Sequence[Mapping[str, Any]],
) -> None:
    counts = _mapping(qc.get("counts"), "/qc_manifest.json/counts")
    if counts.get("samples") != len(sample_rows):
        _wrong("E-SERIAL-001", "/qc_manifest.json/counts/samples", len(sample_rows), counts.get("samples"))
    if counts.get("panel_cells") != len(panel_rows):
        _wrong("E-SERIAL-001", "/qc_manifest.json/counts/panel_cells", len(panel_rows), counts.get("panel_cells"))
    observed = sum(1 for row in panel_rows if row["relative_status"] == RELATIVE_OBSERVED)
    if counts.get("panel_relative_observed") != observed:
        _wrong(
            "E-SERIAL-001",
            "/qc_manifest.json/counts/panel_relative_observed",
            observed,
            counts.get("panel_relative_observed"),
        )
    baseline_missing = sum(
        1 for row in panel_rows if row["relative_status"] == RELATIVE_BASELINE_MISSING
    )
    if counts.get("panel_baseline_missing") != baseline_missing:
        _wrong(
            "E-SERIAL-001",
            "/qc_manifest.json/counts/panel_baseline_missing",
            baseline_missing,
            counts.get("panel_baseline_missing"),
        )
    panel = _mapping(qc.get("panel"), "/qc_manifest.json/panel")
    if panel.get("members") != len(PANEL_MEMBERS):
        _wrong("E-SERIAL-001", "/qc_manifest.json/panel/members", len(PANEL_MEMBERS), panel.get("members"))
    if not panel.get("required_completeness"):
        _wrong(
            "E-REF-001",
            "/qc_manifest.json/panel/required_completeness",
            "every required panel site observed at least once",
            panel.get("required_completeness"),
        )


# ---------------------------------------------------------------------------
# Reviewed relative evidence (the four CALIBRATION inputs)


_MATCHED_UNTEREATED_KEYS = frozenset(
    {"baseline_group_ids", "control_raw_keys", "matched_conditions", "per_site", "summary"}
)
_PER_SITE_KEYS = frozenset({"available_controls", "unmatched_treated"})
_MATCHED_SUMMARY_KEYS = frozenset({"matched_cells", "unmatched_cells", "required_sites_complete"})
_NORMALIZATION_KEYS = frozenset(
    {
        "transform_version",
        "order",
        "intensity_column",
        "intensity_unit",
        "total_protein_strategy",
        "fold_fit_strategy",
        "mapping_file_sha256",
        "replay_output_sha256",
        "second_normalization_applied",
    }
)
_LINEAR_KEYS = frozenset(
    {"threshold_version", "sites", "in_range_mask_sha256", "out_of_range_ledger"}
)
_LINEAR_SITE_KEYS = frozenset(
    {"site_key", "source_kind", "proxy_ref", "input_range", "levels"}
)
_LINEAR_LEVEL_KEYS = frozenset({"log2_relative_input", "readings"})
_LEDGER_KEYS = frozenset({"site_key", "sample_key", "disposition"})
_REPLICATE_KEYS = frozenset(
    {
        "sample_to_culture",
        "sample_to_batch",
        "technical_groups",
        "declared_technical_replicates",
        "raw_grid",
        "splits",
        "cross_fold_dependencies",
    }
)
_RAW_GRID_KEYS = frozenset({"time_points_min", "replicates", "samples"})
_DEPENDENCY_KEYS = frozenset({"block_id", "kind", "spans", "samples", "basis"})


def _validate_matched_untreated(value: Any, path: str) -> Mapping[str, Any]:
    section = _mapping(value, path, _MATCHED_UNTEREATED_KEYS)
    groups = _text_tuple(section["baseline_group_ids"], f"{path}/baseline_group_ids")
    controls = _text_tuple(section["control_raw_keys"], f"{path}/control_raw_keys")
    conditions = _text_tuple(section["matched_conditions"], f"{path}/matched_conditions")
    per_site = _mapping(section["per_site"], f"{path}/per_site")
    resolved_sites: dict[str, Any] = {}
    for site_key, entry in sorted(per_site.items()):
        site = _text(site_key, f"{path}/per_site/site_key")
        record = _mapping(entry, f"{path}/per_site/{site}", _PER_SITE_KEYS)
        available = _integer(record["available_controls"], f"{path}/per_site/{site}/available_controls")
        unmatched = _text_tuple(
            record["unmatched_treated"], f"{path}/per_site/{site}/unmatched_treated", nonempty=False
        )
        resolved_sites[site] = {"available_controls": available, "unmatched_treated": list(unmatched)}
    summary = _mapping(section["summary"], f"{path}/summary", _MATCHED_SUMMARY_KEYS)
    return FrozenMap(
        {
            "baseline_group_ids": list(groups),
            "control_raw_keys": list(controls),
            "matched_conditions": list(conditions),
            "per_site": resolved_sites,
            "summary": {
                "matched_cells": _integer(summary["matched_cells"], f"{path}/summary/matched_cells"),
                "unmatched_cells": _integer(summary["unmatched_cells"], f"{path}/summary/unmatched_cells"),
                "required_sites_complete": _boolean(
                    summary["required_sites_complete"], f"{path}/summary/required_sites_complete"
                ),
            },
        }
    )


def _validate_normalization(value: Any, path: str) -> Mapping[str, Any]:
    section = _mapping(value, path, _NORMALIZATION_KEYS)
    order = _text_tuple(section["order"], f"{path}/order")
    return FrozenMap(
        {
            "transform_version": _text(section["transform_version"], f"{path}/transform_version"),
            "order": list(order),
            "intensity_column": _text(section["intensity_column"], f"{path}/intensity_column"),
            "intensity_unit": _text(section["intensity_unit"], f"{path}/intensity_unit"),
            "total_protein_strategy": _text(
                section["total_protein_strategy"], f"{path}/total_protein_strategy"
            ),
            "fold_fit_strategy": _text(section["fold_fit_strategy"], f"{path}/fold_fit_strategy"),
            "mapping_file_sha256": _sha256(section["mapping_file_sha256"], f"{path}/mapping_file_sha256"),
            "replay_output_sha256": _sha256(
                section["replay_output_sha256"], f"{path}/replay_output_sha256"
            ),
            "second_normalization_applied": _boolean(
                section["second_normalization_applied"], f"{path}/second_normalization_applied"
            ),
        }
    )


def _validate_linear_range(value: Any, path: str) -> Mapping[str, Any]:
    section = _mapping(value, path, _LINEAR_KEYS)
    sites = _sequence(section["sites"], f"{path}/sites")
    resolved: list[Mapping[str, Any]] = []
    seen: set[str] = set()
    for index, entry in enumerate(sites):
        site_path = f"{path}/sites/{index}"
        record = _mapping(entry, site_path, _LINEAR_SITE_KEYS)
        site_key = _text(record["site_key"], f"{site_path}/site_key")
        if site_key in seen:
            _wrong("E-SCHEMA-001", f"{site_path}/site_key", "unique panel sites", site_key)
        seen.add(site_key)
        range_values = _sequence(record["input_range"], f"{site_path}/input_range")
        if len(range_values) != 2:
            _wrong("E-SCHEMA-001", f"{site_path}/input_range", "two endpoints", list(range_values))
        input_range = [
            _number(range_values[0], f"{site_path}/input_range/0"),
            _number(range_values[1], f"{site_path}/input_range/1"),
        ]
        if input_range[0] >= input_range[1]:
            _wrong("E-SCHEMA-001", f"{site_path}/input_range", "a strictly increasing range", input_range)
        levels: list[Mapping[str, Any]] = []
        for level_index, level in enumerate(_sequence(record["levels"], f"{site_path}/levels")):
            level_path = f"{site_path}/levels/{level_index}"
            level_record = _mapping(level, level_path, _LINEAR_LEVEL_KEYS)
            readings = tuple(
                _number(item, f"{level_path}/readings")
                for item in _sequence(level_record["readings"], f"{level_path}/readings")
            )
            levels.append(
                {
                    "log2_relative_input": _number(
                        level_record["log2_relative_input"], f"{level_path}/log2_relative_input"
                    ),
                    "readings": list(readings),
                }
            )
        resolved.append(
            {
                "site_key": site_key,
                "source_kind": _text(record["source_kind"], f"{site_path}/source_kind"),
                "proxy_ref": _text(record["proxy_ref"], f"{site_path}/proxy_ref", nonempty=False),
                "input_range": input_range,
                "levels": levels,
            }
        )
    ledger: list[Mapping[str, Any]] = []
    for index, entry in enumerate(_sequence(section["out_of_range_ledger"], f"{path}/out_of_range_ledger")):
        entry_path = f"{path}/out_of_range_ledger/{index}"
        record = _mapping(entry, entry_path, _LEDGER_KEYS)
        ledger.append(
            {
                "site_key": _text(record["site_key"], f"{entry_path}/site_key"),
                "sample_key": _text(record["sample_key"], f"{entry_path}/sample_key"),
                "disposition": _text(record["disposition"], f"{entry_path}/disposition"),
            }
        )
    return FrozenMap(
        {
            "threshold_version": _text(section["threshold_version"], f"{path}/threshold_version"),
            "sites": resolved,
            "in_range_mask_sha256": _sha256(section["in_range_mask_sha256"], f"{path}/in_range_mask_sha256"),
            "out_of_range_ledger": ledger,
        }
    )


def _validate_replicate_structure(value: Any, path: str) -> Mapping[str, Any]:
    section = _mapping(value, path, _REPLICATE_KEYS)
    sample_to_culture = _mapping(section["sample_to_culture"], f"{path}/sample_to_culture")
    sample_to_batch = _mapping(section["sample_to_batch"], f"{path}/sample_to_batch")
    cultures = {
        _text(key, f"{path}/sample_to_culture/sample_key"): _text(
            item, f"{path}/sample_to_culture/{key}"
        )
        for key, item in sample_to_culture.items()
    }
    batches = {
        _text(key, f"{path}/sample_to_batch/sample_key"): _text(
            item, f"{path}/sample_to_batch/{key}"
        )
        for key, item in sample_to_batch.items()
    }
    technical = _mapping(section["technical_groups"], f"{path}/technical_groups")
    technical_groups: dict[str, list[str]] = {}
    for group_id, members in technical.items():
        name = _text(group_id, f"{path}/technical_groups/group_id")
        technical_groups[name] = list(_text_tuple(members, f"{path}/technical_groups/{name}", nonempty=False))
    raw_grid = _mapping(section["raw_grid"], f"{path}/raw_grid", _RAW_GRID_KEYS)
    grid = {
        "time_points_min": [
            _integer(item, f"{path}/raw_grid/time_points_min")
            for item in _sequence(raw_grid["time_points_min"], f"{path}/raw_grid/time_points_min")
        ],
        "replicates": list(
            _text_tuple(raw_grid["replicates"], f"{path}/raw_grid/replicates")
        ),
        "samples": _integer(raw_grid["samples"], f"{path}/raw_grid/samples"),
    }
    splits = _mapping(section["splits"], f"{path}/splits")
    split_plan: dict[str, list[str]] = {}
    for split_name, members in splits.items():
        name = _enum(split_name, f"{path}/splits/split", SPLITS)
        split_plan[name] = list(_text_tuple(members, f"{path}/splits/{name}", nonempty=False))
    if set(split_plan) != set(SPLITS):
        _wrong("E-SCHEMA-001", f"{path}/splits", f"the declared splits {list(SPLITS)}", sorted(split_plan))
    dependencies: list[Mapping[str, Any]] = []
    for index, entry in enumerate(
        _sequence(section["cross_fold_dependencies"], f"{path}/cross_fold_dependencies")
    ):
        entry_path = f"{path}/cross_fold_dependencies/{index}"
        record = _mapping(entry, entry_path, _DEPENDENCY_KEYS)
        dependencies.append(
            {
                "block_id": _text(record["block_id"], f"{entry_path}/block_id"),
                "kind": _text(record["kind"], f"{entry_path}/kind"),
                "spans": list(_text_tuple(record["spans"], f"{entry_path}/spans")),
                "samples": list(_text_tuple(record["samples"], f"{entry_path}/samples")),
                "basis": _text(record["basis"], f"{entry_path}/basis"),
            }
        )
    return FrozenMap(
        {
            "sample_to_culture": cultures,
            "sample_to_batch": batches,
            "technical_groups": technical_groups,
            "declared_technical_replicates": _integer(
                section["declared_technical_replicates"], f"{path}/declared_technical_replicates"
            ),
            "raw_grid": grid,
            "splits": split_plan,
            "cross_fold_dependencies": dependencies,
        }
    )


_EVIDENCE_SECTION_VALIDATORS: Mapping[str, Any] = MappingProxyType(
    {
        "matched_untreated": _validate_matched_untreated,
        "normalization_protocol": _validate_normalization,
        "linear_range_qc": _validate_linear_range,
        "replicate_structure": _validate_replicate_structure,
    }
)

_EVIDENCE_KEYS = frozenset(
    {
        "schema",
        "evidence_id",
        "provenance",
        "reviewer",
        "reviewed_at",
        "matched_untreated",
        "normalization_protocol",
        "linear_range_qc",
        "replicate_structure",
        "evidence_digest",
    }
)


@dataclass(frozen=True)
class RelativeEvidence(FrozenSpec):
    """Reviewed evidence for the four ``CALIBRATION=RELATIVE_ONLY`` sub-checks.

    A missing section is a declared absence (``NOT_TESTABLE``, hence ``NO_GO``),
    never a silently skipped gate.  Every present section is strictly schema
    checked here and semantically cross-checked against the K-1 products by the
    gate.  ``evidence_digest`` is recomputed from the content.
    """

    schema: str
    evidence_id: str
    provenance: str
    reviewer: str
    reviewed_at: str
    matched_untreated: Mapping[str, Any] | None = None
    normalization_protocol: Mapping[str, Any] | None = None
    linear_range_qc: Mapping[str, Any] | None = None
    replicate_structure: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.schema != RELATIVE_EVIDENCE_SCHEMA:
            _wrong("E-SCHEMA-001", "/schema", RELATIVE_EVIDENCE_SCHEMA, self.schema)
        object.__setattr__(self, "evidence_id", _text(self.evidence_id, "/evidence_id"))
        object.__setattr__(self, "provenance", _enum(self.provenance, "/provenance", EVIDENCE_PROVENANCE))
        object.__setattr__(self, "reviewer", _text(self.reviewer, "/reviewer"))
        _parse_instant(self.reviewed_at, "/reviewed_at")
        for name, validator in _EVIDENCE_SECTION_VALIDATORS.items():
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, validator(value, f"/{name}"))
        super().__post_init__()

    def _content_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "evidence_id": self.evidence_id,
            "provenance": self.provenance,
            "reviewer": self.reviewer,
            "reviewed_at": self.reviewed_at,
            "matched_untreated": None
            if self.matched_untreated is None
            else _plain(self.matched_untreated),
            "normalization_protocol": None
            if self.normalization_protocol is None
            else _plain(self.normalization_protocol),
            "linear_range_qc": None if self.linear_range_qc is None else _plain(self.linear_range_qc),
            "replicate_structure": None
            if self.replicate_structure is None
            else _plain(self.replicate_structure),
        }

    @property
    def digest(self) -> str:
        return stable_digest(self._content_dict())

    def section(self, name: str) -> Mapping[str, Any] | None:
        if name not in _EVIDENCE_SECTION_VALIDATORS:
            raise KeyError(name)
        return getattr(self, name)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any], *, verify_digest: bool = False) -> "RelativeEvidence":
        data = _mapping(payload, "/evidence", _EVIDENCE_KEYS)
        claimed = data.get("evidence_digest")
        obj = cls(
            schema=data["schema"],
            evidence_id=data["evidence_id"],
            provenance=data["provenance"],
            reviewer=data["reviewer"],
            reviewed_at=data["reviewed_at"],
            matched_untreated=data["matched_untreated"],
            normalization_protocol=data["normalization_protocol"],
            linear_range_qc=data["linear_range_qc"],
            replicate_structure=data["replicate_structure"],
        )
        if claimed is not None:
            _sha256(claimed, "/evidence_digest")
        if verify_digest and claimed != obj.digest:
            _wrong(
                "E-SERIAL-001",
                "/evidence_digest",
                f"the recomputed evidence digest {obj.digest}",
                claimed,
                remedy="A tampered evidence artifact is rejected, never partially trusted.",
            )
        return obj

    def to_dict(self) -> dict[str, Any]:
        return {**self._content_dict(), "evidence_digest": self.digest}


def evidence_binding_digest(products: RelativeProducts, evidence: RelativeEvidence) -> str:
    """Return the evidence-set digest bound by the controlled start receipt."""

    return stable_digest(
        {
            "dataset_sha256": products.dataset_sha256,
            "source_lock_sha256": products.source_lock_sha256,
            "sample_map_sha256": products.digests["sample_map.tsv"],
            "normalized_panel_sha256": products.digests["normalized_panel.tsv"],
            "evidence_digest": evidence.digest,
        }
    )


# ---------------------------------------------------------------------------
# Reviewed relative request


_REQUEST_KEYS = frozenset(
    {
        "schema",
        "request_id",
        "question",
        "claim_scope",
        "dataset_id",
        "study_context",
        "license",
        "data_binding",
        "time_window",
        "interventions",
        "panel_site_keys",
        "candidate_ids",
        "reviewer",
        "reviewed_at",
        "approver",
        "approved_at",
        "request_digest",
        "approval_digest",
    }
)
_STUDY_CONTEXT_KEYS = frozenset(
    {"study_id", "cell_line", "enrichment_method", "stimulus", "dose_ng_per_ml"}
)
_REQUEST_LICENSE_KEYS = frozenset(
    {"license_id", "license_uri", "redistribution", "terms_status"}
)
_DATA_BINDING_KEYS = frozenset(
    {"dataset_sha256", "source_lock_sha256", "sample_map_sha256", "normalized_panel_sha256", "panel_sha256"}
)
_TIME_WINDOW_KEYS = frozenset({"start", "end", "unit", "origin", "min_time_points"})
_INTERVENTION_REQUEST_KEYS = frozenset(
    {"intervention_id", "kind", "target", "dose_value", "dose_unit", "role"}
)


@dataclass(frozen=True)
class ReviewedRequest(FrozenSpec):
    """One reviewed Stage K relative request.

    The request is permanently ``claim_scope=RELATIVE_ONLY``: a request that
    asks for an absolute branch is rejected here so no fabricated absolute
    ``GO`` can be built.  The approval digest binds the exact request content,
    and the data binding pins the K-1 product digests so a stale or foreign
    request cannot be replayed.
    """

    schema: str
    request_id: str
    question: str
    claim_scope: str
    dataset_id: str
    study_context: Mapping[str, Any]
    license: Mapping[str, Any]
    data_binding: Mapping[str, str]
    time_window: Mapping[str, Any]
    interventions: tuple[Mapping[str, Any], ...]
    panel_site_keys: tuple[str, ...]
    candidate_ids: tuple[str, ...]
    reviewer: str
    reviewed_at: str
    approver: str
    approved_at: str

    def __post_init__(self) -> None:
        if self.schema != RELATIVE_REQUEST_SCHEMA:
            _wrong("E-SCHEMA-001", "/schema", RELATIVE_REQUEST_SCHEMA, self.schema)
        object.__setattr__(self, "request_id", _text(self.request_id, "/request_id"))
        object.__setattr__(self, "question", _text(self.question, "/question"))
        if self.claim_scope != CLAIM_SCOPE:
            _fail(
                "E-CLAIM-001",
                "/claim_scope",
                f"claim_scope={CLAIM_SCOPE!r} for a Stage K relative request",
                self.claim_scope,
                remedy="Absolute/quantitative requests have no Stage K branch and are refused, not downgraded.",
            )
        object.__setattr__(self, "dataset_id", _text(self.dataset_id, "/dataset_id"))
        context = _mapping(self.study_context, "/study_context", _STUDY_CONTEXT_KEYS)
        study_context = {
            "study_id": _text(context["study_id"], "/study_context/study_id"),
            "cell_line": _text(context["cell_line"], "/study_context/cell_line"),
            "enrichment_method": _text(context["enrichment_method"], "/study_context/enrichment_method"),
            "stimulus": _text(context["stimulus"], "/study_context/stimulus"),
            "dose_ng_per_ml": _number(context["dose_ng_per_ml"], "/study_context/dose_ng_per_ml"),
        }
        license_record = _mapping(self.license, "/license", _REQUEST_LICENSE_KEYS)
        request_license = {
            "license_id": _text(license_record["license_id"], "/license/license_id"),
            "license_uri": _text(license_record["license_uri"], "/license/license_uri"),
            "redistribution": _enum(
                license_record["redistribution"], "/license/redistribution", LICENSE_REDISTRIBUTION
            ),
            "terms_status": _enum(
                license_record["terms_status"], "/license/terms_status", LICENSE_TERMS_STATUSES
            ),
        }
        binding = _mapping(self.data_binding, "/data_binding", _DATA_BINDING_KEYS)
        data_binding = {
            name: _sha256(binding[name], f"/data_binding/{name}") for name in sorted(_DATA_BINDING_KEYS)
        }
        window = _mapping(self.time_window, "/time_window", _TIME_WINDOW_KEYS)
        time_window = {
            "start": _number(window["start"], "/time_window/start"),
            "end": _number(window["end"], "/time_window/end"),
            "unit": _text(window["unit"], "/time_window/unit"),
            "origin": _text(window["origin"], "/time_window/origin"),
            "min_time_points": _integer(window["min_time_points"], "/time_window/min_time_points"),
        }
        interventions: list[Mapping[str, Any]] = []
        for index, entry in enumerate(_sequence(self.interventions, "/interventions")):
            record = _mapping(entry, f"/interventions/{index}", _INTERVENTION_REQUEST_KEYS)
            interventions.append(
                {
                    "intervention_id": _text(
                        record["intervention_id"], f"/interventions/{index}/intervention_id"
                    ),
                    "kind": _enum(record["kind"], f"/interventions/{index}/kind", INTERVENTION_KINDS),
                    "target": _text(record["target"], f"/interventions/{index}/target"),
                    "dose_value": _number(record["dose_value"], f"/interventions/{index}/dose_value"),
                    "dose_unit": _text(record["dose_unit"], f"/interventions/{index}/dose_unit"),
                    "role": _text(record["role"], f"/interventions/{index}/role"),
                }
            )
        panel = _text_tuple(self.panel_site_keys, "/panel_site_keys")
        for site_key in panel:
            if site_key not in SITE_IDS:
                _wrong("E-REF-001", "/panel_site_keys", f"one of {list(SITE_IDS)}", site_key)
        candidates = _text_tuple(self.candidate_ids, "/candidate_ids")
        for candidate_id in candidates:
            if candidate_id not in CANDIDATE_IDS:
                _wrong("E-REF-001", "/candidate_ids", f"one of {list(CANDIDATE_IDS)}", candidate_id)
        object.__setattr__(self, "study_context", FrozenMap(study_context))
        object.__setattr__(self, "license", FrozenMap(request_license))
        object.__setattr__(self, "data_binding", FrozenMap(data_binding))
        object.__setattr__(self, "time_window", FrozenMap(time_window))
        object.__setattr__(self, "interventions", tuple(FrozenMap(item) for item in interventions))
        object.__setattr__(self, "panel_site_keys", tuple(panel))
        object.__setattr__(self, "candidate_ids", tuple(candidates))
        object.__setattr__(self, "reviewer", _text(self.reviewer, "/reviewer"))
        object.__setattr__(self, "approver", _text(self.approver, "/approver"))
        reviewed_at = _parse_instant(self.reviewed_at, "/reviewed_at")
        approved_at = _parse_instant(self.approved_at, "/approved_at")
        if approved_at < reviewed_at:
            _wrong(
                "E-TIME-001",
                "/approved_at",
                "an approval time not earlier than the review time",
                (self.reviewed_at, self.approved_at),
            )
        super().__post_init__()

    def _content_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "request_id": self.request_id,
            "question": self.question,
            "claim_scope": self.claim_scope,
            "dataset_id": self.dataset_id,
            "study_context": _plain(self.study_context),
            "license": _plain(self.license),
            "data_binding": _plain(self.data_binding),
            "time_window": _plain(self.time_window),
            "interventions": [_plain(item) for item in self.interventions],
            "panel_site_keys": list(self.panel_site_keys),
            "candidate_ids": list(self.candidate_ids),
            "reviewer": self.reviewer,
            "reviewed_at": self.reviewed_at,
            "approver": self.approver,
            "approved_at": self.approved_at,
        }

    @property
    def digest(self) -> str:
        return stable_digest(self._content_dict())

    @property
    def approval_digest(self) -> str:
        return stable_digest(
            {
                "request_digest": self.digest,
                "approver": self.approver,
                "approved_at": self.approved_at,
                "scope": self.claim_scope,
            }
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any], *, verify_digest: bool = False) -> "ReviewedRequest":
        data = _mapping(payload, "/request", _REQUEST_KEYS)
        obj = cls(
            schema=data["schema"],
            request_id=data["request_id"],
            question=data["question"],
            claim_scope=data["claim_scope"],
            dataset_id=data["dataset_id"],
            study_context=data["study_context"],
            license=data["license"],
            data_binding=data["data_binding"],
            time_window=data["time_window"],
            interventions=tuple(data["interventions"]),
            panel_site_keys=tuple(data["panel_site_keys"]),
            candidate_ids=tuple(data["candidate_ids"]),
            reviewer=data["reviewer"],
            reviewed_at=data["reviewed_at"],
            approver=data["approver"],
            approved_at=data["approved_at"],
        )
        if verify_digest:
            if data.get("request_digest") != obj.digest:
                _wrong("E-SERIAL-001", "/request_digest", obj.digest, data.get("request_digest"))
            if data.get("approval_digest") != obj.approval_digest:
                _wrong("E-SERIAL-001", "/approval_digest", obj.approval_digest, data.get("approval_digest"))
        return obj

    def to_dict(self) -> dict[str, Any]:
        return {**self._content_dict(), "request_digest": self.digest, "approval_digest": self.approval_digest}


# ---------------------------------------------------------------------------
# Frozen preregistration artifact


_PREREG_KEYS = frozenset(
    {
        "schema",
        "preregistration_id",
        "hypothesis",
        "claim_scope",
        "candidates",
        "structures",
        "panel_site_keys",
        "required_site_keys",
        "splits",
        "thresholds",
        "seed",
        "reviewer",
        "frozen_at",
        "registered_at",
        "target_fit_started_at",
        "dataset_sha256",
        "sample_map_sha256",
        "panel_sha256",
        "edge_table_sha256",
        "training_view_digest",
        "evaluation_lock_digest",
        "hidden_truth_digest",
        "preregistration_digest",
    }
)
_THRESHOLD_KEYS = frozenset(
    {
        "holm_alpha",
        "resamples",
        "direction_stability",
        "min_log_gain_nats",
        "equivalence_tolerance",
    }
)


@dataclass(frozen=True)
class PreregistrationArtifact(FrozenSpec):
    """The frozen Stage K relative-preregistration artifact (design §2.1).

    It freezes the hypothesis, the K-M0..K-M7 candidate family, the panel sites,
    the replicate/time holdout split plan, the statistical thresholds and seed,
    the reviewer and the frozen/registered times *before* the first fit.  It also
    binds the K-1 product digests and the K-3 validation-edge table, masked
    training view, hidden-truth digest and E05 evaluation lock so none of them
    can be swapped after registration.  ``target_fit_started_at`` must stay
    ``null``; the actual start is recorded only by the controlled start receipt.
    """

    schema: str
    preregistration_id: str
    hypothesis: str
    claim_scope: str
    candidates: tuple[str, ...]
    structures: tuple[str, ...]
    panel_site_keys: tuple[str, ...]
    required_site_keys: tuple[str, ...]
    splits: Mapping[str, tuple[str, ...]]
    thresholds: Mapping[str, Any]
    seed: int
    reviewer: str
    frozen_at: str
    registered_at: str
    target_fit_started_at: str | None
    dataset_sha256: str
    sample_map_sha256: str
    panel_sha256: str
    edge_table_sha256: str
    training_view_digest: str
    evaluation_lock_digest: str
    hidden_truth_digest: str

    def __post_init__(self) -> None:
        if self.schema != PREREGISTRATION_SCHEMA:
            _wrong("E-SCHEMA-001", "/schema", PREREGISTRATION_SCHEMA, self.schema)
        object.__setattr__(self, "preregistration_id", _text(self.preregistration_id, "/preregistration_id"))
        object.__setattr__(self, "hypothesis", _text(self.hypothesis, "/hypothesis"))
        if self.claim_scope != CLAIM_SCOPE:
            _fail(
                "E-CLAIM-001",
                "/claim_scope",
                CLAIM_SCOPE,
                self.claim_scope,
                remedy="A preregistration for an absolute claim scope has no Stage K branch.",
            )
        candidates = _text_tuple(self.candidates, "/candidates")
        if candidates != CANDIDATE_IDS:
            _wrong("E-REF-001", "/candidates", list(CANDIDATE_IDS), list(candidates))
        structures = _text_tuple(self.structures, "/structures")
        if structures != STRUCTURE_IDS:
            _wrong("E-REF-001", "/structures", list(STRUCTURE_IDS), list(structures))
        panel = _text_tuple(self.panel_site_keys, "/panel_site_keys")
        for site_key in panel:
            if site_key not in SITE_IDS:
                _wrong("E-REF-001", "/panel_site_keys", f"one of {list(SITE_IDS)}", site_key)
        required = _text_tuple(self.required_site_keys, "/required_site_keys")
        if not set(required) <= set(panel):
            _wrong("E-REF-001", "/required_site_keys", "a subset of the preregistered panel", list(required))
        splits = _mapping(self.splits, "/splits")
        if set(splits) != set(SPLITS):
            _wrong("E-SCHEMA-001", "/splits", f"the declared splits {list(SPLITS)}", sorted(splits))
        resolved_splits: dict[str, tuple[str, ...]] = {}
        for split_name in SPLITS:
            resolved_splits[split_name] = _text_tuple(
                splits[split_name], f"/splits/{split_name}", nonempty=False
            )
        assigned = [key for values in resolved_splits.values() for key in values]
        if len(set(assigned)) != len(assigned):
            _wrong("E-OBS-001", "/splits", "a disjoint sample partition", len(assigned) - len(set(assigned)))
        thresholds = _mapping(self.thresholds, "/thresholds", _THRESHOLD_KEYS)
        resolved_thresholds = {
            "holm_alpha": _number(thresholds["holm_alpha"], "/thresholds/holm_alpha"),
            "resamples": _integer(thresholds["resamples"], "/thresholds/resamples", minimum=1),
            "direction_stability": _number(thresholds["direction_stability"], "/thresholds/direction_stability"),
            "min_log_gain_nats": _number(thresholds["min_log_gain_nats"], "/thresholds/min_log_gain_nats"),
            "equivalence_tolerance": _number(
                thresholds["equivalence_tolerance"], "/thresholds/equivalence_tolerance"
            ),
        }
        if not 0.0 < resolved_thresholds["holm_alpha"] < 1.0:
            _wrong("E-NUM-001", "/thresholds/holm_alpha", "a probability in (0, 1)", resolved_thresholds["holm_alpha"])
        if not 0.0 < resolved_thresholds["direction_stability"] <= 1.0:
            _wrong(
                "E-NUM-001",
                "/thresholds/direction_stability",
                "a fraction in (0, 1]",
                resolved_thresholds["direction_stability"],
            )
        if resolved_thresholds["min_log_gain_nats"] <= 0.0:
            _wrong("E-NUM-001", "/thresholds/min_log_gain_nats", "a strictly positive gain", resolved_thresholds["min_log_gain_nats"])
        object.__setattr__(self, "seed", _integer(self.seed, "/seed", minimum=1))
        object.__setattr__(self, "reviewer", _text(self.reviewer, "/reviewer"))
        frozen_at = _parse_instant(self.frozen_at, "/frozen_at")
        registered_at = _parse_instant(self.registered_at, "/registered_at")
        if registered_at < frozen_at:
            _wrong(
                "E-TIME-001",
                "/registered_at",
                "a registration time not earlier than the frozen time",
                (self.frozen_at, self.registered_at),
            )
        if self.target_fit_started_at is not None:
            _fail(
                "E-CLAIM-001",
                "/target_fit_started_at",
                "null before the controlled start receipt",
                self.target_fit_started_at,
                remedy="A preregistration is frozen before the first target fit; the actual start is receipted separately.",
            )
        for name in (
            "dataset_sha256",
            "sample_map_sha256",
            "panel_sha256",
            "edge_table_sha256",
            "training_view_digest",
            "evaluation_lock_digest",
            "hidden_truth_digest",
        ):
            _sha256(getattr(self, name), f"/{name}")
        object.__setattr__(self, "splits", FrozenMap({key: tuple(value) for key, value in resolved_splits.items()}))
        object.__setattr__(self, "thresholds", FrozenMap(resolved_thresholds))
        super().__post_init__()

    def _content_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "preregistration_id": self.preregistration_id,
            "hypothesis": self.hypothesis,
            "claim_scope": self.claim_scope,
            "candidates": list(self.candidates),
            "structures": list(self.structures),
            "panel_site_keys": list(self.panel_site_keys),
            "required_site_keys": list(self.required_site_keys),
            "splits": {name: list(self.splits[name]) for name in sorted(self.splits)},
            "thresholds": _plain(self.thresholds),
            "seed": self.seed,
            "reviewer": self.reviewer,
            "frozen_at": self.frozen_at,
            "registered_at": self.registered_at,
            "target_fit_started_at": self.target_fit_started_at,
            "dataset_sha256": self.dataset_sha256,
            "sample_map_sha256": self.sample_map_sha256,
            "panel_sha256": self.panel_sha256,
            "edge_table_sha256": self.edge_table_sha256,
            "training_view_digest": self.training_view_digest,
            "evaluation_lock_digest": self.evaluation_lock_digest,
            "hidden_truth_digest": self.hidden_truth_digest,
        }

    @property
    def digest(self) -> str:
        return stable_digest(self._content_dict())

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any], *, verify_digest: bool = False) -> "PreregistrationArtifact":
        data = _mapping(payload, "/preregistration", _PREREG_KEYS)
        obj = cls(
            schema=data["schema"],
            preregistration_id=data["preregistration_id"],
            hypothesis=data["hypothesis"],
            claim_scope=data["claim_scope"],
            candidates=tuple(data["candidates"]),
            structures=tuple(data["structures"]),
            panel_site_keys=tuple(data["panel_site_keys"]),
            required_site_keys=tuple(data["required_site_keys"]),
            splits={name: tuple(data["splits"][name]) for name in data["splits"]},
            thresholds=data["thresholds"],
            seed=data["seed"],
            reviewer=data["reviewer"],
            frozen_at=data["frozen_at"],
            registered_at=data["registered_at"],
            target_fit_started_at=data["target_fit_started_at"],
            dataset_sha256=data["dataset_sha256"],
            sample_map_sha256=data["sample_map_sha256"],
            panel_sha256=data["panel_sha256"],
            edge_table_sha256=data["edge_table_sha256"],
            training_view_digest=data["training_view_digest"],
            evaluation_lock_digest=data["evaluation_lock_digest"],
            hidden_truth_digest=data["hidden_truth_digest"],
        )
        if verify_digest and data.get("preregistration_digest") != obj.digest:
            _wrong(
                "E-SERIAL-001",
                "/preregistration_digest",
                obj.digest,
                data.get("preregistration_digest"),
            )
        return obj

    def to_dict(self) -> dict[str, Any]:
        return {**self._content_dict(), "preregistration_digest": self.digest}


# ---------------------------------------------------------------------------
# Controlled first-run start receipt


_RECEIPT_KEYS = frozenset(
    {
        "schema",
        "receipt_id",
        "started_at",
        "registered_digest",
        "request_digest",
        "evidence_digest",
        "approval_digest",
        "reviewer",
        "receipt_digest",
    }
)


@dataclass(frozen=True)
class StageKStartReceipt(FrozenSpec):
    """Controlled first-run receipt binding request, evidence and approval.

    Design §2/§2.1: the preregistration stays at ``target_fit_started_at=null``;
    the actual zoned start time is recorded only here and must be strictly later
    than registration, review and approval.  The receipt binds the immutable
    preregistration digest, the reviewed request digest, the evidence-set digest
    and the approval digest, so a stale or replayed receipt cannot open a run.
    """

    schema: str
    receipt_id: str
    started_at: str
    registered_digest: str
    request_digest: str
    evidence_digest: str
    approval_digest: str
    reviewer: str

    def __post_init__(self) -> None:
        if self.schema != START_RECEIPT_SCHEMA:
            _wrong("E-SCHEMA-001", "/schema", START_RECEIPT_SCHEMA, self.schema)
        object.__setattr__(self, "receipt_id", _text(self.receipt_id, "/receipt_id"))
        _parse_instant(self.started_at, "/started_at")
        for name in ("registered_digest", "request_digest", "evidence_digest", "approval_digest"):
            _sha256(getattr(self, name), f"/{name}")
        object.__setattr__(self, "reviewer", _text(self.reviewer, "/reviewer"))
        super().__post_init__()

    def _content_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "receipt_id": self.receipt_id,
            "started_at": self.started_at,
            "registered_digest": self.registered_digest,
            "request_digest": self.request_digest,
            "evidence_digest": self.evidence_digest,
            "approval_digest": self.approval_digest,
            "reviewer": self.reviewer,
        }

    @property
    def digest(self) -> str:
        return stable_digest(self._content_dict())

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any], *, verify_digest: bool = False) -> "StageKStartReceipt":
        data = _mapping(payload, "/receipt", _RECEIPT_KEYS)
        obj = cls(
            schema=data["schema"],
            receipt_id=data["receipt_id"],
            started_at=data["started_at"],
            registered_digest=data["registered_digest"],
            request_digest=data["request_digest"],
            evidence_digest=data["evidence_digest"],
            approval_digest=data["approval_digest"],
            reviewer=data["reviewer"],
        )
        if verify_digest and data.get("receipt_digest") != obj.digest:
            _wrong("E-SERIAL-001", "/receipt_digest", obj.digest, data.get("receipt_digest"))
        return obj

    def to_dict(self) -> dict[str, Any]:
        return {**self._content_dict(), "receipt_digest": self.digest}


# ---------------------------------------------------------------------------
# Frozen K-3 network context


@dataclass(frozen=True)
class StageKNetworkContext(FrozenSpec):
    """The frozen K-3 structures the K-2 gate consumes.

    Candidates, fitted structures, panel sites, the synthetic 5 x 6 split plan,
    the validation-edge table, the masked training view, the hidden-truth digest
    and the E05 evaluation lock are all bound here.  A foreign context (different
    candidates, sites, edge table or lock) is rejected on construction.
    """

    schema: str
    candidate_ids: tuple[str, ...]
    structure_ids: tuple[str, ...]
    site_ids: tuple[str, ...]
    split_plan: Mapping[str, tuple[str, ...]]
    edge_table_sha256: str
    training_view: TrainingView
    evaluation_lock: EvaluationLock
    hidden_truth_digest: str

    def __post_init__(self) -> None:
        if self.schema != NETWORK_CONTEXT_SCHEMA:
            _wrong("E-SCHEMA-001", "/schema", NETWORK_CONTEXT_SCHEMA, self.schema)
        if tuple(self.candidate_ids) != CANDIDATE_IDS:
            _wrong("E-REF-001", "/candidate_ids", list(CANDIDATE_IDS), list(self.candidate_ids))
        if tuple(self.structure_ids) != STRUCTURE_IDS:
            _wrong("E-REF-001", "/structure_ids", list(STRUCTURE_IDS), list(self.structure_ids))
        if tuple(self.site_ids) != SITE_IDS:
            _wrong("E-REF-001", "/site_ids", list(SITE_IDS), list(self.site_ids))
        splits = self.split_plan
        resolved: dict[str, tuple[str, ...]] = {}
        for split_name in SPLITS:
            if split_name not in splits:
                _wrong("E-SCHEMA-001", "/split_plan", f"the splits {list(SPLITS)}", sorted(splits))
            resolved[split_name] = _text_tuple(
                splits[split_name], f"/split_plan/{split_name}", nonempty=False
            )
        object.__setattr__(self, "split_plan", FrozenMap(resolved))
        edge_sha = _sha256(self.edge_table_sha256, "/edge_table_sha256")
        expected_edge_sha = _sha256_bytes(edge_table_tsv().encode("utf-8"))
        if edge_sha != expected_edge_sha:
            _wrong(
                "E-REF-001",
                "/edge_table_sha256",
                expected_edge_sha,
                edge_sha,
                remedy="A foreign validation-edge table cannot be substituted into a K-2 gate.",
            )
        if not isinstance(self.training_view, TrainingView):
            _wrong("E-SCHEMA-001", "/training_view", "a TrainingView", type(self.training_view).__name__)
        masked = tuple(self.training_view.masked_edge_ids)
        if HIDDEN_EDGE_ID not in masked or HIDDEN_EDGE_ID in tuple(self.training_view.visible_edge_ids):
            _fail(
                "E-CLAIM-001",
                "/training_view",
                f"{HIDDEN_EDGE_ID} masked from the training view",
                {"masked": list(masked), "visible": list(self.training_view.visible_edge_ids)},
            )
        if not set(TRAINING_VIEW_MASKED_FIELDS) <= set(self.training_view.masked_fields):
            _wrong(
                "E-SCHEMA-001",
                "/training_view/masked_fields",
                "every declared masked field",
                list(self.training_view.masked_fields),
            )
        if self.training_view.digest != training_view().digest:
            _wrong(
                "E-REF-001",
                "/training_view",
                "the frozen K-3 training view",
                self.training_view.digest,
            )
        if not isinstance(self.evaluation_lock, EvaluationLock):
            _wrong("E-SCHEMA-001", "/evaluation_lock", "an EvaluationLock", type(self.evaluation_lock).__name__)
        expected_lock = frozen_evaluation_lock()
        if self.evaluation_lock.candidates_digest != public_candidates_digest():
            _wrong(
                "E-REF-001",
                "/evaluation_lock/candidates_digest",
                "the frozen public candidate digest",
                self.evaluation_lock.candidates_digest,
            )
        if self.evaluation_lock.evidence_digest != public_evidence_digest():
            _wrong(
                "E-REF-001",
                "/evaluation_lock/evidence_digest",
                "the frozen public evidence digest",
                self.evaluation_lock.evidence_digest,
            )
        if self.evaluation_lock.digest != expected_lock.digest:
            _wrong("E-REF-001", "/evaluation_lock", expected_lock.digest, self.evaluation_lock.digest)
        hidden = _sha256(self.hidden_truth_digest, "/hidden_truth_digest")
        if hidden != hidden_truth_digest():
            _wrong("E-REF-001", "/hidden_truth_digest", hidden_truth_digest(), hidden)
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "candidate_ids": list(self.candidate_ids),
            "structure_ids": list(self.structure_ids),
            "site_ids": list(self.site_ids),
            "split_plan": {name: list(self.split_plan[name]) for name in sorted(self.split_plan)},
            "edge_table_sha256": self.edge_table_sha256,
            "training_view_digest": self.training_view.digest,
            "evaluation_lock_digest": self.evaluation_lock.digest,
            "hidden_truth_digest": self.hidden_truth_digest,
        }


_CACHED_PRODUCTS: list[RelativeProducts] = []
_CACHED_NETWORK: list[StageKNetworkContext] = []


def default_products() -> RelativeProducts:
    """Return the cached K-1 synthetic relative product bundle."""

    if not _CACHED_PRODUCTS:
        files, _, _ = build_synthetic_products()
        _CACHED_PRODUCTS.append(RelativeProducts.from_files(files))
    return _CACHED_PRODUCTS[0]


def default_network_context() -> StageKNetworkContext:
    """Build the frozen K-3 network context from the model declarations."""

    if not _CACHED_NETWORK:
        split_plan = {
            split_name: tuple(sorted(sample.sample_id for sample in SAMPLES if sample.split == split_name))
            for split_name in SPLITS
        }
        _CACHED_NETWORK.append(
            StageKNetworkContext(
                schema=NETWORK_CONTEXT_SCHEMA,
                candidate_ids=CANDIDATE_IDS,
                structure_ids=STRUCTURE_IDS,
                site_ids=SITE_IDS,
                split_plan=split_plan,
                edge_table_sha256=_sha256_bytes(edge_table_tsv().encode("utf-8")),
                training_view=training_view(),
                evaluation_lock=frozen_evaluation_lock(),
                hidden_truth_digest=hidden_truth_digest(),
            )
        )
    return _CACHED_NETWORK[0]


# ---------------------------------------------------------------------------
# Admission input container


@dataclass(frozen=True)
class RelativeAdmissionInputs(FrozenSpec):
    """The complete frozen input set of one Stage K-2 evaluation."""

    schema: str
    products: RelativeProducts
    evidence: RelativeEvidence
    preregistration: PreregistrationArtifact
    receipt: StageKStartReceipt | None
    request: ReviewedRequest
    network: StageKNetworkContext
    evaluation_lock: EvaluationLock

    def __post_init__(self) -> None:
        if self.schema != ADMISSION_INPUTS_SCHEMA:
            _wrong("E-SCHEMA-001", "/schema", ADMISSION_INPUTS_SCHEMA, self.schema)
        if not isinstance(self.products, RelativeProducts):
            _wrong("E-SCHEMA-001", "/products", "a RelativeProducts", type(self.products).__name__)
        if not isinstance(self.evidence, RelativeEvidence):
            _wrong("E-SCHEMA-001", "/evidence", "a RelativeEvidence", type(self.evidence).__name__)
        if not isinstance(self.preregistration, PreregistrationArtifact):
            _wrong("E-SCHEMA-001", "/preregistration", "a PreregistrationArtifact", type(self.preregistration).__name__)
        if self.receipt is not None and not isinstance(self.receipt, StageKStartReceipt):
            _wrong("E-SCHEMA-001", "/receipt", "a StageKStartReceipt or None", type(self.receipt).__name__)
        if not isinstance(self.request, ReviewedRequest):
            _wrong("E-SCHEMA-001", "/request", "a ReviewedRequest", type(self.request).__name__)
        if not isinstance(self.network, StageKNetworkContext):
            _wrong("E-SCHEMA-001", "/network", "a StageKNetworkContext", type(self.network).__name__)
        if not isinstance(self.evaluation_lock, EvaluationLock):
            _wrong("E-SCHEMA-001", "/evaluation_lock", "an EvaluationLock", type(self.evaluation_lock).__name__)
        super().__post_init__()


# ---------------------------------------------------------------------------
# Artifact loaders


def load_relative_evidence(path: str | Path) -> RelativeEvidence:
    payload = _read_canonical_json(path, "/evidence")
    return RelativeEvidence.from_dict(payload, verify_digest=True)


def load_reviewed_request(path: str | Path) -> ReviewedRequest:
    payload = _read_canonical_json(path, "/request")
    return ReviewedRequest.from_dict(payload, verify_digest=True)


def load_preregistration(path: str | Path) -> PreregistrationArtifact:
    payload = _read_canonical_json(path, "/preregistration")
    return PreregistrationArtifact.from_dict(payload, verify_digest=True)


def load_start_receipt(path: str | Path) -> StageKStartReceipt:
    payload = _read_canonical_json(path, "/receipt")
    return StageKStartReceipt.from_dict(payload, verify_digest=True)


# ---------------------------------------------------------------------------
# Split-plan derivation and fixture generation


def _k1_key_from_k3(sample_id: str) -> str:
    match = _K3_SAMPLE_ID.fullmatch(sample_id)
    if match is None:
        _wrong("E-REF-001", "/split_plan/sample_id", "a declared K-3 sample id", sample_id)
    replicate = int(match.group(1))
    time_min = int(match.group(2))
    return f"k1.t{time_min:02d}.r{replicate}"


def _derived_split_plan(network: StageKNetworkContext) -> Mapping[str, tuple[str, ...]]:
    """Map the frozen K-3 synthetic sample split plan onto K-1 sample keys."""

    return FrozenMap(
        {
            split_name: tuple(sorted(_k1_key_from_k3(item) for item in network.split_plan[split_name]))
            for split_name in SPLITS
        }
    )


def _culture_dependencies(
    sample_rows: Sequence[Mapping[str, Any]],
    sample_to_culture: Mapping[str, str],
    split_by_sample: Mapping[str, str],
) -> tuple[Mapping[str, tuple[tuple[str, ...], str]], tuple[str, ...]]:
    """Return the declared cross-fold culture dependencies and any leakage.

    Treated samples of one biological culture may not cross the
    train/replicate-holdout boundary.  A paired untreated baseline may stay in
    the training fold while its treated culture is held out (the design allows a
    frozen measurement input), but that crossing must be declared.  A culture
    spanning train and the 15 min time holdout is expected and must also be
    declared.
    """

    times = {row["sample_key"]: row["time_min"] for row in sample_rows}
    culture_splits: dict[str, set[str]] = {}
    treated_splits: dict[str, set[str]] = {}
    for sample_key, culture in sorted(sample_to_culture.items()):
        if sample_key not in split_by_sample:
            _wrong("E-OBS-001", "/replicate_structure/splits", "a split for every sample", sample_key)
        split = split_by_sample[sample_key]
        culture_splits.setdefault(culture, set()).add(split)
        if times[sample_key] > 0:
            treated_splits.setdefault(culture, set()).add(split)
    expected: dict[str, tuple[tuple[str, ...], str]] = {}
    leaked: list[str] = []
    for culture in sorted(culture_splits):
        splits = culture_splits[culture]
        treated = treated_splits.get(culture, set())
        if len(splits) <= 1:
            continue
        if "replicate_holdout" in treated and "train" in treated:
            leaked.append(culture)
            continue
        crossing = tuple(sorted(splits))
        if "replicate_holdout" in splits and "train" in splits and "train" not in treated:
            basis = "paired_untreated_baseline_frozen_input"
        elif "train" in splits and "time_holdout" in splits:
            basis = "time_holdout_shares_training_culture"
        else:
            basis = "holdout_pair_isolation"
        expected[culture] = (crossing, basis)
    return FrozenMap(expected), tuple(sorted(leaked))


def _split_by_sample(plan: Mapping[str, Sequence[str]]) -> Mapping[str, str]:
    resolved: dict[str, str] = {}
    for split_name in SPLITS:
        for sample_key in plan[split_name]:
            if sample_key in resolved:
                _wrong("E-OBS-001", "/splits", "a disjoint split partition", sample_key)
            resolved[sample_key] = split_name
    return FrozenMap(resolved)


def _linear_mask_digest(excluded: Sequence[Sequence[str]]) -> str:
    """Return the digest of a declared out-of-range exclusion mask."""

    pairs = sorted([str(item[0]), str(item[1])] for item in excluded)
    return _sha256_bytes(_canonical_json_bytes(pairs))


def _fixture_request(products: RelativeProducts) -> ReviewedRequest:
    lock = products.source_lock
    context = lock["context"]
    license_record = lock["license"]
    return ReviewedRequest(
        schema=RELATIVE_REQUEST_SCHEMA,
        request_id="stage-k-relative-request-001",
        question=(
            "Within this single relative HeLa EGF time course, can the preregistered "
            "K-M0..K-M7 family discriminate an ERK-negative-feedback structure from "
            "feed-forward / adaptation alternatives using relative pY dynamics only?"
        ),
        claim_scope=CLAIM_SCOPE,
        dataset_id=lock["study"]["study_id"],
        study_context={
            "study_id": lock["study"]["study_id"],
            "cell_line": context["cell_line"],
            "enrichment_method": context["enrichment_method"],
            "stimulus": context["stimulus"],
            "dose_ng_per_ml": context["dose_ng_per_ml"],
        },
        license={
            "license_id": license_record["id"],
            "license_uri": license_record["uri"],
            "redistribution": "allowed",
            "terms_status": "effective",
        },
        data_binding={
            "dataset_sha256": products.dataset_sha256,
            "source_lock_sha256": products.source_lock_sha256,
            "sample_map_sha256": products.digests["sample_map.tsv"],
            "normalized_panel_sha256": products.digests["normalized_panel.tsv"],
            "panel_sha256": lock["panel"]["sha256"],
        },
        time_window={
            "start": 0.0,
            "end": 15.0,
            "unit": "min",
            "origin": "stimulation_start",
            "min_time_points": len(TIME_POINTS_MIN),
        },
        interventions=(
            {
                "intervention_id": "EGF-160ng-per-ml",
                "kind": "input_event",
                "target": "EGF",
                "dose_value": float(context["dose_ng_per_ml"]),
                "dose_unit": "ng/mL",
                "role": "stimulation",
            },
        ),
        panel_site_keys=products.panel_site_ids,
        candidate_ids=CANDIDATE_IDS,
        reviewer="maintainer:stage-k-2",
        reviewed_at="2026-12-01T09:00:00+08:00",
        approver="maintainer:stage-k-2",
        approved_at="2026-12-01T10:00:00+08:00",
    )


def _fixture_preregistration(
    products: RelativeProducts, network: StageKNetworkContext
) -> PreregistrationArtifact:
    lock = products.source_lock
    return PreregistrationArtifact(
        schema=PREREGISTRATION_SCHEMA,
        preregistration_id="stage-k-relative-preregistration-001",
        hypothesis=(
            "A single EGF trajectory can only adjudicate relative prediction support: the "
            "registered question is whether any candidate of the K-M0..K-M7 family is "
            "distinguishable from its parent within the relative observation model, not "
            "whether an absolute kinetic rate or molecular feedback exists."
        ),
        claim_scope=CLAIM_SCOPE,
        candidates=CANDIDATE_IDS,
        structures=STRUCTURE_IDS,
        panel_site_keys=products.panel_site_ids,
        required_site_keys=REQUIRED_PANEL_SITE_IDS,
        splits=_derived_split_plan(network),
        thresholds={
            "holm_alpha": 0.05,
            "resamples": 499,
            "direction_stability": 0.80,
            "min_log_gain_nats": 0.02,
            "equivalence_tolerance": 0.08,
        },
        seed=90127,
        reviewer="maintainer:stage-k-2",
        frozen_at="2026-12-01T08:00:00+08:00",
        registered_at="2026-12-02T08:00:00+08:00",
        target_fit_started_at=None,
        dataset_sha256=products.dataset_sha256,
        sample_map_sha256=products.digests["sample_map.tsv"],
        panel_sha256=lock["panel"]["sha256"],
        edge_table_sha256=network.edge_table_sha256,
        training_view_digest=network.training_view.digest,
        evaluation_lock_digest=network.evaluation_lock.digest,
        hidden_truth_digest=network.hidden_truth_digest,
    )


def _fixture_evidence(
    products: RelativeProducts, network: StageKNetworkContext
) -> RelativeEvidence:
    samples = products.sample_by_key
    cells = {(row["site_key"], row["sample_key"]): row for row in products.panel_rows}
    sample_keys = products.sample_keys
    untreated = sorted(key for key in sample_keys if samples[key]["time_min"] == 0)
    treated = sorted(key for key in sample_keys if samples[key]["time_min"] > 0)
    per_site: dict[str, Any] = {}
    for site_id in products.panel_site_ids:
        k1_key = _k1_site_key(site_id)
        available = sum(
            1 for key in untreated if cells[(k1_key, key)]["status"] == STATUS_OBSERVED
        )
        unmatched = sorted(
            key
            for key in treated
            if cells[(k1_key, key)]["relative_status"] == RELATIVE_BASELINE_MISSING
        )
        per_site[site_id] = {"available_controls": available, "unmatched_treated": unmatched}
    matched_cells = sum(
        1 for key in treated for site_id in products.panel_site_ids
        if cells[(_k1_site_key(site_id), key)]["relative_status"] == RELATIVE_OBSERVED
    )
    unmatched_cells = sum(
        1 for key in treated for site_id in products.panel_site_ids
        if cells[(_k1_site_key(site_id), key)]["relative_status"] == RELATIVE_BASELINE_MISSING
    )
    required_site_ids = REQUIRED_PANEL_SITE_IDS
    required_complete = all(
        not per_site[site_id]["unmatched_treated"]
        and per_site[site_id]["available_controls"] >= MIN_REQUIRED_OBSERVATIONS_PER_CONDITION
        for site_id in required_site_ids
    )
    linear_inputs = (-1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0)
    linear_sites = [
        {
            "site_key": site_key,
            "source_kind": "per_input_intensity_series",
            "proxy_ref": "synthetic:per-input-intensity-series",
            "input_range": [linear_inputs[0], linear_inputs[-1]],
            "levels": [
                {
                    "log2_relative_input": value,
                    "readings": [value, round(value + 0.03, 6)],
                }
                for value in linear_inputs
            ],
        }
        for site_key in products.panel_site_ids
    ]
    split_plan = _derived_split_plan(network)
    split_by_sample = _split_by_sample(split_plan)
    sample_to_culture = {
        key: f"culture_{samples[key]['replicate_index']:02d}" for key in sample_keys
    }
    sample_to_batch = {
        key: REPLICATE_BATCHES[samples[key]["replicate_index"] - 1] for key in sample_keys
    }
    expected_dependencies, _ = _culture_dependencies(
        products.sample_rows, sample_to_culture, split_by_sample
    )
    dependencies = [
        {
            "block_id": f"culture:{culture}",
            "kind": "culture",
            "spans": list(spans),
            "samples": sorted(
                key for key, value in sample_to_culture.items() if value == culture
            ),
            "basis": basis,
        }
        for culture, (spans, basis) in sorted(expected_dependencies.items())
    ]
    return RelativeEvidence(
        schema=RELATIVE_EVIDENCE_SCHEMA,
        evidence_id="stage-k-relative-evidence-001",
        provenance="synthetic_fixture",
        reviewer="maintainer:stage-k-2",
        reviewed_at="2026-12-01T11:00:00+08:00",
        matched_untreated={
            "baseline_group_ids": [f"baseline_rep{index}" for index in range(1, len(REPLICATES) + 1)],
            "control_raw_keys": untreated,
            "matched_conditions": ["study", "cell_line", "enrichment_method", "replicate"],
            "per_site": per_site,
            "summary": {
                "matched_cells": matched_cells,
                "unmatched_cells": unmatched_cells,
                "required_sites_complete": required_complete,
            },
        },
        normalization_protocol={
            "transform_version": NORMALIZATION_TRANSFORM_VERSION,
            "order": list(NORMALIZATION_TRANSFORM_ORDER),
            "intensity_column": "intensity",
            "intensity_unit": INTENSITY_UNIT,
            "total_protein_strategy": TOTAL_PROTEIN_STRATEGY,
            "fold_fit_strategy": FOLD_FIT_STRATEGY,
            "mapping_file_sha256": products.source_lock["panel"]["sha256"],
            "replay_output_sha256": products.digests["normalized_panel.tsv"],
            "second_normalization_applied": False,
        },
        linear_range_qc={
            "threshold_version": LINEAR_RANGE_THRESHOLD_VERSION,
            "sites": linear_sites,
            "in_range_mask_sha256": _linear_mask_digest(()),
            "out_of_range_ledger": [],
        },
        replicate_structure={
            "sample_to_culture": sample_to_culture,
            "sample_to_batch": sample_to_batch,
            "technical_groups": {},
            "declared_technical_replicates": 0,
            "raw_grid": {
                "time_points_min": list(TIME_POINTS_MIN),
                "replicates": list(REPLICATES),
                "samples": len(sample_keys),
            },
            "splits": {name: list(split_plan[name]) for name in SPLITS},
            "cross_fold_dependencies": dependencies,
        },
    )


def _fixture_receipt(
    products: RelativeProducts,
    evidence: RelativeEvidence,
    preregistration: PreregistrationArtifact,
    request: ReviewedRequest,
) -> StageKStartReceipt:
    return StageKStartReceipt(
        schema=START_RECEIPT_SCHEMA,
        receipt_id="stage-k-2-start-receipt-001",
        started_at="2026-12-03T08:00:00+08:00",
        registered_digest=preregistration.digest,
        request_digest=request.digest,
        evidence_digest=evidence_binding_digest(products, evidence),
        approval_digest=request.approval_digest,
        reviewer="maintainer:stage-k-2",
    )


#: Flat members of the committed Stage K-2 fixture (manifest included).
FIXTURE_MEMBERS: tuple[str, ...] = (
    "README.md",
    "manifest.json",
    "preregistration.json",
    "relative_evidence.json",
    "relative_request.json",
    "start_receipt.json",
)

_ARTIFACT_ROLES: Mapping[str, str] = MappingProxyType(
    {
        "README.md": "documentation",
        "preregistration.json": "preregistration_artifact",
        "relative_evidence.json": "reviewed_relative_evidence",
        "relative_request.json": "reviewed_request",
        "start_receipt.json": "controlled_start_receipt",
    }
)

_ARTIFACT_SCHEMAS: Mapping[str, str | None] = MappingProxyType(
    {
        "README.md": None,
        "preregistration.json": PREREGISTRATION_SCHEMA,
        "relative_evidence.json": RELATIVE_EVIDENCE_SCHEMA,
        "relative_request.json": RELATIVE_REQUEST_SCHEMA,
        "start_receipt.json": START_RECEIPT_SCHEMA,
    }
)

_FIXTURE_README = """# Stage K-2 relative admission fixture

Self-authored, deterministic, CC0 metadata fixture for the Stage K-2 relative
admission gate (design `docs/design/stage-k-relative-data-discovery.md` §2/§6).

It contains only admission artifacts derived from code: a frozen
preregistration, a reviewed relative request, the four CALIBRATION=RELATIVE_ONLY
evidence sections, a controlled start receipt and this manifest.  No real
intensity bytes, PRIDE archive members, local paths or network results are
present.  The K-1 synthetic product bundle and the K-3 synthetic network fixture
are referenced by digest and reconstructed from the library modules.

A `GO` in this fixture is a *relative* admission only: `relative_fit_ready`
opens for the reviewed request while the absolute `fit_ready` / `identify_ready`
gates stay false, numeric entry is guarded and no hidden E05 truth is loaded.
"""


def _fixture_manifest(
    files: Mapping[str, bytes],
    products: RelativeProducts,
    network: StageKNetworkContext,
    request: ReviewedRequest,
    preregistration: PreregistrationArtifact,
    evidence: RelativeEvidence,
    receipt: StageKStartReceipt,
) -> bytes:
    declared = tuple(sorted(name for name in files if name != "manifest.json"))
    expected = tuple(sorted(name for name in FIXTURE_MEMBERS if name != "manifest.json"))
    if declared != expected:
        _wrong("E-SCHEMA-001", "/fixture/files", list(expected), list(declared))
    split_counts = {name: len(preregistration.splits[name]) for name in SPLITS}
    manifest = {
        "schema": FIXTURE_SCHEMA,
        "fixture_id": FIXTURE_ID,
        "fixture_version": FIXTURE_VERSION,
        "created_at": CREATED_AT,
        "license": LICENSE_ID,
        "license_uri": LICENSE_URI,
        "data_provenance": "self_authored_synthetic",
        "real_data": False,
        "network_used": False,
        "claims": {
            "relative_only": True,
            "absolute_concentrations": False,
            "absolute_kinetics": False,
            "fit_evaluated": False,
            "identify_evaluated": False,
            "hidden_truth_loaded": False,
            "numeric_entry_default_open": False,
            "note": (
                "This fixture exercises the Stage K-2 relative admission gate only; it is not "
                "a fit, an identification, a discovery claim or an absolute calibration."
            ),
        },
        "bindings": {
            "k1_dataset_sha256": products.dataset_sha256,
            "k1_source_lock_sha256": products.source_lock_sha256,
            "k1_panel_sha256": products.source_lock["panel"]["sha256"],
            "k3_edge_table_sha256": network.edge_table_sha256,
            "k3_training_view_digest": network.training_view.digest,
            "k3_evaluation_lock_digest": network.evaluation_lock.digest,
            "k3_hidden_truth_digest": network.hidden_truth_digest,
            "preregistration_digest": preregistration.digest,
            "request_digest": request.digest,
            "approval_digest": request.approval_digest,
            "evidence_digest": evidence.digest,
            "evidence_binding_digest": evidence_binding_digest(products, evidence),
            "receipt_digest": receipt.digest,
        },
        "counts": {
            "checks": len(CHECK_IDS),
            "calibration_subchecks": len(CALIBRATION_SUBCHECK_IDS),
            "candidates": len(CANDIDATE_IDS),
            "structures": len(STRUCTURE_IDS),
            "panel_sites": len(products.panel_site_ids),
            "samples": len(products.sample_keys),
            "panel_cells": len(products.panel_rows),
            "split_counts": split_counts,
        },
        "files": [
            {
                "path": name,
                "bytes": len(files[name]),
                "sha256": _sha256_bytes(files[name]),
                "role": _ARTIFACT_ROLES[name],
                "schema": _ARTIFACT_SCHEMAS[name],
            }
            for name in declared
        ],
    }
    return _canonical_json_bytes(manifest)


def build_fixture_payload(
    products: RelativeProducts | None = None,
    network: StageKNetworkContext | None = None,
) -> Mapping[str, bytes]:
    """Return the complete deterministic Stage K-2 fixture payload."""

    resolved_products = default_products() if products is None else products
    resolved_network = default_network_context() if network is None else network
    request = _fixture_request(resolved_products)
    preregistration = _fixture_preregistration(resolved_products, resolved_network)
    evidence = _fixture_evidence(resolved_products, resolved_network)
    receipt = _fixture_receipt(resolved_products, evidence, preregistration, request)
    files: dict[str, bytes] = {
        "README.md": _FIXTURE_README.encode("utf-8"),
        "preregistration.json": _canonical_json_bytes(preregistration.to_dict()),
        "relative_evidence.json": _canonical_json_bytes(evidence.to_dict()),
        "relative_request.json": _canonical_json_bytes(request.to_dict()),
        "start_receipt.json": _canonical_json_bytes(receipt.to_dict()),
    }
    files["manifest.json"] = _fixture_manifest(
        files, resolved_products, resolved_network, request, preregistration, evidence, receipt
    )
    return MappingProxyType(dict(sorted(files.items())))


def default_fixture_dir() -> Path:
    """Return the committed Stage K-2 fixture directory."""

    return Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "stage_k_gate"


def write_fixture(directory: str | Path | None = None) -> Mapping[str, str]:
    """Write the committed Stage K-2 fixture deterministically."""

    base = Path(directory) if directory is not None else default_fixture_dir()
    payload = build_fixture_payload()
    base.mkdir(parents=True, exist_ok=True)
    for name in FIXTURE_MEMBERS:
        (base / name).write_bytes(payload[name])
    return MappingProxyType({name: _sha256_bytes(payload[name]) for name in FIXTURE_MEMBERS})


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


def check_fixture(directory: str | Path | None = None) -> Mapping[str, Any]:
    """Rebuild the Stage K-2 fixture in memory and compare it byte-for-byte."""

    base = Path(directory) if directory is not None else default_fixture_dir()
    expected = build_fixture_payload()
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
    return MappingProxyType(
        {
            "schema": FIXTURE_CHECK_SCHEMA,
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
            "digests": {name: _sha256_bytes(raw) for name, raw in expected.items()},
            "network_used": False,
            "writes_data": False,
        }
    )


def load_admission_inputs(
    directory: str | Path | None = None,
    *,
    products: RelativeProducts | None = None,
    network: StageKNetworkContext | None = None,
) -> RelativeAdmissionInputs:
    """Load and byte-verify the committed fixture into frozen admission inputs.

    The manifest is re-derived from the verified artifact bytes, the K-1 product
    bundle and the K-3 network context, so a tampered member, a stale manifest or
    a foreign product/network binding is rejected instead of being trusted.
    """

    base = Path(directory) if directory is not None else default_fixture_dir()
    resolved_products = default_products() if products is None else products
    resolved_network = default_network_context() if network is None else network
    manifest_path = base / "manifest.json"
    if not manifest_path.is_file():
        _wrong("E-REF-001", "/fixture/manifest.json", "a readable fixture manifest", base.name)
    manifest_bytes = manifest_path.read_bytes()
    manifest = _read_canonical_json_bytes(manifest_bytes, "/fixture/manifest.json")
    if manifest.get("schema") != FIXTURE_SCHEMA:
        _wrong("E-SCHEMA-001", "/fixture/manifest.json/schema", FIXTURE_SCHEMA, manifest.get("schema"))
    if manifest.get("fixture_id") != FIXTURE_ID:
        _wrong("E-SCHEMA-001", "/fixture/manifest.json/fixture_id", FIXTURE_ID, manifest.get("fixture_id"))
    if manifest.get("real_data") is not False:
        _wrong("E-SCHEMA-001", "/fixture/manifest.json/real_data", False, manifest.get("real_data"))
    if manifest.get("network_used") is not False:
        _wrong("E-SCHEMA-001", "/fixture/manifest.json/network_used", False, manifest.get("network_used"))
    records = manifest.get("files")
    if not isinstance(records, list) or not records:
        _wrong("E-SCHEMA-001", "/fixture/manifest.json/files", "file records", records)
    member_files: dict[str, bytes] = {}
    for record in records:
        if not isinstance(record, Mapping):
            _wrong("E-SCHEMA-001", "/fixture/manifest.json/files", "file records", record)
        name = _text(record.get("path"), "/fixture/manifest.json/files/path")
        if Path(name).name != name:
            _wrong("E-SCHEMA-001", "/fixture/manifest.json/files/path", "a flat member name", name)
        target = base / name
        if not target.is_file():
            _wrong("E-REF-001", f"/fixture/files/{name}", "a declared fixture member", "missing")
        raw = target.read_bytes()
        if record.get("bytes") != len(raw):
            _wrong("E-REF-001", f"/fixture/files/{name}/bytes", record.get("bytes"), len(raw))
        if record.get("sha256") != _sha256_bytes(raw):
            _wrong(
                "E-REF-001",
                f"/fixture/files/{name}/sha256",
                record.get("sha256"),
                _sha256_bytes(raw),
            )
        if record.get("role") != _ARTIFACT_ROLES.get(name):
            _wrong(
                "E-SCHEMA-001",
                f"/fixture/files/{name}/role",
                _ARTIFACT_ROLES.get(name),
                record.get("role"),
            )
        if record.get("schema") != _ARTIFACT_SCHEMAS.get(name):
            _wrong(
                "E-SCHEMA-001",
                f"/fixture/files/{name}/schema",
                _ARTIFACT_SCHEMAS.get(name),
                record.get("schema"),
            )
        member_files[name] = raw
    if set(member_files) != set(FIXTURE_MEMBERS) - {"manifest.json"}:
        _wrong(
            "E-SCHEMA-001",
            "/fixture/manifest.json/files",
            "one record per declared fixture member",
            sorted(member_files),
        )
    request = ReviewedRequest.from_dict(
        json.loads(member_files["relative_request.json"].decode("utf-8")), verify_digest=True
    )
    preregistration = PreregistrationArtifact.from_dict(
        json.loads(member_files["preregistration.json"].decode("utf-8")), verify_digest=True
    )
    evidence = RelativeEvidence.from_dict(
        json.loads(member_files["relative_evidence.json"].decode("utf-8")), verify_digest=True
    )
    receipt = StageKStartReceipt.from_dict(
        json.loads(member_files["start_receipt.json"].decode("utf-8")), verify_digest=True
    )
    expected_manifest = _fixture_manifest(
        member_files,
        resolved_products,
        resolved_network,
        request,
        preregistration,
        evidence,
        receipt,
    )
    if manifest_bytes != expected_manifest:
        _wrong(
            "E-SERIAL-001",
            "/fixture/manifest.json",
            "the deterministic canonical manifest bytes",
            "tampered or stale manifest",
            remedy="Regenerate the fixture; never edit the manifest in place.",
        )
    for raw_name, raw in member_files.items():
        if raw_name.endswith(".json"):
            _read_canonical_json_bytes(raw, f"/fixture/{raw_name}")
    return RelativeAdmissionInputs(
        schema=ADMISSION_INPUTS_SCHEMA,
        products=resolved_products,
        evidence=evidence,
        preregistration=preregistration,
        receipt=receipt,
        request=request,
        network=resolved_network,
        evaluation_lock=resolved_network.evaluation_lock,
    )


# ---------------------------------------------------------------------------
# Stage K checks


def _cells(products: RelativeProducts) -> Mapping[tuple[str, str], Mapping[str, Any]]:
    return MappingProxyType(
        {(row["site_key"], row["sample_key"]): row for row in products.panel_rows}
    )


def _check_bytes_license(inputs: RelativeAdmissionInputs) -> RelativeCheck:
    products = inputs.products
    request = inputs.request
    lock = products.source_lock
    license_record = lock["license"]
    required = {
        "license_acknowledged": True,
        "license_id_matches_source_lock": True,
        "license_terms_effective": True,
        "request_binds_current_product_digests": True,
        "no_local_path_or_raw_bytes_in_report": True,
    }
    failures: list[str] = []
    if license_record.get("acknowledged") is not True:
        failures.append("the K-1 source lock does not acknowledge the file-level license")
    if request.license["license_id"] != license_record.get("id"):
        failures.append("the request license id differs from the K-1 source lock")
    if request.license["license_uri"] != license_record.get("uri"):
        failures.append("the request license URI differs from the K-1 source lock")
    if request.license["terms_status"] != "effective":
        failures.append(
            f"license terms are {request.license['terms_status']!r}; an unverified/pending license fails"
        )
    expected_binding = {
        "dataset_sha256": products.dataset_sha256,
        "source_lock_sha256": products.source_lock_sha256,
        "sample_map_sha256": products.digests["sample_map.tsv"],
        "normalized_panel_sha256": products.digests["normalized_panel.tsv"],
        "panel_sha256": lock["panel"]["sha256"],
    }
    for name, expected in expected_binding.items():
        if request.data_binding[name] != expected:
            failures.append(f"request data binding {name} is stale or foreign")
    evidence = lock["evidence"]
    if products.real_data:
        if evidence.get("sha256") != EVIDENCE_SHA256:
            failures.append("the local evidence SHA-256 does not match the frozen pin")
        if evidence.get("bytes") != EVIDENCE_BYTES:
            failures.append("the local evidence byte count does not match the frozen pin")
        if evidence.get("file_name") != EVIDENCE_FILE_NAME:
            failures.append("the local evidence file name does not match the frozen pin")
        if evidence.get("evidence_id") != EVIDENCE_ID:
            failures.append("the local evidence identity does not match the frozen pin")
    else:
        if evidence.get("kind") != "synthetic":
            failures.append("a synthetic product must declare synthetic evidence")
        if evidence.get("path") is not None:
            failures.append("a synthetic product must not carry a local evidence path")
    status = TestStatus.FAIL if failures else TestStatus.PASS
    digest = stable_digest(
        {
            "dataset_sha256": products.dataset_sha256,
            "source_lock_sha256": products.source_lock_sha256,
            "license": _plain(license_record),
            "request_license": _plain(request.license),
            "data_binding": _plain(request.data_binding),
            "data_files": len(lock["data_files"]),
        }
    )
    return _make_check(
        "BYTES_LICENSE",
        status,
        {
            "license_id": license_record.get("id"),
            "real_data": products.real_data,
            "data_files": len(lock["data_files"]),
            "binding_mismatches": [item for item in failures if "binding" in item],
            "issues": failures,
        },
        required,
        evidence_digest=digest,
        blocker="; ".join(failures),
        remedy=(
            "Verify the file-level license and the frozen byte/digest pins, and re-issue the "
            "reviewed request against the current K-1 product digests."
        ),
    )


def _check_context_no_stitch(inputs: RelativeAdmissionInputs) -> RelativeCheck:
    products = inputs.products
    request = inputs.request
    lock = products.source_lock
    context = lock["context"]
    required = {
        "single_study": True,
        "single_cell_line": True,
        "single_enrichment_method": True,
        "single_recorded_stimulus": STIMULUS,
        "cross_study_stitching": False,
        "request_matches_frozen_context": True,
    }
    failures: list[str] = []
    sample_contexts = {
        (
            row["study"],
            row["cell_line"],
            row["enrichment_method"],
            row["enrichment_fraction"],
            row["stimulus"],
            round(row["dose_ng_per_ml"], 6),
        )
        for row in products.sample_rows
    }
    if len(sample_contexts) != 1:
        failures.append("the sample map stitches more than one study/cell-line/enrichment context")
        (study, cell_line, method, fraction, stimulus, dose) = next(iter(sample_contexts))
    else:
        (study, cell_line, method, fraction, stimulus, dose) = next(iter(sample_contexts))
    study_id = lock["study"]["study_id"]
    if study != study_id:
        failures.append("the sample study differs from the source-lock study")
    if request.study_context["study_id"] != study_id:
        failures.append("the reviewed request binds a different study")
    for actual, expected, name in (
        (cell_line, context["cell_line"], "cell_line"),
        (method, context["enrichment_method"], "enrichment_method"),
        (fraction, context["enrichment_fraction"], "enrichment_fraction"),
        (stimulus, context["stimulus"], "stimulus"),
    ):
        if actual != expected:
            failures.append(f"the sample map {name} differs from the source lock")
    if not _close(dose, float(context["dose_ng_per_ml"])):
        failures.append("the sample map EGF dose differs from the source lock")
    request_context = request.study_context
    for name in ("cell_line", "enrichment_method", "stimulus"):
        if request_context[name] != context[name]:
            failures.append(f"the reviewed request {name} differs from the frozen context")
    if not _close(float(request_context["dose_ng_per_ml"]), float(context["dose_ng_per_ml"])):
        failures.append("the reviewed request EGF dose differs from the frozen context")
    if context.get("cross_study_stitching") is not False:
        failures.append("the source lock does not forbid cross-study stitching")
    if lock["study"]["study_id"] != request.dataset_id:
        failures.append("the reviewed request dataset id differs from the K-1 study")
    if products.real_data:
        if cell_line != CELL_LINE:
            failures.append("a real relative request must use the frozen HeLa context")
        if method != ENRICHMENT_METHOD:
            failures.append("a real relative request must use the frozen pTyr enrichment method")
        if stimulus != STIMULUS:
            failures.append("a real relative request must use the frozen EGF stimulus")
        if not _close(dose, DOSE_NG_PER_ML):
            failures.append("a real relative request must use the frozen EGF dose")
    status = TestStatus.FAIL if failures else TestStatus.PASS
    digest = stable_digest(
        {
            "study_id": study_id,
            "cell_line": cell_line,
            "enrichment_method": method,
            "enrichment_fraction": fraction,
            "stimulus": stimulus,
            "dose_ng_per_ml": context["dose_ng_per_ml"],
            "cross_study_stitching": context.get("cross_study_stitching"),
        }
    )
    return _make_check(
        "CONTEXT_NO_STITCH",
        status,
        {
            "study_id": study_id,
            "cell_line": cell_line,
            "enrichment_method": method,
            "stimulus": stimulus,
            "samples": len(products.sample_rows),
            "issues": failures,
        },
        required,
        evidence_digest=digest,
        blocker="; ".join(failures),
        remedy=(
            "Use one study, one cell line and one primary enrichment method, and note explicitly "
            "which source was actually kept in the archive; unapproved stitching fails."
        ),
    )


def _check_time(inputs: RelativeAdmissionInputs) -> RelativeCheck:
    products = inputs.products
    request = inputs.request
    window = request.time_window
    required = {
        "time_unit": "min",
        "origin": "stimulation_start",
        "time_points_min": list(TIME_POINTS_MIN),
        "min_time_points": len(TIME_POINTS_MIN),
        "zero_min_is_untreated": True,
        "baseline_at_origin": True,
    }
    failures: list[str] = []
    untestable: list[str] = []
    if window["unit"] != "min":
        failures.append(f"the request time unit {window['unit']!r} is not the frozen 'min' unit")
    if window["origin"] != "stimulation_start":
        failures.append(f"the request time origin {window['origin']!r} is not the stimulation start")
    if not _close(window["start"], float(TIME_POINTS_MIN[0])):
        failures.append("the request window start does not match the 0 min baseline")
    if not _close(window["end"], float(TIME_POINTS_MIN[-1])):
        failures.append("the request window end does not match the 15 min endpoint")
    if window["min_time_points"] != len(TIME_POINTS_MIN):
        failures.append("the request does not require the full frozen time grid")
    times = sorted({row["time_min"] for row in products.sample_rows})
    if tuple(times) != tuple(TIME_POINTS_MIN):
        failures.append(f"the K-1 product time grid {times} differs from {list(TIME_POINTS_MIN)}")
    for replicate in REPLICATES:
        replicate_times = sorted(
            row["time_min"] for row in products.sample_rows if row["replicate"] == replicate
        )
        if tuple(replicate_times) != tuple(TIME_POINTS_MIN):
            failures.append(f"replicate {replicate} does not cover the frozen time grid")
    baseline = products.qc_manifest["baseline"]
    if baseline.get("origin_time_min") != TIME_POINTS_MIN[0]:
        failures.append("the K-1 baseline origin is not the 0 min untreated condition")
    if baseline.get("origin_condition") != CONDITION_BY_TIME_MIN[0]:
        failures.append("the K-1 baseline origin condition is not untreated")
    for row in products.sample_rows:
        if row["time_min"] == TIME_POINTS_MIN[0] and row["condition"] != CONDITION_BY_TIME_MIN[0]:
            failures.append("a 0 min sample is not the untreated baseline")
            break
        if row["time_min"] != TIME_POINTS_MIN[0] and row["condition"] == CONDITION_BY_TIME_MIN[0]:
            failures.append("an untreated condition appears after the 0 min baseline")
            break
    if not products.sample_rows:  # pragma: no cover - products validation
        untestable.append("no samples")
    status = TestStatus.FAIL if failures else (TestStatus.NOT_TESTABLE if untestable else TestStatus.PASS)
    digest = stable_digest(
        {
            "time_points_min": list(TIME_POINTS_MIN),
            "window": _plain(window),
            "baseline": {
                "origin_time_min": baseline.get("origin_time_min"),
                "origin_condition": baseline.get("origin_condition"),
                "strategy": baseline.get("strategy"),
            },
        }
    )
    reasons = failures + untestable
    return _make_check(
        "TIME",
        status,
        {
            "time_points_min": list(TIME_POINTS_MIN),
            "samples": len(products.sample_rows),
            "time_unit": window["unit"],
            "origin": window["origin"],
            "issues": reasons,
        },
        required,
        evidence_digest=digest,
        blocker="; ".join(reasons),
        remedy=(
            "Declare and verify the physical minute-scale sampling grid with a 0 min untreated "
            "baseline and one baseline per replicate; a relative request cannot use an unverified clock."
        ),
    )


def _check_intervention(inputs: RelativeAdmissionInputs) -> RelativeCheck:
    products = inputs.products
    request = inputs.request
    context = products.source_lock["context"]
    required = {
        "single_recorded_intervention": "EGF input_event",
        "dose_unit": "ng/mL",
        "no_unrecorded_arms": True,
    }
    failures: list[str] = []
    interventions = tuple(request.interventions)
    if len(interventions) != 1:
        failures.append(
            f"the reviewed request records {len(interventions)} interventions; the relative stage admits "
            "exactly one recorded EGF input"
        )
    for entry in interventions:
        if entry["kind"] != "input_event":
            failures.append(f"intervention {entry['intervention_id']} is not an input_event")
        if entry["target"] != "EGF":
            failures.append(f"intervention {entry['intervention_id']} does not target EGF")
        if entry["dose_unit"] != "ng/mL":
            failures.append(f"intervention {entry['intervention_id']} dose unit is not ng/mL")
        if entry["role"] != "stimulation":
            failures.append(f"intervention {entry['intervention_id']} is not the stimulation arm")
        if not _close(float(entry["dose_value"]), float(context["dose_ng_per_ml"])):
            failures.append(f"intervention {entry['intervention_id']} dose differs from the source lock")
    if context.get("stimulus") != STIMULUS:
        failures.append("the K-1 source lock does not record the EGF stimulus")
    if not _close(float(context["dose_ng_per_ml"]), DOSE_NG_PER_ML):
        failures.append("the K-1 source lock does not record the frozen 160 ng/mL EGF dose")
    conditions = {row["condition"] for row in products.sample_rows}
    if conditions != set(CONDITION_BY_TIME_MIN.values()):
        failures.append("the sample map contains an undeclared treatment condition")
    status = TestStatus.FAIL if failures else TestStatus.PASS
    digest = stable_digest(
        {
            "interventions": [_plain(item) for item in interventions],
            "stimulus": context.get("stimulus"),
            "dose_ng_per_ml": context.get("dose_ng_per_ml"),
            "conditions": sorted(conditions),
        }
    )
    return _make_check(
        "INTERVENTION",
        status,
        {
            "interventions": [
                {
                    "intervention_id": entry["intervention_id"],
                    "kind": entry["kind"],
                    "target": entry["target"],
                    "dose_ng_per_ml": entry["dose_value"],
                }
                for entry in interventions
            ],
            "stimulus": context.get("stimulus"),
            "conditions": sorted(conditions),
            "issues": failures,
        },
        required,
        evidence_digest=digest,
        blocker="; ".join(failures),
        remedy=(
            "Record exactly the EGF input intervention with its dose and unit; the relative branch "
            "cannot absorb chemical/genetic arms or an unrecorded stimulus."
        ),
    )


def _check_replicates(inputs: RelativeAdmissionInputs) -> RelativeCheck:
    products = inputs.products
    samples = products.sample_by_key
    required = {
        "time_points": len(TIME_POINTS_MIN),
        "replicates": len(REPLICATES),
        "samples": len(TIME_POINTS_MIN) * len(REPLICATES),
        "independent_units_per_time": len(REPLICATES),
        "technical_replicates_separate": True,
    }
    failures: list[str] = []
    untestable: list[str] = []
    sample_keys = products.sample_keys
    if len(sample_keys) != len(TIME_POINTS_MIN) * len(REPLICATES):
        failures.append("the sample map is not the frozen 5 x 6 grid")
    for replicate in REPLICATES:
        replicate_times = sorted(row["time_min"] for row in products.sample_rows if row["replicate"] == replicate)
        if tuple(replicate_times) != tuple(TIME_POINTS_MIN):
            failures.append(f"replicate {replicate} does not contribute one sample per time point")
    section = inputs.evidence.replicate_structure
    cultures: Mapping[str, str] = {}
    technical: Mapping[str, Any] = {}
    if section is None:
        untestable.append("no replicate-structure evidence; independent units and technical replicates are unknown")
    else:
        cultures = section["sample_to_culture"]
        technical = section["technical_groups"]
        if set(cultures) != set(sample_keys):
            failures.append("the culture mapping does not cover exactly the K-1 samples")
        grouped: dict[str, list[str]] = {}
        for sample_key, culture in cultures.items():
            grouped.setdefault(culture, []).append(sample_key)
        if len(grouped) != len(REPLICATES):
            failures.append(
                f"{len(grouped)} independent culture units declared; the frozen design requires {len(REPLICATES)}"
            )
        for culture, members in sorted(grouped.items()):
            member_times = tuple(sorted(samples[item]["time_min"] for item in members))
            if member_times != tuple(TIME_POINTS_MIN):
                failures.append(f"culture {culture} does not cover the frozen time grid")
            replicates = {samples[item]["replicate"] for item in members}
            if len(replicates) != 1:
                failures.append(f"culture {culture} mixes biological replicate labels")
        declared_technical = section["declared_technical_replicates"]
        if declared_technical != len(technical):
            failures.append("the declared technical-replicate count differs from the technical-group map")
        for group_id, members in sorted(technical.items()):
            if not set(members) <= set(sample_keys):
                failures.append(f"technical group {group_id} references undeclared samples")
                continue
            group_cultures = {cultures.get(item) for item in members}
            group_times = {samples[item]["time_min"] for item in members}
            if len(group_cultures) != 1:
                failures.append(f"technical group {group_id} spans independent cultures")
            if len(group_times) != 1:
                failures.append(f"technical group {group_id} spans sampling times")
        raw_grid = section["raw_grid"]
        if tuple(raw_grid["time_points_min"]) != tuple(TIME_POINTS_MIN):
            failures.append("the raw replicate grid time points differ from the frozen grid")
        if tuple(raw_grid["replicates"]) != tuple(REPLICATES):
            failures.append("the raw replicate grid replicates differ from the frozen grid")
        if raw_grid["samples"] != len(sample_keys):
            failures.append("the raw replicate grid sample count is wrong")
        treated_times = [time_min for time_min in TIME_POINTS_MIN if time_min > 0]
        for time_min in treated_times:
            independent = {
                cultures[item]
                for item in sample_keys
                if samples[item]["time_min"] == time_min
            }
            if len(independent) != len(REPLICATES):
                failures.append(
                    f"time {time_min} has {len(independent)} independent culture units; {len(REPLICATES)} are required"
                )
    status = TestStatus.FAIL if failures else (TestStatus.NOT_TESTABLE if untestable else TestStatus.PASS)
    reasons = failures + untestable
    digest = stable_digest(
        {
            "samples": len(sample_keys),
            "grid": [list(TIME_POINTS_MIN), list(REPLICATES)],
            "cultures": sorted(set(cultures.values())),
            "technical_groups": sorted(technical),
        }
    )
    return _make_check(
        "REPLICATES",
        status,
        {
            "samples": len(sample_keys),
            "replicate_labels": len(REPLICATES),
            "culture_units": len(set(cultures.values())),
            "technical_groups": len(technical),
            "issues": reasons,
        },
        required,
        evidence_digest=digest,
        blocker="; ".join(reasons),
        remedy=(
            "Declare the five-time-point grid per independent culture and list technical replicates "
            "separately; unknown or conflicting replicate relationships cannot support a holdout."
        ),
    )


# ---------------------------------------------------------------------------
# CALIBRATION=RELATIVE_ONLY sub-checks


def _subcheck_matched_untreated(inputs: RelativeAdmissionInputs) -> CalibrationSubcheck:
    section = inputs.evidence.matched_untreated
    required = {
        "matched_untreated_baseline": True,
        "declared_baseline_groups": True,
        "per_site_control_counts": True,
        "required_sites_fully_matched": True,
    }
    if section is None:
        return _make_subcheck(
            "MATCHED_UNTREATED",
            TestStatus.NOT_TESTABLE,
            {"evidence": "missing"},
            required,
            evidence_digest=stable_digest({"section": "matched_untreated", "present": False}),
            blocker="no matched-untreated evidence section",
            remedy=(
                "Declare the baseline group ids, control raw keys, matching conditions and per-site "
                "available-control counts for the K-1 sample map."
            ),
        )
    products = inputs.products
    samples = products.sample_by_key
    cells = _cells(products)
    sample_keys = products.sample_keys
    untreated = sorted(key for key in sample_keys if samples[key]["time_min"] == 0)
    treated = sorted(key for key in sample_keys if samples[key]["time_min"] > 0)
    failures: list[str] = []
    if sorted(section["control_raw_keys"]) != untreated:
        failures.append("the declared control raw keys differ from the K-1 untreated sample keys")
    expected_conditions = list(products.qc_manifest["baseline"]["matched_on"])
    if list(section["matched_conditions"]) != expected_conditions:
        failures.append("the declared matching conditions differ from the K-1 baseline matching")
    if section["baseline_group_ids"] == []:
        failures.append("no baseline group id declared")
    expected_per_site: dict[str, Any] = {}
    for site_id in products.panel_site_ids:
        k1_key = _k1_site_key(site_id)
        available = sum(
            1 for key in untreated if cells[(k1_key, key)]["status"] == STATUS_OBSERVED
        )
        unmatched = sorted(
            key
            for key in treated
            if cells[(k1_key, key)]["relative_status"] == RELATIVE_BASELINE_MISSING
        )
        expected_per_site[site_id] = {"available_controls": available, "unmatched_treated": unmatched}
    if set(section["per_site"]) != set(products.panel_site_ids):
        failures.append("the per-site control summary does not cover exactly the K-1 panel sites")
    else:
        for site_id in products.panel_site_ids:
            actual = section["per_site"][site_id]
            expected = expected_per_site[site_id]
            if actual["available_controls"] != expected["available_controls"]:
                failures.append(
                    f"{site_id}: declared available controls {actual['available_controls']} differ "
                    f"from the K-1 panel ({expected['available_controls']})"
                )
            if sorted(actual["unmatched_treated"]) != expected["unmatched_treated"]:
                failures.append(f"{site_id}: declared unmatched treated samples differ from K-1")
    matched_cells = sum(
        1
        for key in treated
        for site_id in products.panel_site_ids
        if cells[(_k1_site_key(site_id), key)]["relative_status"] == RELATIVE_OBSERVED
    )
    unmatched_cells = sum(
        1
        for key in treated
        for site_id in products.panel_site_ids
        if cells[(_k1_site_key(site_id), key)]["relative_status"] == RELATIVE_BASELINE_MISSING
    )
    summary = section["summary"]
    if summary["matched_cells"] != matched_cells:
        failures.append("the declared matched-cell count differs from the K-1 relative panel")
    if summary["unmatched_cells"] != unmatched_cells:
        failures.append("the declared unmatched-cell count differs from the K-1 relative panel")
    required_site_ids = REQUIRED_PANEL_SITE_IDS
    complete = all(
        not expected_per_site[site_id]["unmatched_treated"]
        and expected_per_site[site_id]["available_controls"] >= MIN_REQUIRED_OBSERVATIONS_PER_CONDITION
        for site_id in required_site_ids
    )
    if summary["required_sites_complete"] is not complete:
        failures.append("the declared required-site completeness differs from the K-1 products")
    if not complete:
        failures.append("a required panel site lacks a matched untreated control for some treated sample")
    status = TestStatus.FAIL if failures else TestStatus.PASS
    digest = stable_digest(
        {
            "control_raw_keys": list(section["control_raw_keys"]),
            "matched_conditions": list(section["matched_conditions"]),
            "per_site": _plain(section["per_site"]),
            "summary": _plain(summary),
        }
    )
    return _make_subcheck(
        "MATCHED_UNTREATED",
        status,
        {
            "controls": len(untreated),
            "treated": len(treated),
            "matched_cells": matched_cells,
            "unmatched_cells": unmatched_cells,
            "required_sites_complete": complete,
            "issues": failures,
        },
        required,
        evidence_digest=digest,
        blocker="; ".join(failures),
        remedy=(
            "Declare the exact matched untreated controls and per-site control counts and bind them "
            "to the K-1 sample map; a required site without a matched control fails the request."
        ),
    )


def _subcheck_normalization(inputs: RelativeAdmissionInputs) -> CalibrationSubcheck:
    section = inputs.evidence.normalization_protocol
    products = inputs.products
    required = {
        "transform_version": NORMALIZATION_TRANSFORM_VERSION,
        "order": list(NORMALIZATION_TRANSFORM_ORDER),
        "intensity_column": "intensity",
        "intensity_unit": INTENSITY_UNIT,
        "total_protein_strategy": TOTAL_PROTEIN_STRATEGY,
        "fold_fit_strategy": FOLD_FIT_STRATEGY,
        "mapping_file_sha256": products.source_lock["panel"]["sha256"],
        "replay_output_sha256": products.digests["normalized_panel.tsv"],
        "second_normalization_applied": False,
        "protein_adjusted": False,
    }
    if section is None:
        return _make_subcheck(
            "NORMALIZATION_PROTOCOL",
            TestStatus.NOT_TESTABLE,
            {"evidence": "missing"},
            required,
            evidence_digest=stable_digest({"section": "normalization_protocol", "present": False}),
            blocker="no normalization-protocol evidence section",
            remedy=(
                "Declare the transform version/order, intensity column/unit, total-protein and "
                "fold-fit strategies, and the mapping/replay digests."
            ),
        )
    failures: list[str] = []
    if section["transform_version"] != NORMALIZATION_TRANSFORM_VERSION:
        failures.append("the transform version differs from the frozen normalization protocol")
    if list(section["order"]) != list(NORMALIZATION_TRANSFORM_ORDER):
        failures.append("the transform order differs from the frozen normalization protocol")
    if section["intensity_column"] != "intensity":
        failures.append("the intensity column is not the frozen K-1 input column")
    if section["intensity_unit"] != INTENSITY_UNIT:
        failures.append("the intensity unit differs from the frozen author relative-intensity unit")
    if section["total_protein_strategy"] != TOTAL_PROTEIN_STRATEGY:
        failures.append("the total-protein strategy claims an adjustment the relative branch cannot support")
    if section["fold_fit_strategy"] != FOLD_FIT_STRATEGY:
        failures.append("the fold-fit strategy is not the frozen train-fold locked reference")
    if section["mapping_file_sha256"] != products.source_lock["panel"]["sha256"]:
        failures.append("the panel mapping digest differs from the K-1 source lock")
    if section["replay_output_sha256"] != products.digests["normalized_panel.tsv"]:
        failures.append("the replay output digest differs from the K-1 normalized panel")
    if section["second_normalization_applied"] is not False:
        failures.append("a second global normalization is claimed; the K-1 author normalization is preserved")
    qc_normalization = products.qc_manifest["normalization"]
    if qc_normalization.get("protocol") != NORMALIZATION_PROTOCOL:
        failures.append("the K-1 normalization protocol is not the frozen one")
    if qc_normalization.get("second_global_median_correction_applied") is not False:
        failures.append("the K-1 products claim a second global median correction")
    if products.source_lock["preprocessing"].get("protein_adjusted") is not False:
        failures.append("the K-1 products claim protein adjustment")
    status = TestStatus.FAIL if failures else TestStatus.PASS
    digest = stable_digest(_plain(section))
    return _make_subcheck(
        "NORMALIZATION_PROTOCOL",
        status,
        {
            "transform_version": section["transform_version"],
            "order": list(section["order"]),
            "intensity_column": section["intensity_column"],
            "intensity_unit": section["intensity_unit"],
            "mapping_file_sha256": section["mapping_file_sha256"],
            "replay_output_sha256": section["replay_output_sha256"],
            "issues": failures,
        },
        required,
        evidence_digest=digest,
        blocker="; ".join(failures),
        remedy=(
            "Declare and replay the frozen transform order and digests; no second normalization, "
            "batch correction or protein adjustment may be claimed for the relative release."
        ),
    )


def _linear_metrics(
    levels: Sequence[Mapping[str, Any]],
) -> tuple[float, float, float] | None:
    points: list[tuple[float, float]] = []
    cvs: list[float] = []
    for level in levels:
        input_value = float(level["log2_relative_input"])
        readings = [float(item) for item in level["readings"]]
        points.extend((input_value, reading) for reading in readings)
        intensities = [2.0**reading for reading in readings]
        mean = sum(intensities) / len(intensities)
        if mean <= 0.0:
            return None
        cvs.append(statistics.pstdev(intensities) / mean)
    if len({point[0] for point in points}) < 2:
        return None
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    sxx = sum((value - mean_x) ** 2 for value in xs)
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in points)
    if sxx <= 0.0:
        return None
    slope = sxy / sxx
    intercept = mean_y - slope * mean_x
    squared = sum((y - (slope * x + intercept)) ** 2 for x, y in points)
    total = sum((y - mean_y) ** 2 for y in ys)
    if total <= 0.0:
        r_squared = 1.0 if squared <= 0.0 else 0.0
    else:
        r_squared = 1.0 - squared / total
    return slope, r_squared, max(cvs)


def _subcheck_linear_range(inputs: RelativeAdmissionInputs) -> CalibrationSubcheck:
    section = inputs.evidence.linear_range_qc
    products = inputs.products
    required = {
        "threshold_version": LINEAR_RANGE_THRESHOLD_VERSION,
        "thresholds": dict(LINEAR_RANGE_THRESHOLDS),
        "required_sites": list(REQUIRED_PANEL_SITE_IDS),
        "per_input_series_or_reviewed_proxy": True,
        "in_range_mask_declared_and_recomputed": True,
        "min_required_observations_per_condition": MIN_REQUIRED_OBSERVATIONS_PER_CONDITION,
    }
    if section is None:
        return _make_subcheck(
            "LINEAR_RANGE_QC",
            TestStatus.NOT_TESTABLE,
            {"evidence": "missing", "k1_status": products.qc_manifest["linear_range_qc"]["status"]},
            required,
            evidence_digest=stable_digest({"section": "linear_range_qc", "present": False}),
            blocker=(
                "no per-input linearity evidence: the K-1 author-processed table cannot verify the "
                "panel response range, so CALIBRATION=RELATIVE_ONLY is NO_GO by design"
            ),
            remedy=(
                "Obtain reviewed per-input peptide intensity series (or an approved matched proxy) for "
                "every required panel site and re-run the frozen linear-range thresholds."
            ),
        )
    failures: list[str] = []
    untestable: list[str] = []
    numeric: list[str] = []
    if section["threshold_version"] != LINEAR_RANGE_THRESHOLD_VERSION:
        failures.append("the linear-range threshold version differs from the frozen thresholds")
    sites = section["sites"]
    by_site = {entry["site_key"]: entry for entry in sites}
    if len(by_site) != len(sites):
        failures.append("the linear-range evidence repeats a panel site")
    ledger: list[Mapping[str, Any]] = section["out_of_range_ledger"]
    ledger_pairs: list[tuple[str, str]] = []
    for entry in ledger:
        site_key = entry["site_key"]
        sample_key = entry["sample_key"]
        if site_key not in set(products.panel_site_ids):
            failures.append(f"the out-of-range ledger references an undeclared site {site_key}")
        if sample_key not in set(products.sample_keys):
            failures.append(f"the out-of-range ledger references an undeclared sample {sample_key}")
        if entry["disposition"] != OUT_OF_RANGE_DISPOSITION:
            failures.append("the out-of-range ledger uses an undeclared disposition")
        ledger_pairs.append((site_key, sample_key))
    if len(set(ledger_pairs)) != len(ledger_pairs):
        failures.append("the out-of-range ledger repeats a site/sample pair")
    expected_mask = _linear_mask_digest([[site, sample] for site, sample in ledger_pairs])
    if section["in_range_mask_sha256"] != expected_mask:
        failures.append("the declared in-range mask digest differs from the recomputed ledger mask")
    ledger_set = set(ledger_pairs)
    cells = _cells(products)
    site_metrics: dict[str, Any] = {}
    thresholds = LINEAR_RANGE_THRESHOLDS
    required_site_ids = set(REQUIRED_PANEL_SITE_IDS)
    for site_id in products.panel_site_ids:
        k1_key = _k1_site_key(site_id)
        entry = by_site.get(site_id)
        is_required = site_id in required_site_ids
        if entry is None:
            if is_required:
                untestable.append(f"{site_id}: no per-input linearity evidence for a required site")
            continue
        if entry["source_kind"] not in LINEAR_SOURCE_KINDS:
            failures.append(f"{site_id}: undeclared linearity source kind {entry['source_kind']!r}")
        if entry["source_kind"] == "reviewed_proxy" and not entry["proxy_ref"]:
            failures.append(f"{site_id}: a reviewed proxy must declare its proxy reference")
        levels = entry["levels"]
        if len(levels) < thresholds["min_input_levels"]:
            untestable.append(f"{site_id}: only {len(levels)} input levels; at least three are required")
            continue
        if any(len(level["readings"]) < thresholds["min_readings_per_level"] for level in levels):
            untestable.append(f"{site_id}: an input level has fewer than two readings")
            continue
        input_values = [float(level["log2_relative_input"]) for level in levels]
        if len(set(input_values)) != len(input_values) or sorted(input_values) != input_values:
            failures.append(f"{site_id}: the input levels are not strictly increasing and unique")
        expected_range = [min(input_values), max(input_values)]
        if not (
            _close(entry["input_range"][0], expected_range[0])
            and _close(entry["input_range"][1], expected_range[1])
        ):
            failures.append(f"{site_id}: the declared input range differs from the measured levels")
        metrics = _linear_metrics(levels)
        if metrics is None:
            numeric.append(f"{site_id}: the linear metrics are numerically unresolved")
            continue
        slope, r_squared, max_cv = metrics
        if not all(math.isfinite(item) for item in (slope, r_squared, max_cv)):
            numeric.append(f"{site_id}: the linear metrics are not finite")
            continue
        site_metrics[site_id] = {
            "source_kind": entry["source_kind"],
            "levels": len(levels),
            "slope": round(slope, 6),
            "r_squared": round(r_squared, 6),
            "max_within_level_cv": round(max_cv, 6),
            "input_range": entry["input_range"],
            "required": is_required,
        }
        site_issues: list[str] = []
        if not thresholds["slope_low"] <= slope <= thresholds["slope_high"]:
            site_issues.append(f"slope {slope:.4f} outside [{thresholds['slope_low']}, {thresholds['slope_high']}]")
        if r_squared < thresholds["min_r_squared"]:
            site_issues.append(f"R2 {r_squared:.4f} below {thresholds['min_r_squared']}")
        if max_cv > thresholds["max_within_level_cv"]:
            site_issues.append(f"within-level CV {max_cv:.4f} above {thresholds['max_within_level_cv']}")
        outside: list[str] = []
        for sample_key in products.sample_keys:
            row = cells[(k1_key, sample_key)]
            value = row["relative_log2"]
            if value is None:
                continue
            if not (entry["input_range"][0] - 1e-9 <= value <= entry["input_range"][1] + 1e-9):
                if (site_id, sample_key) not in ledger_set:
                    outside.append(sample_key)
        if outside:
            site_issues.append(
                f"{len(outside)} observed relative value(s) outside the evidence input range are not excluded"
            )
        for time_min in TIME_POINTS_MIN:
            in_range = sum(
                1
                for sample_key in products.sample_keys
                if cells[(k1_key, sample_key)]["time_min"] == time_min
                and cells[(k1_key, sample_key)]["relative_status"] == RELATIVE_OBSERVED
                and (site_id, sample_key) not in ledger_set
            )
            if in_range < MIN_REQUIRED_OBSERVATIONS_PER_CONDITION:
                site_issues.append(
                    f"time {time_min}: only {in_range} in-range observations "
                    f"(need >= {MIN_REQUIRED_OBSERVATIONS_PER_CONDITION})"
                )
        if site_issues:
            if is_required:
                failures.extend(f"{site_id}: {issue}" for issue in site_issues)
            else:
                site_metrics[site_id]["auxiliary_issues"] = site_issues
    if failures:
        status = TestStatus.FAIL
    elif numeric:
        status = TestStatus.NUMERICALLY_UNRESOLVED
    elif untestable:
        status = TestStatus.NOT_TESTABLE
    else:
        status = TestStatus.PASS
    reasons = failures + numeric + untestable
    digest = stable_digest(
        {
            "threshold_version": section["threshold_version"],
            "thresholds": dict(thresholds),
            "sites": site_metrics,
            "in_range_mask_sha256": section["in_range_mask_sha256"],
            "excluded": sorted([site, sample] for site, sample in ledger_pairs),
        }
    )
    return _make_subcheck(
        "LINEAR_RANGE_QC",
        status,
        {
            "threshold_version": section["threshold_version"],
            "required_sites": len(REQUIRED_PANEL_SITE_IDS),
            "sites_with_evidence": len(by_site),
            "metrics": site_metrics,
            "excluded_pairs": len(ledger_pairs),
            "issues": reasons,
        },
        required,
        evidence_digest=digest,
        blocker="; ".join(reasons),
        remedy=(
            "Supply reviewed per-input (or approved proxy) intensity series for every required panel "
            "site whose frozen slope/R2/CV/range thresholds and in-range mask all pass; K-1 cannot "
            "substitute a line-count curve for panel linearity."
        ),
    )


def _subcheck_replicate_structure(inputs: RelativeAdmissionInputs) -> CalibrationSubcheck:
    section = inputs.evidence.replicate_structure
    products = inputs.products
    required = {
        "sample_to_culture_and_batch_mapping": True,
        "raw_grid": [list(TIME_POINTS_MIN), list(REPLICATES)],
        "splits": list(SPLITS),
        "frozen_split_plan": True,
        "no_shared_unit_across_train_and_replicate_holdout": True,
        "declared_cross_fold_dependencies": True,
    }
    if section is None:
        return _make_subcheck(
            "REPLICATE_STRUCTURE",
            TestStatus.NOT_TESTABLE,
            {"evidence": "missing"},
            required,
            evidence_digest=stable_digest({"section": "replicate_structure", "present": False}),
            blocker="no replicate-structure evidence section",
            remedy=(
                "Declare the sample -> culture/batch/technical mapping, the raw 5 x 6 grid, the "
                "replicate/time holdout plan and every shared-dependency block."
            ),
        )
    samples = products.sample_by_key
    sample_keys = products.sample_keys
    failures: list[str] = []
    sample_to_culture = section["sample_to_culture"]
    sample_to_batch = section["sample_to_batch"]
    if set(sample_to_culture) != set(sample_keys):
        failures.append("the culture mapping does not cover exactly the K-1 samples")
    if set(sample_to_batch) != set(sample_keys):
        failures.append("the batch mapping does not cover exactly the K-1 samples")
    raw_grid = section["raw_grid"]
    if tuple(raw_grid["time_points_min"]) != tuple(TIME_POINTS_MIN):
        failures.append("the raw replicate grid time points differ from the frozen grid")
    if tuple(raw_grid["replicates"]) != tuple(REPLICATES):
        failures.append("the raw replicate grid replicates differ from the frozen grid")
    if raw_grid["samples"] != len(sample_keys):
        failures.append("the raw replicate grid sample count is wrong")
    split_by_sample: dict[str, str] = {}
    for split_name in SPLITS:
        for sample_key in section["splits"][split_name]:
            if sample_key not in samples:
                failures.append(f"the split plan references an undeclared sample {sample_key}")
                continue
            if sample_key in split_by_sample:
                failures.append("the split plan assigns a sample to more than one fold")
                continue
            split_by_sample[sample_key] = split_name
    if set(split_by_sample) != set(sample_keys):
        failures.append("the split plan is not a complete partition of the K-1 samples")
    prereg = inputs.preregistration
    for split_name in SPLITS:
        if tuple(section["splits"][split_name]) != tuple(prereg.splits[split_name]):
            failures.append(f"the {split_name} split differs from the frozen preregistration")
    time_holdout = set(section["splits"]["time_holdout"])
    replicate_holdout = set(section["splits"]["replicate_holdout"])
    train = set(section["splits"]["train"])
    if not time_holdout:
        failures.append("the time holdout is empty")
    if any(samples[key]["time_min"] != TIME_POINTS_MIN[-1] for key in time_holdout):
        failures.append("the time holdout is not the whole frozen 15 min block")
    if any(samples[key]["time_min"] == TIME_POINTS_MIN[0] for key in replicate_holdout):
        failures.append("the replicate holdout includes an untreated baseline sample")
    if any(samples[key]["time_min"] == TIME_POINTS_MIN[-1] for key in replicate_holdout):
        failures.append("the replicate holdout mixes the time holdout block")
    selected = {samples[key]["replicate"] for key in replicate_holdout}
    if len(selected) != REPLICATE_HOLDOUT_COUNT:
        failures.append(
            f"the replicate holdout uses {len(selected)} replicates; {REPLICATE_HOLDOUT_COUNT} are required"
        )
    expected_times = set(TIME_POINTS_MIN) - {TIME_POINTS_MIN[0], TIME_POINTS_MIN[-1]}
    for replicate in sorted(selected):
        actual_times = {
            samples[key]["time_min"] for key in replicate_holdout if samples[key]["replicate"] == replicate
        }
        if actual_times != expected_times:
            failures.append(f"replicate {replicate} holdout does not cover the treated non-endpoint times")
    if any(samples[key]["time_min"] == TIME_POINTS_MIN[-1] for key in train):
        failures.append("the training fold contains a 15 min time-holdout sample")
    technical = section["technical_groups"]
    for group_id, members in sorted(technical.items()):
        group_cultures = {sample_to_culture.get(item) for item in members}
        group_times = {samples[item]["time_min"] for item in members if item in samples}
        if len(group_cultures) != 1:
            failures.append(f"technical group {group_id} spans independent cultures")
        if len(group_times) != 1:
            failures.append(f"technical group {group_id} spans sampling times")
    if split_by_sample and set(sample_to_culture) == set(sample_keys):
        expected_dependencies, leaked = _culture_dependencies(
            products.sample_rows, sample_to_culture, split_by_sample
        )
        if leaked:
            failures.append(
                "shared biological culture(s) cross the train/replicate-holdout boundary: "
                + ", ".join(leaked)
            )
        declared = section["cross_fold_dependencies"]
        declared_by_block = {entry["block_id"]: entry for entry in declared}
        expected_blocks = {f"culture:{culture}" for culture in expected_dependencies}
        if set(declared_by_block) != expected_blocks:
            failures.append("the declared cross-fold dependency blocks differ from the computed ones")
        for culture, (spans, basis) in sorted(expected_dependencies.items()):
            entry = declared_by_block.get(f"culture:{culture}")
            if entry is None:
                continue
            if entry["kind"] != "culture":
                failures.append(f"{culture}: a cross-fold dependency must be declared as a culture block")
            if tuple(entry["spans"]) != tuple(spans):
                failures.append(f"{culture}: the declared dependency spans differ from the computed splits")
            if entry["basis"] != basis:
                failures.append(f"{culture}: the declared dependency basis is not the expected one")
            expected_samples = sorted(
                key for key, value in sample_to_culture.items() if value == culture
            )
            if sorted(entry["samples"]) != expected_samples:
                failures.append(f"{culture}: the declared dependency samples differ from the mapping")
    status = TestStatus.FAIL if failures else TestStatus.PASS
    digest = stable_digest(
        {
            "splits": {name: list(section["splits"][name]) for name in SPLITS},
            "raw_grid": {
                "time_points_min": list(raw_grid["time_points_min"]),
                "replicates": list(raw_grid["replicates"]),
                "samples": raw_grid["samples"],
            },
            "cultures": sorted(set(sample_to_culture.values())),
            "batches": sorted(set(sample_to_batch.values())),
            "technical_groups": sorted(technical),
            "cross_fold_dependencies": [
                {
                    "block_id": entry["block_id"],
                    "spans": list(entry["spans"]),
                    "basis": entry["basis"],
                }
                for entry in section["cross_fold_dependencies"]
            ],
        }
    )
    return _make_subcheck(
        "REPLICATE_STRUCTURE",
        status,
        {
            "splits": {name: len(section["splits"][name]) for name in SPLITS},
            "raw_grid": {
                "time_points_min": list(raw_grid["time_points_min"]),
                "replicates": list(raw_grid["replicates"]),
                "samples": raw_grid["samples"],
            },
            "culture_units": len(set(sample_to_culture.values())),
            "batch_units": len(set(sample_to_batch.values())),
            "technical_groups": len(technical),
            "cross_fold_dependencies": len(section["cross_fold_dependencies"]),
            "issues": failures,
        },
        required,
        evidence_digest=digest,
        blocker="; ".join(failures),
        remedy=(
            "Keep every independent culture and technical replicate inside one fold, freeze the same "
            "split plan as the preregistration, and declare every shared time-holdout dependency."
        ),
    )


def _check_calibration(inputs: RelativeAdmissionInputs) -> RelativeCheck:
    subchecks = (
        _subcheck_matched_untreated(inputs),
        _subcheck_normalization(inputs),
        _subcheck_linear_range(inputs),
        _subcheck_replicate_structure(inputs),
    )
    required = {
        "mode": CALIBRATION_MODE,
        "subchecks": list(CALIBRATION_SUBCHECK_IDS),
        "all_subchecks_pass": True,
        "absolute_anchor_required": False,
    }
    failed = [item for item in subchecks if not item.passed]
    status = (
        TestStatus.PASS
        if not failed
        else _aggregate_status([item.status for item in failed])
    )
    blockers = "; ".join(f"{item.subcheck_id}: {item.blocker}" for item in failed)
    remedies = "; ".join(f"{item.subcheck_id}: {item.remedy}" for item in failed)
    digest = stable_digest(
        {
            "mode": CALIBRATION_MODE,
            "subchecks": [
                {
                    "subcheck_id": item.subcheck_id,
                    "status": item.status.value,
                    "evidence_digest": item.evidence_digest,
                }
                for item in subchecks
            ],
        }
    )
    return _make_check(
        "CALIBRATION",
        status,
        {
            "mode": CALIBRATION_MODE,
            "subchecks": [item.to_dict() for item in subchecks],
            "subcheck_statuses": {item.subcheck_id: item.status.value for item in subchecks},
        },
        required,
        evidence_digest=digest,
        blocker=blockers,
        remedy=(
            "CALIBRATION=RELATIVE_ONLY requires MATCHED_UNTREATED, NORMALIZATION_PROTOCOL, "
            "LINEAR_RANGE_QC and REPLICATE_STRUCTURE to all be PASS: " + remedies
        ),
    )


# ---------------------------------------------------------------------------
# PREREGISTER and EVIDENCE


def _check_preregister(inputs: RelativeAdmissionInputs) -> RelativeCheck:
    products = inputs.products
    prereg = inputs.preregistration
    request = inputs.request
    receipt = inputs.receipt
    network = inputs.network
    required = {
        "target_fit_started_at": None,
        "receipt_binds_registration_request_evidence_approval": True,
        "receipt_after_registration_review_approval": True,
        "products_and_network_bound": True,
        "frozen_k3_split_plan": True,
        "review_status": "reviewed",
    }
    failures: list[str] = []
    if prereg.dataset_sha256 != products.dataset_sha256:
        failures.append("the preregistration binds a different K-1 dataset digest")
    if prereg.sample_map_sha256 != products.digests["sample_map.tsv"]:
        failures.append("the preregistration binds a different K-1 sample map")
    if prereg.panel_sha256 != products.source_lock["panel"]["sha256"]:
        failures.append("the preregistration binds a different K-1 panel")
    if prereg.edge_table_sha256 != network.edge_table_sha256:
        failures.append("the preregistration binds a foreign validation-edge table")
    if prereg.training_view_digest != network.training_view.digest:
        failures.append("the preregistration binds a different masked training view")
    if prereg.evaluation_lock_digest != network.evaluation_lock.digest:
        failures.append("the preregistration binds a different E05 evaluation lock")
    if prereg.hidden_truth_digest != network.hidden_truth_digest:
        failures.append("the preregistration binds a different hidden-truth digest")
    derived_plan = _derived_split_plan(network)
    for split_name in SPLITS:
        if tuple(prereg.splits[split_name]) != tuple(derived_plan[split_name]):
            failures.append(f"the preregistered {split_name} split differs from the frozen K-3 plan")
    derived_keys = {key for values in derived_plan.values() for key in values}
    if derived_keys != set(products.sample_keys):
        failures.append("the frozen K-3 split plan does not cover exactly the K-1 sample keys")
    if tuple(request.panel_site_keys) != tuple(prereg.panel_site_keys):
        failures.append("the reviewed request panel differs from the preregistered panel")
    if tuple(request.candidate_ids) != tuple(prereg.candidates):
        failures.append("the reviewed request candidate family differs from the preregistration")
    for name, expected in (
        ("dataset_sha256", products.dataset_sha256),
        ("source_lock_sha256", products.source_lock_sha256),
        ("sample_map_sha256", products.digests["sample_map.tsv"]),
        ("normalized_panel_sha256", products.digests["normalized_panel.tsv"]),
        ("panel_sha256", products.source_lock["panel"]["sha256"]),
    ):
        if request.data_binding[name] != expected:
            failures.append(f"the reviewed request data binding {name} is stale or foreign")
    expected_evidence = evidence_binding_digest(products, inputs.evidence)
    registered_at = _parse_instant(prereg.registered_at, "/preregistration/registered_at")
    frozen_at = _parse_instant(prereg.frozen_at, "/preregistration/frozen_at")
    reviewed_at = _parse_instant(request.reviewed_at, "/request/reviewed_at")
    approved_at = _parse_instant(request.approved_at, "/request/approved_at")
    if frozen_at > registered_at:
        failures.append("the preregistration was frozen after it was registered")
    if approved_at < reviewed_at:
        failures.append("the approval time precedes the review time")
    if receipt is None:
        failures.append("no controlled start receipt")
    else:
        if receipt.registered_digest != prereg.digest:
            failures.append("the start receipt binds a stale or foreign preregistration digest")
        if receipt.request_digest != request.digest:
            failures.append("the start receipt is replayed for a different reviewed request")
        if receipt.evidence_digest != expected_evidence:
            failures.append("the start receipt binds a different evidence set")
        if receipt.approval_digest != request.approval_digest:
            failures.append("the start receipt binds a different approval digest")
        started_at = _parse_instant(receipt.started_at, "/receipt/started_at")
        aware = {
            value.tzinfo is not None and value.utcoffset() is not None
            for value in (registered_at, frozen_at, reviewed_at, approved_at, started_at)
        }
        if len(aware) > 1:
            failures.append("the registration, review, approval and start times use mixed time zones")
        if started_at <= registered_at:
            failures.append("the start receipt is not later than the preregistration")
        if started_at <= approved_at:
            failures.append("the start receipt is not later than the approval")
        if started_at <= reviewed_at:
            failures.append("the start receipt is not later than the review")
    if prereg.target_fit_started_at is not None:
        failures.append("the preregistration already carries a target-fit start time")
    status = TestStatus.FAIL if failures else TestStatus.PASS
    digest = stable_digest(
        {
            "preregistration_digest": prereg.digest,
            "request_digest": request.digest,
            "approval_digest": request.approval_digest,
            "evidence_binding_digest": expected_evidence,
            "receipt_digest": None if receipt is None else receipt.digest,
            "registered_at": prereg.registered_at,
            "frozen_at": prereg.frozen_at,
            "target_fit_started_at": prereg.target_fit_started_at,
            "splits": {name: len(prereg.splits[name]) for name in SPLITS},
        }
    )
    return _make_check(
        "PREREGISTER",
        status,
        {
            "preregistration_digest": prereg.digest,
            "receipt_digest": None if receipt is None else receipt.digest,
            "target_fit_started_at": prereg.target_fit_started_at,
            "registered_at": prereg.registered_at,
            "reviewed_at": request.reviewed_at,
            "approved_at": request.approved_at,
            "issues": failures,
        },
        required,
        evidence_digest=digest,
        blocker="; ".join(failures),
        remedy=(
            "Freeze the preregistration with target_fit_started_at null, obtain a reviewed request "
            "and a controlled start receipt that binds its preregistration/request/evidence/approval "
            "digests strictly after registration and approval."
        ),
    )


def _check_evidence(inputs: RelativeAdmissionInputs) -> RelativeCheck:
    products = inputs.products
    prereg = inputs.preregistration
    request = inputs.request
    network = inputs.network
    evidence = inputs.evidence
    lock = inputs.evaluation_lock
    required = {
        "panel_sites_equal_products_and_k3": True,
        "sample_keys_bound_to_preregistration_splits": True,
        "masked_e05_training_view": True,
        "frozen_e05_evaluation_lock": True,
        "hidden_truth_not_loaded": True,
        "evidence_provenance_matches_products": True,
    }
    failures: list[str] = []
    product_sites = set(products.panel_site_ids)
    if product_sites != set(prereg.panel_site_keys):
        failures.append(
            "the K-1 panel sites differ from the preregistered panel (cross-panel leakage)"
        )
    if product_sites != set(network.site_ids):
        failures.append("the K-1 panel sites differ from the frozen K-3 panel sites")
    if set(request.panel_site_keys) != product_sites:
        failures.append("the reviewed request panel differs from the K-1 panel sites")
    assigned = {key for values in prereg.splits.values() for key in values}
    if assigned != set(products.sample_keys):
        failures.append("the preregistered split samples differ from the K-1 sample keys")
    if evidence.provenance != ("reviewed_local" if products.real_data else "synthetic_fixture"):
        failures.append("the evidence provenance does not match the K-1 data provenance")
    if products.qc_manifest["linear_range_qc"]["status"] != LINEAR_RANGE_QC_STATUS:
        failures.append("the K-1 linear-range QC status is not the declared NOT_EVALUATED_AT_K1")
    if not isinstance(lock, EvaluationLock):
        failures.append("the E05 evaluation lock is missing")
    else:
        if lock.digest != network.evaluation_lock.digest:
            failures.append("the supplied E05 evaluation lock is stale or foreign")
        if lock.candidates_digest != public_candidates_digest():
            failures.append("the E05 evaluation lock binds a foreign candidate digest")
        if lock.evidence_digest != public_evidence_digest():
            failures.append("the E05 evaluation lock binds a foreign evidence digest")
        if prereg.evaluation_lock_digest != lock.digest:
            failures.append("the preregistration binds a different E05 evaluation lock")
    masked = set(network.training_view.masked_edge_ids)
    if HIDDEN_EDGE_ID not in masked or HIDDEN_EDGE_ID in set(network.training_view.visible_edge_ids):
        failures.append("the training view does not mask the hidden E05 edge")
    if not set(TRAINING_VIEW_MASKED_FIELDS) <= set(network.training_view.masked_fields):
        failures.append("the training view does not mask every declared hidden-edge field")
    if network.hidden_truth_digest != prereg.hidden_truth_digest:
        failures.append("the hidden-truth digest is not the preregistered one")
    status = TestStatus.FAIL if failures else TestStatus.PASS
    digest = stable_digest(
        {
            "evidence_digest": evidence.digest,
            "dataset_sha256": products.dataset_sha256,
            "panel_sites": sorted(product_sites),
            "training_view_digest": network.training_view.digest,
            "edge_table_sha256": network.edge_table_sha256,
            "evaluation_lock_digest": None if not isinstance(lock, EvaluationLock) else lock.digest,
            "hidden_truth_digest": network.hidden_truth_digest,
            "truth_loaded": False,
        }
    )
    return _make_check(
        "EVIDENCE",
        status,
        {
            "evidence_digest": evidence.digest,
            "provenance": evidence.provenance,
            "panel_sites": len(product_sites),
            "samples": len(products.sample_keys),
            "edge_table_sha256": network.edge_table_sha256,
            "training_view_digest": network.training_view.digest,
            "evaluation_lock_digest": None if not isinstance(lock, EvaluationLock) else lock.digest,
            "hidden_truth_loaded": False,
            "issues": failures,
        },
        required,
        evidence_digest=digest,
        blocker="; ".join(failures),
        remedy=(
            "Bind the K-1 panel/sample digests, the frozen K-3 edge table and masked training view "
            "and the fresh E05 evaluation lock; a stale/foreign lock or a hidden truth loaded before "
            "the lock is refused."
        ),
    )


# ---------------------------------------------------------------------------
# Relative admission report


@dataclass(frozen=True)
class RelativeAdmissionReport(FrozenSpec):
    """The frozen Stage K relative admission decision.

    ``GO`` requires every one of the eight Stage J/v1 checks to be ``PASS``; the
    ``CALIBRATION`` check carries the fixed ``mode=RELATIVE_ONLY`` and its four
    sub-checks.  The report can only open ``relative_fit_ready`` for this exact
    reviewed relative request; ``fit_ready`` and ``identify_ready`` stay false on
    ``GO`` and ``NO_GO`` alike, and ``relative_edge_claim_ready`` stays false
    until a separate G3 claim process.  Numeric entry is allowed only on ``GO``.
    """

    schema: str
    claim_scope: str
    calibration_mode: str
    code_version: str
    real_data: bool
    decision: str
    checks: tuple[RelativeCheck, ...]
    blockers: tuple[str, ...]
    remedies: tuple[str, ...]
    products_digest: str
    dataset_sha256: str
    source_lock_sha256: str
    qc_manifest_sha256: str
    sample_map_sha256: str
    normalized_panel_sha256: str
    evidence_digest: str
    request_digest: str
    approval_digest: str
    preregistration_digest: str
    receipt_digest: str
    evaluation_lock_digest: str
    edge_table_sha256: str
    training_view_digest: str
    hidden_truth_digest: str
    relative_fit_ready: bool
    relative_edge_claim_ready: bool
    fit_ready: bool
    identify_ready: bool
    numeric_entry_allowed: bool
    report_digest: str

    def __post_init__(self) -> None:
        if self.schema != ADMISSION_REPORT_SCHEMA:
            _wrong("E-SCHEMA-001", "/schema", ADMISSION_REPORT_SCHEMA, self.schema)
        if self.claim_scope != CLAIM_SCOPE:
            _fail(
                "E-CLAIM-001",
                "/claim_scope",
                CLAIM_SCOPE,
                self.claim_scope,
                remedy="A Stage K admission report can never carry an absolute claim scope.",
            )
        if self.calibration_mode != CALIBRATION_MODE:
            _wrong("E-SCHEMA-001", "/calibration_mode", CALIBRATION_MODE, self.calibration_mode)
        if not isinstance(self.code_version, str) or not self.code_version.strip():
            _wrong("E-SCHEMA-001", "/code_version", "a non-empty code version", self.code_version)
        if self.decision not in DECISIONS:
            _wrong("E-SCHEMA-001", "/decision", sorted(DECISIONS), self.decision)
        checks = tuple(self.checks)
        if not all(isinstance(item, RelativeCheck) for item in checks):
            _wrong("E-SCHEMA-001", "/checks", "RelativeCheck entries", checks)
        if tuple(item.check_id for item in checks) != CHECK_IDS:
            _wrong(
                "E-SCHEMA-001",
                "/checks",
                f"exactly the canonical Stage J/v1 checks in order {list(CHECK_IDS)}",
                [item.check_id for item in checks],
            )
        object.__setattr__(self, "checks", checks)
        expected_decision = (
            DECISION_GO if all(item.passed for item in checks) else DECISION_NO_GO
        )
        if self.decision != expected_decision:
            _wrong(
                "E-SCHEMA-001",
                "/decision",
                f"{expected_decision} (GO only when every check PASSes)",
                self.decision,
                remedy="Do not narrow or reorder a failing relative gate: fix the evidence or keep NO_GO.",
            )
        expected_blockers = tuple(
            f"{item.check_id}: {item.blocker}" for item in checks if not item.passed
        )
        expected_remedies = tuple(
            f"{item.check_id}: {item.remedy}" for item in checks if not item.passed
        )
        if tuple(self.blockers) != expected_blockers:
            _wrong("E-SCHEMA-001", "/blockers", list(expected_blockers), list(self.blockers))
        if tuple(self.remedies) != expected_remedies:
            _wrong("E-SCHEMA-001", "/remedies", list(expected_remedies), list(self.remedies))
        for name in (
            "products_digest",
            "dataset_sha256",
            "source_lock_sha256",
            "qc_manifest_sha256",
            "sample_map_sha256",
            "normalized_panel_sha256",
            "evidence_digest",
            "request_digest",
            "approval_digest",
            "preregistration_digest",
            "receipt_digest",
            "evaluation_lock_digest",
            "edge_table_sha256",
            "training_view_digest",
            "hidden_truth_digest",
            "report_digest",
        ):
            _sha256(getattr(self, name), f"/{name}")
        if not isinstance(self.real_data, bool):
            _wrong("E-SCHEMA-001", "/real_data", "a boolean", type(self.real_data).__name__)
        for name in (
            "relative_fit_ready",
            "relative_edge_claim_ready",
            "fit_ready",
            "identify_ready",
            "numeric_entry_allowed",
        ):
            if not isinstance(getattr(self, name), bool):
                _wrong("E-SCHEMA-001", f"/{name}", "a boolean", type(getattr(self, name)).__name__)
        if self.fit_ready or self.identify_ready:
            _fail(
                "E-CLAIM-001",
                "/fit_ready",
                "fit_ready/identify_ready remain false on every Stage K report",
                {"fit_ready": self.fit_ready, "identify_ready": self.identify_ready},
                remedy="Relative admission never opens an absolute fit or identification.",
            )
        if self.relative_edge_claim_ready:
            _fail(
                "E-CLAIM-001",
                "/relative_edge_claim_ready",
                "false until a separate G3 claim process",
                True,
                remedy="A relative edge claim needs its own G3 verification; admission does not open it.",
            )
        if self.relative_fit_ready is not (self.decision == DECISION_GO):
            _wrong(
                "E-SCHEMA-001",
                "/relative_fit_ready",
                "True only for a relative GO decision",
                {"decision": self.decision, "relative_fit_ready": self.relative_fit_ready},
            )
        if self.numeric_entry_allowed is not (self.decision == DECISION_GO):
            _wrong(
                "E-SCHEMA-001",
                "/numeric_entry_allowed",
                "True only for a GO decision and disabled otherwise",
                {"decision": self.decision, "numeric_entry_allowed": self.numeric_entry_allowed},
            )
        expected_digest = stable_digest(self._content_dict())
        if self.report_digest != expected_digest:
            _wrong(
                "E-REF-001",
                "/report_digest",
                f"the recomputed content digest {expected_digest}",
                self.report_digest,
            )
        super().__post_init__()

    def _content_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "claim_scope": self.claim_scope,
            "calibration_mode": self.calibration_mode,
            "code_version": self.code_version,
            "real_data": self.real_data,
            "decision": self.decision,
            "checks": [item.to_dict() for item in self.checks],
            "blockers": list(self.blockers),
            "remedies": list(self.remedies),
            "products_digest": self.products_digest,
            "dataset_sha256": self.dataset_sha256,
            "source_lock_sha256": self.source_lock_sha256,
            "qc_manifest_sha256": self.qc_manifest_sha256,
            "sample_map_sha256": self.sample_map_sha256,
            "normalized_panel_sha256": self.normalized_panel_sha256,
            "evidence_digest": self.evidence_digest,
            "request_digest": self.request_digest,
            "approval_digest": self.approval_digest,
            "preregistration_digest": self.preregistration_digest,
            "receipt_digest": self.receipt_digest,
            "evaluation_lock_digest": self.evaluation_lock_digest,
            "edge_table_sha256": self.edge_table_sha256,
            "training_view_digest": self.training_view_digest,
            "hidden_truth_digest": self.hidden_truth_digest,
            "relative_fit_ready": self.relative_fit_ready,
            "relative_edge_claim_ready": self.relative_edge_claim_ready,
            "fit_ready": self.fit_ready,
            "identify_ready": self.identify_ready,
            "numeric_entry_allowed": self.numeric_entry_allowed,
            "disabled_absolute_gates": list(DISABLED_ABSOLUTE_GATES),
            "network_used": False,
            "writes_data": False,
            "hidden_truth_loaded": False,
        }

    @property
    def go(self) -> bool:
        return self.decision == DECISION_GO

    @property
    def ok(self) -> bool:
        return self.go

    @property
    def status(self) -> TestStatus:
        if self.go:
            return TestStatus.PASS
        statuses = {item.status for item in self.checks}
        if TestStatus.FAIL in statuses:
            return TestStatus.FAIL
        if TestStatus.NUMERICALLY_UNRESOLVED in statuses:
            return TestStatus.NUMERICALLY_UNRESOLVED
        return TestStatus.NOT_TESTABLE

    @property
    def failed_checks(self) -> tuple[str, ...]:
        return tuple(item.check_id for item in self.checks if not item.passed)

    @property
    def digest(self) -> str:
        return self.report_digest

    def check(self, check_id: str) -> RelativeCheck:
        for item in self.checks:
            if item.check_id == check_id:
                return item
        raise KeyError(check_id)

    def require_numeric_entry(self) -> None:
        """Raise unless this exact report is a fresh relative GO."""

        if not self.numeric_entry_allowed:
            _fail(
                "E-CLAIM-001",
                "/numeric_entry_allowed",
                "a fresh relative GO report",
                {"decision": self.decision, "failed_checks": list(self.failed_checks)},
                remedy=(
                    "Compile/simulate/likelihood/candidate/fit/ranking entry is closed; fix the "
                    "blockers or keep NO_GO."
                ),
            )

    def numeric_entry(self) -> "StageKNumericEntry":
        return StageKNumericEntry(gate=self)

    def to_dict(self) -> dict[str, Any]:
        return {
            **self._content_dict(),
            "status": self.status.value,
            "failed_checks": list(self.failed_checks),
            "report_digest": self.report_digest,
        }


@dataclass(frozen=True)
class StageKNumericEntry:
    """The only numeric-entry handle of a Stage K relative admission report.

    Every operation first checks that the wrapped report is a fresh relative
    ``GO``; a refused report never calls the supplied operation.  The absolute
    branch is permanently unavailable through this handle.
    """

    gate: RelativeAdmissionReport

    def __post_init__(self) -> None:
        if not isinstance(self.gate, RelativeAdmissionReport):
            _wrong("E-SCHEMA-001", "/gate", "a RelativeAdmissionReport", type(self.gate).__name__)

    @property
    def allowed(self) -> bool:
        return self.gate.numeric_entry_allowed

    def _run(self, action: str, operation: Any) -> Any:
        if action not in NUMERIC_ENTRY_ACTIONS:
            _wrong("E-SCHEMA-001", "/action", f"one of {list(NUMERIC_ENTRY_ACTIONS)}", action)
        if not callable(operation):
            _wrong("E-SCHEMA-001", "/operation", "a callable numeric operation", type(operation).__name__)
        self.gate.require_numeric_entry()
        return operation()

    def compile(self, operation: Any) -> Any:
        return self._run("compile", operation)

    def simulate(self, operation: Any) -> Any:
        return self._run("simulate", operation)

    def likelihood(self, operation: Any) -> Any:
        return self._run("likelihood", operation)

    def candidates(self, operation: Any) -> Any:
        return self._run("candidates", operation)

    def fit(self, operation: Any) -> Any:
        return self._run("fit", operation)

    def rank(self, operation: Any) -> Any:
        return self._run("rank", operation)

    def design_order(self, operation: Any) -> Any:
        return self._run("design_order", operation)

    def require_absolute_entry(self) -> None:
        """Always raise: the absolute branch is permanently disabled for Stage K."""

        _fail(
            "E-CLAIM-001",
            "/absolute_numeric_entry",
            "no absolute numeric entry in Stage K",
            list(DISABLED_ABSOLUTE_GATES),
            remedy="Absolute calibration/kinetics/flux/occupancy stay out of scope; no GO can open them.",
        )


# ---------------------------------------------------------------------------
# Public evaluation entry point


def evaluate_relative_admission(inputs: RelativeAdmissionInputs) -> RelativeAdmissionReport:
    """Evaluate the full Stage K-2 relative admission gate for one frozen request.

    The K-1 products are re-validated on load, the K-3 structures are checked
    against their frozen declarations, and every check is recomputed from the
    inputs.  ``GO`` requires all eight Stage J/v1 checks to be ``PASS``; a
    non-``PASS`` sub-check keeps ``CALIBRATION=RELATIVE_ONLY`` and therefore the
    whole decision ``NO_GO``.  The gate never loads the hidden E05 truth and
    never carries a local path into the report.
    """

    if not isinstance(inputs, RelativeAdmissionInputs):
        _wrong("E-SCHEMA-001", "/inputs", "a RelativeAdmissionInputs", type(inputs).__name__)
    checks = (
        _check_bytes_license(inputs),
        _check_context_no_stitch(inputs),
        _check_time(inputs),
        _check_intervention(inputs),
        _check_replicates(inputs),
        _check_calibration(inputs),
        _check_preregister(inputs),
        _check_evidence(inputs),
    )
    blockers = tuple(
        f"{item.check_id}: {item.blocker}" for item in checks if not item.passed
    )
    remedies = tuple(
        f"{item.check_id}: {item.remedy}" for item in checks if not item.passed
    )
    decision = DECISION_GO if all(item.passed for item in checks) else DECISION_NO_GO
    content = {
        "schema": ADMISSION_REPORT_SCHEMA,
        "claim_scope": CLAIM_SCOPE,
        "calibration_mode": CALIBRATION_MODE,
        "code_version": CODE_VERSION,
        "real_data": inputs.products.real_data,
        "decision": decision,
        "checks": [item.to_dict() for item in checks],
        "blockers": list(blockers),
        "remedies": list(remedies),
        "products_digest": inputs.products.products_digest,
        "dataset_sha256": inputs.products.dataset_sha256,
        "source_lock_sha256": inputs.products.source_lock_sha256,
        "qc_manifest_sha256": inputs.products.qc_manifest_sha256,
        "sample_map_sha256": inputs.products.sample_map_sha256,
        "normalized_panel_sha256": inputs.products.normalized_panel_sha256,
        "evidence_digest": inputs.evidence.digest,
        "request_digest": inputs.request.digest,
        "approval_digest": inputs.request.approval_digest,
        "preregistration_digest": inputs.preregistration.digest,
        "receipt_digest": (
            inputs.receipt.digest if inputs.receipt is not None else stable_digest({"receipt": None})
        ),
        "evaluation_lock_digest": inputs.evaluation_lock.digest,
        "edge_table_sha256": inputs.network.edge_table_sha256,
        "training_view_digest": inputs.network.training_view.digest,
        "hidden_truth_digest": inputs.network.hidden_truth_digest,
        "relative_fit_ready": decision == DECISION_GO,
        "relative_edge_claim_ready": False,
        "fit_ready": False,
        "identify_ready": False,
        "numeric_entry_allowed": decision == DECISION_GO,
        "disabled_absolute_gates": list(DISABLED_ABSOLUTE_GATES),
        "network_used": False,
        "writes_data": False,
        "hidden_truth_loaded": False,
    }
    report_digest = stable_digest(content)
    return RelativeAdmissionReport(
        schema=ADMISSION_REPORT_SCHEMA,
        claim_scope=CLAIM_SCOPE,
        calibration_mode=CALIBRATION_MODE,
        code_version=CODE_VERSION,
        real_data=inputs.products.real_data,
        decision=decision,
        checks=checks,
        blockers=blockers,
        remedies=remedies,
        products_digest=inputs.products.products_digest,
        dataset_sha256=inputs.products.dataset_sha256,
        source_lock_sha256=inputs.products.source_lock_sha256,
        qc_manifest_sha256=inputs.products.qc_manifest_sha256,
        sample_map_sha256=inputs.products.sample_map_sha256,
        normalized_panel_sha256=inputs.products.normalized_panel_sha256,
        evidence_digest=inputs.evidence.digest,
        request_digest=inputs.request.digest,
        approval_digest=inputs.request.approval_digest,
        preregistration_digest=inputs.preregistration.digest,
        receipt_digest=(
            inputs.receipt.digest if inputs.receipt is not None else stable_digest({"receipt": None})
        ),
        evaluation_lock_digest=inputs.evaluation_lock.digest,
        edge_table_sha256=inputs.network.edge_table_sha256,
        training_view_digest=inputs.network.training_view.digest,
        hidden_truth_digest=inputs.network.hidden_truth_digest,
        relative_fit_ready=decision == DECISION_GO,
        relative_edge_claim_ready=False,
        fit_ready=False,
        identify_ready=False,
        numeric_entry_allowed=decision == DECISION_GO,
        report_digest=report_digest,
    )


def numeric_entry(report: RelativeAdmissionReport) -> StageKNumericEntry:
    """Return the guarded numeric-entry handle for one relative admission report."""

    if not isinstance(report, RelativeAdmissionReport):
        _wrong("E-SCHEMA-001", "/report", "a RelativeAdmissionReport", type(report).__name__)
    return StageKNumericEntry(gate=report)


__all__ = [
    "ADMISSION_INPUTS_SCHEMA",
    "ADMISSION_REPORT_SCHEMA",
    "CALIBRATION_CHECK_ID",
    "CALIBRATION_MODE",
    "CALIBRATION_SUBCHECK_IDS",
    "CHECK_IDS",
    "CLAIM_SCOPE",
    "CODE_VERSION",
    "CREATED_AT",
    "DEPENDENCY_BASES",
    "DISABLED_ABSOLUTE_GATES",
    "EVIDENCE_PROVENANCE",
    "FIXTURE_ID",
    "FIXTURE_MEMBERS",
    "FIXTURE_SCHEMA",
    "FIXTURE_VERSION",
    "INTENSITY_UNIT",
    "LINEAR_RANGE_THRESHOLDS",
    "LINEAR_RANGE_THRESHOLD_VERSION",
    "LINEAR_SOURCE_KINDS",
    "MIN_REQUIRED_OBSERVATIONS_PER_CONDITION",
    "NETWORK_CONTEXT_SCHEMA",
    "NORMALIZATION_TRANSFORM_ORDER",
    "NORMALIZATION_TRANSFORM_VERSION",
    "NUMERIC_ENTRY_ACTIONS",
    "OUT_OF_RANGE_DISPOSITION",
    "PREREGISTRATION_SCHEMA",
    "PRODUCTS_SCHEMA",
    "RELATIVE_EVIDENCE_SCHEMA",
    "RELATIVE_REQUEST_SCHEMA",
    "REPLICATE_HOLDOUT_COUNT",
    "START_RECEIPT_SCHEMA",
    "TOTAL_PROTEIN_STRATEGY",
    "CalibrationSubcheck",
    "PreregistrationArtifact",
    "RelativeAdmissionInputs",
    "RelativeAdmissionReport",
    "RelativeCheck",
    "RelativeEvidence",
    "RelativeProducts",
    "ReviewedRequest",
    "StageKNumericEntry",
    "StageKNetworkContext",
    "StageKStartReceipt",
    "build_fixture_payload",
    "check_fixture",
    "default_fixture_dir",
    "default_network_context",
    "default_products",
    "evaluate_relative_admission",
    "evidence_binding_digest",
    "fixture_digests",
    "load_admission_inputs",
    "load_preregistration",
    "load_relative_evidence",
    "load_reviewed_request",
    "load_start_receipt",
    "numeric_entry",
    "write_fixture",
]
