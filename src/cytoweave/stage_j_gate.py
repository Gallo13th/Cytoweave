"""Stage J real-data admission gate: Stage I G4 plus Stage-J-specific checks.

Design authority: ``docs/design/stage-j-real-data-recovery.md`` §2.1/§2.2 and
§4/§4.1 (G4 reuse, per-analyte x batch calibration anchors or approved transfer
evidence, panel/window coverage, no batch x arm x time confounding, split
leakage, preregistration receipt ordering, and the content-digest entry
receipt).  The G4 vocabulary and report are owned by
:mod:`cytoweave.stage_i_admission`; this module **wraps** that gate and never
re-implements or weakens it.

The gate adds exactly five Stage J checks, in canonical order:

``J_CALIBRATION``
    Every observed analyte x acquisition-batch pair has a resolved calibration
    object covering the observed response range with matching units, LOD/LOQ
    and censoring model, and either an ``external_curve`` anchor or an approved,
    byte-locked calibration transfer from an external-anchor batch.
``J_PANEL_WINDOW``
    The preregistered panel analytes and physical-time window are covered in
    every arm: baseline at the window start, endpoint at the window end and a
    multi-point trajectory in between.
``J_CONFOUNDING``
    Acquisition batches, arms, times and plexes are crossed so the batch effect
    is separable from arm/time effects; a fully aliased design cannot be
    admitted.
``J_SPLIT_LEAKAGE``
    Preregistered train/holdout split blocks are disjoint at the biological
    unit, plex and declared shared-reference level.
``J_PREREGISTER_RECEIPT``
    The v1 preregistration still has ``target_fit_started_at = null`` and a
    controlled start receipt binds its exact immutable digest and is strictly
    later than registration and review.

``GO`` requires a fresh Stage I ``GO`` **and** all five Stage J checks
``PASS``.  The report always keeps ``fit_ready`` / ``identify_ready`` closed:
a later G0/G3 request process is still required.  Numeric entry (compile,
simulate, fit, likelihood, candidate scoring) is disabled unless the report is
``GO``; :class:`StageJNumericEntry` refuses to call any operation on a refused
report.  Reports bind content digests only and never carry a local path or a
raw payload.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import partial
import json
import math
from pathlib import Path
from typing import Any

from .errors import FrozenMap, TestStatus, contract_fail
from .specs import FrozenSpec, canonical_json, stable_digest
from .stage_i_admission import (
    AdmissionManifest,
    DECISION_GO,
    DECISION_NO_GO,
    DECISIONS,
    G4AdmissionReport,
    evaluate_admission,
    load_admission_manifest,
)
from .stage_j_adapter import (
    AdmissionManifestPath,
    CalibrationCurve,
    DISABLED_GATES,
    NormalizedBundle,
    ReadingRecord,
    ReviewedRequest,
    StageJPrerequisites,
    load_prerequisites,
)
from .units import UnitParseError, compatible, parse_unit


# ---------------------------------------------------------------------------
# Schema identity and fixed vocabulary

#: Gate report schema tag.
GATE_REPORT_SCHEMA = "cytoweave.stage_j.gate_report/v1"

#: Canonical Stage J check order.
J_CHECK_IDS: tuple[str, ...] = (
    "J_CALIBRATION",
    "J_PANEL_WINDOW",
    "J_CONFOUNDING",
    "J_SPLIT_LEAKAGE",
    "J_PREREGISTER_RECEIPT",
)

#: Numeric-entry actions that stay closed unless this report is a fresh GO.
NUMERIC_ENTRY_ACTIONS: tuple[str, ...] = (
    "compile",
    "simulate",
    "likelihood",
    "candidates",
    "fit",
)

#: The only anchor kind accepted as a quantitative external anchor.
ANCHOR_KIND = "external_curve"

#: Minimum independent time points for a covered panel trajectory.
MIN_PANEL_TIMES = 3


_fail = partial(contract_fail, stage="claim", object_ref=("stage_j_gate",))


def _wrong(code: str, path: str, expected: Any, actual: Any, *, remedy: str = "") -> None:
    contract_fail(
        code,
        path,
        expected,
        actual,
        stage="schema",
        object_ref=("stage_j_gate",),
        remedy=remedy,
    )


def _text(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        _wrong("E-SCHEMA-001", path, "a non-empty string", value)
    return value


def _sha256(value: Any, path: str) -> str:
    text = _text(value, path)
    if len(text) != 64 or any(character not in "0123456789abcdef" for character in text):
        _wrong("E-SCHEMA-001", path, "a lowercase hex SHA-256 digest", text)
    return text


def _boolean(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        _wrong("E-SCHEMA-001", path, "a boolean", type(value).__name__)
    return value


def _parse_instant(value: str) -> datetime | None:
    try:
        return datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def _plain(value: Any) -> Any:
    return json.loads(canonical_json(value))


def _range(values: Sequence[float]) -> tuple[float, float] | None:
    finite = [float(item) for item in values if math.isfinite(float(item))]
    if not finite:
        return None
    return (min(finite), max(finite))


# ---------------------------------------------------------------------------
# Frozen gate objects


@dataclass(frozen=True)
class StageJCheck(FrozenSpec):
    """One re-verifiable Stage J gate check result.

    A ``PASS`` binds a content digest and carries no blocker; every non-``PASS``
    status names the gap and the material that would unblock it.
    """

    check_id: str
    status: TestStatus | str
    observed: Mapping[str, Any] = FrozenMap()
    required: Mapping[str, Any] = FrozenMap()
    evidence_digest: str | None = None
    blocker: str = ""
    remedy: str = ""

    def __post_init__(self) -> None:
        if self.check_id not in J_CHECK_IDS:
            _wrong(
                "E-SCHEMA-001",
                "/check_id",
                f"one of the canonical Stage J check IDs {list(J_CHECK_IDS)}",
                self.check_id,
            )
        try:
            status = TestStatus(self.status)
        except ValueError:
            _wrong("E-SCHEMA-001", "/status", [item.value for item in TestStatus], self.status)
        object.__setattr__(self, "status", status)
        if not isinstance(self.observed, Mapping):
            _wrong("E-SCHEMA-001", "/observed", "a summary object", type(self.observed).__name__)
        if not isinstance(self.required, Mapping):
            _wrong("E-SCHEMA-001", "/required", "a requirement object", type(self.required).__name__)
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
                    remedy="A PASS must bind the bytes/records it evaluated.",
                )
            if self.blocker or self.remedy:
                _wrong("E-SCHEMA-001", "/blocker", "no blocker on a PASS check", self.blocker)
        else:
            if not self.blocker.strip() or not self.remedy.strip():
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
        return stable_digest(self)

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


@dataclass(frozen=True, kw_only=True)
class StageJStartReceipt(FrozenSpec):
    """Controlled first-run receipt binding one immutable registration digest.

    Design §4.1: ``target_fit_started_at`` stays ``null`` before the first
    launch; this receipt records the actual zoned start time, strictly after
    registration and review, and binds the registration digest rather than
    letting a fabricated time fill the v1 field.
    """

    receipt_id: str
    started_at: str
    registered_digest: str
    reviewer: str
    approval_digest: str
    target_request_digest: str | None = None

    def __post_init__(self) -> None:
        _text(self.receipt_id, "/receipt_id")
        text = _text(self.started_at, "/started_at")
        if _parse_instant(text) is None:
            _wrong("E-SCHEMA-001", "/started_at", "an ISO-8601 instant", text)
        _sha256(self.registered_digest, "/registered_digest")
        _text(self.reviewer, "/reviewer")
        _sha256(self.approval_digest, "/approval_digest")
        if self.target_request_digest is not None:
            _sha256(self.target_request_digest, "/target_request_digest")
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "started_at": self.started_at,
            "registered_digest": self.registered_digest,
            "reviewer": self.reviewer,
            "approval_digest": self.approval_digest,
            "target_request_digest": self.target_request_digest,
            "receipt_digest": self.digest,
        }


@dataclass(frozen=True)
class StageJGateReport(FrozenSpec):
    """Frozen Stage J admission decision with its reproducible check array.

    ``GO`` only when a fresh Stage I ``GO`` and every Stage J check ``PASS``.
    ``fit_ready`` / ``identify_ready`` remain closed even on ``GO``; the report
    is a pre-fit admission statement, not a fitting or identification result.
    """

    schema: str
    g4_report: G4AdmissionReport
    g4_digest: str
    g4_decision: str
    bundle_digest: str
    manifest_digest: str
    sidecar_digest: str
    reviewed_request_digest: str
    preregistration_digest: str
    receipt_digest: str
    decision: str
    checks: tuple[StageJCheck, ...]
    blockers: tuple[str, ...]
    remedies: tuple[str, ...]
    fit_ready: bool
    identify_ready: bool
    numeric_entry_allowed: bool

    def __post_init__(self) -> None:
        if self.schema != GATE_REPORT_SCHEMA:
            _wrong("E-SCHEMA-001", "/schema", GATE_REPORT_SCHEMA, self.schema)
        if not isinstance(self.g4_report, G4AdmissionReport):
            _wrong("E-SCHEMA-001", "/g4_report", "a G4AdmissionReport", type(self.g4_report).__name__)
        _sha256(self.g4_digest, "/g4_digest")
        if self.g4_decision not in DECISIONS:
            _wrong("E-SCHEMA-001", "/g4_decision", sorted(DECISIONS), self.g4_decision)
        for name in (
            "bundle_digest",
            "manifest_digest",
            "sidecar_digest",
            "reviewed_request_digest",
            "preregistration_digest",
            "receipt_digest",
        ):
            _sha256(getattr(self, name), f"/{name}")
        if self.g4_report.digest != self.g4_digest:
            _wrong("E-REF-001", "/g4_digest", "the wrapped G4 report digest", self.g4_digest)
        if self.g4_decision != self.g4_report.decision:
            _wrong("E-SCHEMA-001", "/g4_decision", self.g4_report.decision, self.g4_decision)
        checks = tuple(self.checks)
        if not all(isinstance(item, StageJCheck) for item in checks):
            _wrong("E-SCHEMA-001", "/checks", "StageJCheck entries", checks)
        if tuple(item.check_id for item in checks) != J_CHECK_IDS:
            _wrong(
                "E-SCHEMA-001",
                "/checks",
                f"exactly the canonical Stage J checks in order {list(J_CHECK_IDS)}",
                [item.check_id for item in checks],
            )
        object.__setattr__(self, "checks", checks)
        if self.decision not in DECISIONS:
            _wrong("E-SCHEMA-001", "/decision", sorted(DECISIONS), self.decision)
        expected_decision = (
            DECISION_GO
            if self.g4_report.go and all(item.passed for item in checks)
            else DECISION_NO_GO
        )
        if self.decision != expected_decision:
            _wrong(
                "E-SCHEMA-001",
                "/decision",
                f"{expected_decision} (GO only with a fresh G4 GO and every Stage J check PASS)",
                self.decision,
                remedy="Do not narrow or reorder a failing gate: fix the evidence or keep NO_GO.",
            )
        expected_blockers = (
            tuple(self.g4_report.blockers)
            + tuple(
                f"{item.check_id}: {item.blocker}"
                for item in checks
                if not item.passed
            )
        )
        expected_remedies = (
            tuple(self.g4_report.remedies)
            + tuple(
                f"{item.check_id}: {item.remedy}"
                for item in checks
                if not item.passed
            )
        )
        if tuple(self.blockers) != expected_blockers:
            _wrong("E-SCHEMA-001", "/blockers", list(expected_blockers), list(self.blockers))
        if tuple(self.remedies) != expected_remedies:
            _wrong("E-SCHEMA-001", "/remedies", list(expected_remedies), list(self.remedies))
        if not isinstance(self.fit_ready, bool) or not isinstance(self.identify_ready, bool):
            _wrong("E-SCHEMA-001", "/fit_ready", "booleans", [self.fit_ready, self.identify_ready])
        if self.fit_ready or self.identify_ready:
            _fail(
                "E-CLAIM-001",
                "/fit_ready",
                "fit_ready/identify_ready remain false until a separate G0/G3 request",
                {"fit_ready": self.fit_ready, "identify_ready": self.identify_ready},
                remedy="Data admission never opens a fit or an identification.",
            )
        if not isinstance(self.numeric_entry_allowed, bool):
            _wrong("E-SCHEMA-001", "/numeric_entry_allowed", "a boolean", self.numeric_entry_allowed)
        if self.numeric_entry_allowed != (self.decision == DECISION_GO):
            _wrong(
                "E-SCHEMA-001",
                "/numeric_entry_allowed",
                "True only for a GO decision and disabled otherwise",
                {"decision": self.decision, "numeric_entry_allowed": self.numeric_entry_allowed},
                remedy="Numeric entry stays closed unless this exact report is a fresh GO.",
            )
        expected_receipt = stable_digest(
            {
                "manifest_digest": self.manifest_digest,
                "sidecar_digest": self.sidecar_digest,
                "bundle_digest": self.bundle_digest,
                "reviewed_request_digest": self.reviewed_request_digest,
                "preregistration_digest": self.preregistration_digest,
                "g4_digest": self.g4_digest,
                "decision": self.decision,
                "checks": [
                    {"check_id": item.check_id, "status": item.status.value, "evidence_digest": item.evidence_digest}
                    for item in checks
                ],
            }
        )
        if self.receipt_digest != expected_receipt:
            _wrong(
                "E-REF-001",
                "/receipt_digest",
                f"the recomputed content receipt {expected_receipt}",
                self.receipt_digest,
            )
        super().__post_init__()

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
        return stable_digest(self)

    def check(self, check_id: str) -> StageJCheck:
        for item in self.checks:
            if item.check_id == check_id:
                return item
        raise KeyError(check_id)

    def require_numeric_entry(self) -> None:
        """Raise unless this exact report is a fresh GO."""

        if not self.numeric_entry_allowed:
            _fail(
                "E-CLAIM-001",
                "/numeric_entry_allowed",
                "a fresh GO Stage J gate report",
                {
                    "decision": self.decision,
                    "g4_decision": self.g4_decision,
                    "failed_checks": list(self.failed_checks),
                },
                remedy="Compile/simulate/fit/likelihood/candidate entry is closed; fix the blockers or keep NO_GO.",
            )

    def numeric_entry(self) -> "StageJNumericEntry":
        return StageJNumericEntry(gate=self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "g4_report": self.g4_report.to_dict(),
            "g4_digest": self.g4_digest,
            "g4_decision": self.g4_decision,
            "bundle_digest": self.bundle_digest,
            "manifest_digest": self.manifest_digest,
            "sidecar_digest": self.sidecar_digest,
            "reviewed_request_digest": self.reviewed_request_digest,
            "preregistration_digest": self.preregistration_digest,
            "receipt_digest": self.receipt_digest,
            "decision": self.decision,
            "status": self.status.value,
            "checks": [item.to_dict() for item in self.checks],
            "blockers": list(self.blockers),
            "remedies": list(self.remedies),
            "fit_ready": self.fit_ready,
            "identify_ready": self.identify_ready,
            "numeric_entry_allowed": self.numeric_entry_allowed,
            "disabled_gates": list(DISABLED_GATES),
            "report_digest": self.digest,
        }


@dataclass(frozen=True)
class StageJNumericEntry:
    """The only numeric-entry handle for a Stage J gate report.

    Every operation first checks that the wrapped report is a fresh ``GO``; a
    refused report never calls the supplied operation, so no compile, solve,
    likelihood or candidate ranking can be reached through a NO_GO path.
    """

    gate: StageJGateReport

    def __post_init__(self) -> None:
        if not isinstance(self.gate, StageJGateReport):
            _wrong("E-SCHEMA-001", "/gate", "a StageJGateReport", type(self.gate).__name__)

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


# ---------------------------------------------------------------------------
# Stage J checks


def _check_calibration(bundle: NormalizedBundle, prerequisites: StageJPrerequisites) -> StageJCheck:
    required = {
        "per_analyte_batch_curve": True,
        "external_anchor_or_approved_transfer": True,
        "response_range_covers_observation": True,
        "units_consistent": True,
        "lod_loq_uncertainty_declared": True,
        "censoring_model": "left_censored_lognormal",
    }
    failures: list[str] = []
    numerically_unresolved: list[str] = []
    pairs: dict[tuple[str, str], list[ReadingRecord]] = {}
    for reading in bundle.readings:
        pairs.setdefault((reading.analyte_id, reading.batch_id), []).append(reading)
    if not pairs:
        failures.append("no observed analyte x batch pair")
    lock_files = {entry.file_id: entry for entry in bundle.lock.files}
    transfers = {item.transfer_id: item for item in bundle.calibration.transfers}
    transfer_by_pair: dict[tuple[str, str], list[Any]] = {}
    for transfer in transfers.values():
        transfer_by_pair.setdefault((transfer.analyte_id, transfer.batch_id), []).append(transfer)
    anchor_evidence: dict[str, Any] = {}
    for (analyte_id, batch_id), readings in sorted(pairs.items()):
        pair = f"{analyte_id}@{batch_id}"
        curves = bundle.calibration.curves_for(analyte_id, batch_id)
        if not curves:
            failures.append(f"{pair}: no calibration object")
            continue
        resolved: list[CalibrationCurve] = []
        for curve in curves:
            if curve.fit_status == "unresolved":
                numerically_unresolved.append(f"{pair}: curve {curve.calibration_id} unresolved")
            else:
                resolved.append(curve)
            if curve.censoring_model != "left_censored_lognormal":
                failures.append(f"{pair}: unsupported censoring model {curve.censoring_model!r}")
            if curve.uncertainty is None or not math.isfinite(curve.uncertainty):
                failures.append(f"{pair}: curve {curve.calibration_id} has no finite uncertainty")
        values = [reading.value for reading in readings if reading.value is not None]
        observed = _range([value for value in values if value is not None])
        if observed is None:
            failures.append(f"{pair}: no observed quantitative value")
            continue
        if not resolved:
            continue
        covered = False
        for curve in resolved:
            if curve.response_range[0] <= observed[0] and observed[1] <= curve.response_range[1]:
                covered = True
            if observed[0] < curve.lod:
                failures.append(
                    f"{pair}: observed minimum {observed[0]:g} below the declared LOD {curve.lod:g}"
                )
            for reading in readings:
                if reading.status == "left_censored" and reading.value is not None:
                    if reading.value > curve.lod:
                        failures.append(
                            f"{pair}: left-censored reading {reading.source_row} above the LOD"
                        )
        if not covered:
            failures.append(
                f"{pair}: calibration response range does not cover [{observed[0]:g}, {observed[1]:g}]"
            )
        anchored = any(curve.kind == ANCHOR_KIND for curve in resolved)
        valid_transfers: list[Any] = []
        for transfer in transfer_by_pair.get((analyte_id, batch_id), ()):
            reason = _transfer_problem(transfer, bundle, transfers, lock_files)
            if reason is None:
                valid_transfers.append(transfer)
            else:
                failures.append(f"{pair}: transfer {transfer.transfer_id} {reason}")
        if not anchored and not valid_transfers:
            failures.append(f"{pair}: no external_curve anchor or approved transfer evidence")
        anchor_evidence[pair] = sorted(
            {
                *(curve.kind for curve in resolved),
                *({"approved_transfer"} if valid_transfers else set()),
            }
        )
    status = (
        TestStatus.FAIL
        if failures
        else (
            TestStatus.NUMERICALLY_UNRESOLVED
            if numerically_unresolved
            else TestStatus.PASS
        )
    )
    reasons = failures + numerically_unresolved
    digest = stable_digest(
        {
            "pairs": sorted(f"{analyte}@{batch}" for analyte, batch in pairs),
            "curves": sorted(
                curve.digest for curve in bundle.calibration.curves
            ),
            "transfers": sorted(transfer.digest for transfer in bundle.calibration.transfers),
            "anchors": {key: value for key, value in sorted(anchor_evidence.items())},
        }
    )
    return _make_check(
        "J_CALIBRATION",
        status,
        {
            "pairs": len(pairs),
            "curves": len(bundle.calibration.curves),
            "transfers": len(bundle.calibration.transfers),
            "anchors": dict(sorted(anchor_evidence.items())),
            "issues": reasons,
        },
        required,
        evidence_digest=digest,
        blocker="; ".join(reasons),
        remedy=(
            "Bind every observed analyte x acquisition-batch pair to a resolved calibration "
            "object whose response range covers the observations, or attach reviewed, "
            "byte-locked transfer approval evidence from an external-anchor batch."
        ),
    )


def _transfer_problem(
    transfer: Any,
    bundle: NormalizedBundle,
    transfers: Mapping[str, Any],
    lock_files: Mapping[str, Any],
) -> str | None:
    approval = lock_files.get(transfer.approval_file_id)
    if approval is None:
        return "references an un-locked approval file"
    if approval.role not in ("metadata", "conversion_output"):
        return "references a non-approval locked role"
    anchor = bundle.calibration.curve(transfer.anchor_calibration_id)
    if anchor is None:
        return "references an undeclared anchor curve"
    if anchor.kind != ANCHOR_KIND:
        return "is not anchored to an external_curve"
    if anchor.analyte_id != transfer.analyte_id:
        return "binds a different analyte than its anchor"
    if anchor.batch_id != transfer.anchor_batch_id:
        return "binds a different anchor batch"
    if anchor.fit_status != "resolved":
        return "has an unresolved anchor curve"
    if not transfer.approval_ref.strip():
        return "has no approval reference"
    return None


def _check_panel_window(bundle: NormalizedBundle, prerequisites: StageJPrerequisites) -> StageJCheck:
    preregistration = prerequisites.preregistration
    required = {
        "panel_analytes": list(preregistration.panel_analytes),
        "window": {
            "start": preregistration.window_start,
            "end": preregistration.window_end,
            "unit": preregistration.window_unit,
        },
        "min_time_points": MIN_PANEL_TIMES,
    }
    failures: list[str] = []
    untestable: list[str] = []
    window_start = float(preregistration.window_start)
    window_end = float(preregistration.window_end)
    try:
        if not compatible(parse_unit(preregistration.window_unit), bundle.time_unit):
            failures.append(
                f"window unit {preregistration.window_unit!r} is not compatible with {bundle.time_unit!r}"
            )
    except UnitParseError:  # pragma: no cover - validated by the declaration
        failures.append("window unit is unparseable")
    time_by_sample = {sample.sample_id: sample.sampling_time for sample in bundle.samples}
    arms = bundle.arms
    coverage: dict[str, Any] = {}
    for analyte_id in preregistration.panel_analytes:
        analyte = bundle.analyte(analyte_id)
        if analyte is None:
            failures.append(f"{analyte_id}: preregistered panel analyte is not declared")
            continue
        analyte_readings = [item for item in bundle.readings if item.analyte_id == analyte_id]
        if not analyte_readings:
            failures.append(f"{analyte_id}: no readings")
            continue
        for arm_id in arms:
            arm_readings = [
                item
                for item in analyte_readings
                if bundle.sample(item.sample_id) is not None
                and bundle.sample(item.sample_id).arm_id == arm_id
            ]
            if not arm_readings:
                failures.append(f"{analyte_id}@{arm_id}: no readings in this arm")
                continue
            informative = [item for item in arm_readings if item.status != "missing"]
            if not informative:
                failures.append(f"{analyte_id}@{arm_id}: only missing readings")
                continue
            times = sorted({time_by_sample[item.sample_id] for item in informative})
            if len(times) < MIN_PANEL_TIMES:
                failures.append(
                    f"{analyte_id}@{arm_id}: only {len(times)} informative time point(s) "
                    f"(need >= {MIN_PANEL_TIMES})"
                )
            if times[0] > window_start:
                failures.append(
                    f"{analyte_id}@{arm_id}: no baseline at the window start {window_start:g}"
                )
            if times[-1] < window_end:
                failures.append(
                    f"{analyte_id}@{arm_id}: no endpoint at the window end {window_end:g}"
                )
            coverage[f"{analyte_id}@{arm_id}"] = times
    if not preregistration.panel_analytes:  # pragma: no cover - declaration guarantees
        untestable.append("no preregistered panel analyte")
    status = (
        TestStatus.FAIL
        if failures
        else (TestStatus.NOT_TESTABLE if untestable else TestStatus.PASS)
    )
    reasons = failures + untestable
    digest = stable_digest(
        {
            "panel": list(preregistration.panel_analytes),
            "window": [window_start, window_end, preregistration.window_unit],
            "coverage": coverage,
        }
    )
    return _make_check(
        "J_PANEL_WINDOW",
        status,
        {
            "analytes": len(preregistration.panel_analytes),
            "arms": len(arms),
            "coverage": coverage,
            "issues": reasons,
        },
        required,
        evidence_digest=digest,
        blocker="; ".join(reasons),
        remedy=(
            "Declare the panel analytes and physical-time window in the preregistration sidecar "
            "and cover them in every arm with a baseline, an endpoint and a multi-point trajectory."
        ),
    )


def _check_confounding(bundle: NormalizedBundle) -> StageJCheck:
    required = {
        "minimum_batches": 2,
        "each_arm_in_multiple_batches": True,
        "each_time_in_multiple_batches": True,
        "each_batch_multiple_arms_and_times": True,
        "each_plex_multiple_arms": True,
        "each_arm_multiple_plexes": True,
    }
    failures: list[str] = []
    untestable: list[str] = []
    batch_arms: dict[str, set[str]] = {}
    batch_times: dict[str, set[float]] = {}
    arm_batches: dict[str, set[str]] = {}
    time_batches: dict[float, set[str]] = {}
    plex_arms: dict[str, set[str]] = {}
    arm_plexes: dict[str, set[str]] = {}
    for sample in bundle.samples:
        batch_arms.setdefault(sample.batch_id, set()).add(sample.arm_id)
        batch_times.setdefault(sample.batch_id, set()).add(sample.sampling_time)
        arm_batches.setdefault(sample.arm_id, set()).add(sample.batch_id)
        time_batches.setdefault(sample.sampling_time, set()).add(sample.batch_id)
        plex_arms.setdefault(sample.plex_id, set()).add(sample.arm_id)
        arm_plexes.setdefault(sample.arm_id, set()).add(sample.plex_id)
    if len(batch_arms) < 2:
        untestable.append("fewer than two acquisition batches; confounding cannot be assessed")
    for arm_id, batches in sorted(arm_batches.items()):
        if len(batches) < 2:
            failures.append(f"arm {arm_id}: confined to a single acquisition batch {sorted(batches)}")
    for time, batches in sorted(time_batches.items()):
        if len(batches) < 2:
            failures.append(f"time {time:g}: confined to a single acquisition batch {sorted(batches)}")
    for batch_id, arms in sorted(batch_arms.items()):
        if len(arms) < 2:
            failures.append(f"batch {batch_id}: supports a single arm {sorted(arms)}")
        if len(batch_times.get(batch_id, ())) < 2:
            failures.append(f"batch {batch_id}: supports a single time point")
    if len(plex_arms) < 2:
        untestable.append("fewer than two plexes; plex confounding cannot be assessed")
    for plex_id, arms in sorted(plex_arms.items()):
        if len(arms) < 2:
            failures.append(f"plex {plex_id}: contains a single arm {sorted(arms)}")
    for arm_id, plexes in sorted(arm_plexes.items()):
        if len(plexes) < 2:
            failures.append(f"arm {arm_id}: confined to a single plex {sorted(plexes)}")
    aliased: list[str] = []
    arms = sorted(arm_batches)
    for index, left in enumerate(arms):
        for right in arms[index + 1:]:
            left_support = arm_batches[left]
            right_support = arm_batches[right]
            if left_support and right_support and not (left_support & right_support):
                if all(len(batch_arms[batch]) == 1 for batch in left_support | right_support):
                    aliased.append(f"batch x arm: {left} vs {right}")
    failures.extend(aliased)
    status = (
        TestStatus.FAIL
        if failures
        else (TestStatus.NOT_TESTABLE if untestable else TestStatus.PASS)
    )
    reasons = failures + untestable
    digest = stable_digest(
        {
            "batch_arms": {key: sorted(value) for key, value in sorted(batch_arms.items())},
            "batch_times": {key: sorted(value) for key, value in sorted(batch_times.items())},
            "plex_arms": {key: sorted(value) for key, value in sorted(plex_arms.items())},
        }
    )
    return _make_check(
        "J_CONFOUNDING",
        status,
        {
            "batches": len(batch_arms),
            "arms": len(arm_batches),
            "times": len(time_batches),
            "plexes": len(plex_arms),
            "issues": reasons,
        },
        required,
        evidence_digest=digest,
        blocker="; ".join(reasons),
        remedy=(
            "Cross acquisition batches, arms, times and plexes so each effect is separable; a "
            "single-batch or fully aliased design cannot support a Stage J mechanism request."
        ),
    )


def _check_split_leakage(bundle: NormalizedBundle, prerequisites: StageJPrerequisites) -> StageJCheck:
    preregistration = prerequisites.preregistration
    train_blocks = set(preregistration.train_blocks)
    holdout_blocks = set(preregistration.holdout_blocks)
    required = {
        "preregistered_blocks": {
            "train": sorted(train_blocks),
            "holdout": sorted(holdout_blocks),
        },
        "unit_disjoint": True,
        "plex_disjoint": True,
        "shared_reference_disjoint": sorted(preregistration.shared_reference_groups),
    }
    failures: list[str] = []
    untestable: list[str] = []
    unit_blocks: dict[str, set[str]] = {}
    block_units: dict[str, set[str]] = {}
    plex_splits: dict[str, set[str]] = {}
    unit_split: dict[str, str] = {}
    for sample in bundle.samples:
        block = sample.split_block_id
        if block in train_blocks:
            split = "train"
        elif block in holdout_blocks:
            split = "holdout"
        else:
            failures.append(f"{sample.sample_id}: split block {block!r} is not preregistered")
            split = "unassigned"
        unit_blocks.setdefault(sample.biological_unit_id, set()).add(block)
        block_units.setdefault(block, set()).add(sample.biological_unit_id)
        unit_split.setdefault(sample.biological_unit_id, split)
        plex_splits.setdefault(sample.plex_id, set()).add(split)
    for unit, blocks in sorted(unit_blocks.items()):
        if len(blocks) > 1:
            failures.append(f"biological unit {unit} spans multiple split blocks {sorted(blocks)}")
    train_units = set().union(*(block_units.get(block, set()) for block in train_blocks)) if train_blocks else set()
    holdout_units = (
        set().union(*(block_units.get(block, set()) for block in holdout_blocks))
        if holdout_blocks
        else set()
    )
    overlap = sorted(train_units & holdout_units)
    if overlap:
        failures.append(f"biological units appear in both train and holdout: {overlap}")
    if not train_units:
        untestable.append("no train biological units")
    if not holdout_units:
        untestable.append("no holdout biological units")
    for plex_id, splits in sorted(plex_splits.items()):
        if {"train", "holdout"} <= splits:
            failures.append(f"plex {plex_id} spans train and holdout samples")
    declared_shared = set(preregistration.shared_reference_groups)
    reference_splits: dict[str, set[str]] = {}
    for reading in bundle.readings:
        if reading.reference_group not in declared_shared:
            continue
        split = unit_split.get(bundle.sample(reading.sample_id).biological_unit_id if bundle.sample(reading.sample_id) else "")
        if split is not None:
            reference_splits.setdefault(reading.reference_group, set()).add(split)
    for reference, splits in sorted(reference_splits.items()):
        if {"train", "holdout"} <= splits:
            failures.append(f"shared reference group {reference!r} spans train and holdout")
    status = (
        TestStatus.FAIL
        if failures
        else (TestStatus.NOT_TESTABLE if untestable else TestStatus.PASS)
    )
    reasons = failures + untestable
    digest = stable_digest(
        {
            "train_blocks": sorted(train_blocks),
            "holdout_blocks": sorted(holdout_blocks),
            "block_units": {key: sorted(value) for key, value in sorted(block_units.items())},
            "plex_splits": {key: sorted(value) for key, value in sorted(plex_splits.items())},
            "shared_reference_groups": sorted(declared_shared),
        }
    )
    return _make_check(
        "J_SPLIT_LEAKAGE",
        status,
        {
            "train_units": len(train_units),
            "holdout_units": len(holdout_units),
            "plexes": len(plex_splits),
            "issues": reasons,
        },
        required,
        evidence_digest=digest,
        blocker="; ".join(reasons),
        remedy=(
            "Hold out whole preregistered split blocks: no biological unit, plex denominator or "
            "declared shared reference may cross the train/holdout boundary."
        ),
    )


def _check_preregister_receipt(
    manifest: AdmissionManifest,
    prerequisites: StageJPrerequisites,
    receipt: StageJStartReceipt | None,
    request: ReviewedRequest | None,
) -> StageJCheck:
    preregistration = prerequisites.preregistration
    binding = manifest.payload["preregistration"]
    required = {
        "target_fit_started_at": None,
        "receipt_binds_registration_digest": prerequisites.preregistration_digest,
        "receipt_after_registration_and_review": True,
        "review_status": "reviewed",
    }
    failures: list[str] = []
    untestable: list[str] = []
    target_fit_started_at = None if binding is None else binding["target_fit_started_at"]
    if binding is None:
        failures.append("no v1 preregistration binding in the manifest")
    elif target_fit_started_at is not None:
        failures.append(
            "v1 preregistration already carries a target-fit start time; a pre-fit registration must keep it null"
        )
    elif binding["registered_at"] != preregistration.registered_at:
        failures.append("manifest and sidecar registration times differ")
    if request is not None and prerequisites.reviewed_request_digest != request.digest:
        failures.append("sidecar binds a different reviewed request")
    registered_at = _parse_instant(preregistration.registered_at)
    if registered_at is None:  # pragma: no cover - declaration validates
        failures.append("registration time is not a parseable instant")
    review = preregistration.review
    reviewed_at = _parse_instant(review.reviewed_at)
    if reviewed_at is None:  # pragma: no cover
        failures.append("review time is not a parseable instant")
    if review.status != "reviewed":
        untestable.append("preregistration review is pending")
    if receipt is None:
        failures.append("no controlled start receipt")
    else:
        if receipt.registered_digest != prerequisites.preregistration_digest:
            failures.append("start receipt binds a different registration digest")
        started_at = _parse_instant(receipt.started_at)
        if started_at is None:  # pragma: no cover - declaration validates
            failures.append("receipt start time is not a parseable instant")
        elif registered_at is not None and reviewed_at is not None:
            aware = {
                item.tzinfo is not None and item.utcoffset() is not None
                for item in (registered_at, reviewed_at, started_at)
            }
            if len(aware) > 1:
                failures.append("registration, review and receipt use mixed time zones")
            else:
                if started_at <= registered_at:
                    failures.append("start receipt is not later than registration")
                if started_at <= reviewed_at:
                    failures.append("start receipt is not later than the review")
        if receipt.target_request_digest is not None:
            if receipt.target_request_digest != prerequisites.admission_request_digest:
                failures.append("start receipt binds a different admission request digest")
    status = (
        TestStatus.FAIL
        if failures
        else (TestStatus.NOT_TESTABLE if untestable else TestStatus.PASS)
    )
    reasons = failures + untestable
    digest = stable_digest(
        {
            "preregistration_digest": prerequisites.preregistration_digest,
            "registered_at": preregistration.registered_at,
            "reviewed_at": review.reviewed_at,
            "review_status": review.status,
            "target_fit_started_at": target_fit_started_at,
            "receipt": None if receipt is None else receipt.to_dict(),
        }
    )
    return _make_check(
        "J_PREREGISTER_RECEIPT",
        status,
        {
            "registered_at": preregistration.registered_at,
            "reviewed_at": review.reviewed_at,
            "target_fit_started_at": target_fit_started_at,
            "receipt_digest": None if receipt is None else receipt.digest,
            "issues": reasons,
        },
        required,
        evidence_digest=digest,
        blocker="; ".join(reasons),
        remedy=(
            "Freeze the preregistration with target_fit_started_at null, obtain a reviewed "
            "controlled start receipt that binds its immutable digest, and make the receipt "
            "strictly later than registration and review."
        ),
    )


def _make_check(
    check_id: str,
    status: TestStatus,
    observed: Mapping[str, Any],
    required: Mapping[str, Any],
    *,
    evidence_digest: str | None,
    blocker: str = "",
    remedy: str = "",
) -> StageJCheck:
    if status is TestStatus.PASS:
        return StageJCheck(
            check_id=check_id,
            status=status,
            observed=observed,
            required=required,
            evidence_digest=evidence_digest,
        )
    return StageJCheck(
        check_id=check_id,
        status=status,
        observed=observed,
        required=required,
        evidence_digest=evidence_digest,
        blocker=blocker,
        remedy=remedy,
    )


# ---------------------------------------------------------------------------
# Public evaluation entry point


def _resolve_manifest_path(admission: AdmissionManifestPath | str | Path) -> tuple[Path, Path | None]:
    if isinstance(admission, AdmissionManifestPath):
        return Path(admission.manifest_path), Path(admission.sidecar_path)
    candidate = Path(admission)
    manifest_path = candidate / "manifest.json" if candidate.is_dir() else candidate
    sidecar_path = manifest_path.parent / "stage_j_prerequisites.json"
    return manifest_path, (sidecar_path if sidecar_path.is_file() else None)


def evaluate_stage_j_gate(
    bundle: NormalizedBundle,
    admission: AdmissionManifestPath | str | Path,
    receipt: StageJStartReceipt | None,
    *,
    request: ReviewedRequest | None = None,
    sidecar: StageJPrerequisites | None = None,
) -> StageJGateReport:
    """Evaluate the full Stage J admission gate for one normalized bundle.

    Re-loads and re-evaluates the Stage I manifest from disk (so a stale report,
    tampered evidence file or changed manifest cannot be reused), loads the
    Stage J prerequisite sidecar, verifies their cross-digests and evaluates the
    five Stage J checks.  ``GO`` requires a fresh Stage I ``GO`` and all five
    checks ``PASS``.
    """

    if not isinstance(bundle, NormalizedBundle):
        _wrong("E-SCHEMA-001", "/bundle", "a NormalizedBundle", type(bundle).__name__)
    if receipt is not None and not isinstance(receipt, StageJStartReceipt):
        _wrong("E-SCHEMA-001", "/receipt", "a StageJStartReceipt or None", type(receipt).__name__)
    if request is not None and not isinstance(request, ReviewedRequest):
        _wrong("E-SCHEMA-001", "/request", "a ReviewedRequest or None", type(request).__name__)
    manifest_path, sidecar_path = _resolve_manifest_path(admission)
    manifest = load_admission_manifest(manifest_path)
    g4_report = evaluate_admission(manifest)
    if sidecar is not None and not isinstance(sidecar, StageJPrerequisites):
        _wrong("E-SCHEMA-001", "/sidecar", "a StageJPrerequisites or None", type(sidecar).__name__)
    prerequisites = sidecar if sidecar is not None else (
        load_prerequisites(sidecar_path) if sidecar_path is not None else None
    )
    if prerequisites is None:
        _wrong(
            "E-REF-001",
            "/sidecar",
            "a Stage J prerequisite sidecar next to the manifest",
            "missing",
            remedy="A Stage J admission requires the separate-digest prerequisite sidecar.",
        )
    if prerequisites.bundle_digest != bundle.digest:
        _wrong(
            "E-REF-001",
            "/sidecar/bundle_digest",
            f"the evaluated bundle digest {bundle.digest}",
            prerequisites.bundle_digest,
            remedy="A sidecar built for another normalized bundle cannot be reused.",
        )
    if prerequisites.lock_digest != bundle.lock.digest:
        _wrong(
            "E-REF-001",
            "/sidecar/lock_digest",
            f"the source lock digest {bundle.lock.digest}",
            prerequisites.lock_digest,
        )
    if prerequisites.manifest_digest != manifest.digest:
        _wrong(
            "E-REF-001",
            "/sidecar/manifest_digest",
            f"the re-evaluated manifest digest {manifest.digest}",
            prerequisites.manifest_digest,
            remedy="A stale sidecar/manifest pair cannot be re-gated; rebuild the admission.",
        )
    admission_request_digest = stable_digest(dict(manifest.payload["request"]))
    if prerequisites.admission_request_digest != admission_request_digest:
        _wrong(
            "E-REF-001",
            "/sidecar/admission_request_digest",
            admission_request_digest,
            prerequisites.admission_request_digest,
        )
    checks = (
        _check_calibration(bundle, prerequisites),
        _check_panel_window(bundle, prerequisites),
        _check_confounding(bundle),
        _check_split_leakage(bundle, prerequisites),
        _check_preregister_receipt(manifest, prerequisites, receipt, request),
    )
    blockers = tuple(g4_report.blockers) + tuple(
        f"{item.check_id}: {item.blocker}" for item in checks if not item.passed
    )
    remedies = tuple(g4_report.remedies) + tuple(
        f"{item.check_id}: {item.remedy}" for item in checks if not item.passed
    )
    decision = (
        DECISION_GO
        if g4_report.go and all(item.passed for item in checks)
        else DECISION_NO_GO
    )
    receipt_digest = stable_digest(
        {
            "manifest_digest": manifest.digest,
            "sidecar_digest": prerequisites.digest,
            "bundle_digest": bundle.digest,
            "reviewed_request_digest": prerequisites.reviewed_request_digest,
            "preregistration_digest": prerequisites.preregistration_digest,
            "g4_digest": g4_report.digest,
            "decision": decision,
            "checks": [
                {"check_id": item.check_id, "status": item.status.value, "evidence_digest": item.evidence_digest}
                for item in checks
            ],
        }
    )
    return StageJGateReport(
        schema=GATE_REPORT_SCHEMA,
        g4_report=g4_report,
        g4_digest=g4_report.digest,
        g4_decision=g4_report.decision,
        bundle_digest=bundle.digest,
        manifest_digest=manifest.digest,
        sidecar_digest=prerequisites.digest,
        reviewed_request_digest=prerequisites.reviewed_request_digest,
        preregistration_digest=prerequisites.preregistration_digest,
        receipt_digest=receipt_digest,
        decision=decision,
        checks=checks,
        blockers=blockers,
        remedies=remedies,
        fit_ready=False,
        identify_ready=False,
        numeric_entry_allowed=decision == DECISION_GO,
    )


def numeric_entry(report: StageJGateReport) -> StageJNumericEntry:
    """Return the guarded numeric-entry handle for one gate report."""

    if not isinstance(report, StageJGateReport):
        _wrong("E-SCHEMA-001", "/report", "a StageJGateReport", type(report).__name__)
    return StageJNumericEntry(gate=report)


__all__ = [
    "ANCHOR_KIND",
    "GATE_REPORT_SCHEMA",
    "J_CHECK_IDS",
    "MIN_PANEL_TIMES",
    "NUMERIC_ENTRY_ACTIONS",
    "StageJCheck",
    "StageJGateReport",
    "StageJNumericEntry",
    "StageJStartReceipt",
    "evaluate_stage_j_gate",
    "numeric_entry",
]
