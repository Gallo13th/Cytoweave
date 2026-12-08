"""Stage-G G0 inference contracts: requests, gauge fixing and readiness gates.

This module is declaration-only.  It adds the immutable Stage-G request and
report objects requested by the G0 milestone together with the ``E-GAUGE-*``
extension codes, so that later constrained-fitting stages can implement
optimisation, profile likelihood and holdout against one fixed contract.

Nothing here compiles a problem, evaluates a likelihood, runs a solver or
loosens an existing gate.  The Stage-B synthetic-count :func:`cytoweave.fit`
entry point keeps its old semantics.  Readiness functions are validators: they
return :class:`FitReadinessReport` / :class:`IdentifyReadinessReport` instead of
raising, and every accepted status keeps hardware and claim restrictions
attached.

The ``E-GAUGE-*`` codes live in a separate, versioned extension catalog because
the base ``1.1.0`` error catalog in :mod:`cytoweave.errors` is the closed base
membership set.  Both the catalog and the code tuple are defined in
``errors.py`` (so the registry has no dependency on this module) and are
re-exported here unchanged.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from functools import partial
import math
import numbers
import re
from typing import Any

from .errors import (
    BASE_ERROR_CODES,
    BASE_WARNING_CODES,
    DEFAULT_ERROR_CATALOG,
    INFERENCE_ERROR_CATALOG,
    STAGE_G_ERROR_CODES,
    ContractError,
    Diagnostic,
    FrozenMap,
    Severity,
    TestStatus,
    ValidationReport,
    contract_fail,
)
from .specs import FrozenSpec, stable_digest


INFERENCE_CONTRACT_VERSION = "1.0.0"
"""Version of the Stage-G G0 declaration schema implemented here."""

TIME_KINDS = frozenset({"physical_time", "pseudotime", "untimed", "snapshot", "ordinal"})
SUPPORTED_TIME_KINDS = frozenset({"physical_time"})
OBSERVATION_SCALES = frozenset({"calibrated_absolute", "relative", "synthetic_known"})
SUPPORTED_BACKENDS = frozenset({"ODE"})
SUPPORTED_LIKELIHOODS = frozenset({"lognormal", "left_censored_lognormal"})

FIT_DISABLED_CLAIMS = (
    "absolute_concentration",
    "absolute_flux",
    "absolute_rate",
    "flux",
    "mechanistic_identification",
    "protein_activity",
    "unique_dynamics",
    "unique_mechanism",
)
"""Claims the G0 fit gate keeps closed for real fitted data."""

IDENTIFY_DISABLED_CLAIMS = FIT_DISABLED_CLAIMS + ("global_identifiability",)
"""Fit restrictions plus claims that local rank alone can never establish."""

_SHA256 = re.compile(r"[0-9a-f]{64}")
_ACCEPTED_FIT_STATUSES = frozenset({"FEASIBLE", "OPTIMUM", "IDENTIFIABLE"})


class GaugeKind(str, Enum):
    """How an unidentifiable response/scale nuisance is fixed."""

    EXTERNAL_CALIBRATION = "external_calibration"
    FIXED_VALUE = "fixed_value"
    REFERENCE_CONDITION = "reference_condition"


class FitStatus(str, Enum):
    """Nested outcome vocabulary; ``IDENTIFIABLE`` is strictly stronger."""

    NOT_TESTABLE = "NOT_TESTABLE"
    FEASIBLE = "FEASIBLE"
    OPTIMUM = "OPTIMUM"
    IDENTIFIABLE = "IDENTIFIABLE"


# ---------------------------------------------------------------------------
# Small local validation helpers


_fail = partial(contract_fail, stage="fit")


def _brief(value: Any, limit: int = 160) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    text = repr(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _text(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        _fail("E-SCHEMA-001", path, "a non-empty string", value)
    return value


def _optional_text(value: Any, path: str) -> str | None:
    if value is None:
        return None
    return _text(value, path)


def _sha256(value: Any, path: str, *, optional: bool = False) -> str | None:
    if value is None and optional:
        return None
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        _fail("E-SCHEMA-001", path, "a lowercase SHA-256 hex digest", value)
    return value


def _count(value: Any, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or int(value) < 0:
        _fail("E-SCHEMA-001", path, "a non-negative integer", value)
    return int(value)


def _optional_count(value: Any, path: str) -> int | None:
    if value is None:
        return None
    return _count(value, path)


def _boolean(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        _fail("E-SCHEMA-001", path, "a boolean", value)
    return value


def _enum(enum_type: type[Enum], value: Any, path: str) -> Any:
    try:
        return enum_type(value)
    except (TypeError, ValueError):
        _fail("E-SCHEMA-001", path, f"one of {[item.value for item in enum_type]}", value)


def _mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _fail("E-SCHEMA-001", path, "a mapping", value)
    return value


def _claim(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        _fail("E-SCHEMA-001", path, "a non-empty claim ID", value)
    return value.strip().lower().replace("-", "_").replace(" ", "_")


def _claims(value: Any, path: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        _fail("E-SCHEMA-001", path, "an ordered sequence of claim IDs", value)
    claims = tuple(_claim(item, f"{path}/{index}") for index, item in enumerate(value))
    if len(set(claims)) != len(claims):
        _fail("E-SCHEMA-001", path, "unique claim IDs", claims)
    return claims


def _unique_ids(value: Any, path: str, expected: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        _fail("E-SCHEMA-001", path, expected, value)
    identifiers = tuple(_text(item, f"{path}/{index}") for index, item in enumerate(value))
    if len(set(identifiers)) != len(identifiers):
        _fail("E-SCHEMA-001", path, f"unique {expected}", identifiers)
    return identifiers


def _optional_positive(value: Any, path: str, code: str) -> float | None:
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, numbers.Real)
        or not math.isfinite(float(value))
        or float(value) <= 0
    ):
        _fail(code, path, "a finite positive number", value)
    return float(value)


def _finite_or_none(value: Any, path: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(float(value)):
        _fail("E-NUM-001", path, "a finite number", value)
    return float(value)


def _diagnostic(
    code: str,
    path: str,
    expected: Any,
    actual: Any,
    *,
    stage: str = "fit",
    claim_ids: Iterable[str] = (),
    remedy: str = "",
    severity: Severity = Severity.ERROR,
) -> Diagnostic:
    scope = stage if severity is Severity.ERROR else None
    return Diagnostic(
        code=code,
        severity=severity,
        stage=stage,
        path=path,
        object_ref=("inference_contract",),
        expected=expected,
        actual=_brief(actual),
        blocking_scope=scope,
        claim_ids=tuple(claim_ids),
        remedy=remedy,
    )


def _check(
    check_id: str,
    status: TestStatus | str,
    *,
    codes: Iterable[str] = (),
    reason: str = "",
    claim_ids: Iterable[str] = (),
) -> "ReadinessCheck":
    return ReadinessCheck(
        check_id=check_id,
        status=status,
        diagnostic_codes=tuple(codes),
        reason=reason,
        claim_ids=tuple(claim_ids),
    )


def _status_from_checks(
    checks: Sequence["ReadinessCheck"], diagnostics: Sequence[Diagnostic]
) -> TestStatus:
    if any(item.severity is Severity.ERROR for item in diagnostics):
        return TestStatus.FAIL
    statuses = {item.status for item in checks}
    if TestStatus.FAIL in statuses:
        return TestStatus.FAIL
    if TestStatus.NUMERICALLY_UNRESOLVED in statuses:
        return TestStatus.NUMERICALLY_UNRESOLVED
    if TestStatus.NOT_TESTABLE in statuses:
        return TestStatus.NOT_TESTABLE
    return TestStatus.PASS


# ---------------------------------------------------------------------------
# Shared contract digest


class _DigestMixin:
    """Mixin: the deterministic content digest of one frozen contract object.

    ``EvidenceReference`` cannot use this mixin because it owns a ``digest``
    field; it exposes the same computation as ``digest_value`` instead.
    """

    @property
    def digest(self) -> str:
        return stable_digest(self)


# ---------------------------------------------------------------------------
# Gauge fixing


@dataclass(frozen=True)
class GaugeFixing(_DigestMixin, FrozenSpec):
    """One explicit fixing of an unidentifiable scale/response nuisance.

    ``external_calibration`` is the only absolute kind and must carry a content
    digest for the calibration evidence plus the calibrated unit.
    ``fixed_value`` pins the nuisance (for example response scale ``1.0``) and
    ``reference_condition`` normalises to a declared reference condition.  Both
    of the latter leave absolute concentration/rate claims unidentifiable.
    """

    nuisance_ref: str
    kind: GaugeKind | str
    value: float | None = None
    unit: str | None = None
    evidence: Mapping[str, Any] = FrozenMap()
    reason: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "nuisance_ref", _text(self.nuisance_ref, "/nuisance_ref"))
        kind = _enum(GaugeKind, self.kind, "/kind")
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "value", _optional_positive(self.value, "/value", "E-GAUGE-001"))
        object.__setattr__(self, "unit", _optional_text(self.unit, "/unit"))
        if not isinstance(self.reason, str):
            _fail("E-SCHEMA-001", "/reason", "a string", self.reason)
        object.__setattr__(self, "evidence", FrozenMap(_mapping(self.evidence, "/evidence")))
        if kind is GaugeKind.FIXED_VALUE and self.value is None:
            _fail(
                "E-GAUGE-001", "/value", "an explicit finite positive fixed value",
                None, remedy="A gauge fixing cannot be declared without its fixed value.",
            )
        if kind is GaugeKind.EXTERNAL_CALIBRATION:
            if self.value is None:
                _fail(
                    "E-GAUGE-001", "/value", "the calibrated scale value",
                    None, remedy="External calibration must declare the calibrated scale value.",
                )
            if self.unit is None:
                _fail(
                    "E-GAUGE-001", "/unit", "the calibrated absolute unit",
                    None, remedy="External calibration claims an absolute scale and needs a unit.",
                )
            evidence = dict(self.evidence)
            digest = evidence.get("sha256", evidence.get("digest"))
            if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
                _fail(
                    "E-GAUGE-001", "/evidence", "calibration evidence carrying a lowercase SHA-256 digest",
                    evidence, remedy="Spike-in/calibration curves must be byte-addressable evidence.",
                )
        super().__post_init__()

    @property
    def absolute(self) -> bool:
        """Whether this fixing establishes an absolute measurement scale."""

        return self.kind is GaugeKind.EXTERNAL_CALIBRATION

    @property
    def fixed(self) -> bool:
        return True


# ---------------------------------------------------------------------------
# Fit request


@dataclass(frozen=True)
class FitRequest(_DigestMixin, FrozenSpec):
    """An immutable request for one constrained-kinetics fit (G2+).

    The request declares only what the future fit may consume.  It never
    carries a compiled problem, a likelihood value or a mutable optimizer; the
    readiness gates below decide whether it is admissible.
    """

    request_id: str
    problem_digest: str
    data_digest: str
    parameter_order: tuple[str, ...]
    n_effective_observations: int
    time_kind: str
    observation_scale: str
    likelihood_ref: str
    likelihood_contributions: tuple[str, ...]
    response_nuisance_ref: str | None = None
    gauge_fixings: tuple[GaugeFixing, ...] = ()
    backend: str = "ODE"
    calibration_digest: str | None = None
    hard_constraint_refs: tuple[str, ...] = ()
    soft_constraint_refs: tuple[str, ...] = ()
    soft_differentiable: bool = True
    claims: tuple[str, ...] = ()
    inference_spec: Mapping[str, Any] = FrozenMap()
    evidence: Mapping[str, Any] = FrozenMap()

    def __post_init__(self) -> None:
        object.__setattr__(self, "request_id", _text(self.request_id, "/request_id"))
        object.__setattr__(self, "problem_digest", _sha256(self.problem_digest, "/problem_digest"))
        object.__setattr__(self, "data_digest", _sha256(self.data_digest, "/data_digest"))
        object.__setattr__(
            self,
            "calibration_digest",
            _sha256(self.calibration_digest, "/calibration_digest", optional=True),
        )
        object.__setattr__(
            self, "parameter_order",
            _unique_ids(self.parameter_order, "/parameter_order", "trainable parameter IDs"),
        )
        object.__setattr__(
            self, "n_effective_observations",
            _count(self.n_effective_observations, "/n_effective_observations"),
        )
        if self.time_kind not in TIME_KINDS:
            _fail("E-SCHEMA-001", "/time_kind", sorted(TIME_KINDS), self.time_kind)
        if self.observation_scale not in OBSERVATION_SCALES:
            _fail("E-SCHEMA-001", "/observation_scale", sorted(OBSERVATION_SCALES), self.observation_scale)
        object.__setattr__(self, "likelihood_ref", _text(self.likelihood_ref, "/likelihood_ref"))
        contributions = _unique_ids(
            self.likelihood_contributions,
            "/likelihood_contributions",
            "likelihood contribution IDs",
        )
        if not contributions:
            _fail(
                "E-SCHEMA-001", "/likelihood_contributions",
                "a non-empty ordered contribution sequence", contributions,
                remedy="Every conditional likelihood must enter the objective exactly once.",
            )
        object.__setattr__(self, "likelihood_contributions", contributions)
        object.__setattr__(
            self, "response_nuisance_ref",
            _optional_text(self.response_nuisance_ref, "/response_nuisance_ref"),
        )
        fixings = tuple(self.gauge_fixings)
        if not all(isinstance(item, GaugeFixing) for item in fixings):
            _fail("E-SCHEMA-001", "/gauge_fixings", "GaugeFixing entries", fixings)
        nuisances = tuple(item.nuisance_ref for item in fixings)
        if len(set(nuisances)) != len(nuisances):
            _fail(
                "E-GAUGE-002", "/gauge_fixings",
                "at most one fixing per nuisance reference", nuisances,
                remedy="Conflicting gauge fixings make the scale ambiguous.",
            )
        object.__setattr__(self, "gauge_fixings", fixings)
        object.__setattr__(self, "backend", _text(self.backend, "/backend"))
        object.__setattr__(
            self, "hard_constraint_refs",
            _unique_ids(self.hard_constraint_refs, "/hard_constraint_refs", "HARD constraint IDs"),
        )
        object.__setattr__(
            self, "soft_constraint_refs",
            _unique_ids(self.soft_constraint_refs, "/soft_constraint_refs", "SOFT constraint IDs"),
        )
        overlap = sorted(set(self.hard_constraint_refs) & set(self.soft_constraint_refs))
        if overlap:
            _fail(
                "E-SCHEMA-001", "/soft_constraint_refs",
                "HARD and SOFT constraint declarations disjoint", overlap,
            )
        object.__setattr__(self, "soft_differentiable", _boolean(self.soft_differentiable, "/soft_differentiable"))
        object.__setattr__(self, "claims", _claims(self.claims, "/claims"))
        object.__setattr__(self, "inference_spec", FrozenMap(_mapping(self.inference_spec, "/inference_spec")))
        object.__setattr__(self, "evidence", FrozenMap(_mapping(self.evidence, "/evidence")))
        super().__post_init__()

    @property
    def n_trainable_parameters(self) -> int:
        return len(self.parameter_order)


# ---------------------------------------------------------------------------
# Readiness reports


@dataclass(frozen=True)
class ReadinessCheck(FrozenSpec):
    """One named gate result with the codes and claims it affects."""

    check_id: str
    status: TestStatus | str
    diagnostic_codes: tuple[str, ...] = ()
    reason: str = ""
    claim_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "check_id", _text(self.check_id, "/check_id"))
        object.__setattr__(self, "status", _enum(TestStatus, self.status, "/status"))
        codes = tuple(self.diagnostic_codes)
        if not all(isinstance(item, str) and item for item in codes):
            _fail("E-SCHEMA-001", "/diagnostic_codes", "non-empty diagnostic codes", codes)
        object.__setattr__(self, "diagnostic_codes", codes)
        if not isinstance(self.reason, str):
            _fail("E-SCHEMA-001", "/reason", "a string", self.reason)
        object.__setattr__(self, "claim_ids", tuple(self.claim_ids))
        super().__post_init__()


@dataclass(frozen=True)
class EvidenceReference(FrozenSpec):
    """A digest-bound report reference with an explicit non-PASS reason."""

    evidence_id: str
    status: TestStatus | str
    digest: str | None = None
    reason: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "evidence_id", _text(self.evidence_id, "/evidence_id"))
        status = _enum(TestStatus, self.status, "/status")
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "digest", _sha256(self.digest, "/digest", optional=True))
        if not isinstance(self.reason, str):
            _fail("E-SCHEMA-001", "/reason", "a string", self.reason)
        if status is TestStatus.PASS and self.digest is None:
            _fail(
                "E-REF-001", "/digest", "a content digest for a PASS evidence reference",
                None, remedy="A PASS report must bind the bytes it evaluated.",
            )
        if status is not TestStatus.PASS and not self.reason.strip():
            _fail(
                "E-SCHEMA-001", "/reason",
                "an explicit reason for a non-PASS evidence reference", None,
                remedy="Required-but-untestable evidence must say why rather than pass silently.",
            )
        super().__post_init__()

    @property
    def digest_value(self) -> str:
        # ``EvidenceReference`` owns a ``digest`` field, so its content digest
        # cannot be named ``digest`` and does not use ``_DigestMixin``.
        return stable_digest(self)


@dataclass(frozen=True)
class FitReadinessReport(_DigestMixin, FrozenSpec):
    """Capability boundary in front of any constrained fit; never a fit result."""

    request_digest: str
    fit_ready: bool
    status: TestStatus | str
    time_kind: str
    n_effective_observations: int
    n_trainable_parameters: int
    gauge_fixed: bool
    checks: tuple[ReadinessCheck, ...]
    disabled_claims: tuple[str, ...]
    validation: ValidationReport

    def __post_init__(self) -> None:
        object.__setattr__(self, "request_digest", _sha256(self.request_digest, "/request_digest"))
        object.__setattr__(self, "fit_ready", _boolean(self.fit_ready, "/fit_ready"))
        object.__setattr__(self, "status", _enum(TestStatus, self.status, "/status"))
        object.__setattr__(self, "time_kind", _text(self.time_kind, "/time_kind"))
        object.__setattr__(
            self, "n_effective_observations",
            _count(self.n_effective_observations, "/n_effective_observations"),
        )
        object.__setattr__(
            self, "n_trainable_parameters",
            _count(self.n_trainable_parameters, "/n_trainable_parameters"),
        )
        object.__setattr__(self, "gauge_fixed", _boolean(self.gauge_fixed, "/gauge_fixed"))
        checks = tuple(self.checks)
        if not all(isinstance(item, ReadinessCheck) for item in checks):
            _fail("E-SCHEMA-001", "/checks", "ReadinessCheck entries", checks)
        object.__setattr__(self, "checks", checks)
        object.__setattr__(self, "disabled_claims", _claims(self.disabled_claims, "/disabled_claims"))
        if not isinstance(self.validation, ValidationReport):
            _fail("E-SCHEMA-001", "/validation", "a ValidationReport", type(self.validation).__name__)
        if self.fit_ready and not self.validation.ok:
            _fail(
                "E-SCHEMA-001", "/fit_ready",
                "fit_ready=False while the validation report has errors", self.validation.errors,
            )
        if self.fit_ready and self.status is not TestStatus.PASS:
            _fail("E-SCHEMA-001", "/status", "PASS for a fit-ready request", self.status)
        if not self.fit_ready and self.status is TestStatus.PASS:
            _fail("E-SCHEMA-001", "/status", "a non-PASS status when fit_ready=False", self.status)
        super().__post_init__()

    @property
    def ok(self) -> bool:
        return self.fit_ready

    @property
    def blocker_codes(self) -> tuple[str, ...]:
        return tuple(diagnostic.code for diagnostic in self.validation.errors)

    @property
    def failed_checks(self) -> tuple[str, ...]:
        return tuple(
            item.check_id
            for item in self.checks
            if item.status in (TestStatus.FAIL, TestStatus.NOT_TESTABLE, TestStatus.NUMERICALLY_UNRESOLVED)
        )


@dataclass(frozen=True)
class IdentifyReadinessReport(_DigestMixin, FrozenSpec):
    """Local identification gate; full local rank is not a global proof."""

    request_digest: str
    identify_ready: bool
    status: TestStatus | str
    n_effective_observations: int
    n_trainable_parameters: int
    local_rank: int | None
    n_null_directions: int | None
    condition_number: float | None
    checks: tuple[ReadinessCheck, ...]
    disabled_claims: tuple[str, ...]
    validation: ValidationReport
    rank_report: EvidenceReference | None = None
    profile_report: EvidenceReference | None = None
    holdout_report: EvidenceReference | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "request_digest", _sha256(self.request_digest, "/request_digest"))
        object.__setattr__(self, "identify_ready", _boolean(self.identify_ready, "/identify_ready"))
        object.__setattr__(self, "status", _enum(TestStatus, self.status, "/status"))
        object.__setattr__(
            self, "n_effective_observations",
            _count(self.n_effective_observations, "/n_effective_observations"),
        )
        object.__setattr__(
            self, "n_trainable_parameters",
            _count(self.n_trainable_parameters, "/n_trainable_parameters"),
        )
        local_rank = _optional_count(self.local_rank, "/local_rank")
        if local_rank is not None and local_rank > self.n_trainable_parameters:
            _fail(
                "E-SCHEMA-001", "/local_rank",
                "a rank no larger than the number of trainable parameters", local_rank,
            )
        object.__setattr__(self, "local_rank", local_rank)
        null_directions = _optional_count(self.n_null_directions, "/n_null_directions")
        if null_directions is not None and null_directions > self.n_trainable_parameters:
            _fail(
                "E-SCHEMA-001", "/n_null_directions",
                "a null-space dimension no larger than the parameter count", null_directions,
            )
        object.__setattr__(self, "n_null_directions", null_directions)
        object.__setattr__(self, "condition_number", _finite_or_none(self.condition_number, "/condition_number"))
        checks = tuple(self.checks)
        if not all(isinstance(item, ReadinessCheck) for item in checks):
            _fail("E-SCHEMA-001", "/checks", "ReadinessCheck entries", checks)
        object.__setattr__(self, "checks", checks)
        object.__setattr__(self, "disabled_claims", _claims(self.disabled_claims, "/disabled_claims"))
        if not isinstance(self.validation, ValidationReport):
            _fail("E-SCHEMA-001", "/validation", "a ValidationReport", type(self.validation).__name__)
        for name in ("rank_report", "profile_report", "holdout_report"):
            reference = getattr(self, name)
            if reference is not None and not isinstance(reference, EvidenceReference):
                _fail("E-SCHEMA-001", f"/{name}", "EvidenceReference or None", type(reference).__name__)
        if self.identify_ready and not self.validation.ok:
            _fail(
                "E-SCHEMA-001", "/identify_ready",
                "identify_ready=False while the validation report has errors", self.validation.errors,
            )
        if self.identify_ready and self.status is not TestStatus.PASS:
            _fail("E-SCHEMA-001", "/status", "PASS for an identify-ready request", self.status)
        if not self.identify_ready and self.status is TestStatus.PASS:
            _fail("E-SCHEMA-001", "/status", "a non-PASS status when identify_ready=False", self.status)
        super().__post_init__()

    @property
    def ok(self) -> bool:
        return self.identify_ready

    @property
    def blocker_codes(self) -> tuple[str, ...]:
        return tuple(diagnostic.code for diagnostic in self.validation.errors)

    @property
    def failed_checks(self) -> tuple[str, ...]:
        return tuple(
            item.check_id
            for item in self.checks
            if item.status in (TestStatus.FAIL, TestStatus.NOT_TESTABLE, TestStatus.NUMERICALLY_UNRESOLVED)
        )


# ---------------------------------------------------------------------------
# Fit report


@dataclass(frozen=True)
class FitReport(_DigestMixin, FrozenSpec):
    """A declared Stage-G fit outcome; G0 does not execute or fill one.

    Construction enforces the claim hierarchy: no accepted status before the
    fit-readiness gate, no ``IDENTIFIABLE`` status before identification
    evidence, no point estimate for ``NOT_TESTABLE``, and no HARD-constraint
    violation hidden under an accepted optimum.
    """

    request_digest: str
    parameter_order: tuple[str, ...]
    status: FitStatus | str
    readiness: FitReadinessReport
    identification: IdentifyReadinessReport | None = None
    parameter_estimates: Mapping[str, Any] = FrozenMap()
    gauge_fixings: tuple[GaugeFixing, ...] = ()
    hard_constraint_status: TestStatus | str = TestStatus.PASS
    objective: Mapping[str, Any] = FrozenMap()
    claims: tuple[str, ...] = ()
    validation: ValidationReport = ValidationReport()

    def __post_init__(self) -> None:
        object.__setattr__(self, "request_digest", _sha256(self.request_digest, "/request_digest"))
        object.__setattr__(
            self, "parameter_order",
            _unique_ids(self.parameter_order, "/parameter_order", "trainable parameter IDs"),
        )
        status = _enum(FitStatus, self.status, "/status")
        object.__setattr__(self, "status", status)
        if not isinstance(self.readiness, FitReadinessReport):
            _fail("E-SCHEMA-001", "/readiness", "a FitReadinessReport", type(self.readiness).__name__)
        if self.readiness.request_digest != self.request_digest:
            _fail(
                "E-REF-001", "/readiness/request_digest",
                self.request_digest, self.readiness.request_digest,
                remedy="A fit report cannot borrow readiness from another request.",
            )
        if self.identification is not None:
            if not isinstance(self.identification, IdentifyReadinessReport):
                _fail(
                    "E-SCHEMA-001", "/identification",
                    "IdentifyReadinessReport or None", type(self.identification).__name__,
                )
            if self.identification.request_digest != self.request_digest:
                _fail(
                    "E-REF-001", "/identification/request_digest",
                    self.request_digest, self.identification.request_digest,
                )
        estimates = _mapping(self.parameter_estimates, "/parameter_estimates")
        unknown = sorted(set(estimates) - set(self.parameter_order))
        if unknown:
            _fail(
                "E-SCHEMA-001", "/parameter_estimates",
                "estimates only for declared trainable parameters", unknown,
            )
        for name, estimate in estimates.items():
            estimate = _mapping(estimate, f"/parameter_estimates/{name}")
            if "value" not in estimate:
                _fail("E-SCHEMA-001", f"/parameter_estimates/{name}/value", "a declared value", None)
            value = estimate["value"]
            if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(float(value)):
                _fail("E-NUM-001", f"/parameter_estimates/{name}/value", "a finite value", value)
        object.__setattr__(self, "parameter_estimates", FrozenMap(estimates))
        fixings = tuple(self.gauge_fixings)
        if not all(isinstance(item, GaugeFixing) for item in fixings):
            _fail("E-SCHEMA-001", "/gauge_fixings", "GaugeFixing entries", fixings)
        object.__setattr__(self, "gauge_fixings", fixings)
        object.__setattr__(
            self, "hard_constraint_status",
            _enum(TestStatus, self.hard_constraint_status, "/hard_constraint_status"),
        )
        object.__setattr__(self, "objective", FrozenMap(_mapping(self.objective, "/objective")))
        object.__setattr__(self, "claims", _claims(self.claims, "/claims"))
        if not isinstance(self.validation, ValidationReport):
            _fail("E-SCHEMA-001", "/validation", "a ValidationReport", type(self.validation).__name__)
        disabled = set(FIT_DISABLED_CLAIMS)
        disabled.update(self.readiness.disabled_claims)
        if self.identification is not None:
            disabled.update(self.identification.disabled_claims)
        blocked = sorted(set(self.claims) & disabled)
        if blocked:
            _fail(
                "E-CLAIM-001", "/claims",
                "claims allowed by this readiness gate", blocked,
                stage="claim",
                remedy="Failed or disabled claims must be withdrawn, not relabelled.",
            )
        if not self.validation.ok and status.value in _ACCEPTED_FIT_STATUSES:
            _fail(
                "E-CLAIM-001", "/status",
                "NOT_TESTABLE while the report carries errors", status.value, stage="claim",
            )
        if status.value in _ACCEPTED_FIT_STATUSES and not self.readiness.fit_ready:
            _fail(
                "E-CLAIM-001", "/status",
                "a fit status only after fit_ready=True", status.value, stage="claim",
            )
        if status is FitStatus.IDENTIFIABLE:
            if self.identification is None or not self.identification.identify_ready:
                _fail(
                    "E-CLAIM-001", "/status",
                    "IDENTIFIABLE only with a passing identification gate", status.value,
                    stage="claim",
                )
        if status is FitStatus.NOT_TESTABLE and estimates:
            _fail(
                "E-CLAIM-001", "/parameter_estimates",
                "no point estimate for a NOT_TESTABLE fit", sorted(estimates), stage="claim",
            )
        if status.value in _ACCEPTED_FIT_STATUSES and not estimates:
            _fail(
                "E-SCHEMA-001", "/parameter_estimates",
                "finite point estimates for an accepted fit status", None,
            )
        if (
            self.hard_constraint_status is TestStatus.FAIL
            and status.value in _ACCEPTED_FIT_STATUSES
        ):
            _fail(
                "E-STATE-001", "/hard_constraint_status",
                "HARD constraints satisfied for every accepted iterate", "FAIL",
                remedy="HARD feasibility cannot degrade into an objective penalty.",
            )
        super().__post_init__()

    @property
    def fit_ready(self) -> bool:
        return self.readiness.fit_ready

    @property
    def identify_ready(self) -> bool:
        return self.identification is not None and self.identification.identify_ready

    @property
    def disabled_claims(self) -> tuple[str, ...]:
        disabled = set(FIT_DISABLED_CLAIMS) | set(self.readiness.disabled_claims)
        if self.identification is not None:
            disabled.update(self.identification.disabled_claims)
        return tuple(sorted(disabled))

    @property
    def blocker_codes(self) -> tuple[str, ...]:
        return tuple(diagnostic.code for diagnostic in self.validation.errors)


# ---------------------------------------------------------------------------
# Readiness gates


def _validate_request_type(request: Any) -> FitRequest:
    if not isinstance(request, FitRequest):
        _fail("E-SCHEMA-001", "/request", "a FitRequest", type(request).__name__)
    return request


def assess_fit_readiness(request: FitRequest) -> FitReadinessReport:
    """Return the G0 fit gate for ``request`` without executing a fit.

    FAIL means the request violates a structural contract; NOT_TESTABLE means
    the declared evidence cannot support the requested kinetics (for example
    ``n_effective_observations <= n_trainable_parameters``).  Warnings never
    become success evidence and ``NOT_TESTABLE`` never becomes ``PASS``.
    """

    request = _validate_request_type(request)
    diagnostics: list[Diagnostic] = []
    checks: list[ReadinessCheck] = []
    claims = request.claims

    physical_time = request.time_kind in SUPPORTED_TIME_KINDS
    checks.append(_check(
        "time_semantics",
        TestStatus.PASS if physical_time else TestStatus.FAIL,
        codes=() if physical_time else ("E-TIME-001",),
        reason=(
            "physical time grid declared"
            if physical_time
            else f"{request.time_kind!r} cannot identify kinetic rates or time constants"
        ),
        claim_ids=() if physical_time else claims,
    ))
    if not physical_time:
        diagnostics.append(_diagnostic(
            "E-TIME-001", "/time_kind", "physical_time", request.time_kind,
            claim_ids=claims,
            remedy="Untimed, ordinal or pseudotime layouts cannot justify a physical-time fit.",
        ))

    backend_supported = request.backend in SUPPORTED_BACKENDS
    checks.append(_check(
        "backend_capability",
        TestStatus.PASS if backend_supported else TestStatus.FAIL,
        codes=() if backend_supported else ("E-CAP-001",),
        reason=(
            "ODE forward sensitivity declared"
            if backend_supported
            else f"unsupported fitting backend {request.backend!r}"
        ),
        claim_ids=() if backend_supported else claims,
    ))
    if not backend_supported:
        diagnostics.append(_diagnostic(
            "E-CAP-001", "/backend", sorted(SUPPORTED_BACKENDS), request.backend,
            claim_ids=claims, remedy="No automatic backend substitution is allowed.",
        ))

    likelihood_supported = request.likelihood_ref in SUPPORTED_LIKELIHOODS
    checks.append(_check(
        "likelihood_support",
        TestStatus.PASS if likelihood_supported else TestStatus.FAIL,
        codes=() if likelihood_supported else ("E-CAP-001",),
        reason=(
            "supported intensity likelihood declared"
            if likelihood_supported
            else f"unsupported first-slice likelihood {request.likelihood_ref!r}"
        ),
        claim_ids=() if likelihood_supported else claims,
    ))
    if not likelihood_supported:
        diagnostics.append(_diagnostic(
            "E-CAP-001", "/likelihood_ref", sorted(SUPPORTED_LIKELIHOODS),
            request.likelihood_ref, claim_ids=claims,
        ))

    unique_contributions = len(set(request.likelihood_contributions)) == len(request.likelihood_contributions)
    checks.append(_check(
        "likelihood_uniqueness",
        TestStatus.PASS if unique_contributions else TestStatus.FAIL,
        codes=() if unique_contributions else ("E-SCHEMA-001",),
        reason=(
            "each conditional likelihood enters exactly once"
            if unique_contributions
            else "duplicate likelihood contribution IDs"
        ),
        claim_ids=() if unique_contributions else claims,
    ))
    if not unique_contributions:
        diagnostics.append(_diagnostic(
            "E-SCHEMA-001", "/likelihood_contributions",
            "unique contribution IDs", request.likelihood_contributions,
            claim_ids=claims,
        ))

    soft_supported = not request.soft_constraint_refs or request.soft_differentiable
    checks.append(_check(
        "soft_constraint_capability",
        TestStatus.PASS if soft_supported else TestStatus.FAIL,
        codes=() if soft_supported else ("E-CAP-001",),
        reason=(
            "declared SOFT terms are differentiable"
            if soft_supported
            else "SOFT terms declared without a differentiable objective path"
        ),
        claim_ids=() if soft_supported else claims,
    ))
    if not soft_supported:
        diagnostics.append(_diagnostic(
            "E-CAP-001", "/soft_differentiable",
            "a differentiable SOFT objective contribution", request.soft_differentiable,
            claim_ids=claims,
            remedy="Unsupported SOFT terms cannot be silently dropped from the objective.",
        ))

    gauge_fixed = True
    gauge_reason = "no relative response-scale nuisance declared"
    if request.observation_scale == "relative":
        if request.response_nuisance_ref is None:
            gauge_fixed = False
            gauge_reason = "relative observations need an explicit response nuisance reference"
        else:
            matching = tuple(
                fixing
                for fixing in request.gauge_fixings
                if fixing.nuisance_ref == request.response_nuisance_ref
            )
            gauge_fixed = bool(matching)
            gauge_reason = (
                f"gauge fixed for {request.response_nuisance_ref!r}"
                if matching
                else f"no gauge fixing for {request.response_nuisance_ref!r}"
            )
    checks.append(_check(
        "gauge_fixing",
        TestStatus.PASS if gauge_fixed else TestStatus.FAIL,
        codes=() if gauge_fixed else ("E-GAUGE-001",),
        reason=gauge_reason,
        claim_ids=() if gauge_fixed else claims,
    ))
    if not gauge_fixed:
        diagnostics.append(_diagnostic(
            "E-GAUGE-001", "/gauge_fixings",
            {"observation_scale": "relative", "fixed_nuisance_ref": request.response_nuisance_ref},
            tuple(item.nuisance_ref for item in request.gauge_fixings),
            claim_ids=claims,
            remedy="Fix the response scale or supply external calibration evidence before fitting.",
        ))

    if request.observation_scale == "calibrated_absolute":
        calibrated = request.calibration_digest is not None
        calibration_reason = (
            "absolute scale is bound to declared calibration evidence"
            if calibrated
            else "an absolute observation scale needs calibration evidence"
        )
    else:
        calibrated = True
        calibration_reason = "no absolute observation scale declared"
    checks.append(_check(
        "calibration_evidence",
        TestStatus.PASS if calibrated else TestStatus.FAIL,
        codes=() if calibrated else ("E-GAUGE-001",),
        reason=calibration_reason,
        claim_ids=() if calibrated else claims,
    ))
    if not calibrated:
        diagnostics.append(_diagnostic(
            "E-GAUGE-001", "/calibration_digest",
            "a calibration content digest for a calibrated_absolute scale", None,
            claim_ids=claims,
            remedy="Absolute scales need byte-addressable spike-in or calibration evidence.",
        ))

    disabled_claims = tuple(sorted(FIT_DISABLED_CLAIMS))
    blocked_claims = sorted(set(claims) & set(FIT_DISABLED_CLAIMS))
    claims_supported = not blocked_claims
    checks.append(_check(
        "claim_scope",
        TestStatus.PASS if claims_supported else TestStatus.FAIL,
        codes=() if claims_supported else ("E-CLAIM-001",),
        reason=(
            "all requested claims are inside the G0 fit scope"
            if claims_supported
            else f"claims disabled by the G0 fit gate: {blocked_claims}"
        ),
        claim_ids=tuple(blocked_claims),
    ))
    if not claims_supported:
        diagnostics.append(_diagnostic(
            "E-CLAIM-001", "/claims", "claims allowed by the G0 fit gate", blocked_claims,
            stage="claim", claim_ids=tuple(blocked_claims),
            remedy="Withdraw absolute/mechanism/protein-activity claims for fitted data.",
        ))

    sufficient = request.n_effective_observations > request.n_trainable_parameters
    checks.append(_check(
        "observations_sufficiency",
        TestStatus.PASS if sufficient else TestStatus.NOT_TESTABLE,
        codes=(),
        reason=(
            f"{request.n_effective_observations} effective observations exceed "
            f"{request.n_trainable_parameters} trainable parameters"
            if sufficient
            else (
                f"{request.n_effective_observations} effective observations cannot support "
                f"{request.n_trainable_parameters} trainable parameters"
            )
        ),
        claim_ids=() if sufficient else claims,
    ))

    status = _status_from_checks(checks, diagnostics)
    validation = ValidationReport(tuple(diagnostics))
    return FitReadinessReport(
        request_digest=request.digest,
        fit_ready=status is TestStatus.PASS and validation.ok,
        status=status,
        time_kind=request.time_kind,
        n_effective_observations=request.n_effective_observations,
        n_trainable_parameters=request.n_trainable_parameters,
        gauge_fixed=gauge_fixed,
        checks=tuple(checks),
        disabled_claims=disabled_claims,
        validation=validation,
    )


def _evidence_readiness(
    check_id: str, reference: EvidenceReference | None, claim_ids: Iterable[str]
) -> ReadinessCheck:
    if reference is None:
        return _check(
            check_id,
            TestStatus.NOT_TESTABLE,
            reason=f"{check_id} evidence report is missing",
            claim_ids=claim_ids,
        )
    reason = reference.reason or f"{check_id} report status is {reference.status.value}"
    return _check(check_id, reference.status, reason=reason, claim_ids=claim_ids)


def assess_identify_readiness(
    request: FitRequest,
    *,
    rank_report: EvidenceReference | None = None,
    profile_report: EvidenceReference | None = None,
    holdout_report: EvidenceReference | None = None,
    local_rank: int | None = None,
    n_null_directions: int | None = None,
    condition_number: float | None = None,
    fit_readiness: FitReadinessReport | None = None,
) -> IdentifyReadinessReport:
    """Return the G0 identification gate over supplied rank/profile/holdout evidence.

    Local full rank is necessary but never a global uniqueness proof, so the
    report keeps ``global_identifiability`` disabled and requires digest-bound
    rank, profile and holdout references before ``identify_ready`` can pass.
    """

    request = _validate_request_type(request)
    if fit_readiness is None:
        fit_readiness = assess_fit_readiness(request)
    elif not isinstance(fit_readiness, FitReadinessReport):
        _fail("E-SCHEMA-001", "/fit_readiness", "a FitReadinessReport", type(fit_readiness).__name__)
    if fit_readiness.request_digest != request.digest:
        _fail(
            "E-REF-001", "/fit_readiness/request_digest",
            request.digest, fit_readiness.request_digest,
            remedy="Identification evidence cannot be reused across requests.",
        )
    local_rank = _optional_count(local_rank, "/local_rank")
    n_trainable = request.n_trainable_parameters
    if local_rank is not None and local_rank > n_trainable:
        _fail(
            "E-SCHEMA-001", "/local_rank",
            "a rank no larger than the number of trainable parameters", local_rank,
        )
    n_null_directions = _optional_count(n_null_directions, "/n_null_directions")
    if n_null_directions is not None and n_null_directions > n_trainable:
        _fail(
            "E-SCHEMA-001", "/n_null_directions",
            "a null-space dimension no larger than the parameter count", n_null_directions,
        )
    condition_number = _finite_or_none(condition_number, "/condition_number")
    for name, reference in (
        ("rank_report", rank_report),
        ("profile_report", profile_report),
        ("holdout_report", holdout_report),
    ):
        if reference is not None and not isinstance(reference, EvidenceReference):
            _fail("E-SCHEMA-001", f"/{name}", "EvidenceReference or None", type(reference).__name__)

    claims = request.claims
    diagnostics: list[Diagnostic] = list(fit_readiness.validation.diagnostics)
    checks: list[ReadinessCheck] = []

    if fit_readiness.fit_ready:
        fit_check = _check("fit_readiness", TestStatus.PASS, reason="fit gate passed")
    elif fit_readiness.status is TestStatus.FAIL:
        fit_check = _check(
            "fit_readiness", TestStatus.FAIL,
            codes=fit_readiness.blocker_codes,
            reason="fit gate failed; identification inherits the blockers",
            claim_ids=claims,
        )
    else:
        fit_check = _check(
            "fit_readiness", TestStatus.NOT_TESTABLE,
            reason="fit gate is not testable for this request", claim_ids=claims,
        )
    checks.append(fit_check)

    sufficient = request.n_effective_observations > n_trainable
    checks.append(_check(
        "observations_vs_parameters",
        TestStatus.PASS if sufficient else TestStatus.NOT_TESTABLE,
        reason=(
            "effective observation count exceeds the trainable parameter count"
            if sufficient
            else "effective observation count cannot support the trainable parameter count"
        ),
        claim_ids=() if sufficient else claims,
    ))

    if local_rank is None:
        rank_status, rank_reason = TestStatus.NOT_TESTABLE, "local rank evidence is missing"
    elif local_rank < n_trainable:
        rank_status, rank_reason = (
            TestStatus.NOT_TESTABLE,
            f"local rank {local_rank} is smaller than {n_trainable} trainable parameters",
        )
    elif n_null_directions is not None and n_null_directions > 0:
        rank_status, rank_reason = (
            TestStatus.NOT_TESTABLE,
            f"{n_null_directions} null directions leave parameter combinations unidentifiable",
        )
    else:
        rank_status, rank_reason = TestStatus.PASS, "declared local rank covers the parameter space"
    checks.append(_check("local_rank", rank_status, reason=rank_reason, claim_ids=claims))

    for name, reference in (
        ("rank_report", rank_report),
        ("profile_report", profile_report),
        ("holdout_report", holdout_report),
    ):
        checks.append(_evidence_readiness(name, reference, claims))

    status = _status_from_checks(checks, diagnostics)
    validation = ValidationReport(tuple(diagnostics))
    identify_ready = (
        status is TestStatus.PASS
        and validation.ok
        and fit_readiness.fit_ready
        and local_rank == n_trainable
        and n_null_directions in (None, 0)
    )
    return IdentifyReadinessReport(
        request_digest=request.digest,
        identify_ready=identify_ready,
        status=status,
        n_effective_observations=request.n_effective_observations,
        n_trainable_parameters=n_trainable,
        local_rank=local_rank,
        n_null_directions=n_null_directions,
        condition_number=condition_number,
        checks=tuple(checks),
        disabled_claims=tuple(sorted(set(IDENTIFY_DISABLED_CLAIMS))),
        validation=validation,
        rank_report=rank_report,
        profile_report=profile_report,
        holdout_report=holdout_report,
    )


__all__ = [
    "EvidenceReference",
    "FIT_DISABLED_CLAIMS",
    "FitReadinessReport",
    "FitReport",
    "FitRequest",
    "FitStatus",
    "GaugeFixing",
    "GaugeKind",
    "IDENTIFY_DISABLED_CLAIMS",
    "INFERENCE_CONTRACT_VERSION",
    "INFERENCE_ERROR_CATALOG",
    "IdentifyReadinessReport",
    "OBSERVATION_SCALES",
    "ReadinessCheck",
    "STAGE_G_ERROR_CODES",
    "SUPPORTED_BACKENDS",
    "SUPPORTED_LIKELIHOODS",
    "SUPPORTED_TIME_KINDS",
    "TIME_KINDS",
    "assess_fit_readiness",
    "assess_identify_readiness",
]
