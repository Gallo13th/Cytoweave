"""Stage I-3: G3 identifiability, profile-likelihood and local-information analysis.

Design authority: ``docs/design/stage-i-discovery-and-data-admission.md``
section 4 (``G3: identifiability grading``), plus the declared negative controls
and equivalence families of sections 2-3.  This module consumes exactly the
synthetic objects the Stage I-1/2 modules declare (:mod:`cytoweave.stage_i_benchmark`
and :mod:`cytoweave.stage_i_discovery`) and never invents a model or a
likelihood: every reported number is computed from

.. code-block:: text

    log Y_i | X ~ Normal(log(s_i h_i(X)), sigma^2),     s_i = 1 uM^-1,

with the declared left-censoring limit ``L = 0.01`` and the exact-zero delta
branch, and the declared known nuisance table ``d_A/d_B/d_C``, initial
concentrations and dose/efficiency factors.  The fitted candidate set is the
frozen time-course family ``M0``-``M3``; the candidate free parameters are
``k_AB`` (min^-1), ``k_BC`` (min^-1) and, for ``M1``-``M3``, ``gamma`` (uM^-1)
inside the declared boxes.

What is reported
----------------
**Profile likelihood** (:func:`profile_likelihood`)
    For one target parameter the target is held fixed on a declared grid (the
    zero boundary is always included for ``gamma``), every remaining parameter
    is re-optimized with bounded L-BFGS-B from the Stage I-2 fit, and
    ``2 dNLL`` against the profile minimum is evaluated at every grid point.
    A two-sided 95% likelihood-ratio interval is obtained from the
    ``2 dNLL = chi2_1(0.95) = 3.8415`` level crossings (with deterministic
    bisection refinement).  A non-negative coefficient whose profile level set
    reaches the declared zero boundary is *truncated* at that boundary: the
    reported interval is then one-sided and cannot claim a positive lower bound.
    The nested ``gamma = 0`` boundary LRT additionally reports
    ``2 dNLL(gamma=0)`` with the ``0.5 chi2_0 + 0.5 chi2_1`` mixture p-value
    (:func:`cytoweave.stage_i_discovery.boundary_lrt_p_value`).

    Classification vocabulary (per parameter):

    ``IDENTIFIABLE``
        A closed two-sided interval inside the declared box excludes the
        declared boundary (for ``gamma``: the lower endpoint is strictly
        positive) and is not wide relative to the estimate.
    ``WEAK``
        The interval closes but is truncated at a declared boundary (the zero
        boundary or a box edge) or is wider than the declared weak threshold.
    ``NOT_IDENTIFIABLE``
        The profile is flat, the minimum is pinned at the declared zero
        boundary (no positive value is identified), or the interval does not
        close inside the declared box.
    ``INCONCLUSIVE``
        The candidate fit or the nuisance refits are not numerically resolved,
        or the profile is non-monotone (multiple threshold crossings).
    ``NOT_TESTABLE``
        The declared negative-control designs (``N0`` steady state and ``N1``
        pooled ``A+B``) are not testable at all; no discovery is ever forced.

**Local identifiability** (:func:`local_identifiability`)
    The numerical Hessian of the joint training NLL at the optimum is the
    observed information.  It is evaluated in the declared coordinates: log
    coordinates for strictly positive parameters and the declared scale for
    boundary-capable parameters (design section 4, "positive parameters in log
    coordinates, zero-edge parameters in the declared scale").  The eigenvalue
    spectrum gives the local rank, the null-space dimension, canonical
    null-space directions/parameter combinations, the condition number, the
    parameter correlation matrix and delta-method standard errors.  The rank
    tolerance is ``max(1e-6 * largest |eigenvalue|, 1e-4)``.

**Equivalence and robustness**
    * ``N4`` response-scale symmetry ``x -> lambda x, f -> lambda f,
      gamma -> gamma / lambda, s -> s / lambda`` is an exact one-dimensional
      gauge group when *both* the input magnitude and the response scale are
      unanchored.  It is reported as a named equivalence class
      (:func:`scale_symmetry_equivalence_class`) with the exact null direction
      in extended log coordinates ``(log gamma, log input_scale,
      log response_scale) = (-1, +1, -1)`` and the identified combinations
      ``gamma*input_scale``, ``gamma/response_scale``, ``input_scale*response_scale``;
      ``gamma`` alone is *not* an identified parameter in that design.
    * ``N0`` steady-state observation equivalence (``M1`` vs the ``M4``
      effective-input family) and ``N1`` pooled-``A+B`` degeneracy are
      returned as ``NOT_TESTABLE`` with the analytic certificate and, for
      ``N1``, a numerical local rank of zero.
    * Deterministic group bootstrap of independent destructive sample units
      (:func:`bootstrap_profile_stability`) re-estimates the profile target and
      its zero-boundary LRT per replicate; the spread and the coverage of the
      primary interval are reported as stability evidence, never as a formal
      repeated-sampling coverage certificate.

**Aggregation and integration**
    :func:`assess_identifiability` returns one immutable
    :class:`IdentifiabilityReport` per synthetic dataset: per-candidate and
    per-parameter profile status, profile curves, local rank/null-space
    evidence, equivalence classes, stability evidence and digests.
    :func:`apply_profile_status` fills a Stage I-2
    :class:`cytoweave.stage_i_discovery.DiscoveryReport` (candidate ledger and
    edge evidence ``profile_status``) from that analysis;
    :func:`assess_report_identifiability` runs the analysis on a report's own
    fitted ledger; :func:`assess_candidate_identifiability` accepts one
    :class:`cytoweave.stage_i_discovery.CandidateFit`.

Boundaries
----------
* Synthetic only: the entry points accept the Stage I-1 synthetic
  :class:`~cytoweave.stage_i_benchmark.BenchmarkDataset` (or an identically
  shaped in-memory record), open no files, perform no network access and touch
  no real data.  ``real_data_allowed`` is always false and is enforced.
* Every statement is conditional on the declared model class, parameter
  coordinates, known nuisance table and synthetic design.  Local information
  is not a global structural-identifiability proof, and the profile interval is
  not a repeated-sampling coverage certificate.  A report is not a real
  mechanism claim and does not open the G4 real-data gate.
* The dataset ``truth_id`` is synthetic provenance (and is used only for the
  declared negative-control certificates); it never enters candidate selection,
  profile classification or local rank decisions.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import math
import numbers
from typing import Any, NoReturn

import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2

from .errors import ContractError, contract_error, freeze_value
from .specs import stable_digest
from .stage_i_benchmark import (
    STATE_IDS,
    BenchmarkDataset,
    lumped_ab_prediction_UM,
    steady_state_equivalence,
    truth_for_mechanism,
)
from .stage_i_discovery import (
    CANDIDATE_MECHANISM_IDS,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_MULTI_STARTS,
    DEFAULT_OPTIMIZATION_FORWARD_MAP,
    DEFAULT_REPORTED_FORWARD_MAP,
    DEFAULT_SEED,
    DISCOVERY_SCHEMA,
    PRIMARY_EDGE,
    CandidateFit,
    DeclaredKinetics,
    DiscoveryReport,
    ForwardMap,
    boundary_lrt_p_value,
    candidate_free_parameters,
    candidate_parameter_bounds,
    declared_benchmark_kinetics,
    declared_kinetics,
    fit_candidate,
    lognormal_intensity_log_prob,
    simulate_mechanism_trajectory,
)

# ---------------------------------------------------------------------------
# Fixed declarations

IDENTIFIABILITY_SCHEMA = "cytoweave.stage_i.identifiability/v1"
"""Schema string of the aggregated identifiability report."""

PROFILE_SCHEMA = "cytoweave.stage_i.profile/v1"
"""Schema string of one profile-likelihood record."""

LOCAL_SCHEMA = "cytoweave.stage_i.local_identifiability/v1"
"""Schema string of one local-information record."""

STABILITY_SCHEMA = "cytoweave.stage_i.profile_stability/v1"
"""Schema string of one bootstrap profile-stability record."""

#: Declared profile/identifiability statuses.
PROFILE_STATUSES: tuple[str, ...] = (
    "IDENTIFIABLE",
    "WEAK",
    "NOT_IDENTIFIABLE",
    "NOT_TESTABLE",
    "INCONCLUSIVE",
)

#: Declared profile interval closure states.
CI_STATUSES: tuple[str, ...] = ("closed", "open_lower", "open_upper", "open_both")

#: Two-sided 95% likelihood-ratio threshold ``chi2_1(0.95)``.
DEFAULT_LR_CONFIDENCE = 0.95

#: Declared training splits (the same rule as the Stage I-2 discovery engine).
DEFAULT_TRAINING_SPLITS: frozenset[str] = frozenset({"train", "diagnostic"})

#: Default number of profile grid points (the declared box edges included).
DEFAULT_PROFILE_GRID_POINTS = 7

#: Default number of deterministic bisection refinements per interval endpoint.
DEFAULT_REFINE_ITERATIONS = 8

#: Relative bisection tolerance of a refined profile endpoint.
DEFAULT_REFINE_RELATIVE_TOLERANCE = 1e-3

#: Maximum profile grid/refit points before the declared scan is considered full.
DEFAULT_MAX_PROFILE_POINTS = 64

#: Relative eigenvalue tolerance of the local rank decision.
DEFAULT_RANK_RELATIVE_TOLERANCE = 1e-6

#: Absolute eigenvalue floor of the local rank decision (nats per coordinate^2).
DEFAULT_RANK_ABSOLUTE_TOLERANCE = 1e-4

#: Condition number above which a full-rank local information is reported WEAK.
DEFAULT_WEAK_CONDITION_NUMBER = 1e8

#: A profile whose total ``2 dNLL`` excursion over the box stays below this is flat.
DEFAULT_FLAT_LR_TOLERANCE = 0.5

#: A closed profile interval wider than this ratio of its scale is reported WEAK.
DEFAULT_WEAK_RELATIVE_WIDTH = 1.0

#: Relative tolerance of "the MLE is on a declared bound".
DEFAULT_BOUNDARY_TOLERANCE = 1e-6

#: Relative step of the numerical Hessian (log coordinates / declared scale).
DEFAULT_HESSIAN_LOG_STEP = 1e-3
DEFAULT_HESSIAN_LINEAR_STEP = 1e-3

#: Default number of deterministic group-bootstrap replicates.
DEFAULT_STABILITY_REPLICATES = 0

#: Independent stream index of the stability resampling inside the root seed.
_STABILITY_STREAM_INDEX = 7

#: Finite penalty returned by a profile objective on an inadmissible point.
_PROFILE_PENALTY = 1e12

#: Reported likelihood disagreement above which the MLE cross-check is flagged.
_PROFILE_MLE_TOLERANCE = 0.05

#: Declared column coordinate labels for local identifiability.
_LOG_COORDINATE = "log"
_DECLARED_SCALE_COORDINATE = "declared_scale"

#: Two-sided 95% chi-square threshold of one internal parameter.
LR_THRESHOLD = float(chi2.ppf(DEFAULT_LR_CONFIDENCE, 1))

#: One-sided 95% boundary-mixture threshold (``2 dNLL`` for ``0.5 chi2_0 + 0.5 chi2_1``).
BOUNDARY_LR_THRESHOLD = float(chi2.ppf(1.0 - 2.0 * (1.0 - DEFAULT_LR_CONFIDENCE), 1))

#: The declared N4 scale-gauge null direction in extended log coordinates.
N4_SCALE_DIRECTION: tuple[tuple[str, float], ...] = (
    ("log_k_AB", 0.0),
    ("log_k_BC", 0.0),
    ("log_gamma", -1.0),
    ("log_input_scale", 1.0),
    ("log_response_scale", -1.0),
)

#: The combinations that are invariant along the declared N4 scale gauge.
N4_IDENTIFIED_COMBINATIONS: tuple[str, ...] = (
    "k_AB",
    "k_BC",
    "gamma * input_scale",
    "gamma / response_scale",
    "input_scale * response_scale",
)


# ---------------------------------------------------------------------------
# Small validation helpers


def _fail(
    code: str,
    path: str,
    expected: Any,
    actual: Any,
    *,
    stage: str = "schema",
    remedy: str = "",
) -> NoReturn:
    raise contract_error(code, path, expected, actual, stage=stage, remedy=remedy)


def _finite(value: Any, path: str, *, positive: bool = False, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        _fail("E-NUM-001", path, "a finite real scalar", value)
    number = float(value)
    if not math.isfinite(number):
        _fail("E-NUM-001", path, "a finite real scalar", value)
    if positive and number <= 0.0:
        _fail("E-NUM-001", path, "a strictly positive scalar", value)
    if nonnegative and number < 0.0:
        _fail("E-NUM-001", path, "a non-negative scalar", value)
    return number


def _positive_int(value: Any, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or int(value) <= 0:
        _fail("E-NUM-001", path, "a positive integer", value)
    return int(value)


def _nonnegative_int(value: Any, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or int(value) < 0:
        _fail("E-NUM-001", path, "a non-negative integer", value)
    return int(value)


def _mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _fail("E-SCHEMA-001", path, "a mapping", type(value).__name__)
    return value


def _string(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value:
        _fail("E-SCHEMA-001", path, "a non-empty string", value)
    return value


def _candidate_id(value: Any, path: str = "/mechanism_id") -> str:
    mechanism_id = _string(value, path)
    if mechanism_id not in CANDIDATE_MECHANISM_IDS:
        _fail(
            "E-REF-001", path, "a declared time-course candidate M0-M3", mechanism_id,
            stage="model", remedy="M4 is the N0 steady-state control, never a time-course candidate.",
        )
    return mechanism_id


# ---------------------------------------------------------------------------
# Dataclasses: profile likelihood


@dataclass(frozen=True)
class ProfilePoint:
    """One fixed-target point of a profile likelihood.

    ``nll`` is ``None`` when the nuisance refit failed; ``at_boundary`` marks a
    target value on a declared parameter bound (``gamma = 0`` included);
    ``nuisance_at_boundary`` marks a nuisance estimate on one of its bounds.
    """

    parameter_value: float
    nll: float | None
    nuisance_parameters: Mapping[str, float]
    converged: bool
    at_boundary: bool
    nuisance_at_boundary: bool
    n_evaluations: int
    diagnostic: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "parameter_value", _finite(self.parameter_value, "/parameter_value"))
        if self.nll is not None:
            object.__setattr__(self, "nll", _finite(self.nll, "/nll"))
        object.__setattr__(
            self,
            "nuisance_parameters",
            freeze_value(
                {
                    str(name): _finite(value, "/nuisance_parameters/" + str(name))
                    for name, value in _mapping(self.nuisance_parameters, "/nuisance_parameters").items()
                }
            ),
        )
        if not isinstance(self.converged, bool) or not isinstance(self.at_boundary, bool):
            _fail("E-SCHEMA-001", "/converged", "boolean profile-point flags", None)
        if not isinstance(self.nuisance_at_boundary, bool):
            _fail("E-SCHEMA-001", "/nuisance_at_boundary", "a boolean", None)
        object.__setattr__(self, "n_evaluations", _nonnegative_int(self.n_evaluations, "/n_evaluations"))
        object.__setattr__(self, "diagnostic", str(self.diagnostic))


@dataclass(frozen=True)
class ProfileLikelihood:
    """Profile-likelihood evidence for one candidate parameter."""

    schema: str
    mechanism_id: str
    parameter: str
    coordinate: str
    bounds: tuple[float, float]
    mle_estimate: float
    mle_nll: float
    grid: tuple[ProfilePoint, ...]
    lr_threshold: float
    boundary_lr_threshold: float
    boundary_lrt_statistic: float | None
    boundary_lrt_p_value: float | None
    lower: float | None
    upper: float | None
    ci_status: str
    lower_boundary_hit: bool
    upper_boundary_hit: bool
    at_lower_bound: bool
    at_upper_bound: bool
    flatness: float
    n_profile_refits: int
    converged: bool
    classification: str
    reason: str
    messages: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.schema != PROFILE_SCHEMA:
            _fail("E-SCHEMA-001", "/schema", PROFILE_SCHEMA, self.schema)
        _candidate_id(self.mechanism_id)
        parameter = _string(self.parameter, "/parameter")
        if parameter not in candidate_free_parameters(self.mechanism_id):
            _fail("E-REF-001", "/parameter", "a free parameter of the candidate", parameter, stage="fit")
        if self.coordinate not in {_LOG_COORDINATE, _DECLARED_SCALE_COORDINATE}:
            _fail("E-SCHEMA-001", "/coordinate", "log or declared_scale", self.coordinate)
        low, high = (float(value) for value in self.bounds)
        if not high > low:
            _fail("E-SCHEMA-001", "/bounds", "an increasing parameter box", self.bounds)
        object.__setattr__(self, "bounds", (low, high))
        object.__setattr__(self, "mle_estimate", _finite(self.mle_estimate, "/mle_estimate"))
        object.__setattr__(self, "mle_nll", _finite(self.mle_nll, "/mle_nll"))
        grid = tuple(self.grid)
        if not grid:
            _fail("E-SCHEMA-001", "/grid", "at least one profile grid point", 0)
        for point in grid:
            if not isinstance(point, ProfilePoint):
                _fail("E-SCHEMA-001", "/grid", "ProfilePoint records", type(point).__name__)
        object.__setattr__(self, "grid", grid)
        object.__setattr__(self, "lr_threshold", _finite(self.lr_threshold, "/lr_threshold", positive=True))
        object.__setattr__(
            self, "boundary_lr_threshold", _finite(self.boundary_lr_threshold, "/boundary_lr_threshold", positive=True),
        )
        if self.boundary_lrt_statistic is not None:
            object.__setattr__(
                self, "boundary_lrt_statistic",
                _finite(self.boundary_lrt_statistic, "/boundary_lrt_statistic", nonnegative=True),
            )
        if self.boundary_lrt_p_value is not None:
            probability = _finite(self.boundary_lrt_p_value, "/boundary_lrt_p_value")
            if not 0.0 <= probability <= 1.0:
                _fail(
                    "E-NUM-001", "/boundary_lrt_p_value", "a probability in [0, 1]",
                    self.boundary_lrt_p_value,
                )
            object.__setattr__(self, "boundary_lrt_p_value", probability)
        for name in ("lower", "upper"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _finite(value, "/" + name))
        if self.ci_status not in CI_STATUSES:
            _fail("E-CLAIM-001", "/ci_status", "a declared profile interval state", self.ci_status, stage="claim")
        for name in ("lower_boundary_hit", "upper_boundary_hit", "at_lower_bound", "at_upper_bound", "converged"):
            if not isinstance(getattr(self, name), bool):
                _fail("E-SCHEMA-001", "/" + name, "a boolean", None)
        object.__setattr__(self, "flatness", _finite(self.flatness, "/flatness", nonnegative=True))
        object.__setattr__(self, "n_profile_refits", _nonnegative_int(self.n_profile_refits, "/n_profile_refits"))
        if self.classification not in PROFILE_STATUSES:
            _fail(
                "E-CLAIM-001", "/classification", "a declared identifiability status",
                self.classification, stage="claim",
            )
        object.__setattr__(self, "reason", str(self.reason))
        object.__setattr__(self, "messages", tuple(str(value) for value in self.messages))

    @property
    def digest(self) -> str:
        return stable_digest(self)

    @property
    def interval_width(self) -> float | None:
        if self.lower is None or self.upper is None:
            return None
        return float(self.upper - self.lower)


# ---------------------------------------------------------------------------
# Dataclasses: local identifiability


@dataclass(frozen=True)
class NullDirection:
    """One local null-space direction of the observed information."""

    index: int
    eigenvalue: float
    coordinate_loadings: Mapping[str, float]
    parameter_combination: str
    classification: str = "likelihood_null_space"

    def __post_init__(self) -> None:
        object.__setattr__(self, "index", _nonnegative_int(self.index, "/index"))
        object.__setattr__(self, "eigenvalue", _finite(self.eigenvalue, "/eigenvalue"))
        loadings = {
            str(name): _finite(value, "/coordinate_loadings/" + str(name))
            for name, value in _mapping(self.coordinate_loadings, "/coordinate_loadings").items()
        }
        object.__setattr__(self, "coordinate_loadings", freeze_value(loadings))
        object.__setattr__(self, "parameter_combination", str(self.parameter_combination))
        object.__setattr__(self, "classification", str(self.classification))


@dataclass(frozen=True)
class ParameterCorrelation:
    """One parameter-pair correlation from the inverse observed information."""

    parameter_a: str
    parameter_b: str
    correlation: float

    def __post_init__(self) -> None:
        _string(self.parameter_a, "/parameter_a")
        _string(self.parameter_b, "/parameter_b")
        correlation = _finite(self.correlation, "/correlation")
        if not -1.0 - 1e-12 <= correlation <= 1.0 + 1e-12:
            _fail("E-NUM-001", "/correlation", "a correlation in [-1, 1]", correlation)
        object.__setattr__(self, "correlation", max(-1.0, min(1.0, correlation)))


@dataclass(frozen=True)
class LocalIdentifiability:
    """Local observed-information rank/null-space evidence at the optimum."""

    schema: str
    mechanism_id: str
    parameter_names: tuple[str, ...]
    coordinates: tuple[str, ...]
    parameter_values: Mapping[str, float]
    nll: float
    information: tuple[tuple[float, ...], ...]
    eigenvalues: tuple[float, ...]
    rank: int
    null_space_dimension: int
    null_directions: tuple[NullDirection, ...]
    condition_number: float | None
    correlations: tuple[ParameterCorrelation, ...]
    standard_errors: Mapping[str, float]
    rank_tolerance: float
    numeric_status: str
    classification: str
    reason: str
    diagnostics: tuple[str, ...] = ()
    digest: str = ""

    def __post_init__(self) -> None:
        if self.schema != LOCAL_SCHEMA:
            _fail("E-SCHEMA-001", "/schema", LOCAL_SCHEMA, self.schema)
        _candidate_id(self.mechanism_id)
        names = tuple(str(name) for name in self.parameter_names)
        if tuple(names) != candidate_free_parameters(self.mechanism_id):
            _fail(
                "E-SCHEMA-001", "/parameter_names", "the declared free parameters", names, stage="fit",
            )
        object.__setattr__(self, "parameter_names", names)
        coordinates = tuple(str(value) for value in self.coordinates)
        if len(coordinates) != len(names) or any(
            value not in {_LOG_COORDINATE, _DECLARED_SCALE_COORDINATE} for value in coordinates
        ):
            _fail("E-SCHEMA-001", "/coordinates", "one declared coordinate per parameter", coordinates, stage="fit")
        object.__setattr__(self, "coordinates", coordinates)
        values = {
            str(name): _finite(value, "/parameter_values/" + str(name))
            for name, value in _mapping(self.parameter_values, "/parameter_values").items()
        }
        if tuple(values) != names:
            _fail("E-SCHEMA-001", "/parameter_values", "one value per free parameter", tuple(values), stage="fit")
        object.__setattr__(self, "parameter_values", freeze_value(values))
        object.__setattr__(self, "nll", _finite(self.nll, "/nll"))
        dimension = len(names)
        information = tuple(tuple(float(value) for value in row) for row in self.information)
        if len(information) != dimension or any(len(row) != dimension for row in information):
            _fail("E-SCHEMA-001", "/information", "a square information matrix", dimension, stage="fit")
        for row in information:
            for value in row:
                _finite(value, "/information")
        object.__setattr__(self, "information", information)
        eigenvalues = tuple(float(value) for value in self.eigenvalues)
        if len(eigenvalues) != dimension:
            _fail("E-SCHEMA-001", "/eigenvalues", "one eigenvalue per parameter", dimension, stage="fit")
        object.__setattr__(self, "eigenvalues", eigenvalues)
        rank = _nonnegative_int(self.rank, "/rank")
        null_dimension = _nonnegative_int(self.null_space_dimension, "/null_space_dimension")
        if rank + null_dimension != dimension:
            _fail(
                "E-NUM-001", "/null_space_dimension", "rank + null dimension = parameter count",
                (rank, null_dimension, dimension), stage="fit",
            )
        if null_dimension != len(self.null_directions):
            _fail("E-NUM-001", "/null_directions", "one direction per null dimension", None, stage="fit")
        object.__setattr__(self, "null_directions", tuple(self.null_directions))
        if self.condition_number is not None:
            object.__setattr__(
                self, "condition_number", _finite(self.condition_number, "/condition_number", positive=True),
            )
        object.__setattr__(self, "correlations", tuple(self.correlations))
        standard_errors = {
            str(name): _finite(value, "/standard_errors/" + str(name), nonnegative=True)
            for name, value in _mapping(self.standard_errors, "/standard_errors").items()
        }
        object.__setattr__(self, "standard_errors", freeze_value(standard_errors))
        object.__setattr__(self, "rank_tolerance", _finite(self.rank_tolerance, "/rank_tolerance", positive=True))
        if self.numeric_status not in {"OK", "NUMERICALLY_UNRESOLVED"}:
            _fail("E-CLAIM-001", "/numeric_status", "OK or NUMERICALLY_UNRESOLVED", self.numeric_status, stage="claim")
        if self.classification not in PROFILE_STATUSES:
            _fail(
                "E-CLAIM-001", "/classification", "a declared identifiability status",
                self.classification, stage="claim",
            )
        object.__setattr__(self, "reason", str(self.reason))
        object.__setattr__(self, "diagnostics", tuple(str(value) for value in self.diagnostics))
        expected = stable_digest(self._digest_payload())
        if self.digest:
            if len(self.digest) != 64:
                _fail("E-SCHEMA-001", "/digest", "a SHA-256 hex digest", len(self.digest))
        else:
            object.__setattr__(self, "digest", expected)

    def _digest_payload(self) -> Mapping[str, Any]:
        return {
            "kind": type(self).__name__,
            "mechanism_id": self.mechanism_id,
            "parameter_names": self.parameter_names,
            "coordinates": self.coordinates,
            "parameter_values": self.parameter_values,
            "nll": self.nll,
            "information": self.information,
            "eigenvalues": self.eigenvalues,
            "rank": self.rank,
            "null_space_dimension": self.null_space_dimension,
            "null_directions": self.null_directions,
            "condition_number": self.condition_number,
            "correlations": self.correlations,
            "standard_errors": self.standard_errors,
            "rank_tolerance": self.rank_tolerance,
            "numeric_status": self.numeric_status,
            "classification": self.classification,
            "reason": self.reason,
            "diagnostics": self.diagnostics,
        }


# ---------------------------------------------------------------------------
# Dataclasses: equivalence, stability, aggregate report


@dataclass(frozen=True)
class EquivalenceClass:
    """A declared analytic or gauge equivalence class (never a fitted parameter)."""

    class_id: str
    kind: str
    models: tuple[str, ...]
    transformation: str
    parameter_direction: Mapping[str, float]
    identified_combinations: tuple[str, ...]
    tolerance: float
    note: str

    def __post_init__(self) -> None:
        _string(self.class_id, "/class_id")
        _string(self.kind, "/kind")
        models = tuple(str(value) for value in self.models)
        if any(model not in {"M0", "M1", "M2", "M3", "M4"} for model in models):
            _fail("E-REF-001", "/models", "declared mechanism IDs", models, stage="claim")
        object.__setattr__(self, "models", models)
        object.__setattr__(self, "transformation", str(self.transformation))
        direction = {
            str(name): _finite(value, "/parameter_direction/" + str(name))
            for name, value in _mapping(self.parameter_direction, "/parameter_direction").items()
        }
        object.__setattr__(self, "parameter_direction", freeze_value(direction))
        object.__setattr__(
            self, "identified_combinations", tuple(str(value) for value in self.identified_combinations),
        )
        object.__setattr__(self, "tolerance", _finite(self.tolerance, "/tolerance", nonnegative=True))
        object.__setattr__(self, "note", str(self.note))

    @property
    def digest(self) -> str:
        return stable_digest(self)


@dataclass(frozen=True)
class StabilityReplicate:
    """One deterministic group-bootstrap re-estimate of a profile target."""

    index: int
    estimate: float | None
    boundary_lrt_statistic: float | None
    excludes_zero: bool
    in_primary_interval: bool
    converged: bool
    diagnostic: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "index", _nonnegative_int(self.index, "/index"))
        if self.estimate is not None:
            object.__setattr__(self, "estimate", _finite(self.estimate, "/estimate"))
        if self.boundary_lrt_statistic is not None:
            object.__setattr__(
                self, "boundary_lrt_statistic",
                _finite(self.boundary_lrt_statistic, "/boundary_lrt_statistic", nonnegative=True),
            )
        for name in ("excludes_zero", "in_primary_interval", "converged"):
            if not isinstance(getattr(self, name), bool):
                _fail("E-SCHEMA-001", "/" + name, "a boolean", None)
        object.__setattr__(self, "diagnostic", str(self.diagnostic))


@dataclass(frozen=True)
class ProfileStability:
    """Deterministic group-bootstrap stability evidence for one profile target."""

    schema: str
    mechanism_id: str
    parameter: str
    primary_profile_digest: str
    seed: int
    method: str
    replicates: tuple[StabilityReplicate, ...]
    estimate_spread: float | None
    interval_coverage: float | None
    boundary_exclusion_rate: float | None
    converged_fraction: float
    stable: bool
    reason: str

    def __post_init__(self) -> None:
        if self.schema != STABILITY_SCHEMA:
            _fail("E-SCHEMA-001", "/schema", STABILITY_SCHEMA, self.schema)
        _candidate_id(self.mechanism_id)
        _string(self.parameter, "/parameter")
        object.__setattr__(self, "primary_profile_digest", str(self.primary_profile_digest))
        object.__setattr__(self, "seed", _nonnegative_int(self.seed, "/seed"))
        object.__setattr__(self, "method", str(self.method))
        object.__setattr__(self, "replicates", tuple(self.replicates))
        for name in ("estimate_spread", "interval_coverage", "boundary_exclusion_rate"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _finite(value, "/" + name, nonnegative=True))
        object.__setattr__(self, "converged_fraction", _finite(self.converged_fraction, "/converged_fraction"))
        if not isinstance(self.stable, bool):
            _fail("E-SCHEMA-001", "/stable", "a boolean", None)
        object.__setattr__(self, "reason", str(self.reason))

    @property
    def digest(self) -> str:
        return stable_digest(self)


@dataclass(frozen=True)
class ParameterIdentifiability:
    """One row of the aggregated parameter-identifiability table."""

    mechanism_id: str
    parameter: str
    estimate: float
    lower: float | None
    upper: float | None
    ci_status: str
    classification: str
    boundary: str | None
    at_boundary: bool
    flatness: float
    lr_threshold: float
    boundary_lrt_statistic: float | None
    boundary_lrt_p_value: float | None
    profile_digest: str
    reason: str

    def __post_init__(self) -> None:
        _candidate_id(self.mechanism_id)
        _string(self.parameter, "/parameter")
        object.__setattr__(self, "estimate", _finite(self.estimate, "/estimate"))
        for name in ("lower", "upper"):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, _finite(getattr(self, name), "/" + name))
        if self.ci_status not in CI_STATUSES:
            _fail("E-CLAIM-001", "/ci_status", "a declared profile interval state", self.ci_status, stage="claim")
        if self.classification not in PROFILE_STATUSES:
            _fail(
                "E-CLAIM-001", "/classification", "a declared identifiability status",
                self.classification, stage="claim",
            )
        if self.boundary is not None:
            _string(self.boundary, "/boundary")
        if not isinstance(self.at_boundary, bool):
            _fail("E-SCHEMA-001", "/at_boundary", "a boolean", None)
        object.__setattr__(self, "flatness", _finite(self.flatness, "/flatness", nonnegative=True))
        object.__setattr__(self, "lr_threshold", _finite(self.lr_threshold, "/lr_threshold", positive=True))
        if self.boundary_lrt_statistic is not None:
            object.__setattr__(
                self, "boundary_lrt_statistic",
                _finite(self.boundary_lrt_statistic, "/boundary_lrt_statistic", nonnegative=True),
            )
        if self.boundary_lrt_p_value is not None:
            probability = _finite(self.boundary_lrt_p_value, "/boundary_lrt_p_value")
            if not 0.0 <= probability <= 1.0:
                _fail(
                    "E-NUM-001", "/boundary_lrt_p_value", "a probability in [0, 1]",
                    self.boundary_lrt_p_value,
                )
            object.__setattr__(self, "boundary_lrt_p_value", probability)
        object.__setattr__(self, "profile_digest", str(self.profile_digest))
        object.__setattr__(self, "reason", str(self.reason))


@dataclass(frozen=True)
class IdentifiabilityReport:
    """Aggregated G3 identifiability evidence for one synthetic dataset.

    ``profile_status`` is the edge-level verdict used to fill a Stage I-2
    ``DiscoveryReport``; ``candidate_profile_status`` carries the per-candidate
    verdicts; ``parameter_table`` flattens the parameter rows; ``profiles``
    keeps the full profile curves; ``local`` keeps the rank/null-space records;
    ``equivalence_classes`` and ``stability`` carry the gauge and resampling
    evidence.  The report is synthetic only and never opens the real-data gate.
    """

    schema: str
    report_id: str
    edge: tuple[str, str]
    edge_parameter: str
    regime_id: str
    dataset_digest: str
    design_digest: str
    truth_id: str
    candidate_ids: tuple[str, ...]
    profiles: Mapping[str, Mapping[str, ProfileLikelihood]]
    parameter_table: tuple[ParameterIdentifiability, ...]
    candidate_profile_status: Mapping[str, str]
    profile_status: str
    local: Mapping[str, LocalIdentifiability]
    equivalence_classes: tuple[EquivalenceClass, ...]
    stability: tuple[ProfileStability, ...]
    scale_anchoring: Mapping[str, bool]
    config: Mapping[str, Any]
    interpretation: Mapping[str, str]
    diagnostics: tuple[str, ...]
    synthetic_only: bool = True
    real_data_allowed: bool = False

    def __post_init__(self) -> None:
        if self.schema != IDENTIFIABILITY_SCHEMA:
            _fail("E-SCHEMA-001", "/schema", IDENTIFIABILITY_SCHEMA, self.schema)
        _string(self.report_id, "/report_id")
        edge = tuple(str(value) for value in self.edge)
        if edge != PRIMARY_EDGE:
            _fail("E-REF-001", "/edge", "the declared C -> A edge", edge, stage="claim")
        object.__setattr__(self, "edge", edge)
        _string(self.edge_parameter, "/edge_parameter")
        if self.regime_id not in {"main", "N0", "N1"}:
            _fail("E-REF-001", "/regime_id", "main, N0, or N1", self.regime_id)
        for name in ("dataset_digest", "design_digest", "truth_id"):
            _string(getattr(self, name), "/" + name)
        candidates = tuple(str(value) for value in self.candidate_ids)
        for mechanism_id in candidates:
            _candidate_id(mechanism_id)
        if len(set(candidates)) != len(candidates):
            _fail("E-SCHEMA-001", "/candidate_ids", "unique candidate IDs", candidates)
        object.__setattr__(self, "candidate_ids", candidates)
        profiles = {
            str(mechanism_id): dict(_mapping(parameters, "/profiles/" + str(mechanism_id)))
            for mechanism_id, parameters in _mapping(self.profiles, "/profiles").items()
        }
        for mechanism_id, parameters in profiles.items():
            if mechanism_id not in candidates:
                _fail("E-REF-001", "/profiles", "profiles only for declared candidates", mechanism_id, stage="fit")
            for parameter, profile in parameters.items():
                if not isinstance(profile, ProfileLikelihood):
                    _fail("E-SCHEMA-001", "/profiles", "ProfileLikelihood records", type(profile).__name__)
                if profile.mechanism_id != mechanism_id or profile.parameter != parameter:
                    _fail("E-SCHEMA-001", "/profiles", "profile keys matching the profile record", None)
        object.__setattr__(self, "profiles", freeze_value(profiles))
        table = tuple(self.parameter_table)
        for row in table:
            if not isinstance(row, ParameterIdentifiability):
                _fail("E-SCHEMA-001", "/parameter_table", "ParameterIdentifiability rows", type(row).__name__)
            if row.mechanism_id not in candidates:
                _fail("E-REF-001", "/parameter_table", "rows for declared candidates", row.mechanism_id, stage="claim")
        object.__setattr__(self, "parameter_table", table)
        statuses = {str(key): str(value) for key, value in _mapping(
            self.candidate_profile_status, "/candidate_profile_status",
        ).items()}
        for mechanism_id, status in statuses.items():
            _candidate_id(mechanism_id)
            if status not in PROFILE_STATUSES:
                _fail("E-CLAIM-001", "/candidate_profile_status", "a declared status", status, stage="claim")
        object.__setattr__(self, "candidate_profile_status", freeze_value(statuses))
        if self.profile_status not in PROFILE_STATUSES:
            _fail("E-CLAIM-001", "/profile_status", "a declared identifiability status",
                  self.profile_status, stage="claim")
        local = {str(key): value for key, value in _mapping(self.local, "/local").items()}
        for mechanism_id, record in local.items():
            _candidate_id(mechanism_id)
            if not isinstance(record, LocalIdentifiability):
                _fail("E-SCHEMA-001", "/local", "LocalIdentifiability records", type(record).__name__)
        object.__setattr__(self, "local", freeze_value(local))
        classes = tuple(self.equivalence_classes)
        for item in classes:
            if not isinstance(item, EquivalenceClass):
                _fail("E-SCHEMA-001", "/equivalence_classes", "EquivalenceClass records", type(item).__name__)
        object.__setattr__(self, "equivalence_classes", classes)
        object.__setattr__(self, "stability", tuple(self.stability))
        anchoring = {str(key): bool(value) for key, value in _mapping(
            self.scale_anchoring, "/scale_anchoring",
        ).items()}
        if set(anchoring) != {"response_scale_anchored", "input_scale_anchored"}:
            _fail("E-SCHEMA-001", "/scale_anchoring", "the two declared anchoring flags", tuple(anchoring))
        object.__setattr__(self, "scale_anchoring", freeze_value(anchoring))
        object.__setattr__(self, "config", freeze_value(dict(_mapping(self.config, "/config"))))
        object.__setattr__(self, "interpretation", freeze_value(dict(_mapping(self.interpretation, "/interpretation"))))
        object.__setattr__(self, "diagnostics", tuple(str(value) for value in self.diagnostics))
        if not isinstance(self.synthetic_only, bool) or not isinstance(self.real_data_allowed, bool):
            _fail("E-SCHEMA-001", "/synthetic_only", "boolean provenance flags", None)
        if not self.synthetic_only or self.real_data_allowed:
            _fail(
                "E-CLAIM-001", "/real_data_allowed",
                "a synthetic-only report that never opens the real fitting gate", self.real_data_allowed,
                stage="claim",
                remedy="Real-data fitting is a separate G4/G0-reviewed entry point and is not part of I-3.",
            )

    @property
    def digest(self) -> str:
        return stable_digest(self)


# ---------------------------------------------------------------------------
# Joint training likelihood (the same declared likelihood as Stage I-2)

_PROFILE_ROW_SPLIT_ERROR = "E-SCHEMA-001"


def candidate_nll(
    mechanism_id: str,
    dataset: BenchmarkDataset,
    parameters: Mapping[str, Any],
    *,
    kinetics: DeclaredKinetics | None = None,
    forward_map: ForwardMap | None = None,
    splits: Sequence[str] | frozenset[str] | None = None,
) -> float:
    """Return the joint negative log likelihood of one candidate on one dataset.

    The value is the negative sum of every conditional lognormal readout
    contribution of the declared ``splits`` (default: the Stage I-2 training
    splits ``train`` and ``diagnostic``) with the explicit technical-missingness
    mask applied.  A readout whose latent median the model makes strictly zero
    uses the declared exact-zero delta branch; an uncensored readout there has
    probability zero and the returned value is ``+inf``.  No factor is counted
    twice: each observed panel readout contributes once and a pooled observable
    is one declared row.
    """

    if not isinstance(dataset, BenchmarkDataset):
        _fail("E-SCHEMA-001", "/dataset", "a BenchmarkDataset", type(dataset).__name__)
    names = candidate_free_parameters(mechanism_id)
    values = _mapping(parameters, "/parameters")
    missing = [name for name in names if name not in values]
    extra = [name for name in values if name not in names]
    if missing or extra:
        _fail(
            "E-REF-001", "/parameters", "a value for every free candidate parameter",
            {"missing": missing, "extra": extra}, stage="fit",
        )
    resolved = {name: _finite(values[name], "/parameters/" + name, nonnegative=True) for name in names}
    resolved_kinetics = declared_benchmark_kinetics() if kinetics is None else kinetics
    if not isinstance(resolved_kinetics, DeclaredKinetics):
        _fail("E-SCHEMA-001", "/kinetics", "a DeclaredKinetics", type(resolved_kinetics).__name__)
    map_spec = DEFAULT_REPORTED_FORWARD_MAP if forward_map is None else forward_map
    if not isinstance(map_spec, ForwardMap):
        _fail("E-SCHEMA-001", "/forward_map", "a ForwardMap", type(map_spec).__name__)
    selected_splits = frozenset(
        str(value) for value in (DEFAULT_TRAINING_SPLITS if splits is None else splits)
    )
    if not selected_splits:
        _fail(_PROFILE_ROW_SPLIT_ERROR, "/splits", "at least one declared split", selected_splits)

    contributions: list[float] = []
    for panel in dataset.panels:
        observed = np.asarray(panel.value_intensity, dtype=float)
        censored = np.asarray(panel.censored, dtype=bool)
        missing_rows = np.asarray(panel.missing, dtype=bool)
        keep = np.asarray(
            [split in selected_splits and not missing_rows[index] for index, split in enumerate(panel.split)],
            dtype=bool,
        )
        if not np.any(keep):
            continue
        times = tuple(sorted({float(value) for value in panel.time_min}))
        states = simulate_mechanism_trajectory(
            mechanism_id,
            resolved,
            resolved_kinetics,
            panel.arm_id[0],
            times,
            input_level_UM_per_min=panel.input_level_UM_per_min[0],
            forward_map=map_spec,
        )
        time_index = {value: index for index, value in enumerate(times)}
        observable_map = {observable.observable_id: observable for observable in panel.observables}
        weights = np.zeros((panel.row_count, len(STATE_IDS)), dtype=float)
        for index in range(panel.row_count):
            for reference in observable_map[panel.observable_id[index]].state_refs:
                weights[index, STATE_IDS.index(reference)] = 1.0
        row_time_index = np.asarray([time_index[float(value)] for value in panel.time_min], dtype=np.int64)
        medians = panel.response_scale_per_UM * np.einsum("ij,ij->i", states[row_time_index], weights)
        result = lognormal_intensity_log_prob(
            medians[keep],
            observed[keep],
            sigma=panel.sigma,
            detection_limit=panel.detection_limit,
            censored=censored[keep],
        )
        if result.structural_zero_violation:
            return math.inf
        contributions.append(-float(result.total))
    if not contributions:
        _fail("E-OBS-001", "/dataset", "at least one selected readout", 0, stage="fit")
    total = float(math.fsum(contributions))
    if not math.isfinite(total):
        return math.inf
    return total


def _safe_nll(
    mechanism_id: str,
    dataset: BenchmarkDataset,
    parameters: Mapping[str, Any],
    *,
    kinetics: DeclaredKinetics,
    forward_map: ForwardMap,
    splits: frozenset[str],
) -> float:
    """Return the joint NLL, mapping any inadmissible parameter to a finite penalty."""

    try:
        value = candidate_nll(
            mechanism_id, dataset, parameters,
            kinetics=kinetics, forward_map=forward_map, splits=splits,
        )
    except (ContractError, ValueError, FloatingPointError):
        return _PROFILE_PENALTY
    if not math.isfinite(value) or value >= _PROFILE_PENALTY:
        return _PROFILE_PENALTY
    return float(value)


# ---------------------------------------------------------------------------
# Profile likelihood


def _bounds_map(mechanism_id: str) -> dict[str, tuple[float, float]]:
    return {name: (float(low), float(high)) for name, low, high in candidate_parameter_bounds(mechanism_id)}


def _parameter_coordinate(mechanism_id: str, parameter: str) -> str:
    bounds = _bounds_map(mechanism_id)
    return _LOG_COORDINATE if bounds[parameter][0] > 0.0 else _DECLARED_SCALE_COORDINATE


def _profile_point(
    mechanism_id: str,
    dataset: BenchmarkDataset,
    parameter: str,
    target_value: float,
    start_parameters: Mapping[str, float],
    *,
    kinetics: DeclaredKinetics,
    optimization_map: ForwardMap,
    reported_map: ForwardMap,
    splits: frozenset[str],
    max_iterations: int,
) -> ProfilePoint:
    """Hold ``parameter`` at ``target_value`` and re-fit every remaining parameter.

    The bounded L-BFGS-B search uses the declared *optimization* forward map
    (the same validated fast map as the Stage I-2 fit); the recorded ``nll`` is
    re-evaluated at the optimum with the declared *reported* forward map, so the
    profile likelihood is on the declared generator tolerances while the search
    stays cheap.  A failed or inadmissible refit is recorded as ``nll=None``.
    """

    bounds = _bounds_map(mechanism_id)
    low, high = bounds[parameter]
    value = float(target_value)
    tolerance = DEFAULT_BOUNDARY_TOLERANCE * (high - low)
    at_boundary = math.isclose(value, low, rel_tol=0.0, abs_tol=tolerance) or math.isclose(
        value, high, rel_tol=0.0, abs_tol=tolerance,
    )
    names = candidate_free_parameters(mechanism_id)
    nuisance = [name for name in names if name != parameter]
    start = {name: float(start_parameters[name]) for name in names}
    start[parameter] = value

    if not nuisance:
        nll = _safe_nll(
            mechanism_id, dataset, start, kinetics=kinetics, forward_map=reported_map, splits=splits,
        )
        return ProfilePoint(
            parameter_value=value,
            nll=nll if nll < _PROFILE_PENALTY else None,
            nuisance_parameters={},
            converged=nll < _PROFILE_PENALTY,
            at_boundary=at_boundary,
            nuisance_at_boundary=False,
            n_evaluations=1,
            diagnostic="" if nll < _PROFILE_PENALTY else "single-point objective is inadmissible",
        )

    lower = np.asarray([bounds[name][0] for name in nuisance], dtype=float)
    upper = np.asarray([bounds[name][1] for name in nuisance], dtype=float)
    midpoint = 0.5 * (lower + upper)
    starts = [np.clip(np.asarray([start[name] for name in nuisance], dtype=float), lower, upper)]
    if not np.allclose(starts[0], midpoint, rtol=0.0, atol=1e-12):
        starts.append(midpoint.copy())

    def parameters_at(vector: np.ndarray) -> dict[str, float]:
        candidate = dict(start)
        for index, name in enumerate(nuisance):
            candidate[name] = float(vector[index])
        return candidate

    def objective(vector: np.ndarray) -> float:
        return _safe_nll(
            mechanism_id, dataset, parameters_at(vector),
            kinetics=kinetics, forward_map=optimization_map, splits=splits,
        )

    best: Any = None
    best_value = _PROFILE_PENALTY
    n_evaluations = 0
    for initial in starts:
        try:
            result = minimize(
                objective,
                initial,
                method="L-BFGS-B",
                bounds=[(float(low_name), float(high_name)) for low_name, high_name in zip(lower, upper)],
                options={"maxiter": int(max_iterations), "maxls": 40, "ftol": 1e-7, "gtol": 1e-7},
            )
        except (ValueError, FloatingPointError, ContractError):
            continue
        n_evaluations += int(getattr(result, "nfev", 0))
        result_value = float(result.fun)
        if math.isfinite(result_value) and result_value < best_value:
            best = result
            best_value = result_value

    if best is None:
        return ProfilePoint(
            parameter_value=value,
            nll=None,
            nuisance_parameters={},
            converged=False,
            at_boundary=at_boundary,
            nuisance_at_boundary=False,
            n_evaluations=n_evaluations,
            diagnostic="every bounded profile refit failed",
        )
    parameters = parameters_at(np.asarray(best.x, dtype=float))
    nll = _safe_nll(
        mechanism_id, dataset, parameters, kinetics=kinetics, forward_map=reported_map, splits=splits,
    )
    converged = bool(best.success) and nll < _PROFILE_PENALTY
    nuisance_at_boundary = False
    for name in nuisance:
        low_name, high_name = bounds[name]
        span = high_name - low_name
        if (
            parameters[name] - low_name <= DEFAULT_BOUNDARY_TOLERANCE * span
            or high_name - parameters[name] <= DEFAULT_BOUNDARY_TOLERANCE * span
        ):
            nuisance_at_boundary = True
            break
    diagnostic = "" if converged else (
        "bounded nuisance refit did not report success" if nll < _PROFILE_PENALTY else "inadmissible profile point"
    )
    return ProfilePoint(
        parameter_value=value,
        nll=nll if nll < _PROFILE_PENALTY else None,
        nuisance_parameters={name: parameters[name] for name in nuisance},
        converged=converged,
        at_boundary=at_boundary,
        nuisance_at_boundary=nuisance_at_boundary,
        n_evaluations=n_evaluations,
        diagnostic=diagnostic,
    )


class _ProfileRunner:
    """Memoized fixed-target profile evaluation with deterministic warm starts."""

    def __init__(
        self,
        mechanism_id: str,
        dataset: BenchmarkDataset,
        parameter: str,
        mle_parameters: Mapping[str, float],
        mle_nll: float,
        *,
        kinetics: DeclaredKinetics,
        optimization_map: ForwardMap,
        reported_map: ForwardMap,
        splits: frozenset[str],
        max_iterations: int,
    ) -> None:
        self.mechanism_id = mechanism_id
        self.dataset = dataset
        self.parameter = parameter
        self.mle_parameters = {str(name): float(value) for name, value in mle_parameters.items()}
        self.mle_nll = float(mle_nll)
        self.kinetics = kinetics
        self.optimization_map = optimization_map
        self.reported_map = reported_map
        self.splits = splits
        self.max_iterations = int(max_iterations)
        self.bounds = _bounds_map(mechanism_id)
        self._span = self.bounds[parameter][1] - self.bounds[parameter][0]
        self.points: dict[float, ProfilePoint] = {}
        self.mle_point = ProfilePoint(
            parameter_value=self.mle_parameters[parameter],
            nll=mle_nll,
            nuisance_parameters={
                name: value for name, value in self.mle_parameters.items() if name != parameter
            },
            converged=True,
            at_boundary=False,
            nuisance_at_boundary=False,
            n_evaluations=0,
        )
        self.points[self.mle_parameters[parameter]] = self.mle_point

    def _find(self, value: float) -> ProfilePoint | None:
        for existing, point in self.points.items():
            if math.isclose(existing, float(value), rel_tol=0.0, abs_tol=1e-12 * max(1.0, self._span)):
                return point
        return None

    def evaluate(self, value: float) -> ProfilePoint:
        existing = self._find(value)
        if existing is not None:
            return existing
        if len(self.points) >= DEFAULT_MAX_PROFILE_POINTS:
            _fail(
                "E-NUM-001", "/profile", "at most the declared profile point budget", DEFAULT_MAX_PROFILE_POINTS,
                stage="fit", remedy="The declared profile scan must stay bounded; reduce the grid or refinements.",
            )
        nearest = min(self.points.values(), key=lambda point: abs(point.parameter_value - float(value)))
        start = dict(self.mle_parameters)
        start.update(nearest.nuisance_parameters)
        point = _profile_point(
            self.mechanism_id,
            self.dataset,
            self.parameter,
            float(value),
            start,
            kinetics=self.kinetics,
            optimization_map=self.optimization_map,
            reported_map=self.reported_map,
            splits=self.splits,
            max_iterations=self.max_iterations,
        )
        self.points[float(value)] = point
        return point

    def increase(self, point: ProfilePoint) -> float | None:
        if point.nll is None:
            return None
        return max(0.0, 2.0 * (point.nll - self.mle_nll))

    def sorted_points(self) -> tuple[ProfilePoint, ...]:
        return tuple(sorted(self.points.values(), key=lambda point: point.parameter_value))


def _initial_profile_grid(
    mechanism_id: str,
    parameter: str,
    estimate: float,
    *,
    grid: Sequence[float] | None,
    grid_points: int,
) -> tuple[float, ...]:
    bounds = _bounds_map(mechanism_id)
    low, high = bounds[parameter]
    span = high - low
    if grid is not None:
        values = [float(value) for value in grid]
        if not values:
            _fail("E-SCHEMA-001", "/grid", "at least one profile grid value", 0, stage="fit")
        for value in values:
            _finite(value, "/grid")
            if not low - 1e-12 <= value <= high + 1e-12:
                _fail(
                    "E-NUM-001", "/grid", f"profile grid values inside the declared box [{low}, {high}]",
                    value, stage="fit",
                )
        values = [min(high, max(low, value)) for value in values]
    else:
        values = [float(value) for value in np.linspace(low, high, int(grid_points))]
    values.append(float(estimate))
    ordered = sorted(values)
    unique: list[float] = []
    for value in ordered:
        if unique and math.isclose(value, unique[-1], rel_tol=0.0, abs_tol=1e-12 * max(1.0, span)):
            continue
        unique.append(value)
    return tuple(unique)


def _endpoint(
    runner: _ProfileRunner,
    estimate: float,
    threshold: float,
    direction: int,
    *,
    refine: bool,
    refine_iterations: int,
) -> tuple[float | None, str, bool, float | None]:
    """Return ``(endpoint, kind, multiple_crossings, raw_bracket_value)`` for one side.

    ``kind`` is ``"crossing"`` (an interior threshold crossing was bracketed and,
    when refinement is enabled, bisected; without refinement the returned value
    is a linear interpolation estimate between the bracketing grid points),
    ``"boundary"`` (the profile is below the threshold at the declared box edge,
    so the interval is truncated there), ``"open"`` (the scanned grid stops while
    still below threshold without reaching the box edge) or ``"failed"`` (the
    profile could not be evaluated).
    """

    low, high = runner.bounds[runner.parameter]
    span = high - low
    points = sorted(
        (point for point in runner.points.values() if point.converged and point.nll is not None),
        key=lambda point: point.parameter_value,
    )
    if direction < 0:
        selected = [point for point in points if point.parameter_value <= estimate]
        box_value = low
    else:
        selected = [point for point in points if point.parameter_value >= estimate]
        box_value = high
    if not selected:
        return None, "failed", False, None
    # Walk away from the estimate: the first profile point above the threshold
    # brackets the nearest boundary of the likelihood-ratio level set.
    ordered = sorted(selected, key=lambda point: point.parameter_value, reverse=(direction < 0))
    inside_point = runner.mle_point
    outside_point: ProfilePoint | None = None
    crossings = 0
    for point in ordered:
        increase = runner.increase(point)
        if increase is None:
            continue
        if increase <= threshold:
            inside_point = point
            continue
        outside_point = point
        crossings += 1
        break
    if outside_point is None:
        lowest = min(point.parameter_value for point in selected)
        highest = max(point.parameter_value for point in selected)
        at_box = (
            math.isclose(lowest, low, rel_tol=0.0, abs_tol=1e-12 * max(1.0, span))
            if direction < 0
            else math.isclose(highest, high, rel_tol=0.0, abs_tol=1e-12 * max(1.0, span))
        )
        if at_box:
            return float(box_value), "boundary", False, None
        return float(inside_point.parameter_value), "open", False, None
    # Detect a re-entry beyond the first crossing (multi-modality / Hessian artifact).
    beyond = False
    for point in ordered:
        if point is outside_point:
            beyond = True
            continue
        if not beyond:
            continue
        increase = runner.increase(point)
        if increase is not None and increase <= threshold:
            crossings += 1
            break
    inside_value = float(inside_point.parameter_value)
    outside_value = float(outside_point.parameter_value)
    inside_increase = float(runner.increase(inside_point) or 0.0)
    outside_increase = float(runner.increase(outside_point) or 0.0)
    denominator = outside_increase - inside_increase
    if denominator > 0.0:
        fraction = (threshold - inside_increase) / denominator
        guess = inside_value + (outside_value - inside_value) * min(1.0, max(0.0, fraction))
    else:
        guess = 0.5 * (inside_value + outside_value)
    if not refine:
        return float(guess), "crossing", crossings > 1, float(outside_value)
    candidate = runner.evaluate(guess)
    candidate_increase = runner.increase(candidate)
    if candidate_increase is None:
        return float(guess), "crossing", crossings > 1, float(outside_value)
    if candidate_increase <= threshold:
        inside_value = float(candidate.parameter_value)
    else:
        outside_value = float(candidate.parameter_value)
    tolerance = DEFAULT_REFINE_RELATIVE_TOLERANCE * max(span, 1e-12)
    for _ in range(int(refine_iterations)):
        if abs(outside_value - inside_value) <= tolerance:
            break
        midpoint = 0.5 * (inside_value + outside_value)
        point = runner.evaluate(midpoint)
        increase = runner.increase(point)
        if increase is None:
            break
        if increase <= threshold:
            inside_value = float(point.parameter_value)
        else:
            outside_value = float(point.parameter_value)
    return float(inside_value), "crossing", crossings > 1, float(outside_value)


def _classify_profile(
    *,
    mechanism_id: str,
    parameter: str,
    estimate: float,
    bounds: tuple[float, float],
    flatness: float,
    at_lower_bound: bool,
    at_upper_bound: bool,
    ci_status: str,
    lower: float | None,
    upper: float | None,
    lower_boundary_hit: bool,
    upper_boundary_hit: bool,
    converged: bool,
    failed_points: int,
    multiple_crossings: bool,
) -> tuple[str, str]:
    """Apply the declared profile classification rule and return ``(status, reason)``."""

    low, high = bounds
    span = high - low
    if not converged:
        return (
            "INCONCLUSIVE",
            "the candidate optimum or the profile nuisance refits are not numerically resolved",
        )
    if failed_points:
        return "INCONCLUSIVE", f"{failed_points} profile grid point(s) could not be evaluated"
    if multiple_crossings:
        return (
            "INCONCLUSIVE",
            "the profile is non-monotone: more than one likelihood-ratio threshold crossing on one side",
        )
    if flatness <= DEFAULT_FLAT_LR_TOLERANCE:
        return (
            "NOT_IDENTIFIABLE",
            f"the profile is flat: the largest 2*dNLL over the declared box is {flatness:.6g} "
            f"< {DEFAULT_FLAT_LR_TOLERANCE:g}",
        )
    zero_boundary = math.isclose(low, 0.0, rel_tol=0.0, abs_tol=1e-15) and parameter == "gamma"
    if at_lower_bound and zero_boundary:
        return (
            "NOT_IDENTIFIABLE",
            "the profile minimum is pinned at the declared zero boundary; no positive profile "
            "lower bound exists, so the positive coefficient value is not identified",
        )
    if ci_status != "closed":
        return (
            "NOT_IDENTIFIABLE",
            f"the profile interval does not close inside the declared box ({ci_status})",
        )
    if lower_boundary_hit or upper_boundary_hit:
        endpoint = "lower" if lower_boundary_hit else "upper"
        return (
            "WEAK",
            f"the profile interval is truncated at the declared {endpoint} parameter bound; "
            "the coefficient cannot be separated from the boundary",
        )
    if lower is not None and upper is not None:
        scale = max(abs(estimate), 0.1 * span, 1e-12)
        relative_width = (upper - lower) / scale
        if relative_width > DEFAULT_WEAK_RELATIVE_WIDTH:
            return (
                "WEAK",
                f"the profile interval is wide relative to the estimate "
                f"(width/scale = {relative_width:.6g} > {DEFAULT_WEAK_RELATIVE_WIDTH:g})",
            )
        return (
            "IDENTIFIABLE",
            "a closed two-sided 95% profile interval inside the declared box excludes the "
            f"boundary: [{lower:.6g}, {upper:.6g}]",
        )
    return "INCONCLUSIVE", "the profile interval could not be resolved"


def profile_likelihood(
    dataset: BenchmarkDataset,
    mechanism_id: str,
    parameter: str,
    *,
    fit: CandidateFit | None = None,
    grid: Sequence[float] | None = None,
    grid_points: int = DEFAULT_PROFILE_GRID_POINTS,
    refine: bool = True,
    refine_iterations: int = DEFAULT_REFINE_ITERATIONS,
    n_starts: int = DEFAULT_MULTI_STARTS,
    seed: int = DEFAULT_SEED,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    kinetics: DeclaredKinetics | None = None,
    forward_map: ForwardMap | None = None,
    splits: Sequence[str] | frozenset[str] | None = None,
) -> ProfileLikelihood:
    """Profile one candidate parameter and classify its identifiability.

    The target is fixed on the declared grid (default: the declared box edges,
    including the ``gamma = 0`` boundary, plus the Stage I-2 MLE); every other
    free parameter is re-optimized by bounded L-BFGS-B from the fitted
    multi-start optimum with deterministic warm starts.  The reported interval
    is the connected ``2 dNLL <= chi2_1(0.95)`` level set around the profile
    minimum, refined by deterministic bisection; a level set that reaches a
    declared bound is truncated there.  The classification vocabulary is
    documented in the module docstring.
    """

    if not isinstance(dataset, BenchmarkDataset):
        _fail("E-SCHEMA-001", "/dataset", "a BenchmarkDataset", type(dataset).__name__)
    _candidate_id(mechanism_id)
    names = candidate_free_parameters(mechanism_id)
    target = _string(parameter, "/parameter")
    if target not in names:
        _fail(
            "E-REF-001", "/parameter", "one of the candidate's declared free parameters",
            {"parameter": target, "free_parameters": names}, stage="fit",
        )
    resolved_grid_points = _positive_int(grid_points, "/grid_points")
    resolved_refine = bool(refine)
    resolved_refine_iterations = _nonnegative_int(refine_iterations, "/refine_iterations")
    if not isinstance(resolved_refine, bool):
        _fail("E-SCHEMA-001", "/refine", "a boolean", None)
    resolved_kinetics = declared_benchmark_kinetics() if kinetics is None else kinetics
    if not isinstance(resolved_kinetics, DeclaredKinetics):
        _fail("E-SCHEMA-001", "/kinetics", "a DeclaredKinetics", type(resolved_kinetics).__name__)
    map_spec = DEFAULT_REPORTED_FORWARD_MAP if forward_map is None else forward_map
    if not isinstance(map_spec, ForwardMap):
        _fail("E-SCHEMA-001", "/forward_map", "a ForwardMap", type(map_spec).__name__)
    selected_splits = frozenset(
        str(value) for value in (DEFAULT_TRAINING_SPLITS if splits is None else splits)
    )

    if fit is None:
        fitted = fit_candidate(
            mechanism_id,
            dataset,
            kinetics=resolved_kinetics,
            n_starts=n_starts,
            seed=seed,
            max_iterations=max_iterations,
        )
    else:
        if not isinstance(fit, CandidateFit):
            _fail("E-SCHEMA-001", "/fit", "a CandidateFit", type(fit).__name__)
        if fit.mechanism_id != mechanism_id:
            _fail(
                "E-REF-001", "/fit/mechanism_id", "the profiled candidate",
                {"fit": fit.mechanism_id, "requested": mechanism_id}, stage="fit",
            )
        fitted = fit

    bounds = _bounds_map(mechanism_id)
    low, high = bounds[target]
    estimate = float(fitted.parameters[target])
    mle_nll = _safe_nll(
        mechanism_id, dataset, fitted.parameters,
        kinetics=resolved_kinetics, forward_map=map_spec, splits=selected_splits,
    )
    messages: list[str] = []
    if not math.isfinite(mle_nll) or mle_nll >= _PROFILE_PENALTY:
        mle_nll = float(fitted.nll) if math.isfinite(float(fitted.nll)) else _PROFILE_PENALTY
        messages.append("the MLE likelihood could not be re-evaluated; the fitted NLL was used")
    if math.isfinite(float(fitted.nll)) and abs(mle_nll - float(fitted.nll)) > _PROFILE_MLE_TOLERANCE:
        messages.append(
            f"the re-evaluated MLE NLL differs from the frozen fit NLL by "
            f"{abs(mle_nll - float(fitted.nll)):.6g} nats"
        )
    numeric_ok = bool(fitted.converged) and fitted.numeric_status == "OK" and mle_nll < _PROFILE_PENALTY
    if not numeric_ok:
        mle_point = ProfilePoint(
            parameter_value=estimate,
            nll=mle_nll if mle_nll < _PROFILE_PENALTY else None,
            nuisance_parameters={name: float(fitted.parameters[name]) for name in names if name != target},
            converged=False,
            at_boundary=False,
            nuisance_at_boundary=False,
            n_evaluations=0,
            diagnostic="the candidate optimum is not numerically resolved",
        )
        return ProfileLikelihood(
            schema=PROFILE_SCHEMA,
            mechanism_id=mechanism_id,
            parameter=target,
            coordinate=_parameter_coordinate(mechanism_id, target),
            bounds=(low, high),
            mle_estimate=estimate,
            mle_nll=float(mle_nll),
            grid=(mle_point,),
            lr_threshold=LR_THRESHOLD,
            boundary_lr_threshold=BOUNDARY_LR_THRESHOLD,
            boundary_lrt_statistic=None,
            boundary_lrt_p_value=None,
            lower=None,
            upper=None,
            ci_status="open_both",
            lower_boundary_hit=False,
            upper_boundary_hit=False,
            at_lower_bound=False,
            at_upper_bound=False,
            flatness=0.0,
            n_profile_refits=0,
            converged=False,
            classification="INCONCLUSIVE",
            reason="the candidate optimum is not numerically resolved",
            messages=tuple(messages),
        )

    runner = _ProfileRunner(
        mechanism_id,
        dataset,
        target,
        fitted.parameters,
        mle_nll,
        kinetics=resolved_kinetics,
        optimization_map=DEFAULT_OPTIMIZATION_FORWARD_MAP,
        reported_map=map_spec,
        splits=selected_splits,
        max_iterations=int(max_iterations),
    )
    initial_grid = _initial_profile_grid(
        mechanism_id, target, estimate, grid=grid, grid_points=resolved_grid_points,
    )
    for value in initial_grid:
        runner.evaluate(value)
    at_lower_bound = math.isclose(
        estimate, low, rel_tol=0.0, abs_tol=DEFAULT_BOUNDARY_TOLERANCE * (high - low),
    )
    at_upper_bound = math.isclose(
        estimate, high, rel_tol=0.0, abs_tol=DEFAULT_BOUNDARY_TOLERANCE * (high - low),
    )

    lower, lower_kind, lower_multiple, _ = _endpoint(
        runner, estimate, LR_THRESHOLD, -1,
        refine=resolved_refine, refine_iterations=resolved_refine_iterations,
    )
    upper, upper_kind, upper_multiple, _ = _endpoint(
        runner, estimate, LR_THRESHOLD, +1,
        refine=resolved_refine, refine_iterations=resolved_refine_iterations,
    )
    failed_points = sum(1 for point in runner.points.values() if not point.converged)
    lower_boundary_hit = lower_kind == "boundary"
    upper_boundary_hit = upper_kind == "boundary"
    if lower_kind == "crossing" and upper_kind == "crossing":
        ci_status = "closed"
    elif lower_kind in {"boundary"} and upper_kind in {"crossing", "boundary"}:
        ci_status = "closed"
    elif upper_kind in {"boundary"} and lower_kind in {"crossing", "boundary"}:
        ci_status = "closed"
    elif lower_kind in {"crossing", "boundary"}:
        ci_status = "open_upper"
    elif upper_kind in {"crossing", "boundary"}:
        ci_status = "open_lower"
    else:
        ci_status = "open_both"
    if lower is not None and upper is not None and lower > upper:
        ci_status = "open_both"

    flatness = max(
        (runner.increase(point) or 0.0 for point in runner.points.values() if point.converged),
        default=0.0,
    )
    boundary_point = runner._find(low)
    boundary_statistic = None
    boundary_p_value = None
    if boundary_point is not None and boundary_point.converged and boundary_point.nll is not None:
        boundary_statistic = max(0.0, 2.0 * (boundary_point.nll - mle_nll))
        boundary_p_value = boundary_lrt_p_value(boundary_statistic)
    converged = bool(fitted.converged) and fitted.numeric_status == "OK" and failed_points <= max(1, len(runner.points) // 4)
    classification, reason = _classify_profile(
        mechanism_id=mechanism_id,
        parameter=target,
        estimate=estimate,
        bounds=(low, high),
        flatness=flatness,
        at_lower_bound=at_lower_bound,
        at_upper_bound=at_upper_bound,
        ci_status=ci_status,
        lower=lower,
        upper=upper,
        lower_boundary_hit=lower_boundary_hit,
        upper_boundary_hit=upper_boundary_hit,
        converged=converged,
        failed_points=failed_points,
        multiple_crossings=bool(lower_multiple or upper_multiple),
    )
    return ProfileLikelihood(
        schema=PROFILE_SCHEMA,
        mechanism_id=mechanism_id,
        parameter=target,
        coordinate=_parameter_coordinate(mechanism_id, target),
        bounds=(low, high),
        mle_estimate=estimate,
        mle_nll=float(mle_nll),
        grid=runner.sorted_points(),
        lr_threshold=LR_THRESHOLD,
        boundary_lr_threshold=BOUNDARY_LR_THRESHOLD,
        boundary_lrt_statistic=boundary_statistic,
        boundary_lrt_p_value=boundary_p_value,
        lower=lower,
        upper=upper,
        ci_status=ci_status,
        lower_boundary_hit=lower_boundary_hit,
        upper_boundary_hit=upper_boundary_hit,
        at_lower_bound=at_lower_bound,
        at_upper_bound=at_upper_bound,
        flatness=float(flatness),
        n_profile_refits=len(runner.points) - 1,
        converged=converged,
        classification=classification,
        reason=reason,
        messages=tuple(messages),
    )


# ---------------------------------------------------------------------------
# Local identifiability


def _coordinate_arrays(
    mechanism_id: str,
    parameters: Mapping[str, float],
) -> tuple[tuple[str, ...], np.ndarray, np.ndarray, np.ndarray]:
    names = candidate_free_parameters(mechanism_id)
    bounds = _bounds_map(mechanism_id)
    kinds: list[str] = []
    lows = np.empty(len(names), dtype=float)
    highs = np.empty(len(names), dtype=float)
    coordinates = np.empty(len(names), dtype=float)
    for index, name in enumerate(names):
        low, high = bounds[name]
        if low > 0.0:
            kinds.append(_LOG_COORDINATE)
            lows[index] = math.log(low)
            highs[index] = math.log(high)
            coordinates[index] = math.log(float(parameters[name]))
        else:
            kinds.append(_DECLARED_SCALE_COORDINATE)
            lows[index] = low
            highs[index] = high
            coordinates[index] = float(parameters[name])
    return tuple(kinds), coordinates, lows, highs


def _parameters_from_coordinates(
    mechanism_id: str,
    kinds: Sequence[str],
    coordinates: np.ndarray,
) -> dict[str, float]:
    names = candidate_free_parameters(mechanism_id)
    bounds = _bounds_map(mechanism_id)
    values: dict[str, float] = {}
    for index, name in enumerate(names):
        value = float(math.exp(float(coordinates[index]))) if kinds[index] == _LOG_COORDINATE else float(
            coordinates[index]
        )
        low, high = bounds[name]
        values[name] = min(high, max(low, value))
    return values


def local_identifiability(
    dataset: BenchmarkDataset,
    mechanism_id: str,
    parameters: Mapping[str, Any] | None = None,
    *,
    fit: CandidateFit | None = None,
    kinetics: DeclaredKinetics | None = None,
    forward_map: ForwardMap | None = None,
    splits: Sequence[str] | frozenset[str] | None = None,
    step: float | None = None,
) -> LocalIdentifiability:
    """Return the observed-information rank and null-space evidence at an optimum.

    The numerical Hessian of the joint training NLL is evaluated in the declared
    coordinates (log for strictly positive parameters, declared scale for
    boundary-capable parameters) with central second differences; a parameter
    within one finite-difference step of a declared bound is shifted to the
    interior first and the shift is recorded as a diagnostic.  The eigenvalue
    spectrum of that Hessian gives the local rank (tolerance
    ``max(1e-6 * largest |eigenvalue|, 1e-4)``), the null-space dimension and
    canonical directions, the condition number and the parameter correlations.
    A rank-deficient record is ``NOT_IDENTIFIABLE``; a full-rank record with a
    condition number above ``DEFAULT_WEAK_CONDITION_NUMBER`` is ``WEAK``.
    """

    if not isinstance(dataset, BenchmarkDataset):
        _fail("E-SCHEMA-001", "/dataset", "a BenchmarkDataset", type(dataset).__name__)
    _candidate_id(mechanism_id)
    names = candidate_free_parameters(mechanism_id)
    if fit is not None and not isinstance(fit, CandidateFit):
        _fail("E-SCHEMA-001", "/fit", "a CandidateFit or None", type(fit).__name__)
    if fit is not None and fit.mechanism_id != mechanism_id:
        _fail(
            "E-REF-001", "/fit/mechanism_id", "the analysed candidate",
            {"fit": fit.mechanism_id, "requested": mechanism_id}, stage="fit",
        )
    if parameters is not None:
        values_map = _mapping(parameters, "/parameters")
        resolved = {}
        for name in names:
            if name not in values_map:
                _fail("E-REF-001", "/parameters", "every free candidate parameter", name, stage="fit")
            resolved[name] = _finite(values_map[name], "/parameters/" + name)
    elif fit is not None:
        resolved = {name: float(fit.parameters[name]) for name in names}
    else:
        resolved = {
            name: 0.5 * (low + high) for name, (low, high) in _bounds_map(mechanism_id).items()
        }
    resolved_kinetics = declared_benchmark_kinetics() if kinetics is None else kinetics
    if not isinstance(resolved_kinetics, DeclaredKinetics):
        _fail("E-SCHEMA-001", "/kinetics", "a DeclaredKinetics", type(resolved_kinetics).__name__)
    map_spec = DEFAULT_REPORTED_FORWARD_MAP if forward_map is None else forward_map
    if not isinstance(map_spec, ForwardMap):
        _fail("E-SCHEMA-001", "/forward_map", "a ForwardMap", type(map_spec).__name__)
    selected_splits = frozenset(
        str(value) for value in (DEFAULT_TRAINING_SPLITS if splits is None else splits)
    )
    base_step = DEFAULT_HESSIAN_LOG_STEP if step is None else _finite(step, "/step", positive=True)
    if not isinstance(base_step, float):
        base_step = float(base_step)

    kinds, coordinates, lows, highs = _coordinate_arrays(mechanism_id, resolved)
    steps = np.asarray(
        [
            base_step
            if kind == _LOG_COORDINATE
            else base_step * (float(high) - float(low))
            for kind, low, high in zip(kinds, lows, highs)
        ],
        dtype=float,
    )
    evaluated = coordinates.copy()
    boundary_shifted = False
    for index in range(evaluated.size):
        span = highs[index] - lows[index]
        margin = max(steps[index] * 1.5, 1e-12 * max(1.0, span))
        if evaluated[index] - lows[index] <= margin:
            evaluated[index] = lows[index] + margin
            boundary_shifted = True
        elif highs[index] - evaluated[index] <= margin:
            evaluated[index] = highs[index] - margin
            boundary_shifted = True
    evaluated_parameters = _parameters_from_coordinates(mechanism_id, kinds, evaluated)

    def objective(vector: np.ndarray) -> float:
        return _safe_nll(
            mechanism_id,
            dataset,
            _parameters_from_coordinates(mechanism_id, kinds, vector),
            kinetics=resolved_kinetics,
            forward_map=map_spec,
            splits=selected_splits,
        )

    dimension = evaluated.size
    diagnostics: list[str] = []
    if boundary_shifted:
        diagnostics.append(
            "an optimum parameter was on a declared bound; the Hessian was evaluated at an "
            "interior offset and the one-sided information is only approximate"
        )
    base_value = objective(evaluated)
    if not math.isfinite(base_value) or base_value >= _PROFILE_PENALTY:
        return _unresolved_local(
            mechanism_id, names, kinds, evaluated_parameters, diagnostics,
            reason="the joint likelihood could not be evaluated at the analysis point",
        )
    information = np.zeros((dimension, dimension), dtype=float)
    evaluations = 1
    for index in range(dimension):
        step_value = float(steps[index])
        plus = evaluated.copy()
        minus = evaluated.copy()
        plus[index] += step_value
        minus[index] -= step_value
        value_plus = objective(plus)
        value_minus = objective(minus)
        evaluations += 2
        if value_plus >= _PROFILE_PENALTY or value_minus >= _PROFILE_PENALTY:
            return _unresolved_local(
                mechanism_id, names, kinds, evaluated_parameters, diagnostics,
                reason="a finite-difference likelihood evaluation was inadmissible",
            )
        information[index, index] = (value_plus - 2.0 * base_value + value_minus) / (step_value * step_value)
    for first in range(dimension):
        for second in range(first + 1, dimension):
            first_step = float(steps[first])
            second_step = float(steps[second])
            offsets = (
                (first_step, second_step, 1.0),
                (first_step, -second_step, -1.0),
                (-first_step, second_step, -1.0),
                (-first_step, -second_step, 1.0),
            )
            total = 0.0
            for delta_first, delta_second, sign in offsets:
                shifted = evaluated.copy()
                shifted[first] += delta_first
                shifted[second] += delta_second
                value = objective(shifted)
                evaluations += 1
                if value >= _PROFILE_PENALTY:
                    return _unresolved_local(
                        mechanism_id, names, kinds, evaluated_parameters, diagnostics,
                        reason="a finite-difference likelihood evaluation was inadmissible",
                    )
                total += sign * value
            information[first, second] = total / (4.0 * first_step * second_step)
            information[second, first] = information[first, second]
    return _local_identifiability_from_information(
        mechanism_id,
        names,
        kinds,
        evaluated_parameters,
        float(base_value),
        information,
        diagnostics=tuple(diagnostics),
        boundary_offset=boundary_shifted,
    )


def _unresolved_local(
    mechanism_id: str,
    names: Sequence[str],
    kinds: Sequence[str],
    parameter_values: Mapping[str, float],
    diagnostics: Sequence[str],
    *,
    reason: str,
) -> LocalIdentifiability:
    dimension = len(names)
    return LocalIdentifiability(
        schema=LOCAL_SCHEMA,
        mechanism_id=mechanism_id,
        parameter_names=tuple(names),
        coordinates=tuple(kinds),
        parameter_values={
            name: float(parameter_values[name]) for name in names
        },
        nll=_PROFILE_PENALTY,
        information=tuple(tuple(0.0 for _ in range(dimension)) for _ in range(dimension)),
        eigenvalues=tuple(0.0 for _ in range(dimension)),
        rank=0,
        null_space_dimension=dimension,
        null_directions=tuple(
            NullDirection(
                index=index,
                eigenvalue=0.0,
                coordinate_loadings={name: (1.0 if position == index else 0.0) for position, name in enumerate(names)},
                parameter_combination="n/a (numerically unresolved)",
                classification="unresolved",
            )
            for index in range(dimension)
        ),
        condition_number=None,
        correlations=(),
        standard_errors={},
        rank_tolerance=DEFAULT_RANK_ABSOLUTE_TOLERANCE,
        numeric_status="NUMERICALLY_UNRESOLVED",
        classification="INCONCLUSIVE",
        reason=reason,
        diagnostics=tuple(diagnostics) + (reason,),
    )


def _local_identifiability_from_information(
    mechanism_id: str,
    names: Sequence[str],
    kinds: Sequence[str],
    parameter_values: Mapping[str, float],
    nll: float,
    information: np.ndarray,
    *,
    diagnostics: Sequence[str] = (),
    boundary_offset: bool = False,
) -> LocalIdentifiability:
    dimension = information.shape[0]
    symmetric = 0.5 * (information + information.T)
    eigenvalues_ascending, eigenvectors = np.linalg.eigh(symmetric)
    eigenvalues = eigenvalues_ascending[::-1]
    eigenvectors = eigenvectors[:, ::-1]
    magnitude = float(np.max(np.abs(eigenvalues))) if eigenvalues.size else 0.0
    rank_tolerance = max(DEFAULT_RANK_RELATIVE_TOLERANCE * magnitude, DEFAULT_RANK_ABSOLUTE_TOLERANCE)
    rank = int(np.sum(eigenvalues > rank_tolerance))
    null_dimension = dimension - rank
    labels = tuple(
        f"log({name})" if kind == _LOG_COORDINATE else name
        for name, kind in zip(names, kinds)
    )
    null_directions: list[NullDirection] = []
    for position in range(rank, dimension):
        vector = np.asarray(eigenvectors[:, position], dtype=float)
        largest_index = int(np.argmax(np.abs(vector)))
        if vector[largest_index] < 0.0:
            vector = -vector
        vector = vector / float(np.linalg.norm(vector))
        loadings = {str(name): float(vector[index]) for index, name in enumerate(names)}
        terms = [
            f"{loadings[name]:+.6f}*{labels[index]}"
            for index, name in enumerate(names)
            if abs(loadings[name]) > 1e-12
        ]
        combination = " ".join(terms) if terms else "0"
        null_directions.append(
            NullDirection(
                index=position - rank,
                eigenvalue=float(eigenvalues[position]),
                coordinate_loadings=loadings,
                parameter_combination=combination,
            )
        )
    condition_number: float | None = None
    positive = [float(value) for value in eigenvalues[:rank] if value > 0.0]
    if positive and rank > 0:
        condition_number = float(positive[0] / positive[-1])
    correlations: list[ParameterCorrelation] = []
    standard_errors: dict[str, float] = {}
    if dimension:
        covariance = np.linalg.pinv(symmetric, hermitian=True)
        diagonal = np.diag(covariance)
        for index, name in enumerate(names):
            if diagonal[index] > 0.0:
                standard_error = math.sqrt(float(diagonal[index]))
                native = (
                    parameter_values[name] * standard_error
                    if kinds[index] == _LOG_COORDINATE
                    else standard_error
                )
                standard_errors[str(name)] = float(native)
        for first in range(dimension):
            for second in range(first + 1, dimension):
                if diagonal[first] <= 0.0 or diagonal[second] <= 0.0:
                    continue
                correlation = float(covariance[first, second] / math.sqrt(diagonal[first] * diagonal[second]))
                correlations.append(
                    ParameterCorrelation(parameter_a=str(names[first]), parameter_b=str(names[second]),
                                         correlation=correlation)
                )
    analysis_diagnostics = list(diagnostics)
    if rank > 0 and float(np.min(eigenvalues[:rank])) < -max(rank_tolerance, 1e-8 * magnitude):
        analysis_diagnostics.append(
            "the observed information is not positive semidefinite at the reported optimum"
        )
        return LocalIdentifiability(
            schema=LOCAL_SCHEMA,
            mechanism_id=mechanism_id,
            parameter_names=tuple(names),
            coordinates=tuple(kinds),
            parameter_values={name: float(parameter_values[name]) for name in names},
            nll=float(nll),
            information=tuple(tuple(float(value) for value in row) for row in symmetric),
            eigenvalues=tuple(float(value) for value in eigenvalues),
            rank=rank,
            null_space_dimension=null_dimension,
            null_directions=tuple(null_directions),
            condition_number=condition_number,
            correlations=tuple(correlations),
            standard_errors=standard_errors,
            rank_tolerance=float(rank_tolerance),
            numeric_status="OK",
            classification="INCONCLUSIVE",
            reason="the observed-information Hessian is not positive semidefinite",
            diagnostics=tuple(analysis_diagnostics),
        )
    if rank < dimension:
        classification = "NOT_IDENTIFIABLE"
        reason = (
            f"the local observed-information rank is {rank} of {dimension}; "
            f"{null_dimension} local null-space direction(s) remain"
        )
    elif condition_number is not None and condition_number > DEFAULT_WEAK_CONDITION_NUMBER:
        classification = "WEAK"
        reason = (
            f"full local rank but the condition number {condition_number:.6g} exceeds "
            f"{DEFAULT_WEAK_CONDITION_NUMBER:g}"
        )
    else:
        classification = "IDENTIFIABLE"
        reason = f"full local observed-information rank {rank} of {dimension}"
    if boundary_offset and classification == "IDENTIFIABLE":
        classification = "WEAK"
        reason = (
            f"full local rank but the optimum is on a declared bound; the observed information was "
            f"evaluated at an interior offset, so the one-sided information is only approximate"
        )
    return LocalIdentifiability(
        schema=LOCAL_SCHEMA,
        mechanism_id=mechanism_id,
        parameter_names=tuple(names),
        coordinates=tuple(kinds),
        parameter_values={name: float(parameter_values[name]) for name in names},
        nll=float(nll),
        information=tuple(tuple(float(value) for value in row) for row in symmetric),
        eigenvalues=tuple(float(value) for value in eigenvalues),
        rank=rank,
        null_space_dimension=null_dimension,
        null_directions=tuple(null_directions),
        condition_number=condition_number,
        correlations=tuple(correlations),
        standard_errors=standard_errors,
        rank_tolerance=float(rank_tolerance),
        numeric_status="OK",
        classification=classification,
        reason=reason,
        diagnostics=tuple(analysis_diagnostics),
    )


# ---------------------------------------------------------------------------
# Equivalence classes


def n4_scale_gauge_direction() -> Mapping[str, float]:
    """Return the exact N4 scale-gauge null direction in extended log coordinates."""

    return freeze_value({name: float(value) for name, value in N4_SCALE_DIRECTION})


def scale_symmetry_equivalence_class(
    *,
    response_scale_anchored: bool,
    input_scale_anchored: bool,
) -> EquivalenceClass:
    """Return the declared N4 response/input scale equivalence class.

    The declared transformation is ``x -> lambda x, f -> lambda f,
    gamma -> gamma / lambda, s -> s / lambda``.  Its one-dimensional gauge
    direction in extended log coordinates is ``(log gamma, log input_scale,
    log response_scale) = (-1, +1, -1)``; ``k_AB`` and ``k_BC`` are invariant,
    and the identified combinations are ``gamma*input_scale`` and
    ``gamma/response_scale`` (plus ``input_scale*response_scale``).  The class is
    declared non-identifiable: ``gamma`` alone cannot be reported, only its
    scale-fixed combinations.
    """

    if not isinstance(response_scale_anchored, bool) or not isinstance(input_scale_anchored, bool):
        _fail("E-SCHEMA-001", "/scale_anchoring", "boolean anchoring flags", None)
    if response_scale_anchored and input_scale_anchored:
        _fail(
            "E-REF-001", "/scale_anchoring", "an unanchored scale direction",
            {"response_scale_anchored": True, "input_scale_anchored": True}, stage="claim",
            remedy="The N4 scale gauge only exists when both the response and input scales are unanchored.",
        )
    return EquivalenceClass(
        class_id="N4_RESPONSE_INPUT_SCALE_GAUGE",
        kind="gauge_scale_symmetry",
        models=("M0", "M1", "M2", "M3"),
        transformation=(
            "x -> lambda x, f -> lambda f, gamma -> gamma / lambda, s -> s / lambda "
            "(one-dimensional scale group; the observable s*h(x) is invariant)"
        ),
        parameter_direction=n4_scale_gauge_direction(),
        identified_combinations=N4_IDENTIFIED_COMBINATIONS,
        tolerance=1e-12,
        note=(
            "with both the input magnitude and the response scale unanchored, gamma alone is not an "
            "identified parameter; only its scale-fixed combinations are. The class is reported as "
            "non-identifiable and never turned into a point estimate."
        ),
    )


def _n0_equivalence_class(dataset: BenchmarkDataset, diagnostics: list[str]) -> EquivalenceClass:
    levels = tuple(sorted({float(level) for panel in dataset.panels for level in panel.input_level_UM_per_min}))
    certificate_note = (
        "N0 observes only steady-state A/B/C per fixed input level and allows the effective input "
        "to be unknown; the M4 family with f_j = q_A f(u_j)/(1 + gamma C*_j) reproduces the M1 "
        "steady state exactly, so the C -> A feedback is not testable regardless of replicates."
    )
    residual = None
    if dataset.truth_id in {"M0", "M1"}:
        truth = truth_for_mechanism(dataset.truth_id)
        residuals = []
        for level in levels:
            certificate = steady_state_equivalence(truth, level)
            residuals.append(float(certificate.max_abs_difference_UM))
        residual = max(residuals) if residuals else 0.0
        diagnostics.append(f"N0 M1/M4 steady-state equivalence residual {residual:.3e} uM")
    else:
        diagnostics.append("N0 negative-control certificate is declared, not numerically re-certified")
    return EquivalenceClass(
        class_id="N0_STEADY_STATE_OBSERVATION_EQUIVALENCE",
        kind="analytic_observation_equivalence",
        models=("M1", "M4"),
        transformation="f_j = q_A f(u_j) / (1 + gamma C*_j) for each fixed input level j",
        parameter_direction={},
        identified_combinations=("k_AB", "k_BC", "f_effective_j"),
        tolerance=1e-12,
        note=certificate_note if residual is None else certificate_note + f" Numeric residual: {residual:.3e} uM.",
    )


def _n1_equivalence_class(dataset: BenchmarkDataset, diagnostics: list[str]) -> EquivalenceClass:
    times = tuple(sorted({float(value) for panel in dataset.panels for value in panel.time_min}))
    levels = tuple(sorted({float(value) for panel in dataset.panels for value in panel.input_level_UM_per_min}))
    residual, prediction = None, None
    if dataset.truth_id in {"M0", "M1", "M2", "M3"}:
        truth = truth_for_mechanism(dataset.truth_id)
        if math.isclose(truth.d_A, truth.d_B, rel_tol=0.0, abs_tol=1e-15):
            kinetics = declared_kinetics(truth)
            parameters = {"k_AB": truth.k_AB, "k_BC": truth.k_BC, "gamma": truth.gamma_per_UM}
            states = simulate_mechanism_trajectory(
                "M1", parameters, kinetics, "a_ko_b_block", times,
                input_level_UM_per_min=levels[0] if levels else truth.base_input_UM_per_min,
                forward_map=DEFAULT_REPORTED_FORWARD_MAP,
            )
            pooled = states[:, STATE_IDS.index("A")] + states[:, STATE_IDS.index("B")]
            predicted = np.asarray(lumped_ab_prediction_UM(truth, times), dtype=float)
            residual = float(np.max(np.abs(pooled - predicted)))
            prediction = "(A0 + B0) * exp(-d_A t)"
            diagnostics.append(f"N1 pooled A+B degeneracy residual {residual:.3e} uM")
        else:
            diagnostics.append(
                "N1 requires d_A = d_B; the supplied generating truth does not satisfy the declared "
                "pooled-Observable degeneracy construction, so no numeric residual is certified"
            )
    else:
        diagnostics.append("N1 negative-control certificate is declared, not numerically re-certified")
    return EquivalenceClass(
        class_id="N1_POOLED_AB_OBSERVABLE_DEGENERACY",
        kind="analytic_observable_degeneracy",
        models=("M0", "M1", "M2", "M3"),
        transformation=(
            "with q_A = 0, v_BC = 0 and d_A = d_B, the pooled A+B trajectory is "
            + (prediction or "(A0 + B0) * exp(-d_A t)")
            + " for every gamma and k_AB"
        ),
        parameter_direction={},
        identified_combinations=("d_A",),
        tolerance=1e-10,
        note=(
            "the pooled A+B observable is exactly degenerate across the candidate set when d_A = d_B; "
            "the C -> A edge is NOT_TESTABLE and additional replicates cannot break the degeneracy."
            + ("" if residual is None else f" Numeric residual: {residual:.3e} uM.")
        ),
    )


# ---------------------------------------------------------------------------
# Deterministic group-bootstrap stability


def _bootstrap_dataset(
    dataset: BenchmarkDataset,
    rng: np.random.Generator,
    replicate: int,
) -> BenchmarkDataset:
    """Resample whole destructive sample groups of every panel with replacement."""

    panels = []
    for panel in dataset.panels:
        groups: dict[str, list[int]] = {}
        for index, sample_id in enumerate(panel.sample_id):
            groups.setdefault(sample_id, []).append(index)
        keys = sorted(groups)
        draws = rng.integers(0, len(keys), size=len(keys))
        rows: list[int] = []
        sample_ids: list[str] = []
        for draw_index, draw in enumerate(np.asarray(draws, dtype=np.int64).tolist()):
            original = keys[int(draw)]
            for row_index in groups[original]:
                rows.append(row_index)
                sample_ids.append(f"bootstrap{replicate}:{original}:{draw_index}")
        index_array = np.asarray(rows, dtype=np.int64)
        panels.append(
            replace(
                panel,
                sample_id=tuple(sample_ids),
                arm_id=tuple(panel.arm_id[index] for index in index_array),
                condition_id=tuple(panel.condition_id[index] for index in index_array),
                input_level_UM_per_min=tuple(panel.input_level_UM_per_min[index] for index in index_array),
                time_min=tuple(panel.time_min[index] for index in index_array),
                replicate_index=tuple(panel.replicate_index[index] for index in index_array),
                observable_id=tuple(panel.observable_id[index] for index in index_array),
                value_intensity=tuple(panel.value_intensity[index] for index in index_array),
                censored=tuple(panel.censored[index] for index in index_array),
                missing=tuple(panel.missing[index] for index in index_array),
                split=tuple(panel.split[index] for index in index_array),
            )
        )
    return replace(dataset, dataset_id=f"{dataset.dataset_id}:bootstrap{replicate}", panels=tuple(panels))


def bootstrap_profile_stability(
    dataset: BenchmarkDataset,
    mechanism_id: str,
    parameter: str,
    *,
    fit: CandidateFit | None = None,
    profile: ProfileLikelihood | None = None,
    replicates: int = DEFAULT_STABILITY_REPLICATES,
    seed: int = DEFAULT_SEED,
    n_starts: int = 1,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    kinetics: DeclaredKinetics | None = None,
    forward_map: ForwardMap | None = None,
    splits: Sequence[str] | frozenset[str] | None = None,
) -> ProfileStability:
    """Deterministic group-bootstrap stability evidence for one profile target.

    Whole independent destructive sample groups are resampled with replacement
    from the root-seeded ``(stream, replicate)`` sub-stream, the candidate is
    re-fitted, and the declared boundary LRT ``2 (NLL(gamma=0) - NLL_min)`` is
    re-evaluated at the bootstrap optimum.  The record reports the estimate
    spread, the coverage of the primary profile interval and the zero-boundary
    exclusion rate.  This is a stability probe under the declared synthetic
    resampling, not a formal repeated-sampling coverage certificate.
    """

    if not isinstance(dataset, BenchmarkDataset):
        _fail("E-SCHEMA-001", "/dataset", "a BenchmarkDataset", type(dataset).__name__)
    _candidate_id(mechanism_id)
    target = _string(parameter, "/parameter")
    if target not in candidate_free_parameters(mechanism_id):
        _fail("E-REF-001", "/parameter", "a free parameter of the candidate", target, stage="fit")
    count = _nonnegative_int(replicates, "/replicates")
    if count <= 0:
        _fail("E-NUM-001", "/replicates", "a positive bootstrap replicate count", count, stage="fit")
    resolved_seed = _nonnegative_int(seed, "/seed")
    resolved_kinetics = declared_benchmark_kinetics() if kinetics is None else kinetics
    if not isinstance(resolved_kinetics, DeclaredKinetics):
        _fail("E-SCHEMA-001", "/kinetics", "a DeclaredKinetics", type(resolved_kinetics).__name__)
    map_spec = DEFAULT_REPORTED_FORWARD_MAP if forward_map is None else forward_map
    if not isinstance(map_spec, ForwardMap):
        _fail("E-SCHEMA-001", "/forward_map", "a ForwardMap", type(map_spec).__name__)
    selected_splits = frozenset(
        str(value) for value in (DEFAULT_TRAINING_SPLITS if splits is None else splits)
    )
    if fit is not None and fit.mechanism_id != mechanism_id:
        _fail("E-REF-001", "/fit/mechanism_id", "the profiled candidate", fit.mechanism_id, stage="fit")
    if profile is not None and (profile.mechanism_id != mechanism_id or profile.parameter != target):
        _fail("E-REF-001", "/profile", "a profile of the same candidate and parameter", None, stage="fit")
    bounds = _bounds_map(mechanism_id)
    low, high = bounds[target]

    outcomes: list[StabilityReplicate] = []
    for replicate_index in range(count):
        child = np.random.SeedSequence(entropy=resolved_seed, spawn_key=(_STABILITY_STREAM_INDEX, replicate_index))
        rng = np.random.Generator(np.random.PCG64(child))
        fit_seed = int(np.random.Generator(np.random.PCG64(child.spawn(1)[0])).integers(0, 2**31 - 1))
        try:
            bootstrap = _bootstrap_dataset(dataset, rng, replicate_index)
            replicate_fit = fit_candidate(
                mechanism_id,
                bootstrap,
                kinetics=resolved_kinetics,
                n_starts=_positive_int(n_starts, "/n_starts"),
                seed=fit_seed,
                max_iterations=max_iterations,
            )
        except (ContractError, ValueError, FloatingPointError):
            outcomes.append(
                StabilityReplicate(
                    index=replicate_index,
                    estimate=None,
                    boundary_lrt_statistic=None,
                    excludes_zero=False,
                    in_primary_interval=False,
                    converged=False,
                    diagnostic="the bootstrap re-fit failed",
                )
            )
            continue
        converged = bool(replicate_fit.converged) and replicate_fit.numeric_status == "OK"
        estimate = float(replicate_fit.parameters[target])
        boundary_point = _profile_point(
            mechanism_id,
            bootstrap,
            target,
            low,
            replicate_fit.parameters,
            kinetics=resolved_kinetics,
            optimization_map=DEFAULT_OPTIMIZATION_FORWARD_MAP,
            reported_map=map_spec,
            splits=selected_splits,
            max_iterations=max_iterations,
        )
        boundary_statistic = None
        if boundary_point.converged and boundary_point.nll is not None and math.isfinite(float(replicate_fit.nll)):
            boundary_statistic = max(0.0, 2.0 * (boundary_point.nll - float(replicate_fit.nll)))
        excludes_zero = boundary_statistic is not None and boundary_statistic > LR_THRESHOLD
        in_primary_interval = False
        if profile is not None and profile.lower is not None and profile.upper is not None:
            in_primary_interval = bool(profile.lower <= estimate <= profile.upper)
        outcomes.append(
            StabilityReplicate(
                index=replicate_index,
                estimate=estimate if converged else None,
                boundary_lrt_statistic=boundary_statistic,
                excludes_zero=bool(excludes_zero),
                in_primary_interval=bool(in_primary_interval),
                converged=bool(converged),
                diagnostic="" if converged else "the bootstrap optimum is not numerically resolved",
            )
        )
    usable = [outcome for outcome in outcomes if outcome.converged and outcome.estimate is not None]
    converged_fraction = len(usable) / count
    estimates = [float(outcome.estimate) for outcome in usable if outcome.estimate is not None]
    estimate_spread = (max(estimates) - min(estimates)) if len(estimates) > 1 else (0.0 if estimates else None)
    interval_coverage = (
        sum(1 for outcome in usable if outcome.in_primary_interval) / len(usable)
        if usable and profile is not None and profile.lower is not None
        else None
    )
    boundary_exclusion_rate = (
        sum(1 for outcome in usable if outcome.excludes_zero) / len(usable) if usable else None
    )
    primary_identifiable = profile is not None and profile.classification == "IDENTIFIABLE"
    width = profile.interval_width if profile is not None else None
    if len(usable) < max(1, math.ceil(0.75 * count)):
        stable = False
        reason = "fewer than 75% of the deterministic bootstrap replicates converged"
    elif primary_identifiable:
        stable = bool(
            interval_coverage is not None and interval_coverage >= 0.75
            and (boundary_exclusion_rate is None or boundary_exclusion_rate >= 0.75)
            and (estimate_spread is None or width is None or estimate_spread <= 2.0 * max(width, 1e-12))
        )
        reason = (
            "the bootstrap target estimates and the zero-boundary exclusion are consistent with the "
            "primary profile interval" if stable else
            "the bootstrap target estimates or the zero-boundary exclusion are not consistent with "
            "the primary profile interval"
        )
    else:
        stable = converged_fraction >= 0.75
        reason = (
            "the bootstrap target estimates are numerically stable; the primary profile verdict is "
            "not IDENTIFIABLE, so stability does not upgrade it"
            if stable else "the bootstrap target estimates are not numerically stable"
        )
    return ProfileStability(
        schema=STABILITY_SCHEMA,
        mechanism_id=mechanism_id,
        parameter=target,
        primary_profile_digest=profile.digest if profile is not None else "",
        seed=resolved_seed,
        method=(
            "deterministic group bootstrap of independent destructive sample units (root seed, "
            "stability stream, one re-fit plus one zero-boundary profile point per replicate)"
        ),
        replicates=tuple(outcomes),
        estimate_spread=estimate_spread,
        interval_coverage=interval_coverage,
        boundary_exclusion_rate=boundary_exclusion_rate,
        converged_fraction=float(converged_fraction),
        stable=bool(stable),
        reason=reason,
    )


# ---------------------------------------------------------------------------
# Aggregation


def _parameter_identifiability(profile: ProfileLikelihood) -> ParameterIdentifiability:
    boundary: str | None = None
    if profile.at_lower_bound and math.isclose(profile.bounds[0], 0.0, rel_tol=0.0, abs_tol=1e-15):
        boundary = "zero_lower"
    elif profile.lower_boundary_hit:
        boundary = "box_lower"
    elif profile.upper_boundary_hit:
        boundary = "box_upper"
    return ParameterIdentifiability(
        mechanism_id=profile.mechanism_id,
        parameter=profile.parameter,
        estimate=profile.mle_estimate,
        lower=profile.lower,
        upper=profile.upper,
        ci_status=profile.ci_status,
        classification=profile.classification,
        boundary=boundary,
        at_boundary=bool(profile.at_lower_bound or profile.at_upper_bound),
        flatness=profile.flatness,
        lr_threshold=profile.lr_threshold,
        boundary_lrt_statistic=profile.boundary_lrt_statistic,
        boundary_lrt_p_value=profile.boundary_lrt_p_value,
        profile_digest=profile.digest,
        reason=profile.reason,
    )


_STATUS_SEVERITY = {
    "IDENTIFIABLE": 0,
    "WEAK": 1,
    "NOT_IDENTIFIABLE": 2,
    "NOT_TESTABLE": 3,
    "INCONCLUSIVE": 4,
}


def _candidate_status(profiles: Mapping[str, ProfileLikelihood]) -> str:
    if not profiles:
        return "INCONCLUSIVE"
    return max(
        (profile.classification for profile in profiles.values()),
        key=lambda status: _STATUS_SEVERITY[status],
    )


def _resolve_profile_parameters(
    candidate_ids: Sequence[str],
    profile_parameters: Mapping[str, Sequence[str]] | None,
) -> dict[str, tuple[str, ...]]:
    requested: dict[str, tuple[str, ...]] = {}
    supplied = None if profile_parameters is None else _mapping(profile_parameters, "/profile_parameters")
    for mechanism_id in candidate_ids:
        free = candidate_free_parameters(mechanism_id)
        if supplied is not None and mechanism_id in supplied:
            values = tuple(str(value) for value in supplied[mechanism_id])
            if not values:
                _fail(
                    "E-SCHEMA-001", "/profile_parameters/" + mechanism_id,
                    "a non-empty parameter sequence", values, stage="fit",
                )
            for value in values:
                if value not in free:
                    _fail(
                        "E-REF-001", "/profile_parameters/" + mechanism_id,
                        "the candidate's declared free parameters",
                        {"parameter": value, "free_parameters": free}, stage="fit",
                    )
            requested[mechanism_id] = values
        else:
            requested[mechanism_id] = ("gamma",) if "gamma" in free else (free[0],)
    if supplied is not None:
        extra = [str(key) for key in supplied if str(key) not in candidate_ids]
        if extra:
            _fail(
                "E-REF-001", "/profile_parameters", "profile parameters only for requested candidates", extra,
                stage="fit",
            )
    return requested


def _interpretation(
    *,
    scale_anchoring: Mapping[str, bool],
    regime_id: str,
) -> Mapping[str, str]:
    anchored = bool(scale_anchoring["response_scale_anchored"] and scale_anchoring["input_scale_anchored"])
    return freeze_value(
        {
            "scope": (
                "profile-likelihood and local observed-information identifiability conditional on the "
                "declared model class, parameter coordinates, known nuisance table and synthetic design; "
                "no global structural-identifiability proof"
            ),
            "profile_rule": (
                "two-sided 95% likelihood-ratio interval at 2*dNLL = chi2_1(0.95) = 3.8415; a level set "
                "that reaches a declared parameter bound is truncated there and reported as a boundary hit"
            ),
            "boundary_rule": (
                "gamma >= 0 is a declared parameter boundary; a positive profile lower bound requires the "
                "two-sided interval to exclude zero, while the nested gamma = 0 LRT uses the "
                "0.5 chi2_0 + 0.5 chi2_1 mixture (2*dNLL = 2.7055 at 95% one-sided)"
            ),
            "local_rule": (
                "rank from the eigenvalue spectrum of the numerical observed information; log coordinates "
                "for strictly positive parameters, the declared scale for boundary-capable parameters; "
                "tolerance max(1e-6 * largest |eigenvalue|, 1e-4)"
            ),
            "robustness_rule": (
                "deterministic group bootstrap of independent destructive sample units; profile target and "
                "zero-boundary LRT re-estimated per replicate and compared with the primary interval"
            ),
            "power": (
                "identification power is design- and data-size dependent; sparse or noisy designs are "
                "expected to return WEAK or NOT_IDENTIFIABLE rather than a forced positive lower bound"
            ),
            "coverage": (
                "the reported interval is a likelihood-ratio interval under the declared lognormal "
                "measurement model; it is not a repeated-sampling coverage certificate"
            ),
            "gauge": (
                "nominal gauge only; absolute response scale and input magnitude require external "
                "calibration, and the N4 scale class is non-identifiable when both are unanchored"
                if not anchored
                else "the declared response scale s = 1 uM^-1 and input magnitude are anchored; the N4 "
                "scale gauge is broken in this analysis"
            ),
            "interpretation": (
                "a per-candidate status of IDENTIFIABLE is a statement about the declared parameter inside "
                "the declared model and design, not about a real mechanism or a real-data claim"
            ),
            "negative_control": (
                "N0 and N1 are declared NOT_TESTABLE controls; no candidate fit and no forced discovery is "
                "reported for them"
                if regime_id in {"N0", "N1"}
                else "not a negative-control design"
            ),
        }
    )


def _report_config(
    *,
    dataset: BenchmarkDataset,
    candidate_ids: Sequence[str],
    profile_grid_points: int,
    refine: bool,
    refine_iterations: int,
    n_starts: int,
    max_iterations: int,
    seed: int,
    response_scale_anchored: bool,
    input_scale_anchored: bool,
    stability_replicates: int,
) -> Mapping[str, Any]:
    return freeze_value(
        {
            "profile_confidence": DEFAULT_LR_CONFIDENCE,
            "lr_threshold": LR_THRESHOLD,
            "boundary_lr_threshold": BOUNDARY_LR_THRESHOLD,
            "flat_lr_tolerance": DEFAULT_FLAT_LR_TOLERANCE,
            "weak_relative_width": DEFAULT_WEAK_RELATIVE_WIDTH,
            "weak_condition_number": DEFAULT_WEAK_CONDITION_NUMBER,
            "rank_relative_tolerance": DEFAULT_RANK_RELATIVE_TOLERANCE,
            "rank_absolute_tolerance": DEFAULT_RANK_ABSOLUTE_TOLERANCE,
            "boundary_tolerance": DEFAULT_BOUNDARY_TOLERANCE,
            "profile_grid_points": int(profile_grid_points),
            "refine_intervals": bool(refine),
            "refine_iterations": int(refine_iterations),
            "optimizer": "L-BFGS-B",
            "n_starts": int(n_starts),
            "max_iterations": int(max_iterations),
            "seed": int(seed),
            "splits": tuple(sorted(DEFAULT_TRAINING_SPLITS)),
            "candidate_ids": tuple(str(value) for value in candidate_ids),
            "response_scale_anchored": bool(response_scale_anchored),
            "input_scale_anchored": bool(input_scale_anchored),
            "stability_replicates": int(stability_replicates),
            "likelihood": "declared conditionally independent lognormal intensity with left censoring",
            "forward_map": {
                "integrator": DEFAULT_REPORTED_FORWARD_MAP.integrator,
                "rtol": DEFAULT_REPORTED_FORWARD_MAP.rtol,
                "atol": DEFAULT_REPORTED_FORWARD_MAP.atol,
            },
            "regime_id": dataset.regime_id,
        }
    )


def _base_report(
    dataset: BenchmarkDataset,
    *,
    profiles: Mapping[str, Mapping[str, ProfileLikelihood]],
    parameter_table: Sequence[ParameterIdentifiability],
    candidate_status: Mapping[str, str],
    profile_status: str,
    local: Mapping[str, LocalIdentifiability],
    equivalence_classes: Sequence[EquivalenceClass],
    stability: Sequence[ProfileStability],
    scale_anchoring: Mapping[str, bool],
    config: Mapping[str, Any],
    diagnostics: Sequence[str],
    candidate_ids: Sequence[str],
) -> IdentifiabilityReport:
    return IdentifiabilityReport(
        schema=IDENTIFIABILITY_SCHEMA,
        report_id=(
            f"stage_i_identifiability:{dataset.regime_id}:{dataset.truth_id}:{dataset.digest[:16]}"
        ),
        edge=PRIMARY_EDGE,
        edge_parameter="gamma",
        regime_id=dataset.regime_id,
        dataset_digest=dataset.digest,
        design_digest=dataset.design_digest,
        truth_id=dataset.truth_id,
        candidate_ids=tuple(candidate_ids),
        profiles=profiles,
        parameter_table=tuple(parameter_table),
        candidate_profile_status=candidate_status,
        profile_status=profile_status,
        local=local,
        equivalence_classes=tuple(equivalence_classes),
        stability=tuple(stability),
        scale_anchoring=scale_anchoring,
        config=config,
        interpretation=_interpretation(scale_anchoring=scale_anchoring, regime_id=dataset.regime_id),
        diagnostics=tuple(diagnostics) + (
            "synthetic-only Stage I benchmark analysis; no real data is fitted, opened or claimed",
        ),
        synthetic_only=True,
        real_data_allowed=False,
    )


def _negative_control_identifiability(
    dataset: BenchmarkDataset,
    *,
    kinetics: DeclaredKinetics,
    forward_map: ForwardMap,
    scale_anchoring: Mapping[str, bool],
) -> IdentifiabilityReport:
    diagnostics: list[str] = [
        "synthetic negative control: no candidate is fitted and no discovery is forced",
    ]
    local: dict[str, LocalIdentifiability] = {}
    candidate_status: dict[str, str] = {}
    if dataset.regime_id == "N0":
        equivalence_classes = (_n0_equivalence_class(dataset, diagnostics),)
        profile_status = "NOT_TESTABLE"
        diagnostics.append("N0 steady-state equivalence: the C -> A feedback is NOT_TESTABLE")
    else:
        equivalence_classes = (_n1_equivalence_class(dataset, diagnostics),)
        profile_status = "NOT_TESTABLE"
        diagnostics.append("N1 pooled A+B degeneracy: the C -> A feedback is NOT_TESTABLE")
        parameters: dict[str, float]
        if dataset.truth_id in {"M0", "M1", "M2", "M3"}:
            truth = truth_for_mechanism(dataset.truth_id)
            parameters = {
                "k_AB": truth.k_AB,
                "k_BC": truth.k_BC,
                "gamma": truth.gamma_per_UM,
            }
        else:
            parameters = {name: 0.5 * (low + high) for name, (low, high) in _bounds_map("M1").items()}
        record = local_identifiability(
            dataset,
            "M1",
            parameters=parameters,
            kinetics=kinetics,
            forward_map=forward_map,
        )
        local["M1"] = record
        candidate_status["M1"] = record.classification
        diagnostics.append(
            "N1 numerical local information: rank "
            f"{record.rank} of {len(record.parameter_names)} (null-space dimension "
            f"{record.null_space_dimension})"
        )
    return _base_report(
        dataset,
        profiles={},
        parameter_table=(),
        candidate_status=candidate_status,
        profile_status=profile_status,
        local=local,
        equivalence_classes=equivalence_classes,
        stability=(),
        scale_anchoring=scale_anchoring,
        config=_report_config(
            dataset=dataset,
            candidate_ids=(),
            profile_grid_points=0,
            refine=False,
            refine_iterations=0,
            n_starts=0,
            max_iterations=0,
            seed=DEFAULT_SEED,
            response_scale_anchored=bool(scale_anchoring["response_scale_anchored"]),
            input_scale_anchored=bool(scale_anchoring["input_scale_anchored"]),
            stability_replicates=0,
        ),
        diagnostics=diagnostics,
        candidate_ids=(),
    )


def assess_identifiability(
    dataset: BenchmarkDataset,
    *,
    candidate_ids: Sequence[str] = ("M1",),
    profile_parameters: Mapping[str, Sequence[str]] | None = None,
    fits: Mapping[str, CandidateFit] | None = None,
    compute_local: bool = True,
    profile_grid_points: int = DEFAULT_PROFILE_GRID_POINTS,
    refine: bool = True,
    refine_iterations: int = DEFAULT_REFINE_ITERATIONS,
    n_starts: int = DEFAULT_MULTI_STARTS,
    seed: int = DEFAULT_SEED,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    kinetics: DeclaredKinetics | None = None,
    forward_map: ForwardMap | None = None,
    splits: Sequence[str] | frozenset[str] | None = None,
    stability_replicates: int = DEFAULT_STABILITY_REPLICATES,
    stability_n_starts: int = 1,
    response_scale_anchored: bool = True,
    input_scale_anchored: bool = True,
) -> IdentifiabilityReport:
    """Run the aggregated G3 identifiability analysis on one synthetic dataset.

    The declared negative controls ``N0`` and ``N1`` are returned as
    ``NOT_TESTABLE`` without any candidate fit (with the analytic equivalence
    certificate and, for ``N1``, a numerical local rank of zero).  Otherwise
    every requested candidate is fitted (or reuses the supplied Stage I-2
    :class:`~cytoweave.stage_i_discovery.CandidateFit`), each requested
    parameter is profiled, the local observed information is computed unless
    disabled, the deterministic bootstrap stability probe is run when requested,
    and the declared scale/equivalence classes are attached.  When both the
    response scale and the input magnitude are unanchored the ``N4`` scale gauge
    is reported and the edge-level status is ``NOT_IDENTIFIABLE`` (the profile is
    conditional on the declared nominal gauge only).
    """

    if not isinstance(dataset, BenchmarkDataset):
        _fail("E-SCHEMA-001", "/dataset", "a BenchmarkDataset", type(dataset).__name__)
    if not isinstance(response_scale_anchored, bool) or not isinstance(input_scale_anchored, bool):
        _fail("E-SCHEMA-001", "/scale_anchoring", "boolean anchoring flags", None)
    if not isinstance(compute_local, bool):
        _fail("E-SCHEMA-001", "/compute_local", "a boolean", None)
    resolved_grid_points = _positive_int(profile_grid_points, "/profile_grid_points")
    resolved_refine_iterations = _nonnegative_int(refine_iterations, "/refine_iterations")
    if not isinstance(refine, bool):
        _fail("E-SCHEMA-001", "/refine", "a boolean", None)
    resolved_stability = _nonnegative_int(stability_replicates, "/stability_replicates")
    resolved_stability_starts = _positive_int(stability_n_starts, "/stability_n_starts")
    resolved_kinetics = declared_benchmark_kinetics() if kinetics is None else kinetics
    if not isinstance(resolved_kinetics, DeclaredKinetics):
        _fail("E-SCHEMA-001", "/kinetics", "a DeclaredKinetics", type(resolved_kinetics).__name__)
    map_spec = DEFAULT_REPORTED_FORWARD_MAP if forward_map is None else forward_map
    if not isinstance(map_spec, ForwardMap):
        _fail("E-SCHEMA-001", "/forward_map", "a ForwardMap", type(map_spec).__name__)
    selected_splits = frozenset(
        str(value) for value in (DEFAULT_TRAINING_SPLITS if splits is None else splits)
    )
    scale_anchoring = freeze_value(
        {
            "response_scale_anchored": bool(response_scale_anchored),
            "input_scale_anchored": bool(input_scale_anchored),
        }
    )
    candidates = tuple(_candidate_id(value, "/candidate_ids") for value in candidate_ids)
    if len(set(candidates)) != len(candidates):
        _fail("E-SCHEMA-001", "/candidate_ids", "unique candidate IDs", candidates)
    resolved_fits: dict[str, CandidateFit] = {}
    if fits is not None:
        supplied = _mapping(fits, "/fits")
        for mechanism_id, value in supplied.items():
            _candidate_id(mechanism_id, "/fits")
            if mechanism_id not in candidates:
                _fail(
                    "E-REF-001", "/fits", "fits only for the requested candidates", mechanism_id, stage="fit",
                )
            if not isinstance(value, CandidateFit):
                _fail("E-SCHEMA-001", "/fits", "CandidateFit records", type(value).__name__)
            if value.mechanism_id != mechanism_id:
                _fail("E-SCHEMA-001", "/fits", "fit keys matching the fit mechanism", None, stage="fit")
            resolved_fits[mechanism_id] = value

    if dataset.regime_id in {"N0", "N1"}:
        return _negative_control_identifiability(
            dataset,
            kinetics=resolved_kinetics,
            forward_map=map_spec,
            scale_anchoring=scale_anchoring,
        )

    requested = _resolve_profile_parameters(candidates, profile_parameters)
    diagnostics: list[str] = []
    equivalence_classes: list[EquivalenceClass] = []
    if not response_scale_anchored and not input_scale_anchored:
        equivalence_classes.append(
            scale_symmetry_equivalence_class(
                response_scale_anchored=response_scale_anchored,
                input_scale_anchored=input_scale_anchored,
            )
        )
        diagnostics.append(
            "N4 response/input scale gauge is active: gamma alone is not identified, only its "
            "scale-fixed combinations; the profile below is conditional on the declared nominal gauge"
        )
    elif response_scale_anchored != input_scale_anchored:
        diagnostics.append(
            "only one of the response scale and the input magnitude is unanchored; the exact N4 scale "
            "gauge requires both to be unanchored, so the scale class is not declared"
        )
    profiles: dict[str, Mapping[str, ProfileLikelihood]] = {}
    parameter_table: list[ParameterIdentifiability] = []
    candidate_status: dict[str, str] = {}
    stabilities: list[ProfileStability] = []
    local_records: dict[str, LocalIdentifiability] = {}
    for mechanism_id in candidates:
        fit = resolved_fits.get(mechanism_id)
        if fit is None:
            fit = fit_candidate(
                mechanism_id,
                dataset,
                kinetics=resolved_kinetics,
                n_starts=n_starts,
                seed=seed,
                max_iterations=max_iterations,
            )
            if not fit.converged or fit.numeric_status != "OK":
                diagnostics.append(
                    f"{mechanism_id} candidate fit is not numerically resolved; its profile evidence "
                    "is INCONCLUSIVE"
                )
        mechanism_profiles: dict[str, ProfileLikelihood] = {}
        for parameter in requested[mechanism_id]:
            profile = profile_likelihood(
                dataset,
                mechanism_id,
                parameter,
                fit=fit,
                grid_points=resolved_grid_points,
                refine=refine,
                refine_iterations=resolved_refine_iterations,
                max_iterations=max_iterations,
                kinetics=resolved_kinetics,
                forward_map=map_spec,
                splits=selected_splits,
            )
            mechanism_profiles[parameter] = profile
            parameter_table.append(_parameter_identifiability(profile))
            if not profile.converged:
                diagnostics.append(f"{mechanism_id}/{parameter}: profile not numerically resolved")
            if profile.classification == "NOT_IDENTIFIABLE":
                diagnostics.append(f"{mechanism_id}/{parameter}: {profile.reason}")
        profiles[mechanism_id] = freeze_value(mechanism_profiles)
        status = _candidate_status(mechanism_profiles)
        candidate_status[mechanism_id] = status
        if compute_local:
            record = local_identifiability(
                dataset,
                mechanism_id,
                parameters=fit.parameters,
                kinetics=resolved_kinetics,
                forward_map=map_spec,
                splits=selected_splits,
            )
            local_records[mechanism_id] = record
            diagnostics.append(
                f"{mechanism_id} local observed-information rank {record.rank} of "
                f"{len(record.parameter_names)} (null-space dimension {record.null_space_dimension})"
            )
        if resolved_stability > 0:
            primary = requested[mechanism_id][0]
            stabilities.append(
                bootstrap_profile_stability(
                    dataset,
                    mechanism_id,
                    primary,
                    fit=fit,
                    profile=mechanism_profiles[primary],
                    replicates=resolved_stability,
                    seed=seed,
                    n_starts=resolved_stability_starts,
                    max_iterations=max_iterations,
                    kinetics=resolved_kinetics,
                    forward_map=map_spec,
                    splits=selected_splits,
                )
            )

    local_aggregate: dict[str, LocalIdentifiability] = dict(local_records)
    if not response_scale_anchored and not input_scale_anchored:
        profile_status = "NOT_IDENTIFIABLE"
    elif candidates:
        profile_status = candidate_status.get("M1", next(iter(candidate_status.values())))
    else:
        profile_status = "INCONCLUSIVE"
    config = _report_config(
        dataset=dataset,
        candidate_ids=candidates,
        profile_grid_points=resolved_grid_points,
        refine=refine,
        refine_iterations=resolved_refine_iterations,
        n_starts=n_starts,
        max_iterations=max_iterations,
        seed=seed,
        response_scale_anchored=response_scale_anchored,
        input_scale_anchored=input_scale_anchored,
        stability_replicates=resolved_stability,
    )
    return _base_report(
        dataset,
        profiles=profiles,
        parameter_table=parameter_table,
        candidate_status=candidate_status,
        profile_status=profile_status,
        local=local_aggregate,
        equivalence_classes=equivalence_classes,
        stability=stabilities,
        scale_anchoring=scale_anchoring,
        config=config,
        diagnostics=diagnostics,
        candidate_ids=candidates,
    )


def assess_candidate_identifiability(
    dataset: BenchmarkDataset,
    fit: CandidateFit,
    *,
    parameters: Sequence[str] | None = None,
    compute_local: bool = True,
    **kwargs: Any,
) -> IdentifiabilityReport:
    """Run the G3 analysis for one already-fitted :class:`CandidateFit`."""

    if not isinstance(fit, CandidateFit):
        _fail("E-SCHEMA-001", "/fit", "a CandidateFit", type(fit).__name__)
    requested = tuple(parameters) if parameters is not None else None
    return assess_identifiability(
        dataset,
        candidate_ids=(fit.mechanism_id,),
        profile_parameters={fit.mechanism_id: requested} if requested is not None else None,
        fits={fit.mechanism_id: fit},
        compute_local=compute_local,
        **kwargs,
    )


def apply_profile_status(
    report: DiscoveryReport,
    analysis: IdentifiabilityReport,
) -> DiscoveryReport:
    """Fill a Stage I-2 discovery report's ``profile_status`` fields.

    The returned report is a new immutable record: the candidate-ledger
    ``profile_status`` of every analysed candidate is replaced by its G3 status,
    the edge-evidence ``profile_status`` becomes the aggregated verdict, and one
    diagnostic line records the analysis digest.  Every other field of the
    discovery report is preserved unchanged; the input report is never mutated.
    """

    if not isinstance(report, DiscoveryReport):
        _fail("E-SCHEMA-001", "/report", "a DiscoveryReport", type(report).__name__, stage="claim")
    if report.schema != DISCOVERY_SCHEMA:
        _fail("E-SCHEMA-001", "/report/schema", DISCOVERY_SCHEMA, report.schema, stage="claim")
    if not isinstance(analysis, IdentifiabilityReport):
        _fail("E-SCHEMA-001", "/analysis", "an IdentifiabilityReport", type(analysis).__name__, stage="claim")
    if report.dataset_digest != analysis.dataset_digest:
        _fail(
            "E-REF-001", "/analysis/dataset_digest", "the discovery report's dataset", analysis.dataset_digest,
            stage="claim", remedy="Run assess_identifiability on the exact dataset of the discovery report.",
        )
    statuses = dict(analysis.candidate_profile_status)
    ledger = tuple(
        replace(fit, profile_status=statuses[fit.mechanism_id]) if fit.mechanism_id in statuses else fit
        for fit in report.candidate_ledger
    )
    edge = replace(report.edge_evidence, profile_status=analysis.profile_status)
    diagnostics = report.diagnostics + (
        "I-3 G3 profile/local identifiability: "
        f"{analysis.profile_status} (analysis digest {analysis.digest[:16]})",
    )
    return replace(
        report,
        candidate_ledger=ledger,
        edge_evidence=edge,
        diagnostics=diagnostics,
    )


def assess_report_identifiability(
    report: DiscoveryReport,
    dataset: BenchmarkDataset,
    **kwargs: Any,
) -> tuple[IdentifiabilityReport, DiscoveryReport]:
    """Run G3 on a discovery report's own fitted ledger and fill its statuses."""

    if not isinstance(report, DiscoveryReport):
        _fail("E-SCHEMA-001", "/report", "a DiscoveryReport", type(report).__name__, stage="claim")
    if not isinstance(dataset, BenchmarkDataset):
        _fail("E-SCHEMA-001", "/dataset", "a BenchmarkDataset", type(dataset).__name__)
    if report.dataset_digest != dataset.digest:
        _fail(
            "E-REF-001", "/dataset", "the exact dataset of the discovery report",
            {"report": report.dataset_digest, "dataset": dataset.digest}, stage="claim",
        )
    candidates = tuple(kwargs.pop("candidate_ids", ("M1",)))
    fits = {fit.mechanism_id: fit for fit in report.candidate_ledger if fit.mechanism_id in candidates}
    analysis = assess_identifiability(
        dataset,
        candidate_ids=candidates,
        fits=fits,
        **kwargs,
    )
    return analysis, apply_profile_status(report, analysis)


__all__ = [
    "BOUNDARY_LR_THRESHOLD",
    "CI_STATUSES",
    "DEFAULT_FLAT_LR_TOLERANCE",
    "DEFAULT_HESSIAN_LINEAR_STEP",
    "DEFAULT_HESSIAN_LOG_STEP",
    "DEFAULT_LR_CONFIDENCE",
    "DEFAULT_MAX_PROFILE_POINTS",
    "DEFAULT_PROFILE_GRID_POINTS",
    "DEFAULT_RANK_ABSOLUTE_TOLERANCE",
    "DEFAULT_RANK_RELATIVE_TOLERANCE",
    "DEFAULT_REFINE_ITERATIONS",
    "DEFAULT_STABILITY_REPLICATES",
    "DEFAULT_TRAINING_SPLITS",
    "DEFAULT_WEAK_CONDITION_NUMBER",
    "DEFAULT_WEAK_RELATIVE_WIDTH",
    "IDENTIFIABILITY_SCHEMA",
    "LOCAL_SCHEMA",
    "LR_THRESHOLD",
    "N4_IDENTIFIED_COMBINATIONS",
    "N4_SCALE_DIRECTION",
    "PROFILE_SCHEMA",
    "PROFILE_STATUSES",
    "STABILITY_SCHEMA",
    "EquivalenceClass",
    "IdentifiabilityReport",
    "LocalIdentifiability",
    "NullDirection",
    "ParameterCorrelation",
    "ParameterIdentifiability",
    "ProfileLikelihood",
    "ProfilePoint",
    "ProfileStability",
    "StabilityReplicate",
    "apply_profile_status",
    "assess_candidate_identifiability",
    "assess_identifiability",
    "assess_report_identifiability",
    "bootstrap_profile_stability",
    "candidate_nll",
    "local_identifiability",
    "n4_scale_gauge_direction",
    "profile_likelihood",
    "scale_symmetry_equivalence_class",
]
