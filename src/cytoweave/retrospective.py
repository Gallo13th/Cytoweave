"""Retrospective observation-scale forecasting with fixed predeclared shapes.

This is a small, deliberately narrow benchmark module.  It does **not** fit a
problem, estimate biological rates, compare mechanisms, or optimize anything.
It asks one question only: given positive observation-scale measurements at
training times, which of a fixed, predeclared set of analytic log-linear
trajectories is *feasible* under a training-only threshold, and how do those
retained alternatives score on later holdout times?

Fixed candidate family
    ``y(t) = A * exp(v * (t - t_anchor))`` with analytic dimensionless slope
    ``dlog(y)/dt = v`` in units of 1/h.  The predeclared default set is
    ``constant`` (v = 0), ``up_slow`` / ``down_slow`` (v = +/-log(2)/18) and
    ``up_fast`` / ``down_fast`` (v = +/-log(4)/18), i.e. doubling/halving every
    18 h and quadrupling/quartering every 18 h.  The slopes are fixed shape
    parameters, never fitted numbers: the module reports no biological rate.

Nuisance amplitude gauge
    The amplitude ``A`` is a nuisance response/scale factor.  It is fixed by
    anchoring each analyte's candidate trajectory at that analyte's **first
    training observation**: ``A = y_train(t_anchor)``.  The amplitude is a
    gauge choice, not an identified response factor; therefore every candidate
    comparison is invariant to a global multiplication of the observations.

Training-only admission
    A candidate is feasible when every training point satisfies the absolute
    log-error threshold ``|log(predicted / observed)| <= log(2)``.  All
    feasible alternatives are retained; one yields ``UNIQUE``, several yield
    ``AMBIGUOUS`` and none yields the explicit ``NO_CANDIDATE`` outcome (an
    expected result, never an exception).  Holdout values are never consulted
    here and can never change feasibility, so a candidate cannot be selected on
    holdout.

Scoring
    :func:`score_holdout` is a separate, pure function of a completed
    :class:`TrainingReport` and later holdout observations.  It reports the
    observations, every training-feasible candidate prediction and error, the
    elementwise median prediction across retained alternatives (an ambiguity
    summary, not a selected model), the error of that median prediction, and a
    persistence baseline defined as the last training value.  Per-analyte
    aggregate errors are medians over the holdout points.  The threshold, the
    candidate set and the selection rule are fixed constants of the report.

Deliberate non-goals, stated through ``DISABLED_CLAIMS``: no absolute
concentration, flux or rate inference, no response-scale identification, no
unique-dynamics or unique-mechanism claim, no causal or intervention claim.
The optional fixed G1 pathway projection belongs to the caller's runner and is
intentionally not part of this module.

The module is imported as ``cytoweave.retrospective``.  It is not re-exported
from the package root, matching the other narrow stage modules.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from functools import partial
import json
import math
import numbers
import re
from statistics import median
from typing import Any

from ._numeric import representable_float
from .errors import contract_fail
from .specs import FrozenSpec, stable_digest


RETROSPECTIVE_SCHEMA = "cytoweave.retrospective.observation_trajectory_forecast/v1"
"""Schema tag carried by every report payload."""

CANDIDATE_RESPONSE_PERIOD_H = 18.0
"""Fixed response period of the predeclared candidates: slow x2, fast x4."""

DEFAULT_TRAINING_ABS_LOG_TOLERANCE = math.log(2.0)
"""Training threshold: absolute log error no larger than log(2)."""

TRAINING_THRESHOLD_SLACK = 1e-12
"""Floating-point-only slack for an inclusive ``<=`` threshold comparison."""

TRAINING_SELECTION_RULE = "training_only"
"""Candidates are admitted or rejected from training observations only."""

PREDICTION_RULE = "median_of_training_feasible_candidates"
"""Ambiguity summary across retained alternatives; never a selection rule."""

BASELINE_RULE = "persistence_last_training_value"
"""Baseline prediction: the analyte's last training observation, held constant."""

DISABLED_CLAIMS = (
    "absolute_concentration",
    "absolute_flux",
    "absolute_rate",
    "biological_rate_estimate",
    "causal_effect",
    "intervention_optimization",
    "mechanistic_identification",
    "response_scale_identification",
    "unique_dynamics",
    "unique_mechanism",
)
"""Claims this benchmark never supports, attached to every report payload."""

_SHA256 = re.compile(r"[0-9a-f]{64}")


# ---------------------------------------------------------------------------
# Small validation helpers


_fail = partial(contract_fail, stage="fit")


def _brief(value: Any, limit: int = 160) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    text = repr(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _text(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        _fail("E-SCHEMA-001", path, "a non-empty string", _brief(value))
    return value


def _items(value: Any, path: str) -> tuple[Any, ...]:
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Iterable):
        _fail("E-SCHEMA-001", path, "an ordered sequence", _brief(value))
    try:
        return tuple(value)
    except TypeError:
        _fail("E-SCHEMA-001", path, "an ordered sequence", _brief(value))


def _finite_real(value: Any, path: str, *, stage: str = "fit") -> float:
    number = representable_float(value)
    if number is None:
        _fail("E-NUM-001", path, "a finite real number", _brief(value), stage=stage)
    return number


def _positive_real(value: Any, path: str, *, stage: str = "fit") -> float:
    number = _finite_real(value, path, stage=stage)
    if number <= 0.0:
        _fail("E-OBS-001", path, "a strictly positive observation-scale value", number, stage=stage)
    return number


def _times(value: Any, path: str, *, stage: str = "fit") -> tuple[float, ...]:
    raw = _items(value, path)
    if not raw:
        _fail("E-TIME-001", path, "a non-empty ordered time sequence", _brief(value), stage=stage)
    result: list[float] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, numbers.Real):
            _fail("E-TIME-001", path, "finite numeric physical times", _brief(item), stage=stage)
        # A huge integer is type-allowed but not representable as a finite float;
        # report it at this path instead of leaking ``float(10**400)``.
        number = representable_float(item)
        if number is None:
            _fail("E-NUM-001", path, "finite physical times", _brief(item), stage=stage)
        result.append(number)
    if any(later <= earlier for earlier, later in zip(result, result[1:])):
        _fail(
            "E-TIME-001",
            path,
            "strictly increasing physical times",
            tuple(result),
            stage=stage,
        )
    return tuple(result)


def _observations(value: Any, path: str, expected_length: int, *, stage: str = "fit") -> tuple[float, ...]:
    raw = _items(value, path)
    if len(raw) != expected_length:
        _fail(
            "E-SCHEMA-001",
            path,
            f"exactly one strictly positive value per time ({expected_length})",
            len(raw),
            stage=stage,
        )
    return tuple(_positive_real(item, path, stage=stage) for item in raw)


def _positive_prediction(log_value: float, path: str) -> float:
    try:
        value = math.exp(log_value)
    except OverflowError:
        _fail(
            "E-NUM-001",
            path,
            "a representable finite positive prediction",
            log_value,
            remedy="Use training/holdout times for which the fixed candidate shape stays representable.",
        )
    if not math.isfinite(value) or value <= 0.0:
        _fail(
            "E-NUM-001",
            path,
            "a representable finite positive prediction",
            log_value,
        )
    return value


def _median(values: Sequence[float]) -> float:
    return float(median(values))


# ---------------------------------------------------------------------------
# Fixed predeclared candidate shapes


@dataclass(frozen=True)
class TrajectoryShape(FrozenSpec):
    """One fixed analytic shape ``y(t) = A * exp(v * (t - t_anchor))``.

    ``log_slope_per_h`` is a predeclared dimensionless shape parameter in 1/h,
    not an estimated biological rate.
    """

    name: str
    log_slope_per_h: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _text(self.name, "/name"))
        object.__setattr__(
            self, "log_slope_per_h", _finite_real(self.log_slope_per_h, "/log_slope_per_h")
        )
        super().__post_init__()

    def predict(self, amplitude: float, anchor_time_h: float, time_h: float) -> float:
        """Evaluate the fixed shape with a gauge-fixed nuisance amplitude."""

        strength = _positive_real(amplitude, "/amplitude")
        anchor = _finite_real(anchor_time_h, "/anchor_time_h")
        time = _finite_real(time_h, "/time_h")
        return strength * math.exp(self.log_slope_per_h * (time - anchor))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "log_slope_per_h": self.log_slope_per_h,
            "response_period_h": CANDIDATE_RESPONSE_PERIOD_H,
        }


DEFAULT_CANDIDATE_SHAPES: tuple[TrajectoryShape, ...] = (
    TrajectoryShape("constant", 0.0),
    TrajectoryShape("up_slow", math.log(2.0) / CANDIDATE_RESPONSE_PERIOD_H),
    TrajectoryShape("down_slow", -math.log(2.0) / CANDIDATE_RESPONSE_PERIOD_H),
    TrajectoryShape("up_fast", math.log(4.0) / CANDIDATE_RESPONSE_PERIOD_H),
    TrajectoryShape("down_fast", -math.log(4.0) / CANDIDATE_RESPONSE_PERIOD_H),
)
"""The fixed predeclared candidate set; no slope is ever fitted."""


@dataclass(frozen=True)
class RetrospectiveConfig(FrozenSpec):
    """Training threshold plus the candidate set used by the benchmark.

    ``candidate_shapes`` defaults to :data:`DEFAULT_CANDIDATE_SHAPES`.  Passing
    another fixed tuple is only for synthetic qualification of this machinery
    and is not a model-selection or rate-inference API.
    """

    training_abs_log_tolerance: float = DEFAULT_TRAINING_ABS_LOG_TOLERANCE
    candidate_shapes: tuple[TrajectoryShape, ...] = DEFAULT_CANDIDATE_SHAPES

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "training_abs_log_tolerance",
            _positive_real(self.training_abs_log_tolerance, "/training_abs_log_tolerance"),
        )
        shapes = tuple(self.candidate_shapes)
        if not shapes:
            _fail("E-SCHEMA-001", "/candidate_shapes", "at least one fixed candidate shape", shapes)
        for index, shape in enumerate(shapes):
            if not isinstance(shape, TrajectoryShape):
                _fail(
                    "E-SCHEMA-001",
                    f"/candidate_shapes/{index}",
                    "a TrajectoryShape",
                    type(shape).__name__,
                )
        names = tuple(shape.name for shape in shapes)
        if len(set(names)) != len(names):
            _fail("E-REF-001", "/candidate_shapes", "unique candidate shape names", names)
        object.__setattr__(self, "candidate_shapes", shapes)
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return {
            "training_abs_log_tolerance": self.training_abs_log_tolerance,
            "candidate_shapes": [shape.to_dict() for shape in self.candidate_shapes],
        }


DEFAULT_CONFIG = RetrospectiveConfig()
"""Default benchmark configuration: five fixed shapes and the log(2) threshold."""


# ---------------------------------------------------------------------------
# Immutable observation input


@dataclass(frozen=True)
class ObservationSeries(FrozenSpec):
    """Positive observation-scale measurements for one analyte over physical time.

    Times are explicit hours and strictly increasing.  Values are strictly
    positive observation-scale quantities (for example relative intensities);
    zeros, negatives and missing values are rejected rather than silently
    repaired, because the fixed candidates live in log space.
    """

    analyte_id: str
    times_h: tuple[float, ...]
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "analyte_id", _text(self.analyte_id, "/analyte_id"))
        times = _times(self.times_h, "/times_h")
        values = _observations(self.values, "/values", len(times))
        object.__setattr__(self, "times_h", times)
        object.__setattr__(self, "values", values)
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return {
            "analyte_id": self.analyte_id,
            "times_h": list(self.times_h),
            "values": list(self.values),
        }


# ---------------------------------------------------------------------------
# Training report objects


class TrainingOutcome(str, Enum):
    """Explicit training-only outcome vocabulary."""

    UNIQUE = "UNIQUE"
    AMBIGUOUS = "AMBIGUOUS"
    NO_CANDIDATE = "NO_CANDIDATE"


@dataclass(frozen=True)
class CandidateFit(FrozenSpec):
    """One candidate shape fitted only through its nuisance amplitude gauge."""

    shape_name: str
    log_slope_per_h: float
    amplitude: float
    predicted_values: tuple[float, ...]
    abs_log_errors: tuple[float, ...]
    max_abs_log_error: float
    feasible: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape_name", _text(self.shape_name, "/shape_name"))
        object.__setattr__(
            self, "log_slope_per_h", _finite_real(self.log_slope_per_h, "/log_slope_per_h")
        )
        object.__setattr__(self, "amplitude", _positive_real(self.amplitude, "/amplitude"))
        predicted = tuple(_positive_real(value, "/predicted_values") for value in self.predicted_values)
        errors = tuple(
            _finite_real(value, "/abs_log_errors") for value in self.abs_log_errors
        )
        if len(predicted) != len(errors) or not errors:
            _fail(
                "E-SCHEMA-001",
                "/abs_log_errors",
                "one non-negative absolute log error per predicted point",
                (len(predicted), len(errors)),
            )
        if any(value < 0.0 for value in errors):
            _fail("E-NUM-001", "/abs_log_errors", "non-negative absolute log errors", errors)
        maximum = max(errors)
        if not math.isclose(maximum, float(self.max_abs_log_error), rel_tol=0.0, abs_tol=1e-12):
            _fail(
                "E-NUM-001",
                "/max_abs_log_error",
                "the maximum of abs_log_errors",
                _brief((maximum, self.max_abs_log_error)),
            )
        if not isinstance(self.feasible, bool):
            _fail("E-SCHEMA-001", "/feasible", "a boolean", _brief(self.feasible))
        object.__setattr__(self, "predicted_values", predicted)
        object.__setattr__(self, "abs_log_errors", errors)
        object.__setattr__(self, "max_abs_log_error", maximum)
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return {
            "shape_name": self.shape_name,
            "log_slope_per_h": self.log_slope_per_h,
            "amplitude": self.amplitude,
            "predicted_values": list(self.predicted_values),
            "abs_log_errors": list(self.abs_log_errors),
            "max_abs_log_error": self.max_abs_log_error,
            "feasible": self.feasible,
        }


@dataclass(frozen=True)
class AnalyteTraining(FrozenSpec):
    """Training outcome and all retained candidate fits for one analyte."""

    analyte_id: str
    anchor_time_h: float
    anchor_value: float
    times_h: tuple[float, ...]
    observed_values: tuple[float, ...]
    last_training_time_h: float
    last_training_value: float
    candidates: tuple[CandidateFit, ...]
    feasible_shapes: tuple[str, ...]
    outcome: TrainingOutcome | str

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(self, "analyte_id", _text(self.analyte_id, "/analyte_id"))
        object.__setattr__(self, "anchor_time_h", _finite_real(self.anchor_time_h, "/anchor_time_h"))
        object.__setattr__(self, "anchor_value", _positive_real(self.anchor_value, "/anchor_value"))
        times = tuple(_finite_real(value, "/times_h") for value in self.times_h)
        observed = tuple(_positive_real(value, "/observed_values") for value in self.observed_values)
        if not times:
            _fail("E-TIME-001", "/times_h", "a non-empty ordered training time sequence", times)
        if len(times) != len(observed):
            _fail("E-SCHEMA-001", "/observed_values", "one value per training time", len(observed))
        if any(later <= earlier for earlier, later in zip(times, times[1:])):
            _fail("E-TIME-001", "/times_h", "strictly increasing training times", times)
        if times[0] != self.anchor_time_h:
            _fail("E-TIME-001", "/anchor_time_h", "the first training time", self.anchor_time_h)
        if observed[0] != self.anchor_value:
            _fail("E-OBS-001", "/anchor_value", "the first training value", self.anchor_value)
        if times[-1] != self.last_training_time_h:
            _fail("E-TIME-001", "/last_training_time_h", "the last training time", self.last_training_time_h)
        if observed[-1] != self.last_training_value:
            _fail("E-OBS-001", "/last_training_value", "the last training value", self.last_training_value)
        candidates = tuple(self.candidates)
        if not candidates:
            _fail("E-SCHEMA-001", "/candidates", "at least one fixed candidate fit", candidates)
        for index, candidate in enumerate(candidates):
            if not isinstance(candidate, CandidateFit):
                _fail(
                    "E-SCHEMA-001",
                    f"/candidates/{index}",
                    "a CandidateFit",
                    type(candidate).__name__,
                )
        shapes = tuple(candidate.shape_name for candidate in candidates)
        if len(set(shapes)) != len(shapes):
            _fail("E-REF-001", "/candidates", "unique candidate shape names", shapes)
        feasible = tuple(candidate.shape_name for candidate in candidates if candidate.feasible)
        declared = tuple(self.feasible_shapes)
        if declared != feasible:
            _fail(
                "E-SCHEMA-001",
                "/feasible_shapes",
                "exactly the feasible candidate names in declaration order",
                _brief((declared, feasible)),
            )
        expected_outcome = (
            TrainingOutcome.NO_CANDIDATE
            if not feasible
            else TrainingOutcome.UNIQUE
            if len(feasible) == 1
            else TrainingOutcome.AMBIGUOUS
        )
        try:
            outcome = TrainingOutcome(self.outcome)
        except ValueError:
            _fail(
                "E-SCHEMA-001",
                "/outcome",
                "one of UNIQUE, AMBIGUOUS, NO_CANDIDATE",
                _brief(self.outcome),
            )
        if outcome is not expected_outcome:
            _fail("E-SCHEMA-001", "/outcome", expected_outcome.value, outcome.value)
        object.__setattr__(self, "times_h", times)
        object.__setattr__(self, "observed_values", observed)
        object.__setattr__(self, "candidates", candidates)
        object.__setattr__(self, "feasible_shapes", declared)
        object.__setattr__(self, "outcome", outcome)

    def to_dict(self) -> dict[str, Any]:
        return {
            "analyte_id": self.analyte_id,
            "anchor_time_h": self.anchor_time_h,
            "anchor_value": self.anchor_value,
            "times_h": list(self.times_h),
            "observed_values": list(self.observed_values),
            "last_training_time_h": self.last_training_time_h,
            "last_training_value": self.last_training_value,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "feasible_shapes": list(self.feasible_shapes),
            "outcome": self.outcome.value,
        }


@dataclass(frozen=True)
class TrainingReport(FrozenSpec):
    """Immutable, JSON-friendly result of the training-only admission step."""

    schema: str
    config: RetrospectiveConfig
    analytes: tuple[AnalyteTraining, ...]

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.schema != RETROSPECTIVE_SCHEMA:
            _fail("E-SCHEMA-001", "/schema", RETROSPECTIVE_SCHEMA, _brief(self.schema))
        if not isinstance(self.config, RetrospectiveConfig):
            _fail("E-SCHEMA-001", "/config", "a RetrospectiveConfig", type(self.config).__name__)
        analytes = tuple(self.analytes)
        if not analytes:
            _fail("E-SCHEMA-001", "/analytes", "at least one trained analyte", analytes)
        ids = tuple(analyte.analyte_id for analyte in analytes)
        if len(set(ids)) != len(ids):
            _fail("E-REF-001", "/analytes", "unique analyte ids", ids)
        for index, analyte in enumerate(analytes):
            if not isinstance(analyte, AnalyteTraining):
                _fail(
                    "E-SCHEMA-001",
                    f"/analytes/{index}",
                    "an AnalyteTraining",
                    type(analyte).__name__,
                )
            expected_shapes = tuple(shape.name for shape in self.config.candidate_shapes)
            actual_shapes = tuple(candidate.shape_name for candidate in analyte.candidates)
            if actual_shapes != expected_shapes:
                _fail(
                    "E-REF-001",
                    f"/analytes/{index}/candidates",
                    "the configured candidate shapes in declaration order",
                    _brief((actual_shapes, expected_shapes)),
                )
        object.__setattr__(self, "analytes", analytes)

    def analyte(self, analyte_id: str) -> AnalyteTraining:
        """Return the training record for one analyte; raise ``KeyError`` if absent."""

        for analyte in self.analytes:
            if analyte.analyte_id == analyte_id:
                return analyte
        raise KeyError(analyte_id)

    @property
    def digest(self) -> str:
        """Deterministic digest of the training report payload."""

        return stable_digest(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "selection_rule": TRAINING_SELECTION_RULE,
            "threshold": {
                "metric": "max_abs_log_error",
                "comparison": "<=",
                "value": self.config.training_abs_log_tolerance,
                "float_slack": TRAINING_THRESHOLD_SLACK,
            },
            "config": self.config.to_dict(),
            "analytes": [analyte.to_dict() for analyte in self.analytes],
            "disabled_claims": list(DISABLED_CLAIMS),
        }

    def to_json(self, *, indent: int = 2) -> str:
        payload = self.to_dict()
        payload["training_digest"] = self.digest
        return json.dumps(
            payload, ensure_ascii=False, sort_keys=True, indent=indent, allow_nan=False
        )


# ---------------------------------------------------------------------------
# Holdout scoring objects


@dataclass(frozen=True)
class HoldoutCandidatePrediction(FrozenSpec):
    """One retained candidate's prediction and absolute log error at a holdout time."""

    shape_name: str
    log_slope_per_h: float
    predicted_value: float
    abs_log_error: float

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(self, "shape_name", _text(self.shape_name, "/shape_name"))
        object.__setattr__(
            self, "log_slope_per_h", _finite_real(self.log_slope_per_h, "/log_slope_per_h", stage="run")
        )
        object.__setattr__(
            self, "predicted_value", _positive_real(self.predicted_value, "/predicted_value", stage="run")
        )
        error = _finite_real(self.abs_log_error, "/abs_log_error", stage="run")
        if error < 0.0:
            _fail("E-NUM-001", "/abs_log_error", "a non-negative absolute log error", error, stage="run")
        object.__setattr__(self, "abs_log_error", error)

    def to_dict(self) -> dict[str, Any]:
        return {
            "shape_name": self.shape_name,
            "log_slope_per_h": self.log_slope_per_h,
            "predicted_value": self.predicted_value,
            "abs_log_error": self.abs_log_error,
        }


@dataclass(frozen=True)
class HoldoutPointScore(FrozenSpec):
    """One holdout observation scored against retained candidates and the baseline.

    ``median_prediction`` is the elementwise median across retained candidate
    predictions.  ``median_prediction_abs_log_error`` is
    ``|log(median_prediction / observed_value)|``, not the median of candidate
    errors (the per-candidate errors are listed in ``predictions``).
    """

    analyte_id: str
    time_h: float
    observed_value: float
    predictions: tuple[HoldoutCandidatePrediction, ...]
    median_prediction: float | None
    median_prediction_abs_log_error: float | None
    baseline_prediction: float
    baseline_abs_log_error: float

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(self, "analyte_id", _text(self.analyte_id, "/analyte_id"))
        object.__setattr__(self, "time_h", _finite_real(self.time_h, "/time_h", stage="run"))
        object.__setattr__(
            self, "observed_value", _positive_real(self.observed_value, "/observed_value", stage="run")
        )
        predictions = tuple(self.predictions)
        for index, prediction in enumerate(predictions):
            if not isinstance(prediction, HoldoutCandidatePrediction):
                _fail(
                    "E-SCHEMA-001",
                    f"/predictions/{index}",
                    "a HoldoutCandidatePrediction",
                    type(prediction).__name__,
                    stage="run",
                )
        names = tuple(prediction.shape_name for prediction in predictions)
        if len(set(names)) != len(names):
            _fail("E-REF-001", "/predictions", "unique candidate shape names", names, stage="run")
        if predictions:
            expected_median = _median(tuple(prediction.predicted_value for prediction in predictions))
            expected_error = abs(math.log(expected_median) - math.log(self.observed_value))
            if self.median_prediction is None or self.median_prediction_abs_log_error is None:
                _fail(
                    "E-SCHEMA-001",
                    "/median_prediction",
                    "a median prediction and error when candidates were retained",
                    None,
                    stage="run",
                )
            if not math.isclose(
                float(self.median_prediction), expected_median, rel_tol=1e-12, abs_tol=1e-15
            ):
                _fail(
                    "E-NUM-001",
                    "/median_prediction",
                    "the elementwise median of retained predictions",
                    _brief((self.median_prediction, expected_median)),
                    stage="run",
                )
            if not math.isclose(
                float(self.median_prediction_abs_log_error),
                expected_error,
                rel_tol=1e-12,
                abs_tol=1e-15,
            ):
                _fail(
                    "E-NUM-001",
                    "/median_prediction_abs_log_error",
                    "the median of retained candidate errors",
                    _brief((self.median_prediction_abs_log_error, expected_error)),
                    stage="run",
                )
            object.__setattr__(self, "median_prediction", float(self.median_prediction))
            object.__setattr__(
                self, "median_prediction_abs_log_error", float(self.median_prediction_abs_log_error)
            )
        else:
            if self.median_prediction is not None or self.median_prediction_abs_log_error is not None:
                _fail(
                    "E-SCHEMA-001",
                    "/median_prediction",
                    "None when no candidate was retained",
                    _brief((self.median_prediction, self.median_prediction_abs_log_error)),
                    stage="run",
                )
        object.__setattr__(
            self, "baseline_prediction", _positive_real(self.baseline_prediction, "/baseline_prediction", stage="run")
        )
        baseline_error = _finite_real(self.baseline_abs_log_error, "/baseline_abs_log_error", stage="run")
        if baseline_error < 0.0:
            _fail(
                "E-NUM-001",
                "/baseline_abs_log_error",
                "a non-negative absolute log error",
                baseline_error,
                stage="run",
            )
        object.__setattr__(self, "predictions", predictions)
        object.__setattr__(self, "baseline_abs_log_error", baseline_error)

    def to_dict(self) -> dict[str, Any]:
        return {
            "analyte_id": self.analyte_id,
            "time_h": self.time_h,
            "observed_value": self.observed_value,
            "predictions": [prediction.to_dict() for prediction in self.predictions],
            "median_prediction": self.median_prediction,
            "median_prediction_abs_log_error": self.median_prediction_abs_log_error,
            "baseline_prediction": self.baseline_prediction,
            "baseline_abs_log_error": self.baseline_abs_log_error,
        }


@dataclass(frozen=True)
class HoldoutAnalyteScore(FrozenSpec):
    """Holdout scores and ambiguity-aware aggregates for one analyte.

    ``observed_median`` is the median holdout observation.
    ``median_prediction_abs_log_error`` and ``baseline_abs_log_error`` are
    medians of the pointwise errors when more than one holdout point exists.
    ``candidate_abs_log_error_medians`` maps each retained shape to the median
    of its pointwise absolute log errors.  The candidate-based aggregates are
    ``None``/empty exactly when no candidate was retained; the persistence
    baseline is always reported.
    """

    analyte_id: str
    training_outcome: TrainingOutcome | str
    feasible_shapes: tuple[str, ...]
    points: tuple[HoldoutPointScore, ...]
    observed_median: float
    median_prediction_abs_log_error: float | None
    baseline_abs_log_error: float
    candidate_abs_log_error_medians: Mapping[str, float]

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(self, "analyte_id", _text(self.analyte_id, "/analyte_id"))
        try:
            training_outcome = TrainingOutcome(self.training_outcome)
        except ValueError:
            _fail(
                "E-SCHEMA-001",
                "/training_outcome",
                "one of UNIQUE, AMBIGUOUS, NO_CANDIDATE",
                _brief(self.training_outcome),
                stage="run",
            )
        object.__setattr__(self, "training_outcome", training_outcome)
        feasible = tuple(self.feasible_shapes)
        points = tuple(self.points)
        if not points:
            _fail("E-SCHEMA-001", "/points", "at least one holdout point", points, stage="run")
        for index, point in enumerate(points):
            if not isinstance(point, HoldoutPointScore):
                _fail(
                    "E-SCHEMA-001",
                    f"/points/{index}",
                    "a HoldoutPointScore",
                    type(point).__name__,
                    stage="run",
                )
            if point.analyte_id != self.analyte_id:
                _fail(
                    "E-REF-001",
                    f"/points/{index}/analyte_id",
                    self.analyte_id,
                    point.analyte_id,
                    stage="run",
                )
        observed_median = float(self.observed_median)
        expected_observed = _median(tuple(point.observed_value for point in points))
        if not math.isclose(observed_median, expected_observed, rel_tol=1e-12, abs_tol=1e-15):
            _fail(
                "E-NUM-001",
                "/observed_median",
                "the median of the holdout observations",
                _brief((observed_median, expected_observed)),
                stage="run",
            )
        medians = self.candidate_abs_log_error_medians
        declared = tuple(sorted(str(name) for name in medians))
        if declared != tuple(sorted(feasible)):
            _fail(
                "E-SCHEMA-001",
                "/candidate_abs_log_error_medians",
                "exactly the retained candidate shapes",
                _brief((declared, feasible)),
                stage="run",
            )
        for name, value in medians.items():
            error = _finite_real(value, f"/candidate_abs_log_error_medians/{name}", stage="run")
            if error < 0.0:
                _fail(
                    "E-NUM-001",
                    f"/candidate_abs_log_error_medians/{name}",
                    "a non-negative absolute log error",
                    error,
                    stage="run",
                )
        if feasible:
            if self.median_prediction_abs_log_error is None:
                _fail(
                    "E-SCHEMA-001",
                    "/median_prediction_abs_log_error",
                    "a median error when candidates were retained",
                    None,
                    stage="run",
                )
            object.__setattr__(
                self,
                "median_prediction_abs_log_error",
                _finite_real(self.median_prediction_abs_log_error, "/median_prediction_abs_log_error", stage="run"),
            )
        elif self.median_prediction_abs_log_error is not None:
            _fail(
                "E-SCHEMA-001",
                "/median_prediction_abs_log_error",
                "None when no candidate was retained",
                _brief(self.median_prediction_abs_log_error),
                stage="run",
            )
        baseline_error = _finite_real(self.baseline_abs_log_error, "/baseline_abs_log_error", stage="run")
        if baseline_error < 0.0:
            _fail(
                "E-NUM-001",
                "/baseline_abs_log_error",
                "a non-negative absolute log error",
                baseline_error,
                stage="run",
            )
        object.__setattr__(self, "feasible_shapes", feasible)
        object.__setattr__(self, "points", points)
        object.__setattr__(self, "observed_median", observed_median)
        object.__setattr__(self, "baseline_abs_log_error", baseline_error)

    def to_dict(self) -> dict[str, Any]:
        return {
            "analyte_id": self.analyte_id,
            "training_outcome": self.training_outcome.value,
            "feasible_shapes": list(self.feasible_shapes),
            "points": [point.to_dict() for point in self.points],
            "observed_median": self.observed_median,
            "median_prediction_abs_log_error": self.median_prediction_abs_log_error,
            "baseline_abs_log_error": self.baseline_abs_log_error,
            "candidate_abs_log_error_medians": {
                str(name): float(value) for name, value in self.candidate_abs_log_error_medians.items()
            },
        }


@dataclass(frozen=True)
class HoldoutReport(FrozenSpec):
    """Immutable, JSON-friendly holdout scoring result.

    ``training_digest`` ties the scores back to the exact training report; the
    scores themselves never alter that report or its feasibility decisions.
    """

    schema: str
    training_digest: str
    analytes: tuple[HoldoutAnalyteScore, ...]

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.schema != RETROSPECTIVE_SCHEMA:
            _fail("E-SCHEMA-001", "/schema", RETROSPECTIVE_SCHEMA, _brief(self.schema), stage="run")
        if not isinstance(self.training_digest, str) or not _SHA256.fullmatch(self.training_digest):
            _fail(
                "E-SCHEMA-001",
                "/training_digest",
                "a lowercase SHA-256 hex digest",
                _brief(self.training_digest),
                stage="run",
            )
        analytes = tuple(self.analytes)
        if not analytes:
            _fail("E-SCHEMA-001", "/analytes", "at least one scored analyte", analytes, stage="run")
        ids = tuple(analyte.analyte_id for analyte in analytes)
        if len(set(ids)) != len(ids):
            _fail("E-REF-001", "/analytes", "unique analyte ids", ids, stage="run")
        for index, analyte in enumerate(analytes):
            if not isinstance(analyte, HoldoutAnalyteScore):
                _fail(
                    "E-SCHEMA-001",
                    f"/analytes/{index}",
                    "a HoldoutAnalyteScore",
                    type(analyte).__name__,
                    stage="run",
                )
        object.__setattr__(self, "analytes", analytes)

    def analyte(self, analyte_id: str) -> HoldoutAnalyteScore:
        """Return the holdout score for one analyte; raise ``KeyError`` if absent."""

        for analyte in self.analytes:
            if analyte.analyte_id == analyte_id:
                return analyte
        raise KeyError(analyte_id)

    @property
    def digest(self) -> str:
        """Deterministic digest of the holdout report payload."""

        return stable_digest(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "training_digest": self.training_digest,
            "selection_rule": TRAINING_SELECTION_RULE,
            "prediction_rule": PREDICTION_RULE,
            "baseline_rule": BASELINE_RULE,
            "analytes": [analyte.to_dict() for analyte in self.analytes],
            "disabled_claims": list(DISABLED_CLAIMS),
        }

    def to_json(self, *, indent: int = 2) -> str:
        payload = self.to_dict()
        payload["holdout_digest"] = self.digest
        return json.dumps(
            payload, ensure_ascii=False, sort_keys=True, indent=indent, allow_nan=False
        )


# ---------------------------------------------------------------------------
# Training: fixed candidates admitted from training observations only


def _normalize_series(
    series: Sequence[ObservationSeries], path: str, *, stage: str
) -> tuple[ObservationSeries, ...]:
    if isinstance(series, (str, bytes, Mapping)) or not isinstance(series, Iterable):
        _fail("E-SCHEMA-001", path, "an ordered sequence of ObservationSeries", _brief(series), stage=stage)
    items = tuple(series)
    if not items:
        _fail("E-OBS-001", path, "at least one observation series", items, stage=stage)
    for index, item in enumerate(items):
        if not isinstance(item, ObservationSeries):
            _fail(
                "E-SCHEMA-001",
                f"{path}/{index}",
                "an ObservationSeries",
                type(item).__name__,
                stage=stage,
            )
    identifiers = tuple(item.analyte_id for item in items)
    if len(set(identifiers)) != len(identifiers):
        _fail("E-REF-001", path, "unique analyte ids", identifiers, stage=stage)
    return tuple(sorted(items, key=lambda item: item.analyte_id))


def _fit_candidate(
    series: ObservationSeries,
    shape: TrajectoryShape,
    config: RetrospectiveConfig,
) -> CandidateFit:
    anchor_time = series.times_h[0]
    amplitude = series.values[0]
    log_amplitude = math.log(amplitude)
    predictions: list[float] = []
    errors: list[float] = []
    for time_h, observed in zip(series.times_h, series.values):
        log_predicted = log_amplitude + shape.log_slope_per_h * (time_h - anchor_time)
        predictions.append(_positive_prediction(log_predicted, "/predicted_values"))
        errors.append(abs(log_predicted - math.log(observed)))
    maximum = max(errors)
    feasible = maximum <= config.training_abs_log_tolerance + TRAINING_THRESHOLD_SLACK
    return CandidateFit(
        shape_name=shape.name,
        log_slope_per_h=shape.log_slope_per_h,
        amplitude=amplitude,
        predicted_values=tuple(predictions),
        abs_log_errors=tuple(errors),
        max_abs_log_error=maximum,
        feasible=feasible,
    )


def _train_analyte(series: ObservationSeries, config: RetrospectiveConfig) -> AnalyteTraining:
    candidates = tuple(_fit_candidate(series, shape, config) for shape in config.candidate_shapes)
    feasible = tuple(candidate.shape_name for candidate in candidates if candidate.feasible)
    outcome = (
        TrainingOutcome.NO_CANDIDATE
        if not feasible
        else TrainingOutcome.UNIQUE
        if len(feasible) == 1
        else TrainingOutcome.AMBIGUOUS
    )
    return AnalyteTraining(
        analyte_id=series.analyte_id,
        anchor_time_h=series.times_h[0],
        anchor_value=series.values[0],
        times_h=series.times_h,
        observed_values=series.values,
        last_training_time_h=series.times_h[-1],
        last_training_value=series.values[-1],
        candidates=candidates,
        feasible_shapes=feasible,
        outcome=outcome,
    )


def train_candidates(
    training: Sequence[ObservationSeries],
    *,
    config: RetrospectiveConfig | None = None,
) -> TrainingReport:
    """Admit fixed candidates using training observations only and no holdout.

    Every analyte's nuisance amplitude is anchored exactly at its first
    training observation.  A candidate is feasible iff its maximal absolute
    log error over that analyte's training points is at most the configured
    threshold (default ``log(2)``).  All feasible alternatives are retained;
    the returned :class:`TrainingReport` explicitly distinguishes ``UNIQUE``,
    ``AMBIGUOUS`` and ``NO_CANDIDATE``.

    This function has no holdout parameter by design: holdout data cannot
    influence candidate admission.
    """

    resolved = DEFAULT_CONFIG if config is None else config
    if not isinstance(resolved, RetrospectiveConfig):
        _fail("E-SCHEMA-001", "/config", "a RetrospectiveConfig", type(resolved).__name__)
    normalized = _normalize_series(training, "/training", stage="fit")
    return TrainingReport(
        schema=RETROSPECTIVE_SCHEMA,
        config=resolved,
        analytes=tuple(_train_analyte(series, resolved) for series in normalized),
    )


# ---------------------------------------------------------------------------
# Scoring: separate, pure holdout evaluation of the retained alternatives


def _score_point(
    training: AnalyteTraining,
    time_h: float,
    observed: float,
) -> HoldoutPointScore:
    retained = tuple(candidate for candidate in training.candidates if candidate.feasible)
    log_observed = math.log(observed)
    predictions: list[HoldoutCandidatePrediction] = []
    for candidate in retained:
        log_predicted = math.log(candidate.amplitude) + candidate.log_slope_per_h * (
            time_h - training.anchor_time_h
        )
        predicted = _positive_prediction(log_predicted, "/predictions")
        predictions.append(
            HoldoutCandidatePrediction(
                shape_name=candidate.shape_name,
                log_slope_per_h=candidate.log_slope_per_h,
                predicted_value=predicted,
                abs_log_error=abs(log_predicted - log_observed),
            )
        )
    if predictions:
        median_prediction = _median(tuple(item.predicted_value for item in predictions))
        median_error = abs(math.log(median_prediction) - log_observed)
    else:
        median_prediction = None
        median_error = None
    baseline_prediction = training.last_training_value
    baseline_error = abs(math.log(baseline_prediction) - log_observed)
    return HoldoutPointScore(
        analyte_id=training.analyte_id,
        time_h=time_h,
        observed_value=observed,
        predictions=tuple(predictions),
        median_prediction=median_prediction,
        median_prediction_abs_log_error=median_error,
        baseline_prediction=baseline_prediction,
        baseline_abs_log_error=baseline_error,
    )


def _score_analyte(training: AnalyteTraining, series: ObservationSeries) -> HoldoutAnalyteScore:
    points = tuple(
        _score_point(training, time_h, observed)
        for time_h, observed in zip(series.times_h, series.values)
    )
    retained = training.feasible_shapes
    error_medians: dict[str, float] = {}
    for shape_name in retained:
        error_medians[shape_name] = _median(tuple(
            next(
                prediction.abs_log_error
                for prediction in point.predictions
                if prediction.shape_name == shape_name
            )
            for point in points
        ))
    median_prediction_error = (
        _median(tuple(point.median_prediction_abs_log_error for point in points))
        if retained
        else None
    )
    return HoldoutAnalyteScore(
        analyte_id=training.analyte_id,
        training_outcome=training.outcome,
        feasible_shapes=retained,
        points=points,
        observed_median=_median(tuple(point.observed_value for point in points)),
        median_prediction_abs_log_error=median_prediction_error,
        baseline_abs_log_error=_median(tuple(point.baseline_abs_log_error for point in points)),
        candidate_abs_log_error_medians=error_medians,
    )


def score_holdout(
    training: TrainingReport,
    holdout: Sequence[ObservationSeries],
) -> HoldoutReport:
    """Score one completed training report on strictly later holdout observations.

    The function is pure with respect to ``training``: it reads the training
    outcome and the retained alternatives, never changes them, and never uses
    the holdout to admit or reject a candidate.  Each scored point reports the
    observation, every retained candidate prediction and absolute log error,
    the elementwise median prediction across retained alternatives together
    with its error, and a persistence baseline taken from the analyte's last
    training value.
    """

    if not isinstance(training, TrainingReport):
        _fail(
            "E-SCHEMA-001",
            "/training",
            "a completed TrainingReport",
            type(training).__name__,
            stage="run",
        )
    normalized = _normalize_series(holdout, "/holdout", stage="run")
    by_analyte = {analyte.analyte_id: analyte for analyte in training.analytes}
    for series in normalized:
        record = by_analyte.get(series.analyte_id)
        if record is None:
            _fail(
                "E-REF-001",
                "/holdout/" + series.analyte_id,
                "an analyte present in the training report",
                series.analyte_id,
                stage="run",
            )
        if series.times_h[0] <= record.last_training_time_h:
            _fail(
                "E-TIME-002",
                "/holdout/" + series.analyte_id + "/times_h",
                f"holdout times strictly after the last training time "
                f"{record.last_training_time_h!r}",
                series.times_h,
                stage="run",
                remedy="Retrospective scoring requires later physical times; never re-use training times.",
            )
    return HoldoutReport(
        schema=RETROSPECTIVE_SCHEMA,
        training_digest=training.digest,
        analytes=tuple(
            _score_analyte(by_analyte[series.analyte_id], series) for series in normalized
        ),
    )


__all__ = [
    "AnalyteTraining",
    "BASELINE_RULE",
    "CANDIDATE_RESPONSE_PERIOD_H",
    "CandidateFit",
    "DEFAULT_CANDIDATE_SHAPES",
    "DEFAULT_CONFIG",
    "DEFAULT_TRAINING_ABS_LOG_TOLERANCE",
    "DISABLED_CLAIMS",
    "HoldoutAnalyteScore",
    "HoldoutCandidatePrediction",
    "HoldoutPointScore",
    "HoldoutReport",
    "ObservationSeries",
    "PREDICTION_RULE",
    "RETROSPECTIVE_SCHEMA",
    "RetrospectiveConfig",
    "TRAINING_SELECTION_RULE",
    "TRAINING_THRESHOLD_SLACK",
    "TrainingOutcome",
    "TrainingReport",
    "TrajectoryShape",
    "score_holdout",
    "train_candidates",
]
