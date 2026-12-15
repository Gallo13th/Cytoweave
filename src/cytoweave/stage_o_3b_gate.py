"""Stage O-3b-4 pre-registered G2b gate (two-arm amplitude revision).

Design authority: ``docs/design/stage-o-3b-amplitude-revision.md`` §3 (the
pre-registered G2b metrics and thresholds, the fit-drug x exact-micro-molar
arithmetic-mean baseline B0, the cell-block paired bootstrap with 2000 fixed-seed
replicates and unrounded comparison) and §4 (the O-3b-4 work package: gold
metric vectors, wrong-hash / support-mismatch / boundary-equality / true-vs-fake
identity tests, a one-shot ``--fixture`` unlock and the independent custodian's
``--root/--lock/--out`` local unlock).

What the gate is
----------------
The gate is evaluated **once** on the single sealed revision holdout and over
one frozen pre-registered rule.  Both arms are scored on exactly the same
observations and weights (the contract's frozen mask); the only difference
between them is the drug-level effective maximum inhibition ``e_j`` (arm A
historically fixes it at ``1``; arm B fixes it at the independent anchor value).

The three pre-registered metrics (log2 fold change, all unrounded) are:

``R``
    weighted root-mean-square error.
``D``
    ``abs(predicted Q90-Q10 width / observed Q90-Q10 width - 1)`` with the
    left-continuous weighted CDF (first value whose cumulative weight reaches
    the quantile).
``T``
    weighted MAE over the observations at or below the observed weighted Q10
    (ties included), i.e. the strong-inhibition lower tail.

The baseline **B0** is the fit-drug x exact-micro-molar arithmetic mean of the
training observations; carrier-zero and global log-dose-bin baselines are
diagnostics only and are never substituted.  Arm B must beat B0 by the
pre-registered margin on all of R/D/T (``R <= -0.02``, ``D <= -0.05``,
``T <= -0.05``, all AND) and must beat arm A on ``R`` by at least ``0.02``
without worsening ``D`` or ``T``.  The bootstrap resamples whole cell-line
blocks with replacement (paired across arms), recomputes the weights, the
quantile thresholds and every metric inside each replicate, and reports
percentile intervals; it never changes the pre-registered point-estimate
decision.

One-shot unlock and no post-hoc
-------------------------------
The in-memory ledger tracks synthetic replay and report provenance only.
Real scoring requires a redacted fit dataset and a durable custody reservation
keyed by study and sealed cells before the response vector is read.


Boundaries
----------
No network module is imported, no response value outside the passed observation
table is read, and the gate performs no fit (it only scores predictions).  All
arithmetic is unrounded.

Fixed public API: :data:`MODULE_ID`, :data:`GATE_SCHEMA`,
:data:`OBSERVATION_SCHEMA`, :data:`PREDICTION_SCHEMA`, :data:`BOOTSTRAP_SCHEMA`,
:data:`CREATED_AT`, :data:`GATE_ID`, :data:`ARM_KEYS`, :data:`BASELINE_ARM`,
:data:`STATUS_PASS`, :data:`STATUS_FAIL`, :data:`STATUS_NOT_TESTABLE`,
:data:`GATE_STATUSES`, :data:`REASON_CODES`, :data:`G2bConfig`,
:data:`DEFAULT_CONFIG`, :class:`G2bObservations`, :func:`build_observations`,
:class:`G2bPredictions`, :func:`build_predictions`, :func:`weighted_quantile`,
:func:`weighted_rmse`, :func:`weighted_mae`, :func:`distribution_width`,
:func:`width_distance`, :func:`lower_tail_weighted_mae`,
:func:`metric_bundle`, :func:`b0_drug_dose_means`,
:func:`b0_predictions`, :class:`MetricValues`, :class:`CriterionEvaluation`,
:class:`BootstrapSummary`, :class:`G2bReport`, :class:`UnsealLedger`,
:func:`evaluate_g2b` and :func:`evaluate_gate_from_fit`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
import hashlib
import math
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np

from . import stage_o_3b_contract as contract_module
from . import stage_o_3b_fit as fit_module
from .stage_o_3b_custody import Custody, REAL_ROOT
from . import stage_o_dose as dose_module
from .errors import ContractError, contract_fail
from .specs import stable_digest


# ---------------------------------------------------------------------------
# Schema identity and declared vocabulary

MODULE_ID = "cytoweave.stage_o_3b_gate"
GATE_SCHEMA = "cytoweave.stage_o.3b_g2b_report/v1"
OBSERVATION_SCHEMA = "cytoweave.stage_o.3b_gate_observations/v1"
PREDICTION_SCHEMA = "cytoweave.stage_o.3b_gate_predictions/v1"
BOOTSTRAP_SCHEMA = "cytoweave.stage_o.3b_g2b_bootstrap/v1"
CONFIG_SCHEMA = "cytoweave.stage_o.3b_gate_config/v1"
CREATED_AT = "2026-12-12"

GATE_ID = "G2b"
BASELINE_ARM = "b0"
ARM_KEYS: tuple[str, ...] = ("b0", "a", "b")
REQUIRED_PREDICTION_ARMS: tuple[str, ...] = ("b0", "a")
STATUS_PASS = "PASS"
STATUS_FAIL = "FAIL"
STATUS_NOT_TESTABLE = "NOT_TESTABLE"
GATE_STATUSES: tuple[str, ...] = (STATUS_PASS, STATUS_FAIL, STATUS_NOT_TESTABLE)

METRIC_IDS: tuple[str, ...] = ("R", "D", "T")

REASON_CODES: tuple[str, ...] = (
    "admission_not_testable",
    "arm_a_not_testable",
    "arm_b_not_testable_without_anchor",
    "arm_b_not_testable",
    "fit_contract_mismatch",
    "insufficient_holdout_observations",
    "missing_training_exact_key",
    "one_shot_already_unsealed",
    "prediction_support_mismatch",
    "zero_width_observed",
)


_FAIL = partial(contract_fail, stage="schema", object_ref=("stage_o_3b_gate",))


def _fail(code: str, path: str, expected: Any, actual: Any, *, remedy: str = "") -> None:
    pointer = path if path.startswith("/") else f"/{path}"
    _FAIL(code, pointer, expected, actual, remedy=remedy)


def _number(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail("E-SCHEMA-001", path, "a finite number", type(value).__name__)
    number = float(value)
    if not math.isfinite(number):
        _fail("E-NUM-001", path, "a finite number", value)
    return number


def _positive(value: Any, path: str) -> float:
    number = _number(value, path)
    if number <= 0.0:
        _fail("E-NUM-001", path, "a positive number", number)
    return number


def _integer(value: Any, path: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _fail("E-SCHEMA-001", path, "an integer", type(value).__name__)
    if value < minimum:
        _fail("E-NUM-001", path, f"an integer >= {minimum}", value)
    return value


def _fraction(value: Any, path: str) -> float:
    number = _number(value, path)
    if not 0.0 <= number <= 1.0:
        _fail("E-NUM-001", path, "a value in [0, 1]", number)
    return number


def _boolean(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        _fail("E-SCHEMA-001", path, "a boolean", type(value).__name__)
    return value


def _sequence_of_text(values: Any, path: str) -> tuple[str, ...]:
    if not isinstance(values, tuple):
        _fail("E-SCHEMA-001", path, "a tuple of strings", type(values).__name__)
    for value in values:
        if not isinstance(value, str) or not value:
            _fail("E-SCHEMA-001", path, "a tuple of non-empty strings", value)
    if tuple(sorted(set(values))) != values:
        _fail("E-SCHEMA-001", path, "sorted unique strings", values)
    return values


def _array_digest(array: np.ndarray) -> str:
    frozen = np.ascontiguousarray(array, dtype=np.float64)
    digest = hashlib.sha256()
    digest.update(str(frozen.shape).encode("ascii"))
    digest.update(b"|")
    digest.update(frozen.tobytes())
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Configuration


@dataclass(frozen=True)
class G2bConfig:
    """Pre-registered gate configuration (bootstrap size and granularity)."""

    lower_tail_quantile: float = 0.10
    width_low_quantile: float = 0.10
    width_high_quantile: float = 0.90
    bootstrap_replicates: int = 2000
    bootstrap_seed: int = contract_module.DEFAULT_SEED
    bootstrap_interval: float = 0.95
    require_ledger: bool = True
    minimum_holdout_observations: int = 1
    minimum_holdout_cells: int = 1

    def __post_init__(self) -> None:
        low = _fraction(self.lower_tail_quantile, "config/lower_tail_quantile")
        width_low = _fraction(self.width_low_quantile, "config/width_low_quantile")
        width_high = _fraction(self.width_high_quantile, "config/width_high_quantile")
        if not 0.0 < low < 1.0:
            _fail("E-NUM-001", "config/lower_tail_quantile",
                  "a value in (0, 1)", low)
        if not 0.0 < width_low < width_high < 1.0:
            _fail("E-NUM-001", "config/width_quantiles",
                  "0 < low < high < 1", (width_low, width_high))
        object.__setattr__(self, "lower_tail_quantile", low)
        object.__setattr__(self, "width_low_quantile", width_low)
        object.__setattr__(self, "width_high_quantile", width_high)
        _integer(self.bootstrap_replicates, "config/bootstrap_replicates", minimum=1)
        _integer(self.bootstrap_seed, "config/bootstrap_seed")
        interval = _fraction(self.bootstrap_interval, "config/bootstrap_interval")
        if not 0.5 < interval < 1.0:
            _fail("E-NUM-001", "config/bootstrap_interval",
                  "a value in (0.5, 1)", interval)
        object.__setattr__(self, "bootstrap_interval", interval)
        _boolean(self.require_ledger, "config/require_ledger")
        _integer(self.minimum_holdout_observations,
                 "config/minimum_holdout_observations")
        _integer(self.minimum_holdout_cells, "config/minimum_holdout_cells")

    def to_dict(self) -> dict[str, Any]:
        return {
            "lower_tail_quantile": self.lower_tail_quantile,
            "width_low_quantile": self.width_low_quantile,
            "width_high_quantile": self.width_high_quantile,
            "bootstrap_replicates": self.bootstrap_replicates,
            "bootstrap_seed": self.bootstrap_seed,
            "bootstrap_interval": self.bootstrap_interval,
            "require_ledger": self.require_ledger,
            "minimum_holdout_observations": self.minimum_holdout_observations,
            "minimum_holdout_cells": self.minimum_holdout_cells,
        }

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())


DEFAULT_CONFIG = G2bConfig()


# ---------------------------------------------------------------------------
# Observations and predictions


@dataclass(frozen=True, eq=False)
class G2bObservations:
    """The single sealed holdout observation support and its frozen weights."""

    schema: str
    cell_ids: tuple[str, ...]
    compound_ids: tuple[str, ...]
    drug_classes: tuple[str, ...]
    doses_uM: np.ndarray
    observed: np.ndarray
    weights: np.ndarray
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != OBSERVATION_SCHEMA:
            _fail("E-SCHEMA-001", "observations/schema", OBSERVATION_SCHEMA, self.schema)
        size = len(self.cell_ids)
        if size == 0:
            _fail("E-NUM-001", "observations/cells",
                  "a non-empty observation support", size)
        if len(self.compound_ids) != size or len(self.drug_classes) != size:
            _fail("E-SCHEMA-001", "observations/keys",
                  "equal-length key columns", None)
        for cell_id in self.cell_ids:
            if not isinstance(cell_id, str) or not cell_id:
                _fail("E-SCHEMA-001", "observations/cell_ids",
                      "non-empty cell ids", cell_id)
        for compound_id in self.compound_ids:
            if not isinstance(compound_id, str) or not compound_id:
                _fail("E-SCHEMA-001", "observations/compound_ids",
                      "non-empty compound ids", compound_id)
        for drug_class in self.drug_classes:
            if drug_class not in contract_module.ADMITTED_DRUG_CLASSES:
                _fail("E-SCHEMA-001", "observations/drug_classes",
                      list(contract_module.ADMITTED_DRUG_CLASSES), drug_class)
        observed = np.asarray(self.observed, dtype=np.float64)
        weights = np.asarray(self.weights, dtype=np.float64)
        doses = np.asarray(self.doses_uM, dtype=np.float64)
        for array, label in (
            (observed, "observed"), (weights, "weights"), (doses, "doses_uM")
        ):
            if array.shape != (size,):
                _fail("E-SCHEMA-001", f"observations/{label}/shape", (size,),
                      array.shape)
            if not np.all(np.isfinite(array)):
                _fail("E-NUM-001", f"observations/{label}", "finite values", None)
        if np.any(doses <= 0.0):
            _fail("E-NUM-001", "observations/doses_uM", "positive doses", None)
        if np.any(weights <= 0.0):
            _fail("E-NUM-001", "observations/weights", "positive weights", None)
        for array, label in (
            (observed, "observed"), (weights, "weights"), (doses, "doses_uM")
        ):
            frozen = np.ascontiguousarray(array, dtype=np.float64)
            frozen.flags.writeable = False
            object.__setattr__(self, label, frozen)
        object.__setattr__(
            self, "digest_value",
            stable_digest(
                {
                    "schema": self.schema,
                    "cell_ids": list(self.cell_ids),
                    "compound_ids": list(self.compound_ids),
                    "drug_classes": list(self.drug_classes),
                    "doses": _array_digest(doses),
                    "observed": _array_digest(observed),
                    "weights": _array_digest(weights),
                }
            ),
        )

    @property
    def digest(self) -> str:
        return self.digest_value

    def __len__(self) -> int:
        return len(self.cell_ids)

    @property
    def n_cells(self) -> int:
        return len(set(self.cell_ids))

    @property
    def n_compounds(self) -> int:
        return len(set(self.compound_ids))

    def subset(self, indices: np.ndarray) -> "G2bObservations":
        return G2bObservations(
            schema=self.schema,
            cell_ids=tuple(self.cell_ids[int(index)] for index in indices),
            compound_ids=tuple(self.compound_ids[int(index)] for index in indices),
            drug_classes=tuple(self.drug_classes[int(index)] for index in indices),
            doses_uM=self.doses_uM[indices],
            observed=self.observed[indices],
            weights=self.weights[indices],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "observations": len(self),
            "cells": self.n_cells,
            "compounds": self.n_compounds,
            "weight_sum": float(self.weights.sum()),
            "observed_min": float(self.observed.min()) if len(self) else None,
            "observed_max": float(self.observed.max()) if len(self) else None,
            "digest": self.digest,
        }


def build_observations(table: dose_module.ObservationTable) -> G2bObservations:
    """Freeze the gate observation support from an observation table."""

    if not isinstance(table, dose_module.ObservationTable):
        _fail("E-SCHEMA-001", "observations/table", "an ObservationTable", None)
    return G2bObservations(
        schema=OBSERVATION_SCHEMA,
        cell_ids=tuple(table.cell_ids),
        compound_ids=tuple(table.compound_ids),
        drug_classes=tuple(table.drug_classes),
        doses_uM=np.asarray(table.doses_uM, dtype=np.float64),
        observed=np.asarray(table.responses, dtype=np.float64),
        weights=np.asarray(table.weights, dtype=np.float64),
    )


@dataclass(frozen=True, eq=False)
class G2bPredictions:
    """The predicted log2 fold change of every arm on the same support."""

    schema: str
    arms: Mapping[str, np.ndarray]
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != PREDICTION_SCHEMA:
            _fail("E-SCHEMA-001", "predictions/schema", PREDICTION_SCHEMA, self.schema)
        if not isinstance(self.arms, Mapping) or not self.arms:
            _fail("E-SCHEMA-001", "predictions/arms", "a non-empty arm mapping", None)
        unknown = set(self.arms) - set(ARM_KEYS)
        if unknown:
            _fail("E-SCHEMA-001", "predictions/arms", list(ARM_KEYS), sorted(unknown))
        if not set(REQUIRED_PREDICTION_ARMS) <= set(self.arms):
            _fail("E-SCHEMA-001", "predictions/arms",
                  list(REQUIRED_PREDICTION_ARMS), sorted(self.arms))
        frozen: dict[str, np.ndarray] = {}
        size = None
        for arm in sorted(self.arms):
            array = np.asarray(self.arms[arm], dtype=np.float64)
            if array.ndim != 1 or array.size == 0:
                _fail("E-SCHEMA-001", f"predictions/{arm}",
                      "a non-empty 1-D array", array.shape)
            if not np.all(np.isfinite(array)):
                _fail("E-NUM-001", f"predictions/{arm}", "finite predictions", None)
            if size is None:
                size = array.size
            elif array.size != size:
                _fail("E-SCHEMA-001", "predictions/support",
                      "one prediction per observation", (size, array.size))
            contiguity = np.ascontiguousarray(array, dtype=np.float64)
            contiguity.flags.writeable = False
            frozen[arm] = contiguity
        object.__setattr__(self, "arms", MappingProxyType(frozen))
        object.__setattr__(
            self, "digest_value",
            stable_digest(
                {
                    "schema": self.schema,
                    "arms": {
                        arm: _array_digest(array) for arm, array in frozen.items()
                    },
                }
            ),
        )

    @property
    def digest(self) -> str:
        return self.digest_value

    @property
    def size(self) -> int:
        return int(next(iter(self.arms.values())).size)

    def arm(self, key: str) -> np.ndarray:
        if key not in self.arms:
            _fail("E-REF-001", "predictions/arm", sorted(self.arms), key)
        return self.arms[key]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "arms": sorted(self.arms),
            "observations": self.size,
            "digest": self.digest,
        }


def build_predictions(arms: Mapping[str, Any]) -> G2bPredictions:
    """Freeze a prediction set (``{"b0": array, "a": array, "b": array}``)."""

    return G2bPredictions(schema=PREDICTION_SCHEMA, arms=dict(arms))


# ---------------------------------------------------------------------------
# Pure pre-registered metric definitions


def _validated_arrays(values: Any, weights: Any) -> tuple[np.ndarray, np.ndarray]:
    value_array = np.asarray(values, dtype=np.float64)
    weight_array = np.asarray(weights, dtype=np.float64)
    if value_array.ndim != 1 or value_array.size == 0:
        _fail("E-SCHEMA-001", "metric/values", "a non-empty 1-D array", None)
    if value_array.shape != weight_array.shape:
        _fail("E-SCHEMA-001", "metric/weights", "matching shapes",
              (value_array.shape, weight_array.shape))
    if not np.all(np.isfinite(value_array)) or not np.all(np.isfinite(weight_array)):
        _fail("E-NUM-001", "metric/arrays", "finite values and weights", None)
    if np.any(weight_array <= 0.0):
        _fail("E-NUM-001", "metric/weights", "positive weights", None)
    return value_array, weight_array


def weighted_quantile(values: Any, weights: Any, quantile: float) -> float:
    """Return the left-continuous weighted quantile.

    Values are sorted and the cumulative weight is normalised by the total
    weight; the quantile is the first value whose cumulative weight reaches or
    exceeds ``quantile``.  Ties are kept at their observed value.
    """

    value_array, weight_array = _validated_arrays(values, weights)
    level = _fraction(quantile, "quantile/level")
    if level <= 0.0:
        return float(np.min(value_array))
    order = np.argsort(value_array, kind="stable")
    ordered_values = value_array[order]
    cumulative = np.cumsum(weight_array[order]) / float(weight_array.sum())
    index = int(np.searchsorted(cumulative, level, side="left"))
    if index >= ordered_values.size:  # pragma: no cover - floating-point guard
        index = ordered_values.size - 1
    return float(ordered_values[index])


def weighted_rmse(values: Any, predictions: Any, weights: Any) -> float:
    """Return ``sqrt(sum w r^2 / sum w)``."""

    predicted, weight_array = _validated_arrays(predictions, weights)
    observed = np.asarray(values, dtype=np.float64)
    if observed.shape != predicted.shape:
        _fail("E-SCHEMA-001", "rmse/shape", "matching shapes",
              (observed.shape, predicted.shape))
    residuals = observed - predicted
    return float(math.sqrt(float(np.sum(weight_array * residuals**2))
                            / float(weight_array.sum())))


def weighted_mae(values: Any, predictions: Any, weights: Any) -> float:
    """Return ``sum w |r| / sum w``."""

    predicted, weight_array = _validated_arrays(predictions, weights)
    observed = np.asarray(values, dtype=np.float64)
    if observed.shape != predicted.shape:
        _fail("E-SCHEMA-001", "mae/shape", "matching shapes",
              (observed.shape, predicted.shape))
    residuals = np.abs(observed - predicted)
    return float(np.sum(weight_array * residuals) / float(weight_array.sum()))


def distribution_width(
    values: Any,
    weights: Any,
    *,
    low: float = 0.10,
    high: float = 0.90,
) -> float:
    """Return the weighted ``Q_high - Q_low`` width."""

    lower = weighted_quantile(values, weights, low)
    upper = weighted_quantile(values, weights, high)
    return float(upper - lower)


def width_distance(
    observed: Any,
    predicted: Any,
    weights: Any,
    *,
    low: float = 0.10,
    high: float = 0.90,
) -> float:
    """Return ``abs(predicted width / observed width - 1)``.

    A zero observed width is refused (``E-EVIDENCE-001``): the dispersion
    criterion is not testable on a degenerate support, never silently infinite.
    """

    observed_values, weight_array = _validated_arrays(observed, weights)
    predicted_values = np.asarray(predicted, dtype=np.float64)
    if predicted_values.shape != observed_values.shape:
        _fail("E-SCHEMA-001", "width/shape", "matching shapes",
              (observed_values.shape, predicted_values.shape))
    observed_width = distribution_width(observed_values, weight_array, low=low,
                                        high=high)
    if observed_width <= 0.0:
        _fail("E-EVIDENCE-001", "width/observed",
              "a positive observed Q90-Q10 width", observed_width,
              remedy="NOT_TESTABLE: the dispersion criterion has no support.")
    predicted_width = distribution_width(predicted_values, weight_array, low=low,
                                         high=high)
    return float(abs(predicted_width / observed_width - 1.0))


def lower_tail_weighted_mae(
    observed: Any,
    predicted: Any,
    weights: Any,
    *,
    quantile: float = 0.10,
) -> float:
    """Return the weighted MAE over observations at or below the observed Q."""

    observed_values, weight_array = _validated_arrays(observed, weights)
    predicted_values = np.asarray(predicted, dtype=np.float64)
    if predicted_values.shape != observed_values.shape:
        _fail("E-SCHEMA-001", "tail/shape", "matching shapes",
              (observed_values.shape, predicted_values.shape))
    threshold = weighted_quantile(observed_values, weight_array, quantile)
    mask = observed_values <= threshold
    if not np.any(mask):  # pragma: no cover - the quantile itself guarantees a hit
        _fail("E-EVIDENCE-001", "tail/mask", "at least one lower-tail observation",
              threshold)
    residuals = np.abs(observed_values[mask] - predicted_values[mask])
    return float(np.sum(weight_array[mask] * residuals)
                 / float(np.sum(weight_array[mask])))


@dataclass(frozen=True)
class MetricValues:
    """The three pre-registered metrics of one arm on one support."""

    R: float
    D: float
    T: float
    observed_width: float
    predicted_width: float
    lower_tail_quantile: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "R": self.R,
            "D": self.D,
            "T": self.T,
            "observed_width": self.observed_width,
            "predicted_width": self.predicted_width,
            "lower_tail_quantile": self.lower_tail_quantile,
        }

    def value(self, metric_id: str) -> float:
        if metric_id not in METRIC_IDS:
            _fail("E-SCHEMA-001", "metric/id", list(METRIC_IDS), metric_id)
        return float(getattr(self, metric_id))


def metric_bundle(
    observations: G2bObservations,
    predicted: np.ndarray,
    *,
    config: G2bConfig = DEFAULT_CONFIG,
) -> MetricValues:
    """Compute the three pre-registered metrics for one arm."""

    if not isinstance(observations, G2bObservations):
        _fail("E-SCHEMA-001", "metrics/observations", "G2bObservations", None)
    predictions = np.asarray(predicted, dtype=np.float64)
    if predictions.shape != observations.observed.shape:
        _fail("E-SCHEMA-001", "metrics/support",
              "one prediction per observation",
              (observations.observed.shape, predictions.shape))
    observed_width = distribution_width(
        observations.observed, observations.weights,
        low=config.width_low_quantile, high=config.width_high_quantile,
    )
    predicted_width = distribution_width(
        predictions, observations.weights,
        low=config.width_low_quantile, high=config.width_high_quantile,
    )
    if observed_width <= 0.0:
        _fail("E-EVIDENCE-001", "metrics/observed_width",
              "a positive observed width", observed_width)
    return MetricValues(
        R=weighted_rmse(observations.observed, predictions, observations.weights),
        D=float(abs(predicted_width / observed_width - 1.0)),
        T=lower_tail_weighted_mae(
            observations.observed, predictions, observations.weights,
            quantile=config.lower_tail_quantile,
        ),
        observed_width=float(observed_width),
        predicted_width=float(predicted_width),
        lower_tail_quantile=config.lower_tail_quantile,
    )


# ---------------------------------------------------------------------------
# The pre-registered B0 baseline (fit drug x exact micro-molar arithmetic mean)


def b0_drug_dose_means(
    train: dose_module.ObservationTable,
) -> Mapping[tuple[str, float], float]:
    """Return the arithmetic mean of the training observations per exact key."""

    if not isinstance(train, dose_module.ObservationTable):
        _fail("E-SCHEMA-001", "b0/train", "an ObservationTable", None)
    accumulators: dict[tuple[str, float], list[float]] = {}
    for compound_id, dose, value in zip(
        train.compound_ids, train.doses_uM, train.responses
    ):
        key = (compound_id, float(dose))
        accumulators.setdefault(key, []).append(float(value))
    return MappingProxyType(
        {
            key: float(np.mean(values))
            for key, values in sorted(accumulators.items())
        }
    )


def b0_predictions(
    observations: G2bObservations,
    means: Mapping[tuple[str, float], float],
) -> np.ndarray:
    """Predict B0 for a gate support; a missing training exact key is refused."""

    if not isinstance(observations, G2bObservations):
        _fail("E-SCHEMA-001", "b0/observations", "G2bObservations", None)
    predictions = np.empty(len(observations), dtype=np.float64)
    missing: list[tuple[str, float]] = []
    for position, (compound_id, dose) in enumerate(
        zip(observations.compound_ids, observations.doses_uM)
    ):
        key = (compound_id, float(dose))
        value = means.get(key)
        if value is None:
            missing.append(key)
            continue
        predictions[position] = float(value)
    if missing:
        _fail(
            "E-EVIDENCE-001",
            "b0/missing_key",
            "a training observation at every holdout (drug, exact uM) key",
            sorted(set(missing))[:8],
            remedy="NOT_TESTABLE: the pre-registered B0 baseline cannot be scored.",
        )
    return predictions


# ---------------------------------------------------------------------------
# Criterion evaluation, bootstrap and the frozen report


@dataclass(frozen=True)
class CriterionEvaluation:
    """One pre-registered criterion against B0 and against arm A."""

    metric_id: str
    definition: str
    margin_vs_b0: float
    margin_vs_a: float
    a: float
    b: float
    b0: float
    improvement_vs_b0: float
    improvement_vs_a: float
    pass_vs_b0: bool
    pass_vs_a: bool
    pass_all: bool

    def __post_init__(self) -> None:
        if self.metric_id not in METRIC_IDS:
            _fail("E-SCHEMA-001", "criterion/metric_id", list(METRIC_IDS),
                  self.metric_id)
        for name in ("a", "b", "b0", "improvement_vs_b0", "improvement_vs_a"):
            _number(getattr(self, name), f"criterion/{name}")
        for name in ("margin_vs_b0", "margin_vs_a"):
            value = _number(getattr(self, name), f"criterion/{name}")
            if value < 0.0:
                _fail("E-NUM-001", f"criterion/{name}", "a non-negative margin", value)
        for name in ("pass_vs_b0", "pass_vs_a", "pass_all"):
            _boolean(getattr(self, name), f"criterion/{name}")
        if self.pass_all != (self.pass_vs_b0 and self.pass_vs_a):
            _fail("E-CLAIM-001", "criterion/pass_all",
                  "pass_vs_b0 and pass_vs_a", self.pass_all)

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_id": self.metric_id,
            "definition": self.definition,
            "margin_vs_b0": self.margin_vs_b0,
            "margin_vs_a": self.margin_vs_a,
            "a": self.a,
            "b": self.b,
            "b0": self.b0,
            "improvement_vs_b0": self.improvement_vs_b0,
            "improvement_vs_a": self.improvement_vs_a,
            "pass_vs_b0": self.pass_vs_b0,
            "pass_vs_a": self.pass_vs_a,
            "pass_all": self.pass_all,
        }


def _criterion_from_rule(
    criterion: contract_module.GateCriterion,
    values: Mapping[str, MetricValues],
) -> CriterionEvaluation:
    if criterion.direction != "lower_is_better":
        _fail("E-SCHEMA-001", "criterion/direction", "lower_is_better",
              criterion.direction)
    metric_id = criterion.metric_id
    a = values["a"].value(metric_id)
    b = values["b"].value(metric_id)
    b0 = values["b0"].value(metric_id)
    improvement_vs_b0 = b0 - b
    improvement_vs_a = a - b
    pass_vs_b0 = bool(improvement_vs_b0 >= criterion.min_improvement_vs_b0)
    pass_vs_a = bool(improvement_vs_a >= criterion.min_improvement_vs_a)
    return CriterionEvaluation(
        metric_id=metric_id,
        definition=criterion.definition,
        margin_vs_b0=float(criterion.min_improvement_vs_b0),
        margin_vs_a=float(criterion.min_improvement_vs_a),
        a=a,
        b=b,
        b0=b0,
        improvement_vs_b0=float(improvement_vs_b0),
        improvement_vs_a=float(improvement_vs_a),
        pass_vs_b0=pass_vs_b0,
        pass_vs_a=pass_vs_a,
        pass_all=bool(pass_vs_b0 and pass_vs_a),
    )


@dataclass(frozen=True)
class BootstrapSummary:
    """Cell-block paired bootstrap intervals of every pre-registered comparison."""

    schema: str
    replicates: int
    seed: int
    interval: float
    cells: int
    comparisons: Mapping[str, Mapping[str, Mapping[str, float]]]
    pass_rates: Mapping[str, Mapping[str, float]]
    n_failed: int
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != BOOTSTRAP_SCHEMA:
            _fail("E-SCHEMA-001", "bootstrap/schema", BOOTSTRAP_SCHEMA, self.schema)
        _integer(self.replicates, "bootstrap/replicates", minimum=1)
        _integer(self.seed, "bootstrap/seed")
        _integer(self.cells, "bootstrap/cells", minimum=1)
        _integer(self.n_failed, "bootstrap/n_failed")
        object.__setattr__(
            self, "comparisons",
            MappingProxyType({
                metric: MappingProxyType({
                    comparison: MappingProxyType(
                        {key: float(value) for key, value in sorted(stats.items())}
                    )
                    for comparison, stats in sorted(per_metric.items())
                })
                for metric, per_metric in sorted(self.comparisons.items())
            }),
        )
        object.__setattr__(
            self, "pass_rates",
            MappingProxyType({
                comparison: MappingProxyType(dict(sorted(rates.items())))
                for comparison, rates in sorted(self.pass_rates.items())
            }),
        )
        object.__setattr__(self, "digest_value", stable_digest(self.to_dict()))

    @property
    def digest(self) -> str:
        return self.digest_value

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "replicates": self.replicates,
            "seed": self.seed,
            "interval": self.interval,
            "cells": self.cells,
            "comparisons": {
                metric: {
                    comparison: dict(stats)
                    for comparison, stats in per_metric.items()
                }
                for metric, per_metric in self.comparisons.items()
            },
            "pass_rates": {
                comparison: dict(rates) for comparison, rates in self.pass_rates.items()
            },
            "n_failed": self.n_failed,
        }


def cell_block_bootstrap(
    observations: G2bObservations,
    rule: contract_module.ArmDecisionRule,
    predictions: G2bPredictions,
    *,
    config: G2bConfig = DEFAULT_CONFIG,
) -> BootstrapSummary:
    """Public cell-block paired bootstrap of the pre-registered comparisons."""

    validated_rule = _validated_rule(rule)
    if not isinstance(observations, G2bObservations):
        _fail("E-SCHEMA-001", "bootstrap/observations", "G2bObservations", None)
    if not isinstance(predictions, G2bPredictions):
        _fail("E-SCHEMA-001", "bootstrap/predictions", "G2bPredictions", None)
    if predictions.size != len(observations):
        _fail("E-SCHEMA-001", "bootstrap/support",
              "one prediction per observation",
              (len(observations), predictions.size))
    if "b" not in predictions.arms:
        _fail("E-EVIDENCE-001", "bootstrap/arm_b",
              "an arm-B prediction support", sorted(predictions.arms))
    return _bootstrap_with_predictions(
        observations, predictions, validated_rule, config=config
    )


class UnsealLedger:
    """Process-level one-shot unseal registry for the sealed revision holdout."""

    def __init__(self) -> None:
        self._records: dict[str, str] = {}

    def key(
        self,
        contract_identity: str,
        holdout_digest: str,
        rule_digest: str,
    ) -> str:
        return stable_digest(
            {
                "gate_id": GATE_ID,
                "contract": contract_identity,
                "holdout": holdout_digest,
                "rule": rule_digest,
            }
        )

    def consume(
        self,
        contract_identity: str,
        holdout_digest: str,
        rule_digest: str,
    ) -> str:
        key = self.key(contract_identity, holdout_digest, rule_digest)
        if key in self._records:
            _fail(
                "E-CLAIM-001",
                "unseal/second_evaluation",
                "a single pre-registered unseal of the sealed holdout",
                key,
                remedy="The sealed side is opened once; a re-run is post-hoc.",
            )
        self._records[key] = holdout_digest
        return key

    @property
    def digest(self) -> str:
        return stable_digest({"records": dict(sorted(self._records.items()))})

    @property
    def count(self) -> int:
        return len(self._records)

    def to_dict(self) -> dict[str, Any]:
        return {
            "records": dict(sorted(self._records.items())),
            "count": self.count,
            "digest": self.digest,
        }


@dataclass(frozen=True)
class G2bReport:
    """The frozen, one-shot G2b decision over one sealed holdout."""

    schema: str
    profile: str
    gate_id: str
    contract_identity: str
    rule_digest: str
    observations_digest: str
    predictions_digest: str
    config_digest: str
    status: str
    all_and: bool
    criteria: tuple[CriterionEvaluation, ...]
    bootstrap: BootstrapSummary | None
    metric_values: Mapping[str, MetricValues]
    n_observations: int
    n_cells: int
    n_compounds: int
    weight_sum: float
    ledger_digest: str | None
    ledger_count: int
    reasons: tuple[str, ...]
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != GATE_SCHEMA:
            _fail("E-SCHEMA-001", "report/schema", GATE_SCHEMA, self.schema)
        if self.gate_id != GATE_ID:
            _fail("E-SCHEMA-001", "report/gate_id", GATE_ID, self.gate_id)
        if self.status not in GATE_STATUSES:
            _fail("E-SCHEMA-001", "report/status", list(GATE_STATUSES), self.status)
        _boolean(self.all_and, "report/all_and")
        if self.status == STATUS_PASS:
            if not self.criteria or not all(item.pass_all for item in self.criteria):
                _fail("E-CLAIM-001", "report/status",
                      "all pre-registered criteria passing for PASS", None)
            if self.reasons:
                _fail("E-CLAIM-001", "report/reasons",
                      "no reasons for a PASS", self.reasons)
        elif self.status == STATUS_FAIL and not self.criteria:
            _fail("E-SCHEMA-001", "report/criteria",
                  "a scored criterion set for FAIL", ())
        elif self.status == STATUS_NOT_TESTABLE and not self.reasons:
            _fail("E-SCHEMA-001", "report/reasons",
                  "a non-empty reason list for NOT_TESTABLE", ())
        _sequence_of_text(self.reasons, "report/reasons")
        for name in ("n_observations", "n_cells", "n_compounds", "ledger_count"):
            _integer(getattr(self, name), f"report/{name}")
        _number(self.weight_sum, "report/weight_sum")
        frozen_values: dict[str, MetricValues] = {}
        for arm, values in self.metric_values.items():
            if arm not in ARM_KEYS:
                _fail("E-SCHEMA-001", "report/metric_values", list(ARM_KEYS), arm)
            if not isinstance(values, MetricValues):
                _fail("E-SCHEMA-001", "report/metric_values",
                      "MetricValues instances", None)
            frozen_values[arm] = values
        object.__setattr__(
            self, "metric_values", MappingProxyType(dict(sorted(frozen_values.items())))
        )
        for criterion in self.criteria:
            if not isinstance(criterion, CriterionEvaluation):
                _fail("E-SCHEMA-001", "report/criteria",
                      "CriterionEvaluation instances", None)
        if self.bootstrap is not None and not isinstance(
            self.bootstrap, BootstrapSummary
        ):
            _fail("E-SCHEMA-001", "report/bootstrap", "a BootstrapSummary", None)
        object.__setattr__(self, "digest_value", stable_digest(self._payload()))

    @property
    def digest(self) -> str:
        return self.digest_value

    @property
    def passed(self) -> bool:
        return self.status == STATUS_PASS

    def criterion(self, metric_id: str) -> CriterionEvaluation:
        for item in self.criteria:
            if item.metric_id == metric_id:
                return item
        _fail("E-REF-001", "report/criterion", list(METRIC_IDS), metric_id)

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "profile": self.profile,
            "gate_id": self.gate_id,
            "contract_identity": self.contract_identity,
            "rule_digest": self.rule_digest,
            "observations_digest": self.observations_digest,
            "predictions_digest": self.predictions_digest,
            "config_digest": self.config_digest,
            "status": self.status,
            "all_and": self.all_and,
            "criteria": [item.to_dict() for item in self.criteria],
            "bootstrap": None if self.bootstrap is None else self.bootstrap.to_dict(),
            "metric_values": {
                arm: values.to_dict() for arm, values in self.metric_values.items()
            },
            "n_observations": self.n_observations,
            "n_cells": self.n_cells,
            "n_compounds": self.n_compounds,
            "weight_sum": self.weight_sum,
            "ledger_digest": self.ledger_digest,
            "ledger_count": self.ledger_count,
            "reasons": list(self.reasons),
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["digest"] = self.digest
        return payload


def _validated_rule(rule: Any) -> contract_module.ArmDecisionRule:
    if not isinstance(rule, contract_module.ArmDecisionRule):
        _fail("E-SCHEMA-001", "gate/rule", "an ArmDecisionRule", type(rule).__name__)
    if rule.gate_id != GATE_ID:
        _fail("E-SCHEMA-001", "gate/rule_id", GATE_ID, rule.gate_id)
    if [item.metric_id for item in rule.criteria] != list(METRIC_IDS):
        _fail("E-MAP-001", "gate/rule_criteria", list(METRIC_IDS),
              [item.metric_id for item in rule.criteria])
    if rule.all_and is not True:
        _fail("E-CLAIM-001", "gate/all_and", True, rule.all_and)
    if rule.bootstrap_unit != "cell_line_block":
        _fail("E-SCHEMA-001", "gate/bootstrap_unit", "cell_line_block",
              rule.bootstrap_unit)
    _integer(rule.bootstrap_replicates, "gate/bootstrap_replicates", minimum=1)
    return rule


def _not_testable_report(
    *,
    profile: str,
    contract_identity: str,
    rule: contract_module.ArmDecisionRule | None,
    observations: G2bObservations,
    predictions: G2bPredictions,
    config: G2bConfig,
    reasons: Sequence[str],
    metric_values: Mapping[str, MetricValues] | None = None,
    ledger: UnsealLedger | None = None,
) -> G2bReport:
    return G2bReport(
        schema=GATE_SCHEMA,
        profile=profile,
        gate_id=GATE_ID,
        contract_identity=contract_identity,
        rule_digest="" if rule is None else rule.digest,
        observations_digest=observations.digest,
        predictions_digest=predictions.digest,
        config_digest=config.digest,
        status=STATUS_NOT_TESTABLE,
        all_and=True,
        criteria=(),
        bootstrap=None,
        metric_values={} if metric_values is None else metric_values,
        n_observations=len(observations),
        n_cells=observations.n_cells,
        n_compounds=observations.n_compounds,
        weight_sum=float(observations.weights.sum()),
        ledger_digest=None if ledger is None else ledger.digest,
        ledger_count=0 if ledger is None else ledger.count,
        reasons=tuple(sorted(set(reasons))),
    )


def evaluate_g2b(
    rule: contract_module.ArmDecisionRule,
    observations: G2bObservations,
    predictions: G2bPredictions,
    *,
    config: G2bConfig = DEFAULT_CONFIG,
    ledger: UnsealLedger | None = None,
    contract_identity: str = "",
    profile: str = contract_module.PROFILE_SYNTHETIC,
) -> G2bReport:
    """Score synthetic observations. Real inputs require the custody path."""
    if profile == contract_module.PROFILE_REAL:
        _fail("E-CLAIM-001", "gate/profile", "custodian-mediated real evaluation", profile)
    return _score_g2b(rule, observations, predictions, config=config, ledger=ledger,
                      contract_identity=contract_identity, profile=profile)


def _score_g2b(rule, observations, predictions, *, config, ledger,
               contract_identity, profile) -> G2bReport:

    validated_rule = _validated_rule(rule)
    if not isinstance(observations, G2bObservations):
        _fail("E-SCHEMA-001", "gate/observations", "G2bObservations", None)
    if not isinstance(predictions, G2bPredictions):
        _fail("E-SCHEMA-001", "gate/predictions", "G2bPredictions", None)
    if not isinstance(config, G2bConfig):
        _fail("E-SCHEMA-001", "gate/config", "a G2bConfig", None)
    if profile not in contract_module.PROFILES:
        _fail("E-SCHEMA-001", "gate/profile", list(contract_module.PROFILES), profile)
    if predictions.size != len(observations):
        _fail("E-SCHEMA-001", "gate/support",
              "one prediction per observation",
              (len(observations), predictions.size))
    if (
        len(observations) < config.minimum_holdout_observations
        or observations.n_cells < config.minimum_holdout_cells
    ):
        return _not_testable_report(
            profile=profile,
            contract_identity=contract_identity,
            rule=validated_rule,
            observations=observations,
            predictions=predictions,
            config=config,
            reasons=("insufficient_holdout_observations",),
            ledger=ledger,
        )
    if "b" not in predictions.arms:
        return _not_testable_report(
            profile=profile,
            contract_identity=contract_identity,
            rule=validated_rule,
            observations=observations,
            predictions=predictions,
            config=config,
            reasons=("arm_b_not_testable_without_anchor",),
            ledger=ledger,
        )
    identity = contract_identity or profile
    if ledger is not None:
        ledger.consume(identity, observations.digest, validated_rule.digest)
    elif config.require_ledger:
        _fail("E-CLAIM-001", "gate/ledger",
              "a one-shot UnsealLedger for the sealed holdout", None,
              remedy="The pre-registered gate may be evaluated only once.")
    try:
        values = {
            arm: metric_bundle(observations, predictions.arm(arm), config=config)
            for arm in ("a", "b", "b0")
        }
    except ContractError as error:
        code = (
            error.report.errors[0].code
            if getattr(error, "report", None) is not None and error.report.errors
            else "E-EVIDENCE-001"
        )
        reasons = ("zero_width_observed",) if code == "E-EVIDENCE-001" else (
            "insufficient_holdout_observations",
        )
        return _not_testable_report(
            profile=profile,
            contract_identity=identity,
            rule=validated_rule,
            observations=observations,
            predictions=predictions,
            config=config,
            reasons=reasons,
            ledger=ledger,
        )
    criteria = tuple(
        _criterion_from_rule(criterion, values)
        for criterion in validated_rule.criteria
    )
    bootstrap = _bootstrap_with_predictions(
        observations, predictions, validated_rule, config=config
    )
    status = STATUS_PASS if all(item.pass_all for item in criteria) else STATUS_FAIL
    reasons: tuple[str, ...] = () if status == STATUS_PASS else (
        "pre_registered_threshold_not_met",
    )
    return G2bReport(
        schema=GATE_SCHEMA,
        profile=profile,
        gate_id=GATE_ID,
        contract_identity=identity,
        rule_digest=validated_rule.digest,
        observations_digest=observations.digest,
        predictions_digest=predictions.digest,
        config_digest=config.digest,
        status=status,
        all_and=True,
        criteria=criteria,
        bootstrap=bootstrap,
        metric_values=values,
        n_observations=len(observations),
        n_cells=observations.n_cells,
        n_compounds=observations.n_compounds,
        weight_sum=float(observations.weights.sum()),
        ledger_digest=None if ledger is None else ledger.digest,
        ledger_count=0 if ledger is None else ledger.count,
        reasons=reasons,
    )


def _bootstrap_with_predictions(
    observations: G2bObservations,
    predictions: G2bPredictions,
    rule: contract_module.ArmDecisionRule,
    *,
    config: G2bConfig,
) -> BootstrapSummary:
    positions_by_cell: dict[str, list[int]] = {}
    for position, cell_id in enumerate(observations.cell_ids):
        positions_by_cell.setdefault(cell_id, []).append(position)
    cells = sorted(positions_by_cell)
    if len(cells) < 2:
        _fail("E-EVIDENCE-001", "bootstrap/cells",
              "at least two sealed cell blocks", len(cells))
    generator = np.random.Generator(np.random.PCG64(config.bootstrap_seed))
    samples: dict[str, dict[str, list[float]]] = {
        metric: {"vs_b0": [], "vs_a": []} for metric in METRIC_IDS
    }
    pass_counts = {
        comparison: {metric: 0 for metric in METRIC_IDS}
        for comparison in ("vs_b0", "vs_a")
    }
    margin_by_comparison: dict[str, dict[str, float]] = {"vs_b0": {}, "vs_a": {}}
    for criterion in rule.criteria:
        margin_by_comparison["vs_b0"][criterion.metric_id] = (
            criterion.min_improvement_vs_b0
        )
        margin_by_comparison["vs_a"][criterion.metric_id] = (
            criterion.min_improvement_vs_a
        )
    failures = 0
    for _ in range(config.bootstrap_replicates):
        picked = generator.integers(0, len(cells), size=len(cells))
        indices: list[int] = []
        for cell_position in picked:
            indices.extend(positions_by_cell[cells[int(cell_position)]])
        index_array = np.asarray(indices, dtype=np.int64)
        subset = observations.subset(index_array)
        try:
            subset_values = {
                arm: metric_bundle(subset, predictions.arm(arm)[index_array],
                                   config=config)
                for arm in ("a", "b", "b0")
            }
        except ContractError:
            failures += 1
            continue
        for metric in METRIC_IDS:
            b = subset_values["b"].value(metric)
            samples[metric]["vs_b0"].append(subset_values["b0"].value(metric) - b)
            samples[metric]["vs_a"].append(subset_values["a"].value(metric) - b)
            for comparison, other in (("vs_b0", "b0"), ("vs_a", "a")):
                margin = margin_by_comparison[comparison][metric]
                if subset_values[other].value(metric) - b >= margin:
                    pass_counts[comparison][metric] += 1
    comparisons: dict[str, dict[str, dict[str, float]]] = {}
    pass_rates: dict[str, dict[str, float]] = {}
    alpha = (1.0 - config.bootstrap_interval) / 2.0
    successful = config.bootstrap_replicates - failures
    for metric in METRIC_IDS:
        comparisons[metric] = {}
        for comparison in ("vs_b0", "vs_a"):
            metric_samples = np.asarray(samples[metric][comparison], dtype=np.float64)
            if metric_samples.size:
                comparisons[metric][comparison] = {
                    "mean": float(metric_samples.mean()),
                    "lower": float(np.percentile(metric_samples, 100.0 * alpha)),
                    "upper": float(np.percentile(metric_samples, 100.0 * (1.0 - alpha))),
                    "n": float(metric_samples.size),
                }
            else:  # pragma: no cover - only if every replicate failed
                comparisons[metric][comparison] = {
                    "mean": 0.0, "lower": 0.0, "upper": 0.0, "n": 0.0
                }
            pass_rates.setdefault(comparison, {})[metric] = (
                float(pass_counts[comparison][metric] / successful)
                if successful > 0
                else 0.0
            )
    return BootstrapSummary(
        schema=BOOTSTRAP_SCHEMA,
        replicates=config.bootstrap_replicates,
        seed=config.bootstrap_seed,
        interval=config.bootstrap_interval,
        cells=len(cells),
        comparisons=comparisons,
        pass_rates=pass_rates,
        n_failed=failures,
    )


# ---------------------------------------------------------------------------
# High-level gate over the frozen fit


def _contract_identity_for_dataset(dataset: "fit_module.FitDataset") -> str:
    return stable_digest(
        {
            "dataset": dataset.dataset_digest,
            "split": dataset.split_digest,
            "candidate_window": dataset.candidate_window_digest,
            "anchors": dataset.anchor_table_digest,
            "arms": dataset.arms_digest,
        }
    )


def evaluate_gate_from_fit(
    dataset: "fit_module.FitDataset",
    two_arm: "fit_module.TwoArmFit",
    *,
    config: G2bConfig = DEFAULT_CONFIG,
    ledger: UnsealLedger | None = None,
    profile: str | None = None,
    custody: Custody | None = None,
) -> G2bReport:
    """One-shot G2b evaluation of the frozen two-arm fit on the sealed holdout.

    The gate refuses a fit that was not produced from the same frozen dataset
    (``fit_contract_mismatch``), refuses to open the sealed side when admission
    or either arm is not testable, and consumes the one-shot unseal ledger on
    scoring path. A persistent reservation survives any failure after opening.
    """

    if not isinstance(dataset, fit_module.FitDataset):
        _fail("E-SCHEMA-001", "gate_fit/dataset", "a FitDataset", None)
    if not isinstance(two_arm, fit_module.TwoArmFit):
        _fail("E-SCHEMA-001", "gate_fit/two_arm", "a TwoArmFit", None)
    if two_arm.dataset_digest != dataset.digest:
        _fail("E-REF-001", "gate_fit/dataset_digest", dataset.digest,
              two_arm.dataset_digest,
              remedy="A fit from another dataset is post-hoc and refused.")
    declared_profile = dataset.profile if profile is None else profile
    if declared_profile != dataset.profile or dataset.split.profile != dataset.profile:
        _fail("E-CLAIM-001", "gate_fit/profile", dataset.profile, declared_profile)
    if declared_profile == contract_module.PROFILE_REAL and (
        type(custody) is not Custody or custody.root != REAL_ROOT
        or config != DEFAULT_CONFIG or dataset.synthetic_only
    ):
        _fail("E-CLAIM-001", "gate_fit/custody", "persistent custody", None)
    if custody is not None:
        if (not isinstance(custody, Custody) or not isinstance(ledger, UnsealLedger)
                or ledger.count or not isinstance(config, G2bConfig)
                or not config.require_ledger or custody.support != dataset.holdout.digest
                or np.any(dataset.holdout.responses != 0)):
            _fail("E-CLAIM-001", "gate_fit/custody", "fresh ledger and frozen masked support", None)
    observations = build_observations(dataset.holdout)
    means = b0_drug_dose_means(dataset.train)
    try:
        b0 = b0_predictions(observations, means)
    except ContractError:
        return _not_testable_report(
            profile=declared_profile,
            contract_identity=_contract_identity_for_dataset(dataset),
            rule=dataset.arms.arm("A").decision_rule,
            observations=observations,
            predictions=_fallback_predictions(observations),
            config=config,
            reasons=("missing_training_exact_key",),
            ledger=ledger,
        )
    rule = dataset.arms.arm("A").decision_rule
    if dataset.admission_status != fit_module.STATUS_READY:
        return _not_testable_report(
            profile=declared_profile,
            contract_identity=_contract_identity_for_dataset(dataset),
            rule=rule,
            observations=observations,
            predictions=_fallback_predictions(observations, b0=b0),
            config=config,
            reasons=("admission_not_testable",),
            ledger=ledger,
        )
    if two_arm.arm_a is None or two_arm.arm_a.status != fit_module.STATUS_READY:
        return _not_testable_report(
            profile=declared_profile,
            contract_identity=_contract_identity_for_dataset(dataset),
            rule=rule,
            observations=observations,
            predictions=_fallback_predictions(observations, b0=b0),
            config=config,
            reasons=("arm_a_not_testable",),
            ledger=ledger,
        )
    if not dataset.arm_b_testable or two_arm.arm_b is None:
        return _not_testable_report(
            profile=declared_profile,
            contract_identity=_contract_identity_for_dataset(dataset),
            rule=rule,
            observations=observations,
            predictions=_fallback_predictions(observations, b0=b0),
            config=config,
            reasons=("arm_b_not_testable_without_anchor",),
            ledger=ledger,
        )
    if two_arm.arm_b.status != fit_module.STATUS_READY or two_arm.arm_b.parameters is None:
        return _not_testable_report(
            profile=declared_profile,
            contract_identity=_contract_identity_for_dataset(dataset),
            rule=rule,
            observations=observations,
            predictions=_fallback_predictions(observations, b0=b0),
            config=config,
            reasons=("arm_b_not_testable",),
            ledger=ledger,
        )
    predictions = build_predictions(
        {
            "b0": b0,
            "a": fit_module.predict_table(
                dataset, two_arm.arm_a.parameters, dataset.holdout
            ),
            "b": fit_module.predict_table(
                dataset, two_arm.arm_b.parameters, dataset.holdout
            ),
        }
    )
    if custody is not None:
        _validated_rule(rule)
        if (len(observations) < config.minimum_holdout_observations
                or observations.n_cells < config.minimum_holdout_cells
                or predictions.size != len(observations)):
            _fail("E-EVIDENCE-001", "gate_fit/support", "sufficient frozen support", None)
        responses = custody.unseal(
            study="stage-o-3b/" + declared_profile,
            holdout=stable_digest(sorted(dataset.split.revision_sealed_cell_ids)),
            rule=rule.digest, config=config.digest, predictions=predictions.digest,
        )
        observations = replace(observations, observed=np.asarray(responses, dtype=np.float64))
        if observations.digest != custody.observations:
            _fail("E-CLAIM-001", "gate_fit/observations", "sealed observation digest", None)
    report = _score_g2b(
        rule,
        observations,
        predictions,
        config=config,
        ledger=ledger,
        contract_identity=_contract_identity_for_dataset(dataset),
        profile=declared_profile,
    )
    if report.status == STATUS_NOT_TESTABLE:
        return report
    return report


def _fallback_predictions(
    observations: G2bObservations,
    *,
    b0: np.ndarray | None = None,
) -> G2bPredictions:
    baseline = (
        np.zeros(len(observations), dtype=np.float64)
        if b0 is None
        else np.asarray(b0, dtype=np.float64)
    )
    return build_predictions({"b0": baseline, "a": baseline})


__all__ = [
    "MODULE_ID",
    "GATE_SCHEMA",
    "OBSERVATION_SCHEMA",
    "PREDICTION_SCHEMA",
    "BOOTSTRAP_SCHEMA",
    "CONFIG_SCHEMA",
    "CREATED_AT",
    "GATE_ID",
    "BASELINE_ARM",
    "ARM_KEYS",
    "REQUIRED_PREDICTION_ARMS",
    "STATUS_PASS",
    "STATUS_FAIL",
    "STATUS_NOT_TESTABLE",
    "GATE_STATUSES",
    "METRIC_IDS",
    "REASON_CODES",
    "G2bConfig",
    "DEFAULT_CONFIG",
    "G2bObservations",
    "build_observations",
    "G2bPredictions",
    "build_predictions",
    "weighted_quantile",
    "weighted_rmse",
    "weighted_mae",
    "distribution_width",
    "width_distance",
    "lower_tail_weighted_mae",
    "metric_bundle",
    "MetricValues",
    "b0_drug_dose_means",
    "b0_predictions",
    "CriterionEvaluation",
    "BootstrapSummary",
    "cell_block_bootstrap",
    "G2bReport",
    "UnsealLedger",
    "evaluate_g2b",
    "evaluate_gate_from_fit",
]
