"""Stage I-5: synthetic active experimental design over candidate mechanisms.

This module implements only the *simulation-only* active-design slice of
`docs/design/stage-i-discovery-and-data-admission.md` §7.  It answers a
planning question, never an execution one: given frozen candidate mechanisms
``M`` with frozen parameter priors and a frozen data set ``D``, which synthetic
design ``u`` (intervention arm x sample time grid x replicate count x observed
panel) is expected to distinguish the mechanisms best under an abstract cost
budget?

The formal target is

.. code-block:: text

    u* = argmax_{u in U, cost(u) <= B} I(M; Y | u, D)

    p_m(y | u, D) = integral p(y | m, theta, u) p(theta | m, D) dtheta
    p(y | u, D)   = sum_m w_m p_m(y | u, D),  w_m = P(M = m | D)
    I(M; Y | u, D) = sum_m w_m E_{Y ~ p_m}[log p_m(Y | u, D) - log p(Y | u, D)]

Expected information gain (EIG) is reported in nats and is bounded by the
entropy ``H(M | D) = -sum_m w_m log w_m``.  The default estimator is the nested
(posterior-predictive) Monte Carlo estimator from §7:

* outer draw ``(m, theta) ~ w_m p(theta | m, D)`` followed by ``Y ~ p(Y | m,
  theta, u)``;
* inner draws ``theta' ~ p(theta | m, D)`` build ``log p_m(Y | u, D) ~
  log (1/K) sum_k p(Y | m, theta'_k, u)``;
* the mixture uses a log-sum-exp over the mechanism weights;
* per-outer-sample contributions ``log p_{m_i}(Y_i | u, D) - log p(Y_i | u,
  D)`` give the mean, the standard error and a bootstrap percentile interval.

Every random draw comes from an explicit ``numpy.random.PCG64`` generator
seeded by a ``numpy.random.SeedSequence`` whose entropy is the configured root
seed plus the design digest.  Outer sampling, inner sampling and bootstrap
resampling use three independent child streams, so a design replays exactly and
candidate order never changes a score.

Frozen objects
--------------

:class:`ParameterPrior` / :class:`MarginalPrior`
    Independent marginal priors ``p(theta | m, D)``; fixed, uniform, normal and
    discrete marginals are supported.  A discrete grid takes the place of the
    inner sampling when an exact finite computation is requested.
:class:`AnalyticMechanismModel`
    Concrete frozen adapter implementing the :class:`MechanismModel` protocol:
    a vectorised prediction operator, a frozen parameter prior and a Bernoulli
    or Gaussian observation model.
:class:`DesignCandidate`
    One synthetic design with its abstract cost, derived from the §7 cost
    formula.
:class:`DesignSearchConfig`
    Seeds, Monte Carlo sizes, cost budget, convergence/zero-gain/tie thresholds
    and the frozen model prior weights.
:class:`DesignScore` / :class:`DesignReport`
    Per-design EIG evidence (estimate, standard error, bootstrap interval,
    convergence flag, cost and diagnostics) and the ranked report with
    negative controls, infeasible designs and an assumptions ledger.

Exact reference helpers
-----------------------

:func:`exact_discrete_mutual_information` computes the mutual information of
finite outcome distributions.
:func:`gaussian_location_mutual_information` computes the equal-variance
Gaussian location-family mutual information by Gauss-Hermite quadrature.
:func:`exact_design_information_gain` enumerates the finite outcome space of a
Bernoulli design (with a closed-form additive fast path for fixed parameters).

Self-contained synthetic M1/M2 example
--------------------------------------

:func:`synthetic_feedback_models`, :func:`synthetic_design_grid` and
:func:`synthetic_exact_information_gain` provide two abstract two-state reporter
mechanisms with the same feedback sign pattern as the Stage I M1/M2 candidate
pair.  Their per-sample response probabilities are analytic Bernoulli
probabilities driven by a shared, uncertain effect scale, so the exact EIG can
be computed by enumeration on small designs and used to qualify the estimator.
The example is deliberately abstract: it is not a biology claim, and the sign
convention is a synthetic readout, not a measured mechanism.

Hard boundaries
---------------

* No real experiment is executed, no device or laboratory service is contacted.
* No network access and no file access; everything is in-memory arithmetic.
* No model fitting, no posterior sampling beyond the frozen declared prior and
  no real-data likelihood is evaluated.  The prior is the *given* ``p(theta |
  m, D)``; updating it from training data belongs to the discovery package.
* A returned design is a synthetic plan.  It is not permission to run a real
  experiment, not a mechanism claim and not a claim about any measured system.

The module is deliberately not re-exported from the package root by itself; the
integration change adds the public aliases.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from functools import partial
import math
import numbers
from typing import Any, Protocol

import numpy as np

from .errors import FrozenMap, TestStatus, contract_fail
from .specs import stable_digest


DESIGN_SCHEMA_VERSION = "1.0.0"
"""Version of the Stage I-5 design/report declaration schema."""

DEFAULT_SEED = 36101
"""Root PCG64 seed fixed by the Stage I design (§2.3 records the same seed)."""

DEFAULT_OUTER_SAMPLES = 2048
"""Outer Monte Carlo samples per design (§7 first version)."""

DEFAULT_INNER_SAMPLES_PER_MECHANISM = 256
"""Inner parameter samples per mechanism and outer sample (§7 first version)."""

DEFAULT_BOOTSTRAP_RESAMPLES = 200
"""Bootstrap resamples for the EIG percentile interval."""

DEFAULT_COST_BUDGET = 60.0
"""Abstract cost budget ``B`` from the §7 design cost formula."""

DEFAULT_CONVERGENCE_STDERR_NATS = 0.02
"""An estimate is converged when its standard error is at most this value."""

DEFAULT_ZERO_GAIN_NATS = 0.02
"""EIG at or below this value is treated as zero gain (§7 stability rule)."""

DEFAULT_TIE_NATS = 0.02
"""Designs whose EIG differs by less than this are reported as tied (§7)."""

DEFAULT_CONFIDENCE_LEVEL = 0.95
"""Confidence level of the bootstrap EIG interval."""

CONTROL_ARMS = frozenset({"vehicle", "control"})
"""Arm names treated as the matched control by the abstract cost formula."""

MAX_CANDIDATE_DESIGNS = 1024
"""Guard against accidentally fanning out an unbounded candidate grid."""

MAX_EXACT_OUTCOMES = 4096
"""Largest finite outcome space accepted by the exact enumeration helper."""

ESTIMATOR_KINDS = ("nested_monte_carlo", "exact_discrete")
"""Supported estimator modes; the exact mode needs discrete/fixed priors."""

DISABLED_CLAIMS = (
    "real_experiment_execution",
    "device_or_laboratory_control",
    "real_measured_data_fitting",
    "real_data_admission",
    "mechanism_recovery",
    "causal_mechanism_claim",
    "global_identifiability",
    "absolute_concentration_or_flux",
)
"""Claims the simulation-only design report keeps closed."""

COST_MODEL = FrozenMap({
    "formula": (
        "3 * non_control_arms + 2 * arm_time_points + "
        "sum_samples(1 + 0.5 * readout_channels)"
    ),
    "control_cost": "the matched control of a design is charged as part of the design",
    "budget": DEFAULT_COST_BUDGET,
    "units": "abstract cost units, not money or laboratory time",
})
"""Explicit abstract cost model from §7; every design reports its own cost."""


_fail = partial(contract_fail, stage="schema")


# ---------------------------------------------------------------------------
# Small validation helpers


def _text(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        _fail("E-SCHEMA-001", path, "a non-empty string", value)
    return value


def _finite(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        _fail("E-NUM-001", path, "a finite real number", value)
    number = float(value)
    if not math.isfinite(number):
        _fail("E-NUM-001", path, "a finite real number", value)
    return number


def _positive_int(value: Any, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        _fail("E-NUM-001", path, "a positive integer", value)
    number = int(value)
    if number < 1:
        _fail("E-NUM-001", path, "a positive integer", value)
    return number


def _normalize_weights(
    weights: Sequence[float] | None, count: int, path: str = "/mechanism_weights",
) -> tuple[float, ...]:
    """Return validated, normalised model weights ``w_m = P(M = m | D)``."""

    if count < 1:
        _fail("E-SCHEMA-001", "/mechanisms", "at least one mechanism", count)
    if weights is None:
        return tuple(1.0 / count for _ in range(count))
    values = tuple(_finite(item, f"{path}/{index}") for index, item in enumerate(weights))
    if len(values) != count:
        _fail("E-SCHEMA-001", path, f"{count} prior weights", len(values))
    if any(item <= 0.0 or item > 1.0 for item in values):
        _fail("E-NUM-001", path, "prior weights in (0, 1]", values)
    total = math.fsum(values)
    if not math.isclose(total, 1.0, rel_tol=1e-9, abs_tol=1e-9):
        _fail("E-NUM-001", path, "prior weights summing to 1", values)
    return tuple(item / total for item in values)


def _logsumexp(values: Any, axis: int) -> np.ndarray:
    """Numerically stable ``log(sum(exp(values), axis=axis))``."""

    array = np.asarray(values, dtype=float)
    maximum = np.max(array, axis=axis, keepdims=True)
    safe = np.where(np.isfinite(maximum), maximum, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        total = np.sum(np.exp(array - safe), axis=axis, keepdims=True)
        result = np.log(total) + safe
    return np.squeeze(result, axis=axis)


def _logmeanexp(values: Any, axis: int) -> np.ndarray:
    """``log(mean(exp(values), axis=axis))`` without leaving log space."""

    array = np.asarray(values, dtype=float)
    count = array.shape[axis]
    return _logsumexp(array, axis=axis) - math.log(count)


def _callable_label(operator: Callable[..., Any]) -> str:
    """A stable, non-numeric label for a prediction operator (for digests)."""

    return (
        getattr(operator, "__qualname__", None)
        or getattr(operator, "__name__", None)
        or type(operator).__name__
    )


def _plain_data(value: Any) -> Any:
    """Recursively convert frozen report containers to plain JSON values."""

    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {str(key): _plain_data(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain_data(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


# ---------------------------------------------------------------------------
# Frozen parameter priors


_PRIOR_KINDS = frozenset({"fixed", "uniform", "normal", "discrete"})


@dataclass(frozen=True)
class MarginalPrior:
    """One independent scalar parameter prior ``p(theta_j | m, D)``.

    ``kind`` selects the branch:

    ``fixed``
        A degenerate point mass at ``value``.  Used for parameters already fixed
        by calibration or by a declared gauge.
    ``uniform``
        The bounded prior ``U(low, high)``.
    ``normal``
        The prior ``N(mean, std)``.
    ``discrete``
        A finite weighted support; this is the branch that makes the exact
        discrete EIG computation available.
    """

    name: str
    kind: str
    low: float = 0.0
    high: float = 1.0
    mean: float = 0.0
    std: float = 1.0
    value: float | None = None
    support: tuple[float, ...] = ()
    probabilities: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        _text(self.name, "/prior/name")
        kind = self.kind
        if kind not in _PRIOR_KINDS:
            _fail("E-SCHEMA-001", "/prior/kind", sorted(_PRIOR_KINDS), kind)
        if kind == "fixed":
            if self.value is None:
                _fail("E-SCHEMA-001", "/prior/value", "a finite fixed value", self.value)
            object.__setattr__(self, "value", _finite(self.value, "/prior/value"))
        elif kind == "uniform":
            low = _finite(self.low, "/prior/low")
            high = _finite(self.high, "/prior/high")
            if not low < high:
                _fail("E-NUM-001", "/prior/bounds", "low < high", (low, high))
        elif kind == "normal":
            _finite(self.mean, "/prior/mean")
            std = _finite(self.std, "/prior/std")
            if std <= 0.0:
                _fail("E-NUM-001", "/prior/std", "a positive finite std", std)
        else:
            support = tuple(_finite(item, "/prior/support") for item in self.support)
            if not support:
                _fail("E-SCHEMA-001", "/prior/support", "a non-empty finite support", support)
            if len(set(support)) != len(support):
                _fail("E-SCHEMA-001", "/prior/support", "unique support values", support)
            probabilities = tuple(
                _finite(item, "/prior/probabilities") for item in self.probabilities
            )
            if len(probabilities) != len(support):
                _fail(
                    "E-SCHEMA-001", "/prior/probabilities",
                    f"{len(support)} probabilities", len(probabilities),
                )
            if any(item <= 0.0 or item > 1.0 for item in probabilities):
                _fail("E-NUM-001", "/prior/probabilities", "probabilities in (0, 1]", probabilities)
            total = math.fsum(probabilities)
            if not math.isclose(total, 1.0, rel_tol=1e-9, abs_tol=1e-9):
                _fail("E-NUM-001", "/prior/probabilities", "probabilities summing to 1", probabilities)
            object.__setattr__(self, "support", support)
            object.__setattr__(self, "probabilities", probabilities)

    @property
    def is_discrete(self) -> bool:
        """True when the marginal has a finite support (including point mass)."""

        return self.kind in {"fixed", "discrete"}

    @property
    def expected_value(self) -> float:
        """Mean of the marginal (for reporting only)."""

        if self.kind == "fixed":
            return float(self.value)  # type: ignore[arg-type]
        if self.kind == "uniform":
            return 0.5 * (float(self.low) + float(self.high))
        if self.kind == "normal":
            return float(self.mean)
        return float(sum(value * probability for value, probability in zip(self.support, self.probabilities)))

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        """Draw ``size`` independent parameter values from this marginal."""

        count = int(size)
        if count < 1:
            _fail("E-NUM-001", "/size", "a positive sample count", count)
        if self.kind == "fixed":
            return np.full(count, float(self.value), dtype=float)  # type: ignore[arg-type]
        if self.kind == "uniform":
            return rng.uniform(float(self.low), float(self.high), size=count)
        if self.kind == "normal":
            return rng.normal(float(self.mean), float(self.std), size=count)
        return np.asarray(
            rng.choice(self.support, size=count, p=self.probabilities), dtype=float,
        )

    def log_prob(self, values: Any) -> np.ndarray:
        """Elementwise log density (or log mass) of ``values``."""

        array = np.asarray(values, dtype=float)
        if self.kind == "fixed":
            return np.where(array == float(self.value), 0.0, -np.inf)
        if self.kind == "uniform":
            inside = (array >= float(self.low)) & (array <= float(self.high))
            return np.where(inside, -math.log(float(self.high) - float(self.low)), -np.inf)
        if self.kind == "normal":
            std = float(self.std)
            return (
                -0.5 * ((array - float(self.mean)) / std) ** 2
                - math.log(std)
                - 0.5 * math.log(2.0 * math.pi)
            )
        result = np.full(array.shape, -np.inf, dtype=float)
        for support_value, probability in zip(self.support, self.probabilities):
            result = np.where(array == support_value, math.log(probability), result)
        return result

    def discrete_grid(self) -> tuple[tuple[float, ...], tuple[float, ...]] | None:
        """Return ``(support, weights)`` for a finite marginal, else ``None``."""

        if self.kind == "fixed":
            return (float(self.value),), (1.0,)  # type: ignore[arg-type]
        if self.kind == "discrete":
            return tuple(self.support), tuple(self.probabilities)
        return None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"name": self.name, "kind": self.kind}
        if self.kind == "fixed":
            payload["value"] = float(self.value)  # type: ignore[arg-type]
        elif self.kind == "uniform":
            payload.update({"low": float(self.low), "high": float(self.high)})
        elif self.kind == "normal":
            payload.update({"mean": float(self.mean), "std": float(self.std)})
        else:
            payload["support"] = list(self.support)
            payload["probabilities"] = list(self.probabilities)
        return payload


@dataclass(frozen=True)
class ParameterPrior:
    """Joint prior ``p(theta | m, D)`` built from independent marginals.

    Correlated priors would need an explicit joint declaration and are rejected
    here instead of being approximated silently.  The prior is frozen input: it
    is the given ``p(theta | m, D)`` and the estimator never updates it.
    """

    marginals: tuple[MarginalPrior, ...]

    def __post_init__(self) -> None:
        marginals = tuple(self.marginals)
        if not marginals:
            _fail("E-SCHEMA-001", "/prior/marginals", "at least one marginal prior", marginals)
        if any(not isinstance(item, MarginalPrior) for item in marginals):
            _fail("E-SCHEMA-001", "/prior/marginals", "MarginalPrior objects", marginals)
        names = tuple(item.name for item in marginals)
        if len(set(names)) != len(names):
            _fail("E-SCHEMA-001", "/prior/marginals", "unique parameter names", names)
        object.__setattr__(self, "marginals", marginals)

    @property
    def names(self) -> tuple[str, ...]:
        """Parameter names in declaration order."""

        return tuple(item.name for item in self.marginals)

    @property
    def expected_values(self) -> Mapping[str, float]:
        """Frozen mapping of declared prior means."""

        return FrozenMap({item.name: item.expected_value for item in self.marginals})

    def sample(self, rng: np.random.Generator, size: int) -> dict[str, np.ndarray]:
        """Draw a joint parameter batch of ``size`` rows."""

        count = int(size)
        return {item.name: item.sample(rng, count) for item in self.marginals}

    def log_prob(self, parameters: Mapping[str, Any]) -> np.ndarray:
        """Joint log prior density for one parameter point or a batch."""

        if not isinstance(parameters, Mapping):
            _fail("E-SCHEMA-001", "/parameters", "a parameter mapping", type(parameters).__name__)
        names = set(parameters)
        if names != set(self.names):
            _fail(
                "E-SCHEMA-001", "/parameters",
                f"exactly the declared parameters {self.names}", tuple(sorted(names)),
            )
        total: np.ndarray | None = None
        for marginal in self.marginals:
            term = marginal.log_prob(parameters[marginal.name])
            total = term if total is None else total + term
        assert total is not None
        return total

    def discrete_grid(self) -> tuple[tuple[dict[str, float], ...], tuple[float, ...]] | None:
        """Enumerate the finite joint grid, or return ``None`` when continuous."""

        options: list[tuple[float, ...]] = []
        product_weights: list[tuple[float, ...]] = []
        for marginal in self.marginals:
            grid = marginal.discrete_grid()
            if grid is None:
                return None
            options.append(grid[0])
            product_weights.append(grid[1])
        points: list[dict[str, float]] = []
        weights: list[float] = []
        for index in np.ndindex(*(len(item) for item in options)):
            points.append({
                marginal.name: float(options[position][index[position]])
                for position, marginal in enumerate(self.marginals)
            })
            weights.append(
                math.prod(
                    product_weights[position][index[position]]
                    for position in range(len(self.marginals))
                )
            )
        return tuple(points), tuple(weights)

    def to_dict(self) -> dict[str, Any]:
        return {"marginals": [item.to_dict() for item in self.marginals]}


def fixed_prior(**values: float) -> ParameterPrior:
    """Build a degenerate joint prior from named finite values."""

    if not values:
        _fail("E-SCHEMA-001", "/prior", "at least one fixed parameter", {})
    return ParameterPrior(tuple(
        MarginalPrior(name=name, kind="fixed", value=_finite(value, f"/prior/{name}"))
        for name, value in values.items()
    ))


def uniform_prior(**bounds: tuple[float, float]) -> ParameterPrior:
    """Build a joint uniform prior from named ``(low, high)`` intervals."""

    marginals: list[MarginalPrior] = []
    for name, interval in bounds.items():
        if not isinstance(interval, (tuple, list)) or len(interval) != 2:
            _fail("E-SCHEMA-001", f"/prior/{name}", "a (low, high) interval", interval)
        marginals.append(MarginalPrior(
            name=name, kind="uniform",
            low=_finite(interval[0], f"/prior/{name}/low"),
            high=_finite(interval[1], f"/prior/{name}/high"),
        ))
    return ParameterPrior(tuple(marginals))


def normal_prior(**distributions: tuple[float, float]) -> ParameterPrior:
    """Build a joint normal prior from named ``(mean, std)`` pairs."""

    marginals: list[MarginalPrior] = []
    for name, distribution in distributions.items():
        if not isinstance(distribution, (tuple, list)) or len(distribution) != 2:
            _fail("E-SCHEMA-001", f"/prior/{name}", "a (mean, std) pair", distribution)
        marginals.append(MarginalPrior(
            name=name, kind="normal",
            mean=_finite(distribution[0], f"/prior/{name}/mean"),
            std=_finite(distribution[1], f"/prior/{name}/std"),
        ))
    return ParameterPrior(tuple(marginals))


def discrete_prior(
    name: str, support: Sequence[float], probabilities: Sequence[float] | None = None,
) -> ParameterPrior:
    """Build a one-dimensional finite prior over a declared support."""

    support_values = tuple(_finite(item, "/prior/support") for item in support)
    if probabilities is None:
        weight = 1.0 / len(support_values)
        probability_values: tuple[float, ...] = tuple(weight for _ in support_values)
    else:
        probability_values = tuple(
            _finite(item, "/prior/probabilities") for item in probabilities
        )
    return ParameterPrior((MarginalPrior(
        name=name, kind="discrete",
        support=support_values, probabilities=probability_values,
    ),))


# ---------------------------------------------------------------------------
# Frozen observation models


class ObservationModel(Protocol):
    """Structural protocol for a frozen observation density ``p(y | m, theta, u)``."""

    prediction_kind: str

    def sample(self, prediction: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Sample one observation array from the predictive distribution."""

    def log_prob(self, observation: np.ndarray, prediction: np.ndarray) -> np.ndarray:
        """Log density; batched predictions return the batch-shaped log density."""

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe description for digests and reports."""


@dataclass(frozen=True)
class BernoulliObservation:
    """Independent Bernoulli observations with a strictly positive mass floor.

    The floor is an explicit numerical clipping of the log density at
    ``min_probability``; it is never used at the exact discrete reference path,
    which handles the closed boundary analytically.  A prediction array is a
    probability array with values in ``[0, 1]``.
    """

    min_probability: float = 1e-12

    prediction_kind = "probability"

    def __post_init__(self) -> None:
        floor = _finite(self.min_probability, "/observation/min_probability")
        if not 0.0 < floor < 0.5:
            _fail("E-NUM-001", "/observation/min_probability", "a floor in (0, 0.5)", floor)

    def clipped(self, prediction: Any) -> np.ndarray:
        """Return prediction probabilities clipped to the declared floor."""

        return np.clip(np.asarray(prediction, dtype=float), self.min_probability, 1.0 - self.min_probability)

    def sample(self, prediction: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        probabilities = self.clipped(prediction)
        return (rng.random(probabilities.shape) < probabilities).astype(float)

    def log_prob(self, observation: np.ndarray, prediction: np.ndarray) -> np.ndarray:
        probabilities = self.clipped(prediction)
        values = np.asarray(observation, dtype=float)
        with np.errstate(divide="ignore"):
            per_observation = (
                values * np.log(probabilities)
                + (1.0 - values) * np.log1p(-probabilities)
            )
        return np.sum(per_observation, axis=-1)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "bernoulli", "min_probability": float(self.min_probability)}


@dataclass(frozen=True)
class GaussianObservation:
    """Independent homoscedastic Gaussian observations ``N(prediction, sigma^2)``."""

    sigma: float = 1.0

    prediction_kind = "mean"

    def __post_init__(self) -> None:
        sigma = _finite(self.sigma, "/observation/sigma")
        if sigma <= 0.0:
            _fail("E-NUM-001", "/observation/sigma", "a positive finite sigma", sigma)

    def sample(self, prediction: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        means = np.asarray(prediction, dtype=float)
        return means + float(self.sigma) * rng.standard_normal(means.shape)

    def log_prob(self, observation: np.ndarray, prediction: np.ndarray) -> np.ndarray:
        sigma = float(self.sigma)
        residual = (np.asarray(observation, dtype=float) - np.asarray(prediction, dtype=float)) / sigma
        per_observation = (
            -0.5 * residual**2
            - math.log(sigma)
            - 0.5 * math.log(2.0 * math.pi)
        )
        return np.sum(per_observation, axis=-1)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "gaussian", "sigma": float(self.sigma)}


# ---------------------------------------------------------------------------
# Design candidate and abstract cost


def abstract_design_cost(
    *,
    arm: str,
    include_control: bool,
    time_points: Sequence[float],
    replicates: int,
    panel: Sequence[str],
) -> float:
    """Return the §7 abstract design cost.

    ``3 * non_control_arms + 2 * arm_time_points + sum_samples(1 + 0.5 *
    readout_channels)``.  The matched control of a non-control design is part of
    the design and is charged too.  Units are abstract; the model is not money
    or bench time.
    """

    arm_name = _text(arm, "/arm")
    times = tuple(time_points)
    channels = tuple(panel)
    if not isinstance(include_control, bool):
        _fail("E-SCHEMA-001", "/include_control", "a boolean", include_control)
    count = _positive_int(replicates, "/replicates")
    if not times or not channels:
        _fail("E-SCHEMA-001", "/design", "non-empty time_points and panel", (len(times), len(channels)))
    is_non_control = arm_name not in CONTROL_ARMS
    n_arms = 1
    if is_non_control and include_control:
        n_arms = 2
    n_arm_time_points = n_arms * len(times)
    n_samples = n_arm_time_points * count
    return float(
        3 * int(is_non_control)
        + 2 * n_arm_time_points
        + n_samples * (1.0 + 0.5 * len(channels))
    )


@dataclass(frozen=True)
class DesignSample:
    """One synthetic sample position in a design, in canonical order."""

    arm: str
    time: float
    replicate: int
    channel: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "time": float(self.time),
            "replicate": int(self.replicate),
            "channel": self.channel,
        }


@dataclass(frozen=True)
class DesignCandidate:
    """One synthetic candidate design ``u``.

    The order of :attr:`samples` is canonical: for each arm of :attr:`arms`, then
    each declared time, then each replicate, then each observed channel.  A
    mechanism adapter must return its prediction vector in this order; the
    synthetic adapters in this module do.
    """

    design_id: str
    arm: str
    time_points: tuple[float, ...]
    replicates: int
    panel: tuple[str, ...]
    include_control: bool = True
    cost: float | None = None

    def __post_init__(self) -> None:
        _text(self.design_id, "/design_id")
        _text(self.arm, "/arm")
        times = tuple(_finite(item, "/time_points") for item in self.time_points)
        if not times:
            _fail("E-SCHEMA-001", "/time_points", "at least one sample time", times)
        if times[0] != 0.0:
            _fail("E-TIME-001", "/time_points/0", "the baseline sample time 0.0", times[0])
        if any(item < 0.0 for item in times):
            _fail("E-TIME-001", "/time_points", "non-negative sample times", times)
        if any(right <= left for left, right in zip(times, times[1:])):
            _fail("E-TIME-001", "/time_points", "strictly increasing unique times", times)
        replicates = _positive_int(self.replicates, "/replicates")
        panel = tuple(_text(item, "/panel") for item in self.panel)
        if not panel:
            _fail("E-SCHEMA-001", "/panel", "at least one observed channel", panel)
        if len(set(panel)) != len(panel):
            _fail("E-SCHEMA-001", "/panel", "unique observed channels", panel)
        if not isinstance(self.include_control, bool):
            _fail("E-SCHEMA-001", "/include_control", "a boolean", self.include_control)
        cost = self.cost
        if cost is None:
            cost = abstract_design_cost(
                arm=self.arm,
                include_control=self.include_control,
                time_points=times,
                replicates=replicates,
                panel=panel,
            )
        cost = _finite(cost, "/cost")
        if cost < 0.0:
            _fail("E-NUM-001", "/cost", "a non-negative finite abstract cost", cost)
        object.__setattr__(self, "time_points", times)
        object.__setattr__(self, "replicates", replicates)
        object.__setattr__(self, "panel", panel)
        object.__setattr__(self, "cost", cost)

    @property
    def arms(self) -> tuple[str, ...]:
        """Arms represented in the design, control first when included."""

        if self.arm in CONTROL_ARMS or not self.include_control:
            return (self.arm,)
        return ("vehicle", self.arm)

    @property
    def n_arm_time_points(self) -> int:
        return len(self.arms) * len(self.time_points)

    @property
    def n_channels(self) -> int:
        return len(self.panel)

    @property
    def n_samples(self) -> int:
        return self.n_arm_time_points * self.replicates

    @property
    def n_observations(self) -> int:
        return self.n_samples * self.n_channels

    @property
    def samples(self) -> tuple[DesignSample, ...]:
        """Canonical sample ordering used by every adapter and observation."""

        return tuple(
            DesignSample(arm=arm, time=time, replicate=replicate, channel=channel)
            for arm in self.arms
            for time in self.time_points
            for replicate in range(self.replicates)
            for channel in self.panel
        )

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "design_id": self.design_id,
            "arm": self.arm,
            "time_points": list(self.time_points),
            "replicates": int(self.replicates),
            "panel": list(self.panel),
            "include_control": bool(self.include_control),
            "cost": float(self.cost),  # type: ignore[arg-type]
        }


def design_grid(
    *,
    arms: Sequence[str],
    time_grids: Sequence[Sequence[float]],
    replicates: Sequence[int],
    panels: Sequence[Sequence[str]],
    include_control: bool | Sequence[bool] = True,
    design_prefix: str = "u",
) -> tuple[DesignCandidate, ...]:
    """Enumerate the Cartesian candidate grid from explicit design axes.

    Cost is *not* filtered here: the report ranks feasible designs and reports
    over-budget candidates separately with their reason, so the same grid can be
    inspected across several budgets.  The full product is bounded by
    :data:`MAX_CANDIDATE_DESIGNS`.
    """

    arm_values = tuple(_text(item, "/arms") for item in arms)
    time_values = tuple(tuple(item) for item in time_grids)
    replicate_values = tuple(_positive_int(item, "/replicates") for item in replicates)
    panel_values = tuple(tuple(item) for item in panels)
    if isinstance(include_control, bool):
        control_values = (include_control,)
    else:
        control_values = tuple(bool(item) for item in include_control)
    if not (arm_values and time_values and replicate_values and panel_values):
        _fail("E-SCHEMA-001", "/design_grid", "non-empty design axes", ())
    count = (
        len(arm_values) * len(time_values) * len(replicate_values)
        * len(panel_values) * len(control_values)
    )
    if count > MAX_CANDIDATE_DESIGNS:
        _fail(
            "E-CAP-001", "/design_grid",
            f"at most {MAX_CANDIDATE_DESIGNS} candidate designs", count,
            remedy="narrow the design axes or split the search into explicit batches",
        )
    candidates: list[DesignCandidate] = []
    index = 0
    for arm in arm_values:
        for times in time_values:
            for replicate in replicate_values:
                for panel in panel_values:
                    for include in control_values:
                        candidates.append(DesignCandidate(
                            design_id=f"{design_prefix}_{index:04d}",
                            arm=arm,
                            time_points=tuple(times),
                            replicates=replicate,
                            panel=tuple(panel),
                            include_control=include,
                        ))
                        index += 1
    return tuple(candidates)


# ---------------------------------------------------------------------------
# Frozen mechanism adapter


class MechanismModel(Protocol):
    """Structural protocol for a frozen candidate mechanism.

    A benchmark adapter may wrap a Stage I-1 model against this protocol without
    importing that package: the design module only needs the frozen parameter
    prior, a vectorised prediction operator and an observation model.  The
    adapter must not fit, simulate a real experiment or mutate its inputs.
    """

    mechanism_id: str
    parameter_prior: ParameterPrior
    observation_model: ObservationModel

    def predict(
        self, parameters: Mapping[str, np.ndarray], design: DesignCandidate,
    ) -> np.ndarray:
        """Return predictions shaped ``batch_shape + (design.n_observations,)``."""

    def model_digest(self) -> str:
        """Return a stable content digest for the report."""


def _normalize_parameters(
    prior: ParameterPrior, parameters: Mapping[str, Any], path: str = "/parameters",
) -> tuple[dict[str, np.ndarray], tuple[int, ...]]:
    """Coerce one parameter batch to a common array shape."""

    if not isinstance(parameters, Mapping):
        _fail("E-SCHEMA-001", path, "a parameter mapping", type(parameters).__name__)
    if set(parameters) != set(prior.names):
        _fail("E-SCHEMA-001", path, f"exactly {prior.names}", tuple(sorted(parameters)))
    arrays: dict[str, np.ndarray] = {}
    batch_shape: tuple[int, ...] | None = None
    for name in prior.names:
        array = np.asarray(parameters[name], dtype=float)
        if not np.all(np.isfinite(array)):
            _fail("E-NUM-001", f"{path}/{name}", "finite parameter values", array)
        if batch_shape is None:
            batch_shape = tuple(array.shape)
        elif tuple(array.shape) != batch_shape:
            _fail(
                "E-SCHEMA-001", f"{path}/{name}",
                f"a parameter batch with shape {batch_shape}", tuple(array.shape),
            )
        arrays[name] = array
    assert batch_shape is not None
    return arrays, batch_shape


@dataclass(frozen=True)
class AnalyticMechanismModel:
    """Frozen adapter for an analytic synthetic mechanism.

    ``prediction_operator`` receives the parameter batch as a mapping of
    ``numpy`` arrays with a common ``batch_shape`` and must return an array of
    shape ``batch_shape + (design.n_observations,)``.  The operator is expected
    to be deterministic and side-effect free; it is a frozen synthetic prediction
    map, not a fit or a simulation of a real experiment.
    """

    mechanism_id: str
    parameter_prior: ParameterPrior
    prediction_operator: Callable[[Mapping[str, np.ndarray], DesignCandidate], Any]
    observation_model: ObservationModel = field(default_factory=BernoulliObservation)
    label: str = ""

    def __post_init__(self) -> None:
        _text(self.mechanism_id, "/mechanism_id")
        if not isinstance(self.parameter_prior, ParameterPrior):
            _fail(
                "E-SCHEMA-001", "/parameter_prior",
                "a ParameterPrior", type(self.parameter_prior).__name__,
            )
        if not callable(self.prediction_operator):
            _fail(
                "E-SCHEMA-001", "/prediction_operator",
                "a callable prediction operator", type(self.prediction_operator).__name__,
            )
        observation = self.observation_model
        for attribute in ("sample", "log_prob", "to_dict"):
            if not callable(getattr(observation, attribute, None)):
                _fail(
                    "E-SCHEMA-001", "/observation_model",
                    f"a frozen observation model with a {attribute} method",
                    type(observation).__name__,
                )
        if getattr(observation, "prediction_kind", None) not in {"probability", "mean"}:
            _fail(
                "E-SCHEMA-001", "/observation_model/prediction_kind",
                "probability or mean", getattr(observation, "prediction_kind", None),
            )
        if not isinstance(self.label, str):
            _fail("E-SCHEMA-001", "/label", "a string label", type(self.label).__name__)

    @property
    def prediction_kind(self) -> str:
        return str(self.observation_model.prediction_kind)

    def predict(
        self, parameters: Mapping[str, np.ndarray], design: DesignCandidate,
    ) -> np.ndarray:
        if not isinstance(design, DesignCandidate):
            _fail("E-SCHEMA-001", "/design", "a DesignCandidate", type(design).__name__)
        arrays, batch_shape = _normalize_parameters(self.parameter_prior, parameters)
        promoted = batch_shape == ()
        if promoted:
            arrays = {name: array.reshape(1) for name, array in arrays.items()}
            batch_shape = (1,)
        prediction = np.asarray(self.prediction_operator(arrays, design), dtype=float)
        expected = batch_shape + (design.n_observations,)
        if prediction.shape == (design.n_observations,) and batch_shape == (1,):
            prediction = prediction.reshape(expected)
        if prediction.shape != expected:
            _fail(
                "E-SCHEMA-001", f"/mechanism/{self.mechanism_id}/prediction",
                f"predictions shaped {expected}", tuple(prediction.shape),
            )
        if not np.all(np.isfinite(prediction)):
            _fail("E-NUM-001", f"/mechanism/{self.mechanism_id}/prediction", "finite predictions", prediction)
        if self.prediction_kind == "probability":
            if np.any(prediction < 0.0) or np.any(prediction > 1.0):
                _fail(
                    "E-NUM-001", f"/mechanism/{self.mechanism_id}/prediction",
                    "Bernoulli probabilities in [0, 1]", prediction,
                )
        return prediction if not promoted else prediction[0]

    def model_digest(self) -> str:
        return stable_digest({
            "mechanism_id": self.mechanism_id,
            "parameter_prior": self.parameter_prior.to_dict(),
            "observation_model": self.observation_model.to_dict(),
            "prediction_operator": _callable_label(self.prediction_operator),
            "label": self.label,
        })

    def describe(self) -> dict[str, Any]:
        return {
            "mechanism_id": self.mechanism_id,
            "label": self.label,
            "parameter_prior": self.parameter_prior.to_dict(),
            "observation_model": self.observation_model.to_dict(),
            "prediction_operator": _callable_label(self.prediction_operator),
            "model_digest": self.model_digest(),
        }


def constant_mechanism(
    mechanism_id: str,
    prediction: float | Sequence[float],
    *,
    observation_model: ObservationModel | None = None,
    parameter_prior: ParameterPrior | None = None,
    label: str = "",
) -> AnalyticMechanismModel:
    """Build a mechanism whose prediction is independent of its parameters.

    This is the minimal adapter used for analytic checks (for example a frozen
    Bernoulli pair ``{0.2, 0.8}``).  A scalar ``prediction`` is broadcast to
    every observation in the design; a sequence must have one entry per
    observation.
    """

    vector = np.atleast_1d(np.asarray(prediction, dtype=float)).reshape(-1)
    prior = parameter_prior if parameter_prior is not None else fixed_prior(offset=0.0)
    observation = observation_model if observation_model is not None else BernoulliObservation()

    def _operator(parameters: Mapping[str, np.ndarray], design: DesignCandidate) -> np.ndarray:
        batch_shape = next(iter(parameters.values())).shape
        values = vector
        if values.size == 1:
            values = np.repeat(values, design.n_observations)
        if values.size != design.n_observations:
            _fail(
                "E-SCHEMA-001", f"/mechanism/{mechanism_id}/prediction",
                f"{design.n_observations} predictions for the design", values.size,
            )
        return np.broadcast_to(values, batch_shape + (design.n_observations,)).copy()

    return AnalyticMechanismModel(
        mechanism_id=mechanism_id,
        parameter_prior=prior,
        prediction_operator=_operator,
        observation_model=observation,
        label=label,
    )


# ---------------------------------------------------------------------------
# Frozen search configuration


@dataclass(frozen=True)
class DesignSearchConfig:
    """Seeds, Monte Carlo sizes, budgets and decision thresholds for a search.

    ``mechanism_weights`` is the frozen ``w_m = P(M = m | D)``.  It is aligned
    with the mechanism tuple passed to the estimator; ``None`` means uniform.
    """

    seed: int = DEFAULT_SEED
    outer_samples: int = DEFAULT_OUTER_SAMPLES
    inner_samples_per_mechanism: int = DEFAULT_INNER_SAMPLES_PER_MECHANISM
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL
    cost_budget: float = DEFAULT_COST_BUDGET
    convergence_stderr_nats: float = DEFAULT_CONVERGENCE_STDERR_NATS
    zero_gain_threshold_nats: float = DEFAULT_ZERO_GAIN_NATS
    tie_threshold_nats: float = DEFAULT_TIE_NATS
    mechanism_weights: tuple[float, ...] | None = None
    estimator: str = "nested_monte_carlo"
    doubling_check: bool = False
    min_outer_samples: int = 64
    min_inner_samples_per_mechanism: int = 8

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, numbers.Integral):
            _fail("E-NUM-001", "/seed", "a non-negative integer seed", self.seed)
        seed = int(self.seed)
        if not 0 <= seed < 2**32:
            _fail("E-NUM-001", "/seed", "a SeedSequence entropy in [0, 2**32)", seed)
        object.__setattr__(self, "seed", seed)
        for name in ("outer_samples", "inner_samples_per_mechanism", "bootstrap_resamples",
                     "min_outer_samples", "min_inner_samples_per_mechanism"):
            object.__setattr__(self, name, _positive_int(getattr(self, name), f"/{name}"))
        if self.min_outer_samples > self.outer_samples:
            _fail("E-NUM-001", "/min_outer_samples", "at most outer_samples", self.min_outer_samples)
        if self.min_inner_samples_per_mechanism > self.inner_samples_per_mechanism:
            _fail(
                "E-NUM-001", "/min_inner_samples_per_mechanism",
                "at most inner_samples_per_mechanism", self.min_inner_samples_per_mechanism,
            )
        for name in ("cost_budget", "convergence_stderr_nats",
                     "zero_gain_threshold_nats", "tie_threshold_nats"):
            value = _finite(getattr(self, name), f"/{name}")
            if name == "cost_budget":
                if value < 0.0:
                    _fail("E-NUM-001", "/cost_budget", "a non-negative cost budget", value)
            elif value <= 0.0:
                _fail("E-NUM-001", f"/{name}", "a positive threshold", value)
            object.__setattr__(self, name, value)
        confidence = _finite(self.confidence_level, "/confidence_level")
        if not 0.0 < confidence < 1.0:
            _fail("E-NUM-001", "/confidence_level", "a level in (0, 1)", confidence)
        object.__setattr__(self, "confidence_level", confidence)
        if self.estimator not in ESTIMATOR_KINDS:
            _fail("E-SCHEMA-001", "/estimator", list(ESTIMATOR_KINDS), self.estimator)
        if not isinstance(self.doubling_check, bool):
            _fail("E-SCHEMA-001", "/doubling_check", "a boolean", self.doubling_check)
        if self.mechanism_weights is not None:
            weights = tuple(self.mechanism_weights)
            object.__setattr__(self, "mechanism_weights", weights)

    def mechanism_weights_for(self, count: int) -> tuple[float, ...]:
        """Return the frozen weights aligned with ``count`` mechanisms."""

        if self.mechanism_weights is None:
            return _normalize_weights(None, count)
        return _normalize_weights(self.mechanism_weights, count)

    def with_counts(self, *, outer_samples: int, inner_samples_per_mechanism: int) -> "DesignSearchConfig":
        """Return a copy with Monte Carlo sizes replaced (used by the doubling check)."""

        return replace(
            self,
            outer_samples=_positive_int(outer_samples, "/outer_samples"),
            inner_samples_per_mechanism=_positive_int(
                inner_samples_per_mechanism, "/inner_samples_per_mechanism",
            ),
            min_outer_samples=min(self.min_outer_samples, _positive_int(outer_samples, "/outer_samples")),
            min_inner_samples_per_mechanism=min(
                self.min_inner_samples_per_mechanism,
                _positive_int(inner_samples_per_mechanism, "/inner_samples_per_mechanism"),
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": int(self.seed),
            "outer_samples": int(self.outer_samples),
            "inner_samples_per_mechanism": int(self.inner_samples_per_mechanism),
            "bootstrap_resamples": int(self.bootstrap_resamples),
            "confidence_level": float(self.confidence_level),
            "cost_budget": float(self.cost_budget),
            "convergence_stderr_nats": float(self.convergence_stderr_nats),
            "zero_gain_threshold_nats": float(self.zero_gain_threshold_nats),
            "tie_threshold_nats": float(self.tie_threshold_nats),
            "mechanism_weights": (
                None if self.mechanism_weights is None else list(self.mechanism_weights)
            ),
            "estimator": self.estimator,
            "doubling_check": bool(self.doubling_check),
            "min_outer_samples": int(self.min_outer_samples),
            "min_inner_samples_per_mechanism": int(self.min_inner_samples_per_mechanism),
        }


# ---------------------------------------------------------------------------
# Frozen design status, score and report


class DesignStatus(str, Enum):
    """Outcome vocabulary for one evaluated design.

    ``DISCRIMINATIVE`` is the passing result.  ``NOT_DISCRIMINATING`` is the
    negative-control result: the EIG estimate is at or below the zero-gain
    threshold and the interval does not separate the mechanisms.
    ``NOT_TESTABLE`` marks designs excluded by the cost budget.  The
    :attr:`test_status` property maps the vocabulary onto :class:`TestStatus`.
    """

    DISCRIMINATIVE = "DISCRIMINATIVE"
    NOT_DISCRIMINATING = "NOT_DISCRIMINATING"
    NOT_TESTABLE = "NOT_TESTABLE"
    NUMERICALLY_UNRESOLVED = "NUMERICALLY_UNRESOLVED"

    @property
    def test_status(self) -> TestStatus:
        """The shared validation-status equivalent of this design status."""

        if self is DesignStatus.DISCRIMINATIVE:
            return TestStatus.PASS
        if self is DesignStatus.NUMERICALLY_UNRESOLVED:
            return TestStatus.NUMERICALLY_UNRESOLVED
        return TestStatus.NOT_TESTABLE


@dataclass(frozen=True)
class DesignScore:
    """EIG evidence for one design ``u`` under the frozen search configuration."""

    design: DesignCandidate
    status: DesignStatus | str
    feasible: bool
    expected_information_gain: float | None
    standard_error: float | None
    ci_low: float | None
    ci_high: float | None
    confidence_level: float
    upper_bound_nats: float
    converged: bool
    nondiscriminating: bool
    outer_samples: int
    inner_samples_per_mechanism: int
    bootstrap_resamples: int
    cost: float
    cost_budget: float
    mechanism_weights: Mapping[str, float]
    diagnostics: Mapping[str, Any]
    infeasible_reason: str | None = None
    rank: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.design, DesignCandidate):
            _fail("E-SCHEMA-001", "/design", "a DesignCandidate", type(self.design).__name__)
        try:
            status = DesignStatus(self.status)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid DesignScore status: {self.status!r}") from exc
        object.__setattr__(self, "status", status)
        if not isinstance(self.feasible, bool):
            _fail("E-SCHEMA-001", "/feasible", "a boolean", self.feasible)
        object.__setattr__(self, "upper_bound_nats", _finite(self.upper_bound_nats, "/upper_bound_nats"))
        object.__setattr__(self, "confidence_level", _finite(self.confidence_level, "/confidence_level"))
        object.__setattr__(self, "cost", _finite(self.cost, "/cost"))
        object.__setattr__(self, "cost_budget", _finite(self.cost_budget, "/cost_budget"))
        for name in ("outer_samples", "inner_samples_per_mechanism", "bootstrap_resamples"):
            object.__setattr__(self, name, _positive_int(getattr(self, name), f"/{name}"))
        if not isinstance(self.converged, bool):
            _fail("E-SCHEMA-001", "/converged", "a boolean", self.converged)
        if not isinstance(self.nondiscriminating, bool):
            _fail("E-SCHEMA-001", "/nondiscriminating", "a boolean", self.nondiscriminating)
        if self.expected_information_gain is None:
            if self.feasible:
                _fail(
                    "E-SCHEMA-001", "/expected_information_gain",
                    "an EIG estimate for a feasible design", None,
                )
            if not self.infeasible_reason:
                _fail("E-SCHEMA-001", "/infeasible_reason", "a reason for an infeasible design", None)
        else:
            estimate = _finite(self.expected_information_gain, "/expected_information_gain")
            if estimate < 0.0:
                _fail("E-NUM-001", "/expected_information_gain", "a non-negative EIG in nats", estimate)
            if estimate > float(self.upper_bound_nats) + 1e-9:
                _fail(
                    "E-NUM-001", "/expected_information_gain",
                    f"EIG at most H(M|D)={self.upper_bound_nats}", estimate,
                )
            object.__setattr__(self, "expected_information_gain", estimate)
            for name in ("standard_error", "ci_low", "ci_high"):
                value = getattr(self, name)
                if value is None:
                    _fail("E-SCHEMA-001", f"/{name}", "a finite interval value", None)
                object.__setattr__(self, name, _finite(value, f"/{name}"))
            if float(self.ci_low) > float(self.ci_high) + 1e-12:  # type: ignore[arg-type]
                _fail("E-NUM-001", "/ci", "ci_low <= ci_high", (self.ci_low, self.ci_high))
        object.__setattr__(self, "mechanism_weights", FrozenMap(dict(self.mechanism_weights)))
        object.__setattr__(self, "diagnostics", FrozenMap(dict(self.diagnostics)))
        if self.rank is not None:
            object.__setattr__(self, "rank", int(self.rank))

    @property
    def design_id(self) -> str:
        return self.design.design_id

    @property
    def test_status(self) -> TestStatus:
        """The shared validation-status equivalent of :attr:`status`."""

        return self.status.test_status  # type: ignore[union-attr]

    @property
    def is_discriminative(self) -> bool:
        return self.status is DesignStatus.DISCRIMINATIVE

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "design": self.design.to_dict(),
            "status": DesignStatus(self.status).value,
            "test_status": self.test_status.value,
            "feasible": bool(self.feasible),
            "expected_information_gain_nats": (
                None if self.expected_information_gain is None
                else float(self.expected_information_gain)
            ),
            "standard_error_nats": None if self.standard_error is None else float(self.standard_error),
            "ci_low_nats": None if self.ci_low is None else float(self.ci_low),
            "ci_high_nats": None if self.ci_high is None else float(self.ci_high),
            "confidence_level": float(self.confidence_level),
            "upper_bound_nats": float(self.upper_bound_nats),
            "converged": bool(self.converged),
            "nondiscriminating": bool(self.nondiscriminating),
            "outer_samples": int(self.outer_samples),
            "inner_samples_per_mechanism": int(self.inner_samples_per_mechanism),
            "bootstrap_resamples": int(self.bootstrap_resamples),
            "cost": float(self.cost),
            "cost_budget": float(self.cost_budget),
            "mechanism_weights": dict(self.mechanism_weights),
            "diagnostics": dict(self.diagnostics),
            "infeasible_reason": self.infeasible_reason,
            "rank": self.rank,
        }
        return _plain_data(payload)


@dataclass(frozen=True)
class DesignReport:
    """Ranked simulation-only active-design report.

    The report contains every evaluated candidate (:attr:`scores`), the feasible
    ranking (:attr:`ranked`), the over-budget designs with their reason
    (:attr:`infeasible`) and the zero-gain negative controls
    (:attr:`negative_controls`).  :attr:`assumptions` records the estimator,
    cost model, prior interpretation, seed policy and the closed claims.
    """

    config: DesignSearchConfig
    mechanism_weights: Mapping[str, float]
    mechanism_digests: Mapping[str, str]
    scores: tuple[DesignScore, ...]
    ranked: tuple[DesignScore, ...]
    infeasible: tuple[DesignScore, ...]
    negative_controls: tuple[DesignScore, ...]
    tie_groups: tuple[tuple[str, ...], ...]
    best_design: DesignScore | None
    status: DesignStatus | str
    assumptions: Mapping[str, Any]
    schema_version: str = DESIGN_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.config, DesignSearchConfig):
            _fail("E-SCHEMA-001", "/config", "a DesignSearchConfig", type(self.config).__name__)
        try:
            status = DesignStatus(self.status)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid DesignReport status: {self.status!r}") from exc
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "mechanism_weights", FrozenMap(dict(self.mechanism_weights)))
        object.__setattr__(self, "mechanism_digests", FrozenMap(dict(self.mechanism_digests)))
        for name in ("scores", "ranked", "infeasible", "negative_controls"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        object.__setattr__(self, "assumptions", FrozenMap(dict(self.assumptions)))
        evaluated_ids = {score.design.design_id for score in self.scores}
        if any(score.design.design_id not in evaluated_ids for score in self.ranked):
            _fail("E-SCHEMA-001", "/ranked", "scores drawn from the evaluated candidate set", ())
        if any(score.feasible for score in self.infeasible):
            _fail("E-SCHEMA-001", "/infeasible", "only over-budget designs", self.infeasible)
        if any(score.feasible for score in self.negative_controls if not score.nondiscriminating):
            _fail("E-SCHEMA-001", "/negative_controls", "non-discriminating feasible designs", ())
        if self.best_design is not None:
            if not self.best_design.is_discriminative:
                _fail("E-SCHEMA-001", "/best_design", "a discriminative design", self.best_design.status)
            if self.best_design.design.design_id not in evaluated_ids:
                _fail("E-SCHEMA-001", "/best_design", "a design from the evaluated set", self.best_design.design_id)
        object.__setattr__(self, "tie_groups", tuple(tuple(group) for group in self.tie_groups))
        _text(self.schema_version, "/schema_version")

    @property
    def n_candidates(self) -> int:
        return len(self.scores)

    @property
    def n_feasible(self) -> int:
        return sum(1 for score in self.scores if score.feasible)

    @property
    def n_discriminative(self) -> int:
        return sum(1 for score in self.scores if score.is_discriminative)

    @property
    def n_nondiscriminating(self) -> int:
        return sum(1 for score in self.scores if score.nondiscriminating)

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "schema_version": self.schema_version,
            "config": self.config.to_dict(),
            "mechanism_weights": dict(self.mechanism_weights),
            "mechanism_digests": dict(self.mechanism_digests),
            "scores": [score.to_dict() for score in self.scores],
            "ranked": [score.design.design_id for score in self.ranked],
            "infeasible": [score.design.design_id for score in self.infeasible],
            "negative_controls": [score.design.design_id for score in self.negative_controls],
            "tie_groups": [list(group) for group in self.tie_groups],
            "best_design": None if self.best_design is None else self.best_design.design.design_id,
            "status": DesignStatus(self.status).value,
            "assumptions": dict(self.assumptions),
        }
        return _plain_data(payload)

    def ranked_ids(self) -> tuple[str, ...]:
        """Design IDs in ranked order."""

        return tuple(score.design.design_id for score in self.ranked)


# ---------------------------------------------------------------------------
# Exact reference helpers


def exact_discrete_mutual_information(
    probabilities: Any, weights: Sequence[float] | None = None,
) -> float:
    """Mutual information of finite outcome distributions, in nats.

    ``probabilities[j, y]`` is ``p_m(Y = y)`` for mechanism ``j``; each row must
    sum to one.  ``weights`` is the prior ``w_m`` (uniform when omitted).  Zero
    outcome probabilities contribute zero by the convention ``0 log 0 = 0``.
    """

    array = np.asarray(probabilities, dtype=float)
    if array.ndim != 2:
        _fail("E-SCHEMA-001", "/probabilities", "a (mechanisms, outcomes) matrix", tuple(array.shape))
    n_models, n_outcomes = array.shape
    if n_models < 1 or n_outcomes < 1:
        _fail("E-SCHEMA-001", "/probabilities", "a non-empty matrix", tuple(array.shape))
    if not np.all(np.isfinite(array)):
        _fail("E-NUM-001", "/probabilities", "finite probabilities", array)
    if np.any(array < 0.0):
        _fail("E-NUM-001", "/probabilities", "nonnegative probabilities", array)
    row_totals = array.sum(axis=1)
    if not np.allclose(row_totals, 1.0, rtol=1e-9, atol=1e-9):
        _fail("E-NUM-001", "/probabilities", "rows summing to 1", row_totals)
    normalized = np.asarray(_normalize_weights(weights, n_models), dtype=float)
    marginal = normalized @ array
    total = 0.0
    for index in range(n_models):
        row = array[index]
        mask = (row > 0.0) & (marginal > 0.0)
        total += normalized[index] * float(np.sum(row[mask] * np.log(row[mask] / marginal[mask])))
    return float(total)


def gaussian_location_mutual_information(
    means: Sequence[float], sigma: float = 1.0, weights: Sequence[float] | None = None,
) -> float:
    """Mutual information between the mechanism and a Gaussian location sample.

    Each mechanism predicts ``Y ~ N(mean_m, sigma^2)`` with a shared ``sigma``;
    the exact value is computed by 200-node Gauss-Hermite quadrature.  This is
    the analytic reference for the Gaussian estimator tests.
    """

    values = tuple(_finite(item, "/means") for item in means)
    if not values:
        _fail("E-SCHEMA-001", "/means", "at least one Gaussian mean", values)
    scale = _finite(sigma, "/sigma")
    if scale <= 0.0:
        _fail("E-NUM-001", "/sigma", "a positive finite sigma", scale)
    normalized = np.asarray(_normalize_weights(weights, len(values)), dtype=float)
    means_array = np.asarray(values, dtype=float)
    nodes, node_weights = np.polynomial.hermite.hermgauss(200)
    quadrature_weights = node_weights / math.sqrt(math.pi)
    log_normaliser = -math.log(scale) - 0.5 * math.log(2.0 * math.pi)
    total = 0.0
    for mechanism in range(len(values)):
        samples = means_array[mechanism] + math.sqrt(2.0) * scale * nodes
        own = log_normaliser - 0.5 * ((samples - means_array[mechanism]) / scale) ** 2
        components = (
            np.log(normalized)[:, None]
            + log_normaliser
            - 0.5 * ((samples[None, :] - means_array[:, None]) / scale) ** 2
        )
        mixture = _logsumexp(components, axis=0)
        total += float(normalized[mechanism]) * float(
            np.sum(quadrature_weights * (own - mixture))
        )
    return max(total, 0.0)


def _require_bernoulli(model: Any) -> BernoulliObservation:
    observation = getattr(model, "observation_model", None)
    if not isinstance(observation, BernoulliObservation):
        _fail(
            "E-CAP-001", "/observation_model",
            "a BernoulliObservation for the exact discrete reference",
            type(observation).__name__,
            remedy="use the nested Monte Carlo estimator for non-Bernoulli observations",
        )
    return observation


def _outcome_bit_matrix(observation_count: int) -> np.ndarray:
    """All binary outcome vectors of length ``observation_count``, shape ``(2**n, n)``."""

    indices = np.arange(2 ** observation_count, dtype=np.int64)
    return ((indices[:, None] >> np.arange(observation_count)[None, :]) & 1).astype(float)


def exact_design_information_gain(
    models: Sequence[Any],
    design: DesignCandidate,
    weights: Sequence[float] | None = None,
    *,
    max_outcomes: int = MAX_EXACT_OUTCOMES,
) -> float:
    """Exact ``I(M; Y | u, D)`` for a finite Bernoulli design, in nats.

    The exact value enumerates the joint outcome vector and the finite parameter
    grid of every mechanism, so it stays honest about the shared-parameter
    dependence between samples: the mutual information is *not* the sum of
    per-sample values.  The outcome space is bounded by ``max_outcomes``; a
    continuous prior is rejected because it requires the nested Monte Carlo
    estimator.
    """

    model_tuple = _normalize_models(models)
    if not isinstance(design, DesignCandidate):
        _fail("E-SCHEMA-001", "/design", "a DesignCandidate", type(design).__name__)
    prior_weights = _normalize_weights(weights, len(model_tuple))
    observation_count = design.n_observations
    limit = _positive_int(max_outcomes, "/max_outcomes")
    if 2 ** observation_count > limit:
        _fail(
            "E-CAP-001", "/design/n_observations",
            f"at most {int(math.log2(limit))} binary observations for exact enumeration",
            observation_count,
            remedy="use the nested Monte Carlo estimator or reduce arms/times/replicates/channels",
        )
    grids: list[tuple[tuple[dict[str, float], ...], tuple[float, ...]]] = []
    observations: list[BernoulliObservation] = []
    for model in model_tuple:
        grid = model.parameter_prior.discrete_grid()
        if grid is None:
            _fail(
                "E-CAP-001", "/parameter_prior",
                "a discrete or fixed parameter prior for the exact reference",
                type(model.parameter_prior).__name__,
                remedy="the nested Monte Carlo estimator integrates continuous priors",
            )
        if 2 ** observation_count * len(grid[0]) > limit * 16:
            _fail(
                "E-CAP-001", "/parameter_prior",
                "a finite grid small enough for exact enumeration",
                len(grid[0]),
                remedy="reduce the discrete prior grid or use nested Monte Carlo",
            )
        grids.append(grid)
        observations.append(_require_bernoulli(model))

    outcomes = _outcome_bit_matrix(observation_count)
    log_weights = np.log(np.asarray(prior_weights, dtype=float))
    log_model_densities = np.empty((len(model_tuple), outcomes.shape[0]))
    for index, model in enumerate(model_tuple):
        points, point_weights = grids[index]
        log_joint_terms = np.empty((outcomes.shape[0], len(points)))
        for position, point in enumerate(points):
            probabilities = observations[index].clipped(model.predict(point, design))
            log_probability = np.log(probabilities)
            log_complement = np.log1p(-probabilities)
            log_joint_terms[:, position] = (
                outcomes @ log_probability + (1.0 - outcomes) @ log_complement
            )
        log_model_densities[index] = _logsumexp(
            log_joint_terms + np.log(np.asarray(point_weights, dtype=float))[None, :], axis=1,
        )
    log_mixture = _logsumexp(
        log_model_densities + log_weights[:, None], axis=0,
    )
    total = 0.0
    for index in range(len(model_tuple)):
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = np.exp(log_model_densities[index]) * (
                log_model_densities[index] - log_mixture
            )
        total += float(prior_weights[index]) * float(np.sum(terms[np.isfinite(terms)]))
    return max(total, 0.0)


# ---------------------------------------------------------------------------
# Mechanism validation shared by estimation and exact enumeration


def _normalize_models(models: Sequence[Any]) -> tuple[Any, ...]:
    """Validate the frozen mechanism sequence used by a design search."""

    try:
        model_tuple = tuple(models)
    except TypeError:
        _fail("E-SCHEMA-001", "/mechanisms", "a sequence of mechanisms", type(models).__name__)
    if len(model_tuple) < 2:
        _fail("E-SCHEMA-001", "/mechanisms", "at least two candidate mechanisms", len(model_tuple))
    identifiers: list[str] = []
    for model in model_tuple:
        identifier = getattr(model, "mechanism_id", None)
        _text(identifier, "/mechanism_id")
        identifiers.append(identifier)
        prior = getattr(model, "parameter_prior", None)
        if not isinstance(prior, ParameterPrior):
            _fail(
                "E-SCHEMA-001", "/parameter_prior",
                "a ParameterPrior", type(prior).__name__,
            )
        if not callable(getattr(model, "predict", None)):
            _fail("E-SCHEMA-001", "/mechanism", "a predict method", type(model).__name__)
        observation = getattr(model, "observation_model", None)
        if not callable(getattr(observation, "sample", None)) or not callable(
            getattr(observation, "log_prob", None)
        ):
            _fail(
                "E-SCHEMA-001", "/observation_model",
                "a frozen observation model with sample/log_prob",
                type(observation).__name__,
            )
    if len(set(identifiers)) != len(identifiers):
        _fail("E-SCHEMA-001", "/mechanisms", "unique mechanism IDs", identifiers)
    return model_tuple


def _predict_batch(
    model: Any, parameters: Mapping[str, np.ndarray], design: DesignCandidate,
    expected_batch: tuple[int, ...],
) -> np.ndarray:
    """Call an adapter and validate the prediction shape contract."""

    prediction = np.asarray(model.predict(parameters, design), dtype=float)
    expected = tuple(expected_batch) + (design.n_observations,)
    if prediction.shape == (design.n_observations,) and tuple(expected_batch) == (1,):
        prediction = prediction.reshape(expected)
    if prediction.shape != expected:
        _fail(
            "E-SCHEMA-001", f"/mechanism/{model.mechanism_id}/prediction",
            f"predictions shaped {expected}", tuple(prediction.shape),
        )
    if not np.all(np.isfinite(prediction)):
        _fail(
            "E-NUM-001", f"/mechanism/{model.mechanism_id}/prediction",
            "finite predictions", prediction,
        )
    return prediction


# ---------------------------------------------------------------------------
# Nested Monte Carlo EIG estimator


def _design_seed_sequence(seed: int, design: DesignCandidate) -> np.random.SeedSequence:
    """Per-design root SeedSequence: root seed plus four digest words."""

    digest = design.digest
    words = [int(digest[offset:offset + 8], 16) for offset in range(0, 32, 8)]
    return np.random.SeedSequence([int(seed), *words])


def _generate_outer_draws(
    models: tuple[Any, ...], design: DesignCandidate, weights: np.ndarray,
    outer_samples: int, rng_outer: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw ``(m, theta, Y)`` for every outer sample; return index and observations."""

    count = int(outer_samples)
    n_models = len(models)
    outer_parameters = [model.parameter_prior.sample(rng_outer, count) for model in models]
    outer_predictions = [
        _predict_batch(model, parameters, design, (count,))
        for model, parameters in zip(models, outer_parameters)
    ]
    mechanism_index = rng_outer.choice(n_models, size=count, p=weights).astype(np.int64)
    observations = np.empty((count, design.n_observations), dtype=float)
    for index, model in enumerate(models):
        rows = np.flatnonzero(mechanism_index == index)
        if rows.size == 0:
            continue
        sample = model.observation_model.sample(outer_predictions[index][rows], rng_outer)
        sampled = np.asarray(sample, dtype=float)
        expected = (rows.size, design.n_observations)
        if sampled.shape != expected:
            _fail(
                "E-SCHEMA-001", f"/mechanism/{model.mechanism_id}/observation_sample",
                f"observations shaped {expected}", tuple(sampled.shape),
            )
        observations[rows] = sampled
    return mechanism_index, observations


def _inner_log_densities(
    models: tuple[Any, ...], design: DesignCandidate,
    observations: np.ndarray, inner_samples: int, rng_inner: np.random.Generator,
) -> np.ndarray:
    """Return ``(outer_samples, mechanisms)`` inner Monte Carlo log densities."""

    count = observations.shape[0]
    n_models = len(models)
    observation_count = design.n_observations
    block = max(1, min(count, 262_144 // max(1, int(inner_samples) * max(1, observation_count))))
    log_densities = np.empty((count, n_models), dtype=float)
    for index, model in enumerate(models):
        for start in range(0, count, block):
            stop = min(count, start + block)
            rows = stop - start
            parameters = model.parameter_prior.sample(rng_inner, rows * int(inner_samples))
            batched = {
                name: values.reshape((rows, int(inner_samples)))
                for name, values in parameters.items()
            }
            predictions = _predict_batch(model, batched, design, (rows, int(inner_samples)))
            log_probability = np.asarray(
                model.observation_model.log_prob(observations[start:stop, None, :], predictions),
                dtype=float,
            )
            expected = (rows, int(inner_samples))
            if log_probability.shape != expected:
                _fail(
                    "E-SCHEMA-001", f"/mechanism/{model.mechanism_id}/observation_log_prob",
                    f"log densities shaped {expected}", tuple(log_probability.shape),
                )
            log_densities[start:stop, index] = _logmeanexp(log_probability, axis=1)
    return log_densities


def _bootstrap_interval(
    contributions: np.ndarray, rng: np.random.Generator,
    resamples: int, confidence: float,
) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean of the contributions."""

    count = contributions.shape[0]
    indices = rng.integers(0, count, size=(int(resamples), count))
    means = np.mean(contributions[indices], axis=1)
    tail = 0.5 * (1.0 - float(confidence))
    low, high = np.quantile(means, [tail, 1.0 - tail])
    return float(low), float(high)


def _run_nested_monte_carlo(
    models: tuple[Any, ...], design: DesignCandidate, weights: np.ndarray,
    *, seed: int, outer_samples: int, inner_samples: int,
    bootstrap_resamples: int, confidence_level: float,
    doubling_check: bool,
) -> dict[str, Any]:
    """Run the nested estimator and return its raw evidence dictionary."""

    root = _design_seed_sequence(seed, design)
    outer_sequence, inner_sequence, bootstrap_sequence = root.spawn(3)
    rng_outer = np.random.Generator(np.random.PCG64(outer_sequence))
    rng_inner = np.random.Generator(np.random.PCG64(inner_sequence))
    rng_bootstrap = np.random.Generator(np.random.PCG64(bootstrap_sequence))

    mechanism_index, observations = _generate_outer_draws(
        models, design, weights, outer_samples, rng_outer,
    )
    log_densities = _inner_log_densities(
        models, design, observations, inner_samples, rng_inner,
    )
    log_mixture = _logsumexp(
        log_densities + np.log(weights)[None, :], axis=1,
    )
    contributions = log_densities[np.arange(outer_samples), mechanism_index] - log_mixture
    if not np.all(np.isfinite(contributions)):
        raise FloatingPointError("nested Monte Carlo produced non-finite EIG contributions")
    raw_estimate = float(np.mean(contributions))
    standard_error = (
        float(np.std(contributions, ddof=1) / math.sqrt(outer_samples))
        if outer_samples > 1 else float("nan")
    )
    ci_low, ci_high = _bootstrap_interval(
        contributions, rng_bootstrap, bootstrap_resamples, confidence_level,
    )
    diagnostics: dict[str, Any] = {
        "estimator": "nested_monte_carlo_posterior_predictive",
        "raw_eig_estimate_nats": raw_estimate,
        "standard_error_nats": standard_error,
        "ci_low_nats": ci_low,
        "ci_high_nats": ci_high,
        "mean_log_p_model": float(np.mean(log_densities[np.arange(outer_samples), mechanism_index])),
        "mean_log_p_mixture": float(np.mean(log_mixture)),
        "outer_samples": int(outer_samples),
        "inner_samples_per_mechanism": int(inner_samples),
        "bootstrap_resamples": int(bootstrap_resamples),
        "seed_entropy": list(_design_seed_sequence(seed, design).entropy),
        "stream_children": {"outer": 0, "inner": 1, "bootstrap": 2},
        "random_seed_policy": {
            "algorithm": "PCG64",
            "seed_sequence": "numpy.SeedSequence",
            "per_design": "SeedSequence([root_seed, *four_words_of_design_digest])",
            "streams": "spawn: 0 outer (m, theta, Y), 1 inner theta', 2 bootstrap",
        },
        "doubling_check": bool(doubling_check),
    }
    if doubling_check:
        doubled_outer = 2 * int(outer_samples)
        doubled_inner = 2 * int(inner_samples)
        doubled_evidence = _run_nested_monte_carlo(
            models, design, weights,
            seed=seed,
            outer_samples=doubled_outer,
            inner_samples=doubled_inner,
            bootstrap_resamples=bootstrap_resamples,
            confidence_level=confidence_level,
            doubling_check=False,
        )
        diagnostics["doubling_delta_nats"] = (
            float(doubled_evidence["raw_eig_estimate_nats"]) - raw_estimate
        )
        diagnostics["doubled_outer_samples"] = doubled_outer
        diagnostics["doubled_inner_samples_per_mechanism"] = doubled_inner
    return diagnostics


def _classify_design(
    *, estimate: float, ci_low: float, ci_high: float, converged: bool,
    config: DesignSearchConfig,
) -> DesignStatus:
    if not converged:
        return DesignStatus.NUMERICALLY_UNRESOLVED
    threshold = float(config.zero_gain_threshold_nats)
    if ci_high <= threshold:
        return DesignStatus.NOT_DISCRIMINATING
    if estimate <= threshold and ci_low <= 0.0:
        return DesignStatus.NOT_DISCRIMINATING
    return DesignStatus.DISCRIMINATIVE


def _score(
    *,
    design: DesignCandidate,
    config: DesignSearchConfig,
    weights: tuple[float, ...],
    mechanism_ids: tuple[str, ...],
    status: DesignStatus,
    feasible: bool,
    estimate: float | None,
    standard_error: float | None,
    ci_low: float | None,
    ci_high: float | None,
    upper_bound: float,
    converged: bool,
    diagnostics: Mapping[str, Any],
    infeasible_reason: str | None = None,
) -> DesignScore:
    nondiscriminating = bool(
        feasible and status is DesignStatus.NOT_DISCRIMINATING
    )
    return DesignScore(
        design=design,
        status=status,
        feasible=feasible,
        expected_information_gain=estimate,
        standard_error=standard_error,
        ci_low=ci_low,
        ci_high=ci_high,
        confidence_level=float(config.confidence_level),
        upper_bound_nats=upper_bound,
        converged=converged,
        nondiscriminating=nondiscriminating,
        outer_samples=int(config.outer_samples),
        inner_samples_per_mechanism=int(config.inner_samples_per_mechanism),
        bootstrap_resamples=int(config.bootstrap_resamples),
        cost=float(design.cost),
        cost_budget=float(config.cost_budget),
        mechanism_weights=dict(zip(mechanism_ids, weights)),
        diagnostics=dict(diagnostics),
        infeasible_reason=infeasible_reason,
    )


def _infeasible_score(
    *, design: DesignCandidate, config: DesignSearchConfig,
    weights: tuple[float, ...], mechanism_ids: tuple[str, ...], upper_bound: float,
) -> DesignScore:
    reason = (
        f"abstract cost {float(design.cost):.3f} exceeds the budget "
        f"{float(config.cost_budget):.3f}"
    )
    return _score(
        design=design,
        config=config,
        weights=weights,
        mechanism_ids=mechanism_ids,
        status=DesignStatus.NOT_TESTABLE,
        feasible=False,
        estimate=None,
        standard_error=None,
        ci_low=None,
        ci_high=None,
        upper_bound=upper_bound,
        converged=False,
        diagnostics={
            "estimator": config.estimator,
            "evaluated": False,
            "cost_breakdown": {
                "cost": float(design.cost),
                "budget": float(config.cost_budget),
                "over_budget": float(design.cost) - float(config.cost_budget),
            },
        },
        infeasible_reason=reason,
    )


def estimate_expected_information_gain(
    models: Sequence[Any],
    design: DesignCandidate,
    config: DesignSearchConfig | None = None,
) -> DesignScore:
    """Estimate ``I(M; Y | u, D)`` for one design and classify the result.

    The design is first filtered by the abstract cost budget.  Feasible designs
    are evaluated with the configured estimator; the score reports the EIG in
    nats, its standard error, a bootstrap percentile interval, the frozen
    convergence flag and a ``NUMERICALLY_UNRESOLVED``/``NOT_DISCRIMINATING``/
    ``DISCRIMINATIVE`` classification.  Nothing is executed outside the process:
    the only inputs are the frozen models, the frozen prior and the design.
    """

    search_config = config if config is not None else DesignSearchConfig()
    if not isinstance(search_config, DesignSearchConfig):
        _fail("E-SCHEMA-001", "/config", "a DesignSearchConfig", type(search_config).__name__)
    model_tuple = _normalize_models(models)
    if not isinstance(design, DesignCandidate):
        _fail("E-SCHEMA-001", "/design", "a DesignCandidate", type(design).__name__)
    weights = np.asarray(search_config.mechanism_weights_for(len(model_tuple)), dtype=float)
    mechanism_ids = tuple(model.mechanism_id for model in model_tuple)
    upper_bound = float(-math.fsum(weight * math.log(weight) for weight in weights))
    if float(design.cost) > float(search_config.cost_budget):
        return _infeasible_score(
            design=design, config=search_config, weights=tuple(weights),
            mechanism_ids=mechanism_ids, upper_bound=upper_bound,
        )

    if search_config.estimator == "exact_discrete":
        exact = exact_design_information_gain(
            model_tuple, design, tuple(weights),
        )
        estimate = min(max(exact, 0.0), upper_bound)
        diagnostics = {
            "estimator": "exact_discrete_grid",
            "exact_eig_nats": float(exact),
            "observation_count": int(design.n_observations),
            "outer_samples": int(search_config.outer_samples),
            "inner_samples_per_mechanism": int(search_config.inner_samples_per_mechanism),
            "bootstrap_resamples": 0,
            "random_seed_policy": "unused_by_exact_discrete_grid",
        }
        converged = True
        standard_error = 0.0
        ci_low = ci_high = estimate
    else:
        evidence = _run_nested_monte_carlo(
            model_tuple, design, weights,
            seed=int(search_config.seed),
            outer_samples=int(search_config.outer_samples),
            inner_samples=int(search_config.inner_samples_per_mechanism),
            bootstrap_resamples=int(search_config.bootstrap_resamples),
            confidence_level=float(search_config.confidence_level),
            doubling_check=bool(search_config.doubling_check),
        )
        raw_estimate = float(evidence["raw_eig_estimate_nats"])
        standard_error = float(evidence["standard_error_nats"])
        ci_low = float(evidence["ci_low_nats"])
        ci_high = float(evidence["ci_high_nats"])
        converged = bool(
            math.isfinite(standard_error)
            and standard_error <= float(search_config.convergence_stderr_nats)
            and int(search_config.outer_samples) >= int(search_config.min_outer_samples)
            and int(search_config.inner_samples_per_mechanism)
            >= int(search_config.min_inner_samples_per_mechanism)
        )
        if "doubling_delta_nats" in evidence:
            converged = converged and abs(float(evidence["doubling_delta_nats"])) <= float(
                search_config.convergence_stderr_nats
            )
        bound_violation = raw_estimate > upper_bound + max(3.0 * standard_error, 1e-9)
        if bound_violation:
            converged = False
            evidence["bound_violation_nats"] = raw_estimate - upper_bound
        diagnostics = evidence
        diagnostics["clipped_negative"] = bool(raw_estimate < 0.0)
        diagnostics["clipped_to_bound"] = bool(raw_estimate > upper_bound)
        estimate = min(max(raw_estimate, 0.0), upper_bound)
    status = _classify_design(
        estimate=estimate, ci_low=ci_low, ci_high=ci_high,
        converged=converged, config=search_config,
    )
    return _score(
        design=design,
        config=search_config,
        weights=tuple(weights),
        mechanism_ids=mechanism_ids,
        status=status,
        feasible=True,
        estimate=estimate,
        standard_error=standard_error,
        ci_low=ci_low,
        ci_high=ci_high,
        upper_bound=upper_bound,
        converged=converged,
        diagnostics=diagnostics,
    )


# ---------------------------------------------------------------------------
# Ranking and report assembly


def _tie_grouped_ranking(
    scores: Sequence[DesignScore], config: DesignSearchConfig,
) -> tuple[tuple[DesignScore, ...], tuple[tuple[str, ...], ...]]:
    """Sort feasible scores by EIG; tie groups break on cost then design ID."""

    threshold = float(config.tie_threshold_nats)
    ordered = sorted(
        (score for score in scores if score.feasible),
        key=lambda score: (
            -float(score.expected_information_gain),  # type: ignore[arg-type]
            float(score.cost),
            score.design.design_id,
        ),
    )
    groups: list[list[DesignScore]] = []
    for score in ordered:
        if groups and abs(
            float(score.expected_information_gain)
            - float(groups[-1][0].expected_information_gain)  # type: ignore[arg-type]
        ) < threshold:
            groups[-1].append(score)
        else:
            groups.append([score])
    ranked: list[DesignScore] = []
    tie_groups: list[tuple[str, ...]] = []
    for group in groups:
        group_sorted = sorted(
            group, key=lambda item: (float(item.cost), item.design.design_id),
        )
        tie_groups.append(tuple(item.design.design_id for item in group_sorted))
        ranked.extend(group_sorted)
    return tuple(ranked), tuple(tie_groups)


def _report_assumptions(
    *, config: DesignSearchConfig, model_tuple: tuple[Any, ...],
    mechanism_ids: tuple[str, ...], weights: np.ndarray,
) -> dict[str, Any]:
    return {
        "scope": "synthetic_active_design_simulation_only",
        "target": "u* = argmax_{u, cost(u) <= B} I(M; Y | u, D), EIG in nats",
        "eig_definition": (
            "I(M;Y|u,D) = sum_m w_m E_{Y~p_m}[log p_m(Y|u,D) - log p(Y|u,D)]; "
            "p(y|u,D) = sum_m w_m integral p(y|m,theta,u) p(theta|m,D) dtheta"
        ),
        "estimator": config.estimator,
        "outer_sampling": "(m, theta) ~ w_m p(theta|m,D); Y ~ p(Y|m,theta,u)",
        "inner_sampling": (
            "theta' ~ p(theta|m,D); log p_m(Y|u,D) ~ log mean_k p(Y|m,theta'_k,u)"
        ),
        "mixture_rule": "log-sum-exp over mechanism weights",
        "prior_interpretation": (
            "the prior p(theta|m,D) is frozen input from the discovery stage; "
            "this module does not fit models or update posteriors"
        ),
        "parameter_prior_summary": {
            model.mechanism_id: model.parameter_prior.to_dict() for model in model_tuple
        },
        "observation_summary": {
            model.mechanism_id: model.observation_model.to_dict() for model in model_tuple
        },
        "mechanism_weights": dict(zip(mechanism_ids, (float(item) for item in weights))),
        "upper_bound_nats": float(-math.fsum(float(item) * math.log(float(item)) for item in weights)),
        "cost_model": dict(COST_MODEL),
        "cost_budget": float(config.cost_budget),
        "convergence_stderr_nats": float(config.convergence_stderr_nats),
        "zero_gain_threshold_nats": float(config.zero_gain_threshold_nats),
        "tie_threshold_nats": float(config.tie_threshold_nats),
        "seed": int(config.seed),
        "random_seed_policy": {
            "algorithm": "PCG64",
            "seed_sequence": "numpy.SeedSequence",
            "per_design": "SeedSequence([root_seed, *four_words_of_design_digest])",
            "streams": "spawn: 0 outer, 1 inner, 2 bootstrap",
        },
        "bias_note": (
            "the nested plug-in estimator is biased for finite inner samples and the "
            "bootstrap interval covers the outer Monte Carlo error of the "
            "per-observation contributions; enable doubling_check to probe the "
            "outer/inner count sensitivity"
        ),
        "real_experiment_executed": False,
        "real_measured_data_used": False,
        "model_fitting_executed": False,
        "network_used": False,
        "device_connected": False,
        "disabled_claims": list(DISABLED_CLAIMS),
    }


def search_designs(
    models: Sequence[Any],
    candidates: Sequence[DesignCandidate],
    config: DesignSearchConfig | None = None,
) -> DesignReport:
    """Rank the candidate designs by expected information gain.

    Every candidate is evaluated unless it exceeds the abstract cost budget:
    over-budget designs are reported in :attr:`DesignReport.infeasible` with
    their reason instead of being silently dropped.  Feasible designs are ranked
    by EIG with the frozen tie rule (EIG differences below the tie threshold are
    grouped and ordered by cost).  The report is simulation-only and closes the
    real-execution/mechanism claims listed in :data:`DISABLED_CLAIMS`.
    """

    search_config = config if config is not None else DesignSearchConfig()
    if not isinstance(search_config, DesignSearchConfig):
        _fail("E-SCHEMA-001", "/config", "a DesignSearchConfig", type(search_config).__name__)
    model_tuple = _normalize_models(models)
    weights = np.asarray(search_config.mechanism_weights_for(len(model_tuple)), dtype=float)
    mechanism_ids = tuple(model.mechanism_id for model in model_tuple)
    try:
        candidate_tuple = tuple(candidates)
    except TypeError:
        _fail("E-SCHEMA-001", "/candidates", "a sequence of DesignCandidate", type(candidates).__name__)
    if not candidate_tuple:
        _fail("E-SCHEMA-001", "/candidates", "at least one candidate design", candidate_tuple)
    if any(not isinstance(candidate, DesignCandidate) for candidate in candidate_tuple):
        _fail("E-SCHEMA-001", "/candidates", "DesignCandidate objects", ())
    if len(candidate_tuple) > MAX_CANDIDATE_DESIGNS:
        _fail(
            "E-CAP-001", "/candidates",
            f"at most {MAX_CANDIDATE_DESIGNS} candidate designs", len(candidate_tuple),
        )
    identifiers = [candidate.design_id for candidate in candidate_tuple]
    if len(set(identifiers)) != len(identifiers):
        _fail("E-SCHEMA-001", "/candidates", "unique design IDs", identifiers)

    scores = tuple(
        estimate_expected_information_gain(model_tuple, design, search_config)
        for design in candidate_tuple
    )
    ranked, tie_groups = _tie_grouped_ranking(scores, search_config)
    ranked_with_rank = tuple(
        replace(score, rank=position) if score.rank is None else score
        for position, score in enumerate(ranked)
    )
    infeasible = tuple(score for score in scores if not score.feasible)
    negative_controls = tuple(
        score for score in ranked_with_rank if score.nondiscriminating
    )
    best_design = next(
        (score for score in ranked_with_rank if score.is_discriminative), None,
    )
    feasible_scores = [score for score in scores if score.feasible]
    if best_design is not None:
        report_status = DesignStatus.DISCRIMINATIVE
    elif feasible_scores and all(
        score.status is DesignStatus.NUMERICALLY_UNRESOLVED for score in feasible_scores
    ):
        report_status = DesignStatus.NUMERICALLY_UNRESOLVED
    else:
        report_status = DesignStatus.NOT_TESTABLE
    assumptions = _report_assumptions(
        config=search_config, model_tuple=model_tuple,
        mechanism_ids=mechanism_ids, weights=weights,
    )
    assumptions["n_candidates"] = len(candidate_tuple)
    assumptions["n_feasible"] = len(feasible_scores)
    assumptions["n_infeasible"] = len(infeasible)
    assumptions["n_negative_controls"] = len(negative_controls)
    return DesignReport(
        config=search_config,
        mechanism_weights=dict(zip(mechanism_ids, (float(item) for item in weights))),
        mechanism_digests={
            model.mechanism_id: (
                model.model_digest() if callable(getattr(model, "model_digest", None))
                else stable_digest({
                    "mechanism_id": model.mechanism_id,
                    "parameter_prior": model.parameter_prior.to_dict(),
                })
            )
            for model in model_tuple
        },
        scores=scores,
        ranked=ranked_with_rank,
        infeasible=infeasible,
        negative_controls=negative_controls,
        tie_groups=tie_groups,
        best_design=best_design,
        status=report_status,
        assumptions=assumptions,
    )


# ---------------------------------------------------------------------------
# Self-contained synthetic M1/M2 example


SYNTHETIC_ARMS = ("vehicle", "A-KO", "B-KO", "C-KO", "B-drug", "input-step")
"""Abstract intervention arms of the synthetic design example."""

SYNTHETIC_DISCRIMINATING_ARM = "C-KO"
"""The synthetic arm whose readout separates the two feedback mechanisms."""

SYNTHETIC_CHANNELS = ("A", "B", "C", "A+B")
"""Abstract observed channels of the synthetic example.

``A+B`` is the declared lumped observable: it carries no feedback readout, so a
``(A+B,)`` panel is the merged-observable negative control from §7 even though
the synthetic readout does not model the physical pooling.
"""


def _synthetic_signatures(design: DesignCandidate, timescale: float) -> np.ndarray:
    """Mechanism-shared response signature before the uncertain effect scale.

    The synthetic readout is ``p(response = 1) = sigmoid(effect * scale * g(t))``
    on channel ``B`` of the discriminating arm, where ``g(t) = 1 - exp(-t /
    timescale)``.  Channels ``A`` and ``C`` are declared non-informative
    reporters (probability 0.5 for both mechanisms); that is what makes the
    ``A``/``C`` panel a declared negative control.  The convention is synthetic
    only: ``M1`` and ``M2`` carry opposite feedback signs, not measured biology.
    """

    signatures = np.zeros(design.n_observations, dtype=float)
    for position, sample in enumerate(design.samples):
        if sample.channel != "B":
            continue
        if sample.arm in CONTROL_ARMS:
            continue
        if sample.arm != SYNTHETIC_DISCRIMINATING_ARM:
            continue
        signatures[position] = 1.0 - math.exp(-float(sample.time) / float(timescale))
    return signatures


def synthetic_feedback_models(
    *,
    parameter_support: Sequence[float] = (0.5, 1.0),
    parameter_probabilities: Sequence[float] | None = None,
    effect_size: float = 2.0,
    response_timescale: float = 2.0,
) -> tuple[AnalyticMechanismModel, AnalyticMechanismModel]:
    """Return the self-contained synthetic M1/M2 mechanism pair.

    ``M1`` predicts the elevated ``B`` readout in the discriminating arm and
    ``M2`` predicts the reduced readout, with a shared uncertain effect scale
    ``theta``.  The prior over ``theta`` is the discrete support
    ``parameter_support``; a single support value makes the prior a point mass.
    The exact reference enumerates the finite joint parameter grid and outcome
    vector for small designs; larger designs use the nested Monte Carlo
    estimator.
    """

    support = tuple(_finite(item, "/parameter_support") for item in parameter_support)
    if not support:
        _fail("E-SCHEMA-001", "/parameter_support", "a non-empty parameter support", support)
    effect = _finite(effect_size, "/effect_size")
    if effect <= 0.0:
        _fail("E-NUM-001", "/effect_size", "a positive finite effect size", effect)
    timescale = _finite(response_timescale, "/response_timescale")
    if timescale <= 0.0:
        _fail("E-NUM-001", "/response_timescale", "a positive finite timescale", timescale)
    if len(support) == 1:
        prior = fixed_prior(effect_scale=support[0])
    else:
        prior = discrete_prior("effect_scale", support, parameter_probabilities)

    def _operator(effect_sign: float) -> Callable[[Mapping[str, np.ndarray], DesignCandidate], np.ndarray]:
        def operator(parameters: Mapping[str, np.ndarray], design: DesignCandidate) -> np.ndarray:
            scale = np.asarray(parameters["effect_scale"], dtype=float)
            signatures = _synthetic_signatures(design, timescale)
            logits = effect_sign * effect * scale[..., None] * signatures[None, :]
            return 1.0 / (1.0 + np.exp(-logits))
        return operator

    first = AnalyticMechanismModel(
        mechanism_id="M1",
        parameter_prior=prior,
        prediction_operator=_operator(1.0),
        observation_model=BernoulliObservation(),
        label="synthetic feedback direction M1 (elevated B readout in C-KO)",
    )
    second = AnalyticMechanismModel(
        mechanism_id="M2",
        parameter_prior=prior,
        prediction_operator=_operator(-1.0),
        observation_model=BernoulliObservation(),
        label="synthetic feedback direction M2 (reduced B readout in C-KO)",
    )
    return first, second


def synthetic_design_grid() -> tuple[DesignCandidate, ...]:
    """Return the curated synthetic candidate grid used by the acceptance tests.

    The grid spans discriminative and non-discriminating designs:

    * dense/late/single-time designs on the discriminating arm;
    * declared negative controls: the non-informative ``A``/``C`` panel, the
      merged ``A+B`` lumped-observable panel, the vehicle-only arm, a
      non-discriminating intervention arm and a baseline-only schedule;
    * an over-budget design whose cost exceeds :data:`DEFAULT_COST_BUDGET`.
    """

    return (
        DesignCandidate(
            "u_cko_dense_b", arm="C-KO", time_points=(0.0, 4.0, 12.0),
            replicates=1, panel=("B",),
        ),
        DesignCandidate(
            "u_cko_dense_b_rep2", arm="C-KO", time_points=(0.0, 4.0, 12.0),
            replicates=2, panel=("B",),
        ),
        DesignCandidate(
            "u_cko_b_panel", arm="C-KO", time_points=(0.0, 4.0),
            replicates=1, panel=("B",),
        ),
        DesignCandidate(
            "u_cko_abc_panel", arm="C-KO", time_points=(0.0, 4.0),
            replicates=1, panel=("A", "B", "C"),
        ),
        DesignCandidate(
            "u_cko_single_b", arm="C-KO", time_points=(0.0,),
            replicates=2, panel=("B",),
        ),
        DesignCandidate(
            "u_cko_late_b", arm="C-KO", time_points=(0.0, 12.0),
            replicates=1, panel=("B",),
        ),
        DesignCandidate(
            "u_cko_panel_ac", arm="C-KO", time_points=(0.0, 4.0, 12.0),
            replicates=1, panel=("A", "C"),
        ),
        DesignCandidate(
            "u_cko_panel_ab", arm="C-KO", time_points=(0.0, 4.0, 12.0),
            replicates=1, panel=("A+B",),
        ),
        DesignCandidate(
            "u_vehicle_only", arm="vehicle", time_points=(0.0, 4.0, 12.0),
            replicates=2, panel=("A", "B", "C"), include_control=False,
        ),
        DesignCandidate(
            "u_cko_baseline", arm="C-KO", time_points=(0.0,),
            replicates=2, panel=("A", "B", "C"),
        ),
        DesignCandidate(
            "u_bdrug", arm="B-drug", time_points=(0.0, 4.0, 12.0),
            replicates=2, panel=("A", "B", "C"),
        ),
        DesignCandidate(
            "u_cko_replicated", arm="C-KO", time_points=(0.0, 12.0),
            replicates=8, panel=("B",),
        ),
        DesignCandidate(
            "u_cko_over_budget", arm="C-KO", time_points=(0.0, 1.0, 2.0, 4.0, 6.0, 12.0),
            replicates=4, panel=("A", "B", "C"),
        ),
    )


def synthetic_exact_information_gain(
    design: DesignCandidate,
    *,
    models: Sequence[Any] | None = None,
    weights: Sequence[float] | None = None,
    max_outcomes: int = MAX_EXACT_OUTCOMES,
) -> float:
    """Exact EIG of the synthetic example for a small finite design."""

    model_pair = tuple(models) if models is not None else synthetic_feedback_models()
    return exact_design_information_gain(
        model_pair, design, weights, max_outcomes=max_outcomes,
    )


__all__ = [
    "AnalyticMechanismModel",
    "BernoulliObservation",
    "CONTROL_ARMS",
    "COST_MODEL",
    "DEFAULT_BOOTSTRAP_RESAMPLES",
    "DEFAULT_CONFIDENCE_LEVEL",
    "DEFAULT_CONVERGENCE_STDERR_NATS",
    "DEFAULT_COST_BUDGET",
    "DEFAULT_INNER_SAMPLES_PER_MECHANISM",
    "DEFAULT_OUTER_SAMPLES",
    "DEFAULT_SEED",
    "DEFAULT_TIE_NATS",
    "DEFAULT_ZERO_GAIN_NATS",
    "DESIGN_SCHEMA_VERSION",
    "DISABLED_CLAIMS",
    "DesignCandidate",
    "DesignReport",
    "DesignSample",
    "DesignScore",
    "DesignSearchConfig",
    "DesignStatus",
    "ESTIMATOR_KINDS",
    "GaussianObservation",
    "MAX_CANDIDATE_DESIGNS",
    "MAX_EXACT_OUTCOMES",
    "MarginalPrior",
    "MechanismModel",
    "ObservationModel",
    "ParameterPrior",
    "SYNTHETIC_ARMS",
    "SYNTHETIC_CHANNELS",
    "SYNTHETIC_DISCRIMINATING_ARM",
    "abstract_design_cost",
    "constant_mechanism",
    "design_grid",
    "discrete_prior",
    "estimate_expected_information_gain",
    "exact_design_information_gain",
    "exact_discrete_mutual_information",
    "fixed_prior",
    "gaussian_location_mutual_information",
    "normal_prior",
    "search_designs",
    "synthetic_design_grid",
    "synthetic_exact_information_gain",
    "synthetic_feedback_models",
    "uniform_prior",
]
