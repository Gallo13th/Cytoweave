"""Stage I-2: the synthetic discovery engine over the declared candidate set.

Design authority: ``docs/design/stage-i-discovery-and-data-admission.md``
sections 2-3 (Round 1 hidden feedback, discovery engine and edge decision).
This module consumes exactly the data the Stage I-1 benchmark generator
produces (:mod:`cytoweave.stage_i_benchmark`) and never invents a new model of
the measurement process: the observation model is the declared conditionally
independent lognormal intensity model with a fixed left-censoring limit,

.. code-block:: text

    log Y_i | X ~ Normal(log(s_i h_i(X)), sigma^2),
    Y_i observed uncensored only when Y_i >= L (``L = 0.01``),
    Y_i <= L reported left-censored at the limit,
    h_i(X) = sum_{state in panel} X_state in uM,  s_i = 1 uM^-1.

``sigma`` is the declared independent *measurement* error; there is no
biological state noise, so the likelihood of a whole panel is the product of
the per-readout densities and no random effect is integrated out.  Technical
missingness is a declared independent mask and contributes no factor.  A
strictly zero latent median (``s h_i(X) = 0``, for example the ``c_ko`` arm's
``C`` pool, which is structurally zero for every candidate) is the degenerate
limit: the response is censored with probability one, the contribution is
``log(1) = 0`` and no logarithm of zero is ever evaluated.  An uncensored
readout under a strictly zero latent median is an observation the declared
model gives probability zero, so the conditional log density is ``-inf``.

What is fitted
--------------
The frozen candidate set is ``M0``-``M3`` (``M4`` is the N0 steady-state
observation-equivalence control and is never a time-course candidate).  Every
candidate shares the declared known nuisance table (``d_A``, ``d_B``, ``d_C``,
``A0/B0/C0`` and ``q_A/q_C/q_drug``) and the declared intervention arms; only
``k_AB``, ``k_BC`` and, for ``M1``-``M3``, the coefficient ``gamma`` are free,
with the box bounds declared by the benchmark.  The joint likelihood is summed
over every observed panel (arm x input level x replicate group), so a readout
and its derived quantity are counted exactly once.  Fitting is a bounded
multi-start L-BFGS-B search: the optimizer uses a fast, validated LSODA forward
map, and every reported likelihood is re-evaluated with the declared generator
method and tolerances (DOP853, ``rtol=1e-9``, ``atol=1e-11``); the two maps are
compared at every optimum and a disagreement above ``0.05`` nats marks the fit
``NUMERICALLY_UNRESOLVED``.

The forward map is the declared segmented ODE, including the right-continuous
input-step arm.  It is an *equivalent deterministic forward map* for the frozen
candidate :class:`cytoweave.specs.ProblemSpec` of
:func:`cytoweave.stage_i_benchmark.candidate_problem_spec`: re-binding and
compiling a full ``ProblemSpec`` and observing through the generic kernel on
every optimizer evaluation is orders of magnitude slower, so the integration
loop is specialised while a test cross-checks it against
:func:`cytoweave.stage_i_benchmark.simulate_truth` to machine precision for
every mechanism and arm.  The existing intensity kernel declares the same
lognormal density, but its generic observation path rejects a strictly zero
latent response (it requires its own declared delta branch); the discovery
likelihood therefore implements the declared formula directly, adds the
exact-zero branch, and a test cross-checks its per-readout contributions
against ``lognormal_intensity_kernel`` + ``log_prob`` on positive means.

Model comparison and the edge decision
--------------------------------------
Every candidate reports its NLL, AIC, BIC, number of free parameters and
effective sample count, plus optimizer convergence diagnostics; BIC ranks the
candidates (the design's selection rule).  The edge ``C -> A`` is tested as the
nested zero-boundary comparison ``M0`` (``gamma = 0``) against ``M1`` with a
boundary chi-square LRT (``0.5 chi2_0 + 0.5 chi2_1``, i.e. ``0.5 * chi2.sf``),
Holm-adjusted over the declared family ``{M1, M2, M3}``.  An optional
parametric bootstrap LRT is available (off by default; the 499-replicate
confirmation belongs to the local power run of I-3).

The edge status vocabulary is ``DISCOVERED`` / ``ABSENT`` / ``NOT_TESTABLE`` /
``INCONCLUSIVE``.  ``DISCOVERED`` requires *all* of: BIC selects ``M1``; the
Holm-adjusted boundary LRT rejects; the fitted coefficient is strictly positive
and interior; the fitted model beats ``M0`` and *both* wrong-direction
candidates on the frozen holdouts with a paired lower bound of at least
``0.02`` nats per independent sample; and both declared holdouts are calibrated
(90% predictive coverage within 10 percentage points plus one-row finite
sample slack).  ``NOT_TESTABLE`` is returned *without fitting* for the declared
negative controls: ``N0`` (steady state only; the benchmark certifies the
``M1``/``M4`` observation equivalence) and ``N1`` (pooled ``A+B``; the pooled
trajectory is exactly ``(A0+B0) exp(-d_A t)`` for every candidate when
``d_A = d_B``).  Negative controls are never forced into a discovery.
``ABSENT`` records complete, converged evidence that the tested edge is not
supported (a wrong-direction candidate may be selected; that is a direction
error and is reported).  ``INCONCLUSIVE`` covers conflicting or numerically
unresolved evidence.

Boundaries
----------
* Synthetic-only: the entry point accepts a :class:`BenchmarkDataset` from the
  Stage I-1 generator (or an identically shaped in-memory record); it opens no
  files, performs no network access and never touches real data.
* A report is a statement *within the declared synthetic candidate set*.  It is
  not a real mechanism claim, not a G4 admission, and it does not open the real
  fitting gate.  Profile/G3 identifiability evidence is explicitly pending
  (``profile_status = "PENDING_I3_PROFILE"``).
* The dataset's ``truth_id`` field is provenance for the synthetic replay and
  for the declared N0 equivalence certificate; it never enters the candidate
  selection or the edge decision.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass, replace
import math
import numbers
from typing import Any, NoReturn

import numpy as np
from scipy.integrate import odeint, solve_ivp
from scipy.optimize import minimize
from scipy.special import log_ndtr
from scipy.stats import chi2

from .errors import ContractError, contract_error, freeze_value
from .specs import stable_digest
from .stage_i_benchmark import (
    DEFAULT_DETECTION_LIMIT,
    DEFAULT_SIGMA,
    ROOT_SEED,
    SOLVER_ATOL,
    SOLVER_METHOD,
    SOLVER_RTOL,
    STATE_IDS,
    TRUTH_KINETIC_DEFAULTS,
    BenchmarkDataset,
    BenchmarkDesign,
    BenchmarkTruth,
    ObservedPanel,
    candidate_mechanism,
    intervention_arm,
    steady_state_equivalence,
    truth_for_mechanism,
)

# ---------------------------------------------------------------------------
# Fixed declarations


DISCOVERY_SCHEMA = "cytoweave.stage_i.discovery/v1"
"""Schema string of the discovery report."""

COMPARISON_SCHEMA = "cytoweave.stage_i.comparison/v1"
"""Schema string of the candidate-comparison record."""

AGGREGATION_SCHEMA = "cytoweave.stage_i.trial_aggregation/v1"
"""Schema string of the trial-aggregation record."""

#: The frozen time-course candidate set.  ``M4`` is never included here.
CANDIDATE_MECHANISM_IDS: tuple[str, ...] = ("M0", "M1", "M2", "M3")

#: The tested regulatory edge: ``C`` inhibits the exogenous source of ``A``.
PRIMARY_EDGE: tuple[str, str] = ("C", "A")

#: Candidate mechanisms whose feedback edge has a different direction.
DIRECTION_COMPETITORS: Mapping[str, tuple[str, str]] = {
    "M2": ("A", "C"),
    "M3": ("B", "A"),
}

#: Declared edge statuses of a discovery report.
EDGE_STATUSES: tuple[str, ...] = ("DISCOVERED", "ABSENT", "NOT_TESTABLE", "INCONCLUSIVE")

#: Declared claim statuses (the vocabulary of the design document section 3.2).
CLAIM_STATUSES: tuple[str, ...] = (
    "RECOVERED_WITHIN_CANDIDATE_SET",
    "FAIL",
    "NOT_TESTABLE",
    "NUMERICALLY_UNRESOLVED",
)

#: Fixed root seed of the report (the Stage I benchmark fixes ``36101``).
DEFAULT_SEED = ROOT_SEED

#: Fixed number of multi-starts of the main fit (design section 3.1 item 5).
DEFAULT_MULTI_STARTS = 12

#: Family-wise alpha of the edge LRT (Holm-adjusted over M1/M2/M3 vs M0).
DEFAULT_EDGE_ALPHA = 0.05

#: Required paired holdout advantage in nats per independent sample.
DEFAULT_HOLDOUT_ADVANTAGE_NATS = 0.02

#: A fitted edge coefficient must exceed this positive floor to be "present".
DEFAULT_EDGE_COEFFICIENT_FLOOR = 0.02

#: Nominal predictive coverage of a calibrated holdout.
DEFAULT_COVERAGE_LEVEL = 0.90

#: Maximum absolute coverage deviation allowed by the design's calibration rule.
DEFAULT_COVERAGE_TOLERANCE = 0.10

#: L-BFGS-B iteration cap of one optimization start.
DEFAULT_MAX_ITERATIONS = 200

#: Numerically accepted disagreement (nats) between the fast optimization map
#: and the declared-tolerance reported map at the optimum.
DEFAULT_FORWARD_MAP_TOLERANCE = 0.05

#: Relative parameter step of the reported-map gradient diagnostic.
_DEFAULT_GRADIENT_STEP = 1e-4

#: Finite penalty returned by a bounded objective on an inadmissible point.
_OBJECTIVE_PENALTY = 1e12

#: Finite stand-in used when a holdout readout has predictive density zero.
_HOLDOUT_IMPOSSIBLE_LOG_PD = -1e6

#: Standard normal quantile of the two-sided 90% predictive interval.
_NORMAL_90_QUANTILE = 1.6448536269514722

#: Standard normal quantile of the two-sided 95% interval (Wilson, LRT, paired).
_NORMAL_95_QUANTILE = 1.959963984540054

#: Upper bound of the declared edge coefficient box.
_GAMMA_UPPER_BOUND = 4.0

#: Declared split identifiers of the main regime.
_TRAINING_SPLITS = frozenset({"train", "diagnostic"})


def _fail(
    code: str,
    path: str,
    expected: Any,
    actual: Any,
    *,
    stage: str = "fit",
    object_ref: Any = None,
    remedy: str = "",
) -> NoReturn:
    raise contract_error(
        code,
        path,
        expected,
        actual,
        stage=stage,
        object_ref=object_ref,
        blocking_scope=stage,
        remedy=remedy,
    )


def _finite(value: Any, path: str, *, positive: bool = False, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        _fail("E-NUM-001", path, "a finite real scalar", value, stage="schema")
    number = float(value)
    if not math.isfinite(number):
        _fail("E-NUM-001", path, "a finite real scalar", value, stage="schema")
    if positive and number <= 0.0:
        _fail("E-NUM-001", path, "a strictly positive scalar", value, stage="schema")
    if nonnegative and number < 0.0:
        _fail("E-NUM-001", path, "a non-negative scalar", value, stage="schema")
    return number


def _positive_int(value: Any, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or int(value) <= 0:
        _fail("E-NUM-001", path, "a positive integer", value, stage="schema")
    return int(value)


def _nonnegative_int(value: Any, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or int(value) < 0:
        _fail("E-NUM-001", path, "a non-negative integer", value, stage="schema")
    return int(value)


def _probability(value: Any, path: str) -> float:
    number = _finite(value, path)
    if not 0.0 < number < 1.0:
        _fail("E-NUM-001", path, "a probability in (0, 1)", value, stage="schema")
    return number


def _mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _fail("E-SCHEMA-001", path, "a mapping", type(value).__name__, stage="schema")
    return value


def _digestable(value: Any, path: str = "/") -> Any:
    """Convert a report record into a JSON-safe, ``-inf``-tagged payload."""

    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, numbers.Integral) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, numbers.Real):
        number = float(value)
        if math.isnan(number):
            _fail("E-NUM-001", path, "a non-NaN report value", "nan", stage="claim")
        if math.isinf(number):
            return {"tag": "negative_infinity" if number < 0 else "positive_infinity"}
        return number
    if is_dataclass(value) and not isinstance(value, type):
        return {
            "__type__": type(value).__name__,
            **{item.name: _digestable(getattr(value, item.name), path + item.name + "/") for item in fields(value)},
        }
    if isinstance(value, np.ndarray):
        return [_digestable(item, path) for item in value.tolist()]
    if isinstance(value, Mapping):
        return {str(key): _digestable(item, path + str(key) + "/") for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_digestable(item, path) for item in value]
    _fail("E-SERIAL-001", path, "a supported report value", type(value).__name__, stage="claim")


# ---------------------------------------------------------------------------
# Declared (known) kinetics


@dataclass(frozen=True)
class DeclaredKinetics:
    """The declared known nuisance table of the synthetic benchmark (uM, min).

    These are the quantities the design declares *known* (``d_A``, ``d_B``,
    ``d_C``, the initial concentrations and the dose/efficiency factors); the
    discovery fit never estimates them.  The generating mechanism and its
    ``gamma``/``truth_id`` are deliberately not part of this record, so the
    fitting code cannot read the answer from the nuisance declaration.
    """

    d_A: float
    d_B: float
    d_C: float
    initial_UM: tuple[float, float, float]
    q_A: float
    q_C: float
    q_drug: float
    base_input_UM_per_min: float
    reference_concentration_UM: float

    def __post_init__(self) -> None:
        for name in ("d_A", "d_B", "d_C"):
            object.__setattr__(self, name, _finite(getattr(self, name), "/" + name, positive=True))
        initial = tuple(self.initial_UM)
        if len(initial) != len(STATE_IDS):
            _fail("E-SCHEMA-001", "/initial_UM", "three initial concentrations A, B, C", initial, stage="schema")
        values = tuple(
            _finite(value, f"/initial_UM/{state}", nonnegative=True)
            for state, value in zip(STATE_IDS, initial)
        )
        object.__setattr__(self, "initial_UM", values)
        for name in ("q_A", "q_C", "q_drug"):
            object.__setattr__(self, name, _finite(getattr(self, name), "/" + name, nonnegative=True))
        object.__setattr__(
            self, "base_input_UM_per_min",
            _finite(self.base_input_UM_per_min, "/base_input_UM_per_min", positive=True),
        )
        object.__setattr__(
            self, "reference_concentration_UM",
            _finite(self.reference_concentration_UM, "/reference_concentration_UM", positive=True),
        )

    @property
    def digest(self) -> str:
        return stable_digest(self)


def declared_benchmark_kinetics() -> DeclaredKinetics:
    """Return the declared benchmark nuisance table (mechanism independent)."""

    defaults = TRUTH_KINETIC_DEFAULTS
    return DeclaredKinetics(
        d_A=float(defaults["d_A"]),
        d_B=float(defaults["d_B"]),
        d_C=float(defaults["d_C"]),
        initial_UM=tuple(float(value) for value in defaults["initial_UM"]),
        q_A=float(defaults["q_A"]),
        q_C=float(defaults["q_C"]),
        q_drug=float(defaults["q_drug"]),
        base_input_UM_per_min=float(defaults["base_input_UM_per_min"]),
        reference_concentration_UM=float(defaults["reference_concentration_UM"]),
    )


def declared_kinetics(truth: BenchmarkTruth) -> DeclaredKinetics:
    """Build the known nuisance table from a declared benchmark truth record.

    Only the declared known fields are read; ``truth_id`` and the feedback
    coefficient are never copied, so a caller can hand this to the engine
    without leaking the generating mechanism.
    """

    if not isinstance(truth, BenchmarkTruth):
        _fail("E-SCHEMA-001", "/truth", "a BenchmarkTruth", type(truth).__name__, stage="schema")
    return DeclaredKinetics(
        d_A=truth.d_A,
        d_B=truth.d_B,
        d_C=truth.d_C,
        initial_UM=truth.initial_UM,
        q_A=truth.q_A,
        q_C=truth.q_C,
        q_drug=truth.q_drug,
        base_input_UM_per_min=truth.base_input_UM_per_min,
        reference_concentration_UM=truth.reference_concentration_UM,
    )


# ---------------------------------------------------------------------------
# Candidate parameter space


def candidate_free_parameters(mechanism_id: str) -> tuple[str, ...]:
    """Return the declared free kinetic parameters of one candidate."""

    mechanism = candidate_mechanism(mechanism_id)
    if mechanism.steady_state_only:
        _fail(
            "E-REF-001", "/mechanism_id", "a time-course candidate M0-M3", mechanism_id,
            stage="model", remedy="M4 is the N0 steady-state equivalence control, never a time-course fit.",
        )
    return mechanism.free_parameters


def candidate_parameter_bounds(mechanism_id: str) -> tuple[tuple[str, float, float], ...]:
    """Return the declared ``(name, lower, upper)`` box bounds of a candidate."""

    mechanism = candidate_mechanism(mechanism_id)
    if mechanism.steady_state_only:
        _fail(
            "E-REF-001", "/mechanism_id", "a time-course candidate M0-M3", mechanism_id, stage="model",
        )
    declared = {name: (low, high) for name, low, high in mechanism.coefficient_bounds}
    bounds = []
    for name in mechanism.free_parameters:
        if name not in declared:
            _fail("E-SCHEMA-001", "/coefficient_bounds", "a declared bound per free parameter", name, stage="model")
        low, high = declared[name]
        bounds.append((name, float(low), float(high)))
    return tuple(bounds)


# ---------------------------------------------------------------------------
# Forward map


@dataclass(frozen=True)
class ForwardMap:
    """Deterministic forward-map integrator and its declared tolerances.

    The *reported* likelihood is always evaluated with the declared generator
    method (DOP853, ``rtol=1e-9``, ``atol=1e-11``).  The optimizer may use a
    faster integrator (LSODA) at looser tolerances; the difference is validated
    against the reported map at every optimum, and a disagreement above
    :data:`DEFAULT_FORWARD_MAP_TOLERANCE` makes the fit NUMERICALLY_UNRESOLVED.
    """

    rtol: float = SOLVER_RTOL
    atol: float = SOLVER_ATOL
    integrator: str = SOLVER_METHOD

    def __post_init__(self) -> None:
        object.__setattr__(self, "rtol", _finite(self.rtol, "/rtol", positive=True))
        object.__setattr__(self, "atol", _finite(self.atol, "/atol", positive=True))
        if self.integrator not in {"DOP853", "LSODA"}:
            _fail(
                "E-REF-001", "/integrator", "DOP853 or LSODA", self.integrator, stage="model",
            )

    @property
    def digest(self) -> str:
        return stable_digest(self)


#: Forward map of the declared generator (used for every reported likelihood).
DEFAULT_REPORTED_FORWARD_MAP = ForwardMap()

#: Validated fast forward map used inside the optimizer.  Its trajectory error
#: is checked against the reported map at every optimum.
DEFAULT_OPTIMIZATION_FORWARD_MAP = ForwardMap(rtol=1e-6, atol=1e-9, integrator="LSODA")


def _parameters_from_mapping(mechanism_id: str, parameters: Mapping[str, Any]) -> dict[str, float]:
    declared = candidate_free_parameters(mechanism_id)
    values = _mapping(parameters, "/parameters")
    missing = [name for name in declared if name not in values]
    if missing:
        _fail("E-REF-001", "/parameters", "a value for every free candidate parameter", missing, stage="model")
    extra = [name for name in values if name not in declared]
    if extra:
        _fail("E-REF-001", "/parameters", "only the declared free candidate parameters", extra, stage="model")
    return {
        name: _finite(values[name], "/parameters/" + name, nonnegative=True)
        for name in declared
    }


def _parameters_from_vector(mechanism_id: str, vector: Any) -> dict[str, float]:
    bounds = candidate_parameter_bounds(mechanism_id)
    array = np.asarray(vector, dtype=float).reshape(-1)
    if array.size != len(bounds) or not np.all(np.isfinite(array)):
        _fail(
            "E-NUM-001", "/parameters", f"a finite parameter vector of length {len(bounds)}",
            array.tolist(), stage="fit",
        )
    return {name: float(array[index]) for index, (name, _, _) in enumerate(bounds)}


def _segment_schedule(
    arm: Any,
    input_level_UM_per_min: float,
    final_time_min: float,
) -> tuple[tuple[float, float, float], ...]:
    """Return ``(start, end, input uM/min)`` segments of one arm.

    A scheduled event is applied right-continuously: the segment starting at
    the event time uses the scheduled input.  The concentration stays
    continuous across the switch, so the state value at the event time is the
    common limit and only the derivative changes.
    """

    events = tuple(
        float(time) for time, _ in arm.input_schedule_UM_per_min
        if 0.0 < float(time) < float(final_time_min)
    )
    boundaries = (0.0,) + events + (float(final_time_min),)
    segments = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        if not end > start:
            _fail("E-TIME-001", "/time_points_min", "strictly increasing segment boundaries", (start, end), stage="fit")
        scheduled = None
        for event_time, value in arm.input_schedule_UM_per_min:
            if float(event_time) <= float(start):
                scheduled = float(value)
        segments.append(
            (float(start), float(end), scheduled if scheduled is not None else float(input_level_UM_per_min))
        )
    return tuple(segments)


def _rhs_factory(
    mechanism_id: str,
    parameters: Mapping[str, float],
    kinetics: DeclaredKinetics,
    arm: Any,
    input_UM_per_min: float,
) -> Any:
    overrides = arm.parameter_override_map
    q_a = float(overrides.get("q_A", kinetics.q_A))
    q_c = float(overrides.get("q_C", kinetics.q_C))
    q_drug = float(overrides.get("q_drug", kinetics.q_drug))
    k_ab = parameters["k_AB"]
    k_bc = parameters["k_BC"]
    gamma = float(parameters.get("gamma", 0.0))
    d_a, d_b, d_c = kinetics.d_A, kinetics.d_B, kinetics.d_C
    source_input = float(input_UM_per_min)

    if mechanism_id == "M1":
        def rhs(t: float, x: np.ndarray) -> tuple[float, float, float]:
            a, b, c = x
            v0 = q_a * source_input / (1.0 + gamma * c)
            v_ab = k_ab * a
            v_bc = q_c * q_drug * k_bc * b
            return (v0 - v_ab - d_a * a, v_ab - v_bc - d_b * b, v_bc - d_c * c)
        return rhs
    if mechanism_id == "M2":
        def rhs(t: float, x: np.ndarray) -> tuple[float, float, float]:
            a, b, c = x
            v0 = q_a * source_input
            v_ab = k_ab * a
            v_bc = q_c * q_drug * k_bc * b / (1.0 + gamma * a)
            return (v0 - v_ab - d_a * a, v_ab - v_bc - d_b * b, v_bc - d_c * c)
        return rhs
    if mechanism_id == "M3":
        def rhs(t: float, x: np.ndarray) -> tuple[float, float, float]:
            a, b, c = x
            v0 = q_a * source_input / (1.0 + gamma * b)
            v_ab = k_ab * a
            v_bc = q_c * q_drug * k_bc * b
            return (v0 - v_ab - d_a * a, v_ab - v_bc - d_b * b, v_bc - d_c * c)
        return rhs
    if mechanism_id == "M0":
        def rhs(t: float, x: np.ndarray) -> tuple[float, float, float]:
            a, b, c = x
            v0 = q_a * source_input
            v_ab = k_ab * a
            v_bc = q_c * q_drug * k_bc * b
            return (v0 - v_ab - d_a * a, v_ab - v_bc - d_b * b, v_bc - d_c * c)
        return rhs
    _fail("E-REF-001", "/mechanism_id", "a declared time-course candidate M0-M3", mechanism_id, stage="model")


def _integrate_segment(
    rhs: Any,
    map_spec: ForwardMap,
    start: float,
    end: float,
    current: np.ndarray,
    selected: Sequence[int],
    output: np.ndarray,
    t_eval: Sequence[float],
) -> np.ndarray:
    """Integrate one continuous segment and fill the requested output rows."""

    requested = [float(value) for value in t_eval]
    integrate_times = requested + ([] if requested and requested[-1] == end else [float(end)])
    if map_spec.integrator == "DOP853":
        solution = solve_ivp(
            rhs, (start, end), current,
            t_eval=integrate_times,
            method=SOLVER_METHOD, rtol=map_spec.rtol, atol=map_spec.atol,
        )
        if not solution.success:
            _fail("E-NUM-001", "/solve_ivp", "a successful integration", solution.message, stage="run")
        for position, row_index in enumerate(selected):
            output[row_index] = solution.y[:, position]
        return np.asarray(solution.y[:, -1], dtype=float)
    offset = 0
    if integrate_times[0] > start:
        integrate_times = [float(start)] + integrate_times
        offset = 1

    def wrapped(y: np.ndarray, t: float) -> np.ndarray:
        return np.asarray(rhs(t, y), dtype=float)

    try:
        values = odeint(
            wrapped, np.asarray(current, dtype=float), np.asarray(integrate_times, dtype=float),
            rtol=map_spec.rtol, atol=map_spec.atol,
        )
    except (ValueError, FloatingPointError) as exc:
        _fail("E-NUM-001", "/odeint", "a successful integration", str(exc), stage="run")
    if values is None or not np.all(np.isfinite(values)):
        _fail("E-NUM-001", "/odeint", "a finite integration result", None, stage="run")
    for position, row_index in enumerate(selected):
        output[row_index] = values[position + offset]
    return np.asarray(values[-1], dtype=float)


def simulate_mechanism_trajectory(
    mechanism_id: str,
    parameters: Mapping[str, Any],
    kinetics: DeclaredKinetics,
    arm_id: str,
    time_points_min: Sequence[float],
    *,
    input_level_UM_per_min: float | None = None,
    forward_map: ForwardMap | None = None,
) -> np.ndarray:
    """Integrate one candidate x arm and return physical concentrations in uM.

    The returned array has shape ``(len(time_points), 3)`` in the declared state
    order ``A, B, C`` and unit uM.  The declared segmented ODE is integrated
    with DOP853, one continuous segment per scheduled input event; outputs at an
    event time are the common (continuous) state limit and the post-event
    right-continuous input acts on the next segment.
    """

    mechanism = candidate_mechanism(mechanism_id)
    if mechanism.steady_state_only:
        _fail(
            "E-REF-001", "/mechanism_id", "a time-course candidate M0-M3", mechanism_id, stage="model",
            remedy="The M4 steady-state control has no declared time-course forward map.",
        )
    if not isinstance(kinetics, DeclaredKinetics):
        _fail("E-SCHEMA-001", "/kinetics", "a DeclaredKinetics", type(kinetics).__name__, stage="schema")
    arm = intervention_arm(arm_id)
    resolved = _parameters_from_mapping(mechanism_id, parameters)
    bounds = {name: (low, high) for name, low, high in candidate_parameter_bounds(mechanism_id)}
    for name, value in resolved.items():
        low, high = bounds[name]
        if not low <= value <= high:
            _fail(
                "E-NUM-001", "/parameters/" + name, f"a value inside the declared box [{low}, {high}]",
                value, stage="fit",
            )
    level = (
        kinetics.base_input_UM_per_min
        if input_level_UM_per_min is None
        else _finite(input_level_UM_per_min, "/input_level_UM_per_min", positive=True)
    )
    map_spec = forward_map if forward_map is not None else DEFAULT_REPORTED_FORWARD_MAP
    if not isinstance(map_spec, ForwardMap):
        _fail("E-SCHEMA-001", "/forward_map", "a ForwardMap", type(map_spec).__name__, stage="schema")

    times = tuple(float(value) for value in time_points_min)
    if (
        not times
        or any(not math.isfinite(value) or value < 0.0 for value in times)
        or any(right <= left for left, right in zip(times, times[1:]))
    ):
        _fail("E-TIME-001", "/time_points_min", "strictly increasing finite non-negative times", times, stage="schema")
    final_time = times[-1]
    if final_time <= 0.0:
        _fail("E-TIME-001", "/time_points_min", "a positive final time point", final_time, stage="schema")

    initial = list(kinetics.initial_UM)
    for state, value in arm.initial_overrides_UM:
        initial[STATE_IDS.index(state)] = float(value)
    current = np.asarray(initial, dtype=float)
    output = np.empty((len(times), len(STATE_IDS)), dtype=float)

    for index, (start, end, segment_input) in enumerate(_segment_schedule(arm, level, final_time)):
        rhs = _rhs_factory(mechanism_id, resolved, kinetics, arm, segment_input)
        selected = [
            position for position, time in enumerate(times)
            if start <= time <= end and not (index > 0 and time == start)
        ]
        t_eval = [times[position] for position in selected]
        if t_eval:
            current = _integrate_segment(
                rhs, map_spec, start, end, current, selected, output, t_eval,
            )
            continue
        current = _integrate_segment(rhs, map_spec, start, end, current, (), output, ())
    if not np.all(np.isfinite(output)):
        _fail("E-NUM-001", "/trajectory", "finite simulated concentrations", None, stage="run")
    return output


def simulate_mechanism_states(
    mechanism_id: str,
    parameters: Mapping[str, Any],
    kinetics: DeclaredKinetics,
    design: BenchmarkDesign,
    arm_id: str,
    *,
    input_level_UM_per_min: float | None = None,
    forward_map: ForwardMap | None = None,
) -> np.ndarray:
    """Convenience wrapper: the declared design-grid trajectories in uM."""

    if not isinstance(design, BenchmarkDesign):
        _fail("E-SCHEMA-001", "/design", "a BenchmarkDesign", type(design).__name__, stage="schema")
    return simulate_mechanism_trajectory(
        mechanism_id,
        parameters,
        kinetics,
        arm_id,
        design.time_points_min,
        input_level_UM_per_min=input_level_UM_per_min,
        forward_map=forward_map,
    )


# ---------------------------------------------------------------------------
# Lognormal intensity likelihood with left censoring and the zero-mean branch


@dataclass(frozen=True)
class IntensityLogProb:
    """Per-readout conditional lognormal log densities under the declared model."""

    total: float
    values: tuple[float, ...]
    included_indices: tuple[int, ...]
    n_included: int
    n_uncensored: int
    n_censored: int
    n_missing: int
    n_structural_zero: int
    structural_zero_violation: bool
    sigma: float
    detection_limit: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", tuple(float(value) for value in self.values))
        object.__setattr__(
            self, "included_indices", tuple(int(index) for index in self.included_indices),
        )
        if len(self.values) != self.n_included or len(self.included_indices) != self.n_included:
            _fail("E-SCHEMA-001", "/values", "one value per included readout", len(self.values), stage="schema")
        for name in ("n_included", "n_uncensored", "n_censored", "n_missing", "n_structural_zero"):
            _nonnegative_int(getattr(self, name), "/" + name)
        if not isinstance(self.structural_zero_violation, bool):
            _fail(
                "E-SCHEMA-001", "/structural_zero_violation", "a boolean",
                self.structural_zero_violation, stage="schema",
            )
        object.__setattr__(self, "sigma", _finite(self.sigma, "/sigma", positive=True))
        object.__setattr__(self, "detection_limit", _finite(self.detection_limit, "/detection_limit", positive=True))
        if any(math.isnan(value) or value == math.inf for value in self.values):
            _fail("E-NUM-001", "/values", "finite log densities or mathematical -inf", None, stage="schema")
        expected = math.fsum(self.values)
        if math.isinf(self.total) and self.total < 0.0:
            if not self.structural_zero_violation:
                _fail(
                    "E-SCHEMA-001", "/total",
                    "-inf exactly when a zero-mean readout was observed uncensored", None, stage="schema",
                )
        elif not math.isclose(self.total, expected, rel_tol=1e-9, abs_tol=1e-9):
            _fail(
                "E-NUM-001", "/total", "the sum of the included contributions",
                (self.total, expected), stage="schema",
            )

    @property
    def digest(self) -> str:
        return stable_digest(_digestable(self))


def _row_lognormal_log_prob(
    median_intensity: np.ndarray,
    observed_intensity: np.ndarray,
    censored: np.ndarray,
    missing: np.ndarray,
    sigma: float,
    detection_limit: float,
) -> np.ndarray:
    """Return one conditional log density per readout (0 on missing rows).

    A missing (technically missing) row contributes no factor.  A structurally
    zero median contributes ``log(1) = 0`` when the readout is censored (the
    degenerate delta mass below the limit) and ``-inf`` when it was observed,
    because the declared model assigns that observation probability zero.
    """

    median = np.asarray(median_intensity, dtype=float)
    observed = np.asarray(observed_intensity, dtype=float)
    censored = np.asarray(censored, dtype=bool)
    missing = np.asarray(missing, dtype=bool)
    if not (median.shape == observed.shape == censored.shape == missing.shape):
        raise ValueError("likelihood arrays must share one shape")
    output = np.zeros(median.shape, dtype=float)
    included = ~missing
    positive = included & (median > 0.0)
    zero = included & (median <= 0.0)
    if np.any(zero & ~censored):
        output[zero & ~censored] = -math.inf
    if np.any(positive):
        log_median = np.log(median[positive])
        values = observed[positive]
        is_censored = censored[positive]
        log_limit = math.log(float(detection_limit))
        left_tail = log_ndtr((log_limit - log_median) / sigma)
        log_values = np.log(np.maximum(values, np.finfo(float).tiny))
        density = (
            -log_values - math.log(sigma) - 0.5 * math.log(2.0 * math.pi)
            - (log_values - log_median) ** 2 / (2.0 * sigma * sigma)
        )
        output[positive] = np.where(is_censored, left_tail, density)
    return output


def lognormal_intensity_log_prob(
    median_intensity: Any,
    observed_intensity: Any,
    *,
    sigma: float = DEFAULT_SIGMA,
    detection_limit: float = DEFAULT_DETECTION_LIMIT,
    censored: Any = None,
    missing: Any = None,
) -> IntensityLogProb:
    """Conditional log likelihood of the declared lognormal intensity model.

    Parameters
    ----------
    median_intensity
        The declared latent median intensity ``s * h(X)`` per readout.
    observed_intensity
        The reported intensities.  A censored readout is reported at the fixed
        detection limit and only enters through its left-tail probability; an
        uncensored readout must be at or above the limit.
    sigma
        The declared independent measurement error on the log scale.
    detection_limit
        The fixed left-censoring limit ``L`` (benchmark default ``0.01``).
    censored, missing
        Disjoint boolean masks.  Missing (technically missing) readouts
        contribute no factor; they are excluded, never imputed.
    """

    median = np.asarray(median_intensity, dtype=float)
    observed = np.asarray(observed_intensity, dtype=float)
    if median.ndim != 1 or observed.ndim != 1:
        _fail("E-OBS-001", "/median_intensity", "one-dimensional readout arrays", median.shape, stage="schema")
    if median.shape != observed.shape:
        _fail(
            "E-OBS-001", "/observed_intensity", "arrays of equal length",
            (median.shape, observed.shape), stage="schema",
        )
    shape = median.shape
    censored_array = np.zeros(shape, dtype=bool) if censored is None else np.asarray(censored, dtype=bool)
    missing_array = np.zeros(shape, dtype=bool) if missing is None else np.asarray(missing, dtype=bool)
    if censored_array.shape != shape or missing_array.shape != shape:
        _fail("E-OBS-001", "/censored", "boolean masks with the readout shape", shape, stage="schema")
    if np.any(censored_array & missing_array):
        _fail(
            "E-OBS-001", "/censored", "disjoint censoring and missingness masks", None, stage="schema",
            remedy="A censored readout is reported at the limit; a technically missing readout is excluded.",
        )
    if np.any(~np.isfinite(median)):
        _fail("E-NUM-001", "/median_intensity", "finite latent medians", None, stage="schema")
    if np.any(median < 0.0):
        _fail("E-NUM-001", "/median_intensity", "non-negative latent medians", float(np.min(median)), stage="schema")
    noise = _finite(sigma, "/sigma", positive=True)
    limit = _finite(detection_limit, "/detection_limit", positive=True)
    if np.any(~np.isfinite(observed)):
        _fail("E-NUM-001", "/observed_intensity", "finite reported intensities", None, stage="schema")
    if np.any(observed < 0.0):
        _fail(
            "E-OBS-001", "/observed_intensity", "non-negative reported intensities",
            float(np.min(observed)), stage="schema",
        )
    observed_rows = ~missing_array
    uncensored = observed_rows & ~censored_array
    if np.any(uncensored & (observed < limit)):
        _fail(
            "E-OBS-001", "/observed_intensity",
            f"uncensored intensities at or above the detection limit {limit}",
            float(np.min(observed[uncensored])), stage="schema",
            remedy="A below-limit measurement must be marked censored, never observed.",
        )
    values = _row_lognormal_log_prob(median, observed, censored_array, missing_array, noise, limit)
    included = np.flatnonzero(observed_rows)
    contributions = tuple(float(values[index]) for index in included)
    violation = bool(np.any(uncensored & (median <= 0.0)))
    total = -math.inf if violation else float(math.fsum(contributions))
    return IntensityLogProb(
        total=total,
        values=contributions,
        included_indices=tuple(int(index) for index in included),
        n_included=int(included.size),
        n_uncensored=int(np.count_nonzero(~censored_array & observed_rows)),
        n_censored=int(np.count_nonzero(censored_array)),
        n_missing=int(np.count_nonzero(missing_array)),
        n_structural_zero=int(np.count_nonzero((median <= 0.0) & observed_rows)),
        structural_zero_violation=violation,
        sigma=noise,
        detection_limit=limit,
    )


# ---------------------------------------------------------------------------
# Observation tables (internal, one simulation per arm x input level)


@dataclass(frozen=True)
class _PanelGroup:
    """Rows of the panels that share one arm and input level, in fixed order."""

    arm_id: str
    input_level_UM_per_min: float
    times_min: tuple[float, ...]
    row_time_index: tuple[int, ...]
    row_state_weights: tuple[tuple[float, ...], ...]
    observed_intensity: tuple[float, ...]
    censored: tuple[bool, ...]
    missing: tuple[bool, ...]
    split: tuple[str, ...]
    sample_id: tuple[str, ...]
    sigma: float
    detection_limit: float
    response_scale_per_UM: float

    @property
    def row_count(self) -> int:
        return len(self.split)

    @property
    def split_values(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(self.split))

    def mask_for_split(self, split_id: str) -> np.ndarray:
        return np.asarray([value == split_id for value in self.split], dtype=bool)

    @property
    def training_mask(self) -> np.ndarray:
        """Rows of a declared training split that are not technically missing."""

        return np.asarray(
            [
                self.split[index] in _TRAINING_SPLITS and not self.missing[index]
                for index in range(self.row_count)
            ],
            dtype=bool,
        )

    @property
    def has_training_rows(self) -> bool:
        return bool(np.any(self.training_mask))

    @property
    def has_holdout_rows(self) -> bool:
        return any(value not in _TRAINING_SPLITS for value in self.split)

    @property
    def n_original_training_missing(self) -> int:
        return int(
            np.count_nonzero(
                np.asarray(
                    [self.split[index] in _TRAINING_SPLITS for index in range(self.row_count)],
                    dtype=bool,
                )
                & np.asarray(self.missing, dtype=bool)
            )
        )


@dataclass(frozen=True)
class _ObservationTables:
    """The flattened observation design of one dataset, in fixed row order."""

    regime_id: str
    groups: tuple[_PanelGroup, ...]
    training_splits: tuple[str, ...]
    holdout_splits: tuple[str, ...]

    @property
    def n_training_rows(self) -> int:
        return sum(int(np.count_nonzero(group.training_mask)) for group in self.groups)

    @property
    def n_training_samples(self) -> int:
        samples: set[str] = set()
        for group in self.groups:
            mask = group.training_mask
            for index, sample in enumerate(group.sample_id):
                if mask[index]:
                    samples.add(sample)
        return len(samples)

    @property
    def n_training_censored(self) -> int:
        return sum(
            int(np.count_nonzero(group.training_mask & np.asarray(group.censored, dtype=bool)))
            for group in self.groups
        )

    @property
    def n_training_missing(self) -> int:
        return sum(group.n_original_training_missing for group in self.groups)

    @property
    def n_holdout_rows(self) -> int:
        return sum(
            int(np.count_nonzero(np.asarray([value not in _TRAINING_SPLITS for value in group.split])))
            for group in self.groups
        )

    @property
    def n_rows(self) -> int:
        return sum(group.row_count for group in self.groups)


def _build_observation_tables(dataset: BenchmarkDataset) -> _ObservationTables:
    """Flatten the dataset panels into fixed-order readout tables.

    Row order is ``(arm_id, input level, panel order, row order)``; it is fixed
    before any candidate is fitted, so paired holdout differences are aligned
    across candidates.  Each (panel, readout) contributes exactly one row and a
    pooled observable is a single declared row, never an extra derived one.
    """

    if not isinstance(dataset, BenchmarkDataset):
        _fail("E-SCHEMA-001", "/dataset", "a BenchmarkDataset", type(dataset).__name__, stage="schema")
    grouped: dict[tuple[str, float], list[ObservedPanel]] = {}
    for panel in dataset.panels:
        if not panel.input_level_UM_per_min:
            _fail("E-OBS-001", "/panel", "a declared input level", None, stage="schema")
        if len(set(panel.input_level_UM_per_min)) != 1:
            _fail("E-OBS-001", "/panel", "one input level per panel", panel.input_level_UM_per_min, stage="schema")
        key = (panel.arm_id[0], float(panel.input_level_UM_per_min[0]))
        grouped.setdefault(key, []).append(panel)
    groups: list[_PanelGroup] = []
    for arm_id, level in sorted(grouped):
        panels = grouped[(arm_id, level)]
        times = tuple(sorted({float(time) for panel in panels for time in panel.time_min}))
        time_index = {time: index for index, time in enumerate(times)}
        row_time_index: list[int] = []
        row_weights: list[tuple[float, ...]] = []
        observed: list[float] = []
        censored: list[bool] = []
        missing: list[bool] = []
        split: list[str] = []
        sample_id: list[str] = []
        sigma = panels[0].sigma
        detection_limit = panels[0].detection_limit
        response_scale = panels[0].response_scale_per_UM
        for panel in panels:
            if not (
                math.isclose(panel.sigma, sigma, rel_tol=0.0, abs_tol=1e-15)
                and math.isclose(panel.detection_limit, detection_limit, rel_tol=0.0, abs_tol=1e-15)
                and math.isclose(panel.response_scale_per_UM, response_scale, rel_tol=0.0, abs_tol=1e-15)
            ):
                _fail(
                    "E-OBS-001", "/panels", "one declared observation model per arm x input level",
                    {"arm_id": arm_id, "input_level": level}, stage="schema",
                )
            observable_map = {observable.observable_id: observable for observable in panel.observables}
            for index in range(panel.row_count):
                observable = observable_map[panel.observable_id[index]]
                weights = [0.0, 0.0, 0.0]
                for reference in observable.state_refs:
                    weights[STATE_IDS.index(reference)] = 1.0
                row_time_index.append(time_index[float(panel.time_min[index])])
                row_weights.append(tuple(weights))
                observed.append(float(panel.value_intensity[index]))
                censored.append(bool(panel.censored[index]))
                missing.append(bool(panel.missing[index]))
                split.append(str(panel.split[index]))
                sample_id.append(str(panel.sample_id[index]))
        groups.append(
            _PanelGroup(
                arm_id=arm_id,
                input_level_UM_per_min=level,
                times_min=times,
                row_time_index=tuple(row_time_index),
                row_state_weights=tuple(row_weights),
                observed_intensity=tuple(observed),
                censored=tuple(censored),
                missing=tuple(missing),
                split=tuple(split),
                sample_id=tuple(sample_id),
                sigma=sigma,
                detection_limit=detection_limit,
                response_scale_per_UM=response_scale,
            )
        )
    training = tuple(sorted({value for group in groups for value in group.split_values if value in _TRAINING_SPLITS}))
    holdout = tuple(
        sorted({value for group in groups for value in group.split_values if value not in _TRAINING_SPLITS})
    )
    return _ObservationTables(
        regime_id=dataset.regime_id,
        groups=tuple(groups),
        training_splits=training,
        holdout_splits=holdout,
    )


def _group_states(
    group: _PanelGroup,
    mechanism_id: str,
    parameters: Mapping[str, float],
    kinetics: DeclaredKinetics,
    forward_map: ForwardMap,
) -> np.ndarray:
    return simulate_mechanism_trajectory(
        mechanism_id,
        parameters,
        kinetics,
        group.arm_id,
        group.times_min,
        input_level_UM_per_min=group.input_level_UM_per_min,
        forward_map=forward_map,
    )


def _group_medians(group: _PanelGroup, states: np.ndarray) -> np.ndarray:
    """Return ``s * h(X)`` for every row, using the declared observable panel."""

    time_index = np.asarray(group.row_time_index, dtype=np.int64)
    weights = np.asarray(group.row_state_weights, dtype=float)
    concentration = np.einsum("ij,ij->i", states[time_index], weights)
    return group.response_scale_per_UM * concentration


def _group_log_prob(group: _PanelGroup, medians: np.ndarray) -> np.ndarray:
    return _row_lognormal_log_prob(
        medians,
        np.asarray(group.observed_intensity, dtype=float),
        np.asarray(group.censored, dtype=bool),
        np.asarray(group.missing, dtype=bool),
        group.sigma,
        group.detection_limit,
    )


def _training_nll(
    mechanism_id: str,
    parameters: Mapping[str, float],
    tables: _ObservationTables,
    kinetics: DeclaredKinetics,
    forward_map: ForwardMap,
) -> float:
    total = 0.0
    for group in tables.groups:
        mask = group.training_mask
        if not np.any(mask):
            continue
        states = _group_states(group, mechanism_id, parameters, kinetics, forward_map)
        log_prob = _group_log_prob(group, _group_medians(group, states))
        contributions = log_prob[mask]
        if not np.all(np.isfinite(contributions)):
            return _OBJECTIVE_PENALTY
        total -= float(math.fsum(contributions))
    if not math.isfinite(total):
        return _OBJECTIVE_PENALTY
    return total


# ---------------------------------------------------------------------------
# Fitting


@dataclass(frozen=True)
class CandidateFit:
    """One fitted candidate: parameters, likelihood, information criteria, convergence."""

    mechanism_id: str
    free_parameters: tuple[str, ...]
    parameters: Mapping[str, float]
    nll: float
    nll_fast_map: float
    n_effective: int
    k_free: int
    aic: float
    bic: float
    converged: bool
    numeric_status: str
    n_starts: int
    n_starts_converged: int
    n_starts_failed: int
    n_evaluations: int
    best_start: int
    start_nlls: tuple[float, ...]
    objective_spread: float
    at_bounds: tuple[str, ...]
    gradient_norm: float
    forward_map_disagreement: float
    profile_status: str = "PENDING_I3_PROFILE"
    messages: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "parameters", freeze_value(dict(_mapping(self.parameters, "/parameters"))))
        object.__setattr__(self, "free_parameters", tuple(self.free_parameters))
        object.__setattr__(self, "start_nlls", tuple(float(value) for value in self.start_nlls))
        object.__setattr__(self, "at_bounds", tuple(self.at_bounds))
        object.__setattr__(self, "messages", tuple(str(value) for value in self.messages))
        if self.mechanism_id not in CANDIDATE_MECHANISM_IDS:
            _fail("E-REF-001", "/mechanism_id", "a declared time-course candidate", self.mechanism_id, stage="schema")
        for name in (
            "nll", "nll_fast_map", "aic", "bic",
            "objective_spread", "gradient_norm", "forward_map_disagreement",
        ):
            object.__setattr__(self, name, _finite(getattr(self, name), "/" + name))
        for name in (
            "n_effective", "k_free", "n_starts", "n_starts_converged",
            "n_starts_failed", "n_evaluations", "best_start",
        ):
            _nonnegative_int(getattr(self, name), "/" + name)
        if self.n_effective <= 0:
            _fail("E-NUM-001", "/n_effective", "a positive effective sample count", self.n_effective, stage="fit")
        if self.k_free != len(self.free_parameters):
            _fail("E-SCHEMA-001", "/k_free", "one free parameter per fitted dimension", None, stage="fit")
        if not isinstance(self.converged, bool):
            _fail("E-SCHEMA-001", "/converged", "a boolean", self.converged, stage="fit")
        if self.numeric_status not in {"OK", "NUMERICALLY_UNRESOLVED"}:
            _fail("E-SCHEMA-001", "/numeric_status", "OK or NUMERICALLY_UNRESOLVED", self.numeric_status, stage="fit")
        object.__setattr__(self, "profile_status", str(self.profile_status))

    @property
    def digest(self) -> str:
        return stable_digest(_digestable(self))


def _optimization_starts(
    mechanism_id: str,
    n_starts: int,
    seed: int,
) -> tuple[np.ndarray, ...]:
    """Deterministic bounded multi-start lattice plus seeded interior draws."""

    bounds = candidate_parameter_bounds(mechanism_id)
    lows = np.asarray([bound[1] for bound in bounds], dtype=float)
    highs = np.asarray([bound[2] for bound in bounds], dtype=float)
    fixed: list[np.ndarray] = [0.5 * (lows + highs)]
    fixed.append(0.25 * lows + 0.75 * highs)
    fixed.append(0.75 * lows + 0.25 * highs)
    if len(fixed) >= n_starts:
        return tuple(fixed[:n_starts])
    candidate_index = CANDIDATE_MECHANISM_IDS.index(mechanism_id)
    sequence = np.random.SeedSequence(entropy=int(seed), spawn_key=(candidate_index,))
    rng = np.random.Generator(np.random.PCG64(sequence))
    starts = list(fixed)
    while len(starts) < n_starts:
        starts.append(lows + (highs - lows) * rng.random(len(bounds)))
    return tuple(starts)


def _at_bound_parameters(
    mechanism_id: str,
    vector: np.ndarray,
    *,
    relative_tolerance: float = 1e-6,
) -> tuple[str, ...]:
    bounds = candidate_parameter_bounds(mechanism_id)
    hits: list[str] = []
    for index, (name, low, high) in enumerate(bounds):
        span = high - low
        value = float(vector[index])
        if span <= 0.0:
            continue
        if value - low <= relative_tolerance * span:
            hits.append(f"{name}:lower")
        elif high - value <= relative_tolerance * span:
            hits.append(f"{name}:upper")
    return tuple(hits)


def _reported_objective(
    mechanism_id: str,
    tables: _ObservationTables,
    kinetics: DeclaredKinetics,
    forward_map: ForwardMap,
) -> Any:
    def objective(vector: np.ndarray) -> float:
        try:
            parameters = _parameters_from_vector(mechanism_id, vector)
            return _training_nll(mechanism_id, parameters, tables, kinetics, forward_map)
        except ContractError:
            return _OBJECTIVE_PENALTY

    return objective


def _projected_gradient_norm(
    objective: Any,
    vector: np.ndarray,
    mechanism_id: str,
    *,
    step: float = _DEFAULT_GRADIENT_STEP,
) -> float:
    bounds = candidate_parameter_bounds(mechanism_id)
    gradient = np.zeros(len(bounds), dtype=float)
    base = np.asarray(vector, dtype=float)
    for index, (_, low, high) in enumerate(bounds):
        span = high - low
        delta = step * span
        lower = max(low, base[index] - delta)
        upper = min(high, base[index] + delta)
        if not upper > lower:
            continue
        shifted_low = base.copy()
        shifted_low[index] = lower
        shifted_high = base.copy()
        shifted_high[index] = upper
        value_low = float(objective(shifted_low))
        value_high = float(objective(shifted_high))
        if value_low >= _OBJECTIVE_PENALTY * 0.5 or value_high >= _OBJECTIVE_PENALTY * 0.5:
            continue
        gradient[index] = (value_high - value_low) / (upper - lower)
        at_lower = base[index] - low <= 1e-12 * max(1.0, span)
        at_upper = high - base[index] <= 1e-12 * max(1.0, span)
        if at_lower and gradient[index] > 0.0:
            gradient[index] = 0.0
        elif at_upper and gradient[index] < 0.0:
            gradient[index] = 0.0
    scaled = [
        abs(gradient[index]) * (bounds[index][2] - bounds[index][1])
        for index in range(len(bounds))
    ]
    return float(max(scaled)) if scaled else 0.0


def _fit_with_tables(
    mechanism_id: str,
    tables: _ObservationTables,
    kinetics: DeclaredKinetics,
    *,
    n_starts: int,
    seed: int,
    forward_map: ForwardMap,
    reported_forward_map: ForwardMap,
    max_iterations: int,
    start_vectors: Sequence[Any] | None = None,
    compute_gradient: bool = True,
) -> CandidateFit:
    mechanism = candidate_mechanism(mechanism_id)
    if mechanism.steady_state_only:
        _fail("E-REF-001", "/mechanism_id", "a time-course candidate M0-M3", mechanism_id, stage="model")
    bounds = candidate_parameter_bounds(mechanism_id)
    names = tuple(name for name, _, _ in bounds)
    lower = np.asarray([bound[1] for bound in bounds], dtype=float)
    upper = np.asarray([bound[2] for bound in bounds], dtype=float)
    optimization_objective = _reported_objective(mechanism_id, tables, kinetics, forward_map)
    reported_objective = _reported_objective(mechanism_id, tables, kinetics, reported_forward_map)
    if start_vectors is not None:
        starts = tuple(
            np.clip(np.asarray(vector, dtype=float), lower, upper) for vector in start_vectors
        )
        if not starts:
            _fail("E-SCHEMA-001", "/start_vectors", "at least one explicit start", None, stage="fit")
    else:
        starts = _optimization_starts(mechanism_id, n_starts, seed)
    start_nlls: list[float] = []
    best: Any = None
    best_vector: np.ndarray | None = None
    n_converged = 0
    n_failed = 0
    n_evaluations = 0
    for start in starts:
        try:
            result = minimize(
                optimization_objective,
                start,
                method="L-BFGS-B",
                bounds=[(float(low), float(high)) for low, high in zip(lower, upper)],
                options={"maxiter": int(max_iterations), "maxls": 40, "ftol": 1e-6, "gtol": 1e-6},
            )
        except (ValueError, FloatingPointError, ContractError):
            n_failed += 1
            start_nlls.append(_OBJECTIVE_PENALTY)
            continue
        n_evaluations += int(getattr(result, "nfev", 0))
        value = float(result.fun)
        start_nlls.append(value)
        if not math.isfinite(value):
            n_failed += 1
            continue
        if bool(result.success):
            n_converged += 1
        if best is None or value < float(best.fun):
            best = result
            best_vector = np.asarray(result.x, dtype=float)
    if best is None or best_vector is None:
        _fail(
            "E-NUM-001", "/optimizer", "at least one finite multi-start result", None, stage="fit",
            remedy="Every declared optimization start failed; report NUMERICALLY_UNRESOLVED.",
        )
    parameters = _parameters_from_vector(mechanism_id, best_vector)
    nll_fast_map = float(_training_nll(mechanism_id, parameters, tables, kinetics, forward_map))
    nll_reported = float(_training_nll(mechanism_id, parameters, tables, kinetics, reported_forward_map))
    disagreement = abs(nll_fast_map - nll_reported)
    if not math.isfinite(nll_reported) or nll_reported >= _OBJECTIVE_PENALTY * 0.5:
        numeric_status = "NUMERICALLY_UNRESOLVED"
        converged = False
        nll_reported = float(_OBJECTIVE_PENALTY)
    elif disagreement > DEFAULT_FORWARD_MAP_TOLERANCE:
        numeric_status = "NUMERICALLY_UNRESOLVED"
        converged = False
    else:
        numeric_status = "OK"
        converged = bool(best.success) and n_converged >= 1
    gradient_norm = (
        _projected_gradient_norm(reported_objective, best_vector, mechanism_id)
        if compute_gradient
        else 0.0
    )
    n_effective = tables.n_training_rows
    k_free = len(names)
    aic = 2.0 * k_free + 2.0 * nll_reported
    bic = k_free * math.log(n_effective) + 2.0 * nll_reported
    finite_starts = [value for value in start_nlls if value < _OBJECTIVE_PENALTY * 0.5]
    spread = (max(finite_starts) - min(finite_starts)) if len(finite_starts) > 1 else 0.0
    messages: list[str] = []
    if n_failed:
        messages.append(f"{n_failed} optimization start(s) failed")
    if not bool(best.success):
        messages.append("best L-BFGS-B start did not report success")
    if disagreement > DEFAULT_FORWARD_MAP_TOLERANCE:
        messages.append(f"optimization-map and reported-map NLL disagree by {disagreement:.6g} nats")
    return CandidateFit(
        mechanism_id=mechanism_id,
        free_parameters=names,
        parameters=freeze_value(parameters),
        nll=nll_reported,
        nll_fast_map=nll_fast_map,
        n_effective=n_effective,
        k_free=k_free,
        aic=aic,
        bic=bic,
        converged=converged,
        numeric_status=numeric_status,
        n_starts=len(starts),
        n_starts_converged=n_converged,
        n_starts_failed=n_failed,
        n_evaluations=n_evaluations,
        best_start=int(np.argmin(np.asarray(start_nlls, dtype=float))) if start_nlls else 0,
        start_nlls=tuple(start_nlls),
        objective_spread=float(spread),
        at_bounds=_at_bound_parameters(mechanism_id, best_vector),
        gradient_norm=gradient_norm,
        forward_map_disagreement=float(disagreement),
        messages=tuple(messages),
    )


def _resolve_fit_inputs(
    kinetics: DeclaredKinetics | None,
    forward_map: ForwardMap | None,
    reported_forward_map: ForwardMap | None,
    n_starts: int,
    seed: int,
    max_iterations: int,
) -> tuple[DeclaredKinetics, int, int, ForwardMap, ForwardMap, int]:
    resolved_kinetics = kinetics if kinetics is not None else declared_benchmark_kinetics()
    if not isinstance(resolved_kinetics, DeclaredKinetics):
        _fail("E-SCHEMA-001", "/kinetics", "a DeclaredKinetics", type(resolved_kinetics).__name__, stage="schema")
    starts = _positive_int(n_starts, "/n_starts")
    resolved_seed = _nonnegative_int(seed, "/seed")
    iterations = _positive_int(max_iterations, "/max_iterations")
    optimization_map = forward_map if forward_map is not None else DEFAULT_OPTIMIZATION_FORWARD_MAP
    reported_map = reported_forward_map if reported_forward_map is not None else DEFAULT_REPORTED_FORWARD_MAP
    if not isinstance(optimization_map, ForwardMap) or not isinstance(reported_map, ForwardMap):
        _fail("E-SCHEMA-001", "/forward_map", "ForwardMap instances", None, stage="schema")
    if (
        reported_map.integrator != SOLVER_METHOD
        or reported_map.rtol > SOLVER_RTOL
        or reported_map.atol > SOLVER_ATOL
    ):
        _fail(
            "E-NUM-001", "/reported_forward_map",
            "the declared DOP853 generator method at generator tolerances",
            {"integrator": reported_map.integrator, "rtol": reported_map.rtol, "atol": reported_map.atol},
            stage="fit",
            remedy="A reported likelihood must be evaluated with the declared generator method and tolerances.",
        )
    return resolved_kinetics, starts, resolved_seed, optimization_map, reported_map, iterations


def fit_candidate(
    mechanism_id: str,
    dataset: BenchmarkDataset,
    *,
    kinetics: DeclaredKinetics | None = None,
    n_starts: int = DEFAULT_MULTI_STARTS,
    seed: int = DEFAULT_SEED,
    forward_map: ForwardMap | None = None,
    reported_forward_map: ForwardMap | None = None,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
) -> CandidateFit:
    """Fit one declared candidate to every training readout of ``dataset``.

    The likelihood is the joint conditional likelihood of all panels of the
    dataset (arm x input level x panel x readout); a readout is counted once and
    a pooled observable is never expanded into its components.  Starts are the
    declared deterministic bounded multi-start lattice plus seeded interior
    draws; the reported NLL/AIC/BIC are re-evaluated with the declared generator
    tolerances.
    """

    resolved_kinetics, starts, resolved_seed, optimization_map, reported_map, iterations = _resolve_fit_inputs(
        kinetics, forward_map, reported_forward_map, n_starts, seed, max_iterations,
    )
    tables = _build_observation_tables(dataset)
    if tables.n_training_rows <= 0:
        _fail("E-OBS-001", "/dataset", "at least one training readout", 0, stage="fit")
    return _fit_with_tables(
        mechanism_id,
        tables,
        resolved_kinetics,
        n_starts=starts,
        seed=resolved_seed,
        forward_map=optimization_map,
        reported_forward_map=reported_map,
        max_iterations=iterations,
    )


# ---------------------------------------------------------------------------
# Model comparison and nested boundary LRT


def boundary_lrt_statistic(null_nll: float, alternative_nll: float) -> float:
    """Nested boundary likelihood-ratio statistic ``2 (NLL_0 - NLL_1)``.

    Clamped at zero because the smaller (null) model is nested in the
    alternative; a negative value is optimization/forward-map noise and never
    evidence against the null.
    """

    statistic = 2.0 * (_finite(null_nll, "/null_nll") - _finite(alternative_nll, "/alternative_nll"))
    return max(0.0, float(statistic))


def boundary_lrt_p_value(statistic: float, *, constrained_dimensions: int = 1) -> float:
    """Boundary chi-square p-value of the zero-boundary nested LRT.

    One constrained parameter on the boundary follows ``0.5 chi2_0 + 0.5
    chi2_1``: for a positive statistic the p-value is ``0.5 * P(chi2_1 > s)``.
    """

    value = _finite(statistic, "/statistic", nonnegative=True)
    dimensions = _positive_int(constrained_dimensions, "/constrained_dimensions")
    if value <= 0.0:
        return 1.0
    if dimensions == 1:
        return float(0.5 * chi2.sf(value, 1))
    weights = [0.5 ** dimensions * math.comb(dimensions, index) for index in range(dimensions + 1)]
    return float(sum(weight * chi2.sf(value, index) for index, weight in enumerate(weights)))


def holm_adjust(p_values: Mapping[str, float]) -> Mapping[str, float]:
    """Holm step-down family-wise adjustment of a label -> p-value mapping."""

    values = _mapping(p_values, "/p_values")
    if not values:
        _fail("E-SCHEMA-001", "/p_values", "a non-empty p-value mapping", None, stage="claim")
    ordered = sorted((_finite(values[label], "/p_values/" + label), str(label)) for label in values)
    for p_value, label in ordered:
        if not 0.0 <= p_value <= 1.0:
            _fail("E-NUM-001", "/p_values/" + label, "a probability in [0, 1]", p_value, stage="claim")
    adjusted: dict[str, float] = {}
    running = 0.0
    count = len(ordered)
    for position, (p_value, label) in enumerate(ordered):
        running = max(running, min(1.0, (count - position) * p_value))
        adjusted[label] = running
    return freeze_value(adjusted)


@dataclass(frozen=True)
class CandidateRank:
    """Ranking evidence of one candidate under the declared information criteria."""

    mechanism_id: str
    rank_bic: int
    rank_aic: int
    rank_nll: int
    delta_bic: float
    delta_aic: float

    def __post_init__(self) -> None:
        if self.mechanism_id not in CANDIDATE_MECHANISM_IDS:
            _fail("E-REF-001", "/mechanism_id", "a declared time-course candidate", self.mechanism_id, stage="schema")
        for name in ("rank_bic", "rank_aic", "rank_nll"):
            _positive_int(getattr(self, name), "/" + name)
        for name in ("delta_bic", "delta_aic"):
            object.__setattr__(self, name, _finite(getattr(self, name), "/" + name))


@dataclass(frozen=True)
class HoldoutScore:
    """Frozen-holdout predictive evidence of one candidate on one split."""

    split_id: str
    n_rows: int
    n_samples: int
    mean_log_predictive_density: float
    total_log_predictive_density: float
    coverage_90: float
    coverage_deviation: float
    calibration_pass: bool
    calibration_tolerance: float
    n_impossible: int

    def __post_init__(self) -> None:
        if not isinstance(self.split_id, str) or not self.split_id:
            _fail("E-SCHEMA-001", "/split_id", "a non-empty split ID", self.split_id, stage="schema")
        for name in ("n_rows", "n_samples", "n_impossible"):
            _nonnegative_int(getattr(self, name), "/" + name)
        if self.n_rows <= 0:
            _fail("E-NUM-001", "/n_rows", "a positive holdout row count", self.n_rows, stage="claim")
        for name in (
            "mean_log_predictive_density", "total_log_predictive_density",
            "coverage_90", "coverage_deviation", "calibration_tolerance",
        ):
            object.__setattr__(self, name, _finite(getattr(self, name), "/" + name))
        if not isinstance(self.calibration_pass, bool):
            _fail("E-SCHEMA-001", "/calibration_pass", "a boolean", self.calibration_pass, stage="claim")

    @property
    def digest(self) -> str:
        return stable_digest(_digestable(self))


@dataclass(frozen=True)
class HoldoutAdvantage:
    """Paired frozen-holdout advantage of ``M1`` over the null and the competitors."""

    n_rows: int
    vs_null_mean: float
    vs_null_lower_bound: float
    vs_direction_mean: Mapping[str, float]
    vs_direction_lower_bound: Mapping[str, float]

    def __post_init__(self) -> None:
        _nonnegative_int(self.n_rows, "/n_rows")
        object.__setattr__(self, "vs_null_mean", _finite(self.vs_null_mean, "/vs_null_mean"))
        object.__setattr__(self, "vs_null_lower_bound", _finite(self.vs_null_lower_bound, "/vs_null_lower_bound"))
        means = dict(_mapping(self.vs_direction_mean, "/vs_direction_mean"))
        lowers = dict(_mapping(self.vs_direction_lower_bound, "/vs_direction_lower_bound"))
        if set(means) != set(DIRECTION_COMPETITORS) or set(lowers) != set(DIRECTION_COMPETITORS):
            _fail("E-SCHEMA-001", "/vs_direction_mean", "one advantage per direction competitor", None, stage="claim")
        object.__setattr__(self, "vs_direction_mean", freeze_value(means))
        object.__setattr__(self, "vs_direction_lower_bound", freeze_value(lowers))

    @property
    def digest(self) -> str:
        return stable_digest(_digestable(self))


def _holdout_evaluation(
    mechanism_id: str,
    parameters: Mapping[str, float],
    tables: _ObservationTables,
    kinetics: DeclaredKinetics,
    forward_map: ForwardMap,
) -> tuple[dict[str, HoldoutScore], dict[str, np.ndarray]]:
    """Return per-split holdout scores and the aligned per-row log densities."""

    per_split_log_prob: dict[str, list[np.ndarray]] = {split: [] for split in tables.holdout_splits}
    per_split_covered: dict[str, list[np.ndarray]] = {split: [] for split in tables.holdout_splits}
    per_split_impossible: dict[str, list[np.ndarray]] = {split: [] for split in tables.holdout_splits}
    per_split_samples: dict[str, set[str]] = {split: set() for split in tables.holdout_splits}
    for group in tables.groups:
        if not group.has_holdout_rows:
            continue
        states = _group_states(group, mechanism_id, parameters, kinetics, forward_map)
        medians = _group_medians(group, states)
        log_prob = _group_log_prob(group, medians)
        observed = np.asarray(group.observed_intensity, dtype=float)
        censored = np.asarray(group.censored, dtype=bool)
        missing = np.asarray(group.missing, dtype=bool)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_median = np.log(medians)
            log_observed = np.log(observed)
        lower = log_median - _NORMAL_90_QUANTILE * group.sigma
        upper = log_median + _NORMAL_90_QUANTILE * group.sigma
        log_limit = math.log(group.detection_limit)
        covered = np.where(
            censored,
            lower <= log_limit,
            (lower <= log_observed) & (log_observed <= upper),
        )
        impossible = ~np.isfinite(log_prob)
        safe_log_prob = np.where(impossible, _HOLDOUT_IMPOSSIBLE_LOG_PD, log_prob)
        for split in tables.holdout_splits:
            mask = group.mask_for_split(split) & ~missing
            if not np.any(mask):
                continue
            per_split_log_prob[split].append(safe_log_prob[mask])
            per_split_covered[split].append(np.asarray(covered[mask], dtype=bool))
            per_split_impossible[split].append(np.asarray(impossible[mask], dtype=bool))
            for index, sample in enumerate(group.sample_id):
                if mask[index]:
                    per_split_samples[split].add(sample)
    scores: dict[str, HoldoutScore] = {}
    aligned: dict[str, np.ndarray] = {}
    for split in tables.holdout_splits:
        if not per_split_log_prob[split]:
            continue
        log_prob = np.concatenate(per_split_log_prob[split])
        covered = np.concatenate(per_split_covered[split])
        impossible = np.concatenate(per_split_impossible[split])
        aligned[split] = log_prob
        count = int(log_prob.size)
        coverage = float(np.count_nonzero(covered) / count) if count else 0.0
        deviation = abs(coverage - DEFAULT_COVERAGE_LEVEL)
        tolerance = DEFAULT_COVERAGE_TOLERANCE + 1.0 / count
        scores[split] = HoldoutScore(
            split_id=split,
            n_rows=count,
            n_samples=len(per_split_samples[split]),
            mean_log_predictive_density=float(np.mean(log_prob)),
            total_log_predictive_density=float(np.sum(log_prob)),
            coverage_90=coverage,
            coverage_deviation=deviation,
            calibration_pass=bool(deviation <= tolerance and not np.any(impossible)),
            calibration_tolerance=float(tolerance),
            n_impossible=int(np.count_nonzero(impossible)),
        )
    return scores, aligned


def _paired_holdout_advantage(
    aligned: Mapping[str, Mapping[str, np.ndarray]],
) -> HoldoutAdvantage:
    split_ids = tuple(sorted(aligned["M1"]))
    if not split_ids:
        return HoldoutAdvantage(
            n_rows=0,
            vs_null_mean=0.0,
            vs_null_lower_bound=0.0,
            vs_direction_mean={mechanism_id: 0.0 for mechanism_id in DIRECTION_COMPETITORS},
            vs_direction_lower_bound={mechanism_id: 0.0 for mechanism_id in DIRECTION_COMPETITORS},
        )

    def combined(mechanism_id: str) -> np.ndarray:
        return np.concatenate([aligned[mechanism_id][split] for split in split_ids])

    reference = combined("M1")
    vs_null_mean, vs_null_lower = _paired_mean_and_lower_bound(reference, combined("M0"))
    means: dict[str, float] = {}
    lowers: dict[str, float] = {}
    for mechanism_id in DIRECTION_COMPETITORS:
        mean, lower = _paired_mean_and_lower_bound(reference, combined(mechanism_id))
        means[mechanism_id] = mean
        lowers[mechanism_id] = lower
    return HoldoutAdvantage(
        n_rows=int(reference.size),
        vs_null_mean=vs_null_mean,
        vs_null_lower_bound=vs_null_lower,
        vs_direction_mean=means,
        vs_direction_lower_bound=lowers,
    )


def _paired_mean_and_lower_bound(reference: np.ndarray, comparator: np.ndarray) -> tuple[float, float]:
    difference = np.asarray(reference, dtype=float) - np.asarray(comparator, dtype=float)
    if difference.size == 0:
        return 0.0, 0.0
    mean = float(np.mean(difference))
    if difference.size <= 1:
        return mean, mean
    standard_error = float(np.std(difference, ddof=1) / math.sqrt(difference.size))
    return mean, float(mean - _NORMAL_95_QUANTILE * standard_error)


def _rank_candidates(fits: Sequence[CandidateFit]) -> tuple[CandidateRank, ...]:
    by_mechanism = {fit.mechanism_id: fit for fit in fits}
    if tuple(sorted(by_mechanism)) != tuple(sorted(CANDIDATE_MECHANISM_IDS)):
        _fail("E-SCHEMA-001", "/fits", "the M0-M3 candidate set", tuple(by_mechanism), stage="fit")
    best_bic = min(fit.bic for fit in fits)
    best_aic = min(fit.aic for fit in fits)
    order_bic = sorted(CANDIDATE_MECHANISM_IDS, key=lambda mechanism_id: (by_mechanism[mechanism_id].bic, mechanism_id))
    order_aic = sorted(CANDIDATE_MECHANISM_IDS, key=lambda mechanism_id: (by_mechanism[mechanism_id].aic, mechanism_id))
    order_nll = sorted(CANDIDATE_MECHANISM_IDS, key=lambda mechanism_id: (by_mechanism[mechanism_id].nll, mechanism_id))
    ranks = []
    for mechanism_id in CANDIDATE_MECHANISM_IDS:
        fit = by_mechanism[mechanism_id]
        ranks.append(
            CandidateRank(
                mechanism_id=mechanism_id,
                rank_bic=order_bic.index(mechanism_id) + 1,
                rank_aic=order_aic.index(mechanism_id) + 1,
                rank_nll=order_nll.index(mechanism_id) + 1,
                delta_bic=float(fit.bic - best_bic),
                delta_aic=float(fit.aic - best_aic),
            )
        )
    return tuple(ranks)


@dataclass(frozen=True)
class CandidateComparison:
    """Fitted candidate set plus ranking and frozen-holdout evidence."""

    schema: str
    regime_id: str
    truth_id: str
    design_digest: str
    dataset_digest: str
    trial_ids: tuple[int, ...]
    candidate_fits: tuple[CandidateFit, ...]
    ranking: tuple[CandidateRank, ...]
    selected_mechanism: str
    holdout_scores: Mapping[str, Mapping[str, HoldoutScore]]
    holdout_advantage: HoldoutAdvantage
    n_training_rows: int
    n_training_samples: int
    n_training_censored: int
    n_holdout_rows: int
    equivalence_groups: tuple[Mapping[str, Any], ...]
    config: Mapping[str, Any]
    diagnostics: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "candidate_fits", tuple(self.candidate_fits))
        object.__setattr__(self, "ranking", tuple(self.ranking))
        object.__setattr__(self, "trial_ids", tuple(int(value) for value in self.trial_ids))
        if not isinstance(self.holdout_advantage, HoldoutAdvantage):
            _fail("E-SCHEMA-001", "/holdout_advantage", "a HoldoutAdvantage", None, stage="fit")
        object.__setattr__(self, "holdout_scores", freeze_value(dict(self.holdout_scores)))
        object.__setattr__(self, "equivalence_groups", freeze_value(tuple(self.equivalence_groups)))
        object.__setattr__(self, "config", freeze_value(dict(self.config)))
        object.__setattr__(self, "diagnostics", tuple(str(value) for value in self.diagnostics))
        if tuple(fit.mechanism_id for fit in self.candidate_fits) != CANDIDATE_MECHANISM_IDS:
            _fail(
                "E-SCHEMA-001", "/candidate_fits", "the declared M0-M3 candidate order",
                tuple(fit.mechanism_id for fit in self.candidate_fits), stage="fit",
            )
        if tuple(sorted(rank.mechanism_id for rank in self.ranking)) != tuple(sorted(CANDIDATE_MECHANISM_IDS)):
            _fail("E-SCHEMA-001", "/ranking", "one rank record per declared candidate", None, stage="fit")
        if sorted(rank.rank_bic for rank in self.ranking) != [1, 2, 3, 4]:
            _fail("E-SCHEMA-001", "/ranking", "a permutation of BIC ranks 1-4", None, stage="fit")
        best_bic = min(fit.bic for fit in self.candidate_fits)
        best_aic = min(fit.aic for fit in self.candidate_fits)
        for rank in self.ranking:
            fit = self.fit_for(rank.mechanism_id)
            if not math.isclose(rank.delta_bic, fit.bic - best_bic, rel_tol=1e-12, abs_tol=1e-12):
                _fail(
                    "E-SCHEMA-001", "/ranking", "delta BIC relative to the selected candidate",
                    rank.mechanism_id, stage="fit",
                )
            if not math.isclose(rank.delta_aic, fit.aic - best_aic, rel_tol=1e-12, abs_tol=1e-12):
                _fail(
                    "E-SCHEMA-001", "/ranking", "delta AIC relative to the best candidate",
                    rank.mechanism_id, stage="fit",
                )

    def fit_for(self, mechanism_id: str) -> CandidateFit:
        for fit in self.candidate_fits:
            if fit.mechanism_id == mechanism_id:
                return fit
        _fail("E-REF-001", "/mechanism_id", "a fitted candidate", mechanism_id, stage="fit")

    def rank_for(self, mechanism_id: str) -> CandidateRank:
        for rank in self.ranking:
            if rank.mechanism_id == mechanism_id:
                return rank
        _fail("E-REF-001", "/mechanism_id", "a ranked candidate", mechanism_id, stage="fit")

    @property
    def digest(self) -> str:
        return stable_digest(_digestable(self))


def _comparison_config(
    *,
    n_starts: int,
    seed: int,
    alpha: float,
    advantage_nats: float,
    coefficient_floor: float,
) -> Mapping[str, Any]:
    return freeze_value(
        {
            "n_starts": int(n_starts),
            "seed": int(seed),
            "optimizer": "L-BFGS-B",
            "optimization_forward_map": {
                "integrator": DEFAULT_OPTIMIZATION_FORWARD_MAP.integrator,
                "rtol": DEFAULT_OPTIMIZATION_FORWARD_MAP.rtol,
                "atol": DEFAULT_OPTIMIZATION_FORWARD_MAP.atol,
            },
            "reported_forward_map": {
                "integrator": DEFAULT_REPORTED_FORWARD_MAP.integrator,
                "rtol": DEFAULT_REPORTED_FORWARD_MAP.rtol,
                "atol": DEFAULT_REPORTED_FORWARD_MAP.atol,
            },
            "edge_alpha": float(alpha),
            "holdout_advantage_nats": float(advantage_nats),
            "edge_coefficient_floor": float(coefficient_floor),
            "coverage_level": DEFAULT_COVERAGE_LEVEL,
            "coverage_tolerance": DEFAULT_COVERAGE_TOLERANCE,
            "information_criterion": "BIC",
            "effective_sample_rule": "independent conditional measurement readouts",
        }
    )


def compare_candidates(
    dataset: BenchmarkDataset,
    *,
    kinetics: DeclaredKinetics | None = None,
    n_starts: int = DEFAULT_MULTI_STARTS,
    seed: int = DEFAULT_SEED,
    alpha: float = DEFAULT_EDGE_ALPHA,
    advantage_nats: float = DEFAULT_HOLDOUT_ADVANTAGE_NATS,
    coefficient_floor: float = DEFAULT_EDGE_COEFFICIENT_FLOOR,
    forward_map: ForwardMap | None = None,
    reported_forward_map: ForwardMap | None = None,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
) -> CandidateComparison:
    """Fit, rank and score the frozen M0-M3 candidate set on one dataset."""

    if not isinstance(dataset, BenchmarkDataset):
        _fail("E-SCHEMA-001", "/dataset", "a BenchmarkDataset", type(dataset).__name__, stage="schema")
    if dataset.regime_id in {"N0", "N1"}:
        _fail(
            "E-REF-001", "/dataset/regime_id",
            "a time-course main-regime dataset for candidate comparison",
            dataset.regime_id, stage="fit",
            remedy="N0/N1 are declared negative controls; discover() returns NOT_TESTABLE without fitting.",
        )
    resolved_kinetics, starts, resolved_seed, optimization_map, reported_map, iterations = _resolve_fit_inputs(
        kinetics, forward_map, reported_forward_map, n_starts, seed, max_iterations,
    )
    resolved_alpha = _probability(alpha, "/alpha")
    advantage = _finite(advantage_nats, "/advantage_nats", nonnegative=True)
    floor = _finite(coefficient_floor, "/coefficient_floor", nonnegative=True)
    tables = _build_observation_tables(dataset)
    if tables.n_training_rows <= 0:
        _fail("E-OBS-001", "/dataset", "at least one training readout", 0, stage="fit")
    fits = tuple(
        _fit_with_tables(
            mechanism_id,
            tables,
            resolved_kinetics,
            n_starts=starts,
            seed=resolved_seed,
            forward_map=optimization_map,
            reported_forward_map=reported_map,
            max_iterations=iterations,
        )
        for mechanism_id in CANDIDATE_MECHANISM_IDS
    )
    ranking = _rank_candidates(fits)
    holdout: dict[str, dict[str, HoldoutScore]] = {}
    aligned: dict[str, dict[str, np.ndarray]] = {}
    for fit in fits:
        scores, per_split = _holdout_evaluation(
            fit.mechanism_id, fit.parameters, tables, resolved_kinetics, reported_map,
        )
        holdout[fit.mechanism_id] = scores
        aligned[fit.mechanism_id] = per_split
    advantage_evidence = _paired_holdout_advantage(aligned)
    diagnostics = (
        "synthetic benchmark dataset only; no real data is fitted",
        "edge evidence is conditional on the declared candidate set M0-M3",
        "profile and G3 identifiability evidence is pending I-3",
    )
    return CandidateComparison(
        schema=COMPARISON_SCHEMA,
        regime_id=dataset.regime_id,
        truth_id=dataset.truth_id,
        design_digest=dataset.design_digest,
        dataset_digest=dataset.digest,
        trial_ids=dataset.trial_ids,
        candidate_fits=fits,
        ranking=ranking,
        selected_mechanism=min(fits, key=lambda fit: (fit.bic, fit.mechanism_id)).mechanism_id,
        holdout_scores=holdout,
        holdout_advantage=advantage_evidence,
        n_training_rows=tables.n_training_rows,
        n_training_samples=tables.n_training_samples,
        n_training_censored=tables.n_training_censored,
        n_holdout_rows=tables.n_holdout_rows,
        equivalence_groups=(),
        config=_comparison_config(
            n_starts=starts,
            seed=resolved_seed,
            alpha=resolved_alpha,
            advantage_nats=advantage,
            coefficient_floor=floor,
        ),
        diagnostics=diagnostics,
    )


# ---------------------------------------------------------------------------
# Edge evidence


@dataclass(frozen=True)
class EdgeEvidence:
    """Decision evidence for one declared regulatory edge (``C -> A``)."""

    edge: tuple[str, str]
    inhibited_channel: str
    status: str
    selected_mechanism: str | None
    edge_coefficient_name: str
    edge_coefficient_estimate: float | None
    edge_coefficient_bound: float
    edge_coefficient_at_bound: tuple[str, ...]
    lrt_method: str
    lrt_statistics: Mapping[str, float]
    lrt_p_values: Mapping[str, float]
    lrt_holm_p_values: Mapping[str, float]
    lrt_bootstrap_p_value: float | None
    holdout_advantage_vs_null: float
    holdout_advantage_vs_null_lower_bound: float
    holdout_advantage_vs_direction: Mapping[str, float]
    holdout_advantage_vs_direction_lower_bounds: Mapping[str, float]
    direction_error: bool
    direction_competitor: str | None
    criteria: Mapping[str, bool]
    calibration: Mapping[str, Mapping[str, Any]]
    profile_status: str
    reason: str

    def __post_init__(self) -> None:
        if tuple(self.edge) != PRIMARY_EDGE:
            _fail("E-REF-001", "/edge", "the declared C -> A edge", self.edge, stage="claim")
        if self.status not in EDGE_STATUSES:
            _fail("E-CLAIM-001", "/status", "a declared edge status", self.status, stage="claim")
        if self.selected_mechanism is not None and self.selected_mechanism not in CANDIDATE_MECHANISM_IDS:
            _fail(
                "E-REF-001", "/selected_mechanism", "a declared candidate or None",
                self.selected_mechanism, stage="claim",
            )
        if self.edge_coefficient_estimate is not None:
            object.__setattr__(
                self, "edge_coefficient_estimate",
                _finite(self.edge_coefficient_estimate, "/edge_coefficient_estimate"),
            )
        object.__setattr__(
            self, "edge_coefficient_bound",
            _finite(self.edge_coefficient_bound, "/edge_coefficient_bound"),
        )
        object.__setattr__(self, "edge_coefficient_at_bound", tuple(self.edge_coefficient_at_bound))
        object.__setattr__(self, "lrt_statistics", freeze_value(dict(self.lrt_statistics)))
        object.__setattr__(self, "lrt_p_values", freeze_value(dict(self.lrt_p_values)))
        object.__setattr__(self, "lrt_holm_p_values", freeze_value(dict(self.lrt_holm_p_values)))
        if self.lrt_bootstrap_p_value is not None:
            object.__setattr__(
                self, "lrt_bootstrap_p_value",
                _probability(self.lrt_bootstrap_p_value, "/lrt_bootstrap_p_value"),
            )
        object.__setattr__(
            self, "holdout_advantage_vs_null",
            _finite(self.holdout_advantage_vs_null, "/holdout_advantage_vs_null"),
        )
        object.__setattr__(
            self, "holdout_advantage_vs_null_lower_bound",
            _finite(self.holdout_advantage_vs_null_lower_bound, "/holdout_advantage_vs_null_lower_bound"),
        )
        object.__setattr__(
            self, "holdout_advantage_vs_direction",
            freeze_value(dict(self.holdout_advantage_vs_direction)),
        )
        object.__setattr__(
            self, "holdout_advantage_vs_direction_lower_bounds",
            freeze_value(dict(self.holdout_advantage_vs_direction_lower_bounds)),
        )
        if not isinstance(self.direction_error, bool):
            _fail("E-SCHEMA-001", "/direction_error", "a boolean", self.direction_error, stage="claim")
        if self.direction_competitor is not None and self.direction_competitor not in DIRECTION_COMPETITORS:
            _fail("E-REF-001", "/direction_competitor", "M2, M3 or None", self.direction_competitor, stage="claim")
        criteria = _mapping(self.criteria, "/criteria")
        if not all(isinstance(value, bool) for value in criteria.values()):
            _fail("E-SCHEMA-001", "/criteria", "boolean criterion flags", dict(criteria), stage="claim")
        object.__setattr__(self, "criteria", freeze_value(dict(criteria)))
        object.__setattr__(self, "calibration", freeze_value(dict(self.calibration)))
        object.__setattr__(self, "profile_status", str(self.profile_status))
        object.__setattr__(self, "reason", str(self.reason))

    @property
    def digest(self) -> str:
        return stable_digest(_digestable(self))


def _information_criteria_lrt(
    fits: Mapping[str, CandidateFit],
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    statistics: dict[str, float] = {}
    p_values: dict[str, float] = {}
    for mechanism_id in ("M1", "M2", "M3"):
        statistic = boundary_lrt_statistic(fits["M0"].nll, fits[mechanism_id].nll)
        statistics[mechanism_id] = statistic
        p_values[mechanism_id] = boundary_lrt_p_value(statistic)
    holm = dict(holm_adjust(p_values))
    return statistics, p_values, holm


def _calibration_summary(comparison: CandidateComparison) -> tuple[dict[str, Mapping[str, Any]], bool, tuple[str, ...]]:
    if "M1" not in comparison.holdout_scores or "M0" not in comparison.holdout_scores:
        return {}, False, ()
    split_ids = tuple(sorted(comparison.holdout_scores["M1"]))
    calibration: dict[str, Mapping[str, Any]] = {}
    for split in split_ids:
        score = comparison.holdout_scores["M1"][split]
        calibration[split] = freeze_value(
            {
                "coverage_90": score.coverage_90,
                "coverage_deviation": score.coverage_deviation,
                "calibration_pass": score.calibration_pass,
                "calibration_tolerance": score.calibration_tolerance,
                "n_rows": score.n_rows,
                "n_samples": score.n_samples,
                "mean_log_predictive_density": score.mean_log_predictive_density,
                "n_impossible": score.n_impossible,
            }
        )
    calibrated = bool(split_ids) and all(
        bool(comparison.holdout_scores["M1"][split].calibration_pass) for split in split_ids
    )
    return calibration, calibrated, split_ids


def _edge_evidence(
    comparison: CandidateComparison,
    *,
    alpha: float,
    advantage_nats: float,
    coefficient_floor: float,
    bootstrap_p_value: float | None,
    lrt_method: str,
) -> EdgeEvidence:
    fits = {fit.mechanism_id: fit for fit in comparison.candidate_fits}
    selected = comparison.selected_mechanism
    statistics, p_values, holm = _information_criteria_lrt(fits)
    m1 = fits["M1"]
    gamma = float(m1.parameters.get("gamma", 0.0))
    gamma_at_bound = tuple(item for item in m1.at_bounds if item.startswith("gamma:"))
    all_numeric_ok = all(fit.numeric_status == "OK" for fit in comparison.candidate_fits)
    all_converged = all(fit.converged for fit in comparison.candidate_fits)
    all_started = all(fit.n_starts_converged >= 1 for fit in comparison.candidate_fits)
    advantage = comparison.holdout_advantage
    calibration, calibrated, split_ids = _calibration_summary(comparison)

    criteria = {
        "selected_m1": selected == "M1",
        "lrt_significant": float(holm.get("M1", 1.0)) < alpha,
        "edge_coefficient_positive": gamma > coefficient_floor,
        "edge_coefficient_interior": not gamma_at_bound,
        "holdout_beats_null": (
            advantage.vs_null_mean >= advantage_nats and advantage.vs_null_lower_bound > 0.0
        ),
        "holdout_beats_direction": all(
            advantage.vs_direction_mean[mechanism_id] >= advantage_nats
            and advantage.vs_direction_lower_bound[mechanism_id] >= advantage_nats
            for mechanism_id in DIRECTION_COMPETITORS
        ),
        "holdout_calibrated": calibrated,
        "fits_converged": all_numeric_ok and all_converged and all_started,
    }
    direction_competitor = selected if selected in DIRECTION_COMPETITORS else None
    direction_error = direction_competitor is not None
    if all(criteria.values()):
        status = "DISCOVERED"
        reason = (
            "BIC selects M1; the Holm-adjusted zero-boundary LRT rejects gamma=0; the fitted "
            "coefficient is strictly positive and interior; M1 beats M0 and both wrong-direction "
            f"candidates on the frozen holdouts with paired advantage at least {advantage_nats:g} "
            "nats per independent sample; both declared holdouts are calibrated."
        )
    elif not split_ids:
        status = "INCONCLUSIVE"
        reason = "the declared holdouts are missing from the dataset; the edge cannot be decided"
    elif not criteria["fits_converged"]:
        status = "INCONCLUSIVE"
        reason = "at least one candidate fit is not converged or is numerically unresolved"
    elif selected == "M1":
        status = "INCONCLUSIVE"
        failed = sorted(name for name, value in criteria.items() if not value)
        reason = f"BIC selects M1 but the declared discovery criteria fail: {', '.join(failed)}"
    elif selected in DIRECTION_COMPETITORS:
        competitor_mean = advantage.vs_direction_mean[selected]
        competitor_lower = advantage.vs_direction_lower_bound[selected]
        decisive = competitor_mean < advantage_nats and statistics.get(selected, 0.0) > 0.0
        if decisive:
            status = "ABSENT"
            reason = (
                f"the tested edge C->A is not supported: BIC selects {selected} "
                f"({DIRECTION_COMPETITORS[selected][0]} -> {DIRECTION_COMPETITORS[selected][1]}), and M1 "
                f"offers no decisive holdout advantage over it ({competitor_mean:.6g} nats, "
                f"lower bound {competitor_lower:.6g})"
            )
        else:
            status = "INCONCLUSIVE"
            reason = (
                f"a wrong-direction candidate ({selected}) is selected, but its holdout advantage "
                f"({competitor_mean:.6g} nats, lower bound {competitor_lower:.6g}) is not decisive"
            )
    elif selected == "M0":
        conflict = float(holm.get("M1", 1.0)) < alpha and (
            advantage.vs_null_mean >= advantage_nats or advantage.vs_null_lower_bound > 0.0
        )
        if conflict:
            status = "INCONCLUSIVE"
            reason = (
                "BIC selects the no-feedback baseline M0 while the boundary LRT and/or the holdout "
                "advantage favour M1; the declared criteria conflict"
            )
        elif (
            statistics.get("M1", 0.0) <= 0.0 or float(holm.get("M1", 1.0)) >= alpha
        ) and advantage.vs_null_mean < advantage_nats:
            status = "ABSENT"
            reason = (
                "the tested edge C->A is not supported: the no-feedback baseline M0 is selected, "
                "the zero-boundary LRT does not reject gamma=0, and the holdout gives M1 no decisive "
                "advantage"
            )
        else:
            status = "INCONCLUSIVE"
            reason = "BIC selects M0 but the edge evidence is not clean enough for an ABSENT verdict"
    else:
        status = "INCONCLUSIVE"
        reason = "the candidate comparison does not satisfy the declared edge criteria"

    return EdgeEvidence(
        edge=PRIMARY_EDGE,
        inhibited_channel="source_A",
        status=status,
        selected_mechanism=selected,
        edge_coefficient_name="gamma",
        edge_coefficient_estimate=gamma if m1.k_free >= 3 else None,
        edge_coefficient_bound=_GAMMA_UPPER_BOUND,
        edge_coefficient_at_bound=gamma_at_bound,
        lrt_method=lrt_method,
        lrt_statistics=statistics,
        lrt_p_values=p_values,
        lrt_holm_p_values=holm,
        lrt_bootstrap_p_value=bootstrap_p_value,
        holdout_advantage_vs_null=advantage.vs_null_mean,
        holdout_advantage_vs_null_lower_bound=advantage.vs_null_lower_bound,
        holdout_advantage_vs_direction=advantage.vs_direction_mean,
        holdout_advantage_vs_direction_lower_bounds=advantage.vs_direction_lower_bound,
        direction_error=direction_error,
        direction_competitor=direction_competitor,
        criteria=criteria,
        calibration=calibration,
        profile_status="PENDING_I3_PROFILE",
        reason=reason,
    )


# ---------------------------------------------------------------------------
# Optional parametric bootstrap LRT


def _resample_training_observations(
    tables: _ObservationTables,
    mechanism_id: str,
    parameters: Mapping[str, float],
    kinetics: DeclaredKinetics,
    forward_map: ForwardMap,
    rng: np.random.Generator,
) -> _ObservationTables:
    """Draw one synthetic observation table from the declared intensity model.

    Only the training readouts are redrawn; the technical-missingness mask, the
    holdout rows and the design times are preserved exactly, so the refit sees
    the same design that generated the observed data.
    """

    groups = []
    for group in tables.groups:
        observed = list(group.observed_intensity)
        censored = list(group.censored)
        mask = group.training_mask
        if np.any(mask):
            states = _group_states(group, mechanism_id, parameters, kinetics, forward_map)
            medians = _group_medians(group, states)
            for index in range(group.row_count):
                if not mask[index]:
                    continue
                median = float(medians[index])
                if median <= 0.0:
                    observed[index] = group.detection_limit
                    censored[index] = True
                    continue
                draw = median * math.exp(group.sigma * float(rng.standard_normal()))
                if draw < group.detection_limit:
                    observed[index] = group.detection_limit
                    censored[index] = True
                else:
                    observed[index] = float(draw)
                    censored[index] = False
        groups.append(
            replace(group, observed_intensity=tuple(float(value) for value in observed),
                    censored=tuple(bool(value) for value in censored))
        )
    return replace(tables, groups=tuple(groups))


def _parametric_bootstrap_lrt(
    comparison: CandidateComparison,
    tables: _ObservationTables,
    kinetics: DeclaredKinetics,
    *,
    observed_statistic: float,
    replicates: int,
    seed: int,
    optimization_forward_map: ForwardMap,
    reported_forward_map: ForwardMap,
    max_iterations: int,
) -> tuple[float, int]:
    """Null-parametric bootstrap p-value of the nested boundary LRT.

    Each replicate redraws the training observations from the fitted null (M0)
    model on the same design, refits M0 and M1 from the observed optima, and
    recomputes the boundary statistic.  The Monte Carlo p-value is
    ``(1 + exceedances) / (B + 1)``.
    """

    null_fit = comparison.fit_for("M0")
    alternative_fit = comparison.fit_for("M1")
    null_start = np.asarray(
        [null_fit.parameters[name] for name in candidate_free_parameters("M0")], dtype=float,
    )
    alternative_start = np.asarray(
        [alternative_fit.parameters[name] for name in candidate_free_parameters("M1")], dtype=float,
    )
    exceedances = 0
    for replicate_index in range(replicates):
        sequence = np.random.SeedSequence(entropy=int(seed), spawn_key=(1000 + replicate_index,))
        rng = np.random.Generator(np.random.PCG64(sequence))
        synthetic = _resample_training_observations(
            tables, "M0", null_fit.parameters, kinetics, reported_forward_map, rng,
        )
        null_refit = _fit_with_tables(
            "M0",
            synthetic,
            kinetics,
            n_starts=1,
            seed=seed + replicate_index + 1,
            forward_map=optimization_forward_map,
            reported_forward_map=reported_forward_map,
            max_iterations=max_iterations,
            start_vectors=(null_start,),
            compute_gradient=False,
        )
        alternative_refit = _fit_with_tables(
            "M1",
            synthetic,
            kinetics,
            n_starts=1,
            seed=seed + replicate_index + 1,
            forward_map=optimization_forward_map,
            reported_forward_map=reported_forward_map,
            max_iterations=max_iterations,
            start_vectors=(alternative_start,),
            compute_gradient=False,
        )
        statistic = boundary_lrt_statistic(null_refit.nll, alternative_refit.nll)
        if statistic >= observed_statistic:
            exceedances += 1
    return (1.0 + exceedances) / (1.0 + replicates), exceedances


# ---------------------------------------------------------------------------
# Discovery report


def _claim_status(edge_status: str, fits: Sequence[CandidateFit]) -> str:
    if edge_status == "DISCOVERED":
        return "RECOVERED_WITHIN_CANDIDATE_SET"
    if edge_status == "ABSENT":
        return "FAIL"
    if edge_status == "NOT_TESTABLE":
        return "NOT_TESTABLE"
    numeric = any(fit.numeric_status != "OK" or not fit.converged for fit in fits)
    return "NUMERICALLY_UNRESOLVED" if numeric else "NOT_TESTABLE"


def _data_summary(dataset: BenchmarkDataset, tables: _ObservationTables) -> Mapping[str, Any]:
    observables = sorted(
        {
            observable.observable_id
            for panel in dataset.panels
            for observable in panel.observables
        }
    )
    contributions = tuple(
        (panel.digest, int(panel.row_count)) for panel in dataset.panels
    )
    return freeze_value(
        {
            "regime_id": dataset.regime_id,
            "n_panels": len(dataset.panels),
            "n_readout_rows": tables.n_rows,
            "observable_ids": tuple(observables),
            "training_splits": tables.training_splits,
            "holdout_splits": tables.holdout_splits,
            "n_training_rows": tables.n_training_rows,
            "n_training_samples": tables.n_training_samples,
            "n_training_censored": tables.n_training_censored,
            "n_training_missing": tables.n_training_missing,
            "n_holdout_rows": tables.n_holdout_rows,
            "n_trials": len(dataset.trial_ids),
            "sampling_time_min": tuple(
                sorted({float(time) for panel in dataset.panels for time in panel.time_min})
            ),
            "likelihood_contribution_digest": stable_digest(contributions),
            "double_counting_rule": (
                "each observed panel readout contributes exactly one likelihood factor; "
                "a pooled observable is one declared row and is never expanded into components"
            ),
        }
    )


def _report_config(
    comparison: CandidateComparison | None,
    *,
    n_starts: int,
    seed: int,
    alpha: float,
    advantage_nats: float,
    coefficient_floor: float,
    bootstrap_replicates: int,
    lrt_method: str,
) -> Mapping[str, Any]:
    base = dict(comparison.config) if comparison is not None else {
        "n_starts": int(n_starts),
        "seed": int(seed),
        "optimizer": "L-BFGS-B",
        "optimization_forward_map": {
            "integrator": DEFAULT_OPTIMIZATION_FORWARD_MAP.integrator,
            "rtol": DEFAULT_OPTIMIZATION_FORWARD_MAP.rtol,
            "atol": DEFAULT_OPTIMIZATION_FORWARD_MAP.atol,
        },
        "reported_forward_map": {
            "integrator": DEFAULT_REPORTED_FORWARD_MAP.integrator,
            "rtol": DEFAULT_REPORTED_FORWARD_MAP.rtol,
            "atol": DEFAULT_REPORTED_FORWARD_MAP.atol,
        },
        "edge_alpha": float(alpha),
        "holdout_advantage_nats": float(advantage_nats),
        "edge_coefficient_floor": float(coefficient_floor),
        "coverage_level": DEFAULT_COVERAGE_LEVEL,
        "coverage_tolerance": DEFAULT_COVERAGE_TOLERANCE,
        "information_criterion": "BIC",
        "effective_sample_rule": "independent conditional measurement readouts",
    }
    base["bootstrap_replicates"] = int(bootstrap_replicates)
    base["lrt_method"] = lrt_method
    return freeze_value(base)


@dataclass(frozen=True)
class DiscoveryReport:
    """One Stage I-2 discovery report for one synthetic dataset.

    ``candidate_ledger`` carries the per-candidate parameters, likelihood,
    information criteria, convergence diagnostics and profile placeholder;
    ``ranking`` carries the BIC/AIC/NLL ranks and deltas; ``edge_evidence``
    carries the ``C -> A`` decision and every criterion that produced it;
    ``holdout_scores`` carries the frozen-holdout predictive evidence.  The
    report is synthetic-only, never a real mechanism claim, and never opens the
    real fitting gate.
    """

    schema: str
    report_id: str
    regime_id: str
    truth_id: str
    design_digest: str
    dataset_digest: str
    trial_ids: tuple[int, ...]
    candidate_ids: tuple[str, ...]
    candidate_ledger: tuple[CandidateFit, ...]
    ranking: tuple[CandidateRank, ...]
    selected_mechanism: str | None
    holdout_scores: Mapping[str, Mapping[str, HoldoutScore]]
    holdout_advantage: HoldoutAdvantage | None
    edge_evidence: EdgeEvidence
    equivalence_groups: tuple[Mapping[str, Any], ...]
    data_summary: Mapping[str, Any]
    config: Mapping[str, Any]
    claim_status: str
    diagnostics: tuple[str, ...]
    synthetic_only: bool = True
    real_data_allowed: bool = False

    def __post_init__(self) -> None:
        for name in ("schema", "report_id", "regime_id", "truth_id", "design_digest", "dataset_digest"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                _fail("E-SCHEMA-001", "/" + name, "a non-empty string", getattr(self, name), stage="schema")
        if self.regime_id not in {"main", "N0", "N1"}:
            _fail("E-REF-001", "/regime_id", "main, N0, or N1", self.regime_id, stage="schema")
        object.__setattr__(self, "trial_ids", tuple(int(value) for value in self.trial_ids))
        object.__setattr__(self, "candidate_ids", tuple(self.candidate_ids))
        object.__setattr__(self, "candidate_ledger", tuple(self.candidate_ledger))
        object.__setattr__(self, "ranking", tuple(self.ranking))
        if not isinstance(self.edge_evidence, EdgeEvidence):
            _fail(
                "E-SCHEMA-001", "/edge_evidence", "an EdgeEvidence",
                type(self.edge_evidence).__name__, stage="schema",
            )
        if self.selected_mechanism is not None and self.selected_mechanism not in CANDIDATE_MECHANISM_IDS:
            _fail(
                "E-REF-001", "/selected_mechanism", "a declared candidate or None",
                self.selected_mechanism, stage="schema",
            )
        if self.candidate_ledger:
            if self.candidate_ids != CANDIDATE_MECHANISM_IDS:
                _fail("E-SCHEMA-001", "/candidate_ids", "the declared M0-M3 order", self.candidate_ids, stage="schema")
            if tuple(fit.mechanism_id for fit in self.candidate_ledger) != CANDIDATE_MECHANISM_IDS:
                _fail("E-SCHEMA-001", "/candidate_ledger", "one fit per declared candidate", None, stage="schema")
            if self.selected_mechanism is None:
                _fail("E-SCHEMA-001", "/selected_mechanism", "the BIC-selected candidate", None, stage="schema")
        elif self.candidate_ids:
            _fail("E-SCHEMA-001", "/candidate_ids", "no candidate IDs without a candidate ledger", None, stage="schema")
        object.__setattr__(self, "holdout_scores", freeze_value(dict(self.holdout_scores)))
        if self.holdout_advantage is not None and not isinstance(self.holdout_advantage, HoldoutAdvantage):
            _fail("E-SCHEMA-001", "/holdout_advantage", "a HoldoutAdvantage or None", None, stage="schema")
        object.__setattr__(self, "equivalence_groups", freeze_value(tuple(self.equivalence_groups)))
        object.__setattr__(self, "data_summary", freeze_value(dict(self.data_summary)))
        object.__setattr__(self, "config", freeze_value(dict(self.config)))
        if self.claim_status not in CLAIM_STATUSES:
            _fail("E-CLAIM-001", "/claim_status", "a declared claim status", self.claim_status, stage="claim")
        object.__setattr__(self, "diagnostics", tuple(str(value) for value in self.diagnostics))
        if not isinstance(self.synthetic_only, bool) or not isinstance(self.real_data_allowed, bool):
            _fail("E-SCHEMA-001", "/synthetic_only", "boolean provenance flags", None, stage="schema")
        if not self.synthetic_only or self.real_data_allowed:
            _fail(
                "E-CLAIM-001", "/real_data_allowed",
                "a synthetic-only report that never opens the real fitting gate", self.real_data_allowed,
                stage="claim",
                remedy="Real-data fitting is a separate G4/G0-reviewed entry point and is not part of I-2.",
            )

    @property
    def edge_status(self) -> str:
        return self.edge_evidence.status

    @property
    def digest(self) -> str:
        return stable_digest(_digestable(self))


def _negative_control_diagnostics(
    dataset: BenchmarkDataset,
    kinetics: DeclaredKinetics,
) -> tuple[str, str, tuple[Mapping[str, Any], ...], tuple[str, ...]]:
    """Return ``(status, reason, equivalence_groups, diagnostics)`` for N0/N1."""

    regime = dataset.regime_id
    diagnostics: list[str] = ["synthetic-only negative control; no candidate is fitted"]
    if regime == "N0":
        levels = tuple(sorted({float(level) for panel in dataset.panels for level in panel.input_level_UM_per_min}))
        equivalence_groups: list[Mapping[str, Any]] = []
        certificate_note = (
            "M4 replaces the feedback with an unknown per-condition effective input "
            "f_j = q_A f(u_j) / (1 + gamma C*_j); the N0 design observes only steady-state A/B/C "
            "and allows the effective input to be unknown, so M1 and M4 have the same steady-state "
            "observation distribution and the C -> A feedback is NOT_TESTABLE regardless of replicates."
        )
        if dataset.truth_id in {"M0", "M1"}:
            truth = truth_for_mechanism(dataset.truth_id)
            differences = []
            for level in levels:
                certificate = steady_state_equivalence(truth, level)
                differences.append(float(certificate.max_abs_difference_UM))
            maximum = max(differences) if differences else 0.0
            if maximum > 1e-9:
                diagnostics.append(f"N0 equivalence certificate residual {maximum:.3e} uM exceeds 1e-9 uM")
            equivalence_groups.append(
                freeze_value(
                    {
                        "kind": "analytic_observation_equivalence",
                        "models": ("M1", "M4"),
                        "design": "N0 steady state only",
                        "mapping": "f_j = q_A f(u_j) / (1 + gamma C*_j)",
                        "input_levels_UM_per_min": levels,
                        "max_abs_difference_UM": float(maximum),
                        "tolerance_UM": 1e-12,
                        "conclusion": "feedback NOT_TESTABLE; extra replicates cannot remove the equivalence",
                    }
                )
            )
        else:
            equivalence_groups.append(
                freeze_value(
                    {
                        "kind": "declared_negative_control",
                        "models": ("M0", "M1", "M2", "M3", "M4"),
                        "design": "N0 steady state only",
                        "conclusion": (
                            "only steady-state A/B/C are observed and the effective input may be unknown; "
                            "the declared M4 family covers the steady-state observation manifold, so the "
                            "C -> A edge is NOT_TESTABLE from this design"
                        ),
                    }
                )
            )
        return "NOT_TESTABLE", certificate_note, tuple(equivalence_groups), tuple(diagnostics)
    # N1 pooled A+B degeneracy
    equivalence_groups = []
    if math.isclose(kinetics.d_A, kinetics.d_B, rel_tol=0.0, abs_tol=1e-15):
        total = kinetics.initial_UM[0] + kinetics.initial_UM[1]
        equivalence_groups.append(
            freeze_value(
                {
                    "kind": "analytic_observable_degeneracy",
                    "models": ("M0", "M1", "M2", "M3"),
                    "observable": "A+B",
                    "design": "N1 pooled A+B with the a_ko_b_block combination arm",
                    "prediction": "(A0 + B0) exp(-d_A t)",
                    "pooled_initial_UM": float(total),
                    "conclusion": (
                        "with q_A = 0, v_BC = 0 and d_A = d_B the pooled A+B trajectory is independent "
                        "of gamma and k_AB, so the C -> A edge is NOT_TESTABLE"
                    ),
                }
            )
        )
        return (
            "NOT_TESTABLE",
            "the N1 pooled A+B observable is exactly degenerate across M0-M3 when d_A = d_B; "
            "the C -> A edge is NOT_TESTABLE and additional replicates cannot break the degeneracy",
            tuple(equivalence_groups),
            tuple(diagnostics),
        )
    diagnostics.append("d_A != d_B; the declared N1 pooled degeneracy construction does not hold")
    equivalence_groups.append(
        freeze_value(
            {
                "kind": "invalid_negative_control",
                "models": ("M0", "M1", "M2", "M3"),
                "observable": "A+B",
                "conclusion": (
                    "the N1 design requires d_A = d_B for the exact pooled degeneracy; with the supplied "
                    "kinetics the degeneracy is not certified and the edge remains NOT_TESTABLE"
                ),
            }
        )
    )
    return (
        "INCONCLUSIVE",
        "the N1 pooled degeneracy requires d_A = d_B; the supplied known kinetics do not satisfy it, "
        "so the negative-control construction is not certified and no discovery is forced",
        tuple(equivalence_groups),
        tuple(diagnostics),
    )


def _not_testable_edge_evidence(
    status: str,
    reason: str,
    equivalence_groups: Sequence[Mapping[str, Any]],
) -> EdgeEvidence:
    del equivalence_groups  # the certificate is carried by DiscoveryReport.equivalence_groups
    return EdgeEvidence(
        edge=PRIMARY_EDGE,
        inhibited_channel="source_A",
        status=status,
        selected_mechanism=None,
        edge_coefficient_name="gamma",
        edge_coefficient_estimate=None,
        edge_coefficient_bound=_GAMMA_UPPER_BOUND,
        edge_coefficient_at_bound=(),
        lrt_method="none_not_testable_design",
        lrt_statistics={},
        lrt_p_values={},
        lrt_holm_p_values={},
        lrt_bootstrap_p_value=None,
        holdout_advantage_vs_null=0.0,
        holdout_advantage_vs_null_lower_bound=0.0,
        holdout_advantage_vs_direction={mechanism_id: 0.0 for mechanism_id in DIRECTION_COMPETITORS},
        holdout_advantage_vs_direction_lower_bounds={mechanism_id: 0.0 for mechanism_id in DIRECTION_COMPETITORS},
        direction_error=False,
        direction_competitor=None,
        criteria={},
        calibration={},
        profile_status="PENDING_I3_PROFILE",
        reason=reason,
    )


def _negative_control_report(
    dataset: BenchmarkDataset,
    kinetics: DeclaredKinetics,
    tables: _ObservationTables,
    *,
    n_starts: int,
    seed: int,
    alpha: float,
    advantage_nats: float,
    coefficient_floor: float,
    bootstrap_replicates: int,
) -> DiscoveryReport:
    status, reason, equivalence_groups, diagnostics = _negative_control_diagnostics(dataset, kinetics)
    if bootstrap_replicates > 0:
        diagnostics = diagnostics + (
            "a parametric bootstrap LRT is not applicable to a design declared NOT_TESTABLE",
        )
    edge = _not_testable_edge_evidence(status, reason, equivalence_groups)
    # A negative control never supports the tested edge: both NOT_TESTABLE and
    # the uncertified N1 variant map to the NOT_TESTABLE claim vocabulary.
    claim_status = "NOT_TESTABLE"
    report_id = f"stage_i_discovery:{dataset.regime_id}:{dataset.truth_id}:{dataset.digest[:16]}"
    return DiscoveryReport(
        schema=DISCOVERY_SCHEMA,
        report_id=report_id,
        regime_id=dataset.regime_id,
        truth_id=dataset.truth_id,
        design_digest=dataset.design_digest,
        dataset_digest=dataset.digest,
        trial_ids=dataset.trial_ids,
        candidate_ids=(),
        candidate_ledger=(),
        ranking=(),
        selected_mechanism=None,
        holdout_scores={},
        holdout_advantage=None,
        edge_evidence=edge,
        equivalence_groups=equivalence_groups,
        data_summary=_data_summary(dataset, tables),
        config=_report_config(
            None,
            n_starts=n_starts,
            seed=seed,
            alpha=alpha,
            advantage_nats=advantage_nats,
            coefficient_floor=coefficient_floor,
            bootstrap_replicates=0,
            lrt_method="none_not_testable_design",
        ),
        claim_status=claim_status,
        diagnostics=diagnostics,
        synthetic_only=True,
        real_data_allowed=False,
    )


def discover(
    dataset: BenchmarkDataset,
    *,
    kinetics: DeclaredKinetics | None = None,
    n_starts: int = DEFAULT_MULTI_STARTS,
    seed: int = DEFAULT_SEED,
    alpha: float = DEFAULT_EDGE_ALPHA,
    advantage_nats: float = DEFAULT_HOLDOUT_ADVANTAGE_NATS,
    coefficient_floor: float = DEFAULT_EDGE_COEFFICIENT_FLOOR,
    forward_map: ForwardMap | None = None,
    reported_forward_map: ForwardMap | None = None,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    bootstrap_replicates: int = 0,
) -> DiscoveryReport:
    """Run the Stage I-2 discovery engine on one synthetic benchmark dataset.

    The main regime fits and ranks ``M0``-``M3``, compares the declared edge
    ``C -> A`` and returns a frozen :class:`DiscoveryReport`.  The negative
    controls ``N0``/``N1`` are *not fitted*: they return ``NOT_TESTABLE`` with
    the declared analytic equivalence/degeneracy certificate, so a discovery
    can never be forced on them.  Everything is deterministic for a fixed
    ``seed`` and synthetic only.
    """

    if not isinstance(dataset, BenchmarkDataset):
        _fail("E-SCHEMA-001", "/dataset", "a BenchmarkDataset", type(dataset).__name__, stage="schema")
    resolved_kinetics, starts, resolved_seed, optimization_map, reported_map, iterations = _resolve_fit_inputs(
        kinetics, forward_map, reported_forward_map, n_starts, seed, max_iterations,
    )
    resolved_alpha = _probability(alpha, "/alpha")
    advantage = _finite(advantage_nats, "/advantage_nats", nonnegative=True)
    floor = _finite(coefficient_floor, "/coefficient_floor", nonnegative=True)
    replicates = _nonnegative_int(bootstrap_replicates, "/bootstrap_replicates")
    tables = _build_observation_tables(dataset)
    if dataset.regime_id in {"N0", "N1"}:
        return _negative_control_report(
            dataset,
            resolved_kinetics,
            tables,
            n_starts=starts,
            seed=resolved_seed,
            alpha=resolved_alpha,
            advantage_nats=advantage,
            coefficient_floor=floor,
            bootstrap_replicates=replicates,
        )
    comparison = compare_candidates(
        dataset,
        kinetics=resolved_kinetics,
        n_starts=starts,
        seed=resolved_seed,
        alpha=resolved_alpha,
        advantage_nats=advantage,
        coefficient_floor=floor,
        forward_map=optimization_map,
        reported_forward_map=reported_map,
        max_iterations=iterations,
    )
    observed_statistic = boundary_lrt_statistic(
        comparison.fit_for("M0").nll, comparison.fit_for("M1").nll,
    )
    bootstrap_p_value: float | None = None
    if replicates > 0:
        bootstrap_p_value, _ = _parametric_bootstrap_lrt(
            comparison,
            tables,
            resolved_kinetics,
            observed_statistic=observed_statistic,
            replicates=replicates,
            seed=resolved_seed,
            optimization_forward_map=optimization_map,
            reported_forward_map=reported_map,
            max_iterations=iterations,
        )
        lrt_method = "asymptotic_boundary_chi2+parametric_bootstrap"
    else:
        lrt_method = "asymptotic_boundary_chi2"
    edge = _edge_evidence(
        comparison,
        alpha=resolved_alpha,
        advantage_nats=advantage,
        coefficient_floor=floor,
        bootstrap_p_value=bootstrap_p_value,
        lrt_method=lrt_method,
    )
    diagnostics = list(comparison.diagnostics)
    if replicates > 0 and bootstrap_p_value is not None:
        diagnostics.append(
            f"parametric bootstrap LRT with {replicates} null replicates: p = {bootstrap_p_value:.6g}"
        )
    return DiscoveryReport(
        schema=DISCOVERY_SCHEMA,
        report_id=f"stage_i_discovery:{dataset.regime_id}:{dataset.truth_id}:{dataset.digest[:16]}",
        regime_id=dataset.regime_id,
        truth_id=dataset.truth_id,
        design_digest=dataset.design_digest,
        dataset_digest=dataset.digest,
        trial_ids=dataset.trial_ids,
        candidate_ids=CANDIDATE_MECHANISM_IDS,
        candidate_ledger=comparison.candidate_fits,
        ranking=comparison.ranking,
        selected_mechanism=comparison.selected_mechanism,
        holdout_scores=comparison.holdout_scores,
        holdout_advantage=comparison.holdout_advantage,
        edge_evidence=edge,
        equivalence_groups=comparison.equivalence_groups,
        data_summary=_data_summary(dataset, tables),
        config=_report_config(
            comparison,
            n_starts=starts,
            seed=resolved_seed,
            alpha=resolved_alpha,
            advantage_nats=advantage,
            coefficient_floor=floor,
            bootstrap_replicates=replicates,
            lrt_method=lrt_method,
        ),
        claim_status=_claim_status(edge.status, comparison.candidate_fits),
        diagnostics=tuple(diagnostics),
        synthetic_only=True,
        real_data_allowed=False,
    )


def discover_trials(
    datasets: Sequence[BenchmarkDataset],
    **kwargs: Any,
) -> tuple[DiscoveryReport, ...]:
    """Run :func:`discover` independently on each declared trial dataset."""

    trials = tuple(datasets)
    if not trials:
        _fail("E-SCHEMA-001", "/datasets", "a non-empty sequence of trial datasets", None, stage="schema")
    for dataset in trials:
        if not isinstance(dataset, BenchmarkDataset):
            _fail("E-SCHEMA-001", "/datasets", "BenchmarkDataset instances", type(dataset).__name__, stage="schema")
    return tuple(discover(dataset, **kwargs) for dataset in trials)


# ---------------------------------------------------------------------------
# Trial aggregation (binomial Wilson intervals)


def wilson_interval(
    successes: int,
    total: int,
    *,
    z: float = _NORMAL_95_QUANTILE,
) -> tuple[float, float]:
    """Two-sided Wilson score interval of a binomial proportion."""

    count = _nonnegative_int(successes, "/successes")
    trials = _nonnegative_int(total, "/total")
    if count > trials:
        _fail("E-NUM-001", "/successes", "a count at most the trial total", (count, trials), stage="claim")
    quantile = _finite(z, "/z", positive=True)
    if trials == 0:
        return 0.0, 1.0
    proportion = count / trials
    denominator = 1.0 + quantile * quantile / trials
    center = (proportion + quantile * quantile / (2.0 * trials)) / denominator
    half_width = (
        quantile
        * math.sqrt(proportion * (1.0 - proportion) / trials + quantile * quantile / (4.0 * trials * trials))
        / denominator
    )
    lower = 0.0 if count == 0 else max(0.0, float(center - half_width))
    upper = 1.0 if count == trials else min(1.0, float(center + half_width))
    return lower, upper


@dataclass(frozen=True)
class RateEstimate:
    """A binomial rate with its Wilson interval and the contributing counts."""

    label: str
    successes: int
    total: int
    rate: float
    wilson_low: float
    wilson_high: float
    z: float

    def __post_init__(self) -> None:
        if not isinstance(self.label, str) or not self.label:
            _fail("E-SCHEMA-001", "/label", "a non-empty label", self.label, stage="schema")
        _nonnegative_int(self.successes, "/successes")
        _nonnegative_int(self.total, "/total")
        if self.successes > self.total:
            _fail(
                "E-NUM-001", "/successes", "a count at most the trial total",
                (self.successes, self.total), stage="claim",
            )
        object.__setattr__(self, "rate", _finite(self.rate, "/rate"))
        object.__setattr__(self, "wilson_low", _finite(self.wilson_low, "/wilson_low"))
        object.__setattr__(self, "wilson_high", _finite(self.wilson_high, "/wilson_high"))
        object.__setattr__(self, "z", _finite(self.z, "/z", positive=True))
        if not self.wilson_low <= self.rate <= 1.0 or not 0.0 <= self.wilson_low <= self.wilson_high <= 1.0:
            _fail(
                "E-NUM-001", "/rate", "an estimate inside its interval in [0, 1]",
                (self.rate, self.wilson_low, self.wilson_high), stage="claim",
            )

    @classmethod
    def from_counts(
        cls,
        label: str,
        successes: int,
        total: int,
        *,
        z: float = _NORMAL_95_QUANTILE,
    ) -> "RateEstimate":
        interval = wilson_interval(successes, total, z=z)
        rate = float(successes) / float(total) if total else 0.0
        return cls(
            label=label,
            successes=int(successes),
            total=int(total),
            rate=rate,
            wilson_low=interval[0],
            wilson_high=interval[1],
            z=float(z),
        )

    @property
    def digest(self) -> str:
        return stable_digest(self)


@dataclass(frozen=True)
class TrialAggregation:
    """Binomial aggregation of independent per-trial discovery decisions.

    ``recovery`` is the fraction of ``M1``-generating trials whose report says
    ``DISCOVERED``; ``false_positive`` is the fraction of ``M0``/``M2``/``M3``
    generating trials that wrongly say ``DISCOVERED`` (per truth and pooled);
    ``direction_error`` is the fraction of trials that select a wrong-direction
    mechanism instead of ``M1``; ``not_testable``/``inconclusive`` count the
    declared refusal categories.  Every rate carries a binomial Wilson 95%
    interval, which is the only interval the fixed smoke grid reports.
    """

    schema: str
    report_count: int
    truth_ids: tuple[str, ...]
    recovery: RateEstimate
    false_positive: Mapping[str, RateEstimate]
    direction_error: RateEstimate
    direction_error_under_m1: RateEstimate
    not_testable: RateEstimate
    inconclusive: RateEstimate
    by_truth: Mapping[str, Mapping[str, int]]
    report_digests: tuple[str, ...]
    seeds: tuple[int, ...]

    def __post_init__(self) -> None:
        _positive_int(self.report_count, "/report_count")
        object.__setattr__(self, "truth_ids", tuple(self.truth_ids))
        object.__setattr__(self, "report_digests", tuple(self.report_digests))
        object.__setattr__(self, "seeds", tuple(int(value) for value in self.seeds))
        for name in ("recovery", "direction_error", "direction_error_under_m1", "not_testable", "inconclusive"):
            if not isinstance(getattr(self, name), RateEstimate):
                _fail("E-SCHEMA-001", "/" + name, "a RateEstimate", None, stage="claim")
        false_positive = _mapping(self.false_positive, "/false_positive")
        if not all(isinstance(value, RateEstimate) for value in false_positive.values()):
            _fail("E-SCHEMA-001", "/false_positive", "RateEstimate values", None, stage="claim")
        object.__setattr__(self, "false_positive", freeze_value(dict(false_positive)))
        by_truth = _mapping(self.by_truth, "/by_truth")
        object.__setattr__(self, "by_truth", freeze_value(dict(by_truth)))
        if len(self.report_digests) != self.report_count:
            _fail("E-SCHEMA-001", "/report_digests", "one digest per report", None, stage="claim")

    @property
    def digest(self) -> str:
        return stable_digest(_digestable(self))


def aggregate_trials(
    reports: Sequence[DiscoveryReport],
    *,
    z: float = _NORMAL_95_QUANTILE,
) -> TrialAggregation:
    """Aggregate independent per-trial discovery reports into binomial rates."""

    trials = tuple(reports)
    if not trials:
        _fail("E-SCHEMA-001", "/reports", "a non-empty sequence of discovery reports", None, stage="claim")
    if not all(isinstance(report, DiscoveryReport) for report in trials):
        _fail("E-SCHEMA-001", "/reports", "DiscoveryReport instances", None, stage="claim")
    quantile = _finite(z, "/z", positive=True)
    truth_ids = tuple(sorted({report.truth_id for report in trials}))
    statuses = EDGE_STATUSES

    def count(predicate: Any) -> int:
        return sum(1 for report in trials if predicate(report))

    m1_trials = tuple(report for report in trials if report.truth_id == "M1")
    recovery = RateEstimate.from_counts(
        "recovery", count(lambda report: report.truth_id == "M1" and report.edge_status == "DISCOVERED"),
        len(m1_trials), z=quantile,
    )
    false_positive: dict[str, RateEstimate] = {}
    control_truths = tuple(truth for truth in ("M0", "M2", "M3") if truth in truth_ids)
    for truth in control_truths:
        subset = tuple(report for report in trials if report.truth_id == truth)
        false_positive[truth] = RateEstimate.from_counts(
            f"false_positive_{truth}",
            sum(1 for report in subset if report.edge_status == "DISCOVERED"),
            len(subset), z=quantile,
        )
    control_subset = tuple(report for report in trials if report.truth_id in {"M0", "M2", "M3"})
    false_positive["pooled"] = RateEstimate.from_counts(
        "false_positive_pooled",
        sum(1 for report in control_subset if report.edge_status == "DISCOVERED"),
        len(control_subset), z=quantile,
    )
    direction_error = RateEstimate.from_counts(
        "direction_error",
        count(lambda report: report.edge_evidence.direction_error),
        len(trials), z=quantile,
    )
    direction_error_under_m1 = RateEstimate.from_counts(
        "direction_error_under_m1",
        sum(1 for report in m1_trials if report.edge_evidence.direction_error),
        len(m1_trials), z=quantile,
    )
    not_testable = RateEstimate.from_counts(
        "not_testable", count(lambda report: report.edge_status == "NOT_TESTABLE"), len(trials), z=quantile,
    )
    inconclusive = RateEstimate.from_counts(
        "inconclusive", count(lambda report: report.edge_status == "INCONCLUSIVE"), len(trials), z=quantile,
    )
    by_truth: dict[str, dict[str, int]] = {}
    for truth in truth_ids:
        subset = tuple(report for report in trials if report.truth_id == truth)
        by_truth[truth] = {status: sum(1 for report in subset if report.edge_status == status) for status in statuses}
    seeds = tuple(sorted({int(report.config["seed"]) for report in trials}))
    return TrialAggregation(
        schema=AGGREGATION_SCHEMA,
        report_count=len(trials),
        truth_ids=truth_ids,
        recovery=recovery,
        false_positive=false_positive,
        direction_error=direction_error,
        direction_error_under_m1=direction_error_under_m1,
        not_testable=not_testable,
        inconclusive=inconclusive,
        by_truth=by_truth,
        report_digests=tuple(report.digest for report in trials),
        seeds=seeds,
    )


__all__ = [
    "AGGREGATION_SCHEMA",
    "CANDIDATE_MECHANISM_IDS",
    "CLAIM_STATUSES",
    "COMPARISON_SCHEMA",
    "DEFAULT_COVERAGE_LEVEL",
    "DEFAULT_COVERAGE_TOLERANCE",
    "DEFAULT_EDGE_ALPHA",
    "DEFAULT_EDGE_COEFFICIENT_FLOOR",
    "DEFAULT_FORWARD_MAP_TOLERANCE",
    "DEFAULT_HOLDOUT_ADVANTAGE_NATS",
    "DEFAULT_MAX_ITERATIONS",
    "DEFAULT_MULTI_STARTS",
    "DEFAULT_OPTIMIZATION_FORWARD_MAP",
    "DEFAULT_REPORTED_FORWARD_MAP",
    "DEFAULT_SEED",
    "DIRECTION_COMPETITORS",
    "DISCOVERY_SCHEMA",
    "EDGE_STATUSES",
    "PRIMARY_EDGE",
    "CandidateComparison",
    "CandidateFit",
    "CandidateRank",
    "DeclaredKinetics",
    "DiscoveryReport",
    "EdgeEvidence",
    "ForwardMap",
    "HoldoutAdvantage",
    "HoldoutScore",
    "IntensityLogProb",
    "RateEstimate",
    "TrialAggregation",
    "aggregate_trials",
    "boundary_lrt_p_value",
    "boundary_lrt_statistic",
    "candidate_free_parameters",
    "candidate_parameter_bounds",
    "compare_candidates",
    "declared_benchmark_kinetics",
    "declared_kinetics",
    "discover",
    "discover_trials",
    "fit_candidate",
    "holm_adjust",
    "lognormal_intensity_log_prob",
    "simulate_mechanism_states",
    "simulate_mechanism_trajectory",
    "wilson_interval",
]
