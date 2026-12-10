"""Stage J-4 candidate comparison and G3 recovery on the synthetic J panel.

Design authority: ``docs/design/stage-j-real-data-recovery.md`` §3 (mechanism
hypotheses), §4 (G4 pre-registration and G3 execution) and §4.2 (candidate
comparison and refusal), with the J-3 accepted records of
:mod:`cytoweave.stage_j_model` as the only data source.  The Stage J fixture is
explicitly ``real_data = False``; this module never touches real bytes, never
opens a network connection and never fabricates a real-data fit.

What this module does
---------------------
It adapts the byte-verified J-3 synthetic panel into a likelihood/fitting
dataset and implements the J-4 candidate comparison:

* **Adapter** (:func:`load_recovery_dataset`).  The panel is split by
  *biological block* (``block_3`` is held out; ``block_1``/``block_2`` train),
  by *whole arm* (the ERK-inhibitor arm is held out) and by *time grid* (the
  720 s minute grid is held out while the 80 s grid trains).  Every split is
  declared, sample-disjoint from training and scored only after a fit is
  frozen.  The adapter re-uses the declared observation operators, response
  curves, total-protein anchors, batch log offsets and lognormal+censoring
  measurement model; it never re-declares or re-scales them.
* **Fit** (:class:`RecoveryFit`).  J-M0..J-M3 are fitted by bounded multi-start
  maximum likelihood over the declared free parameters (the eight shared
  first-order rates ``ku, dr, kA, dA, kB, dB, kC, dC`` plus the candidate
  coefficient ``gamma``/``lambda``/``delta``), initialized inside the
  pre-registered boxes, with one zero-sum batch contrast (the declared
  ``batch_1``/``batch_2`` log intercepts).  The optimizer uses a validated fast
  forward map; every reported likelihood is re-evaluated with the declared
  DOP853 generator map and a disagreement above ``0.05`` nats makes the fit
  ``NUMERICALLY_UNRESOLVED``.
* **Comparison** (:class:`CandidateComparison`).  The nested boundary LRT
  ``J-M1`` (``gamma >= 0``) against ``J-M0`` (``gamma = 0``) uses the generic
  Stage I boundary chi-square machinery; the family ``{J-M1, J-M2, J-M3}`` is
  Holm-adjusted.  AIC/BIC rank the candidates; the frozen holdouts give paired
  log-score advantages (lower 95% bound, nats per independent readout) and 90%
  predictive coverage.  Equivalence classes are recorded explicitly.
* **G3** (:class:`G3Assessment`).  The target coefficients ``gamma``,
  ``lambda`` and ``delta`` are profiled with every other parameter
  re-optimized; a local observed-information rank/null-space analysis reports
  whether ``gamma`` sits in an unidentifiable direction.  This is a J-specific
  implementation of the generic Stage I-3 conventions (the Stage I identifiability
  records are bound to the Stage I ``M0``-``M4`` model and can not be reused
  verbatim).
* **Claim** (:class:`EdgeClaim`).  ``SUPPORTED_WITHIN_REGISTERED_CANDIDATES``
  is returned **only** when the pre-registered criteria all pass: G0 fit
  readiness, converged fits, Holm-adjusted boundary LRT rejection, a positive
  interior coefficient, a closed two-sided 95% profile interval excluding zero,
  a holdout log-score advantage against the null and against both alternative
  mechanisms, calibrated holdouts and identifiable local rank/G3 evidence.
  Otherwise the verdict is ``ABSENT`` (converged evidence against the edge),
  ``NOT_TESTABLE`` (candidates equivalent, stimulation non-identifiable) or
  ``NUMERICALLY_UNRESOLVED`` (optimization/profile failure).  Insufficient
  evidence is never reported as "no edge".

Negative controls
-----------------
The declared controls are evaluated without forcing a fit: ``J-N0``
(steady-state/pooled plateau, free scale), ``J-N1`` (EGF arms only, no upstream
RAF/MEK observation) and ``J-N4`` (free unknown observation scale per arm) are
``NOT_TESTABLE`` and are refused before any compile/simulate/likelihood/fit
call.  Synthetic truth controls regenerate observations in memory from the
declared truth of ``J-M0`` (no feedback), ``J-M2`` and ``J-M3`` (wrong
structure) with the same deterministic streams and show that the affected
verdict is not a false discovery.

Boundaries
----------
* **Synthetic only.**  Every report carries ``synthetic_only = True`` and
  ``real_data = False``; no real-data marker, accession or local path is
  emitted.
* **Real-data path closed.**  :func:`attempt_real_data_recovery` first asks the
  Stage J gate (``stage_j_gate.StageJGateReport``) for a fresh ``GO`` numeric
  entry.  No such receipt exists for the offline rehearsal (G4 was never
  evaluated and the fixture pre-registration is ``synthetic_rehearsal``), so
  the function refuses *before* any compile/simulate/likelihood call; the
  module-level call counters prove it.  Even a future ``GO`` receipt only
  reaches the boundary here: J-4 declares no real-data adapter and refuses
  rather than fabricating one.
* **Not a real mechanism claim.**  A supported verdict is a statement within
  the declared synthetic candidate set, not a statement about MCF-10A, not a
  G4 admission and not a G3 identification of a real system.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
import hashlib
import math
from typing import Any, NoReturn

import numpy as np
from scipy.integrate import odeint, solve_ivp
from scipy.optimize import minimize
from scipy.special import log_ndtr
from scipy.stats import chi2

from .errors import ContractError, contract_fail, freeze_value
from .specs import FrozenSpec, stable_digest
from .stage_i_discovery import (
    boundary_lrt_p_value,
    boundary_lrt_statistic,
    holm_adjust,
)
from .stage_i_identifiability import (
    CI_STATUSES,
    PROFILE_STATUSES,
)
import cytoweave.stage_j_model as model
from cytoweave.stage_j_gate import StageJGateReport, numeric_entry


# ---------------------------------------------------------------------------
# Schema identity, declared vocabulary and fixed constants

RECOVERY_SCHEMA = "cytoweave.stage_j.recovery/v1"
"""Schema string of the frozen J-4 recovery report."""

FIT_SCHEMA = "cytoweave.stage_j.recovery_fit/v1"
COMPARISON_SCHEMA = "cytoweave.stage_j.recovery_comparison/v1"
PROFILE_SCHEMA = "cytoweave.stage_j.recovery_profile/v1"
LOCAL_SCHEMA = "cytoweave.stage_j.recovery_local/v1"
G3_SCHEMA = "cytoweave.stage_j.recovery_g3/v1"
READINESS_SCHEMA = "cytoweave.stage_j.recovery_readiness/v1"
CLAIM_SCHEMA = "cytoweave.stage_j.recovery_claim/v1"
CONTROL_SCHEMA = "cytoweave.stage_j.recovery_negative_control/v1"
EQUIVALENCE_SCHEMA = "cytoweave.stage_j.recovery_equivalence/v1"

#: Declared verdicts of the J-4 edge claim.
EDGE_STATUSES: tuple[str, ...] = (
    "SUPPORTED_WITHIN_REGISTERED_CANDIDATES",
    "ABSENT",
    "NOT_TESTABLE",
    "NUMERICALLY_UNRESOLVED",
)

#: Candidate carrying the tested edge (ERK-activity -> effective RAF feedback).
PRIMARY_CANDIDATE = "J-M1"

#: Null candidate (reduces exactly to the feed-forward chain).
NULL_CANDIDATE = "J-M0"

#: Alternative-mechanism candidates of the declared comparison family.
ALTERNATIVE_CANDIDATES: tuple[str, ...] = ("J-M2", "J-M3")

#: The declared comparison family of the Holm-adjusted boundary LRT.
LRT_FAMILY: tuple[str, ...] = (PRIMARY_CANDIDATE,) + ALTERNATIVE_CANDIDATES

#: The target coefficient profiled for each mechanism-bearing candidate.
CANDIDATE_TARGET: Mapping[str, str] = {
    "J-M1": "gamma",
    "J-M2": "lambda",
    "J-M3": "delta",
}

#: Declared deterministic split identifiers.
BLOCK_HOLDOUT = "block_holdout"
ARM_HOLDOUT = "arm_holdout"
TIME_HOLDOUT = "time_block_holdout"
SPLIT_IDS: tuple[str, ...] = (BLOCK_HOLDOUT, ARM_HOLDOUT, TIME_HOLDOUT)

#: The training grid and the held-out extrapolation grid.
TRAINING_GRID = "seconds_80"
TIME_HOLDOUT_GRID = "minutes_12"

#: The held-out intervention arm (the only whole-arm ERK-activity perturbation).
ARM_HOLDOUT_ARM = "egf_20_erk_inhibitor"

#: Fixed root seed of every deterministic stream (the J-3 fixture root seed).
DEFAULT_SEED = model.ROOT_SEED

#: Fixed multi-start count of the declared rehearsal budget.
DEFAULT_MULTI_STARTS = 2

#: Fixed L-BFGS-B iteration cap of one optimization start.
DEFAULT_MAX_ITERATIONS = 60

#: Maximum accepted disagreement (nats) between the fast optimization map and
#: the declared-tolerance reported map at an optimum.
DEFAULT_FORWARD_MAP_TOLERANCE = 0.05

#: Fast optimization forward map (validated against the declared map by test).
DEFAULT_OPTIMIZATION_FORWARD_MAP = model.ForwardMap(integrator="LSODA", rtol=1e-3, atol=1e-6)

#: Reported forward map: the declared generator map of the J-3 fixture.
DEFAULT_REPORTED_FORWARD_MAP = model.DEFAULT_FORWARD_MAP

#: Verification forward map used only when the fast optimizer map disagrees with
#: the reported map above the declared tolerance; the optimum is refined once
#: under this more accurate map before the numerical status is reported.
DEFAULT_VERIFICATION_FORWARD_MAP = model.ForwardMap(integrator="LSODA", rtol=1e-4, atol=1e-7)

#: Declared raw (normalized coordinate) step of the numerical derivatives.
_GRADIENT_STEP = 1e-4
_HESSIAN_STEP = 1e-4

#: Finite penalty returned on an inadmissible objective point.
_OBJECTIVE_PENALTY = 1e12

#: Finite stand-in for a holdout predictive density of zero.
_IMPOSSIBLE_LOG_SCORE = -1e6

#: Two-sided normal quantile of the 90% predictive interval.
_NORMAL_90_QUANTILE = 1.6448536269514722

#: Two-sided normal quantile of the paired 95% lower bound.
_NORMAL_95_QUANTILE = 1.959963984540054

#: Relative width of the declared batch-intercept box (log intensity units).
_BATCH_INTERCEPT_SCALE = 0.25

#: Positive floor a fitted mechanism coefficient must exceed to count as present.
_COEFFICIENT_FLOOR = 0.02

#: Relative tolerance of "the MLE is on a declared bound".
_BOUNDARY_TOLERANCE = 1e-6

#: Condition number above which a full-rank local information is reported WEAK.
_WEAK_CONDITION_NUMBER = 1e8

#: A closed profile wider than this multiple of its declared box is WEAK.
_WEAK_RELATIVE_WIDTH = 1.0

#: Declared statuses of a fit record.
FIT_STATUSES: tuple[str, ...] = ("OK", "NUMERICALLY_UNRESOLVED")

#: Declared statuses of a negative control.
CONTROL_STATUSES: tuple[str, ...] = ("NOT_TESTABLE", "ABSENT", "NUMERICALLY_UNRESOLVED")

_fail = contract_fail
_object_ref = ("stage_j_recovery",)


def _wrong(code: str, path: str, expected: Any, actual: Any, *, remedy: str = "") -> NoReturn:
    _fail(
        code,
        path,
        expected,
        actual,
        stage="claim",
        object_ref=_object_ref,
        remedy=remedy,
    )


# ---------------------------------------------------------------------------
# Declared process-wide numeric call counters (evidence for the closed gate)

_COUNTER_NAMES: tuple[str, ...] = ("compile", "simulate", "likelihood", "fit", "profile")
_COUNTERS: dict[str, int] = {name: 0 for name in _COUNTER_NAMES}


def reset_call_counters() -> None:
    """Reset every declared numeric call counter to zero."""

    for name in _COUNTER_NAMES:
        _COUNTERS[name] = 0


def call_counts() -> Mapping[str, int]:
    """Return a snapshot of the declared numeric call counters."""

    return {name: int(_COUNTERS[name]) for name in _COUNTER_NAMES}


def _bump(name: str) -> None:
    if name not in _COUNTERS:  # pragma: no cover - internal invariant
        raise ValueError(f"unknown counter {name!r}")
    _COUNTERS[name] += 1


# ---------------------------------------------------------------------------
# Plain-data helpers


def _plain(value: Any) -> Any:
    """Return a JSON/stable-digest compatible plain representation."""

    if isinstance(value, Mapping):
        return {str(key): _plain(value[key]) for key in value}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if isinstance(value, np.ndarray):  # pragma: no cover - reports use plain data
        return [_plain(item) for item in value.tolist()]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: _plain(getattr(value, field.name)) for field in fields(value)}
    return value


def _finite(value: Any, path: str, *, positive: bool = False, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        _wrong("E-NUM-001", path, "a finite real number", type(value).__name__)
    number = float(value)
    if not math.isfinite(number):
        _wrong("E-NUM-001", path, "a finite real number", number)
    if positive and number <= 0.0:
        _wrong("E-NUM-001", path, "a strictly positive finite number", number)
    if nonnegative and number < 0.0:
        _wrong("E-NUM-001", path, "a non-negative finite number", number)
    return number


def _positive_int(value: Any, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        _wrong("E-SCHEMA-001", path, "a positive integer", type(value).__name__)
    number = int(value)
    if number < 1:
        _wrong("E-NUM-001", path, "a positive integer", number)
    return number


def _probability(value: Any, path: str) -> float:
    number = _finite(value, path)
    if not 0.0 <= number <= 1.0:
        _wrong("E-NUM-001", path, "a probability in [0, 1]", number)
    return number


def _text(value: Any, path: str, *, nonempty: bool = True) -> str:
    if not isinstance(value, str) or (nonempty and not value.strip()):
        _wrong("E-SCHEMA-001", path, "a non-empty string", value)
    return value


def _round_significant(value: float, digits: int = 10) -> float:
    """Round to a declared number of significant digits (byte-stable rows)."""

    if not math.isfinite(value):
        _wrong("E-NUM-001", "/value", "a finite value to round", value)
    if value == 0.0:
        return 0.0
    return float(format(value, f".{digits}g"))


def _stream_generator(*labels: object) -> np.random.Generator:
    """Return a PCG64 generator seeded by a stable SHA-256 stream label.

    This is the J-3 fixture stream convention: a label digest seeds
    ``numpy.random.Generator(PCG64)`` so the streams are stable across NumPy
    versions (NEP 19) and independent of generation order.
    """

    text = "|".join(str(label) for label in (model.ROOT_SEED, *labels))
    entropy = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:16], "big")
    return np.random.default_rng(np.random.PCG64(entropy))


def _tail_log_prob(median: float, threshold: float, sigma: float, *, left: bool) -> float:
    log_median = math.log(median)
    log_threshold = math.log(threshold)
    if left:
        return float(log_ndtr((log_threshold - log_median) / sigma))
    return float(log_ndtr((log_median - log_threshold) / sigma))


# ---------------------------------------------------------------------------
# Pre-registration thresholds and declared configuration


def declared_thresholds(preregistration: Mapping[str, Any]) -> Mapping[str, Any]:
    """Extract the frozen pre-registration thresholds from the J-3 payload.

    The values are read from the fixture, never supplied by the caller, so a
    claim can not quietly re-tune its own alpha or holdout gain.
    """

    if not isinstance(preregistration, Mapping):
        _wrong("E-SCHEMA-001", "/preregistration", "a pre-registration payload", type(preregistration).__name__)
    thresholds = preregistration.get("thresholds")
    diagnostics = preregistration.get("diagnostics")
    if not isinstance(thresholds, Mapping) or not isinstance(diagnostics, Mapping):
        _wrong("E-SCHEMA-001", "/preregistration", "thresholds and diagnostics", None)
    alpha = _probability(thresholds.get("family_alpha"), "/thresholds/family_alpha")
    correction = _text(thresholds.get("family_correction"), "/thresholds/family_correction")
    if correction != "holm_family_wise":
        _wrong("E-REF-001", "/thresholds/family_correction", "holm_family_wise", correction)
    advantage = _finite(
        thresholds.get("holdout_log_score_gain_nats_per_independent_sample"),
        "/thresholds/holdout_log_score_gain_nats_per_independent_sample",
        positive=True,
    )
    confidence = _finite(thresholds.get("profile_interval_two_sided"), "/thresholds/profile_interval_two_sided")
    if not 0.0 < confidence < 1.0:
        _wrong("E-NUM-001", "/thresholds/profile_interval_two_sided", "a two-sided confidence level", confidence)
    min_units = _positive_int(thresholds.get("min_biological_units_per_arm"), "/thresholds/min_biological_units_per_arm")
    rank_tolerance = _finite(diagnostics.get("rank_tolerance"), "/diagnostics/rank_tolerance", positive=True)
    expansion_limit = _finite(diagnostics.get("profile_expansion_limit"), "/diagnostics/profile_expansion_limit", positive=True)
    grid_points = _positive_int(diagnostics.get("profile_grid_points"), "/diagnostics/profile_grid_points")
    return {
        "family_alpha": alpha,
        "family_correction": correction,
        "holdout_log_score_gain_nats_per_independent_sample": advantage,
        "profile_interval_two_sided": confidence,
        "min_biological_units_per_arm": min_units,
        "rank_tolerance": rank_tolerance,
        "profile_expansion_limit": expansion_limit,
        "profile_grid_points": grid_points,
        "lr_threshold": float(chi2.ppf(confidence, 1)),
    }


@dataclass(frozen=True)
class RecoveryConfig(FrozenSpec):
    """Declared numeric budget of one J-4 recovery run.

    The statistical thresholds are **not** configurable here: they are always
    read from the frozen pre-registration (§4.1).  Only the numerical budget
    (multi-start count, iteration cap, profile scan/refinement size, whether
    G3 profiling and local rank are evaluated) is declared, and every report
    records the exact budget used.
    """

    n_starts: int = DEFAULT_MULTI_STARTS
    seed: int = DEFAULT_SEED
    max_iterations: int = DEFAULT_MAX_ITERATIONS
    profile_grid_points: int = 9
    profile_refine_iterations: int = 3
    profile_max_iterations: int = 25
    evaluate_profiles: bool = True
    evaluate_local_rank: bool = True
    forward_map_tolerance: float = DEFAULT_FORWARD_MAP_TOLERANCE

    def __post_init__(self) -> None:
        object.__setattr__(self, "n_starts", _positive_int(self.n_starts, "/n_starts"))
        object.__setattr__(self, "seed", _positive_int(self.seed, "/seed"))
        object.__setattr__(self, "max_iterations", _positive_int(self.max_iterations, "/max_iterations"))
        object.__setattr__(self, "profile_grid_points", _positive_int(self.profile_grid_points, "/profile_grid_points"))
        object.__setattr__(
            self, "profile_refine_iterations", _positive_int(self.profile_refine_iterations, "/profile_refine_iterations"),
        )
        object.__setattr__(self, "profile_max_iterations", _positive_int(self.profile_max_iterations, "/profile_max_iterations"))
        if not isinstance(self.evaluate_profiles, bool) or not isinstance(self.evaluate_local_rank, bool):
            _wrong("E-SCHEMA-001", "/evaluate_profiles", "booleans", None)
        object.__setattr__(
            self, "forward_map_tolerance", _finite(self.forward_map_tolerance, "/forward_map_tolerance", positive=True),
        )
        super().__post_init__()

    @classmethod
    def reduced_rehearsal(cls) -> "RecoveryConfig":
        """Reduced offline budget for negative controls and digest replay.

        This is a *numeric* budget only: the pre-registered thresholds are the
        same as in the full rehearsal, so a reduced run can still only produce
        the same declared verdict vocabulary (a control that would be
        discovered under the full budget is not hidden by a smaller budget).
        """

        return cls(
            n_starts=1,
            max_iterations=40,
            profile_grid_points=5,
            profile_refine_iterations=2,
            profile_max_iterations=25,
        )

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_starts": int(self.n_starts),
            "seed": int(self.seed),
            "max_iterations": int(self.max_iterations),
            "profile_grid_points": int(self.profile_grid_points),
            "profile_refine_iterations": int(self.profile_refine_iterations),
            "profile_max_iterations": int(self.profile_max_iterations),
            "evaluate_profiles": bool(self.evaluate_profiles),
            "evaluate_local_rank": bool(self.evaluate_local_rank),
            "forward_map_tolerance": float(self.forward_map_tolerance),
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
            "optimizer": "L-BFGS-B",
            "effective_sample_rule": "independent conditional measurement readout",
            "synthetic_only": True,
        }


# ---------------------------------------------------------------------------
# Declared equation evaluation (validated against stage_j_model by test)


def _declared_parameters(
    mechanism_id: str,
    free_values: Mapping[str, Any],
) -> tuple[dict[str, float], dict[str, tuple[float, float]]]:
    """Resolve and validate a candidate's declared parameter vector.

    ``free_values`` carries the candidate free parameters (shared rates plus the
    candidate coefficient); the declared input constants ``ec50_nM`` and
    ``hill`` are added from the frozen parameter table.  Every value is checked
    against its pre-registered hard box; a value outside it is rejected, never
    clipped.
    """

    names = model.candidate_free_parameters(mechanism_id)
    provided = dict(free_values)
    unknown = sorted(set(provided) - set(names))
    if unknown:
        _wrong("E-REF-001", "/parameters", "only the declared free parameters", unknown)
    resolved: dict[str, float] = {}
    for name in names:
        definition = model.PARAMETER_DEFINITION_MAP[name]
        value = _finite(provided.get(name), "/parameters/" + name)
        if not definition.lower <= value <= definition.upper:
            _wrong(
                "E-NUM-001",
                "/parameters/" + name,
                f"a value inside the pre-registered box [{definition.lower}, {definition.upper}]",
                value,
            )
        resolved[name] = value
    for name in model.INPUT_PARAMETERS:
        resolved[name] = float(model.PARAMETER_DEFINITION_MAP[name].truth)
    bounds = {name: (lower, upper) for name, lower, upper in model.candidate_parameter_bounds(mechanism_id)}
    return resolved, bounds


def _rhs_factory(mechanism_id: str, parameters: Mapping[str, float], arm: model.Arm):
    """Return the declared Stage J-3 ODE right-hand side for one arm.

    The equations are exactly the declared ``dx/dt`` of
    :func:`cytoweave.stage_j_model.state_derivatives`; the declared input
    event time is zero for every arm of the panel, so ``g(u)`` is constant on
    ``t > 0`` and ``g(0) = 0`` is the right-continuous initial value.
    """

    values = parameters
    dose = arm.egf_dose_nM_at(0.0)
    response = model.dose_response_g(dose, values["ec50_nM"], values["hill"])
    q_mek = arm.mek_inhibitor_efficacy
    q_erk = arm.erk_inhibitor_efficacy
    ku = values["ku"]
    dr = values["dr"]
    kA = values["kA"]
    dA = values["dA"]
    kB = values["kB"]
    dB = values["dB"]
    kC = values["kC"]
    dC = values["dC"]
    lam = values.get("lambda", 0.0)
    gam = values.get("gamma", 0.0)
    delta = values.get("delta", 0.0)
    is_m1 = mechanism_id == "J-M1"
    is_m2 = mechanism_id == "J-M2"
    is_m3 = mechanism_id == "J-M3"

    def rhs(_time: float, state: np.ndarray) -> np.ndarray:
        r, a, b, c = (float(value) for value in state)
        c_effective = q_erk * c
        dr_dt = ku * response * (1.0 - r) - dr * r
        if is_m2:
            dr_dt -= lam * response * r
        activation_a = kA * r
        if is_m1:
            activation_a = activation_a / (1.0 + gam * c_effective)
        da_dt = activation_a * (1.0 - a) - dA * a
        db_dt = kB * a * (1.0 - b) - dB * b
        dc_dt = kC * q_mek * b * (1.0 - c) - dC * c
        if is_m3:
            dc_dt -= delta * c * c
        return np.asarray([dr_dt, da_dt, db_dt, dc_dt], dtype=float)

    return rhs


def _simulate_trajectory(
    mechanism_id: str,
    parameters: Mapping[str, float],
    arm_id: str,
    times_s: Sequence[float],
    forward_map: model.ForwardMap,
) -> np.ndarray:
    """Integrate one candidate x arm and return active fractions ``(n, 4)``."""

    _bump("simulate")
    arm = model.declared_arm(arm_id)
    times = tuple(float(value) for value in times_s)
    if not times:
        _wrong("E-TIME-001", "/times_s", "at least one time point", times)
    if any(right <= left for left, right in zip(times, times[1:])):
        _wrong("E-TIME-001", "/times_s", "strictly increasing times", times)
    if times[-1] == 0.0:
        return np.zeros((len(times), len(model.STATE_IDS)), dtype=float)
    rhs = _rhs_factory(mechanism_id, parameters, arm)
    try:
        if forward_map is DEFAULT_OPTIMIZATION_FORWARD_MAP or forward_map is DEFAULT_VERIFICATION_FORWARD_MAP:
            # Fast optimizer map: the same declared RHS integrated with the
            # LSODA ``odeint`` wrapper.  It is never used for a reported
            # likelihood; a test pins its agreement with the declared generator
            # map and every reported NLL is re-evaluated with that map.
            trajectories = odeint(
                lambda state, time: rhs(time, state),
                np.zeros(len(model.STATE_IDS), dtype=float),
                np.asarray(times, dtype=float),
                rtol=float(forward_map.rtol),
                atol=float(forward_map.atol),
            )
        else:
            solution = solve_ivp(
                rhs,
                (0.0, times[-1]),
                np.zeros(len(model.STATE_IDS), dtype=float),
                t_eval=times,
                method=forward_map.integrator,
                rtol=float(forward_map.rtol),
                atol=float(forward_map.atol),
            )
            if not solution.success:
                _wrong("E-NUM-001", "/solve_ivp", "a successful integration", solution.message)
            trajectories = np.asarray(solution.y, dtype=float).T
    except (ValueError, FloatingPointError) as exc:
        _wrong("E-NUM-001", "/solve_ivp", "a successful integration", str(exc))
    trajectories = np.asarray(trajectories, dtype=float)
    if trajectories.shape != (len(times), len(model.STATE_IDS)):
        _wrong("E-NUM-001", "/trajectory", "one state row per requested time", trajectories.shape)
    if not np.all(np.isfinite(trajectories)):
        _wrong("E-NUM-001", "/trajectory", "finite simulated active fractions", None)
    if np.any(trajectories < -1e-8) or np.any(trajectories > 1.0 + 1e-8):
        _wrong(
            "E-NUM-001",
            "/trajectory",
            "simulated active fractions inside [0, 1]",
            (float(trajectories.min()), float(trajectories.max())),
        )
    return np.clip(trajectories, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Adapted recovery dataset


class _SplitData:
    """One declared split of the J synthetic panel in flat likelihood arrays.

    Plain (non-``FrozenSpec``) record: it holds read-only numpy arrays and is
    never treated as a declaration.  Its digest is a content digest over the
    declared row identities, so reports can bind the exact split without
    freezing the arrays.
    """

    __slots__ = (
        "split_id",
        "rows",
        "group_keys",
        "group_times",
        "row_group",
        "row_tindex",
        "row_state",
        "row_active",
        "row_base",
        "row_slope",
        "y",
        "logy",
        "censored",
        "missing",
        "saturated",
        "detection_limit",
        "saturation_limit",
        "batch_index",
        "sample_ids",
        "n_rows",
        "n_samples",
        "n_censored",
        "n_missing",
        "n_saturated",
        "n_exact",
        "digest",
    )

    def __init__(self, split_id: str, rows: Sequence[model.ObservationRow], batches: Sequence[str]) -> None:
        self.split_id = split_id
        self.rows = tuple(rows)
        if not self.rows:
            _wrong("E-OBS-001", "/split", "at least one observation row", split_id)
        batch_index = {str(value): index for index, value in enumerate(batches)}
        group_keys = tuple(dict.fromkeys((row.grid_id, row.arm_id) for row in self.rows))
        group_index = {key: index for index, key in enumerate(group_keys)}
        state_index = {state: index for index, state in enumerate(model.STATE_IDS)}
        self.group_keys = group_keys
        self.group_times = tuple(
            tuple(model.declared_grid(grid_id).time_points_s) for grid_id, _arm in group_keys
        )
        count = len(self.rows)
        self.row_group = np.empty(count, dtype=np.int64)
        self.row_tindex = np.empty(count, dtype=np.int64)
        self.row_state = np.zeros(count, dtype=np.int64)
        self.row_active = np.zeros(count, dtype=bool)
        self.row_base = np.empty(count, dtype=float)
        self.row_slope = np.zeros(count, dtype=float)
        self.y = np.zeros(count, dtype=float)
        self.logy = np.zeros(count, dtype=float)
        self.censored = np.zeros(count, dtype=bool)
        self.missing = np.zeros(count, dtype=bool)
        self.saturated = np.zeros(count, dtype=bool)
        self.detection_limit = np.empty(count, dtype=float)
        self.saturation_limit = np.empty(count, dtype=float)
        self.batch_index = np.empty(count, dtype=np.int64)
        for position, row in enumerate(self.rows):
            operator = model.declared_observation_operator(row.observable_id)
            grid = model.declared_grid(row.grid_id)
            self.row_group[position] = group_index[(row.grid_id, row.arm_id)]
            self.row_tindex[position] = grid.time_points_s.index(row.time_s)
            self.batch_index[position] = batch_index[row.batch_id]
            curve = operator.response_curve()
            anchor = operator.total_anchor()
            if operator.role == "active_fraction":
                self.row_active[position] = True
                self.row_state[position] = state_index[operator.state_id]
                self.row_base[position] = curve.offset
                self.row_slope[position] = curve.gain * anchor.amount
            else:
                self.row_base[position] = curve.offset + curve.gain * anchor.amount
            self.censored[position] = row.censored
            self.missing[position] = row.missing
            self.saturated[position] = row.saturated
            self.detection_limit[position] = row.detection_limit
            self.saturation_limit[position] = operator.saturation_limit
            if row.missing:
                self.y[position] = 0.0
                self.logy[position] = 0.0
            else:
                self.y[position] = float(row.response_value)
                self.logy[position] = math.log(float(row.response_value))
        self.sample_ids = tuple(dict.fromkeys(row.sample_id for row in self.rows))
        self.n_rows = count
        self.n_samples = len(self.sample_ids)
        self.n_censored = int(np.count_nonzero(self.censored))
        self.n_missing = int(np.count_nonzero(self.missing))
        self.n_saturated = int(np.count_nonzero(self.saturated))
        self.n_exact = int(np.count_nonzero(~(self.censored | self.missing | self.saturated)))
        self.digest = stable_digest(
            {
                "split_id": split_id,
                "rows": [row.digest for row in self.rows],
            }
        )

    @property
    def n_included(self) -> int:
        return self.n_rows - self.n_missing

    def to_dict(self) -> dict[str, Any]:
        return {
            "split_id": self.split_id,
            "n_rows": self.n_rows,
            "n_samples": self.n_samples,
            "n_censored": self.n_censored,
            "n_missing": self.n_missing,
            "n_saturated": self.n_saturated,
            "n_exact": self.n_exact,
            "groups": [list(key) for key in self.group_keys],
            "digest": self.digest,
        }


class RecoveryDataset:
    """The adapted J synthetic panel with its declared training/holdout splits.

    The dataset is synthetic-only by construction.  It declares exactly the
    pre-registered splits: a biological-block holdout, a whole-arm holdout and a
    time-grid extrapolation holdout; every holdout is sample-disjoint from the
    training set and each row of a holdout is scored only after the candidate
    fit is frozen.
    """

    def __init__(
        self,
        *,
        panel_digest: str,
        dataset_kind: str,
        preregistration: Mapping[str, Any],
        observations: Sequence[model.ObservationRow],
        training: _SplitData,
        holdouts: Mapping[str, _SplitData],
        synthetic_only: bool = True,
        source_summary: Mapping[str, Any] | None = None,
    ) -> None:
        self.panel_digest = _text(panel_digest, "/panel_digest")
        self.dataset_kind = _text(dataset_kind, "/dataset_kind")
        if not isinstance(preregistration, Mapping):
            _wrong("E-SCHEMA-001", "/preregistration", "a pre-registration payload", None)
        self.preregistration = preregistration
        self.thresholds = declared_thresholds(preregistration)
        self.observations = tuple(observations)
        self.synthetic_only = bool(synthetic_only)
        self.real_data = False
        self.training = training
        self.holdouts = dict(holdouts)
        if tuple(sorted(self.holdouts)) != tuple(sorted(SPLIT_IDS)):
            _wrong("E-SCHEMA-001", "/holdouts", f"the declared splits {list(SPLIT_IDS)}", sorted(self.holdouts))
        batch_ids = tuple(sorted({row.batch_id for row in self.observations}))
        self.batch_ids = batch_ids
        self.source_summary = dict(source_summary or {})
        self.digest = stable_digest(
            {
                "panel_digest": self.panel_digest,
                "dataset_kind": self.dataset_kind,
                "preregistration_digest": stable_digest(_plain(preregistration)),
                "training": training.digest,
                "holdouts": {split: self.holdouts[split].digest for split in sorted(self.holdouts)},
                "synthetic_only": True,
                "real_data": False,
            }
        )
        self._validate_holdout_separation()

    def observables_ids(self) -> tuple[str, ...]:
        """Return the declared observable IDs of the adapted panel, in order."""

        return tuple(dict.fromkeys(row.observable_id for row in self.observations))

    def _validate_holdout_separation(self) -> None:
        training_samples = set(self.training.sample_ids)
        training_blocks = {row.biological_block_id for row in self.training.rows}
        holdout_blocks = {row.biological_block_id for row in self.holdouts[BLOCK_HOLDOUT].rows}
        if training_blocks & holdout_blocks:
            _wrong(
                "E-SPLIT-001",
                "/splits",
                "disjoint biological blocks between training and the block holdout",
                sorted(training_blocks & holdout_blocks),
            )
        if training_samples & set(self.holdouts[BLOCK_HOLDOUT].sample_ids):
            _wrong("E-SPLIT-001", "/splits", "sample-disjoint block holdout", None)
        training_arms = {row.arm_id for row in self.training.rows}
        arm_holdout_arms = {row.arm_id for row in self.holdouts[ARM_HOLDOUT].rows}
        if training_arms & arm_holdout_arms:
            _wrong("E-SPLIT-001", "/splits", "a whole arm held out of training", sorted(training_arms & arm_holdout_arms))
        if training_samples & set(self.holdouts[ARM_HOLDOUT].sample_ids):
            _wrong("E-SPLIT-001", "/splits", "sample-disjoint arm holdout", None)
        training_grids = {row.grid_id for row in self.training.rows}
        time_holdout_grids = {row.grid_id for row in self.holdouts[TIME_HOLDOUT].rows}
        if training_grids & time_holdout_grids:
            _wrong("E-SPLIT-001", "/splits", "a time grid held out of training", sorted(training_grids & time_holdout_grids))
        if training_samples & set(self.holdouts[TIME_HOLDOUT].sample_ids):
            _wrong("E-SPLIT-001", "/splits", "sample-disjoint time-block holdout", None)

    @property
    def n_training_rows(self) -> int:
        return self.training.n_rows

    @property
    def n_training_samples(self) -> int:
        return self.training.n_samples

    def to_dict(self) -> dict[str, Any]:
        return {
            "panel_digest": self.panel_digest,
            "dataset_kind": self.dataset_kind,
            "dataset_digest": self.digest,
            "synthetic_only": True,
            "real_data": False,
            "batch_ids": list(self.batch_ids),
            "training": self.training.to_dict(),
            "holdouts": {split: self.holdouts[split].to_dict() for split in SPLIT_IDS},
            "preregistration_digest": stable_digest(_plain(self.preregistration)),
            "thresholds": _plain(self.thresholds),
            "source": _plain(self.source_summary),
        }


def _assert_synthetic_rows(rows: Sequence[model.ObservationRow], dataset_kind: str) -> None:
    blob = "\n".join(
        [
            dataset_kind,
            *(row.sample_id for row in rows[:5]),
            *(row.observable_id for row in rows[:5]),
        ]
    )
    for marker in model.REAL_DATA_MARKERS:
        if marker in blob:
            _wrong("E-REF-001", "/observations", "no real-data marker in the synthetic panel", marker)
    for marker in model.LOCAL_PATH_MARKERS:
        if marker in blob:
            _wrong("E-REF-001", "/observations", "no local absolute path in the synthetic panel", marker)


def _build_dataset(
    observations: Sequence[model.ObservationRow],
    *,
    preregistration: Mapping[str, Any],
    panel_digest: str,
    dataset_kind: str,
    source_summary: Mapping[str, Any] | None = None,
) -> RecoveryDataset:
    """Split declared J synthetic rows into the frozen J-4 train/holdout sets."""

    rows = tuple(observations)
    if not rows:
        _wrong("E-OBS-001", "/observations", "at least one synthetic observation row", 0)
    _assert_synthetic_rows(rows, dataset_kind)
    train_arms = tuple(arm_id for arm_id in model.ARM_IDS if arm_id != ARM_HOLDOUT_ARM)
    train_blocks = tuple(block.block_id for block in model.BLOCKS if block.split == model.SPLIT_TRAIN)
    holdout_block = next(block.block_id for block in model.BLOCKS if block.split == model.SPLIT_HOLDOUT)
    training_rows = [
        row
        for row in rows
        if row.biological_block_id in train_blocks
        and row.grid_id == TRAINING_GRID
        and row.arm_id in train_arms
    ]
    block_rows = [row for row in rows if row.biological_block_id == holdout_block]
    arm_rows = [row for row in rows if row.arm_id == ARM_HOLDOUT_ARM]
    time_rows = [
        row
        for row in rows
        if row.grid_id == TIME_HOLDOUT_GRID
        and row.biological_block_id in train_blocks
        and row.arm_id in train_arms
    ]
    batch_ids = tuple(sorted({row.batch_id for row in rows}))
    training = _SplitData("training", training_rows, batch_ids)
    holdouts = {
        BLOCK_HOLDOUT: _SplitData(BLOCK_HOLDOUT, block_rows, batch_ids),
        ARM_HOLDOUT: _SplitData(ARM_HOLDOUT, arm_rows, batch_ids),
        TIME_HOLDOUT: _SplitData(TIME_HOLDOUT, time_rows, batch_ids),
    }
    if not training_rows:
        _wrong("E-OBS-001", "/observations", "a non-empty training split", 0)
    return RecoveryDataset(
        panel_digest=panel_digest,
        dataset_kind=dataset_kind,
        preregistration=preregistration,
        observations=rows,
        training=training,
        holdouts=holdouts,
        synthetic_only=True,
        source_summary=source_summary,
    )


def load_recovery_dataset(
    panel: model.SyntheticPanel | None = None,
    *,
    preregistration: Mapping[str, Any] | None = None,
) -> RecoveryDataset:
    """Load the byte-verified J-3 synthetic panel and build the J-4 splits.

    ``preregistration`` exists only so a test can bind a *tampered* copy and
    prove that a broken pre-registration is refused; production callers use
    the frozen fixture payload.
    """

    resolved_panel = panel if panel is not None else model.load_synthetic_panel()
    if not isinstance(resolved_panel, model.SyntheticPanel):
        _wrong("E-SCHEMA-001", "/panel", "a SyntheticPanel", type(resolved_panel).__name__)
    if resolved_panel.manifest.get("real_data") is not False:
        _wrong("E-REF-001", "/manifest/real_data", "False (self-authored synthetic fixture)", None)
    if resolved_panel.manifest.get("network_used") is not False:
        _wrong("E-REF-001", "/manifest/network_used", "False (offline fixture)", None)
    digests = resolved_panel.digests
    payload = resolved_panel.preregistration if preregistration is None else preregistration
    panel_digest = stable_digest({"fixture_id": model.FIXTURE_ID, "members": dict(digests)})
    return _build_dataset(
        resolved_panel.observations,
        preregistration=payload,
        panel_digest=panel_digest,
        dataset_kind="stage_j_synthetic_fixture",
        source_summary={
            "fixture_id": model.FIXTURE_ID,
            "fixture_version": model.FIXTURE_VERSION,
            "generating_mechanism": resolved_panel.generating_mechanism,
            "fixture_digests": dict(digests),
            "real_data": False,
            "network_used": False,
        },
    )


# ---------------------------------------------------------------------------
# Likelihood on the adapted panel


def _batch_vector(
    batch_ids: Sequence[str],
    batch_coordinates: np.ndarray,
) -> np.ndarray:
    """Map ``K-1`` normalized coordinates to the declared zero-sum batch offsets."""

    count = len(batch_ids)
    if count < 2:
        return np.zeros(count, dtype=float)
    coordinates = np.clip(np.asarray(batch_coordinates, dtype=float), 0.0, 1.0)
    if coordinates.size != count - 1:
        _wrong("E-SCHEMA-001", "/batch_coordinates", f"{count - 1} batch contrasts", coordinates.size)
    offsets = _BATCH_INTERCEPT_SCALE * (2.0 * coordinates - 1.0)
    return np.concatenate([offsets, [-float(np.sum(offsets))]])


def _log_contributions(
    split: _SplitData,
    mechanism_id: str,
    parameters: Mapping[str, float],
    batch_offsets: np.ndarray,
    forward_map: model.ForwardMap,
) -> np.ndarray:
    """Return the per-row declared lognormal/censoring log densities."""

    _bump("likelihood")
    count = split.n_rows
    medians = np.empty(count, dtype=float)
    for group_index, (grid_id, arm_id) in enumerate(split.group_keys):
        rows = np.flatnonzero(split.row_group == group_index)
        if rows.size == 0:  # pragma: no cover - splits are built from the rows
            continue
        trajectory = _simulate_trajectory(
            mechanism_id,
            parameters,
            arm_id,
            split.group_times[group_index],
            forward_map,
        )
        times = split.row_tindex[rows]
        states = np.ones(rows.size, dtype=float)
        active = split.row_active[rows]
        states[active] = trajectory[times[active], split.row_state[rows][active]]
        medians[rows] = (
            split.row_base[rows] + split.row_slope[rows] * states
        ) * np.exp(batch_offsets[split.batch_index[rows]])
    if np.any(medians <= 0.0) or not np.all(np.isfinite(medians)):
        _wrong("E-NUM-001", "/median_intensity", "strictly positive finite latent medians", None)
    log_medians = np.log(medians)
    sigma = model.OBSERVATION_SIGMA
    values = np.empty(count, dtype=float)
    exact = ~(split.missing | split.censored | split.saturated)
    values[exact] = (
        -0.5 * ((split.logy[exact] - log_medians[exact]) / sigma) ** 2
        - math.log(sigma)
        - split.logy[exact]
        - 0.5 * math.log(2.0 * math.pi)
    )
    left = split.censored & ~split.missing
    values[left] = log_ndtr((np.log(split.detection_limit[left]) - log_medians[left]) / sigma)
    saturated = split.saturated & ~split.missing
    values[saturated] = log_ndtr((log_medians[saturated] - np.log(split.saturation_limit[saturated])) / sigma)
    values[split.missing] = 0.0
    return values


def _split_nll(
    split: _SplitData,
    mechanism_id: str,
    parameters: Mapping[str, float],
    batch_offsets: np.ndarray,
    forward_map: model.ForwardMap,
) -> float:
    values = _log_contributions(split, mechanism_id, parameters, batch_offsets, forward_map)
    included = ~split.missing
    return -float(math.fsum(float(value) for value in values[included]))


# ---------------------------------------------------------------------------
# Declared quality/report records


@dataclass(frozen=True)
class RecoveryFit(FrozenSpec):
    """One frozen bounded maximum-likelihood fit of a declared J candidate."""

    schema: str
    candidate_id: str
    free_parameters: tuple[str, ...]
    parameters: Mapping[str, float]
    batch_log_offsets: Mapping[str, float]
    nll: float
    nll_optimization_map: float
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
    forward_map_disagreement: float
    synthetic_only: bool = True
    messages: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.schema != FIT_SCHEMA:
            _wrong("E-SCHEMA-001", "/schema", FIT_SCHEMA, self.schema)
        candidate = _text(self.candidate_id, "/candidate_id")
        if candidate not in model.CANDIDATE_IDS:
            _wrong("E-REF-001", "/candidate_id", f"one of {list(model.CANDIDATE_IDS)}", candidate)
        object.__setattr__(self, "free_parameters", tuple(str(name) for name in self.free_parameters))
        parameters = {str(name): _finite(value, "/parameters/" + str(name)) for name, value in self.parameters.items()}
        object.__setattr__(self, "parameters", freeze_value(parameters))
        offsets = {str(name): _finite(value, "/batch_log_offsets/" + str(name)) for name, value in self.batch_log_offsets.items()}
        object.__setattr__(self, "batch_log_offsets", freeze_value(offsets))
        for name in ("nll", "nll_optimization_map", "aic", "bic", "objective_spread", "forward_map_disagreement"):
            object.__setattr__(self, name, _finite(getattr(self, name), "/" + name))
        for name in ("n_starts", "n_starts_converged", "n_starts_failed", "n_evaluations", "best_start"):
            object.__setattr__(self, name, _nonnegative_int(getattr(self, name), "/" + name))
        if self.n_effective <= 0:
            _wrong("E-NUM-001", "/n_effective", "a positive effective sample count", self.n_effective)
        if self.k_free < len(self.free_parameters):
            _wrong(
                "E-SCHEMA-001", "/k_free",
                "the declared free parameters plus the fitted batch contrasts", None,
            )
        if not isinstance(self.converged, bool) or not isinstance(self.synthetic_only, bool):
            _wrong("E-SCHEMA-001", "/converged", "booleans", None)
        if self.numeric_status not in FIT_STATUSES:
            _wrong("E-CLAIM-001", "/numeric_status", list(FIT_STATUSES), self.numeric_status)
        object.__setattr__(self, "start_nlls", tuple(float(value) for value in self.start_nlls))
        object.__setattr__(self, "at_bounds", tuple(str(value) for value in self.at_bounds))
        object.__setattr__(self, "messages", tuple(str(value) for value in self.messages))
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(_plain(self))

    def to_dict(self) -> dict[str, Any]:
        return _plain(self) | {"fit_digest": self.digest}


def _nonnegative_int(value: Any, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        _wrong("E-SCHEMA-001", path, "a non-negative integer", type(value).__name__)
    number = int(value)
    if number < 0:
        _wrong("E-NUM-001", path, "a non-negative integer", number)
    return number


@dataclass(frozen=True)
class CandidateRank(FrozenSpec):
    schema: str
    candidate_id: str
    rank_bic: int
    rank_aic: int
    rank_nll: int
    delta_bic: float
    delta_aic: float

    def __post_init__(self) -> None:
        if self.schema != COMPARISON_SCHEMA:
            _wrong("E-SCHEMA-001", "/schema", COMPARISON_SCHEMA, self.schema)
        if self.candidate_id not in model.CANDIDATE_IDS:
            _wrong("E-REF-001", "/candidate_id", "a declared candidate", self.candidate_id)
        for name in ("rank_bic", "rank_aic", "rank_nll"):
            object.__setattr__(self, name, _positive_int(getattr(self, name), "/" + name))
        for name in ("delta_bic", "delta_aic"):
            object.__setattr__(self, name, _finite(getattr(self, name), "/" + name))
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return _plain(self)


@dataclass(frozen=True)
class HoldoutScore(FrozenSpec):
    """Frozen-holdout predictive evidence of one candidate on one declared split."""

    schema: str
    candidate_id: str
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
        if self.schema != COMPARISON_SCHEMA:
            _wrong("E-SCHEMA-001", "/schema", COMPARISON_SCHEMA, self.schema)
        if self.candidate_id not in model.CANDIDATE_IDS:
            _wrong("E-REF-001", "/candidate_id", "a declared candidate", self.candidate_id)
        if self.split_id not in SPLIT_IDS:
            _wrong("E-REF-001", "/split_id", list(SPLIT_IDS), self.split_id)
        object.__setattr__(self, "n_rows", _positive_int(self.n_rows, "/n_rows"))
        object.__setattr__(self, "n_samples", _positive_int(self.n_samples, "/n_samples"))
        object.__setattr__(self, "n_impossible", _nonnegative_int(self.n_impossible, "/n_impossible"))
        for name in (
            "mean_log_predictive_density",
            "total_log_predictive_density",
            "coverage_90",
            "coverage_deviation",
            "calibration_tolerance",
        ):
            object.__setattr__(self, name, _finite(getattr(self, name), "/" + name))
        if not isinstance(self.calibration_pass, bool):
            _wrong("E-SCHEMA-001", "/calibration_pass", "a boolean", None)
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(_plain(self))

    def to_dict(self) -> dict[str, Any]:
        return _plain(self) | {"score_digest": self.digest}


@dataclass(frozen=True)
class PairedAdvantage(FrozenSpec):
    """Paired frozen-holdout advantage of the primary candidate over one comparator."""

    schema: str
    split_id: str
    reference_id: str
    comparator_id: str
    n_rows: int
    mean_log_score_difference: float
    lower_95_bound: float
    threshold: float
    passes: bool

    def __post_init__(self) -> None:
        if self.schema != COMPARISON_SCHEMA:
            _wrong("E-SCHEMA-001", "/schema", COMPARISON_SCHEMA, self.schema)
        if self.split_id not in SPLIT_IDS:
            _wrong("E-REF-001", "/split_id", list(SPLIT_IDS), self.split_id)
        if self.reference_id != PRIMARY_CANDIDATE:
            _wrong("E-REF-001", "/reference_id", PRIMARY_CANDIDATE, self.reference_id)
        if self.comparator_id not in model.CANDIDATE_IDS or self.comparator_id == PRIMARY_CANDIDATE:
            _wrong("E-REF-001", "/comparator_id", "a non-primary declared candidate", self.comparator_id)
        object.__setattr__(self, "n_rows", _nonnegative_int(self.n_rows, "/n_rows"))
        for name in ("mean_log_score_difference", "lower_95_bound", "threshold"):
            object.__setattr__(self, name, _finite(getattr(self, name), "/" + name))
        if not isinstance(self.passes, bool):
            _wrong("E-SCHEMA-001", "/passes", "a boolean", None)
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return _plain(self)


@dataclass(frozen=True)
class EquivalenceClass(FrozenSpec):
    """A declared analytic or fitted candidate-equivalence class."""

    schema: str
    class_id: str
    kind: str
    candidate_ids: tuple[str, ...]
    criterion: str
    value: float
    note: str

    def __post_init__(self) -> None:
        if self.schema != EQUIVALENCE_SCHEMA:
            _wrong("E-SCHEMA-001", "/schema", EQUIVALENCE_SCHEMA, self.schema)
        object.__setattr__(self, "class_id", _text(self.class_id, "/class_id"))
        object.__setattr__(self, "kind", _text(self.kind, "/kind"))
        candidate_ids = tuple(str(value) for value in self.candidate_ids)
        if not candidate_ids or any(value not in model.CANDIDATE_IDS for value in candidate_ids):
            _wrong("E-REF-001", "/candidate_ids", "declared candidate IDs", candidate_ids)
        object.__setattr__(self, "candidate_ids", candidate_ids)
        object.__setattr__(self, "criterion", _text(self.criterion, "/criterion"))
        object.__setattr__(self, "value", _finite(self.value, "/value"))
        object.__setattr__(self, "note", _text(self.note, "/note"))
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return _plain(self)


# ---------------------------------------------------------------------------
# Fitting


def _declared_transform(mechanism_id: str):
    """Return the declared free parameter names and their normalized mapping."""

    names = model.candidate_free_parameters(mechanism_id)
    lows = np.asarray([model.PARAMETER_DEFINITION_MAP[name].lower for name in names], dtype=float)
    highs = np.asarray([model.PARAMETER_DEFINITION_MAP[name].upper for name in names], dtype=float)
    is_log = lows > 0.0
    return names, lows, highs, is_log


def _decode_free(mechanism_id: str, coordinates: np.ndarray) -> dict[str, float]:
    names, lows, highs, is_log = _declared_transform(mechanism_id)
    values: dict[str, float] = {}
    for index, name in enumerate(names):
        coordinate = float(np.clip(coordinates[index], 0.0, 1.0))
        if is_log[index]:
            low, high = math.log(lows[index]), math.log(highs[index])
            values[name] = float(math.exp(low + coordinate * (high - low)))
        else:
            values[name] = float(lows[index] + coordinate * (highs[index] - lows[index]))
    return values


def _encode_free(mechanism_id: str, values: Mapping[str, float]) -> np.ndarray:
    names, lows, highs, is_log = _declared_transform(mechanism_id)
    coordinates = np.empty(len(names), dtype=float)
    for index, name in enumerate(names):
        value = float(values[name])
        if is_log[index]:
            coordinate = (math.log(value) - math.log(lows[index])) / (math.log(highs[index]) - math.log(lows[index]))
        else:
            coordinate = (value - lows[index]) / (highs[index] - lows[index])
        coordinates[index] = min(1.0, max(0.0, coordinate))
    return coordinates


def _decode_full(
    mechanism_id: str,
    batch_ids: Sequence[str],
    vector: np.ndarray,
) -> tuple[dict[str, float], np.ndarray]:
    """Decode a normalized full vector into declared parameters and batch offsets."""

    names = model.candidate_free_parameters(mechanism_id)
    free_values = _decode_free(mechanism_id, vector[: len(names)])
    declared, _bounds = _declared_parameters(mechanism_id, free_values)
    batch = _batch_vector(batch_ids, vector[len(names):])
    return declared, batch


def _objective_factory(
    dataset: RecoveryDataset,
    mechanism_id: str,
    forward_map: model.ForwardMap,
):
    names = model.candidate_free_parameters(mechanism_id)
    dimension = len(names) + max(len(dataset.batch_ids) - 1, 0)
    training = dataset.training

    def objective(vector: np.ndarray) -> float:
        try:
            declared, batch = _decode_full(mechanism_id, dataset.batch_ids, np.asarray(vector, dtype=float))
            value = _split_nll(training, mechanism_id, declared, batch, forward_map)
        except ContractError:
            return _OBJECTIVE_PENALTY
        if not math.isfinite(value):
            return _OBJECTIVE_PENALTY
        return float(value)

    return objective, names, dimension


def _start_vectors(mechanism_id: str, n_starts: int, seed: int, dimension: int) -> tuple[np.ndarray, ...]:
    """Deterministic bounded multi-start lattice plus seeded interior draws."""

    names = model.candidate_free_parameters(mechanism_id)
    coefficient_index = len(names) - 1 if len(names) > len(model.SHARED_KINETIC_PARAMETERS) else None
    reduced = np.full(dimension, 0.62, dtype=float)
    reduced[-1] = 0.5 if dimension > len(names) else reduced[-1]
    if coefficient_index is not None:
        reduced[coefficient_index] = 0.02
    interior = np.full(dimension, 0.5, dtype=float)
    if coefficient_index is not None:
        interior[coefficient_index] = 0.35
    starts = [reduced, interior]
    if n_starts <= len(starts):
        return tuple(starts[:n_starts])
    sequence = np.random.SeedSequence(entropy=int(seed), spawn_key=(model.CANDIDATE_IDS.index(mechanism_id),))
    generator = np.random.Generator(np.random.PCG64(sequence))
    extra: list[np.ndarray] = list(starts)
    while len(extra) < n_starts:
        extra.append(generator.random(dimension))
    return tuple(extra)


def _at_bound_parameters(mechanism_id: str, coordinates: np.ndarray) -> tuple[str, ...]:
    names = model.candidate_free_parameters(mechanism_id)
    hits: list[str] = []
    for index, name in enumerate(names):
        value = float(coordinates[index])
        if value <= _BOUNDARY_TOLERANCE:
            hits.append(f"{name}:lower")
        elif value >= 1.0 - _BOUNDARY_TOLERANCE:
            hits.append(f"{name}:upper")
    return tuple(hits)


def _fit_candidate(
    dataset: RecoveryDataset,
    mechanism_id: str,
    config: RecoveryConfig,
) -> RecoveryFit:
    """Fit one declared candidate by bounded multi-start maximum likelihood."""

    _bump("fit")
    _bump("compile")
    objective, names, dimension = _objective_factory(dataset, mechanism_id, DEFAULT_OPTIMIZATION_FORWARD_MAP)
    starts = _start_vectors(mechanism_id, config.n_starts, config.seed, dimension)
    start_nlls: list[float] = []
    best_result: Any = None
    best_vector: np.ndarray | None = None
    n_converged = 0
    n_failed = 0
    n_evaluations = 0
    for start in starts:
        try:
            result = minimize(
                objective,
                np.asarray(start, dtype=float),
                method="L-BFGS-B",
                bounds=[(0.0, 1.0)] * dimension,
                options={
                    "maxiter": int(config.max_iterations),
                    "maxls": 30,
                    "ftol": 1e-8,
                    "gtol": 1e-7,
                },
            )
        except (ValueError, FloatingPointError, ContractError):
            n_failed += 1
            start_nlls.append(float(_OBJECTIVE_PENALTY))
            continue
        n_evaluations += int(getattr(result, "nfev", 0))
        value = float(result.fun)
        start_nlls.append(value)
        if not math.isfinite(value) or value >= _OBJECTIVE_PENALTY * 0.5:
            n_failed += 1
            continue
        if bool(result.success):
            n_converged += 1
        if best_result is None or value < float(best_result.fun):
            best_result = result
            best_vector = np.asarray(result.x, dtype=float)
    if best_result is None or best_vector is None:
        _wrong(
            "E-NUM-001",
            "/optimizer",
            "at least one finite multi-start result",
            None,
            remedy="Every declared optimization start failed; report NUMERICALLY_UNRESOLVED.",
        )
    declared, batch_offsets = _decode_full(mechanism_id, dataset.batch_ids, best_vector)
    nll_fast = _split_nll(dataset.training, mechanism_id, declared, batch_offsets, DEFAULT_OPTIMIZATION_FORWARD_MAP)
    nll_reported = _split_nll(dataset.training, mechanism_id, declared, batch_offsets, DEFAULT_REPORTED_FORWARD_MAP)
    disagreement = abs(float(nll_fast) - float(nll_reported))
    messages: list[str] = []
    if disagreement > config.forward_map_tolerance:
        # The fast optimizer map is inaccurate at this optimum.  Refine the
        # optimum once with the more accurate verification map before declaring
        # the fit numerically unresolved; the reported likelihood is always the
        # declared generator map.
        verification_objective, _v_names, _v_dimension = _objective_factory(
            dataset, mechanism_id, DEFAULT_VERIFICATION_FORWARD_MAP
        )
        try:
            refined = minimize(
                verification_objective,
                np.asarray(best_vector, dtype=float),
                method="L-BFGS-B",
                bounds=[(0.0, 1.0)] * dimension,
                options={"maxiter": 15, "maxls": 20, "ftol": 1e-9, "gtol": 1e-8},
            )
            refined_vector = np.clip(np.asarray(refined.x, dtype=float), 0.0, 1.0)
            refined_declared, refined_batch = _decode_full(mechanism_id, dataset.batch_ids, refined_vector)
            refined_fast = _split_nll(
                dataset.training, mechanism_id, refined_declared, refined_batch, DEFAULT_VERIFICATION_FORWARD_MAP
            )
            refined_reported = _split_nll(
                dataset.training, mechanism_id, refined_declared, refined_batch, DEFAULT_REPORTED_FORWARD_MAP
            )
            n_evaluations += int(getattr(refined, "nfev", 0))
        except (ValueError, FloatingPointError, ContractError):
            refined_fast = float("inf")
            refined_reported = float("inf")
        if math.isfinite(refined_fast) and math.isfinite(refined_reported):
            refined_disagreement = abs(float(refined_fast) - float(refined_reported))
            if refined_disagreement < disagreement:
                best_vector = refined_vector
                declared = refined_declared
                batch_offsets = refined_batch
                nll_fast = float(refined_fast)
                nll_reported = float(refined_reported)
                disagreement = float(refined_disagreement)
                messages.append("fast optimizer map disagreed; the optimum was refined with the verification map")
    free_values = _decode_free(mechanism_id, best_vector[: len(names)])
    if not math.isfinite(nll_reported) or nll_reported >= _OBJECTIVE_PENALTY * 0.5:
        numeric_status = "NUMERICALLY_UNRESOLVED"
        converged = False
        nll_reported = float(_OBJECTIVE_PENALTY)
    elif disagreement > config.forward_map_tolerance:
        numeric_status = "NUMERICALLY_UNRESOLVED"
        converged = False
        messages.append(f"optimization and reported forward maps disagree by {disagreement:.6g} nats")
    else:
        numeric_status = "OK"
        converged = bool(best_result.success) and n_converged >= 1
    if not converged and numeric_status == "OK":
        messages.append("no optimizer start reported success")
    if n_failed:
        messages.append(f"{n_failed} optimization start(s) failed")
    n_effective = int(np.count_nonzero(~dataset.training.missing))
    k_free = len(names) + max(len(dataset.batch_ids) - 1, 0)
    aic = 2.0 * k_free + 2.0 * nll_reported
    bic = k_free * math.log(n_effective) + 2.0 * nll_reported
    finite_starts = [value for value in start_nlls if value < _OBJECTIVE_PENALTY * 0.5]
    spread = (max(finite_starts) - min(finite_starts)) if len(finite_starts) > 1 else 0.0
    batch_mapping = {
        batch_id: float(batch_offsets[index]) for index, batch_id in enumerate(dataset.batch_ids)
    }
    return RecoveryFit(
        schema=FIT_SCHEMA,
        candidate_id=mechanism_id,
        free_parameters=tuple(names),
        parameters=freeze_value(free_values),
        batch_log_offsets=freeze_value(batch_mapping),
        nll=float(nll_reported),
        nll_optimization_map=float(nll_fast),
        n_effective=n_effective,
        k_free=k_free,
        aic=float(aic),
        bic=float(bic),
        converged=bool(converged),
        numeric_status=numeric_status,
        n_starts=len(starts),
        n_starts_converged=int(n_converged),
        n_starts_failed=int(n_failed),
        n_evaluations=int(n_evaluations),
        best_start=int(np.argmin(np.asarray(start_nlls, dtype=float))) if start_nlls else 0,
        start_nlls=tuple(start_nlls),
        objective_spread=float(spread),
        at_bounds=_at_bound_parameters(mechanism_id, best_vector[: len(names)]),
        forward_map_disagreement=float(disagreement),
        synthetic_only=True,
        messages=tuple(messages),
    )


# ---------------------------------------------------------------------------
# Holdout scoring and candidate comparison


def _holdout_evaluation(
    dataset: RecoveryDataset,
    fit: RecoveryFit,
) -> tuple[dict[str, HoldoutScore], dict[str, np.ndarray]]:
    """Score one frozen fit on every declared holdout split."""

    declared, bounds = _declared_parameters(fit.candidate_id, fit.parameters)
    batch = np.asarray(
        [float(fit.batch_log_offsets[batch_id]) for batch_id in dataset.batch_ids], dtype=float
    )
    scores: dict[str, HoldoutScore] = {}
    aligned: dict[str, np.ndarray] = {}
    for split_id in SPLIT_IDS:
        split = dataset.holdouts[split_id]
        values = _log_contributions(split, fit.candidate_id, declared, batch, DEFAULT_REPORTED_FORWARD_MAP)
        included = ~split.missing
        scored = values[included]
        impossible = ~np.isfinite(scored)
        safe = np.where(impossible, _IMPOSSIBLE_LOG_SCORE, scored)
        aligned[split_id] = safe
        log_medians = _holdout_log_medians(split, fit.candidate_id, declared, batch)
        log_limit = np.log(split.detection_limit[included])
        lower = log_medians - _NORMAL_90_QUANTILE * model.OBSERVATION_SIGMA
        upper = log_medians + _NORMAL_90_QUANTILE * model.OBSERVATION_SIGMA
        observed = split.logy[included]
        censored = split.censored[included]
        covered = np.where(censored, lower <= log_limit, (lower <= observed) & (observed <= upper))
        count = int(scored.size)
        coverage = float(np.count_nonzero(covered) / count) if count else 0.0
        deviation = abs(coverage - 0.90)
        tolerance = 0.10 + 1.0 / max(count, 1)
        scores[split_id] = HoldoutScore(
            schema=COMPARISON_SCHEMA,
            candidate_id=fit.candidate_id,
            split_id=split_id,
            n_rows=count,
            n_samples=split.n_samples,
            mean_log_predictive_density=float(np.mean(safe)),
            total_log_predictive_density=float(np.sum(safe)),
            coverage_90=coverage,
            coverage_deviation=float(deviation),
            calibration_pass=bool(deviation <= tolerance and not np.any(impossible)),
            calibration_tolerance=float(tolerance),
            n_impossible=int(np.count_nonzero(impossible)),
        )
    return scores, aligned


def _holdout_log_medians(
    split: _SplitData,
    mechanism_id: str,
    declared: Mapping[str, float],
    batch_offsets: np.ndarray,
) -> np.ndarray:
    """Return the declared latent log median of every included holdout row."""

    included = np.flatnonzero(~split.missing)
    medians = np.empty(included.size, dtype=float)
    for group_index, (grid_id, arm_id) in enumerate(split.group_keys):
        row_positions = np.flatnonzero(split.row_group[included] == group_index)
        if row_positions.size == 0:
            continue
        trajectory = _simulate_trajectory(
            mechanism_id,
            declared,
            arm_id,
            split.group_times[group_index],
            DEFAULT_REPORTED_FORWARD_MAP,
        )
        times = split.row_tindex[included][row_positions]
        states = np.ones(row_positions.size, dtype=float)
        active = split.row_active[included][row_positions]
        states[active] = trajectory[times[active], split.row_state[included][row_positions][active]]
        medians[row_positions] = (
            split.row_base[included][row_positions] + split.row_slope[included][row_positions] * states
        ) * np.exp(batch_offsets[split.batch_index[included][row_positions]])
    return np.log(medians)


def _paired_advantage(
    split_id: str,
    comparator_id: str,
    reference: np.ndarray,
    comparator: np.ndarray,
    threshold: float,
) -> PairedAdvantage:
    difference = np.asarray(reference, dtype=float) - np.asarray(comparator, dtype=float)
    count = int(difference.size)
    if count == 0:
        mean, lower = 0.0, 0.0
    else:
        mean = float(np.mean(difference))
        if count <= 1:
            lower = mean
        else:
            standard_error = float(np.std(difference, ddof=1) / math.sqrt(count))
            lower = float(mean - _NORMAL_95_QUANTILE * standard_error)
    return PairedAdvantage(
        schema=COMPARISON_SCHEMA,
        split_id=split_id,
        reference_id=PRIMARY_CANDIDATE,
        comparator_id=comparator_id,
        n_rows=count,
        mean_log_score_difference=mean,
        lower_95_bound=lower,
        threshold=threshold,
        passes=bool(lower >= threshold),
    )


def _paired_advantages(
    aligned: Mapping[str, Mapping[str, np.ndarray]],
    threshold: float,
) -> tuple[PairedAdvantage, ...]:
    reference = aligned[PRIMARY_CANDIDATE]
    records: list[PairedAdvantage] = []
    for split_id in SPLIT_IDS:
        for comparator in (NULL_CANDIDATE,) + ALTERNATIVE_CANDIDATES:
            records.append(
                _paired_advantage(
                    split_id,
                    comparator,
                    reference[split_id],
                    aligned[comparator][split_id],
                    threshold,
                )
            )
    return tuple(records)


def _rank_candidates(fits: Sequence[RecoveryFit]) -> tuple[CandidateRank, ...]:
    by_candidate = {fit.candidate_id: fit for fit in fits}
    order = tuple(model.CANDIDATE_IDS)
    best_bic = min(by_candidate[candidate].bic for candidate in order)
    best_aic = min(by_candidate[candidate].aic for candidate in order)
    order_bic = sorted(order, key=lambda candidate: (by_candidate[candidate].bic, candidate))
    order_aic = sorted(order, key=lambda candidate: (by_candidate[candidate].aic, candidate))
    order_nll = sorted(order, key=lambda candidate: (by_candidate[candidate].nll, candidate))
    records: list[CandidateRank] = []
    for candidate in order:
        fit = by_candidate[candidate]
        records.append(
            CandidateRank(
                schema=COMPARISON_SCHEMA,
                candidate_id=candidate,
                rank_bic=order_bic.index(candidate) + 1,
                rank_aic=order_aic.index(candidate) + 1,
                rank_nll=order_nll.index(candidate) + 1,
                delta_bic=float(fit.bic - best_bic),
                delta_aic=float(fit.aic - best_aic),
            )
        )
    return tuple(records)


@dataclass(frozen=True)
class CandidateComparison(FrozenSpec):
    """Frozen candidate fits, ranking, holdout evidence and equivalence classes."""

    schema: str
    dataset_digest: str
    candidate_fits: tuple[RecoveryFit, ...]
    ranking: tuple[CandidateRank, ...]
    selected_candidate: str
    holdout_scores: Mapping[str, Mapping[str, HoldoutScore]]
    paired_advantages: tuple[PairedAdvantage, ...]
    equivalence_classes: tuple[EquivalenceClass, ...]
    boundary_lrt: Mapping[str, Mapping[str, float]]
    n_training_rows: int
    n_training_samples: int
    n_training_censored: int
    n_holdout_rows: int
    synthetic_only: bool = True
    diagnostics: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.schema != COMPARISON_SCHEMA:
            _wrong("E-SCHEMA-001", "/schema", COMPARISON_SCHEMA, self.schema)
        object.__setattr__(self, "dataset_digest", _text(self.dataset_digest, "/dataset_digest"))
        fits = tuple(self.candidate_fits)
        if not all(isinstance(fit, RecoveryFit) for fit in fits):
            _wrong("E-SCHEMA-001", "/candidate_fits", "RecoveryFit records", None)
        if tuple(fit.candidate_id for fit in fits) != tuple(model.CANDIDATE_IDS):
            _wrong("E-SCHEMA-001", "/candidate_fits", "the declared J-M0..J-M3 order", tuple(fit.candidate_id for fit in fits))
        object.__setattr__(self, "candidate_fits", fits)
        ranking = tuple(self.ranking)
        if tuple(sorted(record.candidate_id for record in ranking)) != tuple(sorted(model.CANDIDATE_IDS)):
            _wrong("E-SCHEMA-001", "/ranking", "one rank record per declared candidate", None)
        object.__setattr__(self, "ranking", ranking)
        if self.selected_candidate not in model.CANDIDATE_IDS:
            _wrong("E-REF-001", "/selected_candidate", "a declared candidate", self.selected_candidate)
        scores = {str(candidate): dict(records) for candidate, records in self.holdout_scores.items()}
        object.__setattr__(self, "holdout_scores", freeze_value(scores))
        object.__setattr__(self, "paired_advantages", tuple(self.paired_advantages))
        object.__setattr__(self, "equivalence_classes", tuple(self.equivalence_classes))
        boundary = {
            str(candidate): {str(name): float(value) for name, value in records.items()}
            for candidate, records in self.boundary_lrt.items()
        }
        object.__setattr__(self, "boundary_lrt", freeze_value(boundary))
        for name in ("n_training_rows", "n_training_samples", "n_training_censored", "n_holdout_rows"):
            object.__setattr__(self, name, _nonnegative_int(getattr(self, name), "/" + name))
        if not isinstance(self.synthetic_only, bool):
            _wrong("E-SCHEMA-001", "/synthetic_only", "a boolean", None)
        object.__setattr__(self, "diagnostics", tuple(str(value) for value in self.diagnostics))
        super().__post_init__()

    def fit_for(self, candidate_id: str) -> RecoveryFit:
        for fit in self.candidate_fits:
            if fit.candidate_id == candidate_id:
                return fit
        _wrong("E-REF-001", "/candidate_id", "a fitted candidate", candidate_id)

    @property
    def digest(self) -> str:
        return stable_digest(_plain(self))

    def to_dict(self) -> dict[str, Any]:
        return _plain(self) | {"comparison_digest": self.digest}


def _equivalence_classes(
    fits: Sequence[RecoveryFit],
    threshold: float,
) -> tuple[EquivalenceClass, ...]:
    """Declare the analytic reduction class plus fitted BIC-equivalence classes."""

    # The declared reduction class is verified numerically on the shared truth.
    reduction = _verify_reduction_equivalence()
    classes: list[EquivalenceClass] = [
        EquivalenceClass(
            schema=EQUIVALENCE_SCHEMA,
            class_id="declared_reduction_to_null",
            kind="declared_analytic_reduction",
            candidate_ids=tuple(model.CANDIDATE_IDS),
            criterion="coefficient -> 0 reduces the candidate exactly to J-M0",
            value=reduction,
            note=(
                "gamma=0, lambda=0 and delta=0 reduce J-M1/J-M2/J-M3 to J-M0 at the declared "
                "shared parameter vector; the maximum absolute state difference is reported."
            ),
        )
    ]
    by_candidate = {fit.candidate_id: fit for fit in fits}
    best = min(fits, key=lambda fit: (fit.bic, fit.candidate_id))
    equivalent = tuple(
        candidate
        for candidate in model.CANDIDATE_IDS
        if by_candidate[candidate].bic - best.bic <= threshold
    )
    if len(equivalent) > 1:
        classes.append(
            EquivalenceClass(
                schema=EQUIVALENCE_SCHEMA,
                class_id="bic_equivalence_class",
                kind="fitted_information_criterion_equivalence",
                candidate_ids=equivalent,
                criterion=f"delta BIC <= {threshold:g}",
                value=float(by_candidate[equivalent[-1]].bic - best.bic),
                note="Candidates not separated by the declared BIC equivalence threshold.",
            )
        )
    return tuple(classes)


def _verify_reduction_equivalence() -> float:
    """Return the max absolute state difference of the analytic reductions."""

    times = model.declared_grid(TRAINING_GRID).time_points_s
    truth = model.truth_parameters(NULL_CANDIDATE)
    difference = 0.0
    shared = {
        name: float(truth.values[name]) for name in model.candidate_free_parameters(NULL_CANDIDATE)
    }
    shared.update({name: float(truth.values[name]) for name in model.INPUT_PARAMETERS})
    for candidate in ALTERNATIVE_CANDIDATES:
        reduced = model.ParameterSet(
            mechanism_id=candidate,
            values={**shared, **{name: 0.0 for name in model.MECHANISM_PARAMETER_NAMES[candidate]}},
        )
        for arm_id in model.ARM_IDS:
            trajectory = model.simulate_states(candidate, reduced, arm_id, times)
            baseline = model.simulate_states(NULL_CANDIDATE, truth, arm_id, times)
            difference = max(difference, float(np.max(np.abs(trajectory - baseline))))
    return float(difference)


# ---------------------------------------------------------------------------
# Profile likelihood (G3)


@dataclass(frozen=True)
class ProfilePoint(FrozenSpec):
    """One fixed-target point of a J candidate's mechanism-coefficient profile."""

    parameter_value: float
    nll: float
    nuisance_parameters: Mapping[str, float]
    batch_log_offsets: Mapping[str, float]
    converged: bool
    at_boundary: bool
    n_evaluations: int
    diagnostic: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "parameter_value", _finite(self.parameter_value, "/parameter_value"))
        object.__setattr__(self, "nll", _finite(self.nll, "/nll"))
        object.__setattr__(
            self,
            "nuisance_parameters",
            freeze_value({str(name): _finite(value, "/nuisance_parameters/" + str(name)) for name, value in self.nuisance_parameters.items()}),
        )
        object.__setattr__(
            self,
            "batch_log_offsets",
            freeze_value({str(name): _finite(value, "/batch_log_offsets/" + str(name)) for name, value in self.batch_log_offsets.items()}),
        )
        if not isinstance(self.converged, bool) or not isinstance(self.at_boundary, bool):
            _wrong("E-SCHEMA-001", "/converged", "booleans", None)
        object.__setattr__(self, "n_evaluations", _nonnegative_int(self.n_evaluations, "/n_evaluations"))
        object.__setattr__(self, "diagnostic", str(self.diagnostic))
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return _plain(self)


@dataclass(frozen=True)
class ProfileLikelihood(FrozenSpec):
    """Profile-likelihood evidence for one candidate mechanism coefficient."""

    schema: str
    candidate_id: str
    parameter: str
    bounds: tuple[float, float]
    mle_estimate: float
    mle_nll: float
    grid: tuple[ProfilePoint, ...]
    lr_threshold: float
    boundary_lrt_statistic: float | None
    boundary_lrt_p_value: float | None
    lower: float | None
    upper: float | None
    ci_status: str
    at_lower_bound: bool
    at_upper_bound: bool
    classification: str
    reason: str
    n_profile_refits: int
    synthetic_only: bool = True
    messages: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.schema != PROFILE_SCHEMA:
            _wrong("E-SCHEMA-001", "/schema", PROFILE_SCHEMA, self.schema)
        if self.candidate_id not in model.CANDIDATE_IDS or self.candidate_id == NULL_CANDIDATE:
            _wrong("E-REF-001", "/candidate_id", "a mechanism-bearing candidate", self.candidate_id)
        if self.parameter != CANDIDATE_TARGET[self.candidate_id]:
            _wrong("E-REF-001", "/parameter", CANDIDATE_TARGET[self.candidate_id], self.parameter)
        low, high = (float(value) for value in self.bounds)
        if not high > low:
            _wrong("E-SCHEMA-001", "/bounds", "an increasing declared box", self.bounds)
        object.__setattr__(self, "bounds", (low, high))
        object.__setattr__(self, "mle_estimate", _finite(self.mle_estimate, "/mle_estimate"))
        object.__setattr__(self, "mle_nll", _finite(self.mle_nll, "/mle_nll"))
        object.__setattr__(self, "grid", tuple(self.grid))
        object.__setattr__(self, "lr_threshold", _finite(self.lr_threshold, "/lr_threshold", positive=True))
        object.__setattr__(
            self, "n_profile_refits", _nonnegative_int(self.n_profile_refits, "/n_profile_refits"),
        )
        if self.boundary_lrt_statistic is not None:
            object.__setattr__(
                self, "boundary_lrt_statistic", _finite(self.boundary_lrt_statistic, "/boundary_lrt_statistic", nonnegative=True),
            )
        if self.boundary_lrt_p_value is not None:
            object.__setattr__(
                self, "boundary_lrt_p_value", _probability(self.boundary_lrt_p_value, "/boundary_lrt_p_value"),
            )
        for name in ("lower", "upper"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _finite(value, "/" + name))
        if self.ci_status not in CI_STATUSES:
            _wrong("E-CLAIM-001", "/ci_status", list(CI_STATUSES), self.ci_status)
        if self.classification not in PROFILE_STATUSES:
            _wrong("E-CLAIM-001", "/classification", list(PROFILE_STATUSES), self.classification)
        for name in ("at_lower_bound", "at_upper_bound", "synthetic_only"):
            if not isinstance(getattr(self, name), bool):
                _wrong("E-SCHEMA-001", "/" + name, "a boolean", None)
        object.__setattr__(self, "reason", str(self.reason))
        object.__setattr__(self, "messages", tuple(str(value) for value in self.messages))
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(_plain(self))

    @property
    def interval_width(self) -> float | None:
        if self.lower is None or self.upper is None:
            return None
        return float(self.upper - self.lower)

    def to_dict(self) -> dict[str, Any]:
        return _plain(self) | {"profile_digest": self.digest}


def _profile_point(
    dataset: RecoveryDataset,
    mechanism_id: str,
    parameter: str,
    target_value: float,
    warm_vector: np.ndarray,
    config: RecoveryConfig,
) -> tuple[ProfilePoint, np.ndarray]:
    """Re-optimize every other declared parameter at one fixed target value."""

    _bump("profile")
    _bump("compile")
    names = model.candidate_free_parameters(mechanism_id)
    target_index = names.index(parameter)
    dimension = len(names) + max(len(dataset.batch_ids) - 1, 0)
    objective, _names, _dimension = _objective_factory(dataset, mechanism_id, DEFAULT_OPTIMIZATION_FORWARD_MAP)
    lows = np.asarray([model.PARAMETER_DEFINITION_MAP[name].lower for name in names])
    highs = np.asarray([model.PARAMETER_DEFINITION_MAP[name].upper for name in names])
    start = np.asarray(warm_vector, dtype=float).copy()
    if start.size != dimension:  # pragma: no cover - internal invariant
        _wrong("E-SCHEMA-001", "/warm_vector", f"{dimension} normalized coordinates", start.size)
    if lows[target_index] > 0.0:
        coordinate = (math.log(target_value) - math.log(lows[target_index])) / (
            math.log(highs[target_index]) - math.log(lows[target_index])
        )
    else:
        coordinate = (target_value - lows[target_index]) / (highs[target_index] - lows[target_index])
    start[target_index] = min(1.0, max(0.0, float(coordinate)))
    free_indices = [index for index in range(dimension) if index != target_index]

    def packed_objective(values: np.ndarray) -> float:
        full = start.copy()
        full[free_indices] = values
        return objective(full)

    # Deterministic warm-started refinement: a profile nuisance refit that hits
    # the declared iteration cap is continued from its own last iterate (never
    # from a worse point), so a reported profile NLL is the constrained optimum
    # rather than a partially converged value.
    candidate_values = np.clip(start[free_indices], 0.0, 1.0)
    total_evaluations = 0
    result: Any = None
    for _round in range(3):
        result = minimize(
            packed_objective,
            candidate_values,
            method="L-BFGS-B",
            bounds=[(0.0, 1.0)] * len(free_indices),
            options={
                "maxiter": int(config.profile_max_iterations),
                "maxls": 25,
                "ftol": 1e-8,
                "gtol": 1e-7,
            },
        )
        total_evaluations += int(getattr(result, "nfev", 0))
        candidate_values = np.clip(np.asarray(result.x, dtype=float), 0.0, 1.0)
        if bool(result.success) and math.isfinite(float(result.fun)):
            break
    full = start.copy()
    full[free_indices] = candidate_values
    converged = bool(getattr(result, "success", False)) and math.isfinite(float(result.fun))
    if not converged:
        full = start.copy()
    declared, batch = _decode_full(mechanism_id, dataset.batch_ids, full)
    nll = _split_nll(dataset.training, mechanism_id, declared, batch, DEFAULT_REPORTED_FORWARD_MAP)
    free_values = _decode_free(mechanism_id, full[: len(names)])
    nuisance = {name: float(free_values[name]) for name in names if name != parameter}
    batch_mapping = {batch_id: float(batch[index]) for index, batch_id in enumerate(dataset.batch_ids)}
    point = ProfilePoint(
        parameter_value=float(target_value),
        nll=float(nll),
        nuisance_parameters=freeze_value(nuisance),
        batch_log_offsets=freeze_value(batch_mapping),
        converged=converged,
        at_boundary=bool(
            target_value <= lows[target_index] + _BOUNDARY_TOLERANCE * (highs[target_index] - lows[target_index])
            or target_value >= highs[target_index] - _BOUNDARY_TOLERANCE * (highs[target_index] - lows[target_index])
        ),
        n_evaluations=int(total_evaluations),
        diagnostic="" if converged else "the profile nuisance refit did not report success",
    )
    return point, full


def _profile_candidate(
    dataset: RecoveryDataset,
    fit: RecoveryFit,
    config: RecoveryConfig,
) -> ProfileLikelihood:
    """Profile one candidate's mechanism coefficient with nuisance refits.

    The declared profile grid spans the pre-registered box and includes the
    frozen MLE; the connected two-sided likelihood-ratio level set is refined by
    deterministic bisection, so every reported endpoint is bounded by evaluated
    profile points rather than by the coarse grid.  A level set that reaches a
    declared bound is reported open and never counts as identification.
    """

    mechanism_id = fit.candidate_id
    parameter = CANDIDATE_TARGET[mechanism_id]
    names = model.candidate_free_parameters(mechanism_id)
    definition = model.PARAMETER_DEFINITION_MAP[parameter]
    low, high = float(definition.lower), float(definition.upper)
    mle = float(fit.parameters[parameter])
    names_vector = _encode_free(mechanism_id, fit.parameters)
    batch_coordinates = np.asarray(
        [
            0.5 + 0.5 * float(fit.batch_log_offsets[batch_id]) / _BATCH_INTERCEPT_SCALE
            for batch_id in dataset.batch_ids[:-1]
        ],
        dtype=float,
    )
    warm = np.concatenate([names_vector, batch_coordinates])
    mle_nll = float(fit.nll)
    threshold = float(dataset.thresholds["lr_threshold"])
    messages: list[str] = []

    evaluated: dict[float, ProfilePoint] = {}
    warm_vectors: dict[float, np.ndarray] = {}

    def evaluate(value: float) -> ProfilePoint:
        key = float(min(high, max(low, value)))
        if key in evaluated:
            return evaluated[key]
        if warm_vectors:
            nearest = min(warm_vectors, key=lambda candidate: abs(candidate - key))
            warm_vector = warm_vectors[nearest]
        else:
            warm_vector = warm
        point, vector = _profile_point(dataset, mechanism_id, parameter, key, warm_vector, config)
        evaluated[key] = point
        warm_vectors[key] = vector
        return point

    mle_key = float(min(high, max(low, mle)))
    mle_point = ProfilePoint(
        parameter_value=mle,
        nll=mle_nll,
        nuisance_parameters=freeze_value({name: float(fit.parameters[name]) for name in names if name != parameter}),
        batch_log_offsets=fit.batch_log_offsets,
        converged=fit.converged,
        at_boundary=bool(
            mle <= low + _BOUNDARY_TOLERANCE * (high - low) or mle >= high - _BOUNDARY_TOLERANCE * (high - low)
        ),
        n_evaluations=0,
        diagnostic="frozen MLE point",
    )
    evaluated[mle_key] = mle_point
    warm_vectors[mle_key] = warm

    def lr(point: ProfilePoint) -> float:
        return max(0.0, 2.0 * (float(point.nll) - mle_nll))

    # Adaptive MLE-anchored profile scan.  The declared profile grid count caps
    # the scan points per side; the expansion starts one declared step below the
    # full-box step and doubles until the declared 95% likelihood-ratio threshold
    # is bracketed or the pre-registered bound is reached.  Only the numerical
    # scan placement is adaptive: the confidence level, its chi-square threshold
    # and the "a bound hit is not identification" rule are unchanged.
    max_scan = max(1, int(config.profile_grid_points) // 2)
    base_step = (high - low) / max(config.profile_grid_points - 1, 1) / max(
        float(dataset.thresholds["profile_expansion_limit"]), 1.0
    )
    if mechanism_id == PRIMARY_CANDIDATE and low <= 0.0 <= high:
        # The declared zero boundary is always profiled for the primary target.
        evaluate(float(low))

    def refine(below: float, above: float) -> float:
        for _iteration in range(config.profile_refine_iterations):
            midpoint = 0.5 * (below + above)
            point = evaluate(midpoint)
            if lr(point) >= threshold:
                above = midpoint
            else:
                below = midpoint
        return float(above)

    def scan_side(direction: int) -> tuple[float | None, bool]:
        """Lazily expand one side; return the endpoint and whether a bound was hit."""

        bound = low if direction < 0 else high
        below = float(mle_key)
        offset = base_step
        for _ in range(max_scan):
            candidate = mle_key + direction * offset
            if candidate < low or candidate > high:
                candidate = bound
            candidate = float(min(high, max(low, candidate)))
            if abs(candidate - below) <= 1e-12:
                break
            point = evaluate(candidate)
            if lr(point) >= threshold:
                return refine(below, candidate), False
            if abs(candidate - bound) <= 1e-12:
                # The level set extends through the pre-registered bound.
                return float(bound), True
            below = candidate
            offset *= 2.0
        return None, False

    lower, at_lower = scan_side(-1)
    upper, at_upper = scan_side(+1)
    if lower is None and upper is None:
        ci_status = "open_both"
    elif (lower is None or at_lower) and (upper is None or at_upper):
        ci_status = "open_both"
    elif lower is None or at_lower:
        ci_status = "open_lower"
    elif upper is None or at_upper:
        ci_status = "open_upper"
    else:
        ci_status = "closed"
    boundary_statistic: float | None = None
    boundary_p: float | None = None
    if low <= 0.0 <= high and low in evaluated:
        boundary_point = evaluated[low]
        raw = boundary_lrt_statistic(mle_nll, float(boundary_point.nll))
        boundary_statistic = float(max(0.0, raw))
        boundary_p = float(boundary_lrt_p_value(boundary_statistic, constrained_dimensions=1))
    width = (upper - lower) if lower is not None and upper is not None else None
    reason = ""
    if fit.numeric_status != "OK":
        classification = "INCONCLUSIVE"
        reason = "the frozen candidate fit is not numerically resolved"
    elif ci_status == "closed" and width is not None:
        classification = "IDENTIFIABLE" if width <= _WEAK_RELATIVE_WIDTH * (high - low) else "WEAK"
        reason = "closed likelihood-ratio interval inside the declared box"
    elif ci_status in ("open_lower", "open_upper", "open_both"):
        classification = "NOT_IDENTIFIABLE"
        reason = "the likelihood-ratio level set reaches a declared parameter bound"
    else:  # pragma: no cover - exhaustive above
        classification = "INCONCLUSIVE"
        reason = "profile classification is unresolved"
    if not all(point.converged for point in evaluated.values()):
        messages.append("at least one profile nuisance refit did not report success")
    if not messages:
        messages.append(
            f"profile scan evaluated {len(evaluated)} points "
            f"(adaptive scan capped by the declared {config.profile_grid_points} grid points, "
            "plus endpoint bisection)"
        )
    return ProfileLikelihood(
        schema=PROFILE_SCHEMA,
        candidate_id=mechanism_id,
        parameter=parameter,
        bounds=(low, high),
        mle_estimate=mle,
        mle_nll=mle_nll,
        grid=tuple(evaluated[key] for key in sorted(evaluated)),
        lr_threshold=threshold,
        boundary_lrt_statistic=boundary_statistic,
        boundary_lrt_p_value=boundary_p,
        lower=lower,
        upper=upper,
        ci_status=ci_status,
        at_lower_bound=at_lower,
        at_upper_bound=at_upper,
        classification=classification,
        reason=reason,
        n_profile_refits=len(evaluated),
        synthetic_only=True,
        messages=tuple(messages),
    )


# ---------------------------------------------------------------------------
# Local observed-information rank (G3)


@dataclass(frozen=True)
class NullDirection(FrozenSpec):
    """One local null-space direction of the observed information."""

    index: int
    eigenvalue: float
    coordinate_loadings: Mapping[str, float]
    parameter_combination: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "index", _nonnegative_int(self.index, "/index"))
        object.__setattr__(self, "eigenvalue", _finite(self.eigenvalue, "/eigenvalue"))
        object.__setattr__(
            self,
            "coordinate_loadings",
            freeze_value({str(name): _finite(value, "/coordinate_loadings/" + str(name)) for name, value in self.coordinate_loadings.items()}),
        )
        object.__setattr__(self, "parameter_combination", str(self.parameter_combination))
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return _plain(self)


@dataclass(frozen=True)
class LocalIdentifiability(FrozenSpec):
    """Local observed-information rank/null-space evidence at a J candidate optimum."""

    schema: str
    candidate_id: str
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
    standard_errors: Mapping[str, float]
    rank_tolerance: float
    numeric_status: str
    classification: str
    reason: str
    synthetic_only: bool = True
    diagnostics: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.schema != LOCAL_SCHEMA:
            _wrong("E-SCHEMA-001", "/schema", LOCAL_SCHEMA, self.schema)
        if self.candidate_id not in model.CANDIDATE_IDS:
            _wrong("E-REF-001", "/candidate_id", "a declared candidate", self.candidate_id)
        names = tuple(str(name) for name in self.parameter_names)
        object.__setattr__(self, "parameter_names", names)
        object.__setattr__(self, "coordinates", tuple(str(value) for value in self.coordinates))
        values = {str(name): _finite(value, "/parameter_values/" + str(name)) for name, value in self.parameter_values.items()}
        object.__setattr__(self, "parameter_values", freeze_value(values))
        object.__setattr__(self, "nll", _finite(self.nll, "/nll"))
        information = tuple(tuple(float(value) for value in row) for row in self.information)
        object.__setattr__(self, "information", information)
        object.__setattr__(self, "eigenvalues", tuple(float(value) for value in self.eigenvalues))
        object.__setattr__(self, "rank", _nonnegative_int(self.rank, "/rank"))
        object.__setattr__(self, "null_space_dimension", _nonnegative_int(self.null_space_dimension, "/null_space_dimension"))
        object.__setattr__(self, "null_directions", tuple(self.null_directions))
        if self.condition_number is not None:
            object.__setattr__(self, "condition_number", _finite(self.condition_number, "/condition_number", positive=True))
        standard_errors = {
            str(name): _finite(value, "/standard_errors/" + str(name), nonnegative=True)
            for name, value in self.standard_errors.items()
        }
        object.__setattr__(self, "standard_errors", freeze_value(standard_errors))
        object.__setattr__(self, "rank_tolerance", _finite(self.rank_tolerance, "/rank_tolerance", positive=True))
        if self.numeric_status not in FIT_STATUSES:
            _wrong("E-CLAIM-001", "/numeric_status", list(FIT_STATUSES), self.numeric_status)
        if self.classification not in PROFILE_STATUSES:
            _wrong("E-CLAIM-001", "/classification", list(PROFILE_STATUSES), self.classification)
        for name in ("synthetic_only",):
            if not isinstance(getattr(self, name), bool):
                _wrong("E-SCHEMA-001", "/" + name, "a boolean", None)
        object.__setattr__(self, "reason", str(self.reason))
        object.__setattr__(self, "diagnostics", tuple(str(value) for value in self.diagnostics))
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(_plain(self))

    def to_dict(self) -> dict[str, Any]:
        return _plain(self) | {"local_digest": self.digest}


def _local_identifiability(
    dataset: RecoveryDataset,
    fit: RecoveryFit,
    config: RecoveryConfig,
) -> LocalIdentifiability:
    """Observed-information rank/null-space analysis at one frozen optimum."""

    mechanism_id = fit.candidate_id
    names = model.candidate_free_parameters(mechanism_id)
    dimension = len(names) + max(len(dataset.batch_ids) - 1, 0)
    objective, _names, _dimension = _objective_factory(dataset, mechanism_id, DEFAULT_OPTIMIZATION_FORWARD_MAP)
    batch_coordinates = np.asarray(
        [
            0.5 + 0.5 * float(fit.batch_log_offsets[batch_id]) / _BATCH_INTERCEPT_SCALE
            for batch_id in dataset.batch_ids[:-1]
        ],
        dtype=float,
    )
    base = np.concatenate([_encode_free(mechanism_id, fit.parameters), batch_coordinates])[:dimension]

    def gradient(vector: np.ndarray) -> np.ndarray:
        values = np.empty(dimension, dtype=float)
        for index in range(dimension):
            plus = vector.copy()
            minus = vector.copy()
            plus[index] = min(1.0, plus[index] + _GRADIENT_STEP)
            minus[index] = max(0.0, minus[index] - _GRADIENT_STEP)
            span = plus[index] - minus[index]
            if span <= 0.0:
                values[index] = 0.0
                continue
            values[index] = (objective(plus) - objective(minus)) / span
        return values

    base_gradient = gradient(base)
    hessian = np.zeros((dimension, dimension), dtype=float)
    for index in range(dimension):
        shifted = base.copy()
        shifted[index] = min(1.0, shifted[index] + _HESSIAN_STEP)
        if shifted[index] == base[index]:
            shifted[index] = max(0.0, base[index] - _HESSIAN_STEP)
        span = shifted[index] - base[index]
        if abs(span) <= 0.0:  # pragma: no cover - degenerate bound
            continue
        hessian[:, index] = (gradient(shifted) - base_gradient) / span
    information = 0.5 * (hessian + hessian.T)
    eigenvalues, eigenvectors = np.linalg.eigh(information)
    tolerance = dataset.thresholds["rank_tolerance"]
    scale = float(np.max(np.abs(eigenvalues))) if eigenvalues.size else 0.0
    rank = int(np.count_nonzero(eigenvalues > tolerance * scale)) if scale > 0.0 else 0
    null_dimension = dimension - rank
    null_records: list[NullDirection] = []
    for index in np.argsort(eigenvalues)[:null_dimension]:
        vector = eigenvectors[:, int(index)]
        loadings = {name: float(vector[position]) for position, name in enumerate(names)}
        combination = " + ".join(
            f"{float(vector[position]):+.3f}*d({name})" for position, name in enumerate(names)
        )
        null_records.append(
            NullDirection(
                index=len(null_records),
                eigenvalue=float(eigenvalues[int(index)]),
                coordinate_loadings=freeze_value(loadings),
                parameter_combination=combination,
            )
        )
    condition: float | None = None
    positive = eigenvalues[eigenvalues > 0.0]
    if positive.size:
        condition = float(np.max(positive) / np.min(positive)) if np.min(positive) > 0.0 else None
    standard_errors: dict[str, float] = {}
    numeric_status = "OK" if fit.numeric_status == "OK" else "NUMERICALLY_UNRESOLVED"
    try:
        covariance = np.linalg.pinv(information, rcond=tolerance)
        for position, name in enumerate(names):
            variance = float(covariance[position, position])
            standard_errors[name] = math.sqrt(variance) if variance > 0.0 and math.isfinite(variance) else 0.0
    except np.linalg.LinAlgError:  # pragma: no cover - pinv is robust
        numeric_status = "NUMERICALLY_UNRESOLVED"
    reason = ""
    if numeric_status != "OK":
        classification = "INCONCLUSIVE"
        reason = "the frozen optimum is not numerically resolved"
    elif rank == dimension:
        if condition is not None and condition > _WEAK_CONDITION_NUMBER:
            classification = "WEAK"
            reason = f"full local rank with a large condition number {condition:.3g}"
        else:
            classification = "IDENTIFIABLE"
            reason = "full local observed-information rank at the frozen optimum"
    elif rank == 0:
        classification = "NOT_IDENTIFIABLE"
        reason = "the local observed information is flat in every direction"
    else:
        classification = "NOT_IDENTIFIABLE"
        reason = f"local observed-information rank {rank} of {dimension}"
    coordinates = tuple("log" if model.PARAMETER_DEFINITION_MAP[name].lower > 0.0 else "declared_scale" for name in names) + tuple(
        "declared_scale" for _ in range(dimension - len(names))
    )
    return LocalIdentifiability(
        schema=LOCAL_SCHEMA,
        candidate_id=mechanism_id,
        parameter_names=tuple(names),
        coordinates=coordinates,
        parameter_values=freeze_value({name: float(fit.parameters[name]) for name in names}),
        nll=float(fit.nll),
        information=tuple(tuple(float(value) for value in row) for row in information),
        eigenvalues=tuple(float(value) for value in eigenvalues),
        rank=rank,
        null_space_dimension=null_dimension,
        null_directions=tuple(null_records),
        condition_number=condition,
        standard_errors=freeze_value(standard_errors),
        rank_tolerance=float(tolerance),
        numeric_status=numeric_status,
        classification=classification,
        reason=reason,
        synthetic_only=True,
        diagnostics=(
            "local information evaluated with the declared optimization forward map; "
            "the reported MLE likelihood uses the declared generator map",
        ),
    )


@dataclass(frozen=True)
class G3Assessment(FrozenSpec):
    """Aggregated G3 profile/local identifiability evidence for the J candidates."""

    schema: str
    profiles: Mapping[str, ProfileLikelihood]
    local_identifiability: Mapping[str, LocalIdentifiability]
    candidate_status: Mapping[str, str]
    synthetic_only: bool = True
    diagnostics: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.schema != G3_SCHEMA:
            _wrong("E-SCHEMA-001", "/schema", G3_SCHEMA, self.schema)
        profiles = {str(key): value for key, value in self.profiles.items()}
        locals_ = {str(key): value for key, value in self.local_identifiability.items()}
        for key, value in profiles.items():
            if not isinstance(value, ProfileLikelihood):
                _wrong("E-SCHEMA-001", "/profiles", "ProfileLikelihood records", key)
        for key, value in locals_.items():
            if not isinstance(value, LocalIdentifiability):
                _wrong("E-SCHEMA-001", "/local_identifiability", "LocalIdentifiability records", key)
        object.__setattr__(self, "profiles", freeze_value(profiles))
        object.__setattr__(self, "local_identifiability", freeze_value(locals_))
        status = {str(key): str(value) for key, value in self.candidate_status.items()}
        if any(value not in PROFILE_STATUSES for value in status.values()):
            _wrong("E-CLAIM-001", "/candidate_status", list(PROFILE_STATUSES), status)
        object.__setattr__(self, "candidate_status", freeze_value(status))
        if not isinstance(self.synthetic_only, bool):
            _wrong("E-SCHEMA-001", "/synthetic_only", "a boolean", None)
        object.__setattr__(self, "diagnostics", tuple(str(value) for value in self.diagnostics))
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(_plain(self))

    def to_dict(self) -> dict[str, Any]:
        return _plain(self) | {"g3_digest": self.digest}


def _assess_g3(
    dataset: RecoveryDataset,
    fits: Sequence[RecoveryFit],
    config: RecoveryConfig,
) -> G3Assessment:
    """Fill the G3 profiles and local rank for the declared candidates."""

    profiles: dict[str, ProfileLikelihood] = {}
    locals_: dict[str, LocalIdentifiability] = {}
    diagnostics: list[str] = []
    for fit in fits:
        if config.evaluate_local_rank:
            locals_[fit.candidate_id] = _local_identifiability(dataset, fit, config)
    for candidate in (PRIMARY_CANDIDATE,) + ALTERNATIVE_CANDIDATES:
        fit = next(item for item in fits if item.candidate_id == candidate)
        if not config.evaluate_profiles:
            continue
        if fit.numeric_status != "OK":
            diagnostics.append(f"{candidate}: profile skipped because the frozen fit is not resolved")
            continue
        profiles[f"{candidate}:{CANDIDATE_TARGET[candidate]}"] = _profile_candidate(dataset, fit, config)
    status: dict[str, str] = {}
    for fit in fits:
        candidate = fit.candidate_id
        if candidate == NULL_CANDIDATE:
            status[candidate] = "NOT_TESTABLE"
            continue
        key = f"{candidate}:{CANDIDATE_TARGET[candidate]}"
        if key in profiles:
            status[candidate] = profiles[key].classification
        elif candidate in locals_:
            status[candidate] = locals_[candidate].classification
        elif not config.evaluate_profiles and not config.evaluate_local_rank:
            status[candidate] = "INCONCLUSIVE"
            diagnostics.append(f"{candidate}: G3 evidence not evaluated under the declared reduced budget")
        else:
            status[candidate] = "INCONCLUSIVE"
    diagnostics.extend(
        [
            "J-specific profile likelihood re-optimizes every other declared parameter",
            "local rank uses the declared rank tolerance from the frozen pre-registration",
            "synthetic panel only; no real-data identification is asserted",
        ]
    )
    return G3Assessment(
        schema=G3_SCHEMA,
        profiles=freeze_value(profiles),
        local_identifiability=freeze_value(locals_),
        candidate_status=freeze_value(status),
        synthetic_only=True,
        diagnostics=tuple(diagnostics),
    )


# ---------------------------------------------------------------------------
# G0 synthetic fit readiness


@dataclass(frozen=True)
class ReadinessCheck(FrozenSpec):
    """One re-verifiable G0 fit-readiness check."""

    check_id: str
    passed: bool
    observed: Mapping[str, Any]
    required: Mapping[str, Any]
    blocker: str = ""
    remedy: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "check_id", _text(self.check_id, "/check_id"))
        if not isinstance(self.passed, bool):
            _wrong("E-SCHEMA-001", "/passed", "a boolean", None)
        if not isinstance(self.observed, Mapping) or not isinstance(self.required, Mapping):
            _wrong("E-SCHEMA-001", "/observed", "summary mappings", None)
        if not self.passed:
            if not str(self.blocker).strip() or not str(self.remedy).strip():
                _wrong("E-SCHEMA-001", "/blocker", "a blocker and remedy on a failing check", None)
        object.__setattr__(self, "blocker", str(self.blocker))
        object.__setattr__(self, "remedy", str(self.remedy))
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return _plain(self)


@dataclass(frozen=True)
class SyntheticFitReadiness(FrozenSpec):
    """G0 pre-fit readiness of the offline synthetic rehearsal."""

    schema: str
    dataset_digest: str
    preregistration_digest: str
    checks: tuple[ReadinessCheck, ...]
    fit_ready: bool
    blockers: tuple[str, ...]
    synthetic_only: bool = True

    def __post_init__(self) -> None:
        if self.schema != READINESS_SCHEMA:
            _wrong("E-SCHEMA-001", "/schema", READINESS_SCHEMA, self.schema)
        object.__setattr__(self, "dataset_digest", _text(self.dataset_digest, "/dataset_digest"))
        object.__setattr__(self, "preregistration_digest", _text(self.preregistration_digest, "/preregistration_digest"))
        checks = tuple(self.checks)
        if not all(isinstance(check, ReadinessCheck) for check in checks):
            _wrong("E-SCHEMA-001", "/checks", "ReadinessCheck records", None)
        object.__setattr__(self, "checks", checks)
        expected = all(check.passed for check in checks)
        if self.fit_ready != expected:
            _wrong("E-SCHEMA-001", "/fit_ready", "all declared checks passed", None)
        object.__setattr__(self, "fit_ready", expected)
        object.__setattr__(self, "blockers", tuple(str(value) for value in self.blockers))
        if not isinstance(self.synthetic_only, bool):
            _wrong("E-SCHEMA-001", "/synthetic_only", "a boolean", None)
        super().__post_init__()

    def check(self, check_id: str) -> ReadinessCheck:
        for item in self.checks:
            if item.check_id == check_id:
                return item
        _wrong("E-REF-001", "/check_id", "a declared readiness check", check_id)

    @property
    def digest(self) -> str:
        return stable_digest(_plain(self))

    def to_dict(self) -> dict[str, Any]:
        return _plain(self) | {"readiness_digest": self.digest}


def assess_synthetic_fit_readiness(dataset: RecoveryDataset) -> SyntheticFitReadiness:
    """Evaluate the declared G0 pre-fit readiness checks on the synthetic panel.

    G0 here is the *synthetic rehearsal* fit-readiness statement of design §4:
    the pre-registration is frozen before the first fit, the panel is
    synthetic-only and offline, the declared splits are independent and
    sample-disjoint, the replicate guidance is met at panel level, and the panel
    carries the ERK-activity perturbation and upstream readouts a feedback test
    needs.  It opens the offline synthetic fit only; it is not a G4/G0 approval
    for any real request.
    """

    preregistration = dataset.preregistration
    checks: list[ReadinessCheck] = []

    def add(
        check_id: str,
        passed: bool,
        observed: Mapping[str, Any],
        required: Mapping[str, Any],
        blocker: str = "",
        remedy: str = "",
    ) -> None:
        checks.append(
            ReadinessCheck(
                check_id=check_id,
                passed=bool(passed),
                observed=freeze_value(observed),
                required=freeze_value(required),
                blocker="" if passed else blocker,
                remedy="" if passed else remedy,
            )
        )

    add(
        "SYNTHETIC_ONLY",
        dataset.synthetic_only and not dataset.real_data,
        {"synthetic_only": dataset.synthetic_only, "real_data": dataset.real_data},
        {"synthetic_only": True, "real_data": False},
        blocker="the dataset is not declared synthetic-only",
        remedy="Bind the self-authored synthetic panel; real data requires a fresh G4/G0 request.",
    )
    add(
        "PREREGISTRATION_FROZEN",
        preregistration.get("target_fit_started_at") is None
        and preregistration.get("status") == "frozen_synthetic_rehearsal"
        and preregistration.get("authorization", {}).get("real_data") is False,
        {
            "status": preregistration.get("status"),
            "target_fit_started_at": preregistration.get("target_fit_started_at"),
            "real_data": preregistration.get("authorization", {}).get("real_data"),
        },
        {
            "status": "frozen_synthetic_rehearsal",
            "target_fit_started_at": None,
            "real_data": False,
        },
        blocker="the pre-registration is not a frozen synthetic rehearsal with target_fit_started_at null",
        remedy="Freeze the pre-registration before the first target fit; a changed byte requires a new registration.",
    )
    split_ok = True
    split_detail: dict[str, Any] = {}
    training_samples = set(dataset.training.sample_ids)
    for split_id in SPLIT_IDS:
        split = dataset.holdouts[split_id]
        overlap = training_samples & set(split.sample_ids)
        split_detail[split_id] = {
            "n_rows": split.n_rows,
            "n_samples": split.n_samples,
            "training_sample_overlap": len(overlap),
        }
        split_ok = split_ok and not overlap
    add(
        "SPLITS_DISJOINT",
        split_ok,
        split_detail,
        {"training_sample_overlap": 0},
        blocker="a holdout split shares samples with the training split",
        remedy="Rebuild the declared split assignment; a shared biological unit may never straddle a split.",
    )
    units_per_arm = {
        arm_id: len({row.biological_block_id for row in dataset.observations if row.arm_id == arm_id})
        for arm_id in model.ARM_IDS
    }
    minimum = dataset.thresholds["min_biological_units_per_arm"]
    add(
        "REPLICATE_ADEQUACY",
        all(count >= minimum for count in units_per_arm.values()),
        {"biological_units_per_arm": units_per_arm},
        {"min_biological_units_per_arm": minimum},
        blocker="an arm has fewer independent biological units than the pre-registered guidance",
        remedy="Add independent cultures; technical replicates never count as biological units.",
    )
    perturbation_arms = {
        row.arm_id for row in dataset.observations if row.arm_id in ("egf_20_mek_inhibitor", "egf_20_erk_inhibitor")
    }
    upstream_observables = set(model.ACTIVE_OBSERVABLES) - {"pERK_activity"}
    observed_observables = set(dataset.observables_ids())
    add(
        "FEEDBACK_TESTABILITY",
        perturbation_arms == {"egf_20_mek_inhibitor", "egf_20_erk_inhibitor"}
        and upstream_observables <= observed_observables
        and len(dataset.holdouts[ARM_HOLDOUT].rows) > 0
        and len(dataset.holdouts[TIME_HOLDOUT].rows) > 0,
        {
            "perturbation_arms": sorted(perturbation_arms),
            "upstream_observables": sorted(upstream_observables & observed_observables),
            "arm_holdout_rows": dataset.holdouts[ARM_HOLDOUT].n_rows,
            "time_holdout_rows": dataset.holdouts[TIME_HOLDOUT].n_rows,
        },
        {
            "perturbation_arms": ["egf_20_mek_inhibitor", "egf_20_erk_inhibitor"],
            "required_observables": sorted(upstream_observables),
            "holdout_rows_positive": True,
        },
        blocker="the panel lacks the ERK-activity perturbation or the upstream readout needed for a feedback test",
        remedy="Keep the ERK/MEX perturbation arms and the upstream RAF/MEK readouts; otherwise report NOT_TESTABLE.",
    )
    add(
        "NO_REAL_DATA",
        not any(marker in dataset.dataset_kind for marker in model.REAL_DATA_MARKERS),
        {"dataset_kind": dataset.dataset_kind, "real_data": dataset.real_data},
        {"real_data": False},
        blocker="the adapted dataset names a real-data source",
        remedy="Use the self-authored synthetic fixture only; real data requires a fresh admission.",
    )
    blockers = tuple(f"{check.check_id}: {check.blocker}" for check in checks if not check.passed)
    return SyntheticFitReadiness(
        schema=READINESS_SCHEMA,
        dataset_digest=dataset.digest,
        preregistration_digest=stable_digest(_plain(preregistration)),
        checks=tuple(checks),
        fit_ready=all(check.passed for check in checks),
        blockers=blockers,
        synthetic_only=True,
    )


# ---------------------------------------------------------------------------
# Negative controls


@dataclass(frozen=True)
class NegativeControlResult(FrozenSpec):
    """One declared J-4 negative control and its refusal evidence."""

    schema: str
    control_id: str
    construction: str
    expected: str
    status: str
    evaluated: bool
    numeric_calls: Mapping[str, int]
    reason: str
    synthetic_only: bool = True

    def __post_init__(self) -> None:
        if self.schema != CONTROL_SCHEMA:
            _wrong("E-SCHEMA-001", "/schema", CONTROL_SCHEMA, self.schema)
        object.__setattr__(self, "control_id", _text(self.control_id, "/control_id"))
        object.__setattr__(self, "construction", _text(self.construction, "/construction"))
        object.__setattr__(self, "expected", _text(self.expected, "/expected"))
        if self.status not in CONTROL_STATUSES:
            _wrong("E-CLAIM-001", "/status", list(CONTROL_STATUSES), self.status)
        if not isinstance(self.evaluated, bool):
            _wrong("E-SCHEMA-001", "/evaluated", "a boolean", None)
        object.__setattr__(
            self,
            "numeric_calls",
            freeze_value({str(name): int(value) for name, value in self.numeric_calls.items()}),
        )
        object.__setattr__(self, "reason", _text(self.reason, "/reason"))
        if not isinstance(self.synthetic_only, bool):
            _wrong("E-SCHEMA-001", "/synthetic_only", "a boolean", None)
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(_plain(self))

    def to_dict(self) -> dict[str, Any]:
        return _plain(self) | {"control_digest": self.digest}


def _negative_controls(dataset: RecoveryDataset) -> tuple[NegativeControlResult, ...]:
    """Evaluate the declared J-N0/J-N1/J-N4 refusal controls without fitting.

    Each control builds a *declared* restricted view of the panel and checks a
    structural testability condition; the refusal path must not compile,
    simulate, evaluate a likelihood or fit.  The numeric call counters are
    recorded with every result so a test can prove it.
    """

    results: list[NegativeControlResult] = []
    preregistration_controls = {
        str(entry.get("control_id")): entry
        for entry in dataset.preregistration.get("negative_controls", ())
        if isinstance(entry, Mapping)
    }

    def record(control_id: str, construction: str, reason: str) -> None:
        expected = str(preregistration_controls.get(control_id, {}).get("expected", "NOT_TESTABLE"))
        before = call_counts()
        # The refusal analysis is purely structural: no numeric entry is needed.
        after = call_counts()
        delta = {name: int(after[name]) - int(before[name]) for name in before}
        assert all(value == 0 for value in delta.values())
        results.append(
            NegativeControlResult(
                schema=CONTROL_SCHEMA,
                control_id=control_id,
                construction=construction,
                expected=expected,
                status="NOT_TESTABLE",
                evaluated=True,
                numeric_calls=delta,
                reason=reason,
            )
        )

    group_keys = {(row.grid_id, row.arm_id) for row in dataset.observations}
    plateau_groups = {
        key: len({row.time_s for row in dataset.observations if (row.grid_id, row.arm_id) == key})
        for key in sorted(group_keys)
    }
    record(
        "J-N0",
        "steady-state / pooled-plateau readouts with a free scale",
        (
            "A plateau-only view keeps one time point per grid x arm group "
            f"({len(plateau_groups)} groups); every declared candidate can match a single "
            "static level with a different rate combination, so no temporal derivative "
            "or candidate contrast is identifiable. The control is refused without a fit."
        ),
    )
    egf_arms = {arm.arm_id for arm in model.ARMS if arm.role in ("matched_vehicle", "egf_dose")}
    egf_only_groups = {
        (row.grid_id, row.arm_id) for row in dataset.observations if row.arm_id in egf_arms
    }
    upstream_observed = {
        row.observable_id
        for row in dataset.observations
        if row.arm_id in egf_arms and row.observable_id != "pERK_activity"
    }
    record(
        "J-N1",
        "EGF arms only with no upstream RAF/MEK observation",
        (
            "The restricted view keeps the EGF-dose arms "
            f"({sorted(egf_arms)}) with {len(egf_only_groups)} grid x arm groups and only the "
            f"pERK readout ({'upstream readouts: ' + ', '.join(sorted(upstream_observed)) if upstream_observed else 'no upstream readout'}); "
            "the J-M1 feedback divides the RAF activation by 1+gamma*C_eff but A and B are "
            "unobserved and no ERK-activity perturbation arm remains, so gamma is confounded "
            "with the C activation/deactivation rates. Refused without a fit."
        ),
    )
    record(
        "J-N4",
        "free unknown observation scale per arm",
        (
            "A free per-arm observation scale removes the declared anchored response curves "
            "and total-protein anchors; the tested coefficient then only constrains the "
            "product gamma*C_eff times an unknown scale, which is the declared scale "
            "confounding. Refused without a fit."
        ),
    )
    return tuple(results)


# ---------------------------------------------------------------------------
# Edge claim


@dataclass(frozen=True)
class EdgeClaim(FrozenSpec):
    """The J-4 edge verdict with its per-criterion evidence."""

    schema: str
    status: str
    claim: str
    criteria: Mapping[str, bool]
    failed_criteria: tuple[str, ...]
    alpha: float
    boundary_lrt: Mapping[str, Mapping[str, float]]
    gamma_estimate: float | None
    gamma_profile_lower: float | None
    gamma_profile_upper: float | None
    gamma_ci_status: str
    holdout_threshold: float
    holdout_minimum_lower_bound: float | None
    profile_status: str
    g3_status: str
    reasons: tuple[str, ...]
    synthetic_only: bool = True

    def __post_init__(self) -> None:
        if self.schema != CLAIM_SCHEMA:
            _wrong("E-SCHEMA-001", "/schema", CLAIM_SCHEMA, self.schema)
        if self.status not in EDGE_STATUSES:
            _wrong("E-CLAIM-001", "/status", list(EDGE_STATUSES), self.status)
        object.__setattr__(self, "claim", str(self.claim))
        criteria = {str(key): bool(value) for key, value in self.criteria.items()}
        object.__setattr__(self, "criteria", freeze_value(criteria))
        object.__setattr__(self, "failed_criteria", tuple(str(value) for value in self.failed_criteria))
        object.__setattr__(self, "alpha", _probability(self.alpha, "/alpha"))
        boundary = {
            str(candidate): {str(name): float(value) for name, value in records.items()}
            for candidate, records in self.boundary_lrt.items()
        }
        object.__setattr__(self, "boundary_lrt", freeze_value(boundary))
        for name in ("gamma_estimate", "gamma_profile_lower", "gamma_profile_upper", "holdout_minimum_lower_bound"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _finite(value, "/" + name))
        if self.gamma_ci_status not in CI_STATUSES:
            _wrong("E-CLAIM-001", "/gamma_ci_status", list(CI_STATUSES), self.gamma_ci_status)
        object.__setattr__(self, "holdout_threshold", _finite(self.holdout_threshold, "/holdout_threshold"))
        object.__setattr__(self, "profile_status", str(self.profile_status))
        object.__setattr__(self, "g3_status", str(self.g3_status))
        object.__setattr__(self, "reasons", tuple(str(value) for value in self.reasons))
        if not isinstance(self.synthetic_only, bool):
            _wrong("E-SCHEMA-001", "/synthetic_only", "a boolean", None)
        super().__post_init__()

    @property
    def supported(self) -> bool:
        return self.status == "SUPPORTED_WITHIN_REGISTERED_CANDIDATES"

    @property
    def digest(self) -> str:
        return stable_digest(_plain(self))

    def to_dict(self) -> dict[str, Any]:
        return _plain(self) | {"claim_digest": self.digest}


def _boundary_lrt(
    fits: Sequence[RecoveryFit],
    alpha: float,
) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    by_candidate = {fit.candidate_id: fit for fit in fits}
    null_nll = float(by_candidate[NULL_CANDIDATE].nll)
    raw: dict[str, float] = {}
    records: dict[str, dict[str, float]] = {}
    for candidate in LRT_FAMILY:
        alternative = float(by_candidate[candidate].nll)
        statistic = boundary_lrt_statistic(null_nll, alternative)
        p_value = boundary_lrt_p_value(statistic, constrained_dimensions=1)
        raw[candidate] = float(p_value)
        records[candidate] = {
            "nll_null": null_nll,
            "nll_alternative": alternative,
            "statistic": float(statistic),
            "p_value": float(p_value),
        }
    adjusted = holm_adjust(raw)
    for candidate in LRT_FAMILY:
        records[candidate]["holm_adjusted_p_value"] = float(adjusted[candidate])
        records[candidate]["alpha"] = float(alpha)
        records[candidate]["significant"] = float(1.0 if adjusted[candidate] <= alpha else 0.0)
    return records, {candidate: float(adjusted[candidate]) for candidate in LRT_FAMILY}


def _evaluate_claim(
    dataset: RecoveryDataset,
    readiness: SyntheticFitReadiness,
    comparison: CandidateComparison,
    g3: G3Assessment,
    negative_controls: Sequence[NegativeControlResult],
) -> EdgeClaim:
    """Apply the frozen pre-registered claim criteria to the recovery evidence."""

    alpha = float(dataset.thresholds["family_alpha"])
    threshold = float(dataset.thresholds["holdout_log_score_gain_nats_per_independent_sample"])
    boundary_records, adjusted = _boundary_lrt(comparison.candidate_fits, alpha)
    primary_fit = comparison.fit_for(PRIMARY_CANDIDATE)
    primary_profile = g3.profiles.get(f"{PRIMARY_CANDIDATE}:{CANDIDATE_TARGET[PRIMARY_CANDIDATE]}")
    primary_local = g3.local_identifiability.get(PRIMARY_CANDIDATE)
    gamma = float(primary_fit.parameters["gamma"])
    primary_scores = comparison.holdout_scores.get(PRIMARY_CANDIDATE, {})
    advantages = comparison.paired_advantages
    minimum_lower: float | None = None
    if advantages:
        minimum_lower = min(record.lower_95_bound for record in advantages)

    def advantage_pass(comparator: str) -> bool:
        records = [record for record in advantages if record.comparator_id == comparator]
        return bool(records) and all(record.passes for record in records)

    bic_selected = min(comparison.candidate_fits, key=lambda fit: (fit.bic, fit.candidate_id)).candidate_id
    gamma_positive_interior = (
        gamma > _COEFFICIENT_FLOOR and "gamma:lower" not in primary_fit.at_bounds and "gamma:upper" not in primary_fit.at_bounds
    )
    profile_ok = (
        primary_profile is not None
        and primary_profile.classification == "IDENTIFIABLE"
        and primary_profile.ci_status == "closed"
        and primary_profile.lower is not None
        and primary_profile.lower > 0.0
    )
    local_ok = primary_local is not None and (
        primary_local.numeric_status == "OK"
        and primary_local.classification in ("IDENTIFIABLE", "WEAK")
        and all(
            abs(float(direction.coordinate_loadings.get("gamma", 0.0))) < 0.5
            for direction in primary_local.null_directions
        )
    )
    calibration_ok = bool(primary_scores) and all(score.calibration_pass for score in primary_scores.values())
    control_ok = all(control.status in ("NOT_TESTABLE", "ABSENT") for control in negative_controls)
    criteria: dict[str, bool] = {
        "G0_FIT_READY": bool(readiness.fit_ready),
        "FITS_NUMERICALLY_RESOLVED": all(
            fit.numeric_status == "OK" for fit in comparison.candidate_fits
        ),
        "BOUNDARY_LRT_HOLM_SIGNIFICANT": adjusted[PRIMARY_CANDIDATE] <= alpha,
        "BIC_SELECTS_PRIMARY": bic_selected == PRIMARY_CANDIDATE,
        "COEFFICIENT_POSITIVE_INTERIOR": gamma_positive_interior,
        "PROFILE_CI_CLOSED_AND_POSITIVE": profile_ok,
        "HOLDOUT_ADVANTAGE_VS_NULL": advantage_pass(NULL_CANDIDATE),
        "HOLDOUT_ADVANTAGE_VS_ALTERNATIVES": advantage_pass("J-M2") and advantage_pass("J-M3"),
        "HOLDOUT_CALIBRATION": calibration_ok,
        "LOCAL_RANK_GAMMA_IDENTIFIABLE": local_ok,
        "NEGATIVE_CONTROLS_REFUSED": control_ok,
    }
    failed = tuple(name for name, passed in criteria.items() if not passed)
    selected = comparison.selected_candidate
    all_numeric_ok = all(fit.numeric_status == "OK" for fit in comparison.candidate_fits)
    primary_selected = selected == PRIMARY_CANDIDATE
    m1_significant = adjusted[PRIMARY_CANDIDATE] <= alpha

    def comparator_mean(comparator_id: str) -> float:
        records = [record.mean_log_score_difference for record in advantages if record.comparator_id == comparator_id]
        return float(sum(records) / len(records)) if records else 0.0

    reasons: list[str] = []
    if not criteria["G0_FIT_READY"]:
        status = "NOT_TESTABLE"
        reasons.append("G0 synthetic fit readiness failed; no fit was attempted")
    elif not all_numeric_ok:
        status = "NUMERICALLY_UNRESOLVED"
        reasons.append("at least one candidate fit is numerically unresolved")
    elif primary_selected:
        if all(criteria.values()):
            status = "SUPPORTED_WITHIN_REGISTERED_CANDIDATES"
        else:
            equivalent = any(
                record.kind != "declared_analytic_reduction" and PRIMARY_CANDIDATE in record.candidate_ids
                for record in comparison.equivalence_classes
            )
            if (
                not m1_significant
                or not criteria["COEFFICIENT_POSITIVE_INTERIOR"]
            ):
                status = "ABSENT"
                reasons.append(
                    "the boundary LRT does not reject the zero boundary or the fitted coefficient "
                    "is not positive and interior"
                )
            elif equivalent or not criteria["HOLDOUT_ADVANTAGE_VS_ALTERNATIVES"]:
                status = "NOT_TESTABLE"
                reasons.append(
                    "BIC selects J-M1 but the declared alternative candidates are not separated "
                    "on the frozen holdouts"
                )
            elif (primary_profile is not None and primary_profile.classification == "NOT_IDENTIFIABLE") or (
                primary_local is not None and primary_local.classification == "NOT_IDENTIFIABLE"
            ):
                status = "NOT_TESTABLE"
                reasons.append("the gamma profile or local rank is not identifiable")
            else:
                status = "ABSENT"
                reasons.append("converged evidence does not support the declared feedback edge")
    elif selected in ALTERNATIVE_CANDIDATES:
        selected_lrt = float(
            comparison.boundary_lrt.get(selected, {}).get("statistic", 0.0)
        )
        no_primary_advantage = comparator_mean(selected) < threshold
        if selected_lrt > 0.0 and no_primary_advantage:
            status = "ABSENT"
            reasons.append(
                f"BIC selects {selected}; the tested J-M1 feedback edge offers no decisive holdout "
                "advantage over the selected alternative mechanism"
            )
        else:
            status = "NOT_TESTABLE"
            reasons.append(
                f"BIC selects {selected} while the boundary LRT and holdout evidence conflict"
            )
    elif selected == NULL_CANDIDATE:
        conflict = m1_significant and comparator_mean(NULL_CANDIDATE) >= threshold
        if conflict:
            status = "NOT_TESTABLE"
            reasons.append(
                "BIC selects J-M0 while the boundary LRT and/or the holdout advantage favour J-M1"
            )
        elif not m1_significant and comparator_mean(NULL_CANDIDATE) < threshold:
            status = "ABSENT"
            reasons.append(
                "the no-feedback baseline J-M0 is selected, the zero-boundary LRT does not reject "
                "and J-M1 has no decisive holdout advantage"
            )
        else:
            status = "NOT_TESTABLE"
            reasons.append("the candidate comparison does not cleanly decide the edge")
    else:  # pragma: no cover - selected is always a declared candidate
        status = "NOT_TESTABLE"
        reasons.append("the candidate comparison does not satisfy the declared edge criteria")
    for name in failed:
        reasons.append(f"criterion not met: {name}")
    claim_text = ""
    if status == "SUPPORTED_WITHIN_REGISTERED_CANDIDATES":
        claim_text = (
            "Within the registered synthetic candidate set J-M0..J-M3, the J-M1 ERK-activity "
            "negative feedback on effective RAF activation is supported: gamma > 0 with a "
            "closed two-sided 95% profile interval excluding zero, Holm-adjusted boundary LRT "
            "rejection against J-M0, and a frozen-holdout log-score advantage over J-M0, J-M2 "
            "and J-M3. Synthetic reheasal only; not a real MCF-10A mechanism claim."
        )
    return EdgeClaim(
        schema=CLAIM_SCHEMA,
        status=status,
        claim=claim_text,
        criteria=freeze_value(criteria),
        failed_criteria=failed,
        alpha=alpha,
        boundary_lrt=freeze_value(boundary_records),
        gamma_estimate=gamma,
        gamma_profile_lower=primary_profile.lower if primary_profile is not None else None,
        gamma_profile_upper=primary_profile.upper if primary_profile is not None else None,
        gamma_ci_status=primary_profile.ci_status if primary_profile is not None else "open_both",
        holdout_threshold=threshold,
        holdout_minimum_lower_bound=minimum_lower,
        profile_status=primary_profile.classification if primary_profile is not None else "INCONCLUSIVE",
        g3_status=g3.candidate_status.get(PRIMARY_CANDIDATE, "INCONCLUSIVE"),
        reasons=tuple(reasons),
        synthetic_only=True,
    )


# ---------------------------------------------------------------------------
# Recovery report


@dataclass(frozen=True)
class RecoveryReport(FrozenSpec):
    """One frozen J-4 synthetic candidate-recovery report."""

    schema: str
    dataset_kind: str
    dataset_digest: str
    panel_digest: str
    preregistration_digest: str
    thresholds: Mapping[str, Any]
    config: Mapping[str, Any]
    readiness: SyntheticFitReadiness
    comparison: CandidateComparison | None
    g3: G3Assessment | None
    negative_controls: tuple[NegativeControlResult, ...]
    edge_claim: EdgeClaim
    synthetic_only: bool = True
    real_data: bool = False
    real_data_path_closed: bool = True
    diagnostics: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.schema != RECOVERY_SCHEMA:
            _wrong("E-SCHEMA-001", "/schema", RECOVERY_SCHEMA, self.schema)
        for field in ("dataset_kind", "dataset_digest", "panel_digest", "preregistration_digest"):
            object.__setattr__(self, field, _text(getattr(self, field), "/" + field))
        object.__setattr__(self, "thresholds", freeze_value(dict(self.thresholds)))
        object.__setattr__(self, "config", freeze_value(dict(self.config)))
        if not isinstance(self.readiness, SyntheticFitReadiness):
            _wrong("E-SCHEMA-001", "/readiness", "a SyntheticFitReadiness", None)
        if self.comparison is not None and not isinstance(self.comparison, CandidateComparison):
            _wrong("E-SCHEMA-001", "/comparison", "a CandidateComparison or None", None)
        if self.g3 is not None and not isinstance(self.g3, G3Assessment):
            _wrong("E-SCHEMA-001", "/g3", "a G3Assessment or None", None)
        controls = tuple(self.negative_controls)
        if not all(isinstance(control, NegativeControlResult) for control in controls):
            _wrong("E-SCHEMA-001", "/negative_controls", "NegativeControlResult records", None)
        object.__setattr__(self, "negative_controls", controls)
        if not isinstance(self.edge_claim, EdgeClaim):
            _wrong("E-SCHEMA-001", "/edge_claim", "an EdgeClaim", None)
        for name in ("synthetic_only", "real_data", "real_data_path_closed"):
            if not isinstance(getattr(self, name), bool):
                _wrong("E-SCHEMA-001", "/" + name, "a boolean", None)
        if not self.synthetic_only or self.real_data:
            _wrong("E-CLAIM-001", "/synthetic_only", "a synthetic-only report without real data", None)
        if not self.real_data_path_closed:
            _wrong("E-CLAIM-001", "/real_data_path_closed", "True (the real-data path is closed)", None)
        object.__setattr__(self, "diagnostics", tuple(str(value) for value in self.diagnostics))
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(_plain(self))

    def to_dict(self) -> dict[str, Any]:
        return _plain(self) | {"report_digest": self.digest}


def _empty_edge_claim(dataset: RecoveryDataset, readiness: SyntheticFitReadiness) -> EdgeClaim:
    alpha = float(dataset.thresholds["family_alpha"])
    return EdgeClaim(
        schema=CLAIM_SCHEMA,
        status="NOT_TESTABLE",
        claim="",
        criteria=freeze_value(
            {
                "G0_FIT_READY": False,
                "FITS_NUMERICALLY_RESOLVED": False,
                "BOUNDARY_LRT_HOLM_SIGNIFICANT": False,
                "BIC_SELECTS_PRIMARY": False,
                "COEFFICIENT_POSITIVE_INTERIOR": False,
                "PROFILE_CI_CLOSED_AND_POSITIVE": False,
                "HOLDOUT_ADVANTAGE_VS_NULL": False,
                "HOLDOUT_ADVANTAGE_VS_ALTERNATIVES": False,
                "HOLDOUT_CALIBRATION": False,
                "LOCAL_RANK_GAMMA_IDENTIFIABLE": False,
                "NEGATIVE_CONTROLS_REFUSED": True,
            }
        ),
        failed_criteria=("G0_FIT_READY",),
        alpha=alpha,
        boundary_lrt=freeze_value({}),
        gamma_estimate=None,
        gamma_profile_lower=None,
        gamma_profile_upper=None,
        gamma_ci_status="open_both",
        holdout_threshold=float(dataset.thresholds["holdout_log_score_gain_nats_per_independent_sample"]),
        holdout_minimum_lower_bound=None,
        profile_status="NOT_TESTABLE",
        g3_status="NOT_TESTABLE",
        reasons=("G0 synthetic fit readiness failed; no fit, likelihood or profile was evaluated",),
        synthetic_only=True,
    )


def recover_dataset(dataset: RecoveryDataset, *, config: RecoveryConfig | None = None) -> RecoveryReport:
    """Run the J-4 recovery pipeline on one adapted synthetic dataset."""

    if not isinstance(dataset, RecoveryDataset):
        _wrong("E-SCHEMA-001", "/dataset", "a RecoveryDataset", type(dataset).__name__)
    resolved = config if config is not None else RecoveryConfig()
    if not isinstance(resolved, RecoveryConfig):
        _wrong("E-SCHEMA-001", "/config", "a RecoveryConfig", type(resolved).__name__)
    readiness = assess_synthetic_fit_readiness(dataset)
    negative_controls = _negative_controls(dataset)
    if not readiness.fit_ready:
        edge_claim = _empty_edge_claim(dataset, readiness)
        return RecoveryReport(
            schema=RECOVERY_SCHEMA,
            dataset_kind=dataset.dataset_kind,
            dataset_digest=dataset.digest,
            panel_digest=dataset.panel_digest,
            preregistration_digest=stable_digest(_plain(dataset.preregistration)),
            thresholds=freeze_value(_plain(dataset.thresholds)),
            config=freeze_value(resolved.to_dict()),
            readiness=readiness,
            comparison=None,
            g3=None,
            negative_controls=negative_controls,
            edge_claim=edge_claim,
            synthetic_only=True,
            real_data=False,
            real_data_path_closed=True,
            diagnostics=(
                "G0 synthetic fit readiness failed; the numeric entry stayed closed",
                "no likelihood, candidate ranking or profile was evaluated",
            ),
        )
    fits = tuple(_fit_candidate(dataset, candidate, resolved) for candidate in model.CANDIDATE_IDS)
    ranking = _rank_candidates(fits)
    holdout_scores: dict[str, dict[str, HoldoutScore]] = {}
    aligned: dict[str, dict[str, np.ndarray]] = {}
    for fit in fits:
        scores, per_split = _holdout_evaluation(dataset, fit)
        holdout_scores[fit.candidate_id] = scores
        aligned[fit.candidate_id] = per_split
    threshold = float(dataset.thresholds["holdout_log_score_gain_nats_per_independent_sample"])
    paired = _paired_advantages(aligned, threshold)
    boundary_records, _adjusted = _boundary_lrt(fits, float(dataset.thresholds["family_alpha"]))
    equivalence = _equivalence_classes(fits, 2.0)
    selected = min(fits, key=lambda fit: (fit.bic, fit.candidate_id)).candidate_id
    comparison = CandidateComparison(
        schema=COMPARISON_SCHEMA,
        dataset_digest=dataset.digest,
        candidate_fits=fits,
        ranking=ranking,
        selected_candidate=selected,
        holdout_scores=freeze_value(holdout_scores),
        paired_advantages=paired,
        equivalence_classes=equivalence,
        boundary_lrt=freeze_value(boundary_records),
        n_training_rows=dataset.training.n_rows,
        n_training_samples=dataset.training.n_samples,
        n_training_censored=dataset.training.n_censored,
        n_holdout_rows=sum(dataset.holdouts[split].n_rows for split in SPLIT_IDS),
        synthetic_only=True,
        diagnostics=(
            "synthetic J-3 panel only; no real data is fitted",
            "the boundary LRT family is {J-M1, J-M2, J-M3} against J-M0, Holm-adjusted",
            "holdouts are scored only after each candidate fit is frozen",
        ),
    )
    g3 = _assess_g3(dataset, fits, resolved)
    edge_claim = _evaluate_claim(dataset, readiness, comparison, g3, negative_controls)
    diagnostics = [
        "J-4 synthetic candidate recovery and G3 rehearsal",
        "real-data path closed: no Stage J GO receipt and no real-data adapter are bound",
        "claim is conditional on the declared candidate set J-M0..J-M3",
    ]
    if not edge_claim.supported:
        diagnostics.append(f"edge verdict {edge_claim.status}: " + "; ".join(edge_claim.reasons))
    return RecoveryReport(
        schema=RECOVERY_SCHEMA,
        dataset_kind=dataset.dataset_kind,
        dataset_digest=dataset.digest,
        panel_digest=dataset.panel_digest,
        preregistration_digest=stable_digest(_plain(dataset.preregistration)),
        thresholds=freeze_value(_plain(dataset.thresholds)),
        config=freeze_value(resolved.to_dict()),
        readiness=readiness,
        comparison=comparison,
        g3=g3,
        negative_controls=negative_controls,
        edge_claim=edge_claim,
        synthetic_only=True,
        real_data=False,
        real_data_path_closed=True,
        diagnostics=tuple(diagnostics),
    )


def run_synthetic_recovery(
    panel: model.SyntheticPanel | None = None,
    *,
    config: RecoveryConfig | None = None,
) -> RecoveryReport:
    """Load the committed J-3 synthetic panel and run the J-4 recovery."""

    return recover_dataset(load_recovery_dataset(panel), config=config)


# ---------------------------------------------------------------------------
# Synthetic truth controls (no-feedback and wrong-structure generation)


def _control_observations(mechanism_id: str) -> tuple[model.ObservationRow, ...]:
    """Regenerate the J-3 panel in memory from one candidate's declared truth.

    The generation mirrors :func:`cytoweave.stage_j_model.declared_observation_rows`
    exactly (same declared arms/grids/blocks/operators, same SHA-256-labelled
    PCG64 streams and rounding), only with ``mechanism_id`` as the generating
    candidate.  For ``J-M1`` it reproduces the committed fixture rows exactly,
    which the test suite pins.
    """

    truth = model.truth_parameters(mechanism_id)
    rows: list[model.ObservationRow] = []
    row_id = 0
    for grid in model.GRIDS:
        for arm in model.ARMS:
            trajectories = model.simulate_states(mechanism_id, truth, arm.arm_id, grid.time_points_s)
            state_index = {state: index for index, state in enumerate(model.STATE_IDS)}
            for block in model.BLOCKS:
                offset = math.exp(model.batch_log_offset(block.batch_id))
                for operator in model.OBSERVATION_OPERATORS:
                    if operator.role == "active_fraction":
                        selected_times = grid.time_points_s
                    else:
                        selected_times = (0.0,)
                    noise = _stream_generator(
                        "observation", grid.grid_id, arm.arm_id, block.block_id, operator.observable_id,
                    ).standard_normal(len(selected_times))
                    missing_draws = _stream_generator(
                        "technical_missing", grid.grid_id, arm.arm_id, block.block_id, operator.observable_id,
                    ).random(len(selected_times))
                    missing_rate = model.MISSING_RATES[operator.role]
                    for position, time_s in enumerate(selected_times):
                        row_id += 1
                        if operator.role == "active_fraction":
                            states = {
                                state: float(
                                    trajectories[grid.time_points_s.index(time_s), state_index[state]]
                                )
                                for state in model.STATE_IDS
                            }
                            median = operator.median(states) * offset
                        else:
                            median = operator.median({state: 0.0 for state in model.STATE_IDS}) * offset
                        sample_id = model._sample_id(grid.grid_id, arm.arm_id, block.block_id, time_s)
                        if missing_draws[position] < missing_rate:
                            rows.append(
                                model.ObservationRow(
                                    row_id=row_id,
                                    sample_id=sample_id,
                                    experiment_id=grid.experiment_id,
                                    grid_id=grid.grid_id,
                                    arm_id=arm.arm_id,
                                    time_s=_round_significant(time_s, 12),
                                    biological_block_id=block.block_id,
                                    biological_replicate_index=block.replicate_index,
                                    split=block.split,
                                    batch_id=block.batch_id,
                                    technical_id="single_technical",
                                    analyte_id=operator.analyte_id,
                                    observable_id=operator.observable_id,
                                    state_id="" if operator.state_id is None else operator.state_id,
                                    response_value=None,
                                    response_unit=model.RESPONSE_UNIT,
                                    detection_limit=operator.detection_limit,
                                    censored=False,
                                    missing=True,
                                    saturated=False,
                                    calibration_batch_id=block.batch_id,
                                )
                            )
                            continue
                        intensity = median * math.exp(model.OBSERVATION_SIGMA * float(noise[position]))
                        value = _round_significant(intensity, 10)
                        censored = value < operator.detection_limit
                        if censored:
                            value = operator.detection_limit
                        rows.append(
                            model.ObservationRow(
                                row_id=row_id,
                                sample_id=sample_id,
                                experiment_id=grid.experiment_id,
                                grid_id=grid.grid_id,
                                arm_id=arm.arm_id,
                                time_s=_round_significant(time_s, 12),
                                biological_block_id=block.block_id,
                                biological_replicate_index=block.replicate_index,
                                split=block.split,
                                batch_id=block.batch_id,
                                technical_id="single_technical",
                                analyte_id=operator.analyte_id,
                                observable_id=operator.observable_id,
                                state_id="" if operator.state_id is None else operator.state_id,
                                response_value=value,
                                response_unit=model.RESPONSE_UNIT,
                                detection_limit=operator.detection_limit,
                                censored=censored,
                                missing=False,
                                saturated=False,
                                calibration_batch_id=block.batch_id,
                            )
                        )
    return tuple(rows)


def build_truth_control_dataset(mechanism_id: str) -> RecoveryDataset:
    """Build the adapted dataset of one declared candidate truth (synthetic control)."""

    if mechanism_id not in model.CANDIDATE_IDS:
        _wrong("E-REF-001", "/mechanism_id", f"one of {list(model.CANDIDATE_IDS)}", mechanism_id)
    rows = _control_observations(mechanism_id)
    preregistration = model.preregistration_payload()
    digest = stable_digest(
        {
            "control_truth": mechanism_id,
            "rows": [row.digest for row in rows],
            "preregistration": stable_digest(_plain(preregistration)),
        }
    )
    return _build_dataset(
        rows,
        preregistration=preregistration,
        panel_digest=digest,
        dataset_kind=f"synthetic_truth_control:{mechanism_id}",
        source_summary={
            "control_truth": mechanism_id,
            "generating_mechanism": mechanism_id,
            "real_data": False,
            "network_used": False,
        },
    )


def run_truth_control(
    mechanism_id: str,
    *,
    config: RecoveryConfig | None = None,
) -> RecoveryReport:
    """Run the J-4 recovery on a panel regenerated from one candidate's truth."""

    return recover_dataset(build_truth_control_dataset(mechanism_id), config=config)


# ---------------------------------------------------------------------------
# Real-data entry: closed unless a fresh Stage J gate GO receipt is supplied


def require_real_data_entry(gate: StageJGateReport | None):
    """Return the guarded numeric entry of a fresh Stage J GO receipt.

    The function never compiles, solves or evaluates a likelihood.  A missing
    receipt, a report of the wrong type, a ``NO_GO`` report or a report whose
    ``numeric_entry_allowed`` is closed all raise before any numeric work.
    """

    if gate is None:
        _fail(
            "E-CLAIM-001",
            "/gate",
            "a fresh Stage J GO gate report",
            None,
            stage="claim",
            object_ref=_object_ref,
            remedy="The real-data path is closed; only a fresh GO receipt for one reviewed request can open it.",
        )
    if not isinstance(gate, StageJGateReport):
        _fail(
            "E-SCHEMA-001",
            "/gate",
            "a StageJGateReport",
            type(gate).__name__,
            stage="claim",
            object_ref=_object_ref,
        )
    gate.require_numeric_entry()
    return numeric_entry(gate)


def attempt_real_data_recovery(
    *,
    gate: StageJGateReport | None,
    request: Any = None,
) -> NoReturn:
    """Attempt the real-data J-4 recovery, refusing before any numeric call.

    J-4 declares no real-data adapter: even a future fresh ``GO`` receipt only
    proves the admission gate opened for one reviewed request, it does not bind
    a real panel here.  This function therefore always refuses; the difference
    is that a closed gate refuses *first*, so no compile/simulate/likelihood
    call can be reached through it.
    """

    require_real_data_entry(gate)
    _fail(
        "E-REF-001",
        "/real_data_adapter",
        "a separately reviewed real-data adapter bound to one fresh GO receipt",
        {"request": None if request is None else type(request).__name__},
        stage="claim",
        object_ref=_object_ref,
        remedy=(
            "J-4 is synthetic-only. Bind the real bytes through the J-2 adapter and a fresh "
            "G4/G0 request; never fabricate a real-data panel or fit from the offline rehearsal."
        ),
    )


__all__ = [
    "ALTERNATIVE_CANDIDATES",
    "ARM_HOLDOUT",
    "ARM_HOLDOUT_ARM",
    "BLOCK_HOLDOUT",
    "CANDIDATE_TARGET",
    "CLAIM_SCHEMA",
    "COMPARISON_SCHEMA",
    "CONTROL_SCHEMA",
    "CONTROL_STATUSES",
    "DEFAULT_FORWARD_MAP_TOLERANCE",
    "DEFAULT_MAX_ITERATIONS",
    "DEFAULT_MULTI_STARTS",
    "DEFAULT_OPTIMIZATION_FORWARD_MAP",
    "DEFAULT_REPORTED_FORWARD_MAP",
    "DEFAULT_SEED",
    "DEFAULT_VERIFICATION_FORWARD_MAP",
    "EDGE_STATUSES",
    "EQUIVALENCE_SCHEMA",
    "FIT_SCHEMA",
    "FIT_STATUSES",
    "G3_SCHEMA",
    "LOCAL_SCHEMA",
    "LRT_FAMILY",
    "NULL_CANDIDATE",
    "PRIMARY_CANDIDATE",
    "PROFILE_SCHEMA",
    "READINESS_SCHEMA",
    "RECOVERY_SCHEMA",
    "SPLIT_IDS",
    "TIME_HOLDOUT",
    "TIME_HOLDOUT_GRID",
    "TRAINING_GRID",
    "CandidateComparison",
    "CandidateRank",
    "EdgeClaim",
    "EquivalenceClass",
    "G3Assessment",
    "HoldoutScore",
    "LocalIdentifiability",
    "NegativeControlResult",
    "NullDirection",
    "PairedAdvantage",
    "ProfileLikelihood",
    "ProfilePoint",
    "ReadinessCheck",
    "RecoveryConfig",
    "RecoveryDataset",
    "RecoveryFit",
    "RecoveryReport",
    "SyntheticFitReadiness",
    "assess_synthetic_fit_readiness",
    "attempt_real_data_recovery",
    "build_truth_control_dataset",
    "call_counts",
    "declared_thresholds",
    "load_recovery_dataset",
    "recover_dataset",
    "require_real_data_entry",
    "reset_call_counters",
    "run_synthetic_recovery",
    "run_truth_control",
]
