"""Weak, finite-time consistency checks across CME/SSA, CLE and ODE scales.

The exact discrete model is interpreted in molecule counts.  For every volume
``Omega`` its mass-action constants are transformed by
``c_new = c_old * Omega**(1-reaction_order)`` and its initial count is
``X0 = Omega*x0``.  Continuous problems use concentration ``x=X/Omega`` and an
explicit volume record, so the existing backends evaluate drift
``S*a(Omega*x)/Omega`` and CLE noise ``G(Omega*x)/Omega``.  ``Omega`` here is a
numeric scale parameter: this module never declares a physical volume unit, so
its numeric comparison is not a claim about litres.

This module compares terminal weak statistics from independently sampled SSA
and CLE ensembles with the ODE solution.  It is not a pathwise coupling, a
path-equivalence test, or a proof of uniqueness.  Incomplete ensembles are
never reduced to their successful members for a passing claim.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
import math
import numbers
from typing import Any

import numpy as np

from ._numeric import readonly_array
from .backends import (
    EnsembleResult,
    IncompleteResult,
    SimulationResult,
    compile as compile_problem,
    simulate,
)
from .errors import (
    ContractError,
    Diagnostic,
    DiagnosticStage,
    FrozenMap,
    Severity,
    TestStatus,
    contract_error,
    contract_fail,
    freeze_value,
)
from .reaction import drift_jacobian as reaction_drift_jacobian
from .reaction import reaction_drift
from .rates import scale_rate_law
from .specs import (
    normalized_parameter_bindings,
    ApproximationRecord,
    ModelSpec,
    ProblemSpec,
    ReactionSpec,
    StateInitial,
    stable_digest,
    validate_problem,
)


_REQUIRED_SPEC_KEYS = (
    "problem",
    "initial_concentration",
    "ensemble_size",
    "seed",
    "cle_dt",
    "mean_closed",
    "slope_atol",
    "mean_z",
)
_SCOPE = (
    "Finite-time weak-statistical comparison of independently sampled CME/SSA "
    "and CLE ensembles against ODE; not path equivalence or a uniqueness proof."
)
_LIMITATIONS = (
    "SSA samples the scaled count CME; reported SSA moments are concentration moments X/Omega.",
    "CLE uses fixed-step Euler-Maruyama and stops at the first declared domain exit.",
    "Mean agreement is certified only for numerically verified affine reaction drift.",
    "No pathwise coupling, strong-error estimate, path equivalence, or uniqueness claim is made.",
    "Omega is a numeric scale parameter, not a physical volume: without an explicitly "
    "declared volume unit no comparison is a per-litre claim.",
)


_fail = partial(contract_fail, stage=DiagnosticStage.SCHEMA)


def _diagnostic(
    code: str,
    path: str,
    expected: Any,
    actual: Any,
    *,
    stage: DiagnosticStage | str = DiagnosticStage.CLAIM,
    remedy: str = "",
) -> Diagnostic:
    return Diagnostic(
        code=code,
        severity=Severity.ERROR,
        stage=stage,
        path=path,
        object_ref=None,
        expected=expected,
        actual=actual,
        blocking_scope=stage,
        claim_ids=("cross_scale_weak_consistency",),
        remedy=remedy,
    )


@dataclass(frozen=True)
class CrossScalePoint:
    """Terminal statistics at one ``Omega`` in the fixed model state order.

    ODE is a deterministic reference, hence its sampling variance and standard
    error are zero and its sample size is one.  Failed stochastic ensembles have
    NaN statistics and a zero retained sample size; no successful-member subset
    is substituted for the preregistered ensemble.
    """

    omega: float
    ode_mean: np.ndarray
    ssa_mean: np.ndarray
    cle_mean: np.ndarray
    ode_variance: np.ndarray
    ssa_variance: np.ndarray
    cle_variance: np.ndarray
    ode_mean_standard_error: np.ndarray
    ssa_mean_standard_error: np.ndarray
    cle_mean_standard_error: np.ndarray
    ode_sample_size: int
    ssa_sample_size: int
    cle_sample_size: int
    status: TestStatus | str
    diagnostics: tuple[Diagnostic, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "omega", float(self.omega))
        for name in (
            "ode_mean", "ssa_mean", "cle_mean",
            "ode_variance", "ssa_variance", "cle_variance",
            "ode_mean_standard_error", "ssa_mean_standard_error",
            "cle_mean_standard_error",
        ):
            object.__setattr__(self, name, readonly_array(getattr(self, name)))
        object.__setattr__(self, "status", TestStatus(self.status))
        object.__setattr__(self, "diagnostics", tuple(self.diagnostics))

    @property
    def ssa_mean_se(self) -> np.ndarray:
        return self.ssa_mean_standard_error

    @property
    def cle_mean_se(self) -> np.ndarray:
        return self.cle_mean_standard_error


@dataclass(frozen=True)
class ConsistencyReport:
    """Immutable cross-scale evidence, preregistered tolerances and decisions.

    Slopes are ordinary least-squares fits with an intercept of
    ``log(empirical variance)`` against ``log(Omega)`` at the terminal time.
    A slope check passes when ``abs(slope+1) <= slope_atol + slope_z*slope_se``.
    A mean check passes at every Omega and state when
    ``abs(mean-ode) <= ode_atol + ode_rtol*abs(ode) + mean_z*mean_se``.
    Fewer than three positive-variance scales cannot supply a slope standard
    error and are therefore not testable for the slope claim.
    """

    model_digest: str
    problem_digest: str
    test_spec_digest: str
    state_axis: tuple[str, ...]
    terminal_time: float
    omega_grid: np.ndarray
    points: tuple[CrossScalePoint, ...]
    ssa_variance_slope: np.ndarray
    ssa_slope_standard_error: np.ndarray
    cle_variance_slope: np.ndarray
    cle_slope_standard_error: np.ndarray
    ssa_slope_status: tuple[TestStatus | str, ...]
    cle_slope_status: tuple[TestStatus | str, ...]
    ssa_mean_status: tuple[TestStatus | str, ...]
    cle_mean_status: tuple[TestStatus | str, ...]
    mean_closed_status: TestStatus | str
    mean_closed_evidence: Mapping[str, Any]
    tolerances: Mapping[str, Any]
    seed_metadata: Mapping[str, Any]
    scaled_problem_digests: tuple[str, ...]
    diagnostics: tuple[Diagnostic, ...] = ()
    scope: str = _SCOPE
    limitations: tuple[str, ...] = _LIMITATIONS
    # ``None`` records that Omega is only a numeric scale parameter: no physical
    # volume unit (e.g. litre) is declared, so the numeric comparison must not be
    # read as a per-litre quantity.  The field is additive with a default for
    # backward-compatible construction.
    volume_unit: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "state_axis", tuple(self.state_axis))
        object.__setattr__(self, "terminal_time", float(self.terminal_time))
        object.__setattr__(self, "omega_grid", readonly_array(self.omega_grid))
        object.__setattr__(self, "points", tuple(self.points))
        for name in (
            "ssa_variance_slope", "ssa_slope_standard_error",
            "cle_variance_slope", "cle_slope_standard_error",
        ):
            object.__setattr__(self, name, readonly_array(getattr(self, name)))
        for name in (
            "ssa_slope_status", "cle_slope_status",
            "ssa_mean_status", "cle_mean_status",
        ):
            object.__setattr__(
                self, name, tuple(TestStatus(item) for item in getattr(self, name)),
            )
        object.__setattr__(self, "mean_closed_status", TestStatus(self.mean_closed_status))
        object.__setattr__(self, "mean_closed_evidence", FrozenMap(self.mean_closed_evidence))
        object.__setattr__(self, "tolerances", FrozenMap(self.tolerances))
        object.__setattr__(self, "seed_metadata", freeze_value(self.seed_metadata))
        object.__setattr__(self, "scaled_problem_digests", tuple(self.scaled_problem_digests))
        object.__setattr__(self, "diagnostics", tuple(self.diagnostics))
        object.__setattr__(self, "limitations", tuple(self.limitations))
        if self.volume_unit is not None:
            if not isinstance(self.volume_unit, str) or not self.volume_unit.strip():
                _fail(
                    "E-SCHEMA-001", "/volume_unit",
                    "None or a non-empty declared physical volume unit", self.volume_unit,
                )
            object.__setattr__(self, "volume_unit", self.volume_unit.strip())

    @property
    def status(self) -> TestStatus:
        statuses = [self.mean_closed_status]
        statuses.extend(point.status for point in self.points)
        for group in (
            self.ssa_slope_status, self.cle_slope_status,
            self.ssa_mean_status, self.cle_mean_status,
        ):
            statuses.extend(group)
        if TestStatus.FAIL in statuses:
            return TestStatus.FAIL
        if TestStatus.NUMERICALLY_UNRESOLVED in statuses:
            return TestStatus.NUMERICALLY_UNRESOLVED
        if TestStatus.NOT_TESTABLE in statuses or not self.points:
            return TestStatus.NOT_TESTABLE
        return TestStatus.PASS

    @property
    def ok(self) -> bool:
        return self.status is TestStatus.PASS

    @property
    def ssa_slope(self) -> np.ndarray:
        return self.ssa_variance_slope

    @property
    def cle_slope(self) -> np.ndarray:
        return self.cle_variance_slope


def _finite_real(value: Any, path: str) -> float:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        _fail("E-NUM-001", path, "a finite real scalar", repr(value))
    try:
        result = float(value)
    except (OverflowError, ValueError):
        _fail("E-NUM-001", path, "a finite real scalar representable as float", repr(value))
    if not math.isfinite(result):
        _fail("E-NUM-001", path, "a finite real scalar", repr(value))
    return result


def _positive(value: Any, path: str) -> float:
    result = _finite_real(value, path)
    if result <= 0:
        _fail("E-NUM-001", path, "a finite positive number", value)
    return result


def _omega_values(omega_grid: Any) -> tuple[float, ...]:
    if isinstance(omega_grid, (str, bytes, bytearray, Mapping)):
        _fail("E-SCHEMA-001", "/omega_grid", "an iterable of finite positive scales", type(omega_grid).__name__)
    try:
        supplied = tuple(omega_grid)
    except TypeError as exc:
        raise contract_error(
            "E-SCHEMA-001", "/omega_grid", "an iterable of finite positive scales",
            repr(omega_grid), blocking_scope="schema",
        ) from exc
    if not supplied:
        _fail("E-NUM-001", "/omega_grid", "at least one scale", supplied)
    values = tuple(_positive(item, f"/omega_grid/{index}") for index, item in enumerate(supplied))
    if len(set(values)) != len(values):
        _fail("E-NUM-001", "/omega_grid", "distinct Omega values", values)
    return values


def _bound_theta(problem: ProblemSpec) -> dict[str, Any]:
    return normalized_parameter_bindings(problem)


def _validate_test_spec(
    reaction_model: ModelSpec,
    test_spec: Any,
) -> tuple[ProblemSpec, dict[str, float], dict[str, float]]:
    if not isinstance(reaction_model, ModelSpec):
        _fail("E-SCHEMA-001", "/reaction_model", "a ModelSpec", type(reaction_model).__name__)
    if not isinstance(test_spec, Mapping):
        _fail("E-SCHEMA-001", "/test_spec", "a Mapping", type(test_spec).__name__)
    missing = sorted(set(_REQUIRED_SPEC_KEYS) - set(test_spec))
    if missing:
        _fail(
            "E-SCHEMA-001", "/test_spec", f"required keys {list(_REQUIRED_SPEC_KEYS)}",
            {"missing": missing}, remedy="Supply every preregistered field explicitly.",
        )
    problem = test_spec["problem"]
    if not isinstance(problem, ProblemSpec):
        _fail("E-SCHEMA-001", "/test_spec/problem", "a ProblemSpec", type(problem).__name__)
    if problem.model is not reaction_model and problem.model.model_digest != reaction_model.model_digest:
        _fail(
            "E-REF-001", "/test_spec/problem/model",
            "the reaction_model itself or a ModelSpec with the same digest",
            {"expected": reaction_model.model_digest, "actual": problem.model.model_digest},
        )
    validation = validate_problem(problem)
    if not validation.ok:
        raise ContractError(validation)
    if problem.scheduled_events:
        _fail(
            "E-CAP-001", "/test_spec/problem/scheduled_events",
            "no scheduled events in this homogeneous cross-scale slice", len(problem.scheduled_events),
            stage=DiagnosticStage.PROBLEM,
        )
    if problem.approximations:
        _fail(
            "E-APPROX-001", "/test_spec/problem/approximations",
            "no base approximation; this function creates one explicit volume record per scale",
            len(problem.approximations), stage=DiagnosticStage.PROBLEM,
        )
    if not math.isclose(float(problem.output_grid[-1]), float(problem.time_span[1]), rel_tol=0.0, abs_tol=1e-12):
        _fail(
            "E-TIME-002", "/test_spec/problem/output_grid",
            "the final output time equal to time_span[1]", problem.output_grid[-1],
            stage=DiagnosticStage.PROBLEM,
        )

    initial = test_spec["initial_concentration"]
    if not isinstance(initial, Mapping):
        _fail("E-SCHEMA-001", "/test_spec/initial_concentration", "a state-ID mapping", type(initial).__name__)
    state_axis = tuple(reaction_model.state_order)
    unknown = sorted(set(initial) - set(state_axis))
    missing_states = sorted(set(state_axis) - set(initial))
    if unknown or missing_states:
        _fail(
            "E-REF-001", "/test_spec/initial_concentration",
            "exactly one concentration for every model state",
            {"unknown": unknown, "missing": missing_states},
        )
    concentration = {
        name: _finite_real(initial[name], f"/test_spec/initial_concentration/{name}")
        for name in state_axis
    }
    for name, value in concentration.items():
        if value < 0:
            _fail("E-STATE-001", f"/test_spec/initial_concentration/{name}", "a non-negative concentration", value)

    ensemble_size = test_spec["ensemble_size"]
    if isinstance(ensemble_size, np.generic):
        ensemble_size = ensemble_size.item()
    if isinstance(ensemble_size, bool) or not isinstance(ensemble_size, numbers.Integral) or ensemble_size <= 0:
        _fail("E-NUM-001", "/test_spec/ensemble_size", "a positive integer", ensemble_size)
    seed = test_spec["seed"]
    if isinstance(seed, np.generic):
        seed = seed.item()
    if isinstance(seed, bool) or not isinstance(seed, numbers.Integral):
        _fail("E-NUM-001", "/test_spec/seed", "an integer SeedSequence entropy", seed)
    if seed < 0:
        _fail("E-NUM-001", "/test_spec/seed", "a non-negative integer SeedSequence entropy", seed)
    if test_spec["mean_closed"] is not True:
        _fail(
            "E-CLAIM-001", "/test_spec/mean_closed", "the explicit boolean certificate True",
            test_spec["mean_closed"], stage=DiagnosticStage.CLAIM,
            remedy="The drift is independently checked; a bare certificate is not sufficient.",
        )

    dt = _positive(test_spec["cle_dt"], "/test_spec/cle_dt")
    t0, t1 = (float(item) for item in problem.time_span)

    def aligned(time: float) -> bool:
        quotient = (time - t0) / dt
        return math.isclose(quotient, round(quotient), rel_tol=1e-10, abs_tol=1e-10)

    if not aligned(t1) or any(not aligned(float(item)) for item in problem.output_grid):
        _fail(
            "E-TIME-002", "/test_spec/cle_dt",
            "span and every output time on t0 + integer*cle_dt", dt,
            stage=DiagnosticStage.PROBLEM,
        )

    settings = {
        "ensemble_size": int(ensemble_size),
        "seed": int(seed),
        "cle_dt": dt,
        "slope_atol": _positive(test_spec["slope_atol"], "/test_spec/slope_atol"),
        "mean_z": _positive(test_spec["mean_z"], "/test_spec/mean_z"),
        "slope_z": _positive(test_spec.get("slope_z", 2.0), "/test_spec/slope_z"),
        "ode_rtol": _positive(test_spec.get("ode_rtol", 1e-7), "/test_spec/ode_rtol"),
        "ode_atol": _positive(test_spec.get("ode_atol", 1e-9), "/test_spec/ode_atol"),
        "closure_atol": _positive(test_spec.get("closure_atol", 1e-10), "/test_spec/closure_atol"),
        "closure_rtol": _positive(test_spec.get("closure_rtol", 1e-10), "/test_spec/closure_rtol"),
    }
    return problem, concentration, settings


def _mass_action_output(channel: ReactionSpec) -> Any | None:
    output = getattr(channel.rate_dag, "output_node", None)
    if output is None or output.op != "mass_action":
        return None
    return output


def _verify_mean_closure(
    model: ModelSpec,
    problem: ProblemSpec,
    concentration: Mapping[str, float],
    settings: Mapping[str, Any],
) -> tuple[TestStatus, Mapping[str, Any], tuple[Diagnostic, ...]]:
    """Check constant drift Jacobian and affine drift at several legal states."""

    for index, channel in enumerate(model.channels):
        if not isinstance(channel, ReactionSpec) or _mass_action_output(channel) is None:
            diagnostic = _diagnostic(
                "E-CAP-001", f"/reaction_model/channels/{index}/rate_dag",
                "a single mass-action output supported by scale_rate_law",
                type(channel).__name__ if not isinstance(channel, ReactionSpec) else channel.rate_dag.output_node.op,
                remedy="Hill/regulated or arbitrary DAG scaling is outside this slice; no PASS is issued.",
            )
            return TestStatus.NOT_TESTABLE, {"method": "affine_drift_probes", "supported": False}, (diagnostic,)

    x0 = np.asarray([concentration[name] for name in model.state_order], dtype=float)
    probes = (
        np.zeros_like(x0),
        x0,
        x0 + 1.0,
        2.0 * x0 + np.arange(1, len(x0) + 1, dtype=float),
    )
    theta = _bound_theta(problem)
    t0 = float(problem.time_span[0])
    try:
        jacobians = tuple(
            np.asarray(reaction_drift_jacobian(
                model, point, theta, t0,
                context=problem.context, u=problem.inputs, continuous=True,
            ), dtype=float)
            for point in probes
        )
        drifts = tuple(
            np.asarray(reaction_drift(
                model, point, theta, t0,
                context=problem.context, u=problem.inputs, continuous=True,
            ), dtype=float)
            for point in probes
        )
    except ContractError as exc:
        diagnostic = _diagnostic(
            "E-CAP-001", "/reaction_model/drift_jacobian",
            "finite analytic continuous drift and Jacobian at non-negative probes",
            tuple(item.code for item in exc.report.errors),
            remedy="Without this evidence linear mean closure is not testable.",
        )
        return TestStatus.NOT_TESTABLE, {"method": "affine_drift_probes", "supported": False}, (diagnostic,)

    reference = jacobians[0]
    jacobian_deviation = max(
        (float(np.max(np.abs(item - reference))) for item in jacobians[1:]),
        default=0.0,
    )
    affine_deviation = max(
        float(np.max(np.abs(value - drifts[0] - reference @ point)))
        for point, value in zip(probes, drifts)
    )
    jacobian_limit = settings["closure_atol"] + settings["closure_rtol"] * float(np.max(np.abs(reference)))
    drift_limit = settings["closure_atol"] + settings["closure_rtol"] * max(
        1.0, max(float(np.max(np.abs(value))) for value in drifts),
    )
    evidence = {
        "method": "constant_drift_jacobian_and_affine_drift_at_multiple_nonnegative_states",
        "probe_states": tuple(tuple(float(item) for item in point) for point in probes),
        "max_jacobian_deviation": jacobian_deviation,
        "max_affine_drift_residual": affine_deviation,
        "jacobian_tolerance": jacobian_limit,
        "affine_drift_tolerance": drift_limit,
        "supported": jacobian_deviation <= jacobian_limit and affine_deviation <= drift_limit,
    }
    if not evidence["supported"]:
        diagnostic = _diagnostic(
            "E-CLAIM-001", "/test_spec/mean_closed",
            "constant drift Jacobian and affine reaction drift at all probes",
            {"jacobian_deviation": jacobian_deviation, "affine_residual": affine_deviation},
            remedy="A user certificate alone does not establish mean closure for nonlinear drift.",
        )
        return TestStatus.NOT_TESTABLE, evidence, (diagnostic,)
    return TestStatus.PASS, evidence, ()


def _scaled_problem(
    base: ProblemSpec,
    concentration: Mapping[str, float],
    omega: float,
    settings: Mapping[str, Any],
) -> tuple[ProblemSpec, ProblemSpec]:
    """Return exact count and concentration problems with identical state axes."""

    scaled_channels: list[ReactionSpec] = []
    factors: dict[str, float] = {}
    for channel in base.model.channels:
        assert isinstance(channel, ReactionSpec)
        output = _mass_action_output(channel)
        assert output is not None
        order = sum(int(item) for item in output.params["reactants"].values())
        factor = float(omega ** (1 - order))
        if not math.isfinite(factor) or factor <= 0:
            _fail("E-NUM-001", "/omega_grid", "finite positive mass-action scaling factors", factor)
        old_name = output.params["rate_constant"]
        if old_name in factors and factors[old_name] != factor:
            _fail(
                "E-REF-001", "/reaction_model/channels",
                "a shared parameter used only at one reaction order with identity name mapping",
                {"parameter": old_name, "factors": (factors[old_name], factor)},
                remedy="Distinct parameter names are required when orders differ.",
            )
        factors[old_name] = factor
        scaled_dag = scale_rate_law(channel.rate_dag, omega, {old_name: old_name})
        scaled_channels.append(channel.updated(rate_dag=scaled_dag))

    scaled_bindings: dict[str, Any] = {}
    for name, binding in base.parameter_bindings.items():
        if name not in factors:
            scaled_bindings[name] = binding
            continue
        if isinstance(binding, Mapping) and "value" in binding:
            updated = dict(binding)
            updated["value"] = updated["value"] * factors[name]
            scaled_bindings[name] = updated
        else:
            scaled_bindings[name] = binding * factors[name]
    scaled_model = base.model.updated(channels=tuple(scaled_channels))
    counts: dict[str, int] = {}
    for name, value in concentration.items():
        raw_count = omega * value
        count = round(raw_count)
        if not math.isclose(raw_count, count, rel_tol=1e-12, abs_tol=1e-12):
            _fail(
                "E-STATE-001", f"/test_spec/initial_concentration/{name}",
                "Omega*concentration equal to an integer molecule count at every grid point",
                {"omega": omega, "scaled_count": raw_count},
            )
        if count > np.iinfo(np.int64).max:
            _fail("E-NUM-001", "/omega_grid", "initial counts representable as int64", raw_count)
        counts[name] = int(count)

    exact = base.updated(
        model=scaled_model,
        parameter_bindings=scaled_bindings,
        initial=StateInitial(counts),
        approximations=(),
    )
    record = ApproximationRecord(
        id="cross_scale_count_to_concentration",
        source_model=base.model.model_digest,
        source_level="CME",
        target_level="ODE/CLE",
        assumptions=("large_count", "continuous_power_law_extension", "fixed_time_weak_comparison"),
        dropped_terms=("higher_order_jump_moments_for_CLE",),
        validity_domain={"nonnegative_state": True, "terminal_time": float(base.time_span[1])},
        tolerance={"ode_rtol": settings["ode_rtol"], "ode_atol": settings["ode_atol"], "cle_dt": settings["cle_dt"]},
        scaling={"state": "x=X/Omega", "drift": "S*a(Omega*x)/Omega", "noise": "G(Omega*x)/Omega"},
        rate_parameter_map={name: {"target": name, "factor": factor} for name, factor in factors.items()},
        volume=omega,
    )
    continuous = base.updated(
        model=scaled_model,
        parameter_bindings=scaled_bindings,
        initial=StateInitial(dict(concentration)),
        approximations=(record,),
    )
    return exact, continuous


def _empty_statistics(size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.full(size, np.nan, dtype=float)
    return values.copy(), values.copy(), values.copy()


def _ensemble_statistics(result: EnsembleResult, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    terminal = np.asarray(result.states[:, -1, :], dtype=float)
    mean = np.mean(terminal, axis=0)
    if result.states.shape[0] < 2:
        nan = np.full(size, np.nan, dtype=float)
        return mean, nan, nan.copy()
    variance = np.var(terminal, axis=0, ddof=1)
    standard_error = np.sqrt(variance / result.states.shape[0])
    return mean, variance, standard_error


def _log_variance_regression(omega_grid: Any, variances: Any) -> tuple[float, float]:
    """Return OLS slope and its standard error for log(variance) vs log(Omega).

    Invalid/non-positive variances and fewer than two points yield NaNs.  Two
    points determine a slope but have zero residual degrees of freedom, so their
    standard error is deliberately NaN rather than a fictitious zero.
    """

    omega = np.asarray(omega_grid, dtype=float)
    variance = np.asarray(variances, dtype=float)
    if omega.ndim != 1 or variance.shape != omega.shape or omega.size < 2:
        return math.nan, math.nan
    if not np.all(np.isfinite(omega)) or np.any(omega <= 0):
        return math.nan, math.nan
    if not np.all(np.isfinite(variance)) or np.any(variance <= 0):
        return math.nan, math.nan
    x = np.log(omega)
    y = np.log(variance)
    centered = x - np.mean(x)
    sxx = float(np.dot(centered, centered))
    if sxx <= 0:
        return math.nan, math.nan
    slope = float(np.dot(centered, y - np.mean(y)) / sxx)
    if omega.size < 3:
        return slope, math.nan
    intercept = float(np.mean(y) - slope * np.mean(x))
    residual = y - (intercept + slope * x)
    sse = max(0.0, float(np.dot(residual, residual)))
    standard_error = math.sqrt(sse / (omega.size - 2) / sxx)
    return slope, standard_error


def _runtime_diagnostic(backend: str, omega: float, failure: Any) -> Diagnostic:
    if isinstance(failure, IncompleteResult):
        actual = {"reason": failure.reason, "codes": tuple(item.code for item in failure.diagnostics)}
    elif isinstance(failure, ContractError):
        actual = {
            "reason": "ensemble aborted on an IncompleteResult; no partial ensemble was retained",
            "codes": tuple(item.code for item in failure.report.errors),
        }
    else:
        actual = {"reason": str(failure)}
    return _diagnostic(
        "E-NUM-001", f"/points/{backend}/{omega}",
        "a complete ODE trajectory or every preregistered ensemble member",
        actual, stage=DiagnosticStage.RUN,
        remedy="The affected backend is NUMERICALLY_UNRESOLVED; successful members are not cherry-picked.",
    )


def _mean_statuses(
    points: Sequence[CrossScalePoint],
    backend: str,
    state_count: int,
    settings: Mapping[str, Any],
    ode_failed: bool,
) -> tuple[TestStatus, ...]:
    if ode_failed or any(getattr(point, f"{backend}_sample_size") == 0 for point in points):
        return (TestStatus.NUMERICALLY_UNRESOLVED,) * state_count
    if settings["ensemble_size"] < 2:
        return (TestStatus.NOT_TESTABLE,) * state_count
    statuses: list[TestStatus] = []
    for state in range(state_count):
        state_status = TestStatus.PASS
        for point in points:
            mean = getattr(point, f"{backend}_mean")[state]
            standard_error = getattr(point, f"{backend}_mean_standard_error")[state]
            ode = point.ode_mean[state]
            tolerance = (
                settings["ode_atol"] + settings["ode_rtol"] * abs(ode)
                + settings["mean_z"] * standard_error
            )
            if not np.all(np.isfinite([mean, standard_error, ode, tolerance])):
                state_status = TestStatus.NUMERICALLY_UNRESOLVED
                break
            if abs(mean - ode) > tolerance:
                state_status = TestStatus.FAIL
                break
        statuses.append(state_status)
    return tuple(statuses)


def _slope_statuses(
    slopes: np.ndarray,
    standard_errors: np.ndarray,
    settings: Mapping[str, Any],
    backend_failed: bool,
) -> tuple[TestStatus, ...]:
    if backend_failed:
        return (TestStatus.NUMERICALLY_UNRESOLVED,) * len(slopes)
    statuses: list[TestStatus] = []
    for slope, standard_error in zip(slopes, standard_errors):
        if not math.isfinite(float(slope)) or not math.isfinite(float(standard_error)):
            statuses.append(TestStatus.NOT_TESTABLE)
            continue
        tolerance = settings["slope_atol"] + settings["slope_z"] * standard_error
        statuses.append(
            TestStatus.PASS if abs(float(slope) + 1.0) <= tolerance else TestStatus.FAIL,
        )
    return tuple(statuses)


def cross_scale_check(
    reaction_model: ModelSpec,
    omega_grid: Any,
    test_spec: Mapping[str, Any],
) -> ConsistencyReport:
    """Run preregistered terminal weak-statistical checks over ``Omega``.

    Required ``test_spec`` keys are ``problem``, ``initial_concentration``,
    ``ensemble_size``, ``seed``, ``cle_dt``, ``mean_closed``, ``slope_atol`` and
    ``mean_z``.  Optional numerical keys are ``slope_z`` (default 2), ``ode_rtol``
    (default 1e-7), ``ode_atol`` (default 1e-9), ``closure_rtol`` and
    ``closure_atol`` (both default 1e-10).  Unknown extra keys are retained only
    as caller-side diagnostics and do not alter the preregistered decisions.

    SSA and CLE receive separate, recorded children of one NumPy SeedSequence
    per Omega.  Any incomplete CLE ensemble makes every CLE inferential check
    NUMERICALLY_UNRESOLVED.  Unsupported scaling or unverified mean closure
    returns NOT_TESTABLE without issuing a statistical PASS.
    """

    omegas = _omega_values(omega_grid)
    problem, concentration, settings = _validate_test_spec(reaction_model, test_spec)
    state_axis = tuple(reaction_model.state_order)
    state_count = len(state_axis)
    closure_status, closure_evidence, closure_diagnostics = _verify_mean_closure(
        reaction_model, problem, concentration, settings,
    )
    spec_digest = stable_digest({
        "kind": "cross_scale_check/v1",
        "base_problem_digest": problem.problem_digest,
        "omega_grid": omegas,
        "initial_concentration": concentration,
        **settings,
        "mean_closed_certificate": True,
    })
    tolerances = dict(settings)
    tolerances.update({
        "slope_target": -1.0,
        "slope_rule": "abs(slope+1) <= slope_atol + slope_z*slope_standard_error",
        "mean_rule": "abs(mean-ode) <= ode_atol + ode_rtol*abs(ode) + mean_z*mean_standard_error",
    })
    root = np.random.SeedSequence(settings["seed"])
    children = root.spawn(2 * len(omegas))
    seed_metadata: dict[str, Any] = {
        "algorithm": "PCG64",
        "seed_sequence": "numpy.SeedSequence",
        "entropy": settings["seed"],
        "root_spawn_key": tuple(root.spawn_key),
        "streams": (),
    }

    def finish(
        points: Sequence[CrossScalePoint],
        ssa_slope: Any,
        ssa_se: Any,
        cle_slope: Any,
        cle_se: Any,
        ssa_slope_status: Sequence[TestStatus],
        cle_slope_status: Sequence[TestStatus],
        ssa_mean_status: Sequence[TestStatus],
        cle_mean_status: Sequence[TestStatus],
        scaled_digests: Sequence[str],
        diagnostics: Sequence[Diagnostic],
    ) -> ConsistencyReport:
        return ConsistencyReport(
            model_digest=reaction_model.model_digest,
            problem_digest=problem.problem_digest,
            test_spec_digest=spec_digest,
            state_axis=state_axis,
            terminal_time=float(problem.time_span[1]),
            omega_grid=omegas,
            points=tuple(points),
            ssa_variance_slope=ssa_slope,
            ssa_slope_standard_error=ssa_se,
            cle_variance_slope=cle_slope,
            cle_slope_standard_error=cle_se,
            ssa_slope_status=tuple(ssa_slope_status),
            cle_slope_status=tuple(cle_slope_status),
            ssa_mean_status=tuple(ssa_mean_status),
            cle_mean_status=tuple(cle_mean_status),
            mean_closed_status=closure_status,
            mean_closed_evidence=closure_evidence,
            tolerances=tolerances,
            seed_metadata=seed_metadata,
            scaled_problem_digests=tuple(scaled_digests),
            diagnostics=tuple(diagnostics),
        )

    if closure_status is not TestStatus.PASS:
        not_testable = (TestStatus.NOT_TESTABLE,) * state_count
        nan = np.full(state_count, np.nan)
        return finish(
            (), nan, nan, nan, nan,
            not_testable, not_testable, not_testable, not_testable,
            (), closure_diagnostics,
        )

    points: list[CrossScalePoint] = []
    diagnostics = list(closure_diagnostics)
    scaled_digests: list[str] = []
    stream_records: list[Mapping[str, Any]] = []
    for index, omega in enumerate(omegas):
        exact, continuous = _scaled_problem(problem, concentration, omega, settings)
        scaled_digests.append(continuous.problem_digest)
        ode_compiled = compile_problem(
            continuous, "ODE", {"rtol": settings["ode_rtol"], "atol": settings["ode_atol"]},
        )
        ssa_compiled = compile_problem(exact, "SSA")
        cle_compiled = compile_problem(continuous, "CLE", {"dt": settings["cle_dt"]})
        ssa_child = children[2 * index]
        cle_child = children[2 * index + 1]
        stream_record: dict[str, Any] = {
            "omega": omega,
            "ssa": {"spawn_key": tuple(ssa_child.spawn_key)},
            "cle": {"spawn_key": tuple(cle_child.spawn_key)},
        }

        point_diagnostics: list[Diagnostic] = []
        ode_result = simulate(ode_compiled, rng=np.random.SeedSequence(0))
        ode_failed = isinstance(ode_result, IncompleteResult)
        if ode_failed:
            failure = _runtime_diagnostic("ODE", omega, ode_result)
            point_diagnostics.append(failure)
            diagnostics.append(failure)
            ode_mean, _, _ = _empty_statistics(state_count)
        else:
            assert isinstance(ode_result, SimulationResult)
            ode_mean = np.asarray(ode_result.states[-1], dtype=float)

        backend_results: dict[str, EnsembleResult | None] = {"ssa": None, "cle": None}
        for backend, compiled, child in (
            ("ssa", ssa_compiled, ssa_child),
            ("cle", cle_compiled, cle_child),
        ):
            try:
                result = simulate(compiled, rng=child, ensemble_size=settings["ensemble_size"])
                assert isinstance(result, EnsembleResult)
                backend_results[backend] = result
                stream_record[backend]["rng_metadata"] = result.rng_metadata
            except ContractError as exc:
                failure = _runtime_diagnostic(backend.upper(), omega, exc)
                point_diagnostics.append(failure)
                diagnostics.append(failure)
        stream_records.append(stream_record)

        statistics: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for backend in ("ssa", "cle"):
            result = backend_results[backend]
            if result is None:
                statistics[backend] = _empty_statistics(state_count)
            else:
                statistics[backend] = _ensemble_statistics(result, state_count)
                # SSA states are counts; all reported moments use X/Omega.
                if backend == "ssa":
                    mean, variance, standard_error = statistics[backend]
                    statistics[backend] = mean / omega, variance / omega**2, standard_error / omega

        failed = ode_failed or backend_results["ssa"] is None or backend_results["cle"] is None
        point_status = (
            TestStatus.NUMERICALLY_UNRESOLVED if failed
            else TestStatus.NOT_TESTABLE if settings["ensemble_size"] < 2
            else TestStatus.PASS
        )
        points.append(CrossScalePoint(
            omega=omega,
            ode_mean=ode_mean,
            ssa_mean=statistics["ssa"][0],
            cle_mean=statistics["cle"][0],
            ode_variance=np.zeros(state_count),
            ssa_variance=statistics["ssa"][1],
            cle_variance=statistics["cle"][1],
            ode_mean_standard_error=np.zeros(state_count),
            ssa_mean_standard_error=statistics["ssa"][2],
            cle_mean_standard_error=statistics["cle"][2],
            ode_sample_size=0 if ode_failed else 1,
            ssa_sample_size=0 if backend_results["ssa"] is None else settings["ensemble_size"],
            cle_sample_size=0 if backend_results["cle"] is None else settings["ensemble_size"],
            status=point_status,
            diagnostics=tuple(point_diagnostics),
        ))

    seed_metadata["streams"] = tuple(stream_records)
    ssa_variances = np.asarray([point.ssa_variance for point in points])
    cle_variances = np.asarray([point.cle_variance for point in points])
    ssa_regressions = tuple(_log_variance_regression(omegas, ssa_variances[:, state]) for state in range(state_count))
    cle_regressions = tuple(_log_variance_regression(omegas, cle_variances[:, state]) for state in range(state_count))
    ssa_slopes = np.asarray([item[0] for item in ssa_regressions])
    ssa_standard_errors = np.asarray([item[1] for item in ssa_regressions])
    cle_slopes = np.asarray([item[0] for item in cle_regressions])
    cle_standard_errors = np.asarray([item[1] for item in cle_regressions])
    ode_failed_any = any(point.ode_sample_size == 0 for point in points)
    ssa_failed_any = any(point.ssa_sample_size == 0 for point in points)
    cle_failed_any = any(point.cle_sample_size == 0 for point in points)
    return finish(
        points,
        ssa_slopes, ssa_standard_errors, cle_slopes, cle_standard_errors,
        _slope_statuses(ssa_slopes, ssa_standard_errors, settings, ssa_failed_any),
        _slope_statuses(cle_slopes, cle_standard_errors, settings, cle_failed_any),
        _mean_statuses(points, "ssa", state_count, settings, ode_failed_any),
        _mean_statuses(points, "cle", state_count, settings, ode_failed_any),
        scaled_digests,
        diagnostics,
    )


__all__ = ["ConsistencyReport", "CrossScalePoint", "cross_scale_check"]
