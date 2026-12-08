"""Structured AIVC constraints, evaluation reports, and objective routing.

The evaluators below intentionally accept small duck-typed result objects (or
mappings) so declaration mathematics can be tested without a backend.  Missing
axes, densities, derivatives, reference statistics, or other evidence produce
``NOT_TESTABLE``; they never become a zero residual.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import math
import numbers
from typing import Any, NoReturn

import numpy as np

from ._numeric import representable_float
from .errors import ContractError, FrozenMap, TestStatus, freeze_value, contract_error
from .rates import evaluate as evaluate_rate
from .specs import (
    binding_value_in_declared_unit,
    normalized_parameter_bindings,
    ConstraintSpec,
    ConstraintStage,
    Hardness,
    ModelSpec,
    ProblemSpec,
    ReactionSpec,
)


def _fail(path: str, expected: Any, actual: Any, *, code: str = "E-SCHEMA-001", stage: str = "fit") -> NoReturn:
    raise contract_error(code, path, expected, actual, stage=stage, blocking_scope=stage)


def _freeze_dataclass(instance: Any, names: Iterable[str]) -> None:
    for name in names:
        object.__setattr__(instance, name, freeze_value(getattr(instance, name)))


@dataclass(frozen=True)
class ConstraintResidual:
    """One immutable residual block; no scalar reduction is implied."""

    constraint_id: str
    axes: tuple[str, ...]
    unit: str
    values: Any
    mask: Any
    scale: Any
    status: TestStatus | str
    scope: Any
    hardness: Hardness | str
    kind: str = "custom"
    weight: float | None = None
    tolerance: Any = None
    metadata: Mapping[str, Any] | None = None
    contribution_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "status", TestStatus(self.status))
        object.__setattr__(self, "hardness", Hardness(self.hardness))
        object.__setattr__(self, "axes", tuple(self.axes))
        if self.contribution_id is None:
            object.__setattr__(self, "contribution_id", self.constraint_id)
        if not self.constraint_id or not self.contribution_id:
            _fail("/constraint_id", "non-empty constraint and contribution IDs", self.constraint_id)
        if any(not isinstance(axis, str) or not axis for axis in self.axes):
            _fail("/axes", "non-empty named axes", self.axes)
        _freeze_dataclass(self, ("values", "mask", "scale", "scope", "tolerance", "metadata"))
        if self.metadata is None:
            object.__setattr__(self, "metadata", FrozenMap())

    @property
    def id(self) -> str:
        return self.constraint_id

    @property
    def testable(self) -> bool:
        return self.status in {TestStatus.PASS, TestStatus.FAIL}


@dataclass(frozen=True)
class ConstraintReport:
    residuals: tuple[ConstraintResidual, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "residuals", tuple(self.residuals))
        if any(not isinstance(item, ConstraintResidual) for item in self.residuals):
            _fail("/residuals", "only ConstraintResidual blocks", type(self.residuals).__name__)
        ids = [item.contribution_id for item in self.residuals]
        if len(ids) != len(set(ids)):
            _fail("/residuals", "unique contribution IDs", ids, code="E-REF-001", stage="run")

    @property
    def blocks(self) -> tuple[ConstraintResidual, ...]:
        return self.residuals

    @property
    def contributions(self) -> tuple[ConstraintResidual, ...]:
        return self.residuals

    @property
    def valid(self) -> bool:
        """Whether all declared HARD guarantees have positive check evidence."""

        return all(
            item.hardness is not Hardness.HARD or item.status is TestStatus.PASS
            for item in self.residuals
        )

    @property
    def ok(self) -> bool:
        return self.valid

    @property
    def status(self) -> TestStatus:
        statuses = {item.status for item in self.residuals}
        if TestStatus.FAIL in statuses:
            return TestStatus.FAIL
        if TestStatus.NUMERICALLY_UNRESOLVED in statuses:
            return TestStatus.NUMERICALLY_UNRESOLVED
        if not statuses or statuses == {TestStatus.NOT_TESTABLE}:
            return TestStatus.NOT_TESTABLE
        return TestStatus.PASS

    def by_id(self, constraint_id: str) -> ConstraintResidual:
        matches = [item for item in self.residuals if item.constraint_id == constraint_id]
        if len(matches) != 1:
            _fail("/constraint_id", "exactly one matching residual", constraint_id, code="E-REF-001")
        return matches[0]


@dataclass(frozen=True)
class ObjectiveReport:
    """Fully decomposed scalar objective; likelihood enters exactly once."""

    total: float
    soft_terms: Mapping[str, float]
    likelihood_term: float
    regularizer_terms: Mapping[str, float]
    excluded: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not math.isfinite(self.total) or not math.isfinite(self.likelihood_term):
            _fail("/objective", "finite objective contributions", self.total, code="E-NUM-001")
        object.__setattr__(self, "soft_terms", FrozenMap(self.soft_terms))
        object.__setattr__(self, "regularizer_terms", FrozenMap(self.regularizer_terms))
        object.__setattr__(self, "excluded", tuple(self.excluded))

    @property
    def value(self) -> float:
        return self.total

    @property
    def constraint_terms(self) -> Mapping[str, float]:
        return self.soft_terms

    @property
    def log_prob_contribution(self) -> float:
        return self.likelihood_term


# ---------------------------------------------------------------------------
# Standard constructors.  Hardness is always an explicit caller decision.


def _positive_finite(value: Any, path: str) -> float:
    number = representable_float(value)
    if number is None or number <= 0:
        _fail(path, "a finite positive number", value, code="E-NUM-001", stage="model")
    return number


def _constructor(
    constraint_id: str,
    kind: str,
    hardness: Hardness | str,
    *,
    scope: Any,
    stage: ConstraintStage | str,
    requires: Sequence[str],
    semantics: Mapping[str, Any] | None = None,
    tolerance: Any,
    provenance: Any,
    weight: float | None,
    scale: Any,
    unit: str,
    sampling: Any,
    reduction: str,
) -> ConstraintSpec:
    try:
        level = Hardness(hardness)  # never inferred from kind, weight, or function name
    except (TypeError, ValueError) as exc:
        raise contract_error(
            "E-SCHEMA-001", "/hardness", "explicit HARD, SOFT, or TEST", hardness,
            stage="model", blocking_scope="model",
        ) from exc
    if level is Hardness.SOFT:
        _positive_finite(weight, "/weight")
        if np.isscalar(scale):
            _positive_finite(scale, "/scale")
        else:
            array = np.asarray(scale, dtype=float)
            if array.size == 0 or not np.all(np.isfinite(array)) or np.any(array <= 0):
                _fail("/scale", "finite positive scale entries", scale, code="E-NUM-001", stage="model")
    if provenance is None:
        _fail("/provenance", "explicit provenance/certificate metadata", None, stage="model")
    body = dict(semantics or {})
    body.update({
        "weight": weight,
        "scale": scale,
        "unit": unit,
        "sampling": sampling,
        "reduction": reduction,
    })
    return ConstraintSpec(
        id=constraint_id,
        kind=kind,
        scope=scope,
        stage=stage,
        requires=tuple(requires),
        semantics=body,
        tolerance=tolerance,
        provenance=provenance,
        hardness=level,
    )


def linear_conservation(
    constraint_id: str,
    C: Any,
    *,
    hardness: Hardness | str,
    scope: Any = "declared state and channel axes",
    stage: ConstraintStage | str = ConstraintStage.TRAJECTORY,
    requires: Sequence[str] = ("trajectory",),
    tolerance: Any = 1e-8,
    provenance: Any = "declared linear invariant",
    weight: float | None = None,
    scale: Any = 1.0,
    unit: str = "1",
    sampling: Any = "all supplied trajectory times",
    reduction: str = "sum_of_squares",
    certificate: Any = None,
) -> ConstraintSpec:
    matrix = np.asarray(C, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0 or not np.all(np.isfinite(matrix)):
        _fail("/C", "a non-empty finite rank-by-state matrix", C, stage="model")
    return _constructor(
        constraint_id, "linear_conservation", hardness, scope=scope, stage=stage,
        requires=requires, semantics={"C": C, "certificate": certificate}, tolerance=tolerance,
        provenance=provenance, weight=weight, scale=scale, unit=unit,
        sampling=sampling, reduction=reduction,
    )


def positivity(
    constraint_id: str,
    *,
    hardness: Hardness | str,
    variables: Sequence[str] | None = None,
    scope: Any = None,
    stage: ConstraintStage | str = ConstraintStage.TRAJECTORY,
    requires: Sequence[str] = ("trajectory", "propensities"),
    tolerance: Any = 0.0,
    provenance: Any = "declared non-negative state domain",
    weight: float | None = None,
    scale: Any = 1.0,
    unit: str = "1",
    sampling: Any = "all supplied states",
    reduction: str = "sum_of_squares",
    certificate: Any = None,
) -> ConstraintSpec:
    selected = tuple(variables or ())
    return _constructor(
        constraint_id, "positivity", hardness, scope=scope if scope is not None else {"variables": selected},
        stage=stage, requires=requires, semantics={"variables": selected, "certificate": certificate},
        tolerance=tolerance, provenance=provenance, weight=weight, scale=scale, unit=unit,
        sampling=sampling, reduction=reduction,
    )


def probability_normalization(
    constraint_id: str,
    *,
    hardness: Hardness | str,
    scope: Any = "declared probability support and measure",
    stage: ConstraintStage | str = ConstraintStage.DISTRIBUTION,
    requires: Sequence[str] = ("density", "support", "measure"),
    tolerance: Any = 1e-8,
    provenance: Any = "probability measure normalization",
    weight: float | None = None,
    scale: Any = 1.0,
    unit: str = "1",
    sampling: Any = "all supplied distributions",
    reduction: str = "sum_of_squares",
    certificate: Any = None,
) -> ConstraintSpec:
    return _constructor(
        constraint_id, "probability_normalization", hardness, scope=scope, stage=stage,
        requires=requires, semantics={"certificate": certificate}, tolerance=tolerance,
        provenance=provenance, weight=weight, scale=scale, unit=unit,
        sampling=sampling, reduction=reduction,
    )


def ode_residual(
    constraint_id: str,
    *,
    hardness: Hardness | str,
    scope: Any = "declared ODE state and output-time axes",
    stage: ConstraintStage | str = ConstraintStage.TRAJECTORY,
    requires: Sequence[str] = ("trajectory", "time_derivative", "drift"),
    tolerance: Any = 1e-6,
    provenance: Any = "ODE evolution equation",
    weight: float | None = None,
    scale: Any = 1.0,
    unit: str = "1/s",
    sampling: Any = "declared output grid",
    reduction: str = "sum_of_squares",
) -> ConstraintSpec:
    return _constructor(
        constraint_id, "ode_residual", hardness, scope=scope, stage=stage, requires=requires,
        tolerance=tolerance, provenance=provenance, weight=weight, scale=scale, unit=unit,
        sampling=sampling, reduction=reduction,
    )


def cme_residual(
    constraint_id: str,
    *,
    hardness: Hardness | str,
    scope: Any = "declared CME support and output-time axes",
    stage: ConstraintStage | str = ConstraintStage.DISTRIBUTION,
    requires: Sequence[str] = ("density", "support", "time_derivative", "reaction_propensities"),
    tolerance: Any = 1e-6,
    provenance: Any = "CME inflow-minus-outflow equation",
    weight: float | None = None,
    scale: Any = 1.0,
    unit: str = "1/s",
    sampling: Any = "declared probability support and output grid",
    reduction: str = "sum_of_squares",
) -> ConstraintSpec:
    return _constructor(
        constraint_id, "cme_residual", hardness, scope=scope, stage=stage, requires=requires,
        tolerance=tolerance, provenance=provenance, weight=weight, scale=scale, unit=unit,
        sampling=sampling, reduction=reduction,
    )


def fpe_number_density_residual(
    constraint_id: str,
    *,
    hardness: Hardness | str,
    tolerance: Any = 1e-6,
    provenance: Any = "one-dimensional FPE with local and nonlocal sources",
    weight: float | None = None,
    scale: Any = 1.0,
    scope: Any = "supplied low-dimensional number density, measure, drift, diffusion and sources",
) -> ConstraintSpec:
    return _constructor(
        constraint_id, "fpe_number_density_residual", hardness, scope=scope,
        stage=ConstraintStage.DISTRIBUTION,
        requires=("number_density", "grid", "time_derivative", "drift", "diffusion", "source_rate", "nonlocal_rate"),
        tolerance=tolerance, provenance=provenance, weight=weight, scale=scale,
        unit="number_density/time", sampling="explicit [time,space] arrays", reduction="sum_of_squares",
    )


def fpe_probability_residual(
    constraint_id: str,
    *,
    hardness: Hardness | str,
    tolerance: Any = 1e-6,
    provenance: Any = "conservative or explicitly net-growth-removed probability FPE",
    weight: float | None = None,
    scale: Any = 1.0,
    scope: Any = "supplied low-dimensional probability density and declared normalization equation",
) -> ConstraintSpec:
    return _constructor(
        constraint_id, "fpe_probability_residual", hardness, scope=scope,
        stage=ConstraintStage.DISTRIBUTION,
        requires=("probability_density", "grid", "time_derivative", "drift", "diffusion", "probability_mode"),
        tolerance=tolerance, provenance=provenance, weight=weight, scale=scale,
        unit="probability_density/time", sampling="explicit [time,space] arrays", reduction="sum_of_squares",
    )


def boundary_flux(
    constraint_id: str,
    *,
    hardness: Hardness | str,
    tolerance: Any = 1e-8,
    provenance: Any = "discrete boundary outward-flux and total-mass balance",
    weight: float | None = None,
    scale: Any = 1.0,
    scope: Any = "declared spatial grid, boundary signs and total mass balance",
) -> ConstraintSpec:
    return _constructor(
        constraint_id, "boundary_flux", hardness, scope=scope,
        stage=ConstraintStage.TRAJECTORY, requires=("field", "boundary", "outward_flux", "mass_balance"),
        tolerance=tolerance, provenance=provenance, weight=weight, scale=scale,
        unit="state/time", sampling="all supplied field times", reduction="sum_of_squares",
    )


def steady_flux_balance(
    constraint_id: str,
    S: Any = None,
    *,
    hardness: Hardness | str,
    steady: bool = True,
    scope: Any = "declared steady-state metabolite and flux axes",
    stage: ConstraintStage | str = ConstraintStage.TRAJECTORY,
    requires: Sequence[str] = ("steady_state", "fluxes"),
    tolerance: Any = 1e-8,
    provenance: Any = "explicit steady-state flux assumption",
    weight: float | None = None,
    scale: Any = 1.0,
    unit: str = "1/s",
    sampling: Any = "declared steady flux vector",
    reduction: str = "sum_of_squares",
) -> ConstraintSpec:
    return _constructor(
        constraint_id, "steady_flux_balance", hardness, scope=scope, stage=stage, requires=requires,
        semantics={"S": S, "steady": bool(steady)}, tolerance=tolerance, provenance=provenance,
        weight=weight, scale=scale, unit=unit, sampling=sampling, reduction=reduction,
    )


def moment_statistics(
    constraint_id: str,
    statistics: Sequence[str] = ("mean",),
    *,
    hardness: Hardness | str,
    scope: Any = "declared ensemble, time, state, and reference-statistic axes",
    stage: ConstraintStage | str = ConstraintStage.POSTERIOR,
    requires: Sequence[str] = ("ensemble", "reference_statistics"),
    tolerance: Any = 1e-6,
    provenance: Any = "pre-registered moment comparison",
    weight: float | None = None,
    scale: Any = 1.0,
    unit: str = "1",
    sampling: Any = "declared ensemble members",
    reduction: str = "sum_of_squares",
    ensemble_axis: int = 0,
) -> ConstraintSpec:
    allowed = {"mean", "variance", "covariance", "fano"}
    selected = tuple(statistics)
    if not selected or any(item not in allowed for item in selected):
        _fail("/statistics", f"a non-empty subset of {sorted(allowed)}", selected, stage="model")
    return _constructor(
        constraint_id, "moment_statistics", hardness, scope=scope, stage=stage, requires=requires,
        semantics={"statistics": selected, "ensemble_axis": ensemble_axis}, tolerance=tolerance,
        provenance=provenance, weight=weight, scale=scale, unit=unit,
        sampling=sampling, reduction=reduction,
    )


# ---------------------------------------------------------------------------
# Duck-typed evidence extraction and numerical evaluators.


class _MissingEvidence(Exception):
    pass


def _get(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _first(value: Any, names: Sequence[str], default: Any = None) -> Any:
    for name in names:
        found = _get(value, name, None)
        if found is not None:
            return found
    return default


def _problem(compiled: Any) -> ProblemSpec | None:
    if isinstance(compiled, ProblemSpec):
        return compiled
    problem = _get(compiled, "problem")
    return problem if isinstance(problem, ProblemSpec) else None


def _model(compiled: Any) -> ModelSpec:
    if isinstance(compiled, ModelSpec):
        return compiled
    problem = _problem(compiled)
    if problem is not None:
        return problem.model
    model = _get(compiled, "model")
    if isinstance(model, ModelSpec):
        return model
    raise _MissingEvidence("compiled model declaration")


def _parameters(compiled: Any) -> Mapping[str, Any]:
    problem = _problem(compiled)
    if problem is not None:
        return normalized_parameter_bindings(problem)
    bindings = _get(compiled, "parameter_bindings", {})
    if not isinstance(bindings, Mapping):
        raise _MissingEvidence("parameter bindings")
    parameters = {item.id: item for item in _model(compiled).parameters}
    result = {}
    for key, value in bindings.items():
        if isinstance(value, Mapping) and "value" in value:
            parameter = parameters.get(key)
            if parameter is None:
                raise _MissingEvidence(f"parameter declaration for {key}")
            result[key] = binding_value_in_declared_unit(parameter, value)
        else:
            result[key] = value
    return result


def _constraints(compiled: Any, model: ModelSpec) -> tuple[ConstraintSpec, ...]:
    constraints = _get(compiled, "constraints")
    return tuple(constraints) if constraints is not None else model.constraints


def _state_matrix(model: ModelSpec) -> np.ndarray:
    variables = {item.id: index for index, item in enumerate(model.variables)}
    channels = {item.id: item for item in model.channels}
    matrix = np.zeros((len(model.state_order), len(model.channel_order)), dtype=float)
    for column, channel_id in enumerate(model.channel_order):
        channel = channels.get(channel_id)
        if not isinstance(channel, ReactionSpec):
            raise _MissingEvidence(f"reaction stoichiometry for channel {channel_id}")
        for variable_id, coefficient in channel.products.items():
            if variable_id in variables:
                matrix[model.state_order.index(variable_id), column] += coefficient
        for variable_id, coefficient in channel.reactants.items():
            if variable_id in variables:
                matrix[model.state_order.index(variable_id), column] -= coefficient
    return matrix


def _as_state_array(raw: Any, model: ModelSpec) -> np.ndarray:
    if isinstance(raw, Mapping):
        arrays = [np.asarray(raw[name], dtype=float) for name in model.state_order if name in raw]
        if len(arrays) != len(model.state_order):
            raise _MissingEvidence("every state on its declared axis")
        return np.stack(arrays, axis=-1)
    return np.asarray(raw, dtype=float)


def _times_and_states(result: Any, model: ModelSpec) -> tuple[np.ndarray, np.ndarray]:
    raw_states = _first(result, ("states", "x", "trajectory"))
    times = _first(result, ("times", "time", "t"))
    if raw_states is None or times is None:
        raise _MissingEvidence("trajectory times and states")
    state_array = _as_state_array(raw_states, model)
    time_array = np.asarray(times, dtype=float)
    if state_array.ndim != 2 or state_array.shape != (len(time_array), len(model.state_order)):
        raise _MissingEvidence("states with exact (time, state) axes")
    return time_array, state_array


def _continuous_result(result: Any) -> bool:
    kind = str(_first(result, ("kind", "result_kind", "level"), "")).lower()
    backend = str(_get(result, "backend", "")).lower()
    return (kind in {"ode", "cle", "sde", "continuous", "continuous_trajectory"}
            or backend in {"ode", "cle", "sde"})


def _propensities(compiled: Any, model: ModelSpec, x: np.ndarray, time: float, result: Any) -> np.ndarray:
    method = _get(compiled, "propensities")
    if callable(method):
        return np.asarray(method(x, time), dtype=float)
    parameters = _parameters(compiled)
    state = dict(zip(model.state_order, x))
    channels = {item.id: item for item in model.channels}
    values = []
    for channel_id in model.channel_order:
        channel = channels.get(channel_id)
        if not isinstance(channel, ReactionSpec):
            raise _MissingEvidence(f"reaction propensity for channel {channel_id}")
        values.append(evaluate_rate(
            channel.rate_dag, state, parameters, time=float(time),
            inputs=_get(_problem(compiled), "inputs", {}) if _problem(compiled) is not None else {},
            context=_get(_problem(compiled), "context", {}) if _problem(compiled) is not None else {},
            continuous=_continuous_result(result),
        ))
    return np.asarray(values, dtype=float)


def _tolerance_number(value: Any) -> float:
    """Convert one tolerance side, keeping its historical ``float()`` whitelist.

    Tolerance declarations historically accepted any ``float()``-convertible
    scalar, not only ``numbers.Real``; that parsing rule is preserved.  A
    representable real goes through the shared boundary exactly once so a huge
    integer is rejected with the declared tolerance diagnostic instead of
    leaking ``OverflowError``.
    """

    number = representable_float(value)
    if number is not None:
        return number
    if isinstance(value, (bool, numbers.Real)):
        raise ValueError("tolerances must be finite and non-negative")
    try:
        number = float(value)
    except (OverflowError, ValueError, TypeError):
        raise ValueError("tolerances must be finite and non-negative") from None
    if not math.isfinite(number):
        raise ValueError("tolerances must be finite and non-negative")
    return number


def _tolerance(value: Any) -> tuple[float, float]:
    if isinstance(value, Mapping):
        atol = _tolerance_number(value.get("atol", value.get("absolute", 0.0)))
        rtol = _tolerance_number(value.get("rtol", value.get("relative", 0.0)))
    else:
        atol, rtol = _tolerance_number(value), 0.0
    if atol < 0 or rtol < 0:
        raise ValueError("tolerances must be finite and non-negative")
    return atol, rtol


def _scale_array(scale: Any, shape: tuple[int, ...]) -> np.ndarray:
    array = np.asarray(scale, dtype=float)
    if array.shape == ():
        array = np.full(shape, float(array), dtype=float)
    if array.shape != shape or not np.all(np.isfinite(array)) or np.any(array <= 0):
        raise ValueError("scale must be positive and scalar or exactly match residual shape")
    return array


def _mask_for(spec: ConstraintSpec, result: Any, data: Any, shape: tuple[int, ...]) -> np.ndarray:
    mask = None
    masks = _get(result, "masks")
    if isinstance(masks, Mapping):
        mask = masks.get(spec.id)
    if mask is None and isinstance(data, Mapping):
        masks = data.get("masks")
        if isinstance(masks, Mapping):
            mask = masks.get(spec.id)
    if mask is None:
        return np.ones(shape, dtype=bool)
    array = np.asarray(mask, dtype=bool)
    if array.shape != shape:
        raise ValueError("mask must exactly match residual shape; implicit broadcasting is forbidden")
    return array


def _residual(
    spec: ConstraintSpec,
    values: Any,
    *,
    axes: Sequence[str],
    result: Any,
    data: Any,
    metadata: Mapping[str, Any] | None = None,
    status: TestStatus | None = None,
    reason: str | None = None,
) -> ConstraintResidual:
    semantics = spec.semantics
    unit = semantics.get("unit", "1")
    scale = semantics.get("scale", 1.0)
    weight = semantics.get("weight")
    if status is TestStatus.NOT_TESTABLE:
        array = np.asarray((), dtype=float)
        mask = np.zeros((0,), dtype=bool)
        axes = ("residual",)
        details = dict(metadata or {})
        details["reason"] = reason or "required evidence is unavailable"
        return ConstraintResidual(
            spec.id, tuple(axes), unit, array, mask, scale, TestStatus.NOT_TESTABLE,
            spec.scope, spec.hardness, spec.kind, weight, spec.tolerance, details,
        )
    array = np.asarray(values, dtype=float)
    if array.ndim != len(tuple(axes)):
        raise ValueError("one named axis per residual dimension")
    mask = _mask_for(spec, result, data, array.shape)
    if not np.any(mask) and status is None:
        return _residual(
            spec, (), axes=axes, result=result, data=data, metadata=metadata,
            status=TestStatus.NOT_TESTABLE, reason="every residual entry is masked",
        )
    scale_array = _scale_array(scale, array.shape)
    if status is None:
        if not np.all(np.isfinite(array[mask])):
            status = TestStatus.NUMERICALLY_UNRESOLVED
        else:
            atol, rtol = _tolerance(spec.tolerance)
            threshold = atol + rtol * scale_array[mask]
            status = TestStatus.PASS if np.all(np.abs(array[mask]) <= threshold) else TestStatus.FAIL
    return ConstraintResidual(
        spec.id, tuple(axes), unit, array, mask, scale, status, spec.scope,
        spec.hardness, spec.kind, weight, spec.tolerance, metadata or {},
    )


def _not_testable(spec: ConstraintSpec, reason: str) -> ConstraintResidual:
    return _residual(spec, (), axes=(), result=None, data=None, status=TestStatus.NOT_TESTABLE, reason=reason)


def _eval_linear_conservation(spec: ConstraintSpec, compiled: Any, result: Any, data: Any) -> ConstraintResidual:
    model = _model(compiled)
    C = np.asarray(spec.semantics["C"], dtype=float)
    if C.shape[1] != len(model.state_order):
        raise _MissingEvidence("C with one column per declared state")
    S = _state_matrix(model)
    structural = C @ S
    _, states = _times_and_states(result, model)
    trajectory = states @ C.T
    trajectory = trajectory - trajectory[0:1, :]

    # CS=0 checks only reaction stoichiometry.  Other sources need explicit evidence.
    certificate = spec.semantics.get("certificate")
    supplied = _get(data, "conservation_certificates", {})
    if isinstance(supplied, Mapping) and spec.id in supplied:
        certificate = supplied[spec.id]
    problem = _problem(compiled)
    needs_events = bool(problem and problem.scheduled_events)
    needs_boundary = bool(problem and problem.boundary)
    if (needs_events or needs_boundary) and not isinstance(certificate, Mapping):
        raise _MissingEvidence("event/boundary conservation certificates in addition to CS=0")
    if isinstance(certificate, Mapping):
        for name, needed in (("events", needs_events), ("boundary", needs_boundary)):
            if needed and not certificate.get(name):
                raise _MissingEvidence(f"{name} conservation evidence")
    values = np.concatenate((structural.ravel(), trajectory.ravel()))
    metadata = {
        "structural_CS": structural,
        "structural_shape": structural.shape,
        "trajectory_shape": trajectory.shape,
        "guarantee_scope": "declared reaction stoichiometry plus supplied trajectory; not a universal source/boundary/event certificate",
    }
    return _residual(spec, values, axes=("residual",), result=result, data=data, metadata=metadata)


def _eval_positivity(spec: ConstraintSpec, compiled: Any, result: Any, data: Any) -> ConstraintResidual:
    model = _model(compiled)
    times, states = _times_and_states(result, model)
    selected = spec.semantics.get("variables") or model.state_order
    indices = [model.state_order.index(item) for item in selected if item in model.state_order]
    if len(indices) != len(selected):
        raise _MissingEvidence("every selected positivity variable")
    supplied_a = _first(result, ("propensities", "rates"))
    if supplied_a is not None:
        propensities = np.asarray(supplied_a, dtype=float)
        if propensities.shape != (len(times), len(model.channel_order)):
            raise _MissingEvidence("propensities with exact (time, channel) axes")
    else:
        propensities = np.stack([_propensities(compiled, model, x, t, result) for t, x in zip(times, states)])
    state_values = states[:, indices]
    values = np.concatenate((np.minimum(state_values, 0.0).ravel(), np.minimum(propensities, 0.0).ravel()))
    return _residual(
        spec, values, axes=("residual",), result=result, data=data,
        metadata={"state_shape": state_values.shape, "propensity_shape": propensities.shape,
                  "semantics": "state x>=0 and channel propensity a>=0 checked separately before concatenation"},
    )


def _eval_probability(spec: ConstraintSpec, result: Any, data: Any) -> ConstraintResidual:
    probabilities = _first(result, ("probabilities", "density", "P"))
    kind = str(_first(result, ("kind", "result_kind"), "")).lower()
    if probabilities is None and kind in {"density", "distribution", "cme", "fpe"}:
        probabilities = _get(result, "values")
    if probabilities is None:
        raise _MissingEvidence("probability values on a declared support")
    array = np.asarray(probabilities, dtype=float)
    if array.ndim == 1:
        array = array[None, :]
    if array.ndim != 2:
        raise _MissingEvidence("probabilities with (time, support) axes")
    raw_measure = _get(result, "measure")
    if raw_measure is None:
        raise _MissingEvidence("an explicit discrete or continuous probability measure")
    measure = str(raw_measure)
    discrete_measures = {"discrete_probability", "discrete", "probability_mass"}
    continuous_measures = {"continuous_probability", "probability_density"}
    if measure not in discrete_measures | continuous_measures:
        raise _MissingEvidence("a probability measure, not an unnormalised number density")
    weights = _first(result, ("weights", "integration_weights", "quadrature_weights"))
    if weights is None:
        if measure not in discrete_measures:
            raise _MissingEvidence("integration weights for a non-discrete probability measure")
        weights = np.ones(array.shape[-1])
    weight_array = np.asarray(weights, dtype=float)
    if weight_array.shape != (array.shape[-1],):
        raise _MissingEvidence("one integration weight per support point")
    totals = array @ weight_array
    return _residual(
        spec, totals - 1.0, axes=("time",), result=result, data=data,
        metadata={"measure": measure, "support_size": array.shape[-1],
                  "scope_limit": "normalization of the supplied probability measure only"},
    )


def _drift(compiled: Any, model: ModelSpec, x: np.ndarray, time: float, result: Any) -> np.ndarray:
    method = _get(compiled, "drift")
    if callable(method):
        return np.asarray(method(x, time), dtype=float)
    return _state_matrix(model) @ _propensities(compiled, model, x, time, result)


def _eval_ode(spec: ConstraintSpec, compiled: Any, result: Any, data: Any) -> ConstraintResidual:
    model = _model(compiled)
    times, states = _times_and_states(result, model)
    raw_derivatives = _first(result, ("derivatives", "dxdt", "time_derivatives"))
    if raw_derivatives is None and isinstance(data, Mapping):
        raw_derivatives = _first(data, ("derivatives", "dxdt", "time_derivatives"))
    if raw_derivatives is None:
        raise _MissingEvidence("declared trajectory time derivatives; finite differences are not inferred")
    derivatives = _as_state_array(raw_derivatives, model)
    if derivatives.shape != states.shape:
        raise _MissingEvidence("derivatives with exact (time, state) axes")
    drift = np.stack([_drift(compiled, model, x, t, result) for t, x in zip(times, states)])
    return _residual(spec, derivatives - drift, axes=("time", "state"), result=result, data=data)


def _eval_algebraic_balance(spec: ConstraintSpec, compiled: Any, result: Any, data: Any) -> ConstraintResidual:
    raw = _first(result, ("algebraic_residuals", "algebraic_residual"))
    times = _first(result, ("times", "time", "t"))
    axis = _get(result, "algebraic_axis")
    if raw is None or times is None or axis is None:
        raise _MissingEvidence("algebraic residuals with explicit time and algebraic-state axes")
    values = np.asarray(raw, dtype=float)
    if values.shape != (len(times), len(axis)):
        raise _MissingEvidence("algebraic residuals with exact (time, algebraic_state) axes")
    declared = tuple(spec.semantics.get("residuals", {}))
    if set(axis) != set(declared) or len(axis) != len(declared):
        raise _MissingEvidence("one supplied algebraic residual per declared algebraic variable")
    return _residual(
        spec, values, axes=("time", "algebraic_state"), result=result, data=data,
        metadata={"algebraic_axis": tuple(axis), "evidence": "backend-solved residuals"},
    )


def _eval_cme(spec: ConstraintSpec, compiled: Any, result: Any, data: Any) -> ConstraintResidual:
    model = _model(compiled)
    support = _first(result, ("support", "states_support", "grid"))
    probabilities = _first(result, ("probabilities", "density", "P"))
    derivatives = _first(result, ("probability_derivatives", "dPdt", "time_derivatives"))
    times = _first(result, ("times", "time", "t"))
    if support is None or probabilities is None or derivatives is None or times is None:
        raise _MissingEvidence("CME support, probabilities, probability derivatives, and times")
    raw_support = np.asarray(support, dtype=float)
    if not np.all(np.isfinite(raw_support)) or not np.all(raw_support == np.floor(raw_support)):
        raise _MissingEvidence("integer-valued CME support states")
    support_array = raw_support.astype(int)
    probability_array = np.asarray(probabilities, dtype=float)
    derivative_array = np.asarray(derivatives, dtype=float)
    time_array = np.asarray(times, dtype=float)
    if probability_array.ndim == 1:
        probability_array = probability_array[None, :]
        derivative_array = derivative_array[None, :]
    if (support_array.ndim != 2 or support_array.shape[1] != len(model.state_order)
            or probability_array.shape != (len(time_array), len(support_array))
            or derivative_array.shape != probability_array.shape):
        raise _MissingEvidence("exact CME support/time/probability axes")
    S = _state_matrix(model).astype(int)
    indices = {tuple(int(v) for v in state): index for index, state in enumerate(support_array)}
    if len(indices) != len(support_array):
        raise _MissingEvidence("unique CME support states")
    residual = np.empty_like(probability_array)
    for time_index, time in enumerate(time_array):
        for state_index, state in enumerate(support_array):
            x = state.astype(float)
            outgoing = _propensities(compiled, model, x, time, result)
            generator = -float(probability_array[time_index, state_index] * np.sum(outgoing))
            for channel_index in range(S.shape[1]):
                predecessor = state - S[:, channel_index]
                if np.any(predecessor < 0):
                    continue
                predecessor_key = tuple(int(v) for v in predecessor)
                incoming = _propensities(compiled, model, predecessor.astype(float), time, result)[channel_index]
                if incoming == 0.0:
                    continue
                if predecessor_key not in indices:
                    raise _MissingEvidence("closed CME support or explicit incoming boundary flux; no positive-flux predecessor is assumed zero")
                predecessor_index = indices[predecessor_key]
                generator += probability_array[time_index, predecessor_index] * incoming
            residual[time_index, state_index] = derivative_array[time_index, state_index] - generator
    return _residual(spec, residual, axes=("time", "support"), result=result, data=data)


def _eval_fpe(spec: ConstraintSpec, result: Any, data: Any) -> ConstraintResidual:
    from .density import fpe_residual_1d
    try:
        values = fpe_residual_1d(result, probability=spec.kind == "fpe_probability_residual")
    except ValueError as exc:
        raise _MissingEvidence(str(exc)) from exc
    return _residual(
        spec, values, axes=("time", "space"), result=result, data=data,
        metadata={"dimension": 1, "high_dimensional_exact_density_claim": False},
    )


def _eval_boundary_flux(spec: ConstraintSpec, result: Any, data: Any) -> ConstraintResidual:
    values = _first(result, ("mass_balance_residual", "boundary_residuals"))
    if values is None:
        raise _MissingEvidence("explicit boundary mass-balance residuals; absent boundaries are not zero flux")
    array = np.asarray(values, dtype=float)
    if array.ndim != 2:
        raise _MissingEvidence("boundary residuals with exact [time,state_or_boundary] axes")
    axis = _get(result, "boundary_axis", ())
    return _residual(
        spec, array, axes=("time", "state_or_boundary"), result=result, data=data,
        metadata={"boundary_axis": tuple(axis), "sign": "positive outward; residual includes +sum(outward_flux)"},
    )


def _eval_steady_flux(spec: ConstraintSpec, compiled: Any, result: Any, data: Any) -> ConstraintResidual:
    if not spec.semantics.get("steady", False):
        raise _MissingEvidence("an explicit steady-state assumption")
    fluxes = _first(result, ("fluxes", "v"))
    if fluxes is None and isinstance(data, Mapping):
        fluxes = _first(data, ("fluxes", "v"))
    if fluxes is None:
        raise _MissingEvidence("steady flux vector")
    S = spec.semantics.get("S")
    if S is None:
        S = _state_matrix(_model(compiled))
    matrix = np.asarray(S, dtype=float)
    flux_array = np.asarray(fluxes, dtype=float)
    if matrix.ndim != 2 or flux_array.ndim != 1 or matrix.shape[1] != len(flux_array):
        raise _MissingEvidence("S and v with matching state/flux axes")
    return _residual(spec, matrix @ flux_array, axes=("state",), result=result, data=data)


def _eval_omics_statistics(spec: ConstraintSpec, compiled: Any, result: Any, data: Any) -> ConstraintResidual:
    prediction = _get(data, "omics_prediction")
    if prediction is None:
        prediction = _get(result, "omics_prediction")
    if prediction is None:
        raise _MissingEvidence("aligned predicted counts or explicit predicted omics statistics")
    from .omics import omics_statistic_residual
    try:
        values, mask, metadata = omics_statistic_residual(spec, prediction)
    except (ArithmeticError, TypeError, ValueError) as exc:
        raise _MissingEvidence(str(exc)) from exc
    axes = tuple(spec.semantics["residual_axes"])
    return _residual(
        spec, values, axes=axes, result={"masks": {spec.id: mask}}, data=None,
        metadata=metadata,
    )


def _eval_moments(spec: ConstraintSpec, result: Any, data: Any) -> ConstraintResidual:
    raw_states = _first(result, ("states", "x", "samples"))
    if raw_states is None:
        raise _MissingEvidence("ensemble state samples")
    states = np.asarray(raw_states, dtype=float)
    if states.ndim != 3:
        raise _MissingEvidence("ensemble samples with three explicit axes")
    axis = spec.semantics.get("ensemble_axis", 0)
    states = np.moveaxis(states, axis, 0)
    mean = np.mean(states, axis=0)
    centered = states - mean[None, ...]
    variance = np.mean(centered ** 2, axis=0)
    covariance = np.einsum("eti,etj->tij", centered, centered) / states.shape[0]
    available = {"mean": mean, "variance": variance, "covariance": covariance}
    with np.errstate(divide="ignore", invalid="ignore"):
        available["fano"] = variance / mean
    references = data.get("moments", data) if isinstance(data, Mapping) else None
    if not isinstance(references, Mapping):
        raise _MissingEvidence("pre-registered reference moments")
    pieces = []
    shapes = {}
    for name in spec.semantics["statistics"]:
        if name not in references:
            raise _MissingEvidence(f"reference statistic {name}")
        actual = available[name]
        expected = np.asarray(references[name], dtype=float)
        if expected.shape != actual.shape:
            raise _MissingEvidence(f"reference {name} with exact named axes")
        pieces.append((actual - expected).ravel())
        shapes[name] = actual.shape
    values = np.concatenate(pieces)
    return _residual(
        spec, values, axes=("statistic",), result=result, data=data,
        metadata={"statistic_shapes": shapes, "ensemble_size": states.shape[0], "ddof": 0},
    )


def evaluate_constraints(compiled: Any, result: Any, data: Any = None) -> ConstraintReport:
    """Evaluate all declared constraints without hiding missing evidence."""

    model = _model(compiled)
    evaluators = {
        "linear_conservation": _eval_linear_conservation,
        "positivity": _eval_positivity,
        "probability_normalization": lambda spec, comp, res, dat: _eval_probability(spec, res, dat),
        "ode_residual": _eval_ode,
        "algebraic_balance": _eval_algebraic_balance,
        "cme_residual": _eval_cme,
        "fpe_number_density_residual": lambda spec, comp, res, dat: _eval_fpe(spec, res, dat),
        "fpe_probability_residual": lambda spec, comp, res, dat: _eval_fpe(spec, res, dat),
        "boundary_flux": lambda spec, comp, res, dat: _eval_boundary_flux(spec, res, dat),
        "steady_flux_balance": _eval_steady_flux,
        "omics_statistics": _eval_omics_statistics,
        "moment_statistics": lambda spec, comp, res, dat: _eval_moments(spec, res, dat),
    }
    residuals = []
    for spec in _constraints(compiled, model):
        evaluator = evaluators.get(spec.kind)
        if evaluator is None:
            residuals.append(_not_testable(spec, f"no evaluator for constraint kind {spec.kind!r}"))
            continue
        try:
            residuals.append(evaluator(spec, compiled, result, data))
        except _MissingEvidence as exc:
            residuals.append(_not_testable(spec, str(exc)))
        except ContractError as exc:
            codes = {item.code for item in exc.report.errors}
            numerical = bool(codes & {"E-NUM-001", "E-STATE-001"})
            residuals.append(_residual(
                spec, (), axes=(), result=None, data=None,
                status=TestStatus.NUMERICALLY_UNRESOLVED if numerical else TestStatus.NOT_TESTABLE,
                reason=f"rate/reaction API rejected the supplied evidence: {sorted(codes)}",
            ))
        except (ArithmeticError, FloatingPointError, ValueError, TypeError) as exc:
            residuals.append(_residual(
                spec, (), axes=(), result=None, data=None,
                status=TestStatus.NOT_TESTABLE, reason=f"invalid or unresolved evidence: {exc}",
            ))
    return ConstraintReport(tuple(residuals))


# ---------------------------------------------------------------------------
# Objective reduction


def _likelihood_value(likelihood: Any) -> float:
    if likelihood is None:
        return 0.0
    if isinstance(likelihood, numbers.Real) and not isinstance(likelihood, bool):
        value = float(likelihood)
    else:
        value = _first(likelihood, ("total", "log_prob", "value"))
        if callable(value):
            value = value()
        if isinstance(value, numbers.Real) and not isinstance(value, bool):
            value = float(value)
        else:
            _fail("/likelihood", "a numeric log-probability or an object with total/log_prob/value", likelihood)
    if not math.isfinite(value):
        _fail("/likelihood", "a finite log-probability for scalar objective reduction", value, code="E-NUM-001")
    return value


def _regularizer_terms(regularizers: Any) -> dict[str, float]:
    if regularizers is None:
        return {}
    items = list(regularizers.items()) if isinstance(regularizers, Mapping) else list(regularizers)
    terms: dict[str, float] = {}
    for name, declaration in items:
        if not isinstance(name, str) or not name or name in terms:
            _fail("/regularizers", "unique non-empty names", name, code="E-REF-001")
        weight = 1.0
        value = declaration
        if isinstance(declaration, Mapping):
            value = declaration.get("value", declaration.get("loss"))
            weight = declaration.get("weight", declaration.get("lambda", 1.0))
        elif hasattr(declaration, "value"):
            value = declaration.value
            weight = getattr(declaration, "weight", 1.0)
        value_number = representable_float(value)
        weight_number = representable_float(weight)
        if value_number is None or weight_number is None:
            _fail(f"/regularizers/{name}", "finite numeric value and weight", declaration, code="E-NUM-001")
        if weight_number < 0:
            _fail(f"/regularizers/{name}", "a non-negative regularizer weight", weight)
        terms[name] = weight_number * value_number
    return terms


def objective(
    constraint_report: ConstraintReport,
    likelihood: Any = None,
    regularizers: Any = None,
) -> ObjectiveReport:
    """Reduce only testable SOFT blocks, then subtract log-probability once."""

    if not isinstance(constraint_report, ConstraintReport):
        _fail("/constraint_report", "ConstraintReport", type(constraint_report).__name__)
    if not constraint_report.valid:
        _fail(
            "/constraint_report", "no failed, unresolved, or untestable HARD block",
            [(item.constraint_id, item.status.value) for item in constraint_report.residuals
             if item.hardness is Hardness.HARD and item.status is not TestStatus.PASS],
            code="E-STATE-001", stage="fit",
        )
    terms: dict[str, float] = {}
    excluded: list[str] = []
    for residual in constraint_report.residuals:
        if residual.hardness is not Hardness.SOFT:
            excluded.append(residual.contribution_id)
            continue
        if residual.status not in {TestStatus.PASS, TestStatus.FAIL}:
            excluded.append(residual.contribution_id)
            continue
        if residual.contribution_id in terms:
            _fail("/constraint_report", "unique SOFT contribution IDs", residual.contribution_id, code="E-REF-001")
        weight = _positive_finite(residual.weight, f"/{residual.constraint_id}/weight")
        values = np.asarray(residual.values, dtype=float)
        mask = np.asarray(residual.mask, dtype=bool)
        if mask.shape != values.shape or not np.any(mask):
            _fail(f"/{residual.constraint_id}/mask", "a same-shaped mask with at least one active entry", mask.shape)
        scale = _scale_array(residual.scale, values.shape)
        normalized = values[mask] / scale[mask]
        if not np.all(np.isfinite(normalized)):
            _fail(f"/{residual.constraint_id}/values", "finite unmasked residuals", residual.values, code="E-NUM-001")
        terms[residual.contribution_id] = weight * float(np.sum(normalized ** 2))
    likelihood_term = -_likelihood_value(likelihood)
    regularizer_terms = _regularizer_terms(regularizers)
    total = math.fsum(terms.values()) + likelihood_term + math.fsum(regularizer_terms.values())
    return ObjectiveReport(total, terms, likelihood_term, regularizer_terms, tuple(excluded))


__all__ = [
    "ConstraintReport", "ConstraintResidual", "ObjectiveReport", "boundary_flux",
    "cme_residual", "evaluate_constraints", "fpe_number_density_residual",
    "fpe_probability_residual", "linear_conservation", "moment_statistics", "objective",
    "ode_residual", "positivity", "probability_normalization", "steady_flux_balance",
]
