"""Semi-explicit index-one DAE constraints and simulation.

The supported equation is ``x' = f(x,z), 0 = g(x,z)`` with a square,
locally nonsingular ``g_z``.  Algebraic residuals are pure-data RateDAGs;
reaction drift still comes from the declared reaction stoichiometry and rates.
Initial ``z0`` is checked, never silently projected onto the algebraic manifold.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root

from ._backend_contract import (
    _bound_theta,
    _diagnostic,
    _incomplete,
    _normalise_solver,
    _result_fields,
    _runtime_environment,
    _validate_solver,
)
from .backends import CompiledProblem, IncompleteResult, SimulationResult
from .errors import ContractError, DiagnosticStage, ValidationReport, contract_error
from .rates import RateDAG, evaluate as evaluate_rate, jacobian as rate_jacobian
from .reaction import state_change_matrix
from .specs import (
    ConstraintSpec,
    ConstraintStage,
    DAEInitial,
    Hardness,
    ProblemSpec,
    validate_problem,
)


def algebraic_balance(
    constraint_id: str,
    residuals: Mapping[str, RateDAG],
    *,
    hardness: Hardness | str,
    tolerance: Any = 1e-8,
    provenance: Any = "declared semi-explicit index-one algebraic system",
    scope: Any = "declared dynamic and algebraic variable axes",
) -> ConstraintSpec:
    """Declare one algebraic residual DAG per algebraic variable."""

    if not isinstance(residuals, Mapping) or not residuals:
        raise contract_error("E-SCHEMA-001", "/residuals", "a non-empty algebraic-ID to RateDAG mapping", residuals, stage="model")
    if any(not isinstance(ref, str) or not ref or not isinstance(dag, RateDAG) for ref, dag in residuals.items()):
        raise contract_error("E-SCHEMA-001", "/residuals", "non-empty algebraic IDs and pure-data RateDAG values", residuals, stage="model")
    level = Hardness(hardness)
    return ConstraintSpec(
        id=constraint_id,
        kind="algebraic_balance",
        scope=scope,
        stage=ConstraintStage.TRAJECTORY,
        requires=("algebraic", "index_one", "trajectory"),
        semantics={"residuals": residuals, "unit": "algebraic_residual"},
        tolerance=tolerance,
        provenance=provenance,
        hardness=level,
    )


@dataclass(frozen=True)
class DAEResult(SimulationResult):
    """Dynamic and algebraic trajectories on separate, explicit state axes."""

    algebraic_states: np.ndarray
    algebraic_residuals: np.ndarray
    algebraic_axis: tuple[str, ...]
    algebraic_units: tuple[str, ...]
    algebraic_axes: tuple[str, ...] = ("time", "algebraic_state")

    def __post_init__(self) -> None:
        super().__post_init__()
        for name in ("algebraic_states", "algebraic_residuals"):
            array = np.array(getattr(self, name), dtype=np.float64, copy=True)
            array.setflags(write=False)
            object.__setattr__(self, name, array)
        object.__setattr__(self, "algebraic_axis", tuple(self.algebraic_axis))
        object.__setattr__(self, "algebraic_units", tuple(self.algebraic_units))
        object.__setattr__(self, "algebraic_axes", tuple(self.algebraic_axes))
        expected = (len(self.time), len(self.algebraic_axis))
        if self.algebraic_states.shape != expected or self.algebraic_residuals.shape != expected:
            raise contract_error("E-SCHEMA-001", "/algebraic_states", f"two arrays with shape {expected}", {
                "states": self.algebraic_states.shape, "residuals": self.algebraic_residuals.shape,
            }, stage="run")


def _algebraic_order(problem: ProblemSpec) -> tuple[str, ...]:
    return tuple(
        item.id for item in problem.model.variables
        if item.role.lower() in {"algebraic", "auxiliary"}
    )


def _algebraic_spec(problem: ProblemSpec) -> ConstraintSpec:
    order = _algebraic_order(problem)
    if not order:
        raise contract_error("E-CAP-001", "/model/variables", "at least one algebraic variable", order, stage="compile")
    matches = [item for item in problem.model.constraints if item.kind == "algebraic_balance"]
    if len(matches) != 1:
        raise contract_error("E-CAP-001", "/model/constraints", "exactly one algebraic_balance block", len(matches), stage="compile")
    spec = matches[0]
    residuals = spec.semantics.get("residuals")
    if (
        not isinstance(residuals, Mapping)
        or len(residuals) != len(order)
        or set(residuals) != set(order)
        or any(not isinstance(residuals[ref], RateDAG) for ref in order)
    ):
        raise contract_error(
            "E-REF-001", "/model/constraints/algebraic_balance/residuals",
            f"exactly one RateDAG residual per algebraic variable on axis {order}", residuals, stage="compile",
        )
    return spec


def _arrays(problem: ProblemSpec, x: Any, z: Any) -> tuple[np.ndarray, np.ndarray]:
    dynamic_order = problem.model.state_order
    algebraic_order = _algebraic_order(problem)
    if isinstance(x, Mapping):
        x = [x[ref] for ref in dynamic_order]
    if isinstance(z, Mapping):
        z = [z[ref] for ref in algebraic_order]
    dynamic = np.asarray(x, dtype=float)
    algebraic = np.asarray(z, dtype=float)
    if dynamic.shape != (len(dynamic_order),) or algebraic.shape != (len(algebraic_order),):
        raise contract_error(
            "E-SCHEMA-001", "/x_and_z",
            {"x": (len(dynamic_order),), "z": (len(algebraic_order),)},
            {"x": dynamic.shape, "z": algebraic.shape}, stage="run",
        )
    if not np.all(np.isfinite(dynamic)) or not np.all(np.isfinite(algebraic)):
        raise contract_error("E-NUM-001", "/x_and_z", "finite dynamic and algebraic states", {"x": dynamic, "z": algebraic}, stage="run")
    return dynamic, algebraic


def _environment(problem: ProblemSpec, x: np.ndarray, z: np.ndarray) -> dict[str, float]:
    return dict(zip(problem.model.state_order + _algebraic_order(problem), np.concatenate((x, z))))


def _residual(problem: ProblemSpec, x: np.ndarray, z: np.ndarray, theta: Mapping[str, Any], time: float) -> np.ndarray:
    spec = _algebraic_spec(problem)
    state = _environment(problem, x, z)
    values = []
    for ref in _algebraic_order(problem):
        value = evaluate_rate(
            spec.semantics["residuals"][ref], state, theta, time=time,
            inputs=problem.inputs, context=problem.context, continuous=True,
        )
        values.append(float(value))
    result = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(result)):
        raise contract_error("E-NUM-001", "/algebraic_residual", "finite algebraic residuals", result, stage="run")
    return result


def _drift(problem: ProblemSpec, x: np.ndarray, z: np.ndarray, theta: Mapping[str, Any], time: float) -> np.ndarray:
    state = _environment(problem, x, z)
    channels = {item.id: item for item in problem.model.channels}
    propensities = []
    for ref in problem.model.channel_order:
        channel = channels[ref]
        value = float(evaluate_rate(
            channel.rate_dag, state, theta, time=time,
            inputs=problem.inputs, context=problem.context, continuous=True,
        ))
        if not math.isfinite(value) or value < 0:
            raise contract_error("E-STATE-001", f"/channels/{ref}/rate", "a finite nonnegative rate", value, stage="run")
        propensities.append(value)
    result = np.asarray(state_change_matrix(problem.model), dtype=float) @ np.asarray(propensities)
    if not np.all(np.isfinite(result)):
        raise contract_error("E-NUM-001", "/drift", "finite DAE dynamic drift", result, stage="run")
    return result


def _jacobian_z(problem: ProblemSpec, x: np.ndarray, z: np.ndarray, theta: Mapping[str, Any], time: float) -> np.ndarray:
    order = _algebraic_order(problem)
    spec = _algebraic_spec(problem)
    state = _environment(problem, x, z)
    matrix = np.zeros((len(order), len(order)), dtype=float)
    for row, ref in enumerate(order):
        dag = spec.semantics["residuals"][ref]
        declared = {node.params["name"] for node in dag.nodes if node.op == "state"}
        columns = tuple(name for name in order if name in declared)
        if not columns:
            continue
        derivatives = rate_jacobian(
            dag, state, theta, tuple(f"state:{name}" for name in columns), time=time,
            inputs=problem.inputs, context=problem.context, continuous=True,
        )
        matrix[row, [order.index(name) for name in columns]] = derivatives
    if not np.all(np.isfinite(matrix)):
        raise contract_error("E-NUM-001", "/algebraic_jacobian", "finite g_z", matrix, stage="run")
    return matrix


def algebraic_residual(
    compiled: CompiledProblem,
    x: Any,
    z: Any,
    theta: Any = None,
    t: float | None = None,
) -> np.ndarray:
    """Evaluate ``g(x,z)`` with read-only compiled parameters and inputs."""

    if not isinstance(compiled, CompiledProblem) or compiled.backend != "DAE":
        raise contract_error("E-CAP-001", "/compiled", "a compiled DAE problem", compiled, stage="run")
    dynamic, algebraic = _arrays(compiled.problem, x, z)
    parameters, _, _ = _runtime_environment(compiled, theta, None, None)
    result = _residual(
        compiled.problem, dynamic, algebraic, parameters,
        compiled.problem.time_span[0] if t is None else float(t),
    )
    result.setflags(write=False)
    return result


def _solve_algebraic(
    problem: ProblemSpec,
    x: np.ndarray,
    guess: np.ndarray,
    theta: Mapping[str, Any],
    time: float,
    tolerance: float,
) -> tuple[np.ndarray, np.ndarray]:
    def residual(z: np.ndarray) -> np.ndarray:
        try:
            return _residual(problem, x, z, theta, time)
        except ContractError:
            return np.full(len(guess), 1e6)

    solution = root(residual, guess, method="hybr")
    candidate = np.asarray(solution.x, dtype=float)
    values = residual(candidate)
    norm = float(np.linalg.norm(values, ord=np.inf))
    if not solution.success or not math.isfinite(norm) or norm > tolerance:
        raise contract_error(
            "E-NUM-001", "/algebraic_solve", f"a converged algebraic root with inf-norm <= {tolerance}",
            {"success": bool(solution.success), "message": str(solution.message), "residual_norm": norm},
            stage="run",
        )
    return candidate, values


def _branch_continuation(
    problem: ProblemSpec,
    x: np.ndarray,
    time: float,
    theta: Mapping[str, Any],
    tolerance: float,
    state: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Solve ``g(x,z)=0`` on the branch continuous with the previous solution.

    The next guess is a linear predictor built from the last two accepted
    solutions, never the original initial value, so a multi-root constraint
    cannot jump branches between steps.  Whenever that predictor differs from
    the previous solution, a second solve from the previous solution must agree;
    different roots make the branch ambiguous and stop the run.  Repeating an
    already accepted ``(time, x)`` evaluation or solving twice from an identical
    start is redundant and is avoided without weakening that ambiguity check.
    """

    previous = state.get("z")
    if (
        previous is not None and state.get("t") == float(time)
        and np.array_equal(np.asarray(state.get("x"), dtype=float), np.asarray(x, dtype=float))
    ):
        return np.asarray(previous, dtype=float), np.asarray(state["residual"], dtype=float)

    if previous is None:
        guess = np.asarray(state["z0"], dtype=float)
    else:
        guess = np.asarray(previous, dtype=float)
        earlier = state.get("prev_z")
        earlier_time = state.get("prev_t")
        current_time = state.get("t")
        if (
            earlier is not None and earlier_time is not None and current_time is not None
            and current_time > earlier_time and time > current_time
        ):
            slope = (previous - earlier) / (current_time - earlier_time)
            guess = previous + slope * (time - current_time)

    candidate, values = _solve_algebraic(problem, x, guess, theta, time, tolerance)
    if previous is not None and not np.array_equal(guess, np.asarray(previous, dtype=float)):
        alternative, _ = _solve_algebraic(problem, x, np.asarray(previous, dtype=float), theta, time, tolerance)
        scale = max(1.0, float(np.linalg.norm(candidate, ord=np.inf)))
        if float(np.linalg.norm(candidate - alternative, ord=np.inf)) > max(10.0 * tolerance, 1e-9) * scale:
            raise contract_error(
                "E-BRANCH-001", "/algebraic_solve", "one unambiguous algebraic branch",
                {"continuation": candidate.tolist(), "previous_start": alternative.tolist()},
                stage="run",
                remedy="Multiple algebraic roots are indistinguishable near the continuation path.",
            )

    state["prev_z"], state["prev_t"] = state.get("z"), state.get("t")
    state["x"] = np.asarray(x, dtype=float).copy()
    state["residual"] = np.asarray(values, dtype=float).copy()
    state["z"], state["t"] = candidate, float(time)
    return candidate, values


def validate_dae_compilation(problem: ProblemSpec, solver: Any = None) -> ValidationReport:
    """Validate DAE-specific initial consistency and the index-one Jacobian."""

    diagnostics = list(validate_problem(problem).diagnostics)
    if diagnostics:
        return ValidationReport(tuple(diagnostics))
    try:
        options = _normalise_solver("DAE", problem, solver)
        diagnostics.extend(_validate_solver("DAE", options))
        _algebraic_spec(problem)
        if not isinstance(problem.initial, DAEInitial):
            raise contract_error("E-CAP-001", "/initial", "DAEInitial(x0,z0)", type(problem.initial).__name__, stage="compile")
        if problem.scheduled_events:
            raise contract_error("E-CAP-001", "/scheduled_events", "an event-free index-one DAE slice", len(problem.scheduled_events), stage="compile")
        x, z = _arrays(problem, problem.initial.x0, problem.initial.z0)
        theta = _bound_theta(problem)
        t0 = float(problem.time_span[0])
        residual = _residual(problem, x, z, theta, t0)
        tolerance = float(_algebraic_spec(problem).tolerance)
        norm = float(np.linalg.norm(residual, ord=np.inf))
        if norm > tolerance:
            raise contract_error(
                "E-STATE-001", "/initial/z0", f"consistent g(x0,z0) with inf-norm <= {tolerance}", norm,
                stage="compile", remedy="Supply a consistent algebraic initial value; no silent projection is performed.",
            )
        jacobian = _jacobian_z(problem, x, z, theta, t0)
        if np.linalg.matrix_rank(jacobian) != len(z):
            raise contract_error("E-CAP-001", "/model/constraints/algebraic_balance", "a nonsingular initial g_z for index one", jacobian, stage="compile")
        _drift(problem, x, z, theta, t0)
    except ContractError as exc:
        diagnostics.extend(exc.report.diagnostics)
    except (TypeError, ValueError, KeyError, np.linalg.LinAlgError) as exc:
        diagnostics.append(_diagnostic("E-CAP-001", "/dae", "a valid semi-explicit index-one DAE", str(exc)))
    return ValidationReport(tuple(diagnostics))


def simulate_dae(compiled: CompiledProblem, metadata: Mapping[str, Any]) -> DAEResult | IncompleteResult:
    """Integrate dynamic states while solving ``g(x,z)=0`` at every evaluation."""

    from .mechanism import declared, require_simulation
    if declared(compiled.problem.model):
        require_simulation(compiled.problem)
    problem = compiled.problem
    x0, z0 = _arrays(problem, problem.initial.x0, problem.initial.z0)
    theta = _bound_theta(problem)
    tolerance = float(_algebraic_spec(problem).tolerance)
    options = compiled.solver
    kwargs = {"method": options["method"], "rtol": options["rtol"], "atol": options["atol"]}
    if options["max_step"] is not None:
        kwargs["max_step"] = options["max_step"]

    continuation: dict[str, Any] = {"z": None, "prev_z": None, "t": None, "prev_t": None, "z0": z0}

    def rhs(time: float, x: np.ndarray) -> np.ndarray:
        z, _ = _branch_continuation(
            problem, np.asarray(x, dtype=float), float(time), theta, tolerance, continuation,
        )
        return _drift(problem, np.asarray(x, dtype=float), z, theta, time)

    try:
        solution = solve_ivp(
            rhs, tuple(float(item) for item in problem.time_span), x0,
            t_eval=np.asarray(compiled.output_grid, dtype=float), **kwargs,
        )
        if not solution.success:
            diagnostic = _diagnostic("E-NUM-001", "/solve_ivp", "successful DAE integration", solution.message, stage=DiagnosticStage.RUN)
            return _incomplete(compiled, (), np.empty((0, len(x0))), (), (diagnostic,), metadata, solution.message)
        states = np.asarray(solution.y.T, dtype=float)
        algebraic = []
        residuals = []
        for time, x in zip(solution.t, states):
            z, residual = _branch_continuation(
                problem, x, float(time), theta, tolerance, continuation,
            )
            algebraic.append(z)
            residuals.append(residual)
        order = _algebraic_order(problem)
        variables = {item.id: item for item in problem.model.variables}
        return DAEResult(
            kind="dae_trajectory",
            time=np.asarray(solution.t), states=states, axes=("time", "state"),
            algebraic_states=np.asarray(algebraic), algebraic_residuals=np.asarray(residuals),
            algebraic_axis=order, algebraic_units=tuple(variables[ref].unit for ref in order),
            event_log=(), diagnostics=(), **_result_fields(compiled, metadata),
        )
    except ContractError as exc:
        return _incomplete(
            compiled, (), np.empty((0, len(x0))), (), exc.report.diagnostics, metadata, str(exc),
        )


__all__ = [
    "DAEResult", "algebraic_balance", "algebraic_residual", "simulate_dae",
    "validate_dae_compilation",
]
