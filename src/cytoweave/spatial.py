"""One-dimensional cell-centred finite-volume reaction--diffusion backend.

The spatial diffusion coefficients in ``problem.boundary['diffusion']`` are
physical PDE diffusivities.  They are distinct from the unit-time stochastic
quadratic variation ``G @ G.T``.  Local reactions are evaluated pointwise by
the same reaction core as the ODE backend.  Only explicit uniform 1-D grids and
Dirichlet, Neumann, Robin, or periodic boundaries are supported.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import numbers
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp

from ._backend_contract import (
    _bound_theta,
    _diagnostic,
    _normalise_solver,
    _result_fields,
    _runtime_environment,
    _validate_solver,
)
from ._numeric import float_or_none, representable_scalar_or_array, representable_float
from .backends import CompiledProblem, IncompleteResult, SimulationResult
from .errors import ContractError, DiagnosticStage, FrozenMap, ValidationReport, contract_error, freeze_value
from .reaction import reaction_drift
from .specs import FieldInitial, ProblemSpec, validate_problem


@dataclass(frozen=True)
class RDResult(SimulationResult):
    """A field with axes ``[time, space, state]`` and explicit flux accounting."""

    space: np.ndarray
    space_unit: str
    integration_weights: np.ndarray
    boundary_axis: tuple[str, ...]
    boundary_conditions: Mapping[str, Any]
    boundary_fluxes: np.ndarray
    mass: np.ndarray
    mass_rate: np.ndarray
    reaction_mass_rate: np.ndarray
    mass_balance_residual: np.ndarray
    spatial_diffusion: np.ndarray
    discretization: Mapping[str, Any]

    def __post_init__(self) -> None:
        super().__post_init__()
        for name in (
            "space", "integration_weights", "boundary_fluxes", "mass", "mass_rate",
            "reaction_mass_rate", "mass_balance_residual", "spatial_diffusion",
        ):
            array = np.array(getattr(self, name), dtype=np.float64, copy=True)
            array.setflags(write=False)
            object.__setattr__(self, name, array)
        object.__setattr__(self, "boundary_axis", tuple(self.boundary_axis))
        object.__setattr__(self, "boundary_conditions", freeze_value(self.boundary_conditions))
        object.__setattr__(self, "discretization", freeze_value(self.discretization))
        expected = (len(self.time), len(self.space), len(self.state_axis))
        if self.states.shape != expected or self.axes != ("time", "space", "state"):
            raise contract_error("E-SCHEMA-001", "/states", f"field shape {expected} and named axes", self.states.shape, stage="run")
        if self.mass.shape != (len(self.time), len(self.state_axis)):
            raise contract_error("E-SCHEMA-001", "/mass", "shape [time,state]", self.mass.shape, stage="run")

    @property
    def field(self) -> np.ndarray:
        return self.states


@dataclass(frozen=True)
class FieldEvaluation:
    rate: np.ndarray
    reaction_rate: np.ndarray
    boundary_fluxes: np.ndarray
    mass_balance_residual: np.ndarray


def _grid(problem: ProblemSpec) -> tuple[np.ndarray, str, np.ndarray]:
    if not isinstance(problem.initial, FieldInitial):
        raise contract_error("E-CAP-001", "/initial", "FieldInitial(values,grid)", type(problem.initial).__name__, stage="compile")
    declaration = problem.initial.grid
    if not isinstance(declaration, Mapping):
        raise contract_error("E-SPACE-001", "/initial/grid", "{'coordinates': 1-D cell centres, 'unit': length unit}", declaration, stage="compile")
    raw_coordinates = declaration.get("coordinates")
    # A float-unrepresentable cell centre (e.g. 10**400) must be reported here;
    # NaN/Inf keep the existing finite-grid diagnostic below.
    if not np.all(representable_scalar_or_array(raw_coordinates, allow_non_finite=True)):
        raise contract_error("E-SPACE-001", "/initial/grid/coordinates", "at least three finite 1-D cell centres", raw_coordinates, stage="compile")
    coordinates = np.asarray(raw_coordinates, dtype=float)
    unit = declaration.get("unit")
    if coordinates.ndim != 1 or len(coordinates) < 3 or not np.all(np.isfinite(coordinates)):
        raise contract_error("E-SPACE-001", "/initial/grid/coordinates", "at least three finite 1-D cell centres", coordinates, stage="compile")
    steps = np.diff(coordinates)
    if np.any(steps <= 0) or not np.allclose(steps, steps[0], rtol=1e-10, atol=1e-12):
        raise contract_error("E-SPACE-001", "/initial/grid/coordinates", "a strictly increasing uniform grid", coordinates, stage="compile")
    if not isinstance(unit, str) or not unit:
        raise contract_error("E-UNIT-001", "/initial/grid/unit", "a non-empty explicit length unit", unit, stage="compile")
    weights = np.full(len(coordinates), float(steps[0]), dtype=float)
    return coordinates, unit, weights


def _field(problem: ProblemSpec, values: Any) -> np.ndarray:
    order = problem.model.state_order
    expected = (len(_grid(problem)[0]), len(order))
    # A float-unrepresentable field value (e.g. 10**400) must be reported here;
    # NaN/Inf keep the existing E-SPACE-001 finite-field diagnostic below.
    if isinstance(values, Mapping):
        try:
            raw_columns = [values[ref] for ref in order]
        except KeyError as exc:
            raise contract_error("E-SCHEMA-001", "/field", "one space vector per declared state", values, stage="run") from exc
        if not all(
            np.all(representable_scalar_or_array(column, allow_non_finite=True))
            for column in raw_columns
        ):
            raise contract_error("E-SPACE-001", "/field", f"a finite field with shape {expected}", values, stage="run")
        try:
            array = np.stack([np.asarray(column, dtype=float) for column in raw_columns], axis=-1)
        except ValueError as exc:
            raise contract_error("E-SCHEMA-001", "/field", "one space vector per declared state", values, stage="run") from exc
    else:
        if not np.all(representable_scalar_or_array(values, allow_non_finite=True)):
            raise contract_error("E-SPACE-001", "/field", f"a finite field with shape {expected}", values, stage="run")
        array = np.asarray(values, dtype=float)
        if array.ndim == 1 and len(order) == 1:
            array = array[:, None]
    if array.shape != expected or not np.all(np.isfinite(array)):
        raise contract_error("E-SPACE-001", "/field", f"a finite field with shape {expected}", array.shape, stage="run")
    return array


def _boundary(problem: ProblemSpec) -> Mapping[str, Any]:
    boundary = problem.boundary
    if not isinstance(boundary, Mapping):
        raise contract_error("E-SPACE-001", "/boundary", "explicit diffusion and left/right boundary declarations", boundary, stage="compile")
    required = {"left", "right", "diffusion"}
    if not required <= set(boundary):
        raise contract_error("E-SPACE-001", "/boundary", f"missing keys among {sorted(required)}", sorted(boundary), stage="compile")
    return boundary


def _diffusion(problem: ProblemSpec) -> np.ndarray:
    declared = _boundary(problem).get("diffusion")
    order = problem.model.state_order
    # A float-unrepresentable diffusivity (e.g. 10**400) must be reported at
    # E-UNIT-002 instead of leaking ``float()``/``np.asarray(dtype=float)``.
    if isinstance(declared, numbers.Real) and not isinstance(declared, bool):
        if not np.all(representable_scalar_or_array(declared, allow_non_finite=True)):
            raise contract_error("E-UNIT-002", "/boundary/diffusion", "finite positive spatial diffusivities in length^2/time", declared, stage="compile")
        values = np.full(len(order), float(declared))
    elif isinstance(declared, Mapping):
        try:
            raw_values = [declared[ref] for ref in order]
        except KeyError as exc:
            raise contract_error("E-REF-001", "/boundary/diffusion", "one positive diffusivity per state", declared, stage="compile") from exc
        if not np.all(representable_scalar_or_array(raw_values, allow_non_finite=True)):
            raise contract_error("E-UNIT-002", "/boundary/diffusion", "finite positive spatial diffusivities in length^2/time", declared, stage="compile")
        try:
            values = np.asarray(raw_values, dtype=float)
        except (TypeError, ValueError) as exc:
            raise contract_error("E-REF-001", "/boundary/diffusion", "one positive diffusivity per state", declared, stage="compile") from exc
    else:
        if not np.all(representable_scalar_or_array(declared, allow_non_finite=True)):
            raise contract_error("E-UNIT-002", "/boundary/diffusion", "finite positive spatial diffusivities in length^2/time", declared, stage="compile")
        values = np.asarray(declared, dtype=float)
    if values.shape != (len(order),) or not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise contract_error("E-UNIT-002", "/boundary/diffusion", "finite positive spatial diffusivities in length^2/time", declared, stage="compile")
    return values


def _periodic(problem: ProblemSpec) -> bool:
    boundary = _boundary(problem)
    kinds = (boundary["left"].get("kind"), boundary["right"].get("kind"))
    if any(kind == "periodic" for kind in kinds):
        if kinds != ("periodic", "periodic"):
            raise contract_error("E-SPACE-001", "/boundary", "periodic declarations on both paired ends", kinds, stage="compile")
        return True
    return False


def _check_condition(condition: Any, path: str) -> None:
    if not isinstance(condition, Mapping) or condition.get("kind") not in {"dirichlet", "neumann", "robin", "periodic"}:
        raise contract_error("E-SPACE-001", path, "Dirichlet, Neumann, Robin, or periodic mapping", condition, stage="compile")
    kind = condition["kind"]
    if kind in {"dirichlet", "neumann"}:
        value = condition.get("value")
        if representable_float(value) is None:
            raise contract_error("E-SCHEMA-001", path + "/value", "one finite scalar boundary value per state in this slice", value, stage="compile")
    if kind == "robin":
        robin_coefficients: dict[str, float] = {}
        for key in ("h", "external"):
            value = condition.get(key)
            number = representable_float(value)
            if number is None:
                raise contract_error("E-SCHEMA-001", path + "/" + key, "a finite scalar Robin coefficient/external value", value, stage="compile")
            robin_coefficients[key] = number
        if robin_coefficients["h"] < 0:
            raise contract_error("E-NUM-001", path + "/h", "a nonnegative Robin transfer coefficient", condition["h"], stage="compile")


def validate_rd_compilation(problem: ProblemSpec, solver: Any = None) -> ValidationReport:
    diagnostics = list(validate_problem(problem).diagnostics)
    if diagnostics:
        return ValidationReport(tuple(diagnostics))
    try:
        options = _normalise_solver("RD_PDE", problem, solver)
        diagnostics.extend(_validate_solver("RD_PDE", options))
        if problem.scheduled_events:
            raise contract_error("E-CAP-001", "/scheduled_events", "an event-free finite-volume RD slice", len(problem.scheduled_events), stage="compile")
        if any(getattr(channel, "delay", None) is not None for channel in problem.model.channels):
            raise contract_error("E-CAP-001", "/model/channels", "instantaneous local reactions in RD_PDE", "delayed channel", stage="compile")
        coordinates, _, _ = _grid(problem)
        initial = _field(problem, problem.initial.values)
        diffusion = _diffusion(problem)
        boundary = _boundary(problem)
        _periodic(problem)
        if not _periodic(problem):
            _check_condition(boundary["left"], "/boundary/left")
            _check_condition(boundary["right"], "/boundary/right")
        theta = _bound_theta(problem)
        if problem.model.channels:
            for value in (initial[0], initial[-1]):
                rate = reaction_drift(
                    problem.model, value, theta, problem.time_span[0],
                    context=problem.context, u=problem.inputs, continuous=True,
                )
                if np.asarray(rate).shape != (len(problem.model.state_order),):
                    raise contract_error("E-SCHEMA-001", "/reaction_drift", "one local rate per field state", np.asarray(rate).shape, stage="compile")
        if not np.all(np.isfinite(diffusion)) or len(coordinates) != len(initial):
            raise contract_error("E-SPACE-001", "/spatial_discretization", "matching grid, field and diffusivity", None, stage="compile")
    except ContractError as exc:
        diagnostics.extend(exc.report.diagnostics)
    except (TypeError, ValueError, KeyError, AttributeError) as exc:
        diagnostics.append(_diagnostic("E-CAP-001", "/RD_PDE", "a valid explicit finite-volume problem", str(exc)))
    return ValidationReport(tuple(diagnostics))


def _ghost_and_flux(
    field: np.ndarray,
    side: str,
    condition: Mapping[str, Any],
    diffusion: np.ndarray,
    dx: float,
) -> tuple[np.ndarray, np.ndarray]:
    edge = field[0] if side == "left" else field[-1]
    kind = condition["kind"]
    if kind == "dirichlet":
        value = float(condition["value"])
        ghost = 2.0 * value - edge
        flux = 2.0 * diffusion * (edge - value) / dx
    elif kind == "neumann":
        # value is the outward normal derivative q=du/dn; outward diffusive
        # flux is -D*q.  The same sign convention is used at both ends.
        q = float(condition["value"])
        ghost = edge + dx * q
        flux = -diffusion * q
    else:
        h = float(condition["h"])
        external = float(condition["external"])
        ratio = diffusion / dx
        ghost = ((ratio - h / 2.0) * edge + h * external) / (ratio + h / 2.0)
        flux = h * ((edge + ghost) / 2.0 - external)
    return ghost, flux


def _evaluate(compiled: CompiledProblem, values: Any, time: float) -> FieldEvaluation:
    problem = compiled.problem
    field = _field(problem, values)
    coordinates, _, weights = _grid(problem)
    dx = float(coordinates[1] - coordinates[0])
    diffusion = _diffusion(problem)
    theta, context, inputs = _runtime_environment(compiled, None, None, None)
    if not problem.model.channels:
        reaction = np.zeros_like(field)
    else:
        reaction = np.stack([
            np.asarray(reaction_drift(
                problem.model, point, theta, float(time), context=context, u=inputs, continuous=True,
            ), dtype=float)
            for point in field
        ])
    if reaction.shape != field.shape or not np.all(np.isfinite(reaction)):
        raise contract_error("E-NUM-001", "/local_reaction", "a finite reaction rate on every grid point", reaction.shape, stage="run")
    laplacian = np.empty_like(field)
    if _periodic(problem):
        laplacian = (np.roll(field, -1, axis=0) - 2.0 * field + np.roll(field, 1, axis=0)) / dx**2
        fluxes = np.empty((0, len(problem.model.state_order)), dtype=float)
    else:
        left_ghost, left_flux = _ghost_and_flux(field, "left", problem.boundary["left"], diffusion, dx)
        right_ghost, right_flux = _ghost_and_flux(field, "right", problem.boundary["right"], diffusion, dx)
        laplacian[1:-1] = (field[2:] - 2.0 * field[1:-1] + field[:-2]) / dx**2
        laplacian[0] = (field[1] - 2.0 * field[0] + left_ghost) / dx**2
        laplacian[-1] = (right_ghost - 2.0 * field[-1] + field[-2]) / dx**2
        fluxes = np.stack((left_flux, right_flux), axis=0)
    rate = reaction + laplacian * diffusion[None, :]
    total_mass_rate = weights @ rate
    reaction_mass_rate = weights @ reaction
    residual = total_mass_rate - reaction_mass_rate + np.sum(fluxes, axis=0)
    return FieldEvaluation(rate, reaction, fluxes, residual)


def _runtime_time(t: Any) -> float:
    """Convert one user-supplied evaluation time through the legacy ``float()`` whitelist.

    ``float(10**400)`` raises ``OverflowError``; report it as the same
    ``E-NUM-001`` diagnostic the reaction core uses for ``/t``.
    """

    number = float_or_none(t)
    if number is None:
        raise contract_error("E-NUM-001", "/t", "a finite real scalar", t, stage="run")
    return number


def field_evolution(
    compiled: CompiledProblem,
    field: Any,
    grid: Any = None,
    boundary: Any = None,
    theta: Any = None,
    t: float | None = None,
) -> np.ndarray:
    """Evaluate local reaction plus physical spatial diffusion on a fixed grid."""

    if not isinstance(compiled, CompiledProblem) or compiled.backend != "RD_PDE":
        raise contract_error("E-CAP-001", "/compiled", "a compiled RD_PDE problem", compiled, stage="run")
    if grid is not None and grid != compiled.problem.initial.grid:
        raise contract_error("E-REF-001", "/grid", "the exact compiled grid", grid, stage="run")
    if boundary is not None and boundary != compiled.problem.boundary:
        raise contract_error("E-REF-001", "/boundary", "the exact compiled boundary", boundary, stage="run")
    _runtime_environment(compiled, theta, None, None)
    time = compiled.problem.time_span[0] if t is None else _runtime_time(t)
    result = np.array(_evaluate(compiled, field, time).rate, copy=True)
    result.setflags(write=False)
    return result


def boundary_residual(compiled: CompiledProblem, field: Any, t: float | None = None) -> np.ndarray:
    """Return discrete total-mass balance residuals, one per field state.

    ``dM/dt - reaction_mass_rate + sum(outward_flux) = 0``.  Periodic boundaries
    have a paired-periodic mass balance, not an invented zero outer flux.
    """

    time = compiled.problem.time_span[0] if t is None else _runtime_time(t)
    result = np.array(_evaluate(compiled, field, time).mass_balance_residual, copy=True)
    result.setflags(write=False)
    return result


def _incomplete_rd(compiled: CompiledProblem, times: Sequence[float], states: Any, diagnostics: Any, reason: str) -> IncompleteResult:
    return IncompleteResult(
        kind="incomplete", time=np.asarray(times), states=np.asarray(states),
        axes=("time", "space", "state"), event_log=(), diagnostics=tuple(diagnostics),
        reason=reason, **_result_fields(compiled, {"ensemble": False, "member_id": None, "substream": "root"}),
    )


def simulate_rd(compiled: CompiledProblem, metadata: Mapping[str, Any]) -> RDResult | IncompleteResult:
    from .mechanism import declared, require_simulation
    if declared(compiled.problem.model):
        require_simulation(compiled.problem)
    problem = compiled.problem
    coordinates, unit, weights = _grid(problem)
    initial = _field(problem, problem.initial.values)
    n_space, n_state = initial.shape
    options = compiled.solver
    kwargs = {"method": options["method"], "rtol": options["rtol"], "atol": options["atol"]}
    if options["max_step"] is not None:
        kwargs["max_step"] = options["max_step"]

    def rhs(time: float, flat: np.ndarray) -> np.ndarray:
        return _evaluate(compiled, flat.reshape(n_space, n_state), time).rate.ravel()

    try:
        solution = solve_ivp(
            rhs, tuple(float(item) for item in problem.time_span), initial.ravel(),
            t_eval=np.asarray(compiled.output_grid, dtype=float), **kwargs,
        )
        if not solution.success:
            diagnostic = _diagnostic("E-NUM-001", "/solve_ivp", "successful RD integration", solution.message, stage=DiagnosticStage.RUN)
            return _incomplete_rd(compiled, (), np.empty((0, n_space, n_state)), (diagnostic,), solution.message)
        states = np.asarray(solution.y.T.reshape(len(solution.t), n_space, n_state), dtype=float)
        evaluations = [_evaluate(compiled, state, float(time)) for time, state in zip(solution.t, states)]
        fluxes = [item.boundary_fluxes for item in evaluations]
        boundary_axis = () if _periodic(problem) else ("left", "right")
        flux_array = np.stack(fluxes) if not _periodic(problem) else np.empty((len(states), 0, n_state))
        mass = np.einsum("s,tsn->tn", weights, states)
        mass_rate = np.stack([weights @ item.rate for item in evaluations])
        reaction_mass_rate = np.stack([weights @ item.reaction_rate for item in evaluations])
        residual = np.stack([item.mass_balance_residual for item in evaluations])
        return RDResult(
            kind="field", time=np.asarray(solution.t), states=states,
            axes=("time", "space", "state"), event_log=(), diagnostics=(),
            space=coordinates, space_unit=unit, integration_weights=weights,
            boundary_axis=boundary_axis, boundary_conditions=problem.boundary,
            boundary_fluxes=flux_array, mass=mass, mass_rate=mass_rate,
            reaction_mass_rate=reaction_mass_rate, mass_balance_residual=residual,
            spatial_diffusion=_diffusion(problem),
            discretization={
                "scheme": "cell_centred_finite_volume_1d",
                "grid": "uniform cell centres with dx integration weights",
                "flux_sign": "positive outward; periodic ends are paired and have no outer-boundary axis",
                "reaction": "shared reaction core evaluated independently at each cell",
                "spatial_diffusion_semantics": "PDE length^2/time; not stochastic G@G.T",
            },
            **_result_fields(compiled, metadata),
        )
    except ContractError as exc:
        return _incomplete_rd(compiled, (), np.empty((0, n_space, n_state)), exc.report.diagnostics, str(exc))


__all__ = [
    "FieldEvaluation", "RDResult", "boundary_residual", "field_evolution",
    "simulate_rd", "validate_rd_compilation",
]
