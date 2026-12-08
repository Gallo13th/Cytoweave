"""Local qualitative analysis for autonomous continuous ODE problems.

Root searches are indexed by their supplied initial guesses.  A missing root is
not evidence of absence or uniqueness.  Stability is only the local linear ODE
classification; delayed characteristic equations and bifurcation continuation
are deliberately outside this first stage-C slice.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from scipy.optimize import root

from ._backend_contract import (
    _bound_theta,
    _normalized_theta,
    _same_mapping,
    _state_domain_error,
    _state_vector,
    _time_varying_input,
)
from ._numeric import readonly_array, representable_array, representable_float
from .backends import CompiledProblem, drift, drift_jacobian
from .errors import FrozenMap, contract_error, freeze_value


@dataclass(frozen=True)
class Equilibrium:
    """One converged root, not a claim that no other equilibrium exists."""

    values: np.ndarray
    state_axis: tuple[str, ...]
    residual: np.ndarray
    residual_norm: float
    source_guess: np.ndarray
    parameters: Mapping[str, Any]
    compiled_digest: str
    model_digest: str
    problem_digest: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", readonly_array(self.values, np.float64))
        object.__setattr__(self, "residual", readonly_array(self.residual, np.float64))
        object.__setattr__(self, "source_guess", readonly_array(self.source_guess, np.float64))
        object.__setattr__(self, "state_axis", tuple(self.state_axis))
        object.__setattr__(self, "parameters", freeze_value(self.parameters))

    @property
    def x(self) -> np.ndarray:
        return self.values


@dataclass(frozen=True)
class EquilibriumSet:
    """Deduplicated converged roots plus every root-solver attempt."""

    equilibria: tuple[Equilibrium, ...]
    attempts: tuple[Any, ...]
    residual_atol: float
    merge_atol: float
    compiled_digest: str
    model_digest: str
    problem_digest: str
    scope: str
    disabled_claims: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "equilibria", tuple(self.equilibria))
        object.__setattr__(self, "attempts", tuple(freeze_value(item) for item in self.attempts))
        object.__setattr__(self, "disabled_claims", tuple(self.disabled_claims))

    def __iter__(self):
        return iter(self.equilibria)

    def __len__(self) -> int:
        return len(self.equilibria)


@dataclass(frozen=True)
class StabilityReport:
    """Local eigenvalue classification with an explicit unresolved branch."""

    equilibrium: Equilibrium
    jacobian: np.ndarray
    eigenvalues: np.ndarray
    max_real_part: float
    spectral_atol: float
    classification: str
    hyperbolic: bool
    compiled_digest: str
    scope: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "jacobian", readonly_array(self.jacobian, np.float64))
        object.__setattr__(self, "eigenvalues", readonly_array(self.eigenvalues, np.complex128))
        if self.classification not in {"stable", "unstable", "undetermined"}:
            raise ValueError("invalid stability classification")

    @property
    def status(self) -> str:
        return self.classification


def _positive_tolerance(value: Any, path: str) -> float:
    number = representable_float(value)
    if number is None or number <= 0:
        raise contract_error("E-NUM-001", path, "a finite positive tolerance", value, stage="run")
    return number


def _parameters(compiled: CompiledProblem, supplied: Any) -> Mapping[str, Any]:
    bound = _bound_theta(compiled.problem)
    if supplied is not None and (
        not isinstance(supplied, Mapping)
        or not _same_mapping(_normalized_theta(compiled.problem, supplied), bound)
    ):
        raise contract_error(
            "E-REF-001", "/parameters", "the exact immutable compiled parameter bindings", supplied,
            stage="run", remedy="Derive and compile a new ProblemSpec for another parameter slice.",
        )
    return bound


def _autonomous_ode(compiled: Any) -> CompiledProblem:
    if not isinstance(compiled, CompiledProblem):
        raise contract_error("E-SCHEMA-001", "/compiled", "CompiledProblem", type(compiled).__name__, stage="run")
    if compiled.backend != "ODE":
        raise contract_error(
            "E-CAP-001", "/backend", "an autonomous ODE in the first qualitative-analysis slice",
            compiled.backend, stage="run",
            remedy="DDE spectra, DAE equilibria and stochastic stability are not implemented.",
        )
    problem = compiled.problem
    if problem.scheduled_events:
        raise contract_error(
            "E-CAP-001", "/scheduled_events", "an event-free autonomous ODE",
            len(problem.scheduled_events), stage="run",
        )
    for channel in problem.model.channels:
        dag = getattr(channel, "rate_dag", None)
        if dag is not None and any(node.op == "time" for node in dag.nodes):
            raise contract_error(
                "E-CAP-001", "/model/channels", "autonomous rate DAGs without time nodes",
                channel.id, stage="run",
            )
        if dag is not None:
            for node in dag.nodes:
                if node.op == "input" and _time_varying_input(problem.inputs.get(node.params["name"])):
                    raise contract_error(
                        "E-CAP-001", "/inputs", "time-independent inputs for autonomous analysis",
                        node.params["name"], stage="run",
                    )
    return compiled


def _equilibrium_argument(compiled: CompiledProblem, equilibrium: Any) -> Equilibrium:
    if not isinstance(equilibrium, Equilibrium):
        raise contract_error("E-SCHEMA-001", "/equilibrium", "Equilibrium returned by equilibria", type(equilibrium).__name__, stage="run")
    if equilibrium.compiled_digest != compiled.digest:
        raise contract_error(
            "E-REF-001", "/equilibrium/compiled_digest", compiled.digest,
            equilibrium.compiled_digest, stage="run",
        )
    return equilibrium


def equilibria(
    compiled: CompiledProblem,
    parameter_slice: Mapping[str, Any] | None,
    initial_guesses: Any,
    *,
    residual_atol: float = 1e-9,
    merge_atol: float = 1e-7,
) -> EquilibriumSet:
    """Find and deduplicate ODE roots reached from explicit initial guesses.

    Both tolerances are absolute and preregistered by the caller.  Failed or
    out-of-domain solver attempts remain in ``attempts`` and never become roots.
    """

    compiled = _autonomous_ode(compiled)
    parameters = _parameters(compiled, parameter_slice)
    residual_atol = _positive_tolerance(residual_atol, "/residual_atol")
    merge_atol = _positive_tolerance(merge_atol, "/merge_atol")
    if isinstance(initial_guesses, Mapping):
        supplied = (initial_guesses,)
    else:
        if isinstance(initial_guesses, (str, bytes, bytearray)):
            raise contract_error("E-SCHEMA-001", "/initial_guesses", "a non-empty iterable of states", initial_guesses, stage="run")
        supplied = tuple(initial_guesses)
    if not supplied:
        raise contract_error("E-SCHEMA-001", "/initial_guesses", "at least one initial state", supplied, stage="run")

    def residual(values: np.ndarray) -> np.ndarray:
        try:
            return np.asarray(drift(compiled, values, compiled.problem.time_span[0], theta=parameters), dtype=float)
        except Exception as exc:
            # A root solver may probe outside the declared domain.  Such probes
            # receive a finite penalty and can never be accepted as roots.
            if exc.__class__.__name__ != "ContractError":
                raise
            return np.full(len(compiled.problem.model.state_order), 1e6)

    def jacobian(values: np.ndarray) -> np.ndarray:
        try:
            return np.asarray(drift_jacobian(compiled, values, compiled.problem.time_span[0], theta=parameters), dtype=float)
        except Exception as exc:
            if exc.__class__.__name__ != "ContractError":
                raise
            return np.zeros((len(values), len(values)))

    roots: list[Equilibrium] = []
    attempts: list[dict[str, Any]] = []
    for index, guess_value in enumerate(supplied):
        if isinstance(guess_value, Mapping):
            guess_value = [guess_value[name] for name in compiled.problem.model.state_order]
        guess = _state_vector(compiled, guess_value)
        solution = root(residual, guess, jac=jacobian, method="hybr")
        candidate = np.asarray(solution.x, dtype=float)
        residual_value = residual(candidate)
        norm = float(np.linalg.norm(residual_value, ord=np.inf))
        domain_error = _state_domain_error(compiled.problem.model, candidate, discrete=False)
        accepted = bool(solution.success) and math.isfinite(norm) and norm <= residual_atol and domain_error is None
        attempts.append({
            "index": index,
            "initial_guess": tuple(float(item) for item in guess),
            "success": accepted,
            "solver_success": bool(solution.success),
            "solver_message": str(solution.message),
            "residual_norm": norm,
            "domain_error": domain_error,
        })
        if not accepted:
            continue
        duplicate = next((item for item in roots if np.allclose(item.values, candidate, rtol=0.0, atol=merge_atol)), None)
        if duplicate is not None:
            continue
        roots.append(Equilibrium(
            values=candidate,
            state_axis=tuple(compiled.problem.model.state_order),
            residual=residual_value,
            residual_norm=norm,
            source_guess=guess,
            parameters=parameters,
            compiled_digest=compiled.digest,
            model_digest=compiled.model_digest,
            problem_digest=compiled.problem_digest,
        ))
    roots.sort(key=lambda item: tuple(float(value) for value in item.values))
    return EquilibriumSet(
        equilibria=tuple(roots), attempts=tuple(attempts),
        residual_atol=residual_atol, merge_atol=merge_atol,
        compiled_digest=compiled.digest, model_digest=compiled.model_digest,
        problem_digest=compiled.problem_digest,
        scope="Converged autonomous-ODE roots reached from the supplied initial guesses, deduplicated by absolute tolerance.",
        disabled_claims=(
            "No completeness or uniqueness claim follows from roots not reached by the supplied guesses.",
            "Local roots do not identify a bifurcation branch or its parameter range.",
        ),
    )


def jacobian_at(
    compiled: CompiledProblem,
    equilibrium: Equilibrium,
    parameters: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Return the analytic state Jacobian at a matching ODE equilibrium."""

    compiled = _autonomous_ode(compiled)
    point = _equilibrium_argument(compiled, equilibrium)
    bound = _parameters(compiled, parameters)
    result = np.asarray(drift_jacobian(
        compiled, point.values, compiled.problem.time_span[0], theta=bound,
    ), dtype=float)
    result.setflags(write=False)
    return result


def stability(
    compiled: CompiledProblem,
    equilibrium: Equilibrium,
    parameters: Mapping[str, Any] | None = None,
    *,
    spectral_atol: float = 1e-9,
) -> StabilityReport:
    """Classify a hyperbolic local ODE equilibrium; zero-real-part is unresolved."""

    compiled = _autonomous_ode(compiled)
    point = _equilibrium_argument(compiled, equilibrium)
    spectral_atol = _positive_tolerance(spectral_atol, "/spectral_atol")
    matrix = jacobian_at(compiled, point, parameters)
    eigenvalues = np.linalg.eigvals(matrix)
    if not np.all(np.isfinite(eigenvalues)):
        raise contract_error("E-NUM-001", "/eigenvalues", "a finite ODE spectrum", eigenvalues, stage="run")
    maximum = float(np.max(eigenvalues.real))
    hyperbolic = bool(np.all(np.abs(eigenvalues.real) > spectral_atol))
    if not hyperbolic:
        classification = "undetermined"
    elif maximum < 0.0:
        classification = "stable"
    else:
        classification = "unstable"
    return StabilityReport(
        equilibrium=point, jacobian=matrix, eigenvalues=eigenvalues,
        max_real_part=maximum, spectral_atol=spectral_atol,
        classification=classification, hyperbolic=hyperbolic,
        compiled_digest=compiled.digest,
        scope="Local linear autonomous-ODE stability; undetermined near zero real part, with no delayed-spectrum or global-stability claim.",
    )


@dataclass(frozen=True)
class BifurcationPoint:
    """All roots reached at one explicitly supplied parameter value."""

    parameter_id: str
    parameter_value: float
    root_set: EquilibriumSet
    stability_reports: tuple[StabilityReport, ...]
    signature: Mapping[str, int]
    compiled_digest: str
    problem_digest: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "stability_reports", tuple(self.stability_reports))
        object.__setattr__(self, "signature", FrozenMap(self.signature))

    @property
    def equilibria(self) -> tuple[Equilibrium, ...]:
        return self.root_set.equilibria

    @property
    def attempts(self) -> tuple[Any, ...]:
        return self.root_set.attempts


@dataclass(frozen=True)
class ChangeInterval:
    """A bracket between adjacent grid points, never an exact bifurcation point."""

    parameter_id: str
    lower: float
    upper: float
    left_signature: Mapping[str, int]
    right_signature: Mapping[str, int]
    kind: str = "root_count_or_local_stability_signature_change"

    def __post_init__(self) -> None:
        object.__setattr__(self, "left_signature", FrozenMap(self.left_signature))
        object.__setattr__(self, "right_signature", FrozenMap(self.right_signature))


@dataclass(frozen=True)
class BifurcationScan:
    """Finite-grid root continuation with explicit non-completeness limits."""

    parameter_id: str
    parameter_values: np.ndarray
    points: tuple[BifurcationPoint, ...]
    change_intervals: tuple[ChangeInterval, ...]
    input_problem_digest: str
    input_compiled_digest: str
    scope: str
    disabled_claims: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "parameter_values", readonly_array(self.parameter_values, np.float64))
        object.__setattr__(self, "points", tuple(self.points))
        object.__setattr__(self, "change_intervals", tuple(self.change_intervals))
        object.__setattr__(self, "disabled_claims", tuple(self.disabled_claims))


def bifurcation_scan(
    compiled: CompiledProblem,
    parameter_axis: str,
    continuation_spec: Mapping[str, Any],
) -> BifurcationScan:
    """Scan an explicit parameter grid and bracket observable root changes.

    ``continuation_spec`` requires ``values`` and ``initial_guesses``.  Roots
    from the preceding grid point are appended as guesses at the next point;
    every candidate still derives and compiles a fresh immutable ProblemSpec.
    A signature change is reported only on the closed interval between adjacent
    samples.  No branch completeness, exact bifurcation location, or bifurcation
    type is inferred.
    """

    compiled = _autonomous_ode(compiled)
    if not isinstance(parameter_axis, str) or parameter_axis not in compiled.problem.parameter_bindings:
        raise contract_error("E-REF-001", "/parameter_axis", "one declared bound parameter ID", parameter_axis, stage="run")
    if not isinstance(continuation_spec, Mapping):
        raise contract_error("E-SCHEMA-001", "/continuation_spec", "a mapping with values and initial_guesses", continuation_spec, stage="run")
    if set(continuation_spec) - {"values", "initial_guesses", "residual_atol", "merge_atol", "spectral_atol", "continuation"}:
        raise contract_error("E-CAP-001", "/continuation_spec", "only explicit supported continuation options", sorted(continuation_spec), stage="run")
    raw_values = continuation_spec.get("values")
    if isinstance(raw_values, (str, bytes, bytearray)):
        raise contract_error("E-SCHEMA-001", "/continuation_spec/values", "a non-empty increasing numeric grid", raw_values, stage="run")
    try:
        raw_grid = tuple(raw_values)
    except TypeError as exc:
        raise contract_error(
            "E-SCHEMA-001", "/continuation_spec/values", "a non-empty increasing numeric grid",
            raw_values, stage="run",
        ) from exc
    # Reject type-allowed but float-unrepresentable grid values (e.g. 10**400)
    # before the ``np.asarray(..., dtype=float)`` conversion can overflow.  NaN
    # and infinities stay with the finite-value diagnostic below, so their code
    # and path are unchanged.
    grid_mask = representable_array(raw_grid, allow_non_finite=True)
    if grid_mask is not None and not grid_mask.all():
        raise contract_error(
            "E-NUM-001", "/continuation_spec/values",
            "explicit parameter values representable as finite floats", raw_values, stage="run",
        )
    try:
        values = np.asarray(raw_grid, dtype=float)
    except (TypeError, ValueError) as exc:
        raise contract_error("E-SCHEMA-001", "/continuation_spec/values", "a non-empty increasing numeric grid", raw_values, stage="run") from exc
    if values.ndim != 1 or not len(values) or not np.all(np.isfinite(values)) or np.any(np.diff(values) <= 0):
        raise contract_error("E-TIME-002", "/continuation_spec/values", "finite, strictly increasing explicit parameter values", values, stage="run")
    guesses = continuation_spec.get("initial_guesses")
    if isinstance(guesses, Mapping):
        guesses = (guesses,)
    elif not isinstance(guesses, Sequence) or isinstance(guesses, (str, bytes, bytearray)) or not guesses:
        raise contract_error("E-SCHEMA-001", "/continuation_spec/initial_guesses", "a non-empty ordered sequence of states", guesses, stage="run")
    base_guesses = tuple(guesses)
    residual_atol = _positive_tolerance(continuation_spec.get("residual_atol", 1e-9), "/continuation_spec/residual_atol")
    merge_atol = _positive_tolerance(continuation_spec.get("merge_atol", 1e-7), "/continuation_spec/merge_atol")
    spectral_atol = _positive_tolerance(continuation_spec.get("spectral_atol", 1e-9), "/continuation_spec/spectral_atol")
    use_continuation = continuation_spec.get("continuation", True)
    if not isinstance(use_continuation, bool):
        raise contract_error("E-SCHEMA-001", "/continuation_spec/continuation", "a boolean", use_continuation, stage="run")

    # Compile once at the input point as part of validating the immutable recipe;
    # subsequent points never mutate this object or its parameter bindings.
    input_digest = compiled.digest
    input_problem_digest = compiled.problem.problem_digest
    bound = dict(_bound_theta(compiled.problem))
    points: list[BifurcationPoint] = []
    intervals: list[ChangeInterval] = []
    previous_roots: tuple[Equilibrium, ...] = ()
    for value in values:
        parameters = dict(bound)
        parameters[parameter_axis] = float(value)
        candidate_problem = compiled.problem.updated(parameter_bindings=parameters)
        from .backends import compile as compile_problem
        candidate = compile_problem(candidate_problem, compiled.backend, dict(compiled.solver), compiled.precision)
        # Convert preceding roots to the declared state axis; never reuse their
        # compiled digests or parameter bindings at the new grid point.
        continued = tuple(
            {name: float(point.values[index]) for index, name in enumerate(candidate_problem.model.state_order)}
            for point in previous_roots
        ) if use_continuation else ()
        root_set = equilibria(
            candidate, None, base_guesses + continued,
            residual_atol=residual_atol, merge_atol=merge_atol,
        )
        reports = tuple(stability(candidate, point, spectral_atol=spectral_atol) for point in root_set)
        signature = {
            "roots": len(root_set),
            "stable": sum(item.classification == "stable" for item in reports),
            "unstable": sum(item.classification == "unstable" for item in reports),
            "undetermined": sum(item.classification == "undetermined" for item in reports),
        }
        point = BifurcationPoint(
            parameter_axis, float(value), root_set, reports, signature,
            candidate.digest, candidate_problem.problem_digest,
        )
        if points and point.signature != points[-1].signature:
            intervals.append(ChangeInterval(
                parameter_axis, float(points[-1].parameter_value), float(value),
                points[-1].signature, point.signature,
            ))
        points.append(point)
        previous_roots = root_set.equilibria
    return BifurcationScan(
        parameter_axis, values, tuple(points), tuple(intervals),
        input_problem_digest, input_digest,
        "Finite explicit-grid continuation of roots reached from registered and preceding-point guesses; changes are bracketed only between adjacent samples.",
        (
            "No complete equilibrium-branch or attractor enumeration is claimed.",
            "No exact bifurcation location, critical parameter, or bifurcation type is identified by a signature interval.",
            "Local ODE stability does not establish global dynamics, delayed spectra, or stochastic stability.",
        ),
    )


__all__ = [
    "BifurcationPoint", "BifurcationScan", "ChangeInterval", "Equilibrium",
    "EquilibriumSet", "StabilityReport", "bifurcation_scan", "equilibria",
    "jacobian_at", "stability",
]
