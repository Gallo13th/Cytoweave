"""Stage-B differentiable count fitting and predictive validation.

The first vertical slice fits event-free ODE problems with registered Poisson or
negative-binomial conditional count observations.  Candidate parameters always
create a new immutable ProblemSpec.  Gradients come from the same forward
sensitivity ODE as the trajectory, never from discrete SSA path differences.

The predictive check is a parametric bootstrap at fitted parameters, not a
Bayesian posterior and not evidence of global structural identifiability.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
import numbers
from typing import Any

import numpy as np
from scipy.optimize import minimize

from ._numeric import readonly_array, representable_scalar_or_array, representable_float
from .backends import CompiledProblem, IncompleteResult, SensitivityResult, compile, simulate
from .constraints import ConstraintReport, ObjectiveReport, evaluate_constraints, objective
from .errors import ContractError, FrozenMap, TestStatus, ValidationReport, contract_fail
from .observation import LogProb, log_prob, observe
from .specs import (
    ObservationKernel,
    ProblemSpec,
    normalized_parameter_bindings,
    stable_digest,
    validate_problem,
)


_FIT_FAMILIES = frozenset({"poisson", "negative_binomial"})
_PPC_STATISTICS = frozenset({"mean", "variance", "zero_proportion"})


_fail = partial(contract_fail, stage="fit")


def _positive(value: Any, path: str) -> float:
    number = representable_float(value)
    if number is None or number <= 0:
        _fail("E-NUM-001", path, "a finite positive number", value)
    return number


@dataclass(frozen=True)
class FitResult:
    """One fitted candidate with complete provenance and claim restrictions."""

    problem: ProblemSpec
    compiled: CompiledProblem
    simulation: SensitivityResult
    data: Mapping[str, Any]
    kernel: ObservationKernel
    parameter_order: tuple[str, ...]
    objective: ObjectiveReport
    likelihood: LogProb
    convergence: Mapping[str, Any]
    identifiability: Mapping[str, Any]
    disabled_claims: tuple[str, ...]
    inference_spec: Mapping[str, Any]
    input_problem_digest: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "parameter_order", tuple(self.parameter_order))
        object.__setattr__(self, "disabled_claims", tuple(self.disabled_claims))
        object.__setattr__(self, "data", FrozenMap(self.data))
        object.__setattr__(self, "convergence", FrozenMap(self.convergence))
        object.__setattr__(self, "identifiability", FrozenMap(self.identifiability))
        object.__setattr__(self, "inference_spec", FrozenMap(self.inference_spec))

    @property
    def fitted_parameters(self) -> Mapping[str, Any]:
        normalized = normalized_parameter_bindings(self.problem)
        return FrozenMap({name: normalized[name] for name in self.parameter_order})

    @property
    def converged(self) -> bool:
        return bool(self.convergence.get("success", False))

    @property
    def digest(self) -> str:
        return stable_digest({
            "kind": "FitResult",
            "problem_digest": self.problem.problem_digest,
            "compiled_digest": self.compiled.digest,
            "input_problem_digest": self.input_problem_digest,
            "parameter_order": self.parameter_order,
            "objective": self.objective.total,
            "converged": self.converged,
        })


@dataclass(frozen=True)
class PredictiveCheck:
    statistic: str
    observed: float
    replicate_mean: float
    interval: tuple[float, float]
    predictive_p_value: float
    alpha: float
    status: TestStatus | str
    scope: str = "all unmasked observation groups"

    def __post_init__(self) -> None:
        object.__setattr__(self, "status", TestStatus(self.status))
        object.__setattr__(self, "interval", tuple(self.interval))


@dataclass(frozen=True)
class PosteriorPredictiveReport:
    """Structured parametric-bootstrap checks; despite the API name, not Bayesian."""

    fit_digest: str
    observation_id: str
    checks: tuple[PredictiveCheck, ...]
    replicates: np.ndarray
    rng_metadata: Mapping[str, Any]
    sampling_semantics: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "checks", tuple(self.checks))
        object.__setattr__(self, "replicates", readonly_array(self.replicates, np.int64))
        object.__setattr__(self, "rng_metadata", FrozenMap(self.rng_metadata))

    @property
    def status(self) -> TestStatus:
        statuses = {item.status for item in self.checks}
        if TestStatus.FAIL in statuses:
            return TestStatus.FAIL
        if not self.checks:
            return TestStatus.NOT_TESTABLE
        return TestStatus.PASS

    @property
    def ok(self) -> bool:
        return self.status is TestStatus.PASS


@dataclass
class _Evaluation:
    problem: ProblemSpec
    compiled: CompiledProblem
    simulation: SensitivityResult
    constraints: ConstraintReport
    likelihood: LogProb
    objective: ObjectiveReport
    means: np.ndarray
    mean_jacobian: np.ndarray
    gradient: np.ndarray


def _kernel(problem: ProblemSpec, data: Mapping[str, Any]) -> ObservationKernel:
    reference = data.get("kernel_ref", data.get("observation_id"))
    if not isinstance(reference, str) or not reference:
        _fail("E-REF-001", "/data/kernel_ref", "a registered observation kernel ID", reference)
    matches = [
        item for item in problem.model.observations
        if isinstance(item, ObservationKernel) and item.id == reference
    ]
    if len(matches) != 1:
        _fail("E-REF-001", "/data/kernel_ref", "one registered same-ID kernel", reference)
    kernel = matches[0]
    family = kernel.likelihood_ref.get("family") if isinstance(kernel.likelihood_ref, Mapping) else None
    if family not in _FIT_FAMILIES:
        _fail(
            "E-CAP-001", "/data/kernel_ref", "Poisson or negative-binomial conditional count likelihood",
            family, remedy="Binomial paths and exact SSA marginalization are not a smooth ODE fitting objective.",
        )
    if kernel.observed_axes != ("time",):
        _fail("E-CAP-001", "/data/kernel/observed_axes", "('time',) for this fitting slice", kernel.observed_axes)
    return kernel


def _validate_fit_data(problem: ProblemSpec, data: Any, kernel: ObservationKernel) -> None:
    if not isinstance(data, Mapping):
        _fail("E-SCHEMA-001", "/data", "a count-data mapping", type(data).__name__)
    for field in ("values", "axes", "unit", "times"):
        if field not in data:
            _fail("E-SCHEMA-001", f"/data/{field}", "an explicit value", "missing")
    # Report float-unrepresentable times (e.g. 10**400) at this path instead of
    # leaking ``np.asarray(..., dtype=float)``'s OverflowError.  NaN/Inf keep the
    # existing alignment diagnostic (E-TIME-002) below.
    raw_times = data["times"]
    if not np.all(representable_scalar_or_array(raw_times, allow_non_finite=True)):
        _fail("E-NUM-001", "/data/times", "finite times representable as float", raw_times)
    times = np.asarray(raw_times, dtype=float)
    expected = np.asarray(problem.output_grid, dtype=float)
    if times.shape != expected.shape or not np.array_equal(times, expected):
        _fail("E-TIME-002", "/data/times", "the exact compiled output grid", data["times"])
    if tuple(data["axes"]) != (("state_ref", "time") if len(kernel.state_refs) > 1 else ("time",)):
        _fail("E-OBS-001", "/data/axes", "explicit state_ref/time axes", data["axes"])


def _mean_and_jacobian(kernel: ObservationKernel, simulation: SensitivityResult) -> tuple[np.ndarray, np.ndarray]:
    scale = float(kernel.operator_ref["scale"])
    indices = [simulation.state_axis.index(ref) for ref in kernel.state_refs]
    if len(indices) == 1:
        index = indices[0]
        return (
            scale * simulation.states[:, index],
            scale * simulation.sensitivities[:, index, :],
        )
    return (
        scale * np.stack([simulation.states[:, index] for index in indices], axis=0),
        scale * np.stack([simulation.sensitivities[:, index, :] for index in indices], axis=0),
    )


def _count_gradient(
    kernel: ObservationKernel,
    means: np.ndarray,
    observed: np.ndarray,
    valid: np.ndarray,
    jacobian: np.ndarray,
) -> np.ndarray:
    family = kernel.likelihood_ref["family"]
    dispersion = float(kernel.likelihood_ref.get("dispersion", 0.0))
    derivative = np.zeros_like(means, dtype=float)
    zero = valid & (means == 0)
    if np.any(zero & (observed != 0)):
        _fail("E-NUM-001", "/objective", "finite likelihood", "positive count at zero latent mean")
    derivative[zero] = 1.0
    positive = valid & (means > 0)
    mu = means[positive]
    y = observed[positive]
    if family == "poisson":
        derivative[positive] = (mu - y) / mu
    else:
        derivative[positive] = (mu - y) / (mu * (1.0 + dispersion * mu))
    contributions = derivative[..., None] * jacobian
    contributions = np.where(valid[..., None], contributions, 0.0)
    gradient = np.sum(contributions, axis=tuple(range(contributions.ndim - 1)))
    if not np.all(np.isfinite(gradient)):
        _fail("E-NUM-001", "/objective/gradient", "finite parameter derivatives", gradient)
    return np.asarray(gradient, dtype=float)


def _identifiability(
    kernel: ObservationKernel,
    means: np.ndarray,
    valid: np.ndarray,
    jacobian: np.ndarray,
) -> Mapping[str, Any]:
    """Return local Fisher rank diagnostics, never a global uniqueness proof."""

    parameter_order_size = jacobian.shape[-1]
    if not np.any(valid) or np.any(means[valid] <= 0):
        return {
            "status": TestStatus.NUMERICALLY_UNRESOLVED.value,
            "local_rank": None,
            "parameter_count": parameter_order_size,
            "reason": "positive fitted means and active observations are required",
            "scope": "local Fisher information only; no global identifiability claim",
        }
    family = kernel.likelihood_ref["family"]
    if family == "poisson":
        information_weight = 1.0 / means[valid]
    else:
        dispersion = float(kernel.likelihood_ref["dispersion"])
        information_weight = 1.0 / (means[valid] * (1.0 + dispersion * means[valid]))
    whitened = jacobian[valid] * np.sqrt(information_weight)[:, None]
    singular_values = np.linalg.svd(whitened, compute_uv=False)
    largest = float(singular_values[0]) if singular_values.size else 0.0
    tolerance = max(whitened.shape) * np.finfo(float).eps * largest
    rank = int(np.sum(singular_values > tolerance))
    smallest = float(singular_values[-1]) if singular_values.size else 0.0
    return {
        "status": TestStatus.PASS.value if rank == parameter_order_size else TestStatus.FAIL.value,
        "local_rank": rank,
        "parameter_count": parameter_order_size,
        "singular_values": singular_values,
        "rank_tolerance": tolerance,
        "condition_number": largest / smallest if smallest > 0 else None,
        "scope": "local Fisher information at the fitted candidate only; no global uniqueness or finite-sample uncertainty certificate",
    }


def _optimizer_options(inference_spec: Mapping[str, Any]) -> Mapping[str, Any]:
    backend = inference_spec.get("backend", "ODE")
    if backend != "ODE":
        _fail("E-CAP-001", "/inference_spec/backend", "ODE for differentiable count fitting", backend)
    optimizer = inference_spec.get("optimizer", "L-BFGS-B")
    if optimizer != "L-BFGS-B":
        _fail("E-CAP-001", "/inference_spec/optimizer", "L-BFGS-B in the stage-B slice", optimizer)
    solver = inference_spec.get("solver", None)
    if solver is not None and not isinstance(solver, Mapping):
        _fail("E-SCHEMA-001", "/inference_spec/solver", "an ODE solver mapping or None", solver)
    maxiter = inference_spec.get("maxiter", 200)
    if isinstance(maxiter, bool) or not isinstance(maxiter, numbers.Integral) or maxiter <= 0:
        _fail("E-NUM-001", "/inference_spec/maxiter", "a positive integer", maxiter)
    return {
        "backend": "ODE",
        "optimizer": optimizer,
        "solver": solver,
        "maxiter": int(maxiter),
        "ftol": _positive(inference_spec.get("ftol", 1e-12), "/inference_spec/ftol"),
        "gtol": _positive(inference_spec.get("gtol", 1e-7), "/inference_spec/gtol"),
    }


def _parameter_domain(domain: str) -> str:
    compact = domain.strip().lower().replace(" ", "").replace("_", "")
    compact = compact.replace("{", "").replace("}", "").replace("\\", "")
    if compact in {"nonnegative", "nonnegativereal", "r>=0", "r0", "r0+"}:
        return "nonnegative"
    if compact in {"positive", "positivereal", "r>0"}:
        return "positive"
    if compact in {"unitinterval", "[0,1]", "probability", "proportion"}:
        return "unit_interval"
    return "other"


def _parameter_bounds(declarations: Mapping[str, Any], order: tuple[str, ...]) -> list[tuple[float | None, float | None]]:
    """Intersect explicit bounds with the declared numeric parameter domain."""

    bounds: list[tuple[float | None, float | None]] = []
    for name in order:
        declaration = declarations[name]
        lower, upper = declaration.bounds if declaration.bounds is not None else (None, None)
        domain = _parameter_domain(declaration.domain)
        if domain in {"nonnegative", "unit_interval"}:
            lower = 0.0 if lower is None else max(float(lower), 0.0)
        elif domain == "positive":
            # L-BFGS-B bounds are inclusive; the next representable float is the
            # smallest direct-parameter lower bound which still excludes zero.
            positive_lower = float(np.nextafter(0.0, 1.0))
            lower = positive_lower if lower is None else max(float(lower), positive_lower)
        if domain == "unit_interval":
            upper = 1.0 if upper is None else min(float(upper), 1.0)
        bounds.append((lower, upper))
    return bounds


def fit(
    problem: ProblemSpec,
    data: Mapping[str, Any],
    parameters: Sequence[str],
    inference_spec: Mapping[str, Any],
) -> FitResult:
    """Fit declared trainable parameters by differentiable conditional count NLL."""

    if not isinstance(problem, ProblemSpec):
        _fail("E-SCHEMA-001", "/problem", "ProblemSpec", type(problem).__name__)
    from .mechanism import declared
    if declared(problem.model):
        _fail("E-CLAIM-001", "/model/provenance/mechanism_policy", "simulation only", "fit")
    if not isinstance(data, Mapping):
        _fail("E-SCHEMA-001", "/data", "a count-data mapping", type(data).__name__)
    if not isinstance(inference_spec, Mapping):
        _fail("E-SCHEMA-001", "/inference_spec", "an immutable inference mapping", type(inference_spec).__name__)
    options = _optimizer_options(inference_spec)
    kernel = _kernel(problem, data)
    _validate_fit_data(problem, data, kernel)
    order = tuple(parameters)
    declarations = {item.id: item for item in problem.model.parameters}
    if not order or len(set(order)) != len(order):
        _fail("E-REF-001", "/parameters", "a non-empty unique trainable parameter sequence", order)
    for name in order:
        declaration = declarations.get(name)
        if declaration is None or not declaration.trainable:
            _fail("E-REF-001", f"/parameters/{name}", "a declared trainable ParameterSpec", name)
    if problem.scheduled_events:
        _fail("E-CAP-001", "/scheduled_events", "an event-free ODE for forward-sensitivity fitting", len(problem.scheduled_events))
    if any(item.hardness.value == "SOFT" for item in problem.model.constraints):
        _fail(
            "E-CAP-001", "/model/constraints", "no SOFT residual gradients in this stage-B fitting slice",
            "SOFT constraint present", remedy="Evaluate SOFT objectives separately or supply their analytic parameter Jacobian.",
        )
    validate_problem(problem).raise_on_error()

    try:
        normalized = normalized_parameter_bindings(problem)
        initial = np.asarray([float(normalized[name]) for name in order], dtype=float)
    except ContractError:
        raise
    except (TypeError, ValueError) as exc:
        _fail(
            "E-SCHEMA-001", "/parameter_bindings",
            "finite numeric parameter values in the declared unit", str(exc),
        )
    bounds = _parameter_bounds(declarations, order)

    def evaluate(values: np.ndarray) -> _Evaluation:
        bindings = dict(problem.parameter_bindings)
        bindings.update({name: float(value) for name, value in zip(order, values)})
        candidate = problem.updated(parameter_bindings=bindings)
        compiled = compile(candidate, "ODE", options["solver"])
        simulation = simulate(compiled, sensitivities=order)
        if isinstance(simulation, IncompleteResult):
            raise ContractError(ValidationReport(simulation.diagnostics))
        if not isinstance(simulation, SensitivityResult):
            _fail("E-NUM-001", "/simulation", "a complete sensitivity trajectory", type(simulation).__name__)
        constraint_report = evaluate_constraints(compiled, simulation, data)
        if not constraint_report.valid:
            _fail("E-STATE-001", "/constraints", "all HARD constraints satisfied", constraint_report.status.value)
        likelihood = log_prob(kernel, data, simulation)
        scalar = objective(constraint_report, likelihood=likelihood)
        means, mean_jacobian = _mean_and_jacobian(kernel, simulation)
        observed = np.asarray(data["values"], dtype=np.int64)
        mask = np.asarray(data.get("missing_mask", np.zeros(observed.shape, dtype=bool)), dtype=bool)
        gradient = _count_gradient(kernel, means, observed, ~mask, mean_jacobian)
        return _Evaluation(
            candidate, compiled, simulation, constraint_report, likelihood, scalar,
            means, mean_jacobian, gradient,
        )

    cache: dict[str, _Evaluation] = {}

    def scalar_and_gradient(values: np.ndarray) -> tuple[float, np.ndarray]:
        key = np.asarray(values, dtype=float).tobytes().hex()
        if key not in cache:
            cache[key] = evaluate(np.asarray(values, dtype=float))
        result = cache[key]
        return result.objective.total, result.gradient

    initial_evaluation = evaluate(initial)
    optimization = minimize(
        scalar_and_gradient,
        initial,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={
            "maxiter": options["maxiter"], "ftol": options["ftol"], "gtol": options["gtol"],
        },
    )
    final_key = np.asarray(optimization.x, dtype=float).tobytes().hex()
    final = cache.get(final_key) or evaluate(np.asarray(optimization.x, dtype=float))
    observed = np.asarray(data["values"], dtype=np.int64)
    mask = np.asarray(data.get("missing_mask", np.zeros(observed.shape, dtype=bool)), dtype=bool)
    identifiability = _identifiability(kernel, final.means, ~mask, final.mean_jacobian)
    disabled = [
        "global_structural_identifiability",
        "global_unique_parameter_recovery",
        "bayesian_posterior_uncertainty",
        "experimental_validation",
    ]
    if not optimization.success:
        disabled.extend(("fit_convergence", "fitted_point_as_scientific_estimate"))
    if identifiability.get("local_rank") != len(order):
        disabled.append("local_point_identifiability")
    convergence = {
        "success": bool(optimization.success),
        "status": int(optimization.status),
        "message": str(optimization.message),
        "iterations": int(optimization.nit),
        "function_evaluations": int(optimization.nfev),
        "jacobian_evaluations": int(optimization.njev),
        "initial_objective": initial_evaluation.objective.total,
        "final_objective": final.objective.total,
        "gradient_inf_norm": float(np.max(np.abs(final.gradient))),
        "optimizer": options["optimizer"],
    }
    return FitResult(
        final.problem, final.compiled, final.simulation, data, kernel, order,
        final.objective, final.likelihood, convergence, identifiability,
        tuple(disabled), options, problem.problem_digest,
    )


def _statistic(name: str, values: np.ndarray, valid: np.ndarray) -> float:
    selected = values[valid].astype(float)
    if selected.size == 0:
        _fail("E-OBS-001", "/checks", "at least one unmasked observed value", name)
    if name == "mean":
        return float(np.mean(selected))
    if name == "variance":
        if selected.size < 2:
            _fail("E-OBS-001", "/checks/variance", "at least two unmasked values", selected.size)
        return float(np.var(selected, ddof=1))
    if name == "zero_proportion":
        return float(np.mean(selected == 0.0))
    _fail("E-CAP-001", "/checks/statistics", sorted(_PPC_STATISTICS), name)


def posterior_predictive_check(fit_result: FitResult, checks: Mapping[str, Any]) -> PosteriorPredictiveReport:
    """Run pre-registered parametric-bootstrap checks at the fitted parameters."""

    if not isinstance(fit_result, FitResult):
        _fail("E-SCHEMA-001", "/fit_result", "FitResult", type(fit_result).__name__)
    if not isinstance(checks, Mapping):
        _fail("E-SCHEMA-001", "/checks", "a pre-registered check mapping", type(checks).__name__)
    statistics = tuple(checks.get("statistics", ()))
    if not statistics or len(set(statistics)) != len(statistics) or any(name not in _PPC_STATISTICS for name in statistics):
        _fail("E-SCHEMA-001", "/checks/statistics", f"a unique subset of {sorted(_PPC_STATISTICS)}", statistics)
    replicates = checks.get("replicates")
    if isinstance(replicates, bool) or not isinstance(replicates, numbers.Integral) or replicates <= 0:
        _fail("E-NUM-001", "/checks/replicates", "a positive integer", replicates)
    seed = checks.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, numbers.Integral):
        _fail("E-NUM-001", "/checks/seed", "an explicit integer seed", seed)
    raw_alpha = checks.get("alpha")
    alpha = representable_float(raw_alpha)
    if alpha is None or not 0.0 < alpha < 1.0:
        _fail("E-NUM-001", "/checks/alpha", "a predictive level strictly between zero and one", raw_alpha)
    observed = np.asarray(fit_result.data["values"], dtype=np.int64)
    valid = ~np.asarray(fit_result.data.get("missing_mask", np.zeros(observed.shape, dtype=bool)), dtype=bool)
    root = np.random.SeedSequence(int(seed))
    children = root.spawn(int(replicates))
    samples = [
        observe(fit_result.kernel, fit_result.simulation, observation_context=None, rng=child)
        for child in children
    ]
    replicate_values = np.stack([sample.values for sample in samples], axis=0)
    raw_interval_level = checks.get("interval", 0.95)
    interval_level = representable_float(raw_interval_level)
    if interval_level is None or not 0.0 < interval_level < 1.0:
        _fail("E-NUM-001", "/checks/interval", "a level strictly between zero and one", raw_interval_level)
    tail = (1.0 - interval_level) / 2.0
    results = []
    for name in statistics:
        observed_value = _statistic(name, observed, valid)
        replicated = np.asarray([
            _statistic(name, sample, valid) for sample in replicate_values
        ])
        lower_tail = (int(np.sum(replicated <= observed_value)) + 1.0) / (len(replicated) + 1.0)
        upper_tail = (int(np.sum(replicated >= observed_value)) + 1.0) / (len(replicated) + 1.0)
        p_value = min(1.0, 2.0 * min(lower_tail, upper_tail))
        results.append(PredictiveCheck(
            name, observed_value, float(np.mean(replicated)),
            (float(np.quantile(replicated, tail)), float(np.quantile(replicated, 1.0 - tail))),
            p_value, alpha, TestStatus.PASS if p_value >= alpha else TestStatus.FAIL,
        ))
    return PosteriorPredictiveReport(
        fit_result.digest,
        fit_result.kernel.id,
        tuple(results),
        replicate_values,
        {
            "algorithm": "PCG64", "seed_sequence": "numpy.SeedSequence",
            "entropy": root.entropy, "spawn_key": tuple(root.spawn_key),
            "replicates": int(replicates), "child_spawn_keys": tuple(tuple(child.spawn_key) for child in children),
        },
        "independent parametric-bootstrap count replicates at the fitted ODE candidate; not Bayesian posterior draws",
    )


__all__ = [
    "FitResult",
    "PosteriorPredictiveReport",
    "PredictiveCheck",
    "fit",
    "posterior_predictive_check",
]
