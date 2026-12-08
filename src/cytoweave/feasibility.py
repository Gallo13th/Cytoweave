"""Minimal Stage-G2 feasibility scaffold: one bounded, hard-constrained point.

This module implements only the first, deliberately narrow slice of Stage G2.
Given an explicit bounded parameter domain and an explicit scalar objective it
searches for *one* parameter point that satisfies every declared or caller
supplied HARD constraint and reduces the objective.  It returns a
:class:`FeasibilityReport`; it never returns or impersonates
:class:`~cytoweave.inference.FitResult` and it never changes the legacy
``cytoweave.fit`` entry point.

Exactly two synthetic objective routes are implemented:

``synthetic_count``
    An event-free ODE :class:`~cytoweave.specs.ProblemSpec` trajectory compared
    with synthetic Poisson or negative-binomial count observations through the
    already registered observation kernel.  The scalar objective is the
    conditional negative log-likelihood only.  Declared HARD constraints are
    domain restrictions checked on the candidate trajectory; they are never
    added to the objective.  Declared SOFT constraints are refused instead of
    being silently mixed into the objective.

``bounded_callable``
    A caller-supplied pure scalar callable over explicitly bounded parameter
    names, with optional caller HARD inequality residuals ``g(theta) >= 0``
    enforced by the SLSQP solver.  This is a numerical feasibility tool for
    small declared objectives, not a likelihood implementation.

The only supported use is *non-biological synthetic qualification* of the
feasibility machinery itself: a synthetic count model or a declared numerical
objective.  It is not a biological target search, not an intervention or
perturbation optimizer, and not a drug/cell-state selection tool.  The solver
cannot inspect caller intent, so every report explicitly disables those claims.

Deliberate non-goals, stated in every report through ``disabled_claims`` and
``scope``:

* no real measured-data fitting and no absolute concentrations, rates, fluxes,
  protein activity, mechanisms, or causal claims;
* no target, intervention, perturbation, or treatment optimization;
* no identifiability, profile likelihood, feasible set, posterior uncertainty,
  multi-start recovery, holdout, or model comparison;
* a feasible point is not evidence that the data support it or that the
  parameter combination is unique.

Callers that need those properties must use the dedicated G2/G3 work instead of
reinterpreting a point from this scaffold.  The API is deliberately exposed as
the submodule ``cytoweave.feasibility`` rather than a top-level alias.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
import math
import numbers
from typing import Any

import numpy as np
from scipy.optimize import minimize

from ._numeric import representable_scalar_or_array, representable_float
from .backends import IncompleteResult, SimulationResult, compile, simulate
from .constraints import evaluate_constraints
from .errors import (
    ContractError,
    FrozenMap,
    TestStatus,
    ValidationReport,
    contract_error,
    contract_fail,
    freeze_value,
)
from .observation import log_prob
from .specs import (
    ApproximationPolicy,
    Hardness,
    ObservationKernel,
    ParameterSpec,
    ProblemSpec,
    normalized_parameter_bindings,
    stable_digest,
    validate_problem,
)
from .units import UnitParseError, compatible


_MODE_COUNT = "synthetic_count"
_MODE_CALLABLE = "bounded_callable"
_OBJECTIVE_KINDS = frozenset({_MODE_COUNT, _MODE_CALLABLE})
_COUNT_FAMILIES = frozenset({"poisson", "negative_binomial"})
_SOLVER_NAMES = {_MODE_COUNT: "L-BFGS-B", _MODE_CALLABLE: "SLSQP"}

_DISABLED_CLAIMS = (
    "real_data_parameter_fit",
    "absolute_parameter_estimate",
    "absolute_flux_or_activity",
    "global_unique_parameter_recovery",
    "local_identifiability",
    "feasible_set_or_profile_likelihood",
    "posterior_uncertainty",
    "mechanism_or_causality",
    "target_or_intervention_optimization",
    "experimental_validation",
)

_SCOPE = (
    "non-biological synthetic qualification of a bounded single-candidate "
    "feasibility search on a synthetic/declared objective; a feasible point is "
    "not identifiability, a rate, a flux, a mechanism, a real-data fit, or a "
    "biological target/intervention optimization"
)


_fail = partial(contract_fail, stage="fit")


def _finite_real(value: Any, path: str) -> float:
    number = representable_float(value)
    if number is None:
        _fail("E-NUM-001", path, "a finite real number", value)
    return number


def _positive_real(value: Any, path: str) -> float:
    value = _finite_real(value, path)
    if value <= 0:
        _fail("E-NUM-001", path, "a finite positive number", value)
    return value


def _finite_or_none(value: float | None) -> float | None:
    if value is None or not math.isfinite(float(value)):
        return None
    return float(value)


def _require_physical_time(declaration: Any, path: str) -> None:
    """Reject declared non-physical time without inferring any axis."""

    if not isinstance(declaration, Mapping):
        return
    for key in ("time_kind", "time_semantics"):
        value = declaration.get(key)
        if value is not None and value != "physical":
            _fail(
                "E-TIME-001", f"{path}/{key}", "explicit physical time", value,
                remedy="Untimed, ordered-sample, or pseudotime axes cannot support an ODE feasibility objective.",
            )


@dataclass(frozen=True)
class FeasibilityReport:
    """One bounded numerical feasibility result with explicit claim limits.

    ``parameters`` always holds the best evaluated candidate.  It is a
    *feasible point* only when ``feasible`` is true; otherwise
    :attr:`feasible_point` and :attr:`optimum_candidate` are ``None`` and the
    caller must not present the candidate as an estimate.  Nothing in this
    report is a fit, a confidence interval, or an identifiability certificate.
    """

    status: TestStatus | str
    mode: str
    parameter_order: tuple[str, ...]
    bounds: Mapping[str, tuple[float | None, float | None]]
    parameters: Mapping[str, float]
    feasible: bool
    objective_value: float | None
    initial_parameters: Mapping[str, float] | None
    initial_objective: float | None
    hard_constraints: Mapping[str, Mapping[str, Any]]
    convergence: Mapping[str, Any]
    effective_observations: int | None
    parameter_count: int
    objective_spec: Mapping[str, Any]
    solver_spec: Mapping[str, Any]
    approximation_policy: str
    disabled_claims: tuple[str, ...]
    scope: str
    input_problem_digest: str | None = None
    data_digest: str | None = None
    candidate_problem_digest: str | None = None

    def __post_init__(self) -> None:
        try:
            object.__setattr__(self, "status", TestStatus(self.status))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid FeasibilityReport status: {self.status!r}") from exc
        if self.mode not in _OBJECTIVE_KINDS:
            raise ValueError(f"invalid FeasibilityReport mode: {self.mode!r}")
        order = tuple(self.parameter_order)
        if not order or any(not isinstance(name, str) or not name for name in order):
            raise ValueError("FeasibilityReport.parameter_order must be non-empty string IDs")
        if len(set(order)) != len(order):
            raise ValueError("FeasibilityReport.parameter_order must be unique")
        object.__setattr__(self, "parameter_order", order)
        object.__setattr__(self, "bounds", FrozenMap({
            str(name): tuple(pair) for name, pair in dict(self.bounds).items()
        }))
        object.__setattr__(self, "parameters", FrozenMap(dict(self.parameters)))
        if self.parameters and set(self.parameters) != set(order):
            raise ValueError("FeasibilityReport.parameters must cover exactly parameter_order")
        if self.initial_parameters is not None:
            initial = FrozenMap(dict(self.initial_parameters))
            if set(initial) != set(order):
                raise ValueError("FeasibilityReport.initial_parameters must cover exactly parameter_order")
            object.__setattr__(self, "initial_parameters", initial)
        object.__setattr__(self, "hard_constraints", FrozenMap(dict(self.hard_constraints)))
        object.__setattr__(self, "convergence", FrozenMap(dict(self.convergence)))
        object.__setattr__(self, "objective_spec", FrozenMap(dict(self.objective_spec)))
        object.__setattr__(self, "solver_spec", FrozenMap(dict(self.solver_spec)))
        object.__setattr__(self, "disabled_claims", tuple(self.disabled_claims))
        if not isinstance(self.scope, str) or not self.scope:
            raise ValueError("FeasibilityReport.scope must be a non-empty string")
        if self.objective_value is not None:
            object.__setattr__(self, "objective_value", float(self.objective_value))
        if self.initial_objective is not None:
            object.__setattr__(self, "initial_objective", float(self.initial_objective))
        object.__setattr__(self, "parameter_count", int(self.parameter_count))
        if self.effective_observations is not None:
            object.__setattr__(self, "effective_observations", int(self.effective_observations))

    @property
    def feasible_point(self) -> Mapping[str, float] | None:
        """The bounded candidate only when every blocking constraint passed."""

        return self.parameters if self.feasible else None

    @property
    def optimum_candidate(self) -> Mapping[str, float] | None:
        """The feasible point only when the bounded optimizer also converged."""

        return self.parameters if self.status is TestStatus.PASS else None

    @property
    def identifiable(self) -> bool:
        """Always false: this scaffold performs no identification analysis."""

        return False

    @property
    def feasible_set(self) -> None:
        """Always ``None``: no profile likelihood or feasible-set search is run."""

        return None

    @property
    def converged(self) -> bool:
        return bool(self.convergence.get("success", False))

    @property
    def ok(self) -> bool:
        return self.status is TestStatus.PASS

    @property
    def digest(self) -> str:
        return stable_digest({
            "kind": "FeasibilityReport",
            "mode": self.mode,
            "status": self.status.value,
            "parameter_order": self.parameter_order,
            "bounds": self.bounds,
            "parameters": self.parameters,
            "feasible": self.feasible,
            "objective_value": self.objective_value,
            "hard_constraints": self.hard_constraints,
            "input_problem_digest": self.input_problem_digest,
            "data_digest": self.data_digest,
        })


@dataclass(frozen=True)
class _CallerConstraint:
    id: str
    residual: Callable[[Mapping[str, float]], Any]
    description: str


@dataclass(frozen=True)
class _CountCase:
    kernel: ObservationKernel
    data: Mapping[str, Any]
    data_digest: str
    effective_observations: int


@dataclass
class _CountEvaluation:
    parameters: dict[str, float]
    objective: float
    feasible: bool
    checks: dict[str, dict[str, Any]]
    problem_digest: str


class _NumericalUnresolved(Exception):
    """Internal signal for a non-finite or undefined declared scalar."""

    def __init__(self, path: str, expected: str, actual: Any) -> None:
        super().__init__(f"{path}: expected {expected}, got {actual!r}")
        self.path = path
        self.expected = expected
        self.actual = actual


# ---------------------------------------------------------------------------
# Argument normalization


def _normalize_parameter_order(parameter_refs: Any) -> tuple[str, ...]:
    if isinstance(parameter_refs, (str, bytes)) or not isinstance(parameter_refs, Sequence):
        _fail("E-SCHEMA-001", "/parameter_refs", "an ordered sequence of parameter IDs", parameter_refs)
    order = tuple(parameter_refs)
    if not order or any(not isinstance(name, str) or not name for name in order):
        _fail("E-SCHEMA-001", "/parameter_refs", "non-empty string parameter IDs", parameter_refs)
    if len(set(order)) != len(order):
        _fail("E-REF-001", "/parameter_refs", "unique parameter IDs", order)
    return order


def _normalize_policy(approximation_policy: Any) -> ApproximationPolicy:
    if approximation_policy is None:
        return ApproximationPolicy.ALLOW_WITH_RECORD
    try:
        return ApproximationPolicy(approximation_policy)
    except (TypeError, ValueError) as exc:
        raise contract_error(
            "E-SCHEMA-001", "/approximation_policy",
            "forbid, allow_with_record, or allow_and_block_claims",
            approximation_policy, stage="fit", blocking_scope="fit",
        ) from exc


def _normalize_solver_spec(mode: str, solver_spec: Any) -> FrozenMap:
    if solver_spec is None:
        values: dict[str, Any] = {}
    elif isinstance(solver_spec, Mapping):
        values = dict(solver_spec)
    else:
        _fail("E-SCHEMA-001", "/solver_spec", "an immutable solver mapping or None", type(solver_spec).__name__)
    allowed = frozenset({"backend", "optimizer", "maxiter", "ftol", "gtol", "feasibility_tolerance", "solver"})
    unknown = sorted(set(values) - allowed)
    if unknown:
        _fail("E-SCHEMA-001", "/solver_spec", f"only {sorted(allowed)} keys", unknown)
    backend = values.get("backend", "ODE")
    if backend != "ODE":
        _fail(
            "E-CAP-001", "/solver_spec/backend", "the event-free ODE backend",
            backend, remedy="Only the deterministic ODE feasibility route is implemented.",
        )
    expected_optimizer = _SOLVER_NAMES[mode]
    optimizer = values.get("optimizer", expected_optimizer)
    if optimizer != expected_optimizer:
        _fail(
            "E-CAP-001", "/solver_spec/optimizer",
            f"{expected_optimizer} for the {mode} route", optimizer,
            remedy=(
                "synthetic_count refits use bounded L-BFGS-B with hard-constraint "
                "rejection; bounded_callable uses SLSQP inequality constraints."
            ),
        )
    maxiter = values.get("maxiter", 200)
    if isinstance(maxiter, bool) or not isinstance(maxiter, numbers.Integral) or maxiter <= 0:
        _fail("E-NUM-001", "/solver_spec/maxiter", "a positive integer", maxiter)
    normalized: dict[str, Any] = {
        "backend": "ODE",
        "optimizer": optimizer,
        "maxiter": int(maxiter),
        "ftol": _positive_real(values.get("ftol", 1e-9), "/solver_spec/ftol"),
        "feasibility_tolerance": _positive_real(
            values.get("feasibility_tolerance", 1e-6), "/solver_spec/feasibility_tolerance",
        ),
    }
    if optimizer == "L-BFGS-B":
        normalized["gtol"] = _positive_real(values.get("gtol", 1e-7), "/solver_spec/gtol")
    solver = values.get("solver")
    if solver is not None:
        if not isinstance(solver, Mapping):
            _fail("E-SCHEMA-001", "/solver_spec/solver", "an ODE solver-option mapping or None", solver)
        normalized["solver"] = freeze_value(dict(solver))
    return FrozenMap(normalized)


def _normalize_count_objective_spec(objective_spec: Any) -> dict[str, Any]:
    if objective_spec is None:
        return {}
    if not isinstance(objective_spec, Mapping):
        _fail("E-SCHEMA-001", "/objective_spec", "an objective mapping or None", type(objective_spec).__name__)
    values = dict(objective_spec)
    unknown = sorted(set(values) - {"kind", "time_semantics"})
    if unknown:
        _fail("E-SCHEMA-001", "/objective_spec", "only kind and time_semantics keys", unknown)
    kind = values.get("kind", _MODE_COUNT)
    if kind != _MODE_COUNT:
        _fail(
            "E-SCHEMA-001", "/objective_spec/kind", _MODE_COUNT, kind,
            remedy="A supplied ProblemSpec selects the synthetic_count route; pass problem=None for bounded_callable.",
        )
    semantics = values.get("time_semantics", "physical")
    if semantics != "physical":
        _fail(
            "E-TIME-001", "/objective_spec/time_semantics", "explicit physical time",
            semantics, remedy="Untimed or pseudotime axes cannot support an ODE feasibility objective.",
        )
    return {"kind": _MODE_COUNT, "time_semantics": "physical"}


def _normalize_callable_objective_spec(objective_spec: Any) -> dict[str, Any]:
    if objective_spec is None:
        _fail("E-SCHEMA-001", "/objective_spec", "a bounded_callable objective mapping", None)
    if not isinstance(objective_spec, Mapping):
        _fail("E-SCHEMA-001", "/objective_spec", "a bounded_callable objective mapping", type(objective_spec).__name__)
    values = dict(objective_spec)
    unknown = sorted(set(values) - {"kind", "objective", "initial"})
    if unknown:
        _fail("E-SCHEMA-001", "/objective_spec", "only kind, objective, and initial keys", unknown)
    kind = values.get("kind", _MODE_CALLABLE)
    if kind != _MODE_CALLABLE:
        _fail(
            "E-SCHEMA-001", "/objective_spec/kind", _MODE_CALLABLE, kind,
            remedy="The bounded_callable route does not accept a ProblemSpec or count observations.",
        )
    objective = values.get("objective")
    if not callable(objective):
        _fail("E-SCHEMA-001", "/objective_spec/objective", "a deterministic scalar callable", objective)
    initial = values.get("initial")
    if initial is not None and not isinstance(initial, Mapping):
        _fail("E-SCHEMA-001", "/objective_spec/initial", "a parameter-to-value mapping or None", initial)
    return {
        "kind": _MODE_CALLABLE,
        "objective": objective,
        "initial": None if initial is None else dict(initial),
    }


def _callable_ref(objective: Callable[..., Any]) -> str:
    module = getattr(objective, "__module__", None) or "?"
    qualname = getattr(objective, "__qualname__", None) or getattr(objective, "__name__", None)
    return f"{module}.{qualname}" if qualname else type(objective).__name__


# ---------------------------------------------------------------------------
# Bounds


def _parameter_domain(domain: str) -> str:
    compact = str(domain).strip().lower().replace(" ", "").replace("_", "")
    compact = compact.replace("{", "").replace("}", "").replace("\\", "")
    if compact in {"nonnegative", "nonnegativereal", "r>=0", "r0", "r0+"}:
        return "nonnegative"
    if compact in {"positive", "positivereal", "r>0"}:
        return "positive"
    if compact in {"unitinterval", "[0,1]", "probability", "proportion"}:
        return "unit_interval"
    return "other"


def _optional_bound(value: Any, path: str) -> float | None:
    if value is None:
        return None
    return _finite_real(value, path)


def _normalize_bound_pair(raw: Any, path: str) -> tuple[float | None, float | None]:
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence) or len(raw) != 2:
        _fail("E-SCHEMA-001", path, "a (lower, upper) pair with optional None sides", raw)
    lower = _optional_bound(raw[0], path + "/0")
    upper = _optional_bound(raw[1], path + "/1")
    if lower is not None and upper is not None and not lower < upper:
        _fail("E-NUM-001", path, "a non-empty interval lower < upper", (lower, upper))
    return lower, upper


def _count_bounds(
    declarations: Mapping[str, ParameterSpec],
    order: tuple[str, ...],
    overrides: Any,
) -> tuple[tuple[str, float | None, float | None], ...]:
    if overrides is None:
        selected: dict[str, Any] = {}
    elif isinstance(overrides, Mapping):
        selected = dict(overrides)
    else:
        _fail("E-SCHEMA-001", "/bounds", "a parameter-to-interval mapping or None", type(overrides).__name__)
    unknown = sorted(set(selected) - set(order))
    if unknown:
        _fail("E-REF-001", "/bounds", "only trainable parameter IDs in parameter_refs", unknown)
    resolved: list[tuple[str, float | None, float | None]] = []
    for name in order:
        declaration = declarations[name]
        declared_lower, declared_upper = (
            declaration.bounds if declaration.bounds is not None else (None, None)
        )
        lower = _optional_bound(declared_lower, f"/model/parameters/{name}/bounds/0")
        upper = _optional_bound(declared_upper, f"/model/parameters/{name}/bounds/1")
        if name in selected:
            extra_lower, extra_upper = _normalize_bound_pair(selected[name], f"/bounds/{name}")
            if extra_lower is not None:
                lower = extra_lower if lower is None else max(lower, extra_lower)
            if extra_upper is not None:
                upper = extra_upper if upper is None else min(upper, extra_upper)
        domain = _parameter_domain(declaration.domain)
        if domain in {"nonnegative", "unit_interval"}:
            lower = 0.0 if lower is None else max(lower, 0.0)
        elif domain == "positive":
            smallest = float(np.nextafter(0.0, 1.0))
            lower = smallest if lower is None else max(lower, smallest)
        if domain == "unit_interval":
            upper = 1.0 if upper is None else min(upper, 1.0)
        if lower is not None and upper is not None and not lower < upper:
            _fail(
                "E-STATE-001", f"/bounds/{name}", "a non-empty domain after declaration/domain intersection",
                (lower, upper),
            )
        resolved.append((name, lower, upper))
    return tuple(resolved)


def _callable_bounds(
    order: tuple[str, ...], bounds: Any,
) -> tuple[tuple[float, float, float], ...]:
    if not isinstance(bounds, Mapping):
        _fail(
            "E-SCHEMA-001", "/bounds", "an explicit finite interval for every parameter",
            type(bounds).__name__,
        )
    values = dict(bounds)
    missing = sorted(set(order) - set(values))
    if missing:
        _fail("E-SCHEMA-001", "/bounds", "a finite interval for every parameter", missing)
    unknown = sorted(set(values) - set(order))
    if unknown:
        _fail("E-REF-001", "/bounds", "only parameter IDs in parameter_refs", unknown)
    resolved: list[tuple[float, float, float]] = []
    for name in order:
        lower, upper = _normalize_bound_pair(values[name], f"/bounds/{name}")
        if lower is None or upper is None:
            _fail(
                "E-SCHEMA-001", f"/bounds/{name}",
                "an explicit finite lower and upper bound for a bounded objective",
                (lower, upper),
            )
        resolved.append((name, lower, upper))
    return tuple(resolved)


def _matches_bounds(value: float, lower: float | None, upper: float | None, tolerance: float) -> bool:
    if lower is not None and value < lower - tolerance:
        return False
    if upper is not None and value > upper + tolerance:
        return False
    return True


def _initial_in_bounds(
    values: Mapping[str, float],
    bounds: Sequence[tuple[str, float | None, float | None]],
) -> None:
    for name, lower, upper in bounds:
        value = values[name]
        if lower is not None and value < lower:
            _fail(
                "E-STATE-001", f"/parameter_bindings/{name}",
                f"an initial value within [{lower}, {upper}]", value,
                remedy="Start the search inside the declared bounded domain.",
            )
        if upper is not None and value > upper:
            _fail(
                "E-STATE-001", f"/parameter_bindings/{name}",
                f"an initial value within [{lower}, {upper}]", value,
                remedy="Start the search inside the declared bounded domain.",
            )


# ---------------------------------------------------------------------------
# Hard constraints


def _normalize_hard_constraints(hard_constraints: Any) -> tuple[_CallerConstraint, ...]:
    if hard_constraints is None:
        return ()
    if isinstance(hard_constraints, (str, bytes, Mapping)) or not isinstance(hard_constraints, Sequence):
        _fail(
            "E-SCHEMA-001", "/hard_constraints",
            "an ordered sequence of inequality residuals g(theta) >= 0", type(hard_constraints).__name__,
        )
    normalized: list[_CallerConstraint] = []
    seen: set[str] = set()
    for index, entry in enumerate(hard_constraints):
        path = f"/hard_constraints/{index}"
        if callable(entry):
            constraint_id = f"hard_constraint_{index}"
            residual = entry
            description = ""
        elif isinstance(entry, Mapping):
            constraint_id = entry.get("id")
            if not isinstance(constraint_id, str) or not constraint_id:
                _fail("E-SCHEMA-001", path + "/id", "a non-empty constraint ID", constraint_id)
            residual = entry.get("residual")
            if not callable(residual):
                _fail("E-SCHEMA-001", path + "/residual", "a scalar residual callable", residual)
            description = entry.get("description", "")
            if not isinstance(description, str):
                _fail("E-SCHEMA-001", path + "/description", "a string description", description)
            unknown = sorted(set(entry) - {"id", "residual", "description"})
            if unknown:
                _fail("E-SCHEMA-001", path, "only id, residual, and description keys", unknown)
        else:
            _fail("E-SCHEMA-001", path, "a residual callable or a mapping", type(entry).__name__)
        if constraint_id in seen:
            _fail("E-REF-001", path + "/id", "unique caller hard-constraint IDs", constraint_id)
        seen.add(constraint_id)
        normalized.append(_CallerConstraint(constraint_id, residual, description))
    return tuple(normalized)


def _evaluate_caller_constraints(
    constraints: Sequence[_CallerConstraint],
    parameters: Mapping[str, float],
    tolerance: float,
) -> dict[str, dict[str, Any]]:
    checks: dict[str, dict[str, Any]] = {}
    for constraint in constraints:
        path = f"/hard_constraints/{constraint.id}/residual"
        try:
            raw = constraint.residual(parameters)
        except _NumericalUnresolved:
            raise
        except Exception as exc:  # noqa: BLE001 - surfaced as a contract error below
            _fail(
                "E-SCHEMA-001", path,
                "a deterministic finite scalar residual g(theta) >= 0", type(exc).__name__,
                remedy=f"Caller hardness residual raised {type(exc).__name__}: {exc}",
            )
        residual = _finite_real(raw, path)
        checks[constraint.id] = {
            "source": "caller",
            "satisfied": residual >= -tolerance,
            "residual": residual,
            "tolerance": tolerance,
            "description": constraint.description,
        }
    return checks


def _evaluate_declared_constraints(
    compiled: Any, simulation: Any, data: Any,
) -> dict[str, dict[str, Any]]:
    report = evaluate_constraints(compiled, simulation, data)
    checks: dict[str, dict[str, Any]] = {}
    for residual in report.residuals:
        if residual.hardness is not Hardness.HARD:
            continue
        checks[residual.constraint_id] = {
            "source": "declared",
            "satisfied": residual.status is TestStatus.PASS,
            "status": residual.status.value,
            "kind": residual.kind,
        }
    return checks


# ---------------------------------------------------------------------------
# Synthetic count route


def _validate_count_problem(problem: ProblemSpec, policy: ApproximationPolicy) -> None:
    if not isinstance(problem, ProblemSpec):
        _fail("E-SCHEMA-001", "/problem", "ProblemSpec", type(problem).__name__)
    validate_problem(problem).raise_on_error()
    context = problem.context
    if isinstance(context, Mapping) and context.get("is_experimental_data") is True:
        _fail(
            "E-CAP-001", "/problem/context/is_experimental_data",
            "a synthetic or declared non-experimental context", True,
            remedy="Real measured-data fitting is not implemented; this scaffold is synthetic-only.",
        )
    _require_physical_time(problem.context, "/problem/context")
    if problem.scheduled_events:
        _fail(
            "E-CAP-001", "/problem/scheduled_events",
            "an event-free ODE problem", len(problem.scheduled_events),
            remedy="Scheduled events are outside this minimal feasibility scaffold.",
        )
    for spec in problem.model.constraints:
        if getattr(spec, "hardness", None) is Hardness.SOFT:
            _fail(
                "E-CAP-001", f"/problem/model/constraints/{getattr(spec, 'id', '?')}",
                "no SOFT constraint in a hard-feasibility objective", "SOFT",
                remedy="HARD constraints are domain restrictions; SOFT terms must not be mixed into this objective.",
            )
    if problem.approximations and policy is ApproximationPolicy.FORBID:
        _fail(
            "E-APPROX-001", "/problem/approximations",
            "no approximation record under the forbid policy", len(problem.approximations),
            remedy="Use allow_with_record to accept explicitly recorded approximations.",
        )


def _count_case(problem: ProblemSpec, observations: Any) -> _CountCase:
    if not isinstance(observations, Mapping):
        _fail("E-SCHEMA-001", "/observations", "a validated count-data mapping", type(observations).__name__)
    for field in ("values", "axes", "unit", "times", "kernel_ref"):
        if field not in observations:
            _fail("E-SCHEMA-001", f"/observations/{field}", "an explicit value", "missing")
    _require_physical_time(observations, "/observations")
    kernel_ref = observations["kernel_ref"]
    if not isinstance(kernel_ref, str) or not kernel_ref:
        _fail("E-SCHEMA-001", "/observations/kernel_ref", "a registered observation kernel ID", kernel_ref)
    matches = [
        item for item in problem.model.observations
        if isinstance(item, ObservationKernel) and item.id == kernel_ref
    ]
    if len(matches) != 1:
        _fail("E-REF-001", "/observations/kernel_ref", "one registered same-ID observation kernel", kernel_ref)
    kernel = matches[0]
    family = kernel.likelihood_ref.get("family") if isinstance(kernel.likelihood_ref, Mapping) else None
    if family not in _COUNT_FAMILIES:
        _fail(
            "E-CAP-001", "/observations/kernel_ref",
            "a Poisson or negative-binomial conditional count kernel", family,
            remedy="Binomial thinning, intensity, and exact SSA likelihoods are outside this scaffold.",
        )
    if len(kernel.state_refs) != 1:
        _fail(
            "E-CAP-001", "/observations/kernel_ref/state_refs",
            "one observed state reference in this minimal slice", kernel.state_refs,
        )
    if tuple(kernel.observed_axes) != ("time",):
        _fail(
            "E-CAP-001", "/observations/kernel_ref/observed_axes",
            "('time',) for an ODE feasibility objective", tuple(kernel.observed_axes),
        )
    # A float-unrepresentable time (e.g. 10**400) must be reported here instead
    # of leaking ``np.asarray(..., dtype=float)``'s OverflowError.  NaN/Inf stay
    # with the existing alignment diagnostic (E-TIME-002) below.
    raw_times = observations["times"]
    if not np.all(representable_scalar_or_array(raw_times, allow_non_finite=True)):
        _fail("E-NUM-001", "/observations/times", "finite times representable as float", raw_times)
    times = np.asarray(raw_times, dtype=float)
    expected_times = np.asarray(problem.output_grid, dtype=float)
    if times.shape != expected_times.shape or not np.array_equal(times, expected_times):
        _fail("E-TIME-002", "/observations/times", "the exact compiled output grid", observations["times"])
    axes = tuple(observations["axes"])
    if axes != ("time",):
        _fail("E-OBS-001", "/observations/axes", "('time',) for one observed state", axes)
    values = np.asarray(observations["values"])
    if values.ndim != 1 or values.shape != expected_times.shape:
        _fail(
            "E-OBS-001", "/observations/values",
            f"a one-dimensional array with shape {expected_times.shape}", values.shape,
        )
    if np.issubdtype(values.dtype, np.bool_) or not (
        np.issubdtype(values.dtype, np.integer) or np.issubdtype(values.dtype, np.floating)
    ):
        _fail("E-OBS-001", "/observations/values", "raw integer counts", values.dtype)
    if np.issubdtype(values.dtype, np.floating) and (
        not np.all(np.isfinite(values)) or not np.all(values == np.floor(values))
    ):
        _fail("E-OBS-001", "/observations/values", "finite integer counts; NaN is not a missing mask", values)
    if np.any(values < 0):
        _fail("E-OBS-001", "/observations/values", "counts in [0, int64_max]", values.min())
    unit = observations["unit"]
    try:
        unit_ok = compatible(unit, kernel.observed_unit)
    except (UnitParseError, TypeError, ValueError) as exc:
        _fail("E-UNIT-001", "/observations/unit", "a recognised compatible count unit", unit, remedy=str(exc))
    if not unit_ok:
        _fail("E-UNIT-001", "/observations/unit", kernel.observed_unit, unit)
    missing = observations.get("missing_mask", observations.get("mask", None))
    if missing is None:
        missing = np.zeros(values.shape, dtype=bool)
    missing = np.asarray(missing)
    if missing.shape != values.shape or not np.issubdtype(missing.dtype, np.bool_):
        _fail("E-OBS-001", "/observations/missing_mask", "a boolean mask with values shape", missing)
    values_i = np.asarray(values, dtype=np.int64)
    data = dict(observations)
    data.update({
        "kernel_ref": kernel_ref,
        "values": values_i,
        "axes": ("time",),
        "unit": unit,
        "times": tuple(float(item) for item in expected_times),
        "missing_mask": missing,
    })
    data_digest = stable_digest({
        "kind": "FeasibilityCountData",
        "kernel_ref": kernel_ref,
        "values": values_i.tolist(),
        "axes": ["time"],
        "unit": unit,
        "times": [float(item) for item in expected_times],
        "missing_mask": missing.tolist(),
    })
    return _CountCase(
        kernel=kernel,
        data=data,
        data_digest=data_digest,
        effective_observations=int(np.sum(~missing)),
    )


def _count_initial(problem: ProblemSpec, order: tuple[str, ...]) -> dict[str, float]:
    normalized = normalized_parameter_bindings(problem)
    initial: dict[str, float] = {}
    for name in order:
        if name not in normalized:
            _fail("E-SCHEMA-001", f"/parameter_bindings/{name}", "a bound initial parameter", "missing")
        value = normalized[name]
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            _fail("E-SCHEMA-001", f"/parameter_bindings/{name}", "a finite numeric value", value)
        initial[name] = _finite_real(value, f"/parameter_bindings/{name}")
    return initial


def _settled_values(
    order: tuple[str, ...], vector: np.ndarray,
) -> dict[str, float]:
    return {name: float(value) for name, value in zip(order, vector)}


def _declared_parameters(problem: ProblemSpec, order: tuple[str, ...]) -> dict[str, ParameterSpec]:
    declarations = {
        item.id: item for item in problem.model.parameters if isinstance(item, ParameterSpec)
    }
    for name in order:
        declaration = declarations.get(name)
        if declaration is None or not declaration.trainable:
            _fail("E-REF-001", f"/parameter_refs/{name}", "a declared trainable ParameterSpec", name)
    return declarations


def _count_objective_summary(
    case: _CountCase, order: tuple[str, ...], tolerance: float,
) -> FrozenMap:
    family = case.kernel.likelihood_ref["family"]
    return FrozenMap({
        "kind": _MODE_COUNT,
        "kernel_ref": case.kernel.id,
        "kernel_digest": stable_digest(case.kernel),
        "likelihood_family": family,
        "objective": "negative conditional count log-likelihood",
        "n_observations": int(np.asarray(case.data["values"]).size),
        "n_effective": case.effective_observations,
        "parameter_count": len(order),
        "time_semantics": "physical ODE output grid",
        "hard_constraints_in_objective": False,
        "soft_constraints_in_objective": False,
        "feasibility_tolerance": tolerance,
    })


def _build_report(
    *,
    status: TestStatus,
    mode: str,
    order: tuple[str, ...],
    bounds: Mapping[str, tuple[float | None, float | None]],
    parameters: Mapping[str, float],
    feasible: bool,
    objective_value: float | None,
    initial_parameters: Mapping[str, float] | None,
    initial_objective: float | None,
    hard_constraints: Mapping[str, Mapping[str, Any]],
    convergence: Mapping[str, Any],
    effective_observations: int | None,
    objective_spec: Mapping[str, Any],
    solver_spec: Mapping[str, Any],
    policy: ApproximationPolicy,
    disabled_claims: Sequence[str],
    input_problem_digest: str | None,
    data_digest: str | None,
    candidate_problem_digest: str | None,
) -> FeasibilityReport:
    return FeasibilityReport(
        status=status,
        mode=mode,
        parameter_order=order,
        bounds=bounds,
        parameters=parameters,
        feasible=feasible,
        objective_value=objective_value,
        initial_parameters=initial_parameters,
        initial_objective=initial_objective,
        hard_constraints=hard_constraints,
        convergence=convergence,
        effective_observations=effective_observations,
        parameter_count=len(order),
        objective_spec=objective_spec,
        solver_spec=solver_spec,
        approximation_policy=policy.value,
        disabled_claims=disabled_claims,
        scope=_SCOPE,
        input_problem_digest=input_problem_digest,
        data_digest=data_digest,
        candidate_problem_digest=candidate_problem_digest,
    )


def _not_testable_report(
    *,
    mode: str,
    order: tuple[str, ...],
    bounds: Mapping[str, tuple[float | None, float | None]],
    initial_parameters: Mapping[str, float] | None,
    effective_observations: int | None,
    objective_spec: Mapping[str, Any],
    solver_spec: Mapping[str, Any],
    policy: ApproximationPolicy,
    input_problem_digest: str | None,
    data_digest: str | None,
    reason: str,
) -> FeasibilityReport:
    return _build_report(
        status=TestStatus.NOT_TESTABLE,
        mode=mode,
        order=order,
        bounds=bounds,
        parameters={},
        feasible=False,
        objective_value=None,
        initial_parameters=initial_parameters,
        initial_objective=None,
        hard_constraints={},
        convergence={
            "skipped": reason,
            "effective_observations": effective_observations,
            "parameter_count": len(order),
            "required": "effective_observations > parameter_count",
        },
        effective_observations=effective_observations,
        objective_spec=objective_spec,
        solver_spec=solver_spec,
        policy=policy,
        disabled_claims=_DISABLED_CLAIMS + ("parameter_point_from_insufficient_evidence",),
        input_problem_digest=input_problem_digest,
        data_digest=data_digest,
        candidate_problem_digest=None,
    )


def _count_disabled_claims(*, converged: bool, feasible: bool) -> tuple[str, ...]:
    claims = list(_DISABLED_CLAIMS)
    if not converged:
        claims.append("optimizer_convergence")
    if not feasible:
        claims.append("feasible_point")
    return tuple(claims)


def _solve_count(
    *,
    problem: ProblemSpec,
    observations: Mapping[str, Any],
    parameter_refs: Sequence[str],
    bounds: Any,
    hard_constraints: Sequence[Any],
    solver_spec: Mapping[str, Any],
    policy: ApproximationPolicy,
) -> FeasibilityReport:
    _validate_count_problem(problem, policy)
    order = _normalize_parameter_order(parameter_refs)
    solver = _normalize_solver_spec(_MODE_COUNT, solver_spec)
    case = _count_case(problem, observations)
    caller_constraints = _normalize_hard_constraints(hard_constraints)
    declarations = _declared_parameters(problem, order)
    resolved_bounds = _count_bounds(declarations, order, bounds)
    initial = _count_initial(problem, order)
    _initial_in_bounds(initial, resolved_bounds)
    tolerance = float(solver["feasibility_tolerance"])
    objective_summary = _count_objective_summary(case, order, tolerance)
    bounds_report = {name: (lower, upper) for name, lower, upper in resolved_bounds}
    initial_vector = np.asarray([initial[name] for name in order], dtype=float)

    if case.effective_observations <= len(order):
        return _not_testable_report(
            mode=_MODE_COUNT,
            order=order,
            bounds=bounds_report,
            initial_parameters=initial,
            effective_observations=case.effective_observations,
            objective_spec=objective_summary,
            solver_spec=solver,
            policy=policy,
            input_problem_digest=problem.problem_digest,
            data_digest=case.data_digest,
            reason="insufficient_effective_observations",
        )

    solver_options = solver.get("solver")
    cache: dict[str, _CountEvaluation] = {}
    infeasible_evaluations = 0

    def evaluate(vector: np.ndarray) -> _CountEvaluation:
        nonlocal infeasible_evaluations
        key = np.asarray(vector, dtype=float).tobytes().hex()
        cached = cache.get(key)
        if cached is not None:
            return cached
        values = _settled_values(order, np.asarray(vector, dtype=float))
        bindings = dict(problem.parameter_bindings)
        bindings.update(values)
        candidate = problem.updated(parameter_bindings=bindings)
        compiled = compile(candidate, "ODE", solver_options)
        simulation = simulate(compiled)
        if isinstance(simulation, IncompleteResult):
            raise ContractError(ValidationReport(simulation.diagnostics))
        if not isinstance(simulation, SimulationResult):
            _fail("E-NUM-001", "/simulation", "a complete deterministic ODE trajectory",
                  type(simulation).__name__)
        checks = _evaluate_declared_constraints(compiled, simulation, case.data)
        checks.update(_evaluate_caller_constraints(caller_constraints, FrozenMap(values), tolerance))
        feasible = all(bool(item["satisfied"]) for item in checks.values())
        if feasible:
            likelihood = log_prob(case.kernel, case.data, simulation)
            negative = -float(likelihood.total)
            if not math.isfinite(negative):
                raise _NumericalUnresolved(
                    "/objective", "a finite negative conditional log-likelihood", negative,
                )
            objective = negative
        else:
            infeasible_evaluations += 1
            objective = math.inf
        evaluation = _CountEvaluation(
            parameters=values,
            objective=objective,
            feasible=feasible,
            checks=checks,
            problem_digest=candidate.problem_digest,
        )
        cache[key] = evaluation
        return evaluation

    try:
        initial_evaluation = evaluate(initial_vector)
    except _NumericalUnresolved as exc:
        return _build_report(
            status=TestStatus.NUMERICALLY_UNRESOLVED,
            mode=_MODE_COUNT,
            order=order,
            bounds=bounds_report,
            parameters=initial,
            feasible=False,
            objective_value=None,
            initial_parameters=initial,
            initial_objective=None,
            hard_constraints={},
            convergence={
                "success": False,
                "message": str(exc),
                "phase": "initial_evaluation",
                "feasibility_tolerance": tolerance,
                "objective_includes_hard_constraints": False,
            },
            effective_observations=case.effective_observations,
            objective_spec=objective_summary,
            solver_spec=solver,
            policy=policy,
            disabled_claims=_count_disabled_claims(converged=False, feasible=False),
            input_problem_digest=problem.problem_digest,
            data_digest=case.data_digest,
            candidate_problem_digest=None,
        )
    if not initial_evaluation.feasible:
        failing = sorted(name for name, item in initial_evaluation.checks.items() if not item["satisfied"])
        _fail(
            "E-STATE-001", "/constraints",
            "all declared and caller HARD constraints satisfied at the initial point", failing,
            remedy="HARD constraints are domain restrictions; a violating start is refused, not penalized.",
        )
    initial_objective = _finite_or_none(initial_evaluation.objective)

    def scalar(vector: np.ndarray) -> float:
        return evaluate(np.asarray(vector, dtype=float)).objective

    options = {
        "maxiter": int(solver["maxiter"]),
        "ftol": float(solver["ftol"]),
        "gtol": float(solver["gtol"]),
    }
    try:
        optimization = minimize(
            scalar, initial_vector, method="L-BFGS-B",
            bounds=[(lower, upper) for _name, lower, upper in resolved_bounds],
            options=options,
        )
    except _NumericalUnresolved as exc:
        return _build_report(
            status=TestStatus.NUMERICALLY_UNRESOLVED,
            mode=_MODE_COUNT,
            order=order,
            bounds=bounds_report,
            parameters=initial,
            feasible=False,
            objective_value=None,
            initial_parameters=initial,
            initial_objective=initial_objective,
            hard_constraints=initial_evaluation.checks,
            convergence={
                "success": False,
                "message": str(exc),
                "phase": "optimization",
                "infeasible_evaluations": infeasible_evaluations,
                "feasibility_tolerance": tolerance,
                "objective_includes_hard_constraints": False,
            },
            effective_observations=case.effective_observations,
            objective_spec=objective_summary,
            solver_spec=solver,
            policy=policy,
            disabled_claims=_count_disabled_claims(converged=False, feasible=False),
            input_problem_digest=problem.problem_digest,
            data_digest=case.data_digest,
            candidate_problem_digest=None,
        )
    final_vector = np.asarray(optimization.x, dtype=float)
    try:
        final = evaluate(final_vector)
    except _NumericalUnresolved as exc:
        return _build_report(
            status=TestStatus.NUMERICALLY_UNRESOLVED,
            mode=_MODE_COUNT,
            order=order,
            bounds=bounds_report,
            parameters=_settled_values(order, final_vector),
            feasible=False,
            objective_value=None,
            initial_parameters=initial,
            initial_objective=initial_objective,
            hard_constraints={},
            convergence={
                "success": False,
                "message": str(exc),
                "phase": "final_evaluation",
                "infeasible_evaluations": infeasible_evaluations,
                "feasibility_tolerance": tolerance,
                "objective_includes_hard_constraints": False,
            },
            effective_observations=case.effective_observations,
            objective_spec=objective_summary,
            solver_spec=solver,
            policy=policy,
            disabled_claims=_count_disabled_claims(converged=False, feasible=False),
            input_problem_digest=problem.problem_digest,
            data_digest=case.data_digest,
            candidate_problem_digest=None,
        )
    finite_final = math.isfinite(final.objective)
    bounds_satisfied = all(
        _matches_bounds(final.parameters[name], lower, upper, tolerance)
        for name, lower, upper in resolved_bounds
    )
    feasible = bool(final.feasible and bounds_satisfied)
    converged = bool(optimization.success)
    if not feasible:
        # A rejected candidate is a failed feasibility search, not a solver numeric defect.
        status = TestStatus.FAIL
    elif not finite_final:
        status = TestStatus.NUMERICALLY_UNRESOLVED
    elif not converged:
        status = TestStatus.FAIL
    else:
        status = TestStatus.PASS
    convergence = {
        "optimizer": "L-BFGS-B",
        "success": converged,
        "status": int(optimization.status),
        "message": str(optimization.message),
        "iterations": int(optimization.nit),
        "function_evaluations": int(optimization.nfev),
        "initial_objective": initial_objective,
        "final_objective": _finite_or_none(final.objective),
        "infeasible_evaluations": infeasible_evaluations,
        "bounds_satisfied": bounds_satisfied,
        "feasibility_tolerance": tolerance,
        "objective_includes_hard_constraints": False,
        "hard_constraints_are_domain_restrictions": True,
    }
    jacobian_evaluations = getattr(optimization, "njev", None)
    if jacobian_evaluations is not None:
        convergence["jacobian_evaluations"] = int(jacobian_evaluations)
    return _build_report(
        status=status,
        mode=_MODE_COUNT,
        order=order,
        bounds=bounds_report,
        parameters=final.parameters,
        feasible=feasible,
        objective_value=_finite_or_none(final.objective),
        initial_parameters=initial,
        initial_objective=initial_objective,
        hard_constraints=final.checks,
        convergence=convergence,
        effective_observations=case.effective_observations,
        objective_spec=objective_summary,
        solver_spec=solver,
        policy=policy,
        disabled_claims=_count_disabled_claims(converged=converged, feasible=feasible),
        input_problem_digest=problem.problem_digest,
        data_digest=case.data_digest,
        candidate_problem_digest=final.problem_digest,
    )


# ---------------------------------------------------------------------------
# Bounded callable route


def _callable_initial(
    order: tuple[str, ...],
    bounds: Sequence[tuple[str, float, float]],
    initial: Any,
) -> dict[str, float]:
    lower = {name: low for name, low, _upper in bounds}
    upper = {name: high for name, _low, high in bounds}
    if initial is None:
        return {name: 0.5 * (lower[name] + upper[name]) for name in order}
    if not isinstance(initial, Mapping):
        _fail("E-SCHEMA-001", "/objective_spec/initial", "a parameter-to-value mapping or None", initial)
    missing = sorted(set(order) - set(initial))
    if missing:
        _fail("E-SCHEMA-001", "/objective_spec/initial", "a value for every parameter", missing)
    unknown = sorted(set(initial) - set(order))
    if unknown:
        _fail("E-REF-001", "/objective_spec/initial", "only parameter IDs in parameter_refs", unknown)
    values: dict[str, float] = {}
    for name in order:
        value = _finite_real(initial[name], f"/objective_spec/initial/{name}")
        _initial_in_bounds({name: value}, ((name, lower[name], upper[name]),))
        values[name] = value
    return values


@dataclass
class _CallableEvaluation:
    parameters: dict[str, float]
    objective: float
    checks: dict[str, dict[str, Any]]


def _solve_callable(
    *,
    problem: ProblemSpec | None,
    observations: Mapping[str, Any] | None,
    parameter_refs: Sequence[str],
    bounds: Any,
    objective_spec: Mapping[str, Any],
    hard_constraints: Sequence[Any],
    solver_spec: Mapping[str, Any],
    policy: ApproximationPolicy,
) -> FeasibilityReport:
    if problem is not None:
        _fail(
            "E-SCHEMA-001", "/problem",
            "None for a bounded_callable objective", "a ProblemSpec",
            remedy="Use the synthetic_count route (or omit problem) for a bounded callable objective.",
        )
    if observations is not None:
        _fail(
            "E-SCHEMA-001", "/observations",
            "None for a bounded_callable objective", type(observations).__name__,
            remedy="Observation data are only used by the synthetic_count route.",
        )
    order = _normalize_parameter_order(parameter_refs)
    solver = _normalize_solver_spec(_MODE_CALLABLE, solver_spec)
    spec = _normalize_callable_objective_spec(objective_spec)
    objective = spec["objective"]
    resolved_bounds = _callable_bounds(order, bounds)
    initial = _callable_initial(order, resolved_bounds, spec["initial"])
    caller_constraints = _normalize_hard_constraints(hard_constraints)
    tolerance = float(solver["feasibility_tolerance"])
    bounds_report = {name: (lower, upper) for name, lower, upper in resolved_bounds}
    objective_summary = FrozenMap({
        "kind": _MODE_CALLABLE,
        "objective_ref": _callable_ref(objective),
        "objective_form": "deterministic scalar callable over an immutable parameter mapping",
        "hard_constraint_form": "caller inequality residuals g(theta) >= 0",
        "hard_constraints_in_objective": False,
        "caller_hard_constraints": len(caller_constraints),
        "feasibility_tolerance": tolerance,
    })

    def settled(vector: np.ndarray) -> dict[str, float]:
        return _settled_values(order, np.asarray(vector, dtype=float))

    def objective_at(vector: np.ndarray) -> float:
        parameters = FrozenMap(settled(vector))
        try:
            raw = objective(parameters)
        except _NumericalUnresolved:
            raise
        except Exception as exc:  # noqa: BLE001 - surfaced as a resolution failure below
            raise _NumericalUnresolved(
                "/objective_spec/objective", "a deterministic scalar callable", type(exc).__name__,
            ) from exc
        if representable_float(raw) is None:
            raise _NumericalUnresolved(
                "/objective_spec/objective", "a finite real scalar", raw,
            )
        return float(raw)

    def checks_at(vector: np.ndarray) -> dict[str, dict[str, Any]]:
        parameters = FrozenMap(settled(vector))
        return _evaluate_caller_constraints(caller_constraints, parameters, tolerance)

    def evaluate(vector: np.ndarray) -> _CallableEvaluation:
        parameters = settled(vector)
        return _CallableEvaluation(
            parameters=parameters,
            objective=objective_at(vector),
            checks=checks_at(vector),
        )

    try:
        initial_evaluation = evaluate(np.asarray([initial[name] for name in order], dtype=float))
    except _NumericalUnresolved as exc:
        return _build_report(
            status=TestStatus.NUMERICALLY_UNRESOLVED,
            mode=_MODE_CALLABLE,
            order=order,
            bounds=bounds_report,
            parameters=initial,
            feasible=False,
            objective_value=None,
            initial_parameters=initial,
            initial_objective=None,
            hard_constraints={},
            convergence={
                "success": False,
                "message": str(exc),
                "phase": "initial_evaluation",
                "feasibility_tolerance": tolerance,
                "objective_includes_hard_constraints": False,
            },
            effective_observations=None,
            objective_spec=objective_summary,
            solver_spec=solver,
            policy=policy,
            disabled_claims=_count_disabled_claims(converged=False, feasible=False),
            input_problem_digest=None,
            data_digest=None,
            candidate_problem_digest=None,
        )

    constraints_arg: list[dict[str, Any]] = []
    for constraint in caller_constraints:
        def residual(vector: np.ndarray, constraint: _CallerConstraint = constraint) -> float:
            parameters = FrozenMap(settled(vector))
            try:
                raw = constraint.residual(parameters)
            except _NumericalUnresolved:
                raise
            except Exception as exc:  # noqa: BLE001 - resolution failure during the search
                raise _NumericalUnresolved(
                    f"/hard_constraints/{constraint.id}/residual",
                    "a deterministic finite scalar residual", type(exc).__name__,
                ) from exc
            if representable_float(raw) is None:
                raise _NumericalUnresolved(
                    f"/hard_constraints/{constraint.id}/residual",
                    "a finite real scalar residual", raw,
                )
            return float(raw)

        constraints_arg.append({"type": "ineq", "fun": residual})

    options = {"maxiter": int(solver["maxiter"]), "ftol": float(solver["ftol"])}
    try:
        optimization = minimize(
            objective_at,
            np.asarray([initial[name] for name in order], dtype=float),
            method="SLSQP",
            bounds=[(lower, upper) for _name, lower, upper in resolved_bounds],
            constraints=constraints_arg,
            options=options,
        )
        final = evaluate(np.asarray(optimization.x, dtype=float))
    except _NumericalUnresolved as exc:
        return _build_report(
            status=TestStatus.NUMERICALLY_UNRESOLVED,
            mode=_MODE_CALLABLE,
            order=order,
            bounds=bounds_report,
            parameters=initial,
            feasible=False,
            objective_value=None,
            initial_parameters=initial,
            initial_objective=_finite_or_none(initial_evaluation.objective),
            hard_constraints=initial_evaluation.checks,
            convergence={
                "success": False,
                "message": str(exc),
                "phase": "optimization",
                "feasibility_tolerance": tolerance,
                "objective_includes_hard_constraints": False,
            },
            effective_observations=None,
            objective_spec=objective_summary,
            solver_spec=solver,
            policy=policy,
            disabled_claims=_count_disabled_claims(converged=False, feasible=False),
            input_problem_digest=None,
            data_digest=None,
            candidate_problem_digest=None,
        )

    bounds_satisfied = all(
        _matches_bounds(final.parameters[name], lower, upper, tolerance)
        for name, lower, upper in resolved_bounds
    )
    feasible = bool(
        bounds_satisfied and all(bool(item["satisfied"]) for item in final.checks.values())
    )
    converged = bool(optimization.success)
    if not feasible or not converged:
        status = TestStatus.FAIL
    else:
        status = TestStatus.PASS
    convergence = {
        "optimizer": "SLSQP",
        "success": converged,
        "status": int(optimization.status),
        "message": str(optimization.message),
        "iterations": int(optimization.nit),
        "function_evaluations": int(optimization.nfev),
        "initial_objective": _finite_or_none(initial_evaluation.objective),
        "final_objective": _finite_or_none(final.objective),
        "bounds_satisfied": bounds_satisfied,
        "feasibility_tolerance": tolerance,
        "objective_includes_hard_constraints": False,
        "hard_constraints_are_solver_inequalities": True,
    }
    jacobian_evaluations = getattr(optimization, "njev", None)
    if jacobian_evaluations is not None:
        convergence["jacobian_evaluations"] = int(jacobian_evaluations)
    return _build_report(
        status=status,
        mode=_MODE_CALLABLE,
        order=order,
        bounds=bounds_report,
        parameters=final.parameters,
        feasible=feasible,
        objective_value=_finite_or_none(final.objective),
        initial_parameters=initial,
        initial_objective=_finite_or_none(initial_evaluation.objective),
        hard_constraints=final.checks,
        convergence=convergence,
        effective_observations=None,
        objective_spec=objective_summary,
        solver_spec=solver,
        policy=policy,
        disabled_claims=_count_disabled_claims(converged=converged, feasible=feasible),
        input_problem_digest=None,
        data_digest=None,
        candidate_problem_digest=None,
    )


# ---------------------------------------------------------------------------
# Public API


def solve_feasible_parameters(
    problem: ProblemSpec | None = None,
    observations: Mapping[str, Any] | None = None,
    parameter_refs: Sequence[str] = (),
    bounds: Mapping[str, tuple[float | None, float | None]] | None = None,
    objective_spec: Mapping[str, Any] | None = None,
    hard_constraints: Sequence[Any] = (),
    solver_spec: Mapping[str, Any] | None = None,
    approximation_policy: ApproximationPolicy | str | None = None,
) -> FeasibilityReport:
    """Find one bounded parameter point satisfying explicit HARD constraints.

    Two synthetic routes are dispatched from the ``problem`` argument:

    * ``problem`` is a :class:`~cytoweave.specs.ProblemSpec` --
      ``synthetic_count``.  ``observations`` must be the count-data mapping used
      by the legacy ``cytoweave.fit`` (``kernel_ref``, ``values``, ``axes``,
      ``unit``, ``times`` and optionally ``missing_mask``).  The objective is
      the conditional count negative log-likelihood; declared HARD constraints
      are checked on the candidate trajectory and rejected, never penalized.
      The search is refused with ``NOT_TESTABLE`` when
      ``effective_observations <= len(parameter_refs)``.
    * ``problem`` is ``None`` -- ``bounded_callable``.  ``objective_spec`` must
      provide ``{"kind": "bounded_callable", "objective": callable}`` and may
      provide ``"initial"``.  ``bounds`` must give a finite ``(lower, upper)``
      interval for every reference.  Caller HARD constraints are inequality
      residuals ``g(theta) >= 0`` enforced by SLSQP.  Objective values are
      passed an immutable parameter mapping, so they cannot mutate the report
      inputs.

    HARD constraints are domain restrictions: a candidate that violates one is
    rejected from the admissible set and never charged a penalty term.  The
    returned point is a *feasible point*, not an optimum certificate, a fit, an
    identifiable combination, or a real-data result; see
    :attr:`FeasibilityReport.disabled_claims`.

    This entry point is intentionally not re-exported from ``cytoweave``: use
    ``from cytoweave.feasibility import solve_feasible_parameters``.  It is a
    non-biological synthetic qualification tool, not a target or intervention
    optimizer.
    """

    policy = _normalize_policy(approximation_policy)
    if problem is None:
        return _solve_callable(
            problem=problem,
            observations=observations,
            parameter_refs=parameter_refs,
            bounds=bounds,
            objective_spec=objective_spec,
            hard_constraints=hard_constraints,
            solver_spec=solver_spec,
            policy=policy,
        )
    if not isinstance(problem, ProblemSpec):
        _fail(
            "E-SCHEMA-001", "/problem",
            "ProblemSpec for synthetic_count or None for bounded_callable",
            type(problem).__name__,
        )
    # Validate a supplied count objective spec before doing any expensive work.
    _normalize_count_objective_spec(objective_spec)
    return _solve_count(
        problem=problem,
        observations=observations,
        parameter_refs=parameter_refs,
        bounds=bounds,
        hard_constraints=hard_constraints,
        solver_spec=solver_spec,
        policy=policy,
    )


__all__ = [
    "FeasibilityReport",
    "solve_feasible_parameters",
]
