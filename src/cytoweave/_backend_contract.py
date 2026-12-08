"""Explicit internal backend contract shared by compilation and solver frontends.

This private module owns the rules that more than one backend-facing module must
apply identically:

* the declared-output-unit classification used by ``specs`` validation and by
  the ``backends`` output-semantics projection;
* solver-option normalisation/tolerance validation and the finite-float gate;
* the immutable-parameter, state-vector and result helpers that ``analysis``,
  ``dae`` and ``spatial`` previously imported from ``backends`` privately.

Moving them here removes the ``backends <-> dae/spatial`` private-import
coupling while keeping every diagnostic code/path, numeric result and public
signature unchanged.  ``backends`` re-imports these same objects, so behaviour
never depends on which module a frontend imported them from.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import numbers
from typing import TYPE_CHECKING, Any

import numpy as np

from ._numeric import representable_scalar_or_array
from .errors import Diagnostic, DiagnosticStage, Severity, contract_error
from .specs import (
    ParameterSpec,
    ProblemSpec,
    binding_value_in_declared_unit,
    normalized_parameter_bindings,
)
from .units import UnitParseError, parse_unit

if TYPE_CHECKING:  # pragma: no cover - contains only annotations
    from .backends import CompiledProblem, IncompleteResult


# --------------------------------------------------------------------------
# Unit classification
# --------------------------------------------------------------------------

# The mapping vocabulary is a policy, not a numeric heuristic: an output unit is
# either a pure scale of the declared unit or an amount per ``volume_unit``.
_PROPORTIONAL_UNIT_KIND = "proportional"
_CONCENTRATION_UNIT_KIND = "concentration"
_DEFAULT_VOLUME_UNIT = "L"


def _mapped_unit_kind(
    declared_unit: Any, target_unit: Any, *, volume_unit: str = _DEFAULT_VOLUME_UNIT,
) -> str | None:
    """Classify a declared mapped output unit relative to the declared unit.

    Returns ``"proportional"`` for a pure scale of the declared unit,
    ``"concentration"`` for an amount-per-``volume_unit`` unit, or ``None`` when
    the target is not a defensible image of the declared unit.  This is an
    explicit structural classification, never inferred from a positive real
    value; ``volume_unit`` makes the amount-per-volume policy a parameter instead
    of a literal hidden in two clones.
    """

    try:
        declared = parse_unit(declared_unit)
        target = parse_unit(target_unit)
        concentration = declared / parse_unit(volume_unit)
    except (UnitParseError, TypeError, ValueError):
        return None
    if target.dimensions == declared.dimensions:
        return _PROPORTIONAL_UNIT_KIND
    if target.dimensions == concentration.dimensions:
        return _CONCENTRATION_UNIT_KIND
    return None


# --------------------------------------------------------------------------
# Solver options and tolerances
# --------------------------------------------------------------------------

_ODE_METHODS = frozenset({"RK45", "RK23", "DOP853", "Radau", "BDF", "LSODA"})


def _finite_float(value: Any) -> bool:
    """Return whether ``value`` is a real number representable as a finite float.

    ``float(10**400)`` raises ``OverflowError``; a compilation validator must
    classify such a field as an ``E-NUM-001`` diagnostic rather than leak a
    Python error to the caller.
    """

    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError):
        return False


def _diagnostic(
    code: str, path: str, expected: Any, actual: Any, *,
    stage: DiagnosticStage | str = DiagnosticStage.COMPILE,
    severity: Severity = Severity.ERROR,
    remedy: str = "",
) -> Diagnostic:
    return Diagnostic(
        code=code, severity=severity, stage=stage, path=path,
        object_ref=None, expected=expected, actual=actual,
        blocking_scope=stage if severity is Severity.ERROR else None,
        claim_ids=(), remedy=remedy,
    )


def _default_solver(name: str, problem: ProblemSpec) -> dict[str, Any]:
    if name in {"ODE", "DDE", "DAE", "RD_PDE"}:
        return {"method": "RK45", "rtol": 1e-7, "atol": 1e-9, "max_step": None}
    if name == "SSA":
        return {"method": "direct", "max_steps": 1_000_000}
    t0, t1 = problem.time_span
    return {
        "method": "euler_maruyama", "dt": (t1 - t0) / 1000.0,
        "max_steps": 1_000_000, "rtol": None, "atol": None,
    }


def _normalise_solver(name: str, problem: ProblemSpec, solver: Any) -> dict[str, Any]:
    if solver is None:
        return _default_solver(name, problem)
    if isinstance(solver, str):
        solver = {"method": solver}
    if not isinstance(solver, Mapping):
        raise contract_error(
            "E-SCHEMA-001", "/solver", "a solver name or immutable option mapping", solver,
            stage="compile",
        )
    result = _default_solver(name, problem)
    result.update(dict(solver))
    if name == "SSA" and result["method"] in {"direct", "DIRECT"}:
        result["method"] = "direct"
    if name == "CLE" and result["method"] in {"euler_maruyama", "Euler-Maruyama", "EM"}:
        result["method"] = "euler_maruyama"
    return result


def _validate_solver(name: str, solver: Mapping[str, Any]) -> list[Diagnostic]:
    errors: list[Diagnostic] = []
    continuous = name in {"ODE", "DDE", "DAE", "RD_PDE"}
    allowed = {
        "ODE": {"method", "rtol", "atol", "max_step"},
        "DDE": {"method", "rtol", "atol", "max_step"},
        "DAE": {"method", "rtol", "atol", "max_step"},
        "RD_PDE": {"method", "rtol", "atol", "max_step"},
        "SSA": {"method", "max_steps"},
        "CLE": {"method", "dt", "max_steps", "rtol", "atol"},
    }[name]
    for key in sorted(set(solver) - allowed):
        errors.append(_diagnostic("E-CAP-001", f"/solver/{key}", "a supported explicit option", key))
    method = solver.get("method")
    valid_method = method in _ODE_METHODS if continuous else method == ("direct" if name == "SSA" else "euler_maruyama")
    if not valid_method:
        errors.append(_diagnostic("E-CAP-001", "/solver/method", "a method native to the selected backend", method))
    if continuous:
        for key in ("rtol", "atol"):
            value = solver.get(key)
            if not _finite_float(value) or value <= 0:
                errors.append(_diagnostic("E-NUM-001", f"/solver/{key}", "a finite positive tolerance", value))
        max_step = solver.get("max_step")
        if max_step is not None and (not _finite_float(max_step) or max_step <= 0):
            errors.append(_diagnostic("E-NUM-001", "/solver/max_step", "None or a finite positive step", max_step))
    else:
        max_steps = solver.get("max_steps")
        if not _finite_float(max_steps) or not isinstance(max_steps, numbers.Integral) or max_steps <= 0:
            errors.append(_diagnostic("E-NUM-001", "/solver/max_steps", "a positive integer", max_steps))
    if name == "CLE":
        dt = solver.get("dt")
        if not _finite_float(dt) or dt <= 0:
            errors.append(_diagnostic("E-NUM-001", "/solver/dt", "a finite positive fixed step", dt))
        # Recorded for provenance/reproducibility; fixed-step EM is not adaptive.
        for key in ("rtol", "atol"):
            value = solver.get(key)
            if value is not None and (not _finite_float(value) or value <= 0):
                errors.append(_diagnostic("E-NUM-001", f"/solver/{key}", "None or a finite positive recorded tolerance", value))
    return errors


# --------------------------------------------------------------------------
# State domains and immutable parameter bindings
# --------------------------------------------------------------------------


def _domain_kind(domain: str) -> str:
    compact = domain.strip().lower().replace(" ", "").replace("_", "")
    compact = compact.replace("{", "").replace("}", "").replace("\\", "")
    if compact in {"nonnegativeinteger", "z>=0", "z0", "z0+", "nonnegativeint", "moleculecount"}:
        return "nonnegative_integer"
    if compact in {"integer", "z"}:
        return "integer"
    if compact in {"nonnegative", "nonnegativereal", "r>=0", "r0", "r0+"}:
        return "nonnegative_real"
    if compact in {"positive", "positivereal", "r>0"}:
        return "positive"
    if compact in {"unitinterval", "[0,1]", "probability", "proportion"}:
        return "unit_interval"
    return "other"


def _state_domain_error(model: Any, x: np.ndarray, *, discrete: bool) -> str | None:
    for index, variable_id in enumerate(model.state_order):
        variable = next(item for item in model.variables if item.id == variable_id)
        value = float(x[index])
        if not math.isfinite(value):
            return f"{variable_id} is not finite: {value!r}"
        kind = _domain_kind(variable.domain)
        bad = False
        if kind == "nonnegative_integer":
            bad = value < 0 or (discrete and not value.is_integer())
        elif kind == "integer":
            bad = discrete and not value.is_integer()
        elif kind == "nonnegative_real":
            bad = value < 0
        elif kind == "positive":
            bad = value <= 0
        elif kind == "unit_interval":
            bad = not 0.0 <= value <= 1.0
        if bad:
            return f"{variable_id}={value!r} violates {variable.domain} (discrete={discrete})"
    return None


def _state_vector(compiled: CompiledProblem, x: Any, *, discrete: bool = False) -> np.ndarray:
    # Report a float-unrepresentable state (e.g. 10**400) before NumPy conversion
    # can overflow; NaN/Inf keep the state-domain diagnostic below.
    if not np.all(representable_scalar_or_array(x, allow_non_finite=True)):
        raise contract_error("E-NUM-001", "/x", "a real numeric state vector representable as float", x, stage="run")
    array = np.asarray(x, dtype=float)
    expected = (len(compiled.problem.model.state_order),)
    if array.shape != expected:
        raise contract_error("E-SCHEMA-001", "/x", f"shape {expected} in fixed state order", array.shape, stage="run")
    error = _state_domain_error(compiled.problem.model, array, discrete=discrete)
    if error is not None:
        raise contract_error("E-STATE-001", "/x", "a finite state inside every declared domain", error, stage="run")
    return array


def _time_varying_input(value: Any) -> bool:
    if callable(value):
        return True
    if isinstance(value, Mapping):
        if any(key in value for key in ("times", "time", "values", "interpolant", "schedule", "kind")):
            return value.get("kind", "time_varying") != "constant"
        return any(_time_varying_input(item) for item in value.values())
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return True
    return not isinstance(value, numbers.Real) or isinstance(value, bool)


def _bound_theta(problem: ProblemSpec) -> dict[str, Any]:
    return normalized_parameter_bindings(problem)


def _same_mapping(left: Any, right: Mapping[str, Any]) -> bool:
    if not isinstance(left, Mapping) or set(left) != set(right):
        return False
    for key in left:
        a, b = left[key], right[key]
        if isinstance(a, Mapping) and "value" in a:
            a = a["value"]
        try:
            if not bool(np.array_equal(np.asarray(a), np.asarray(b))):
                return False
        except (TypeError, ValueError):
            if a != b:
                return False
    return True


def _normalized_theta(problem: ProblemSpec, theta: Mapping[str, Any]) -> dict[str, Any]:
    parameters = {
        item.id: item for item in problem.model.parameters if isinstance(item, ParameterSpec)
    }
    result: dict[str, Any] = {}
    for name, binding in theta.items():
        parameter = parameters.get(name)
        result[name] = (
            binding_value_in_declared_unit(parameter, binding) if parameter is not None else binding
        )
    return result


def _runtime_environment(
    compiled: CompiledProblem, theta: Any, context: Any, u: Any,
) -> tuple[dict[str, Any], Any, Any]:
    bound = _bound_theta(compiled.problem)
    if theta is not None and not _same_mapping(_normalized_theta(compiled.problem, theta), bound):
        raise contract_error(
            "E-REF-001", "/theta", "the exact read-only parameter bindings in CompiledProblem", theta,
            stage="run", remedy="Derive and compile a new ProblemSpec for a parameter scan or intervention.",
        )
    if context is not None and context != compiled.problem.context:
        raise contract_error("E-CONTEXT-001", "/context", "the compiled context", context, stage="run")
    if u is not None and u != compiled.problem.inputs:
        raise contract_error("E-REF-001", "/u", "the compiled inputs", u, stage="run")
    return bound, compiled.problem.context, compiled.problem.inputs


# --------------------------------------------------------------------------
# Shared result projection
# --------------------------------------------------------------------------


def _result_fields(compiled: CompiledProblem, rng_metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Return the shared result projection; success and truncation reuse it.

    ``units`` and ``validity_domain`` are derived from the compiled per-state
    ``output_semantics`` rather than copied from ``VariableSpec`` labels, so a
    volume-scaled run never reports the declared count unit silently.
    """

    semantics = tuple(compiled.output_semantics)
    return {
        "time_axis": "time", "state_axis": tuple(compiled.problem.model.state_order),
        "units": tuple(item.unit for item in semantics),
        "validity_domain": tuple(item.validity_domain for item in semantics),
        "output_semantics": semantics,
        "backend": compiled.backend, "solver": compiled.solver, "precision": compiled.precision,
        "model_digest": compiled.model_digest, "problem_digest": compiled.problem_digest,
        "compiled_digest": compiled.digest, "rng_metadata": rng_metadata,
    }


def _incomplete(
    compiled: CompiledProblem, time: Sequence[float], states: Any, event_log: Sequence[Any],
    diagnostics: Sequence[Diagnostic], rng_metadata: Mapping[str, Any], reason: str,
) -> IncompleteResult:
    # The concrete result class belongs to ``backends``; import it lazily so this
    # contract module stays importable while ``backends`` itself is initialising.
    from .backends import IncompleteResult

    return IncompleteResult(
        kind="incomplete", time=np.asarray(time), states=np.asarray(states),
        axes=("time", "state"), event_log=tuple(event_log), diagnostics=tuple(diagnostics),
        reason=reason, **_result_fields(compiled, rng_metadata),
    )
