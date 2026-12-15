"""Compilation gates and reaction-derived ODE, DDE, SSA and CLE backends.

The first DDE slice implements fixed discrete delays in rate arguments and
pure-data constant histories by the method of steps.  It is not a completion-
delay event queue, delay-SSA, DAE, or a delay-eigenvalue solver.

A :class:`CompiledProblem` is the sole runtime source of initial state, bound
parameters, inputs, scheduled events and numerical settings.  In particular,
this module never derives a continuous right-hand side by differencing discrete
propensities: every continuous quantity is evaluated by the reaction core with
``continuous=True``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import numbers
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp

from ._backend_contract import (
    _bound_theta,
    _diagnostic,
    _domain_kind,
    _finite_float,
    _incomplete,
    _mapped_unit_kind as _shared_mapped_unit_kind,
    _normalise_solver,
    _result_fields,
    _runtime_environment,
    _state_domain_error,
    _state_vector,
    _time_varying_input,
    _validate_solver,
)
from ._numeric import float_or_none, readonly_array
from .errors import (
    ContractError,
    Diagnostic,
    DiagnosticStage,
    FrozenMap,
    Severity,
    ValidationReport,
    contract_error,
    freeze_value,
)
from .specs import (
    binding_value_in_declared_unit,
    ApproximationPolicy,
    ApproximationRecord,
    BackendCapability,
    Capability,
    HistoryInitial,
    ProblemSpec,
    ReactionSpec,
    RegulationSpec,
    StateInitial,
    stable_digest,
    validate_problem,
)
from .units import UnitParseError, compatible, parse_unit


BACKEND_VERSION = "1.0.0"
_SUPPORTED_BACKENDS = frozenset({"ODE", "DDE", "DAE", "RD_PDE", "SSA", "CLE"})


def _reaction_core() -> Any:
    # Imported lazily so declaration/capability inspection remains independent of
    # optional runtime imports, and so there is exactly one reaction-core module.
    from . import reaction

    return reaction


def _backend_name(backend: Any) -> str | None:
    if isinstance(backend, BackendCapability):
        backend = backend.backend_id
    if not isinstance(backend, str):
        return None
    name = backend.strip().upper()
    aliases = {"SDE/CLE": "CLE", "EULER-MARUYAMA": "CLE", "DIRECT": "SSA"}
    return aliases.get(name, name)


def backend_capability(backend: str) -> BackendCapability:
    """Return the immutable, machine-readable capability declaration."""

    name = _backend_name(backend)
    if name not in _SUPPORTED_BACKENDS:
        raise contract_error(
            "E-CAP-001", "/backend", "ODE, DDE, DAE, RD_PDE, SSA, or CLE", backend,
            stage="compile", remedy="CME/FPE and generic SDE backends are not implemented.",
        )
    if name == "RD_PDE":
        return BackendCapability(
            backend_id="RD_PDE", version=BACKEND_VERSION,
            state_kinds=("continuous_spatial_field",),
            supports_history=Capability.UNSUPPORTED,
            supports_events=Capability.UNSUPPORTED,
            supports_time_dependent_rates=Capability.NATIVE,
            supports_density=Capability.UNSUPPORTED,
            supports_spatial_field=Capability.NATIVE,
            supports_algebraic_init=Capability.UNSUPPORTED,
            supports_exact_jump=Capability.UNSUPPORTED,
            supports_ito=Capability.UNSUPPORTED,
            supports_stratonovich=Capability.UNSUPPORTED,
            boundary_types=("dirichlet", "neumann", "robin", "periodic"),
            supports_sensitivity=Capability.UNSUPPORTED,
            max_dim=1, approximation_policy=ApproximationPolicy.ALLOW_WITH_RECORD,
        )
    if name == "DAE":
        return BackendCapability(
            backend_id="DAE", version=BACKEND_VERSION,
            state_kinds=("continuous_dynamic_state", "continuous_algebraic_state"),
            supports_history=Capability.UNSUPPORTED,
            supports_events=Capability.UNSUPPORTED,
            supports_time_dependent_rates=Capability.NATIVE,
            supports_density=Capability.UNSUPPORTED,
            supports_spatial_field=Capability.UNSUPPORTED,
            supports_algebraic_init=Capability.NATIVE,
            supports_exact_jump=Capability.UNSUPPORTED,
            supports_ito=Capability.UNSUPPORTED,
            supports_stratonovich=Capability.UNSUPPORTED,
            boundary_types=(), supports_sensitivity=Capability.UNSUPPORTED,
            max_dim=None, approximation_policy=ApproximationPolicy.ALLOW_WITH_RECORD,
        )
    if name in {"ODE", "DDE"}:
        delayed = name == "DDE"
        return BackendCapability(
            backend_id=name, version=BACKEND_VERSION,
            state_kinds=("continuous_state", "count_with_continuous_extension"),
            supports_history=Capability.NATIVE if delayed else Capability.UNSUPPORTED,
            supports_events=Capability.UNSUPPORTED if delayed else Capability.NATIVE,
            supports_time_dependent_rates=Capability.NATIVE,
            supports_density=Capability.UNSUPPORTED,
            supports_spatial_field=Capability.UNSUPPORTED,
            supports_algebraic_init=Capability.UNSUPPORTED,
            supports_exact_jump=Capability.UNSUPPORTED,
            supports_ito=Capability.UNSUPPORTED,
            supports_stratonovich=Capability.UNSUPPORTED,
            boundary_types=(),
            supports_sensitivity=Capability.UNSUPPORTED if delayed else Capability.DERIVED,
            max_dim=None, approximation_policy=ApproximationPolicy.ALLOW_WITH_RECORD,
        )
    if name == "SSA":
        return BackendCapability(
            backend_id="SSA", version=BACKEND_VERSION,
            state_kinds=("nonnegative_integer_count",),
            supports_history=Capability.UNSUPPORTED,
            supports_events=Capability.NATIVE,
            # Explicit time nodes remain unsupported; scheduled events create
            # piecewise-homogeneous segments handled at exact event boundaries.
            supports_time_dependent_rates=Capability.UNSUPPORTED,
            supports_density=Capability.UNSUPPORTED,
            supports_spatial_field=Capability.UNSUPPORTED,
            supports_algebraic_init=Capability.UNSUPPORTED,
            supports_exact_jump=Capability.NATIVE,
            supports_ito=Capability.UNSUPPORTED,
            supports_stratonovich=Capability.UNSUPPORTED,
            boundary_types=(), supports_sensitivity=Capability.UNSUPPORTED,
            max_dim=None, approximation_policy=ApproximationPolicy.FORBID,
        )
    return BackendCapability(
        backend_id="CLE", version=BACKEND_VERSION,
        state_kinds=("continuous_state", "count_scale_ito_approximation", "concentration_with_volume"),
        supports_history=Capability.UNSUPPORTED,
        supports_events=Capability.NATIVE,
        supports_time_dependent_rates=Capability.NATIVE,
        supports_density=Capability.UNSUPPORTED,
        supports_spatial_field=Capability.UNSUPPORTED,
        supports_algebraic_init=Capability.UNSUPPORTED,
        supports_exact_jump=Capability.UNSUPPORTED,
        supports_ito=Capability.NATIVE,
        supports_stratonovich=Capability.UNSUPPORTED,
        boundary_types=(), supports_sensitivity=Capability.UNSUPPORTED,
        max_dim=None, approximation_policy=ApproximationPolicy.ALLOW_WITH_RECORD,
    )


def ode_capability() -> BackendCapability:
    return backend_capability("ODE")


def dde_capability() -> BackendCapability:
    return backend_capability("DDE")


def ssa_capability() -> BackendCapability:
    return backend_capability("SSA")


def cle_capability() -> BackendCapability:
    return backend_capability("CLE")


capability_for = backend_capability


# Explicit per-state output semantics.  The representation vocabulary is a
# small fixed table rather than a guess from strings: a count state, a
# same-scale continuous extension, a volume-scaled continuous state, and the
# field/DAE projections each have their own name.  ``UNDETERMINED_UNIT`` is the
# only unit reported for a volume-scaled state whose record does not declare an
# output unit, so the declared count unit is never silently reused.
UNDETERMINED_UNIT = "undetermined"

_COUNT_REPRESENTATION = "count"
_CONTINUOUS_REPRESENTATION = "continuous_state"
_SCALED_REPRESENTATION = "scaled_continuous"
_CONCENTRATION_REPRESENTATION = "concentration"
_SPATIAL_REPRESENTATION = "spatial_field"
_DAE_REPRESENTATION = "dae_continuous_state"

_BACKEND_REPRESENTATIONS = {
    "SSA": _COUNT_REPRESENTATION,
    "ODE": _CONTINUOUS_REPRESENTATION,
    "DDE": _CONTINUOUS_REPRESENTATION,
    "CLE": _CONTINUOUS_REPRESENTATION,
    "DAE": _DAE_REPRESENTATION,
    "RD_PDE": _SPATIAL_REPRESENTATION,
}

# Discrete integer domains become their continuous extent under an ODE/CLE
# projection; declarations that are already continuous are kept verbatim.
_CONTINUOUS_DOMAINS = {
    "nonnegative_integer": "nonnegative_real",
    "integer": "real",
}


@dataclass(frozen=True)
class StateOutputSemantics:
    """Declared meaning of one result state axis entry.

    ``representation``, ``unit``, ``validity_domain`` and ``mapping`` describe
    what the computed numbers are, not merely what was declared.  An
    ``IncompleteResult`` carries exactly the same projection as a successful
    ``SimulationResult`` for the same compiled problem.
    """

    state_id: str
    representation: str
    unit: str
    unit_determined: bool
    validity_domain: str
    continuation: str
    approximation_ids: tuple[str, ...] = ()
    mapping: str | None = None
    volume: float | None = None
    exact: bool = False
    jump_semantics: str = "none"

    def __post_init__(self) -> None:
        object.__setattr__(self, "approximation_ids", tuple(self.approximation_ids))


def _continuous_domain(domain: Any) -> str:
    if not isinstance(domain, str) or not domain:
        return "declared_domain"
    return _CONTINUOUS_DOMAINS.get(_domain_kind(domain), domain)


def _mapped_unit_kind(declared_unit: Any, target_unit: Any) -> str | None:
    """Backend adapter for the shared declared-output-unit classification."""

    return _shared_mapped_unit_kind(declared_unit, target_unit)


def _jump_semantics(problem: ProblemSpec, backend: str) -> str:
    if not problem.scheduled_events:
        return "none"
    if backend == "SSA":
        return "exact_count_jumps"
    return "deterministic_event_jumps"


def _output_semantics(
    problem: ProblemSpec, backend: str, approximations: Sequence[Any],
) -> tuple[StateOutputSemantics, ...]:
    """Project each state axis to an explicit result representation.

    The projection is derived only from the declared ``VariableSpec`` and the
    problem's ``ApproximationRecord`` fields.  It never infers a concentration
    or density unit from a positive real number: a record that applies
    ``x = X/Omega`` must declare the mapped unit, otherwise the reported unit is
    the explicit ``UNDETERMINED_UNIT`` marker.

    The derived ``approximation_ids`` label is sorted by ID so that two
    semantically equal problems whose approximation records are merely permuted
    expose the same label; the declaration tuple itself is not reordered.
    """

    model = problem.model
    variables = {item.id: item for item in model.variables}
    scaled_records = tuple(
        record for record in approximations
        if isinstance(record, ApproximationRecord) and record.volume is not None
    )
    # Only this derived display tuple is canonicalised.  Everything else below
    # (volumes, mappings, declaration order) keeps the declared sequence.
    derived_approximation_ids = tuple(sorted(
        record.id for record in scaled_records if isinstance(record.id, str)
    ))
    volume = float(scaled_records[0].volume) if scaled_records else None
    if backend == "SSA":
        volume = None  # exact count process: no volume scaling may be applied
    base = _BACKEND_REPRESENTATIONS.get(backend, _CONTINUOUS_REPRESENTATION)
    mapping_text: str | None = None
    declared_targets: dict[str, str] = {}
    if volume is not None:
        for record in scaled_records:
            scaling = record.scaling if isinstance(record.scaling, Mapping) else None
            if mapping_text is None and isinstance(scaling, Mapping):
                candidate = scaling.get("state")
                if isinstance(candidate, str) and candidate.strip():
                    mapping_text = candidate
            units = record.units if isinstance(record.units, Mapping) else {}
            for ref, expression in units.items():
                if isinstance(ref, str) and isinstance(expression, str) and ref not in declared_targets:
                    declared_targets[ref] = expression
        if mapping_text is None:
            mapping_text = "x=X/Omega"

    semantics: list[StateOutputSemantics] = []
    for state_id in model.state_order:
        variable = variables[state_id]
        declared_unit = variable.unit
        declared_domain = variable.domain
        if backend == "SSA":
            semantics.append(StateOutputSemantics(
                state_id=state_id,
                representation=_COUNT_REPRESENTATION,
                unit=declared_unit,
                unit_determined=True,
                validity_domain=declared_domain if isinstance(declared_domain, str) else "declared_domain",
                continuation="exact",
                exact=True,
                jump_semantics="exact_count_jumps" if problem.scheduled_events else "none",
            ))
            continue
        if volume is None:
            continuation = (
                "spatial_finite_volume_extension" if backend == "RD_PDE"
                else "continuous_extension"
            )
            semantics.append(StateOutputSemantics(
                state_id=state_id,
                representation=base,
                unit=declared_unit,
                unit_determined=True,
                validity_domain=_continuous_domain(declared_domain),
                continuation=continuation,
                jump_semantics=_jump_semantics(problem, backend),
            ))
            continue
        target_unit = declared_targets.get(state_id)
        if target_unit is None:
            representation = _SCALED_REPRESENTATION
            unit = UNDETERMINED_UNIT
            unit_determined = False
        else:
            kind = _mapped_unit_kind(declared_unit, target_unit)
            representation = (
                _CONCENTRATION_REPRESENTATION if kind == "concentration" else _SCALED_REPRESENTATION
            )
            unit = target_unit
            unit_determined = True
        semantics.append(StateOutputSemantics(
            state_id=state_id,
            representation=representation,
            unit=unit,
            unit_determined=unit_determined,
            validity_domain=_continuous_domain(declared_domain),
            continuation="volume_scaled_extension",
            approximation_ids=derived_approximation_ids,
            mapping=mapping_text,
            volume=volume,
            jump_semantics=_jump_semantics(problem, backend),
        ))
    return tuple(semantics)


def _semantics_warnings_for_semantics(
    semantics: Sequence[StateOutputSemantics],
) -> tuple[Diagnostic, ...]:
    """Explicitly report every scaled state whose mapped output unit is unknown."""

    diagnostics: list[Diagnostic] = []
    for index, item in enumerate(semantics):
        if item.unit_determined:
            continue
        diagnostics.append(_diagnostic(
            "W-MAP-001", f"/output_semantics/{index}/unit",
            "a declared output unit for a volume-scaled state",
            {"state": item.state_id, "mapping": item.mapping,
             "approximation_ids": item.approximation_ids},
            stage=DiagnosticStage.COMPILE, severity=Severity.WARNING,
            remedy=(
                "Declare ApproximationRecord.units (e.g. {'X': 'molecule/L'}). "
                "The reported unit is explicitly 'undetermined', not the declared count unit."
            ),
        ))
    return tuple(diagnostics)


@dataclass(frozen=True)
class CompiledProblem:
    """An immutable, fully bound and backend-specific simulation recipe."""

    problem: ProblemSpec
    backend: str
    version: str
    solver: Mapping[str, Any]
    precision: str
    capability: BackendCapability
    capability_fingerprint: str
    model_digest: str
    problem_digest: str
    parent_digest: str
    output_grid: tuple[float, ...]
    event_plan: tuple[Any, ...]
    approximations: tuple[Any, ...]
    output_semantics: tuple[StateOutputSemantics, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "solver", freeze_value(self.solver))
        object.__setattr__(self, "output_grid", tuple(self.output_grid))
        object.__setattr__(self, "event_plan", tuple(self.event_plan))
        object.__setattr__(self, "approximations", tuple(self.approximations))
        object.__setattr__(self, "output_semantics", tuple(self.output_semantics))

    @property
    def scheduled_events(self) -> tuple[Any, ...]:
        return self.event_plan

    @property
    def capabilities(self) -> BackendCapability:
        return self.capability

    @property
    def digest(self) -> str:
        """Digest of the compilation recipe, excluding in-memory array buffers."""

        return stable_digest({
            "kind": "CompiledProblem",
            "problem_digest": self.problem_digest,
            "model_digest": self.model_digest,
            "parent_digest": self.parent_digest,
            "backend": self.backend,
            "version": self.version,
            "solver": self.solver,
            "precision": self.precision,
            "capability_fingerprint": self.capability_fingerprint,
            "output_grid": self.output_grid,
            "event_plan": self.event_plan,
            "approximations": self.approximations,
        })


@dataclass(frozen=True)
class _ResultBase:
    kind: str
    time: np.ndarray
    states: np.ndarray
    axes: tuple[str, ...]
    time_axis: str
    state_axis: tuple[str, ...]
    units: tuple[str, ...]
    validity_domain: tuple[str, ...]
    output_semantics: tuple[StateOutputSemantics, ...]
    event_log: tuple[Any, ...]
    diagnostics: tuple[Diagnostic, ...]
    rng_metadata: Mapping[str, Any]
    backend: str
    solver: Mapping[str, Any]
    precision: str
    model_digest: str
    problem_digest: str
    compiled_digest: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "time", readonly_array(self.time, np.float64))
        object.__setattr__(self, "states", readonly_array(self.states, None))
        object.__setattr__(self, "axes", tuple(self.axes))
        object.__setattr__(self, "state_axis", tuple(self.state_axis))
        object.__setattr__(self, "units", tuple(self.units))
        object.__setattr__(self, "validity_domain", tuple(self.validity_domain))
        semantics = tuple(self.output_semantics)
        object.__setattr__(self, "output_semantics", semantics)
        expected = len(self.state_axis)
        if len(semantics) != expected:
            raise contract_error(
                "E-SCHEMA-001", "/output_semantics",
                f"one semantics record per state axis entry ({expected})", len(semantics), stage="run",
            )
        if tuple(item.unit for item in semantics) != tuple(self.units):
            raise contract_error(
                "E-SCHEMA-001", "/units",
                "units projected from the per-state output semantics", self.units, stage="run",
            )
        if tuple(item.validity_domain for item in semantics) != tuple(self.validity_domain):
            raise contract_error(
                "E-SCHEMA-001", "/validity_domain",
                "validity domains projected from the per-state output semantics",
                self.validity_domain, stage="run",
            )
        object.__setattr__(self, "event_log", tuple(freeze_value(item) for item in self.event_log))
        # Undetermined mapped units are an explicit part of the result, never a
        # silent reuse of the declared count label.  Failure diagnostics of an
        # IncompleteResult are preserved verbatim and in order; a semantic
        # warning is appended only when the same (code, stage, path) is not
        # already present, so re-constructing a result (e.g. dataclasses.replace)
        # cannot accumulate duplicates.
        existing = tuple(self.diagnostics)
        seen = {(item.code, item.stage, item.path) for item in existing}
        appended = tuple(
            warning for warning in _semantics_warnings_for_semantics(semantics)
            if (warning.code, warning.stage, warning.path) not in seen
        )
        object.__setattr__(self, "diagnostics", existing + appended)
        object.__setattr__(self, "rng_metadata", freeze_value(self.rng_metadata))
        object.__setattr__(self, "solver", freeze_value(self.solver))

    @property
    def t(self) -> np.ndarray:
        return self.time

    @property
    def x(self) -> np.ndarray:
        return self.states

    @property
    def values(self) -> np.ndarray:
        return self.states

    @property
    def rng(self) -> Mapping[str, Any]:
        return self.rng_metadata


@dataclass(frozen=True)
class SimulationResult(_ResultBase):
    """One right-continuous trajectory with shape ``[time, state]``."""


@dataclass(frozen=True)
class SensitivityResult(_ResultBase):
    """An ODE trajectory plus forward sensitivities ``[time, state, parameter]``."""

    sensitivities: np.ndarray
    parameter_axis: tuple[str, ...]
    sensitivity_axes: tuple[str, ...]
    sensitivity_units: tuple[str, ...]

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(self, "sensitivities", readonly_array(self.sensitivities, np.float64))
        object.__setattr__(self, "parameter_axis", tuple(self.parameter_axis))
        object.__setattr__(self, "sensitivity_axes", tuple(self.sensitivity_axes))
        object.__setattr__(self, "sensitivity_units", tuple(self.sensitivity_units))
        expected = (len(self.time), len(self.state_axis), len(self.parameter_axis))
        if self.sensitivities.shape != expected:
            raise contract_error(
                "E-SCHEMA-001", "/sensitivities", f"shape {expected}", self.sensitivities.shape,
                stage="run",
            )
        if self.sensitivity_axes != ("time", "state", "parameter"):
            raise contract_error(
                "E-SCHEMA-001", "/sensitivity_axes", "('time', 'state', 'parameter')",
                self.sensitivity_axes, stage="run",
            )
        if len(self.sensitivity_units) != len(self.state_axis) * len(self.parameter_axis):
            raise contract_error(
                "E-SCHEMA-001", "/sensitivity_units", "one unit per state/parameter pair",
                len(self.sensitivity_units), stage="run",
            )


@dataclass(frozen=True)
class EnsembleResult(_ResultBase):
    """Ordered member trajectories with shape ``[member, time, state]``."""

    members: tuple[SimulationResult, ...]
    member_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(self, "members", tuple(self.members))
        object.__setattr__(self, "member_ids", tuple(self.member_ids))


@dataclass(frozen=True)
class IncompleteResult(_ResultBase):
    """A valid prefix of a run which stopped at a numerical/domain failure."""

    reason: str


def _delay_values(problem: ProblemSpec) -> tuple[float, ...]:
    delays: list[float] = []
    for index, channel in enumerate(problem.model.channels):
        if not isinstance(channel, (ReactionSpec, RegulationSpec)):
            continue
        delay = channel.delay
        if delay is None:
            delays.append(0.0)
            continue
        if not _finite_float(delay) or delay < 0:
            raise contract_error(
                "E-TIME-002", f"/model/channels/{index}/delay",
                "a finite nonnegative fixed delay representable as float",
                delay, stage="compile",
            )
        delays.append(float(delay))
    return tuple(delays)


def _history_array(problem: ProblemSpec) -> np.ndarray:
    """Return the right endpoint of a validated pure-data constant history."""

    initial = problem.initial
    if not isinstance(initial, HistoryInitial) or not isinstance(initial.phi, Mapping):
        raise contract_error("E-CAP-001", "/initial", "HistoryInitial with a pure-data constant phi", type(initial).__name__, stage="compile")
    phi = initial.phi
    if phi.get("kind", "constant") != "constant":
        raise contract_error(
            "E-CAP-001", "/initial/phi/kind", "constant in the first DDE slice", phi.get("kind"),
            stage="compile", remedy="Sampled or callable history interpolation is not implemented.",
        )
    try:
        start, end = float(phi["start"]), float(phi["end"])
        values = phi["values"]
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise contract_error(
            "E-SCHEMA-001", "/initial/phi", "finite start/end and explicit state values", phi,
            stage="compile",
        ) from exc
    t0 = float(problem.time_span[0])
    delays = _delay_values(problem)
    maximum = max(delays, default=0.0)
    if not math.isfinite(start) or not math.isfinite(end) or start > end:
        raise contract_error("E-TIME-002", "/initial/phi", "finite start <= end", {"start": start, "end": end}, stage="compile")
    if start > t0 - maximum and not math.isclose(start, t0 - maximum, rel_tol=1e-12, abs_tol=1e-12):
        raise contract_error(
            "E-TIME-002", "/initial/phi/start", f"history starts no later than {t0 - maximum}", start,
            stage="compile",
        )
    if not math.isclose(end, t0, rel_tol=1e-12, abs_tol=1e-12):
        raise contract_error("E-TIME-002", "/initial/phi/end", f"history ends at t0={t0}", end, stage="compile")
    if not isinstance(initial.event_memory0, Mapping) or initial.event_memory0:
        raise contract_error(
            "E-CAP-001", "/initial/event_memory0", "an empty mapping for delay-in-rate DDEs",
            initial.event_memory0, stage="compile",
            remedy="Nonempty completion-delay event queues are not implemented.",
        )
    if isinstance(values, Mapping):
        result = np.asarray([values[ref] for ref in problem.model.state_order], dtype=float)
    else:
        result = np.asarray(values, dtype=float)
    error = _state_domain_error(problem.model, result, discrete=False)
    if error is not None:
        raise contract_error("E-STATE-001", "/initial/phi/values", "a history endpoint inside the state domain", error, stage="compile")
    return result


def _initial_array(problem: ProblemSpec) -> np.ndarray:
    initial = problem.initial
    if isinstance(initial, HistoryInitial):
        return _history_array(problem)
    if not isinstance(initial, StateInitial):
        raise contract_error("E-CAP-001", "/initial", "StateInitial or constant HistoryInitial", type(initial).__name__, stage="compile")
    values = initial.x0
    if isinstance(values, Mapping):
        return np.asarray([values[ref] for ref in problem.model.state_order], dtype=float)
    return np.asarray(values, dtype=float)


def _volume(problem: ProblemSpec) -> float | None:
    volumes = [item.volume for item in problem.approximations if item.volume is not None]
    if not volumes:
        return None
    return float(volumes[0])


def _has_delay(problem: ProblemSpec) -> bool:
    for channel in problem.model.channels:
        if isinstance(channel, (ReactionSpec, RegulationSpec)) and channel.delay is not None:
            if isinstance(channel.delay, numbers.Real) and channel.delay == 0:
                continue
            return True
    return False


def _dag_nodes(problem: ProblemSpec) -> list[Any]:
    nodes: list[Any] = []
    for channel in problem.model.channels:
        if isinstance(channel, ReactionSpec) and hasattr(channel.rate_dag, "nodes"):
            nodes.extend(channel.rate_dag.nodes)
    return nodes


def _grid_on_step(problem: ProblemSpec, dt: float) -> bool:
    t0, t1 = problem.time_span

    def aligned(time: float) -> bool:
        quotient = (time - t0) / dt
        return math.isclose(quotient, round(quotient), rel_tol=1e-10, abs_tol=1e-10)

    return (
        aligned(t1)
        and all(aligned(float(item)) for item in problem.output_grid)
        and all(aligned(float(item.time)) for item in problem.scheduled_events)
    )


def validate_compilation(problem: ProblemSpec, backend: Any, solver: Any = None) -> ValidationReport:
    """Return all compilation diagnostics; never return a partial artifact."""

    base = validate_problem(problem)
    diagnostics = list(base.diagnostics)
    name = _backend_name(backend)
    if name not in _SUPPORTED_BACKENDS:
        diagnostics.append(_diagnostic(
            "E-CAP-001", "/backend", "ODE, DDE, DAE, RD_PDE, SSA, or CLE", backend,
            remedy="CME/FPE and generic SDE are explicitly unsupported.",
        ))
        return ValidationReport(tuple(diagnostics))
    if not isinstance(problem, ProblemSpec) or not base.ok:
        return ValidationReport(tuple(diagnostics))
    if name in {"DAE", "RD_PDE"}:
        if name == "DAE":
            from .dae import validate_dae_compilation
            delegated = validate_dae_compilation(problem, solver)
        else:
            from .spatial import validate_rd_compilation
            delegated = validate_rd_compilation(problem, solver)
        # Neither backend applies the Omega state mapping, so a record that
        # declares one is contradictory and must not yield a compiled artifact.
        scaling_errors = tuple(
            _diagnostic(
                "E-APPROX-001", f"/approximations/{index}/volume",
                f"no volume/state mapping on the {name} backend", approximation.volume,
                remedy=(
                    "Declare the mapping only for ODE/CLE/DDE, which evaluate "
                    "x=X/Omega, or drop the volume record."
                ),
            )
            for index, approximation in enumerate(problem.approximations)
            if isinstance(approximation, ApproximationRecord) and approximation.volume is not None
        )
        if scaling_errors:
            return delegated.merge(ValidationReport(scaling_errors))
        return delegated

    try:
        solver_values = _normalise_solver(name, problem, solver)
    except ContractError as exc:
        diagnostics.extend(exc.report.diagnostics)
        return ValidationReport(tuple(diagnostics))
    diagnostics.extend(_validate_solver(name, solver_values))

    expected_initial = HistoryInitial if name == "DDE" else StateInitial
    if not isinstance(problem.initial, expected_initial):
        diagnostics.append(_diagnostic(
            "E-CAP-001", "/initial", f"{expected_initial.__name__} for the {name} backend",
            type(problem.initial).__name__, remedy="A DDE history cannot be replaced by a point state.",
        ))
    if _has_delay(problem) and name != "DDE":
        diagnostics.append(_diagnostic(
            "E-CAP-001", "/model/channels", "instantaneous reactions on this backend",
            "delayed channel", remedy="Use DDE for delay-in-rate arguments; delay-SSA is not implemented.",
        ))
    if name == "DDE":
        if problem.scheduled_events:
            diagnostics.append(_diagnostic(
                "E-CAP-001", "/scheduled_events", "no scheduled events in the first DDE slice",
                len(problem.scheduled_events), remedy="Event discontinuities require a separate delay-event contract.",
            ))
        try:
            _history_array(problem)
        except ContractError as exc:
            diagnostics.extend(exc.report.diagnostics)
    if any(variable.shape != () for variable in problem.model.variables if variable.id in problem.model.state_order):
        diagnostics.append(_diagnostic("E-CAP-001", "/model/state_order", "scalar state components", "shaped state"))

    # A reaction propensity is always a rate.  Validate the public output-unit
    # declaration instead of accepting an unparseable placeholder such as an
    # arbitrary "unknown" string.  Low-level expression tests may use scalar
    # DAGs for other mathematics, but they cannot pass reaction compilation.
    for channel in problem.model.channels:
        if not isinstance(channel, ReactionSpec):
            continue
        dag = channel.rate_dag
        output = getattr(dag, "output_node", None)
        unit = getattr(output, "unit", None)
        try:
            if unit is None or not compatible(parse_unit(unit), "1/time"):
                diagnostics.append(_diagnostic(
                    "E-UNIT-001", f"/model/channels/{channel.id}/rate_dag/output/unit",
                    "a propensity unit compatible with 1/time", unit,
                ))
        except (UnitParseError, TypeError, ValueError) as exc:
            diagnostics.append(_diagnostic(
                "E-UNIT-001", f"/model/channels/{channel.id}/rate_dag/output/unit",
                "a parseable propensity unit compatible with 1/time", unit, remedy=str(exc),
            ))

    if name == "SSA":
        if problem.approximations:
            diagnostics.append(_diagnostic(
                "E-APPROX-001", "/approximations", "no approximation record for exact SSA",
                len(problem.approximations), remedy="Use the explicitly approximating ODE/CLE backend instead.",
            ))
        for variable in problem.model.variables:
            if variable.id in problem.model.state_order and _domain_kind(variable.domain) != "nonnegative_integer":
                diagnostics.append(_diagnostic(
                    "E-STATE-001", f"/model/variables/{variable.id}/domain",
                    "nonnegative_integer for exact SSA", variable.domain,
                ))
        for channel in problem.model.channels:
            if not isinstance(channel, ReactionSpec) or not hasattr(channel.rate_dag, "nodes"):
                continue
            for node in channel.rate_dag.nodes:
                if node.op == "time":
                    diagnostics.append(_diagnostic(
                        "E-CAP-001", f"/model/channels/{channel.id}/rate_dag/nodes/{node.id}",
                        "no time node in homogeneous SSA", "time",
                        remedy="Use a time-inhomogeneous jump backend; exponential waiting with constant a0 is invalid.",
                    ))
                elif node.op == "input":
                    input_name = node.params["name"]
                    input_value = problem.inputs.get(input_name) if isinstance(problem.inputs, Mapping) else None
                    if _time_varying_input(input_value):
                        diagnostics.append(_diagnostic(
                            "E-CAP-001", f"/inputs/{input_name}", "a time-independent scalar input for SSA",
                            input_value, remedy="Use a time-inhomogeneous jump backend.",
                        ))

    if name == "CLE":
        dt = solver_values.get("dt")
        if _finite_float(dt) and dt > 0:
            if not _grid_on_step(problem, float(dt)):
                diagnostics.append(_diagnostic(
                    "E-TIME-002", "/output_grid",
                    "span, output times and event times on t0 + integer*dt", dt,
                    remedy="Choose a compatible fixed dt; no silent interpolation or partial event step is used.",
                ))

    # Warnings alone must not skip the core/initial propensity check, which is
    # what proves a problem can actually be evaluated by the reaction core.
    if any(item.severity is Severity.ERROR for item in diagnostics):
        return ValidationReport(tuple(diagnostics))

    try:
        core = _reaction_core()
        x0 = _initial_array(problem)
        matrix = np.asarray(core.state_change_matrix(problem.model))
        if matrix.ndim != 2 or matrix.shape[0] != len(problem.model.state_order):
            raise contract_error(
                "E-SCHEMA-001", "/model/state_change_matrix", "shape [state, channel]", matrix.shape,
                stage="compile",
            )
        if not np.all(np.isfinite(matrix)) or not np.all(matrix == np.floor(matrix)):
            raise contract_error("E-STATE-001", "/model/state_change_matrix", "an integer matrix", matrix, stage="compile")
        omega = _volume(problem) if name in {"ODE", "DDE", "CLE"} else None
        core_x = x0 if omega is None else omega * x0
        core.propensities(
            problem.model, core_x, _bound_theta(problem), problem.time_span[0],
            context=problem.context, u=problem.inputs, continuous=name != "SSA",
        )
    except ContractError as exc:
        diagnostics.extend(exc.report.diagnostics)
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        diagnostics.append(_diagnostic("E-CAP-001", "/model", "a reaction-core-compatible model", str(exc)))
    return ValidationReport(tuple(diagnostics))


def compile(problem: ProblemSpec, backend: Any, solver: Any = None, precision: str = "float64") -> CompiledProblem:
    """Compile only after every hard gate passes; rejected input yields no object."""

    report = validate_compilation(problem, backend, solver)
    if precision not in {"float64", "float32"}:
        report = report.merge(ValidationReport((_diagnostic(
            "E-CAP-001", "/precision", "float64 or float32", precision,
        ),)))
    if not report.ok:
        raise ContractError(report)
    name = _backend_name(backend)
    assert name in _SUPPORTED_BACKENDS
    capability = backend_capability(name)
    solver_values = freeze_value(_normalise_solver(name, problem, solver))
    approximations = tuple(problem.approximations)
    # Re-read immutable problem fields only after validation has completely passed.
    return CompiledProblem(
        problem=problem, backend=name, version=BACKEND_VERSION,
        solver=solver_values, precision=precision, capability=capability,
        capability_fingerprint=stable_digest(capability),
        model_digest=problem.model_digest, problem_digest=problem.problem_digest,
        parent_digest=problem.parent_digest, output_grid=tuple(float(item) for item in problem.output_grid),
        event_plan=tuple(problem.scheduled_events), approximations=approximations,
        output_semantics=_output_semantics(problem, name, approximations),
    )


compile_problem = compile


def _compiled(compiled: Any) -> CompiledProblem:
    if not isinstance(compiled, CompiledProblem):
        raise contract_error("E-SCHEMA-001", "/compiled", "CompiledProblem", type(compiled).__name__, stage="run")
    from .mechanism import declared
    if declared(compiled.problem.model):
        validate_problem(compiled.problem).raise_on_error()
        if compiled.problem_digest != compiled.problem.problem_digest:
            raise contract_error("E-REF-001", "/compiled/problem", "unchanged policy-bound problem",
                                 "digest mismatch", stage="run")
    return compiled


def _runtime_time(t: Any) -> float:
    """Convert one user-supplied evaluation time through the legacy ``float()`` whitelist.

    ``float(10**400)`` raises ``OverflowError``; a runtime evaluator must report
    that as the same ``E-NUM-001`` diagnostic the reaction core uses for ``/t``.
    """

    number = float_or_none(t)
    if number is None:
        raise contract_error("E-NUM-001", "/t", "a finite real scalar", t, stage="run")
    return number


def _core_drift(
    compiled: CompiledProblem, x: np.ndarray, t: float, theta: Mapping[str, Any], context: Any, u: Any,
) -> np.ndarray:
    if compiled.backend not in {"ODE", "CLE"}:
        raise contract_error("E-CAP-001", "/backend", "ODE or CLE continuous drift", compiled.backend, stage="run")
    omega = _volume(compiled.problem)
    core_x = x if omega is None else omega * x
    value = np.asarray(_reaction_core().reaction_drift(
        compiled.problem.model, core_x, theta, t, context=context, u=u, continuous=True,
    ), dtype=float)
    expected = (len(compiled.problem.model.state_order),)
    if value.shape != expected or not np.all(np.isfinite(value)):
        raise contract_error("E-NUM-001", "/drift", f"finite shape {expected}", value, stage="run")
    return value if omega is None else value / omega


def _core_noise(
    compiled: CompiledProblem, x: np.ndarray, t: float, theta: Mapping[str, Any], context: Any, u: Any,
) -> np.ndarray:
    if compiled.backend != "CLE":
        raise contract_error("E-CAP-001", "/backend", "CLE Ito noise", compiled.backend, stage="run")
    omega = _volume(compiled.problem)
    core_x = x if omega is None else omega * x
    value = np.asarray(_reaction_core().reaction_noise_matrix(
        compiled.problem.model, core_x, theta, t, context=context, u=u, continuous=True,
    ), dtype=float)
    if value.ndim != 2 or value.shape[0] != len(compiled.problem.model.state_order) or not np.all(np.isfinite(value)):
        raise contract_error("E-NUM-001", "/noise_matrix", "a finite [state, channel] matrix", value, stage="run")
    # a(Omega*x) is evaluated by the core; x=X/Omega therefore divides both
    # drift and G by Omega.  No unmapped parameter is copied or rescaled here.
    return value if omega is None else value / omega


def drift(
    compiled: CompiledProblem, x: Any, t: float, *, theta: Any = None,
    context: Any = None, u: Any = None,
) -> np.ndarray:
    compiled = _compiled(compiled)
    state = _state_vector(compiled, x)
    theta_value, context_value, u_value = _runtime_environment(compiled, theta, context, u)
    return _core_drift(compiled, state, _runtime_time(t), theta_value, context_value, u_value)


def noise_matrix(
    compiled: CompiledProblem, x: Any, t: float, *, theta: Any = None,
    context: Any = None, u: Any = None,
) -> np.ndarray:
    compiled = _compiled(compiled)
    state = _state_vector(compiled, x)
    theta_value, context_value, u_value = _runtime_environment(compiled, theta, context, u)
    return _core_noise(compiled, state, _runtime_time(t), theta_value, context_value, u_value)


def diffusion(
    compiled: CompiledProblem, x: Any, t: float, *, theta: Any = None,
    context: Any = None, u: Any = None,
) -> np.ndarray:
    """Return the unit-time quadratic variation ``G @ G.T`` (no FPE 1/2)."""

    matrix = noise_matrix(compiled, x, t, theta=theta, context=context, u=u)
    return matrix @ matrix.T


def drift_jacobian(
    compiled: CompiledProblem, x: Any, t: float, *, theta: Any = None,
    context: Any = None, u: Any = None,
) -> np.ndarray:
    compiled = _compiled(compiled)
    state = _state_vector(compiled, x)
    theta_value, context_value, u_value = _runtime_environment(compiled, theta, context, u)
    omega = _volume(compiled.problem)
    core_x = state if omega is None else omega * state
    jacobian_a = np.asarray(_reaction_core().propensity_jacobian(
        compiled.problem.model, core_x, theta_value, _runtime_time(t),
        context=context_value, u=u_value, continuous=True,
    ), dtype=float)
    matrix = np.asarray(_reaction_core().state_change_matrix(compiled.problem.model), dtype=float)
    # d[S a(Omega*x)/Omega]/dx = S * da/dX; the two Omega factors cancel.
    return matrix @ jacobian_a


def _core_parameter_jacobian(
    compiled: CompiledProblem,
    state: np.ndarray,
    time: float,
    theta: Mapping[str, Any],
    parameter_order: Sequence[str],
) -> np.ndarray:
    """Return ``∂b/∂theta[N, P]`` without finite-differencing propensities."""

    problem = compiled.problem
    omega = _volume(problem)
    core_x = state if omega is None else omega * state
    derivatives = np.asarray(_reaction_core().propensity_parameter_jacobian(
        problem.model, core_x, theta, parameter_order, float(time),
        context=problem.context, u=problem.inputs, continuous=True,
    ), dtype=float)
    matrix = np.asarray(_reaction_core().state_change_matrix(problem.model), dtype=float)
    result = matrix @ derivatives
    return result if omega is None else result / omega


def _target_id(target: Any) -> str:
    if isinstance(target, str):
        return target
    if isinstance(target, Sequence) and not isinstance(target, (str, bytes)) and len(target) == 2:
        return str(target[1])
    if isinstance(target, Mapping) and "id" in target:
        return str(target["id"])
    return str(target)


def _event_value(event: Any, target: str, position: int) -> Any:
    value = event.directive.value
    if isinstance(value, Mapping):
        return value[target]
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return value[position]
    return value


def _apply_events(
    compiled: CompiledProblem, time: float, x: np.ndarray, theta: dict[str, Any],
    applied: frozenset[int] | None = None, *, discrete: bool = False,
) -> tuple[np.ndarray, dict[str, Any], list[Any], frozenset[int]]:
    """Consume every not-yet-applied event whose time is at or before ``time``.

    Events are consumed by unique plan index in (time, order) order with an exact
    comparison, so a shifted time origin can never make one event match two
    queries.  A query exactly at an event time observes the right limit.  Event
    quantities are converted to each target's declared unit; multiplicative
    factors remain dimensionless numbers.
    """

    state = np.array(x, dtype=float, copy=True)
    parameters = dict(theta)
    log: list[Any] = []
    model = compiled.problem.model
    variables = {item.id: item for item in model.variables}
    parameter_specs = {item.id: item for item in model.parameters}
    consumed = set() if applied is None else set(applied)
    ordered = sorted(
        enumerate(compiled.event_plan),
        key=lambda item: (float(item[1].time), int(item[1].order), item[0]),
    )
    for event_index, event in ordered:
        if event_index in consumed:
            continue
        if float(event.time) > float(time):
            continue
        consumed.add(event_index)
        directive = event.directive
        for position, target_ref in enumerate(directive.resolved_targets):
            target = _target_id(target_ref)
            value = _event_value(event, target, position)
            target_spec = variables.get(target, parameter_specs.get(target))
            if target_spec is not None and directive.unit is not None and directive.operator in {"set", "add", "increment"}:
                value = binding_value_in_declared_unit(
                    target_spec, {"value": value, "unit": directive.unit},
                )
            if target in model.state_order:
                index = model.state_order.index(target)
                left = float(state[index])
                if directive.operator == "set":
                    right = float(value)
                elif directive.operator in {"add", "increment"}:
                    right = left + float(value)
                elif directive.operator in {"scale", "multiply"}:
                    right = left * float(value)
                elif directive.operator == "zero":
                    right = 0.0
                else:
                    raise contract_error("E-INT-001", "/event_plan/operator", "set, add, scale, or zero", directive.operator, stage="run")
                state[index] = right
            elif target in parameters:
                left = float(parameters[target])
                if directive.operator == "set":
                    right = float(value)
                elif directive.operator in {"add", "increment"}:
                    right = left + float(value)
                elif directive.operator in {"scale", "multiply"}:
                    right = left * float(value)
                elif directive.operator == "zero":
                    right = 0.0
                else:
                    raise contract_error("E-INT-001", "/event_plan/operator", "set, add, scale, or zero", directive.operator, stage="run")
                parameters[target] = right
            else:
                raise contract_error("E-REF-001", "/event_plan/target", "a declared state or parameter", target, stage="run")
            log.append({
                "kind": "scheduled_event", "event_index": event_index,
                "event_id": directive.spec_ref,
                "time": float(event.time), "applied_at": float(time), "order": event.order,
                "target": target, "operator": directive.operator, "left": left, "right": right,
            })
        domain_error = _state_domain_error(model, state, discrete=discrete)
        if domain_error is not None:
            raise contract_error("E-STATE-001", "/event_plan", "an event right-limit inside the state domain", domain_error, stage="run")
    return state, parameters, log, frozenset(consumed)


def _dtype(compiled: CompiledProblem) -> Any:
    return np.float64 if compiled.precision == "float64" else np.float32


def _simulate_ode(compiled: CompiledProblem, rng: np.random.Generator, metadata: Mapping[str, Any]) -> SimulationResult | IncompleteResult:
    del rng  # ODE is deterministic; its allocated stream is still recorded.
    problem = compiled.problem
    grid = compiled.output_grid
    dtype = _dtype(compiled)
    times = np.asarray(grid, dtype=float)
    states = np.empty((len(grid), len(problem.model.state_order)), dtype=dtype)
    states.fill(np.nan)
    theta = _bound_theta(problem)
    current_t = float(problem.time_span[0])
    current_x = _initial_array(problem)
    event_log: list[Any] = []
    next_output = 0
    try:
        applied_events: frozenset[int] = frozenset()
        current_x, theta, records, applied_events = _apply_events(
            compiled, current_t, current_x, theta, applied_events,
        )
        event_log.extend(records)
        while next_output < len(grid) and grid[next_output] == current_t:
            states[next_output] = current_x
            next_output += 1

        event_times = sorted({float(event.time) for event in compiled.event_plan if float(event.time) > current_t})
        final_t = float(problem.time_span[1])
        boundaries = event_times + ([] if event_times and event_times[-1] == final_t else [final_t])
        options = compiled.solver
        for end in boundaries:
            selected = [index for index in range(next_output, len(grid)) if current_t < grid[index] <= end]
            output_times = [grid[index] for index in selected]
            # Always request the segment endpoint as well: without an output at
            # ``end``, scipy would otherwise stop its returned arrays at the last
            # output time and the next segment would start from the wrong state.
            t_eval = output_times + ([] if output_times and output_times[-1] == end else [end])
            kwargs: dict[str, Any] = {
                "method": options["method"], "rtol": options["rtol"], "atol": options["atol"],
            }
            if options["max_step"] is not None:
                kwargs["max_step"] = options["max_step"]

            def rhs(t: float, x: np.ndarray) -> np.ndarray:
                state = _state_vector(compiled, x)
                return _core_drift(compiled, state, t, theta, problem.context, problem.inputs)

            solution = solve_ivp(rhs, (current_t, end), current_x, t_eval=t_eval, **kwargs)
            if not solution.success:
                diagnostic = _diagnostic(
                    "E-NUM-001", "/solve_ivp", "successful integration", solution.message,
                    stage=DiagnosticStage.RUN,
                )
                return _incomplete(compiled, times[:next_output], states[:next_output], event_log, (diagnostic,), metadata, solution.message)
            current_x = np.asarray(solution.y[:, -1], dtype=float)
            for position, index in enumerate(selected):
                candidate = np.asarray(solution.y[:, position], dtype=float)
                domain_error = _state_domain_error(problem.model, candidate, discrete=False)
                if domain_error is not None:
                    diagnostic = _diagnostic("E-STATE-001", "/trajectory", "a trajectory inside the state domain", domain_error, stage=DiagnosticStage.RUN)
                    return _incomplete(compiled, times[:index], states[:index], event_log, (diagnostic,), metadata, domain_error)
                states[index] = candidate
            next_output = selected[-1] + 1 if selected else next_output
            current_t = end
            current_x, theta, records, applied_events = _apply_events(
                compiled, current_t, current_x, theta, applied_events,
            )
            event_log.extend(records)
            # Same-time output is the post-event right limit, never the pre-event interpolation.
            for index in range(len(grid)):
                if grid[index] == current_t and records:
                    states[index] = current_x
                    next_output = max(next_output, index + 1)
    except ContractError as exc:
        return _incomplete(
            compiled, times[:next_output], states[:next_output], event_log,
            exc.report.diagnostics, metadata, str(exc),
        )

    return SimulationResult(
        kind="trajectory", time=times, states=states, axes=("time", "state"),
        event_log=tuple(event_log), diagnostics=(), **_result_fields(compiled, metadata),
    )


def _dde_drift(
    compiled: CompiledProblem,
    state: np.ndarray,
    time: float,
    past: Any,
    theta: Mapping[str, Any],
    delays: Sequence[float],
    matrix: np.ndarray,
) -> np.ndarray:
    """Evaluate ``S @ a(x(t-tau_j),t)`` through the shared scalar RateDAG core."""

    from . import rates

    problem = compiled.problem
    omega = _volume(problem)
    propensities = np.empty(len(problem.model.channel_order), dtype=float)
    delay_by_id = dict(zip((item.id for item in problem.model.channels), delays))
    for index, channel_id in enumerate(problem.model.channel_order):
        channel = next(item for item in problem.model.channels if item.id == channel_id)
        delay = delay_by_id[channel_id]
        selected = state if delay == 0.0 else past(time - delay)
        core_x = selected if omega is None else omega * selected
        state_map = dict(zip(problem.model.state_order, (float(item) for item in core_x)))
        value = float(rates.evaluate(
            channel.rate_dag, state_map, theta, time=time,
            inputs=problem.inputs, context=problem.context, continuous=True,
        ))
        if not math.isfinite(value) or value < 0:
            raise contract_error(
                "E-STATE-001", f"/channels/{channel_id}/rate", "a finite nonnegative delayed rate",
                value, stage="run",
            )
        propensities[index] = value
    result = matrix @ propensities
    return result if omega is None else result / omega


def _simulate_dde(compiled: CompiledProblem, rng: np.random.Generator, metadata: Mapping[str, Any]) -> SimulationResult | IncompleteResult:
    """Method of steps for fixed delay-in-rate arguments and constant history."""

    del rng  # deterministic trajectory; the allocated stream is still recorded
    problem = compiled.problem
    grid = compiled.output_grid
    times = np.asarray(grid, dtype=float)
    states = np.full((len(grid), len(problem.model.state_order)), np.nan, dtype=_dtype(compiled))
    initial = _initial_array(problem)
    states[0] = initial
    next_output = 1
    theta = _bound_theta(problem)
    delays = _delay_values(problem)
    positive_delays = [item for item in delays if item > 0.0]
    step = min(positive_delays) if positive_delays else float(problem.time_span[1] - problem.time_span[0])
    matrix = np.asarray(_reaction_core().state_change_matrix(problem.model), dtype=float)
    t0, final_t = (float(item) for item in problem.time_span)
    segments: list[tuple[float, float, Any]] = []

    def past(query: float) -> np.ndarray:
        if query <= t0:
            return initial
        for start, end, solution in segments:
            if start <= query <= end:
                return np.asarray(solution.sol(query), dtype=float)
        raise contract_error(
            "E-NUM-001", "/history", "a previously completed dense-output segment", query,
            stage="run", remedy="Do not query the segment currently being integrated.",
        )

    current_t = t0
    current_x = initial
    options = compiled.solver
    try:
        while current_t < final_t:
            end = min(final_t, current_t + step)
            selected = [index for index in range(next_output, len(grid)) if current_t < grid[index] <= end]
            output_times = [grid[index] for index in selected]
            t_eval = output_times + ([] if output_times and output_times[-1] == end else [end])
            kwargs: dict[str, Any] = {
                "method": options["method"], "rtol": options["rtol"], "atol": options["atol"],
                "dense_output": True,
            }
            if options["max_step"] is not None:
                kwargs["max_step"] = options["max_step"]

            def rhs(time: float, state: np.ndarray) -> np.ndarray:
                checked = _state_vector(compiled, state)
                return _dde_drift(compiled, checked, time, past, theta, delays, matrix)

            solution = solve_ivp(rhs, (current_t, end), current_x, t_eval=t_eval, **kwargs)
            if not solution.success or solution.sol is None:
                diagnostic = _diagnostic(
                    "E-NUM-001", "/solve_ivp", "successful DDE step with dense output", solution.message,
                    stage=DiagnosticStage.RUN,
                )
                return _incomplete(compiled, times[:next_output], states[:next_output], (), (diagnostic,), metadata, solution.message)
            for position, index in enumerate(selected):
                candidate = np.asarray(solution.y[:, position], dtype=float)
                domain_error = _state_domain_error(problem.model, candidate, discrete=False)
                if domain_error is not None:
                    diagnostic = _diagnostic(
                        "E-STATE-001", "/trajectory", "a DDE trajectory inside the state domain",
                        domain_error, stage=DiagnosticStage.RUN,
                    )
                    return _incomplete(compiled, times[:index], states[:index], (), (diagnostic,), metadata, domain_error)
                states[index] = candidate
            segments.append((current_t, end, solution))
            current_x = np.asarray(solution.y[:, -1], dtype=float)
            current_t = end
            next_output = selected[-1] + 1 if selected else next_output
    except ContractError as exc:
        return _incomplete(
            compiled, times[:next_output], states[:next_output], (), exc.report.diagnostics, metadata, str(exc),
        )
    if next_output != len(grid):
        diagnostic = _diagnostic("E-NUM-001", "/output_grid", "every output time reached", next_output, stage=DiagnosticStage.RUN)
        return _incomplete(compiled, times[:next_output], states[:next_output], (), (diagnostic,), metadata, "DDE output grid incomplete")
    return SimulationResult(
        kind="trajectory", time=times, states=states, axes=("time", "state"),
        event_log=(), diagnostics=(), **_result_fields(compiled, metadata),
    )


def _simulate_ode_sensitivities(
    compiled: CompiledProblem,
    metadata: Mapping[str, Any],
    parameter_order: Sequence[str],
) -> SensitivityResult | IncompleteResult:
    """Integrate ``x'=b`` and ``J'=b_x J + b_theta`` as one augmented ODE."""

    problem = compiled.problem
    if problem.scheduled_events:
        raise contract_error(
            "E-CAP-001", "/sensitivities", "an event-free ODE problem in this stage-B slice",
            len(problem.scheduled_events), stage="run",
            remedy="Event derivatives require an explicit variational event-jump contract.",
        )
    grid = tuple(float(item) for item in compiled.output_grid)
    times = np.asarray(grid, dtype=float)
    theta = _bound_theta(problem)
    state_count = len(problem.model.state_order)
    parameter_count = len(parameter_order)
    initial = _initial_array(problem)
    augmented_initial = np.concatenate((initial, np.zeros(state_count * parameter_count)))
    options = compiled.solver
    kwargs: dict[str, Any] = {
        "method": options["method"], "rtol": options["rtol"], "atol": options["atol"],
    }
    if options["max_step"] is not None:
        kwargs["max_step"] = options["max_step"]

    def rhs(time: float, augmented: np.ndarray) -> np.ndarray:
        state = _state_vector(compiled, augmented[:state_count])
        sensitivity = augmented[state_count:].reshape(state_count, parameter_count)
        drift_value = _core_drift(compiled, state, time, theta, problem.context, problem.inputs)
        omega = _volume(problem)
        core_x = state if omega is None else omega * state
        jacobian_a = np.asarray(_reaction_core().propensity_jacobian(
            problem.model, core_x, theta, time,
            context=problem.context, u=problem.inputs, continuous=True,
        ), dtype=float)
        matrix = np.asarray(_reaction_core().state_change_matrix(problem.model), dtype=float)
        state_jacobian = matrix @ jacobian_a
        parameter_jacobian = _core_parameter_jacobian(
            compiled, state, time, theta, parameter_order,
        )
        sensitivity_rate = state_jacobian @ sensitivity + parameter_jacobian
        return np.concatenate((drift_value, sensitivity_rate.ravel()))

    try:
        solution = solve_ivp(
            rhs, (float(problem.time_span[0]), float(problem.time_span[1])),
            augmented_initial, t_eval=times, **kwargs,
        )
        if not solution.success:
            diagnostic = _diagnostic(
                "E-NUM-001", "/solve_ivp", "successful augmented sensitivity integration",
                solution.message, stage=DiagnosticStage.RUN,
            )
            return _incomplete(
                compiled, (), np.empty((0, state_count)), (), (diagnostic,), metadata, solution.message,
            )
        states = np.asarray(solution.y[:state_count].T, dtype=float)
        sensitivities = np.asarray(
            solution.y[state_count:].T.reshape(len(grid), state_count, parameter_count),
            dtype=float,
        )
        for index, candidate in enumerate(states):
            domain_error = _state_domain_error(problem.model, candidate, discrete=False)
            if domain_error is not None:
                diagnostic = _diagnostic(
                    "E-STATE-001", "/trajectory", "a trajectory inside the state domain",
                    domain_error, stage=DiagnosticStage.RUN,
                )
                return _incomplete(
                    compiled, times[:index], states[:index], (), (diagnostic,), metadata, domain_error,
                )
        if not np.all(np.isfinite(sensitivities)):
            raise contract_error(
                "E-NUM-001", "/sensitivities", "finite forward sensitivities", "non-finite entries",
                stage="run",
            )
    except ContractError as exc:
        return _incomplete(
            compiled, (), np.empty((0, state_count)), (), exc.report.diagnostics, metadata, str(exc),
        )

    parameters = {item.id: item for item in problem.model.parameters}
    state_units = {item.state_id: item.unit for item in compiled.output_semantics}
    sensitivity_units = tuple(
        f"({state_units[state]})/({parameters[parameter].unit})"
        for state in problem.model.state_order for parameter in parameter_order
    )
    return SensitivityResult(
        kind="trajectory", time=times, states=states, axes=("time", "state"),
        event_log=(), diagnostics=(), sensitivities=sensitivities,
        parameter_axis=tuple(parameter_order), sensitivity_axes=("time", "state", "parameter"),
        sensitivity_units=sensitivity_units, **_result_fields(compiled, metadata),
    )


def _ssa_propensities(compiled: CompiledProblem, x: np.ndarray, t: float, theta: Mapping[str, Any]) -> np.ndarray:
    values = np.asarray(_reaction_core().propensities(
        compiled.problem.model, x, theta, t,
        context=compiled.problem.context, u=compiled.problem.inputs, continuous=False,
    ), dtype=float)
    if values.ndim != 1 or not np.all(np.isfinite(values)) or np.any(values < 0):
        raise contract_error("E-STATE-001", "/propensities", "a finite nonnegative vector", values, stage="run")
    return values


def _simulate_ssa(compiled: CompiledProblem, rng: np.random.Generator, metadata: Mapping[str, Any]) -> SimulationResult | IncompleteResult:
    problem = compiled.problem
    grid = compiled.output_grid
    state = _initial_array(problem).astype(np.int64)
    theta = _bound_theta(problem)
    matrix = np.asarray(_reaction_core().state_change_matrix(problem.model), dtype=np.int64)
    states = np.empty((len(grid), len(state)), dtype=np.int64)
    current_t = float(problem.time_span[0])
    final_t = float(problem.time_span[1])
    next_output = 0
    jumps = 0
    event_log: list[Any] = []
    try:
        applied_events: frozenset[int] = frozenset()
        state_value, theta, records, applied_events = _apply_events(
            compiled, current_t, state, theta, applied_events, discrete=True,
        )
        state = np.asarray(state_value, dtype=np.int64)
        event_log.extend(records)
        while next_output < len(grid) and grid[next_output] == current_t:
            states[next_output] = state
            next_output += 1

        event_times = sorted({float(event.time) for event in compiled.event_plan if float(event.time) > current_t})
        boundaries = event_times + ([] if event_times and event_times[-1] == final_t else [final_t])
        for boundary in boundaries:
            while current_t < boundary:
                a = _ssa_propensities(compiled, state, current_t, theta)
                # A positive rate for an illegal successor is a model error, never a
                # license to clamp the jump or silently delete the channel.
                for channel_index, rate in enumerate(a):
                    if rate == 0:
                        continue
                    successor = state + matrix[:, channel_index]
                    domain_error = _state_domain_error(problem.model, successor, discrete=True)
                    if domain_error is not None:
                        raise contract_error(
                            "E-STATE-001", f"/channels/{problem.model.channel_order[channel_index]}",
                            "zero propensity for a successor outside the count domain", domain_error, stage="run",
                        )
                a0 = float(np.sum(a))
                if a0 == 0.0:
                    # A later event may reactivate an absorbing state, so advance
                    # only to the next segment boundary rather than filling the run.
                    current_t = boundary
                    break
                if jumps >= int(compiled.solver["max_steps"]):
                    diagnostic = _diagnostic("E-NUM-001", "/solver/max_steps", "completion within max_steps", jumps, stage=DiagnosticStage.RUN)
                    return _incomplete(compiled, grid[:next_output], states[:next_output], event_log, (diagnostic,), metadata, "SSA max_steps exceeded")
                tau = float(rng.exponential(1.0 / a0))
                jump_t = current_t + tau
                if jump_t >= boundary:
                    # A scheduled event has priority over a reaction sampled at the
                    # same exact time; no reaction random variate is consumed.
                    current_t = boundary
                    break
                while next_output < len(grid) and grid[next_output] < jump_t:
                    states[next_output] = state
                    next_output += 1
                cumulative = np.cumsum(a)
                draw = float(rng.random()) * a0
                channel = int(np.searchsorted(cumulative, draw, side="right"))
                channel = min(channel, len(a) - 1)
                left = state.copy()
                state = state + matrix[:, channel]
                jumps += 1
                event_log.append({
                    "kind": "reaction", "time": jump_t,
                    "channel": problem.model.channel_order[channel],
                    "left": tuple(int(item) for item in left),
                    "right": tuple(int(item) for item in state),
                })
                current_t = jump_t
                while next_output < len(grid) and grid[next_output] == current_t:
                    states[next_output] = state
                    next_output += 1

            while next_output < len(grid) and grid[next_output] < boundary:
                states[next_output] = state
                next_output += 1
            state_value, theta, records, applied_events = _apply_events(
                compiled, boundary, state, theta, applied_events, discrete=True,
            )
            state = np.asarray(state_value, dtype=np.int64)
            event_log.extend(records)
            # Same-time output is the post-event right limit.  Events beyond the
            # last output are still consumed because boundaries extend to final_t.
            while next_output < len(grid) and grid[next_output] == boundary:
                states[next_output] = state
                next_output += 1
    except ContractError as exc:
        return _incomplete(compiled, grid[:next_output], states[:next_output], event_log, exc.report.diagnostics, metadata, str(exc))
    return SimulationResult(
        kind="trajectory", time=np.asarray(grid), states=states, axes=("time", "state"),
        event_log=tuple(event_log), diagnostics=(), **_result_fields(compiled, metadata),
    )


def _simulate_cle(compiled: CompiledProblem, rng: np.random.Generator, metadata: Mapping[str, Any]) -> SimulationResult | IncompleteResult:
    problem = compiled.problem
    grid = compiled.output_grid
    t0, t1 = (float(item) for item in problem.time_span)
    dt = float(compiled.solver["dt"])
    total_steps = int(round((t1 - t0) / dt))
    dtype = _dtype(compiled)
    states = np.empty((len(grid), len(problem.model.state_order)), dtype=dtype)
    states.fill(np.nan)
    theta = _bound_theta(problem)
    state = _initial_array(problem)
    event_log: list[Any] = []
    next_output = 0
    try:
        applied_events: frozenset[int] = frozenset()
        state, theta, records, applied_events = _apply_events(
            compiled, t0, state, theta, applied_events,
        )
        event_log.extend(records)
        while next_output < len(grid) and grid[next_output] == t0:
            states[next_output] = state
            next_output += 1
        for step in range(total_steps):
            if step >= int(compiled.solver["max_steps"]):
                diagnostic = _diagnostic("E-NUM-001", "/solver/max_steps", "completion within max_steps", step, stage=DiagnosticStage.RUN)
                return _incomplete(compiled, grid[:next_output], states[:next_output], event_log, (diagnostic,), metadata, "CLE max_steps exceeded")
            current_t = t0 + step * dt
            next_t = t0 + (step + 1) * dt
            b = _core_drift(compiled, state, current_t, theta, problem.context, problem.inputs)
            g = _core_noise(compiled, state, current_t, theta, problem.context, problem.inputs)
            d_w = math.sqrt(dt) * rng.standard_normal(g.shape[1])
            candidate = state + b * dt + g @ d_w
            domain_error = _state_domain_error(problem.model, candidate, discrete=False)
            if domain_error is not None:
                diagnostic = _diagnostic(
                    "E-STATE-001", "/trajectory", "stop at the first domain exit without clipping or renormalization",
                    domain_error, stage=DiagnosticStage.RUN,
                )
                return _incomplete(compiled, grid[:next_output], states[:next_output], event_log, (diagnostic,), metadata, domain_error)
            state = candidate
            state, theta, records, applied_events = _apply_events(
                compiled, next_t, state, theta, applied_events,
            )
            event_log.extend(records)
            while next_output < len(grid) and math.isclose(
                grid[next_output], next_t, rel_tol=1e-10, abs_tol=1e-10,
            ):
                states[next_output] = state
                next_output += 1
        if next_output != len(grid):
            raise contract_error("E-TIME-002", "/output_grid", "every output reached by a fixed step", next_output, stage="run")
    except ContractError as exc:
        return _incomplete(compiled, grid[:next_output], states[:next_output], event_log, exc.report.diagnostics, metadata, str(exc))
    return SimulationResult(
        kind="trajectory", time=np.asarray(grid), states=states, axes=("time", "state"),
        event_log=tuple(event_log), diagnostics=(), **_result_fields(compiled, metadata),
    )


def _seed_sequence(rng: Any) -> tuple[np.random.SeedSequence, dict[str, Any]]:
    if isinstance(rng, np.random.SeedSequence):
        sequence = rng
        origin = "SeedSequence"
    elif rng is None or (isinstance(rng, (int, np.integer)) and not isinstance(rng, (bool, np.bool_))):
        sequence = np.random.SeedSequence(None if rng is None else int(rng))
        origin = "entropy" if rng is None else "integer_seed"
    elif isinstance(rng, np.random.Generator):
        # One explicit draw seeds a fresh member hierarchy; no shared generator is
        # consumed by member execution, so scheduling cannot affect member paths.
        entropy = int(rng.integers(0, np.iinfo(np.uint64).max, dtype=np.uint64))
        sequence = np.random.SeedSequence(entropy)
        origin = "generator_seeded_hierarchy"
    else:
        raise contract_error(
            "E-CAP-001", "/rng", "None, an integer seed, SeedSequence, or numpy Generator", rng,
            stage="run",
        )
    return sequence, {
        "algorithm": "PCG64", "seed_sequence": "numpy.SeedSequence",
        "numpy_version": np.__version__, "origin": origin,
        "entropy": sequence.entropy, "spawn_key": tuple(sequence.spawn_key),
    }


def _member(compiled: CompiledProblem, sequence: np.random.SeedSequence, metadata: Mapping[str, Any]) -> SimulationResult | IncompleteResult:
    generator = np.random.default_rng(sequence)
    if compiled.backend == "ODE":
        return _simulate_ode(compiled, generator, metadata)
    if compiled.backend == "DDE":
        return _simulate_dde(compiled, generator, metadata)
    if compiled.backend == "DAE":
        from .dae import simulate_dae
        return simulate_dae(compiled, metadata)
    if compiled.backend == "RD_PDE":
        from .spatial import simulate_rd
        return simulate_rd(compiled, metadata)
    if compiled.backend == "SSA":
        return _simulate_ssa(compiled, generator, metadata)
    return _simulate_cle(compiled, generator, metadata)


def simulate(
    compiled: CompiledProblem, rng: Any = None, ensemble_size: int | None = None,
    sensitivities: bool | Sequence[str] = False,
) -> SimulationResult | SensitivityResult | EnsembleResult | IncompleteResult:
    """Run only the compiled recipe; temporary initial values/interventions are not parameters.

    ``sensitivities=True`` selects every declared trainable parameter.  A sequence
    selects an explicit ordered trainable subset and is supported for event-free
    ODE problems in this stage-B slice.
    """

    compiled = _compiled(compiled)
    requested_sensitivities = sensitivities is not False
    if requested_sensitivities:
        if compiled.backend != "ODE":
            raise contract_error(
                "E-CAP-001", "/sensitivities", "forward sensitivities on the ODE backend",
                compiled.backend, stage="run",
            )
        if ensemble_size is not None:
            raise contract_error(
                "E-CAP-001", "/ensemble_size", "None when requesting forward sensitivities",
                ensemble_size, stage="run",
            )
        trainable = tuple(item.id for item in compiled.problem.model.parameters if item.trainable)
        if sensitivities is True:
            parameter_order = trainable
        elif isinstance(sensitivities, Sequence) and not isinstance(sensitivities, (str, bytes, bytearray)):
            parameter_order = tuple(sensitivities)
        else:
            raise contract_error(
                "E-SCHEMA-001", "/sensitivities", "True, False, or an ordered parameter-ID sequence",
                sensitivities, stage="run",
            )
        if (
            not parameter_order or len(set(parameter_order)) != len(parameter_order)
            or any(name not in trainable for name in parameter_order)
        ):
            raise contract_error(
                "E-REF-001", "/sensitivities", "a non-empty unique subset of declared trainable parameters",
                parameter_order, stage="run",
            )
        root, root_metadata = _seed_sequence(rng)
        metadata = dict(root_metadata)
        metadata.update({"ensemble": False, "member_id": None, "substream": "root"})
        return _simulate_ode_sensitivities(compiled, metadata, parameter_order)
    if ensemble_size is not None and (
        isinstance(ensemble_size, bool) or not isinstance(ensemble_size, numbers.Integral) or ensemble_size <= 0
    ):
        raise contract_error("E-NUM-001", "/ensemble_size", "a positive integer or None", ensemble_size, stage="run")
    if compiled.backend in {"DDE", "DAE", "RD_PDE"} and ensemble_size is not None:
        raise contract_error(
            "E-CAP-001", "/ensemble_size", f"None for the single-trajectory {compiled.backend} slice",
            ensemble_size, stage="run",
        )
    root, root_metadata = _seed_sequence(rng)
    if ensemble_size is None:
        metadata = dict(root_metadata)
        metadata.update({"ensemble": False, "member_id": None, "substream": "root"})
        return _member(compiled, root, metadata)

    size = int(ensemble_size)
    children = root.spawn(size)
    members: list[SimulationResult] = []
    substreams: list[Any] = []
    # Member i always receives child i.  A parallel executor may reorder calls,
    # but may not reorder this seed-to-member assignment or the returned tuple.
    for member_id, child in enumerate(children):
        metadata = dict(root_metadata)
        metadata.update({
            "ensemble": True, "member_id": member_id, "ensemble_size": size,
            "substream": "spawn", "member_spawn_key": tuple(child.spawn_key),
        })
        result = _member(compiled, child, metadata)
        if isinstance(result, IncompleteResult):
            raise ContractError(ValidationReport(result.diagnostics))
        members.append(result)
        substreams.append({"member_id": member_id, "spawn_key": tuple(child.spawn_key)})
    ensemble_metadata = dict(root_metadata)
    ensemble_metadata.update({"ensemble": True, "ensemble_size": size, "substreams": tuple(substreams)})
    states = np.stack([member.states for member in members], axis=0)
    event_log = tuple({"member_id": index, "events": member.event_log} for index, member in enumerate(members))
    return EnsembleResult(
        kind="ensemble", time=np.asarray(compiled.output_grid), states=states,
        axes=("member", "time", "state"), event_log=event_log, diagnostics=(),
        members=tuple(members), member_ids=tuple(range(size)),
        **_result_fields(compiled, ensemble_metadata),
    )


__all__ = [
    "BACKEND_VERSION", "BackendCapability", "CompiledProblem", "EnsembleResult",
    "IncompleteResult", "SensitivityResult", "SimulationResult", "StateOutputSemantics",
    "UNDETERMINED_UNIT", "backend_capability", "capability_for",
    "cle_capability", "compile", "compile_problem", "dde_capability", "diffusion", "drift",
    "drift_jacobian", "noise_matrix", "ode_capability", "simulate", "ssa_capability",
    "validate_compilation",
]
