"""Immutable AIVC v1.0 declaration objects and basic contract validation.

The digest codec is deterministic UTF-8 JSON with sorted mapping keys and a
SHA-256 digest.  It intentionally does **not** claim complete RFC 8785 support.
Runtime rate-DAG evaluation and solver-specific checks are outside this module.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass, replace
from enum import Enum
import hashlib
import json
import numbers
import re
import unicodedata
from typing import Any, TypeAlias, TypeVar

from ._numeric import representable_float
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
from .units import Unit, UnitParseError, compatible, parse_unit


class Hardness(str, Enum):
    HARD = "HARD"
    SOFT = "SOFT"
    TEST = "TEST"


class ConstraintStage(str, Enum):
    COMPILE = "COMPILE"
    TRAJECTORY = "TRAJECTORY"
    DISTRIBUTION = "DISTRIBUTION"
    POSTERIOR = "POSTERIOR"
    QUALITATIVE = "QUALITATIVE"


class DirectiveStage(str, Enum):
    STRUCTURE = "structure"
    OVERRIDE = "override"
    EVENT = "event"


class Capability(str, Enum):
    NATIVE = "native"
    DERIVED = "derived"
    UNSUPPORTED = "unsupported"


class ApproximationPolicy(str, Enum):
    FORBID = "forbid"
    ALLOW_WITH_RECORD = "allow_with_record"
    ALLOW_AND_BLOCK_CLAIMS = "allow_and_block_claims"


class FrozenSpec:
    """Shared recursive freezing and functional-update implementation."""

    def __post_init__(self) -> None:
        for item in fields(self):
            object.__setattr__(self, item.name, freeze_value(getattr(self, item.name)))

    def updated(self: "SpecT", **changes: Any) -> "SpecT":
        """Return a new specification, leaving this object unchanged."""

        return replace(self, **changes)

    with_updates = updated


SpecT = TypeVar("SpecT", bound="FrozenSpec")


@dataclass(frozen=True)
class EntitySpec(FrozenSpec):
    id: str
    kind: str
    name: str | None = None
    compartment: str | None = None
    metadata: Mapping[str, Any] = FrozenMap()
    provenance: tuple[Any, ...] = ()


@dataclass(frozen=True)
class VariableSpec(FrozenSpec):
    id: str
    entity_id: str
    role: str
    owner: str
    axes: tuple[str, ...]
    shape: tuple[int, ...]
    unit: str
    domain: str
    coordinates: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class ParameterSpec(FrozenSpec):
    id: str
    unit: str
    domain: str
    trainable: bool = False
    bounds: tuple[Any, Any] | None = None
    prior: Any = None
    context_dependence: Any = None


@dataclass(frozen=True)
class ReactionSpec(FrozenSpec):
    id: str
    reactants: Mapping[str, int]
    products: Mapping[str, int]
    rate_dag: Any
    compartment: str | None = None
    reversible_group: str | None = None
    delay: Any = None
    evidence: Any = None
    provenance: tuple[Any, ...] = ()


@dataclass(frozen=True)
class RegulationSpec(FrozenSpec):
    id: str
    source_variable: str
    target_channel: str
    target_node: str
    function: Any
    sign: str | None = None
    delay: Any = None
    evidence: Any = None


@dataclass(frozen=True)
class UnknownTermSpec(FrozenSpec):
    id: str
    function: Any
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    operator_version: str
    topology_mask: Any = None
    projection: Any = None
    value_transform: Any = None
    regularization: Any = None
    hard_constraint_certificate: Any = None


@dataclass(frozen=True)
class ModelBlock(FrozenSpec):
    id: str
    ports: tuple[Any, ...] = ()
    variables: tuple[str, ...] = ()
    contributions: tuple[Any, ...] = ()
    constraints: tuple[str, ...] = ()
    provenance: tuple[Any, ...] = ()


@dataclass(frozen=True)
class ApproximationRecord(FrozenSpec):
    id: str
    source_model: str
    source_level: str
    target_level: str
    assumptions: tuple[Any, ...]
    dropped_terms: tuple[Any, ...]
    validity_domain: Any
    tolerance: Any
    scaling: Any = None
    rate_parameter_map: Any = None
    units: Mapping[str, str] | None = None
    volume: Any = None
    truncation_boundary: Any = None
    error_budget: Any = None


@dataclass(frozen=True)
class ObservationKernel(FrozenSpec):
    id: str
    state_refs: tuple[str, ...]
    observed_axes: tuple[str, ...]
    observed_unit: str
    support: str
    operator_ref: Any
    likelihood_ref: Any
    design_requirements: Any


@dataclass(frozen=True)
class ObservationSpec(FrozenSpec):
    spec_version: str
    observation_id: str
    modality: str
    dataset_ref: Any
    entity_map: Any
    observed_variables: tuple[Any, ...]
    state: Any
    coordinates: Any
    design: Any
    observation_operator: Any
    likelihood: Any
    intended_claims: tuple[str, ...]
    identifiability: Any
    validation: Any


@dataclass(frozen=True)
class InterventionSpec(FrozenSpec):
    spec_version: str
    intervention_id: str
    kind: str
    targets: tuple[Any, ...]
    mechanism: Any
    exposure: Any
    efficacy: Any
    context: Any
    combination: Any
    intended_claims: tuple[str, ...]
    nonidentifiable_claims: tuple[str, ...]


@dataclass(frozen=True)
class InterventionDirective(FrozenSpec):
    stage: DirectiveStage | str
    spec_ref: str
    resolved_targets: tuple[Any, ...]
    operator: str
    value: Any = None
    unit: str | None = None
    time: float | None = None
    order: int | None = None

    def __post_init__(self) -> None:
        try:
            object.__setattr__(self, "stage", DirectiveStage(self.stage))
        except (TypeError, ValueError) as exc:
            raise contract_error(
                "E-SCHEMA-001", "/stage", "structure, override, or event", self.stage,
                remedy="Use an explicit intervention execution stage.",
            ) from exc
        super().__post_init__()


@dataclass(frozen=True)
class ConstraintSpec(FrozenSpec):
    id: str
    kind: str
    scope: Any
    stage: ConstraintStage | str
    requires: tuple[str, ...]
    semantics: Any
    tolerance: Any
    provenance: Any
    hardness: Hardness | str  # Deliberately no default.

    def __post_init__(self) -> None:
        try:
            object.__setattr__(self, "hardness", Hardness(self.hardness))
            object.__setattr__(self, "stage", ConstraintStage(self.stage))
        except (TypeError, ValueError) as exc:
            raise contract_error(
                "E-SCHEMA-001", "/hardness", "explicit HARD, SOFT, or TEST and a valid stage",
                {"hardness": self.hardness, "stage": self.stage},
                remedy="Declare constraint hardness and stage explicitly.",
            ) from exc
        super().__post_init__()


@dataclass(frozen=True)
class StateInitial(FrozenSpec):
    x0: Any


@dataclass(frozen=True)
class DAEInitial(FrozenSpec):
    x0: Any
    z0: Any


@dataclass(frozen=True)
class HistoryInitial(FrozenSpec):
    phi: Any
    event_memory0: Any


@dataclass(frozen=True)
class DensityInitial(FrozenSpec):
    values: Any
    support: Any
    measure: str


@dataclass(frozen=True)
class FieldInitial(FrozenSpec):
    values: Any
    grid: Any


@dataclass(frozen=True)
class JointInitial(FrozenSpec):
    """Initial-condition blocks keyed by their non-overlapping ModelBlock ID."""

    components: Mapping[str, Any]

    @property
    def blocks(self) -> Mapping[str, Any]:
        return self.components


InitialCondition: TypeAlias = (
    StateInitial | DAEInitial | HistoryInitial | DensityInitial | FieldInitial | JointInitial
)


@dataclass(frozen=True)
class ScheduledEvent(FrozenSpec):
    """A precompiled event; time/order default to those on its directive."""

    directive: InterventionDirective
    time: float | None = None
    order: int | None = None

    def __post_init__(self) -> None:
        if self.time is None:
            object.__setattr__(self, "time", self.directive.time)
        if self.order is None:
            object.__setattr__(self, "order", self.directive.order)
        super().__post_init__()


@dataclass(frozen=True)
class ModelSpec(FrozenSpec):
    # Every collection is an ordered tuple (or an immutable mapping).  In
    # particular state_order/channel_order are semantic axis order, not sets.
    blocks: tuple[ModelBlock, ...] = ()
    port_bindings: tuple[Any, ...] = ()
    entities: tuple[EntitySpec, ...] = ()
    variables: tuple[VariableSpec, ...] = ()
    parameters: tuple[ParameterSpec, ...] = ()
    channels: tuple[ReactionSpec | RegulationSpec | UnknownTermSpec, ...] = ()
    observations: tuple[ObservationKernel | ObservationSpec, ...] = ()
    interventions: tuple[InterventionSpec | InterventionDirective, ...] = ()
    constraints: tuple[ConstraintSpec, ...] = ()
    provenance: tuple[Any, ...] = ()
    state_order: tuple[str, ...] = ()
    channel_order: tuple[str, ...] = ()

    @property
    def model_digest(self) -> str:
        return stable_digest(self)


@dataclass(frozen=True)
class ProblemSpec(FrozenSpec):
    model: ModelSpec
    parameter_bindings: Mapping[str, Any]
    initial: InitialCondition
    time_span: tuple[float, float]
    boundary: Any
    inputs: Any
    context: Any
    scheduled_events: tuple[ScheduledEvent, ...]
    approximations: tuple[ApproximationRecord, ...]
    output_grid: tuple[float, ...]

    @property
    def model_digest(self) -> str:
        return self.model.model_digest

    @property
    def parent_digest(self) -> str:
        """The immutable parent model digest used by cache invalidation."""

        return self.model.model_digest

    @property
    def problem_digest(self) -> str:
        return stable_digest(self)


@dataclass(frozen=True)
class BackendCapability(FrozenSpec):
    backend_id: str
    version: str
    state_kinds: tuple[str, ...]
    supports_history: Capability | str
    supports_events: Capability | str
    supports_time_dependent_rates: Capability | str
    supports_density: Capability | str
    supports_spatial_field: Capability | str
    supports_algebraic_init: Capability | str
    supports_exact_jump: Capability | str
    supports_ito: Capability | str
    supports_stratonovich: Capability | str
    boundary_types: tuple[str, ...]
    supports_sensitivity: Capability | str
    max_dim: int | None
    approximation_policy: ApproximationPolicy | str

    def __post_init__(self) -> None:
        try:
            for name in (
                "supports_history", "supports_events", "supports_time_dependent_rates",
                "supports_density", "supports_spatial_field", "supports_algebraic_init",
                "supports_exact_jump", "supports_ito", "supports_stratonovich",
                "supports_sensitivity",
            ):
                object.__setattr__(self, name, Capability(getattr(self, name)))
            object.__setattr__(self, "approximation_policy", ApproximationPolicy(self.approximation_policy))
        except (TypeError, ValueError) as exc:
            raise contract_error(
                "E-CAP-001", "/capabilities", "native, derived, or unsupported capabilities",
                str(self), stage="compile", remedy="Declare every backend capability explicitly.",
            ) from exc
        super().__post_init__()


# ---------------------------------------------------------------------------
# Deterministic content codec and digests


def _canonical_value(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Unit):
        return value.canonical
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        if not unicodedata.is_normalized("NFC", value):
            raise contract_error("E-SERIAL-001", "", "NFC strings", "non-NFC string")
        return value
    if isinstance(value, numbers.Integral):
        integer = int(value)
        if abs(integer) > 2**53 - 1:
            raise contract_error("E-SERIAL-001", "", "JSON safe integer", integer)
        return integer
    if isinstance(value, numbers.Real):
        # A numeric ``numbers.Real`` may still be unrepresentable as a finite
        # float (e.g. ``Fraction(10**400)``); report it through the codec's own
        # E-SERIAL-001 diagnostic instead of leaking ``OverflowError``.
        number = _representable_float(value)
        if number is None:
            raise contract_error("E-SERIAL-001", "", "finite JSON number", repr(value))
        return number
    # Pure-data operators own their stable public codec.  Handle RateDAG before
    # generic dataclass traversal so its derived, MappingProxyType node index
    # never leaks into the persisted/digested representation.
    if type(value).__name__ == "RateDAG" and callable(getattr(value, "to_dict", None)):
        return _canonical_value(value.to_dict())
    if is_dataclass(value) and not isinstance(value, type):
        return {
            "__type__": type(value).__name__,
            **{item.name: _canonical_value(getattr(value, item.name)) for item in fields(value)},
        }
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise contract_error("E-SERIAL-001", "", "string mapping keys", repr(key))
            if not unicodedata.is_normalized("NFC", key):
                raise contract_error("E-SERIAL-001", "", "NFC mapping keys", key)
            result[key] = _canonical_value(item)
        return result
    if isinstance(value, (tuple, list)):
        return [_canonical_value(item) for item in value]
    raise contract_error(
        "E-SERIAL-001", "", "a specification composed of supported JSON values",
        type(value).__name__, remedy="Register/serialize operator objects before digesting.",
    )


def canonical_json(value: Any) -> str:
    """Return deterministic JSON for currently supported declaration values."""

    return json.dumps(
        _canonical_value(value), ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False,
    )


def stable_digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Validation helpers


_POINTER_ESCAPE = str.maketrans({"~": "~0", "/": "~1"})


def _pointer(*parts: Any) -> str:
    return "".join("/" + str(part).translate(_POINTER_ESCAPE) for part in parts)


def _brief(value: Any, limit: int = 160) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    text = repr(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


class _Validator:
    def __init__(self) -> None:
        self.diagnostics: list[Diagnostic] = []

    def error(
        self, code: str, path: str, expected: Any, actual: Any, *,
        stage: str = "schema", object_ref: Any = None, scope: str | None = None,
        remedy: str = "", claim_ids: Iterable[str] = (),
    ) -> None:
        self.diagnostics.append(Diagnostic(
            code=code, severity=Severity.ERROR, stage=stage, path=path,
            object_ref=object_ref, expected=expected, actual=_brief(actual),
            blocking_scope=scope or stage, claim_ids=tuple(claim_ids), remedy=remedy,
        ))

    def warning(
        self, code: str, path: str, expected: Any, actual: Any, *,
        stage: str = "schema", object_ref: Any = None, remedy: str = "",
    ) -> None:
        self.diagnostics.append(Diagnostic(
            code=code, severity=Severity.WARNING, stage=stage, path=path,
            object_ref=object_ref, expected=expected, actual=_brief(actual),
            blocking_scope=None, claim_ids=(), remedy=remedy,
        ))

    def report(self) -> ValidationReport:
        return ValidationReport(tuple(self.diagnostics))


def _valid_id(value: Any) -> bool:
    return isinstance(value, str) and bool(value) and unicodedata.is_normalized("NFC", value)


def _check_id(v: _Validator, value: Any, path: str, kind: str) -> None:
    if not _valid_id(value):
        v.error("E-SCHEMA-001", path, "non-empty NFC string ID", value,
                object_ref=(kind, value), remedy="Provide a stable, case-sensitive NFC ID.")


def _duplicates(values: Iterable[str]) -> set[str]:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for value in values:
        if value in seen:
            duplicates.add(value)
        seen.add(value)
    return duplicates


def _unit(v: _Validator, expression: Any, path: str, object_ref: Any = None) -> Unit | None:
    try:
        return parse_unit(expression)
    except (UnitParseError, TypeError, ValueError) as exc:
        v.error("E-UNIT-001", path, "a recognised explicit unit expression", expression,
                object_ref=object_ref, remedy=str(exc))
        return None


def _is_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))


def _nested_shape(value: Any) -> tuple[int, ...] | None:
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        return ()
    if not _is_sequence(value):
        return None
    length = len(value)
    if not length:
        return (0,)
    child = _nested_shape(value[0])
    if child is None or any(_nested_shape(item) != child for item in value):
        return None
    return (length,) + child


def _numeric_leaves(value: Any) -> Iterable[Any]:
    if isinstance(value, Mapping):
        for item in value.values():
            yield from _numeric_leaves(item)
    elif _is_sequence(value):
        for item in value:
            yield from _numeric_leaves(item)
    else:
        yield value


def _representable_float(value: Any) -> float | None:
    """Return ``value`` as a finite ``float``, or ``None`` when it cannot be one.

    This is the single explicit conversion boundary for numeric validator
    inputs.  ``float(10**400)`` raises ``OverflowError`` and some
    ``numbers.Real`` implementations raise ``ValueError``; a validator must
    report a diagnostic at the offending field instead of leaking a Python
    error, so every finite check funnels through the shared pure helper in
    :mod:`cytoweave._numeric`.
    """

    return representable_float(value)


def _check_finite(v: _Validator, value: Any, path: str, *, code: str = "E-NUM-001") -> None:
    for item in _numeric_leaves(value):
        if _representable_float(item) is None:
            v.error(code, path, "finite numeric values", item, stage="problem", scope="problem")


def _leaf_items(value: Any, suffix: str = "") -> Iterable[tuple[str, Any]]:
    """Yield ``(JSON-pointer suffix, scalar leaf)`` for a nested plain value.

    Mappings are leaves here: parameter bindings are numeric scalars or nested
    numeric sequences, never label→value maps, so an unexpected mapping is
    reported at its own path instead of being silently traversed.
    """

    if _is_sequence(value):
        for index, item in enumerate(value):
            yield from _leaf_items(item, suffix + _pointer(index))
    else:
        yield suffix, value


def _domain_kind(domain: str) -> str:
    compact = domain.strip().lower().replace(" ", "").replace("_", "")
    compact = compact.replace("{", "").replace("}", "").replace("\\", "")
    if compact in {"nonnegativeinteger", "z>=0", "z0", "z0+", "nonnegativeint", "moleculecount"}:
        return "nonnegative_integer"
    if compact in {"integer", "z"}:
        return "integer"
    if compact in {"nonnegative", "nonnegative" "real", "r>=0", "r0", "r0+"}:
        return "nonnegative_real"
    if compact in {"unitinterval", "[0,1]", "probability", "proportion"}:
        return "unit_interval"
    return "other"


def _check_domain(v: _Validator, value: Any, domain: str, path: str, *, leaf_paths: bool = False) -> None:
    kind = _domain_kind(domain)
    if kind == "other":
        return
    if leaf_paths:
        items: Iterable[tuple[str, Any]] = _leaf_items(value)
    else:
        items = (("", item) for item in _numeric_leaves(value))
    for suffix, item in items:
        if isinstance(item, bool) or not isinstance(item, numbers.Real):
            v.error("E-STATE-001", path + suffix, domain, item, stage="problem")
            continue
        number = _representable_float(item)
        if number is None:
            # The calling validator already reported non-finite/unrepresentable
            # leaves with E-NUM-001; domain membership is undefined for them.
            continue
        bad = False
        if kind == "nonnegative_integer":
            bad = not number.is_integer() or item < 0
        elif kind == "integer":
            bad = not number.is_integer()
        elif kind == "nonnegative_real":
            bad = item < 0
        elif kind == "unit_interval":
            bad = not 0 <= item <= 1
        if bad:
            v.error("E-STATE-001", path + suffix, domain, item, stage="problem")


def _check_binding_numeric_leaves(v: _Validator, value: Any, path: str) -> bool:
    """Reject non-real, boolean, complex, and non-finite binding leaves.

    Returns ``True`` only when every leaf is a finite real number representable
    as a ``float``, so callers can safely run shape, unit-conversion, domain,
    and bounds checks afterwards.  Diagnostics carry the JSON pointer of the
    offending leaf; an oversized integer is reported rather than overflowing
    ``float`` conversion.
    """

    valid = True
    for suffix, leaf in _leaf_items(value):
        if _representable_float(leaf) is None:
            v.error(
                "E-NUM-001", path + suffix,
                "a finite real numeric parameter value representable as float", leaf,
                stage="problem",
            )
            valid = False
    return valid


def _validated_bounds(
    v: _Validator, bounds: Any, path: str,
) -> tuple[float | None, float | None] | None:
    """Return numeric inclusive bounds or ``None`` after reporting a bad shape."""

    if bounds is None:
        return None
    if not _is_sequence(bounds) or len(bounds) != 2:
        v.error("E-SCHEMA-001", path + "/bounds", "(lower, upper) or None", bounds, stage="problem")
        return None
    lower, upper = bounds
    for name, item in (("lower", lower), ("upper", upper)):
        if item is None:
            continue
        if _representable_float(item) is None:
            v.error(
                "E-NUM-001", path + "/bounds/" + name,
                "a finite real bound or None", item, stage="problem",
            )
            return None
    return (
        None if lower is None else float(lower),
        None if upper is None else float(upper),
    )


def _output_unit_kind(declared_unit: Any, target_unit: Any) -> str | None:
    """Classify a declared mapped output unit relative to the declared unit.

    Declarations use the same structural rule as the backend output-semantics
    projection; this wrapper keeps the declaration-side call sites stable while
    the shared classification lives in ``_backend_contract``.  The import is
    local because the contract module imports this declaration module.
    """

    from ._backend_contract import _mapped_unit_kind

    return _mapped_unit_kind(declared_unit, target_unit)


# Explicit level vocabulary for cross-layer approximation claims.  Matching is
# by whole words (see ``_approximation_levels``), never by substring guessing.
_APPROXIMATION_LEVEL_TOKENS: Mapping[str, str] = {
    "cme": "count",
    "ssa": "count",
    "count": "count",
    "discrete": "count",
    "molecule": "count",
    "ode": "continuous",
    "cle": "continuous",
    "sde": "continuous",
    "dae": "continuous",
    "pde": "continuous",
    "continuous": "continuous",
    "concentration": "concentration",
    "density": "density",
}


def _approximation_levels(level: Any) -> frozenset[str]:
    if not isinstance(level, str) or not level.strip():
        return frozenset()
    words = re.split(r"[^a-z0-9]+", level.lower())
    return frozenset(
        _APPROXIMATION_LEVEL_TOKENS[word] for word in words if word in _APPROXIMATION_LEVEL_TOKENS
    )


def _missing_metadata(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (Mapping, Sequence)) and not isinstance(value, (str, bytes, bytearray)):
        return len(value) == 0
    return False


def _target_id(target: Any) -> str:
    if isinstance(target, str):
        return target
    if _is_sequence(target) and len(target) == 2:
        return str(target[1])
    if isinstance(target, Mapping) and "id" in target:
        return str(target["id"])
    return str(target)


def _reaction_has_delay(model: ModelSpec) -> bool:
    for channel in model.channels:
        if isinstance(channel, (ReactionSpec, RegulationSpec)) and channel.delay is not None:
            if isinstance(channel.delay, numbers.Real) and channel.delay == 0:
                continue
            return True
    return False


# ---------------------------------------------------------------------------
# Model validation


_MODEL_SEQUENCE_FIELDS = (
    "blocks", "entities", "variables", "parameters", "channels",
    "observations", "interventions", "constraints", "state_order", "channel_order",
)


def _model_collections_are_traversable(v: _Validator, model: ModelSpec) -> bool:
    """Report non-sequence top-level model collections before iterating them.

    ``ModelSpec`` fields are typed but Python does not enforce annotations, so a
    caller can construct e.g. ``ModelSpec(variables=object())``.  Iterating such
    a field would raise ``TypeError`` instead of returning a report.
    """

    valid = True
    for name in _MODEL_SEQUENCE_FIELDS:
        value = getattr(model, name)
        if not _is_sequence(value):
            v.error("E-SCHEMA-001", "/" + name, "an ordered immutable sequence", type(value).__name__)
            valid = False
    return valid


def _model_traversable(model: Any) -> bool:
    """True only when a model's ordered collections can be iterated safely."""

    return isinstance(model, ModelSpec) and all(
        _is_sequence(getattr(model, name)) for name in _MODEL_SEQUENCE_FIELDS
    )


def validate_model(model: ModelSpec, strict: bool = True) -> ValidationReport:
    """Validate model-level hard gates without raising on user input errors.

    ``strict=False`` may suppress future optional hints; it never suppresses an
    error.  Runtime rate-DAG semantics remain the reaction module's contract.
    """

    v = _Validator()
    if not isinstance(model, ModelSpec):
        v.error("E-SCHEMA-001", "", "ModelSpec", type(model).__name__)
        return v.report()
    if not _model_collections_are_traversable(v, model):
        return v.report()

    from . import mechanism
    try:
        mechanism.check_model(model)
        if mechanism.declared(model):
            mechanism.check_data(model)
    except ValueError as exc:
        v.error("E-CLAIM-001", mechanism.PATH, f"explicit mechanism policy v1: {exc}", "invalid")

    for index, entity in enumerate(model.entities):
        if not isinstance(entity, EntitySpec):
            v.error("E-SCHEMA-001", _pointer("entities", index), "EntitySpec", type(entity).__name__)
            continue
        _check_id(v, entity.id, _pointer("entities", index, "id"), "entity")
        if not entity.kind:
            v.error("E-SCHEMA-001", _pointer("entities", index, "kind"), "non-empty kind", entity.kind)
    entity_ids = [item.id for item in model.entities if isinstance(item, EntitySpec)]
    for duplicate in sorted(_duplicates(entity_ids)):
        v.error("E-SCHEMA-001", "/entities", "unique entity IDs", duplicate, object_ref=("entity", duplicate))
    entity_set = set(entity_ids)

    variable_set: set[str] = set()
    variable_by_id: dict[str, VariableSpec] = {}
    for index, variable in enumerate(model.variables):
        base = _pointer("variables", index)
        if not isinstance(variable, VariableSpec):
            v.error("E-SCHEMA-001", base, "VariableSpec", type(variable).__name__)
            continue
        _check_id(v, variable.id, base + "/id", "variable")
        if variable.id in variable_by_id:
            v.error("E-SCHEMA-001", base + "/id", "unique variable ID", variable.id,
                    object_ref=("variable", variable.id))
        variable_by_id[variable.id] = variable
        variable_set.add(variable.id)
        if variable.entity_id not in entity_set:
            v.error("E-SCHEMA-001", base + "/entity_id", "declared entity reference", variable.entity_id,
                    object_ref=("variable", variable.id))
        if not _valid_id(variable.owner):
            v.error("E-SCHEMA-001", base + "/owner", "non-empty owner ID", variable.owner,
                    object_ref=("variable", variable.id))
        if not _is_sequence(variable.axes) or not _is_sequence(variable.shape):
            v.error("E-SCHEMA-001", base, "ordered axis names and shape dimensions",
                    {"axes": variable.axes, "shape": variable.shape}, object_ref=("variable", variable.id))
            continue
        if len(variable.axes) != len(variable.shape):
            v.error("E-SCHEMA-001", base, "one axis per shape dimension",
                    {"axes": variable.axes, "shape": variable.shape}, object_ref=("variable", variable.id))
        if _duplicates(variable.axes):
            v.error("E-SCHEMA-001", base + "/axes", "unique ordered axis names", variable.axes)
        for axis_index, size in enumerate(variable.shape):
            if isinstance(size, bool) or not isinstance(size, int) or size < 0:
                v.error("E-SCHEMA-001", _pointer("variables", index, "shape", axis_index),
                        "non-negative integer dimension", size)
        _unit(v, variable.unit, base + "/unit", ("variable", variable.id))
        if not isinstance(variable.domain, str) or not variable.domain:
            v.error("E-SCHEMA-001", base + "/domain", "explicit non-empty state domain", variable.domain)
        if variable.coordinates is not None:
            if not isinstance(variable.coordinates, Mapping):
                v.error("E-SCHEMA-001", base + "/coordinates", "axis-to-coordinate mapping", variable.coordinates)
            else:
                for axis, size in zip(variable.axes, variable.shape):
                    if axis not in variable.coordinates:
                        v.error("E-SCHEMA-001", base + "/coordinates", f"coordinates for axis {axis!r}",
                                list(variable.coordinates))
                    elif not _is_sequence(variable.coordinates[axis]) or len(variable.coordinates[axis]) != size:
                        v.error("E-SCHEMA-001", base + "/coordinates/" + axis.translate(_POINTER_ESCAPE),
                                f"coordinate sequence of length {size}", variable.coordinates[axis])

    parameter_by_id: dict[str, ParameterSpec] = {}
    for index, parameter in enumerate(model.parameters):
        base = _pointer("parameters", index)
        if not isinstance(parameter, ParameterSpec):
            v.error("E-SCHEMA-001", base, "ParameterSpec", type(parameter).__name__)
            continue
        _check_id(v, parameter.id, base + "/id", "parameter")
        if parameter.id in parameter_by_id:
            v.error("E-SCHEMA-001", base + "/id", "unique parameter ID", parameter.id)
        parameter_by_id[parameter.id] = parameter
        _unit(v, parameter.unit, base + "/unit", ("parameter", parameter.id))
        if not parameter.domain:
            v.error("E-SCHEMA-001", base + "/domain", "explicit parameter domain", parameter.domain)
        _validated_bounds(v, parameter.bounds, base)

    channel_by_id: dict[str, Any] = {}
    reaction_ids: set[str] = set()
    for index, channel in enumerate(model.channels):
        base = _pointer("channels", index)
        if not isinstance(channel, (ReactionSpec, RegulationSpec, UnknownTermSpec)):
            v.error("E-SCHEMA-001", base, "ReactionSpec, RegulationSpec, or UnknownTermSpec",
                    type(channel).__name__)
            continue
        _check_id(v, channel.id, base + "/id", "channel")
        if channel.id in channel_by_id:
            v.error("E-SCHEMA-001", base + "/id", "unique channel ID", channel.id,
                    object_ref=("channel", channel.id))
        channel_by_id[channel.id] = channel
        if isinstance(channel, ReactionSpec):
            reaction_ids.add(channel.id)
            for field_name, stoichiometry in (("reactants", channel.reactants), ("products", channel.products)):
                if not isinstance(stoichiometry, Mapping):
                    v.error("E-SCHEMA-001", base + "/" + field_name, "immutable sparse variable→integer mapping",
                            stoichiometry)
                    continue
                for variable_id, coefficient in stoichiometry.items():
                    if variable_id not in variable_set:
                        v.error("E-SCHEMA-001", base + "/" + field_name, "declared variable reference", variable_id,
                                object_ref=("reaction", channel.id))
                    if isinstance(coefficient, bool) or not isinstance(coefficient, int) or coefficient < 0:
                        v.error("E-STATE-001", base + "/" + field_name, "non-negative integer stoichiometry",
                                coefficient, object_ref=("reaction", channel.id))
            if channel.rate_dag is None:
                v.error("E-SCHEMA-001", base + "/rate_dag", "explicit rate DAG", None,
                        object_ref=("reaction", channel.id), remedy="Provide a typed, acyclic rate DAG.")
        elif isinstance(channel, RegulationSpec):
            if channel.source_variable not in variable_set:
                v.error("E-SCHEMA-001", base + "/source_variable", "declared variable reference",
                        channel.source_variable)
            # A second pass below checks target_channel after all IDs are known.
        else:
            if not channel.operator_version:
                v.error("E-REF-001", base + "/operator_version", "registered operator version",
                        channel.operator_version)
            for ref in channel.inputs + channel.outputs:
                if ref not in variable_set and ref not in parameter_by_id:
                    v.error("E-SCHEMA-001", base, "declared variable/parameter reference", ref)

    for index, channel in enumerate(model.channels):
        if isinstance(channel, RegulationSpec) and channel.target_channel not in reaction_ids:
            v.error("E-SCHEMA-001", _pointer("channels", index, "target_channel"),
                    "declared reaction channel reference", channel.target_channel,
                    object_ref=("regulation", channel.id))

    for field_name, expected_ids in (("state_order", variable_set), ("channel_order", set(channel_by_id))):
        order = tuple(getattr(model, field_name))
        entries = []
        for ref in order:
            if not isinstance(ref, str):
                v.error("E-SCHEMA-001", "/" + field_name, "string axis entries", ref)
                continue
            entries.append(ref)
        duplicates = _duplicates(entries)
        for ref in entries:
            if ref not in expected_ids:
                v.error("E-SCHEMA-001", "/" + field_name, f"declared {field_name} reference", ref)
        for duplicate in sorted(duplicates):
            v.error("E-SCHEMA-001", "/" + field_name, "unique fixed axis entries", duplicate)
        if field_name == "channel_order":
            missing = expected_ids - set(entries)
            expected_description = "every declared channel exactly once"
        else:
            missing = {
                item.id for item in model.variables
                if isinstance(item, VariableSpec) and item.role.lower() in {"state", "dynamic"}
            } - set(entries)
            expected_description = "every dynamic state exactly once in fixed order"
        for ref in sorted(missing):
            v.error("E-SCHEMA-001", "/" + field_name, expected_description, ref)

    block_by_id: dict[str, ModelBlock] = {}
    owned: dict[str, str] = {}
    constraint_ids = {item.id for item in model.constraints if isinstance(item, ConstraintSpec)}
    for index, block in enumerate(model.blocks):
        base = _pointer("blocks", index)
        if not isinstance(block, ModelBlock):
            v.error("E-SCHEMA-001", base, "ModelBlock", type(block).__name__)
            continue
        _check_id(v, block.id, base + "/id", "block")
        if block.id in block_by_id:
            v.error("E-SCHEMA-001", base + "/id", "unique block ID", block.id)
        block_by_id[block.id] = block
        if not _is_sequence(block.variables) or not _is_sequence(block.constraints):
            v.error("E-SCHEMA-001", base, "ordered block variable/constraint references",
                    {"variables": block.variables, "constraints": block.constraints})
            continue
        for variable_id in block.variables:
            if variable_id not in variable_set:
                v.error("E-SCHEMA-001", base + "/variables", "declared variable reference", variable_id)
            if variable_id in owned:
                v.error("E-SCHEMA-001", base + "/variables", "single owner for a dynamic variable",
                        {"existing": owned[variable_id], "duplicate": block.id})
            owned[variable_id] = block.id
        for constraint_id in block.constraints:
            if constraint_id not in constraint_ids:
                v.error("E-SCHEMA-001", base + "/constraints", "declared constraint reference", constraint_id)
    if model.blocks:
        for index, variable in enumerate(model.variables):
            if not isinstance(variable, VariableSpec):
                continue
            if variable.owner not in block_by_id:
                v.error("E-SCHEMA-001", _pointer("variables", index, "owner"), "declared owning block",
                        variable.owner)
            elif variable.id not in block_by_id[variable.owner].variables:
                v.error("E-SCHEMA-001", _pointer("variables", index, "owner"),
                        f"membership in block {variable.owner!r}", variable.id)

    # Kernel and data record are two discriminated identities.  A same-ID pair
    # is the required linkage, not a duplicate; duplicates within either kind
    # remain hard errors.
    kernel_ids: set[str] = set()
    observation_data_ids: set[str] = set()
    for index, observation in enumerate(model.observations):
        base = _pointer("observations", index)
        if isinstance(observation, ObservationKernel):
            observation_id = observation.id
            _check_id(v, observation_id, base + "/id", "observation")
            if observation_id in kernel_ids:
                v.error("E-SCHEMA-001", base, "unique observation kernel ID", observation_id)
            kernel_ids.add(observation_id)
            if not _is_sequence(observation.state_refs):
                v.error("E-SCHEMA-001", base + "/state_refs", "ordered state references",
                        observation.state_refs)
            else:
                for ref in observation.state_refs:
                    if ref not in variable_set:
                        v.error("E-SCHEMA-001", base + "/state_refs", "declared variable reference", ref)
            _unit(v, observation.observed_unit, base + "/observed_unit", ("observation", observation_id))
            if not observation.support:
                v.error("E-OBS-001", base + "/support", "explicit observation support", observation.support)
        elif isinstance(observation, ObservationSpec):
            observation_id = observation.observation_id
            _check_id(v, observation_id, base + "/observation_id", "observation")
            if observation_id in observation_data_ids:
                v.error("E-SCHEMA-001", base, "unique observation data-record ID", observation_id)
            observation_data_ids.add(observation_id)
            if observation.dataset_ref is None:
                v.error("E-OBS-001", base + "/dataset_ref", "content-addressed dataset reference for data binding",
                        None, remedy="Use ObservationKernel when no dataset is available.")
        else:
            v.error("E-SCHEMA-001", base, "ObservationKernel or ObservationSpec", type(observation).__name__)

    for index, observation in enumerate(model.observations):
        if isinstance(observation, ObservationSpec):
            operator = observation.observation_operator
            kernel_ref = operator.get("kernel_ref") if isinstance(operator, Mapping) else None
            if not kernel_ref:
                v.error("E-OBS-001", _pointer("observations", index, "observation_operator", "kernel_ref"),
                        "resolved ObservationKernel reference", kernel_ref)
            elif kernel_ref not in kernel_ids:
                v.error("E-REF-001", _pointer("observations", index, "observation_operator", "kernel_ref"),
                        "declared ObservationKernel", kernel_ref)

    intervention_ids: set[str] = set()
    for index, intervention in enumerate(model.interventions):
        base = _pointer("interventions", index)
        if isinstance(intervention, InterventionDirective):
            if intervention.stage is not DirectiveStage.STRUCTURE:
                v.error("E-INT-001", base + "/stage", "structure directive in ModelSpec", intervention.stage)
            if not _is_sequence(intervention.resolved_targets):
                v.error("E-SCHEMA-001", base + "/resolved_targets", "ordered resolved targets",
                        intervention.resolved_targets)
                continue
            for target in intervention.resolved_targets:
                target_id = _target_id(target)
                if target_id not in channel_by_id and target_id not in parameter_by_id:
                    v.error("E-INT-001", base + "/resolved_targets", "mapped model channel/parameter", target_id)
        elif isinstance(intervention, InterventionSpec):
            _check_id(v, intervention.intervention_id, base + "/intervention_id", "intervention")
            if intervention.intervention_id in intervention_ids:
                v.error("E-SCHEMA-001", base + "/intervention_id", "unique intervention record ID",
                        intervention.intervention_id)
            intervention_ids.add(intervention.intervention_id)
            if intervention.kind == "combination":
                components = intervention.combination.get("component_ids", ()) if isinstance(intervention.combination, Mapping) else ()
                if len(components) < 2:
                    v.error("E-INT-002", base + "/combination", "at least two combination components", components)
        else:
            v.error("E-SCHEMA-001", base, "InterventionSpec or InterventionDirective", type(intervention).__name__)

    constraint_ids_seen: set[str] = set()
    for index, constraint in enumerate(model.constraints):
        base = _pointer("constraints", index)
        if not isinstance(constraint, ConstraintSpec):
            v.error("E-SCHEMA-001", base, "ConstraintSpec", type(constraint).__name__)
            continue
        _check_id(v, constraint.id, base + "/id", "constraint")
        if constraint.id in constraint_ids_seen:
            v.error("E-SCHEMA-001", base + "/id", "unique constraint ID", constraint.id)
        constraint_ids_seen.add(constraint.id)
        if not isinstance(constraint.hardness, Hardness):
            v.error("E-SCHEMA-001", base + "/hardness", "explicit HARD/SOFT/TEST", constraint.hardness)
        for name in ("scope", "semantics", "tolerance", "provenance"):
            if getattr(constraint, name) is None:
                v.error("E-SCHEMA-001", base + "/" + name, "explicit required constraint metadata", None)
        if constraint.hardness is Hardness.HARD and not constraint.provenance:
            v.error("E-SCHEMA-001", base + "/provenance",
                    "non-empty structural certificate/provenance for HARD constraint", constraint.provenance)

    return v.report()


# ---------------------------------------------------------------------------
# Problem validation


def _validate_initial_values(
    v: _Validator, values: Any, labels: tuple[str, ...], variables: Mapping[str, VariableSpec],
    path: str,
) -> None:
    _check_finite(v, values, path)
    if isinstance(values, Mapping):
        unknown = set(values) - set(labels)
        missing = set(labels) - set(values)
        for ref in sorted(unknown):
            v.error("E-SCHEMA-001", path, "only declared initial-state labels", ref, stage="problem")
        for ref in sorted(missing):
            v.error("E-SCHEMA-001", path, "initial value for every required state label", ref, stage="problem")
        pairs = [(ref, values[ref]) for ref in labels if ref in values]
    elif _is_sequence(values):
        if len(values) != len(labels):
            v.error("E-SCHEMA-001", path, f"{len(labels)} values in fixed state order", len(values),
                    stage="problem")
        pairs = list(zip(labels, values))
    else:
        v.error("E-SCHEMA-001", path, "label→value mapping or fixed-order sequence", values, stage="problem")
        return
    for ref, item in pairs:
        variable = variables.get(ref)
        if variable is None:
            continue
        item_path = path + "/" + ref.translate(_POINTER_ESCAPE)
        shape = _nested_shape(item)
        if shape is not None and shape != variable.shape:
            v.error("E-SCHEMA-001", item_path, f"shape {variable.shape} with axes {variable.axes}", shape,
                    stage="problem")
        _check_domain(v, item, variable.domain, item_path)


def _validate_initial(v: _Validator, problem: ProblemSpec) -> None:
    model = problem.model
    variables = {item.id: item for item in model.variables if isinstance(item, VariableSpec)}
    initial = problem.initial
    if isinstance(initial, JointInitial):
        blocks = {item.id: item for item in model.blocks if isinstance(item, ModelBlock)}
        if not initial.components:
            v.error("E-SCHEMA-001", "/initial/components", "at least one initial-condition block", None,
                    stage="problem")
        for block_id, component in initial.components.items():
            base = "/initial/components/" + block_id.translate(_POINTER_ESCAPE)
            block = blocks.get(block_id)
            if block is None:
                v.error("E-SCHEMA-001", base, "declared non-overlapping block ID", block_id, stage="problem")
                continue
            labels = tuple(ref for ref in block.variables if ref in model.state_order)
            algebraic = tuple(
                ref for ref in block.variables
                if ref in variables and variables[ref].role.lower() in {"algebraic", "auxiliary"}
            )
            if isinstance(component, StateInitial):
                _validate_initial_values(v, component.x0, labels, variables, base + "/x0")
            elif isinstance(component, DAEInitial):
                _validate_initial_values(v, component.x0, labels, variables, base + "/x0")
                _validate_initial_values(v, component.z0, algebraic, variables, base + "/z0")
            elif isinstance(component, HistoryInitial):
                if component.phi is None or component.event_memory0 is None:
                    v.error("E-CAP-001", base, "history and explicit event memory", None, stage="problem")
                if isinstance(component.phi, Mapping) and "values" in component.phi:
                    _validate_initial_values(v, component.phi["values"], labels, variables, base + "/phi/values")
            elif isinstance(component, DensityInitial):
                _check_finite(v, component.values, base + "/values")
                if component.support is None or not component.measure:
                    v.error("E-SCHEMA-001", base, "explicit density support and measure", None, stage="problem")
            elif isinstance(component, FieldInitial):
                _check_finite(v, component.values, base + "/values")
                if component.grid is None:
                    v.error("E-SPACE-001", base + "/grid", "explicit spatial grid", None, stage="problem")
            else:
                v.error("E-SCHEMA-001", base, "non-nested supported discriminated initial condition",
                        type(component).__name__, stage="problem")
        if _reaction_has_delay(model) and not any(
            isinstance(item, HistoryInitial) for item in initial.components.values()
        ):
            v.error("E-CAP-001", "/initial", "HistoryInitial for delayed dynamics", "JointInitial without history",
                    stage="problem", remedy="Supply history covering the maximal delay and event memory.")
        if any(item.role.lower() in {"algebraic", "auxiliary"} for item in model.variables) and not any(
            isinstance(item, DAEInitial) for item in initial.components.values()
        ):
            v.error("E-CAP-001", "/initial", "DAEInitial component for algebraic state", "JointInitial without DAE",
                    stage="problem")
        return
    if isinstance(initial, StateInitial):
        _validate_initial_values(v, initial.x0, model.state_order, variables, "/initial/x0")
    elif isinstance(initial, DAEInitial):
        _validate_initial_values(v, initial.x0, model.state_order, variables, "/initial/x0")
        algebraic = tuple(item.id for item in model.variables if item.role.lower() in {"algebraic", "auxiliary"})
        _validate_initial_values(v, initial.z0, algebraic, variables, "/initial/z0")
    elif isinstance(initial, HistoryInitial):
        if initial.phi is None:
            v.error("E-CAP-001", "/initial/phi", "history covering [t0-max_delay,t0]", None, stage="problem")
        if initial.event_memory0 is None:
            v.error("E-CAP-001", "/initial/event_memory0", "explicit event memory (possibly empty)", None,
                    stage="problem")
        if isinstance(initial.phi, Mapping) and "values" in initial.phi:
            _validate_initial_values(v, initial.phi["values"], model.state_order, variables, "/initial/phi/values")
    elif isinstance(initial, DensityInitial):
        _check_finite(v, initial.values, "/initial/values")
        if initial.support is None or not initial.measure:
            v.error("E-SCHEMA-001", "/initial", "explicit density support and measure",
                    {"support": initial.support, "measure": initial.measure}, stage="problem")
    elif isinstance(initial, FieldInitial):
        _check_finite(v, initial.values, "/initial/values")
        if initial.grid is None:
            v.error("E-SPACE-001", "/initial/grid", "explicit spatial grid", None, stage="problem")
        if not any(item.role.lower() in {"field", "spatial_field"} for item in model.variables):
            v.error("E-SPACE-001", "/initial", "FieldInitial only for a declared spatial field",
                    type(initial).__name__, stage="problem")
    else:
        v.error("E-SCHEMA-001", "/initial", "State/DAE/History/Density/Field/JointInitial",
                type(initial).__name__, stage="problem")
        return

    if _reaction_has_delay(model) and not isinstance(initial, HistoryInitial):
        v.error("E-CAP-001", "/initial", "HistoryInitial for delayed dynamics", type(initial).__name__,
                stage="problem", remedy="A point state cannot replace a DDE history.")
    algebraic = any(item.role.lower() in {"algebraic", "auxiliary"} for item in model.variables)
    if algebraic and not isinstance(initial, DAEInitial):
        v.error("E-CAP-001", "/initial", "DAEInitial(x0,z0) for algebraic state", type(initial).__name__,
                stage="problem")


def _binding_parts(binding: Any) -> tuple[Any, str | None]:
    if isinstance(binding, Mapping) and "value" in binding:
        return binding["value"], binding.get("unit")
    return binding, None


def _scale_numeric(value: Any, factor: float, path: str) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, numbers.Real):
        number = _representable_float(value)
        if number is None:
            raise contract_error(
                "E-NUM-001", path, "finite numeric parameter values representable as float",
                value, stage="problem",
            )
        return number * factor
    if isinstance(value, (list, tuple)):
        return type(value)(_scale_numeric(item, factor, path) for item in value)
    raise contract_error(
        "E-SCHEMA-001", path, "finite numeric parameter values", value, stage="problem",
    )


def binding_value_in_declared_unit(parameter: "ParameterSpec", binding: Any) -> Any:
    """Return one binding value converted to the parameter's declared unit.

    A ``{"value": ..., "unit": ...}`` binding is a physical quantity in its own
    unit.  Runtime consumers must never read ``binding["value"]`` directly: the
    declared parameter unit defines the numerical scale used by bounds checks,
    execution and reporting.  Incompatible or unparseable units are rejected.
    """

    value, unit_expression = _binding_parts(binding)
    if unit_expression is None:
        return value
    path = "/parameter_bindings/" + parameter.id.translate(_POINTER_ESCAPE)
    try:
        supplied = parse_unit(unit_expression)
        expected = parse_unit(parameter.unit)
    except (UnitParseError, TypeError, ValueError) as exc:
        raise contract_error(
            "E-UNIT-001", path + "/unit", "a parseable explicit unit", unit_expression,
            stage="problem", remedy=str(exc),
        ) from exc
    if supplied.dimensions != expected.dimensions:
        raise contract_error(
            "E-UNIT-001", path + "/unit", parameter.unit, unit_expression, stage="problem",
            remedy="A binding unit must be convertible to the declared parameter unit.",
        )
    return _scale_numeric(value, supplied.conversion_factor_to(expected), path)


def normalized_parameter_bindings(problem: "ProblemSpec") -> dict[str, Any]:
    """Return every parameter value converted to its declared unit."""

    parameters = {
        item.id: item for item in problem.model.parameters if isinstance(item, ParameterSpec)
    }
    result: dict[str, Any] = {}
    for name, binding in problem.parameter_bindings.items():
        parameter = parameters.get(name)
        if parameter is None:
            raise contract_error(
                "E-SCHEMA-001", "/parameter_bindings", "only declared parameter IDs", name,
                stage="problem",
            )
        result[name] = binding_value_in_declared_unit(parameter, binding)
    return result


def _validate_bindings(v: _Validator, problem: ProblemSpec) -> None:
    model = problem.model
    if not isinstance(model, ModelSpec):
        # The caller already reported the invalid model; never dereference it.
        return
    parameters = {item.id: item for item in model.parameters if isinstance(item, ParameterSpec)}
    bindings = problem.parameter_bindings
    if not isinstance(bindings, Mapping):
        v.error("E-SCHEMA-001", "/parameter_bindings", "complete immutable parameter mapping", bindings,
                stage="problem")
        return
    for ref in sorted(set(parameters) - set(bindings)):
        v.error("E-SCHEMA-001", "/parameter_bindings", "binding for every declared parameter", ref,
                stage="problem")
    for ref in sorted(set(bindings) - set(parameters)):
        v.error("E-SCHEMA-001", "/parameter_bindings", "only declared parameter IDs", ref, stage="problem")
    for ref, parameter in parameters.items():
        if ref not in bindings:
            continue
        path = "/parameter_bindings/" + ref.translate(_POINTER_ESCAPE)
        value, unit_expression = _binding_parts(bindings[ref])
        if isinstance(value, Mapping):
            v.error("E-SCHEMA-001", path, "a scalar or rectangular numeric parameter value",
                    value, stage="problem")
            continue
        # Type and finiteness come first: a bool, complex, or NaN leaf must never
        # reach unit conversion or numeric bounds comparison.
        if not _check_binding_numeric_leaves(v, value, path):
            continue
        if _nested_shape(value) is None:
            v.error("E-SCHEMA-001", path, "a scalar or rectangular numeric parameter value",
                    value, stage="problem")
            continue
        if unit_expression is not None:
            try:
                value = binding_value_in_declared_unit(parameter, bindings[ref])
            except ContractError as exc:
                v.diagnostics.extend(exc.report.diagnostics)
                continue
        domain = parameter.domain if isinstance(parameter.domain, str) else ""
        if domain:
            _check_domain(v, value, domain, path, leaf_paths=True)
        bounds = _validated_bounds(v, parameter.bounds, path)
        if bounds is None:
            continue
        lower, upper = bounds
        # Bounds are inclusive and use the declared parameter unit, so they are
        # checked only after the unit conversion above.
        for suffix, leaf in _leaf_items(value):
            if (lower is not None and float(leaf) < lower) or (
                upper is not None and float(leaf) > upper
            ):
                v.error("E-STATE-001", path + suffix, f"value within {parameter.bounds}",
                        leaf, stage="problem")


def _finite_real(value: Any) -> bool:
    return _representable_float(value) is not None


def _valid_span(span: Any) -> bool:
    return (
        _is_sequence(span) and len(span) == 2
        and all(_finite_real(item) for item in span) and span[0] < span[1]
    )


def _validate_events(v: _Validator, problem: ProblemSpec) -> None:
    if not _model_traversable(problem.model):
        return
    if not _is_sequence(problem.scheduled_events):
        v.error("E-SCHEMA-001", "/scheduled_events", "ordered scheduled events",
                problem.scheduled_events, stage="problem")
        return
    variables = {item.id: item for item in problem.model.variables if isinstance(item, VariableSpec)}
    parameters = {item.id: item for item in problem.model.parameters if isinstance(item, ParameterSpec)}
    t0, t1 = problem.time_span if _valid_span(problem.time_span) else (None, None)
    previous: tuple[float, int] | None = None
    at_time: dict[float, list[tuple[int, ScheduledEvent]]] = {}
    for index, event in enumerate(problem.scheduled_events):
        base = _pointer("scheduled_events", index)
        if not isinstance(event, ScheduledEvent):
            v.error("E-SCHEMA-001", base, "ScheduledEvent", type(event).__name__, stage="problem")
            continue
        directive = event.directive
        if not isinstance(directive, InterventionDirective):
            v.error("E-SCHEMA-001", base + "/directive", "InterventionDirective",
                    type(directive).__name__, stage="problem")
            continue
        if not _is_sequence(directive.resolved_targets):
            v.error("E-SCHEMA-001", base + "/directive/resolved_targets", "ordered resolved targets",
                    directive.resolved_targets, stage="problem")
            continue
        if directive.stage is not DirectiveStage.EVENT:
            v.error("E-INT-001", base + "/directive/stage", "event directive", directive.stage, stage="problem")
        time, order = event.time, event.order
        if _representable_float(time) is None:
            v.error("E-TIME-001", base + "/time", "finite physical event time", time, stage="problem")
            if isinstance(time, numbers.Real) and not isinstance(time, bool):
                v.error("E-NUM-001", base + "/time", "a representable finite event time", time,
                        stage="problem")
            continue
        if t0 is not None and not t0 <= time <= t1:
            v.error("E-TIME-001", base + "/time", f"event within closed time span {problem.time_span}", time,
                    stage="problem")
        if isinstance(order, bool) or not isinstance(order, int):
            v.error("E-EVENT-001", base + "/order", "explicit integer event order", order, stage="problem")
        else:
            current = (float(time), order)
            if previous is not None and current < previous:
                v.error("E-EVENT-001", base, "events sorted by (time, order)", current, stage="problem")
            previous = current
            at_time.setdefault(float(time), []).append((index, event))
        for target in directive.resolved_targets:
            target_id = _target_id(target)
            target_spec = variables.get(target_id) or parameters.get(target_id)
            if target_spec is None:
                v.error("E-INT-001", base + "/directive/resolved_targets", "writable declared state/parameter target",
                        target_id, stage="problem")
            elif directive.unit is not None:
                supplied = _unit(v, directive.unit, base + "/directive/unit")
                expected = _unit(v, target_spec.unit, "/model/" + target_id + "/unit")
                if supplied is not None and expected is not None and supplied.dimensions != expected.dimensions:
                    v.error("E-UNIT-001", base + "/directive/unit", target_spec.unit, directive.unit,
                            stage="problem")
        if directive.time is not None and directive.time != time:
            v.error("E-EVENT-001", base + "/time", "time equal to directive.time", directive.time, stage="problem")
        if directive.order is not None and directive.order != order:
            v.error("E-EVENT-001", base + "/order", "order equal to directive.order", directive.order,
                    stage="problem")
    for time, events in at_time.items():
        orders = [event.order for _, event in events]
        if len(orders) != len(set(orders)):
            v.error("E-EVENT-001", "/scheduled_events", "unique explicit order for every same-time event",
                    {"time": time, "orders": orders}, stage="problem",
                    remedy="Give non-commuting same-time writes a unique total order.")
        # ``events`` is the same-time sub-list, not the global event tuple, so
        # store the previous write's order (never a global index) per target.
        # A repeated same-time write to one target is unambiguous only when the
        # two events carry distinct explicit orders.
        last_order_by_target: dict[str, int] = {}
        for global_index, event in events:
            for target in event.directive.resolved_targets:
                target_id = _target_id(target)
                if target_id in last_order_by_target and event.order == last_order_by_target[target_id]:
                    v.error(
                        "E-EVENT-001",
                        _pointer("scheduled_events", global_index),
                        "unambiguous same-time write order",
                        target_id,
                        stage="problem",
                    )
                last_order_by_target[target_id] = event.order


def _validate_approximations(v: _Validator, problem: ProblemSpec) -> None:
    """Validate approximation records and their cross-layer mappings.

    A record that declares a volume scale or claims a count/density/concentration
    level change must also declare its state mapping, assumptions, and validity
    domain.  A same-scale level relabel (e.g. ODE -> CLE, both continuous) needs
    assumptions and a validity domain but no Omega, because it is not a volume
    claim.  A volume scale whose target unit is not declared stays allowed but is
    reported explicitly, so a caller never mistakes an undetermined unit for the
    declared count unit.
    """

    approximations = problem.approximations
    if not _is_sequence(approximations):
        v.error("E-SCHEMA-001", "/approximations", "ordered approximation records",
                approximations, stage="problem")
        return
    state_variables: dict[str, VariableSpec] = {}
    if _model_traversable(problem.model):
        variables = {item.id: item for item in problem.model.variables if isinstance(item, VariableSpec)}
        state_variables = {
            ref: variables[ref] for ref in problem.model.state_order if ref in variables
        }
    seen: set[str] = set()
    volumes: list[float] = []
    output_units: dict[str, Unit] = {}
    mapping_texts: list[str] = []
    for index, record in enumerate(approximations):
        base = _pointer("approximations", index)
        if not isinstance(record, ApproximationRecord):
            v.error("E-APPROX-001", base, "ApproximationRecord",
                    type(record).__name__, stage="problem")
            continue
        _check_id(v, record.id, base + "/id", "approximation")
        if isinstance(record.id, str):
            if record.id in seen:
                v.error("E-APPROX-001", base + "/id", "unique approximation ID", record.id,
                        stage="problem")
            seen.add(record.id)
        if not isinstance(record.source_model, str) or not record.source_model.strip():
            v.error("E-SCHEMA-001", base + "/source_model", "non-empty source model identity",
                    record.source_model, stage="problem")
        source_levels = _approximation_levels(record.source_level)
        target_levels = _approximation_levels(record.target_level)
        for name, level in (("source_level", record.source_level), ("target_level", record.target_level)):
            if not isinstance(level, str) or not level.strip():
                v.error("E-SCHEMA-001", base + "/" + name, "explicit source/target level",
                        level, stage="problem")

        assumptions_ok = _is_sequence(record.assumptions)
        if not assumptions_ok:
            v.error("E-SCHEMA-001", base + "/assumptions", "ordered assumption records",
                    record.assumptions, stage="problem")
        if not _is_sequence(record.dropped_terms):
            v.error("E-SCHEMA-001", base + "/dropped_terms", "ordered dropped-term records",
                    record.dropped_terms, stage="problem")
        scaling = record.scaling
        if scaling is not None and not isinstance(scaling, Mapping):
            v.error("E-SCHEMA-001", base + "/scaling", "an explicit state/drift/noise mapping",
                    scaling, stage="problem")
            scaling = None

        volume = record.volume
        declared_volume = volume is not None
        if declared_volume:
            converted_volume = _representable_float(volume)
            if converted_volume is None or converted_volume <= 0:
                v.error("E-APPROX-001", base + "/volume", "a finite positive Omega representable as float",
                        volume, stage="problem")
                volume = None
            else:
                volume = converted_volume
                volumes.append(volume)

        declared_units: dict[str, str] = {}
        units = record.units
        if units is not None:
            if not isinstance(units, Mapping):
                v.error("E-SCHEMA-001", base + "/units", "a component-to-unit mapping", units,
                        stage="problem")
            else:
                for name, expression in units.items():
                    unit_path = base + "/units/" + str(name).translate(_POINTER_ESCAPE)
                    if not isinstance(name, str) or not name:
                        v.error("E-SCHEMA-001", unit_path, "a non-empty declared ID", name,
                                stage="problem")
                        continue
                    if _unit(v, expression, unit_path, ("approximation", record.id)) is None:
                        continue
                    variable = state_variables.get(name)
                    if variable is not None and _output_unit_kind(variable.unit, expression) is None:
                        v.error(
                            "E-UNIT-001", unit_path,
                            f"a unit derived from {variable.unit!r} by a volume scale",
                            expression, stage="problem",
                            remedy="A mapped output unit is either the declared unit or the declared unit per volume (e.g. molecule/L).",
                        )
                    declared_units[name] = expression

        mapping_text = scaling.get("state") if isinstance(scaling, Mapping) else None
        has_mapping = isinstance(mapping_text, str) and bool(mapping_text.strip())
        same_scale = bool(source_levels) and source_levels == target_levels
        level_change = bool(source_levels) and bool(target_levels) and source_levels != target_levels
        # A level change that involves the count/density/concentration scale is a
        # physical-volume claim: it needs an explicit Omega and state mapping.  A
        # same-scale relabel (e.g. ODE -> CLE, both continuous) is a declared
        # approximation but not a volume claim, so it requires assumptions and a
        # validity domain without inventing a physical unit.
        physical_claim = level_change and bool(
            (source_levels | target_levels) & {"count", "density", "concentration"}
        )
        # ``units`` alone is descriptive metadata (e.g. a fixed buffered species);
        # a declared volume map, a cross-scale level change, or a same-scale
        # relabel makes the record a claim about the computed states.
        semantic_change = volume is not None or level_change or same_scale
        if not semantic_change:
            continue
        if volume is not None and not has_mapping:
            v.error(
                "E-APPROX-001", base + "/scaling",
                "an explicit state mapping for the declared volume scale", scaling,
                stage="problem",
                remedy='Declare scaling={"state": "x=X/Omega", ...} for the Omega mapping.',
            )
        if volume is None and physical_claim and not declared_volume:
            v.error(
                "E-APPROX-001", base + "/volume",
                "a finite positive Omega for the declared count/density/concentration level change",
                None, stage="problem",
                remedy="A count/density/concentration claim needs an explicit Omega state mapping.",
            )
        if not assumptions_ok or not record.assumptions:
            v.error(
                "E-APPROX-001", base + "/assumptions",
                "explicit assumptions for a declared approximation (same-scale relabel or cross-scale claim)",
                record.assumptions, stage="problem",
            )
        if _missing_metadata(record.validity_domain):
            v.error(
                "E-APPROX-001", base + "/validity_domain",
                "an explicit validity domain for a declared approximation",
                record.validity_domain, stage="problem",
            )
        claims_concentration = bool(target_levels & {"concentration", "density"})
        if volume is not None:
            if has_mapping:
                mapping_texts.append(mapping_text.strip())
            for name, expression in declared_units.items():
                try:
                    parsed_unit = parse_unit(expression)
                except (UnitParseError, TypeError, ValueError):
                    continue
                previous = output_units.get(name)
                if previous is not None and previous != parsed_unit:
                    v.error(
                        "E-APPROX-001", base + "/units/" + name.translate(_POINTER_ESCAPE),
                        "one consistent declared output unit for the state", expression,
                        stage="problem",
                        remedy="Equal Omega values do not reconcile conflicting unit declarations.",
                    )
                else:
                    output_units[name] = parsed_unit
            undeclared_states = tuple(
                name for name in declared_units if state_variables and name not in state_variables
            )
            if undeclared_states:
                v.error(
                    "E-APPROX-001", base + "/units",
                    "output units for states of the volume mapping", undeclared_states,
                    stage="problem",
                )
            missing_units = tuple(ref for ref in state_variables if ref not in declared_units)
            misdeclared_units = tuple(
                ref for ref, expression in declared_units.items()
                if ref in state_variables
                and _output_unit_kind(state_variables[ref].unit, expression) != "concentration"
            )
            if claims_concentration and misdeclared_units:
                v.error(
                    "E-UNIT-001", base + "/units",
                    "an amount-per-volume unit for every state of the claim",
                    misdeclared_units, stage="problem",
                    remedy="A concentration/density claim cannot re-use a proportional scale unit.",
                )
            elif claims_concentration and missing_units:
                v.error(
                    "E-APPROX-001", base + "/units",
                    "a declared concentration/density output unit for every state", missing_units,
                    stage="problem",
                    remedy="A concentration/density claim needs an explicit unit such as 'molecule/L'.",
                )
            elif missing_units:
                v.warning(
                    "W-MAP-001", base + "/units",
                    "one declared output unit per volume-scaled state", missing_units,
                    stage="problem",
                    remedy=(
                        "Declare ApproximationRecord.units (e.g. {'X': 'molecule/L'}); "
                        "otherwise the reported unit is explicitly undetermined rather than the declared count unit."
                    ),
                )
        elif claims_concentration:
            missing_units = tuple(
                ref for ref in state_variables if ref not in declared_units
            )
            if missing_units:
                v.error(
                    "E-APPROX-001", base + "/units",
                    "a declared concentration/density output unit for every state", missing_units,
                    stage="problem",
                    remedy="A concentration/density claim needs an explicit unit such as 'molecule/L'.",
                )
    if len(mapping_texts) > 1 and len(set(mapping_texts)) > 1:
        v.error(
            "E-APPROX-001", "/approximations", "one consistent state mapping", mapping_texts,
            stage="problem",
            remedy="Equal Omega values do not reconcile conflicting state mappings.",
        )
    if len(volumes) > 1 and any(item != volumes[0] for item in volumes[1:]):
        v.error(
            "E-APPROX-001", "/approximations", "one consistent positive volume", volumes,
            stage="problem",
            remedy="One compiled problem is evaluated at one Omega; split the run per volume.",
        )


def validate_problem(problem: ProblemSpec, strict: bool = True) -> ValidationReport:
    """Revalidate the model and all basic problem-level hard gates."""

    v = _Validator()
    if not isinstance(problem, ProblemSpec):
        v.error("E-SCHEMA-001", "", "ProblemSpec", type(problem).__name__)
        return v.report()
    model_report = validate_model(problem.model, strict=strict)
    v.diagnostics.extend(model_report.diagnostics)
    from . import mechanism
    if mechanism.declared(problem.model):
        if (not isinstance(problem.context, Mapping)
                or problem.context.get("is_experimental_data") is not False
                or problem.context.get("data_role") not in ("synthetic", "demonstration_only")):
            v.error("E-CLAIM-001", "/context", "explicit non-experimental synthetic context",
                    "missing or incompatible context", stage="problem")
        try:
            for item in fields(problem):
                if item.name != "model":
                    mechanism.check_data(getattr(problem, item.name))
            canonical_json(problem)
        except (ValueError, ContractError):
            v.error("E-CLAIM-001", mechanism.PATH, "pure data without callbacks",
                    "unserializable problem", stage="problem")

    # An invalid or non-traversable model is reported once and never
    # dereferenced below; problem-level fields that do not depend on it are
    # still checked.
    if _model_traversable(problem.model):
        _validate_bindings(v, problem)
        _validate_initial(v, problem)
    elif not isinstance(problem.parameter_bindings, Mapping):
        v.error("E-SCHEMA-001", "/parameter_bindings", "complete immutable parameter mapping",
                problem.parameter_bindings, stage="problem")

    span = problem.time_span
    span_ok = _valid_span(span)
    if not span_ok:
        v.error("E-TIME-001", "/time_span", "(t0,t1) with finite t0<t1", span, stage="problem")
        if _is_sequence(span):
            for index, item in enumerate(span):
                if (
                    isinstance(item, numbers.Real) and not isinstance(item, bool)
                    and _representable_float(item) is None
                ):
                    v.error("E-NUM-001", _pointer("time_span", index), "a finite representable time",
                            item, stage="problem")

    grid = problem.output_grid
    if not _is_sequence(grid) or not grid:
        v.error("E-TIME-001", "/output_grid", "non-empty strictly increasing output grid", grid, stage="problem")
    else:
        for index, item in enumerate(grid):
            item_ok = _finite_real(item)
            if not item_ok:
                v.error("E-NUM-001", _pointer("output_grid", index), "finite output time", item, stage="problem")
            if index and item_ok and _finite_real(grid[index - 1]) and not grid[index - 1] < item:
                v.error("E-TIME-001", _pointer("output_grid", index), "strictly increasing output times", item,
                        stage="problem")
            if span_ok and item_ok and not span[0] <= item <= span[1]:
                v.error("E-TIME-001", _pointer("output_grid", index), f"time within {span}", item, stage="problem")

    _validate_approximations(v, problem)
    _validate_events(v, problem)
    return v.report()


__all__ = [
    "ApproximationPolicy", "ApproximationRecord", "BackendCapability", "Capability",
    "ConstraintSpec", "ConstraintStage", "DAEInitial", "DensityInitial", "DirectiveStage",
    "EntitySpec", "FieldInitial", "FrozenMap", "FrozenSpec", "Hardness", "HistoryInitial",
    "InitialCondition", "InterventionDirective", "InterventionSpec", "JointInitial",
    "ModelBlock", "ModelSpec", "ObservationKernel", "ObservationSpec", "ParameterSpec",
    "ProblemSpec", "ReactionSpec", "RegulationSpec", "ScheduledEvent", "StateInitial",
    "UnknownTermSpec", "VariableSpec", "canonical_json", "stable_digest", "validate_model",
    "validate_problem",
]
