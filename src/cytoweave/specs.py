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
import math
import numbers
import unicodedata
from typing import Any, TypeAlias, TypeVar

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
        number = float(value)
        if not math.isfinite(number):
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


def _check_finite(v: _Validator, value: Any, path: str, *, code: str = "E-NUM-001") -> None:
    for item in _numeric_leaves(value):
        if isinstance(item, bool) or not isinstance(item, numbers.Real) or not math.isfinite(float(item)):
            v.error(code, path, "finite numeric values", item, stage="problem", scope="problem")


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


def _check_domain(v: _Validator, value: Any, domain: str, path: str) -> None:
    kind = _domain_kind(domain)
    if kind == "other":
        return
    for item in _numeric_leaves(value):
        if isinstance(item, bool) or not isinstance(item, numbers.Real):
            v.error("E-STATE-001", path, domain, item, stage="problem")
            continue
        bad = False
        if kind == "nonnegative_integer":
            bad = not float(item).is_integer() or item < 0
        elif kind == "integer":
            bad = not float(item).is_integer()
        elif kind == "nonnegative_real":
            bad = item < 0
        elif kind == "unit_interval":
            bad = not 0 <= item <= 1
        if bad:
            v.error("E-STATE-001", path, domain, item, stage="problem")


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


def validate_model(model: ModelSpec, strict: bool = True) -> ValidationReport:
    """Validate model-level hard gates without raising on user input errors.

    ``strict=False`` may suppress future optional hints; it never suppresses an
    error.  Runtime rate-DAG semantics remain the reaction module's contract.
    """

    v = _Validator()
    if not isinstance(model, ModelSpec):
        v.error("E-SCHEMA-001", "", "ModelSpec", type(model).__name__)
        return v.report()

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
        order = getattr(model, field_name)
        duplicates = _duplicates(order)
        for ref in order:
            if ref not in expected_ids:
                v.error("E-SCHEMA-001", "/" + field_name, f"declared {field_name} reference", ref)
        for duplicate in sorted(duplicates):
            v.error("E-SCHEMA-001", "/" + field_name, "unique fixed axis entries", duplicate)
        if field_name == "channel_order":
            missing = expected_ids - set(order)
            expected_description = "every declared channel exactly once"
        else:
            missing = {
                item.id for item in model.variables
                if isinstance(item, VariableSpec) and item.role.lower() in {"state", "dynamic"}
            } - set(order)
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
        return float(value) * factor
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
    parameters = {item.id: item for item in problem.model.parameters if isinstance(item, ParameterSpec)}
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
        value, unit_expression = _binding_parts(bindings[ref])
        path = "/parameter_bindings/" + ref.translate(_POINTER_ESCAPE)
        _check_finite(v, value, path)
        if unit_expression is not None:
            try:
                value = binding_value_in_declared_unit(parameter, bindings[ref])
            except ContractError as exc:
                v.diagnostics.extend(exc.report.diagnostics)
                continue
        _check_domain(v, value, parameter.domain, path)
        if parameter.bounds is not None and isinstance(value, numbers.Real):
            lower, upper = parameter.bounds
            if lower is not None and value < lower or upper is not None and value > upper:
                v.error("E-STATE-001", path, f"value within {parameter.bounds}", value, stage="problem")


def _finite_real(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, numbers.Real) and math.isfinite(float(value))


def _valid_span(span: Any) -> bool:
    return (
        _is_sequence(span) and len(span) == 2
        and all(_finite_real(item) for item in span) and span[0] < span[1]
    )


def _validate_events(v: _Validator, problem: ProblemSpec) -> None:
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
        if directive.stage is not DirectiveStage.EVENT:
            v.error("E-INT-001", base + "/directive/stage", "event directive", directive.stage, stage="problem")
        time, order = event.time, event.order
        if isinstance(time, bool) or not isinstance(time, numbers.Real) or not math.isfinite(float(time)):
            v.error("E-TIME-001", base + "/time", "finite physical event time", time, stage="problem")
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
        targets: dict[str, int] = {}
        for index, event in events:
            for target in event.directive.resolved_targets:
                target_id = _target_id(target)
                if target_id in targets and event.order == events[targets[target_id]][1].order:
                    v.error("E-EVENT-001", _pointer("scheduled_events", index), "unambiguous same-time write order",
                            target_id, stage="problem")
                targets[target_id] = index


def validate_problem(problem: ProblemSpec, strict: bool = True) -> ValidationReport:
    """Revalidate the model and all basic problem-level hard gates."""

    v = _Validator()
    if not isinstance(problem, ProblemSpec):
        v.error("E-SCHEMA-001", "", "ProblemSpec", type(problem).__name__)
        return v.report()
    model_report = validate_model(problem.model, strict=strict)
    v.diagnostics.extend(model_report.diagnostics)

    _validate_bindings(v, problem)
    _validate_initial(v, problem)

    span = problem.time_span
    span_ok = _valid_span(span)
    if not span_ok:
        v.error("E-TIME-001", "/time_span", "(t0,t1) with finite t0<t1", span, stage="problem")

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

    for index, approximation in enumerate(problem.approximations):
        if not isinstance(approximation, ApproximationRecord):
            v.error("E-APPROX-001", _pointer("approximations", index), "ApproximationRecord",
                    type(approximation).__name__, stage="problem")
        elif approximation.units is not None:
            for name, expression in approximation.units.items():
                _unit(v, expression, _pointer("approximations", index, "units", name))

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
