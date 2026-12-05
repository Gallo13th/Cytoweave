"""Stage E0 declarations and validation for pluggable pathway assemblies.

This module owns immutable :class:`AssemblyPlan` declarations and lazily exposes
the E1 composition functions implemented in :mod:`cytoweave.pathway_assembly`.
A valid plan or assembled model is not, by itself, a bound simulatable problem.

All declarations use the core deterministic JSON/SHA-256 codec.  No entity or
reaction identity is inferred from equal names, and no constraint hardness is
changed by context selection.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
import json
import math
import numbers
from typing import Any

from .errors import (
    ContractError,
    Diagnostic,
    FrozenMap,
    Severity,
    TestStatus,
    ValidationReport,
    contract_error,
)
from .specs import (
    ApproximationRecord,
    ConstraintSpec,
    FrozenSpec,
    Hardness,
    ModelSpec,
    VariableSpec,
    canonical_json,
    stable_digest,
    validate_model,
)
from .units import Unit, UnitParseError, parse_unit


class PathwayKind(str, Enum):
    GENE_REGULATION = "gene_regulation"
    SIGNALING = "signaling"
    METABOLISM = "metabolism"
    BIOCHEMICAL = "biochemical"
    POPULATION = "population"
    SPATIAL = "spatial"
    OBSERVATION_ADAPTER = "observation_adapter"


class PortRole(str, Enum):
    PROVIDER = "provider"
    ACCEPTOR = "acceptor"
    SHARED = "shared"


class PortSemantics(str, Enum):
    STATE = "state"
    RATE_MODIFIER = "rate_modifier"
    FLUX = "flux"
    EXTERNAL_INPUT = "external_input"
    BOUNDARY = "boundary"
    CONTEXT_REQUIREMENT = "context_requirement"


class TimeSemantics(str, Enum):
    PHYSICAL = "physical"
    SCALED = "scaled"
    NONE = "none"


class PortClosure(str, Enum):
    REQUIRED = "required"
    OPTIONAL = "optional"
    FORBIDDEN = "forbidden"


class DynamicLayer(str, Enum):
    CME = "CME"
    CLE = "CLE"
    ODE = "ODE"
    FPE = "FPE"
    RD_PDE = "RD_PDE"
    POP_DDE = "POP_DDE"


class TimeRegime(str, Enum):
    TRANSIENT = "transient"
    STEADY_STATE = "steady_state"
    EQUILIBRIUM = "equilibrium"
    UNSPECIFIED = "unspecified"


class SpaceRegime(str, Enum):
    WELL_MIXED = "well_mixed"
    EXPLICIT_SPACE = "explicit_space"
    UNSPECIFIED = "unspecified"


class ClosureMode(str, Enum):
    EXTERNAL_INPUT = "external_input"
    FIXED_PARAMETER = "fixed_parameter"
    EXCHANGE = "exchange"
    ZERO_FLUX = "zero_flux"
    FROZEN_STATE = "frozen_state"
    ALGEBRAIC = "algebraic"
    STEADY_STATE = "steady_state"


class RequirementKind(str, Enum):
    CONTEXT = "context"
    PORT = "port"
    PREMISE = "premise"


class RequirementStatus(str, Enum):
    SATISFIED = "SATISFIED"
    UNSATISFIED = "UNSATISFIED"
    UNKNOWN = "UNKNOWN"


class ConstraintDisposition(str, Enum):
    INHERITED = "INHERITED"
    RESCOPED = "RESCOPED"
    REPLACED = "REPLACED"
    EXCLUDED = "EXCLUDED"


def _enum(value: Any, enum_type: type[Enum], path: str) -> Any:
    try:
        return enum_type(value)
    except (TypeError, ValueError) as exc:
        raise contract_error(
            "E-SCHEMA-001", path, f"one of {[item.value for item in enum_type]}", value,
            remedy="Use an explicit Stage E enum value.",
        ) from exc


class PathwaySpec(FrozenSpec):
    """Shared deterministic, JSON-compatible serialization for Stage E specs."""

    def to_dict(self) -> dict[str, Any]:
        return json.loads(canonical_json(self))

    def to_json(self) -> str:
        return canonical_json(self)


@dataclass(frozen=True)
class ProvenanceRecord(PathwaySpec):
    provenance_id: str
    source: str
    version: str
    metadata: Mapping[str, Any] = FrozenMap()


@dataclass(frozen=True)
class EvidenceRecord(PathwaySpec):
    evidence_id: str
    source: str
    version: str
    evidence_level: str
    context_refs: tuple[Any, ...] = ()
    statement: str = ""
    metadata: Mapping[str, Any] = FrozenMap()


@dataclass(frozen=True)
class RequirementSpec(PathwaySpec):
    requirement_id: str
    kind: RequirementKind | str
    target_ref: str
    expected: Any = None
    evidence_refs: tuple[Any, ...] = ()
    required: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", _enum(self.kind, RequirementKind, "/kind"))
        super().__post_init__()


@dataclass(frozen=True)
class PortSpec(PathwaySpec):
    port_id: str
    role: PortRole | str
    semantics: PortSemantics | str
    variable_refs: tuple[str, ...]
    axes: tuple[str, ...]
    shape: tuple[int, ...]
    unit: str
    domain: str
    owner: str
    time_semantics: TimeSemantics | str
    space_semantics: Mapping[str, Any]
    closure: PortClosure | str

    def __post_init__(self) -> None:
        object.__setattr__(self, "role", _enum(self.role, PortRole, "/role"))
        object.__setattr__(self, "semantics", _enum(self.semantics, PortSemantics, "/semantics"))
        object.__setattr__(self, "time_semantics", _enum(self.time_semantics, TimeSemantics, "/time_semantics"))
        object.__setattr__(self, "closure", _enum(self.closure, PortClosure, "/closure"))
        super().__post_init__()


@dataclass(frozen=True)
class ModuleVariantSpec(PathwaySpec):
    variant_id: str
    model: ModelSpec
    ports: tuple[PortSpec, ...] = ()
    approximation_ref: Any = None
    provenance: tuple[ProvenanceRecord | Mapping[str, Any], ...] = ()


@dataclass(frozen=True)
class PathwayModuleSpec(PathwaySpec):
    spec_version: str
    module_id: str
    module_version: str
    kind: PathwayKind | str
    model: ModelSpec
    ports: tuple[PortSpec, ...] = ()
    requirements: tuple[RequirementSpec, ...] = ()
    variants: tuple[ModuleVariantSpec, ...] = ()
    entity_map_ref: Any = None
    evidence: tuple[EvidenceRecord | Mapping[str, Any], ...] = ()
    validation: Any = None
    provenance: tuple[ProvenanceRecord | Mapping[str, Any], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", _enum(self.kind, PathwayKind, "/kind"))
        super().__post_init__()

    @property
    def module_digest(self) -> str:
        return stable_digest(self)

    def variant(self, variant_id: str = "base") -> "PathwayModuleSpec":
        """Return the selected immutable view without mutating the library module."""

        if variant_id == "base":
            return self
        matches = [item for item in self.variants if item.variant_id == variant_id]
        if len(matches) != 1:
            raise contract_error(
                "E-REF-001", "/variant_id", "one declared module variant", variant_id,
                stage="compile", object_ref=("module", self.module_id),
            )
        selected = matches[0]
        return self.updated(model=selected.model, ports=selected.ports)


@dataclass(frozen=True)
class ContextProfile(PathwaySpec):
    context_id: str
    organism_ref: Any
    cell_type_ref: Any
    tissue_ref: Any = None
    developmental_stage_ref: Any = None
    disease_state_ref: Any = None
    culture_condition_ref: Any = None
    compartments: tuple[Any, ...] = ()
    evidence_refs: tuple[Any, ...] = ()
    provenance: tuple[ProvenanceRecord | Mapping[str, Any], ...] = ()

    @property
    def context_digest(self) -> str:
        return stable_digest(self)


@dataclass(frozen=True)
class FocusSpec(PathwaySpec):
    focus_id: str
    pathway_refs: tuple[Any, ...] = ()
    entity_refs: tuple[Any, ...] = ()
    reaction_refs: tuple[Any, ...] = ()
    compartments: tuple[str, ...] = ()
    dynamic_layers: tuple[DynamicLayer | str, ...] = ()
    time_regime: TimeRegime | str = TimeRegime.UNSPECIFIED
    space_regime: SpaceRegime | str = SpaceRegime.UNSPECIFIED
    intended_claims: tuple[str, ...] = ()
    closure_policy: str = "explicit_required"

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "dynamic_layers",
            tuple(_enum(item, DynamicLayer, "/dynamic_layers") for item in self.dynamic_layers),
        )
        object.__setattr__(self, "time_regime", _enum(self.time_regime, TimeRegime, "/time_regime"))
        object.__setattr__(self, "space_regime", _enum(self.space_regime, SpaceRegime, "/space_regime"))
        if self.closure_policy != "explicit_required":
            raise contract_error(
                "E-SCHEMA-001", "/closure_policy", "explicit_required", self.closure_policy,
                remedy="Open ports must be explicitly connected, closed, or declared optional.",
            )
        super().__post_init__()


@dataclass(frozen=True)
class ModuleSelection(PathwaySpec):
    """One instance of one immutable module version and variant.

    ``instance_id`` is empty only for the single default instance, whose
    namespace is the module ID itself.  A module instantiated more than once
    requires a distinct non-empty ``instance_id`` per instance, and every port
    reference, constraint disposition and requirement evaluation addressing that
    module must carry the same instance ID.
    """

    module_id: str
    module_version: str
    variant_id: str = "base"
    instance_id: str = ""

    @property
    def namespace(self) -> str:
        """Global ID namespace owned by this instance."""

        return self.instance_id or self.module_id

    @property
    def instance_key(self) -> tuple[str, str]:
        return (self.module_id, self.instance_id)


@dataclass(frozen=True)
class PortRef(PathwaySpec):
    module_id: str
    port_id: str
    module_version: str | None = None
    instance_id: str | None = None


@dataclass(frozen=True)
class UnitConversionSpec(PathwaySpec):
    conversion_id: str
    source_unit: str
    target_unit: str
    factor: float
    version: str
    provenance: tuple[ProvenanceRecord | Mapping[str, Any], ...] = ()


@dataclass(frozen=True)
class PortBinding(PathwaySpec):
    binding_id: str
    source: PortRef
    target: PortRef
    unit_converter: UnitConversionSpec | None = None
    entity_aliases: tuple[Any, ...] = ()
    provenance: tuple[ProvenanceRecord | Mapping[str, Any], ...] = ()


@dataclass(frozen=True)
class ClosureSpec(PathwaySpec):
    closure_id: str
    target_port_ref: PortRef
    mode: ClosureMode | str
    value_or_input_ref: Any = None
    unit: str = "1"
    approximation_ref: Any = None
    evidence_refs: tuple[Any, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "mode", _enum(self.mode, ClosureMode, "/mode"))
        super().__post_init__()


@dataclass(frozen=True)
class ConstraintDispositionRecord(PathwaySpec):
    constraint_id: str
    module_id: str
    source_id: str
    status: ConstraintDisposition | str
    hardness: Hardness | str
    replacement_id: str | None = None
    scope_map: Mapping[str, Any] = FrozenMap()
    reason: str = ""
    certificate_ref: Any = None
    replacement: ConstraintSpec | None = None
    instance_id: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "status", _enum(self.status, ConstraintDisposition, "/status"))
        object.__setattr__(self, "hardness", _enum(self.hardness, Hardness, "/hardness"))
        super().__post_init__()


@dataclass(frozen=True)
class RequirementEvaluation(PathwaySpec):
    module_id: str
    requirement_id: str
    status: RequirementStatus | str
    actual: Any = None
    blocked_claims: tuple[str, ...] = ()
    reason: str = ""
    instance_id: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "status", _enum(self.status, RequirementStatus, "/status"))
        super().__post_init__()


@dataclass(frozen=True)
class AssemblyPlan(PathwaySpec):
    """Self-contained, replayable E0 plan; it is not a compiled ModelSpec."""

    spec_version: str
    plan_id: str
    modules: tuple[PathwayModuleSpec, ...]
    selections: tuple[ModuleSelection, ...]
    context: ContextProfile
    focus: FocusSpec
    port_bindings: tuple[PortBinding, ...] = ()
    closures: tuple[ClosureSpec, ...] = ()
    approximations: tuple[ApproximationRecord, ...] = ()
    entity_aliases: tuple[Any, ...] = ()
    local_renames: Mapping[str, Any] = FrozenMap()
    constraint_dispositions: tuple[ConstraintDispositionRecord, ...] = ()
    requirement_evaluations: tuple[RequirementEvaluation, ...] = ()
    parent_plan_digest: str | None = None
    provenance: tuple[ProvenanceRecord | Mapping[str, Any], ...] = ()

    @property
    def plan_digest(self) -> str:
        return stable_digest(self)

    @property
    def digest(self) -> str:
        return self.plan_digest


@dataclass(frozen=True)
class AssemblyCheck(PathwaySpec):
    check_id: str
    status: TestStatus | str
    claim_ids: tuple[str, ...] = ()
    diagnostic_codes: tuple[str, ...] = ()
    reason: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "status", _enum(self.status, TestStatus, "/status"))
        super().__post_init__()


@dataclass(frozen=True)
class AssemblyReport(PathwaySpec):
    parent_plan_digest: str | None
    plan_digest: str
    model_digest: str | None
    added: Mapping[str, tuple[str, ...]]
    retained: Mapping[str, tuple[str, ...]]
    replaced: Mapping[str, tuple[str, ...]]
    removed: Mapping[str, tuple[str, ...]]
    port_bindings: tuple[str, ...]
    open_ports: tuple[str, ...]
    closures: Mapping[str, str]
    state_ownership: Mapping[str, str]
    unit_conversions: tuple[str, ...]
    entity_aliases: tuple[Any, ...]
    approximations: tuple[str, ...]
    invalidated_certificates: tuple[str, ...]
    affected_claims: tuple[str, ...]
    readiness: Mapping[str, bool]
    checks: tuple[AssemblyCheck, ...]
    validation: ValidationReport
    certificate_statuses: Mapping[str, TestStatus] = FrozenMap()

    @property
    def report_digest(self) -> str:
        return stable_digest(self)

    @property
    def simulate_ready(self) -> bool:
        return self.readiness.get("simulate_ready", False)

    @property
    def fit_ready(self) -> bool:
        return self.readiness.get("fit_ready", False)

    @property
    def identify_ready(self) -> bool:
        return self.readiness.get("identify_ready", False)


@dataclass(frozen=True)
class AssemblyResult(PathwaySpec):
    """Stage E1 result declaration; E0 never constructs this result."""

    model: ModelSpec
    plan: AssemblyPlan
    report: AssemblyReport


# ---------------------------------------------------------------------------
# Validation utilities


def unknown_ref(reason: str) -> FrozenMap:
    """Construct the required explicit unknown reference, never a default guess."""

    if not isinstance(reason, str) or not reason.strip():
        raise contract_error("E-CONTEXT-001", "/reason", "non-empty unknown reason", reason)
    return FrozenMap({"status": "unknown", "reason": reason})


def _pointer(*parts: Any) -> str:
    escapes = str.maketrans({"~": "~0", "/": "~1"})
    return "".join("/" + str(part).translate(escapes) for part in parts)


def _brief(value: Any, limit: int = 180) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    text = repr(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


class _Validator:
    def __init__(self) -> None:
        self.diagnostics: list[Diagnostic] = []

    def error(
        self, code: str, path: str, expected: Any, actual: Any, *, stage: str = "schema",
        object_ref: Any = None, scope: str | None = None, claim_ids: Iterable[str] = (), remedy: str = "",
    ) -> None:
        self.diagnostics.append(Diagnostic(
            code=code, severity=Severity.ERROR, stage=stage, path=path,
            object_ref=object_ref, expected=expected, actual=_brief(actual),
            blocking_scope=scope or stage, claim_ids=tuple(claim_ids), remedy=remedy,
        ))

    def warning(
        self, code: str, path: str, expected: Any, actual: Any, *, stage: str = "schema",
        object_ref: Any = None, claim_ids: Iterable[str] = (), remedy: str = "",
    ) -> None:
        self.diagnostics.append(Diagnostic(
            code=code, severity=Severity.WARNING, stage=stage, path=path,
            object_ref=object_ref, expected=expected, actual=_brief(actual),
            blocking_scope=None, claim_ids=tuple(claim_ids), remedy=remedy,
        ))

    def report(self) -> ValidationReport:
        return ValidationReport(tuple(self.diagnostics))


def _duplicates(values: Iterable[str]) -> set[str]:
    seen: set[str] = set()
    result: set[str] = set()
    for value in values:
        if value in seen:
            result.add(value)
        seen.add(value)
    return result


def _id(v: _Validator, value: Any, path: str) -> None:
    if not isinstance(value, str) or not value.strip():
        v.error("E-SCHEMA-001", path, "non-empty string ID", value)


def _unit(v: _Validator, expression: Any, path: str) -> Unit | None:
    try:
        return parse_unit(expression)
    except (UnitParseError, TypeError, ValueError) as exc:
        v.error("E-UNIT-001", path, "recognised explicit unit", expression, remedy=str(exc))
        return None


def _is_unknown(value: Any) -> bool:
    return isinstance(value, Mapping) and value.get("status") == "unknown"


def _reference_id(value: Any) -> str | None:
    if isinstance(value, str):
        return value or None
    if isinstance(value, EvidenceRecord):
        return value.evidence_id
    if isinstance(value, ProvenanceRecord):
        return value.provenance_id
    if isinstance(value, Mapping):
        for key in ("id", "ref", "evidence_id", "module_id", "reaction_id", "entity_id"):
            found = value.get(key)
            if isinstance(found, str) and found:
                return found
    return None


def _validate_reference(v: _Validator, value: Any, path: str, *, allow_unknown: bool = True) -> None:
    if _is_unknown(value):
        if not allow_unknown:
            v.error("E-CONTEXT-001", path, "known reference", value, stage="model")
        if not isinstance(value.get("reason"), str) or not value.get("reason", "").strip():
            v.error("E-CONTEXT-001", path + "/reason", "non-empty unknown reason", value.get("reason"), stage="model")
        return
    if _reference_id(value) is None:
        v.error(
            "E-REF-001", path, "reference with non-empty id/ref or unknown_ref(reason)", value,
            stage="model", remedy="Do not use None, empty strings, or guessed identities.",
        )


def _validate_context(v: _Validator, context: Any, path: str = "/context") -> None:
    if not isinstance(context, ContextProfile):
        v.error("E-SCHEMA-001", path, "ContextProfile", type(context).__name__, stage="model")
        return
    _id(v, context.context_id, path + "/context_id")
    for name in (
        "organism_ref", "cell_type_ref", "tissue_ref", "developmental_stage_ref",
        "disease_state_ref", "culture_condition_ref",
    ):
        _validate_reference(v, getattr(context, name), path + "/" + name)
    for index, compartment in enumerate(context.compartments):
        _validate_reference(v, compartment, _pointer(path, "compartments", index), allow_unknown=False)
    for index, evidence in enumerate(context.evidence_refs):
        _validate_reference(v, evidence, _pointer(path, "evidence_refs", index))


def _validate_focus(v: _Validator, focus: Any, path: str = "/focus") -> None:
    if not isinstance(focus, FocusSpec):
        v.error("E-SCHEMA-001", path, "FocusSpec", type(focus).__name__, stage="model")
        return
    _id(v, focus.focus_id, path + "/focus_id")
    if focus.closure_policy != "explicit_required":
        v.error("E-SCHEMA-001", path + "/closure_policy", "explicit_required", focus.closure_policy, stage="model")
    for name in ("pathway_refs", "entity_refs", "reaction_refs"):
        for index, ref in enumerate(getattr(focus, name)):
            _validate_reference(v, ref, _pointer(path, name, index), allow_unknown=False)
    for index, compartment in enumerate(focus.compartments):
        _id(v, compartment, _pointer(path, "compartments", index))
    for index, claim in enumerate(focus.intended_claims):
        _id(v, claim, _pointer(path, "intended_claims", index))


def _validate_evidence(v: _Validator, evidence: Any, path: str) -> None:
    if not isinstance(evidence, EvidenceRecord):
        v.error("E-SCHEMA-001", path, "EvidenceRecord", type(evidence).__name__)
        return
    for name in ("evidence_id", "source", "version", "evidence_level"):
        _id(v, getattr(evidence, name), path + "/" + name)


def _validate_ports(v: _Validator, ports: Any, model: ModelSpec, path: str) -> None:
    variables = {item.id: item for item in model.variables if isinstance(item, VariableSpec)}
    port_ids: list[str] = []
    for index, port in enumerate(ports):
        base = _pointer(path, index)
        if not isinstance(port, PortSpec):
            v.error("E-SCHEMA-001", base, "PortSpec", type(port).__name__)
            continue
        _id(v, port.port_id, base + "/port_id")
        port_ids.append(port.port_id)
        _id(v, port.owner, base + "/owner")
        _unit(v, port.unit, base + "/unit")
        if not isinstance(port.domain, str) or not port.domain:
            v.error("E-SCHEMA-001", base + "/domain", "explicit non-empty domain", port.domain)
        if len(port.axes) != len(port.shape):
            v.error("E-SCHEMA-001", base, "one named axis per shape entry", {"axes": port.axes, "shape": port.shape})
        if _duplicates(port.axes):
            v.error("E-SCHEMA-001", base + "/axes", "unique ordered axes", port.axes)
        for axis_index, size in enumerate(port.shape):
            if isinstance(size, bool) or not isinstance(size, int) or size < 0:
                v.error("E-SCHEMA-001", _pointer(path, index, "shape", axis_index), "non-negative integer", size)
        for ref in port.variable_refs:
            variable = variables.get(ref)
            if variable is None:
                v.error("E-REF-001", base + "/variable_refs", "declared local variable", ref)
                continue
            if (variable.axes, variable.shape) != (port.axes, port.shape):
                v.error("E-SCHEMA-001", base, "axes/shape exactly matching referenced variable", {
                    "port": (port.axes, port.shape), "variable": (variable.axes, variable.shape),
                })
            variable_unit = _unit(v, variable.unit, base + "/variable_refs")
            port_unit = _unit(v, port.unit, base + "/unit")
            if variable_unit is not None and port_unit is not None and variable_unit.canonical != port_unit.canonical:
                v.error("E-UNIT-001", base + "/unit", variable.unit, port.unit)
            if variable.domain != port.domain:
                v.error("E-SCHEMA-001", base + "/domain", variable.domain, port.domain)
            if port.semantics in {PortSemantics.STATE, PortSemantics.FLUX} and port.role in {
                PortRole.PROVIDER, PortRole.SHARED,
            } and variable.owner != port.owner:
                v.error("E-STATE-001", base + "/owner", variable.owner, port.owner)
    for duplicate in sorted(_duplicates(port_ids)):
        v.error("E-SCHEMA-001", path, "unique local port IDs", duplicate)


def validate_pathway_module(module: Any) -> ValidationReport:
    """Validate one reusable module, including its underlying ModelSpec."""

    v = _Validator()
    if not isinstance(module, PathwayModuleSpec):
        v.error("E-SCHEMA-001", "", "PathwayModuleSpec", type(module).__name__)
        return v.report()
    for name in ("spec_version", "module_id", "module_version"):
        _id(v, getattr(module, name), "/" + name)
    if not isinstance(module.model, ModelSpec):
        v.error("E-SCHEMA-001", "/model", "ModelSpec", type(module.model).__name__)
        return v.report()
    model_report = validate_model(module.model)
    v.diagnostics.extend(model_report.diagnostics)
    if not isinstance(module.entity_map_ref, Mapping) or not module.entity_map_ref.get("version"):
        v.error("E-MAP-001", "/entity_map_ref", "entity mapping with explicit version", module.entity_map_ref)
    if not module.evidence:
        v.error("E-SCHEMA-001", "/evidence", "at least one evidence record", module.evidence)
    evidence_ids: list[str] = []
    for index, evidence in enumerate(module.evidence):
        _validate_evidence(v, evidence, _pointer("evidence", index))
        if isinstance(evidence, EvidenceRecord):
            evidence_ids.append(evidence.evidence_id)
    for duplicate in sorted(_duplicates(evidence_ids)):
        v.error("E-SCHEMA-001", "/evidence", "unique evidence IDs", duplicate)
    if module.validation is None:
        v.error("E-SCHEMA-001", "/validation", "explicit module validation metadata", None)
    _validate_ports(v, module.ports, module.model, "/ports")
    requirement_ids: list[str] = []
    local_ports = {port.port_id for port in module.ports if isinstance(port, PortSpec)}
    for index, requirement in enumerate(module.requirements):
        base = _pointer("requirements", index)
        if not isinstance(requirement, RequirementSpec):
            v.error("E-SCHEMA-001", base, "RequirementSpec", type(requirement).__name__)
            continue
        _id(v, requirement.requirement_id, base + "/requirement_id")
        requirement_ids.append(requirement.requirement_id)
        _id(v, requirement.target_ref, base + "/target_ref")
        if requirement.kind is RequirementKind.PORT and requirement.target_ref not in local_ports:
            v.error("E-REF-001", base + "/target_ref", "declared local port", requirement.target_ref)
        if requirement.kind is RequirementKind.CONTEXT and requirement.target_ref not in {
            "organism_ref", "cell_type_ref", "tissue_ref", "developmental_stage_ref",
            "disease_state_ref", "culture_condition_ref", "compartments",
        }:
            v.error("E-REF-001", base + "/target_ref", "declared ContextProfile field", requirement.target_ref)
        for evidence_ref in requirement.evidence_refs:
            if _reference_id(evidence_ref) not in set(evidence_ids):
                v.error("E-REF-001", base + "/evidence_refs", "declared module evidence ID", evidence_ref)
    for duplicate in sorted(_duplicates(requirement_ids)):
        v.error("E-SCHEMA-001", "/requirements", "unique requirement IDs", duplicate)
    variant_ids: list[str] = []
    for index, variant in enumerate(module.variants):
        base = _pointer("variants", index)
        if not isinstance(variant, ModuleVariantSpec):
            v.error("E-SCHEMA-001", base, "ModuleVariantSpec", type(variant).__name__)
            continue
        _id(v, variant.variant_id, base + "/variant_id")
        if variant.variant_id == "base":
            v.error("E-SCHEMA-001", base + "/variant_id", "non-reserved variant ID", variant.variant_id)
        variant_ids.append(variant.variant_id)
        if not isinstance(variant.model, ModelSpec):
            v.error("E-SCHEMA-001", base + "/model", "ModelSpec", type(variant.model).__name__)
        else:
            variant_report = validate_model(variant.model)
            for diagnostic in variant_report.diagnostics:
                v.diagnostics.append(Diagnostic(
                    diagnostic.code, diagnostic.severity, diagnostic.stage,
                    base + diagnostic.path, diagnostic.object_ref, diagnostic.expected,
                    diagnostic.actual, diagnostic.blocking_scope, diagnostic.claim_ids, diagnostic.remedy,
                ))
            _validate_ports(v, variant.ports, variant.model, base + "/ports")
    for duplicate in sorted(_duplicates(variant_ids)):
        v.error("E-SCHEMA-001", "/variants", "unique variant IDs", duplicate)
    return v.report()


# ---------------------------------------------------------------------------
# Assembly resolution and requirement semantics


def _selected_view(plan: AssemblyPlan, selection: ModuleSelection) -> PathwayModuleSpec | None:
    if not isinstance(selection, ModuleSelection):
        return None
    matches = [
        module for module in plan.modules if isinstance(module, PathwayModuleSpec)
        and module.module_id == selection.module_id and module.module_version == selection.module_version
    ]
    if not matches:
        return None
    # A module instantiated several times contributes one identical immutable
    # snapshot per instance; divergent snapshots are not one resolvable library.
    digests = {module.module_digest for module in matches}
    if len(digests) != 1:
        return None
    try:
        return matches[0].variant(selection.variant_id)
    except ContractError:
        return None


def _selected_views(plan: AssemblyPlan) -> tuple[tuple[ModuleSelection, PathwayModuleSpec], ...]:
    result = []
    for selection in plan.selections:
        if not isinstance(selection, ModuleSelection):
            continue
        module = _selected_view(plan, selection)
        if module is not None:
            result.append((selection, module))
    return tuple(result)


def _instance_counts(plan: AssemblyPlan) -> dict[str, int]:
    counts: dict[str, int] = {}
    for selection in plan.selections:
        if isinstance(selection, ModuleSelection):
            counts[selection.module_id] = counts.get(selection.module_id, 0) + 1
    return counts


def _instance_selection(plan: AssemblyPlan, module_id: str, instance_id: str) -> ModuleSelection | None:
    matches = [
        selection for selection in plan.selections
        if isinstance(selection, ModuleSelection)
        and selection.module_id == module_id and selection.instance_id == instance_id
    ]
    return matches[0] if len(matches) == 1 else None


def _port_key(ref: PortRef) -> str:
    version = f"@{ref.module_version}" if ref.module_version else ""
    instance = f"#{ref.instance_id}" if ref.instance_id else ""
    return f"{ref.module_id}{version}{instance}:{ref.port_id}"


def _selection_port_key(selection: ModuleSelection, port_id: str) -> str:
    return _port_key(PortRef(
        selection.module_id, port_id, selection.module_version, selection.instance_id or None,
    ))


def _resolve_port(plan: AssemblyPlan, ref: Any) -> tuple[ModuleSelection, PathwayModuleSpec, PortSpec] | None:
    if not isinstance(ref, PortRef):
        return None
    matches = []
    for selection, module in _selected_views(plan):
        if selection.module_id != ref.module_id:
            continue
        if ref.module_version is not None and selection.module_version != ref.module_version:
            continue
        if ref.instance_id is not None and selection.instance_id != ref.instance_id:
            continue
        for port in module.ports:
            if port.port_id == ref.port_id:
                matches.append((selection, module, port))
    return matches[0] if len(matches) == 1 else None


def _ambiguous_port_ref(plan: AssemblyPlan, ref: Any) -> bool:
    """True when a port reference cannot address one instance of a module."""

    return (
        isinstance(ref, PortRef)
        and ref.instance_id is None
        and _instance_counts(plan).get(ref.module_id, 0) > 1
    )


def _context_actual(context: ContextProfile, target: str) -> Any:
    return getattr(context, target, None)


def _same_json(left: Any, right: Any) -> bool:
    try:
        return canonical_json(left) == canonical_json(right)
    except Exception:
        return False


def _evaluate_requirement(
    plan: AssemblyPlan, selection: ModuleSelection, module: PathwayModuleSpec,
    requirement: RequirementSpec,
) -> RequirementEvaluation:
    claims = plan.focus.intended_claims if requirement.required else ()
    actual = None
    status = RequirementStatus.UNKNOWN
    reason = "required evidence is unavailable"
    if requirement.kind is RequirementKind.CONTEXT:
        actual = _context_actual(plan.context, requirement.target_ref)
        if _is_unknown(actual) or actual is None:
            status = RequirementStatus.UNKNOWN
            reason = "context reference is explicitly unknown or missing"
        elif _same_json(actual, requirement.expected):
            status = RequirementStatus.SATISFIED
            reason = "context matches the declared requirement"
        else:
            status = RequirementStatus.UNSATISFIED
            reason = "context conflicts with the declared requirement"
    elif requirement.kind is RequirementKind.PORT:
        port = next((item for item in module.ports if item.port_id == requirement.target_ref), None)
        if port is None:
            status = RequirementStatus.UNSATISFIED
            reason = "required port is absent"
        else:
            key = _selection_port_key(selection, port.port_id)
            bound = any(key in {_port_key(item.source), _port_key(item.target)} for item in plan.port_bindings)
            closed = any(_port_key(item.target_port_ref) == key for item in plan.closures)
            actual = "bound" if bound else "closed" if closed else "open"
            if requirement.expected == "available":
                status = RequirementStatus.SATISFIED
            elif requirement.expected == actual:
                status = RequirementStatus.SATISFIED
            elif actual == "open":
                status = RequirementStatus.UNKNOWN
                reason = f"port is open; expected {requirement.expected}"
            else:
                status = RequirementStatus.UNSATISFIED
                reason = f"port is {actual}; expected {requirement.expected}"
    else:
        available = {_reference_id(item) for item in plan.context.evidence_refs}
        needed = {_reference_id(item) for item in requirement.evidence_refs}
        actual = tuple(sorted(item for item in needed if item is not None))
        if needed and needed <= available:
            status = RequirementStatus.SATISFIED
            reason = "all premise evidence is present in the context"
        else:
            status = RequirementStatus.UNKNOWN
            reason = "premise evidence is not established by the context"
    return RequirementEvaluation(
        module.module_id, requirement.requirement_id, status, actual, claims, reason,
        selection.instance_id,
    )


def _default_constraint_dispositions(
    views: Iterable[tuple[ModuleSelection, PathwayModuleSpec]],
) -> tuple[ConstraintDispositionRecord, ...]:
    records = []
    for selection, module in views:
        for constraint in module.model.constraints:
            if isinstance(constraint, ConstraintSpec):
                records.append(ConstraintDispositionRecord(
                    constraint_id=f"{selection.namespace}:{constraint.id}",
                    module_id=module.module_id,
                    source_id=constraint.id,
                    status=ConstraintDisposition.INHERITED,
                    hardness=constraint.hardness,
                    certificate_ref="revalidation_required",
                    instance_id=selection.instance_id,
                ))
    return tuple(records)


def plan_assembly(
    modules: Iterable[PathwayModuleSpec],
    context: ContextProfile,
    focus: FocusSpec,
    selections: Iterable[ModuleSelection],
    port_bindings: Iterable[PortBinding] = (),
    closures: Iterable[ClosureSpec] = (),
    approximations: Iterable[ApproximationRecord] = (),
    *,
    entity_aliases: Iterable[Any] = (),
    local_renames: Mapping[str, Any] | None = None,
    constraint_dispositions: Iterable[ConstraintDispositionRecord] | None = None,
    parent_plan_digest: str | None = None,
    plan_id: str = "assembly",
) -> AssemblyPlan:
    """Resolve versions and return a validated immutable E0 plan.

    Invalid declarations raise ContractError with all diagnostics.  Unknown
    requirements remain explicit evaluations and warnings rather than becoming
    satisfied context facts.
    """

    module_tuple = tuple(modules)
    selection_tuple = tuple(selections)
    plan_modules = []
    for selection in selection_tuple:
        matches = [
            item for item in module_tuple if isinstance(item, PathwayModuleSpec)
            and item.module_id == selection.module_id and item.module_version == selection.module_version
        ]
        if matches:
            plan_modules.append(matches[0])
    preliminary = AssemblyPlan(
        spec_version="1.0", plan_id=plan_id, modules=tuple(plan_modules), selections=selection_tuple,
        context=context, focus=focus, port_bindings=tuple(port_bindings), closures=tuple(closures),
        approximations=tuple(approximations), entity_aliases=tuple(entity_aliases),
        local_renames=local_renames or {}, constraint_dispositions=(),
    )
    dispositions = tuple(constraint_dispositions) if constraint_dispositions is not None else _default_constraint_dispositions(
        _selected_views(preliminary)
    )
    evaluations = tuple(
        _evaluate_requirement(preliminary, selection, module, requirement)
        for selection, module in _selected_views(preliminary) for requirement in module.requirements
    )
    plan = preliminary.updated(
        constraint_dispositions=dispositions, requirement_evaluations=evaluations,
        parent_plan_digest=parent_plan_digest,
    )
    validate_assembly(plan).raise_on_error()
    return plan


# ---------------------------------------------------------------------------
# Assembly validation


def _measure_kind(port: PortSpec, unit: Unit | None) -> str:
    domain = port.domain.strip().lower().replace("-", "_").replace(" ", "_")
    if "probability_density" in domain:
        return "probability_density"
    if "number_density" in domain:
        return "number_density"
    if "integer" in domain or "count" in domain:
        return "discrete_count"
    if "concentration" in domain or (
        unit is not None and dict(unit.dimensions).get("length", 0) == -3
        and dict(unit.dimensions).get("amount", 0) == 1
    ):
        return "concentration"
    if "probability" in domain or "unit_interval" in domain:
        return "probability"
    return "continuous"


def _validate_conversion(
    v: _Validator, binding: PortBinding, source: PortSpec, target: PortSpec, path: str,
) -> None:
    source_unit = _unit(v, source.unit, path + "/source/unit")
    target_unit = _unit(v, target.unit, path + "/target/unit")
    converter = binding.unit_converter
    if source_unit is None or target_unit is None:
        return
    if source_unit.canonical != target_unit.canonical and converter is None:
        v.error(
            "E-UNIT-002", path + "/unit_converter", "identical canonical units or explicit converter",
            {"source": source.unit, "target": target.unit}, stage="compile",
        )
        return
    if converter is None:
        return
    if not isinstance(converter, UnitConversionSpec):
        v.error("E-SCHEMA-001", path + "/unit_converter", "UnitConversionSpec", type(converter).__name__, stage="compile")
        return
    declared_source = _unit(v, converter.source_unit, path + "/unit_converter/source_unit")
    declared_target = _unit(v, converter.target_unit, path + "/unit_converter/target_unit")
    if declared_source is not None and declared_source.canonical != source_unit.canonical:
        v.error("E-UNIT-002", path + "/unit_converter/source_unit", source.unit, converter.source_unit, stage="compile")
    if declared_target is not None and declared_target.canonical != target_unit.canonical:
        v.error("E-UNIT-002", path + "/unit_converter/target_unit", target.unit, converter.target_unit, stage="compile")
    dimensions_match = source_unit.dimensions == target_unit.dimensions
    if not dimensions_match:
        v.error(
            "E-UNIT-002", path + "/unit_converter", "dimension-preserving conversion only",
            {"source": source.unit, "target": target.unit}, stage="compile",
            remedy="A numerical converter cannot turn counts into concentrations or probability densities.",
        )
    if isinstance(converter.factor, bool) or not isinstance(converter.factor, numbers.Real) or not math.isfinite(converter.factor) or converter.factor <= 0:
        v.error("E-NUM-001", path + "/unit_converter/factor", "finite positive factor", converter.factor, stage="compile")
    elif dimensions_match:
        expected = source_unit.conversion_factor_to(target_unit)
        if not math.isclose(float(converter.factor), expected, rel_tol=1e-12, abs_tol=0.0):
            v.error("E-UNIT-002", path + "/unit_converter/factor", expected, converter.factor, stage="compile")


def _validate_binding(v: _Validator, plan: AssemblyPlan, binding: Any, index: int) -> None:
    base = _pointer("port_bindings", index)
    if not isinstance(binding, PortBinding):
        v.error("E-SCHEMA-001", base, "PortBinding", type(binding).__name__, stage="compile")
        return
    _id(v, binding.binding_id, base + "/binding_id")
    for name, endpoint in (("source", binding.source), ("target", binding.target)):
        if isinstance(endpoint, PortRef) and endpoint.module_version is None:
            v.error(
                "E-REF-001", base + "/" + name + "/module_version", "explicit selected module version",
                None, stage="compile", remedy="Version-free port references are not canonical assembly identities.",
            )
        if _ambiguous_port_ref(plan, endpoint):
            v.error(
                "E-REF-001", base + "/" + name + "/instance_id",
                "explicit instance_id when a module is instantiated more than once", endpoint,
                stage="compile",
                remedy="A versioned module ID alone cannot address one of several instances.",
            )
            return
    source_resolved = _resolve_port(plan, binding.source)
    target_resolved = _resolve_port(plan, binding.target)
    if source_resolved is None:
        v.error("E-REF-001", base + "/source", "selected provider/shared port", binding.source, stage="compile")
    if target_resolved is None:
        v.error("E-REF-001", base + "/target", "selected acceptor/shared port", binding.target, stage="compile")
    if source_resolved is None or target_resolved is None:
        return
    _, _, source = source_resolved
    _, target_module, target = target_resolved
    if source.role not in {PortRole.PROVIDER, PortRole.SHARED}:
        v.error("E-SCHEMA-001", base + "/source", "provider or shared role", source.role, stage="compile")
    if target.role not in {PortRole.ACCEPTOR, PortRole.SHARED}:
        v.error("E-SCHEMA-001", base + "/target", "acceptor or shared role", target.role, stage="compile")
    if source.semantics != target.semantics:
        v.error("E-SCHEMA-001", base, "matching port semantics", (source.semantics, target.semantics), stage="compile")
    if source.axes != target.axes or source.shape != target.shape:
        v.error("E-SCHEMA-001", base, "identical ordered axes and shape", {
            "source": (source.axes, source.shape), "target": (target.axes, target.shape),
        }, stage="compile")
    if source.domain != target.domain:
        v.error("E-SCHEMA-001", base, "identical support/domain declaration", (source.domain, target.domain), stage="compile")
    source_unit = _unit(v, source.unit, base + "/source/unit")
    target_unit = _unit(v, target.unit, base + "/target/unit")
    if _measure_kind(source, source_unit) != _measure_kind(target, target_unit):
        v.error("E-UNIT-002", base, "identical measure/state kind", {
            "source": _measure_kind(source, source_unit), "target": _measure_kind(target, target_unit),
        }, stage="compile")
    if source.time_semantics is not target.time_semantics:
        v.error("E-TIME-002", base, "identical physical/scaled/none time semantics", {
            "source": source.time_semantics, "target": target.time_semantics,
        }, stage="compile")
    if not _same_json(source.space_semantics, target.space_semantics):
        v.error("E-SPACE-002", base, "identical space semantics or an explicit future transform", {
            "source": source.space_semantics, "target": target.space_semantics,
        }, stage="compile")
    _validate_conversion(v, binding, source, target, base)
    if source.semantics is PortSemantics.STATE and target.role is PortRole.ACCEPTOR:
        target_variables = {item.id: item for item in target_module.model.variables}
        for ref in target.variable_refs:
            variable = target_variables.get(ref)
            if variable is not None and variable.role.lower() in {"state", "dynamic"}:
                v.error(
                    "E-STATE-001", base + "/target", "external/algebraic acceptor, not a second dynamic owner",
                    {"variable": ref, "owner": variable.owner}, stage="compile",
                    remedy="Read the provider state through a port; do not copy its dynamic state.",
                )


def _approximation_ids(plan: AssemblyPlan) -> set[str]:
    return {item.id for item in plan.approximations if isinstance(item, ApproximationRecord)}


def _validate_closure(v: _Validator, plan: AssemblyPlan, closure: Any, index: int) -> None:
    base = _pointer("closures", index)
    if not isinstance(closure, ClosureSpec):
        v.error("E-SCHEMA-001", base, "ClosureSpec", type(closure).__name__, stage="compile")
        return
    _id(v, closure.closure_id, base + "/closure_id")
    if isinstance(closure.target_port_ref, PortRef) and closure.target_port_ref.module_version is None:
        v.error(
            "E-REF-001", base + "/target_port_ref/module_version", "explicit selected module version",
            None, stage="compile",
        )
    if _ambiguous_port_ref(plan, closure.target_port_ref):
        v.error(
            "E-REF-001", base + "/target_port_ref/instance_id",
            "explicit instance_id when a module is instantiated more than once", closure.target_port_ref,
            stage="compile",
            remedy="A versioned module ID alone cannot address one of several instances.",
        )
        return
    resolved = _resolve_port(plan, closure.target_port_ref)
    if resolved is None:
        v.error("E-REF-001", base + "/target_port_ref", "selected open port", closure.target_port_ref, stage="compile")
        return
    _, _, port = resolved
    if port.closure is PortClosure.FORBIDDEN:
        v.error("E-SCHEMA-001", base, "port forbids boundary closure", port.closure, stage="compile")
    if port.role is PortRole.PROVIDER:
        v.error("E-SCHEMA-001", base + "/target_port_ref", "acceptor/shared port, not provider", port.role, stage="compile")
    closure_unit = _unit(v, closure.unit, base + "/unit")
    port_unit = _unit(v, port.unit, base + "/target_port_ref/unit")
    if closure_unit is not None and port_unit is not None and closure_unit.canonical != port_unit.canonical:
        v.error("E-UNIT-002", base + "/unit", port.unit, closure.unit, stage="compile")
    if closure.mode is not ClosureMode.ZERO_FLUX and closure.value_or_input_ref is None:
        v.error("E-REF-001", base + "/value_or_input_ref", "explicit value, input, exchange, or algebraic reference", None, stage="compile")
    if closure.mode in {ClosureMode.FROZEN_STATE, ClosureMode.ALGEBRAIC} and closure.approximation_ref is None:
        v.error("E-APPROX-001", base + "/approximation_ref", "registered approximation for structural reduction", None, stage="compile")
    if closure.mode is ClosureMode.FIXED_PARAMETER and port.semantics is PortSemantics.STATE and closure.approximation_ref is None:
        v.error("E-APPROX-001", base + "/approximation_ref", "approximation for replacing dynamic state by fixed parameter", None, stage="compile")
    if closure.mode is ClosureMode.STEADY_STATE and plan.focus.time_regime is not TimeRegime.STEADY_STATE:
        v.error("E-TIME-002", base + "/mode", "FocusSpec.time_regime=steady_state", plan.focus.time_regime, stage="compile")
    if closure.mode is ClosureMode.ZERO_FLUX and not closure.evidence_refs:
        v.error("E-REF-001", base + "/evidence_refs", "physical evidence for zero flux", closure.evidence_refs, stage="compile")
    if closure.approximation_ref is not None:
        ref_id = closure.approximation_ref.id if isinstance(closure.approximation_ref, ApproximationRecord) else closure.approximation_ref
        if ref_id not in _approximation_ids(plan):
            v.error("E-APPROX-001", base + "/approximation_ref", "approximation registered in this plan", ref_id, stage="compile")


def _validate_constraints(v: _Validator, plan: AssemblyPlan) -> None:
    expected: dict[tuple[str, str, str], ConstraintSpec] = {}
    for selection, module in _selected_views(plan):
        for constraint in module.model.constraints:
            if isinstance(constraint, ConstraintSpec):
                expected[(module.module_id, selection.instance_id, constraint.id)] = constraint
    seen: set[tuple[str, str, str]] = set()
    global_ids: list[str] = []
    for index, record in enumerate(plan.constraint_dispositions):
        base = _pointer("constraint_dispositions", index)
        if not isinstance(record, ConstraintDispositionRecord):
            v.error("E-SCHEMA-001", base, "ConstraintDispositionRecord", type(record).__name__, stage="compile")
            continue
        key = (record.module_id, record.instance_id, record.source_id)
        source = expected.get(key)
        if source is None:
            v.error("E-REF-001", base, "selected module constraint", key, stage="compile")
            continue
        if key in seen:
            v.error("E-REF-001", base, "one disposition per source constraint", key, stage="compile")
        seen.add(key)
        global_ids.append(record.constraint_id)
        _id(v, record.constraint_id, base + "/constraint_id")
        if record.hardness is not source.hardness:
            v.error(
                "E-SCHEMA-001", base + "/hardness", source.hardness, record.hardness, stage="compile",
                remedy="Constraint structure state must not silently change HARD/SOFT/TEST hardness.",
            )
        if record.status is ConstraintDisposition.RESCOPED and not record.scope_map:
            v.error("E-MAP-001", base + "/scope_map", "explicit alias/axis mapping for RESCOPED", record.scope_map, stage="compile")
        if record.status is ConstraintDisposition.REPLACED:
            if not record.replacement_id or record.replacement_id == record.source_id:
                v.error("E-REF-001", base + "/replacement_id", "new versioned replacement constraint ID", record.replacement_id, stage="compile")
            replacement = record.replacement
            if not isinstance(replacement, ConstraintSpec):
                v.error(
                    "E-REF-001", base + "/replacement", "complete replacement ConstraintSpec", replacement,
                    stage="compile", remedy="A replacement ID alone carries no mathematical semantics or evidence.",
                )
            else:
                if replacement.id != record.replacement_id:
                    v.error("E-REF-001", base + "/replacement/id", record.replacement_id, replacement.id, stage="compile")
                if replacement.hardness is not source.hardness:
                    v.error("E-SCHEMA-001", base + "/replacement/hardness", source.hardness, replacement.hardness, stage="compile")
                if not isinstance(replacement.provenance, Mapping) or not replacement.provenance.get("version") or not (
                    replacement.provenance.get("evidence") or replacement.provenance.get("source")
                ):
                    v.error(
                        "E-REF-001", base + "/replacement/provenance", "explicit version and evidence/source",
                        replacement.provenance, stage="compile",
                    )
        if record.status is ConstraintDisposition.EXCLUDED and (
            not isinstance(record.reason, str) or not record.reason.strip()
        ):
            v.error("E-SCHEMA-001", base + "/reason", "explicit exclusion reason", record.reason, stage="compile")
    for duplicate in sorted(_duplicates(global_ids)):
        v.error("E-SCHEMA-001", "/constraint_dispositions", "unique global constraint IDs", duplicate, stage="compile")
    for key in sorted(set(expected) - seen):
        v.error("E-REF-001", "/constraint_dispositions", "disposition for every selected constraint", key, stage="compile")


def _validate_focus_references(v: _Validator, plan: AssemblyPlan) -> None:
    pathways: set[str] = set()
    entities: set[str] = set()
    reactions: set[str] = set()
    for selection, module in _selected_views(plan):
        pathways.update((module.module_id, f"{module.module_id}@{selection.module_version}", module.kind.value))
        if isinstance(module.entity_map_ref, Mapping):
            for pathway_ref in module.entity_map_ref.get("pathway_refs", ()):
                ref_id = _reference_id(pathway_ref)
                if ref_id is not None:
                    pathways.add(ref_id)
        for entity in module.model.entities:
            entities.update((entity.id, f"{selection.namespace}:{entity.id}"))
        for channel in module.model.channels:
            if hasattr(channel, "reactants"):
                reactions.update((channel.id, f"{selection.namespace}:{channel.id}"))
    for field_name, available in (
        ("pathway_refs", pathways), ("entity_refs", entities), ("reaction_refs", reactions),
    ):
        for index, ref in enumerate(getattr(plan.focus, field_name)):
            ref_id = _reference_id(ref)
            if ref_id not in available:
                v.error("E-REF-001", _pointer("focus", field_name, index), "pathway/entity/reaction retained by selected modules", ref_id, stage="compile")
    if plan.focus.pathway_refs:
        requested = {_reference_id(item) for item in plan.focus.pathway_refs}
        for selection, module in _selected_views(plan):
            module_refs = {module.module_id, f"{module.module_id}@{selection.module_version}", module.kind.value}
            if isinstance(module.entity_map_ref, Mapping):
                module_refs.update(
                    ref_id for ref_id in (_reference_id(item) for item in module.entity_map_ref.get("pathway_refs", ()))
                    if ref_id is not None
                )
            if module_refs.isdisjoint(requested):
                v.error(
                    "E-REF-001", "/selections", "only modules inside FocusSpec.pathway_refs",
                    module.module_id, stage="compile",
                )


def validate_assembly(plan: Any) -> ValidationReport:
    """Validate an E0 plan without compiling or simulating it."""

    v = _Validator()
    if not isinstance(plan, AssemblyPlan):
        v.error("E-SCHEMA-001", "", "AssemblyPlan", type(plan).__name__, stage="compile")
        return v.report()
    _id(v, plan.spec_version, "/spec_version")
    _id(v, plan.plan_id, "/plan_id")
    _validate_context(v, plan.context)
    _validate_focus(v, plan.focus)
    if not isinstance(plan.context, ContextProfile) or not isinstance(plan.focus, FocusSpec):
        return v.report()
    if not isinstance(plan.modules, tuple) or not isinstance(plan.selections, tuple):
        v.error("E-SCHEMA-001", "", "tuple-valued module and selection collections", {
            "modules": type(plan.modules).__name__, "selections": type(plan.selections).__name__,
        }, stage="compile")
        return v.report()
    seen_module_digests: dict[str, int] = {}
    for index, module in enumerate(plan.modules):
        digest = module.module_digest if isinstance(module, PathwayModuleSpec) else None
        if digest is not None and digest in seen_module_digests:
            # Repeated instances share one immutable snapshot; validate it once.
            continue
        if digest is not None:
            seen_module_digests[digest] = index
        report = validate_pathway_module(module)
        for diagnostic in report.diagnostics:
            v.diagnostics.append(Diagnostic(
                diagnostic.code, diagnostic.severity, diagnostic.stage,
                _pointer("modules", index) + diagnostic.path, diagnostic.object_ref,
                diagnostic.expected, diagnostic.actual, diagnostic.blocking_scope,
                diagnostic.claim_ids, diagnostic.remedy,
            ))
    selection_keys = [
        f"{item.module_id}#{item.instance_id}" if item.instance_id else item.module_id
        for item in plan.selections if isinstance(item, ModuleSelection)
    ]
    for duplicate in sorted(_duplicates(selection_keys)):
        v.error(
            "E-REF-001", "/selections", "each (module_id, instance_id) selected at most once",
            duplicate, stage="compile",
            remedy="A second instance of one module requires a distinct explicit instance_id.",
        )
    namespaces = [
        item.namespace for item in plan.selections if isinstance(item, ModuleSelection)
    ]
    for duplicate in sorted(_duplicates(namespaces)):
        v.error(
            "E-REF-001", "/selections", "unique global ID namespace per instance", duplicate,
            stage="compile",
            remedy="An instance_id must not collide with another instance namespace or module ID.",
        )
    for index, selection in enumerate(plan.selections):
        base = _pointer("selections", index)
        if not isinstance(selection, ModuleSelection):
            v.error("E-SCHEMA-001", base, "ModuleSelection", type(selection).__name__, stage="compile")
            continue
        if not isinstance(selection.instance_id, str):
            v.error("E-SCHEMA-001", base + "/instance_id", "string instance ID", selection.instance_id, stage="compile")
        if _selected_view(plan, selection) is None:
            v.error("E-REF-001", base, "resolvable module version and variant", selection, stage="compile")
    used_modules = {
        (item.module_id, item.module_version) for item in plan.selections if isinstance(item, ModuleSelection)
    }
    for index, module in enumerate(plan.modules):
        if isinstance(module, PathwayModuleSpec) and (module.module_id, module.module_version) not in used_modules:
            v.error(
                "E-REF-001", _pointer("modules", index), "module snapshot selected by the plan",
                (module.module_id, module.module_version), stage="compile",
            )
    _validate_focus_references(v, plan)

    binding_ids: list[str] = []
    bound_targets: dict[str, int] = {}
    for index, binding in enumerate(plan.port_bindings):
        if isinstance(binding, PortBinding):
            binding_ids.append(binding.binding_id)
            target_key = _port_key(binding.target)
            if target_key in bound_targets:
                v.error("E-REF-001", _pointer("port_bindings", index, "target"), "at most one incoming binding", target_key, stage="compile")
            bound_targets[target_key] = index
        _validate_binding(v, plan, binding, index)
    for duplicate in sorted(_duplicates(binding_ids)):
        v.error("E-SCHEMA-001", "/port_bindings", "unique binding IDs", duplicate, stage="compile")

    closure_ids: list[str] = []
    closed_targets: dict[str, int] = {}
    for index, closure in enumerate(plan.closures):
        if isinstance(closure, ClosureSpec):
            closure_ids.append(closure.closure_id)
            target_key = _port_key(closure.target_port_ref)
            if target_key in closed_targets:
                v.error("E-REF-001", _pointer("closures", index, "target_port_ref"), "one closure per port", target_key, stage="compile")
            if target_key in bound_targets:
                v.error("E-REF-001", _pointer("closures", index, "target_port_ref"), "either binding or closure, not both", target_key, stage="compile")
            closed_targets[target_key] = index
        _validate_closure(v, plan, closure, index)
    for duplicate in sorted(_duplicates(closure_ids)):
        v.error("E-SCHEMA-001", "/closures", "unique closure IDs", duplicate, stage="compile")

    for selection, module in _selected_views(plan):
        for port in module.ports:
            key = _selection_port_key(selection, port.port_id)
            needs_input = port.role in {PortRole.ACCEPTOR, PortRole.SHARED}
            if needs_input and port.closure is PortClosure.REQUIRED and key not in bound_targets and key not in closed_targets:
                v.error(
                    "E-REF-001", "/closures", f"binding or closure for required port {key}", key, stage="compile",
                    remedy="Decoupling must close every exposed required acceptor/shared port.",
                )
            if port.closure is PortClosure.FORBIDDEN and key in bound_targets:
                v.error("E-SCHEMA-001", "/port_bindings", "port forbids binding", key, stage="compile")

    approximation_ids = [item.id for item in plan.approximations if isinstance(item, ApproximationRecord)]
    if len(approximation_ids) != len(plan.approximations):
        v.error("E-APPROX-001", "/approximations", "only ApproximationRecord entries", plan.approximations, stage="compile")
    for duplicate in sorted(_duplicates(approximation_ids)):
        v.error("E-APPROX-001", "/approximations", "unique approximation IDs", duplicate, stage="compile")
    for selection, module in _selected_views(plan):
        if selection.variant_id == "base":
            continue
        declaration = next(
            (item for item in module.variants if item.variant_id == selection.variant_id), None,
        )
        if declaration is None or declaration.approximation_ref is None:
            continue
        ref = declaration.approximation_ref.id if isinstance(declaration.approximation_ref, ApproximationRecord) else declaration.approximation_ref
        if ref not in set(approximation_ids):
            v.error("E-APPROX-001", "/approximations", "selected variant approximation registered in plan", ref, stage="compile")

    expected_evaluations = {
        (module.module_id, selection.instance_id, requirement.requirement_id)
        for selection, module in _selected_views(plan) for requirement in module.requirements
    }
    actual_evaluations = {
        (item.module_id, item.instance_id, item.requirement_id) for item in plan.requirement_evaluations
    }
    if expected_evaluations != actual_evaluations:
        v.error("E-CONTEXT-001", "/requirement_evaluations", "one evaluation per selected instance requirement", {
            "missing": sorted(expected_evaluations - actual_evaluations),
            "unknown": sorted(actual_evaluations - expected_evaluations),
        }, stage="model")
    requirements = {
        (module.module_id, selection.instance_id, requirement.requirement_id): (selection, module, requirement)
        for selection, module in _selected_views(plan) for requirement in module.requirements
    }
    for index, evaluation in enumerate(plan.requirement_evaluations):
        base = _pointer("requirement_evaluations", index)
        entry = requirements.get((evaluation.module_id, evaluation.instance_id, evaluation.requirement_id))
        if entry is None:
            continue
        selection, module, requirement = entry
        expected = _evaluate_requirement(plan, selection, module, requirement)
        if evaluation.status is not expected.status or not _same_json(evaluation.actual, expected.actual):
            v.error("E-CONTEXT-001", base, "deterministically recomputed requirement evaluation", expected, actual=evaluation, stage="model")
        if requirement.required and evaluation.status is RequirementStatus.UNSATISFIED:
            v.error("E-CONTEXT-001", base, "satisfied required requirement", evaluation, stage="model", claim_ids=plan.focus.intended_claims)
        elif requirement.required and evaluation.status is RequirementStatus.UNKNOWN:
            v.warning(
                "W-CONTEXT-001", base, "evidence before simulation or dependent scientific claims", evaluation,
                stage="model", claim_ids=plan.focus.intended_claims,
                remedy="UNKNOWN remains unknown; it is not satisfied context evidence.",
            )
    _validate_constraints(v, plan)
    return v.report()


# ---------------------------------------------------------------------------
# E0 reporting and explicit Stage E1 boundaries


def _qualified_open_ports(plan: AssemblyPlan) -> tuple[str, ...]:
    bound = {_port_key(binding.target) for binding in plan.port_bindings}
    closed = {_port_key(closure.target_port_ref) for closure in plan.closures}
    result = []
    for selection, module in _selected_views(plan):
        for port in module.ports:
            if port.role is PortRole.PROVIDER:
                continue
            key = _selection_port_key(selection, port.port_id)
            if key not in bound | closed:
                result.append(key)
    return tuple(result)


def build_assembly_report(
    plan: AssemblyPlan,
    parent_plan: AssemblyPlan | None = None,
    *,
    model_digest: str | None = None,
    certificate_statuses: Mapping[str, TestStatus | str] | None = None,
) -> AssemblyReport:
    """Summarize plan/model lineage without implying ProblemSpec readiness."""

    validation = validate_assembly(plan)

    def declarations(value: AssemblyPlan) -> dict[str, tuple[str, ...]]:
        return {
            "entities": tuple(f"{selection.namespace}:{item.id}" for selection, module in _selected_views(value) for item in module.model.entities),
            "variables": tuple(f"{selection.namespace}:{item.id}" for selection, module in _selected_views(value) for item in module.model.variables),
            "channels": tuple(f"{selection.namespace}:{item.id}" for selection, module in _selected_views(value) for item in module.model.channels),
            "constraints": tuple(
                item.constraint_id for item in value.constraint_dispositions
                if item.status is not ConstraintDisposition.EXCLUDED
            ),
        }

    current = declarations(plan)
    if parent_plan is None:
        added = {key: () for key in current}
        retained = current
        removed = {key: () for key in current}
    else:
        parent = declarations(parent_plan)
        added = {key: tuple(item for item in current[key] if item not in set(parent[key])) for key in current}
        retained = {key: tuple(item for item in current[key] if item in set(parent[key])) for key in current}
        removed = {key: tuple(item for item in parent[key] if item not in set(current[key])) for key in current}
    ownership = {
        f"{selection.namespace}:{variable.id}": f"{selection.namespace}:{variable.owner}"
        for selection, module in _selected_views(plan) for variable in module.model.variables
        if variable.id in module.model.state_order
    }
    unknown = [item for item in plan.requirement_evaluations if item.status is RequirementStatus.UNKNOWN]
    affected_claims = tuple(dict.fromkeys(claim for item in unknown for claim in item.blocked_claims))
    hard_constraints = tuple(
        item.constraint_id for item in plan.constraint_dispositions
        if item.hardness is Hardness.HARD and item.status is not ConstraintDisposition.EXCLUDED
    )
    statuses = {item: TestStatus.NOT_TESTABLE for item in hard_constraints}
    statuses.update({key: TestStatus(value) for key, value in (certificate_statuses or {}).items()})
    invalidated = tuple(item for item in hard_constraints if statuses.get(item) is not TestStatus.PASS)
    readiness = {
        "plan_ready": validation.ok and not unknown,
        "model_ready": model_digest is not None and validation.ok and not unknown,
        # Assembly emits a ModelSpec, not a bound ProblemSpec or fitted posterior.
        "simulate_ready": False,
        "fit_ready": False,
        "identify_ready": False,
    }
    conservation_ids = set()
    for selection, module in _selected_views(plan):
        for record in plan.constraint_dispositions:
            if record.module_id != module.module_id or record.status is ConstraintDisposition.EXCLUDED:
                continue
            if record.instance_id != selection.instance_id:
                continue
            source = record.replacement if record.status is ConstraintDisposition.REPLACED else next(
                (item for item in module.model.constraints if item.id == record.source_id), None
            )
            if isinstance(source, ConstraintSpec) and source.kind == "linear_conservation":
                conservation_ids.add(record.constraint_id)
    conservation_statuses = [statuses.get(item, TestStatus.NOT_TESTABLE) for item in sorted(conservation_ids)]
    if any(item is TestStatus.FAIL for item in conservation_statuses):
        conservation_status = TestStatus.FAIL
    elif any(item is TestStatus.NOT_TESTABLE for item in conservation_statuses):
        conservation_status = TestStatus.NOT_TESTABLE
    else:
        conservation_status = TestStatus.PASS
    errors = validation.errors
    checks = (
        AssemblyCheck("PE-MODULE-SCHEMA", TestStatus.FAIL if any(item.path.startswith("/modules") for item in errors) else TestStatus.PASS),
        AssemblyCheck("PE-PORT-TYPES", TestStatus.FAIL if any(item.path.startswith("/port_bindings") for item in errors) else TestStatus.PASS),
        AssemblyCheck("PE-SINGLE-OWNER", TestStatus.FAIL if any(item.code == "E-STATE-001" for item in errors) else TestStatus.PASS),
        AssemblyCheck(
            "PE-UNKNOWN-CONTEXT", TestStatus.NOT_TESTABLE if unknown else TestStatus.PASS,
            affected_claims, reason="unknown requirements block dependent claims" if unknown else "no unknown requirements",
        ),
        AssemblyCheck("PE-DECOUPLE-CLOSURE", TestStatus.FAIL if any(item.path.startswith("/closures") for item in errors) else TestStatus.PASS),
        AssemblyCheck("PE-CONSTRAINT-RESCOPE", TestStatus.FAIL if any(item.path.startswith("/constraint_dispositions") for item in errors) else TestStatus.PASS),
        AssemblyCheck(
            "PE-CONSERVATION-REVALIDATION", conservation_status,
            reason="recomputed on assembled channels and boundaries" if model_digest is not None else "E1 revalidation has not run",
        ),
        AssemblyCheck("PE-DETERMINISTIC-REPLAY", TestStatus.PASS if plan.plan_digest == stable_digest(plan) else TestStatus.FAIL),
    )
    return AssemblyReport(
        parent_plan_digest=plan.parent_plan_digest or (parent_plan.plan_digest if parent_plan else None),
        plan_digest=plan.plan_digest,
        model_digest=model_digest,
        added=added,
        retained=retained,
        replaced={"entities": (), "variables": (), "channels": (), "constraints": tuple(
            item.constraint_id for item in plan.constraint_dispositions if item.status is ConstraintDisposition.REPLACED
        )},
        removed={
            key: removed[key] + tuple(
                item.constraint_id for item in plan.constraint_dispositions
                if key == "constraints" and item.status is ConstraintDisposition.EXCLUDED
                and item.constraint_id not in removed[key]
            ) for key in removed
        },
        port_bindings=tuple(item.binding_id for item in plan.port_bindings),
        open_ports=_qualified_open_ports(plan),
        closures={_port_key(item.target_port_ref): item.mode.value for item in plan.closures},
        state_ownership=ownership,
        unit_conversions=tuple(item.unit_converter.conversion_id for item in plan.port_bindings if item.unit_converter is not None),
        entity_aliases=plan.entity_aliases,
        approximations=tuple(item.id for item in plan.approximations),
        invalidated_certificates=invalidated,
        affected_claims=affected_claims,
        readiness=readiness,
        checks=checks,
        validation=validation,
        certificate_statuses=statuses,
    )


def assemble_pathways(plan: AssemblyPlan, parent_plan: AssemblyPlan | None = None) -> AssemblyResult:
    """Lazy E1 entry point; the E0 declaration module remains import-light."""

    from .pathway_assembly import assemble_pathways as _assemble
    return _assemble(plan, parent_plan=parent_plan)


def derive_assembly(
    parent_plan: AssemblyPlan,
    selection_delta: Any = None,
    port_delta: Iterable[Any] = (),
    closure_delta: Iterable[Any] = (),
    approximation_delta: Iterable[Any] = (),
) -> AssemblyPlan:
    """Lazy E1 functional derivation entry point."""

    from .pathway_assembly import derive_assembly as _derive
    return _derive(
        parent_plan, selection_delta, port_delta, closure_delta, approximation_delta,
    )


__all__ = [
    "AssemblyCheck", "AssemblyPlan", "AssemblyReport", "AssemblyResult", "ClosureMode",
    "ClosureSpec", "ConstraintDisposition", "ConstraintDispositionRecord", "ContextProfile",
    "DynamicLayer", "EvidenceRecord", "FocusSpec", "ModuleSelection", "ModuleVariantSpec",
    "PathwayKind", "PathwayModuleSpec", "PortBinding", "PortClosure", "PortRef", "PortRole",
    "PortSemantics", "PortSpec", "ProvenanceRecord", "RequirementEvaluation", "RequirementKind",
    "RequirementSpec", "RequirementStatus", "SpaceRegime", "TimeRegime", "TimeSemantics",
    "UnitConversionSpec", "assemble_pathways", "build_assembly_report", "derive_assembly",
    "plan_assembly", "unknown_ref", "validate_assembly", "validate_pathway_module",
]
