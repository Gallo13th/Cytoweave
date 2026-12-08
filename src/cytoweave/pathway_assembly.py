"""Stage E1 deterministic pathway assembly and functional derivation.

Only the continuous, well-mixed reaction slice is implemented here.  Explicit
state-provider bindings and external-input/fixed-value closures are rewritten
into the same RateDAG/ReactionSpec core used by the rest of Cytoweave.  No
entity identity, reaction deduplication, or boundary condition is inferred from
names.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from functools import partial
import math
from typing import Any

import numpy as np

from ._numeric import float_or_none, representable_float
from .errors import TestStatus, contract_fail
from .pathway import (
    AssemblyPlan,
    AssemblyResult,
    ClosureMode,
    ClosureSpec,
    ConstraintDisposition,
    ConstraintDispositionRecord,
    DynamicLayer,
    ModuleSelection,
    PathwayModuleSpec,
    PortBinding,
    PortRef,
    PortSemantics,
    RequirementStatus,
    SpaceRegime,
    TimeRegime,
    build_assembly_report,
    plan_assembly,
    validate_assembly,
)
from .rates import RateDAG, RateNode
from .reaction import state_change_matrix
from .specs import (
    ConstraintSpec,
    EntitySpec,
    ModelBlock,
    ModelSpec,
    ParameterSpec,
    ReactionSpec,
    VariableSpec,
    validate_model,
)


_fail = partial(contract_fail, stage="compile")


def _q(module_id: str, local_id: str) -> str:
    return f"{module_id}:{local_id}"


def _views(plan: AssemblyPlan) -> tuple[tuple[ModuleSelection, PathwayModuleSpec], ...]:
    result = []
    for selection in plan.selections:
        matches = [
            module for module in plan.modules
            if module.module_id == selection.module_id
            and module.module_version == selection.module_version
        ]
        if not matches or len({module.module_digest for module in matches}) != 1:
            _fail("E-REF-001", "/selections", "one resolved immutable module snapshot", selection)
        try:
            selected = matches[0].variant(selection.variant_id)
        except Exception as exc:
            _fail("E-REF-001", "/selections", "declared module variant", selection)
        result.append((selection, selected))
    return tuple(result)


def _port(plan: AssemblyPlan, ref: PortRef):
    matches = []
    for selection, module in _views(plan):
        if module.module_id != ref.module_id or selection.module_version != ref.module_version:
            continue
        if ref.instance_id is not None and selection.instance_id != ref.instance_id:
            continue
        matches.extend(
            (selection, module, candidate) for candidate in module.ports
            if candidate.port_id == ref.port_id
        )
    if len(matches) != 1:
        _fail(
            "E-REF-001", "/port_ref", "one selected versioned port instance", ref,
            remedy="Address one instance of a multiply instantiated module with an explicit instance_id.",
        )
    return matches[0]


@dataclass(frozen=True)
class _ProviderAlias:
    provider_module: str
    provider_variable: str
    factor: float
    source_unit: str
    target_unit: str


@dataclass(frozen=True)
class _ClosureAlias:
    kind: str  # input or constant
    value: Any
    unit: str
    closure_id: str


def _variables(module: PathwayModuleSpec) -> dict[str, VariableSpec]:
    return {item.id: item for item in module.model.variables}


def _aliases(
    plan: AssemblyPlan,
) -> tuple[dict[tuple[str, str], _ProviderAlias], dict[tuple[str, str], _ClosureAlias], tuple[str, ...]]:
    providers: dict[tuple[str, str], _ProviderAlias] = {}
    for binding in plan.port_bindings:
        source_selection, source_module, source = _port(plan, binding.source)
        target_selection, target_module, target = _port(plan, binding.target)
        if source.semantics is not PortSemantics.STATE or target.semantics is not PortSemantics.STATE:
            _fail(
                "E-CAP-001", "/port_bindings", "state bindings in the E1 continuous slice",
                binding.binding_id, remedy="Rate-modifier, flux and spatial coupling require their own compiler slice.",
            )
        if len(source.variable_refs) != len(target.variable_refs) or not source.variable_refs:
            _fail("E-REF-001", "/port_bindings", "one-to-one non-empty variable references", binding.binding_id)
        source_variables = _variables(source_module)
        target_variables = _variables(target_module)
        for source_ref, target_ref in zip(source.variable_refs, target.variable_refs):
            source_variable = source_variables.get(source_ref)
            target_variable = target_variables.get(target_ref)
            if source_variable is None or target_variable is None:
                _fail("E-REF-001", "/port_bindings", "declared endpoint variables", (source_ref, target_ref))
            if source_variable.role.lower() not in {"state", "dynamic"} or source_ref not in source_module.model.state_order:
                _fail("E-STATE-001", "/port_bindings", "a provider-owned dynamic state", source_ref)
            if target_variable.role.lower() in {"state", "dynamic"}:
                _fail("E-STATE-001", "/port_bindings", "an external acceptor rather than a second owner", target_ref)
            for channel in target_module.model.channels:
                if isinstance(channel, ReactionSpec) and (
                    target_ref in channel.reactants or target_ref in channel.products
                ):
                    _fail(
                        "E-STATE-001", "/port_bindings", "external acceptor absent from local stoichiometry",
                        target_ref, remedy="An externally read state cannot also be changed by local stoichiometry.",
                    )
            factor = binding.unit_converter.factor if binding.unit_converter is not None else 1.0
            key = (target_selection.namespace, target_ref)
            if key in providers:
                _fail("E-REF-001", "/port_bindings", "one provider per acceptor variable", key)
            providers[key] = _ProviderAlias(
                source_selection.namespace, source_ref, float(factor), source.unit, target.unit,
            )

    closures: dict[tuple[str, str], _ClosureAlias] = {}
    declared_inputs: list[str] = []
    for closure in plan.closures:
        target_selection, target_module, target = _port(plan, closure.target_port_ref)
        if target.semantics is not PortSemantics.STATE:
            _fail("E-CAP-001", "/closures", "state-port closures in E1", closure.closure_id)
        target_variables = _variables(target_module)
        for target_ref in target.variable_refs:
            variable = target_variables.get(target_ref)
            if variable is None:
                _fail("E-REF-001", "/closures", "declared acceptor variable", target_ref)
            if variable.role.lower() in {"state", "dynamic"}:
                _fail("E-STATE-001", "/closures", "external acceptor, not a second dynamic owner", target_ref)
            key = (target_selection.namespace, target_ref)
            if key in providers or key in closures:
                _fail("E-REF-001", "/closures", "one binding or closure per acceptor variable", key)
            if closure.mode is ClosureMode.EXTERNAL_INPUT:
                declaration = closure.value_or_input_ref
                if isinstance(declaration, str) and declaration:
                    input_id = declaration
                elif isinstance(declaration, Mapping) and isinstance(declaration.get("input_id"), str):
                    input_id = declaration["input_id"]
                else:
                    _fail(
                        "E-REF-001", "/closures/value_or_input_ref", "non-empty input_id declaration",
                        declaration,
                    )
                if not input_id:
                    _fail("E-REF-001", "/closures/value_or_input_ref", "non-empty input_id", input_id)
                closures[key] = _ClosureAlias("input", input_id, closure.unit, closure.closure_id)
                declared_inputs.append(input_id)
            elif closure.mode in {ClosureMode.FIXED_PARAMETER, ClosureMode.FROZEN_STATE}:
                declaration = closure.value_or_input_ref
                value = declaration.get("value") if isinstance(declaration, Mapping) else declaration
                number = representable_float(value)
                if number is None:
                    _fail(
                        "E-NUM-001", "/closures/value_or_input_ref", "finite fixed numerical value",
                        declaration, remedy="Versioned parameter references require a later parameter-binding slice.",
                    )
                closures[key] = _ClosureAlias("constant", number, closure.unit, closure.closure_id)
            else:
                _fail(
                    "E-CAP-001", "/closures/mode", "external_input, fixed_parameter, or frozen_state in E1",
                    closure.mode, remedy="Exchange, algebraic and steady-state compilers are separate slices.",
                )
    if len(declared_inputs) != len(set(declared_inputs)):
        _fail("E-REF-001", "/closures", "unique external input IDs", declared_inputs)
    return providers, closures, tuple(declared_inputs)


def _parameter_name(module_id: str, name: str) -> str:
    return _q(module_id, name)


def _rewrite_dag(
    dag: Any,
    module: PathwayModuleSpec,
    namespace: str,
    providers: Mapping[tuple[str, str], _ProviderAlias],
    closures: Mapping[tuple[str, str], _ClosureAlias],
) -> RateDAG:
    if not isinstance(dag, RateDAG):
        _fail(
            "E-CAP-001", "/model/channels/rate_dag", "RateDAG in the E1 reaction slice",
            type(dag).__name__,
        )
    variables = _variables(module)
    nodes: list[RateNode] = []
    existing_ids = set(dag.node_ids)
    for node in dag.nodes:
        params = dict(node.params)
        if node.op == "state":
            local_ref = params["name"]
            if local_ref not in variables:
                _fail("E-REF-001", "/rate_dag/state", "declared module variable", local_ref)
            provider = providers.get((namespace, local_ref))
            closure = closures.get((namespace, local_ref))
            if provider is not None:
                provider_id = _q(provider.provider_module, provider.provider_variable)
                if math.isclose(provider.factor, 1.0, rel_tol=0.0, abs_tol=0.0):
                    params["name"] = provider_id
                    nodes.append(replace(node, params=params, unit=provider.source_unit))
                else:
                    leaf_id = f"{node.id}__provider"
                    if leaf_id in existing_ids:
                        _fail("E-REF-001", "/rate_dag/nodes", "collision-free conversion node ID", leaf_id)
                    nodes.append(RateNode(
                        leaf_id, "state",
                        {"name": provider_id, "domain": params.get("domain", "continuous")},
                        unit=provider.source_unit,
                        metadata={"assembly_role": "explicit state provider"},
                    ))
                    nodes.append(RateNode(
                        node.id, "scale", {"factor": provider.factor}, (leaf_id,), unit=provider.target_unit,
                        metadata={"assembly_role": "verified dimension-preserving unit conversion"},
                    ))
                continue
            if closure is not None:
                if closure.kind == "input":
                    nodes.append(RateNode(
                        node.id, "input",
                        {"name": closure.value, "domain": params.get("domain", "continuous")},
                        unit=closure.unit, metadata={"closure_id": closure.closure_id},
                    ))
                else:
                    nodes.append(RateNode(
                        node.id, "constant", {"value": closure.value}, unit=closure.unit,
                        metadata={"closure_id": closure.closure_id},
                    ))
                continue
            params["name"] = _q(namespace, local_ref)
            nodes.append(replace(node, params=params))
            continue
        if node.op == "parameter":
            params["name"] = _parameter_name(namespace, params["name"])
        elif node.op in {"hill_activate", "hill_repress"}:
            for key in ("K", "n", "V"):
                if isinstance(params[key], str):
                    params[key] = _parameter_name(namespace, params[key])
        elif node.op == "mass_action":
            params["rate_constant"] = _parameter_name(namespace, params["rate_constant"])
        nodes.append(replace(node, params=params))
    metadata = dict(dag.metadata)
    metadata["assembly_module"] = module.module_id
    metadata["assembly_namespace"] = namespace
    return RateDAG(tuple(nodes), dag.output, metadata=metadata)


def _map_constraint_variable(
    namespace: str,
    local_ref: str,
    providers: Mapping[tuple[str, str], _ProviderAlias],
    closures: Mapping[tuple[str, str], _ClosureAlias],
    scope_map: Mapping[str, Any],
) -> str:
    if local_ref in scope_map:
        mapped = scope_map[local_ref]
        if not isinstance(mapped, str) or not mapped:
            _fail("E-MAP-001", "/constraint_dispositions/scope_map", "non-empty global variable ID", mapped)
        return mapped
    provider = providers.get((namespace, local_ref))
    if provider is not None:
        return _q(provider.provider_module, provider.provider_variable)
    if (namespace, local_ref) in closures:
        _fail(
            "E-REF-001", "/constraint_dispositions", "REPLACED or EXCLUDED constraint for a closed state",
            (namespace, local_ref), remedy="A dynamic-state constraint cannot silently become an input constraint.",
        )
    return _q(namespace, local_ref)


def _expanded_matrix(
    matrix: Any,
    module: PathwayModuleSpec,
    namespace: str,
    global_states: tuple[str, ...],
    providers: Mapping[tuple[str, str], _ProviderAlias],
    closures: Mapping[tuple[str, str], _ClosureAlias],
    scope_map: Mapping[str, Any],
) -> list[list[float]]:
    array = np.asarray(matrix, dtype=float)
    if array.ndim != 2 or array.shape[1] != len(module.model.state_order) or not np.all(np.isfinite(array)):
        _fail(
            "E-SCHEMA-001", "/constraints/matrix", "finite matrix with one column per local state",
            {"shape": array.shape, "local_states": module.model.state_order},
        )
    expanded = np.zeros((array.shape[0], len(global_states)), dtype=float)
    for local_index, local_ref in enumerate(module.model.state_order):
        global_ref = _map_constraint_variable(namespace, local_ref, providers, closures, scope_map)
        if global_ref not in global_states:
            _fail("E-REF-001", "/constraints/matrix", "retained global state reference", global_ref)
        expanded[:, global_states.index(global_ref)] += array[:, local_index]
    return expanded.tolist()


def _compile_constraint(
    record: ConstraintDispositionRecord,
    module: PathwayModuleSpec,
    namespace: str,
    plan: AssemblyPlan,
    global_states: tuple[str, ...],
    global_channels: tuple[str, ...],
    providers: Mapping[tuple[str, str], _ProviderAlias],
    closures: Mapping[tuple[str, str], _ClosureAlias],
) -> ConstraintSpec | None:
    if record.status is ConstraintDisposition.EXCLUDED:
        return None
    if record.status is ConstraintDisposition.REPLACED:
        source = record.replacement
    else:
        source = next(
            (item for item in module.model.constraints if item.id == record.source_id), None,
        )
    if not isinstance(source, ConstraintSpec):
        _fail("E-REF-001", "/constraint_dispositions", "complete source or replacement constraint", record)

    def variable(local_ref: str) -> str:
        return _map_constraint_variable(
            namespace, local_ref, providers, closures, record.scope_map,
        )

    scope = source.scope
    if isinstance(scope, Mapping):
        scope = dict(scope)
        for key in ("variables", "state_refs"):
            if key in scope:
                scope[key] = tuple(variable(item) for item in scope[key])
        for key in ("channels", "reactions"):
            if key in scope:
                scope[key] = tuple(_q(namespace, item) for item in scope[key])
    semantics = dict(source.semantics) if isinstance(source.semantics, Mapping) else source.semantics
    if isinstance(semantics, dict):
        if "variables" in semantics:
            semantics["variables"] = tuple(variable(item) for item in semantics["variables"])
        if source.kind == "linear_conservation":
            semantics["C"] = _expanded_matrix(
                semantics["C"], module, namespace, global_states, providers, closures, record.scope_map,
            )
        if source.kind == "steady_flux_balance" and semantics.get("S") is not None:
            semantics["S"] = _expanded_matrix(
                semantics["S"], module, namespace, global_states, providers, closures, record.scope_map,
            )
    provenance = {
        "module_id": module.module_id,
        "module_version": module.module_version,
        "instance_id": record.instance_id,
        "assembly_namespace": namespace,
        "source_constraint_id": source.id,
        "source_provenance": source.provenance,
        "structure_status": record.status.value,
        "replacement_id": record.replacement_id,
        "assembly_plan_digest": plan.plan_digest,
        "certificate_policy": "revalidated_after_assembly; no parent certificate reused",
    }
    constraint = ConstraintSpec(
        id=record.constraint_id,
        kind=source.kind,
        scope=scope,
        stage=source.stage,
        requires=source.requires,
        semantics=semantics,
        tolerance=source.tolerance,
        provenance=provenance,
        hardness=source.hardness,
    )
    unknown_channels = []
    if isinstance(constraint.scope, Mapping):
        for key in ("channels", "reactions"):
            unknown_channels.extend(ref for ref in constraint.scope.get(key, ()) if ref not in global_channels)
    if unknown_channels:
        _fail("E-REF-001", "/constraints/scope", "retained global channels", unknown_channels)
    return constraint


def _validate_rate_environments(model: ModelSpec, declared_inputs: tuple[str, ...]) -> None:
    states = set(model.state_order)
    parameters = {item.id for item in model.parameters}
    inputs = set(declared_inputs)
    for channel in model.channels:
        if not isinstance(channel, ReactionSpec) or not isinstance(channel.rate_dag, RateDAG):
            _fail("E-CAP-001", "/model/channels", "only ReactionSpec(RateDAG) in E1", channel)
        for node in channel.rate_dag.nodes:
            if node.op == "state" and node.params["name"] not in states:
                _fail(
                    "E-REF-001", "/model/rate_dag/state", "assembled dynamic state", node.params["name"],
                    remedy="Close or explicitly remove every external acceptor reference before assembly.",
                )
            if node.op == "input" and node.params["name"] not in inputs:
                _fail("E-REF-001", "/model/rate_dag/input", "closure-declared external input", node.params["name"])
            names = []
            if node.op == "parameter":
                names.append(node.params["name"])
            elif node.op in {"hill_activate", "hill_repress"}:
                names.extend(node.params[key] for key in ("K", "n", "V") if isinstance(node.params[key], str))
            elif node.op == "mass_action":
                names.append(node.params["rate_constant"])
            for name in names:
                if name not in parameters:
                    _fail("E-REF-001", "/model/rate_dag/parameter", "assembled parameter", name)


def _tolerance(value: Any) -> tuple[float, float]:
    # This parser historically accepted anything ``float()`` accepts (including
    # booleans and numeric strings); keep that whitelist and only intercept the
    # unrepresentable/non-finite values that used to leak ``OverflowError``.
    if isinstance(value, Mapping):
        atol = float_or_none(value.get("atol", value.get("absolute", 0.0)))
        rtol = float_or_none(value.get("rtol", value.get("relative", 0.0)))
    else:
        atol, rtol = float_or_none(value), 0.0
    if atol is None or rtol is None or atol < 0 or rtol < 0:
        _fail("E-NUM-001", "/constraints/tolerance", "finite non-negative tolerances", value)
    return atol, rtol


def _revalidate_certificates(model: ModelSpec) -> dict[str, TestStatus]:
    """Recompute structural certificates against the new model and boundaries."""

    matrix = np.asarray(state_change_matrix(model), dtype=float)
    results: dict[str, TestStatus] = {}
    for constraint in model.constraints:
        if constraint.hardness.value != "HARD":
            continue
        if constraint.kind == "linear_conservation":
            C = np.asarray(constraint.semantics["C"], dtype=float)
            if C.ndim != 2 or C.shape[1] != len(model.state_order):
                _fail("E-CONSERV-001", "/constraints/C", "one column per assembled state", C.shape)
            if isinstance(constraint.scope, Mapping) and "channels" in constraint.scope:
                selected = tuple(constraint.scope["channels"])
            elif isinstance(constraint.scope, Mapping) and "reactions" in constraint.scope:
                selected = tuple(constraint.scope["reactions"])
            else:
                selected = model.channel_order
            indices = [model.channel_order.index(item) for item in selected]
            residual = C @ matrix[:, indices]
            atol, rtol = _tolerance(constraint.tolerance)
            if np.any(np.abs(residual) > atol + rtol):
                _fail(
                    "E-CONSERV-001", "/constraints/linear_conservation",
                    "C S=0 on the assembled channel scope and new boundaries",
                    {"constraint_id": constraint.id, "residual": residual.tolist()},
                    remedy="The parent/module conservation certificate is invalid after this structural change.",
                )
            results[constraint.id] = TestStatus.PASS
        else:
            # Positivity, probability and other runtime guarantees need their
            # own evidence; absence of a structural proof is never a PASS.
            results[constraint.id] = TestStatus.NOT_TESTABLE
    return results


def assemble_pathways(plan: AssemblyPlan, parent_plan: AssemblyPlan | None = None) -> AssemblyResult:
    """Compile an E0 plan into the E1 continuous reaction ModelSpec."""

    validate_assembly(plan).raise_on_error()
    if any(item.status is not RequirementStatus.SATISFIED for item in plan.requirement_evaluations):
        _fail(
            "E-CONTEXT-001", "/requirement_evaluations",
            "all requirements satisfied before model assembly",
            [(item.module_id, item.requirement_id, item.status.value) for item in plan.requirement_evaluations],
        )
    if any(layer is not DynamicLayer.ODE for layer in plan.focus.dynamic_layers):
        _fail("E-CAP-001", "/focus/dynamic_layers", "ODE-only E1 assembly", plan.focus.dynamic_layers)
    if plan.focus.space_regime not in {SpaceRegime.WELL_MIXED, SpaceRegime.UNSPECIFIED}:
        _fail("E-CAP-001", "/focus/space_regime", "well-mixed E1 assembly", plan.focus.space_regime)
    if plan.focus.time_regime not in {TimeRegime.TRANSIENT, TimeRegime.UNSPECIFIED}:
        _fail("E-CAP-001", "/focus/time_regime", "transient E1 assembly", plan.focus.time_regime)
    providers, closures, declared_inputs = _aliases(plan)
    views = _views(plan)
    for _, module in views:
        if module.model.observations or module.model.interventions:
            _fail(
                "E-CAP-001", "/modules/model", "reaction structure without attached observations/interventions",
                module.module_id, remedy="Bind observations and interventions separately after pathway assembly.",
            )
        if any(not isinstance(channel, ReactionSpec) for channel in module.model.channels):
            _fail("E-CAP-001", "/modules/model/channels", "ReactionSpec-only E1 modules", module.module_id)

    entities: list[EntitySpec] = []
    variables: list[VariableSpec] = []
    parameters: list[ParameterSpec] = []
    channels: list[ReactionSpec] = []
    constraints: list[ConstraintSpec] = []
    blocks: list[ModelBlock] = []
    state_order: list[str] = []
    channel_order: list[str] = []

    for selection, module in views:
        namespace = selection.namespace
        local_variables = _variables(module)
        for local_ref in module.model.state_order:
            variable = local_variables[local_ref]
            global_ref = _q(namespace, local_ref)
            state_order.append(global_ref)
            variables.append(VariableSpec(
                id=global_ref,
                entity_id=_q(namespace, variable.entity_id),
                role=variable.role,
                owner=_q(namespace, variable.owner),
                axes=variable.axes,
                shape=variable.shape,
                unit=variable.unit,
                domain=variable.domain,
                coordinates=variable.coordinates,
            ))
        retained_entity_ids = {
            local_variables[ref].entity_id for ref in module.model.state_order
        }
        for entity in module.model.entities:
            if entity.id in retained_entity_ids:
                entities.append(replace(entity, id=_q(namespace, entity.id)))
        for parameter in module.model.parameters:
            parameters.append(replace(parameter, id=_q(namespace, parameter.id)))
        for channel in module.model.channels:
            if channel.delay is not None:
                _fail("E-CAP-001", "/modules/model/channels/delay", "instantaneous ODE channels in E1", channel.id)
            reactants = {_q(namespace, ref): value for ref, value in channel.reactants.items()}
            products = {_q(namespace, ref): value for ref, value in channel.products.items()}
            channels.append(ReactionSpec(
                id=_q(namespace, channel.id),
                reactants=reactants,
                products=products,
                rate_dag=_rewrite_dag(channel.rate_dag, module, namespace, providers, closures),
                compartment=channel.compartment,
                reversible_group=channel.reversible_group,
                delay=channel.delay,
                evidence=channel.evidence,
                provenance=channel.provenance + ({
                    "assembly_module": module.module_id,
                    "assembly_namespace": namespace,
                    "source_channel": channel.id,
                    "assembly_plan_digest": plan.plan_digest,
                },),
            ))
            channel_order.append(_q(namespace, channel.id))

    global_states = tuple(state_order)
    global_channels = tuple(channel_order)
    disposition_by_source: dict[tuple[str, str], str] = {}
    for selection, module in views:
        namespace = selection.namespace
        module_records = [
            item for item in plan.constraint_dispositions
            if item.module_id == module.module_id and item.instance_id == selection.instance_id
        ]
        for record in module_records:
            compiled = _compile_constraint(
                record, module, namespace, plan, global_states, global_channels, providers, closures,
            )
            if compiled is not None:
                constraints.append(compiled)
                disposition_by_source[(namespace, record.source_id)] = compiled.id
        for block in module.model.blocks:
            blocks.append(ModelBlock(
                id=_q(namespace, block.id),
                ports=(),
                variables=tuple(
                    _q(namespace, ref) for ref in block.variables if ref in module.model.state_order
                ),
                contributions=tuple(_q(namespace, ref) for ref in block.contributions),
                constraints=tuple(
                    disposition_by_source[(namespace, ref)]
                    for ref in block.constraints if (namespace, ref) in disposition_by_source
                ),
                provenance=block.provenance + ({
                    "assembly_module": module.module_id, "assembly_namespace": namespace,
                },),
            ))

    model = ModelSpec(
        blocks=tuple(blocks),
        port_bindings=tuple({
            "binding_id": item.binding_id,
            "source": item.source,
            "target": item.target,
            "unit_converter": item.unit_converter,
        } for item in plan.port_bindings) + tuple({
            "closure_id": item.closure_id,
            "target": item.target_port_ref,
            "mode": item.mode.value,
            "value_or_input_ref": item.value_or_input_ref,
        } for item in plan.closures),
        entities=tuple(entities),
        variables=tuple(variables),
        parameters=tuple(parameters),
        channels=tuple(channels),
        observations=(),
        interventions=(),
        constraints=tuple(constraints),
        provenance=({
            "operation": "assemble_pathways",
            "stage": "E1",
            "assembly_plan_digest": plan.plan_digest,
            "parent_plan_digest": plan.parent_plan_digest,
            "module_digests": tuple(
                (module.module_id, selection.instance_id, module.module_digest)
                for selection, module in views
            ),
            "external_inputs": declared_inputs,
            "approximation_ids": tuple(item.id for item in plan.approximations),
        },),
        state_order=global_states,
        channel_order=global_channels,
    )
    validate_model(model).raise_on_error()
    _validate_rate_environments(model, declared_inputs)
    certificate_statuses = _revalidate_certificates(model)
    report = build_assembly_report(
        plan, parent_plan=parent_plan, model_digest=model.model_digest,
        certificate_statuses=certificate_statuses,
    )
    return AssemblyResult(model=model, plan=plan, report=report)


def _selection_changes(parent: AssemblyPlan, delta: Any):
    if delta is None:
        delta = {}
    if not isinstance(delta, Mapping):
        _fail("E-SCHEMA-001", "/selection_delta", "mapping with remove/add/variants/add_instances", delta)
    unknown = set(delta) - {"remove", "add", "variants", "add_instances"}
    if unknown:
        _fail(
            "E-CAP-001", "/selection_delta", "only remove, add, variants and add_instances in E1",
            sorted(unknown),
        )
    removed = delta.get("remove", ())
    if isinstance(removed, str):
        removed = (removed,)
    removed = tuple(removed)
    known = {item.module_id for item in parent.selections}
    library = {(item.module_id, item.module_version) for item in parent.modules}
    removed_modules: set[str] = set()
    removed_instances: set[tuple[str, str]] = set()
    for reference in removed:
        if not isinstance(reference, str) or not reference.strip():
            _fail("E-REF-001", "/selection_delta/remove", "module ID or module_id#instance_id", reference)
        module_id, _, instance_id = reference.partition("#")
        if module_id not in known:
            _fail("E-REF-001", "/selection_delta/remove", "selected parent module IDs", removed)
        if instance_id:
            if not any(
                item.module_id == module_id and item.instance_id == instance_id
                for item in parent.selections
            ):
                _fail("E-REF-001", "/selection_delta/remove", "selected parent instance IDs", reference)
            removed_instances.add((module_id, instance_id))
        else:
            removed_modules.add(module_id)
    variants = delta.get("variants", {})
    if not isinstance(variants, Mapping) or any(item not in known or item in removed_modules for item in variants):
        _fail("E-REF-001", "/selection_delta/variants", "retained parent module IDs", variants)
    additions = delta.get("add", ())
    if isinstance(additions, PathwayModuleSpec):
        additions = (additions,)
    if any(not isinstance(item, PathwayModuleSpec) for item in additions):
        _fail("E-SCHEMA-001", "/selection_delta/add", "PathwayModuleSpec entries", additions)
    if any(item.module_id in known for item in additions):
        _fail("E-REF-001", "/selection_delta/add", "new module IDs", additions)
    instance_additions = delta.get("add_instances", ())
    if isinstance(instance_additions, ModuleSelection):
        instance_additions = (instance_additions,)
    instance_additions = tuple(instance_additions)
    existing_instances = {
        (item.module_id, item.instance_id) for item in parent.selections
    }
    for selection in instance_additions:
        if not isinstance(selection, ModuleSelection):
            _fail("E-SCHEMA-001", "/selection_delta/add_instances", "ModuleSelection entries", selection)
        if (selection.module_id, selection.module_version) not in library:
            _fail(
                "E-REF-001", "/selection_delta/add_instances", "module version present in the parent library",
                selection,
            )
        if not selection.instance_id:
            _fail(
                "E-REF-001", "/selection_delta/add_instances", "explicit instance_id for an added instance",
                selection, remedy="A new instance of an existing module needs its own namespace.",
            )
        if (selection.module_id, selection.instance_id) in existing_instances - removed_instances:
            _fail("E-REF-001", "/selection_delta/add_instances", "new instance keys", selection)

    modules = tuple(item for item in parent.modules if item.module_id not in removed_modules) + tuple(additions)
    retained = tuple(
        ModuleSelection(
            item.module_id, item.module_version,
            variants.get(item.module_id, item.variant_id), item.instance_id,
        )
        for item in parent.selections
        if item.module_id not in removed_modules
        and (item.module_id, item.instance_id) not in removed_instances
    )
    selections = (
        retained
        + tuple(ModuleSelection(item.module_id, item.module_version) for item in additions)
        + instance_additions
    )
    return (
        modules, selections, tuple(sorted(removed_modules)), tuple(sorted(removed_instances)),
        dict(variants), tuple(item.module_id for item in additions), instance_additions,
    )


def _apply_delta(existing: tuple[Any, ...], delta: Iterable[Any], id_field: str) -> tuple[Any, ...]:
    result = list(existing)
    for operation in delta:
        if isinstance(operation, Mapping) and "remove" in operation:
            identifier = operation["remove"]
            result = [item for item in result if getattr(item, id_field) != identifier]
            continue
        item = operation.get("add") if isinstance(operation, Mapping) and "add" in operation else operation
        identifier = getattr(item, id_field, None)
        if identifier is None:
            _fail("E-SCHEMA-001", "/" + id_field, "delta object with identifying field", item)
        result = [old for old in result if getattr(old, id_field) != identifier]
        result.append(item)
    return tuple(result)


def derive_assembly(
    parent_plan: AssemblyPlan,
    selection_delta: Any = None,
    port_delta: Iterable[Any] = (),
    closure_delta: Iterable[Any] = (),
    approximation_delta: Iterable[Any] = (),
) -> AssemblyPlan:
    """Purely derive a new plan, recording parent lineage and invalidated proofs."""

    validate_assembly(parent_plan).raise_on_error()
    (
        modules, selections, removed, removed_instances, variant_changes, added, added_instances,
    ) = _selection_changes(parent_plan, selection_delta)

    def ref_removed(ref: Any) -> bool:
        if not isinstance(ref, PortRef):
            return False
        return (
            ref.module_id in removed
            or (ref.module_id, ref.instance_id or "") in set(removed_instances)
        )

    bindings = tuple(
        item for item in parent_plan.port_bindings
        if not ref_removed(item.source) and not ref_removed(item.target)
    )
    closures = tuple(
        item for item in parent_plan.closures if not ref_removed(item.target_port_ref)
    )
    bindings = _apply_delta(bindings, port_delta, "binding_id")
    closures = _apply_delta(closures, closure_delta, "closure_id")
    approximations = _apply_delta(parent_plan.approximations, approximation_delta, "id")

    changed = set(removed) | set(variant_changes) | set(added)
    added_instance_keys = {(item.module_id, item.instance_id) for item in added_instances}
    removed_instance_keys = set(removed_instances)

    def record_removed(record: ConstraintDispositionRecord) -> bool:
        return (
            record.module_id in removed
            or (record.module_id, record.instance_id) in removed_instance_keys
        )

    dispositions = [
        item.updated(certificate_ref="revalidation_required")
        for item in parent_plan.constraint_dispositions
        if not record_removed(item) and item.module_id not in changed
    ]
    for selection in selections:
        if selection.module_id not in changed and (selection.module_id, selection.instance_id) not in added_instance_keys:
            continue
        module = next(
            item for item in modules
            if item.module_id == selection.module_id and item.module_version == selection.module_version
        ).variant(selection.variant_id)
        dispositions.extend(ConstraintDispositionRecord(
            constraint_id=_q(selection.namespace, constraint.id),
            module_id=module.module_id,
            source_id=constraint.id,
            status=ConstraintDisposition.INHERITED,
            hardness=constraint.hardness,
            certificate_ref="revalidation_required",
            instance_id=selection.instance_id,
        ) for constraint in module.model.constraints)

    focus = parent_plan.focus
    if removed or added:
        pathway_refs = tuple(
            item for item in focus.pathway_refs
            if not any(
                (isinstance(item, str) and item == module_id)
                or (isinstance(item, Mapping) and item.get("id", item.get("ref")) == module_id)
                for module_id in removed
            )
        ) + tuple({"id": item} for item in added)
        focus = focus.updated(pathway_refs=pathway_refs)
    provenance = parent_plan.provenance + ({
        "operation": "derive_assembly",
        "parent_plan_digest": parent_plan.plan_digest,
        "removed_modules": removed,
        "removed_instances": tuple(f"{module_id}#{instance_id}" for module_id, instance_id in removed_instances),
        "variant_changes": variant_changes,
        "added_modules": added,
        "added_instances": tuple(
            f"{item.module_id}#{item.instance_id}" for item in added_instances
        ),
        "certificate_policy": "all retained certificates require revalidation",
    },)
    return plan_assembly(
        modules=modules,
        context=parent_plan.context,
        focus=focus,
        selections=selections,
        port_bindings=bindings,
        closures=closures,
        approximations=approximations,
        entity_aliases=parent_plan.entity_aliases,
        local_renames=parent_plan.local_renames,
        constraint_dispositions=dispositions,
        parent_plan_digest=parent_plan.plan_digest,
        plan_id=parent_plan.plan_id,
    ).updated(provenance=provenance)


__all__ = ["assemble_pathways", "derive_assembly"]
