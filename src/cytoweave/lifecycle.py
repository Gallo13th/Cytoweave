"""Functional composition and problem binding for AIVC declarations.

Only complete :class:`~cytoweave.specs.ModelSpec` instances are accepted as
composable blocks.  In particular, a bare ``ModelBlock(id=...)`` contains no
entities, variables, channels, or units from which a model could be invented.

``renames`` is applied before any merge.  It accepts either a flat
``{old_id: new_id}`` mapping, typed mappings such as
``{"variables": {"old": "new"}}``, or block-scoped mappings such as
``{"left_block": {"variables": {"X": "X_left"}}}``.  Qualified keys of the
form ``"variable:X"`` are also accepted.  An integer top-level key selects one
source, so ``{1: {"variables": {"X": "X_second"}}}`` disambiguates identical
copies.  No same-name merge is performed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, NoReturn

from .errors import ContractError, contract_error
from .lifecycle_state import Action, LifecycleState, ensure_transition
from .rates import RateDAG, RateNode
from .specs import (
    ConstraintSpec,
    EntitySpec,
    InitialCondition,
    ModelBlock,
    ModelSpec,
    ParameterSpec,
    ProblemSpec,
    ReactionSpec,
    RegulationSpec,
    UnknownTermSpec,
    VariableSpec,
    validate_model,
    validate_problem,
)
from .units import compatible


_KINDS = {
    "block": "blocks", "blocks": "blocks",
    "entity": "entities", "entities": "entities",
    "variable": "variables", "variables": "variables",
    "parameter": "parameters", "parameters": "parameters",
    "channel": "channels", "channels": "channels",
    "constraint": "constraints", "constraints": "constraints",
    "observation": "observations", "observations": "observations",
    "intervention": "interventions", "interventions": "interventions",
}


def _fail(
    path: str,
    expected: Any,
    actual: Any,
    *,
    code: str = "E-SCHEMA-001",
    stage: str = "model",
    remedy: str = "",
) -> NoReturn:
    raise contract_error(
        code, path, expected, actual, stage=stage, blocking_scope=stage,
        remedy=remedy,
    )


def _is_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))


def _object_id(item: Any) -> str | None:
    for name in ("id", "observation_id", "intervention_id"):
        value = getattr(item, name, None)
        if isinstance(value, str):
            return value
    return None


def _declared_ids(model: ModelSpec) -> dict[str, set[str]]:
    result = {plural: set() for plural in set(_KINDS.values())}
    for plural in result:
        for item in getattr(model, plural):
            item_id = _object_id(item)
            if item_id is not None:
                result[plural].add(item_id)
    return result


def _parse_renames(renames: Mapping[Any, Any], models: tuple[ModelSpec, ...]) -> tuple[tuple[str | None, str, str, str], ...]:
    if not isinstance(renames, Mapping):
        _fail("/renames", "a mapping of explicit old IDs to new IDs", type(renames).__name__)
    all_ids: dict[str, set[str]] = {plural: set() for plural in set(_KINDS.values())}
    all_blocks: set[str] = set()
    for model in models:
        ids = _declared_ids(model)
        for plural, values in ids.items():
            all_ids[plural].update(values)
        all_blocks.update(block.id for block in model.blocks)

    rules: list[tuple[str | None, str, str, str]] = []

    def add(scope: str | None, plural: str, old: Any, new: Any) -> None:
        if not isinstance(old, str) or not old or not isinstance(new, str) or not new:
            _fail("/renames", "non-empty string old/new IDs", {"old": old, "new": new})
        if old not in all_ids[plural]:
            _fail("/renames", f"an existing {plural[:-1]} ID", old, code="E-REF-001")
        if scope is not None and scope not in all_blocks:
            _fail("/renames", "an existing block scope", scope, code="E-REF-001")
        rule = (scope, plural, old, new)
        if rule not in rules:
            rules.append(rule)

    def add_mapping(scope: str | None, plural: str, values: Mapping[Any, Any]) -> None:
        for old, new in values.items():
            add(scope, plural, old, new)

    for raw_key, value in renames.items():
        if isinstance(raw_key, tuple) and len(raw_key) == 2:
            scope, old = raw_key
            matches = [plural for plural, ids in all_ids.items() if old in ids]
            if not matches:
                _fail("/renames", "an existing ID", old, code="E-REF-001")
            for plural in matches:
                add(scope, plural, old, value)
            continue
        if not isinstance(raw_key, str):
            _fail("/renames", "string or (block, old_id) keys", raw_key)
        if isinstance(value, Mapping):
            if raw_key in _KINDS:
                add_mapping(None, _KINDS[raw_key], value)
            else:
                scope = raw_key.removeprefix("block:")
                for nested_key, nested_value in value.items():
                    if nested_key not in _KINDS or not isinstance(nested_value, Mapping):
                        _fail(
                            "/renames", "block scope containing typed rename mappings",
                            {raw_key: nested_key},
                        )
                    add_mapping(scope, _KINDS[nested_key], nested_value)
            continue
        if ":" in raw_key:
            prefix, old = raw_key.split(":", 1)
            if prefix not in _KINDS:
                _fail("/renames", "a known ID kind before ':'", prefix)
            add(None, _KINDS[prefix], old, value)
        else:
            matches = [plural for plural, ids in all_ids.items() if raw_key in ids]
            if not matches:
                _fail("/renames", "an existing declared ID", raw_key, code="E-REF-001")
            for plural in matches:
                add(None, plural, raw_key, value)

    for index, (scope, plural, old, new) in enumerate(rules):
        for other in rules[:index]:
            if scope == other[0] and plural == other[1] and old == other[2] and new != other[3]:
                _fail("/renames", "one target per explicitly renamed ID", {"old": old, "targets": (other[3], new)})
    return tuple(rules)


class _RenameContext:
    def __init__(self, model: ModelSpec, rules: tuple[tuple[str | None, str, str, str], ...]) -> None:
        self.model = model
        self.rules = rules

    def __call__(self, plural: str, old: str, scope: str | None = None) -> str:
        scoped = [new for rule_scope, kind, before, new in self.rules
                  if rule_scope == scope and kind == plural and before == old]
        if scoped:
            return scoped[-1]
        global_rules = [new for rule_scope, kind, before, new in self.rules
                        if rule_scope is None and kind == plural and before == old]
        return global_rules[-1] if global_rules else old


def _rename_rate_dag(dag: Any, rename: _RenameContext, scope: str | None) -> Any:
    if not isinstance(dag, RateDAG):
        return dag
    nodes: list[RateNode] = []
    for node in dag.nodes:
        params = dict(node.params)
        if node.op == "state":
            params["name"] = rename("variables", params["name"], scope)
        elif node.op == "parameter":
            params["name"] = rename("parameters", params["name"], scope)
        elif node.op in {"hill_activate", "hill_repress"}:
            for key in ("K", "n", "V"):
                if isinstance(params[key], str):
                    params[key] = rename("parameters", params[key], scope)
        elif node.op == "mass_action":
            params["rate_constant"] = rename("parameters", params["rate_constant"], scope)
        nodes.append(replace(node, params=params))
    return replace(dag, nodes=tuple(nodes))


def _rename_port(port: Any, rename: _RenameContext, scope: str) -> Any:
    if not isinstance(port, Mapping):
        return port
    result = dict(port)
    for key in ("variable", "variable_id", "ref"):
        if isinstance(result.get(key), str):
            result[key] = rename("variables", result[key], scope)
    if isinstance(result.get("owner"), str):
        result["owner"] = rename("blocks", result["owner"], scope)
    return result


def _rename_binding(value: Any, rename: _RenameContext) -> Any:
    if isinstance(value, Mapping):
        result = dict(value)
        if isinstance(result.get("block"), str):
            result["block"] = rename("blocks", result["block"])
        for key in ("from", "to", "source", "target", "left", "right"):
            if key in result:
                result[key] = _rename_binding(result[key], rename)
        return result
    if isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], str):
        return (rename("blocks", value[0]), value[1])
    if isinstance(value, str) and ":" in value:
        block, port = value.split(":", 1)
        return f"{rename('blocks', block)}:{port}"
    if _is_sequence(value):
        return tuple(_rename_binding(item, rename) for item in value)
    return value


def _renamed_model(model: ModelSpec, rules: tuple[tuple[str | None, str, str, str], ...]) -> ModelSpec:
    rename = _RenameContext(model, rules)
    channel_scope: dict[str, str] = {}
    constraint_scope: dict[str, str] = {}
    for block in model.blocks:
        for contribution in block.contributions:
            contribution_id = contribution if isinstance(contribution, str) else (
                contribution.get("id") if isinstance(contribution, Mapping) else None
            )
            if isinstance(contribution_id, str):
                channel_scope[contribution_id] = block.id
        for constraint_id in block.constraints:
            constraint_scope[constraint_id] = block.id
    parameter_owners: dict[str, set[str]] = {}
    for channel in model.channels:
        scope = channel_scope.get(channel.id)
        if scope is None or not isinstance(channel, ReactionSpec) or not isinstance(channel.rate_dag, RateDAG):
            continue
        for node in channel.rate_dag.nodes:
            names: set[str] = set()
            if node.op == "parameter":
                names.add(node.params["name"])
            elif node.op in {"hill_activate", "hill_repress"}:
                names.update(value for value in (node.params["K"], node.params["n"], node.params["V"])
                             if isinstance(value, str))
            elif node.op == "mass_action":
                names.add(node.params["rate_constant"])
            for name in names:
                parameter_owners.setdefault(name, set()).add(scope)

    blocks = tuple(
        replace(
            block,
            id=rename("blocks", block.id),
            ports=tuple(_rename_port(port, rename, block.id) for port in block.ports),
            variables=tuple(rename("variables", item, block.id) for item in block.variables),
            contributions=tuple(
                rename("channels", item, block.id) if isinstance(item, str) else item
                for item in block.contributions
            ),
            constraints=tuple(rename("constraints", item, block.id) for item in block.constraints),
        )
        for block in model.blocks
    )
    variable_scope = {item.id: item.owner for item in model.variables}
    entity_scope = {item.entity_id: item.owner for item in model.variables}
    entities = tuple(
        replace(item, id=rename("entities", item.id, entity_scope.get(item.id)))
        for item in model.entities
    )
    variables = tuple(
        replace(
            item,
            id=rename("variables", item.id, item.owner),
            entity_id=rename("entities", item.entity_id, item.owner),
            owner=rename("blocks", item.owner),
        )
        for item in model.variables
    )
    parameters = tuple(
        replace(
            item,
            id=rename(
                "parameters", item.id,
                next(iter(parameter_owners[item.id])) if len(parameter_owners.get(item.id, ())) == 1 else None,
            ),
        )
        for item in model.parameters
    )

    channels = []
    for item in model.channels:
        scope = channel_scope.get(item.id)
        new_id = rename("channels", item.id, scope)
        if isinstance(item, ReactionSpec):
            channels.append(replace(
                item,
                id=new_id,
                reactants={rename("variables", key, scope): value for key, value in item.reactants.items()},
                products={rename("variables", key, scope): value for key, value in item.products.items()},
                rate_dag=_rename_rate_dag(item.rate_dag, rename, scope),
            ))
        elif isinstance(item, RegulationSpec):
            channels.append(replace(
                item,
                id=new_id,
                source_variable=rename("variables", item.source_variable, scope),
                target_channel=rename("channels", item.target_channel, scope),
            ))
        elif isinstance(item, UnknownTermSpec):
            channels.append(replace(
                item,
                id=new_id,
                inputs=tuple(
                    rename("variables", ref, scope) if ref in {v.id for v in model.variables}
                    else rename("parameters", ref, scope)
                    for ref in item.inputs
                ),
                outputs=tuple(rename("variables", ref, scope) for ref in item.outputs),
            ))
        else:
            channels.append(item)

    observations = []
    for item in model.observations:
        item_id = _object_id(item)
        if item_id is not None and hasattr(item, "id"):
            observations.append(replace(
                item,
                id=rename("observations", item_id),
                state_refs=tuple(rename("variables", ref, variable_scope.get(ref)) for ref in item.state_refs),
            ))
        elif item_id is not None:
            observations.append(replace(item, observation_id=rename("observations", item_id)))
        else:
            observations.append(item)
    interventions = []
    for item in model.interventions:
        if hasattr(item, "resolved_targets"):
            targets = tuple(
                (target[0], rename("channels" if target[0] == "channel" else "parameters", target[1]))
                if _is_sequence(target) and len(target) == 2 and target[0] in {"channel", "parameter"}
                else (("variable", rename("variables", target[1]))
                      if _is_sequence(target) and len(target) == 2 and target[0] == "variable" else target)
                for target in item.resolved_targets
            )
            interventions.append(replace(item, resolved_targets=targets))
        else:
            item_id = _object_id(item)
            interventions.append(
                replace(item, intervention_id=rename("interventions", item_id))
                if item_id is not None else item
            )

    return replace(
        model,
        blocks=blocks,
        port_bindings=tuple(_rename_binding(item, rename) for item in model.port_bindings),
        entities=entities,
        variables=variables,
        parameters=parameters,
        channels=tuple(channels),
        observations=tuple(observations),
        interventions=tuple(interventions),
        constraints=tuple(
            replace(item, id=rename("constraints", item.id, constraint_scope.get(item.id)))
            for item in model.constraints
        ),
        state_order=tuple(rename("variables", item, variable_scope.get(item)) for item in model.state_order),
        channel_order=tuple(rename("channels", item, channel_scope.get(item)) for item in model.channel_order),
    )


def _duplicate_values(values: Sequence[str]) -> set[str]:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for value in values:
        if value in seen:
            duplicates.add(value)
        seen.add(value)
    return duplicates


def _check_unique_ids(model: ModelSpec) -> None:
    for plural in sorted(set(_KINDS.values())):
        ids = [_object_id(item) for item in getattr(model, plural)]
        duplicates = _duplicate_values([item for item in ids if item is not None])
        if duplicates:
            _fail(
                f"/{plural}", "unique IDs after explicit renaming; same-name merging is forbidden",
                sorted(duplicates), code="E-REF-001",
                remedy="Rename every colliding declaration explicitly before composition.",
            )


def _port_parts(endpoint: Any) -> tuple[str, str]:
    if isinstance(endpoint, Mapping):
        block = endpoint.get("block", endpoint.get("block_id"))
        port = endpoint.get("port", endpoint.get("port_id"))
        if isinstance(block, str) and isinstance(port, str):
            return block, port
    if isinstance(endpoint, str) and ":" in endpoint:
        return tuple(endpoint.split(":", 1))  # type: ignore[return-value]
    if _is_sequence(endpoint) and len(endpoint) == 2 and all(isinstance(item, str) for item in endpoint):
        return endpoint[0], endpoint[1]
    _fail("/port_bindings", "an endpoint (block_id, port_id), 'block:port', or equivalent mapping", endpoint)


def _binding_parts(binding: Any) -> tuple[Any, Any]:
    if isinstance(binding, Mapping):
        left = next((binding[key] for key in ("from", "source", "left") if key in binding), None)
        right = next((binding[key] for key in ("to", "target", "right") if key in binding), None)
        if left is not None and right is not None:
            return left, right
    if _is_sequence(binding) and len(binding) == 2:
        return binding[0], binding[1]
    _fail("/port_bindings", "an explicit pair of port endpoints", binding)


def _resolve_port(model: ModelSpec, endpoint: Any) -> tuple[Mapping[str, Any], VariableSpec]:
    block_id, port_id = _port_parts(endpoint)
    blocks = {block.id: block for block in model.blocks}
    if block_id not in blocks:
        _fail("/port_bindings", "a declared block endpoint", block_id, code="E-REF-001")
    variables = {item.id: item for item in model.variables}
    for raw_port in blocks[block_id].ports:
        if isinstance(raw_port, str):
            port: Mapping[str, Any] = {"id": raw_port, "variable": raw_port}
        elif isinstance(raw_port, Mapping):
            port = raw_port
        else:
            continue
        if port.get("id", port.get("name")) != port_id:
            continue
        variable_id = port.get("variable", port.get("variable_id", port.get("ref")))
        if variable_id not in variables:
            _fail("/port_bindings", "a port resolving to a declared variable", variable_id, code="E-REF-001")
        variable = variables[variable_id]
        owner = port.get("owner", variable.owner)
        if owner != variable.owner:
            _fail("/port_bindings", "port owner equal to the variable's sole owner", {"port": owner, "variable": variable.owner})
        for field, expected in (("unit", variable.unit), ("axes", variable.axes), ("shape", variable.shape), ("domain", variable.domain)):
            if field not in port:
                continue
            supplied = tuple(port[field]) if field in {"axes", "shape"} else port[field]
            if supplied != expected:
                _fail("/port_bindings", f"port {field} matching its variable", {"port": port[field], "variable": expected})
        return port, variable
    _fail("/port_bindings", "a declared port on the specified block", endpoint, code="E-REF-001")


def _validate_port_bindings(model: ModelSpec) -> None:
    for index, binding in enumerate(model.port_bindings):
        left, right = _binding_parts(binding)
        _, left_variable = _resolve_port(model, left)
        _, right_variable = _resolve_port(model, right)
        if not compatible(left_variable.unit, right_variable.unit):
            _fail(f"/port_bindings/{index}", "dimensionally compatible port units", (left_variable.unit, right_variable.unit), code="E-UNIT-001")
        if left_variable.unit != right_variable.unit:
            converter = binding.get("converter", binding.get("conversion")) if isinstance(binding, Mapping) else None
            if converter is None:
                _fail(f"/port_bindings/{index}", "equal unit scales or an explicit converter", (left_variable.unit, right_variable.unit), code="E-UNIT-002")
        for field in ("axes", "shape", "domain"):
            if getattr(left_variable, field) != getattr(right_variable, field):
                _fail(f"/port_bindings/{index}", f"matching port {field}", (getattr(left_variable, field), getattr(right_variable, field)))


def _validate_contributions(model: ModelSpec) -> None:
    seen: dict[str, str] = {}
    for block in model.blocks:
        for contribution in block.contributions:
            contribution_id = contribution if isinstance(contribution, str) else (
                contribution.get("id") if isinstance(contribution, Mapping) else None
            )
            if contribution_id is None:
                _fail("/blocks", "string contribution IDs or mappings with explicit IDs", contribution)
            if contribution_id in seen:
                _fail("/blocks", "unique contribution IDs; shared/native terms are never guessed or duplicated", contribution_id, code="E-REF-001")
            seen[contribution_id] = block.id


def compose(
    blocks: Sequence[ModelSpec],
    port_bindings: Sequence[Any] = (),
    renames: Mapping[Any, Any] | None = None,
    on_conflict: str = "error",
) -> ModelSpec:
    """Compose complete models after explicit renaming, without mutating inputs.

    Conflict policy is deliberately fail-only in this first implementation:
    ``on_conflict='error'`` is the sole supported value.  Identical declarations
    with the same ID still conflict; equality is not evidence that two sources
    intended to share a declaration.
    """

    # Lifecycle precondition guard (constraint-system §3.5.1).  A ModelSpec does
    # not encode whether it was already validated, so guard from the earliest
    # state which permits composition; the guard is a pure precondition check and
    # changes no signature, digest, or existing diagnostic below.
    ensure_transition(LifecycleState.DECLARED, Action.COMPOSE)

    if on_conflict != "error":
        _fail("/on_conflict", "'error' (other conflict policies are not implemented)", on_conflict, code="E-CAP-001")
    sources = tuple(blocks)
    if not sources:
        _fail("/blocks", "at least one complete ModelSpec", sources)
    if any(isinstance(item, ModelBlock) for item in sources):
        _fail("/blocks", "complete ModelSpec blocks, not ID-only ModelBlock shells", "ModelBlock")
    if any(not isinstance(item, ModelSpec) for item in sources):
        _fail("/blocks", "only complete ModelSpec instances", [type(item).__name__ for item in sources])
    for index, source in enumerate(sources):
        report = validate_model(source)
        if not report.ok:
            raise ContractError(report)
    if any(source.blocks for source in sources) and not all(source.blocks for source in sources):
        _fail("/blocks", "either all sources declare ModelBlock ownership or none do", "mixed block declarations")

    original_sources = sources
    if not isinstance(renames or {}, Mapping):
        _fail("/renames", "a mapping", type(renames).__name__)
    rename_input = dict(renames or {})
    # Integer keys explicitly select a source, allowing two identical model
    # declarations to be renamed independently before the global merge.
    for source_index in tuple(rename_input):
        if not isinstance(source_index, int) or isinstance(source_index, bool):
            continue
        local = rename_input.pop(source_index)
        if not 0 <= source_index < len(sources) or not isinstance(local, Mapping):
            _fail("/renames", "an in-range integer source index and typed rename mapping", source_index)
        selected = sources[source_index]
        local_rules = _parse_renames(local, (selected,))
        updated = _renamed_model(selected, local_rules)
        local_report = validate_model(updated)
        if not local_report.ok:
            raise ContractError(local_report)
        sources = sources[:source_index] + (updated,) + sources[source_index + 1:]
    rules = _parse_renames(rename_input, sources)
    renamed = tuple(_renamed_model(source, rules) for source in sources)
    fields = (
        "blocks", "entities", "variables", "parameters", "channels", "observations",
        "interventions", "constraints",
    )
    merged = {name: tuple(item for source in renamed for item in getattr(source, name)) for name in fields}
    provenance = tuple(item for source in renamed for item in source.provenance)
    provenance += tuple(
        {
            "operation": "compose",
            "source_index": index,
            "source_model_digest": source.model_digest,
            "source_block_ids": tuple(block.id for block in source.blocks),
        }
        for index, source in enumerate(original_sources)
    )
    model = ModelSpec(
        **merged,
        port_bindings=tuple(item for source in renamed for item in source.port_bindings) + tuple(port_bindings),
        provenance=provenance,
        state_order=tuple(item for source in renamed for item in source.state_order),
        channel_order=tuple(item for source in renamed for item in source.channel_order),
    )
    _check_unique_ids(model)
    _validate_contributions(model)
    _validate_port_bindings(model)
    report = validate_model(model)
    if not report.ok:
        raise ContractError(report)
    return model


def add_constraint(model: ModelSpec, constraint: ConstraintSpec) -> ModelSpec:
    """Return a new model containing ``constraint``; never change hardness."""

    if not isinstance(model, ModelSpec) or not isinstance(constraint, ConstraintSpec):
        _fail("", "ModelSpec and ConstraintSpec", (type(model).__name__, type(constraint).__name__))
    if constraint.id in {item.id for item in model.constraints}:
        _fail("/constraints", "a unique constraint ID", constraint.id, code="E-REF-001")
    updated = replace(model, constraints=model.constraints + (constraint,))
    report = validate_model(updated)
    if not report.ok:
        raise ContractError(report)
    return updated


def bind_problem(
    model: ModelSpec,
    parameter_bindings: Mapping[str, Any],
    initial: InitialCondition,
    time_span: tuple[float, float],
    boundary: Any,
    inputs: Any,
    context: Any,
    scheduled_events: Sequence[Any],
    approximations: Sequence[Any],
    output_grid: Sequence[float],
) -> ProblemSpec:
    """Bind every problem-only field and validate both lifecycle levels."""

    # Lifecycle precondition guard (constraint-system §3.5.1): a ModelSpec type
    # does not record whether it was validated, so use the conservative
    # MODEL_VALIDATED state from which binding is legal.  The guard does not
    # change the validation reports or digests produced below.
    ensure_transition(LifecycleState.MODEL_VALIDATED, Action.BIND_PROBLEM)

    model_report = validate_model(model)
    if not model_report.ok:
        raise ContractError(model_report)
    problem = ProblemSpec(
        model=model,
        parameter_bindings=parameter_bindings,
        initial=initial,
        time_span=time_span,
        boundary=boundary,
        inputs=inputs,
        context=context,
        scheduled_events=tuple(scheduled_events),
        approximations=tuple(approximations),
        output_grid=tuple(output_grid),
    )
    report = validate_problem(problem)
    if not report.ok:
        raise ContractError(report)
    return problem


__all__ = ["add_constraint", "bind_problem", "compose"]
