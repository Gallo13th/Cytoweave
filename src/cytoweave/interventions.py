"""Stage-discriminated AIVC interventions.

Structure directives create a new ModelSpec before problem binding; override
directives create a revalidated ProblemSpec without changing its model; event
helpers only create immutable schedules.  There is intentionally no simulate
entry point here and no path which silently executes an event on an unsupported
backend.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import fields, is_dataclass
from functools import partial
import math
import numbers
from typing import Any

import numpy as np

from .errors import ContractError, FrozenMap, contract_fail
from .lifecycle_state import Action, LifecycleState, ensure_transition
from .rates import RateDAG, constant, scale
from .specs import (
    DAEInitial,
    DirectiveStage,
    InterventionDirective,
    JointInitial,
    ModelSpec,
    ObservationKernel,
    ObservationSpec,
    ParameterSpec,
    ProblemSpec,
    ReactionSpec,
    ScheduledEvent,
    StateInitial,
    VariableSpec,
    stable_digest,
    validate_model,
    validate_problem,
)
from .units import UnitParseError, compatible, parse_unit


_OBSERVATION_TARGET_KINDS = frozenset({"observation", "observed", "observed_variable", "observation_value"})
_TARGET_ONLY_KINDS = frozenset({"target_only", "entity", "gene", "protein", "transcript"})
_REACTION_TARGET_KINDS = frozenset({"reaction", "channel", "reaction_channel"})


_fail = partial(contract_fail, stage="compile")


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _digestable(value: Any) -> Any:
    """Local fallback for the pre-existing specs/RateDAG codec gap."""

    if isinstance(value, RateDAG):
        return {"__type__": "RateDAG", **_plain(value.to_dict())}
    if is_dataclass(value) and not isinstance(value, type):
        return {
            "__type__": type(value).__name__,
            **{item.name: _digestable(getattr(value, item.name)) for item in fields(value)},
        }
    if isinstance(value, Mapping):
        return {key: _digestable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_digestable(item) for item in value]
    return value


def _model_digest(model: ModelSpec) -> str:
    try:
        return model.model_digest
    except ContractError as exc:
        if not any(isinstance(channel, ReactionSpec) and isinstance(channel.rate_dag, RateDAG) for channel in model.channels):
            raise
        # specs.py currently accepts only JSON-like operator objects in its
        # generic digest codec.  Preserve an auditable parent digest even when
        # an input model already contains a RateDAG; no global codec is patched.
        return stable_digest(_digestable(model))


def _target(target: Any) -> tuple[str | None, str, Any]:
    if isinstance(target, str):
        return None, target, target
    if isinstance(target, Mapping):
        identifier = target.get("id", target.get("target_id"))
        kind = target.get("kind", target.get("type", target.get("semantic_level")))
        if isinstance(identifier, str) and identifier:
            return (str(kind) if kind is not None else None), identifier, target
    if isinstance(target, Sequence) and not isinstance(target, (str, bytes)) and len(target) == 2:
        kind, identifier = target
        if isinstance(identifier, str) and identifier:
            return (str(kind) if kind is not None else None), identifier, target
    _fail("E-INT-001", "/directive/resolved_targets", "a mapped (kind,id) target or unambiguous ID", target)


def _targets(directive: InterventionDirective) -> tuple[tuple[str | None, str, Any], ...]:
    if not isinstance(directive, InterventionDirective):
        _fail("E-SCHEMA-001", "/directive", "InterventionDirective", type(directive).__name__)
    if not directive.resolved_targets:
        _fail("E-INT-001", "/directive/resolved_targets", "at least one explicitly mapped target", ())
    result = tuple(_target(item) for item in directive.resolved_targets)
    for kind, identifier, raw in result:
        semantic = raw.get("semantic_level") if isinstance(raw, Mapping) else None
        if kind in _TARGET_ONLY_KINDS or semantic == "target_only":
            _fail(
                "E-INT-001",
                "/directive/resolved_targets",
                "a channel/parameter/state/input mapping, not target_only",
                raw,
                remedy="Resolve the intervention mechanism to an explicit writable declaration first.",
            )
        if kind in _OBSERVATION_TARGET_KINDS or isinstance(raw, (ObservationKernel, ObservationSpec)):
            _fail("E-INT-001", "/directive/resolved_targets", "observations are never writable targets", raw)
        if not identifier:
            _fail("E-INT-001", "/directive/resolved_targets", "a non-empty resolved target ID", identifier)
    identifiers = [identifier for _, identifier, _ in result]
    if len(set(identifiers)) != len(identifiers):
        _fail("E-INT-002", "/directive/resolved_targets", "unique targets without silent repeated writes", identifiers)
    return result


def _finite_number(value: Any, path: str) -> float:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(float(value)):
        _fail("E-NUM-001", path, "a finite real scalar", value)
    return float(value)


def _as_rate_dag(value: Any) -> RateDAG:
    if isinstance(value, RateDAG):
        return value
    if isinstance(value, Mapping):
        try:
            return RateDAG.from_dict(_plain(value))
        except (KeyError, TypeError, ValueError, ContractError) as exc:
            _fail("E-SCHEMA-001", "/reaction/rate_dag", "a serializable pure-data RateDAG", value, remedy=str(exc))
    _fail(
        "E-CAP-001",
        "/reaction/rate_dag",
        "RateDAG or its pure-data serialized mapping; registered opaque operators cannot be structurally rewritten",
        type(value).__name__,
    )


def _unique_node_id(dag: RateDAG, prefix: str) -> str:
    candidate = prefix
    suffix = 0
    while candidate in dag.node_ids:
        suffix += 1
        candidate = f"{prefix}_{suffix}"
    return candidate


def _zero_dag(source: RateDAG, channel_id: str) -> RateDAG:
    node_id = _unique_node_id(source, f"__aivc_zero_{channel_id}")
    zero = constant(node_id, 0.0, unit=source.output_node.unit or "1/time")
    metadata = dict(_plain(source.metadata))
    metadata["structural_intervention"] = {
        "operator": "zero_channel",
        "channel_id": channel_id,
        "parent_rate_digest": source.digest,
        "source_output": source.output,
    }
    return RateDAG(source.nodes + (zero,), node_id, metadata)


def _scale_dag(source: RateDAG, channel_id: str, factor: float) -> RateDAG:
    node_id = _unique_node_id(source, f"__aivc_scale_{channel_id}")
    scaled = scale(node_id, source.output, factor, unit=source.output_node.unit)
    metadata = dict(_plain(source.metadata))
    metadata["structural_intervention"] = {
        "operator": "scale_rate",
        "channel_id": channel_id,
        "factor": factor,
        "parent_rate_digest": source.digest,
        "source_output": source.output,
    }
    return RateDAG(source.nodes + (scaled,), node_id, metadata)


def apply_structural_intervention(model: ModelSpec, directive: InterventionDirective) -> ModelSpec:
    """Apply mapped reaction-channel zeroing/scaling to a new ModelSpec only."""

    if not isinstance(model, ModelSpec):
        _fail("E-SCHEMA-001", "/model", "ModelSpec", type(model).__name__)
    # Lifecycle precondition guard (constraint-system §3.5.1): structure
    # directives act on model declarations before binding.  A ModelSpec type
    # does not record its validation state, so use the conservative
    # MODEL_VALIDATED state; the guard changes neither the returned digests nor
    # the diagnostics below.
    ensure_transition(LifecycleState.MODEL_VALIDATED, Action.APPLY_STRUCTURE)
    targets = _targets(directive)
    if directive.stage is not DirectiveStage.STRUCTURE:
        _fail("E-INT-001", "/directive/stage", "structure before problem binding", directive.stage)
    if directive.operator not in {"set_zero", "zero_channel", "scale_rate", "scale"}:
        _fail("E-CAP-001", "/directive/operator", "set_zero/zero_channel or scale_rate/scale", directive.operator)

    reactions = {item.id: item for item in model.channels if isinstance(item, ReactionSpec)}
    resolved: list[ReactionSpec] = []
    for kind, identifier, raw in targets:
        if kind is not None and kind not in _REACTION_TARGET_KINDS:
            _fail("E-INT-001", "/directive/resolved_targets", "mapped ReactionSpec targets", raw)
        reaction = reactions.get(identifier)
        if reaction is None:
            _fail("E-INT-001", "/directive/resolved_targets", "an existing mapped ReactionSpec", identifier)
        resolved.append(reaction)

    factor = None
    if directive.operator in {"scale_rate", "scale"}:
        factor = _finite_number(directive.value, "/directive/value")
        if factor < 0:
            _fail("E-STATE-001", "/directive/value", "a non-negative propensity scale", factor)
        if directive.unit is not None:
            try:
                if not parse_unit(directive.unit).is_dimensionless:
                    _fail("E-UNIT-001", "/directive/unit", "a dimensionless scale", directive.unit)
            except (UnitParseError, TypeError, ValueError) as exc:
                _fail("E-UNIT-001", "/directive/unit", "a recognised dimensionless unit", directive.unit, remedy=str(exc))

    parent_digest = _model_digest(model)
    replacements: dict[str, ReactionSpec] = {}
    changes = []
    for reaction in resolved:
        source = _as_rate_dag(reaction.rate_dag)
        updated_dag = _zero_dag(source, reaction.id) if factor is None else _scale_dag(source, reaction.id, factor)
        replacements[reaction.id] = reaction.updated(rate_dag=updated_dag)
        changes.append(
            {
                "channel_id": reaction.id,
                "operator": "zero_channel" if factor is None else "scale_rate",
                "factor": factor,
                "parent_rate_digest": source.digest,
                "rate_digest": updated_dag.digest,
            }
        )
    channels = tuple(replacements.get(item.id, item) for item in model.channels)
    provenance_record = {
        "kind": "structural_intervention",
        "spec_ref": directive.spec_ref,
        "parent_model_digest": parent_digest,
        "changes": changes,
    }
    updated = model.updated(channels=channels, provenance=model.provenance + (provenance_record,))
    validate_model(updated).raise_on_error()
    return updated


def _single_target(directive: InterventionDirective, expected_kinds: set[str]) -> tuple[str | None, str, Any]:
    targets = _targets(directive)
    if len(targets) != 1:
        _fail("E-INT-002", "/directive/resolved_targets", "exactly one target for a single-value override", targets)
    kind, identifier, raw = targets[0]
    if kind is not None and kind not in expected_kinds:
        _fail("E-INT-001", "/directive/resolved_targets", f"target kind in {sorted(expected_kinds)}", raw)
    return kind, identifier, raw


def _check_unit(unit: str | None, expected_unit: str, path: str) -> None:
    if unit is None:
        return
    try:
        if not compatible(unit, expected_unit):
            _fail("E-UNIT-001", path, expected_unit, unit, stage="problem")
    except (UnitParseError, TypeError, ValueError) as exc:
        _fail("E-UNIT-001", path, "a recognised compatible unit", unit, stage="problem", remedy=str(exc))


def _override_parameter(problem: ProblemSpec, directive: InterventionDirective) -> ProblemSpec:
    _, identifier, _ = _single_target(directive, {"parameter"})
    parameters = {item.id: item for item in problem.model.parameters if isinstance(item, ParameterSpec)}
    parameter = parameters.get(identifier)
    if parameter is None:
        _fail("E-INT-001", "/directive/resolved_targets", "a declared ParameterSpec", identifier, stage="problem")
    _check_unit(directive.unit, parameter.unit, "/directive/unit")
    bindings = dict(problem.parameter_bindings)
    previous = bindings.get(identifier)
    if directive.unit is not None:
        bindings[identifier] = {"value": directive.value, "unit": directive.unit}
    elif isinstance(previous, Mapping) and "value" in previous and previous.get("unit") is not None:
        bindings[identifier] = {"value": directive.value, "unit": previous["unit"]}
    else:
        bindings[identifier] = directive.value
    return problem.updated(parameter_bindings=bindings)


def _replace_state_value(
    initial: StateInitial | DAEInitial,
    labels: Sequence[str],
    identifier: str,
    value: Any,
) -> StateInitial | DAEInitial:
    if identifier not in labels:
        _fail("E-INT-001", "/directive/resolved_targets", "a dynamic state in the fixed state order", identifier, stage="problem")
    old = initial.x0
    if isinstance(old, Mapping):
        values = dict(old)
        if identifier not in values:
            _fail("E-SCHEMA-001", "/problem/initial/x0", "an existing explicitly labelled initial value", identifier, stage="problem")
        values[identifier] = value
    elif isinstance(old, Sequence) and not isinstance(old, (str, bytes)):
        values = list(old)
        values[labels.index(identifier)] = value
    else:
        _fail("E-SCHEMA-001", "/problem/initial/x0", "a label mapping or fixed-order sequence", old, stage="problem")
    return initial.updated(x0=values)


def _override_initial(problem: ProblemSpec, directive: InterventionDirective) -> ProblemSpec:
    _, identifier, _ = _single_target(directive, {"variable", "state"})
    variables = {item.id: item for item in problem.model.variables if isinstance(item, VariableSpec)}
    variable = variables.get(identifier)
    if variable is None or identifier not in problem.model.state_order:
        _fail("E-INT-001", "/directive/resolved_targets", "a declared writable dynamic state", identifier, stage="problem")
    _check_unit(directive.unit, variable.unit, "/directive/unit")
    initial = problem.initial
    if isinstance(initial, (StateInitial, DAEInitial)):
        updated = _replace_state_value(initial, problem.model.state_order, identifier, directive.value)
    elif isinstance(initial, JointInitial):
        owners = [block for block in problem.model.blocks if identifier in block.variables]
        if len(owners) != 1:
            _fail("E-INT-001", "/directive/resolved_targets", "exactly one owning initial-condition block", identifier, stage="problem")
        block = owners[0]
        component = initial.components.get(block.id)
        if not isinstance(component, (StateInitial, DAEInitial)):
            _fail("E-CAP-001", "/problem/initial/components", "StateInitial/DAEInitial for set_initial; history needs an explicit event-aware override", component, stage="problem")
        labels = tuple(ref for ref in block.variables if ref in problem.model.state_order)
        components = dict(initial.components)
        components[block.id] = _replace_state_value(component, labels, identifier, directive.value)
        updated = initial.updated(components=components)
    else:
        _fail("E-CAP-001", "/problem/initial", "StateInitial, DAEInitial, or JointInitial point-state components", type(initial).__name__, stage="problem")
    return problem.updated(initial=updated)


def _override_input(problem: ProblemSpec, directive: InterventionDirective) -> ProblemSpec:
    _, identifier, _ = _single_target(directive, {"input"})
    if not isinstance(problem.inputs, Mapping):
        _fail("E-SCHEMA-001", "/problem/inputs", "an immutable input mapping", problem.inputs, stage="problem")
    inputs = dict(problem.inputs)
    inputs[identifier] = (
        {"value": directive.value, "unit": directive.unit}
        if directive.unit is not None
        else directive.value
    )
    return problem.updated(inputs=inputs)


def apply_problem_override(problem: ProblemSpec, directive: InterventionDirective) -> ProblemSpec:
    """Apply exactly one typed problem override and revalidate the new problem."""

    if not isinstance(problem, ProblemSpec):
        _fail("E-SCHEMA-001", "/problem", "ProblemSpec", type(problem).__name__, stage="problem")
    # Lifecycle precondition guard (constraint-system §3.5.1): overrides act on a
    # bound ProblemSpec before compilation.  The ProblemSpec type does not
    # distinguish BOUND from OVERRIDE_APPLIED, so guard from the conservative
    # BOUND state (repeated overrides stay legal through the table's
    # OVERRIDE_APPLIED self-loop).  No digest or diagnostic semantics change.
    ensure_transition(LifecycleState.BOUND, Action.APPLY_OVERRIDE)
    _targets(directive)
    if directive.stage is not DirectiveStage.OVERRIDE:
        _fail(
            "E-INT-001",
            "/directive/stage",
            "override; structure directives must be applied to ModelSpec before binding",
            directive.stage,
            stage="problem",
        )
    if directive.operator == "set_param":
        updated = _override_parameter(problem, directive)
    elif directive.operator == "set_initial":
        updated = _override_initial(problem, directive)
    elif directive.operator == "set_input":
        updated = _override_input(problem, directive)
    else:
        _fail("E-CAP-001", "/directive/operator", "set_param, set_initial, or set_input", directive.operator, stage="problem")
    if updated.model is not problem.model or updated.model_digest != problem.model_digest:
        raise AssertionError("problem override violated model immutability")
    if updated.problem_digest == problem.problem_digest:
        _fail("E-INT-002", "/directive", "a substantive override with a changed problem_digest", "no-op", stage="problem")
    validate_problem(updated).raise_on_error()
    return updated


def scheduled_event(
    directive: InterventionDirective,
    *,
    time: float | None = None,
    order: int | None = None,
) -> ScheduledEvent:
    """Construct a stage=event schedule entry; never execute it here."""

    _targets(directive)
    if directive.stage is not DirectiveStage.EVENT:
        _fail("E-INT-001", "/directive/stage", "event", directive.stage)
    event_time = directive.time if time is None else time
    event_order = directive.order if order is None else order
    if directive.time is not None and time is not None and directive.time != time:
        _fail("E-EVENT-001", "/time", "time equal to directive.time", time)
    if directive.order is not None and order is not None and directive.order != order:
        _fail("E-EVENT-001", "/order", "order equal to directive.order", order)
    if event_time is None:
        _fail("E-TIME-001", "/time", "an explicit finite event time", None)
    event_time = _finite_number(event_time, "/time")
    if isinstance(event_order, bool) or not isinstance(event_order, numbers.Integral):
        _fail("E-EVENT-001", "/order", "an explicit integer event order", event_order)
    return ScheduledEvent(directive, time=event_time, order=int(event_order))


__all__ = [
    "apply_problem_override",
    "apply_structural_intervention",
    "scheduled_event",
]
