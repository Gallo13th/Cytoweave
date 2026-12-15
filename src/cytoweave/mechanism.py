"""Versioned, model-bound policy for explicit synthetic reaction simulations.

Only pure data is accepted. Review metadata is not an executable extension or
an authorization. Absence preserves historical replay, never certification.
"""

from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from graphlib import CycleError, TopologicalSorter
import re

from .errors import contract_error
from .rates import RateDAG, RateNode, _declared_variables
from .specs import ModelSpec, ObservationKernel, ProblemSpec, ReactionSpec, validate_problem

KEY = "mechanism_policy"
PATH = "/provenance/mechanism_policy"
_EXTERNAL = frozenset({"representation", "initial", "solver"})
_PROTECTED = frozenset({"dynamics", "parameter", "observation"})


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _fields(record, fields, path):
    _require(isinstance(record, Mapping) and set(record) == fields,
             f"{path} requires exactly {sorted(fields)}")


def _names(values, path):
    _require(isinstance(values, (tuple, list))
             and all(type(v) is str and v.strip() for v in values)
             and len(set(values)) == len(values), f"{path} requires unique nonempty names")
    return set(values)


def _review(record, path):
    flags = {"baseline_failed", "independent_pass", "hard_pass"}
    _fields(record, flags | {"weights_digest", "benchmark_digest"}, path)
    for key in sorted(flags):
        _require(record[key] is True, f"{path}/{key} must be true")
    for key in ("weights_digest", "benchmark_digest"):
        value = record[key]
        _require(type(value) is str and re.fullmatch("[0-9a-f]{64}", value),
                 f"{path}/{key} requires a SHA-256 digest")


def _components(policy):
    _fields(policy, {"version", "components", "capabilities", "claims"}, KEY)
    _require(policy["version"] == "1", "unsupported mechanism policy version")
    _require(_names(policy["capabilities"], "capabilities") == {"simulate"},
             "v1 permits only simulate")
    _require(_names(policy["claims"], "claims") == {"synthetic_simulation"},
             "v1 permits only synthetic_simulation")
    items = policy["components"]
    _require(isinstance(items, (list, tuple)) and items, "components must be a nonempty sequence")
    graph, roles, neural = {}, {}, set()
    for i, item in enumerate(items):
        path = f"components/{i}"
        _require(isinstance(item, Mapping), f"{path} must be a mapping")
        frozen = item.get("kind") == "frozen_nn"
        fields = {"id", "role", "kind", "source", "depends_on"}
        _fields(item, fields | ({"review"} if frozen else set()), path)
        name, role = item["id"], item["role"]
        _require(type(name) is str and name.strip() and name not in graph,
                 f"{path}/id must be nonempty and unique")
        _require(type(role) is str and role in _EXTERNAL | _PROTECTED, f"{path}/role unknown")
        _require(type(item["source"]) is str and item["source"].strip(), f"{path}/source missing")
        if frozen:
            _require(role in _EXTERNAL, f"{path} forbidden neural role")
            _review(item["review"], path + "/review")
            neural.add(name)
        else:
            _require(item["kind"] == "explicit", f"{path}/kind must be explicit or frozen_nn")
        roles[name] = role
        graph[name] = _names(item["depends_on"], path + "/depends_on")
    for name, deps in graph.items():
        _require(deps <= graph.keys(), f"{name} has undeclared dependencies")
    try:
        for name in TopologicalSorter(graph).static_order():
            if graph[name] & neural:
                neural.add(name)
            _require(name not in neural or roles[name] not in _PROTECTED,
                     f"{name} depends on a neural component")
    except CycleError as exc:
        raise ValueError("component dependency cycle") from exc
    _require(not neural, "frozen_nn requires independent review verification unavailable in v1")
    return roles, graph


def _check_model(model, policy):
    roles, graph = _components(policy)
    _require(model.channels and all(type(c) is ReactionSpec for c in model.channels),
             "v1 requires explicit reaction channels")
    _require(all(type(o) is ObservationKernel for o in model.observations),
             "v1 accepts only observation kernels")
    for role, items in (("dynamics", model.channels), ("parameter", model.parameters),
                        ("observation", model.observations)):
        ids = _names(tuple(getattr(item, "id", None) for item in items), role)
        _require(ids == {k for k, v in roles.items() if v == role}, f"{role} IDs differ from model")
    for channel in model.channels:
        dag = channel.rate_dag
        _require(type(dag) is RateDAG and all(type(n) is RateNode for n in dag.nodes),
                 f"{channel.id} requires a typed RateDAG")
        variables = _declared_variables(dag)
        _require(not variables["input"] and not any(n.op == "context" for n in dag.nodes),
                 f"{channel.id} external rate input unsupported in v1")
        _require(variables["state"] <= set(model.state_order),
                 f"{channel.id} rate references an undeclared state")
        refs = variables["parameter"]
        _require(refs == graph[channel.id] and all(roles[k] == "parameter" for k in refs),
                 f"{channel.id} dependencies differ from rate parameters")


def check_data(value) -> None:
    """Callable dataclasses may be JSON-serializable but remain executable."""
    pending = [value]
    seen = set()
    while pending:
        item = pending.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        _require(not callable(item), "callbacks are not allowed in a mechanism declaration")
        if isinstance(item, Mapping):
            pending.extend(item.values())
        elif isinstance(item, (tuple, list)):
            pending.extend(item)
        elif is_dataclass(item):
            pending.extend(getattr(item, f.name) for f in fields(item))


def declared(model):
    if not isinstance(model, ModelSpec):
        return False
    if isinstance(model.provenance, Mapping):
        return KEY in model.provenance
    return isinstance(model.provenance, (tuple, list)) and any(
        isinstance(item, Mapping) and KEY in item for item in model.provenance
    )


def check_model(model):
    if isinstance(model.provenance, Mapping) and KEY in model.provenance:
        raise ValueError("policy must be an item of the provenance sequence")
    if not declared(model):
        return
    records = [item for item in model.provenance if isinstance(item, Mapping) and KEY in item]
    _require(len(records) == 1, "expected one model-wide mechanism policy")
    _fields(records[0], {KEY}, "policy record")
    _check_model(model, records[0][KEY])


def require_simulation(problem: ProblemSpec) -> None:
    """Require an explicit v1 declaration before making a model-bound claim."""
    validate_problem(problem).raise_on_error()
    if not declared(problem.model):
        raise contract_error("E-CLAIM-001", PATH, "declared mechanism policy", "legacy replay")


def declare_explicit_simulation(problem: ProblemSpec, *, sources: Mapping[str, str]) -> ProblemSpec:
    """Create a new v1 declaration using caller-supplied sources for each ID.

    Does not infer evidence from an old digest or upgrade a fitted model.
    Existing policies must be reviewed separately, never silently replaced.
    """
    validate_problem(problem).raise_on_error()
    model = problem.model
    if (declared(model) or not isinstance(sources, Mapping)
            or not all(type(c) is ReactionSpec and type(c.rate_dag) is RateDAG for c in model.channels)
            or not all(type(o) is ObservationKernel for o in model.observations)):
        raise contract_error("E-CLAIM-001", PATH, "unmarked explicit reaction model and sources",
                             "unsupported declaration")
    components = []
    for role, items in (("dynamics", model.channels), ("parameter", model.parameters),
                        ("observation", model.observations)):
        for item in items:
            deps = sorted(_declared_variables(item.rate_dag)["parameter"]) if role == "dynamics" else []
            components.append(dict(id=item.id, role=role, source=sources.get(item.id),
                                   kind="explicit", depends_on=deps))
    if set(sources) != {item["id"] for item in components}:
        raise contract_error("E-CLAIM-001", PATH, "one source per component", "source ID mismatch")
    policy = dict(version="1", components=components, capabilities=["simulate"],
                  claims=["synthetic_simulation"])
    result = problem.updated(model=model.updated(provenance=(*model.provenance, {KEY: policy})))
    require_simulation(result)
    return result
