"""Restricted structural-identifiability export. Never interpolates user names."""

from dataclasses import dataclass
from .crn_projection import project
from .rates import RateDAG
from .specs import stable_digest


@dataclass(frozen=True)
class Experiment:
    symbols: dict
    reverse: dict
    code: str
    unknown_initials: tuple
    digest: str


def export(model, outputs, groups=None):
    """Outputs map labels to (state, optional gain). Every input is a known generic function."""
    p = project(model)
    groups = {} if groups is None else dict(groups)
    params = {k.id: k for k in model.parameters}
    if (
        not outputs
        or any(
            v.domain not in ("nonnegative", "positive", "real", "continuous")
            for v in model.variables
        )
        or any(type(v) is not tuple or len(v) != 2 for v in outputs.values())
        or len(params) != len(model.parameters)
        or not groups.keys() <= params.keys()
        or any(not isinstance(g, str) or not g for g in groups.values())
        or model.constraints
        or model.interventions
        or model.blocks
        or model.port_bindings
        or model.observations
        or any(k.context_dependence is not None for k in params.values())
    ):
        raise ValueError("unsupported declarations or empty observation")
    syms = {("state", x): f"s{i}" for i, x in enumerate(p.states)}
    shared = {}
    for i, (k, param) in enumerate(params.items()):
        name = f"p{i}"
        if k in groups:
            name, unit, domain, bounds = shared.setdefault(
                groups[k], (name, param.unit, param.domain, param.bounds)
            )
            if (unit, domain, bounds) != (param.unit, param.domain, param.bounds):
                raise ValueError("incompatible shared parameters")
        syms["parameter", k] = name

    def ref(kind, k):
        if (kind, k) not in syms:
            raise ValueError("unbound " + kind)
        return syms[kind, k] + ("(t)" if kind != "parameter" else "")

    def flux(r):
        dag = r.rate_dag
        if r.delay is not None or not isinstance(dag, RateDAG):
            raise ValueError("delay or missing operator")
        nodes = {a.id: a for a in dag.nodes}
        used = set()

        def term(key):
            a = nodes[key]
            used.add(key)
            d = a.params
            if a.op in ("state", "input", "parameter"):
                if a.op == "input":
                    syms.setdefault(("input", d["name"]), f"u{len(syms)}")
                if a.op == "state" and d.get("domain") == "count":
                    raise ValueError("count state")
                return ref(a.op, d["name"])
            if a.op in ("mul", "add"):
                return (
                    "("
                    + ("*" if a.op == "mul" else "+").join(
                        term(k) for k in a.dependencies
                    )
                    + ")"
                )
            if a.op == "mass_action" and d["form"] == "power_law":
                return (
                    "("
                    + "*".join(
                        [ref("parameter", d["rate_constant"])]
                        + [f"{term(k)}^{int(v)}" for k, v in d["reactants"].items()]
                    )
                    + ")"
                )
            raise ValueError("unsupported rate " + a.op)

        result = term(dag.output)
        if used != set(nodes):
            raise ValueError("unused rate nodes")
        return result

    channels = {r.id: r for r in model.channels}
    rates = [flux(channels[r]) for r in p.channels]
    eq = []
    for x, row in zip(p.states, p.net, strict=True):
        rhs = (
            " + ".join(f"({c})*{r}" for c, r in zip(row, rates, strict=True) if c)
            or "0"
        )
        eq.append(syms["state", x] + "'(t) = " + rhs)
    for i, (label, (x, g)) in enumerate(outputs.items()):
        if type(label) is not str or not label:
            raise ValueError("invalid label")
        syms["output", label] = f"y{i}"
        eq.append(
            f"y{i}(t) = "
            + ("" if g is None else ref("parameter", g) + "*")
            + ref("state", x)
        )
    code = "@ODEmodel(\n  " + ",\n  ".join(eq) + "\n)"
    reverse = {}
    for key, val in syms.items():
        reverse[val] = reverse.get(val, ()) + (key,)
    return Experiment(
        syms,
        reverse,
        code,
        p.states,
        stable_digest((model.model_digest, code, reverse)),
    )
