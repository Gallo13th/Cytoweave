"""Generate exact Julia syntax from a restricted native input model."""

from dataclasses import replace
from cytoweave.rates import RateDAG, parameter, input, mul, state
from cytoweave.specs import EntitySpec, ReactionSpec
from cytoweave.symbolic import export
from .exchange_native import build_model


def forced():
    m = build_model()
    k = m.parameters[0]
    params = (k, replace(k, id="gain", unit="1"), replace(k, id="loss"))
    source = RateDAG(
        (input("dose"), parameter("gain"), mul("rate", "dose", "gain")), "rate"
    )
    sink = RateDAG((state("B"), parameter("loss"), mul("rate", "loss", "B")), "rate")
    return replace(
        m,
        entities=(EntitySpec("cell", "cell_type"),),
        parameters=params,
        channels=m.channels
        + (
            ReactionSpec("inflow", {}, {"A": 1}, source),
            ReactionSpec("sink", {"B": 1}, {}, sink),
        ),
        channel_order=("convert", "inflow", "sink"),
    )


def script():
    e = export(
        forced(),
        {"A_amount": ("A", None), "B_amount": ("B", None)},
        {"k": "shared", "loss": "shared"},
    )
    return f"""using StructuralIdentifiability, Random
Random.seed!(20261222)
model = {e.code}
r = assess_identifiability(model; prob_threshold=0.999)
println(r)
@assert length(r)==4 && all(==(:globally),values(r))
"""


if __name__ == "__main__":
    print(script())
