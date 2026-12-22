"""Print an inspectable model, network, kernel transcript and two gate decisions."""

import json
import os
from dataclasses import asdict, replace

from cytoweave.claims import validate_structural_claim
from cytoweave.crn_evidence import applicable, evaluate, prove
from cytoweave.crn_lean import generate
from cytoweave.crn_projection import project
from cytoweave.rates import RateDAG, mass_action, state
from cytoweave.serialization import encode_declaration
from cytoweave.specs import (
    EntitySpec,
    ModelSpec,
    ParameterSpec,
    ReactionSpec,
    VariableSpec,
)


def run(root):
    model = ModelSpec(
        entities=(EntitySpec("cell", "cell_type"),),
        variables=tuple(
            VariableSpec(x, "cell", "state", "core", (), (), "mole", "nonnegative")
            for x in ("A", "B")
        ),
        parameters=(ParameterSpec("k", "1/s", "positive", bounds=(0.01, 2.0)),),
        state_order=("A", "B"),
        channel_order=("forward", "reverse"),
        channels=tuple(
            ReactionSpec(
                r, {a: 1}, {b: 1}, mass_action("flux", {a: 1}, "k", form="power_law")
            )
            for r, a, b in (("forward", "A", "B"), ("reverse", "B", "A"))
        ),
    )
    p = project(model)
    values = evaluate(model, root)
    name = "weakly_reversible"
    record = prove(model, name, True, root)
    gate = validate_structural_claim(model, record, name, True, root)
    altered = replace(
        model,
        channels=(
            replace(model.channels[0], rate_dag=RateDAG((state("A"),), "A")),
            model.channels[1],
        ),
    )
    blocked = validate_structural_claim(altered, record, "global_stability", True, root)
    if not (
        gate.ok
        and values["weaklyReversible"]
        and values["deficiency"] == 0
        and p.network() == project(altered).network()
        and not applicable(altered)
        and not blocked.ok
        and p.model_digest != altered.model_digest
    ):
        raise RuntimeError("structural replay or scope check failed")
    return {
        "model": json.loads(encode_declaration(model)),
        "network": p.network(),
        "net": p.net,
        "values": values,
        "lean": generate(p, name, True)[0],
        "record": asdict(record),
        "cache_key": record.cache_key,
        "structural_gate": gate.to_dict(),
        "altered_model": json.loads(encode_declaration(altered)),
        "unsupported_dynamics": blocked.to_dict(),
    }


if __name__ == "__main__":
    print(json.dumps(run(os.environ["CRNT_LEAN_PATH"]), indent=2))
