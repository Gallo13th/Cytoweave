from dataclasses import replace
import pytest

pytest.importorskip("libsbml")
pytest.importorskip("petab.v1")
from cytoweave.petab_bundle import export_bundle, import_bundle
from cytoweave.specs import (
    ObservationKernel,
    EntitySpec,
    ProblemSpec,
    StateInitial,
    InterventionDirective,
    ScheduledEvent,
    ReactionSpec,
)
from cytoweave.rates import mass_action
from tools.verify.exchange_native import build_model


def case():
    m = build_model()
    obs = ObservationKernel(
        "obsB",
        ("B",),
        (),
        "mole",
        "real",
        "identity",
        {"family": "normal", "sigma": 0.1},
        (),
    )
    rs = tuple(
        ReactionSpec(
            i,
            {x: 1},
            {y: 1},
            mass_action("flux", {x: 1}, "k", form="power_law"),
            compartment="cell",
        )
        for i, x, y in [("forward", "A", "B"), ("reverse", "B", "A")]
    )
    m = replace(
        m,
        channels=rs,
        channel_order=("forward", "reverse"),
        entities=(EntitySpec("cell", "cell_type"),),
        observations=(obs,),
    )
    event = ScheduledEvent(
        InterventionDirective(
            "event", "pulse", (("variable", "A"),), "set", 3.0, "mole", 1.0, 0
        )
    )
    return ProblemSpec(
        m,
        {"k": 0.25},
        StateInitial({"A": 2.0, "B": 0.0}),
        (0.0, 2.0),
        {},
        {},
        {},
        (event,),
        (),
        (0.0, 1.0, 2.0),
    )


rows = (("obsB", 0.0, 0.0), ("obsB", 1.0, None), ("obsB", 2.0, 0.9), ("obsB", 2.0, 1.0))


def test_shared_and_missing(tmp_path):
    p = case()
    path = tmp_path / "bundle"
    d = export_bundle(p, rows, path)
    q, rs = import_bundle(path, d)
    assert p.problem_digest == q.problem_digest and rows == rs
    assert (path / "measurements.tsv").read_text().count("obsB") == 3
    for f in d:
        original = (path / f).read_bytes()
        (path / f).write_bytes(original + b" ")
        with pytest.raises(ValueError):
            import_bundle(path, d)
        (path / f).write_bytes(original)


def test_reject(tmp_path):
    p = case()
    for q in [
        replace(p, context={"T": 300}),
        replace(
            p,
            model=replace(
                p.model,
                observations=(
                    replace(
                        p.model.observations[0], likelihood_ref={"family": "poisson"}
                    ),
                ),
            ),
        ),
    ]:
        with pytest.raises(ValueError):
            export_bundle(q, rows, tmp_path / "bad")
    for r in [(("obsB", 0.0, None),), (("obsB", 2.0, float("inf")),)]:
        with pytest.raises(ValueError):
            export_bundle(p, r, tmp_path / "bad")


def test_piecewise_exact_solution(tmp_path):
    import libsbml
    import math
    import numpy as np
    from scipy.integrate import solve_ivp
    from cytoweave.reaction import reaction_drift

    folder = tmp_path / "events"
    p = case()
    q, _ = import_bundle(folder, export_bundle(p, rows, folder))
    doc = libsbml.readSBML(str(folder / "model.xml"))
    m = doc.getModel()
    e = m.getEvent(0)
    assert e.getEventAssignment(0).getVariable() == "A"
    t = e.getTrigger().getMath().getChild(1).getValue()
    k = m.getParameter("k").getValue()
    numeric = exact = np.array([m.getSpecies(x).getInitialAmount() for x in ("A", "B")])
    for a, b in [(0, t), (t, 2)]:
        if a == t:
            numeric[0] = q.scheduled_events[0].directive.value
            exact[0] = e.getEventAssignment(0).getMath().getValue()
        sol = solve_ivp(
            lambda time, x: reaction_drift(q.model, x, q.parameter_bindings, time),
            (a, b),
            numeric,
            rtol=1e-10,
            atol=1e-12,
        )
        assert sol.success
        numeric = sol.y[:, -1].copy()
        delta = (exact[0] - exact[1]) * math.exp(-2 * k * (b - a))
        exact = np.array([exact.sum() + delta, exact.sum() - delta]) / 2
        np.testing.assert_allclose(exact, numeric, atol=1e-9, rtol=0)
