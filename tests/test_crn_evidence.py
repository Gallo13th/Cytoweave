import dataclasses as dc
import pytest
from cytoweave.crn_evidence import applicable
from cytoweave.rates import mass_action
from cytoweave.specs import (
    ModelSpec,
    ReactionSpec,
    ParameterSpec,
    VariableSpec,
    EntitySpec,
    validate_model,
)

k = ParameterSpec("k", "1/s", "positive", bounds=(0.01, 2.0))
dag = mass_action("rate", {"A": 1}, "k", form="power_law")
rxn = ReactionSpec("r", {"A": 1}, {"B": 1}, dag)
model = ModelSpec(
    entities=(EntitySpec("cell", "cell_type"),),
    variables=tuple(
        VariableSpec(x, "cell", "state", "core", (), (), "mole", "nonnegative")
        for x in ("A", "B")
    ),
    state_order=("A", "B"),
    channel_order=("r",),
    channels=(rxn,),
    parameters=(k,),
)


def with_rxn(**kw):
    return dc.replace(model, channels=(dc.replace(rxn, **kw),))


bad = [
    with_rxn(rate_dag=mass_action("rate", {"A": 1}, "k", form="combinatorial")),
    with_rxn(rate_dag=mass_action("rate", {"A": 2}, "k", form="power_law")),
    with_rxn(rate_dag=mass_action("rate", {"B": 1}, "k", form="power_law")),
    dc.replace(model, parameters=()),
    with_rxn(rate_dag=mass_action("rate", {"A": 1}, "q", form="power_law")),
    dc.replace(model, parameters=(dc.replace(k, context_dependence=True),)),
    with_rxn(delay=1.0),
    with_rxn(rate_dag=None),
]


def test_applicable_positive_power_law():
    assert validate_model(model).ok, validate_model(model).errors
    assert applicable(model) is True
    assert all(applicable(m) is False for m in bad)


from cytoweave import crn_evidence as ce
import os
import subprocess
from cytoweave.claims import validate_structural_claim


def test_source_only():
    from cytoweave.pathway import EvidenceRecord

    source = ce.from_source(model, EvidenceRecord("ev", "paper", "v1", "E0"))
    assert not validate_structural_claim(
        model, source, "weakly_reversible", False, "."
    ).ok
    assert not validate_structural_claim(bad[0], source, "oscillation", True, ".").ok


def test_faults_and_polluted_record(monkeypatch):
    rec = ce.prove(model, "weakly_reversible", False, "/missing/lean")
    assert rec.status == "missing"

    def timeout(*args):
        raise subprocess.TimeoutExpired("lean", 1)

    monkeypatch.setattr(ce, "_check", timeout)
    assert ce.prove(model, "weakly_reversible", False, ".").status == "timeout"
    monkeypatch.setattr(ce, "_check", lambda *a: None)
    monkeypatch.setattr(ce, "certify", lambda *a: ("proved", ("propext",)))
    rec = ce.prove(model, "weakly_reversible", False, ".")
    assert validate_structural_claim(model, rec, "weakly_reversible", False, ".").ok
    with pytest.raises(ValueError, match="unknown entity"):
        ce.prove(dc.replace(model, variables=()), "weakly_reversible", False, ".")
    incomplete = dc.replace(model, variables=(), entities=())
    assert not validate_model(incomplete).ok
    unbound = ce.prove(incomplete, "weakly_reversible", False, ".")
    assert not validate_structural_claim(
        incomplete, unbound, "weakly_reversible", False, "."
    ).ok
    for changed in [
        dc.replace(rec, backend=("bad",)),
        dc.replace(rec, axioms=()),
        dc.replace(rec, artifact="another"),
    ]:
        assert not validate_structural_claim(
            model, changed, "weakly_reversible", False, "."
        ).ok
    assert not validate_structural_claim(
        bad[0], rec, "weakly_reversible", False, "."
    ).ok
    assert not validate_structural_claim(model, rec, "weakly_reversible", True, ".").ok
    assert not validate_structural_claim(model, rec, "stable", True, ".").ok


@pytest.mark.skipif("CRNT_LEAN_PATH" not in os.environ, reason="requires pinned CRNT")
def test_cross_path():
    root = os.environ["CRNT_LEAN_PATH"]
    rev = ReactionSpec(
        "rev",
        {"B": 1},
        {"A": 1},
        mass_action("rev_rate", {"B": 1}, "k", form="power_law"),
    )
    reversible = dc.replace(model, channel_order=("r", "rev"), channels=(rxn, rev))
    for m, truth in [(model, False), (reversible, True)]:
        assert validate_model(m).ok
        d = ce.evaluate(m, root)
        assert d["weaklyReversible"] is truth
        rec = ce.prove(m, "weakly_reversible", truth, root)
        assert rec.status == "proved", rec
        assert validate_structural_claim(m, rec, "weakly_reversible", truth, root).ok
        assert not validate_structural_claim(bad[0], rec, "stable", True, root).ok
    assert d["deficiency"] == 0
    assert ce.prove(reversible, "deficiency_zero", True, root).status == "proved"
    assert ce.prove(model, "weakly_reversible", True, root).status == "compile_error"


def test_legacy_and_non_mass_action():
    from cytoweave.stage_o_graph import EVIDENCE_RECORDS
    from cytoweave.stage_l_evidence import EvidenceRecord
    from cytoweave.rates import RateDAG, state

    m = with_rxn(rate_dag=RateDAG((state("A"),), "A"))
    assert not applicable(m)
    for item in (
        EVIDENCE_RECORDS[0],
        EvidenceRecord("e", "s", "a", "E0", None, "{}", None, (), (), (), 1),
    ):
        rec = ce.from_source(m, item)
        assert (
            rec.kind == "source"
            and not validate_structural_claim(m, rec, "stable", True, ".").ok
        )
        assert not validate_structural_claim(m, rec, "weakly_reversible", True, ".").ok
