from dataclasses import replace
import pytest
from cytoweave.mechanism_candidate import Hypothesis, Prediction, compile_candidate
from cytoweave.mechanism_comparison import assess
from cytoweave.channel_edit import replay
from cytoweave.specs import EntitySpec
from cytoweave.pathway import EvidenceRecord
from cytoweave.rates import mass_action
from tools.verify.exchange_native import build_model
from tools.verify import p3_rebuild as audit


def base():
    m = build_model()
    return replace(
        m,
        entities=(EntitySpec("cell", "cell_type"),),
        channels=(
            replace(
                m.channels[0],
                rate_dag=mass_action("forward", {"A": 1}, "k", form="power_law"),
            ),
        ),
    )


h = Hypothesis(
    "reverse", "one", "B", "A", "k", "paper", Prediction("B", 1.0, "forward_only", -1)
)
e = EvidenceRecord("paper", "analytic", "1", "E0")


def test_trace_and_boundaries():
    m = base()
    child, record, report = compile_candidate(m, h, e, context="one")
    assert report["screen"]["passed"] and replay(m, record) == child
    with pytest.raises(ValueError):
        replay(m, replace(record, child_digest="bad"))
    restored, _, _ = compile_candidate(child, h, e, context="one", action="delete")
    assert restored == m
    drain = replace(h, target=None)
    _, _, r = compile_candidate(child, drain, e, context="one", action="replace")
    assert r["screen"]["eliminated"]
    open_model, edit, r = compile_candidate(
        child, drain, e, context="one", action="replace", drains=("reverse",)
    )
    assert r["screen"]["passed"] and replay(child, edit) == open_model
    assert r["binding"] != report["binding"]


def test_dimensions_and_source():
    m = base()
    bad = replace(m, parameters=(replace(m.parameters[0], unit="mole"),))
    _, _, r = compile_candidate(bad, h, e, context="one")
    assert r["screen"]["eliminated"]
    with pytest.raises(ValueError):
        compile_candidate(m, h, e, context="other")
    with pytest.raises(ValueError):
        compile_candidate(m, replace(h, evidence_id="wrong"), e, context="one")
    with pytest.raises(ValueError):
        replace(h.prediction, time=float("nan"))
    _, _, r = compile_candidate(build_model(), h, e, context="one")
    assert not r["screen"]["passed"]


def test_must_not_force_unique():
    ok = ([1], [2])
    assert assess({"x": ok}, [1], [2])["selected"] is None
    for other in (None, ok):
        assert assess({"x": ok, "y": other}, [1], [2], closed=True)["selected"] is None
    assert assess({"x": ok}, [1], [3], closed=True)["selected"] is None
    with pytest.raises(ValueError):
        assess({"x": ok}, [], [2])
    with pytest.raises(ValueError):
        assess({"x": ok}, [1], [float("nan")])


def test_rebuild_tampering(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        audit.close([1.0], [1.01], 1e-10)
    with pytest.raises(ValueError):
        audit.compare_table(b"id\tresponse_value\nx\t1", b"id\tresponse_value\ny\t1")
    from tools.verify import p3_legacy
    import shutil

    d = tmp_path / "stage_j_synthetic"
    shutil.copytree(p3_legacy.ROOT / d.name, d)
    monkeypatch.setattr(p3_legacy, "ROOT", tmp_path)
    assert audit.original(d.name) == d
    (d / "observations.tsv").write_bytes(b"modified")
    with pytest.raises(ValueError):
        audit.original(d.name)


def test_hidden_controls():
    from tools.verify.p3_hidden import analytic, verify

    report = analytic()
    verify({"analytic": report})
    assert report["refit"]["estimate"] == pytest.approx(0.15, abs=1e-6)
    assert report["false_unique_rate"] == report["negative_rate"] == 0
    assert report["risk"]["next_design"] == "absolute_anchor"
    assert report["cases"]["wrong_parameters_same_prediction"]["compatible"] == [
        "gauge"
    ]
