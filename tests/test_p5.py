import numpy as np
import pytest
from tools.analysis.p5 import design, classify
from cytoweave.design_gain import information


def test_design():
    d = design(0.72, 0.1)
    assert d["chosen"]["hours"] == 6
    assert d["chosen"]["utility"] > d["random"] > 0
    assert d["options"][0]["nats"] == pytest.approx(0, abs=1e-12)
    for r in d["options"]:
        assert r["nats"] == pytest.approx(information(r["mu"], r["sd"], 160), abs=1e-4)
    for value in (-1, 0, np.nan):
        with pytest.raises(ValueError):
            design(value, 0.1)


def test_decision_boundaries():
    r = dict(mu=[0, -2, -4], sd=[0.2] * 3)
    assert classify(r, [-2, -2])["points"]["half"] == "supported"
    assert classify(r, [-2, 2])["points"]["null"] == "unresolved"
    out = classify(r, [-10, -10])
    assert out["direction"] == "supported"
    assert set(out["points"].values()) == {"contradicted"}
    assert classify(r, [0, 0.1])["direction"] == "contradicted"
    assert classify(r, [-0.25, -0.25])["direction"] == "unresolved"
    with pytest.raises(ValueError):
        classify(r, [0, np.nan])


def test_revision():
    from cytoweave.turnover_network import initial, update, revoke

    a = initial()
    result = classify(dict(mu=[0, -2, -4], sd=[0.2] * 3), [-2, -2])
    hashes = dict.fromkeys(("prediction", "result", "protocol", "outcomes"), "a" * 64)
    b = update(a, result, hashes)
    assert a == initial() and a != b and b["edges"][-1]["status"] == "unresolved"
    assert revoke(b, a, "source corrected")["edges"] == a["edges"]
    with pytest.raises(ValueError):
        revoke(b | dict(parent="broken"), a, "source corrected")
    with pytest.raises(ValueError):
        update(a, result, {})
