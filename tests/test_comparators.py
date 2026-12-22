import numpy as np
import pandas as pd
import pytest

from tools.analysis.comparator_arc import coefficients, predict, kernel, fingerprint
from tools.analysis.comparator_studies import (
    ifn_estimates,
    split_norman,
    normalized_norman,
    paired_summary,
    METHODS,
)
from tools.analysis.phase2_arc import neighbors
from cytoweave.response_baselines import global_scale


def test_paired_summary_basic():
    w = pd.DataFrame(
        {"ref": [1.0, 2.0, 3.0], "m1": [1.0, 3.0, 2.0], "m2": [0.0, 2.0, 4.0]},
        index=["a", "b", "c"],
    )
    s = paired_summary(w, "ref").set_index("model")
    assert np.isclose(s.loc["m1", "mean"], 2.0)
    assert np.isclose(s.loc["m1", "gain"], 0.0)
    assert s.loc["m1", ["win", "loss", "tie"]].tolist() == [1, 1, 1]
    assert np.isclose(s.loc["m1", "delete_min"], -0.5)
    assert np.isclose(s.loc["m1", "delete_max"], 0.5)
    assert s.loc["ref", "tie"] == 3
    assert s.loc["ref", "win"] == 0 and s.loc["ref", "loss"] == 0
    for bad in [w.assign(m1=np.nan), pd.concat([w, w]), w.iloc[:0]]:
        with pytest.raises(ValueError):
            paired_summary(bad, "ref")


def test_loo_uses_training_peers_only():
    keys = np.array(["A", "B", "C"])
    x = np.array([[1.0, 7.0], [4.0, 2.0], [3.0, 1.0]])
    sets = {"A": {1, 2}, "B": {1}, "C": {2}, "Q": {1}}
    mean_scale, ann_scale = coefficients(x, keys, sets)
    expected = np.stack(
        [(x[1] + x[2]) / 2, 0.75 * x[0] + 0.25 * x[2], 0.75 * x[0] + 0.25 * x[1]]
    )
    assert ann_scale == pytest.approx(global_scale(expected, x))
    mean = np.stack([np.delete(x, i, axis=0).mean(0) for i in range(len(x))])
    assert mean_scale == pytest.approx(global_scale(mean, x))
    targets = np.array(["Q", "unknown"])
    pred, meta = predict(x, keys, targets, sets)
    assert meta["no_overlap"] == ["unknown"]
    np.testing.assert_allclose(pred["annotation"][1], x.mean(0))
    np.testing.assert_allclose(pred["nearest"][0], x[1])
    np.testing.assert_allclose(pred["nearest"][1], x.mean(0))
    np.testing.assert_allclose(pred["annotation"][0], neighbors("Q", keys, sets) @ x)
    np.testing.assert_allclose(kernel(targets, keys, sets), [[0.5, 1, 0], [0, 0, 0]])
    with pytest.raises(ValueError):
        predict(x, keys, np.array(["B"]), sets)
    before = fingerprint(pred)
    pred["nearest"][0, 0] += 1
    assert before != fingerprint(pred)


def test_ifn_holdout_is_by_donor():
    y = np.array([[[4, 1], [1, 5]], [[2, 3], [2, 1]], [[1, 2], [3, 2]]], float)
    p, coeff = ifn_estimates(y)
    peers = np.stack([np.delete(y, i, axis=0).mean(0) for i in range(3)])
    for label, q in [
        ("typed", peers),
        ("pooled", np.broadcast_to(peers.mean(1, keepdims=True), y.shape)),
    ]:
        a = global_scale(q.reshape(-1, 2), y.reshape(-1, 2))
        assert coeff[label] == pytest.approx(a)
        np.testing.assert_allclose(p["scaled_" + label], a * q.mean(0))


def test_norman_train_only_and_reference_alignment():
    pairs = [f"A{i%4}+B{i}" for i in range(124)]
    idx = (
        ["ctrl"]
        + [f"ctrl+A{i}" for i in range(4)]
        + [f"B{i}+ctrl" for i in range(124)]
        + pairs
    )
    values = np.r_[0.0, np.ones(128), np.arange(124) / 100]
    means = pd.DataFrame({"x": values}, index=idx)
    events = []
    for seed in range(1, 6):
        tr, te, va = split_norman(pairs, seed)
        assert not set(tr) & set(te) and not set(tr) & set(va)
        for label, ids in [("test", te), ("val", va)]:
            for q in ids:
                for name in METHODS:
                    y = means.loc[q, "x"]
                    d = abs(y - 2) if name == "additive_model" else y
                    events.append([seed, label, q, name, d])
    ref = pd.DataFrame(
        events, columns=["seed", "train", "perturbation", "method", "l2"]
    )
    rows, coeff = normalized_norman(means, ref)
    assert len(rows) == 155
    assert coeff.coefficient.iloc[4] == pytest.approx(means.loc[tr, "x"].mean() / 2)
    with pytest.raises(ValueError):
        normalized_norman(means, ref.iloc[:-1])
    ref.loc[ref.method == "additive_model", "l2"] += 0.1
    with pytest.raises(AssertionError):
        normalized_norman(means, ref)
