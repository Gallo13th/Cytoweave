import sqlite3
import pandas as pd
from tools.analysis.phase2_db import build
from tools.analysis.phase2_studies import time_forecasts

import pytest
import h5py
import numpy as np
from scipy import sparse


from tools.analysis.phase2_arc import iter_blocks, aggregate, neighbors


def _make_file(path, kind="dense", negative=False):
    X = np.array(
        [
            [1, 0, 2],
            [2, 0, 2],
            [0, 1, 0],
            [0, 4, 0],
            [1, 0, 2],
        ],
        dtype=np.int64,
    )
    if negative:
        X[1, 0] = -1
    with h5py.File(path, "w") as f:
        if kind == "dense":
            f.create_dataset("X", data=X.astype(np.float64))
        else:
            csr = sparse.csr_matrix(X)
            g = f.create_group("X")
            g.attrs["encoding-type"] = "csr_matrix"
            g.attrs["shape"] = np.array(X.shape, dtype=np.int64)
            g.create_dataset("data", data=csr.data.astype(np.float64))
            g.create_dataset("indices", data=csr.indices.astype(np.int64))
            g.create_dataset("indptr", data=csr.indptr.astype(np.int64))
        obs = f.create_group("obs")
        cat = obs.create_group("cell_type")
        cat.attrs["encoding-type"] = "categorical"
        cat.create_dataset("categories", data=np.array([b"A", b"B", b"C"]))
        cat.create_dataset("codes", data=np.array([0, 1, 2, 0, -1], dtype=np.int8))


EXPECT = [[1, 0, 2], [2, 0, 2], [0, 1, 0], [0, 4, 0], [1, 0, 2]]


def test_iter_blocks_dense(tmp_path):
    p = tmp_path / "d.h5ad"
    _make_file(p, "dense")
    with h5py.File(p, "r") as f:
        blocks = list(iter_blocks(f["X"], chunk=2))
    assert [b[0] for b in blocks] == [0, 2, 4]
    assert blocks[-1][1].shape == (1, 3)
    stacked = np.vstack([b.toarray() for _, b in blocks])
    assert stacked.tolist() == EXPECT


def test_iter_blocks_csr(tmp_path):
    p = tmp_path / "s.h5ad"
    _make_file(p, "csr")
    with h5py.File(p, "r") as f:
        blocks = list(iter_blocks(f["X"], chunk=2))
    assert [b[0] for b in blocks] == [0, 2, 4]
    stacked = np.vstack([b.toarray() for _, b in blocks])
    assert stacked.tolist() == EXPECT


def test_negative_dense(tmp_path):
    p = tmp_path / "nd.h5ad"
    _make_file(p, "dense", negative=True)
    with h5py.File(p, "r") as f:
        with pytest.raises(ValueError):
            list(iter_blocks(f["X"], chunk=2))


def test_negative_csr(tmp_path):
    p = tmp_path / "ns.h5ad"
    _make_file(p, "csr", negative=True)
    with h5py.File(p, "r") as f:
        with pytest.raises(ValueError):
            list(iter_blocks(f["X"], chunk=2))


@pytest.mark.parametrize("kind", ["dense", "csr"])
def test_grouped_counts(tmp_path, kind):
    path = tmp_path / "x.h5ad"
    _make_file(path, kind)
    with h5py.File(path) as f:
        labels = list("ABCAB")
        a, n, selected = aggregate(
            f["X"], labels, list("ABC"), 2, selected=np.arange(5) % 2 == 0
        )
        np.testing.assert_array_equal(a, [[1, 4, 2], [3, 0, 4], [0, 1, 0]])
        np.testing.assert_array_equal(n, [2, 2, 1])
        np.testing.assert_array_equal(selected.toarray(), EXPECT[::2])
        for bad in [labels[:-1], labels[:-1] + [None]]:
            with pytest.raises(ValueError):
                aggregate(f["X"], bad, list("ABC"))


def test_transfer_support():
    g = {"q": {"x", "y"}, "a": {"x"}, "b": {"x", "y"}}
    np.testing.assert_allclose(
        neighbors("q", ["a", "b"], g), [0.25 + 1 / 6, 0.25 + 1 / 3]
    )
    np.testing.assert_allclose(neighbors("missing", ["a", "b"], g), [0.5, 0.5])


def test_temporal_input_is_early_only():
    x = np.array([[[1.0, 2.0], [2.0, 4.0]], [[2.0, 2.0], [3.0, 2.0]]])
    y = time_forecasts(x)
    np.testing.assert_allclose(y[0, 12]["last"], [2.0, 4.0])
    np.testing.assert_allclose(y[0, 12]["shrink"], [1.75, 2.75])
    assert y[1, 36]["ode"][0] > y[1, 12]["ode"][0]
    with pytest.raises(ValueError):
        time_forecasts(np.zeros((3, 3, 10)))


def test_blocked_database(tmp_path):
    rows = [
        dict(
            study="s",
            donor="d",
            cell="c",
            time=1,
            panel="p",
            model=model,
            mse=l,
            mae=l,
            sign_accuracy=s,
            band_accuracy=0.4,
            spearman=np.nan,
            w1=np.nan,
        )
        for model, l, s in [("pooled", 1, 0.4), ("zero", 2, 0), ("ode", 1, 0.2)]
    ]
    df = pd.DataFrame(rows)
    path = tmp_path / "audit.sqlite"
    build(df, path)
    before = path.read_bytes()
    for invalid in [df.iloc[1:], pd.concat([df, df]), df.assign(donor=np.nan)]:
        with pytest.raises(ValueError):
            build(invalid, path)
        assert path.read_bytes() == before
    with sqlite3.connect(path) as db:
        assert db.execute(
            "SELECT count(*) FROM comparisons WHERE outcome='undefined'"
        ).fetchone() == (8,)
        assert db.execute(
            "SELECT metric FROM failures WHERE model='ode'"
        ).fetchall() == [("sign_accuracy",)]
        assert db.execute(
            "SELECT gain FROM comparisons WHERE model='ode' AND metric='mse' AND baseline='pooled'"
        ).fetchone() == (0,)


def test_original_protocol():
    from tools.analysis.phase2_norman import evaluate

    means = pd.DataFrame(
        [[5, 5, 5, 1], [2, 3, 100, 10], [1, 2, 100, 20], [4, 5, 100, 30]],
        columns=list("abcd"),
        index=["ctrl", "A+ctrl", "ctrl+B", "A+B"],
    )
    q = pd.DataFrame({"perturbation": ["A+B", "B+A", "A+B"]})
    out = evaluate(means, q, 2)
    np.testing.assert_allclose(out.no_change, [1] * 3)
    np.testing.assert_allclose(out.additive_model, [np.sqrt(61)] * 3)
    with pytest.raises(ValueError):
        evaluate(means.drop("ctrl+B"), q, 2)
    with pytest.raises(ValueError):
        evaluate(means.drop("A+B"), q, 2)


def test_calibration_diagnostic():
    from tools.analysis.phase2_db import diagnose

    f = pd.DataFrame(
        [
            ("D1", "C1", 1, "g1", 1, 0, 1, True, False, 1),
            ("D1", "C1", 1, "g2", 3, 0, 1, True, False, 3),
            ("D2", "C1", 1, "g1", 4, 0, 2, False, True, 0),
        ],
        columns=[
            "donor",
            "cell",
            "time",
            "gene",
            "actual",
            "zero",
            "pooled",
            "reactome",
            "jak",
            "m",
        ],
    )
    r = diagnose(f, ["m", "zero"]).set_index(["panel", "model"])
    a = r.loc["all", "m"]
    assert a.B == a.C == a.gain_zero == 2.5
    assert a.gain_pooled == -5 and a.oracle_scale == 1
    assert a.gain_pooled_min == -12 and a.gain_pooled_max == 2
    assert np.isnan(r.loc[("reactome", "m"), "gain_pooled_min"])
    assert np.isnan(r.loc[("all", "zero"), "oracle_scale"])
    for bad in [pd.concat([f, f]), f.assign(actual=np.inf), f.assign(m=np.nan)]:
        with pytest.raises(ValueError):
            diagnose(bad, ["m"])


def test_panel_response():
    from tools.analysis.phase2_panel import panel_response

    g = ["A", "B", "non-targeting"]
    genes = ["X", "Y"]
    counts = np.array([[2**63 - 1, 2**63 - 1], [3, 1], [1, 1]], dtype=np.int64)
    result = panel_response(counts, g, genes, ["B", "A"])
    np.testing.assert_allclose(result[0], np.log2(np.array([750001, 250001]) / 500001))
    np.testing.assert_allclose(result[1], 0)
    for labels in [["A", "A"], ["unknown"], ["non-targeting"]]:
        with pytest.raises(ValueError):
            panel_response(counts, g, genes, labels)
    for c in [counts * 0, -counts, counts.astype(float) + 0.5]:
        with pytest.raises(ValueError):
            panel_response(c, g, genes, ["B"])
