import numpy as np
import pytest
from cytoweave.transfer import fit, select_alpha, ResponseModel, unit_rows


def test_select_matches_explicit_loo():
    rng = np.random.default_rng(0)
    parts = [rng.normal(size=(11, 3)), rng.normal(size=(11, 2))]
    y = rng.normal(size=(11, 4))
    grid = [0.03, 0.2, 1.5, 5.0]
    ref = []
    for a in grid:
        losses = []
        for i in range(len(y)):
            st = fit([np.delete(x, i, 0) for x in parts], np.delete(y, i, 0), a)
            p, _ = st.predict([x[i : i + 1] for x in parts])
            losses.append(np.linalg.norm(p[0] - y[i]))
        ref.append(np.mean(losses))
    best, losses = select_alpha(parts, y, grid)
    np.testing.assert_allclose(losses, ref, rtol=1e-8)
    assert best == grid[np.argmin(ref)]


def test_roundtrip_batch_and_missing(tmp_path):
    rng = np.random.default_rng(3)
    x = [rng.normal(size=(9, 4)), rng.normal(size=(9, 3))]
    y = rng.normal(size=(9, 2))
    st = fit(x, y, 0.4)
    path = tmp_path / "params.npz"
    np.savez(path, **st.arrays())
    with np.load(path, allow_pickle=False) as f:
        other = ResponseModel.from_arrays(f)
    full, cs = st.predict(x)
    np.testing.assert_allclose(full, st.intercept + sum(cs))
    np.testing.assert_allclose(full.mean(0), y.mean(0))
    idx = [5, 1, 6]
    pred, _ = other.predict([q[idx] for q in x])
    np.testing.assert_allclose(pred, full[idx])
    z, c = st.predict([np.zeros_like(x[0]), x[1]])
    np.testing.assert_allclose(z, st.intercept + c[1])
    np.testing.assert_allclose(c[0], 0)
    np.testing.assert_allclose(unit_rows([[0, 0], [3, 4]]), [[0, 0], [0.6, 0.8]])


def test_reject_invalid():
    y = np.ones((3, 1))
    for part in [np.ones(3), np.ones((2, 1)), y * np.nan]:
        with pytest.raises(ValueError):
            fit([part], y, 1.0)
    with pytest.raises(ValueError):
        select_alpha([y], y, [0])
    with pytest.raises(ValueError):
        fit([y], y, 1.0).predict([np.ones((1, 2))])


def test_catalog_boundaries(tmp_path):
    from cytoweave.catalog import predict_catalog

    path = tmp_path / "mini.npz"
    fields = dict(
        context="demo",
        operations=["a", "b", "c"],
        genes=["y", "z"],
        blocks=["path", "other"],
        train=[0],
        test=[1, 2],
        coef=[[2.0, 3.0]],
        intercept=[1.0, 0.0],
        kernel=np.array([[[1.0], [2.0], [3.0]], [[0.0], [1.0], [0.0]]]),
        present=[[True, True, True], [False, True, False]],
    )
    np.savez(path, **fields)
    r = predict_catalog(path, ["c", "b"], context="demo", components=True)
    np.testing.assert_equal(r["response"], [[7, 9], [7, 9]])
    np.testing.assert_equal(r["available"]["other"], [False, True])
    np.testing.assert_equal(r["contributions"]["other"], [[0, 0], [2, 3]])
    for q, c in [(["b"], "wrong"), (["a"], "demo"), (["bad"], "demo"), ("b", "demo")]:
        with pytest.raises(ValueError):
            predict_catalog(path, q, context=c)
    for key, value in [
        ("test", [0]),
        ("train", [-1]),
        ("present", [[True]]),
        ("genes", ["y", "y"]),
        ("coef", [[np.inf, 0.0]]),
    ]:
        np.savez(path, **{**fields, key: value})
        with pytest.raises(ValueError):
            predict_catalog(path, ["b"])
