"""Regression and isolation tests for the K562 study."""

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import nnls
from scipy.stats import spearmanr
from tools.analysis.k562_kinetics import diagnostic, rank_check, fit_early, forecast


def test_rank_filter_and_leave_one_out():
    rng = np.random.default_rng(0)
    x = rng.normal(size=12)
    y = x + rng.normal(scale=0.5, size=12)
    x[0], y[1] = np.inf, np.nan
    g = rank_check(x, y)
    x, y = x[2:], y[2:]
    assert g["n"] == len(x)
    assert np.isclose(g["rho"], spearmanr(x, y)[0])
    loo = [spearmanr(np.delete(x, i), np.delete(y, i))[0] for i in range(len(x))]
    np.testing.assert_allclose([g["loo_min"], g["loo_max"]], [min(loo), max(loo)])


def test_ties_constants_and_reject():
    x, y = [0, 0, 1, 1, 2, 3], [1, 2, 2, 3, 4, 5]
    assert np.isclose(rank_check(x, y)["rho"], spearmanr(x, y)[0])
    c = rank_check([1] * 4, [1, 2, 3, 4])
    assert np.isnan([c[k] for k in ("rho", "loo_min", "loo_max")]).all()
    assert np.isfinite(rank_check([1, 0, 0, 0], [1, 2, 3, 4])["loo_min"])
    with pytest.raises(ValueError):
        rank_check(x[:3], y[:3])


def test_exponential_and_offset():
    b = np.array([0.2, 0.5, 0])
    k = np.array([0.01, 0.02, 0.005])
    t = np.array([15, 30, 60])
    f = -np.expm1(-(b[:, None] + k[:, None] * t))
    a = pd.DataFrame(f, index=[10, 3, 7], columns=["f15", "f30", "f60"])
    z = diagnostic(a)
    assert z.index.equals(a.index)
    np.testing.assert_allclose(fit_early(f[2:]), k[2:])
    for key in ["late", "offset"]:
        np.testing.assert_allclose(z[key], -np.expm1(-(b + 120 * k)))


def test_constraints():
    a = pd.DataFrame(
        [[0.6, 0.4, 0.2], [0.3] * 3, [0, 0.02, 0.9]], columns=["f15", "f30", "f60"]
    )
    out = diagnostic(a)
    np.testing.assert_allclose(out.late[:2], [0.2, 0.3])
    for i, row in enumerate(a.to_numpy()):
        b, k = nnls(np.array([[1, 15], [1, 30], [1, 60]]), -np.log1p(-row))[0]
        assert np.isclose(out.offset[i], -np.expm1(-b - 120 * k))
    for bad in [-0.01, 1, np.nan]:
        with pytest.raises(ValueError):
            fit_early([[0.1, bad, 0.2]])


def test_target_and_replicate_isolation():
    pulse = pd.DataFrame(
        dict(
            gene=["a", "b"] * 2,
            rep=[1, 1, 2, 2],
            compartment="total",
            f15=[0.1, 0, 0.2, 0],
            f30=0.1,
            f60=[0.4, 0, 0.3, 0],
            f120=[0.55, 0.12, 0.61, 0.3],
        )
    )
    p, _ = forecast(pulse, {"a"})
    z, _ = forecast(pulse.assign(f120=0.99), {"a"})
    pd.testing.assert_frame_equal(p.drop(columns="f120"), z.drop(columns="f120"))
    assert p.query("target=='other' and rep==1").f120.item() == 0.61
    assert np.allclose(p.pooled, 1 - 0.9 ** (30 * 120 / 4725))
    pulse.loc[0, "f120"] = np.nan
    q, _ = forecast(pulse, {"a"})
    assert list(q.rep) == [2, 1]
    with pytest.raises(ValueError):
        forecast(pulse, {"a", "b"})


def test_calibration_holds_out_genes_and_entire_pathway():
    from tools.analysis.k562_kinetics import calibrated

    rng = np.random.default_rng(226)
    z = pd.DataFrame(
        rng.uniform(size=(24, 5)), columns=["f15", "f30", "f60", "offset", "f120"]
    )
    z["gene"] = np.repeat(["g" + str(i) for i in range(12)], 2)
    z["panel"] = np.where(z.index < 20, "outside", "pathway")
    z["target"] = "same"
    q, _ = calibrated(z)
    for fold in [0, -1]:
        mask = q.fold == fold
        a = z.copy()
        a.loc[mask, "f120"] = 1
        r, _ = calibrated(a)
        keys = ["mean120", "early_ols", "augmented"]
        np.testing.assert_allclose(q.loc[mask, keys], r.loc[mask, keys])
        if fold == -1:
            np.testing.assert_allclose(q[keys], r[keys])
