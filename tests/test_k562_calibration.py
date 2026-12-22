import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize
from tools.analysis.k562_calibration import fit, bounds, maps, apply_map, METHODS


def test_fit_constant_interior_and_boundaries():
    assert fit([0.3] * 3, [0.2, 0.4, 0.6]) == pytest.approx((0.4, 0))
    x = np.linspace(0, 1, 15)
    assert fit(x, 0.25 + 0.35 * x) == pytest.approx((0.25, 0.35))
    assert fit(x, 1 - x) == pytest.approx((0.5, 0))
    assert fit(x, x) == pytest.approx((0, 1))
    for bad in ([], [np.nan], [-0.1], [1.1], [[0.5]]):
        with pytest.raises(ValueError):
            fit(bad, bad)


def test_compare_constrained_optimizer():
    rng = np.random.default_rng(190)
    for _ in range(35):
        x, y = rng.uniform(size=(2, 30))

        def objective(v):
            return np.sum((y - v[0] - v[1] * x) ** 2)

        result = minimize(
            objective,
            [0.2, 0.2],
            method="SLSQP",
            bounds=[(0, 1)] * 2,
            constraints=[dict(type="ineq", fun=lambda v: 1 - v.sum())],
            options=dict(ftol=1e-12),
        )
        assert result.success
        a, b = fit(x, y)
        assert min(a, b) >= 0 and a + b <= 1 + 1e-12
        assert objective((a, b)) == pytest.approx(result.fun, abs=1e-8)


def test_sharp_bounds_and_rejection():
    args = (0.2, 0.3, 0.6, 0.8)
    assert bounds(0.45, *args) == pytest.approx((0.3, 0.625))
    assert bounds(0.2, *args) == (0.0, 0.0)
    assert bounds(0.8, *args) == (1.0, 1.0)
    assert bounds(0.25, *args) == pytest.approx((0, 0.125))
    assert bounds(0.7, *args) == pytest.approx((0.8, 1))
    assert bounds(0.19, *args) is None and bounds(0.81, *args) is None
    with pytest.raises(ValueError):
        bounds(0.6, 0.2, 0.4, 0.4, 0.8)
    with pytest.raises(ValueError):
        bounds(np.nan, *args)


def test_no_outcome_reuse():
    rng = np.random.default_rng(3)
    a = pd.DataFrame(rng.uniform(size=(60, 6)), columns=METHODS + ["target"])
    a["depth"] = 15
    a["fold"] = np.tile(np.arange(-1, 5), 10)
    p = maps(a)
    x = apply_map(a, p)
    cols = METHODS + ["mean"]
    pd.testing.assert_frame_equal(x[cols], apply_map(a.assign(target=0), p)[cols])
    for f in range(-1, 5):
        z = a.copy()
        z.loc[a.fold == f, "target"] = 0.95
        q = maps(z)
        pd.testing.assert_frame_equal(p[p.fold == f], q[q.fold == f])
        if f == -1:
            pd.testing.assert_frame_equal(p, q)


def test_time_anchor_recovery_and_impossible_shapes():
    from tools.analysis.k562_anchor_check import identify

    for k in (0.02, 0.3, 1.8):
        for q, p in [(0, 1), (0.03, 0.5)]:
            a, b = q + (p - q) * (-np.expm1(-k * np.array([2, 3])))
            tag, s, r = identify(q, a, b)
            assert tag == "compatible"
            np.testing.assert_allclose([s, r], [p, k])
    assert identify(0.1, 0.1, 0.2)[0] == "no_positive_rise"
    assert identify(0.1, 0.3, 0.25)[0] == "not_increasing"
    assert identify(0.1, 0.3, 0.5)[0] == "too_steep"
    assert identify(0, 0.8, 0.99)[0] == "above_one"
