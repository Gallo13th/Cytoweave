import numpy as np
import pandas as pd
import pytest
from scipy.optimize import lsq_linear
from tools.analysis.k562_external import forecast, series_cases, score, METHODS
from tools.analysis.k562_kinetics import diagnostic, fit_early


def bvls(design, y):
    fit = lsq_linear(design, y, bounds=(0, np.inf), method="bvls")
    assert fit.success
    return fit.x


@pytest.mark.parametrize("m", [2, 3])
def test_against_independent_nnls(m):
    rng = np.random.default_rng(2025 + m)
    for j in range(12):
        t = np.cumsum(rng.uniform(0.01, 20, m))
        end = t[-1] + rng.uniform(0.01, 50)
        a = rng.uniform(0, 0.98, (6, m))
        a[0] = 0
        a[1, -1] = np.nextafter(1.0, 0.0)
        original = a.copy()
        p = forecast(t, a, end)
        np.testing.assert_array_equal(original, a)
        np.testing.assert_array_equal(p["last"], a[:, -1])
        np.testing.assert_allclose(p["average"], a.mean(axis=1))
        design = np.column_stack((np.ones(m), t))
        for i, x in enumerate(a):
            z = -np.log1p(-x)
            b, k = bvls(design, z)
            np.testing.assert_allclose(
                p["offset"][i], -np.expm1(-b - k * end), atol=1e-11
            )
            k = bvls(t[:, None], z)[0]
            np.testing.assert_allclose(p["zero"][i], -np.expm1(-k * end), atol=1e-11)
            b, k = bvls(design, x)
            np.testing.assert_allclose(p["affine"][i], min(1, b + k * end), atol=1e-11)


def test_chapter37_frozen_grid():
    a = np.random.default_rng(6).uniform(0, 0.99, (400, 3))
    f = forecast([15, 30, 60], a, 120)
    v = diagnostic(pd.DataFrame(a, columns=["f15", "f30", "f60"]))
    np.testing.assert_allclose(f["offset"], v.offset)
    np.testing.assert_allclose(f["zero"], -np.expm1(-120 * fit_early(a)))


@pytest.mark.parametrize(
    "times,y,end",
    [
        ([0, 1], [[0, 0.2]], 3),
        ([1, 1], [[0, 0.2]], 3),
        ([1, 2], [[0, 1]], 3),
        ([1, 2], [[0, np.nan]], 3),
        ([1, 2], [[0, 0.3]], 2),
    ],
)
def test_fail_closed(times, y, end):
    with pytest.raises(ValueError):
        forecast(times, y, end)


def test_isolate_endpoint_and_weight():
    a = pd.DataFrame(
        dict(
            gene=["a", "a", "b", "c"],
            rep=[1, 2, 1, 1],
            y15=0.1,
            y30=0.2,
            y60=[0.3, 0.3, 0.3, 1],
            y120=[0.3, 0.3, 0.9, 0.2],
        )
    )
    p = series_cases(a, [15, 30, 60], 120, "nano")
    q = series_cases(a.assign(y120=0.8), [15, 30, 60], 120, "nano")
    pd.testing.assert_frame_equal(p[METHODS], q[METHODS])
    assert len(p) == 3
    p.loc[p.gene == "b", METHODS] = 0.4
    out = score(p, set()).set_index("method")
    assert np.isclose(out.loc["last", "rmse"], np.sqrt(0.25 / 2))
    with pytest.raises(ValueError):
        score(pd.concat([p, p]), set())
