import numpy as np

import pytest
from cytoweave.response_audit import forecast, metrics, wasserstein_shift


def test_ode_recovery_and_no_future():
    k = np.log(2) / 4
    t = np.array([1.0, 2.0, 4.0])
    a = np.array([2.0, -3.0, 0.5])
    src = a[None, :] * (1 - np.exp(-k * t))[:, None]
    tt = np.r_[t, 8.0]
    ss = np.vstack([src, np.array([100.0, 100.0, 100.0])])
    pred = forecast(ss, tt, 6.0)
    np.testing.assert_allclose(pred, a * (1 - np.exp(-k * 6.0)), rtol=1e-12, atol=1e-12)


def test_metrics_bands_and_constant():
    y = np.array([-2.0, -1.0, -0.5, -0.49, 0.5, 1.0, 2.0])
    m = metrics(y, y)
    assert m["mse"] == 0 and m["mae"] == 0 and m["spearman"] == pytest.approx(1)
    assert m["sign_accuracy"] == 1 and m["band_accuracy"] == 1 and m["direction_n"] == 6
    assert metrics(np.array([0.5]), np.array([0.49]))["band_accuracy"] == 0.0
    assert metrics(np.array([-0.5]), np.array([-0.49]))["band_accuracy"] == 0.0
    m2 = metrics(np.array([1.0, 1.0, 1.0]), np.array([1.0, 2.0, 3.0]))
    assert np.isnan(m2["spearman"])
    m3 = metrics(np.array([0.1, 0.2]), np.array([0.1, 0.2]))
    assert m3["direction_n"] == 0 and np.isnan(m3["sign_accuracy"])


def test_wasserstein_shift():
    c = np.array([[0.0], [2.0]])
    o = np.array([[0.0], [1.0], [2.0]])
    r = wasserstein_shift(c, o, np.array([0.0]))
    assert r.shape == (1,) and np.allclose(r, [1 / 3])
    r2 = wasserstein_shift(
        np.array([[0.0], [2.0]]), np.array([[1.0], [1.0]]), np.array([0.0])
    )
    assert np.allclose(r2, [1.0])
    r3 = wasserstein_shift(
        np.array([[0.0], [2.0]]), np.array([[0.0], [1.0]]), np.array([-1.0])
    )
    assert np.allclose(r3, [0.0])


def test_invalid_inputs():
    with pytest.raises(ValueError):
        forecast(np.ones((2, 1)), np.array([1.0]), 2.0)
    with pytest.raises(ValueError):
        forecast(np.ones((2, 1)), np.array([1.0, 2.0]), 0.0)
    with pytest.raises(ValueError):
        forecast(np.ones((2, 1)), np.array([3.0, 4.0]), 2.0)
    with pytest.raises(ValueError):
        forecast(np.ones((2, 1, 1)), np.array([1.0, 2.0]), 2.0)
    with pytest.raises(ValueError):
        metrics(np.array([1.0, 2.0]), np.array([1.0]))
    with pytest.raises(ValueError):
        metrics(np.array([1.0, np.inf]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        wasserstein_shift(np.ones((2, 1)), np.ones((2, 2)), np.ones(1))
    with pytest.raises(ValueError):
        wasserstein_shift(np.ones((2, 1)), np.ones((2, 1)), np.ones(2))


def test_target_time_excluded():
    with pytest.raises(ValueError):
        forecast([[123]], [2], 2)
    with pytest.raises(ValueError):
        wasserstein_shift([[-1]], [[1]], [0])
