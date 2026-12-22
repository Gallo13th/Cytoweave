import numpy as np
import pytest
from cytoweave.response_baselines import alignment_test
from cytoweave.response_baselines import global_scale, ridge_predict, loo_ridge


def _explicit_loo(K, Y, grid):
    n = K.shape[0]
    res = []
    for a in np.asarray(grid, float):
        se = []
        for i in range(n):
            idx = np.delete(np.arange(n), i)
            p = ridge_predict(K[np.ix_(idx, idx)], K[i, idx][None, :], Y[idx], a)
            d = Y[i] - p[0]
            se.append(np.mean(d * d))
        res.append(np.mean(se))
    return np.asarray(res)


def test_loo_constant_kernel_matches_explicit():
    K = np.ones((5, 5))
    Y = np.arange(5, dtype=float)[:, None]
    grid = np.array([1e-3, 1.0])
    np.testing.assert_allclose(
        loo_ridge(K, Y, grid), _explicit_loo(K, Y, grid), rtol=1e-10, atol=1e-12
    )


def test_loo_duplicate_samples_matches_explicit():
    X = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    K = X @ X.T
    Y = np.array([[1.0], [2.0], [0.0], [3.0], [4.0]])
    grid = np.array([0.1, 2.0])
    np.testing.assert_allclose(
        loo_ridge(K, Y, grid), _explicit_loo(K, Y, grid), rtol=1e-10, atol=1e-12
    )


def test_wrong_dimensions_and_asymmetry():
    K = np.eye(3)
    C = np.ones((2, 3))
    Y = np.ones((3, 1))
    with pytest.raises(ValueError):
        ridge_predict(np.eye(2, 3), C, Y, 1.0)
    with pytest.raises(ValueError):
        ridge_predict(K, np.ones((2, 2)), Y, 1.0)
    with pytest.raises(ValueError):
        ridge_predict(K, C, np.ones((2, 1)), 1.0)
    with pytest.raises(ValueError):
        ridge_predict(
            np.array([[1.0, 2.0], [0.0, 1.0]]), np.ones((1, 2)), np.ones((2, 1)), 1.0
        )
    with pytest.raises(ValueError):
        ridge_predict(K, C, Y, 0.0)
    with pytest.raises(ValueError):
        loo_ridge(K, Y, np.array([]))
    with pytest.raises(ValueError):
        global_scale(np.ones((2, 3)), np.ones((2, 2)))


def test_scaling_no_leakage():
    xtr = np.array([[1.0, 2.0], [0.0, 1.0]])
    ytr = np.array([[0.5, 1.0], [0.0, 0.2]])
    xte = np.array([[10.0, 10.0], [5.0, 5.0]])
    yte = np.array([[100.0, 100.0], [50.0, 50.0]])
    a = global_scale(xtr, ytr)
    expected = np.clip(np.sum(xtr * ytr) / np.sum(xtr * xtr), 0.0, 1.0)
    assert a == pytest.approx(expected)
    all_x = np.vstack([xtr, xte])
    all_y = np.vstack([ytr, yte])
    all_a = np.clip(np.sum(all_x * all_y) / np.sum(all_x * all_x), 0.0, 1.0)
    assert abs(a - all_a) > 1e-6
    assert global_scale(np.zeros((2, 2)), np.ones((2, 2))) == 1.0


def test_analytic_estimator_matches_plain_linear_fit():
    x = np.array([0.0, 1.0, 3.0])[:, None]
    y = np.array([[2.0, -2.0], [4.0, -1.0], [5.0, 7.0]])
    z = np.array([[2.5], [4.0]])
    r = ridge_predict(x @ x.T, z @ x.T, y, 1.0)
    w = (x - x.mean()).T @ y / (np.sum((x - x.mean()) ** 2) + 1.0)
    np.testing.assert_allclose(r, y.mean(0) + (z - x.mean()) @ w)
    with pytest.raises(ValueError):
        loo_ridge(np.ones((1, 1)), y[:1], [1])
    with pytest.raises(ValueError):
        loo_ridge(-np.eye(3), y, [1])
    with pytest.raises(ValueError):
        global_scale(y, np.full_like(y, np.nan))


def test_2x2_hand():
    Y = np.array([[0.0, 1.0], [2.0, 3.0]])
    P = np.array([[0.0, 2.0], [1.0, 3.0]])
    r = alignment_test(Y, P, draws=20, seed=20261218)
    assert np.isclose(r["match_gain"], 1.0)
    assert np.isclose(r["observed_mse"], 0.5)
    assert np.isclose(r["null_mean_mse"], 1.5)
    assert 0.0 < r["p_upper"] < 1.0
    assert r["draws"] == 20


def test_constant_prediction():
    Y = np.array([[0.0, 1.0], [2.0, 4.0]])
    P = np.full((2, 2), 5.0)
    r = alignment_test(Y, P, draws=50, seed=1)
    assert np.isclose(r["match_gain"], 0.0, atol=1e-12)
    assert r["p_upper"] == 1.0
    assert np.isclose(r["null_mean_mse"], r["observed_mse"])


def test_permutation_mismatch():
    Y = np.array([[0.0, 0.0], [1.0, 1.0]])
    P = np.array([[1.0, 1.0], [0.0, 0.0]])
    r = alignment_test(Y, P, draws=30, seed=2)
    assert np.isclose(r["match_gain"], -0.5)
    assert r["p_upper"] == 1.0


def test_invalid_inputs():
    with pytest.raises(ValueError):
        alignment_test(np.ones((1, 2)), np.ones((1, 2)))
    with pytest.raises(ValueError):
        alignment_test(np.ones((2, 0)), np.ones((2, 0)))
    with pytest.raises(ValueError):
        alignment_test(np.ones((2, 2)), np.ones((3, 2)))
    with pytest.raises(ValueError):
        alignment_test(np.array([[0.0, np.inf], [1.0, 2.0]]), np.ones((2, 2)))
    with pytest.raises(ValueError):
        alignment_test(np.ones((2, 2)), np.ones((2, 2)), draws=-1)
