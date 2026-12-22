import numpy as np
import pytest

from cytoweave.parameter_transfer import SharedGaussian, factor
from tools.analysis.parameter_examples import predict, leave_temperature


def test_blocks_equal_full_gls_and_revisions():
    rng = np.random.default_rng(25)
    m = np.array([1.0, -0.4])
    C = np.array([[1.0, 0.7], [0.7, 1.5]])
    H = np.zeros((4, 4))
    H[:2, :2] = np.linalg.inv(C)
    h = H @ np.r_[m, 0, 0]
    blocks = []
    for i in range(2):
        A = rng.normal(size=(7, 2))
        B = rng.normal(size=(7, 1))
        R = rng.normal(size=(7, 7))
        R = R @ R.T + np.eye(7)
        y = rng.normal(size=7)
        F = np.column_stack([A, np.zeros((7, 2))])
        F[:, 2 + i] = B[:, 0]
        H += F.T @ np.linalg.solve(R, F)
        h += F.T @ np.linalg.solve(R, y)
        blocks.append(factor(A, y, R, np.hstack([B, B])))
    for order in [(0, 1), (1, 0)]:
        state = SharedGaussian(m, C)
        for i in order:
            state.put(str(i), *blocks[i])
        np.testing.assert_allclose(state.mean, np.linalg.solve(H, h)[:2], atol=1e-12)
        np.testing.assert_allclose(state.cov, np.linalg.inv(H)[:2, :2])
        np.testing.assert_allclose(state.variance([1, 2]), [1, 2] @ state.cov @ [1, 2])
        state.drop("0")
        state.put("1", *blocks[0], replace=True)
        other = SharedGaussian(m, C)
        other.put("test", *blocks[0])
        np.testing.assert_allclose(state.mean, other.mean)
        state.drop("1")
        np.testing.assert_allclose(state.mean, m)
        np.testing.assert_allclose(state.cov, C)


def test_anchor_rank_and_no_double_counting():
    s = SharedGaussian([0, 0], np.eye(2))
    s.put("offset", *factor([[1, 2], [1, 2]], [2, 2], np.eye(2), [[1], [1]]))
    assert s.rank == 0 and not s.estimable([1, 1])
    s.put("sum", *factor([[1, 1]], [1], [[1]]))
    assert s.rank == 1 and s.estimable([2, 2]) and not s.estimable([1, 0])
    old = s.mean
    for args in [
        ("sum", [[1, 2]], [5], False),
        ("sum", [[1]], [1], True),
        ("new", [[1, 2]], [np.inf], False),
    ]:
        with pytest.raises(ValueError):
            s.put(*args[:3], replace=args[3])
        np.testing.assert_equal(s.mean, old)
    x = np.array([[1.0, 0.0]])
    s.put("anchor", x, [2])
    x[:] = 0
    s.drop("offset")
    assert s.rank == 2 and s.estimable([1, 0])
    np.testing.assert_allclose(s.mean, [1, 0], atol=1e-14)
    s.drop("anchor")
    np.testing.assert_allclose(s.mean, old)


def test_block_can_recover_information_lost_by_separate_projection():
    x, z = factor([[0], [1]], [7, 10], [[2, 1], [1, 2]], [[1], [1]])
    np.testing.assert_allclose(x.T @ x, [[0.5]])
    np.testing.assert_allclose(x.T @ z, [1.5])
    for a in (0, 1):
        assert factor([[a]], [7], [[2]], [[1]])[0].shape == (0, 1)
    for R in ([[1, 2], [0, 1]], [[1, 1], [1, 1]], [[1, 2], [2, 1]]):
        with pytest.raises(ValueError):
            factor([[1], [0]], [1, 1], R)


@pytest.mark.parametrize("mode", ["pool", "shape", "scale", "local"])
def test_curve_predictions(mode):
    v = np.array([3.0, 3.0 if mode in ("pool", "scale") else 7.0])
    k = np.array([2.0, 2.0 if mode in ("pool", "shape") else 5.0])
    x = np.array([1.0, 2.0, 2.0, 4.0, 8.0, 0.5, 1.0, 3.0, 6.0])
    g = np.array([0] * 5 + [1] * 4)
    y = v[g] * x / (k[g] + x)
    q = np.array([0.7, 2.0, 3.0, 4.0])
    labels = np.array([1, 0, 1, 0])
    np.testing.assert_allclose(
        predict(x, y, g, q, labels, mode), v[labels] * q / (k[labels] + q), rtol=1e-5
    )
    with pytest.raises(ValueError):
        predict(x, y, g, [1], [2], mode)


def test_analytic_temperature_and_holdout_independence():
    a, b = 1.1, -0.7
    T = np.repeat([300.0, 320.0, 350.0, 330.0], 3)
    t = np.tile([0.0, 1.0, 2.0], 4)
    f = np.exp(-np.exp(a + b * 1000 * (1 / 333.15 - 1 / T)) * t)
    pred, coef = leave_temperature(T, t, f, 350.0)
    np.testing.assert_allclose(pred, f[T == 350])
    np.testing.assert_allclose(coef, [a, b])
    f[T == 350] = [0.9, 0.5, 0.2]
    np.testing.assert_equal(leave_temperature(T, t, f, 350.0)[0], pred)
    with pytest.raises(ValueError):
        leave_temperature(T[:6], t[:6], f[:6], 300.0)
