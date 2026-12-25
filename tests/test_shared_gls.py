import numpy as np
import pytest
import cytoweave.shared_gls as gls


def test_joint_vs_sequential_independence():
    x = np.array([1.0, -0.5])
    y = np.array([2.0, 0.7])
    v = np.array([1.2, 0.8])
    m, p = 0.3, 2.0
    jm, jp = gls.update(x, y, np.diag(v), m, p)
    sm, sp = m, p
    for xi, yi, vi in zip(x, y, v):
        sm, sp = gls.update([xi], [yi], [[vi]], sm, sp)
    assert np.allclose([jm, jp], [sm, sp])


def test_correlated_known_solution():
    cov = np.array([[2.0, 0.5], [0.5, 1.0]])
    x = np.array([1.0, 2.0])
    y = np.array([0.5, -1.0])
    m, p = 0.0, 1.0
    a = np.linalg.solve(cov, x)
    b = np.linalg.solve(cov, y)
    pp = p + x @ a
    pm = (p * m + x @ b) / pp
    assert np.allclose(gls.update(x, y, cov, m, p), (pm, pp))

@pytest.mark.parametrize("args", [
    ([1, 2], [1], np.eye(2), 0, 1),
    ([1, 2], [1, np.nan], np.eye(2), 0, 1),
    ([1, 2], [1, 2], np.eye(2), 0, 0),
    ([1, 2], [1, 2], np.array([[1, 2], [2, 1]]), 0, 1),
])
def test_malformed_inputs(args):
    with pytest.raises(ValueError):
        gls.update(*args)
