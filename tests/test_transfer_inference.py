import numpy as np
from cytoweave.transfer_inference import Transfer


def test_finite_diff():
    rng = np.random.default_rng(0)
    t = np.repeat([0.0, 0.5, 1.2], 2)
    y = 2.0 * (1.0 - np.exp(-0.7 * t)) + 0.01 * rng.standard_normal(t.size)
    m = Transfer(t, y)
    k, h = 0.8, 1e-6
    _, g = m.objective(k)
    fd = (m.objective(k + h)[0] - m.objective(k - h)[0]) / (2 * h)
    assert np.isclose(g, fd, rtol=1e-6, atol=1e-8)


def test_repeated_times():
    m = Transfer([1.0, 1.0, 0.0], [1.0, 1.1, 0.0])
    p, s = m.predict(0.5), m.sensitivity(0.5)
    assert p.shape == (3,)
    assert np.allclose(p[0], p[1])
    assert np.allclose(s[0], s[1])


def test_forced_nonconvergence():
    m = Transfer([0.0, 1.0], [0.0, 1.0])
    r = m.fit(0.5, maxiter=0)
    assert set(r) >= {"k", "nll", "success", "message", "nfev"}
    assert r["success"] is False
    assert r["nfev"] >= 0


def test_selection_boundary_and_replay():
    import pytest
    from tools.verify.p2_inference import sample, evaluate

    m = Transfer([0.0, 1.0, 1.0], [0.0, 0.42, 0.46])
    k = m.fit(0.5)["k"]
    assert abs(k + np.log(0.78)) < 1e-6
    assert sample(m) == sample(m)
    with pytest.raises(ValueError):
        evaluate({}, 1.0, 0.46)
    with pytest.raises(ValueError):
        m.fit(-1)


def test_backend_disagreement_rejected():
    import pytest
    from tools.verify.p2_inference import compare

    m = Transfer([0.0, 1.0, 1.0], [0.0, 0.42, 0.46])

    class Bad:
        def objective(self, k, values):
            return m.objective(k)

        def run(self, k):
            return m.predict(k), m.sensitivity(k) + 1e-3

    with pytest.raises(ArithmeticError):
        compare(m, Bad())


def test_bad_inputs():
    import pytest

    for t, y in [([], []), ([1], [float("nan")]), ([-1], [1]), ([1, 2], [1])]:
        with pytest.raises(ValueError):
            Transfer(t, y)
