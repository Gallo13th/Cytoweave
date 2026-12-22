import math
import numpy as np
import pytest
from cytoweave.design_gain import information, posterior


def test_uninformative():
    mu = np.array([0.0, 0.0])
    sd = np.array([1.0, 1.0])
    assert information(mu, sd) == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(posterior(0.3, mu, sd), [0.5, 0.5], atol=1e-12)


def test_separated():
    mu = np.array([-20.0, 20.0])
    sd = np.array([1.0, 1.0])
    assert information(mu, sd) == pytest.approx(math.log(2.0), abs=1e-6)
    np.testing.assert_allclose(posterior(-20.0, mu, sd), [1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(posterior(20.0, mu, sd), [0.0, 1.0], atol=1e-12)


def test_symmetry():
    mu = np.array([-1.0, 0.5, 2.0])
    sd = np.array([0.7, 1.2, 0.9])
    mi1 = information(mu, sd)
    mi2 = information(mu[::-1], sd[::-1])
    assert mi1 == pytest.approx(mi2, abs=1e-12)

    p1 = posterior(0.4, mu, sd)
    p2 = posterior(0.4, mu[::-1], sd[::-1])
    np.testing.assert_allclose(p1, p2[::-1], atol=1e-12)
    np.testing.assert_allclose(np.sum(p1), 1.0, atol=1e-12)
    assert np.all(np.isfinite(p1)) and np.all(p1 > 0.0)
    assert np.isfinite(mi1) and mi1 >= 0.0


@pytest.mark.parametrize(
    "mu,sd",
    [
        ([0.0], [0.0]),
        ([0.0], [-1.0]),
        ([0.0], [1.0, 2.0]),
        ([[0.0]], [1.0]),
        ([np.nan], [1.0]),
        ([0.0], [np.inf]),
        ([], []),
    ],
)
def test_invalid_mu_sd(mu, sd):
    with pytest.raises(ValueError):
        information(mu, sd)
    with pytest.raises(ValueError):
        posterior(0.0, mu, sd)


def test_invalid_observation_and_nodes():
    mu = [0.0, 1.0]
    sd = [1.0, 1.0]
    for y in (np.nan, np.inf, [0.0]):
        with pytest.raises(ValueError):
            posterior(y, mu, sd)
    for nodes in (0, -1, 2.5, True):
        with pytest.raises(ValueError):
            information(mu, sd, nodes=nodes)
