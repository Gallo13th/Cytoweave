import numpy as np
import pytest
from cytoweave.detection import detection


def test_identity_and_preservation():
    p = np.array([0., .2, .5, .9, 1.])
    assert np.allclose(detection(p, 0.0, 2.0), p)
    assert np.allclose(detection(p, 3.0, 0.0), p)
    assert np.allclose(detection([0.0, 1.0], 1000.0, 3.0), [0.0, 1.0])


def test_monotonicity_and_broadcast():
    p = np.linspace(0, 1, 6)[:, None]
    h = np.array([-2., 0., 2.])
    y = detection(p, h, 1.5)
    assert y.shape == (6, 3)
    assert np.all(np.diff(y, axis=1) >= 0)
    assert np.allclose(detection(0.3, np.array([0., 1.]), 1.0),
                       detection(np.array([0.3, 0.3]), [0., 1.], 1.0))


def test_composition():
    p = np.array([.01, .2, .7, .99])
    assert np.allclose(detection(detection(p, 0.7, 1.2), -0.3, 1.2),
                       detection(p, 0.4, 1.2))


def test_invalid():
    with pytest.raises(ValueError):
        detection(-0.1, 0, 1)
    with pytest.raises(ValueError):
        detection(1.1, 0, 1)
    with pytest.raises(ValueError):
        detection(np.nan, 0, 1)
    with pytest.raises(ValueError):
        detection(0.5, np.inf, 1)
    with pytest.raises(ValueError):
        detection(0.5, 0, -1)


def test_activation_deactivation_and_row_mass():
    from cytoweave.detection import allocate
    x = np.array([[5, 0, 3], [4, 3, 0]])
    ranks = np.array([[0, 1, 0], [1, 0, 1]])
    k = np.array([1, 2, 1])
    result = allocate(x, ranks, k, np.array([5., 6., 4.]), [.1, .9])
    np.testing.assert_array_equal(result.sum(1), x.sum(1))
    np.testing.assert_array_equal((result > 0).sum(0), k)
    assert result[0, 1] > 0 and result[1, 0] == 0
    assert result.dtype.kind == 'i'
    with pytest.raises(ValueError):
        allocate(x, ranks, k+1, [1., 2., 3.], [.1, .9])
    with pytest.raises(ValueError):
        allocate(x*0, ranks, k, [1., 2., 3.], [.1, .9])


def test_support_required_even_when_positive_mass_too_small():
    from cytoweave.detection import allocate
    out = allocate(np.array([[1., 3.]]), np.zeros((1, 2)), np.ones(2, int),
                   [0., .1], [.5])
    assert out.sum() == 4 and np.all(out >= 1)
