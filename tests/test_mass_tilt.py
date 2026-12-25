import numpy as np
import pytest
from cytoweave.mass_tilt import tilt


def test_shift_invariance():
    rows = np.array([[1., 2., 0.], [3., 0., 1.]])
    w = np.array([0.5, -1.2, 2.3])
    np.testing.assert_allclose(tilt(rows, w), tilt(rows, w + 137.0), rtol=1e-12, atol=1e-12)


def test_composition():
    rows = np.array([[1., 2., 3.], [0.5, 0., 2.]])
    w1 = np.array([0.2, -0.4, 1.1])
    w2 = np.array([-0.7, 0.3, 0.5])
    np.testing.assert_allclose(tilt(tilt(rows, w1), w2), tilt(rows, w1 + w2), rtol=1e-12, atol=1e-12)


def test_extreme_weights_and_zeros():
    rows = np.array([[0., 1., 2.], [3., 0., 0.]])
    w = np.array([1000., -1000., 1000.])
    out = tilt(rows, w)
    np.testing.assert_allclose(out.sum(axis=1), rows.sum(axis=1))
    assert out[0, 0] == 0 and out[0, 1] == 0
    assert (out[1, 1:] == 0).all()

@pytest.mark.parametrize("rows,w", [
    (np.array([1., 2.]), np.array([0., 1.])),
    (np.array([[1., -1.]]), np.array([0., 1.])),
    (np.array([[0., 0.]]), np.array([0., 1.])),
    (np.array([[1., 2.]]), np.array([0., np.nan])),
])
def test_invalid(rows, w):
    with pytest.raises(ValueError):
        tilt(rows, w)


def test_systematic_rounding_mass_and_expectation():
    from cytoweave.mass_tilt import round_counts
    x = np.tile([.25, 0., 1.5, .25], (4, 1))
    counts = round_counts(x, np.arange(4) / 4)
    np.testing.assert_array_equal(counts.sum(1), [2]*4)
    np.testing.assert_allclose(counts.mean(0), x[0])
    with pytest.raises(ValueError):
        round_counts(x+.1, np.zeros(4))


def test_nonnegative_transfer_excludes_direct():
    from tools.analysis.vcc_sources import train
    y = np.array([[-9., 2., 0.], [0., -3., 2.]])
    direct = y < 0
    a = np.where(direct, 1000., y/2)
    pred, coef = train(y, np.zeros_like(y), [a, -a], direct, [0, 1])
    np.testing.assert_allclose(coef, [2., 0.])
    np.testing.assert_allclose(pred[~direct], y[~direct])
    np.testing.assert_allclose(pred[direct], -6.)
