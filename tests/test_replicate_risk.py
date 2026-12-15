import numpy as np
import pytest

from cytoweave.replicate_risk import context_fit, context_moments, curve_fit, validation_noise


def test_constant_and_separated_contexts():
    for x in (np.ones((4, 3, 2)), np.tile([[1., 2.], [2., 5.]], (4, 1, 1))):
        np.testing.assert_allclose(context_fit(x)["shrink"], x[0])
    a = np.array([[[2.], [0.]], [[0.], [2.]]])
    signal, noise = context_moments(a)
    assert signal[0] == -1 and noise[0] == 1
    np.testing.assert_allclose(context_fit(a)["shrink"], 1.)


def test_moment_estimator_and_loo_ledger():
    x = np.random.default_rng(3).normal(size=(8, 4, 3))
    out = np.stack([context_fit(np.delete(x, i, axis=0))["typed"] for i in range(8)])
    np.testing.assert_allclose(((out-x)**2).mean(0), x.var(0, ddof=1)*8/7)
    signal, _ = context_moments(x)
    d = x-x.mean(axis=1, keepdims=True)
    cross = np.mean([d[i]*d[j] for i in range(8) for j in range(i)], axis=(0, 1))
    np.testing.assert_allclose(signal, cross)


@pytest.mark.parametrize("x", [np.ones((1, 2, 3)), np.ones((2, 1, 1)), np.full((2, 2, 1), np.nan)])
def test_invalid_panel(x):
    with pytest.raises(ValueError):
        context_fit(x)


def test_grid_recovery_and_shared_scale():
    c = np.array([95.,175.,250.,350.,500.,675.,1000.])
    k = np.geomspace(10., 2000., 201)[100]
    y = 1 + 20*(-np.expm1(-c/k))
    for j in range(len(c)):
        keep = np.arange(len(c)) != j
        for others in (None, np.stack([y*.9, y+3])):
            val, scale, weight = curve_fit(c[keep], y[keep], c[j], others)
            assert val == pytest.approx(y[j])
            assert scale == pytest.approx(k)
            assert weight >= 1/np.sqrt(6)
    assert curve_fit(c, -y, 4.)[0] == pytest.approx(-y.mean())


def test_saturated_training_grid_can_amplify_extrapolation():
    c = np.array([175.,250.,350.,500.,675.,1000.])
    k = np.geomspace(10., 2000., 201)[28]
    y = 40-1e3*np.exp(-c/k)
    _, _, norm = curve_fit(c, y, 95.)
    assert norm > 40


def test_invalid_curve():
    for c in ([1, 3, 2], [1, 2, np.nan], [1, 2, 2]):
        with pytest.raises(ValueError):
            curve_fit(c, [1, 2, 3], 4)


def test_reference_noise_cancels_in_shape_and_change():
    cov = np.eye(4)[None,:,:]*2 + 7
    np.testing.assert_allclose(validation_noise(cov), [[9, 1.5, 4]])
    for invalid in (-np.eye(3), np.ones((2, 3)), np.array([[1, 1], [0, 1]])):
        with pytest.raises(ValueError):
            validation_noise(invalid[None])
