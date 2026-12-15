import numpy as np
import pytest

from cytoweave.prediction_bounds import affine_bounds, gain_terms, saturation_bounds
from cytoweave.replicate_risk import curve_fit


@pytest.mark.parametrize("target", [-9., 11.])
def test_clipped_and_numeric_check(target):
    z = np.array([0., 1., 2.])
    y = np.array([2., 1., 0.])
    # At slope a, minimizing over intercept leaves SSE 2*(1+a)^2.
    slopes = np.linspace(0., np.sqrt(1.25)-1, 200001)
    half = np.sqrt(np.maximum(0., 2.5-2*(1+slopes)**2)/3)
    pred = 1+(target-1)*slopes
    assert affine_bounds(y, z, target, 2.5) == pytest.approx(
        ((pred-half).min(), (pred+half).max()), abs=1e-6)


def test_exact_fit_and_infeasible():
    z = [0., 1., 2.]
    assert affine_bounds(z, z, 1.5, 0.) == pytest.approx((1.5, 1.5))
    assert affine_bounds(z[::-1], z, 1., 1.9) is None
    assert affine_bounds(z, [1.]*3, 1., 1.) is None
    assert affine_bounds(z, [1.]*3, 1., 5.) == (0., 2.)
    assert affine_bounds(z, [1.]*3, 3., 2.) == (1., np.inf)
    assert affine_bounds(z, [1.]*3, 0., 2.) == (-np.inf, 1.)


def test_gain_terms():
    y = np.array([1., 2., 3.])
    b = y-1
    f = np.array([1., 3., 2.])
    terms = gain_terms(y, b, f)
    assert terms == pytest.approx(dict(alignment=1., energy=5/3, gain=1/3, threshold=1.2))
    assert gain_terms(y, b, b)["threshold"] is None
    for a in (.5, 1.2, 2.):
        gain = np.mean((y-b)**2)-np.mean((y-b-a*(f-b))**2)
        assert gain == pytest.approx(2*a*terms["alignment"]-a*a*terms["energy"])


@pytest.mark.parametrize("peers", [None, [[1., 4., 6., 7., 8.]]])
def test_profile_nested(peers):
    c = np.array([175., 250., 350., 500.])
    y = np.array([2., 4., 5., 5.])
    pred, k, _ = curve_fit(c, y, 95., peers)
    lo = hi = pred
    for slack in (0., .01, 1., 4.):
        result = saturation_bounds(c, y, 95., slack, peers)
        assert any(scale == k and l-1e-7 <= pred <= u+1e-7
                   for scale, l, u in result["intervals"])
        assert result["lower"] <= lo+1e-7 and result["upper"] >= hi-1e-7
        lo, hi = result["lower"], result["upper"]


def test_invalid_design():
    with pytest.raises(ValueError):
        gain_terms([1], [0], [np.nan])
    with pytest.raises(ValueError):
        gain_terms([1], [0], [1, 2])
    with pytest.raises(ValueError):
        affine_bounds([1], [2], 3, -1)
    for target, slack, peers in [(2, 0, None), (4, -1, None), (4, 0, [[1, 2]])]:
        with pytest.raises(ValueError):
            saturation_bounds([1, 2, 3], [1, 3, 5], target, slack, peers)
