import numpy as np
import pytest

from cytoweave.replicate_checks import lack_of_fit, paired_risk


def test_cross_product():
    obs, noise, signed = paired_risk([2, 5], [4, 7], [3, 4])
    np.testing.assert_allclose(obs, [0, 4])
    np.testing.assert_allclose(noise, [1, 1])
    np.testing.assert_allclose(signed, [-1, 3])
    np.testing.assert_allclose(signed, obs-noise)


def test_fixed_and_weighted_offset():
    groups = [[1, 3], [5, 7, 9]]
    check = lack_of_fit(groups, [2, 6])
    assert check == pytest.approx((10, 3, 3, 2, .45, 1.3**(-1.5)))
    shifted = lack_of_fit(groups, [12, 16], fit_offset=True)
    assert shifted.lack_df == 1
    assert shifted.lack_ss == pytest.approx(1.2)
    assert shifted.statistic == pytest.approx(.36)
    assert lack_of_fit(np.array([[1, 3], [4, 6]]), [2, 5]).pvalue == 1


@pytest.mark.parametrize("a,b", [([], []), ([1, np.nan], [1, 2]), ([1], [1, 2]),
                                ([[1]], [1])])
def test_invalid_pairs(a, b):
    with pytest.raises(ValueError):
        paired_risk(a, b, b)


@pytest.mark.parametrize("groups,pred", [([[1, 1], [2, 2]], [1, 2]), ([[1], [2]], [1, 2]),
                                         ([[1, np.inf]], [1]), ([[1, 2]], [1, 2]),
                                         ([[], [1, 2]], [1, 2])])
def test_invalid_groups(groups, pred):
    with pytest.raises(ValueError):
        lack_of_fit(groups, pred)
