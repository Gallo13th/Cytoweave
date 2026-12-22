import numpy as np
import pytest

from cytoweave.structured_mean import fit_cv, shared_targets


def test_hand_calculation():
    x = np.array([0,2,4])[:,None,None]
    f, w, loss = fit_cv(x, [[1]], [0,1])
    np.testing.assert_allclose(loss, [6,31/6])
    assert w == 1 and f.item() == 1
    assert fit_cv(x, [[1]], [6,0])[1] == 0


def test_shared_targets():
    b = shared_targets([[1,1,0]]*9)
    assert b.shape == (2,3)
    np.testing.assert_allclose(b@np.ones(3), 0)
    x = np.array([[[1,2,3]], [[3,2,5]], [[5,2,10]]])
    f, w, _ = fit_cv(x, b, [0,1,10])
    np.testing.assert_allclose(f[0,2], 6)
    np.testing.assert_allclose(f[0,:2].sum(), 5)
    np.testing.assert_allclose(f[0,0]-f[0,1], 1/(1+w))


@pytest.mark.parametrize("grid", [[1],[-1,0],[0,np.nan],[]])
def test_invalid(grid):
    with pytest.raises(ValueError):
        fit_cv(np.ones((2,1,1)), [[1]], grid)


@pytest.mark.parametrize("b", [[[1,0]],[[1,2]],[[1,np.nan]]])
def test_unusable_set(b):
    with pytest.raises(ValueError):
        shared_targets(b)
