import numpy as np
import pytest
from scipy.sparse import csc_matrix

pytest.importorskip("pandas")
from tools.analysis import ifn_transfer as t


def test_aggregate_uint16():
    m = csc_matrix(np.array([[60000, 60000, 0, 5], [100, 200, 300, 400],
                             [50, 0, 50, 0], [7, 8, 9, 10]], dtype=np.uint16))
    counts, shared, full = t.aggregate(m, [0, 1, 2], [0, 1, 2], [0, 2])
    np.testing.assert_array_equal(counts, [120000, 100])
    assert (shared, full) == (120700, 120724)


@pytest.mark.parametrize("cols,genes", [([0,0],[0]), ([0],[1]), ([-1],[0]), ([2],[0])])
def test_indices(cols, genes):
    with pytest.raises(ValueError):
        t.aggregate(csc_matrix(np.eye(2)), cols, [0], genes)


def test_equal_units_and_ties():
    y = np.array([[[1, 1, 2]], [[3, 3, 1]]])
    pred = np.array([[1, 1, 2]])
    rmse, mse, rho = t.scores(y, pred)
    assert rmse == pytest.approx(np.sqrt(1.5))
    np.testing.assert_allclose(mse, [0, 3])
    np.testing.assert_allclose(rho, [[1], [-1]])
    assert np.isnan(t.scores(y, pred*0)[2]).all()
    with pytest.raises(ValueError):
        t.scores(y, pred.T)


def test_components():
    y = np.array([[1., 3.], [3., 1.], [0., 0.]])
    a, b, c = t.components(y, np.array([-1., 1.]))
    np.testing.assert_allclose(a, [4, 4, 0])
    np.testing.assert_allclose(b, [0, 0, 1])
    np.testing.assert_allclose(c, [0, 4, 0])


def test_no_external_access_with_modified_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(t, "LOCK", tmp_path/"fake")
    t.LOCK.write_text("modified")
    monkeypatch.setattr(t, "external", lambda _: pytest.fail("external opened"))
    with pytest.raises(ValueError, match="lock"):
        t.evaluate()
