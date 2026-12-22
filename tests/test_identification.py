from itertools import permutations

import numpy as np
import pytest

from cytoweave import identification as ident


def test_duality_and_redundant_measurements():
    # Separated observed positive, observed negative and unobserved categories.
    a = np.array([[1,0,0,0],[0,1,0,0],[1,1,0,0]])
    b = [.3,.5,.8]
    cost = np.array([1,0,1,0])
    interval = ident.bounds(a,b,cost)
    assert (interval.lower.value, interval.upper.value) == pytest.approx((.3,.5))
    for end, sign in [(interval.lower,1),(interval.upper,-1)]:
        np.testing.assert_allclose(a @ end.witness, b)
        assert np.all(sign*(end.dual[0]+end.dual[1:]@a-cost) <= 1e-9)
        assert end.dual @ np.r_[1,b] == pytest.approx(end.value)


def test_simplex_boundary_identifies_despite_rank():
    interval = ident.bounds([[1,1,0]],[0],[1,0,0])
    assert interval.lower.value == interval.upper.value == 0


def test_incompatible_and_failed_solver(monkeypatch):
    with pytest.raises(ident.IncompatibleObservation):
        ident.bounds([[1,1]], [2], [1,2])
    with pytest.raises(ValueError):
        ident.bounds([[1,1]], [1], [1,np.nan])
    def fail(*args, **kwargs):
        raise RuntimeError("solver failed")
    monkeypatch.setattr(ident, "linprog", fail)
    with pytest.raises(RuntimeError):
        ident.bounds([[1,1]], [1], [1,2])


@pytest.mark.parametrize("paired", [0,1,3,5])
def test_enumerated_pairings(paired):
    x, y = np.array([0,1,0,1,1]), np.array([0,2,1,0,2])
    c = np.array([[1.,-3.,4.],[-1.,5.,2.]])
    known = np.zeros_like(c, dtype=int)
    np.add.at(known, (x[:paired],y[:paired]), 1)
    r = ident.coupling_bounds(np.bincount(x),np.bincount(y),c,known)
    values = [c[x,list(y[:paired])+list(rest)].mean() for rest in permutations(y[paired:])]
    for end, ref in [(r.lower,min(values)),(r.upper,max(values))]:
        assert end.value == pytest.approx(ref)
        assert np.all(end.witness >= known)
        np.testing.assert_array_equal(end.witness.sum(1), np.bincount(x))
        np.testing.assert_array_equal(end.witness.sum(0), np.bincount(y))


def test_binary_margins():
    r = ident.coupling_bounds([2,1],[1,2],[[0,1],[2,0]])
    assert (r.lower.value, r.upper.value) == pytest.approx((1/3,4/3))


@pytest.mark.parametrize("bad", [[[-1,0],[0,0]],[[.5,0],[0,0]],[[2,0],[0,0]],[[0]]])
def test_invalid_pairs(bad):
    with pytest.raises(ValueError):
        ident.coupling_bounds([1,1],[1,1],np.eye(2),bad)


def test_spatial_mixture_and_additional_marker():
    a = [[0,1,2]]
    for cost, expected in [([0,1,0],(0,1)), ([1,0,-1],(0,0))]:
        r = ident.bounds(a,[1],cost)
        assert (r.lower.value,r.upper.value) == pytest.approx(expected)
    r = ident.bounds(a+[[0,1,0]],[1,.4],[1,0,0])
    assert (r.lower.value,r.upper.value) == pytest.approx((.3,.3))


def test_real_panel_recovery(tmp_path, monkeypatch):
    from tools.analysis import paired_information as study
    monkeypatch.setattr(study, "OUT", tmp_path)
    monkeypatch.setattr(study, "LEVELS", [0,50,74,75,86,87,100])
    rows = study.run()
    for name, first in [("PTPRC",75),("both",87)]:
        subset = {r["known"]:r for r in rows if r["model"]==name}
        assert subset[0]["lower"] < 0 < subset[0]["upper"]
        assert subset[first-1]["lower"] <= 0 < subset[first]["lower"]
        assert subset[100]["width"] == pytest.approx(0.)
