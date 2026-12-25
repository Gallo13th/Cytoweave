import pytest
from cytoweave.mae_gate import select


def test_ties_and_cap():
    a = dict(name="a",des=.2,pds=.6,mae=.03)
    b = dict(a,name="b")
    c = dict(a,name="c",des=.9,pds=.95,mae=.03001)
    assert select([b,c,a],.03,.25,.7)==a
    assert select([a,b],.029,.25,.7) is None
    assert select([a,dict(b,des=.3,pds=.51)],.03,.25,.7)==a
    for rows in [[],[a,a],[dict(a,pds=1.1)],[dict(a,mae=float("nan"))]]:
        with pytest.raises(ValueError):
            select(rows,.03,.25,.7)


def test_project_mean_new_support_and_missing_gene():
    import numpy as np
    from cytoweave.mae_gate import project

    x = np.array([[0., 1., .1],[1., 2., 0.],[0., 1., 0.]])
    ranks = (-x).argsort(axis=0).argsort(axis=0)
    mu = np.array([.8, .5, 0.])
    pred = project(x,ranks,mu,x.mean(0),np.full(3,.5))
    assert (pred>=0).all() and (pred[:,0]>0).sum()>1
    np.testing.assert_allclose(pred.mean(0),mu,atol=1e-6)
