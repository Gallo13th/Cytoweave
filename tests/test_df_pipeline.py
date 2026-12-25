"""Small deterministic D/F tests. No study files, web requests or training runs."""
import json

import numpy as np
import pandas as pd
import pytest

from cytoweave.panel_law import margins

ad = pytest.importorskip('anndata')
pytest.importorskip('numba')
pytest.importorskip('google_crc32c')
from tools.analysis.df_design import SPEC, CONTROL, aggregate
from tools.analysis.df_export import write_blocks
from tools.analysis.df_fit import sufficient
from tools.analysis.df_format26 import fixture, validate
from tools.analysis.df_kernel import generate, proposal, step
from tools.analysis.df_support import weights


@pytest.mark.parametrize("depth,theta", [
    (1, [[0., 0.], [3., -3.]]),
    (7, [[1., -.2, .1], [-1., .2, 2.]]),
    (12, [[2., 1., .1], [-3., -2., .3]]),
    (20, [[0., 0., 0.], [2., -3., 0.]])
])
def test_conditional_draw_replays_and_matches_normalized_kernel(depth, theta):
    a = np.array(theta)
    lam, z, _ = proposal(*a, depth)
    assert np.sum(lam*(1-z)/(-np.expm1(-lam))) == pytest.approx(depth)
    x, _ = generate(a, depth, 20000, 175)
    np.testing.assert_array_equal(generate(a,depth,25,175)[0],x[:25])
    _, exact = margins(depth,*a)
    for i,row in enumerate(exact):
        emp = np.bincount(x[:,i],minlength=depth+1)/len(x)
        np.testing.assert_allclose(emp,row,atol=.019)


def test_affine_extension_and_missing_annotation():
    source = np.array([[0,0,0],[1,0,0],[0,1,0]],float)
    mean = np.array([0,.5,.5])
    w,r = weights(source,np.array([[1,1,0],[1,1,1],[0,0,0]],float),mean)
    np.testing.assert_allclose(w,[[-1,1,1],[-1,1,1],mean])
    np.testing.assert_allclose(r,[0,1,np.sqrt(.5)],atol=1e-12)
    np.testing.assert_allclose(w.sum(axis=1),1)


def test_block_split_and_merged_likelihood_statistics(tmp_path):
    import h5py
    genes = np.array(["a","b"])
    obs = pd.DataFrame({'target_gene':['x','y',CONTROL]*2},index=list("abcdef"))
    paths = tmp_path/'small.h5ad'
    write_blocks(paths,genes,obs,[np.array([[2,0],[0,3],[1,1]]),np.array([[4,0],[0,4],[2,2]])])
    with h5py.File(paths) as f:
        train, held = list(aggregate(f,obs,np.repeat([0,1],3),genes))
    assert train["counts"].sum()==7 and held["counts"].sum()==12
    x,h,d,o = sufficient(train,np.array([0 if name==CONTROL else 1 for name in train['arms']]))
    np.testing.assert_array_equal(x,[[1,1],[2,3]])
    np.testing.assert_array_equal(h,[[1,1],[1,1]])
    np.testing.assert_array_equal(d,[2,2,3])
    np.testing.assert_array_equal(o,[0,1,3])
    def one():
        t = np.zeros((2,2,2))
        attempts = step(t,t.copy(),t.copy(),x/x.sum(1,keepdims=True),h/np.diff(o)[:,None],
                        d,o,1,104,.01,10000)
        assert min(attempts)>0 and np.isfinite(t).all()
        np.testing.assert_allclose(t[:,0].sum(axis=1),0,atol=1e-12)
        return t
    np.testing.assert_array_equal(one(),one())


def test_strict_three_context_fixture(tmp_path):
    plan = {**json.loads(SPEC.read_text())['cross'],'genes':6,'arms':2,'cells':4}
    report = fixture(tmp_path,plan)
    assert report['rows']==24
    path = tmp_path/'FORMAT_ONLY.h5ad'
    genes = (tmp_path/'gene_names.csv').read_text().splitlines()
    targets = genes[:2]
    def check(**overrides):
        validate(path,genes,targets,('D','E','F'),{**plan,**overrides})
    for bad in ({'max_entries':23},{'max_depth':10},{'cells':3},{'max_rows':23}):
        with pytest.raises(ValueError):
            check(**bad)
    a = ad.read_h5ad(path)
    a.X = a.X.astype(float)
    a.X.data[0] = .5
    a.write_h5ad(path)
    with pytest.raises(ValueError,match='invalid counts'):
        check()
    a.X.data[0] = 1
    a.obs['target_gene'] = CONTROL
    a.write_h5ad(path)
    with pytest.raises(ValueError,match='group'):
        check()
