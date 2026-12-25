"""Frozen H1 Validation only. Score held Flex_3, with independent training baselines."""
import os
from pathlib import Path
from importlib.metadata import version

import anndata as ad
import numpy as np
import pandas as pd
from cell_eval._types import PerturbationAnndataPair
from cell_eval.metrics._anndata import mae, discrimination_score
from cell_eval.metrics._de import de_overlap_metric
from cell_eval._types._de import initialize_de_comparison

from .df_design import CONTROL, sha
from .df_export import checkpoint
from .h1_ranks import cached_de

KEY = 'target_gene'


def normalize(x):
    depth = x.sum(axis=1).A1.astype(float)
    if depth.min()<1:
        raise ValueError("zero depth")
    a = x.astype(np.float32).multiply((np.median(depth)/depth).astype('f')[:,None]).tocsr()
    np.log1p(a.data,out=a.data)
    return a


def statistics(x, labels, genes, names):
    x = normalize(x)
    obj = ad.AnnData(x.toarray(),obs=pd.DataFrame({KEY:labels},index=np.arange(len(labels)).astype(str)),
                     var=pd.DataFrame(index=genes))
    means = np.stack([obj.X[labels==arm].mean(0,dtype=float) for arm in names])
    de = cached_de(obj,groupby=KEY,reference=CONTROL,threads=6,is_log1p=True,epsilon=0.)
    bulk = ad.AnnData(means,obs=pd.DataFrame({KEY:names},index=names),var=obj.var.copy())
    return bulk,de


def main():
    if version('cell-eval')!='0.8.2' or version('pdex')!='0.3.0':
        raise ValueError("wrong protocol")
    out = Path(os.environ['DF'])
    d = Path(os.environ['D'])/'phase2/raw'
    fit = checkpoint(out)
    path = out/'Validation.h5ad'
    if sha(path)!=(out/'Validation.sha256').read_text().split()[0]:
        raise ValueError("action digest")
    pred = ad.read_h5ad(path)
    labels = pred.obs[KEY].to_numpy(str)
    names = np.array(sorted(set(labels)-{CONTROL})+[CONTROL])
    genes = fit['genes']
    np.testing.assert_array_equal(pred.var_names,genes)
    real = ad.read_h5ad(d/'adata_Validation.h5ad',backed='r')
    np.testing.assert_array_equal(real.var_names,genes)
    take = real.obs.batch.astype(str).str.startswith('Flex_3_').to_numpy()
    y = real.obs.loc[take,KEY].to_numpy(str)
    assert len(y)==35068 and set(y)==set(names)
    print('held reference',len(y),flush=True)
    ref, truth = statistics(real[take].X,y,genes,names)
    real.file.close()

    def evaluate(name,x):
        obj, result = statistics(x,labels,genes,names)
        pair = PerturbationAnndataPair(real=ref,pred=obj,pert_col=KEY,control_pert=CONTROL)
        comp = initialize_de_comparison(truth,result)
        scores = pd.DataFrame(dict(des=de_overlap_metric(comp,None),mae=mae(pair),
                                   pds=discrimination_score(pair,metric='l1')))
        if set(scores.index)!=set(names)-{CONTROL} or not np.isfinite(scores.values).all():
            raise ValueError('missing validation metrics')
        scores.to_csv(out/f'{name}-scores.tsv',sep='\t',index_label='arm')
        print(name,scores.mean().to_dict(),flush=True)

    evaluate('F',pred.X)
    train = ad.read_h5ad(d/'adata_Training.h5ad',backed='r')
    np.testing.assert_array_equal(train.var_names,genes)
    ok = ~train.obs.batch.astype(str).str.startswith('Flex_3_').to_numpy()
    negative = train.obs[KEY].to_numpy(str)==CONTROL
    rng = np.random.default_rng(20261225)
    # Disjoint controls for the query and reference sides.
    ctrl = rng.choice(np.flatnonzero(ok & negative),size=len(labels),replace=False)
    pooled = rng.choice(np.flatnonzero(ok & ~negative),size=len(labels),replace=False)
    pooled[labels==CONTROL] = ctrl[labels==CONTROL]
    for tag,ids in [('zero',ctrl),('pooled',pooled)]:
        order = np.argsort(ids)
        evaluate(tag,train[ids[order]].X[order.argsort()])
    train.file.close()


if __name__=='__main__':
    main()
