"""Stage E retrospective only. Evaluate unchanged D/F files on full H1 references."""
import json
import os
from importlib.metadata import version
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import polars as pl
from cell_eval._types import PerturbationAnndataPair
from cell_eval._types._de import initialize_de_comparison
from cell_eval.metrics._anndata import mae, discrimination_score
from cell_eval.metrics._de import de_overlap_metric

from .df_design import CONTROL, ROOT, sha
from .df_score import KEY, statistics


def replay(split, directory):
    release = json.loads((ROOT/'docs/audit/df/release.json').read_text())
    d = Path(os.environ['D'])
    path = Path(os.environ['DF']) / f'{split}.h5ad'
    if sha(path) != release['files'][path.name]['sha256']:
        raise ValueError('different action')
    if split == 'Test':
        bulk = d/'comparators/official_observed.npz'
        truth = Path(os.environ['FAST'])/'test.parquet'
        a = np.load(bulk)
        names, x = a['groups'], a['means']
    elif split == 'Validation':
        bulk = d/'phase2/arc/full_bulk.npz'
        truth = bulk.with_name('full_de.parquet')
        a = np.load(bulk)
        names, x = a['levels'], a['mean']
    else:
        raise ValueError('unknown panel')
    pred = ad.read_h5ad(path)
    labels = pred.obs[KEY].to_numpy(str)
    np.testing.assert_array_equal(a['genes'], pred.var_names)
    np.testing.assert_array_equal(names, sorted(set(labels)-{CONTROL})+[CONTROL])
    if len(names) != (101 if split == 'Test' else 51):
        raise ValueError('missing query')
    ref = ad.AnnData(x,obs=pd.DataFrame({KEY:names},index=names),var=pred.var.copy())
    obj, result = statistics(pred.X,labels,a['genes'],names)
    pair = PerturbationAnndataPair(real=ref,pred=obj,pert_col=KEY,control_pert=CONTROL)
    comp = initialize_de_comparison(pl.read_parquet(truth),result)
    scores = pd.DataFrame(dict(des=de_overlap_metric(comp,None),mae=mae(pair),
                               pds=discrimination_score(pair,metric='l1')))
    if set(scores.index)!=set(names)-{CONTROL} or not np.isfinite(scores.values).all():
        raise ValueError('missing metrics')
    scores.to_csv(directory/f'{split}.tsv',sep='\t',index_label='arm')
    print(split,scores.mean().to_dict(),flush=True)
    return {p.name:sha(p) for p in (path,bulk,truth)}


if __name__ == '__main__':
    if version('cell-eval')!='0.8.2' or version('pdex')!='0.3.0':
        raise ValueError("wrong protocol")
    out = Path(os.environ['DF'])/'peers'
    out.mkdir(exist_ok=True)
    evidence = {s:replay(s,out) for s in ('Validation','Test')}
    (out/'inputs.json').write_text(json.dumps(evidence,indent=2)+'\n')
