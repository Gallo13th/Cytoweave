"""Repair test_truth obs order after the extraction ordering bug.
X rows are grouped by file_idx (stable); obs must be reordered the same way.
"""
import os,json
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd

H=Path(os.environ['H1SCREEN'])
m=np.load(H/'test_truth_meta.npz'); sel=m['indices']; old=np.array(m['cells']).reshape(-1)
meta=np.load(H/'cells_meta.npz'); a=np.load(H/'arm_stats.npz',allow_pickle=True); arms=a['arms'].astype(str)
fidx=meta['file_idx'][sel]
# independent expected labels from metadata
expected = arms[meta['arm'][sel][np.argsort(fidx,kind='stable')]]
wrong = old[np.argsort(fidx,kind='stable')]
obs_old=ad.read_h5ad(H/'test_truth.h5ad',backed='r').obs.target_gene.astype(str).to_numpy()
print('old obs equals original selection order:',np.array_equal(obs_old,old))
print('expected==corrected',np.array_equal(expected,wrong))
print('same labels before/after',np.array_equal(np.sort(obs_old),np.sort(wrong)))
assert np.array_equal(obs_old,old), 'H5 row order is not the old selection order'
assert np.array_equal(expected,wrong)
v=ad.read_h5ad(H/'test_truth.h5ad'); v.obs['target_gene']=pd.Categorical(wrong); v.write_h5ad(H/'test_truth_fixed.h5ad')
print('wrote fixed',v.shape, 'changed rows',int(np.sum(obs_old!=wrong)))
np.savez_compressed(H/'test_truth_meta.npz',targets=m['targets'],cells=np.array([wrong]),indices=np.array(sel))
