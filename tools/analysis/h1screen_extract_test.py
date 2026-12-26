"""Extract a fixed-budget H1-screen test panel from GSE295214 filtered cells."""
import json, os
from pathlib import Path
import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

H=Path(os.environ['H1SCREEN']); ROOT=Path(os.environ['PAN_H1']); D=Path(os.environ['D'])
SPLIT=json.load(open(H/'split.json'))
targets=SPLIT['test']; MAX=400; RNG=np.random.default_rng(20261226)
meta=np.load(H/'cells_meta.npz')
a=np.load(H/'arm_stats.npz',allow_pickle=True); arms=a['arms'].astype(str); n=a['n']
ami={x:i for i,x in enumerate(arms)}
# choose up to MAX cells per test target and 400 non-targeting controls
picks=[]; order=[]
for arm in targets:
    ids=np.flatnonzero(meta['arm']==ami[arm]); ids=RNG.choice(ids,size=min(MAX,len(ids)),replace=False); picks.append(ids); order.extend([arm]*len(ids))
ids=np.flatnonzero(meta['arm']==ami['non-targeting']); ids=RNG.choice(ids,size=min(MAX,len(ids)),replace=False); picks.append(ids); order.extend(['non-targeting']*len(ids))
sel=np.concatenate(picks); order=np.array(order)
fidx=meta['file_idx'][sel]; col=meta['col'][sel]
# Rows below are written grouped by sorted file_idx; reorder labels to match.
order=order[np.argsort(fidx,kind='stable')]
print('selected',len(sel),'targets',len(targets),'control',int((order=='non-targeting').sum()),flush=True)
# build common 17,701-gene axis
vcc=np.loadtxt(D/'phase2/raw/gene_names.csv',dtype=str)
with h5py.File(sorted((ROOT/'raw').glob('*.h5'))[0],'r') as f:
    ft=f['matrix/features/feature_type'][:].astype(str); nm=f['matrix/features/name'][:].astype(str)
ng=int((ft=='Gene Expression').sum()); vci={g:i for i,g in enumerate(vcc)}
fg=np.full(ng,-1,np.int32)
for i,g in enumerate(nm[:ng]):
    if g in vci: fg[i]=vci[g]
mapped=np.unique(fg[fg>=0]); print('common genes',len(mapped),flush=True)
f2c=np.full(ng,-1,np.int32); src=np.flatnonzero(fg>=0); f2c[src]=np.searchsorted(mapped,fg[src])
allfiles=sorted((ROOT/'raw').glob('*.h5'))
# group selected cells by source file; preserve row order
order_rows=np.arange(len(sel))
byf={}
for i,fi in enumerate(fidx): byf.setdefault(int(fi),[]).append(i)
indptr=[0]; indices=[]; data=[]
for fi, rows in sorted(byf.items()):
    rows=np.array(rows)
    with h5py.File(allfiles[fi],'r') as h:
        m=h['matrix']; ptr=m['indptr'][:].astype(np.int64); ii=m['indices'][:]; dd=m['data'][:]
    for r in rows:
        c=int(col[r]); s,e=ptr[c],ptr[c+1]; j=ii[s:e]; d=dd[s:e]; gm=j<ng
        j=j[gm]; d=d[gm]; cm=f2c[j]; ok=cm>=0
        indices.append(cm[ok].astype(np.int32)); data.append(d[ok].astype(np.int32)); indptr.append(indptr[-1]+int(ok.sum()))
print('nnz',indptr[-1],flush=True)
X=sparse.csr_matrix((np.concatenate(data),np.concatenate(indices),np.array(indptr,np.int64)),shape=(len(sel),len(mapped)))
obs=pd.DataFrame({'target_gene':order},index=np.arange(len(sel)).astype(str))
out=ad.AnnData(X,obs=obs,var=pd.DataFrame(index=vcc[mapped]))
out.write_h5ad(H/'test_truth.h5ad')
np.savez_compressed(H/'test_truth_meta.npz',targets=np.array(targets),cells=np.array([order]),indices=np.array(sel))
print(out.shape,flush=True)
