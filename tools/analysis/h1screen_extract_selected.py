"""Extract a count H5AD for selected GSE295214 filtered cells, preserving labels."""
import os
from pathlib import Path
import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

H=Path(os.environ['H1SCREEN']); ROOT=Path(os.environ['PAN_H1']); D=Path(os.environ['D'])
names=os.environ.get('SEL','neighbor_donors.npz'); outname=os.environ.get('OUTNAME','pred_neighbor.h5ad')
z=np.load(H/names); sel=z['indices'].astype(np.int64); labels=z['labels'].astype(str)
meta=np.load(H/'cells_meta.npz'); fidx=meta['file_idx'][sel]; col=meta['col'][sel]
o=np.argsort(fidx,kind='stable'); sel=sel[o]; labels=labels[o]; fidx=fidx[o]; col=col[o]
allfiles=sorted((ROOT/'raw').glob('*.h5'))
with h5py.File(allfiles[0],'r') as f:
    ft=f['matrix/features/feature_type'][:].astype(str); nm=f['matrix/features/name'][:].astype(str)
ng=int((ft=='Gene Expression').sum()); vcc=np.loadtxt(D/'phase2/raw/gene_names.csv',dtype=str); vci={g:i for i,g in enumerate(vcc)}
fg=np.full(ng,-1,np.int32)
for i,g in enumerate(nm[:ng]):
    if g in vci: fg[i]=vci[g]
mapped=np.unique(fg[fg>=0]); f2c=np.full(ng,-1,np.int32); src=np.flatnonzero(fg>=0); f2c[src]=np.searchsorted(mapped,fg[src])
indptr=[0]; indices=[]; data=[]
for fi in np.unique(fidx):
    rows=np.flatnonzero(fidx==fi)
    with h5py.File(allfiles[int(fi)],'r') as h:
        m=h['matrix']; ptr=m['indptr'][:].astype(np.int64); ii=m['indices'][:]; dd=m['data'][:]
    for r in rows:
        c=int(col[r]); s,e=ptr[c],ptr[c+1]; j=ii[s:e]; d=dd[s:e]; gm=j<ng; j=j[gm]; d=d[gm]; cm=f2c[j]; ok=cm>=0
        indices.append(cm[ok].astype(np.int32)); data.append(d[ok].astype(np.int32)); indptr.append(indptr[-1]+int(ok.sum()))
X=sparse.csr_matrix((np.concatenate(data),np.concatenate(indices),np.array(indptr,np.int64)),shape=(len(sel),len(mapped)))
obs=pd.DataFrame({'target_gene':labels},index=np.arange(len(sel)).astype(str))
out=ad.AnnData(X,obs=obs,var=pd.DataFrame(index=vcc[mapped])); out.write_h5ad(H/outname)
print(out.shape,'nnz',int(X.nnz),flush=True)
