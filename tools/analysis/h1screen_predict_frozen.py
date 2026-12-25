"""Generate frozen D/F predictions for the H1-screen design-row holdout."""
import json, os
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from tools.analysis.df_design import CONTROL
from tools.analysis.df_export import checkpoint
from tools.analysis.df_kernel import generate
from tools.analysis.df_support import weights

DF=Path(os.environ['DF']); H=Path(os.environ['H1SCREEN']); D=Path(os.environ['D'])
fit=checkpoint(DF); theta=fit['theta']; src=fit['source'].astype(float); terms=fit['terms'].astype(str)
mp=np.load(DF/'map.npz',allow_pickle=True)
design=np.load(DF/'design.npz',allow_pickle=True); zold=design['z']; arms_old=design['arms'].astype(str); zi={x:i for i,x in enumerate(arms_old)}
train=np.load(DF/'train.npz',allow_pickle=True)
fit_idx=np.array([zi[x] for x in train['arms']]); inc=zold[fit_idx].any(1)|(train['arms']==CONTROL); chosen=fit_idx[inc]
src2,inv=np.unique(zold[chosen],axis=0,return_inverse=True); assert np.array_equal(src2,src.astype(np.uint8))
groups=mp['groups']; mean=np.bincount(groups[inc & (train['arms']!=CONTROL)],minlength=len(src)).astype(float); mean/=mean.sum()
print('old source',src.shape,'mean sum',mean.sum(),flush=True)
dn=np.load(H/'design_new.npz',allow_pickle=True); da=dn['arms'].astype(str); dz=dn['z']; di={x:i for i,x in enumerate(da)}
assert np.array_equal(dn['terms'].astype(str),terms)
split=json.load(open(H/'split.json')); targets=split['test']
zt=np.stack([dz[di[x]] for x in targets]).astype(float)
ridge=float(os.environ.get('RIDGE','0'))
if ridge>0:
    center=mean@src; base=src-center; A=base@base.T; rhs=(zt-center)@base.T
    w=np.linalg.solve(A+ridge*np.eye(len(A)),rhs.T).T; w=w+(1-w.sum(1,keepdims=True))*mean
    zc=np.zeros((1,len(terms))); wc=np.linalg.solve(A+ridge*np.eye(len(A)),((zc-center)@base.T).T).T; wc=(wc+(1-wc.sum(1,keepdims=True))*mean)[0]
    print('ridge',ridge,'test weights',w.shape,flush=True)
else:
    w,resid=weights(src,zt,mean); print('test weights',w.shape,'residual quantiles',np.quantile(resid,[0,.5,.75,.9,.99,1]),flush=True)
    row_old_control=int(np.flatnonzero(fit['arms']==CONTROL)[0]); wc=fit['w'][row_old_control]
# mapped gene columns
vcc=np.loadtxt(D/'phase2/raw/gene_names.csv',dtype=str)
common=ad.read_h5ad(H/'test_truth.h5ad',backed='r').var_names.to_numpy(str)
loc=pd.Index(vcc).get_indexer(common); assert (loc>=0).all()
# build predicted blocks
blocks=[]; names=[]
def p_for(wv):
    return (wv @ theta.reshape(len(theta),-1)).reshape(2,-1)
for i,t in enumerate(targets):
    dep=int(os.environ.get('DEPTH','53912'))
    x,attempts=generate(p_for(w[i]),dep,400,20261226+i*400,100000)
    x=x[:,loc]
    blocks.append(sparse.csr_matrix(x)); names += [t]*400
    if i%25==0: print('gen',i,t,flush=True)
x,attempts=generate(p_for(wc),dep,400,20261226+len(targets)*400,100000); blocks.append(sparse.csr_matrix(x[:,loc])); names += [CONTROL]*400
X=sparse.vstack(blocks,format='csr')
obs=pd.DataFrame({'target_gene':names},index=np.arange(len(names)).astype(str))
out=ad.AnnData(X,obs=obs,var=pd.DataFrame(index=common)); out.write_h5ad(H/(os.environ.get('OUTNAME','pred_frozen.h5ad')))
print(out.shape,flush=True)
