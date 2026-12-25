"""Generate augmented D/F predictions for the same H1-screen test panel."""
import json, os
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from tools.analysis.df_kernel import generate
from tools.analysis.df_support import weights
from tools.analysis.df_design import CONTROL

H=Path(os.environ['H1SCREEN']); D=Path(os.environ['D'])
fit=np.load(H/'F_aug.npz',allow_pickle=True); theta=fit['theta']; src=fit['source'].astype(float); mean=fit['mean']; terms=fit['terms'].astype(str)
assert theta.shape[0]==len(src) and theta.shape[2]==18080
dn=np.load(H/'design_new.npz',allow_pickle=True); da=dn['arms'].astype(str); dz=dn['z']; di={x:i for i,x in enumerate(da)}
assert np.array_equal(dn['terms'].astype(str),terms[:-1])
split=json.load(open(H/'split.json')); targets=split['test']
zt=np.vstack([np.r_[dz[di[x]],np.uint8(1)] for x in targets]).astype(np.float32)
ridge=float(os.environ.get('RIDGE','0'))
zctrl=np.r_[np.zeros(len(terms)-1,np.uint8),np.uint8(1)][None,:].astype(np.float32)
if ridge>0:
    center=mean@src; base=src-center; A=base@base.T
    K=ridge*np.eye(len(A))
    T2=zt- center; RHS=T2@base.T; W=np.linalg.solve(A+K,RHS.T).T; w=W+(1-W.sum(1,keepdims=True))*mean
    Tg=zctrl-center; wc=(np.linalg.solve(A+K,(Tg@base.T).T).T)[0]; wc=wc+(1-wc.sum())*mean
    gap=np.linalg.norm(zt-w@src,axis=1)
    print('ridge',ridge,'w',np.abs(w).max(),np.abs(w).sum(1).max(),'gapq',np.quantile(gap,[.5,.9,1]),flush=True)
else:
    w,gap=weights(src,zt,mean); print('w',w.shape,'gap',np.quantile(gap,[.5,.9,1]),flush=True)
    wc,_=weights(src,zctrl,mean); wc=wc[0]
# common gene columns
common=np.load(H/'common_genes.npy',allow_pickle=True).astype(str); vcc=np.loadtxt(D/'phase2/raw/gene_names.csv',dtype=str); loc=pd.Index(vcc).get_indexer(common); assert (loc>=0).all()
dep=int(os.environ.get('DEPTH','8642'))
def p_for(v): return (v @ theta.reshape(len(theta),-1)).reshape(2,-1)
blocks=[]; names=[]
for i,t in enumerate(targets):
    x,_=generate(p_for(w[i]),dep,400,20261226+i*400,100000); blocks.append(sparse.csr_matrix(x[:,loc])); names += [t]*400
    if i%25==0: print('gen',i,t,flush=True)
x,_=generate(p_for(wc),dep,400,20261226+len(targets)*400,100000); blocks.append(sparse.csr_matrix(x[:,loc])); names += [CONTROL]*400
out=ad.AnnData(sparse.vstack(blocks,format='csr'),obs=pd.DataFrame({'target_gene':names},index=np.arange(len(names)).astype(str)),var=pd.DataFrame(index=common))
out.write_h5ad(H/(os.environ.get('OUTNAME','pred_aug.h5ad'))); print(out.shape,flush=True)
