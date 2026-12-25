"""Build the old-VCC + new-H1-screen (VCC-target-free) augmented D/F training set."""
import json, os
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd

from tools.analysis.df_support import weights
DF=Path(os.environ['DF']); H=Path(os.environ['H1SCREEN']); D=Path(os.environ['D'])
split=json.load(open(H/'split.json')); new_train=split['train']
a=np.load(H/'arm_stats.npz',allow_pickle=True); arms_new=a['arms'].astype(str); n_new=a['n'].astype(int); C_new=a['counts']; H_new=a['hits']
an={x:i for i,x in enumerate(arms_new)}
old=np.load(DF/'train.npz',allow_pickle=True); old_arms=old['arms'].astype(str); _design=np.load(DF/'design.npz',allow_pickle=True); terms=_design['terms'].astype(str); _oa=_design['arms'].astype(str); _oi={x:i for i,x in enumerate(_oa)}; zold=_design['z'][[_oi[x] for x in old_arms]]
dn=np.load(H/'design_new.npz',allow_pickle=True); dn_arms=dn['arms'].astype(str); dn_z=dn['z']; di={x:i for i,x in enumerate(dn_arms)}
common=ad.read_h5ad(H/'test_truth.h5ad',backed='r').var_names.to_numpy(str)
vcc=np.loadtxt(D/'phase2/raw/gene_names.csv',dtype=str); loc=pd.Index(vcc).get_indexer(common); assert (loc>=0).all()
# use the full 18,080 VCC gene axis; the screen's 379 unobserved symbols stay zero.
oc=old['counts']; oh=old['hits']; on=old['n']; od=np.split(old['depths'],np.cumsum(on)[:-1]); assert len(od)==len(old_arms)
# new data on full gene axis
meta=np.load(H/'cells_meta.npz'); order=np.argsort(meta['arm'],kind='stable'); arm_sorted=meta['arm'][order]
assert np.array_equal(np.bincount(arm_sorted,minlength=len(arms_new)),n_new)
nd=np.split(meta['depth'][order],np.cumsum(n_new)[:-1]); assert len(nd)==len(arms_new)
ids=[an[x] for x in new_train]+[an['non-targeting']]
new_names=new_train+['non-targeting__screen']
# old control is renamed; no target-name collision because clean screen targets exclude all VCC targets.
old_names=[('non-targeting__vcc' if x=='non-targeting' else x) for x in old_arms]
assert not (set(old_names)&set(new_names))
# design: add a screen-batch indicator column
z_o=np.c_[zold,np.zeros(len(zold),np.uint8)]
z_n=np.c_[dn_z[[di[x] for x in new_train]],np.ones(len(new_train),np.uint8)]
z_ctrl=np.r_[np.zeros(len(terms),np.uint8),np.ones(1,np.uint8)]
z=np.vstack([z_o,z_n,z_ctrl[None,:]]); terms2=np.concatenate([terms,np.array(['__BATCH_SCREEN__'])])
arms=np.array(old_names+new_names)
counts=np.vstack([oc,C_new[ids]]); hits=np.vstack([oh,H_new[ids]])
n=np.r_[on,n_new[ids]]
d=np.concatenate(od+[nd[i] for i in ids])
assert len(d)==int(n.sum())
assert int(d.sum())==int(counts.sum())
include=z.any(1)
# retain old control and new control; old unannotated targets are excluded exactly as in original D/F.
is_ctrl=np.array([x.startswith('non-targeting') for x in arms])
include=z.any(1)|is_ctrl
print('arms',len(arms),'include',int(include.sum()),'z shape',z.shape,'cells',int(n[include].sum()),flush=True)
np.savez_compressed(H/'train_aug.npz',genes=vcc,arms=arms,n=n,counts=counts,hits=hits,depths=d.astype(np.int32))
np.savez_compressed(H/'design_aug.npz',terms=terms2,arms=arms,z=z.astype(np.uint8),include=include)
np.save(H/'common_genes.npy',common)
# preliminary unique-group count
src,inv=np.unique(z[include],axis=0,return_inverse=True)
print('unique design rows',len(src),'rank?',flush=True)
# mean over non-control included groups (the same convention as original df_support)
groups=np.full(len(z),-1); groups[include]=inv.ravel()
mean=np.bincount(groups[include&~is_ctrl],minlength=len(src)).astype(float); mean/=mean.sum()
w,gap=weights(src.astype(float),z.astype(float),mean)
np.savez_compressed(H/'map_aug.npz',groups=groups,source=src.astype(np.uint8),arms=arms,include=include,mean=mean,w=w.astype(np.float32),gap=gap)
print('w',w.shape,'gap max',gap.max(),'mean sum',mean.sum(),flush=True)
