"""Compute per-arm mean and second moment of log1p(D_s*count/depth) on the 17,701 common genes.

The depth scale D_s is the median depth of source training control cells, excluding the 400
test-control cells reserved in test_truth_meta. Only split['train'] targets + training controls
are used; test targets are never touched here.
"""
import argparse, os
from pathlib import Path
import h5py
import numpy as np
from scipy import sparse

H=Path(os.environ['H1SCREEN']); ROOT=Path(os.environ['PAN_H1']); D=Path(os.environ['D'])
A=np.load(H/'arm_stats.npz',allow_pickle=True); arms=A['arms'].astype(str); ai={a:i for i,a in enumerate(arms)}
split=__import__('json').load(open(H/'split.json')); train=set(split['train'])|{'non-targeting'}
tm=np.load(H/'test_truth_meta.npz'); test_lab=np.array(tm['cells']).ravel(); test_idx=np.array(tm['indices'])
test_ctrl=set(test_idx[test_lab=='non-targeting'].tolist())
meta=np.load(H/'cells_meta.npz')
ctrl=ai['non-targeting']; is_test_ctrl=np.isin(np.arange(len(meta['arm'])),list(test_ctrl))
# validate control depth scale
cc=np.flatnonzero((meta['arm']==ctrl)&~is_test_ctrl); Dscale=float(np.median(meta['depth'][cc])); print('Dscale',Dscale,'train controls',len(cc),flush=True)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--shard',type=int,default=0); ap.add_argument('--shards',type=int,default=1); args=ap.parse_args()
    allfiles=sorted((ROOT/'raw').glob('*.h5'))
    with h5py.File(allfiles[0],'r') as h:
        ft=h['matrix/features/feature_type'][:].astype(str); nm=h['matrix/features/name'][:].astype(str); ng=int((ft=='Gene Expression').sum())
    vcc=np.loadtxt(D/'phase2/raw/gene_names.csv',dtype=str); vci={g:i for i,g in enumerate(vcc)}
    fg=np.full(ng,-1,np.int32)
    for i,g in enumerate(nm[:ng]):
        if g in vci: fg[i]=vci[g]
    common=np.unique(fg[fg>=0]); f2c=np.full(ng,-1,np.int32); src=np.flatnonzero(fg>=0); f2c[src]=np.searchsorted(common,fg[src])
    assert len(common)==17701
    sums=np.zeros((len(arms),len(common)),np.float32); sqs=np.zeros_like(sums); ns=np.zeros(len(arms),np.int64)
    trainids={ai[x] for x in train}
    for fi in range(args.shard,len(allfiles),args.shards):
        mi=np.flatnonzero((meta['file_idx']==fi)&np.isin(meta['arm'],list(trainids))&~is_test_ctrl)
        if len(mi)==0: continue
        with h5py.File(allfiles[fi],'r') as h:
            m=h['matrix']; ncell=int(m['shape'][1]); ptr=m['indptr'][:].astype(np.int64); idx=m['indices'][:]; dat=m['data'][:]
        cols=meta['col'][mi].astype(np.int64); armg=meta['arm'][mi]; dep=meta['depth'][mi].astype(np.float64)
        # out-cell index for each selected column
        sel=np.full(ncell,-1,np.int32); sel[cols]=np.arange(len(mi),dtype=np.int32)
        cells=np.repeat(np.arange(ncell,dtype=np.int32),np.diff(ptr))
        em=(sel[cells]>=0)&(idx<ng)
        r=sel[cells[em]]; g=f2c[idx[em]]; good=g>=0
        r=r[good]; g=g[good]; v=dat[em][good].astype(np.float32)
        y=np.log1p(v*(Dscale/dep[r]).astype(np.float32))
        Y=sparse.csr_matrix((y,(r,g)),shape=(len(mi),len(common)))
        uniq,inv=np.unique(armg,return_inverse=True); G=sparse.csr_matrix((np.ones(len(mi),np.int32),(inv,np.arange(len(mi)))),shape=(len(uniq),len(mi)))
        C=(G@Y).toarray(); Q=(G@Y.multiply(Y)).toarray()
        sums[uniq]+=C.astype(np.float32); sqs[uniq]+=Q.astype(np.float32); ns[uniq]+=np.bincount(inv,minlength=len(uniq))
        print(fi,allfiles[fi].name,len(mi),flush=True)
    suffix=f'_{args.shard}' if args.shards>1 else ''
    np.savez_compressed(H/f'moments_shard{suffix}.npz' if args.shards>1 else H/'moments.npz',sums=sums,sqs=sqs,n=ns,arms=arms,Dscale=Dscale,common=common)

if __name__=='__main__': main()
