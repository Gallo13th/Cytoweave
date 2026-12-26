"""Sample 400 donor cells per test target from the selected bounded GO/KEGG neighbor mixture."""
import os,json
from pathlib import Path
import numpy as np

H=Path(os.environ['H1SCREEN']); seed=int(os.environ.get('SEED','4801'))
sp=json.load(open(H/'split.json')); tr=sp['train']; te=sp['test']; ntr=len(tr); nte=len(te)
sel=json.load(open(H/'neighbor_selection.json'))['best']; a=float(sel['a']); t=float(sel['t']); b=float(sel['b'])
print('params',a,t,b,flush=True)
mom=np.load(H/'moments.npz',allow_pickle=True); arms=mom['arms'].astype(str); ai={x:i for i,x in enumerate(arms)}
dn=np.load(H/'design_new.npz',allow_pickle=True); da=dn['arms'].astype(str); dz=dn['z'].astype(np.float32); di={x:i for i,x in enumerate(da)}
Z=dz[[di[x] for x in tr]]; Zte=dz[[di[x] for x in te]]
row_z,group=np.unique(Z,axis=0,return_inverse=True); group=group.ravel(); nr=len(row_z)
members=[np.flatnonzero(group==j) for j in range(nr)]
# unweighted Jaccard only is the selected a=0 candidate
rs=row_z.sum(1); qs=Zte.sum(1); inter=Zte@row_z.T
u=inter/np.maximum(qs[:,None]+rs[None,:]-inter,1); u=np.nan_to_num(u,nan=0.0)
# training cell ids by target (in the same tr order)
meta=np.load(H/'cells_meta.npz'); arm_of=meta['arm']; n_meta=len(arm_of)
# pre-group cells by arm id; local arrays
by_arm={}
for x in tr:
    by_arm[x]=np.flatnonzero(arm_of==ai[x])
# for each design row flattened target ids for uniform target sampling inside the row
row_flat=[]
for m in members: row_flat.append(np.array([int(x) for x in m]))
assert nr==1865 and len(members)==nr
rng=np.random.default_rng(seed)
idx_out=[]; lab_out=[]; run=[]; top_weight=[]; pool_weight=[]
# choose a fixed 400 training-control cells, excluding the 400 test controls
# load corrected test metadata and use its source indices
tm=np.load(H/'test_truth_meta.npz'); tlab=np.array(tm['cells']).ravel(); tidx=np.array(tm['indices'])
test_ctrl=set(tidx[tlab=='non-targeting'].tolist())
ctrl_pool=np.array([i for i in np.flatnonzero(arm_of==ai['non-targeting']) if int(i) not in test_ctrl])
ctrl=rng.choice(ctrl_pool,size=400,replace=False)
# sample 400 donors for each test target
for ii,tn in enumerate(te):
    uu=u[ii].copy(); top=np.argpartition(-uu,15)[:16]; tuv=uu[top]; pos=tuv>0
    e=np.exp((tuv-tuv.max())/t)*pos; e=np.where(pos,e,0); q=e/e.sum() if e.sum()>0 else np.zeros(16)
    h=float(np.max(np.where(pos,tuv,0.0))**b)
    use_nn=rng.random(400)<h
    # sample rows for all 400
    rows=np.empty(400,np.int64)
    if use_nn.any():
        U=rng.random(int(use_nn.sum())); c=np.cumsum(q); rows[use_nn]=top[np.searchsorted(c,U,side='right').clip(0,15)]
    rows[~use_nn]=rng.integers(0,nr,int((~use_nn).sum()))
    # uniform target in selected design row, then uniform cell in target
    target_choice=np.empty(400,np.int32)
    for k,rr in enumerate(rows):
        mem=members[rr]; target_choice[k]=int(mem[rng.integers(len(mem))])
    cell_choice=np.empty(400,np.int64)
    for k,tci in enumerate(target_choice):
        target_name=tr[tci]; arr=by_arm[target_name]; cell_choice[k]=arr[rng.integers(len(arr))]
    idx_out.append(cell_choice); lab_out.extend([tn]*400)
    top_weight.append(q.copy()); pool_weight.append(1-h); run.append(h)
    if ii%25==0: print('sample',ii,tn,'h',round(h,3),'top',tuple(np.round(q[:3],3)),flush=True)
# append 400 control cells at the end, as one shared control group
idx_out=np.concatenate(idx_out+[ctrl]); lab_out=np.array(lab_out+['non-targeting']*400)
np.savez_compressed(H/'neighbor_donors.npz',indices=idx_out,labels=lab_out,params=np.array([a,t,b]),seed=seed)
json.dump(dict(a=a,t=t,b=b,seed=seed,h_mean=float(np.mean(run)),h_min=float(np.min(run)),h_max=float(np.max(run)),control_rows=400),open(H/'neighbor_predict_config.json','w'),indent=2)
print('dropped donors',len(idx_out),len(lab_out),'h mean',np.mean(run),flush=True)
