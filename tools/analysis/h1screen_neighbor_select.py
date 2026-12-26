"""Leave-one-design-row-out selection of a bounded GO/KEGG neighbor mixture.

Selection uses only split['train'] targets + training controls from moments.npz.
The 261 held-out test targets are not read for hyperparameter selection.
"""
import os,json,itertools
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

H=Path(os.environ['H1SCREEN'])
sp=json.load(open(H/'split.json')); train=sp['train']; train=set(train)
read=np.load(H/'moments.npz',allow_pickle=True); arms=read['arms'].astype(str); ai={a:i for i,a in enumerate(arms)}
n=read['n']; sums=read['sums']; sqs=read['sqs']; Dscale=float(read['Dscale'])
ids=np.array([ai[x] for x in train]); nc=ai['non-targeting']; M=sums[ids]/n[ids,None]; M2=sqs[ids]/n[ids,None]
cmean=sums[nc]/n[nc]; c2=sqs[nc]/n[nc]; cvar=np.maximum(c2-cmean*cmean,0); n0=int(n[nc])
dn=np.load(H/'design_new.npz',allow_pickle=True); da=dn['arms'].astype(str); dz=dn['z']; di={x:i for i,x in enumerate(da)}; Z=dz[[di[x] for x in train]].astype(np.float32)
# design rows (unique annotation vector) and target-uniform row distributions
row_z, group, cnt = np.unique(Z,axis=0,return_inverse=True,return_counts=True); nr=len(row_z); group=group.ravel()
members=[np.flatnonzero(group==j) for j in range(nr)]
row_mean=np.stack([M[m].mean(0) for m in members]).astype(np.float32)
row_m2=np.stack([M2[m].mean(0) for m in members]).astype(np.float32)
pool_mean=row_mean.mean(0); pool_m2=row_m2.mean(0)
print('rows',nr,'train',len(train),'D',Dscale,'N0',n0,flush=True)
# Jaccard, unweighted and IDF weighted
zsum=Z.sum(1); rsum=row_z.sum(1); inter=Z@row_z.T; u1=inter/np.maximum(zsum[:,None]+rsum[None,:]-inter,1)
df=row_z.sum(0); idf=np.log((1+nr)/(1+df))+1
zi=Z*idf; ri=row_z*idf; interw=zi@row_z.T; qsum=zi.sum(1); isum=row_wsum=ri.sum(1)
u2=interw/np.maximum(qsum[:,None]+row_wsum[None,:]-interw,1)
u2=np.nan_to_num(u2,nan=0.0,posinf=0.0)
# fixed random anchors and negatives (all selection is on train only)
rng=np.random.default_rng(4801); anchors=np.sort(rng.choice(len(train),size=min(800,len(train)),replace=False)); na=len(anchors)
# for each anchor choose 31 negative targets whose design row differs
neg=np.empty((na,31),np.int32)
for k,aidx in enumerate(anchors):
    opts=np.flatnonzero(group!=group[aidx]); neg[k]=rng.choice(opts,size=31,replace=False)
truth_effect=(M-cmean).astype(np.float32)
# true DE proxy on full training targets (normal two-sample approximation + BH)
se_true=np.sqrt((M2-M*M)/np.maximum(n[ids,None],1)+cvar/n0+1e-8)
p_true=2*__import__('scipy').stats.norm.sf(np.abs(M-cmean)/se_true)
sig_true=false_discovery_control(p_true,axis=1)<.05
Ntrue=sig_true.sum(1)
print('true proxy DE median',np.median(Ntrue),'mean',Ntrue.mean(),flush=True)
# query true absolute means for anchors; pool MAE scale
A=M[anchors]; At=truth_effect[anchors]; A2=M2[anchors]; Nq=Ntrue[anchors]
LApool=float(np.abs(pool_mean[None,:]-A).mean())
# helper

def candidate_scores(a,t,b):
    u=a*u1+(1-a)*u2
    u=u.copy(); u[np.arange(len(train)),group]=-1.0
    selu=u[anchors]
    idx=np.argpartition(-selu,16,axis=1)[:,:16]
    uv=np.take_along_axis(selu,idx,axis=1)
    pos=uv>0
    # softmax over positive top rows; rows with no positive neighbor fall back to pool
    mx=np.where(pos,uv,-1).max(1,keepdims=True); e=np.exp((uv-mx)/t)*pos
    e=np.where(pos,e,0); den=e.sum(1,keepdims=True); q=np.divide(e,np.where(den>0,den,1),out=np.zeros_like(e)); h=np.where(pos.max(1),np.maximum(uv,0).max(1),0.)**b
    top=idx
    pred=np.empty((na,M.shape[1]),np.float32); pred2=np.empty_like(pred)
    for s in range(0,na,64):
        qq=q[s:s+64]; hh=h[s:s+64]; tt=top[s:s+64]
        wm=(qq[:,:,None]*row_mean[tt]).sum(1); w2=(qq[:,:,None]*row_m2[tt]).sum(1)
        pred[s:s+64]=pool_mean[None,:]+hh[:,None]*(wm-pool_mean[None,:]); pred2[s:s+64]=pool_m2[None,:]+hh[:,None]*(w2-pool_m2[None,:])
    vp=np.maximum(pred2-pred*pred,0)
    pe=pred-cmean[None,:]
    LA=float(np.abs(pred-A).mean())
    # PDS L1 and unit-direction proxies (predicted effect = pred - control mean)
    dself=np.abs(pe-At).mean(1); dselfu=np.abs(pe/np.maximum(np.abs(pe).sum(1,keepdims=True),1e-8)-At/np.maximum(np.abs(At).sum(1,keepdims=True),1e-8)).mean(1)
    lpv=[]; luv=[]
    for k in range(31):
        rn=truth_effect[neg[:,k]]; dn=np.abs(pe-rn).mean(1)
        ru=rn/np.maximum(np.abs(rn).sum(1,keepdims=True),1e-8); du=np.abs(pe/np.maximum(np.abs(pe).sum(1,keepdims=True),1e-8)-ru).mean(1)
        lpv.append((dn<dself).astype(float)+.5*(dn==dself)); luv.append((du<dselfu).astype(float)+.5*(du==dselfu))
    LP=float(np.mean(lpv)); LU=float(np.mean(luv))
    # predicted DE proxy: n=400 per target, normal approximation, BH
    se_pred=np.sqrt((vp+cvar[None,:])/400+1e-8); p_pred=2*__import__('scipy').stats.norm.sf(np.abs(pred-cmean[None,:])/se_pred); sig_pred=false_discovery_control(p_pred,axis=1)<.05
    lfc=np.abs(np.log2((pred+1e-3)/(cmean[None,:]+1e-3))); lfc=np.where(sig_pred,lfc,-np.inf)
    Mpred=sig_pred.sum(1); O=[]; B=[]; LB=[]
    for j in range(na):
        nn=int(Nq[j])
        if nn==0: O.append(0.); B.append(0.)
        else:
            topg=np.argpartition(-lfc[j],nn-1)[:nn]
            O.append(float(sig_true[anchors[j],topg].mean()))
            # fixed 31 wrong-label truth sets, same predicted top-N
            B.append(float(sig_true[neg[j][:,None],topg].mean()))
        LB.append(min(1.,max(0.,np.log((1+Mpred[j])/(1+Nq[j])))/np.log(4)))
    LD=1-float(np.mean(O))+.5*float(np.mean(B)); LBo=float(np.mean(LB))
    J=.45*(.8*LP+.2*LU)+.45*LD+.05*LBo+.05*min(3,LA/(LApool+1e-8))
    return dict(des_proxy=float(np.mean(O)),b_des_proxy=float(np.mean(B)),LP=LP,LU=LU,LD=LD,LB=LBo,mae=LA,LApool=LApool,J=J)

rows=[]
for a,t,b in itertools.product([0.,.5,1.],[.1,.4],[1.,2.]):
    cs=candidate_scores(a,t,b); rows.append(dict(a=a,t=t,b=b,**cs)); print('done',a,t,b,round(cs['J'],5),round(cs['des_proxy'],4),round(cs['LP'],4),flush=True)
d=pd.DataFrame(rows).sort_values('J'); d.to_csv(H/'neighbor_selection.tsv',sep='\t',index=False)
best=d.iloc[0]; json.dump(dict(best={k:(float(v) if k not in ['a','t','b'] else float(v)) for k,v in best.items()},selection='leave-one-design-row-out on 800 random training targets',seed=4801,anchors=na),open(H/'neighbor_selection.json','w'),indent=2)
print(d.head(5).to_string(index=False)); print('BEST',best.to_dict(),flush=True)
