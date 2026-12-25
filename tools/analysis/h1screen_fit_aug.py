"""Fit D/F conditional count parameters on old H1 + new H1-screen train split."""
import os, time
from pathlib import Path
import numpy as np

from tools.analysis.df_fit import sufficient
from tools.analysis.df_kernel import step

H=Path(os.environ['H1SCREEN'])
data=np.load(H/'train_aug.npz',allow_pickle=True)
mp=np.load(H/'map_aug.npz',allow_pickle=True)
groups=mp['groups'];
counts,hits,d,offsets=sufficient(data,groups)
n=np.diff(offsets)
assert (n>0).all()
p=counts/counts.sum(1,keepdims=True)
detection=hits/n[:,None]
shape=(len(p),2,p.shape[1])
theta=np.zeros(shape); theta[:,0]=np.log(counts+.5); theta[:,0]-=theta[:,0].mean(1,keepdims=True)
m=np.zeros_like(theta); v=np.zeros_like(theta); tail=np.zeros_like(theta)
steps=int(os.environ.get('STEPS','1024')); tail_n=int(os.environ.get('TAIL','256')); rate=float(os.environ.get('RATE','0.04')); seed=int(os.environ.get('SEED','20261226')); max_attempts=int(os.environ.get('MAX_ATTEMPTS','100000'))
print('shape',shape,'steps',steps,'rate',rate,'cells',int(n.sum()),flush=True)
start=time.monotonic(); att=[]
for it in range(1,steps+1):
    rr=rate*np.sqrt(1-.999**it)/(1-.9**it)
    a=step(theta,m,v,p,detection,d,offsets,it,seed,rr,max_attempts)
    if a.min()<=0: raise ArithmeticError(f'sampling failure {it} {a.min()}')
    att.append(a)
    if it>steps-tail_n: tail+=theta/tail_n
    if it%16==0 or it==1:
        print(it,round(time.monotonic()-start,1),a.mean(),np.abs(theta).max(),flush=True)
out=H/'F_aug.npz'
np.savez(out,theta=tail,genes=data['genes'],source=mp['source'],arms=data['arms'],groups=groups,mean=mp['mean'],terms=np.load(H/'design_aug.npz',allow_pickle=True)['terms'],include=mp['include'])
print('saved',out,float(time.monotonic()-start),'mean proposals',float(np.mean(att)),'max',int(np.max(att)),flush=True)
