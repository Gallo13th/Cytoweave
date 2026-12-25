import os
from pathlib import Path
import numpy as np, pandas as pd
from tools.analysis.df_design import annotations
D=Path(os.environ['D']); H=Path(os.environ['H1SCREEN']); DF=Path(os.environ['DF'])
a=np.load(H/'arm_stats.npz'); arms=a['arms'].astype(str); n=a['n']; counts=a['counts']; hits=a['hits']
pd_=pd.read_csv(DF/'support.tsv',sep='\t'); v25=set(pd_[~pd_.panel.str.contains('control')].arm)
v26=set(pd.read_csv(DF.parent/'vcc2026/controls/pert_counts.csv').target_gene)
clean=np.array([x for x in arms if x!='non-targeting' and x not in v25 and x not in v26])
print('all arms',len(arms),'clean',len(clean))
nin={x:int(n[list(arms).index(x)]) for x in clean}
for th in [0,20,50,100,200,400]:
 print('n>=',th,sum(v>=th for v in nin.values()))
des=np.load(DF/'design.npz',allow_pickle=True); terms=des['terms'].astype(str); ann=annotations(D)
have=[x for x in clean if ann.get(x)]
print('clean annotated',len(have))
for th in [0,20,50,100,200,400]:
 print('annot n>=',th,sum(nin[x]>=th for x in have))
# old design patterns
old_train_arms=set(pd_[pd_.panel=='Training'].arm); zold=des['z']; armsold=des['arms'].astype(str); idx={x:i for i,x in enumerate(armsold)}
oldpat={tuple(zold[idx[x]]) for x in old_train_arms}
rows=[]
for x in have:
 v=np.zeros(len(terms),np.uint8)
 for t in ann.get(x,()):
  j=np.where(terms==t)[0]
  if len(j): v[j[0]]=1
 rows.append(tuple(v))
newpat=sum(tuple(r) not in oldpat for r in rows)
print('have with new pattern vs old train',newpat,'/ ',len(rows))
print('has old pattern',len({tuple(r) for r in rows}&oldpat))
