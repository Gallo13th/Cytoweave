import os,json
from pathlib import Path
import numpy as np, pandas as pd
from tools.analysis.df_design import annotations
D=Path(os.environ['D']); H=Path(os.environ['H1SCREEN']); DF=Path(os.environ['DF'])
rng=np.random.default_rng(20261226)
a=np.load(H/'arm_stats.npz',allow_pickle=True); arms=a['arms'].astype(str); n=a['n'].astype(int)
des=np.load(DF/'design.npz',allow_pickle=True); terms=des['terms'].astype(str); zold=des['z']; armsold=des['arms'].astype(str); ti={t:i for i,t in enumerate(terms)}; ai={g:i for i,g in enumerate(armsold)}
s=pd.read_csv(DF/'support.tsv',sep='\t'); v25=set(s[~s.panel.str.contains('control')].arm); v26=set(pd.read_csv(DF.parent/'vcc2026/controls/pert_counts.csv').target_gene)
ann=annotations(D)
oldpat={tuple(zold[ai[x]]) for x in set(s[s.panel=='Training'].arm)}
clean=[x for x in arms if x!='non-targeting' and x not in v25 and x not in v26 and ann.get(x)]
rows={}; pat={}
for x in clean:
 r=np.zeros(len(terms),np.uint8)
 for t in ann[x]:
  j=ti.get(t)
  if j is not None: r[j]=1
 rows[x]=r; pat[x]=tuple(r)
opts=[x for x in clean if n[list(arms).index(x)]>=100 and pat[x] not in oldpat]
print('clean annotated',len(clean),'opts',len(opts),'unique patterns opts',len({pat[x] for x in opts}))
patgroups={}
for x in opts: patgroups.setdefault(pat[x],[]).append(x)
keys=list(patgroups); rng.shuffle(keys)
ntest=200
test_pat=set(keys[:ntest])
test=[x for x in clean if pat[x] in test_pat]
train=[x for x in clean if pat[x] not in test_pat]
print('test targets',len(test),'train',len(train),'test patterns',len(test_pat),'test n min/med/max',n[[list(arms).index(x) for x in test]].min(),np.median(n[[list(arms).index(x) for x in test]]),n[[list(arms).index(x) for x in test]].max())
print('train unique patterns',len({pat[x] for x in train}),'n<20 in train',sum(n[list(arms).index(x)]<20 for x in train))
json.dump(dict(seed=20261226,test=test,train=train,n_test=len(test),n_train=len(train),n_test_patterns=len(test_pat)),open(H/'split.json','w'),indent=2)
np.savez_compressed(H/'design_new.npz',arms=np.array(clean),z=np.stack([rows[x] for x in clean]),terms=terms)
