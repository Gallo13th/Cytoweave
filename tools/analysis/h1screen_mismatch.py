import os
from pathlib import Path
import polars as pl
import pandas as pd

def run(d):
 real=pl.read_csv(d/'real_de.csv')
 pred=pl.read_csv(d/'pred_de.csv')
 rt=real.filter(pl.col('fdr')<.05)
 truth={}
 for a,g in rt.group_by('target',maintain_order=False):
  truth[a]=set(g['feature'].to_list())
 pt=pred.filter(pl.col('fdr')<.05).with_columns(pl.col('log2_fold_change').abs().alias('_a')).sort(['target','_a'],descending=[False,True])
 rank={}
 for a,g in pt.group_by('target',maintain_order=False):
  rank[a]=g['feature'].to_list()
 arms=sorted(truth)
 vals=[]; nN=[]
 for a in arms:
  n=len(truth[a]); nN.append(n)
  if n==0: continue
  s=truth[a]
  for b in arms:
   if b==a: continue
   rb=rank.get(b, [])
   vals.append(0.0 if not rb else len(s.intersection(rb[:n]))/n)
 print(d.name,'N median',pd.Series(nN).median(),'mismatch',sum(vals)/len(vals),'n_pairs',len(vals))
 return sum(vals)/len(vals)

for name in os.environ.get('SCORE_DIRS', 'score_frozen_d8642,score_frozen_ridge10,score_aug_ridge10').split(','):
 run(Path(os.environ['H1SCREEN'])/name)
