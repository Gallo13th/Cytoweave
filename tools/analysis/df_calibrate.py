"""Read-only held-block and independent-study calibration after checkpoint freeze."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange

from .df_design import SPEC, CONTROL, sha
from .df_support import verified
from .df_export import checkpoint, params
from .df_kernel import proposal, draw


@njit(parallel=True,cache=True)
def matched(theta, depths, seed, limit):
    cells = np.zeros((len(depths),theta.shape[1]),np.int32)
    attempts = np.empty(len(depths),np.int32)
    for i in prange(len(depths)):
        np.random.seed(seed+i)
        d = depths[i]
        a, z, p = proposal(theta[0],theta[1],d)
        attempts[i] = draw(a,z,d,p,limit,cells[i])
    return cells, attempts


def external(out, fit, effects):
    path = Path(os.environ['WTC'])
    if sha(path)!=json.loads((out/'D.json').read_text())['inputs']['wtc-0.8.npz']:
        raise ValueError("external study changed")
    a = np.load(path)
    name, pool, n, hits = (a[k] for k in ('op','pool','n','hits'))
    ntc = {pool[i]: hits[i]/n[i] for i in np.flatnonzero(name=='NTC')}
    if set(ntc)!=set(pool) or len(ntc)!=sum(name=='NTC'):
        raise ValueError("unpaired WTC control")
    genes = pd.Index(a['genes'])
    keep = ~genes.duplicated(False) & genes.isin(fit['genes'])
    pos = pd.Index(fit['genes']).get_indexer(genes[keep])
    rows = []
    for arm in sorted(effects):
        idx = np.flatnonzero(name==arm)
        if not len(idx):
            continue
        difference = sum(hits[i]-n[i]*ntc[pool[i]] for i in idx)/n[idx].sum()
        mask = genes[keep]!=arm
        y = difference[keep][mask]
        pred = effects[arm][pos][mask]
        rows.append(dict(arm=arm,genes=len(y),cells=int(n[idx].sum()),pools=len(idx),
                         zero_mae=float(np.mean(abs(y))),mae=float(np.mean(abs(y-pred))),
                         corr=float(np.corrcoef(y,pred)[0,1]) if pred.std() and y.std() else None))
    if not rows:
        raise ValueError("no overlap")
    return pd.DataFrame(rows)


def main(out):
    cfg = json.loads(SPEC.read_text())
    fit = checkpoint(out)
    records, bins, pred, effects = [], [], {}, {}
    rng = np.random.default_rng(cfg['seed']+2000000)
    for split in ('held','validation'):
        a = verified(out,split)
        np.testing.assert_array_equal(a['genes'],fit['genes'])
        n, counts, hits = a['n'],a['counts'],a['hits']
        depths = np.split(a['depths'],n.cumsum()[:-1])
        for j,arm in enumerate(a['arms']):
            if arm in pred:
                if arm!=CONTROL:
                    raise ValueError("overlapping query")
                continue
            ds = depths[j]
            # Randomized stratification under the observed depth distribution.
            indexes = np.floor((np.arange(400)+rng.random(400))*len(ds)/400).astype(int)
            d = np.sort(ds)[indexes]
            seed = cfg['seed'] + 3000000 + 400*len(pred)
            x,t = matched(params(fit,arm),d,seed,cfg['max_attempts'])
            if t.min()<=0 or not np.array_equal(x.sum(1),d):
                raise ArithmeticError("bad conditional sample")
            pred[arm] = ((x>0).mean(0), x.sum(0)/x.sum())
            if j%25==0:
                print(split,j,t.max(),flush=True)
        for j,arm in enumerate(a['arms']):
            if arm==CONTROL and split=='validation':
                continue
            prob, comp = pred[arm]
            y = hits[j]/n[j]
            truth = counts[j]/counts[j].sum()
            idx = np.flatnonzero(fit['arms']==arm).item()
            status = 'control' if arm==CONTROL else fit['status'][idx]
            records.append(dict(panel=split,arm=arm,status=status,cells=int(n[j]),
                                detection_mae=np.mean(abs(y-prob)),
                                composition_tv=np.sum(abs(truth-comp))/2,
                                brier=np.mean(prob**2 - 2*prob*y + y),
                                mean_bias=np.mean(prob-y)))
            if arm!=CONTROL:
                effects[arm] = prob-pred[CONTROL][0]
            bucket = np.minimum((prob*10).astype(int),9)
            for k in np.unique(bucket):
                m = bucket==k
                bins.append([split,int(k),int(m.sum()),prob[m].sum(),y[m].sum()])
    r = pd.DataFrame(records)
    r.to_csv(out/'calibration.tsv',sep='\t',index=False)
    b = pd.DataFrame(bins,columns=['panel','decile','pairs','predicted','observed'])
    b = b.groupby(['panel','decile']).sum()
    b[['predicted','observed']] = b[['predicted','observed']].div(b.pairs,axis=0)
    b.to_csv(out/'reliability.tsv',sep='\t')
    w = external(out,fit,effects)
    w.to_csv(out/'external.tsv',sep='\t',index=False)
    print(r.groupby(['panel','status']).mean(numeric_only=True).to_string())
    print('WTC',len(w),w.mean(numeric_only=True).to_dict())
    checkpoint(out)


if __name__=='__main__':
    main(Path(os.environ['DF']))
