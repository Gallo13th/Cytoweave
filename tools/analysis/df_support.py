"""Independent Stage D admission. No outcome-dependent choice of features."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .df_design import CONTROL, SPEC, sha


def weights(source, target, mean):
    """Minimum norm affine extension. mean is the frequency over train interventions."""
    center = mean @ source
    base = source - center
    inverse = np.linalg.pinv(base, rcond=1e-12)
    b = (target - center) @ inverse
    w = b + (1 - b.sum(1,keepdims=True)) * mean
    missing = ~target.any(1)
    w[missing] = mean
    residual = np.linalg.norm(target - w @ source, axis=1)
    return w, residual


def verified(out, key):
    d = json.loads((out/'D.json').read_text())
    if sha(SPEC)!=d['protocol_sha256'] or sha(out/f'{key}.npz')!=d['outputs'][key]:
        raise ValueError("changed source or protocol")
    return np.load(out/f'{key}.npz')


def main():
    out = Path(os.environ['DF'])
    design = verified(out,'design')
    train = verified(out,'train')
    np.testing.assert_array_equal(train['genes'],design['genes'])
    names, z = design['arms'],design['z'].astype(float)
    fit_idx = np.array([np.flatnonzero(names==a).item() for a in train['arms']])
    include = z[fit_idx].any(1) | (train['arms']==CONTROL)
    chosen = fit_idx[include]
    src, inv = np.unique(z[chosen],axis=0,return_inverse=True)
    inv = inv.ravel()
    rank = int(np.linalg.matrix_rank(np.column_stack((np.ones(len(src)),src))))
    if rank != len(src):
        raise ValueError("independent arm optimizer would violate row-space constraints")
    groups = np.full(len(train['arms']), -1)
    groups[include] = inv
    mean = np.bincount(groups[include & (train['arms']!=CONTROL)],minlength=rank).astype(float)
    mean /= mean.sum()
    w, gap = weights(src,z,mean)
    ctrl = np.flatnonzero(names==CONTROL).item()
    w[ctrl] = 0
    w[ctrl,groups[train['arms']==CONTROL].item()] = 1
    gap[ctrl] = 0.
    np.testing.assert_allclose(w[chosen],np.eye(rank)[inv],atol=1e-10)
    status = np.where(gap<1e-9,'in_span','extension')
    status[(~z.any(1)) & (names!=CONTROL)] = 'unmapped'
    panel = np.full(len(names),'control',dtype='<U12')
    for s in ('Training','Validation','Test'):
        panel[np.isin(names,design[s])] = s
    table = pd.DataFrame(dict(arm=names,panel=panel,status=status,terms=z.sum(1).astype(int),
                              residual=gap,weight_l1=np.abs(w).sum(1)))
    table.to_csv(out/'support.tsv',sep='\t',index=False)
    print(table.groupby(['panel','status']).size())
    np.savez(out/'map.npz',groups=groups,w=w,source=src.astype(np.uint8),arms=names,status=status)
    result = dict(rank=rank,features=z.shape[1]+1,fit_cells=int(train['n'][include].sum()),
                  missing=list(train['arms'][~include].tolist()),max_weight_l1=float(np.abs(w).sum(1).max()),
                  map_sha256=sha(out/'map.npz'),audit_sha256=sha(out/'D.json'),
                  support_sha256=sha(out/'support.tsv'),external_sha256=sha(Path(os.environ['WTC'])))
    if result['external_sha256'] != json.loads((out/'D.json').read_text())['inputs']['wtc-0.8.npz']:
        raise ValueError("independent source changed")
    (out/'D-admission.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__ == '__main__':
    main()
