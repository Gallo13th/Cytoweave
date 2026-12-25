import json, os
from pathlib import Path
import numpy as np

OUT=Path(os.environ['OUT'])
arms0=None; counts=None; hits=None; n=None; file_idx=[]; col=[]; arm=[]; depth=[]; files=[]
for i in range(8):
    z=np.load(OUT/f'arm_stats_{i}.npz'); a=z['arms']
    if arms0 is None:
        arms0=a; counts=np.zeros_like(z['counts']); hits=np.zeros_like(z['hits']); n=np.zeros_like(z['n'])
    assert np.array_equal(a,arms0)
    counts+=z['counts']; hits+=z['hits']; n+=z['n']
    c=np.load(OUT/f'cells_meta_{i}.npz'); file_idx.append(c['file_idx']); col.append(c['col']); arm.append(c['arm']); depth.append(c['depth'])
    files+=json.load(open(OUT/f'file_counts_{i}.json'))['files']
np.savez_compressed(OUT/'arm_stats.npz', arms=arms0, n=n, counts=counts, hits=hits)
np.savez_compressed(OUT/'cells_meta.npz', file_idx=np.concatenate(file_idx), col=np.concatenate(col), arm=np.concatenate(arm), depth=np.concatenate(depth))
json.dump(dict(files=sorted(files,key=lambda x:x['file']), total_filtered=int(n.sum()), n_arms=len(arms0)), open(OUT/'file_counts.json','w'), indent=2)
print('total filtered',int(n.sum()),'arms',len(arms0),'nonzero arms',int((n>0).sum()))
print('n quantiles',np.quantile(n,[0,.25,.5,.75,.9,.99,1]))
print('non-targeting',n[np.where(arms0=='non-targeting')[0][0]])
