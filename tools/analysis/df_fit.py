"""One precommitted joint Monte Carlo likelihood fit. No evaluation responses."""
import json
import os
import time
from pathlib import Path

import numpy as np

from .df_design import SPEC, sha
from .df_support import verified
from .df_kernel import step


def sufficient(data, groups):
    n = int(groups.max()) + 1
    counts = np.zeros((n, data['counts'].shape[1]),np.int64)
    hits = np.zeros_like(counts)
    depths = [[] for _ in range(n)]
    split = np.split(data['depths'],data['n'].cumsum()[:-1])
    for i, (x,h,d) in enumerate(zip(data['counts'],data['hits'],split,strict=True)):
        g = groups[i]
        if g >= 0:
            counts[g] += x
            hits[g] += h
            depths[g].extend(d)
    offsets = np.r_[0,np.cumsum(list(map(len,depths)))]
    d = np.concatenate(depths)
    np.testing.assert_array_equal(np.add.reduceat(d,offsets[:-1]),counts.sum(1))
    return counts,hits,d,offsets


def main():
    out = Path(os.environ['DF'])
    doc = json.loads((out/'D-admission.json').read_text())
    if sha(out/'D.json')!=doc['audit_sha256'] or sha(out/'map.npz')!=doc['map_sha256']:
        raise ValueError("D evidence changed")
    data = verified(out,'train')
    config = json.loads(SPEC.read_text())
    mapping = np.load(out/'map.npz')
    counts,hits,d,offsets = sufficient(data,mapping['groups'])
    assert len(d)==doc['fit_cells']
    p = counts/counts.sum(1,keepdims=True)
    detection = hits/np.diff(offsets)[:,None]
    shape = (len(p),2,p.shape[1])
    theta = np.zeros(shape)
    theta[:,0] = np.log(counts+.5)
    theta[:,0] -= theta[:,0].mean(1,keepdims=True)
    m,v,tail = [np.zeros_like(theta) for _ in range(3)]
    start = time.monotonic()
    steps = config['steps']
    if (out/'F.npz').exists():
        raise FileExistsError("frozen fit already exists")
    attempts = []
    for iteration in range(1,steps+1):
        rate = config['rate'] * np.sqrt(1-.999**iteration)/(1-.9**iteration)
        a = step(theta,m,v,p,detection,d,offsets,iteration,config['seed'],rate,config['max_attempts'])
        if a.min() <= 0:
            raise ArithmeticError(f"sampling failure {iteration}: {a.min()}")
        attempts.append(a)
        if iteration > steps-config['tail']:
            tail += theta/config['tail']
        if iteration%64==0 or iteration==1:
            print(iteration, round(time.monotonic()-start,2), a.mean(), np.abs(theta).max(),flush=True)
    if not np.isfinite(tail).all():
        raise ArithmeticError("invalid parameters")
    dest = out/'F.npz'
    np.savez(dest,theta=tail,genes=data['genes'],w=mapping['w'],arms=mapping['arms'],
             status=mapping['status'],source=mapping['source'],terms=verified(out,'design')['terms'])
    result = dict(fit_sha256=sha(dest),protocol_sha256=sha(SPEC),
                  admission_sha256=sha(out/'D-admission.json'),shape=shape,
                  cells=len(d),steps=steps,mean_proposals=float(np.mean(attempts)),
                  max_proposals=int(np.max(attempts)),seconds=time.monotonic()-start,
                  solver_sha256=sha(Path(__file__)),sampler_sha256=sha(Path(__file__).with_name('df_kernel.py')))
    (out/'F.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__ == '__main__':
    main()
