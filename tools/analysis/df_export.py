"""Stream one H1 count action per query from a frozen D/F checkpoint."""
import json
import os
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from .df_design import CONTROL, SPEC, sha
from .df_kernel import generate
from .df_support import verified


def checkpoint(out):
    meta = json.loads((out/'F.json').read_text())
    if (meta['fit_sha256']!=sha(out/'F.npz') or meta['protocol_sha256']!=sha(SPEC)
            or meta['admission_sha256']!=sha(out/'D-admission.json')
            or meta['sampler_sha256']!=sha(Path(__file__).with_name('df_kernel.py'))):
        raise ValueError('changed checkpoint, design, sampler or D evidence')
    with np.load(out/'F.npz') as model:
        return {k:model[k] for k in model.files}


def params(fit, arm):
    j = np.flatnonzero(fit['arms']==arm).item()
    return (fit['w'][j] @ fit['theta'].reshape(len(fit['theta']),-1)).reshape(2,-1)


def write_blocks(path, genes, obs, blocks):
    """CSR in H5AD. Never materialize a full challenge panel in memory."""
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix('.partial.h5ad')
    ad.AnnData(csr_matrix((len(obs),len(genes)),dtype=np.int32),
               obs=obs,var=pd.DataFrame(index=genes)).write_h5ad(tmp)
    with h5py.File(tmp,'r+') as f:
        x = f['X']
        for key in ('data','indices','indptr'):
            del x[key]
        p = x.create_dataset('indptr',(len(obs)+1,),dtype='i8')
        for key in ('data','indices'):
            x.create_dataset(key,(0,),maxshape=(None,),chunks=(262144,),dtype='i4',
                             compression='lzf',shuffle=True)
        start = stop = 0
        for block in blocks:
            if block.shape[1]!=len(genes) or block.dtype.kind not in 'iu' or block.min()<0:
                raise ValueError("malformed count block")
            a = csr_matrix(block)
            p[start+1:start+a.shape[0]+1] = a.indptr[1:].astype(np.int64) + stop
            for key,values in [('data',a.data),('indices',a.indices)]:
                x[key].resize((stop+a.nnz,))
                x[key][stop:] = values
            start += a.shape[0]
            stop += a.nnz
        if start != len(obs):
            raise ValueError("incomplete action")
    tmp.replace(path)


def export(out, split):
    cfg = json.loads(SPEC.read_text())
    fit = checkpoint(out)
    names = [*verified(out,'design')[split],CONTROL]
    genes = fit['genes']
    plan = cfg['h1']
    n = plan['cells']
    records = []
    def blocks():
        for i,arm in enumerate(names):
            seed = cfg['seed']+1_000_000+(0 if split=='Test' else 100000)+i*n
            x,t = generate(params(fit,arm),plan['depth'],n,seed,cfg['max_attempts'])
            records.append((arm,seed,int(t.max()),int(x.sum()),int(np.count_nonzero(x))))
            if i%10==0:
                print(split,i,records[-1],flush=True)
            yield x
    obs = pd.DataFrame(dict(target_gene=np.repeat(names,n)),index=np.arange(len(names)*n).astype(str))
    path = out/(split+'.h5ad')
    write_blocks(path,genes,obs,blocks())
    with h5py.File(path) as f:
        np.testing.assert_array_equal(ad.io.read_elem(f['obs']).target_gene,obs.target_gene)
        np.testing.assert_array_equal(ad.io.read_elem(f['var']).index.to_numpy(str),genes)
        for i in range(len(names)):
            x = ad.io.sparse_dataset(f['X'])[i*n:(i+1)*n]
            if not x.has_canonical_format or x.data.min()<1 or not (x.sum(1).A1==plan['depth']).all():
                raise ValueError("H5AD round trip failed")
    pd.DataFrame(records,columns=['target_gene','seed','max_proposals','total','nnz']).to_csv(
        out/f'{split}.tsv',sep='\t',index=False)
    (out/f'{split}.sha256').write_text(sha(path)+'  '+path.name+'\n')


if __name__=='__main__':
    import sys
    for split in sys.argv[1:]:
        if split not in ('Validation','Test'):
            raise ValueError("expected Validation or Test")
        export(Path(os.environ['DF']), split)
