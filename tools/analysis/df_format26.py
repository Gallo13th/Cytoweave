"""Local VCC 2026 format validation. Synthetic fixture only, never submit it."""
import argparse
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


def validate(path, genes, targets, contexts, plan):
    if len(set(genes))!=plan['genes'] or len(genes)!=plan['genes']:
        raise ValueError("gene reference")
    if len(set(targets))!=plan['arms'] or len(targets)!=plan['arms'] or 'non-targeting' in targets:
        raise ValueError("target reference")
    if tuple(contexts) not in [('A','B','C'),('D','E','F')]:
        raise ValueError("context reference")
    with h5py.File(path) as f:
        obs = ad.io.read_elem(f['obs'])
        var = ad.io.read_elem(f['var'])
        if not obs.index.is_unique or list(var.index)!=list(genes):
            raise ValueError("row ids or gene axis")
        expected = {(c,t):plan['cells'] for c in contexts for t in targets}
        sizes = obs.groupby(['context','target_gene'],observed=True).size().to_dict()
        if len(obs)!=sum(expected.values()) or len(obs)>plan['max_rows'] or sizes!=expected:
            raise ValueError("missing, extra or unmatched group")
        if not isinstance(f['X'],h5py.Group) or f['X'].attrs.get('encoding-type')!='csr_matrix':
            raise ValueError("CSR required")
        x = ad.io.sparse_dataset(f['X'])
        nnz = len(f['X/data'])
        if x.shape!=(len(obs),len(var)) or nnz>plan['max_entries']:
            raise ValueError("shape or density cap")
        for i in range(0,len(obs),2048):
            block = x[i:i+2048]
            v = block.data
            block.check_format(full_check=True)
            if (not block.has_canonical_format or not np.isfinite(v).all()
                    or (v<=0).any() or (v!=np.floor(v)).any()):
                raise ValueError("invalid counts")
            depth = block.sum(axis=1,dtype=np.float64).A1
            if (depth<1).any() or (depth>plan['max_depth']).any():
                raise ValueError("depth")
    return dict(rows=len(obs),genes=len(var),contexts=list(contexts),arms=len(targets),nnz=nnz)


def fixture(root, plan):
    """A sparse shape witness. Gene labels and counts are deliberately artificial."""
    root.mkdir(exist_ok=True)
    genes = [f'FIXTURE{i:05d}' for i in range(plan['genes'])]
    targets = genes[:plan['arms']]
    contexts = ('D','E','F')
    n = len(contexts)*len(targets)*plan['cells']
    rows = np.arange(n)
    cols = (rows*17)%len(genes)
    x = csr_matrix((np.full(n,plan['depth'],dtype=np.int32),(rows,cols)),shape=(n,len(genes)))
    obs = pd.DataFrame(dict(context=np.repeat(contexts,len(targets)*plan['cells']),
                            target_gene=np.tile(np.repeat(targets,plan['cells']),len(contexts))),
                       index=rows.astype(str))
    a = ad.AnnData(x,obs=obs,var=pd.DataFrame(index=genes))
    a.uns['purpose'] = 'FORMAT_ONLY_DO_NOT_SUBMIT'
    path = root/'FORMAT_ONLY.h5ad'
    a.write_h5ad(path)
    (root/'gene_names.csv').write_text('\n'.join(genes)+'\n')
    (root/'pert_counts.csv').write_text('target_gene\n'+'\n'.join(targets)+'\n')
    return validate(path,genes,targets,contexts,plan)


if __name__=='__main__':
    import json
    from .df_design import SPEC
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    print(json.dumps(fixture(args.output,json.loads(SPEC.read_text())['cross'])))
