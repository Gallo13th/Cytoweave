"""Stage D. Audit existing Arc sources, isolate study blocks and freeze sufficient statistics."""
import base64
import hashlib
import json
import os
from pathlib import Path

import anndata as ad
import google_crc32c
import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from .phase2_arc import CHECK, CONTROL, iter_blocks

ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT / 'docs/audit/df/protocol.json'


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def annotations(d):
    h = pd.read_table(d/'replicate-study/hgnc.tsv', usecols=['symbol','ensembl_gene_id','status'])
    h = h[h.status == 'Approved'].dropna()
    h = h[~h.symbol.duplicated(False) & ~h.ensembl_gene_id.duplicated(False)]
    ids = dict(zip(h.ensembl_gene_id, h.symbol))
    k = d/'knowledge'
    term = pd.read_table(k/'go_terms.tsv')
    go = pd.read_table(k/'go_members.tsv.gz')
    go = go[go.term.isin(term.loc[term.namespace == 'biological_process','term'])]
    pathways = pd.read_table(k/'path_members.tsv').rename(columns={'path':'term'})
    data = pd.concat([go[['term','id']],pathways[['term','id']]])
    return {ids[v]: set(x.term) for v,x in data.groupby('id') if v in ids}


def aggregate(f, obs, masks, genes):
    levels, inv = np.unique(obs.target_gene.to_numpy(str), return_inverse=True)
    depth = np.zeros(len(obs), np.int64)
    totals = np.zeros((2,len(levels),len(genes)),np.int64)
    hits = np.zeros_like(totals)
    for start,x in iter_blocks(f['X'], 2048):
        x.sum_duplicates()
        x.eliminate_zeros()
        x = x.astype(np.int64)
        n = x.shape[0]
        sl = slice(start,start+n)
        depth[sl] = x.sum(axis=1).A1
        mat = csr_matrix((np.ones(n,dtype=np.int64),
                          (inv[sl] + masks[sl]*len(levels),np.arange(n))),
                         shape=(len(levels)*len(totals),n))
        totals += (mat @ x).toarray().reshape(totals.shape)
        x.data.fill(1)
        hits += (mat @ x).toarray().reshape(hits.shape)
    if depth.min() < 1:
        raise ValueError("empty cell")
    for j in range(len(totals)):
        sel = masks == j
        labels = inv[sel]
        n = np.bincount(labels,minlength=len(levels))
        if not n.min() or np.any(hits[j]>n[:,None]):
            raise ValueError("missing arm or corrupt detection counts")
        row_depths = depth[sel][np.argsort(labels,kind='stable')]
        np.testing.assert_array_equal(totals[j].sum(1),
                                      np.add.reduceat(row_depths,np.r_[0,n.cumsum()[:-1]]))
        yield dict(genes=genes,arms=levels,n=n,depths=row_depths,counts=totals[j],hits=hits[j])


def main():
    d = Path(os.environ['D'])
    raw = d/'phase2/raw'
    out = Path(os.environ['DF'])
    out.mkdir(exist_ok=True)
    if (out/'D.json').exists():
        raise FileExistsError("use a fresh stage directory")
    spec = json.loads(SPEC.read_text())
    report = {'protocol_sha256':sha(SPEC),'inputs':{},'blocks':{},'outputs':{}}
    files = ['knowledge/go_terms.tsv','knowledge/go_members.tsv.gz','knowledge/path_members.tsv',
             'replicate-study/hgnc.tsv','phase2/raw/gene_names.csv']
    files += ['phase2/raw/pert_counts_'+split+'.csv' for split in CHECK]
    for rel in files:
        report['inputs'][rel] = sha(d/rel)
    genes = np.array((raw/'gene_names.csv').read_text().splitlines())
    assert len(genes) == len(set(genes)) == spec['h1']['genes']
    queries = {s:pd.read_csv(raw/f'pert_counts_{s}.csv').set_index('target_gene').n_cells
               for s in CHECK}
    assert sum(map(len,queries.values())) == len(set().union(*(set(t.index) for t in queries.values())))
    for split in ['Validation','Test']:
        assert len(queries[split]) == spec['h1'][split.lower()]
    annotation = annotations(d)
    names = sorted(set().union(*(set(t.index) for t in queries.values()))) + [CONTROL]
    cols = sorted(set().union(*(annotation.get(g,set()) for g in names)))
    z = np.array([[k in annotation.get(g,()) for k in cols] for g in names],dtype=np.uint8)
    np.savez_compressed(out/'design.npz',genes=genes,arms=names,terms=cols,z=z,
                        **{s:np.array(sorted(t.index)) for s,t in queries.items()})
    for split in ['Training','Validation']:
        path = raw/f'adata_{split}.h5ad'
        crc = google_crc32c.Checksum()
        with path.open('rb') as stream:
            for chunk in iter(lambda:stream.read(8<<20),b''):
                crc.update(chunk)
        if (path.stat().st_size, base64.b64encode(crc.digest()).decode()) != CHECK[split]:
            raise ValueError("Arc CRC mismatch")
        report['inputs'][path.name] = CHECK[split]
        with h5py.File(path) as f:
            np.testing.assert_array_equal(f['var/_index'].asstr()[:],genes)
            obs = ad.io.read_elem(f['obs'])
            ids = set(obs.index)
            assert len(ids) == len(obs)
            ctrl = set(obs.index[obs.target_gene == CONTROL])
            if split == 'Training':
                training, controls = ids, ctrl
            else:
                assert ids.intersection(training) == ctrl == controls
                report['shared_control_cells'] = len(ctrl)
            batch = obs.batch.astype(str)
            assert batch.str.fullmatch('Flex_[123]_[0-9]{2}').all()
            counts = obs.target_gene.value_counts()
            for a,v in queries[split].items():
                assert counts[a] == v
            assert set(counts[counts>0].index) == set(queries[split].index)|{CONTROL}
            blocks = ['train','held'] if split=='Training' else ['unused','validation']
            mask = batch.str.startswith('Flex_3_').to_numpy().astype(int)
            for j,block in enumerate(aggregate(f,obs,mask,genes)):
                label = blocks[j]
                if label == 'unused':
                    continue
                q = block['arms'] == CONTROL
                if label=='held':
                    controls_stats = [block[k][q] for k in ('n','counts','hits')]
                if label=='validation':
                    for k,v in zip(('n','counts','hits'), controls_stats):
                        np.testing.assert_array_equal(block[k][q],v)
                dest = out/f'{label}.npz'
                np.savez_compressed(dest,**block)
                report['blocks'][label] = dict(cells=int(block['n'].sum()),controls=int(block['n'][q].item()),
                    batches=int(batch[mask==j].nunique()),min_cells=int(block['n'].min()),
                    median_depth=float(np.median(block['depths'])),zero_genes=int((block['counts'].sum(0)==0).sum()))
                print(label,report['blocks'][label],flush=True)
    for label in ['train','held','validation','design']:
        report['outputs'][label] = sha(out/f'{label}.npz')
    report['inputs']['wtc-0.8.npz'] = sha(Path(os.environ['WTC']))
    (out/'D.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    main()
