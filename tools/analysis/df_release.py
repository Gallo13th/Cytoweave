"""Verify one D -> F lineage and summarize only frozen diagnostics."""
from importlib.metadata import version
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .df_design import SPEC, CONTROL, sha
from .df_export import checkpoint, params
from .df_fit import sufficient
from .df_kernel import generate
from .df_support import verified


def summary(out):
    cfg = json.loads(SPEC.read_text())
    d = json.loads((out/'D.json').read_text())
    a = json.loads((out/'D-admission.json').read_text())
    f = json.loads((out/'F.json').read_text())
    model = checkpoint(out)
    if (f['solver_sha256']!=sha(Path(__file__).with_name('df_fit.py')) or
            sha(out/'map.npz')!=a['map_sha256'] or sha(out/'support.tsv')!=a['support_sha256']
            or sha(out/'D.json')!=a['audit_sha256'] or f['steps']!=cfg['steps']):
        raise ValueError("broken lineage")
    design = verified(out,'design')
    counts,hits,depths,offsets = sufficient(verified(out,'train'),np.load(out/'map.npz')['groups'])
    assert len(depths)==a['fit_cells']==f['cells']
    assert model['theta'].shape==(a['rank'],2,cfg['h1']['genes'])
    assert np.isfinite(model['theta']).all()
    assert np.max(np.abs(model['theta'][:,0].mean(1)))<1e-8
    import anndata as ad
    panels = {}
    for name in ('Validation','Test'):
        path = out/f'{name}.h5ad'
        assert sha(path)==(out/f'{name}.sha256').read_text().split()[0]
        x = ad.read_h5ad(path,backed='r')
        log = pd.read_table(out/f'{name}.tsv')
        size = cfg['h1']['cells']
        assert set(log.target_gene)==set(design[name])|{CONTROL}
        assert len(log)==len(design[name])+1
        assert x.shape==(size*len(log),cfg['h1']['genes'])
        np.testing.assert_array_equal(x.var_names,model['genes'])
        np.testing.assert_array_equal(x.obs.target_gene,np.repeat(log.target_gene.to_numpy(),size))
        for j,row in log.iterrows():
            group = x.X[j*size:(j+1)*size]
            assert group.has_canonical_format and group.nnz==row.nnz
            assert group.data.min()>0 and group.dtype.kind in 'iu'
            assert (group.sum(axis=1).A1==cfg['h1']['depth']).all()
            replay,_ = generate(params(model,row.target_gene),cfg['h1']['depth'],1,int(row.seed))
            np.testing.assert_array_equal(group[0:1].toarray(),replay)
        panels[name] = dict(rows=x.n_obs,genes=x.n_vars,nnz=int(log.nnz.sum()),replayed=len(log))
        x.file.close()
    cal = pd.read_table(out/'calibration.tsv')
    assert cal.arm.is_unique and len(cal)==201 and (cal.arm==CONTROL).sum()==1
    wt = pd.read_table(out/'external.tsv')
    assert wt.arm.is_unique and (wt.pools>0).all()
    scores = {}
    for method in ('F','zero','pooled'):
        table = pd.read_table(out/f'{method}-scores.tsv',index_col='arm').sort_index()
        assert table.index.is_unique and set(table.index)==set(design['Validation'])
        assert np.isfinite(table.to_numpy()).all()
        scores[method] = table
    comparisons = {}
    for key in ('zero','pooled'):
        gain = (scores['F']-scores[key]) * pd.Series(dict(mae=-1,des=1,pds=1))
        comparisons[key] = dict(advantage=gain.mean().to_dict(),wins=(gain>0).sum().to_dict(),
                                joint_wins=int((gain>0).all(axis=1).sum()))
    abi = out/'abi26'
    if 'prep complete' not in (abi/'prep.log').read_text():
        raise ValueError('missing local packaging evidence')
    artifacts = ['F.npz','D.json','F.json','D-admission.json','support.tsv','calibration.tsv',
                 'external.tsv','reliability.tsv','F-scores.tsv','zero-scores.tsv','pooled-scores.tsv',
                 'Validation.h5ad','Test.h5ad','Validation.vcc','Test.vcc','abi26/FORMAT_ONLY.vcc']
    files = {p:dict(sha256=sha(out/p),bytes=(out/p).stat().st_size) for p in artifacts}
    if any(not x['bytes'] for x in files.values()):
        raise ValueError("empty artifact")
    return dict(protocol=cfg['schema'],files=files,panels=panels,
                environment={k:version(k) for k in ['numpy','pandas','numba','scipy','anndata',
                                                    'h5py','google-crc32c','cell-eval','pdex']},
                fit_features=a['features'],fit_cells=f['cells'],zero_count_coordinates=int((counts==0).sum()),
                universal_detection_coordinates=int((hits==np.diff(offsets)[:,None]).sum()),
                shared_controls=d['shared_control_cells'],
                scores={k:v.mean().to_dict() for k,v in scores.items()},comparisons=comparisons,
                heldout=cal[cal.arm!=CONTROL].groupby('panel').mean(numeric_only=True).to_dict('index'),
                independent=dict(arms=len(wt),wins=int((wt.mae<wt.zero_mae).sum()),
                                 F=float(wt.mae.mean()),zero=float(wt.zero_mae.mean())),
                mae_gate=bool(all(c['advantage']['mae']>=0 for c in comparisons.values())))


if __name__=='__main__':
    out = Path(os.environ['DF'])
    report = summary(out)
    (out/'release.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(report['scores'],report['comparisons'],report['mae_gate'])
