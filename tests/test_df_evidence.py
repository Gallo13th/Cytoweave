"""Check the small published D/F evidence without loading any biology datasets."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'docs/audit/df'


def read(name):
    return json.loads((OUT/name).read_text())


def rows(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f,delimiter='\t'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_df_lineage():
    d, a, f, release = [read(key+'.json') for key in ['D','D-admission','F','release']]
    assert digest(OUT/'protocol.json') == d['protocol_sha256'] == f['protocol_sha256']
    assert a['audit_sha256'] == digest(OUT/'D.json')
    assert a['support_sha256'] == digest(OUT/'support.tsv')
    assert f['admission_sha256'] == digest(OUT/'D-admission.json')
    assert f['solver_sha256'] == digest(ROOT/'tools/analysis/df_fit.py')
    assert f['sampler_sha256'] == digest(ROOT/'tools/analysis/df_kernel.py')
    assert f['fit_sha256'] == release['files']['F.npz']['sha256']
    assert f['cells']==a['fit_cells']==release['fit_cells'] and f['steps']==read('protocol.json')['steps']
    for name, record in release['files'].items():
        if name.endswith(('.json','.tsv')):
            assert digest(OUT/name)==record['sha256']
    assert d['blocks']['train']['controls']+d['blocks']['held']['controls']==d['shared_control_cells']
    assert d['blocks']['held']['controls']==d['blocks']['validation']['controls']
    assert d['inputs']['wtc-0.8.npz']==a['external_sha256']


def test_df_rows_metrics_and_failure_status():
    release = read('release.json')
    support = rows('support.tsv')
    assert len(support)==len({r['arm'] for r in support})==301
    for panel in ('Validation','Test'):
        labels = {r['arm'] for r in support if r['panel']==panel}
        arms = rows(panel+'.tsv')
        assert labels|{'non-targeting'}=={r['target_gene'] for r in arms}
        assert len(arms)==release['panels'][panel]['replayed']
        assert all(int(r['total'])==400*53912 for r in arms)
        assert sum(int(r['nnz']) for r in arms)==release['panels'][panel]['nnz']
    validation = sorted(r['arm'] for r in support if r['panel']=='Validation')
    scores = {}
    for label in ('F','pooled','zero'):
        data = sorted(rows(label+'-scores.tsv'),key=lambda row:row['arm'])
        assert [r['arm'] for r in data]==validation
        keys = ('des','mae','pds')
        scores[label] = np.array([[float(row[k]) for k in keys] for row in data])
        np.testing.assert_allclose(scores[label].mean(0),[release['scores'][label][k] for k in keys])
    for label in ('zero','pooled'):
        wins = (scores['F']-scores[label])*[1,-1,1] > 0
        assert wins.all(1).sum()==release['comparisons'][label]['joint_wins']
        assert wins.sum(0).tolist()==[release['comparisons'][label]['wins'][k] for k in keys]
    assert release['mae_gate'] == all(scores['F'][:,1].mean()<=scores[k][:,1].mean()
                                      for k in ('zero','pooled'))
    wtc = rows('external.tsv')
    assert len(wtc)==release['independent']['arms']
    assert sum(float(r['mae'])<float(r['zero_mae']) for r in wtc)==release['independent']['wins']


def test_handbook_task_columns():
    tasks = [r['task'] for r in rows('../challenge-matrix.tsv')]
    text = (ROOT/'docs/aivc-model.md').read_text()
    section = text.split('## 5　',1)[1].split('### ',1)[0]
    table = [line.strip('|').split('|') for line in section.splitlines()
             if line.startswith('| ') and not line.startswith('| 任务 ID')]
    assert sorted(r[0].strip() for r in table)==sorted(tasks)
    assert all(len(row)==4 and all(col.strip() for col in row) for row in table)
