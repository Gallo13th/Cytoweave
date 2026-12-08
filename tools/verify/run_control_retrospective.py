"""Replay the observation-only PLOS S2 retrospective (no pathway/parameter fit)."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from math import exp

from cytoweave.retrospective import ObservationSeries, train_candidates, score_holdout

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / 'tests/fixtures/stage_g_control_replicates.json'
SOURCE = '3b893fac38046c84d16e3c21fb5d86537abfaec7bc6e5d7c0dbad5f624c4e2f5'


def run(fixture=FIXTURE):
    raw = fixture.read_bytes()
    projection_hash = hashlib.sha256(raw).hexdigest()
    if projection_hash != 'bcddc40de2b29270ed3c4636af85163e302bf69e5b2e37b4f36bd3779e7f4fb0':
        raise ValueError('Control projection changed; verify the source cells before scoring')
    f = json.loads(raw)
    if f['organism']['scientific_name'] != 'Anopheles gambiae' or any(s['condition'] != 'dsGFP control' for s in f['samples']):
        raise ValueError('Requires mosquito dsGFP control columns')
    if f['source']['sha256'] != SOURCE:
        raise ValueError('Unexpected source workbook')
    # Rep labels are not longitudinal subjects. Train on two Rep 1 columns;
    # independently compare early distributions in the other control columns.
    cols = {(float(s['time_h']),str(s['repeat_label'])): i for i,s in enumerate(f['samples'])}
    expected = {(t,r) for t in (6.,24.,38.) for r in ('1','2','3')}
    if set(cols) != expected or len(f['samples']) != 9:
        raise ValueError('Unexpected control design')
    def y(a,t,r): return f['values'][a][cols[t,r]]
    analytes = ('UMP','UDP','UTP','UDP_glucose')
    train = train_candidates([ObservationSeries(a,(6.,24.),(y(a,6.,'1'),y(a,24.,'1'))) for a in analytes])
    scored = {r:score_holdout(train,[ObservationSeries(a,(38.,),(y(a,38.,r),)) for a in analytes]).to_dict() for r in ('1','2','3')}
    rows = {}
    for a in analytes:
        fit = next(x for x in train.to_dict()['analytes'] if x['analyte_id']==a)
        scores = [next(x for x in s['analytes'] if x['analyte_id']==a)['points'][0] for s in scored.values()]
        ratio = y(a,24.,'1')/y(a,6.,'1')
        other = median(y(a,24.,r) for r in ('2','3')) / median(y(a,6.,r) for r in ('2','3'))
        rows[a] = {'train':fit,'control_peak_areas':{str(t):[y(a,t,r) for r in ('1','2','3')] for t in (6,24,38)},
                   'early_fold_rep1':ratio, 'early_fold_other_column_medians':other,
                   'direction_concordant':(ratio>1)==(other>1) if ratio!=1 and other!=1 else None,
                   'prediction_38':scores[0]['median_prediction'], 'persistence_38':scores[0]['baseline_prediction'],
                   'holdout_median_fold_error':exp(median(s['median_prediction_abs_log_error'] for s in scores)) if fit['feasible_shapes'] else None,
                   'baseline_median_fold_error':exp(median(s['baseline_abs_log_error'] for s in scores)),
                   'holdout_observations':[s['observed_value'] for s in scores]}
    return {'schema':'cytoweave.retrospective.control-review/v1','study':'10.1371/journal.pbio.3002960','organism':'Anopheles gambiae',
            'fixture_sha256':hashlib.sha256(raw).hexdigest(),'source_sha256':SOURCE,'training_digest':train.digest,
            'analysis_scope':'Retrospective within-study temporal and control-column comparison; not blinded or external validation.',
            'pathway_comparison':'BLOCKED: Drosophila enzyme evidence is not evidence for this mosquito cohort.',
            'training':train.to_dict(),'heldout':scored,'results':rows}


def plot(report,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained'); ts=np.linspace(6,38,161)
    for ax,(a,row) in zip(axes.flat,report['results'].items()):
        traj=[c['amplitude']*np.exp(c['log_slope_per_h']*(ts-6)) for c in row['train']['candidates'] if c['feasible']]
        if traj:
            ax.fill_between(ts,np.min(traj,axis=0),np.max(traj,axis=0),alpha=.2,color='teal',label='candidate range (not CI)')
            for j,z in enumerate(traj): ax.plot(ts,z,color='teal',lw=1,label='retained shape' if j==0 else None)
        ax.plot([24,38],[row['persistence_38']]*2,ls='--',color='gray',label='persistence')
        for j,t in enumerate([6,24,38]):
            v=row['control_peak_areas'][str(t)]; ax.scatter([t],v[:1],color='black' if t<38 else 'darkorange',marker='s',label='training' if j==0 else ('38 h holdout' if j==2 else None)); ax.scatter([t,t],v[1:],marker='x',color='darkorange' if t==38 else 'steelblue',label='other control columns' if j==0 else None)
        ax.set(title=f"{a}: {row['train']['outcome']}",xlabel='Time after oviposition (h)',ylabel='LC-MS peak area (log scale)',yscale='log'); ax.legend(fontsize=7)
    fig.suptitle('Mosquito embryo controls | within-study retrospective, no kinetic fit'); fig.savefig(path,dpi=140); plt.close(fig)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--plot',action='store_true'); args=ap.parse_args()
    report=run(); args.out.mkdir(parents=True,exist_ok=True); (args.out/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');
    if args.plot: plot(report,args.out/'control-observations.png')
    for a,r in report['results'].items(): print(a,r['train']['feasible_shapes'],r['early_fold_rep1'],r['early_fold_other_column_medians'],r['holdout_median_fold_error'],r['baseline_median_fold_error'])
