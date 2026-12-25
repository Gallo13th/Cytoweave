"""Validation-only post-hoc effect-amplitude calibration for the frozen D/F action.

The output-space transform is a diagnostic, not a refit: z = clip(mu0 + c*(x-mu0),0)
for all cells, with mu0 the predicted control mean. c=1 is the unchanged model.
"""
import gc
import os
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import polars as pl

from cell_eval._types import PerturbationAnndataPair
from cell_eval.metrics._anndata import mae, discrimination_score
from cell_eval.metrics._de import de_overlap_metric
from cell_eval._types._de import initialize_de_comparison

from tools.analysis.df_design import CONTROL
from tools.analysis.df_score import KEY, normalize
from tools.analysis.h1_ranks import cached_de


def mismatch_des(truth: pl.DataFrame, pred: pl.DataFrame, arms):
    """Audit-form wrong-pair DES: keep truth sets and pred ranking, change labels."""
    t = truth.to_pandas()
    p = pred.to_pandas()
    ts, pq = {}, {}
    for a in arms:
        g = t[t.target == a]
        ts[a] = set(g.loc[g.fdr.to_numpy() < .05, 'feature'])
        h = p[p.target == a]
        h = h[h.fdr.to_numpy() < .05].copy()
        h['score'] = h['log2_fold_change'].abs()
        pq[a] = h.sort_values('score', ascending=False)['feature'].to_numpy()
    out = []
    for a in arms:
        s = ts[a]
        n = len(s)
        if n == 0:
            continue
        for b in arms:
            if a == b:
                continue
            out.append(len(s.intersection(pq[b][:n])) / n)
    return float(np.mean(out))


def main():
    out = Path(os.environ['DF'])
    d = Path(os.environ['D'])
    cvals = [float(x) for x in os.environ.get('C_VALUES', '0,0.25,0.5,0.75,1,1.25,1.5,2').split(',')]
    pred = ad.read_h5ad(out / 'Validation.h5ad')
    labels = pred.obs[KEY].to_numpy(str)
    genes = pred.var_names.to_numpy(str)
    names = np.array(sorted(set(labels) - {CONTROL}) + [CONTROL])
    assert np.array_equal(names, np.load(d / 'phase2/arc/full_bulk.npz')['levels'].astype(str))
    bulk = np.load(d / 'phase2/arc/full_bulk.npz', allow_pickle=True)
    truth_mean = bulk['mean'].astype(np.float32)
    assert np.array_equal(bulk['genes'].astype(str), genes)
    truth_de = pl.read_parquet(d / 'phase2/arc/full_de.parquet')
    truth_arms = list(names)

    x = normalize(pred.X).toarray()
    np.maximum(x, 0, out=x)
    x = np.asarray(x, dtype=np.float32)
    ctrl = labels == CONTROL
    mu0 = x[ctrl].mean(0, dtype=np.float64).astype(np.float32)
    print('loaded', x.shape, 'mu0', float(mu0.mean()), flush=True)

    summary, details, mismatch = [], [], []
    for c in cvals:
        z = mu0[None, :] + np.float32(c) * (x - mu0[None, :])
        np.maximum(z, 0, out=z)
        obj = ad.AnnData(
            z,
            obs=pd.DataFrame({KEY: labels}, index=np.arange(len(labels)).astype(str)),
            var=pd.DataFrame(index=genes),
        )
        de = cached_de(obj, groupby=KEY, reference=CONTROL, threads=8, is_log1p=True, epsilon=0.0)
        comp = initialize_de_comparison(truth_de, de)
        des = de_overlap_metric(comp, None)
        means = np.stack([z[labels == a].mean(0, dtype=np.float64).astype(np.float32) for a in names])
        pair = PerturbationAnndataPair(
            real=ad.AnnData(truth_mean, obs=pd.DataFrame({KEY: names}, index=names), var=pd.DataFrame(index=genes)),
            pred=ad.AnnData(means, obs=pd.DataFrame({KEY: names}, index=names), var=pd.DataFrame(index=genes)),
            pert_col=KEY, control_pert=CONTROL,
        )
        mae_d = mae(pair)
        pds_d = discrimination_score(pair, metric='l1')
        vals = {k: float(np.mean(list(v.values()))) for k, v in [('des', des), ('mae', mae_d), ('pds', pds_d)]}
        md = mismatch_des(truth_de, de, [a for a in names if a != CONTROL])
        summary.append({'c': c, **vals, 'mismatch_des': md, 'delta_des': vals['des'] - md})
        for a in [a for a in names if a != CONTROL]:
            details.append({'c': c, 'arm': a, 'des': float(des[a]), 'mae': float(mae_d[a]), 'pds': float(pds_d[a])})
        print('c', c, vals, 'mismatch', md, flush=True)
        gc.collect()
    pd.DataFrame(summary).to_csv(out / 'calibration_validation_amplitude_summary.tsv', sep='\t', index=False)
    pd.DataFrame(details).to_csv(out / 'calibration_validation_amplitude_detail.tsv', sep='\t', index=False)


if __name__ == '__main__':
    main()
