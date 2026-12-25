"""Score a depth-calibrated Validation prediction against full Validation truth."""
import os
from importlib.metadata import version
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
from tools.analysis.df_score import KEY, statistics

pred_path = Path(os.environ['PRED'])
out = Path(os.environ['DF'])
assert version('cell-eval') == '0.8.2' and version('pdex') == '0.3.0'
pred = ad.read_h5ad(pred_path)
labels = pred.obs[KEY].to_numpy(str)
names = np.array(sorted(set(labels) - {CONTROL}) + [CONTROL])
genes = pred.var_names.to_numpy(str)
assert pred.shape == (len(names) * 400, 18080)
assert (pd.Series(labels).value_counts().to_numpy() == 400).all()
bulk = np.load(Path(os.environ['D']) / 'phase2/arc/full_bulk.npz', allow_pickle=True)
assert np.array_equal(bulk['genes'].astype(str), genes)
assert np.array_equal(bulk['levels'].astype(str), names)
ref, result = statistics(pred.X, labels, genes, names)
truth = pl.read_parquet(Path(os.environ['D']) / 'phase2/arc/full_de.parquet')
pair = PerturbationAnndataPair(real=ad.AnnData(bulk['mean'].astype(np.float32), obs=pd.DataFrame({KEY: names}, index=names), var=pd.DataFrame(index=genes)),
                               pred=ref, pert_col=KEY, control_pert=CONTROL)
comp = initialize_de_comparison(truth, result)
scores = pd.DataFrame(dict(des=de_overlap_metric(comp, None), mae=mae(pair), pds=discrimination_score(pair, metric='l1')))
assert set(scores.index) == set(names) - {CONTROL}
assert np.isfinite(scores.to_numpy()).all()
print(pred_path.name, scores.mean(numeric_only=True).to_dict(), flush=True)
summary = scores.mean(numeric_only=True)
pd.DataFrame([{'name': pred_path.name, **{k: float(summary[k]) for k in ('des', 'pds', 'mae')}}]).to_csv(
    out / f"calibration_depth_{pred_path.stem.split('_')[-1]}_summary.tsv", sep='\t', index=False)
scores.to_csv(out / f"calibration_depth_{pred_path.stem.split('_')[-1]}_detail.tsv", sep='\t', index_label='arm')
