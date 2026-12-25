"""Score a prediction H5AD against the fixed H1-screen test panel."""
import os
from pathlib import Path
from importlib.metadata import version
import anndata as ad
import polars as pl
from cell_eval import MetricsEvaluator

assert version('cell-eval')=='0.8.2' and version('pdex')=='0.3.0'
H=Path(os.environ['H1SCREEN']); P=Path(os.environ['PRED']); O=Path(os.environ['SCORE_OUT'])
real=ad.read_h5ad(H/'test_truth.h5ad'); pred=ad.read_h5ad(P)
assert (real.var_names==pred.var_names).all()
ev=MetricsEvaluator(adata_real=real,adata_pred=pred,control_pert='non-targeting',pert_col='target_gene',num_threads=32,outdir=str(O))
detail,summary=ev.compute(profile='vcc')
detail.write_csv(O/'detail.tsv',separator='\t')
print(summary)
print(detail.select(pl.exclude('perturbation')).mean())
