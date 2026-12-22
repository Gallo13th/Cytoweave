"""Build and test a LOCAL H1 calibration bundle with the official vcc2026 code."""

from dataclasses import replace
from tempfile import TemporaryDirectory
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import polars as pl
from scipy import sparse
from cell_eval2 import EvalConfig
from cell_eval2.baseline import build_run_meta
from cell_eval2.real_bundle import build_real_bundle
from cell_eval2.score import score_metrics
from cell_eval2.run import aggregate_metrics_wide, metric_output_names

from phase2_arc import OUT, CONTROL, SEED


def run(tmp):
    cfg = replace(
        EvalConfig.from_preset("vcc2026"),
        pert_col="target_gene",
        num_threads=4,
        device="cpu",
    )
    v = ad.read_h5ad(OUT / "Validation_sample.h5ad")
    labels = v.obs.target_gene
    ctrl = np.flatnonzero(labels == CONTROL)
    np.random.default_rng(SEED).shuffle(ctrl)
    groups = sorted(set(labels) - {CONTROL}) + [CONTROL]
    controls = v.X[ctrl[400:]]
    genes = v.var.copy()
    real = str(tmp / "real.h5ad")
    v[np.r_[np.flatnonzero(labels != CONTROL), ctrl[400:]]].copy().write_h5ad(real)
    del v
    bundle = str(OUT / "h1_local_bundle")
    for model in ("control", "mean", "annotation"):
        src = OUT / ("2026_" + model)
        proto = sparse.load_npz(src / "prototype.npz")
        x = sparse.vstack(
            [proto] * (1 if model == "annotation" else 50) + [controls], format="csr"
        )
        obs = pd.DataFrame(
            {"target_gene": pd.Categorical(np.repeat(groups, 400))},
            index=[f"p{i}" for i in range(len(groups) * 400)],
        )
        pred = str(tmp / "pred.h5ad")
        ad.AnnData(x, obs=obs, var=genes).write_h5ad(pred)
        del x, proto
        if model == "control" and not Path(bundle).exists():
            build_real_bundle(
                real,
                pred,
                config=cfg,
                outdir=bundle,
                bundle_id="local-H1-2025-sample-control",
            )
        meta = build_run_meta(cfg, real, pred)
        agg = aggregate_metrics_wide(
            pl.read_csv(src / "detail.tsv", separator="\t"),
            metrics=metric_output_names(cfg),
        )
        observed = agg.filter(pl.col("statistic") == "mean").row(0, named=True)
        for name, expected, _ in pl.read_csv(
            src / "summary.tsv", separator="\t"
        ).iter_rows():
            np.testing.assert_allclose(observed[name], expected, rtol=0, atol=1e-10)
        scores = score_metrics(
            agg,
            real_bundle=bundle,
            user_meta=meta,
        )
        scores.write_csv(src / "local_scores.tsv", separator="\t")
        print(model, scores, flush=True)


if __name__ == "__main__":
    with TemporaryDirectory(dir=OUT) as directory:
        run(Path(directory))
