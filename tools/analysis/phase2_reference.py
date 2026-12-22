"""Official local reference calculations. These are not competition submissions."""

from dataclasses import replace

import anndata as ad
import numpy as np
import polars as pl
from cell_eval._score import score_agg_metrics
from cell_eval2 import EvalConfig
from cell_eval2.anchor import compute_replicate_anchor
from phase2_arc import OUT, CONTROL, SEED


def run():
    rows = []
    for scope in ["sample", "full"]:
        prefix = "2025_" if scope == "sample" else "2025_full_"
        data = {
            model: pl.read_csv(OUT / (prefix + model) / "summary.tsv", separator="\t")
            for model in ("control", "mean", "annotation")
        }
        for baseline in ("control", "mean"):
            for name, table in data.items():
                result = score_agg_metrics(table, data[baseline])
                rows.append(
                    result.with_columns(
                        pl.lit(name).alias("model"),
                        pl.lit(baseline).alias("baseline"),
                        pl.lit(scope).alias("scope"),
                    )
                )
    pl.concat(rows).write_csv(OUT / "normalized_2025.tsv", separator="\t")
    v = ad.read_h5ad(OUT / "Validation_sample.h5ad")
    labels = v.obs.target_gene
    ctrl = np.flatnonzero(labels == CONTROL)
    np.random.default_rng(SEED).shuffle(ctrl)
    real = v[np.r_[np.flatnonzero(labels != CONTROL), ctrl[400:]]].copy()
    del v
    cfg = replace(
        EvalConfig.from_preset("vcc2026"),
        pert_col="target_gene",
        num_threads=4,
        device="cpu",
    )
    splits, anchors = compute_replicate_anchor(
        real, config=cfg, base_seed=0, n_splits=5
    )
    splits.write_csv(OUT / "h1_splits.tsv", separator="\t")
    anchors.write_csv(OUT / "h1_anchors.tsv", separator="\t")
    print(anchors)


if __name__ == "__main__":
    run()
