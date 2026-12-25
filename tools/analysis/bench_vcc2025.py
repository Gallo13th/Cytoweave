"""Official VCC 2025 Test scoring for the frozen D/F count model."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import anndata as ad

from .h1_test import C, KEY


def main():
    from cell_eval import MetricsEvaluator
    from importlib.metadata import version

    assert version("cell-eval") == "0.8.2" and version("pdex") == "0.3.0"
    d = Path(os.environ["D"])
    fast = Path(os.environ["FAST"])
    out = Path(os.environ["OUT"])
    pred = ad.read_h5ad(os.environ["PRED"])
    y = np.load(fast / "labels.npy")
    genes = np.load(d / "comparators/official_observed.npz")["genes"]
    real = ad.AnnData(
        np.load(fast / "norm.npy", mmap_mode="c"),
        obs=pd.DataFrame({KEY: y}, index=[str(i) for i in range(len(y))]),
        var=pd.DataFrame(index=genes),
    )
    de = pl.read_parquet(fast / "test.parquet")
    out.mkdir(parents=True, exist_ok=True)
    ev = MetricsEvaluator(
        adata_real=real,
        adata_pred=pred,
        de_real=de,
        control_pert=C,
        pert_col=KEY,
        num_threads=8,
        outdir=str(out),
    )
    detail, summary = ev.compute(profile="vcc")
    detail.write_csv(out / "detail.tsv", separator="\t")
    print(detail.select(pl.exclude("perturbation")).mean())
    print(summary)


if __name__ == "__main__":
    main()
