"""Compute the VCBench metric family for the frozen D/F model on H1 Test.

The official VCBench task files were not reachable.  This run uses the H1
2025 Test truth and the frozen D/F Test predictions with the same
library-size (10,000) + log1p normalisation VCBench describes.  It is a
VCBench-style readout, not an official VCBench leaderboard score.
"""

from __future__ import annotations

import os
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from .h1_test import KEY
from .vcbench_metrics import _lfc, metrics, pca_lfcspear


def mean_true_10k(fast, labels, median):
    groups, inverse = np.unique(labels, return_inverse=True)
    norm = np.load(Path(fast) / "norm.npy", mmap_mode="r")
    ratio = np.float32(10000.0 / median)
    sums = np.zeros((len(groups), norm.shape[1]), dtype=np.float64)
    counts = np.bincount(inverse, minlength=len(groups))
    for start in range(0, len(labels), 2048):
        stop = min(start + 2048, len(labels))
        b = np.array(norm[start:stop], dtype=np.float32)
        np.expm1(b, out=b)
        b *= ratio
        np.log1p(b, out=b)
        one = csr_matrix(
            (np.ones(stop - start, dtype=np.float32),
             (inverse[start:stop], np.arange(stop - start))),
            shape=(len(groups), stop - start),
        )
        sums += np.asarray(one @ b, dtype=np.float64)
    return groups, sums / counts[:, None]


def mean_pred_10k(pred_path):
    pred = ad.read_h5ad(pred_path)
    x = pred.X.tocsr().astype(np.float32).copy()
    depth = np.asarray(x.sum(axis=1)).ravel()
    if depth.min() < 1:
        raise ValueError("zero-depth predicted cell")
    x.data *= np.repeat((10000.0 / depth).astype(np.float32), np.diff(x.indptr))
    np.log1p(x.data, out=x.data)
    labels = pred.obs[KEY].astype(str).to_numpy()
    groups, inverse = np.unique(labels, return_inverse=True)
    one = csr_matrix(
        (np.ones(len(labels), dtype=np.float32), (inverse, np.arange(len(labels)))),
        shape=(len(groups), len(labels)),
    )
    sums = (one @ x).toarray().astype(np.float64)
    return groups, sums / np.bincount(inverse)[:, None]


def main():
    d = Path(os.environ["D"])
    fast = Path(os.environ["FAST"])
    out = Path(os.environ["OUT"])
    out.mkdir(parents=True, exist_ok=True)
    labels = np.load(fast / "labels.npy")
    median = float(np.load(d / "comparators/official_observed.npz")["median"])
    tg, tm = mean_true_10k(fast, labels, median)
    pg, pm = mean_pred_10k(os.environ["PRED"])
    ctrl = "non-targeting"
    keep = tg != ctrl
    assert set(pg) == set(tg)
    p = pm[np.searchsorted(pg, tg[keep])]
    t = tm[keep]
    y0 = tm[tg == ctrl][0]

    result = metrics(p, t, y0)
    lpc = _lfc(p, y0)
    ltc = _lfc(t, y0)
    result["pca_lfcspear"] = pca_lfcspear(lpc, ltc)

    frame = pd.DataFrame({k: v for k, v in result.items()}, index=tg[keep])
    frame.to_csv(out / "detail.tsv", sep="\t", index_label="perturbation")
    summary = pd.DataFrame([frame.mean().to_dict(), frame.std().to_dict()], index=["mean", "std"])
    summary.to_csv(out / "summary.tsv", sep="\t")
    zero = metrics(np.tile(y0, (len(t), 1)), t, y0)
    zero.pop("n", None)
    pd.DataFrame([{k: float(np.mean(v)) for k, v in zero.items()}], index=["zero"]).to_csv(
        out / "zero-summary.tsv", sep="\t"
    )
    print(summary.T.to_string())


if __name__ == "__main__":
    main()
