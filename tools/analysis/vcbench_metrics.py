"""Recompute the VCBench metric family on the H1 2025 Test panel.

VCBench (arXiv:2604.27646) defines twelve metrics for perturbation response
prediction.  The original VCBench data files are not redistributed here and
their Google Drive folder was not reachable from the analysis host.  This
module applies the same population-mean definitions to the H1 Test *truth*
already on the host, so the result is a VCBench-style readout of Cytoweave,
not an official VCBench leaderboard entry.  The three cell-distribution
distances (energy distance, Sinkhorn divergence, PCA-Sinkhorn) need the raw
single-cell matrices and are not computed here.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def _row_corr(a, b):
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    return (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))


def _cosine(a, b):
    return (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))


def _lfc(profile, control, eps=0.1):
    return np.log2(profile + eps) - np.log2(control + eps)


def topk_sets(profile, control, k=50):
    return np.argsort(-np.abs(profile - control), axis=1)[:, :k]


def metrics(pred, truth, control, k=50):
    """Return per-perturbation VCBench metrics as arrays (n perturbations)."""
    assert pred.shape == truth.shape
    n = pred.shape[0]
    y0 = np.asarray(control, dtype=float)
    p = np.asarray(pred, dtype=float) - y0
    t = np.asarray(truth, dtype=float) - y0

    pcc = _row_corr(np.asarray(pred, dtype=float), np.asarray(truth, dtype=float))
    pdc = _row_corr(p, t)
    lp = _lfc(np.asarray(pred, dtype=float), y0)
    lt = _lfc(np.asarray(truth, dtype=float), y0)
    lfcspear = _row_corr(rankdata(lp, axis=1), rankdata(lt, axis=1))
    logfc = _cosine(lp, lt)

    # rank of the true perturbation among the n candidates for each prediction
    np_ = lp / np.linalg.norm(lp, axis=1, keepdims=True)
    nt_ = lt / np.linalg.norm(lt, axis=1, keepdims=True)
    sim = np_ @ nt_.T
    diag = np.diag(sim)
    rank = (sim > diag[:, None]).sum(axis=1) + ((sim == diag[:, None]).sum(axis=1) - 1) / 2
    rlogfc = rank / (n - 1)

    pt = topk_sets(np.asarray(pred, dtype=float), y0, k)
    tt = topk_sets(np.asarray(truth, dtype=float), y0, k)
    tset = [set(row) for row in tt]
    hit = np.array([len(set(row) & s) for row, s in zip(pt, tset)], dtype=float)
    de_prec = hit / k
    de_rec = hit / k
    de_overlap = hit / (2 * k - hit)
    rmse = np.sqrt(((np.asarray(pred, dtype=float) - np.asarray(truth, dtype=float)) ** 2).mean(axis=1))
    return dict(
        pcc=pcc, pdc=pdc, lfcspear=lfcspear, logfc=logfc, rlogfc=rlogfc,
        deprec=de_prec, derec=de_rec, deoverlap=de_overlap, rmse=rmse,
    )


def pca_lfcspear(lfc_pred, lfc_true, n_components=50):
    """VCBench PCA-LFCSpear: PCA fitted on the reference (true) LFC matrix."""
    center = lfc_true.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(lfc_true - center, full_matrices=False)
    basis = vt[:n_components].T
    pp = (lfc_pred - center) @ basis
    tt = (lfc_true - center) @ basis
    return _row_corr(rankdata(pp, axis=1), rankdata(tt, axis=1))


def summarize(detail):
    import pandas as pd

    return pd.DataFrame(detail).mean().to_dict()
