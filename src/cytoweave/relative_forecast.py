"""Descriptive fixed-shape forecasts for the retrospective relative panel.

Membership is a statistical similarity prior, never a biochemical edge.
"""
import numpy as np
from scipy.stats import spearmanr

TIMES = (1, 3, 5, 15)


def predict(train, membership):
    """Use only 1, 3 and 5 minute summaries. Return columns at 1, 3, 5, 15."""
    train = np.asarray(train, dtype=float)
    m = np.asarray(membership, dtype=float)
    if (train.ndim != 2 or not len(train) or train.shape[1] != 3
            or not np.isfinite(train).all()):
        raise ValueError("expected finite, nonempty n x 3 training data")
    if (m.ndim != 2 or len(m) != len(train) or not m.shape[1]
            or not np.isin(m, [0, 1]).all()):
        raise ValueError("expected binary n x p pathway membership")
    f = -np.expm1(-np.array(TIMES, dtype=float))
    s = f[:3] @ f[:3]
    rhs = train @ f[:3]
    w = (m @ m.T > 0).astype(float)
    np.fill_diagonal(w, 0)
    laplacian = np.diag(w.sum(axis=1)) - w
    pooled = np.linalg.solve(s * np.eye(len(m)) + .25 * laplacian, rhs)
    return dict(graph=np.outer(pooled, f), unpooled=np.outer(rhs/s, f),
                persistence=train[:, [0, 1, 2, 2]], zero=np.zeros((len(train), 4)))


def score(actual, predicted):
    """Targets may be missing. Reject non-finite forecasts and shape changes."""
    y, p = (np.asarray(a, dtype=float) for a in (actual, predicted))
    if (not y.size or y.shape != p.shape or np.isinf(y).any() or not np.isfinite(p).all()):
        raise ValueError("incompatible scores")
    valid = np.isfinite(y)
    result = dict(n=int(valid.sum()), total=y.size, coverage=float(valid.mean()),
                  rmse=None, mae=None, bias=None, spearman=None, direction=None)
    if valid.any():
        y, p = y[valid], p[valid]
        e = p-y
        result.update(rmse=float(np.sqrt(np.mean(e**2))), mae=float(np.abs(e).mean()),
                      bias=float(e.mean()), direction=float(np.mean(
                          np.where(abs(y) <= .5, 0, np.sign(y)) ==
                          np.where(abs(p) <= .5, 0, np.sign(p)))))
        if np.ptp(y) and np.ptp(p):
            result["spearman"] = float(spearmanr(y, p).statistic)
    return result


def contrast(x, reps, times):
    """Difference of unpaired mean log intensities, with missing values retained."""
    def mean(values):
        n = np.isfinite(values).sum(axis=2)
        return np.divide(np.nansum(values, axis=2), n, out=np.full(n.shape, np.nan), where=n > 0)
    y = np.log2(x[:, :, reps])
    return mean(y[:, times, :]) - mean(y[:, :1, :])


def train_panel(x, membership):
    """Use only the first four replicates and first four columns including baseline."""
    if x.ndim != 3 or x.shape[1:] != (5, 6):
        raise ValueError("expected site x five times x six replicates")
    train = contrast(x[:, :4, :4], slice(None), slice(1, 4))
    return train, predict(train, membership)
