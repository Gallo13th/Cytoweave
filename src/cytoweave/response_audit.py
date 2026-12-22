"""Fixed-response models and observation-scale transfer scores."""

import numpy as np
from scipy.stats import spearmanr, wasserstein_distance

K = np.log(2.0) / 4.0


def _f(x, name):
    a = np.asarray(x)
    if a.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be real")
    a = a.astype(float)
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite")
    return a


def _vec(x, name):
    a = _f(x, name)
    if a.ndim != 1 or a.size == 0:
        raise ValueError(f"{name} must be nonempty 1D")
    return a


def _mat(x, name):
    a = _f(x, name)
    if a.ndim != 2 or a.shape[0] == 0 or a.shape[1] == 0:
        raise ValueError(f"{name} must be nonempty 2D")
    return a


def _pos_scalar(x, name):
    a = _f(x, name)
    if a.ndim != 0:
        raise ValueError(f"{name} must be scalar")
    v = float(a)
    if v <= 0:
        raise ValueError(f"{name} must be positive")
    return v


def forecast(source, t, target):
    """Least squares amplitude of a four-hour half-time response using earlier times."""
    s = _mat(source, "source")
    t = _vec(t, "t")
    tt = _pos_scalar(target, "target")
    if t.size != s.shape[0]:
        raise ValueError("t length mismatch")
    if np.any(t <= 0):
        raise ValueError("t must be positive")
    m = t < tt
    if not np.any(m):
        raise ValueError("no observations strictly before target")
    g = -np.expm1(-K * t[m])
    den = float(np.sum(g * g))
    if den <= 0:
        raise ValueError("invalid time basis")
    a = (g[:, None] * s[m]).sum(axis=0) / den
    return a * (-np.expm1(-K * tt))


def _bands(x):
    a = np.abs(x)
    c = (a >= 0.5).astype(int) + (a >= 1.0).astype(int) + (a >= 2.0).astype(int)
    return np.where(a < 0.5, 0, np.sign(x) * c).astype(int)


def metrics(y, p):
    """Matched vector scores. Abstention on a directional item counts as a miss."""
    y = _vec(y, "y")
    p = _vec(p, "p")
    if y.size != p.size:
        raise ValueError("length mismatch")
    n = y.size
    d = y - p
    mse = float(np.mean(d * d))
    mae = float(np.mean(np.abs(d)))
    if n < 2 or np.ptp(y) == 0 or np.ptp(p) == 0:
        sp = float("nan")
    else:
        sp = float(spearmanr(y, p)[0])
    mask = np.abs(y) >= 0.5
    dn = int(mask.sum())
    sa = (
        float("nan")
        if dn == 0
        else float(np.mean(np.sign(y[mask]) == np.sign(p[mask])))
    )
    ba = float(np.mean(_bands(y) == _bands(p)))
    return {
        "mse": mse,
        "mae": mae,
        "spearman": sp,
        "sign_accuracy": sa,
        "band_accuracy": ba,
        "direction_n": dn,
    }


def wasserstein_shift(control, observed, delta):
    """Marginal W1 after nonnegative clipping of a shifted control population."""
    c = _mat(control, "control")
    o = _mat(observed, "observed")
    dl = _vec(delta, "delta")
    d = c.shape[1]
    if (c < 0).any() or (o < 0).any():
        raise ValueError("requires nonnegative measurements")
    if o.shape[1] != d or dl.size != d:
        raise ValueError("dimension mismatch")
    out = np.empty(d, float)
    for j in range(d):
        u = np.maximum(0.0, c[:, j] + dl[j])
        out[j] = max(0.0, float(wasserstein_distance(u, o[:, j])))
    return out
