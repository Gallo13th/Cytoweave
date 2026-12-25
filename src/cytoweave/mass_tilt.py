import numpy as np


def tilt(rows, log_weight):
    r = np.asarray(rows, dtype=float)
    w = np.asarray(log_weight, dtype=float)
    if r.ndim != 2 or w.ndim != 1 or r.shape[0] == 0 or r.shape[1] == 0 or w.shape[0] != r.shape[1]:
        raise ValueError("bad shapes")
    if not np.isfinite(r).all() or not np.isfinite(w).all() or (r < 0).any():
        raise ValueError("bad values")
    sums = r.sum(axis=1)
    if not np.isfinite(sums).all() or not (sums > 0).all():
        raise ValueError("bad row sums")
    pos = r > 0
    logr = np.full(r.shape, -np.inf)
    logr[pos] = np.log(r[pos])
    lognum = logr + w
    m = lognum.max(axis=1)
    scaled = np.exp(lognum - m[:, None])
    denom = scaled.sum(axis=1)
    return scaled / denom[:, None] * sums[:, None]


def round_counts(rows, offsets):
    """Systematic rounding with one uniform offset per integer-mass row."""
    r = np.asarray(rows, float)
    u = np.asarray(offsets, float)
    if r.ndim != 2 or not r.size or u.shape != (len(r),):
        raise ValueError("axes")
    if not np.isfinite(r).all() or (r < 0).any() or not ((u >= 0) & (u < 1)).all():
        raise ValueError("domain")
    c = np.cumsum(r, axis=1)
    total = np.rint(c[:, -1])
    if not np.allclose(c[:, -1], total, atol=1e-6, rtol=0):
        raise ValueError("noninteger mass")
    c[:, -1] = total
    np.minimum(c, total[:, None], out=c)
    return np.diff(np.floor(c + u[:, None]).astype(np.int64), axis=1, prepend=0)
