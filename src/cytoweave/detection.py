import numpy as np


def detection(p, h, beta):
    p, h, beta = np.broadcast_arrays(*[np.asarray(x, float) for x in (p, h, beta)])
    if not all(np.all(np.isfinite(x)) for x in (p, h, beta)):
        raise ValueError("inputs must be finite")
    if np.any((p < 0) | (p > 1)):
        raise ValueError("p must be in [0, 1]")
    if np.any(beta < 0):
        raise ValueError("beta must be nonnegative")
    with np.errstate(over="ignore", invalid="ignore"):
        p0, p1 = p == 0, p == 1
        mid = ~(p0 | p1)
        ps = np.where(mid, p, 0.5)
        L = np.log1p(-ps)
        S = beta * h + np.log(-L)
        t = np.exp(np.clip(S, -745.0, 50.0))
        val = -np.expm1(-t)
        out = np.where(p0, 0.0, np.where(p1, 1.0, val))
    return np.asarray(out, dtype=float)


def allocate(template, ranks, positives, mass, offset):
    """Preserve row totals and exactly realize each feasible column detection count."""
    from .mass_tilt import round_counts

    x = np.asarray(template)
    k = np.asarray(positives)
    total = np.asarray(mass, float)
    if (x.ndim != 2 or not x.size or ranks.shape != x.shape or k.shape != (x.shape[1],)
            or k.dtype.kind not in "iu" or total.shape != k.shape
            or (k < 0).any() or (k > len(x)).any() or (total < 0).any()
            or not np.isfinite(total).all() or (x < 0).any() or not np.isfinite(x).all()):
        raise ValueError("bad input")
    active = ranks < k
    if not np.array_equal(active.sum(0), k):
        raise ValueError("rank mismatch")
    remaining = x.sum(axis=1, dtype=float) - active.sum(axis=1)
    if np.any(remaining < 0):
        raise ValueError("infeasible support for row depth")
    # Allocate at least one count to each detected entry.
    z = np.where(active, np.maximum(x, 1), 0).astype(float)
    z *= np.maximum(total-k, 0) / np.maximum(1, z.sum(0))
    empty = z.sum(1) == 0
    z[empty] = active[empty]
    if (empty & (remaining > 0) & ~active.any(1)).any():
        raise ValueError("empty row")
    z *= (remaining / np.where(z.sum(1) > 0, z.sum(1), 1))[:, None]
    return round_counts(z, offset) + active
