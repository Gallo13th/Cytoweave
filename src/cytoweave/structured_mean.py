"""Soft constraints on observable response contrasts, without kinetic claims."""
import numpy as np


def shared_targets(incidence):
    """Rows are unique upstream nodes, columns are gene-level target indicators.

    Return a factor of the averaged within-target-set centering penalty.
    """
    a = np.asarray(incidence, float)
    if a.ndim != 2 or not a.size or not np.isin(a, [0, 1]).all():
        raise ValueError("expected binary incidence")
    sets = np.unique(a[a.sum(axis=1) >= 2], axis=0)
    if not len(sets):
        raise ValueError("no measurable co-target contrast")
    rows = []
    for s in sets:
        ix = np.flatnonzero(s)
        block = np.zeros((len(ix), a.shape[1]))
        block[:, ix] = np.eye(len(ix))-1/len(ix)
        rows.append(block)
    return np.vstack(rows)/np.sqrt(len(sets))


def fit_cv(x, B, weights):
    """Return selected prediction, weight and donor-held-out MSE in grid order."""
    x, B, grid = (np.asarray(v, float) for v in (x, B, weights))
    if x.ndim != 3 or not x.size or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("need finite unit x context x feature array")
    if B.ndim != 2 or B.shape[1] != x.shape[2] or not np.isfinite(B).all():
        raise ValueError("unaligned constraints")
    if grid.ndim != 1 or not np.isfinite(grid).all() or (grid < 0).any() or 0 not in grid:
        raise ValueError("finite nonnegative grid including zero required")
    # Exact block solve for the entire panel of leave-one-unit-out means.
    means = np.stack([np.delete(x, i, axis=0).mean(0) for i in range(len(x))])
    gram = B.T @ B
    def solve(w, y):
        return np.linalg.solve(np.eye(len(gram))+w*gram, y.reshape(-1, len(gram)).T).T.reshape(y.shape)
    cv = np.array([np.mean((x-solve(w, means))**2) for w in grid])
    best = grid[np.isclose(cv, cv.min(), rtol=1e-12, atol=1e-12)].min()
    return solve(best, x.mean(0)), float(best), cv
