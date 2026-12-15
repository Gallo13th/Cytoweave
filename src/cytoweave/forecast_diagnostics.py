"""Paired comparisons for a fixed model. No hyperparameter or subgroup search."""
from itertools import combinations

import numpy as np

from .relative_forecast import TIMES, contrast, train_panel

TOL = 1e-12


def comparisons(b, u, g, y):
    """Return squared error changes and absolute savings, keeping missing targets."""
    b, u, g, y = (np.asarray(a, dtype=float) for a in (b, u, g, y))
    if not (b.shape == u.shape == g.shape == y.shape):
        raise ValueError("unequal shapes")
    if np.isinf(y).any() or not np.isfinite([b, u, g]).all():
        raise ValueError("invalid values")
    d = g - b
    return dict(shape=(u-y)**2 - (b-y)**2, sharing=(g-y)**2 - (u-y)**2,
                excess=(g-y)**2 - (b-y)**2, saving=abs(b-y) - abs(g-y),
                displacement=np.where(np.isnan(y), np.nan, d*d),
                alignment=2*d*(y-b))


def partitions():
    for train in combinations(range(6), 4):
        yield list(train), [j for j in range(6) if j not in train]


def diagnose(x, membership):
    """Repeat the same training rule over every four-of-six replicate split."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 3 or x.shape[1:] != (5, 6) or not np.isfinite(x).all() or (x <= 0).any():
        raise ValueError("requires a complete positive R2 panel")
    # Same spatial smoother as the amplitude model, applied to the raw baseline.
    m = np.asarray(membership, dtype=float)
    if m.ndim != 2 or m.shape[0] != len(x) or not np.isin(m, (0, 1)).all():
        raise ValueError("invalid membership")
    w = (m @ m.T > 0).astype(float)
    s = np.sum(np.expm1(-np.array(TIMES[:3], float))**2)
    system = np.eye(len(x)) + (.25/s)*(np.diag(w.sum(1))-w)
    rows = []
    for train, test in partitions():
        z, model = train_panel(x[:, :, train+test], membership)
        if not np.allclose(system @ model["graph"], model["unpooled"], rtol=0, atol=TOL):
            raise ValueError("inconsistent smoother")
        smooth = np.linalg.solve(system, model["persistence"])
        early_mean = z.mean(axis=1)
        tasks = (("replicate", test, [0, 1, 2]), ("future", train, [3]), ("both", test, [3]))
        for task, reps, cols in tasks:
            y = contrast(x, reps, [c+1 for c in cols])
            b, u, g = (model[k][:, cols] for k in ("persistence", "unpooled", "graph"))
            measures = comparisons(b, u, g, y)
            for i, j in np.ndindex(y.shape):
                rows.append(dict(split="".join(str(t+1) for t in train), task=task,
                                 index=i, minute=TIMES[cols[j]], actual=y[i, j],
                                 baseline=b[i, j], curve=u[i, j], graph=g[i, j],
                                 early_mean=early_mean[i], smooth=smooth[i, cols[j]],
                                 **{k: v[i, j] for k, v in measures.items()}))
    return rows
