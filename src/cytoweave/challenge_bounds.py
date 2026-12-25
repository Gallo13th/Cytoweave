import numpy as np
from scipy.optimize import linear_sum_assignment


def recall_ceiling(real, weights, k):
    """Optimal shared top-k ordering under scenario-specific recall truncation."""
    if not isinstance(real, np.ndarray) or real.dtype != np.bool_ or real.ndim != 2:
        raise ValueError("real must be a 2D boolean numpy array")
    if not isinstance(weights, np.ndarray) or weights.ndim != 1:
        raise ValueError("weights must be a 1D numpy array")
    if weights.shape[0] != real.shape[0]:
        raise ValueError("weights length must match number of scenarios")
    if not np.issubdtype(weights.dtype, np.number) or np.iscomplexobj(weights):
        raise ValueError("weights must be real numeric")
    w = weights.astype(float)
    if not np.all(np.isfinite(w)):
        raise ValueError("weights must be finite")
    if np.any(w < 0):
        raise ValueError("weights must be nonnegative")
    if not np.isclose(w.sum(), 1.0, rtol=0.0, atol=1e-12):
        raise ValueError("weights must sum to one")
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)):
        raise ValueError("k must be an integer")
    k = int(k)
    S, G = real.shape
    if k < 0 or k > G:
        raise ValueError("k must satisfy 0 <= k <= number of features")
    if k == 0:
        return 0.0, []

    row_sum = real.sum(axis=1).astype(int)
    gain = np.zeros((k, G), dtype=float)
    for s in range(S):
        r = int(row_sum[s])
        if r == 0:
            continue
        m = min(k, r)
        gain[:m] += (w[s] / r) * real[s].astype(float)

    row_ind, col_ind = linear_sum_assignment(-gain)
    order = [0] * k
    for i, j in zip(row_ind, col_ind):
        order[int(i)] = int(j)
    return float(gain[row_ind, col_ind].sum()), order


def rank_ceiling(posterior, year):
    """Best unrestricted rank utility on an anonymous candidate panel."""
    p = np.asarray(posterior)
    if (p.ndim != 1 or p.size < 2 or p.dtype.kind not in "iuf"
            or not np.isfinite(p).all() or (p < 0).any()
            or not np.isclose(p.astype(float).sum(), 1, rtol=0, atol=1e-12)):
        raise ValueError("expected probabilities for at least two candidates")
    if year not in (2025, 2026):
        raise ValueError("unknown scoring convention")
    denominator = p.size if year == 2025 else p.size - 1
    return float(1 - np.sort(p)[::-1] @ np.arange(p.size) / denominator)
