"""Bounded response calibration and centered kernel ridge baselines."""

import numpy as np


def _arr2d(a, name):
    a = np.asarray(a, dtype=float)
    if a.ndim != 2 or min(a.shape) == 0:
        raise ValueError(f"{name} must be 2D")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite")
    return a


def _check_kernel(K):
    K = _arr2d(K, "K")
    n = K.shape[0]
    if K.shape[1] != n:
        raise ValueError("K must be square")
    if not np.allclose(K, K.T, rtol=1e-10, atol=1e-10):
        raise ValueError("K must be symmetric")
    if np.linalg.eigvalsh(K).min() < -1e-9:
        raise ValueError("kernel is not positive semidefinite")
    return K


def global_scale(x, y):
    """Estimate common least-squares scale clipped to [0,1]."""
    x = _arr2d(x, "x")
    y = _arr2d(y, "y")
    if x.shape != y.shape:
        raise ValueError("x and y must have same shape")
    denom = float(np.sum(x * x))
    if denom == 0.0:
        return 1.0
    a = float(np.sum(x * y) / denom)
    return float(np.clip(a, 0.0, 1.0))


def ridge_predict(K, C, Y, alpha):
    """Centered kernel ridge prediction with intercept."""
    K = _check_kernel(K)
    C = _arr2d(C, "C")
    Y = _arr2d(Y, "Y")
    n = K.shape[0]
    if C.shape[1] != n:
        raise ValueError("C columns must equal n")
    if Y.shape[0] != n:
        raise ValueError("Y rows must equal n")
    if not np.isscalar(alpha):
        raise ValueError("alpha must be finite >0")
    alpha = float(alpha)
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be finite >0")
    rm = K.mean(axis=1, keepdims=True)
    cm = K.mean(axis=0, keepdims=True)
    gm = K.mean()
    Kc = K - rm - cm + gm
    ym = Y.mean(axis=0, keepdims=True)
    Yc = Y - ym
    Cc = C - C.mean(axis=1, keepdims=True) - cm + gm
    A = np.linalg.solve(Kc + alpha * np.eye(n), Yc)
    return ym + Cc @ A


def loo_ridge(K, Y, grid):
    """LOO MSE per lambda via hat-matrix residuals, intercept included."""
    K = _check_kernel(K)
    Y = _arr2d(Y, "Y")
    n = K.shape[0]
    if Y.shape[0] != n:
        raise ValueError("Y rows must equal n")
    if n < 2:
        raise ValueError("need at least two training rows")
    lam = np.asarray(grid, dtype=float)
    if lam.ndim != 1 or lam.size == 0 or not np.isfinite(lam).all() or (lam <= 0).any():
        raise ValueError("grid must be nonempty finite positive 1D")
    rm = K.mean(axis=1, keepdims=True)
    cm = K.mean(axis=0, keepdims=True)
    gm = K.mean()
    Kc = K - rm - cm + gm
    ym = Y.mean(axis=0, keepdims=True)
    Yc = Y - ym
    I = np.eye(n)
    out = []
    for a in lam:
        inv = np.linalg.solve(Kc + a * I, I)
        S = I - a * inv
        resid = Yc - S @ Yc
        h = 1.0 / n + np.diag(S)
        if np.any(1 - h < 1e-12):
            raise ValueError("unstable leverage")
        loo = resid / (1.0 - h[:, None])
        out.append(float(np.mean(loo * loo)))
    return np.asarray(out)


def alignment_test(Y, P, draws=9999, seed=20261218):
    """Compare matched MSE to a fixed panel with uniformly permuted rows."""
    Y = np.asarray(Y, dtype=float)
    P = np.asarray(P, dtype=float)
    if Y.ndim != 2 or P.ndim != 2 or Y.shape != P.shape:
        raise ValueError("Y and P must be same-shape 2D arrays")
    n, g = Y.shape
    if n < 2 or g == 0:
        raise ValueError("need at least 2 rows and 1 column")
    if not (np.isfinite(Y).all() and np.isfinite(P).all()):
        raise ValueError("non-finite values")
    if not isinstance(draws, (int, np.integer)) or draws < 1:
        raise ValueError("draws must be positive integer")
    draws = int(draws)

    Yc = Y - Y.mean(axis=0, keepdims=True)
    Pc = P - P.mean(axis=0, keepdims=True)
    if np.all(np.ptp(Y, axis=0) == 0):
        Yc[:] = 0.0
    if np.all(np.ptp(P, axis=0) == 0):
        Pc[:] = 0.0

    observed_mse = float(np.mean((Y - P) ** 2))
    T = float(2.0 * np.mean(Yc * Pc))
    null_mean_mse = observed_mse + T
    D = Yc @ Pc.T
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    vals = np.empty(draws, dtype=float)
    for b in range(draws):
        perm = rng.permutation(n)
        vals[b] = 2.0 * D[idx, perm].sum() / (n * g)

    scale = max(1.0, abs(T), float(np.max(np.abs(vals))))
    tol = 1e-12 * scale
    k = int(np.count_nonzero(vals >= T - tol))
    p_upper = float((k + 1) / (draws + 1))

    return {
        "match_gain": T,
        "p_upper": p_upper,
        "null_mean_mse": null_mean_mse,
        "observed_mse": observed_mse,
        "draws": draws,
    }
