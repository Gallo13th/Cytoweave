import numpy as np


def update(x, y, cov, mean, precision):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    cov = np.asarray(cov, float)
    if x.ndim != 1 or x.size == 0 or y.shape != x.shape or cov.shape != (x.size, x.size):
        raise ValueError("bad shape")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y)) and np.all(np.isfinite(cov))):
        raise ValueError("nonfinite")
    if np.ndim(mean) or np.ndim(precision):
        raise ValueError("prior scalar")
    mean = float(mean)
    precision = float(precision)
    if not (np.isfinite(mean) and np.isfinite(precision) and precision > 0):
        raise ValueError("bad prior")
    if not np.array_equal(cov, cov.T):
        raise ValueError("cov not symmetric")
    try:
        L = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError as e:
        raise ValueError("cov not SPD") from e
    a = np.linalg.solve(L, x)
    b = np.linalg.solve(L, y)
    post_prec = float(precision + a @ a)
    post_mean = float((precision * mean + a @ b) / post_prec)
    return post_mean, post_prec
