import numbers
import numpy as np
from scipy import stats

_BINS = np.array([0.1, 0.3, 0.6], dtype=float)
_THRESH = 0.05


def _fraction_array(a, name):
    if not isinstance(a, np.ndarray):
        raise TypeError(f"{name} must be a numpy ndarray")
    if a.ndim != 1 or a.size == 0:
        raise ValueError(f"{name} must be nonempty 1d")
    try:
        out = np.asarray(a, dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be numeric") from exc
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must be finite")
    if np.any(out < 0.0) or np.any(out > 1.0):
        raise ValueError(f"{name} must be in [0,1]")
    return out


def _dir_sign(a):
    return (a > _THRESH).astype(np.int8)


def metrics(y, p):
    ya = _fraction_array(y, "y")
    pa = _fraction_array(p, "p")
    if ya.shape != pa.shape:
        raise ValueError("y and p must have equal shape")
    d = ya - pa
    rmse = float(np.sqrt(np.mean(d * d)))
    mae = float(np.mean(np.abs(d)))
    ordinal = float(
        np.mean(
            np.digitize(ya, _BINS, right=False) == np.digitize(pa, _BINS, right=False)
        )
    )
    direction = float(np.mean(_dir_sign(ya) == _dir_sign(pa)))
    if ya.size < 2 or np.all(ya == ya[0]) or np.all(pa == pa[0]):
        spearman = None
    else:
        rho = stats.spearmanr(ya, pa).statistic
        spearman = None if not np.isfinite(rho) else float(rho)
    wasserstein = float(stats.wasserstein_distance(ya, pa))
    return {
        "rmse": rmse,
        "mae": mae,
        "ordinal": ordinal,
        "direction": direction,
        "spearman": spearman,
        "wasserstein": wasserstein,
    }


def wilson(k, n):
    if isinstance(k, bool) or isinstance(n, bool):
        raise TypeError("k and n must be integers")
    if not isinstance(k, numbers.Integral) or not isinstance(n, numbers.Integral):
        raise TypeError("k and n must be integers")
    k = int(k)
    n = int(n)
    if n < 0 or k < 0 or k > n:
        raise ValueError("require n >= 0 and 0 <= k <= n")
    if n == 0:
        return None
    z = float(stats.norm.ppf(0.975))
    phat = k / n
    den = 1.0 + z * z / n
    mid = (phat + z * z / (2.0 * n)) / den
    half = z * np.sqrt(phat * (1.0 - phat) / n + z * z / (4.0 * n * n)) / den
    return (max(0.0, float(mid - half)), min(1.0, float(mid + half)))
