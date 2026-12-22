# cytoweave/design_gain.py
import numpy as np
from scipy.special import logsumexp

__all__ = ["information", "posterior"]


def _validate(mu, sd):
    mu = np.asarray(mu, dtype=float)
    sd = np.asarray(sd, dtype=float)
    if mu.ndim != 1 or sd.ndim != 1:
        raise ValueError("mu and sd must be one-dimensional")
    if mu.shape != sd.shape:
        raise ValueError("mu and sd must have matching shapes")
    if mu.size == 0:
        raise ValueError("mu and sd must be non-empty")
    if not np.all(np.isfinite(mu)):
        raise ValueError("mu must be finite")
    if not np.all(np.isfinite(sd)):
        raise ValueError("sd must be finite")
    if not np.all(sd > 0.0):
        raise ValueError("sd must be positive")
    return mu, sd


def _log_normal(y, mu, sd):
    z = (y - mu) / sd
    return -0.5 * z * z - np.log(sd) - 0.5 * np.log(2.0 * np.pi)


def posterior(y, mu, sd):
    mu, sd = _validate(mu, sd)
    y_arr = np.asarray(y, dtype=float)
    if y_arr.ndim != 0:
        raise ValueError("y must be a scalar")
    y = float(y_arr)
    if not np.isfinite(y):
        raise ValueError("y must be finite")
    logp = _log_normal(y, mu, sd)
    logp = logp - logsumexp(logp)
    return np.exp(logp)


def information(mu, sd, nodes=80):
    mu, sd = _validate(mu, sd)
    if isinstance(nodes, bool) or not isinstance(nodes, (int, np.integer)) or nodes < 1:
        raise ValueError("nodes must be a positive integer")
    k = mu.size
    if k == 1:
        return 0.0

    x, w = np.polynomial.hermite.hermgauss(nodes)
    log_sd = np.log(sd)
    log2pi = np.log(2.0 * np.pi)
    inv_sqrt_pi = 1.0 / np.sqrt(np.pi)
    total = 0.0

    for i in range(k):
        yi = mu[i] + np.sqrt(2.0) * sd[i] * x
        z = (yi[:, None] - mu[None, :]) / sd[None, :]
        logp = -0.5 * z * z - log_sd[None, :] - 0.5 * log2pi
        logden = logsumexp(logp, axis=1)
        logpost_i = logp[:, i] - logden
        total += float(np.dot(w, logpost_i) * inv_sqrt_pi)

    mi = np.log(k) + total / k
    return float(max(0.0, mi))
