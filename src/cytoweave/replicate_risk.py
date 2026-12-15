"""Training-only context pooling, curve fitting and repeat-level noise diagnostics."""
import numpy as np


def context_moments(x):
    """Rows are independent units. Estimate across-context signal and noise."""
    x = np.asarray(x, float)
    if x.ndim != 3 or min(x.shape[:2]) < 2 or not x.shape[2] or not np.isfinite(x).all():
        raise ValueError("need finite unit x context x outcome panel")
    d = x - x.mean(axis=1, keepdims=True)
    noise = d.var(axis=0, ddof=1).mean(axis=0) / len(x)
    observed = (d.mean(axis=0)**2).mean(axis=0)
    return observed-noise, noise


def context_fit(x):
    """Predict another unit. No data from that unit are needed."""
    x = np.asarray(x, float)
    signal, noise = context_moments(x)
    mean = x.mean(axis=0)
    pooled = np.broadcast_to(mean.mean(axis=0), mean.shape)
    weight = np.divide(np.maximum(signal, 0), signal+noise,
                       out=np.zeros_like(signal), where=signal > 0)
    return dict(pooled=pooled, typed=mean, shrink=pooled+weight*(mean-pooled),
                zero=np.zeros_like(mean))


def _profile(c, y):
    # Parameterize by asymptote minus amplitude times exp(-c/k).
    grid = np.geomspace(10., 2000., 201)
    e = np.exp(-c[:, None]/grid)
    center = e-e.mean(0)
    den = (center**2).sum(0)
    amp = np.maximum(0., np.divide(center.T @ (y.mean()-y), den,
                                    out=np.zeros_like(grid), where=den > 0))
    errors = (y-y.mean())[:, None]+center*amp
    return (errors**2).sum(0), amp, e.mean(0), den, grid


def curve_fit(c, y, target, peers=None):
    """Return prediction, scale and conditional linear weight norm."""
    c, y = np.asarray(c, float), np.asarray(y, float)
    if (c.ndim != 1 or y.shape != c.shape or len(c) < 3 or np.ndim(target)
            or not np.isfinite(c).all() or not np.isfinite(y).all()
            or not np.isfinite(target) or target <= 0 or c[0] <= 0 or (np.diff(c) <= 0).any()):
        raise ValueError("expected increasing positive concentrations and finite responses")
    loss, amp, center, den, grid = _profile(c, y)
    if peers is not None:
        full = np.sort(np.append(c, target))
        others = np.asarray(peers, float)
        if (others.ndim != 2 or not len(others) or others.shape[1] != len(full)
                or not np.isfinite(others).all() or target in c):
            raise ValueError("expected complete other curves in concentration order")
        for row in others:
            loss += _profile(full, row)[0]
    j = loss.argmin()
    diff = center[j]-np.exp(-target/grid[j])
    leverage = 1/len(y) + (diff**2/den[j] if amp[j] > 0 else 0.)
    return float(y.mean()+amp[j]*diff), float(grid[j]), float(np.sqrt(leverage))


def validation_noise(cov):
    """Mean noise MSE, centered noise MSE and last-minus-previous noise."""
    a = np.asarray(cov, float)
    if a.ndim != 3 or not len(a) or a.shape[1] < 2 or a.shape[1] != a.shape[2]:
        raise ValueError("expected unit x time x time")
    if (not np.isfinite(a).all() or not np.allclose(a, a.transpose(0, 2, 1), atol=1e-12, rtol=0)
            or np.linalg.eigvalsh(a).min() < -1e-12):
        raise ValueError("need finite symmetric positive semidefinite covariance")
    raw = a.diagonal(axis1=1, axis2=2).mean(1)
    centered = raw-a.mean((1, 2))
    diff = a[:, -1, -1]+a[:, -2, -2]-2*a[:, -1, -2]
    return np.column_stack([raw, centered, diff])
