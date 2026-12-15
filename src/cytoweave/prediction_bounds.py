"""Deterministic prediction bounds for small response-curve designs.

Budgets are bounds on training SSE, never probabilities or confidence levels.
"""
import numpy as np

from .replicate_risk import _profile


def gain_terms(y, baseline, candidate):
    """Empirical alignment A, correction energy D and improvement in MSE."""
    y, b, f = (np.asarray(v, float) for v in (y, baseline, candidate))
    if y.shape != b.shape or b.shape != f.shape or not y.size or not np.isfinite([y, b, f]).all():
        raise ValueError("need aligned finite observations")
    with np.errstate(over="raise", invalid="raise"):
        d = f-b
        energy = float(np.mean(d*d))
        alignment = float(np.mean((y-b)*d))
        return dict(alignment=alignment, energy=energy, gain=2*alignment-energy,
                    threshold=None if energy == 0 else 2*alignment/energy)


def affine_bounds(y, z, target, budget):
    """Extrema of b+a*target with a>=0 and ||y-b-a*z||^2<=budget.

    Return None for an empty feasible set. Infinite endpoints are possible.
    """
    y, z = np.asarray(y, float), np.asarray(z, float)
    if (y.ndim != 1 or not len(y) or z.shape != y.shape or not np.isfinite([y,z]).all()
            or np.ndim(target) or np.ndim(budget) or not np.isfinite([target,budget]).all()
            or budget < 0):
        raise ValueError("invalid affine design or SSE budget")
    n = len(y)
    center = y.mean()
    r = y-center
    flat_loss = r @ r
    if np.ptp(z) == 0:
        if budget < flat_loss:
            return None
        width = np.sqrt((budget-flat_loss)/n)
        return (-np.inf if target < z[0] else center-width,
                np.inf if target > z[0] else center+width)
    # Normalize the slope coordinate to avoid squaring a tiny column norm.
    scale = np.ptp(z)
    v = (z-z[0])/scale
    diff = (target-z[0])/scale-v.mean()
    v -= v.mean()
    norm = np.linalg.norm(v)
    unit = v/norm
    t = unit @ r
    perp = r-t*unit
    loss = perp @ perp
    min_loss = flat_loss if t <= 0 else loss
    tol = 64*np.finfo(float).eps*max(flat_loss, budget)
    if budget < min_loss-tol:
        return None
    radius = np.sqrt(max(0.,budget-loss))
    delta = diff/norm
    h = np.hypot(1/np.sqrt(n), delta)
    # Optimize a linear functional over a disk intersected with slope >= 0.
    ends = []
    for sign in (-1, 1):
        if t + sign*radius*(delta/h) >= 0:
            ends.append(center+delta*t+sign*radius*h)
        else:
            ends.append(center+sign*np.sqrt(max(0.,budget-flat_loss)/n))
    return tuple(ends)


def saturation_bounds(c, y, target, slack, peers=None):
    """Tight extrema over the same finite scale grid as replicate_risk.curve_fit.

    Each optional peer has a separate intercept and nonnegative amplitude.
    The one shared scale has a single joint SSE budget (best SSE + slack).
    """
    c, y = np.asarray(c, float), np.asarray(y, float)
    if (c.ndim != 1 or len(c)<3 or y.shape!=c.shape or not np.isfinite([c,y]).all()
            or np.ndim(target) or np.ndim(slack) or not np.isfinite([target,slack]).all()
            or target<=0 or target in c or slack<0 or c[0]<=0 or (np.diff(c)<=0).any()):
        raise ValueError("need ordered positive coordinates, unobserved target and nonnegative slack")
    loss, _, _, _, grid = _profile(c,y)
    extra = np.zeros_like(loss)
    if peers is not None:
        peers = np.asarray(peers, float)
        if (peers.ndim!=2 or not len(peers) or peers.shape[1]!=len(c)+1
                or not np.isfinite(peers).all()):
            raise ValueError("invalid peer observations")
        full = np.sort(np.append(c, target))
        for row in peers:
            extra += _profile(full, row)[0]
    total = loss+extra
    minimum = total.min()
    intervals = []
    for j in np.flatnonzero(total-minimum <= slack):
        # Subtract only differences of joint losses to preserve the best fit.
        budget = loss[j]+max(0.,slack-(total[j]-minimum))
        k = grid[j]
        bounds = affine_bounds(y, -np.exp(-c/k), -np.exp(-target/k), budget)
        if bounds is None:
            raise ArithmeticError("inconsistent profile and affine feasible set")
        intervals.append((float(k), *bounds))
    return dict(minimum=float(minimum), lower=min(a for _,a,_ in intervals),
                upper=max(b for _,_,b in intervals), intervals=intervals)
