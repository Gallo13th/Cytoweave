"""Finite witnesses for docs/math/aivc-spec.md. No fitted parameters."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.special import gammaln, logsumexp

from .estimability import _exact


def contrasts(genes, depth, features):
    """Exact spanning rows for conditional log odds, in row-major W order.

    For small rational designs. A labeled, full-support state is required.
    The returned rows are contrasts against the outcome with all counts in gene 0.
    """
    for n in (genes, depth):
        if (isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer))
                or n < 1):
            raise ValueError("positive integer genes and depth required")
    genes, depth = int(genes), int(depth)
    z = tuple(_exact(value) for value in features)
    if not z:
        raise ValueError("empty feature vector")
    if genes == 1:
        return ()

    def row(i, j, k):
        y = [0] * genes
        y[i] = k
        y[j] += depth - k
        t = y + [int(v > 0) for v in y]
        t[0] -= depth
        t[genes] -= 1
        return tuple(v * x for v in t for x in z)

    rows = [row(i, 0, depth) for i in range(1, genes)]
    if depth >= 2:
        rows.extend(row(0, i, depth - 1) for i in range(1, genes))
    if depth >= 3:
        rows.append(row(1, 0, depth - 1))
    elif depth == 2 and genes >= 3:
        rows.append(row(1, 2, 1))
    return tuple(rows)


def _contains_bool(value):
    if isinstance(value, (list, tuple)):
        return any(_contains_bool(x) for x in value)
    return np.asarray(value).dtype.kind == "b"


def _real(value, ndim):
    if _contains_bool(value):
        raise ValueError("boolean values are not numeric inputs")
    array = np.asarray(value)
    if array.ndim != ndim or not array.size or array.dtype.kind not in "iuf":
        raise ValueError("expected a nonempty real array of the specified dimension")
    array = array.astype(float)
    if not np.isfinite(array).all():
        raise ValueError("nonfinite value")
    return array


def _prefix(weights):
    """Log coefficients of each truncated prefix product."""
    genes, width = weights.shape
    table = np.full((genes + 1, width), -np.inf)
    table[0, 0] = 0.0
    for i, row in enumerate(weights):
        for s in range(width):
            table[i + 1, s] = logsumexp(table[i, :s + 1] + row[s::-1])
    return table


def margins(depth, eta, delta):
    """Return log Z (without the depth factorial) and P[g,k] for depths 1..128.

    Forward and reverse polynomial products take O(G L^2) time and O(G L)
    memory. These are marginal probabilities, never independent sampling laws.
    """
    if isinstance(depth, (bool, np.bool_)) or not isinstance(depth, (int, np.integer)):
        raise ValueError("integer depth required")
    depth = int(depth)
    if not 1 <= depth <= 128:
        raise ValueError("depth must be in 1..128")
    eta, delta = _real(eta, 1), _real(delta, 1)
    if eta.shape != delta.shape:
        raise ValueError("eta/delta length mismatch")
    shift = eta.max()
    counts = np.arange(depth + 1)
    with np.errstate(over="raise", invalid="raise"):
        weights = ((eta[:, None] - shift) * counts + delta[:, None] * (counts > 0)
                   - gammaln(counts + 1))
        left = _prefix(weights)
        right = _prefix(weights[::-1])[::-1]
        log_z = left[-1, depth]
        probabilities = np.empty_like(weights)
        for i, row in enumerate(weights):
            for k, weight in enumerate(row):
                r = depth - k
                rest = logsumexp(left[i, :r + 1] + right[i + 1, r::-1])
                probabilities[i, k] = np.exp(weight + rest - log_z)
        if not np.allclose(probabilities.sum(axis=1), 1.0, rtol=1e-10, atol=1e-12):
            raise FloatingPointError("loss of normalization at extreme parameter scale")
        return float(log_z + shift * depth), probabilities


def _score_inputs(scores, weights):
    s, w = _real(scores, 3), _real(weights, 2)
    if s.shape[2] != 3 or w.shape[1] != s.shape[1]:
        raise ValueError("incompatible axes")
    if np.any(s < 0) or np.any(s[..., 1:] > 1):
        raise ValueError("score outside raw range")
    if np.any(w < 0) or np.any(np.abs(w.sum(axis=1) - 1) > 1e-12):
        raise ValueError("weights must be probability rows")
    return s, w


def _reference(reference_mae, scenarios):
    ref = _real(reference_mae, 1)
    if ref.shape != (scenarios,) or np.any(ref < 0):
        raise ValueError("expected one nonnegative reference MAE per scenario")
    return ref


def guaranteed_scores(scores, weights, cap=None, *, reference_mae=None):
    """Worst expectations for each SAME action over finite scenario distributions.

    scores[action, scenario, :] stores raw (MAE, DES, PDS) already evaluated
    on one panel. Each weights row is one possible law over those scenarios.
    Specify an absolute cap, a same-scenario reference MAE vector, or both.
    Returns raw bounds and a mask requiring all supplied constraints.
    """
    s, w = _score_inputs(scores, weights)
    if cap is None and reference_mae is None:
        raise ValueError("specify an MAE constraint")
    expected = np.einsum("ws,asc->awc", w, s)
    bounds = expected.min(axis=1)
    bounds[:, 0] = expected[:, :, 0].max(axis=1)
    feasible = np.ones(len(s), dtype=bool)
    if cap is not None:
        c = _real(cap, 0).item()
        if c < 0:
            raise ValueError("negative cap")
        feasible &= bounds[:, 0] <= c
    if reference_mae is not None:
        ref = _reference(reference_mae, s.shape[1])
        differences = (s[..., 0] - ref) @ w.T
        feasible &= differences.max(axis=1) <= 0
    return bounds, feasible


@dataclass(frozen=True)
class JointMargin:
    lower: float
    upper: float
    policy: np.ndarray
    separating_weights: np.ndarray


def joint_margin(scores, weights, reference_mae, targets):
    """Numerical primal/dual witnesses for robust randomized feasibility.

    One policy over whole actions. Constraints are grouped by metric (paired
    MAE, DES, PDS), then by law. Only the sign of the margin is meaningful.
    A near-zero margin needs independent verification.
    """
    s, w = _score_inputs(scores, weights)
    ref = _reference(reference_mae, s.shape[1])
    target = _real(targets, 1)
    if target.shape != (2,) or np.any((target < 0) | (target > 1)):
        raise ValueError("expected DES and PDS targets in [0, 1]")
    h = np.vstack([w @ (ref - s[:, :, 0]).T,
                   w @ s[:, :, 1].T - target[0],
                   w @ s[:, :, 2].T - target[1]])
    rows, actions = h.shape
    # Maximize the common slack t, subject to H p >= t and p on the simplex.
    result = linprog(
        np.r_[np.zeros(actions), -1.],
        A_ub=np.column_stack((-h, np.ones(rows))), b_ub=np.zeros(rows),
        A_eq=np.r_[np.ones(actions), 0.][None, :], b_eq=[1.],
        bounds=[(0, None)] * actions + [(None, None)], method="highs",
        options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
    )
    if not result.success:
        raise ArithmeticError(result.message)

    def simplex(x):
        if not np.isfinite(x).all() or x.min() < -1e-8 or abs(x.sum() - 1) > 1e-8:
            raise ArithmeticError("invalid simplex witness")
        x = x.clip(min=0)
        return x / x.sum()

    p = simplex(result.x[:-1])
    dual = simplex(-result.ineqlin.marginals)
    lower, upper = float((h @ p).min()), float((dual @ h).max())
    gap = upper - lower
    if not np.isfinite(gap) or abs(gap) > 1e-8:
        raise ArithmeticError("unverified primal/dual gap")
    return JointMargin(lower, upper, p, dual.reshape(3, len(w)))
