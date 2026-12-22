"""Small finite task geometries. Inputs are dimensionless or pre-scaled."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def _real(value, ndim):
    a = np.asarray(value)
    if a.dtype.kind not in "iuf" or a.ndim != ndim or not a.size:
        raise ValueError("expected nonempty real data of specified dimension")
    a = a.astype(float)
    if not np.isfinite(a).all():
        raise ValueError("nonfinite data")
    return a


def lipschitz_bounds(points, values, constant, query):
    """Sharp scalar extension interval in Euclidean coordinates, exact observations."""
    x, y = _real(points, 2), _real(values, 1)
    L, q = float(_real(constant, 0)), _real(query, 1)
    if x.shape != (len(y), len(q)) or L < 0:
        raise ValueError("incompatible axes or negative constant")
    with np.errstate(over="raise", invalid="raise"):
        dist = cdist(x, np.vstack((x, q)))
        if not np.isfinite(dist).all():
            raise ArithmeticError("rescale coordinates")
        d = L * dist
        bad = np.argwhere(np.abs(y[:, None] - y) > d[:, :-1])
        if len(bad):
            raise ValueError(f"conflicting observations {tuple(map(int,bad[0]))}")
        lo, hi = (y - d[:, -1]).max(), (y + d[:, -1]).min()
        if lo > hi:
            raise ArithmeticError("numerically empty extension")
    return float(lo), float(hi)


@dataclass(frozen=True)
class Matching:
    permutation: tuple[int, ...]
    cost: float
    alternative: tuple[int, ...] | None
    gap: float


def assignment_gap(cost):
    """Best permutation and gap to a distinct permutation, including ties."""
    c = _real(cost, 2)
    if c.shape[0] != c.shape[1]:
        raise ValueError("expected a square cost matrix")

    def solve(matrix):
        rows, cols = linear_sum_assignment(matrix)
        value = float(c[rows, cols].sum())
        if not np.isfinite(value):
            raise ArithmeticError("rescale matching costs")
        return value, tuple(map(int, cols))

    optimum, perm = solve(c)
    if len(c) == 1:
        return Matching(perm, optimum, None, np.inf)
    # Every competing permutation omits at least one optimal edge.
    choices = []
    for i, j in enumerate(perm):
        blocked = c.copy()
        blocked[i, j] = np.inf
        choices.append(solve(blocked))
    second, other = min(choices)
    gap = second - optimum
    if not np.isfinite(gap) or gap < 0:
        raise ArithmeticError("unstable assignment costs")
    return Matching(perm, optimum, other, gap)


@dataclass(frozen=True)
class Reachability:
    controls: np.ndarray | None
    witness: np.ndarray | None
    rank: int
    distance: float


def reachability(A, B, C, initial, target, steps):
    """Unconstrained terminal output reachability, using numerical rank.

    Return minimum-norm controls or a unit separating vector for the
    numerically retained output subspace. No state or input bounds.
    """
    a, b, c = (_real(m, 2) for m in (A, B, C))
    x, y = _real(initial, 1), _real(target, 1)
    n = len(x)
    if (
        a.shape != (n, n)
        or b.shape[0] != n
        or c.shape != (len(y), n)
        or isinstance(steps, bool)
        or not isinstance(steps, (int, np.integer))
        or steps < 1
    ):
        raise ValueError("incompatible system or horizon")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        obs, blocks = c, []
        for _ in range(steps):
            blocks.append(obs @ b)
            obs = obs @ a
        M = np.hstack(blocks[::-1])
        rhs = y - obs @ x
        left, s, vt = np.linalg.svd(M, full_matrices=False)
        rank = int(np.sum(s > np.finfo(float).eps * max(M.shape) * s[0]))
        active = left[:, :rank]
        coeff = active.T @ rhs
        residual = rhs - active @ coeff
        distance = float(np.linalg.norm(residual))
        tol = 1e-10 * max(1.0, np.linalg.norm(rhs))
        if not np.isfinite([distance, tol]).all():
            raise ArithmeticError("rescale system")
        if distance > tol:
            return Reachability(None, residual / distance, rank, distance)
        u = vt[:rank].T @ (coeff / s[:rank])
        if np.linalg.norm(M @ u - rhs) > tol:
            raise ArithmeticError("unstable reachability solve")
        return Reachability(u.reshape(steps, -1), None, rank, distance)
