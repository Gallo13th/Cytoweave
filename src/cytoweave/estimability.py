"""Small exact observation designs and reference-invariant error diagnostics."""
from dataclasses import dataclass
from fractions import Fraction
from numbers import Rational

import numpy as np


def _exact(value):
    if isinstance(value, bool) or not isinstance(value, Rational):
        raise TypeError("supply integers or fractions, not rounded measurements")
    return Fraction(int(value.numerator), int(value.denominator))


@dataclass(frozen=True)
class Certificate:
    """Exactly one of observation weights or a normalized null direction."""
    weights: tuple[Fraction, ...] | None
    witness: tuple[Fraction, ...] | None


def certify(design, target):
    """Decide estimability of target @ theta from design @ theta over R^n.

    Exact row operations on [design.T | target | I] simultaneously track
    observation weights and a separating null vector when the solve fails.
    For small rational designs only. No positivity constraints or noise model.
    """
    a = [tuple(map(_exact, row)) for row in design]
    ell = tuple(map(_exact, target))
    m, n = len(a), len(ell)
    if not n or not m or any(len(row) != n for row in a):
        raise ValueError("empty or incompatible design")
    rows = [[row[i] for row in a] + [ell[i]] +
            [Fraction(int(i == j)) for j in range(n)] for i in range(n)]
    pivots = []
    for j in range(m):
        k = len(pivots)
        pivot = next((i for i in range(k, n) if rows[i][j]), None)
        if pivot is None:
            continue
        rows[k], rows[pivot] = rows[pivot], rows[k]
        rows[k] = [v / rows[k][j] for v in rows[k]]
        for i in range(n):
            if i != k and rows[i][j]:
                factor = rows[i][j]
                rows[i] = [x-factor*y for x, y in zip(rows[i], rows[k], strict=True)]
        pivots.append(j)
    for row in rows[len(pivots):]:
        if row[m]:
            return Certificate(None, tuple(v / row[m] for v in row[m+1:]))
    weights = [Fraction(0)] * m
    for i, j in enumerate(pivots):
        weights[j] = rows[i][m]
    return Certificate(tuple(weights), None)


def residual_parts(residual):
    """Split MSE over the last axis into offset and centered MSE."""
    r = np.asarray(residual, dtype=float)
    if r.ndim < 1 or not r.size or r.shape[-1] < 2 or not np.isfinite(r).all():
        raise ValueError("need at least two aligned finite observations per series")
    with np.errstate(over="raise", invalid="raise"):
        mu = r.mean(axis=-1, keepdims=True)
        return mu[..., 0]**2, ((r-mu)**2).mean(axis=-1)


def binary_couplings(p, q):
    """Joint tables attaining minimum and maximum binary disagreement."""
    p, q = _exact(p), _exact(q)
    if not (0 <= p <= 1 and 0 <= q <= 1):
        raise ValueError("invalid probability")

    def table(a):
        return ((1-p-q+a, q-a), (p-a, a))

    return table(min(p, q)), table(max(Fraction(0), p+q-1))
