"""Finite observation problems. Numerical LP witnesses, not confidence intervals."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import eye, kron, vstack


class IncompatibleObservation(ValueError):
    """The solver reported an empty feasible set."""


@dataclass(frozen=True)
class Endpoint:
    value: float
    witness: np.ndarray
    dual: np.ndarray


@dataclass(frozen=True)
class Interval:
    lower: Endpoint
    upper: Endpoint


def _array(values, ndim):
    arr = np.asarray(values)
    if arr.ndim != ndim or arr.dtype.kind not in "iuf" or not np.isfinite(arr).all():
        raise ValueError("expected finite, real, dimensionally aligned values")
    return arr.astype(float)


def _solve(E, d, cost):
    # The maximization dual has the opposite sign to HiGHS' equality marginals.
    scale = max(1., np.abs(cost).max())
    def endpoint(sign):
        result = linprog(sign*cost/scale, A_eq=E, b_eq=d, method="highs",
                         options={"primal_feasibility_tolerance": 1e-9,
                                  "dual_feasibility_tolerance": 1e-9})
        if result.status == 2:
            raise IncompatibleObservation(result.message)
        if not result.success:
            raise RuntimeError(result.message)
        p = result.x
        y = sign*scale*result.eqlin.marginals
        value = float(cost @ p)
        if (not np.isfinite(p).all() or not np.isfinite(y).all()
                or p.min() < -1e-8 or not np.allclose(E @ p, d, atol=1e-8, rtol=1e-10)
                or not np.all(sign*(E.T @ y-cost) <= 1e-8*scale)
                or not np.isclose(value, d @ y, atol=1e-8*scale, rtol=1e-10)):
            raise ArithmeticError("primal or dual verification failed")
        return Endpoint(value, p, y)
    lo, hi = endpoint(1), endpoint(-1)
    if lo.value > hi.value+1e-8*scale:
        raise ArithmeticError("inconsistent extrema")
    return Interval(lo, hi)


def bounds(A, b, cost):
    """Range of cost @ p for p on the simplex and A @ p == b.

    Dual weights correspond to normalization followed by the rows of A.
    A may be a matrix of moment functions, not necessarily a stochastic kernel.
    """
    a, b, c = _array(A, 2), _array(b, 1), _array(cost, 1)
    if not c.size or a.shape != (len(b), len(c)):
        raise ValueError("incompatible moment design")
    return _solve(np.vstack([np.ones(len(c)), a]), np.r_[1., b], c)


def coupling_bounds(counts_x, counts_y, cost, known=None):
    """Extrema for two histograms and a subset of linked pairs.

    Witnesses are full integer count tables. Dual weights apply to remaining
    row totals then column totals, with per-pair (unaveraged) cost.
    """
    x, y, c = _array(counts_x, 1), _array(counts_y, 1), _array(cost, 2)
    m, n = len(x), len(y)
    known = np.zeros_like(c) if known is None else _array(known, 2)
    if c.shape != (m, n) or known.shape != c.shape:
        raise ValueError("cost and linked counts must match both axes")
    for a in (x, y, known):
        if np.any(a < 0) or np.any(a != np.floor(a)) or a.sum() > 2**52:
            raise ValueError("invalid integer counts")
    total = x.sum()
    if total <= 0 or total != y.sum():
        raise ValueError("expected same positive total")
    d = np.r_[x-known.sum(1), y-known.sum(0)]
    if d.min() < 0:
        raise IncompatibleObservation("linked counts exceed margins")
    E = vstack([kron(eye(m), np.ones((1,n))), kron(np.ones((1,m)), eye(n))], format="csr")
    r = _solve(E, d, c.ravel())

    def recover(end):
        counts = np.rint(end.witness).astype(np.int64)
        if (not np.array_equal(E @ counts, d) or np.any(counts < 0)
                or not np.allclose(counts, end.witness, atol=1e-7, rtol=0)):
            raise ArithmeticError("could not recover integer coupling")
        table = known.astype(np.int64)+counts.reshape(m,n)
        return Endpoint(float(np.sum(c*(table/total))), table, end.dual)
    return Interval(recover(r.lower), recover(r.upper))
