"""Square-root information updates for independent linear Gaussian evidence blocks.

All columns must already use the same identified coordinates and scales. A key
denotes one joint error block, not an individual row or a publication alias.
"""

import numpy as np
from scipy.linalg import solve_triangular


def _real(value, ndim):
    a = np.asarray(value)
    if a.ndim != ndim or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError("expected finite real arrays")
    return a.astype(float, copy=True)


def _chol(value, n):
    a = _real(value, 2)
    if not n or a.shape != (n, n) or not np.allclose(a, a.T, rtol=1e-12, atol=0):
        raise ValueError("expected symmetric covariance of matching dimension")
    try:
        return np.linalg.cholesky(a)
    except np.linalg.LinAlgError as exc:
        raise ValueError("covariance must be positive definite") from exc


def factor(A, y, R, B=None):
    """Compress y=A beta+B gamma+e, covariance R. Profile unrestricted local gamma.

    Returns X,z with profiled negative twice log likelihood ||X beta-z||²
    up to a beta-independent constant. Not for comparing different nuisance models.
    """
    a, y = _real(A, 2), _real(y, 1)
    n, p = a.shape
    if not p or len(y) != n:
        raise ValueError("incompatible design")
    L = _chol(R, n)
    x = solve_triangular(L, a, lower=True)
    z = solve_triangular(L, y, lower=True)
    scale = np.linalg.norm(x, ord="fro")
    if B is not None:
        b = _real(B, 2)
        if len(b) != n or not b.shape[1]:
            raise ValueError("incompatible nuisance design")
        u, s, _ = np.linalg.svd(solve_triangular(L, b, lower=True), full_matrices=False)
        q = u[:, s > max(b.shape) * np.finfo(float).eps * s[0]]
        x -= q @ (q.T @ x)
        z -= q @ (q.T @ z)
    # Use the *pre*-projection scale so exact confounding cannot become a
    # spurious rank-one constraint after round-off.
    u, s, vh = np.linalg.svd(x, full_matrices=False)
    keep = s > 8 * max(n, p) * np.finfo(float).eps * scale
    return s[keep, None] * vh[keep], u[:, keep].T @ z


def _append(root, X, z):
    """Insert rows into the upper triangular augmented system [R | h]."""
    updated = root.copy()
    for row, obs in zip(X, z):
        v = np.append(row, obs)
        for j in range(len(row)):
            if v[j] == 0:
                continue
            a = updated[j, j]
            r = np.hypot(a, v[j])
            c, s = a / r, v[j] / r
            x, y = updated[j, j:], v[j:]
            x[:], y[:] = c * x + s * y, c * y - s * x
    if not np.isfinite(updated).all():
        raise ValueError("non-finite update")
    return updated


class SharedGaussian:
    """Fixed-prior, fixed-coordinate posterior with reversible keyed evidence."""

    def __init__(self, mean, cov):
        m = _real(mean, 1)
        self._p = len(m)
        L = _chol(cov, self._p)
        w = solve_triangular(L, np.eye(self._p), lower=True)
        q, r = np.linalg.qr(w)
        self._prior = np.column_stack((r, q.T @ (w @ m)))
        self._root = self._prior
        self._blocks = {}

    @property
    def mean(self):
        return solve_triangular(self._root[:, :-1], self._root[:, -1])

    @property
    def cov(self):
        t = solve_triangular(self._root[:, :-1], np.eye(self._p))
        return t @ t.T

    def variance(self, contrast):
        c = _real(contrast, 1)
        if c.size != self._p:
            raise ValueError("contrast dimension")
        v = solve_triangular(self._root[:, :-1], c, trans="T")
        return float(v @ v)

    def _basis(self):
        if not self._blocks:
            return np.empty((0, self._p))
        x = np.vstack([v[0] for v in self._blocks.values()])
        _, s, vh = np.linalg.svd(x, full_matrices=False)
        return vh[s > max(x.shape) * np.finfo(float).eps * s.max(initial=0)]

    @property
    def rank(self):
        """Numerical data rank, excluding prior information."""
        return len(self._basis())

    def estimable(self, contrast):
        c = _real(contrast, 1)
        if c.size != self._p:
            raise ValueError("contrast dimension")
        q = self._basis()
        return bool(np.linalg.norm(c - (c @ q.T) @ q) <= 1e-10 * np.linalg.norm(c))

    def _rebuild(self, blocks):
        root = self._prior
        for x, z in blocks.values():
            root = _append(root, x, z)
        self._blocks, self._root = blocks, root

    def put(self, key, X, z, *, replace=False):
        """Insert new data or explicitly replace one entire existing error block."""
        if (
            not isinstance(key, str)
            or not key.strip()
            or (key in self._blocks) != replace
        ):
            raise ValueError("expected a new ID, or an existing ID with replace=True")
        x, z = _real(X, 2), _real(z, 1)
        if x.shape != (len(z), self._p):
            raise ValueError("incompatible factor")
        if replace:
            self._rebuild({**self._blocks, key: (x, z)})
        else:
            root = _append(self._root, x, z)
            self._blocks[key] = (x, z)
            self._root = root

    def drop(self, key):
        blocks = self._blocks.copy()
        del blocks[key]
        self._rebuild(blocks)
