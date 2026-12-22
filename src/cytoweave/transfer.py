"""Additive multi-source response model. Rows denote interventions, never cells."""

from dataclasses import dataclass
import numpy as np


def matrix(a):
    x = np.asarray(a)
    if (
        x.ndim != 2
        or min(x.shape) == 0
        or x.dtype.kind not in "iuf"
        or not np.isfinite(x).all()
    ):
        raise ValueError("expected finite real matrix")
    return x.astype(float, copy=False)


def unit_rows(a):
    x = matrix(a)
    lengths = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, lengths, where=lengths > 0, out=np.zeros_like(x))


def _prepare(parts, y):
    y = matrix(y)
    xs = tuple(matrix(x) for x in parts)
    if not xs or any(len(x) != len(y) for x in xs):
        raise ValueError("training rows do not match")
    return xs, y


def _center(xs):
    return tuple(x - x.mean(0) for x in xs)


def select_alpha(parts, y, grid):
    """Exact training leave-one-intervention-out mean Euclidean distance."""
    xs, y = _prepare(parts, y)
    n = len(y)
    grid = np.asarray(grid, dtype=float)
    if (
        n < 2
        or grid.ndim != 1
        or not grid.size
        or not np.isfinite(grid).all()
        or (grid <= 0).any()
    ):
        raise ValueError("invalid LOO design")
    gram = sum(z @ z.T for z in _center(xs))
    yc = y - y.mean(0)
    cov = yc @ yc.T
    eye = np.eye(n)
    losses = []
    for a in grid:
        r = a * np.linalg.solve(gram + a * eye, eye)
        den = np.diag(r) - 1 / n
        if np.any(den <= 1e-12):
            raise ValueError("unstable LOO leverage")
        # Diagonal of R Y Y^T R^T avoids creating an output-sized matrix per alpha.
        sq = np.sum((r @ cov) * r, axis=1)
        losses.append(np.mean(np.sqrt(np.maximum(sq, 0)) / den))
    return float(grid[np.argmin(losses)]), np.array(losses)


@dataclass(frozen=True)
class ResponseModel:
    blocks: tuple
    coef: np.ndarray
    intercept: np.ndarray
    alpha: float

    def __post_init__(self):
        x, c = _prepare(self.blocks, self.coef)
        b = np.asarray(self.intercept)
        if (
            b.shape != (c.shape[1],)
            or not np.isfinite(b).all()
            or not np.isfinite(self.alpha)
            or self.alpha <= 0
        ):
            raise ValueError("invalid response state")
        object.__setattr__(self, "blocks", x)
        object.__setattr__(self, "coef", c)
        object.__setattr__(self, "intercept", b.astype(float))

    def predict(self, queries):
        qs = tuple(matrix(q) for q in queries)
        if len(qs) != len(self.blocks) or any(
            len(q) != len(qs[0]) or q.shape[1] != x.shape[1]
            for q, x in zip(qs, self.blocks)
        ):
            raise ValueError("query shape mismatch")
        components = tuple((q @ x.T) @ self.coef for q, x in zip(qs, self.blocks))
        return self.intercept + sum(components), components

    def arrays(self):
        return dict(
            alpha=np.asarray(self.alpha),
            intercept=self.intercept,
            coef=self.coef,
            **{f"block_{i}": x for i, x in enumerate(self.blocks)},
        )

    @classmethod
    def from_arrays(cls, data):
        blocks = tuple(
            data[f"block_{i}"] for i in range(sum(k.startswith("block_") for k in data))
        )
        return cls(blocks, data["coef"], data["intercept"], float(data["alpha"]))


def fit(parts, y, alpha):
    alpha = float(alpha)
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("positive penalty required")
    xs, y = _prepare(parts, y)
    zs = _center(xs)
    k = sum(z @ z.T for z in zs)
    mean = y.mean(0)
    c = np.linalg.solve(k + alpha * np.eye(len(y)), y - mean)
    intercept = mean - sum((x.mean(0) @ z.T) @ c for x, z in zip(xs, zs))
    return ResponseModel(zs, c, intercept, alpha)
