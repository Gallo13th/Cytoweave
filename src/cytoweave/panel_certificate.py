"""Finite certificates for the AIVC count law. See docs/math/aivc-stage-m.md."""

from bisect import bisect_right
from dataclasses import dataclass
from fractions import Fraction
from itertools import accumulate

from .estimability import _exact


def _positive(x):
    if type(x) is not int or x <= 0:
        raise ValueError("expected a positive Python integer")
    return x


@dataclass(frozen=True, init=False)
class IntegerKernel:
    """Exact positive integer mass and rational detection tilt parametrization.

    Randomness assumes independent uniform rng.randrange calls. No truncation,
    replacement of rejected rows or adaptive change of input parameters.
    """

    cumulative: tuple[int, ...]
    sparse: tuple[tuple[int, int, int], ...]
    acceptance_floor: Fraction

    def __init__(self, mass, tilts):
        cumulative = tuple(accumulate(_positive(v) for v in mass))
        pairs = tuple(tilts)
        if not cumulative or len(cumulative) != len(pairs):
            raise ValueError("mass and tilts must have the same positive length")
        sparse = []
        floor = Fraction(1)
        for i, pair in enumerate(pairs):
            n, d = pair
            _positive(n)
            _positive(d)
            if n != d:
                sparse.append((i, n, d))
                floor *= Fraction(min(n, d), max(n, d))
        object.__setattr__(self, "cumulative", cumulative)
        object.__setattr__(self, "sparse", tuple(sparse))
        object.__setattr__(self, "acceptance_floor", floor)

    def draw(self, depth, rng, limit):
        """Return one row conditional on success. A timeout invalidates the panel."""
        _positive(depth)
        _positive(limit)
        for _ in range(limit):
            counts = [0] * len(self.cumulative)
            for _ in range(depth):
                counts[bisect_right(self.cumulative, rng.randrange(self.cumulative[-1]))] += 1
            for i, n, d in self.sparse:
                if n > d and not counts[i] and rng.randrange(n) >= d:
                    break
                if n < d and counts[i] and rng.randrange(d) >= n:
                    break
            else:
                return tuple(counts)
        raise TimeoutError("no accepted row within the proposal budget")

    def panel_error(self, depth, rows, limit, *, eta_inf=0, delta_l1=0):
        """TV upper bound including failure for rows with these uniform bounds.

        eta_inf and delta_l1 must be certified rational parameter error bounds.
        Does not cover changes of mixture, selection, or shared environment.
        """
        _positive(depth)
        _positive(rows)
        _positive(limit)
        e, d = _exact(eta_inf), _exact(delta_l1)
        if min(e, d) < 0:
            raise ValueError("negative parameter error")
        tv = (2 * depth * e + d) / 4
        failure = 1 - self.acceptance_floor
        # If a cheap lower bound already saturates the union bound, avoid
        # exponentiating enormous fractions with a negligible acceptance floor.
        if rows * (tv + 1 - limit * self.acceptance_floor) >= 1:
            return Fraction(1)
        return min(Fraction(1), rows * (tv + failure**limit))


def _interval(pair):
    lo, hi = map(_exact, pair)
    if lo > hi:
        raise ValueError("reversed interval")
    return lo, hi


def compatible_boxes(boxes, observed):
    """Filter a supplied cover by simultaneous rational interval overlap.

    Each box is (predicted_observation_intervals, target_interval).
    Retains disjoint target intervals separately. An empty result contradicts
    the observations only if the input cover and enclosures are valid.
    """
    data = tuple(map(_interval, observed))
    if not data:
        raise ValueError("missing observation constraints")
    result = []
    for predictions, target in boxes:
        values = tuple(map(_interval, predictions))
        q = _interval(target)
        if len(data) != len(values):
            raise ValueError("observation axes disagree")
        if all(a <= d and c <= b for (a, b), (c, d) in zip(data, values, strict=True)):
            result.append(q)
    return tuple(result)


METRICS_26 = ("PDS", "MSE", "FIDELITY", "REACH", "JACCARD", "NMAE")


def scaled_interval(metric, raw, baseline, repeat):
    """Exact rule-3 scaled range over an independent rational input box.

    Inputs are prevalidated raw metric and anchor intervals from one context.
    If they share unknowns the box gives an outer bound. A zero denominator
    anywhere in this box prevents a certificate.
    """
    if metric not in METRICS_26:
        raise ValueError("unknown metric")
    (u, v), (b, c), (r, s) = (_interval(x) for x in (raw, baseline, repeat))
    if max(b, r) <= min(c, s):
        raise ValueError("indistinguishable anchors")
    scores = [(x - y) / (z - y) for x in (u, v) for y in (b, c) for z in (r, s)]
    if metric == "MSE":
        scores = [min(Fraction(1), max(Fraction(0), x)) for x in scores]
    if metric == "NMAE":
        scores = [max(Fraction(-6), x) for x in scores]
    return min(scores), max(scores)


def challenge26_interval(contexts):
    """Aggregate three complete, distinct context mappings, never pooled anchors."""
    if len(contexts) != 3:
        raise ValueError("expected three distinct contexts")
    lo = hi = Fraction(0)
    for context in contexts.values():
        if set(context) != set(METRICS_26):
            raise ValueError("missing or unknown metric")
        for metric in METRICS_26:
            low, high = scaled_interval(metric, *context[metric])
            lo += low
            hi += high
    return lo / 18, hi / 18
