"""Independent validation replicates and fixed-forecast lack of fit."""
from typing import NamedTuple

import numpy as np
from scipy.stats import f as f_dist


def _vector(x):
    a = np.asarray(x, dtype=float)
    if a.ndim != 1 or not a.size or not np.isfinite(a).all():
        raise ValueError("expected a nonempty finite vector")
    return a


def paired_risk(y1, y2, pred):
    """Return squared error of pair mean, estimated noise and signed excess.

    Unbiased for latent squared error given independent centered errors
    around a common target, conditional on the frozen prediction.
    """
    a, b, p = map(_vector, (y1, y2, pred))
    if not a.shape == b.shape == p.shape:
        raise ValueError("unaligned replicates")
    with np.errstate(over="raise", invalid="raise"):
        return ((a-p)/2+(b-p)/2)**2, ((a-b)/2)**2, (a-p)*(b-p)


class FitCheck(NamedTuple):
    pure_ss: float
    lack_ss: float
    pure_df: int
    lack_df: int
    statistic: float
    pvalue: float


def lack_of_fit(groups, predictions, *, fit_offset=False):
    """F reference for independent Gaussian errors with one common variance.

    Predictions are external. Optionally fit a single additive intercept
    across all observations, consuming one numerator degree of freedom.
    """
    pred = _vector(predictions)
    samples = [_vector(group) for group in groups]
    if len(samples) != len(pred) or not isinstance(fit_offset, bool):
        raise ValueError("one prediction per group and a boolean offset flag required")
    sizes = np.array([len(group) for group in samples])
    df = int(sizes.sum())-len(pred)
    k = len(pred)-int(fit_offset)
    if min(df, k) <= 0:
        raise ValueError("both degrees of freedom must be positive")
    with np.errstate(over="raise", invalid="raise"):
        means = np.array([g.mean() for g in samples])
        pure = sum(np.sum((g-m)**2) for g, m in zip(samples, means))
        if pure <= 0:
            raise ValueError("pure error must be positive")
        diff = means-pred
        if fit_offset:
            diff -= np.average(diff, weights=sizes)
        lack = np.sum(sizes*diff**2)
        statistic = (lack/k)/(pure/df)
        return FitCheck(float(pure), float(lack), df, k, float(statistic),
                        float(f_dist.sf(statistic, k, df)))
