"""Reuse reference order in pdex for the 100 contrasts. Run in an isolated process."""

from types import SimpleNamespace
import numpy as np
from numba import njit, prange
from numba_mwu._core import _mwu_stats_from_rank_sum
import pdex


@njit
def tie(n):
    return n * n * n - n


@njit(parallel=True)
def index(ref):
    ties = np.zeros(len(ref))
    for i in prange(len(ref)):
        v = ref[i]
        v.sort()
        j = 0
        while j < len(v):
            k = j + 1
            while k < len(v) and v[k] == v[j]:
                k += 1
            ties[i] += tie(k - j)
            j = k
    return ties


@njit(parallel=True)
def ranked(group, ref, base):
    m, n = group.shape[1], ref.shape[1]
    u = np.empty(len(group))
    p = np.empty(len(group))
    for i in prange(len(group)):
        x = np.sort(group[i])
        y = ref[i]
        total = base[i]
        s = 0.0
        j = 0
        while j < m:
            k = j + 1
            while k < m and x[k] == x[j]:
                k += 1
            a = np.searchsorted(y, x[j])
            b = np.searchsorted(y, x[j], side="right")
            total += tie(b - a + k - j) - tie(b - a)
            s += (k - j) * (a + b) * 0.5
            j = k
        u[i], p[i] = _mwu_stats_from_rank_sum(
            s + m * (m + 1) * 0.5, m, n, total, True, 0
        )
    return u, p


def cached_de(real, **kwargs):
    orig = pdex.mwu
    cache = []

    def run(x, y):
        if not cache:
            ref = np.array(y.T, order="C", copy=True)
            cache.extend([y, ref, index(ref)])
        assert y is cache[0]
        u, p = ranked(np.ascontiguousarray(x.T), cache[1], cache[2])
        cols = np.arange(0, x.shape[1], 127)
        exact = orig(x[:, cols], y[:, cols])
        np.testing.assert_array_equal(u[cols], exact.statistic)
        np.testing.assert_allclose(p[cols], exact.pvalue, atol=1e-14, rtol=1e-12)
        return SimpleNamespace(statistic=u, pvalue=p)

    pdex.mwu = run
    try:
        return pdex.pdex(real, **kwargs)
    finally:
        pdex.mwu = orig
