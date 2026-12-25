import itertools
import numpy as np
import pytest
from cytoweave.challenge_bounds import rank_ceiling, recall_ceiling


def test_rank_against_all_orders():
    p = np.array([0.2, 0.1, 0.5, 0.2])
    for year, denom in [(2025, 4), (2026, 3)]:
        best = max(1 - p @ ranks / denom for ranks in itertools.permutations(range(4)))
        assert rank_ceiling(p, year) == pytest.approx(best)
    assert rank_ceiling(np.full(100, 0.01), 2025) == pytest.approx(0.505)
    assert rank_ceiling([0.5, 0.5], 2026) == 0.5
    for invalid in ([1], [0.1, 0.1], [2, -1], [np.nan, 1]):
        with pytest.raises(ValueError):
            rank_ceiling(invalid, 2026)


def brute(real, weights, k):
    S, G = real.shape
    best = -1.0
    for order in itertools.permutations(range(G), k):
        value = 0.0
        for s, w in enumerate(weights):
            r = int(real[s].sum())
            if r == 0:
                continue
            m = min(k, r)
            hits = sum(bool(real[s, order[i]]) for i in range(m))
            value += float(w) * hits / r
        best = max(best, value)
    return best


def test_bruteforce_small():
    real = np.array(
        [
            [1, 0, 1, 0],
            [0, 1, 1, 0],
            [1, 1, 0, 1],
            [0, 0, 0, 0],
        ],
        dtype=bool,
    )
    weights = np.array([0.1, 0.2, 0.3, 0.4])
    for k in range(5):
        value, order = recall_ceiling(real, weights, k)
        assert value == pytest.approx(brute(real, weights, k))
        assert len(order) == k
        assert len(set(order)) == k
        assert all(0 <= j < real.shape[1] for j in order)


def test_zero_and_k_zero():
    real = np.zeros((3, 5), dtype=bool)
    weights = np.array([0.2, 0.3, 0.5])
    value, order = recall_ceiling(real, weights, 3)
    assert value == 0.0
    assert len(order) == 3 and len(set(order)) == 3
    value, order = recall_ceiling(real, weights, 0)
    assert value == 0.0 and order == []


def test_strict_validation():
    real = np.array([[True, False], [False, True]])
    weights = np.array([0.5, 0.5])
    with pytest.raises(ValueError):
        recall_ceiling(real.astype(int), weights, 1)
    with pytest.raises(ValueError):
        recall_ceiling(real, np.array([0.6, 0.6]), 1)
    with pytest.raises(ValueError):
        recall_ceiling(real, np.array([-0.5, 1.5]), 1)
    with pytest.raises(ValueError):
        recall_ceiling(real, weights, 3)
    with pytest.raises(ValueError):
        recall_ceiling(real, weights, -1)
    with pytest.raises(ValueError):
        recall_ceiling(real, weights, True)
