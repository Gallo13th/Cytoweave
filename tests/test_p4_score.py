import numpy as np
import pytest
from cytoweave.p4_score import metrics, wilson


def test_metrics_identity():
    y = np.array([0.0, 0.1, 0.3, 0.6, 0.8])
    m = metrics(y, y.copy())
    assert m["rmse"] == 0.0
    assert m["mae"] == 0.0
    assert m["ordinal"] == 1.0
    assert m["direction"] == 1.0
    assert m["spearman"] == pytest.approx(1.0)
    assert m["wasserstein"] == 0.0


def test_metrics_known():
    y = np.array([0.0, 0.2, 0.5, 0.9])
    p = np.array([0.1, 0.1, 0.6, 0.8])
    m = metrics(y, p)
    assert m["rmse"] == pytest.approx(np.sqrt(np.mean((y - p) ** 2)))
    assert m["mae"] == pytest.approx(np.mean(np.abs(y - p)))
    assert m["ordinal"] == pytest.approx(0.5)
    assert m["direction"] == pytest.approx(0.75)
    assert m["wasserstein"] == pytest.approx(0.1)


def test_spearman_constant():
    m = metrics(np.array([0.2, 0.2]), np.array([0.1, 0.9]))
    assert m["spearman"] is None


def test_ordinal_inclusive_lower():
    y = np.array([0.1, 0.3, 0.6])
    p = np.array([0.099, 0.299, 0.599])
    assert metrics(y, p)["ordinal"] == 0.0


def test_direction_threshold():
    y = np.array([0.05, 0.051, 0.0])
    p = np.array([0.0, 0.06, 0.05])
    assert metrics(y, p)["direction"] == 1.0


def test_wilson():
    assert wilson(0, 0) is None
    lo, hi = wilson(5, 10)
    assert lo == pytest.approx(0.236593, rel=1e-5)
    assert hi == pytest.approx(0.763407, rel=1e-5)


def test_invalid():
    with pytest.raises(ValueError):
        metrics(np.array([]), np.array([]))
    with pytest.raises(ValueError):
        metrics(np.array([[0.1]]), np.array([[0.1]]))
    with pytest.raises(ValueError):
        metrics(np.array([0.1]), np.array([0.1, 0.2]))
    with pytest.raises(ValueError):
        metrics(np.array([np.nan]), np.array([0.1]))
    with pytest.raises(ValueError):
        metrics(np.array([1.2]), np.array([0.1]))
    with pytest.raises(TypeError):
        metrics([0.1], np.array([0.1]))
    with pytest.raises(ValueError):
        wilson(1, 0)
    with pytest.raises(ValueError):
        wilson(2, 1)
    with pytest.raises(TypeError):
        wilson(0.5, 10)
