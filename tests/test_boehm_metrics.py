import numpy as np
import pytest
from tools.verify.boehm_metrics import metrics


def test_metrics_basic():
    y = np.array([1.0, 3.0, 2.0, 4.0])
    model = np.array([0.0, 2.0, 1.0, 5.0])
    reference = np.array([-2.0, 0.5, 4.0, 1.0])
    sigma = 2.0
    out = metrics(y, model, reference, sigma)
    assert out["rmse"] == pytest.approx(1.0)
    assert out["mean_rmse"] == pytest.approx(np.sqrt(1.25))
    assert out["initial_rmse"] == pytest.approx(np.sqrt(3.5))
    assert out["direction_hit"] == pytest.approx(1.0)
    assert out["reference_max_abs"] == pytest.approx(4.0)
    const = 0.5 * np.log(2.0 * np.pi * sigma**2)
    assert out["nll"] == pytest.approx(4 * (const + 1.0 / (2.0 * sigma**2)))


def test_metrics_validation():
    good = np.array([1.0, 2.0])
    with pytest.raises(ValueError):
        metrics(good, good[:1], good, 1.0)
    with pytest.raises(ValueError):
        metrics(good.reshape(2, 1), good, good, 1.0)
    with pytest.raises(ValueError):
        metrics(np.array([1.0, np.nan]), good, good, 1.0)
    with pytest.raises(ValueError):
        metrics(good, good, good, 0.0)


def test_reference_error_is_difference():
    assert metrics([3, 5], [3, 5], [3, 5], 1)["reference_max_abs"] == 0
