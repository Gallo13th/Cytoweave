import math
import pytest
from cytoweave.score_guard import audit


def test_compatible_and_standardized():
    assert audit(11, 10, 12, 10, 20, 1) == {
        "status": "compatible",
        "standardized": 0.1,
    }


def test_invalid_only_when_full_interval_outside():
    assert audit(9.4, 10, None, None, None, 1)["status"] == "invalid"
    assert audit(9.5, 10, None, None, None, 1)["status"] == "compatible"
    assert audit(12.5, None, 12, None, None, 1)["status"] == "compatible"
    assert audit(12.6, None, 12, None, None, 1)["status"] == "invalid"

@pytest.mark.parametrize("baseline,anchor", [(None, 20), (10, None), (10, 10)])
def test_standardized_none(baseline, anchor):
    assert audit(11, None, None, baseline, anchor, 1)["standardized"] is None

@pytest.mark.parametrize("args", [
    (math.nan, None, None, None, None, 1),
    (1, None, None, None, None, math.inf),
    (1, None, None, None, None, 0),
    (1, 2, 1, None, None, 1),
    (1, None, None, math.inf, None, 1),
])
def test_rejects(args):
    with pytest.raises(ValueError):
        audit(*args)
