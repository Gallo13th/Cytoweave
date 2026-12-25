import math
import pytest
from tools.analysis.df_peer_gate import position, acceptable

def test_ranks_and_tolerance():
    assert position(10, [9, 8, 10], "min") == 3
    assert position(10, [11, 12, 10], "max") == 3
    assert position(10, [10.0, 10.0], "min") == 1
    assert position(10, [10 - 5e-13, 10 - 2e-12], "min") == 2
    assert position(10, [10 + 5e-13, 10 + 2e-12], "max") == 2

@pytest.mark.parametrize("value, peers, direction", [
    (1, [], "min"),
    (math.inf, [1], "min"),
    (1, [math.nan], "max"),
    (1, [1], "avg"),
])
def test_invalid(value, peers, direction):
    with pytest.raises(ValueError):
        position(value, peers, direction)


def test_tradeoff_requires_both_gains_and_both_cost_limits():
    assert acceptable(3,.10,.01,.01)
    assert not acceptable(4,.01,.10,.10)
    assert not acceptable(0,.11,.10,.10)
    assert not acceptable(-2,-.05,.009,.10)
    assert not acceptable(1,.01,.05,0)
    with pytest.raises(ValueError):
        acceptable(1,.01,math.nan,.1)
