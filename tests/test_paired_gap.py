import pytest
from cytoweave.paired_gap import gap


def test_basic():
    r = gap([1, 2, 3], [2, 2, 4])
    assert r["n"] == 3 and r["wins"] == 2 and r["ties"] == 1 and r["losses"] == 0
    assert r["gain"] == pytest.approx(2 / 3) and r["low"] <= r["gain"] <= r["high"]


def test_higher():
    r = gap([3], [1], higher=True)
    assert r["gain"] == 2 and r["wins"] == 1 and r["low"] == r["high"] == 2


def test_bad():
    for args in (([], []), ([1, float("nan")], [1, 2]), ([1], [1, 2])):
        with pytest.raises(ValueError):
            gap(*args)
