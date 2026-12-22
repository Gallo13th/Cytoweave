import math
import pytest
from tools.verify.exchange_reference import verify


def test_t0_single():
    d = verify((2, 3, 0.5), [(0, 3)])
    assert d["observations"] == [3.0]
    assert d["predictions"] == pytest.approx([3.0])
    assert d["max_error"] < 1e-9
    assert d["max_mass_error"] < 1e-9


def test_unordered_duplicates():
    A0, B0, k = 1.0, 0.0, 0.2
    b1 = B0 - A0 * math.expm1(-k * 1)
    b2 = B0 - A0 * math.expm1(-k * 2)
    rows = [(2, b2), (0, B0), (2, b2), (1, b1)]
    d = verify((A0, B0, k), rows)
    assert d["observations"] == [b2, B0, b2, b1]
    assert d["predictions"] == pytest.approx([b2, B0, b2, b1])
    assert d["max_error"] < 1e-6
    assert d["max_mass_error"] < 1e-8


def test_reject_bad():
    with pytest.raises(ValueError):
        verify((1, 0, 0.1), [])
    with pytest.raises(ValueError):
        verify((1, 0, 0.1), [(0, float("nan"))])
    with pytest.raises(ValueError):
        verify((1, 0, 0.1), [(-1, 0)])
    with pytest.raises(ValueError):
        verify((True, 0, 0.1), [(0, 0)])
    with pytest.raises(ValueError):
        verify((1, 0, float("inf")), [(0, 0)])


def test_nll():
    d = verify((0, 1, 0), [(0, 1.2), (1, 1)])
    exp = 2 * 0.5 * math.log(2 * math.pi * 0.1**2) + (0.2**2) / (2 * 0.1**2)
    assert d["nll"] == pytest.approx(exp)
    assert d["predictions"] == pytest.approx([1.0, 1.0])


def test_normal_observation_can_be_negative():
    assert verify((2, 0, 0.25), [(0, -0.01)])["observations"] == [-0.01]
