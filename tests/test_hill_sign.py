import pytest
from fractions import Fraction
from cytoweave.hill_sign import sign_on_box


def test_bounds_certify():
    assert sign_on_box([(1, 1, 1)], 1, 2) == 1
    assert sign_on_box([(-1, 1, 1)], 1, 2) == -1
    assert sign_on_box([(Fraction(1, 2), Fraction(2), 2)], 1, 3) == 1


def test_cancellation_and_loose_bounds():
    assert sign_on_box([(1, 1, 1), (-1, 1, 1)], 1, 2) is None


def test_sign_switch_endpoints():
    assert sign_on_box([(1, 1, 1), (-1, 1000, 1)], 1, 100) == 0


def test_invalid():
    for bad in [
        ([(1, 0, 1)], 1, 2),
        ([(1, 1, 0)], 1, 2),
        ([(1, 1, 1)], 0, 2),
        ([(1, 1, 1)], 2, 2),
        ([(1, 1)], 1, 2),
        ([], 1, 2),
    ]:
        with pytest.raises((ValueError, TypeError)):
            sign_on_box(*bad)
    with pytest.raises(TypeError):
        sign_on_box([(0.5, 1, 1)], 1, 2)


def test_typed_partial_signs():
    from cytoweave.hill_sign import additive_edges

    terms = [(1, 1, 1), (-1, 1000, 1)]
    assert sign_on_box(terms, 1, 2) == 1 and sign_on_box(terms, 100, 101) == -1
    e = additive_edges(
        ("reaction", "X"),
        {("protein", "X"): (terms, 1, 2), ("transcript", "X"): ([(-2, 2, 2)], 1, 2)},
    )
    assert e == (("protein:X", "reaction:X", 1), ("transcript:X", "reaction:X", -1))

    def f(x, y):
        return x / (1 + x) - x / (1000 + x) - 2 * y * y / (4 + y * y)

    assert f(1.51, 1.5) > f(1.5, 1.5) > f(1.5, 1.51)
