"""Exact dual certificates, marginal couplings, reference-free losses."""
from fractions import Fraction as F
from itertools import product

import numpy as np
import pytest

from cytoweave.estimability import binary_couplings, certify, residual_parts


def check(a, ell):
    proof = certify(a, ell)
    if proof.weights is not None:
        assert proof.witness is None
        np.testing.assert_array_equal(np.asarray(a, object).T @ proof.weights, ell)
    else:
        np.testing.assert_array_equal(np.asarray(a, object) @ proof.witness, [0]*len(a))
        assert np.dot(ell, proof.witness) == 1
    return proof


def test_relative_observations_and_external_anchor():
    a = [[-1, 1, 0], [-1, 0, 1]]
    assert check(a, [0, -1, 1]).weights == (-1, 1)
    assert check(a, [0, 0, 1]).witness == (1, 1, 1)
    assert check(a + [[1, 0, 0]], [0, 0, 1]).weights == (0, 1, 1)
    assert check(a[:1], [0, -1, 1]).witness is not None


def test_coupled_parameters_and_redundant_equations():
    assert check([[1, 1]], [1, 0]).witness == (1, -1)
    assert check([[1, 2], [0, 0]], [3, 6]).weights == (3, 0)
    assert check([[0, 0]], [0, 0]).weights == (0,)
    assert check([[F(2, 3), 0]], [1, 0]).weights == (F(3, 2),)
    n = 10**30
    assert check([[n, n+1], [n+1, n+2]], [1, 0]).weights == (-n-2, n+1)


def test_all_small_sign_designs():
    for a, b, c, d in product((-1, 0, 1), repeat=4):
        for ell in ([0, 1], [1, 0], [1, 1]):
            check([[a, b], [c, d]], ell)


@pytest.mark.parametrize("a,ell", [([], [0]), ([[]], []), ([[1]], [1, 0])])
def test_invalid_shapes(a, ell):
    with pytest.raises(ValueError):
        certify(a, ell)


@pytest.mark.parametrize("value", [True, .3, np.nan, "1"])
def test_non_exact_design(value):
    with pytest.raises(TypeError):
        certify([[value]], [1])


def test_reference_invariant_error_and_pair_identity():
    r = np.array([[1., 2., 4.], [0., -1., 2.]])
    offset, shape = residual_parts(r)
    np.testing.assert_allclose(offset + shape, (r*r).mean(-1))
    pairs = r[:, :, None] - r[:, None, :]
    np.testing.assert_allclose(shape, (pairs*pairs).mean((1, 2))/2)
    shifted, same = residual_parts(r + [[7.5], [-3]])
    np.testing.assert_allclose(shape, same)
    assert not np.allclose(offset, shifted)
    for bad in ([], [1], [1, np.nan], [1, np.inf]):
        with pytest.raises(ValueError):
            residual_parts(bad)


def test_binary_tables_are_sharp():
    for i, j in product(range(7), repeat=2):
        p, q = F(i, 6), F(j, 6)
        lo, hi = binary_couplings(p, q)
        for table in (lo, hi):
            assert min(sum(table, ())) >= 0 and sum(sum(table, ())) == 1
            assert sum(table[1]) == p and sum(row[1] for row in table) == q
        assert lo[0][1]+lo[1][0] == abs(p-q)
        assert hi[0][1]+hi[1][0] == min(p+q, 2-p-q)
    with pytest.raises(ValueError):
        binary_couplings(-1, 0)
