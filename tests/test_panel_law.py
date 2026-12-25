"""Synthetic checks only. No external panels or fitted parameters."""

import csv
from pathlib import Path

import numpy as np
import pytest
from scipy.special import gammaln, logsumexp
from scipy.stats import mannwhitneyu

from cytoweave.panel_law import guaranteed_scores, margins


def compositions(depth, genes, prefix=()):
    if genes == 1:
        yield prefix + (depth,)
    else:
        for k in range(depth + 1):
            yield from compositions(depth - k, genes - 1, prefix + (k,))


@pytest.mark.parametrize("genes,depth", [(1, 1), (2, 3), (3, 4), (4, 5)])
def test_exhaustive(genes, depth):
    eta = np.linspace(-0.7, 1.1, genes)
    delta = np.linspace(0.2, -0.5, genes)
    z, p = margins(depth, eta, delta)
    x = np.array(list(compositions(depth, genes)))
    log_w = x @ eta + (x > 0) @ delta - gammaln(x + 1).sum(axis=1)
    assert z == pytest.approx(logsumexp(log_w))
    for i in range(genes):
        exact = np.bincount(x[:, i], weights=np.exp(log_w - z), minlength=depth + 1)
        np.testing.assert_allclose(p[i], exact)
    mu = p @ np.arange(depth + 1)
    detected = p[:, 1:].sum(axis=1)
    assert mu.sum() == pytest.approx(depth)
    assert np.all(detected <= mu + 1e-12)
    assert np.all(mu <= depth * detected + 1e-12)
    for step, m in zip(np.eye(2 * genes) * 1e-5, np.r_[mu, detected]):
        deriv = sum(sign * margins(depth, eta + sign * step[:genes],
                                   delta + sign * step[genes:])[0] for sign in [-1, 1])
        assert deriv / 2e-5 == pytest.approx(m, abs=1e-8)


def test_shift_and_identification():
    eta = np.array([1000., -700., 350.])
    delta = np.array([-800., 900., 0.])
    z, p = margins(6, eta, delta)
    z2, p2 = margins(6, eta + 1234.5, delta)
    assert np.isfinite(z) and np.isfinite(p).all() and (p >= 0).all()
    np.testing.assert_allclose(p2, p, atol=1e-12)
    assert z2 - z == pytest.approx(1234.5 * 6)
    np.testing.assert_allclose(margins(1, eta, delta)[1],
                               margins(1, eta + delta, np.zeros(3))[1])
    np.testing.assert_allclose(margins(2, [0, 0], [0, 0])[1], [[.25, .5, .25]] * 2)


def test_validation():
    for depth in [True, False, 0, 129, 2.0, np.float64(2)]:
        with pytest.raises(ValueError):
            margins(depth, [1], [0])
    for eta in [[0.], [np.inf, 0.], [[0., 1.]], [], [False, 1], [0, 1j], ["1", "2"]]:
        with pytest.raises(ValueError):
            margins(2, eta, [0, 0])


def test_same_depth_budget_and_log_means_different_calls():
    def cycles(row, repeats):
        return np.tile([np.roll(row, i) for i in range(3)], (repeats, 1))

    a, b = cycles([0, 5, 5], 120), cycles([1, 1, 8], 120)
    control = np.vstack([cycles([10, 0, 0], 60), cycles([2, 4, 4], 60)])
    for panel in (a, b, control):
        assert panel.shape == (360, 3) and np.all(panel.sum(axis=1) == 10)
    np.testing.assert_allclose(a.mean(0), b.mean(0))
    np.testing.assert_allclose(np.log1p(a).mean(0), np.log1p(b).mean(0))
    # A is the first reference. Keep a second candidate and the shared control
    # fixed. Compute this query's three raw quantities, without a ranking tie.
    other = cycles([10, 0, 0], 120)
    base = np.log1p(control).mean(0)
    reference = np.array([np.log1p(x).mean(0) for x in (a, other)])
    # Symmetry makes all three p-values identical, hence BH leaves them unchanged.
    for panel, probability, calls in ((a, 11 / 18, True), (b, .5, False)):
        result = mannwhitneyu(panel, control, axis=0, method="asymptotic")
        np.testing.assert_allclose(result.statistic / 360**2, probability)
        assert np.all((result.pvalue < .05) == calls)
        mean = np.log1p(panel).mean(0)
        mae = np.abs(mean - reference[0]).mean()
        distances = np.abs((mean - base) - (reference - base))[:, 1:].sum(axis=1)
        assert distances[0] < distances[1]
        pds = 1 - np.count_nonzero(distances < distances[0]) / len(distances)
        # All three genes are truly significant, so truncation removes nothing.
        des = np.count_nonzero(result.pvalue < .05) / 3
        np.testing.assert_allclose([mae, des, pds], [0., float(calls), 1.], atol=1e-12)


def test_uncertain_worlds_common_action():
    scores = [[[0, .8, .2], [10, .1, .9]], [[10, .2, .8], [0, .9, .1]]]
    b, feasible = guaranteed_scores(scores, np.eye(2), 5)
    np.testing.assert_allclose(b, [[10, .1, .2], [10, .2, .1]])
    assert not feasible.any()
    b, feasible = guaranteed_scores(scores, [[.5, .5]], 5)
    assert feasible.all()
    np.testing.assert_allclose(b, [[5, .45, .55], [5, .55, .45]])


def test_separate_maxima_not_jointly_attainable():
    scores = [[[.1, .9, .2]], [[.2, .2, .9]], [[.3, 1, 1]]]
    b, feasible = guaranteed_scores(scores, [[1.]], .25)
    assert feasible.tolist() == [True, True, False]
    assert not np.any((b[feasible, 1:] >= .9).all(axis=1))


@pytest.mark.parametrize("scores,weights,cap", [
    ([[[True, .2, .3]]], [[1.]], 1), ([[[.1, .2, .3j]]], [[1.]], 1),
    ([[[.1, .2, .3]]], [[1.]], True), ([[[.1, .2, .3]]], [[1.]], "1"),
    ([[[-.1, .2, .3]]], [[1.]], 1), ([[[.1, 1.2, .3]]], [[1.]], 1),
    ([[[.1, .2, .3]]], [[.5]], 1), ([[[.1, .2, .3]]], [[1.]], -1),
    ([[[.1, .2, .3]]], [[1.]], float("inf")), ([[[.1, .2]]], [[1.]], 1),
    ([[[.1, .2, .3]]], [], 1), ([[[.1, .2, .3]]], [[1., 0]], 1),
])
def test_invalid_scores(scores, weights, cap):
    with pytest.raises(ValueError):
        guaranteed_scores(scores, weights, cap)


def test_task_projection_coverage():
    docs = Path(__file__).resolve().parents[1] / "docs"
    with (docs / "audit/challenge-matrix.tsv").open(encoding="utf-8") as table:
        tasks = [row["task"] for row in csv.DictReader(table, delimiter="\t")]
    spec = (docs / "math/aivc-spec.md").read_text(encoding="utf-8")
    section = spec.split("## 2　", 1)[1].split("## 3　", 1)[0]
    rows = [line.strip("|").split("|") for line in section.splitlines()
            if line.startswith("| ") and not line.startswith("| ID ")]
    assert sorted(row[0].strip() for row in rows) == sorted(tasks)
    assert all(len(row) == 3 and all(col.strip() for col in row) for row in rows)


def test_paired_guard_compares_inside_each_world():
    scores = [[[1, .4, .7], [4, .7, .4]], [[0, .5, .5], [5, .5, .5]]]
    ref = [0, 5]
    # 4 < 5, but the candidate loses to the reference in the first scenario.
    bounds, feasible = guaranteed_scores(scores, np.eye(2), reference_mae=ref)
    assert bounds[:, 0].tolist() == [4, 5]
    assert feasible.tolist() == [False, True]
    assert guaranteed_scores(scores, [[.5, .5]], reference_mae=ref)[1].all()
    assert not guaranteed_scores(scores, np.eye(2), 4, reference_mae=ref)[1].any()
    for bad in [None, [-1, 5], [5], [1, np.nan]]:
        with pytest.raises(ValueError):
            guaranteed_scores(scores, np.eye(2), reference_mae=bad)


@pytest.mark.parametrize("genes,depth,nullity", [
    (1, 4, 2), (2, 1, 3), (4, 1, 5), (2, 2, 2),
    (3, 2, 1), (4, 2, 1), (2, 3, 1), (3, 4, 1),
])
def test_full_support_parameter_nullity(genes, depth, nullity):
    x = np.array(list(compositions(depth, genes)))
    t = np.column_stack([x, x > 0])
    assert 2 * genes - np.linalg.matrix_rank(t - t[0]) == nullity


def test_tilted_product_conditioning_and_acceptance():
    # Exact finite sum over accepted outcomes only, without simulation.
    depth = 5
    eta, delta = np.array([.1, -.3, 0.]), np.array([-.9, .2, .5])
    x = np.array(list(compositions(depth, len(eta))))
    log_z, p = margins(depth, eta, delta)
    for radius in (.2, 1., 2.):
        lam = radius * np.exp(eta)
        denom = 1 + np.exp(delta) * np.expm1(lam)
        joint = np.exp((x * np.log(lam) + (x > 0) * delta
                        - gammaln(1 + x) - np.log(denom)).sum(axis=1))
        acceptance = joint.sum()
        assert acceptance == pytest.approx(np.exp(log_z) * radius**depth / denom.prod())
        for i in range(len(eta)):
            conditional = np.bincount(x[:, i], weights=joint / acceptance)
            np.testing.assert_allclose(conditional, p[i])
