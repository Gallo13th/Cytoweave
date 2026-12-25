"""Synthetic witnesses for the identification and common-decision derivations."""

from fractions import Fraction as F
from itertools import product
from math import comb

import numpy as np
import pytest

from scipy.special import gammaln

from cytoweave.estimability import certify
from cytoweave.identification import bounds
from cytoweave.panel_law import contrasts, guaranteed_scores, joint_margin, margins


@pytest.mark.parametrize("genes, depth", list(product(range(2, 5), range(1, 5))))
def test_contrasts_span_all_counts(genes, depth):
    z = (1, F(-1, 3))
    rows = contrasts(genes, depth, z)
    assert len(rows) <= 2 * genes - 1
    ref = [depth] + [0] * (genes - 1) + [1] + [0] * (genes - 1)
    for y in product(range(depth + 1), repeat=genes):
        if sum(y) != depth:
            continue
        t = list(y) + [int(v > 0) for v in y]
        target = tuple((a - b) * x for a, b in zip(t, ref) for x in z)
        proof = certify(rows, target)
        assert proof.weights is not None
        assert tuple(sum(w * v for w, v in zip(proof.weights, col))
                     for col in zip(*rows)) == target


def test_depth_limits_transfer_even_at_an_interpolated_feature():
    query = contrasts(2, 3, (1, F(1, 2)))
    for left, right in [(1, 1), (1, 3), (3, 1), (3, 3)]:
        design = contrasts(2, left, (1, 0)) + contrasts(2, right, (1, 1))
        def rank(rows):
            return np.linalg.matrix_rank(np.asarray(rows, dtype=float))

        assert rank(design + query) - rank(design) == (2 if min(left, right) == 1 else 0)
        failed = False
        for row in query:
            proof = certify(design, row)
            if proof.witness is not None:
                failed = True
                assert all(sum(a * b for a, b in zip(d, proof.witness)) == 0 for d in design)
                assert sum(a * b for a, b in zip(row, proof.witness)) == 1
        assert failed == (min(left, right) == 1)


def test_contrast_domain():
    assert contrasts(1, 2, (1,)) == ()
    for g, depth, z in [(0, 1, (1,)), (True, 1, (1,)), (2, 1.5, (1,)), (2, 3, ())]:
        with pytest.raises(ValueError):
            contrasts(g, depth, z)
    for z in [(1.,), (True,)]:
        with pytest.raises(TypeError):
            contrasts(2, 2, z)


def test_distinct_unlabeled_mixtures_at_any_single_depth():
    # Vary only the odds of detecting gene 0. Given detection, its count
    # distribution is fixed. In two genes its marginal determines the full law.
    for depth in (2, 3, 12):
        def component(q):
            tilt = np.log(q / (1 - q)) - np.log(2**depth - 1)
            return margins(depth, [0, 0], [tilt, 0])[1][0]

        a = (component(.2) + component(.8)) / 2
        b = (component(.4) + component(.6)) / 2
        np.testing.assert_allclose(a, b)
        assert a[0] == pytest.approx(.5)


def test_known_state_weights_bounded_by_visible_moments():
    # At depth 1 the three possible component probabilities average to 1/2.
    # The depth-2 probability of the mixed outcome is 2p(1-p).
    p = np.array([.2, .5, .8])
    cost = 2 * p * (1 - p)
    interval = bounds([p], [.5], cost)
    assert interval.lower.value == pytest.approx(.32)
    assert interval.upper.value == pytest.approx(.5)
    tightened = bounds([p, p**2], [.5, .34], cost)
    assert tightened.upper.value == pytest.approx(.32)
    assert tightened.lower.value == pytest.approx(.32)


def test_unobserved_label_switch_at_two_contexts():
    def law(depth, x, swap):
        logit = np.log(4) * (1 - 2 * x if swap else 1)
        return sum(margins(depth, [a, 0], [0, 0])[1][0] / 2 for a in [logit, -logit])

    for x in (0, 1):
        np.testing.assert_allclose(law(5, x, False), law(5, x, True))
    assert law(2, .5, False)[1] == pytest.approx(.32)
    assert law(2, .5, True)[1] == pytest.approx(.5)


def test_mixture_of_panels_differs_from_product_of_marginals():
    p = [F(1, 5), F(4, 5)]
    per_cell = sum(p) / 2
    assert per_cell**2 == F(1, 4)
    assert sum(x**2 for x in p) / 2 == F(17, 50)


def test_binomial_mixture_factorial_moments():
    p = [F(1, 5), F(4, 5)]
    depth = 3
    mass = [sum(comb(depth, k) * t**k * (1 - t)**(depth - k) / 2 for t in p)
            for k in range(depth + 1)]
    moments = [sum(mass[k] * comb(k, r) for k in range(depth + 1)) / comb(depth, r)
               for r in range(depth + 1)]
    assert moments == [1, F(1, 2), F(17, 50), F(13, 50)]
    # p solves t^2 - t + 4/25 = 0. Verify the Hankel system and uniqueness.
    assert moments[2] - moments[1]**2 > 0
    for i in range(2):
        assert moments[i + 2] - moments[i + 1] + F(4, 25) * moments[i] == 0


def test_one_policy_over_all_worlds_with_a_dual_certificate():
    # Abstract payoff matrix, not a claim that these are official submissions.
    s = np.array([[[.2, 1, 1], [.2, 0, .5]], [[.2, 0, .5], [.2, 1, 1]]])
    w = np.eye(2)
    base = [.4, .4]
    raw, ok = guaranteed_scores(s, w, reference_mae=base)
    assert ok.all() and (raw[:, 1] == 0).all()
    positive = joint_margin(s, w, base, [.4, .6])
    assert positive.lower == pytest.approx(.1)
    np.testing.assert_allclose(positive.policy, [.5, .5])
    negative = joint_margin(s, w, base, [.6, .6])
    assert negative.upper == pytest.approx(-.1)
    np.testing.assert_allclose(negative.separating_weights, [[0, 0], [.5, .5], [0, 0]])


def test_paired_mae_cuts_off_an_otherwise_attainable_target():
    s = [[[.1, .2, .5]], [[.5, 1, .9]], [[.3, .4, .6]]]
    # Mixing the first two actions equally is the best DES at MAE <= .3.
    edge = joint_margin(s, [[1]], [.3], [.6, .7])
    assert abs(edge.lower) < 1e-10 and abs(edge.upper) < 1e-10
    assert joint_margin(s, [[1]], [.3], [.7, .7]).upper < -.01
    assert joint_margin(s, [[1]], [.5], [.7, .7]).lower > .01


@pytest.mark.parametrize("w,ref,target", [
    ([[.8]], [.1], [.3, .4]), ([[1]], [-1], [.3, .4]), ([[1]], [.1, .2], [.3, .4]),
    ([[1]], [.1], [1.1, .4]), ([[1]], [.1], [True, .4]), ([[1]], [.1], [.4]),
])
def test_invalid_margins(w, ref, target):
    with pytest.raises(ValueError):
        joint_margin([[[.2, .3, .4]]], w, ref, target)


def test_modular_acceptance_at_high_depth():
    # Analytic Poisson case. This checks the formula, not certified rounding.
    depth, width = 20_000, 1024
    phase = 2j * np.pi * np.arange(width) / width
    residue = np.exp(depth * (np.expm1(phase) - phase)).mean()
    exact = np.exp(depth * np.log(depth) - depth - gammaln(depth + 1))
    t = np.log1p(np.array([-width, width]) / depth)
    tails = np.exp(depth * np.expm1(t) - t * (depth + np.array([-width, width]))).sum()
    assert abs(residue.imag) < 1e-12
    assert tails < 2e-11
    assert residue.real - tails - 1e-12 <= exact <= residue.real + 1e-12


@pytest.mark.parametrize("width", [4, 8, 16])
def test_modular_bound_for_nonzero_detection_tilt(width):
    depth = 6
    eta, delta = np.array([.4, -.2, .7]), np.array([-.1, .7, -.4])
    radius = 1.2
    log_z, _ = margins(depth, eta, delta)

    def product_w(r):
        return np.prod(1 + np.exp(delta) * np.expm1(r * np.exp(eta)), axis=-1)

    exact = np.exp(log_z) * radius**depth / product_w(radius)
    phase = 2j * np.pi * np.arange(width) / width
    pgf = product_w(radius * np.exp(phase[:, None])) / product_w(radius)
    residue = (np.exp(-depth * phase) * pgf).mean()
    tails = 0.
    for t, k in [(-.7, depth - width), (.7, depth + width)]:
        if k >= 0:
            tails += np.exp(-t * k) * product_w(radius * np.exp(t)) / product_w(radius)
    assert abs(residue.imag) < 1e-12
    assert residue.real - tails - 1e-12 <= exact <= residue.real + 1e-12
    if width == 16:
        assert tails < .001


def test_log_weight_tv_envelope_attained_and_panel_bound():
    p, q = np.array([.2, .8]), np.array([.8, .2])
    diameter = np.ptp(np.log(p) - np.log(q))
    tv = np.abs(p - q).sum() / 2
    assert tv == pytest.approx(np.tanh(diameter / 4))
    pair_tv = np.abs(np.outer(p, p) - np.outer(q, q)).sum() / 2
    assert pair_tv <= 1 - (1 - tv)**2


def test_separation_witness_in_exact_arithmetic():
    # Fix the infeasible DES target to 7/10 at a paired MAE budget of 3/10.
    for mae, des in [(1, 2), (5, 10), (3, 4)]:
        witness = F(2, 3) * F(3 - mae, 10) + F(1, 3) * F(des - 7, 10)
        assert witness <= -F(1, 30)


def test_unseen_operation_or_context_requires_different_assumptions():
    # 2025. With a fixed, additive annotation basis the query is in span.
    rows = [(1, 0, 0), (1, 1, 0), (1, 0, 1)]
    assert certify(rows, (1, 1, 1)).weights == (-1, 1, 1)
    # An unseen operation-specific term breaks this conclusion.
    assert certify([r + (0,) for r in rows], (1, 1, 1, 1)).witness == (0, 0, 0, 1)
    # 2026. A hypothetical target control identifies the background intercept,
    # but never the unseen interaction. Without it even the additive query fails.
    observed = [(1, a, c, a*c) for c, a in [(0, 0), (0, 1), (1, 0)]]
    assert certify(observed, (1, 1, 1, 1)).witness == (0, 0, 0, 1)
    additive = [r[:3] for r in observed]
    assert certify(additive, (1, 1, 1)).weights == (-1, 1, 1)
    assert certify(additive[:2], (1, 1, 1)).witness == (0, 0, 1)
