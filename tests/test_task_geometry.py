"""Counterexamples for the dated task catalogue. Synthetic observations only."""

import re
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest

from cytoweave.estimability import certify
from cytoweave.identification import bounds, coupling_bounds
from cytoweave.task_geometry import assignment_gap, lipschitz_bounds, reachability


def test_holdout():
    # Additive backgrounds and effects with disjoint and connected support.
    rows = [[1, 0, 1, 0], [0, 1, 0, 1]]
    query = [1, 0, 0, 1]
    cert = certify(rows, query)
    assert cert.witness is not None
    np.testing.assert_allclose(np.array(rows) @ np.array(cert.witness, float), 0)
    assert certify(rows + [[0, 1, 1, 0]], query).weights == (1, 1, -1)
    # A free interaction at the missing cell destroys that extrapolation.
    assert (
        certify([row + [0] for row in rows + [[0, 1, 1, 0]]], query + [1]).witness
        is not None
    )


def test_discrimination():
    truth = np.array([0.0, 1.0])
    pred = np.array([-100.0, 101.0])
    distances = np.abs(pred[:, None] - truth)
    assert (distances.argmin(1) == [0, 1]).all()
    assert np.mean((truth - pred) ** 2) == 10000
    assert np.allclose(np.abs(0.5 - truth), 0.5)


def test_mask():
    effects = np.array([[10.0, 0, 1], [0.0, 10, 1]])
    # Removing both target coordinates collapses the two effects.
    assert np.linalg.norm(effects[0] - effects[1]) > 0
    assert np.array_equal(effects[0, 2:], effects[1, 2:])
    truth, predicted = 1 + 1e-6, 1 - 1e-6
    assert truth > 1 > predicted and (truth - predicted) ** 2 < 1e-10


def test_dose():
    assert lipschitz_bounds([[0], [2]], [0, 2], 1, [1]) == (1, 1)
    assert lipschitz_bounds([[0], [2]], [0, 2], 1, [3]) == (1, 3)
    with pytest.raises(ValueError, match="conflicting"):
        lipschitz_bounds([[0], [0]], [0, 1], 10, [2])
    for L in [-1, np.nan]:
        with pytest.raises(ValueError):
            lipschitz_bounds([[0]], [1], L, [1])
    x = np.arange(4)
    np.testing.assert_allclose(2 * x / (1 + 2 * x), x / (0.5 + x))


def test_combination():
    # All but (1,1) observed. The Lipschitz class permits both interaction signs.
    lo, hi = lipschitz_bounds([[0, 0], [0, 1], [1, 0]], [0, 1, 1], 2, [1, 1])
    assert lo < 2 < hi
    for v in [lo, hi]:
        assert lipschitz_bounds(
            [[0, 0], [0, 1], [1, 0], [1, 1]], [0, 1, 1, v], 2, [1, 1]
        ) == (v, v)


def test_feedback():
    # State x(0)=0, y=q x, dx/dt=u-(k+h)x, u=1.
    t = np.array([0.0, 1.0, 4.0])
    curve = lambda k, h: (1 - np.exp(-(k + h) * t)) / (k + h)
    np.testing.assert_allclose(curve(1, 2), curve(2, 1))
    assert not np.allclose(curve(1, 0), curve(2, 0))
    assert certify([[1, 1]], [1, 0]).witness is not None


def test_clone():
    a, size = np.array([1.0, 0.0]), np.array([100, 1])
    assert a.mean() < 0.9 < np.average(a, weights=size)
    # Latent proportion times detection, plus the unobserved mass.
    np.testing.assert_allclose(
        np.array([0.5, 0.5]) * [0.5, 0.5], np.array([0.25, 0.75]) * [1, 1 / 3]
    )


def test_distribution():
    x, y = np.array([0.0, 2.0]), np.ones(2)
    dist = lambda a, b: np.abs(a[:, None] - b).mean()
    assert x.mean() == y.mean()
    assert 2 * dist(x, y) - dist(x, x) - dist(y, y) == 1


def test_modality():
    r = coupling_bounds([1, 1], [1, 1], [[0, 1], [1, 0]])
    assert (r.lower.value, r.upper.value) == (0, 1)
    assert r.lower.witness[0, 0] != r.upper.witness[0, 0]


def test_matching():
    tie = assignment_gap(np.zeros((2, 2)))
    assert tie.gap == 0 and tie.permutation != tie.alternative
    assert assignment_gap([[0, 10], [10, 0]]).gap == 20
    assert assignment_gap([[3]]).alternative is None
    rng = np.random.default_rng(42)
    for n in range(2, 7):
        c = rng.normal(size=(n, n))
        costs = sorted(c[np.arange(n), p].sum() for p in permutations(range(n)))
        r = assignment_gap(c)
        assert (r.cost, r.gap) == pytest.approx((costs[0], costs[1] - costs[0]))
    with pytest.raises(ValueError):
        assignment_gap([[0, 1]])


def test_reject():
    # Observed positives and negatives. Missing labels permit opposite decisions.
    r = bounds([[1, 0, 0, 0], [0, 1, 0, 0]], [0.3, 0.2], [1, 0, 1, 0])
    assert (r.lower.value, r.upper.value) == pytest.approx((0.3, 0.8))
    assert 1 - r.upper.value < 0.4 < 1 - r.lower.value


def test_spatial_mix():
    r = bounds([[0, 1, 2]], [1], [0, 1, 0])
    assert (r.lower.value, r.upper.value) == pytest.approx((0, 1))
    np.testing.assert_allclose(np.array([2, 1]) * [1, 2], np.array([1, 2]) * [2, 1])


def test_neighborhood():
    t = np.array([1, -1, 1, -1])
    neighbor = (np.roll(t, 1) + np.roll(t, -1)) / 2
    x = np.column_stack((t, neighbor))
    assert np.linalg.matrix_rank(x) == 1
    np.testing.assert_allclose(x @ [2, 0], x @ [0, -2])


def test_svg():
    k = np.array([[1.0, 0.5], [0.5, 1.0]])
    noise = 0.5 * np.eye(2)
    assert np.linalg.eigvalsh(k).min() > 0
    # Swapping biological and technical covariance preserves the full Gaussian law.
    obs = k + noise
    alt = np.eye(2)
    technical = obs - alt
    assert np.linalg.eigvalsh(technical).min() >= 0
    assert np.linalg.eigvalsh(alt).min() > 0
    np.testing.assert_allclose(alt + technical, obs)
    assert alt[0, 1] != k[0, 1]
    assert k[0, 1] != noise[0, 1]
    assert certify([[1, 1]], [1, 0]).witness is not None


def test_boundary():
    lap = np.array([[-1, 1], [1, -1]])
    state = np.array([0, 1])
    q = np.array([-1, 1])
    assert np.all(lap @ state + q == 0) and np.all(3 * lap @ state + 3 * q == 0)
    assert not np.array_equal(lap @ [1, 1] + q, 3 * lap @ [1, 1] + 3 * q)


def test_spatial_sim():
    x = np.array([[1, 1], [-1, -1], [1, 1], [-1, -1]])
    y = np.array([[1, 1], [-1, 1], [1, -1], [-1, -1]])
    np.testing.assert_array_equal(np.sort(x, axis=0), np.sort(y, axis=0))
    assert np.cov(x.T, bias=True)[0, 1] == 1 and np.cov(y.T, bias=True)[0, 1] == 0


def test_direction():
    a = np.array([[1.0, 0.0], [0.5, 1.0]])
    cov = a @ np.diag([1, 0.75]) @ a.T
    np.testing.assert_allclose(cov, cov[::-1, ::-1])
    # With the first coordinate fixed to one, the second means differ.
    assert (a @ np.array([1.0, 0.0]))[1] == 0.5
    assert a[0, 1] == 0


def test_control():
    r = reachability([[1]], [[1]], [[1]], [2], [5], 2)
    np.testing.assert_allclose(r.controls, [[1.5], [1.5]])
    assert r.rank == 1 and r.witness is None
    # Temporal ordering matters.
    s = reachability([[2]], [[1]], [[1]], [1], [9], 2)
    np.testing.assert_allclose(s.controls, [[2], [1]])
    u = reachability(np.eye(2), [[1], [0]], np.eye(2), [0, 0], [0, 1], 1)
    assert u.controls is None and u.distance == pytest.approx(1)
    np.testing.assert_allclose(u.witness, [0, 1])
    with pytest.raises(ValueError):
        reachability([[1]], [[1]], [[1]], [0], [1], 0)


def test_segmentation():
    # Same pixel total represented as one cell or two unresolved cells.
    p = np.array([[1, 1], [1, 1]])
    np.testing.assert_array_equal(p @ [2, 0], p @ [1, 1])
    assert np.count_nonzero([2, 0]) != np.count_nonzero([1, 1])


def test_morphology():
    effects = np.array([0.9, 0.1])
    assert effects @ [0.9, 0.1] > 0.5 > effects @ [0.1, 0.9]
    # Condition and plate alias.
    assert certify([[1, 0, 0], [1, 1, 1]], [0, 1, 0]).witness is not None


def test_batch():
    assert certify([[1, 0, 0], [1, 1, 1]], [0, 1, 0]).witness is not None
    assert certify([[1, 0, 0], [1, 1, 1], [1, 0, 1]], [0, 1, 0]).weights is not None


def test_cytometry():
    x = np.array([0.0, 1.0, 2.0])
    measured = 2 * x + 1
    # The zero anchor fits both models, the second anchor fixes the gain.
    alt = measured - 1
    assert alt[0] == x[0] and alt[1] != x[1]
    gain = (measured[1] - measured[0]) / (x[1] - x[0])
    np.testing.assert_allclose((measured - measured[0]) / gain, x)


def test_denoise():
    rates = np.array([0.25, 0.5]) * np.array([8.0, 4.0])
    np.testing.assert_allclose(rates, 2)
    p = 0.4
    # For a fixed observed total 1, the two split counts cannot both be 1.
    split = np.array([[1, 0], [0, 1]])
    weights = np.array([p, 1 - p])
    cov = np.cov(split.T, aweights=weights, ddof=0)[0, 1]
    assert cov == pytest.approx(-p * (1 - p))
    # Total covariance for X|rate Poisson, first fixed then random rate.
    for rate, expected in [(rates, 0.0), (np.array([1.0, 3.0]), 0.24)]:
        mean = rate.mean()
        var = mean + rate.var()
        assert cov * mean + p * (1 - p) * var == pytest.approx(expected)


def test_embedding():
    # Four equidistant points require at least three dimensions.
    d2 = np.ones((4, 4)) - np.eye(4)
    j = np.eye(4) - np.ones((4, 4)) / 4
    assert np.linalg.matrix_rank(-0.5 * j @ d2 @ j) == 3


def test_representation():
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    z = x[:, 0]
    np.testing.assert_allclose([x[z == k, 1].mean() for k in [0, 1]], [0.5, 0.5])
    assert np.mean((x[:, 1] - 0.5) ** 2) == 0.25 and np.mean((x[:, 0] - z) ** 2) == 0


def _worst_regrets(A, b, costs):
    return np.array(
        [max(bounds(A, b, ci - cj).upper.value for cj in costs) for ci in costs]
    )


def test_regret():
    A = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    b = np.array([0.3, 0.2])
    costs = np.array([[0, 1, 0, 1], [1, 0, 1, 0], [0.4] * 4])
    worst = _worst_regrets(A, b, costs)
    np.testing.assert_allclose(worst, [0.4, 0.6, 0.2])
    refined = _worst_regrets(np.vstack([A, [1, 0, 1, 0]]), np.append(b, 0.7), costs)
    np.testing.assert_allclose(refined, [0, 0.4, 0.1], atol=1e-12)
    assert np.all(refined <= worst + 1e-12)
    assert refined.min() == pytest.approx(0.0)


def test_challenge_coverage():
    expected = """arc25 arc26 transfer benchmark dose combination feedback fate
        distribution spatial grn inverse morphology batch_integration
        cell_cell_communication cyto_batch_integration denoising dimensionality_reduction
        foundation_models ist_preprocessing label_projection match_modalities
        perturbation_prediction predict_modality spatial_decomposition spatial_simulators
        spatially_variable_genes""".split()
    path = Path(__file__).resolve().parents[1] / "docs/audit/challenge-coverage.md"
    ids = []
    covered = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("| ") or "https://" not in line:
            continue
        cols = [c.strip() for c in line.strip("|").split("|")]
        assert len(cols) == 8 and all(cols), line
        assert re.search(r"\]\(https://[^)]+\)", cols[1])
        ids.append(cols[0])
        chapters = re.findall(r"\]\((\.\./math/\d+-[a-z0-9_-]+\.md)\)", cols[-1])
        assert chapters and all((path.parent / c).is_file() for c in chapters)
        names = re.findall(r"\btest_[a-z0-9_]+\b", cols[-1])
        assert names and all(callable(globals().get(n)) for n in names)
        covered.update(names)
    assert sorted(ids) == sorted(expected)
    tests = {k for k, v in globals().items() if k.startswith("test_") and callable(v)}
    assert covered == tests - {"test_challenge_coverage"}
