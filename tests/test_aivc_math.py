"""Mathematical closure of AIVC M. No external data or parameter fitting."""

from fractions import Fraction as F
from itertools import product
from math import exp, log
from pathlib import Path
from random import Random

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from cytoweave.panel_certificate import (
    METRICS_26, IntegerKernel, challenge26_interval, compatible_boxes, scaled_interval,
)
from cytoweave.panel_law import margins


class Tape:
    def __init__(self, values):
        self.values = iter(values)

    def randrange(self, stop):
        value = next(self.values)
        assert 0 <= value < stop
        return value


def test_tilt_rejection_and_failure():
    k = IntegerKernel([1, 1], [(1, 1), (2, 1)])
    assert k.draw(1, Tape([0, 1, 1]), 3) == (0, 1)
    k = IntegerKernel([1, 1], [(1, 2), (1, 1)])
    with pytest.raises(TimeoutError):
        k.draw(1, Tape([0, 1, 0, 1]), 2)
    assert k.acceptance_floor == F(1, 2)


def test_exhaustive_random_tapes_give_same_joint_law_as_coefficients():
    # Proposal uses two draws from 3. For (0, 2) both penalties use a
    # two-way coin. Unconsumed coins in a tape integrate out exactly.
    k = IntegerKernel([1, 2], [(2, 1), (1, 2)])
    frequency = [0, 0, 0]
    for tape in product(range(3), range(3), range(2), range(2)):
        try:
            x, y = k.draw(2, Tape(tape), 1)
        except TimeoutError:
            continue
        assert x + y == 2
        frequency[x] += 1
    assert frequency == [4, 8, 4]
    assert F(sum(frequency), 36) >= k.acceptance_floor == F(1, 4)
    _, p = margins(2, np.log([1, 2]), np.log([2, .5]))
    np.testing.assert_allclose(p[0], np.array(frequency) / sum(frequency))


def test_exact_panel_bound_and_replay():
    k = IntegerKernel([2, 3, 7], [(1, 1)] * 3)
    assert k.panel_error(20_000, 360_000, 1) == 0
    assert k.panel_error(10, 2, 1, eta_inf=F(1, 100), delta_l1=F(1, 5)) == F(1, 5)
    assert k.draw(100, Random(37), 1) == k.draw(100, Random(37), 1)
    k = IntegerKernel([1, 2], [(1, 2), (3, 2)])
    assert k.panel_error(20_000, 360_000, 100) == 360_000 * F(2, 3)**100
    assert k.panel_error(1, 5, 1) == 1
    with pytest.raises(ValueError):
        k.panel_error(2, 3, 1, eta_inf=-1)


@pytest.mark.parametrize("bad", [False, 0, -1, 1.0])
def test_integer_contract(bad):
    with pytest.raises(ValueError):
        IntegerKernel([bad], [(1, 1)])
    with pytest.raises(ValueError):
        IntegerKernel([1], [(1, bad)])
    k = IntegerKernel([1], [(1, 1)])
    with pytest.raises(ValueError):
        k.draw(bad, Random(1), 2)
    with pytest.raises(ValueError):
        k.draw(1, Random(1), bad)


def test_nonlinear_endpoint_and_two_crossings():
    def rhs(t, s, vmax, km):
        return -vmax * s / (km + s)

    def solve(vmax, km):
        def first(t, s, *args):
            return s[0] - 2

        def second(t, s, *args):
            return s[0] - 1

        result = solve_ivp(rhs, (0, 5), [4.0], args=(vmax, km), t_eval=[1., 2.],
                           events=[first, second], rtol=1e-10, atol=1e-12)
        assert result.success
        return result

    sols = [solve(2 + km * log(2), km) for km in [1., 3.]]
    for sol in sols:
        assert sol.y[0, 0] == pytest.approx(2., abs=1e-9)
    assert abs(sols[0].y[0, 1] - sols[1].y[0, 1]) > .01
    a, b = solve(5., 2.).t_events
    u, v = a.item(), b.item() - a.item()
    vmax = 1 / (u - v)
    assert vmax == pytest.approx(5., abs=1e-8)
    assert (vmax*u - 2) / log(2) == pytest.approx(2., abs=1e-8)


def test_global_cover_does_not_confuse_local_injectivity_with_identification():
    # F(k)=k^2, Q(k)=k. Both preimages of 1 have nonzero derivative.
    for n in (4, 16, 64):
        cells = [(F(i, n), F(i + 1, n)) for i in range(-2*n, 2*n)]
        boxes = [([(min(a*a, b*b), max(a*a, b*b))], (a, b)) for a, b in cells]
        arms = compatible_boxes(boxes, [(1, 1)])
        assert len(arms) == 4
        assert all(abs(x) >= 1 - F(1, n) for pair in arms for x in pair)
        assert all(any(a <= v <= b for a, b in arms) for v in (-1, 1))
        assert compatible_boxes(boxes, [(5, 6)]) == ()
    with pytest.raises(ValueError):
        compatible_boxes(boxes, [(1, 0)])
    with pytest.raises(ValueError):
        compatible_boxes(boxes, [(1, 1), (2, 3)])


def test_reversible_pathway_stoichiometry_and_dissipation():
    # R00703, explicit proton convention, synthetic dimensionless activities.
    s = np.array([-1, -1, 1, 1, 1])
    conserved = np.array([[1, 0, 1, 0, 0], [0, 1, 0, 1, 0]])
    np.testing.assert_array_equal(conserved @ s, [0, 0])
    for keq in [.5, 1., 2.]:
        for a in product([.5, 1., 2.], repeat=5):
            q = np.prod(np.power(a, s))
            dg = log(q / keq)
            forward, reverse = a[0] * a[1], a[2] * a[3] * a[4] / keq
            v = 3 * (forward - reverse)
            assert v * dg <= 0
            assert (v == 0) == (q == keq)
    # Unknown positive enzyme amount and catalytic scale admit a gauge.
    assert F(3, 2) * 4 == F(3, 4) * 8


def test_dynamic_error_through_count_law_to_bounded_panel_event():
    # x'=-x, x(0)=1. Approximation 1-t has residual -t on [0,h].
    h = .1
    error = exp(-h) - (1 - h)
    bound = h * np.expm1(h)
    assert 0 < error < bound
    depth = 3

    def joint(x):
        p = margins(depth, [x, 0], [0, 0])[1][0]
        return np.outer(p, p)

    a, b = joint(exp(-h)), joint(1 - h)
    whole = 1 - (1 - np.tanh(depth * bound / 4))**2
    assert np.abs(a - b).sum() / 2 <= whole
    assert abs(np.trace(a) - np.trace(b)) <= whole


def test_scaled_score_boxes_and_clipping():
    assert scaled_interval("NMAE", (3, 10), (2, 2), (1, 1)) == (-6, -1)
    assert scaled_interval("MSE", (-1, 5), (2, 2), (1, 1)) == (0, 1)
    for metric in ("PDS", "FIDELITY", "JACCARD", "REACH"):
        # Baseline is shared between numerator and denominator, repeat below it.
        assert scaled_interval(metric, (0, F(1, 4)), (F(1, 2), 1), (0, 0)) == (F(1, 2), 1)
        assert scaled_interval(metric, (1, 1), (0, 0), (F(1, 2), F(1, 2))) == (2, 2)
    with pytest.raises(ValueError, match="anchors"):
        scaled_interval("MSE", (0, 1), (0, 1), (1, 2))


def test_scale_before_aggregation_and_no_missing_contexts():
    def point(x):
        return x, x

    contexts = {}
    for k in (1, 2, 3):
        metrics = {name: (point(0), point(0), point(1)) for name in METRICS_26}
        metrics["PDS"] = (point(F(1, 3)), point(0), point(F(k, 3)))
        contexts[k] = metrics
    expected = (1 + F(1, 2) + F(1, 3)) / 18
    assert challenge26_interval(contexts) == (expected, expected)
    assert expected != F(1, 2) / 6  # pooling raw values first
    with pytest.raises(ValueError):
        challenge26_interval({1: contexts[1], 2: contexts[2]})
    del contexts[2]["PDS"]
    with pytest.raises(ValueError):
        challenge26_interval(contexts)


def test_task_cards_and_pinned_protocols():
    docs = Path(__file__).resolve().parents[1] / "docs"
    cards = (docs / "audit/challenge-coverage.md").read_text().splitlines()
    spec = (docs / "math/aivc-spec.md").read_text()
    design = (docs / "math/aivc-stage-m.md").read_text()
    for code, versions, metrics in [
        ("arc25", ("0.8.2", "0.3.0"), ("MAE", "DES", "PDS")),
        ("arc26", ("0.15.0",), METRICS_26),
    ]:
        rows = [r for r in cards if r.startswith(f"| {code} |")]
        assert len(rows) == 1
        block = spec.split(f"### 20{code[-2:]} ·", 1)[1].split("\n#", 1)[0]
        assert all(version in block and version in design and version in rows[0]
                   for version in versions)
        for name in metrics:
            direction = "↓" if name in {"MAE", "MSE", "NMAE"} else "↑"
            assert name in rows[0]
            assert f"{name} {direction}" in design and f"| {name} {direction} |" in block
