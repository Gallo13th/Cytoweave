"""Offline checks of the pathway reference, including deliberate contract failures."""

import numpy as np
import pytest

from cytoweave import pathway_reference as ref


@pytest.fixture(scope="module")
def problem():
    return ref.h.run_stage_h_demo().problem


def test_reversed_edge_still_conserves_total(problem):
    channels = list(problem.model.channels)
    c = channels[1]
    channels[1] = c.updated(reactants=c.products, products=c.reactants)
    altered = problem.updated(model=problem.model.updated(channels=tuple(channels)))
    np.testing.assert_array_equal(ref.state_change_matrix(altered.model)[:, :3].sum(0), [0]*3)
    with pytest.raises(ValueError, match="wiring"):
        ref.validate_ports(altered)


@pytest.mark.parametrize("change", [dict(unit="M"), dict(entity_id="G6P")])
def test_pool_identity_and_unit(problem, change):
    first, *rest = problem.model.variables
    bad = problem.model.updated(variables=(first.updated(**change), *rest))
    with pytest.raises(ValueError, match="pool"):
        ref.validate_ports(problem.updated(model=bad))


def test_sink_contract(problem):
    boundary = dict(problem.boundary)
    boundary["sink"] = dict(boundary["sink"], unit="mM/s")
    with pytest.raises(ValueError, match="sink"):
        ref.validate_ports(problem.updated(boundary=boundary))


def test_omitted_sink_breaks_balance(problem):
    _, result = ref._simulate(problem)
    residual = ref.open_residual(result.time, result.states, .005, 0.)
    assert np.max(np.abs(residual)) > 1e-8


@pytest.mark.parametrize("a,c,g,x", [(1.6, .4, .8, .8), (.85, .1, .5, .8/1.5),
                                      (.85, .1, 10., 0.), (2., .4, .5, 1.)])
def test_analytic_branches(a, c, g, x):
    assert ref.analytic_erk(a, c, g) == pytest.approx(x)
    assert x == pytest.approx(np.clip(a-g*np.clip(x+c, 0, 1), 0, 1))
    solved = ref.fit._solve_fixed_point(np.array([a]), np.zeros(1), np.array([c]), feedback_gain=g)
    np.testing.assert_allclose(solved, [x], atol=1e-10, rtol=0)


def test_unclosed_feedback_is_rejected():
    assert ref.rejection(lambda: ref.fit._solve_fixed_point(
        np.array([.8]), np.zeros(1), np.array([.1]), feedback_gain=.5,
        iterations=1)) == "E-APPROX-001"


def test_offline_reference():
    result = ref.run()
    assert result["status"] == "PASS"
    assert result["erk"]["holdout_per_arm"] == 192
    assert len(result["erk"]["probes"]) == 42
    a, b, c = result["h"]["open_errors"]
    assert a > b > c
    assert result["h"]["closed_problem"] != result["h"]["open_problem"]


def test_no_fallback_on_solver_failure(monkeypatch):
    def refuse(*args, **kwargs):
        raise RuntimeError("solver unavailable")
    monkeypatch.setattr(ref.erk, "erk_dose_response_delta", refuse)
    with pytest.raises(RuntimeError, match="solver unavailable"):
        ref.probes()
