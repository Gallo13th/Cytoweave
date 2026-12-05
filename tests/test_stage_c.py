"""Acceptance tests for the first stage-C DDE and qualitative-analysis slice."""

import unittest

import numpy as np

import cytoweave as cw


class DelayedRateTests(unittest.TestCase):
    def test_constant_history_delay_decay_matches_two_analytic_steps(self):
        problem = cw.delayed_decay_problem()
        compiled = cw.compile(problem, "DDE", {"rtol": 1e-10, "atol": 1e-12})
        result = cw.simulate(compiled, rng=20261203)
        self.assertIsInstance(result, cw.SimulationResult)
        time = result.time
        expected = np.empty_like(time)
        first = time <= 0.5
        expected[first] = 4.0 - 0.25 * 4.0 * time[first]
        shifted = time[~first] - 0.5
        expected[~first] = 4.0 * (1.0 - 0.25 * 0.5) - 0.25 * 4.0 * (
            shifted - 0.5 * 0.25 * shifted**2
        )
        np.testing.assert_allclose(result.states[:, 0], expected, rtol=0.0, atol=2e-10)
        self.assertLess(float(np.max(np.abs(result.states[:, 0] - expected))), 2e-10)
        self.assertEqual(result.state_axis, ("X",))
        self.assertEqual(result.compiled_digest, compiled.digest)
        self.assertFalse(result.states.flags.writeable)

    def test_dde_capability_is_explicit_and_distinct(self):
        capability = cw.dde_capability()
        self.assertIs(capability.supports_history, cw.Capability.NATIVE)
        self.assertIs(capability.supports_events, cw.Capability.UNSUPPORTED)
        self.assertIs(capability.supports_sensitivity, cw.Capability.UNSUPPORTED)

    def test_history_must_cover_maximal_delay_and_reach_t0(self):
        problem = cw.delayed_decay_problem()
        for phi in (
            {"start": -0.25, "end": 0.0, "values": {"X": 4.0}},
            {"start": -0.5, "end": -0.1, "values": {"X": 4.0}},
        ):
            with self.subTest(phi=phi):
                candidate = problem.updated(initial=cw.HistoryInitial(phi=phi, event_memory0={}))
                report = cw.validate_compilation(candidate, "DDE")
                self.assertFalse(report.ok)
                self.assertIn("E-TIME-002", {item.code for item in report.errors})
                with self.assertRaises(cw.ContractError):
                    cw.compile(candidate, "DDE")

    def test_nonempty_event_memory_and_nonconstant_history_are_rejected(self):
        problem = cw.delayed_decay_problem()
        initial = problem.initial
        candidates = (
            cw.HistoryInitial(phi=initial.phi, event_memory0={"pending": (1.0,)}),
            cw.HistoryInitial(
                phi={**initial.phi, "kind": "sampled"}, event_memory0={},
            ),
        )
        for history in candidates:
            with self.subTest(history=history):
                report = cw.validate_compilation(problem.updated(initial=history), "DDE")
                self.assertFalse(report.ok)
                self.assertIn("E-CAP-001", {item.code for item in report.errors})

    def test_scheduled_events_ensemble_and_sensitivities_are_rejected(self):
        problem = cw.delayed_decay_problem()
        directive = cw.InterventionDirective(
            stage="event", spec_ref="stage-c-test", resolved_targets=("X",),
            operator="set", value=2.0, unit="molecule", time=0.5, order=0,
        )
        event = cw.ScheduledEvent(directive)
        self.assertFalse(cw.validate_compilation(
            problem.updated(scheduled_events=(event,)), "DDE",
        ).ok)
        compiled = cw.compile(problem, "DDE")
        with self.assertRaises(cw.ContractError):
            cw.simulate(compiled, ensemble_size=1)
        with self.assertRaises(cw.ContractError):
            cw.simulate(compiled, sensitivities=True)

    def test_delayed_channels_do_not_enter_ode_ssa_or_cle(self):
        problem = cw.delayed_decay_problem()
        for backend in ("ODE", "SSA", "CLE"):
            with self.subTest(backend=backend):
                report = cw.validate_compilation(problem, backend)
                self.assertFalse(report.ok)
                self.assertIn("E-CAP-001", {item.code for item in report.errors})


class QualitativeAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.problem = cw.positive_feedback_problem()
        self.compiled = cw.compile(self.problem, "ODE")
        self.roots = cw.equilibria(
            self.compiled, None,
            ({"X": 0.1}, {"X": 1.0}, {"X": 3.0}, {"X": 12.0}),
        )

    def test_multiple_guesses_find_three_deduplicated_roots(self):
        self.assertEqual(len(self.roots), 3)
        values = np.array([item.values[0] for item in self.roots])
        np.testing.assert_allclose(
            values, [0.7815205466, 1.7024335826, 7.5160458708],
            rtol=0.0, atol=1e-8,
        )
        self.assertTrue(np.all(np.diff(values) > 0))
        self.assertEqual(len(self.roots.attempts), 4)
        self.assertTrue(all(item.residual_norm <= self.roots.residual_atol for item in self.roots))
        self.assertEqual(self.roots.compiled_digest, self.compiled.digest)
        self.assertIn("uniqueness", self.roots.disabled_claims[0])

    def test_analytic_jacobian_and_stability_alternate(self):
        reports = [cw.stability(self.compiled, item) for item in self.roots]
        self.assertEqual(
            [item.classification for item in reports],
            ["stable", "unstable", "stable"],
        )
        expected = [-0.30090631, 0.23380932, -0.51185038]
        np.testing.assert_allclose(
            [item.max_real_part for item in reports], expected, rtol=2e-6, atol=2e-8,
        )
        for equilibrium, report in zip(self.roots, reports):
            matrix = cw.jacobian_at(self.compiled, equilibrium)
            np.testing.assert_array_equal(matrix, report.jacobian)
            self.assertEqual(report.compiled_digest, self.compiled.digest)
            self.assertFalse(report.jacobian.flags.writeable)

    def test_zero_jacobian_is_undetermined_not_stable(self):
        problem = cw.birth_death_problem(k_birth=0.0, k_death=0.0, x0=2)
        compiled = cw.compile(problem, "ODE")
        roots = cw.equilibria(compiled, None, ({"X": 2.0},))
        self.assertEqual(len(roots), 1)
        report = cw.stability(compiled, roots.equilibria[0])
        self.assertEqual(report.classification, "undetermined")
        self.assertFalse(report.hyperbolic)
        np.testing.assert_array_equal(report.jacobian, [[0.0]])

    def test_parameter_override_and_cross_recipe_equilibrium_are_rejected(self):
        point = self.roots.equilibria[0]
        with self.assertRaises(cw.ContractError):
            cw.stability(
                self.compiled, point, {"alpha": 11.0, "rho": 20.0, "k": 1.0},
            )
        other = cw.compile(self.problem.updated(parameter_bindings={"alpha": 11.0, "rho": 20.0, "k": 1.0}), "ODE")
        with self.assertRaises(cw.ContractError):
            cw.jacobian_at(other, point)

    def test_delayed_or_stochastic_stability_is_not_mislabeled(self):
        delayed = cw.compile(cw.delayed_decay_problem(), "DDE")
        with self.assertRaises(cw.ContractError):
            cw.equilibria(delayed, None, ({"X": 4.0},))
        stochastic = cw.compile(cw.birth_death_problem(), "SSA")
        with self.assertRaises(cw.ContractError):
            cw.equilibria(stochastic, None, ({"X": 1.0},))


if __name__ == "__main__":
    unittest.main()
