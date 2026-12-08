"""Stage-C DAE, continuation and oscillating-example acceptance tests."""

import unittest

import numpy as np

import cytoweave as cw


class DAEBackendTests(unittest.TestCase):
    def setUp(self):
        self.problem = cw.linear_dae_problem()
        self.compiled = cw.compile(self.problem, "DAE", {"rtol": 1e-10, "atol": 1e-12})
        self.result = cw.simulate(self.compiled, rng=20261203)

    def test_linear_dae_matches_closed_form_and_preserves_axes(self):
        self.assertIsInstance(self.result, cw.DAEResult)
        steady = (2.0 - 0.5) / 0.5
        expected = steady + (0.0 - steady) * np.exp(-0.5 * self.result.time)
        np.testing.assert_allclose(self.result.states[:, 0], expected, rtol=0.0, atol=5e-10)
        np.testing.assert_allclose(
            self.result.algebraic_states[:, 0], 0.5 * expected + 0.5,
            rtol=0.0, atol=5e-10,
        )
        self.assertEqual(self.result.algebraic_axis, ("Z",))
        self.assertEqual(self.result.algebraic_axes, ("time", "algebraic_state"))
        self.assertLess(float(np.max(np.abs(self.result.algebraic_residuals))), 1e-8)
        self.assertFalse(self.result.algebraic_states.flags.writeable)
        report = cw.evaluate_constraints(self.compiled, self.result)
        self.assertTrue(report.valid)
        self.assertIs(report.status, cw.TestStatus.PASS)

    def test_capability_and_unsupported_run_modes_are_explicit(self):
        capability = cw.backend_capability("DAE")
        self.assertIs(capability.supports_algebraic_init, cw.Capability.NATIVE)
        self.assertIs(capability.supports_events, cw.Capability.UNSUPPORTED)
        self.assertIs(capability.supports_sensitivity, cw.Capability.UNSUPPORTED)
        with self.assertRaises(cw.ContractError):
            cw.simulate(self.compiled, ensemble_size=2)
        with self.assertRaises(cw.ContractError):
            cw.simulate(self.compiled, sensitivities=True)

    def test_inconsistent_algebraic_initial_value_is_not_projected(self):
        candidate = self.problem.updated(
            initial=cw.DAEInitial(x0={"X": 0.0}, z0={"Z": 9.0}),
        )
        report = cw.validate_compilation(candidate, "DAE")
        self.assertFalse(report.ok)
        self.assertIn("E-STATE-001", {item.code for item in report.errors})
        self.assertIn("/initial/z0", {item.path for item in report.errors})
        with self.assertRaises(cw.ContractError):
            cw.compile(candidate, "DAE")

    def test_singular_algebraic_jacobian_is_rejected(self):
        residual = cw.RateDAG((cw.state("X", domain="nonnegative", unit="1"),), "X")
        constraint = self.problem.model.constraints[0].updated(
            semantics={"residuals": {"Z": residual}, "unit": "1"},
        )
        model = self.problem.model.updated(constraints=(constraint,))
        candidate = self.problem.updated(model=model)
        report = cw.validate_compilation(candidate, "DAE")
        self.assertFalse(report.ok)
        self.assertIn("E-CAP-001", {item.code for item in report.errors})

    def test_missing_algebraic_evidence_is_not_a_zero_residual(self):
        report = cw.evaluate_constraints(self.compiled, self.result.states)
        self.assertIs(report.status, cw.TestStatus.NOT_TESTABLE)
        self.assertFalse(report.valid)


class BifurcationScanTests(unittest.TestCase):
    def test_explicit_grid_brackets_signature_changes_without_mutating_input(self):
        problem = cw.positive_feedback_problem()
        compiled = cw.compile(problem, "ODE")
        digest = problem.problem_digest
        bindings = dict(problem.parameter_bindings)
        scan = cw.bifurcation_scan(
            compiled,
            "rho",
            {
                "values": np.linspace(10.0, 30.0, 5),
                "initial_guesses": ({"X": 0.1}, {"X": 2.0}, {"X": 8.0}),
            },
        )
        self.assertEqual([point.signature["roots"] for point in scan.points], [1, 1, 3, 3, 1])
        self.assertEqual(len(scan.change_intervals), 2)
        self.assertEqual((scan.change_intervals[0].lower, scan.change_intervals[0].upper), (15.0, 20.0))
        self.assertEqual((scan.change_intervals[1].lower, scan.change_intervals[1].upper), (25.0, 30.0))
        self.assertEqual(problem.problem_digest, digest)
        self.assertEqual(dict(problem.parameter_bindings), bindings)
        self.assertEqual(compiled.digest, scan.input_compiled_digest)
        self.assertEqual(len({point.compiled_digest for point in scan.points}), 5)
        self.assertTrue(all(point.attempts for point in scan.points))
        self.assertIn("No exact bifurcation location", scan.disabled_claims[1])

    def test_equivalent_binding_units_preserve_equilibria_and_scan(self):
        problem = cw.positive_feedback_problem()
        unit_problem = problem.updated(parameter_bindings={
            "alpha": {"value": 600.0, "unit": "1/min"},
            "rho": 20.0,
            "k": {"value": 60.0, "unit": "1/min"},
        })
        guesses = ({"X": 0.1}, {"X": 2.0}, {"X": 8.0})
        numeric_roots = cw.equilibria(cw.compile(problem, "ODE"), None, guesses)
        unit_slice_roots = cw.equilibria(
            cw.compile(problem, "ODE"), unit_problem.parameter_bindings, guesses,
        )
        self.assertEqual(len(numeric_roots), len(unit_slice_roots))
        for numeric, converted in zip(numeric_roots, unit_slice_roots):
            np.testing.assert_allclose(numeric.values, converted.values, atol=1e-9)

        spec = {"values": np.linspace(10.0, 30.0, 5), "initial_guesses": guesses}
        numeric_scan = cw.bifurcation_scan(cw.compile(problem, "ODE"), "rho", spec)
        unit_scan = cw.bifurcation_scan(cw.compile(unit_problem, "ODE"), "rho", spec)
        self.assertEqual(
            [point.signature for point in numeric_scan.points],
            [point.signature for point in unit_scan.points],
        )
        for numeric_point, unit_point in zip(numeric_scan.points, unit_scan.points):
            for numeric, converted in zip(numeric_point.equilibria, unit_point.equilibria):
                np.testing.assert_allclose(numeric.values, converted.values, atol=1e-8)

    def test_scan_rejects_implicit_ranges_and_non_ode_recipes(self):
        compiled = cw.compile(cw.positive_feedback_problem(), "ODE")
        with self.assertRaises(cw.ContractError):
            cw.bifurcation_scan(compiled, "rho", {"initial_guesses": ({"X": 1},)})
        delayed = cw.compile(cw.delayed_decay_problem(), "DDE")
        with self.assertRaises(cw.ContractError):
            cw.bifurcation_scan(delayed, "gamma", {"values": (1, 2), "initial_guesses": ({"X": 1},)})


class OscillatingExampleTests(unittest.TestCase):
    def test_brusselator_default_has_nondecaying_tail_on_demonstration_horizon(self):
        problem = cw.brusselator_problem()
        result = cw.simulate(cw.compile(problem, "ODE", {"rtol": 1e-9, "atol": 1e-11}), rng=1)
        self.assertIsInstance(result, cw.SimulationResult)
        self.assertGreater(float(np.ptp(result.states[-400:, 0])), 1.0)
        roots = cw.equilibria(cw.compile(problem, "ODE"), None, ({"X": 1.0, "Y": 2.8},))
        self.assertEqual(len(roots), 1)
        np.testing.assert_allclose(roots.equilibria[0].values, [1.0, 2.8], atol=1e-8)
        self.assertEqual(cw.stability(cw.compile(problem, "ODE"), roots.equilibria[0]).classification, "unstable")

    def test_delayed_negative_feedback_has_observed_tail_oscillation(self):
        problem = cw.delayed_hematopoietic_feedback_problem()
        result = cw.simulate(cw.compile(problem, "DDE", {"rtol": 1e-9, "atol": 1e-11}), rng=1)
        self.assertIsInstance(result, cw.SimulationResult)
        self.assertGreater(float(np.ptp(result.states[-400:, 0])), 0.5)
        self.assertTrue(problem.context["calibrated"] is False)


if __name__ == "__main__":
    unittest.main()


class MultiRootAlgebraicBranchTests(unittest.TestCase):
    """A multi-root algebraic constraint must not silently jump branches."""

    def _problem(self, output_grid):
        residual = cw.RateDAG(
            (
                cw.state("X", domain="nonnegative", unit="1"),
                cw.state("Z", domain="nonnegative", unit="1"),
                cw.sub("diff", "Z", "X", unit="1"),
                cw.constant("one", 1.0, unit="1"),
                cw.constant("two", 2.0, unit="1"),
                cw.sub("c1", "diff", "one", unit="1"),
                cw.sub("c2", "diff", "two", unit="1"),
                cw.mul("g", "c1", "c2", unit="1"),
            ),
            "g",
            metadata={"formula": "(z-x-1)(z-x-2)"},
        )
        rate = cw.RateDAG((cw.constant("rate", 1.0, unit="1/s"),), "rate", metadata={"formula": "1"})
        model = cw.ModelSpec(
            blocks=(cw.ModelBlock("multi_root", variables=("X", "Z"), contributions=("growth",), constraints=("algebraic",)),),
            entities=(cw.EntitySpec("system", "synthetic_system"),),
            variables=(
                cw.VariableSpec("X", "system", "state", "multi_root", (), (), "1", "nonnegative_real"),
                cw.VariableSpec("Z", "system", "algebraic", "multi_root", (), (), "1", "nonnegative_real"),
            ),
            parameters=(),
            channels=(cw.ReactionSpec("growth", {}, {"X": 1}, rate),),
            constraints=(cw.algebraic_balance("algebraic", {"Z": residual}, hardness="HARD"),),
            state_order=("X",),
            channel_order=("growth",),
            provenance=({"source": "synthetic multi-root DAE", "version": "1"},),
        )
        return cw.bind_problem(
            model,
            {},
            cw.DAEInitial(x0={"X": 0.0}, z0={"Z": 2.0}),
            (0.0, 2.0),
            {},
            {},
            {"data_role": "analytical_demonstration", "is_experimental_data": False},
            (),
            (),
            output_grid,
        )

    def test_continuous_branch_is_followed_across_steps(self):
        grid = (0.0, 0.25, 0.75, 1.0, 1.5, 2.0)
        compiled = cw.compile(self._problem(grid), "DAE", {"rtol": 1e-10, "atol": 1e-12})
        result = cw.simulate(compiled, rng=20261204)

        self.assertIsInstance(result, cw.DAEResult)
        np.testing.assert_allclose(result.states[:, 0], list(grid), rtol=0.0, atol=1e-8)
        np.testing.assert_allclose(
            result.algebraic_states[:, 0], [2.0, 2.25, 2.75, 3.0, 3.5, 4.0], rtol=0.0, atol=1e-8,
        )
        self.assertLess(float(np.max(np.abs(result.algebraic_residuals))), 1e-8)


class AlgebraicContinuationEvaluationTests(unittest.TestCase):
    """Remove duplicate solves without hiding fold-branch ambiguity."""

    @staticmethod
    def _fold_problem():
        residual = cw.RateDAG(
            (
                cw.state("X", domain="real", unit="1"),
                cw.state("Z", domain="real", unit="1"),
                cw.pow("square", "Z", 2.0),
                cw.sub("g", "square", "X", unit="1"),
            ),
            "g", metadata={"formula": "z^2-x"},
        )
        rate = cw.RateDAG((cw.constant("rate", 0.0, unit="1/s"),), "rate")
        model = cw.ModelSpec(
            blocks=(cw.ModelBlock("fold", variables=("X", "Z"), contributions=("growth",), constraints=("algebraic",)),),
            entities=(cw.EntitySpec("system", "synthetic_system"),),
            variables=(
                cw.VariableSpec("X", "system", "state", "fold", (), (), "1", "real"),
                cw.VariableSpec("Z", "system", "algebraic", "fold", (), (), "1", "real"),
            ),
            parameters=(),
            channels=(cw.ReactionSpec("growth", {}, {}, rate),),
            constraints=(cw.algebraic_balance("algebraic", {"Z": residual}, hardness="HARD"),),
            state_order=("X",), channel_order=("growth",),
        )
        return cw.bind_problem(
            model, {}, cw.DAEInitial(x0={"X": 0.25}, z0={"Z": 0.5}), (0.0, 1.0),
            {}, {}, {"data_role": "analytical_demonstration", "is_experimental_data": False},
            (), (), (0.0, 1.0),
        )

    @staticmethod
    def _ambiguous_state():
        return {
            "prev_z": np.asarray([1.0]), "prev_t": -1.0,
            "z": np.asarray([0.4]), "t": 0.0, "z0": np.asarray([0.5]),
        }

    def test_fold_prediction_and_previous_start_expose_ambiguous_roots(self):
        from unittest.mock import patch
        import cytoweave.dae as dae

        with patch("cytoweave.dae._solve_algebraic", wraps=dae._solve_algebraic) as solve:
            with self.assertRaises(cw.ContractError) as caught:
                dae._branch_continuation(
                    self._fold_problem(), np.asarray([0.16]), 1.0, {}, 1e-10, self._ambiguous_state(),
                )
        self.assertEqual(solve.call_count, 2)
        codes = {item.code for item in caught.exception.report.errors}
        self.assertIn("E-BRANCH-001", codes)
        self.assertIn("E-BRANCH-001", cw.DEFAULT_ERROR_CATALOG)
        # Branch ambiguity is not a state-domain error: keep the pairing explicit.
        self.assertNotIn("E-STATE-001", codes)
        roots = caught.exception.report.errors[0].actual
        self.assertAlmostEqual(roots["continuation"][0], -0.4, places=7)
        self.assertAlmostEqual(roots["previous_start"][0], 0.4, places=7)

    def test_repeated_point_and_identical_start_skip_only_redundant_solves(self):
        from unittest.mock import patch
        import cytoweave.dae as dae

        problem = self._fold_problem()
        state = {"z": None, "prev_z": None, "t": None, "prev_t": None, "z0": np.asarray([0.5])}
        with patch("cytoweave.dae._solve_algebraic", wraps=dae._solve_algebraic) as solve:
            first, _ = dae._branch_continuation(problem, np.asarray([0.25]), 0.0, {}, 1e-10, state)
            self.assertEqual(solve.call_count, 1)
            repeated, _ = dae._branch_continuation(problem, np.asarray([0.25]), 0.0, {}, 1e-10, state)
            self.assertEqual(solve.call_count, 1)
            np.testing.assert_allclose(first, repeated)
            dae._branch_continuation(problem, np.asarray([1.0]), 1.0, {}, 1e-10, state)
            self.assertEqual(solve.call_count, 2)

    def test_ambiguous_continuation_returns_incomplete_not_a_trajectory(self):
        from unittest.mock import patch
        import cytoweave.dae as dae

        with self.assertRaises(cw.ContractError) as caught:
            dae._branch_continuation(
                self._fold_problem(), np.asarray([0.16]), 1.0, {}, 1e-10, self._ambiguous_state(),
            )
        compiled = cw.compile(self._fold_problem(), "DAE")
        with patch("cytoweave.dae._branch_continuation", side_effect=caught.exception):
            result = cw.simulate(compiled, rng=20261204)
        self.assertIsInstance(result, cw.IncompleteResult)
        self.assertEqual(result.states.size, 0)
        self.assertIn("E-BRANCH-001", {item.code for item in result.diagnostics})
