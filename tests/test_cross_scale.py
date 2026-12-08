"""Stage-B cross-scale weak-consistency contract tests."""

from dataclasses import FrozenInstanceError, fields, replace
import unittest

import numpy as np

from cytoweave.cross_scale import (
    ConsistencyReport,
    CrossScalePoint,
    _log_variance_regression,
    cross_scale_check,
)
from cytoweave.errors import ContractError, TestStatus
from cytoweave.examples import birth_death_problem, self_repressing_gene_problem
from cytoweave.rates import mass_action


def birth_death_spec(problem, *, concentration=16.0, ensemble_size=96, seed=20261203, dt=0.01):
    return {
        "problem": problem,
        "initial_concentration": {"X": concentration},
        "ensemble_size": ensemble_size,
        "seed": seed,
        "cle_dt": dt,
        "mean_closed": True,
        "slope_atol": 0.8,
        "mean_z": 4.0,
        "slope_z": 2.0,
    }


class ExactRegressionTests(unittest.TestCase):
    def test_log_variance_slope_and_standard_error_on_artificial_points(self):
        omega = np.asarray([1.0, 2.0, 4.0, 8.0, 16.0])
        slope, standard_error = _log_variance_regression(omega, 3.0 / omega)
        self.assertAlmostEqual(slope, -1.0, places=13)
        self.assertAlmostEqual(standard_error, 0.0, places=13)

        slope, standard_error = _log_variance_regression(omega, 7.0 * omega**-0.5)
        self.assertAlmostEqual(slope, -0.5, places=13)
        self.assertAlmostEqual(standard_error, 0.0, places=13)

    def test_regression_does_not_invent_evidence(self):
        slope, standard_error = _log_variance_regression([1.0, 2.0], [2.0, 1.0])
        self.assertAlmostEqual(slope, -1.0)
        self.assertTrue(np.isnan(standard_error))
        self.assertTrue(all(np.isnan(item) for item in _log_variance_regression([1.0, 2.0, 4.0], [0.0, 0.0, 0.0])))


class BirthDeathCrossScaleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.problem = birth_death_problem(
            k_birth=4.0,
            k_death=0.25,
            x0=16,
            time_span=(0.0, 0.5),
            output_grid=(0.0, 0.5),
        )
        cls.report = cross_scale_check(
            cls.problem.model,
            (8.0, 16.0, 32.0),
            birth_death_spec(cls.problem),
        )

    def test_birth_death_fixed_seed_has_complete_passing_weak_evidence(self):
        report = self.report
        self.assertIsInstance(report, ConsistencyReport)
        self.assertEqual(report.status, TestStatus.PASS, report.diagnostics)
        self.assertTrue(report.ok)
        self.assertEqual(report.mean_closed_status, TestStatus.PASS)
        self.assertEqual(report.ssa_slope_status, (TestStatus.PASS,))
        self.assertEqual(report.cle_slope_status, (TestStatus.PASS,))
        self.assertEqual(report.ssa_mean_status, (TestStatus.PASS,))
        self.assertEqual(report.cle_mean_status, (TestStatus.PASS,))
        self.assertTrue(np.all(np.isfinite(report.ssa_variance_slope)))
        self.assertTrue(np.all(np.isfinite(report.cle_variance_slope)))

    def test_terminal_statistics_axes_samples_and_independent_streams(self):
        report = self.report
        self.assertEqual(report.state_axis, ("X",))
        self.assertEqual(report.terminal_time, 0.5)
        self.assertEqual(len(report.points), 3)
        self.assertEqual(len(report.scaled_problem_digests), 3)
        for index, point in enumerate(report.points):
            self.assertIsInstance(point, CrossScalePoint)
            self.assertEqual(point.omega, report.omega_grid[index])
            self.assertEqual(point.status, TestStatus.PASS)
            self.assertEqual(point.ode_sample_size, 1)
            self.assertEqual(point.ssa_sample_size, 96)
            self.assertEqual(point.cle_sample_size, 96)
            for values in (
                point.ode_mean, point.ssa_mean, point.cle_mean,
                point.ssa_variance, point.cle_variance,
                point.ssa_mean_standard_error, point.cle_mean_standard_error,
            ):
                self.assertEqual(values.shape, (1,))
                self.assertTrue(np.all(np.isfinite(values)))
            self.assertAlmostEqual(point.ode_mean[0], 16.0, places=6)
            np.testing.assert_allclose(point.ode_variance, [0.0])
            np.testing.assert_allclose(point.ode_mean_standard_error, [0.0])

        streams = report.seed_metadata["streams"]
        ssa_keys = [tuple(item["ssa"]["spawn_key"]) for item in streams]
        cle_keys = [tuple(item["cle"]["spawn_key"]) for item in streams]
        self.assertEqual(len(set(ssa_keys + cle_keys)), 6)
        self.assertTrue(all(item["cle"]["spawn_key"] != item["ssa"]["spawn_key"] for item in streams))
        for item in streams:
            self.assertEqual(len(item["ssa"]["rng_metadata"]["substreams"]), 96)
            self.assertEqual(len(item["cle"]["rng_metadata"]["substreams"]), 96)

    def test_cross_scale_without_physical_volume_unit(self):
        # The numeric comparison stays: Omega is a scale parameter, not litres.
        report = self.report
        self.assertIsNone(report.volume_unit)
        self.assertTrue(any("not a physical volume" in item for item in report.limitations))
        volume_unit_field = next(
            item for item in fields(ConsistencyReport) if item.name == "volume_unit"
        )
        self.assertIsNone(volume_unit_field.default)

        # The additive field does not alter any numeric result.
        copied = replace(report)
        self.assertIsNone(copied.volume_unit)
        self.assertEqual(copied.status, report.status)
        np.testing.assert_array_equal(copied.omega_grid, report.omega_grid)
        for before, after in zip(report.points, copied.points):
            for name in (
                "ode_mean", "ssa_mean", "cle_mean",
                "ssa_variance", "cle_variance",
                "ssa_mean_standard_error", "cle_mean_standard_error",
            ):
                np.testing.assert_array_equal(getattr(before, name), getattr(after, name))

    def test_equivalent_rate_units_replay_identical_cross_scale_statistics(self):
        converted = self.problem.updated(parameter_bindings={
            "k_birth": {"value": 240.0, "unit": "1/min"},
            "k_death": {"value": 15.0, "unit": "1/min"},
        })
        converted_report = cross_scale_check(
            converted.model, (8.0, 16.0, 32.0), birth_death_spec(converted),
        )
        self.assertEqual(converted_report.status, self.report.status)
        for numeric, unit_point in zip(self.report.points, converted_report.points):
            for name in (
                "ode_mean", "ssa_mean", "cle_mean", "ode_variance", "ssa_variance", "cle_variance",
                "ode_mean_standard_error", "ssa_mean_standard_error", "cle_mean_standard_error",
            ):
                np.testing.assert_allclose(getattr(numeric, name), getattr(unit_point, name), rtol=0.0, atol=0.0)

    def test_report_and_arrays_are_immutable_and_scope_is_explicit(self):
        report = self.report
        with self.assertRaises(FrozenInstanceError):
            report.problem_digest = "changed"
        with self.assertRaises(FrozenInstanceError):
            report.points[0].omega = 100.0
        for values in (
            report.omega_grid, report.ssa_variance_slope,
            report.points[0].ssa_mean, report.points[0].cle_variance,
        ):
            self.assertFalse(values.flags.writeable)
            with self.assertRaises(ValueError):
                values[0] = 0.0
        self.assertIn("weak-statistical", report.scope)
        self.assertIn("not path equivalence", report.scope)
        self.assertTrue(any("uniqueness" in item for item in report.limitations))


class CrossScaleRejectionTests(unittest.TestCase):
    def setUp(self):
        self.problem = birth_death_problem(
            k_birth=2.0,
            k_death=0.5,
            x0=4,
            time_span=(0.0, 0.2),
            output_grid=(0.0, 0.2),
        )
        self.spec = birth_death_spec(
            self.problem, concentration=4.0, ensemble_size=4, dt=0.01,
        )

    def test_invalid_omega_and_noninteger_initial_counts_are_contract_errors(self):
        for grid in ((0.0, 1.0), (-1.0, 2.0), (1.0, np.nan), (1.0, 1.0)):
            with self.subTest(grid=grid), self.assertRaises(ContractError):
                cross_scale_check(self.problem.model, grid, self.spec)
        bad = dict(self.spec)
        bad["initial_concentration"] = {"X": 1.0 / 3.0}
        with self.assertRaises(ContractError):
            cross_scale_check(self.problem.model, (1.5, 2.0, 3.0), bad)

    def test_unrepresentable_omega_is_a_contract_error_not_an_overflow(self):
        with self.assertRaises(ContractError) as caught:
            cross_scale_check(self.problem.model, (10**400, 2.0, 4.0), self.spec)
        self.assertIn("E-NUM-001", {item.code for item in caught.exception.report.errors})

    def test_mean_closure_certificate_is_required_and_must_be_explicit_true(self):
        missing = dict(self.spec)
        del missing["mean_closed"]
        with self.assertRaises(ContractError):
            cross_scale_check(self.problem.model, (1.0, 2.0, 4.0), missing)
        false = dict(self.spec)
        false["mean_closed"] = False
        with self.assertRaises(ContractError):
            cross_scale_check(self.problem.model, (1.0, 2.0, 4.0), false)

    def test_hill_regulation_is_not_testable_not_passed(self):
        problem = self_repressing_gene_problem()
        spec = {
            "problem": problem,
            "initial_concentration": {"M": 0.0, "P": 0.0},
            "ensemble_size": 2,
            "seed": 4,
            "cle_dt": 0.1,
            "mean_closed": True,
            "slope_atol": 0.5,
            "mean_z": 3.0,
        }
        report = cross_scale_check(problem.model, (1.0, 2.0, 4.0), spec)
        self.assertEqual(report.status, TestStatus.NOT_TESTABLE)
        self.assertEqual(report.mean_closed_status, TestStatus.NOT_TESTABLE)
        self.assertFalse(report.ok)
        self.assertEqual(report.points, ())
        self.assertIn("E-CAP-001", {item.code for item in report.diagnostics})

    def test_nonlinear_drift_cannot_borrow_a_mean_closure_certificate(self):
        model = self.problem.model
        nonlinear_death = model.channels[1].updated(
            reactants={"X": 2},
            rate_dag=mass_action("a_death", {"X": 2}, "k_death"),
        )
        nonlinear_model = model.updated(channels=(model.channels[0], nonlinear_death))
        nonlinear_problem = self.problem.updated(model=nonlinear_model)
        spec = dict(self.spec)
        spec["problem"] = nonlinear_problem
        report = cross_scale_check(nonlinear_model, (1.0, 2.0, 4.0), spec)
        self.assertEqual(report.status, TestStatus.NOT_TESTABLE)
        self.assertEqual(report.mean_closed_status, TestStatus.NOT_TESTABLE)
        self.assertFalse(report.mean_closed_evidence["supported"])
        self.assertGreater(report.mean_closed_evidence["max_jacobian_deviation"], 0.0)

    def test_cle_domain_exit_is_numerically_unresolved_without_subset_pass(self):
        problem = birth_death_problem(
            k_birth=0.0,
            k_death=100.0,
            x0=1,
            time_span=(0.0, 1.0),
            output_grid=(0.0, 1.0),
        )
        spec = birth_death_spec(
            problem, concentration=1.0, ensemble_size=4, seed=0, dt=1.0,
        )
        report = cross_scale_check(problem.model, (1.0, 2.0, 4.0), spec)
        self.assertNotEqual(report.status, TestStatus.PASS)
        self.assertEqual(report.status, TestStatus.NUMERICALLY_UNRESOLVED)
        self.assertEqual(report.cle_slope_status, (TestStatus.NUMERICALLY_UNRESOLVED,))
        self.assertEqual(report.cle_mean_status, (TestStatus.NUMERICALLY_UNRESOLVED,))
        self.assertTrue(any(point.status is TestStatus.NUMERICALLY_UNRESOLVED for point in report.points))
        self.assertTrue(any(point.cle_sample_size == 0 for point in report.points))
        self.assertTrue(any(
            item.stage.value == "run" and "CLE" in item.path
            for point in report.points for item in point.diagnostics
        ))


if __name__ == "__main__":
    unittest.main()
