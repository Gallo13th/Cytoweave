"""Focused acceptance tests for the minimal Stage-G2 feasibility scaffold.

These tests qualify only the numerical machinery:

* a synthetic ODE + conditional-count feasibility objective;
* a simple bounded scalar objective with caller HARD inequality residuals.

They make no real-data, identifiability, target, or intervention claims.  The
scaffold is deliberately imported from ``cytoweave.feasibility`` and is not
re-exported from the package root.
"""

import unittest
from collections.abc import Mapping

import numpy as np

import cytoweave as cw
from cytoweave.feasibility import FeasibilityReport, solve_feasible_parameters


PARAMETER_ORDER = ("k_birth", "k_death")


def trainable_model(problem, *, bounds=None):
    """Opt in to bounded feasibility explicitly; declaration defaults stay inert."""

    return problem.model.updated(parameters=tuple(
        item.updated(trainable=True, bounds=bounds) for item in problem.model.parameters
    ))


def synthetic_count_case(grid_size=25):
    """Build a synthetic ODE trajectory, its Poisson counts, and the fit mapping."""

    grid = np.linspace(0.0, 3.0, grid_size)
    base = cw.birth_death_problem(
        k_birth=8.0, k_death=2.0, x0=12.0, time_span=(0.0, 3.0), output_grid=grid,
    )
    kernel = cw.poisson_count_kernel(
        "synthetic_counts", ("X",), scale=20.0, observed_axes=("time",),
    )
    model = cw.bind_observation(trainable_model(base), kernel)
    truth_problem = base.updated(model=model)
    truth = cw.simulate(cw.compile(truth_problem, "ODE"))
    sample = cw.observe(kernel, truth, None, 20261203)
    data = {
        "kernel_ref": kernel.id,
        "values": sample.values,
        "axes": sample.axes,
        "unit": sample.unit,
        "missing_mask": sample.missing_mask,
        "times": tuple(truth_problem.output_grid),
    }
    return truth_problem, kernel, data


def initial_count_problem(truth_problem):
    return truth_problem.updated(parameter_bindings={"k_birth": 4.0, "k_death": 1.0})


# ---------------------------------------------------------------------------
# Named callables keep the report's objective provenance deterministic.


def objective_toward_quarter_half(values):
    return (values["a"] - 0.25) ** 2 + (values["b"] - 0.5) ** 2


def objective_toward_two_two(values):
    return (values["a"] - 2.0) ** 2 + (values["b"] - 2.0) ** 2


def constraint_sum_at_most_one(values):
    return 1.0 - values["a"] - values["b"]


def constraint_sum_at_most_one_impossible(values):
    return values["a"] - values["b"] - 2.0


def reference_objective_a(values):
    return (values["a"] - 0.1) ** 2


class ContractAssertions(unittest.TestCase):
    def assert_error_code(self, code, callable_, *args, **kwargs):
        with self.assertRaises(cw.ContractError) as caught:
            callable_(*args, **kwargs)
        self.assertIn(code, {item.code for item in caught.exception.report.errors})


class BoundedCallableFeasibilityTests(ContractAssertions):
    def solve(self, *, objective=objective_toward_quarter_half, bounds=None,
              constraints=(), solver_spec=None, initial=None):
        if bounds is None:
            bounds = {"a": (0.0, 1.0), "b": (0.0, 1.0)}
        objective_spec = {"kind": "bounded_callable", "objective": objective}
        if initial is not None:
            objective_spec["initial"] = initial
        return solve_feasible_parameters(
            None, None, ("a", "b"), bounds, objective_spec,
            constraints, solver_spec, "allow_with_record",
        )

    def test_recovers_a_bounded_feasible_point(self):
        report = self.solve()
        self.assertIsInstance(report, FeasibilityReport)
        self.assertEqual(report.status, cw.TestStatus.PASS)
        self.assertTrue(report.feasible)
        self.assertTrue(report.ok)
        self.assertTrue(report.converged)
        self.assertEqual(report.mode, "bounded_callable")
        self.assertEqual(report.parameter_order, ("a", "b"))
        self.assertEqual(report.parameter_count, 2)
        self.assertIsNone(report.effective_observations)
        self.assertAlmostEqual(report.parameters["a"], 0.25, delta=1e-4)
        self.assertAlmostEqual(report.parameters["b"], 0.50, delta=1e-4)
        self.assertLess(report.objective_value, 1e-8)
        self.assertGreater(report.initial_objective, report.objective_value)
        self.assertIsNotNone(report.feasible_point)
        self.assertIsNotNone(report.optimum_candidate)
        self.assertFalse(report.identifiable)
        self.assertIsNone(report.feasible_set)
        self.assertEqual(dict(report.bounds), {"a": (0.0, 1.0), "b": (0.0, 1.0)})
        self.assertEqual(report.convergence["optimizer"], "SLSQP")
        self.assertFalse(report.convergence["objective_includes_hard_constraints"])

    def test_hard_constraint_changes_the_solution_not_the_objective(self):
        report = self.solve(
            objective=objective_toward_two_two,
            bounds={"a": (0.0, 3.0), "b": (0.0, 3.0)},
            constraints=({"id": "sum_bound", "residual": constraint_sum_at_most_one},),
        )
        self.assertEqual(report.status, cw.TestStatus.PASS)
        self.assertTrue(report.feasible)
        self.assertAlmostEqual(report.parameters["a"], 0.5, delta=1e-4)
        self.assertAlmostEqual(report.parameters["b"], 0.5, delta=1e-4)
        # Projection of (2, 2) onto a + b = 1 keeps the pure objective value 4.5;
        # a penalty term would have changed this value.
        self.assertAlmostEqual(report.objective_value, 4.5, delta=1e-5)
        self.assertAlmostEqual(
            report.objective_value, objective_toward_two_two(report.parameters), places=9,
        )
        check = report.hard_constraints["sum_bound"]
        self.assertEqual(check["source"], "caller")
        self.assertTrue(check["satisfied"])
        self.assertGreaterEqual(check["residual"], -1e-6)

    def test_infeasible_constraint_reports_failure_without_a_fake_point(self):
        report = self.solve(
            objective=objective_toward_two_two,
            bounds={"a": (0.0, 1.0), "b": (0.0, 1.0)},
            constraints=({"id": "impossible", "residual": constraint_sum_at_most_one_impossible},),
        )
        self.assertEqual(report.status, cw.TestStatus.FAIL)
        self.assertFalse(report.feasible)
        self.assertFalse(report.ok)
        self.assertIsNone(report.feasible_point)
        self.assertIsNone(report.optimum_candidate)
        self.assertIn("feasible_point", report.disabled_claims)
        check = report.hard_constraints["impossible"]
        self.assertFalse(check["satisfied"])
        self.assertLess(check["residual"], 0.0)

    def test_objective_and_constraints_receive_an_immutable_mapping(self):
        seen = []

        def objective(values):
            seen.append(values)
            return reference_objective_a(values)

        def constraint(values):
            seen.append(values)
            return 1.0 - values["a"]

        report = self.solve(
            objective=objective,
            constraints=({"id": "a_at_most_one", "residual": constraint},),
        )
        self.assertTrue(report.feasible)
        self.assertTrue(seen)
        for values in seen:
            self.assertIsInstance(values, Mapping)
            with self.assertRaises((AttributeError, TypeError)):
                values["a"] = 99.0

    def test_explicit_initial_point_is_reported(self):
        initial = {"a": 0.8, "b": 0.8}
        report = self.solve(initial=initial)
        self.assertEqual(dict(report.initial_parameters), initial)
        self.assertAlmostEqual(report.initial_objective, 0.3925, delta=1e-12)
        self.assertAlmostEqual(report.parameters["a"], 0.25, delta=1e-4)

    def test_repeat_calls_are_deterministic_and_reports_immutable(self):
        first = self.solve()
        second = self.solve()
        self.assertEqual(first.digest, second.digest)
        self.assertEqual(dict(first.parameters), dict(second.parameters))
        self.assertEqual(len(first.digest), 64)
        with self.assertRaises((AttributeError, TypeError)):
            first.status = cw.TestStatus.FAIL
        with self.assertRaises((AttributeError, TypeError)):
            first.parameters["a"] = 1.0

    def test_nonfinite_objective_is_numerically_unresolved(self):
        def undefined(values):
            return float("nan")

        report = self.solve(objective=undefined)
        self.assertEqual(report.status, cw.TestStatus.NUMERICALLY_UNRESOLVED)
        self.assertFalse(report.feasible)
        self.assertIsNone(report.objective_value)
        self.assertIsNone(report.feasible_point)
        self.assertEqual(report.convergence["phase"], "initial_evaluation")

    def test_claim_restrictions_are_explicit(self):
        report = self.solve()
        for claim in (
            "real_data_parameter_fit",
            "absolute_parameter_estimate",
            "absolute_flux_or_activity",
            "global_unique_parameter_recovery",
            "local_identifiability",
            "feasible_set_or_profile_likelihood",
            "posterior_uncertainty",
            "mechanism_or_causality",
            "target_or_intervention_optimization",
            "experimental_validation",
        ):
            self.assertIn(claim, report.disabled_claims)
        self.assertIn("non-biological synthetic qualification", report.scope)
        self.assertIn("target/intervention", report.scope)

    def test_contract_errors_are_explicit(self):
        good_bounds = {"a": (0.0, 1.0)}
        good_spec = {"kind": "bounded_callable", "objective": reference_objective_a}
        self.assert_error_code(
            "E-SCHEMA-001", solve_feasible_parameters,
            None, None, ("a",), None, good_spec,
        )
        self.assert_error_code(
            "E-SCHEMA-001", solve_feasible_parameters,
            None, None, ("a",), good_bounds,
            {"kind": "bounded_callable", "objective": 3},
        )
        self.assert_error_code(
            "E-REF-001", solve_feasible_parameters,
            None, None, ("a", "a"), {"a": (0.0, 1.0)}, good_spec,
        )
        self.assert_error_code(
            "E-SCHEMA-001", solve_feasible_parameters,
            None, None, ("a",), {"a": (None, 1.0)}, good_spec,
        )
        self.assert_error_code(
            "E-REF-001", solve_feasible_parameters,
            None, None, ("a",), {"a": (0.0, 1.0), "b": (0.0, 1.0)}, good_spec,
        )
        self.assert_error_code(
            "E-SCHEMA-001", solve_feasible_parameters,
            None, {"values": [1]}, ("a",), good_bounds, good_spec,
        )
        problem = cw.birth_death_problem()
        self.assert_error_code(
            "E-SCHEMA-001", solve_feasible_parameters,
            problem, None, ("a",), good_bounds, good_spec,
        )


class SyntheticCountFeasibilityTests(ContractAssertions):
    @classmethod
    def setUpClass(cls):
        cls.truth_problem, cls.kernel, cls.data = synthetic_count_case()
        cls.initial_problem = initial_count_problem(cls.truth_problem)
        cls.report = solve_feasible_parameters(
            cls.initial_problem, cls.data, PARAMETER_ORDER, None,
            {"kind": "synthetic_count"}, (), {"maxiter": 120},
        )

    def test_feasible_synthetic_point_recovers_truth_without_mutating_inputs(self):
        report = self.report
        self.assertIsInstance(report, FeasibilityReport)
        self.assertEqual(report.status, cw.TestStatus.PASS)
        self.assertTrue(report.feasible)
        self.assertEqual(report.mode, "synthetic_count")
        self.assertEqual(report.parameter_order, PARAMETER_ORDER)
        self.assertEqual(report.effective_observations, 25)
        self.assertEqual(report.parameter_count, 2)
        self.assertAlmostEqual(report.parameters["k_birth"], 8.0, delta=2.0)
        self.assertAlmostEqual(report.parameters["k_death"], 2.0, delta=0.6)
        self.assertLess(report.objective_value, report.initial_objective)
        # The input ProblemSpec is never mutated; candidates are new objects.
        self.assertEqual(report.input_problem_digest, self.initial_problem.problem_digest)
        self.assertEqual(
            dict(self.initial_problem.parameter_bindings),
            {"k_birth": 4.0, "k_death": 1.0},
        )
        self.assertIsNotNone(report.candidate_problem_digest)
        self.assertNotEqual(report.candidate_problem_digest, report.input_problem_digest)
        self.assertAlmostEqual(float(self.report.parameters["k_birth"]), 8.0, delta=2.0)

    def test_objective_is_likelihood_only_and_hard_constraints_are_domain_restrictions(self):
        report = self.report
        spec = report.objective_spec
        self.assertEqual(spec["kind"], "synthetic_count")
        self.assertEqual(spec["likelihood_family"], "poisson")
        self.assertEqual(spec["kernel_ref"], self.kernel.id)
        self.assertFalse(spec["hard_constraints_in_objective"])
        self.assertFalse(spec["soft_constraints_in_objective"])
        self.assertFalse(report.convergence["objective_includes_hard_constraints"])
        self.assertTrue(report.convergence["hard_constraints_are_domain_restrictions"])
        self.assertTrue(report.convergence["bounds_satisfied"])
        # No declared HARD constraint in this case: feasibility is vacuous, not hidden.
        self.assertEqual(dict(report.hard_constraints), {})
        self.assertEqual(
            dict(report.bounds), {"k_birth": (0.0, None), "k_death": (0.0, None)},
        )

    def test_declared_hard_constraint_is_checked_on_the_candidate_trajectory(self):
        constrained_model = self.truth_problem.model.updated(
            constraints=(cw.positivity("state_nonnegative", hardness="HARD"),),
        )
        constrained_problem = self.truth_problem.updated(model=constrained_model)
        constrained_initial = constrained_problem.updated(
            parameter_bindings={"k_birth": 4.0, "k_death": 1.0},
        )
        report = solve_feasible_parameters(
            constrained_initial, self.data, PARAMETER_ORDER, None,
            {"kind": "synthetic_count"}, (), {"maxiter": 100},
        )
        self.assertEqual(report.status, cw.TestStatus.PASS)
        check = report.hard_constraints["state_nonnegative"]
        self.assertEqual(check["source"], "declared")
        self.assertEqual(check["kind"], "positivity")
        self.assertTrue(check["satisfied"])
        self.assertEqual(check["status"], "PASS")

    def test_caller_hard_constraint_on_parameters_is_checked(self):
        report = solve_feasible_parameters(
            self.initial_problem, self.data, PARAMETER_ORDER, None,
            {"kind": "synthetic_count"},
            ({"id": "birth_nonnegative", "residual": lambda values: values["k_birth"]},),
            {"maxiter": 80},
        )
        self.assertEqual(report.status, cw.TestStatus.PASS)
        self.assertTrue(report.hard_constraints["birth_nonnegative"]["satisfied"])
        self.assertEqual(report.hard_constraints["birth_nonnegative"]["source"], "caller")

    def test_insufficient_effective_observations_is_not_testable(self):
        small_problem, _kernel, small_data = synthetic_count_case(grid_size=1)
        small_data = {key: value for key, value in small_data.items() if key != "missing_mask"}
        small_initial = initial_count_problem(small_problem)
        report = solve_feasible_parameters(
            small_initial, small_data, PARAMETER_ORDER, None,
            {"kind": "synthetic_count"}, (), {"maxiter": 50},
        )
        self.assertEqual(report.status, cw.TestStatus.NOT_TESTABLE)
        self.assertFalse(report.feasible)
        self.assertEqual(report.effective_observations, 1)
        self.assertEqual(dict(report.parameters), {})
        self.assertIsNone(report.feasible_point)
        self.assertEqual(report.convergence["skipped"], "insufficient_effective_observations")
        self.assertIn("parameter_point_from_insufficient_evidence", report.disabled_claims)
        self.assertEqual(dict(report.initial_parameters), {"k_birth": 4.0, "k_death": 1.0})

    def test_initial_hard_constraint_violation_is_refused_not_penalized(self):
        impossible_model = self.truth_problem.model.updated(constraints=(
            cw.linear_conservation("impossible", [[1.0]], hardness="HARD", tolerance=0.0),
        ))
        impossible_problem = self.truth_problem.updated(model=impossible_model)
        impossible_initial = impossible_problem.updated(
            parameter_bindings={"k_birth": 4.0, "k_death": 1.0},
        )
        with self.assertRaises(cw.ContractError) as caught:
            solve_feasible_parameters(
                impossible_initial, self.data, PARAMETER_ORDER, None,
                {"kind": "synthetic_count"}, (), {"maxiter": 10},
            )
        self.assertIn("E-STATE-001", {item.code for item in caught.exception.report.errors})

        with self.assertRaises(cw.ContractError) as caught:
            solve_feasible_parameters(
                self.initial_problem, self.data, PARAMETER_ORDER, None,
                {"kind": "synthetic_count"},
                ({"id": "impossible_caller", "residual": lambda values: values["k_birth"] - 100.0},),
                {"maxiter": 10},
            )
        self.assertIn("E-STATE-001", {item.code for item in caught.exception.report.errors})

    def test_soft_constraints_are_refused_instead_of_mixed_into_the_objective(self):
        soft_model = self.truth_problem.model.updated(constraints=(
            cw.positivity("soft_positive", hardness="SOFT", weight=1.0),
        ))
        soft_problem = self.truth_problem.updated(model=soft_model)
        self.assert_error_code(
            "E-CAP-001", solve_feasible_parameters,
            soft_problem.updated(parameter_bindings={"k_birth": 4.0, "k_death": 1.0}),
            self.data, PARAMETER_ORDER, None, {"kind": "synthetic_count"},
        )

    def test_real_data_declaration_is_refused(self):
        real_problem = self.initial_problem.updated(
            context={"is_experimental_data": True, "data_role": "real_measurement"},
        )
        self.assert_error_code(
            "E-CAP-001", solve_feasible_parameters,
            real_problem, self.data, PARAMETER_ORDER, None, {"kind": "synthetic_count"},
        )

    def test_pseudotime_and_untimed_axes_are_refused(self):
        self.assert_error_code(
            "E-TIME-001", solve_feasible_parameters,
            self.initial_problem, self.data, PARAMETER_ORDER, None,
            {"kind": "synthetic_count", "time_semantics": "pseudotime"},
        )
        pseudotime_problem = self.initial_problem.updated(
            context={"time_kind": "pseudotime", "is_experimental_data": False},
        )
        self.assert_error_code(
            "E-TIME-001", solve_feasible_parameters,
            pseudotime_problem, self.data, PARAMETER_ORDER, None, {"kind": "synthetic_count"},
        )

    def test_observation_alignment_is_explicit(self):
        shifted_times = (0.25,) + tuple(self.initial_problem.output_grid[1:])
        self.assert_error_code(
            "E-TIME-002", solve_feasible_parameters,
            self.initial_problem, dict(self.data, times=shifted_times),
            PARAMETER_ORDER, None, {"kind": "synthetic_count"},
        )

    def test_binomial_kernel_is_refused(self):
        plain_model = self.truth_problem.model.updated(observations=())
        binomial = cw.binomial_thinning_kernel(
            self.kernel.id, ("X",), 0.5, observed_axes=("time",),
        )
        binomial_model = cw.bind_observation(plain_model, binomial)
        binomial_problem = self.truth_problem.updated(
            model=binomial_model, parameter_bindings={"k_birth": 4.0, "k_death": 1.0},
        )
        self.assert_error_code(
            "E-CAP-001", solve_feasible_parameters,
            binomial_problem, self.data, PARAMETER_ORDER, None, {"kind": "synthetic_count"},
        )

    def test_parameter_refs_must_be_declared_trainable(self):
        base = cw.birth_death_problem(
            k_birth=8.0, k_death=2.0, x0=12.0, time_span=(0.0, 3.0),
            output_grid=self.truth_problem.output_grid,
        )
        untrainable_model = cw.bind_observation(base.model, self.kernel)
        untrainable_problem = base.updated(
            model=untrainable_model, parameter_bindings={"k_birth": 4.0, "k_death": 1.0},
        )
        self.assert_error_code(
            "E-REF-001", solve_feasible_parameters,
            untrainable_problem, self.data, PARAMETER_ORDER, None, {"kind": "synthetic_count"},
        )


class LegacyFitPreservationTests(unittest.TestCase):
    """The scaffold must not change or replace the Stage-B ``cytoweave.fit`` path."""

    def test_legacy_fit_survives_alongside_the_feasibility_scaffold(self):
        truth_problem, _kernel, data = synthetic_count_case(grid_size=15)
        initial = initial_count_problem(truth_problem)

        fit_result = cw.fit(initial, data, PARAMETER_ORDER, {"maxiter": 100})
        self.assertIsInstance(fit_result, cw.FitResult)
        self.assertNotIsInstance(fit_result, FeasibilityReport)
        self.assertTrue(fit_result.converged, fit_result.convergence)
        self.assertAlmostEqual(fit_result.fitted_parameters["k_birth"], 8.0, delta=1.5)

        report = solve_feasible_parameters(
            initial, data, PARAMETER_ORDER, None,
            {"kind": "synthetic_count"}, (), {"maxiter": 100},
        )
        self.assertIsInstance(report, FeasibilityReport)
        self.assertIsNot(report, fit_result)
        self.assertIsNot(solve_feasible_parameters, cw.fit)

        # The legacy entry point keeps working after the scaffold runs.
        again = cw.fit(initial, data, PARAMETER_ORDER, {"maxiter": 100})
        self.assertIsInstance(again, cw.FitResult)
        self.assertTrue(again.converged, again.convergence)
        self.assertAlmostEqual(again.fitted_parameters["k_birth"], 8.0, delta=1.5)
        self.assertAlmostEqual(fit_result.fitted_parameters["k_birth"],
                               again.fitted_parameters["k_birth"], delta=1e-3)


if __name__ == "__main__":
    unittest.main()
