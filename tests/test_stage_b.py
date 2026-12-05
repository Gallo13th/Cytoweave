"""Acceptance tests for the first executable stage-B inference slice."""

import math
import unittest

import numpy as np
from scipy.special import gammaln

import cytoweave as cw


PARAMETER_ORDER = ("k_birth", "k_death")


def trainable_model(problem, *, bounds=None):
    """Opt in to fitting explicitly; declaration defaults remain non-trainable."""

    parameters = tuple(
        item.updated(trainable=True, bounds=bounds)
        for item in problem.model.parameters
    )
    return problem.model.updated(parameters=parameters)


def synthetic_fit_problem():
    grid = np.linspace(0.0, 3.0, 31)
    base = cw.birth_death_problem(
        k_birth=8.0,
        k_death=2.0,
        x0=12,
        time_span=(0.0, 3.0),
        output_grid=grid,
    )
    # No explicit bounds: fitting must derive k_birth,k_death >= 0 from domain.
    model = trainable_model(base, bounds=None)
    kernel = cw.poisson_count_kernel(
        "synthetic_counts", ("X",), scale=20.0, observed_axes=("time",),
    )
    model = cw.bind_observation(model, kernel)
    problem = base.updated(model=model)
    return problem, kernel


def count_data(problem, sample, kernel_ref):
    return {
        "kernel_ref": kernel_ref,
        "values": sample.values,
        "axes": sample.axes,
        "unit": sample.unit,
        "missing_mask": sample.missing_mask,
        "times": tuple(problem.output_grid),
    }


class ForwardSensitivityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = cw.birth_death_problem(
            k_birth=8.0,
            k_death=2.0,
            x0=12,
            time_span=(0.0, 2.0),
            output_grid=np.linspace(0.0, 2.0, 41),
        )
        cls.problem = base.updated(model=trainable_model(base))
        cls.compiled = cw.compile(cls.problem, "ODE")

    def test_birth_death_sensitivities_match_analytic_derivatives(self):
        result = cw.simulate(
            self.compiled, sensitivities=("k_death", "k_birth"),
        )
        self.assertIsInstance(result, cw.SensitivityResult)
        self.assertEqual(result.parameter_axis, ("k_death", "k_birth"))
        self.assertEqual(result.sensitivity_axes, ("time", "state", "parameter"))
        self.assertEqual(result.sensitivities.shape, (41, 1, 2))

        time = result.time
        survival = np.exp(-2.0 * time)
        expected_state = 4.0 + 8.0 * survival
        expected_death = -8.0 * time * survival + 2.0 * (survival - 1.0)
        expected_birth = 0.5 * (1.0 - survival)
        np.testing.assert_allclose(result.states[:, 0], expected_state, rtol=2e-7, atol=2e-8)
        np.testing.assert_allclose(result.sensitivities[:, 0, 0], expected_death, rtol=2e-6, atol=2e-8)
        np.testing.assert_allclose(result.sensitivities[:, 0, 1], expected_birth, rtol=2e-7, atol=2e-8)
        np.testing.assert_allclose(result.sensitivities[0], np.zeros((1, 2)), atol=0.0)

        automatic = cw.simulate(self.compiled, sensitivities=True)
        self.assertEqual(automatic.parameter_axis, PARAMETER_ORDER)
        self.assertFalse(automatic.sensitivities.flags.writeable)
        with self.assertRaises(ValueError):
            automatic.sensitivities[0, 0, 0] = 1.0

    def test_volume_scaled_sensitivities_match_analytic_derivatives(self):
        omega = 10.0
        record = cw.ApproximationRecord(
            id="stage_b_volume",
            source_model="birth_death_count",
            source_level="CME",
            target_level="ODE",
            assumptions=("continuous_power_law_extension",),
            dropped_terms=("intrinsic_jump_noise",),
            validity_domain={"nonnegative_state": True},
            tolerance={"rtol": 1e-7},
            scaling={"state": "x=X/Omega", "drift": "S*a(Omega*x)/Omega"},
            rate_parameter_map={},
            volume=omega,
        )
        problem = self.problem.updated(approximations=(record,))
        result = cw.simulate(cw.compile(problem, "ODE"), sensitivities=PARAMETER_ORDER)
        time = result.time
        survival = np.exp(-2.0 * time)
        stationary = 8.0 / (omega * 2.0)
        expected_state = stationary + (12.0 - stationary) * survival
        expected_birth = (1.0 - survival) / (omega * 2.0)
        expected_death = stationary / 2.0 * (survival - 1.0) - (12.0 - stationary) * time * survival
        np.testing.assert_allclose(result.states[:, 0], expected_state, rtol=2e-7, atol=2e-8)
        np.testing.assert_allclose(result.sensitivities[:, 0, 0], expected_birth, rtol=2e-7, atol=2e-8)
        np.testing.assert_allclose(result.sensitivities[:, 0, 1], expected_death, rtol=3e-6, atol=2e-8)

    def test_propensity_parameter_jacobian_has_exact_zero_columns(self):
        result = cw.propensity_parameter_jacobian(
            self.problem.model,
            np.array([3.0]),
            {"k_birth": 8.0, "k_death": 2.0},
            ("k_death", "k_birth"),
            0.0,
            continuous=True,
        )
        np.testing.assert_allclose(result, np.array([[0.0, 1.0], [3.0, 0.0]]), atol=0.0)
        with self.assertRaises(cw.ContractError):
            cw.propensity_parameter_jacobian(
                self.problem.model, [3.0], self.problem.parameter_bindings,
                PARAMETER_ORDER, 0.0, continuous=False,
            )

    def test_unsupported_sensitivity_requests_are_rejected(self):
        nontrainable = cw.birth_death_problem()
        with self.assertRaises(cw.ContractError):
            cw.simulate(cw.compile(nontrainable, "ODE"), sensitivities=True)
        with self.assertRaises(cw.ContractError):
            cw.simulate(cw.compile(self.problem, "SSA"), sensitivities=True)
        with self.assertRaises(cw.ContractError):
            cw.simulate(self.compiled, sensitivities=True, ensemble_size=2)

        directive = cw.InterventionDirective(
            stage="event",
            spec_ref="stage-b-event-rejection",
            resolved_targets=(("variable", "X"),),
            operator="add",
            value=1,
            unit="molecule",
            time=1.0,
            order=0,
        )
        with_event = self.problem.updated(scheduled_events=(cw.ScheduledEvent(directive),))
        with self.assertRaises(cw.ContractError):
            cw.simulate(cw.compile(with_event, "ODE"), sensitivities=True)


class ConditionalCountKernelTests(unittest.TestCase):
    def test_poisson_and_negative_binomial_log_prob_match_hand_calculation(self):
        simulation = {
            "states": {"X": np.array(2.5)},
            "axes": (),
            "units": {"X": "molecule"},
        }
        observed = {"values": np.array(3), "axes": (), "unit": "molecule"}
        poisson = cw.poisson_count_kernel("poisson", ("X",), scale=2.0)
        poisson_result = cw.log_prob(poisson, observed, simulation)
        self.assertAlmostEqual(poisson_result.total, 3.0 * math.log(5.0) - 5.0 - math.log(6.0))
        self.assertEqual(poisson_result.to_dict()["likelihood"], "conditional_poisson")

        negative_binomial = cw.negative_binomial_count_kernel(
            "nb", ("X",), dispersion=0.25, scale=2.0,
        )
        nb_result = cw.log_prob(negative_binomial, observed, simulation)
        expected = (
            gammaln(7.0) - gammaln(4.0) - gammaln(4.0)
            + 4.0 * math.log(4.0) + 3.0 * math.log(5.0) - 7.0 * math.log(9.0)
        )
        self.assertAlmostEqual(nb_result.total, float(expected))
        self.assertEqual(nb_result.to_dict()["likelihood"], "conditional_negative_binomial")

    def test_continuous_means_sample_with_declared_moments_and_replay(self):
        size = 20_000
        simulation = {
            "states": {"X": np.full(size, 2.5)},
            "axes": ("cell",),
            "units": {"X": "molecule"},
        }
        for kernel, expected_variance in (
            (cw.poisson_count_kernel("p", ("X",), scale=2.0, observed_axes=("cell",)), 5.0),
            (cw.negative_binomial_count_kernel("n", ("X",), 0.25, scale=2.0, observed_axes=("cell",)), 11.25),
        ):
            with self.subTest(family=kernel.likelihood_ref["family"]):
                sample = cw.observe(kernel, simulation, None, 20261203)
                replay = cw.observe(kernel, simulation, None, 20261203)
                self.assertEqual(sample.values.shape, (size,))
                self.assertAlmostEqual(float(sample.values.mean()), 5.0, delta=0.08)
                self.assertAlmostEqual(float(sample.values.var()), expected_variance, delta=0.25)
                np.testing.assert_array_equal(sample.values, replay.values)
                self.assertIn("not an exact CME", kernel.design_requirements["semantics"])


class SyntheticFitAndPredictiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.truth_problem, cls.kernel = synthetic_fit_problem()
        cls.truth = cw.simulate(cw.compile(cls.truth_problem, "ODE"), rng=20261202)
        cls.sample = cw.observe(cls.kernel, cls.truth, None, 20261203)
        cls.data = count_data(cls.truth_problem, cls.sample, cls.kernel.id)
        cls.initial_problem = cls.truth_problem.updated(
            parameter_bindings={"k_birth": 4.0, "k_death": 1.0},
        )
        cls.input_digest = cls.initial_problem.problem_digest
        cls.fit_result = cw.fit(
            cls.initial_problem,
            cls.data,
            PARAMETER_ORDER,
            {"backend": "ODE", "optimizer": "L-BFGS-B", "maxiter": 150},
        )
        cls.check_spec = {
            "statistics": ("mean", "variance", "zero_proportion"),
            "replicates": 200,
            "seed": 20261204,
            "alpha": 0.01,
            "interval": 0.95,
        }
        cls.predictive = cw.posterior_predictive_check(cls.fit_result, cls.check_spec)

    def test_synthetic_refit_converges_without_mutating_input_problem(self):
        result = self.fit_result
        self.assertIsInstance(result, cw.FitResult)
        self.assertTrue(result.converged, result.convergence)
        self.assertLess(result.objective.total, result.convergence["initial_objective"])
        self.assertAlmostEqual(result.fitted_parameters["k_birth"], 8.0, delta=1.5)
        self.assertAlmostEqual(result.fitted_parameters["k_death"], 2.0, delta=0.5)
        self.assertTrue(all(value >= 0.0 for value in result.fitted_parameters.values()))
        self.assertEqual(result.identifiability["local_rank"], 2)
        self.assertEqual(result.identifiability["status"], "PASS")
        self.assertEqual(result.simulation.parameter_axis, PARAMETER_ORDER)
        self.assertEqual(result.input_problem_digest, self.input_digest)
        self.assertEqual(self.initial_problem.problem_digest, self.input_digest)
        self.assertEqual(dict(self.initial_problem.parameter_bindings), {"k_birth": 4.0, "k_death": 1.0})
        self.assertIsNot(result.problem, self.initial_problem)
        self.assertNotEqual(result.problem.problem_digest, self.input_digest)

    def test_local_identifiability_and_disabled_claims_are_explicit(self):
        result = self.fit_result
        self.assertIn("no global", result.identifiability["scope"])
        for claim in (
            "global_structural_identifiability",
            "global_unique_parameter_recovery",
            "bayesian_posterior_uncertainty",
            "experimental_validation",
        ):
            self.assertIn(claim, result.disabled_claims)
        self.assertEqual(result.likelihood.contribution_id, "synthetic_counts:conditional_poisson")
        self.assertAlmostEqual(result.objective.likelihood_term, -result.likelihood.total)

    def test_parametric_bootstrap_predictive_checks_replay_exactly(self):
        report = self.predictive
        self.assertIsInstance(report, cw.PosteriorPredictiveReport)
        self.assertEqual(report.status, cw.TestStatus.PASS, report.checks)
        self.assertTrue(report.ok)
        self.assertEqual(report.replicates.shape, (200, 31))
        self.assertFalse(report.replicates.flags.writeable)
        self.assertEqual(tuple(item.statistic for item in report.checks), self.check_spec["statistics"])
        self.assertIn("parametric-bootstrap", report.sampling_semantics)
        self.assertIn("not Bayesian", report.sampling_semantics)
        replay = cw.posterior_predictive_check(self.fit_result, self.check_spec)
        np.testing.assert_array_equal(report.replicates, replay.replicates)
        self.assertEqual(report.rng_metadata, replay.rng_metadata)
        self.assertEqual(report.fit_digest, replay.fit_digest)

    def test_binomial_and_soft_constraint_fitting_gaps_fail_explicitly(self):
        binomial_kernel = cw.binomial_thinning_kernel(
            "binomial_capture", ("X",), 0.5, observed_axes=("time",),
        )
        plain_model = trainable_model(self.truth_problem).updated(observations=())
        binomial_model = cw.bind_observation(plain_model, binomial_kernel)
        binomial_problem = self.initial_problem.updated(model=binomial_model)
        binomial_data = dict(self.data, kernel_ref=binomial_kernel.id)
        with self.assertRaises(cw.ContractError) as caught:
            cw.fit(binomial_problem, binomial_data, PARAMETER_ORDER, {})
        self.assertIn("E-CAP-001", {item.code for item in caught.exception.report.errors})

        soft_model = self.initial_problem.model.updated(constraints=(
            cw.positivity("soft_positive", hardness="SOFT", weight=1.0),
        ))
        soft_problem = self.initial_problem.updated(model=soft_model)
        with self.assertRaises(cw.ContractError) as caught:
            cw.fit(soft_problem, self.data, PARAMETER_ORDER, {})
        self.assertIn("E-CAP-001", {item.code for item in caught.exception.report.errors})


class NegativeBinomialFitTests(unittest.TestCase):
    def test_negative_binomial_refit_uses_the_same_sensitivity_backend(self):
        grid = np.linspace(0.0, 3.0, 31)
        base = cw.birth_death_problem(
            k_birth=8.0, k_death=2.0, x0=12,
            time_span=(0.0, 3.0), output_grid=grid,
        )
        model = trainable_model(base)
        kernel = cw.negative_binomial_count_kernel(
            "nb_counts", ("X",), dispersion=0.05, scale=10.0, observed_axes=("time",),
        )
        model = cw.bind_observation(model, kernel)
        truth_problem = base.updated(model=model)
        truth = cw.simulate(cw.compile(truth_problem, "ODE"), rng=20261212)
        sample = cw.observe(kernel, truth, None, 20261213)
        data = count_data(truth_problem, sample, kernel.id)
        initial = truth_problem.updated(parameter_bindings={"k_birth": 4.0, "k_death": 1.0})
        result = cw.fit(initial, data, PARAMETER_ORDER, {"maxiter": 150})
        self.assertTrue(result.converged, result.convergence)
        self.assertLess(result.objective.total, result.convergence["initial_objective"])
        self.assertEqual(result.likelihood.contribution_id, "nb_counts:conditional_negative_binomial")
        self.assertEqual(result.simulation.parameter_axis, PARAMETER_ORDER)
        self.assertEqual(result.identifiability["local_rank"], 2)
        self.assertAlmostEqual(result.fitted_parameters["k_birth"], 8.0, delta=2.0)
        self.assertAlmostEqual(result.fitted_parameters["k_death"], 2.0, delta=0.8)


if __name__ == "__main__":
    unittest.main()


class UnitBearingFitBindingTests(unittest.TestCase):
    """A unit-bearing trainable binding must not crash the public fit path."""

    def _case(self):
        truth_problem, kernel = synthetic_fit_problem()
        truth = cw.simulate(cw.compile(truth_problem, "ODE"), rng=20261202)
        sample = cw.observe(kernel, truth, None, 20261203)
        return truth_problem, kernel, count_data(truth_problem, sample, kernel.id)

    def test_unit_bearing_trainable_binding_fits_without_a_raw_exception(self):
        truth_problem, _kernel, data = self._case()
        initial = truth_problem.updated(parameter_bindings={
            "k_birth": {"value": 4.0, "unit": "1/s"}, "k_death": 1.0,
        })
        cw.validate_problem(initial).raise_on_error()

        result = cw.fit(
            initial, data, PARAMETER_ORDER,
            {"backend": "ODE", "optimizer": "L-BFGS-B", "maxiter": 5},
        )
        self.assertIsInstance(result, cw.FitResult)
        for name in PARAMETER_ORDER:
            self.assertIsInstance(float(result.fitted_parameters[name]), float)

    def test_incompatible_binding_unit_is_a_contract_error(self):
        truth_problem, _kernel, data = self._case()
        initial = truth_problem.updated(parameter_bindings={
            "k_birth": {"value": 4.0, "unit": "mM"}, "k_death": 1.0,
        })
        with self.assertRaises(cw.ContractError) as caught:
            cw.fit(
                initial, data, PARAMETER_ORDER,
                {"backend": "ODE", "optimizer": "L-BFGS-B", "maxiter": 5},
            )
        self.assertIn("E-UNIT-001", {item.code for item in caught.exception.report.errors})
