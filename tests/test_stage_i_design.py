"""Acceptance tests for the Stage I-5 synthetic active experimental design.

These tests qualify only the *simulation-only* design machinery:

* exact finite mutual-information reference helpers;
* the nested Monte Carlo / posterior-predictive EIG estimator;
* the abstract cost model, feasible search and ranking/tie rule;
* the self-contained synthetic M1/M2 example with a known exact EIG.

They make no real-data, mechanism-recovery, causal or real-experiment claims.
The module is imported from ``cytoweave.stage_i_design``; the package-root
aliases are integrated separately and are not required here.
"""

from dataclasses import FrozenInstanceError
import json
import math
from pathlib import Path
import unittest

import numpy as np

import cytoweave as cw
from cytoweave.errors import ContractError
from cytoweave.stage_i_design import (
    AnalyticMechanismModel,
    BernoulliObservation,
    CONTROL_ARMS,
    COST_MODEL,
    DEFAULT_COST_BUDGET,
    DEFAULT_SEED,
    DESIGN_SCHEMA_VERSION,
    DISABLED_CLAIMS,
    DesignCandidate,
    DesignReport,
    DesignScore,
    DesignSearchConfig,
    DesignStatus,
    GaussianObservation,
    MAX_CANDIDATE_DESIGNS,
    MarginalPrior,
    ParameterPrior,
    abstract_design_cost,
    constant_mechanism,
    design_grid,
    discrete_prior,
    estimate_expected_information_gain,
    exact_design_information_gain,
    exact_discrete_mutual_information,
    fixed_prior,
    gaussian_location_mutual_information,
    normal_prior,
    search_designs,
    synthetic_design_grid,
    synthetic_exact_information_gain,
    synthetic_feedback_models,
    uniform_prior,
)
from cytoweave.stage_i_design import __all__ as DESIGN_EXPORTS


PYTHON_LOG2 = math.log(2.0)
"""``ln(2)``: the mutual information of two equally likely disjoint outcomes."""


# ---------------------------------------------------------------------------
# Shared helpers


def one_observation_design(
    design_id="u_one", *, arm="vehicle", replicates=1, panel=("B",), include_control=False,
):
    """A one-time synthetic design used for analytic single-sample checks."""

    return DesignCandidate(
        design_id=design_id,
        arm=arm,
        time_points=(0.0,),
        replicates=replicates,
        panel=panel,
        include_control=include_control,
    )


def analytic_bernoulli_models(first=0.2, second=0.8):
    """A frozen Bernoulli pair whose exact single-sample MI is analytic."""

    return (constant_mechanism("M1", first), constant_mechanism("M2", second))


def gaussian_location_models(mean_first=-1.0, mean_second=1.0, sigma=1.0):
    """A frozen Gaussian location pair with an analytic EIG reference."""

    return (
        constant_mechanism("G1", mean_first, observation_model=GaussianObservation(sigma)),
        constant_mechanism("G2", mean_second, observation_model=GaussianObservation(sigma)),
    )


def analytic_binary_mi(probability, weights=(0.5, 0.5)):
    """Exact MI of two binary mechanisms with probabilities ``p`` and ``1 - p``."""

    total = 0.0
    for weight, row in zip(weights, (probability, 1.0 - probability)):
        total += weight * (
            row * math.log(row / 0.5) + (1.0 - row) * math.log((1.0 - row) / 0.5)
        )
    return total


def small_config(**overrides):
    """A fast but converged Monte Carlo configuration for most estimator tests."""

    base = dict(
        seed=DEFAULT_SEED,
        outer_samples=2048,
        inner_samples_per_mechanism=64,
        bootstrap_resamples=100,
        convergence_stderr_nats=0.05,
    )
    base.update(overrides)
    return DesignSearchConfig(**base)


class ContractAssertions(unittest.TestCase):
    def assert_error_code(self, code, callable_, *args, **kwargs):
        with self.assertRaises(ContractError) as caught:
            callable_(*args, **kwargs)
        self.assertIn(code, {item.code for item in caught.exception.report.errors})


# ---------------------------------------------------------------------------
# Exact reference helpers


class ExactDiscreteReferenceTests(ContractAssertions):
    def test_identical_finite_models_have_zero_information(self):
        probabilities = np.asarray([[0.2, 0.8], [0.2, 0.8]])
        self.assertEqual(exact_discrete_mutual_information(probabilities), 0.0)
        self.assertAlmostEqual(
            exact_discrete_mutual_information(probabilities, (0.9, 0.1)), 0.0, places=12,
        )

    def test_disjoint_finite_outcomes_equal_the_model_entropy(self):
        probabilities = np.asarray([[1.0, 0.0], [0.0, 1.0]])
        self.assertAlmostEqual(
            exact_discrete_mutual_information(probabilities), PYTHON_LOG2, places=12,
        )
        weights = (0.25, 0.75)
        expected = -0.25 * math.log(0.25) - 0.75 * math.log(0.75)
        self.assertAlmostEqual(
            exact_discrete_mutual_information(probabilities, weights), expected, places=12,
        )

    def test_analytic_binary_probability_reference(self):
        probabilities = np.asarray([[0.2, 0.8], [0.8, 0.2]])
        expected = analytic_binary_mi(0.2)
        self.assertAlmostEqual(expected, 0.19274475702175753, places=12)
        self.assertAlmostEqual(
            exact_discrete_mutual_information(probabilities), expected, places=12,
        )

    def test_finite_reference_rejects_invalid_distributions(self):
        self.assert_error_code(
            "E-SCHEMA-001", exact_discrete_mutual_information, [0.2, 0.8],
        )
        self.assert_error_code(
            "E-NUM-001", exact_discrete_mutual_information, [[0.6, 0.6], [0.5, 0.5]],
        )
        self.assert_error_code(
            "E-NUM-001", exact_discrete_mutual_information, [[1.2, -0.2], [0.5, 0.5]],
        )
        self.assert_error_code(
            "E-NUM-001", exact_discrete_mutual_information, [[0.5, 0.5], [0.5, 0.5]],
            (0.5, 0.6),
        )
        self.assert_error_code(
            "E-SCHEMA-001", exact_discrete_mutual_information, [[0.5, 0.5], [0.5, 0.5]],
            (0.5,),
        )


class GaussianReferenceTests(ContractAssertions):
    def test_identical_means_have_zero_information(self):
        self.assertAlmostEqual(
            gaussian_location_mutual_information([0.0, 0.0], 1.0), 0.0, places=10,
        )

    def test_narrow_noise_approaches_disjoint_outcomes(self):
        self.assertAlmostEqual(
            gaussian_location_mutual_information([-1.0, 1.0], 1e-3),
            PYTHON_LOG2, places=6,
        )

    def test_reference_matches_independent_numerical_quadrature(self):
        means = np.asarray([-1.0, 1.0])
        sigma = 1.0
        nodes = np.linspace(-14.0, 14.0, 400_001)
        spacing = float(nodes[1] - nodes[0])

        def component(mean):
            return (
                np.exp(-0.5 * ((nodes - mean) / sigma) ** 2)
                / (sigma * math.sqrt(2.0 * math.pi))
            )

        first = component(means[0])
        second = component(means[1])
        mixture = 0.5 * first + 0.5 * second
        density = 0.5 * first * np.log(first / mixture) + 0.5 * second * np.log(second / mixture)
        quadrature = math.fsum(float(value) * spacing for value in density)
        reference = gaussian_location_mutual_information(means, sigma)
        self.assertAlmostEqual(reference, quadrature, places=6)
        self.assertGreater(reference, 0.3)
        self.assertLess(reference, PYTHON_LOG2)

    def test_gaussian_reference_rejects_invalid_inputs(self):
        self.assert_error_code("E-SCHEMA-001", gaussian_location_mutual_information, [])
        self.assert_error_code(
            "E-NUM-001", gaussian_location_mutual_information, [0.0, 1.0], 0.0,
        )
        self.assert_error_code(
            "E-NUM-001", gaussian_location_mutual_information, [0.0, 1.0], 1.0,
            (0.5, 0.6),
        )
        self.assert_error_code(
            "E-SCHEMA-001", gaussian_location_mutual_information, [0.0, 1.0], 1.0,
            (0.5,),
        )


class ExactDesignReferenceTests(ContractAssertions):
    def test_single_sample_reference_matches_the_analytic_binary_value(self):
        design = one_observation_design()
        models = analytic_bernoulli_models()
        self.assertAlmostEqual(
            exact_design_information_gain(models, design),
            exact_discrete_mutual_information([[0.2, 0.8], [0.8, 0.2]]),
            places=12,
        )
        self.assertAlmostEqual(
            exact_design_information_gain(models, design),
            exact_discrete_mutual_information([[0.2, 0.8], [0.8, 0.2]]),
            places=13,
        )

    def test_synthetic_discriminative_design_has_positive_exact_gain(self):
        models = synthetic_feedback_models()
        designs = {item.design_id: item for item in synthetic_design_grid()}
        gain = synthetic_exact_information_gain(designs["u_cko_dense_b"], models=models)
        exact = exact_design_information_gain(models, designs["u_cko_dense_b"])
        self.assertAlmostEqual(gain, exact, places=12)
        self.assertGreater(gain, 0.2)
        self.assertLess(gain, PYTHON_LOG2)

    def test_synthetic_negative_controls_have_zero_exact_gain(self):
        models = synthetic_feedback_models()
        designs = {item.design_id: item for item in synthetic_design_grid()}
        for design_id in (
            "u_cko_panel_ac", "u_cko_panel_ab", "u_cko_baseline", "u_cko_single_b",
        ):
            self.assertEqual(
                synthetic_exact_information_gain(designs[design_id], models=models), 0.0,
                msg=design_id,
            )

    def test_joint_mutual_information_is_not_the_sum_of_per_sample_values(self):
        # Three conditionally independent samples are still marginally dependent
        # through the shared mechanism, so I(M;Y|u,D) is not n times the
        # one-sample value.  This guards the exact enumeration path.
        design = one_observation_design(replicates=3)
        models = analytic_bernoulli_models()
        joint = exact_design_information_gain(models, design)
        single = exact_design_information_gain(models, one_observation_design())
        self.assertLess(joint, 3.0 * single)
        self.assertGreater(joint, single)
        self.assertLessEqual(joint, PYTHON_LOG2)

    def test_exact_reference_rejects_continuous_priors_and_large_designs(self):
        continuous = (
            constant_mechanism(
                "C1", 0.2, parameter_prior=normal_prior(effect=(0.0, 1.0)),
            ),
            constant_mechanism(
                "C2", 0.8, parameter_prior=normal_prior(effect=(0.0, 1.0)),
            ),
        )
        self.assert_error_code(
            "E-CAP-001", exact_design_information_gain, continuous, one_observation_design(),
        )
        gaussian_models = gaussian_location_models()
        self.assert_error_code(
            "E-CAP-001", exact_design_information_gain, gaussian_models,
            one_observation_design(),
        )
        # The over-budget design has 2 arms x 6 times x 4 replicates x 3 channels.
        over_budget = next(
            item for item in synthetic_design_grid() if item.design_id == "u_cko_over_budget"
        )
        self.assert_error_code(
            "E-CAP-001", exact_design_information_gain,
            synthetic_feedback_models(), over_budget,
        )


# ---------------------------------------------------------------------------
# Frozen priors


class PriorTests(ContractAssertions):
    def test_marginal_prior_sampling_and_log_prob(self):
        fixed = MarginalPrior("fixed", "fixed", value=0.5)
        self.assertTrue(fixed.is_discrete)
        np.testing.assert_array_equal(fixed.sample(np.random.default_rng(1), 4), np.full(4, 0.5))
        np.testing.assert_array_equal(
            fixed.log_prob(np.asarray([0.5, 0.25])), np.asarray([0.0, -np.inf]),
        )
        self.assertEqual(fixed.discrete_grid(), ((0.5,), (1.0,)))
        self.assertEqual(fixed.expected_value, 0.5)

        uniform = MarginalPrior("uniform", "uniform", low=0.0, high=2.0)
        draws = uniform.sample(np.random.default_rng(2), 512)
        self.assertEqual(draws.shape, (512,))
        self.assertTrue(np.all((draws >= 0.0) & (draws <= 2.0)))
        self.assertAlmostEqual(float(uniform.log_prob(np.asarray([1.0]))[0]), -math.log(2.0))
        self.assertEqual(float(uniform.log_prob(np.asarray([3.0]))[0]), -np.inf)
        self.assertIsNone(uniform.discrete_grid())
        self.assertEqual(uniform.expected_value, 1.0)

        normal = MarginalPrior("normal", "normal", mean=0.0, std=1.0)
        self.assertAlmostEqual(
            float(normal.log_prob(np.asarray([0.0]))[0]), -0.5 * math.log(2.0 * math.pi),
        )
        self.assertEqual(normal.expected_value, 0.0)

        discrete = MarginalPrior(
            "discrete", "discrete", support=(0.25, 0.75), probabilities=(0.2, 0.8),
        )
        np.testing.assert_allclose(
            discrete.log_prob(np.asarray([0.25, 0.75, 0.5])),
            np.asarray([math.log(0.2), math.log(0.8), -np.inf]),
        )
        self.assertEqual(discrete.discrete_grid(), ((0.25, 0.75), (0.2, 0.8)))
        self.assertAlmostEqual(discrete.expected_value, 0.2 * 0.25 + 0.8 * 0.75)

    def test_marginal_prior_validation(self):
        self.assert_error_code("E-SCHEMA-001", MarginalPrior, "x", "bogus")
        self.assert_error_code("E-SCHEMA-001", MarginalPrior, "x", "fixed")
        self.assert_error_code("E-SCHEMA-001", MarginalPrior, "x", "fixed", value=None)
        self.assert_error_code("E-NUM-001", MarginalPrior, "x", "uniform", low=1.0, high=1.0)
        self.assert_error_code("E-NUM-001", MarginalPrior, "x", "normal", std=0.0)
        self.assert_error_code("E-SCHEMA-001", MarginalPrior, "x", "discrete")
        self.assert_error_code(
            "E-SCHEMA-001", MarginalPrior, "x", "discrete",
            support=(0.0, 1.0), probabilities=(1.0,),
        )
        self.assert_error_code(
            "E-NUM-001", MarginalPrior, "x", "discrete",
            support=(0.0, 1.0), probabilities=(0.5, 0.6),
        )

    def test_parameter_prior_batch_sampling_and_finite_grid(self):
        prior = ParameterPrior((
            MarginalPrior("offset", "fixed", value=0.5),
            MarginalPrior("scale", "discrete", support=(0.25, 0.75), probabilities=(0.2, 0.8)),
        ))
        self.assertEqual(prior.names, ("offset", "scale"))
        rng = np.random.default_rng(7)
        draws = prior.sample(rng, 128)
        self.assertEqual(set(draws), {"offset", "scale"})
        self.assertEqual(draws["offset"].shape, (128,))
        self.assertEqual(draws["scale"].shape, (128,))
        np.testing.assert_array_equal(draws["offset"], np.full(128, 0.5))
        self.assertTrue(set(np.unique(draws["scale"])) <= {0.25, 0.75})

        grid = prior.discrete_grid()
        self.assertIsNotNone(grid)
        points, weights = grid
        self.assertEqual(len(points), 2)
        self.assertAlmostEqual(math.fsum(weights), 1.0)
        self.assertEqual({point["scale"] for point in points}, {0.25, 0.75})
        self.assertTrue(all(point["offset"] == 0.5 for point in points))

        # Joint log density is the sum of the marginal log densities.
        values = {"offset": np.asarray(0.5), "scale": np.asarray(0.75)}
        self.assertAlmostEqual(float(prior.log_prob(values)), math.log(0.8))

    def test_parameter_prior_validation(self):
        self.assert_error_code("E-SCHEMA-001", ParameterPrior, ())
        self.assert_error_code(
            "E-SCHEMA-001", ParameterPrior,
            (MarginalPrior("x", "fixed", value=0.0), MarginalPrior("x", "fixed", value=1.0)),
        )
        prior = fixed_prior(a=1.0)
        self.assert_error_code("E-SCHEMA-001", prior.log_prob, {"b": 1.0})
        self.assert_error_code("E-SCHEMA-001", prior.log_prob, [1.0])

    def test_prior_factories(self):
        self.assertEqual(fixed_prior(a=1.0, b=2.0).expected_values["a"], 1.0)
        self.assertEqual(uniform_prior(a=(0.0, 4.0)).expected_values["a"], 2.0)
        self.assertEqual(normal_prior(a=(1.0, 2.0)).expected_values["a"], 1.0)
        self.assertEqual(
            discrete_prior("theta", (0.0, 1.0)).marginals[0].probabilities, (0.5, 0.5),
        )
        self.assert_error_code("E-SCHEMA-001", fixed_prior)
        self.assert_error_code("E-SCHEMA-001", uniform_prior, a=(0.0,))
        self.assert_error_code("E-NUM-001", normal_prior, a=(0.0, "x"))


# ---------------------------------------------------------------------------
# Observation models and mechanism adapters


class ObservationModelTests(ContractAssertions):
    def test_bernoulli_observation_shapes_and_values(self):
        observation = BernoulliObservation()
        rng = np.random.default_rng(3)
        prediction = np.full((2, 3, 4), 0.25)
        sample = observation.sample(prediction, rng)
        self.assertEqual(sample.shape, (2, 3, 4))
        self.assertTrue(set(np.unique(sample)) <= {0.0, 1.0})

        single = observation.log_prob(np.asarray([1.0, 0.0]), np.asarray([0.3, 0.6]))
        self.assertAlmostEqual(float(single), math.log(0.3) + math.log(0.4))
        batched = observation.log_prob(
            np.asarray([1.0, 0.0]), np.asarray([[0.3, 0.6], [0.5, 0.5]]),
        )
        self.assertEqual(batched.shape, (2,))
        self.assertAlmostEqual(float(batched[0]), math.log(0.3) + math.log(0.4))

    def test_bernoulli_floor_keeps_boundary_log_densities_finite(self):
        observation = BernoulliObservation(min_probability=1e-9)
        bounded = observation.log_prob(np.asarray([1.0, 0.0]), np.asarray([1.0, 0.0]))
        self.assertTrue(np.all(np.isfinite(bounded)))
        self.assertAlmostEqual(float(bounded), 2.0 * math.log(1.0 - 1e-9), places=15)
        self.assert_error_code("E-NUM-001", BernoulliObservation, 0.0)
        self.assert_error_code("E-NUM-001", BernoulliObservation, 0.5)

    def test_gaussian_observation_shapes_and_values(self):
        observation = GaussianObservation(sigma=2.0)
        single = observation.log_prob(np.asarray([0.0]), np.asarray([1.0]))
        expected = -0.5 * 0.5**2 - math.log(2.0) - 0.5 * math.log(2.0 * math.pi)
        self.assertAlmostEqual(float(single), expected)
        batched = observation.log_prob(
            np.asarray([0.0, 1.0]), np.asarray([[1.0, 1.0], [1.0, 1.0]]),
        )
        self.assertEqual(batched.shape, (2,))
        second_term = -math.log(2.0) - 0.5 * math.log(2.0 * math.pi)
        self.assertAlmostEqual(float(batched[0]), -0.125 + 2.0 * second_term)
        self.assert_error_code("E-NUM-001", GaussianObservation, 0.0)
        self.assertEqual(GaussianObservation(1.0).prediction_kind, "mean")


class MechanismAdapterTests(ContractAssertions):
    def test_adapter_prediction_shapes_for_scalar_and_batches(self):
        model = AnalyticMechanismModel(
            mechanism_id="M",
            parameter_prior=discrete_prior("theta", (0.0, 1.0)),
            prediction_operator=lambda parameters, design: np.broadcast_to(
                parameters["theta"][..., None],
                parameters["theta"].shape + (design.n_observations,),
            ),
            observation_model=GaussianObservation(1.0),
        )
        design = one_observation_design(replicates=3)
        self.assertEqual(model.predict({"theta": np.asarray(0.5)}, design).shape, (3,))
        self.assertEqual(
            model.predict({"theta": np.asarray([0.0, 0.5, 1.0])}, design).shape, (3, 3),
        )
        self.assertEqual(
            model.predict({"theta": np.zeros((2, 3))}, design).shape, (2, 3, 3),
        )
        self.assertEqual(model.prediction_kind, "mean")
        self.assertEqual(model.model_digest(), model.model_digest())

    def test_adapter_rejects_bad_prediction_shapes_and_probabilities(self):
        wrong_shape = AnalyticMechanismModel(
            mechanism_id="bad_shape",
            parameter_prior=fixed_prior(theta=0.0),
            prediction_operator=lambda parameters, design: np.zeros((1, design.n_observations + 1)),
            observation_model=BernoulliObservation(),
        )
        self.assert_error_code(
            "E-SCHEMA-001", wrong_shape.predict, {"theta": np.zeros(1)}, one_observation_design(),
        )
        out_of_range = constant_mechanism("bad_probability", 1.5)
        self.assert_error_code(
            "E-NUM-001", out_of_range.predict, {"offset": np.zeros(1)}, one_observation_design(),
        )
        def build_bad_observation():
            return AnalyticMechanismModel(
                mechanism_id="bad_observation",
                parameter_prior=fixed_prior(theta=0.0),
                prediction_operator=lambda parameters, design: np.zeros(design.n_observations),
                observation_model=object(),  # type: ignore[arg-type]
            )

        self.assert_error_code("E-SCHEMA-001", build_bad_observation)

    def test_constant_mechanism_broadcasts_and_digests(self):
        scalar = constant_mechanism("scalar", 0.4)
        design = one_observation_design(replicates=2, panel=("A",))
        np.testing.assert_allclose(
            scalar.predict({"offset": np.asarray(0.0)}, design), [0.4, 0.4],
        )
        np.testing.assert_allclose(
            scalar.predict({"offset": np.zeros(3)}, design),
            np.full((3, 2), 0.4),
        )
        vector = constant_mechanism("vector", (0.1, 0.9))
        np.testing.assert_allclose(
            vector.predict({"offset": np.zeros(2)}, design),
            [[0.1, 0.9], [0.1, 0.9]],
        )
        mismatch = constant_mechanism("mismatch", (0.1, 0.9, 0.9))
        self.assert_error_code(
            "E-SCHEMA-001", mismatch.predict, {"offset": np.zeros(1)}, design,
        )
        self.assertNotEqual(scalar.model_digest(), vector.model_digest())
        self.assertIn("bernoulli", scalar.observation_model.to_dict()["kind"])

    def test_mechanism_adapter_is_frozen(self):
        model = constant_mechanism("frozen", 0.3)
        with self.assertRaises(FrozenInstanceError):
            model.mechanism_id = "other"  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            model.parameter_prior = fixed_prior(x=1.0)  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Design candidates and the abstract cost model


class DesignPrimitiveTests(ContractAssertions):
    def test_abstract_cost_formula_and_curated_values(self):
        self.assertAlmostEqual(
            abstract_design_cost(
                arm="C-KO", include_control=True, time_points=(0.0, 4.0, 12.0),
                replicates=1, panel=("B",),
            ),
            24.0,
        )
        designs = {item.design_id: item for item in synthetic_design_grid()}
        self.assertEqual(designs["u_cko_dense_b"].cost, 24.0)
        self.assertEqual(designs["u_cko_dense_b_rep2"].cost, 33.0)
        self.assertEqual(designs["u_cko_abc_panel"].cost, 21.0)
        self.assertEqual(designs["u_vehicle_only"].cost, 21.0)
        self.assertEqual(designs["u_cko_over_budget"].cost, 147.0)
        self.assertEqual(DEFAULT_COST_BUDGET, 60.0)
        self.assertIn("3 * non_control_arms", COST_MODEL["formula"])

    def test_cost_increases_with_each_design_axis_and_charges_the_control(self):
        base = one_observation_design(design_id="base")
        more_replicates = one_observation_design(design_id="reps", replicates=2)
        wider_panel = one_observation_design(design_id="panel", panel=("A", "B"))
        self.assertGreater(more_replicates.cost, base.cost)
        self.assertGreater(wider_panel.cost, base.cost)
        with_control = DesignCandidate(
            "controlled", arm="C-KO", time_points=(0.0,), replicates=1,
            panel=("B",), include_control=True,
        )
        without_control = DesignCandidate(
            "uncontrolled", arm="C-KO", time_points=(0.0,), replicates=1,
            panel=("B",), include_control=False,
        )
        self.assertGreater(with_control.cost, without_control.cost)
        self.assertEqual(with_control.arms, ("vehicle", "C-KO"))
        self.assertEqual(without_control.arms, ("C-KO",))
        self.assertEqual(CONTROL_ARMS, frozenset({"vehicle", "control"}))

    def test_design_candidate_counts_samples_in_canonical_order(self):
        design = DesignCandidate(
            "layout", arm="C-KO", time_points=(0.0, 4.0), replicates=2, panel=("B", "A"),
        )
        self.assertEqual(design.arms, ("vehicle", "C-KO"))
        self.assertEqual(design.n_arm_time_points, 4)
        self.assertEqual(design.n_samples, 8)
        self.assertEqual(design.n_channels, 2)
        self.assertEqual(design.n_observations, 16)
        samples = design.samples
        self.assertEqual(len(samples), 16)
        self.assertEqual(
            [(sample.arm, sample.time, sample.replicate, sample.channel) for sample in samples[:4]],
            [
                ("vehicle", 0.0, 0, "B"),
                ("vehicle", 0.0, 0, "A"),
                ("vehicle", 0.0, 1, "B"),
                ("vehicle", 0.0, 1, "A"),
            ],
        )

    def test_design_candidate_validation(self):
        self.assert_error_code("E-SCHEMA-001", DesignCandidate, "", "C-KO", (0.0,), 1, ("B",))
        self.assert_error_code("E-SCHEMA-001", DesignCandidate, "d", "", (0.0,), 1, ("B",))
        self.assert_error_code("E-TIME-001", DesignCandidate, "d", "C-KO", (1.0,), 1, ("B",))
        self.assert_error_code("E-TIME-001", DesignCandidate, "d", "C-KO", (0.0, 0.0), 1, ("B",))
        self.assert_error_code("E-TIME-001", DesignCandidate, "d", "C-KO", (-0.0, -1.0), 1, ("B",))
        self.assert_error_code("E-NUM-001", DesignCandidate, "d", "C-KO", (0.0,), 0, ("B",))
        self.assert_error_code("E-SCHEMA-001", DesignCandidate, "d", "C-KO", (0.0,), 1, ())
        self.assert_error_code("E-SCHEMA-001", DesignCandidate, "d", "C-KO", (0.0,), 1, ("A", "A"))
        self.assert_error_code(
            "E-SCHEMA-001", DesignCandidate, "d", "C-KO", (0.0,), 1, ("B",), "yes",
        )
        self.assert_error_code(
            "E-NUM-001", DesignCandidate, "d", "C-KO", (0.0,), 1, ("B",), True, -1.0,
        )

    def test_design_candidate_digest_replays_and_changes_with_the_design(self):
        first = one_observation_design(design_id="digest")
        self.assertEqual(first.digest, one_observation_design(design_id="digest").digest)
        self.assertNotEqual(first.digest, one_observation_design(design_id="digest", panel=("A",)).digest)
        self.assertEqual(len(first.digest), 64)
        with self.assertRaises(FrozenInstanceError):
            first.arm = "A-KO"  # type: ignore[misc]
        json.dumps(first.to_dict())

    def test_design_grid_enumerates_the_axis_product(self):
        grid = design_grid(
            arms=("C-KO", "A-KO"),
            time_grids=((0.0,), (0.0, 4.0)),
            replicates=(1, 2),
            panels=(("B",), ("A", "B")),
            include_control=(True, False),
            design_prefix="u",
        )
        self.assertEqual(len(grid), 2 * 2 * 2 * 2 * 2)
        self.assertEqual(len({item.design_id for item in grid}), len(grid))
        self.assertTrue(all(item.design_id.startswith("u_") for item in grid))
        self.assertTrue(all(item.cost > 0.0 for item in grid))

    def test_design_grid_rejects_an_oversized_product(self):
        self.assert_error_code(
            "E-CAP-001",
            design_grid,
            arms=tuple(f"arm-{index}" for index in range(40)),
            time_grids=((0.0,), (0.0, 4.0), (0.0, 12.0)),
            replicates=(1, 2),
            panels=(("A",), ("B",), ("C",)),
            include_control=(True, False),
        )


# ---------------------------------------------------------------------------
# Nested Monte Carlo estimator


class EstimatorTests(ContractAssertions):
    def test_identical_models_have_zero_estimated_gain(self):
        design = one_observation_design()
        models = (constant_mechanism("I1", 0.3), constant_mechanism("I2", 0.3))
        self.assertEqual(exact_design_information_gain(models, design), 0.0)
        score = estimate_expected_information_gain(models, design, small_config())
        self.assertIsInstance(score, DesignScore)
        self.assertEqual(score.status, DesignStatus.NOT_DISCRIMINATING)
        self.assertEqual(score.test_status, cw.TestStatus.NOT_TESTABLE)
        self.assertTrue(score.nondiscriminating)
        self.assertAlmostEqual(score.expected_information_gain, 0.0, places=9)
        self.assertAlmostEqual(score.standard_error, 0.0, places=12)
        self.assertAlmostEqual(score.diagnostics["raw_eig_estimate_nats"], 0.0, places=9)
        self.assertEqual(score.upper_bound_nats, PYTHON_LOG2)

    def test_disjoint_models_approach_the_model_entropy(self):
        epsilon = 1e-6
        models = (constant_mechanism("D1", epsilon), constant_mechanism("D2", 1.0 - epsilon))
        design = one_observation_design()
        entropy = -epsilon * math.log(epsilon) - (1 - epsilon) * math.log(1 - epsilon)
        score = estimate_expected_information_gain(
            models, design, small_config(outer_samples=8192, inner_samples_per_mechanism=16),
        )
        self.assertEqual(score.status, DesignStatus.DISCRIMINATIVE)
        self.assertAlmostEqual(
            score.expected_information_gain, PYTHON_LOG2 - entropy, delta=0.02,
        )
        self.assertLessEqual(score.ci_high, PYTHON_LOG2 + 1e-9)

    def test_analytic_bernoulli_estimator_tolerance_with_interval(self):
        models = analytic_bernoulli_models()
        design = one_observation_design()
        exact = exact_design_information_gain(models, design)
        score = estimate_expected_information_gain(
            models, design,
            small_config(outer_samples=8192, inner_samples_per_mechanism=16),
        )
        self.assertEqual(score.status, DesignStatus.DISCRIMINATIVE)
        self.assertTrue(score.converged)
        self.assertAlmostEqual(score.expected_information_gain, exact, delta=0.02)
        self.assertLessEqual(score.standard_error, 0.02)
        self.assertGreaterEqual(score.ci_low, 0.0)
        self.assertLessEqual(score.ci_high, PYTHON_LOG2)
        self.assertLessEqual(score.ci_low, score.expected_information_gain)
        self.assertGreaterEqual(score.ci_high, score.expected_information_gain)

    def test_gaussian_estimator_matches_the_quadrature_reference(self):
        models = gaussian_location_models()
        design = one_observation_design()
        exact = gaussian_location_mutual_information([-1.0, 1.0], 1.0)
        score = estimate_expected_information_gain(
            models, design,
            small_config(outer_samples=4096, inner_samples_per_mechanism=8),
        )
        self.assertEqual(score.status, DesignStatus.DISCRIMINATIVE)
        self.assertAlmostEqual(score.expected_information_gain, exact, delta=0.03)
        self.assertGreater(score.expected_information_gain, 0.0)
        self.assertLessEqual(score.expected_information_gain, PYTHON_LOG2)

    def test_synthetic_m1_m2_estimator_matches_exact_enumeration(self):
        models = synthetic_feedback_models()
        designs = {item.design_id: item for item in synthetic_design_grid()}
        design = designs["u_cko_dense_b"]
        exact = synthetic_exact_information_gain(design, models=models)
        score = estimate_expected_information_gain(
            models, design,
            DesignSearchConfig(
                seed=DEFAULT_SEED, outer_samples=2048, inner_samples_per_mechanism=256,
                bootstrap_resamples=200, convergence_stderr_nats=0.02,
            ),
        )
        self.assertEqual(score.status, DesignStatus.DISCRIMINATIVE)
        self.assertTrue(score.converged)
        tolerance = max(0.02, 3.0 * float(score.standard_error))
        self.assertAlmostEqual(score.expected_information_gain, exact, delta=tolerance)
        self.assertLessEqual(score.ci_high, PYTHON_LOG2)

    def test_exact_estimator_mode_matches_the_exact_helper(self):
        models = synthetic_feedback_models()
        designs = {item.design_id: item for item in synthetic_design_grid()}
        config = DesignSearchConfig(seed=DEFAULT_SEED, estimator="exact_discrete")
        for design_id in ("u_cko_dense_b", "u_cko_b_panel", "u_cko_panel_ac"):
            design = designs[design_id]
            score = estimate_expected_information_gain(models, design, config)
            exact = synthetic_exact_information_gain(design, models=models)
            self.assertEqual(score.expected_information_gain, exact)
            self.assertEqual(score.standard_error, 0.0)
            self.assertEqual(score.ci_low, exact)
            self.assertEqual(score.ci_high, exact)
            self.assertTrue(score.converged)

    def test_prior_sensitivity_changes_discrimination(self):
        designs = {item.design_id: item for item in synthetic_design_grid()}
        design = designs["u_cko_dense_b"]
        informative = synthetic_feedback_models()
        collapsed = synthetic_feedback_models(parameter_support=(0.0,))
        sharp = synthetic_feedback_models(parameter_support=(1.0,))
        informative_gain = synthetic_exact_information_gain(design, models=informative)
        collapsed_gain = synthetic_exact_information_gain(design, models=collapsed)
        sharp_gain = synthetic_exact_information_gain(design, models=sharp)
        self.assertGreater(informative_gain, 0.2)
        self.assertGreater(sharp_gain, 0.0)
        self.assertEqual(collapsed_gain, 0.0)
        collapsed_score = estimate_expected_information_gain(collapsed, design, small_config())
        self.assertEqual(collapsed_score.status, DesignStatus.NOT_DISCRIMINATING)
        self.assertAlmostEqual(collapsed_score.expected_information_gain, 0.0, places=9)

    def test_cost_constraint_skips_estimation(self):
        design = next(
            item for item in synthetic_design_grid() if item.design_id == "u_cko_over_budget"
        )
        score = estimate_expected_information_gain(
            synthetic_feedback_models(), design, small_config(),
        )
        self.assertFalse(score.feasible)
        self.assertIsNone(score.expected_information_gain)
        self.assertIsNone(score.standard_error)
        self.assertEqual(score.status, DesignStatus.NOT_TESTABLE)
        self.assertEqual(score.test_status, cw.TestStatus.NOT_TESTABLE)
        self.assertFalse(score.nondiscriminating)
        self.assertIn("budget", score.infeasible_reason)
        self.assertFalse(score.diagnostics["evaluated"])
        self.assertGreater(score.cost, score.cost_budget)

    def test_convergence_flag_and_unresolved_status(self):
        design = one_observation_design()
        models = analytic_bernoulli_models()
        unresolved = estimate_expected_information_gain(
            models, design,
            DesignSearchConfig(
                seed=1, outer_samples=32, inner_samples_per_mechanism=8,
                min_outer_samples=1, min_inner_samples_per_mechanism=1,
                convergence_stderr_nats=0.02,
            ),
        )
        self.assertFalse(unresolved.converged)
        self.assertEqual(unresolved.status, DesignStatus.NUMERICALLY_UNRESOLVED)
        self.assertEqual(unresolved.test_status, cw.TestStatus.NUMERICALLY_UNRESOLVED)
        self.assertGreater(unresolved.standard_error, 0.02)

        resolved = estimate_expected_information_gain(
            models, design,
            small_config(outer_samples=8192, inner_samples_per_mechanism=16),
        )
        self.assertTrue(resolved.converged)
        self.assertFalse(resolved.status is DesignStatus.NUMERICALLY_UNRESOLVED)

    def test_doubling_check_reports_outer_inner_sensitivity(self):
        design = one_observation_design()
        models = analytic_bernoulli_models()
        score = estimate_expected_information_gain(
            models, design,
            DesignSearchConfig(
                seed=5, outer_samples=256, inner_samples_per_mechanism=64,
                bootstrap_resamples=50, convergence_stderr_nats=0.05,
                doubling_check=True,
            ),
        )
        self.assertIn("doubling_delta_nats", score.diagnostics)
        self.assertEqual(score.diagnostics["doubled_outer_samples"], 512)
        self.assertEqual(score.diagnostics["doubled_inner_samples_per_mechanism"], 128)
        self.assertGreaterEqual(score.expected_information_gain, 0.0)
        self.assertLessEqual(score.expected_information_gain, PYTHON_LOG2)

    def test_estimator_validation_errors(self):
        design = one_observation_design()
        models = analytic_bernoulli_models()
        self.assert_error_code(
            "E-SCHEMA-001", estimate_expected_information_gain, models[:1], design, None,
        )
        self.assert_error_code(
            "E-SCHEMA-001", estimate_expected_information_gain,
            (constant_mechanism("M1", 0.2), constant_mechanism("M1", 0.8)), design, None,
        )
        self.assert_error_code(
            "E-SCHEMA-001", estimate_expected_information_gain,
            models, design, DesignSearchConfig(mechanism_weights=(0.5,)),
        )
        self.assert_error_code(
            "E-NUM-001", estimate_expected_information_gain,
            models, design, DesignSearchConfig(mechanism_weights=(0.5, 0.6)),
        )
        self.assert_error_code(
            "E-SCHEMA-001", estimate_expected_information_gain, models, "not-a-design", None,
        )

    def test_estimates_stay_inside_the_information_bounds(self):
        models = synthetic_feedback_models()
        config = DesignSearchConfig(seed=DEFAULT_SEED, estimator="exact_discrete")
        designs = {item.design_id: item for item in synthetic_design_grid()}
        for design_id in (
            "u_cko_dense_b", "u_cko_dense_b_rep2", "u_cko_b_panel", "u_cko_abc_panel",
            "u_cko_late_b", "u_cko_panel_ac", "u_cko_baseline",
        ):
            score = estimate_expected_information_gain(models, designs[design_id], config)
            self.assertGreaterEqual(score.expected_information_gain, 0.0, design_id)
            self.assertLessEqual(score.expected_information_gain, PYTHON_LOG2, design_id)
            self.assertLessEqual(score.ci_high, PYTHON_LOG2 + 1e-12, design_id)

    def test_three_mechanism_prior_weights_change_the_upper_bound(self):
        models = (
            constant_mechanism("M1", 0.1),
            constant_mechanism("M2", 0.5),
            constant_mechanism("M3", 0.9),
        )
        weights = (0.5, 0.25, 0.25)
        expected_entropy = -math.fsum(weight * math.log(weight) for weight in weights)
        score = estimate_expected_information_gain(
            models, one_observation_design(),
            DesignSearchConfig(
                seed=2, estimator="exact_discrete", mechanism_weights=weights,
            ),
        )
        self.assertAlmostEqual(score.upper_bound_nats, expected_entropy, places=12)
        self.assertAlmostEqual(
            math.fsum(score.mechanism_weights.values()), 1.0, places=12,
        )
        self.assertEqual(set(score.mechanism_weights), {"M1", "M2", "M3"})
        self.assertLessEqual(score.expected_information_gain, expected_entropy)

    def test_deterministic_replay_and_design_specific_streams(self):
        models = synthetic_feedback_models()
        designs = {item.design_id: item for item in synthetic_design_grid()}
        design = designs["u_cko_dense_b"]
        other = designs["u_cko_late_b"]
        config = small_config()
        first = estimate_expected_information_gain(models, design, config)
        second = estimate_expected_information_gain(models, design, config)
        self.assertEqual(first.expected_information_gain, second.expected_information_gain)
        self.assertEqual(dict(first.diagnostics), dict(second.diagnostics))
        self.assertEqual(
            first.diagnostics["seed_entropy"], second.diagnostics["seed_entropy"],
        )
        other_score = estimate_expected_information_gain(models, other, config)
        self.assertNotEqual(
            first.diagnostics["seed_entropy"], other_score.diagnostics["seed_entropy"],
        )
        self.assertEqual(first.diagnostics["random_seed_policy"]["algorithm"], "PCG64")

        different_seed = estimate_expected_information_gain(
            models, design, small_config(seed=DEFAULT_SEED + 1),
        )
        self.assertNotEqual(
            first.diagnostics["raw_eig_estimate_nats"],
            different_seed.diagnostics["raw_eig_estimate_nats"],
        )


# ---------------------------------------------------------------------------
# Cost-constrained search and report


class SearchReportTests(ContractAssertions):
    @classmethod
    def setUpClass(cls):
        cls.models = synthetic_feedback_models()
        cls.design_grid = synthetic_design_grid()
        cls.config = DesignSearchConfig(
            seed=DEFAULT_SEED,
            outer_samples=512,
            inner_samples_per_mechanism=128,
            bootstrap_resamples=100,
            convergence_stderr_nats=0.06,
        )
        cls.report = search_designs(cls.models, cls.design_grid, cls.config)

    def test_report_ranks_discriminative_designs_above_negative_controls(self):
        report = self.report
        self.assertIsInstance(report, DesignReport)
        self.assertEqual(report.status, DesignStatus.DISCRIMINATIVE)
        self.assertEqual(report.n_candidates, len(self.design_grid))
        self.assertEqual(report.n_feasible, len(self.design_grid) - 1)
        self.assertEqual(report.best_design.design.design_id, "u_cko_replicated")
        self.assertEqual(report.ranked[0].rank, 0)
        self.assertEqual([score.rank for score in report.ranked], list(range(len(report.ranked))))
        discriminative = [score for score in report.ranked if score.is_discriminative]
        nondiscriminating = [score for score in report.ranked if score.nondiscriminating]
        self.assertEqual(len(discriminative) + len(nondiscriminating), len(report.ranked))
        self.assertEqual(
            [score.design.design_id for score in report.ranked[:len(discriminative)]],
            [score.design.design_id for score in discriminative],
        )
        zero_gain_ids = {
            "u_cko_single_b", "u_cko_baseline", "u_vehicle_only",
            "u_cko_panel_ac", "u_cko_panel_ab", "u_bdrug",
        }
        self.assertEqual(
            {score.design.design_id for score in nondiscriminating}, zero_gain_ids,
        )
        for score in nondiscriminating:
            self.assertEqual(score.status, DesignStatus.NOT_DISCRIMINATING)
            self.assertAlmostEqual(score.expected_information_gain, 0.0, places=9)

    def test_negative_controls_are_reported_separately(self):
        report = self.report
        self.assertEqual(len(report.negative_controls), 6)
        self.assertEqual(
            {score.design.design_id for score in report.negative_controls},
            {score.design.design_id for score in report.ranked if score.nondiscriminating},
        )
        self.assertEqual(report.n_nondiscriminating, 6)
        for score in report.negative_controls:
            self.assertTrue(score.feasible)
            self.assertLessEqual(score.cost, score.cost_budget)

    def test_infeasible_designs_are_separated_with_a_reason(self):
        report = self.report
        self.assertEqual(len(report.infeasible), 1)
        infeasible = report.infeasible[0]
        self.assertEqual(infeasible.design.design_id, "u_cko_over_budget")
        self.assertFalse(infeasible.feasible)
        self.assertEqual(infeasible.status, DesignStatus.NOT_TESTABLE)
        self.assertIn("budget", infeasible.infeasible_reason)
        self.assertNotIn(infeasible.design.design_id, report.ranked_ids())
        self.assertTrue(all(score.cost <= self.config.cost_budget for score in report.ranked))

    def test_tie_rule_breaks_equal_eig_on_cost(self):
        designs = {item.design_id: item for item in synthetic_design_grid()}
        candidates = (designs["u_cko_b_panel"], designs["u_cko_abc_panel"])
        report = search_designs(
            self.models, candidates, DesignSearchConfig(seed=1, estimator="exact_discrete"),
        )
        self.assertEqual(len(report.tie_groups), 1)
        self.assertEqual(report.tie_groups[0], ("u_cko_b_panel", "u_cko_abc_panel"))
        self.assertEqual(report.ranked_ids(), ("u_cko_b_panel", "u_cko_abc_panel"))
        self.assertAlmostEqual(
            report.ranked[0].expected_information_gain,
            report.ranked[1].expected_information_gain,
            places=13,
        )
        self.assertLess(report.ranked[0].cost, report.ranked[1].cost)
        self.assertEqual(report.ranked[0].rank, 0)
        self.assertEqual(report.ranked[1].rank, 1)

    def test_report_assumptions_and_closed_claims(self):
        report = self.report
        assumptions = report.assumptions
        self.assertEqual(assumptions["scope"], "synthetic_active_design_simulation_only")
        for flag in (
            "real_experiment_executed", "real_measured_data_used",
            "model_fitting_executed", "network_used", "device_connected",
        ):
            self.assertIs(assumptions[flag], False, msg=flag)
        self.assertEqual(assumptions["estimator"], "nested_monte_carlo")
        self.assertEqual(assumptions["seed"], DEFAULT_SEED)
        self.assertIn("real_experiment_execution", assumptions["disabled_claims"])
        self.assertEqual(set(DISABLED_CLAIMS), set(assumptions["disabled_claims"]))
        self.assertIn("M1", assumptions["parameter_prior_summary"])
        self.assertIn("M2", assumptions["observation_summary"])
        self.assertAlmostEqual(assumptions["upper_bound_nats"], PYTHON_LOG2)
        self.assertEqual(report.schema_version, DESIGN_SCHEMA_VERSION)
        self.assertEqual(set(report.mechanism_digests), {"M1", "M2"})

    def test_report_serialization_and_digest(self):
        report = self.report
        payload = report.to_dict()
        json.loads(json.dumps(payload))
        self.assertEqual(len(report.digest), 64)
        self.assertEqual(report.digest, report.digest)
        self.assertEqual(payload["schema_version"], DESIGN_SCHEMA_VERSION)
        self.assertEqual(payload["best_design"], "u_cko_replicated")
        self.assertEqual(payload["status"], "DISCRIMINATIVE")
        self.assertIn("assumptions", payload)
        for score in report.scores:
            json.dumps(score.to_dict())
        self.assertEqual(
            search_designs(self.models, self.design_grid, self.config).digest, report.digest,
        )

    def test_seed_changes_estimates_but_not_the_candidate_set(self):
        other = search_designs(
            self.models, self.design_grid, small_config(
                seed=DEFAULT_SEED + 1, outer_samples=512,
                inner_samples_per_mechanism=128, bootstrap_resamples=100,
                convergence_stderr_nats=0.06,
            ),
        )
        self.assertEqual(
            {score.design.design_id for score in self.report.scores},
            {score.design.design_id for score in other.scores},
        )
        self.assertEqual(
            {score.design.design_id for score in self.report.ranked if score.nondiscriminating},
            {score.design.design_id for score in other.ranked if score.nondiscriminating},
        )
        first_gains = {
            score.design.design_id: score.expected_information_gain
            for score in self.report.ranked
        }
        second_gains = {
            score.design.design_id: score.expected_information_gain
            for score in other.ranked
        }
        self.assertNotEqual(first_gains, second_gains)
        self.assertNotEqual(self.report.digest, other.digest)

    def test_search_validation_errors(self):
        self.assert_error_code(
            "E-SCHEMA-001", search_designs, self.models, (), self.config,
        )
        self.assert_error_code(
            "E-SCHEMA-001", search_designs, self.models,
            (one_observation_design("same"), one_observation_design("same")), self.config,
        )
        self.assert_error_code(
            "E-SCHEMA-001", search_designs, self.models, ("not-a-design",), self.config,
        )
        oversized = tuple(
            one_observation_design(f"d{index}") for index in range(MAX_CANDIDATE_DESIGNS + 1)
        )
        self.assert_error_code(
            "E-CAP-001", search_designs, self.models, oversized, self.config,
        )

    def test_search_does_not_mutate_candidates_or_models(self):
        digests = tuple(item.digest for item in self.design_grid)
        model_digests = tuple(model.model_digest() for model in self.models)
        report = search_designs(self.models, self.design_grid, self.config)
        self.assertEqual(tuple(item.digest for item in self.design_grid), digests)
        self.assertEqual(tuple(model.model_digest() for model in self.models), model_digests)
        self.assertEqual(len(report.scores), len(self.design_grid))

    def test_no_real_execution_surface(self):
        import cytoweave.stage_i_design as design_module

        source = Path(design_module.__file__).read_text(encoding="utf-8")
        for forbidden in (
            "import requests", "import socket", "import subprocess", "import urllib",
            "from urllib", "os.system", "Popen", "http://", "https://",
        ):
            self.assertNotIn(forbidden, source, msg=forbidden)
        for forbidden_import in (
            "from .backends", "from .observation", "from .inference", "from .data",
        ):
            self.assertNotIn(forbidden_import, source, msg=forbidden_import)
        public = [name for name in DESIGN_EXPORTS if callable(getattr(design_module, name))]
        self.assertNotIn("fit", public)
        self.assertNotIn("fit_model", public)
        self.assertIn("estimate_expected_information_gain", public)
        self.assertIn("search_designs", public)


if __name__ == "__main__":
    unittest.main()
