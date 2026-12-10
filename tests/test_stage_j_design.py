"""Acceptance tests for the Stage J-5 simulation-only active design.

These tests qualify only the *simulation-only* Stage J design machinery:

* the declared design space (arms x grids x panels x replicate counts), the
  abstract cost model and the authorization/rejection rules of §5;
* the declared synthetic parameter priors and the declared forward surrogate of
  the J-M0..J-M3 candidates;
* the reused Stage I nested Monte Carlo EIG estimator, including the tractable
  Gaussian-location reference case, the Monte Carlo standard error/interval and
  the convergence/zero-gain classification;
* the ranked report, the EIG-vs-cost Pareto frontier, tie groups, over-budget
  designs and the zero-gain negative controls;
* the efficacy and prior-width sensitivity ledger and the ranking stability;
* the §5 provenance flags: no real execution, no network, no device, no claim.

They make no real-data, mechanism-recovery, admission or causal claim and never
touch a network, a device or a real experimental interface.
"""

from __future__ import annotations

import ast
import math
import time
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path
from unittest import mock

import numpy as np

from cytoweave.errors import ContractError
from cytoweave.stage_i_design import (
    DesignCandidate,
    DesignSearchConfig,
    DesignStatus,
    estimate_expected_information_gain,
)
import cytoweave.stage_j_model as model
import cytoweave.stage_j_design as design


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "src" / "cytoweave" / "stage_j_design.py"
VERIFIER_PATH = ROOT / "tools" / "verify" / "verify_stage_j_design.py"

#: Fast but declared Monte Carlo configuration for the expensive estimator tests.
FAST_CONFIG = dict(
    seed=design.DEFAULT_SEED,
    outer_samples=128,
    inner_samples_per_mechanism=32,
    bootstrap_resamples=50,
    convergence_stderr_nats=0.5,
    cost_budget=design.DEFAULT_COST_BUDGET,
    zero_gain_threshold_nats=design.DEFAULT_ZERO_GAIN_NATS,
    tie_threshold_nats=design.DEFAULT_TIE_NATS,
)


def fast_search_config(**overrides) -> DesignSearchConfig:
    configuration = dict(FAST_CONFIG)
    configuration.update(overrides)
    return DesignSearchConfig(**configuration)


def curated(design_id: str) -> DesignCandidate:
    for candidate in design.curated_design_grid():
        if candidate.design_id == design_id:
            return candidate
    raise AssertionError(f"unknown curated design {design_id!r}")


def collapsed_prior_config(**overrides) -> design.JPriorConfig:
    configuration = dict(
        rate_relative_uncertainty=0.0,
        coefficient_upper={"J-M1": 0.0, "J-M2": 0.0, "J-M3": 0.0},
        efficacy_low={"q_mek": 0.08, "q_erk": 0.10},
        efficacy_high={"q_mek": 0.08, "q_erk": 0.10},
    )
    configuration.update(overrides)
    return design.JPriorConfig(**configuration)


def tiny_report(**overrides):
    candidates = overrides.pop(
        "candidates",
        (
            curated("u_min_rABC_rep1"),
            curated("u_sec_rABC_rep1"),
            curated("u_min_C"),
            curated("u_vehicle_only"),
            curated("u_baseline_only"),
        ),
    )
    configuration = overrides.pop("config", fast_search_config())
    return design.run_synthetic_design_report(
        candidates,
        configuration,
        include_sensitivity=False,
        include_stability=False,
        **overrides,
    )


# ---------------------------------------------------------------------------
# Declared design space and cost model


class DesignSpaceTests(unittest.TestCase):
    def test_declared_arms_grids_panels_and_replicates(self) -> None:
        self.assertEqual(design.DESIGN_ARMS, model.ARM_IDS)
        self.assertEqual(len(design.DESIGN_ARMS), 6)
        self.assertEqual(set(design.DESIGN_GRID_IDS), {"seconds_80", "minutes_12", "baseline_only"})
        for grid_id in ("seconds_80", "minutes_12"):
            declared = model.declared_grid(grid_id)
            self.assertEqual(
                tuple(design.DESIGN_GRIDS[grid_id]), tuple(declared.time_points_s),
            )
        self.assertEqual(tuple(design.DESIGN_GRIDS["baseline_only"]), (0.0,))
        for panel_id, observables in design.DESIGN_PANELS.items():
            self.assertTrue(observables, panel_id)
            self.assertTrue(set(observables) <= set(model.OBSERVABLE_IDS), panel_id)
        self.assertIn(("pEGFR_activity", "pRAF1_S338", "pMEK_activity", "pERK_activity"),
                      [tuple(value) for value in design.DESIGN_PANELS.values()])
        self.assertEqual(tuple(design.DESIGN_REPLICATES), (1, 2, 3))

    def test_design_space_payload_is_frozen_and_complete(self) -> None:
        payload = design.design_space_payload()
        self.assertEqual(payload["schema"], design.DESIGN_SCHEMA)
        self.assertEqual(payload["surrogate"], design.SURROGATE_ID)
        self.assertEqual(len(payload["arms"]), 6)
        self.assertEqual(len(payload["grids"]), 3)
        self.assertEqual(len(payload["panels"]), len(design.DESIGN_PANELS))
        self.assertEqual(payload["budget"], design.DEFAULT_COST_BUDGET)
        self.assertEqual(payload["cost_model"]["schema"], design.COST_SCHEMA)
        self.assertTrue(payload["baseline_only_grid_is_negative_control"])
        self.assertIn("mek_inhibitor", payload["intervention_classes"])
        self.assertIn("erk_inhibitor", payload["intervention_classes"])

    def test_curated_grid_has_unique_ids_and_declared_axes(self) -> None:
        grid = design.curated_design_grid()
        identifiers = [candidate.design_id for candidate in grid]
        self.assertEqual(len(identifiers), len(set(identifiers)))
        self.assertGreaterEqual(len(grid), 12)
        authorized = [candidate for candidate in grid if not design.authorize_design(candidate)]
        rejected = [candidate for candidate in grid if design.authorize_design(candidate)]
        self.assertEqual(len(authorized), len(grid) - 4)
        self.assertEqual(len(rejected), 4)
        for candidate in authorized:
            self.assertIn(candidate.arm, design.DESIGN_ARMS)
            self.assertIn(tuple(candidate.panel), [tuple(p) for p in design.DESIGN_PANELS.values()])
            self.assertIn(tuple(candidate.time_points),
                          [tuple(t) for t in design.DESIGN_GRIDS.values()])
            self.assertIn(candidate.replicates, design.DESIGN_REPLICATES)

    def test_j_design_builds_declared_axes_with_matched_control(self) -> None:
        candidate = design.j_design(
            "u_test", arm="egf_20", grid_id="minutes_12", panel_id="rABC",
        )
        self.assertEqual(candidate.arm, "egf_20")
        self.assertTrue(candidate.include_control)
        self.assertEqual(candidate.arms, ("vehicle", "egf_20"))
        self.assertEqual(candidate.time_points, model.declared_grid("minutes_12").time_points_s)
        self.assertEqual(candidate.panel, design.DESIGN_PANELS["rABC"])
        vehicle = design.j_design(
            "u_vehicle", arm="vehicle", grid_id="minutes_12", panel_id="rABC",
        )
        self.assertFalse(vehicle.include_control)
        self.assertEqual(vehicle.arms, ("vehicle",))

    def test_j_design_rejects_undeclared_axes(self) -> None:
        for kwargs in (
            dict(arm="egf_100", grid_id="minutes_12", panel_id="rABC"),
            dict(arm="egf_20", grid_id="hours_1", panel_id="rABC"),
            dict(arm="egf_20", grid_id="minutes_12", panel_id="rABCXYZ"),
            dict(arm="egf_20", grid_id="minutes_12", panel_id="rABC", replicates=7),
        ):
            with self.assertRaises(ContractError):
                design.j_design("u_bad", **kwargs)
        with self.assertRaises(ContractError):
            design.j_design(
                "u_bad", arm="egf_20", grid_id="minutes_12", panel_id="rABC",
                include_control=False,
            )

    def test_authorization_reports_explicit_reasons(self) -> None:
        grid = {candidate.design_id: candidate for candidate in design.curated_design_grid()}
        expected = {
            "u_unregistered_arm": "not one of the declared Stage J arms",
            "u_missing_control": "matched vehicle control",
            "u_unregistered_panel": "not one of the declared panels",
            "u_unregistered_grid": "not one of the declared grids",
        }
        for design_id, marker in expected.items():
            reasons = design.authorize_design(grid[design_id])
            self.assertTrue(reasons, design_id)
            self.assertIn(marker, " ".join(reasons))
        for candidate in design.curated_design_grid():
            if candidate.design_id not in expected:
                self.assertEqual(design.authorize_design(candidate), (), candidate.design_id)

    def test_design_grid_enumeration_is_bounded(self) -> None:
        with self.assertRaises(ContractError):
            design.j_design_grid()
        grid = design.j_design_grid(
            arms=("egf_20",),
            grid_ids=("seconds_80",),
            panel_ids=("rABC",),
            replicates=(1,),
        )
        self.assertEqual(len(grid), 1)
        self.assertEqual(design.authorize_design(grid[0]), ())
        with self.assertRaises(ContractError):
            design.j_design_grid(arms=("not_an_arm",), grid_ids=("minutes_12",),
                                 panel_ids=("rABC",), replicates=(1,))


class CostModelTests(unittest.TestCase):
    def test_cost_breakdown_matches_the_declared_formula(self) -> None:
        candidate = curated("u_min_rABC_rep1")
        breakdown = design.j_design_cost(candidate)
        expected_units = candidate.n_samples * candidate.n_channels
        expected_hours = len(candidate.arms) * max(candidate.time_points) / 3600.0
        self.assertEqual(breakdown.readout_units, expected_units)
        self.assertEqual(breakdown.sample_count, candidate.n_samples)
        self.assertAlmostEqual(breakdown.readout_cost, 0.5 * expected_units)
        self.assertAlmostEqual(breakdown.sample_cost, 1.0 * candidate.n_samples)
        self.assertAlmostEqual(breakdown.instrument_hours, expected_hours)
        self.assertAlmostEqual(
            breakdown.instrument_time_cost, 30.0 * expected_hours,
        )
        self.assertAlmostEqual(breakdown.total, candidate.cost)
        self.assertTrue(breakdown.feasible)
        self.assertEqual(breakdown.schema_version, design.COST_SCHEMA)

    def test_cost_is_monotone_in_replicates_and_channels(self) -> None:
        one = design.j_design_cost(curated("u_min_rABC_rep1")).total
        two = design.j_design_cost(curated("u_min_rABC_rep2")).total
        three = design.j_design_cost(curated("u_min_rABC_rep3")).total
        self.assertLess(one, two)
        self.assertLess(two, three)
        sparse = design.j_design_cost(curated("u_min_C")).total
        dense = design.j_design_cost(curated("u_min_ABC")).total
        self.assertLess(sparse, dense)

    def test_budget_boundary_and_over_budget_designs(self) -> None:
        boundary = curated("u_min_rABC_rep2")
        self.assertAlmostEqual(boundary.cost, design.DEFAULT_COST_BUDGET)
        self.assertTrue(design.j_design_cost(boundary).feasible)
        over = curated("u_min_rABC_rep3")
        self.assertFalse(design.j_design_cost(over).feasible)
        seconds_over = curated("u_sec_rABC_rep2")
        self.assertFalse(design.j_design_cost(seconds_over).feasible)
        restricted = curated("u_min_rABC_rep1")
        self.assertFalse(design.j_design_cost(restricted, budget=10.0).feasible)

    def test_cost_breakdown_is_frozen_and_digestable(self) -> None:
        breakdown = design.j_design_cost(curated("u_min_rABC_rep1"))
        with self.assertRaises(FrozenInstanceError):
            breakdown.total = 1.0  # type: ignore[misc]
        self.assertEqual(len(breakdown.digest), 64)
        self.assertEqual(breakdown.to_dict()["total"], breakdown.total)


# ---------------------------------------------------------------------------
# Declared priors and forward surrogate


class PriorConfigTests(unittest.TestCase):
    def test_default_marginals_cover_every_required_parameter(self) -> None:
        configuration = design.JPriorConfig()
        for mechanism_id in model.CANDIDATE_IDS:
            prior = configuration.prior_for(mechanism_id)
            required = set(design._required_parameter_names(mechanism_id))
            self.assertEqual(set(prior.names), required, mechanism_id)
            names = prior.names
            for rate in model.SHARED_KINETIC_PARAMETERS:
                marginal = next(item for item in prior.marginals if item.name == rate)
                definition = model.PARAMETER_DEFINITION_MAP[rate]
                self.assertEqual(marginal.kind, "uniform")
                self.assertGreaterEqual(marginal.low, definition.lower)
                self.assertLessEqual(marginal.high, definition.upper)
                self.assertLessEqual(marginal.low, definition.truth)
                self.assertGreaterEqual(marginal.high, definition.truth)
            for name in ("ec50_nM", "hill"):
                marginal = next(item for item in prior.marginals if item.name == name)
                self.assertEqual(marginal.kind, "fixed")
                self.assertEqual(marginal.value, model.PARAMETER_DEFINITION_MAP[name].truth)
            for name in ("q_mek", "q_erk"):
                marginal = next(item for item in prior.marginals if item.name == name)
                self.assertEqual(marginal.kind, "uniform")
            coefficients = model.MECHANISM_PARAMETER_NAMES[mechanism_id]
            for coefficient in coefficients:
                marginal = next(item for item in prior.marginals if item.name == coefficient)
                self.assertEqual(marginal.kind, "uniform")
                self.assertEqual(marginal.low, 0.0)
                self.assertEqual(marginal.high, configuration.coefficient_upper[mechanism_id])

    def test_collapsed_priors_are_all_fixed(self) -> None:
        configuration = collapsed_prior_config()
        for mechanism_id in model.CANDIDATE_IDS:
            prior = configuration.prior_for(mechanism_id)
            self.assertTrue(all(marginal.kind == "fixed" for marginal in prior.marginals))

    def test_prior_configuration_validation(self) -> None:
        with self.assertRaises(ContractError):
            design.JPriorConfig(rate_relative_uncertainty=1.0)
        with self.assertRaises(ContractError):
            design.JPriorConfig(coefficient_upper={"J-M1": 1.0})
        with self.assertRaises(ContractError):
            design.JPriorConfig(efficacy_low={"q_mek": 0.2, "q_erk": 0.1})
        with self.assertRaises(ContractError):
            design.JPriorConfig(fixed_parameters={"ec50_nM": 1.5})

    def test_prior_scaling_and_efficacy_probes(self) -> None:
        configuration = design.JPriorConfig()
        scaled = configuration.with_prior_scale(2.0)
        self.assertAlmostEqual(
            scaled.rate_relative_uncertainty, 2.0 * configuration.rate_relative_uncertainty,
        )
        self.assertAlmostEqual(scaled.coefficient_upper["J-M1"], 2.0 * configuration.coefficient_upper["J-M1"])
        alternative = configuration.alternative_efficacy()
        self.assertLess(float(alternative.efficacy_high["q_mek"]),
                        float(configuration.efficacy_high["q_mek"]))
        rebound = configuration.with_efficacy_bounds(q_mek=(0.05, 0.09), q_erk=(0.06, 0.11))
        self.assertAlmostEqual(float(rebound.efficacy_low["q_mek"]), 0.05)
        with self.assertRaises(ContractError):
            configuration.with_prior_scale(0.0)
        with self.assertRaises(ContractError):
            configuration.with_efficacy_bounds(q_mek=(0.2, 0.1), q_erk=(0.06, 0.11))

    def test_prior_config_serialization_is_declared(self) -> None:
        payload = design.JPriorConfig().to_dict()
        self.assertEqual(payload["source"], "declared_synthetic_prior")
        self.assertFalse(payload["posterior_updated"])
        self.assertEqual(payload["rate_parameters"], list(model.SHARED_KINETIC_PARAMETERS))
        self.assertEqual(set(payload["efficacy_low"]), {"q_mek", "q_erk"})


class SurrogateTests(unittest.TestCase):
    def test_mechanism_models_are_declared_and_typed(self) -> None:
        models = design.j_mechanism_models()
        self.assertEqual([item.mechanism_id for item in models], list(model.CANDIDATE_IDS))
        for item in models:
            self.assertEqual(item.observation_model.prediction_kind, "mean")
            self.assertAlmostEqual(item.observation_model.sigma, model.OBSERVATION_SIGMA)
            self.assertIn("surrogate", item.label)
            self.assertEqual(len(item.model_digest()), 64)

    def test_predictions_are_finite_and_deterministic(self) -> None:
        models = design.j_mechanism_models()
        candidate = curated("u_min_rABC_rep1")
        generator = np.random.default_rng(0)
        for item in models:
            parameters = item.parameter_prior.sample(generator, 3)
            first = item.predict(parameters, candidate)
            second = item.predict(parameters, candidate)
            self.assertEqual(first.shape, (3, candidate.n_observations))
            self.assertTrue(np.all(np.isfinite(first)))
            np.testing.assert_array_equal(first, second)
            single = item.predict(
                {name: values[0] for name, values in parameters.items()}, candidate,
            )
            self.assertEqual(single.shape, (candidate.n_observations,))

    def test_mechanism_terms_change_the_stimulated_prediction(self) -> None:
        models = {item.mechanism_id: item for item in design.j_mechanism_models()}
        candidate = curated("u_min_rABC_rep1")
        generator = np.random.default_rng(7)
        baseline = models["J-M0"]
        shared = baseline.parameter_prior.sample(generator, 1)
        prediction_zero = baseline.predict(shared, candidate)
        for mechanism_id, coefficient in (("J-M1", "gamma"), ("J-M2", "lambda"), ("J-M3", "delta")):
            prior = models[mechanism_id].parameter_prior
            parameters = {
                name: (np.array([prior.marginals[prior.names.index(coefficient)].high])
                       if name == coefficient else shared[name])
                for name in prior.names
            }
            shifted = models[mechanism_id].predict(parameters, candidate)
            self.assertGreater(float(np.max(np.abs(shifted - prediction_zero))), 1e-3, mechanism_id)

    def test_vehicle_control_predictions_are_mechanism_invariant(self) -> None:
        models = design.j_mechanism_models()
        candidate = curated("u_vehicle_only")
        generator = np.random.default_rng(3)
        reference = models[0]
        shared = reference.parameter_prior.sample(generator, 1)
        base = reference.predict(shared, candidate)
        for item in models[1:]:
            parameters = {}
            for name in item.parameter_prior.names:
                if name in shared:
                    parameters[name] = shared[name]
                else:
                    marginal = item.parameter_prior.marginals[item.parameter_prior.names.index(name)]
                    parameters[name] = np.array([marginal.expected_value])
            shifted = item.predict(parameters, candidate)
            np.testing.assert_allclose(shifted, base, rtol=0.0, atol=1e-12)

    def test_invalid_mechanism_selection_is_rejected(self) -> None:
        with self.assertRaises(ContractError):
            design.j_mechanism_models(mechanism_ids=("J-M1", "J-M1"))
        with self.assertRaises(ContractError):
            design.j_mechanism_models(mechanism_ids=("J-X",))
        with self.assertRaises(ContractError):
            design.j_mechanism_models(priors={"J-M0": design.JPriorConfig().prior_for("J-M0")})


# ---------------------------------------------------------------------------
# Estimator, zero-gain controls and tractable reference


class EstimatorTests(unittest.TestCase):
    def test_tractable_gaussian_reference_matches_closed_form(self) -> None:
        exact = design.tractable_reference_information_gain(
            separation=1.0, prior_std=0.5, sigma=model.OBSERVATION_SIGMA,
        )
        expected = design.gaussian_location_mutual_information(
            (0.0, 1.0), math.hypot(0.5, model.OBSERVATION_SIGMA),
        )
        self.assertAlmostEqual(exact, expected, places=12)
        configuration = DesignSearchConfig(
            seed=design.DEFAULT_SEED,
            outer_samples=4096,
            inner_samples_per_mechanism=256,
            bootstrap_resamples=50,
            convergence_stderr_nats=0.05,
            cost_budget=10.0,
        )
        score = estimate_expected_information_gain(
            design.tractable_reference_models(),
            design.tractable_reference_design(),
            configuration,
        )
        self.assertLessEqual(abs(float(score.expected_information_gain) - exact), 0.03)
        self.assertTrue(score.feasible)
        self.assertGreater(float(score.standard_error), 0.0)
        self.assertLessEqual(float(score.ci_low), float(score.ci_high))

    def test_tractable_reference_rejects_invalid_parameters(self) -> None:
        with self.assertRaises(ContractError):
            design.tractable_reference_information_gain(separation=0.0)
        with self.assertRaises(ContractError):
            design.tractable_reference_models(prior_std=-1.0)

    def test_identical_mechanisms_have_exactly_zero_eig(self) -> None:
        configuration = fast_search_config()
        models = design.j_mechanism_models(prior_config=collapsed_prior_config())
        score = estimate_expected_information_gain(
            models, curated("u_min_rABC_rep1"), configuration,
        )
        self.assertEqual(float(score.expected_information_gain), 0.0)
        self.assertEqual(float(score.standard_error), 0.0)
        self.assertIs(score.status, DesignStatus.NOT_DISCRIMINATING)
        self.assertTrue(score.nondiscriminating)

    def test_near_equivalent_mechanisms_stay_below_the_zero_gain_threshold(self) -> None:
        configuration = fast_search_config()
        configuration = DesignSearchConfig(
            **{**FAST_CONFIG, "zero_gain_threshold_nats": design.DEFAULT_ZERO_GAIN_NATS}
        )
        near = collapsed_prior_config(
            coefficient_upper={"J-M1": 1e-3, "J-M2": 0.0, "J-M3": 0.0},
        )
        models = design.j_mechanism_models(
            prior_config=near, mechanism_ids=("J-M0", "J-M1"),
        )
        score = estimate_expected_information_gain(
            models, curated("u_min_rABC_rep1"), configuration,
        )
        self.assertLessEqual(float(score.expected_information_gain), design.DEFAULT_ZERO_GAIN_NATS)
        self.assertIs(score.status, DesignStatus.NOT_DISCRIMINATING)

    def test_zero_gain_design_schedules_are_not_discriminating(self) -> None:
        configuration = fast_search_config()
        models = design.j_mechanism_models()
        for design_id in ("u_vehicle_only", "u_baseline_only"):
            score = estimate_expected_information_gain(models, curated(design_id), configuration)
            self.assertLessEqual(float(score.expected_information_gain), 1e-9, design_id)
            self.assertIs(score.status, DesignStatus.NOT_DISCRIMINATING, design_id)

    def test_stimulated_full_panel_design_is_informative(self) -> None:
        configuration = DesignSearchConfig(
            **{**FAST_CONFIG, "outer_samples": 256, "convergence_stderr_nats": 0.2},
        )
        score = estimate_expected_information_gain(
            design.j_mechanism_models(), curated("u_min_rABC_rep1"), configuration,
        )
        self.assertGreater(float(score.expected_information_gain), 0.5)
        self.assertGreater(float(score.standard_error), 0.0)
        self.assertLessEqual(float(score.ci_low), float(score.ci_high))
        self.assertTrue(score.converged)
        self.assertIs(score.status, DesignStatus.DISCRIMINATIVE)
        self.assertLessEqual(
            float(score.expected_information_gain), float(score.upper_bound_nats),
        )

    def test_inner_doubling_bias_check_is_available(self) -> None:
        configuration = DesignSearchConfig(
            **{**FAST_CONFIG, "outer_samples": 128, "inner_samples_per_mechanism": 32,
               "doubling_check": True, "convergence_stderr_nats": 0.5},
        )
        score = estimate_expected_information_gain(
            design.j_mechanism_models(), curated("u_min_rABC_rep1"), configuration,
        )
        diagnostics = dict(score.diagnostics)
        self.assertIn("doubling_delta_nats", diagnostics)
        self.assertTrue(math.isfinite(float(diagnostics["doubling_delta_nats"])))
        self.assertEqual(int(diagnostics["doubled_outer_samples"]), 256)
        self.assertEqual(int(diagnostics["doubled_inner_samples_per_mechanism"]), 64)

    def test_exact_estimator_is_rejected_for_the_gaussian_surrogate(self) -> None:
        with self.assertRaises(ContractError):
            design.evaluate_j_design(
                curated("u_min_rABC_rep1"),
                DesignSearchConfig(estimator="exact_discrete"),
            )


# ---------------------------------------------------------------------------
# Report, ranking, Pareto, ties and infeasible designs


class ReportTests(unittest.TestCase):
    def test_tiny_report_flags_claims_and_counts(self) -> None:
        report = tiny_report()
        self.assertIsInstance(report, design.JDesignReport)
        self.assertEqual(report.schema_version, design.DESIGN_SCHEMA)
        self.assertEqual(set(report.flags), set(design.REPORT_FLAG_KEYS))
        self.assertTrue(report.flags["synthetic_surrogate"])
        self.assertTrue(report.flags["declared_synthetic_priors"])
        self.assertFalse(report.flags["fitted_posterior_used"])
        for key in (
            "real_experiment_executed", "real_measured_data_used",
            "real_data_admission_evaluated", "network_used", "device_connected",
            "execution_interface_available", "procurement_interface_available",
            "mechanism_claim",
        ):
            self.assertIs(report.flags[key], False, key)
        self.assertEqual(tuple(report.disabled_claims), design.DISABLED_CLAIMS)
        self.assertEqual(report.n_candidates, 5)
        self.assertEqual(report.n_infeasible, 0)
        self.assertEqual(report.n_rejected, 0)
        self.assertEqual(report.mechanism_ids, tuple(model.CANDIDATE_IDS))
        self.assertEqual(len(report.mechanism_weights), 4)
        self.assertAlmostEqual(math.fsum(report.mechanism_weights.values()), 1.0, places=9)
        self.assertLessEqual(report.upper_bound_nats, math.log(4.0) + 1e-12)
        payload = report.to_dict()
        self.assertEqual(payload["schema_version"], design.DESIGN_SCHEMA)
        self.assertEqual(payload["counts"]["candidates"], 5)
        self.assertEqual(len(payload["ranked"]), len(report.ranked))

    def test_tiny_report_ranks_discriminative_above_negative_controls(self) -> None:
        report = tiny_report()
        self.assertIs(report.status, DesignStatus.DISCRIMINATIVE)
        self.assertIsNotNone(report.best_design)
        assert report.best_design is not None
        self.assertIn(report.best_design.design.design_id, {"u_min_rABC_rep1", "u_sec_rABC_rep1"})
        self.assertEqual(set(report.negative_control_ids()), {"u_vehicle_only", "u_baseline_only"})
        scores = {score.design.design_id: score for score in report.scores}
        self.assertGreater(
            float(scores["u_min_rABC_rep1"].expected_information_gain),
            float(scores["u_vehicle_only"].expected_information_gain),
        )
        self.assertGreater(
            float(scores["u_sec_rABC_rep1"].expected_information_gain),
            float(scores["u_baseline_only"].expected_information_gain),
        )
        for score in report.scores:
            if score.feasible:
                self.assertLessEqual(
                    float(score.expected_information_gain), float(score.upper_bound_nats) + 1e-9,
                )

    def test_tiny_report_deterministic_replay(self) -> None:
        first = tiny_report()
        second = tiny_report()
        self.assertEqual(first.digest, second.digest)
        for left, right in zip(first.scores, second.scores):
            self.assertEqual(left.design.design_id, right.design.design_id)
            self.assertEqual(
                float(left.expected_information_gain), float(right.expected_information_gain),
            )
        self.assertEqual(first.ranked_ids(), second.ranked_ids())

    def test_infeasible_designs_are_reported_not_dropped(self) -> None:
        candidates = (
            curated("u_min_rABC_rep1"),
            curated("u_min_rABC_rep2"),
            curated("u_sec_rABC_rep2"),
            curated("u_min_rABC_rep3"),
        )
        report = design.run_synthetic_design_report(
            candidates, fast_search_config(),
            include_sensitivity=False, include_stability=False,
        )
        infeasible_ids = set(report.infeasible_ids())
        self.assertEqual(infeasible_ids, {"u_sec_rABC_rep2", "u_min_rABC_rep3"})
        scores = {score.design.design_id: score for score in report.scores}
        for design_id in infeasible_ids:
            score = scores[design_id]
            self.assertIs(score.status, DesignStatus.NOT_TESTABLE)
            self.assertFalse(score.feasible)
            self.assertIsNone(score.expected_information_gain)
            self.assertIn("budget", score.infeasible_reason or "")
            self.assertNotIn(design_id, report.ranked_ids())
        self.assertIn("u_min_rABC_rep2", report.ranked_ids())

    def test_rejected_designs_never_enter_the_ranking(self) -> None:
        report = design.run_synthetic_design_report(
            design.curated_design_grid(), fast_search_config(),
            include_sensitivity=False, include_stability=False,
        )
        rejected_ids = set(report.rejected_ids())
        self.assertEqual(
            rejected_ids,
            {"u_unregistered_arm", "u_missing_control",
             "u_unregistered_panel", "u_unregistered_grid"},
        )
        scored_ids = {score.design.design_id for score in report.scores}
        self.assertFalse(rejected_ids & scored_ids)
        for rejection in report.rejected:
            self.assertTrue(rejection.reasons)
            self.assertEqual(
                set(rejection.to_dict()), {"design", "reasons", "reason_count"},
            )
        for design_id in rejected_ids:
            with self.assertRaises(ValueError):
                design.evaluate_j_design(
                    next(candidate for candidate in design.curated_design_grid()
                         if candidate.design_id == design_id),
                    fast_search_config(),
                )

    def test_pareto_frontier_is_non_dominated(self) -> None:
        candidates = (
            curated("u_min_rABC_rep1"),
            curated("u_min_C"),
            curated("u_vehicle_only"),
            curated("u_baseline_only"),
        )
        configuration = DesignSearchConfig(
            **{**FAST_CONFIG, "outer_samples": 256,
               "inner_samples_per_mechanism": 64, "convergence_stderr_nats": 0.2},
        )
        report = design.run_synthetic_design_report(
            candidates, configuration,
            include_sensitivity=False, include_stability=False,
        )
        scores = [score for score in report.scores if score.feasible]
        frontier = set(report.pareto_frontier)
        self.assertIn("u_min_rABC_rep1", frontier)  # highest EIG
        self.assertIn("u_baseline_only", frontier)  # cheapest feasible design
        self.assertNotIn("u_vehicle_only", frontier)  # dominated by the cheaper baseline design
        for candidate in scores:
            if candidate.design.design_id in frontier:
                continue
            dominated = any(
                float(other.expected_information_gain) >= float(candidate.expected_information_gain) - 1e-12
                and float(other.cost) <= float(candidate.cost) + 1e-12
                and (
                    float(other.expected_information_gain) > float(candidate.expected_information_gain) + 1e-12
                    or float(other.cost) < float(candidate.cost) - 1e-12
                )
                for other in scores
            )
            self.assertTrue(dominated, candidate.design.design_id)
        costs = [next(score.cost for score in report.scores
                      if score.design.design_id == design_id)
                 for design_id in report.pareto_frontier]
        self.assertEqual(costs, sorted(costs))

    def test_tie_groups_are_reported_for_equal_gain_designs(self) -> None:
        candidates = (curated("u_baseline_only"), curated("u_vehicle_only"))
        report = design.run_synthetic_design_report(
            candidates, fast_search_config(),
            include_sensitivity=False, include_stability=False,
        )
        self.assertEqual(len(report.tie_groups), 1)
        group = report.tie_groups[0]
        self.assertEqual(set(group), {"u_baseline_only", "u_vehicle_only"})
        # Within a tie group, cheaper designs come first.
        self.assertEqual(group, ("u_baseline_only", "u_vehicle_only"))
        self.assertEqual(report.ranked_ids(), group)

    def test_eig_upper_bound_and_contract_fields(self) -> None:
        report = tiny_report()
        for score in report.scores:
            if not score.feasible:
                continue
            self.assertLessEqual(
                float(score.expected_information_gain), report.upper_bound_nats + 1e-9,
            )
            self.assertIn("estimator", set(score.diagnostics))
            self.assertEqual(score.cost, score.design.cost)
            self.assertEqual(score.cost_budget, design.DEFAULT_COST_BUDGET)

    def test_posterior_source_flags(self) -> None:
        # A fitted-posterior label is only accepted together with injected priors.
        with self.assertRaises(ContractError):
            tiny_report(posterior_source="fitted_posterior_adapter")
        injected = {
            mechanism_id: design.JPriorConfig().prior_for(mechanism_id)
            for mechanism_id in model.CANDIDATE_IDS
        }
        report = tiny_report(posterior_source="fitted_posterior_adapter", priors=injected)
        self.assertTrue(report.flags["fitted_posterior_used"])
        self.assertFalse(report.flags["declared_synthetic_priors"])
        self.assertTrue(report.flags["synthetic_surrogate"])
        self.assertFalse(report.sensitivity["enabled"])
        self.assertEqual(report.prior_config["source"], "fitted_posterior_adapter")
        with self.assertRaises(ContractError):
            tiny_report(posterior_source="unknown_source")
        with self.assertRaises(ContractError):
            tiny_report(priors=injected)

    def test_report_requires_at_least_one_authorized_design(self) -> None:
        rejected = tuple(
            candidate for candidate in design.curated_design_grid()
            if design.authorize_design(candidate)
        )
        with self.assertRaises(ContractError):
            design.run_synthetic_design_report(
                rejected, fast_search_config(),
                include_sensitivity=False, include_stability=False,
            )


# ---------------------------------------------------------------------------
# Sensitivity and stability ledgers


class SensitivityTests(unittest.TestCase):
    def test_efficacy_sensitivity_ledger_records_a_real_shift(self) -> None:
        candidates = (
            curated("u_min_rABC_rep1"),
            curated("u_min_mek_rABC"),
            curated("u_min_erk_rABC"),
        )
        configuration = DesignSearchConfig(
            **{**FAST_CONFIG, "outer_samples": 192,
               "inner_samples_per_mechanism": 64, "convergence_stderr_nats": 0.2},
        )
        report = design.run_synthetic_design_report(
            candidates, configuration,
            include_sensitivity=True, include_stability=False,
            sensitivity_design_ids=(
                "u_min_rABC_rep1", "u_min_mek_rABC", "u_min_erk_rABC",
            ),
        )
        ledger = report.sensitivity
        self.assertTrue(ledger["enabled"])
        self.assertEqual(set(ledger["subset_design_ids"]),
                         {"u_min_rABC_rep1", "u_min_mek_rABC", "u_min_erk_rABC"})
        entries = {entry["design_id"]: entry for entry in ledger["efficacy"]["entries"]}
        self.assertIn("u_min_mek_rABC", entries)
        self.assertLess(entries["u_min_mek_rABC"]["delta_nats"], -0.05)
        self.assertGreater(ledger["efficacy"]["max_abs_delta_nats"], 0.05)
        self.assertFalse(ledger["efficacy"]["alternative_bounds"]["q_mek"][0]
                         == design.JPriorConfig().efficacy_low["q_mek"])

    def test_prior_width_sensitivity_ledger_records_a_shift(self) -> None:
        candidates = (curated("u_min_rABC_rep1"), curated("u_sec_rABC_rep1"),
                      curated("u_min_mek_rABC"))
        configuration = DesignSearchConfig(
            **{**FAST_CONFIG, "outer_samples": 192,
               "inner_samples_per_mechanism": 64, "convergence_stderr_nats": 0.2},
        )
        report = design.run_synthetic_design_report(
            candidates, configuration,
            include_sensitivity=True, include_stability=False,
            sensitivity_design_ids=("u_min_rABC_rep1", "u_sec_rABC_rep1", "u_min_mek_rABC"),
        )
        ledger = report.sensitivity["prior_scale"]
        self.assertEqual(
            [block["scale"] for block in ledger["entries"]],
            [float(scale) for scale in design.SENSITIVITY_PRIOR_SCALES],
        )
        self.assertGreater(ledger["max_abs_delta_nats"], 0.05)
        for block in ledger["entries"]:
            self.assertEqual(len(block["entries"]), 3)
            self.assertIn("max_abs_delta_nats", block)
            self.assertIn("ranking_changed", block)

    def test_sensitivity_ledger_can_be_disabled(self) -> None:
        report = tiny_report()
        self.assertFalse(report.sensitivity["enabled"])

    def test_ranking_stability_ledger(self) -> None:
        report = design.run_synthetic_design_report(
            design.curated_design_grid(), fast_search_config(),
            include_sensitivity=False, include_stability=True,
        )
        stability = report.ranking_stability
        self.assertTrue(stability["enabled"])
        self.assertEqual(stability["seed_b"], int(design.DEFAULT_SEED) + 1)
        self.assertGreaterEqual(stability["top_k_overlap"], 2)
        self.assertGreaterEqual(stability["spearman"], 0.8)
        self.assertLessEqual(stability["spearman"], 1.0)
        self.assertEqual(len(stability["ranked_a"]), len(stability["ranked_b"]))

    def test_ranking_stability_can_be_disabled(self) -> None:
        report = tiny_report()
        self.assertFalse(report.ranking_stability["enabled"])


# ---------------------------------------------------------------------------
# Simulation-only boundary and runtime


class SimulationBoundaryTests(unittest.TestCase):
    def test_module_imports_no_network_or_process_client(self) -> None:
        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        forbidden = {
            "socket", "ssl", "urllib", "http", "requests", "httpx", "ftplib",
            "smtplib", "telnetlib", "xmlrpc", "asyncio", "subprocess",
        }
        self.assertEqual(imported & forbidden, set())
        source = MODULE_PATH.read_text(encoding="utf-8")
        for marker in (
            "PXD003660", "PXD044049", "GSE50107", "ST003260",
            "socket.socket", "urllib.request", "requests.get",
            "subprocess.run", "subprocess.Popen", "os.system",
            "def run_experiment", "def execute_experiment", "def schedule_experiment",
        ):
            self.assertNotIn(marker, source)

    def test_report_flags_keep_the_boundary_closed(self) -> None:
        report = tiny_report()
        forbidden_true = {
            "real_experiment_executed", "real_measured_data_used",
            "real_data_admission_evaluated", "network_used", "device_connected",
            "execution_interface_available", "procurement_interface_available",
            "mechanism_claim",
        }
        for key in forbidden_true:
            self.assertIs(report.flags[key], False)
        assumptions = dict(report.assumptions)
        self.assertFalse(assumptions["real_experiment_executed"])
        self.assertFalse(assumptions["network_used"])
        self.assertFalse(assumptions["device_connected"])
        self.assertFalse(assumptions["fitted_posterior_used"])
        self.assertEqual(assumptions["posterior_source"], "declared_synthetic_prior")
        self.assertTrue(assumptions["surrogate"]["synthetic_surrogate"])

    def test_no_socket_is_created_while_running_a_design(self) -> None:
        with mock.patch("socket.socket", side_effect=AssertionError("network attempted")):
            report = tiny_report()
        self.assertIs(report.status, DesignStatus.DISCRIMINATIVE)

    def test_bounded_runtime(self) -> None:
        started = time.perf_counter()
        report = tiny_report()
        elapsed = time.perf_counter() - started
        self.assertLess(elapsed, 30.0)
        self.assertGreater(report.n_candidates, 0)

    def test_verifier_and_module_files_exist(self) -> None:
        self.assertTrue(MODULE_PATH.is_file())
        self.assertTrue(VERIFIER_PATH.is_file())


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
