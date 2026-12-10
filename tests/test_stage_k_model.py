"""Stage K-3 incomplete EGFR network, relative observation model and benchmark.

The tests pin the properties K-3 must guarantee:

* the declared incomplete effective-pool network, its shared activation/
  deactivation rates, the pY site-to-pool map and the registered gauge
  references are consistent and every state trajectory stays in ``[0, 1]``;
* candidates ``K-M0``..``K-M7`` differ only in their declared structural terms
  and zeroing the mechanism coefficients reduces each structure exactly to its
  declared parent (``K-M6 -> K-M5 -> K-M0``);
* the relative observation model fixes the untreated origin to zero, keeps the
  declared ``z -> c*z, beta -> beta/c`` gauge equivalence exact and never
  imputes a missing or censored row;
* the frozen validation edge table covers E01-E09 with the required signs,
  Reactome identifiers, PMIDs, species/compartment/evidence context and scoring
  roles, and the hidden E05 truth is masked from the training view and loadable
  only through a matching evaluation lock;
* the deterministic synthetic benchmark recovers a hidden-feedback truth, does
  not force a claim on no-feedback, reverse-direction or wrong-sign controls and
  refuses the observation-equivalent members;
* the committed ``tests/fixtures/stage_k_network`` fixture is byte-deterministic,
  self-authored CC0, contains no real data and no network-derived material.

All negative fixture cases operate on throw-away copies of the committed
fixture; the committed bytes are never modified.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.special import log_ndtr, ndtr

from cytoweave.errors import ContractError
import cytoweave.stage_k_model as model


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "stage_k_network"
MODULE_PATH = ROOT / "src" / "cytoweave" / "stage_k_model.py"

#: Pinned digests of the committed self-authored fixture.  A deliberate
#: regeneration must update these pins in the same change; a mismatch is a hard
#: failure, never a silent acceptance.
PINNED_DIGESTS = {
    "README.md": "15ad3e7811599f49b865b1cc302d407a667d8202160a26d8ba28fe0258a7307d",
    "manifest.json": "eb1a0566e6a4015fa5884a9bbabc9d3de5ce98a34b0da727de50b4ca24acc842",
    "network.json": "c5a87b936f8d0943c4c6329b836f0892dde159f9303970ac5aa15f3ba7d434d8",
    "observations.tsv": "2ff8c075cb0efc0ccec5d015a9a57164b218b71ee1f0d9e69e41ced56ddcc10a",
    "samples.tsv": "26004f9c848cf9ce99d2a7bfefc2c861d6270a233a0729e77e9d8b8f9ff53e43",
    "training_view.json": "39b71c238ace1f4d0251105176bb92880e8e925dd21e4a1647074bba0d0a1b92",
    "validation_edges.tsv": "61d32031dd77e200470066db2e8e2a093df2dce4e4ea848b7c0db794790c00bf",
}

#: Pinned declared counts of the committed fixture.
PINNED_COUNTS = {
    "files": 7,
    "samples": 30,
    "untreated_samples": 6,
    "treated_samples": 24,
    "observation_rows": 1248,
    "observed_rows": 1123,
    "left_censored_rows": 28,
    "right_censored_rows": 41,
    "missing_rows": 56,
    "benchmarks": 6,
    "controls": 2,
    "negative_controls": 2,
    "edges": 9,
    "edge_records": 12,
    "skeleton_edges": 4,
    "public_edges": 8,
    "hidden_edges": 1,
    "competitor_edges": 2,
    "candidates": 8,
    "structures": 9,
    "k_m7_structures": 2,
    "pools": 11,
    "sites": 9,
    "required_sites": 5,
    "conditionally_required_sites": 3,
    "auxiliary_sites": 1,
    "parameters": 32,
    "shared_kinetic_parameters": 22,
    "input_parameters": 2,
    "mechanism_parameters": 8,
}

#: Required public evidence identifiers of the frozen validation edge table.
REQUIRED_REACTOME_IDS = frozenset(
    {
        "R-HSA-179812", "R-HSA-177938", "R-HSA-5673001", "R-HSA-5675194",
        "R-HSA-5674499", "R-HSA-182971", "R-HSA-180292",
    }
)
REQUIRED_PMIDS = frozenset(
    {"15664191", "8816480", "8626525", "10635327", "11323411", "11134009"}
)


class DeclaredNetworkTests(unittest.TestCase):
    def test_declared_pools_match_state_order(self) -> None:
        self.assertEqual(len(model.STATE_IDS), 11)
        self.assertEqual(tuple(pool.state_id for pool in model.POOL_SPECS), model.STATE_IDS)
        self.assertEqual(dict(model.STATE_INDEX), {state: index for index, state in enumerate(model.STATE_IDS)})

    def test_pools_follow_the_declared_chain(self) -> None:
        upstream = {pool.state_id: pool.upstream for pool in model.POOL_SPECS}
        self.assertEqual(upstream["r"], "egf")
        self.assertEqual(upstream["shc"], "r")
        self.assertEqual(upstream["sos"], "shc")
        self.assertEqual(upstream["ras"], "sos")
        self.assertEqual(upstream["raf"], "ras")
        self.assertEqual(upstream["mek"], "raf")
        self.assertEqual(upstream["erk"], "mek")
        for branch in ("gab1", "cbl", "plc"):
            self.assertEqual(upstream[branch], "r")
        self.assertEqual(upstream["shp2"], "gab1")

    def test_declared_shared_rates_cover_every_pool(self) -> None:
        expected = tuple(
            name for pool in model.POOL_SPECS for name in (pool.activation_parameter, pool.deactivation_parameter)
        )
        self.assertEqual(model.SHARED_KINETIC_PARAMETERS, expected)
        self.assertEqual(len(set(model.SHARED_KINETIC_PARAMETERS)), len(model.SHARED_KINETIC_PARAMETERS))

    def test_latent_and_observed_pools_are_declared_consistently(self) -> None:
        latent = {pool.state_id for pool in model.POOL_SPECS if pool.latent}
        self.assertEqual(latent, {"sos", "ras", "raf", "mek"})
        for site in model.SITE_SPECS:
            pool = model.POOL_SPEC_MAP[site.state_id]
            self.assertIn(site.site_id, pool.observed_site_ids)
            self.assertFalse(pool.latent)

    def test_pool_construction_rejects_unknown_upstream(self) -> None:
        with self.assertRaises(ContractError):
            model.PoolSpec("r", "bad", "receptor", "unknown", "k_r", "d_r", False, (), "desc")

    def test_dose_response_is_bounded_and_monotone(self) -> None:
        values = [model.dose_response_g(dose, 25.0, 1.2) for dose in (0.0, 1.0, 10.0, 25.0, 100.0, 1000.0)]
        self.assertEqual(values[0], 0.0)
        self.assertTrue(all(0.0 <= value <= 1.0 for value in values))
        self.assertEqual(values, sorted(values))
        self.assertAlmostEqual(model.dose_response_g(25.0, 25.0, 1.2), 0.5)
        with self.assertRaises(ContractError):
            model.dose_response_g(-1.0, 25.0, 1.2)
        with self.assertRaises(ContractError):
            model.dose_response_g(10.0, 0.0, 1.2)


class DeclaredSiteTests(unittest.TestCase):
    def test_nine_sites_with_declared_identities(self) -> None:
        self.assertEqual(len(model.SITE_SPECS), 9)
        expected = {
            "EGFR_Y1110": ("P00533", 1110, "r"),
            "EGFR_Y1172": ("P00533", 1172, "r"),
            "SHC1_Y427": ("P29353", 427, "shc"),
            "MAPK1_Y187": ("P28482", 187, "erk"),
            "MAPK3_Y204": ("P27361", 204, "erk"),
            "GAB1_Y659": ("Q13480", 659, "gab1"),
            "PTPN11_Y542": ("Q06124", 542, "shp2"),
            "CBL_Y674": ("P22681", 674, "cbl"),
            "PLCG1_Y783": ("P19174", 783, "plc"),
        }
        for site_id, (accession, position, state_id) in expected.items():
            site = model.SITE_SPEC_MAP[site_id]
            self.assertEqual((site.uniprot_accession, site.position, site.state_id), (accession, position, state_id))
            self.assertEqual(site.residue, "Y")

    def test_site_roles_and_candidate_requirements(self) -> None:
        self.assertEqual(
            [site.site_id for site in model.SITE_SPECS if site.role == "required"],
            ["EGFR_Y1110", "EGFR_Y1172", "SHC1_Y427", "MAPK1_Y187", "MAPK3_Y204"],
        )
        self.assertEqual(model.required_sites_for("K-M5"), (
            "EGFR_Y1110", "EGFR_Y1172", "SHC1_Y427", "MAPK1_Y187", "MAPK3_Y204",
            "GAB1_Y659", "PTPN11_Y542",
        ))
        self.assertEqual(model.required_sites_for("K-M6"), model.required_sites_for("K-M5"))
        self.assertIn("CBL_Y674", model.required_sites_for("K-M4"))
        self.assertNotIn("CBL_Y674", model.required_sites_for("K-M0"))
        self.assertNotIn("PLCG1_Y783", model.required_sites_for("K-M4"))
        self.assertEqual(model.SITE_SPEC_MAP["PLCG1_Y783"].role, "auxiliary")

    def test_one_registered_gauge_reference_per_observed_family(self) -> None:
        self.assertEqual(set(model.GAUGES), {"r", "shc", "erk", "gab1", "shp2", "cbl", "plc"})
        for state_id, gauge in model.GAUGES.items():
            site = model.SITE_SPEC_MAP[gauge.reference_site_id]
            self.assertEqual(site.state_id, state_id)
            self.assertTrue(site.beta_fixed)
            self.assertEqual(gauge.reference_gain, site.beta_truth)
            self.assertEqual(gauge.latent_scale, 1.0)
        fixed = [site.site_id for site in model.SITE_SPECS if site.beta_fixed]
        free = [site.site_id for site in model.SITE_SPECS if not site.beta_fixed]
        self.assertEqual(free, ["EGFR_Y1172", "MAPK3_Y204"])
        self.assertEqual(len(fixed) + len(free), len(model.SITE_SPECS))

    def test_site_construction_rejects_bad_beta_box(self) -> None:
        with self.assertRaises(ContractError):
            model.SiteSpec("EGFR_X", "EGFR", "P00533", "Y", 1, "r", "required", 2.0, 1.0, 1.0, (), "desc")
        with self.assertRaises(ContractError):
            model.SiteSpec("EGFR_X", "EGFR", "P00533", "Y", 1, "r", "required", 1.0, 1.0, 1.0, ("K-M0",), "desc")


class ParameterTests(unittest.TestCase):
    def test_parameter_table_roles_units_and_bounds(self) -> None:
        self.assertEqual(len(model.PARAMETER_DEFINITIONS), 32)
        roles = [definition.role for definition in model.PARAMETER_DEFINITIONS]
        self.assertEqual(roles.count("shared_kinetic"), 22)
        self.assertEqual(roles.count("input"), 2)
        self.assertEqual(roles.count("mechanism"), 8)
        for definition in model.PARAMETER_DEFINITIONS:
            self.assertLess(definition.lower, definition.upper)
            self.assertTrue(definition.lower <= definition.truth <= definition.upper)
            self.assertIn(definition.unit, {model.RATE_UNIT, model.STATE_UNIT, model.DOSE_UNIT})
        for name in ("ec50_ng_ml", "hill"):
            self.assertEqual(model.PARAMETER_DEFINITION_MAP[name].role, "input")
        for name in model.MECHANISM_PARAMETER_OWNER:
            self.assertEqual(model.PARAMETER_DEFINITION_MAP[name].role, "mechanism")

    def test_mechanism_parameter_ownership_is_declared(self) -> None:
        owners = {name: definition.structure_id for name, definition in model.PARAMETER_DEFINITION_MAP.items() if definition.role == "mechanism"}
        self.assertEqual(owners, dict(model.MECHANISM_PARAMETER_OWNER))
        self.assertEqual(set(owners.values()), set(model.STRUCTURE_IDS) - {"K-M0"})
        self.assertEqual(model.PARAMETER_DEFINITION_MAP["gamma_raf"].structure_id, "K-M2")
        self.assertEqual(model.PARAMETER_DEFINITION_MAP["delta_terminal"].structure_id, "K-M7.TERM")
        self.assertEqual(model.MECHANISM_PARAMETER_STRUCTURES["gamma_gab1"], ("K-M5", "K-M6"))
        self.assertEqual(model.MECHANISM_PARAMETER_STRUCTURES["gamma_loop"], ("K-M6",))

    def test_candidate_free_parameters_and_bounds(self) -> None:
        self.assertEqual(model.structure_free_parameters("K-M0"), model.SHARED_KINETIC_PARAMETERS)
        self.assertEqual(
            model.structure_free_parameters("K-M6"),
            model.SHARED_KINETIC_PARAMETERS + ("gamma_gab1", "gamma_loop"),
        )
        bounds = dict((name, (lower, upper)) for name, lower, upper in model.structure_parameter_bounds("K-M2"))
        self.assertEqual(bounds["gamma_raf"], (0.0, 500.0))
        self.assertEqual(bounds["k_r"], (1e-3, 10.0))
        with self.assertRaises(ContractError):
            model.structure_free_parameters("K-M9")

    def test_parameter_set_rejects_out_of_box_and_unknown_values(self) -> None:
        parameters = model.truth_parameters("K-M2")
        self.assertEqual(parameters.value("gamma_raf"), model.PARAMETER_DEFINITION_MAP["gamma_raf"].truth)
        with self.assertRaises(ContractError):
            model.parameter_set("K-M2", {"gamma_raf": -1.0})
        with self.assertRaises(ContractError):
            model.parameter_set("K-M2", {"not_a_parameter": 1.0})
        with self.assertRaises(ContractError):
            model.parameter_set("K-M1", {"gamma_raf": 1.0})

    def test_shared_truth_is_identical_across_structures(self) -> None:
        shared = {
            name: model.truth_parameters("K-M0").value(name) for name in model.SHARED_KINETIC_PARAMETERS + model.INPUT_PARAMETERS
        }
        for structure_id in model.STRUCTURE_IDS:
            parameters = model.truth_parameters(structure_id)
            for name, value in shared.items():
                with self.subTest(structure=structure_id, parameter=name):
                    self.assertEqual(parameters.value(name), value)


class CandidateStructureTests(unittest.TestCase):
    def test_eight_candidates_and_nine_structures(self) -> None:
        self.assertEqual(len(model.CANDIDATE_IDS), 8)
        self.assertEqual(len(model.STRUCTURE_IDS), 9)
        self.assertEqual(model.candidate_structures("K-M7"), ("K-M7.MEK", "K-M7.TERM"))
        self.assertEqual(model.candidate_primary_structure("K-M7"), "K-M7.MEK")
        for candidate_id in ("K-M0", "K-M1", "K-M2", "K-M3", "K-M4", "K-M5", "K-M6"):
            self.assertEqual(model.candidate_structures(candidate_id), (candidate_id,))
        self.assertEqual(
            {structure_id: spec.candidate_id for structure_id, spec in model.MECHANISM_SPECS.items()},
            dict(model.STRUCTURE_CANDIDATE),
        )

    def test_k_m7_alternatives_are_fitted_separately(self) -> None:
        primary = model.MECHANISM_SPECS["K-M7.MEK"]
        alternative = model.MECHANISM_SPECS["K-M7.TERM"]
        self.assertEqual(primary.structure_id, "K-M7.MEK")
        self.assertEqual(alternative.structure_id, "K-M7.TERM")
        self.assertEqual(primary.coefficient_parameter_names, ("gamma_mek",))
        self.assertEqual(alternative.coefficient_parameter_names, ("delta_terminal",))
        self.assertEqual(primary.parent_structure_id, "K-M0")
        self.assertEqual(alternative.parent_structure_id, "K-M0")
        self.assertNotEqual(primary.digest, alternative.digest)

    def test_structure_parents_form_the_declared_nesting(self) -> None:
        for structure_id, parent in model.STRUCTURE_PARENT.items():
            if parent is None:
                self.assertEqual(structure_id, "K-M0")
            else:
                self.assertIn(parent, model.STRUCTURE_IDS)
        self.assertEqual(model.STRUCTURE_PARENT["K-M6"], "K-M5")
        with self.assertRaises(ContractError):
            model.MechanismSpec(
                structure_id="K-M6",
                candidate_id="K-M6",
                parent_structure_id="K-M0",
                free_parameters=model.SHARED_KINETIC_PARAMETERS + ("gamma_gab1", "gamma_loop"),
                added_terms=model.MECHANISM_SPECS["K-M6"].added_terms,
                design_label="bad",
                description="bad parent",
            )

    def test_zero_mechanism_coefficients_reduce_to_parent(self) -> None:
        times = model.SAMPLE_TIMES_MIN
        reductions = {
            "K-M1": "K-M0",
            "K-M2": "K-M0",
            "K-M3": "K-M0",
            "K-M4": "K-M0",
            "K-M5": "K-M0",
            "K-M6": "K-M5",
            "K-M7.MEK": "K-M0",
            "K-M7.TERM": "K-M0",
        }
        for structure_id, parent_id in reductions.items():
            null = model.simulate_states(structure_id, model.null_mechanism_parameters(structure_id), times)
            parent = model.simulate_states(parent_id, model.truth_parameters(parent_id), times)
            with self.subTest(structure=structure_id, parent=parent_id):
                np.testing.assert_allclose(null, parent, rtol=0.0, atol=1e-12)

    def test_zeroing_every_k_m6_coefficient_reduces_to_k_m0(self) -> None:
        times = model.SAMPLE_TIMES_MIN
        fully_null = model.parameter_set("K-M6", {"gamma_gab1": 0.0, "gamma_loop": 0.0})
        states = model.simulate_states("K-M6", fully_null, times)
        parent = model.simulate_states("K-M0", model.truth_parameters("K-M0"), times)
        np.testing.assert_allclose(states, parent, rtol=0.0, atol=1e-12)

    def test_k_m6_with_only_the_loop_zeroed_reduces_to_k_m5(self) -> None:
        times = model.SAMPLE_TIMES_MIN
        hybrid = model.parameter_set("K-M6", {"gamma_loop": 0.0})
        states = model.simulate_states("K-M6", hybrid, times)
        parent = model.simulate_states("K-M5", model.truth_parameters("K-M5"), times)
        np.testing.assert_allclose(states, parent, rtol=0.0, atol=1e-12)

    def test_structures_differ_only_in_declared_terms(self) -> None:
        base_terms = {term.term_id for term in model.MECHANISM_SPECS["K-M0"].added_terms}
        self.assertFalse(base_terms)
        labels = {spec.design_label for spec in model.MECHANISM_SPECS.values()}
        self.assertEqual(len(labels), len(model.MECHANISM_SPECS))
        for structure_id, spec in model.MECHANISM_SPECS.items():
            for term in spec.added_terms:
                self.assertIn(structure_id, model.MECHANISM_PARAMETER_STRUCTURES[term.coefficient_parameter])



class ForwardMapTests(unittest.TestCase):
    def test_simulation_is_finite_bounded_and_starts_at_baseline(self) -> None:
        for structure_id in model.STRUCTURE_IDS:
            parameters = model.truth_parameters(structure_id)
            states = model.simulate_states(structure_id, parameters, model.SAMPLE_TIMES_MIN)
            with self.subTest(structure=structure_id):
                self.assertEqual(states.shape, (len(model.SAMPLE_TIMES_MIN), len(model.STATE_IDS)))
                self.assertTrue(np.all(np.isfinite(states)))
                self.assertTrue(np.all(states >= 0.0))
                self.assertTrue(np.all(states <= 1.0))
                np.testing.assert_allclose(states[0], np.zeros(len(model.STATE_IDS)), atol=0.0)

    def test_control_structures_are_bounded_and_positive(self) -> None:
        for control_id in model.CONTROL_IDS:
            states = model.simulate_control_states(control_id, model.SAMPLE_TIMES_MIN)
            with self.subTest(control=control_id):
                self.assertTrue(np.all(np.isfinite(states)))
                self.assertTrue(np.all(states >= 0.0))
                self.assertTrue(np.all(states <= 1.0))
                np.testing.assert_allclose(states[0], np.zeros(len(model.STATE_IDS)), atol=0.0)

    def test_derivative_boundary_invariants_keep_states_bounded(self) -> None:
        for structure_id in model.STRUCTURE_IDS:
            parameters = model.truth_parameters(structure_id)
            zeros = np.zeros(len(model.STATE_IDS))
            ones = np.ones(len(model.STATE_IDS))
            for time_min in (0.0, 1.0, 15.0):
                with self.subTest(structure=structure_id, time_min=time_min):
                    lower = model.state_derivatives(structure_id, parameters, time_min, zeros)
                    upper = model.state_derivatives(structure_id, parameters, time_min, ones)
                    self.assertTrue(np.all(lower >= -1e-12))
                    self.assertTrue(np.all(upper <= 1e-12))

    def test_zero_dose_stays_at_the_declared_baseline(self) -> None:
        for structure_id in model.STRUCTURE_IDS:
            states = model.simulate_states(
                structure_id, model.truth_parameters(structure_id), model.SAMPLE_TIMES_MIN, dose_ng_ml=0.0,
            )
            with self.subTest(structure=structure_id):
                np.testing.assert_allclose(states, np.zeros_like(states), atol=1e-15)

    def test_simulation_is_deterministic_and_declares_dop853(self) -> None:
        self.assertEqual(model.DEFAULT_FORWARD_MAP.integrator, "DOP853")
        self.assertEqual(model.DEFAULT_FORWARD_MAP.rtol, 1e-10)
        self.assertEqual(model.DEFAULT_FORWARD_MAP.atol, 1e-12)
        first = model.simulate_states("K-M2", model.truth_parameters("K-M2"), model.SAMPLE_TIMES_MIN)
        second = model.simulate_states("K-M2", model.truth_parameters("K-M2"), model.SAMPLE_TIMES_MIN)
        np.testing.assert_array_equal(first, second)

    def test_rejects_malformed_inputs(self) -> None:
        parameters = model.truth_parameters("K-M0")
        with self.assertRaises(ContractError):
            model.simulate_states("K-M0", parameters, (0.0, 3.0, 1.0))
        with self.assertRaises(ContractError):
            model.simulate_states("K-M0", parameters, ())
        with self.assertRaises(ContractError):
            model.simulate_states("K-M9", parameters, (0.0, 1.0))
        with self.assertRaises(ContractError):
            model.simulate_states("K-M2", parameters, (0.0, 1.0))
        with self.assertRaises(ContractError):
            model.state_derivatives("K-M0", parameters, 0.0, [0.0, 0.0, 0.0])
        with self.assertRaises(ContractError):
            model.simulate_states("K-M0", parameters, (0.0, 1.0), dose_ng_ml=-1.0)

    def test_hidden_feedback_signature_peaks_and_declines(self) -> None:
        times = np.asarray(model.SAMPLE_TIMES_MIN)
        erk_index = model.STATE_INDEX["erk"]
        truth = model.simulate_truth_trajectory("K-M2", model.SAMPLE_TIMES_MIN)[:, erk_index]
        parent = model.simulate_truth_trajectory("K-M0", model.SAMPLE_TIMES_MIN)[:, erk_index]
        peak_index = int(np.argmax(truth))
        self.assertGreater(peak_index, 1)
        self.assertLess(peak_index, len(times) - 1)
        self.assertGreater(truth[peak_index], truth[-1])
        self.assertTrue(np.all(np.diff(parent[1:]) >= 0.0))
        self.assertGreater(parent[-1] - truth[-1], model.DISCRIMINATION_THRESHOLD)

    def test_erk_feedback_leaves_the_receptor_pool_unchanged(self) -> None:
        times = model.SAMPLE_TIMES_MIN
        parent = model.simulate_truth_trajectory("K-M0", times)
        feedback = model.simulate_truth_trajectory("K-M2", times)
        np.testing.assert_allclose(feedback[:, model.STATE_INDEX["r"]], parent[:, model.STATE_INDEX["r"]], atol=1e-12)
        np.testing.assert_allclose(feedback[:, model.STATE_INDEX["shc"]], parent[:, model.STATE_INDEX["shc"]], atol=1e-12)


class ObservationModelTests(unittest.TestCase):
    def test_site_to_pool_observation_medians(self) -> None:
        zero_states = dict(model.INITIAL_STATES)
        for site_id in model.SITE_IDS:
            self.assertEqual(model.observation_median(site_id, zero_states), 0.0)
        states = dict(model.INITIAL_STATES)
        states["r"] = 0.5
        self.assertAlmostEqual(
            model.observation_median("EGFR_Y1110", states),
            model.SITE_SPEC_MAP["EGFR_Y1110"].beta_truth * 0.5,
        )
        self.assertAlmostEqual(
            model.observation_median("EGFR_Y1172", states),
            model.SITE_SPEC_MAP["EGFR_Y1172"].beta_truth * 0.5,
        )
        self.assertEqual(model.observation_median("MAPK1_Y187", states), 0.0)

    def test_observation_operator_and_response_scale(self) -> None:
        self.assertAlmostEqual(model.observation_operator("EGFR_Y1110", 0.4, observation_scale=2.0), 0.8)
        self.assertAlmostEqual(model.response_scale("EGFR_Y1172", observation_scale=2.0), 1.3 / 2.0)
        self.assertAlmostEqual(model.gauge_equivalent_beta("EGFR_Y1172", 1.3, 2.0), 0.65)

    def test_gauge_transformation_leaves_predictions_unchanged(self) -> None:
        for scale in (0.5, 2.0, 3.0):
            base = model.predicted_panel("K-M2", times_min=model.TREATED_TIMES_MIN)
            gauged = model.predicted_panel(
                "K-M2", times_min=model.TREATED_TIMES_MIN, observation_scale=scale,
            )
            with self.subTest(scale=scale):
                np.testing.assert_allclose(gauged, base, rtol=0.0, atol=1e-12)

    def test_predicted_panel_shapes_and_missing_pool_is_zero(self) -> None:
        panel = model.predicted_panel("K-M0", times_min=model.TREATED_TIMES_MIN)
        self.assertEqual(panel.shape, (len(model.TREATED_TIMES_MIN), len(model.SITE_IDS)))
        self.assertTrue(np.all(panel >= 0.0))
        erk_columns = [model.SITE_IDS.index(site_id) for site_id in ("MAPK1_Y187", "MAPK3_Y204")]
        self.assertTrue(np.all(panel[:, erk_columns] > 0.0))
        self.assertFalse(np.allclose(panel[:, 0], 0.0))

    def test_predicted_panel_rows_include_the_layer_offset(self) -> None:
        rows = model.generate_benchmark_observations("BK-RECOVERABLE")
        medians = model.predicted_panel_rows("K-M2", model.truth_parameters("K-M2"), "BK-RECOVERABLE")
        self.assertEqual(len(medians), len(rows))
        panel = model.predicted_panel("K-M2", times_min=model.TREATED_TIMES_MIN)
        layout = model._benchmark_row_layout(model.benchmark_spec("BK-RECOVERABLE"))
        sample_index, time_index, site_index = layout[0]
        sample = model.TREATED_SAMPLES[sample_index]
        self.assertAlmostEqual(
            medians[0], float(panel[time_index, site_index]) + sample.layer_offset, places=12,
        )

    def test_unknown_panel_and_site_are_rejected(self) -> None:
        with self.assertRaises(ContractError):
            model.predicted_panel("K-M0", times_min=model.TREATED_TIMES_MIN, panel_id="unknown")
        with self.assertRaises(ContractError):
            model.declared_site("EGFR_X999")
        with self.assertRaises(ContractError):
            model.site_beta_bounds("EGFR_X999")


class RelativeLikelihoodTests(unittest.TestCase):
    SIGMA = 0.2

    def test_exact_rows_match_the_declared_normal_density(self) -> None:
        median = np.asarray([0.1, 0.2, 0.3])
        observed = np.asarray([0.15, 0.25, 0.35])
        result = model.relative_log_prob(
            median, observed, sigma=self.SIGMA, lower_limit=0.0, upper_limit=2.0,
        )
        expected = [
            -0.5 * ((o - m) / self.SIGMA) ** 2 - math.log(self.SIGMA) - 0.5 * math.log(2.0 * math.pi)
            for m, o in zip(median, observed)
        ]
        np.testing.assert_allclose(result.values, expected, rtol=0.0, atol=1e-12)
        self.assertEqual(result.n_observed, 3)
        self.assertEqual(result.n_included, 3)

    def test_censored_rows_match_the_declared_tail_probabilities(self) -> None:
        left_limit, right_limit = 0.0, 2.0
        median = np.asarray([0.1, 0.2])
        observed = np.asarray([left_limit, right_limit])
        result = model.relative_log_prob(
            median, observed, sigma=self.SIGMA, lower_limit=left_limit, upper_limit=right_limit,
            left_censored=[True, False], right_censored=[False, True],
        )
        expected_left = math.log(float(ndtr((left_limit - median[0]) / self.SIGMA)))
        expected_right = math.log(float(ndtr((median[1] - right_limit) / self.SIGMA)))
        np.testing.assert_allclose(result.values, (expected_left, expected_right), rtol=0.0, atol=1e-12)
        self.assertEqual((result.n_left_censored, result.n_right_censored), (1, 1))

    def test_missing_rows_are_excluded_never_imputed(self) -> None:
        median = np.asarray([0.1, 0.2, 0.3])
        observed = np.asarray([0.15, np.nan, 0.35])
        result = model.relative_log_prob(
            median, observed, sigma=self.SIGMA, lower_limit=0.0, upper_limit=2.0,
            missing=[False, True, False],
        )
        self.assertEqual(result.included_indices, (0, 2))
        self.assertEqual(result.n_missing, 1)
        self.assertAlmostEqual(result.total, math.fsum(result.values), places=12)

    def test_rejects_malformed_masks_and_limits(self) -> None:
        median = np.asarray([0.1, 0.2])
        observed = np.asarray([0.15, 0.25])
        with self.assertRaises(ContractError):
            model.relative_log_prob(median, observed, lower_limit=0.0, upper_limit=2.0, missing=[True])
        with self.assertRaises(ContractError):
            model.relative_log_prob(
                median, observed, lower_limit=0.0, upper_limit=2.0,
                missing=[True, False], left_censored=[True, False],
            )
        with self.assertRaises(ContractError):
            model.relative_log_prob(
                median, np.asarray([0.0, 0.25]), lower_limit=0.0, upper_limit=2.0,
            )
        with self.assertRaises(ContractError):
            model.relative_log_prob(
                median, np.asarray([1.9, 0.25]), lower_limit=0.0, upper_limit=2.0,
                right_censored=[True, False],
            )
        with self.assertRaises(ContractError):
            model.relative_log_prob(median, observed, lower_limit=2.0, upper_limit=1.0)

    def test_likelihood_is_finite_and_deterministic(self) -> None:
        rows = model.generate_benchmark_observations("BK-RECOVERABLE")
        observed, left, right, missing = model.benchmark_observed_arrays("BK-RECOVERABLE")
        medians = np.asarray(model.predicted_panel_rows("K-M2", model.truth_parameters("K-M2"), "BK-RECOVERABLE"))
        first = model.relative_log_prob(
            medians, observed, left_censored=left, right_censored=right, missing=missing,
        )
        second = model.relative_log_prob(
            medians, observed, left_censored=left, right_censored=right, missing=missing,
        )
        self.assertTrue(math.isfinite(first.total))
        self.assertEqual(first.total, second.total)
        self.assertEqual(first.n_included, len(rows) - int(np.count_nonzero(missing)))


class ValidationEdgeTests(unittest.TestCase):
    def test_nine_edges_with_required_public_evidence(self) -> None:
        edges = model.validation_edges()
        self.assertEqual(tuple(edge.edge_id for edge in edges), model.EDGE_IDS)
        self.assertEqual(len(edges), 9)
        reactome = {identifier for edge in edges for identifier in edge.reactome_ids}
        self.assertEqual(reactome, REQUIRED_REACTOME_IDS)
        pmids = {pmid for edge in edges for pmid in edge.pmids}
        self.assertEqual(pmids, REQUIRED_PMIDS)

    def test_directed_records_are_complete(self) -> None:
        for edge in model.validation_edges():
            with self.subTest(edge=edge.edge_id):
                self.assertTrue(edge.records)
                for record in edge.records:
                    self.assertEqual(record.direction, "source_to_target")
                    self.assertIn(record.sign, ("+", "-"))
                    self.assertEqual(record.species, "Homo sapiens")
                    self.assertTrue(record.source_entity)
                    self.assertTrue(record.target_entity)
                    self.assertTrue(record.compartment)
                    self.assertTrue(record.effector_state)
                    self.assertTrue(record.evidence_context)
                    self.assertTrue(record.stage_j_correspondence)
                    self.assertTrue(record.record_id.startswith(edge.edge_id + "."))

    def test_edge_signs_and_mapping_folds(self) -> None:
        self.assertEqual(model.validation_edge("E01").signs, ("+", "+"))
        self.assertEqual(len(model.validation_edge("E01").records), 2)
        self.assertEqual(model.validation_edge("E05").signs, ("-", "-"))
        self.assertEqual(len(model.validation_edge("E05").records), 2)
        self.assertEqual(
            [record.mapping_fold for record in model.validation_edge("E05").records],
            ["single", "effective_projection"],
        )
        self.assertEqual(model.validation_edge("E07").signs, ("+", "-"))
        self.assertEqual(
            [record.mapping_fold for record in model.validation_edge("E07").records],
            ["dual_semantics", "dual_semantics"],
        )
        self.assertEqual(model.validation_edge("E06").signs, ("-",))
        self.assertEqual(model.validation_edge("E09").signs, ("+",))
        for edge_id in model.SKELETON_EDGE_IDS:
            self.assertEqual(set(model.validation_edge(edge_id).signs), {"+"})

    def test_scoring_roles_and_hidden_visibility(self) -> None:
        roles = {edge.edge_id: edge.scoring_role for edge in model.validation_edges()}
        self.assertEqual(roles["E01"], "skeleton_replay")
        self.assertEqual(roles["E02"], "skeleton_replay")
        self.assertEqual(roles["E03"], "skeleton_replay")
        self.assertEqual(roles["E04"], "skeleton_replay")
        self.assertEqual(roles["E05"], "hidden_positive")
        self.assertEqual(roles["E06"], "competitor")
        self.assertEqual(roles["E07"], "competitor")
        self.assertEqual(roles["E08"], "known_positive")
        self.assertEqual(roles["E09"], "known_positive_conditional")
        hidden = [edge.edge_id for edge in model.validation_edges() if edge.visibility == "hidden"]
        self.assertEqual(hidden, [model.HIDDEN_EDGE_ID])
        self.assertEqual([edge.edge_id for edge in model.public_edges()], list(model.EDGE_IDS[:4]) + ["E06", "E07", "E08", "E09"])

    def test_reactome_release_is_declared_unlocked(self) -> None:
        self.assertFalse(model.REACTOME_RELEASE_LOCKED)
        self.assertIn("unlocked", model.REACTOME_RELEASE)
        for edge in model.validation_edges():
            payload = edge.to_dict()
            self.assertEqual(payload["reactome_release"], model.REACTOME_RELEASE)
            self.assertFalse(payload["reactome_release_locked"])

    def test_edge_table_tsv_round_trip(self) -> None:
        text = model.edge_table_tsv()
        self.assertTrue(text.endswith("\n"))
        self.assertEqual(tuple(text.split("\n")[0].split("\t")), model.EDGE_TABLE_COLUMNS)
        parsed = model.parse_edge_table_tsv(text)
        self.assertEqual(parsed, model.edge_table_rows())
        self.assertEqual(len(parsed), 12)

    def test_edge_table_parser_rejects_tampering(self) -> None:
        text = model.edge_table_tsv()
        lines = text.split("\n")
        with self.assertRaises(ContractError):
            model.parse_edge_table_tsv("\n".join(lines[1:]))
        lines = text.split("\n")
        fields = lines[6].split("\t")  # first E05 record
        self.assertEqual(fields[0], "E05")
        self.assertEqual(fields[5], "-")
        fields[5] = "+"
        tampered_lines = list(lines)
        tampered_lines[6] = "\t".join(fields)
        with self.assertRaises(ContractError):
            model.parse_edge_table_tsv("\n".join(tampered_lines))
        columns = lines[0].split("\t")
        columns[-1] = "extra_column"
        with self.assertRaises(ContractError):
            model.parse_edge_table_tsv("\n".join(["\t".join(columns)] + lines[1:]))
        with self.assertRaises(ContractError):
            model.parse_edge_table_tsv(text.replace("\n", "\r\n"))


class TrainingViewTests(unittest.TestCase):
    def test_training_view_masks_the_hidden_edge(self) -> None:
        view = model.training_view()
        self.assertEqual(view.visible_edge_ids, tuple(edge.edge_id for edge in model.public_edges()))
        self.assertNotIn(model.HIDDEN_EDGE_ID, view.visible_edge_ids)
        self.assertEqual(view.masked_edge_ids, (model.HIDDEN_EDGE_ID,))
        self.assertEqual(set(view.masked_fields), set(model.TRAINING_VIEW_MASKED_FIELDS))
        self.assertEqual(view.visible_structure_ids, model.STRUCTURE_IDS)
        self.assertEqual(set(view.structure_prior_weights), set(model.STRUCTURE_IDS))
        self.assertAlmostEqual(math.fsum(view.structure_prior_weights.values()), 1.0)
        self.assertEqual(len(set(view.structure_prior_weights.values())), 1)
        self.assertEqual(dict(view.initialization_hints), {})
        self.assertTrue(view.lock_required)
        self.assertEqual(view.hidden_truth_digest, model.hidden_truth_digest())

    def test_training_view_payload_contains_no_hidden_evidence(self) -> None:
        payload = json.dumps(model.training_view().to_dict(), sort_keys=True)
        for marker in ("15664191", "R-HSA-5675194", "RAF1", "negative feedback onto RAF"):
            self.assertNotIn(marker, payload)
        self.assertEqual(model.training_view().masked_edge_ids, (model.HIDDEN_EDGE_ID,))

    def test_hidden_truth_requires_a_matching_lock(self) -> None:
        with self.assertRaises(ContractError):
            model.load_hidden_truth(None)
        with self.assertRaises(ContractError):
            model.load_hidden_truth(
                model.EvaluationLock(
                    candidates_digest="0" * 64,
                    evidence_digest=model.public_evidence_digest(),
                )
            )
        with self.assertRaises(ContractError):
            model.load_hidden_truth(
                model.EvaluationLock(
                    candidates_digest=model.public_candidates_digest(),
                    evidence_digest="0" * 64,
                )
            )
        truth = model.load_hidden_truth(model.evaluation_lock())
        self.assertEqual(truth["positive_edge_id"], model.HIDDEN_EDGE_ID)
        self.assertEqual(truth["hidden_sign"], "-")
        self.assertEqual(truth["hidden_pool_edges"], (("erk", "raf"),))
        self.assertEqual(truth["edge"]["edge_id"], model.HIDDEN_EDGE_ID)
        self.assertEqual(truth["edge"]["pmids"], ["15664191"])

    def test_hidden_truth_is_not_a_training_view_attribute(self) -> None:
        view = model.training_view()
        self.assertFalse(hasattr(view, "hidden_truth_payload"))
        self.assertFalse(hasattr(view, "records"))
        self.assertEqual(model.hidden_truth_payload()["hidden_source_entity"], "activated ERK (MAPK1/MAPK3)")

    def test_public_candidate_evidence_digests_are_stable(self) -> None:
        self.assertEqual(model.public_candidates_digest(), model.public_candidates_digest())
        self.assertEqual(model.public_evidence_digest(), model.public_evidence_digest())
        self.assertNotEqual(model.public_candidates_digest(), model.public_evidence_digest())
        self.assertEqual(len(model.evaluation_lock().digest), 64)


class SyntheticBenchmarkTests(unittest.TestCase):
    def test_benchmark_specs_are_declared_with_fixed_seeds(self) -> None:
        self.assertEqual(len(model.BENCHMARK_IDS), 6)
        self.assertEqual(set(model.BENCHMARK_SPECS), set(model.BENCHMARK_IDS))
        classes = {spec.benchmark_id: spec.benchmark_class for spec in model.BENCHMARK_SPECS.values()}
        self.assertEqual(classes["BK-RECOVERABLE"], "recoverable")
        self.assertEqual(classes["BK-NO-FEEDBACK"], "no_feedback")
        self.assertEqual(classes["BK-REVERSE-DIRECTION"], "reverse_direction")
        self.assertEqual(classes["BK-WRONG-SIGN"], "wrong_sign")
        self.assertEqual(classes["BK-EQUIVALENT-UNOBSERVED"], "observation_equivalent")
        self.assertEqual(classes["BK-EQUIVALENT-GAUGE"], "gauge_equivalent")
        seeds = [spec.seed for spec in model.BENCHMARK_SPECS.values()]
        self.assertEqual(len(seeds), len(set(seeds)) + 1)  # the gauge control reuses the recoverable seed
        self.assertEqual(model.benchmark_spec("BK-RECOVERABLE").truth_id, model.RECOVERABLE_TRUTH_STRUCTURE)
        self.assertEqual(model.benchmark_spec("BK-NO-FEEDBACK").truth_id, "K-M0")
        self.assertEqual(model.benchmark_spec("BK-REVERSE-DIRECTION").truth_id, "CTRL-REVERSE-DIRECTION")
        self.assertEqual(model.benchmark_spec("BK-WRONG-SIGN").truth_id, "CTRL-WRONG-SIGN")
        self.assertEqual(model.benchmark_spec("BK-EQUIVALENT-UNOBSERVED").panel_id, "proximal")
        self.assertFalse(model.benchmark_spec("BK-EQUIVALENT-UNOBSERVED").hidden_edge_testable)
        self.assertEqual(model.benchmark_spec("BK-EQUIVALENT-GAUGE").equivalence_kind, "gauge")
        self.assertEqual(model.benchmark_spec("BK-EQUIVALENT-GAUGE").observation_scale, 2.0)

    def test_recoverable_truth_fits_and_parent_is_separated(self) -> None:
        residual = model.truth_benchmark_residual("BK-RECOVERABLE")
        self.assertLessEqual(residual, 4.0 * model.OBSERVATION_SIGMA)
        truth = model.benchmark_truth_panel("BK-RECOVERABLE")
        parent = model.predicted_panel("K-M0", model.truth_parameters("K-M0"), times_min=model.TREATED_TIMES_MIN)
        separation = float(np.max(np.abs(truth - parent)))
        self.assertGreater(separation, model.DISCRIMINATION_THRESHOLD)
        self.assertGreater(separation, 1.5 * model.OBSERVATION_SIGMA)

    def test_no_feedback_truth_fits_and_feedback_truth_is_separated(self) -> None:
        residual = model.truth_benchmark_residual("BK-NO-FEEDBACK")
        self.assertLessEqual(residual, 4.0 * model.OBSERVATION_SIGMA)
        truth = model.benchmark_truth_panel("BK-NO-FEEDBACK")
        feedback = model.predicted_panel("K-M2", model.truth_parameters("K-M2"), times_min=model.TREATED_TIMES_MIN)
        self.assertGreater(float(np.max(np.abs(truth - feedback))), model.DISCRIMINATION_THRESHOLD)

    def test_reverse_and_wrong_sign_controls_are_detectably_wrong(self) -> None:
        truth = model.benchmark_truth_panel("BK-RECOVERABLE")
        reverse = model.benchmark_truth_panel("BK-REVERSE-DIRECTION")
        wrong_sign = model.benchmark_truth_panel("BK-WRONG-SIGN")
        reverse_separation = float(np.max(np.abs(reverse - truth)))
        wrong_sign_separation = float(np.max(np.abs(wrong_sign - truth)))
        self.assertGreater(reverse_separation, model.DISCRIMINATION_THRESHOLD)
        self.assertGreater(wrong_sign_separation, model.DISCRIMINATION_THRESHOLD)
        self.assertEqual(model.benchmark_spec("BK-REVERSE-DIRECTION").expected_verdict, "WRONG_DIRECTION")
        self.assertEqual(model.benchmark_spec("BK-WRONG-SIGN").expected_verdict, "WRONG_SIGN")
        # The reverse control is a RAF -> ERK activation; the wrong-sign control is a
        # positive ERK -> RAF coupling.  Neither may be scored as the hidden E05 edge.
        self.assertIn("direction", model.benchmark_spec("BK-REVERSE-DIRECTION").description)
        self.assertIn("sign", model.benchmark_spec("BK-WRONG-SIGN").description)

    def test_unobserved_terminal_control_is_observationally_equivalent(self) -> None:
        spec = model.benchmark_spec("BK-EQUIVALENT-UNOBSERVED")
        feedback = model.predicted_panel(
            "K-M2", model.truth_parameters("K-M2"), times_min=model.TREATED_TIMES_MIN,
            panel_id=spec.panel_id, observation_scale=spec.observation_scale,
        )
        parent = model.predicted_panel(
            "K-M0", model.truth_parameters("K-M0"), times_min=model.TREATED_TIMES_MIN,
            panel_id=spec.panel_id, observation_scale=spec.observation_scale,
        )
        self.assertLessEqual(float(np.max(np.abs(feedback - parent))), 1e-9)
        self.assertFalse(spec.hidden_edge_testable)
        self.assertEqual(spec.expected_verdict, "ABSTAIN")
        check = model.negative_control_check("N1")
        self.assertTrue(check["equivalent_predictions"])
        self.assertFalse(check["hidden_edge_testable"])

    def test_gauge_control_reproduces_the_recoverable_panel(self) -> None:
        recoverable = model.generate_benchmark_observations("BK-RECOVERABLE")
        gauge = model.generate_benchmark_observations("BK-EQUIVALENT-GAUGE")
        self.assertEqual([row.sample_id for row in recoverable], [row.sample_id for row in gauge])
        self.assertEqual([row.site_id for row in recoverable], [row.site_id for row in gauge])
        self.assertEqual([row.status for row in recoverable], [row.status for row in gauge])
        self.assertTrue(all(
            a.value_log2 == b.value_log2 for a, b in zip(recoverable, gauge)
        ))
        truth = model.predicted_panel(
            "K-M2", times_min=model.TREATED_TIMES_MIN, observation_scale=1.0,
        )
        gauged = model.predicted_panel(
            "K-M2", times_min=model.TREATED_TIMES_MIN, observation_scale=2.0,
        )
        np.testing.assert_allclose(gauged, truth, rtol=0.0, atol=1e-12)

    def test_negative_control_n0_merged_terminal_still_separates(self) -> None:
        check = model.negative_control_check("N0")
        self.assertGreater(check["merged_separation"], model.DISCRIMINATION_THRESHOLD)
        self.assertGreater(check["full_panel_separation"], model.DISCRIMINATION_THRESHOLD)
        self.assertTrue(check["merged_observable_still_separates"])
        self.assertTrue(check["full_panel_still_separates"])
        self.assertEqual(check["threshold"], model.DISCRIMINATION_THRESHOLD)

    def test_separability_ledger_declares_the_exact_node_ambiguity(self) -> None:
        ledger = model.separability_ledger()
        self.assertNotIn(model.RECOVERABLE_TRUTH_STRUCTURE, ledger)
        self.assertFalse(ledger["K-M0"]["equivalent_at_truth"])
        self.assertGreater(ledger["K-M0"]["max_abs_separation"], model.DISCRIMINATION_THRESHOLD)
        self.assertFalse(ledger["K-M0"]["reads_erk_feedback"])
        self.assertTrue(ledger["K-M7.MEK"]["reads_erk_feedback"])
        self.assertTrue(ledger["K-M7.MEK"]["equivalent_at_truth"])
        self.assertTrue(ledger["K-M7.TERM"]["equivalent_at_truth"])
        self.assertEqual(
            {structure_id for structure_id, entry in ledger.items() if entry["in_declared_equivalence_class"]},
            set(model.RECOVERABLE_EQUIVALENCE_CLASS) - {model.RECOVERABLE_TRUTH_STRUCTURE},
        )
        for structure_id, (name, coefficient) in model.EQUIVALENT_MECHANISM_COEFFICIENTS.items():
            matched = model.predicted_panel(
                structure_id, model.parameter_set(structure_id, {name: coefficient}),
                times_min=model.TREATED_TIMES_MIN,
            )
            separation = float(np.max(np.abs(matched - model.recoverable_truth_panel())))
            with self.subTest(structure=structure_id):
                self.assertLessEqual(separation, model.EQUIVALENCE_TOLERANCE)

    def test_observation_statuses_are_preserved(self) -> None:
        rows = model.generate_benchmark_observations("BK-RECOVERABLE")
        self.assertEqual(len(rows), len(model.TREATED_SAMPLES) * len(model.SITE_IDS))
        for row in rows:
            self.assertIn(row.status, model.OBSERVATION_STATUSES)
            if row.missing:
                self.assertIsNone(row.value_log2)
                self.assertTrue(row.reason)
            elif row.left_censored:
                self.assertEqual(row.value_log2, model.LOWER_CENSOR_LIMIT)
                self.assertTrue(row.reason)
            elif row.right_censored:
                self.assertEqual(row.value_log2, model.UPPER_SATURATION_LIMIT)
                self.assertTrue(row.reason)
            else:
                self.assertGreater(row.value_log2, model.LOWER_CENSOR_LIMIT)
                self.assertLess(row.value_log2, model.UPPER_SATURATION_LIMIT)
                self.assertEqual(row.reason, "")
        observed, left, right, missing = model.benchmark_observed_arrays("BK-RECOVERABLE")
        self.assertEqual(int(np.count_nonzero(missing)), sum(1 for row in rows if row.missing))
        self.assertEqual(int(np.count_nonzero(left)), sum(1 for row in rows if row.left_censored))
        self.assertEqual(int(np.count_nonzero(right)), sum(1 for row in rows if row.right_censored))
        self.assertTrue(np.all(np.isnan(observed[missing])))

    def test_generation_is_deterministic_and_repeatable(self) -> None:
        first = model.generate_benchmark_observations("BK-RECOVERABLE")
        second = model.generate_benchmark_observations("BK-RECOVERABLE")
        self.assertEqual(first, second)
        payload_first = model.build_fixture_payload()
        payload_second = model.build_fixture_payload()
        self.assertEqual(payload_first, payload_second)
        for row in first:
            self.assertEqual(row.matched_untreated_sample_id, model.SAMPLE_MAP[row.sample_id].matched_untreated_sample_id)

    def test_observation_row_layout_is_unique(self) -> None:
        for benchmark_id in model.BENCHMARK_IDS:
            rows = model.generate_benchmark_observations(benchmark_id)
            keys = [(row.sample_id, row.site_id) for row in rows]
            self.assertEqual(len(keys), len(set(keys)))
            spec = model.benchmark_spec(benchmark_id)
            self.assertEqual({row.site_id for row in rows}, set(model.PANEL_SITE_IDS[spec.panel_id]))
            self.assertEqual({row.sample_id for row in rows}, {sample.sample_id for sample in model.TREATED_SAMPLES})


class CommittedFixtureTests(unittest.TestCase):
    def test_committed_fixture_rebuilds_byte_for_byte(self) -> None:
        report = model.check_fixture()
        self.assertEqual(report["status"], "ok", report)
        self.assertEqual(report["files"], len(PINNED_DIGESTS))
        self.assertEqual(dict(report["counts"]), PINNED_COUNTS)
        self.assertEqual(dict(model.fixture_digests()), PINNED_DIGESTS)

    def test_committed_fixture_matches_pinned_counts(self) -> None:
        self.assertEqual(dict(model.fixture_counts()), PINNED_COUNTS)
        metadata = json.loads((FIXTURES / "manifest.json").read_text())
        self.assertEqual(dict(metadata["counts"]), PINNED_COUNTS)

    def test_loader_returns_the_declared_structures(self) -> None:
        fixture = model.load_network_fixture()
        self.assertEqual(fixture.schema, model.FIXTURE_SCHEMA)
        self.assertEqual(fixture.row_count, PINNED_COUNTS["observation_rows"])
        self.assertEqual(fixture.sample_count, PINNED_COUNTS["treated_samples"])
        self.assertEqual(fixture.observed_rows + fixture.left_censored_rows + fixture.right_censored_rows + fixture.missing_rows, fixture.row_count)
        self.assertEqual(fixture.observed_rows, PINNED_COUNTS["observed_rows"])
        self.assertEqual(fixture.left_censored_rows, PINNED_COUNTS["left_censored_rows"])
        self.assertEqual(fixture.right_censored_rows, PINNED_COUNTS["right_censored_rows"])
        self.assertEqual(fixture.missing_rows, PINNED_COUNTS["missing_rows"])
        self.assertEqual(fixture.benchmark_ids, model.BENCHMARK_IDS)
        self.assertEqual(fixture.site_ids, model.SITE_IDS)
        self.assertEqual(fixture.generating_structure, model.RECOVERABLE_TRUTH_STRUCTURE)
        self.assertEqual(fixture.network["schema"], model.NETWORK_SCHEMA)
        self.assertEqual(len(fixture.edges), PINNED_COUNTS["edge_records"])
        self.assertEqual(len(fixture.samples), PINNED_COUNTS["samples"])

    def test_manifest_declares_the_k3_boundaries_and_truths(self) -> None:
        fixture = model.load_network_fixture()
        manifest = fixture.manifest
        claims = manifest["claims"]
        self.assertFalse(claims["real_data"])
        self.assertTrue(claims["relative_only"])
        self.assertFalse(claims["absolute_concentrations"])
        self.assertFalse(claims["protein_adjusted"])
        self.assertFalse(claims["g4_evaluated"])
        self.assertFalse(claims["relative_admission_evaluated"])
        self.assertFalse(claims["fit_evaluated"])
        self.assertFalse(claims["identify_evaluated"])
        truths = manifest["truths"]
        self.assertEqual(truths["recoverable_truth_structure"], model.RECOVERABLE_TRUTH_STRUCTURE)
        self.assertEqual(truths["hidden_truth_digest"], model.hidden_truth_digest())
        self.assertEqual(truths["public_candidates_digest"], model.public_candidates_digest())
        self.assertEqual(
            truths["truth_parameter_digest"],
            model.truth_parameters(model.RECOVERABLE_TRUTH_STRUCTURE).digest,
        )
        self.assertEqual(
            tuple(truths["recoverable_equivalence_class"]), model.RECOVERABLE_EQUIVALENCE_CLASS,
        )

    def test_network_payload_declares_relative_scope_and_equivalence(self) -> None:
        fixture = model.load_network_fixture()
        network = fixture.network
        self.assertEqual(network["schema"], model.NETWORK_SCHEMA)
        self.assertTrue(network["claim_scope"]["relative_only"])
        self.assertFalse(network["claim_scope"]["absolute_concentrations"])
        self.assertFalse(network["claim_scope"]["absolute_rates"])
        self.assertFalse(network["claim_scope"]["flux"])
        self.assertEqual(len(network["pools"]), 11)
        self.assertEqual(len(network["sites"]), 9)
        self.assertEqual(len(network["parameters"]), 32)
        self.assertEqual(len(network["benchmarks"]), 6)
        self.assertEqual(len(network["controls"]), 2)
        self.assertEqual(len(network["negative_controls"]), 2)
        self.assertEqual(network["validation_edges"]["hidden_edge_id"], model.HIDDEN_EDGE_ID)
        self.assertEqual(
            set(network["validation_edges"]["edge_ids"]), set(model.EDGE_IDS),
        )
        self.assertEqual(
            tuple(network["separability"]["declared_equivalence_class"]), model.RECOVERABLE_EQUIVALENCE_CLASS,
        )
        self.assertEqual(network["separability"]["equivalence_tolerance"], model.EQUIVALENCE_TOLERANCE)
        self.assertIn("K-M7.MEK", network["separability"]["ledger"])

    def test_sample_table_matches_the_declared_design(self) -> None:
        fixture = model.load_network_fixture()
        samples = fixture.samples
        self.assertEqual(len(samples), 30)
        self.assertEqual(len(model.BASELINE_SAMPLES), 6)
        self.assertEqual(len(model.TREATED_SAMPLES), 24)
        for sample in samples:
            if sample.treated:
                baseline = model.SAMPLE_MAP[sample.matched_untreated_sample_id]
                self.assertFalse(baseline.treated)
                self.assertEqual(baseline.replicate_index, sample.replicate_index)
                self.assertEqual(sample.layer_offset, model.LAYER_RESIDUAL_OFFSETS[sample.matching_mode])
            else:
                self.assertIsNone(sample.matched_untreated_sample_id)
        self.assertEqual({sample.split for sample in samples}, set(model.SPLITS))
        self.assertIn(model.TIME_SPLIT, {sample.split for sample in model.TREATED_SAMPLES})
        parsed = model.parse_samples_tsv((FIXTURES / "samples.tsv").read_bytes())
        self.assertEqual(parsed, model.SAMPLES)

    def test_observation_table_round_trips_and_matches_generation(self) -> None:
        on_disk = (FIXTURES / "observations.tsv").read_bytes()
        self.assertEqual(on_disk, model.observations_tsv().encode("utf-8"))
        parsed = model.parse_observations_tsv(on_disk)
        self.assertEqual(parsed, model.generate_all_observations())
        self.assertEqual(len(parsed), PINNED_COUNTS["observation_rows"])

    def test_training_view_file_is_masked(self) -> None:
        on_disk = (FIXTURES / "training_view.json").read_bytes()
        self.assertEqual(on_disk, model.build_fixture_payload()["training_view.json"])
        payload = json.loads(on_disk)
        self.assertNotIn(model.HIDDEN_EDGE_ID, payload["visible_edge_ids"])
        self.assertEqual(payload["masked_edge_ids"], [model.HIDDEN_EDGE_ID])
        text = on_disk.decode()
        for marker in ("15664191", "R-HSA-5675194", "RAF1"):
            self.assertNotIn(marker, text)
        self.assertEqual(payload["hidden_truth_digest"], model.hidden_truth_digest())

    def test_edge_table_file_matches_the_frozen_table(self) -> None:
        on_disk = (FIXTURES / "validation_edges.tsv").read_bytes()
        self.assertEqual(on_disk, model.edge_table_tsv().encode("utf-8"))
        self.assertEqual(model.parse_edge_table_tsv(on_disk), model.edge_table_rows())

    def test_loader_rejects_a_tampered_member(self) -> None:
        target = self._copy_fixture()
        path = target / "observations.tsv"
        raw = bytearray(path.read_bytes())
        raw[20] = ord("9") if raw[20] != ord("9") else ord("8")
        path.write_bytes(bytes(raw))
        with self.assertRaises(ContractError):
            model.load_network_fixture(target)
        report = model.check_fixture(target)
        self.assertEqual(report["status"], "mismatch")
        self.assertIn("observations.tsv", report["mismatched"])

    def test_loader_rejects_missing_undeclared_or_nested_members(self) -> None:
        target = self._copy_fixture()
        (target / "README.md").unlink()
        with self.assertRaises(ContractError):
            model.load_network_fixture(target)
        target = self._copy_fixture()
        (target / "undeclared.txt").write_text("x")
        with self.assertRaises(ContractError):
            model.load_network_fixture(target)
        target = self._copy_fixture()
        (target / "nested").mkdir()
        with self.assertRaises(ContractError):
            model.load_network_fixture(target)
        target = self._copy_fixture()
        (target / "extra.json").write_text("{}")
        with self.assertRaises(ContractError):
            model.load_network_fixture(target)
        with self.assertRaises(ContractError):
            model.load_network_fixture(Path(tempfile.gettempdir()) / "stage_k_network_absent_dir")

    def test_loader_rejects_a_tampered_manifest_binding(self) -> None:
        target = self._copy_fixture()
        manifest_path = target / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["bindings"]["observations.tsv"] = "0" * 64
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        with self.assertRaises(ContractError):
            model.load_network_fixture(target)

    def _copy_fixture(self) -> Path:
        temporary = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, temporary)
        target = Path(temporary) / "stage_k_network"
        shutil.copytree(FIXTURES, target)
        return target

    def test_fixture_contains_no_real_data_and_no_local_paths(self) -> None:
        payload = model.build_fixture_payload()
        for name, raw in payload.items():
            text = raw.decode("utf-8")
            for marker in model.REAL_DATA_MARKERS:
                self.assertNotIn(marker, text, f"{name} contains real-data marker {marker}")
            for marker in model.LOCAL_PATH_MARKERS:
                self.assertNotIn(marker, text, f"{name} contains local path marker {marker}")
        readme = payload["README.md"].decode()
        self.assertIn("not data", readme)
        self.assertIn("self-authored", readme)
        manifest = json.loads(payload["manifest.json"])
        self.assertFalse(manifest["real_data"])
        self.assertFalse(manifest["network_used"])
        self.assertEqual(manifest["license"], model.LICENSE_ID)
        self.assertEqual(manifest["data_provenance"], model.DATA_PROVENANCE)

    def test_check_fixture_reports_missing_directory(self) -> None:
        report = model.check_fixture(Path(tempfile.gettempdir()) / "stage_k_network_absent_dir")
        self.assertEqual(report["status"], "mismatch")
        self.assertIn("fixture directory is missing", report["errors"])


class OfflineBoundaryTests(unittest.TestCase):
    _FORBIDDEN_IMPORTS = frozenset(
        {"socket", "urllib", "http", "requests", "httpx", "ftplib", "telnetlib", "aiohttp", "urllib3"}
    )

    def test_module_never_imports_network_or_process_libraries(self) -> None:
        tree = ast.parse(MODULE_PATH.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], self._FORBIDDEN_IMPORTS)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module.split(".")[0], self._FORBIDDEN_IMPORTS)

    def test_module_has_no_network_calls_in_source(self) -> None:
        source = MODULE_PATH.read_text()
        for marker in ("urlopen", "requests.get", "requests.post", "http://", "https://pypi", "socket.socket"):
            self.assertNotIn(marker, source)
        self.assertIn("never opens a network connection", source)

    def test_exported_api_resolves(self) -> None:
        for name in model.__all__:
            self.assertTrue(hasattr(model, name), name)
            self.assertFalse(name.startswith("_"))
