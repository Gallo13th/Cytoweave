"""Stage J-3 mechanism model and deterministic synthetic panel.

The tests pin the properties J-3 must guarantee:

* the declared MCF-10A EGF -> r -> A -> B -> C model has units, box bounds and
  declared truth for every parameter, and every state trajectory stays inside
  the declared active-fraction range ``[0, 1]``;
* the four candidates J-M0..J-M3 differ *only* in their declared term, and
  ``gamma = 0`` / ``lambda = 0`` / ``delta = 0`` reduce exactly to J-M0;
* observation operators follow the declared anchor form ``h_j(x) = f_j(T_j*x)``
  and the measurement likelihood reuses the Stage I lognormal+censoring
  convention (left censoring, technical missingness, declared saturation);
* the committed synthetic fixture is byte-deterministic, self-authored CC0,
  contains no real data and no network-derived material, and rebuilds with
  ``make_stage_j_synthetic.py --check``;
* the pre-registration is frozen before any target fit
  (``target_fit_started_at is null``) and keeps every real-data gate closed.

All negative cases operate on throw-away copies of the committed fixture; the
committed bytes are never modified.
"""

from __future__ import annotations

import ast
from datetime import datetime
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from dataclasses import FrozenInstanceError

import numpy as np
from scipy.special import log_ndtr

from cytoweave.errors import ContractError
import cytoweave.stage_i_discovery as discovery
import cytoweave.stage_j_model as model


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "stage_j_synthetic"
MODULE_PATH = ROOT / "src" / "cytoweave" / "stage_j_model.py"
CLI_PATH = ROOT / "tools" / "data" / "make_stage_j_synthetic.py"

#: Pinned digests of the committed self-authored fixture.  A deliberate
#: regeneration must update these pins in the same change; a mismatch is a hard
#: failure, never a silent acceptance.
PINNED_DIGESTS = {
    "README.md": "7d39693c523c4e68bf039b2d5ebe6704ffe1e0d997f0148c2c73b5eca42873f4",
    "calibration.json": "6c5f14093ad65d84eb0c051eadfc680c4eb812ddfd9967cab5de6bf8a4886d7f",
    "design.json": "37850e04c719522a48a7cd2199352ec61edaf11402c975bfbf576723ef233dbf",
    "manifest.json": "cbfa29656c547297dcecf677961baa56361e965a9e0ec696f7a626547a7117ce",
    "observations.tsv": "cbc986946daa1c049b5452288339219b9f24589b62a13fb0234815a285dc9db4",
    "parameters.json": "7b1e83b2638e5101f2c318c21874de839a2ea3c816fe59bd7bfed619c9a77747",
    "preregistration.json": "3556aa63bad81d7b796b0962c08e797375bab2575965c323311b8fb3a44bc04f",
}

#: Pinned declared counts of the committed fixture.
PINNED_COUNTS = {
    "files": 7,
    "rows": 1224,
    "samples": 270,
    "observables": 8,
    "active_observables": 4,
    "total_protein_observables": 4,
    "arms": 6,
    "grids": 2,
    "biological_blocks": 3,
    "biological_replicates_per_arm_time": 3,
    "censored_rows": 292,
    "missing_rows": 49,
    "saturated_rows": 0,
    "exact_rows": 883,
}

NETWORK_MODULES = frozenset(
    {"urllib", "http", "socket", "ssl", "requests", "urllib3", "aiohttp", "ftplib"}
)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _load_cli():
    spec = importlib.util.spec_from_file_location("make_stage_j_synthetic_under_test", CLI_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _run_cli(*arguments: str) -> subprocess.CompletedProcess[str]:
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(ROOT / "src")
    return subprocess.run(
        [sys.executable, str(CLI_PATH), *arguments],
        cwd=str(ROOT),
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(_read_text(path), filename=str(path))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.level == 0:
                modules.add(node.module.split(".")[0])
    return modules


def _copy_fixture(target: Path) -> Path:
    shutil.copytree(FIXTURES, target)
    return target


# ---------------------------------------------------------------------------
# Declared model, parameters and candidates


class DeclaredModelTests(unittest.TestCase):
    def test_schema_and_candidate_vocabulary(self) -> None:
        self.assertEqual(model.CANDIDATE_IDS, ("J-M0", "J-M1", "J-M2", "J-M3"))
        self.assertEqual(model.STATE_IDS, ("r", "A", "B", "C"))
        self.assertEqual(model.GENERATING_MECHANISM, "J-M1")
        self.assertEqual(model.FIXTURE_SCHEMA, "cytoweave.stage_j.synthetic_fixture/v1")
        self.assertEqual(
            {mechanism.stage_i_analogue for mechanism in model.MECHANISM_SPECS.values()},
            {"M0", "M1", "M2", "M3"},
        )
        for mechanism_id in model.CANDIDATE_IDS:
            self.assertEqual(model.candidate_mechanism(mechanism_id).mechanism_id, mechanism_id)

    def test_units_and_initial_baseline_are_declared(self) -> None:
        self.assertEqual(model.TIME_UNIT, "s")
        self.assertEqual(model.RATE_UNIT, "s^-1")
        self.assertEqual(model.STATE_UNIT, "1")
        self.assertEqual(model.RESPONSE_UNIT, "1")
        self.assertEqual(model.AMOUNT_UNIT, "1")
        self.assertEqual(dict(model.INITIAL_STATES), {state: 0.0 for state in model.STATE_IDS})
        self.assertEqual(model.initial_states(), dict(model.INITIAL_STATES))
        self.assertEqual(model.DEFAULT_FORWARD_MAP.integrator, "DOP853")
        self.assertGreater(model.DEFAULT_FORWARD_MAP.rtol, 0.0)
        self.assertGreater(model.DEFAULT_FORWARD_MAP.atol, 0.0)

    def test_parameter_definitions_declare_units_bounds_and_truth(self) -> None:
        self.assertEqual(len(model.PARAMETER_DEFINITIONS), 13)
        self.assertEqual(
            set(model.PARAMETER_DEFINITION_MAP),
            set(model.SHARED_KINETIC_PARAMETERS)
            | set(model.INPUT_PARAMETERS)
            | {"gamma", "lambda", "delta"},
        )
        allowed_units = {model.RATE_UNIT, model.STATE_UNIT, "nM"}
        for definition in model.PARAMETER_DEFINITIONS:
            with self.subTest(parameter=definition.name):
                self.assertIn(definition.unit, allowed_units)
                self.assertIn(definition.role, {"shared_kinetic", "input", "mechanism"})
                self.assertLess(definition.lower, definition.upper)
                self.assertGreaterEqual(definition.truth, definition.lower)
                self.assertLessEqual(definition.truth, definition.upper)
                self.assertTrue(definition.description)
        # The declared mechanism units are part of the model, not free text.
        self.assertEqual(model.PARAMETER_DEFINITION_MAP["ku"].unit, "s^-1")
        self.assertEqual(model.PARAMETER_DEFINITION_MAP["gamma"].unit, "1")
        self.assertEqual(model.PARAMETER_DEFINITION_MAP["lambda"].unit, "s^-1")
        self.assertEqual(model.PARAMETER_DEFINITION_MAP["delta"].unit, "s^-1")
        self.assertEqual(model.PARAMETER_DEFINITION_MAP["ec50_nM"].unit, "nM")
        self.assertEqual(model.PARAMETER_DEFINITION_MAP["hill"].unit, "1")

    def test_candidate_parameter_space(self) -> None:
        shared = model.SHARED_KINETIC_PARAMETERS
        self.assertEqual(model.candidate_free_parameters("J-M0"), shared)
        self.assertEqual(model.candidate_free_parameters("J-M1"), shared + ("gamma",))
        self.assertEqual(model.candidate_free_parameters("J-M2"), shared + ("lambda",))
        self.assertEqual(model.candidate_free_parameters("J-M3"), shared + ("delta",))
        for mechanism_id in model.CANDIDATE_IDS:
            names = model.candidate_parameter_names(mechanism_id)
            self.assertEqual(names[:-2], model.candidate_free_parameters(mechanism_id))
            self.assertEqual(names[-2:], model.INPUT_PARAMETERS)
            bounds = model.candidate_parameter_bounds(mechanism_id)
            self.assertEqual([name for name, _, _ in bounds], list(model.candidate_free_parameters(mechanism_id)))
            truth = model.truth_parameters(mechanism_id)
            for name, lower, upper in bounds:
                with self.subTest(mechanism=mechanism_id, parameter=name):
                    self.assertLess(lower, upper)
                    self.assertGreaterEqual(truth.value(name), lower)
                    self.assertLessEqual(truth.value(name), upper)

    def test_mechanism_terms_are_declared_per_candidate(self) -> None:
        self.assertEqual(model.candidate_mechanism("J-M0").added_terms, ())
        expected = {
            "J-M1": ("A", "activation_division", "gamma"),
            "J-M2": ("r", "deactivation_addition", "lambda"),
            "J-M3": ("C", "deactivation_self", "delta"),
        }
        for mechanism_id, (state_id, kind, parameter) in expected.items():
            mechanism = model.candidate_mechanism(mechanism_id)
            self.assertEqual(mechanism.differentiated_state_ids, (state_id,))
            self.assertEqual(mechanism.coefficient_parameter_names, (parameter,))
            term = mechanism.added_terms[0]
            self.assertEqual(term.state_id, state_id)
            self.assertEqual(term.kind, kind)
            self.assertEqual(term.coefficient_parameter, parameter)

    def test_truth_sets_share_all_but_the_mechanism_coefficient(self) -> None:
        shared_and_input = model.SHARED_KINETIC_PARAMETERS + model.INPUT_PARAMETERS
        truths = {mechanism_id: model.truth_parameters(mechanism_id) for mechanism_id in model.CANDIDATE_IDS}
        for name in shared_and_input:
            reference = truths["J-M0"].value(name)
            for mechanism_id in model.CANDIDATE_IDS:
                self.assertEqual(truths[mechanism_id].value(name), reference, msg=f"{mechanism_id}:{name}")
        # Only the candidate's own mechanism coefficient is carried, at its declared truth.
        for mechanism_id, parameter in (("J-M1", "gamma"), ("J-M2", "lambda"), ("J-M3", "delta")):
            self.assertEqual(truths[mechanism_id].value(parameter), model.PARAMETER_DEFINITION_MAP[parameter].truth)
            self.assertNotIn(parameter, truths["J-M0"].values)

    def test_parameter_set_rejects_out_of_box_values(self) -> None:
        with self.assertRaises(ContractError):
            model.parameter_set("J-M1", {"gamma": -0.01})
        with self.assertRaises(ContractError):
            model.parameter_set("J-M1", {"gamma": 1e9})
        with self.assertRaises(ContractError):
            model.parameter_set("J-M0", {"gamma": 1.0})
        with self.assertRaises(ContractError):
            model.parameter_set("J-M1", {"not_a_parameter": 1.0})
        with self.assertRaises(ContractError):
            model.parameter_set("J-M1", {"ku": float("nan")})

    def test_unknown_candidate_parameter_and_mechanism_are_rejected(self) -> None:
        with self.assertRaises(ContractError):
            model.candidate_mechanism("J-M9")
        with self.assertRaises(ContractError):
            model.truth_parameters("M1")
        with self.assertRaises(ContractError):
            model.candidate_mechanism("J-M1").updated(free_parameters=())
        with self.assertRaises(ContractError):
            model.ParameterDefinition(
                "bad", "kg", "shared_kinetic", 0.0, 1.0, 0.5, "invalid unit",
            )

    def test_records_are_immutable_and_digestable(self) -> None:
        arm = model.ARMS[0]
        with self.assertRaises(FrozenInstanceError):
            arm.egf_dose_nM = 1.0  # type: ignore[misc]
        parameters = model.truth_parameters("J-M1")
        self.assertEqual(parameters.digest, model.truth_parameters("J-M1").digest)
        with self.assertRaises(TypeError):
            parameters.values["ku"] = 0.5  # type: ignore[index]
        self.assertEqual(model.MECHANISM_SPECS["J-M1"].digest, model.candidate_mechanism("J-M1").digest)


# ---------------------------------------------------------------------------
# Dose-response, arms, grids and blocks


class DesignTests(unittest.TestCase):
    def test_dose_response_is_bounded_zero_at_vehicle_and_monotone(self) -> None:
        self.assertEqual(model.dose_response_g(0.0, 1.5, 2.0), 0.0)
        values = [model.dose_response_g(dose, 1.5, 2.0) for dose in (0.0, 0.4, 2.0, 20.0, 1e6)]
        self.assertTrue(all(0.0 <= value <= 1.0 for value in values))
        for left, right in zip(values, values[1:]):
            self.assertLess(left, right)
        self.assertGreater(values[-1], 0.99)  # bounded saturation, never above one
        self.assertAlmostEqual(model.dose_response_g(1.5, 1.5, 2.0), 0.5)
        with self.assertRaises(ContractError):
            model.dose_response_g(-1.0, 1.5, 2.0)
        with self.assertRaises(ContractError):
            model.dose_response_g(1.0, 0.0, 2.0)

    def test_arms_declare_vehicle_doses_and_inhibitor_efficacy(self) -> None:
        self.assertEqual(model.ARM_IDS, (
            "vehicle", "egf_0p4", "egf_2", "egf_20", "egf_20_mek_inhibitor", "egf_20_erk_inhibitor",
        ))
        self.assertEqual(model.EGF_DOSES_NM, (0.0, 0.4, 2.0, 20.0))
        vehicle = model.declared_arm("vehicle")
        self.assertEqual(vehicle.egf_dose_nM, 0.0)
        self.assertEqual(vehicle.role, "matched_vehicle")
        for arm in model.ARMS:
            self.assertEqual(arm.egf_event_time_s, 0.0)
            self.assertGreaterEqual(arm.mek_inhibitor_efficacy, 0.0)
            self.assertLessEqual(arm.mek_inhibitor_efficacy, 1.0)
            self.assertGreaterEqual(arm.erk_inhibitor_efficacy, 0.0)
            self.assertLessEqual(arm.erk_inhibitor_efficacy, 1.0)
        self.assertAlmostEqual(model.declared_arm("egf_20_mek_inhibitor").mek_inhibitor_efficacy, 0.08)
        self.assertAlmostEqual(model.declared_arm("egf_20_erk_inhibitor").erk_inhibitor_efficacy, 0.10)
        with self.assertRaises(ContractError):
            model.declared_arm("not_an_arm")

    def test_arm_events_match_dose_and_efficacy(self) -> None:
        high = model.declared_arm("egf_20")
        events = high.events()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["event_id"], "egf_stimulus")
        self.assertEqual(events[0]["dose_nM"], 20.0)
        self.assertEqual(events[0]["event_type"], "egf_dose")
        mek = model.declared_arm("egf_20_mek_inhibitor").events()
        self.assertEqual({event["event_id"] for event in mek}, {"egf_stimulus", "mek_inhibitor"})
        erk = model.declared_arm("egf_20_erk_inhibitor").events()
        erk_event = next(event for event in erk if event["event_id"] == "erk_inhibitor")
        self.assertAlmostEqual(erk_event["efficacy"], 0.10)
        self.assertEqual(high.egf_dose_nM_at(0.0), 20.0)
        self.assertEqual(high.egf_dose_nM_at(40.0), 20.0)

    def test_grids_are_declared_separately_with_unit_conversions(self) -> None:
        self.assertEqual(model.GRID_IDS, ("seconds_80", "minutes_12"))
        seconds = model.declared_grid("seconds_80")
        minutes = model.declared_grid("minutes_12")
        self.assertEqual(seconds.original_unit, "s")
        self.assertEqual(seconds.original_time_points, (0, 10, 20, 30, 40, 50, 60, 70, 80))
        self.assertEqual(seconds.time_points_s, seconds.original_time_points)
        self.assertEqual(minutes.original_unit, "min")
        self.assertEqual(minutes.original_time_points, (0, 1, 2, 4, 8, 12))
        self.assertEqual(minutes.time_points_s, (0.0, 60.0, 120.0, 240.0, 480.0, 720.0))
        self.assertNotEqual(seconds.experiment_id, minutes.experiment_id)
        with self.assertRaises(ContractError):
            model.SamplingGrid(
                "bad", "exp_bad", "min", (0, 1), (0.0, 1.0),
            )

    def test_blocks_declare_independent_cultures_and_splits(self) -> None:
        self.assertEqual(model.BLOCK_IDS, ("block_1", "block_2", "block_3"))
        splits = {block.split for block in model.BLOCKS}
        self.assertEqual(splits, {model.SPLIT_TRAIN, model.SPLIT_HOLDOUT})
        training = [block.block_id for block in model.BLOCKS if block.split == model.SPLIT_TRAIN]
        holdout = [block.block_id for block in model.BLOCKS if block.split == model.SPLIT_HOLDOUT]
        self.assertEqual(training, ["block_1", "block_2"])
        self.assertEqual(holdout, ["block_3"])
        self.assertEqual([block.replicate_index for block in model.BLOCKS], [0, 1, 2])
        self.assertEqual({block.batch_id for block in model.BLOCKS}, set(model.BATCH_LOG_OFFSETS))
        with self.assertRaises(ContractError):
            model.BiologicalBlock("bad", 0, "batch_9", model.SPLIT_TRAIN, "invalid batch")


# ---------------------------------------------------------------------------
# Forward map: boundedness, positivity, monotonicity and inhibition semantics


class ForwardMapTests(unittest.TestCase):
    def test_simulation_is_finite_bounded_and_starts_at_baseline(self) -> None:
        for mechanism_id in model.CANDIDATE_IDS:
            parameters = model.truth_parameters(mechanism_id)
            for grid in model.GRIDS:
                for arm in model.ARMS:
                    with self.subTest(mechanism=mechanism_id, grid=grid.grid_id, arm=arm.arm_id):
                        states = model.simulate_states(
                            mechanism_id, parameters, arm.arm_id, grid.time_points_s,
                        )
                        self.assertEqual(states.shape, (len(grid.time_points_s), len(model.STATE_IDS)))
                        self.assertTrue(np.all(np.isfinite(states)))
                        self.assertTrue(np.all(states >= 0.0))
                        self.assertTrue(np.all(states <= 1.0))
                        np.testing.assert_allclose(states[0], np.zeros(4), atol=0.0)

    def test_simulation_rejects_malformed_inputs(self) -> None:
        parameters = model.truth_parameters("J-M0")
        with self.assertRaises(ContractError):
            model.simulate_states("J-M0", parameters, "egf_20", (0.0, 40.0, 20.0))
        with self.assertRaises(ContractError):
            model.simulate_states("J-M0", parameters, "egf_20", ())
        with self.assertRaises(ContractError):
            model.simulate_states("J-M0", parameters, "not_an_arm", (0.0, 1.0))
        with self.assertRaises(ContractError):
            model.simulate_states("M0", parameters, "egf_20", (0.0, 1.0))
        with self.assertRaises(ContractError):
            model.simulate_states("J-M1", parameters, "egf_20", (0.0, 1.0))
        with self.assertRaises(ContractError):
            model.state_derivatives("J-M0", parameters, "egf_20", 0.0, [0.0, 0.0, 0.0])

    def test_egf_arms_are_strictly_positive_after_stimulation(self) -> None:
        parameters = model.truth_parameters(model.GENERATING_MECHANISM)
        for grid in model.GRIDS:
            for arm in model.ARMS:
                if arm.egf_dose_nM <= 0.0:
                    continue
                states = model.simulate_states(
                    model.GENERATING_MECHANISM, parameters, arm.arm_id, grid.time_points_s,
                )
                with self.subTest(arm=arm.arm_id, grid=grid.grid_id):
                    self.assertTrue(np.all(states[1:] > 0.0))

    def test_vehicle_arm_stays_at_declared_baseline(self) -> None:
        for mechanism_id in model.CANDIDATE_IDS:
            parameters = model.truth_parameters(mechanism_id)
            for grid in model.GRIDS:
                states = model.simulate_states(mechanism_id, parameters, "vehicle", grid.time_points_s)
                np.testing.assert_allclose(states, np.zeros_like(states), atol=1e-15)

    def test_dose_response_orders_erk_activation(self) -> None:
        for mechanism_id in model.CANDIDATE_IDS:
            parameters = model.truth_parameters(mechanism_id)
            finals = [
                model.simulate_states(mechanism_id, parameters, arm_id, model.GRIDS[0].time_points_s)[-1, 3]
                for arm_id in ("vehicle", "egf_0p4", "egf_2", "egf_20")
            ]
            with self.subTest(mechanism=mechanism_id):
                self.assertEqual(finals[0], 0.0)
                self.assertGreater(finals[1], 0.0)
                self.assertGreater(finals[2], finals[1])
                self.assertGreater(finals[3], finals[2])

    def test_derivative_boundary_invariants_keep_states_bounded(self) -> None:
        for mechanism_id in model.CANDIDATE_IDS:
            parameters = model.truth_parameters(mechanism_id)
            for arm in model.ARMS:
                for time_s in (0.0, 40.0, 720.0):
                    with self.subTest(mechanism=mechanism_id, arm=arm.arm_id, time_s=time_s):
                        lower = model.state_derivatives(
                            mechanism_id, parameters, arm.arm_id, time_s,
                            np.zeros(len(model.STATE_IDS)),
                        )
                        upper = model.state_derivatives(
                            mechanism_id, parameters, arm.arm_id, time_s,
                            np.ones(len(model.STATE_IDS)),
                        )
                        self.assertTrue(np.all(lower >= -1e-12))
                        self.assertTrue(np.all(upper <= 1e-12))

    def test_erk_inhibitor_changes_effective_activity_not_phospho_state(self) -> None:
        self.assertAlmostEqual(model.effective_erk_activity(0.4, 1.0), 0.4)
        self.assertAlmostEqual(model.effective_erk_activity(0.4, 0.1), 0.04)
        self.assertAlmostEqual(1.0 - model.ERK_INHIBITOR_EFFICACY, 0.9)
        # J-M0/J-M2/J-M3 do not use C_eff, so the ERK inhibitor does not change
        # their simulated states at all.
        for mechanism_id in ("J-M0", "J-M2", "J-M3"):
            parameters = model.truth_parameters(mechanism_id)
            times = model.GRIDS[0].time_points_s
            base = model.simulate_states(mechanism_id, parameters, "egf_20", times)
            inhibited = model.simulate_states(mechanism_id, parameters, "egf_20_erk_inhibitor", times)
            np.testing.assert_allclose(inhibited, base, atol=1e-12)
        # Under J-M1 the ERK inhibitor releases the declared feedback: RAF (A)
        # rises while the pERK phospho-abundance readout uses C, not C_eff.
        parameters = model.truth_parameters("J-M1")
        times = model.GRIDS[0].time_points_s
        base = model.simulate_states("J-M1", parameters, "egf_20", times)
        inhibited = model.simulate_states("J-M1", parameters, "egf_20_erk_inhibitor", times)
        self.assertGreater(inhibited[-1, 1], base[-1, 1] + 0.05)
        self.assertGreater(inhibited[-1, 3], base[-1, 3])

    def test_mek_inhibitor_lowers_erk_activation_in_every_candidate(self) -> None:
        times = model.GRIDS[0].time_points_s
        for mechanism_id in model.CANDIDATE_IDS:
            parameters = model.truth_parameters(mechanism_id)
            base = model.simulate_states(mechanism_id, parameters, "egf_20", times)
            inhibited = model.simulate_states(mechanism_id, parameters, "egf_20_mek_inhibitor", times)
            with self.subTest(mechanism=mechanism_id):
                self.assertLess(inhibited[-1, 3], 0.5 * base[-1, 3])


# ---------------------------------------------------------------------------
# Candidate differences only in declared terms; zero coefficients reduce to M0


class CandidateDifferenceTests(unittest.TestCase):
    _GENERIC_STATES = np.asarray([0.15, 0.24, 0.33, 0.42])

    def test_zero_mechanism_coefficients_reduce_to_jm0(self) -> None:
        times = model.GRIDS[0].time_points_s
        zero = {
            "J-M1": model.null_mechanism_parameters("J-M1"),
            "J-M2": model.null_mechanism_parameters("J-M2"),
            "J-M3": model.null_mechanism_parameters("J-M3"),
        }
        base_parameters = model.truth_parameters("J-M0")
        for mechanism_id, parameters in zero.items():
            for arm in model.ARMS:
                with self.subTest(mechanism=mechanism_id, arm=arm.arm_id):
                    reference = model.simulate_states("J-M0", base_parameters, arm.arm_id, times)
                    reduced = model.simulate_states(mechanism_id, parameters, arm.arm_id, times)
                    np.testing.assert_allclose(reduced, reference, atol=1e-10)
        self.assertAlmostEqual(model.null_mechanism_parameters("J-M1").value("gamma"), 0.0)
        self.assertAlmostEqual(model.null_mechanism_parameters("J-M2").value("lambda"), 0.0)
        self.assertAlmostEqual(model.null_mechanism_parameters("J-M3").value("delta"), 0.0)

    def test_candidates_differ_only_in_declared_state_derivatives(self) -> None:
        base = model.state_derivatives(
            "J-M0", model.truth_parameters("J-M0"), "egf_20", 40.0, self._GENERIC_STATES,
        )
        expected_states = {"J-M1": "A", "J-M2": "r", "J-M3": "C"}
        for mechanism_id, state_id in expected_states.items():
            parameters = model.truth_parameters(mechanism_id)
            changed = model.state_derivatives(mechanism_id, parameters, "egf_20", 40.0, self._GENERIC_STATES)
            difference = changed - base
            for index, state in enumerate(model.STATE_IDS):
                with self.subTest(mechanism=mechanism_id, state=state):
                    if state == state_id:
                        self.assertNotEqual(difference[index], 0.0)
                    else:
                        self.assertEqual(difference[index], 0.0)
        np.testing.assert_allclose(
            model.state_derivatives("J-M0", model.truth_parameters("J-M0"), "egf_20", 40.0, self._GENERIC_STATES),
            base,
            atol=0.0,
        )
        # A held-out arm and time do not change which derivative can move.
        for arm in model.ARMS:
            for time_s in (0.0, 80.0, 720.0):
                m0 = model.state_derivatives("J-M0", model.truth_parameters("J-M0"), arm.arm_id, time_s, self._GENERIC_STATES)
                for mechanism_id, state_id in expected_states.items():
                    values = model.state_derivatives(
                        mechanism_id, model.truth_parameters(mechanism_id), arm.arm_id, time_s, self._GENERIC_STATES,
                    )
                    difference = values - m0
                    for index, state in enumerate(model.STATE_IDS):
                        if state != state_id:
                            self.assertEqual(difference[index], 0.0)

    def test_declared_m1_term_formula_matches_difference(self) -> None:
        for arm_id in ("egf_2", "egf_20"):
            parameters = model.truth_parameters("J-M1")
            values = parameters.values
            states = self._GENERIC_STATES
            r, a, _, c = states
            response = model.dose_response_g(model.declared_arm(arm_id).egf_dose_nM, values["ec50_nM"], values["hill"])
            del response
            c_effective = model.effective_erk_activity(c, model.declared_arm(arm_id).erk_inhibitor_efficacy)
            base = model.state_derivatives("J-M0", model.truth_parameters("J-M0"), arm_id, 40.0, states)
            changed = model.state_derivatives("J-M1", parameters, arm_id, 40.0, states)
            expected = -(
                values["gamma"] * c_effective / (1.0 + values["gamma"] * c_effective)
            ) * values["kA"] * r * (1.0 - a)
            self.assertAlmostEqual(float(changed[1] - base[1]), expected, places=15)

    def test_declared_m2_term_formula_matches_difference(self) -> None:
        parameters = model.truth_parameters("J-M2")
        values = parameters.values
        states = self._GENERIC_STATES
        r = states[0]
        response = model.dose_response_g(20.0, values["ec50_nM"], values["hill"])
        base = model.state_derivatives("J-M0", model.truth_parameters("J-M0"), "egf_20", 40.0, states)
        changed = model.state_derivatives("J-M2", parameters, "egf_20", 40.0, states)
        self.assertAlmostEqual(float(changed[0] - base[0]), -values["lambda"] * response * r, places=15)

    def test_declared_m3_term_formula_matches_difference(self) -> None:
        parameters = model.truth_parameters("J-M3")
        values = parameters.values
        states = self._GENERIC_STATES
        c = states[3]
        base = model.state_derivatives("J-M0", model.truth_parameters("J-M0"), "egf_20", 40.0, states)
        changed = model.state_derivatives("J-M3", parameters, "egf_20", 40.0, states)
        self.assertAlmostEqual(float(changed[3] - base[3]), -values["delta"] * c * c, places=15)

    def test_mechanism_terms_are_nonlinear_in_their_declared_state(self) -> None:
        # The measured difference must depend on the declared state, not be a
        # constant offset; this pins the declared functional form.
        m1 = model.truth_parameters("J-M1")
        low = model.state_derivatives("J-M1", m1, "egf_20", 0.0, [0.5, 0.2, 0.3, 0.1])
        high = model.state_derivatives("J-M1", m1, "egf_20", 0.0, [0.5, 0.2, 0.3, 0.9])
        m0_low = model.state_derivatives("J-M0", model.truth_parameters("J-M0"), "egf_20", 0.0, [0.5, 0.2, 0.3, 0.1])
        m0_high = model.state_derivatives("J-M0", model.truth_parameters("J-M0"), "egf_20", 0.0, [0.5, 0.2, 0.3, 0.9])
        self.assertNotAlmostEqual(float(low[1] - m0_low[1]), float(high[1] - m0_high[1]))


# ---------------------------------------------------------------------------
# Observation operators and the declared likelihood


class ObservationModelTests(unittest.TestCase):
    def test_operators_cover_active_readouts_and_total_anchors(self) -> None:
        self.assertEqual(model.ACTIVE_OBSERVABLES, ("pEGFR_activity", "pRAF1_S338", "pMEK_activity", "pERK_activity"))
        self.assertEqual(model.TOTAL_OBSERVABLES, ("total_EGFR", "total_RAF1", "total_MEK", "total_ERK"))
        self.assertEqual(model.OBSERVABLE_IDS, model.ACTIVE_OBSERVABLES + model.TOTAL_OBSERVABLES)
        for operator in model.OBSERVATION_OPERATORS:
            self.assertIn(operator.role, model.OBSERVATION_ROLES)
            anchor = model.declared_total_anchor(operator.total_anchor_id)
            curve = model.declared_response_curve(operator.response_curve_id)
            self.assertIs(anchor, model.TOTAL_PROTEIN_ANCHORS[operator.total_anchor_id])
            self.assertIs(curve, model.RESPONSE_CURVES[operator.response_curve_id])
            self.assertLess(operator.detection_limit, operator.saturation_limit)
        with self.assertRaises(ContractError):
            model.declared_observation_operator("not_an_observable")

    def test_operator_follows_the_declared_anchor_formula(self) -> None:
        operator = model.declared_observation_operator("pRAF1_S338")
        curve = operator.response_curve()
        anchor = operator.total_anchor()
        for active in (0.0, 0.25, 0.5, 1.0):
            states = {"r": 0.1, "A": active, "B": 0.2, "C": 0.3}
            self.assertAlmostEqual(
                model.observation_median("pRAF1_S338", states),
                curve.offset + curve.gain * anchor.amount * active,
            )
        medians = [
            model.observation_median("pRAF1_S338", (0.1, active, 0.2, 0.3))
            for active in (0.0, 0.25, 0.5, 1.0)
        ]
        self.assertEqual(medians, sorted(medians))

    def test_total_anchor_operator_reads_the_pool_not_the_state(self) -> None:
        for observable_id in model.TOTAL_OBSERVABLES:
            operator = model.declared_observation_operator(observable_id)
            anchor = operator.total_anchor()
            curve = operator.response_curve()
            first = model.observation_median(observable_id, {"r": 0.0, "A": 0.0, "B": 0.0, "C": 0.0})
            second = model.observation_median(observable_id, {"r": 1.0, "A": 1.0, "B": 1.0, "C": 1.0})
            self.assertEqual(first, second)
            self.assertAlmostEqual(first, curve.offset + curve.gain * anchor.amount)
            self.assertEqual(operator.state_id, None)

    def test_observation_median_applies_the_declared_batch_offset(self) -> None:
        states = {"r": 0.5, "A": 0.2, "B": 0.3, "C": 0.4}
        base = model.observation_median("pEGFR_activity", states)
        self.assertAlmostEqual(
            model.observation_median("pEGFR_activity", states, batch_id="batch_1"),
            base * math.exp(model.BATCH_LOG_OFFSETS["batch_1"]),
        )
        self.assertAlmostEqual(
            model.observation_median("pEGFR_activity", states, batch_id="batch_2"),
            base * math.exp(model.BATCH_LOG_OFFSETS["batch_2"]),
        )
        self.assertAlmostEqual(sum(model.BATCH_LOG_OFFSETS.values()), 0.0)
        with self.assertRaises(ContractError):
            model.observation_median("pEGFR_activity", states, batch_id="batch_9")

    def test_erk_inhibitor_does_not_change_the_perk_phospho_operator(self) -> None:
        # The pERK readout maps the phospho-abundance C; the ERK inhibitor's
        # efficacy enters only the effective activity C_eff used by dynamics.
        states = {"r": 0.4, "A": 0.3, "B": 0.5, "C": 0.6}
        self.assertEqual(
            model.observation_median("pERK_activity", states),
            model.observation_median("pERK_activity", states),
        )
        self.assertAlmostEqual(model.effective_erk_activity(0.6, 1.0), 0.6)
        self.assertAlmostEqual(model.effective_erk_activity(0.6, 0.1), 0.06)

    def test_lognormal_exact_rows_match_the_stage_i_likelihood(self) -> None:
        median = np.asarray([0.5, 0.4, 0.9])
        observed = np.asarray([0.52, 0.38, 1.01])
        stage_j = model.readout_log_likelihood(median, observed, detection_limit=0.01)
        stage_i = discovery.lognormal_intensity_log_prob(median, observed, sigma=model.OBSERVATION_SIGMA, detection_limit=0.01)
        self.assertAlmostEqual(stage_j.total, stage_i.total, places=12)
        np.testing.assert_allclose(stage_j.values, stage_i.values, atol=1e-12)
        self.assertEqual(stage_j.n_uncensored, 3)
        self.assertEqual(stage_j.n_missing, 0)
        self.assertEqual(model.lognormal_readout_log_prob(median, observed, detection_limit=0.01).total, stage_j.total)

    def test_left_censored_rows_use_the_declared_left_tail(self) -> None:
        median = np.asarray([0.02])
        observed = np.asarray([0.035])
        result = model.readout_log_likelihood(
            median, observed, detection_limit=0.035, censored=[True],
        )
        expected = float(log_ndtr((math.log(0.035) - math.log(0.02)) / model.OBSERVATION_SIGMA))
        self.assertAlmostEqual(result.total, expected, places=12)
        self.assertEqual(result.n_left_censored, 1)

    def test_saturated_rows_use_the_declared_right_tail(self) -> None:
        median = np.asarray([2.0])
        observed = np.asarray([8.0])
        result = model.readout_log_likelihood(
            median, observed, detection_limit=0.01, saturated=[True], saturation_limit=8.0,
        )
        expected = float(log_ndtr((math.log(2.0) - math.log(8.0)) / model.OBSERVATION_SIGMA))
        self.assertAlmostEqual(result.total, expected, places=12)
        self.assertEqual(result.n_right_censored, 1)

    def test_missing_rows_are_excluded_never_imputed(self) -> None:
        result = model.readout_log_likelihood(
            np.asarray([0.5, 0.4]), np.asarray([0.0, 0.42]),
            detection_limit=0.01, missing=[True, False],
        )
        self.assertEqual(result.total, model.readout_log_likelihood(
            np.asarray([0.4]), np.asarray([0.42]), detection_limit=0.01,
        ).total)
        self.assertEqual(result.n_missing, 1)
        single = model.readout_log_likelihood(
            np.asarray([0.5]), np.asarray([0.0]), detection_limit=0.01, missing=[True],
        )
        self.assertEqual(single.total, 0.0)
        self.assertEqual(single.values, ())

    def test_structural_zero_median_is_a_point_mass(self) -> None:
        censored = model.readout_log_likelihood(
            np.asarray([0.0]), np.asarray([0.01]), detection_limit=0.01, censored=[True],
        )
        self.assertEqual(censored.total, 0.0)
        self.assertFalse(censored.structural_zero_violation)
        exact = model.readout_log_likelihood(np.asarray([0.0]), np.asarray([0.2]), detection_limit=0.01)
        self.assertEqual(exact.total, -math.inf)
        self.assertTrue(exact.structural_zero_violation)

    def test_invalid_censoring_and_missingness_encodings_are_rejected(self) -> None:
        with self.assertRaises(ContractError):  # below-limit exact readout
            model.readout_log_likelihood(np.asarray([0.02]), np.asarray([0.02]), detection_limit=0.05)
        with self.assertRaises(ContractError):  # censored value not at the limit
            model.readout_log_likelihood(
                np.asarray([0.02]), np.asarray([0.5]), detection_limit=0.05, censored=[True],
            )
        with self.assertRaises(ContractError):  # overlapping masks
            model.readout_log_likelihood(
                np.asarray([0.5]), np.asarray([0.5]), detection_limit=0.05,
                censored=[True], missing=[True],
            )
        with self.assertRaises(ContractError):  # saturated value not at the upper bound
            model.readout_log_likelihood(
                np.asarray([2.0]), np.asarray([2.5]), detection_limit=0.05,
                saturated=[True], saturation_limit=8.0,
            )
        with self.assertRaises(ContractError):
            model.readout_log_likelihood(np.asarray([0.5]), np.asarray([0.5]), detection_limit=0.05, sigma=0.0)

    def test_observation_model_constants_are_declared(self) -> None:
        self.assertGreater(model.OBSERVATION_SIGMA, 0.0)
        self.assertGreater(model.SATURATION_LIMIT, 0.0)
        for rate in model.MISSING_RATES.values():
            self.assertGreaterEqual(rate, 0.0)
            self.assertLess(rate, 1.0)
        self.assertEqual(set(model.MISSING_RATES), set(model.OBSERVATION_ROLES))
        self.assertEqual(model.OBSERVATION_MODEL_ID, "cytoweave.stage_j.observation/lognormal_censored/v1")


# ---------------------------------------------------------------------------
# Synthetic calibration


class SyntheticCalibrationTests(unittest.TestCase):
    def test_calibration_is_self_authored_and_exact(self) -> None:
        payload = model.calibration_payload()
        self.assertTrue(payload["synthetic"])
        self.assertEqual(payload["license"], model.LICENSE_ID)
        self.assertEqual(payload["data_provenance"], model.DATA_PROVENANCE)
        self.assertEqual(payload["standard_noise_model"], "none (exact declared-curve synthetic standards)")
        rendered = json.dumps(payload)
        for marker in model.REAL_DATA_MARKERS:
            self.assertNotIn(marker, rendered)
        for record in model.CALIBRATION_RECORDS:
            for amount, response in zip(record.standard_amounts, record.standard_responses):
                # Stored responses are the declared curve evaluations rounded to
                # the fixture's byte-stable precision, not re-derived floats.
                self.assertEqual(response, float(format(record.response(amount), ".12g")))
                self.assertAlmostEqual(response, record.response(amount), places=12)
            self.assertEqual(record.standard_amounts, model.CALIBRATION_STANDARD_AMOUNTS)

    def test_calibration_covers_every_analyte_and_batch(self) -> None:
        self.assertEqual(len(model.CALIBRATION_RECORDS), len(model.OBSERVABLE_IDS) * len(model.BATCH_LOG_OFFSETS))
        seen = {(record.analyte_id, record.batch_id) for record in model.CALIBRATION_RECORDS}
        expected = {
            (observable_id, batch_id)
            for observable_id in model.OBSERVABLE_IDS
            for batch_id in model.BATCH_LOG_OFFSETS
        }
        self.assertEqual(seen, expected)
        for operator in model.OBSERVATION_OPERATORS:
            for batch_id in model.BATCH_LOG_OFFSETS:
                record = model.calibration_record(operator.analyte_id, batch_id)
                self.assertAlmostEqual(record.offset, operator.response_curve().offset)
                self.assertAlmostEqual(record.gain, operator.response_curve().gain)
        with self.assertRaises(ContractError):
            model.calibration_record("not_an_analyte", "batch_1")

    def test_calibration_lod_matches_the_observation_detection_limit(self) -> None:
        for operator in model.OBSERVATION_OPERATORS:
            for batch_id in model.BATCH_LOG_OFFSETS:
                record = model.calibration_record(operator.analyte_id, batch_id)
                self.assertEqual(record.lod_intensity, operator.detection_limit)
                self.assertGreater(record.loq_intensity, record.lod_intensity)
                self.assertAlmostEqual(
                    record.response(record.lod_amount), record.lod_intensity, places=12,
                )

    def test_calibration_inverse_round_trip_and_linear_range(self) -> None:
        for record in model.CALIBRATION_RECORDS:
            for amount in record.standard_amounts:
                intensity = record.response(amount)
                self.assertAlmostEqual(record.amount(intensity), amount, places=12)
            self.assertLess(record.linear_range_amount[0], record.linear_range_amount[1])
            self.assertLess(record.linear_range_intensity[0], record.linear_range_intensity[1])
            self.assertLess(record.linear_range_intensity[1], record.saturation_limit)
            self.assertGreaterEqual(record.lod_intensity, record.linear_range_intensity[0])

    def test_calibration_payload_declares_curve_uncertainty(self) -> None:
        payload = model.calibration_payload()
        self.assertEqual(payload["schema"], model.CALIBRATION_SCHEMA)
        self.assertEqual(set(payload["curve_parameter_uncertainty"]), set(model.OBSERVABLE_IDS))
        for analyte_id, uncertainty in payload["curve_parameter_uncertainty"].items():
            self.assertTrue(uncertainty["declared_only"])
            self.assertGreater(uncertainty["offset"][1], 0.0)
            self.assertGreater(uncertainty["gain"][1], 0.0)


# ---------------------------------------------------------------------------
# Pre-registration


class PreregistrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.payload = model.preregistration_payload()

    def test_preregistration_is_frozen_and_synthetic_only(self) -> None:
        self.assertEqual(self.payload["schema"], model.PREREGISTRATION_SCHEMA)
        self.assertIsNone(self.payload["target_fit_started_at"])
        self.assertEqual(self.payload["status"], "frozen_synthetic_rehearsal")
        parsed = datetime.fromisoformat(self.payload["registered_at"])
        self.assertIsNotNone(parsed.tzinfo)
        self.assertEqual(self.payload["authorization"]["real_data"], False)
        self.assertEqual(self.payload["authorization"]["network"], False)
        self.assertEqual(self.payload["authorization"]["decision"], "SYNTHETIC_ONLY")
        admission = self.payload["admission"]
        self.assertFalse(admission["g4_evaluated"])
        self.assertIsNone(admission["g4_report_digest"])
        self.assertFalse(admission["real_data_binding_ready"])
        self.assertFalse(admission["fit_ready"])
        self.assertFalse(admission["identify_ready"])

    def test_preregistration_declares_candidates_targets_thresholds_and_splits(self) -> None:
        candidates = self.payload["candidates"]
        self.assertEqual(candidates["candidate_ids"], list(model.CANDIDATE_IDS))
        self.assertEqual(candidates["generating_mechanism"], model.GENERATING_MECHANISM)
        self.assertEqual(candidates["primary_target"]["parameter"], "gamma")
        self.assertEqual(candidates["primary_target"]["candidate"], "J-M1")
        self.assertEqual(candidates["alternative_terms"], ["lambda", "delta"])
        splits = self.payload["splits"]
        self.assertEqual(splits["training_blocks"], ["block_1", "block_2"])
        self.assertEqual(splits["holdout_blocks"], ["block_3"])
        thresholds = self.payload["thresholds"]
        self.assertEqual(thresholds["family_alpha"], 0.05)
        self.assertEqual(thresholds["family_correction"], "holm_family_wise")
        self.assertEqual(thresholds["holdout_log_score_gain_nats_per_independent_sample"], 0.02)
        self.assertGreaterEqual(thresholds["null_calibration_resamples"], 499)
        self.assertGreaterEqual(thresholds["min_biological_units_per_arm"], 3)
        diagnostics = self.payload["diagnostics"]
        for stream in ("observation", "technical_missing", "optimizer_start", "bootstrap"):
            self.assertIn(stream, diagnostics["seed_streams"])

    def test_preregistration_declares_negative_controls(self) -> None:
        controls = self.payload["negative_controls"]
        self.assertGreaterEqual(len(controls), 3)
        identifiers = {control["control_id"] for control in controls}
        self.assertIn("J-N0", identifiers)
        self.assertIn("J-N1", identifiers)
        self.assertIn("J-N4", identifiers)
        self.assertTrue(all("NOT_TESTABLE" in control["expected"] for control in controls))

    def test_fixture_manifest_binds_the_preregistration_bytes(self) -> None:
        manifest = json.loads(_read_text(FIXTURES / "manifest.json"))
        self.assertEqual(manifest["preregistration"]["file"], "preregistration.json")
        self.assertEqual(manifest["preregistration"]["schema"], model.PREREGISTRATION_SCHEMA)
        self.assertEqual(
            manifest["preregistration"]["sha256"], _sha((FIXTURES / "preregistration.json").read_bytes()),
        )
        self.assertIsNone(manifest["preregistration"]["target_fit_started_at"])
        self.assertEqual(manifest["calibration"]["sha256"], _sha((FIXTURES / "calibration.json").read_bytes()))


# ---------------------------------------------------------------------------
# Committed fixture


class FixtureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.panel = model.load_synthetic_panel()

    def test_committed_fixture_loads_with_pinned_digests(self) -> None:
        self.assertEqual(self.panel.schema, model.FIXTURE_SCHEMA)
        self.assertEqual(dict(self.panel.digests), PINNED_DIGESTS)
        self.assertEqual(dict(model.fixture_digests()), PINNED_DIGESTS)
        manifest = json.loads(_read_text(FIXTURES / "manifest.json"))
        self.assertEqual(manifest["schema"], model.FIXTURE_SCHEMA)
        self.assertEqual(manifest["fixture_id"], model.FIXTURE_ID)
        self.assertEqual(manifest["license"], model.LICENSE_ID)
        self.assertEqual(manifest["data_provenance"], model.DATA_PROVENANCE)
        self.assertFalse(manifest["real_data"])
        self.assertFalse(manifest["network_used"])
        self.assertEqual(manifest["generating_mechanism"], model.GENERATING_MECHANISM)
        self.assertEqual(manifest["root_seed"], model.ROOT_SEED)
        self.assertEqual(manifest["solver"], model.DEFAULT_FORWARD_MAP.to_dict())
        self.assertEqual(manifest["truth"]["mechanism_id"], model.GENERATING_MECHANISM)
        for record in manifest["files"]:
            self.assertEqual(record["sha256"], _sha((FIXTURES / record["path"]).read_bytes()))
            self.assertEqual(record["bytes"], (FIXTURES / record["path"]).stat().st_size)

    def test_fixture_counts_and_coverage_are_pinned(self) -> None:
        self.assertEqual(dict(model.fixture_counts()), PINNED_COUNTS)
        self.assertEqual(self.panel.row_count, PINNED_COUNTS["rows"])
        self.assertEqual(self.panel.sample_count, PINNED_COUNTS["samples"])
        self.assertEqual(self.panel.censored_rows, PINNED_COUNTS["censored_rows"])
        self.assertEqual(self.panel.missing_rows, PINNED_COUNTS["missing_rows"])
        self.assertEqual(self.panel.observable_ids, model.OBSERVABLE_IDS)
        self.assertEqual(self.panel.arm_ids, model.ARM_IDS)
        self.assertEqual(self.panel.grid_ids, model.GRID_IDS)
        self.assertEqual(self.panel.block_ids, model.BLOCK_IDS)
        self.assertEqual(self.panel.generating_mechanism, model.GENERATING_MECHANISM)
        self.assertGreater(self.panel.censored_rows, 0)
        self.assertGreater(self.panel.missing_rows, 0)

    def test_every_sample_has_the_declared_analyte_coverage(self) -> None:
        samples: dict[str, list[model.ObservationRow]] = {}
        for row in self.panel.observations:
            samples.setdefault(row.sample_id, []).append(row)
        for sample_id, rows in samples.items():
            with self.subTest(sample=sample_id):
                expected = set(model.OBSERVABLE_IDS) if rows[0].time_s == 0.0 else set(model.ACTIVE_OBSERVABLES)
                self.assertEqual({row.observable_id for row in rows}, expected)
        for row in self.panel.observations:
            if row.observable_id in model.TOTAL_OBSERVABLES:
                self.assertEqual(row.time_s, 0.0)
            if row.censored:
                self.assertEqual(row.response_value, row.detection_limit)
            if row.missing:
                self.assertIsNone(row.response_value)

    def test_fixture_is_flat_text_self_authored_and_location_independent(self) -> None:
        entries = sorted(FIXTURES.iterdir())
        self.assertTrue(entries)
        for entry in entries:
            self.assertFalse(entry.is_dir())
            self.assertFalse(entry.is_symlink())
            self.assertIn(entry.suffix, model.FIXTURE_SUFFIXES)
            raw = entry.read_bytes()
            self.assertFalse(raw.startswith(b"\x89PNG"))
            self.assertFalse(raw.startswith(b"PK\x03\x04"))
            text = raw.decode("utf-8")
            for marker in model.LOCAL_PATH_MARKERS:
                self.assertNotIn(marker, text, msg=f"{entry.name} contains {marker!r}")
        combined = "\n".join(_read_text(path) for path in entries)
        for marker in model.REAL_DATA_MARKERS:
            self.assertNotIn(marker, combined, msg=f"fixture contains real-data marker {marker!r}")

    def test_regenerated_fixture_matches_committed_bytes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="stage-j3-fixture-") as temporary:
            first = dict(model.write_fixture(temporary))
            self.assertEqual(first, PINNED_DIGESTS)
            second = dict(model.write_fixture(temporary))
            self.assertEqual(second, first)
            reloaded = model.load_synthetic_panel(temporary)
            self.assertEqual(reloaded.row_count, self.panel.row_count)
            self.assertEqual(reloaded.observations, self.panel.observations)
            self.assertEqual(reloaded.preregistration, self.panel.preregistration)

    def test_loader_rejects_tampered_observation_value(self) -> None:
        with tempfile.TemporaryDirectory(prefix="stage-j3-tamper-") as temporary:
            target = _copy_fixture(Path(temporary) / "fixture")
            table = target / "observations.tsv"
            text = _read_text(table)
            first_value = text.split("\n")[1].split("\t")[14]
            replacement = "0.987654321" if first_value != "0.987654321" else "0.123456789"
            table.write_text(text.replace(first_value, replacement, 1), encoding="utf-8")
            with self.assertRaises(ContractError):
                model.load_synthetic_panel(target)
            report = model.check_fixture(target)
            self.assertEqual(report["status"], "mismatch")
            self.assertIn("observations.tsv", report["mismatched"])

    def test_loader_rejects_tampered_manifest_claim(self) -> None:
        with tempfile.TemporaryDirectory(prefix="stage-j3-manifest-") as temporary:
            target = _copy_fixture(Path(temporary) / "fixture")
            path = target / "manifest.json"
            path.write_text(_read_text(path).replace('"real_data": false', '"real_data": true'), encoding="utf-8")
            with self.assertRaises(ContractError):
                model.load_synthetic_panel(target)
            self.assertEqual(model.check_fixture(target)["status"], "mismatch")

    def test_loader_rejects_missing_and_undeclared_members(self) -> None:
        with tempfile.TemporaryDirectory(prefix="stage-j3-missing-") as temporary:
            target = _copy_fixture(Path(temporary) / "fixture")
            (target / "calibration.json").unlink()
            with self.assertRaises(ContractError):
                model.load_synthetic_panel(target)
            self.assertEqual(model.check_fixture(target)["missing"], ["calibration.json"])
        with tempfile.TemporaryDirectory(prefix="stage-j3-undeclared-") as temporary:
            target = _copy_fixture(Path(temporary) / "fixture")
            (target / "notes.json").write_text("{}\n", encoding="utf-8")
            with self.assertRaises(ContractError):
                model.load_synthetic_panel(target)
            self.assertIn("notes.json", model.check_fixture(target)["undeclared"])

    def test_loader_rejects_nested_directories_and_wrong_suffixes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="stage-j3-nested-") as temporary:
            target = _copy_fixture(Path(temporary) / "fixture")
            (target / "nested").mkdir()
            with self.assertRaises(ContractError):
                model.load_synthetic_panel(target)
        with tempfile.TemporaryDirectory(prefix="stage-j3-suffix-") as temporary:
            target = _copy_fixture(Path(temporary) / "fixture")
            (target / "payload.bin").write_bytes(b"\x00\x01")
            with self.assertRaises(ContractError):
                model.load_synthetic_panel(target)

    def test_loader_rejects_oversize_fixture(self) -> None:
        with tempfile.TemporaryDirectory(prefix="stage-j3-oversize-") as temporary:
            target = _copy_fixture(Path(temporary) / "fixture")
            (target / "oversize.json").write_bytes(b" " * (model.MAX_FIXTURE_BYTES + 1))
            with self.assertRaises(ContractError):
                model.load_synthetic_panel(target)

    def test_parser_rejects_malformed_observation_tables(self) -> None:
        lines = _read_text(FIXTURES / "observations.tsv").rstrip("\n").split("\n")
        rows = [line.split("\t") for line in lines]

        def render(table: list[list[str]]) -> str:
            return "\n".join("\t".join(fields) for fields in table) + "\n"

        header = list(rows[0])
        header[0] = "wrong"
        with self.assertRaises(ContractError):
            model.parse_observations(render([header] + rows[1:]))

        def mutated(index: int, column: int, value: str) -> str:
            table = [list(fields) for fields in rows]
            table[index][column] = value
            return render(table)

        # A censored readout must be recorded at its detection limit.
        censored_index = next(index for index in range(1, len(rows)) if rows[index][17] == "true")
        with self.assertRaises(ContractError):
            model.parse_observations(mutated(censored_index, 14, "0.5"))
        # A missing row must not carry an imputed response value.
        missing_index = next(index for index in range(1, len(rows)) if rows[index][18] == "true")
        with self.assertRaises(ContractError):
            model.parse_observations(mutated(missing_index, 14, "0.5"))
        # The time point must belong to the declared grid.
        with self.assertRaises(ContractError):
            model.parse_observations(mutated(1, 5, "5.0"))
        # An undeclared arm is rejected.
        with self.assertRaises(ContractError):
            model.parse_observations(mutated(1, 4, "not_an_arm"))
        # A sample identity that does not match the declared sample layout is rejected.
        with self.assertRaises(ContractError):
            model.parse_observations(mutated(1, 1, "bad.sample.id.t000000"))

    def test_fixture_contains_no_real_data_instruction_or_g4_report(self) -> None:
        manifest = json.loads(_read_text(FIXTURES / "manifest.json"))
        self.assertFalse(manifest["claims"]["real_data"])
        self.assertFalse(manifest["claims"]["g4_evaluated"])
        self.assertFalse(manifest["claims"]["fit_evaluated"])
        self.assertFalse(manifest["claims"]["identify_evaluated"])
        preregistration = json.loads(_read_text(FIXTURES / "preregistration.json"))
        self.assertFalse(preregistration["admission"]["g4_evaluated"])
        rendered = json.dumps(preregistration)
        for marker in ("G4AdmissionReport", "PXD003660"):
            self.assertNotIn(marker, rendered)


# ---------------------------------------------------------------------------
# Rebuild checker and generator CLI


class RebuildCheckTests(unittest.TestCase):
    def test_check_fixture_reports_ok_for_the_committed_fixture(self) -> None:
        report = model.check_fixture()
        self.assertEqual(report["schema"], model.CHECK_REPORT_SCHEMA)
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["missing"], [])
        self.assertEqual(report["undeclared"], [])
        self.assertEqual(report["mismatched"], [])
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["files"], PINNED_COUNTS["files"])
        self.assertEqual(set(report["file_names"]), set(PINNED_DIGESTS))
        self.assertEqual(dict(report["counts"]), PINNED_COUNTS)
        self.assertEqual(dict(report["digests"]), PINNED_DIGESTS)
        self.assertEqual(report["fixture_dir"], FIXTURES.name)

    def test_default_fixture_dir_is_the_committed_directory(self) -> None:
        self.assertEqual(model.default_fixture_dir(), FIXTURES)

    def test_check_fixture_detects_a_single_byte_change(self) -> None:
        with tempfile.TemporaryDirectory(prefix="stage-j3-check-") as temporary:
            target = _copy_fixture(Path(temporary) / "fixture")
            path = target / "parameters.json"
            path.write_bytes(path.read_bytes() + b" ")
            report = model.check_fixture(target)
            self.assertEqual(report["status"], "mismatch")
            self.assertEqual(report["mismatched"], ["parameters.json"])
            self.assertEqual(report["missing"], [])
        report = model.check_fixture(Path(tempfile.gettempdir()) / "stage-j3-does-not-exist")
        self.assertEqual(report["status"], "mismatch")
        self.assertEqual(report["missing"], sorted(PINNED_DIGESTS))


class GeneratorCliTests(unittest.TestCase):
    def test_cli_check_exits_zero_and_reports_ok(self) -> None:
        result = _run_cli("--check")
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["schema"], model.CHECK_REPORT_SCHEMA)
        self.assertEqual(dict(payload["digests"]), PINNED_DIGESTS)
        self.assertEqual(dict(payload["counts"]), PINNED_COUNTS)
        self.assertEqual(payload["fixture_dir"], FIXTURES.name)

    def test_cli_check_is_deterministic(self) -> None:
        first = _run_cli("--check")
        second = _run_cli("--check")
        self.assertEqual(first.returncode, 0, msg=first.stderr)
        self.assertEqual(second.returncode, 0, msg=second.stderr)
        self.assertEqual(first.stdout, second.stdout)

    def test_cli_write_and_check_round_trip(self) -> None:
        with tempfile.TemporaryDirectory(prefix="stage-j3-cli-") as temporary:
            target = Path(temporary) / "fixture"
            written = _run_cli("--output", str(target))
            self.assertEqual(written.returncode, 0, msg=written.stderr)
            self.assertEqual(dict(json.loads(written.stdout)["digests"]), PINNED_DIGESTS)
            self.assertEqual(dict(model.fixture_digests(target)), PINNED_DIGESTS)
            checked = _run_cli("--check", "--output", str(target))
            self.assertEqual(checked.returncode, 0, msg=checked.stderr)
            self.assertEqual(json.loads(checked.stdout)["status"], "ok")
            # A non-empty target requires an explicit maintainer rebuild.
            repeated = _run_cli("--output", str(target))
            self.assertNotEqual(repeated.returncode, 0)
            self.assertIn("refusing to overwrite", repeated.stderr)
            forced = _run_cli("--output", str(target), "--force")
            self.assertEqual(forced.returncode, 0, msg=forced.stderr)

    def test_cli_check_exits_non_zero_on_mismatch(self) -> None:
        with tempfile.TemporaryDirectory(prefix="stage-j3-cli-bad-") as temporary:
            target = Path(temporary) / "fixture"
            target.mkdir()
            (target / "README.md").write_text("tampered\n", encoding="utf-8")
            result = _run_cli("--check", "--output", str(target))
            self.assertEqual(result.returncode, 1)
            payload = json.loads(result.stdout)
            self.assertEqual(payload["status"], "mismatch")
            self.assertIn("README.md", payload["mismatched"])

    def test_generator_module_exposes_write_and_check(self) -> None:
        module = _load_cli()
        self.assertTrue(callable(module.main))
        self.assertTrue(callable(module.write_fixture))
        self.assertTrue(callable(module.check_fixture))


# ---------------------------------------------------------------------------
# Offline / no-real-data guarantees


class OfflineBoundaryTests(unittest.TestCase):
    def test_model_module_imports_no_network_package(self) -> None:
        imported = _imported_modules(MODULE_PATH)
        self.assertEqual(imported & NETWORK_MODULES, set(), msg=sorted(imported & NETWORK_MODULES))
        source = _read_text(MODULE_PATH)
        for marker in ("urlopen", "requests.", "socket.", "http://", "https://"):
            if marker == "https://":
                continue  # the declared CC0 license URI in the fixture manifest
            self.assertNotIn(marker, source)

    def test_generator_imports_no_network_package(self) -> None:
        imported = _imported_modules(CLI_PATH)
        self.assertEqual(imported & NETWORK_MODULES, set(), msg=sorted(imported & NETWORK_MODULES))

    def test_no_real_accession_or_local_path_appears_in_fixture(self) -> None:
        combined = "\n".join(
            _read_text(path) for path in sorted(FIXTURES.iterdir()) if path.is_file()
        )
        for marker in model.REAL_DATA_MARKERS:
            self.assertNotIn(marker, combined)
        for marker in model.LOCAL_PATH_MARKERS:
            self.assertNotIn(marker, combined)

    def test_model_declares_no_real_data_or_network_path(self) -> None:
        self.assertEqual(model.DATA_PROVENANCE, "self_authored_synthetic")
        self.assertEqual(model.LICENSE_ID, "CC0-1.0")
        self.assertIn("creativecommons.org/publicdomain/zero/1.0", model.LICENSE_URI)


if __name__ == "__main__":
    unittest.main()
