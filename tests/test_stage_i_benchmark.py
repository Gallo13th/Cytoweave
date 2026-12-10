"""Stage I-1 synthetic hidden-feedback benchmark tests.

These tests exercise the deterministic generator only: the declared kinetic
parameters and unit/scale transformation, positive invariance, the segment
integration at the input-step event, the explicit intervention semantics
(knockouts are operators, not concentration zeroing), lognormal/left-censored
observations, candidate-model structure, the N0/N1 negative controls and the
digest-verified committed fixture.  No fitting or discovery is performed and no
test touches the network.
"""

from collections.abc import Mapping
from dataclasses import FrozenInstanceError, replace
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from cytoweave.backends import compile as compile_backend, simulate as simulate_backend
from cytoweave.errors import ContractError
from cytoweave.rates import RateDAG
from cytoweave.specs import ReactionSpec, StateInitial, stable_digest
from cytoweave.stage_i_benchmark import (
    CANDIDATE_MECHANISMS,
    C_REFERENCE_UM,
    DEFAULT_DETECTION_LIMIT,
    DEFAULT_RESPONSE_SCALE_PER_UM,
    DEFAULT_SIGMA,
    FIXTURE_DATASET_ORDER,
    FIXTURE_SCHEMA,
    INTERVENTION_ARMS,
    MAIN_ARM_IDS,
    N0_ARM_IDS,
    N1_ARM_IDS,
    OBSERVABLE_PANELS,
    ROOT_SEED,
    SAMPLING_GRIDS,
    SOLVER_ATOL,
    SOLVER_METHOD,
    SOLVER_OPTIONS,
    SOLVER_RTOL,
    STATE_IDS,
    TRUTH_KINETIC_DEFAULTS,
    TRUTH_MECHANISM_IDS,
    BenchmarkDataset,
    BenchmarkDesign,
    BenchmarkTruth,
    CandidateMechanism,
    InterventionArm,
    ObservableDefinition,
    ObservedPanel,
    TruthTrajectory,
    analytic_steady_state,
    candidate_mechanism,
    candidate_model_specs,
    candidate_problem_spec,
    default_fixture_dir,
    fixture_digests,
    generate_dataset,
    generator_for,
    intervention_arm,
    load_fixture,
    lumped_ab_prediction_UM,
    m4_effective_input_UM_per_min,
    m4_steady_state_from_effective_input,
    main_design,
    n0_steady_state_design,
    n1_lumped_observable_design,
    observe_panel,
    seed_sequence_for,
    simulate_truth,
    steady_state_equivalence,
    truth_for_mechanism,
    write_fixture,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = ROOT / "tests" / "fixtures" / "stage_i_synthetic"

_TRUTH = truth_for_mechanism("M1")
_STANDARD = main_design(grid_id="standard", repetitions=2, sigma=DEFAULT_SIGMA)
_DENSE = main_design(grid_id="dense", repetitions=1, sigma=DEFAULT_SIGMA)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _state_dependencies(model, channel_id: str) -> set[str]:
    channel = next(channel for channel in model.channels if channel.id == channel_id)
    return {
        node.params["name"]
        for node in channel.rate_dag.nodes
        if node.op == "state"
    }


def _channel_digests(model) -> dict[str, str]:
    return {
        channel.id: channel.rate_dag.digest
        for channel in model.channels
        if isinstance(channel, ReactionSpec)
    }


def _channel_stoichiometry(model) -> dict[str, tuple[dict[str, int], dict[str, int]]]:
    return {
        channel.id: (dict(channel.reactants), dict(channel.products))
        for channel in model.channels
        if isinstance(channel, ReactionSpec)
    }


def _model_parameter_ids(model) -> set[str]:
    return {parameter.id for parameter in model.parameters}


# ---------------------------------------------------------------------------
# Declared parameters, units and mass balance


class TruthParameterAndUnitTests(unittest.TestCase):
    def test_declared_truth_table_matches_design_document(self) -> None:
        self.assertEqual(
            dict(TRUTH_KINETIC_DEFAULTS),
            {
                "k_AB": 0.36,
                "k_BC": 0.24,
                "d_A": 0.12,
                "d_B": 0.12,
                "d_C": 0.10,
                "gamma_per_UM": 1.2,
                "q_A": 1.0,
                "q_C": 1.0,
                "q_drug": 1.0,
                "initial_UM": (0.40, 0.50, 0.30),
                "base_input_UM_per_min": 0.60,
                "reference_concentration_UM": 1.0,
            },
        )
        self.assertEqual(ROOT_SEED, 36101)
        self.assertEqual(C_REFERENCE_UM, 1.0)
        self.assertEqual(SOLVER_METHOD, "DOP853")
        self.assertEqual(SOLVER_RTOL, 1e-9)
        self.assertEqual(SOLVER_ATOL, 1e-11)
        self.assertEqual(
            dict(SOLVER_OPTIONS), {"method": "DOP853", "rtol": 1e-9, "atol": 1e-11},
        )
        self.assertEqual(SAMPLING_GRIDS["standard"], (0.0, 1.0, 2.0, 4.0, 6.0, 12.0, 20.0, 30.0))
        self.assertEqual(SAMPLING_GRIDS["sparse"], (0.0, 4.0, 12.0, 30.0))
        self.assertEqual(
            SAMPLING_GRIDS["dense"],
            (0.0, 0.5, 1.0, 2.0, 3.9, 4.0, 4.1, 6.0, 8.0, 12.0, 20.0, 30.0),
        )

    def test_truth_scaling_uses_c_ref_explicitly(self) -> None:
        scaled = _TRUTH.scaled_parameters()
        self.assertEqual(scaled["k_AB"], 0.36)
        self.assertEqual(scaled["k_BC"], 0.24)
        self.assertEqual(scaled["d_C"], 0.10)
        self.assertEqual(scaled["gamma"], 1.2 * C_REFERENCE_UM)
        self.assertEqual(scaled["f_in"], 0.60 / C_REFERENCE_UM)
        self.assertEqual(dict(_TRUTH.initial_scaled()), {"A": 0.40, "B": 0.50, "C": 0.30})
        doubled = truth_for_mechanism("M1", reference_concentration_UM=2.0)
        self.assertEqual(doubled.scaled_parameters()["gamma"], 2.4)
        self.assertEqual(doubled.scaled_parameters()["f_in"], 0.30)
        self.assertEqual(dict(doubled.initial_scaled()), {"A": 0.20, "B": 0.25, "C": 0.15})
        self.assertEqual(doubled.scaled_parameters()["k_AB"], 0.36)

    def test_solver_state_is_dimensionless_and_observation_restores_scale(self) -> None:
        for mechanism_id in TRUTH_MECHANISM_IDS:
            model = candidate_model_specs()[mechanism_id]
            self.assertEqual(model.state_order, STATE_IDS)
            for variable in model.variables:
                self.assertEqual(variable.unit, "1")
                self.assertEqual(variable.domain, "nonnegative_real")
        trajectory = simulate_truth(_TRUTH, _STANDARD, "vehicle")
        physical = trajectory.state_UM_array()
        scaled = trajectory.state_scaled_array()
        self.assertTrue(np.array_equal(physical, C_REFERENCE_UM * scaled))
        # The declared physical initial concentrations are what the observations
        # restore at t=0, not the raw solver state labels.
        np.testing.assert_allclose(physical[0], (0.40, 0.50, 0.30), rtol=0.0, atol=1e-15)
        panel = observe_panel(_TRUTH, _STANDARD, "vehicle", trial_id=0)
        self.assertEqual(panel.reference_concentration_UM, C_REFERENCE_UM)
        self.assertEqual(panel.response_scale_per_UM, 1.0 / 1.0)
        self.assertEqual(panel.detection_limit, 0.01)
        # Median intensity at t=0 for A is s * c_ref * z_A = 0.40.
        without_noise = []
        for row in range(panel.row_count):
            if panel.arm_id[row] == "vehicle" and panel.time_min[row] == 0.0:
                without_noise.append((panel.observable_id[row], panel.time_min[row]))
        self.assertTrue(without_noise)
        vehicle_a = [
            panel.value_intensity[index]
            for index in range(panel.row_count)
            if panel.arm_id[index] == "vehicle"
            and panel.time_min[index] == 0.0
            and panel.observable_id[index] == "A"
        ]
        self.assertEqual(len(vehicle_a), _STANDARD.repetitions)

    def test_reference_concentration_does_not_change_physical_trajectory(self) -> None:
        doubled = truth_for_mechanism("M1", reference_concentration_UM=2.0)
        base = simulate_truth(_TRUTH, _STANDARD, "vehicle")
        rescaled = simulate_truth(doubled, _STANDARD, "vehicle")
        np.testing.assert_allclose(
            rescaled.state_UM_array(), base.state_UM_array(), rtol=1e-8, atol=1e-10,
        )

    def test_mass_balance_residual_is_recorded_and_tiny(self) -> None:
        for mechanism_id in TRUTH_MECHANISM_IDS:
            truth = truth_for_mechanism(mechanism_id)
            for arm_id in MAIN_ARM_IDS:
                trajectory = simulate_truth(truth, _DENSE, arm_id)
                self.assertLess(trajectory.max_mass_balance_residual, 1e-12)
                self.assertEqual(len(trajectory.mass_balance_residual_UM_per_min), len(trajectory.time_min))
                np.testing.assert_allclose(
                    np.asarray(trajectory.total_pool_derivative_UM_per_min),
                    np.asarray(trajectory.declared_balance_UM_per_min),
                    rtol=0.0,
                    atol=1e-12,
                )
                # A' + B' + C' = v0 - d_A A - d_B B - d_C C is also verified
                # directly from the recorded physical states and rates.
                channel = trajectory.channel_rate_array()
                source = channel[:, trajectory.channel_ids.index("source_A")]
                degradation = (
                    channel[:, trajectory.channel_ids.index("deg_A")]
                    + channel[:, trajectory.channel_ids.index("deg_B")]
                    + channel[:, trajectory.channel_ids.index("deg_C")]
                )
                np.testing.assert_allclose(
                    np.asarray(trajectory.total_pool_derivative_UM_per_min),
                    source - degradation,
                    rtol=0.0,
                    atol=1e-12,
                )

    def test_declared_rate_laws_are_evaluated_exactly(self) -> None:
        trajectory = simulate_truth(_TRUTH, _DENSE, "vehicle")
        index = trajectory.time_index(6.0)
        a, b, c = trajectory.state_UM[index]
        c_ref = _TRUTH.reference_concentration_UM
        self.assertAlmostEqual(
            trajectory.channel_rate("source_A")[index],
            _TRUTH.q_A * 0.60 / (1.0 + _TRUTH.gamma_per_UM * c),
            places=13,
        )
        self.assertAlmostEqual(trajectory.channel_rate("v_AB")[index], _TRUTH.k_AB * a, places=13)
        self.assertAlmostEqual(trajectory.channel_rate("v_BC")[index], _TRUTH.k_BC * b, places=13)
        self.assertAlmostEqual(trajectory.channel_rate("deg_A")[index], _TRUTH.d_A * a, places=13)
        self.assertAlmostEqual(trajectory.channel_rate("deg_B")[index], _TRUTH.d_B * b, places=13)
        self.assertAlmostEqual(trajectory.channel_rate("deg_C")[index], _TRUTH.d_C * c, places=13)
        self.assertEqual(len(trajectory.channel_ids), 6)
        # The input record is the physical uM/min value, not the solver state.
        self.assertEqual(trajectory.input_UM_per_min[index], 0.60)
        self.assertEqual(c_ref, 1.0)


# ---------------------------------------------------------------------------
# Positive invariance


class PositiveInvarianceTests(unittest.TestCase):
    def test_all_declared_arms_remain_nonnegative(self) -> None:
        for arm_id in MAIN_ARM_IDS:
            trajectory = simulate_truth(_TRUTH, _DENSE, arm_id)
            states = trajectory.state_UM_array()
            self.assertTrue(np.all(np.isfinite(states)))
            self.assertGreaterEqual(float(states.min()), 0.0, msg=arm_id)
            if arm_id != "c_ko":
                self.assertGreater(float(states[:, :2].min()), 0.0, msg=arm_id)

    def test_c_ko_c_pool_is_identically_zero(self) -> None:
        trajectory = simulate_truth(_TRUTH, _DENSE, "c_ko")
        c = trajectory.state("C")
        self.assertTrue(np.all(c == 0.0))
        self.assertTrue(np.all(trajectory.channel_rate("v_BC") == 0.0))
        self.assertTrue(np.all(trajectory.channel_rate("deg_C") == 0.0))

    def test_extreme_declared_parameter_region_stays_nonnegative(self) -> None:
        extreme = truth_for_mechanism(
            "M1",
            k_AB=1.2,
            k_BC=1.2,
            gamma_per_UM=4.0,
            base_input_UM_per_min=2.0,
            initial_UM=(0.05, 0.05, 0.05),
        )
        design = BenchmarkDesign(
            design_id="stage_i:main:extreme-region",
            regime_id="main",
            grid_id="custom",
            time_points_min=(0.0, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0),
            input_levels_UM_per_min=(0.60,),
            repetitions=1,
            panel_id="abc",
            arm_ids=MAIN_ARM_IDS,
        )
        for arm_id in MAIN_ARM_IDS:
            trajectory = simulate_truth(extreme, design, arm_id)
            states = trajectory.state_UM_array()
            self.assertTrue(np.all(np.isfinite(states)))
            self.assertGreaterEqual(float(states.min()), 0.0, msg=arm_id)
            self.assertLess(trajectory.max_mass_balance_residual, 1e-12)

    def test_model_declares_hard_positivity_constraint(self) -> None:
        for model in candidate_model_specs().values():
            constraints = [item for item in model.constraints if item.kind == "positivity"]
            self.assertEqual(len(constraints), 1)
            self.assertEqual(constraints[0].hardness.value, "HARD")
            self.assertEqual(tuple(constraints[0].semantics["variables"]), STATE_IDS)


# ---------------------------------------------------------------------------
# Intervention semantics


class InterventionSemanticsTests(unittest.TestCase):
    def test_arm_records_are_explicit(self) -> None:
        for arm_id in MAIN_ARM_IDS:
            arm = intervention_arm(arm_id)
            self.assertIsInstance(arm, InterventionArm)
            self.assertTrue(arm.target)
            self.assertTrue(arm.effect)
            self.assertTrue(arm.application_time_min)
            self.assertTrue(arm.sample_time_role)
            self.assertTrue(arm.processing_time_role)
            if arm_id == "vehicle":
                self.assertEqual(arm.role, "matching_control")
                self.assertIsNone(arm.control_arm_id)
            elif arm_id == "input_step":
                self.assertEqual(arm.role, "input_event")
                self.assertEqual(arm.control_arm_id, "vehicle")
                self.assertEqual(arm.input_schedule_UM_per_min, ((4.0, 1.2), (12.0, 0.60)))
            else:
                self.assertEqual(arm.control_arm_id, "vehicle")
        self.assertEqual(intervention_arm("b_drug").holdout_role, "intervention_holdout")
        self.assertEqual(intervention_arm("a_ko_b_block").role, "negative_control")
        self.assertEqual(intervention_arm("b_drug").parameter_override_map["q_drug"], 0.25)
        self.assertEqual(N0_ARM_IDS, ("vehicle",))
        self.assertEqual(N1_ARM_IDS, ("a_ko_b_block",))
        for name, arm in INTERVENTION_ARMS.items():
            self.assertIsInstance(arm, InterventionArm)
            self.assertEqual(arm.arm_id, name)
            with self.assertRaises(FrozenInstanceError):
                arm.arm_id = "mutated"  # type: ignore[misc]

    def test_a_ko_cuts_source_and_keeps_initial_concentration(self) -> None:
        trajectory = simulate_truth(_TRUTH, _DENSE, "a_ko")
        np.testing.assert_allclose(trajectory.channel_rate("source_A"), 0.0, rtol=0.0, atol=1e-15)
        np.testing.assert_allclose(trajectory.state_UM_array()[0], (0.40, 0.50, 0.30), rtol=0.0, atol=1e-15)
        self.assertLess(trajectory.state("A")[-1], 0.40)
        self.assertGreater(trajectory.state("A")[-1], 0.0)
        # Forward conversion and clearance still run.
        self.assertGreater(trajectory.channel_rate("v_AB")[0], 0.0)
        self.assertGreater(trajectory.channel_rate("deg_A")[0], 0.0)

    def test_b_ko_blocks_vbc_and_keeps_b_initial_concentration(self) -> None:
        trajectory = simulate_truth(_TRUTH, _DENSE, "b_ko")
        np.testing.assert_allclose(trajectory.channel_rate("v_BC"), 0.0, rtol=0.0, atol=1e-15)
        np.testing.assert_allclose(trajectory.state_UM_array()[0], (0.40, 0.50, 0.30), rtol=0.0, atol=1e-15)
        self.assertAlmostEqual(trajectory.channel_rate("v_AB")[0], _TRUTH.k_AB * 0.40, places=13)
        self.assertGreater(trajectory.state("B")[-1], 0.0)
        self.assertGreater(trajectory.state("C")[-1], 0.0)

    def test_c_ko_removes_feedback_and_books_initial_override(self) -> None:
        trajectory = simulate_truth(_TRUTH, _DENSE, "c_ko")
        np.testing.assert_allclose(trajectory.state_UM_array()[0, 2], 0.0, rtol=0.0, atol=1e-15)
        np.testing.assert_allclose(trajectory.channel_rate("v_BC"), 0.0, rtol=0.0, atol=1e-15)
        # With C held at zero the source uses the no-feedback denominator.
        self.assertAlmostEqual(trajectory.channel_rate("source_A")[0], 0.60, places=13)
        vehicle = simulate_truth(_TRUTH, _DENSE, "vehicle")
        self.assertAlmostEqual(
            vehicle.channel_rate("source_A")[0], 0.60 / (1.0 + 1.2 * 0.30), places=13,
        )

    def test_b_drug_is_a_partial_block(self) -> None:
        vehicle = simulate_truth(_TRUTH, _DENSE, "vehicle")
        drug = simulate_truth(_TRUTH, _DENSE, "b_drug")
        self.assertAlmostEqual(
            drug.channel_rate("v_BC")[0], 0.25 * vehicle.channel_rate("v_BC")[0], places=13,
        )
        self.assertAlmostEqual(drug.channel_rate("v_BC")[0], 0.25 * 0.24 * 0.50, places=13)
        self.assertGreater(float(np.max(np.abs(drug.state("B") - vehicle.state("B")))), 1e-3)

    def test_input_step_is_segmented_and_right_continuous(self) -> None:
        stepped = simulate_truth(_TRUTH, _DENSE, "input_step")
        base = simulate_truth(_TRUTH, _DENSE, "vehicle")
        index_39 = stepped.time_index(3.9)
        index_40 = stepped.time_index(4.0)
        index_41 = stepped.time_index(4.1)
        index_60 = stepped.time_index(6.0)
        index_120 = stepped.time_index(12.0)
        self.assertEqual(stepped.input_UM_per_min[index_39], 0.60)
        self.assertEqual(stepped.input_UM_per_min[index_40], 1.20)  # right limit at the event
        self.assertEqual(stepped.input_UM_per_min[index_41], 1.20)
        self.assertEqual(stepped.input_UM_per_min[index_60], 1.20)
        self.assertEqual(stepped.input_UM_per_min[index_120], 0.60)
        # Concentrations are continuous at the switch; only the derivative changes.
        self.assertLess(float(np.max(np.abs(stepped.state_UM_array()[index_40] - base.state_UM_array()[index_40]))), 1e-8)
        self.assertLess(float(np.max(np.abs(stepped.state_UM_array()[index_39] - base.state_UM_array()[index_39]))), 1e-8)
        self.assertGreater(float(np.max(np.abs(stepped.state_UM_array()[index_41] - base.state_UM_array()[index_41]))), 1e-3)
        # Explicit left/right provenance is retained in the event log.
        self.assertEqual(len(stepped.event_log), 2)
        first, second = stepped.event_log
        self.assertEqual((first["time"], first["left"], first["right"]), (4.0, 0.60, 1.20))
        self.assertEqual((second["time"], second["left"], second["right"]), (12.0, 1.20, 0.60))

    def test_design_split_roles(self) -> None:
        definition = _STANDARD.split_definition()
        self.assertEqual(definition["unit"], "destructive sample group")
        holdouts = {item["kind"]: item for item in definition["holdouts"]}
        self.assertEqual(holdouts["time_holdout"]["arm_ids"], ("vehicle",))
        self.assertEqual(holdouts["time_holdout"]["times_min"], (20.0, 30.0))
        self.assertEqual(holdouts["intervention_holdout"]["arm_ids"], ("b_drug",))
        self.assertEqual(_STANDARD.sample_split("vehicle", 20.0), "time_holdout")
        self.assertEqual(_STANDARD.sample_split("vehicle", 30.0), "time_holdout")
        self.assertEqual(_STANDARD.sample_split("vehicle", 6.0), "train")
        self.assertEqual(_STANDARD.sample_split("a_ko", 20.0), "train")
        self.assertEqual(_STANDARD.sample_split("b_drug", 0.0), "intervention_holdout")
        self.assertEqual(_STANDARD.sample_split("input_step", 4.0), "train")
        self.assertEqual(n0_steady_state_design().sample_split("vehicle", 600.0), "diagnostic")


# ---------------------------------------------------------------------------
# Observations, censoring and masks


class ObservationTests(unittest.TestCase):
    def test_lognormal_values_and_detection_limit(self) -> None:
        panel = observe_panel(_TRUTH, _STANDARD, "vehicle", trial_id=0)
        values = panel.values_array()
        self.assertTrue(np.all(np.isfinite(values)))
        for value, censored in zip(panel.value_intensity, panel.censored):
            if censored:
                self.assertEqual(value, DEFAULT_DETECTION_LIMIT)
            else:
                self.assertGreaterEqual(value, DEFAULT_DETECTION_LIMIT)
        for observable in panel.observables:
            observed = panel.values_for(observable.observable_id)
            self.assertEqual(len(observed), len(panel.sample_id) // len(panel.observables))
        # Replay: the same key reproduces the same draws exactly.
        replay = observe_panel(_TRUTH, _STANDARD, "vehicle", trial_id=0)
        self.assertEqual(panel.digest, replay.digest)

    def test_zero_mean_state_is_censored_without_log_zero(self) -> None:
        panel = observe_panel(_TRUTH, _STANDARD, "c_ko", trial_id=0)
        rows = [index for index, name in enumerate(panel.observable_id) if name == "C"]
        self.assertTrue(rows)
        self.assertTrue(all(panel.censored[index] for index in rows))
        self.assertTrue(all(panel.value_intensity[index] == DEFAULT_DETECTION_LIMIT for index in rows))
        self.assertFalse(any(panel.missing[index] for index in rows))

    def test_small_latent_response_is_left_censored(self) -> None:
        panel = observe_panel(_TRUTH, _STANDARD, "a_ko", trial_id=0)
        rows = [
            index
            for index in range(panel.row_count)
            if panel.observable_id[index] == "A" and panel.time_min[index] >= 20.0
        ]
        self.assertTrue(rows)
        self.assertTrue(all(panel.censored[index] for index in rows))
        self.assertGreater(sum(panel.censored), 0)

    def test_technical_missing_mask_is_separate(self) -> None:
        design = main_design(grid_id="sparse", repetitions=2, missing_rate=0.4)
        panel = observe_panel(_TRUTH, design, "vehicle", trial_id=0)
        missing = [index for index in range(panel.row_count) if panel.missing[index]]
        self.assertTrue(missing)
        self.assertFalse(any(panel.censored[index] for index in missing))
        for index in missing:
            self.assertEqual(panel.value_intensity[index], 0.0)
        for index in range(panel.row_count):
            if not panel.missing[index]:
                self.assertGreaterEqual(panel.value_intensity[index], DEFAULT_DETECTION_LIMIT)

    def test_destructive_sample_groups_have_no_hidden_replicate(self) -> None:
        panel = observe_panel(_TRUTH, _STANDARD, "vehicle", trial_id=0)
        self.assertEqual(panel.row_count, panel.sample_count * len(panel.observables))
        self.assertEqual(panel.sample_count, 1 * 8 * 2)  # one arm, eight times, two samples
        groups: dict[str, set[str]] = {}
        for sample_id, observable in zip(panel.sample_id, panel.observable_id):
            groups.setdefault(sample_id, set()).add(observable)
        self.assertEqual(len(groups), panel.sample_count)
        for observables in groups.values():
            self.assertEqual(observables, {item.observable_id for item in panel.observables})
        # Independent destructive samples: two replicates at the same arm/time
        # are not technical duplicates (different sample IDs and different noise).
        replicate_values: dict[int, list[float]] = {}
        for index in range(panel.row_count):
            if panel.observable_id[index] != "A" or panel.time_min[index] != 6.0:
                continue
            replicate_values.setdefault(panel.replicate_index[index], []).append(panel.value_intensity[index])
        a_values = replicate_values[0] + replicate_values[1]
        self.assertEqual(len(a_values), 2)
        self.assertNotEqual(a_values[0], a_values[1])

    def test_observation_and_missing_streams_are_independent_keys(self) -> None:
        observation = generator_for("main", "M1", 0, "observation")
        repeat = generator_for("main", "M1", 0, "observation")
        missing = generator_for("main", "M1", 0, "missing")
        optimizer = generator_for("main", "M1", 0, "optimizer_start")
        self.assertIsInstance(observation.bit_generator, np.random.PCG64)
        self.assertEqual(observation.standard_normal(4).tolist(), repeat.standard_normal(4).tolist())
        first = generator_for("main", "M1", 0, "observation").standard_normal()
        self.assertNotEqual(first, generator_for("main", "M1", 1, "observation").standard_normal())
        self.assertNotEqual(first, generator_for("main", "M0", 0, "observation").standard_normal())
        self.assertNotEqual(first, generator_for("N0", "M1", 0, "observation").standard_normal())
        self.assertNotEqual(first, generator_for("main", "M1", 0, "missing").standard_normal())
        self.assertNotEqual(first, generator_for("main", "M1", 0, "optimizer_start").standard_normal())
        # The declared key tuple is the SeedSequence spawn key.
        sequence = seed_sequence_for("main", "M1", 3, "observation")
        self.assertEqual(tuple(sequence.spawn_key), (0, 1, 3, 0))
        self.assertEqual(tuple(seed_sequence_for("N1", "M3", 7, "bootstrap").spawn_key), (2, 3, 7, 3))
        with self.assertRaises(ContractError):
            seed_sequence_for("main", "M9", 0, "observation")
        with self.assertRaises(ContractError):
            seed_sequence_for("main", "M1", -1, "observation")
        with self.assertRaises(ContractError):
            seed_sequence_for("main", "M1", 0, "unknown-stream")

    def test_observed_panel_rejects_corrupt_metadata(self) -> None:
        panel = observe_panel(_TRUTH, _STANDARD, "c_ko", trial_id=0)
        censored_index = next(index for index in range(panel.row_count) if panel.censored[index])
        wrong_value = list(panel.value_intensity)
        wrong_value[censored_index] = 0.5
        with self.assertRaises(ContractError):
            replace(panel, value_intensity=tuple(wrong_value))
        uncensored = observe_panel(_TRUTH, _STANDARD, "vehicle", trial_id=0)
        wrong_censored = list(uncensored.censored)
        wrong_censored[0] = True
        with self.assertRaises(ContractError):
            replace(uncensored, censored=tuple(wrong_censored))
        missing_panel = observe_panel(
            _TRUTH, main_design(grid_id="sparse", repetitions=1, missing_rate=0.9), "vehicle",
        )
        missing_index = next(index for index in range(missing_panel.row_count) if missing_panel.missing[index])
        wrong_missing = list(missing_panel.value_intensity)
        wrong_missing[missing_index] = 1.0
        with self.assertRaises(ContractError):
            replace(missing_panel, value_intensity=tuple(wrong_missing))
        wrong_observables = tuple(panel.observables[:2])
        with self.assertRaises(ContractError):
            replace(panel, observables=wrong_observables)


# ---------------------------------------------------------------------------
# Candidate mechanisms


class CandidateMechanismTests(unittest.TestCase):
    def test_candidate_set_and_m4_role(self) -> None:
        specs = candidate_model_specs()
        self.assertEqual(set(specs), set(TRUTH_MECHANISM_IDS))
        self.assertNotIn("M4", specs)
        with_control = candidate_model_specs(include_steady_state_control=True)
        self.assertEqual(set(with_control), {"M0", "M1", "M2", "M3", "M4"})
        self.assertEqual(CANDIDATE_MECHANISMS["M1"].feedback_edge, ("C", "A"))
        self.assertEqual(CANDIDATE_MECHANISMS["M2"].feedback_edge, ("A", "C"))
        self.assertEqual(CANDIDATE_MECHANISMS["M3"].feedback_edge, ("B", "A"))
        self.assertIsNone(CANDIDATE_MECHANISMS["M0"].feedback_edge)
        self.assertTrue(CANDIDATE_MECHANISMS["M4"].steady_state_only)
        self.assertEqual(CANDIDATE_MECHANISMS["M4"].role, "steady_state_control")
        with self.assertRaises(FrozenInstanceError):
            CANDIDATE_MECHANISMS["M1"].role = "mutated"  # type: ignore[misc]
        with self.assertRaises(ContractError):
            candidate_mechanism("M9")

    def test_structures_differ_only_in_declared_edge(self) -> None:
        specs = candidate_model_specs()
        channel_sets = {mechanism_id: _channel_digests(specs[mechanism_id]) for mechanism_id in specs}
        stoichiometry = {mechanism_id: _channel_stoichiometry(specs[mechanism_id]) for mechanism_id in specs}
        edge_channels = {
            "M0": set(),
            "M1": {"source_A"},
            "M2": {"v_BC"},
            "M3": {"source_A"},
        }
        baseline_channels = set(channel_sets["M0"])
        for mechanism_id in specs:
            self.assertEqual(set(channel_sets[mechanism_id]), baseline_channels)
            self.assertEqual(stoichiometry[mechanism_id], stoichiometry["M0"])
        for left in specs:
            for right in specs:
                if left == right:
                    continue
                allowed = edge_channels[left] | edge_channels[right]
                for channel_id in baseline_channels - allowed:
                    self.assertEqual(
                        channel_sets[left][channel_id], channel_sets[right][channel_id],
                        msg=f"{left} vs {right} unexpectedly differs in {channel_id}",
                    )
        # Edge-parameter ledger: M0 has no coefficient; M2/M3 add exactly the
        # declared coefficient parameter to the M1-free baseline.
        self.assertEqual(_model_parameter_ids(specs["M1"]) - _model_parameter_ids(specs["M0"]), {"gamma"})
        self.assertEqual(_model_parameter_ids(specs["M2"]), _model_parameter_ids(specs["M1"]))
        self.assertEqual(_model_parameter_ids(specs["M3"]), _model_parameter_ids(specs["M1"]))
        self.assertEqual(_model_parameter_ids(specs["M0"]), _model_parameter_ids(specs["M2"]) - {"gamma"})

    def test_edge_rate_law_location_is_declared(self) -> None:
        specs = candidate_model_specs()
        self.assertEqual(_state_dependencies(specs["M1"], "source_A"), {"C"})
        self.assertEqual(_state_dependencies(specs["M1"], "v_BC"), {"B"})
        self.assertEqual(_state_dependencies(specs["M2"], "source_A"), set())
        self.assertEqual(_state_dependencies(specs["M2"], "v_BC"), {"A", "B"})
        self.assertEqual(_state_dependencies(specs["M3"], "source_A"), {"B"})
        self.assertEqual(_state_dependencies(specs["M3"], "v_BC"), {"B"})
        self.assertEqual(_state_dependencies(specs["M0"], "source_A"), set())
        self.assertEqual(_state_dependencies(specs["M0"], "v_BC"), {"B"})

    def test_candidate_problem_matches_truth_simulation(self) -> None:
        for mechanism_id in TRUTH_MECHANISM_IDS:
            truth = truth_for_mechanism(mechanism_id)
            trajectory = simulate_truth(truth, _STANDARD, "vehicle")
            problem = candidate_problem_spec(mechanism_id, truth, "vehicle", design=_STANDARD)
            compiled = compile_backend(problem, "ODE", solver=dict(SOLVER_OPTIONS))
            result = simulate_backend(compiled)
            self.assertEqual(result.kind, "trajectory")
            self.assertTrue(np.array_equal(np.asarray(result.states), trajectory.state_scaled_array()))
            json.dumps(dict(problem.parameter_bindings), allow_nan=False)

    def test_declared_parameter_bounds_and_roles(self) -> None:
        model = candidate_model_specs()["M1"]
        parameters = {parameter.id: parameter for parameter in model.parameters}
        self.assertEqual(parameters["k_AB"].bounds, (0.04, 1.2))
        self.assertTrue(parameters["k_AB"].trainable)
        self.assertEqual(parameters["k_BC"].bounds, (0.04, 1.2))
        self.assertTrue(parameters["k_BC"].trainable)
        self.assertEqual(parameters["gamma"].bounds, (0.0, 4.0))
        self.assertTrue(parameters["gamma"].trainable)
        for clearance in ("d_A", "d_B", "d_C"):
            self.assertFalse(parameters[clearance].trainable)
            self.assertEqual(parameters[clearance].bounds, (0.0, None))
        for dose in ("q_A", "q_C", "q_drug"):
            self.assertFalse(parameters[dose].trainable)
            self.assertEqual(parameters[dose].unit, "1")
        self.assertEqual(model.channel_order, (
            "source_A", "v_AB", "v_BC", "deg_A", "deg_B", "deg_C",
        ))
        # The main candidate set has no gamma in the no-edge model.
        self.assertNotIn("gamma", {parameter.id for parameter in candidate_model_specs()["M0"].parameters})

    def test_candidate_problem_specs_cover_all_main_arms(self) -> None:
        truth = truth_for_mechanism("M1")
        for arm_id in MAIN_ARM_IDS:
            problem = candidate_problem_spec("M1", truth, arm_id, design=_DENSE)
            compiled = compile_backend(problem, "ODE", solver=dict(SOLVER_OPTIONS))
            result = simulate_backend(compiled)
            trajectory = simulate_truth(truth, _DENSE, arm_id)
            self.assertTrue(
                np.array_equal(np.asarray(result.states), trajectory.state_scaled_array()),
                msg=arm_id,
            )

    def test_candidate_problem_accepts_fitted_parameter_bindings(self) -> None:
        problem = candidate_problem_spec(
            "M1", _TRUTH, "vehicle", design=_STANDARD,
            parameter_bindings={"k_AB": 0.5, "k_BC": 0.2, "gamma": 0.3},
        )
        self.assertEqual(problem.parameter_bindings["k_AB"], 0.5)
        self.assertEqual(problem.parameter_bindings["k_BC"], 0.2)
        self.assertEqual(problem.parameter_bindings["gamma"], 0.3)
        self.assertEqual(problem.parameter_bindings["d_A"], 0.12)
        compile_backend(problem, "ODE", solver=dict(SOLVER_OPTIONS))

    def test_m4_is_a_steady_state_only_control(self) -> None:
        m4_model = candidate_model_specs(include_steady_state_control=True)["M4"]
        parameters = _model_parameter_ids(m4_model)
        self.assertIn("f_effective", parameters)
        self.assertNotIn("gamma", parameters)
        self.assertNotIn("f_in", parameters)
        self.assertNotIn("q_A", parameters)
        n0 = n0_steady_state_design(repetitions=1)
        m4_problem = candidate_problem_spec("M4", _TRUTH, design=n0)
        compile_backend(m4_problem, "ODE", solver=dict(SOLVER_OPTIONS))
        with self.assertRaises(ContractError):
            candidate_problem_spec("M4", _TRUTH)  # the default main design is not N0
        with self.assertRaises(ContractError):
            candidate_problem_spec("M4", _TRUTH, "input_step", design=n0)
        with self.assertRaises(KeyError):
            candidate_model_specs()["M4"]

    def test_truth_mechanism_is_generative_and_m4_is_not(self) -> None:
        self.assertEqual(truth_for_mechanism("M0").gamma_per_UM, 0.0)
        self.assertEqual(truth_for_mechanism("M1").gamma_per_UM, 1.2)
        self.assertEqual(truth_for_mechanism("M2").gamma_per_UM, 1.2)
        self.assertEqual(truth_for_mechanism("M3").gamma_per_UM, 1.2)
        with self.assertRaises(ContractError):
            BenchmarkTruth(truth_id="M4", **dict(TRUTH_KINETIC_DEFAULTS))


# ---------------------------------------------------------------------------
# N0 / N1 negative controls


class NegativeControlTests(unittest.TestCase):
    def test_n0_simulated_steady_state_matches_analytic(self) -> None:
        design = n0_steady_state_design(repetitions=2)
        for level in design.input_levels_UM_per_min:
            simulated = simulate_truth(_TRUTH, design, "vehicle", input_level_UM_per_min=level)
            analytic = analytic_steady_state(_TRUTH, level)
            for state_id, state_index in (("A", 0), ("B", 1), ("C", 2)):
                self.assertAlmostEqual(
                    simulated.state_UM[0][state_index] / analytic[state_id], 1.0, places=8,
                    msg=f"{state_id} at f={level}",
                )
            self.assertLess(simulated.max_mass_balance_residual, 1e-12)

    def test_n0_reports_exact_m1_m4_equivalence(self) -> None:
        report = steady_state_equivalence(_TRUTH, 1.20)
        self.assertEqual(report.claim_status, "NOT_TESTABLE")
        self.assertLessEqual(report.max_abs_difference_UM, report.tolerance_UM)
        effective = m4_effective_input_UM_per_min(_TRUTH, 1.20)
        self.assertEqual(report.effective_input_UM_per_min, effective)
        m1 = analytic_steady_state(_TRUTH, 1.20)
        m4 = m4_steady_state_from_effective_input(_TRUTH, effective)
        for state_id in STATE_IDS:
            self.assertAlmostEqual(m1[state_id], m4[state_id], places=12)
        # The mapping formula is the declared one.
        self.assertAlmostEqual(
            effective, 1.20 / (1.0 + _TRUTH.gamma_per_UM * m1["C"]), places=13,
        )
        self.assertIn("NOT_TESTABLE", report.construction)
        self.assertIn("f_j", CANDIDATE_MECHANISMS["M4"].equivalence_note)

    def test_n0_observation_distributions_are_equal(self) -> None:
        design = n0_steady_state_design(repetitions=2)
        dataset = generate_dataset(design, _TRUTH, (0,))
        self.assertEqual(dataset.sample_count, 4)  # 2 input levels x 2 samples
        self.assertEqual(dataset.row_count, 12)  # 2 levels x 2 samples x 3 readouts
        self.assertEqual(len(dataset.panels), 2)
        self.assertEqual([set(panel.condition_id) for panel in dataset.panels], [{"f0p60"}, {"f1p20"}])
        for condition in ("f0p60", "f1p20"):
            level = 0.60 if condition == "f0p60" else 1.20
            m1 = analytic_steady_state(_TRUTH, level)
            effective = m4_effective_input_UM_per_min(_TRUTH, level)
            m4 = m4_steady_state_from_effective_input(_TRUTH, effective)
            for state_id in STATE_IDS:
                self.assertAlmostEqual(m1[state_id], m4[state_id], places=12)
            # The noise-free intensity mean under either mechanism is the same.
            mean_m1 = {state: 1.0 * m1[state] for state in STATE_IDS}
            mean_m4 = {state: 1.0 * m4[state] for state in STATE_IDS}
            self.assertEqual(mean_m1, mean_m4)

    def test_n1_pooled_observable_is_degenerate_across_candidates(self) -> None:
        standard = n1_lumped_observable_design(grid_id="standard", repetitions=2)
        # A short-horizon custom grid keeps every state well above the fixed
        # solver atol while the k_AB bound is swept up to its declared maximum.
        sweep = BenchmarkDesign(
            design_id="stage_i:N1:lumped-sweep",
            regime_id="N1",
            grid_id="custom",
            time_points_min=(0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0),
            input_levels_UM_per_min=(0.60,),
            repetitions=1,
            panel_id="ab_pooled",
            arm_ids=N1_ARM_IDS,
        )
        pooled: dict[str, np.ndarray] = {}
        for mechanism_id in TRUTH_MECHANISM_IDS:
            for k_ab in (0.04, 0.36, 1.20):
                for gamma in (0.0, 1.2, 4.0):
                    truth = truth_for_mechanism(mechanism_id, k_AB=k_ab, gamma_per_UM=gamma)
                    trajectory = simulate_truth(truth, sweep, "a_ko_b_block")
                    values = trajectory.state_UM_array()
                    lumped = values[:, 0] + values[:, 1]
                    prediction = np.asarray(lumped_ab_prediction_UM(truth, trajectory.time_min))
                    np.testing.assert_allclose(lumped, prediction, rtol=1e-9, atol=1e-11)
                    key = f"{mechanism_id}:{k_ab}:{gamma}"
                    pooled[key] = lumped
        reference = pooled["M1:0.36:1.2"]
        for key, values in pooled.items():
            np.testing.assert_allclose(
                values, reference, rtol=1e-9, atol=1e-11, err_msg=key,
            )
        # The declared standard N1 design reproduces the same closed form.
        for mechanism_id in TRUTH_MECHANISM_IDS:
            truth = truth_for_mechanism(mechanism_id)
            trajectory = simulate_truth(truth, standard, "a_ko_b_block")
            values = trajectory.state_UM_array()
            np.testing.assert_allclose(
                values[:, 0] + values[:, 1],
                np.asarray(lumped_ab_prediction_UM(truth, trajectory.time_min)),
                rtol=1e-9, atol=1e-11,
            )
        # The pooled prediction is the declared closed form.
        times = np.asarray(SAMPLING_GRIDS["standard"])
        np.testing.assert_allclose(
            np.asarray(lumped_ab_prediction_UM(_TRUTH, tuple(times))),
            (0.40 + 0.50) * np.exp(-0.12 * times), rtol=0.0, atol=1e-15,
        )
        with self.assertRaises(ContractError):
            lumped_ab_prediction_UM(truth_for_mechanism("M1", d_B=0.2), (0.0,))

    def test_n1_dataset_uses_pooled_panel_only(self) -> None:
        design = n1_lumped_observable_design(grid_id="sparse", repetitions=2)
        dataset = generate_dataset(design, _TRUTH, (0,))
        self.assertEqual(dataset.regime_id, "N1")
        panel = dataset.panels[0]
        self.assertEqual(panel.panel_id, "ab_pooled")
        self.assertEqual([item.observable_id for item in panel.observables], ["A_plus_B"])
        self.assertEqual(panel.row_count, 4 * 2)  # 4 times x 2 samples, one readout
        self.assertEqual(set(panel.split), {"diagnostic"})


# ---------------------------------------------------------------------------
# Determinism and on-demand generation


class DeterminismTests(unittest.TestCase):
    def test_truth_simulation_replay(self) -> None:
        first = simulate_truth(_TRUTH, _STANDARD, "vehicle")
        second = simulate_truth(_TRUTH, _STANDARD, "vehicle")
        self.assertEqual(first.digest, second.digest)
        self.assertEqual(first.state_UM, second.state_UM)
        self.assertNotEqual(first.digest, simulate_truth(_TRUTH, _STANDARD, "a_ko").digest)

    def test_observe_panel_replay_and_trial_independence(self) -> None:
        first = observe_panel(_TRUTH, _STANDARD, "vehicle", trial_id=0)
        second = observe_panel(_TRUTH, _STANDARD, "vehicle", trial_id=0)
        third = observe_panel(_TRUTH, _STANDARD, "vehicle", trial_id=1)
        self.assertEqual(first.digest, second.digest)
        self.assertNotEqual(first.digest, third.digest)
        self.assertNotEqual(first.value_intensity, third.value_intensity)

    def test_generate_dataset_replay_and_ondemand_trials(self) -> None:
        first = generate_dataset(_STANDARD, _TRUTH, (0, 1, 2))
        second = generate_dataset(_STANDARD, _TRUTH, (0, 1, 2))
        self.assertEqual(first.digest, second.digest)
        self.assertEqual(first.trial_ids, (0, 1, 2))
        self.assertEqual(first.row_count, 3 * _STANDARD.row_count)
        self.assertEqual(len({panel.digest for panel in first.panels}), len(first.panels))
        with self.assertRaises(ContractError):
            generate_dataset(_STANDARD, _TRUTH, (0, 0))
        with self.assertRaises(ContractError):
            generate_dataset(_STANDARD, _TRUTH, ())
        with self.assertRaises(ContractError):
            generate_dataset(_STANDARD, _TRUTH, (-1,))

    def test_arrays_round_trip_through_columns(self) -> None:
        panel = observe_panel(_TRUTH, _STANDARD, "b_drug", trial_id=0)
        arrays = panel.to_arrays()
        self.assertEqual(arrays["value_intensity"].dtype, np.float64)
        self.assertEqual(arrays["censored"].dtype, bool)
        self.assertEqual(arrays["replicate_index"].dtype, np.int64)
        self.assertEqual(
            np.asarray(panel.value_intensity, dtype=np.float64).tolist(),
            arrays["value_intensity"].tolist(),
        )


# ---------------------------------------------------------------------------
# Committed fixture


class FixtureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fixture = load_fixture(FIXTURE_DIR)

    def test_committed_fixture_loads_with_verified_digests(self) -> None:
        self.assertEqual(self.fixture.schema, FIXTURE_SCHEMA)
        self.assertEqual(set(self.fixture.datasets), set(FIXTURE_DATASET_ORDER))
        digests = fixture_digests(FIXTURE_DIR)
        self.assertEqual(set(digests), {"main.npz", "n0.npz", "n1.npz", "manifest.json"})
        manifest = json.loads((FIXTURE_DIR / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema"], FIXTURE_SCHEMA)
        self.assertEqual(manifest["root_seed"], ROOT_SEED)
        self.assertEqual(manifest["reference_concentration_uM"], C_REFERENCE_UM)
        self.assertEqual(manifest["solver"], dict(SOLVER_OPTIONS))
        for key in FIXTURE_DATASET_ORDER:
            entry = manifest["datasets"][key]
            self.assertEqual(entry["sha256"], digests[entry["file"]])
            self.assertEqual(self.fixture.datasets[key].digest, entry["dataset_digest"])
        self.assertEqual(self.fixture.datasets["main"].sample_count, 96)
        self.assertEqual(self.fixture.datasets["main"].row_count, 288)
        self.assertEqual(self.fixture.datasets["n0"].sample_count, 4)
        self.assertEqual(self.fixture.datasets["n0"].row_count, 12)
        self.assertEqual(self.fixture.datasets["n1"].sample_count, 16)
        self.assertEqual(self.fixture.datasets["n1"].row_count, 16)
        self.assertEqual(set(manifest["negative_controls"]), {"n0", "n1"})
        self.assertEqual(manifest["negative_controls"]["n0"]["control_id"], "N0")
        self.assertEqual(manifest["negative_controls"]["n1"]["control_id"], "N1")
        self.assertIn("NOT_TESTABLE", manifest["negative_controls"]["n0"]["expected"])
        self.assertIn("NOT_TESTABLE", manifest["negative_controls"]["n1"]["expected"])

    def test_regenerated_fixture_matches_committed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="stage-i-fixture-") as temporary:
            regenerated = write_fixture(temporary)
            committed = fixture_digests(FIXTURE_DIR)
            # Data archives are byte-stable; the manifest also records the
            # generating environment, which is provenance and may differ across
            # interpreters, so it is compared field-by-field minus that block.
            for name in ("main.npz", "n0.npz", "n1.npz"):
                self.assertEqual(regenerated[name], committed[name], msg=name)
            committed_manifest = json.loads((FIXTURE_DIR / "manifest.json").read_text(encoding="utf-8"))
            regenerated_manifest = json.loads((Path(temporary) / "manifest.json").read_text(encoding="utf-8"))
            for key in set(committed_manifest) - {"generated_with"}:
                self.assertEqual(regenerated_manifest[key], committed_manifest[key], msg=key)
            # Within one environment the writer is fully deterministic.
            second = write_fixture(temporary)
            self.assertEqual(dict(regenerated), dict(second))
            reloaded = load_fixture(temporary)
            for key in FIXTURE_DATASET_ORDER:
                self.assertEqual(reloaded.datasets[key].digest, self.fixture.datasets[key].digest)
                self.assertEqual(
                    reloaded.datasets[key].panels[0].value_intensity,
                    self.fixture.datasets[key].panels[0].value_intensity,
                )

    def test_fixture_tamper_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="stage-i-tamper-") as temporary:
            target = Path(temporary) / "fixture"
            target.mkdir()
            for name in ("main.npz", "n0.npz", "n1.npz", "manifest.json"):
                (target / name).write_bytes((FIXTURE_DIR / name).read_bytes())
            # Re-write one array while keeping the manifest: the file SHA check
            # must reject the tampered archive.
            with np.load(target / "main.npz", allow_pickle=False) as archive:
                arrays = {name: np.array(archive[name]) for name in archive.files}
            arrays["value_intensity"] = arrays["value_intensity"] + 0.25
            from cytoweave.deterministic_npz import save_deterministic_npz

            save_deterministic_npz(target / "main.npz", arrays)
            with self.assertRaises(ContractError):
                load_fixture(target)
        with tempfile.TemporaryDirectory(prefix="stage-i-missing-") as temporary:
            target = Path(temporary) / "fixture"
            target.mkdir()
            for name in ("n0.npz", "n1.npz", "manifest.json"):
                (target / name).write_bytes((FIXTURE_DIR / name).read_bytes())
            with self.assertRaises(ContractError):
                load_fixture(target)
        with tempfile.TemporaryDirectory(prefix="stage-i-json-") as temporary:
            target = Path(temporary) / "fixture"
            target.mkdir()
            for name in ("main.npz", "n0.npz", "n1.npz"):
                (target / name).write_bytes((FIXTURE_DIR / name).read_bytes())
            (target / "manifest.json").write_text("{not json", encoding="utf-8")
            with self.assertRaises(ContractError):
                load_fixture(target)

    def test_default_fixture_dir_is_the_committed_directory(self) -> None:
        self.assertEqual(default_fixture_dir(), FIXTURE_DIR)


# ---------------------------------------------------------------------------
# Frozen API surface


class FrozenApiTests(unittest.TestCase):
    def test_records_are_immutable_and_digestable(self) -> None:
        trajectory = simulate_truth(_TRUTH, _STANDARD, "vehicle")
        panel = observe_panel(_TRUTH, _STANDARD, "vehicle", trial_id=0)
        dataset = generate_dataset(_STANDARD, _TRUTH, (0,))
        for record in (trajectory, panel, dataset):
            self.assertEqual(len(record.digest), 64)
        with self.assertRaises(FrozenInstanceError):
            dataset.dataset_id = "mutated"  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            trajectory.time_min = ()  # type: ignore[misc]
        with self.assertRaises(TypeError):
            CANDIDATE_MECHANISMS["new"] = CANDIDATE_MECHANISMS["M0"]  # type: ignore[index]

    def test_shortcut_accessors(self) -> None:
        trajectory = simulate_truth(_TRUTH, _DENSE, "vehicle")
        np.testing.assert_allclose(trajectory.state("A"), trajectory.state_UM_array()[:, 0])
        with self.assertRaises(ContractError):
            trajectory.state("Z")
        with self.assertRaises(ContractError):
            trajectory.channel_rate("unknown")
        with self.assertRaises(ContractError):
            trajectory.time_index(3.7)
        self.assertGreaterEqual(trajectory.max_mass_balance_residual, 0.0)
        self.assertIsInstance(trajectory.channel_rate_array(), np.ndarray)
        self.assertIsInstance(trajectory.state_scaled_array(), np.ndarray)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
