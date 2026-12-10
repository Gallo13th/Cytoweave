"""Stage J-4 candidate recovery, G3 integration and refusal boundaries.

The tests pin the J-4 contract of
``docs/design/stage-j-real-data-recovery.md`` §3/§4/§4.2:

* the carried J-3 synthetic panel is adapted without re-declaring the model:
  the fast optimizer forward map and the likelihood agree with
  :mod:`cytoweave.stage_j_model`, and regenerating the panel from the declared
  ``J-M1`` truth reproduces the committed fixture rows exactly;
* the declared splits (biological-block, whole-arm, time-grid extrapolation) are
  frozen and sample-disjoint from training;
* J-M0..J-M3 are fitted by bounded multi-start maximum likelihood over the
  pre-registered boxes with one zero-sum batch contrast, and the J-M1 synthetic
  truth is recovered: ``gamma`` inside its 95% profile interval, a closed
  positive profile interval, a converging candidate ranking and a frozen-holdout
  advantage over the null and both alternative mechanisms;
* the pre-registered claim criteria (Holm alpha, closed positive profile,
  holdout advantage, G0/G3, local rank) are all satisfied for the fixture, and a
  claim can not be produced when any of them fails;
* the declared negative controls ``J-N0/J-N1/J-N4`` are refused without a
  compile/simulate/likelihood/fit call, the synthetic truth controls
  (``J-M0`` no feedback, ``J-M2``/``J-M3`` wrong structure) are never falsely
  discovered, and a tampered G0 pre-registration closes the numeric entry;
* the real-data path stays closed without a fresh Stage J *GO* receipt: the
  guarded entry refuses and the process-wide call counters prove no numeric
  call is reached; no network access is possible from the module;
* every report is synthetic-only, deterministic (digest replay) and free of
  real-data markers, accessions and local absolute paths.
"""

from __future__ import annotations

import ast
from pathlib import Path
import json
import unittest

import numpy as np

from cytoweave.errors import ContractError
import cytoweave.stage_j_model as model
import cytoweave.stage_j_recovery as recovery


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "src" / "cytoweave" / "stage_j_recovery.py"

#: Reduced offline numeric budget of the test run.  The statistical thresholds
#: are never part of this configuration: they are read from the frozen
#: pre-registration inside every run.
TEST_CONFIG = recovery.RecoveryConfig(
    n_starts=1,
    max_iterations=40,
    profile_grid_points=5,
    profile_refine_iterations=2,
    profile_max_iterations=25,
)

#: Cheaper control budget for the wrong-structure truth controls; their verdict
#: is decided by the boundary LRT / BIC / holdout evidence (G3 off).
CONTROL_CONFIG = recovery.RecoveryConfig(
    n_starts=1,
    max_iterations=25,
    evaluate_profiles=False,
    evaluate_local_rank=False,
)

#: Cheapest budget used only for the non-feedback control and digest replay.
SMOKE_CONFIG = recovery.RecoveryConfig(
    n_starts=1,
    max_iterations=25,
    profile_grid_points=3,
    profile_refine_iterations=1,
    profile_max_iterations=10,
)

_CACHE: dict[str, object] = {}


def _cached(key: str, builder):
    if key not in _CACHE:
        _CACHE[key] = builder()
    return _CACHE[key]


def main_report() -> recovery.RecoveryReport:
    return _cached("main", lambda: recovery.run_synthetic_recovery(config=TEST_CONFIG))


def main_dataset() -> recovery.RecoveryDataset:
    return _cached("dataset", recovery.load_recovery_dataset)


def no_feedback_control() -> recovery.RecoveryReport:
    return _cached("control_j0", lambda: recovery.run_truth_control("J-M0", config=SMOKE_CONFIG))


def wrong_structure_control(mechanism_id: str) -> recovery.RecoveryReport:
    return _cached(
        "control_" + mechanism_id,
        lambda: recovery.run_truth_control(mechanism_id, config=CONTROL_CONFIG),
    )


def replay_run() -> recovery.RecoveryReport:
    cheap = recovery.RecoveryConfig(
        n_starts=1,
        max_iterations=20,
        evaluate_profiles=False,
        evaluate_local_rank=False,
    )
    return _cached(
        "replay_1",
        lambda: recovery.recover_dataset(main_dataset(), config=cheap),
    )


def replay_run_again() -> recovery.RecoveryReport:
    cheap = recovery.RecoveryConfig(
        n_starts=1,
        max_iterations=20,
        evaluate_profiles=False,
        evaluate_local_rank=False,
    )
    return _cached(
        "replay_2",
        lambda: recovery.recover_dataset(main_dataset(), config=cheap),
    )


class AdapterContractTests(unittest.TestCase):
    """The adapter reuses the declared J-3 model; it never re-declares it."""

    def test_declared_splits_are_frozen_and_sample_disjoint(self) -> None:
        dataset = main_dataset()
        self.assertEqual(tuple(sorted(dataset.holdouts)), tuple(sorted(recovery.SPLIT_IDS)))
        training = dataset.training
        self.assertEqual(training.n_rows, 400)
        self.assertEqual(training.n_samples, 90)
        self.assertEqual(set(row.biological_block_id for row in training.rows), {"block_1", "block_2"})
        self.assertEqual(set(row.grid_id for row in training.rows), {recovery.TRAINING_GRID})
        self.assertEqual(
            set(row.arm_id for row in training.rows),
            set(model.ARM_IDS) - {recovery.ARM_HOLDOUT_ARM},
        )
        self.assertEqual(set(row.biological_block_id for row in dataset.holdouts[recovery.BLOCK_HOLDOUT].rows), {"block_3"})
        self.assertEqual(
            set(row.arm_id for row in dataset.holdouts[recovery.ARM_HOLDOUT].rows),
            {recovery.ARM_HOLDOUT_ARM},
        )
        self.assertEqual(
            set(row.grid_id for row in dataset.holdouts[recovery.TIME_HOLDOUT].rows),
            {recovery.TIME_HOLDOUT_GRID},
        )
        training_samples = set(training.sample_ids)
        for split_id in recovery.SPLIT_IDS:
            self.assertFalse(training_samples & set(dataset.holdouts[split_id].sample_ids))
        self.assertTrue(dataset.synthetic_only)
        self.assertFalse(dataset.real_data)

    def test_regenerated_m1_truth_reproduces_committed_fixture(self) -> None:
        panel = model.load_synthetic_panel()
        control = recovery.build_truth_control_dataset("J-M1")
        self.assertEqual(len(control.observations), len(panel.observations))
        for committed, regenerated in zip(panel.observations, control.observations):
            self.assertEqual(committed.digest, regenerated.digest)

    def test_forward_map_matches_declared_solver(self) -> None:
        times = model.declared_grid(recovery.TRAINING_GRID).time_points_s
        for mechanism_id in model.CANDIDATE_IDS:
            parameters = model.truth_parameters(mechanism_id)
            for arm_id in ("egf_20", recovery.ARM_HOLDOUT_ARM, "vehicle"):
                declared = model.simulate_states(mechanism_id, parameters, arm_id, times)
                for forward_map, tolerance in (
                    (recovery.DEFAULT_REPORTED_FORWARD_MAP, 1e-8),
                    (recovery.DEFAULT_OPTIMIZATION_FORWARD_MAP, 5e-3),
                ):
                    reproduced = recovery._simulate_trajectory(
                        mechanism_id, dict(parameters.values), arm_id, times, forward_map
                    )
                    self.assertLess(float(np.max(np.abs(reproduced - declared))), tolerance)

    def test_fast_optimizer_map_is_accurate_enough_for_the_declared_likelihood(self) -> None:
        dataset = main_dataset()
        free = {
            name: model.truth_parameters("J-M1").values[name]
            for name in model.candidate_free_parameters("J-M1")
        }
        declared, _bounds = recovery._declared_parameters("J-M1", free)
        batch = np.array([0.035, -0.035])
        fast = recovery._split_nll(
            dataset.training, "J-M1", declared, batch, recovery.DEFAULT_OPTIMIZATION_FORWARD_MAP
        )
        reported = recovery._split_nll(
            dataset.training, "J-M1", declared, batch, recovery.DEFAULT_REPORTED_FORWARD_MAP
        )
        self.assertLess(abs(float(fast) - float(reported)), recovery.DEFAULT_FORWARD_MAP_TOLERANCE)

    def test_likelihood_matches_declared_readout_likelihood(self) -> None:
        dataset = main_dataset()
        free = {
            name: model.truth_parameters("J-M1").values[name]
            for name in model.candidate_free_parameters("J-M1")
        }
        declared, _bounds = recovery._declared_parameters("J-M1", free)
        batch = np.array([0.035, -0.035])
        contributions = recovery._log_contributions(
            dataset.training, "J-M1", declared, batch, recovery.DEFAULT_REPORTED_FORWARD_MAP
        )
        trajectories = {
            (row.grid_id, row.arm_id): model.simulate_states(
                "J-M1",
                model.truth_parameters("J-M1"),
                row.arm_id,
                model.declared_grid(row.grid_id).time_points_s,
            )
            for row in dataset.training.rows
        }
        for index, row in enumerate(dataset.training.rows[:120]):
            grid = model.declared_grid(row.grid_id)
            time_index = grid.time_points_s.index(row.time_s)
            states = {
                state: float(trajectories[(row.grid_id, row.arm_id)][time_index, position])
                for position, state in enumerate(model.STATE_IDS)
            }
            median = model.observation_median(row.observable_id, states, batch_id=row.batch_id)
            operator = model.declared_observation_operator(row.observable_id)
            reference = model.readout_log_likelihood(
                np.array([median]),
                np.array([row.response_value if row.response_value is not None else 1.0]),
                detection_limit=row.detection_limit,
                censored=np.array([row.censored]),
                missing=np.array([row.missing]),
                saturated=np.array([row.saturated]),
                saturation_limit=operator.saturation_limit,
            )
            self.assertAlmostEqual(float(contributions[index]), float(reference.total), places=9)


class RecoveryContractTests(unittest.TestCase):
    """The pre-registered J-M1 synthetic truth is recovered and supported."""

    def test_main_report_is_supported_under_all_pre_registered_criteria(self) -> None:
        report = main_report()
        self.assertEqual(report.edge_claim.status, "SUPPORTED_WITHIN_REGISTERED_CANDIDATES")
        self.assertTrue(report.edge_claim.supported)
        self.assertEqual(report.edge_claim.failed_criteria, ())
        self.assertTrue(all(report.edge_claim.criteria.values()))
        self.assertTrue(report.readiness.fit_ready)
        for fit in report.comparison.candidate_fits:
            self.assertEqual(fit.numeric_status, "OK")

    def test_gamma_truth_is_recovered_inside_a_closed_positive_profile_interval(self) -> None:
        report = main_report()
        claim = report.edge_claim
        truth = float(model.truth_parameters("J-M1").values["gamma"])
        self.assertAlmostEqual(claim.gamma_estimate, truth, delta=0.6)
        self.assertIsNotNone(claim.gamma_profile_lower)
        self.assertIsNotNone(claim.gamma_profile_upper)
        self.assertLess(float(claim.gamma_profile_lower), truth)
        self.assertGreater(float(claim.gamma_profile_upper), truth)
        self.assertGreater(float(claim.gamma_profile_lower), 0.0)
        self.assertEqual(claim.gamma_ci_status, "closed")
        profile = report.g3.profiles["J-M1:gamma"]
        self.assertEqual(profile.classification, "IDENTIFIABLE")
        self.assertIn(0.0, [point.parameter_value for point in profile.grid])
        for point in profile.grid:
            self.assertGreaterEqual(point.nll, profile.mle_nll - 1e-6)

    def test_batch_intercepts_are_recovered_with_the_declared_zero_sum(self) -> None:
        report = main_report()
        fit = report.comparison.fit_for("J-M1")
        offsets = dict(fit.batch_log_offsets)
        self.assertAlmostEqual(offsets["batch_1"], model.BATCH_LOG_OFFSETS["batch_1"], delta=0.01)
        self.assertAlmostEqual(offsets["batch_1"] + offsets["batch_2"], 0.0, places=12)

    def test_boundary_lrt_and_bic_select_the_primary_candidate(self) -> None:
        report = main_report()
        comparison = report.comparison
        self.assertEqual(comparison.selected_candidate, "J-M1")
        lrt = dict(comparison.boundary_lrt)
        self.assertLessEqual(lrt["J-M1"]["holm_adjusted_p_value"], 0.05)
        self.assertGreater(lrt["J-M1"]["statistic"], 0.0)
        self.assertGreater(lrt["J-M2"]["holm_adjusted_p_value"], 0.05)
        self.assertGreater(lrt["J-M3"]["holm_adjusted_p_value"], 0.05)
        null_bic = comparison.fit_for("J-M0").bic
        primary_bic = comparison.fit_for("J-M1").bic
        self.assertGreater(null_bic - primary_bic, 10.0)
        ranks = {record.candidate_id: record for record in comparison.ranking}
        self.assertEqual(ranks["J-M1"].rank_bic, 1)
        self.assertEqual(ranks["J-M1"].rank_nll, 1)

    def test_alternative_mechanism_coefficients_stay_near_zero(self) -> None:
        report = main_report()
        comparison = report.comparison
        self.assertLess(comparison.fit_for("J-M2").parameters["lambda"], 0.1)
        self.assertLess(comparison.fit_for("J-M3").parameters["delta"], 0.1)
        self.assertEqual(report.g3.profiles["J-M2:lambda"].classification, "NOT_IDENTIFIABLE")
        self.assertEqual(report.g3.profiles["J-M3:delta"].classification, "NOT_IDENTIFIABLE")

    def test_holdout_advantage_meets_the_pre_registered_threshold(self) -> None:
        report = main_report()
        threshold = report.thresholds["holdout_log_score_gain_nats_per_independent_sample"]
        self.assertAlmostEqual(threshold, 0.02, places=12)
        advantages = tuple(report.comparison.paired_advantages)
        self.assertEqual(len(advantages), len(recovery.SPLIT_IDS) * 3)
        for record in advantages:
            self.assertGreaterEqual(record.lower_95_bound, threshold, msg=f"{record.split_id}/{record.comparator_id}")
            self.assertTrue(record.passes)
        for split_id, score in report.comparison.holdout_scores["J-M1"].items():
            self.assertTrue(score.calibration_pass, msg=split_id)

    def test_holdouts_are_scored_after_the_fit_is_frozen(self) -> None:
        report = main_report()
        comparison = report.comparison
        self.assertEqual(
            set(comparison.holdout_scores["J-M1"]), set(recovery.SPLIT_IDS)
        )
        for split_id in recovery.SPLIT_IDS:
            score = comparison.holdout_scores["J-M1"][split_id]
            self.assertGreater(score.n_rows, 0)
            self.assertGreater(score.n_samples, 0)
            self.assertLess(abs(score.coverage_90 - 0.90), score.calibration_tolerance)

    def test_equivalence_classes_include_the_declared_reduction(self) -> None:
        report = main_report()
        classes = tuple(report.comparison.equivalence_classes)
        reduction = [record for record in classes if record.kind == "declared_analytic_reduction"]
        self.assertEqual(len(reduction), 1)
        self.assertEqual(reduction[0].candidate_ids, tuple(model.CANDIDATE_IDS))
        self.assertLess(reduction[0].value, 1e-9)
        for candidate in recovery.ALTERNATIVE_CANDIDATES:
            self.assertEqual(
                recovery._declared_transform(candidate)[0][-1],
                recovery.CANDIDATE_TARGET[candidate],
            )


class G3ContractTests(unittest.TestCase):
    """G3 profiles and local rank are filled and marked synthetic-only."""

    def test_profiles_and_local_rank_are_reported_for_every_candidate(self) -> None:
        report = main_report()
        g3 = report.g3
        self.assertTrue(g3.synthetic_only)
        for key in ("J-M1:gamma", "J-M2:lambda", "J-M3:delta"):
            self.assertIn(key, g3.profiles)
            self.assertTrue(g3.profiles[key].synthetic_only)
            self.assertEqual(g3.profiles[key].parameter, key.split(":")[1])
        for candidate in model.CANDIDATE_IDS:
            local = g3.local_identifiability[candidate]
            self.assertTrue(local.synthetic_only)
            expected_dimension = len(model.candidate_free_parameters(candidate)) + 1
            self.assertEqual(len(local.parameter_names) + 1, expected_dimension)
            self.assertEqual(local.rank + local.null_space_dimension, expected_dimension)
            self.assertEqual(local.numeric_status, "OK")
        primary = g3.local_identifiability["J-M1"]
        self.assertEqual(primary.rank, len(primary.parameter_names) + 1)
        self.assertEqual(primary.null_space_dimension, 0)
        self.assertGreater(primary.standard_errors["gamma"], 0.0)
        self.assertNotEqual(primary.classification, "NOT_IDENTIFIABLE")

    def test_profiles_use_the_pre_registered_lr_threshold(self) -> None:
        report = main_report()
        expected = float(report.thresholds["lr_threshold"])
        for profile in report.g3.profiles.values():
            self.assertAlmostEqual(profile.lr_threshold, expected, places=9)
            self.assertGreater(profile.n_profile_refits, 0)


class NegativeControlTests(unittest.TestCase):
    """Declared negative controls and wrong-truth controls are refused."""

    def test_structural_negative_controls_are_refused_without_numeric_calls(self) -> None:
        report = main_report()
        controls = {control.control_id: control for control in report.negative_controls}
        self.assertEqual(set(controls), {"J-N0", "J-N1", "J-N4"})
        for control in controls.values():
            self.assertEqual(control.status, "NOT_TESTABLE")
            self.assertTrue(control.evaluated)
            for count in control.numeric_calls.values():
                self.assertEqual(count, 0, msg=control.control_id)
        preregistration = model.preregistration_payload()
        declared = {entry["control_id"]: entry["expected"] for entry in preregistration["negative_controls"]}
        for control_id, expected in declared.items():
            self.assertEqual(controls[control_id].expected, expected)

    def test_no_feedback_truth_control_is_absent_not_supported(self) -> None:
        report = no_feedback_control()
        self.assertEqual(report.edge_claim.status, "ABSENT")
        self.assertFalse(report.edge_claim.supported)
        self.assertFalse(report.edge_claim.criteria["BOUNDARY_LRT_HOLM_SIGNIFICANT"])
        self.assertEqual(report.comparison.selected_candidate, "J-M0")

    def test_wrong_structure_truth_controls_are_not_false_discoveries(self) -> None:
        for mechanism_id in ("J-M2", "J-M3"):
            report = wrong_structure_control(mechanism_id)
            self.assertNotEqual(
                report.edge_claim.status,
                "SUPPORTED_WITHIN_REGISTERED_CANDIDATES",
                msg=mechanism_id,
            )
            self.assertFalse(report.edge_claim.supported)
            self.assertEqual(report.comparison.selected_candidate, mechanism_id)
            self.assertEqual(report.edge_claim.status, "ABSENT")

    def test_tampered_g0_preregistration_closes_the_numeric_entry(self) -> None:
        panel = model.load_synthetic_panel()
        tampered = dict(panel.preregistration)
        tampered["target_fit_started_at"] = "2026-12-10T00:00:00+08:00"
        dataset = recovery.load_recovery_dataset(panel, preregistration=tampered)
        readiness = recovery.assess_synthetic_fit_readiness(dataset)
        self.assertFalse(readiness.fit_ready)
        self.assertIn("PREREGISTRATION_FROZEN", [check.check_id for check in readiness.checks if not check.passed])
        recovery.reset_call_counters()
        report = recovery.recover_dataset(dataset, config=SMOKE_CONFIG)
        self.assertEqual(report.edge_claim.status, "NOT_TESTABLE")
        self.assertIsNone(report.comparison)
        self.assertIsNone(report.g3)
        counts = recovery.call_counts()
        for name in ("compile", "simulate", "likelihood", "fit", "profile"):
            self.assertEqual(counts[name], 0, msg=name)


class RealDataBoundaryTests(unittest.TestCase):
    """The real-data path is closed and cannot reach any numeric call."""

    def test_real_data_entry_requires_a_stage_j_go_receipt(self) -> None:
        recovery.reset_call_counters()
        with self.assertRaises(ContractError):
            recovery.require_real_data_entry(None)
        with self.assertRaises(ContractError):
            recovery.require_real_data_entry(object())  # wrong type
        with self.assertRaises(ContractError):
            recovery.attempt_real_data_recovery(gate=None)
        counts = recovery.call_counts()
        for name in ("compile", "simulate", "likelihood", "fit", "profile"):
            self.assertEqual(counts[name], 0, msg=name)

    def test_report_is_synthetic_only_and_carries_no_real_data_marker(self) -> None:
        report = main_report()
        self.assertTrue(report.synthetic_only)
        self.assertFalse(report.real_data)
        self.assertTrue(report.real_data_path_closed)
        text = json.dumps(report.to_dict(), sort_keys=True)
        for marker in model.REAL_DATA_MARKERS:
            self.assertNotIn(marker, text)
        for marker in model.LOCAL_PATH_MARKERS:
            self.assertNotIn(marker, text)
        self.assertNotIn("http", text.lower())

    def test_module_declares_no_network_access(self) -> None:
        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        for forbidden in ("socket", "urllib", "http", "requests", "ftplib", "aiohttp", "boto3"):
            self.assertNotIn(forbidden, imported)


class DeterminismAndDigestTests(unittest.TestCase):
    """Every report is deterministic and digest replayable."""

    def test_digest_replay_is_byte_identical(self) -> None:
        first = replay_run()
        second = replay_run_again()
        self.assertEqual(first.digest, second.digest)
        self.assertEqual(json.dumps(first.to_dict(), sort_keys=True), json.dumps(second.to_dict(), sort_keys=True))

    def test_report_digest_is_recomputable_from_its_own_payload(self) -> None:
        report = main_report()
        payload = report.to_dict()
        recorded = payload.pop("report_digest")
        self.assertEqual(recorded, report.digest)
        from cytoweave.specs import stable_digest

        self.assertEqual(recorded, stable_digest(payload))

    def test_numeric_call_counters_increase_on_the_synthetic_path(self) -> None:
        recovery.reset_call_counters()
        recovery.recover_dataset(main_dataset(), config=SMOKE_CONFIG)
        counts = recovery.call_counts()
        for name in ("compile", "simulate", "likelihood", "fit", "profile"):
            self.assertGreater(counts[name], 0, msg=name)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
