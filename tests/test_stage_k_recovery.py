"""Stage K-4 discovery and retrospective scoring tests.

The tests pin the properties K-4 must guarantee from
``docs/design/stage-k-relative-data-discovery.md`` §3/§4/§6:

* numeric entry is reachable only through a fresh relative ``GO``
  :class:`cytoweave.stage_k_gate.StageKNumericEntry`; a ``NO_GO`` report refuses
  before any compile/simulate/likelihood/fit/profile call;
* the nine fitted structures are fitted on the K-3 benchmark panels with
  bounded deterministic multi-start maximum likelihood, and the report carries
  NLL/AIC/BIC, the nested boundary LRT against each declared parent, the profile
  feedback coefficient and both frozen holdout scores;
* the recoverable K-M2 truth is recovered as the declared
  ``{K-M2, K-M7.MEK, K-M7.TERM}`` equivalence class, and the exact molecular
  node is never fabricated;
* the no-feedback, reverse-direction, wrong-sign and observation-equivalent
  benchmarks abort, or are reported as a direction / sign error or
  ``NOT_TESTABLE``, and are never counted as a true positive;
* the edge scorecard scores E01-E04 as a hardcoded public-skeleton replay (never
  data discovery), E05 as the hidden directed + signed positive, and reports
  precision/recall/coverage/abstention with explicit denominators;
* the declared N0/N1 negative controls do not force a discovery;
* two independent runs are byte-identical (deterministic replay);
* the real local exploratory route requires the explicit acknowledgement token,
  reports ``EXPLORATORY_RELATIVE_ONLY`` under a pre-admission flag, makes no
  GO/absolute/concentration/causal claim, never loads the hidden truth, never
  writes real intensities and opens no network connection;
* the module imports no network package and every report is free of real-data
  markers, local paths and URLs.

The synthetic tests use the committed K-2/K-3 artifacts only.  The exploratory
tests use the committed synthetic K-1 bundle as an *offline rehearsal* of the
local route; the real EV2 workbook is never read.  All negative cases operate
on throw-away copies and the committed bytes are never modified.
"""

from __future__ import annotations

import ast
import contextlib
import io
import json
import math
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from cytoweave.errors import ContractError
from cytoweave.specs import stable_digest
import cytoweave.stage_k_gate as gate
import cytoweave.stage_k_model as model
import cytoweave.stage_k_recovery as recovery


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "src" / "cytoweave" / "stage_k_recovery.py"
VERIFIER_PATH = ROOT / "tools" / "verify" / "verify_stage_k_recovery.py"

#: Declared reduced battery budget of the test suite.  Statistical thresholds
#: are the frozen module constants, never test overrides.
BATTERY_CONFIG = recovery.RecoveryConfig(
    n_starts=1,
    max_iterations=18,
    profile_grid_points=5,
    profile_refine_iterations=2,
    profile_max_iterations=10,
    control_n_starts=1,
    control_max_iterations=10,
)

#: A smaller budget for the deterministic replay of the main benchmark only.
DETERMINISM_CONFIG = recovery.RecoveryConfig(
    n_starts=1,
    max_iterations=12,
    profile_grid_points=4,
    profile_refine_iterations=2,
    profile_max_iterations=8,
    control_n_starts=1,
    control_max_iterations=6,
)

#: A smaller budget for the offline exploratory rehearsal.
EXPLORATORY_CONFIG = recovery.RecoveryConfig(
    n_starts=1,
    max_iterations=10,
    profile_grid_points=3,
    profile_refine_iterations=1,
    profile_max_iterations=6,
    control_n_starts=1,
    control_max_iterations=6,
)

FEEDBACK_CLASS = ("K-M2", "K-M7.MEK", "K-M7.TERM")
HOLDOUT_SPLITS = ("replicate_holdout", "time_holdout")

_BATTERY: dict[str, object] = {}


def synthetic_report() -> recovery.SyntheticRecoveryReport:
    """Return the lazily-built shared synthetic battery report."""

    cached = _BATTERY.get("report")
    if cached is None:
        started = time.monotonic()
        cached = recovery.run_default_synthetic_recovery(config=BATTERY_CONFIG)
        _BATTERY["elapsed"] = time.monotonic() - started
        _BATTERY["report"] = cached
    return cached  # type: ignore[return-value]


def determinism_runs() -> tuple[recovery.SyntheticRecoveryReport, recovery.SyntheticRecoveryReport]:
    """Return two independently computed replays of the main-benchmark pipeline."""

    cached = _BATTERY.get("determinism")
    if cached is None:
        runs = tuple(
            recovery.run_synthetic_recovery(
                recovery.synthetic_numeric_entry(),
                config=DETERMINISM_CONFIG,
                benchmarks=("BK-RECOVERABLE",),
            )
            for _ in range(2)
        )
        _BATTERY["determinism"] = runs
        cached = runs
    return cached  # type: ignore[return-value]


def exploratory_report() -> recovery.ExploratoryReport:
    """Return the shared offline rehearsal of the exploratory route."""

    cached = _BATTERY.get("exploratory")
    if cached is None:
        cached = recovery.run_exploratory_recovery(
            recovery.synthetic_rehearsal_products(),
            ack_exploratory=recovery.EXPLORATORY_ACKNOWLEDGEMENT,
            config=EXPLORATORY_CONFIG,
        )
        _BATTERY["exploratory"] = cached
    return cached  # type: ignore[return-value]


def no_go_entry() -> gate.StageKNumericEntry:
    """Return a guarded numeric entry closed by a tampered admission request."""

    inputs = gate.load_admission_inputs().updated(receipt=None)
    report = gate.evaluate_relative_admission(inputs)
    return gate.numeric_entry(report)


class DeclaredRecoveryContractTests(unittest.TestCase):
    def test_schema_identities_are_declared(self) -> None:
        self.assertEqual(recovery.RECOVERY_SCHEMA, "cytoweave.stage_k.synthetic_recovery/v1")
        self.assertEqual(recovery.SCORECARD_SCHEMA, "cytoweave.stage_k.edge_scorecard/v1")
        self.assertEqual(recovery.EXPLORATORY_SCHEMA, "cytoweave.stage_k.exploratory_report/v1")
        self.assertEqual(recovery.RELATIVE_ONLY, "RELATIVE_ONLY")
        self.assertEqual(recovery.EXPLORATORY_CLAIM_SCOPE, "EXPLORATORY_RELATIVE_ONLY")
        self.assertEqual(recovery.FEEDBACK_EQUIVALENCE_CLASS, model.RECOVERABLE_EQUIVALENCE_CLASS)

    def test_recovery_config_rejects_invalid_budget(self) -> None:
        with self.assertRaises(ContractError):
            recovery.RecoveryConfig(n_starts=0)
        with self.assertRaises(ContractError):
            recovery.RecoveryConfig(max_iterations=-1)
        with self.assertRaises(ContractError):
            recovery.RecoveryConfig(forward_map_tolerance=0.0)

    def test_control_budget_keeps_the_statistical_thresholds(self) -> None:
        reduced = BATTERY_CONFIG.control_budget()
        self.assertLessEqual(reduced.n_starts, BATTERY_CONFIG.n_starts)
        self.assertLessEqual(reduced.max_iterations, BATTERY_CONFIG.control_max_iterations)
        self.assertFalse(reduced.evaluate_profiles)
        self.assertEqual(recovery.FAMILY_ALPHA, 0.05)
        self.assertEqual(recovery.HOLDOUT_LOG_SCORE_GAIN, 0.02)
        self.assertEqual(recovery.BIC_EQUIVALENCE_TOLERANCE, 2.0)

    def test_report_is_synthetic_relative_only(self) -> None:
        report = synthetic_report()
        self.assertTrue(report.synthetic_only)
        self.assertFalse(report.real_data)
        self.assertFalse(report.network_used)
        self.assertFalse(report.writes_data)
        self.assertFalse(report.absolute_claims)
        self.assertFalse(report.concentration_estimable)
        self.assertEqual(report.claim_scope, "RELATIVE_ONLY")
        self.assertEqual(report.admission_decision, "GO")
        self.assertTrue(report.numeric_entry_allowed)

    def test_absolute_claim_scope_is_refused(self) -> None:
        report = synthetic_report()
        with self.assertRaises(ContractError):
            report.updated(claim_scope="ABSOLUTE")
        with self.assertRaises(ContractError):
            report.updated(absolute_claims=True)

    def test_config_digest_is_recorded(self) -> None:
        report = synthetic_report()
        self.assertEqual(report.config, BATTERY_CONFIG.to_dict())
        self.assertEqual(report.config["optimizer"], "L-BFGS-B")

    def test_report_payload_has_no_real_data_or_path_markers(self) -> None:
        payload = json.dumps(synthetic_report().to_dict(), sort_keys=True)
        for marker in model.REAL_DATA_MARKERS:
            self.assertNotIn(marker, payload)
        for marker in model.LOCAL_PATH_MARKERS:
            self.assertNotIn(marker, payload)
        self.assertNotIn("http", payload.lower())

    def test_bounded_test_battery_runtime(self) -> None:
        synthetic_report()
        elapsed = float(_BATTERY["elapsed"])
        self.assertLess(elapsed, 240.0, "the declared reduced test battery exceeded its bounded runtime")


class SyntheticRecoveryTests(unittest.TestCase):
    def test_main_hidden_edge_is_recovered(self) -> None:
        claim = synthetic_report().hidden_edge_claim
        self.assertEqual(claim.status, "RECOVERED")
        self.assertTrue(claim.recovered)
        self.assertEqual(claim.failed_criteria, ())
        self.assertEqual(claim.edge_id, "E05")
        self.assertEqual(claim.direction, "ERK -> effective RAF")
        self.assertEqual(claim.sign, "-")

    def test_hidden_truth_is_loaded_only_after_the_lock(self) -> None:
        report = synthetic_report()
        self.assertTrue(report.truth_loaded_after_lock)
        self.assertTrue(report.hidden_edge_claim.truth_loaded_after_lock)
        self.assertEqual(report.evaluation_lock_digest, model.evaluation_lock().digest)
        self.assertEqual(report.hidden_truth_digest, model.hidden_truth_digest())
        self.assertNotEqual(report.candidate_results_digest, "")
        self.assertNotEqual(report.evidence_summary_digest, "")

    def test_all_nine_structures_are_fitted_and_numerically_resolved(self) -> None:
        run = synthetic_report().run_for("BK-RECOVERABLE")
        self.assertEqual(len(run.comparison.fits), len(model.STRUCTURE_IDS))
        self.assertEqual(
            tuple(fit.structure_id for fit in run.comparison.fits), model.STRUCTURE_IDS,
        )
        for fit in run.comparison.fits:
            self.assertEqual(fit.numeric_status, "OK")
            self.assertTrue(fit.converged)
            self.assertGreaterEqual(fit.n_effective, recovery.MIN_REQUIRED_TRAINING_ROWS)
            self.assertAlmostEqual(fit.aic, 2.0 * fit.k_free + 2.0 * fit.nll, places=9)
            self.assertAlmostEqual(fit.bic, fit.k_free * math.log(fit.n_effective) + 2.0 * fit.nll, places=9)

    def test_shared_kinetic_module_is_held_at_the_declared_reference(self) -> None:
        run = synthetic_report().run_for("BK-RECOVERABLE")
        for fit in run.comparison.fits:
            self.assertEqual(
                set(fit.mechanism_values), set(recovery._mechanism_parameters(fit.structure_id)),
            )
            for name in model.SHARED_KINETIC_PARAMETERS:
                self.assertNotIn(name, fit.mechanism_values)
            for name, value in fit.mechanism_values.items():
                definition = model.PARAMETER_DEFINITION_MAP[name]
                self.assertGreaterEqual(value, definition.lower)
                self.assertLessEqual(value, definition.upper)

    def test_feedback_class_is_recovered_with_the_declared_equivalence(self) -> None:
        claim = synthetic_report().hidden_edge_claim
        self.assertEqual(tuple(claim.declared_equivalence_class), FEEDBACK_CLASS)
        self.assertTrue(set(FEEDBACK_CLASS).issubset(set(claim.recovered_class)))
        self.assertFalse(claim.exact_node_identified)
        self.assertEqual(
            set(claim.recovered_structures) & set(FEEDBACK_CLASS),
            set(claim.recovered_structures),
        )

    def test_boundary_lrt_is_holm_adjusted(self) -> None:
        comparison = synthetic_report().run_for("BK-RECOVERABLE").comparison
        self.assertEqual(tuple(record.structure_id for record in comparison.boundary_lrt), tuple(recovery.LRT_FAMILY))
        record = comparison.lrt_for("K-M2")
        self.assertLessEqual(record.holm_adjusted_p_value, recovery.FAMILY_ALPHA)
        self.assertTrue(record.significant)
        self.assertGreater(record.statistic, 0.0)
        # A structurally absent feedback term cannot reject its own parent.
        absent = comparison.lrt_for("K-M3")
        self.assertFalse(absent.significant)

    def test_profiled_feedback_coefficient_excludes_zero(self) -> None:
        run = synthetic_report().run_for("BK-RECOVERABLE")
        profile = run.profiles["K-M2"]
        self.assertEqual(profile.parameter, "gamma_raf")
        self.assertEqual(profile.ci_status, "closed")
        self.assertTrue(profile.excludes_zero)
        self.assertIsNotNone(profile.lower)
        self.assertIsNotNone(profile.upper)
        self.assertGreater(float(profile.lower), 0.0)
        self.assertGreater(float(profile.upper), float(profile.lower))
        self.assertEqual(profile.classification, "IDENTIFIABLE")
        self.assertGreater(profile.n_evaluations, 0)

    def test_ranking_uses_nll_aic_and_bic(self) -> None:
        comparison = synthetic_report().run_for("BK-RECOVERABLE").comparison
        by_structure = {fit.structure_id: fit for fit in comparison.fits}
        best_bic = min(fit.bic for fit in comparison.fits)
        best_aic = min(fit.aic for fit in comparison.fits)
        best_nll = min(fit.nll for fit in comparison.fits)
        for record in comparison.ranking:
            fit = by_structure[record.structure_id]
            self.assertAlmostEqual(record.delta_bic, fit.bic - best_bic, places=9)
            self.assertAlmostEqual(record.delta_aic, fit.aic - best_aic, places=9)
            self.assertAlmostEqual(record.delta_nll, fit.nll - best_nll, places=9)
        self.assertEqual(comparison.selected_structure_id, min(comparison.fits, key=lambda fit: (fit.bic, fit.structure_id)).structure_id)


class SyntheticRefusalTests(unittest.TestCase):
    def test_no_feedback_benchmark_abstains(self) -> None:
        run = synthetic_report().run_for("BK-NO-FEEDBACK")
        self.assertEqual(run.verdict.verdict, "ABSTAIN")
        self.assertEqual(run.verdict.claim_status, "ABSTAIN")
        self.assertEqual(run.verdict.claim_outcome, "TN")
        self.assertEqual(run.comparison.selected_structure_id, "K-M0")

    def test_reverse_direction_control_is_a_direction_error(self) -> None:
        run = synthetic_report().run_for("BK-REVERSE-DIRECTION")
        self.assertEqual(run.verdict.verdict, "WRONG_DIRECTION")
        self.assertEqual(run.verdict.truth_relation, "REVERSE_DIRECTION")
        self.assertTrue(run.verdict.direction_error)
        self.assertNotEqual(run.verdict.claim_outcome, "TP")
        self.assertNotEqual(run.verdict.claim_status, "RECOVERED")

    def test_wrong_sign_control_is_a_sign_error(self) -> None:
        run = synthetic_report().run_for("BK-WRONG-SIGN")
        self.assertEqual(run.verdict.verdict, "WRONG_SIGN")
        self.assertEqual(run.verdict.truth_relation, "OPPOSITE_SIGN")
        self.assertTrue(run.verdict.sign_error)
        self.assertNotEqual(run.verdict.claim_outcome, "TP")
        self.assertNotEqual(run.verdict.claim_status, "RECOVERED")

    def test_observation_equivalent_benchmark_refuses(self) -> None:
        run = synthetic_report().run_for("BK-EQUIVALENT-UNOBSERVED")
        self.assertEqual(run.verdict.claim_status, "NOT_TESTABLE")
        self.assertEqual(run.verdict.verdict, "ABSTAIN")
        self.assertEqual(run.verdict.claim_outcome, "NA")
        self.assertEqual(run.verdict.truth_relation, "NOT_TESTABLE")
        self.assertNotEqual(run.verdict.claim_status, "RECOVERED")

    def test_gauge_equivalent_benchmark_is_recovered(self) -> None:
        run = synthetic_report().run_for("BK-EQUIVALENT-GAUGE")
        self.assertEqual(run.verdict.verdict, "RECOVERED")
        self.assertEqual(run.verdict.claim_status, "RECOVERED")
        kinds = {record.kind for record in run.comparison.equivalence_classes}
        self.assertIn("gauge_equivalence", kinds)

    def test_every_benchmark_verdict_matches_its_expected_class(self) -> None:
        report = synthetic_report()
        expected = {benchmark_id: model.benchmark_spec(benchmark_id).expected_verdict for benchmark_id in model.BENCHMARK_IDS}
        for run in report.runs:
            self.assertEqual(run.verdict.expected_verdict, expected[run.benchmark_id])
            self.assertIn(run.verdict.verdict, recovery.BENCHMARK_VERDICTS)
            self.assertIn(run.verdict.claim_status, recovery.HIDDEN_EDGE_VERDICTS)

    def test_negative_controls_do_not_force_a_discovery(self) -> None:
        controls = {control.control_id: control for control in synthetic_report().negative_controls}
        self.assertEqual(controls["N0"].status, "PASS")
        self.assertEqual(controls["N1"].status, "NOT_TESTABLE")
        self.assertTrue(controls["N0"].checks["merged_observable_still_separates"])
        self.assertTrue(controls["N1"].checks["equivalent_predictions"])
        for control in controls.values():
            self.assertEqual(control.evaluated_by, "stage_k_model.negative_control_check")


class EdgeScorecardTests(unittest.TestCase):
    def test_public_skeleton_is_hardcoded_replay_not_discovery(self) -> None:
        scorecard = synthetic_report().edge_scorecard
        results = {record.edge_id: record for record in scorecard.edge_results}
        for edge_id in model.SKELETON_EDGE_IDS:
            self.assertEqual(results[edge_id].outcome, "REPLAY_OK")
            self.assertEqual(results[edge_id].adjudication, "REPLAY")
            self.assertFalse(results[edge_id].predicted)
        consistency = scorecard.known_edge_consistency
        self.assertEqual(consistency.status, "REPLAY_OK")
        self.assertFalse(consistency.counted_as_discovery)
        self.assertEqual(consistency.edge_ids, model.SKELETON_EDGE_IDS)

    def test_hidden_edge_is_a_directed_signed_true_positive(self) -> None:
        scorecard = synthetic_report().edge_scorecard
        results = {record.edge_id: record for record in scorecard.edge_results}
        hidden = results["E05"]
        self.assertEqual(hidden.outcome, "TP")
        self.assertTrue(hidden.predicted)
        self.assertEqual(hidden.declared_sign, "-")
        self.assertEqual(hidden.predicted_sign, "-")
        self.assertTrue(hidden.sign_match)
        self.assertTrue(hidden.direction_match)
        self.assertTrue(set(hidden.supporting_structures) & set(FEEDBACK_CLASS))

    def test_scorecard_counts_and_metrics(self) -> None:
        scorecard = synthetic_report().edge_scorecard
        self.assertEqual(scorecard.tp, 1)
        self.assertEqual(scorecard.fp, 0)
        self.assertEqual(scorecard.fn, 0)
        self.assertEqual(scorecard.tn, 3)
        self.assertEqual(scorecard.replay_consistent, len(model.SKELETON_EDGE_IDS))
        self.assertEqual(scorecard.unadjudicated, 1)
        self.assertAlmostEqual(scorecard.precision, 1.0, places=12)
        self.assertAlmostEqual(scorecard.recall, 1.0, places=12)
        self.assertAlmostEqual(scorecard.coverage, 1.0, places=12)
        self.assertAlmostEqual(scorecard.abstention_rate, 0.0, places=12)
        self.assertEqual(scorecard.direction_errors, 1)
        self.assertEqual(scorecard.sign_errors, 1)
        self.assertEqual(scorecard.hidden_edge_id, "E05")

    def test_unadjudicated_edge_is_separate(self) -> None:
        results = {record.edge_id: record for record in synthetic_report().edge_scorecard.edge_results}
        self.assertEqual(results["E08"].outcome, "UNADJUDICATED")
        self.assertEqual(results["E08"].adjudication, "UNADJUDICATED")
        self.assertFalse(results["E08"].predicted)

    def test_scorecard_digest_replays(self) -> None:
        scorecard = synthetic_report().edge_scorecard
        payload = scorecard.to_dict()
        recorded = payload.pop("scorecard_digest")
        self.assertEqual(recorded, scorecard.digest)
        self.assertEqual(stable_digest(payload), recorded)


class HoldoutTests(unittest.TestCase):
    def test_both_declared_holdouts_are_scored(self) -> None:
        run = synthetic_report().run_for("BK-RECOVERABLE")
        self.assertEqual(tuple(run.comparison.holdout_scores), model.STRUCTURE_IDS)
        for structure_id in model.STRUCTURE_IDS:
            for split_id in HOLDOUT_SPLITS:
                score = run.comparison.score_for(structure_id, split_id)
                self.assertEqual(score.split_id, split_id)
                self.assertGreater(score.n_rows, 0)
                self.assertGreater(score.n_samples, 0)
                self.assertGreaterEqual(score.coverage_90, 0.0)
                self.assertLessEqual(score.coverage_90, 1.0)

    def test_paired_advantage_passes_the_declared_threshold(self) -> None:
        run = synthetic_report().run_for("BK-RECOVERABLE")
        advantages = run.comparison.paired_advantages
        self.assertEqual({record.split_id for record in advantages}, set(HOLDOUT_SPLITS))
        for record in advantages:
            self.assertEqual(record.comparator_structure_id, "K-M0")
            self.assertEqual(record.threshold, recovery.HOLDOUT_LOG_SCORE_GAIN)
            self.assertGreaterEqual(record.lower_95_bound, recovery.HOLDOUT_LOG_SCORE_GAIN)
            self.assertTrue(record.passes)
        claim = synthetic_report().hidden_edge_claim
        for split_id in HOLDOUT_SPLITS:
            self.assertGreaterEqual(float(claim.holdout_lower_bounds[split_id]), recovery.HOLDOUT_LOG_SCORE_GAIN)

    def test_holdouts_are_sample_disjoint_from_training(self) -> None:
        dataset = recovery.build_benchmark_dataset("BK-RECOVERABLE")
        training = set(dataset.split(model.TRAIN_SPLIT).sample_ids)
        for split_id in HOLDOUT_SPLITS:
            holdout = set(dataset.split(split_id).sample_ids)
            self.assertFalse(training & holdout)
            self.assertGreater(len(holdout), 0)
        self.assertGreater(dataset.n_included[model.TRAIN_SPLIT], 0)

    def test_missing_rows_are_never_imputed(self) -> None:
        dataset = recovery.build_benchmark_dataset("BK-RECOVERABLE")
        split = dataset.split(model.TRAIN_SPLIT)
        self.assertGreater(int(split.missing.sum()), 0)
        self.assertTrue(bool(np.isnan(split.observed[split.missing]).all()))
        for row in dataset.rows:
            if row.status == "missing_unknown":
                self.assertIsNone(row.value_log2)


class DeterminismTests(unittest.TestCase):
    def test_two_runs_are_byte_identical(self) -> None:
        first, second = determinism_runs()
        self.assertEqual(first.digest, second.digest)
        self.assertEqual(
            json.dumps(first.to_dict(), sort_keys=True),
            json.dumps(second.to_dict(), sort_keys=True),
        )

    def test_report_digest_replays(self) -> None:
        report, _second = determinism_runs()
        payload = report.to_dict()
        recorded = payload.pop("report_digest")
        self.assertEqual(recorded, report.digest)
        self.assertEqual(stable_digest(payload), recorded)

    def test_candidate_results_and_evidence_digests_are_stable(self) -> None:
        first, second = determinism_runs()
        self.assertEqual(first.candidate_results_digest, second.candidate_results_digest)
        self.assertEqual(first.evidence_summary_digest, second.evidence_summary_digest)
        self.assertEqual(first.evaluation_lock_digest, second.evaluation_lock_digest)


class GateClosedTests(unittest.TestCase):
    def test_no_go_report_refuses_before_any_numeric_call(self) -> None:
        entry = no_go_entry()
        self.assertFalse(entry.allowed)
        recovery.reset_call_counters()
        with self.assertRaises(ContractError):
            recovery.run_synthetic_recovery(entry, config=BATTERY_CONFIG)
        counts = recovery.call_counts()
        for name in ("compile", "simulate", "likelihood", "fit", "profile"):
            self.assertEqual(counts[name], 0, f"the closed entry reached a {name} call")

    def test_wrong_entry_type_refuses(self) -> None:
        recovery.reset_call_counters()
        with self.assertRaises(ContractError):
            recovery.run_synthetic_recovery(object(), config=BATTERY_CONFIG)  # type: ignore[arg-type]
        self.assertTrue(all(value == 0 for value in recovery.call_counts().values()))

    def test_missing_main_benchmark_refuses(self) -> None:
        entry = recovery.synthetic_numeric_entry()
        with self.assertRaises(ContractError):
            recovery.run_synthetic_recovery(entry, config=DETERMINISM_CONFIG, benchmarks=("BK-NO-FEEDBACK",))

    def test_unknown_benchmark_refuses(self) -> None:
        entry = recovery.synthetic_numeric_entry()
        with self.assertRaises(ContractError):
            recovery.run_synthetic_recovery(entry, config=DETERMINISM_CONFIG, benchmarks=("BK-UNKNOWN",))

    def test_default_entry_opens_with_the_committed_fixture(self) -> None:
        admission = recovery.load_synthetic_admission()
        self.assertEqual(admission.decision, "GO")
        self.assertTrue(admission.numeric_entry_allowed)
        self.assertEqual(admission.claim_scope, "RELATIVE_ONLY")


class ExploratoryRouteTests(unittest.TestCase):
    def test_acknowledgement_is_required_before_any_numeric_call(self) -> None:
        products = recovery.synthetic_rehearsal_products()
        recovery.reset_call_counters()
        for acknowledgement in ("", "nope", recovery.EXPLORATORY_ACKNOWLEDGEMENT + "x"):
            with self.assertRaises(ContractError):
                recovery.run_exploratory_recovery(products, ack_exploratory=acknowledgement)
        self.assertTrue(all(value == 0 for value in recovery.call_counts().values()))

    def test_rehearsal_scope_and_no_claims(self) -> None:
        report = exploratory_report()
        self.assertEqual(report.claim_scope, "EXPLORATORY_RELATIVE_ONLY")
        self.assertTrue(report.exploratory_only)
        self.assertTrue(report.pre_gate_exploratory)
        self.assertTrue(report.ack_verified)
        self.assertFalse(report.go_claim)
        self.assertFalse(report.admission_evaluated)
        self.assertFalse(report.absolute_claims)
        self.assertFalse(report.concentration_estimable)
        self.assertFalse(report.causal_claims)
        self.assertFalse(report.hidden_truth_used)
        self.assertFalse(report.network_used)
        self.assertFalse(report.writes_data)
        self.assertFalse(report.retains_intensities)

    def test_rehearsal_uses_the_synthetic_k1_bundle(self) -> None:
        report = exploratory_report()
        self.assertFalse(report.real_data)
        self.assertTrue(report.synthetic_rehearsal)
        self.assertTrue(report.readiness.fit_ready)
        self.assertIsNotNone(report.comparison)
        self.assertEqual(len(report.comparison.fits), len(model.STRUCTURE_IDS))

    def test_rehearsal_report_carries_no_intensities_or_paths(self) -> None:
        payload = json.dumps(exploratory_report().to_dict(), sort_keys=True)
        self.assertNotIn("k1.t", payload)
        self.assertNotIn("relative_log2", payload)
        for marker in model.REAL_DATA_MARKERS:
            self.assertNotIn(marker, payload)
        for marker in model.LOCAL_PATH_MARKERS:
            self.assertNotIn(marker, payload)
        self.assertNotIn("http", payload.lower())

    def test_exploratory_report_rejects_a_go_claim(self) -> None:
        report = exploratory_report()
        with self.assertRaises(ContractError):
            report.updated(go_claim=True)
        with self.assertRaises(ContractError):
            report.updated(absolute_claims=True)
        with self.assertRaises(ContractError):
            report.updated(claim_scope="ABSOLUTE")

    def test_load_exploratory_products_verifies_the_bundle(self) -> None:
        products = recovery.synthetic_rehearsal_products()
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "k1"
            base.mkdir()
            for name, raw in products.files.items():
                (base / name).write_bytes(raw)
            loaded = recovery.load_exploratory_products(str(base), expected_dataset_sha256=products.dataset_sha256)
            self.assertEqual(loaded.dataset_sha256, products.dataset_sha256)
            with self.assertRaises(ContractError):
                recovery.load_exploratory_products(str(base), expected_dataset_sha256="0" * 64)
            tampered = base / "normalized_panel.tsv"
            tampered.write_bytes(tampered.read_bytes() + b"\n")
            with self.assertRaises(ContractError):
                recovery.load_exploratory_products(str(base))

    def test_exploratory_bundle_dataset_is_relative_and_missing_preserving(self) -> None:
        dataset = recovery.build_exploratory_dataset(recovery.synthetic_rehearsal_products())
        self.assertFalse(dataset.real_data)
        self.assertTrue(dataset.synthetic_only)
        self.assertEqual(tuple(dataset.times), model.TREATED_TIMES_MIN)
        rows = sum(dataset.n_rows[split_id] for split_id in recovery.SPLIT_IDS)
        included = sum(dataset.n_included[split_id] for split_id in recovery.SPLIT_IDS)
        self.assertLessEqual(included, rows)
        self.assertGreater(included, 0)
        for row in dataset.rows:
            if row.status == "missing_unknown":
                self.assertIsNone(row.value_log2)


class NoNetworkTests(unittest.TestCase):
    def test_module_imports_no_network_package(self) -> None:
        forbidden = {"socket", "urllib", "http", "requests", "ftplib", "aiohttp", "boto3"}
        for path in (MODULE_PATH, VERIFIER_PATH):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            imported: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported.update(alias.name.split(".")[0] for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported.add(node.module.split(".")[0])
            self.assertEqual(imported & forbidden, set(), f"{path.name} imports a network package")

    def test_recovery_does_not_open_a_socket(self) -> None:
        source = MODULE_PATH.read_text(encoding="utf-8")
        for token in ("socket", "urlopen", "requests.", "urllib."):
            self.assertNotIn(token, source)


def verifier_module():
    """Import the verifier script as a module (cached)."""

    cached = _BATTERY.get("verifier")
    if cached is None:
        import importlib.util

        spec = importlib.util.spec_from_file_location("verify_stage_k_recovery", VERIFIER_PATH)
        if spec is None or spec.loader is None:  # pragma: no cover - file is committed
            raise AssertionError("the verifier script could not be imported")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _BATTERY["verifier"] = module
        cached = module
    return cached  # type: ignore[return-value]


class VerifierContractTests(unittest.TestCase):
    def test_verifier_requires_exactly_one_mode(self) -> None:
        module = verifier_module()
        with self.assertRaises(SystemExit):
            module.main([])
        with self.assertRaises(SystemExit):
            module.main(["--synthetic-smoke", "--exploratory-smoke"])
        self.assertEqual(module.EXIT_OK, 0)
        self.assertEqual(module.EXIT_SCHEMA, 2)
        self.assertEqual(module.EXIT_EXPECTATION, 3)

    def test_verifier_exploratory_mode_requires_the_acknowledgement(self) -> None:
        module = verifier_module()
        with contextlib.redirect_stdout(io.StringIO()):
            code = module.main(
                [
                    "--exploratory-smoke",
                    "--products-dir", str(Path(tempfile.gettempdir()) / "unused-k1-products"),
                    "--ack-exploratory", "wrong-token",
                ]
            )
        self.assertEqual(code, module.EXIT_EXPECTATION)

    def test_verifier_exploratory_mode_refuses_a_repository_output(self) -> None:
        module = verifier_module()
        with contextlib.redirect_stdout(io.StringIO()):
            code = module.main(
                [
                    "--exploratory-smoke",
                    "--products-dir", str(ROOT / "tests" / "fixtures" / "stage_k_data"),
                    "--ack-exploratory", recovery.EXPLORATORY_ACKNOWLEDGEMENT,
                    "--output", str(ROOT / "experimental-k4-report.json"),
                ]
            )
        self.assertEqual(code, module.EXIT_EXPECTATION)
        self.assertFalse((ROOT / "experimental-k4-report.json").exists())


if __name__ == "__main__":
    unittest.main()
