"""Acceptance tests for the retrospective observation-scale benchmark.

These tests qualify the fixed-candidate training/scoring machinery on synthetic
series only.  They make no biological, real-data, identifiability, rate or
intervention claim.  The properties exercised here are the ones the benchmark
must guarantee before it can be run on any observation table:

* the predeclared candidate set is fixed and analytic;
* candidate admission is training-only and keeps every feasible alternative;
* ``UNIQUE``, ``AMBIGUOUS`` and explicit ``NO_CANDIDATE`` are distinguished;
* the nuisance amplitude is a first-training-time gauge, so global response
  scaling cannot change feasibility or errors;
* holdout data is scored separately and can never alter a training decision;
* the persistence baseline comes from the last training observation;
* reports are frozen and JSON-friendly.
"""

import inspect
import json
import math
import statistics
import unittest
from dataclasses import FrozenInstanceError

import cytoweave as cw
from cytoweave.retrospective import (
    DEFAULT_CANDIDATE_SHAPES,
    DEFAULT_CONFIG,
    DEFAULT_TRAINING_ABS_LOG_TOLERANCE,
    DISABLED_CLAIMS,
    HoldoutReport,
    ObservationSeries,
    RetrospectiveConfig,
    TrainingOutcome,
    TrainingReport,
    TrajectoryShape,
    score_holdout,
    train_candidates,
)


LOG2 = math.log(2.0)
V_SLOW = LOG2 / 18.0
V_FAST = math.log(4.0) / 18.0


def series(analyte_id, times, values):
    return ObservationSeries(analyte_id=analyte_id, times_h=tuple(times), values=tuple(values))


def slow_growth(analyte_id, times, anchor_time, anchor_value=1.0, slope=V_SLOW):
    return series(
        analyte_id,
        times,
        tuple(anchor_value * math.exp(slope * (time - anchor_time)) for time in times),
    )


def contract_code(case, callable_, *args, **kwargs):
    with case.assertRaises(cw.ContractError) as raised:
        callable_(*args, **kwargs)
    errors = raised.exception.report.errors
    case.assertTrue(errors)
    return errors[0].code


def assert_json_tree(case, value, path="$"):
    if value is None or isinstance(value, bool):
        return
    if isinstance(value, str):
        return
    if isinstance(value, int):
        return
    if isinstance(value, float):
        case.assertTrue(math.isfinite(value), f"{path} is not finite")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            case.assertIsInstance(key, str, f"{path} key is not a string")
            assert_json_tree(case, item, f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            assert_json_tree(case, item, f"{path}[{index}]")
        return
    case.fail(f"{path} has non-JSON value {type(value).__name__}")


class FixedCandidateSetTests(unittest.TestCase):
    """The candidate family is fixed, analytic and independent of any data."""

    def test_default_candidate_set_is_exactly_predeclared(self):
        expected = (
            ("constant", 0.0),
            ("up_slow", math.log(2.0) / 18.0),
            ("down_slow", -math.log(2.0) / 18.0),
            ("up_fast", math.log(4.0) / 18.0),
            ("down_fast", -math.log(4.0) / 18.0),
        )
        actual = tuple(
            (shape.name, shape.log_slope_per_h) for shape in DEFAULT_CANDIDATE_SHAPES
        )
        self.assertEqual(actual, expected)

    def test_default_config_uses_log_two_threshold_and_fixed_shapes(self):
        self.assertEqual(DEFAULT_CONFIG.training_abs_log_tolerance, math.log(2.0))
        self.assertEqual(DEFAULT_CONFIG.candidate_shapes, DEFAULT_CANDIDATE_SHAPES)
        self.assertEqual(DEFAULT_TRAINING_ABS_LOG_TOLERANCE, math.log(2.0))

    def test_analytic_predictions_match_declared_response_periods(self):
        shapes = {shape.name: shape for shape in DEFAULT_CANDIDATE_SHAPES}
        self.assertAlmostEqual(shapes["constant"].predict(2.0, 6.0, 24.0), 2.0, places=12)
        self.assertAlmostEqual(shapes["up_slow"].predict(2.0, 6.0, 24.0), 4.0, places=12)
        self.assertAlmostEqual(shapes["down_slow"].predict(2.0, 6.0, 24.0), 1.0, places=12)
        self.assertAlmostEqual(shapes["up_fast"].predict(2.0, 6.0, 24.0), 8.0, places=12)
        self.assertAlmostEqual(shapes["down_fast"].predict(2.0, 6.0, 24.0), 0.5, places=12)
        # The gauge anchor is exact: prediction at the first training time is the amplitude.
        for shape in DEFAULT_CANDIDATE_SHAPES:
            self.assertEqual(shape.predict(3.5, 6.0, 6.0), 3.5)

    def test_shape_payload_documents_fixed_period(self):
        payload = DEFAULT_CANDIDATE_SHAPES[1].to_dict()
        self.assertEqual(payload["name"], "up_slow")
        self.assertEqual(payload["response_period_h"], 18.0)
        self.assertAlmostEqual(payload["log_slope_per_h"], V_SLOW, places=15)

    def test_shape_is_frozen(self):
        with self.assertRaises(FrozenInstanceError):
            DEFAULT_CANDIDATE_SHAPES[0].name = "other"


class TrainingTests(unittest.TestCase):
    """Training-only admission with retained alternatives and explicit outcomes."""

    def test_synthetic_unique_recovery(self):
        training = slow_growth("A", (6.0, 30.0), anchor_time=6.0)
        report = train_candidates([training])
        analyte = report.analyte("A")
        self.assertIs(analyte.outcome, TrainingOutcome.UNIQUE)
        self.assertEqual(analyte.feasible_shapes, ("up_slow",))
        self.assertEqual(
            tuple(candidate.shape_name for candidate in analyte.candidates),
            tuple(shape.name for shape in DEFAULT_CANDIDATE_SHAPES),
        )
        slow = next(c for c in analyte.candidates if c.shape_name == "up_slow")
        self.assertTrue(slow.feasible)
        self.assertLess(slow.max_abs_log_error, 1e-12)
        self.assertEqual(analyte.anchor_time_h, 6.0)
        self.assertEqual(analyte.anchor_value, 1.0)
        self.assertEqual(analyte.last_training_time_h, 30.0)
        # Every rejected alternative is still reported with its training error.
        rejected = [c for c in analyte.candidates if not c.feasible]
        self.assertEqual(len(rejected), 4)
        for candidate in rejected:
            self.assertGreater(candidate.max_abs_log_error, DEFAULT_CONFIG.training_abs_log_tolerance)

    def test_amplitude_is_anchored_at_first_training_time_per_analyte(self):
        first = slow_growth("early", (2.0, 26.0), anchor_time=2.0, anchor_value=0.75)
        second = series("late", (10.0, 34.0), (4.5, 4.5 * math.exp(V_SLOW * 24.0)))
        report = train_candidates([second, first])
        early = report.analyte("early")
        late = report.analyte("late")
        self.assertEqual((early.anchor_time_h, early.anchor_value), (2.0, 0.75))
        self.assertEqual((late.anchor_time_h, late.anchor_value), (10.0, 4.5))
        for analyte in (early, late):
            for candidate in analyte.candidates:
                self.assertEqual(candidate.amplitude, analyte.anchor_value)
                self.assertEqual(candidate.predicted_values[0], analyte.anchor_value)
                self.assertEqual(candidate.abs_log_errors[0], 0.0)

    def test_flat_training_retains_every_feasible_alternative(self):
        report = train_candidates([series("F", (6.0, 24.0), (3.0, 3.0))])
        analyte = report.analyte("F")
        self.assertIs(analyte.outcome, TrainingOutcome.AMBIGUOUS)
        self.assertEqual(analyte.feasible_shapes, ("constant", "up_slow", "down_slow"))
        self.assertEqual(len(analyte.candidates), 5)
        up_slow = next(c for c in analyte.candidates if c.shape_name == "up_slow")
        down_slow = next(c for c in analyte.candidates if c.shape_name == "down_slow")
        up_fast = next(c for c in analyte.candidates if c.shape_name == "up_fast")
        self.assertTrue(up_slow.feasible)
        self.assertTrue(down_slow.feasible)
        self.assertAlmostEqual(up_slow.max_abs_log_error, LOG2, places=12)
        self.assertAlmostEqual(down_slow.max_abs_log_error, LOG2, places=12)
        self.assertFalse(up_fast.feasible)
        self.assertAlmostEqual(up_fast.max_abs_log_error, math.log(4.0), places=12)

    def test_no_candidate_is_explicit_and_keeps_training_errors(self):
        report = train_candidates([series("J", (6.0, 24.0), (1.0, 30.0))])
        analyte = report.analyte("J")
        self.assertIs(analyte.outcome, TrainingOutcome.NO_CANDIDATE)
        self.assertEqual(analyte.feasible_shapes, ())
        self.assertEqual(len(analyte.candidates), 5)
        self.assertTrue(all(not candidate.feasible for candidate in analyte.candidates))
        smallest = min(candidate.max_abs_log_error for candidate in analyte.candidates)
        self.assertGreater(smallest, DEFAULT_CONFIG.training_abs_log_tolerance)
        self.assertAlmostEqual(smallest, math.log(30.0 / 4.0), places=12)

    def test_threshold_boundary_is_inclusive_but_above_boundary_is_rejected(self):
        report = train_candidates([series("B", (0.0, 18.0), (1.0, 2.0))])
        analyte = report.analyte("B")
        constant = next(c for c in analyte.candidates if c.shape_name == "constant")
        self.assertAlmostEqual(constant.max_abs_log_error, LOG2, places=12)
        self.assertTrue(constant.feasible)
        self.assertIn("constant", analyte.feasible_shapes)

        just_above = 2.0 * math.exp(1e-6)
        report = train_candidates([series("B", (0.0, 18.0), (1.0, just_above))])
        analyte = report.analyte("B")
        constant = next(c for c in analyte.candidates if c.shape_name == "constant")
        self.assertGreater(constant.max_abs_log_error, LOG2)
        self.assertFalse(constant.feasible)

    def test_reports_are_deterministic_and_input_order_independent(self):
        first = slow_growth("A", (6.0, 30.0), anchor_time=6.0)
        second = series("B", (6.0, 24.0), (3.0, 3.0))
        forward = train_candidates([first, second])
        backward = train_candidates([second, first])
        self.assertEqual(forward.digest, backward.digest)
        self.assertEqual(forward.to_dict(), backward.to_dict())
        self.assertEqual(forward.digest, train_candidates([first, second]).digest)

    def test_training_has_no_holdout_input(self):
        parameters = inspect.signature(train_candidates).parameters
        self.assertIn("training", parameters)
        self.assertNotIn("holdout", parameters)
        score_parameters = inspect.signature(score_holdout).parameters
        self.assertIn("training", score_parameters)
        self.assertIn("holdout", score_parameters)


class ScoringTests(unittest.TestCase):
    """Holdout scoring reports observations, retained predictions and baseline errors."""

    def test_unique_candidate_scores_against_holdout_and_baseline(self):
        training = slow_growth("A", (6.0, 30.0), anchor_time=6.0)
        report = train_candidates([training])
        holdout = slow_growth("A", (38.0,), anchor_time=6.0)
        scored = score_holdout(report, [holdout])
        analyte = scored.analyte("A")
        self.assertEqual(scored.training_digest, report.digest)
        self.assertIs(analyte.training_outcome, TrainingOutcome.UNIQUE)
        point = analyte.points[0]
        expected_prediction = math.exp(V_SLOW * 32.0)
        self.assertAlmostEqual(point.median_prediction, expected_prediction, places=12)
        self.assertLess(point.median_prediction_abs_log_error, 1e-12)
        self.assertEqual(point.observed_value, expected_prediction)
        self.assertAlmostEqual(point.baseline_prediction, math.exp(V_SLOW * 24.0), places=12)
        self.assertAlmostEqual(point.baseline_abs_log_error, 8.0 * V_SLOW, places=12)
        self.assertEqual(len(point.predictions), 1)
        self.assertEqual(point.predictions[0].shape_name, "up_slow")
        self.assertEqual(analyte.feasible_shapes, ("up_slow",))
        self.assertAlmostEqual(
            analyte.candidate_abs_log_error_medians["up_slow"], 0.0, places=12
        )
        self.assertAlmostEqual(analyte.observed_median, expected_prediction, places=12)
        self.assertLess(analyte.median_prediction_abs_log_error, 1e-12)
        self.assertAlmostEqual(analyte.baseline_abs_log_error, 8.0 * V_SLOW, places=12)

    def test_ambiguous_holdout_reports_median_prediction_across_alternatives(self):
        report = train_candidates([series("F", (6.0, 24.0), (3.0, 3.0))])
        holdout = series("F", (38.0,), (3.0,))
        analyte = score_holdout(report, [holdout]).analyte("F")
        point = analyte.points[0]
        self.assertIs(analyte.training_outcome, TrainingOutcome.AMBIGUOUS)
        self.assertEqual(len(point.predictions), 3)
        self.assertEqual(
            tuple(prediction.shape_name for prediction in point.predictions),
            ("constant", "up_slow", "down_slow"),
        )
        # Constant is the middle of {down_slow, constant, up_slow} at this horizon.
        self.assertAlmostEqual(point.median_prediction, 3.0, places=12)
        self.assertEqual(point.median_prediction_abs_log_error, 0.0)
        self.assertEqual(point.baseline_prediction, 3.0)
        self.assertEqual(point.baseline_abs_log_error, 0.0)
        self.assertEqual(analyte.observed_median, 3.0)
        self.assertEqual(set(analyte.candidate_abs_log_error_medians), set(analyte.feasible_shapes))
        self.assertAlmostEqual(
            analyte.candidate_abs_log_error_medians["constant"], 0.0, places=12
        )
        self.assertAlmostEqual(
            analyte.candidate_abs_log_error_medians["up_slow"],
            32.0 * V_SLOW,
            places=12,
        )
        self.assertAlmostEqual(
            analyte.candidate_abs_log_error_medians["down_slow"],
            32.0 * V_SLOW,
            places=12,
        )

    def test_no_candidate_holdout_keeps_baseline_only(self):
        report = train_candidates([series("J", (6.0, 24.0), (1.0, 30.0))])
        holdout = series("J", (38.0,), (1.0,))
        analyte = score_holdout(report, [holdout]).analyte("J")
        point = analyte.points[0]
        self.assertIs(analyte.training_outcome, TrainingOutcome.NO_CANDIDATE)
        self.assertEqual(point.predictions, ())
        self.assertIsNone(point.median_prediction)
        self.assertIsNone(point.median_prediction_abs_log_error)
        self.assertEqual(point.baseline_prediction, 30.0)
        self.assertAlmostEqual(point.baseline_abs_log_error, math.log(30.0), places=12)
        self.assertIsNone(analyte.median_prediction_abs_log_error)
        self.assertEqual(dict(analyte.candidate_abs_log_error_medians), {})
        self.assertEqual(analyte.observed_median, 1.0)
        self.assertAlmostEqual(analyte.baseline_abs_log_error, math.log(30.0), places=12)

    def test_aggregates_are_medians_over_holdout_points(self):
        training = slow_growth("A", (6.0, 30.0), anchor_time=6.0)
        report = train_candidates([training])
        times = (32.0, 40.0)
        observed = (4.0, 8.0)
        holdout = series("A", times, observed)
        analyte = score_holdout(report, [holdout]).analyte("A")
        baseline = math.exp(V_SLOW * 24.0)
        expected_prediction_errors = [
            abs(math.log(math.exp(V_SLOW * (time - 6.0)) / value))
            for time, value in zip(times, observed)
        ]
        expected_baseline_errors = [abs(math.log(baseline / value)) for value in observed]
        self.assertAlmostEqual(analyte.observed_median, statistics.median(observed), places=12)
        self.assertAlmostEqual(
            analyte.median_prediction_abs_log_error,
            statistics.median(expected_prediction_errors),
            places=12,
        )
        self.assertAlmostEqual(
            analyte.baseline_abs_log_error,
            statistics.median(expected_baseline_errors),
            places=12,
        )
        self.assertAlmostEqual(
            analyte.candidate_abs_log_error_medians["up_slow"],
            statistics.median(expected_prediction_errors),
            places=12,
        )

    def test_baseline_persists_from_last_training_value_not_first(self):
        training = series("A", (0.0, 12.0, 24.0), (1.0, 1.5, 2.0))
        report = train_candidates([training])
        holdout = series("A", (30.0, 38.0), (2.2, 2.5))
        analyte = score_holdout(report, [holdout]).analyte("A")
        self.assertEqual(analyte.points[0].baseline_prediction, 2.0)
        self.assertEqual(analyte.points[1].baseline_prediction, 2.0)
        self.assertAlmostEqual(
            analyte.points[0].baseline_abs_log_error, abs(math.log(2.0 / 2.2)), places=12
        )
        self.assertAlmostEqual(
            analyte.points[1].baseline_abs_log_error, abs(math.log(2.0 / 2.5)), places=12
        )
        self.assertAlmostEqual(analyte.observed_median, 2.35, places=12)


class ResponseScaleGaugeTests(unittest.TestCase):
    """The amplitude gauge makes feasibility and errors response-scale invariant."""

    def test_global_scaling_does_not_change_feasibility_or_errors(self):
        times = (6.0, 24.0)
        base_training = series("G", times, (3.0, 3.0))
        base_holdout = series("G", (38.0,), (2.5,))
        base_report = train_candidates([base_training])
        base_scores = score_holdout(base_report, [base_holdout])

        scale = 7.25
        scaled_report = train_candidates(
            [series("G", times, tuple(value * scale for value in base_training.values))]
        )
        scaled_scores = score_holdout(
            scaled_report,
            [series("G", (38.0,), tuple(value * scale for value in base_holdout.values))],
        )

        base_analyte = base_report.analyte("G")
        scaled_analyte = scaled_report.analyte("G")
        self.assertIs(base_analyte.outcome, scaled_analyte.outcome)
        self.assertEqual(base_analyte.feasible_shapes, scaled_analyte.feasible_shapes)
        for base, scaled in zip(base_analyte.candidates, scaled_analyte.candidates):
            self.assertAlmostEqual(scaled.amplitude, base.amplitude * scale, places=12)
            self.assertAlmostEqual(scaled.max_abs_log_error, base.max_abs_log_error, places=12)
            for left, right in zip(base.abs_log_errors, scaled.abs_log_errors):
                self.assertAlmostEqual(left, right, places=12)

        base_point = base_scores.analyte("G").points[0]
        scaled_point = scaled_scores.analyte("G").points[0]
        self.assertAlmostEqual(scaled_point.observed_value, base_point.observed_value * scale, places=12)
        self.assertAlmostEqual(
            scaled_point.median_prediction, base_point.median_prediction * scale, places=12
        )
        self.assertAlmostEqual(
            scaled_point.median_prediction_abs_log_error,
            base_point.median_prediction_abs_log_error,
            places=12,
        )
        self.assertAlmostEqual(
            scaled_point.baseline_prediction, base_point.baseline_prediction * scale, places=12
        )
        self.assertAlmostEqual(
            scaled_point.baseline_abs_log_error, base_point.baseline_abs_log_error, places=12
        )
        for base_prediction, scaled_prediction in zip(
            base_point.predictions, scaled_point.predictions
        ):
            self.assertAlmostEqual(
                scaled_prediction.predicted_value,
                base_prediction.predicted_value * scale,
                places=12,
            )
            self.assertAlmostEqual(
                scaled_prediction.abs_log_error, base_prediction.abs_log_error, places=12
            )


class HoldoutNonLeakTests(unittest.TestCase):
    """Holdout values can never change training or rescue a rejected candidate."""

    def test_contradictory_holdouts_leave_training_digest_and_decisions_unchanged(self):
        report = train_candidates([series("F", (6.0, 24.0), (3.0, 3.0))])
        digest_before = report.digest
        outcome_before = report.analyte("F").outcome
        feasible_before = report.analyte("F").feasible_shapes

        perfect = score_holdout(report, [series("F", (38.0,), (3.0,))])
        contradictory = score_holdout(report, [series("F", (38.0,), (0.001,))])

        self.assertEqual(report.digest, digest_before)
        self.assertIs(report.analyte("F").outcome, outcome_before)
        self.assertEqual(report.analyte("F").feasible_shapes, feasible_before)
        self.assertEqual(perfect.training_digest, digest_before)
        self.assertEqual(contradictory.training_digest, digest_before)
        # The trained alternatives are fixed, so the median prediction is unchanged.
        self.assertEqual(
            perfect.analyte("F").points[0].median_prediction,
            contradictory.analyte("F").points[0].median_prediction,
        )
        self.assertNotEqual(
            perfect.analyte("F").points[0].median_prediction_abs_log_error,
            contradictory.analyte("F").points[0].median_prediction_abs_log_error,
        )

    def test_perfect_holdout_cannot_rescue_a_rejected_candidate(self):
        report = train_candidates([series("J", (6.0, 24.0), (1.0, 30.0))])
        ideal_fast_holdout = series("J", (38.0,), (math.exp(V_FAST * 32.0),))
        scored = score_holdout(report, [ideal_fast_holdout]).analyte("J")
        self.assertIs(scored.training_outcome, TrainingOutcome.NO_CANDIDATE)
        self.assertEqual(scored.feasible_shapes, ())
        self.assertIsNone(scored.points[0].median_prediction)
        self.assertEqual(scored.points[0].predictions, ())
        # The baseline is still reported so a no-candidate result is not silent.
        self.assertEqual(scored.points[0].baseline_prediction, 30.0)
        self.assertGreater(scored.points[0].baseline_abs_log_error, 0.0)

    def test_scoring_is_pure_for_repeated_calls(self):
        report = train_candidates([series("F", (6.0, 24.0), (3.0, 3.0))])
        holdout = [series("F", (38.0,), (3.0,))]
        first = score_holdout(report, holdout)
        second = score_holdout(report, holdout)
        self.assertEqual(first.to_dict(), second.to_dict())
        self.assertEqual(first.digest, second.digest)
        self.assertEqual(report.digest, first.training_digest)


class ImmutableJsonTests(unittest.TestCase):
    """Reports are frozen and their payloads are deterministic JSON data."""

    def _reports(self):
        training = train_candidates([
            slow_growth("A", (6.0, 30.0), anchor_time=6.0),
            series("F", (6.0, 24.0), (3.0, 3.0)),
        ])
        scored = score_holdout(
            training,
            [slow_growth("A", (38.0,), anchor_time=6.0), series("F", (38.0,), (3.0,))],
        )
        return training, scored

    def test_inputs_and_reports_are_frozen(self):
        with self.assertRaises(FrozenInstanceError):
            series("A", (0.0,), (1.0,)).values = (2.0,)
        training, scored = self._reports()
        with self.assertRaises(FrozenInstanceError):
            training.analytes = ()
        with self.assertRaises(FrozenInstanceError):
            scored.training_digest = "0" * 64
        self.assertIsInstance(training, TrainingReport)
        self.assertIsInstance(scored, HoldoutReport)

    def test_payloads_are_json_friendly(self):
        training, scored = self._reports()
        for payload in (training.to_dict(), scored.to_dict()):
            assert_json_tree(self, payload)
            json.dumps(payload, allow_nan=False, sort_keys=True)
        parsed_training = json.loads(training.to_json())
        self.assertEqual(parsed_training["training_digest"], training.digest)
        self.assertEqual(parsed_training["schema"], training.schema)
        parsed_scored = json.loads(scored.to_json())
        self.assertEqual(parsed_scored["holdout_digest"], scored.digest)
        self.assertEqual(parsed_scored["training_digest"], training.digest)

    def test_to_dict_returns_fresh_plain_payload(self):
        training, _ = self._reports()
        payload = training.to_dict()
        payload["schema"] = "tampered"
        payload["analytes"].clear()
        self.assertEqual(training.to_dict()["schema"], training.schema)
        self.assertEqual(len(training.to_dict()["analytes"]), 2)
        self.assertNotIn("training_digest", training.to_dict())
        self.assertIn("training_digest", training.to_json())

    def test_digest_is_stable_and_payload_is_deterministic(self):
        training, scored = self._reports()
        self.assertEqual(training.digest, training.digest)
        self.assertEqual(training.digest, self._reports()[0].digest)
        self.assertEqual(scored.digest, self._reports()[1].digest)
        self.assertEqual(len(training.digest), 64)
        self.assertEqual(len(scored.digest), 64)

    def test_disabled_claims_are_attached(self):
        training, scored = self._reports()
        self.assertEqual(tuple(training.to_dict()["disabled_claims"]), DISABLED_CLAIMS)
        self.assertEqual(tuple(scored.to_dict()["disabled_claims"]), DISABLED_CLAIMS)
        self.assertIn("biological_rate_estimate", DISABLED_CLAIMS)
        self.assertIn("intervention_optimization", DISABLED_CLAIMS)


class ValidationTests(unittest.TestCase):
    """Malformed input is rejected with the named contract code, never repaired."""

    def test_observation_values_must_be_strictly_positive(self):
        self.assertEqual(
            contract_code(self, ObservationSeries, "A", (0.0, 1.0), (1.0, 0.0)),
            "E-OBS-001",
        )
        self.assertEqual(
            contract_code(self, ObservationSeries, "A", (0.0,), (-1.0,)),
            "E-OBS-001",
        )

    def test_observation_times_must_be_strictly_increasing(self):
        self.assertEqual(
            contract_code(self, ObservationSeries, "A", (1.0, 1.0), (1.0, 2.0)),
            "E-TIME-001",
        )
        self.assertEqual(
            contract_code(self, ObservationSeries, "A", (2.0, 1.0), (1.0, 2.0)),
            "E-TIME-001",
        )

    def test_one_value_per_time(self):
        self.assertEqual(
            contract_code(self, ObservationSeries, "A", (0.0, 1.0), (1.0,)),
            "E-SCHEMA-001",
        )

    def test_training_needs_at_least_one_series(self):
        self.assertEqual(contract_code(self, train_candidates, []), "E-OBS-001")

    def test_duplicate_training_analyte_ids_are_rejected(self):
        self.assertEqual(
            contract_code(
                self,
                train_candidates,
                [series("A", (0.0,), (1.0,)), series("A", (1.0,), (2.0,))],
            ),
            "E-REF-001",
        )

    def test_config_rejects_empty_or_duplicate_shape_sets(self):
        self.assertEqual(
            contract_code(self, RetrospectiveConfig, candidate_shapes=()),
            "E-SCHEMA-001",
        )
        self.assertEqual(
            contract_code(
                self,
                RetrospectiveConfig,
                candidate_shapes=(TrajectoryShape("flat", 0.0), TrajectoryShape("flat", 0.0)),
            ),
            "E-REF-001",
        )

    def test_holdout_analyte_must_have_been_trained(self):
        report = train_candidates([series("A", (0.0, 1.0), (1.0, 2.0))])
        self.assertEqual(
            contract_code(self, score_holdout, report, [series("B", (2.0,), (1.0,))]),
            "E-REF-001",
        )

    def test_holdout_times_must_be_strictly_after_last_training_time(self):
        report = train_candidates([series("A", (0.0, 4.0), (1.0, 2.0))])
        self.assertEqual(
            contract_code(self, score_holdout, report, [series("A", (4.0,), (2.0,))]),
            "E-TIME-002",
        )
        self.assertEqual(
            contract_code(self, score_holdout, report, [series("A", (2.0,), (2.0,))]),
            "E-TIME-002",
        )

    def test_score_requires_a_completed_training_report(self):
        self.assertEqual(
            contract_code(self, score_holdout, "not-a-report", [series("A", (2.0,), (1.0,))]),
            "E-SCHEMA-001",
        )


if __name__ == "__main__":
    unittest.main()
