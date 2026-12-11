"""Stage M-3 cell-state model, prediction and evaluation tests.

The tests pin the properties Stage M-3 must guarantee from
``docs/design/stage-m-cell-state-multiomics.md`` §4/§5/§6:

* every design §4 view (``rna``, ``mutation``, ``cn``, ``combined``,
  ``tissue_baseline``) trains a deterministic latent cell-state representation
  whose feature selection, standardisation and missing-value handling are
  computed from the fold's training cell lines **only** — changing held-out
  feature values changes neither the fitted means/scales nor the PCA basis;
* the per-drug heads predict drug response with a training-fold-only binary
  sensitivity threshold, and a drug with too few training labels falls back to
  its training-fold mean instead of fitting an unstable slope;
* no feature selection, standardisation, imputation, baseline or binary
  threshold consumes a held-out value (no leakage), and evaluation rejects a
  model/dataset/split binding that drifted or a grouped split that leaks;
* held-out evaluation reports RMSE/MAE, Pearson/Spearman, calibration
  slope/intercept, prediction-interval coverage, grouped cell-line bootstrap
  intervals, AUROC/AUPRC/Brier and per-drug + pan-drug summaries;
* the four declared baselines (global mean, tissue mean, tissue-only, random)
  plus the auxiliary per-drug mean are fitted on the training fold and compared
  on the same held-out rows;
* partial-data ablation trains/predicts each view on the same fold, reports the
  gain over the global-mean baseline and the loss against ``combined``, and
  records an explicit ``REFUSED`` entry when the fold has too few cells or no
  observed feature;
* ``predict_ready`` is true only for the declared cell-line-grouped hold-out
  scope; mechanism/causal/absolute claims stay false; reports are frozen,
  deterministic, digest-bound and JSON-serialisable;
* no module path opens a network connection; the synthetic fixture is the
  default input and the optional local path stays behind the M-2 source lock.

Throw-away variants are built with :func:`dataclasses.replace` (or the M-2 table
assembler for the deliberately tiny dataset); the committed fixture bytes are
never modified.
"""

from __future__ import annotations

import ast
from dataclasses import FrozenInstanceError, replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from cytoweave.errors import ContractError
from cytoweave.specs import stable_digest
import cytoweave.stage_m_data as stage_m
import cytoweave.stage_m_model as stage_mm


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "src" / "cytoweave" / "stage_m_model.py"

FORBIDDEN_NETWORK_MODULES = frozenset(
    {"socket", "urllib", "http", "requests", "ftplib", "smtplib", "ssl", "aiohttp", "httpx"}
)


# ---------------------------------------------------------------------------
# Cached deterministic fixtures shared by the test classes


_CACHE: dict[str, object] = {}


def _dataset() -> stage_m.MultiOmicsDataset:
    cached = _CACHE.get("dataset")
    if cached is None:
        cached = stage_m.load_dataset()
        _CACHE["dataset"] = cached
    return cached


def _plan() -> stage_m.SplitPlan:
    cached = _CACHE.get("plan")
    if cached is None:
        cached = stage_m.group_splits(_dataset(), seed=0)
        _CACHE["plan"] = cached
    return cached


def _fold() -> stage_m.GroupFold:
    return _plan().fold(0)


def _model(view: str = stage_mm.DEFAULT_VIEW) -> stage_mm.CellStateModel:
    key = f"model:{view}"
    cached = _CACHE.get(key)
    if cached is None:
        cached = stage_mm.train_model(_dataset(), _plan(), view=view, seed=11)
        _CACHE[key] = cached
    return cached


def _evaluation() -> stage_mm.HoldoutEvaluation:
    cached = _CACHE.get("evaluation")
    if cached is None:
        cached = stage_mm.evaluate_holdout(
            _model(), _dataset(), _plan(), seed=11, bootstrap_resamples=80
        )
        _CACHE["evaluation"] = cached
    return cached


def _ablation() -> stage_mm.AblationReport:
    cached = _CACHE.get("ablation")
    if cached is None:
        cached = stage_mm.ablate_views(
            _dataset(), _plan(), seed=11, bootstrap_resamples=40
        )
        _CACHE["ablation"] = cached
    return cached


def _run() -> stage_mm.StageMRunReport:
    cached = _CACHE.get("run")
    if cached is None:
        cached = stage_mm.run_stage_m_model(seed=11, bootstrap_resamples=40)
        _CACHE["run"] = cached
    return cached


# ---------------------------------------------------------------------------
# Variant helpers (throw-away immutable datasets; committed fixture untouched)


def _codes(error: ContractError) -> list[str]:
    return [diagnostic.code for diagnostic in error.report.errors]


def _variant(**changes: object) -> stage_m.MultiOmicsDataset:
    return replace(_dataset(), content_digest="", **changes)


def _holdout_labels_removed_variant() -> stage_m.MultiOmicsDataset:
    holdout = set(_fold().holdout_cell_lines)
    rows = tuple(
        stage_m.DrugResponseRecord(
            cell_line=record.cell_line,
            drug=record.drug,
            response_value=None,
            unit=record.unit,
        )
        if record.cell_line in holdout
        else record
        for record in _dataset().drug_response
    )
    return _variant(drug_response=rows)


def _cn_all_missing_variant() -> stage_m.MultiOmicsDataset:
    rows = tuple(
        stage_m.CopyNumberRecord(
            cell_line=record.cell_line, gene=record.gene, copy_number=None
        )
        for record in _dataset().cn
    )
    return _variant(cn=rows)


def _sparse_drug_labels_variant(drug: str = "crizotinib", keep: int = 2) -> stage_m.MultiOmicsDataset:
    training = set(_fold().training_cell_lines)
    kept = 0
    rows = []
    for record in _dataset().drug_response:
        if (
            record.cell_line in training
            and record.drug == drug
            and record.response_value is not None
            and kept >= keep
        ):
            rows.append(
                stage_m.DrugResponseRecord(
                    cell_line=record.cell_line,
                    drug=record.drug,
                    response_value=None,
                    unit=record.unit,
                )
            )
        else:
            if record.cell_line in training and record.drug == drug and record.response_value is not None:
                kept += 1
            rows.append(record)
    return _variant(drug_response=tuple(rows))


def _perturbed_holdout_rna_variant() -> stage_m.MultiOmicsDataset:
    values = np.array(_dataset().rna.values, copy=True)
    columns = [
        _dataset().rna.model_ids.index(model_id) for model_id in _fold().holdout_cell_lines
    ]
    values[:, columns] += 25.0
    values[0, columns] = np.nan
    return _variant(rna=replace(_dataset().rna, values=values))


def _holdout_labels_perturbed_variant() -> stage_m.MultiOmicsDataset:
    holdout = set(_fold().holdout_cell_lines)
    rows = tuple(
        stage_m.DrugResponseRecord(
            cell_line=record.cell_line,
            drug=record.drug,
            response_value=5.0 if record.response_value is not None else None,
            unit=record.unit,
        )
        if record.cell_line in holdout
        else record
        for record in _dataset().drug_response
    )
    return _variant(drug_response=rows)


def _tampered_plan() -> stage_m.SplitPlan:
    fold = _fold()
    removed = fold.training_cell_lines[-1]
    training = tuple(line for line in fold.training_cell_lines if line != removed)
    removed_set = {removed}
    response_rows = tuple(
        index for index in fold.training_response_rows
        if _dataset().drug_response[index].cell_line not in removed_set
    )
    profiles = _dataset().cell_line_map
    bad_fold = replace(
        fold,
        training_cell_lines=training,
        training_response_rows=response_rows,
        training_tissues=tuple(sorted({profiles[line].tissue for line in training})),
        digest="",
    )
    return replace(_plan(), folds=(bad_fold,), digest="")


# ---------------------------------------------------------------------------
# Training and representation


class TestTrainModel(unittest.TestCase):
    def test_each_design_view_trains_with_declared_shape(self) -> None:
        dataset, fold = _dataset(), _fold()
        for view in stage_m.VIEW_NAMES:
            with self.subTest(view=view):
                model = _model(view)
                self.assertEqual(model.view, view)
                self.assertEqual(model.training_cell_lines, fold.training_cell_lines)
                self.assertEqual(model.holdout_cell_lines, fold.holdout_cell_lines)
                self.assertTrue(model.fold_safe)
                views = stage_m.build_views(dataset, fold.training_cell_lines, views=(view,))
                expected_features = views[view].shape[1]
                self.assertLessEqual(len(model.feature_names), expected_features)
                self.assertEqual(
                    len(model.feature_names) + len(model.excluded_features),
                    expected_features,
                )
                self.assertEqual(model.n_components, min(stage_mm.DEFAULT_N_COMPONENTS,
                                                         len(model.feature_names)))
                self.assertEqual(len(model.components), model.n_components)
                self.assertTrue(all(len(row) == len(model.feature_names)
                                    for row in model.components))
                self.assertEqual(model.training_label_count,
                                 len([index for index in fold.training_response_rows
                                      if dataset.drug_response[index].response_value
                                      is not None]))
                self.assertEqual(model.digest, stable_digest(model.to_dict()))
                json.dumps(model.to_dict(), allow_nan=False, sort_keys=True)

    def test_frozen_views_are_the_declared_feature_sets(self) -> None:
        model = _model("mutation")
        self.assertEqual(model.feature_names, stage_m.HOTSPOT_GENES)
        model = _model("cn")
        self.assertEqual(model.feature_names, stage_m.CN_FOCUS_GENES)
        model = _model("tissue_baseline")
        self.assertEqual(model.feature_names, _dataset().tissues)
        combined = _model("combined")
        self.assertEqual(len(combined.feature_names),
                         len(_model("rna").feature_names) + len(stage_m.HOTSPOT_GENES)
                         + len(stage_m.CN_FOCUS_GENES))

    def test_training_is_deterministic(self) -> None:
        first = stage_mm.train_model(_dataset(), _plan(), view="combined", seed=7)
        second = stage_mm.train_model(_dataset(), _plan(), view="combined", seed=7)
        self.assertEqual(first.digest, second.digest)
        self.assertEqual(first.feature_means, second.feature_means)
        self.assertEqual(first.components, second.components)
        self.assertEqual(
            {name: head.coefficients for name, head in first.drug_heads.items()},
            {name: head.coefficients for name, head in second.drug_heads.items()},
        )
        self.assertEqual(
            stage_mm.predict_holdout(first, _dataset()).digest,
            stage_mm.predict_holdout(second, _dataset()).digest,
        )

    def test_fold_safe_view_selection_is_training_only(self) -> None:
        dataset, fold = _dataset(), _fold()
        model = _model("rna")
        fold_safe = stage_m.build_views(dataset, fold.training_cell_lines, views=("rna",))
        all_lines = stage_m.build_views(dataset, views=("rna",))
        self.assertTrue(fold_safe.fold_safe)
        self.assertFalse(all_lines.fold_safe)
        self.assertEqual(model.views_digest, fold_safe["rna"].digest)
        self.assertNotEqual(model.views_digest, all_lines["rna"].digest)
        self.assertEqual(model.feature_names, fold_safe["rna"].features)

    def test_standardisation_and_imputation_use_training_fold_only(self) -> None:
        dataset, fold = _dataset(), _fold()
        model = _model("combined")
        view = stage_m.build_views(dataset, fold.training_cell_lines, views=("combined",))[
            "combined"
        ]
        positions = [view.cell_lines.index(model_id) for model_id in fold.training_cell_lines]
        training_matrix = np.asarray(view.values, dtype=np.float64)[positions]
        feature_index = {name: index for index, name in enumerate(view.features)}
        kept = np.asarray([feature_index[name] for name in model.feature_names])
        observed = training_matrix[:, kept]
        expected_means = np.nanmean(observed, axis=0)
        expected_scales = np.nanstd(observed, axis=0)
        expected_scales = np.where(expected_scales > 0.0, expected_scales, 1.0)
        np.testing.assert_allclose(model.feature_means, expected_means, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(model.feature_scales, expected_scales, rtol=1e-12, atol=1e-12)
        expected_missing = observed.size - np.isfinite(observed).sum(axis=0)
        self.assertEqual(model.training_missing_counts, tuple(int(v) for v in expected_missing))
        predictions = stage_mm.predict_holdout(model, dataset)
        self.assertTrue(all(np.isfinite(row.predicted_response) for row in predictions.rows))

    def test_heldout_perturbation_cannot_change_the_fit(self) -> None:
        dataset = _perturbed_holdout_rna_variant()
        plan = stage_m.group_splits(dataset, seed=0)
        self.assertEqual(plan.fold(0).holdout_cell_lines, _fold().holdout_cell_lines)
        variant_model = stage_mm.train_model(dataset, plan, view="combined", seed=11)
        baseline_model = _model("combined")
        self.assertEqual(variant_model.feature_names, baseline_model.feature_names)
        self.assertEqual(variant_model.feature_means, baseline_model.feature_means)
        self.assertEqual(variant_model.feature_scales, baseline_model.feature_scales)
        self.assertEqual(variant_model.components, baseline_model.components)
        self.assertEqual(variant_model.pca_centering, baseline_model.pca_centering)
        for drug, head in baseline_model.drug_heads.items():
            variant_head = variant_model.drug_heads[drug]
            self.assertEqual(head.coefficients, variant_head.coefficients)
            self.assertEqual(head.intercept, variant_head.intercept)
            self.assertEqual(head.binary_threshold, variant_head.binary_threshold)

    def test_heldout_labels_cannot_change_fitted_heads(self) -> None:
        dataset = _holdout_labels_perturbed_variant()
        plan = stage_m.group_splits(dataset, seed=0)
        perturbed = stage_mm.train_model(dataset, plan, view="combined", seed=11)
        baseline = _model("combined")
        self.assertNotEqual(perturbed.digest, baseline.digest)
        for drug, head in baseline.drug_heads.items():
            perturbed_head = perturbed.drug_heads[drug]
            self.assertEqual(head.coefficients, perturbed_head.coefficients)
            self.assertEqual(head.binary_threshold, perturbed_head.binary_threshold)

    def test_sparse_drug_falls_back_to_training_fold_mean(self) -> None:
        dataset = _sparse_drug_labels_variant()
        plan = stage_m.group_splits(dataset, seed=0)
        model = stage_mm.train_model(dataset, plan, seed=11)
        head = model.drug_heads["crizotinib"]
        self.assertEqual(head.status, "mean_fallback")
        self.assertIsNone(head.binary_threshold)
        self.assertIsNone(head.binary_intercept)
        self.assertTrue(all(value == 0.0 for value in head.coefficients))
        training = set(plan.fold(0).training_cell_lines)
        labels = [
            record.response_value for record in dataset.drug_response
            if record.cell_line in training
            and record.drug == "crizotinib"
            and record.response_value is not None
        ]
        self.assertEqual(len(labels), 2)
        self.assertAlmostEqual(head.intercept, float(np.mean(labels)), places=12)
        predictions = stage_mm.predict_holdout(model, dataset)
        crizotinib = [row for row in predictions.rows if row.drug == "crizotinib"]
        self.assertTrue(crizotinib)
        for row in crizotinib:
            self.assertAlmostEqual(row.predicted_response, head.intercept, places=12)

    def test_predictions_have_declared_shape_and_finite_intervals(self) -> None:
        model = _model()
        predictions = stage_mm.predict_holdout(model, _dataset())
        self.assertEqual(predictions.cell_lines, model.holdout_cell_lines)
        self.assertEqual(predictions.drugs, tuple(sorted(model.drug_heads)))
        self.assertEqual(len(predictions.rows), len(predictions.cell_lines) * len(predictions.drugs))
        for row in predictions.rows:
            self.assertLessEqual(row.interval_lower, row.predicted_response)
            self.assertLessEqual(row.predicted_response, row.interval_upper)
            self.assertEqual(row.interval_level, stage_mm.DEFAULT_PREDICTION_INTERVAL_LEVEL)
            if row.sensitive_probability is not None:
                self.assertGreaterEqual(row.sensitive_probability, 0.0)
                self.assertLessEqual(row.sensitive_probability, 1.0)
                self.assertIsInstance(row.sensitive_label, bool)
            head = model.drug_heads[row.drug]
            self.assertEqual(row.binary_threshold, head.binary_threshold)
        self.assertEqual(predictions.digest, stable_digest(predictions.to_dict()))
        json.dumps(predictions.to_dict(), allow_nan=False, sort_keys=True)

    def test_invalid_training_inputs_are_rejected(self) -> None:
        dataset, plan = _dataset(), _plan()
        with self.assertRaises(ContractError):
            stage_mm.train_model("not a dataset", plan)
        with self.assertRaises(ContractError):
            stage_mm.train_model(dataset, "not a plan")
        for view in ("protein", "rppa", ""):
            with self.subTest(view=view), self.assertRaises(ContractError):
                stage_mm.train_model(dataset, plan, view=view)
        for kwargs in (
            {"fold_index": -1},
            {"fold_index": len(plan.folds)},
            {"seed": -1},
            {"n_components": 0},
            {"ridge_alpha": 0.0},
            {"n_top_genes": 0},
            {"min_observed_fraction": 0.0},
            {"min_observed_fraction": 1.5},
            {"model_kind": "neural_network"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ContractError):
                stage_mm.train_model(dataset, plan, **kwargs)

    def test_dataset_digest_mismatch_is_rejected(self) -> None:
        variant = _perturbed_holdout_rna_variant()
        with self.assertRaises(ContractError) as caught:
            stage_mm.train_model(variant, _plan())
        self.assertIn("E-REF-001", _codes(caught.exception))

    def test_missing_model_payload_digest_is_rejected(self) -> None:
        with self.assertRaises(ContractError) as caught:
            replace(_model(), digest="0" * 64)
        self.assertIn("E-REF-001", _codes(caught.exception))

    def test_too_few_training_cells_are_refused(self) -> None:
        with mock.patch.object(stage_mm, "MIN_TRAIN_CELL_LINES", 100):
            with self.assertRaises(ContractError) as caught:
                stage_mm.train_model(_dataset(), _plan())
        self.assertIn("E-NUM-001", _codes(caught.exception))

    def test_too_few_training_labels_are_refused(self) -> None:
        with mock.patch.object(stage_mm, "MIN_TRAIN_LABELS", 10_000):
            with self.assertRaises(ContractError) as caught:
                stage_mm.train_model(_dataset(), _plan())
        self.assertIn("E-NUM-001", _codes(caught.exception))

    def test_view_without_train_fold_signal_is_refused(self) -> None:
        dataset = _cn_all_missing_variant()
        plan = stage_m.group_splits(dataset, seed=0)
        with self.assertRaises(ContractError) as caught:
            stage_mm.train_model(dataset, plan, view="cn")
        self.assertIn("E-NUM-001", _codes(caught.exception))

    def test_partially_missing_view_drops_only_unobserved_features(self) -> None:
        gene = stage_m.CN_FOCUS_GENES[0]
        rows = tuple(
            stage_m.CopyNumberRecord(
                cell_line=record.cell_line,
                gene=record.gene,
                copy_number=None if record.gene == gene else record.copy_number,
            )
            for record in _dataset().cn
        )
        dataset = _variant(cn=rows)
        plan = stage_m.group_splits(dataset, seed=0)
        model = stage_mm.train_model(dataset, plan, view="cn", seed=11)
        self.assertNotIn(gene, model.feature_names)
        self.assertIn((gene, "all_missing_in_training_fold"), model.excluded_features)
        self.assertEqual(len(model.feature_names) + len(model.excluded_features),
                         len(stage_m.CN_FOCUS_GENES))
        self.assertTrue(all(np.isfinite(row.predicted_response)
                            for row in stage_mm.predict_holdout(model, dataset).rows))


# ---------------------------------------------------------------------------
# Leakage and binding


class TestLeakageBoundaries(unittest.TestCase):
    def test_check_model_leakage_is_clean_for_declared_fold(self) -> None:
        self.assertEqual(stage_mm.check_model_leakage(_model(), _dataset(), _plan()), ())

    def test_check_model_leakage_detects_plan_drift(self) -> None:
        other = stage_m.group_splits(_dataset(), seed=99)
        issues = stage_mm.check_model_leakage(_model(), _dataset(), other)
        self.assertIn("split_plan_digest_mismatch", issues)
        self.assertIn("fold_training_cell_lines_mismatch", issues)

    def test_evaluation_rejects_a_different_split_plan(self) -> None:
        other = stage_m.group_splits(_dataset(), seed=99)
        with self.assertRaises(ContractError) as caught:
            stage_mm.evaluate_holdout(_model(), _dataset(), other)
        self.assertIn(_codes(caught.exception)[0], {"E-REF-001", "E-SPLIT-001"})

    def test_tampered_grouped_plan_is_rejected(self) -> None:
        bad = _tampered_plan()
        self.assertTrue(stage_m.check_split_leakage(_dataset(), bad))
        with self.assertRaises(ContractError) as caught:
            stage_mm.train_model(_dataset(), bad)
        self.assertIn("E-SPLIT-001", _codes(caught.exception))
        with self.assertRaises(ContractError) as caught:
            stage_mm.evaluate_holdout(_model(), _dataset(), bad)
        self.assertIn(_codes(caught.exception)[0], {"E-REF-001", "E-SPLIT-001"})

    def test_model_rejects_overlapping_training_and_holdout_sides(self) -> None:
        with self.assertRaises(ContractError) as caught:
            replace(_model(), training_cell_lines=_model().holdout_cell_lines, digest="")
        self.assertIn("E-SPLIT-001", _codes(caught.exception))

    def test_predictions_bind_to_the_fitted_dataset(self) -> None:
        variant = _perturbed_holdout_rna_variant()
        with self.assertRaises(ContractError) as caught:
            stage_mm.predict(_model(), variant)
        self.assertIn("E-REF-001", _codes(caught.exception))

    def test_predict_ready_only_for_declared_holdout_scope(self) -> None:
        model, dataset = _model(), _dataset()
        holdout = stage_mm.predict(model, dataset, model.holdout_cell_lines)
        self.assertEqual(holdout.scope, "declared_holdout")
        self.assertTrue(holdout.predict_ready)
        subset = stage_mm.predict(model, dataset, model.holdout_cell_lines[:2])
        self.assertEqual(subset.scope, "declared_holdout")
        self.assertTrue(subset.predict_ready)
        training = stage_mm.predict(model, dataset, model.training_cell_lines)
        self.assertEqual(training.scope, "training_side")
        self.assertFalse(training.predict_ready)
        everything = stage_mm.predict(model, dataset, dataset.cell_line_ids)
        self.assertEqual(everything.scope, "undeclared")
        self.assertFalse(everything.predict_ready)
        for prediction_set in (holdout, training, everything):
            for flag in (
                "mechanism_claim_ready",
                "causal_claim_ready",
                "absolute_claim_ready",
            ):
                self.assertIs(prediction_set.readiness[flag], False)
            self.assertFalse(prediction_set.mechanism_claim_ready)
            self.assertFalse(prediction_set.causal_claim_ready)
            self.assertFalse(prediction_set.absolute_claim_ready)

    def test_prediction_rejects_unknown_or_unordered_cell_lines(self) -> None:
        model, dataset = _model(), _dataset()
        with self.assertRaises(ContractError):
            stage_mm.predict(model, dataset, ["MODEL-9999"])
        with self.assertRaises(ContractError):
            stage_mm.predict(model, dataset, list(reversed(model.holdout_cell_lines)))
        with self.assertRaises(ContractError):
            stage_mm.predict(model, dataset, [model.holdout_cell_lines[0],
                                              model.holdout_cell_lines[0]])
        with self.assertRaises(ContractError):
            stage_mm.predict(model, dataset, [])

    def test_evaluation_scores_only_holdout_rows(self) -> None:
        evaluation = _evaluation()
        self.assertEqual(evaluation.training_cell_lines, _fold().training_cell_lines)
        self.assertEqual(evaluation.holdout_cell_lines, _fold().holdout_cell_lines)
        self.assertFalse(set(evaluation.training_cell_lines)
                         & set(evaluation.holdout_cell_lines))
        observed_holdout = len(
            [index for index in _fold().holdout_response_rows
             if _dataset().drug_response[index].response_value is not None]
        )
        self.assertEqual(evaluation.n_observed_holdout_rows, observed_holdout)
        self.assertEqual(evaluation.n_scored_rows, observed_holdout)
        self.assertEqual(evaluation.leakage, ())
        self.assertIs(evaluation.readiness["predict_ready"], True)


# ---------------------------------------------------------------------------
# Held-out evaluation metrics, baselines and calibration


class TestHoldoutEvaluation(unittest.TestCase):
    def test_status_counts_and_ranges(self) -> None:
        evaluation = _evaluation()
        self.assertEqual(evaluation.status, stage_mm.STATUS_TESTABLE)
        self.assertEqual(evaluation.refusal_reasons, ())
        self.assertGreaterEqual(evaluation.metrics.rmse, 0.0)
        self.assertGreaterEqual(evaluation.metrics.mae, 0.0)
        self.assertLessEqual(evaluation.metrics.rmse, 5.0)
        for name in ("pearson", "spearman"):
            value = getattr(evaluation.metrics, name)
            self.assertIsNotNone(value)
            self.assertGreaterEqual(value, -1.0)
            self.assertLessEqual(value, 1.0)
        self.assertEqual(evaluation.n_missing_holdout_rows,
                         evaluation.n_holdout_response_rows
                         - evaluation.n_observed_holdout_rows)

    def test_calibration_and_bootstrap_intervals(self) -> None:
        evaluation = _evaluation()
        calibration = evaluation.calibration
        self.assertIsNotNone(calibration)
        self.assertEqual(calibration.n, evaluation.metrics.n)
        self.assertIsNotNone(calibration.slope)
        self.assertGreaterEqual(calibration.interval_coverage, 0.0)
        self.assertLessEqual(calibration.interval_coverage, 1.0)
        self.assertEqual(calibration.interval_level,
                         stage_mm.DEFAULT_PREDICTION_INTERVAL_LEVEL)
        self.assertIsNotNone(calibration.slope_interval)
        self.assertEqual(calibration.slope_interval.resamples, evaluation.bootstrap_resamples)
        self.assertEqual(calibration.slope_interval.valid_resamples,
                         evaluation.bootstrap_resamples)
        for name in ("rmse", "mae", "pearson", "spearman", "calibration_slope"):
            interval = evaluation.metrics.intervals[name]
            self.assertEqual(interval.resamples, 80)
            self.assertIsNotNone(interval.low)
            self.assertIsNotNone(interval.high)
            self.assertLessEqual(interval.low, interval.high)

    def test_baselines_are_declared_and_compared(self) -> None:
        evaluation = _evaluation()
        names = [entry.name for entry in evaluation.baselines]
        self.assertEqual(names, list(stage_mm.ALL_BASELINE_NAMES))
        for required in stage_mm.BASELINE_NAMES:
            self.assertIn(required, names)
        by_name = {entry.name: entry for entry in evaluation.baselines}
        for baseline in evaluation.baselines:
            self.assertEqual(baseline.metrics.n, evaluation.n_scored_rows)
            self.assertEqual(baseline.metrics.n_cell_lines, evaluation.metrics.n_cell_lines)
            self.assertEqual(baseline.description,
                             stage_mm.BASELINE_DESCRIPTIONS[baseline.name])
        global_mean = by_name["global_mean"]
        expected_delta = evaluation.metrics.rmse - global_mean.metrics.rmse
        self.assertAlmostEqual(global_mean.model_minus_baseline["rmse"], expected_delta,
                               places=12)
        self.assertIn("rmse", global_mean.delta_intervals)
        self.assertIn("spearman", global_mean.delta_intervals)
        # The training-fold-only tissue baseline is a *baseline*, not a model.
        self.assertGreaterEqual(len(evaluation.baselines), len(stage_mm.BASELINE_NAMES))

    def test_per_drug_and_pan_drug_summary(self) -> None:
        evaluation = _evaluation()
        self.assertEqual(evaluation.pan_drug.to_dict(), evaluation.metrics.to_dict())
        self.assertEqual(
            tuple(entry.drug for entry in evaluation.per_drug),
            tuple(sorted(_model().drug_heads)),
        )
        self.assertEqual(
            sum(entry.n_rows for entry in evaluation.per_drug),
            evaluation.n_scored_rows,
        )
        for entry in evaluation.per_drug:
            self.assertEqual(entry.status, stage_mm.STATUS_TESTABLE)
            self.assertEqual(entry.metrics.n, entry.n_rows)
            self.assertGreaterEqual(entry.metrics.rmse, 0.0)
            self.assertIsNotNone(entry.binary_threshold)
            self.assertIsNotNone(entry.binary)
            if entry.binary.n_positive and entry.binary.n_negative:
                self.assertIsNotNone(entry.binary.auroc)
                self.assertIsNotNone(entry.binary.auprc)
            else:
                self.assertIsNone(entry.binary.auroc)
        self.assertAlmostEqual(
            evaluation.metrics.rmse,
            float(np.sqrt(np.mean(
                (np.asarray(_observed_holdout_response()) - np.asarray(
                    _predicted_holdout_response()
                )) ** 2
            ))),
            places=10,
        )

    def test_binary_metrics_and_training_fold_threshold(self) -> None:
        evaluation = _evaluation()
        binary = evaluation.binary
        self.assertIsNotNone(binary)
        self.assertEqual(binary.n, evaluation.n_scored_rows)
        self.assertEqual(binary.n_positive + binary.n_negative, binary.n)
        self.assertIn("training_fold", binary.definition)
        self.assertIsNotNone(binary.auroc)
        self.assertGreaterEqual(binary.auroc, 0.0)
        self.assertLessEqual(binary.auroc, 1.0)
        self.assertIsNotNone(binary.auprc)
        self.assertGreaterEqual(binary.brier, 0.0)
        self.assertEqual(binary.intervals["auroc"].resamples, 80)
        model = _model()
        dataset = _dataset()
        training = set(_fold().training_cell_lines)
        for drug, head in model.drug_heads.items():
            labels = [
                record.response_value for record in dataset.drug_response
                if record.cell_line in training
                and record.drug == drug
                and record.response_value is not None
            ]
            self.assertEqual(head.binary_threshold, float(np.median(labels)))

    def test_alternative_response_direction_uses_the_declared_sensitivity_rule(self) -> None:
        dataset = replace(
            _dataset(), response_direction="higher_is_more_sensitive", content_digest=""
        )
        plan = stage_m.group_splits(dataset, seed=0)
        model = stage_mm.train_model(dataset, plan, seed=11)
        evaluation = stage_mm.evaluate_holdout(
            model, dataset, plan, seed=11, bootstrap_resamples=20, per_drug=False
        )
        self.assertEqual(evaluation.status, stage_mm.STATUS_TESTABLE)
        self.assertIn("at_or_above", evaluation.binary.definition)
        self.assertIn("higher_is_more_sensitive", dataset.response_direction)

    def test_report_is_frozen_digest_bound_and_json_serialisable(self) -> None:
        evaluation = _evaluation()
        with self.assertRaises(FrozenInstanceError):
            evaluation.status = "PATCHED"  # type: ignore[misc]
        self.assertEqual(evaluation.digest, stable_digest(evaluation.to_dict()))
        again = stage_mm.evaluate_holdout(
            _model(), _dataset(), _plan(), seed=11, bootstrap_resamples=80
        )
        self.assertEqual(evaluation.digest, again.digest)
        json.dumps(evaluation.to_dict(), allow_nan=False, sort_keys=True)

    def test_not_testable_holdout_returns_no_point_estimate(self) -> None:
        dataset = _holdout_labels_removed_variant()
        plan = stage_m.group_splits(dataset, seed=0)
        model = stage_mm.train_model(dataset, plan, seed=11)
        evaluation = stage_mm.evaluate_holdout(
            model, dataset, plan, seed=11, bootstrap_resamples=20
        )
        self.assertEqual(evaluation.status, stage_mm.STATUS_NOT_TESTABLE)
        self.assertGreaterEqual(len(evaluation.refusal_reasons), 2)
        self.assertEqual(evaluation.n_scored_rows, 0)
        self.assertIsNone(evaluation.metrics.rmse)
        self.assertIsNone(evaluation.metrics.spearman)
        self.assertIsNone(evaluation.binary)
        self.assertIsNone(evaluation.calibration)
        self.assertEqual(evaluation.baselines, ())
        self.assertIs(evaluation.readiness["predict_ready"], False)
        self.assertEqual(evaluation.digest, stable_digest(evaluation.to_dict()))

    def test_digest_helpers(self) -> None:
        evaluation = _evaluation()
        self.assertEqual(stage_mm.digest(evaluation), evaluation.digest)
        self.assertEqual(stage_mm.digest(_model()), _model().digest)
        self.assertEqual(stage_mm.digest("abc"),
                         stage_mm.digest(b"abc"))
        self.assertEqual(len(stage_mm.digest(MODULE_PATH)), 64)
        with self.assertRaises(TypeError):
            stage_mm.digest(42)  # type: ignore[arg-type]
        with self.assertRaises(ContractError):
            stage_mm.digest(Path("/does/not/exist"))


def _observed_holdout_response() -> list[float]:
    evaluation = _evaluation()
    holdout = set(evaluation.holdout_cell_lines)
    drugs = set(_model().drug_heads)
    return [
        record.response_value
        for record in _dataset().drug_response
        if record.cell_line in holdout
        and record.drug in drugs
        and record.response_value is not None
    ]


def _predicted_holdout_response() -> list[float]:
    model, dataset = _model(), _dataset()
    predictions = stage_mm.predict(model, dataset, model.holdout_cell_lines)
    by_key = {(row.cell_line, row.drug): row.predicted_response for row in predictions.rows}
    holdout = set(model.holdout_cell_lines)
    drugs = set(model.drug_heads)
    return [
        by_key[(record.cell_line, record.drug)]
        for record in dataset.drug_response
        if record.cell_line in holdout
        and record.drug in drugs
        and record.response_value is not None
    ]


# ---------------------------------------------------------------------------
# Partial-data ablation


class TestPartialDataAblation(unittest.TestCase):
    def test_ablation_reports_every_view_and_gains(self) -> None:
        ablation = _ablation()
        self.assertEqual(ablation.status, stage_mm.STATUS_TESTABLE)
        self.assertEqual(ablation.view_names, stage_m.VIEW_NAMES)
        entries = {entry.view: entry for entry in ablation.entries}
        self.assertIs(ablation.readiness["predict_ready"], True)
        for flag in ("mechanism_claim_ready", "causal_claim_ready", "absolute_claim_ready"):
            self.assertIs(ablation.readiness[flag], False)
        combined = entries["combined"]
        self.assertEqual(combined.status, stage_mm.STATUS_TESTABLE)
        self.assertIsNotNone(combined.rmse)
        self.assertIsNotNone(combined.gain_rmse_vs_baseline)
        self.assertEqual(combined.baseline_rmse,
                         next(entry.metrics.rmse for entry in _evaluation().baselines
                              if entry.name == "global_mean"))
        for view in stage_m.VIEW_NAMES:
            entry = entries[view]
            self.assertEqual(entry.status, stage_mm.STATUS_TESTABLE)
            self.assertEqual(entry.n_features, len(_model(view).feature_names))
            self.assertEqual(entry.n_training_cells, len(_fold().training_cell_lines))
            self.assertEqual(entry.n_scored_rows, _evaluation().n_scored_rows)
            self.assertIsNotNone(entry.rmse)
            self.assertIsNotNone(entry.gain_rmse_vs_baseline)
            self.assertIsNotNone(entry.baseline_rmse)
            self.assertEqual(entry.predict_ready, True)
            if view != "combined":
                self.assertIsNotNone(entry.delta_rmse_vs_combined)
        self.assertEqual(ablation.digest, stable_digest(ablation.to_dict()))
        json.dumps(ablation.to_dict(), allow_nan=False, sort_keys=True)

    def test_ablation_is_deterministic(self) -> None:
        first = stage_mm.ablate_views(_dataset(), _plan(), seed=11, bootstrap_resamples=20)
        second = stage_mm.ablate_views(_dataset(), _plan(), seed=11, bootstrap_resamples=20)
        self.assertEqual(first.digest, second.digest)
        self.assertEqual([entry.digest for entry in first.entries],
                         [entry.digest for entry in second.entries])

    def test_ablation_refuses_when_training_fold_is_too_small(self) -> None:
        with mock.patch.object(stage_mm, "MIN_TRAIN_CELL_LINES", 100):
            ablation = stage_mm.ablate_views(_dataset(), _plan())
        self.assertEqual(ablation.status, stage_mm.STATUS_NOT_TESTABLE)
        self.assertIs(ablation.readiness["predict_ready"], False)
        self.assertEqual(len(ablation.entries), len(stage_m.VIEW_NAMES))
        for entry in ablation.entries:
            self.assertEqual(entry.status, stage_mm.STATUS_REFUSED)
            self.assertEqual(entry.refusal_code, "E-NUM-001")
            self.assertTrue(entry.refusal_reason)
            self.assertIsNone(entry.rmse)
            self.assertIsNone(entry.gain_rmse_vs_baseline)
            self.assertFalse(entry.predict_ready)

    def test_ablation_records_a_feature_refusal_without_stopping(self) -> None:
        dataset = _cn_all_missing_variant()
        plan = stage_m.group_splits(dataset, seed=0)
        ablation = stage_mm.ablate_views(
            dataset, plan, views=("cn", "combined"), bootstrap_resamples=20
        )
        entries = {entry.view: entry for entry in ablation.entries}
        self.assertEqual(entries["cn"].status, stage_mm.STATUS_REFUSED)
        self.assertEqual(entries["cn"].refusal_code, "E-NUM-001")
        self.assertIsNone(entries["cn"].rmse)
        self.assertEqual(entries["combined"].status, stage_mm.STATUS_TESTABLE)
        self.assertEqual(ablation.status, stage_mm.STATUS_TESTABLE)
        self.assertEqual(ablation.view_names, ("cn", "combined"))

    def test_ablation_without_combined_has_no_combined_loss(self) -> None:
        ablation = stage_mm.ablate_views(
            _dataset(), _plan(), views=("rna", "mutation"), bootstrap_resamples=20
        )
        self.assertEqual(ablation.view_names, ("rna", "mutation"))
        for entry in ablation.entries:
            self.assertIsNone(entry.delta_rmse_vs_combined)
            self.assertIsNone(entry.delta_spearman_vs_combined)
        self.assertEqual(ablation.status, stage_mm.STATUS_NOT_TESTABLE)
        self.assertIs(ablation.readiness["predict_ready"], False)

    def test_ablation_invalid_views_are_rejected(self) -> None:
        for views in ((), ("rna", "rna"), ("rppa",)):
            with self.subTest(views=views), self.assertRaises(ContractError):
                stage_mm.ablate_views(_dataset(), _plan(), views=views)


# ---------------------------------------------------------------------------
# End-to-end run and admission boundaries


class TestStageMRun(unittest.TestCase):
    def test_default_run_is_synthetic_offline_and_ready_within_scope(self) -> None:
        run = _run()
        self.assertEqual(run.schema, stage_mm.RUN_SCHEMA)
        self.assertEqual(run.dataset_fixture_id, stage_m.FIXTURE_ID)
        self.assertEqual(run.dataset_source_kind, "synthetic")
        self.assertEqual(run.dataset_digest, _dataset().digest)
        self.assertEqual(run.model_digest, run.evaluation.model_digest)
        self.assertEqual(run.split_digest, run.evaluation.split_digest)
        self.assertEqual(run.split_digest, run.ablation.split_digest)
        self.assertEqual(run.evaluation.status, stage_mm.STATUS_TESTABLE)
        self.assertIs(run.readiness["predict_ready"], True)
        self.assertIs(run.readiness["mechanism_claim_ready"], False)
        self.assertIs(run.readiness["causal_claim_ready"], False)
        self.assertIs(run.readiness["absolute_claim_ready"], False)
        self.assertTrue(run.predict_ready)
        self.assertFalse(run.mechanism_claim_ready)
        self.assertFalse(run.causal_claim_ready)
        self.assertFalse(run.absolute_claim_ready)
        self.assertTrue(run.evaluation.predict_ready)
        self.assertTrue(run.ablation.predict_ready)
        self.assertEqual(run.disabled_claims, stage_mm.DISABLED_CLAIMS)
        self.assertIs(run.network_access, False)
        self.assertEqual(run.digest, stable_digest(run.to_dict()))
        json.dumps(run.to_dict(), allow_nan=False, sort_keys=True)

    def test_run_is_deterministic(self) -> None:
        first = stage_mm.run_stage_m_model(seed=11, bootstrap_resamples=20)
        second = stage_mm.run_stage_m_model(seed=11, bootstrap_resamples=20)
        self.assertEqual(first.digest, second.digest)
        self.assertEqual(first.evaluation.digest, second.evaluation.digest)
        self.assertEqual(first.ablation.digest, second.ablation.digest)
        different = stage_mm.run_stage_m_model(seed=12, bootstrap_resamples=20)
        self.assertNotEqual(first.split_digest, different.split_digest)
        self.assertNotEqual(first.digest, different.digest)

    def test_run_accepts_a_supplied_dataset_but_not_overrides(self) -> None:
        run = stage_mm.run_stage_m_model(_dataset(), seed=11, bootstrap_resamples=20)
        self.assertEqual(run.dataset_digest, _dataset().digest)
        with self.assertRaises(ContractError):
            stage_mm.run_stage_m_model(_dataset(), source="local")
        with self.assertRaises(ContractError):
            stage_mm.run_stage_m_model(_dataset(), path=stage_m.FIXTURE_ROOT)

    def test_run_rejects_unknown_source_and_unlocked_local_data(self) -> None:
        with self.assertRaises(ContractError) as caught:
            stage_mm.run_stage_m_model(source="remote")
        self.assertIn("E-SCHEMA-001", _codes(caught.exception))
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ContractError) as caught:
                stage_mm.run_stage_m_model(
                    path=directory, source="local", license_acknowledged=True,
                    bootstrap_resamples=20,
                )
            self.assertIn("E-REF-001", _codes(caught.exception))

    def test_module_has_no_network_imports(self) -> None:
        source = MODULE_PATH.read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertEqual(imported & FORBIDDEN_NETWORK_MODULES, set())
        for marker in ("urlopen", "requests.get", "httpx.", "socket."):
            self.assertNotIn(marker, source)
        self.assertIs(stage_mm.NETWORK_ACCESS, False)

    def test_module_does_not_fit_outside_the_public_api(self) -> None:
        source = MODULE_PATH.read_text(encoding="utf-8")
        public = set(stage_mm.__all__)
        self.assertIn("train_model", public)
        self.assertIn("evaluate_holdout", public)
        self.assertIn("ablate_views", public)
        self.assertIn("run_stage_m_model", public)
        self.assertIn("predict_holdout", public)
        for name in ("train_model", "evaluate_holdout", "run_stage_m_model"):
            self.assertEqual(source.count(f"def {name}("), 1)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
