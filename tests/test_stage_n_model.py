"""Tests for the Stage N-2 mechanistic ERK effective-AUC model.

Covers the design §3-§5 contracts: the declared effective model and gauges, the
train-fold-only z-scores, the cell-line-grouped 75/25 genotype-stratified split,
the declared median aggregation, the deterministic closed-form fit, the
baselines and the ``NO_IMPROVEMENT`` stop condition, the frozen claims with
bootstrap intervals, the negative controls, the unadjudicated-drug policy, the
frozen report/digest replay, the no-network boundary and the verifier-facing
recovery expectations.
"""

from __future__ import annotations

import ast
from dataclasses import replace
import json
import math
from pathlib import Path

import pytest

import cytoweave.stage_n_model as stage_n
from cytoweave.errors import ContractError
from cytoweave.specs import stable_digest
from cytoweave.stage_n_drugs import (
    ADJUDICATED,
    CLASSIFIED,
    MEK_INHIBITOR,
    RAF_INHIBITOR,
    DoseResponseTable,
    DOSE_RESPONSE_SCHEMA,
    load_drug_fixture,
)
from cytoweave.stage_n_pathways import (
    EXPRESSION_GENES,
    HOTSPOT_GENES,
    MUTATION_COEFFICIENT_PARAMETERS,
    CellLineProfile,
    load_feature_fixture,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_DATA_ROOT = Path("/Users/letiangao/aivc_data/stage_n")

FAST_CONFIG = stage_n.ModelConfig(n_bootstrap=60)


# ---------------------------------------------------------------------------
# Module-scope artefacts (computed once; every object is frozen)


@pytest.fixture(scope="module")
def fixture_dataset() -> stage_n.ModelDataset:
    return stage_n.load_fixture_dataset()


@pytest.fixture(scope="module")
def synthetic_dataset() -> stage_n.ModelDataset:
    return stage_n.simulate_synthetic_dataset()


@pytest.fixture(scope="module")
def synthetic_pipeline(
    synthetic_dataset: stage_n.ModelDataset,
) -> stage_n.ModelReport:
    return stage_n.run_model_pipeline(synthetic_dataset, config=FAST_CONFIG)


@pytest.fixture(scope="module")
def fixture_pipeline(fixture_dataset: stage_n.ModelDataset) -> stage_n.ModelReport:
    return stage_n.run_model_pipeline(fixture_dataset, config=FAST_CONFIG)


# ---------------------------------------------------------------------------
# Declared dataset, fixtures and the median aggregation policy


def test_fixture_dataset_semantics(fixture_dataset: stage_n.ModelDataset) -> None:
    dataset = fixture_dataset
    assert dataset.source_kind == stage_n.SOURCE_SYNTHETIC_FIXTURE
    assert dataset.transform == stage_n.TRANSFORM_IDENTITY
    assert len(dataset.cells) == 10
    assert len(dataset.drugs) == 6
    assert len(dataset.observations) == 34
    assert dataset.unadjudicated == (
        stage_n.UnadjudicatedDrug(
            broad_id="BRD-K00000011-001-01-1",
            name="syn-mek-inhibitor-4",
            classes=(MEK_INHIBITOR,),
            reasons=("no_dose_response_data",),
        ),
    )
    kinds = {item.kind: item.count for item in dataset.excluded}
    assert kinds["failed_str_profiling_row"] == 2
    assert kinds["unadjudicated_module_drug"] == 1
    assert dataset.content_digest == stage_n.load_fixture_dataset().digest
    assert "BRD-K00000011-001-01-1" not in dataset.drug_ids
    assert all(
        observation.broad_id != "BRD-K00000011-001-01-1"
        for observation in dataset.observations
    )


def test_fixture_expression_reader_and_n1_zscores(
    fixture_dataset: stage_n.ModelDataset,
) -> None:
    # The raw fixture reader plus the N-1 z-score rule must reproduce the
    # committed N-1 feature dataset (the loader cross-checks this at load time).
    feature_dataset = load_feature_fixture()
    profiles = feature_dataset.cell_lines
    records = stage_n._read_fixture_expression_tsv(stage_n.PATHWAY_FIXTURE_DIR)
    assert len(records) == len(profiles) * len(EXPRESSION_GENES)
    zscores = stage_n.compute_expression_zscores(profiles, records)
    for feature in feature_dataset.features:
        for gene in EXPRESSION_GENES:
            expected = feature.expression_z[gene]
            actual = zscores[feature.depmap_id][gene]
            if expected is None or actual is None:
                assert expected is actual
            else:
                assert actual == pytest.approx(expected, abs=1e-12)


def test_fixture_expression_tamper_is_rejected() -> None:
    feature_dataset = load_feature_fixture()
    records = list(stage_n._read_fixture_expression_tsv(stage_n.PATHWAY_FIXTURE_DIR))
    records[0] = replace(records[0], log2_expression=float(records[0].log2_expression) + 3.0)
    with pytest.raises(ContractError):
        stage_n._cross_check_fixture_zscores(
            feature_dataset, feature_dataset.cell_lines, tuple(records)
        )


def test_median_aggregation_over_screen_rows(fixture_dataset: stage_n.ModelDataset) -> None:
    drug_dataset = load_drug_fixture()
    source = next(
        record
        for record in drug_dataset.dose_response.records
        if record.passed_str_profiling and record.auc is not None
    )
    first = replace(source, screen_id="MTS999", auc=0.40, passed_str_profiling=True)
    second = replace(source, screen_id="MTS010", auc=0.80, passed_str_profiling=True)
    failed = replace(source, screen_id="MTS011", auc=0.10, passed_str_profiling=False)
    table = DoseResponseTable(
        schema=DOSE_RESPONSE_SCHEMA,
        records=tuple(sorted((first, second, failed),
                             key=lambda item: (item.broad_id, item.depmap_id,
                                               item.screen_id))),
        excluded_rows=(),
    )
    observations, excluded = stage_n._aggregate_dose_response(
        table,
        module_drugs=drug_dataset.module_drugs.drugs,
        cell_ids={source.depmap_id},
        transform=stage_n.TRANSFORM_IDENTITY,
    )
    assert len(observations) == 1
    observation = observations[0]
    assert observation.raw_auc == pytest.approx(0.60)
    assert observation.response == pytest.approx(0.60)
    assert observation.n_screen_rows == 2
    assert observation.screen_ids == ("MTS010", "MTS999")
    assert excluded == (
        stage_n.ObservationExclusion(
            kind=stage_n.EXCLUSION_FAILED_STR,
            count=1,
            detail="module drug rows that failed STR profiling",
        ),
    )


def test_build_model_dataset_rejects_invalid_inputs(
    synthetic_dataset: stage_n.ModelDataset,
) -> None:
    dataset = synthetic_dataset
    observation = dataset.observations[0]
    with pytest.raises(ContractError):
        stage_n.build_model_dataset(
            dataset.cells, dataset.drugs, (observation, observation),
            transform=dataset.transform, source_kind=dataset.source_kind,
        )
    with pytest.raises(ContractError):
        stage_n.build_model_dataset(
            dataset.cells, dataset.drugs,
            (replace(observation, response=0.5),),
            transform=dataset.transform, source_kind=dataset.source_kind,
        )
    with pytest.raises(ContractError):
        stage_n.build_model_dataset(
            dataset.cells, dataset.drugs,
            (replace(observation, depmap_id="ACH-000000"),),
            transform=dataset.transform, source_kind=dataset.source_kind,
        )
    with pytest.raises(ContractError):
        stage_n.build_model_dataset(
            dataset.cells, dataset.drugs,
            (replace(observation, raw_auc=float("nan")),),
            transform=dataset.transform, source_kind=dataset.source_kind,
        )


def test_synthetic_generator_is_deterministic_and_declares_truth() -> None:
    first = stage_n.simulate_synthetic_dataset()
    second = stage_n.simulate_synthetic_dataset()
    assert first.digest == second.digest
    truth = first.source_summary["synthetic_truth"]
    assert truth["class_specific_truth"] is True
    assert truth["response_transform"] == stage_n.TRANSFORM_IDENTITY
    assert set(truth["mutation_truth"]) == {RAF_INHIBITOR, MEK_INHIBITOR}
    labels = first.labels()
    for cell in first.cells:
        for gene in HOTSPOT_GENES:
            assert gene in labels[cell.depmap_id]
    assert first.observations
    assert all(0.0 < item.response < 1.0 for item in first.observations)
    assert all(item.raw_auc == item.response for item in first.observations)


# ---------------------------------------------------------------------------
# Response transforms


def test_response_transforms() -> None:
    assert stage_n._apply_transform(stage_n.TRANSFORM_IDENTITY, 0.25) == 0.25
    assert stage_n._apply_transform(stage_n.TRANSFORM_PRISM, 1.0) == pytest.approx(0.5)
    assert stage_n._inverse_transform(stage_n.TRANSFORM_PRISM, 0.5) == pytest.approx(1.0)
    assert stage_n._inverse_transform(stage_n.TRANSFORM_IDENTITY, 0.25) == 0.25
    raw = 0.12
    assert stage_n._inverse_transform(
        stage_n.TRANSFORM_PRISM, stage_n._apply_transform(stage_n.TRANSFORM_PRISM, raw)
    ) == pytest.approx(raw)
    with pytest.raises(ContractError):
        stage_n._apply_transform("black_box_transform", 0.5)
    with pytest.raises(ContractError):
        stage_n._apply_transform(stage_n.TRANSFORM_PRISM, 0.0)
    with pytest.raises(ContractError):
        stage_n._inverse_transform(stage_n.TRANSFORM_PRISM, 1.0)


# ---------------------------------------------------------------------------
# Declared cell-line-grouped, genotype-stratified split


def test_split_is_grouped_stratified_and_deterministic(
    synthetic_dataset: stage_n.ModelDataset,
) -> None:
    plan = stage_n.group_splits(synthetic_dataset, seed=11, validation_fraction=0.25)
    assert not (plan.train_set & plan.validation_set)
    assert plan.train_set | plan.validation_set == set(synthetic_dataset.cell_line_ids)
    assert plan.validation_fraction == 0.25
    assert plan.strategy == stage_n.SPLIT_STRATEGY
    expected = {}
    for cell in synthetic_dataset.cells:
        expected[stage_n.genotype_key(cell)] = expected.get(
            stage_n.genotype_key(cell), 0
        ) + 1
    for allocation in plan.allocations:
        assert allocation.n_cells == expected[allocation.key]
        if allocation.n_cells == 1:
            assert allocation.n_validation == 0
        else:
            assert allocation.n_validation == max(
                1, min(round(0.25 * allocation.n_cells), allocation.n_cells - 1)
            )
    assert plan.digest == stage_n.group_splits(
        synthetic_dataset, seed=11, validation_fraction=0.25
    ).digest
    other = stage_n.group_splits(synthetic_dataset, seed=12, validation_fraction=0.25)
    assert other.digest != plan.digest
    assert plan.validation_cell_lines == tuple(sorted(plan.validation_cell_lines))
    # every drug row of a held-out cell line is held out (grouped split)
    train_pairs = {
        (item.depmap_id, item.broad_id)
        for item in synthetic_dataset.observations
        if item.depmap_id in plan.train_set
    }
    validation_pairs = {
        (item.depmap_id, item.broad_id)
        for item in synthetic_dataset.observations
        if item.depmap_id in plan.validation_set
    }
    assert not (train_pairs & validation_pairs)
    assert len(validation_pairs) == len(plan.validation_cell_lines) * len(
        synthetic_dataset.drugs
    )


def test_split_rejects_single_cell_dataset() -> None:
    expression = {gene: 1.0 for gene in EXPRESSION_GENES}
    cell = stage_n.CellLineInputs(
        profile=CellLineProfile(
            depmap_id="ACH-100001", ccle_name="SYN_ONE", tissue="synthetic",
            lineage="synthetic",
        ),
        hotspot_variants={},
        expression_log2=expression,
    )
    drug = stage_n.ModelDrug(
        broad_id="BRD-TINY0001-001-01-1", name="syn-one", classes=(RAF_INHIBITOR,)
    )
    observation = stage_n.CellDrugObservation(
        depmap_id="ACH-100001", broad_id=drug.broad_id, response=0.5,
        raw_auc=0.5, n_screen_rows=1, screen_ids=("SYN",),
    )
    dataset = stage_n.build_model_dataset(
        (cell,), (drug,), (observation,),
        transform=stage_n.TRANSFORM_IDENTITY,
        source_kind=stage_n.SOURCE_SYNTHETIC_GENERATED,
    )
    with pytest.raises(ContractError):
        stage_n.group_splits(dataset)


# ---------------------------------------------------------------------------
# Closed-form fit: recovery, gauges, determinism and leakage


def test_fit_recovers_shared_truth() -> None:
    dataset = stage_n.simulate_synthetic_dataset(
        stage_n.SyntheticConfig(class_specific_truth=False)
    )
    plan = stage_n.group_splits(dataset, seed=FAST_CONFIG.seed)
    fit = stage_n.fit_mechanistic_model(dataset, plan, "shared", config=FAST_CONFIG)
    assert fit.status == stage_n.FIT_OK
    assert fit.rank == fit.n_parameters
    truth = dataset.source_summary["synthetic_truth"]["mutation_truth"]
    activity = fit.activity["shared"]
    for gene in HOTSPOT_GENES:
        name = MUTATION_COEFFICIENT_PARAMETERS[gene]
        assert activity[name] == pytest.approx(truth[gene], abs=0.15)
        assert activity[name] < 0.0  # lower response for mutant cell lines


def test_class_specific_fit_recovers_class_truth() -> None:
    dataset = stage_n.simulate_synthetic_dataset()
    plan = stage_n.group_splits(dataset, seed=FAST_CONFIG.seed)
    fit = stage_n.fit_mechanistic_model(
        dataset, plan, "class_specific", config=FAST_CONFIG
    )
    assert fit.status == stage_n.FIT_OK
    assert set(fit.groups) == {RAF_INHIBITOR, MEK_INHIBITOR}
    truth = dataset.source_summary["synthetic_truth"]["mutation_truth"]
    for group in fit.groups:
        for gene in HOTSPOT_GENES:
            name = MUTATION_COEFFICIENT_PARAMETERS[gene]
            assert fit.activity[group][name] == pytest.approx(
                truth[group][gene], abs=0.15
            )


def test_fit_declares_gauges_and_no_per_cell_parameters(
    synthetic_dataset: stage_n.ModelDataset,
) -> None:
    plan = stage_n.group_splits(synthetic_dataset, seed=FAST_CONFIG.seed)
    fit = stage_n.fit_mechanistic_model(
        synthetic_dataset, plan, "class_specific", config=FAST_CONFIG
    )
    assert fit.status == stage_n.FIT_OK
    for group in fit.groups:
        assert fit.activity[group]["b_intercept"] == 0.0
        assert fit.activity[group]["b_BRAF_z"] == 0.0
    assert [drug.drug_offset_a for drug in fit.drugs] == [0.0] * len(fit.drugs)
    assert fit.n_activity_parameters == 9 * len(fit.groups)
    assert fit.n_drug_parameters == len(synthetic_dataset.drugs)
    assert fit.n_parameters == fit.n_activity_parameters + fit.n_drug_parameters
    assert "b_intercept" in fit.gauge
    assert "a_d - logK_d" in fit.gauge["identifiable_drug_combination"]
    assert all(
        drug.drug_log_potency == pytest.approx(-drug.drug_logit_intercept)
        for drug in fit.drugs
    )
    assert all(drug.n_train_observations > 0 for drug in fit.drugs)
    # every fitted drug parameter is keyed by drug, never by a cell line
    assert set(fit.drug_groups) == set(synthetic_dataset.drug_ids)
    for name in fit.feature_names:
        assert name in fit.activity[fit.groups[0]]
    assert fit.feature_names[0] == "b_BRAF_mut"
    assert "b_BRAF_z" not in fit.feature_names


def test_fit_is_deterministic(synthetic_dataset: stage_n.ModelDataset) -> None:
    plan = stage_n.group_splits(synthetic_dataset, seed=FAST_CONFIG.seed)
    first = stage_n.fit_mechanistic_model(
        synthetic_dataset, plan, "shared", config=FAST_CONFIG
    )
    second = stage_n.fit_mechanistic_model(
        synthetic_dataset, plan, "shared", config=FAST_CONFIG
    )
    assert first.digest == second.digest
    assert first.to_dict() == second.to_dict()


def test_fit_does_not_leak_validation_responses(
    synthetic_dataset: stage_n.ModelDataset,
) -> None:
    plan = stage_n.group_splits(synthetic_dataset, seed=FAST_CONFIG.seed)
    validation = plan.validation_set

    def flip(observation: stage_n.CellDrugObservation) -> stage_n.CellDrugObservation:
        if observation.depmap_id not in validation:
            return observation
        flipped = 1.0 - observation.response
        return replace(observation, response=flipped, raw_auc=flipped)

    tampered = stage_n.build_model_dataset(
        synthetic_dataset.cells,
        synthetic_dataset.drugs,
        tuple(flip(item) for item in synthetic_dataset.observations),
        transform=synthetic_dataset.transform,
        source_kind=synthetic_dataset.source_kind,
        source_summary=dict(synthetic_dataset.source_summary),
    )
    first = stage_n.fit_mechanistic_model(
        synthetic_dataset, plan, "shared", config=FAST_CONFIG
    )
    second = stage_n.fit_mechanistic_model(
        tampered, plan, "shared", config=FAST_CONFIG
    )
    assert first.status == second.status == stage_n.FIT_OK
    assert dict(first.activity["shared"]) == dict(second.activity["shared"])
    assert [drug.drug_log_potency for drug in first.drugs] == [
        drug.drug_log_potency for drug in second.drugs
    ]


def test_fold_zscores_use_training_cells_only(
    synthetic_dataset: stage_n.ModelDataset,
) -> None:
    plan = stage_n.group_splits(synthetic_dataset, seed=FAST_CONFIG.seed)
    fold = stage_n.fit_fold_features(synthetic_dataset, plan)
    train = plan.train_set
    for gene in EXPRESSION_GENES:
        values = [
            float(cell.expression_log2[gene])
            for cell in synthetic_dataset.cells
            if cell.depmap_id in train and cell.expression_log2[gene] is not None
        ]
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        expected_std = math.sqrt(variance)
        assert fold.zscore_mean[gene] == pytest.approx(mean, abs=1e-12)
        if expected_std == 0.0:
            assert gene in fold.imputed_genes
        else:
            assert fold.zscore_std[gene] == pytest.approx(expected_std, abs=1e-12)
            assert gene not in fold.imputed_genes
    # A validation-only expression change cannot alter the fold statistics.
    tampered_cells = tuple(
        stage_n.CellLineInputs(
            profile=cell.profile,
            hotspot_variants=dict(cell.hotspot_variants),
            expression_log2={
                gene: (
                    float(value) + 5.0
                    if value is not None and cell.depmap_id in plan.validation_set
                    else value
                )
                for gene, value in cell.expression_log2.items()
            },
        )
        for cell in synthetic_dataset.cells
    )
    tampered = stage_n.build_model_dataset(
        tampered_cells,
        synthetic_dataset.drugs,
        synthetic_dataset.observations,
        transform=synthetic_dataset.transform,
        source_kind=synthetic_dataset.source_kind,
        source_summary=dict(synthetic_dataset.source_summary),
    )
    other = stage_n.fit_fold_features(tampered, plan)
    assert dict(fold.zscore_mean) == dict(other.zscore_mean)
    assert dict(fold.zscore_std) == dict(other.zscore_std)
    assert fold.train_cell_lines == other.train_cell_lines
    assert fold.validation_cell_lines == other.validation_cell_lines


def test_unfit_refuses_to_predict(fixture_dataset: stage_n.ModelDataset) -> None:
    plan = stage_n.group_splits(fixture_dataset, seed=FAST_CONFIG.seed)
    fit = stage_n.fit_mechanistic_model(fixture_dataset, plan, "shared",
                                        config=FAST_CONFIG)
    assert fit.status == stage_n.FIT_RANK_DEFICIENT
    assert fit.reasons == ("design_matrix_rank_deficient",)
    with pytest.raises(ContractError):
        stage_n.predict_dataset(fixture_dataset, fit, plan)


def test_insufficient_data_refusal() -> None:
    expression = {
        gene: 1.0 for gene in
        ("EGFR", "BRAF", "RAF1", "MAP2K1", "MAPK1", "MAPK3", "DUSP6")
    }
    cells = tuple(
        stage_n.CellLineInputs(
            profile=CellLineProfile(
                depmap_id=f"ACH-1000{index:02d}",
                ccle_name=f"SYN_{index}",
                tissue="synthetic",
                lineage="synthetic",
            ),
            hotspot_variants={},
            expression_log2=expression,
        )
        for index in range(4)
    )
    drug = stage_n.ModelDrug(
        broad_id="BRD-TINY0001-001-01-1", name="syn-one", classes=(RAF_INHIBITOR,)
    )
    observations = tuple(
        stage_n.CellDrugObservation(
            depmap_id=cell.depmap_id,
            broad_id=drug.broad_id,
            response=0.5 + 0.01 * index,
            raw_auc=0.5 + 0.01 * index,
            n_screen_rows=1,
            screen_ids=("SYN",),
        )
        for index, cell in enumerate(cells)
    )
    dataset = stage_n.build_model_dataset(
        cells, (drug,), observations,
        transform=stage_n.TRANSFORM_IDENTITY,
        source_kind=stage_n.SOURCE_SYNTHETIC_GENERATED,
    )
    plan = stage_n.group_splits(dataset)
    fit = stage_n.fit_mechanistic_model(dataset, plan, "shared", config=FAST_CONFIG)
    assert fit.status == stage_n.FIT_INSUFFICIENT_DATA
    assert fit.reasons == ("training_observations_below_parameter_count",)


# ---------------------------------------------------------------------------
# Baselines, evaluation and the NO_IMPROVEMENT stop condition


def test_evaluation_beats_declared_baselines(
    synthetic_pipeline: stage_n.ModelReport,
) -> None:
    report = synthetic_pipeline
    evaluation = report.selected.evaluation
    assert evaluation is not None
    assert evaluation.status == stage_n.IMPROVEMENT
    assert evaluation.beats_per_drug_baseline is True
    assert evaluation.model.rmse < evaluation.baseline_per_drug.rmse
    assert evaluation.model.rmse < evaluation.baseline_global.rmse
    assert evaluation.delta_per_drug_rmse is not None
    assert evaluation.delta_per_drug_rmse < 0.0
    assert evaluation.model.n == evaluation.baseline_per_drug.n
    assert evaluation.model.n_cells == len(report.split.validation_cell_lines)
    assert evaluation.model.raw_rmse == pytest.approx(evaluation.model.rmse)
    assert set(evaluation.by_class) == {RAF_INHIBITOR, MEK_INHIBITOR}
    assert evaluation.per_drug
    assert all(item.n > 0 for item in evaluation.per_drug)
    assert evaluation.model.rmse_ci is not None
    assert evaluation.model.spearman_ci is not None


def test_no_improvement_is_reported_not_hidden(
    synthetic_dataset: stage_n.ModelDataset,
) -> None:
    control = stage_n._permuted_response_dataset(synthetic_dataset, 424242)
    plan = stage_n.group_splits(control, seed=FAST_CONFIG.seed)
    fit = stage_n.fit_mechanistic_model(control, plan, "shared", config=FAST_CONFIG)
    predictions = stage_n.predict_dataset(control, fit, plan)
    evaluation = stage_n.evaluate_predictions(
        predictions, control, fit, config=FAST_CONFIG
    )
    assert evaluation.status == stage_n.NO_IMPROVEMENT
    assert evaluation.beats_per_drug_baseline is False
    assert "does_not_beat_per_drug_mean_baseline" in evaluation.reasons


def test_variant_comparison_selects_by_held_out_rmse(
    synthetic_pipeline: stage_n.ModelReport,
) -> None:
    report = synthetic_pipeline
    assert [item.variant.name for item in report.variants] == [
        "shared", "class_specific"
    ]
    shared = report.variants[0]
    class_specific = report.variants[1]
    assert shared.fit.status == class_specific.fit.status == stage_n.FIT_OK
    assert class_specific.evaluation.model.rmse < shared.evaluation.model.rmse
    assert report.selected_variant == "class_specific"
    assert report.selected.variant.name == report.selected_variant
    assert "lowest held-out response-scale RMSE" in report.selection_rule
    assert report.claims == report.selected.claims


# ---------------------------------------------------------------------------
# Frozen claims


def test_claims_supported_on_declared_truth(
    synthetic_pipeline: stage_n.ModelReport,
) -> None:
    claims = {claim.claim_id: claim for claim in synthetic_pipeline.claims}
    assert set(claims) == {"N-C01", "N-C02", "N-C03"}
    for claim in claims.values():
        assert claim.status == stage_n.SUPPORTED
        assert "observed_and_predicted_effect_established" in claim.reasons
        assert claim.observed_ci is not None and claim.observed_ci[1] < 0.0
        assert claim.predicted_ci is not None and claim.predicted_ci[1] < 0.0
        assert claim.observed_diff is not None and claim.observed_diff < 0.0
        assert claim.predicted_diff is not None and claim.predicted_diff < 0.0
        assert claim.n_mutant_cells >= FAST_CONFIG.min_group_cells
        assert claim.n_wild_type_cells >= FAST_CONFIG.min_group_cells
        assert claim.bootstrap_replicates == FAST_CONFIG.n_bootstrap
    assert claims["N-C01"].drug_classes == (RAF_INHIBITOR, MEK_INHIBITOR)
    assert claims["N-C02"].drug_classes == (MEK_INHIBITOR,)
    assert claims["N-C03"].drug_classes == (MEK_INHIBITOR,)


def test_claim_bootstrap_is_deterministic(
    synthetic_dataset: stage_n.ModelDataset,
) -> None:
    plan = stage_n.group_splits(synthetic_dataset, seed=FAST_CONFIG.seed)
    fit = stage_n.fit_mechanistic_model(synthetic_dataset, plan, "shared",
                                        config=FAST_CONFIG)
    predictions = stage_n.predict_dataset(synthetic_dataset, fit, plan)
    first = stage_n.evaluate_claims(predictions, synthetic_dataset, fit,
                                   config=FAST_CONFIG)
    second = stage_n.evaluate_claims(predictions, synthetic_dataset, fit,
                                    config=FAST_CONFIG)
    assert first == second
    assert [claim.digest for claim in first] == [claim.digest for claim in second]


def test_claims_are_not_testable_without_adjudicated_drugs(
    synthetic_dataset: stage_n.ModelDataset,
) -> None:
    mek_ids = {
        drug.broad_id for drug in synthetic_dataset.drugs
        if MEK_INHIBITOR in drug.classes
    }
    drugs = tuple(
        drug for drug in synthetic_dataset.drugs if drug.broad_id not in mek_ids
    )
    observations = tuple(
        item for item in synthetic_dataset.observations
        if item.broad_id not in mek_ids
    )
    dataset = stage_n.build_model_dataset(
        synthetic_dataset.cells, drugs, observations,
        transform=synthetic_dataset.transform,
        source_kind=synthetic_dataset.source_kind,
        source_summary=dict(synthetic_dataset.source_summary),
    )
    report = stage_n.run_model_pipeline(dataset, config=FAST_CONFIG,
                                        include_negative_controls=False)
    claims = {claim.claim_id: claim for claim in report.claims}
    assert claims["N-C02"].status == stage_n.NOT_TESTABLE
    assert claims["N-C02"].reasons == ("no_adjudicated_module_drug",)
    assert claims["N-C03"].status == stage_n.NOT_TESTABLE
    assert report.readiness.claims_adjudicated is True


def test_fixture_pipeline_refuses_unfitted_claims(
    fixture_pipeline: stage_n.ModelReport,
) -> None:
    report = fixture_pipeline
    assert report.readiness.prediction_ready is False
    assert all(
        item.fit.status == stage_n.FIT_RANK_DEFICIENT for item in report.variants
    )
    for claim in report.claims:
        assert claim.status == stage_n.NOT_TESTABLE
        assert claim.reasons == ("fit_refused",)
        assert claim.observed_ci is None


def test_unadjudicated_drug_is_surfaced_in_claim(
    fixture_pipeline: stage_n.ModelReport,
) -> None:
    claims = {claim.claim_id: claim for claim in fixture_pipeline.claims}
    assert "BRD-K00000011-001-01-1" in claims["N-C02"].unadjudicated_module_drugs
    assert fixture_pipeline.unadjudicated[0].reasons == ("no_dose_response_data",)


# ---------------------------------------------------------------------------
# Negative controls


def test_negative_controls_never_support_a_claim(
    synthetic_pipeline: stage_n.ModelReport,
) -> None:
    controls = synthetic_pipeline.negative_controls
    assert controls.passed is True
    assert {case.control_id for case in controls.cases} == {
        "shuffled_response_labels",
        "shuffled_mutation_labels",
        "random_pathway_features",
    }
    for case in controls.cases:
        assert case.passed is True
        assert case.supported_claim_ids == ()
        assert all(
            claim.status != stage_n.SUPPORTED for claim in case.claims
        )
        assert case.dataset_digest != synthetic_pipeline.dataset_digest
        assert case.fit_status == stage_n.FIT_OK
    assert controls.policy["false_support_tolerance"] == 0
    assert controls.to_dict()["passed"] is True


# ---------------------------------------------------------------------------
# Frozen report, digests and boundaries


def test_report_is_frozen_serialisable_and_path_free(
    synthetic_pipeline: stage_n.ModelReport,
) -> None:
    report = synthetic_pipeline
    payload = report.to_dict()
    encoded = json.dumps(payload, sort_keys=True)
    body = dict(payload)
    digest = body.pop("digest")
    assert stage_n.stable_digest(body) == digest
    for marker in ("/Users/", "\\\\Users", "tests/fixtures", "file://",
                   "http://", "https://"):
        assert marker not in encoded
    readiness = report.readiness
    assert readiness.prediction_ready is True
    assert readiness.mechanism_claim_ready is False
    assert readiness.causal_claim_ready is False
    assert readiness.absolute_claim_ready is False
    assert readiness.time_resolved_claim_ready is False
    assert readiness.network_used is False
    assert readiness.synthetic_only is True
    assert readiness.real_data is False
    assert readiness.per_cell_parameters is False
    assert readiness.black_box is False
    assert report.policy["network_used"] is False
    assert report.policy["train_fold_zscore_only"] is True
    assert report.policy["no_per_cell_parameters"] is True
    assert report.policy["aggregation_policy"] == (
        "median_over_passed_str_profiling_rows"
    )
    assert report.model_id == stage_n.MODEL_ID
    assert report.transform == stage_n.TRANSFORM_IDENTITY
    assert report.digest == stage_n.run_model_pipeline(
        stage_n.simulate_synthetic_dataset(), config=FAST_CONFIG
    ).digest


def test_no_network_imports_in_module() -> None:
    source = Path(stage_n.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert not imported & set(stage_n.FORBIDDEN_NETWORK_MODULES)
    assert "socket" not in imported
    assert "requests" not in imported
    assert stage_n.FORBIDDEN_CLAIMS
    assert "per_cell_parameters" in stage_n.FORBIDDEN_CLAIMS


# ---------------------------------------------------------------------------
# Real local-data boundary (no pipeline run; the loader is offline-only)


def test_real_loader_refuses_network_and_repository_paths() -> None:
    with pytest.raises(ContractError):
        stage_n.load_real_dataset("https://example.org/stage_n")
    with pytest.raises(ContractError):
        stage_n.load_real_dataset(REPO_ROOT)
    with pytest.raises(ContractError):
        stage_n.load_real_dataset("/tmp/definitely-missing-stage-n-data")


@pytest.mark.skipif(
    not (REAL_DATA_ROOT / "prism").is_dir()
    or not (REAL_DATA_ROOT / "depmap").is_dir(),
    reason="local-only PRISM/DepMap data is absent",
)
def test_real_local_dataset_loader() -> None:
    dataset = stage_n.load_real_dataset(REAL_DATA_ROOT)
    assert dataset.source_kind == stage_n.SOURCE_REAL_LOCAL
    assert dataset.transform == stage_n.TRANSFORM_PRISM
    assert len(dataset.drugs) > 20
    assert len(dataset.cells) > 300
    assert len(dataset.observations) > 5000
    assert dataset.source_summary["real_data"] is True
    assert dataset.source_summary["network_used"] is False
    assert dataset.source_summary["local_only"] is True
    assert all(
        stage_n._apply_transform(stage_n.TRANSFORM_PRISM, item.raw_auc)
        == pytest.approx(item.response)
        for item in dataset.observations
    )
    assert dataset.source_summary["depmap_hotspot_cell_counts"]["BRAF"] > 0
    assert dataset.source_summary["prism_dose_response_rows_total"] > 600000
