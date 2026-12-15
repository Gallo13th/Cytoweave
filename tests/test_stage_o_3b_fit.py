"""Tests for the Stage O-3b-3 two-arm node-level ERK amplitude fit.

The tests pin the properties ``docs/design/stage-o-3b-amplitude-revision.md``
§1, §1.2 and §4 require from O-3b-3:

* the fit consumes the O-3b-1 contract (frozen split/candidates/anchors/masks)
  and the O-3b-2 node-level ERK solver, fits on the revision *fit* cells only
  and never opens a sealed-side response;
* the two arms differ only in ``e_j`` (arm A historical complete inhibition,
  arm B anchor-pinned effective maximum inhibition); the cell-input mapping,
  ``BRAF`` expression coefficient exactly zero and ``h = 1`` are fixed and
  identical in both arms, and there is no per-cell or per-drug intercept;
* the weighted Huber objective is used on training, the reported data
  information matrix excludes the ridge rows, several deterministic starts are
  compared on cost/parameters/predictions, and the Huber profile uses the same
  Huber negative log-likelihood for its threshold (no O-3 Huber-vs-SSE mixture);
* the cell-block bootstrap resamples whole cell lines and refits;
* boundary, rank, no-plateau and open-profile fits are refused instead of
  silently published, and the low-dose counterexample refuses;
* the synthetic truth is recovered within declared tolerances and the sealed
  holdout never changes the training fit;
* no network module is imported.
"""

from __future__ import annotations

import ast
from dataclasses import FrozenInstanceError, replace
import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import chi2

import cytoweave.stage_o_3b_contract as contract_module
import cytoweave.stage_o_3b_fit as module
from cytoweave import stage_o_data as data
from cytoweave import stage_o_dose as dose_module
from cytoweave.errors import ContractError


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "src" / "cytoweave" / "stage_o_3b_fit.py"
FIXTURE_ROOT = ROOT / "tests" / "fixtures" / "stage_o_data"
FORBIDDEN_NETWORK_MODULES = frozenset(
    {"aiohttp", "ftplib", "http", "httpx", "requests", "socket", "smtplib", "ssl", "urllib"}
)
FAST_CONFIG = module.FitConfig(profile_grid=0, n_starts=2)
PROFILE_CONFIG = module.FitConfig(profile_grid=3, n_starts=2)


@pytest.fixture(scope="module")
def study() -> module.SyntheticStudy:
    return module.simulate_synthetic_study()


@pytest.fixture(scope="module")
def dataset(study: module.SyntheticStudy) -> module.FitDataset:
    return module.build_fit_dataset(
        study.dataset,
        panel=study.panel,
        snapshot_digest=study.contract.data.digest,
        contract=study.contract,
        config=FAST_CONFIG,
    )


@pytest.fixture(scope="module")
def two_arm(dataset: module.FitDataset) -> module.TwoArmFit:
    return module.fit_two_arms(dataset, config=FAST_CONFIG)


@pytest.fixture(scope="module")
def arm_b_profile(dataset: module.FitDataset) -> module.ArmFit:
    return module.fit_arm(dataset, "B", config=PROFILE_CONFIG)


# ---------------------------------------------------------------------------
# Determinism and synthetic study


def test_module_imports_no_network() -> None:
    tree = ast.parse(MODULE_PATH.read_text())
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported.isdisjoint(FORBIDDEN_NETWORK_MODULES)


def test_synthetic_study_is_deterministic() -> None:
    first = module.simulate_synthetic_study()
    second = module.simulate_synthetic_study()
    assert first.digest == second.digest
    assert first.dataset.digest == second.dataset.digest
    assert first.contract.digest == second.contract.digest
    changed = module.simulate_synthetic_study(module.SyntheticSpec(seed=7))
    assert changed.digest != first.digest


def test_synthetic_study_is_offline_and_synthetic(study: module.SyntheticStudy) -> None:
    assert study.synthetic_only is True
    assert study.network_used is False
    assert study.dataset.provenance.real_data is False
    assert study.contract.profile == contract_module.PROFILE_SYNTHETIC
    assert study.contract.split.outer_sealed_used is False
    assert study.contract.split.historical_exposure.virgin_claim_allowed is False


def test_synthetic_truth_generates_the_declared_model(
    study: module.SyntheticStudy, dataset: module.FitDataset
) -> None:
    context = module._build_context(
        dataset.features, dataset.train, dataset.drugs, arm_id="B", config=FAST_CONFIG
    )
    truth = study.truth
    values = np.asarray(
        [truth.g_p, truth.feedback_gain]
        + [truth.log10_potency[compound] for compound in context.drug_ids],
        dtype=np.float64,
    )
    residuals = context.residuals(values)
    assert abs(float(residuals.mean())) < 0.02
    assert 0.5 * study.spec.noise_sigma <= float(residuals.std()) <= 1.6 * study.spec.noise_sigma


# ---------------------------------------------------------------------------
# Contract consumption and split discipline


def test_fit_dataset_consumes_the_frozen_contract(
    study: module.SyntheticStudy, dataset: module.FitDataset
) -> None:
    assert dataset.dataset_digest == study.dataset.digest
    assert dataset.split_digest == study.contract.split.digest
    assert dataset.candidate_window_digest == study.contract.candidates.digest
    assert dataset.anchor_table_digest == study.contract.anchors.digest
    assert dataset.arms_digest == study.contract.arms.digest
    assert dataset.admission_status == module.STATUS_READY
    assert dataset.arm_b_testable is True
    assert dataset.historyal_arm_a_only is False
    fit_cells = set(study.contract.split.revision_fit_cell_ids)
    sealed_cells = set(study.contract.split.revision_sealed_cell_ids)
    assert set(dataset.train.cell_ids) <= fit_cells
    assert set(dataset.holdout.cell_ids) <= sealed_cells
    assert not (set(dataset.train.cell_ids) & sealed_cells)
    assert dataset.coverage["fold_scope"]["outer_sealed_used"] is False


def test_fit_dataset_has_one_curve_per_cell_drug(dataset: module.FitDataset) -> None:
    by_curve: dict[tuple[str, str], float] = {}
    doses_per_curve: dict[tuple[str, str], int] = {}
    for cell, compound, weight in zip(
        dataset.train.cell_ids, dataset.train.compound_ids, dataset.train.weights
    ):
        key = (cell, compound)
        by_curve[key] = by_curve.get(key, 0.0) + float(weight)
        doses_per_curve[key] = doses_per_curve.get(key, 0) + 1
    n_curves = len(by_curve)
    for value in by_curve.values():
        assert value == pytest.approx(1.0 / n_curves)
    assert float(dataset.train.weights.sum()) == pytest.approx(1.0)
    # Equal weight within a curve: every observation of one curve has 1/(n_curves*n_doses).
    by_observation = zip(
        dataset.train.cell_ids, dataset.train.compound_ids, dataset.train.weights
    )
    for cell, compound, weight in by_observation:
        key = (cell, compound)
        assert float(weight) == pytest.approx(1.0 / (n_curves * doses_per_curve[key]))


def test_changing_holdout_values_never_changes_the_training_fit(
    study: module.SyntheticStudy, dataset: module.FitDataset, two_arm: module.TwoArmFit
) -> None:
    table = study.dataset.table
    values = table.values.copy()
    sealed = set(study.contract.split.revision_sealed_cell_ids)
    for row, cell_id in enumerate(table.cell_ids):
        if cell_id in sealed:
            values[row, :] = values[row, :] * 3.0 + 1.5
    modified = data.StageODataset(
        schema=study.dataset.schema,
        snapshot_id=study.dataset.snapshot_id,
        provenance=study.dataset.provenance,
        cells=study.dataset.cells,
        compounds=study.dataset.compounds,
        table=data.ResponseLongTable(
            schema=data.LONG_TABLE_SCHEMA,
            cell_ids=table.cell_ids,
            conditions=table.conditions,
            values=values,
        ),
        splits=study.dataset.splits,
        audit=dict(study.dataset.audit),
    )
    snapshot = contract_module.freeze_data_snapshot(
        FIXTURE_ROOT,
        profile=contract_module.PROFILE_SYNTHETIC,
        dataset_digest=modified.digest,
    )
    contract = contract_module.build_contract_from_dataset(
        modified,
        profile=contract_module.PROFILE_SYNTHETIC,
        snapshot=snapshot,
        anchors=study.anchors,
        potency_reference={
            drug.compound_id: study.spec.potency_reference_uM
            for drug in study.spec.drugs
            if drug.compound_id in set(modified.splits.drug.train_compounds)
        },
        thresholds=study.contract.thresholds,
        seed=study.spec.seed,
        inner_fraction=FAST_CONFIG.inner_fraction,
        development_inner_fraction=FAST_CONFIG.development_inner_fraction,
    )
    assert contract.split.revision_fit_cell_ids == study.contract.split.revision_fit_cell_ids
    rebuilt = module.build_fit_dataset(
        modified,
        panel=study.panel,
        snapshot_digest=snapshot.digest,
        contract=contract,
        config=FAST_CONFIG,
    )
    refit = module.fit_arm(rebuilt, "B", config=FAST_CONFIG)
    assert refit.status == module.STATUS_READY
    assert refit.parameters.digest == two_arm.arm_b.parameters.digest
    assert refit.diagnostics.cost_sum == pytest.approx(
        two_arm.arm_b.diagnostics.cost_sum
    )
    assert rebuilt.holdout.digest != dataset.holdout.digest


# ---------------------------------------------------------------------------
# Two-arm semantics and synthetic recovery


def test_arm_a_is_the_historical_complete_inhibition_arm(
    dataset: module.FitDataset, two_arm: module.TwoArmFit
) -> None:
    arm_a = two_arm.arm_a
    assert arm_a.status == module.STATUS_READY
    assert arm_a.parameters.arm_id == "A"
    assert set(arm_a.parameters.e_max.values()) == {1.0}
    specs = module.build_parameter_specs(dataset.drugs, arm_id="A", config=FAST_CONFIG)
    e_specs = [spec for spec in specs if spec.owner == "e_j"]
    assert e_specs and all(spec.fixed_value == 1.0 for spec in e_specs)


def test_arm_b_is_anchor_pinned(
    study: module.SyntheticStudy, dataset: module.FitDataset, two_arm: module.TwoArmFit
) -> None:
    arm_b = two_arm.arm_b
    assert arm_b is not None and arm_b.status == module.STATUS_READY
    assert arm_b.parameters.arm_id == "B"
    for drug in dataset.drugs:
        assert drug.e_max_b is not None
        assert arm_b.parameters.e_max[drug.compound_id] == pytest.approx(
            study.truth.e_max[drug.compound_id]
        )
        assert drug.e_max_b == pytest.approx(study.truth.e_max[drug.compound_id])


def test_arm_b_recovers_the_synthetic_truth(
    study: module.SyntheticStudy, two_arm: module.TwoArmFit
) -> None:
    truth = study.truth
    fitted = two_arm.arm_b.parameters
    assert fitted.g_p == pytest.approx(truth.g_p, rel=0.05)
    assert fitted.feedback_gain == pytest.approx(truth.feedback_gain, abs=0.05)
    for compound_id, value in truth.log10_potency.items():
        if compound_id in fitted.log10_potency:
            assert fitted.log10_potency[compound_id] == pytest.approx(value, abs=0.1)


def test_arm_a_pays_for_the_complete_inhibition_hypothesis(
    study: module.SyntheticStudy, two_arm: module.TwoArmFit
) -> None:
    truth = study.truth
    arm_a = two_arm.arm_a
    arm_b = two_arm.arm_b
    assert arm_a.diagnostics.cost_sum > arm_b.diagnostics.cost_sum
    # Arm A over-suppresses and has to lower its read-out amplitude to compensate.
    assert arm_a.parameters.g_p < truth.g_p
    assert arm_b.parameters.g_p > arm_a.parameters.g_p


def test_two_arm_status_and_shared_alignment(dataset: module.FitDataset, two_arm: module.TwoArmFit) -> None:
    assert two_arm.status == module.STATUS_READY
    assert two_arm.reasons == ()
    assert two_arm.arm_b_testable is True
    assert two_arm.contract_alignment["loss"] == module.LOSS_ID
    assert two_arm.contract_alignment["aggregation"] == module.AGGREGATION_ID
    assert two_arm.contract_alignment["contract_hash"] == dataset.arms.digest


def test_fit_is_deterministic(dataset: module.FitDataset) -> None:
    first = module.fit_arm(dataset, "B", config=FAST_CONFIG)
    second = module.fit_arm(dataset, "B", config=FAST_CONFIG)
    assert first.digest == second.digest
    assert first.parameters.digest == second.parameters.digest


# ---------------------------------------------------------------------------
# Multi-start, Jacobian and diagnostics


def test_multistart_compares_cost_parameters_and_predictions(two_arm: module.TwoArmFit) -> None:
    diagnostics = two_arm.arm_b.diagnostics
    assert diagnostics.converged is True
    assert diagnostics.cost_consistent is True
    assert diagnostics.prediction_consistent is True
    assert len(diagnostics.start_costs) == FAST_CONFIG.n_starts
    assert diagnostics.selected_start == int(np.argmin(diagnostics.start_costs))
    assert len(diagnostics.parameter_spread) == diagnostics.n_parameters
    assert all(value >= 0.0 for value in diagnostics.parameter_spread.values())


def test_diagnostics_report_a_full_rank_data_jacobian(two_arm: module.TwoArmFit) -> None:
    diagnostics = two_arm.arm_b.diagnostics
    assert diagnostics.jacobian_rank == diagnostics.n_parameters
    assert len(diagnostics.eigenvalues) == diagnostics.n_parameters
    assert math.isfinite(diagnostics.condition_number)
    assert diagnostics.condition_number > 0.0
    assert diagnostics.null_directions == ()
    assert diagnostics.boundary_hits == ()


def test_data_information_matrix_excludes_the_ridge(dataset: module.FitDataset) -> None:
    plain = module.FitConfig(profile_grid=0, n_starts=2, ridge=0.0)
    ridged = module.FitConfig(profile_grid=0, n_starts=2, ridge=1e-2)
    context_plain = module._build_context(
        dataset.features, dataset.train, dataset.drugs, arm_id="B", config=plain
    )
    context_ridged = module._build_context(
        dataset.features, dataset.train, dataset.drugs, arm_id="B", config=ridged
    )
    values = context_plain.initial
    first = module.data_information_matrix(context_plain, values)
    second = module.data_information_matrix(context_ridged, values)
    assert np.array_equal(first, second)
    assert context_plain.ridge != context_ridged.ridge


def test_rank_diagnostics_detect_a_degenerate_information_matrix() -> None:
    singular = np.zeros((6, 6), dtype=np.float64)
    singular[0, 0] = 4.0
    singular[1, 1] = 2.0
    singular[0, 1] = singular[1, 0] = 2.0
    diagnostics = module._rank_diagnostics(
        singular,
        ["g_p", "gamma", "k1", "k2", "k3", "k4"],
        relative_threshold=1e-8,
    )
    assert diagnostics["rank"] < diagnostics["n_parameters"]
    assert diagnostics["null_directions"]


# ---------------------------------------------------------------------------
# Huber objective and Huber-consistent profile threshold


def test_huber_loss_and_weights_are_the_declared_ones() -> None:
    loss = module.huber_loss(np.asarray([0.3, -2.0, 1.0, 0.0]), 0.5)
    assert loss.tolist() == pytest.approx([0.045, 0.875, 0.375, 0.0])
    residuals = np.asarray([0.1, 1.0, -2.0])
    absolute = np.abs(residuals)
    delta = 0.5
    weights = np.ones_like(absolute)
    heavy = absolute > delta
    weights[heavy] = delta / absolute[heavy]
    assert weights.tolist() == pytest.approx([1.0, 0.5, 0.25])


def test_huber_profile_threshold_matches_weighted_least_squares() -> None:
    weights = np.full(16, 1.0 / 16.0)
    residuals = np.linspace(-0.2, 0.2, 16)
    threshold = module.huber_profile_threshold(
        weights, residuals, delta=0.5, quantile=0.95
    )
    expected = float(chi2.ppf(0.95, 1)) * float(
        np.sum(weights**2 * residuals**2) / np.sum(weights)
    )
    assert threshold.threshold == pytest.approx(expected)
    assert threshold.a_sum == pytest.approx(1.0)
    assert threshold.chi2_quantile == pytest.approx(float(chi2.ppf(0.95, 1)))


def test_huber_profile_threshold_inflates_for_heavy_tails() -> None:
    weights = np.full(20, 1.0 / 20.0)
    clean = np.linspace(-0.2, 0.2, 20)
    heavy = clean.copy()
    heavy[-1] = 3.0
    clean_threshold = module.huber_profile_threshold(weights, clean)
    heavy_threshold = module.huber_profile_threshold(weights, heavy)
    assert heavy_threshold.a_sum < clean_threshold.a_sum
    assert heavy_threshold.threshold != clean_threshold.threshold
    assert math.isfinite(heavy_threshold.threshold)


def test_huber_profile_threshold_refuses_bad_input() -> None:
    with pytest.raises(ContractError):
        module.huber_profile_threshold([1.0, -1.0], [0.1, 0.2])
    with pytest.raises(ContractError):
        module.huber_profile_threshold([1.0, 0.0], [0.1, 0.2])
    with pytest.raises(ContractError):
        module.huber_profile_threshold([1.0, 1.0], [np.nan, 0.2])


# ---------------------------------------------------------------------------
# Profile


def test_huber_profile_covers_the_truth_and_is_closed(arm_b_profile: module.ArmFit) -> None:
    assert arm_b_profile.status == module.STATUS_READY
    profiles = {profile.parameter_id: profile for profile in arm_b_profile.profiles}
    assert set(profiles) == set(_estimated_ids(arm_b_profile))
    g_p = profiles["g_p"]
    assert g_p.status in (module.PROFILE_IDENTIFIABLE, module.PROFILE_WEAK)
    assert g_p.lower is not None and g_p.upper is not None
    assert g_p.lower <= g_p.optimum <= g_p.upper
    assert g_p.threshold_detail.delta == PROFILE_CONFIG.huber_delta
    for profile in profiles.values():
        assert profile.threshold > 0.0
        assert profile.points
        assert all(point.deviance >= 0.0 for point in profile.points)


def _estimated_ids(fit: module.ArmFit) -> tuple[str, ...]:
    return tuple(
        ["g_p", "erk_dusp6_feedback_gain"]
        + [module._drug_log_potency_parameter_id(compound_id)
           for compound_id in sorted(fit.parameters.log10_potency)]
    )


def test_profile_of_the_anchor_pinned_potency_is_tight(arm_b_profile: module.ArmFit) -> None:
    profiles = {profile.parameter_id: profile for profile in arm_b_profile.profiles}
    potency = [
        profile
        for parameter_id, profile in profiles.items()
        if parameter_id.startswith("drug_log_potency_")
    ]
    assert potency
    for profile in potency:
        assert profile.lower is not None and profile.upper is not None
        assert (profile.upper - profile.lower) < 0.2


# ---------------------------------------------------------------------------
# Refusals


def _study_and_dataset(**spec_kwargs: object) -> tuple[module.SyntheticStudy, module.FitDataset]:
    spec = module.SyntheticSpec(**spec_kwargs)  # type: ignore[arg-type]
    generated = module.simulate_synthetic_study(spec)
    built = module.build_fit_dataset(
        generated.dataset,
        panel=generated.panel,
        snapshot_digest=generated.contract.data.digest,
        contract=generated.contract,
        config=FAST_CONFIG,
    )
    return generated, built


def test_boundary_hit_is_refused() -> None:
    _, built = _study_and_dataset(g_p_true=25.0)
    fit = module.fit_arm(built, "B", config=module.FitConfig(profile_grid=0, n_starts=2))
    assert fit.status == module.STATUS_REFUSED
    assert "boundary_hit" in fit.reasons
    assert fit.parameters is None
    assert "g_p" in fit.diagnostics.boundary_hits


def test_no_plateau_is_refused() -> None:
    drugs = tuple(
        replace(drug, log10_k_true=2.0) for drug in module.DEFAULT_SYNTHETIC_SPEC.drugs
    )
    _, built = _study_and_dataset(drugs=drugs)
    fit = module.fit_arm(built, "B", config=module.FitConfig(profile_grid=0, n_starts=1))
    assert fit.status == module.STATUS_REFUSED
    assert "no_plateau" in fit.reasons
    assert fit.parameters is None


def test_low_dose_counterexample_is_refused() -> None:
    drugs = tuple(
        replace(drug, log10_k_true=1.0) for drug in module.DEFAULT_SYNTHETIC_SPEC.drugs
    )
    _, built = _study_and_dataset(
        doses_uM=(0.001, 0.002, 0.005, 0.01),
        potency_reference_uM=0.005,
        drugs=drugs,
    )
    assert built.admission_status == module.STATUS_READY
    fit = module.fit_arm(built, "B", config=module.FitConfig(profile_grid=0, n_starts=1))
    assert fit.status == module.STATUS_REFUSED
    assert {"no_plateau", "data_rank_deficient"} & set(fit.reasons)
    assert fit.parameters is None


def test_admission_not_testable_keeps_the_fit_closed(
    study: module.SyntheticStudy,
) -> None:
    strict = contract_module.AdmissionThresholds(
        min_training_cells_per_drug=1000,
        min_holdout_cells=1,
        min_holdout_drugs=1,
        min_holdout_observations=1,
        require_complete_holdout_coverage=False,
    )
    built = module.build_fit_dataset(
        study.dataset,
        panel=study.panel,
        snapshot_digest=study.contract.data.digest,
        contract=study.contract,
        thresholds=strict,
        config=FAST_CONFIG,
    )
    assert built.admission_status == module.STATUS_NOT_TESTABLE
    fit = module.fit_two_arms(built, config=FAST_CONFIG)
    assert fit.status == module.STATUS_NOT_TESTABLE
    assert fit.arm_a.status == module.STATUS_NOT_TESTABLE
    assert fit.arm_a.parameters is None


def test_historical_arm_a_fits_without_an_anchor(study: module.SyntheticStudy) -> None:
    historical = module.build_fit_dataset(
        study.dataset,
        panel=study.panel,
        snapshot_digest=study.contract.data.digest,
        contract=None,
        profile=contract_module.PROFILE_SYNTHETIC,
        config=FAST_CONFIG,
    )
    assert historical.arm_b_testable is False
    assert historical.historyal_arm_a_only is True
    fit = module.fit_two_arms(historical, config=FAST_CONFIG)
    assert fit.status == module.STATUS_NOT_TESTABLE
    assert fit.arm_b is None
    assert fit.arm_a.status == module.STATUS_READY
    assert "arm_b_not_testable_without_anchor" in fit.reasons


def test_fit_arm_refuses_arm_b_when_not_testable(study: module.SyntheticStudy) -> None:
    historical = module.build_fit_dataset(
        study.dataset,
        panel=study.panel,
        snapshot_digest=study.contract.data.digest,
        contract=None,
        profile=contract_module.PROFILE_SYNTHETIC,
        config=FAST_CONFIG,
    )
    fit = module.fit_arm(historical, "B", config=FAST_CONFIG)
    assert fit.status == module.STATUS_NOT_TESTABLE
    assert fit.reasons == ("arm_b_not_testable_without_anchor",)


# ---------------------------------------------------------------------------
# Predictions and the consumed solver


def test_solver_and_vectorised_backends_agree(dataset: module.FitDataset, two_arm: module.TwoArmFit) -> None:
    solved = module.predict_table(dataset, two_arm.arm_b.parameters, dataset.holdout)
    vectorised = module.predict_table(
        dataset, two_arm.arm_b.parameters, dataset.holdout, backend="vectorised"
    )
    assert solved.shape == (dataset.holdout.n_observations,)
    assert float(np.max(np.abs(solved - vectorised))) < 1e-10
    assert np.all(np.isfinite(solved))
    assert np.all(solved <= 0.0)


def test_predict_refuses_unknown_compound(dataset: module.FitDataset, two_arm: module.TwoArmFit) -> None:
    table = dataset.holdout
    broken = dose_module.ObservationTable(
        schema=table.schema,
        cell_ids=table.cell_ids,
        compound_ids=tuple("BRD-K00000000-001-01-1" for _ in table.compound_ids),
        drug_classes=table.drug_classes,
        screen_ids=table.screen_ids,
        doses_uM=table.doses_uM,
        responses=table.responses,
        weights=table.weights,
    )
    with pytest.raises(ContractError):
        module.predict_table(dataset, two_arm.arm_b.parameters, broken)


def test_braf_expression_coefficient_is_exactly_zero(dataset: module.FitDataset) -> None:
    braf_column = module.FEATURE_IDS.index(module.BRAF_EXPRESSION_INPUT_ID)
    activities = module.feature_activity_matrix(
        dataset.features, list(dataset.features.fit_cell_ids)
    )
    assert np.all(activities[:, braf_column] == 0.0)
    cells = list(dataset.features.cells)
    modified = []
    for cell in cells:
        values = list(cell.values)
        values[braf_column] += 5.0
        modified.append(
            dose_module.CellFeatures(
                cell_id=cell.cell_id,
                values=tuple(values),
                missing_inputs=cell.missing_inputs,
                imputed_inputs=cell.imputed_inputs,
            )
        )
    changed = dose_module.FoldFeatures(
        schema=dataset.features.schema,
        feature_specs=dataset.features.feature_specs,
        gene_statistics=dataset.features.gene_statistics,
        fit_cell_ids=dataset.features.fit_cell_ids,
        cells=tuple(modified),
    )
    shifted = module.feature_activity_matrix(changed, list(dataset.features.fit_cell_ids))
    assert np.array_equal(activities, shifted)


def test_fixed_input_mapping_is_identical_across_arms(dataset: module.FitDataset) -> None:
    specs_a = module.build_parameter_specs(dataset.drugs, arm_id="A", config=FAST_CONFIG)
    specs_b = module.build_parameter_specs(dataset.drugs, arm_id="B", config=FAST_CONFIG)
    fixed_a = {
        spec.parameter_id: spec.fixed_value
        for spec in specs_a
        if not spec.estimated and spec.owner != "e_j"
    }
    fixed_b = {
        spec.parameter_id: spec.fixed_value
        for spec in specs_b
        if not spec.estimated and spec.owner != "e_j"
    }
    assert fixed_a == fixed_b
    h = [spec for spec in specs_a if spec.contract_name == "hill_by_class"]
    assert len(h) == 1 and h[0].fixed_value == 1.0


# ---------------------------------------------------------------------------
# Bootstrap


def test_cell_block_bootstrap_is_deterministic(dataset: module.FitDataset, two_arm: module.TwoArmFit) -> None:
    config = module.FitConfig(
        profile_grid=0, n_starts=2, bootstrap_replicates=6, bootstrap_max_nfev=60
    )
    first = module.cell_block_bootstrap(dataset, two_arm.arm_b, config=config)
    second = module.cell_block_bootstrap(dataset, two_arm.arm_b, config=config)
    assert first.digest == second.digest
    assert first.replicates == 6
    assert first.n_failed == 0
    assert len(first.samples) == 6
    assert set(first.means) == set(first.parameter_ids)
    for parameter_id in first.parameter_ids:
        assert first.lower[parameter_id] <= first.upper[parameter_id]


# ---------------------------------------------------------------------------
# Contract alignment and serialisation


def test_contract_parameter_coverage_matches_the_frozen_declaration(
    dataset: module.FitDataset,
) -> None:
    assert module.verify_contract_algorithm_alignment(dataset.arms) == ()
    declared = set(dataset.arms.arms[0].algorithm.estimated_parameters)
    assert declared == set(module.CONTRACT_PARAMETER_COVERAGE)
    assert module.CONTRACT_PARAMETER_COVERAGE["gamma"] == (
        "estimated_erk_dusp6_feedback_gain"
    )
    assert module.CONTRACT_PARAMETER_COVERAGE["hill_by_class"] == (
        "fixed_by_design_at_one"
    )


def test_alignment_detects_contract_drift(dataset: module.FitDataset) -> None:
    arm = dataset.arms.arms[0]
    drifted_algorithm = replace(arm.algorithm, loss="weighted_sse")
    drifted_arm = replace(arm, algorithm=drifted_algorithm)
    drifted_pair = contract_module.ArmPair(
        schema=dataset.arms.schema,
        split_digest=dataset.arms.split_digest,
        arms=(drifted_arm, dataset.arms.arms[1]),
        single_unseal=True,
    )
    violations = module.verify_contract_algorithm_alignment(drifted_pair)
    assert any(value.startswith("loss_A") for value in violations)


def test_serialisation_has_no_local_path(two_arm: module.TwoArmFit) -> None:
    payload = json.dumps(two_arm.to_dict())
    assert "/Users/" not in payload
    assert str(ROOT) not in payload
    assert payload == json.dumps(two_arm.to_dict())


def test_arm_result_is_frozen(study: module.SyntheticStudy) -> None:
    historical = module.build_fit_dataset(
        study.dataset,
        panel=study.panel,
        snapshot_digest=study.contract.data.digest,
        contract=None,
        profile=contract_module.PROFILE_SYNTHETIC,
        config=FAST_CONFIG,
    )
    fit = module.fit_arm(historical, "A", config=FAST_CONFIG)
    assert fit.status == module.STATUS_READY
    with pytest.raises(FrozenInstanceError):
        fit.status = "REFUSED"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Positive fold changes are retained, never sign-excluded


def test_positive_fold_changes_are_retained_in_training() -> None:
    spec = module.SyntheticSpec(
        outlier_fraction=0.05, outlier_shift=2.0, noise_sigma=0.05
    )
    generated = module.simulate_synthetic_study(spec)
    built = module.build_fit_dataset(
        generated.dataset,
        panel=generated.panel,
        snapshot_digest=generated.contract.data.digest,
        contract=generated.contract,
        config=FAST_CONFIG,
    )
    assert np.any(built.train.responses > 0.0)
    assert np.any(built.train.responses < 0.0)
    fit = module.fit_arm(built, "B", config=module.FitConfig(profile_grid=0, n_starts=2))
    assert fit.status == module.STATUS_READY
    assert fit.diagnostics.n_observations == built.train.n_observations


def test_huber_downweights_positive_outliers(
    dataset: module.FitDataset, two_arm: module.TwoArmFit
) -> None:
    context = module._build_context(
        dataset.features, dataset.train, dataset.drugs, arm_id="B", config=FAST_CONFIG
    )
    values = module._pack_parameters(two_arm.arm_b.parameters, context.drug_ids)
    residuals = context.residuals(values)
    weights = context.huber_weights(residuals)
    absolute = np.abs(residuals)
    assert np.allclose(weights[absolute <= FAST_CONFIG.huber_delta], 1.0)
    heavy = absolute > FAST_CONFIG.huber_delta
    if np.any(heavy):
        assert np.all(weights[heavy] < 1.0)
        assert np.allclose(weights[heavy], FAST_CONFIG.huber_delta / absolute[heavy])



@pytest.mark.parametrize("backend", ["solver", "vectorised"])
@pytest.mark.parametrize("log_k", [400., -400.])
def test_predict_rejects_unrepresentable_potency(dataset, two_arm, backend, log_k):
    params = two_arm.arm_a.parameters
    potency = dict(params.log10_potency)
    potency[dataset.holdout.compound_ids[0]] = log_k
    invalid = replace(params, log10_potency=potency)
    with pytest.raises(ContractError) as exc:
        module.predict_table(dataset, invalid, dataset.holdout, backend=backend)
    assert exc.value.report.errors[0].code == "E-NUM-001"
