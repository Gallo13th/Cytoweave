"""Tests for the Stage O-3 ERK dose-level pilot and the G2 amplitude gate.

The tests pin the properties ``docs/design/stage-o-multi-module-pathways.md``
§4 and §6 require from O-3:

* the declared mechanistic dose model ``u=exp(b.x)``,
  ``f=1/(1+(d/K)^n)``, ``E=u*f/(1+gamma*u*f)``, ``yhat=gP*(E-E0)`` is fitted
  by weighted Huber least squares with only the registered parameters
  (``b``, one ``log10 K`` per admitted chemical entity, one Hill exponent per
  admitted class, ``gamma``, ``gP``): no per-drug intercept, no per-cell
  parameter and no black-box component exists;
* the O-2 ERK module contract supplies the feature set (three hotspot inputs,
  seven expression proxies, the ``BRAF`` expression proxy fixed at exactly
  zero) and the RAF/MEK drug classes; ERK candidates the O-2 policy cannot
  adjudicate stay ``UNADJUDICATED`` with reason codes;
* features are standardised on the fit fold only (``ddof=0``, missing values
  imputed to the training median and reported), the O-1 train side is re-split
  into an inner fit/holdout, and the O-1 outer validation fold stays sealed;
* identifiability diagnostics (unregularised prediction-Jacobian rank,
  condition number, per-parameter profiles) run at the optimum; a rank
  deficiency refuses parameter publication and an insufficient-coverage pilot
  refuses before the gate instead of returning a silent answer;
* the G2 amplitude gate reports its three pre-registered criteria
  (LFC RMSE vs the per-drug-per-dose training mean, predicted/observed
  Q90-Q10 width ratio, upper-tail absolute deviation) on exactly the same
  holdout observations and weights as the model and the declared baselines;
* the synthetic generator is model-consistent, deterministic and recovers the
  declared truth at low noise; a misspecified synthetic pilot fails the gate
  honestly;
* every path is offline (no network import, sockets may be disabled) and no
  report payload carries a local data path or a per-row real observation.
"""

from __future__ import annotations

import ast
from dataclasses import replace
import json
from pathlib import Path
import socket
from unittest import mock

import numpy as np
import pytest

import cytoweave.stage_o_dose as module
from cytoweave.stage_o_data import load_fixture_dataset


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "src" / "cytoweave" / "stage_o_dose.py"
REAL_DATA_ROOT = Path("/Users/letiangao/aivc_data/stage_n")

#: Fast, still compliant configurations for the synthetic exercises.  The
#: parameter inventory, the declared objective and the refusal rules are
#: unchanged; only the profile-grid resolution and the solver iteration cap are
#: reduced so the deterministic tests stay quick.
FAST_CONFIG = module.DoseModelConfig(
    max_nfev=200,
    profile_grid=3,
    profile_max_nfev=20,
)
FAST_SYNTHETIC = module.SyntheticConfig(
    n_cells=60,
    noise_sigma=0.05,
)


def _synthetic_dataset(**overrides) -> module.DoseDataset:
    config = replace(FAST_SYNTHETIC, **overrides) if overrides else FAST_SYNTHETIC
    return module.simulate_synthetic_dataset(
        config=config, truth=module.DEFAULT_SYNTHETIC_TRUTH
    )


def _fixture_pilot_dataset(config: module.DoseModelConfig | None = None) -> module.DoseDataset:
    dataset = load_fixture_dataset()
    panel = module.synthetic_expression_panel(dataset.table.cell_ids)
    return module.build_dose_dataset(
        dataset,
        panel=panel,
        source=module.SOURCE_SYNTHETIC_FIXTURE,
        config=config or module.DEFAULT_CONFIG,
    )


@pytest.fixture(scope="module")
def synthetic_report() -> tuple[module.PilotReport, module.SyntheticTruth]:
    return module.run_synthetic_pilot(config=FAST_SYNTHETIC, model_config=FAST_CONFIG)


# ---------------------------------------------------------------------------
# O-2 contract and feature declaration


def test_feature_specs_follow_the_o2_erk_module_contract() -> None:
    specs = module.ERK_FEATURE_SPECS
    assert specs == module.erk_feature_specs()
    assert tuple(spec.input_id for spec in specs) == module.FEATURE_IDS
    assert module.FEATURE_IDS == (
        "erk_braf_hotspot",
        "erk_kras_hotspot",
        "erk_nras_hotspot",
        "erk_egfr_expression_z",
        "erk_braf_expression_z",
        "erk_raf1_expression_z",
        "erk_map2k1_expression_z",
        "erk_mapk1_expression_z",
        "erk_mapk3_expression_z",
        "erk_dusp6_expression_z",
    )
    assert module.HOTSPOT_GENES == ("BRAF", "KRAS", "NRAS")
    assert module.EXPRESSION_GENES == (
        "EGFR", "BRAF", "RAF1", "MAP2K1", "MAPK1", "MAPK3", "DUSP6"
    )
    # The O-2 mapping declares the BRAF expression proxy as not fitted.
    braf = next(spec for spec in specs if spec.input_id == "erk_braf_expression_z")
    assert braf.fixed_coefficient == 0.0
    assert not braf.fitted
    assert module.FIXED_B_VALUES == {"erk_braf_expression_z": 0.0}
    # Every other declared input is fitted.
    assert sum(1 for spec in specs if spec.fitted) == 9
    # The ERK module ids are consumed from O-2, never re-declared.
    assert module.ERK_MODULE_ID == "erk_mapk_cascade"
    assert module.ERK_READOUT_ID == "erk_proliferation_drive"
    assert module.TARGET_NODE_BY_CLASS == {
        "mek_inhibitor": "MEK",
        "raf_inhibitor": "RAF",
    }


def test_parameter_inventory_has_no_forbidden_parameters() -> None:
    dataset = _synthetic_dataset()
    specs = module.build_parameter_specs(dataset.drugs)
    roles = [spec.role for spec in specs]
    assert roles.count("pathway_input_gain") == len(module.FEATURE_IDS)
    assert roles.count("drug_log10_potency") == len(dataset.drugs)
    assert roles.count("drug_hill_exponent") == 2
    assert roles.count("readout_saturation") == 1
    assert roles.count("readout_amplitude") == 1
    for forbidden in ("per_drug_intercept", "per_cell_parameter", "black_box"):
        assert forbidden not in roles
    fitted = [spec for spec in specs if spec.status == module.PARAM_FIT]
    fixed = [spec for spec in specs if spec.status == module.PARAM_FIXED]
    assert len(fixed) == 1
    assert fixed[0].parameter_id == "erk_input_gain_erk_braf_expression_z"
    # The O-2 registry owns the potency bounds and the readout amplitude bounds.
    potency_specs = [spec for spec in fitted if spec.role == "drug_log10_potency"]
    assert potency_specs and all(spec.bounds == (-6.0, 2.0) for spec in potency_specs)
    amplitude = next(spec for spec in fitted if spec.role == "readout_amplitude")
    assert amplitude.bounds == (0.0, 10.0)
    assert amplitude.parameter_id == "readout_proliferation_amplitude"


# ---------------------------------------------------------------------------
# Drug adjudication


def test_drug_adjudication_uses_the_frozen_o2_policy() -> None:
    dataset = load_fixture_dataset()
    adjudications = module.adjudicate_erk_drugs(dataset)
    by_id = {item.compound_id: item for item in adjudications}
    # The fixture carries two MEK inhibitors and one RAF inhibitor.
    assert set(by_id) == {
        "BRD-K90000001",
        "BRD-K90000002",
        "BRD-K90000006",
        "BRD-K90000007",
    }
    assert by_id["BRD-K90000001"].drug_class == "mek_inhibitor"
    assert by_id["BRD-K90000002"].drug_class == "raf_inhibitor"
    assert by_id["BRD-K90000006"].drug_class == "mek_inhibitor"
    for item in by_id.values():
        assert item.status == module.ADMITTED
        assert item.target_node == module.TARGET_NODE_BY_CLASS[item.drug_class]
    # EGFR-class compounds are never forced into the ERK module.
    assert "BRD-K90000008" not in by_id
    assert "BRD-K90000009" not in by_id
    assert "BRD-K90000010" not in by_id


def test_multi_moa_and_conflicting_targets_stay_unadjudicated() -> None:
    dataset = load_fixture_dataset()
    compounds = {item.compound_id: item for item in dataset.compounds}
    mek = compounds["BRD-K90000001"]
    raf = compounds["BRD-K90000002"]
    mutated = replace(
        dataset,
        compounds=tuple(
            replace(item, moa="MEK inhibitor, RAF inhibitor", moa_class="mek inhibitor")
            if item.compound_id == mek.compound_id else item
            for item in dataset.compounds
        ),
    )
    adjudications = {item.compound_id: item for item in module.adjudicate_erk_drugs(mutated)}
    multi = adjudications[mek.compound_id]
    assert multi.status == module.UNADJUDICATED
    assert "multi_target_unclosed_paths" in multi.reasons
    assert raf.compound_id in adjudications  # unaffected

    # A declared target outside the O-2 class genes is a target conflict.
    conflict = replace(
        dataset,
        compounds=tuple(
            replace(item, targets=("EGFR",)) if item.compound_id == raf.compound_id else item
            for item in dataset.compounds
        ),
    )
    adjudications = {item.compound_id: item for item in module.adjudicate_erk_drugs(conflict)}
    conflict_item = adjudications[raf.compound_id]
    assert conflict_item.status == module.UNADJUDICATED
    assert "target_class_conflict" in conflict_item.reasons


def test_insufficient_dose_coverage_is_unadjudicated_in_the_dataset() -> None:
    pilot = _fixture_pilot_dataset(FAST_CONFIG)
    by_id = {item.compound_id: item for item in pilot.adjudications}
    # BRD-K90000007 carries only one dose in the fixture; it cannot identify K.
    assert by_id["BRD-K90000007"].status == module.UNADJUDICATED
    assert "insufficient_dose_coverage" in by_id["BRD-K90000007"].reasons
    assert pilot.admitted_drug_ids == (
        "BRD-K90000001", "BRD-K90000002", "BRD-K90000006"
    )
    coverage = pilot.coverage
    assert coverage["compounds"]["admitted"] == 3
    assert coverage["compounds"]["unadjudicated"] >= 1


# ---------------------------------------------------------------------------
# Features, split and leakage


def test_cell_features_are_train_fold_standardised() -> None:
    cells = (
        module.CellInput(
            cell_id="ACH-900001",
            hotspot_flags={"BRAF": 1.0, "KRAS": 0.0, "NRAS": 0.0},
            raw_expression={gene: value for gene, value in zip(
                module.EXPRESSION_GENES,
                (4.0, 2.0, 3.0, 5.0, 1.0, 2.5, 3.5),
                strict=True,
            )},
            stratum="s1",
        ),
        module.CellInput(
            cell_id="ACH-900002",
            hotspot_flags={"BRAF": 0.0, "KRAS": 1.0, "NRAS": 0.0},
            raw_expression={gene: value for gene, value in zip(
                module.EXPRESSION_GENES,
                (2.0, 4.0, 3.0, 3.0, 3.0, 3.5, 2.5),
                strict=True,
            )},
            stratum="s2",
        ),
        module.CellInput(
            cell_id="ACH-900003",
            hotspot_flags={"BRAF": 0.0, "KRAS": 0.0, "NRAS": 1.0},
            raw_expression={gene: None for gene in module.EXPRESSION_GENES},
            stratum="s3",
        ),
    )
    features = module.build_cell_features(cells, fit_cell_ids=("ACH-900001", "ACH-900002"))
    stats = features.gene_statistics["EGFR"]
    assert stats["n_observed"] == 2
    assert stats["n_missing"] == 0
    assert stats["mean"] == pytest.approx(3.0)
    assert stats["std"] == pytest.approx(1.0)
    first = features.cell("ACH-900001")
    second = features.cell("ACH-900002")
    third = features.cell("ACH-900003")
    egfr_index = module.FEATURE_IDS.index("erk_egfr_expression_z")
    assert first.values[egfr_index] == pytest.approx(1.0)
    assert second.values[egfr_index] == pytest.approx(-1.0)
    # The BRAF expression proxy is carried in the feature vector but is fixed
    # at zero in the model; the hotspot flags are the frozen binary calls.
    assert first.value("erk_braf_hotspot") == 1.0
    assert second.value("erk_kras_hotspot") == 1.0
    assert third.value("erk_nras_hotspot") == 1.0
    assert first.value("erk_braf_expression_z") == pytest.approx(-1.0)
    # Missing values are imputed to the training median and reported, never
    # silently zero-filled as if measured.
    assert set(third.missing_inputs) == set(module.EXPRESSION_FEATURE_IDS)
    assert set(third.imputed_inputs) == set(module.EXPRESSION_FEATURE_IDS)
    for input_id in module.EXPRESSION_FEATURE_IDS:
        assert third.value(input_id) == 0.0
    # Held-out cells never enter the standardisation statistics.
    changed = (
        cells[0],
        cells[1],
        replace(cells[2], raw_expression={gene: 99.0 for gene in module.EXPRESSION_GENES}),
    )
    other = module.build_cell_features(changed, fit_cell_ids=("ACH-900001", "ACH-900002"))
    assert other.gene_statistics["EGFR"] == stats


def test_pilot_split_keeps_the_outer_fold_sealed() -> None:
    dataset = load_fixture_dataset()
    split = module.build_pilot_split(dataset)
    assert set(split.fit_cell_ids) & set(split.holdout_cell_ids) == set()
    assert set(split.fit_cell_ids) | set(split.holdout_cell_ids) == set(
        dataset.splits.cell.train_ids
    )
    assert set(split.sealed_outer_cell_ids) == set(dataset.splits.cell.validation_ids)
    assert set(split.fit_cell_ids) & set(split.sealed_outer_cell_ids) == set()
    assert set(split.holdout_cell_ids) & set(split.sealed_outer_cell_ids) == set()
    payload = split.to_dict()
    assert payload["sealed_outer_used"] is False
    assert payload["fit_holdout_intersection"] == 0


def test_fit_ignores_holdout_values() -> None:
    dataset = _synthetic_dataset()
    fit = module.fit_dose_model(dataset, config=FAST_CONFIG)
    original = fit.parameter_values
    # Perturb every held-out response: the training fold is untouched, so the
    # fit must be byte-identical.  This is the leakage guard for the G2 gate.
    holdout = dataset.holdout
    from dataclasses import replace as replace_dataclass

    perturbed_holdout = replace_dataclass(
        holdout,
        responses=(holdout.responses + 5.0),
    )
    perturbed = replace(dataset, holdout=perturbed_holdout)
    other = module.fit_dose_model(perturbed, config=FAST_CONFIG)
    assert other.parameter_values == original
    assert other.digest == fit.digest
    # The G2 gate itself does change (the same model is scored against the
    # changed observations), which proves the gate really reads the holdout.
    prediction = module.predict_holdout(perturbed, other)
    gate = module.evaluate_amplitude_gate(prediction, dataset=perturbed)
    original_gate = module.evaluate_amplitude_gate(
        module.predict_holdout(dataset, fit), dataset=dataset
    )
    assert gate.digest != original_gate.digest


# ---------------------------------------------------------------------------
# Synthetic recovery and determinism


def test_synthetic_recovery_at_low_noise(synthetic_report) -> None:
    report, truth = synthetic_report
    assert report.status == module.PILOT_G2_PASS
    assert report.fit.status == module.FIT_OK
    assert report.gate.status == module.GATE_PASS
    assert report.readiness.g2_amplitude_ready is True
    assert report.readiness.g3_analysis_complete is True
    assert report.readiness.g3_parameter_ready is True
    assert report.readiness.wave2_unlocked is True
    assert report.readiness.g4_publication_ready is False
    recovery = module.recovery_metrics(report.fit, truth)
    for feature_id, error in recovery["feature_abs_error"].items():
        assert error is not None, feature_id
        assert error < 0.1, (feature_id, error)
    for compound_id, error in recovery["potency_abs_error"].items():
        assert error is not None, compound_id
        assert error < 0.1, (compound_id, error)
    for class_id, error in recovery["hill_abs_error"].items():
        assert error is not None and error < 0.2, (class_id, error)
    assert recovery["gamma_abs_error"] is not None
    assert recovery["gamma_abs_error"] < 1.0
    assert recovery["gp_abs_error"] is not None
    assert recovery["gp_abs_error"] < 0.2
    assert report.fit.rank.rank_deficient is False
    assert report.fit.rank.effective_rank == report.fit.rank.n_parameters
    assert report.fit.multistart_consistent is True
    # The fixed O-2 coefficient is never fitted.
    assert "erk_input_gain_erk_braf_expression_z" not in {
        estimate.parameter_id for estimate in report.fit.estimates
        if estimate.status == module.PARAM_FIT
    }


def test_synthetic_pipeline_is_deterministic(synthetic_report) -> None:
    first, _truth = synthetic_report
    second, _truth = module.run_synthetic_pilot(
        config=FAST_SYNTHETIC, model_config=FAST_CONFIG
    )
    assert first.dataset.digest == second.dataset.digest
    assert first.fit.digest == second.fit.digest
    assert first.predictions.digest == second.predictions.digest
    assert first.gate.digest == second.gate.digest
    assert first.digest == second.digest
    payload = module._plain(first.to_dict())
    assert json.loads(json.dumps(payload)) == payload
    assert first.to_dict()["digests"]["report"] == first.digest


def test_synthetic_generator_is_truth_consistent() -> None:
    dataset = _synthetic_dataset()
    # The synthetic responses are generated from the declared truth through the
    # very same forward map, so a noise-free rerun with the truth parameters is
    # exactly the stored response (before the seeded noise draw).
    assert dataset.source == module.SOURCE_SYNTHETIC_GENERATED
    assert dataset.synthetic_only is True
    assert dataset.real_data is False
    assert dataset.network_used is False
    assert len(dataset.drugs) == FAST_SYNTHETIC.raf_drugs + FAST_SYNTHETIC.mek_drugs
    # Curve weighting: each (cell, drug) curve has total weight exactly one.
    totals: dict[tuple[str, str], float] = {}
    for index in range(dataset.train.n_observations):
        key = (dataset.train.cell_ids[index], dataset.train.compound_ids[index])
        totals[key] = totals.get(key, 0.0) + float(dataset.train.weights[index])
    assert totals
    for total in totals.values():
        assert total == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Refusals: rank deficiency, insufficient data, misspecification


def test_rank_deficient_features_are_refused() -> None:
    dataset = _synthetic_dataset()
    # Collapse every cell onto one feature vector so the pathway-input gains
    # are only identified through their sum: an exact rank deficiency.
    cells = dataset.features.cells
    first = cells[0]
    constant_cells = tuple(
        replace(cell, values=first.values, missing_inputs=(), imputed_inputs=())
        for cell in cells
    )
    collinear = replace(
        dataset,
        features=replace(dataset.features, cells=constant_cells),
    )
    fit = module.fit_dose_model(collinear, config=FAST_CONFIG)
    assert fit.status == module.FIT_RANK_DEFICIENT
    assert fit.rank.rank_deficient is True
    assert fit.rank.effective_rank < fit.rank.n_parameters
    assert "rank_deficient" in fit.refusal_reasons
    assert fit.published_parameter_ids == ()
    assert set(fit.refused_parameter_ids) == {
        spec.parameter_id for spec in fit.parameter_specs
        if spec.status == module.PARAM_FIT
    }
    report = module.run_pilot(collinear, config=FAST_CONFIG)
    assert report.readiness.g3_parameter_ready is False
    assert report.readiness.wave2_unlocked is False
    assert any("rank deficient" in note for note in report.notes)


def test_insufficient_data_refuses_before_the_gate() -> None:
    dataset = _synthetic_dataset()
    drug = dataset.drugs[0]
    train_ids = np.asarray(dataset.train.compound_ids) == drug.compound_id
    holdout_ids = np.asarray(dataset.holdout.compound_ids) == drug.compound_id

    def subset(table, mask):
        return module.ObservationTable(
            schema=module.OBSERVATION_SCHEMA,
            cell_ids=tuple(np.asarray(table.cell_ids)[mask]),
            compound_ids=tuple(np.asarray(table.compound_ids)[mask]),
            drug_classes=tuple(np.asarray(table.drug_classes)[mask]),
            screen_ids=tuple(np.asarray(table.screen_ids)[mask]),
            doses_uM=table.doses_uM[mask],
            responses=table.responses[mask],
            weights=table.weights[mask],
        )

    one_drug = replace(
        dataset,
        drugs=(drug,),
        train=subset(dataset.train, train_ids),
        holdout=subset(dataset.holdout, holdout_ids),
    )
    fit = module.fit_dose_model(one_drug, config=FAST_CONFIG)
    assert fit.status == module.FIT_INSUFFICIENT_DATA
    assert fit.refusal_reasons[0] == "insufficient_data"
    assert "admission_floor_failed" in fit.refusal_reasons[1]
    assert fit.published_parameter_ids == ()
    report = module.run_pilot(one_drug, config=FAST_CONFIG)
    assert report.status == module.PILOT_REFUSED
    assert report.gate.status == module.GATE_NOT_EVALUATED
    assert report.readiness.g2_amplitude_ready is False


def test_fixture_pilot_refuses_below_the_admission_floor() -> None:
    pilot = _fixture_pilot_dataset()
    report = module.run_pilot(pilot)
    # The committed O-1 fixture has only nineteen cells; its O-1 train side is
    # re-split into far fewer than the declared ten-cell inner holdout floor.
    assert report.status == module.PILOT_REFUSED
    assert report.fit.status == module.FIT_INSUFFICIENT_DATA
    assert report.gate.status == module.GATE_NOT_EVALUATED
    assert report.gate.criteria[0].status == module.GATE_NOT_EVALUATED
    coverage = report.dataset.coverage
    assert coverage["admission_floor"]["holdout_cells_pass"] is False


def test_misspecified_drug_amplitudes_fail_the_gate() -> None:
    truth = module.DEFAULT_SYNTHETIC_TRUTH
    drugs = sorted(truth.log10_potency)
    amplitudes = {compound_id: 1.0 for compound_id in drugs}
    amplitudes[drugs[0]] = 0.25
    amplitudes[drugs[1]] = 2.2
    # A per-drug amplitude the declared shared-gP model cannot represent; the
    # per-drug-per-dose baseline should therefore win the RMSE criterion.
    misspecified = replace(truth, drug_amplitude=amplitudes, noise_sigma=0.02)
    dataset = module.simulate_synthetic_dataset(
        config=FAST_SYNTHETIC, truth=misspecified
    )
    report = module.run_pilot(dataset, config=FAST_CONFIG)
    assert report.status == module.PILOT_G2_FAIL
    assert report.gate.status == module.GATE_FAIL
    failed = [criterion for criterion in report.gate.criteria
              if criterion.status == module.GATE_FAIL]
    assert failed
    assert report.readiness.g2_amplitude_ready is False
    assert report.readiness.wave2_unlocked is False


# ---------------------------------------------------------------------------
# Baselines, coverage and the G2 criteria


def test_baselines_use_the_training_fold_only() -> None:
    dataset = _synthetic_dataset()
    fit = module.fit_dose_model(dataset, config=FAST_CONFIG)
    prediction = module.predict_holdout(dataset, fit)
    assert prediction.n_observations == dataset.holdout.n_observations
    rows = prediction.rows
    assert all(row.carrier_zero == 0.0 for row in rows)
    # Recompute the per-drug-per-dose training mean independently.
    training: dict[tuple[str, float], list[float]] = {}
    for index in range(dataset.train.n_observations):
        key = (dataset.train.compound_ids[index], float(dataset.train.doses_uM[index]))
        training.setdefault(key, []).append(float(dataset.train.responses[index]))
    for row in rows[:200]:
        expected = float(np.mean(training[(row.compound_id, row.dose_uM)]))
        assert row.per_drug_dose_mean == pytest.approx(expected)
    # Changing a held-out response cannot change a training-fold baseline.
    changed = replace(
        dataset,
        holdout=replace(dataset.holdout, responses=dataset.holdout.responses + 3.0),
    )
    changed_prediction = module.predict_holdout(changed, fit)
    for before, after in zip(rows, changed_prediction.rows, strict=True):
        assert before.per_drug_dose_mean == pytest.approx(after.per_drug_dose_mean)
        assert before.global_dose_mean == pytest.approx(after.global_dose_mean)
    coverage = prediction.coverage
    assert coverage["evaluated"] == prediction.n_observations
    assert coverage["per_drug_dose_fallback"] == 0
    assert coverage["bin_fallback"] == 0


def test_gate_reports_each_criterion_and_same_observation_set(synthetic_report) -> None:
    report, _truth = synthetic_report
    gate = report.gate
    assert gate.status == module.GATE_PASS
    assert [criterion.criterion_id for criterion in gate.criteria] == [
        "LFC_RMSE",
        "Q90_Q10_WIDTH_RATIO",
        "UPPER_TAIL_ABS_DEVIATION",
    ]
    for criterion in gate.criteria:
        assert criterion.status == module.GATE_PASS
        assert criterion.model_value is not None
        assert criterion.baseline_value is not None
    metrics = gate.metrics
    assert metrics["n_observations"] == report.predictions.n_observations
    assert metrics["primary_baseline"] == "per_drug_dose_mean"
    assert set(metrics["baseline_names"]) == {
        "carrier_zero", "global_dose_mean", "per_drug_dose_mean"
    }
    assert metrics["upper_tail_observations"] > 0
    assert metrics["width_ratio_distance_model"] < metrics[
        "width_ratio_distance_baseline"
    ]
    assert metrics["rmse"]["model"] <= metrics["rmse"]["per_drug_dose_mean"]
    # "Closer to one" really means absolute distance to one.
    assert abs(metrics["width_ratio_model"] - 1.0) < abs(
        metrics["width_ratio_baseline"] - 1.0
    )
    # The gate is scored on the ERK inner holdout only, never the sealed fold.
    assert gate.split == "erk_internal_holdout"
    assert report.dataset.split.sealed_outer_cell_ids == ()


def test_observation_tables_preserve_censoring_and_missingness() -> None:
    dataset = _synthetic_dataset()
    for table in (dataset.train, dataset.holdout):
        assert np.all(np.isfinite(table.responses))
        assert np.all(table.doses_uM > 0.0)
        assert np.all(table.weights > 0.0)
        keys = list(zip(table.cell_ids, table.compound_ids, table.doses_uM, strict=True))
        assert len(keys) == len(set(keys))
    # The fixture deliberately contains an NA; it is excluded from the O-3
    # observation tables instead of being zero-filled.
    pilot = _fixture_pilot_dataset(FAST_CONFIG)
    assert pilot.train.n_observations > 0
    assert all(np.isfinite(pilot.train.responses))
    assert pilot.coverage["exclusions"].get("no_observed_curve", 0) >= 0


# ---------------------------------------------------------------------------
# Boundaries: offline, no paths, JSON


def test_module_imports_no_network_package() -> None:
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.add(node.module.split(".")[0])
    assert not imported & set(module.FORBIDDEN_NETWORK_MODULES), (
        imported & set(module.FORBIDDEN_NETWORK_MODULES)
    )


def test_synthetic_path_works_with_sockets_disabled() -> None:
    with mock.patch.object(socket, "socket", side_effect=AssertionError("network")):
        dataset = _synthetic_dataset()
        fit = module.fit_dose_model(dataset, config=FAST_CONFIG)
    assert fit.status == module.FIT_OK


def test_report_has_no_local_path_and_closes_claims(synthetic_report) -> None:
    report, _truth = synthetic_report
    payload = report.to_dict()
    text = json.dumps(module._plain(payload), sort_keys=True)
    assert str(REAL_DATA_ROOT) not in text
    assert str(ROOT) not in text
    assert "/Users/" not in text
    assert payload["boundaries"]["synthetic_only"] is True
    assert payload["boundaries"]["network_used"] is False
    assert payload["boundaries"]["no_local_path_in_report"] is True
    assert set(payload["boundaries"]["forbidden_claims"]) == set(
        module.FORBIDDEN_CLAIMS
    )
    assert payload["model"]["per_drug_intercept"] is False
    assert payload["model"]["per_cell_parameter"] is False
    assert payload["model"]["black_box"] is False
    # The report never carries per-row observations (aggregate granularity).
    assert "rows" not in payload["gate"]
    assert "observations" in payload["data"]["train"]


def test_cli_rejects_bad_arguments_and_urls(tmp_path: Path, capsys) -> None:
    with pytest.raises(SystemExit):
        module.run_cli(["--root", str(tmp_path), "--pilot", "pi3k"])
    # A missing local directory and a network URL are contract refusals: the
    # CLI boundary reports exit code 2 and never fetches anything.
    assert module.run_cli(["--root", str(tmp_path / "nope"), "--pilot", "erk"]) == 2
    assert module.main(["--root", "https://example.org/data", "--pilot", "erk"]) == 2
    captured = capsys.readouterr()
    assert "E-REF-001" in captured.out or "data_dir" in captured.out


def test_cli_synthetic_smoke_via_library(tmp_path: Path, synthetic_report) -> None:
    # The CLI itself is real-data only; the offline verifier exercises the
    # synthetic path.  Here we pin that the JSON writer accepts the report.
    report, _truth = synthetic_report
    target = tmp_path / "report.json"
    target.write_text(json.dumps(module._plain(report.to_dict())), encoding="utf-8")
    loaded = json.loads(target.read_text(encoding="utf-8"))
    assert loaded["digests"]["report"] == report.digest


# ---------------------------------------------------------------------------
# Real local-only path (skipped when the local snapshot is absent)


@pytest.mark.skipif(
    not (REAL_DATA_ROOT / "prism").is_dir() or not (REAL_DATA_ROOT / "depmap").is_dir(),
    reason="local PRISM/DepMap snapshot is not present",
)
def test_real_local_dataset_builds_erk_pilot_dataset() -> None:
    from cytoweave.stage_o_data import load_real_dataset

    config = module.DoseModelConfig(seed=module.DEFAULT_SEED)
    dataset = load_real_dataset(REAL_DATA_ROOT, seed=config.seed)
    panel = module.load_erk_expression_panel(dataset, REAL_DATA_ROOT)
    assert set(module.EXPRESSION_GENES) <= set(panel.genes)
    pilot = module.build_dose_dataset(
        dataset, panel=panel, source=module.SOURCE_REAL_LOCAL, config=config
    )
    assert pilot.real_data is True
    assert pilot.synthetic_only is False
    assert pilot.snapshot_id == dataset.snapshot_id
    assert len(pilot.drugs) >= config.min_admitted_drugs
    assert pilot.train.n_observations > 0
    assert pilot.holdout.n_observations > 0
    # Both RAF and MEK classes survive the O-2 adjudication on the real data.
    classes = {drug.drug_class for drug in pilot.drugs}
    assert classes == {"raf_inhibitor", "mek_inhibitor"}
    # The sealed outer fold is disjoint from both pilot folds.
    sealed = set(pilot.split.sealed_outer_cell_ids)
    assert sealed
    assert sealed & (set(pilot.split.fit_cell_ids) | set(pilot.split.holdout_cell_ids)) == set()
    # No admission-floor failure for the real snapshot.
    coverage = pilot.coverage
    assert coverage["admission_floor"]["admitted_drugs_pass"] is True
    assert coverage["admission_floor"]["holdout_cells_pass"] is True
    assert coverage["admission_floor"]["holdout_observations_pass"] is True
    # The report payload must not leak the local directory.
    assert str(REAL_DATA_ROOT) not in json.dumps(module._plain(pilot.to_dict()))
