"""Tests for the Stage O-3b-4 pre-registered G2b gate and one-shot unseal.

The tests pin the properties ``docs/design/stage-o-3b-amplitude-revision.md``
§3 and §4 require from O-3b-4:

* the three pre-registered metrics R/D/T are the declared quantities
  (weighted RMSE, left-continuous weighted Q90-Q10 width distance, weighted
  lower-tail MAE including ties) and are scored on one shared support;
* B0 is the fit-drug x exact-micro-molar *arithmetic mean* baseline and a
  missing training exact key is ``NOT_TESTABLE``;
* arm B must clear the pre-registered margins against B0 and against arm A,
  all AND, with equality at the boundary counted as passing and the comparison
  never rounded;
* the cell-block paired bootstrap resamples whole cell blocks, recomputes the
  thresholds and metrics inside every replicate (2000 fixed-seed default) and
  reports intervals without changing the pre-registered decision;
* the sealed holdout is unsealed once through an :class:`UnsealLedger`; a
  second evaluation of the same identity is refused and no support mismatch or
  post-hoc data switch can be re-scored;
* no network module is imported.
"""

from __future__ import annotations

import ast
from dataclasses import replace
import json
from pathlib import Path
import math

import numpy as np
import pytest
import cytoweave.stage_o_3b_contract as contract_module
import cytoweave.stage_o_3b_fit as fit_module
import cytoweave.stage_o_3b_gate as module
from cytoweave import stage_o_dose as dose_module
from cytoweave.errors import ContractError


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "src" / "cytoweave" / "stage_o_3b_gate.py"
FORBIDDEN_NETWORK_MODULES = frozenset(
    {"aiohttp", "ftplib", "http", "httpx", "requests", "socket", "smtplib", "ssl", "urllib"}
)
FAST_FIT_CONFIG = fit_module.FitConfig(profile_grid=0, n_starts=2)
GATE_CONFIG = module.G2bConfig(bootstrap_replicates=200)


@pytest.fixture(scope="module")
def synthetic_study() -> fit_module.SyntheticStudy:
    return fit_module.simulate_synthetic_study()


@pytest.fixture(scope="module")
def synthetic_dataset(
    synthetic_study: fit_module.SyntheticStudy,
) -> fit_module.FitDataset:
    return fit_module.build_fit_dataset(
        synthetic_study.dataset,
        panel=synthetic_study.panel,
        snapshot_digest=synthetic_study.contract.data.digest,
        contract=synthetic_study.contract,
        config=FAST_FIT_CONFIG,
    )


@pytest.fixture(scope="module")
def synthetic_two_arm(synthetic_dataset: fit_module.FitDataset) -> fit_module.TwoArmFit:
    return fit_module.fit_two_arms(synthetic_dataset, config=FAST_FIT_CONFIG)


@pytest.fixture(scope="module")
def synthetic_gate(
    synthetic_dataset: fit_module.FitDataset,
    synthetic_two_arm: fit_module.TwoArmFit,
) -> dict[str, object]:
    ledger = module.UnsealLedger()
    observations = module.build_observations(synthetic_dataset.holdout)
    rule = synthetic_dataset.arms.arm("A").decision_rule
    predictions = module.build_predictions(
        {
            "b0": module.b0_predictions(
                observations, module.b0_drug_dose_means(synthetic_dataset.train)
            ),
            "a": fit_module.predict_table(
                synthetic_dataset, synthetic_two_arm.arm_a.parameters,
                synthetic_dataset.holdout,
            ),
            "b": fit_module.predict_table(
                synthetic_dataset, synthetic_two_arm.arm_b.parameters,
                synthetic_dataset.holdout,
            ),
        }
    )
    report = module.evaluate_g2b(
        rule,
        observations,
        predictions,
        config=GATE_CONFIG,
        ledger=ledger,
        contract_identity="synthetic-g2b",
        profile=contract_module.PROFILE_SYNTHETIC,
    )
    return {
        "ledger": ledger,
        "observations": observations,
        "predictions": predictions,
        "rule": rule,
        "report": report,
    }


# ---------------------------------------------------------------------------
# Golden metric vectors


def test_module_imports_no_network() -> None:
    tree = ast.parse(MODULE_PATH.read_text())
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported.isdisjoint(FORBIDDEN_NETWORK_MODULES)


def test_weighted_quantile_is_left_continuous() -> None:
    values = [1.0, 2.0, 3.0, 4.0]
    weights = [1.0, 1.0, 1.0, 1.0]
    assert module.weighted_quantile(values, weights, 0.0) == 1.0
    assert module.weighted_quantile(values, weights, 0.1) == 1.0
    assert module.weighted_quantile(values, weights, 0.25) == 1.0
    assert module.weighted_quantile(values, weights, 0.2501) == 2.0
    assert module.weighted_quantile(values, weights, 0.5) == 2.0
    assert module.weighted_quantile(values, weights, 0.9) == 4.0
    assert module.weighted_quantile(values, weights, 1.0) == 4.0
    # Unequal weights: cumulative 3/5 = 0.6 already reaches the Q10 at value 1.
    assert module.weighted_quantile([1.0, 2.0, 3.0], [3.0, 1.0, 1.0], 0.5) == 1.0
    assert module.weighted_quantile([1.0, 2.0, 3.0], [1.0, 1.0, 1.0], 0.5) == 2.0


def test_weighted_error_metrics_golden() -> None:
    observed = [-2.0, 0.0]
    predicted = [-1.5, -0.5]
    weights = [1.0, 1.0]
    assert module.weighted_rmse(observed, predicted, weights) == pytest.approx(0.5)
    assert module.weighted_mae(observed, predicted, weights) == pytest.approx(0.5)
    assert module.weighted_rmse(observed, observed, weights) == 0.0
    assert module.weighted_mae(observed, observed, weights) == 0.0


def test_width_metrics_golden() -> None:
    values = [1.0, 2.0, 3.0, 4.0]
    weights = [1.0, 1.0, 1.0, 1.0]
    assert module.distribution_width(values, weights, low=0.1, high=0.9) == pytest.approx(3.0)
    assert module.width_distance(values, [2.0, 3.0, 4.0, 5.0], weights, low=0.1, high=0.9) == 0.0
    assert module.width_distance(values, [0.0, 1.0, 2.0, 3.0], weights, low=0.1, high=0.9) == 0.0
    narrower = module.width_distance(values, [1.0, 1.5, 2.0, 2.5], weights, low=0.1, high=0.9)
    assert narrower == pytest.approx(abs(1.5 / 3.0 - 1.0))


def test_lower_tail_weighted_mae_includes_ties() -> None:
    observed = [1.0, 1.0, 2.0, 3.0, 4.0]
    predicted = [0.5, 1.5, 2.0, 3.0, 4.0]
    weights = [1.0] * 5
    value = module.lower_tail_weighted_mae(observed, predicted, weights, quantile=0.1)
    assert value == pytest.approx(0.5)
    # Q10 falls on the tied observations and the prediction errors are averaged.
    assert module.lower_tail_weighted_mae(observed, observed, weights, quantile=0.1) == 0.0


def test_metric_bundle_golden() -> None:
    observations = _observations(
        observed=[-1.0, -2.0, -3.0, -4.0],
        weights=[0.25, 0.25, 0.25, 0.25],
    )
    # The residuals are +-0.1 and the predicted width is preserved exactly.
    predictions = np.asarray([-0.9, -2.1, -2.9, -3.9], dtype=np.float64)
    values = module.metric_bundle(observations, predictions)
    assert values.R == pytest.approx(0.1)
    assert values.D == pytest.approx(0.0)
    # The observed Q10 is the most negative value and holds half the weight.
    assert values.T == pytest.approx(0.1)
    assert values.observed_width == pytest.approx(3.0)
    assert values.value("R") == values.R


def test_positive_and_negative_observations_are_scored() -> None:
    observations = _observations(observed=[1.0, -2.0, 0.5, -1.0])
    predictions = np.zeros(4, dtype=np.float64)
    values = module.metric_bundle(observations, predictions)
    manual = math.sqrt(sum(value**2 for value in [1.0, -2.0, 0.5, -1.0]) / 4.0)
    assert values.R == pytest.approx(manual)
    assert module.weighted_rmse(observations.observed, predictions,
                                observations.weights) == values.R


def test_metric_refusals() -> None:
    observations = _observations(observed=[-1.0, -2.0])
    with pytest.raises(ContractError):
        module.metric_bundle(observations, np.asarray([0.0]))
    with pytest.raises(ContractError):
        module.weighted_quantile([1.0, 2.0], [1.0], 0.5)
    with pytest.raises(ContractError):
        module.weighted_quantile([1.0, 2.0], [1.0, -1.0], 0.5)
    with pytest.raises(ContractError):
        module.weighted_rmse([1.0, 2.0], [1.0], [1.0, 1.0])


# ---------------------------------------------------------------------------
# B0 baseline


def test_b0_is_the_drug_exact_dose_arithmetic_mean() -> None:
    table = _observation_table(
        cell_ids=("ACH-900001", "ACH-900002", "ACH-900003", "ACH-900004"),
        compound_ids=("BRD-K9SYN0001-001-01-1",) * 4,
        doses=(0.1, 0.1, 1.0, 1.0),
        responses=(-1.0, -3.0, -2.0, -4.0),
        weights=(1.0, 1.0, 1.0, 1.0),
    )
    means = module.b0_drug_dose_means(table)
    assert means[("BRD-K9SYN0001-001-01-1", 0.1)] == pytest.approx(-2.0)
    assert means[("BRD-K9SYN0001-001-01-1", 1.0)] == pytest.approx(-3.0)
    observations = module.build_observations(
        _observation_table(
            cell_ids=("ACH-900001",),
            compound_ids=("BRD-K9SYN0001-001-01-1",),
            doses=(1.0,),
            responses=(-2.5,),
            weights=(1.0,),
        )
    )
    predictions = module.b0_predictions(observations, means)
    assert predictions.tolist() == [-3.0]


def test_b0_missing_exact_key_is_refused() -> None:
    table = _observation_table(
        cell_ids=("ACH-900001",),
        compound_ids=("BRD-K9SYN0001-001-01-1",),
        doses=(0.1,),
        responses=(-1.0,),
        weights=(1.0,),
    )
    means = module.b0_drug_dose_means(table)
    observations = _observations(observed=[-2.0, -3.0], doses=[0.1, 0.2])
    with pytest.raises(ContractError):
        module.b0_predictions(observations, means)


# ---------------------------------------------------------------------------
# Pre-registered criterion semantics (boundary equality, margins)


def test_boundary_equality_passes_and_less_fails() -> None:
    criterion = contract_module.GateCriterion(
        metric_id="R",
        definition="weighted_rmse_log2_fold_change",
        direction="lower_is_better",
        min_improvement_vs_b0=0.5,
        min_improvement_vs_a=0.5,
    )
    passing = {
        "a": module.MetricValues(1.0, 0.0, 0.0, 1.0, 1.0, 0.1),
        "b": module.MetricValues(0.5, 0.0, 0.0, 1.0, 1.0, 0.1),
        "b0": module.MetricValues(1.0, 0.0, 0.0, 1.0, 1.0, 0.1),
    }
    evaluated = module._criterion_from_rule(criterion, passing)
    assert evaluated.improvement_vs_b0 == 0.5
    assert evaluated.pass_vs_b0 is True
    assert evaluated.pass_vs_a is True
    failing = {
        "a": module.MetricValues(1.0, 0.0, 0.0, 1.0, 1.0, 0.1),
        "b": module.MetricValues(0.5 + 1e-12, 0.0, 0.0, 1.0, 1.0, 0.1),
        "b0": module.MetricValues(1.0, 0.0, 0.0, 1.0, 1.0, 0.1),
    }
    evaluated_failing = module._criterion_from_rule(criterion, failing)
    assert evaluated_failing.improvement_vs_b0 < 0.5
    assert evaluated_failing.pass_vs_b0 is False


def test_pre_registered_margins_are_the_design_values(
    synthetic_dataset: fit_module.FitDataset,
) -> None:
    rule = synthetic_dataset.arms.arm("A").decision_rule
    margins = {
        criterion.metric_id: (
            criterion.min_improvement_vs_b0, criterion.min_improvement_vs_a
        )
        for criterion in rule.criteria
    }
    assert margins == {"R": (0.02, 0.02), "D": (0.05, 0.0), "T": (0.05, 0.0)}
    assert rule.all_and is True
    assert rule.bootstrap_unit == "cell_line_block"
    assert rule.bootstrap_replicates == 2000
    assert rule.rounding == "unrounded"


# ---------------------------------------------------------------------------
# One-shot gate on the synthetic study


def test_synthetic_gate_passes_with_all_and(synthetic_gate: dict[str, object]) -> None:
    report = synthetic_gate["report"]
    assert report.status == module.STATUS_PASS
    assert report.passed is True
    assert report.reasons == ()
    assert report.gate_id == "G2b"
    assert report.profile == contract_module.PROFILE_SYNTHETIC
    assert len(report.criteria) == 3
    assert all(criterion.pass_all for criterion in report.criteria)
    for criterion in report.criteria:
        assert criterion.improvement_vs_b0 == pytest.approx(
            criterion.b0 - criterion.b
        )
        assert criterion.improvement_vs_a == pytest.approx(criterion.a - criterion.b)
    assert report.bootstrap is not None
    assert report.bootstrap.replicates == GATE_CONFIG.bootstrap_replicates
    assert report.ledger_count == 1
    assert report.n_observations > 0 and report.n_cells > 0


def test_gate_scores_the_three_declared_metrics(synthetic_gate: dict[str, object]) -> None:
    report = synthetic_gate["report"]
    values = report.metric_values
    assert set(values) == {"a", "b", "b0"}
    assert report.criterion("R").definition == "weighted_rmse_log2_fold_change"
    assert report.criterion("D").definition.startswith("abs_predicted_over_observed")
    assert report.criterion("T").definition == "lower_tail_weighted_mae_log2_fold_change"
    for criterion in report.criteria:
        assert criterion.margin_vs_b0 >= 0.0
        assert criterion.margin_vs_a >= 0.0


def test_second_unseal_of_the_same_identity_is_refused(
    synthetic_gate: dict[str, object],
) -> None:
    ledger = synthetic_gate["ledger"]
    report = synthetic_gate["report"]
    with pytest.raises(ContractError) as error:
        module.evaluate_g2b(
            synthetic_gate["rule"],
            synthetic_gate["observations"],
            synthetic_gate["predictions"],
            config=GATE_CONFIG,
            ledger=ledger,
            contract_identity="synthetic-g2b",
            profile=contract_module.PROFILE_SYNTHETIC,
        )
    assert error.value.report.errors[0].code == "E-CLAIM-001"
    assert ledger.count == 1
    assert report.ledger_count == 1


def test_ledger_is_required_for_the_sealed_unseal(
    synthetic_gate: dict[str, object],
) -> None:
    with pytest.raises(ContractError):
        module.evaluate_g2b(
            synthetic_gate["rule"],
            synthetic_gate["observations"],
            synthetic_gate["predictions"],
            config=GATE_CONFIG,
        )


def test_missing_arm_b_is_not_testable(synthetic_gate: dict[str, object]) -> None:
    observations = synthetic_gate["observations"]
    predictions = synthetic_gate["predictions"]
    without_b = module.build_predictions(
        {"a": predictions.arm("a"), "b0": predictions.arm("b0")}
    )
    report = module.evaluate_g2b(
        synthetic_gate["rule"],
        observations,
        without_b,
        config=GATE_CONFIG,
        ledger=module.UnsealLedger(),
        contract_identity="synthetic-g2b",
    )
    assert report.status == module.STATUS_NOT_TESTABLE
    assert report.reasons == ("arm_b_not_testable_without_anchor",)
    assert report.criteria == ()


def test_zero_width_holdout_is_not_testable() -> None:
    observations = _observations(observed=[-1.0, -1.0, -1.0, -1.0])
    predictions = module.build_predictions(
        {
            "b0": np.zeros(4, dtype=np.float64),
            "a": np.zeros(4, dtype=np.float64),
            "b": np.zeros(4, dtype=np.float64),
        }
    )
    report = module.evaluate_g2b(
        contract_module.build_arm_decision_rule(),
        observations,
        predictions,
        config=GATE_CONFIG,
        ledger=module.UnsealLedger(),
        contract_identity="zero-width",
    )
    assert report.status == module.STATUS_NOT_TESTABLE
    assert report.reasons == ("zero_width_observed",)


def test_insufficient_holdout_is_not_testable() -> None:
    observations = _observations(observed=[-1.0, -2.0])
    predictions = module.build_predictions(
        {
            "b0": np.asarray([-1.5, -1.5]),
            "a": np.asarray([-1.5, -1.5]),
            "b": np.asarray([-1.5, -1.5]),
        }
    )
    config = module.G2bConfig(
        bootstrap_replicates=10, minimum_holdout_observations=100
    )
    report = module.evaluate_g2b(
        contract_module.build_arm_decision_rule(),
        observations,
        predictions,
        config=config,
        ledger=module.UnsealLedger(),
        contract_identity="insufficient",
    )
    assert report.status == module.STATUS_NOT_TESTABLE
    assert report.reasons == ("insufficient_holdout_observations",)


# ---------------------------------------------------------------------------
# Bootstrap


def test_cell_block_bootstrap_is_reproducible_at_2000_replicates(
    synthetic_gate: dict[str, object],
) -> None:
    observations = synthetic_gate["observations"]
    predictions = synthetic_gate["predictions"]
    rule = synthetic_gate["rule"]
    config = module.G2bConfig(bootstrap_replicates=2000)
    first = module.cell_block_bootstrap(
        observations, rule, predictions, config=config
    )
    second = module.cell_block_bootstrap(
        observations, rule, predictions, config=config
    )
    assert first.digest == second.digest
    assert first.replicates == 2000
    assert first.cells == observations.n_cells
    assert first.n_failed == 0
    assert set(first.pass_rates) == {"vs_b0", "vs_a"}
    for comparison, rates in first.pass_rates.items():
        assert set(rates) == {"R", "D", "T"}
        for value in rates.values():
            assert 0.0 <= value <= 1.0
    for metric, comparisons in first.comparisons.items():
        for comparison, stats in comparisons.items():
            assert stats["n"] == 2000
            assert stats["lower"] <= stats["upper"]
            assert set(stats) == {"mean", "lower", "upper", "n"}


def test_bootstrap_seed_changes_the_intervals(synthetic_gate: dict[str, object]) -> None:
    observations = synthetic_gate["observations"]
    predictions = synthetic_gate["predictions"]
    rule = synthetic_gate["rule"]
    first = module.cell_block_bootstrap(
        observations, rule, predictions,
        config=module.G2bConfig(bootstrap_replicates=100, bootstrap_seed=1),
    )
    second = module.cell_block_bootstrap(
        observations, rule, predictions,
        config=module.G2bConfig(bootstrap_replicates=100, bootstrap_seed=2),
    )
    assert first.digest != second.digest


# ---------------------------------------------------------------------------
# High-level gate from the frozen fit


def test_evaluate_gate_from_fit_passes_on_the_synthetic_study(
    synthetic_dataset: fit_module.FitDataset,
    synthetic_two_arm: fit_module.TwoArmFit,
) -> None:
    ledger = module.UnsealLedger()
    report = module.evaluate_gate_from_fit(
        synthetic_dataset, synthetic_two_arm, config=GATE_CONFIG, ledger=ledger
    )
    assert report.status == module.STATUS_PASS
    assert report.contract_identity
    assert report.rule_digest == synthetic_dataset.arms.arm("A").decision_rule.digest
    assert report.observations_digest == module.build_observations(
        synthetic_dataset.holdout
    ).digest
    assert ledger.count == 1


def test_evaluate_gate_from_fit_refuses_a_foreign_fit(
    synthetic_dataset: fit_module.FitDataset,
    synthetic_two_arm: fit_module.TwoArmFit,
) -> None:
    foreign = replace(synthetic_two_arm, dataset_digest="0" * 64)
    with pytest.raises(ContractError):
        module.evaluate_gate_from_fit(
            synthetic_dataset, foreign, config=GATE_CONFIG,
            ledger=module.UnsealLedger(),
        )


def test_evaluate_gate_from_fit_is_one_shot(
    synthetic_dataset: fit_module.FitDataset,
    synthetic_two_arm: fit_module.TwoArmFit,
) -> None:
    ledger = module.UnsealLedger()
    module.evaluate_gate_from_fit(
        synthetic_dataset, synthetic_two_arm, config=GATE_CONFIG, ledger=ledger
    )
    with pytest.raises(ContractError):
        module.evaluate_gate_from_fit(
            synthetic_dataset, synthetic_two_arm, config=GATE_CONFIG, ledger=ledger
        )


def test_evaluate_gate_from_fit_without_anchor_is_not_testable(
    synthetic_study: fit_module.SyntheticStudy,
) -> None:
    historical = fit_module.build_fit_dataset(
        synthetic_study.dataset,
        panel=synthetic_study.panel,
        snapshot_digest=synthetic_study.contract.data.digest,
        contract=None,
        profile=contract_module.PROFILE_SYNTHETIC,
        config=FAST_FIT_CONFIG,
    )
    fit = fit_module.fit_two_arms(historical, config=FAST_FIT_CONFIG)
    report = module.evaluate_gate_from_fit(
        historical, fit, config=GATE_CONFIG, ledger=module.UnsealLedger()
    )
    assert report.status == module.STATUS_NOT_TESTABLE
    assert "arm_b_not_testable_without_anchor" in report.reasons
    assert report.criteria == ()


# ---------------------------------------------------------------------------
# Validation and serialisation


def test_observations_validation() -> None:
    with pytest.raises(ContractError):
        module.G2bObservations(
            schema=module.OBSERVATION_SCHEMA,
            cell_ids=("ACH-900001",),
            compound_ids=("BRD-K9SYN0001-001-01-1",),
            drug_classes=("mek_inhibitor",),
            doses_uM=np.asarray([0.0]),
            observed=np.asarray([-1.0]),
            weights=np.asarray([1.0]),
        )
    with pytest.raises(ContractError):
        module.G2bObservations(
            schema=module.OBSERVATION_SCHEMA,
            cell_ids=("ACH-900001",),
            compound_ids=("BRD-K9SYN0001-001-01-1",),
            drug_classes=("mek_inhibitor",),
            doses_uM=np.asarray([0.1]),
            observed=np.asarray([np.nan]),
            weights=np.asarray([1.0]),
        )


def test_predictions_validation() -> None:
    with pytest.raises(ContractError):
        module.build_predictions({"a": np.asarray([0.0]), "b0": np.asarray([0.0, 1.0])})
    with pytest.raises(ContractError):
        module.build_predictions({"a": np.asarray([0.0])})
    with pytest.raises(ContractError):
        module.build_predictions({"a": np.asarray([np.nan]), "b0": np.asarray([0.0])})


def test_config_validation() -> None:
    with pytest.raises(ContractError):
        module.G2bConfig(lower_tail_quantile=0.0)
    with pytest.raises(ContractError):
        module.G2bConfig(width_low_quantile=0.9, width_high_quantile=0.1)
    with pytest.raises(ContractError):
        module.G2bConfig(bootstrap_replicates=0)


def test_report_serialisation_has_no_local_path(
    synthetic_gate: dict[str, object],
) -> None:
    report = synthetic_gate["report"]
    payload = json.dumps(report.to_dict())
    assert "/Users/" not in payload
    assert str(ROOT) not in payload
    assert payload == json.dumps(report.to_dict())


def test_gate_from_fit_is_deterministic(
    synthetic_dataset: fit_module.FitDataset,
    synthetic_two_arm: fit_module.TwoArmFit,
) -> None:
    first = module.evaluate_gate_from_fit(
        synthetic_dataset, synthetic_two_arm,
        config=GATE_CONFIG, ledger=module.UnsealLedger(),
    )
    second = module.evaluate_gate_from_fit(
        synthetic_dataset, synthetic_two_arm,
        config=GATE_CONFIG, ledger=module.UnsealLedger(),
    )
    assert first.digest == second.digest


# ---------------------------------------------------------------------------
# Helpers


def _observations(
    *,
    observed: list[float],
    weights: list[float] | None = None,
    doses: list[float] | None = None,
    cells: list[str] | None = None,
) -> module.G2bObservations:
    count = len(observed)
    return module.G2bObservations(
        schema=module.OBSERVATION_SCHEMA,
        cell_ids=tuple(cells or [f"ACH-9{index:05d}" for index in range(count)]),
        compound_ids=tuple(["BRD-K9SYN0001-001-01-1"] * count),
        drug_classes=tuple(["mek_inhibitor"] * count),
        doses_uM=np.asarray(doses or [0.1 + index for index in range(count)]),
        observed=np.asarray(observed, dtype=np.float64),
        weights=np.asarray(weights or [1.0] * count, dtype=np.float64),
    )


def _observation_table(
    *,
    cell_ids: tuple[str, ...],
    compound_ids: tuple[str, ...],
    doses: tuple[float, ...],
    responses: tuple[float, ...],
    weights: tuple[float, ...],
    drug_classes: tuple[str, ...] | None = None,
) -> dose_module.ObservationTable:
    count = len(cell_ids)
    return dose_module.ObservationTable(
        schema=dose_module.OBSERVATION_SCHEMA,
        cell_ids=cell_ids,
        compound_ids=compound_ids,
        drug_classes=drug_classes or tuple(["mek_inhibitor"] * count),
        screen_ids=tuple(["HTS900"] * count),
        doses_uM=np.asarray(doses, dtype=np.float64),
        responses=np.asarray(responses, dtype=np.float64),
        weights=np.asarray(weights, dtype=np.float64),
    )


def test_masked_custody_order_and_integrity(synthetic_dataset, synthetic_gate, tmp_path):
    from cytoweave.stage_o_3b_custody import AlreadyOpened, Custody

    table = synthetic_dataset.holdout
    masked = replace(table, responses=np.zeros_like(table.responses))
    dataset = replace(synthetic_dataset, holdout=masked)
    fit = fit_module.fit_two_arms(dataset, config=FAST_FIT_CONFIG)
    custody = Custody(tmp_path, dataset.digest, masked.digest, module.build_observations(table).digest)

    def run(source, config=GATE_CONFIG):
        return module.evaluate_gate_from_fit(
            dataset, fit, config=config, ledger=module.UnsealLedger(), custody=source
        )

    with pytest.raises(ContractError):
        run(replace(custody, support="0" * 64))
    with pytest.raises(ContractError):
        run(custody, replace(GATE_CONFIG, minimum_holdout_cells=10**6))
    assert not list(tmp_path.glob("*.receipt.json"))
    labels = tmp_path / "responses.json"
    labels.write_text(json.dumps(table.responses.tolist()))
    report = run(custody)
    assert report.status == synthetic_gate["report"].status
    assert report.observations_digest == custody.observations
    receipt, = tmp_path.glob("*.receipt.json")
    record = json.loads(receipt.read_text())
    assert record["predictions"] == synthetic_gate["predictions"].digest
    assert record["rule"] == report.rule_digest
    # A distinct synthetic custodian simulates corruption on a first read.
    corrupt = tmp_path / "corrupt"
    corrupt.mkdir()
    (corrupt / "responses.json").write_text(json.dumps([1.0] * len(table.responses)))
    with pytest.raises(ContractError):
        run(replace(custody, root=corrupt))
    with pytest.raises(AlreadyOpened):
        run(replace(custody, root=corrupt))
    labels.unlink()
    with pytest.raises(AlreadyOpened):
        run(custody, replace(GATE_CONFIG, bootstrap_seed=77))


def test_raw_real_profile_cannot_score(synthetic_gate):
    with pytest.raises(ContractError):
        module.evaluate_g2b(
            synthetic_gate["rule"], synthetic_gate["observations"], synthetic_gate["predictions"],
            profile=contract_module.PROFILE_REAL, ledger=module.UnsealLedger(),
        )
