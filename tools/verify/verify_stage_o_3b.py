#!/usr/bin/env python3
"""Offline verifier for the Stage O-3b two-arm amplitude revision.

The tool exercises the complete offline O-3b behaviour required by
``docs/design/stage-o-3b-amplitude-revision.md`` §1-§4 and the wave-1 audit:

* ``CONTRACT`` -- the O-3b-1 frozen contract is consumed unchanged (frozen
  split/candidates/anchors/arms/thresholds), the contract algorithm declaration
  is reconciled with the node-level revision, the two arms differ only in
  ``e_j``, the cell-input mapping and ``BRAF`` expression coefficient are fixed
  identically in both arms, there is no per-cell/per-drug intercept or
  black-box component, and the 111 outer cells stay sealed;
* ``RECOVERY`` -- on the self-authored low-noise synthetic study the anchored
  arm B reaches a full-rank, multi-start-consistent ``READY`` fit, recovers the
  declared truth inside tolerance, every Huber profile is closed and contains
  the truth, the node-level solver and the vectorised forward map agree to
  ``1e-10``, and the one-shot G2b gate passes both against B0 and against the
  historical complete-inhibition arm A;
* ``REFUSAL`` -- the historical arm-A-only path without an independent anchor
  is ``NOT_TESTABLE`` (arm B closed), a truth outside the declared read-out
  amplitude bound is refused with ``boundary_hit``, the low-dose counterexample
  is refused with ``no_plateau``/``data_rank_deficient``, a second unseal is
  refused, and a foreign fit cannot be scored;
* ``GATE`` -- the golden metric vectors are exact (weighted RMSE, the
  left-continuous weighted Q90-Q10 width distance, the lower-tail weighted MAE
  with ties, the B0 drug x exact-dose arithmetic mean), the pre-registered
  boundary equality passes while a smaller improvement fails, the frozen
  thresholds are ``R<=-0.02 / D<=-0.05 / T<=-0.05`` against B0 and
  ``R<=-0.02 / D,T not worse`` against A, all AND, and the 2000-replicate
  cell-block paired bootstrap is reproducible;
* ``REPLAY`` -- two independent synthetic studies, contract builds and fits
  produce identical digests, and the report round-trips through JSON;
* ``BOUNDARIES`` -- neither module imports a network package, the synthetic
  path completes with sockets disabled, and the report is synthetic-only,
  offline, carries no local path and no per-row payload.

Exit codes:

* ``0`` -- every check passed (or the local gate passed);
* ``2`` -- strict-schema / digest / serialization drift;
* ``3`` -- a gate expectation failed (G2b honest FAIL, or PASS not reached);
* ``4`` -- a refusal / ``NOT_TESTABLE`` expectation did not hold (no anchor,
  admission or arm not testable);
* ``5`` -- a replay / one-shot expectation did not hold;
* ``6`` -- a golden metric-vector expectation did not hold;
* ``7`` -- a boundary or contract-identity expectation did not hold.

Run from the repository root (offline):

    PYTHONPATH=src python3 tools/verify/verify_stage_o_3b.py --fixture
    PYTHONPATH=src python3 tools/verify/verify_stage_o_3b.py --fixture --out /tmp/o3b.json
    PYTHONPATH=src python3 tools/verify/verify_stage_o_3b.py \
        --root ~/.cytoweave/stage-o-3b/masked --lock ~/.cytoweave/stage-o-3b/contract.json --out /tmp/o3b_gate.json

The ``--root/--lock/--out`` mode is a local, offline, one-shot pilot: it never
writes into the repository and never resolves a URL.  Without a signed
independent target-inhibition anchor artifact there is no frozen contract, so
the honest result is ``NOT_TESTABLE`` (exit ``4``) and arm B stays closed.
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import replace
import json
import math
from pathlib import Path
import socket
import sys
from typing import Any
from unittest import mock

import cytoweave.stage_o_3b_contract as contract_module
import cytoweave.stage_o_3b_fit as fit_module
import cytoweave.stage_o_3b_gate as gate_module
from cytoweave import stage_o_data as data_module
from cytoweave.stage_o_3b_custody import AlreadyOpened, Custody, REAL_ROOT, write_once
from cytoweave import stage_o_dose as dose_module
from cytoweave.errors import ContractError, contract_fail
from cytoweave.specs import stable_digest


ROOT = Path(__file__).resolve().parents[2]
FIT_PATH = ROOT / "src" / "cytoweave" / "stage_o_3b_fit.py"
GATE_PATH = ROOT / "src" / "cytoweave" / "stage_o_3b_gate.py"
CONTRACT_PATH = ROOT / "src" / "cytoweave" / "stage_o_3b_contract.py"
FIXTURE_ROOT = ROOT / "tests" / "fixtures" / "stage_o_data"
FORBIDDEN_NETWORK_MODULES = frozenset(
    {"aiohttp", "ftplib", "http", "httpx", "requests", "socket", "smtplib", "ssl", "urllib"}
)

FAST_FIT_CONFIG = fit_module.FitConfig(profile_grid=0, n_starts=2)
PROFILE_FIT_CONFIG = fit_module.FitConfig(profile_grid=3, n_starts=2)
GATE_CONFIG = gate_module.G2bConfig(bootstrap_replicates=2000)
ARTIFACT_SCHEMA = "cytoweave.stage_o.3b_contract_artifact/v1"

EXIT_OK = 0
EXIT_SCHEMA = 2
EXIT_GATE = 3
EXIT_REFUSAL = 4
EXIT_REPLAY = 5
EXIT_GOLDEN = 6
EXIT_BOUNDARY = 7

EXIT_BY_GROUP = {
    "CONTRACT": EXIT_SCHEMA,
    "RECOVERY": EXIT_GATE,
    "REFUSAL": EXIT_REFUSAL,
    "GATE": EXIT_GOLDEN,
    "REPLAY": EXIT_REPLAY,
    "BOUNDARIES": EXIT_BOUNDARY,
}

_CACHE: dict[str, Any] = {}


def _check(group: str, name: str, ok: bool, detail: str) -> dict[str, Any]:
    return {
        "group": group,
        "check": name,
        "status": "PASS" if ok else "FAIL",
        "detail": detail,
    }


# ---------------------------------------------------------------------------
# Shared synthetic material


def _study() -> fit_module.SyntheticStudy:
    if "study" not in _CACHE:
        _CACHE["study"] = fit_module.simulate_synthetic_study()
    return _CACHE["study"]


def _dataset() -> fit_module.FitDataset:
    if "dataset" not in _CACHE:
        study = _study()
        _CACHE["dataset"] = fit_module.build_fit_dataset(
            study.dataset,
            panel=study.panel,
            snapshot_digest=study.contract.data.digest,
            contract=study.contract,
            config=FAST_FIT_CONFIG,
        )
    return _CACHE["dataset"]


def _two_arm() -> fit_module.TwoArmFit:
    if "two_arm" not in _CACHE:
        _CACHE["two_arm"] = fit_module.fit_two_arms(
            _dataset(), config=FAST_FIT_CONFIG
        )
    return _CACHE["two_arm"]


def _profiled_arm_b() -> fit_module.ArmFit:
    if "profile_b" not in _CACHE:
        _CACHE["profile_b"] = fit_module.fit_arm(
            _dataset(), "B", config=PROFILE_FIT_CONFIG
        )
    return _CACHE["profile_b"]


def _gate_report() -> gate_module.G2bReport:
    if "gate" not in _CACHE:
        _CACHE["gate_ledger"] = gate_module.UnsealLedger()
        _CACHE["gate"] = gate_module.evaluate_gate_from_fit(
            _dataset(),
            _two_arm(),
            config=GATE_CONFIG,
            ledger=_CACHE["gate_ledger"],
        )
    return _CACHE["gate"]


def _gate_predictions() -> dict[str, Any]:
    if "gate_predictions" not in _CACHE:
        dataset = _dataset()
        two_arm = _two_arm()
        observations = gate_module.build_observations(dataset.holdout)
        _CACHE["gate_observations"] = observations
        _CACHE["gate_rule"] = dataset.arms.arm("A").decision_rule
        _CACHE["gate_predictions"] = gate_module.build_predictions(
            {
                "b0": gate_module.b0_predictions(
                    observations, gate_module.b0_drug_dose_means(dataset.train)
                ),
                "a": fit_module.predict_table(
                    dataset, two_arm.arm_a.parameters, dataset.holdout
                ),
                "b": fit_module.predict_table(
                    dataset, two_arm.arm_b.parameters, dataset.holdout
                ),
            }
        )
    return _CACHE["gate_predictions"]


# ---------------------------------------------------------------------------
# CONTRACT


def _checks_contract() -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    study = _study()
    dataset = _dataset()
    checks.append(
        _check(
            "CONTRACT",
            "contract_is_consumed_unchanged",
            dataset.split_digest == study.contract.split.digest
            and dataset.candidate_window_digest == study.contract.candidates.digest
            and dataset.anchor_table_digest == study.contract.anchors.digest
            and dataset.arms_digest == study.contract.arms.digest,
            "frozen split/window/anchors/arms digests are carried unchanged",
        )
    )
    checks.append(
        _check(
            "CONTRACT",
            "contract_algorithm_alignment",
            fit_module.verify_contract_algorithm_alignment(dataset.arms) == ()
            and set(fit_module.CONTRACT_PARAMETER_COVERAGE)
            == set(dataset.arms.arms[0].algorithm.estimated_parameters)
            and fit_module.CONTRACT_PARAMETER_COVERAGE["hill_by_class"]
            == "fixed_by_design_at_one",
            "contract estimated-parameter names are explicitly reconciled",
        )
    )
    specs_a = fit_module.build_parameter_specs(
        dataset.drugs, arm_id="A", config=FAST_FIT_CONFIG
    )
    specs_b = fit_module.build_parameter_specs(
        dataset.drugs, arm_id="B", config=FAST_FIT_CONFIG
    )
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
    checks.append(
        _check(
            "CONTRACT",
            "identical_fixed_input_mapping",
            fixed_a == fixed_b
            and fixed_a.get(f"b_{fit_module.BRAF_EXPRESSION_INPUT_ID}") == 0.0
            and all(
                spec.fixed_value == fit_module.INPUT_ACTIVITY_SCALE
                for spec in specs_a
                if spec.owner == "b_features" and not spec.estimated
                and spec.parameter_id
                != f"b_{fit_module.BRAF_EXPRESSION_INPUT_ID}"
            ),
            "cell-input mapping fixed and identical in both arms; BRAF expression = 0",
        )
    )
    e_a = [spec.fixed_value for spec in specs_a if spec.owner == "e_j"]
    e_b = [spec.fixed_value for spec in specs_b if spec.owner == "e_j"]
    checks.append(
        _check(
            "CONTRACT",
            "arms_differ_only_in_e_j",
            set(e_a) == {1.0}
            and e_b == [drug.e_max_b for drug in dataset.drugs]
            and dataset.arms.arms[0].algorithm.e_rule == "fixed_complete_inhibition"
            and dataset.arms.arms[1].algorithm.e_rule
            == "anchored_maximum_inhibition",
            "arm A e_j=1 historical, arm B anchored, no other arm difference",
        )
    )
    checks.append(
        _check(
            "CONTRACT",
            "no_per_cell_or_per_drug_intercept",
            all(
                "per_cell" not in spec.owner and "intercept" not in spec.owner
                for spec in specs_a
            )
            and fit_module.MODEL_ID == "cytoweave.stage_o.3b_node_erk_huber"
            and all(
                spec.estimated
                for spec in specs_a
                if spec.owner in {"g_p", "gamma", "log10_potency_by_drug"}
            ),
            "no per-cell parameter, no per-drug intercept, no black-box component",
        )
    )
    checks.append(
        _check(
            "CONTRACT",
            "outer_111_still_sealed",
            study.contract.split.outer_sealed_used is False
            and len(study.contract.split.outer_sealed_cell_ids)
            == len(study.dataset.splits.cell.validation_ids)
            and not (
                set(study.contract.split.outer_sealed_cell_ids)
                & set(study.contract.split.original_train_cell_ids)
            )
            and dataset.coverage["fold_scope"]["outer_sealed_used"] is False,
            "the O-1 outer fold (111 cells on the real snapshot) stays sealed",
        )
    )
    checks.append(
        _check(
            "CONTRACT",
            "sealed_holdout_never_enters_the_fit",
            set(dataset.train.cell_ids) <= set(study.contract.split.revision_fit_cell_ids)
            and set(dataset.holdout.cell_ids)
            <= set(study.contract.split.revision_sealed_cell_ids)
            and not (
                set(dataset.train.cell_ids)
                & set(study.contract.split.revision_sealed_cell_ids)
            ),
            "the training table carries revision-fit cells only",
        )
    )
    return checks


# ---------------------------------------------------------------------------
# RECOVERY


def _checks_recovery() -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    study = _study()
    two_arm = _two_arm()
    arm_b = two_arm.arm_b
    truth = study.truth
    checks.append(
        _check(
            "RECOVERY",
            "anchored_arm_b_reaches_ready",
            two_arm.status == fit_module.STATUS_READY
            and arm_b is not None
            and arm_b.status == fit_module.STATUS_READY
            and two_arm.arm_a.status == fit_module.STATUS_READY,
            f"two-arm status={two_arm.status}",
        )
    )
    checks.append(
        _check(
            "RECOVERY",
            "arm_b_recovers_synthetic_truth",
            abs(arm_b.parameters.g_p - truth.g_p) <= 0.05 * truth.g_p
            and abs(arm_b.parameters.feedback_gain - truth.feedback_gain) <= 0.05
            and all(
                abs(arm_b.parameters.log10_potency[compound_id] - value) <= 0.1
                for compound_id, value in truth.log10_potency.items()
                if compound_id in arm_b.parameters.log10_potency
            ),
            "g_p/feedback/log10K inside declared synthetic tolerance",
        )
    )
    diagnostics = arm_b.diagnostics
    checks.append(
        _check(
            "RECOVERY",
            "full_rank_multistart_consistent",
            diagnostics.jacobian_rank == diagnostics.n_parameters
            and diagnostics.cost_consistent
            and diagnostics.prediction_consistent
            and diagnostics.converged
            and diagnostics.boundary_hits == (),
            f"rank={diagnostics.jacobian_rank}/{diagnostics.n_parameters}, "
            f"condition={diagnostics.condition_number:.1f}",
        )
    )
    profiled = _profiled_arm_b()
    profiles = {profile.parameter_id: profile for profile in profiled.profiles}
    profiles_closed = (
        profiled.status == fit_module.STATUS_READY
        and all(
            profile.status
            in (fit_module.PROFILE_IDENTIFIABLE, fit_module.PROFILE_WEAK)
            and profile.lower is not None
            and profile.upper is not None
            and profile.lower <= profile.optimum <= profile.upper
            for profile in profiled.profiles
        )
        and profiles["g_p"].lower <= truth.g_p <= profiles["g_p"].upper
        and all(profile.threshold > 0.0 for profile in profiled.profiles)
    )
    checks.append(
        _check(
            "RECOVERY",
            "huber_profiles_closed_and_cover_the_truth",
            profiles_closed,
            "every profile closed, g_p interval covers the synthetic truth",
        )
    )
    dataset = _dataset()
    solved = fit_module.predict_table(dataset, arm_b.parameters, dataset.holdout)
    vectorised = fit_module.predict_table(
        dataset, arm_b.parameters, dataset.holdout, backend="vectorised"
    )
    checks.append(
        _check(
            "RECOVERY",
            "node_solver_matches_vectorised_forward_map",
            float(abs(solved - vectorised).max()) < 1e-10,
            f"max |solver-vectorised| = {float(abs(solved - vectorised).max()):.3e}",
        )
    )
    report = _gate_report()
    checks.append(
        _check(
            "RECOVERY",
            "g2b_passes_on_the_synthetic_study",
            report.status == gate_module.STATUS_PASS
            and all(criterion.pass_all for criterion in report.criteria)
            and report.bootstrap is not None
            and report.bootstrap.replicates == 2000,
            "G2b PASS with 2000-replicate cell-block bootstrap",
        )
    )
    checks.append(
        _check(
            "RECOVERY",
            "arm_b_beats_both_b0_and_arm_a",
            all(
                report.criterion(metric).pass_vs_b0
                for metric in gate_module.METRIC_IDS
            )
            and all(
                report.criterion(metric).pass_vs_a
                for metric in gate_module.METRIC_IDS
            ),
            ", ".join(
                f"{criterion.metric_id}: vsB0={criterion.improvement_vs_b0:+.4f} "
                f"vsA={criterion.improvement_vs_a:+.4f}"
                for criterion in report.criteria
            ),
        )
    )
    return checks


# ---------------------------------------------------------------------------
# REFUSAL


def _checks_refusal() -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    study = _study()
    dataset = _dataset()
    two_arm = _two_arm()
    historical = fit_module.build_fit_dataset(
        study.dataset,
        panel=study.panel,
        snapshot_digest=study.contract.data.digest,
        contract=None,
        profile=contract_module.PROFILE_SYNTHETIC,
        config=FAST_FIT_CONFIG,
    )
    historical_fit = fit_module.fit_two_arms(historical, config=FAST_FIT_CONFIG)
    historical_gate = gate_module.evaluate_gate_from_fit(
        historical, historical_fit, config=GATE_CONFIG, ledger=gate_module.UnsealLedger()
    )
    checks.append(
        _check(
            "REFUSAL",
            "no_anchor_keeps_arm_b_not_testable",
            historical_fit.status == fit_module.STATUS_NOT_TESTABLE
            and historical_fit.arm_b is None
            and historical_fit.arm_a.status == fit_module.STATUS_READY
            and historical_gate.status == gate_module.STATUS_NOT_TESTABLE
            and "arm_b_not_testable_without_anchor" in historical_gate.reasons,
            "historical arm A fits, arm B and G2b stay NOT_TESTABLE",
        )
    )
    boundary_spec = fit_module.SyntheticSpec(g_p_true=25.0)
    boundary_study = fit_module.simulate_synthetic_study(boundary_spec)
    boundary_dataset = fit_module.build_fit_dataset(
        boundary_study.dataset,
        panel=boundary_study.panel,
        snapshot_digest=boundary_study.contract.data.digest,
        contract=boundary_study.contract,
        config=FAST_FIT_CONFIG,
    )
    boundary_fit = fit_module.fit_arm(
        boundary_dataset, "B",
        config=fit_module.FitConfig(profile_grid=0, n_starts=1),
    )
    checks.append(
        _check(
            "REFUSAL",
            "out_of_bounds_amplitude_is_refused_at_the_boundary",
            boundary_fit.status == fit_module.STATUS_REFUSED
            and "boundary_hit" in boundary_fit.reasons
            and boundary_fit.parameters is None,
            "g_p truth outside the declared read-out bound -> boundary_hit, no estimate",
        )
    )
    low_drugs = tuple(
        replace(drug, log10_k_true=1.0)
        for drug in fit_module.DEFAULT_SYNTHETIC_SPEC.drugs
    )
    low_spec = fit_module.SyntheticSpec(
        doses_uM=(0.001, 0.002, 0.005, 0.01),
        potency_reference_uM=0.005,
        drugs=low_drugs,
    )
    low_study = fit_module.simulate_synthetic_study(low_spec)
    low_dataset = fit_module.build_fit_dataset(
        low_study.dataset,
        panel=low_study.panel,
        snapshot_digest=low_study.contract.data.digest,
        contract=low_study.contract,
        config=FAST_FIT_CONFIG,
    )
    low_fit = fit_module.fit_arm(
        low_dataset, "B",
        config=fit_module.FitConfig(profile_grid=0, n_starts=1),
    )
    checks.append(
        _check(
            "REFUSAL",
            "low_dose_counterexample_is_refused",
            low_fit.status == fit_module.STATUS_REFUSED
            and {"no_plateau", "data_rank_deficient"} & set(low_fit.reasons)
            and low_fit.parameters is None,
            "all doses far below K -> no plateau / rank refusal, no estimate",
        )
    )
    try:
        gate_module.evaluate_gate_from_fit(
            dataset, two_arm,
            config=gate_module.G2bConfig(bootstrap_replicates=10),
            ledger=_CACHE["gate_ledger"],
        )
        second_unseal_refused = False
    except ContractError as error:
        second_unseal_refused = (
            getattr(error, "report", None) is not None
            and error.report.errors
            and error.report.errors[0].code == "E-CLAIM-001"
        )
    checks.append(
        _check(
            "REFUSAL",
            "second_unseal_is_refused",
            second_unseal_refused,
            "the sealed holdout is unsealed exactly once",
        )
    )
    foreign = replace(two_arm, dataset_digest="0" * 64)
    try:
        gate_module.evaluate_gate_from_fit(
            dataset, foreign,
            config=gate_module.G2bConfig(bootstrap_replicates=10),
            ledger=gate_module.UnsealLedger(),
        )
        foreign_refused = False
    except ContractError as error:
        foreign_refused = (
            getattr(error, "report", None) is not None
            and bool(error.report.errors)
        )
    checks.append(
        _check(
            "REFUSAL",
            "foreign_fit_is_refused",
            foreign_refused,
            "a fit from another dataset is never scored on the sealed side",
        )
    )
    return checks


# ---------------------------------------------------------------------------
# GATE (golden vectors, boundaries, bootstrap)


GOLDEN_QUANTILES = (
    (([1.0, 2.0, 3.0, 4.0], [1.0] * 4, 0.1), 1.0),
    (([1.0, 2.0, 3.0, 4.0], [1.0] * 4, 0.25), 1.0),
    (([1.0, 2.0, 3.0, 4.0], [1.0] * 4, 0.2501), 2.0),
    (([1.0, 2.0, 3.0, 4.0], [1.0] * 4, 0.9), 4.0),
    (([1.0, 2.0, 3.0], [3.0, 1.0, 1.0], 0.5), 1.0),
    (([1.0, 2.0, 3.0], [1.0, 1.0, 1.0], 0.5), 2.0),
)


def _checks_gate() -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    quantile_ok = all(
        gate_module.weighted_quantile(values, weights, level) == expected
        for (values, weights, level), expected in GOLDEN_QUANTILES
    )
    checks.append(
        _check(
            "GATE",
            "golden_left_continuous_weighted_quantiles",
            quantile_ok,
            "weighted quantiles match the pinned left-continuous vectors",
        )
    )
    observed = [-2.0, 0.0]
    predicted = [-1.5, -0.5]
    weights = [1.0, 1.0]
    checks.append(
        _check(
            "GATE",
            "golden_weighted_error_metrics",
            gate_module.weighted_rmse(observed, predicted, weights) == 0.5
            and gate_module.weighted_mae(observed, predicted, weights) == 0.5,
            "R=0.5, T=0.5 for the pinned residuals",
        )
    )
    values = [1.0, 2.0, 3.0, 4.0]
    checks.append(
        _check(
            "GATE",
            "golden_width_and_lower_tail",
            gate_module.distribution_width(values, [1.0] * 4) == 3.0
            and gate_module.width_distance(
                values, [2.0, 3.0, 4.0, 5.0], [1.0] * 4
            )
            == 0.0
            and gate_module.lower_tail_weighted_mae(
                [1.0, 1.0, 2.0, 3.0, 4.0],
                [0.5, 1.5, 2.0, 3.0, 4.0],
                [1.0] * 5,
            )
            == 0.5,
            "Q90-Q10 width/distance and tie-inclusive lower-tail MAE are exact",
        )
    )
    criterion = contract_module.GateCriterion(
        metric_id="R",
        definition="weighted_rmse_log2_fold_change",
        direction="lower_is_better",
        min_improvement_vs_b0=0.5,
        min_improvement_vs_a=0.5,
    )
    passing = {
        "a": gate_module.MetricValues(1.0, 0.0, 0.0, 1.0, 1.0, 0.1),
        "b": gate_module.MetricValues(0.5, 0.0, 0.0, 1.0, 1.0, 0.1),
        "b0": gate_module.MetricValues(1.0, 0.0, 0.0, 1.0, 1.0, 0.1),
    }
    failing = {
        "a": gate_module.MetricValues(1.0, 0.0, 0.0, 1.0, 1.0, 0.1),
        "b": gate_module.MetricValues(0.5 + 1e-12, 0.0, 0.0, 1.0, 1.0, 0.1),
        "b0": gate_module.MetricValues(1.0, 0.0, 0.0, 1.0, 1.0, 0.1),
    }
    boundary = gate_module._criterion_from_rule(criterion, passing)
    below = gate_module._criterion_from_rule(criterion, failing)
    checks.append(
        _check(
            "GATE",
            "boundary_equality_passes_without_rounding",
            boundary.improvement_vs_b0 == 0.5
            and boundary.pass_vs_b0
            and not below.pass_vs_b0,
            "an improvement exactly at the margin passes; below it fails",
        )
    )
    dataset = _dataset()
    rule = dataset.arms.arm("A").decision_rule
    margins = {
        criterion.metric_id: (
            criterion.min_improvement_vs_b0,
            criterion.min_improvement_vs_a,
        )
        for criterion in rule.criteria
    }
    checks.append(
        _check(
            "GATE",
            "pre_registered_thresholds_are_frozen",
            margins == {"R": (0.02, 0.02), "D": (0.05, 0.0), "T": (0.05, 0.0)}
            and rule.all_and
            and rule.bootstrap_replicates == 2000
            and rule.bootstrap_unit == "cell_line_block"
            and rule.rounding == "unrounded",
            "R<=-0.02/D<=-0.05/T<=-0.05 vs B0 and R<=-0.02/D,T not worse vs A",
        )
    )
    means = gate_module.b0_drug_dose_means(dataset.train)
    b0 = gate_module.b0_predictions(
        gate_module.build_observations(dataset.holdout), means
    )
    manual_ok = True
    by_key: dict[tuple[str, float], list[float]] = {}
    for compound_id, dose, response in zip(
        dataset.train.compound_ids, dataset.train.doses_uM, dataset.train.responses
    ):
        by_key.setdefault((compound_id, float(dose)), []).append(float(response))
    for key, values in by_key.items():
        manual_ok = manual_ok and math.isclose(
            means[key], sum(values) / len(values), rel_tol=0.0, abs_tol=1e-12
        )
    checks.append(
        _check(
            "GATE",
            "b0_is_the_drug_exact_dose_arithmetic_mean",
            manual_ok and bool(b0.size),
            "B0 uses the unweighted arithmetic mean per fit-drug x exact uM",
        )
    )
    observations = gate_module.build_observations(dataset.holdout)
    predictions = _gate_predictions()
    first = gate_module.cell_block_bootstrap(
        observations, rule, predictions, config=GATE_CONFIG
    )
    second = gate_module.cell_block_bootstrap(
        observations, rule, predictions, config=GATE_CONFIG
    )
    checks.append(
        _check(
            "GATE",
            "cell_block_paired_bootstrap_reproducible",
            first.digest == second.digest
            and first.replicates == 2000
            and first.cells == observations.n_cells
            and first.n_failed == 0
            and all(
                stats["lower"] <= stats["upper"]
                for comparisons in first.comparisons.values()
                for stats in comparisons.values()
            ),
            f"2000 fixed-seed replicates over {first.cells} cell blocks",
        )
    )
    return checks


# ---------------------------------------------------------------------------
# REPLAY


def _checks_replay() -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    first_study = fit_module.simulate_synthetic_study()
    second_study = fit_module.simulate_synthetic_study()
    checks.append(
        _check(
            "REPLAY",
            "synthetic_study_replays",
            first_study.digest == second_study.digest
            and first_study.dataset.digest == second_study.dataset.digest
            and first_study.contract.digest == second_study.contract.digest,
            "two independent synthetic study builds are byte-identical",
        )
    )
    first_fit = fit_module.fit_arm(_dataset(), "B", config=FAST_FIT_CONFIG)
    second_fit = fit_module.fit_arm(_dataset(), "B", config=FAST_FIT_CONFIG)
    checks.append(
        _check(
            "REPLAY",
            "fit_replays",
            first_fit.digest == second_fit.digest
            and first_fit.parameters.digest == second_fit.parameters.digest,
            "two arm-B fits on the same frozen dataset are identical",
        )
    )
    payload = _gate_report().to_dict()
    checks.append(
        _check(
            "REPLAY",
            "report_round_trips",
            json.loads(json.dumps(payload)) == payload,
            "the frozen report round-trips through JSON",
        )
    )
    return checks


# ---------------------------------------------------------------------------
# BOUNDARIES


def _checks_boundaries() -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    imported: set[str] = set()
    for path in (FIT_PATH, GATE_PATH):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                imported.add(node.module.split(".")[0])
    forbidden = FORBIDDEN_NETWORK_MODULES & imported
    checks.append(
        _check(
            "BOUNDARIES",
            "no_network_import",
            not forbidden,
            f"forbidden imports={sorted(forbidden)}",
        )
    )
    with mock.patch.object(socket, "socket", side_effect=AssertionError("network")):
        study = fit_module.simulate_synthetic_study()
        dataset = fit_module.build_fit_dataset(
            study.dataset,
            panel=study.panel,
            snapshot_digest=study.contract.data.digest,
            contract=study.contract,
            config=FAST_FIT_CONFIG,
        )
        fit = fit_module.fit_arm(dataset, "B", config=FAST_FIT_CONFIG)
        report = gate_module.evaluate_gate_from_fit(
            dataset, fit_module.fit_two_arms(dataset, config=FAST_FIT_CONFIG),
            config=gate_module.G2bConfig(bootstrap_replicates=50),
            ledger=gate_module.UnsealLedger(),
        )
    checks.append(
        _check(
            "BOUNDARIES",
            "offline_with_sockets_disabled",
            fit.status == fit_module.STATUS_READY
            and report.status == gate_module.STATUS_PASS,
            "the complete synthetic fit/gate path runs with sockets disabled",
        )
    )
    payload = _gate_report().to_dict()
    text = json.dumps(payload, sort_keys=True)
    checks.append(
        _check(
            "BOUNDARIES",
            "synthetic_only_and_no_local_path",
            payload["profile"] == contract_module.PROFILE_SYNTHETIC
            and str(ROOT) not in text
            and "/Users/" not in text
            and '"cell_ids"' not in text
            and '"observed"' not in text
            and '"rows"' not in text,
            "report is synthetic-only, offline, path-free and aggregate-only",
        )
    )
    checks.append(
        _check(
            "BOUNDARIES",
            "forbidden_claims_are_closed",
            "absolute_potency" in contract_module.FORBIDDEN_CLAIMS
            and "per_cell_parameter" in contract_module.FORBIDDEN_CLAIMS
            and "per_drug_intercept" in contract_module.FORBIDDEN_CLAIMS
            and "black_box_prediction" in contract_module.FORBIDDEN_CLAIMS
            and "causal_effect" in contract_module.FORBIDDEN_CLAIMS,
            "absolute potency, per-cell/per-drug freedom, black box and causality "
            "remain forbidden claims",
        )
    )
    return checks


CHECK_GROUPS = (_checks_contract, _checks_recovery, _checks_refusal,
                _checks_gate, _checks_replay, _checks_boundaries)


def run_checks() -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    for function in CHECK_GROUPS:
        checks.extend(function())
    return checks


def _exit_code(checks: list[dict[str, Any]]) -> int:
    failed = [check for check in checks if check["status"] == "FAIL"]
    if not failed:
        return EXIT_OK
    return min(EXIT_BY_GROUP.get(check["group"], EXIT_SCHEMA) for check in failed)


# ---------------------------------------------------------------------------
# Local one-shot pilot (independent custodian): --root / --lock / --out


def _artifact_payload(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        contract_fail(
            "E-SCHEMA-001",
            "/artifact",
            "a readable JSON contract artifact",
            str(error),
            stage="schema",
            object_ref=("verify_stage_o_3b",),
        )
    if not isinstance(payload, dict) or payload.get("schema") != ARTIFACT_SCHEMA:
        contract_fail(
            "E-SCHEMA-001",
            "/artifact/schema",
            ARTIFACT_SCHEMA,
            payload.get("schema") if isinstance(payload, dict) else type(payload).__name__,
            stage="schema",
            object_ref=("verify_stage_o_3b",),
        )
    return payload


def _local_dataset(root: Path, profile: str) -> "data_module.StageODataset":
    if profile == contract_module.PROFILE_REAL:
        return data_module.load_real_dataset(root)
    return data_module.load_fixture_dataset(root)


def _local_contract(
    root: Path,
    artifact: dict[str, Any],
    dataset: "data_module.StageODataset",
) -> contract_module.StageO3bContract:
    profile = artifact["profile"]
    snapshot = contract_module.freeze_data_snapshot(
        root, profile=profile, dataset_digest=dataset.digest
    )
    anchor_payloads = artifact.get("anchors") or []
    anchors = tuple(
        contract_module.build_target_inhibition_anchor(
            anchor["compound_id"],
            anchor["target_node"],
            anchor_id=anchor["anchor_id"],
            source_kind=anchor["source_kind"],
            source_reference=anchor["source_reference"],
            concentration_uM=anchor["concentration_uM"],
            measured_inhibition_fraction=anchor["measured_inhibition_fraction"],
            inhibition_interval=tuple(anchor["inhibition_interval"]),
            target_genes=tuple(anchor["target_genes"]),
            background=anchor["background"],
            context=anchor["context"],
            measured_at=anchor["measured_at"],
        )
        for anchor in anchor_payloads
    )
    thresholds = contract_module.AdmissionThresholds(**artifact["thresholds"])
    contract = contract_module.build_contract_from_dataset(
        dataset,
        profile=profile,
        snapshot=snapshot,
        anchors=anchors,
        potency_reference=artifact["potency_reference"],
        thresholds=thresholds,
        seed=int(artifact["seed"]),
        inner_fraction=float(artifact["inner_fraction"]),
        development_inner_fraction=float(artifact["development_inner_fraction"]),
        contract_id=artifact["contract_id"],
        created_at=artifact["created_at"],
    )
    expected = artifact.get("expected") or {}
    violations: list[str] = []
    if expected.get("contract_digest") != contract.digest:
        violations.append("contract_digest_drift")
    lock = contract_module.lock_contract(contract)
    section_digests = dict(lock.section_digests)
    for name, digest in (expected.get("section_digests") or {}).items():
        if section_digests.get(name) != digest:
            violations.append(f"section_digest_drift:{name}")
    if violations:
        contract_fail(
            "E-CLAIM-001",
            "/artifact/expected",
            "the frozen artifact digests",
            violations,
            stage="schema",
            object_ref=("verify_stage_o_3b",),
            remedy="A drifted artifact is never scored; re-freeze the contract.",
        )
    return contract


def _write_local_outputs(path: Path, payload: dict[str, Any]) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True)
    write_once(path, text + "\n")
    markdown = [
        "# Stage O-3b local G2b report",
        "",
        f"* status: `{payload['status']}`",
        f"* exit_code: {payload['exit_code']}",
        f"* profile: `{payload['profile']}`",
        f"* contract: `{payload.get('contract_digest')}`",
        f"* holdout: `{payload.get('holdout_digest')}`",
        f"* unseal_count: {payload.get('ledger_count')}",
    ]
    for criterion in payload.get("criteria") or []:
        markdown.append(
            f"* {criterion['metric_id']}: A={criterion['a']:.6f} "
            f"B={criterion['b']:.6f} B0={criterion['b0']:.6f} "
            f"vsB0={criterion['improvement_vs_b0']:+.6f} "
            f"vsA={criterion['improvement_vs_a']:+.6f} "
            f"pass={criterion['pass_all']}"
        )
    write_once(path.with_suffix(".md"), "\n".join(markdown) + "\n")


def _run_local(root: Path, lock: Path | None, out: Path | None) -> tuple[dict[str, Any], int]:
    out_payload = {
        "schema": "cytoweave.stage_o.3b_local_gate/v1",
        "status": gate_module.STATUS_NOT_TESTABLE,
        "exit_code": EXIT_REFUSAL,
        "profile": contract_module.PROFILE_REAL,
        "reasons": [],
        "criteria": [],
        "bootstrap": None,
        "ledger_count": 0,
    }
    if out is not None and (out.exists() or out.with_suffix(".md").exists()
                            or out.suffix == ".md" or REAL_ROOT.resolve() in out.parents):
        out_payload.update(status="REFUSED", reasons=["report_path_unavailable"],
                           exit_code=EXIT_REPLAY)
        return out_payload, EXIT_REPLAY
    if lock is None or not lock.is_file():
        out_payload.update(
            {
                "status": gate_module.STATUS_NOT_TESTABLE,
                "reasons": ["missing_independent_target_inhibition_anchor"],
                "detail": (
                    "no signed frozen contract artifact with an independent "
                    "target-inhibition anchor was supplied; arm B and the G2b "
                    "gate stay closed"
                ),
            }
        )
        return out_payload, EXIT_REFUSAL
    if REAL_ROOT.resolve() in lock.parents and lock != REAL_ROOT / "contract.json":
        out_payload.update(status="REFUSED", reasons=["invalid_custody_path"], exit_code=EXIT_SCHEMA)
        return out_payload, EXIT_SCHEMA
    try:
        artifact = _artifact_payload(lock)
    except ContractError as error:
        code = (
            error.report.errors[0].code
            if getattr(error, "report", None) is not None and error.report.errors
            else "E-SCHEMA-001"
        )
        out_payload.update(
            {
                "status": "REFUSED",
                "exit_code": EXIT_SCHEMA,
                "reasons": [f"artifact_refused:{code}"],
                "detail": str(error)[:400],
            }
        )
        return out_payload, EXIT_SCHEMA
    profile = artifact.get("profile")
    out_payload["profile"] = profile
    if not artifact.get("anchors"):
        out_payload.update(
            {
                "status": gate_module.STATUS_NOT_TESTABLE,
                "reasons": ["missing_independent_target_inhibition_anchor"],
                "detail": "the frozen artifact carries no independent anchor",
            }
        )
        return out_payload, EXIT_REFUSAL
    custody = None
    if profile not in contract_module.PROFILES:
        out_payload.update(status="REFUSED", reasons=["invalid_profile"], exit_code=EXIT_SCHEMA)
        return out_payload, EXIT_SCHEMA
    if profile == contract_module.PROFILE_REAL:
        if (root != REAL_ROOT / "masked" or lock != REAL_ROOT / "contract.json"
                or not (REAL_ROOT / "responses.json").is_file()):
            out_payload["reasons"] = ["missing_separate_custody"]
            return out_payload, EXIT_REFUSAL
    try:
        dataset = _local_dataset(root, profile)
        contract = _local_contract(root, artifact, dataset)
        if profile == contract_module.PROFILE_REAL:
            training = set(contract.split.revision_fit_cell_ids)
            for cell, row in zip(dataset.table.cell_ids, dataset.table.values, strict=True):
                if cell not in training and any(v != 0 and math.isfinite(v) for v in row):
                    out_payload["reasons"] = ["unmasked_nontraining_rows"]
                    return out_payload, EXIT_REFUSAL
        fit_dataset = fit_module.build_fit_dataset(
            dataset,
            panel=dose_module.load_erk_expression_panel(dataset, root),
            snapshot_digest=contract.data.digest,
            contract=contract,
            config=fit_module.FitConfig(profile_grid=0, n_starts=3),
        )
        if profile == contract_module.PROFILE_REAL:
            expected = artifact["expected"]
            custody = Custody(REAL_ROOT, contract.digest, expected["masked_support_digest"],
                              expected["observations_digest"])
            if custody.support != fit_dataset.holdout.digest or fit_dataset.holdout.responses.any():
                out_payload["reasons"] = ["invalid_masked_support"]
                return out_payload, EXIT_REFUSAL
        two_arm = fit_module.fit_two_arms(
            fit_dataset, config=fit_module.FitConfig(profile_grid=0, n_starts=3)
        )
        ledger = gate_module.UnsealLedger()
        report = gate_module.evaluate_gate_from_fit(
            fit_dataset,
            two_arm,
            config=gate_module.G2bConfig(),
            ledger=ledger,
            custody=custody,
        )
    except AlreadyOpened:
        out_payload.update(status="REFUSED", reasons=["one_shot_already_unsealed"],
                           exit_code=EXIT_REPLAY)
        return out_payload, EXIT_REPLAY
    except ContractError as error:
        code = (
            error.report.errors[0].code
            if getattr(error, "report", None) is not None and error.report.errors
            else "E-SCHEMA-001"
        )
        status = EXIT_SCHEMA if code in {"E-SCHEMA-001", "E-MAP-001", "E-CLAIM-001"} else EXIT_REFUSAL
        out_payload.update(
            {
                "status": gate_module.STATUS_NOT_TESTABLE,
                "exit_code": status,
                "reasons": [f"refused:{code}"],
                "detail": str(error)[:400],
            }
        )
        return out_payload, status
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        out_payload.update(status="REFUSED", reasons=["invalid_or_unavailable_custody_input"],
                           exit_code=EXIT_SCHEMA)
        return out_payload, EXIT_SCHEMA
    exit_code = {
        gate_module.STATUS_PASS: EXIT_OK,
        gate_module.STATUS_FAIL: EXIT_GATE,
        gate_module.STATUS_NOT_TESTABLE: EXIT_REFUSAL,
    }[report.status]
    out_payload.update(
        {
            "status": report.status,
            "exit_code": exit_code,
            "contract_digest": contract.digest,
            "dataset_digest": dataset.digest,
            "holdout_digest": report.observations_digest,
            "rule_digest": report.rule_digest,
            "criteria": [criterion.to_dict() for criterion in report.criteria],
            "bootstrap": None if report.bootstrap is None else report.bootstrap.to_dict(),
            "reasons": list(report.reasons),
            "ledger_count": ledger.count,
            "ledger_digest": ledger.digest,
            "report_digest": report.digest,
        }
    )
    return out_payload, exit_code


# ---------------------------------------------------------------------------
# CLI


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="verify_stage_o_3b.py",
        description=(
            "Offline deterministic verifier for the Stage O-3b two-arm amplitude "
            "revision (synthetic fixture by default; --root/--lock/--out for the "
            "local one-shot pilot)."
        ),
    )
    parser.add_argument(
        "--fixture", action="store_true",
        help="run the offline synthetic contract/recovery/refusal/gate/replay checks",
    )
    parser.add_argument(
        "--root", default=None,
        help="custodian-provisioned masked snapshot root (no sealed labels)",
    )
    parser.add_argument(
        "--lock", default=None,
        help="signed frozen contract artifact JSON for the local pilot",
    )
    parser.add_argument(
        "--out", default=None,
        help="JSON report path for the local pilot (a Markdown sibling is written)",
    )
    parser.add_argument(
        "--quiet", action="store_true", help="only print the summary line",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if not args.fixture and args.root is None:
        args.fixture = True
    try:
        if args.root is not None:
            payload, exit_code = _run_local(
                Path(args.root).expanduser().resolve(),
                None if args.lock is None else Path(args.lock).expanduser().resolve(),
                None if args.out is None else Path(args.out).expanduser().resolve(),
            )
            payload["exit_code"] = exit_code
            text = json.dumps(payload, indent=2, sort_keys=True)
            if args.out is not None and exit_code != EXIT_REPLAY:
                try:
                    _write_local_outputs(Path(args.out).expanduser().resolve(), payload)
                except FileExistsError:
                    print("report collision, existing files preserved", file=sys.stderr)
                    return EXIT_REPLAY
            if not args.quiet:
                print(text)
            print(
                f"stage-o-3b local gate: {payload['status']} (exit {exit_code})",
                file=sys.stderr,
            )
            return exit_code
        checks = run_checks()
    except ContractError as error:  # pragma: no cover - defensive boundary
        payload = {
            "schema": "cytoweave.stage_o.3b_verifier/v1",
            "status": "ERROR",
            "error": error.to_dict() if hasattr(error, "to_dict") else str(error),
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return EXIT_SCHEMA
    except Exception as error:  # pragma: no cover - unexpected internal error
        payload = {
            "schema": "cytoweave.stage_o.3b_verifier/v1",
            "status": "ERROR",
            "error": f"{type(error).__name__}: {error}",
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return EXIT_SCHEMA
    exit_code = _exit_code(checks)
    payload = {
        "schema": "cytoweave.stage_o.3b_verifier/v1",
        "status": "PASS" if exit_code == EXIT_OK else "FAIL",
        "exit_code": exit_code,
        "checks": checks,
        "counts": {
            "total": len(checks),
            "passed": sum(1 for check in checks if check["status"] == "PASS"),
            "failed": sum(1 for check in checks if check["status"] == "FAIL"),
        },
        "golden_vectors": {
            "weighted_quantiles": [
                {"quantile": level, "expected": expected}
                for (_values, _weights, level), expected in GOLDEN_QUANTILES
            ],
            "weighted_rmse": 0.5,
            "weighted_mae": 0.5,
            "q90_q10_width": 3.0,
            "lower_tail_weighted_mae": 0.5,
        },
        "digest": stable_digest({"checks": checks}),
        "boundaries": {
            "offline": True,
            "network_used": False,
            "real_data": False,
            "synthetic_only": True,
        },
    }
    text = json.dumps(payload, indent=2, sort_keys=True)
    if args.out is not None and args.fixture:
        try:
            output = Path(args.out).expanduser().resolve()
            if REAL_ROOT.resolve() in output.parents:
                return EXIT_REPLAY
            write_once(output, text + "\n")
        except FileExistsError:
            return EXIT_REPLAY
    if not args.quiet:
        print(text)
    print(
        f"stage-o-3b verifier: {payload['status']} "
        f"({payload['counts']['passed']}/{payload['counts']['total']} checks, "
        f"exit {exit_code})",
        file=sys.stderr,
    )
    return exit_code


if __name__ == "__main__":  # pragma: no cover - script entry point
    raise SystemExit(main())
