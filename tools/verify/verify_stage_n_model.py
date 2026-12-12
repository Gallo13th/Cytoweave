#!/usr/bin/env python3
"""Offline verifier for the Stage N-2 mechanistic ERK effective-AUC model.

The verifier exercises the complete offline path of
``docs/design/stage-n-erk-mechanistic.md`` §3-§5 on the committed N-1 synthetic
fixtures and the declared synthetic generator:

``FIXTURES``
    The committed N-1 pathway/drug fixtures load through the N-1 loaders, the
    aggregate policy reproduces the declared counts (10 cell lines, 6
    adjudicated RAF/MEK drugs, 34 cell-drug responses), the one classified drug
    without data stays ``UNADJUDICATED`` and the audit exclusions are surfaced.
``SPLIT``
    The 75/25 split is cell-line grouped, genotype stratified, deterministic,
    disjoint and covers the dataset exactly.
``FIT``
    Both declared variants fit by the closed-form least-squares solve with full
    rank on the declared synthetic data; the gauges are frozen
    (``b_intercept = a_d = b_BRAF_z = 0``), there are no per-cell parameters,
    two runs replay identically, and the too-small N-1 fixture returns a
    ``RANK_DEFICIENT`` refusal which refuses to predict.
``RECOVERY``
    On the declared synthetic truth the ``class_specific`` variant recovers the
    class-specific BRAF/KRAS/NRAS coefficients and wins the declared held-out
    RMSE selection; all three frozen claims adjudicate ``SUPPORTED`` with both
    observed and predicted intervals excluding zero.
``BASELINES``
    The selected model beats the per-drug and global training-mean baselines on
    the held-out cells, and a shuffled-response dataset reports
    ``NO_IMPROVEMENT`` instead of a success.
``NEGATIVE_CONTROLS``
    Shuffled responses, shuffled hotspot labels and random pathway features all
    pass with no supported claim (zero false-support tolerance).
``UNADJUDICATED``
    The unadjudicated MEK drug is excluded from fitting and surfaced in the MEK
    claim payload with its reason.
``DIGEST_REPLAY``
    Two independent pipeline runs produce byte-identical frozen reports, the
    report digest recomputes from its own payload and the payload carries no
    local path or URL.
``BOUNDARIES``
    The report is synthetic-only with causal/mechanism/absolute/time-resolved
    readiness false, ``network_used = False``, and the module imports no network
    package.

Exit codes:

* ``0`` -- every check passed;
* ``2`` -- strict-schema failure, unexpected exception or digest/serialization
  drift;
* ``3`` -- a declared recovery/refusal/control expectation did not hold.

Run from the repository root:

    PYTHONPATH=src python3 tools/verify/verify_stage_n_model.py --synthetic-smoke
    PYTHONPATH=src python3 tools/verify/verify_stage_n_model.py --synthetic-smoke \\
        --json /tmp/n2.json --markdown /tmp/n2.md

The optional ``--real-data-dir`` mode is local-only, offline and report-only; it
is never part of the CI smoke.
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import sys
from typing import Any

import cytoweave.stage_n_model as stage_n
from cytoweave.errors import ContractError
from cytoweave.specs import stable_digest


ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = ROOT / "src" / "cytoweave" / "stage_n_model.py"

VERIFIER_ID = "tools/verify/verify_stage_n_model.py"
REPORT_SCHEMA = "cytoweave.stage_n.model_verifier/v1"

EXIT_OK = 0
EXIT_SCHEMA = 2
EXIT_EXPECTATION = 3

#: Declared adjudication of the synthetic truth (design §5 literature claims).
EXPECTED_CLAIM_STATUSES: dict[str, str] = {
    "N-C01": stage_n.SUPPORTED,
    "N-C02": stage_n.SUPPORTED,
    "N-C03": stage_n.SUPPORTED,
}
EXPECTED_FIXTURE_COUNTS = {
    "cell_lines": 10,
    "drugs": 6,
    "observations": 34,
    "unadjudicated": 1,
}
UNADJUDICATED_FIXTURE_DRUG = "BRD-K00000011-001-01-1"


class CheckFailure(Exception):
    """A declared verifier expectation failed (exit code 3)."""


class SchemaFailure(Exception):
    """A strict-schema, serialization or determinism expectation failed (exit 2)."""


def _record(
    checks: list[dict[str, Any]],
    check_id: str,
    passed: bool,
    observed: Any,
    detail: str = "",
) -> None:
    checks.append(
        {
            "check": check_id,
            "status": "PASS" if passed else "FAIL",
            "observed": observed,
            "detail": detail,
        }
    )
    if not passed:
        raise CheckFailure(f"{check_id} failed: {detail or 'declared expectation not met'}")


def _config(n_bootstrap: int) -> stage_n.ModelConfig:
    return stage_n.ModelConfig(n_bootstrap=n_bootstrap)


def check_fixtures(checks: list[dict[str, Any]]) -> stage_n.ModelDataset:
    dataset = stage_n.load_fixture_dataset()
    reloaded = stage_n.load_fixture_dataset()
    if dataset.digest != reloaded.digest:
        raise SchemaFailure("the N-1 fixture dataset digest is not stable")
    counts = {
        "cell_lines": len(dataset.cells),
        "drugs": len(dataset.drugs),
        "observations": len(dataset.observations),
        "unadjudicated": len(dataset.unadjudicated),
    }
    if counts != EXPECTED_FIXTURE_COUNTS:
        raise CheckFailure(f"fixture counts drifted: {counts}")
    if dataset.transform != stage_n.TRANSFORM_IDENTITY:
        raise CheckFailure("the fixture path must model the bounded response directly")
    if dataset.source_kind != stage_n.SOURCE_SYNTHETIC_FIXTURE:
        raise CheckFailure("the fixture dataset lost its synthetic provenance")
    if dataset.source_summary.get("real_data") is not False:
        raise CheckFailure("the committed fixture is not marked synthetic")
    if dataset.source_summary.get("network_used") is not False:
        raise CheckFailure("the committed fixture records network use")
    if UNADJUDICATED_FIXTURE_DRUG not in {
        item.broad_id for item in dataset.unadjudicated
    }:
        raise CheckFailure("the classified drug without data is not surfaced")
    if UNADJUDICATED_FIXTURE_DRUG in set(dataset.drug_ids):
        raise CheckFailure("an unadjudicated drug entered the fit table")
    kinds = {item.kind: item.count for item in dataset.excluded}
    if kinds.get(stage_n.EXCLUSION_FAILED_STR) != 2:
        raise CheckFailure(f"STR-profiling exclusions drifted: {kinds}")
    _record(
        checks, "FIXTURES", True,
        {
            "counts": counts,
            "dataset_digest": dataset.digest,
            "transform": dataset.transform,
            "excluded": kinds,
            "unadjudicated": [item.to_dict() for item in dataset.unadjudicated],
        },
    )
    return dataset


def check_split(
    checks: list[dict[str, Any]],
    synthetic: stage_n.ModelDataset,
) -> stage_n.SplitPlan:
    plan = stage_n.group_splits(synthetic, seed=stage_n.DEFAULT_SEED,
                                validation_fraction=0.25)
    replay = stage_n.group_splits(synthetic, seed=stage_n.DEFAULT_SEED,
                                  validation_fraction=0.25)
    if plan.digest != replay.digest:
        raise SchemaFailure("the split plan digest is not deterministic")
    if plan.train_set & plan.validation_set:
        raise CheckFailure("a cell line appears on both split sides")
    if plan.train_set | plan.validation_set != set(synthetic.cell_line_ids):
        raise CheckFailure("the split does not cover the dataset exactly")
    strata: dict[str, int] = {}
    for cell in synthetic.cells:
        key = stage_n.genotype_key(cell)
        strata[key] = strata.get(key, 0) + 1
    validated = 0
    for allocation in plan.allocations:
        if allocation.n_cells != strata.get(allocation.key):
            raise CheckFailure(f"stratum {allocation.key!r} is mis-sized")
        if allocation.n_cells > 1 and allocation.n_validation < 1:
            raise CheckFailure(f"stratum {allocation.key!r} has no held-out cell")
        validated += allocation.n_validation
    if validated != len(plan.validation_cell_lines):
        raise CheckFailure("the stratum allocations do not explain the held-out set")
    train_pairs = {
        (item.depmap_id, item.broad_id) for item in synthetic.observations
        if item.depmap_id in plan.train_set
    }
    validation_pairs = {
        (item.depmap_id, item.broad_id) for item in synthetic.observations
        if item.depmap_id in plan.validation_set
    }
    if train_pairs & validation_pairs:
        raise CheckFailure("a cell-drug pair leaked across the split")
    if len(validation_pairs) != len(plan.validation_cell_lines) * len(synthetic.drugs):
        raise CheckFailure("the held-out side is not a complete cell-line group")
    _record(
        checks, "SPLIT", True,
        {
            "strategy": plan.strategy,
            "n_train_cell_lines": len(plan.train_cell_lines),
            "n_validation_cell_lines": len(plan.validation_cell_lines),
            "allocations": [item.to_dict() for item in plan.allocations],
            "digest": plan.digest,
        },
    )
    return plan


def check_fit(
    checks: list[dict[str, Any]],
    synthetic: stage_n.ModelDataset,
    fixture: stage_n.ModelDataset,
    plan: stage_n.SplitPlan,
    config: stage_n.ModelConfig,
) -> dict[str, stage_n.MechanisticFit]:
    fits: dict[str, stage_n.MechanisticFit] = {}
    for variant in ("shared", "class_specific"):
        fit = stage_n.fit_mechanistic_model(synthetic, plan, variant, config=config)
        fits[variant] = fit
        if fit.status != stage_n.FIT_OK or fit.rank != fit.n_parameters:
            raise CheckFailure(f"{variant} fit is not full-rank: {fit.status}")
        for group in fit.groups:
            if fit.activity[group]["b_intercept"] != 0.0:
                raise CheckFailure("the b_intercept gauge is not frozen at zero")
            if fit.activity[group]["b_BRAF_z"] != 0.0:
                raise CheckFailure("the BRAF expression coefficient is not fixed at zero")
        if any(drug.drug_offset_a != 0.0 for drug in fit.drugs):
            raise CheckFailure("the drug offset gauge is not frozen at zero")
        if fit.n_activity_parameters != 9 * len(fit.groups):
            raise CheckFailure("the activity parameter count is not the declared one")
        if fit.n_drug_parameters != len(synthetic.drugs):
            raise CheckFailure("the drug parameter count is not the declared one")
        if fit.n_parameters != fit.n_activity_parameters + fit.n_drug_parameters:
            raise CheckFailure("per-cell parameters would break the declared count")
        if "identifiable_drug_combination" not in fit.gauge:
            raise CheckFailure("the fit does not declare the drug-parameter gauge")
        replay = stage_n.fit_mechanistic_model(synthetic, plan, variant, config=config)
        if replay.digest != fit.digest:
            raise SchemaFailure(f"{variant} fit does not replay deterministically")
    fixture_plan = stage_n.group_splits(fixture, seed=config.seed)
    refused = stage_n.fit_mechanistic_model(fixture, fixture_plan, "shared",
                                            config=config)
    if refused.status != stage_n.FIT_RANK_DEFICIENT:
        raise CheckFailure(f"the too-small fixture fit did not refuse: {refused.status}")
    try:
        stage_n.predict_dataset(fixture, refused, fixture_plan)
    except ContractError:
        pass
    else:
        raise CheckFailure("a refused fit emitted predictions")
    _record(
        checks, "FIT", True,
        {
            "shared": {"status": fits["shared"].status,
                       "rank": fits["shared"].rank,
                       "n_parameters": fits["shared"].n_parameters},
            "class_specific": {"status": fits["class_specific"].status,
                               "rank": fits["class_specific"].rank,
                               "groups": list(fits["class_specific"].groups)},
            "gauges": {"b_intercept": 0.0, "drug_offset_a": 0.0,
                       "b_BRAF_z": 0.0},
            "fixture_refusal": refused.status,
            "predict_refused": True,
        },
    )
    return fits


def check_recovery(
    checks: list[dict[str, Any]],
    report: stage_n.ModelReport,
    synthetic: stage_n.ModelDataset,
) -> None:
    truth = synthetic.source_summary["synthetic_truth"]["mutation_truth"]
    if report.selected_variant != "class_specific":
        raise CheckFailure(
            f"the declared selection rule did not select class_specific: "
            f"{report.selected_variant}"
        )
    fit = report.selected.fit
    for group in fit.groups:
        for gene in stage_n.HOTSPOT_GENES:
            name = stage_n.MUTATION_COEFFICIENT_PARAMETERS[gene]
            expected = truth[group][gene]  # type: ignore[index]
            observed = fit.activity[group][name]
            if abs(observed - expected) > 0.2:
                raise CheckFailure(
                    f"the {group}/{gene} coefficient was not recovered: "
                    f"{observed:.3f} vs {expected:.3f}"
                )
    claims = {claim.claim_id: claim for claim in report.claims}
    if set(claims) != set(EXPECTED_CLAIM_STATUSES):
        raise CheckFailure(f"the frozen claim set drifted: {sorted(claims)}")
    for claim_id, expected_status in EXPECTED_CLAIM_STATUSES.items():
        claim = claims[claim_id]
        if claim.status != expected_status:
            raise CheckFailure(
                f"{claim_id} is {claim.status}, expected {expected_status}"
            )
        if claim.observed_ci is None or claim.observed_ci[1] >= 0.0:
            raise CheckFailure(f"{claim_id} observed interval does not exclude zero")
        if claim.predicted_ci is None or claim.predicted_ci[1] >= 0.0:
            raise CheckFailure(f"{claim_id} predicted interval does not exclude zero")
        if claim.observed_diff is None or claim.observed_diff >= 0.0:
            raise CheckFailure(f"{claim_id} observed direction is wrong")
        if claim.predicted_diff is None or claim.predicted_diff >= 0.0:
            raise CheckFailure(f"{claim_id} predicted direction is wrong")
        if claim.n_mutant_cells < stage_n.DEFAULT_MIN_GROUP_CELLS:
            raise CheckFailure(f"{claim_id} mutant group below the declared minimum")
    _record(
        checks, "RECOVERY", True,
        {
            "selected_variant": report.selected_variant,
            "coefficient_tolerance": 0.2,
            "claims": [
                {
                    "claim_id": claim.claim_id,
                    "status": claim.status,
                    "observed_diff": claim.observed_diff,
                    "observed_ci": list(claim.observed_ci or ()),
                    "predicted_diff": claim.predicted_diff,
                    "predicted_ci": list(claim.predicted_ci or ()),
                    "n_mutant_cells": claim.n_mutant_cells,
                    "n_wild_type_cells": claim.n_wild_type_cells,
                }
                for claim in report.claims
            ],
        },
    )


def check_baselines(
    checks: list[dict[str, Any]],
    report: stage_n.ModelReport,
    synthetic: stage_n.ModelDataset,
    config: stage_n.ModelConfig,
) -> None:
    evaluation = report.selected.evaluation
    if evaluation is None:
        raise CheckFailure("the selected variant has no held-out evaluation")
    if evaluation.status != stage_n.IMPROVEMENT:
        raise CheckFailure(f"the selected model did not beat the baselines: "
                           f"{evaluation.status}")
    if not evaluation.beats_per_drug_baseline or not evaluation.beats_global_baseline:
        raise CheckFailure("the model did not beat both declared baselines")
    if evaluation.model.rmse is None or evaluation.baseline_per_drug.rmse is None:
        raise CheckFailure("the held-out metrics are missing")
    if not evaluation.model.rmse < evaluation.baseline_per_drug.rmse:
        raise CheckFailure("model RMSE is not below the per-drug mean baseline")
    if evaluation.model.n != evaluation.baseline_per_drug.n:
        raise CheckFailure("the baselines were not scored on the same observations")
    if evaluation.model.n_cells != len(report.split.validation_cell_lines):
        raise CheckFailure("the evaluation does not cover the held-out cell lines")
    control = stage_n._permuted_response_dataset(synthetic, 424242)
    control_plan = stage_n.group_splits(control, seed=config.seed)
    control_fit = stage_n.fit_mechanistic_model(control, control_plan, "shared",
                                                config=config)
    control_predictions = stage_n.predict_dataset(control, control_fit, control_plan)
    control_evaluation = stage_n.evaluate_predictions(
        control_predictions, control, control_fit, config=config
    )
    if control_evaluation.status != stage_n.NO_IMPROVEMENT:
        raise CheckFailure("a shuffled-response model reported NO_IMPROVEMENT incorrectly")
    _record(
        checks, "BASELINES", True,
        {
            "status": evaluation.status,
            "model_rmse": evaluation.model.rmse,
            "per_drug_baseline_rmse": evaluation.baseline_per_drug.rmse,
            "global_baseline_rmse": evaluation.baseline_global.rmse,
            "delta_per_drug_rmse": evaluation.delta_per_drug_rmse,
            "shuffled_response_status": control_evaluation.status,
            "n_validation_observations": evaluation.model.n,
            "by_class": {
                key: value.rmse for key, value in evaluation.by_class.items()
            },
        },
    )


def check_negative_controls(
    checks: list[dict[str, Any]],
    report: stage_n.ModelReport,
) -> None:
    controls = report.negative_controls
    if not controls.passed:
        raise CheckFailure("the negative controls reported false support")
    expected = {
        "shuffled_response_labels",
        "shuffled_mutation_labels",
        "random_pathway_features",
    }
    if {case.control_id for case in controls.cases} != expected:
        raise CheckFailure("the declared negative-control set drifted")
    for case in controls.cases:
        if not case.passed or case.supported_claim_ids:
            raise CheckFailure(f"control {case.control_id!r} produced false support")
        if any(claim.status == stage_n.SUPPORTED for claim in case.claims):
            raise CheckFailure(f"control {case.control_id!r} supported a claim")
        if case.dataset_digest == report.dataset_digest:
            raise CheckFailure(f"control {case.control_id!r} reused the real dataset")
    if controls.policy.get("false_support_tolerance") != 0:
        raise CheckFailure("the declared false-support tolerance is not zero")
    _record(
        checks, "NEGATIVE_CONTROLS", True,
        {
            "passed": controls.passed,
            "cases": [
                {
                    "control_id": case.control_id,
                    "fit_status": case.fit_status,
                    "passed": case.passed,
                    "supported_claim_ids": list(case.supported_claim_ids),
                }
                for case in controls.cases
            ],
            "false_support_tolerance": 0,
        },
    )


def check_unadjudicated(
    checks: list[dict[str, Any]],
    fixture_report: stage_n.ModelReport,
    fixture: stage_n.ModelDataset,
) -> None:
    if UNADJUDICATED_FIXTURE_DRUG in set(fixture.drug_ids):
        raise CheckFailure("an unadjudicated drug was admitted to the fit table")
    unadjudicated = {
        item.broad_id: item for item in fixture_report.unadjudicated
    }
    if UNADJUDICATED_FIXTURE_DRUG not in unadjudicated:
        raise CheckFailure("the unadjudicated module drug is missing from the report")
    if unadjudicated[UNADJUDICATED_FIXTURE_DRUG].reasons != (
        "no_dose_response_data",
    ):
        raise CheckFailure("the unadjudicated reason drifted")
    claims = {claim.claim_id: claim for claim in fixture_report.claims}
    for claim_id in ("N-C02", "N-C03"):
        if UNADJUDICATED_FIXTURE_DRUG not in claims[claim_id].unadjudicated_module_drugs:
            raise CheckFailure(
                f"the {claim_id} MEK claim does not surface the unadjudicated MEK drug"
            )
    if fixture_report.readiness.prediction_ready is not False:
        raise CheckFailure("the refused fixture fit is marked prediction-ready")
    for claim in fixture_report.claims:
        if claim.status != stage_n.NOT_TESTABLE:
            raise CheckFailure("a refused fixture claim is not NOT_TESTABLE")
        if claim.reasons != ("fit_refused",):
            raise CheckFailure("a refused fixture claim has the wrong reason")
    _record(
        checks, "UNADJUDICATED", True,
        {
            "drug": UNADJUDICATED_FIXTURE_DRUG,
            "reasons": list(unadjudicated[UNADJUDICATED_FIXTURE_DRUG].reasons),
            "excluded_from_fit": True,
            "fixture_claim_statuses": {
                claim.claim_id: claim.status for claim in fixture_report.claims
            },
        },
    )


def check_digest_replay(
    checks: list[dict[str, Any]],
    synthetic: stage_n.ModelDataset,
    report: stage_n.ModelReport,
    config: stage_n.ModelConfig,
) -> None:
    replay = stage_n.run_model_pipeline(
        stage_n.simulate_synthetic_dataset(), config=config
    )
    if replay.digest != report.digest:
        raise SchemaFailure("two independent pipeline runs did not replay identically")
    if replay.dataset_digest != report.dataset_digest:
        raise SchemaFailure("the generated dataset digest is not deterministic")
    payload = report.to_dict()
    body = dict(payload)
    digest = body.pop("digest")
    if stable_digest(body) != digest:
        raise SchemaFailure("the report digest does not recompute from its payload")
    encoded = json.dumps(payload, sort_keys=True)
    for marker in ("/Users/", "\\\\Users", "tests/fixtures", "file://",
                   "http://", "https://"):
        if marker in encoded:
            raise CheckFailure(f"the report payload carries the path/URL marker {marker!r}")
    claim_digests = [claim.digest for claim in report.claims]
    if any(len(item) != 64 for item in claim_digests):
        raise SchemaFailure("a claim digest is not a SHA-256 value")
    if report.dataset_digest != synthetic.digest:
        raise CheckFailure("the report is bound to a different dataset")
    _record(
        checks, "DIGEST_REPLAY", True,
        {
            "report_digest": report.digest,
            "dataset_digest": report.dataset_digest,
            "replayed": True,
            "claim_digests": claim_digests,
        },
    )


def check_boundaries(
    checks: list[dict[str, Any]],
    report: stage_n.ModelReport,
) -> None:
    source = MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    leaked = sorted(imported & set(stage_n.FORBIDDEN_NETWORK_MODULES))
    if leaked:
        raise CheckFailure(f"the model module imports network packages: {leaked}")
    readiness = report.readiness
    if not readiness.synthetic_only or readiness.real_data:
        raise CheckFailure("the smoke report is not synthetic-only")
    for name in (
        "mechanism_claim_ready",
        "causal_claim_ready",
        "absolute_claim_ready",
        "time_resolved_claim_ready",
        "network_used",
        "per_cell_parameters",
        "black_box",
    ):
        if getattr(readiness, name) is not False:
            raise CheckFailure(f"the readiness flag {name!r} is not closed")
    for key in (
        "train_fold_zscore_only",
        "no_per_cell_parameters",
        "no_black_box",
        "baselines_required",
        "claims_preregistered",
        "negative_controls_required",
        "unadjudicated_excluded",
        "no_absolute_concentration_claim",
        "no_time_resolved_claim",
        "no_causal_claim",
    ):
        if report.policy.get(key) is not True:
            raise CheckFailure(f"the policy flag {key!r} is not frozen true")
    if report.policy.get("network_used") is not False:
        raise CheckFailure("the policy records network use")
    if report.policy.get("model_formula") != stage_n.MODEL_FORMULA:
        raise CheckFailure("the report formula drifted from the declared one")
    if stage_n.OBSERVATION_MODEL not in report.policy["observation_model"]:
        raise CheckFailure("the observation model is not the declared one")
    if stage_n.FIT_METHOD != "closed_form_svd_least_squares":
        raise CheckFailure("the fit method is not the declared closed-form solve")
    for forbidden in ("time_resolved_dynamics", "causal_effect", "clinical_benefit",
                      "absolute_concentration", "black_box_prediction",
                      "per_cell_parameters"):
        if forbidden not in stage_n.FORBIDDEN_CLAIMS:
            raise CheckFailure(f"the forbidden claim {forbidden!r} is not declared")
    _record(
        checks, "BOUNDARIES", True,
        {
            "synthetic_only": True,
            "readiness": readiness.to_dict(),
            "network_imports": sorted(imported & set(stage_n.FORBIDDEN_NETWORK_MODULES)),
            "network_used": False,
            "model_formula": report.policy["model_formula"],
            "fit_method": stage_n.FIT_METHOD,
        },
    )


def check_optional_real(
    checks: list[dict[str, Any]],
    data_dir: Path,
    n_bootstrap: int,
) -> None:
    report = stage_n.run_real(
        data_dir, config=_config(max(60, n_bootstrap // 2))
    )
    evaluation = report.selected.evaluation
    claims = {claim.claim_id: claim.status for claim in report.claims}
    if report.readiness.real_data is not True or report.readiness.synthetic_only:
        raise CheckFailure("the real report has the wrong provenance")
    if report.readiness.network_used:
        raise CheckFailure("the real report records network use")
    _record(
        checks, "REAL_LOCAL", True,
        {
            "source_kind": report.source_kind,
            "transform": report.transform,
            "selected_variant": report.selected_variant,
            "fit_status": report.selected.fit.status,
            "metrics": None if evaluation is None else {
                "status": evaluation.status,
                "model_rmse": evaluation.model.rmse,
                "per_drug_baseline_rmse": evaluation.baseline_per_drug.rmse,
                "raw_rmse": evaluation.model.raw_rmse,
            },
            "claims": claims,
            "report_digest": report.digest,
            "n_cell_lines": len(report.split.train_cell_lines)
            + len(report.split.validation_cell_lines),
        },
    )


def write_markdown(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Stage N-2 model verifier",
        "",
        f"- status: **{summary['status']}**",
        f"- exit code: {summary['exit_code']}",
        f"- synthetic only: {summary['synthetic_only']}",
        f"- network used: {summary['network_used']}",
        "",
        "| check | status |",
        "|---|---|",
    ]
    for item in summary.get("checks", []):
        lines.append(f"| {item['check']} | {item['status']} |")
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline Stage N-2 mechanistic effective-AUC model verifier.",
    )
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="run the offline synthetic end-to-end smoke (required)",
    )
    parser.add_argument(
        "--json", type=Path, default=None,
        help="write the verifier JSON report to this path",
    )
    parser.add_argument(
        "--markdown", type=Path, default=None,
        help="write the verifier Markdown report to this path",
    )
    parser.add_argument(
        "--n-bootstrap", type=int, default=120,
        help="declared bootstrap budget for the synthetic run (>= 20)",
    )
    parser.add_argument(
        "--real-data-dir", type=Path, default=None,
        help="optional local-only PRISM/DepMap data root (never used by CI)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    arguments = parser.parse_args(argv)
    if not arguments.synthetic_smoke:
        parser.error("--synthetic-smoke is required: the offline verifier has no "
                     "network or default real-data mode")
    checks: list[dict[str, Any]] = []
    summary: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "verifier_id": VERIFIER_ID,
        "synthetic_only": arguments.real_data_dir is None,
        "real_data": arguments.real_data_dir is not None,
        "network_used": False,
        "command": [
            "verify_stage_n_model.py",
            *list(sys.argv[1:] if argv is None else argv),
        ],
    }
    config = _config(max(20, arguments.n_bootstrap))
    try:
        fixture = check_fixtures(checks)
        synthetic = stage_n.simulate_synthetic_dataset()
        plan = check_split(checks, synthetic)
        check_fit(checks, synthetic, fixture, plan, config)
        report = stage_n.run_model_pipeline(synthetic, config=config)
        fixture_report = stage_n.run_model_pipeline(fixture, config=config)
        check_recovery(checks, report, synthetic)
        check_baselines(checks, report, synthetic, config)
        check_negative_controls(checks, report)
        check_unadjudicated(checks, fixture_report, fixture)
        check_digest_replay(checks, synthetic, report, config)
        check_boundaries(checks, report)
        if arguments.real_data_dir is not None:
            check_optional_real(checks, arguments.real_data_dir, arguments.n_bootstrap)
    except CheckFailure as exc:
        summary.update({"status": "FAIL", "exit_code": EXIT_EXPECTATION,
                        "reason": str(exc), "checks": checks})
        _emit(summary, arguments)
        return EXIT_EXPECTATION
    except SchemaFailure as exc:
        summary.update({"status": "FAIL", "exit_code": EXIT_SCHEMA,
                        "reason": str(exc), "checks": checks})
        _emit(summary, arguments)
        return EXIT_SCHEMA
    except (ContractError, ValueError, AssertionError) as exc:
        summary.update({"status": "FAIL", "exit_code": EXIT_SCHEMA,
                        "reason": f"{type(exc).__name__}: {exc}", "checks": checks})
        _emit(summary, arguments)
        return EXIT_SCHEMA
    summary.update({"status": "PASS", "exit_code": EXIT_OK, "checks": checks})
    _emit(summary, arguments)
    return EXIT_OK


def _emit(summary: dict[str, Any], arguments: argparse.Namespace) -> None:
    if arguments.json is not None:
        arguments.json.parent.mkdir(parents=True, exist_ok=True)
        arguments.json.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    if arguments.markdown is not None:
        write_markdown(arguments.markdown, summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
