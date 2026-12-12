#!/usr/bin/env python3
"""Offline verifier for the Stage O-3 ERK dose pilot and the G2 amplitude gate.

The tool exercises the complete offline O-3 behaviour of
``docs/design/stage-o-multi-module-pathways.md`` §4 and §6 on the
self-authored synthetic generator and the committed O-1 fixture: the declared
mechanistic dose model, the O-2 feature/drug contract, weighted Huber fitting,
the unregularised rank and per-parameter profiles, the refusals, the declared
baselines, the three pre-registered G2 criteria, digest replay and the
local-only / synthetic-only boundary.  It determines no real result, opens no
network connection, touches no real PRISM/DepMap bytes and writes nothing into
the repository.

Checks (all must pass):

``CONTRACT``
    The feature set is exactly the O-2 ERK module's three hotspot and seven
    expression inputs in declaration order, the ``BRAF`` expression proxy keeps
    the O-2 declared zero coefficient, the parameter inventory has no per-drug
    intercept / per-cell parameter / black-box component, and RAF/MEK remain
    traceable to two distinct O-2 target nodes.
``RECOVERY``
    On the model-consistent synthetic pilot at low noise the fit reaches
    ``FIT`` with a full-rank unregularised prediction Jacobian and a consistent
    multi-start; every declared parameter is published and the recovered
    coefficients, log-potencies, Hill exponents, saturation and amplitude stay
    inside the declared tolerance of the truth; the G2 gate passes.
``REFUSAL``
    A collapsed-feature synthetic dataset returns ``FIT_RANK_DEFICIENT`` with
    every fitted parameter refused and no point estimate published; a
    one-drug dataset refuses before the gate with ``INSUFFICIENT_DATA`` and a
    ``NOT_EVALUATED`` gate (no silent answer).
``GATE``
    The clean synthetic pilot passes all three G2 criteria on exactly the same
    holdout observations as the declared baselines, while a pilot generated
    with per-drug amplitudes the shared-``gP`` model cannot represent fails the
    gate honestly; the carrier-zero baseline is exactly zero and the
    per-drug-per-dose baseline is the training-fold mean.
``REPLAY``
    Two independent runs produce byte-identical dataset/fit/prediction/gate/
    report digests, and the report payload round-trips through JSON.
``FIXTURE``
    The committed O-1 synthetic fixture plus a self-authored expression panel
    builds a deterministic ERK pilot dataset that refuses below the declared
    ten-cell admission floor (the fixture is far too small for a real claim).
``BOUNDARIES``
    The module imports no network package, the synthetic path runs with sockets
    disabled, the report is synthetic-only with ``network_used=false``, carries
    no local path and no per-row payload, and every forbidden claim is closed.

Exit codes:

* ``0`` -- every check passed;
* ``2`` -- strict-schema / serialization drift or an unexpected exception;
* ``3`` -- a recovery expectation did not hold;
* ``4`` -- a refusal expectation did not hold;
* ``5`` -- a G2 gate / baseline expectation did not hold;
* ``6`` -- a replay expectation did not hold;
* ``7`` -- a boundary or fixture expectation did not hold.

Run from the repository root (offline):

    PYTHONPATH=src python3 tools/verify/verify_stage_o_dose.py --synthetic-smoke
    PYTHONPATH=src python3 tools/verify/verify_stage_o_dose.py --synthetic-smoke --json /tmp/o3.json
    PYTHONPATH=src python3 tools/verify/verify_stage_o_dose.py --fixture
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import replace
import json
from pathlib import Path
import socket
import sys
from typing import Any
from unittest import mock

from cytoweave.errors import ContractError
from cytoweave.specs import stable_digest
import cytoweave.stage_o_dose as dose
from cytoweave.stage_o_data import load_fixture_dataset


ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = ROOT / "src" / "cytoweave" / "stage_o_dose.py"

#: Fast but structurally identical verifier configurations.
MODEL_CONFIG = dose.DoseModelConfig(max_nfev=200, profile_grid=3, profile_max_nfev=20)
SYNTHETIC_CONFIG = dose.SyntheticConfig(n_cells=60, noise_sigma=0.05)

EXIT_OK = 0
EXIT_SCHEMA = 2
EXIT_RECOVERY = 3
EXIT_REFUSAL = 4
EXIT_GATE = 5
EXIT_REPLAY = 6
EXIT_BOUNDARY = 7

EXIT_BY_GROUP = {
    "CONTRACT": EXIT_SCHEMA,
    "RECOVERY": EXIT_RECOVERY,
    "REFUSAL": EXIT_REFUSAL,
    "GATE": EXIT_GATE,
    "REPLAY": EXIT_REPLAY,
    "FIXTURE": EXIT_BOUNDARY,
    "BOUNDARIES": EXIT_BOUNDARY,
}


def _check(group: str, name: str, ok: bool, detail: str) -> dict[str, Any]:
    return {"group": group, "check": name, "status": "PASS" if ok else "FAIL",
            "detail": detail}


_CACHE: dict[str, Any] = {}


def _synthetic_report() -> tuple[dose.PilotReport, dose.SyntheticTruth]:
    if "synthetic" not in _CACHE:
        _CACHE["synthetic"] = dose.run_synthetic_pilot(
            config=SYNTHETIC_CONFIG, model_config=MODEL_CONFIG
        )
    return _CACHE["synthetic"]


def _misspecified_report() -> dose.PilotReport:
    if "misspecified" in _CACHE:
        return _CACHE["misspecified"]
    truth = dose.DEFAULT_SYNTHETIC_TRUTH
    drugs = sorted(truth.log10_potency)
    amplitudes = {compound_id: 1.0 for compound_id in drugs}
    amplitudes[drugs[0]] = 0.25
    amplitudes[drugs[1]] = 2.2
    misspecified = replace(truth, drug_amplitude=amplitudes, noise_sigma=0.02)
    dataset = dose.simulate_synthetic_dataset(
        config=SYNTHETIC_CONFIG, truth=misspecified
    )
    _CACHE["misspecified"] = dose.run_pilot(dataset, config=MODEL_CONFIG)
    return _CACHE["misspecified"]


def _collapsed_features(dataset: dose.DoseDataset) -> dose.DoseDataset:
    first = dataset.features.cells[0]
    cells = tuple(
        replace(cell, values=first.values, missing_inputs=(), imputed_inputs=())
        for cell in dataset.features.cells
    )
    return replace(dataset, features=replace(dataset.features, cells=cells))


def _one_drug_dataset(dataset: dose.DoseDataset) -> dose.DoseDataset:
    drug = dataset.drugs[0]
    train_mask = [compound == drug.compound_id for compound in dataset.train.compound_ids]
    holdout_mask = [
        compound == drug.compound_id for compound in dataset.holdout.compound_ids
    ]

    def subset(table, mask):
        return dose.ObservationTable(
            schema=dose.OBSERVATION_SCHEMA,
            cell_ids=tuple(
                cell for cell, keep in zip(table.cell_ids, mask, strict=True) if keep
            ),
            compound_ids=tuple(
                compound for compound, keep in zip(table.compound_ids, mask, strict=True)
                if keep
            ),
            drug_classes=tuple(
                item for item, keep in zip(table.drug_classes, mask, strict=True) if keep
            ),
            screen_ids=tuple(
                screen for screen, keep in zip(table.screen_ids, mask, strict=True) if keep
            ),
            doses_uM=table.doses_uM[mask],
            responses=table.responses[mask],
            weights=table.weights[mask],
        )

    return replace(
        dataset,
        drugs=(drug,),
        train=subset(dataset.train, train_mask),
        holdout=subset(dataset.holdout, holdout_mask),
    )


def _checks_contract() -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    specs = dose.ERK_FEATURE_SPECS
    spec_ids = tuple(spec.input_id for spec in specs)
    expected_ids = (
        "erk_braf_hotspot", "erk_kras_hotspot", "erk_nras_hotspot",
        "erk_egfr_expression_z", "erk_braf_expression_z", "erk_raf1_expression_z",
        "erk_map2k1_expression_z", "erk_mapk1_expression_z",
        "erk_mapk3_expression_z", "erk_dusp6_expression_z",
    )
    checks.append(_check(
        "CONTRACT", "o2_feature_order",
        spec_ids == dose.FEATURE_IDS and spec_ids == expected_ids,
        f"{len(specs)} declared O-2 ERK inputs in declaration order",
    ))
    braf = next(spec for spec in specs if spec.input_id == "erk_braf_expression_z")
    checks.append(_check(
        "CONTRACT", "braf_expression_fixed_by_o2",
        braf.fixed_coefficient == 0.0 and not braf.fitted,
        "O-2 declares the BRAF expression proxy as not a fitted coefficient",
    ))
    report, _truth = _synthetic_report()
    dataset = report.dataset
    specs = dose.build_parameter_specs(dataset.drugs)
    roles = [spec.role for spec in specs]
    checks.append(_check(
        "CONTRACT", "parameter_inventory",
        roles.count("pathway_input_gain") == len(dose.FEATURE_IDS)
        and roles.count("drug_log10_potency") == len(dataset.drugs)
        and roles.count("drug_hill_exponent") == 2
        and roles.count("readout_saturation") == 1
        and roles.count("readout_amplitude") == 1
        and not set(roles) & {
            "per_drug_intercept", "per_cell_parameter", "black_box"
        },
        f"{len(specs)} declared parameters, no forbidden role",
    ))
    checks.append(_check(
        "CONTRACT", "distinct_target_nodes",
        dose.TARGET_NODE_BY_CLASS == {"mek_inhibitor": "MEK", "raf_inhibitor": "RAF"}
        and dose.TARGET_NODE_BY_CLASS["mek_inhibitor"]
        != dose.TARGET_NODE_BY_CLASS["raf_inhibitor"],
        "RAF and MEK remain two distinct O-2 target nodes",
    ))
    return checks


def _checks_recovery() -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    report, truth = _synthetic_report()
    checks.append(_check(
        "RECOVERY", "synthetic_gate_pass",
        report.status == dose.PILOT_G2_PASS
        and report.gate.status == dose.GATE_PASS,
        f"pilot status={report.status}, gate={report.gate.status}",
    ))
    checks.append(_check(
        "RECOVERY", "fit_converged_full_rank",
        report.fit.status == dose.FIT_OK
        and not report.fit.rank.rank_deficient
        and report.fit.rank.effective_rank == report.fit.rank.n_parameters
        and report.fit.multistart_consistent,
        (
            f"fit={report.fit.status}, rank="
            f"{report.fit.rank.effective_rank}/{report.fit.rank.n_parameters}, "
            f"condition={report.fit.rank.condition_number:.3f}"
        ),
    ))
    recovery = dose.recovery_metrics(report.fit, truth)
    feature_errors = [
        value for value in recovery["feature_abs_error"].values() if value is not None
    ]
    potency_errors = [
        value for value in recovery["potency_abs_error"].values() if value is not None
    ]
    hill_errors = [
        value for value in recovery["hill_abs_error"].values() if value is not None
    ]
    checks.append(_check(
        "RECOVERY", "parameter_recovery",
        bool(feature_errors) and max(feature_errors) < 0.1
        and bool(potency_errors) and max(potency_errors) < 0.1
        and bool(hill_errors) and max(hill_errors) < 0.2
        and recovery["gamma_abs_error"] is not None
        and recovery["gamma_abs_error"] < 1.0
        and recovery["gp_abs_error"] is not None
        and recovery["gp_abs_error"] < 0.2,
        (
            f"max |b error|={max(feature_errors):.4f}, "
            f"max |log10K error|={max(potency_errors):.4f}, "
            f"max |n error|={max(hill_errors):.4f}, "
            f"|gamma error|={recovery['gamma_abs_error']:.4f}, "
            f"|gP error|={recovery['gp_abs_error']:.4f}"
        ),
    ))
    checks.append(_check(
        "RECOVERY", "all_parameters_published",
        not report.fit.refused_parameter_ids
        and report.readiness.g3_analysis_complete
        and report.readiness.g3_parameter_ready
        and report.readiness.wave2_unlocked,
        (
            f"published={len(report.fit.published_parameter_ids)}/"
            f"{report.fit.n_free_parameters}; refusals="
            f"{list(report.fit.refusal_reasons)}"
        ),
    ))
    return checks


def _checks_refusal() -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    report, _truth = _synthetic_report()
    dataset = report.dataset
    collapsed = _collapsed_features(dataset)
    fit = dose.fit_dose_model(collapsed, config=MODEL_CONFIG)
    fitted_ids = {
        spec.parameter_id for spec in fit.parameter_specs
        if spec.status == dose.PARAM_FIT
    }
    checks.append(_check(
        "REFUSAL", "rank_deficiency_refused",
        fit.status == dose.FIT_RANK_DEFICIENT
        and fit.rank.rank_deficient
        and fit.rank.effective_rank < fit.rank.n_parameters
        and "rank_deficient" in fit.refusal_reasons
        and fit.published_parameter_ids == ()
        and set(fit.refused_parameter_ids) == fitted_ids,
        (
            f"status={fit.status}, rank={fit.rank.effective_rank}/"
            f"{fit.rank.n_parameters}, reasons={list(fit.refusal_reasons)}"
        ),
    ))
    collapsed_report = dose.run_pilot(collapsed, config=MODEL_CONFIG)
    checks.append(_check(
        "REFUSAL", "rank_deficiency_blocks_wave2",
        collapsed_report.readiness.g3_parameter_ready is False
        and collapsed_report.readiness.wave2_unlocked is False,
        "rank-deficient pilot is not parameter-ready and does not unlock wave 2",
    ))
    one_drug = _one_drug_dataset(dataset)
    refused = dose.run_pilot(one_drug, config=MODEL_CONFIG)
    checks.append(_check(
        "REFUSAL", "insufficient_data_refused",
        refused.fit.status == dose.FIT_INSUFFICIENT_DATA
        and refused.status == dose.PILOT_REFUSED
        and refused.gate.status == dose.GATE_NOT_EVALUATED
        and refused.fit.published_parameter_ids == ()
        and refused.fit.refusal_reasons[:1] == ("insufficient_data",),
        (
            f"fit={refused.fit.status}, gate={refused.gate.status}, "
            f"reasons={list(refused.fit.refusal_reasons)}"
        ),
    ))
    return checks


def _checks_gate() -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    report, _truth = _synthetic_report()
    gate = report.gate
    checks.append(_check(
        "GATE", "criteria_declared_and_pass",
        gate.status == dose.GATE_PASS
        and [criterion.criterion_id for criterion in gate.criteria]
        == ["LFC_RMSE", "Q90_Q10_WIDTH_RATIO", "UPPER_TAIL_ABS_DEVIATION"]
        and all(criterion.status == dose.GATE_PASS for criterion in gate.criteria),
        f"criteria={[criterion.status for criterion in gate.criteria]}",
    ))
    metrics = gate.metrics
    checks.append(_check(
        "GATE", "same_observations_and_baselines",
        metrics["n_observations"] == report.predictions.n_observations
        and metrics["primary_baseline"] == "per_drug_dose_mean"
        and metrics["per_drug_dose_fallback"] == 0
        and all(row.carrier_zero == 0.0 for row in report.predictions.rows)
        and set(metrics["baseline_names"])
        == {"carrier_zero", "global_dose_mean", "per_drug_dose_mean"},
        (
            f"n_obs={metrics['n_observations']}, "
            f"baselines={sorted(metrics['baseline_names'])}"
        ),
    ))
    checks.append(_check(
        "GATE", "ratio_closer_to_one_and_tail_lower",
        abs(metrics["width_ratio_model"] - 1.0)
        < abs(metrics["width_ratio_baseline"] - 1.0)
        and metrics["rmse"]["model"] <= metrics["rmse"]["per_drug_dose_mean"]
        and metrics["upper_tail_abs_deviation_model"]
        < metrics["upper_tail_abs_deviation_baseline"],
        (
            f"width ratio model={metrics['width_ratio_model']:.4f} vs "
            f"baseline={metrics['width_ratio_baseline']:.4f}; "
            f"RMSE model={metrics['rmse']['model']:.4f} vs "
            f"baseline={metrics['rmse']['per_drug_dose_mean']:.4f}; "
            f"tail model={metrics['upper_tail_abs_deviation_model']:.4f} vs "
            f"baseline={metrics['upper_tail_abs_deviation_baseline']:.4f}"
        ),
    ))
    misspecified = _misspecified_report()
    checks.append(_check(
        "GATE", "misspecified_amplitudes_fail_gate",
        misspecified.status == dose.PILOT_G2_FAIL
        and misspecified.gate.status == dose.GATE_FAIL
        and any(criterion.status == dose.GATE_FAIL
                for criterion in misspecified.gate.criteria)
        and misspecified.readiness.g2_amplitude_ready is False,
        (
            f"misspecified pilot status={misspecified.status}, "
            f"failed criteria="
            f"{[c.criterion_id for c in misspecified.gate.criteria if c.status == dose.GATE_FAIL]}"
        ),
    ))
    return checks


def _checks_replay() -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    first, _truth = _synthetic_report()
    second = dose.run_pilot(
        dose.simulate_synthetic_dataset(config=SYNTHETIC_CONFIG),
        config=MODEL_CONFIG,
    )
    checks.append(_check(
        "REPLAY", "byte_identical_runs",
        first.dataset.digest == second.dataset.digest
        and first.fit.digest == second.fit.digest
        and first.predictions.digest == second.predictions.digest
        and first.gate.digest == second.gate.digest
        and first.digest == second.digest,
        "dataset/fit/predictions/gate/report digests are identical across runs",
    ))
    payload = dose._plain(first.to_dict())
    text = json.dumps(payload, sort_keys=True)
    checks.append(_check(
        "REPLAY", "json_roundtrip",
        json.loads(text) == payload
        and payload["digests"]["report"] == first.digest
        and payload["digests"]["fit"] == first.fit.digest,
        f"report JSON round-trips ({len(text)} bytes) with matching digests",
    ))
    return checks


def _checks_fixture() -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    dataset = load_fixture_dataset()
    panel = dose.synthetic_expression_panel(dataset.table.cell_ids)
    first = dose.build_dose_dataset(
        dataset, panel=panel, source=dose.SOURCE_SYNTHETIC_FIXTURE
    )
    second = dose.build_dose_dataset(
        load_fixture_dataset(),
        panel=dose.synthetic_expression_panel(dataset.table.cell_ids),
        source=dose.SOURCE_SYNTHETIC_FIXTURE,
    )
    checks.append(_check(
        "FIXTURE", "fixture_dataset_deterministic",
        first.digest == second.digest
        and first.source == dose.SOURCE_SYNTHETIC_FIXTURE
        and first.synthetic_only is True,
        (
            f"committed O-1 fixture -> ERK pilot dataset digest="
            f"{first.digest[:16]}..., admitted={list(first.admitted_drug_ids)}"
        ),
    ))
    report = dose.run_pilot(first)
    checks.append(_check(
        "FIXTURE", "fixture_refuses_below_floor",
        report.status == dose.PILOT_REFUSED
        and report.fit.status == dose.FIT_INSUFFICIENT_DATA
        and report.gate.status == dose.GATE_NOT_EVALUATED
        and report.dataset.coverage["admission_floor"]["holdout_cells_pass"] is False,
        (
            f"fixture status={report.status}, fit={report.fit.status}, "
            f"gate={report.gate.status}"
        ),
    ))
    return checks


def _checks_boundaries() -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.add(node.module.split(".")[0])
    forbidden = set(dose.FORBIDDEN_NETWORK_MODULES) & imported
    checks.append(_check(
        "BOUNDARIES", "no_network_import",
        not forbidden,
        f"forbidden imports={sorted(forbidden)}",
    ))
    with mock.patch.object(socket, "socket", side_effect=AssertionError("network")):
        report, _truth = _synthetic_report()
    checks.append(_check(
        "BOUNDARIES", "offline_with_sockets_disabled",
        report.status == dose.PILOT_G2_PASS,
        "synthetic path completes with sockets disabled",
    ))
    payload = dose._plain(report.to_dict())
    text = json.dumps(payload, sort_keys=True)
    checks.append(_check(
        "BOUNDARIES", "synthetic_only_and_no_paths",
        payload["boundaries"]["synthetic_only"] is True
        and payload["boundaries"]["network_used"] is False
        and payload["boundaries"]["no_local_path_in_report"] is True
        and payload["boundaries"]["real_data"] is False
        and str(ROOT) not in text
        and "/Users/" not in text,
        "report is synthetic-only, offline and carries no local path",
    ))
    checks.append(_check(
        "BOUNDARIES", "forbidden_claims_closed",
        set(payload["boundaries"]["forbidden_claims"]) == set(dose.FORBIDDEN_CLAIMS)
        and payload["model"]["per_drug_intercept"] is False
        and payload["model"]["per_cell_parameter"] is False
        and payload["model"]["black_box"] is False,
        "no per-drug intercept, per-cell parameter or black-box component",
    ))
    checks.append(_check(
        "BOUNDARIES", "aggregate_granularity",
        "rows" not in payload["gate"] and "rows" not in payload["data"]["train"],
        "report carries aggregate summaries, not per-row payloads",
    ))
    return checks


CHECK_GROUPS = {
    "synthetic": (_checks_contract, _checks_recovery, _checks_refusal,
                  _checks_gate, _checks_replay),
    "fixture": (_checks_fixture,),
    "boundaries": (_checks_boundaries,),
}


def run_checks(*, synthetic_smoke: bool, fixture: bool) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    if synthetic_smoke:
        for group in ("synthetic",):
            for function in CHECK_GROUPS[group]:
                checks.extend(function())
    if fixture:
        for function in CHECK_GROUPS["fixture"]:
            checks.extend(function())
    if synthetic_smoke or fixture:
        for function in CHECK_GROUPS["boundaries"]:
            checks.extend(function())
    return checks


def _exit_code(checks: list[dict[str, Any]]) -> int:
    failed = [check for check in checks if check["status"] == "FAIL"]
    if not failed:
        return EXIT_OK
    return min(EXIT_BY_GROUP.get(check["group"], EXIT_SCHEMA) for check in failed)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="verify_stage_o_dose.py",
        description=(
            "Offline deterministic verifier for the Stage O-3 ERK dose pilot "
            "and G2 amplitude gate (synthetic only, no network, no real data)."
        ),
    )
    parser.add_argument("--synthetic-smoke", action="store_true",
                        help="run the synthetic contract/recovery/refusal/gate/replay checks")
    parser.add_argument("--fixture", action="store_true",
                        help="run the committed O-1 fixture checks")
    parser.add_argument("--json", default=None,
                        help="optional JSON report path (stdout when omitted)")
    parser.add_argument("--quiet", action="store_true",
                        help="only print the summary line")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if not args.synthetic_smoke and not args.fixture:
        args.synthetic_smoke = True
        args.fixture = True
    try:
        checks = run_checks(
            synthetic_smoke=bool(args.synthetic_smoke),
            fixture=bool(args.fixture),
        )
    except ContractError as error:  # pragma: no cover - defensive boundary
        payload = {
            "schema": "cytoweave.stage_o.dose_verifier/v1",
            "status": "ERROR",
            "error": error.to_dict() if hasattr(error, "to_dict") else str(error),
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return EXIT_SCHEMA
    exit_code = _exit_code(checks)
    payload = {
        "schema": "cytoweave.stage_o.dose_verifier/v1",
        "status": "PASS" if exit_code == EXIT_OK else "FAIL",
        "exit_code": exit_code,
        "checks": checks,
        "counts": {
            "total": len(checks),
            "passed": sum(1 for check in checks if check["status"] == "PASS"),
            "failed": sum(1 for check in checks if check["status"] == "FAIL"),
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
    if args.json is not None:
        Path(args.json).write_text(text + "\n", encoding="utf-8")
    if not args.quiet:
        print(text)
    print(
        f"stage-o-dose verifier: {payload['status']} "
        f"({payload['counts']['passed']}/{payload['counts']['total']} checks, "
        f"exit {exit_code})",
        file=sys.stderr,
    )
    return exit_code


if __name__ == "__main__":  # pragma: no cover - script entry point
    raise SystemExit(main())
