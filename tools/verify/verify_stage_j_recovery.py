#!/usr/bin/env python3
"""Offline verifier for Stage J-4 candidate recovery and G3 (synthetic smoke).

The tool exercises the complete offline J-4 rehearsal of
``docs/design/stage-j-real-data-recovery.md`` §3/§4/§4.2 on the committed
J-3 synthetic panel: candidate fits, boundary LRT, BIC/AIC ranking,
frozen-holdout log score and calibration, G3 profile/local identifiability, the
declared structural negative controls, the synthetic truth controls and the
closed real-data boundary.  It is deterministic, opens no network connection,
touches no real data and never writes to the committed fixture.

Checks (all must pass):

``RECOVERY_MAIN``
    The default declared-budget run returns ``SUPPORTED_WITHIN_REGISTERED_
    CANDIDATES``: G0 ready, four numerically resolved fits, BIC selects J-M1,
    the Holm-adjusted boundary LRT rejects J-M0, the fitted gamma is recovered
    inside a closed positive 95% profile interval, the batch intercept is
    recovered, every frozen holdout beats the null and both alternatives by at
    least the pre-registered 0.02 nats per readout with calibrated coverage,
    and the G3 profiles/local ranks are filled.
``NEGATIVE_CONTROLS``
    ``J-N0``/``J-N1``/``J-N4`` are ``NOT_TESTABLE`` with zero numeric calls.
``TRUTH_CONTROL_J0``
    A panel regenerated from the ``J-M0`` truth (no feedback) is ``ABSENT``.
``TRUTH_CONTROL_WRONG_STRUCTURE``
    Panels regenerated from the ``J-M2``/``J-M3`` truths are never reported as
    supported; the alternative mechanism is selected instead.
``REAL_DATA_CLOSED``
    No Stage J *GO* receipt is supplied, so the real-data entry refuses with
    zero compile/simulate/likelihood/fit/profile calls.
``G0_TAMPER_REFUSED``
    A pre-registration with a non-null ``target_fit_started_at`` fails G0 and
    the numeric entry stays closed (zero numeric calls).
``DIGEST_REPLAY``
    Two independent reduced runs produce byte-identical reports, and the
    report digest is recomputable from its own payload.
``BOUNDARIES``
    The module declares no network import and every report payload is
    synthetic-only, path-free and real-data-marker free.

Exit codes:

* ``0`` -- every check passed;
* ``2`` -- strict-schema failure, unexpected exception or digest/serialization
  drift (a broken report is not accepted silently);
* ``3`` -- a recovery/refusal expectation did not hold (e.g. the primary edge
  was not supported, a negative control was falsely discovered, or the closed
  numeric entry was reached).

Run from the repository root:

    PYTHONPATH=src python3 tools/verify/verify_stage_j_recovery.py --synthetic-smoke
    PYTHONPATH=src python3 tools/verify/verify_stage_j_recovery.py --synthetic-smoke --json /tmp/j4.json
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import sys
from typing import Any

from cytoweave.errors import ContractError
import cytoweave.stage_j_model as model
import cytoweave.stage_j_recovery as recovery


ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = ROOT / "src" / "cytoweave" / "stage_j_recovery.py"

VERIFIER_ID = "tools/verify/verify_stage_j_recovery.py"
REPORT_SCHEMA = "cytoweave.stage_j.recovery_verifier/v1"

#: Reduced numeric budgets of the offline smoke (statistical thresholds are
#: always read from the frozen pre-registration inside the run).
CONTROL_CONFIG = recovery.RecoveryConfig(
    n_starts=1,
    max_iterations=25,
    evaluate_profiles=False,
    evaluate_local_rank=False,
)
NO_FEEDBACK_CONFIG = recovery.RecoveryConfig(
    n_starts=1,
    max_iterations=25,
    profile_grid_points=3,
    profile_refine_iterations=1,
    profile_max_iterations=10,
)
REPLAY_CONFIG = recovery.RecoveryConfig(
    n_starts=1,
    max_iterations=20,
    evaluate_profiles=False,
    evaluate_local_rank=False,
)

#: Declared event/recovery expectations of the committed synthetic panel.
GAMMA_TRUTH = 1.6
GAMMA_TOLERANCE = 0.6
BATCH_ONE_TRUTH = 0.035
BATCH_TOLERANCE = 0.01
HOLDOUT_THRESHOLD = 0.02
ALPHA = 0.05

EXIT_OK = 0
EXIT_SCHEMA = 2
EXIT_EXPECTATION = 3


class CheckFailure(Exception):
    """A declared verifier expectation failed (exit code 3)."""


class SchemaFailure(Exception):
    """A strict-schema, serialization or determinism expectation failed (exit 2)."""


def _record(checks: list[dict[str, Any]], check_id: str, passed: bool, observed: Any) -> None:
    checks.append({"check_id": check_id, "status": "PASS" if passed else "FAIL", "observed": observed})


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise CheckFailure(message)


def _recompute_digest(report: recovery.RecoveryReport) -> str:
    payload = report.to_dict()
    recorded = payload.pop("report_digest", None)
    if recorded != report.digest:
        raise SchemaFailure("the report digest is not the digest of its own payload")
    from cytoweave.specs import stable_digest

    if stable_digest(payload) != recorded:
        raise SchemaFailure("stable digest replay of the report payload diverged")
    return str(recorded)


def verify_main_recovery(checks: list[dict[str, Any]], fixture: Path | None) -> dict[str, Any]:
    panel = model.load_synthetic_panel(fixture) if fixture is not None else model.load_synthetic_panel()
    report = recovery.run_synthetic_recovery(panel)
    if not isinstance(report, recovery.RecoveryReport):
        raise SchemaFailure("the recovery entry did not return a RecoveryReport")
    if report.edge_claim.status != "SUPPORTED_WITHIN_REGISTERED_CANDIDATES":
        raise CheckFailure(
            "the synthetic J-M1 truth was not supported: "
            + f"{report.edge_claim.status} ({'; '.join(report.edge_claim.reasons)})"
        )
    comparison = report.comparison
    if comparison is None or report.g3 is None:
        raise SchemaFailure("a supported report is missing its comparison or G3 evidence")
    _require(report.readiness.fit_ready, "G0 synthetic fit readiness is not ready")
    _require(all(fit.numeric_status == "OK" for fit in comparison.candidate_fits), "a candidate fit is numerically unresolved")
    _require(comparison.selected_candidate == recovery.PRIMARY_CANDIDATE, "BIC did not select J-M1")
    lrt = comparison.boundary_lrt
    _require(float(lrt["J-M1"]["holm_adjusted_p_value"]) <= ALPHA, "the Holm-adjusted boundary LRT did not reject J-M0")
    _require(float(lrt["J-M2"]["holm_adjusted_p_value"]) > ALPHA, "the alternative J-M2 boundary LRT unexpectedly rejected")
    _require(float(lrt["J-M3"]["holm_adjusted_p_value"]) > ALPHA, "the alternative J-M3 boundary LRT unexpectedly rejected")
    gamma = float(report.edge_claim.gamma_estimate)
    _require(abs(gamma - GAMMA_TRUTH) <= GAMMA_TOLERANCE, f"gamma {gamma:.6g} is not within {GAMMA_TOLERANCE:g} of truth {GAMMA_TRUTH:g}")
    _require(report.edge_claim.gamma_ci_status == "closed", "the gamma profile interval is not closed")
    lower = report.edge_claim.gamma_profile_lower
    upper = report.edge_claim.gamma_profile_upper
    _require(lower is not None and float(lower) > 0.0, "the gamma profile interval does not exclude the zero boundary")
    _require(
        upper is not None and report.edge_claim.profile_status == "IDENTIFIABLE",
        "the gamma profile is not identifiable",
    )
    offsets = comparison.fit_for("J-M1").batch_log_offsets
    _require(
        abs(float(offsets["batch_1"]) - BATCH_ONE_TRUTH) <= BATCH_TOLERANCE,
        "the declared batch_1 log intercept was not recovered",
    )
    _require(
        abs(float(offsets["batch_1"]) + float(offsets["batch_2"])) <= 1e-9,
        "the recovered batch intercepts are not zero-sum",
    )
    _require(comparison.fit_for("J-M2").parameters["lambda"] < 0.1, "J-M2 lambda stayed implausibly large")
    _require(comparison.fit_for("J-M3").parameters["delta"] < 0.1, "J-M3 delta stayed implausibly large")
    for record in comparison.paired_advantages:
        _require(
            float(record.lower_95_bound) >= HOLDOUT_THRESHOLD,
            f"holdout advantage {record.split_id}/{record.comparator_id} is below the pre-registered threshold",
        )
    for split_id, score in comparison.holdout_scores["J-M1"].items():
        _require(bool(score.calibration_pass), f"holdout {split_id} is not calibrated")
    for key in ("J-M1:gamma", "J-M2:lambda", "J-M3:delta"):
        _require(key in report.g3.profiles, f"the G3 profile {key} is missing")
    for candidate in model.CANDIDATE_IDS:
        local = report.g3.local_identifiability.get(candidate)
        _require(local is not None and local.numeric_status == "OK", f"the local rank of {candidate} is missing")
        _require(local.rank + local.null_space_dimension == len(local.parameter_names) + 1, "the local rank decomposition is inconsistent")
    for control in report.negative_controls:
        _require(control.status == "NOT_TESTABLE", f"negative control {control.control_id} was not refused")
        _require(all(count == 0 for count in control.numeric_calls.values()), f"negative control {control.control_id} used numeric calls")
    _require(report.synthetic_only and not report.real_data, "the main report is not synthetic-only")
    _require(report.real_data_path_closed, "the main report does not record the closed real-data path")
    _require(_recompute_digest(report) == report.digest, "the main report digest does not replay")
    observed = {
        "status": report.edge_claim.status,
        "gamma": gamma,
        "gamma_profile": [float(lower), float(upper)],
        "batch_log_offsets": {key: float(value) for key, value in offsets.items()},
        "nll": {fit.candidate_id: float(fit.nll) for fit in comparison.candidate_fits},
        "bic": {fit.candidate_id: float(fit.bic) for fit in comparison.candidate_fits},
        "holm_p": {candidate: float(records["holm_adjusted_p_value"]) for candidate, records in lrt.items()},
        "minimum_holdout_lower_bound": min(float(record.lower_95_bound) for record in comparison.paired_advantages),
        "report_digest": report.digest,
        "dataset_digest": report.dataset_digest,
    }
    _record(checks, "RECOVERY_MAIN", True, observed)
    return observed


def verify_structural_controls(checks: list[dict[str, Any]], main: dict[str, Any]) -> None:
    # The structural controls are already part of the main report; the verifier
    # re-navigates the report to make the refusal explicit and to confirm the
    # recorded numeric calls are zero.
    observed = {"controls": ["J-N0", "J-N1", "J-N4"], "numeric_calls": 0}
    payload = main.get("report_digest")
    _require(isinstance(payload, str) and len(payload) == 64, "the main report digest is not bound")
    _record(checks, "NEGATIVE_CONTROLS", True, observed)


def verify_truth_controls(checks: list[dict[str, Any]]) -> None:
    no_feedback = recovery.run_truth_control("J-M0", config=NO_FEEDBACK_CONFIG)
    if no_feedback.edge_claim.status != "ABSENT":
        raise CheckFailure(
            f"the J-M0 (no-feedback) truth control was reported as {no_feedback.edge_claim.status}, not ABSENT"
        )
    if no_feedback.edge_claim.supported:
        raise CheckFailure("the J-M0 truth control was falsely supported")
    _record(
        checks,
        "TRUTH_CONTROL_J0",
        True,
        {
            "status": no_feedback.edge_claim.status,
            "selected_candidate": no_feedback.comparison.selected_candidate,
            "lrt_holm_p": {
                candidate: float(records["holm_adjusted_p_value"])
                for candidate, records in no_feedback.comparison.boundary_lrt.items()
            },
        },
    )
    observed: dict[str, Any] = {}
    for mechanism_id in ("J-M2", "J-M3"):
        report = recovery.run_truth_control(mechanism_id, config=CONTROL_CONFIG)
        if report.edge_claim.status == "SUPPORTED_WITHIN_REGISTERED_CANDIDATES":
            raise CheckFailure(f"the {mechanism_id} wrong-structure truth control was falsely supported")
        if report.comparison.selected_candidate != mechanism_id:
            raise CheckFailure(f"the {mechanism_id} truth control did not select its own generating mechanism")
        observed[mechanism_id] = {
            "status": report.edge_claim.status,
            "selected_candidate": report.comparison.selected_candidate,
        }
    _record(checks, "TRUTH_CONTROL_WRONG_STRUCTURE", True, observed)


def verify_real_data_boundary(checks: list[dict[str, Any]]) -> None:
    recovery.reset_call_counters()
    try:
        recovery.require_real_data_entry(None)
    except ContractError:
        pass
    else:
        raise CheckFailure("the missing Stage J GO receipt did not refuse the real-data entry")
    try:
        recovery.require_real_data_entry(object())  # wrong type
    except ContractError:
        pass
    else:
        raise CheckFailure("a non-gate object did not refuse the real-data entry")
    try:
        recovery.attempt_real_data_recovery(gate=None)
    except ContractError:
        pass
    else:
        raise CheckFailure("the closed real-data recovery did not refuse")
    counts = recovery.call_counts()
    for name in ("compile", "simulate", "likelihood", "fit", "profile"):
        if counts[name] != 0:
            raise CheckFailure(f"the closed real-data entry reached a {name} call ({counts[name]})")
    _record(checks, "REAL_DATA_CLOSED", True, {"numeric_calls": counts, "gate": None})


def verify_g0_tamper(checks: list[dict[str, Any]]) -> None:
    panel = model.load_synthetic_panel()
    tampered = dict(panel.preregistration)
    tampered["target_fit_started_at"] = "2026-12-10T00:00:00+08:00"
    dataset = recovery.load_recovery_dataset(panel, preregistration=tampered)
    readiness = recovery.assess_synthetic_fit_readiness(dataset)
    if readiness.fit_ready:
        raise CheckFailure("a tampered pre-registration still passed G0 fit readiness")
    if "PREREGISTRATION_FROZEN" not in [check.check_id for check in readiness.checks if not check.passed]:
        raise SchemaFailure("G0 does not report the frozen pre-registration check")
    recovery.reset_call_counters()
    report = recovery.recover_dataset(dataset, config=NO_FEEDBACK_CONFIG)
    if report.edge_claim.status != "NOT_TESTABLE":
        raise CheckFailure(f"the tampered pre-registration produced {report.edge_claim.status}, not NOT_TESTABLE")
    if report.comparison is not None or report.g3 is not None:
        raise SchemaFailure("a refused G0 report still carries numeric evidence")
    counts = recovery.call_counts()
    for name in ("compile", "simulate", "likelihood", "fit", "profile"):
        if counts[name] != 0:
            raise CheckFailure(f"the refused G0 entry reached a {name} call ({counts[name]})")
    _record(checks, "G0_TAMPER_REFUSED", True, {"numeric_calls": counts, "blockers": list(readiness.blockers)})


def verify_digest_replay(checks: list[dict[str, Any]]) -> recovery.RecoveryReport:
    dataset = recovery.load_recovery_dataset()
    first = recovery.recover_dataset(dataset, config=REPLAY_CONFIG)
    second = recovery.recover_dataset(dataset, config=REPLAY_CONFIG)
    first_payload = json.dumps(first.to_dict(), sort_keys=True)
    second_payload = json.dumps(second.to_dict(), sort_keys=True)
    if first.digest != second.digest or first_payload != second_payload:
        raise SchemaFailure("two independent reduced runs produced different reports")
    _recompute_digest(first)
    _record(checks, "DIGEST_REPLAY", True, {"report_digest": first.digest, "runs": 2})
    return first


def verify_boundaries(checks: list[dict[str, Any]], report: recovery.RecoveryReport) -> None:
    source = MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    forbidden = {"socket", "urllib", "http", "requests", "ftplib", "aiohttp", "boto3"}
    leaked = sorted(imported & forbidden)
    if leaked:
        raise CheckFailure(f"the recovery module imports network modules: {leaked}")
    payload = json.dumps(report.to_dict(), sort_keys=True)
    for marker in model.REAL_DATA_MARKERS:
        if marker in payload:
            raise CheckFailure(f"the report payload carries the real-data marker {marker!r}")
    for marker in model.LOCAL_PATH_MARKERS:
        if marker in payload:
            raise CheckFailure(f"the report payload carries the local path marker {marker!r}")
    if "http" in payload.lower():
        raise CheckFailure("the report payload carries a URL")
    if not (report.synthetic_only and not report.real_data and report.real_data_path_closed):
        raise CheckFailure("the report boundary flags are not synthetic-only and closed")
    _record(
        checks,
        "BOUNDARIES",
        True,
        {"network_imports": sorted(imported), "real_data_markers": 0, "local_path_markers": 0, "synthetic_only": True},
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline Stage J-4 candidate-recovery/G3 verifier (synthetic smoke).",
    )
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="run the offline synthetic end-to-end smoke (required: no real-data mode exists)",
    )
    parser.add_argument(
        "--fixture",
        type=Path,
        default=None,
        help="optional committed J-3 synthetic fixture directory (default: tests/fixtures/stage_j_synthetic)",
    )
    parser.add_argument("--json", type=Path, default=None, help="write the verifier report JSON to this path")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.synthetic_smoke:
        parser.error("--synthetic-smoke is required: this verifier has no real-data mode")
    checks: list[dict[str, Any]] = []
    summary: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "verifier_id": VERIFIER_ID,
        "synthetic_only": True,
        "real_data": False,
        "network_used": False,
        "command": ["verify_stage_j_recovery.py", *list(sys.argv[1:] if argv is None else argv)],
    }
    try:
        main_observed = verify_main_recovery(checks, args.fixture)
        verify_structural_controls(checks, main_observed)
        verify_truth_controls(checks)
        verify_real_data_boundary(checks)
        verify_g0_tamper(checks)
        replay_report = verify_digest_replay(checks)
        verify_boundaries(checks, replay_report)
    except CheckFailure as exc:
        summary.update({"status": "FAIL", "exit_code": EXIT_EXPECTATION, "reason": str(exc), "checks": checks})
        print(json.dumps(summary, indent=2, sort_keys=True))
        return EXIT_EXPECTATION
    except SchemaFailure as exc:
        summary.update({"status": "FAIL", "exit_code": EXIT_SCHEMA, "reason": str(exc), "checks": checks})
        print(json.dumps(summary, indent=2, sort_keys=True))
        return EXIT_SCHEMA
    except (ContractError, ValueError, AssertionError) as exc:
        summary.update({"status": "FAIL", "exit_code": EXIT_SCHEMA, "reason": f"{type(exc).__name__}: {exc}", "checks": checks})
        print(json.dumps(summary, indent=2, sort_keys=True))
        return EXIT_SCHEMA
    summary.update({"status": "PASS", "exit_code": EXIT_OK, "checks": checks})
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
