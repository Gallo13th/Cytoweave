#!/usr/bin/env python3
"""Offline verifier for Stage K-4 discovery and retrospective scoring.

The tool exercises the complete offline K-4 synthetic rehearsal of
``docs/design/stage-k-relative-data-discovery.md`` §3/§4/§6 on the committed
K-2/K-3 artifacts: the guarded relative ``GO`` numeric entry, the nine-structure
bounded multi-start fits, the boundary LRT / profile feedback, the replicate and
time holdouts, the hidden E05 claim behind the K-3 evaluation lock, the
directed + signed E01-E09 scorecard, the declared negative controls and the
pre-admission exploratory route (as an offline K-1 rehearsal).  It is
deterministic, opens no network connection, touches no real data and never
writes to a committed fixture.

Checks (all must pass):

``RECOVERY_MAIN``
    The recoverable K-M2 truth is recovered: E05 is ``RECOVERED`` as the
    declared ``{K-M2, K-M7.MEK, K-M7.TERM}`` equivalence class, every fit is
    numerically resolved, the K-M2 boundary LRT rejects the no-feedback parent,
    the feedback profile is closed and positive, both frozen holdouts pass and
    the exact node is not fabricated.
``NO_FEEDBACK_REFUSAL``
    The no-feedback benchmark abstains (``TN``); no hidden edge is claimed.
``REVERSE_DIRECTION_CONTROL``
    The reverse-direction control is a ``WRONG_DIRECTION`` error and is never a
    true positive.
``WRONG_SIGN_CONTROL``
    The wrong-sign control is a ``WRONG_SIGN`` error and is never a true
    positive.
``OBSERVATION_EQUIVALENT_REFUSAL``
    The observation-equivalent benchmark returns a ``NOT_TESTABLE`` hidden
    claim and does not fabricate an E05 discovery.
``EQUIVALENCE_CLASS``
    The declared recoverable class is reported, the exact-node ambiguity is
    disclosed and the declared zero-reduction equivalence is verified.
``EDGE_SCORECARD``
    The directed + signed scorecard marks E01-E04 as a hardcoded replay (never
    discovery), E05 as the hidden positive, counts one direction error and one
    sign error, and reports precision/recall/coverage/abstention with explicit
    denominators.
``NEGATIVE_CONTROLS``
    The lumped-terminal N0 control still separates and the removed-terminal N1
    control refuses; neither forces a discovery.
``GATE_CLOSED_ZERO_NUMERIC``
    A ``NO_GO`` relative report refuses the numeric entry before any
    compile/simulate/likelihood/fit/profile call (all counters stay zero).
``DIGEST_REPLAY``
    Two independent runs produce byte-identical reports and the report digest
    is recomputable from its own payload.
``EXPLORATORY_REHEARSAL``
    The pre-admission exploratory route refuses a missing acknowledgement with
    zero numeric calls, and the offline K-1 rehearsal reports
    ``EXPLORATORY_RELATIVE_ONLY`` with no GO, absolute, concentration or causal
    claim, no hidden truth and no data write.
``BOUNDARIES``
    The module imports no network package, and no report payload carries a real
    data marker, a local path, a URL, an absolute claim or a non-synthetic flag.

Exit codes:

* ``0`` -- every check passed;
* ``2`` -- strict-schema failure, unexpected exception or digest/serialization
  drift (a broken report is not accepted silently);
* ``3`` -- a recovery/refusal expectation did not hold (e.g. E05 was not
  recovered, a negative control was falsely discovered, or the closed numeric
  entry was reached).

``--exploratory-smoke`` (local-only, never in CI) runs the pre-admission
exploratory route on a caller-supplied byte-verified K-1 product directory.  It
requires the exact ``--ack-exploratory`` token, makes no GO / absolute /
concentration / causal claim, never loads the hidden truth, writes no real
intensity and refuses an output path inside the repository.

Run from the repository root:

    PYTHONPATH=src python3 tools/verify/verify_stage_k_recovery.py --synthetic-smoke
    PYTHONPATH=src python3 tools/verify/verify_stage_k_recovery.py --synthetic-smoke --json /tmp/k4.json

    PYTHONPATH=src python3 tools/verify/verify_stage_k_recovery.py \
        --exploratory-smoke --products-dir /tmp/k1-products \
        --ack-exploratory ACK-EXPLORATORY-RELATIVE-ONLY --output /tmp/k4-exploratory.json
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import sys
from typing import Any

from cytoweave.errors import ContractError
from cytoweave.specs import stable_digest
import cytoweave.stage_k_gate as gate
import cytoweave.stage_k_model as model
import cytoweave.stage_k_recovery as recovery


ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = ROOT / "src" / "cytoweave" / "stage_k_recovery.py"

VERIFIER_ID = "tools/verify/verify_stage_k_recovery.py"
REPORT_SCHEMA = "cytoweave.stage_k.recovery_verifier/v1"

#: Declared numeric budgets of the offline smoke.  Statistical thresholds are
#: always the frozen module constants, never the verifier's.
SMOKE_CONFIG = recovery.RecoveryConfig(
    n_starts=1,
    max_iterations=20,
    profile_grid_points=5,
    profile_refine_iterations=2,
    profile_max_iterations=10,
    control_n_starts=1,
    control_max_iterations=12,
)
REPLAY_CONFIG = recovery.RecoveryConfig(
    n_starts=1,
    max_iterations=18,
    profile_grid_points=5,
    profile_refine_iterations=2,
    profile_max_iterations=10,
    control_n_starts=1,
    control_max_iterations=10,
)
EXPLORATORY_CONFIG = recovery.RecoveryConfig(
    n_starts=1,
    max_iterations=15,
    profile_grid_points=5,
    profile_refine_iterations=2,
    profile_max_iterations=8,
    control_n_starts=1,
    control_max_iterations=10,
)

#: Declared expectations of the committed synthetic benchmark.
MAIN_BENCHMARK = "BK-RECOVERABLE"
FEEDBACK_CLASS = ("K-M2", "K-M7.MEK", "K-M7.TERM")
HOLDOUT_SPLITS = ("replicate_holdout", "time_holdout")
HOLDOUT_THRESHOLD = 0.02
ALPHA = 0.05
FIT_COUNT = 9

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


def _recompute_digest(report: recovery.SyntheticRecoveryReport) -> str:
    payload = report.to_dict()
    recorded = payload.pop("report_digest", None)
    if recorded != report.digest:
        raise SchemaFailure("the report digest is not the digest of its own payload")
    if stable_digest(payload) != recorded:
        raise SchemaFailure("stable digest replay of the report payload diverged")
    return str(recorded)


def verify_main_recovery(checks: list[dict[str, Any]]) -> recovery.SyntheticRecoveryReport:
    report = recovery.run_default_synthetic_recovery(config=SMOKE_CONFIG)
    if not isinstance(report, recovery.SyntheticRecoveryReport):
        raise SchemaFailure("the recovery entry did not return a SyntheticRecoveryReport")
    claim = report.hidden_edge_claim
    if claim.status != "RECOVERED":
        raise CheckFailure(
            "the recoverable hidden E05 edge was not recovered: "
            f"{claim.status} ({'; '.join(claim.reasons)}; failed {list(claim.failed_criteria)})"
        )
    if claim.exact_node_identified:
        raise CheckFailure("a RECOVERED claim must not fabricate the exact molecular node")
    if tuple(claim.declared_equivalence_class) != FEEDBACK_CLASS:
        raise SchemaFailure("the declared recoverable equivalence class is not the frozen class")
    _require(
        set(FEEDBACK_CLASS).issubset(set(claim.recovered_class)),
        "the recovered BIC class does not contain the declared feedback class",
    )
    comparison = report.run_for(MAIN_BENCHMARK).comparison
    if len(comparison.fits) != FIT_COUNT:
        raise SchemaFailure("the main benchmark does not carry nine structure fits")
    _require(
        all(fit.numeric_status == "OK" for fit in comparison.fits),
        "a candidate fit is numerically unresolved",
    )
    lrt = comparison.lrt_for("K-M2")
    _require(lrt.holm_adjusted_p_value <= ALPHA, "the K-M2 boundary LRT is not Holm-significant")
    profile = report.run_for(MAIN_BENCHMARK).profiles.get("K-M2")
    _require(profile is not None, "the K-M2 feedback profile is missing")
    _require(profile.ci_status == "closed", "the K-M2 profile interval is not closed")
    _require(profile.lower is not None and profile.lower > 0.0, "the K-M2 profile interval includes zero")
    for split_id in HOLDOUT_SPLITS:
        bound = float(claim.holdout_lower_bounds[split_id])
        _require(bound >= HOLDOUT_THRESHOLD, f"the {split_id} holdout advantage is below the declared threshold")
        score = comparison.score_for(claim.selected_structure_id, split_id)
        _require(bool(score.calibration_pass), f"the {split_id} holdout is not calibrated")
    _require(report.readiness.fit_ready, "the synthetic pre-fit readiness is not ready")
    _require(report.truth_loaded_after_lock, "the hidden truth is not recorded as locked")
    _record(
        checks,
        "RECOVERY_MAIN",
        True,
        {
            "status": claim.status,
            "selected_structure": claim.selected_structure_id,
            "recovered_class": list(claim.recovered_class),
            "coefficient": float(claim.coefficient),
            "profile": [claim.profile_lower, claim.profile_upper],
            "holm_adjusted_p_value": float(lrt.holm_adjusted_p_value),
            "holdout_lower_bounds": {key: float(value) for key, value in dict(claim.holdout_lower_bounds).items()},
            "report_digest": report.digest,
        },
    )
    return report


def verify_benchmark_verdicts(
    checks: list[dict[str, Any]],
    report: recovery.SyntheticRecoveryReport,
) -> None:
    expectations = {
        "BK-NO-FEEDBACK": ("ABSTAIN", "ABSTAIN", "TN"),
        "BK-REVERSE-DIRECTION": ("WRONG_DIRECTION", None, None),
        "BK-WRONG-SIGN": ("WRONG_SIGN", None, None),
        "BK-EQUIVALENT-UNOBSERVED": ("ABSTAIN", "NOT_TESTABLE", "NA"),
    }
    for benchmark_id, (verdict, claim_status, outcome) in expectations.items():
        run = report.run_for(benchmark_id)
        if run.verdict.verdict != verdict:
            raise CheckFailure(f"{benchmark_id} verdict {run.verdict.verdict!r} is not {verdict!r}")
        if claim_status is not None and run.verdict.claim_status != claim_status:
            raise CheckFailure(f"{benchmark_id} hidden claim {run.verdict.claim_status!r} is not {claim_status!r}")
        if outcome is not None and run.verdict.claim_outcome != outcome:
            raise CheckFailure(f"{benchmark_id} claim outcome {run.verdict.claim_outcome!r} is not {outcome!r}")
        if run.verdict.claim_outcome == "TP":
            raise CheckFailure(f"{benchmark_id} was counted as a true positive")
    no_feedback = report.run_for("BK-NO-FEEDBACK")
    _record(
        checks,
        "NO_FEEDBACK_REFUSAL",
        True,
        {
            "verdict": no_feedback.verdict.verdict,
            "claim_status": no_feedback.verdict.claim_status,
            "claim_outcome": no_feedback.verdict.claim_outcome,
            "selected_structure": no_feedback.verdict.selected_structure_id,
        },
    )
    reverse = report.run_for("BK-REVERSE-DIRECTION")
    _record(
        checks,
        "REVERSE_DIRECTION_CONTROL",
        True,
        {
            "verdict": reverse.verdict.verdict,
            "truth_relation": reverse.verdict.truth_relation,
            "direction_error": reverse.verdict.direction_error,
            "claim_outcome": reverse.verdict.claim_outcome,
        },
    )
    wrong_sign = report.run_for("BK-WRONG-SIGN")
    _record(
        checks,
        "WRONG_SIGN_CONTROL",
        True,
        {
            "verdict": wrong_sign.verdict.verdict,
            "truth_relation": wrong_sign.verdict.truth_relation,
            "sign_error": wrong_sign.verdict.sign_error,
            "claim_outcome": wrong_sign.verdict.claim_outcome,
        },
    )
    equivalent = report.run_for("BK-EQUIVALENT-UNOBSERVED")
    _record(
        checks,
        "OBSERVATION_EQUIVALENT_REFUSAL",
        True,
        {
            "verdict": equivalent.verdict.verdict,
            "claim_status": equivalent.verdict.claim_status,
            "truth_relation": equivalent.verdict.truth_relation,
        },
    )
    gauge = report.run_for("BK-EQUIVALENT-GAUGE")
    if gauge.verdict.verdict != "RECOVERED":
        raise CheckFailure(f"the gauge-equivalent benchmark verdict {gauge.verdict.verdict!r} is not RECOVERED")
    _record(
        checks,
        "GAUGE_EQUIVALENT",
        True,
        {
            "verdict": gauge.verdict.verdict,
            "claim_status": gauge.verdict.claim_status,
            "equivalence_classes": [record.kind for record in gauge.comparison.equivalence_classes],
        },
    )


def verify_equivalence_class(checks: list[dict[str, Any]], report: recovery.SyntheticRecoveryReport) -> None:
    classes = report.equivalence_classes
    kinds = {record.kind for record in classes}
    if "declared_recoverable_class" not in kinds:
        raise CheckFailure("the declared recoverable feedback class is not reported")
    if "declared_analytic_reduction" not in kinds:
        raise CheckFailure("the declared zero-reduction equivalence is not reported")
    recoverable = next(record for record in classes if record.kind == "declared_recoverable_class")
    if tuple(recoverable.structure_ids) != FEEDBACK_CLASS:
        raise SchemaFailure("the declared recoverable class is not {K-M2, K-M7.MEK, K-M7.TERM}")
    if recoverable.counted_as_discovery:
        raise CheckFailure("the declared equivalence class must not be counted as a discovery")
    analytic = next(record for record in classes if record.kind == "declared_analytic_reduction")
    if analytic.value > 1e-9:
        raise CheckFailure("the declared zero reduction does not reproduce the parent panel")
    claim = report.hidden_edge_claim
    _record(
        checks,
        "EQUIVALENCE_CLASS",
        True,
        {
            "declared_class": list(recoverable.structure_ids),
            "recovered_class": list(claim.recovered_class),
            "exact_node_identified": claim.exact_node_identified,
            "analytic_reduction_max_panel_difference": float(analytic.value),
        },
    )


def verify_edge_scorecard(checks: list[dict[str, Any]], report: recovery.SyntheticRecoveryReport) -> None:
    scorecard = report.edge_scorecard
    results = {record.edge_id: record for record in scorecard.edge_results}
    if tuple(sorted(results)) != tuple(model.EDGE_IDS):
        raise SchemaFailure("the scorecard does not carry one result per edge E01-E09")
    for edge_id in model.SKELETON_EDGE_IDS:
        if results[edge_id].outcome != "REPLAY_OK":
            raise CheckFailure(f"the skeleton edge {edge_id} is not a hardcoded replay")
    if scorecard.known_edge_consistency.counted_as_discovery:
        raise CheckFailure("the public skeleton was counted as data discovery")
    if scorecard.known_edge_consistency.status != "REPLAY_OK":
        raise CheckFailure("the public-skeleton replay consistency failed")
    hidden = results[model.HIDDEN_EDGE_ID]
    if hidden.outcome != "TP":
        raise CheckFailure(f"the hidden E05 edge outcome is {hidden.outcome!r}, not TP")
    if hidden.declared_sign != "-" or not hidden.sign_match:
        raise CheckFailure("the E05 directed + signed hit is not the declared negative edge")
    if scorecard.tp != 1 or scorecard.fp != 0 or scorecard.fn != 0:
        raise CheckFailure(
            f"the scorecard counts TP/FP/FN = {scorecard.tp}/{scorecard.fp}/{scorecard.fn}, expected 1/0/0"
        )
    if scorecard.direction_errors != 1 or scorecard.sign_errors != 1:
        raise CheckFailure(
            "the scorecard must tally exactly one direction error and one sign error, got "
            f"{scorecard.direction_errors}/{scorecard.sign_errors}"
        )
    if scorecard.precision is None or abs(scorecard.precision - 1.0) > 1e-12:
        raise CheckFailure("the adjudicated precision is not 1.0")
    if scorecard.recall is None or abs(scorecard.recall - 1.0) > 1e-12:
        raise CheckFailure("the adjudicated recall is not 1.0")
    if scorecard.coverage is None or abs(scorecard.coverage - 1.0) > 1e-12:
        raise CheckFailure("the scorecard coverage over adjudicated edges is not 1.0")
    if scorecard.abstention_rate is None or abs(scorecard.abstention_rate) > 1e-12:
        raise CheckFailure("the scorecard abstention rate on positive edges is not 0.0")
    _record(
        checks,
        "EDGE_SCORECARD",
        True,
        {
            "tp": scorecard.tp,
            "tn": scorecard.tn,
            "fp": scorecard.fp,
            "fn": scorecard.fn,
            "precision": scorecard.precision,
            "recall": scorecard.recall,
            "coverage": scorecard.coverage,
            "abstention_rate": scorecard.abstention_rate,
            "direction_errors": scorecard.direction_errors,
            "sign_errors": scorecard.sign_errors,
            "skeleton_replay": [results[edge].outcome for edge in model.SKELETON_EDGE_IDS],
            "hidden_edge_outcome": hidden.outcome,
        },
    )


def verify_negative_controls(checks: list[dict[str, Any]], report: recovery.SyntheticRecoveryReport) -> None:
    controls = {control.control_id: control for control in report.negative_controls}
    if set(controls) != {"N0", "N1"}:
        raise SchemaFailure("the report does not carry the N0/N1 negative controls")
    if controls["N0"].status != "PASS":
        raise CheckFailure(f"the lumped-terminal N0 control is {controls['N0'].status!r}, not PASS")
    if controls["N1"].status != "NOT_TESTABLE":
        raise CheckFailure(f"the removed-terminal N1 control is {controls['N1'].status!r}, not NOT_TESTABLE")
    for control in controls.values():
        if control.status == "FAIL":
            raise CheckFailure(f"the negative control {control.control_id} failed")
    _record(
        checks,
        "NEGATIVE_CONTROLS",
        True,
        {
            control_id: {
                "status": control.status,
                "checks": dict(control.checks),
            }
            for control_id, control in controls.items()
        },
    )


def verify_gate_closed(checks: list[dict[str, Any]]) -> None:
    recovery.reset_call_counters()
    inputs = gate.load_admission_inputs().updated(receipt=None)
    refused = gate.evaluate_relative_admission(inputs)
    if refused.decision != "NO_GO":
        raise SchemaFailure("the tampered admission inputs did not produce a NO_GO report")
    entry = gate.numeric_entry(refused)
    try:
        recovery.run_synthetic_recovery(entry, config=SMOKE_CONFIG)
    except ContractError:
        pass
    else:
        raise CheckFailure("a NO_GO numeric entry did not refuse the K-4 recovery")
    counts = recovery.call_counts()
    for name in ("compile", "simulate", "likelihood", "fit", "profile"):
        if counts[name] != 0:
            raise CheckFailure(f"the closed numeric entry reached a {name} call ({counts[name]})")
    _record(
        checks,
        "GATE_CLOSED_ZERO_NUMERIC",
        True,
        {"decision": refused.decision, "numeric_calls": dict(counts)},
    )


def verify_digest_replay(checks: list[dict[str, Any]]) -> recovery.SyntheticRecoveryReport:
    first = recovery.run_default_synthetic_recovery(config=REPLAY_CONFIG)
    second = recovery.run_default_synthetic_recovery(config=REPLAY_CONFIG)
    first_payload = json.dumps(first.to_dict(), sort_keys=True)
    second_payload = json.dumps(second.to_dict(), sort_keys=True)
    if first.digest != second.digest or first_payload != second_payload:
        raise SchemaFailure("two independent reduced runs produced different reports")
    _recompute_digest(first)
    _record(checks, "DIGEST_REPLAY", True, {"report_digest": first.digest, "runs": 2})
    return first


def verify_exploratory(checks: list[dict[str, Any]]) -> None:
    products = recovery.synthetic_rehearsal_products()
    recovery.reset_call_counters()
    try:
        recovery.run_exploratory_recovery(products, ack_exploratory="not-acknowledged")
    except ContractError:
        pass
    else:
        raise CheckFailure("the exploratory route did not refuse a missing acknowledgement")
    counts = recovery.call_counts()
    for name in ("compile", "simulate", "likelihood", "fit", "profile"):
        if counts[name] != 0:
            raise CheckFailure(f"the unacknowledged exploratory route reached a {name} call ({counts[name]})")
    report = recovery.run_exploratory_recovery(
        products,
        ack_exploratory=recovery.EXPLORATORY_ACKNOWLEDGEMENT,
        config=EXPLORATORY_CONFIG,
    )
    if not isinstance(report, recovery.ExploratoryReport):
        raise SchemaFailure("the exploratory entry did not return an ExploratoryReport")
    if report.claim_scope != recovery.EXPLORATORY_CLAIM_SCOPE:
        raise SchemaFailure("the exploratory claim scope is not EXPLORATORY_RELATIVE_ONLY")
    if report.go_claim or report.admission_evaluated or report.absolute_claims:
        raise CheckFailure("the exploratory report claims a GO, an admission or an absolute result")
    if report.concentration_estimable or report.causal_claims:
        raise CheckFailure("the exploratory report claims a concentration or a causal direction")
    if report.hidden_truth_used:
        raise CheckFailure("the exploratory route loaded the hidden truth")
    if report.writes_data or report.retains_intensities:
        raise CheckFailure("the exploratory route claims to write or retain real intensities")
    if report.network_used:
        raise CheckFailure("the exploratory route used the network")
    payload = json.dumps(report.to_dict(), sort_keys=True)
    _record(
        checks,
        "EXPLORATORY_REHEARSAL",
        True,
        {
            "claim_scope": report.claim_scope,
            "go_claim": report.go_claim,
            "absolute_claims": report.absolute_claims,
            "hidden_truth_used": report.hidden_truth_used,
            "readiness": report.readiness.fit_ready,
            "selected_structure": (
                None if report.comparison is None else report.comparison.selected_structure_id
            ),
            "refusal_numeric_calls": dict(counts),
            "report_digest": report.digest,
            "payload_bytes": len(payload),
        },
    )


def verify_boundaries(checks: list[dict[str, Any]], report: recovery.SyntheticRecoveryReport) -> None:
    source = MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    forbidden = {"socket", "urllib", "http", "requests", "ftplib", "aiohttp", "boto3"}
    leaked_imports = sorted(imported & forbidden)
    if leaked_imports:
        raise CheckFailure(f"the recovery module imports network modules: {leaked_imports}")
    for payload, label in ((json.dumps(report.to_dict(), sort_keys=True), "synthetic"),):
        for marker in model.REAL_DATA_MARKERS:
            if marker in payload:
                raise CheckFailure(f"the {label} report payload carries the real-data marker {marker!r}")
        for marker in model.LOCAL_PATH_MARKERS:
            if marker in payload:
                raise CheckFailure(f"the {label} report payload carries the local path marker {marker!r}")
        if "http" in payload.lower():
            raise CheckFailure(f"the {label} report payload carries a URL")
    if not (report.synthetic_only and not report.real_data and not report.network_used):
        raise CheckFailure("the report boundary flags are not synthetic-only and offline")
    if report.writes_data or report.absolute_claims or report.concentration_estimable:
        raise CheckFailure("the report claims a data write, an absolute value or a concentration")
    _record(
        checks,
        "BOUNDARIES",
        True,
        {
            "network_imports": sorted(imported),
            "real_data_markers": 0,
            "local_path_markers": 0,
            "synthetic_only": True,
        },
    )


def verify_exploratory_local(
    checks: list[dict[str, Any]],
    *,
    products_dir: Path,
    acknowledgement: str | None,
    output: Path | None,
) -> None:
    """Run the local-only pre-admission exploratory route on one K-1 bundle."""

    if acknowledgement != recovery.EXPLORATORY_ACKNOWLEDGEMENT:
        raise CheckFailure(
            "the exploratory smoke requires the exact --ack-exploratory token "
            f"{recovery.EXPLORATORY_ACKNOWLEDGEMENT!r}"
        )
    if output is not None:
        resolved = output.resolve()
        try:
            resolved.relative_to(ROOT.resolve())
        except ValueError:
            pass
        else:
            raise CheckFailure(
                "the exploratory output would be written inside the repository; real local "
                "results stay outside the tracked tree"
            )
    products = recovery.load_exploratory_products(str(products_dir))
    report = recovery.run_exploratory_recovery(
        products,
        ack_exploratory=acknowledgement,
        config=EXPLORATORY_CONFIG,
    )
    if not isinstance(report, recovery.ExploratoryReport):
        raise SchemaFailure("the exploratory entry did not return an ExploratoryReport")
    if report.claim_scope != recovery.EXPLORATORY_CLAIM_SCOPE:
        raise SchemaFailure("the exploratory claim scope is not EXPLORATORY_RELATIVE_ONLY")
    forbidden = {
        "go_claim": report.go_claim,
        "admission_evaluated": report.admission_evaluated,
        "absolute_claims": report.absolute_claims,
        "concentration_estimable": report.concentration_estimable,
        "causal_claims": report.causal_claims,
        "hidden_truth_used": report.hidden_truth_used,
        "writes_data": report.writes_data,
        "retains_intensities": report.retains_intensities,
        "network_used": report.network_used,
    }
    raised = [name for name, value in forbidden.items() if value]
    if raised:
        raise CheckFailure(f"the exploratory report claims forbidden flags: {raised}")
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    _record(
        checks,
        "EXPLORATORY_LOCAL",
        True,
        {
            "claim_scope": report.claim_scope,
            "real_data": report.real_data,
            "synthetic_rehearsal": report.synthetic_rehearsal,
            "readiness": report.readiness.fit_ready,
            "selected_structure": (
                None if report.comparison is None else report.comparison.selected_structure_id
            ),
            "report_digest": report.digest,
            "output": None if output is None else str(output),
        },
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline Stage K-4 discovery and retrospective-scoring verifier (synthetic smoke).",
    )
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="run the offline synthetic end-to-end smoke (required: no real-data mode exists)",
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        help="write the verifier report JSON to this path",
    )
    parser.add_argument(
        "--exploratory-smoke",
        action="store_true",
        help="run the local-only pre-admission exploratory route on a caller-supplied K-1 product bundle",
    )
    parser.add_argument(
        "--products-dir",
        type=Path,
        default=None,
        help="K-1 local product directory of the exploratory smoke (never a repository path)",
    )
    parser.add_argument(
        "--ack-exploratory",
        default=None,
        help=f"explicit exploratory acknowledgement; must equal {recovery.EXPLORATORY_ACKNOWLEDGEMENT!r}",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="write the exploratory report JSON to this path outside the repository",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.synthetic_smoke and args.exploratory_smoke:
        parser.error("choose exactly one of --synthetic-smoke and --exploratory-smoke")
    if not args.synthetic_smoke and not args.exploratory_smoke:
        parser.error("one of --synthetic-smoke or --exploratory-smoke is required")
    checks: list[dict[str, Any]] = []
    summary: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "verifier_id": VERIFIER_ID,
        "synthetic_only": True,
        "real_data": False,
        "network_used": False,
        "writes_data": False,
        "command": ["verify_stage_k_recovery.py", *list(sys.argv[1:] if argv is None else argv)],
    }
    if args.exploratory_smoke:
        if args.products_dir is None:
            parser.error("--exploratory-smoke requires --products-dir")
        summary["mode"] = "exploratory-smoke"
        summary["local_only"] = True
        try:
            verify_exploratory_local(
                checks,
                products_dir=args.products_dir,
                acknowledgement=args.ack_exploratory,
                output=args.output,
            )
        except CheckFailure as exc:
            summary.update({"status": "FAIL", "exit_code": EXIT_EXPECTATION, "reason": str(exc), "checks": checks})
            print(json.dumps(summary, indent=2, sort_keys=True))
            return EXIT_EXPECTATION
        except (SchemaFailure, ContractError, ValueError) as exc:
            summary.update(
                {"status": "FAIL", "exit_code": EXIT_SCHEMA, "reason": f"{type(exc).__name__}: {exc}", "checks": checks}
            )
            print(json.dumps(summary, indent=2, sort_keys=True))
            return EXIT_SCHEMA
        summary.update({"status": "PASS", "exit_code": EXIT_OK, "checks": checks})
        if args.json is not None:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
        print(json.dumps(summary, indent=2, sort_keys=True))
        return EXIT_OK
    try:
        main_report = verify_main_recovery(checks)
        verify_benchmark_verdicts(checks, main_report)
        verify_equivalence_class(checks, main_report)
        verify_edge_scorecard(checks, main_report)
        verify_negative_controls(checks, main_report)
        verify_gate_closed(checks)
        replay_report = verify_digest_replay(checks)
        verify_exploratory(checks)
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
        summary.update(
            {"status": "FAIL", "exit_code": EXIT_SCHEMA, "reason": f"{type(exc).__name__}: {exc}", "checks": checks}
        )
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
