#!/usr/bin/env python3
"""Offline verifier for Stage M-4 pre-registered literature-claim validation.

The tool exercises the complete offline M-4 retrospective validation of
``docs/design/stage-m-cell-state-multiomics.md`` §3/§5/§6 on the committed
M-2 synthetic fixture and the frozen M-1 claim table: frozen claim
adjudication, direction/effect bootstrap intervals, AUROC/AUPRC with the
prevalence baseline, sample counts/missingness, the tissue-scope and
confounder reporting, the four declared negative controls, the separately
reported partial-data recovery, the claim review gate, digest replay and the
synthetic-only readiness boundary.  It is deterministic, opens no network
connection, touches no real data and never writes to a committed fixture.

Checks (all must pass):

``CLAIM_STATUSES``
    The committed fixture adjudicates to ``SUPPORTED`` for the BRAF/dabrafenib,
    ERBB2/lapatinib and KRAS/trametinib claims, ``UNADJUDICATED`` for the
    unreviewed BRAF/trametinib claim and the unmapped ALK fusion claim,
    ``NOT_TESTABLE`` without a point estimate for the two-line EGFR claim, and
    ``SUPPORTED`` for the pre-registered tissue confounder claim.  Every
    non-``UNADJUDICATED`` effect carries a finite bootstrap interval, an
    AUROC/AUPRC pair with its prevalence baseline and consistent sample counts.
``NEGATIVE_CONTROLS``
    Shuffled responses, random gene sets, mutation permutation and the
    tissue-only baseline are all present and pass (no false support beyond the
    declared binomial null allowance; no tissue-explained claim stays supported).
``PARTIAL_RECOVERY``
    Recovery is reported separately from the raw association as
    ``RECOVERED_FROM_PARTIAL_DATA``; the BRAF and KRAS directions are recovered
    from the held-out ``mutation`` predictions, the ERBB2 amplification
    direction from the ``cn`` view, and the two-line EGFR claim is
    ``NOT_TESTABLE``.  Predictions are held-out model predictions only.
``CONFOUNDING``
    Tissue/lineage composition is reported, the confounder claim detects a
    tissue response signal, no supported claim is tissue-explained, and the
    tissue-only control records its downgrades.
``REVIEW_GATE``
    The committed M-1 claim table cannot enter scoring while unreviewed; a
    reviewer-approved in-memory copy maps to the declared first available
    compound, never substitutes an absent drug, and keeps the same claim set.
``DIGEST_REPLAY``
    Two independent runs produce byte-identical frozen reports and the report
    digest is recomputable from its own payload.
``BOUNDARIES``
    The report is synthetic-only and ``validation_ready``, with causal /
    mechanism / absolute claim readiness false and no network use; the module
    imports no network package and the payload carries no local path or URL.

Exit codes:

* ``0`` -- every check passed;
* ``2`` -- strict-schema failure, unexpected exception or digest/serialization
  drift (a broken report is not accepted silently);
* ``3`` -- a declared adjudication/refusal/control expectation did not hold.

Run from the repository root:

    PYTHONPATH=src python3 tools/verify/verify_stage_m_validation.py --synthetic-smoke
    PYTHONPATH=src python3 tools/verify/verify_stage_m_validation.py --synthetic-smoke --json /tmp/m4.json
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
from pathlib import Path
import sys
from typing import Any

from cytoweave.errors import ContractError
from cytoweave.specs import stable_digest
import cytoweave.stage_m_data as stage_m
import cytoweave.stage_m_validation as validation


ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = ROOT / "src" / "cytoweave" / "stage_m_validation.py"
DEFAULT_CLAIM_TABLE = (
    ROOT / "tests" / "fixtures" / "stage_m_sources" / "literature_claims.json"
)

VERIFIER_ID = "tools/verify/verify_stage_m_validation.py"
REPORT_SCHEMA = "cytoweave.stage_m.validation_verifier/v1"

EXIT_OK = 0
EXIT_SCHEMA = 2
EXIT_EXPECTATION = 3

#: Declared adjudication of the committed synthetic fixture (M-2 claims).
EXPECTED_STATUSES: dict[str, str] = {
    "M-C01": "SUPPORTED",
    "M-C02": "UNADJUDICATED",
    "M-C03": "NOT_TESTABLE",
    "M-C04": "SUPPORTED",
    "M-C05": "SUPPORTED",
    "M-C06": "UNADJUDICATED",
    "M-C07": "SUPPORTED",
}
RECOVERABLE_CLAIM_IDS = ("M-C01", "M-C04", "M-C05")

#: Reduced deterministic budget of the replay and review-gate checks.
REPLAY_CONFIG = validation.ValidationConfig(
    n_bootstrap=300, negative_control_repetitions=8,
)
REPLAY_PREDICTOR = validation.RidgeViewPredictor()


class CheckFailure(Exception):
    """A declared verifier expectation failed (exit code 3)."""


class SchemaFailure(Exception):
    """A strict-schema, serialization or determinism expectation failed (exit 2)."""


def _record(checks: list[dict[str, Any]], check_id: str, passed: bool,
            observed: Any) -> None:
    checks.append(
        {"check_id": check_id, "status": "PASS" if passed else "FAIL",
         "observed": observed}
    )


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise CheckFailure(message)


def _recompute_digest(report: validation.ValidationReport) -> str:
    payload = report.to_dict()
    recorded = payload.pop("report_digest", None)
    if recorded != report.digest:
        raise SchemaFailure("the report digest is not the digest of its own payload")
    if stable_digest(payload) != recorded:
        raise SchemaFailure("stable digest replay of the report payload diverged")
    return str(recorded)


def verify_claim_statuses(
    checks: list[dict[str, Any]],
) -> validation.ValidationReport:
    report = validation.run_synthetic_validation()
    if not isinstance(report, validation.ValidationReport):
        raise SchemaFailure("the validation entry did not return a ValidationReport")
    statuses = dict(report.claim_statuses())
    if statuses != EXPECTED_STATUSES:
        raise CheckFailure(
            f"the committed synthetic adjudication changed: {statuses!r}, "
            f"expected {EXPECTED_STATUSES!r}"
        )
    for claim_id, expected in EXPECTED_STATUSES.items():
        result = report.claim(claim_id)
        if result.status != expected:
            raise CheckFailure(
                f"{claim_id} is {result.status}, expected {expected}: "
                + "; ".join(result.reasons)
            )
        if expected == "UNADJUDICATED":
            _require(result.effect is None, f"{claim_id} carries an effect while UNADJUDICATED")
            _require(
                result.drug_adjudication == "UNADJUDICATED",
                f"{claim_id} is not marked UNADJUDICATED at the drug mapping",
            )
        if expected == "NOT_TESTABLE":
            _require(
                result.effect is None,
                f"{claim_id} reports a point estimate despite insufficient samples",
            )
        if expected == "SUPPORTED" and result.claim.role == "confounder":
            _require(
                result.confounder is not None and result.confounder.signals_detected > 0,
                f"{claim_id} has no detected tissue response signal",
            )
            continue
        if expected == "SUPPORTED":
            effect = result.effect
            _require(effect is not None, f"{claim_id} is missing its effect")
            _require(
                effect.signed_effect > 0.0,
                f"{claim_id} signed effect {effect.signed_effect} is not directional",
            )
            _require(
                effect.signed_effect_lower > 0.0,
                f"{claim_id} bootstrap interval does not exclude zero: "
                f"[{effect.signed_effect_lower}, {effect.signed_effect_upper}]",
            )
            _require(
                effect.mean_difference_lower <= effect.mean_difference_upper,
                f"{claim_id} mean-difference interval is not ordered",
            )
            _require(
                effect.auroc is not None and 0.5 < effect.auroc <= 1.0,
                f"{claim_id} AUROC {effect.auroc} does not support the direction",
            )
            _require(
                effect.auprc is not None and effect.auprc_baseline is not None,
                f"{claim_id} is missing AUPRC or its prevalence baseline",
            )
            if effect.odds_ratio is not None:
                _require(
                    effect.odds_ratio > 1.0,
                    f"{claim_id} directional odds ratio {effect.odds_ratio} <= 1",
                )
        samples = result.samples
        _require(
            samples.altered_observed + samples.altered_missing
            == samples.altered_cell_lines,
            f"{claim_id} altered sample accounting is inconsistent",
        )
        _require(
            samples.reference_observed + samples.reference_missing
            == samples.reference_cell_lines,
            f"{claim_id} reference sample accounting is inconsistent",
        )
        _require(
            samples.drug_observed + samples.drug_missing == samples.drug_rows,
            f"{claim_id} drug sample accounting is inconsistent",
        )
    kras = report.claim("M-C05")
    _require(
        kras.scope_testable and kras.scope_effect is not None,
        "the KRAS claim's declared tissue scope is not estimable",
    )
    _require(
        kras.scope_effect.signed_effect > 0.0,
        "the KRAS claim's scoped effect does not support the claim",
    )
    _require(
        not report.claim("M-C01").scope_testable,
        "the BRAF claim's skin-only scope should be reported as not estimable",
    )
    if not report.negative_controls_passed:
        raise CheckFailure("the main report's negative controls did not pass")
    observed = {
        "statuses": statuses,
        "supported_effects": {
            claim_id: {
                "signed_effect": report.claim(claim_id).effect.signed_effect,
                "signed_interval": [
                    report.claim(claim_id).effect.signed_effect_lower,
                    report.claim(claim_id).effect.signed_effect_upper,
                ],
                "mean_difference": report.claim(claim_id).effect.mean_difference,
                "auroc": report.claim(claim_id).effect.auroc,
                "auprc": report.claim(claim_id).effect.auprc,
                "auprc_baseline": report.claim(claim_id).effect.auprc_baseline,
                "odds_ratio": report.claim(claim_id).effect.odds_ratio,
            }
            for claim_id in ("M-C01", "M-C04", "M-C05")
        },
        "kras_scope_signed_effect": kras.scope_effect.signed_effect,
        "report_digest": report.digest,
        "dataset_digest": report.dataset_digest,
        "predictor_id": report.partial.predictor_id,
    }
    _record(checks, "CLAIM_STATUSES", True, observed)
    return report


def verify_negative_controls(
    checks: list[dict[str, Any]], report: validation.ValidationReport,
) -> None:
    controls = {control.control_id: control for control in report.negative_controls}
    if set(controls) != set(validation.CONTROL_KINDS):
        raise SchemaFailure(
            f"the negative-control set is {sorted(controls)}, "
            f"expected {list(validation.CONTROL_KINDS)}"
        )
    for control_id, control in controls.items():
        _require(control.passed, f"negative control {control_id} did not pass")
        _require(
            control.false_support <= control.allowed_false_support,
            f"negative control {control_id} exceeds its declared false-support allowance",
        )
        if control.kind != "tissue_only_baseline":
            _require(
                control.evaluations > 0,
                f"negative control {control_id} evaluated no claim",
            )
        if control.kind == "tissue_only_baseline":
            _require(
                control.false_support == 0,
                "a tissue-explained claim stayed supported",
            )
    observed = {
        control_id: {
            "evaluations": control.evaluations,
            "supported": control.supported_rounds,
            "false_support": control.false_support,
            "allowed": control.allowed_false_support,
            "rate": control.false_support_rate,
        }
        for control_id, control in controls.items()
    }
    _record(checks, "NEGATIVE_CONTROLS", True, observed)


def verify_partial_recovery(
    checks: list[dict[str, Any]], report: validation.ValidationReport,
) -> None:
    partial = report.partial
    if not (partial.separate_from_raw_association and partial.uses_heldout_predictions):
        raise SchemaFailure("partial-data recovery is not reported separately")
    if partial.label != validation.PARTIAL_EVIDENCE_LABEL:
        raise SchemaFailure("the partial-data recovery label changed")
    if partial.training_label_source != validation.TRAINING_LABEL_SOURCE:
        raise SchemaFailure("partial-data recovery is not trained on the PRISM responses")
    recovered = partial.recovered_claim_ids()
    if not recovered:
        raise CheckFailure("no claim was recovered from held-out partial data")
    unexpected = set(recovered) - set(RECOVERABLE_CLAIM_IDS)
    if unexpected:
        raise CheckFailure(f"unexpected claims were recovered: {sorted(unexpected)}")
    for claim_id in ("M-C01", "M-C05"):
        mutation = [
            record for record in partial.results_for(claim_id)
            if record.view == "mutation"
        ]
        _require(
            bool(mutation)
            and mutation[0].status == "RECOVERED_FROM_PARTIAL_DATA",
            f"{claim_id} was not recovered from the mutation view",
        )
    erbb2 = [
        record for record in partial.results_for("M-C04") if record.view == "cn"
    ]
    _require(
        bool(erbb2) and erbb2[0].status == "RECOVERED_FROM_PARTIAL_DATA",
        "the ERBB2 amplification claim was not recovered from the cn view",
    )
    egfr = partial.results_for("M-C03")
    _require(
        bool(egfr) and all(record.status == "NOT_TESTABLE" for record in egfr),
        "the two-line EGFR claim recovered from partial data unexpectedly",
    )
    for record in partial.results:
        if record.status == "RECOVERED_FROM_PARTIAL_DATA":
            _require(
                record.skill_beats_global_baseline,
                f"{record.claim_id}/{record.view} recovered without beating the baseline",
            )
    observed = {
        "label": partial.label,
        "recovered_claim_ids": list(recovered),
        "predictor_id": partial.predictor_id,
        "n_folds": partial.n_folds,
        "mutation_braf_signed": [
            record.signed_effect for record in partial.results_for("M-C01")
            if record.view == "mutation"
        ],
        "cn_erbb2_signed": [
            record.signed_effect for record in partial.results_for("M-C04")
            if record.view == "cn"
        ],
    }
    _record(checks, "PARTIAL_RECOVERY", True, observed)


def verify_confounding(
    checks: list[dict[str, Any]], report: validation.ValidationReport,
) -> None:
    confounder = report.confounder_claim
    if confounder is None or confounder.confounder is None:
        raise SchemaFailure("the report has no tissue/lineage confounder evaluation")
    if confounder.status != "SUPPORTED":
        raise CheckFailure(
            "the pre-registered tissue confounder claim was not supported: "
            + "; ".join(confounder.reasons)
        )
    detected = [
        signal.drug for signal in confounder.confounder.drug_signals
        if signal.signal_detected
    ]
    _require(bool(detected), "no drug shows a declared tissue response signal")
    for result in report.results:
        if result.claim.role == "confounder":
            continue
        if result.status == "SUPPORTED":
            _require(
                result.confounding is not None and not result.confounding.confounded,
                f"{result.claim.claim_id} is tissue-explained but supported",
            )
        if result.confounding is not None:
            _require(
                result.confounding.confounded
                == (result.confounding.verdict == "explained"),
                f"{result.claim.claim_id} confounder verdict flags disagree",
            )
    _require(
        bool(report.tissue_lineage_summary),
        "the report carries no tissue/lineage summary",
    )
    tissue_control = report.control("tissue_only_baseline")
    _require(tissue_control.passed, "the tissue-only baseline control did not pass")
    _record(
        checks,
        "CONFOUNDING",
        True,
        {
            "confounder_claim_status": confounder.status,
            "drugs_with_tissue_signal": sorted(detected),
            "tissue_only_supported": tissue_control.supported_rounds,
            "downgraded_by_tissue": tissue_control.notes[:2],
        },
    )


def verify_review_gate(
    checks: list[dict[str, Any]], claim_table_path: Path,
) -> None:
    table = validation.load_claim_table(claim_table_path)
    dataset = stage_m.load_dataset()
    literature_claims = validation.claims_from_literature_table(table, dataset)
    if len(literature_claims) != len(table["claims"]):
        raise SchemaFailure("the claim-table mapping changed the frozen claim count")
    unreviewed = [
        claim.claim_id for claim in literature_claims
        if claim.role != "confounder" and not claim.reviewed
    ]
    if not unreviewed:
        raise CheckFailure("the committed M-1 claim table has no unreviewed claim to gate")
    gated = validation.run_validation(
        dataset,
        claim_table=table,
        config=REPLAY_CONFIG,
        predictor=REPLAY_PREDICTOR,
    )
    if gated.claim_source != validation.CLAIM_SOURCE_LITERATURE:
        raise SchemaFailure("the literature claim-table source was not recorded")
    if gated.claim_table_digest is None:
        raise SchemaFailure("the literature claim-table digest was not recorded")
    for claim_id in unreviewed:
        result = gated.claim(claim_id)
        if result.status != "UNADJUDICATED":
            raise CheckFailure(
                f"the unreviewed claim {claim_id} entered scoring as {result.status}"
            )
        _require(
            any("unverified" in reason for reason in result.reasons),
            f"the unreviewed claim {claim_id} does not record the review gate",
        )
    confounder_claim = gated.confounder_claim
    _require(
        confounder_claim is not None and confounder_claim.status == "SUPPORTED",
        "the confounder claim did not stay scorable under the review gate",
    )
    # Simulate the human claim review decision in memory (design §9): the same
    # frozen claim ids, only the review status changes.  No claim is added.
    reviewed_table = copy.deepcopy(dict(table))
    for claim in reviewed_table["claims"]:
        if claim["role"] != "confounder":
            claim["status"] = "verified"
    reviewed_claims = validation.claims_from_literature_table(reviewed_table, dataset)
    if [claim.claim_id for claim in reviewed_claims] != [
        claim.claim_id for claim in literature_claims
    ]:
        raise SchemaFailure("reviewing the claim table changed the claim set")
    resolutions = {
        claim.claim_id: dict(validation.resolve_claim_drug(dataset, claim))
        for claim in reviewed_claims
    }
    for claim in reviewed_claims:
        if claim.role == "confounder":
            continue
        resolved = resolutions[claim.claim_id]
        if claim.biomarker_gene == "ALK":
            mapping = dict(validation.map_claim_alteration(dataset, claim))
            _require(
                mapping["status"] == "UNADJUDICATED",
                "the ALK fusion claim mapped to the hotspot view unexpectedly",
            )
            continue
        if resolved["adjudication"] != "ADJUDICABLE":
            raise CheckFailure(
                f"the reviewed claim {claim.claim_id} did not resolve a listed drug: "
                f"{resolved['reason']}"
            )
        _require(
            resolved["resolved_drug"] in claim.candidate_drugs,
            f"{claim.claim_id} resolved a drug outside its declared compound list",
        )
    # No drug substitution: a reviewed claim whose only listed compound is
    # absent is UNADJUDICATED, never mapped to a similar drug.
    absent_table = copy.deepcopy(reviewed_table)
    for claim in absent_table["claims"]:
        if claim["claim_id"] == "m_erbb2_amplification_her2_inhibitor":
            claim["prism_drug_names"] = ["selumetinib"]
    absent_claims = validation.claims_from_literature_table(absent_table, dataset)
    erbb2 = next(claim for claim in absent_claims if claim.biomarker_gene == "ERBB2")
    absent = dict(validation.resolve_claim_drug(dataset, erbb2))
    if absent["adjudication"] != "UNADJUDICATED":
        raise CheckFailure("an absent listed drug was substituted instead of UNADJUDICATED")
    if absent["resolved_drug"] is not None:
        raise SchemaFailure("the absent-drug resolution returned a drug")
    _record(
        checks,
        "REVIEW_GATE",
        True,
        {
            "reviewed_resolutions": {
                claim_id: record["resolved_drug"]
                for claim_id, record in resolutions.items()
                if record["adjudication"] == "ADJUDICABLE"
            },
            "gated_unreviewed_claims": sorted(unreviewed),
            "absent_drug_policy": absent["reason"],
            "claim_set_preserved": True,
        },
    )


def verify_digest_replay(checks: list[dict[str, Any]]) -> None:
    first = validation.run_synthetic_validation(
        config=REPLAY_CONFIG, predictor=REPLAY_PREDICTOR,
    )
    second = validation.run_synthetic_validation(
        config=REPLAY_CONFIG, predictor=REPLAY_PREDICTOR,
    )
    first_payload = json.dumps(first.to_dict(), sort_keys=True)
    second_payload = json.dumps(second.to_dict(), sort_keys=True)
    if first.digest != second.digest or first_payload != second_payload:
        raise SchemaFailure("two independent reduced runs produced different reports")
    _recompute_digest(first)
    if first.preregistered_claim_ids != first.evaluated_claim_ids:
        raise SchemaFailure("the report scores a different claim set than it froze")
    _record(
        checks, "DIGEST_REPLAY", True,
        {"report_digest": first.digest, "runs": 2,
         "claim_count": first.claim_count},
    )


def verify_boundaries(
    checks: list[dict[str, Any]], report: validation.ValidationReport,
) -> None:
    source = MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    leaked = sorted(imported & set(validation.FORBIDDEN_NETWORK_MODULES))
    if leaked:
        raise CheckFailure(f"the validation module imports network modules: {leaked}")
    payload = json.dumps(report.to_dict(), sort_keys=True)
    for marker in ("/Users/", "\\\\Users", "tests/fixtures", "file://", "http://",
                   "https://"):
        if marker in payload:
            raise CheckFailure(f"the report payload carries the path/URL marker {marker!r}")
    readiness = report.readiness
    if not (readiness.validation_ready and readiness.predict_ready):
        raise CheckFailure("the synthetic report is not validation/predict ready")
    if readiness.causal_claim_ready or readiness.mechanism_claim_ready or (
        readiness.absolute_claim_ready
    ):
        raise CheckFailure("a causal/mechanism/absolute claim readiness is set")
    if readiness.network_used or report.policy.get("network_used") is not False:
        raise CheckFailure("the report records network use")
    if report.dataset_source_kind != "synthetic":
        raise CheckFailure("the main report is not synthetic-only")
    if report.partial.training_label_source != validation.TRAINING_LABEL_SOURCE:
        raise CheckFailure("the report does not declare the PRISM training labels")
    for key in (
        "post_hoc_additions_forbidden", "preregistered_before_fit",
        "literature_claims_are_not_training_labels", "no_drug_substitution",
        "unadjudicated_when_drug_absent", "tissue_confounder_mandatory",
    ):
        if report.policy.get(key) is not True:
            raise CheckFailure(f"the report policy {key} is not frozen true")
    _record(
        checks,
        "BOUNDARIES",
        True,
        {
            "synthetic_only": True,
            "validation_ready": readiness.validation_ready,
            "predict_ready": readiness.predict_ready,
            "causal_claim_ready": False,
            "mechanism_claim_ready": False,
            "absolute_claim_ready": False,
            "network_imports": sorted(imported),
            "network_used": False,
        },
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline Stage M-4 literature-claim validation verifier "
                    "(synthetic smoke).",
    )
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="run the offline synthetic end-to-end smoke (required: no real-data mode exists)",
    )
    parser.add_argument(
        "--claim-table",
        type=Path,
        default=DEFAULT_CLAIM_TABLE,
        help="optional frozen M-1 literature claim-table JSON (default: committed fixture)",
    )
    parser.add_argument(
        "--json", type=Path, default=None,
        help="write the verifier report JSON to this path",
    )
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
        "command": [
            "verify_stage_m_validation.py",
            *list(sys.argv[1:] if argv is None else argv),
        ],
    }
    try:
        report = verify_claim_statuses(checks)
        verify_negative_controls(checks, report)
        verify_partial_recovery(checks, report)
        verify_confounding(checks, report)
        verify_review_gate(checks, args.claim_table)
        verify_digest_replay(checks)
        verify_boundaries(checks, report)
    except CheckFailure as exc:
        summary.update(
            {"status": "FAIL", "exit_code": EXIT_EXPECTATION, "reason": str(exc),
             "checks": checks}
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
        return EXIT_EXPECTATION
    except SchemaFailure as exc:
        summary.update(
            {"status": "FAIL", "exit_code": EXIT_SCHEMA, "reason": str(exc),
             "checks": checks}
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
        return EXIT_SCHEMA
    except (ContractError, ValueError, AssertionError) as exc:
        summary.update(
            {"status": "FAIL", "exit_code": EXIT_SCHEMA,
             "reason": f"{type(exc).__name__}: {exc}", "checks": checks}
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
        return EXIT_SCHEMA
    summary.update({"status": "PASS", "exit_code": EXIT_OK, "checks": checks})
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(summary, indent=2, sort_keys=True),
                             encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
