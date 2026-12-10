#!/usr/bin/env python3
"""Offline verifier for the Stage I-4 G4 real-data admission gate.

The tool re-derives the frozen :class:`cytoweave.stage_i_admission.G4AdmissionReport`
from the committed synthetic checklist and checks the truthfulness of the gate:

* the **complete** synthetic checklist must be ``GO`` with all eight checks
  ``PASS`` and its manifest/report digests must match the pinned values;
* the **partial**, **tampered** and **cross-context** negative checklists must
  be ``NO_GO`` with exactly the expected failing check statuses (a gate that
  silently admits any of them is a failure);
* every report is deterministic, carries no local absolute path, and is
  produced without any fitting, execution or network access.

Exit codes (design ``docs/design/stage-i-discovery-and-data-admission.md`` §6
and §8 I-4):

* ``0`` -- the gate is ``GO`` for the complete checklist, the negative
  checklists are truthfully ``NO_GO``, and all pins match;
* ``3`` -- the gate returned ``NO_GO`` where a ``GO`` was expected, or it
  admitted a negative checklist;
* ``2`` -- strict-schema failure, digest drift, or an expectation mismatch
  (missing negative fixture, changed check status).

With ``--manifest PATH`` the tool evaluates one manifest (file or directory)
and exits ``0`` for ``GO``, ``3`` for ``NO_GO`` and ``2`` for a schema error;
the pinned-expectation checks are skipped in that mode.

Run from the repository root:

    PYTHONPATH=src python3 tools/verify/verify_stage_i_admission.py
    PYTHONPATH=src python3 tools/verify/verify_stage_i_admission.py \\
        --manifest tests/fixtures/stage_i_admission_synthetic/partial
    PYTHONPATH=src python3 tools/verify/verify_stage_i_admission.py --json /tmp/g4.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from cytoweave.errors import ContractError
import cytoweave.stage_i_admission as admission


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FIXTURE_ROOT = ROOT / "tests" / "fixtures" / "stage_i_admission_synthetic"

VERIFIER_ID = "tools/verify/verify_stage_i_admission.py"
REPORT_SCHEMA = "cytoweave.stage_i.g4_admission_verifier/v1"

#: Pinned content digests of the committed complete checklist.  Regenerating the
#: fixture or changing report construction requires updating these pins in the
#: same commit; a mismatch is reported as drift (exit ``2``), never silently
#: accepted.
PINNED_COMPLETE_MANIFEST_DIGEST = (
    "615432dfad205e056ec1e80e3614c3b5ca6334c2997d512a28e5bf09059e67a2"
)
PINNED_COMPLETE_REPORT_DIGEST = (
    "f0505d2d8fa67d976c7a170a0c8cfca56f0aac96957f0a3389bbc4f4f00571ff"
)

#: Expected failing statuses for the committed negative checklists.  Any
#: ``GO``, unexpected failing check or unexpected status is a truthfulness
#: failure; the tool reports it rather than trusting the input.
NEGATIVE_EXPECTATIONS: dict[str, dict[str, str]] = {
    "partial": {
        "BYTES_LICENSE": "NOT_TESTABLE",
        "CONTEXT_NO_STITCH": "NOT_TESTABLE",
        "TIME": "FAIL",
        "INTERVENTION": "FAIL",
        "REPLICATES": "FAIL",
        "CALIBRATION": "FAIL",
        "PREREGISTER": "FAIL",
        "EVIDENCE": "FAIL",
    },
    "tampered": {"BYTES_LICENSE": "FAIL"},
    "cross-context": {"CONTEXT_NO_STITCH": "FAIL"},
}


def _statuses(report: admission.G4AdmissionReport) -> dict[str, str]:
    return {item.check_id: item.status.value for item in report.checks}


def _report_payload(report: admission.G4AdmissionReport) -> dict[str, Any]:
    return {
        "decision": report.decision,
        "status": report.status.value,
        "manifest_digest": report.manifest_digest,
        "report_digest": report.digest,
        "failed_checks": list(report.failed_checks),
        "checks": _statuses(report),
        "blockers": list(report.blockers),
    }


def _load_and_evaluate(path: Path) -> admission.G4AdmissionReport:
    return admission.evaluate_admission(admission.load_admission_manifest(path))


def _single_manifest(manifest_path: Path) -> tuple[int, dict[str, Any]]:
    try:
        report = _load_and_evaluate(manifest_path)
    except ContractError as error:
        codes = sorted({item.code for item in error.report.errors})
        payload = {
            "verifier": VERIFIER_ID,
            "schema": REPORT_SCHEMA,
            "mode": "single-manifest",
            "manifest": str(manifest_path),
            "ok": False,
            "error": "schema",
            "diagnostic_codes": codes,
            "exit_code": 2,
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        print(f"Stage I-4 G4 admission: SCHEMA FAILURE ({', '.join(codes)})")
        return 2, payload
    payload = {
        "verifier": VERIFIER_ID,
        "schema": REPORT_SCHEMA,
        "mode": "single-manifest",
        "manifest": str(manifest_path),
        "ok": report.go,
        "exit_code": 0 if report.go else 3,
        **_report_payload(report),
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    if report.go:
        print("Stage I-4 G4 admission: GO (all 8 checks PASS)")
    else:
        print(f"Stage I-4 G4 admission: NO_GO ({len(report.blockers)} blocker(s))")
        for blocker in report.blockers:
            print(f"  {blocker}")
    return payload["exit_code"], payload


def _full_run(fixture_root: Path, require_pins: bool) -> tuple[int, dict[str, Any]]:
    complete = fixture_root / "complete"
    try:
        report = _load_and_evaluate(complete)
    except ContractError as error:
        codes = sorted({item.code for item in error.report.errors})
        payload = {
            "verifier": VERIFIER_ID,
            "schema": REPORT_SCHEMA,
            "mode": "complete-and-negatives",
            "fixture": str(fixture_root),
            "ok": False,
            "error": "schema",
            "diagnostic_codes": codes,
            "exit_code": 2,
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        print(f"Stage I-4 G4 admission: SCHEMA FAILURE ({', '.join(codes)})")
        return 2, payload

    manifest_pin_ok = report.manifest_digest == PINNED_COMPLETE_MANIFEST_DIGEST
    report_pin_ok = report.digest == PINNED_COMPLETE_REPORT_DIGEST
    drift = require_pins and not (manifest_pin_ok and report_pin_ok)

    negatives: dict[str, Any] = {}
    expectation_failure = False
    admitted = False
    for name, expected in sorted(NEGATIVE_EXPECTATIONS.items()):
        negative_path = fixture_root / name
        if not negative_path.is_dir():
            negatives[name] = {"error": "missing-negative-fixture", "expected": expected}
            expectation_failure = True
            continue
        try:
            negative_report = _load_and_evaluate(negative_path)
        except ContractError as error:
            negatives[name] = {
                "error": "schema",
                "diagnostic_codes": sorted({item.code for item in error.report.errors}),
                "expected": expected,
            }
            expectation_failure = True
            continue
        observed = {
            check_id: status
            for check_id, status in _statuses(negative_report).items()
            if status != "PASS"
        }
        negatives[name] = {
            "decision": negative_report.decision,
            "failed_checks": list(negative_report.failed_checks),
            "checks": observed,
            "report_digest": negative_report.digest,
            "expected": expected,
        }
        if negative_report.go:
            admitted = True
        if observed != expected:
            expectation_failure = True

    exit_code = 0
    if drift or expectation_failure:
        exit_code = 2
    elif report.decision != admission.DECISION_GO or admitted:
        exit_code = 3

    payload = {
        "verifier": VERIFIER_ID,
        "schema": REPORT_SCHEMA,
        "mode": "complete-and-negatives",
        "fixture": (
            str(fixture_root.relative_to(ROOT))
            if fixture_root.is_relative_to(ROOT)
            else str(fixture_root)
        ),
        "complete": _report_payload(report),
        "negative": negatives,
        "pins": {
            "manifest_digest": {
                "expected": PINNED_COMPLETE_MANIFEST_DIGEST,
                "observed": report.manifest_digest,
                "ok": manifest_pin_ok,
            },
            "report_digest": {
                "expected": PINNED_COMPLETE_REPORT_DIGEST,
                "observed": report.digest,
                "ok": report_pin_ok,
            },
        },
        "drift": drift,
        "expectation_failure": expectation_failure,
        "ok": exit_code == 0,
        "exit_code": exit_code,
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    if exit_code == 0:
        print(
            "Stage I-4 G4 admission: GO (8/8 checks PASS); "
            f"{len(NEGATIVE_EXPECTATIONS)} negative checklist(s) correctly NO_GO"
        )
    elif exit_code == 3:
        print("Stage I-4 G4 admission: NO_GO or an admitted negative checklist")
        for blocker in report.blockers:
            print(f"  {blocker}")
        for name, record in negatives.items():
            if record.get("decision") == "GO":
                print(f"  {name}: WRONGLY ADMITTED")
    else:
        print("Stage I-4 G4 admission: SCHEMA/DRIFT/EXPECTATION failure")
        if drift:
            print(
                "  digest drift: manifest_ok="
                f"{manifest_pin_ok} report_ok={report_pin_ok}"
            )
        for name, record in negatives.items():
            if record.get("error") or record.get("checks") != record.get("expected"):
                print(f"  {name}: {record}")
        if report.decision != admission.DECISION_GO and not report_pin_ok:
            for blocker in report.blockers:
                print(f"  {blocker}")
    return exit_code, payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Offline Stage I-4 G4 admission verifier: complete checklist GO, "
            "negative checklists truthfully NO_GO, pinned digests."
        )
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Evaluate one manifest file or fixture directory instead of the checklist set.",
    )
    parser.add_argument(
        "--fixture-root",
        type=Path,
        default=None,
        help=(
            "Synthetic checklist root containing complete/partial/tampered/"
            "cross-context (default: the repository fixture)."
        ),
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        help="Write the verification payload to this JSON path.",
    )
    parser.add_argument(
        "--no-pins",
        action="store_true",
        help="Skip the pinned complete-manifest/report digest comparison (not for CI).",
    )
    args = parser.parse_args(argv)

    if args.manifest is not None:
        code, payload = _single_manifest(args.manifest)
    else:
        fixture_root = (
            args.fixture_root if args.fixture_root is not None else DEFAULT_FIXTURE_ROOT
        )
        code, payload = _full_run(fixture_root, require_pins=not args.no_pins)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return code


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
