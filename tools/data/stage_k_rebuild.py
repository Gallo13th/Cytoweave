#!/usr/bin/env python3
"""Stage K-1 deterministic rebuild CLI for relative EV2 data ingestion.

Design authority: ``docs/design/stage-k-relative-data-discovery.md`` §1/§1.1,
§1.2 and §6 (the K-1 acceptance row).  The CLI has two deliberately separate
modes:

``--check --synthetic``
    Rebuild the committed, self-authored synthetic fixture entirely in memory
    from its code-generated inputs, compare every member byte-for-byte with
    ``tests/fixtures/stage_k_data`` and never write.  This is the offline CI
    acceptance command and it exits non-zero on any mismatch or undeclared
    member.  ``--synthetic`` without ``--check`` is the explicit maintainer
    rebuild (requires ``--force`` over an existing fixture).

``--evidence PATH --output DIR --ack-license CC0-1.0 --sha256 HEX``
    The local-only real-data path.  It refuses without:

    * an existing caller-provided local workbook path;
    * a caller-pinned expected SHA-256 (and, when supplied, byte count);
    * an explicit ``CC0-1.0`` Dataset EV2 license acknowledgement;
    * an output directory outside this repository (real EV2-derived intensity
      products are ``local_only`` and may never be committed).

    Only then does it stream the fixed EV2 worksheets read-only, rebuild the
    deterministic normalized panel / site observations / sample map / exclusion
    ledger / QC manifest / source lock and write them to the caller's local
    directory.  It never downloads, never writes to the workbook and never
    prints dataset rows.

Exit codes:

* ``0`` -- successful check, rebuild or local import;
* ``1`` -- synthetic check mismatch (byte drift, missing/undeclared member);
* ``2`` -- refusal, strict-schema/tamper failure or usage error;
* ``3`` -- unexpected non-``NO_GO`` state for the relative-only products.

Run from the repository root:

    PYTHONPATH=src python3 tools/data/stage_k_rebuild.py --check --synthetic

    PYTHONPATH=src python3 tools/data/stage_k_rebuild.py \\
        --evidence /path/to/MOESM4.xlsx \\
        --sha256 dc0ed9f2738726221424cc779fa1ec6762234b8fa5224307178d1ca8944db454 \\
        --ack-license CC0-1.0 \\
        --output "$HOME/aivc_data/stage_k_ev2"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence, TextIO


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from cytoweave.errors import ContractError  # noqa: E402  (path bootstrap above)
import cytoweave.stage_k_data as stage_k  # noqa: E402  (path bootstrap above)


#: Machine-readable CLI envelope schema.
CLI_OUTPUT_SCHEMA = "cytoweave.stage_k.rebuild_cli/v1"

EXIT_OK = 0
EXIT_MISMATCH = 1
EXIT_REFUSED = 2
EXIT_UNEXPECTED_STATE = 3


def _emit(payload: dict[str, Any], out: TextIO | None = None) -> None:
    stream = out if out is not None else sys.stdout
    stream.write(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def _error_payload(
    command: str,
    error: str,
    message: str,
    *,
    exit_code: int,
    diagnostic_codes: Sequence[str] = (),
    **extra: Any,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema": CLI_OUTPUT_SCHEMA,
        "command": command,
        "ok": False,
        "error": error,
        "message": message,
        "diagnostic_codes": sorted(set(diagnostic_codes)),
        "network_used": False,
        "writes_data": False,
        "exit_code": exit_code,
    }
    payload.update(extra)
    return payload


def _contract_error_payload(command: str, error: ContractError) -> dict[str, Any]:
    codes = sorted({diagnostic.code for diagnostic in error.report.errors})
    first = error.report.errors[0] if error.report.errors else None
    message = "The Stage K-1 input failed validation; no data product was written."
    if first is not None:
        message = f"{message} First diagnostic: {first.code} at {first.path}."
    return _error_payload(
        command,
        "refused_or_invalid",
        message,
        exit_code=EXIT_REFUSED,
        diagnostic_codes=codes,
    )


def _check_report(command: str, report: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema": CLI_OUTPUT_SCHEMA,
        "command": command,
        "ok": report["status"] == "ok",
        "network_used": False,
        "writes_data": False,
        "report": report,
        "exit_code": EXIT_OK if report["status"] == "ok" else EXIT_MISMATCH,
    }


def _local_report(command: str, report: stage_k.LocalRebuildReport) -> dict[str, Any]:
    return {
        "schema": CLI_OUTPUT_SCHEMA,
        "command": command,
        "ok": True,
        "network_used": False,
        "writes_data": True,
        "local_only": report.local_only,
        "real_data": report.real_data,
        "license_acknowledged": report.license_acknowledged,
        "output_dir": report.output_dir,
        "files": list(report.files),
        "digests": dict(report.digests),
        "dataset_sha256": report.dataset_sha256,
        "counts": dict(report.counts),
        "message": (
            "Local-only EV2 relative products written. They are derived from CC0 mark-up "
            "supplementary data, contain real intensity values and must never be committed; "
            "no network was used."
        ),
        "exit_code": EXIT_OK,
    }


def run_synthetic_check(
    fixture: str | Path | None,
    *,
    out: TextIO | None = None,
) -> int:
    """Rebuild the synthetic fixture in memory and compare it byte-for-byte."""

    try:
        report = stage_k.check_synthetic(fixture)
    except ContractError as error:
        _emit(_contract_error_payload("check-synthetic", error), out)
        return EXIT_REFUSED
    payload = _check_report("check-synthetic", dict(report))
    _emit(payload, out)
    return int(payload["exit_code"])


def run_synthetic_write(
    fixture: str | Path | None,
    *,
    force: bool,
    out: TextIO | None = None,
) -> int:
    """Explicit maintainer rebuild of the committed synthetic fixture."""

    target = Path(fixture) if fixture is not None else stage_k.default_fixture_dir()
    if target.exists() and any(entry for entry in target.iterdir()) and not force:
        _emit(
            _error_payload(
                "write-synthetic",
                "overwrite_refused",
                (
                    "The synthetic fixture directory is non-empty; pass --force for an explicit "
                    "maintainer rebuild. A deliberate regeneration must also update the pinned "
                    f"digests in tests/test_stage_k_data.py."
                ),
                exit_code=EXIT_REFUSED,
            ),
            out,
        )
        return EXIT_REFUSED
    try:
        digests = stage_k.write_synthetic_fixture(target)
        report = stage_k.check_synthetic(target)
    except ContractError as error:
        _emit(_contract_error_payload("write-synthetic", error), out)
        return EXIT_REFUSED
    _emit(
        {
            "schema": CLI_OUTPUT_SCHEMA,
            "command": "write-synthetic",
            "ok": report["status"] == "ok",
            "network_used": False,
            "writes_data": True,
            "fixture_dir": target.name,
            "files": sorted(digests),
            "digests": dict(digests),
            "counts": dict(report["counts"]),
            "exit_code": EXIT_OK,
        },
        out,
    )
    return EXIT_OK


def run_local(
    evidence: str | Path | None,
    *,
    output: str | Path | None,
    license_ack: str | None,
    sha256: str | None,
    expected_bytes: int | None,
    panel: str | Path | None,
    include_feimac_sensitivity: bool,
    force: bool,
    out: TextIO | None = None,
) -> int:
    """Run the local-only EV2 rebuild; return the process exit code."""

    if evidence is None:
        _emit(
            _error_payload(
                "local",
                "evidence_path_required",
                "Local mode requires --evidence PATH; K-1 never downloads a dataset implicitly.",
                exit_code=EXIT_REFUSED,
            ),
            out,
        )
        return EXIT_REFUSED
    if output is None:
        _emit(
            _error_payload(
                "local",
                "output_required",
                "Local mode requires --output DIR for the local-only products.",
                exit_code=EXIT_REFUSED,
            ),
            out,
        )
        return EXIT_REFUSED
    if license_ack is None:
        _emit(
            _error_payload(
                "local",
                "license_ack_required",
                (
                    "Local mode requires --ack-license CC0-1.0 after reviewing the Dataset EV2 "
                    "file-level license."
                ),
                exit_code=EXIT_REFUSED,
            ),
            out,
        )
        return EXIT_REFUSED
    if sha256 is None:
        _emit(
            _error_payload(
                "local",
                "sha256_required",
                "Local mode requires --sha256 with the caller-pinned reviewed EV2 digest.",
                exit_code=EXIT_REFUSED,
            ),
            out,
        )
        return EXIT_REFUSED
    try:
        report = stage_k.rebuild_local(
            evidence,
            output_dir=output,
            license_ack=license_ack,
            expected_sha256=sha256,
            expected_bytes=expected_bytes,
            panel_path=panel,
            include_feimac_sensitivity=include_feimac_sensitivity,
            overwrite=force,
        )
    except ContractError as error:
        _emit(_contract_error_payload("local", error), out)
        return EXIT_REFUSED
    payload = _local_report("local", report)
    _emit(payload, out)
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stage_k_rebuild.py",
        description=(
            "Stage K-1 deterministic relative-data rebuild: offline synthetic byte check or "
            "explicitly authorized local-only EV2 ingestion. It never downloads and never "
            "writes real intensity products inside the repository."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Exit codes: 0 ok, 1 synthetic check mismatch, 2 refusal/usage, 3 unexpected state.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="use the committed self-authored synthetic fixture (no real data)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="rebuild in memory and verify the synthetic fixture byte-for-byte (never writes)",
    )
    parser.add_argument(
        "--fixture",
        type=Path,
        default=None,
        help="synthetic fixture directory (default: tests/fixtures/stage_k_data)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="allow overwriting an existing non-empty synthetic fixture or local output directory",
    )
    parser.add_argument("--evidence", type=Path, default=None, help="authorized local EV2 workbook path")
    parser.add_argument("--output", type=Path, default=None, help="local-only output directory")
    parser.add_argument(
        "--ack-license",
        default=None,
        help="explicit Dataset EV2 license acknowledgement token (must be CC0-1.0)",
    )
    parser.add_argument(
        "--sha256",
        default=None,
        help="caller-pinned expected SHA-256 of the local EV2 workbook",
    )
    parser.add_argument(
        "--expected-bytes",
        type=int,
        default=stage_k.EVIDENCE_BYTES,
        help="caller-pinned expected workbook byte count (default: reviewed EV2 size)",
    )
    parser.add_argument("--panel", type=Path, default=None, help="frozen relative panel TSV table")
    parser.add_argument(
        "--include-feimac-sensitivity",
        action="store_true",
        help="record FeIMAC worksheet counts as sensitivity-only metadata (never in the main dataset)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.synthetic and args.check:
        if args.evidence is not None or args.output is not None:
            _emit(
                _error_payload(
                    "check-synthetic",
                    "mode_conflict",
                    "--check --synthetic verifies the committed fixture and never reads local evidence.",
                    exit_code=EXIT_REFUSED,
                )
            )
            return EXIT_REFUSED
        return run_synthetic_check(args.fixture)
    if args.synthetic:
        if args.evidence is not None or args.output is not None or args.ack_license is not None:
            _emit(
                _error_payload(
                    "write-synthetic",
                    "mode_conflict",
                    "Synthetic fixture rebuilding does not read local evidence or write local products.",
                    exit_code=EXIT_REFUSED,
                )
            )
            return EXIT_REFUSED
        return run_synthetic_write(args.fixture, force=args.force)
    if args.check:
        _emit(
            _error_payload(
                "check-synthetic",
                "synthetic_required",
                "--check applies only to the committed synthetic fixture; add --synthetic.",
                exit_code=EXIT_REFUSED,
            )
        )
        return EXIT_REFUSED
    local_flags = any(
        (
            args.output is not None,
            args.ack_license is not None,
            args.sha256 is not None,
            args.panel is not None,
            args.include_feimac_sensitivity,
        )
    )
    if args.evidence is None and not local_flags:
        _emit(
            _error_payload(
                "local",
                "mode_required",
                "Choose either --check --synthetic or the local mode flags (--evidence ...).",
                exit_code=EXIT_REFUSED,
            )
        )
        return EXIT_REFUSED
    return run_local(
        args.evidence,
        output=args.output,
        license_ack=args.ack_license,
        sha256=args.sha256,
        expected_bytes=args.expected_bytes,
        panel=args.panel,
        include_feimac_sensitivity=args.include_feimac_sensitivity,
        force=args.force,
    )


if __name__ == "__main__":
    raise SystemExit(main())
