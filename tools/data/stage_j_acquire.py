#!/usr/bin/env python3
"""Stage J-1 controlled acquisition CLI for the real-data source catalog.

Design authority: ``docs/design/stage-j-real-data-recovery.md`` §1 (source
metadata review), §2.1 (controlled acquisition, ``source.lock.json``) and §6
(J-1 acceptance row).  The CLI has three deliberately narrow commands:

``report --offline <fixture-dir>``
    Read the committed **metadata-only** catalog fixture, render the frozen
    ``NO_GO`` desk review (JSON on stdout, optional JSON/Markdown artifacts) and
    never touch the network.  A desk review is not a G4 decision: the exit code
    is ``0`` when a truthful ``NO_GO`` review is produced.

``probe --allow-network --url ...``
    Optional metadata probe.  It requires an explicit ``--allow-network``
    opt-in, a bounded timeout and read-size cap, only talks to the reviewed
    archive hosts over HTTPS, and never writes a response body, a downloaded
    file or any data artifact.  Response bodies are read only far enough to
    enforce the size cap and are immediately discarded.

``import-local --root <dir> --lock <lock.json>``
    Validate an already obtained, user-authorized local dataset against its
    strict lock file.  It verifies exact bytes and SHA-256 inside the authorized
    root, rejects escape/tamper/undeclared members, and never fetches or copies.

Exit codes:

* ``0`` -- a truthful ``NO_GO`` desk review, a successful metadata probe, or a
  validated local import;
* ``2`` -- strict-schema/tamper/usage failure (including a missing explicit
  ``--offline`` or ``--allow-network`` opt-in, a rejected probe URL policy, or a
  failed local-import validation);
* ``3`` -- unexpected ``GO`` (a desk review/mini-report claimed a G4 decision;
  the J-1 tool stops instead of emitting a GO);
* ``4`` -- probe transport or size-cap failure (timeout, HTTP error, oversized
  metadata response).

No command downloads or stores raw or processed data bytes.  The module-level
imports of this file are network-free; ``urllib`` is imported lazily only inside
the probed path and only after the explicit opt-in.

Run from the repository root:

    PYTHONPATH=src python3 tools/data/stage_j_acquire.py report --offline \\
        tests/fixtures/stage_j_catalog
    PYTHONPATH=src python3 tools/data/stage_j_acquire.py probe --allow-network \\
        --url https://www.ebi.ac.uk/pride/ws/archive/v2/projects/PXD003660
    PYTHONPATH=src python3 tools/data/stage_j_acquire.py import-local \\
        --root /data/stage-j --lock /data/stage-j/source.lock.json
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Callable, Sequence, TextIO

from cytoweave.errors import ContractError
import cytoweave.stage_j_catalog as catalog


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FIXTURE_DIRECTORY = ROOT / "tests" / "fixtures" / "stage_j_catalog"

#: Machine-readable CLI output schema (error and non-report envelopes).
CLI_OUTPUT_SCHEMA = "cytoweave.stage_j.acquire_cli/v1"

EXIT_OK = 0
EXIT_SCHEMA = 2
EXIT_UNEXPECTED_GO = 3
EXIT_PROBE_FAILED = 4

MAX_PROBE_TIMEOUT_SECONDS = 30.0
MAX_PROBE_BYTES = 1024 * 1024
DEFAULT_PROBE_TIMEOUT = 5.0
DEFAULT_PROBE_MAX_BYTES = 64 * 1024

#: Metadata probes are limited to the reviewed public archive hosts.
PROBE_ALLOWED_HOSTS: tuple[str, ...] = (
    "www.ebi.ac.uk",
    "ftp.pride.ebi.ac.uk",
    "proteomecentral.proteomexchange.org",
    "www.ncbi.nlm.nih.gov",
    "ftp.ncbi.nlm.nih.gov",
    "www.metabolomicsworkbench.org",
)

PROBE_METHODS = frozenset({"HEAD", "GET"})


class ProbeRefused(RuntimeError):
    """A probe was refused by the explicit-opt-in / host / bound policy."""


class ProbeFailure(RuntimeError):
    """A probe was allowed but the metadata request failed or exceeded a cap."""


# ---------------------------------------------------------------------------
# Output helpers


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
) -> dict[str, Any]:
    return {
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


def _contract_error_payload(command: str, error: ContractError) -> dict[str, Any]:
    codes = sorted({diagnostic.code for diagnostic in error.report.errors})
    return _error_payload(
        command,
        "schema_or_tamper",
        "The catalog input failed strict schema/byte validation; nothing was fetched or fitted.",
        exit_code=EXIT_SCHEMA,
        diagnostic_codes=codes,
    )


def _write_artifact(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


# ---------------------------------------------------------------------------
# ``report --offline``


def run_report(
    fixture: str | Path,
    *,
    offline: bool,
    json_path: Path | None = None,
    markdown_path: Path | None = None,
    loader: Callable[[str | Path], catalog.CatalogFixture] | None = None,
    out: TextIO | None = None,
) -> int:
    """Render the offline desk review; return the process exit code."""

    if not offline:
        _emit(
            _error_payload(
                "report",
                "offline_required",
                "Reporting is offline by design: pass --offline explicitly; J-1 never acquires a remote catalog implicitly.",
                exit_code=EXIT_SCHEMA,
            ),
            out,
        )
        return EXIT_SCHEMA

    load = loader if loader is not None else catalog.load_catalog_fixture
    try:
        loaded = load(Path(fixture))
    except ContractError as error:
        _emit(_contract_error_payload("report", error), out)
        return EXIT_SCHEMA

    review = getattr(loaded, "primary_review", None)
    decision = getattr(review, "decision", None)
    if decision != catalog.DECISION_NO_GO:
        _emit(
            _error_payload(
                "report",
                "unexpected_go",
                (
                    "A Stage J-1 desk review can only be NO_GO; a GO requires a byte-pinned "
                    "G4AdmissionReport produced by stage_i_admission. Stopping instead of "
                    "emitting a GO."
                ),
                exit_code=EXIT_UNEXPECTED_GO,
            ),
            out,
        )
        return EXIT_UNEXPECTED_GO

    try:
        report = catalog.build_desk_review_report(review)
        json_text = catalog.render_report_json(report)
        markdown_text = catalog.render_report_markdown(report)
    except ContractError as error:
        _emit(_contract_error_payload("report", error), out)
        return EXIT_SCHEMA

    if json_path is not None:
        try:
            _write_artifact(Path(json_path), json_text)
        except OSError as error:
            _emit(
                _error_payload(
                    "report",
                    "artifact_write_failed",
                    f"Could not write the JSON artifact: {type(error).__name__}.",
                    exit_code=EXIT_SCHEMA,
                ),
                out,
            )
            return EXIT_SCHEMA
    if markdown_path is not None:
        try:
            _write_artifact(Path(markdown_path), markdown_text)
        except OSError as error:
            _emit(
                _error_payload(
                    "report",
                    "artifact_write_failed",
                    f"Could not write the Markdown artifact: {type(error).__name__}.",
                    exit_code=EXIT_SCHEMA,
                ),
                out,
            )
            return EXIT_SCHEMA

    stream = out if out is not None else sys.stdout
    stream.write(json_text)
    return EXIT_OK


# ---------------------------------------------------------------------------
# ``probe`` (metadata only, explicit opt-in, bounded, never writes data)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _probe_request(url: str, method: str) -> Any:
    import urllib.request

    return urllib.request.Request(url, method=method)


def _default_opener(request: Any, timeout: float) -> Any:
    import urllib.request

    return urllib.request.urlopen(request, timeout=timeout)


def _allowed_probe_host(url: str) -> str:
    # Parsing only; imported lazily to keep module-level imports network-free.
    from urllib.parse import urlsplit

    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname:
        raise ProbeRefused(f"Metadata probes require an absolute https URL, got {url!r}.")
    host = parts.hostname.lower()
    allowed = any(host == name or host.endswith("." + name) for name in PROBE_ALLOWED_HOSTS)
    if not allowed:
        raise ProbeRefused(
            f"Metadata probes are limited to the reviewed archive hosts "
            f"{list(PROBE_ALLOWED_HOSTS)}, got {host!r}."
        )
    return host


def _content_length(headers: Any) -> int | None:
    getter = getattr(headers, "get", None)
    if getter is None:
        return None
    try:
        value = getter("Content-Length")
    except (KeyError, TypeError):  # pragma: no cover - defensive
        return None
    if value is None:
        return None
    try:
        length = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    return length if length >= 0 else None


def _response_status(response: Any) -> int | None:
    status = getattr(response, "status", None)
    if status is None:
        code = getattr(response, "getcode", None)
        status = code() if callable(code) else None
    if status is None:
        return None
    try:
        return int(status)
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return None


def probe_metadata(
    url: str,
    *,
    allow_network: bool,
    method: str = "HEAD",
    timeout: float = DEFAULT_PROBE_TIMEOUT,
    max_bytes: int = DEFAULT_PROBE_MAX_BYTES,
    opener: Callable[[Any, float], Any] | None = None,
    clock: Callable[[], datetime] | None = None,
) -> catalog.ProbeRecord:
    """Probe one metadata endpoint and return a bounded, body-free record.

    The function refuses unless ``allow_network`` is true, refuses non-HTTPS or
    non-allowlisted hosts, caps the timeout and the read size, and discards any
    response body instead of storing or writing it.
    """

    if not allow_network:
        raise ProbeRefused(
            "Metadata probing requires the explicit --allow-network opt-in; no connection was attempted."
        )
    _allowed_probe_host(url)
    if method not in PROBE_METHODS:
        raise ProbeRefused(f"Probe method must be one of {sorted(PROBE_METHODS)}, got {method!r}.")
    if not 0 < float(timeout) <= MAX_PROBE_TIMEOUT_SECONDS:
        raise ProbeRefused(
            f"Probe timeout must be in (0, {MAX_PROBE_TIMEOUT_SECONDS}] seconds, got {timeout!r}."
        )
    if not 0 < int(max_bytes) <= MAX_PROBE_BYTES:
        raise ProbeRefused(
            f"Probe read cap must be in (0, {MAX_PROBE_BYTES}] bytes, got {max_bytes!r}."
        )

    open_connection = opener if opener is not None else _default_opener
    request = _probe_request(url, method)
    try:
        response = open_connection(request, float(timeout))
    except Exception as error:  # noqa: BLE001 - transport failures are reported, not raised raw
        raise ProbeFailure(
            f"Metadata request failed ({type(error).__name__}); no data was written."
        ) from error

    try:
        status = _response_status(response)
        headers = getattr(response, "headers", None)
        content_length = _content_length(headers)
        if method == "GET":
            if content_length is not None and content_length > int(max_bytes):
                raise ProbeFailure(
                    f"Metadata response declares {content_length} bytes, above the "
                    f"{max_bytes}-byte cap; it was not read."
                )
            read = getattr(response, "read", None)
            if callable(read):
                body = read(int(max_bytes) + 1)
                # The body is deliberately dropped here: only the size is checked.
                if len(body) > int(max_bytes):
                    raise ProbeFailure(
                        f"Metadata response exceeded the {max_bytes}-byte read cap; it was discarded."
                    )
    finally:
        close = getattr(response, "close", None)
        if callable(close):
            close()

    reachable = status is not None and 200 <= status < 400
    timestamp = (clock if clock is not None else _utc_now)()
    if not isinstance(timestamp, datetime) or timestamp.tzinfo is None:
        raise ProbeRefused("The probe clock must return a timezone-aware datetime.")
    probe_at = timestamp.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if method == "HEAD":
        note = "HEAD metadata probe only; no response body was read or written."
    else:
        note = (
            f"GET metadata probe; at most {max_bytes} response bytes were read to enforce the "
            "size cap and immediately discarded (never stored or written)."
        )
    if not reachable:
        note = f"Metadata response status {status!r} is not a successful 2xx/3xx reachability result. {note}"
    return catalog.ProbeRecord(
        method="GET" if method == "GET" else "HEAD",
        url=url,
        probe_at=probe_at,
        http_status=status,
        reachable=reachable,
        content_length_bytes=content_length,
        note=note,
    )


def run_probe(
    urls: Sequence[str],
    *,
    allow_network: bool,
    method: str = "HEAD",
    timeout: float = DEFAULT_PROBE_TIMEOUT,
    max_bytes: int = DEFAULT_PROBE_MAX_BYTES,
    opener: Callable[[Any, float], Any] | None = None,
    clock: Callable[[], datetime] | None = None,
    out: TextIO | None = None,
) -> int:
    """Run the metadata-only probe command; return the process exit code."""

    if not allow_network:
        _emit(
            _error_payload(
                "probe",
                "network_opt_in_required",
                "Metadata probing requires the explicit --allow-network opt-in; no connection was attempted.",
                exit_code=EXIT_SCHEMA,
            ),
            out,
        )
        return EXIT_SCHEMA
    if not urls:
        _emit(
            _error_payload("probe", "missing_target", "At least one --url is required.", exit_code=EXIT_SCHEMA),
            out,
        )
        return EXIT_SCHEMA

    probes: list[dict[str, Any]] = []
    for url in urls:
        try:
            record = probe_metadata(
                url,
                allow_network=True,
                method=method,
                timeout=timeout,
                max_bytes=max_bytes,
                opener=opener,
                clock=clock,
            )
        except ProbeRefused as error:
            _emit(
                _error_payload("probe", "probe_refused", str(error), exit_code=EXIT_SCHEMA),
                out,
            )
            return EXIT_SCHEMA
        except ProbeFailure as error:
            _emit(
                _error_payload("probe", "probe_failed", str(error), exit_code=EXIT_PROBE_FAILED),
                out,
            )
            return EXIT_PROBE_FAILED
        probes.append(record.to_dict())

    _emit(
        {
            "schema": CLI_OUTPUT_SCHEMA,
            "command": "probe",
            "ok": True,
            "network_used": True,
            "writes_data": False,
            "probe_count": len(probes),
            "probes": probes,
            "message": (
                "Metadata-only probe; response bodies are bounded and discarded, and no file or data "
                "artifact is written. A probe never confirms content, hash, calibration or license."
            ),
            "exit_code": EXIT_OK,
        },
        out,
    )
    return EXIT_OK


# ---------------------------------------------------------------------------
# ``import-local`` (validate an authorized local dataset, never fetch/copy)


def run_import_local(
    root: str | Path,
    lock: str | Path,
    *,
    out: TextIO | None = None,
) -> int:
    """Validate a local dataset against its lock; return the process exit code."""

    try:
        report = catalog.validate_local_import(root, lock)
    except ContractError as error:
        _emit(_contract_error_payload("import-local", error), out)
        return EXIT_SCHEMA
    _emit(
        {
            "schema": CLI_OUTPUT_SCHEMA,
            "command": "import-local",
            "ok": True,
            "network_used": False,
            "writes_data": False,
            "report": report.to_dict(),
            "exit_code": EXIT_OK,
        },
        out,
    )
    return EXIT_OK


# ---------------------------------------------------------------------------
# Argument parsing


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stage_j_acquire.py",
        description=(
            "Stage J-1 controlled acquisition CLI: offline catalog desk review, "
            "explicit-opt-in metadata probes, and local-import validation. "
            "It never downloads or stores real data."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Exit codes: 0 ok/NO_GO desk review, 2 schema/tamper/usage, "
            "3 unexpected GO, 4 probe transport/size failure."
        ),
    )
    commands = parser.add_subparsers(dest="command", required=True)

    report = commands.add_parser(
        "report",
        help="render the offline NO_GO desk review from a metadata-only catalog fixture",
    )
    report.add_argument(
        "fixture",
        nargs="?",
        default=str(DEFAULT_FIXTURE_DIRECTORY),
        help="metadata-only catalog fixture directory (default: tests/fixtures/stage_j_catalog)",
    )
    report.add_argument(
        "--offline",
        action="store_true",
        required=True,
        help="explicitly render without network access (required)",
    )
    report.add_argument("--json", type=Path, default=None, help="also write the JSON desk review")
    report.add_argument(
        "--markdown", type=Path, default=None, help="also write the Markdown desk review"
    )

    probe = commands.add_parser(
        "probe", help="metadata-only probe of reviewed archive hosts (explicit opt-in)"
    )
    probe.add_argument(
        "--allow-network",
        action="store_true",
        help="explicit opt-in required before any metadata connection is attempted",
    )
    probe.add_argument(
        "--url",
        action="append",
        default=[],
        help="https metadata URL to probe; only reviewed archive hosts are allowed",
    )
    probe.add_argument("--method", choices=sorted(PROBE_METHODS), default="HEAD")
    probe.add_argument("--timeout", type=float, default=DEFAULT_PROBE_TIMEOUT)
    probe.add_argument("--max-bytes", type=int, default=DEFAULT_PROBE_MAX_BYTES)

    importer = commands.add_parser(
        "import-local",
        help="validate an already obtained authorized local dataset against a strict lock file",
    )
    importer.add_argument("--root", required=True, help="authorized local data directory")
    importer.add_argument("--lock", required=True, help="strict source.lock.json path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "report":
        return run_report(
            args.fixture,
            offline=args.offline,
            json_path=args.json,
            markdown_path=args.markdown,
        )
    if args.command == "probe":
        return run_probe(
            args.url,
            allow_network=args.allow_network,
            method=args.method,
            timeout=args.timeout,
            max_bytes=args.max_bytes,
        )
    if args.command == "import-local":
        return run_import_local(args.root, args.lock)
    raise AssertionError(f"unhandled command {args.command!r}")  # pragma: no cover


if __name__ == "__main__":
    raise SystemExit(main())
