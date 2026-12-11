#!/usr/bin/env python3
"""Offline, deterministic Stage M-5 integration verifier for the M-1..M-4 chain.

The Stage M design (``docs/design/stage-m-cell-state-multiomics.md`` §7) fixes one
offline integration command::

    PYTHONPATH=src python3 tools/verify/verify_stage_m_demo.py --offline --synthetic-smoke

This verifier re-runs the whole Stage M chain against the **committed fixtures
only** -- never the network, never a real DepMap/CCLE/PRISM matrix and never a
host data directory -- and asserts, in the declared design order:

``SOURCE_LOCK``
    The M-1 synthetic source fixture is byte-rebuilt by the deterministic
    generator, ``tools/data/stage_m_sources.py --check --offline --fixture``
    exits ``0`` with ``network_used=false`` and ``writes_data=false``, the lock
    SHA-256 and fixture manifest digest replay, the five real sources stay
    ``local_only`` with empty (unresolved) download URLs, and the excluded CCLE
    RPPA source keeps an ``unverified`` licence with no inheritance.
``CLAIM_TABLE``
    The frozen ``cytoweave.stage_m.literature_claim_table/v1`` table carries the
    seven design §3 claims, the ``UNADJUDICATED`` absent-drug policy, the frozen
    pre-registration policy flags and the two flagged PMID corrections; the
    table digest is bound by the lock.
``DATASET_ALIGNMENT`` / ``FEATURE_VIEWS`` / ``GROUPED_SPLITS``
    The M-2 synthetic dataset aligns 24 cell lines, six tissues and the five
    design §4 views; the ten missing response rows stay missing (never zero
    filled); the RNA selection is training-fold-only when a split is supplied;
    the cell-line-grouped holdout is tissue stratified, leak-free, and a grouped
    K-fold keeps every cell line on exactly one test side.
``MODEL_METRICS`` / ``BASELINES`` / ``ABLATION`` / ``PREDICT_READINESS``
    The M-3 train-fold PCA/ridge model reproduces the declared held-out result
    (RMSE 0.508, MAE 0.358, Spearman 0.542, calibration slope 0.962), reports
    grouped bootstrap intervals, calibration and binary metrics, is compared
    against the four declared baselines plus the auxiliary drug mean, ablates
    all five views with gains/losses and opens ``predict_ready`` only for the
    declared held-out cell lines.
``CLAIM_STATUSES`` / ``NEGATIVE_CONTROLS`` / ``PARTIAL_RECOVERY`` /
``TISSUE_CONFOUNDING`` / ``REVIEW_GATE``
    The M-4 synthetic adjudication is ``SUPPORTED`` for M-C01/M-C04/M-C05,
    ``NOT_TESTABLE`` for M-C03 and ``UNADJUDICATED`` for M-C02/M-C06, with the
    four negative controls passing inside their declared false-support
    allowance; partial recovery is reported separately from the raw association
    and only for M-C01/M-C04/M-C05; the tissue confounder claim detects a
    lineage response signal while no supported claim stays tissue-explained; and
    the committed M-1 claim table is frozen out of scoring until reviewed.
``DIGEST_REPLAY``
    Two independent M-3 runs and two independent (reduced-budget) M-4 runs
    produce byte-identical payloads and digests that recompute from themselves.
``BOUNDARIES``
    A runtime socket guard observes zero connection attempts, no Stage M module
    imports a network client at module scope, no report payload carries a host
    path or URL, real-data loading is refused inside the repository, every
    committed fixture is unchanged after the run, and the mechanism / causal /
    absolute claim gates stay false.

Exit codes (distinguishable failure classes):

* ``0`` -- every check passed;
* ``2`` -- strict-schema, digest/serialization or determinism failure;
* ``3`` -- M-1 source-lock or claim-table failure;
* ``4`` -- M-2 alignment, view or split failure;
* ``5`` -- M-3 model, baseline, ablation or prediction-readiness failure;
* ``6`` -- M-4 claim status, control, recovery, confounding or review-gate failure;
* ``7`` -- boundary failure: network, host path, real data or an open claim gate.

``--offline`` and ``--synthetic-smoke`` are both required: there is no real-data
mode, and the verifier never writes to a committed fixture.  ``--json`` writes
the machine-readable report and ``--markdown`` the human-readable one; the JSON
report is also printed to stdout.

Run from the repository root:

    PYTHONPATH=src python3 tools/verify/verify_stage_m_demo.py --offline --synthetic-smoke
    PYTHONPATH=src python3 tools/verify/verify_stage_m_demo.py --offline --synthetic-smoke \\
        --json /tmp/stage-m-demo.json --markdown /tmp/stage-m-demo.md
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import socket
import subprocess
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cytoweave.errors import ContractError
from cytoweave.specs import stable_digest
import cytoweave.stage_m_data as stage_m_data
import cytoweave.stage_m_model as stage_m_model
import cytoweave.stage_m_validation as stage_m_validation


VERIFIER_ID = "tools/verify/verify_stage_m_demo.py"
REPORT_SCHEMA = "cytoweave.stage_m.demo_verifier/v1"
MODE = "offline-synthetic-smoke"

SOURCE_FIXTURE_DIR = "tests/fixtures/stage_m_sources"
DATA_FIXTURE_DIR = "tests/fixtures/stage_m_data"
NOTEBOOK_PATH = "notebooks/stage_m_cell_state.ipynb"
SOURCE_TOOL_PATH = "tools/data/stage_m_sources.py"
MODULE_PATHS = (
    "src/cytoweave/stage_m_data.py",
    "src/cytoweave/stage_m_model.py",
    "src/cytoweave/stage_m_validation.py",
    SOURCE_TOOL_PATH,
)

EXIT_OK = 0
EXIT_SCHEMA = 2
EXIT_SOURCES = 3
EXIT_DATA = 4
EXIT_MODEL = 5
EXIT_VALIDATION = 6
EXIT_BOUNDARY = 7

#: Pinned M-1 declarations (committed fixture bytes and manifest digests).
EXPECTED_LOCK_SHA256 = (
    "803045b9fcd465b76b3adbf5da3204a8e0abb269fb9f8558d820f0c36e26e6c7"
)
EXPECTED_CLAIM_TABLE_SHA256 = (
    "faf94a5a81cfecfdfcf1c0b6ebceb6719bdc1e8c4e72e5174afc72f9e6951010"
)
EXPECTED_FIXTURE_MANIFEST_SHA256 = (
    "f836b105389c7f7fd56ad487fcfc9ae9849a9ad479c2a54bbfaf74d8fab2440f"
)
EXPECTED_MANAGED_FILES = 7
EXPECTED_SYNTHETIC_BYTE_FILES = 4
EXPECTED_EXCLUDED_SOURCES = ("ccle_rppa_19q4",)
EXPECTED_REAL_SOURCES = (
    "depmap_public_19q4_v3",
    "depmap_rna_expression",
    "depmap_copy_number",
    "depmap_mutation",
    "prism_repurposing_19q4_v4",
)
EXPECTED_DESIGN_COUNTS = {
    "depmap_public_19q4_v3_bytes": 6759579658,
    "prism_repurposing_19q4_v4_bytes": 1010555140,
    "depmap_rna_cell_lines": 1249,
    "depmap_rna_genes": 19144,
    "depmap_copy_number_cell_lines": 1682,
    "depmap_copy_number_genes": 27639,
    "depmap_mutation_cell_lines": 1666,
    "depmap_mutation_genes": 18798,
    "prism_repurposing_compounds": 1448,
    "prism_repurposing_models_max": 489,
    "ccle_rppa_cell_lines": 899,
    "ccle_rppa_proteins": 214,
    "literature_claims": 7,
}

#: Declared M-2 synthetic fixture shape.
EXPECTED_CELL_LINES = 24
EXPECTED_TISSUES = 6
EXPECTED_LINEAGES = 7
EXPECTED_DRUGS = 6
EXPECTED_RESPONSE_ROWS = 144
EXPECTED_RESPONSE_OBSERVED = 134
EXPECTED_RESPONSE_MISSING = 10
EXPECTED_VIEW_FEATURES = {
    "rna": 10,
    "mutation": 9,
    "cn": 20,
    "combined": 39,
    "tissue_baseline": 6,
}
EXPECTED_HOLDOUT_CELL_LINES = 6
EXPECTED_TRAINING_CELL_LINES = 18

#: Rounded synthetic M-3 result documented in docs/design/stage-m-implementation.md.
EXPECTED_ROUNDED_METRICS = {
    "rmse": 0.508,
    "mae": 0.358,
    "spearman": 0.542,
    "calibration_slope": 0.962,
}

#: Declared M-4 adjudication of the committed synthetic fixture.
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

#: Reduced deterministic budget of the M-4 replay check.
REPLAY_CONFIG = stage_m_validation.ValidationConfig(
    n_bootstrap=300, negative_control_repetitions=8,
)
REPLAY_PREDICTOR = stage_m_validation.RidgeViewPredictor()

NETWORK_CLIENTS = frozenset(
    {
        "socket",
        "urllib.request",
        "http.client",
        "requests",
        "ftplib",
        "smtplib",
        "aiohttp",
        "httpx",
        "ssl",
    }
)
#: Lazy ``urllib.request`` imports are only admitted inside these opt-in functions.
LAZY_NETWORK_FUNCTIONS = frozenset(
    {
        "_probe_request",
        "_default_probe_opener",
        "_default_fetch",
        "probe_metadata",
        "download_sources",
    }
)
PAYLOAD_PATH_MARKERS = ("/Users/", "\\\\Users", "tests/fixtures", "file://", "http://", "https://")
MIN_NOTEBOOK_PNGS = 3


# ---------------------------------------------------------------------------
# Verifier plumbing


class VerifierFailure(Exception):
    """A check failed; ``exit_code`` distinguishes the failure class."""

    exit_code = EXIT_SCHEMA

    def __init__(self, message: str, *, exit_code: int | None = None) -> None:
        super().__init__(message)
        if exit_code is not None:
            self.exit_code = exit_code


def _require(condition: bool, exit_code: int, message: str) -> None:
    if not condition:
        raise VerifierFailure(message, exit_code=exit_code)


def _record(checks: list[dict[str, Any]], check_id: str, passed: bool,
            observed: Any) -> None:
    checks.append(
        {
            "check_id": check_id,
            "status": "PASS" if passed else "FAIL",
            "observed": observed,
        }
    )


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _fixture_snapshot() -> dict[str, str]:
    snapshot: dict[str, str] = {}
    for relative in (SOURCE_FIXTURE_DIR, DATA_FIXTURE_DIR):
        root = ROOT / relative
        for path in sorted(root.rglob("*")):
            if path.is_file():
                snapshot[str(path.relative_to(ROOT))] = _sha256_bytes(path.read_bytes())
    return snapshot


def _load_json(relative: str) -> Any:
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def _load_source_tool():
    spec = importlib.util.spec_from_file_location(
        "stage_m_sources_tool", ROOT / SOURCE_TOOL_PATH,
    )
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise VerifierFailure("cannot import the Stage M-1 source tool")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class NetworkGuard:
    """Runtime guard: any socket construction/connection is recorded and refused."""

    def __init__(self) -> None:
        self.attempts: list[str] = []
        self._real_socket: Any = None
        self._real_create: Any = None

    def __enter__(self) -> "NetworkGuard":
        self._real_socket = socket.socket
        self._real_create = socket.create_connection
        real_socket = self._real_socket
        attempts = self.attempts

        class GuardedSocket(real_socket):  # type: ignore[misc, valid-type]
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                attempts.append("socket")
                raise RuntimeError("Stage M admits no network access")

        def guarded_create(*args: Any, **kwargs: Any) -> Any:
            attempts.append("create_connection")
            raise RuntimeError("Stage M admits no network access")

        socket.socket = GuardedSocket  # type: ignore[assignment]
        socket.create_connection = guarded_create  # type: ignore[assignment]
        return self

    def __exit__(self, *exc_info: Any) -> bool:
        socket.socket = self._real_socket
        socket.create_connection = self._real_create
        return False


# ---------------------------------------------------------------------------
# M-1: source lock and pre-registered claim table


def verify_source_lock(checks: list[dict[str, Any]]) -> dict[str, Any]:
    completed = subprocess.run(
        [sys.executable, str(ROOT / SOURCE_TOOL_PATH),
         "--check", "--offline", "--fixture"],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    _require(
        completed.returncode == 0,
        EXIT_SOURCES,
        f"tools/data/stage_m_sources.py --check --offline --fixture exited "
        f"{completed.returncode}: {completed.stderr.strip()[-400:]}",
    )
    cli = json.loads(completed.stdout)
    _require(cli["ok"] is True and cli["exit_code"] == 0, EXIT_SOURCES,
             "the M-1 offline fixture check did not report ok")
    _require(cli["network_used"] is False, EXIT_SOURCES,
             "the M-1 fixture check reported network use")
    _require(cli["writes_data"] is False, EXIT_SOURCES,
             "the M-1 fixture check reported a data write")
    report = cli["report"]

    # The committed fixture must be the deterministic generator output.
    tool = _load_source_tool()
    generated = tool.synthetic_fixture_files()
    directory = ROOT / SOURCE_FIXTURE_DIR
    _require(sorted(generated) == sorted(path.name for path in directory.iterdir()),
             EXIT_SOURCES, "the committed M-1 fixture members drifted from the generator")
    for name, expected in sorted(generated.items()):
        actual = (directory / name).read_bytes()
        _require(actual == expected, EXIT_SOURCES,
                 f"the committed M-1 fixture member {name} is not the generator output")
    in_process = tool.check_fixture()
    _require(in_process["ok"] is True, EXIT_SOURCES,
             "the in-process M-1 fixture check did not report ok")

    _require(report["lock_kind"] == "synthetic_fixture", EXIT_SOURCES,
             "the M-1 lock is not the synthetic fixture lock")
    _require(report["lock_sha256"] == EXPECTED_LOCK_SHA256, EXIT_SOURCES,
             "the M-1 lock SHA-256 changed")
    _require(report["claim_table_sha256"] == EXPECTED_CLAIM_TABLE_SHA256, EXIT_SOURCES,
             "the M-1 claim-table SHA-256 changed")
    _require(report["claim_table_digest_bound"] is True, EXIT_SOURCES,
             "the M-1 lock does not bind the claim table digest")
    fixture = report["fixture"]
    _require(fixture["managed_files_verified"] == EXPECTED_MANAGED_FILES, EXIT_SOURCES,
             "the number of verified M-1 fixture members changed")
    _require(fixture["synthetic_byte_files"] == EXPECTED_SYNTHETIC_BYTE_FILES, EXIT_SOURCES,
             "the number of synthetic byte files changed")
    _require(fixture["manifest_sha256"] == EXPECTED_FIXTURE_MANIFEST_SHA256, EXIT_SOURCES,
             "the M-1 fixture manifest digest changed")
    _require(fixture["no_real_data"] is True, EXIT_SOURCES,
             "the M-1 fixture is not declared free of real data")

    lock = _load_json(f"{SOURCE_FIXTURE_DIR}/source_lock.json")
    claims_table = _load_json(f"{SOURCE_FIXTURE_DIR}/literature_claims.json")
    _require(lock["schema"] == "cytoweave.stage_m.source_lock/v1", EXIT_SOURCES,
             "the lock schema tag changed")
    _require(claims_table["schema"] == "cytoweave.stage_m.literature_claim_table/v1",
             EXIT_SOURCES, "the claim-table schema tag changed")

    policy = report["policy"]
    for flag in (
        "full_data_local_only",
        "literature_claims_preregistered",
        "network_default",
        "network_requires_explicit_flag",
        "no_cross_resource_stitching",
        "no_fabricated_bytes",
        "no_fabricated_licenses",
        "rppa_license_not_inherited",
        "sha_unverified_until_download",
        "unknown_license_forces_local_only",
        "unverified_fields_explicit",
    ):
        if flag in {"network_default", "network_requires_explicit_flag"}:
            continue
        _require(policy[flag] is True, EXIT_SOURCES,
                 f"the M-1 lock policy {flag} is not frozen true")
    _require(policy["network_default"] is False, EXIT_SOURCES,
             "the M-1 lock does not default to no network")
    _require(policy["network_requires_explicit_flag"] is True, EXIT_SOURCES,
             "the M-1 lock does not require an explicit network opt-in")

    sources = {source["source_id"]: source for source in lock["sources"]}
    for source_id in EXPECTED_REAL_SOURCES:
        source = sources[source_id]
        _require(source["local_only"] is True, EXIT_SOURCES,
                 f"{source_id} is no longer local-only")
        _require(source["download_urls"] == [], EXIT_SOURCES,
                 f"{source_id} unexpectedly declares a resolved download URL")
        _require(source["license"]["status"] == "verified", EXIT_SOURCES,
                 f"{source_id} does not carry a verified licence")
        _require(source["license"]["id"] == "CC-BY-4.0", EXIT_SOURCES,
                 f"{source_id} is not CC BY 4.0")
    for name, expected in EXPECTED_DESIGN_COUNTS.items():
        _require(lock["counts"][name] == expected, EXIT_SOURCES,
                 f"the declared design count {name} changed")

    excluded = tuple(report["excluded_sources"])
    _require(excluded == EXPECTED_EXCLUDED_SOURCES, EXIT_SOURCES,
             "the excluded RPPA source set changed")
    rppa = sources[excluded[0]]
    _require(rppa["excluded"] is True, EXIT_SOURCES, "the RPPA source is not excluded")
    _require(rppa["license"]["status"] == "unverified", EXIT_SOURCES,
             "the RPPA licence is no longer unverified")
    _require(rppa["license"]["id"] is None, EXIT_SOURCES,
             "the unverified RPPA licence carries a licence id")
    for field in ("bytes", "license", "sha256"):
        _require(field in rppa["unverified"], EXIT_SOURCES,
                 f"the RPPA source does not record {field} as unverified")
    _require(policy["rppa_license_not_inherited"] is True, EXIT_SOURCES,
             "the RPPA licence inheritance prohibition is not frozen")
    _require(report["license_status_counts"]["unverified"] == 1, EXIT_SOURCES,
             "the unverified licence count changed")
    _require(report["pinned_sha256_sources"] == 4, EXIT_SOURCES,
             "the number of SHA-pinned sources changed")
    _require(report["unverified_field_count"] >= 9, EXIT_SOURCES,
             "the explicitly unverified field list shrank")

    _record(
        checks,
        "SOURCE_LOCK",
        True,
        {
            "lock_id": report["lock_id"],
            "lock_sha256": report["lock_sha256"],
            "manifest_sha256": fixture["manifest_sha256"],
            "managed_files": fixture["managed_files_verified"],
            "synthetic_byte_files": fixture["synthetic_byte_files"],
            "real_sources_local_only": list(EXPECTED_REAL_SOURCES),
            "unresolved_download_urls": 0,
            "excluded_sources": list(excluded),
            "rppa_license_status": rppa["license"]["status"],
            "unverified_field_count": report["unverified_field_count"],
            "cli_exit_code": completed.returncode,
            "network_used": False,
            "writes_data": False,
        },
    )
    return report


def verify_claim_table(checks: list[dict[str, Any]]) -> dict[str, Any]:
    table = _load_json(f"{SOURCE_FIXTURE_DIR}/literature_claims.json")
    _require(len(table["claims"]) == 7, EXIT_SOURCES,
             "the frozen claim table no longer carries seven claims")
    _require(table["counts"]["claims"] == 7, EXIT_SOURCES,
             "the frozen claim count does not match the claim list")
    _require(table["policy"]["preregistered_before_fit"] is True, EXIT_SOURCES,
             "the claim table is not pre-registered before fitting")
    _require(table["policy"]["post_hoc_additions_forbidden"] is True, EXIT_SOURCES,
             "post-hoc claim additions are not forbidden")
    _require(table["policy"]["literature_claims_are_not_training_labels"] is True,
             EXIT_SOURCES, "literature claims may leak into training labels")
    _require(table["policy"]["no_drug_substitution"] is True, EXIT_SOURCES,
             "drug substitution is not forbidden")
    _require(table["policy"]["unadjudicated_when_drug_absent"] is True, EXIT_SOURCES,
             "absent drugs are not forced to UNADJUDICATED")
    _require(table["policy"]["tissue_confounder_mandatory"] is True, EXIT_SOURCES,
             "the tissue confounder is not mandatory")
    _require(table["vocabularies"]["drug_absent_policy"] == ["UNADJUDICATED"],
             EXIT_SOURCES, "the absent-drug policy vocabulary changed")
    _require(table["counts"]["direction_sensitive"] == 5, EXIT_SOURCES,
             "the sensitive-direction claim count changed")
    _require(table["counts"]["direction_resistant"] == 1, EXIT_SOURCES,
             "the resistant-direction claim count changed")
    _require(table["counts"]["direction_confounded"] == 1, EXIT_SOURCES,
             "the confounded-direction claim count changed")

    by_id = {claim["claim_id"]: claim for claim in table["claims"]}
    _require(len(by_id) == 7, EXIT_SOURCES, "the claim ids are not unique")
    roles = sorted(claim["role"] for claim in table["claims"])
    _require(roles.count("confounder") == 1, EXIT_SOURCES,
             "the claim table no longer has exactly one confounder claim")
    for claim in table["claims"]:
        _require(
            claim["drug_absent_policy"] == "UNADJUDICATED"
            or (claim["role"] == "confounder" and claim["drug_absent_policy"] is None),
            EXIT_SOURCES,
            f"{claim['claim_id']} does not declare the UNADJUDICATED drug policy",
        )
        _require(claim["status"] in {"verified", "unverified"}, EXIT_SOURCES,
                 f"{claim['claim_id']} has an unknown review status")
        scope = claim["lineage_scope"]
        _require(
            isinstance(scope, list)
            and bool(scope)
            or claim["cancer_context"] == "pan_cancer",
            EXIT_SOURCES,
            f"{claim['claim_id']} declares neither a lineage scope nor a pan-cancer context",
        )
    unreviewed = [claim for claim in table["claims"] if claim["status"] == "unverified"]
    _require(len(unreviewed) == 6, EXIT_SOURCES,
             "the unreviewed claim count changed")
    mismatches = [
        claim for claim in table["claims"]
        if any(check["check"] == "mismatch" for check in claim.get("citation_checks", []))
    ]
    _require(len(mismatches) == 2, EXIT_SOURCES,
             "the flagged PMID mismatch count changed")
    for claim in mismatches:
        for check in claim["citation_checks"]:
            if check["check"] == "mismatch":
                _require(check["verified_pmid"] is not None, EXIT_SOURCES,
                         f"{claim['claim_id']} flags a mismatch without a verified replacement")

    loaded = stage_m_validation.load_claim_table(
        ROOT / SOURCE_FIXTURE_DIR / "literature_claims.json",
    )
    digest = stage_m_validation.claim_table_digest(loaded)
    file_sha = _sha256_bytes(
        (ROOT / SOURCE_FIXTURE_DIR / "literature_claims.json").read_bytes()
    )
    _require(file_sha == EXPECTED_CLAIM_TABLE_SHA256, EXIT_SOURCES,
             "the claim-table file SHA-256 changed")
    _record(
        checks,
        "CLAIM_TABLE",
        True,
        {
            "table_id": table["table_id"],
            "frozen_at": table["frozen_at"],
            "claim_count": len(table["claims"]),
            "claim_table_sha256": file_sha,
            "claim_table_digest": digest,
            "unreviewed_claims": len(unreviewed),
            "citation_mismatches": [claim["claim_id"] for claim in mismatches],
            "absent_drug_policy": "UNADJUDICATED",
        },
    )
    return table


# ---------------------------------------------------------------------------
# M-2: alignment, views and grouped splits


def verify_dataset_alignment(checks: list[dict[str, Any]]) -> tuple[Any, Any, dict[str, Any]]:
    dataset = stage_m_data.load_dataset()
    coverage = stage_m_data.coverage_report(dataset)
    _require(dataset.source_kind == "synthetic", EXIT_DATA,
             "the M-2 dataset is not the synthetic fixture")
    _require(dataset.network_access is False, EXIT_DATA,
             "the M-2 dataset records network access")
    _require(dataset.rppa_included is False, EXIT_DATA,
             "the M-2 dataset includes the excluded RPPA view")
    _require(dataset.license_id == "CC0-1.0", EXIT_DATA,
             "the synthetic fixture is not CC0")
    _require(len(dataset.cell_lines) == EXPECTED_CELL_LINES, EXIT_DATA,
             "the synthetic cell-line count changed")
    _require(len(coverage.tissues) == EXPECTED_TISSUES, EXIT_DATA,
             "the synthetic tissue count changed")
    _require(len(coverage.lineages) == EXPECTED_LINEAGES, EXIT_DATA,
             "the synthetic lineage count changed")
    _require(coverage.drug_count == EXPECTED_DRUGS, EXIT_DATA,
             "the synthetic drug count changed")
    _require(coverage.response_rows == EXPECTED_RESPONSE_ROWS, EXIT_DATA,
             "the synthetic response-row count changed")
    _require(coverage.response_observed == EXPECTED_RESPONSE_OBSERVED, EXIT_DATA,
             "the observed response count changed")
    _require(coverage.response_missing == EXPECTED_RESPONSE_MISSING, EXIT_DATA,
             "the missing response count changed")
    _require(coverage.claims_total == 7 and coverage.claims_mapped == 6
             and coverage.claims_unmapped == 1, EXIT_DATA,
             "the dataset claim coverage changed")
    _require(dataset.response_unit == "log2_relative_viability_lfc", EXIT_DATA,
             "the response unit is not the declared relative viability")
    _require(dataset.response_direction == "lower_is_more_sensitive", EXIT_DATA,
             "the response direction changed")

    ids = dataset.cell_line_ids
    _require(dataset.rna.model_ids == ids, EXIT_DATA,
             "the RNA columns are not aligned to the cell lines")
    for record in dataset.mutations:
        _require(record.cell_line in set(ids), EXIT_DATA,
                 f"a mutation record references unknown cell line {record.cell_line}")
    for record in dataset.cn:
        _require(record.cell_line in set(ids), EXIT_DATA,
                 f"a copy-number record references unknown cell line {record.cell_line}")
    response_keys = {(record.cell_line, record.drug) for record in dataset.drug_response}
    _require(len(response_keys) == EXPECTED_RESPONSE_ROWS, EXIT_DATA,
             "the response table has duplicated (cell line, drug) rows")
    missing = [record for record in dataset.drug_response if record.response_value is None]
    _require(len(missing) == EXPECTED_RESPONSE_MISSING, EXIT_DATA,
             "the number of missing response values changed")
    _require(all(record.response_value is None for record in missing), EXIT_DATA,
             "a missing response was zero-filled or imputed")
    _record(
        checks,
        "DATASET_ALIGNMENT",
        True,
        {
            "dataset_digest": dataset.content_digest,
            "cell_lines": len(dataset.cell_lines),
            "tissues": len(coverage.tissues),
            "lineages": len(coverage.lineages),
            "drugs": coverage.drug_count,
            "response_rows": coverage.response_rows,
            "response_observed": coverage.response_observed,
            "response_missing": coverage.response_missing,
            "missing_kept_missing": True,
            "claims_mapped": coverage.claims_mapped,
            "claims_unmapped": coverage.claims_unmapped,
            "rppa_included": False,
        },
    )
    return dataset, coverage, {"missing": len(missing)}


def verify_feature_views(
    checks: list[dict[str, Any]], dataset: Any, plan: Any,
) -> Any:
    fold = plan.folds[0]
    fold_safe = stage_m_data.build_views(dataset, fold.training_cell_lines)
    diagnostic = stage_m_data.build_views(dataset)
    _require(tuple(fold_safe.view_names) == stage_m_data.VIEW_NAMES, EXIT_DATA,
             "the fold-safe view set drifted from design §4")
    _require(fold_safe.fold_safe is True, EXIT_DATA,
             "the fold-safe views are not marked fold safe")
    _require(tuple(fold_safe.training_cell_lines) == tuple(fold.training_cell_lines),
             EXIT_DATA, "the fold-safe views do not bind the training cell lines")
    _require(diagnostic.fold_safe is False, EXIT_DATA,
             "the all-cell-line diagnostic views are marked fold safe")
    for name, expected in EXPECTED_VIEW_FEATURES.items():
        view = fold_safe.views[name]
        _require(len(view.features) == expected, EXIT_DATA,
                 f"the {name} view feature count changed")
        _require(view.values.shape == (EXPECTED_CELL_LINES, expected), EXIT_DATA,
                 f"the {name} view matrix shape changed")
        _require(view.cell_lines == dataset.cell_line_ids, EXIT_DATA,
                 f"the {name} view is not aligned to the cell lines")
    combined = set(fold_safe.views["combined"].features)
    parts = {
        f"{name}:{feature}"
        for name in ("rna", "mutation", "cn")
        for feature in fold_safe.views[name].features
    }
    _require(combined == parts, EXIT_DATA,
             "the combined view is not the prefixed union of rna/mutation/cn features")
    for name in ("mutation", "tissue_baseline"):
        values = fold_safe.views[name].values
        _require({float(value) for value in values.ravel()} <= {0.0, 1.0}, EXIT_DATA,
                 f"the {name} view is not the declared binary design matrix")
    rna_all = diagnostic.views["rna"].features
    rna_fold = fold_safe.views["rna"].features
    _require(rna_fold != rna_all or fold.training_cell_lines == dataset.cell_line_ids,
             EXIT_DATA, "the RNA selection is not restricted to the training fold")
    _record(
        checks,
        "FEATURE_VIEWS",
        True,
        {
            "views": list(fold_safe.view_names),
            "feature_counts": {name: len(fold_safe.views[name].features)
                               for name in fold_safe.view_names},
            "fold_safe": True,
            "rna_selected_in_fold": list(rna_fold),
            "combined_is_union": True,
            "views_digest": fold_safe.digest,
        },
    )
    return fold_safe


def verify_grouped_splits(
    checks: list[dict[str, Any]], dataset: Any, plan: Any,
) -> Any:
    fold = plan.folds[0]
    training = tuple(fold.training_cell_lines)
    holdout = tuple(fold.holdout_cell_lines)
    _require(plan.scheme == "holdout", EXIT_DATA, "the declared split scheme changed")
    _require(len(training) == EXPECTED_TRAINING_CELL_LINES, EXIT_DATA,
             "the training cell-line count changed")
    _require(len(holdout) == EXPECTED_HOLDOUT_CELL_LINES, EXIT_DATA,
             "the holdout cell-line count changed")
    _require(not (set(training) & set(holdout)), EXIT_DATA,
             "the grouped split puts a cell line on both sides")
    _require(len(fold.holdout_tissue_counts) == EXPECTED_TISSUES, EXIT_DATA,
             "the stratified holdout does not cover every tissue")
    _require(all(count == 1 for _, count in fold.holdout_tissue_counts), EXIT_DATA,
             "the tissue-stratified holdout is not one cell line per tissue")
    leakage = stage_m_data.check_split_leakage(dataset, plan)
    _require(leakage == (), EXIT_DATA, f"the grouped split leaks: {leakage}")
    for record in dataset.drug_response:
        side_test = record.cell_line in set(holdout)
        side_train = record.cell_line in set(training)
        _require(side_test != side_train, EXIT_DATA,
                 f"the response row of {record.cell_line} is not on exactly one side")
    kfold = stage_m_data.group_splits(dataset, scheme="kfold", n_folds=5, seed=0)
    _require(len(kfold.folds) == 5, EXIT_DATA, "the grouped K-fold plan changed")
    seen: dict[str, int] = {}
    for index, grouped_fold in enumerate(kfold.folds):
        _require(len(grouped_fold.holdout_cell_lines) >= 2, EXIT_DATA,
                 f"the K-fold {index} holds out fewer than two cell lines")
        for model_id in grouped_fold.holdout_cell_lines:
            seen[model_id] = seen.get(model_id, 0) + 1
    _require(sorted(seen) == list(dataset.cell_line_ids), EXIT_DATA,
             "the grouped K-fold does not cover every cell line")
    _require(all(count == 1 for count in seen.values()), EXIT_DATA,
             "a cell line appears in more than one K-fold test side")
    _record(
        checks,
        "GROUPED_SPLITS",
        True,
        {
            "scheme": plan.scheme,
            "split_digest": plan.digest,
            "training_cell_lines": len(training),
            "holdout_cell_lines": len(holdout),
            "holdout_tissue_counts": list(fold.holdout_tissue_counts),
            "leakage_rows": list(leakage),
            "kfold_folds": len(kfold.folds),
            "kfold_cell_line_coverage": 1,
        },
    )
    return plan


# ---------------------------------------------------------------------------
# M-3: model, baselines, ablation and prediction readiness


def verify_model_metrics(
    checks: list[dict[str, Any]], dataset: Any, plan: Any,
) -> tuple[Any, Any]:
    report = stage_m_model.run_stage_m_model(
        dataset=dataset, seed=stage_m_model.DEFAULT_SEED,
    )
    evaluation = report.evaluation
    _require(evaluation.status == stage_m_model.STATUS_TESTABLE, EXIT_MODEL,
             f"the held-out evaluation is {evaluation.status}: {evaluation.refusal_reasons}")
    _require(report.network_access is False, EXIT_MODEL,
             "the M-3 run reports network access")
    metrics = evaluation.metrics
    rounded = {
        "rmse": round(metrics.rmse, 3),
        "mae": round(metrics.mae, 3),
        "spearman": round(metrics.spearman, 3),
        "calibration_slope": round(evaluation.calibration.slope, 3),
    }
    for name, expected in EXPECTED_ROUNDED_METRICS.items():
        _require(rounded[name] == expected, EXIT_MODEL,
                 f"the declared held-out {name} changed: {rounded[name]} != {expected}")
    _require(metrics.pearson is not None and metrics.pearson > 0.0, EXIT_MODEL,
             "the held-out Pearson correlation is not positive")
    _require(metrics.n == evaluation.n_scored_rows, EXIT_MODEL,
             "the metric row count differs from the scored holdout rows")
    _require(metrics.n_cell_lines == len(evaluation.holdout_cell_lines), EXIT_MODEL,
             "the metric cell-line count differs from the holdout cell lines")
    for name in ("rmse", "mae", "pearson", "spearman", "calibration_slope"):
        interval = metrics.intervals.get(name)
        _require(interval is not None and interval.low is not None
                 and interval.high is not None, EXIT_MODEL,
                 f"the grouped bootstrap interval for {name} is missing")
        _require(interval.low <= interval.high, EXIT_MODEL,
                 f"the grouped bootstrap interval for {name} is reversed")
    _require(evaluation.binary is not None, EXIT_MODEL, "the binary head is missing")
    _require(0.0 <= evaluation.binary.auroc <= 1.0, EXIT_MODEL,
             "the binary AUROC is out of range")
    _require(evaluation.binary.prevalence_auprc is not None, EXIT_MODEL,
             "the AUPRC prevalence baseline is missing")
    calibration = evaluation.calibration
    _require(0.0 <= calibration.interval_coverage <= 1.0, EXIT_MODEL,
             "the prediction-interval coverage is out of range")
    _require(0.0 < calibration.interval_level < 1.0, EXIT_MODEL,
             "the prediction-interval level is out of range")
    _require(evaluation.n_scored_rows + evaluation.n_unpredicted_rows
             == evaluation.n_observed_holdout_rows, EXIT_MODEL,
             "the scored/unpredicted holdout accounting is inconsistent")
    _require(evaluation.n_observed_holdout_rows + evaluation.n_missing_holdout_rows
             == evaluation.n_holdout_response_rows, EXIT_MODEL,
             "the observed/missing holdout accounting is inconsistent")
    _require(len(evaluation.per_drug) == EXPECTED_DRUGS, EXIT_MODEL,
             "the per-drug evaluation does not cover every drug")
    for drug in evaluation.per_drug:
        _require(drug.status == stage_m_model.STATUS_TESTABLE, EXIT_MODEL,
                 f"the per-drug evaluation of {drug.drug} is {drug.status}")

    model = stage_m_model.train_model(
        dataset, plan, fold_index=0, view=stage_m_model.DEFAULT_VIEW,
        seed=stage_m_model.DEFAULT_SEED,
    )
    _require(model.digest == report.model_digest, EXIT_MODEL,
             "the independently trained model digest differs from the run report")
    _require(model.fold_safe is True, EXIT_MODEL, "the trained model is not fold safe")
    _require(stage_m_model.check_model_leakage(model, dataset, plan) == (), EXIT_MODEL,
             "the trained model fails its own leakage check")
    _record(
        checks,
        "MODEL_METRICS",
        True,
        {
            "status": evaluation.status,
            "model_digest": report.model_digest,
            "n_scored_rows": evaluation.n_scored_rows,
            "n_holdout_cell_lines": len(evaluation.holdout_cell_lines),
            "rmse": metrics.rmse,
            "mae": metrics.mae,
            "spearman": metrics.spearman,
            "pearson": metrics.pearson,
            "calibration_slope": evaluation.calibration.slope,
            "interval_coverage": calibration.interval_coverage,
            "auroc": evaluation.binary.auroc,
            "auprc": evaluation.binary.auprc,
            "auprc_baseline": evaluation.binary.prevalence_auprc,
            "report_digest": report.digest,
        },
    )
    return report, model


def verify_baselines(checks: list[dict[str, Any]], report: Any) -> None:
    evaluation = report.evaluation
    names = [baseline.name for baseline in evaluation.baselines]
    _require(tuple(names) == tuple(stage_m_model.ALL_BASELINE_NAMES), EXIT_MODEL,
             f"the declared baseline set changed: {names}")
    by_name = {baseline.name: baseline for baseline in evaluation.baselines}
    global_mean = by_name["global_mean"]
    _require(global_mean.metrics is not None, EXIT_MODEL,
             "the global-mean baseline has no metrics")
    _require(evaluation.metrics.rmse < global_mean.metrics.rmse, EXIT_MODEL,
             "the model does not beat the global-mean baseline on RMSE")
    random_baseline = by_name["random"]
    _require(random_baseline.metrics is not None, EXIT_MODEL,
             "the random baseline has no metrics")
    _require(evaluation.metrics.rmse < random_baseline.metrics.rmse, EXIT_MODEL,
             "the model does not beat the random baseline on RMSE")
    for baseline in evaluation.baselines:
        delta = baseline.model_minus_baseline.get("rmse")
        _require(delta is not None, EXIT_MODEL,
                 f"the {baseline.name} baseline carries no RMSE delta")
        expected = evaluation.metrics.rmse - baseline.metrics.rmse
        _require(abs(delta - expected) <= 1e-12, EXIT_MODEL,
                 f"the {baseline.name} baseline RMSE delta is inconsistent")
        _require("rmse" in baseline.delta_intervals, EXIT_MODEL,
                 f"the {baseline.name} baseline carries no bootstrap delta interval")
    tissue_only = by_name["tissue_only"]
    _require(tissue_only.metrics.n == evaluation.metrics.n, EXIT_MODEL,
             "the tissue-only baseline is not compared on the same held-out rows")
    _record(
        checks,
        "BASELINES",
        True,
        {
            "baselines": list(names),
            "model_rmse": evaluation.metrics.rmse,
            "baseline_rmse": {name: baseline.metrics.rmse
                              for name, baseline in by_name.items()},
            "model_minus_global_mean": global_mean.model_minus_baseline["rmse"],
            "model_beats_global_mean": True,
            "model_beats_random": True,
        },
    )


def verify_ablation(checks: list[dict[str, Any]], report: Any) -> None:
    evaluation = report.evaluation
    ablation = report.ablation
    _require(ablation.status == stage_m_model.STATUS_TESTABLE, EXIT_MODEL,
             f"the partial-data ablation is {ablation.status}")
    _require(tuple(ablation.view_names) == tuple(stage_m_data.VIEW_NAMES), EXIT_MODEL,
             "the ablation does not declare the design §4 views")
    views = [entry.view for entry in ablation.entries]
    _require(tuple(views) == tuple(stage_m_data.VIEW_NAMES), EXIT_MODEL,
             f"the ablation views changed: {views}")
    combined = next(entry for entry in ablation.entries if entry.view == "combined")
    _require(combined.rmse == evaluation.metrics.rmse, EXIT_MODEL,
             "the combined ablation entry does not reproduce the model RMSE")
    for entry in ablation.entries:
        _require(entry.status == stage_m_model.STATUS_TESTABLE, EXIT_MODEL,
                 f"the {entry.view} ablation entry is {entry.status}")
        _require(entry.n_features > 0, EXIT_MODEL,
                 f"the {entry.view} ablation has no features")
        _require(entry.predict_ready is True, EXIT_MODEL,
                 f"the {entry.view} ablation is not predict ready")
        expected_gain = entry.baseline_rmse - entry.rmse
        _require(abs(entry.gain_rmse_vs_baseline - expected_gain) <= 1e-12, EXIT_MODEL,
                 f"the {entry.view} ablation gain is inconsistent")
        if entry.view != "combined":
            _require(entry.delta_rmse_vs_combined is not None, EXIT_MODEL,
                     f"the {entry.view} ablation has no loss against combined")
            _require(abs(entry.delta_rmse_vs_combined
                         - (entry.rmse - combined.rmse)) <= 1e-12, EXIT_MODEL,
                     f"the {entry.view} ablation loss against combined is inconsistent")
    mutation = next(entry for entry in ablation.entries if entry.view == "mutation")
    _require(mutation.gain_rmse_vs_baseline > 0.0, EXIT_MODEL,
             "the partial mutation view does not beat the global-mean baseline")
    _record(
        checks,
        "ABLATION",
        True,
        {
            "status": ablation.status,
            "views": list(views),
            "rmse": {entry.view: entry.rmse for entry in ablation.entries},
            "gain_vs_global_mean": {
                entry.view: entry.gain_rmse_vs_baseline for entry in ablation.entries
            },
            "combined_reproduces_model": True,
            "predict_ready": all(entry.predict_ready for entry in ablation.entries),
        },
    )


def verify_predict_readiness(
    checks: list[dict[str, Any]], report: Any, model: Any, dataset: Any,
) -> None:
    predictions = stage_m_model.predict_holdout(model, dataset)
    _require(predictions.predict_ready is True, EXIT_MODEL,
             "held-out prediction is not predict ready")
    _require(predictions.scope == "declared_holdout", EXIT_MODEL,
             "held-out prediction scope changed")
    _require(tuple(predictions.cell_lines) == tuple(model.holdout_cell_lines), EXIT_MODEL,
             "held-out prediction does not cover the declared holdout cell lines")
    _require(len(predictions.rows) == len(model.holdout_cell_lines) * EXPECTED_DRUGS,
             EXIT_MODEL, "the held-out prediction row count changed")
    for record in predictions.rows:
        _require(record.interval_lower <= record.predicted_response
                 <= record.interval_upper, EXIT_MODEL,
                 "a prediction interval does not contain its point prediction")
        _require(record.cell_line in set(model.holdout_cell_lines), EXIT_MODEL,
                 "a prediction escaped the declared holdout")
    training_predictions = stage_m_model.predict(
        model, dataset, model.training_cell_lines[:2],
    )
    _require(training_predictions.predict_ready is False, EXIT_MODEL,
             "training-side predictions are reported as predict ready")
    _require(training_predictions.scope == "training_side", EXIT_MODEL,
             "the training-side prediction scope changed")
    readiness = dict(report.readiness)
    _require(readiness["predict_ready"] is True, EXIT_MODEL,
             "the M-3 report is not predict ready")
    _require(readiness["predict_scope"] == "declared_cell_line_grouped_holdout",
             EXIT_MODEL, "the M-3 predict scope changed")
    for flag in ("mechanism_claim_ready", "causal_claim_ready", "absolute_claim_ready"):
        _require(readiness[flag] is False, EXIT_MODEL,
                 f"the M-3 readiness flag {flag} is open")
    _require(len(readiness["disabled_claims"]) == 6, EXIT_MODEL,
             "the disabled claim list changed")
    for claim in ("causal_effect", "mechanistic_identification", "absolute_ic50",
                  "prospective_validation"):
        _require(claim in readiness["disabled_claims"], EXIT_MODEL,
                 f"the disabled claim {claim} is missing")
    _record(
        checks,
        "PREDICT_READINESS",
        True,
        {
            "predict_ready": True,
            "predict_scope": predictions.scope,
            "n_predictions": len(predictions.rows),
            "training_side_predict_ready": False,
            "mechanism_claim_ready": False,
            "causal_claim_ready": False,
            "absolute_claim_ready": False,
            "disabled_claims": list(readiness["disabled_claims"]),
        },
    )


# ---------------------------------------------------------------------------
# M-4: pre-registered claim statuses, negative controls and partial recovery


def verify_claim_statuses(checks: list[dict[str, Any]]) -> Any:
    report = stage_m_validation.run_synthetic_validation()
    _require(isinstance(report, stage_m_validation.ValidationReport), EXIT_VALIDATION,
             "the M-4 entry point did not return a ValidationReport")
    _require(report.claim_source == stage_m_validation.CLAIM_SOURCE_DATASET,
             EXIT_VALIDATION, "the synthetic run did not use the M-2 frozen claim set")
    _require(report.preregistered_claim_ids == report.evaluated_claim_ids, EXIT_VALIDATION,
             "the run scores a different claim set than it froze")
    statuses = dict(report.claim_statuses())
    _require(statuses == EXPECTED_STATUSES, EXIT_VALIDATION,
             f"the committed synthetic adjudication changed: {statuses}")
    for claim_id, expected in EXPECTED_STATUSES.items():
        result = report.claim(claim_id)
        _require(result.status == expected, EXIT_VALIDATION,
                 f"{claim_id} is {result.status}, expected {expected}")
        if expected == "SUPPORTED" and result.claim.role == "confounder":
            _require(result.confounder is not None
                     and result.confounder.signals_detected > 0, EXIT_VALIDATION,
                     f"{claim_id} has no detected tissue response signal")
            continue
        if expected == "UNADJUDICATED":
            _require(result.effect is None, EXIT_VALIDATION,
                     f"{claim_id} carries a point estimate while UNADJUDICATED")
            continue
        if expected == "NOT_TESTABLE":
            _require(result.effect is None, EXIT_VALIDATION,
                     f"{claim_id} reports a point estimate while NOT_TESTABLE")
            _require("insufficient_altered_samples" in result.reasons, EXIT_VALIDATION,
                     f"{claim_id} does not record the small-sample refusal")
            continue
        effect = result.effect
        _require(effect is not None, EXIT_VALIDATION, f"{claim_id} lost its effect")
        _require(effect.signed_effect > 0.0 and effect.signed_effect_lower > 0.0,
                 EXIT_VALIDATION,
                 f"{claim_id} does not support its declared direction with a positive CI")
        _require(effect.mean_difference_lower <= effect.mean_difference_upper,
                 EXIT_VALIDATION, f"{claim_id} has a reversed mean-difference interval")
        _require(effect.auroc is not None and effect.auroc > 0.5, EXIT_VALIDATION,
                 f"{claim_id} AUROC does not support the declared direction")
        _require(effect.auprc is not None and effect.auprc_baseline is not None,
                 EXIT_VALIDATION, f"{claim_id} misses AUPRC or its baseline")
        samples = result.samples
        _require(samples.altered_observed + samples.altered_missing
                 == samples.altered_cell_lines, EXIT_VALIDATION,
                 f"{claim_id} altered sample accounting is inconsistent")
        _require(samples.reference_observed + samples.reference_missing
                 == samples.reference_cell_lines, EXIT_VALIDATION,
                 f"{claim_id} reference sample accounting is inconsistent")
        _require(samples.drug_observed + samples.drug_missing == samples.drug_rows,
                 EXIT_VALIDATION, f"{claim_id} drug sample accounting is inconsistent")
    _require(report.claim("M-C05").scope_testable is True, EXIT_VALIDATION,
             "the KRAS claim's declared tissue scope is not estimable")
    _require(report.claim("M-C01").scope_testable is False, EXIT_VALIDATION,
             "the BRAF claim's skin-only scope should not be estimable")
    _require(report.negative_controls_passed is True, EXIT_VALIDATION,
             "the main report's negative controls did not pass")
    diagnostics = dict(
        item.split(":", 1) for item in report.diagnostics if ":" in item
    )
    _require(diagnostics.get("claims_supported") == "4", EXIT_VALIDATION,
             "the supported-claim diagnostic changed")
    _require(diagnostics.get("claims_not_testable") == "1", EXIT_VALIDATION,
             "the not-testable diagnostic changed")
    _require(diagnostics.get("claims_unadjudicated") == "2", EXIT_VALIDATION,
             "the unadjudicated diagnostic changed")
    _record(
        checks,
        "CLAIM_STATUSES",
        True,
        {
            "claim_source": report.claim_source,
            "statuses": statuses,
            "supported_effects": {
                claim_id: {
                    "signed_effect": report.claim(claim_id).effect.signed_effect,
                    "signed_interval": [
                        report.claim(claim_id).effect.signed_effect_lower,
                        report.claim(claim_id).effect.signed_effect_upper,
                    ],
                    "auroc": report.claim(claim_id).effect.auroc,
                }
                for claim_id in RECOVERABLE_CLAIM_IDS
            },
            "kras_scope_signed_effect": report.claim("M-C05").scope_effect.signed_effect,
            "report_digest": report.digest,
            "dataset_digest": report.dataset_digest,
        },
    )
    return report


def verify_negative_controls(checks: list[dict[str, Any]], report: Any) -> None:
    controls = {control.control_id: control for control in report.negative_controls}
    _require(set(controls) == set(stage_m_validation.CONTROL_KINDS), EXIT_VALIDATION,
             f"the negative-control set changed: {sorted(controls)}")
    for control_id, control in controls.items():
        _require(control.passed is True, EXIT_VALIDATION,
                 f"the negative control {control_id} did not pass")
        _require(control.false_support <= control.allowed_false_support, EXIT_VALIDATION,
                 f"the negative control {control_id} exceeds its false-support allowance")
        if control.kind != "tissue_only_baseline":
            _require(control.evaluations > 0, EXIT_VALIDATION,
                     f"the negative control {control_id} evaluated no claim")
        else:
            _require(control.false_support == 0, EXIT_VALIDATION,
                     "a tissue-explained claim stayed supported")
    tissue_control = report.control("tissue_only_baseline")
    _require(tissue_control.passed is True, EXIT_VALIDATION,
             "the tissue-only baseline control did not pass")
    _record(
        checks,
        "NEGATIVE_CONTROLS",
        True,
        {
            control_id: {
                "kind": control.kind,
                "passed": control.passed,
                "evaluations": control.evaluations,
                "false_support": control.false_support,
                "allowed_false_support": control.allowed_false_support,
                "false_support_rate": control.false_support_rate,
            }
            for control_id, control in controls.items()
        },
    )


def verify_partial_recovery(checks: list[dict[str, Any]], report: Any) -> None:
    partial = report.partial
    _require(partial.separate_from_raw_association is True, EXIT_VALIDATION,
             "partial-data recovery is not reported separately")
    _require(partial.uses_heldout_predictions is True, EXIT_VALIDATION,
             "partial-data recovery is not based on held-out predictions")
    _require(partial.label == stage_m_validation.PARTIAL_EVIDENCE_LABEL, EXIT_VALIDATION,
             "the partial-recovery evidence label changed")
    _require(partial.training_label_source == stage_m_validation.TRAINING_LABEL_SOURCE,
             EXIT_VALIDATION, "partial-data recovery is not trained on PRISM responses")
    recovered = partial.recovered_claim_ids()
    _require(tuple(recovered) == RECOVERABLE_CLAIM_IDS, EXIT_VALIDATION,
             f"the recovered claim set changed: {recovered}")
    for claim_id in ("M-C01", "M-C05"):
        mutation = [record for record in partial.results_for(claim_id)
                    if record.view == "mutation"]
        _require(bool(mutation)
                 and mutation[0].status == "RECOVERED_FROM_PARTIAL_DATA",
                 EXIT_VALIDATION, f"{claim_id} was not recovered from the mutation view")
    erbb2 = [record for record in partial.results_for("M-C04") if record.view == "cn"]
    _require(bool(erbb2) and erbb2[0].status == "RECOVERED_FROM_PARTIAL_DATA",
             EXIT_VALIDATION, "M-C04 was not recovered from the cn view")
    egfr = partial.results_for("M-C03")
    _require(bool(egfr) and all(record.status == "NOT_TESTABLE" for record in egfr),
             EXIT_VALIDATION, "the two-line EGFR claim recovered from partial data")
    for record in partial.results:
        if record.status == "RECOVERED_FROM_PARTIAL_DATA":
            _require(record.skill_beats_global_baseline is True, EXIT_VALIDATION,
                     f"{record.claim_id}/{record.view} recovered without beating the baseline")
            _require(record.ranking_recovered is True, EXIT_VALIDATION,
                     f"{record.claim_id}/{record.view} recovered without ranking recovery")
    _require(len(partial.results) == 4 * len(stage_m_validation.MODEL_VIEWS),
             EXIT_VALIDATION, "the partial-recovery result matrix changed shape")
    _record(
        checks,
        "PARTIAL_RECOVERY",
        True,
        {
            "label": partial.label,
            "separate_from_raw_association": True,
            "uses_heldout_predictions": True,
            "predictor_id": partial.predictor_id,
            "n_folds": partial.n_folds,
            "model_views": list(partial.model_views),
            "recovered_claim_ids": list(recovered),
            "egfr_status": [record.status for record in egfr],
            "fit_digest": partial.fit_digest,
        },
    )


def verify_tissue_confounding(checks: list[dict[str, Any]], report: Any) -> None:
    confounder = report.confounder_claim
    _require(confounder is not None and confounder.confounder is not None,
             EXIT_VALIDATION, "the report has no tissue/lineage confounder evaluation")
    _require(confounder.status == "SUPPORTED", EXIT_VALIDATION,
             "the pre-registered tissue confounder claim was not supported")
    detected = [signal.drug for signal in confounder.confounder.drug_signals
                if signal.signal_detected]
    _require(bool(detected), EXIT_VALIDATION,
             "no drug shows a declared tissue response signal")
    for result in report.results:
        if result.claim.role == "confounder":
            continue
        if result.status == "SUPPORTED":
            _require(result.confounding is not None and not result.confounding.confounded,
                     EXIT_VALIDATION,
                     f"{result.claim.claim_id} is tissue-explained but supported")
    _require(bool(report.tissue_lineage_summary), EXIT_VALIDATION,
             "the report carries no tissue/lineage summary")
    _require(len(report.tissue_lineage_summary) == EXPECTED_LINEAGES, EXIT_VALIDATION,
             "the tissue/lineage summary row count changed")
    _record(
        checks,
        "TISSUE_CONFOUNDING",
        True,
        {
            "confounder_claim_status": confounder.status,
            "drugs_with_tissue_signal": sorted(detected),
            "tissue_lineage_rows": len(report.tissue_lineage_summary),
            "supported_claims_tissue_explained": 0,
        },
    )


def verify_review_gate(checks: list[dict[str, Any]]) -> None:
    table = stage_m_validation.load_claim_table(
        ROOT / SOURCE_FIXTURE_DIR / "literature_claims.json",
    )
    dataset = stage_m_data.load_dataset()
    literature_claims = stage_m_validation.claims_from_literature_table(table, dataset)
    _require(len(literature_claims) == len(table["claims"]), EXIT_VALIDATION,
             "the claim-table mapping changed the frozen claim count")
    gated = stage_m_validation.run_validation(
        dataset,
        claim_table=table,
        config=REPLAY_CONFIG,
        predictor=REPLAY_PREDICTOR,
    )
    _require(gated.claim_source == stage_m_validation.CLAIM_SOURCE_LITERATURE,
             EXIT_VALIDATION, "the literature claim-table source was not recorded")
    _require(gated.claim_table_digest is not None, EXIT_VALIDATION,
             "the literature claim-table digest was not recorded")
    unreviewed = [
        claim.claim_id for claim in literature_claims
        if claim.role != "confounder" and not claim.reviewed
    ]
    _require(len(unreviewed) == 6, EXIT_VALIDATION,
             "the committed M-1 claim table has no unreviewed claim to gate")
    for claim_id in unreviewed:
        result = gated.claim(claim_id)
        _require(result.status == "UNADJUDICATED", EXIT_VALIDATION,
                 f"the unreviewed claim {claim_id} entered scoring as {result.status}")
        _require(any("unverified" in reason for reason in result.reasons),
                 EXIT_VALIDATION,
                 f"the unreviewed claim {claim_id} does not record the review gate")
    _require(gated.confounder_claim is not None
             and gated.confounder_claim.status == "SUPPORTED", EXIT_VALIDATION,
             "the confounder claim did not stay scorable under the review gate")

    reviewed_table = copy.deepcopy(table)
    for claim in reviewed_table["claims"]:
        if claim["role"] != "confounder":
            claim["status"] = "verified"
    reviewed_claims = stage_m_validation.claims_from_literature_table(reviewed_table, dataset)
    _require([claim.claim_id for claim in reviewed_claims]
             == [claim.claim_id for claim in literature_claims], EXIT_VALIDATION,
             "reviewing the claim table changed the claim set")
    resolutions: dict[str, str | None] = {}
    for claim in reviewed_claims:
        if claim.role == "confounder":
            continue
        resolved = dict(stage_m_validation.resolve_claim_drug(dataset, claim))
        if claim.biomarker_gene == "ALK":
            mapping = dict(stage_m_validation.map_claim_alteration(dataset, claim))
            _require(mapping["status"] == "UNADJUDICATED", EXIT_VALIDATION,
                     "the ALK fusion claim mapped to the hotspot view")
            continue
        _require(resolved["adjudication"] == "ADJUDICABLE", EXIT_VALIDATION,
                 f"the reviewed claim {claim.claim_id} did not resolve a listed drug: "
                 f"{resolved['reason']}")
        _require(resolved["resolved_drug"] in claim.candidate_drugs, EXIT_VALIDATION,
                 f"{claim.claim_id} resolved a drug outside its declared compound list")
        resolutions[claim.claim_id] = resolved["resolved_drug"]
    absent_table = copy.deepcopy(reviewed_table)
    for claim in absent_table["claims"]:
        if claim["claim_id"] == "m_erbb2_amplification_her2_inhibitor":
            claim["prism_drug_names"] = ["selumetinib"]
    absent_claims = stage_m_validation.claims_from_literature_table(absent_table, dataset)
    erbb2 = next(claim for claim in absent_claims if claim.biomarker_gene == "ERBB2")
    absent = dict(stage_m_validation.resolve_claim_drug(dataset, erbb2))
    _require(absent["adjudication"] == "UNADJUDICATED", EXIT_VALIDATION,
             "an absent listed drug was substituted instead of UNADJUDICATED")
    _require(absent["resolved_drug"] is None, EXIT_VALIDATION,
             "the absent-drug resolution returned a substituted drug")
    _record(
        checks,
        "REVIEW_GATE",
        True,
        {
            "gated_unreviewed_claims": sorted(unreviewed),
            "reviewed_resolutions": resolutions,
            "absent_drug_policy": absent["reason"],
            "claim_set_preserved": True,
            "claim_table_digest": gated.claim_table_digest,
        },
    )


# ---------------------------------------------------------------------------
# Replay and boundary checks


def _recompute_validation_digest(report: Any) -> str:
    payload = report.to_dict()
    recorded = payload.pop("report_digest", None)
    _require(recorded == report.digest, EXIT_SCHEMA,
             "the M-4 report digest is not the digest of its own payload")
    _require(stable_digest(payload) == recorded, EXIT_SCHEMA,
             "the M-4 report digest replay diverged")
    return str(recorded)


def _recompute_model_digest(report: Any) -> str:
    _require(stable_digest(report.to_dict()) == report.digest, EXIT_SCHEMA,
             "the M-3 report digest replay diverged")
    return report.digest


def verify_digest_replay(
    checks: list[dict[str, Any]], model_report: Any, dataset: Any,
) -> None:
    validation_a = stage_m_validation.run_synthetic_validation(
        config=REPLAY_CONFIG, predictor=REPLAY_PREDICTOR,
    )
    validation_b = stage_m_validation.run_synthetic_validation(
        config=REPLAY_CONFIG, predictor=REPLAY_PREDICTOR,
    )
    payload_a = json.dumps(validation_a.to_dict(), sort_keys=True)
    payload_b = json.dumps(validation_b.to_dict(), sort_keys=True)
    _require(validation_a.digest == validation_b.digest and payload_a == payload_b,
             EXIT_SCHEMA, "two independent reduced M-4 runs produced different reports")
    validation_digest = _recompute_validation_digest(validation_a)
    _require(validation_a.preregistered_claim_ids == validation_a.evaluated_claim_ids,
             EXIT_SCHEMA, "the replayed M-4 report scores a different claim set")

    model_a = stage_m_model.run_stage_m_model(dataset=dataset,
                                              seed=stage_m_model.DEFAULT_SEED)
    model_b = stage_m_model.run_stage_m_model(dataset=dataset,
                                              seed=stage_m_model.DEFAULT_SEED)
    _require(model_a.digest == model_b.digest
             and json.dumps(model_a.to_dict(), sort_keys=True)
             == json.dumps(model_b.to_dict(), sort_keys=True), EXIT_SCHEMA,
             "two independent M-3 runs produced different reports")
    model_digest = _recompute_model_digest(model_a)
    _require(model_digest == model_report.digest, EXIT_SCHEMA,
             "the M-3 replay digest differs from the primary run")
    _record(
        checks,
        "DIGEST_REPLAY",
        True,
        {
            "model_digest": model_digest,
            "validation_digest": validation_digest,
            "model_runs": 2,
            "validation_runs": 2,
            "byte_identical_payloads": True,
        },
    )


def _module_level_imports(source: str) -> set[str]:
    tree = ast.parse(source)
    modules: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    return modules


def _lazy_network_imports(source: str) -> list[tuple[str, str]]:
    tree = ast.parse(source)
    offenders: list[tuple[str, str]] = []

    class Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.stack: list[str] = []

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self.stack.append(node.name)
            self.generic_visit(node)
            self.stack.pop()

        visit_AsyncFunctionDef = visit_FunctionDef  # type: ignore[assignment]

        def run(self, root: ast.AST) -> None:
            for child in ast.iter_child_nodes(root):
                self.visit(child)

        def visit_Import(self, node: ast.Import) -> None:
            if self.stack:
                for alias in node.names:
                    if alias.name in NETWORK_CLIENTS:
                        offenders.append((".".join(self.stack), alias.name))

        def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
            if self.stack and node.module in NETWORK_CLIENTS:
                offenders.append((".".join(self.stack), node.module))

    Visitor().run(tree)
    return offenders


def _payload_markers(payload: Any) -> list[str]:
    text = json.dumps(payload, sort_keys=True)
    return [marker for marker in PAYLOAD_PATH_MARKERS if marker in text]


def verify_notebook_artifact(checks: list[dict[str, Any]]) -> None:
    path = ROOT / NOTEBOOK_PATH
    _require(path.is_file(), EXIT_SCHEMA, "the Stage M-5 notebook is missing")
    document = json.loads(path.read_text(encoding="utf-8"))
    code_cells = 0
    figures = 0
    errors: list[str] = []
    unexecuted: list[int] = []
    text_sources: list[str] = []
    for index, cell in enumerate(document.get("cells", [])):
        source = "".join(cell.get("source", []))
        if cell.get("cell_type") == "code":
            if source.strip():
                code_cells += 1
                text_sources.append(source)
                if cell.get("execution_count") is None:
                    unexecuted.append(index)
            for output in cell.get("outputs", []):
                if output.get("output_type") == "error":
                    errors.append(f"cell {index}: {output.get('ename')}")
                if output.get("output_type") in {"display_data", "execute_result"} and (
                    "image/png" in output.get("data", {})
                ):
                    figures += 1
        else:
            text_sources.append(source)
    _require(errors == [], EXIT_SCHEMA,
             f"the Stage M-5 notebook has execution errors: {errors}")
    _require(unexecuted == [], EXIT_SCHEMA,
             f"the Stage M-5 notebook has unexecuted code cells: {unexecuted}")
    _require(figures >= MIN_NOTEBOOK_PNGS, EXIT_SCHEMA,
             f"the Stage M-5 notebook has {figures} PNG figures, expected >= "
             f"{MIN_NOTEBOOK_PNGS}")
    notebook_text = "\n".join(text_sources)
    lowered = notebook_text.lower()
    for marker in ("depmap", "prism", "local-only", "recovered_from_partial_data",
                   "causal_claim_ready", "download_urls"):
        _require(marker in lowered, EXIT_SCHEMA,
                 f"the Stage M-5 notebook does not mention {marker!r}")
    _record(
        checks,
        "NOTEBOOK_ARTIFACT",
        True,
        {
            "path": NOTEBOOK_PATH,
            "code_cells": code_cells,
            "png_figures": figures,
            "execution_errors": len(errors),
            "unexecuted_cells": len(unexecuted),
            "covers_local_only_caveat": "local-only" in lowered,
            "covers_partial_recovery": "RECOVERED_FROM_PARTIAL_DATA" in notebook_text,
        },
    )


def verify_boundaries(
    checks: list[dict[str, Any]],
    guard_attempts: list[str],
    model_report: Any,
    validation_report: Any,
    dataset: Any,
    fixture_before: dict[str, str],
) -> None:
    _require(guard_attempts == [], EXIT_BOUNDARY,
             f"the pipeline attempted a network connection: {guard_attempts}")

    for relative in MODULE_PATHS:
        source = (ROOT / relative).read_text(encoding="utf-8")
        top_level = _module_level_imports(source)
        leaked = sorted(top_level & NETWORK_CLIENTS)
        _require(leaked == [], EXIT_BOUNDARY,
                 f"{relative} imports a network client at module scope: {leaked}")
        for function, module_name in _lazy_network_imports(source):
            _require(function in LAZY_NETWORK_FUNCTIONS, EXIT_BOUNDARY,
                     f"{relative} imports {module_name} inside {function}, outside the "
                     "declared opt-in paths")

    for label, payload in (
        ("M-3 report", model_report.to_dict()),
        ("M-4 report", validation_report.to_dict()),
    ):
        markers = _payload_markers(payload)
        _require(markers == [], EXIT_BOUNDARY,
                 f"the {label} payload carries a host path/URL marker: {markers}")

    _require(dataset.source_kind == "synthetic", EXIT_BOUNDARY,
             "the verified dataset is not synthetic")
    _require(dataset.network_access is False, EXIT_BOUNDARY,
             "the dataset records network access")
    _require(dataset.rppa_included is False, EXIT_BOUNDARY,
             "the dataset includes the excluded RPPA view")
    _require(stage_m_model.NETWORK_ACCESS is False, EXIT_BOUNDARY,
             "the M-3 module declares network access")
    _require(validation_report.readiness.network_used is False, EXIT_BOUNDARY,
             "the M-4 report records network use")
    readiness = validation_report.readiness
    for flag in ("causal_claim_ready", "mechanism_claim_ready", "absolute_claim_ready"):
        _require(getattr(readiness, flag) is False, EXIT_BOUNDARY,
                 f"the M-4 readiness flag {flag} is open")
    _require(readiness.synthetic_only is True and readiness.real_data is False,
             EXIT_BOUNDARY, "the M-4 report is not synthetic-only")
    _require(readiness.validation_ready is True and readiness.predict_ready is True,
             EXIT_BOUNDARY, "the synthetic validation is not ready")

    # Real-data loading stays closed: a repository-internal directory is refused
    # as a local real-data root, and a missing external directory is refused too.
    refusals: list[str] = []
    try:
        stage_m_data.load_dataset(
            ROOT / DATA_FIXTURE_DIR, source="local", license_acknowledged=True,
        )
    except ContractError as exc:
        first = exc.report.errors[0]
        refusals.append(first.code)
        _require(first.code == "E-SCHEMA-001", EXIT_BOUNDARY,
                 f"the in-repository real-data refusal changed to {first.code}")
    else:  # pragma: no cover - defensive
        raise VerifierFailure("a repository-internal directory was accepted as local data",
                              exit_code=EXIT_BOUNDARY)
    try:
        stage_m_data.load_dataset(
            Path("/tmp/stage-m-verifier-no-such-directory"),
            source="local", license_acknowledged=True,
        )
    except ContractError as exc:
        refusals.append(exc.report.errors[0].code)
    else:  # pragma: no cover - defensive
        raise VerifierFailure("a missing local directory was accepted as local data",
                              exit_code=EXIT_BOUNDARY)
    _require(refusals == ["E-SCHEMA-001", "E-REF-001"], EXIT_BOUNDARY,
             f"the local real-data refusals changed: {refusals}")

    fixture_after = _fixture_snapshot()
    _require(fixture_before == fixture_after, EXIT_BOUNDARY,
             "a committed Stage M fixture changed during the verification run")
    _record(
        checks,
        "BOUNDARIES",
        True,
        {
            "network_connection_attempts": 0,
            "module_scope_network_imports": [],
            "payload_path_markers": [],
            "synthetic_only": True,
            "real_data": False,
            "rppa_included": False,
            "local_data_refusals": refusals,
            "causal_claim_ready": False,
            "mechanism_claim_ready": False,
            "absolute_claim_ready": False,
            "fixture_files_unchanged": len(fixture_after),
        },
    )


# ---------------------------------------------------------------------------
# CLI


def _markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Stage M-5 offline demo verifier report",
        "",
        f"- verifier: `{report['verifier_id']}`",
        f"- mode: `{report['mode']}`",
        f"- status: **{report['status']}** (exit `{report['exit_code']}`)",
        f"- checks passed: {report['summary']['passed']}/{report['summary']['total']}",
        "- synthetic_only: true",
        "- real_data: false",
        "- network_used: false",
        "",
    ]
    if report.get("reason"):
        lines.extend([f"> failure reason: {report['reason']}", ""])
    lines.extend(["| check | status | observed |", "|---|---|---|"])
    for check in report.get("checks", []):
        observed = json.dumps(check["observed"], sort_keys=True)
        if len(observed) > 220:
            observed = observed[:217] + "..."
        observed = observed.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| `{check['check_id']}` | {check['status']} | `{observed}` |")
    lines.extend(
        [
            "",
            "The verifier re-ran the committed synthetic Stage M fixture chain "
            "offline.  No network connection was opened, no real DepMap/CCLE/PRISM "
            "bytes were read, and no committed fixture was modified.",
            "",
        ]
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline Stage M-5 demo verifier (M-1 -> M-4 integration, "
                    "synthetic fixture only).",
    )
    parser.add_argument(
        "--offline", action="store_true",
        help="required: assert the run uses no network and no real data",
    )
    parser.add_argument(
        "--synthetic-smoke", action="store_true",
        help="required: run the offline synthetic end-to-end smoke",
    )
    parser.add_argument(
        "--json", type=Path, default=None,
        help="write the machine-readable verifier report to this path",
    )
    parser.add_argument(
        "--markdown", type=Path, default=None,
        help="write the human-readable verifier report to this path",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.offline:
        parser.error("--offline is required: this verifier has no online mode")
    if not args.synthetic_smoke:
        parser.error("--synthetic-smoke is required: no real-data mode exists")

    checks: list[dict[str, Any]] = []
    summary: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "verifier_id": VERIFIER_ID,
        "mode": MODE,
        "synthetic_only": True,
        "real_data": False,
        "network_used": False,
    }
    fixture_before = _fixture_snapshot()
    try:
        verify_source_lock(checks)
        verify_claim_table(checks)
        with NetworkGuard() as guard:
            dataset, coverage, _ = verify_dataset_alignment(checks)
            plan = stage_m_data.group_splits(dataset, seed=stage_m_model.DEFAULT_SEED)
            verify_feature_views(checks, dataset, plan)
            verify_grouped_splits(checks, dataset, plan)
            model_report, model = verify_model_metrics(checks, dataset, plan)
            verify_baselines(checks, model_report)
            verify_ablation(checks, model_report)
            verify_predict_readiness(checks, model_report, model, dataset)
            validation_report = verify_claim_statuses(checks)
            verify_negative_controls(checks, validation_report)
            verify_partial_recovery(checks, validation_report)
            verify_tissue_confounding(checks, validation_report)
            verify_review_gate(checks)
            verify_digest_replay(checks, model_report, dataset)
        verify_notebook_artifact(checks)
        verify_boundaries(
            checks, guard.attempts, model_report, validation_report, dataset,
            fixture_before,
        )
    except VerifierFailure as exc:
        summary.update(
            {
                "status": "FAIL",
                "exit_code": exc.exit_code,
                "reason": str(exc),
                "checks": checks,
                "summary": {
                    "total": len(checks),
                    "passed": sum(check["status"] == "PASS" for check in checks),
                },
            }
        )
        _write_reports(summary, args)
        print(json.dumps(summary, indent=2, sort_keys=True, default=str))
        return exc.exit_code
    except Exception as exc:  # noqa: BLE001 - a broken check must not crash silently
        summary.update(
            {
                "status": "FAIL",
                "exit_code": EXIT_SCHEMA,
                "reason": f"{type(exc).__name__}: {exc}",
                "checks": checks,
                "summary": {
                    "total": len(checks),
                    "passed": sum(check["status"] == "PASS" for check in checks),
                },
            }
        )
        _write_reports(summary, args)
        print(json.dumps(summary, indent=2, sort_keys=True, default=str))
        return EXIT_SCHEMA

    summary.update(
        {
            "status": "PASS",
            "exit_code": EXIT_OK,
            "checks": checks,
            "summary": {
                "total": len(checks),
                "passed": sum(check["status"] == "PASS" for check in checks),
            },
        }
    )
    _write_reports(summary, args)
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    return EXIT_OK


def _write_reports(summary: dict[str, Any], args: argparse.Namespace) -> None:
    text = json.dumps(summary, indent=2, sort_keys=True, default=str)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n", encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(_markdown(summary) + "\n", encoding="utf-8")


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
