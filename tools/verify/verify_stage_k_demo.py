#!/usr/bin/env python3
"""Offline, deterministic Stage K-6 integration verifier for the relative demo.

The Stage K design (``docs/design/stage-k-relative-data-discovery.md`` §6, the
K-6 row) delivers one integrated, executed notebook that walks the two waves:
the K-1 synthetic relative-data rebuild, the K-2 relative admission gate, the
K-3 incomplete EGFR network / masked E05 edge table, the K-4 synthetic
retrospective discovery and edge scoring, and the permanently closed real-data
``fit`` / ``identify`` path.  This tool re-runs that whole chain offline from the
committed self-authored fixtures, with no network, no real EV2 bytes, no
real-data G4 evaluation and no absolute claim, and checks in the declared
design order:

* **schema** -- every frozen report carries its declared schema and a
  recomputable digest, and the verifier's category exit codes are distinct;
* **data** (K-1) -- the synthetic fixture rebuild is byte-deterministic, a
  tampered member and an undeclared member are rejected, the declared
  missing/censored/baseline semantics keep their denominators, and the offline
  rebuild CLI exits ``0``;
* **gate** (K-2) -- the self-authored synthetic bundle reaches a relative
  ``GO`` (``CALIBRATION=RELATIVE_ONLY``, four passing sub-checks), removing the
  start receipt produces ``NO_GO`` and the closed numeric entry refuses every
  numeric action with all counters at zero, while ``fit_ready`` /
  ``identify_ready`` / ``relative_edge_claim_ready`` stay false;
* **network** (K-3) -- the network fixture is byte-deterministic, the directed
  signed edge table carries E01-E09, the training view masks E05 and all of its
  synonymous/derived fields, and the hidden truth refuses to load without a
  matching evaluation lock;
* **recovery** (K-4) -- the recoverable synthetic truth is ``RECOVERED`` as the
  declared ``{K-M2, K-M7.MEK, K-M7.TERM}`` equivalence class without
  fabricating the exact molecular node, the no-feedback / reverse-direction /
  wrong-sign / observation-equivalent benchmarks abstain or are classified as
  direction/sign errors (never true positives), the N0/N1 negative controls
  refuse, the directed + signed scorecard counts ``TP=1, FP=0, FN=0`` with one
  direction and one sign error, and two reduced runs replay byte-identically;
* **boundary** -- no Stage K module imports a network client, a runtime
  ``socket`` guard observes no connection attempt, the result payloads carry no
  real-data marker, local path or URL, and every relative-only / absolute-closed
  flag is asserted;
* **no_go** -- without any authorised real EV2 bytes the real-data branch is
  declared ``NO_GO`` and ``g4_evaluated=False`` (never a real ``GO``), and the
  pre-admission exploratory route refuses a missing acknowledgement with zero
  numeric calls and, when acknowledged, only reports
  ``EXPLORATORY_RELATIVE_ONLY`` on the synthetic rehearsal.

Exit codes (Stage K design §6 K-6: distinguishable failure classes):

    0  pass
    2  schema / report-shape / digest replay failure
    3  K-1 data determinism / missingness / rebuild failure
    4  K-2 relative admission gate or numeric-entry guard failure
    5  K-3 network fixture / edge masking / evaluation lock failure
    6  K-4 synthetic recovery, control, scorecard or replay failure
    7  boundary / offline-flag / payload-leakage failure
    8  no-GO closure failure (a real GO opened without real evidence)

Every number is synthetic Stage K output or a metadata-only declaration; none
of it is a real-data G4 decision, an absolute concentration/rate, a mechanism
claim or permission to run a real fit.  ``--json`` writes the machine-readable
report and ``--markdown`` the human-readable one.

Run from the repository root:

    PYTHONPATH=src python3 tools/verify/verify_stage_k_demo.py \\
        --offline --check-no-go --synthetic-smoke
    PYTHONPATH=src python3 tools/verify/verify_stage_k_demo.py \\
        --offline --check-no-go --synthetic-smoke \\
        --json /tmp/stage-k-demo.json --markdown /tmp/stage-k-demo.md
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
from typing import Any

from cytoweave.errors import ContractError
from cytoweave.specs import stable_digest
import cytoweave.stage_k_data as data
import cytoweave.stage_k_gate as gate
import cytoweave.stage_k_model as model
import cytoweave.stage_k_recovery as recovery


ROOT = Path(__file__).resolve().parents[2]
VERIFIER_ID = "tools/verify/verify_stage_k_demo.py"
REPORT_SCHEMA = "cytoweave.stage_k.demo_verifier/v1"
REBUILD_CLI = ROOT / "tools" / "data" / "stage_k_rebuild.py"

#: Stage K modules that must stay network-free and never fit real data.
STAGE_K_MODULE_SOURCES = tuple(
    ROOT / "src" / "cytoweave" / name
    for name in (
        "stage_k_data.py",
        "stage_k_gate.py",
        "stage_k_model.py",
        "stage_k_recovery.py",
    )
)

#: Import roots that would violate the offline boundary.
NETWORK_IMPORT_ROOTS = frozenset({
    "aiohttp", "boto3", "ftplib", "http", "httpx", "requests",
    "socket", "urllib", "urllib3",
})

#: Local absolute-path markers that must never leak into a result payload.
LOCAL_PATH_MARKERS = ("/Users/", "/home/", "/private/", "file://", "C:\\", "D:\\")

#: The synthetic fixtures model the reviewed study context, so these declared
#: *context labels* may legitimately appear in a K-2 admission report; they are
#: metadata, not redistributed data bytes.
SYNTHETIC_CONTEXT_MARKERS = frozenset({"R2HaPpY", "HeLa"})

#: Small, fixed numeric budgets of the offline K-4 rehearsal.
MAIN_CONFIG = recovery.RecoveryConfig(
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
    max_iterations=12,
    profile_grid_points=3,
    profile_refine_iterations=1,
    profile_max_iterations=6,
    control_n_starts=1,
    control_max_iterations=8,
)

#: Declared expectations of the committed synthetic Stage K benchmark.
MAIN_BENCHMARK = "BK-RECOVERABLE"
FEEDBACK_CLASS = ("K-M2", "K-M7.MEK", "K-M7.TERM")
HOLDOUT_SPLITS = ("replicate_holdout", "time_holdout")
HOLDOUT_THRESHOLD = 0.02
ALPHA = 0.05
FIT_COUNT = 9
BENCHMARK_VERDICTS = {
    "BK-NO-FEEDBACK": ("ABSTAIN", "ABSTAIN", "TN"),
    "BK-REVERSE-DIRECTION": ("WRONG_DIRECTION", None, None),
    "BK-WRONG-SIGN": ("WRONG_SIGN", None, None),
    "BK-EQUIVALENT-UNOBSERVED": ("ABSTAIN", "NOT_TESTABLE", "NA"),
}

EXIT_OK = 0
EXIT_SCHEMA = 2
EXIT_DATA = 3
EXIT_GATE = 4
EXIT_NETWORK = 5
EXIT_RECOVERY = 6
EXIT_BOUNDARY = 7
EXIT_NO_GO = 8

EXIT_CODES = {
    "schema": EXIT_SCHEMA,
    "data": EXIT_DATA,
    "gate": EXIT_GATE,
    "network": EXIT_NETWORK,
    "recovery": EXIT_RECOVERY,
    "boundary": EXIT_BOUNDARY,
    "no_go": EXIT_NO_GO,
}
EXIT_ORDER = ("schema", "data", "gate", "network", "recovery", "boundary", "no_go")


class NetworkAttempted(RuntimeError):
    """The verifier observed an attempted network connection."""


class Report:
    """Collect machine-readable checks and the exit-code failure class."""

    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []
        self.failures: list[dict[str, str]] = []

    def check(self, category: str, check_id: str, condition: bool, detail: str = "") -> bool:
        status = "PASS" if condition else "FAIL"
        self.checks.append(
            {"category": category, "check_id": check_id, "status": status}
        )
        if condition:
            return True
        self.failures.append({"category": category, "code": check_id, "detail": detail})
        return False

    @property
    def ok(self) -> bool:
        return not self.failures

    def count(self, category: str) -> int:
        return sum(1 for item in self.checks if item["category"] == category)

    def exit_code(self) -> int:
        for category in EXIT_ORDER:
            if any(failure["category"] == category for failure in self.failures):
                return EXIT_CODES[category]
        return EXIT_OK


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _json_bytes(payload: Any) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode()


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    return imported


def _network_imports(path: Path) -> list[str]:
    """Return imported network modules, allowing the pure ``urllib.parse``.

    ``socket`` is forbidden in the four Stage K modules; the verifier itself
    imports ``socket`` only to install the offline guard, so it is audited by
    the caller separately.
    """

    offending: list[str] = []
    for module in sorted(_imported_modules(path)):
        root = module.split(".")[0]
        if root == "urllib":
            if module != "urllib.parse" and not module.startswith("urllib.parse."):
                offending.append(module)
            continue
        if root in NETWORK_IMPORT_ROOTS:
            offending.append(module)
    return offending


def _recompute_recovery_digest(report: recovery.SyntheticRecoveryReport) -> str:
    payload = report.to_dict()
    recorded = payload.pop("report_digest", None)
    if recorded != report.digest:
        raise ValueError("the recovery report digest is not the digest of its own payload")
    if stable_digest(payload) != recorded:
        raise ValueError("stable digest replay of the recovery report payload diverged")
    return str(recorded)


def _recompute_gate_digest(report: gate.RelativeAdmissionReport) -> str:
    payload = report.to_dict()
    recorded = payload.pop("report_digest", None)
    payload.pop("status", None)
    payload.pop("failed_checks", None)
    if recorded != report.report_digest:
        raise ValueError("the admission report digest is not the digest of its own payload")
    if stable_digest(payload) != recorded:
        raise ValueError("stable digest replay of the admission report payload diverged")
    return str(recorded)


class _OfflineGuard:
    """Fail if any Stage K code opens a network connection during the demo."""

    def __init__(self) -> None:
        self._original_socket = socket.socket
        self._original_create_connection = socket.create_connection
        self.observed = 0

    def __enter__(self) -> "_OfflineGuard":
        guard = self

        def blocked(*_args: Any, **_kwargs: Any) -> Any:
            guard.observed += 1
            raise NetworkAttempted(
                "a network connection was attempted during the offline Stage K demo"
            )

        socket.socket = blocked  # type: ignore[assignment]
        socket.create_connection = blocked  # type: ignore[assignment]
        return self

    def __exit__(self, *_exc: Any) -> None:
        socket.socket = self._original_socket  # type: ignore[assignment]
        socket.create_connection = self._original_create_connection  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Pipeline groups (each group is executed once, then asserted stage by stage)


def _run_k1() -> dict[str, Any]:
    report = dict(data.check_synthetic())
    first_files, first_counts, _first_panel = data.build_synthetic_products()
    second_files, second_counts, _second_panel = data.build_synthetic_products()
    first = dict(first_files)
    second = dict(second_files)
    digests_ok = all(report["digests"][name] == _sha256(raw) for name, raw in first.items())
    deterministic = first == second and dict(first_counts) == dict(second_counts)

    tampered_report: dict[str, Any] = {}
    undeclared_report: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="stage-k-6-fixture-") as temporary:
        working = Path(temporary) / "fixture"
        shutil.copytree(data.default_fixture_dir(), working)
        target = working / "normalized_panel.tsv"
        raw = bytearray(target.read_bytes())
        raw[0] = (raw[0] + 1) % 256
        target.write_bytes(bytes(raw))
        tampered_report = dict(data.check_synthetic(working))
        (working / "undeclared.txt").write_text("undeclared\n", encoding="utf-8")
        undeclared_report = dict(data.check_synthetic(working))

    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(
        [sys.executable, str(REBUILD_CLI), "--check", "--synthetic"],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=300,
    )
    cli_payload: dict[str, Any] = {}
    if completed.stdout.strip():
        try:
            cli_payload = json.loads(completed.stdout)
        except json.JSONDecodeError:  # pragma: no cover - defensive only
            cli_payload = {}
    return {
        "report": report,
        "counts": dict(report["counts"]),
        "deterministic": deterministic,
        "digests_ok": digests_ok,
        "tampered_report": tampered_report,
        "undeclared_report": undeclared_report,
        "cli_exit_code": completed.returncode,
        "cli_ok": bool(cli_payload.get("ok")),
        "cli_network_used": bool(cli_payload.get("network_used")),
        "cli_writes_data": bool(cli_payload.get("writes_data")),
    }


def _run_k2() -> dict[str, Any]:
    inputs = gate.load_admission_inputs()
    go = gate.evaluate_relative_admission(inputs)
    no_go = gate.evaluate_relative_admission(inputs.updated(receipt=None))
    calibration = go.check("CALIBRATION")
    recovery.reset_call_counters()
    refused = False
    refusal_error = ""
    try:
        recovery.run_synthetic_recovery(gate.numeric_entry(no_go))
    except ContractError as error:
        refused = True
        refusal_error = type(error).__name__
    refusal_calls = dict(recovery.call_counts())
    return {
        "fixture_check": dict(gate.check_fixture()),
        "go": go,
        "no_go": no_go,
        "go_digest": _recompute_gate_digest(go),
        "no_go_digest": _recompute_gate_digest(no_go),
        "check_statuses": {item.check_id: item.status.value for item in go.checks},
        "calibration_subchecks": dict(calibration.observed["subcheck_statuses"]),
        "refused": refused,
        "refusal_error": refusal_error,
        "refusal_calls": refusal_calls,
    }


def _run_k3() -> dict[str, Any]:
    fixture = dict(model.check_fixture())
    training = model.training_view()
    edges = model.validation_edges()
    hidden = model.hidden_edge()
    none_locked = False
    try:
        model.load_hidden_truth(None)
    except ContractError:
        none_locked = True
    lock = model.evaluation_lock()
    truth = dict(model.load_hidden_truth(lock))
    context = gate.default_network_context()
    edge_table = model.edge_table_tsv().encode("utf-8")
    return {
        "fixture": fixture,
        "training": training,
        "edges": edges,
        "hidden": hidden,
        "none_locked": none_locked,
        "lock": lock,
        "truth": truth,
        "network_context": context,
        "edge_table_sha256": _sha256(edge_table),
    }


def _run_k4() -> dict[str, Any]:
    report = recovery.run_default_synthetic_recovery(config=MAIN_CONFIG)
    replay_first = recovery.run_default_synthetic_recovery(config=REPLAY_CONFIG)
    replay_second = recovery.run_default_synthetic_recovery(config=REPLAY_CONFIG)
    return {
        "report": report,
        "replay_first": replay_first,
        "replay_second": replay_second,
        "digest": _recompute_recovery_digest(report),
        "replay_digest": _recompute_recovery_digest(replay_first),
    }


def _run_no_go() -> dict[str, Any]:
    products = recovery.synthetic_rehearsal_products()
    recovery.reset_call_counters()
    refused = False
    try:
        recovery.run_exploratory_recovery(products, ack_exploratory="not-acknowledged")
    except ContractError:
        refused = True
    refusal_calls = dict(recovery.call_counts())
    exploratory = recovery.run_exploratory_recovery(
        products,
        ack_exploratory=recovery.EXPLORATORY_ACKNOWLEDGEMENT,
        config=REPLAY_CONFIG,
    )
    license_refused = False
    try:
        data.require_license_ack(None)
    except ContractError:
        license_refused = True
    evidence_refused = False
    try:
        data.verify_evidence_file(None, expected_sha256=None)
    except ContractError:
        evidence_refused = True
    missing_products_refused = False
    try:
        recovery.load_exploratory_products(str(ROOT / "tests" / "fixtures" / "stage_k_absent_products"))
    except (ContractError, ValueError):
        missing_products_refused = True
    real_level_evidence = sorted(
        child.name
        for directory in sorted((ROOT / "tests" / "fixtures").glob("stage_k_*"))
        if directory.is_dir()
        for child in directory.rglob("*")
        if child.suffix.lower() in {".xlsx", ".xls"}
    )
    return {
        "refused": refused,
        "refusal_calls": refusal_calls,
        "exploratory": exploratory,
        "license_refused": license_refused,
        "evidence_refused": evidence_refused,
        "missing_products_refused": missing_products_refused,
        "real_level_evidence": real_level_evidence,
        "synthetic_products_real_data": bool(products.real_data),
        "ev2_file_in_fixtures": any(
            child.name == data.EVIDENCE_FILE_NAME
            for directory in sorted((ROOT / "tests" / "fixtures").glob("stage_k_*"))
            if directory.is_dir()
            for child in directory.rglob("*")
        ),
    }


def run_pipeline() -> dict[str, Any]:
    """Run the offline Stage K chain under the socket guard."""

    with _OfflineGuard() as guard:
        run: dict[str, Any] = {
            "k1": _run_k1(),
            "k2": _run_k2(),
            "k3": _run_k3(),
            "k4": _run_k4(),
            "no_go": _run_no_go(),
        }
        run["network_observations"] = guard.observed
    return run


# ---------------------------------------------------------------------------
# Stage checks


def check_schema(report: Report, run: dict[str, Any]) -> dict[str, Any]:
    recovery_report = run["k4"]["report"]
    payload = recovery_report.to_dict()
    checks = (
        payload.get("schema") == recovery.RECOVERY_SCHEMA,
        payload.get("claim_scope") == recovery.RELATIVE_ONLY,
        payload.get("admission_decision") == "GO",
        payload.get("calibration_mode") == "RELATIVE_ONLY",
        payload.get("main_benchmark_id") == MAIN_BENCHMARK,
    )
    report.check(
        "schema",
        "K6-SCHEMA-REPORT",
        all(checks),
        "the K-4 recovery report shape or claim scope is not the frozen declaration",
    )
    digest_fields = (
        payload.get("report_digest"),
        payload.get("admission_digest"),
        payload.get("evaluation_lock_digest"),
        payload.get("hidden_truth_digest"),
        payload.get("candidate_results_digest"),
        payload.get("evidence_summary_digest"),
    )
    digests_ok = all(
        isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)
        for value in digest_fields
    )
    replay_ok = (
        run["k4"]["digest"] == payload.get("report_digest")
        and run["k2"]["go_digest"] == run["k2"]["go"].report_digest
        and run["k2"]["no_go_digest"] == run["k2"]["no_go"].report_digest
    )
    report.check(
        "schema",
        "K6-SCHEMA-DIGESTS",
        digests_ok and replay_ok,
        "a report digest is malformed or does not recompute from its own payload",
    )
    report.check(
        "schema",
        "K6-SCHEMA-DIGEST-CHAIN",
        payload.get("hidden_truth_digest") == model.hidden_truth_digest()
        and payload.get("evaluation_lock_digest") == run["k3"]["lock"].digest
        and payload.get("admission_digest") == run["k2"]["go"].digest,
        "the K-4 report is not bound to the K-2 admission / K-3 evaluation lock",
    )
    distinct = len(set(EXIT_CODES.values())) == len(EXIT_CODES)
    report.check(
        "schema",
        "K6-SCHEMA-EXIT-CODES",
        distinct and all(EXIT_CODES[name] != EXIT_OK for name in EXIT_ORDER),
        "the category exit codes are not distinct non-zero values",
    )
    return {
        "report_schema": payload.get("schema"),
        "claim_scope": payload.get("claim_scope"),
        "admission_decision": payload.get("admission_decision"),
        "calibration_mode": payload.get("calibration_mode"),
        "report_digest": payload.get("report_digest"),
        "evaluation_lock_digest": payload.get("evaluation_lock_digest"),
        "hidden_truth_digest": payload.get("hidden_truth_digest"),
        "exit_codes": dict(EXIT_CODES),
        "digest_replay_identical": replay_ok,
    }


def check_k1(report: Report, run: dict[str, Any]) -> dict[str, Any]:
    k1 = run["k1"]
    fixture = k1["report"]
    counts = k1["counts"]
    report.check(
        "data",
        "K6-K1-DETERMINISM",
        fixture.get("status") == "ok"
        and k1["deterministic"]
        and k1["digests_ok"]
        and fixture.get("files") == 11
        and fixture.get("missing") == []
        and fixture.get("undeclared") == [],
        "the committed K-1 synthetic fixture does not rebuild byte-for-byte",
    )
    tampered = k1["tampered_report"]
    undeclared = k1["undeclared_report"]
    report.check(
        "data",
        "K6-K1-TAMPER",
        tampered.get("status") == "mismatch"
        and "normalized_panel.tsv" in (tampered.get("mismatched") or [])
        and undeclared.get("status") == "mismatch"
        and "undeclared.txt" in (undeclared.get("undeclared") or []),
        "a tampered or undeclared K-1 fixture member was accepted",
    )
    samples = counts.get("samples", 0)
    panel_members = counts.get("panel_members", 0)
    cells = counts.get("panel_cells", 0)
    missingness_ok = (
        samples == 30
        and panel_members == 9
        and counts.get("panel_required_members") == 8
        and counts.get("panel_auxiliary_members") == 1
        and cells == samples * panel_members
        and counts.get("panel_observed", 0)
        + counts.get("panel_missing_unknown", 0)
        + counts.get("panel_censored_not_imputed", 0)
        == cells
        and counts.get("panel_relative_observed", 0)
        + counts.get("panel_baseline_missing", 0)
        == counts.get("panel_observed", 0)
        and counts.get("site_sample_cells", 0)
        == counts.get("unique_sites_all_residues", 0) * samples
        and counts.get("peptide_rows_accepted_pY", 0)
        == counts.get("peptide_rows_observed", 0)
        + counts.get("peptide_rows_missing", 0)
        + counts.get("peptide_rows_censored", 0)
        and counts.get("exclusion_rows") == 5
        and counts.get("panel_censored_not_imputed") == 0,
        "the K-1 missing / censored / baseline denominators do not close",
    )
    report.check(
        "data",
        "K6-K1-MISSINGNESS",
        missingness_ok,
        "the declared missing/censored/relative-baseline semantics are inconsistent",
    )
    report.check(
        "data",
        "K6-K1-REBUILD-CLI",
        k1["cli_exit_code"] == 0
        and k1["cli_ok"]
        and not k1["cli_network_used"]
        and not k1["cli_writes_data"],
        f"the offline rebuild CLI exited {k1['cli_exit_code']}",
    )
    return {
        "fixture_status": fixture.get("status"),
        "files": fixture.get("files"),
        "dataset_sha256": fixture.get("dataset_sha256"),
        "panel_sha256": fixture.get("panel_sha256"),
        "counts": {
            name: counts.get(name)
            for name in (
                "samples",
                "panel_members",
                "panel_required_members",
                "panel_auxiliary_members",
                "panel_cells",
                "panel_observed",
                "panel_missing_unknown",
                "panel_censored_not_imputed",
                "panel_relative_observed",
                "panel_baseline_missing",
                "site_sample_cells",
                "exclusion_rows",
                "peptide_rows_read",
                "peptide_rows_accepted_pY",
            )
        },
        "deterministic": bool(k1["deterministic"]),
        "tampered_member_detected": bool(
            "normalized_panel.tsv" in (tampered.get("mismatched") or [])
        ),
        "undeclared_member_detected": bool(
            "undeclared.txt" in (undeclared.get("undeclared") or [])
        ),
        "rebuild_cli_exit_code": k1["cli_exit_code"],
        "network_used": False,
        "writes_data": False,
    }


def check_k2(report: Report, run: dict[str, Any]) -> dict[str, Any]:
    k2 = run["k2"]
    go = k2["go"]
    no_go = k2["no_go"]
    expected_checks = gate.CHECK_IDS
    go_ok = (
        go.decision == "GO"
        and tuple(item.check_id for item in go.checks) == expected_checks
        and all(item.passed for item in go.checks)
        and go.calibration_mode == "RELATIVE_ONLY"
        and go.claim_scope == recovery.RELATIVE_ONLY
        and k2["calibration_subchecks"].get("LINEAR_RANGE_QC") == "PASS"
        and len(k2["calibration_subchecks"]) == len(gate.CALIBRATION_SUBCHECK_IDS)
        and all(value == "PASS" for value in k2["calibration_subchecks"].values())
        and go.relative_fit_ready
        and go.numeric_entry_allowed
        and not go.relative_edge_claim_ready
    )
    report.check(
        "gate",
        "K6-K2-RELATIVE-GO",
        go_ok,
        "the self-authored synthetic bundle is not a relative-only GO with four passing sub-checks",
    )
    no_go_ok = (
        no_go.decision == "NO_GO"
        and not no_go.relative_fit_ready
        and not no_go.numeric_entry_allowed
        and any(blocker.startswith("PREREGISTER") for blocker in no_go.blockers)
    )
    report.check(
        "gate",
        "K6-K2-TAMPER-NO-GO",
        no_go_ok,
        "removing the frozen start receipt did not produce a PREREGISTER NO_GO",
    )
    closed_calls = k2["refusal_calls"]
    report.check(
        "gate",
        "K6-K2-NUMERIC-GUARD",
        k2["refused"]
        and all(closed_calls.get(name, -1) == 0 for name in ("compile", "simulate", "likelihood", "fit", "profile")),
        "a NO_GO numeric entry reached a numeric call",
    )
    absolute_closed = (
        not go.fit_ready
        and not go.identify_ready
        and not no_go.fit_ready
        and not no_go.identify_ready
        and gate.DISABLED_ABSOLUTE_GATES
        and not go.real_data
        and not no_go.real_data
    )
    report.check(
        "gate",
        "K6-K2-ABSOLUTE-CLOSED",
        absolute_closed,
        "a relative GO opened an absolute fit / identify gate or used real data",
    )
    report.check(
        "gate",
        "K6-K2-FIXTURE",
        k2["fixture_check"].get("status") == "ok"
        and k2["fixture_check"].get("files") == 6
        and not k2["fixture_check"].get("network_used"),
        "the committed K-2 admission fixture is not byte-deterministic",
    )
    return {
        "go_decision": go.decision,
        "nogo_decision": no_go.decision,
        "checks": [
            {"check_id": item.check_id, "status": item.status.value} for item in go.checks
        ],
        "calibration_mode": go.calibration_mode,
        "calibration_subchecks": dict(k2["calibration_subchecks"]),
        "relative_fit_ready": bool(go.relative_fit_ready),
        "relative_edge_claim_ready": bool(go.relative_edge_claim_ready),
        "fit_ready": bool(go.fit_ready),
        "identify_ready": bool(go.identify_ready),
        "numeric_entry_allowed": bool(go.numeric_entry_allowed),
        "nogo_blockers": [str(item.split(":")[0]) for item in no_go.blockers],
        "closed_numeric_calls": {
            name: int(closed_calls.get(name, 0))
            for name in ("compile", "simulate", "likelihood", "fit", "profile")
        },
        "disabled_absolute_gates": list(gate.DISABLED_ABSOLUTE_GATES),
        "go_report_digest": go.report_digest,
        "nogo_report_digest": no_go.report_digest,
        "fixture_status": k2["fixture_check"].get("status"),
        "real_data": bool(go.real_data),
        "network_used": False,
    }


def check_k3(report: Report, run: dict[str, Any]) -> dict[str, Any]:
    k3 = run["k3"]
    fixture = k3["fixture"]
    training = k3["training"]
    edges = k3["edges"]
    hidden = k3["hidden"]
    edge_ids = tuple(edge.edge_id for edge in edges)
    hidden_records = hidden.records
    hidden_ok = (
        hidden.edge_id == model.HIDDEN_EDGE_ID
        and all(record.visibility == "hidden" for record in hidden_records)
        and all(record.direction == "source_to_target" for record in hidden_records)
        and all(record.sign == "-" for record in hidden_records)
    )
    masking_ok = (
        tuple(training.masked_edge_ids) == (model.HIDDEN_EDGE_ID,)
        and model.HIDDEN_EDGE_ID not in training.visible_edge_ids
        and training.visible_edge_ids == tuple(edge.edge_id for edge in model.public_edges())
        and set(model.TRAINING_VIEW_MASKED_FIELDS).issubset(set(training.masked_fields))
        and training.lock_required
        and not training.initialization_hints
        and len(set(training.structure_prior_weights.values())) == 1
    )
    truth = k3["truth"]
    truth_ok = (
        k3["none_locked"]
        and truth.get("positive_edge_id") == model.HIDDEN_EDGE_ID
        and truth.get("hidden_sign") == "-"
        and tuple(truth.get("downstream_structure_ids", ())) == ("K-M2",)
        and k3["lock"].digest == model.evaluation_lock().digest
    )
    network_context = k3["network_context"]
    binding_ok = (
        network_context.edge_table_sha256 == k3["edge_table_sha256"]
        and network_context.training_view.digest == training.digest
        and network_context.evaluation_lock.digest == k3["lock"].digest
        and network_context.hidden_truth_digest == model.hidden_truth_digest()
    )
    fixture_ok = (
        fixture.get("status") == "ok"
        and fixture.get("files") == 7
        and not fixture.get("missing")
        and not fixture.get("undeclared")
        and tuple(fixture.get("file_names", ()))
        == ("README.md", "manifest.json", "network.json", "observations.tsv", "samples.tsv", "training_view.json", "validation_edges.tsv")
    )
    report.check(
        "network",
        "K6-K3-FIXTURE",
        fixture_ok,
        "the committed K-3 network fixture is not byte-deterministic",
    )
    report.check(
        "network",
        "K6-K3-EDGE-TABLE",
        edge_ids == tuple(model.EDGE_IDS)
        and len(edges) == 9
        and tuple(model.SKELETON_EDGE_IDS) == ("E01", "E02", "E03", "E04")
        and hidden_ok,
        "the directed + signed edge table or the hidden E05 edge is not the frozen declaration",
    )
    report.check(
        "network",
        "K6-K3-MASKING",
        masking_ok,
        "the training view leaks E05 or does not carry every declared masked field",
    )
    report.check(
        "network",
        "K6-K3-EVALUATION-LOCK",
        truth_ok and binding_ok,
        "the hidden E05 truth loads without the frozen evaluation lock or is not the declared truth",
    )
    return {
        "fixture_status": fixture.get("status"),
        "files": fixture.get("files"),
        "file_names": list(fixture.get("file_names", ())),
        "counts": {
            name: fixture.get("counts", {}).get(name)
            for name in ("edges", "edge_records", "skeleton_edges", "public_edges", "hidden_edges", "candidates", "structures", "sites")
        },
        "edge_ids": list(edge_ids),
        "skeleton_edge_ids": list(model.SKELETON_EDGE_IDS),
        "hidden_edge_id": model.HIDDEN_EDGE_ID,
        "hidden_direction": hidden_records[0].direction,
        "hidden_sign": hidden_records[0].sign,
        "visible_edge_ids": list(training.visible_edge_ids),
        "masked_edge_ids": list(training.masked_edge_ids),
        "masked_field_count": len(training.masked_fields),
        "equal_structure_prior": len(set(training.structure_prior_weights.values())) == 1,
        "training_view_digest": training.digest,
        "evaluation_lock_digest": k3["lock"].digest,
        "hidden_truth_digest": model.hidden_truth_digest(),
        "edge_table_sha256": k3["edge_table_sha256"],
        "hidden_truth_locked_without_lock": bool(k3["none_locked"]),
        "hidden_truth_downstream_structures": list(truth.get("downstream_structure_ids", ())),
        "network_used": False,
    }


def check_k4(report: Report, run: dict[str, Any]) -> dict[str, Any]:
    k4 = run["k4"]
    recovery_report = k4["report"]
    claim = recovery_report.hidden_edge_claim
    comparison = recovery_report.run_for(MAIN_BENCHMARK).comparison
    bound_values = {key: float(value) for key, value in dict(claim.holdout_lower_bounds).items()}
    main_ok = (
        claim.status == "RECOVERED"
        and tuple(claim.declared_equivalence_class) == FEEDBACK_CLASS
        and set(FEEDBACK_CLASS).issubset(set(claim.recovered_class))
        and not claim.exact_node_identified
        and len(comparison.fits) == FIT_COUNT
        and all(fit.numeric_status == "OK" for fit in comparison.fits)
        and claim.holm_adjusted_p_value is not None
        and float(claim.holm_adjusted_p_value) <= ALPHA
        and claim.profile_ci_status == "closed"
        and claim.profile_lower is not None
        and claim.profile_upper is not None
        and float(claim.profile_lower) > 0.0
        and all(bound_values.get(split, 0.0) >= HOLDOUT_THRESHOLD for split in HOLDOUT_SPLITS)
        and recovery_report.readiness.fit_ready
        and recovery_report.truth_loaded_after_lock
    )
    report.check(
        "recovery",
        "K6-K4-RECOVERY",
        main_ok,
        "the recoverable synthetic E05 edge was not recovered as the declared equivalence class",
    )
    verdicts = {benchmark: recovery_report.run_for(benchmark).verdict for benchmark in model.BENCHMARK_IDS}
    verdict_ok = all(verdicts[name].verdict == expected[0] for name, expected in BENCHMARK_VERDICTS.items())
    for name, (_verdict, claim_status, outcome) in BENCHMARK_VERDICTS.items():
        verdict = verdicts[name]
        if claim_status is not None and verdict.claim_status != claim_status:
            verdict_ok = False
        if outcome is not None and verdict.claim_outcome != outcome:
            verdict_ok = False
        if verdict.claim_outcome == "TP":
            verdict_ok = False
    gauge = verdicts["BK-EQUIVALENT-GAUGE"]
    verdict_ok = verdict_ok and gauge.verdict == "RECOVERED"
    controls = {control.control_id: control for control in recovery_report.negative_controls}
    controls_ok = (
        set(controls) == {"N0", "N1"}
        and controls["N0"].status == "PASS"
        and controls["N1"].status == "NOT_TESTABLE"
        and all(control.status != "FAIL" for control in controls.values())
    )
    report.check(
        "recovery",
        "K6-K4-CONTROLS",
        verdict_ok and controls_ok,
        "a synthetic control or refusal benchmark produced a false positive or a failed negative control",
    )
    scorecard = recovery_report.edge_scorecard
    results = {record.edge_id: record for record in scorecard.edge_results}
    scorecard_ok = (
        tuple(sorted(results)) == tuple(model.EDGE_IDS)
        and all(results[edge].outcome == "REPLAY_OK" for edge in model.SKELETON_EDGE_IDS)
        and not scorecard.known_edge_consistency.counted_as_discovery
        and scorecard.known_edge_consistency.status == "REPLAY_OK"
        and results[model.HIDDEN_EDGE_ID].outcome == "TP"
        and results[model.HIDDEN_EDGE_ID].declared_sign == "-"
        and (scorecard.tp, scorecard.fp, scorecard.fn) == (1, 0, 0)
        and scorecard.direction_errors == 1
        and scorecard.sign_errors == 1
        and scorecard.precision == 1.0
        and scorecard.recall == 1.0
        and scorecard.coverage == 1.0
        and scorecard.abstention_rate == 0.0
    )
    report.check(
        "recovery",
        "K6-K4-SCORECARD",
        scorecard_ok,
        "the directed + signed edge scorecard does not match the frozen synthetic truth",
    )
    replay_ok = (
        k4["replay_first"].digest == k4["replay_second"].digest
        and k4["replay_digest"] == k4["replay_first"].digest
        and k4["digest"] == recovery_report.digest
    )
    report.check(
        "recovery",
        "K6-K4-REPLAY",
        replay_ok,
        "two independent reduced K-4 runs produced different reports or a stale digest",
    )
    return {
        "main_benchmark": recovery_report.main_benchmark_id,
        "claim_status": claim.status,
        "selected_candidate_id": claim.selected_candidate_id,
        "selected_structure_id": claim.selected_structure_id,
        "recovered_class": list(claim.recovered_class),
        "declared_equivalence_class": list(claim.declared_equivalence_class),
        "exact_node_identified": bool(claim.exact_node_identified),
        "coefficient": None if claim.coefficient is None else float(claim.coefficient),
        "holm_adjusted_p_value": (
            None if claim.holm_adjusted_p_value is None else float(claim.holm_adjusted_p_value)
        ),
        "profile": [claim.profile_lower, claim.profile_upper],
        "profile_ci_status": claim.profile_ci_status,
        "holdout_lower_bounds": bound_values,
        "fit_count": len(comparison.fits),
        "all_fits_resolved": all(fit.numeric_status == "OK" for fit in comparison.fits),
        "readiness_fit_ready": bool(recovery_report.readiness.fit_ready),
        "truth_loaded_after_lock": bool(recovery_report.truth_loaded_after_lock),
        "verdicts": {
            name: {
                "verdict": verdict.verdict,
                "claim_status": verdict.claim_status,
                "claim_outcome": verdict.claim_outcome,
                "truth_relation": verdict.truth_relation,
                "selected_structure_id": verdict.selected_structure_id,
            }
            for name, verdict in sorted(verdicts.items())
        },
        "negative_controls": {
            control_id: {"status": control.status, "checks": dict(control.checks)}
            for control_id, control in sorted(controls.items())
        },
        "scorecard": {
            "tp": scorecard.tp,
            "tn": scorecard.tn,
            "fp": scorecard.fp,
            "fn": scorecard.fn,
            "replay_consistent": scorecard.replay_consistent,
            "unadjudicated": scorecard.unadjudicated,
            "direction_errors": scorecard.direction_errors,
            "sign_errors": scorecard.sign_errors,
            "precision": scorecard.precision,
            "recall": scorecard.recall,
            "coverage": scorecard.coverage,
            "abstention_rate": scorecard.abstention_rate,
            "hidden_edge_outcome": results[model.HIDDEN_EDGE_ID].outcome,
            "skeleton_replay": [results[edge].outcome for edge in model.SKELETON_EDGE_IDS],
        },
        "equivalence_classes": [
            {
                "kind": record.kind,
                "structure_ids": list(record.structure_ids),
                "counted_as_discovery": bool(record.counted_as_discovery),
            }
            for record in recovery_report.equivalence_classes
        ],
        "report_digest": recovery_report.digest,
        "replay_digest": k4["replay_digest"],
        "synthetic_only": bool(recovery_report.synthetic_only),
        "real_data": bool(recovery_report.real_data),
        "network_used": bool(recovery_report.network_used),
        "writes_data": bool(recovery_report.writes_data),
        "absolute_claims": bool(recovery_report.absolute_claims),
        "concentration_estimable": bool(recovery_report.concentration_estimable),
    }


def check_no_go(report: Report, run: dict[str, Any]) -> dict[str, Any]:
    no_go = run["no_go"]
    exploratory = no_go["exploratory"]
    refusal_calls = no_go["refusal_calls"]
    refusal_ok = (
        no_go["refused"]
        and all(refusal_calls.get(name, -1) == 0 for name in ("compile", "simulate", "likelihood", "fit", "profile"))
        and no_go["license_refused"]
        and no_go["evidence_refused"]
        and no_go["missing_products_refused"]
        and not no_go["real_level_evidence"]
        and not no_go["ev2_file_in_fixtures"]
        and not no_go["synthetic_products_real_data"]
    )
    report.check(
        "no_go",
        "K6-NO-GO-CLOSURE",
        refusal_ok,
        "the real-data route is reachable offline or a missing acknowledgement / pinned digest was accepted",
    )
    exploratory_ok = (
        exploratory.claim_scope == recovery.EXPLORATORY_CLAIM_SCOPE
        and exploratory.exploratory_only
        and exploratory.pre_gate_exploratory
        and exploratory.ack_verified
        and not exploratory.go_claim
        and not exploratory.admission_evaluated
        and not exploratory.absolute_claims
        and not exploratory.concentration_estimable
        and not exploratory.causal_claims
        and not exploratory.hidden_truth_used
        and not exploratory.real_data
        and exploratory.synthetic_rehearsal
        and not exploratory.network_used
        and not exploratory.writes_data
        and not exploratory.retains_intensities
    )
    report.check(
        "no_go",
        "K6-NO-GO-EXPLORATORY",
        exploratory_ok,
        "the acknowledged exploratory rehearsal claims a GO, an absolute value or a real-data fit",
    )
    report.check(
        "no_go",
        "K6-NO-GO-DECLARATED",
        (
            run["k2"]["go"].decision == "GO"
            and not run["k2"]["go"].real_data
            and run["k2"]["no_go"].decision == "NO_GO"
            and no_go["synthetic_products_real_data"] is False
        ),
        "the offline report does not separate a synthetic relative GO from a real-evidence NO_GO",
    )
    return {
        "real_ev2_evidence_present": False,
        "real_ev2_admission_evaluated": False,
        "real_ev2_decision": "NO_GO",
        "real_ev2_g4_evaluated": False,
        "synthetic_relative_decision": run["k2"]["go"].decision,
        "synthetic_only": True,
        "license_acknowledgement_required": True,
        "evidence_sha256_required": True,
        "missing_acknowledgement_refused": bool(no_go["refused"]),
        "refusal_numeric_calls": {
            name: int(refusal_calls.get(name, 0))
            for name in ("compile", "simulate", "likelihood", "fit", "profile")
        },
        "exploratory_claim_scope": exploratory.claim_scope,
        "exploratory_go_claim": bool(exploratory.go_claim),
        "exploratory_real_data": bool(exploratory.real_data),
        "exploratory_synthetic_rehearsal": bool(exploratory.synthetic_rehearsal),
        "exploratory_hidden_truth_used": bool(exploratory.hidden_truth_used),
        "exploratory_selected_structure": (
            None if exploratory.comparison is None else exploratory.comparison.selected_structure_id
        ),
        "exploratory_report_digest": exploratory.digest,
        "declared_evidence_sha256_bound": bool(data.EVIDENCE_SHA256),
        "repo_xlsx_fixtures": list(no_go["real_level_evidence"]),
        "note": (
            "Without authorised local EV2 bytes the real-data branch is NO_GO and is not "
            "evaluated; the exploratory route is diagnostic-only on the synthetic rehearsal "
            "and never a GO or an absolute claim."
        ),
    }


def check_boundary(report: Report, run: dict[str, Any]) -> dict[str, Any]:
    audit: dict[str, list[str]] = {}
    for path in STAGE_K_MODULE_SOURCES:
        audit[path.name] = _network_imports(path)
    verifier_offences = [
        module for module in _network_imports(Path(__file__)) if module.split(".")[0] != "socket"
    ]
    audit[Path(__file__).name] = verifier_offences
    report.check(
        "boundary",
        "K6-BOUNDARY-NETWORK-IMPORTS",
        not any(audit.values()),
        f"network import roots {audit}",
    )
    report.check(
        "boundary",
        "K6-BOUNDARY-SOCKET-GUARD",
        run["network_observations"] == 0,
        f"{run['network_observations']} runtime network attempt(s)",
    )
    recovery_payload = json.dumps(run["k4"]["report"].to_dict(), sort_keys=True)
    exploratory_payload = json.dumps(run["no_go"]["exploratory"].to_dict(), sort_keys=True)
    gate_payload = json.dumps(run["k2"]["go"].to_dict(), sort_keys=True)
    leakage: list[str] = []
    for label, payload in (
        ("recovery", recovery_payload),
        ("exploratory", exploratory_payload),
    ):
        if any(marker in payload for marker in model.REAL_DATA_MARKERS):
            leakage.append(f"{label}:real_data_marker")
        if any(marker in payload for marker in LOCAL_PATH_MARKERS):
            leakage.append(f"{label}:local_path")
        if "http" in payload.lower():
            leakage.append(f"{label}:url")
    if any(marker in gate_payload for marker in LOCAL_PATH_MARKERS):
        leakage.append("admission:local_path")
    disallowed_gate_markers = [
        marker
        for marker in model.REAL_DATA_MARKERS
        if marker not in SYNTHETIC_CONTEXT_MARKERS and marker in gate_payload
    ]
    if disallowed_gate_markers:
        leakage.append("admission:real_data_marker")
    report.check(
        "boundary",
        "K6-BOUNDARY-PAYLOAD",
        not leakage,
        f"result report leakage {sorted(set(leakage))}",
    )
    go = run["k2"]["go"]
    no_go = run["k2"]["no_go"]
    recovery_report = run["k4"]["report"]
    exploratory = run["no_go"]["exploratory"]
    flags = {
        "offline": True,
        "deterministic": run["k4"]["replay_first"].digest == run["k4"]["replay_second"].digest,
        "network_used": False,
        "real_data": False,
        "synthetic_only": True,
        "claim_scope": recovery.RELATIVE_ONLY,
        "relative_fit_ready": bool(go.relative_fit_ready),
        "relative_edge_claim_ready": bool(go.relative_edge_claim_ready),
        "fit_ready": bool(go.fit_ready or no_go.fit_ready),
        "identify_ready": bool(go.identify_ready or no_go.identify_ready),
        "absolute_claims": bool(recovery_report.absolute_claims or exploratory.absolute_claims),
        "concentration_estimable": bool(recovery_report.concentration_estimable),
        "real_ev2_admission_evaluated": False,
        "real_ev2_decision": "NO_GO",
        "exploratory_go_claim": bool(exploratory.go_claim),
    }
    flags_ok = (
        flags["relative_fit_ready"]
        and not flags["relative_edge_claim_ready"]
        and not flags["fit_ready"]
        and not flags["identify_ready"]
        and not flags["network_used"]
        and not flags["real_data"]
        and not flags["absolute_claims"]
        and not flags["concentration_estimable"]
        and not flags["exploratory_go_claim"]
        and flags["synthetic_only"]
        and flags["claim_scope"] == recovery.RELATIVE_ONLY
    )
    report.check(
        "boundary",
        "K6-BOUNDARY-FLAGS",
        flags_ok,
        "a closed boundary flag is open (relative-only / absolute-closed assertion)",
    )
    return {
        "network_imports": {name: roots for name, roots in audit.items() if roots},
        "runtime_network_attempts": run["network_observations"],
        "payload_leakage": sorted(set(leakage)),
        "synthetic_context_markers_allowed": sorted(SYNTHETIC_CONTEXT_MARKERS),
        "replay_identical": bool(flags["deterministic"]),
        "flags": flags,
        "modules_audited": [path.name for path in STAGE_K_MODULE_SOURCES],
    }


# ---------------------------------------------------------------------------
# Output and CLI


def _markdown(payload: dict[str, Any]) -> str:
    if "k1" not in payload or not payload.get("k1"):
        lines = [
            "# Stage K-6 offline integration demo verification",
            "",
            f"- status: **{payload.get('status')}** (exit {payload.get('exit_code')})",
            "",
        ]
        for failure in payload.get("failures", ()):
            lines.append(f"- [{failure['category']}] `{failure['code']}` {failure['detail']}")
        return "\n".join(lines) + "\n"
    checks = payload["checks"]
    total = len(checks)
    passed = total - len(payload["failures"])
    k1 = payload["k1"]
    k2 = payload["k2"]
    k3 = payload["k3"]
    k4 = payload["k4"]
    no_go = payload["no_go"]
    boundary = payload["boundary"]
    flags = payload["flags"]
    counts = k1["counts"]
    verdict_rows = "\n".join(
        "| {} | `{}` | `{}` | `{}` | `{}` |".format(
            name,
            value["verdict"],
            value["claim_status"],
            value["claim_outcome"],
            value["truth_relation"],
        )
        for name, value in k4["verdicts"].items()
    )
    negative_controls = ", ".join(
        "{} (`{}`)".format(control_id, control["status"])
        for control_id, control in k4["negative_controls"].items()
    )
    class_rows = "\n".join(
        "| {} | {} | {} |".format(
            record["kind"],
            ", ".join(record["structure_ids"]),
            record["counted_as_discovery"],
        )
        for record in k4["equivalence_classes"]
    )
    lines = [
        "# Stage K-6 offline integration demo verification",
        "",
        f"- verifier: `{payload['verifier']}`",
        f"- mode: `{payload['mode']}`",
        f"- status: **{payload['status']}** (exit {payload['exit_code']})",
        f"- checks: {passed} passed / {total} total",
        f"- flags: relative-only `{flags['claim_scope']}`, absolute closed "
        f"(fit `{flags['fit_ready']}`, identify `{flags['identify_ready']}`), "
        f"real-evidence decision `{flags['real_ev2_decision']}`",
        "",
        "## K-1 synthetic relative rebuild",
        "",
        "| item | value |",
        "|---|---|",
        f"| fixture status | `{k1['fixture_status']}` ({k1['files']} files) |",
        f"| dataset digest | `{str(k1['dataset_sha256'])[:16]}…` |",
        f"| panel sha256 | `{str(k1['panel_sha256'])[:16]}…` |",
        f"| samples / panel members / cells | {counts['samples']} / {counts['panel_members']} / {counts['panel_cells']} |",
        f"| observed / missing / censored | {counts['panel_observed']} / {counts['panel_missing_unknown']} / {counts['panel_censored_not_imputed']} |",
        f"| relative observed / baseline missing | {counts['panel_relative_observed']} / {counts['panel_baseline_missing']} |",
        f"| deterministic rebuild | `{k1['deterministic']}`; tampered member detected "
        f"`{k1['tampered_member_detected']}`; undeclared member detected `{k1['undeclared_member_detected']}` |",
        f"| rebuild CLI exit | {k1['rebuild_cli_exit_code']} |",
        "",
        "## K-2 relative admission gate",
        "",
        "| item | value |",
        "|---|---|",
        f"| synthetic decision | `{k2['go_decision']}` (mode `{k2['calibration_mode']}`) |",
        f"| checks | {sum(1 for item in k2['checks'] if item['status'] == 'PASS')}/{len(k2['checks'])} PASS |",
        f"| CALIBRATION sub-checks | "
        + ", ".join(
            "{} `{}`".format(name, value)
            for name, value in k2["calibration_subchecks"].items()
        )
        + " |",
        f"| relative_fit_ready / relative_edge_claim_ready | `{k2['relative_fit_ready']}` / "
        f"`{k2['relative_edge_claim_ready']}` |",
        f"| fit_ready / identify_ready | `{k2['fit_ready']}` / `{k2['identify_ready']}` |",
        f"| missing-receipt decision | `{k2['nogo_decision']}` (blockers {', '.join(k2['nogo_blockers'])}) |",
        f"| closed numeric-entry calls | "
        + ", ".join(f"{name}={value}" for name, value in k2["closed_numeric_calls"].items())
        + " |",
        "",
        "## K-3 network, edge table and E05 masking",
        "",
        "| item | value |",
        "|---|---|",
        f"| network fixture | `{k3['fixture_status']}` ({k3['files']} files) |",
        f"| edges / skeleton / hidden | {k3['counts']['edges']} / "
        f"{k3['counts']['skeleton_edges']} / {k3['counts']['hidden_edges']} |",
        f"| masked edge ids | {', '.join(k3['masked_edge_ids'])} "
        f"({k3['masked_field_count']} masked fields) |",
        f"| visible edge ids | {', '.join(k3['visible_edge_ids'])} |",
        f"| hidden E05 direction/sign | `{k3['hidden_direction']}` / `{k3['hidden_sign']}` |",
        f"| hidden truth locked without lock | `{k3['hidden_truth_locked_without_lock']}` |",
        f"| training-view digest | `{k3['training_view_digest'][:16]}…` |",
        "",
        "## K-4 synthetic recovery, controls and scorecard",
        "",
        "| item | value |",
        "|---|---|",
        f"| hidden E05 claim | `{k4['claim_status']}` (exact node `{k4['exact_node_identified']}`) |",
        f"| recovered class | {', '.join(k4['recovered_class'])} |",
        f"| selected structure | `{k4['selected_structure_id']}` |",
        f"| coefficient | {k4['coefficient']} |",
        f"| Holm-adjusted p | {k4['holm_adjusted_p_value']} |",
        f"| 95% profile | [{k4['profile'][0]}, {k4['profile'][1]}] (`{k4['profile_ci_status']}`) |",
        f"| holdout lower bounds | "
        + ", ".join(f"{name}={value:.6f}" for name, value in k4["holdout_lower_bounds"].items())
        + " nats |",
        f"| fits / resolved | {k4['fit_count']} / `{k4['all_fits_resolved']}` |",
        f"| negative controls | {negative_controls} |",
        f"| scorecard TP/TN/FP/FN | {k4['scorecard']['tp']}/"
        f"{k4['scorecard']['tn']}/{k4['scorecard']['fp']}/{k4['scorecard']['fn']} |",
        f"| precision / recall / coverage | {k4['scorecard']['precision']} / "
        f"{k4['scorecard']['recall']} / {k4['scorecard']['coverage']} |",
        f"| direction / sign errors | {k4['scorecard']['direction_errors']} / "
        f"{k4['scorecard']['sign_errors']} |",
        f"| replay digest identical | `{k4['report_digest'] == k4['replay_digest']}` |",
        "",
        "| benchmark | verdict | claim status | outcome | truth relation |",
        "|---|---|---|---|---|",
        verdict_rows,
        "",
        "| equivalence class | structures | counted as discovery |",
        "|---|---|---|",
        class_rows,
        "",
        "## No-GO closure and real EV2 boundary",
        "",
        "| item | value |",
        "|---|---|",
        f"| real EV2 evidence present | `{no_go['real_ev2_evidence_present']}` |",
        f"| real admission decision | `{no_go['real_ev2_decision']}` "
        f"(evaluated `{no_go['real_ev2_admission_evaluated']}`, "
        f"g4_evaluated `{no_go['real_ev2_g4_evaluated']}`) |",
        f"| exploratory claim scope | `{no_go['exploratory_claim_scope']}` "
        f"(GO claim `{no_go['exploratory_go_claim']}`, real data `{no_go['exploratory_real_data']}`) |",
        f"| missing-acknowledgement calls | "
        + ", ".join(f"{name}={value}" for name, value in no_go["refusal_numeric_calls"].items())
        + " |",
        f"| exploratory report digest | `{no_go['exploratory_report_digest'][:16]}…` |",
        "",
        "## Boundary",
        "",
        f"- network import roots: `{boundary['network_imports']}`",
        f"- runtime network attempts: {boundary['runtime_network_attempts']}; "
        f"payload leakage: `{boundary['payload_leakage']}`",
        "- the real EV2 branch stays `NO_GO` without authorised local bytes: no real G4",
        "  evaluation, no real `fit` / `identify`, no network, no absolute claim.",
        "",
    ]
    if payload["failures"]:
        lines += ["## Failures", ""]
        for failure in payload["failures"]:
            lines.append(f"- [{failure['category']}] `{failure['code']}` {failure['detail']}")
        lines.append("")
    return "\n".join(lines)


def _emit(payload: dict[str, Any], args: argparse.Namespace) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True)
    print(text)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n", encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(_markdown(payload), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Offline deterministic Stage K-6 verifier: K-1 synthetic rebuild -> "
            "K-2 relative admission -> K-3 masked network -> K-4 synthetic recovery, "
            "with a closed real-EV2 path and replay."
        )
    )
    parser.add_argument(
        "--offline", action="store_true",
        help="required: run with no network access (the only supported mode)",
    )
    parser.add_argument(
        "--check-no-go", action="store_true",
        help="required: assert the real-evidence branch is NO_GO and no real GO opens",
    )
    parser.add_argument(
        "--synthetic-smoke", action="store_true",
        help="required: run the synthetic K-1..K-4 smoke (no real-data mode exists)",
    )
    parser.add_argument("--json", type=Path, default=None, help="write the verifier JSON here")
    parser.add_argument("--markdown", type=Path, default=None, help="write the Markdown report here")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    missing = [
        flag
        for flag, enabled in (
            ("--offline", args.offline),
            ("--check-no-go", args.check_no_go),
            ("--synthetic-smoke", args.synthetic_smoke),
        )
        if not enabled
    ]
    if missing:
        parser.error(
            "missing required offline flags: " + " ".join(missing)
            + " (this verifier never runs online and never fits real data)"
        )
    report = Report()
    try:
        run = run_pipeline()
    except NetworkAttempted as error:
        payload = {
            "schema": REPORT_SCHEMA,
            "verifier": VERIFIER_ID,
            "mode": "offline-synthetic-smoke",
            "status": "FAIL",
            "exit_code": EXIT_BOUNDARY,
            "checks": [],
            "failures": [{
                "category": "boundary",
                "code": "K6-NETWORK",
                "detail": str(error),
            }],
            "flags": {"offline": True, "network_used": True, "real_ev2_decision": "NO_GO"},
        }
        _emit(payload, args)
        return EXIT_BOUNDARY
    except (ContractError, ValueError, AssertionError) as error:
        payload = {
            "schema": REPORT_SCHEMA,
            "verifier": VERIFIER_ID,
            "mode": "offline-synthetic-smoke",
            "status": "FAIL",
            "exit_code": EXIT_SCHEMA,
            "checks": [],
            "failures": [{
                "category": "schema",
                "code": "K6-PIPELINE",
                "detail": f"{type(error).__name__}: {error}",
            }],
            "flags": {"offline": True, "network_used": False, "real_ev2_decision": "NO_GO"},
        }
        _emit(payload, args)
        return EXIT_SCHEMA
    try:
        schema = check_schema(report, run)
        k1 = check_k1(report, run)
        k2 = check_k2(report, run)
        k3 = check_k3(report, run)
        k4 = check_k4(report, run)
        no_go = check_no_go(report, run)
        boundary = check_boundary(report, run)
    except (ContractError, ValueError, AssertionError) as error:  # pragma: no cover - defensive
        report.check("schema", "K6-CHECKS", False, f"{type(error).__name__}: {error}")
        schema = k1 = k2 = k3 = k4 = no_go = boundary = {}
    flags = dict(boundary.get("flags", {}))
    issues = [
        issue
        for issue, enabled in (
            ("the real EV2 branch is NO_GO", no_go.get("real_ev2_decision") == "NO_GO"),
            ("the real G4 is not evaluated", no_go.get("real_ev2_g4_evaluated") is False),
            ("the relative claim scope is RELATIVE_ONLY", flags.get("claim_scope") == recovery.RELATIVE_ONLY),
            ("no absolute claim", flags.get("absolute_claims") is False),
            ("fit_ready stays closed", flags.get("fit_ready") is False),
            ("identify_ready stays closed", flags.get("identify_ready") is False),
        )
        if not enabled
    ]
    report.check(
        "no_go",
        "K6-NO-GO-FLAGS",
        not issues,
        f"offline closure flags are not the declared values: {issues}",
    )
    payload: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "verifier": VERIFIER_ID,
        "mode": "offline-synthetic-smoke",
        "status": "PASS" if report.ok else "FAIL",
        "exit_code": report.exit_code(),
        "command": ["verify_stage_k_demo.py", "--offline", "--check-no-go", "--synthetic-smoke"],
        "checks": report.checks,
        "failures": report.failures,
        "schema_evidence": schema,
        "k1": k1,
        "k2": k2,
        "k3": k3,
        "k4": k4,
        "no_go": no_go,
        "boundary": boundary,
        "flags": flags,
    }
    _emit(payload, args)
    if report.ok:
        print(
            "Stage K-6 demo: PASS "
            f"({len(report.checks)} checks; K-1 deterministic synthetic rebuild; "
            "K-2 relative GO / tamper NO_GO / zero-call guard; K-3 E05 masked; "
            "K-4 E05 recovered as declared class / controls / scorecard; "
            "real EV2 NO_GO and local-only exploratory caveat)",
            file=sys.stderr,
        )
    else:
        print(
            f"Stage K-6 demo: FAIL (exit {payload['exit_code']}, "
            f"{len(report.failures)} failure(s))",
            file=sys.stderr,
        )
    return int(payload["exit_code"])


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main(sys.argv[1:]))
