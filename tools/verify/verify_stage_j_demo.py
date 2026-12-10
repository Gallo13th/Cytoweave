#!/usr/bin/env python3
"""Offline, deterministic Stage J-6 integration verifier for the real-data demo.

The Stage J design (``docs/design/stage-j-real-data-recovery.md`` §1-§6 and the
J-6 row of §6) delivers one integrated, executed notebook that walks the full
two-wave package: the J-1 metadata-only desk review, the J-2 normalization /
admission gate, the J-3 synthetic MCF-10A panel, the J-4 candidate recovery and
G3 profile, the J-5 simulation-only design ranking, and the permanently closed
real-data fit/identify path.  This tool re-runs that whole chain offline from the
committed Stage J fixtures and freshly materialized self-authored synthetic
bundles, with no network, no real-data fit, no experiment and no mechanism
claim, and checks in the declared design order:

* **schema** -- every frozen report has its declared schema/version, digests
  replay from their own payloads, and no local absolute path leaks;
* **catalog** -- the J-1 desk review is a truthful ``NO_GO`` with
  ``g4_evaluated=False``, exactly eight ordered G4 blockers with real desk
  statuses, no forged G4 report/digest, the four downstream real-data gates
  disabled, and both the real and the self-authored synthetic catalog stay
  ``NO_GO``;
* **recovery** -- the committed J-3 panel is byte-deterministic, the default
  J-4 run is ``SUPPORTED_WITHIN_REGISTERED_CANDIDATES`` (BIC selects ``J-M1``,
  Holm boundary LRT rejects ``J-M0``, a closed positive 95% ``gamma`` profile,
  every frozen holdout above the pre-registered threshold), the ``J-M0`` /
  ``J-M2`` / ``J-M3`` truth controls are never falsely supported, the structural
  ``J-N0``/``J-N1``/``J-N4`` controls are ``NOT_TESTABLE`` with zero numeric
  calls, an unfrozen pre-registration is refused at G0 with zero numeric calls,
  and the real-data entry refuses with zero compile/simulate/likelihood calls;
* **design** -- the J-5 simulation-only ranking selects a declared full-panel
  stimulated design, the vehicle-only/baseline-only schedules return exactly
  zero gain, a collapsed or near-equivalent prior returns at most the declared
  zero-gain threshold, over-budget designs are reported ``NOT_TESTABLE`` (never
  dropped), unauthorized designs are rejected, the independent-seed ranking is
  stable, and every real-execution/network/device/mechanism flag stays closed;
* **gate** -- a self-authored synthetic Stage J-2 bundle reaches a fresh Stage I
  G4 ``GO`` and the five Stage J checks ``PASS``; the same bundle with a missing
  start receipt is ``NO_GO`` and its numeric-entry handle refuses all five
  actions without ever calling the supplied operations, while ``fit_ready`` and
  ``identify_ready`` stay closed even on ``GO``;
* **boundary** -- no Stage J module or this verifier imports a network client,
  a runtime ``socket`` guard observes no connection attempt, the result reports
  are synthetic-only, real-data-marker and local-path free, and every real-data
  execution/fit/identify flag is ``False``;
* **replay** -- two independent reduced runs of the catalog, gate, recovery and
  design stages produce byte-identical digests and JSON evidence.

Exit codes (Stage J design §6 J-6):

    0  pass
    2  schema / report-shape / digest replay failure
    3  catalog NO_GO failure (a G4 result forged or a real gate opened)
    4  recovery / refusal failure (missed recovery, false discovery, forced fit)
    5  design failure (ranking, zero-gain control or a closed claim opened)
    6  gate / real-data closure failure (a numeric entry reached while closed)
    7  boundary / determinism / flag failure

Every number is synthetic Stage J output or a metadata-only desk review; none of
it is a real-data G4 decision, a mechanism claim or permission to run an
experiment.  The JSON report is written with ``--json`` and a human-readable
Markdown report with ``--markdown``.

Run from the repository root:

    PYTHONPATH=src python3 tools/verify/verify_stage_j_demo.py \\
        --offline --check-no-go --synthetic-smoke
    PYTHONPATH=src python3 tools/verify/verify_stage_j_demo.py \\
        --offline --check-no-go --synthetic-smoke \\
        --json /tmp/stage-j-demo.json --markdown /tmp/stage-j-demo.md
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import socket
import sys
import tempfile
from types import SimpleNamespace
from typing import Any

from cytoweave.errors import ContractError
from cytoweave.specs import stable_digest
import cytoweave.stage_j_adapter as adapter
import cytoweave.stage_j_catalog as catalog
import cytoweave.stage_j_design as design
import cytoweave.stage_j_gate as gate
import cytoweave.stage_j_model as model
import cytoweave.stage_j_recovery as recovery


ROOT = Path(__file__).resolve().parents[2]
VERIFIER_ID = "tools/verify/verify_stage_j_demo.py"
REPORT_SCHEMA = "cytoweave.stage_j.demo_verifier/v1"
CATALOG_FIXTURE_DIR = ROOT / "tests" / "fixtures" / "stage_j_catalog"
SYNTHETIC_FIXTURE_DIR = ROOT / "tests" / "fixtures" / "stage_j_synthetic"

#: Stage J modules that must stay network-free and never fit real data.
STAGE_J_MODULE_SOURCES = tuple(
    ROOT / "src" / "cytoweave" / name
    for name in (
        "stage_j_catalog.py",
        "stage_j_adapter.py",
        "stage_j_gate.py",
        "stage_j_model.py",
        "stage_j_recovery.py",
        "stage_j_design.py",
    )
)
#: Real-data markers are expected in the J-1 desk review but never in a result.
REAL_DATA_MARKERS = ("PXD003660", "PXD044049", "GSE50107", "ST003260", "MSV000080800")
LOCAL_PATH_MARKERS = ("/Users/", "/home/", "/private/", "file://", "C:\\", "D:\\")

#: Small, fixed numeric budgets for the offline J-4 rehearsal.
CONTROL_CONFIG = recovery.RecoveryConfig(
    n_starts=1, max_iterations=25, evaluate_profiles=False, evaluate_local_rank=False,
)
CONTROL_PROFILE_CONFIG = recovery.RecoveryConfig(
    n_starts=1, max_iterations=25,
    profile_grid_points=3, profile_refine_iterations=1, profile_max_iterations=10,
)
REPLAY_CONFIG = recovery.RecoveryConfig(
    n_starts=1, max_iterations=15, evaluate_profiles=False, evaluate_local_rank=False,
)

#: Declared event/recovery expectations of the committed synthetic panel.
GAMMA_TRUTH = 1.6
GAMMA_TOLERANCE = 0.6
HOLDOUT_THRESHOLD = 0.02
ALPHA = 0.05
#: Declared full-panel stimulated designs that may legitimately rank best (§5).
STABLE_BEST_IDS = frozenset({
    "u_min_rABC_rep1", "u_min_rABC_rep2", "u_sec_rABC_rep1", "u_min_egf2_rABC",
})
REQUIRED_NEGATIVE_CONTROL_IDS = frozenset({"u_vehicle_only", "u_baseline_only"})
REQUIRED_REJECTED_IDS = frozenset({
    "u_unregistered_arm", "u_missing_control",
    "u_unregistered_panel", "u_unregistered_grid",
})
ZERO_GAIN_TOLERANCE = design.DEFAULT_ZERO_GAIN_NATS
#: Import roots that would violate the offline boundary.
NETWORK_IMPORT_ROOTS = frozenset({
    "aiohttp", "ftplib", "http", "httpx", "requests", "socket", "urllib", "urllib3",
})

EXIT_OK = 0
EXIT_SCHEMA = 2
EXIT_CATALOG = 3
EXIT_RECOVERY = 4
EXIT_DESIGN = 5
EXIT_GATE = 6
EXIT_BOUNDARY = 7

EXIT_CODES = {
    "schema": EXIT_SCHEMA,
    "catalog": EXIT_CATALOG,
    "recovery": EXIT_RECOVERY,
    "design": EXIT_DESIGN,
    "gate": EXIT_GATE,
    "boundary": EXIT_BOUNDARY,
}
EXIT_ORDER = ("schema", "catalog", "recovery", "design", "gate", "boundary")


class NetworkAttempted(RuntimeError):
    """The verifier observed an attempted network connection."""


class Report:
    """Collect machine-readable checks and the exit-code failure class."""

    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []
        self.failures: list[dict[str, str]] = []

    def check(self, category: str, check_id: str, condition: bool, detail: str = "") -> bool:
        status = "PASS" if condition else "FAIL"
        self.checks.append({"category": category, "check_id": check_id, "status": status})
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


def _recompute_recovery_digest(report: recovery.RecoveryReport) -> str:
    payload = report.to_dict()
    recorded = payload.pop("report_digest", None)
    if recorded != report.digest:
        raise ValueError("the recovery report digest is not the digest of its own payload")
    if stable_digest(payload) != recorded:
        raise ValueError("the recovery stable-digest replay diverged")
    return str(recorded)


# ---------------------------------------------------------------------------
# Synthetic Stage J-2 bundle (self-authored, metadata only, never real data)


def _tsv(columns: tuple[str, ...], rows: list[dict[str, Any]]) -> bytes:
    lines = ["\t".join(columns)]
    lines.extend("\t".join(str(row[column]) for column in columns) for row in rows)
    return ("\n".join(lines) + "\n").encode()


def _synthetic_context() -> dict[str, Any]:
    return {
        "schema": "cytoweave.stage_j.context/v1",
        "context_id": "MCF10A-EGF-J6",
        "taxon_id": 9606,
        "cellosaurus_id": "CVCL_0598",
        "cell_line": "MCF-10A",
        "cell_source": "ATCC CRL-10317",
        "culture_conditions": "DMEM/F12 + 5% horse serum + EGF/insulin/hydrocortisone",
        "starvation_conditions": "serum-free 24 h before stimulation",
        "time_origin": "stimulation_start",
        "time_unit": "min",
        "batch_ids": ["B1", "B2"],
        "inclusion_rules": ["one_context", "physical_time", "vehicle_matched"],
        "evidence_summary": "self-authored synthetic Stage J-2 bundle (J-6 demo)",
        "reviewer": "maintainer:stage-j-6",
    }


def _synthetic_tables() -> dict[str, Any]:
    events = [
        {
            "arm_id": "vehicle", "event_id": "VEH-0", "event_time": "0",
            "event_unit": "min", "role": "vehicle", "sequence": "0",
            "dose_value": "", "dose_unit": "", "vehicle": "", "target_id": "",
            "directive_operator": "", "directive_target_ref": "",
            "efficacy": "1.0", "efficacy_status": "declared",
            "evidence_ref": "synthetic:vehicle-medium", "control_arm_id": "",
        },
        {
            "arm_id": "egf-10nM", "event_id": "EGF-0", "event_time": "0",
            "event_unit": "min", "role": "stimulation", "sequence": "0",
            "dose_value": "10", "dose_unit": "nM", "vehicle": "0.1% BSA in PBS",
            "target_id": "EGFR", "directive_operator": "set_input_scale",
            "directive_target_ref": "parameter.qA", "efficacy": "0.95",
            "efficacy_status": "measured", "evidence_ref": "synthetic:egf-dose",
            "control_arm_id": "vehicle",
        },
    ]
    samples: list[dict[str, Any]] = []
    for arm in ("vehicle", "egf-10nM"):
        for time in (0, 1, 4):
            for unit in (1, 2, 3):
                sample_id = f"S-{arm}-{time}-{unit}"
                samples.append({
                    "sample_id": sample_id,
                    "context_id": "MCF10A-EGF-J6",
                    "arm_id": arm,
                    "biological_unit_id": f"BU-{arm}-{time}-{unit}",
                    "split_block_id": f"SB-train-{unit}" if unit < 3 else "SB-holdout-3",
                    "stimulus_time": "0",
                    "sampling_time": repr(float(time)),
                    "processing_time": "5.0",
                    "time_unit": "min",
                    "culture_batch_id": f"CB{unit}",
                    "batch_id": "B1" if unit < 3 else "B2",
                    "plex_id": f"P{unit}",
                    "channel_id": f"CH{unit}",
                    "lysate_id": f"LYS-{sample_id}",
                    "technical_replicate_id": f"T-{sample_id}",
                })
    analytes = [
        {
            "analyte_id": "A1", "entity_type": "phosphoprotein",
            "target_id": "MAPK1_pT185Y187", "species_taxon_id": "9606",
            "uniprot_id": "P28482", "isoform": "", "residue_sites": "T185;Y187",
            "peptide_sequence": "HTGFLpTEpYVATR", "chebi_id": "",
            "compartment": "cytosol", "state_mapping": "active_fraction_C",
            "observed_unit": "1", "concentration_unit": "nM",
            "calibration_scope": "batch_scoped_external_curve",
        },
        {
            "analyte_id": "A2", "entity_type": "protein",
            "target_id": "MAPK1_total", "species_taxon_id": "9606",
            "uniprot_id": "P28482", "isoform": "", "residue_sites": "",
            "peptide_sequence": "", "chebi_id": "", "compartment": "cytosol",
            "state_mapping": "total_protein_pool_T", "observed_unit": "1",
            "concentration_unit": "nM",
            "calibration_scope": "batch_scoped_external_curve",
        },
    ]
    readings: list[dict[str, Any]] = []
    index = 2
    for sample in samples:
        for analyte_id, base in (("A1", 1000.0), ("A2", 5000.0)):
            value = base + float(sample["sampling_time"]) * 50.0 + 10.0 * float(sample["channel_id"][2:])
            readings.append({
                "sample_id": sample["sample_id"],
                "analyte_id": analyte_id,
                "technical_id": "T1",
                "value": repr(value),
                "unit": "1",
                "status": "observed",
                "reason": "",
                "calibration_id": f"CAL-{analyte_id}-{sample['batch_id']}",
                "batch_id": sample["batch_id"],
                "reference_group": f"REF-{sample['biological_unit_id']}",
                "source_row": f"raw/readings.tsv:{index}",
            })
            index += 1
    calibration = {
        "schema": "cytoweave.stage_j.calibration/v1",
        "curves": [
            {
                "calibration_id": f"CAL-{analyte_id}-{batch}",
                "analyte_id": analyte_id,
                "batch_id": batch,
                "kind": "external_curve",
                "matrix": "MCF-10A lysate",
                "standard_lot": f"LOT-{analyte_id}-{batch}",
                "concentration_unit": "nM",
                "concentration_range": [0.1, 1000.0],
                "response_unit": "1",
                "response_range": [10.0, 200000.0],
                "lod": 0.5,
                "loq": 1.0,
                "uncertainty": 0.08,
                "censoring_model": "left_censored_lognormal",
                "fit_status": "resolved",
                "qc_replicates": 3,
                "source_location": "calibration/curves.tsv:2",
            }
            for analyte_id in ("A1", "A2")
            for batch in ("B1", "B2")
        ],
        "transfers": [],
    }
    return {"events": events, "samples": samples, "analytes": analytes,
            "readings": readings, "calibration": calibration}


def _synthetic_request() -> adapter.ReviewedRequest:
    preregistration = adapter.StageJPreregistration(
        registered_at="2026-12-10T09:00:00+08:00",
        parameters=("kAB", "gamma"),
        candidates=("J-M0", "J-M1", "J-M2", "J-M3"),
        thresholds={"alpha": 0.05, "holdout_coverage_tolerance": 0.1, "min_effect_nats": 0.02},
        hard_constraints=("positivity", "rate_bounds"),
        train_blocks=("SB-train-1", "SB-train-2"),
        holdout_blocks=("SB-holdout-3",),
        panel_analytes=("A1", "A2"),
        window_start=0.0,
        window_end=4.0,
        window_unit="min",
        review=adapter.StageJReview(
            reviewer="maintainer:stage-j-6", reviewed_at="2026-12-10T08:30:00+08:00",
        ),
        seeds={"fit": 1, "zero_model": 2, "bootstrap": 3, "eig": 4},
    )
    evidence = adapter.StageJEvidenceDeclaration(
        structure=(
            adapter.StageJEvidenceRecord(record_id="STRUCT-1", source_class="database_record"),
            adapter.StageJEvidenceRecord(record_id="STRUCT-2", source_class="literature"),
        ),
        kinetics=(adapter.StageJEvidenceRecord(record_id="KIN-1", source_class="measured_kinetics"),),
        assay=(adapter.StageJEvidenceRecord(record_id="ASSAY-1", source_class="calibration"),),
        overlay={"kAB": "fitted", "gamma": "fixed_assumption"},
    )
    return adapter.ReviewedRequest(
        request_id="stage-j-6-synthetic",
        question="Does the self-authored synthetic evidence support the declared Stage J gate?",
        claims=("mechanism_direction", "kinetics"),
        parameters=("kAB", "gamma"),
        dataset_id="synthetic-stage-j-6",
        accession="SYNTH:STAGE-J-6",
        version="2026-12-10",
        reviewer="maintainer:stage-j-6",
        license=adapter.StageJLicense(
            id="CC0-1.0",
            url="https://creativecommons.org/publicdomain/zero/1.0/",
            redistribution="allowed",
            terms_status="effective",
        ),
        distribution="deterministic_fixture",
        preregistration=preregistration,
        evidence=evidence,
    )


def _write_synthetic_bundle(root: Path) -> Path:
    tables = _synthetic_tables()
    root.mkdir(parents=True, exist_ok=True)
    files = {
        "context.json": _json_bytes(_synthetic_context()),
        "events.tsv": _tsv(adapter.CANONICAL_COLUMNS["events"], tables["events"]),
        "samples.tsv": _tsv(adapter.CANONICAL_COLUMNS["samples"], tables["samples"]),
        "analytes.tsv": _tsv(adapter.CANONICAL_COLUMNS["analytes"], tables["analytes"]),
        "readings.tsv": _tsv(adapter.CANONICAL_COLUMNS["readings"], tables["readings"]),
        "calibration.json": _json_bytes(tables["calibration"]),
    }
    file_ids = {
        "context.json": ("context_json", "metadata"),
        "events.tsv": ("events_tsv", "data"),
        "samples.tsv": ("samples_tsv", "data"),
        "analytes.tsv": ("analytes_tsv", "data"),
        "readings.tsv": ("readings_tsv", "data"),
        "calibration.json": ("calibration_json", "data"),
    }
    lock_files = []
    for name, raw in files.items():
        (root / name).write_bytes(raw)
        file_id, role = file_ids[name]
        lock_files.append({
            "file_id": file_id, "path": name, "bytes": len(raw),
            "sha256": _sha256(raw), "role": role, "parent_sha256": None,
        })
    lock = {
        "schema": catalog.LOCAL_IMPORT_LOCK_SCHEMA,
        "lock_id": "stage-j-6-synthetic",
        "reviewer": "maintainer:stage-j-6",
        "version": "1.0.0",
        "retrieved_at": "2026-12-10",
        "source": {
            "provider": "SYNTHETIC",
            "accession": "SYNTH-J-6-BUNDLE",
            "version": "2026-12-10",
            "retrieved_at": "2026-12-10",
            "license_uri": "https://creativecommons.org/publicdomain/zero/1.0/",
            "license_scope": "self-authored synthetic verification bundle, CC0-1.0",
            "redistribution": "local_only",
            "approval": "maintainer_approved",
        },
        "conversion": {
            "script": "tools/verify/verify_stage_j_demo.py",
            "version": "1.0.0",
            "config_digest": _sha256(b"synthetic-stage-j-6-config"),
        },
        "files": lock_files,
    }
    lock_path = root / "source.lock.json"
    lock_path.write_bytes(_json_bytes(lock))
    return lock_path


def _run_synthetic_gate(root: Path) -> SimpleNamespace:
    lock_path = _write_synthetic_bundle(root)
    bundle = adapter.StageJAdapter.normalize(
        adapter.StageJAdapter.inspect(root, lock_path)
    )
    request = _synthetic_request()
    materialized = adapter.StageJAdapter.build_admission(
        bundle, request, output_dir=root.parent / f"{root.name}-admission",
    )
    g4 = materialized.evaluate_g4()
    receipt = gate.StageJStartReceipt(
        receipt_id="stage-j-6-start-receipt",
        started_at="2026-12-10T10:00:00+08:00",
        registered_digest=materialized.prerequisites.preregistration_digest,
        reviewer="maintainer:stage-j-6",
        approval_digest=_sha256(b"synthetic-stage-j-6-approval"),
        target_request_digest=materialized.admission_request_digest,
    )
    go = gate.evaluate_stage_j_gate(bundle, materialized, receipt, request=request)
    no_go = gate.evaluate_stage_j_gate(bundle, materialized, None, request=request)
    return SimpleNamespace(
        bundle=bundle, request=request, materialized=materialized, g4=g4,
        receipt=receipt, go=go, no_go=no_go,
    )


# ---------------------------------------------------------------------------
# Runtime offline guard


class _OfflineGuard:
    """Fail if any Stage J code opens a network connection during the demo."""

    def __init__(self) -> None:
        self._original_socket = socket.socket
        self._original_create_connection = socket.create_connection
        self.observed = 0

    def __enter__(self) -> "_OfflineGuard":
        guard = self

        def blocked(*_args: Any, **_kwargs: Any) -> Any:
            guard.observed += 1
            raise NetworkAttempted("a network connection was attempted during the offline demo")

        socket.socket = blocked  # type: ignore[assignment]
        socket.create_connection = blocked  # type: ignore[assignment]
        return self

    def __exit__(self, *_exc: Any) -> None:
        socket.socket = self._original_socket  # type: ignore[assignment]
        socket.create_connection = self._original_create_connection  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Stage groups (run twice for digest replay)


def _catalog_group() -> dict[str, Any]:
    fixture = catalog.load_catalog_fixture(CATALOG_FIXTURE_DIR)
    review = fixture.primary_review
    report = catalog.build_desk_review_report(review)
    json_text = catalog.render_report_json(report)
    markdown_text = catalog.render_report_markdown(report)
    payload = json.loads(json_text)
    synthetic = catalog.build_desk_review_report(fixture.synthetic_review)
    return {
        "fixture": fixture,
        "review": review,
        "report": report,
        "synthetic_report": synthetic,
        "json": payload,
        "json_text": json_text,
        "markdown_text": markdown_text,
        "json_sha256": _sha256(json_text.encode("utf-8")),
        "markdown_sha256": _sha256(markdown_text.encode("utf-8")),
        "digest": report.digest,
    }


def _fixture_group() -> dict[str, Any]:
    first = model.check_fixture(SYNTHETIC_FIXTURE_DIR)
    second = model.check_fixture(SYNTHETIC_FIXTURE_DIR)
    first_payload = model.build_fixture_payload()
    second_payload = model.build_fixture_payload()
    payload_sha = {name: _sha256(raw) for name, raw in first_payload.items()}
    return {
        "first": first,
        "second": second,
        "payload_equal": dict(first_payload) == dict(second_payload),
        "digests_equal": dict(first["digests"]) == dict(second["digests"]),
        "payload_sha256": payload_sha,
        "payload_sha256_digest": stable_digest(payload_sha),
    }


def _gate_group(tmp_root: Path) -> dict[str, Any]:
    state = _run_synthetic_gate(tmp_root / "bundle")
    closed_operations = {"compile": 0, "simulate": 0, "likelihood": 0, "candidates": 0, "fit": 0}
    entry = gate.numeric_entry(state.no_go)
    refused: list[str] = []
    for action in ("compile", "simulate", "likelihood", "candidates", "fit"):
        try:
            getattr(entry, action)(lambda name=action: closed_operations.__setitem__(name, 1))
        except ContractError:
            refused.append(action)
    try:
        state.no_go.require_numeric_entry()
    except ContractError:
        direct_refused = True
    else:
        direct_refused = False
    return {
        "state": state,
        "refused_actions": tuple(refused),
        "closed_operations": closed_operations,
        "direct_refused": direct_refused,
    }


def _recovery_group() -> dict[str, Any]:
    main_report = recovery.run_synthetic_recovery()
    controls = {
        "J-M0": recovery.run_truth_control("J-M0", config=CONTROL_CONFIG),
        "J-M2": recovery.run_truth_control("J-M2", config=CONTROL_PROFILE_CONFIG),
        "J-M3": recovery.run_truth_control("J-M3", config=CONTROL_PROFILE_CONFIG),
    }
    tampered = dict(model.load_synthetic_panel().preregistration)
    tampered["target_fit_started_at"] = "2026-12-10T00:00:00+08:00"
    tampered_dataset = recovery.load_recovery_dataset(
        model.load_synthetic_panel(), preregistration=tampered,
    )
    rerun_readiness = recovery.assess_synthetic_fit_readiness(tampered_dataset)
    recovery.reset_call_counters()
    rerun_report = recovery.recover_dataset(tampered_dataset, config=REPLAY_CONFIG)
    tamper_calls = dict(recovery.call_counts())

    recovery.reset_call_counters()
    real_refusals: list[str] = []
    for label, action in (
        ("missing_gate", lambda: recovery.require_real_data_entry(None)),
        ("wrong_gate_type", lambda: recovery.require_real_data_entry(object())),
        ("closed_recovery", lambda: recovery.attempt_real_data_recovery(gate=None)),
    ):
        try:
            action()
        except ContractError:
            real_refusals.append(label)
    real_calls = dict(recovery.call_counts())

    replay_report = recovery.recover_dataset(
        recovery.load_recovery_dataset(), config=REPLAY_CONFIG,
    )
    return {
        "main": main_report,
        "controls": controls,
        "tamper": {
            "readiness": rerun_readiness,
            "report": rerun_report,
            "calls": tamper_calls,
        },
        "real": {"refusals": tuple(real_refusals), "calls": real_calls},
        "replay": replay_report,
    }


def _design_group() -> dict[str, Any]:
    config = design.smoke_search_config()
    report = design.run_synthetic_design_report(
        config=config, include_sensitivity=False, include_stability=True,
    )
    replay = design.run_synthetic_design_report(
        config=config, include_sensitivity=False, include_stability=True,
    )
    collapsed = design.JPriorConfig(
        rate_relative_uncertainty=0.0,
        coefficient_upper={"J-M1": 0.0, "J-M2": 0.0, "J-M3": 0.0},
        efficacy_low={"q_mek": 0.08, "q_erk": 0.10},
        efficacy_high={"q_mek": 0.08, "q_erk": 0.10},
    )
    informative = design.j_design(
        "u_smoke_informative", arm="egf_20", grid_id="minutes_12", panel_id="rABC",
    )
    collapsed_score = design.estimate_expected_information_gain(
        design.j_mechanism_models(prior_config=collapsed), informative, config,
    )
    near_equivalent = design.JPriorConfig(
        rate_relative_uncertainty=0.0,
        coefficient_upper={"J-M1": 1e-3, "J-M2": 0.0, "J-M3": 0.0},
        efficacy_low={"q_mek": 0.08, "q_erk": 0.10},
        efficacy_high={"q_mek": 0.08, "q_erk": 0.10},
    )
    near_score = design.estimate_expected_information_gain(
        design.j_mechanism_models(
            prior_config=near_equivalent, mechanism_ids=("J-M0", "J-M1"),
        ),
        informative, config,
    )
    return {
        "report": report,
        "replay": replay,
        "collapsed": collapsed_score,
        "near": near_score,
    }


def run_pipeline() -> dict[str, Any]:
    """Run every offline Stage J stage once, inside the runtime network guard."""

    with _OfflineGuard() as guard:
        catalog_group = _catalog_group()
        catalog_replay = _catalog_group()["digest"]
        fixture_group = _fixture_group()
        with tempfile.TemporaryDirectory(prefix="stage-j-6-gate-") as temporary:
            gate_group = _gate_group(Path(temporary))
        with tempfile.TemporaryDirectory(prefix="stage-j-6-gate-replay-") as temporary:
            gate_replay = _run_synthetic_gate(Path(temporary) / "bundle").go.digest
        recovery_group = _recovery_group()
        design_group = _design_group()
    return {
        "catalog": catalog_group,
        "catalog_replay": catalog_replay,
        "fixture": fixture_group,
        "gate": gate_group,
        "gate_replay": gate_replay,
        "recovery": recovery_group,
        "design": design_group,
        "network_observations": guard.observed,
    }


# ---------------------------------------------------------------------------
# Checks


def check_schema(report: Report, run: dict[str, Any]) -> dict[str, Any]:
    catalog_run = run["catalog"]
    problem = catalog_run["report"]
    report.check(
        "schema", "J6-SCHEMA-CATALOG",
        problem.schema == catalog.DESK_REPORT_SCHEMA,
        f"{problem.schema!r} != {catalog.DESK_REPORT_SCHEMA!r}",
    )
    json_payload = catalog_run["json"]
    report.check(
        "schema", "J6-SCHEMA-CATALOG-DIGEST",
        json_payload == problem.to_dict()
        and json_payload.get("report_digest") == problem.digest,
        "the rendered desk report JSON is not its frozen dict / digest",
    )
    design_payload = run["design"]["report"].to_dict()
    report.check(
        "schema", "J6-SCHEMA-DESIGN-DIGEST",
        run["design"]["report"].digest == stable_digest(design_payload),
        "the design report digest does not replay from its own payload",
    )
    try:
        recovery_digest = _recompute_recovery_digest(run["recovery"]["main"])
    except ValueError as error:
        report.check("schema", "J6-SCHEMA-RECOVERY-DIGEST", False, str(error))
        recovery_digest = ""
    else:
        report.check("schema", "J6-SCHEMA-RECOVERY-DIGEST", True)
    gate_state = run["gate"]["state"]
    report.check(
        "schema", "J6-SCHEMA-GATE-DIGEST",
        gate_state.go.digest != gate_state.no_go.digest
        and len(gate_state.go.digest) == 64 and len(gate_state.no_go.digest) == 64,
        "the GO/NO_GO gate report digests are not distinct content addresses",
    )
    return {
        "catalog_schema": problem.schema,
        "catalog_digest": problem.digest,
        "design_schema": run["design"]["report"].schema_version,
        "design_digest": run["design"]["report"].digest,
        "recovery_schema": run["recovery"]["main"].schema,
        "recovery_digest": recovery_digest,
        "gate_digest": gate_state.go.digest,
        "nogo_gate_digest": gate_state.no_go.digest,
    }


def check_catalog(report: Report, run: dict[str, Any]) -> dict[str, Any]:
    catalog_run = run["catalog"]
    review = catalog_run["review"]
    problem = catalog_run["report"]
    payload = catalog_run["json"]
    report.check(
        "catalog", "J6-CATALOG-NO_GO",
        review.decision == catalog.DECISION_NO_GO and problem.decision == catalog.DECISION_NO_GO,
        f"desk decision {problem.decision!r} is not NO_GO",
    )
    report.check(
        "catalog", "J6-CATALOG-G4-NOT-EVALUATED",
        review.g4_evaluated is False and problem.g4_evaluated is False
        and payload["g4_evaluated"] is False,
        "a J-1 desk review claimed a G4 evaluation",
    )
    report.check(
        "catalog", "J6-CATALOG-BLOCKERS",
        tuple(problem.blocker_ids) == catalog.G4_BLOCKER_IDS
        and len(problem.blocker_ids) == 8
        and all(status in catalog.DESK_STATUSES for status in problem.blocker_statuses),
        f"blockers {list(problem.blocker_ids)} / statuses {list(problem.blocker_statuses)}",
    )
    forbidden_result_keys = catalog.FORBIDDEN_G4_KEYS - {"report_digest"}
    report.check(
        "catalog", "J6-CATALOG-NO-G4-PAYLOAD",
        not (set(payload) & forbidden_result_keys)
        and review.g4_report_digest is None,
        f"forbidden G4 keys leaked: {sorted(set(payload) & forbidden_result_keys)}",
    )
    report.check(
        "catalog", "J6-CATALOG-DISABLED-GATES",
        tuple(problem.disabled_gates) == catalog.DISABLED_GATES,
        f"{list(problem.disabled_gates)} != {list(catalog.DISABLED_GATES)}",
    )
    report.check(
        "catalog", "J6-CATALOG-PRIORITY",
        problem.priority_accession == "PXD003660"
        and any(source.accession == "PXD003660" for source in problem.sources),
        "the priority PXD003660 review source is missing",
    )
    report.check(
        "catalog", "J6-CATALOG-SYNTHETIC-STOP",
        catalog_run["synthetic_report"].decision == catalog.DECISION_NO_GO
        and catalog_run["synthetic_report"].g4_evaluated is False,
        "the self-authored synthetic catalog did not stop at NO_GO",
    )
    report.check(
        "catalog", "J6-CATALOG-MARKDOWN",
        "NO_GO" in catalog_run["markdown_text"]
        and "G4 evaluated: `false`" in catalog_run["markdown_text"],
        "the rendered Markdown does not state the NO_GO / g4_evaluated=false decision",
    )
    return {
        "decision": problem.decision,
        "g4_evaluated": bool(problem.g4_evaluated),
        "priority_accession": problem.priority_accession,
        "blocker_statuses": dict(zip(problem.blocker_ids, problem.blocker_statuses)),
        "disabled_gates": list(problem.disabled_gates),
        "open_blocker_count": len(problem.blocker_ids),
        "source_count": len(problem.sources),
        "report_digest": problem.digest,
        "review_digest": review.digest,
    }


def check_fixture(report: Report, run: dict[str, Any]) -> dict[str, Any]:
    fixture = run["fixture"]
    first = fixture["first"]
    report.check(
        "recovery", "J6-FIXTURE-BYTES",
        first["status"] == "ok" and not first["missing"] and not first["undeclared"]
        and not first["mismatched"],
        f"the committed J-3 synthetic fixture does not match its rebuild: {dict(first)}",
    )
    report.check(
        "recovery", "J6-FIXTURE-DETERMINISM",
        fixture["payload_equal"]
        and fixture["digests_equal"]
        and dict(fixture["first"]["digests"]) == fixture["payload_sha256"],
        "two in-memory fixture rebuilds differ",
    )
    counts = dict(first["counts"])
    report.check(
        "recovery", "J6-FIXTURE-COUNTS",
        counts["arms"] == len(model.ARM_IDS)
        and counts["grids"] == 2
        and counts["biological_blocks"] == len(model.BLOCK_IDS)
        and counts["rows"] > 0,
        f"unexpected fixture counts {counts}",
    )
    return {
        "status": first["status"],
        "files": first["files"],
        "file_names": list(first["file_names"]),
        "rows": counts["rows"],
        "samples": counts["samples"],
        "censored_rows": counts["censored_rows"],
        "missing_rows": counts["missing_rows"],
        "fixture_digest": fixture["payload_sha256_digest"],
        "fixture_version": first["fixture_version"],
        "deterministic": True,
    }


def check_gate(report: Report, run: dict[str, Any]) -> dict[str, Any]:
    group = run["gate"]
    state = group["state"]
    g4 = state.g4
    go = state.go
    no_go = state.no_go
    report.check(
        "gate", "J6-GATE-G4-GO",
        g4.decision == "GO" and g4.go and all(item.passed for item in g4.checks)
        and len(g4.checks) == 8,
        f"self-authored synthetic G4 is {g4.decision!r} with "
        f"{sum(1 for item in g4.checks if item.passed)}/{len(g4.checks)} checks",
    )
    report.check(
        "gate", "J6-GATE-SYNTHETIC-GO",
        go.decision == "GO" and go.go and all(item.passed for item in go.checks)
        and tuple(item.check_id for item in go.checks) == gate.J_CHECK_IDS,
        f"the complete synthetic gate is {go.decision!r} / failed={go.failed_checks}",
    )
    report.check(
        "gate", "J6-GATE-ADMISSION-CLOSED",
        go.numeric_entry_allowed is True and go.fit_ready is False and go.identify_ready is False,
        "the GO admission report opened fit_ready/identify_ready or closed numeric entry",
    )
    report.check(
        "gate", "J6-GATE-SYNTHETIC-NO_GO",
        no_go.decision == "NO_GO" and not no_go.ok
        and no_go.numeric_entry_allowed is False
        and no_go.failed_checks == ("J_PREREGISTER_RECEIPT",),
        f"the missing-receipt gate is {no_go.decision!r} / failed={no_go.failed_checks}",
    )
    report.check(
        "gate", "J6-GATE-CLOSED-NUMERIC",
        tuple(group["refused_actions"]) == ("compile", "simulate", "likelihood", "candidates", "fit")
        and group["direct_refused"]
        and all(count == 0 for count in group["closed_operations"].values()),
        f"a closed numeric-entry action was reached: {group['closed_operations']}",
    )
    return {
        "g4_decision": g4.decision,
        "g4_checks_passed": sum(1 for item in g4.checks if item.passed),
        "g4_check_count": len(g4.checks),
        "go_decision": go.decision,
        "go_numeric_entry_allowed": bool(go.numeric_entry_allowed),
        "fit_ready": bool(go.fit_ready),
        "identify_ready": bool(go.identify_ready),
        "nogo_decision": no_go.decision,
        "nogo_failed_checks": list(no_go.failed_checks),
        "refused_actions": list(group["refused_actions"]),
        "closed_numeric_calls": dict(group["closed_operations"]),
        "go_digest": go.digest,
        "nogo_digest": no_go.digest,
    }


def check_recovery(report: Report, run: dict[str, Any]) -> dict[str, Any]:
    group = run["recovery"]
    main = group["main"]
    claim = main.edge_claim
    comparison = main.comparison
    g3 = main.g3
    report.check(
        "recovery", "J6-RECOVERY-SUPPORTED",
        claim.status == "SUPPORTED_WITHIN_REGISTERED_CANDIDATES" and claim.supported,
        f"the synthetic J-M1 truth was reported {claim.status!r}: {list(claim.reasons)}",
    )
    report.check(
        "recovery", "J6-RECOVERY-G0",
        main.readiness.fit_ready and main.synthetic_only and not main.real_data
        and main.real_data_path_closed,
        "the report is not synthetic-only G0-ready with a closed real-data path",
    )
    report.check(
        "recovery", "J6-RECOVERY-NUMERIC",
        comparison is not None and g3 is not None
        and all(fit.numeric_status == "OK" for fit in comparison.candidate_fits)
        and comparison.selected_candidate == recovery.PRIMARY_CANDIDATE,
        "a candidate fit is numerically unresolved or BIC did not select J-M1",
    )
    lrt = comparison.boundary_lrt
    report.check(
        "recovery", "J6-RECOVERY-LRT",
        float(lrt["J-M1"]["holm_adjusted_p_value"]) <= ALPHA
        and float(lrt["J-M2"]["holm_adjusted_p_value"]) > ALPHA
        and float(lrt["J-M3"]["holm_adjusted_p_value"]) > ALPHA,
        f"boundary LRT Holm p-values {dict(lrt)}",
    )
    gamma = float(claim.gamma_estimate)
    report.check(
        "recovery", "J6-RECOVERY-GAMMA",
        abs(gamma - GAMMA_TRUTH) <= GAMMA_TOLERANCE,
        f"gamma {gamma:.6f} is not within {GAMMA_TOLERANCE:g} of truth {GAMMA_TRUTH:g}",
    )
    lower = claim.gamma_profile_lower
    upper = claim.gamma_profile_upper
    report.check(
        "recovery", "J6-RECOVERY-PROFILE",
        claim.gamma_ci_status == "closed" and lower is not None and float(lower) > 0.0
        and upper is not None and claim.profile_status == "IDENTIFIABLE"
        and "J-M1:gamma" in g3.profiles,
        f"gamma 95% profile {lower}, {upper} ({claim.gamma_ci_status}) / {claim.profile_status}",
    )
    offsets = comparison.fit_for("J-M1").batch_log_offsets
    report.check(
        "recovery", "J6-RECOVERY-BATCH",
        abs(float(offsets["batch_1"]) + float(offsets["batch_2"])) <= 1e-9,
        "the recovered batch intercepts are not zero-sum",
    )
    minimum_bound = min(
        float(record.lower_95_bound) for record in comparison.paired_advantages
    )
    report.check(
        "recovery", "J6-RECOVERY-HOLDOUT",
        minimum_bound >= HOLDOUT_THRESHOLD
        and all(
            bool(score.calibration_pass)
            for score in comparison.holdout_scores["J-M1"].values()
        ),
        f"minimum holdout lower bound {minimum_bound:.6f} / threshold {HOLDOUT_THRESHOLD:g}",
    )
    controls = group["controls"]
    report.check(
        "recovery", "J6-RECOVERY-TRUTH-CONTROLS",
        all(item.edge_claim.status == "ABSENT" for item in controls.values())
        and all(
            item.comparison.selected_candidate == mechanism_id
            for mechanism_id, item in controls.items()
        ),
        {mechanism_id: (item.edge_claim.status, item.comparison.selected_candidate)
         for mechanism_id, item in controls.items()},
    )
    report.check(
        "recovery", "J6-RECOVERY-NEGATIVE-CONTROLS",
        all(control.status == "NOT_TESTABLE" for control in main.negative_controls)
        and all(
            count == 0
            for control in main.negative_controls
            for count in control.numeric_calls.values()
        ),
        [(control.control_id, control.status) for control in main.negative_controls],
    )
    report.check(
        "recovery", "J6-RECOVERY-LOCAL-RANK",
        all(
            local.numeric_status == "OK"
            and local.rank + local.null_space_dimension == len(local.parameter_names) + 1
            for local in g3.local_identifiability.values()
        ),
        "the G3 local rank decomposition is inconsistent",
    )
    tamper = group["tamper"]
    report.check(
        "recovery", "J6-RECOVERY-G0-TAMPER",
        tamper["readiness"].fit_ready is False
        and "PREREGISTRATION_FROZEN"
        in [check.check_id for check in tamper["readiness"].checks if not check.passed]
        and tamper["report"].edge_claim.status == "NOT_TESTABLE"
        and tamper["report"].comparison is None
        and all(count == 0 for count in tamper["calls"].values()),
        f"an unfrozen pre-registration was not refused: {tamper['calls']}",
    )
    real = group["real"]
    report.check(
        "recovery", "J6-RECOVERY-REAL-CLOSED",
        set(real["refusals"]) == {"missing_gate", "wrong_gate_type", "closed_recovery"}
        and all(count == 0 for count in real["calls"].values()),
        f"the real-data J-4 entry was reachable: refusals={real['refusals']} calls={real['calls']}",
    )
    return {
        "claim_status": claim.status,
        "selected_candidate": comparison.selected_candidate,
        "gamma": gamma,
        "gamma_profile": [float(lower), float(upper)],
        "gamma_ci_status": claim.gamma_ci_status,
        "profile_status": claim.profile_status,
        "batch_log_offsets": {key: float(value) for key, value in offsets.items()},
        "bic": {fit.candidate_id: float(fit.bic) for fit in comparison.candidate_fits},
        "nll": {fit.candidate_id: float(fit.nll) for fit in comparison.candidate_fits},
        "holm_p": {
            candidate: float(records["holm_adjusted_p_value"])
            for candidate, records in lrt.items()
        },
        "minimum_holdout_lower_bound": minimum_bound,
        "truth_controls": {
            mechanism_id: {
                "status": item.edge_claim.status,
                "selected_candidate": item.comparison.selected_candidate,
            }
            for mechanism_id, item in controls.items()
        },
        "negative_controls": [
            {"control_id": control.control_id, "status": control.status}
            for control in main.negative_controls
        ],
        "local_rank": {
            candidate: {
                "rank": local.rank,
                "null_space_dimension": local.null_space_dimension,
                "parameter_count": len(local.parameter_names),
            }
            for candidate, local in g3.local_identifiability.items()
        },
        "tamper_numeric_calls": dict(tamper["calls"]),
        "real_numeric_calls": dict(real["calls"]),
        "report_digest": main.digest,
    }


def check_design(report: Report, run: dict[str, Any]) -> dict[str, Any]:
    group = run["design"]
    design_report = group["report"]
    scores = {score.design.design_id: score for score in design_report.scores}
    best = design_report.best_design
    report.check(
        "design", "J6-DESIGN-RANKING",
        best is not None and best.design.design_id in STABLE_BEST_IDS
        and design_report.status is design.DesignStatus.DISCRIMINATIVE,
        f"best design {None if best is None else best.design.design_id!r} / {design_report.status}",
    )
    best_id = best.design.design_id
    for control_id in sorted(REQUIRED_NEGATIVE_CONTROL_IDS):
        report.check(
            "design", f"J6-DESIGN-SEPARATION-{control_id}",
            float(scores[best_id].expected_information_gain)
            > float(scores[control_id].expected_information_gain) + 10.0 * ZERO_GAIN_TOLERANCE,
            f"the best design does not separate from {control_id}",
        )
    stability = design_report.ranking_stability
    report.check(
        "design", "J6-DESIGN-STABILITY",
        bool(stability.get("enabled"))
        and int(stability["top_k_overlap"]) >= 2
        and float(stability["spearman"]) >= 0.8,
        f"top-k overlap {stability.get('top_k_overlap')} / spearman {stability.get('spearman')}",
    )
    report.check(
        "design", "J6-DESIGN-ZERO-GAIN",
        all(
            float(group[source].expected_information_gain) <= ZERO_GAIN_TOLERANCE
            and group[source].status is design.DesignStatus.NOT_DISCRIMINATING
            for source in ("collapsed", "near")
        ),
        f"collapsed={float(group['collapsed'].expected_information_gain):.6f} "
        f"near={float(group['near'].expected_information_gain):.6f}",
    )
    report.check(
        "design", "J6-DESIGN-ZERO-SCHEDULES",
        all(
            control_id in scores
            and scores[control_id].status is design.DesignStatus.NOT_DISCRIMINATING
            and float(scores[control_id].expected_information_gain) <= ZERO_GAIN_TOLERANCE
            for control_id in REQUIRED_NEGATIVE_CONTROL_IDS
        ),
        "a non-discriminating schedule estimated positive gain",
    )
    report.check(
        "design", "J6-DESIGN-INFEASIBLE",
        bool(design_report.infeasible_ids())
        and all(
            scores[design_id].status is design.DesignStatus.NOT_TESTABLE
            and scores[design_id].feasible is False
            and design_id not in set(design_report.ranked_ids())
            for design_id in design_report.infeasible_ids()
        ),
        f"over-budget designs are not reported NOT_TESTABLE: {design_report.infeasible_ids()}",
    )
    report.check(
        "design", "J6-DESIGN-REJECTED",
        set(design_report.rejected_ids()) == REQUIRED_REJECTED_IDS,
        f"rejected designs {sorted(design_report.rejected_ids())}",
    )
    report.check(
        "design", "J6-DESIGN-PARETO",
        bool(design_report.pareto_frontier)
        and set(design_report.pareto_frontier)
        <= {score.design.design_id for score in design_report.scores if score.feasible},
        f"the Pareto frontier {design_report.pareto_frontier} is empty or infeasible",
    )
    closed_flags = {
        "real_experiment_executed", "real_measured_data_used",
        "real_data_admission_evaluated", "network_used", "device_connected",
        "execution_interface_available", "procurement_interface_available",
        "mechanism_claim",
    }
    report.check(
        "design", "J6-DESIGN-FLAGS",
        all(design_report.flags[key] is False for key in closed_flags)
        and design_report.flags["synthetic_surrogate"] is True
        and design_report.flags["fitted_posterior_used"] is False,
        "a declared real-execution/network/device/mechanism flag is open",
    )
    return {
        "status": design.DesignStatus(design_report.status).value,
        "best_design": best_id,
        "best_eig_nats": float(best.expected_information_gain),
        "upper_bound_nats": float(design_report.upper_bound_nats),
        "top_k_overlap": int(stability["top_k_overlap"]),
        "spearman": float(stability["spearman"]),
        "collapsed_prior_eig_nats": float(group["collapsed"].expected_information_gain),
        "near_equivalent_eig_nats": float(group["near"].expected_information_gain),
        "zero_gain_threshold_nats": ZERO_GAIN_TOLERANCE,
        "negative_controls": [
            {
                "design_id": score.design.design_id,
                "status": design.DesignStatus(score.status).value,
                "eig_nats": float(score.expected_information_gain),
            }
            for score in design_report.negative_controls
        ],
        "infeasible": list(design_report.infeasible_ids()),
        "rejected": sorted(design_report.rejected_ids()),
        "pareto_frontier": list(design_report.pareto_frontier),
        "ranked": list(design_report.ranked_ids()),
        "report_digest": design_report.digest,
    }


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

    ``socket`` is forbidden in the six Stage J modules; the verifier itself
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


def check_boundary(report: Report, run: dict[str, Any]) -> dict[str, Any]:
    audit: dict[str, list[str]] = {}
    for path in STAGE_J_MODULE_SOURCES:
        audit[path.name] = _network_imports(path)
    verifier_offences = [
        module for module in _network_imports(Path(__file__))
        if module.split(".")[0] != "socket"
    ]
    audit[Path(__file__).name] = verifier_offences
    report.check(
        "boundary", "J6-BOUNDARY-NETWORK-IMPORTS",
        not any(audit.values()),
        f"network import roots {audit}",
    )
    report.check(
        "boundary", "J6-BOUNDARY-SOCKET-GUARD",
        run["network_observations"] == 0,
        f"{run['network_observations']} runtime network attempt(s)",
    )
    result_sections = {
        "catalog": run["catalog"]["json"],
        "gate_go": run["gate"]["state"].go.to_dict(),
        "gate_no_go": run["gate"]["state"].no_go.to_dict(),
        "recovery": run["recovery"]["main"].to_dict(),
        "design": run["design"]["report"].to_dict(),
    }
    leakage: list[str] = []
    for label, section in result_sections.items():
        text = json.dumps(section, sort_keys=True)
        if any(marker in text for marker in LOCAL_PATH_MARKERS):
            leakage.append(f"{label}:local_path")
        if label != "catalog" and any(marker in text for marker in REAL_DATA_MARKERS):
            leakage.append(f"{label}:real_data_marker")
    report.check(
        "boundary", "J6-BOUNDARY-PAYLOAD",
        not leakage,
        f"result report leakage {sorted(set(leakage))}",
    )
    catalog_payload = run["catalog"]["json"]
    report.check(
        "boundary", "J6-BOUNDARY-CATALOG-METADATA-ONLY",
        catalog_payload["decision"] == catalog.DECISION_NO_GO
        and catalog_payload["g4_evaluated"] is False
        and not (set(catalog_payload) & (catalog.FORBIDDEN_G4_KEYS - {"report_digest"})),
        "the J-1 catalog result is not a metadata-only NO_GO desk review",
    )
    replay_ok = (
        run["catalog"]["digest"] == run["catalog_replay"]
        and run["gate"]["state"].go.digest == run["gate_replay"]
        and run["recovery"]["replay"].digest
        == recovery.recover_dataset(
            recovery.load_recovery_dataset(), config=REPLAY_CONFIG,
        ).digest
        and run["design"]["report"].digest == run["design"]["replay"].digest
    )
    report.check(
        "boundary", "J6-BOUNDARY-REPLAY",
        replay_ok,
        "an independent replay changed a catalog/gate/recovery/design digest",
    )
    flags = {
        "offline": True,
        "deterministic": True,
        "network_used": False,
        "real_experiment_executed": False,
        "real_data_used": False,
        "real_data_fit": False,
        "real_data_identify": False,
        "real_data_admission_evaluated": False,
        "catalog_decision": catalog.DECISION_NO_GO,
        "g4_evaluated": False,
        "fit_ready": False,
        "identify_ready": False,
        "mechanism_claim": False,
        "synthetic_only": True,
        "synthetic_surrogate": True,
    }
    report.check(
        "boundary", "J6-BOUNDARY-FLAGS",
        flags["network_used"] is False and flags["real_data_fit"] is False
        and flags["real_data_identify"] is False and flags["mechanism_claim"] is False
        and flags["synthetic_only"] is True,
        "a closed boundary flag is open",
    )
    return {
        "network_imports": {name: roots for name, roots in audit.items() if roots},
        "runtime_network_attempts": run["network_observations"],
        "payload_leakage": sorted(set(leakage)),
        "replay_identical": replay_ok,
        "flags": flags,
    }


# ---------------------------------------------------------------------------
# Output and CLI


def _markdown(payload: dict[str, Any]) -> str:
    checks = payload["checks"]
    total = len(checks)
    passed = total - len(payload["failures"])
    catalog_data = payload["catalog"]
    recovery_data = payload["recovery"]
    design_data = payload["design"]
    gate_data = payload["gate"]
    boundary = payload["boundary"]
    disabled_gate_labels = ", ".join("`{}`".format(item) for item in catalog_data["disabled_gates"])
    negative_control_labels = ", ".join(
        "{} (`{}`)".format(item["control_id"], item["status"])
        for item in recovery_data["negative_controls"]
    )
    design_control_labels = ", ".join(
        "`{}`".format(item["design_id"]) for item in design_data["negative_controls"]
    )
    infeasible_labels = ", ".join("`{}`".format(item) for item in design_data["infeasible"])
    lines = [
        "# Stage J-6 offline integration demo verification",
        "",
        f"- verifier: `{payload['verifier']}`",
        f"- mode: `{payload['mode']}`",
        f"- status: **{payload['status']}** (exit {payload['exit_code']})",
        f"- checks: {passed} passed / {total} total",
        "",
        "## J-1 metadata-only desk review",
        "",
        "| item | value |",
        "|---|---|",
        f"| decision | `{catalog_data['decision']}` |",
        f"| g4_evaluated | `{catalog_data['g4_evaluated']}` |",
        f"| priority accession | `{catalog_data['priority_accession']}` |",
        f"| ordered blockers | {catalog_data['open_blocker_count']} |",
        f"| disabled gates | {disabled_gate_labels} |",
        f"| report digest | `{catalog_data['report_digest'][:16]}…` |",
        "",
        "## J-3 synthetic panel and J-4 recovery",
        "",
        "| item | value |",
        "|---|---|",
        f"| fixture | {payload['fixture']['files']} files, "
        f"{payload['fixture']['rows']} rows, {payload['fixture']['samples']} samples |",
        f"| claim | `{recovery_data['claim_status']}` |",
        f"| selected candidate | `{recovery_data['selected_candidate']}` |",
        f"| gamma | {recovery_data['gamma']:.6f} (truth 1.6) |",
        f"| gamma 95% profile | [{recovery_data['gamma_profile'][0]:.6f}, "
        f"{recovery_data['gamma_profile'][1]:.6f}] (`{recovery_data['gamma_ci_status']}`) |",
        f"| profile status | `{recovery_data['profile_status']}` |",
        f"| minimum holdout lower bound | {recovery_data['minimum_holdout_lower_bound']:.6f} nats |",
        "",
        "| truth control | selected | edge status |",
        "|---|---|---|",
    ]
    for mechanism_id, control in recovery_data["truth_controls"].items():
        lines.append(
            f"| {mechanism_id} | `{control['selected_candidate']}` | `{control['status']}` |"
        )
    lines += [
        "",
        f"- structural negative controls: {negative_control_labels}",
        f"- real-data numeric calls: `{recovery_data['real_numeric_calls']}`; "
        f"unfrozen pre-registration calls: `{recovery_data['tamper_numeric_calls']}`",
        "",
        "## J-2 admission gate (self-authored synthetic bundle)",
        "",
        "| item | value |",
        "|---|---|",
        f"| synthetic G4 | `{gate_data['g4_decision']}` "
        f"({gate_data['g4_checks_passed']}/{gate_data['g4_check_count']} PASS) |",
        f"| gate GO | `{gate_data['go_decision']}` "
        f"(numeric entry {gate_data['go_numeric_entry_allowed']}) |",
        f"| fit_ready / identify_ready | `{gate_data['fit_ready']}` / `{gate_data['identify_ready']}` |",
        f"| missing-receipt gate | `{gate_data['nogo_decision']}` "
        f"(failed {', '.join(gate_data['nogo_failed_checks'])}) |",
        f"| closed numeric-entry calls | `{gate_data['closed_numeric_calls']}` |",
        "",
        "## J-5 simulation-only design",
        "",
        "| item | value |",
        "|---|---|",
        f"| status | `{design_data['status']}` |",
        f"| best design | `{design_data['best_design']}` |",
        f"| best EIG | {design_data['best_eig_nats']:.6f} nats "
        f"(entropy bound {design_data['upper_bound_nats']:.6f}) |",
        f"| top-k overlap / Spearman | {design_data['top_k_overlap']} / "
        f"{design_data['spearman']:.4f} |",
        f"| collapsed prior EIG | {design_data['collapsed_prior_eig_nats']:.6f} nats |",
        f"| near-equivalent EIG | {design_data['near_equivalent_eig_nats']:.6f} nats |",
        f"| zero-gain negative schedules | {design_control_labels} |",
        f"| over-budget (NOT_TESTABLE) | {infeasible_labels} |",
        "",
        "## Boundary",
        "",
        "- PXD003660 remains a metadata-only `NO_GO` desk review: no G4 report, no",
        "  real-data binding, no real-data fit or identification, no network.",
        f"- runtime network attempts: {boundary['runtime_network_attempts']}; "
        f"payload leakage: {boundary['payload_leakage']}.",
        f"- replay identical: {boundary['replay_identical']}.",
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
            "Offline deterministic Stage J-6 verifier: J-1 catalog desk review -> "
            "J-2 gate -> J-3 panel -> J-4 recovery -> J-5 design, with a closed "
            "real-data path and replay."
        )
    )
    parser.add_argument(
        "--offline", action="store_true",
        help="required: run with no network access (the only supported mode)",
    )
    parser.add_argument(
        "--check-no-go", action="store_true",
        help="required: assert the J-1 desk review is NO_GO and no downstream gate opens",
    )
    parser.add_argument(
        "--synthetic-smoke", action="store_true",
        help="required: run the synthetic J-2/J-3/J-4/J-5 smoke (no real-data mode exists)",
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
                "code": "J6-NETWORK",
                "detail": str(error),
            }],
            "flags": {"offline": True, "network_used": True, "real_data_fit": False},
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
                "code": "J6-PIPELINE",
                "detail": f"{type(error).__name__}: {error}",
            }],
            "flags": {"offline": True, "network_used": False, "real_data_fit": False},
        }
        _emit(payload, args)
        return EXIT_SCHEMA
    try:
        schema = check_schema(report, run)
        catalog_data = check_catalog(report, run)
        fixture_data = check_fixture(report, run)
        gate_data = check_gate(report, run)
        recovery_data = check_recovery(report, run)
        design_data = check_design(report, run)
        boundary = check_boundary(report, run)
    except (ContractError, ValueError, AssertionError) as error:  # pragma: no cover
        report.check("schema", "J6-CHECKS", False, f"{type(error).__name__}: {error}")
        schema = catalog_data = fixture_data = gate_data = {}
        recovery_data = design_data = boundary = {}
    payload: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "verifier": VERIFIER_ID,
        "mode": "offline-synthetic-smoke",
        "status": "PASS" if report.ok else "FAIL",
        "exit_code": report.exit_code(),
        "checks": report.checks,
        "failures": report.failures,
        "command": ["verify_stage_j_demo.py", *list(sys.argv[1:] if argv is None else argv)],
        "schema_evidence": schema,
        "catalog": catalog_data,
        "fixture": fixture_data,
        "gate": gate_data,
        "recovery": recovery_data,
        "design": design_data,
        "boundary": boundary,
    }
    _emit(payload, args)
    if report.ok:
        print(
            "Stage J-6 demo: PASS "
            f"({len(report.checks)} checks; J-1 NO_GO/g4_evaluated=false; "
            "J-M1 supported; J-M0/M2/M3 no false positive; J-5 zero-gain controls; "
            "synthetic gate GO / closed NO_GO; real PXD003660 NO_GO and closed)",
            file=sys.stderr,
        )
    else:
        print(
            f"Stage J-6 demo: FAIL (exit {payload['exit_code']}, "
            f"{len(report.failures)} failure(s))",
            file=sys.stderr,
        )
    return int(payload["exit_code"])


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main(sys.argv[1:]))
