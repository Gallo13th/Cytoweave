"""Stage J gate: Stage I G4 plus the five Stage-J-specific admission checks.

The tests drive the complete chain on **self-authored synthetic bundles** in
temporary directories: a valid synthetic bundle must be ``GO`` only with the
complete evidence set, while split leakage, missing/failed calibration, panel or
window gaps, batch x arm x time confounding and out-of-order preregistration
receipts each keep the gate ``NO_GO`` with ordered blockers.  Numeric entry is
asserted to be unreachable through a refused report (call counters stay zero),
and a ``BoundProblem`` is returned only for a fresh ``GO`` report.  Reports are
content-addressed, deterministic and carry no local path.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from cytoweave.errors import ContractError
from cytoweave.specs import stable_digest
import cytoweave.stage_i_admission as admission
import cytoweave.stage_j_adapter as adapter
import cytoweave.stage_j_gate as gate


ROOT = Path(__file__).resolve().parents[1]
LOCK_SCHEMA = "cytoweave.stage_j.local_import_lock/v1"


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _json_bytes(payload) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode()


class SyntheticBundle:
    """Programmatic Stage J-2 bundle in a temp directory (CC0 self-authored)."""

    def __init__(self, root: Path):
        self.root = root
        self.context = {
            "schema": "cytoweave.stage_j.context/v1",
            "context_id": "MCF10A-EGF-J2",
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
            "evidence_summary": "self-authored synthetic Stage J-2 bundle",
            "reviewer": "maintainer:stage-j-2",
        }
        self.events = [
            {
                "arm_id": "vehicle",
                "event_id": "VEH-0",
                "event_time": "0",
                "event_unit": "min",
                "role": "vehicle",
                "sequence": "0",
                "dose_value": "",
                "dose_unit": "",
                "vehicle": "",
                "target_id": "",
                "directive_operator": "",
                "directive_target_ref": "",
                "efficacy": "1.0",
                "efficacy_status": "declared",
                "evidence_ref": "synthetic:vehicle-medium",
                "control_arm_id": "",
            },
            {
                "arm_id": "egf-10nM",
                "event_id": "EGF-0",
                "event_time": "0",
                "event_unit": "min",
                "role": "stimulation",
                "sequence": "0",
                "dose_value": "10",
                "dose_unit": "nM",
                "vehicle": "0.1% BSA in PBS",
                "target_id": "EGFR",
                "directive_operator": "set_input_scale",
                "directive_target_ref": "parameter.qA",
                "efficacy": "0.95",
                "efficacy_status": "measured",
                "evidence_ref": "synthetic:egf-dose",
                "control_arm_id": "vehicle",
            },
        ]
        self.samples = []
        for arm in ("vehicle", "egf-10nM"):
            for time in (0.0, 1.0, 4.0):
                for unit in (1, 2, 3):
                    sample = f"S-{arm}-{int(time)}-{unit}"
                    self.samples.append(
                        {
                            "sample_id": sample,
                            "context_id": "MCF10A-EGF-J2",
                            "arm_id": arm,
                            "biological_unit_id": f"BU-{arm}-{int(time)}-{unit}",
                            "split_block_id": (
                                f"SB-train-{unit}" if unit < 3 else "SB-holdout-3"
                            ),
                            "stimulus_time": "0",
                            "sampling_time": repr(time),
                            "processing_time": "5.0",
                            "time_unit": "min",
                            "culture_batch_id": f"CB{unit}",
                            "batch_id": "B1" if unit < 3 else "B2",
                            "plex_id": f"P{unit}",
                            "channel_id": f"CH{unit}",
                            "lysate_id": f"LYS-{sample}",
                            "technical_replicate_id": f"T-{sample}",
                        }
                    )
        self.analytes = [
            {
                "analyte_id": "A1",
                "entity_type": "phosphoprotein",
                "target_id": "MAPK1_pT185Y187",
                "species_taxon_id": "9606",
                "uniprot_id": "P28482",
                "isoform": "",
                "residue_sites": "T185;Y187",
                "peptide_sequence": "HTGFLpTEpYVATR",
                "chebi_id": "",
                "compartment": "cytosol",
                "state_mapping": "active_fraction_C",
                "observed_unit": "1",
                "concentration_unit": "nM",
                "calibration_scope": "batch_scoped_external_curve",
            },
            {
                "analyte_id": "A2",
                "entity_type": "protein",
                "target_id": "MAPK1_total",
                "species_taxon_id": "9606",
                "uniprot_id": "P28482",
                "isoform": "",
                "residue_sites": "",
                "peptide_sequence": "",
                "chebi_id": "",
                "compartment": "cytosol",
                "state_mapping": "total_protein_pool_T",
                "observed_unit": "1",
                "concentration_unit": "nM",
                "calibration_scope": "batch_scoped_external_curve",
            },
        ]
        self.readings = []
        index = 2
        for sample in self.samples:
            for analyte_id, base in (("A1", 1000.0), ("A2", 5000.0)):
                value = (
                    base
                    + float(sample["sampling_time"]) * 50.0
                    + 10.0 * float(sample["channel_id"][2:])
                )
                self.readings.append(
                    {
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
                    }
                )
                index += 1
        self.calibration = {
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
        self.extra_files: dict[str, tuple[bytes, str, str]] = {}

    # -- serialization -----------------------------------------------------

    def write(self) -> "SyntheticBundle":
        self.root.mkdir(parents=True, exist_ok=True)
        files = {
            "context.json": _json_bytes(self.context),
            "events.tsv": self._tsv(adapter.CANONICAL_COLUMNS["events"], self.events),
            "samples.tsv": self._tsv(adapter.CANONICAL_COLUMNS["samples"], self.samples),
            "analytes.tsv": self._tsv(adapter.CANONICAL_COLUMNS["analytes"], self.analytes),
            "readings.tsv": self._tsv(adapter.CANONICAL_COLUMNS["readings"], self.readings),
            "calibration.json": _json_bytes(self.calibration),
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
            (self.root / name).write_bytes(raw)
            file_id, role = file_ids[name]
            lock_files.append(
                {
                    "file_id": file_id,
                    "path": name,
                    "bytes": len(raw),
                    "sha256": _sha(raw),
                    "role": role,
                    "parent_sha256": None,
                }
            )
        for path, (raw, file_id, role) in self.extra_files.items():
            target = self.root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
            lock_files.append(
                {
                    "file_id": file_id,
                    "path": path,
                    "bytes": len(raw),
                    "sha256": _sha(raw),
                    "role": role,
                    "parent_sha256": None,
                }
            )
        lock = {
            "schema": LOCK_SCHEMA,
            "lock_id": "stage-j-2-synthetic",
            "reviewer": "maintainer:stage-j-2",
            "version": "1.0.0",
            "retrieved_at": "2026-12-10",
            "source": {
                "provider": "SYNTHETIC",
                "accession": "SYNTH-J-2-BUNDLE",
                "version": "2026-12-10",
                "retrieved_at": "2026-12-10",
                "license_uri": "https://creativecommons.org/publicdomain/zero/1.0/",
                "license_scope": "self-authored synthetic test bundle, CC0-1.0",
                "redistribution": "local_only",
                "approval": "maintainer_approved",
            },
            "conversion": {
                "script": "tools/data/make_stage_j_synthetic.py",
                "version": "1.0.0",
                "config_digest": _sha(b"synthetic-stage-j-config"),
            },
            "files": lock_files,
        }
        (self.root / "source.lock.json").write_bytes(_json_bytes(lock))
        return self

    @staticmethod
    def _tsv(columns, rows) -> bytes:
        lines = ["\t".join(columns)]
        for row in rows:
            lines.append("\t".join(str(row[column]) for column in columns))
        return ("\n".join(lines) + "\n").encode()

    # -- mutation helpers --------------------------------------------------

    @property
    def lock_path(self) -> Path:
        return self.root / "source.lock.json"

    def rebuild_lock(self) -> None:
        lock = json.loads(self.lock_path.read_text(encoding="utf-8"))
        for entry in lock["files"]:
            path = self.root / entry["path"]
            if not path.exists():
                continue
            raw = path.read_bytes()
            entry["bytes"] = len(raw)
            entry["sha256"] = _sha(raw)
        self.lock_path.write_bytes(_json_bytes(lock))

    def rewrite_table(self, name: str, mutator) -> None:
        raw = (self.root / name).read_bytes().decode("utf-8")
        lines = raw.splitlines()
        header = lines[0].split("\t")
        rows = [line.split("\t") for line in lines[1:] if line]
        mutator(header, rows)
        rebuilt = ["\t".join(header)] + ["\t".join(row) for row in rows]
        (self.root / name).write_text("\n".join(rebuilt) + "\n", encoding="utf-8")
        self.rebuild_lock()


def complete_request() -> adapter.ReviewedRequest:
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
            reviewer="maintainer:stage-j-2", reviewed_at="2026-12-10T08:30:00+08:00"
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
        request_id="stage-j-2-synthetic",
        question="Does synthetic evidence support the declared Stage J gate?",
        claims=("mechanism_direction", "kinetics"),
        parameters=("kAB", "gamma"),
        dataset_id="synthetic-stage-j-2",
        accession="SYNTH:STAGE-J-2",
        version="2026-12-10",
        reviewer="maintainer:stage-j-2",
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



def _receipt(materialized, started_at: str = "2026-12-10T10:00:00+08:00") -> gate.StageJStartReceipt:
    return gate.StageJStartReceipt(
        receipt_id="stage-j-2-start-receipt",
        started_at=started_at,
        registered_digest=materialized.prerequisites.preregistration_digest,
        reviewer="maintainer:stage-j-2",
        approval_digest=_sha(b"synthetic-stage-j-approval"),
        target_request_digest=materialized.admission_request_digest,
    )


class GateCase(unittest.TestCase):
    """Builds one complete synthetic Stage J pipeline in a temp directory."""

    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory(prefix="stage-j-2-gate-")
        self.addCleanup(self._temporary.cleanup)
        self.tmp = Path(self._temporary.name)

    def pipeline(
        self,
        name: str = "data",
        *,
        mutate=None,
        request=None,
        receipt=None,
    ) -> SimpleNamespace:
        builder = SyntheticBundle(self.tmp / name).write()
        if mutate is not None:
            mutate(builder)
            builder.write()
        bundle = adapter.StageJAdapter.normalize(
            adapter.StageJAdapter.inspect(builder.root, builder.lock_path)
        )
        reviewed = request if request is not None else complete_request()
        materialized = adapter.StageJAdapter.build_admission(
            bundle, reviewed, output_dir=self.tmp / f"{name}-admission"
        )
        g4 = materialized.evaluate_g4()
        start_receipt = receipt if receipt is not None else _receipt(materialized)
        report = gate.evaluate_stage_j_gate(
            bundle, materialized, start_receipt, request=reviewed
        )
        return SimpleNamespace(
            builder=builder,
            bundle=bundle,
            request=reviewed,
            admission=materialized,
            g4=g4,
            receipt=start_receipt,
            gate=report,
        )

    def assert_contract_error(self, action, codes=("E-SCHEMA-001", "E-REF-001", "E-CLAIM-001")):
        with self.assertRaises(ContractError) as caught:
            action()
        observed = {item.code for item in caught.exception.report.errors}
        self.assertTrue(observed & set(codes), observed)
        return caught.exception


# ---------------------------------------------------------------------------
# GO branch


class GoGateTests(GateCase):
    def test_complete_synthetic_evidence_is_go_with_closed_fit_and_identify(self):
        state = self.pipeline()
        self.assertTrue(state.g4.go, state.g4.blockers)
        self.assertEqual([item.status.value for item in state.g4.checks], ["PASS"] * 8)
        report = state.gate
        self.assertEqual(report.decision, "GO")
        self.assertTrue(report.go)
        self.assertTrue(report.ok)
        self.assertEqual(report.status.value, "PASS")
        self.assertEqual(report.failed_checks, ())
        self.assertEqual(report.blockers, ())
        self.assertEqual(report.remedies, ())
        self.assertEqual(tuple(item.check_id for item in report.checks), gate.J_CHECK_IDS)
        self.assertTrue(all(item.passed for item in report.checks))
        self.assertTrue(all(item.evidence_digest for item in report.checks))
        self.assertEqual(report.g4_decision, "GO")
        self.assertEqual(report.g4_digest, state.g4.digest)
        self.assertEqual(report.bundle_digest, state.bundle.digest)
        self.assertEqual(report.sidecar_digest, state.admission.sidecar_digest)
        self.assertEqual(report.manifest_digest, state.admission.manifest_digest)
        # Admission does not open a fit or an identification.
        self.assertFalse(report.fit_ready)
        self.assertFalse(report.identify_ready)
        self.assertTrue(report.numeric_entry_allowed)
        self.assertRegex(report.receipt_digest, r"^[0-9a-f]{64}$")
        expected_receipt = stable_digest(
            {
                "manifest_digest": report.manifest_digest,
                "sidecar_digest": report.sidecar_digest,
                "bundle_digest": report.bundle_digest,
                "reviewed_request_digest": report.reviewed_request_digest,
                "preregistration_digest": report.preregistration_digest,
                "g4_digest": report.g4_digest,
                "decision": report.decision,
                "checks": [
                    {
                        "check_id": item.check_id,
                        "status": item.status.value,
                        "evidence_digest": item.evidence_digest,
                    }
                    for item in report.checks
                ],
            }
        )
        self.assertEqual(report.receipt_digest, expected_receipt)
        payload = report.to_dict()
        text = json.dumps(payload, sort_keys=True)
        self.assertNotIn(str(self.tmp), text)
        self.assertNotIn(str(ROOT), text)
        self.assertNotIn("manifest.json", text)
        self.assertFalse(payload["fit_ready"])
        self.assertFalse(payload["identify_ready"])
        self.assertTrue(payload["numeric_entry_allowed"])

    def test_gate_report_is_deterministic_and_content_addressed(self):
        state = self.pipeline()
        again = gate.evaluate_stage_j_gate(
            state.bundle, state.admission, state.receipt, request=state.request
        )
        self.assertEqual(again.digest, state.gate.digest)
        self.assertEqual(again.to_dict(), state.gate.to_dict())
        self.assertEqual(again.receipt_digest, state.gate.receipt_digest)

    def test_go_numeric_entry_calls_the_supplied_operations(self):
        state = self.pipeline()
        entry = gate.numeric_entry(state.gate)
        self.assertTrue(entry.allowed)
        calls: list[str] = []
        entry.compile(lambda: calls.append("compile"))
        entry.simulate(lambda: calls.append("simulate"))
        entry.likelihood(lambda: calls.append("likelihood"))
        entry.candidates(lambda: calls.append("candidates"))
        entry.fit(lambda: calls.append("fit"))
        self.assertEqual(calls, ["compile", "simulate", "likelihood", "candidates", "fit"])


# ---------------------------------------------------------------------------
# Numeric-entry refusal


class NumericEntryRefusalTests(GateCase):
    def test_no_go_report_never_reaches_compile_simulate_or_likelihood(self):
        state = self.pipeline(receipt=None)
        report = gate.evaluate_stage_j_gate(
            state.bundle, state.admission, None, request=state.request
        )
        self.assertEqual(report.decision, "NO_GO")
        self.assertIn("J_PREREGISTER_RECEIPT", report.failed_checks)
        self.assertFalse(report.numeric_entry_allowed)
        self.assertFalse(report.ok)
        calls = {"compile": 0, "simulate": 0, "likelihood": 0, "candidates": 0, "fit": 0}

        def make(name):
            def operation():
                calls[name] += 1
                return name

            return operation

        entry = report.numeric_entry()
        self.assertFalse(entry.allowed)
        for action in ("compile", "simulate", "likelihood", "candidates", "fit"):
            with self.subTest(action=action):
                with self.assertRaises(ContractError):
                    getattr(entry, action)(make(action))
        with self.assertRaises(ContractError):
            report.require_numeric_entry()
        self.assertEqual(calls, {"compile": 0, "simulate": 0, "likelihood": 0, "candidates": 0, "fit": 0})


# ---------------------------------------------------------------------------
# Each Stage J blocker keeps the gate closed


class StageJBlockerTests(GateCase):
    def test_split_leakage_blocks_go_while_stage_i_stays_go(self):
        def leak(builder):
            for sample in builder.samples:
                if sample["split_block_id"] == "SB-holdout-3":
                    sample["plex_id"] = "P1"
                    break

        state = self.pipeline(mutate=leak)
        self.assertTrue(state.g4.go, state.g4.blockers)
        report = state.gate
        self.assertEqual(report.g4_decision, "GO")
        self.assertEqual(report.decision, "NO_GO")
        self.assertEqual(report.failed_checks, ("J_SPLIT_LEAKAGE",))
        self.assertIn("J_SPLIT_LEAKAGE: ", report.blockers[0])
        self.assertFalse(report.numeric_entry_allowed)

        def cross_unit(builder):
            for sample in builder.samples:
                if sample["sample_id"] == "S-vehicle-0-3":
                    sample["split_block_id"] = "SB-train-1"
                    break

        crossing = self.pipeline("cross-unit", mutate=cross_unit)
        self.assertEqual(crossing.gate.decision, "NO_GO")
        self.assertIn("J_SPLIT_LEAKAGE", crossing.gate.failed_checks)

    def test_calibration_gap_or_missing_anchor_blocks_go(self):
        def drop_curve(builder):
            builder.calibration["curves"] = [
                curve
                for curve in builder.calibration["curves"]
                if not (curve["analyte_id"] == "A2" and curve["batch_id"] == "B2")
            ]
            for reading in builder.readings:
                if reading["analyte_id"] == "A2" and reading["batch_id"] == "B2":
                    reading["calibration_id"] = ""

        missing = self.pipeline("missing-calibration", mutate=drop_curve)
        self.assertEqual(missing.g4.decision, "NO_GO")
        self.assertIn("CALIBRATION", missing.g4.failed_checks)
        self.assertEqual(missing.gate.decision, "NO_GO")
        self.assertIn("J_CALIBRATION", missing.gate.failed_checks)
        self.assertFalse(missing.gate.numeric_entry_allowed)

        def no_anchor(builder):
            for curve in builder.calibration["curves"]:
                if curve["analyte_id"] == "A1" and curve["batch_id"] == "B2":
                    curve["kind"] = "internal_standard"

        unanchored = self.pipeline("no-anchor", mutate=no_anchor)
        self.assertTrue(unanchored.g4.go, unanchored.g4.blockers)
        self.assertEqual(unanchored.gate.decision, "NO_GO")
        self.assertEqual(unanchored.gate.failed_checks, ("J_CALIBRATION",))
        self.assertIn("no external_curve anchor", unanchored.gate.blockers[0])

    def test_approved_calibration_transfer_keeps_the_gate_open(self):
        approval = _json_bytes(
            {
                "schema": "cytoweave.stage_j.transfer_approval/v1",
                "approval": "synthetic-review-board-transfer-approval",
            }
        )

        def transfer(builder):
            builder.extra_files["approval/transfer.json"] = (
                approval,
                "transfer_approval",
                "metadata",
            )
            for curve in builder.calibration["curves"]:
                if curve["analyte_id"] == "A1" and curve["batch_id"] == "B2":
                    curve["kind"] = "internal_standard"
            builder.calibration["transfers"] = [
                {
                    "transfer_id": "XFER-A1-B2",
                    "analyte_id": "A1",
                    "batch_id": "B2",
                    "anchor_batch_id": "B1",
                    "anchor_calibration_id": "CAL-A1-B1",
                    "approval_file_id": "transfer_approval",
                    "approval_ref": "reviewer:transfer-approved",
                    "scope": "A1 batch B2 anchored by the B1 external curve",
                }
            ]

        state = self.pipeline("transfer", mutate=transfer)
        self.assertTrue(state.g4.go, state.g4.blockers)
        self.assertEqual(state.gate.decision, "GO")
        self.assertEqual(state.gate.failed_checks, ())
        calibration = state.gate.check("J_CALIBRATION")
        self.assertEqual(
            tuple(calibration.observed["anchors"]["A1@B2"]),
            ("approved_transfer", "internal_standard"),
        )

    def test_panel_or_window_gap_blocks_go(self):
        request = complete_request()
        widened = adapter.ReviewedRequest(
            **{
                **{
                    name: getattr(request, name)
                    for name in (
                        "request_id",
                        "question",
                        "claims",
                        "parameters",
                        "dataset_id",
                        "accession",
                        "version",
                        "reviewer",
                        "license",
                        "distribution",
                        "evidence",
                    )
                },
                "preregistration": adapter.StageJPreregistration(
                    **{
                        **{
                            name: getattr(request.preregistration, name)
                            for name in (
                                "registered_at",
                                "parameters",
                                "candidates",
                                "thresholds",
                                "hard_constraints",
                                "train_blocks",
                                "holdout_blocks",
                                "panel_analytes",
                                "window_start",
                                "window_unit",
                                "review",
                                "seeds",
                                "shared_reference_groups",
                            )
                        },
                        "window_end": 10.0,
                    }
                ),
            }
        )
        state = self.pipeline("window", request=widened)
        self.assertTrue(state.g4.go, state.g4.blockers)
        self.assertEqual(state.gate.decision, "NO_GO")
        self.assertEqual(state.gate.failed_checks, ("J_PANEL_WINDOW",))
        self.assertIn("no endpoint at the window end", state.gate.blockers[0])

    def test_batch_arm_time_confounding_blocks_go(self):
        def confound(builder):
            moved = {
                sample["sample_id"]
                for sample in builder.samples
                if sample["arm_id"] == "vehicle" and sample["channel_id"] == "CH3"
            }
            for sample in builder.samples:
                if sample["sample_id"] in moved:
                    sample["batch_id"] = "B1"
            for reading in builder.readings:
                if reading["sample_id"] in moved:
                    reading["batch_id"] = "B1"
                    reading["calibration_id"] = reading["calibration_id"].replace("B2", "B1")

        state = self.pipeline(mutate=confound)
        self.assertTrue(state.g4.go, state.g4.blockers)
        self.assertEqual(state.gate.decision, "NO_GO")
        self.assertEqual(state.gate.failed_checks, ("J_CONFOUNDING",))
        self.assertIn("confined to a single acquisition batch", state.gate.blockers[0])

    def test_preregistration_receipt_ordering_blocks_go(self):
        early = gate.StageJStartReceipt(
            receipt_id="too-early",
            started_at="2026-12-10T08:00:00+08:00",
            registered_digest=stable_digest({"not": "the-registration"}),
            reviewer="maintainer:stage-j-2",
            approval_digest=_sha(b"synthetic-stage-j-approval"),
        )
        state = self.pipeline("early-receipt", receipt=early)
        self.assertTrue(state.g4.go, state.g4.blockers)
        self.assertEqual(state.gate.decision, "NO_GO")
        self.assertEqual(state.gate.failed_checks, ("J_PREREGISTER_RECEIPT",))
        blocker = state.gate.blockers[0]
        self.assertIn("binds a different registration digest", blocker)
        self.assertIn("not later than registration", blocker)

    def test_stage_i_no_go_propagates_before_stage_j_blockers(self):
        request = complete_request()
        without_evidence = adapter.ReviewedRequest(
            **{
                **{
                    name: getattr(request, name)
                    for name in (
                        "request_id",
                        "question",
                        "claims",
                        "parameters",
                        "dataset_id",
                        "accession",
                        "version",
                        "reviewer",
                        "license",
                        "distribution",
                        "preregistration",
                    )
                },
                "evidence": adapter.StageJEvidenceDeclaration(),
            }
        )
        state = self.pipeline("no-evidence", request=without_evidence)
        self.assertEqual(state.g4.decision, "NO_GO")
        self.assertIn("EVIDENCE", state.g4.failed_checks)
        self.assertEqual(state.gate.decision, "NO_GO")
        # The Stage J checks pass on their own evidence, so the decision is
        # blocked purely by the wrapped Stage I report: every Stage I blocker is
        # carried first, and no Stage J blocker is invented.
        self.assertEqual(state.gate.failed_checks, ())
        self.assertEqual(tuple(state.gate.blockers), tuple(state.g4.blockers))
        self.assertEqual(tuple(state.gate.remedies), tuple(state.g4.remedies))
        payload = state.gate.to_dict()
        self.assertNotIn(str(self.tmp), json.dumps(payload, sort_keys=True))


# ---------------------------------------------------------------------------
# Binding


class BindTests(GateCase):
    def _review(self, state, *, approved: bool = True):
        return adapter.StageJBindingReview(
            reviewer="maintainer:stage-j-2",
            reviewed_at="2026-12-10T10:05:00+08:00",
            manifest_digest=state.g4.manifest_digest,
            request_digest=state.g4.request_digest,
            sidecar_digest=state.admission.sidecar_digest,
            bundle_digest=state.bundle.digest,
            approved=approved,
        )

    def test_bind_returns_a_bound_problem_only_for_a_fresh_go(self):
        state = self.pipeline()
        bound = adapter.StageJAdapter.bind(
            state.bundle, state.request, state.g4, self._review(state), admission=state.admission
        )
        self.assertEqual(bound.schema, adapter.BOUND_PROBLEM_SCHEMA)
        self.assertEqual(bound.bundle_digest, state.bundle.digest)
        self.assertEqual(bound.manifest_digest, state.g4.manifest_digest)
        self.assertEqual(bound.g4_digest, state.g4.digest)
        self.assertEqual(len(bound.observation_specs), 2)
        self.assertEqual(len(bound.intervention_specs), 2)
        self.assertTrue(bound.numeric_entry_allowed)
        self.assertFalse(bound.fit_ready)
        self.assertFalse(bound.identify_ready)
        self.assertEqual(
            {item.intervention_id for item in bound.intervention_specs},
            {"vehicle", "egf-10nM"},
        )
        self.assertNotIn(str(self.tmp), json.dumps(bound.to_dict(), sort_keys=True))

    def test_bind_refuses_unapproved_or_no_go_or_stale_inputs(self):
        state = self.pipeline()
        self.assert_contract_error(
            lambda: adapter.StageJAdapter.bind(
                state.bundle,
                state.request,
                state.g4,
                self._review(state, approved=False),
                admission=state.admission,
            ),
            codes=("E-CLAIM-001",),
        )

        request = complete_request()
        without_evidence = adapter.ReviewedRequest(
            **{
                **{
                    name: getattr(request, name)
                    for name in (
                        "request_id",
                        "question",
                        "claims",
                        "parameters",
                        "dataset_id",
                        "accession",
                        "version",
                        "reviewer",
                        "license",
                        "distribution",
                        "preregistration",
                    )
                },
                "evidence": adapter.StageJEvidenceDeclaration(),
            }
        )
        no_go_state = self.pipeline("bind-no-go", request=without_evidence)
        self.assertFalse(no_go_state.g4.go)
        self.assert_contract_error(
            lambda: adapter.StageJAdapter.bind(
                no_go_state.bundle,
                no_go_state.request,
                no_go_state.g4,
                adapter.StageJBindingReview(
                    reviewer="maintainer:stage-j-2",
                    reviewed_at="2026-12-10T10:05:00+08:00",
                    manifest_digest=no_go_state.g4.manifest_digest,
                    request_digest=no_go_state.g4.request_digest,
                    sidecar_digest=no_go_state.admission.sidecar_digest,
                    bundle_digest=no_go_state.bundle.digest,
                    approved=True,
                ),
                admission=no_go_state.admission,
            ),
            codes=("E-CLAIM-001",),
        )

        # A stale GO report cannot outlive a manifest/evidence change.
        manifest_path = Path(state.admission.manifest_path)
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        payload["reviewer"] = "someone:else"
        manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        self.assert_contract_error(
            lambda: adapter.StageJAdapter.bind(
                state.bundle, state.request, state.g4, self._review(state), admission=state.admission
            ),
            codes=("E-REF-001", "E-CLAIM-001"),
        )
        self.assert_contract_error(
            lambda: gate.evaluate_stage_j_gate(
                state.bundle, state.admission, state.receipt, request=state.request
            ),
            codes=("E-REF-001",),
        )

        # A byte tampered after normalization invalidates the binding digests.
        fresh = self.pipeline("bind-tamper")
        readings = fresh.builder.root / "readings.tsv"
        readings.write_bytes(readings.read_bytes() + b"tampered\n")
        self.assert_contract_error(
            lambda: adapter.StageJAdapter.bind(
                fresh.bundle,
                fresh.request,
                fresh.g4,
                self._review(fresh),
                admission=fresh.admission,
            ),
            codes=("E-REF-001",),
        )


if __name__ == "__main__":  # pragma: no cover - manual entry point
    unittest.main()
