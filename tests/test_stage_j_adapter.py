"""Stage J-2 adapter: strict canonical tables, normalization and admission build.

Every test builds a **self-authored synthetic bundle** in a throw-away temporary
directory: six canonical tables plus a ``source.lock.json``.  No real dataset,
no network and no committed fixture bytes are used.  The tests pin four
properties the adapter must guarantee:

* a valid synthetic bundle inventories and normalizes deterministically, keeps
  the stimulus/sampling/processing clock, provenance and missing/censored/
  saturated reasons, and re-normalizes identically after relocation;
* missing fields, wrong units, broken/duplicate primary keys, ragged rows,
  non-finite values and path traversal are rejected rather than coerced;
* tampered bytes and stale locks are rejected before any table is trusted;
* ``build_admission`` emits an official-loader-validated Stage I v1 manifest
  plus a **separate-digest** Stage J sidecar, and an incomplete evidence set
  yields a loadable NO_GO declaration instead of a fabricated GO.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from cytoweave.errors import ContractError
import cytoweave.stage_i_admission as admission
import cytoweave.stage_j_adapter as adapter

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


class AdapterCase(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory(prefix="stage-j-2-adapter-")
        self.addCleanup(self._temporary.cleanup)
        self.tmp = Path(self._temporary.name)

    def bundle(self, name: str = "data") -> SyntheticBundle:
        return SyntheticBundle(self.tmp / name).write()

    def normalize(self, builder: SyntheticBundle) -> adapter.NormalizedBundle:
        inventory = adapter.StageJAdapter.inspect(builder.root, builder.lock_path)
        return adapter.StageJAdapter.normalize(inventory)

    def assert_contract_error(
        self,
        action,
        codes=("E-SCHEMA-001", "E-REF-001", "E-UNIT-001", "E-CONTEXT-001", "E-NUM-001", "E-OBS-001", "E-TIME-001"),
    ) -> ContractError:
        with self.assertRaises(ContractError) as caught:
            action()
        observed = {item.code for item in caught.exception.report.errors}
        self.assertTrue(observed & set(codes), observed)
        return caught.exception


# ---------------------------------------------------------------------------
# Inventory and normalization


class InventoryAndNormalizationTests(AdapterCase):
    def test_inspect_reports_locked_files_tables_and_coverage(self):
        builder = self.bundle()
        inventory = adapter.StageJAdapter.inspect(builder.root, builder.lock_path)
        self.assertEqual(inventory.schema, adapter.INVENTORY_SCHEMA)
        self.assertTrue(inventory.complete)
        self.assertEqual(inventory.missing_tables, ())
        self.assertEqual(len(inventory.files), 6)
        self.assertEqual({item.table for item in inventory.tables}, set(adapter.TABLE_ORDER))
        self.assertEqual(inventory.lock.lock_id, "stage-j-2-synthetic")
        self.assertEqual(inventory.lock.source.accession, "SYNTH-J-2-BUNDLE")
        self.assertEqual(inventory.coverage["samples"], 18)
        self.assertEqual(inventory.coverage["readings"], 36)
        self.assertEqual(
            inventory.coverage["reading_status_counts"], {"observed": 36}
        )
        payload = inventory.to_dict()
        self.assertNotIn(str(self.tmp), json.dumps(payload, sort_keys=True))
        self.assertFalse(payload["network_used"])
        self.assertEqual(
            payload["disabled_gates"],
            [
                "real_data_binding_ready",
                "fit_ready",
                "identify_ready",
                "mechanism_claim_ready",
            ],
        )

    def test_normalize_is_deterministic_stable_and_relocatable(self):
        builder = self.bundle()
        first = self.normalize(builder)
        second = self.normalize(builder)
        self.assertEqual(first.digest, second.digest)
        self.assertEqual(first.to_dict(), second.to_dict())
        self.assertEqual(first.schema, adapter.BUNDLE_SCHEMA)
        self.assertEqual(first.time_unit, "min")
        self.assertEqual(first.arms, ("egf-10nM", "vehicle"))
        self.assertEqual(first.batches, ("B1", "B2"))
        self.assertEqual(first.time_grid, (0.0, 1.0, 4.0))
        self.assertEqual(len(first.events), 2)
        self.assertEqual(len(first.samples), 18)
        self.assertEqual(len(first.analytes), 2)
        self.assertEqual(len(first.readings), 36)
        self.assertEqual(len(first.calibration.curves), 4)
        self.assertEqual(
            [item.sample_id for item in first.samples],
            sorted(item.sample_id for item in first.samples),
        )
        self.assertEqual(
            [item.primary_key for item in first.readings],
            sorted(item.primary_key for item in first.readings),
        )

        relocated_root = self.tmp / "relocated"
        shutil.copytree(builder.root, relocated_root)
        relocated = self.normalize(SyntheticBundle(relocated_root))
        self.assertEqual(relocated.digest, first.digest)
        self.assertEqual(relocated.to_dict(), first.to_dict())

    def test_normalize_keeps_missing_censored_saturated_reasons_and_provenance(self):
        builder = self.bundle()
        builder.readings[0].update(
            {"status": "left_censored", "reason": "below_lod", "value": "0.2"}
        )
        builder.readings[2].update(
            {"status": "saturated", "reason": "above_uloq", "value": "250000.0"}
        )
        builder.readings[4].update(
            {"status": "missing", "reason": "not_measured", "value": "", "calibration_id": ""}
        )
        builder.write()
        bundle = self.normalize(builder)
        by_key = {item.primary_key: item for item in bundle.readings}
        censored = by_key[(builder.readings[0]["sample_id"], "A1", "T1")]
        saturated = by_key[(builder.readings[2]["sample_id"], "A1", "T1")]
        missing = by_key[(builder.readings[4]["sample_id"], "A1", "T1")]
        self.assertEqual((censored.status, censored.reason), ("left_censored", "below_lod"))
        self.assertEqual((saturated.status, saturated.reason), ("saturated", "above_uloq"))
        self.assertEqual((missing.status, missing.reason), ("missing", "not_measured"))
        self.assertIsNone(missing.value)
        self.assertEqual(censored.source_row, "raw/readings.tsv:2")
        self.assertEqual(
            bundle.coverage["reading_status_counts"],
            {"left_censored": 1, "missing": 1, "observed": 33, "saturated": 1},
        )
        # The sample clock keeps all three roles separate.
        sample = bundle.sample(builder.samples[0]["sample_id"])
        self.assertEqual(
            (sample.stimulus_time, sample.sampling_time, sample.processing_time),
            (0.0, 0.0, 5.0),
        )
        self.assertTrue(sample.biological_unit_id)
        self.assertTrue(sample.split_block_id)
        self.assertTrue(sample.plex_id)

    def test_calibration_transfer_is_bound_to_a_locked_approval_file(self):
        builder = self.bundle()
        approval = _json_bytes({"schema": "cytoweave.stage_j.transfer_approval/v1"})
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
                "scope": "A1 batch B2 anchored by B1 external curve",
            }
        ]
        builder.write()
        bundle = self.normalize(builder)
        self.assertEqual(len(bundle.calibration.transfers), 1)
        transfer = bundle.calibration.transfers[0]
        self.assertEqual(transfer.anchor_calibration_id, "CAL-A1-B1")
        with self.assertRaises(ContractError):
            # An un-locked approval file cannot be used by a transfer.
            builder.extra_files.clear()
            (builder.root / "approval" / "transfer.json").unlink()
            builder.calibration["transfers"][0]["approval_file_id"] = "missing_approval"
            builder.write()
            self.normalize(builder)


# ---------------------------------------------------------------------------
# Strict rejections


class StrictRejectionTests(AdapterCase):
    def test_primary_keys_and_dangling_references_are_rejected(self):
        cases = {
            "duplicate sample": lambda builder: builder.samples[1].update(
                sample_id=builder.samples[0]["sample_id"]
            ),
            "duplicate reading key": lambda builder: builder.readings[1].update(
                sample_id=builder.readings[0]["sample_id"],
                analyte_id=builder.readings[0]["analyte_id"],
                technical_id=builder.readings[0]["technical_id"],
            ),
            "dangling arm": lambda builder: builder.samples[0].update(arm_id="unknown-arm"),
            "dangling analyte": lambda builder: builder.readings[0].update(analyte_id="Z9"),
            "dangling control": lambda builder: builder.events[1].update(
                control_arm_id="missing-arm"
            ),
            "cross-context sample": lambda builder: builder.samples[0].update(
                context_id="OTHER-CONTEXT"
            ),
            "dropped sample rows": lambda builder: setattr(
                builder,
                "readings",
                [
                    item
                    for item in builder.readings
                    if item["sample_id"] != builder.samples[0]["sample_id"]
                ],
            ),
        }
        for name, mutate in cases.items():
            with self.subTest(case=name):
                builder = SyntheticBundle(self.tmp / name.replace(" ", "-"))
                builder.write()
                mutate(builder)
                builder.write()
                self.assert_contract_error(lambda: self.normalize(builder))

    def test_missing_field_wrong_unit_and_ragged_rows_are_rejected(self):
        missing = self.bundle("missing-field")
        lines = (missing.root / "samples.tsv").read_text(encoding="utf-8").splitlines()
        header = lines[0].split("\t")
        index = header.index("split_block_id")
        lines = [
            "\t".join(cell for position, cell in enumerate(line.split("\t")) if position != index)
            for line in lines
        ]
        (missing.root / "samples.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
        missing.rebuild_lock()
        self.assert_contract_error(lambda: self.normalize(missing))

        cases = {
            "unit mismatch": lambda b: b.readings[0].update(unit="nM"),
            "non-finite value": lambda b: b.readings[0].update(value="nan"),
            "missing with value": lambda b: b.readings[0].update(
                status="missing", reason="not_measured"
            ),
            "observed with reason": lambda b: b.readings[0].update(reason="below_lod"),
            "invalid censoring reason": lambda b: b.readings[0].update(
                status="left_censored", reason="not_measured"
            ),
            "absolute provenance": lambda b: b.readings[0].update(
                source_row="/Users/secret/readings.tsv:1"
            ),
            "traversal provenance": lambda b: b.readings[0].update(
                source_row="../outside/readings.tsv:1"
            ),
            "event unit mismatch": lambda b: b.events[1].update(event_unit="nM"),
            "unparseable unit": lambda b: b.analytes[0].update(observed_unit="not-a-unit"),
            "unknown calibration binding": lambda b: b.readings[0].update(
                calibration_id="CAL-UNKNOWN"
            ),
        }
        for name, mutate in cases.items():
            with self.subTest(case=name):
                builder = SyntheticBundle(self.tmp / name.replace(" ", "-"))
                builder.write()
                mutate(builder)
                builder.write()
                self.assert_contract_error(lambda: self.normalize(builder))

        ragged = self.bundle("ragged")
        lines = (ragged.root / "samples.tsv").read_text(encoding="utf-8").splitlines()
        lines[1] += "\textra-field"
        (ragged.root / "samples.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
        ragged.rebuild_lock()
        self.assert_contract_error(
            lambda: adapter.StageJAdapter.inspect(ragged.root, ragged.lock_path)
        )

    def test_tampered_bytes_and_stale_lock_are_rejected(self):
        tampered = self.bundle("tampered")
        raw = (tampered.root / "readings.tsv").read_bytes()
        (tampered.root / "readings.tsv").write_bytes(raw + b"tampered\n")
        error = self.assert_contract_error(
            lambda: adapter.StageJAdapter.inspect(tampered.root, tampered.lock_path)
        )
        self.assertEqual(error.report.errors[0].code, "E-REF-001")

        stale = self.bundle("stale")
        lock = json.loads(stale.lock_path.read_text(encoding="utf-8"))
        lock["files"][0]["sha256"] = "0" * 64
        stale.lock_path.write_bytes(_json_bytes(lock))
        self.assert_contract_error(
            lambda: adapter.StageJAdapter.inspect(stale.root, stale.lock_path),
            codes=("E-REF-001",),
        )

        stale_inventory = self.bundle("stale-inventory")
        inventory = adapter.StageJAdapter.inspect(stale_inventory.root, stale_inventory.lock_path)
        raw = (stale_inventory.root / "samples.tsv").read_bytes()
        (stale_inventory.root / "samples.tsv").write_bytes(raw + b"\n")
        self.assert_contract_error(
            lambda: adapter.StageJAdapter.normalize(inventory), codes=("E-REF-001",)
        )

    def test_lock_path_traversal_is_rejected(self):
        builder = self.bundle("traversal")
        lock = json.loads(builder.lock_path.read_text(encoding="utf-8"))
        lock["files"][0]["path"] = "../escape.tsv"
        builder.lock_path.write_bytes(_json_bytes(lock))
        self.assert_contract_error(
            lambda: adapter.StageJAdapter.inspect(builder.root, builder.lock_path)
        )

    def test_missing_table_is_inventoried_but_not_normalized(self):
        builder = self.bundle("missing-table")
        lock = json.loads(builder.lock_path.read_text(encoding="utf-8"))
        lock["files"] = [item for item in lock["files"] if item["path"] != "calibration.json"]
        builder.lock_path.write_bytes(_json_bytes(lock))
        (builder.root / "calibration.json").unlink()
        inventory = adapter.StageJAdapter.inspect(builder.root, builder.lock_path)
        self.assertFalse(inventory.complete)
        self.assertEqual(inventory.missing_tables, ("calibration",))
        self.assert_contract_error(
            lambda: adapter.StageJAdapter.normalize(inventory), codes=("E-REF-001",)
        )


# ---------------------------------------------------------------------------
# build_admission


class BuildAdmissionTests(AdapterCase):
    def test_build_admission_loads_via_the_official_stage_i_loader(self):
        builder = self.bundle()
        bundle = self.normalize(builder)
        request = complete_request()
        materialized = adapter.StageJAdapter.build_admission(
            bundle, request, output_dir=self.tmp / "admission"
        )
        self.assertEqual(materialized.schema, adapter.ADMISSION_DIRECTORY_SCHEMA)
        self.assertEqual(materialized.bundle_digest, bundle.digest)
        self.assertEqual(materialized.reviewed_request_digest, request.digest)
        self.assertNotEqual(materialized.manifest_digest, materialized.sidecar_digest)
        self.assertNotEqual(materialized.manifest_sha256, materialized.sidecar_sha256)
        self.assertEqual(materialized.prerequisites.preregistration_digest, request.preregistration.digest)

        manifest = admission.load_admission_manifest(materialized.manifest_path)
        self.assertEqual(manifest.digest, materialized.manifest_digest)
        self.assertEqual(manifest.manifest_id, "stage-j-g4-stage-j-2-synthetic")
        self.assertEqual(
            tuple(manifest.payload["policy"]["required_checks"]), admission.CHECK_IDS
        )
        self.assertTrue(manifest.payload["policy"]["require_external_calibration_anchor"])
        self.assertTrue(manifest.payload["policy"]["require_preregister"])
        self.assertIsNone(manifest.payload["preregistration"]["target_fit_started_at"])
        sidecar = adapter.load_prerequisites(materialized.sidecar_path)
        self.assertEqual(sidecar.digest, materialized.sidecar_digest)
        self.assertEqual(sidecar.manifest_digest, manifest.digest)
        self.assertEqual(sidecar.bundle_digest, bundle.digest)
        self.assertEqual(sidecar.lock_id, bundle.lock.lock_id)
        report = materialized.evaluate_g4()
        self.assertTrue(report.go, report.blockers)
        self.assertEqual(report.decision, admission.DECISION_GO)
        self.assertTrue((self.tmp / "admission" / "evidence" / "raw_source.tsv").is_file())
        payload = materialized.to_dict()
        text = json.dumps(payload, sort_keys=True)
        self.assertNotIn(str(self.tmp), text)
        self.assertNotIn(str(ROOT), text)
        self.assertEqual(payload["manifest"], "manifest.json")

    def test_build_admission_is_byte_deterministic_and_sidecar_tamper_is_rejected(self):
        builder = self.bundle("deterministic")
        bundle = self.normalize(builder)
        request = complete_request()
        first = adapter.StageJAdapter.build_admission(
            bundle, request, output_dir=self.tmp / "deterministic-a"
        )
        second = adapter.StageJAdapter.build_admission(
            bundle, request, output_dir=self.tmp / "deterministic-b"
        )
        self.assertEqual(first.manifest_sha256, second.manifest_sha256)
        self.assertEqual(first.sidecar_sha256, second.sidecar_sha256)
        self.assertEqual(first.manifest_digest, second.manifest_digest)
        self.assertEqual(first.sidecar_digest, second.sidecar_digest)
        # A tampered sidecar no longer recomputes its own content digest.
        sidecar_path = Path(first.sidecar_path)
        payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
        payload["preregistration"]["window"]["end"] = 999.0
        sidecar_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        self.assert_contract_error(
            lambda: adapter.load_prerequisites(sidecar_path), codes=("E-REF-001", "E-SCHEMA-001")
        )

    def test_incomplete_evidence_builds_a_loadable_no_go_manifest(self):
        builder = self.bundle("incomplete")
        bundle = self.normalize(builder)
        request = complete_request()
        request = adapter.ReviewedRequest(
            **{
                **{name: getattr(request, name) for name in (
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
                )},
                "evidence": adapter.StageJEvidenceDeclaration(),
            }
        )
        materialized = adapter.StageJAdapter.build_admission(
            bundle, request, output_dir=self.tmp / "incomplete-admission"
        )
        report = materialized.evaluate_g4()
        self.assertEqual(report.decision, admission.DECISION_NO_GO)
        self.assertIn("EVIDENCE", report.failed_checks)
        self.assertFalse(report.go)
        self.assertEqual(
            admission.load_admission_manifest(materialized.manifest_path).digest,
            materialized.manifest_digest,
        )

    def test_build_admission_rejects_a_mutated_bundle(self):
        builder = self.bundle("mutated")
        bundle = self.normalize(builder)
        (builder.root / "readings.tsv").write_bytes(
            (builder.root / "readings.tsv").read_bytes() + b"tampered\n"
        )
        self.assert_contract_error(
            lambda: adapter.StageJAdapter.build_admission(
                bundle, complete_request(), output_dir=self.tmp / "mutated-admission"
            ),
            codes=("E-REF-001",),
        )


# ---------------------------------------------------------------------------
# Declaration-only boundary


class DeclarationOnlyBoundaryTests(AdapterCase):
    def test_adapter_never_imports_a_numeric_backend(self):
        source = (ROOT / "src" / "cytoweave" / "stage_j_adapter.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        forbidden = {"numpy", "scipy", "cytoweave.backends", "cytoweave.inference"}
        self.assertFalse(imported & forbidden, imported & forbidden)
        self.assertNotIn("fit(", source)
        self.assertNotIn("likelihood(", source)


if __name__ == "__main__":  # pragma: no cover - manual entry point
    unittest.main()
