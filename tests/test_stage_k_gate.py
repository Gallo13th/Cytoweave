"""Stage K-2 relative admission gate, preregistration freeze and evaluation lock.

The tests pin the properties the Stage K-2 gate must guarantee (design
``docs/design/stage-k-relative-data-discovery.md`` §2/§6):

* a complete self-authored synthetic relative bundle with the four
  ``CALIBRATION=RELATIVE_ONLY`` sub-checks all ``PASS`` is the *only* path to
  ``GO``; it opens ``relative_fit_ready`` and numeric entry while the absolute
  ``fit_ready`` / ``identify_ready`` gates stay false on ``GO`` and ``NO_GO``
  alike;
* each calibration sub-check, when missing, is ``NOT_TESTABLE`` (hence
  ``NO_GO``) and, when tampered with, is ``FAIL`` with its own blocker; the
  missing per-input linearity evidence is ``NO_GO`` *by design* because the K-1
  author-processed table cannot verify the panel response range;
* a stale/foreign/replayed start receipt, a missing receipt, a foreign E05
  evaluation lock and a preregistration that already records a target-fit start
  are all rejected;
* cross-panel requests/preregistrations, foreign out-of-range ledger entries,
  shared cultures crossing the train/replicate-holdout boundary, technical
  groups spanning cultures and a split plan that differs from the frozen
  preregistration are rejected as leakage;
* a refused report cannot reach any numeric action (compile / simulate /
  likelihood / candidates / fit / rank / design order) and never calls the
  supplied operation; a forged absolute/relaxed report is refused at
  construction;
* the report is content-addressed and deterministic, carries no local path and
  never uses the network.

All negative cases operate on frozen in-memory variants rebuilt from the
committed fixture; the committed fixture bytes are never modified.
"""

from __future__ import annotations

import ast
import json
import socket
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from cytoweave.errors import ContractError, TestStatus
from cytoweave.specs import stable_digest
import cytoweave.stage_k_gate as gate
import cytoweave.stage_k_model as model


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "stage_k_gate"
MODULE_PATH = ROOT / "src" / "cytoweave" / "stage_k_gate.py"

GO = "GO"
NO_GO = "NO_GO"
STARTED_AT = "2026-12-03T08:00:00+08:00"

#: The four CALIBRATION=RELATIVE_ONLY sub-checks and their evidence sections.
SECTION_BY_SUBCHECK = {
    "MATCHED_UNTREATED": "matched_untreated",
    "NORMALIZATION_PROTOCOL": "normalization_protocol",
    "LINEAR_RANGE_QC": "linear_range_qc",
    "REPLICATE_STRUCTURE": "replicate_structure",
}

#: Pinned digests of the committed self-authored CC0 metadata fixture.  A
#: change here means the fixture was regenerated deliberately.
PINNED_FIXTURE_DIGESTS = {
    "README.md": "34d88db28d4e61ec6cae22860a0e1ab77c2fde6b815d3d8291952ecd92311b1f",
    "manifest.json": "0418ab8c8b2f9ba8c5cb766851db1a2ddaca81138466a7eb0f9ea636a18debb1",
    "preregistration.json": "a4f5c9eb2990b090f17007962ee5f5d2f3470aedb65cea3c423c95c0821be6d8",
    "relative_evidence.json": "b2ef98e7f2ef875e56c8fba3efc74b40ec3b6b4e5cf8a4ad54c1c84032accfd7",
    "relative_request.json": "ca003d0915cb7c18dac261dc3b619745c7acc26c4fede8af548f0f391ee3c4cd",
    "start_receipt.json": "95c481b48a1376c0e2f1dde2e771a5e288bb248a75ab4ba6d656825dc9f9c5e8",
}

#: Modules a pure admission gate must never import.
NETWORK_MODULES = frozenset(
    {"socket", "ssl", "http", "urllib", "ftplib", "requests", "aiohttp", "httpx", "asyncio"}
)

#: Archive/real-data payload identifiers that the self-authored fixture must not
#: carry.  The README only *mentions* that no PRIDE archive member is present, so
#: the archive name itself is not a marker.
ARCHIVE_MARKERS = ("PXD062515", "dc0ed9f2", "MOESM4", "EMBO")


def _receipt(products, evidence, preregistration, request, **overrides):
    """Build a controlled start receipt binding the given artifacts."""

    payload = {
        "schema": gate.START_RECEIPT_SCHEMA,
        "receipt_id": "stage-k-2-start-receipt-001",
        "started_at": STARTED_AT,
        "registered_digest": preregistration.digest,
        "request_digest": request.digest,
        "evidence_digest": gate.evidence_binding_digest(products, evidence),
        "approval_digest": request.approval_digest,
        "reviewer": "maintainer:stage-k-2",
    }
    payload.update(overrides)
    return gate.StageKStartReceipt(**payload)


def _rebind_evidence(inputs, evidence):
    """Replace the evidence set and rebuild the receipt that binds it."""

    return inputs.updated(
        evidence=evidence,
        receipt=_receipt(inputs.products, evidence, inputs.preregistration, inputs.request),
    )


def _mutate_evidence(inputs, mutate):
    """Return admission inputs whose evidence is mutated then correctly re-bound."""

    payload = inputs.evidence.to_dict()
    mutate(payload)
    return _rebind_evidence(inputs, gate.RelativeEvidence.from_dict(payload))


def _subcheck(report, subcheck_id):
    for item in report.check(gate.CALIBRATION_CHECK_ID).observed["subchecks"]:
        if item["subcheck_id"] == subcheck_id:
            return item
    raise AssertionError(f"sub-check {subcheck_id!r} not reported")


def _subcheck_status(report, subcheck_id):
    return report.check(gate.CALIBRATION_CHECK_ID).observed["subcheck_statuses"][subcheck_id]


class GateTestCase(unittest.TestCase):
    """Shared fixture loading plus the rejection assertions."""

    @classmethod
    def setUpClass(cls):
        cls.inputs = gate.load_admission_inputs()

    def evaluate(self, inputs=None):
        return gate.evaluate_relative_admission(self.inputs if inputs is None else inputs)

    def assert_no_go(self, inputs, check_id, blocker=None):
        report = self.evaluate(inputs)
        self.assertEqual(report.decision, NO_GO)
        self.assertFalse(report.relative_fit_ready)
        self.assertFalse(report.numeric_entry_allowed)
        self.assertFalse(report.fit_ready)
        self.assertFalse(report.identify_ready)
        self.assertFalse(report.relative_edge_claim_ready)
        self.assertIn(check_id, report.failed_checks)
        if blocker is not None:
            self.assertIn(blocker, report.check(check_id).blocker)
        return report


# ---------------------------------------------------------------------------
# Committed fixture integrity


class FixtureIntegrityTests(unittest.TestCase):
    def test_committed_fixture_is_byte_deterministic(self):
        self.assertTrue(FIXTURES.is_dir())
        self.assertEqual(dict(gate.fixture_digests()), PINNED_FIXTURE_DIGESTS)
        check = gate.check_fixture()
        self.assertEqual(check["schema"], gate.FIXTURE_CHECK_SCHEMA)
        self.assertEqual(check["status"], "ok")
        self.assertEqual(check["files"], len(gate.FIXTURE_MEMBERS))
        self.assertEqual(check["file_names"], sorted(gate.FIXTURE_MEMBERS))
        self.assertEqual(check["missing"], [])
        self.assertEqual(check["undeclared"], [])
        self.assertEqual(check["mismatched"], [])
        self.assertEqual(check["errors"], [])
        self.assertEqual(dict(check["digests"]), PINNED_FIXTURE_DIGESTS)
        self.assertIs(check["network_used"], False)
        self.assertIs(check["writes_data"], False)
        self.assertEqual(check["fixture_dir"], FIXTURES.name)

    def test_fixture_rebuild_in_memory_matches_committed_bytes(self):
        payload = gate.build_fixture_payload()
        self.assertEqual(sorted(payload), sorted(gate.FIXTURE_MEMBERS))
        self.assertEqual(
            {name: payload[name] for name in sorted(payload)},
            {name: (FIXTURES / name).read_bytes() for name in sorted(payload)},
        )
        rebuilt = {name: json.loads(payload[name]) for name in payload if name.endswith(".json")}
        self.assertEqual(rebuilt["manifest.json"]["schema"], gate.FIXTURE_SCHEMA)
        self.assertEqual(rebuilt["manifest.json"]["fixture_id"], gate.FIXTURE_ID)
        self.assertEqual(rebuilt["manifest.json"]["fixture_version"], gate.FIXTURE_VERSION)

    def test_fixture_rebuild_round_trips_through_loaders(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "stage_k_gate"
            written = gate.write_fixture(base)
            self.assertEqual(dict(written), PINNED_FIXTURE_DIGESTS)
            self.assertEqual(dict(gate.fixture_digests(base)), PINNED_FIXTURE_DIGESTS)
            self.assertEqual(gate.check_fixture(base)["status"], "ok")
            rebuilt_inputs = gate.load_admission_inputs(base)
            rebuilt_report = gate.evaluate_relative_admission(rebuilt_inputs)
            committed_report = gate.evaluate_relative_admission(gate.load_admission_inputs())
            self.assertEqual(rebuilt_report.decision, GO)
            self.assertEqual(rebuilt_report.report_digest, committed_report.report_digest)

    def test_committed_fixture_is_metadata_only(self):
        payload = gate.build_fixture_payload()
        for name in gate.FIXTURE_MEMBERS:
            raw = payload[name]
            self.assertTrue(name.endswith((".json", ".md")), name)
            text = raw.decode("utf-8")
            for marker in gate.LOCAL_PATH_MARKERS:
                self.assertNotIn(marker, text, f"{name} leaks the local path marker {marker!r}")
            for marker in ARCHIVE_MARKERS:
                self.assertNotIn(marker, text, f"{name} carries the archive identifier {marker!r}")
        manifest = json.loads(payload["manifest.json"])
        self.assertEqual(manifest["schema"], gate.FIXTURE_SCHEMA)
        self.assertEqual(manifest["fixture_id"], gate.FIXTURE_ID)
        self.assertEqual(manifest["data_provenance"], "self_authored_synthetic")
        self.assertIs(manifest["real_data"], False)
        self.assertIs(manifest["network_used"], False)
        claims = manifest["claims"]
        self.assertIs(claims["relative_only"], True)
        for name in ("absolute_concentrations", "absolute_kinetics", "fit_evaluated",
                     "identify_evaluated", "hidden_truth_loaded", "numeric_entry_default_open"):
            self.assertIs(claims[name], False, name)
        counts = manifest["counts"]
        inputs = gate.load_admission_inputs()
        self.assertEqual(counts["checks"], len(gate.CHECK_IDS))
        self.assertEqual(counts["calibration_subchecks"], len(gate.CALIBRATION_SUBCHECK_IDS))
        self.assertEqual(counts["candidates"], len(model.CANDIDATE_IDS))
        self.assertEqual(counts["structures"], len(model.STRUCTURE_IDS))
        self.assertEqual(counts["panel_sites"], len(inputs.products.panel_site_ids))
        self.assertEqual(counts["samples"], len(inputs.products.sample_keys))
        self.assertEqual(counts["panel_cells"], len(inputs.products.panel_rows))
        self.assertEqual(
            counts["split_counts"],
            {name: len(inputs.preregistration.splits[name]) for name in model.SPLITS},
        )
        self.assertEqual(
            [entry["sha256"] for entry in manifest["files"]],
            [PINNED_FIXTURE_DIGESTS[entry["path"]] for entry in manifest["files"]],
        )

    def test_tampered_fixture_member_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "stage_k_gate"
            gate.write_fixture(base)
            evidence_path = base / "relative_evidence.json"
            raw = evidence_path.read_bytes()
            tampered = raw.replace(b'"reviewer": "maintainer:stage-k-2"', b'"reviewer": "intruder:stage-k-2"')
            self.assertNotEqual(tampered, raw)
            evidence_path.write_bytes(tampered)
            with self.assertRaises(ContractError) as caught:
                gate.load_admission_inputs(base)
            self.assertEqual(caught.exception.report.errors[0].code, "E-REF-001")
            self.assertIn("relative_evidence.json", caught.exception.report.errors[0].path)
            self.assertEqual(gate.check_fixture(base)["status"], "mismatch")
            self.assertEqual(gate.check_fixture(base)["mismatched"], ["relative_evidence.json"])

    def test_tampered_manifest_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "stage_k_gate"
            gate.write_fixture(base)
            manifest_path = base / "manifest.json"
            raw = manifest_path.read_bytes()
            tampered = raw.replace(b'"network_used": false', b'"network_used": true', 1)
            self.assertNotEqual(tampered, raw)
            manifest_path.write_bytes(tampered)
            with self.assertRaises(ContractError) as caught:
                gate.load_admission_inputs(base)
            self.assertEqual(caught.exception.report.errors[0].code, "E-SCHEMA-001")
            self.assertIn("/fixture/manifest.json", caught.exception.report.errors[0].path)

    def test_loaders_reject_a_tampered_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "stage_k_gate"
            gate.write_fixture(base)
            evidence_path = base / "relative_evidence.json"
            artifact = json.loads(evidence_path.read_bytes())
            self.assertEqual(
                gate.load_relative_evidence(evidence_path).digest,
                gate.load_admission_inputs(base).evidence.digest,
            )
            artifact["reviewer"] = "intruder:stage-k-2"
            tampered = Path(tmp) / "tampered_evidence.json"
            tampered.write_text(
                json.dumps(artifact, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ContractError) as caught:
                gate.load_relative_evidence(tampered)
            self.assertEqual(caught.exception.report.errors[0].code, "E-SERIAL-001")
            self.assertIn("evidence_digest", caught.exception.report.errors[0].path)


# ---------------------------------------------------------------------------
# Relative GO admission


class GoAdmissionTests(GateTestCase):
    def test_complete_relative_bundle_is_go(self):
        report = self.evaluate()
        self.assertEqual(report.schema, gate.ADMISSION_REPORT_SCHEMA)
        self.assertEqual(report.decision, GO)
        self.assertEqual(report.claim_scope, "RELATIVE_ONLY")
        self.assertEqual(report.calibration_mode, gate.CALIBRATION_MODE)
        self.assertEqual(report.code_version, gate.CODE_VERSION)
        self.assertIs(report.real_data, False)
        self.assertEqual(report.status, TestStatus.PASS)
        self.assertEqual(report.failed_checks, ())
        self.assertEqual(report.blockers, ())
        self.assertEqual(report.remedies, ())
        self.assertIs(report.relative_fit_ready, True)
        self.assertIs(report.numeric_entry_allowed, True)
        self.assertIs(report.relative_edge_claim_ready, False)
        self.assertIs(report.fit_ready, False)
        self.assertIs(report.identify_ready, False)
        self.assertTrue(report.go)
        self.assertTrue(report.ok)

    def test_check_order_is_the_canonical_stage_j_v1_order(self):
        report = self.evaluate()
        self.assertEqual(
            tuple(item.check_id for item in report.checks),
            (
                "BYTES_LICENSE",
                "CONTEXT_NO_STITCH",
                "TIME",
                "INTERVENTION",
                "REPLICATES",
                "CALIBRATION",
                "PREREGISTER",
                "EVIDENCE",
            ),
        )
        self.assertEqual(tuple(item.check_id for item in report.checks), gate.CHECK_IDS)

    def test_calibration_reports_four_passing_relative_only_subchecks(self):
        report = self.evaluate()
        calibration = report.check("CALIBRATION")
        self.assertEqual(calibration.status, TestStatus.PASS)
        self.assertEqual(calibration.observed["mode"], "RELATIVE_ONLY")
        self.assertEqual(calibration.required["mode"], "RELATIVE_ONLY")
        self.assertEqual(tuple(calibration.required["subchecks"]), gate.CALIBRATION_SUBCHECK_IDS)
        self.assertIs(calibration.required["all_subchecks_pass"], True)
        self.assertIs(calibration.required["absolute_anchor_required"], False)
        subchecks = calibration.observed["subchecks"]
        self.assertEqual(
            tuple(item["subcheck_id"] for item in subchecks), gate.CALIBRATION_SUBCHECK_IDS
        )
        for item in subchecks:
            self.assertEqual(item["status"], "PASS", item["subcheck_id"])
            self.assertNotEqual(item["evidence_digest"], "", item["subcheck_id"])
            self.assertEqual(item["blocker"], "", item["subcheck_id"])
        self.assertEqual(
            calibration.observed["subcheck_statuses"],
            {subcheck_id: "PASS" for subcheck_id in gate.CALIBRATION_SUBCHECK_IDS},
        )

    def test_absolute_gates_stay_disabled_on_go(self):
        report = self.evaluate()
        payload = report.to_dict()
        self.assertIs(payload["fit_ready"], False)
        self.assertIs(payload["identify_ready"], False)
        self.assertIs(payload["relative_edge_claim_ready"], False)
        self.assertIs(payload["hidden_truth_loaded"], False)
        self.assertIs(payload["network_used"], False)
        self.assertIs(payload["writes_data"], False)
        for name in ("fit_ready", "identify_ready", "mechanism_claim_ready"):
            self.assertIn(name, payload["disabled_absolute_gates"])

    def test_report_binds_the_frozen_inputs(self):
        inputs = self.inputs
        report = self.evaluate()
        self.assertEqual(report.products_digest, inputs.products.products_digest)
        self.assertEqual(report.dataset_sha256, inputs.products.dataset_sha256)
        self.assertEqual(report.source_lock_sha256, inputs.products.source_lock_sha256)
        self.assertEqual(report.qc_manifest_sha256, inputs.products.qc_manifest_sha256)
        self.assertEqual(report.sample_map_sha256, inputs.products.digests["sample_map.tsv"])
        self.assertEqual(report.normalized_panel_sha256, inputs.products.digests["normalized_panel.tsv"])
        self.assertEqual(report.evidence_digest, inputs.evidence.digest)
        self.assertEqual(report.request_digest, inputs.request.digest)
        self.assertEqual(report.approval_digest, inputs.request.approval_digest)
        self.assertEqual(report.preregistration_digest, inputs.preregistration.digest)
        self.assertIsNotNone(inputs.receipt)
        self.assertEqual(report.receipt_digest, inputs.receipt.digest)
        self.assertEqual(report.evaluation_lock_digest, inputs.evaluation_lock.digest)
        self.assertEqual(report.edge_table_sha256, inputs.network.edge_table_sha256)
        self.assertEqual(report.training_view_digest, inputs.network.training_view.digest)
        self.assertEqual(report.hidden_truth_digest, inputs.network.hidden_truth_digest)

    def test_report_digest_is_content_addressed_and_deterministic(self):
        first = gate.evaluate_relative_admission(gate.load_admission_inputs())
        second = gate.evaluate_relative_admission(gate.load_admission_inputs())
        self.assertEqual(first.report_digest, second.report_digest)
        self.assertEqual(first.to_dict(), second.to_dict())
        self.assertEqual(first.digest, first.report_digest)
        content = first.to_dict()
        for key in ("status", "failed_checks", "report_digest"):
            content.pop(key)
        self.assertEqual(stable_digest(content), first.report_digest)
        # A different decision has a different content digest.
        no_linear = _mutate_evidence(self.inputs, lambda payload: payload.__setitem__("linear_range_qc", None))
        refused = gate.evaluate_relative_admission(no_linear)
        self.assertEqual(refused.decision, NO_GO)
        self.assertNotEqual(refused.report_digest, first.report_digest)

    def test_report_serializes_without_local_paths(self):
        blob = json.dumps(self.evaluate().to_dict(), sort_keys=True)
        for marker in gate.LOCAL_PATH_MARKERS:
            self.assertNotIn(marker, blob)
        self.assertNotIn(str(ROOT), blob)
        self.assertNotIn(FIXTURES.name + "/", blob)

    def test_evaluation_opens_no_network_connection(self):
        def refuse(*args, **kwargs):
            raise AssertionError("the Stage K-2 gate must never open a network connection")

        with mock.patch.object(socket, "socket", side_effect=refuse), mock.patch.object(
            socket, "create_connection", side_effect=refuse
        ), mock.patch("urllib.request.urlopen", side_effect=refuse):
            report = self.evaluate()
        self.assertEqual(report.decision, GO)


# ---------------------------------------------------------------------------
# CALIBRATION=RELATIVE_ONLY rejection paths


class CalibrationRejectionTests(GateTestCase):
    def test_missing_calibration_evidence_is_not_testable_no_go(self):
        expected_blockers = {
            "MATCHED_UNTREATED": "no matched-untreated evidence section",
            "NORMALIZATION_PROTOCOL": "no normalization-protocol evidence section",
            "LINEAR_RANGE_QC": "no per-input linearity evidence",
            "REPLICATE_STRUCTURE": "no replicate-structure evidence section",
        }
        for subcheck_id, section in SECTION_BY_SUBCHECK.items():
            with self.subTest(subcheck=subcheck_id):
                inputs = _mutate_evidence(
                    self.inputs, lambda payload, name=section: payload.__setitem__(name, None)
                )
                report = self.evaluate(inputs)
                self.assertEqual(report.decision, NO_GO)
                self.assertIn(gate.CALIBRATION_CHECK_ID, report.failed_checks)
                self.assertEqual(_subcheck_status(report, subcheck_id), "NOT_TESTABLE")
                self.assertEqual(report.check("CALIBRATION").status, TestStatus.NOT_TESTABLE)
                self.assertEqual(report.status, TestStatus.NOT_TESTABLE)
                self.assertIn(expected_blockers[subcheck_id], _subcheck(report, subcheck_id)["blocker"])
                self.assertFalse(report.relative_fit_ready)
                self.assertFalse(report.numeric_entry_allowed)

    def test_tampered_calibration_evidence_fails_no_go(self):
        def reverse_normalization_order(payload):
            payload["normalization_protocol"]["order"] = list(
                reversed(payload["normalization_protocol"]["order"])
            )

        def bump_available_controls(payload):
            per_site = payload["matched_untreated"]["per_site"]
            site = sorted(per_site)[0]
            per_site[site]["available_controls"] += 1

        def break_in_range_mask(payload):
            payload["linear_range_qc"]["in_range_mask_sha256"] = "0" * 64

        def break_raw_grid(payload):
            payload["replicate_structure"]["raw_grid"]["samples"] = 29

        cases = {
            "MATCHED_UNTREATED": (bump_available_controls, "declared available controls"),
            "NORMALIZATION_PROTOCOL": (reverse_normalization_order, "transform order differs"),
            "LINEAR_RANGE_QC": (break_in_range_mask, "in-range mask digest differs"),
            "REPLICATE_STRUCTURE": (break_raw_grid, "raw replicate grid sample count is wrong"),
        }
        for subcheck_id, (mutate, blocker) in cases.items():
            with self.subTest(subcheck=subcheck_id):
                report = self.evaluate(_mutate_evidence(self.inputs, mutate))
                self.assertEqual(report.decision, NO_GO)
                self.assertIn(gate.CALIBRATION_CHECK_ID, report.failed_checks)
                self.assertEqual(report.check("CALIBRATION").status, TestStatus.FAIL)
                self.assertEqual(_subcheck_status(report, subcheck_id), "FAIL")
                self.assertIn(blocker, _subcheck(report, subcheck_id)["blocker"])
                self.assertEqual(report.status, TestStatus.FAIL)

    def test_normalization_intensity_unit_tamper_is_rejected(self):
        report = self.evaluate(
            _mutate_evidence(
                self.inputs,
                lambda payload: payload["normalization_protocol"].__setitem__(
                    "intensity_unit", "absolute_concentration"
                ),
            )
        )
        self.assertEqual(report.decision, NO_GO)
        self.assertEqual(_subcheck_status(report, "NORMALIZATION_PROTOCOL"), "FAIL")
        self.assertIn("intensity unit differs", _subcheck(report, "NORMALIZATION_PROTOCOL")["blocker"])

    def test_no_linear_evidence_is_not_testable_by_design(self):
        inputs = _mutate_evidence(self.inputs, lambda payload: payload.__setitem__("linear_range_qc", None))
        report = self.evaluate(inputs)
        self.assertEqual(report.decision, NO_GO)
        self.assertEqual(report.status, TestStatus.NOT_TESTABLE)
        calibration = report.check("CALIBRATION")
        self.assertEqual(calibration.status, TestStatus.NOT_TESTABLE)
        linear = _subcheck(report, "LINEAR_RANGE_QC")
        self.assertEqual(linear["status"], "NOT_TESTABLE")
        self.assertIn("NO_GO by design", linear["blocker"])
        self.assertEqual(linear["observed"]["k1_status"], "NOT_EVALUATED_AT_K1")
        for other in ("MATCHED_UNTREATED", "NORMALIZATION_PROTOCOL", "REPLICATE_STRUCTURE"):
            self.assertEqual(_subcheck_status(report, other), "PASS", other)
        self.assertFalse(report.relative_fit_ready)
        self.assertFalse(report.numeric_entry_allowed)


# ---------------------------------------------------------------------------
# Controlled start receipt and evaluation lock


class ReceiptAndLockTests(GateTestCase):
    def test_missing_start_receipt_is_rejected(self):
        report = self.assert_no_go(self.inputs.updated(receipt=None), "PREREGISTER", "no controlled start receipt")
        self.assertEqual(report.check("PREREGISTER").status, TestStatus.FAIL)

    def test_stale_start_receipt_is_rejected(self):
        stale = _receipt(
            self.inputs.products,
            self.inputs.evidence,
            self.inputs.preregistration,
            self.inputs.request,
            started_at="2026-11-01T00:00:00+08:00",
        )
        report = self.assert_no_go(self.inputs.updated(receipt=stale), "PREREGISTER")
        self.assertIn("not later than the preregistration", report.check("PREREGISTER").blocker)

    def test_foreign_start_receipt_is_rejected(self):
        foreign = _receipt(
            self.inputs.products,
            self.inputs.evidence,
            self.inputs.preregistration,
            self.inputs.request,
            registered_digest=stable_digest({"foreign": "preregistration"}),
        )
        report = self.assert_no_go(
            self.inputs.updated(receipt=foreign),
            "PREREGISTER",
            "stale or foreign preregistration digest",
        )
        self.assertEqual(report.check("PREREGISTER").status, TestStatus.FAIL)

    def test_replayed_receipt_for_a_different_request_is_rejected(self):
        replayed = _receipt(
            self.inputs.products,
            self.inputs.evidence,
            self.inputs.preregistration,
            self.inputs.request,
            request_digest=stable_digest({"foreign": "request"}),
        )
        self.assert_no_go(
            self.inputs.updated(receipt=replayed),
            "PREREGISTER",
            "replayed for a different reviewed request",
        )

    def test_receipt_binding_stale_evidence_is_rejected(self):
        payload = self.inputs.evidence.to_dict()
        payload["linear_range_qc"] = None
        evidence = gate.RelativeEvidence.from_dict(payload)
        report = self.assert_no_go(
            self.inputs.updated(evidence=evidence),
            "PREREGISTER",
            "binds a different evidence set",
        )
        self.assertIn(gate.CALIBRATION_CHECK_ID, report.failed_checks)

    def test_foreign_evaluation_lock_is_rejected(self):
        foreign_locks = {
            "candidates": model.EvaluationLock(
                candidates_digest="0" * 64,
                evidence_digest=model.public_evidence_digest(),
            ),
            "evidence": model.EvaluationLock(
                candidates_digest=model.public_candidates_digest(),
                evidence_digest="0" * 64,
            ),
        }
        for name, lock in foreign_locks.items():
            with self.subTest(lock=name):
                inputs = self.inputs.updated(evaluation_lock=lock)
                report = self.evaluate(inputs)
                self.assertEqual(report.decision, NO_GO)
                self.assertIn("EVIDENCE", report.failed_checks)
                self.assertIn("stale or foreign", report.check("EVIDENCE").blocker)
                self.assertEqual(report.evaluation_lock_digest, lock.digest)
                self.assertFalse(report.relative_fit_ready)

    def test_preregistration_after_target_fit_start_is_refused(self):
        payload = self.inputs.preregistration.to_dict()
        payload["target_fit_started_at"] = STARTED_AT
        with self.assertRaises(ContractError) as caught:
            gate.PreregistrationArtifact.from_dict(payload)
        self.assertEqual(caught.exception.report.errors[0].code, "E-CLAIM-001")

    def test_report_without_receipt_still_has_a_digest(self):
        report = self.evaluate(self.inputs.updated(receipt=None))
        self.assertEqual(report.receipt_digest, stable_digest({"receipt": None}))
        self.assertNotIn(report.receipt_digest, (self.inputs.receipt.digest, ""))


# ---------------------------------------------------------------------------
# Panel / split leakage


class LeakageRejectionTests(GateTestCase):
    def test_cross_panel_preregistration_is_rejected(self):
        payload = self.inputs.preregistration.to_dict()
        dropped = "PLCG1_Y783"
        payload["panel_site_keys"] = [key for key in payload["panel_site_keys"] if key != dropped]
        preregistration = gate.PreregistrationArtifact.from_dict(payload)
        receipt = _receipt(
            self.inputs.products, self.inputs.evidence, preregistration, self.inputs.request
        )
        inputs = self.inputs.updated(preregistration=preregistration, receipt=receipt)
        report = self.assert_no_go(inputs, "EVIDENCE", "cross-panel leakage")
        self.assertIn("PREREGISTER", report.failed_checks)

    def test_cross_panel_request_is_rejected(self):
        payload = self.inputs.request.to_dict()
        dropped = "PLCG1_Y783"
        payload["panel_site_keys"] = [key for key in payload["panel_site_keys"] if key != dropped]
        request = gate.ReviewedRequest.from_dict(payload)
        receipt = _receipt(
            self.inputs.products, self.inputs.evidence, self.inputs.preregistration, request
        )
        inputs = self.inputs.updated(request=request, receipt=receipt)
        report = self.assert_no_go(inputs, "EVIDENCE", "reviewed request panel differs from the K-1 panel sites")
        self.assertIn("PREREGISTER", report.failed_checks)

    def test_foreign_out_of_range_ledger_site_is_rejected(self):
        def add_foreign_ledger_entry(payload):
            payload["linear_range_qc"]["out_of_range_ledger"] = [
                {
                    "site_key": "FOREIGN_SITE",
                    "sample_key": self.inputs.products.sample_keys[0],
                    "disposition": gate.OUT_OF_RANGE_DISPOSITION,
                }
            ]

        report = self.evaluate(_mutate_evidence(self.inputs, add_foreign_ledger_entry))
        self.assertEqual(report.decision, NO_GO)
        self.assertEqual(_subcheck_status(report, "LINEAR_RANGE_QC"), "FAIL")
        self.assertIn("references an undeclared site", _subcheck(report, "LINEAR_RANGE_QC")["blocker"])

    def test_shared_culture_across_holdout_boundary_is_rejected(self):
        def leak_culture(payload):
            cultures = payload["replicate_structure"]["sample_to_culture"]
            # ``k1.t01.r1`` is a treated training sample; ``k1.t01.r5`` is a
            # treated replicate-holdout sample.  The same biological culture
            # must never supply both.
            cultures["k1.t01.r1"] = "culture_leak"
            cultures["k1.t01.r5"] = "culture_leak"

        report = self.evaluate(_mutate_evidence(self.inputs, leak_culture))
        self.assertEqual(report.decision, NO_GO)
        self.assertIn(gate.CALIBRATION_CHECK_ID, report.failed_checks)
        self.assertEqual(_subcheck_status(report, "REPLICATE_STRUCTURE"), "FAIL")
        self.assertIn(
            "cross the train/replicate-holdout boundary",
            _subcheck(report, "REPLICATE_STRUCTURE")["blocker"],
        )
        self.assertIn("REPLICATES", report.failed_checks)

    def test_technical_group_spanning_cultures_is_rejected(self):
        def span_cultures(payload):
            section = payload["replicate_structure"]
            section["technical_groups"] = {"tech:1": ["k1.t00.r1", "k1.t00.r2"]}
            section["declared_technical_replicates"] = 1

        report = self.evaluate(_mutate_evidence(self.inputs, span_cultures))
        self.assertEqual(report.decision, NO_GO)
        self.assertEqual(_subcheck_status(report, "REPLICATE_STRUCTURE"), "FAIL")
        self.assertIn("spans independent cultures", _subcheck(report, "REPLICATE_STRUCTURE")["blocker"])

    def test_split_plan_differing_from_the_frozen_preregistration_is_rejected(self):
        def swap_splits(payload):
            splits = payload["replicate_structure"]["splits"]
            splits["train"].remove("k1.t05.r1")
            splits["time_holdout"].append("k1.t05.r1")
            splits["time_holdout"].remove("k1.t15.r1")
            splits["train"].append("k1.t15.r1")

        report = self.evaluate(_mutate_evidence(self.inputs, swap_splits))
        self.assertEqual(report.decision, NO_GO)
        self.assertEqual(_subcheck_status(report, "REPLICATE_STRUCTURE"), "FAIL")
        self.assertIn(
            "split differs from the frozen preregistration",
            _subcheck(report, "REPLICATE_STRUCTURE")["blocker"],
        )

    def test_untreated_baseline_in_replicate_holdout_is_rejected(self):
        def move_baseline(payload):
            splits = payload["replicate_structure"]["splits"]
            splits["train"].remove("k1.t00.r1")
            splits["replicate_holdout"].append("k1.t00.r1")

        report = self.evaluate(_mutate_evidence(self.inputs, move_baseline))
        self.assertEqual(report.decision, NO_GO)
        self.assertIn(
            "replicate holdout includes an untreated baseline sample",
            _subcheck(report, "REPLICATE_STRUCTURE")["blocker"],
        )


# ---------------------------------------------------------------------------
# Guarded numeric entry


class NumericEntryTests(GateTestCase):
    def refuse_inputs(self):
        return _mutate_evidence(self.inputs, lambda payload: payload.__setitem__("linear_range_qc", None))

    def test_no_go_blocks_every_action_without_calling_it(self):
        report = self.evaluate(self.refuse_inputs())
        self.assertEqual(report.decision, NO_GO)
        self.assertFalse(report.numeric_entry_allowed)
        calls: list[str] = []

        def counter(action):
            def operation():
                calls.append(action)
                return action

            return operation

        handle = gate.numeric_entry(report)
        self.assertFalse(handle.allowed)
        self.assertIs(handle.gate, report)
        for action in gate.NUMERIC_ENTRY_ACTIONS:
            with self.subTest(action=action):
                with self.assertRaises(ContractError) as caught:
                    getattr(handle, action)(counter(action))
                self.assertEqual(caught.exception.report.errors[0].code, "E-CLAIM-001")
        self.assertEqual(calls, [])
        for action in ("compile", "simulate", "likelihood"):
            self.assertIn(action, gate.NUMERIC_ENTRY_ACTIONS)
        with self.assertRaises(ContractError):
            report.require_numeric_entry()
        self.assertEqual(calls, [])

    def test_go_numeric_entry_runs_the_supplied_operation(self):
        report = self.evaluate()
        handle = gate.numeric_entry(report)
        self.assertTrue(handle.allowed)
        calls: list[str] = []

        def counter(action):
            def operation():
                calls.append(action)
                return f"ran:{action}"

            return operation

        for action in gate.NUMERIC_ENTRY_ACTIONS:
            with self.subTest(action=action):
                self.assertEqual(getattr(handle, action)(counter(action)), f"ran:{action}")
        self.assertEqual(calls, list(gate.NUMERIC_ENTRY_ACTIONS))

    def test_absolute_numeric_entry_is_permanently_refused(self):
        for decision_inputs in (None, self.refuse_inputs()):
            with self.subTest(refused=decision_inputs is not None):
                report = self.evaluate(decision_inputs)
                with self.assertRaises(ContractError) as caught:
                    gate.numeric_entry(report).require_absolute_entry()
                self.assertEqual(caught.exception.report.errors[0].code, "E-CLAIM-001")

    def test_numeric_entry_rejects_a_non_callable_operation(self):
        report = self.evaluate()
        with self.assertRaises(ContractError) as caught:
            gate.numeric_entry(report).compile("not-a-callable")
        self.assertEqual(caught.exception.report.errors[0].code, "E-SCHEMA-001")

    def test_forged_report_cannot_open_absolute_or_relaxed_gates(self):
        report = self.evaluate()
        forged = {
            "fit_ready=True": {"fit_ready": True},
            "identify_ready=True": {"identify_ready": True},
            "relative_edge_claim_ready=True": {"relative_edge_claim_ready": True},
            "decision kept GO but non-GO claims": {"numeric_entry_allowed": False},
            "claim_scope absolute": {"claim_scope": "ABSOLUTE"},
            "report digest erased": {"report_digest": "0" * 64},
        }
        for label, changes in forged.items():
            with self.subTest(forge=label):
                with self.assertRaises(ContractError):
                    report.updated(**changes)
        with self.assertRaises(ContractError) as caught:
            report.updated(decision=NO_GO)
        self.assertEqual(caught.exception.report.errors[0].code, "E-SCHEMA-001")
        # The untouched report stays a relative GO.
        self.assertEqual(report.decision, GO)
        self.assertIs(report.fit_ready, False)

    def test_evaluate_and_numeric_entry_reject_foreign_objects(self):
        with self.assertRaises(ContractError):
            gate.evaluate_relative_admission(object())
        with self.assertRaises(ContractError):
            gate.numeric_entry(object())


# ---------------------------------------------------------------------------
# Module surface and purity


class ModuleSurfaceTests(unittest.TestCase):
    def test_public_names_resolve(self):
        self.assertEqual(len(gate.__all__), len(set(gate.__all__)))
        for name in gate.__all__:
            self.assertTrue(hasattr(gate, name), name)
        for name in (
            "ADMISSION_REPORT_SCHEMA",
            "PREREGISTRATION_SCHEMA",
            "RELATIVE_REQUEST_SCHEMA",
            "RELATIVE_EVIDENCE_SCHEMA",
            "START_RECEIPT_SCHEMA",
            "evaluate_relative_admission",
            "numeric_entry",
            "load_admission_inputs",
            "check_fixture",
            "write_fixture",
        ):
            self.assertIn(name, gate.__all__)

    def test_frozen_vocabulary_constants(self):
        self.assertEqual(gate.ADMISSION_REPORT_SCHEMA, "cytoweave.stage_k.relative_admission/v1")
        self.assertEqual(gate.CLAIM_SCOPE, "RELATIVE_ONLY")
        self.assertEqual(gate.CALIBRATION_MODE, "RELATIVE_ONLY")
        self.assertEqual(gate.CALIBRATION_CHECK_ID, "CALIBRATION")
        self.assertEqual(
            gate.CALIBRATION_SUBCHECK_IDS,
            (
                "MATCHED_UNTREATED",
                "NORMALIZATION_PROTOCOL",
                "LINEAR_RANGE_QC",
                "REPLICATE_STRUCTURE",
            ),
        )
        self.assertEqual(len(gate.CHECK_IDS), 8)
        self.assertEqual(gate.CHECK_IDS[-3:], ("CALIBRATION", "PREREGISTER", "EVIDENCE"))
        self.assertEqual(gate.MIN_REQUIRED_OBSERVATIONS_PER_CONDITION, 3)
        self.assertEqual(gate.REPLICATE_HOLDOUT_COUNT, 2)
        self.assertEqual(gate.LINEAR_RANGE_THRESHOLDS["min_input_levels"], 3)
        self.assertEqual(gate.LINEAR_RANGE_THRESHOLDS["min_readings_per_level"], 2)
        self.assertEqual(
            (gate.LINEAR_RANGE_THRESHOLDS["slope_low"], gate.LINEAR_RANGE_THRESHOLDS["slope_high"]),
            (0.8, 1.2),
        )
        self.assertEqual(gate.LINEAR_RANGE_THRESHOLDS["min_r_squared"], 0.90)
        self.assertEqual(gate.LINEAR_RANGE_THRESHOLDS["max_within_level_cv"], 0.25)
        for name in ("fit_ready", "identify_ready", "mechanism_claim_ready"):
            self.assertIn(name, gate.DISABLED_ABSOLUTE_GATES)
        for action in ("compile", "simulate", "likelihood"):
            self.assertIn(action, gate.NUMERIC_ENTRY_ACTIONS)
        self.assertTrue(gate.CODE_VERSION)

    def test_module_imports_no_network_stack(self):
        source = MODULE_PATH.read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imported.add(node.module.split(".")[0])
        self.assertEqual(imported & NETWORK_MODULES, set(), "the gate must not import a network stack")
        for token in ("urlopen", "urlretrieve", "requests.", "socket.", "http.client"):
            self.assertNotIn(token, source)


if __name__ == "__main__":  # pragma: no cover - convenience entry point
    unittest.main()
