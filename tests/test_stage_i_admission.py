"""Stage I-4 G4 real-data admission gate: strict schema, checks and verifier.

Every rejection case is exercised through a mutated copy of the committed
synthetic checklist (or a deliberately malformed manifest/evidence document);
the committed fixtures are never modified and no test touches the network.

The tests pin four properties the G4 gate must guarantee:

* a fully qualified synthetic checklist is ``GO`` with all eight checks
  ``PASS``, while any missing or tampered evidence item is ``NO_GO``;
* cross-context stitching, ``target_only`` interventions, post-fit
  preregistration and byte/digest drift each fail the matching check;
* the report is deterministic, location independent and carries only digests
  and summaries, never a local absolute path or raw payload;
* the gate is declaration-only: it performs no fitting, no execution and no
  network or backend import.
"""

from __future__ import annotations

import ast
import contextlib
from dataclasses import FrozenInstanceError, replace
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from cytoweave.errors import ContractError
from cytoweave.specs import stable_digest
import cytoweave.stage_i_admission as admission


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "stage_i_admission_synthetic"
COMPLETE = FIXTURES / "complete"
MODULE_PATH = ROOT / "src" / "cytoweave" / "stage_i_admission.py"
VERIFIER_PATH = ROOT / "tools" / "verify" / "verify_stage_i_admission.py"

#: Pinned content digests of the committed complete synthetic checklist.  A
#: deliberate fixture/module change must update these pins together with the
#: verifier constants; silent drift is a test failure.
COMPLETE_MANIFEST_DIGEST = "615432dfad205e056ec1e80e3614c3b5ca6334c2997d512a28e5bf09059e67a2"
COMPLETE_REPORT_DIGEST = "f0505d2d8fa67d976c7a170a0c8cfca56f0aac96957f0a3389bbc4f4f00571ff"

CHECK_IDS = admission.CHECK_IDS


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict) -> bytes:
    raw = (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode()
    path.write_bytes(raw)
    return raw


def _statuses(report: admission.G4AdmissionReport) -> dict[str, str]:
    return {item.check_id: item.status.value for item in report.checks}


class FixtureCase(unittest.TestCase):
    """Helpers over throw-away copies of the committed synthetic checklist."""

    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory(prefix="stage-i-4-")
        self.addCleanup(self._temporary.cleanup)
        self.tmp = Path(self._temporary.name)
        self._counter = 0

    # -- copies and writers -------------------------------------------------

    def copy(self, name: str = "complete") -> Path:
        self._counter += 1
        target = self.tmp / f"fixture-{self._counter}"
        shutil.copytree(FIXTURES / name, target)
        return target

    def rewrite(
        self,
        mutator=None,
        *,
        name: str = "complete",
        evidence: tuple[str, object] | None = None,
    ) -> Path:
        """Copy a fixture, optionally mutate an evidence file and the manifest.

        When the mutated evidence file is the preregistration, the manifest
        ``bound_sha256`` is re-signed over the new registered block so a test
        exercises the intended semantic failure instead of accidental drift.
        """

        root = self.copy(name)
        manifest_path = root / "manifest.json"
        payload = _read_json(manifest_path)
        if evidence is not None:
            file_id, evidence_mutator = evidence
            entry = next(
                item for item in payload["source"]["files"] if item["file_id"] == file_id
            )
            evidence_path = root / entry["path"]
            document = _read_json(evidence_path)
            evidence_mutator(document)
            raw = _write_json(evidence_path, document)
            entry["bytes"] = len(raw)
            entry["sha256"] = hashlib.sha256(raw).hexdigest()
            if file_id == "preregistration":
                payload["preregistration"]["bound_sha256"] = stable_digest(
                    document["registered"]
                )
        if mutator is not None:
            mutator(payload)
        _write_json(manifest_path, payload)
        return root

    def append_byte(self, file_id: str, suffix: bytes = b"\n", name: str = "complete") -> Path:
        root = self.copy(name)
        payload = _read_json(root / "manifest.json")
        entry = next(item for item in payload["source"]["files"] if item["file_id"] == file_id)
        path = root / entry["path"]
        path.write_bytes(path.read_bytes() + suffix)
        return root

    # -- assertions --------------------------------------------------------

    def report(self, root: Path) -> admission.G4AdmissionReport:
        return admission.assess_admission(root)

    def assert_status(
        self,
        root: Path,
        check_id: str,
        expected: str,
        *,
        decision: str = admission.DECISION_NO_GO,
    ) -> admission.G4AdmissionReport:
        report = self.report(root)
        statuses = _statuses(report)
        self.assertEqual(report.decision, decision, statuses)
        self.assertEqual(statuses[check_id], expected, statuses)
        if expected == "PASS":
            self.assertNotIn(check_id, report.failed_checks)
        else:
            self.assertIn(check_id, report.failed_checks)
        return report

    def assert_schema_error(self, root: Path, substrings: tuple[str, ...] = ()) -> None:
        with self.assertRaises(ContractError) as caught:
            admission.load_admission_manifest(root)
        report = caught.exception.report
        codes = {item.code for item in report.errors}
        self.assertTrue(codes & {"E-SCHEMA-001", "E-REF-001"}, codes)
        text = json.dumps(
            {"code": [item.code for item in report.errors], "path": [item.path for item in report.errors]}
        )
        for substring in substrings:
            self.assertIn(substring, text)


# ---------------------------------------------------------------------------
# Complete checklist: GO branch


class CompleteFixtureTests(FixtureCase):
    def test_complete_checklist_is_go_with_every_check_passed(self):
        report = admission.assess_admission(COMPLETE)
        self.assertTrue(report.go)
        self.assertTrue(report.ok)
        self.assertEqual(report.decision, admission.DECISION_GO)
        self.assertEqual(report.status.value, "PASS")
        self.assertEqual(report.failed_checks, ())
        self.assertEqual(report.blockers, ())
        self.assertEqual(report.remedies, ())
        self.assertEqual(tuple(item.check_id for item in report.checks), CHECK_IDS)
        self.assertTrue(all(item.passed for item in report.checks))
        self.assertEqual(
            set(report.disabled_gates),
            {
                "real_data_binding_ready",
                "fit_ready",
                "identify_ready",
                "mechanism_claim_ready",
            },
        )

    def test_complete_checklist_pins_are_stable(self):
        report = admission.assess_admission(COMPLETE)
        manifest = admission.load_admission_manifest(COMPLETE)
        self.assertEqual(manifest.digest, COMPLETE_MANIFEST_DIGEST)
        self.assertEqual(report.manifest_digest, COMPLETE_MANIFEST_DIGEST)
        self.assertEqual(report.digest, COMPLETE_REPORT_DIGEST)
        for item in report.checks:
            self.assertIsNotNone(item.evidence_digest)
            self.assertRegex(item.evidence_digest, r"^[0-9a-f]{64}$")

    def test_complete_checklist_is_deterministic_and_relocatable(self):
        first = admission.assess_admission(COMPLETE)
        second = admission.assess_admission(COMPLETE)
        self.assertEqual(first.digest, second.digest)
        self.assertEqual(first.to_dict(), second.to_dict())

        relocated = self.copy()
        third = admission.assess_admission(relocated)
        self.assertEqual(third.digest, first.digest)
        self.assertEqual(third.manifest_digest, first.manifest_digest)
        self.assertEqual(third.to_dict(), first.to_dict())

    def test_report_leaks_no_local_path_or_raw_payload(self):
        report = admission.assess_admission(COMPLETE)
        text = json.dumps(report.to_dict(), ensure_ascii=False, sort_keys=True)
        self.assertNotIn(str(ROOT), text)
        self.assertNotIn(str(FIXTURES), text)
        self.assertNotIn("raw_source", text)
        self.assertNotIn("evidence/", text)
        self.assertNotIn(".json", text)
        self.assertNotIn(".tsv", text)
        # The first raw sample line is payload, not a digest summary.
        self.assertNotIn("S-vehicle-0-1", text)
        self.assertNotIn("intensity", text)

    def test_manifest_is_frozen(self):
        manifest = admission.load_admission_manifest(COMPLETE)
        with self.assertRaises(FrozenInstanceError):
            manifest.manifest_id = "other"  # type: ignore[misc]
        with self.assertRaises((TypeError, AttributeError)):
            manifest.payload["schema"] = "other"  # type: ignore[index]
        self.assertIsInstance(manifest.payload, admission.FrozenMap)

    def test_load_accepts_a_manifest_file_or_its_directory(self):
        from_directory = admission.assess_admission(COMPLETE)
        from_file = admission.assess_admission(COMPLETE / "manifest.json")
        self.assertEqual(from_directory.digest, from_file.digest)
        self.assertEqual(
            admission.default_complete_fixture_directory().resolve(), COMPLETE.resolve()
        )


# ---------------------------------------------------------------------------
# Strict manifest schema


class StrictSchemaTests(FixtureCase):
    def test_unknown_or_missing_manifest_keys_are_rejected(self):
        cases = {
            "unknown top-level key": lambda payload: payload.__setitem__("extra", 1),
            "unknown nested key": lambda payload: payload["request"].__setitem__("extra", 1),
            "missing top-level key": lambda payload: payload.pop("time"),
            "missing nested key": lambda payload: payload["request"].pop("claims"),
            "wrong schema tag": lambda payload: payload.__setitem__(
                "schema", "cytoweave.stage_i.other/v1"
            ),
            "wrong manifest version": lambda payload: payload.__setitem__(
                "manifest_version", "9.9.9"
            ),
            "policy drift": lambda payload: payload["policy"]["required_checks"].reverse(),
            "wrong manifest id type": lambda payload: payload.__setitem__("manifest_id", 7),
        }
        for label, mutator in cases.items():
            with self.subTest(label):
                self.assert_schema_error(self.rewrite(mutator))

    def test_invalid_digest_paths_and_types_are_rejected(self):
        cases = {
            "short digest": lambda payload: payload["source"]["files"][0].__setitem__(
                "sha256", "abc"
            ),
            "uppercase digest": lambda payload: payload["source"]["files"][0].__setitem__(
                "sha256", "A" * 64
            ),
            "absolute path": lambda payload: payload["source"]["files"][0].__setitem__(
                "path", "/etc/passwd"
            ),
            "parent traversal": lambda payload: payload["source"]["files"][0].__setitem__(
                "path", "../outside.tsv"
            ),
            "wrong numeric type": lambda payload: payload["context"].__setitem__(
                "taxon_id", "9606"
            ),
            "invalid enum": lambda payload: payload["time"].__setitem__("kind", "warp"),
            "duplicate file id": lambda payload: payload["source"]["files"][1].__setitem__(
                "file_id", payload["source"]["files"][0]["file_id"]
            ),
            "non-finite grid time": lambda payload: payload["time"]["grid"].append(
                float("nan")
            ),
        }
        for label, mutator in cases.items():
            with self.subTest(label):
                self.assert_schema_error(self.rewrite(mutator))

    def test_dangling_references_are_rejected(self):
        cases = {
            "sample arm": lambda payload: payload["samples"][0].__setitem__(
                "intervention_id", "missing-arm"
            ),
            "sample batch": lambda payload: payload["samples"][0].__setitem__(
                "batch_id", "missing-batch"
            ),
            "control": lambda payload: payload["interventions"][1].__setitem__(
                "control_id", "missing-control"
            ),
            "analyte batch": lambda payload: payload["analytes"][0]["batch_ids"].append(
                "B3"
            ),
            "calibration file": lambda payload: payload["calibration"].__setitem__(
                "file_id", "missing-file"
            ),
            "evidence file": lambda payload: payload["evidence"]["structure"].__setitem__(
                "file_id", "missing-file"
            ),
        }
        for label, mutator in cases.items():
            with self.subTest(label):
                self.assert_schema_error(self.rewrite(mutator))

    def test_cross_taxon_envelope_is_rejected_before_checks(self):
        payload_path = self.copy()
        payload = _read_json(payload_path / "manifest.json")
        payload["context"]["taxon_id"] = 7227
        _write_json(payload_path / "manifest.json", payload)
        self.assert_schema_error(payload_path)

    def test_unparseable_manifest_is_rejected(self):
        root = self.copy()
        (root / "manifest.json").write_text("{not valid json", encoding="utf-8")
        self.assert_schema_error(root)

    def test_non_object_manifest_is_rejected(self):
        root = self.copy()
        (root / "manifest.json").write_text("[]\n", encoding="utf-8")
        self.assert_schema_error(root)

    def test_missing_manifest_file_is_rejected(self):
        with self.assertRaises(ContractError):
            admission.load_admission_manifest(self.tmp / "does-not-exist")


# ---------------------------------------------------------------------------
# BYTES_LICENSE


class BytesLicenseTests(FixtureCase):
    def test_pending_license_terms_are_not_testable(self):
        def pending(payload):
            payload["source"]["files"][0]["license"]["terms_status"] = "pending"

        self.assert_status(self.rewrite(pending), "BYTES_LICENSE", "NOT_TESTABLE")

    def test_unknown_license_terms_are_not_testable(self):
        def unknown(payload):
            payload["source"]["files"][0]["license"]["terms_status"] = "unknown"

        self.assert_status(self.rewrite(unknown), "BYTES_LICENSE", "NOT_TESTABLE")

    def test_non_redistributable_deterministic_fixture_fails(self):
        def not_allowed(payload):
            payload["source"]["files"][0]["license"]["redistribution"] = "not_allowed"

        self.assert_status(self.rewrite(not_allowed), "BYTES_LICENSE", "FAIL")

    def test_license_outside_fixture_allowlist_fails(self):
        def outside(payload):
            payload["source"]["files"][0]["license"]["id"] = "CC-BY-NC-ND-4.0"

        self.assert_status(self.rewrite(outside), "BYTES_LICENSE", "FAIL")

    def test_local_only_authorized_copy_passes(self):
        def local_only(payload):
            payload["source"]["files"][0]["distribution"] = "local_only"
            payload["source"]["files"][0]["license"]["redistribution"] = "not_allowed"

        self.assert_status(
            self.rewrite(local_only), "BYTES_LICENSE", "PASS", decision=admission.DECISION_GO
        )

    def test_local_only_missing_copy_fails(self):
        root = self.copy()
        payload = _read_json(root / "manifest.json")
        entry = payload["source"]["files"][0]
        entry["distribution"] = "local_only"
        entry["license"]["redistribution"] = "not_allowed"
        (root / entry["path"]).unlink()
        _write_json(root / "manifest.json", payload)
        self.assert_status(root, "BYTES_LICENSE", "FAIL")

    def test_missing_license_fails(self):
        def missing(payload):
            payload["source"]["files"][0]["license"] = None

        self.assert_status(self.rewrite(missing), "BYTES_LICENSE", "FAIL")

    def test_tampered_bytes_fail(self):
        root = self.append_byte("raw_source")
        report = self.assert_status(root, "BYTES_LICENSE", "FAIL")
        self.assertIn("declared", " ".join(report.check("BYTES_LICENSE").observed["issues"]))

    def test_wrong_declared_length_fails(self):
        def length(payload):
            payload["source"]["files"][0]["bytes"] += 1

        self.assert_status(self.rewrite(length), "BYTES_LICENSE", "FAIL")

    def test_missing_evidence_file_fails(self):
        root = self.copy()
        payload = _read_json(root / "manifest.json")
        entry = payload["source"]["files"][0]
        (root / entry["path"]).unlink()
        _write_json(root / "manifest.json", payload)
        self.assert_status(root, "BYTES_LICENSE", "FAIL")

    def test_no_files_declared_fails(self):
        def empty(payload):
            payload["source"]["files"] = []
            payload["calibration"] = None
            payload["preregistration"] = None
            payload["evidence"] = {
                "structure": None,
                "kinetics": None,
                "assay": None,
                "overlay": None,
            }

        self.assert_status(self.rewrite(empty), "BYTES_LICENSE", "FAIL")


# ---------------------------------------------------------------------------
# CONTEXT_NO_STITCH


class ContextNoStitchTests(FixtureCase):
    def _cross(self, taxon: int, cell_context: str) -> Path:
        def mutate(payload):
            payload["context"]["exact_map"][1]["taxon_id"] = taxon
            payload["context"]["exact_map"][1]["cell_context"] = cell_context

        return self.rewrite(mutate)

    def test_cross_taxon_exact_map_fails(self):
        report = self.assert_status(
            self._cross(7227, "MCF-10A"), "CONTEXT_NO_STITCH", "FAIL"
        )
        self.assertIn(
            "7227", " ".join(report.check("CONTEXT_NO_STITCH").observed["issues"])
        )

    def test_cross_cell_context_exact_map_fails(self):
        self.assert_status(
            self._cross(9606, "Drosophila S2"), "CONTEXT_NO_STITCH", "FAIL"
        )

    def test_empty_exact_map_fails(self):
        def empty(payload):
            payload["context"]["exact_map"] = []

        self.assert_status(self.rewrite(empty), "CONTEXT_NO_STITCH", "FAIL")

    def test_unreviewed_cell_context_is_not_testable(self):
        def unreviewed(payload):
            payload["context"]["cell_context_reviewed"] = False

        report = self.assert_status(
            self.rewrite(unreviewed), "CONTEXT_NO_STITCH", "NOT_TESTABLE"
        )
        self.assertTrue(report.check("CONTEXT_NO_STITCH").blocker)

    def test_missing_batch_table_is_not_testable(self):
        def no_batches(payload):
            payload["context"]["batches"] = None

        self.assert_status(self.rewrite(no_batches), "CONTEXT_NO_STITCH", "NOT_TESTABLE")

    def test_batch_confounding_with_intervention_fails(self):
        def confound(payload):
            for sample in payload["samples"]:
                sample["batch_id"] = (
                    "B1" if sample["intervention_id"] == "vehicle" else "B2"
                )
            payload["context"]["batches"] = [
                {
                    "batch_id": "B1",
                    "interventions": ["vehicle"],
                    "times": [0.0, 1.0, 4.0],
                },
                {
                    "batch_id": "B2",
                    "interventions": ["egf-10nM"],
                    "times": [0.0, 1.0, 4.0],
                },
            ]

        report = self.assert_status(
            self.rewrite(confound), "CONTEXT_NO_STITCH", "FAIL"
        )
        self.assertIn(
            "batch x intervention",
            " ".join(report.check("CONTEXT_NO_STITCH").observed["issues"]),
        )

    def test_declared_batches_must_match_samples(self):
        def drift(payload):
            payload["context"]["batches"][0]["interventions"].append("extra-arm")

        self.assert_status(self.rewrite(drift), "CONTEXT_NO_STITCH", "FAIL")


# ---------------------------------------------------------------------------
# TIME


class TimeTests(FixtureCase):
    def test_pseudo_time_fails(self):
        def pseudo(payload):
            payload["time"]["kind"] = "pseudotime"

        self.assert_status(self.rewrite(pseudo), "TIME", "FAIL")

    def test_cross_section_time_fails(self):
        def cross_section(payload):
            payload["time"]["kind"] = "cross_section"

        self.assert_status(self.rewrite(cross_section), "TIME", "FAIL")

    def test_missing_unit_fails(self):
        def no_unit(payload):
            payload["time"]["unit"] = ""

        self.assert_status(self.rewrite(no_unit), "TIME", "FAIL")

    def test_non_time_unit_fails(self):
        def wrong_dimension(payload):
            payload["time"]["unit"] = "nM"

        self.assert_status(self.rewrite(wrong_dimension), "TIME", "FAIL")

    def test_missing_origin_fails(self):
        def no_origin(payload):
            payload["time"]["origin"] = ""

        self.assert_status(self.rewrite(no_origin), "TIME", "FAIL")

    def test_missing_declared_role_fails(self):
        def no_processing(payload):
            payload["time"]["roles"].remove("processing")

        self.assert_status(self.rewrite(no_processing), "TIME", "FAIL")

    def test_missing_sample_role_fails(self):
        def drop(payload):
            payload["samples"][0]["time_roles"].pop("intervention")

        self.assert_status(self.rewrite(drop), "TIME", "FAIL")

    def test_non_monotonic_grid_fails(self):
        def disordered(payload):
            payload["time"]["grid"] = [0.0, 4.0, 1.0]

        self.assert_status(self.rewrite(disordered), "TIME", "FAIL")

    def test_duplicate_grid_value_fails(self):
        def duplicated(payload):
            payload["time"]["grid"] = [0.0, 1.0, 1.0, 4.0]

        self.assert_status(self.rewrite(duplicated), "TIME", "FAIL")

    def test_sample_off_grid_fails(self):
        def off_grid(payload):
            payload["samples"][0]["time_roles"]["collection"] = 2.0

        self.assert_status(self.rewrite(off_grid), "TIME", "FAIL")


# ---------------------------------------------------------------------------
# INTERVENTION


class InterventionTests(FixtureCase):
    def test_target_only_blocks_mechanism_request(self):
        def target_only(payload):
            payload["interventions"][1]["mapping"] = "target_only"

        report = self.assert_status(
            self.rewrite(target_only), "INTERVENTION", "FAIL"
        )
        self.assertEqual(
            report.check("INTERVENTION").observed["target_only_arms"], ("egf-10nM",)
        )

    def test_missing_directive_fails(self):
        def no_directive(payload):
            payload["interventions"][1]["directive"] = None

        self.assert_status(self.rewrite(no_directive), "INTERVENTION", "FAIL")

    def test_missing_target_mapping_fails(self):
        def no_target(payload):
            payload["interventions"][1]["target"] = None

        self.assert_status(self.rewrite(no_target), "INTERVENTION", "FAIL")

    def test_inexact_target_mapping_fails(self):
        def inexact(payload):
            payload["interventions"][1]["target"]["exact"] = False

        self.assert_status(self.rewrite(inexact), "INTERVENTION", "FAIL")

    def test_empty_target_reference_fails(self):
        def no_ref(payload):
            payload["interventions"][1]["target"]["mapped_ref"] = ""

        self.assert_status(self.rewrite(no_ref), "INTERVENTION", "FAIL")

    def test_missing_dose_fails(self):
        def no_dose(payload):
            payload["interventions"][1]["dose"] = None

        self.assert_status(self.rewrite(no_dose), "INTERVENTION", "FAIL")

    def test_missing_dose_unit_fails(self):
        def no_unit(payload):
            payload["interventions"][1]["dose"]["unit"] = ""

        self.assert_status(self.rewrite(no_unit), "INTERVENTION", "FAIL")

    def test_missing_control_fails(self):
        def no_control(payload):
            payload["interventions"][1]["control_id"] = None

        self.assert_status(self.rewrite(no_control), "INTERVENTION", "FAIL")

    def test_unknown_efficiency_is_not_testable(self):
        def unknown(payload):
            payload["interventions"][1]["efficiency"] = {"status": "unknown", "value": None}

        self.assert_status(self.rewrite(unknown), "INTERVENTION", "NOT_TESTABLE")

    def test_no_vehicle_arm_fails(self):
        def no_vehicle(payload):
            payload["interventions"][0]["class"] = "chemical"

        self.assert_status(self.rewrite(no_vehicle), "INTERVENTION", "FAIL")


# ---------------------------------------------------------------------------
# REPLICATES


class ReplicatesTests(FixtureCase):
    def test_duplicate_sample_ids_fail(self):
        def duplicate(payload):
            payload["samples"][1]["sample_id"] = payload["samples"][0]["sample_id"]

        report = self.assert_status(self.rewrite(duplicate), "REPLICATES", "FAIL")
        self.assertEqual(
            report.check("REPLICATES").observed["samples"], payload_sample_count()
        )

    def test_duplicate_biological_units_fail(self):
        def duplicate(payload):
            payload["samples"][1]["biological_unit_id"] = payload["samples"][0][
                "biological_unit_id"
            ]

        self.assert_status(self.rewrite(duplicate), "REPLICATES", "FAIL")

    def test_duplicate_technical_ids_fail(self):
        def duplicate(payload):
            payload["samples"][1]["technical_replicates"][0] = payload["samples"][0][
                "technical_replicates"
            ][0]

        self.assert_status(self.rewrite(duplicate), "REPLICATES", "FAIL")

    def test_empty_technical_replicates_fail(self):
        def empty(payload):
            payload["samples"][0]["technical_replicates"] = []

        self.assert_status(self.rewrite(empty), "REPLICATES", "FAIL")

    def test_split_overlap_fails(self):
        def overlap(payload):
            payload["replicates"]["holdout_units"].append(
                payload["replicates"]["train_units"][0]
            )

        self.assert_status(self.rewrite(overlap), "REPLICATES", "FAIL")

    def test_unassigned_biological_unit_fails(self):
        def unassigned(payload):
            payload["replicates"]["train_units"].pop(0)

        self.assert_status(self.rewrite(unassigned), "REPLICATES", "FAIL")

    def test_empty_holdout_fails(self):
        def empty(payload):
            payload["replicates"]["holdout_units"] = []

        self.assert_status(self.rewrite(empty), "REPLICATES", "FAIL")

    def test_too_few_biological_units_is_not_testable(self):
        root = self.copy()
        payload = _read_json(root / "manifest.json")
        payload["samples"] = [
            sample
            for sample in payload["samples"]
            if not (
                sample["intervention_id"] == "vehicle"
                and sample["time_roles"]["collection"] == 0.0
                and sample["biological_unit_id"] not in {"BU-vehicle-0-1"}
            )
        ]
        units = [sample["biological_unit_id"] for sample in payload["samples"]]
        payload["replicates"]["train_units"] = units[:-2]
        payload["replicates"]["holdout_units"] = units[-2:]
        _write_json(root / "manifest.json", payload)
        report = self.assert_status(root, "REPLICATES", "NOT_TESTABLE")
        self.assertGreater(
            report.check("REPLICATES").observed["groups_below_minimum"], 0
        )


def payload_sample_count() -> int:
    payload = _read_json(COMPLETE / "manifest.json")
    return len(payload["samples"])


# ---------------------------------------------------------------------------
# CALIBRATION


class CalibrationTests(FixtureCase):
    def test_missing_calibration_binding_fails(self):
        def missing(payload):
            payload["calibration"] = None

        self.assert_status(self.rewrite(missing), "CALIBRATION", "FAIL")

    def test_calibration_range_must_cover_observations(self):
        def shrink(document):
            document["curves"][0]["response_range"] = [100.0, 200.0]

        self.assert_status(
            self.rewrite(evidence=("calibration", shrink)), "CALIBRATION", "FAIL"
        )

    def test_unresolved_curve_is_numerically_unresolved(self):
        def unresolved(document):
            document["curves"][0]["fit_status"] = "unresolved"

        report = self.assert_status(
            self.rewrite(evidence=("calibration", unresolved)),
            "CALIBRATION",
            "NUMERICALLY_UNRESOLVED",
        )
        self.assertEqual(report.status.value, "NUMERICALLY_UNRESOLVED")

    def test_missing_observed_binding_fails(self):
        def missing(document):
            document["observed"].pop(0)

        self.assert_status(
            self.rewrite(evidence=("calibration", missing)), "CALIBRATION", "FAIL"
        )

    def test_unit_mismatch_fails(self):
        def mismatch(document):
            document["curves"][0]["response_unit"] = "nM"

        self.assert_status(
            self.rewrite(evidence=("calibration", mismatch)), "CALIBRATION", "FAIL"
        )

    def test_missing_external_anchor_fails(self):
        def no_anchor(document):
            for curve in document["curves"]:
                if curve["kind"] == "external_curve":
                    curve["kind"] = "response_curve"

        self.assert_status(
            self.rewrite(evidence=("calibration", no_anchor)), "CALIBRATION", "FAIL"
        )

    def test_unknown_uncertainty_is_not_testable(self):
        def unknown(document):
            document["curves"][0]["uncertainty"] = None

        self.assert_status(
            self.rewrite(evidence=("calibration", unknown)),
            "CALIBRATION",
            "NOT_TESTABLE",
        )

    def test_unknown_lod_is_not_testable(self):
        def unknown(document):
            document["curves"][0]["lod"] = None

        self.assert_status(
            self.rewrite(evidence=("calibration", unknown)),
            "CALIBRATION",
            "NOT_TESTABLE",
        )

    def test_disallowed_censoring_model_fails(self):
        def disallowed(document):
            document["curves"][0]["censoring_model"] = "gaussian"

        self.assert_status(
            self.rewrite(evidence=("calibration", disallowed)), "CALIBRATION", "FAIL"
        )

    def test_calibration_content_tamper_fails(self):
        root = self.copy()
        payload = _read_json(root / "manifest.json")
        entry = next(item for item in payload["source"]["files"] if item["file_id"] == "calibration")
        (root / entry["path"]).write_text("{}", encoding="utf-8")
        self.assert_status(root, "CALIBRATION", "FAIL")


# ---------------------------------------------------------------------------
# PREREGISTER


class PreregisterTests(FixtureCase):
    def test_missing_preregistration_fails(self):
        def missing(payload):
            payload["preregistration"] = None

        self.assert_status(self.rewrite(missing), "PREREGISTER", "FAIL")

    def test_registration_after_target_fit_fails(self):
        earlier = "2026-12-10T08:45:00+08:00"

        def set_manifest(payload):
            payload["preregistration"]["target_fit_started_at"] = earlier

        def set_evidence(document):
            document["target_fit_started_at"] = earlier

        report = self.assert_status(
            self.rewrite(set_manifest, evidence=("preregistration", set_evidence)),
            "PREREGISTER",
            "FAIL",
        )
        self.assertIn(
            "after the target fit",
            " ".join(report.check("PREREGISTER").observed["issues"]),
        )

    def test_bound_digest_mismatch_fails(self):
        def mismatch(payload):
            payload["preregistration"]["bound_sha256"] = "0" * 64

        self.assert_status(self.rewrite(mismatch), "PREREGISTER", "FAIL")

    def test_pending_review_is_not_testable(self):
        def manifest_review(payload):
            payload["preregistration"]["review"]["status"] = "pending"

        def evidence_review(document):
            document["review"]["status"] = "pending"

        self.assert_status(
            self.rewrite(
                manifest_review, evidence=("preregistration", evidence_review)
            ),
            "PREREGISTER",
            "NOT_TESTABLE",
        )

    def test_overlapping_train_and_holdout_blocks_fail(self):
        def overlap(document):
            document["registered"]["train_blocks"].append("block-holdout-1")

        self.assert_status(
            self.rewrite(evidence=("preregistration", overlap)),
            "PREREGISTER",
            "FAIL",
        )

    def test_missing_threshold_fails(self):
        def missing(document):
            document["registered"]["thresholds"].pop("alpha")

        self.assert_status(
            self.rewrite(evidence=("preregistration", missing)),
            "PREREGISTER",
            "FAIL",
        )

    def test_parameter_set_must_match_request(self):
        def mismatch(document):
            document["registered"]["parameters"] = ["kAB"]

        self.assert_status(
            self.rewrite(evidence=("preregistration", mismatch)),
            "PREREGISTER",
            "FAIL",
        )

    def test_manifest_evidence_time_drift_fails(self):
        def set_manifest(payload):
            payload["preregistration"]["registered_at"] = "2026-12-10T09:30:00+08:00"

        self.assert_status(self.rewrite(set_manifest), "PREREGISTER", "FAIL")


# ---------------------------------------------------------------------------
# EVIDENCE


class EvidenceTests(FixtureCase):
    def test_missing_layer_fails(self):
        for layer in admission.EVIDENCE_LAYERS:
            with self.subTest(layer):
                def missing(payload, layer=layer):
                    payload["evidence"][layer] = None

                self.assert_status(self.rewrite(missing), "EVIDENCE", "FAIL")

    def test_structure_record_in_kinetics_layer_fails(self):
        def wrong_class(payload):
            payload["evidence"]["kinetics"]["source_classes"] = [
                "database_record",
                "literature",
            ]

        def wrong_records(document):
            for record in document["records"]:
                record["source_class"] = "database_record"

        self.assert_status(
            self.rewrite(wrong_class, evidence=("kinetics", wrong_records)),
            "EVIDENCE",
            "FAIL",
        )

    def test_structure_literature_cannot_enter_kinetics(self):
        def leak(document):
            document["records"][0]["source_class"] = "literature"

        self.assert_status(
            self.rewrite(evidence=("kinetics", leak)), "EVIDENCE", "FAIL"
        )

    def test_declared_record_count_must_match(self):
        def count(payload):
            payload["evidence"]["structure"]["records"] = 4

        self.assert_status(self.rewrite(count), "EVIDENCE", "FAIL")

    def test_overlay_parameter_coverage_required(self):
        def missing(document):
            document["parameters"] = [
                item for item in document["parameters"] if item["parameter_id"] != "gamma"
            ]

        def count(payload):
            payload["evidence"]["overlay"]["parameter_count"] = 3

        self.assert_status(
            self.rewrite(count, evidence=("overlay", missing)), "EVIDENCE", "FAIL"
        )

    def test_overlay_provenance_role_must_be_registered(self):
        def guessed(document):
            document["parameters"][0]["provenance"] = "guessed"

        self.assert_status(
            self.rewrite(evidence=("overlay", guessed)), "EVIDENCE", "FAIL"
        )

    def test_overlay_declared_count_must_match(self):
        def count(payload):
            payload["evidence"]["overlay"]["parameter_count"] = 5

        self.assert_status(self.rewrite(count), "EVIDENCE", "FAIL")

    def test_pending_layer_review_is_not_testable(self):
        def pending(payload):
            payload["evidence"]["assay"]["review_status"] = "pending"

        self.assert_status(self.rewrite(pending), "EVIDENCE", "NOT_TESTABLE")

    def test_missing_overlay_fails(self):
        def missing(payload):
            payload["evidence"]["overlay"] = None

        self.assert_status(self.rewrite(missing), "EVIDENCE", "FAIL")

    def test_layer_content_schema_tamper_fails(self):
        root = self.copy()
        payload = _read_json(root / "manifest.json")
        entry = next(item for item in payload["source"]["files"] if item["file_id"] == "structure")
        (root / entry["path"]).write_text("{}\n", encoding="utf-8")
        self.assert_status(root, "EVIDENCE", "FAIL")


# ---------------------------------------------------------------------------
# Committed negative fixtures


class NegativeFixtureTests(FixtureCase):
    def test_partial_fixture_is_truthful_no_go(self):
        report = admission.assess_admission(FIXTURES / "partial")
        self.assertEqual(report.decision, admission.DECISION_NO_GO)
        self.assertFalse(report.go)
        self.assertFalse(report.ok)
        self.assertEqual(
            _statuses(report),
            {
                "BYTES_LICENSE": "NOT_TESTABLE",
                "CONTEXT_NO_STITCH": "NOT_TESTABLE",
                "TIME": "FAIL",
                "INTERVENTION": "FAIL",
                "REPLICATES": "FAIL",
                "CALIBRATION": "FAIL",
                "PREREGISTER": "FAIL",
                "EVIDENCE": "FAIL",
            },
        )
        self.assertEqual(
            set(report.failed_checks),
            {
                "BYTES_LICENSE",
                "CONTEXT_NO_STITCH",
                "TIME",
                "INTERVENTION",
                "REPLICATES",
                "CALIBRATION",
                "PREREGISTER",
                "EVIDENCE",
            },
        )
        self.assertEqual(list(report.blockers), sorted(report.blockers))
        self.assertEqual(list(report.remedies), sorted(report.remedies))
        self.assertEqual(len(report.blockers), len(report.failed_checks))
        self.assertEqual(len(report.remedies), len(report.failed_checks))
        for item in report.checks:
            if not item.passed:
                self.assertTrue(item.blocker)
                self.assertTrue(item.remedy)

    def test_tampered_fixture_is_no_go_on_bytes(self):
        report = admission.assess_admission(FIXTURES / "tampered")
        self.assertEqual(report.decision, admission.DECISION_NO_GO)
        self.assertEqual(report.failed_checks, ("BYTES_LICENSE",))
        self.assertEqual(report.check("BYTES_LICENSE").status.value, "FAIL")

    def test_cross_context_fixture_is_no_go_on_context(self):
        report = admission.assess_admission(FIXTURES / "cross-context")
        self.assertEqual(report.decision, admission.DECISION_NO_GO)
        self.assertEqual(report.failed_checks, ("CONTEXT_NO_STITCH",))
        self.assertEqual(report.check("CONTEXT_NO_STITCH").status.value, "FAIL")

    def test_negative_fixture_reports_are_deterministic(self):
        for name in ("partial", "tampered", "cross-context"):
            with self.subTest(name):
                first = admission.assess_admission(FIXTURES / name)
                second = admission.assess_admission(FIXTURES / name)
                self.assertEqual(first.digest, second.digest)
                self.assertEqual(first.to_dict(), second.to_dict())


# ---------------------------------------------------------------------------
# Frozen G4 objects


class FrozenObjectTests(unittest.TestCase):
    def complete_report(self) -> admission.G4AdmissionReport:
        return admission.assess_admission(COMPLETE)

    def test_check_requires_status_vocabulary(self):
        with self.assertRaises(ContractError):
            admission.G4Check(check_id="TIME", status="BOGUS", blocker="b", remedy="r")

    def test_pass_requires_evidence_digest(self):
        with self.assertRaises(ContractError):
            admission.G4Check(check_id="TIME", status="PASS")

    def test_non_pass_requires_blocker_and_remedy(self):
        with self.assertRaises(ContractError):
            admission.G4Check(check_id="TIME", status="FAIL", evidence_digest="a" * 64)
        with self.assertRaises(ContractError):
            admission.G4Check(
                check_id="TIME", status="FAIL", evidence_digest="a" * 64, blocker="b"
            )

    def test_unknown_check_id_is_rejected(self):
        with self.assertRaises(ContractError):
            admission.G4Check(
                check_id="NOT_A_G4_CHECK", status="FAIL", blocker="b", remedy="r"
            )

    def test_check_is_frozen(self):
        check = admission.G4Check(
            check_id="TIME", status="PASS", evidence_digest="a" * 64
        )
        with self.assertRaises(FrozenInstanceError):
            check.status = "FAIL"  # type: ignore[misc]

    def test_report_rejects_narrowed_decision(self):
        report = self.complete_report()
        with self.assertRaises(ContractError):
            replace(report, decision=admission.DECISION_NO_GO)

    def test_report_rejects_inconsistent_check_array(self):
        report = self.complete_report()
        with self.assertRaises(ContractError):
            replace(report, checks=report.checks[:-1])
        with self.assertRaises(ContractError):
            replace(report, blockers=("TIME: invented",))

    def test_report_lookup_and_digest(self):
        report = self.complete_report()
        self.assertIs(report.check("TIME"), report.checks[2])
        with self.assertRaises(KeyError):
            report.check("NOT_A_G4_CHECK")
        self.assertRegex(report.digest, r"^[0-9a-f]{64}$")
        with self.assertRaises(FrozenInstanceError):
            report.decision = admission.DECISION_NO_GO  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Declaration-only guarantees


class DeclarationOnlyTests(unittest.TestCase):
    FORBIDDEN_IMPORTS = {
        "subprocess",
        "socket",
        "ssl",
        "urllib",
        "http",
        "requests",
        "scipy",
        "numpy",
    }

    def test_module_has_no_execution_or_network_imports(self):
        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
        imports: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imports.add(node.module.split(".")[0])
        self.assertTrue(imports.isdisjoint(self.FORBIDDEN_IMPORTS), imports)
        source = MODULE_PATH.read_text(encoding="utf-8")
        for token in ("scipy", "subprocess", "urllib", "requests", "socket"):
            self.assertNotIn(token, source)

    def test_evaluation_writes_nothing(self):
        with tempfile.TemporaryDirectory(prefix="stage-i-4-readonly-") as temporary:
            root = Path(temporary) / "complete"
            shutil.copytree(COMPLETE, root)

            def snapshot() -> dict[str, str]:
                return {
                    str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in sorted(root.rglob("*"))
                    if path.is_file()
                }

            before = snapshot()
            admission.assess_admission(root)
            self.assertEqual(before, snapshot())


# ---------------------------------------------------------------------------
# Offline verifier CLI


class VerifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        spec = importlib.util.spec_from_file_location(
            "cytoweave_verify_stage_i_admission", VERIFIER_PATH
        )
        assert spec is not None and spec.loader is not None
        cls.verifier = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.verifier)

    def _run(self, argv: list[str]) -> tuple[int, str]:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = self.verifier.main(argv)
        return code, buffer.getvalue()

    def test_default_run_passes_all_expectations(self):
        code, output = self._run([])
        self.assertEqual(code, 0, output)
        self.assertIn("GO", output)

    def test_complete_manifest_returns_go_exit_zero(self):
        code, output = self._run(["--manifest", str(COMPLETE)])
        self.assertEqual(code, 0, output)

    def test_no_go_manifest_returns_exit_three(self):
        for name in ("partial", "tampered", "cross-context"):
            with self.subTest(name):
                code, _ = self._run(["--manifest", str(FIXTURES / name)])
                self.assertEqual(code, 3)

    def test_schema_failure_returns_exit_two(self):
        with tempfile.TemporaryDirectory(prefix="stage-i-4-schema-") as temporary:
            root = Path(temporary)
            manifest = json.loads((COMPLETE / "manifest.json").read_text(encoding="utf-8"))
            manifest["unexpected"] = True
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            code, _ = self._run(["--manifest", str(root)])
            self.assertEqual(code, 2)

    def test_digest_drift_returns_exit_two(self):
        with tempfile.TemporaryDirectory(prefix="stage-i-4-drift-") as temporary:
            root = Path(temporary) / "stage_i_admission_synthetic"
            shutil.copytree(FIXTURES, root)
            manifest_path = root / "complete" / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["reviewer"] = "maintainer:different-reviewer"
            manifest_path.write_text(
                json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
            )
            code, _ = self._run(["--fixture-root", str(root)])
            self.assertEqual(code, 2)

    def test_json_output(self):
        with tempfile.TemporaryDirectory(prefix="stage-i-4-json-") as temporary:
            target = Path(temporary) / "report.json"
            code, _ = self._run(["--json", str(target)])
            self.assertEqual(code, 0)
            payload = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(payload["verifier"], "tools/verify/verify_stage_i_admission.py")
            self.assertTrue(payload["ok"])


if __name__ == "__main__":
    unittest.main()
