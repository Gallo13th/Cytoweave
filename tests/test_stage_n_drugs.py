"""Stage N-1 PRISM loading, RAF/MEK classification and adjudication tests.

The tests pin the properties ``docs/design/stage-n-erk-mechanistic.md`` §4-§5
and ``docs/reports/stage-n-n0-data-audit.md`` §1/§4 require from N-1:

* both PRISM table schemas are parsed strictly (closed exact header, LF/UTF-8,
  unique keys, finite values, ``NA`` preserved and never zero-filled);
* per-dose treatment rows collapse into one consistent annotation per
  ``broad_id``; inconsistent repeated metadata is rejected;
* RAF/MEK classification is by declared MOA token only: a drug without an MOA
  is ``UNADJUDICATED`` even when its target list names a module gene, an
  unrelated MOA is ``NOT_MODULE`` (even with an incidental MAP2K1 hit), and a
  classified drug with no dose-response rows is ``UNADJUDICATED`` with the
  ``no_dose_response_data`` reason;
* the module table exposes exactly the RAF/MEK subset with target genes,
  classes, adjudication and deterministic digests;
* real PRISM bytes stay local-only: repository paths are refused, URLs are
  refused and no loader opens a network connection;
* the committed fixture is self-authored deterministic CC0 data with pinned
  bytes/digests and no real PRISM/DepMap provenance.

All negative cases operate on throw-away fixture copies or small self-authored
temporary TSV files; the committed fixture bytes are never modified.
"""

from __future__ import annotations

import ast
import csv
from dataclasses import FrozenInstanceError, replace
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from cytoweave.errors import ContractError
import cytoweave.stage_n_drugs as stage_n
import cytoweave.stage_n_pathways as stage_n_pathways


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "stage_n_data" / "drugs"
MODULE_PATH = ROOT / "src" / "cytoweave" / "stage_n_drugs.py"

#: Pinned byte digests of the committed self-authored fixture.  A deliberate
#: regeneration must update these pins in the same change; silent drift fails.
PINNED_DIGESTS = {
    "README.md": "e7719790d98abc4a0f7ad1c755daf5a2d2cd36da499eb8094e15e5d2f6d53a81",
    "dose_response.csv": "19c4dfe1f016870e7dae6a8507c82fe05f495e13f27c28da14578d579632b1a5",
    "manifest.json": "31285be109530b1a31da65a3ad67eebc64187f150fa543a2a23307f606db0e18",
    "treatment_info.csv": "d02891dc10bcf3d5fd4ec0cea7f81a9bf81fe67b68cae468a48b934f16eec6b4",
}
CONTENT_DIGEST = "b86bfccc347a2414c4d991bc74644126756e0fed6352d142f3e64fa1ec34e5a5"
PINNED_COUNTS = {
    "adjudicated_module_drugs": 6,
    "classified_module_drugs": 7,
    "dose_response_cell_lines": 6,
    "dose_response_drugs": 10,
    "dose_response_excluded_rows": 0,
    "dose_response_missing_auc": 1,
    "dose_response_pairs": 60,
    "dose_response_passed": 58,
    "dose_response_screens": 1,
    "dose_response_rows": 60,
    "dual_raf_mek": 1,
    "mek_inhibitors": 5,
    "module_dose_response_rows": 36,
    "not_module_drugs": 2,
    "raf_inhibitors": 3,
    "treatment_drugs": 11,
    "treatment_rows": 33,
    "unadjudicated_module_drugs": 1,
    "unannotated_dose_broad_ids": 0,
    "unannotated_drugs": 2,
}

FORBIDDEN_NETWORK_MODULES = frozenset(
    {"socket", "urllib", "http", "requests", "ftplib", "smtplib", "ssl", "aiohttp", "httpx"}
)
FORBIDDEN_FIT_PREFIXES = ("fit", "predict", "train", "calibrate")


# ---------------------------------------------------------------------------
# Helpers


def _sha256_path(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict) -> None:
    path.write_bytes(
        (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode(
            "utf-8"
        )
    )


def _codes(caught: unittest.case._AssertRaisesContext) -> list[str]:
    return [diagnostic.code for diagnostic in caught.exception.report.errors]


def _copy_fixture(destination: Path) -> Path:
    target = destination / "drugs"
    shutil.copytree(FIXTURES, target)
    return target


def _write_csv(path: Path, columns: tuple[str, ...] | list[str], rows: list[list[str]]) -> None:
    buffer = io.StringIO()
    writer = csv.writer(buffer, delimiter=",", lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow(row)
    path.write_bytes(buffer.getvalue().encode("utf-8"))


_DEFAULT_TREATMENT = {
    "column_name": "BRD-K00000001-001-01-1::0.01::MTS999::SYN_PLATE",
    "broad_id": "BRD-K00000001-001-01-1",
    "dose": "0.01",
    "screen_id": "MTS999",
    "compound_plate": "SYN_PLATE",
    "name": "syn-raf-inhibitor-1",
    "moa": "RAF inhibitor",
    "target": "BRAF, RAF1",
    "disease.area": "oncology",
    "indication": "synthetic indication",
    "smiles": "C",
    "phase": "Launched",
}
_DEFAULT_DOSE = {
    "broad_id": "BRD-K00000001-001-01-1",
    "depmap_id": "ACH-000001",
    "ccle_name": "SYN_LUNG_A",
    "screen_id": "HTS999",
    "upper_limit": "1.000000",
    "lower_limit": "2.000000",
    "slope": "-0.020000",
    "r2": "0.900000",
    "auc": "0.820000",
    "ec50": "0.031000",
    "ic50": "0.021000",
    "name": "syn-raf-inhibitor-1",
    "moa": "RAF inhibitor",
    "target": "BRAF, RAF1",
    "disease.area": "oncology",
    "indication": "synthetic indication",
    "smiles": "C",
    "phase": "Launched",
    "passed_str_profiling": "TRUE",
    "row_name": "ACH-000001",
}


def _treatment_row(**overrides: str) -> list[str]:
    values = dict(_DEFAULT_TREATMENT)
    values.update(overrides)
    return [values[column] for column in stage_n.TREATMENT_COLUMNS]


def _dose_row(**overrides: str) -> list[str]:
    values = dict(_DEFAULT_DOSE)
    values.update(overrides)
    return [values[column] for column in stage_n.DOSE_RESPONSE_COLUMNS]


def _write_treatment(path: Path, rows: list[list[str]]) -> None:
    _write_csv(path, stage_n.TREATMENT_COLUMNS, rows)


def _write_dose_response(path: Path, rows: list[list[str]]) -> None:
    _write_csv(path, stage_n.DOSE_RESPONSE_COLUMNS, rows)


def _load_pair(
    directory: Path,
    treatment_rows: list[list[str]],
    dose_rows: list[list[str]] | None = None,
) -> stage_n.DrugDataset:
    treatment_path = directory / "treatment.tsv"
    dose_path = directory / "dose.tsv"
    _write_treatment(treatment_path, treatment_rows)
    _write_dose_response(dose_path, [] if dose_rows is None else dose_rows)
    return stage_n.load_prism_pair(
        treatment_path, dose_path, repo_root=None, allow_repository_path=True
    )


def _annotation(
    moa: str | None = "RAF inhibitor",
    target: str | None = "BRAF, RAF1",
    *,
    broad_id: str = "BRD-K00000001-001-01-1",
    name: str = "syn-drug",
) -> stage_n.DrugAnnotation:
    return stage_n.DrugAnnotation(
        broad_id=broad_id,
        name=name,
        moa=moa,
        target=target,
        disease_area="oncology",
        indication="synthetic indication",
        phase="Launched",
    )


class TestFixturePins(unittest.TestCase):
    def test_committed_fixture_file_digests(self) -> None:
        for name, expected in PINNED_DIGESTS.items():
            with self.subTest(name=name):
                self.assertEqual(_sha256_path(FIXTURES / name), expected)

    def test_manifest_identity_and_counts(self) -> None:
        manifest = _read_json(FIXTURES / "manifest.json")
        self.assertEqual(manifest["schema"], stage_n.FIXTURE_SCHEMA)
        self.assertEqual(manifest["fixture_id"], stage_n.FIXTURE_ID)
        self.assertEqual(manifest["fixture_version"], stage_n.FIXTURE_VERSION)
        self.assertEqual(manifest["license"], "CC0-1.0")
        self.assertFalse(manifest["network_used"])
        self.assertFalse(manifest["real_data"])
        self.assertEqual(manifest["content_digest"], CONTENT_DIGEST)
        self.assertEqual(manifest["counts"], PINNED_COUNTS)
        self.assertEqual(manifest["semantics"]["unannotated_status"], "UNADJUDICATED")

    def test_loader_returns_pinned_digests_and_counts(self) -> None:
        dataset = stage_n.load_drug_fixture()
        self.assertEqual(dataset.content_digest, CONTENT_DIGEST)
        self.assertEqual(dataset.counts, PINNED_COUNTS)
        self.assertTrue(dataset.fixture_manifest_digest)
        self.assertEqual(
            _sha256_path(FIXTURES / "manifest.json"), dataset.fixture_manifest_digest
        )

    def test_expected_digest_mismatch_rejected(self) -> None:
        with self.assertRaises(ContractError) as caught:
            stage_n.load_drug_fixture(expected_digest="0" * 64)
        self.assertIn("E-REF-001", _codes(caught))

    def test_committed_fixture_matches_writer(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            target = Path(raw) / "drugs"
            stage_n.write_synthetic_fixture(target)
            for name in [*PINNED_DIGESTS, "manifest.json"]:
                with self.subTest(name=name):
                    self.assertEqual((target / name).read_bytes(), (FIXTURES / name).read_bytes())

    def test_writer_requires_force(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            target = Path(raw) / "drugs"
            target.mkdir()
            (target / "junk.txt").write_bytes(b"junk")
            with self.assertRaises(ContractError) as caught:
                stage_n.write_synthetic_fixture(target)
            self.assertIn("E-SCHEMA-001", _codes(caught))
            stage_n.write_synthetic_fixture(target, force=True)
            self.assertTrue((target / "manifest.json").is_file())

    def test_tampered_member_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = _copy_fixture(Path(raw))
            path = root / "treatment_info.csv"
            path.write_bytes(path.read_bytes() + b"tamper\n")
            with self.assertRaises(ContractError) as caught:
                stage_n.load_drug_fixture(root)
            self.assertIn("E-REF-001", _codes(caught))

    def test_manifest_count_tamper_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = _copy_fixture(Path(raw))
            manifest = _read_json(root / "manifest.json")
            manifest["counts"]["treatment_drugs"] = 12
            _write_json(root / "manifest.json", manifest)
            with self.assertRaises(ContractError) as caught:
                stage_n.load_drug_fixture(root)
            self.assertIn("E-REF-001", _codes(caught))

    def test_manifest_real_data_flag_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = _copy_fixture(Path(raw))
            manifest = _read_json(root / "manifest.json")
            manifest["real_data"] = True
            _write_json(root / "manifest.json", manifest)
            with self.assertRaises(ContractError) as caught:
                stage_n.load_drug_fixture(root)
            self.assertIn("E-SCHEMA-001", _codes(caught))

    def test_loader_writes_nothing(self) -> None:
        before = {name: _sha256_path(FIXTURES / name) for name in PINNED_DIGESTS}
        stage_n.load_drug_fixture()
        after = {name: _sha256_path(FIXTURES / name) for name in PINNED_DIGESTS}
        self.assertEqual(before, after)


class TestTreatmentInfoLoader(unittest.TestCase):
    def test_fixture_treatment_table(self) -> None:
        table = stage_n.load_treatment_info()
        self.assertEqual(table.row_count, PINNED_COUNTS["treatment_rows"])
        self.assertEqual(len(table.annotations), PINNED_COUNTS["treatment_drugs"])
        self.assertTrue(all(count == 3 for count in table.dose_counts.values()))
        missing = [item for item in table.annotations if item.moa is None]
        self.assertEqual(len(missing), 2)
        braf = table.annotation_map["BRD-K00000001-001-01-1"]
        self.assertEqual(braf.targets, ("BRAF", "RAF1"))
        self.assertEqual(braf.module_targets, ("BRAF", "RAF1"))
        self.assertEqual(braf.target_classes, (stage_n.RAF_INHIBITOR,))

    def test_valid_minimal_table(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "treatment.tsv"
            _write_treatment(
                path,
                [
                    _treatment_row(),
                    _treatment_row(column_name="c2", dose="0.1"),
                ],
            )
            table = stage_n.load_treatment_info(path)
            self.assertEqual(table.row_count, 2)
            self.assertEqual(table.broad_ids, ("BRD-K00000001-001-01-1",))
            self.assertEqual(table.dose_counts["BRD-K00000001-001-01-1"], 2)

    def test_header_schema_is_closed(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "treatment.tsv"
            _write_csv(path, [*stage_n.TREATMENT_COLUMNS, "extra"], [_treatment_row() + ["x"]])
            with self.assertRaises(ContractError) as caught:
                stage_n.load_treatment_info(path)
            self.assertIn("E-SCHEMA-001", _codes(caught))

    def test_line_ending_and_bom_policy(self) -> None:
        # Real PRISM releases use CRLF; that must be accepted.  A bare CR, a
        # mixed line ending, a BOM or a missing final newline stays rejected.
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "treatment.csv"
            _write_treatment(path, [_treatment_row()])
            good = path.read_bytes()
            path.write_bytes(good.replace(b"\n", b"\r\n"))
            crlf_table = stage_n.load_treatment_info(path)
            self.assertEqual(crlf_table.row_count, 1)
            for label, bytes_ in (
                ("bom", b"\xef\xbb\xbf" + good),
                ("bare CR", good.replace(b"\n", b"\r")),
                ("mixed", good.replace(b"\n", b"\r\n", 1)),
                ("no trailing newline", good.rstrip(b"\n")),
                ("tab separated", good.replace(b",", b"\t")),
            ):
                with self.subTest(label=label):
                    path.write_bytes(bytes_)
                    with self.assertRaises(ContractError):
                        stage_n.load_treatment_info(path)

    def test_row_width_and_unique_column_name(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "treatment.tsv"
            _write_treatment(path, [[*_treatment_row(), "extra"]])
            with self.assertRaises(ContractError) as caught:
                stage_n.load_treatment_info(path)
            self.assertIn("E-SCHEMA-001", _codes(caught))
            _write_treatment(path, [_treatment_row(), _treatment_row()])
            with self.assertRaises(ContractError) as caught:
                stage_n.load_treatment_info(path)
            self.assertIn("E-MAP-001", _codes(caught))

    def test_inconsistent_annotation_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "treatment.tsv"
            _write_treatment(
                path,
                [
                    _treatment_row(),
                    _treatment_row(column_name="c2", dose="0.1", moa="MEK inhibitor"),
                ],
            )
            with self.assertRaises(ContractError) as caught:
                stage_n.load_treatment_info(path)
            self.assertIn("E-MAP-001", _codes(caught))

    def test_invalid_dose_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "treatment.tsv"
            for dose in ("0", "-0.01", "NA", "not-a-number"):
                with self.subTest(dose=dose):
                    _write_treatment(path, [_treatment_row(dose=dose)])
                    with self.assertRaises(ContractError) as caught:
                        stage_n.load_treatment_info(path)
                    self.assertIn("E-NUM-001", _codes(caught))

    def test_invalid_identifiers_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "treatment.tsv"
            _write_treatment(path, [_treatment_row(broad_id="not-a-broad-id")])
            with self.assertRaises(ContractError) as caught:
                stage_n.load_treatment_info(path)
            self.assertIn("E-SCHEMA-001", _codes(caught))

    def test_missing_annotation_tokens_are_none(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "treatment.tsv"
            _write_treatment(
                path,
                [_treatment_row(moa="NA", target="NA", indication="", phase="NA")],
            )
            table = stage_n.load_treatment_info(path)
            annotation = table.annotations[0]
            self.assertIsNone(annotation.moa)
            self.assertIsNone(annotation.target)
            self.assertIsNone(annotation.indication)
            self.assertIsNone(annotation.phase)
            self.assertEqual(annotation.targets, ())

    def test_invalid_target_text_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "treatment.tsv"
            for target in ("BRAF, BRAF", "bad gene!", "BRAF,,RAF1"):
                with self.subTest(target=target):
                    _write_treatment(path, [_treatment_row(target=target)])
                    with self.assertRaises(ContractError):
                        stage_n.load_treatment_info(path)

    def test_path_guards(self) -> None:
        with self.assertRaises(ContractError) as caught:
            stage_n.load_treatment_info("https://example.invalid/treatment.csv")
        self.assertIn("E-SCHEMA-001", _codes(caught))
        with self.assertRaises(ContractError) as caught:
            stage_n.load_treatment_info("/no/such/treatment.tsv")
        self.assertIn("E-REF-001", _codes(caught))


class TestDoseResponseLoader(unittest.TestCase):
    def test_fixture_dose_response_table(self) -> None:
        table = stage_n.load_dose_response()
        self.assertEqual(len(table.records), PINNED_COUNTS["dose_response_rows"])
        self.assertEqual(len(table.broad_ids), PINNED_COUNTS["dose_response_drugs"])
        self.assertEqual(len(table.cell_lines), PINNED_COUNTS["dose_response_cell_lines"])
        self.assertEqual(
            sum(1 for record in table.records if record.auc is None),
            PINNED_COUNTS["dose_response_missing_auc"],
        )
        self.assertEqual(
            sum(1 for record in table.records if record.passed_str_profiling),
            PINNED_COUNTS["dose_response_passed"],
        )
        summaries = table.summaries()
        self.assertEqual(summaries["BRD-K00000001-001-01-1"].rows, 6)

    def test_valid_minimal_row(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "dose.tsv"
            _write_dose_response(path, [_dose_row()])
            table = stage_n.load_dose_response(path)
            self.assertEqual(len(table.records), 1)
            record = table.records[0]
            self.assertEqual(record.auc, 0.82)
            self.assertAlmostEqual(record.ec50, 0.031)
            self.assertTrue(record.passed_str_profiling)

    def test_header_and_width_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "dose.tsv"
            _write_csv(path, stage_n.DOSE_RESPONSE_COLUMNS[:-1], [_dose_row()[:-1]])
            with self.assertRaises(ContractError) as caught:
                stage_n.load_dose_response(path)
            self.assertIn("E-SCHEMA-001", _codes(caught))
            _write_dose_response(path, [[*_dose_row(), "extra"]])
            with self.assertRaises(ContractError) as caught:
                stage_n.load_dose_response(path)
            self.assertIn("E-SCHEMA-001", _codes(caught))

    def test_duplicate_pair_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "dose.tsv"
            _write_dose_response(path, [_dose_row(), _dose_row()])
            with self.assertRaises(ContractError) as caught:
                stage_n.load_dose_response(path)
            self.assertIn("E-MAP-001", _codes(caught))

    def test_multiple_screens_kept_as_long_rows(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "dose.csv"
            _write_dose_response(
                path,
                [
                    _dose_row(),
                    _dose_row(screen_id="MTS006", auc="0.75"),
                ],
            )
            table = stage_n.load_dose_response(path)
            self.assertEqual(len(table.records), 2)
            summary = table.summaries()["BRD-K00000001-001-01-1"]
            self.assertEqual(summary.rows, 2)
            self.assertEqual(summary.pairs, 1)
            self.assertEqual(summary.screen_ids, ("HTS999", "MTS006"))

    def test_missing_depmap_rows_are_aggregated_exclusions(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "dose.csv"
            _write_dose_response(
                path,
                [
                    _dose_row(),
                    _dose_row(depmap_id="NA", ccle_name="NA", row_name="NA"),
                    _dose_row(depmap_id="NA", ccle_name="NA", row_name="NA"),
                ],
            )
            table = stage_n.load_dose_response(path)
            self.assertEqual(len(table.records), 1)
            self.assertEqual(len(table.excluded_rows), 1)
            exclusion = table.excluded_rows[0]
            self.assertEqual(exclusion.reason, "missing_depmap_id")
            self.assertEqual(exclusion.count, 2)
            self.assertEqual(
                table.excluded_rows[0].to_dict()["depmap_id_raw"], "NA"
            )

    def test_invalid_values_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "dose.tsv"
            cases = (
                {"depmap_id": "not-an-ach"},
                {"passed_str_profiling": "YES"},
                {"auc": "not-a-number"},
                {"name": ""},
                {"broad_id": "nope"},
            )
            for overrides in cases:
                with self.subTest(overrides=overrides):
                    _write_dose_response(path, [_dose_row(**overrides)])
                    with self.assertRaises(ContractError):
                        stage_n.load_dose_response(path)

    def test_non_estimable_numeric_tokens_are_missing(self) -> None:
        # The real audit found 20 rows with an "Inf" IC50; non-finite published
        # outcomes are mapped to missing, never to a fabricated finite value.
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "dose.csv"
            _write_dose_response(
                path,
                [_dose_row(ic50="Inf", ec50="NaN", auc="-Inf")],
            )
            record = stage_n.load_dose_response(path).records[0]
            self.assertIsNone(record.ic50)
            self.assertIsNone(record.ec50)
            self.assertIsNone(record.auc)

    def test_na_is_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "dose.tsv"
            _write_dose_response(path, [_dose_row(auc="NA", ic50="NA", ec50="NA")])
            record = stage_n.load_dose_response(path).records[0]
            self.assertIsNone(record.auc)
            self.assertIsNone(record.ic50)
            self.assertIsNone(record.ec50)


class TestDrugClassification(unittest.TestCase):
    def test_raf_by_moa_and_target(self) -> None:
        classification = stage_n.classify_annotation(_annotation())
        self.assertEqual(classification.status, stage_n.CLASSIFIED)
        self.assertEqual(classification.classes, (stage_n.RAF_INHIBITOR,))
        self.assertEqual(classification.targets_in_module, ("BRAF", "RAF1"))
        self.assertTrue(classification.moa_evidence)
        self.assertTrue(classification.target_evidence)
        self.assertEqual(classification.reasons, ())

    def test_mek_by_moa_and_target(self) -> None:
        classification = stage_n.classify_annotation(
            _annotation("MEK inhibitor", "MAP2K1, MAP2K2")
        )
        self.assertEqual(classification.classes, (stage_n.MEK_INHIBITOR,))
        self.assertEqual(classification.targets_in_module, ("MAP2K1", "MAP2K2"))

    def test_dual_moa_has_canonical_class_order(self) -> None:
        classification = stage_n.classify_annotation(
            _annotation("MEK inhibitor, RAF inhibitor", "BRAF, MAP2K1")
        )
        self.assertEqual(
            classification.classes, (stage_n.RAF_INHIBITOR, stage_n.MEK_INHIBITOR)
        )

    def test_moa_normalisation(self) -> None:
        classification = stage_n.classify_annotation(
            _annotation("  raf   INHIBITOR ", "BRAF")
        )
        self.assertEqual(classification.status, stage_n.CLASSIFIED)
        self.assertEqual(stage_n.normalize_moa_tokens("RAF inhibitor, MEK  inhibitor"),
                         ("raf inhibitor", "mek inhibitor"))

    def test_incidental_target_is_not_module(self) -> None:
        classification = stage_n.classify_annotation(
            _annotation("SRC inhibitor", "MAP2K1, SRC")
        )
        self.assertEqual(classification.status, stage_n.NOT_MODULE)
        self.assertEqual(classification.classes, ())
        self.assertIn("incidental_module_target", classification.reasons)
        self.assertEqual(classification.targets_in_module, ("MAP2K1",))

    def test_unrelated_moa_is_not_module(self) -> None:
        classification = stage_n.classify_annotation(_annotation("EGFR inhibitor", "EGFR"))
        self.assertEqual(classification.status, stage_n.NOT_MODULE)
        self.assertEqual(classification.reasons, ("moa_not_raf_or_mek",))

    def test_missing_moa_is_unadjudicated_even_with_module_target(self) -> None:
        classification = stage_n.classify_annotation(_annotation(None, "BRAF"))
        self.assertEqual(classification.status, stage_n.UNADJUDICATED)
        self.assertEqual(classification.classes, ())
        self.assertIn("missing_moa", classification.reasons)
        self.assertIn("module_target_without_moa", classification.reasons)
        self.assertEqual(classification.targets_in_module, ("BRAF",))

    def test_missing_moa_and_target_is_unadjudicated(self) -> None:
        classification = stage_n.classify_annotation(_annotation(None, None))
        self.assertEqual(classification.status, stage_n.UNADJUDICATED)
        self.assertFalse(classification.target_evidence)
        self.assertEqual(classification.reasons, ("missing_moa",))

    def test_moa_only_target_missing_still_classified(self) -> None:
        classification = stage_n.classify_annotation(_annotation("MEK inhibitor", None))
        self.assertEqual(classification.status, stage_n.CLASSIFIED)
        self.assertEqual(classification.classes, (stage_n.MEK_INHIBITOR,))
        self.assertEqual(classification.targets_in_module, ())
        self.assertFalse(classification.target_evidence)
        self.assertEqual(classification.reasons, ("target_annotation_missing",))

    def test_moa_with_non_module_target_still_classified(self) -> None:
        classification = stage_n.classify_annotation(_annotation("MEK inhibitor", "MAP2K5"))
        self.assertEqual(classification.status, stage_n.CLASSIFIED)
        self.assertEqual(classification.targets_in_module, ())
        self.assertEqual(classification.targets_other, ("MAP2K5",))

    def test_exact_moa_token_rule(self) -> None:
        for moa in ("BRAF inhibitor", "mTOR inhibitor", "RAF inhibitor like"):
            with self.subTest(moa=moa):
                classification = stage_n.classify_annotation(_annotation(moa, "BRAF"))
                self.assertNotEqual(classification.status, stage_n.CLASSIFIED)

    def test_fixture_classification_summary(self) -> None:
        dataset = stage_n.load_drug_fixture()
        self.assertEqual(dataset.counts, PINNED_COUNTS)
        self.assertEqual(len(dataset.module_drugs.drugs), 7)
        self.assertEqual(len(dataset.module_drugs.adjudicated), 6)
        self.assertEqual(len(dataset.module_drugs.unadjudicated), 1)
        self.assertEqual(len(dataset.module_drugs.raf_drugs), 3)
        self.assertEqual(len(dataset.module_drugs.mek_drugs), 5)
        self.assertEqual(len(dataset.module_drugs.dual_drugs), 1)
        self.assertEqual(
            dataset.module_drugs.target_genes, stage_n.MODULE_TARGET_GENES
        )
        unadjudicated_ids = {
            item.broad_id for item in dataset.unadjudicated_classifications
        }
        self.assertEqual(
            unadjudicated_ids,
            {"BRD-K00000006-001-01-1", "BRD-K00000010-001-01-1"},
        )
        missing_moa = dataset.classifications_map["BRD-K00000010-001-01-1"]
        self.assertIn("module_target_without_moa", missing_moa.reasons)
        incidental = dataset.classifications_map["BRD-K00000008-001-01-1"]
        self.assertEqual(incidental.status, stage_n.NOT_MODULE)
        self.assertIn("incidental_module_target", incidental.reasons)
        moa_only = dataset.classifications_map["BRD-K00000005-001-01-1"]
        self.assertEqual(moa_only.status, stage_n.CLASSIFIED)
        self.assertFalse(moa_only.target_evidence)

    def test_objects_are_frozen(self) -> None:
        classification = stage_n.classify_annotation(_annotation())
        with self.assertRaises(FrozenInstanceError):
            classification.status = stage_n.UNADJUDICATED  # type: ignore[misc]
        annotation = _annotation()
        with self.assertRaises(FrozenInstanceError):
            annotation.name = "changed"  # type: ignore[misc]

    def test_invalid_classification_construction_rejected(self) -> None:
        with self.assertRaises(ContractError):
            stage_n.DrugClassification(
                broad_id="BRD-K00000001-001-01-1",
                status=stage_n.CLASSIFIED,
                classes=(),
                targets_in_module=(),
                targets_other=(),
                moa_evidence=True,
                target_evidence=False,
                reasons=(),
            )
        with self.assertRaises(ContractError):
            stage_n.DrugClassification(
                broad_id="BRD-K00000001-001-01-1",
                status=stage_n.NOT_MODULE,
                classes=(stage_n.RAF_INHIBITOR,),
                targets_in_module=(),
                targets_other=(),
                moa_evidence=True,
                target_evidence=False,
                reasons=(),
            )

    def test_parse_target_text(self) -> None:
        self.assertEqual(stage_n.parse_target_text("BRAF, RAF1"), ("BRAF", "RAF1"))
        self.assertEqual(stage_n.parse_target_text(None), ())
        with self.assertRaises(ContractError):
            stage_n.parse_target_text("BRAF,,RAF1")


class TestJoinAndAdjudication(unittest.TestCase):
    def test_fixture_module_table(self) -> None:
        dataset = stage_n.load_drug_fixture()
        self.assertEqual(dataset.module_drugs.cell_lines, tuple(
            f"ACH-{number:06d}" for number in range(1, 7)
        ))
        self.assertEqual(dataset.module_drugs.dose_response_rows, 36)
        no_data = [
            drug
            for drug in dataset.module_drugs.unadjudicated
            if drug.broad_id == "BRD-K00000011-001-01-1"
        ]
        self.assertEqual(len(no_data), 1)
        self.assertEqual(no_data[0].reasons, ("no_dose_response_data",))
        self.assertIsNone(no_data[0].summary)
        self.assertEqual(len(dataset.unannotated_dose_broad_ids), 0)
        self.assertEqual(
            dataset.module_drugs.digest,
            dataset.module_drugs.digest,
        )

    def test_classified_without_dose_rows_is_unadjudicated(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            dataset = _load_pair(
                Path(raw),
                [_treatment_row(moa="MEK inhibitor", target="MAP2K1")],
                [],
            )
            self.assertEqual(len(dataset.module_drugs.drugs), 1)
            drug = dataset.module_drugs.drugs[0]
            self.assertEqual(drug.adjudication, stage_n.UNADJUDICATED)
            self.assertEqual(drug.reasons, ("no_dose_response_data",))

    def test_unannotated_dose_broad_id_is_surfaced(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            dataset = _load_pair(
                Path(raw),
                [_treatment_row()],
                [
                    _dose_row(),
                    _dose_row(
                        broad_id="BRD-K99999999-001-01-1",
                        name="unknown-drug",
                    ),
                ],
            )
            self.assertEqual(
                dataset.unannotated_dose_broad_ids, ("BRD-K99999999-001-01-1",)
            )
            self.assertEqual(dataset.counts["unannotated_dose_broad_ids"], 1)
            self.assertNotIn(
                "BRD-K99999999-001-01-1",
                {drug.broad_id for drug in dataset.module_drugs.drugs},
            )

    def test_annotation_mismatch_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw)
            for overrides in (
                {"name": "different-name"},
                {"moa": "MEK inhibitor"},
                {"target": "EGFR"},
            ):
                with self.subTest(overrides=overrides):
                    _write_treatment(path / "treatment.tsv", [_treatment_row()])
                    _write_dose_response(path / "dose.tsv", [_dose_row(**overrides)])
                    with self.assertRaises(ContractError) as caught:
                        stage_n.load_prism_pair(
                            path / "treatment.tsv",
                            path / "dose.tsv",
                            repo_root=None,
                            allow_repository_path=True,
                        )
                    self.assertIn("E-MAP-001", _codes(caught))

    def test_dose_row_missing_annotation_is_compatible(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            dataset = _load_pair(
                Path(raw),
                [_treatment_row(moa="MEK inhibitor", target="MAP2K1")],
                [_dose_row(moa="NA", target="NA")],
            )
            drug = dataset.module_drugs.drugs[0]
            self.assertEqual(drug.classification.classes, (stage_n.MEK_INHIBITOR,))
            self.assertEqual(drug.adjudication, stage_n.ADJUDICATED)

    def test_unadjudicated_classifications_excluded_from_module_table(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            dataset = _load_pair(
                Path(raw),
                [
                    _treatment_row(moa="NA", target="BRAF"),
                    _treatment_row(
                        column_name="c2",
                        broad_id="BRD-K00000002-001-01-1",
                        moa="RAF inhibitor",
                        target="BRAF",
                    ),
                ],
                [
                    _dose_row(
                        broad_id="BRD-K00000002-001-01-1",
                        name="syn-raf-inhibitor-1",
                        moa="NA",
                        target="NA",
                    ),
                ],
            )
            self.assertEqual(len(dataset.unadjudicated_classifications), 1)
            self.assertEqual(len(dataset.module_drugs.drugs), 1)
            self.assertEqual(
                dataset.module_drugs.drugs[0].broad_id, "BRD-K00000002-001-01-1"
            )

    def test_dataset_is_deterministic(self) -> None:
        first = stage_n.load_drug_fixture()
        second = stage_n.load_drug_fixture()
        self.assertEqual(first.content_digest, second.content_digest)
        self.assertEqual(first.to_dict(), second.to_dict())
        self.assertEqual(
            first.classifications_map["BRD-K00000009-001-01-1"].digest,
            second.classifications_map["BRD-K00000009-001-01-1"].digest,
        )


class TestLocalOnlyAndOffline(unittest.TestCase):
    def test_repository_paths_refused_by_default(self) -> None:
        with self.assertRaises(ContractError) as caught:
            stage_n.load_prism_pair(
                FIXTURES / "treatment_info.csv", FIXTURES / "dose_response.csv"
            )
        self.assertIn("E-SCHEMA-001", _codes(caught))
        with self.assertRaises(ContractError) as caught:
            stage_n.load_prism_directory(FIXTURES)
        self.assertIn("E-SCHEMA-001", _codes(caught))

    def test_explicit_override_for_throw_away_copies(self) -> None:
        dataset = stage_n.load_prism_pair(
            FIXTURES / "treatment_info.csv",
            FIXTURES / "dose_response.csv",
            allow_repository_path=True,
        )
        self.assertEqual(dataset.content_digest, CONTENT_DIGEST)

    def test_local_directory_loader_accepts_prism_file_names(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            shutil.copyfile(
                FIXTURES / "treatment_info.csv", root / stage_n.TREATMENT_FILENAME
            )
            shutil.copyfile(
                FIXTURES / "dose_response.csv", root / stage_n.DOSE_RESPONSE_FILENAME
            )
            dataset = stage_n.load_prism_directory(root)
            self.assertEqual(dataset.content_digest, CONTENT_DIGEST)
            missing = root / "missing"
            missing.mkdir()
            with self.assertRaises(ContractError) as caught:
                stage_n.load_prism_directory(missing)
            self.assertIn("E-REF-001", _codes(caught))

    def test_urls_refused(self) -> None:
        with self.assertRaises(ContractError) as caught:
            stage_n.load_treatment_info("https://example.invalid/treatment.csv")
        self.assertIn("E-SCHEMA-001", _codes(caught))
        with self.assertRaises(ContractError) as caught:
            stage_n.load_prism_pair(
                "https://example.invalid/treatment.csv",
                "https://example.invalid/dose.csv",
                repo_root=None,
            )
        self.assertIn("E-SCHEMA-001", _codes(caught))

    def test_loader_writes_nothing_to_source_directory(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            shutil.copyfile(
                FIXTURES / "treatment_info.csv", root / stage_n.TREATMENT_FILENAME
            )
            shutil.copyfile(
                FIXTURES / "dose_response.csv", root / stage_n.DOSE_RESPONSE_FILENAME
            )
            before = {
                path.name: _sha256_path(path) for path in root.iterdir() if path.is_file()
            }
            stage_n.load_prism_directory(root)
            after = {
                path.name: _sha256_path(path) for path in root.iterdir() if path.is_file()
            }
            self.assertEqual(before, after)

    def test_no_network_imports(self) -> None:
        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
        imports: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module.split(".")[0])
        self.assertFalse(imports & FORBIDDEN_NETWORK_MODULES, imports)

    def test_loading_uses_no_socket(self) -> None:
        def blocked(*args, **kwargs):
            raise AssertionError("Stage N-1 opened a network connection")

        with mock.patch("socket.socket", side_effect=blocked), mock.patch(
            "socket.create_connection", side_effect=blocked
        ), mock.patch("urllib.request.urlopen", side_effect=blocked):
            stage_n.load_drug_fixture()
            stage_n.load_treatment_info()
            stage_n.load_dose_response()

    def test_no_fitting_or_black_box_api(self) -> None:
        names = {name for name in dir(stage_n) if not name.startswith("_")}
        for name in names:
            for prefix in FORBIDDEN_FIT_PREFIXES:
                self.assertFalse(name.startswith(prefix), name)

    def test_declared_mapping_scope(self) -> None:
        scope = stage_n.DRUG_MAPPING_SCOPE
        self.assertTrue(scope.local_only)
        self.assertFalse(scope.network_access)
        self.assertFalse(scope.black_box)
        self.assertTrue(scope.raf_mek_only)
        self.assertEqual(
            scope.to_dict(),
            {
                "local_only": True,
                "network_access": False,
                "black_box": False,
                "raf_mek_only": True,
                "target_or_moa_required": True,
            },
        )
        with self.assertRaises(ContractError) as caught:
            replace(scope, network_access=True)
        self.assertIn("E-EVIDENCE-001", _codes(caught))


class TestIntegrationWithPathwayFixture(unittest.TestCase):
    def test_drug_cell_lines_exist_in_pathway_feature_fixture(self) -> None:
        drug_dataset = stage_n.load_drug_fixture()
        feature_dataset = stage_n_pathways.load_feature_fixture()
        known = set(feature_dataset.cell_line_ids)
        self.assertTrue(set(drug_dataset.dose_response.cell_lines) <= known)

    def test_module_targets_are_declared_pathway_entities(self) -> None:
        pathway_genes = {
            gene
            for node in stage_n_pathways.PATHWAY_MODULE.nodes
            for gene in node.member_genes
        }
        self.assertTrue(set(stage_n.MODULE_TARGET_GENES) <= pathway_genes)


if __name__ == "__main__":
    unittest.main()
