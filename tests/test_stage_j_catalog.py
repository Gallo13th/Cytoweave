"""Stage J-1 source catalog and controlled acquisition CLI.

The tests pin the properties J-1 must guarantee:

* the committed metadata-only fixture loads deterministically, with the
  ``PXD003660`` priority desk review at ``decision=NO_GO``,
  ``g4_evaluated=False`` and exactly the eight canonical G4 blocker IDs;
* the review schema has no path to a fabricated ``G4AdmissionReport``, G4
  count or evidence digest -- every such attempt is a strict-schema rejection;
* the rendered desk report is deterministic, location independent and keeps
  every real-data gate closed;
* ``report --offline`` never touches the network, ``probe`` is metadata-only
  behind an explicit opt-in with bounded timeouts/read caps and never writes
  data, and ``import-local`` only validates an authorized local directory and
  lock file;
* no raw or processed data bytes are committed in the fixture directory.

All negative cases operate on throw-away copies of the committed fixture; the
committed bytes are never modified.
"""

from __future__ import annotations

import ast
import contextlib
from dataclasses import FrozenInstanceError, fields, replace
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from cytoweave.errors import ContractError
import cytoweave.stage_i_admission as admission
import cytoweave.stage_j_catalog as catalog


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "stage_j_catalog"
MODULE_PATH = ROOT / "src" / "cytoweave" / "stage_j_catalog.py"
CLI_PATH = ROOT / "tools" / "data" / "stage_j_acquire.py"

#: Pinned content digests of the committed metadata-only fixture.  A deliberate
#: fixture regeneration must update these pins in the same change; a mismatch is
#: a hard failure, never a silent acceptance.
PINNED_MANIFEST_DIGEST = "e74ad4c52457846b2b54bc0fa5f6d5a9251e6689d72ad1cf185dad23e7383eb5"
PINNED_PRIMARY_REVIEW_DIGEST = (
    "f481df2047201b789eb2460420611ac048d7f3709814daee71ac847d1aaeeed3"
)
PINNED_SYNTHETIC_REVIEW_DIGEST = (
    "27eeb04b21aef54d0b1141a0cfc556a533de2a054c079aeb5b556c36c842110f"
)
PINNED_DESK_REPORT_DIGEST = (
    "f7ba1738cb4d6980a51692bdab3cbcc9e06ac667d403fef648a936aacfa54e41"
)

#: Local absolute-path markers that must never appear in a report.
LOCAL_PATH_MARKERS = ("/Users/", "/home/", "/private/", "file://", "C:\\", "D:\\")

REAL_ACCESSIONS = {"PXD003660", "PXD044049", "GSE50107", "ST003260"}

NETWORK_MODULES = frozenset(
    {"urllib", "http", "socket", "ssl", "requests", "urllib3", "aiohttp", "ftplib"}
)


def _dumps(payload: object) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: object) -> None:
    path.write_text(_dumps(payload), encoding="utf-8")


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _load_cli():
    spec = importlib.util.spec_from_file_location("stage_j_acquire_under_test", CLI_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CLI = _load_cli()


def _module_level_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.add((node.module or "").split(".")[0])
    return names


def _nested_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for inner in ast.walk(node):
            if isinstance(inner, ast.Import):
                names.update(alias.name.split(".")[0] for alias in inner.names)
            elif isinstance(inner, ast.ImportFrom):
                names.add((inner.module or "").split(".")[0])
    return names


class _FakeResponse:
    def __init__(self, *, status: int | None = 200, headers: dict | None = None, body: bytes = b""):
        self.status = status
        self.headers = headers if headers is not None else {}
        self._body = body
        self.closed = False

    def read(self, amount: int | None = None) -> bytes:
        if amount is None:
            return self._body
        return self._body[:amount]

    def close(self) -> None:
        self.closed = True


class _RecordingOpener:
    def __init__(self, response=None, error: Exception | None = None):
        self.response = response
        self.error = error
        self.calls: list[tuple[str, str, float]] = []

    def __call__(self, request, timeout):
        self.calls.append((request.full_url, request.get_method(), timeout))
        if self.error is not None:
            raise self.error
        return self.response


class CatalogFixtureCase(unittest.TestCase):
    """Helpers over throw-away copies of the committed metadata-only fixture."""

    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory(prefix="stage-j-1-")
        self.addCleanup(self._temporary.cleanup)
        self.tmp = Path(self._temporary.name)
        self._copy_counter = 0

    # -- fixture surgery ----------------------------------------------------

    def copy_fixture(self, name: str | None = None) -> Path:
        self._copy_counter += 1
        target = self.tmp / (name or f"fixture-{self._copy_counter}")
        shutil.copytree(FIXTURES, target)
        return target

    def resign(self, root: Path, file_id: str, raw: bytes) -> None:
        """Update one manifest row byte length and SHA-256 after a rewrite."""

        manifest = _read_json(root / "manifest.json")
        row = next(item for item in manifest["files"] if item["file_id"] == file_id)
        row["bytes"] = len(raw)
        row["sha256"] = _sha(raw)
        _write_json(root / "manifest.json", manifest)

    def rewrite_review(self, mutator, *, kind: str = "primary", root: Path | None = None) -> Path:
        target = root if root is not None else self.copy_fixture()
        file_name, file_id = (
            ("catalog_review.json", "catalog_review")
            if kind == "primary"
            else ("synthetic_catalog.json", "synthetic_catalog")
        )
        payload = _read_json(target / file_name)
        mutator(payload)
        raw = _dumps(payload).encode("utf-8")
        (target / file_name).write_bytes(raw)
        self.resign(target, file_id, raw)
        return target

    def rewrite_manifest(self, mutator, *, root: Path | None = None) -> Path:
        target = root if root is not None else self.copy_fixture()
        manifest = _read_json(target / "manifest.json")
        mutator(manifest)
        _write_json(target / "manifest.json", manifest)
        return target

    def replace_file(self, root: Path, file_id: str, raw: bytes) -> None:
        manifest = _read_json(root / "manifest.json")
        row = next(item for item in manifest["files"] if item["file_id"] == file_id)
        (root / row["path"]).write_bytes(raw)
        self.resign(root, file_id, raw)

    # -- assertions ---------------------------------------------------------

    def assert_contract_error(self, function, codes=("E-SCHEMA-001", "E-REF-001")):
        with self.assertRaises(ContractError) as raised:
            function()
        observed = {diagnostic.code for diagnostic in raised.exception.report.errors}
        expected = set(codes) if isinstance(codes, (list, tuple, set)) else {codes}
        self.assertTrue(
            observed & expected,
            f"expected one of {sorted(expected)}, observed {sorted(observed)}",
        )
        return raised.exception

    def load(self, root: Path | None = None) -> catalog.CatalogFixture:
        return catalog.load_catalog_fixture(root if root is not None else FIXTURES)


class FixtureLoadTests(CatalogFixtureCase):
    def test_committed_fixture_loads_with_pinned_digests(self):
        fixture = self.load()
        self.assertEqual(fixture.schema, catalog.CATALOG_FIXTURE_SCHEMA)
        self.assertEqual(fixture.fixture_id, "stage_j_catalog")
        self.assertEqual(fixture.manifest_digest, PINNED_MANIFEST_DIGEST)
        self.assertEqual(fixture.primary_review.digest, PINNED_PRIMARY_REVIEW_DIGEST)
        self.assertIsNotNone(fixture.synthetic_review)
        self.assertEqual(fixture.synthetic_review.digest, PINNED_SYNTHETIC_REVIEW_DIGEST)
        self.assertEqual(
            {item.role for item in fixture.files},
            {"primary_review", "synthetic_review", "documentation"},
        )

    def test_priority_review_is_pxd003660_no_go_without_g4(self):
        review = self.load().primary_review
        self.assertEqual(review.priority_accession, "PXD003660")
        self.assertEqual(review.priority_accession, catalog.CURRENT_PRIORITY_ACCESSION)
        self.assertEqual(review.decision, catalog.DECISION_NO_GO)
        self.assertIs(review.g4_evaluated, False)
        self.assertIsNone(review.g4_report_digest)
        self.assertIs(review.synthetic, False)
        self.assertEqual(review.priority_source.status, "listed")

    def test_eight_blockers_are_the_canonical_g4_order(self):
        review = self.load().primary_review
        self.assertEqual(
            tuple(item.check_id for item in review.blockers), catalog.G4_BLOCKER_IDS
        )
        self.assertEqual(catalog.G4_BLOCKER_IDS, admission.CHECK_IDS)
        for blocker in review.blockers:
            self.assertIn(blocker.status, catalog.DESK_STATUSES)
            self.assertTrue(blocker.blocker.strip())
            self.assertTrue(blocker.remedy.strip())
            self.assertTrue(blocker.source_ids)
        self.assertEqual(
            {item.check_id for item in review.blockers}, set(admission.CHECK_IDS)
        )

    def test_all_four_real_sources_and_synthetic_control_are_present(self):
        fixture = self.load()
        accessions = {source.accession for source in fixture.primary_review.sources}
        self.assertEqual(accessions, REAL_ACCESSIONS)
        self.assertEqual(
            fixture.primary_review.source("pxd003660").provider, "PRIDE"
        )
        self.assertEqual(fixture.primary_review.source("gse50107").provider, "GEO")
        self.assertEqual(
            fixture.primary_review.source("st003260").provider, "Metabolomics Workbench"
        )
        synthetic = fixture.synthetic_review
        self.assertIs(synthetic.synthetic, True)
        self.assertEqual(synthetic.decision, catalog.DECISION_NO_GO)
        self.assertIs(synthetic.g4_evaluated, False)
        self.assertEqual(synthetic.sources[0].provider, "SYNTHETIC")

    def test_sources_declare_provider_accession_version_terms_and_reviewer(self):
        review = self.load().primary_review
        for source in review.sources:
            self.assertIn(source.provider, catalog.PROVIDERS)
            self.assertTrue(source.accession)
            self.assertTrue(source.version)
            self.assertEqual(source.retrieved_at, "2026-12-10")
            self.assertTrue(source.source_url.startswith("https://"))
            self.assertIn(source.status, catalog.SOURCE_STATUSES)
            self.assertTrue(source.reviewer)
            self.assertTrue(source.notes.strip())
            self.assertIn(source.terms.terms_status, catalog.TERMS_STATUSES)
            self.assertIn(source.terms.redistribution, catalog.REDISTRIBUTION_STATES)
            self.assertTrue(source.terms.notes.strip())

    def test_nominal_declared_bytes_match_the_design_review(self):
        review = self.load().primary_review
        priority = review.source("pxd003660")
        declared = {item.name: item.bytes for item in priority.declared_bytes}
        self.assertEqual(declared["E20R3.dat-pride.pride.mztab.gz"], 272821)
        self.assertEqual(
            declared["20141208_MCF10A_E0point4R1_ETP_TMT10.raw"], 710702641
        )
        self.assertEqual(review.source("gse50107").declared_total_bytes, 1392640)
        self.assertEqual(review.source("st003260").declared_total_bytes, 8688880)
        self.assertEqual(review.source("pxd044049").declared_bytes, ())
        self.assertEqual(
            review.source("st003260").terms.redistribution, "not_allowed"
        )

    def test_fixture_directory_is_metadata_only(self):
        entries = sorted(path for path in FIXTURES.iterdir())
        self.assertTrue(entries)
        total = 0
        for path in entries:
            self.assertTrue(path.is_file(), f"{path.name} must be a flat file")
            self.assertFalse(path.is_symlink())
            self.assertIn(path.suffix.lower(), catalog.FIXTURE_SUFFIXES)
            raw = path.read_bytes()
            total += len(raw)
            self.assertNotIn(b"\x00", raw)
        self.assertLessEqual(total, catalog.MAX_FIXTURE_BYTES)
        names = {path.name for path in entries}
        self.assertEqual(
            names, {"manifest.json", "catalog_review.json", "synthetic_catalog.json", "README.md"}
        )
        # Third-party archive files are only *named* in the metadata projection.
        for raw_name in (
            "E20R3.dat-pride.pride.mztab.gz",
            "20141208_MCF10A_E0point4R1_ETP_TMT10.raw",
            "GSE50107_RAW.tar",
            "ST003260_Rawfiles.zip",
        ):
            self.assertFalse((FIXTURES / raw_name).exists())

    def test_fixture_load_is_deterministic_and_relocatable(self):
        first = catalog.load_catalog_fixture(FIXTURES)
        second = catalog.load_catalog_fixture(FIXTURES)
        self.assertEqual(first.manifest_digest, second.manifest_digest)
        self.assertEqual(first.primary_review.digest, second.primary_review.digest)
        relocated = self.tmp / "relocated"
        shutil.copytree(FIXTURES, relocated)
        third = catalog.load_catalog_fixture(relocated)
        self.assertEqual(third.manifest_digest, PINNED_MANIFEST_DIGEST)
        report_a = catalog.build_desk_review_report(first.primary_review)
        report_b = catalog.build_desk_review_report(third.primary_review)
        self.assertEqual(report_a.digest, report_b.digest)
        self.assertEqual(
            catalog.render_report_json(report_a), catalog.render_report_json(report_b)
        )
        self.assertEqual(
            catalog.render_report_markdown(report_a),
            catalog.render_report_markdown(report_b),
        )

    def test_single_review_loader_accepts_file_and_directory(self):
        from_file = catalog.load_catalog_review(FIXTURES / "catalog_review.json")
        from_directory = catalog.load_catalog_review(FIXTURES)
        self.assertEqual(from_file.digest, PINNED_PRIMARY_REVIEW_DIGEST)
        self.assertEqual(from_directory.digest, PINNED_PRIMARY_REVIEW_DIGEST)

    def test_default_fixture_directory_points_at_the_committed_fixture(self):
        self.assertEqual(catalog.default_fixture_directory(), FIXTURES)
        self.assertTrue((FIXTURES / "README.md").is_file())
        readme = (FIXTURES / "README.md").read_text(encoding="utf-8")
        self.assertIn("metadata only", readme.lower())
        self.assertIn("G4AdmissionReport", readme)


class FixtureManifestRejectionTests(CatalogFixtureCase):
    def test_tampered_review_bytes_are_rejected(self):
        root = self.copy_fixture()
        review_path = root / "catalog_review.json"
        review_path.write_bytes(review_path.read_bytes() + b" ")
        error = self.assert_contract_error(lambda: self.load(root), codes=("E-REF-001",))
        self.assertTrue(
            any("sha256" in diagnostic.path or "bytes" in diagnostic.path for diagnostic in error.report.errors)
        )

    def test_declared_byte_length_mismatch_is_rejected(self):
        def mutate(manifest):
            next(item for item in manifest["files"] if item["file_id"] == "catalog_review")[
                "bytes"
            ] += 1

        root = self.rewrite_manifest(mutate)
        self.assert_contract_error(lambda: self.load(root), codes=("E-REF-001",))

    def test_undeclared_file_is_rejected(self):
        root = self.copy_fixture()
        (root / "payload.raw").write_bytes(b"\x00raw spectra")
        self.assert_contract_error(lambda: self.load(root), codes=("E-REF-001",))

    def test_nested_directory_is_rejected(self):
        root = self.copy_fixture()
        (root / "nested").mkdir()
        (root / "nested" / "data.tsv").write_text("x\n", encoding="utf-8")
        self.assert_contract_error(lambda: self.load(root), codes=("E-REF-001",))

    def test_symlinked_member_is_rejected(self):
        root = self.copy_fixture()
        os.symlink(FIXTURES / "README.md", root / "link.json")
        self.assert_contract_error(lambda: self.load(root), codes=("E-REF-001",))

    def test_non_metadata_suffix_is_rejected(self):
        root = self.copy_fixture()
        raw = b"\x00binary payload"
        (root / "payload.mzml").write_bytes(raw)
        self.resign(root, "catalog_review", (root / "catalog_review.json").read_bytes())

        def mutate(manifest):
            manifest["files"].append(
                {
                    "file_id": "payload",
                    "path": "payload.mzml",
                    "bytes": len(raw),
                    "sha256": _sha(raw),
                    "role": "documentation",
                    "schema": None,
                }
            )

        self.rewrite_manifest(mutate, root=root)
        self.assert_contract_error(lambda: self.load(root), codes=("E-REF-001",))

    def test_oversize_fixture_is_rejected(self):
        root = self.copy_fixture()
        huge = ("x" * (catalog.MAX_FIXTURE_BYTES + 1024) + "\n").encode("utf-8")
        self.replace_file(root, "readme", huge)
        self.assert_contract_error(lambda: self.load(root), codes=("E-REF-001",))

    def test_two_primary_reviews_are_rejected(self):
        def mutate(manifest):
            for row in manifest["files"]:
                if row["file_id"] == "synthetic_catalog":
                    row["role"] = "primary_review"

        root = self.rewrite_manifest(mutate)
        self.assert_contract_error(lambda: self.load(root), codes=("E-SCHEMA-001",))

    def test_review_row_schema_mismatch_is_rejected(self):
        def mutate(manifest):
            for row in manifest["files"]:
                if row["file_id"] == "catalog_review":
                    row["schema"] = "cytoweave.stage_j.catalog_review/v2"

        root = self.rewrite_manifest(mutate)
        self.assert_contract_error(lambda: self.load(root), codes=("E-SCHEMA-001",))

    def test_forbidden_g4_report_manifest_key_is_rejected(self):
        def mutate(manifest):
            manifest["admission_report"] = {"decision": "GO"}

        root = self.rewrite_manifest(mutate)
        self.assert_contract_error(lambda: self.load(root), codes=("E-REF-001",))

    def test_unknown_manifest_key_is_rejected(self):
        def mutate(manifest):
            manifest["extra"] = 1

        root = self.rewrite_manifest(mutate)
        self.assert_contract_error(lambda: self.load(root), codes=("E-SCHEMA-001",))

    def test_wrong_fixture_schema_is_rejected(self):
        def mutate(manifest):
            manifest["schema"] = "cytoweave.stage_j.catalog_fixture/v9"

        root = self.rewrite_manifest(mutate)
        self.assert_contract_error(lambda: self.load(root), codes=("E-SCHEMA-001",))

    def test_missing_manifest_is_rejected(self):
        empty = self.tmp / "empty"
        empty.mkdir()
        self.assert_contract_error(lambda: self.load(empty), codes=("E-SCHEMA-001",))

    def test_synthetic_content_in_the_primary_slot_is_rejected(self):
        root = self.copy_fixture()
        synthetic_raw = (root / "synthetic_catalog.json").read_bytes()
        self.replace_file(root, "catalog_review", synthetic_raw)
        self.assert_contract_error(lambda: self.load(root), codes=("E-REF-001",))

    def test_duplicate_review_ids_are_rejected(self):
        review_id = self.load().primary_review.review_id

        def mutate(payload):
            payload["review_id"] = review_id

        root = self.rewrite_review(mutate, kind="synthetic")
        self.assert_contract_error(lambda: self.load(root), codes=("E-REF-001",))

    def test_unparseable_review_json_is_rejected(self):
        root = self.copy_fixture()
        raw = b"{not json"
        self.replace_file(root, "catalog_review", raw)
        self.assert_contract_error(lambda: self.load(root), codes=("E-SCHEMA-001",))


class StrictReviewSchemaTests(CatalogFixtureCase):
    def load_error(self, mutator, *, kind: str = "primary", codes=("E-SCHEMA-001", "E-REF-001")):
        root = self.rewrite_review(mutator, kind=kind)
        return self.assert_contract_error(lambda: self.load(root), codes=codes)

    # -- schema / decision / G4 fabrication ---------------------------------

    def test_wrong_review_schema_is_rejected(self):
        def mutate(payload):
            payload["schema"] = "cytoweave.stage_j.catalog_review/v9"

        self.load_error(mutate)

    def test_unknown_review_key_is_rejected(self):
        def mutate(payload):
            payload["extra"] = True

        self.load_error(mutate, codes=("E-SCHEMA-001",))

    def test_missing_required_key_is_rejected(self):
        def mutate(payload):
            del payload["notes"]

        self.load_error(mutate, codes=("E-SCHEMA-001",))

    def test_fabricated_g4_report_keys_are_rejected(self):
        for key in ("admission_report", "g4_checks", "g4_check_statuses", "evidence_digest"):
            with self.subTest(key=key):
                def mutate(payload, key=key):
                    payload[key] = {"decision": "GO"}

                self.load_error(mutate, codes=("E-REF-001",))

    def test_go_decision_is_rejected(self):
        def mutate(payload):
            payload["decision"] = "GO"

        self.load_error(mutate)

    def test_g4_evaluated_true_is_rejected(self):
        def mutate(payload):
            payload["g4_evaluated"] = True

        self.load_error(mutate, codes=("E-REF-001",))

    def test_fabricated_g4_report_digest_is_rejected(self):
        def mutate(payload):
            payload["g4_report_digest"] = "a" * 64

        self.load_error(mutate, codes=("E-REF-001",))

    def test_review_has_no_g4_report_fields(self):
        review = self.load().primary_review
        declared = {item.name for item in fields(review)}
        forbidden = catalog.FORBIDDEN_G4_KEYS - {"g4_report_digest"}
        self.assertEqual(forbidden & declared, set())
        to_dict = review.to_dict()
        self.assertEqual(
            set(to_dict),
            {
                "schema",
                "review_id",
                "review_version",
                "reviewer",
                "reviewed_at",
                "catalog_date",
                "priority_accession",
                "request",
                "sources",
                "blockers",
                "decision",
                "g4_evaluated",
                "g4_report_digest",
                "notes",
                "synthetic",
                "review_digest",
            },
        )
        self.assertIsNone(to_dict["g4_report_digest"])

    # -- blocker ledger -----------------------------------------------------

    def test_blocker_order_is_enforced(self):
        def mutate(payload):
            payload["blockers"][0], payload["blockers"][1] = (
                payload["blockers"][1],
                payload["blockers"][0],
            )

        self.load_error(mutate, codes=("E-SCHEMA-001",))

    def test_missing_blocker_is_rejected(self):
        def mutate(payload):
            payload["blockers"].pop()

        self.load_error(mutate, codes=("E-SCHEMA-001",))

    def test_duplicate_blocker_is_rejected(self):
        def mutate(payload):
            payload["blockers"][1] = payload["blockers"][0]

        self.load_error(mutate, codes=("E-SCHEMA-001",))

    def test_unknown_blocker_id_is_rejected(self):
        def mutate(payload):
            payload["blockers"][0]["check_id"] = "NOT_A_G4_CHECK"

        self.load_error(mutate, codes=("E-SCHEMA-001",))

    def test_g4_pass_status_is_rejected_in_a_desk_review(self):
        def mutate(payload):
            payload["blockers"][0]["status"] = "PASS"

        self.load_error(mutate, codes=("E-SCHEMA-001",))

    def test_empty_blocker_or_remedy_is_rejected(self):
        for field_name in ("blocker", "remedy"):
            with self.subTest(field=field_name):
                def mutate(payload, field_name=field_name):
                    payload["blockers"][0][field_name] = "   "

                self.load_error(mutate, codes=("E-SCHEMA-001",))

    def test_dangling_blocker_source_reference_is_rejected(self):
        def mutate(payload):
            payload["blockers"][0]["source_ids"] = ["missing_source"]

        self.load_error(mutate, codes=("E-REF-001",))

    # -- sources ------------------------------------------------------------

    def test_unknown_provider_is_rejected(self):
        def mutate(payload):
            payload["sources"][0]["provider"] = "Somewhere Else"

        self.load_error(mutate, codes=("E-SCHEMA-001",))

    def test_non_https_source_url_is_rejected(self):
        def mutate(payload):
            payload["sources"][0]["source_url"] = "http://www.ebi.ac.uk/pride"

        self.load_error(mutate, codes=("E-SCHEMA-001",))

    def test_local_absolute_path_text_is_rejected(self):
        def mutate(payload):
            payload["notes"][0] = "Downloaded from /Users/alice/stage-j/PXD003660.raw"

        self.load_error(mutate, codes=("E-REF-001",))

    def test_negative_declared_bytes_are_rejected(self):
        def mutate(payload):
            payload["sources"][0]["declared_bytes"][0]["bytes"] = -1

        self.load_error(mutate, codes=("E-SCHEMA-001",))

    def test_declared_archive_name_with_path_is_rejected(self):
        def mutate(payload):
            payload["sources"][0]["declared_bytes"][0]["name"] = "../escape.raw"

        self.load_error(mutate, codes=("E-SCHEMA-001",))

    def test_duplicate_source_ids_are_rejected(self):
        def mutate(payload):
            payload["sources"][1]["source_id"] = payload["sources"][0]["source_id"]

        self.load_error(mutate, codes=("E-SCHEMA-001",))

    def test_duplicate_provider_accession_pair_is_rejected(self):
        def mutate(payload):
            payload["sources"].append(dict(payload["sources"][0]))

        self.load_error(mutate, codes=("E-SCHEMA-001",))

    def test_priority_accession_must_be_a_reviewed_source(self):
        def mutate(payload):
            payload["priority_accession"] = "PXD999999"

        self.load_error(mutate, codes=("E-REF-001",))

    def test_reachable_probe_with_error_status_is_rejected(self):
        def mutate(payload):
            probe = payload["sources"][0]["probes"][-1]
            probe["http_status"] = 404
            probe["reachable"] = True

        self.load_error(mutate, codes=("E-REF-001",))

    def test_redistribution_allowed_without_effective_terms_is_rejected(self):
        def mutate(payload):
            terms = payload["sources"][0]["terms"]
            terms["redistribution"] = "allowed"
            terms["terms_status"] = "pending"

        self.load_error(mutate, codes=("E-REF-001",))

    # -- request / dates / synthetic flags ---------------------------------

    def test_zero_taxon_id_is_rejected(self):
        def mutate(payload):
            payload["request"]["taxon_id"] = 0

        self.load_error(mutate, codes=("E-SCHEMA-001",))

    def test_empty_intended_claims_are_rejected(self):
        def mutate(payload):
            payload["request"]["intended_claims"] = []

        self.load_error(mutate, codes=("E-SCHEMA-001",))

    def test_empty_notes_are_rejected(self):
        def mutate(payload):
            payload["notes"] = []

        self.load_error(mutate, codes=("E-SCHEMA-001",))

    def test_non_iso_date_is_rejected(self):
        def mutate(payload):
            payload["reviewed_at"] = "10/12/2026"

        self.load_error(mutate, codes=("E-SCHEMA-001",))

    def test_catalog_date_after_review_date_is_rejected(self):
        def mutate(payload):
            payload["reviewed_at"] = "2026-12-09"

        self.load_error(mutate, codes=("E-SCHEMA-001",))

    def test_real_review_cannot_contain_a_synthetic_source(self):
        def mutate(payload):
            payload["synthetic"] = True

        self.load_error(mutate, codes=("E-SCHEMA-001",))

    def test_synthetic_review_must_stay_no_go(self):
        def mutate(payload):
            payload["decision"] = "GO"

        self.load_error(mutate, kind="synthetic", codes=("E-SCHEMA-001",))


class DeskReportTests(CatalogFixtureCase):
    def report(self):
        return catalog.build_desk_review_report(self.load().primary_review)

    def test_report_is_truthful_no_go_with_eight_ordered_blockers(self):
        report = self.report()
        self.assertEqual(report.schema, catalog.DESK_REPORT_SCHEMA)
        self.assertEqual(report.decision, catalog.DECISION_NO_GO)
        self.assertIs(report.g4_evaluated, False)
        self.assertEqual(report.blocker_ids, catalog.G4_BLOCKER_IDS)
        self.assertEqual(len(report.blocker_statuses), 8)
        self.assertEqual(len(report.blockers), 8)
        self.assertEqual(len(report.remedies), 8)
        for status in report.blocker_statuses:
            self.assertIn(status, catalog.DESK_STATUSES)
        self.assertEqual(report.disabled_gates, catalog.DISABLED_GATES)
        self.assertEqual(report.priority_accession, "PXD003660")
        self.assertIsInstance(report, catalog.DeskReviewReport)
        self.assertFalse(isinstance(report, admission.G4AdmissionReport))

    def test_report_digest_is_pinned_and_deterministic(self):
        first = self.report()
        second = self.report()
        self.assertEqual(first.digest, PINNED_DESK_REPORT_DIGEST)
        self.assertEqual(first.digest, second.digest)
        self.assertEqual(
            catalog.render_report_json(first), catalog.render_report_json(second)
        )
        self.assertEqual(
            catalog.render_report_markdown(first), catalog.render_report_markdown(second)
        )

    def test_source_summaries_are_digest_bound_and_metadata_only(self):
        report = self.report()
        self.assertEqual(
            {summary.accession for summary in report.sources}, REAL_ACCESSIONS
        )
        priority = next(item for item in report.sources if item.accession == "PXD003660")
        self.assertEqual(priority.declared_file_count, 2)
        self.assertEqual(priority.declared_total_bytes, 272821 + 710702641)
        self.assertEqual(priority.status, "listed")
        st = next(item for item in report.sources if item.accession == "ST003260")
        self.assertEqual(st.redistribution, "not_allowed")

    def test_json_report_parses_and_leaks_no_local_path_or_payload(self):
        report = self.report()
        text = catalog.render_report_json(report)
        payload = json.loads(text)
        self.assertEqual(payload["schema"], catalog.DESK_REPORT_SCHEMA)
        self.assertEqual(payload["decision"], "NO_GO")
        self.assertIs(payload["g4_evaluated"], False)
        self.assertEqual(payload["open_blocker_count"], 8)
        self.assertEqual(payload["report_digest"], report.digest)
        self.assertEqual(payload["blocker_ids"], list(catalog.G4_BLOCKER_IDS))
        for marker in LOCAL_PATH_MARKERS:
            self.assertNotIn(marker, text)
        self.assertNotIn(str(ROOT), text)
        # The report carries aggregate counts, never remote file names or data payload.
        for payload_name in ("mztab", "TMT10.raw", "GSE50107_RAW.tar", "ST003260_Rawfiles.zip"):
            self.assertNotIn(payload_name, text)

    def test_markdown_report_is_complete_and_location_independent(self):
        report = self.report()
        text = catalog.render_report_markdown(report)
        self.assertIn("NO_GO", text)
        self.assertIn("never a G4 report", text)
        for check_id in catalog.G4_BLOCKER_IDS:
            self.assertIn(check_id, text)
        self.assertIn(report.review_digest, text)
        self.assertIn(report.digest, text)
        for marker in LOCAL_PATH_MARKERS:
            self.assertNotIn(marker, text)
        self.assertNotIn(str(ROOT), text)

    def test_go_desk_report_cannot_be_constructed(self):
        review = self.load().primary_review
        with self.assertRaises(ContractError):
            replace(review, decision="GO")
        with self.assertRaises(ContractError):
            replace(review, g4_evaluated=True)
        with self.assertRaises(ContractError):
            replace(review, g4_report_digest="a" * 64)
        report = self.report()
        with self.assertRaises(ContractError):
            replace(report, decision="GO")
        with self.assertRaises(ContractError):
            replace(report, g4_evaluated=True)

    def test_builder_rejects_a_non_review_object(self):
        self.assert_contract_error(lambda: catalog.build_desk_review_report({"decision": "NO_GO"}))

    def test_report_digest_binds_blocker_content(self):
        report = self.report()
        changed = replace(report, blockers=(("altered blocker",) + report.blockers[1:]))
        self.assertNotEqual(changed.digest, report.digest)

    def test_review_is_immutable(self):
        review = self.load().primary_review
        with self.assertRaises(FrozenInstanceError):
            review.decision = "GO"  # type: ignore[misc]

    def test_synthetic_review_renders_its_own_no_go_report(self):
        report = catalog.build_desk_review_report(self.load().synthetic_review)
        self.assertEqual(report.decision, catalog.DECISION_NO_GO)
        self.assertEqual(report.blocker_ids, catalog.G4_BLOCKER_IDS)
        self.assertIs(report.g4_evaluated, False)


class CliReportTests(CatalogFixtureCase):
    def run_cli(self, argv):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            code = CLI.main(argv)
        return code, stream.getvalue()

    def test_report_offline_emits_no_go_json(self):
        code, text = self.run_cli(["report", "--offline", str(FIXTURES)])
        self.assertEqual(code, CLI.EXIT_OK)
        payload = json.loads(text)
        self.assertEqual(payload["schema"], catalog.DESK_REPORT_SCHEMA)
        self.assertEqual(payload["decision"], "NO_GO")
        self.assertIs(payload["g4_evaluated"], False)
        self.assertEqual(payload["report_digest"], PINNED_DESK_REPORT_DIGEST)
        self.assertEqual(payload["blocker_ids"], list(catalog.G4_BLOCKER_IDS))

    def test_report_offline_default_fixture_path(self):
        code, text = self.run_cli(["report", "--offline"])
        self.assertEqual(code, CLI.EXIT_OK)
        self.assertEqual(json.loads(text)["decision"], "NO_GO")

    def test_report_writes_json_and_markdown_artifacts(self):
        json_path = self.tmp / "artifacts" / "review.json"
        markdown_path = self.tmp / "artifacts" / "review.md"
        code, text = self.run_cli(
            [
                "report",
                "--offline",
                str(FIXTURES),
                "--json",
                str(json_path),
                "--markdown",
                str(markdown_path),
            ]
        )
        self.assertEqual(code, CLI.EXIT_OK)
        self.assertTrue(json_path.is_file())
        self.assertTrue(markdown_path.is_file())
        self.assertEqual(json_path.read_text(encoding="utf-8"), text)
        on_disk = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(on_disk["report_digest"], PINNED_DESK_REPORT_DIGEST)
        markdown = markdown_path.read_text(encoding="utf-8")
        self.assertIn("NO_GO", markdown)
        for check_id in catalog.G4_BLOCKER_IDS:
            self.assertIn(check_id, markdown)

    def test_report_requires_explicit_offline_flag(self):
        stderr = io.StringIO()
        with self.assertRaises(SystemExit) as raised, contextlib.redirect_stderr(stderr):
            CLI.main(["report", str(FIXTURES)])
        self.assertEqual(raised.exception.code, 2)

    def test_report_tampered_fixture_exits_two(self):
        root = self.copy_fixture()
        review_path = root / "catalog_review.json"
        review_path.write_bytes(review_path.read_bytes() + b" ")
        code, text = self.run_cli(["report", "--offline", str(root)])
        self.assertEqual(code, CLI.EXIT_SCHEMA)
        payload = json.loads(text)
        self.assertEqual(payload["schema"], CLI.CLI_OUTPUT_SCHEMA)
        self.assertEqual(payload["error"], "schema_or_tamper")
        self.assertIn("E-REF-001", payload["diagnostic_codes"])
        self.assertEqual(payload["exit_code"], 2)

    def test_report_missing_fixture_exits_two(self):
        code, text = self.run_cli(["report", "--offline", str(self.tmp / "missing")])
        self.assertEqual(code, CLI.EXIT_SCHEMA)
        self.assertEqual(json.loads(text)["exit_code"], 2)

    def test_unexpected_go_stops_with_exit_three(self):
        class FakeLoaded:
            primary_review = type("FakeReview", (), {"decision": "GO"})()

        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            code = CLI.run_report(
                FIXTURES, offline=True, loader=lambda path: FakeLoaded()
            )
        self.assertEqual(code, CLI.EXIT_UNEXPECTED_GO)
        payload = json.loads(stream.getvalue())
        self.assertEqual(payload["error"], "unexpected_go")
        self.assertEqual(payload["exit_code"], 3)

    def test_report_offline_makes_no_network_call(self):
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("network used")):
            code, text = self.run_cli(["report", "--offline", str(FIXTURES)])
        self.assertEqual(code, CLI.EXIT_OK)
        self.assertEqual(json.loads(text)["decision"], "NO_GO")


class CliProbeTests(unittest.TestCase):
    def run_probe(self, urls, **kwargs):
        stream = io.StringIO()
        code = CLI.run_probe(urls, out=stream, **kwargs)
        return code, stream.getvalue()

    def test_probe_requires_explicit_opt_in_and_attempts_no_connection(self):
        opener = _RecordingOpener(_FakeResponse())
        code, text = self.run_probe(
            ["https://www.ebi.ac.uk/pride/ws/archive/v2/projects/PXD003660"],
            allow_network=False,
            opener=opener,
        )
        self.assertEqual(code, CLI.EXIT_SCHEMA)
        self.assertEqual(opener.calls, [])
        payload = json.loads(text)
        self.assertEqual(payload["error"], "network_opt_in_required")
        self.assertIs(payload["network_used"], False)

    def test_probe_head_is_metadata_only_and_writes_nothing(self):
        response = _FakeResponse(status=200, headers={"Content-Length": "1234"})
        opener = _RecordingOpener(response)
        code, text = self.run_probe(
            ["https://www.ebi.ac.uk/pride/ws/archive/v2/projects/PXD003660"],
            allow_network=True,
            opener=opener,
        )
        self.assertEqual(code, CLI.EXIT_OK)
        payload = json.loads(text)
        self.assertIs(payload["network_used"], True)
        self.assertIs(payload["writes_data"], False)
        self.assertEqual(payload["probe_count"], 1)
        probe = payload["probes"][0]
        self.assertIs(probe["reachable"], True)
        self.assertEqual(probe["http_status"], 200)
        self.assertEqual(probe["content_length_bytes"], 1234)
        self.assertEqual(probe["method"], "HEAD")
        self.assertEqual(len(opener.calls), 1)
        self.assertEqual(opener.calls[0][1], "HEAD")
        self.assertTrue(response.closed)

    def test_probe_get_discards_body_and_enforces_the_size_cap(self):
        response = _FakeResponse(status=200, headers={"Content-Length": "999999"})
        opener = _RecordingOpener(response)
        code, text = self.run_probe(
            ["https://www.ebi.ac.uk/pride/ws/archive/v2/projects/PXD003660"],
            allow_network=True,
            method="GET",
            max_bytes=128,
            opener=opener,
        )
        self.assertEqual(code, CLI.EXIT_PROBE_FAILED)
        payload = json.loads(text)
        self.assertEqual(payload["error"], "probe_failed")
        self.assertIs(payload["network_used"], False)
        self.assertTrue(response.closed)

    def test_probe_get_caps_a_stream_without_content_length(self):
        response = _FakeResponse(status=200, body=b"x" * 1024)
        opener = _RecordingOpener(response)
        code, text = self.run_probe(
            ["https://www.ebi.ac.uk/pride/ws/archive/v2/projects/PXD003660"],
            allow_network=True,
            method="GET",
            max_bytes=64,
            opener=opener,
        )
        self.assertEqual(code, CLI.EXIT_PROBE_FAILED)
        self.assertEqual(json.loads(text)["exit_code"], 4)

    def test_probe_404_is_recorded_as_not_reachable(self):
        response = _FakeResponse(status=404, headers={})
        opener = _RecordingOpener(response)
        code, text = self.run_probe(
            ["https://www.ebi.ac.uk/pride/ws/archive/v2/projects/PXD044049"],
            allow_network=True,
            opener=opener,
        )
        self.assertEqual(code, CLI.EXIT_OK)
        probe = json.loads(text)["probes"][0]
        self.assertIs(probe["reachable"], False)
        self.assertEqual(probe["http_status"], 404)

    def test_probe_refuses_disallowed_host_without_connecting(self):
        opener = _RecordingOpener(_FakeResponse())
        code, text = self.run_probe(
            ["https://evil.example.invalid/data"], allow_network=True, opener=opener
        )
        self.assertEqual(code, CLI.EXIT_SCHEMA)
        self.assertEqual(opener.calls, [])
        self.assertEqual(json.loads(text)["error"], "probe_refused")

    def test_probe_refuses_plain_http(self):
        opener = _RecordingOpener(_FakeResponse())
        code, _ = self.run_probe(
            ["http://www.ebi.ac.uk/pride/ws/archive/v2/projects/PXD003660"],
            allow_network=True,
            opener=opener,
        )
        self.assertEqual(code, CLI.EXIT_SCHEMA)
        self.assertEqual(opener.calls, [])

    def test_probe_refuses_timeout_and_size_cap_out_of_bounds(self):
        opener = _RecordingOpener(_FakeResponse())
        code, _ = self.run_probe(
            ["https://www.ebi.ac.uk/pride/ws/archive/v2/projects/PXD003660"],
            allow_network=True,
            timeout=CLI.MAX_PROBE_TIMEOUT_SECONDS + 1,
            opener=opener,
        )
        self.assertEqual(code, CLI.EXIT_SCHEMA)
        code, _ = self.run_probe(
            ["https://www.ebi.ac.uk/pride/ws/archive/v2/projects/PXD003660"],
            allow_network=True,
            max_bytes=CLI.MAX_PROBE_BYTES + 1,
            opener=opener,
        )
        self.assertEqual(code, CLI.EXIT_SCHEMA)
        self.assertEqual(opener.calls, [])

    def test_probe_transport_failure_exits_four(self):
        opener = _RecordingOpener(error=TimeoutError("timed out"))
        code, text = self.run_probe(
            ["https://www.ebi.ac.uk/pride/ws/archive/v2/projects/PXD003660"],
            allow_network=True,
            opener=opener,
        )
        self.assertEqual(code, CLI.EXIT_PROBE_FAILED)
        self.assertEqual(json.loads(text)["exit_code"], 4)

    def test_cli_probe_without_opt_in_exits_two(self):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            code = CLI.main(
                [
                    "probe",
                    "--url",
                    "https://www.ebi.ac.uk/pride/ws/archive/v2/projects/PXD003660",
                ]
            )
        self.assertEqual(code, CLI.EXIT_SCHEMA)
        self.assertEqual(json.loads(stream.getvalue())["error"], "network_opt_in_required")


class LocalImportFixtureCase(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory(prefix="stage-j-1-import-")
        self.addCleanup(self._temporary.cleanup)
        self.tmp = Path(self._temporary.name)
        self._dataset_counter = 0

    def make_dataset(self, *, lock_inside_root: bool = True):
        self._dataset_counter += 1
        root = self.tmp / f"authorized-{self._dataset_counter}"
        root.mkdir()
        payloads = {
            "raw/sample-1.bin": b"raw-bytes-not-redistributed",
            "processed/readings.tsv": b"analyte_id\tvalue\nA\t1.0\n",
        }
        rows = []
        for index, (relative, raw) in enumerate(sorted(payloads.items())):
            member = root / relative
            member.parent.mkdir(parents=True, exist_ok=True)
            member.write_bytes(raw)
            rows.append(
                {
                    "file_id": f"file{index}",
                    "path": relative,
                    "bytes": len(raw),
                    "sha256": _sha(raw),
                    "role": "data" if relative.startswith("raw") else "conversion_output",
                    "parent_sha256": None,
                }
            )
        lock = {
            "schema": catalog.LOCAL_IMPORT_LOCK_SCHEMA,
            "lock_id": "stage_j:lock:pxd003660:local:1",
            "reviewer": "stage-j-maintainer",
            "version": "1.0.0",
            "retrieved_at": "2026-12-10",
            "source": {
                "provider": "PRIDE",
                "accession": "PXD003660",
                "version": "pride-archive-entry-snapshot-2026-12-10",
                "retrieved_at": "2026-12-10",
                "license_uri": "https://www.ebi.ac.uk/about/terms-of-use",
                "license_scope": "local analysis only; no redistribution",
                "redistribution": "local_only",
                "approval": "maintainer_approved",
            },
            "conversion": {
                "script": "tools/data/stage_j_normalize.py",
                "version": "1.0.0",
                "config_digest": "b" * 64,
            },
            "files": rows,
        }
        lock_path = (root if lock_inside_root else self.tmp) / "source.lock.json"
        _write_json(lock_path, lock)
        return root, lock, lock_path

    def rewrite_lock(self, lock: dict, lock_path: Path) -> None:
        _write_json(lock_path, lock)

    def assert_contract_error(self, function):
        with self.assertRaises(ContractError) as raised:
            function()
        return raised.exception


class LocalImportValidationTests(LocalImportFixtureCase):
    def test_valid_local_import_is_deterministic_and_closed(self):
        root, lock, lock_path = self.make_dataset()
        first = catalog.validate_local_import(root, lock_path)
        second = catalog.validate_local_import(root, lock_path)
        self.assertEqual(first.digest, second.digest)
        self.assertEqual(first.schema, catalog.LOCAL_IMPORT_REPORT_SCHEMA)
        self.assertEqual(first.files_verified, 2)
        expected_bytes = sum(
            len((root / entry["path"]).read_bytes()) for entry in lock["files"]
        )
        self.assertEqual(first.bytes_verified, expected_bytes)
        self.assertIs(first.local_only, True)
        self.assertIs(first.network_used, False)
        self.assertIs(first.import_ready, True)
        self.assertEqual(first.disabled_gates, catalog.DISABLED_GATES)

    def test_tampered_local_bytes_are_rejected(self):
        root, _, lock_path = self.make_dataset()
        (root / "processed" / "readings.tsv").write_bytes(b"tampered\n")
        self.assert_contract_error(lambda: catalog.validate_local_import(root, lock_path))

    def test_missing_declared_file_is_rejected(self):
        root, _, lock_path = self.make_dataset()
        (root / "raw" / "sample-1.bin").unlink()
        self.assert_contract_error(lambda: catalog.validate_local_import(root, lock_path))

    def test_undeclared_local_file_is_rejected(self):
        root, _, lock_path = self.make_dataset()
        (root / "raw" / "extra.bin").write_bytes(b"unlocked bytes")
        self.assert_contract_error(lambda: catalog.validate_local_import(root, lock_path))

    def test_lock_path_escape_is_rejected(self):
        root, lock, lock_path = self.make_dataset()
        lock["files"][0]["path"] = "../outside.bin"
        self.rewrite_lock(lock, lock_path)
        self.assert_contract_error(lambda: catalog.validate_local_import(root, lock_path))

    def test_absolute_lock_path_is_rejected(self):
        root, lock, lock_path = self.make_dataset()
        lock["files"][0]["path"] = "/etc/passwd"
        self.rewrite_lock(lock, lock_path)
        self.assert_contract_error(lambda: catalog.validate_local_import(root, lock_path))

    def test_symlink_escape_is_rejected(self):
        root, lock, lock_path = self.make_dataset()
        outside = self.tmp / "outside.bin"
        outside.write_bytes(b"outside bytes")
        link = root / "raw" / "link.bin"
        os.symlink(outside, link)
        payload = {
            "file_id": "file9",
            "path": "raw/link.bin",
            "bytes": outside.stat().st_size,
            "sha256": _sha(outside.read_bytes()),
            "role": "data",
            "parent_sha256": None,
        }
        lock["files"].append(payload)
        self.rewrite_lock(lock, lock_path)
        self.assert_contract_error(lambda: catalog.validate_local_import(root, lock_path))

    def test_lock_schema_is_strict(self):
        root, lock, lock_path = self.make_dataset()
        lock["extra"] = 1
        self.rewrite_lock(lock, lock_path)
        self.assert_contract_error(lambda: catalog.validate_local_import(root, lock_path))
        root, lock, lock_path = self.make_dataset()
        lock["schema"] = "cytoweave.stage_j.local_import_lock/v2"
        self.rewrite_lock(lock, lock_path)
        self.assert_contract_error(lambda: catalog.validate_local_import(root, lock_path))

    def test_lock_local_only_redistribution_is_enforced(self):
        root, lock, lock_path = self.make_dataset()
        lock["source"]["redistribution"] = "allowed"
        self.rewrite_lock(lock, lock_path)
        self.assert_contract_error(lambda: catalog.validate_local_import(root, lock_path))

    def test_lock_requires_maintainer_approval(self):
        root, lock, lock_path = self.make_dataset()
        lock["source"]["approval"] = "unknown"
        self.rewrite_lock(lock, lock_path)
        self.assert_contract_error(lambda: catalog.validate_local_import(root, lock_path))

    def test_duplicate_lock_file_ids_are_rejected(self):
        root, lock, lock_path = self.make_dataset()
        lock["files"][1]["file_id"] = lock["files"][0]["file_id"]
        self.rewrite_lock(lock, lock_path)
        self.assert_contract_error(lambda: catalog.validate_local_import(root, lock_path))

    def test_invalid_parent_digest_is_rejected(self):
        root, lock, lock_path = self.make_dataset()
        lock["files"][0]["parent_sha256"] = "not-a-digest"
        self.rewrite_lock(lock, lock_path)
        self.assert_contract_error(lambda: catalog.validate_local_import(root, lock_path))

    def test_lock_outside_the_data_root_is_supported(self):
        root, _, lock_path = self.make_dataset(lock_inside_root=False)
        report = catalog.validate_local_import(root, lock_path)
        self.assertEqual(report.files_verified, 2)

    def test_import_local_cli_exit_codes(self):
        root, _, lock_path = self.make_dataset()
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            code = CLI.main(["import-local", "--root", str(root), "--lock", str(lock_path)])
        self.assertEqual(code, CLI.EXIT_OK)
        payload = json.loads(stream.getvalue())
        self.assertIs(payload["ok"], True)
        self.assertIs(payload["network_used"], False)
        self.assertEqual(payload["report"]["files_verified"], 2)

        (root / "raw" / "sample-1.bin").write_bytes(b"tampered")
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            code = CLI.main(["import-local", "--root", str(root), "--lock", str(lock_path)])
        self.assertEqual(code, CLI.EXIT_SCHEMA)
        self.assertEqual(json.loads(stream.getvalue())["error"], "schema_or_tamper")

    def test_import_local_cli_requires_root_and_lock(self):
        with self.assertRaises(SystemExit) as raised, contextlib.redirect_stderr(io.StringIO()):
            CLI.main(["import-local", "--root", str(self.tmp)])
        self.assertEqual(raised.exception.code, 2)


class NoNetworkAndNoFabricationTests(CatalogFixtureCase):
    def test_catalog_module_has_no_module_level_network_imports(self):
        imports = _module_level_imports(MODULE_PATH)
        self.assertEqual(imports & NETWORK_MODULES, set())

    def test_cli_has_no_module_level_network_imports(self):
        imports = _module_level_imports(CLI_PATH)
        self.assertEqual(imports & NETWORK_MODULES, set())

    def test_cli_imports_urllib_only_lazily_inside_probe_helpers(self):
        nested = _nested_imports(CLI_PATH)
        self.assertIn("urllib", nested)

    def test_catalog_module_only_borrows_the_g4_check_order(self):
        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
        imported: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module == "stage_i_admission":
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and (node.module or "").endswith("stage_i_admission"):
                imported.update(alias.name for alias in node.names)
        self.assertEqual(imported, {"CHECK_IDS"})
        self.assertEqual(catalog.G4_BLOCKER_IDS, admission.CHECK_IDS)

    def test_catalog_module_exposes_no_g4_report_api(self):
        for name in ("G4AdmissionReport", "G4Check", "evaluate_admission", "assess_admission"):
            self.assertFalse(hasattr(catalog, name), name)
            self.assertNotIn(name, catalog.__all__)
        self.assertEqual(len(catalog.G4_BLOCKER_IDS), 8)
        self.assertFalse(hasattr(catalog, "DECISION_GO") and hasattr(catalog, "GO"))

    def test_desk_statuses_are_not_g4_test_statuses(self):
        self.assertNotIn("PASS", catalog.DESK_STATUSES)
        self.assertNotIn("FAIL", catalog.DESK_STATUSES)
        self.assertNotIn("NOT_TESTABLE", catalog.DESK_STATUSES)
        self.assertEqual(
            catalog.DESK_STATUSES,
            {"UNVERIFIED", "MISSING", "INADEQUATE"},
        )

    def test_committed_fixture_contains_no_data_payload_bytes(self):
        for path in FIXTURES.iterdir():
            self.assertIn(path.suffix.lower(), catalog.FIXTURE_SUFFIXES)
            raw = path.read_bytes()
            self.assertNotIn(b"\x00", raw)
            try:
                raw.decode("utf-8")
            except UnicodeDecodeError as error:  # pragma: no cover - defensive
                self.fail(f"{path.name} is not UTF-8 metadata: {error}")
        self.assertLessEqual(
            sum(path.stat().st_size for path in FIXTURES.iterdir()),
            catalog.MAX_FIXTURE_BYTES,
        )

    def test_cli_exit_codes_are_distinct(self):
        self.assertEqual(
            {CLI.EXIT_OK, CLI.EXIT_SCHEMA, CLI.EXIT_UNEXPECTED_GO, CLI.EXIT_PROBE_FAILED},
            {0, 2, 3, 4},
        )

    def test_successful_offline_report_uses_no_network_primitive(self):
        def boom(*args, **kwargs):  # pragma: no cover - must never run
            raise AssertionError("network primitive used in the offline path")

        with mock.patch("socket.socket.connect", boom), mock.patch(
            "urllib.request.urlopen", boom
        ):
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                code = CLI.main(["report", "--offline", str(FIXTURES)])
        self.assertEqual(code, CLI.EXIT_OK)
        self.assertEqual(json.loads(stream.getvalue())["decision"], "NO_GO")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
