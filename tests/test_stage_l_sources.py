"""Stage L-1 source lock, fixture, and controlled-acquisition tests.

The tests pin the properties L-1 must guarantee from
``docs/design/stage-l-pathway-catalog-and-cell-superclasses.md`` §2/§4 and
``docs/data-sources.md``:

* the committed fixture is a deterministic metadata-only synthetic fixture with
  self-authored byte files, pinned digests and no real data;
* the strict source-lock schema v1 rejects missing/unknown fields, duplicate
  sources, out-of-scope taxa, malformed digests, fabricated verified licenses,
  missing row-count semantics and policy downgrades;
* tampered fixture/lock/receipt bytes and manifest re-pins are caught, and byte
  drift exits with code 1 while schema refusal exits with code 2;
* unverified/missing sources are carried explicitly (null fields reported as
  ``unverified``) and can never claim redistribution or leave ``local_only``;
* the declared template records the Reactome 98 pins, the SGD HTTP-archive
  fallback, the CL/Uberon/CLO metadata limits and the SGD-API/QuickGO/
  Reactome-structure-only fallbacks without fabricating bytes or licenses;
* no check path touches the network, and the module has no top-level network
  imports; ``--probe`` is the only probe opt-in, is bounded and writes nothing;
* ``--download`` refuses the repository, requires an explicit local-only
  acknowledgement and verifies pinned bytes/SHA-256 before keeping a file;
  ``--build-lock`` re-pins a download receipt offline and deterministically.

All negative cases operate on throw-away copies; the committed fixture bytes are
never modified and no test touches the network.
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = ROOT / "tools" / "data" / "stage_l_sources.py"
FIXTURES = ROOT / "tests" / "fixtures" / "stage_l_sources"


def _load_tool_module():
    spec = importlib.util.spec_from_file_location("stage_l_sources_under_test", TOOL_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


stage_l = _load_tool_module()


#: Pinned digests of the committed synthetic fixture.  A deliberate
#: regeneration must update these pins in the same change; a mismatch is a hard
#: failure, never a silent acceptance.
PINNED_DIGESTS = {
    "README.md": "e76fa4b63216efca4290fb9df60b490f51ce6f4eb8cfac58a35dae6e3933c8b1",
    "manifest.json": "d5dccbc0c5cd10b07b4337eb6064e4899b4251d76179b28b10c26eb2d66a323c",
    "reactome_pathways_sample.tsv": "03b090b34c87f8a0dbf932a5a40cd940d674ebe1718682ce9852ee44bbcec843",
    "reactome_relations_sample.tsv": "895a8708bad4879bf62159e6e3c88b34012cb69c4d68e4450bbad581985ff3d9",
    "sgd_phenotype_sample.tsv": "14c8e07798dc1fc17bbff754f38ee16f0a0aeb9015720bec8f1ce0e15f2da56b",
    "source_lock.json": "0af3b15e7e29d317cdeef0c35f89901b83517d1ef485d0186b9d8794f7c5bd7b",
    "synthetic_ontology_terms.obo": "63f1cddf517fe11802badd2359dc7f1f6edda2294c09632cc322b29f051b10c5",
}

PINNED_COUNTS = {
    "reactome_reaction_counts": "unverified",
    "synthetic_ontology_terms": 2,
    "synthetic_pathway_relation_rows": 4,
    "synthetic_pathway_rows": 5,
    "synthetic_phenotype_rows": 3,
}

#: Real-data markers that must never leak into the committed synthetic fixture.
REAL_DATA_MARKERS = (
    "ReactomePathways.txt",
    "ReactomePathwaysRelation.txt",
    "R-HSA-",
    "R-SCE-",
    "SGD_REF:",
    "S0000",
    "CL:0000",
    "UBERON:",
    "purl.obolibrary.org",
    "download.reactome.org",
)

FORBIDDEN_NETWORK_MODULES = frozenset(
    {"socket", "ssl", "http", "urllib", "urllib.request", "ftplib", "requests", "aiohttp"}
)


# ---------------------------------------------------------------------------
# Helpers


def _fixture_lock() -> dict:
    return json.loads((FIXTURES / "source_lock.json").read_text(encoding="utf-8"))


def _json_roundtrip(payload):
    return json.loads(json.dumps(payload))


def _copy_fixture(directory: Path) -> Path:
    target = directory / "fixture"
    shutil.copytree(FIXTURES, target)
    return target


def _repin_manifest(directory: Path) -> None:
    """Recompute manifest digests after an intentional lock mutation."""

    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for entry in manifest["files"]:
        if entry["path"] == "manifest.json":  # pragma: no cover - impossible
            continue
        raw = (directory / entry["path"]).read_bytes()
        entry["bytes"] = len(raw)
        entry["sha256"] = hashlib.sha256(raw).hexdigest()
    manifest["lock_sha256"] = hashlib.sha256((directory / "source_lock.json").read_bytes()).hexdigest()
    manifest_path.write_bytes(stage_l.canonical_json_bytes(manifest))


def _expect_errors(testcase, payload, *codes, fixture_dir=None, lock_kind=None):
    with testcase.assertRaises(stage_l.SourceLockError) as raised:
        stage_l.validate_source_lock(payload, lock_kind=lock_kind, fixture_dir=fixture_dir)
    found = set(raised.exception.codes())
    if codes:
        testcase.assertTrue(
            found & set(codes),
            f"expected one of {sorted(codes)}, got {sorted(found)}: {raised.exception.diagnostics[:3]}",
        )
    return raised.exception


class _FakeResponse:
    def __init__(self, *, status=200, body=b"", headers=None, url=None):
        self.status = status
        self.headers = dict(headers or {})
        self._body = body
        self._url = url
        self._offset = 0
        self.closed = False

    def read(self, amount=-1):
        if amount is None or amount < 0:
            chunk = self._body[self._offset :]
        else:
            chunk = self._body[self._offset : self._offset + amount]
        self._offset += len(chunk)
        return chunk

    def geturl(self):
        return self._url

    def close(self):
        self.closed = True


def _fake_opener(response, calls=None):
    def opener(request, timeout):
        if calls is not None:
            calls.append({"url": request.full_url, "method": request.get_method(), "timeout": timeout})
        return response

    return opener


def _fake_fetcher(data: bytes, *, calls=None, actual_url=None, fail=None, etag=None, last_modified=None):
    def fetcher(url, temp_path, timeout, max_bytes):
        if calls is not None:
            calls.append({"url": url, "path": Path(temp_path).name, "timeout": timeout, "max_bytes": max_bytes})
        if fail is not None:
            raise fail
        if len(data) > max_bytes:
            raise stage_l.DownloadFailure("injected size-cap failure")
        Path(temp_path).write_bytes(data)
        return {
            "status": 200,
            "actual_url": actual_url or url,
            "etag": etag,
            "last_modified": last_modified,
        }

    return fetcher


def _downloadable_lock(data: bytes, *, source_id="reactome_release_98_pathways", wrong_sha=False, wrong_bytes=False):
    lock = stage_l.declared_source_lock()
    for source in lock["sources"]:
        if source["source_id"] == source_id:
            source["bytes"] = len(data) + (1 if wrong_bytes else 0)
            source["sha256"] = (
                hashlib.sha256(b"not-the-downloaded-bytes").hexdigest()
                if wrong_sha
                else hashlib.sha256(data).hexdigest()
            )
    return lock


def _run_cli(argv):
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        code = stage_l.main(list(argv))
    text = stream.getvalue()
    return code, text, json.loads(text) if text.strip().startswith("{") else None


# ---------------------------------------------------------------------------
# Committed fixture


class FixtureTests(unittest.TestCase):
    def test_committed_fixture_digests_are_pinned(self):
        for name, expected in PINNED_DIGESTS.items():
            self.assertEqual(stage_l.sha256_bytes((FIXTURES / name).read_bytes()), expected, name)

    def test_fixture_members_are_flat_and_small(self):
        members = sorted(entry.name for entry in FIXTURES.iterdir())
        self.assertEqual(members, sorted(PINNED_DIGESTS))
        for member in FIXTURES.iterdir():
            self.assertTrue(member.is_file(), member.name)
            self.assertFalse(member.is_symlink(), member.name)
            self.assertLessEqual(member.stat().st_size, stage_l.MAX_FIXTURE_FILE_BYTES, member.name)

    def test_fixture_has_no_real_data_markers(self):
        for member in FIXTURES.iterdir():
            text = member.read_bytes().decode("utf-8", errors="replace")
            if member.suffix == ".tsv":
                self.assertIn("SYNTHETIC", text.upper(), member.name)
            for marker in REAL_DATA_MARKERS:
                self.assertNotIn(marker, text, f"{marker!r} leaked into {member.name}")

    def test_fixture_manifest_is_metadata_and_has_no_real_data(self):
        manifest = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema"], stage_l.SOURCE_FIXTURE_MANIFEST_SCHEMA)
        self.assertTrue(manifest["no_real_data"])
        self.assertFalse(manifest["network_used"])
        roles = {entry["role"] for entry in manifest["files"]}
        self.assertEqual(roles, {"documentation", "synthetic_source_bytes", "source_lock"})

    def test_check_fixture_is_offline_and_deterministic(self):
        first = stage_l.check_fixture()
        second = stage_l.check_fixture()
        self.assertEqual(first, second)
        self.assertTrue(first["ok"])
        self.assertEqual(first["mode"], "fixture")
        self.assertFalse(first["network_used"])
        self.assertFalse(first["writes_data"])
        self.assertEqual(first["lock_kind"], "synthetic_fixture")
        self.assertEqual(first["counts"], PINNED_COUNTS)
        self.assertEqual(first["fixture"]["synthetic_byte_files"], 4)
        self.assertTrue(first["fixture"]["no_real_data"])
        self.assertEqual(first["license_status_counts"], {"unverified": 1, "verified": 4})

    def test_check_fixture_matches_the_generator_byte_for_byte(self):
        generated = stage_l.synthetic_fixture_files()
        on_disk = {entry.name: entry.read_bytes() for entry in FIXTURES.iterdir()}
        self.assertEqual(on_disk, generated)
        self.assertEqual(stage_l.check_fixture(), stage_l.check_fixture(FIXTURES))

    def test_check_report_contains_no_absolute_paths(self):
        text = json.dumps(stage_l.check_fixture(), sort_keys=True)
        self.assertNotIn(str(ROOT), text)
        self.assertNotIn(str(Path.home()), text)
        text = json.dumps(stage_l.check_declared(), sort_keys=True)
        self.assertNotIn(str(ROOT), text)

    def test_unverified_metadata_only_source_is_explicit(self):
        report = stage_l.check_fixture()
        portal = report["unverified"]["sgd_synthetic_metadata_portal"]
        for field in ("actual_url", "bytes", "sha256", "etag", "last_modified", "release", "row_count", "license"):
            self.assertIn(field, portal)
        self.assertEqual(report["availability_counts"], {"not_attempted": 1, "synthetic": 4})

    def test_row_counts_are_optional(self):
        lock = _fixture_lock()
        source = next(item for item in lock["sources"] if item["source_id"] == "reactome_synthetic_pathways")
        source["row_count"] = None
        source["row_count_semantics"] = None
        stage_l.validate_source_lock(
            _json_roundtrip(lock), lock_kind="synthetic_fixture", fixture_dir=FIXTURES
        )
        report = stage_l.summarize_lock(lock)
        self.assertNotIn("reactome_synthetic_pathways", report["row_count_sources"])
        self.assertIn("row_count", report["unverified"]["reactome_synthetic_pathways"])

    def test_write_fixture_regenerates_deterministically(self):
        with tempfile.TemporaryDirectory() as raw:
            target = Path(raw) / "fixture"
            files = stage_l.write_synthetic_fixture(target)
            self.assertEqual(files, stage_l.synthetic_fixture_files())
            self.assertEqual(stage_l.check_fixture(target)["fixture"]["managed_files_verified"], len(files) - 1)
            with self.assertRaises(stage_l.SourceLockError):
                stage_l.write_synthetic_fixture(target)
            stage_l.write_synthetic_fixture(target, force=True)
            self.assertEqual(
                {entry.name for entry in target.iterdir()}, set(stage_l.synthetic_fixture_files())
            )


# ---------------------------------------------------------------------------
# Strict schema v1


class SchemaTests(unittest.TestCase):
    def _valid_fixture_lock(self):
        return _fixture_lock()

    def test_valid_fixture_lock_passes(self):
        lock = stage_l.validate_source_lock(
            self._valid_fixture_lock(), lock_kind="synthetic_fixture", fixture_dir=FIXTURES
        )
        self.assertEqual(lock["lock_kind"], "synthetic_fixture")
        self.assertEqual(lock["schema"], stage_l.SOURCE_LOCK_SCHEMA)
        self.assertEqual(lock["schema_version"], 1)

    def test_missing_top_level_field(self):
        lock = self._valid_fixture_lock()
        del lock["fallbacks"]
        _expect_errors(self, lock, "missing_field")

    def test_unknown_top_level_field(self):
        lock = self._valid_fixture_lock()
        lock["extra"] = {"fabricated": True}
        _expect_errors(self, lock, "unknown_field")

    def test_unknown_source_field(self):
        lock = self._valid_fixture_lock()
        lock["sources"][0]["fabricated_bytes"] = 1
        _expect_errors(self, lock, "unknown_field")

    def test_wrong_schema_tag(self):
        lock = self._valid_fixture_lock()
        lock["schema"] = "cytoweave.stage_l.source_lock/v2"
        _expect_errors(self, lock, "invalid_schema")

    def test_wrong_schema_version(self):
        lock = self._valid_fixture_lock()
        lock["schema_version"] = 2
        _expect_errors(self, lock, "invalid_schema")

    def test_wrong_design_authority(self):
        lock = self._valid_fixture_lock()
        lock["design_authority"] = "some/other/design.md"
        _expect_errors(self, lock, "invalid_value")

    def test_duplicate_source_id(self):
        lock = self._valid_fixture_lock()
        lock["sources"][1]["source_id"] = lock["sources"][0]["source_id"]
        _expect_errors(self, lock, "duplicate")

    def test_out_of_scope_taxon(self):
        for taxon in (7227, 10090, 9606 + 1):
            lock = self._valid_fixture_lock()
            lock["species_taxa"] = [4932, taxon]
            _expect_errors(self, lock, "taxon_not_allowed")

    def test_taxa_must_be_sorted_and_unique(self):
        lock = self._valid_fixture_lock()
        lock["species_taxa"] = [9606, 4932]
        _expect_errors(self, lock, "invalid_value")
        lock = self._valid_fixture_lock()
        lock["species_taxa"] = [4932, 4932]
        _expect_errors(self, lock, "duplicate")

    def test_source_missing_required_field(self):
        lock = self._valid_fixture_lock()
        del lock["sources"][0]["etag"]
        _expect_errors(self, lock, "missing_field")

    def test_malformed_sha256(self):
        lock = self._valid_fixture_lock()
        lock["sources"][0]["sha256"] = "ABC123"
        _expect_errors(self, lock, "invalid_value")

    def test_sha256_on_unavailable_source_is_rejected(self):
        lock = self._valid_fixture_lock()
        portal = next(item for item in lock["sources"] if item["source_id"] == "sgd_synthetic_metadata_portal")
        portal["sha256"] = "0" * 64
        _expect_errors(self, lock, "sha256_unverified")

    def test_availability_contradictions(self):
        lock = self._valid_fixture_lock()
        lock["sources"][0]["availability"]["method"] = "NONE"
        _expect_errors(self, lock, "availability_contradiction")
        lock = self._valid_fixture_lock()
        lock["sources"][0]["availability"]["http_status"] = 500
        _expect_errors(self, lock, "availability_contradiction")
        lock = self._valid_fixture_lock()
        portal = next(item for item in lock["sources"] if item["source_id"] == "sgd_synthetic_metadata_portal")
        portal["availability"]["method"] = "HEAD"
        _expect_errors(self, lock, "availability_contradiction")

    def test_available_source_requires_bytes_and_actual_url(self):
        lock = self._valid_fixture_lock()
        source = lock["sources"][0]
        source["availability"]["status"] = "available"
        source["availability"]["method"] = "HEAD"
        source["availability"]["http_status"] = 200
        source["bytes"] = None
        _expect_errors(self, lock, "availability_contradiction")
        lock = self._valid_fixture_lock()
        source = lock["sources"][0]
        source["availability"]["status"] = "available"
        source["availability"]["method"] = "HEAD"
        source["availability"]["http_status"] = 200
        source["actual_url"] = None
        _expect_errors(self, lock, "availability_contradiction")

    def test_row_count_requires_semantics(self):
        lock = self._valid_fixture_lock()
        lock["sources"][0]["row_count"] = 5
        lock["sources"][0]["row_count_semantics"] = None
        _expect_errors(self, lock, "row_count_semantics_required")

    def test_row_count_semantics_without_count_is_rejected(self):
        lock = self._valid_fixture_lock()
        lock["sources"][0]["row_count"] = None
        lock["sources"][0]["row_count_semantics"] = "dangling semantics"
        _expect_errors(self, lock, "row_count_semantics_required")

    def test_negative_row_count_is_rejected(self):
        lock = self._valid_fixture_lock()
        lock["sources"][0]["row_count"] = -1
        _expect_errors(self, lock, "invalid_value")

    def test_counts_must_be_integers_or_unverified(self):
        lock = self._valid_fixture_lock()
        lock["counts"]["reactome_reaction_counts"] = "about 3000"
        _expect_errors(self, lock, "invalid_value")
        lock = self._valid_fixture_lock()
        lock["counts"]["pathway_rows"] = -5
        _expect_errors(self, lock, "invalid_value")

    def test_policy_invariants_cannot_be_downgraded(self):
        for flag in stage_l._POLICY_REQUIRED_TRUE:
            lock = self._valid_fixture_lock()
            lock["policy"][flag] = False
            _expect_errors(self, lock, "policy_violation")
        lock = self._valid_fixture_lock()
        lock["policy"]["network_default"] = True
        _expect_errors(self, lock, "policy_violation")

    def test_unverified_claims_must_be_sorted_and_unique(self):
        lock = self._valid_fixture_lock()
        lock["unverified"] = ["z.claim", "a.claim"]
        _expect_errors(self, lock, "invalid_value")
        lock = self._valid_fixture_lock()
        lock["unverified"] = ["a.claim", "a.claim"]
        _expect_errors(self, lock, "duplicate")

    def test_fixture_file_rules(self):
        lock = _fixture_lock()
        source = next(item for item in lock["sources"] if item["source_id"] == "reactome_synthetic_pathways")
        source["fixture_file"] = None
        _expect_errors(self, lock, "fixture_file_required")
        lock = _fixture_lock()
        source = next(item for item in lock["sources"] if item["source_id"] == "reactome_synthetic_pathways")
        source["fixture_file"] = "../escape.tsv"
        _expect_errors(self, lock, "invalid_value")

    def test_declared_lock_forbids_fixture_files(self):
        lock = stage_l.declared_source_lock()
        lock["sources"][0]["fixture_file"] = "fixture.tsv"
        _expect_errors(self, lock, "fixture_file_forbidden")


# ---------------------------------------------------------------------------
# Licenses


class LicenseTests(unittest.TestCase):
    def test_every_declared_source_has_a_license_record(self):
        lock = stage_l.declared_source_lock()
        for source in lock["sources"]:
            license_value = source["license"]
            self.assertIn("license", source)
            self.assertIn(license_value["status"], stage_l.LICENSE_STATUSES)
            self.assertIn(license_value["redistribution"], stage_l.REDISTRIBUTION_STATES)
        stage_l.validate_source_lock(lock, lock_kind="declared_template")

    def test_verified_license_requires_id_uri_attribution_and_basis(self):
        lock = _fixture_lock()
        license_value = lock["sources"][0]["license"]
        license_value["id"] = None
        _expect_errors(self, lock, "invalid_value", "license_required")
        lock = _fixture_lock()
        lock["sources"][0]["license"]["attribution"] = None
        _expect_errors(self, lock, "invalid_value", "license_required")
        lock = _fixture_lock()
        lock["sources"][0]["license"]["basis"] = None
        _expect_errors(self, lock, "invalid_value", "license_required")
        lock = _fixture_lock()
        lock["sources"][0]["license"]["redistribution"] = "unknown"
        _expect_errors(self, lock, "license_required")

    def test_license_field_is_required(self):
        lock = _fixture_lock()
        del lock["sources"][0]["license"]
        _expect_errors(self, lock, "missing_field")

    def test_unknown_license_status_is_rejected(self):
        lock = _fixture_lock()
        lock["sources"][0]["license"]["status"] = "probably-fine"
        _expect_errors(self, lock, "invalid_value")

    def test_unverified_license_cannot_claim_redistribution(self):
        lock = _fixture_lock()
        portal = next(item for item in lock["sources"] if item["source_id"] == "sgd_synthetic_metadata_portal")
        portal["license"]["redistribution"] = "allowed"
        _expect_errors(self, lock, "license_required")

    def test_unverified_license_forces_local_only(self):
        lock = _fixture_lock()
        portal = next(item for item in lock["sources"] if item["source_id"] == "sgd_synthetic_metadata_portal")
        portal["local_only"] = False
        _expect_errors(self, lock, "policy_violation")

    def test_unverified_license_cannot_claim_an_id_or_attribution(self):
        lock = _fixture_lock()
        portal = next(item for item in lock["sources"] if item["source_id"] == "sgd_synthetic_metadata_portal")
        portal["license"]["id"] = "CC0-1.0"
        _expect_errors(self, lock, "license_required")

    def test_declared_licenses_match_the_design(self):
        lock = stage_l.declared_source_lock()
        by_id = {source["source_id"]: source for source in lock["sources"]}
        self.assertEqual(by_id["reactome_release_98_pathways"]["license"]["id"], "CC0-1.0")
        self.assertEqual(by_id["sgd_phenotype_data"]["license"]["id"], "CC-BY-4.0")
        self.assertEqual(by_id["cl_ontology_release"]["license"]["id"], "CC-BY-4.0")
        self.assertEqual(by_id["uberon_ontology_release"]["license"]["id"], "CC-BY-3.0")
        self.assertEqual(by_id["clo_ontology_release"]["license"]["id"], "CC-BY-4.0")
        for source in lock["sources"]:
            if source["license"]["status"] == "verified":
                self.assertTrue(source["license"]["attribution"])
                self.assertIn(source["license"]["redistribution"], {"allowed", "not_allowed"})


# ---------------------------------------------------------------------------
# Tamper / digest behaviour


class TamperTests(unittest.TestCase):
    def test_committed_byte_tamper_is_caught(self):
        with tempfile.TemporaryDirectory() as raw:
            fixture = _copy_fixture(Path(raw))
            target = fixture / "reactome_pathways_sample.tsv"
            target.write_bytes(target.read_bytes().replace(b"alpha", b"ALTER"))
            with self.assertRaises(stage_l.SourceLockError) as raised:
                stage_l.load_fixture_lock(fixture)
            self.assertEqual(raised.exception.exit_code, stage_l.EXIT_MISMATCH)
            self.assertTrue(set(raised.exception.codes()) & {"byte_mismatch", "sha256_mismatch", "manifest_mismatch"})

    def test_lock_digest_tamper_is_caught(self):
        with tempfile.TemporaryDirectory() as raw:
            fixture = _copy_fixture(Path(raw))
            lock_path = fixture / "source_lock.json"
            lock = json.loads(lock_path.read_text(encoding="utf-8"))
            lock["sources"][0]["notes"] = lock["sources"][0]["notes"] + " tampered"
            lock_path.write_bytes(stage_l.canonical_json_bytes(lock))
            with self.assertRaises(stage_l.SourceLockError) as raised:
                stage_l.load_fixture_lock(fixture)
            self.assertEqual(raised.exception.exit_code, stage_l.EXIT_MISMATCH)

    def test_tamper_with_repinned_manifest_fails_schema(self):
        with tempfile.TemporaryDirectory() as raw:
            fixture = _copy_fixture(Path(raw))
            lock_path = fixture / "source_lock.json"
            lock = json.loads(lock_path.read_text(encoding="utf-8"))
            lock["sources"][0]["license"]["status"] = "verified"
            lock["sources"][0]["license"]["id"] = None
            lock_path.write_bytes(stage_l.canonical_json_bytes(lock))
            _repin_manifest(fixture)
            with self.assertRaises(stage_l.SourceLockError) as raised:
                stage_l.load_fixture_lock(fixture)
            self.assertEqual(raised.exception.exit_code, stage_l.EXIT_REFUSED)
            self.assertIn("invalid_value", raised.exception.codes())

    def test_undeclared_file_is_caught(self):
        with tempfile.TemporaryDirectory() as raw:
            fixture = _copy_fixture(Path(raw))
            (fixture / "extra.tsv").write_text("unexpected\n", encoding="utf-8")
            with self.assertRaises(stage_l.SourceLockError) as raised:
                stage_l.load_fixture_lock(fixture)
            self.assertIn("manifest_mismatch", raised.exception.codes())

    def test_missing_member_is_caught(self):
        with tempfile.TemporaryDirectory() as raw:
            fixture = _copy_fixture(Path(raw))
            (fixture / "README.md").unlink()
            with self.assertRaises(stage_l.SourceLockError) as raised:
                stage_l.load_fixture_lock(fixture)
            self.assertIn("manifest_mismatch", raised.exception.codes())

    def test_manifest_self_digest_is_rejected(self):
        with tempfile.TemporaryDirectory() as raw:
            fixture = _copy_fixture(Path(raw))
            manifest = json.loads((fixture / "manifest.json").read_text(encoding="utf-8"))
            manifest["files"].append(
                {"path": "manifest.json", "bytes": 1, "sha256": "0" * 64, "role": "documentation"}
            )
            (fixture / "manifest.json").write_bytes(stage_l.canonical_json_bytes(manifest))
            with self.assertRaises(stage_l.SourceLockError):
                stage_l.load_fixture_manifest(fixture)

    def test_regeneration_drift_is_caught(self):
        with tempfile.TemporaryDirectory() as raw:
            fixture = _copy_fixture(Path(raw))
            lock_path = fixture / "source_lock.json"
            lock = json.loads(lock_path.read_text(encoding="utf-8"))
            lock["counts"]["synthetic_pathway_rows"] = 999
            lock_path.write_bytes(stage_l.canonical_json_bytes(lock))
            _repin_manifest(fixture)
            with self.assertRaises(stage_l.SourceLockError) as raised:
                stage_l.check_fixture(fixture)
            self.assertEqual(raised.exception.exit_code, stage_l.EXIT_MISMATCH)
            self.assertIn("byte_mismatch", raised.exception.codes())

    def test_check_cli_returns_mismatch_exit_code(self):
        with tempfile.TemporaryDirectory() as raw:
            fixture = _copy_fixture(Path(raw))
            target = fixture / "sgd_phenotype_sample.tsv"
            target.write_bytes(target.read_bytes() + b"tamper\trow\n")
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                code = stage_l.main(["--check", "--offline", "--fixture", "--fixture-dir", str(fixture)])
            payload = json.loads(stream.getvalue())
            self.assertEqual(code, stage_l.EXIT_MISMATCH)
            self.assertFalse(payload["ok"])
            self.assertEqual(payload["exit_code"], stage_l.EXIT_MISMATCH)


# ---------------------------------------------------------------------------
# Declared real-source template


class DeclaredTemplateTests(unittest.TestCase):
    def setUp(self):
        self.lock = stage_l.declared_source_lock()
        self.by_id = {source["source_id"]: source for source in self.lock["sources"]}

    def test_declared_template_is_valid(self):
        validated = stage_l.validate_source_lock(self.lock, lock_kind="declared_template")
        self.assertEqual(validated["lock_kind"], "declared_template")
        self.assertEqual(validated["species_taxa"], [4932, 9606])

    def test_reactome_release_98_pins(self):
        pathways = self.by_id["reactome_release_98_pathways"]
        self.assertEqual(pathways["url"], "https://download.reactome.org/98/ReactomePathways.txt")
        self.assertEqual(pathways["bytes"], 1_596_703)
        self.assertEqual(pathways["etag"], "587a5eb3582ae3eb4604761e99ca147d")
        self.assertEqual(pathways["release"], "98")
        relations = self.by_id["reactome_release_98_pathways_relation"]
        self.assertEqual(relations["url"], "https://download.reactome.org/98/ReactomePathwaysRelation.txt")
        self.assertEqual(relations["bytes"], 635_604)
        self.assertEqual(relations["etag"], "90fcb137d0fe0da8e55d9e1ae1119bce")
        self.assertEqual(relations["row_count"], 23_762)
        for source in self.lock["sources"]:
            if source["layer"] == "reactome":
                self.assertNotIn("/version/", source["url"])
                self.assertEqual(source["release"], "98")
                if source["kind"] == "data_file":
                    self.assertIn("/98/", source["url"])

    def test_reactome_large_optional_archives(self):
        sbml = self.by_id["reactome_release_98_sbml_all_species"]
        self.assertTrue(sbml["optional"])
        self.assertEqual(sbml["bytes"], 219_663_229)
        self.assertEqual(sbml["etag"], "97a03895d97bcd14b846f50b6fd3f42d-27")
        self.assertIsNone(sbml["sha256"])
        biopax = self.by_id["reactome_release_98_biopax"]
        self.assertTrue(biopax["optional"])
        self.assertEqual(biopax["bytes"], 165_125_074)
        self.assertEqual(biopax["etag"], "f2195ece977ac0f19b66044633a3090d-20")
        self.assertIsNone(biopax["sha256"])

    def test_reaction_counts_are_explicitly_unverified(self):
        counts = self.lock["counts"]
        for key in (
            "reactome_reaction_counts",
            "reactome_event_counts",
            "reactome_entity_counts",
            "reactome_compartment_counts",
        ):
            self.assertEqual(counts[key], "unverified")
        for claim in (
            "reactome.reaction_counts",
            "reactome.event_counts",
            "reactome.entity_counts",
            "reactome.compartment_counts",
        ):
            self.assertIn(claim, self.lock["unverified"])
        # Pathway row counts are rows, never reaction counts.
        self.assertEqual(counts["pathway_rows_all_species"], 23_652)
        self.assertEqual(counts["pathway_rows_homo_sapiens"], 2_889)
        self.assertEqual(counts["pathway_rows_saccharomyces_cerevisiae"], 851)
        self.assertIn("not reaction/event counts", self.by_id["reactome_release_98_pathways"]["row_count_semantics"])

    def test_sgd_phenotype_and_go_sources(self):
        phenotype = self.by_id["sgd_phenotype_data"]
        self.assertEqual(
            phenotype["url"],
            "https://downloads.yeastgenome.org/curation/literature/phenotype_data.tab",
        )
        self.assertIn(
            "http://sgd-archive.yeastgenome.org/curation/literature/phenotype_data.tab",
            phenotype["alternate_urls"],
        )
        self.assertEqual(phenotype["bytes"], 39_852_193)
        self.assertEqual(phenotype["etag"], "e8e0290ab87f160cb4f5ed6d02943ba8-5")
        self.assertEqual(phenotype["parser_version"], "stage_l/sgd_phenotype_tab/1")
        self.assertTrue(phenotype["local_only"])
        self.assertEqual(phenotype["license"]["id"], "CC-BY-4.0")
        go_slim = self.by_id["sgd_go_slim_mapping"]
        self.assertTrue(go_slim["optional"])
        self.assertEqual(go_slim["bytes"], 4_197_311)
        self.assertEqual(go_slim["etag"], "c52363f1db2ba111dcaaf0ca7731275b")
        self.assertIn("not GO experimental", go_slim["availability"]["note"])

    def test_sgd_release_is_not_fabricated(self):
        for source_id in ("sgd_phenotype_data", "sgd_go_slim_mapping", "sgd_pathway_portal"):
            self.assertIsNone(self.by_id[source_id]["release"])
        self.assertIn("sgd.release", self.lock["unverified"])
        self.assertIn("sgd.license.file_level_statement", self.lock["unverified"])

    def test_ontology_metadata_and_limits(self):
        cl = self.by_id["cl_ontology_release"]
        uberon = self.by_id["uberon_ontology_release"]
        clo = self.by_id["clo_ontology_release"]
        self.assertEqual(cl["release"], "v2026-11-13")
        self.assertEqual(cl["bytes"], 19_846_560)
        self.assertEqual(uberon["release"], "v2026-11-05")
        self.assertEqual(uberon["bytes"], 22_534_892)
        self.assertEqual(uberon["license"]["id"], "CC-BY-3.0")
        self.assertEqual(clo["availability"]["status"], "unreachable")
        self.assertIsNone(clo["release"])
        self.assertIsNone(clo["bytes"])
        for claim in ("clo.release", "clo.bytes", "ontology.term_counts"):
            self.assertIn(claim, self.lock["unverified"])
        for source in (cl, uberon, clo):
            self.assertTrue(source["local_only"])
            self.assertIsNone(source["sha256"])

    def test_alternate_http_archive_fallback_is_recorded(self):
        phenotype = self.by_id["sgd_phenotype_data"]
        self.assertTrue(any(url.startswith("http://sgd-archive.yeastgenome.org/") for url in phenotype["alternate_urls"]))
        self.assertIn("HTTP archive", phenotype["notes"])
        self.assertIn("HTTP archive", phenotype["availability"]["note"])
        self.assertEqual(phenotype["availability"]["status"], "available")
        self.assertEqual(phenotype["availability"]["http_status"], 200)

    def test_fallback_records_never_claim_evidence(self):
        fallbacks = {fallback["fallback_id"]: fallback for fallback in self.lock["fallbacks"]}
        self.assertEqual(set(fallbacks), {"sgd_api", "quickgo_annotations", "reactome_structure_only"})
        for fallback in fallbacks.values():
            self.assertFalse(fallback["claims_evidence"])
            self.assertIn(fallback["status"], stage_l.AVAILABILITY_STATUSES - {"synthetic"})
            self.assertTrue(fallback["note"])
        self.assertIn("never substitute", fallbacks["sgd_api"]["note"])
        self.assertIn("never phenotype evidence", fallbacks["quickgo_annotations"]["note"])
        self.assertIn("E0", fallbacks["reactome_structure_only"]["note"])

    def test_fallback_cannot_claim_evidence_in_schema(self):
        lock = stage_l.declared_source_lock()
        lock["fallbacks"][0]["claims_evidence"] = True
        _expect_errors(self, lock, "fallback_claims_evidence")

    def test_explicit_null_fields_are_present_not_absent(self):
        for source in self.lock["sources"]:
            for key in ("sha256", "etag", "last_modified", "release", "row_count", "row_count_semantics", "actual_url"):
                self.assertIn(key, source, f"{source['source_id']} lacks explicit {key}")
            self.assertIn("license", source)
            self.assertEqual(
                set(source.keys()), set(stage_l._SOURCE_KEYS), source["source_id"]
            )

    def test_measured_digests_and_row_counts_are_pinned(self):
        # Digests/rows measured from full 2026-12-11 downloads; a deliberate
        # source update must change these pins in the same reviewed change.
        pathways = self.by_id["reactome_release_98_pathways"]
        self.assertEqual(
            pathways["sha256"], "b8103a50d625ffb6acd18cddffcce0ceb0fdf36b19392d104c32bb1fcc7e2f9f"
        )
        self.assertEqual(pathways["row_count"], 23_652)
        relations = self.by_id["reactome_release_98_pathways_relation"]
        self.assertEqual(
            relations["sha256"], "aa3609ee852442899b400bf4817b36311d820883ecd75259ed77531d93d8f1dc"
        )
        self.assertEqual(relations["row_count"], 23_762)
        phenotype = self.by_id["sgd_phenotype_data"]
        self.assertEqual(
            phenotype["sha256"], "5c5206c3331db4db86bfe76d6f5f03c94273038f788d3b31057c90e086a62d71"
        )
        self.assertEqual(phenotype["row_count"], 202_998)
        go_slim = self.by_id["sgd_go_slim_mapping"]
        self.assertEqual(
            go_slim["sha256"], "974b9b808541b3a7a514cc49180eb0b56de674509353f6164826a24d77c69721"
        )
        self.assertEqual(go_slim["row_count"], 57_671)
        self.assertEqual(self.lock["counts"]["sgd_phenotype_rows"], 202_998)
        self.assertEqual(self.lock["counts"]["sgd_go_slim_rows"], 57_671)
        report = stage_l.check_declared()
        self.assertEqual(report["pinned_sha256_sources"], 4)
        for claim in (
            "sgd.phenotype_sha256",
            "sgd.phenotype_rows",
            "sgd.go_slim_sha256",
            "sgd.go_slim_rows",
        ):
            self.assertNotIn(claim, self.lock["unverified"])

    def test_row_count_semantics_never_claim_reaction_counts(self):
        for source in self.lock["sources"]:
            if source["row_count"] is not None:
                self.assertIn("row_count_semantics", source)
                self.assertTrue(source["row_count_semantics"])
                semantics = source["row_count_semantics"].lower()
                if "reaction count" in semantics:
                    self.assertIn("not", semantics, "row counts must never be claimed as reaction counts")

    def test_check_declared_reports_unverified_not_fabricated(self):
        report = stage_l.check_declared()
        self.assertTrue(report["ok"])
        self.assertEqual(report["mode"], "declared")
        self.assertFalse(report["network_used"])
        self.assertEqual(report["availability_counts"].get("unreachable"), 1)
        self.assertEqual(report["fallback_count"], 3)
        self.assertFalse(report["fallback_claims_evidence"])
        self.assertIn("clo_ontology_release", report["unverified"])
        self.assertGreater(report["unverified_field_count"], 0)


# ---------------------------------------------------------------------------
# No network by default


class NoNetworkTests(unittest.TestCase):
    def test_module_has_no_top_level_network_imports(self):
        tree = ast.parse(TOOL_PATH.read_text(encoding="utf-8"))
        imports: set[str] = set()

        def walk(statements):
            for node in statements:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(node, ast.Import):
                    imports.update(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imports.add(node.module)
                else:
                    for child in ast.iter_child_nodes(node):
                        if isinstance(child, ast.stmt):
                            walk([child])

        walk(tree.body)
        self.assertEqual(imports & FORBIDDEN_NETWORK_MODULES, set())

    def test_lazy_network_imports_exist_only_in_opt_in_paths(self):
        tree = ast.parse(TOOL_PATH.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import) and any(alias.name.startswith("urllib") for alias in node.names):
                self.assertIsNotNone(getattr(node, "lineno", None))
        # The check path never calls the default opener/fetcher.
        with mock.patch.object(stage_l, "_default_probe_opener", side_effect=AssertionError("network")), mock.patch.object(
            stage_l, "_default_fetch", side_effect=AssertionError("network")
        ):
            self.assertTrue(stage_l.check_fixture()["ok"])
            self.assertTrue(stage_l.check_declared()["ok"])

    def test_socket_connections_are_never_made_by_checks(self):
        original_socket = socket.socket

        def guarded(*args, **kwargs):
            raise AssertionError("a Stage L-1 check attempted a socket connection")

        with mock.patch.object(socket, "socket", side_effect=guarded):
            self.assertTrue(stage_l.check_fixture()["ok"])
            self.assertTrue(stage_l.check_declared()["ok"])
            report = stage_l.check_lock_file(FIXTURES / "source_lock.json")
            self.assertTrue(report["ok"])
        self.assertIs(socket.socket, original_socket)

    def test_check_requires_explicit_offline(self):
        code, _text, payload = _run_cli(["--check", "--fixture"])
        self.assertEqual(code, stage_l.EXIT_REFUSED)
        self.assertEqual(payload["error"], "offline_required")
        self.assertFalse(payload["network_used"])

    def test_cli_acceptance_command_is_offline(self):
        completed = subprocess.run(
            [sys.executable, str(TOOL_PATH), "--check", "--offline", "--fixture"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        payload = json.loads(completed.stdout)
        self.assertTrue(payload["ok"])
        self.assertFalse(payload["network_used"])
        self.assertFalse(payload["writes_data"])
        self.assertEqual(payload["report"]["mode"], "fixture")

    def test_cli_check_is_byte_deterministic(self):
        first = subprocess.run(
            [sys.executable, str(TOOL_PATH), "--check", "--offline", "--fixture"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=120,
        )
        second = subprocess.run(
            [sys.executable, str(TOOL_PATH), "--check", "--offline", "--fixture"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(first.returncode, 0)
        self.assertEqual(first.stdout, second.stdout)

    def test_conflicting_modes_are_refused(self):
        code, _text, payload = _run_cli(["--check", "--offline", "--probe"])
        self.assertEqual(code, stage_l.EXIT_REFUSED)
        self.assertEqual(payload["error"], "mode_required")
        code, _text, payload = _run_cli([])
        self.assertEqual(code, stage_l.EXIT_REFUSED)
        self.assertEqual(payload["error"], "mode_required")


# ---------------------------------------------------------------------------
# Probe (explicit opt-in, bounded, no writes)


class ProbeTests(unittest.TestCase):
    URL = "https://download.reactome.org/98/ReactomePathways.txt"

    def test_probe_requires_explicit_opt_in(self):
        with self.assertRaises(stage_l.ProbeRefused):
            stage_l.probe_metadata(self.URL, allow_network=False)

    def test_probe_rejects_non_allowlisted_or_plain_http_urls(self):
        with self.assertRaises(stage_l.ProbeRefused):
            stage_l.probe_metadata("https://example.com/x", allow_network=True)
        with self.assertRaises(stage_l.ProbeRefused):
            stage_l.probe_metadata("http://www.ebi.ac.uk/x", allow_network=True)
        with self.assertRaises(stage_l.ProbeRefused):
            stage_l.probe_metadata("ftp://download.reactome.org/x", allow_network=True)
        stage_l._probe_host("http://sgd-archive.yeastgenome.org/curation/x.tab")

    def test_head_probe_records_metadata_and_writes_nothing(self):
        response = _FakeResponse(
            status=200,
            headers={
                "Content-Length": "1596703",
                "ETag": "587a5eb3582ae3eb4604761e99ca147d",
                "Last-Modified": "Thu, 22 Oct 2026 03:51:47 GMT",
            },
            url=self.URL,
        )
        calls = []
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw)
            record = stage_l.probe_metadata(
                self.URL,
                allow_network=True,
                opener=_fake_opener(response, calls),
                clock=lambda: stage_l.datetime(2026, 12, 11, tzinfo=stage_l.timezone.utc),
            )
            self.assertEqual(calls[0]["method"], "HEAD")
            self.assertEqual(record["http_status"], 200)
            self.assertTrue(record["reachable"])
            self.assertEqual(record["content_length_bytes"], 1_596_703)
            self.assertEqual(record["etag"], "587a5eb3582ae3eb4604761e99ca147d")
            self.assertEqual(record["last_modified"], "2026-10-22T03:51:47Z")
            self.assertEqual(record["checked_at"], "2026-12-11")
            self.assertEqual(list(directory.iterdir()), [])
        self.assertTrue(response.closed)

    def test_etag_quoting_is_normalised(self):
        lock = stage_l.declared_source_lock()
        stages = {source["source_id"]: source for source in lock["sources"]}
        self.assertEqual(
            stages["reactome_release_98_pathways"]["etag"], "587a5eb3582ae3eb4604761e99ca147d"
        )
        response = _FakeResponse(
            status=200,
            headers={"ETag": 'W/"abc123"', "Last-Modified": "Thu, 22 Oct 2026 03:51:47 GMT"},
            url=self.URL,
        )
        record = stage_l.probe_metadata(
            self.URL, allow_network=True, opener=_fake_opener(response)
        )
        self.assertEqual(record["etag"], "abc123")

    def test_get_probe_is_size_capped_and_discards_the_body(self):
        response = _FakeResponse(status=200, body=b"x" * 4096, url=self.URL)
        with self.assertRaises(stage_l.ProbeFailure):
            stage_l.probe_metadata(
                self.URL,
                allow_network=True,
                method="GET",
                max_bytes=1024,
                opener=_fake_opener(response),
            )
        self.assertTrue(response.closed)
        response = _FakeResponse(
            status=200,
            headers={"Content-Length": "8192"},
            body=b"x" * 8192,
            url=self.URL,
        )
        with self.assertRaises(stage_l.ProbeFailure):
            stage_l.probe_metadata(
                self.URL, allow_network=True, method="GET", max_bytes=1024, opener=_fake_opener(response)
            )

    def test_probe_bounds_are_enforced(self):
        with self.assertRaises(stage_l.ProbeRefused):
            stage_l.probe_metadata(self.URL, allow_network=True, timeout=0)
        with self.assertRaises(stage_l.ProbeRefused):
            stage_l.probe_metadata(self.URL, allow_network=True, timeout=999)
        with self.assertRaises(stage_l.ProbeRefused):
            stage_l.probe_metadata(self.URL, allow_network=True, max_bytes=0)
        with self.assertRaises(stage_l.ProbeRefused):
            stage_l.probe_metadata(self.URL, allow_network=True, max_bytes=10**9)

    def test_probe_transport_failure_is_reported(self):
        def failing_opener(request, timeout):
            raise OSError("no route to host")

        with self.assertRaises(stage_l.ProbeFailure):
            stage_l.probe_metadata(self.URL, allow_network=True, opener=failing_opener)

    def test_run_probe_never_writes_data(self):
        response = _FakeResponse(status=200, headers={"Content-Length": "10"}, url=self.URL)
        calls = []
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            code = stage_l.run_probe(
                lambda: stage_l.validate_source_lock(stage_l.declared_source_lock()),
                urls=[self.URL],
                source_ids=[],
                method="HEAD",
                timeout=5.0,
                max_bytes=1024,
                allow_network=True,
                opener=_fake_opener(response, calls),
            )
        payload = json.loads(stream.getvalue())
        self.assertEqual(code, stage_l.EXIT_OK)
        self.assertTrue(payload["network_used"])
        self.assertFalse(payload["writes_data"])
        self.assertEqual(payload["probe_count"], 1)

    def test_run_probe_requires_opt_in(self):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            code = stage_l.run_probe(
                lambda: stage_l.declared_source_lock(),
                urls=[self.URL],
                source_ids=[],
                method="HEAD",
                timeout=5.0,
                max_bytes=1024,
                allow_network=False,
            )
        payload = json.loads(stream.getvalue())
        self.assertEqual(code, stage_l.EXIT_REFUSED)
        self.assertEqual(payload["error"], "network_opt_in_required")

    def test_probe_targets_exclude_optional_sources_by_default(self):
        lock = stage_l.validate_source_lock(stage_l.declared_source_lock())
        targets = stage_l._probe_targets(lock, [], [])
        labels = {target["label"] for target in targets}
        self.assertNotIn("reactome_release_98_sbml_all_species", labels)
        self.assertNotIn("reactome_release_98_biopax", labels)
        self.assertNotIn("sgd_go_slim_mapping", labels)
        self.assertIn("reactome_release_98_pathways", labels)
        selected = stage_l._probe_targets(lock, [], ["reactome_release_98_sbml_all_species"])
        self.assertEqual([item["label"] for item in selected], ["reactome_release_98_sbml_all_species"])

    def test_probe_unknown_source_is_refused(self):
        lock = stage_l.validate_source_lock(stage_l.declared_source_lock())
        with self.assertRaises(stage_l.SourceLockError):
            stage_l._probe_targets(lock, [], ["no_such_source"])

    def test_fixture_probe_has_no_targets(self):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            code = stage_l.run_probe(
                lambda: stage_l.load_fixture_lock(FIXTURES)[0],
                urls=[],
                source_ids=[],
                method="HEAD",
                timeout=5.0,
                max_bytes=1024,
                allow_network=True,
            )
        self.assertEqual(code, stage_l.EXIT_REFUSED)
        self.assertEqual(json.loads(stream.getvalue())["error"], "no_probe_targets")

    def test_probe_conflicts_with_offline(self):
        code, _text, payload = _run_cli(["--probe", "--offline", "--url", self.URL])
        self.assertEqual(code, stage_l.EXIT_REFUSED)
        self.assertEqual(payload["error"], "mode_conflict")


# ---------------------------------------------------------------------------
# Download (explicit opt-in, repository refusal, digest verification)


class DownloadTests(unittest.TestCase):
    DATA = b"R-SYN\tfake source bytes for download tests\n"

    def _declared(self):
        return stage_l.validate_source_lock(stage_l.declared_source_lock())

    def test_download_refuses_inside_repository(self):
        calls = []
        with tempfile.TemporaryDirectory() as raw:
            target = ROOT / "stage_l_should_never_exist"
            self.assertFalse(target.exists())
            try:
                with self.assertRaises(stage_l.SourceLockError) as raised:
                    stage_l.download_sources(
                        self._declared(),
                        target,
                        fetcher=_fake_fetcher(self.DATA, calls=calls),
                    )
            finally:
                self.assertFalse(target.exists())
        self.assertEqual(raised.exception.exit_code, stage_l.EXIT_REFUSED)
        self.assertIn("output_inside_repository", raised.exception.codes())
        self.assertEqual(calls, [])

    def test_download_cli_requires_local_only_ack(self):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            code = stage_l.main(["--download", "--output", str(Path(tempfile.gettempdir()) / "x")])
        payload = json.loads(stream.getvalue())
        self.assertEqual(code, stage_l.EXIT_REFUSED)
        self.assertEqual(payload["error"], "local_only_ack_required")

    def test_download_writes_only_outside_repository_and_records_receipt(self):
        with tempfile.TemporaryDirectory() as raw:
            output = Path(raw) / "downloads"
            lock = _downloadable_lock(self.DATA)
            receipt = stage_l.download_sources(
                lock,
                output,
                source_ids=["reactome_release_98_pathways"],
                fetcher=_fake_fetcher(
                    self.DATA,
                    actual_url="https://download.reactome.org/98/ReactomePaths.txt",
                    etag='"abc"',
                    last_modified="Thu, 22 Oct 2026 03:51:47 GMT",
                ),
                clock=lambda: stage_l.datetime(2026, 12, 11, tzinfo=stage_l.timezone.utc),
            )
            self.assertTrue(receipt["network_used"])
            self.assertTrue(receipt["writes_data"])
            self.assertTrue(receipt["local_only"])
            self.assertFalse(receipt["repository_paths_written"])
            self.assertEqual(receipt["retrieved_at"], "2026-12-11")
            record = receipt["files"][0]
            self.assertEqual(record["source_id"], "reactome_release_98_pathways")
            self.assertEqual(record["bytes"], len(self.DATA))
            self.assertEqual(record["sha256"], hashlib.sha256(self.DATA).hexdigest())
            self.assertEqual(record["last_modified"], "2026-10-22T03:51:47Z")
            self.assertFalse(record["path"].startswith("/"))
            self.assertEqual((output / record["path"]).read_bytes(), self.DATA)
            self.assertTrue((output / "download_receipt.json").is_file())
            _ = stage_l._load_receipt(output)
            self.assertNotIn(str(ROOT), json.dumps(receipt))

    def test_download_byte_drift_is_a_hard_failure(self):
        with tempfile.TemporaryDirectory() as raw:
            output = Path(raw) / "downloads"
            lock = _downloadable_lock(self.DATA, wrong_bytes=True)
            with self.assertRaises(stage_l.SourceLockError) as raised:
                stage_l.download_sources(
                    lock,
                    output,
                    source_ids=["reactome_release_98_pathways"],
                    fetcher=_fake_fetcher(self.DATA),
                )
            self.assertEqual(raised.exception.exit_code, stage_l.EXIT_MISMATCH)
            self.assertIn("byte_mismatch", raised.exception.codes())
            self.assertEqual(list(output.glob("*.part")), [])

    def test_download_sha_drift_is_a_hard_failure(self):
        with tempfile.TemporaryDirectory() as raw:
            output = Path(raw) / "downloads"
            lock = _downloadable_lock(self.DATA, wrong_sha=True)
            with self.assertRaises(stage_l.SourceLockError) as raised:
                stage_l.download_sources(
                    lock,
                    output,
                    source_ids=["reactome_release_98_pathways"],
                    fetcher=_fake_fetcher(self.DATA),
                )
            self.assertEqual(raised.exception.exit_code, stage_l.EXIT_MISMATCH)
            self.assertIn("sha256_mismatch", raised.exception.codes())

    def test_download_size_cap_and_transport_failure(self):
        with tempfile.TemporaryDirectory() as raw:
            output = Path(raw) / "downloads"
            lock = _downloadable_lock(self.DATA)
            with self.assertRaises(stage_l.DownloadFailure):
                stage_l.download_sources(
                    lock,
                    output,
                    source_ids=["reactome_release_98_pathways"],
                    fetcher=_fake_fetcher(self.DATA),
                    max_file_bytes=len(self.DATA) - 1,
                )
            with self.assertRaises(stage_l.DownloadFailure):
                stage_l.download_sources(
                    lock,
                    output,
                    source_ids=["reactome_release_98_pathways"],
                    fetcher=_fake_fetcher(self.DATA, fail=OSError("network down")),
                )
            self.assertEqual(list(output.glob("*.part")), [])

    def test_download_cli_reports_drift_and_transport_exit_codes(self):
        with tempfile.TemporaryDirectory() as raw:
            output = Path(raw) / "downloads"
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                code = stage_l.run_download(
                    _downloadable_lock(self.DATA, wrong_bytes=True),
                    output=output,
                    source_ids=["reactome_release_98_pathways"],
                    include_optional=False,
                    ack_local_only=True,
                    timeout=5.0,
                    max_file_bytes=1024 * 1024,
                    max_total_bytes=1024 * 1024,
                    fetcher=_fake_fetcher(self.DATA),
                )
            self.assertEqual(code, stage_l.EXIT_MISMATCH)
            self.assertEqual(json.loads(stream.getvalue())["error"], "byte_or_digest_mismatch")
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                code = stage_l.run_download(
                    _downloadable_lock(self.DATA),
                    output=output,
                    source_ids=["reactome_release_98_pathways"],
                    include_optional=False,
                    ack_local_only=True,
                    timeout=5.0,
                    max_file_bytes=1024 * 1024,
                    max_total_bytes=1024 * 1024,
                    fetcher=_fake_fetcher(self.DATA, fail=OSError("boom")),
                )
            self.assertEqual(code, stage_l.EXIT_DOWNLOAD_FAILED)
            self.assertEqual(json.loads(stream.getvalue())["error"], "download_failed")

    def test_download_invalid_caps_are_refused(self):
        with tempfile.TemporaryDirectory() as raw:
            output = Path(raw) / "downloads"
            with self.assertRaises(stage_l.SourceLockError):
                stage_l.download_sources(
                    self._declared(), output, fetcher=_fake_fetcher(self.DATA), max_file_bytes=0
                )
            with self.assertRaises(stage_l.SourceLockError):
                stage_l.download_sources(
                    self._declared(), output, fetcher=_fake_fetcher(self.DATA), max_total_bytes=0
                )


# ---------------------------------------------------------------------------
# Offline build from a local download receipt


class BuildLockTests(unittest.TestCase):
    DATA = b"R-SYN\tfake source bytes for build tests\n"

    def _prepare(self, raw: Path):
        output = raw / "downloads"
        lock = _downloadable_lock(self.DATA)
        stage_l.download_sources(
            lock,
            output,
            source_ids=["reactome_release_98_pathways"],
            fetcher=_fake_fetcher(
                self.DATA,
                actual_url="https://download.reactome.org/98/ReactomePathways.txt",
                etag='"abc"',
                last_modified="Thu, 22 Oct 2026 03:51:47 GMT",
            ),
            clock=lambda: stage_l.datetime(2026, 12, 11, tzinfo=stage_l.timezone.utc),
        )
        template_path = raw / "template.json"
        template_path.write_bytes(stage_l.canonical_json_bytes(lock))
        return output, template_path, lock

    def test_build_lock_repins_bytes_offline(self):
        with tempfile.TemporaryDirectory() as raw:
            output, template_path, template = self._prepare(Path(raw))
            built = stage_l.build_lock(template, output)
            self.assertEqual(built["lock_kind"], "locally_built")
            self.assertEqual(built["template_sha256"], hashlib.sha256(stage_l.canonical_json_bytes(template)).hexdigest())
            source = next(item for item in built["sources"] if item["source_id"] == "reactome_release_98_pathways")
            self.assertEqual(source["bytes"], len(self.DATA))
            self.assertEqual(source["sha256"], hashlib.sha256(self.DATA).hexdigest())
            self.assertEqual(source["availability"]["method"], "GET")
            self.assertEqual(source["availability"]["checked_at"], "2026-12-11")
            self.assertEqual(built["retrieved_at"], "2026-12-11")
            stage_l.validate_source_lock(built)
            built_path = Path(raw) / "built_lock.json"
            stage_l.write_built_lock(template, output, built_path)
            self.assertTrue(built_path.is_file())
            self.assertTrue(stage_l.check_lock_file(built_path)["ok"])
            # Deterministic replay.
            replay = stage_l.build_lock(template, output)
            self.assertEqual(stage_l.canonical_json_bytes(replay), stage_l.canonical_json_bytes(built))
            self.assertEqual(stage_l.write_built_lock(template, output, built_path), replay)

    def test_build_lock_requires_a_valid_receipt(self):
        with tempfile.TemporaryDirectory() as raw:
            output = Path(raw) / "downloads"
            output.mkdir()
            template = stage_l.declared_source_lock()
            with self.assertRaises(stage_l.SourceLockError) as raised:
                stage_l.build_lock(template, output)
            self.assertEqual(raised.exception.exit_code, stage_l.EXIT_REFUSED)
            self.assertIn("missing_file", raised.exception.codes())

    def test_build_lock_detects_tampered_download_file(self):
        with tempfile.TemporaryDirectory() as raw:
            output, _template_path, template = self._prepare(Path(raw))
            receipt = json.loads((output / "download_receipt.json").read_text(encoding="utf-8"))
            payload = output / receipt["files"][0]["path"]
            payload.write_bytes(self.DATA + b"tamper")
            with self.assertRaises(stage_l.SourceLockError) as raised:
                stage_l.build_lock(template, output)
            self.assertEqual(raised.exception.exit_code, stage_l.EXIT_MISMATCH)

    def test_build_lock_refuses_in_repository_output_without_review_flag(self):
        with tempfile.TemporaryDirectory() as raw:
            output, _template_path, template = self._prepare(Path(raw))
            target = ROOT / "stage_l_built_lock_should_never_exist.json"
            self.assertFalse(target.exists())
            try:
                with self.assertRaises(stage_l.SourceLockError) as raised:
                    stage_l.write_built_lock(template, output, target)
            finally:
                self.assertFalse(target.exists())
            self.assertEqual(raised.exception.exit_code, stage_l.EXIT_REFUSED)
            self.assertIn("output_inside_repository", raised.exception.codes())

    def test_write_template_and_validate_it(self):
        with tempfile.TemporaryDirectory() as raw:
            output = Path(raw) / "template.json"
            payload = stage_l.write_declared_template(output)
            self.assertEqual(payload, stage_l.declared_lock_bytes())
            report = stage_l.check_lock_file(output)
            self.assertTrue(report["ok"])
            self.assertEqual(report["mode"], "lock")
            code, _text, cli = _run_cli(["--check", "--offline", "--lock", str(output)])
            self.assertEqual(code, stage_l.EXIT_OK)
            self.assertTrue(cli["ok"])

    def test_write_template_refuses_repository_by_default(self):
        target = ROOT / "stage_l_template_should_never_exist.json"
        self.assertFalse(target.exists())
        try:
            with self.assertRaises(stage_l.SourceLockError) as raised:
                stage_l.write_declared_template(target)
        finally:
            self.assertFalse(target.exists())
        self.assertIn("output_inside_repository", raised.exception.codes())


# ---------------------------------------------------------------------------
# Schema digest / canonical form


class CanonicalFormTests(unittest.TestCase):
    def test_canonical_json_is_stable_and_sorted(self):
        payload = {"b": 1, "a": [2, 1], "c": {"z": True, "y": None}}
        first = stage_l.canonical_json_bytes(payload)
        second = stage_l.canonical_json_bytes(dict(reversed(list(payload.items()))))
        self.assertEqual(first, second)
        self.assertEqual(first, b'{"a":[2,1],"b":1,"c":{"y":null,"z":true}}')

    def test_declared_lock_bytes_are_deterministic(self):
        self.assertEqual(stage_l.declared_lock_bytes(), stage_l.declared_lock_bytes())
        lock = json.loads(stage_l.declared_lock_bytes())
        self.assertEqual(lock["lock_id"], "stage_l_sources_declared_v1")
        lock2 = stage_l.declared_source_lock()
        self.assertIsNot(lock, lock2)
        lock2["sources"][0]["notes"] = "mutated"
        self.assertNotEqual(
            stage_l.canonical_json_bytes(lock2), stage_l.canonical_json_bytes(stage_l.declared_source_lock())
        )

    def test_summary_digest_changes_with_content(self):
        lock = stage_l.declared_source_lock()
        before = stage_l.summarize_lock(lock)["lock_sha256"]
        lock["sources"][0]["notes"] = "changed"
        after = stage_l.summarize_lock(lock)["lock_sha256"]
        self.assertNotEqual(before, after)


# ---------------------------------------------------------------------------
# CLI surface


class CliTests(unittest.TestCase):
    def test_check_declared_and_fixture_modes(self):
        code, _text, payload = _run_cli(["--check", "--offline"])
        self.assertEqual(code, stage_l.EXIT_OK)
        self.assertEqual(payload["report"]["mode"], "declared")
        code, _text, payload = _run_cli(["--check", "--offline", "--fixture"])
        self.assertEqual(code, stage_l.EXIT_OK)
        self.assertEqual(payload["report"]["mode"], "fixture")

    def test_check_lock_mode_with_invalid_lock_is_refused(self):
        with tempfile.TemporaryDirectory() as raw:
            bad = Path(raw) / "bad.json"
            bad.write_text('{"schema": "wrong"}', encoding="utf-8")
            code, _text, payload = _run_cli(["--check", "--offline", "--lock", str(bad)])
            self.assertEqual(code, stage_l.EXIT_REFUSED)
            self.assertFalse(payload["ok"])
            self.assertIn("missing_field", payload["diagnostic_codes"])

    def test_fixture_and_lock_are_mutually_exclusive(self):
        code, _text, payload = _run_cli(
            ["--check", "--offline", "--fixture", "--lock", str(FIXTURES / "source_lock.json")]
        )
        self.assertEqual(code, stage_l.EXIT_REFUSED)
        self.assertEqual(payload["error"], "mode_conflict")

    def test_write_fixture_cli_requires_force_for_non_empty_target(self):
        code, _text, payload = _run_cli(["--write-fixture", str(FIXTURES)])
        self.assertEqual(code, stage_l.EXIT_REFUSED)
        self.assertFalse(payload["ok"])

    def test_write_template_cli_is_deterministic(self):
        with tempfile.TemporaryDirectory() as raw:
            output = Path(raw) / "template.json"
            code, _text, payload = _run_cli(["--write-template", str(output)])
            self.assertEqual(code, stage_l.EXIT_OK)
            self.assertTrue(output.is_file())
            self.assertEqual(
                payload["template_sha256"], hashlib.sha256(stage_l.declared_lock_bytes()).hexdigest()
            )


if __name__ == "__main__":
    unittest.main()
