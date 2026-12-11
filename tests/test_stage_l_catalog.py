"""Stage L-2 pathway catalog builder and query API tests.

The tests pin the guarantees of the deterministic SQLite catalog, its JSON
manifest and its read-only query seam (design
``docs/design/stage-l-pathway-catalog-and-cell-superclasses.md`` §2, §4, §6,
§9):

* the required Reactome-98 pathway/hierarchy files are parsed and filtered to
  exactly taxa 9606/4932, with every filtered/rejected/normalised row accounted
  for and duplicate mapping rows collapsed;
* the optional All-Levels mapping files populate entity/xref/entity->pathway
  rows without fabricating names or Reactome physical entities, and the
  optional structure overlay is the only way to populate
  event/participant/compartment rows -- otherwise those counts stay explicitly
  ``unverified``;
* the schema contains every design §4 table plus the documented additive
  ``entity_pathway`` table, with foreign keys, indexes and schema version 1;
* builds are byte-deterministic (sorted inserts, fixed DDL order, no clock,
  no host paths in SQLite), the logical content digest is stable and the sidecar
  manifest is path-free with the build timestamp excluded from the digest;
* ``check_catalog`` fails closed on tampering: dropped indexes, mutated rows,
  meta-row deletion, foreign-key violations, illegal taxa, duplicate stable
  IDs, grade drift, corrupt headers, symlinks and manifest mismatch;
* the query API returns structure only: pathway list/tree/entities/search and
  context candidates never open overlay/G4/fit/identify/execute gates and every
  response is content-addressed;
* nothing in the module touches the network, and the committed fixture is
  tiny, self-authored synthetic data that never contains a real Reactome slice.

The committed fixture is never modified: negative cases copy it (or write tiny
synthetic inputs) into a temporary directory.
"""

from __future__ import annotations

import ast
import contextlib
import json
import os
import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cytoweave.stage_l_catalog as catalog


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "stage_l_catalog"
MODULE_PATH = ROOT / "src" / "cytoweave" / "stage_l_catalog.py"

REQUIRED_INPUTS = catalog.REQUIRED_INPUT_FILES
MAPPING_INPUTS = catalog.OPTIONAL_MAPPING_FILES
OVERLAY_INPUTS = catalog.STRUCTURE_OVERLAY_FILES
ALL_INPUTS = (*REQUIRED_INPUTS, *MAPPING_INPUTS, *OVERLAY_INPUTS)

#: Pinned digests of the committed self-authored CC0 fixture.  A mismatch means
#: the fixture was regenerated (or tampered with) deliberately.
PINNED_FIXTURE_DIGESTS = {
    "NCBI2Reactome_All_Levels.txt": "530501b64693ce89a5c98d4cf18a3a02811be6a0977c46a56d7537a4ed7e9a4f",
    "README.md": "22b2df5674340a5f699c82a18d0df00f76da450ab7bd7a9a4a5f2db8e83d7e25",
    "ReactomePathways.txt": "53caaeb8f61ea79f98247f03c7d5c5fe0369f921979c0124571226c86a2969a8",
    "ReactomePathwaysRelation.txt": "ce5eac38ab94a354e092b5ff4c70d3f528a0cfa890aa9938564812f9b834b3aa",
    "UniProt2Reactome_All_Levels.txt": "2f717d8ad6b8a999624eaecb718b7c9e339daaa640ba5926f1e45b137ac8fa2c",
    "catalog.manifest.json": "c5b31046a2391e8a1c4797182c50c227ca62f8e5e69d24fabf767a0dbf0c5c2f",
    "catalog.sqlite": "eca4b3626e6e1d882cf35102f0ffeb69b2776c5fd3584440b683fa54901b5de3",
    "manifest.json": "7c1c4753b23ba0de41312a5e59fc7b3bb429f2f0227998af7c92c983d0a4c274",
    "stage_l_cell_classes.tsv": "8eb98247dc5f625d620be44af629739a10b1ed8819c5218ad714ed623c1d0c8f",
    "stage_l_compartments.tsv": "f111edb0e2e78c246efd2cc26a330dc35c84f13deeb6fe123cd4bab0aac582d2",
    "stage_l_context_mappings.tsv": "e22f3f68aee0538c915ab4df47b27dddd3f6c77681208b8c29b073228ea5fee1",
    "stage_l_event_pathways.tsv": "63174ef66cc64d2488c756c2c40efd58ba3af642c47117ba47a5d6b8bcf4365d",
    "stage_l_events.tsv": "f45c8cb7b4d22d43292fa5e78b440eb2d2c02177aa403cbed3b38964f9cbaf97",
    "stage_l_evidence.tsv": "5054de2b5c0f6d0726df7daf11a43cf89f386bfffa8482438e06c56540935f25",
    "stage_l_evidence_entities.tsv": "5fbdba307f25cb30804d8f5bbcda0390ee91ba68d96a2b6f90855d07f77d8336",
    "stage_l_evidence_pathways.tsv": "eb0535bff359eb9323aa59b1f345a615f353f2420942c031fab2ee698bc19597",
    "stage_l_participants.tsv": "9d087b3411cfb15cc92063d81501513319626f7b4b1c6a25b8e41d77e5d6fda5",
}

#: Modules a pure offline builder must never import.
NETWORK_MODULES = frozenset(
    {"socket", "ssl", "http", "urllib", "ftplib", "requests", "aiohttp", "httpx", "asyncio"}
)

#: Expected fixture counts (tiny synthetic data).
FIXTURE_COUNTS = {
    "pathway_total": 7,
    "pathway_hsapiens": 4,
    "pathway_scerevisiae": 3,
    "pathway_hierarchy_edges": 5,
    "pathway_top_level_total": 2,
    "pathway_top_level_hsapiens": 1,
    "pathway_top_level_scerevisiae": 1,
    "max_hierarchy_depth": 2,
    "event_total": 3,
    "entity_total": 6,
    "entity_pathway_total": 9,
    "xref_total": 6,
    "compartment_total": 2,
    "participant_total": 3,
    "evidence_total": 4,
    "cell_class_total": 3,
    "context_mapping_total": 2,
}


# ---------------------------------------------------------------------------
# Helpers


def fixture_payloads() -> dict[str, bytes]:
    return {name: (FIXTURES / name).read_bytes() for name in ALL_INPUTS}


@contextlib.contextmanager
def synthetic_source(payloads: dict[str, bytes]):
    with tempfile.TemporaryDirectory(prefix="stage_l_catalog_src_") as temporary:
        source = Path(temporary) / "source"
        source.mkdir()
        for name, payload in payloads.items():
            (source / name).write_bytes(payload)
        yield source


@contextlib.contextmanager
def built_catalog(payloads: dict[str, bytes] | None = None, **kwargs):
    """Build a temporary catalog outside the repository and yield the result."""

    payloads = fixture_payloads() if payloads is None else payloads
    with tempfile.TemporaryDirectory(prefix="stage_l_catalog_build_") as temporary:
        root = Path(temporary)
        source = root / "source"
        source.mkdir()
        for name, payload in payloads.items():
            (source / name).write_bytes(payload)
        kwargs.setdefault("build_timestamp_utc", catalog.FIXTURE_BUILD_TIMESTAMP)
        kwargs.setdefault("fixture_mode", True)
        result = catalog.build_catalog(source, root / "catalog.sqlite", **kwargs)
        yield result


@contextlib.contextmanager
def copy_of_fixture() -> Path:
    with tempfile.TemporaryDirectory(prefix="stage_l_catalog_copy_") as temporary:
        target = Path(temporary) / "fixture"
        shutil.copytree(FIXTURES, target)
        yield target


def append_row(payloads: dict[str, bytes], name: str, row: str) -> dict[str, bytes]:
    updated = dict(payloads)
    updated[name] = updated[name] + (row + "\n").encode("utf-8")
    return updated


def replace_bytes(payloads: dict[str, bytes], name: str, old: bytes, new: bytes) -> dict[str, bytes]:
    updated = dict(payloads)
    assert old in updated[name], f"{old!r} not found in {name}"
    updated[name] = updated[name].replace(old, new, 1)
    return updated


def build_error(payloads: dict[str, bytes], **kwargs) -> catalog.CatalogError:
    """Build and return the raised CatalogError (fails the test if none)."""

    with tempfile.TemporaryDirectory(prefix="stage_l_catalog_err_") as temporary:
        root = Path(temporary)
        source = root / "source"
        source.mkdir()
        for name, payload in payloads.items():
            (source / name).write_bytes(payload)
        kwargs.setdefault("build_timestamp_utc", catalog.FIXTURE_BUILD_TIMESTAMP)
        kwargs.setdefault("fixture_mode", True)
        try:
            catalog.build_catalog(source, root / "catalog.sqlite", **kwargs)
        except catalog.CatalogError as exc:
            return exc
    raise AssertionError("build unexpectedly succeeded")


def tamper_copy(mutate) -> tuple[Path, Path]:
    """Copy the fixture database/manifest into a temp dir and mutate the DB."""

    temporary = tempfile.mkdtemp(prefix="stage_l_catalog_tamper_")
    directory = Path(temporary)
    database = directory / "catalog.sqlite"
    manifest = directory / "catalog.manifest.json"
    shutil.copy(FIXTURES / "catalog.sqlite", database)
    shutil.copy(FIXTURES / "catalog.manifest.json", manifest)
    connection = sqlite3.connect(str(database))
    try:
        mutate(connection)
        connection.commit()
    finally:
        connection.close()
    return database, manifest


def error_codes(report: dict) -> set[str]:
    return {item["code"] for item in report["errors"]}


def declared_source_ids(names):
    """Minimal declared-source records: keep source ids, drop measured pins."""

    return {
        name: {"source_id": catalog._DECLARED_SOURCES[name]["source_id"]}
        for name in names
    }


# ---------------------------------------------------------------------------
# Committed fixture


class FixtureIntegrityTests(unittest.TestCase):
    def test_pinned_digests(self):
        actual = {
            path.name: catalog.sha256_file(path)
            for path in sorted(FIXTURES.iterdir())
            if path.is_file()
        }
        self.assertEqual(actual, PINNED_FIXTURE_DIGESTS)

    def test_committed_files_are_all_declared(self):
        manifest = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))
        declared = {record["path"] for record in manifest["files"]}
        declared.add("manifest.json")
        actual = {path.name for path in FIXTURES.iterdir() if path.is_file()}
        self.assertEqual(actual, declared)

    def test_fixture_manifest_is_synthetic_and_pinned(self):
        manifest = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema"], catalog.FIXTURE_MANIFEST_SCHEMA)
        self.assertTrue(manifest["synthetic"])
        self.assertTrue(manifest["no_real_data"])
        self.assertFalse(manifest["network_used"])
        self.assertEqual(manifest["catalog_schema_version"], catalog.CATALOG_SCHEMA_VERSION)
        self.assertEqual(manifest["reactome_release"], catalog.FIXTURE_RELEASE)
        self.assertEqual(sorted(manifest["species_taxa"]), sorted(catalog.ALLOWED_TAXA))
        for record in manifest["files"]:
            self.assertEqual(
                catalog.sha256_file(FIXTURES / record["path"]), record["sha256"]
            )
            self.assertEqual((FIXTURES / record["path"]).stat().st_size, record["bytes"])

    def test_fixture_contains_no_real_reactome_ids(self):
        real_prefixes = (b"R-HSA-", b"R-SCE-", b"R-MMU-", b"R-DME-", b"R-RNO-", b"R-BTA-")
        for name in ALL_INPUTS:
            payload = (FIXTURES / name).read_bytes()
            for prefix in real_prefixes:
                self.assertNotIn(prefix, payload, f"real Reactome prefix in fixture file {name}")
        readme = (FIXTURES / "README.md").read_text(encoding="utf-8")
        self.assertIn("no real Reactome slices", readme)
        self.assertIn("synthetic", readme.lower())

    def test_fixture_database_is_tiny(self):
        for name in (catalog.FIXTURE_DATABASE_NAME, catalog.FIXTURE_CATALOG_MANIFEST_NAME):
            self.assertLess((FIXTURES / name).stat().st_size, 512 * 1024)

    def test_check_fixture_passes(self):
        report = catalog.check_fixture()
        self.assertTrue(report["ok"], report["errors"])
        self.assertTrue(report["catalog_ok"])
        self.assertTrue(report["rebuild_deterministic"])
        self.assertFalse(report["network_used"])
        self.assertEqual(report["files_verified"], len(PINNED_FIXTURE_DIGESTS) - 1)

    def test_rebuilt_fixture_is_byte_identical(self):
        with tempfile.TemporaryDirectory(prefix="stage_l_catalog_rebuild_") as temporary:
            target = Path(temporary) / "fixture"
            catalog.write_fixture(target)
            for path in sorted(FIXTURES.iterdir()):
                if not path.is_file():
                    continue
                self.assertEqual(
                    (target / path.name).read_bytes(),
                    path.read_bytes(),
                    f"rebuilt fixture differs: {path.name}",
                )

    def test_check_fixture_detects_tampered_source_bytes(self):
        with copy_of_fixture() as target:
            path = target / "ReactomePathways.txt"
            path.write_bytes(path.read_bytes() + b"R-SYN-7777\tTampered\tHomo sapiens\n")
            report = catalog.check_fixture(target)
        self.assertFalse(report["ok"])
        self.assertIn("FIXTURE_SHA256_MISMATCH", error_codes(report))

    def test_check_fixture_detects_undeclared_file(self):
        with copy_of_fixture() as target:
            (target / "extra.txt").write_text("not declared", encoding="utf-8")
            report = catalog.check_fixture(target)
        self.assertFalse(report["ok"])
        self.assertIn("FIXTURE_FILE_UNDECLARED", error_codes(report))

    def test_check_fixture_detects_missing_file(self):
        with copy_of_fixture() as target:
            (target / "stage_l_events.tsv").unlink()
            report = catalog.check_fixture(target)
        self.assertFalse(report["ok"])
        self.assertIn("FIXTURE_FILE_MISSING", error_codes(report))

    def test_check_fixture_detects_false_synthetic_claim(self):
        with copy_of_fixture() as target:
            manifest_path = target / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["no_real_data"] = False
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            report = catalog.check_fixture(target)
        self.assertFalse(report["ok"])
        self.assertIn("FIXTURE_NOT_SYNTHETIC", error_codes(report))


# ---------------------------------------------------------------------------
# Deterministic build and manifest


class BuildTests(unittest.TestCase):
    def test_fixture_build_counts(self):
        with built_catalog() as result:
            counts = result.manifest["counts"]
            for key, expected in FIXTURE_COUNTS.items():
                self.assertEqual(counts[key], expected, key)
            self.assertEqual(counts["entity_by_class"], {"gene": 3, "protein": 3})
            self.assertEqual(
                counts["entity_pathway_by_source"],
                {"NCBI2Reactome": 4, "UniProt2Reactome": 5},
            )
            self.assertEqual(counts["evidence_by_grade"], {"E0": 0, "E1": 3, "E2": 1})
            self.assertEqual(counts["pathway_total"], 7)

    def test_filtered_and_rejected_rows_are_accounted_for(self):
        with built_catalog() as result:
            sources = {source["name"]: source for source in result.manifest["sources"]}
            pathways = sources["ReactomePathways.txt"]
            self.assertEqual(
                (pathways["rows_read"], pathways["rows_accepted"], pathways["rows_filtered"]),
                (9, 7, 2),
            )
            relations = sources["ReactomePathwaysRelation.txt"]
            self.assertEqual(
                (relations["rows_read"], relations["rows_accepted"], relations["rows_filtered"]),
                (6, 5, 1),
            )
            uniprot = sources["UniProt2Reactome_All_Levels.txt"]
            self.assertEqual(
                (
                    uniprot["rows_read"],
                    uniprot["rows_accepted"],
                    uniprot["rows_filtered"],
                    uniprot["rows_rejected"],
                    uniprot["rows_collapsed_duplicates"],
                ),
                (8, 5, 1, 1, 1),
            )
            self.assertEqual(uniprot["rejection_reasons"], {"pathway_target_not_in_catalog": 1})
            ncbi = sources["NCBI2Reactome_All_Levels.txt"]
            self.assertEqual(
                (
                    ncbi["rows_read"],
                    ncbi["rows_accepted"],
                    ncbi["rows_filtered"],
                    ncbi["rows_rejected"],
                ),
                (6, 4, 1, 1),
            )
            rejections = result.manifest["rejections"]
            self.assertEqual(rejections["total"], 2)
            self.assertEqual(rejections["by_reason"], {"pathway_target_not_in_catalog": 2})
            self.assertEqual(rejections["rows_collapsed_duplicates"], 1)
            self.assertEqual(len(rejections["samples"]), 2)

    def test_without_structure_overlay_counts_stay_unverified(self):
        payloads = {
            name: payload
            for name, payload in fixture_payloads().items()
            if name not in OVERLAY_INPUTS
        }
        with built_catalog(payloads) as result:
            self.assertEqual(result.manifest["structure_overlay"]["status"], "absent")
            for key in ("event_total", "participant_total", "compartment_total"):
                self.assertEqual(result.manifest["counts"][key], "unverified")
            self.assertIn("event_counts", result.manifest["unverified"])
            self.assertIn("reactome_physical_entity_counts", result.manifest["unverified"])
            self.assertIn("reaction_counts", result.manifest["unverified"])
            report = catalog.check_catalog(result.database_path, result.manifest_path)
            self.assertTrue(report["ok"], report["errors"])
            self.assertEqual(report["counts"]["event_total"], 0)
            self.assertEqual(report["counts"]["participant_total"], 0)
            self.assertEqual(report["counts"]["compartment_total"], 0)

    def test_without_mapping_files_entity_counts_stay_unverified(self):
        payloads = {
            name: payload
            for name, payload in fixture_payloads().items()
            if name not in MAPPING_INPUTS and name not in OVERLAY_INPUTS
        }
        with built_catalog(payloads) as result:
            self.assertEqual(result.manifest["counts"]["entity_total"], 0)
            self.assertEqual(result.manifest["counts"]["entity_pathway_total"], 0)
            self.assertIn("entity_structure_counts", result.manifest["unverified"])
            report = catalog.check_catalog(result.database_path, result.manifest_path)
            self.assertTrue(report["ok"], report["errors"])
            self.assertEqual(report["counts"]["entity_total"], 0)

    def test_schema_contains_every_design_table_plus_documented_addition(self):
        design_tables = {
            "catalog_meta",
            "species",
            "pathway",
            "pathway_parent",
            "event",
            "event_pathway",
            "entity",
            "compartment",
            "participant",
            "xref",
            "evidence",
            "evidence_entity",
            "evidence_pathway",
            "cell_class",
            "context_mapping",
        }
        with built_catalog() as result:
            connection = sqlite3.connect(str(result.database_path))
            try:
                tables = {
                    row[0]
                    for row in connection.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                    )
                }
                columns = {
                    table: tuple(
                        row[1] for row in connection.execute(f"PRAGMA table_info({table})")
                    )
                    for table in catalog.TABLE_ORDER
                }
                indexes = {
                    row[0]
                    for row in connection.execute(
                        "SELECT name FROM sqlite_master WHERE type='index' AND name NOT LIKE 'sqlite_%'"
                    )
                }
            finally:
                connection.close()
        self.assertTrue(design_tables.issubset(tables))
        self.assertEqual(tables, set(catalog.TABLE_ORDER))
        self.assertEqual(columns, catalog.TABLE_COLUMNS)
        for statement in catalog.INDEX_DDL:
            self.assertIn(statement.split()[2], indexes)
        additions = {item["table"] for item in result.manifest["schema_additions"]}
        self.assertEqual(additions, {"entity_pathway"})

    def test_manifest_contract(self):
        with built_catalog() as result:
            manifest = result.manifest
            self.assertEqual(manifest["catalog_format"], catalog.CATALOG_FORMAT)
            self.assertEqual(manifest["manifest_schema"], catalog.MANIFEST_SCHEMA)
            self.assertEqual(manifest["schema_version"], catalog.CATALOG_SCHEMA_VERSION)
            self.assertEqual(manifest["reactome_release"], catalog.FIXTURE_RELEASE)
            self.assertEqual(sorted(manifest["species_taxa"]), sorted(catalog.ALLOWED_TAXA))
            self.assertEqual(manifest["distribution"], "repository_fixture")
            self.assertTrue(manifest["synthetic"])
            self.assertTrue(manifest["no_real_data"])
            self.assertFalse(manifest["local_only"])
            self.assertEqual(manifest["parser_version"], catalog.PARSER_VERSION)
            self.assertEqual(manifest["build_timestamp_utc"], catalog.FIXTURE_BUILD_TIMESTAMP)
            self.assertEqual(manifest["integrity"]["status"], "ok")
            self.assertEqual(manifest["integrity"]["checks"]["foreign_key_check"], "ok")
            self.assertEqual(manifest["integrity"]["checks"]["integrity_check"], "ok")
            self.assertEqual(manifest["structure_overlay"]["status"], "provided")
            database = manifest["database"]
            self.assertEqual(database["filename"], "catalog.sqlite")
            self.assertEqual(database["bytes"], result.database_path.stat().st_size)
            self.assertEqual(database["sha256"], catalog.sha256_file(result.database_path))
            self.assertEqual(database["content_digest"], result.content_digest)
            self.assertEqual(len(database["sha256"]), 64)
            self.assertEqual(len(database["content_digest"]), 64)
            # Design §4 exposes the database digest at the top level as well.
            self.assertEqual(manifest["database_sha256"], database["sha256"])
            self.assertEqual(manifest["database_bytes"], database["bytes"])
            self.assertEqual(manifest["content_digest"], database["content_digest"])
            self.assertEqual(manifest["database_filename"], database["filename"])
            self.assertEqual(manifest["counts"]["reaction_hsapiens"], "unverified")
            self.assertEqual(manifest["counts"]["reaction_scerevisiae"], "unverified")
            self.assertIn("reaction_counts", manifest["unverified"])
            self.assertEqual(manifest["readiness"], dict(catalog.READINESS))
            self.assertTrue(manifest["readiness"]["catalog_query_ready"])
            for key in ("overlay_ready", "g4_ready", "fit_ready", "identify_ready", "execute_ready"):
                self.assertFalse(manifest["readiness"][key])
            self.assertFalse(manifest["executable"])
            self.assertFalse(manifest["evidence_admitted"])

    def test_manifest_sources_have_provenance_fields(self):
        with built_catalog() as result:
            sources = result.manifest["sources"]
            names = [source["name"] for source in sources]
            self.assertEqual(names[:2], list(REQUIRED_INPUTS))
            for source in sources:
                for key in (
                    "name",
                    "role",
                    "url",
                    "actual_url",
                    "bytes",
                    "sha256",
                    "etag",
                    "release",
                    "license",
                    "parser_version",
                    "rows_read",
                    "rows_accepted",
                    "rows_filtered",
                    "rows_rejected",
                    "rejection_reasons",
                ):
                    self.assertIn(key, source)
                self.assertEqual(len(source["sha256"]), 64)
                self.assertTrue(source["url"])
                self.assertEqual(source["license"]["id"], "CC0-1.0")
                self.assertEqual(source["release"], catalog.FIXTURE_RELEASE)
                self.assertEqual(source["bytes"], (FIXTURES / source["name"]).stat().st_size)
                self.assertEqual(
                    source["sha256"], catalog.sha256_file(FIXTURES / source["name"])
                )

    def test_manifest_is_path_free(self):
        with built_catalog() as result:
            text = result.manifest_path.read_text(encoding="utf-8")
            report = catalog.check_catalog(result.database_path, result.manifest_path)
        for marker in (str(ROOT), "/Users/", "/tmp/", "/var/folders", "/private/"):
            self.assertNotIn(marker, text)
        self.assertEqual(report["database"]["filename"], result.database_path.name)
        self.assertNotIn("/", report["database"]["filename"])

    def test_database_has_no_timestamp_or_path_bytes(self):
        with built_catalog() as result:
            raw = result.database_path.read_bytes()
        for marker in catalog._FORBIDDEN_DB_MARKERS:
            self.assertNotIn(marker, raw)
        self.assertNotIn(catalog.FIXTURE_BUILD_TIMESTAMP.encode("ascii"), raw)
        self.assertNotIn(str(ROOT).encode("utf-8"), raw)

    def test_non_fixture_build_is_local_only(self):
        payloads = {name: fixture_payloads()[name] for name in REQUIRED_INPUTS}
        lock = SourceLockTests.lock_for(payloads)
        with mock.patch.dict(
            catalog._DECLARED_SOURCES, declared_source_ids(REQUIRED_INPUTS)
        ), built_catalog(payloads, fixture_mode=False, source_lock=lock) as result:
            self.assertEqual(result.manifest["distribution"], "local_only")
            self.assertFalse(result.manifest["synthetic"])
            self.assertFalse(result.manifest["no_real_data"])
            self.assertTrue(result.manifest["local_only"])
            self.assertEqual(result.manifest["reactome_release"], catalog.REACTOME_RELEASE)

    def test_content_digest_matches_catalog_meta(self):
        with built_catalog() as result:
            connection = sqlite3.connect(str(result.database_path))
            try:
                row = connection.execute("SELECT * FROM catalog_meta").fetchone()
            finally:
                connection.close()
            self.assertEqual(row[2], result.content_digest)
            self.assertEqual(
                json.loads(row[3]), sorted(catalog.ALLOWED_TAXA)
            )


class DeterminismTests(unittest.TestCase):
    def test_repeated_build_is_byte_deterministic(self):
        with tempfile.TemporaryDirectory(prefix="stage_l_det_a_") as a, tempfile.TemporaryDirectory(
            prefix="stage_l_det_b_"
        ) as b:
            for name, root in (("a", Path(a)), ("b", Path(b))):
                source = root / "source"
                source.mkdir()
                for file_name, payload in fixture_payloads().items():
                    (source / file_name).write_bytes(payload)
                catalog.build_catalog(
                    source,
                    root / "catalog.sqlite",
                    build_timestamp_utc=catalog.FIXTURE_BUILD_TIMESTAMP,
                    fixture_mode=True,
                )
            db_a = (Path(a) / "catalog.sqlite").read_bytes()
            db_b = (Path(b) / "catalog.sqlite").read_bytes()
            self.assertEqual(db_a, db_b)
            self.assertEqual(
                (Path(a) / "catalog.manifest.json").read_bytes(),
                (Path(b) / "catalog.manifest.json").read_bytes(),
            )

    def test_build_timestamp_only_changes_the_sidecar(self):
        payloads = fixture_payloads()
        with synthetic_source(payloads) as source, tempfile.TemporaryDirectory(
            prefix="stage_l_clock_"
        ) as temporary:
            root = Path(temporary)
            first = catalog.build_catalog(
                source,
                root / "first.sqlite",
                overwrite=True,
                fixture_mode=True,
                build_timestamp_utc="2026-12-11T00:00:00Z",
            )
            second = catalog.build_catalog(
                source,
                root / "second.sqlite",
                overwrite=True,
                fixture_mode=True,
                build_timestamp_utc="2027-01-02T03:04:05Z",
            )
        self.assertEqual(first.database_sha256, second.database_sha256)
        self.assertEqual(first.content_digest, second.content_digest)
        self.assertNotEqual(
            first.manifest["build_timestamp_utc"], second.manifest["build_timestamp_utc"]
        )
        self.assertEqual(second.manifest["build_timestamp_utc"], "2027-01-02T03:04:05Z")

    def test_row_order_does_not_change_the_database(self):
        payloads = fixture_payloads()
        shuffled = dict(payloads)
        for name in (catalog.PATHWAYS_FILE, catalog.RELATIONS_FILE):
            lines = payloads[name].decode("utf-8").splitlines()
            header, rows = lines[:2], lines[2:]
            shuffled[name] = ("\n".join(header + list(reversed(rows))) + "\n").encode("utf-8")
        with built_catalog(payloads) as first, built_catalog(shuffled) as second:
            self.assertEqual(first.database_sha256, second.database_sha256)
            self.assertEqual(first.content_digest, second.content_digest)

    def test_content_change_changes_the_digest(self):
        payloads = append_row(
            fixture_payloads(),
            catalog.PATHWAYS_FILE,
            "R-SYN-1777\tSynthetic extra pathway\tHomo sapiens",
        )
        with built_catalog() as base, built_catalog(payloads) as extended:
            self.assertNotEqual(base.content_digest, extended.content_digest)
            self.assertNotEqual(base.database_sha256, extended.database_sha256)
            self.assertEqual(extended.manifest["counts"]["pathway_total"], 8)

    def test_check_report_is_deterministic(self):
        with built_catalog() as result:
            first = catalog.check_catalog(result.database_path, result.manifest_path)
            second = catalog.check_catalog(result.database_path, result.manifest_path)
        self.assertEqual(first, second)


# ---------------------------------------------------------------------------
# Fail-closed build refusals


class BuildRefusalTests(unittest.TestCase):
    def test_missing_required_file(self):
        payloads = dict(fixture_payloads())
        del payloads[catalog.PATHWAYS_FILE]
        error = build_error(payloads)
        self.assertEqual(error.codes(), ("MISSING_REQUIRED_SOURCE",))
        self.assertEqual(error.exit_code, catalog.EXIT_REFUSED)

    def test_missing_input_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(catalog.CatalogError) as raised:
                catalog.build_catalog(Path(temporary) / "nope", Path(temporary) / "db.sqlite")
        self.assertEqual(raised.exception.codes(), ("INPUT_DIRECTORY_MISSING",))

    def test_duplicate_pathway_identifier(self):
        payloads = append_row(
            fixture_payloads(),
            catalog.PATHWAYS_FILE,
            "R-SYN-1001\tDuplicate ID pathway\tHomo sapiens",
        )
        self.assertEqual(build_error(payloads).codes(), ("DUPLICATE_PATHWAY_ID",))

    def test_duplicate_hierarchy_edge(self):
        payloads = append_row(
            fixture_payloads(),
            catalog.RELATIONS_FILE,
            "R-SYN-1001\tR-SYN-1002",
        )
        self.assertEqual(build_error(payloads).codes(), ("DUPLICATE_HIERARCHY_EDGE",))

    def test_hierarchy_self_loop(self):
        payloads = append_row(
            fixture_payloads(),
            catalog.RELATIONS_FILE,
            "R-SYN-1001\tR-SYN-1001",
        )
        self.assertEqual(build_error(payloads).codes(), ("HIERARCHY_SELF_LOOP",))

    def test_hierarchy_cycle(self):
        payloads = append_row(
            fixture_payloads(),
            catalog.RELATIONS_FILE,
            "R-SYN-1004\tR-SYN-1001",
        )
        self.assertEqual(build_error(payloads).codes(), ("HIERARCHY_CYCLE",))

    def test_orphan_hierarchy_edge(self):
        payloads = append_row(
            fixture_payloads(),
            catalog.RELATIONS_FILE,
            "R-SYN-1001\tR-SYN-9999",
        )
        self.assertEqual(build_error(payloads).codes(), ("ORPHAN_HIERARCHY_EDGE",))

    def test_cross_species_hierarchy_edge(self):
        payloads = append_row(
            fixture_payloads(),
            catalog.RELATIONS_FILE,
            "R-SYN-1001\tR-SYN-2001",
        )
        self.assertEqual(build_error(payloads).codes(), ("CROSS_SPECIES_HIERARCHY_EDGE",))

    def test_illegal_event_taxon(self):
        payloads = replace_bytes(
            fixture_payloads(),
            catalog.OVERLAY_EVENTS_FILE,
            b"\t9606\t",
            b"\t10090\t",
        )
        self.assertEqual(build_error(payloads).codes(), ("ILLEGAL_TAXON",))

    def test_illegal_evidence_grade(self):
        payloads = replace_bytes(
            fixture_payloads(),
            catalog.OVERLAY_EVIDENCE_FILE,
            b"\tE2\t",
            b"\tE3\t",
        )
        self.assertEqual(build_error(payloads).codes(), ("ILLEGAL_EVIDENCE_GRADE",))

    def test_illegal_participant_role(self):
        payloads = replace_bytes(
            fixture_payloads(),
            catalog.OVERLAY_PARTICIPANTS_FILE,
            b"\tinput\t",
            b"\tunknown_role\t",
        )
        self.assertEqual(build_error(payloads).codes(), ("ILLEGAL_PARTICIPANT_ROLE",))

    def test_orphan_participant_reference(self):
        payloads = append_row(
            fixture_payloads(),
            catalog.OVERLAY_PARTICIPANTS_FILE,
            "R-SYN-4001\tUniProt:P0SYN999\tinput\tR-SYN-C-1",
        )
        self.assertEqual(build_error(payloads).codes(), ("ORPHAN_PARTICIPANT",))

    def test_orphan_evidence_pathway_reference(self):
        payloads = append_row(
            fixture_payloads(),
            catalog.OVERLAY_EVIDENCE_PATHWAYS_FILE,
            "E-SYN-1\tR-SYN-9999\tmember\t0.5\taccepted",
        )
        self.assertEqual(build_error(payloads).codes(), ("ORPHAN_EVIDENCE_PATHWAY",))

    def test_malformed_conditions_json(self):
        payloads = replace_bytes(
            fixture_payloads(),
            catalog.OVERLAY_EVIDENCE_FILE,
            b'{"condition":"synthetic condition 1"}',
            b'{"condition":',
        )
        self.assertEqual(build_error(payloads).codes(), ("MALFORMED_CONDITIONS_JSON",))

    def test_empty_after_species_filter(self):
        payloads = dict(fixture_payloads())
        payloads[catalog.PATHWAYS_FILE] = (
            "# synthetic\n"
            "R-SYN-9001\tOut of scope\tDrosophila melanogaster\n"
        ).encode("utf-8")
        self.assertEqual(build_error(payloads).codes(), ("SOURCE_EMPTY_AFTER_FILTER",))

    def test_output_inside_repository_refused(self):
        target = ROOT / "src" / "cytoweave" / "_stage_l_catalog_refused.sqlite"
        try:
            with self.assertRaises(catalog.CatalogError) as raised:
                catalog.build_catalog(FIXTURES, target, overwrite=True)
        finally:
            if target.exists():
                target.unlink()
        self.assertEqual(raised.exception.codes(), ("OUTPUT_INSIDE_REPOSITORY",))
        self.assertEqual(raised.exception.exit_code, catalog.EXIT_REFUSED)

    def test_existing_output_refused_without_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            source.mkdir()
            for name, payload in fixture_payloads().items():
                (source / name).write_bytes(payload)
            catalog.build_catalog(source, root / "catalog.sqlite", fixture_mode=True)
            with self.assertRaises(catalog.CatalogError) as raised:
                catalog.build_catalog(source, root / "catalog.sqlite", fixture_mode=True)
        self.assertEqual(raised.exception.codes(), ("OUTPUT_EXISTS",))

    def test_failed_build_leaves_no_database(self):
        payloads = append_row(
            fixture_payloads(),
            catalog.RELATIONS_FILE,
            "R-SYN-1004\tR-SYN-1001",
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            source.mkdir()
            for name, payload in payloads.items():
                (source / name).write_bytes(payload)
            with self.assertRaises(catalog.CatalogError):
                catalog.build_catalog(source, root / "catalog.sqlite", fixture_mode=True)
            self.assertFalse((root / "catalog.sqlite").exists())
            self.assertFalse((root / "catalog.manifest.json").exists())

    def test_duplicate_ncbi_mapping_rows_collapse(self):
        payloads = append_row(
            fixture_payloads(),
            catalog.NCBI_MAPPING_FILE,
            "10001\tR-SYN-1002\thttps://example.invalid/x\tName\tIEA\tHomo sapiens",
        )
        with built_catalog(payloads) as result:
            source = {
                item["name"]: item
                for item in result.manifest["sources"]
            }[catalog.NCBI_MAPPING_FILE]
            self.assertEqual(source["rows_collapsed_duplicates"], 1)
            self.assertEqual(result.manifest["counts"]["entity_pathway_by_source"]["NCBI2Reactome"], 4)


class SourceLockTests(unittest.TestCase):
    @staticmethod
    def lock_for(payloads: dict[str, bytes], *, byte_delta: int = 0, release: str = "98"):
        return SourceLockTests()._lock(payloads, byte_delta=byte_delta, release=release)

    def _lock(self, payloads: dict[str, bytes], *, byte_delta: int = 0, release: str = "98"):
        sources = []
        for name in REQUIRED_INPUTS:
            payload = payloads[name]
            declared = {
                "source_id": catalog._DECLARED_SOURCES[name]["source_id"],
                "name": name,
                "url": f"https://example.org/{name}",
                "actual_url": f"https://example.org/{name}",
                "etag": "fixture-etag",
                "last_modified": "2026-10-22T03:51:47Z",
                "release": release,
                "bytes": len(payload) + byte_delta,
                "sha256": catalog.sha256_bytes(payload),
                "license": dict(catalog._REACTOME_LICENSE),
            }
            sources.append(declared)
        return {"schema": "cytoweave.stage_l.source_lock/v1", "sources": sources}

    def test_source_lock_metadata_is_used(self):
        payloads = {name: fixture_payloads()[name] for name in REQUIRED_INPUTS}
        lock = self._lock(payloads)
        with mock.patch.dict(
            catalog._DECLARED_SOURCES, declared_source_ids(REQUIRED_INPUTS)
        ), built_catalog(payloads, fixture_mode=False, source_lock=lock) as result:
            sources = {source["name"]: source for source in result.manifest["sources"]}
            self.assertEqual(
                sources[catalog.PATHWAYS_FILE]["url"], f"https://example.org/{catalog.PATHWAYS_FILE}"
            )
            self.assertEqual(sources[catalog.PATHWAYS_FILE]["etag"], "fixture-etag")
            self.assertEqual(result.manifest["reactome_release"], catalog.REACTOME_RELEASE)

    def test_source_lock_byte_mismatch_is_a_mismatch_exit(self):
        payloads = {name: fixture_payloads()[name] for name in REQUIRED_INPUTS}
        lock = self._lock(payloads, byte_delta=1)
        with mock.patch.dict(
            catalog._DECLARED_SOURCES, declared_source_ids(REQUIRED_INPUTS)
        ):
            error = build_error(payloads, fixture_mode=False, source_lock=lock)
        self.assertEqual(error.codes(), ("SOURCE_BYTES_MISMATCH",))
        self.assertEqual(error.exit_code, catalog.EXIT_MISMATCH)

    def test_source_lock_sha_mismatch(self):
        payloads = {name: fixture_payloads()[name] for name in REQUIRED_INPUTS}
        lock = self._lock(payloads)
        lock["sources"][0]["sha256"] = "0" * 64
        with mock.patch.dict(
            catalog._DECLARED_SOURCES, declared_source_ids(REQUIRED_INPUTS)
        ):
            error = build_error(payloads, fixture_mode=False, source_lock=lock)
        self.assertEqual(error.codes(), ("SOURCE_SHA256_MISMATCH",))

    def test_source_lock_release_mismatch(self):
        payloads = {name: fixture_payloads()[name] for name in REQUIRED_INPUTS}
        lock = self._lock(payloads, release="99")
        with mock.patch.dict(
            catalog._DECLARED_SOURCES, declared_source_ids(REQUIRED_INPUTS)
        ):
            error = build_error(payloads, fixture_mode=False, source_lock=lock)
        self.assertEqual(error.codes(), ("SOURCE_RELEASE_MISMATCH",))

    def test_source_lock_invalid_schema(self):
        with self.assertRaises(catalog.CatalogError) as raised:
            catalog._load_source_lock({"schema": "not-a-lock"})
        self.assertEqual(raised.exception.codes(), ("SOURCE_LOCK_INVALID",))

    def test_source_lock_missing_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(catalog.CatalogError) as raised:
                catalog._load_source_lock(Path(temporary) / "missing.json")
        self.assertEqual(raised.exception.codes(), ("SOURCE_LOCK_INVALID",))


# ---------------------------------------------------------------------------
# Integrity checking and tamper rejection


class IntegrityTests(unittest.TestCase):
    def test_fresh_database_passes(self):
        with built_catalog() as result:
            report = catalog.check_catalog(result.database_path, result.manifest_path)
        self.assertTrue(report["ok"], report["errors"])
        self.assertEqual(report["schema"], catalog.CHECK_REPORT_SCHEMA)
        self.assertEqual(report["integrity"]["integrity_check"], "ok")
        self.assertEqual(report["integrity"]["foreign_key_check"], "ok")
        self.assertTrue(report["manifest_checked"])
        self.assertFalse(report["network_used"])
        self.assertEqual(report["counts"]["pathway_total"], FIXTURE_COUNTS["pathway_total"])
        self.assertEqual(report["errors"], [])

    def test_missing_database_is_reported(self):
        with tempfile.TemporaryDirectory() as temporary:
            report = catalog.check_catalog(Path(temporary) / "nope.sqlite")
        self.assertFalse(report["ok"])
        self.assertIn("FILE_MISSING", error_codes(report))

    def test_not_a_database_is_reported(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "fake.sqlite"
            path.write_bytes(b"this is not sqlite")
            report = catalog.check_catalog(path)
        self.assertFalse(report["ok"])
        self.assertIn("NOT_A_SQLITE_DATABASE", error_codes(report))

    def test_symlink_is_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "catalog.sqlite"
            shutil.copy(FIXTURES / "catalog.sqlite", target)
            link = Path(temporary) / "link.sqlite"
            link.symlink_to(target)
            report = catalog.check_catalog(link)
        self.assertFalse(report["ok"])
        self.assertIn("SYMLINK_REFUSED", error_codes(report))

    def test_mutated_row_fails_content_digest(self):
        def mutate(connection: sqlite3.Connection) -> None:
            connection.execute(
                "UPDATE pathway SET name = 'Tampered pathway' WHERE st_id = 'R-SYN-1001'"
            )

        database, manifest = tamper_copy(mutate)
        report = catalog.check_catalog(database, manifest)
        self.assertFalse(report["ok"])
        self.assertIn("CONTENT_DIGEST_MISMATCH", error_codes(report))
        self.assertIn("CONTENT_DIGEST_MISMATCH", error_codes(report))

    def test_dropped_index_fails_schema(self):
        def mutate(connection: sqlite3.Connection) -> None:
            connection.execute("DROP INDEX idx_pathway_taxon_name")

        database, _manifest = tamper_copy(mutate)
        report = catalog.check_catalog(database)
        self.assertFalse(report["ok"])
        self.assertIn("MISSING_INDEX", error_codes(report))

    def test_dropped_table_is_rejected_without_crashing(self):
        def mutate(connection: sqlite3.Connection) -> None:
            connection.execute("PRAGMA foreign_keys = OFF")
            connection.execute("DROP TABLE xref")

        database, _manifest = tamper_copy(mutate)
        report = catalog.check_catalog(database)
        self.assertFalse(report["ok"])
        self.assertIn("MISSING_TABLE", error_codes(report))

    def test_dropped_table_does_not_crash_on_open(self):
        def mutate(connection: sqlite3.Connection) -> None:
            connection.execute("PRAGMA foreign_keys = OFF")
            connection.execute("DROP TABLE participant")

        database, _manifest = tamper_copy(mutate)
        with self.assertRaises(catalog.CatalogError):
            catalog.Catalog.open(database)

    def test_deleted_meta_row_fails(self):
        def mutate(connection: sqlite3.Connection) -> None:
            connection.execute("DELETE FROM catalog_meta")

        database, _manifest = tamper_copy(mutate)
        report = catalog.check_catalog(database)
        self.assertFalse(report["ok"])
        self.assertIn("META_ROW_COUNT", error_codes(report))

    def test_duplicate_stable_id_across_tables_fails(self):
        def mutate(connection: sqlite3.Connection) -> None:
            connection.execute(
                "INSERT INTO entity (st_id, name, entity_class, taxon_id) "
                "VALUES ('R-SYN-1001', NULL, 'protein', 9606)"
            )

        database, _manifest = tamper_copy(mutate)
        report = catalog.check_catalog(database)
        self.assertFalse(report["ok"])
        self.assertIn("DUPLICATE_STABLE_ID", error_codes(report))

    def test_illegal_taxon_fails(self):
        def mutate(connection: sqlite3.Connection) -> None:
            connection.execute("PRAGMA foreign_keys = OFF")
            connection.execute(
                "UPDATE pathway SET taxon_id = 10090 WHERE st_id = 'R-SYN-1001'"
            )

        database, _manifest = tamper_copy(mutate)
        report = catalog.check_catalog(database)
        self.assertFalse(report["ok"])
        self.assertIn("FOREIGN_KEY_CHECK_FAILED", error_codes(report))
        self.assertIn("ILLEGAL_TAXON", error_codes(report))

    def test_illegal_evidence_grade_fails(self):
        def mutate(connection: sqlite3.Connection) -> None:
            connection.execute("PRAGMA ignore_check_constraints = ON")
            connection.execute(
                "UPDATE evidence SET grade = 'E3' WHERE evidence_id = 'E-SYN-1'"
            )

        database, _manifest = tamper_copy(mutate)
        report = catalog.check_catalog(database)
        self.assertFalse(report["ok"])
        self.assertIn("ILLEGAL_EVIDENCE_GRADE", error_codes(report))

    def test_mislabelled_top_level_fails(self):
        def mutate(connection: sqlite3.Connection) -> None:
            connection.execute(
                "UPDATE pathway SET is_top_level = 0 WHERE st_id = 'R-SYN-1001'"
            )

        database, _manifest = tamper_copy(mutate)
        report = catalog.check_catalog(database)
        self.assertFalse(report["ok"])
        self.assertIn("TOP_LEVEL_MISLABEL", error_codes(report))

    def test_appended_bytes_fail_manifest_pin(self):
        database, manifest = tamper_copy(lambda connection: None)
        database.write_bytes(database.read_bytes() + b"trailing")
        report = catalog.check_catalog(database, manifest)
        self.assertFalse(report["ok"])
        self.assertIn("DATABASE_SHA256_MISMATCH", error_codes(report))

    def test_tampered_manifest_counts_fail(self):
        database, manifest = tamper_copy(lambda connection: None)
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        payload["counts"]["pathway_total"] = 999
        manifest.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        report = catalog.check_catalog(database, manifest)
        self.assertFalse(report["ok"])
        self.assertIn("COUNT_MISMATCH", error_codes(report))

    def test_open_refuses_tampered_database(self):
        def mutate(connection: sqlite3.Connection) -> None:
            connection.execute(
                "UPDATE pathway SET name = 'Tampered pathway' WHERE st_id = 'R-SYN-1002'"
            )

        database, _manifest = tamper_copy(mutate)
        with self.assertRaises(catalog.CatalogError) as raised:
            catalog.Catalog.open(database)
        self.assertEqual(raised.exception.exit_code, catalog.EXIT_MISMATCH)


# ---------------------------------------------------------------------------
# Query API: list/tree/entities/search/candidates


class QueryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = catalog.Catalog.open(FIXTURES / "catalog.sqlite")

    @classmethod
    def tearDownClass(cls):
        cls.catalog.close()

    def test_species_and_metadata(self):
        self.assertEqual(
            self.catalog.species(),
            (
                {"taxon_id": 4932, "scientific_name": "Saccharomyces cerevisiae"},
                {"taxon_id": 9606, "scientific_name": "Homo sapiens"},
            ),
        )
        self.assertEqual(self.catalog.schema_version, catalog.CATALOG_SCHEMA_VERSION)
        self.assertEqual(self.catalog.reactome_release, catalog.FIXTURE_RELEASE)
        self.assertRegex(self.catalog.content_digest, r"^[0-9a-f]{64}$")
        self.assertEqual(self.catalog.database_filename, "catalog.sqlite")

    def test_list_pathways(self):
        human = self.catalog.list_pathways(9606)
        yeast = self.catalog.list_pathways(4932)
        self.assertEqual([record.st_id for record in human], [
            "R-SYN-1001", "R-SYN-1002", "R-SYN-1003", "R-SYN-1004",
        ])
        self.assertEqual([record.st_id for record in yeast], [
            "R-SYN-2001", "R-SYN-2002", "R-SYN-2003",
        ])
        self.assertEqual(len(self.catalog.list_pathways()), 7)
        self.assertTrue(human[0].is_top_level)
        self.assertFalse(human[1].is_top_level)
        self.assertEqual(human[0].source_release, catalog.FIXTURE_RELEASE)
        with self.assertRaises(catalog.CatalogError) as raised:
            self.catalog.list_pathways(10090)
        self.assertEqual(raised.exception.codes(), ("ILLEGAL_TAXON",))

    def test_get_pathway_children_ancestors(self):
        self.assertEqual(self.catalog.get_pathway("R-SYN-1001").name, "Synthetic human pathway root A")
        self.assertIsNone(self.catalog.get_pathway("R-SYN-9999"))
        self.assertEqual(
            [record.st_id for record in self.catalog.pathway_children("R-SYN-1001")],
            ["R-SYN-1002", "R-SYN-1003"],
        )
        self.assertEqual(
            [record.st_id for record in self.catalog.pathway_ancestors("R-SYN-1004")],
            ["R-SYN-1001", "R-SYN-1002"],
        )

    def test_pathway_tree(self):
        tree = self.catalog.pathway_tree(9606)
        self.assertEqual(len(tree), 1)
        root = tree[0]
        self.assertEqual(root.pathway.st_id, "R-SYN-1001")
        self.assertEqual([child.pathway.st_id for child in root.children], ["R-SYN-1002", "R-SYN-1003"])
        leaf = root.children[0].children[0]
        self.assertEqual(leaf.pathway.st_id, "R-SYN-1004")
        self.assertEqual(leaf.children, ())
        self.assertEqual(
            [node.pathway.st_id for node in self.catalog.pathway_tree(4932)],
            ["R-SYN-2001"],
        )
        with self.assertRaises(catalog.CatalogError):
            self.catalog.pathway_tree(10090)

    def test_pathway_entities(self):
        entities = self.catalog.pathway_entities("R-SYN-1002")
        self.assertEqual(
            [entity.st_id for entity in entities],
            ["NCBI:10001", "UniProt:P0SYN001"],
        )
        self.assertIsNone(entities[0].name)  # mapping files carry no names: NULL, never fabricated
        self.assertEqual(entities[0].entity_class, "gene")
        self.assertEqual(entities[0].taxon_id, 9606)
        self.assertEqual(entities[1].entity_class, "protein")
        self.assertEqual(entities[1].xrefs[0].db, "UniProt")
        self.assertEqual(entities[1].xrefs[0].id, "P0SYN001")
        # Participant-derived entity is included; descendants widen the set.
        parent_entities = self.catalog.pathway_entities("R-SYN-1001", include_descendants=True)
        self.assertIn("UniProt:P0SYN002", [entity.st_id for entity in parent_entities])
        self.assertEqual(
            [entity.st_id for entity in self.catalog.pathway_entities("R-SYN-1003")],
            ["NCBI:10001", "UniProt:P0SYN002"],
        )

    def test_entity_pathways(self):
        pathways = self.catalog.entity_pathways("UniProt:P0SYN001")
        self.assertEqual([record.st_id for record in pathways], ["R-SYN-1001", "R-SYN-1002"])
        self.assertEqual(self.catalog.entity_pathways("UniProt:P0SYN999"), ())

    def test_pathway_evidence(self):
        rows = self.catalog.pathway_evidence("R-SYN-2002")
        self.assertEqual([row["evidence_id"] for row in rows], ["E-SYN-1", "E-SYN-3", "E-SYN-4"])
        statuses = {row["evidence_id"]: row["status"] for row in rows}
        self.assertEqual(statuses["E-SYN-1"], "accepted")
        self.assertEqual(statuses["E-SYN-3"], "rejected")
        self.assertEqual(statuses["E-SYN-4"], "conflicted")
        self.assertIn('"condition"', rows[0]["conditions_json"])
        self.assertEqual(self.catalog.pathway_evidence("R-SYN-1001"), ())

    def test_search(self):
        result = self.catalog.search("synthetic human")
        self.assertEqual(result["schema"], catalog.SEARCH_RESPONSE_SCHEMA)
        self.assertEqual([item["pathway_id"] for item in result["pathways"]], [
            "R-SYN-1001", "R-SYN-1002", "R-SYN-1003", "R-SYN-1004",
        ])
        self.assertEqual(result["entities"], [])
        self.assertTrue(result["structure_only"])
        self.assertFalse(result["executable"])
        self.assertFalse(result["evidence_admitted"])
        self.assertEqual(result["readiness"], dict(catalog.READINESS))
        self.assertFalse(result["truncated"])

    def test_search_entity_by_xref(self):
        result = self.catalog.search("p0syn001")
        self.assertEqual([item["entity_id"] for item in result["entities"]], ["UniProt:P0SYN001"])
        self.assertEqual(result["entities"][0]["xrefs"], [{"db": "UniProt", "id": "P0SYN001"}])
        self.assertEqual(self.catalog.search("P0SYN001", taxon_id=4932)["entities"], [])

    def test_search_limit_and_validation(self):
        result = self.catalog.search("synthetic", limit=2)
        self.assertEqual(len(result["pathways"]) + len(result["entities"]), 2)
        self.assertTrue(result["truncated"])
        with self.assertRaises(catalog.CatalogError):
            self.catalog.search("   ")
        with self.assertRaises(catalog.CatalogError):
            self.catalog.search("synthetic", taxon_id=10090)
        with self.assertRaises(catalog.CatalogError):
            self.catalog.search("synthetic", limit=-1)

    def test_context_candidates_valid_yeast(self):
        response = self.catalog.context_candidates({"taxon_id": 4932})
        self.assertEqual(response["schema"], catalog.CANDIDATE_RESPONSE_SCHEMA)
        self.assertEqual(response["context_status"], "valid")
        self.assertEqual(response["taxon_id"], 4932)
        self.assertEqual(response["refusal_reasons"], [])
        self.assertEqual(response["candidate_count"], 3)
        self.assertTrue(response["structure_only"])
        self.assertFalse(response["executable"])
        self.assertFalse(response["evidence_admitted"])
        by_id = {item["pathway_id"]: item for item in response["candidates"]}
        self.assertEqual(by_id["R-SYN-2001"]["grade"], "E2")
        self.assertEqual(by_id["R-SYN-2001"]["evidence"], ["E-SYN-2"])
        self.assertEqual(by_id["R-SYN-2002"]["grade"], "E1")
        self.assertEqual(by_id["R-SYN-2002"]["conflicts"], ["E-SYN-4"])
        self.assertEqual(by_id["R-SYN-2003"]["grade"], "E0")
        self.assertIn("sgd_evidence_not_admitted", by_id["R-SYN-2003"]["missing"])
        for candidate in response["candidates"]:
            self.assertFalse(candidate["matched_via_superclass"])
            self.assertNotIn("executable", candidate)
        self.catalog.audit_structure_only(response)

    def test_context_candidates_human_schema_only(self):
        response = self.catalog.context_candidates(9606)
        self.assertEqual(response["context_status"], "valid")
        self.assertEqual(len(response["candidates"]), 4)
        for candidate in response["candidates"]:
            self.assertEqual(candidate["grade"], "E0")
            self.assertIn("human_bulk_evidence_not_admitted", candidate["missing"])
            self.assertEqual(candidate["evidence"], [])

    def test_context_candidates_refusals(self):
        cross = self.catalog.context_candidates({"taxon_ids": [9606, 4932]})
        self.assertEqual(cross["context_status"], "refused")
        self.assertEqual(cross["refusal_reasons"], ["CROSS_SPECIES_CONTEXT"])
        self.assertEqual(cross["candidates"], [])
        illegal = self.catalog.context_candidates(10090)
        self.assertEqual(illegal["refusal_reasons"], ["CONTEXT_TAXON_MISMATCH"])
        malformed = self.catalog.context_candidates({"unexpected": True})
        self.assertEqual(malformed["refusal_reasons"], ["CONTEXT_SCHEMA_INVALID"])

    def test_context_candidates_filters_and_limit(self):
        top = self.catalog.context_candidates(9606, top_level_only=True)
        self.assertEqual([item["pathway_id"] for item in top["candidates"]], ["R-SYN-1001"])
        searched = self.catalog.context_candidates(9606, search="leaf")
        self.assertEqual([item["pathway_id"] for item in searched["candidates"]], ["R-SYN-1004"])
        limited = self.catalog.context_candidates(4932, limit=1)
        self.assertEqual(len(limited["candidates"]), 1)
        self.assertTrue(limited["truncated"])
        selected = self.catalog.context_candidates(
            9606, pathway_ids=["R-SYN-1003", "R-SYN-1001"]
        )
        self.assertEqual(
            [item["pathway_id"] for item in selected["candidates"]],
            ["R-SYN-1001", "R-SYN-1003"],
        )

    def test_audit_structure_only_rejects_open_flags(self):
        response = self.catalog.context_candidates(4932)
        tampered = dict(response)
        tampered["readiness"] = dict(response["readiness"], execute_ready=True)
        with self.assertRaises(catalog.CatalogError):
            self.catalog.audit_structure_only(tampered)
        executable = dict(response, executable=True)
        with self.assertRaises(catalog.CatalogError):
            self.catalog.audit_structure_only(executable)

    def test_query_results_are_deterministic(self):
        first = self.catalog.search("synthetic")
        second = self.catalog.search("synthetic")
        self.assertEqual(first, second)
        self.assertEqual(
            self.catalog.context_candidates(4932), self.catalog.context_candidates(4932)
        )


# ---------------------------------------------------------------------------
# No network


class NoNetworkTests(unittest.TestCase):
    def test_module_imports_are_network_free(self):
        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                if node.module is not None:
                    imported.add(node.module.split(".")[0])
        self.assertEqual(imported & NETWORK_MODULES, set())
        self.assertIn("sqlite3", imported)

    def test_module_has_no_network_call_names(self):
        source = MODULE_PATH.read_text(encoding="utf-8")
        for forbidden in ("urlopen(", "urlretrieve(", "HTTPConnection(", "requests.get("):
            self.assertNotIn(forbidden, source)

    def test_source_urls_are_metadata_only(self):
        source = MODULE_PATH.read_text(encoding="utf-8")
        self.assertIn("https://download.reactome.org/98/ReactomePathways.txt", source)
        self.assertNotIn("urllib", source)
        self.assertNotIn("socket", source)


# ---------------------------------------------------------------------------
# CLI


class CliTests(unittest.TestCase):
    def test_check_fixture_cli(self):
        self.assertEqual(catalog.main(["check", "--fixture"]), catalog.EXIT_OK)

    def test_flat_check_fixture_cli(self):
        self.assertEqual(catalog.main(["--check", "--fixture"]), catalog.EXIT_OK)
        self.assertEqual(
            catalog.main(["--offline", "--check", "--fixture"]), catalog.EXIT_OK
        )

    def test_flat_build_cli_inside_repository_is_refused(self):
        target = ROOT / "src" / "cytoweave" / "_stage_l_flat_refused.sqlite"
        try:
            code = catalog.main(
                ["--build", "--reactome-dir", str(FIXTURES), "--output", str(target)]
            )
        finally:
            if target.exists():
                target.unlink()
        self.assertEqual(code, catalog.EXIT_REFUSED)

    def test_check_catalog_cli(self):
        self.assertEqual(
            catalog.main(
                [
                    "check",
                    "--catalog",
                    str(FIXTURES / "catalog.sqlite"),
                    "--manifest",
                    str(FIXTURES / "catalog.manifest.json"),
                ]
            ),
            catalog.EXIT_OK,
        )

    def test_check_tampered_catalog_cli(self):
        def mutate(connection: sqlite3.Connection) -> None:
            connection.execute(
                "UPDATE pathway SET name = 'Tampered' WHERE st_id = 'R-SYN-1001'"
            )

        database, manifest = tamper_copy(mutate)
        self.assertEqual(
            catalog.main(["check", "--catalog", str(database), "--manifest", str(manifest)]),
            catalog.EXIT_MISMATCH,
        )

    def test_build_inside_repository_cli(self):
        target = ROOT / "src" / "cytoweave" / "_stage_l_cli_refused.sqlite"
        try:
            code = catalog.main(
                ["build", "--reactome-dir", str(FIXTURES), "--output", str(target)]
            )
        finally:
            if target.exists():
                target.unlink()
        self.assertEqual(code, catalog.EXIT_REFUSED)

    def test_build_cli_success(self):
        with tempfile.TemporaryDirectory(prefix="stage_l_cli_") as temporary:
            root = Path(temporary)
            source = root / "source"
            source.mkdir()
            for name, payload in fixture_payloads().items():
                (source / name).write_bytes(payload)
            code = catalog.main(
                [
                    "build",
                    "--reactome-dir",
                    str(source),
                    "--output",
                    str(root / "catalog.sqlite"),
                    "--fixture-mode",
                ]
            )
            self.assertEqual(code, catalog.EXIT_OK)
            self.assertTrue((root / "catalog.sqlite").is_file())
            self.assertTrue((root / "catalog.manifest.json").is_file())
            report = catalog.check_catalog(root / "catalog.sqlite", root / "catalog.manifest.json")
            self.assertTrue(report["ok"], report["errors"])


# ---------------------------------------------------------------------------
# Opt-in validation against the real Reactome release 98 local files
#
# CI is offline and never downloads these files; the test only runs when the
# caller pins a local directory with the release-98 files.

REACTOME_DIR = os.environ.get("CYTOWEAVE_STAGE_L_REACTOME_DIR")


@unittest.skipUnless(
    REACTOME_DIR and Path(REACTOME_DIR).is_dir(),
    "set CYTOWEAVE_STAGE_L_REACTOME_DIR to a local Reactome release-98 directory",
)
class RealRelease98Tests(unittest.TestCase):
    def test_real_release_98_counts(self):
        with tempfile.TemporaryDirectory(prefix="stage_l_real_") as temporary:
            result = catalog.build_catalog(
                REACTOME_DIR, Path(temporary) / "catalog.sqlite"
            )
        counts = result.manifest["counts"]
        self.assertEqual(counts["pathway_hsapiens"], 2889)
        self.assertEqual(counts["pathway_scerevisiae"], 851)
        self.assertEqual(counts["pathway_total"], 3740)
        self.assertEqual(counts["pathway_hierarchy_edges"], 3751)
        self.assertEqual(counts["pathway_top_level_hsapiens"], 29)
        self.assertEqual(counts["pathway_top_level_scerevisiae"], 25)
        self.assertEqual(counts["max_hierarchy_depth"], 11)
        self.assertEqual(counts["event_total"], "unverified")
        self.assertEqual(counts["compartment_total"], "unverified")
        self.assertEqual(counts["participant_total"], "unverified")
        self.assertEqual(result.manifest["reactome_release"], "98")
        self.assertEqual(result.manifest["distribution"], "local_only")
        sources = {source["name"]: source for source in result.manifest["sources"]}
        self.assertEqual(
            sources["ReactomePathways.txt"]["sha256"], catalog._DECLARED_SOURCES[
                "ReactomePathways.txt"
            ]["declared_sha256"]
        )
        self.assertEqual(
            sources["ReactomePathwaysRelation.txt"]["sha256"], catalog._DECLARED_SOURCES[
                "ReactomePathwaysRelation.txt"
            ]["declared_sha256"]
        )


if __name__ == "__main__":
    unittest.main()
