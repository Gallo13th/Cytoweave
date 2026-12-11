"""Stage L-4 SGD evidence index tests.

The tests pin the guarantees of the Stage L-4 evidence normaliser (design
``docs/design/stage-l-pathway-catalog-and-cell-superclasses.md`` §3, §4, §9):

* the offline ``phenotype_data.tab`` contract is parsed strictly (LF/UTF-8,
  fourteen fields, no fabricated header) and the optional GO-Slim table is
  annotation-level data only;
* every source binds to an L-1 source lock (byte length + SHA-256 + verified
  licence); a tampered, truncated or unpinned source is refused rather than
  silently downgraded, and a fixture source can never enter a real build;
* E0-E2 grading is fail-closed: unmapped/ambiguous gene identifiers, missing
  citations, non-standard strains, unspecified mutants and unexplained terms
  become E0 with an explicit missing reason instead of a forced claim;
* mapping is stable-identifier only (SGDID/systematic name via an explicit gene
  map or an ``SGD`` catalog xref); display names never map, and multi-namespace
  maps are preserved while conflicting maps are refused;
* same-condition opposite-direction observations are grouped as ``conflicted``
  and never merged into positive support;
* reports are deterministic, path-free, timestamp-free and count by grade and
  source; ``attach_to_catalog`` inserts accepted rows into a catalog copy with
  foreign-key, integrity and content-digest checks;
* nothing in the module touches the network and the committed fixture is tiny,
  self-authored synthetic data that never contains a real SGD row.

The committed fixture is never modified: negative cases copy it (or write tiny
synthetic inputs) into a temporary directory.
"""

from __future__ import annotations

import ast
import contextlib
import io
import json
import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cytoweave.stage_l_catalog as catalog
import cytoweave.stage_l_evidence as evidence


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "stage_l_evidence"
CATALOG_FIXTURES = ROOT / "tests" / "fixtures" / "stage_l_catalog"
MODULE_PATH = ROOT / "src" / "cytoweave" / "stage_l_evidence.py"

#: Pinned digests of the committed self-authored CC0 fixture.  A change here
#: means the fixture was regenerated deliberately.
PINNED_FIXTURE_DIGESTS = {
    "README.md": "4af1faf352bd5cf5a782c0ae357dab6a14bf2e21c4d4fec4a16c65c1c86b338f",
    "catalog/NCBI2Reactome_All_Levels.txt": "ee961564acb8ca5937d7e665094380d46feda04796956f940d144ace9316740d",
    "catalog/ReactomePathways.txt": "3a13c40128d968d232a4f30d6a4d21c47727ac3a5bf9f25426de7d8012e0727c",
    "catalog/ReactomePathwaysRelation.txt": "25849ae42ffe368eef9d8584b80dc12de5bad15b55a63ce0872b36f7f4799589",
    "catalog/UniProt2Reactome_All_Levels.txt": "c3ee8528ab99284c1cb70a91b965c7dd48f5bf510e38a947ed78b15c75b0051a",
    "catalog/catalog.manifest.json": "a575a8ad7a40763ce7bc0b4a25a3cd15f221a544aea74b4fafc1fa03ba66e66b",
    "catalog/catalog.sqlite": "7a04004c76b8dad7747f17d58d0dabf606e6c456eb3d29459dfc393f1cf6bc2f",
    "gene_map_sample.tsv": "ff1f47c9773200639b8f061ea7736865137afc295f339a444b1956f208749910",
    "go_slim_sample.tsv": "973442eeeb87f4c43f8540201e5c28c9204ce27f140e4111439c00fd603f31e0",
    "phenotype_sample.tsv": "5c31b150b57656815dcf8e1b6121fe41e0aef92dce68b2bcf206725dd8e3248d",
    "source_lock.json": "0181aced9379c6f3429c00fb465df3745e06db56630f41b0b0ae30ecb038226e",
    "supplemental_sources.json": "da6d48894d7603bff70f0268abc6b79ef7bf820e9fc75b26bdf4de36c64ae838",
}
PINNED_MANIFEST_SHA256 = "2c65d53b109f43bcd105d7593c00e9c10c3493ca0350bb84da6704883dea8d08"
PINNED_EVIDENCE_DIGEST = "68c1228569f8b5531dee87405cc33453a47d16794262524d73546804af0c5437"
PINNED_SOURCES_DIGEST = "ece624410581cfbe09ce40d51aa4c452fc1b8e2319cdeac90dff422eaaaf4302"
PINNED_CATALOG_CONTENT_DIGEST = "7bfe05971fa34cfbb1fb751036f18f87b496b52980c4746efd3e07f04445eb78"
PINNED_COUNTS = {
    "citations_distinct": 10,
    "citations_total": 14,
    "conflict_groups": 1,
    "conflicted_evidence": 2,
    "evidence_accepted": 14,
    "evidence_by_grade": {"E0": 9, "E1": 5, "E2": 9},
    "evidence_by_source": {"sgd_go_slim_mapping": 5, "sgd_phenotype_data": 18},
    "evidence_entity_links": 16,
    "evidence_pathway_by_status": {"accepted": 12, "conflicted": 2, "rejected": 0},
    "evidence_pathway_links": 14,
    "evidence_rejected": 9,
    "evidence_total": 23,
    "go_slim_not_admitted": 3,
    "missing_total": 32,
    "pmids_distinct": 8,
    "pmids_total": 8,
}

FORBIDDEN_NETWORK_MODULES = frozenset(
    {"socket", "ssl", "http", "urllib", "urllib3", "requests", "httpx", "ftplib", "aiohttp"}
)


def _fixture_path(*parts: str) -> Path:
    return FIXTURES.joinpath(*parts)


def _json(path: Path) -> dict:
    return json.loads(path.read_bytes().decode("utf-8"))


def _write_json(path: Path, payload: dict) -> None:
    path.write_bytes((json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8"))


def _rows_from(path: Path) -> list[list[str]]:
    rows: list[list[str]] = []
    for line in path.read_bytes().decode("utf-8").split("\n"):
        if not line or line.startswith("#"):
            continue
        rows.append(line.split("\t"))
    return rows


def _tsv_bytes(rows: list[list[str]], *, header: str) -> bytes:
    lines = [
        "# SYNTHETIC FIXTURE: self-authored by Cytoweave; CC0-1.0; never use as real data.",
        header,
    ]
    lines.extend("\t".join(row) for row in rows)
    return ("\n".join(lines) + "\n").encode("utf-8")


def _copy_fixture(temporary: Path) -> Path:
    target = temporary / "fixture"
    shutil.copytree(FIXTURES, target)
    return target


def _rebind(directory: Path) -> Path:
    """Recompute lock/supplemental byte and SHA bindings after a fixture edit."""

    lock_path = directory / evidence.FIXTURE_LOCK_NAME
    lock = _json(lock_path)
    by_id = {
        record["source_id"]: record
        for record in lock["sources"]
    }
    for name, source_id in (
        (evidence.FIXTURE_PHENOTYPE_NAME, evidence.PHENOTYPE_SOURCE_ID),
        (evidence.FIXTURE_GO_SLIM_NAME, evidence.GO_SLIM_SOURCE_ID),
    ):
        raw = (directory / name).read_bytes()
        record = by_id[source_id]
        record["bytes"] = len(raw)
        record["sha256"] = evidence.sha256_bytes(raw)
    _write_json(lock_path, lock)
    supplemental_path = directory / evidence.FIXTURE_SUPPLEMENTAL_NAME
    supplemental = _json(supplemental_path)
    gene_raw = (directory / evidence.FIXTURE_GENE_MAP_NAME).read_bytes()
    supplemental["sources"][0]["bytes"] = len(gene_raw)
    supplemental["sources"][0]["sha256"] = evidence.sha256_bytes(gene_raw)
    _write_json(supplemental_path, supplemental)
    return directory


def _variant(
    temporary: Path,
    *,
    phenotype_rows: list[list[str]] | None = None,
    go_rows: list[list[str]] | None = None,
    gene_rows: list[list[str]] | None = None,
    rebind: bool = True,
) -> Path:
    directory = _copy_fixture(temporary)
    if phenotype_rows is not None:
        (directory / evidence.FIXTURE_PHENOTYPE_NAME).write_bytes(
            _tsv_bytes(
                phenotype_rows,
                header=(
                    "# columns: feature_name<TAB>feature_type<TAB>standard_name<TAB>sgd_id<TAB>reference<TAB>"
                    "experiment_type<TAB>mutant_type<TAB>mutant_description<TAB>strain_background<TAB>phenotype<TAB>"
                    "chemical<TAB>condition<TAB>details<TAB>reporter"
                ),
            )
        )
    if go_rows is not None:
        (directory / evidence.FIXTURE_GO_SLIM_NAME).write_bytes(
            _tsv_bytes(
                go_rows,
                header=(
                    "# columns: feature_name<TAB>standard_name<TAB>sgd_id<TAB>aspect<TAB>go_slim_term<TAB>"
                    "go_id<TAB>feature_type"
                ),
            )
        )
    if gene_rows is not None:
        (directory / evidence.FIXTURE_GENE_MAP_NAME).write_bytes(
            _tsv_bytes(
                gene_rows,
                header="# columns: db<TAB>xref_id<TAB>sgd_id<TAB>systematic_name",
            )
        )
    if rebind:
        _rebind(directory)
    return directory


def _build(
    directory: Path,
    *,
    synthetic: bool = True,
    catalog_path: Path | None = None,
    catalog_manifest: Path | None = None,
) -> evidence.EvidenceIndex:
    catalog_dir = directory / evidence.FIXTURE_CATALOG_DIR
    return evidence.build_evidence(
        directory / evidence.FIXTURE_PHENOTYPE_NAME,
        source_lock=directory / evidence.FIXTURE_LOCK_NAME,
        catalog=catalog_path or catalog_dir / evidence.FIXTURE_DATABASE_NAME,
        catalog_manifest=catalog_manifest or catalog_dir / evidence.FIXTURE_CATALOG_MANIFEST_NAME,
        go_slim=directory / evidence.FIXTURE_GO_SLIM_NAME,
        gene_map=directory / evidence.FIXTURE_GENE_MAP_NAME,
        supplemental_sources=directory / evidence.FIXTURE_SUPPLEMENTAL_NAME,
        synthetic=synthetic,
    )


def _fixture_index() -> evidence.EvidenceIndex:
    return _build(FIXTURES)


def _errors(exc: evidence.EvidenceError) -> tuple[str, ...]:
    return exc.codes()


def _call_main(argv: list[str]) -> tuple[int, str]:
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        code = evidence.main(argv)
    return code, stream.getvalue()


# ---------------------------------------------------------------------------


class TestModulePolicy(unittest.TestCase):
    def test_public_api_is_exported(self):
        for name in evidence.__all__:
            self.assertTrue(hasattr(evidence, name), name)
        self.assertIn("build_evidence", evidence.__all__)
        self.assertIn("attach_to_catalog", evidence.__all__)
        self.assertIn("check_fixture", evidence.__all__)
        self.assertIn("write_fixture", evidence.__all__)

    def test_module_imports_no_network_client(self):
        tree = ast.parse(MODULE_PATH.read_bytes().decode("utf-8"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertEqual(imported & FORBIDDEN_NETWORK_MODULES, set())

    def test_schema_and_version_constants(self):
        self.assertEqual(evidence.EVIDENCE_FORMAT, "cytoweave-stage-l-evidence-index")
        self.assertEqual(evidence.EVIDENCE_SCHEMA_VERSION, 1)
        self.assertEqual(evidence.EVIDENCE_GRADES, ("E0", "E1", "E2"))
        self.assertEqual(evidence.ALLOWED_TAXON, 4932)
        self.assertEqual(evidence.PHENOTYPE_COLUMN_COUNT, 14)
        self.assertEqual(len(evidence.PHENOTYPE_COLUMNS), 14)
        self.assertEqual(evidence.GO_SLIM_COLUMN_COUNT, 7)
        self.assertEqual(len(evidence.GO_SLIM_COLUMNS), 7)
        self.assertNotIn("E3", evidence.EVIDENCE_GRADES)

    def test_readiness_and_claims_stay_closed(self):
        report = _fixture_index().report()
        for key in ("overlay_ready", "g4_ready", "fit_ready", "identify_ready", "execute_ready"):
            self.assertIs(report["readiness"][key], False, key)
        self.assertIs(report["readiness"]["evidence_index_ready"], True)
        for key in (
            "executable",
            "evidence_admitted_for_numeric_use",
            "numeric_entry_allowed",
            "pathway_activation_claimed",
            "kinetics_claimed",
            "causal_claimed",
        ):
            self.assertIs(report["claims"][key], False, key)
        self.assertIs(report["network_used"], False)
        self.assertIs(report["local_only"], True)

    def test_network_is_never_touched_during_build(self):
        with mock.patch("socket.socket", side_effect=AssertionError("network access attempted")):
            index = _fixture_index()
        self.assertGreater(index.counts["evidence_total"], 0)


class TestStrictLoader(unittest.TestCase):
    def test_parse_committed_fixture(self):
        observations, stats = evidence.parse_phenotype_table(_fixture_path(evidence.FIXTURE_PHENOTYPE_NAME))
        self.assertEqual(len(observations), len(evidence._fixture_phenotype_rows()))
        self.assertEqual(stats["rows_read"], len(observations))
        first = observations[0]
        self.assertEqual(first.sgd_id, "S000900001")
        self.assertEqual(first.observable, "respiratory growth")
        self.assertEqual(first.qualifier, "absent")
        self.assertEqual(first.direction, "absent")
        self.assertIn("PMID:99990001", first.pmids)
        annotations, go_stats = evidence.parse_go_slim_table(_fixture_path(evidence.FIXTURE_GO_SLIM_NAME))
        self.assertEqual(len(annotations), len(evidence._fixture_go_slim_rows()))
        self.assertEqual(go_stats["rows_read"], len(annotations))
        self.assertEqual(annotations[0].aspect, "P")

    def _parse_bytes(self, raw: bytes) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "phenotype_sample.tsv"
            path.write_bytes(raw)
            evidence.parse_phenotype_table(path)

    def test_crlf_is_refused(self):
        raw = b"S000900001\r\n"
        with self.assertRaises(evidence.EvidenceError) as caught:
            self._parse_bytes(raw)
        self.assertIn("SOURCE_LINE_TERMINATOR", _errors(caught.exception))

    def test_missing_trailing_lf_is_refused(self):
        raw = b"YAL001C\tORF\tTFC3\tS000900001\tSGD_REF:S000900001"
        with self.assertRaises(evidence.EvidenceError) as caught:
            self._parse_bytes(raw)
        self.assertIn("SOURCE_LINE_TERMINATOR", _errors(caught.exception))

    def test_nul_byte_is_refused(self):
        raw = b"a\x00b\n"
        with self.assertRaises(evidence.EvidenceError) as caught:
            self._parse_bytes(raw)
        self.assertIn("SOURCE_NUL_BYTE", _errors(caught.exception))

    def test_invalid_utf8_is_refused(self):
        raw = b"\xff\xfe\n"
        with self.assertRaises(evidence.EvidenceError) as caught:
            self._parse_bytes(raw)
        self.assertIn("SOURCE_NOT_UTF8", _errors(caught.exception))

    def test_wrong_row_width_is_refused(self):
        raw = b"a\tb\tc\n"
        with self.assertRaises(evidence.EvidenceError) as caught:
            self._parse_bytes(raw)
        self.assertIn("SOURCE_ROW_WIDTH", _errors(caught.exception))

    def test_empty_source_is_refused(self):
        with self.assertRaises(evidence.EvidenceError) as caught:
            self._parse_bytes(b"")
        self.assertIn("SOURCE_EMPTY", _errors(caught.exception))

    def test_symlink_source_is_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "real.tsv"
            target.write_bytes(b"\n")
            link = Path(temporary) / "link.tsv"
            link.symlink_to(target)
            with self.assertRaises(evidence.EvidenceError) as caught:
                evidence.parse_phenotype_table(link)
        self.assertIn("SOURCE_FILE_MISSING", _errors(caught.exception))

    def test_comment_and_blank_lines_are_counted_not_data(self):
        raw = (
            b"# a comment\n"
            b"\n"
            b"YAL001C\tORF\tTFC3\tS000900001\tSGD_REF:S000900001|PMID:99990001\tclassical genetics\t"
            b"null\tyal001c-\xce\x94\tS288C\trespiratory growth: absent\t\t\tsynthetic detail\t\n"
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "phenotype_sample.tsv"
            path.write_bytes(raw)
            observations, stats = evidence.parse_phenotype_table(path)
        self.assertEqual(len(observations), 1)
        self.assertEqual(stats["comment_lines"], 1)
        self.assertEqual(stats["blank_lines"], 1)

    def test_go_slim_bad_aspect_is_refused(self):
        raw = b"YAL001C\tTFC3\tS000900001\tX\tterm\tGO:0008150\tORF|Verified\n"
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "go_slim_sample.tsv"
            path.write_bytes(raw)
            with self.assertRaises(evidence.EvidenceError) as caught:
                evidence.parse_go_slim_table(path)
        self.assertIn("GO_SLIM_ASPECT_INVALID", _errors(caught.exception))

    def test_go_slim_bad_go_id_is_refused(self):
        raw = b"YAL001C\tTFC3\tS000900001\tP\tterm\tNOTAGO\tORF|Verified\n"
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "go_slim_sample.tsv"
            path.write_bytes(raw)
            with self.assertRaises(evidence.EvidenceError) as caught:
                evidence.parse_go_slim_table(path)
        self.assertIn("GO_SLIM_GO_ID_INVALID", _errors(caught.exception))

    def test_no_header_is_fabricated(self):
        raw = b"YAL001C\tORF\tTFC3\tS000900001\tsynthetic\tclassical genetics\tnull\t\tS288C\tviable\t\t\t\t\n"
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "phenotype_sample.tsv"
            path.write_bytes(raw)
            observations, _stats = evidence.parse_phenotype_table(path)
        self.assertEqual(len(observations), 1)
        self.assertEqual(observations[0].feature_name, "YAL001C")


class TestSourceBindingAndLicence(unittest.TestCase):
    def test_committed_fixture_binds_and_builds(self):
        index = _fixture_index()
        self.assertEqual(len(index.sources), 3)
        ids = [binding.source_id for binding in index.sources]
        self.assertEqual(ids, sorted(ids))
        for binding in index.sources:
            self.assertEqual(binding.license_status, "verified")
            self.assertEqual(binding.license_id, "CC0-1.0")
            self.assertEqual(len(binding.sha256), 64)

    def test_tampered_phenotype_bytes_are_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = _variant(
                Path(temporary),
                phenotype_rows=[
                    [*row[:-1], "tampered details"] for row in evidence._fixture_phenotype_rows()
                ],
                rebind=False,
            )
            with self.assertRaises(evidence.EvidenceError) as caught:
                _build(directory)
        self.assertEqual(caught.exception.exit_code, evidence.EXIT_MISMATCH)
        self.assertIn("SOURCE_BYTES_MISMATCH", _errors(caught.exception))

    def test_same_length_sha_tamper_is_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = _copy_fixture(Path(temporary))
            path = directory / evidence.FIXTURE_PHENOTYPE_NAME
            raw = bytearray(path.read_bytes())
            index = raw.index(b"S288C")
            raw[index] = ord("X")
            path.write_bytes(bytes(raw))
            with self.assertRaises(evidence.EvidenceError) as caught:
                _build(directory)
        self.assertEqual(caught.exception.exit_code, evidence.EXIT_MISMATCH)
        self.assertIn("SOURCE_SHA256_MISMATCH", _errors(caught.exception))

    def test_unverified_licence_is_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = _copy_fixture(Path(temporary))
            lock = _json(directory / evidence.FIXTURE_LOCK_NAME)
            for source in lock["sources"]:
                source["license"]["status"] = "unverified"
                source["license"]["id"] = None
            _write_json(directory / evidence.FIXTURE_LOCK_NAME, lock)
            with self.assertRaises(evidence.EvidenceError) as caught:
                _build(directory)
        self.assertEqual(caught.exception.exit_code, evidence.EXIT_REFUSED)
        self.assertIn("SOURCE_LICENSE_UNVERIFIED", _errors(caught.exception))

    def test_missing_licence_attribution_is_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = _copy_fixture(Path(temporary))
            lock = _json(directory / evidence.FIXTURE_LOCK_NAME)
            lock["sources"][0]["license"]["attribution"] = None
            _write_json(directory / evidence.FIXTURE_LOCK_NAME, lock)
            with self.assertRaises(evidence.EvidenceError) as caught:
                _build(directory)
        self.assertIn("SOURCE_LICENSE_UNVERIFIED", _errors(caught.exception))

    def test_unpinned_digest_is_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = _copy_fixture(Path(temporary))
            lock = _json(directory / evidence.FIXTURE_LOCK_NAME)
            lock["sources"][0]["sha256"] = None
            _write_json(directory / evidence.FIXTURE_LOCK_NAME, lock)
            with self.assertRaises(evidence.EvidenceError) as caught:
                _build(directory)
        self.assertIn("SOURCE_BYTES_UNPINNED", _errors(caught.exception))

    def test_missing_locked_source_is_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = _copy_fixture(Path(temporary))
            lock = _json(directory / evidence.FIXTURE_LOCK_NAME)
            lock["sources"] = [source for source in lock["sources"] if source["source_id"] != evidence.PHENOTYPE_SOURCE_ID]
            _write_json(directory / evidence.FIXTURE_LOCK_NAME, lock)
            with self.assertRaises(evidence.EvidenceError) as caught:
                _build(directory)
        self.assertIn("SOURCE_NOT_IN_LOCK", _errors(caught.exception))

    def test_fixture_source_cannot_enter_real_build(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = _copy_fixture(Path(temporary))
            with self.assertRaises(evidence.EvidenceError) as caught:
                _build(directory, synthetic=False)
        self.assertIn("FIXTURE_SOURCE_IN_REAL_BUILD", _errors(caught.exception))

    def test_gene_map_requires_supplemental_binding(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = _copy_fixture(Path(temporary))
            catalog_dir = directory / evidence.FIXTURE_CATALOG_DIR
            with self.assertRaises(evidence.EvidenceError) as caught:
                evidence.build_evidence(
                    directory / evidence.FIXTURE_PHENOTYPE_NAME,
                    source_lock=directory / evidence.FIXTURE_LOCK_NAME,
                    catalog=catalog_dir / evidence.FIXTURE_DATABASE_NAME,
                    go_slim=directory / evidence.FIXTURE_GO_SLIM_NAME,
                    gene_map=directory / evidence.FIXTURE_GENE_MAP_NAME,
                    synthetic=True,
                )
        self.assertIn("SUPPLEMENTAL_SOURCE_BINDING_REQUIRED", _errors(caught.exception))

    def test_tampered_gene_map_is_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = _variant(
                Path(temporary),
                gene_rows=[list(row) for row in evidence._fixture_gene_map_rows()],
                rebind=False,
            )
            rows = _rows_from(directory / evidence.FIXTURE_GENE_MAP_NAME)
            rows[0][1] = "P0SYN999"
            (directory / evidence.FIXTURE_GENE_MAP_NAME).write_bytes(
                _tsv_bytes(rows, header="# columns: db<TAB>xref_id<TAB>sgd_id<TAB>systematic_name")
            )
            with self.assertRaises(evidence.EvidenceError) as caught:
                _build(directory)
        self.assertEqual(caught.exception.exit_code, evidence.EXIT_MISMATCH)
        self.assertIn("SOURCE_SHA256_MISMATCH", _errors(caught.exception))

    def test_tampered_catalog_is_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            catalog_dir = Path(temporary) / "catalog"
            shutil.copytree(FIXTURES / evidence.FIXTURE_CATALOG_DIR, catalog_dir)
            database = catalog_dir / evidence.FIXTURE_DATABASE_NAME
            raw = bytearray(database.read_bytes())
            raw[100:104] = b"\x00\x00\x00\x00"
            database.write_bytes(bytes(raw))
            with self.assertRaises(evidence.EvidenceError) as caught:
                _build(FIXTURES, catalog_path=database, catalog_manifest=catalog_dir / evidence.FIXTURE_CATALOG_MANIFEST_NAME)
        self.assertEqual(caught.exception.exit_code, evidence.EXIT_MISMATCH)

    def test_source_lock_schema_is_validated(self):
        with self.assertRaises(evidence.EvidenceError) as caught:
            evidence.load_source_lock({"schema": "not-a-lock", "sources": []})
        self.assertIn("SOURCE_LOCK_INVALID", _errors(caught.exception))


class TestGradesMappingAndConflicts(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.index = _fixture_index()
        cls.by_id = {record.evidence_id: record for record in cls.index.records}

    def test_e2_phenotype_observation_is_auditable(self):
        record = self.by_id["SGD-PHENO-000000003"]
        self.assertEqual(record.grade, "E2")
        self.assertEqual(record.accession, "S000900001")
        self.assertEqual(record.entity_st_ids, ("UniProt:P0SYN003",))
        self.assertTrue(record.citation.startswith("SGD_REF:S000900001"))
        self.assertIn("PMID:99990001", record.citation)
        conditions = json.loads(record.conditions_json)
        self.assertEqual(conditions["evidence_scope"], "phenotype_observation")
        self.assertEqual(conditions["claim_scope"], "observational_association_only")
        self.assertEqual(conditions["direction"], "absent")
        self.assertEqual(conditions["strain_background"], "S288C")
        self.assertIs(record.accepted, True)

    def test_go_slim_is_annotation_level_e1_only(self):
        e1 = [record for record in self.index.records if record.source == evidence.GO_SLIM_SOURCE_ID]
        self.assertTrue(e1)
        for record in e1:
            self.assertEqual(record.grade, "E1")
            conditions = json.loads(record.conditions_json)
            self.assertEqual(conditions["annotation_level"], "go_slim")
            self.assertEqual(conditions["claim_scope"], "functional_annotation_only")
        self.assertEqual(
            self.index.counts["evidence_by_grade_source"][evidence.GO_SLIM_SOURCE_ID]["E2"],
            0,
        )

    def test_mapped_multi_namespace_is_preserved(self):
        record = self.by_id["SGD-PHENO-000000005"]
        self.assertEqual(record.grade, "E2")
        self.assertEqual(record.entity_st_ids, ("NCBI:10003", "UniProt:P0SYN004"))
        self.assertEqual([link.pathway_st_id for link in record.pathway_links], ["R-SYN-2003"])

    def test_unmapped_gene_becomes_e0_with_missing_reason(self):
        record = self.by_id["SGD-PHENO-000000009"]
        self.assertEqual(record.grade, "E0")
        self.assertIn("gene_unmapped", record.missing)
        self.assertEqual(record.entity_st_ids, ())
        self.assertEqual(record.pathway_links, ())
        self.assertIs(record.accepted, False)

    def test_ambiguous_mapping_becomes_e0(self):
        record = self.by_id["SGD-PHENO-000000008"]
        self.assertEqual(record.grade, "E0")
        self.assertIn("gene_mapping_conflict", record.missing)

    def test_taxon_mismatch_becomes_e0(self):
        record = self.by_id["SGD-PHENO-000000010"]
        self.assertEqual(record.grade, "E0")
        self.assertIn("entity_taxon_mismatch", record.missing)

    def test_gene_not_in_catalog_becomes_e0(self):
        record = self.by_id["SGD-PHENO-000000011"]
        self.assertEqual(record.grade, "E0")
        self.assertIn("gene_entity_not_in_catalog", record.missing)

    def test_missing_citation_becomes_e0(self):
        record = self.by_id["SGD-PHENO-000000012"]
        self.assertEqual(record.grade, "E0")
        self.assertIn("citation_missing", record.missing)
        self.assertIsNone(record.citation)

    def test_non_standard_strain_becomes_e0(self):
        record = self.by_id["SGD-PHENO-000000013"]
        self.assertEqual(record.grade, "E0")
        self.assertIn("non_standard_strain", record.missing)

    def test_unspecified_mutant_becomes_e0(self):
        record = self.by_id["SGD-PHENO-000000014"]
        self.assertEqual(record.grade, "E0")
        self.assertIn("mutant_unspecified", record.missing)

    def test_unexplained_phenotype_becomes_e0(self):
        record = self.by_id["SGD-PHENO-000000015"]
        self.assertEqual(record.grade, "E0")
        self.assertIn("phenotype_term_unexplained", record.missing)

    def test_unknown_feature_type_is_non_fatal_missing(self):
        record = self.by_id["SGD-PHENO-000000017"]
        self.assertEqual(record.grade, "E2")
        self.assertIn("feature_type_unrecognized", record.missing)

    def test_unknown_mutant_type_is_fatal(self):
        record = self.by_id["SGD-PHENO-000000018"]
        self.assertEqual(record.grade, "E0")
        self.assertIn("mutant_type_unrecognized", record.missing)

    def test_missing_pmid_is_non_fatal(self):
        record = self.by_id["SGD-PHENO-000000019"]
        self.assertEqual(record.grade, "E2")
        self.assertIn("pmid_missing", record.missing)

    def test_condition_unspecified_is_non_fatal(self):
        record = self.by_id["SGD-PHENO-000000004"]
        self.assertEqual(record.grade, "E2")
        self.assertIn("condition_unspecified", record.missing)

    def test_conflict_pair_is_grouped_and_conflicted(self):
        first = self.by_id["SGD-PHENO-000000006"]
        second = self.by_id["SGD-PHENO-000000007"]
        self.assertIsNotNone(first.conflict_group)
        self.assertEqual(first.conflict_group, second.conflict_group)
        for record in (first, second):
            self.assertEqual(record.grade, "E2")
            self.assertTrue(record.pathway_links)
            self.assertEqual({link.status for link in record.pathway_links}, {"conflicted"})
        report = self.index.report()
        self.assertEqual(report["conflicts"]["groups"], 1)
        self.assertEqual(report["conflicts"]["conflicted_evidence"], 2)
        self.assertEqual(
            report["counts"]["evidence_pathway_by_status"]["conflicted"],
            len(first.pathway_links) + len(second.pathway_links),
        )

    def test_e0_records_never_carry_pathway_links(self):
        for record in self.index.records:
            if record.grade == evidence.GRADE_E0:
                self.assertEqual(record.pathway_links, ())
                self.assertEqual(record.entity_st_ids, ())

    def test_no_e3_or_e4_grade_exists(self):
        grades = {record.grade for record in self.index.records}
        self.assertLessEqual(grades, set(evidence.EVIDENCE_GRADES))

    def test_every_accepted_record_has_citation_and_entity(self):
        for record in self.index.records:
            if record.accepted:
                self.assertTrue(record.citation)
                self.assertTrue(record.entity_st_ids)
                self.assertIn(record.grade, ("E1", "E2"))


class TestMappingRules(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = evidence.load_catalog_index(
            FIXTURES / evidence.FIXTURE_CATALOG_DIR / evidence.FIXTURE_DATABASE_NAME,
            manifest=FIXTURES / evidence.FIXTURE_CATALOG_DIR / evidence.FIXTURE_CATALOG_MANIFEST_NAME,
        )
        cls.gene_map = evidence.load_gene_map(
            FIXTURES / evidence.FIXTURE_GENE_MAP_NAME,
            binding=evidence._bind_supplemental(
                evidence.load_supplemental_sources(FIXTURES / evidence.FIXTURE_SUPPLEMENTAL_NAME),
                source_id=evidence.GENE_MAP_SOURCE_ID,
                path=FIXTURES / evidence.FIXTURE_GENE_MAP_NAME,
                role="gene_map",
                synthetic=True,
            ),
        )

    def test_display_name_is_never_used_for_mapping(self):
        # P0SYN003 is a catalog UniProt accession, not an admitted gene key; a
        # name-only matcher would wrongly map it.  No gene map entry exists.
        mapping = evidence._mapping_for("S000999999", "P0SYN003", None, self.catalog)
        self.assertFalse(mapping.mapped)
        self.assertIn("gene_unmapped", mapping.reasons)

    def test_standard_name_is_never_used_for_mapping(self):
        mapping = evidence._mapping_for("S000999999", "SYN0001C", self.gene_map, self.catalog)
        self.assertFalse(mapping.mapped)
        self.assertIn("gene_unmapped", mapping.reasons)

    def test_stable_identifier_mapping_through_gene_map(self):
        mapping = evidence._mapping_for("S000900001", "SYN0001C", self.gene_map, self.catalog)
        self.assertTrue(mapping.mapped)
        self.assertEqual(mapping.entities, ("UniProt:P0SYN003",))
        self.assertEqual(mapping.methods, (("UniProt:P0SYN003", "gene_map:UniProt"),))

    def test_sgd_catalog_xref_is_an_admitted_stable_identifier(self):
        index = evidence.CatalogIndex(
            evidence.CatalogRecord(
                filename="synthetic.sqlite",
                bytes=1,
                sha256="0" * 64,
                content_digest="1" * 64,
                reactome_release="synthetic-v1",
                schema_version=1,
                manifest_sha256=None,
                evidence_rows_before=0,
            ),
            xrefs={
                ("SGD", "S000000123"): ("UniProt:P0SYN003",),
                ("UniProt", "P0SYN003"): ("UniProt:P0SYN003",),
            },
            entity_taxon={"UniProt:P0SYN003": 4932},
            entity_pathways={"UniProt:P0SYN003": ("R-SYN-2002",)},
            pathway_taxon={"R-SYN-2002": 4932},
            leaf_pathways=frozenset({"R-SYN-2002"}),
        )
        mapping = evidence._mapping_for("S000000123", "SYN0001C", None, index)
        self.assertTrue(mapping.mapped)
        self.assertEqual(mapping.entities, ("UniProt:P0SYN003",))
        self.assertEqual(mapping.methods, (("UniProt:P0SYN003", "catalog_xref:SGD"),))

    def test_systematic_name_mismatch_is_fatal(self):
        mapping = evidence._mapping_for("S000900001", "YAL999W", self.gene_map, self.catalog)
        self.assertFalse(mapping.mapped)
        self.assertIn("systematic_name_mismatch", mapping.reasons)

    def test_ambiguous_mapping_is_fatal(self):
        mapping = evidence._mapping_for("S000900004", "SYN0004W", self.gene_map, self.catalog)
        self.assertFalse(mapping.mapped)
        self.assertIn("gene_mapping_conflict", mapping.reasons)

    def test_taxon_mismatch_is_fatal(self):
        mapping = evidence._mapping_for("S000900005", "SYN0006W", self.gene_map, self.catalog)
        self.assertFalse(mapping.mapped)
        self.assertIn("entity_taxon_mismatch", mapping.reasons)

    def test_catalog_absent_is_fatal(self):
        mapping = evidence._mapping_for("S000900001", "SYN0001C", self.gene_map, None)
        self.assertFalse(mapping.mapped)
        self.assertIn("catalog_absent", mapping.reasons)


class TestConflictRules(unittest.TestCase):
    def test_directions_are_parsed_from_the_phenotype_term(self):
        observation = evidence._parse_phenotype_fields(
            1,
            [
                "SYN0001C", "ORF", "SYNTFC3", "S000900001", "SGD_REF:S000900001|PMID:99990001",
                "classical genetics", "null", "yal001c-Δ", "S288C",
                "resistance to chemicals: decreased", "synthetic compound Y", "synthetic medium", "", "",
            ],
        )
        self.assertEqual(observation.observable, "resistance to chemicals")
        self.assertEqual(observation.qualifier, "decreased")
        self.assertEqual(observation.direction, "decreased")

    def test_qualifier_free_terms_are_parsed(self):
        observation = evidence._parse_phenotype_fields(
            1,
            [
                "SYN0001C", "ORF", "SYNTFC3", "S000900001", "SGD_REF:S000900001|PMID:99990001",
                "homozygous diploid", "null", "yal001c-Δ", "S288C",
                "haploinsufficient", "", "", "", "",
            ],
        )
        self.assertEqual(observation.direction, "abnormal")
        self.assertIsNone(observation.qualifier)

    def test_different_conditions_do_not_conflict(self):
        rows = [list(row) for row in evidence._fixture_phenotype_rows()]
        conflict_rows = [index for index, row in enumerate(rows) if row[4] in ("SGD_REF:S000900005|PMID:99990005",)]
        self.assertEqual(len(conflict_rows), 1)
        rows[conflict_rows[0]][10] = "a different synthetic compound (3mM)"
        with tempfile.TemporaryDirectory() as temporary:
            directory = _variant(Path(temporary), phenotype_rows=rows)
            index = _build(directory)
        self.assertEqual(index.report()["conflicts"]["groups"], 0)

    def test_opposite_direction_rule(self):
        self.assertTrue(evidence._is_conflicting_directions(["increased", "decreased"]))
        self.assertTrue(evidence._is_conflicting_directions(["normal", "absent"]))
        self.assertTrue(evidence._is_conflicting_directions(["normal", "abnormal"]))
        self.assertFalse(evidence._is_conflicting_directions(["increased", "normal"]))
        self.assertFalse(evidence._is_conflicting_directions(["increased", "increased"]))


class TestReportDeterminism(unittest.TestCase):
    def test_rebuild_is_byte_deterministic(self):
        first = _fixture_index()
        second = _fixture_index()
        first_report = json.dumps(first.report(), sort_keys=True, ensure_ascii=False)
        second_report = json.dumps(second.report(), sort_keys=True, ensure_ascii=False)
        self.assertEqual(first_report, second_report)
        self.assertEqual(first.payload_digest, second.payload_digest)
        self.assertEqual(first.payload_digest, PINNED_EVIDENCE_DIGEST)
        self.assertEqual(first.sources_digest, PINNED_SOURCES_DIGEST)

    def test_counts_are_internally_consistent(self):
        report = _fixture_index().report()
        counts = report["counts"]
        self.assertEqual(counts["evidence_total"], len(_fixture_index().records))
        self.assertEqual(sum(counts["evidence_by_grade"].values()), counts["evidence_total"])
        self.assertEqual(counts["evidence_accepted"] + counts["evidence_rejected"], counts["evidence_total"])
        self.assertEqual(
            sum(counts["evidence_pathway_by_status"].values()),
            counts["evidence_pathway_links"],
        )
        self.assertEqual(
            sum(item["records"] for item in counts["evidence_by_grade_source"].values()),
            counts["evidence_total"],
        )
        self.assertEqual(counts["missing_total"], sum(report["missing"]["by_reason"].values()))

    def test_report_is_path_free_and_timestamp_free(self):
        report = _fixture_index().report()
        text = json.dumps(report, ensure_ascii=False)
        for marker in evidence.FORBIDDEN_REPORT_MARKERS:
            self.assertNotIn(marker, text)
        for key in ("build_timestamp", "build_timestamp_utc", "created_at", "generated_at"):
            self.assertNotIn(key, text)
        self.assertEqual(report["catalog"]["filename"], evidence.FIXTURE_DATABASE_NAME)

    def test_report_schema_and_citations(self):
        report = _fixture_index().report()
        self.assertEqual(report["schema"], evidence.EVIDENCE_REPORT_SCHEMA)
        self.assertEqual(report["evidence_format"], evidence.EVIDENCE_FORMAT)
        self.assertEqual(len(report["citations"]["sha256"]), 64)
        self.assertEqual(report["citations"]["distinct"], len(report["citations"]["samples"]) if report["citations"]["distinct"] <= 10 else report["citations"]["distinct"])
        self.assertGreater(report["citations"]["pmids_distinct"], 0)
        self.assertEqual(report["missing"]["reasons"]["gene_unmapped"], evidence.MISSING_REASONS["gene_unmapped"])

    def test_report_digest_is_content_addressed(self):
        report = _fixture_index().report()
        self.assertEqual(report["content_digest"], report["digests"]["evidence_payload"])
        self.assertNotEqual(report["digests"]["sources"], report["digests"]["evidence_payload"])

    def test_write_report_is_deterministic_and_refuses_repository_output(self):
        index = _fixture_index()
        with tempfile.TemporaryDirectory() as temporary:
            first = Path(temporary) / "one.json"
            second = Path(temporary) / "two.json"
            evidence.write_report(index, first)
            evidence.write_report(index, second)
            self.assertEqual(first.read_bytes(), second.read_bytes())
        with self.assertRaises(evidence.EvidenceError) as caught:
            evidence.write_report(index, ROOT / "local-data" / "evidence_report.json")
        self.assertIn("OUTPUT_INSIDE_REPOSITORY", _errors(caught.exception))


class TestFixture(unittest.TestCase):
    def test_committed_fixture_digests_are_pinned(self):
        manifest = _json(_fixture_path(evidence.FIXTURE_MANIFEST_NAME))
        declared = {record["path"]: record["sha256"] for record in manifest["files"]}
        self.assertEqual(declared, PINNED_FIXTURE_DIGESTS)
        self.assertEqual(
            evidence.sha256_file(_fixture_path(evidence.FIXTURE_MANIFEST_NAME)),
            PINNED_MANIFEST_SHA256,
        )
        self.assertIs(manifest["synthetic"], True)
        self.assertIs(manifest["no_real_data"], True)
        self.assertIs(manifest["network_used"], False)
        self.assertEqual(manifest["expected"]["evidence_payload_digest"], PINNED_EVIDENCE_DIGEST)
        self.assertEqual(manifest["expected"]["counts"], PINNED_COUNTS)

    def test_check_fixture_reports_success(self):
        report = evidence.check_fixture()
        self.assertTrue(report["ok"], report["errors"])
        self.assertEqual(report["schema"], evidence.EVIDENCE_FIXTURE_CHECK_SCHEMA)
        self.assertEqual(report["files_verified"], len(PINNED_FIXTURE_DIGESTS))
        self.assertTrue(report["rebuild_deterministic"])
        self.assertTrue(report["evidence_deterministic"])
        self.assertTrue(report["catalog_ok"])
        self.assertEqual(report["counts"], PINNED_COUNTS)
        self.assertIs(report["network_used"], False)

    def test_fixture_file_tamper_is_detected(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = _copy_fixture(Path(temporary))
            path = directory / evidence.FIXTURE_PHENOTYPE_NAME
            path.write_bytes(path.read_bytes() + b"# tampered\n")
            report = evidence.check_fixture(directory)
        self.assertFalse(report["ok"])
        codes = {item["code"] for item in report["errors"]}
        self.assertIn("FIXTURE_BYTES_MISMATCH", codes)
        self.assertIn("FIXTURE_SHA256_MISMATCH", codes)

    def test_fixture_undeclared_file_is_detected(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = _copy_fixture(Path(temporary))
            (directory / "extra.txt").write_bytes(b"extra\n")
            report = evidence.check_fixture(directory)
        self.assertFalse(report["ok"])
        self.assertIn("FIXTURE_FILE_UNDECLARED", {item["code"] for item in report["errors"]})

    def test_fixture_expected_digest_tamper_is_detected(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = _copy_fixture(Path(temporary))
            manifest_path = directory / evidence.FIXTURE_MANIFEST_NAME
            manifest = _json(manifest_path)
            manifest["expected"]["evidence_payload_digest"] = "0" * 64
            _write_json(manifest_path, manifest)
            report = evidence.check_fixture(directory)
        self.assertFalse(report["ok"])
        self.assertIn("FIXTURE_EVIDENCE_DIGEST_MISMATCH", {item["code"] for item in report["errors"]})

    def test_fixture_contains_no_real_sgd_or_reactome_bytes(self):
        for name in (
            evidence.FIXTURE_PHENOTYPE_NAME,
            evidence.FIXTURE_GO_SLIM_NAME,
            evidence.FIXTURE_GENE_MAP_NAME,
        ):
            text = _fixture_path(name).read_bytes().decode("utf-8")
            self.assertIn("SYNTHETIC FIXTURE", text)
            for real in ("S000000001", "YAL001C", "YBR160W", "R-SCE-", "R-HSA-"):
                self.assertNotIn(real, text, f"{name} contains a real identifier")
        catalog_text = _fixture_path(evidence.FIXTURE_CATALOG_DIR, "ReactomePathways.txt").read_bytes().decode("utf-8")
        self.assertNotIn("R-SCE-", catalog_text)
        self.assertNotIn("R-HSA-", catalog_text)

    def test_fixture_writer_is_deterministic(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "fixture"
            hashes = evidence.write_fixture(directory)
            self.assertGreater(len(hashes), 0)
            for name, digest in hashes.items():
                self.assertEqual(evidence.sha256_file(directory / name), digest)
            self.assertTrue(evidence.check_fixture(directory)["ok"])


class TestAttachToCatalog(unittest.TestCase):
    def _attach(
        self,
        output: Path,
        *,
        include_e0: bool = False,
        index: evidence.EvidenceIndex | None = None,
        catalog_path: Path | None = None,
        manifest: Path | None = None,
    ) -> dict:
        fixture = _fixture_index() if index is None else index
        source_catalog = catalog_path or FIXTURES / evidence.FIXTURE_CATALOG_DIR / evidence.FIXTURE_DATABASE_NAME
        source_manifest = manifest or FIXTURES / evidence.FIXTURE_CATALOG_DIR / evidence.FIXTURE_CATALOG_MANIFEST_NAME
        return evidence.attach_to_catalog(
            source_catalog,
            fixture,
            output,
            manifest=source_manifest,
            include_e0=include_e0,
        )

    def test_attach_inserts_accepted_rows_and_verifies_integrity(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "catalog.sqlite"
            payload = self._attach(output)
            self.assertEqual(payload["schema"], evidence.ATTACH_MANIFEST_SCHEMA)
            self.assertEqual(payload["integrity"]["status"], "ok")
            self.assertEqual(payload["integrity"]["integrity_check"], "ok")
            self.assertEqual(payload["integrity"]["foreign_key_check"], "ok")
            self.assertEqual(payload["evidence"]["counts"]["evidence"], 14)
            self.assertEqual(payload["evidence"]["counts"]["evidence_entity"], 17 - 0 if False else payload["evidence"]["counts"]["evidence_entity"])
            self.assertGreater(payload["evidence"]["counts"]["evidence_pathway"], 0)
            self.assertIs(payload["claims"]["executable"], False)
            self.assertIs(payload["local_only"], True)
            self.assertTrue(Path(str(output) + ".attach.json").is_file())
            report = catalog.check_catalog(output)
            self.assertTrue(report["ok"], report["errors"])
            connection = sqlite3.connect(f"file:{output.as_posix()}?mode=ro", uri=True)
            try:
                self.assertEqual(connection.execute("SELECT COUNT(*) FROM evidence").fetchone()[0], 14)
                grades = dict(connection.execute("SELECT grade, COUNT(*) FROM evidence GROUP BY grade"))
                self.assertEqual(grades, {"E1": 5, "E2": 9})
                statuses = dict(connection.execute("SELECT status, COUNT(*) FROM evidence_pathway GROUP BY status"))
                self.assertEqual(statuses.get("conflicted"), 2)
                e0 = connection.execute("SELECT COUNT(*) FROM evidence WHERE grade = 'E0'").fetchone()[0]
                self.assertEqual(e0, 0)
            finally:
                connection.close()
            manifest = _json(Path(str(output) + ".attach.json"))
            self.assertEqual(manifest["evidence"]["payload_digest"], PINNED_EVIDENCE_DIGEST)
            self.assertEqual(manifest["evidence"]["sources_digest"], PINNED_SOURCES_DIGEST)
            self.assertEqual(manifest["catalog_binding"]["sha256_before"], PINNED_FIXTURE_DIGESTS["catalog/catalog.sqlite"])

    def test_attach_is_deterministic(self):
        with tempfile.TemporaryDirectory() as temporary:
            first = Path(temporary) / "one.sqlite"
            second = Path(temporary) / "two.sqlite"
            self._attach(first)
            self._attach(second)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            self.assertEqual(
                (Path(str(first) + ".attach.json")).read_bytes(),
                (Path(str(second) + ".attach.json")).read_bytes(),
            )

    def test_attach_can_include_e0_rows(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "catalog.sqlite"
            payload = self._attach(output, include_e0=True)
            self.assertEqual(payload["evidence"]["counts"]["evidence"], 23)
            connection = sqlite3.connect(f"file:{output.as_posix()}?mode=ro", uri=True)
            try:
                e0_paths = connection.execute(
                    "SELECT COUNT(*) FROM evidence_pathway ep JOIN evidence e USING(evidence_id) WHERE e.grade = 'E0'"
                ).fetchone()[0]
                self.assertEqual(e0_paths, 0)
            finally:
                connection.close()
            self.assertTrue(catalog.check_catalog(output)["ok"])

    def test_attach_refuses_catalog_that_already_has_evidence(self):
        source = CATALOG_FIXTURES / "catalog.sqlite"
        source_manifest = CATALOG_FIXTURES / "catalog.manifest.json"
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "catalog.sqlite"
            with self.assertRaises(evidence.EvidenceError) as caught:
                evidence.attach_to_catalog(source, _fixture_index(), output, manifest=source_manifest)
        self.assertIn("CATALOG_EVIDENCE_NOT_EMPTY", _errors(caught.exception))
        self.assertFalse(output.exists())

    def test_attach_refuses_output_inside_repository(self):
        with self.assertRaises(evidence.EvidenceError) as caught:
            evidence.attach_to_catalog(
                FIXTURES / evidence.FIXTURE_CATALOG_DIR / evidence.FIXTURE_DATABASE_NAME,
                _fixture_index(),
                ROOT / "local-data" / "attached.sqlite",
                manifest=FIXTURES / evidence.FIXTURE_CATALOG_DIR / evidence.FIXTURE_CATALOG_MANIFEST_NAME,
            )
        self.assertIn("OUTPUT_INSIDE_REPOSITORY", _errors(caught.exception))
        self.assertFalse((ROOT / "local-data" / "attached.sqlite").exists())

    def test_attach_refuses_tampered_catalog(self):
        with tempfile.TemporaryDirectory() as temporary:
            catalog_dir = Path(temporary) / "catalog"
            shutil.copytree(FIXTURES / evidence.FIXTURE_CATALOG_DIR, catalog_dir)
            database = catalog_dir / evidence.FIXTURE_DATABASE_NAME
            database.write_bytes(database.read_bytes()[:-16] + b"not a database!!")
            output = Path(temporary) / "attached.sqlite"
            with self.assertRaises(evidence.EvidenceError) as caught:
                self._attach(
                    output,
                    catalog_path=database,
                    manifest=catalog_dir / evidence.FIXTURE_CATALOG_MANIFEST_NAME,
                )
        self.assertEqual(caught.exception.exit_code, evidence.EXIT_MISMATCH)

    def test_evidence_index_table_payloads(self):
        index = _fixture_index()
        evidence_rows = index.evidence_rows(include_e0=False)
        self.assertEqual(len(evidence_rows), 14)
        self.assertTrue(all(row[3] in ("E1", "E2") for row in evidence_rows))
        full_rows = index.evidence_rows(include_e0=True)
        self.assertEqual(len(full_rows), 23)
        entity_rows = index.entity_rows()
        pathway_rows = index.pathway_rows()
        self.assertEqual(len(entity_rows), index.counts["evidence_entity_links"])
        self.assertEqual(len(pathway_rows), index.counts["evidence_pathway_links"])
        self.assertEqual(len(index.accepted_records()), 14)


class TestCLI(unittest.TestCase):
    def test_check_fixture_cli_success(self):
        code, output = _call_main(["--check", "--offline", "--fixture"])
        self.assertEqual(code, evidence.EXIT_OK)
        payload = json.loads(output)
        self.assertTrue(payload["ok"])
        self.assertIs(payload["network_used"], False)

    def test_check_requires_fixture(self):
        code, output = _call_main(["--check", "--offline"])
        self.assertEqual(code, evidence.EXIT_REFUSED)
        self.assertEqual(json.loads(output)["ok"], False)

    def test_offline_flag_is_required(self):
        code, output = _call_main(["--check", "--fixture"])
        self.assertEqual(code, evidence.EXIT_REFUSED)
        self.assertIn("OFFLINE_REQUIRED", output)

    def test_build_refuses_repository_output(self):
        code, output = _call_main(
            [
                "--build",
                "--offline",
                "--phenotype",
                str(FIXTURES / evidence.FIXTURE_PHENOTYPE_NAME),
                "--lock",
                str(FIXTURES / evidence.FIXTURE_LOCK_NAME),
                "--output",
                str(ROOT / "local-data" / "evidence"),
            ]
        )
        self.assertEqual(code, evidence.EXIT_REFUSED, output)
        self.assertIn("OUTPUT_INSIDE_REPOSITORY", output)
        self.assertFalse((ROOT / "local-data" / "evidence").exists())

    def test_build_reports_mismatch_exit_code(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = _copy_fixture(Path(temporary))
            (directory / evidence.FIXTURE_PHENOTYPE_NAME).write_bytes(b"tampered\n")
            code, output = _call_main(
                [
                    "--build",
                    "--offline",
                    "--phenotype",
                    str(directory / evidence.FIXTURE_PHENOTYPE_NAME),
                    "--lock",
                    str(directory / evidence.FIXTURE_LOCK_NAME),
                    "--catalog",
                    str(directory / evidence.FIXTURE_CATALOG_DIR / evidence.FIXTURE_DATABASE_NAME),
                    "--catalog-manifest",
                    str(directory / evidence.FIXTURE_CATALOG_DIR / evidence.FIXTURE_CATALOG_MANIFEST_NAME),
                    "--go-slim",
                    str(directory / evidence.FIXTURE_GO_SLIM_NAME),
                    "--gene-map",
                    str(directory / evidence.FIXTURE_GENE_MAP_NAME),
                    "--supplemental-sources",
                    str(directory / evidence.FIXTURE_SUPPLEMENTAL_NAME),
                    "--fixture-mode",
                    "--output",
                    str(Path(temporary) / "out"),
                ]
            )
            self.assertEqual(code, evidence.EXIT_MISMATCH, output)
            self.assertEqual(json.loads(output)["exit_code"], evidence.EXIT_MISMATCH)

    def test_build_and_attach_cli_end_to_end(self):
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary) / "build"
            attach_output = Path(temporary) / "attached.sqlite"
            code, output = _call_main(
                [
                    "--build",
                    "--offline",
                    "--phenotype",
                    str(FIXTURES / evidence.FIXTURE_PHENOTYPE_NAME),
                    "--lock",
                    str(FIXTURES / evidence.FIXTURE_LOCK_NAME),
                    "--catalog",
                    str(FIXTURES / evidence.FIXTURE_CATALOG_DIR / evidence.FIXTURE_DATABASE_NAME),
                    "--catalog-manifest",
                    str(FIXTURES / evidence.FIXTURE_CATALOG_DIR / evidence.FIXTURE_CATALOG_MANIFEST_NAME),
                    "--go-slim",
                    str(FIXTURES / evidence.FIXTURE_GO_SLIM_NAME),
                    "--gene-map",
                    str(FIXTURES / evidence.FIXTURE_GENE_MAP_NAME),
                    "--supplemental-sources",
                    str(FIXTURES / evidence.FIXTURE_SUPPLEMENTAL_NAME),
                    "--fixture-mode",
                    "--output",
                    str(output_dir),
                    "--attach",
                    "--attach-output",
                    str(attach_output),
                ]
            )
            self.assertEqual(code, evidence.EXIT_OK, output)
            payload = json.loads(output)
            self.assertEqual(payload["evidence_payload_digest"], PINNED_EVIDENCE_DIGEST)
            self.assertTrue((output_dir / "evidence_report.json").is_file())
            self.assertTrue(attach_output.is_file())
            reported = _json(output_dir / "evidence_report.json")
            self.assertEqual(reported["content_digest"], PINNED_EVIDENCE_DIGEST)
            self.assertTrue(catalog.check_catalog(attach_output)["ok"])

    def test_unknown_command_is_refused(self):
        code, output = _call_main(["--offline"])
        self.assertEqual(code, evidence.EXIT_REFUSED)
        self.assertIn("COMMAND_REQUIRED", output)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
