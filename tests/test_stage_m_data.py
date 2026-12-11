"""Stage M-2 multi-omics loading, alignment, views and split tests.

The tests pin the properties Stage M-2 must guarantee from
``docs/design/stage-m-cell-state-multiomics.md`` §2/§3/§4/§6:

* the committed synthetic fixture is self-authored deterministic CC0 data with
  pinned member bytes, declared counts and a content digest; it contains no
  RPPA/protein member and no network provenance;
* the loader verifies the fixture manifest (closed member set, byte counts,
  SHA-256, rows/columns) before parsing, rejects unknown cell lines, duplicate
  primary keys, malformed identifiers, non-finite numbers and unit drift, and
  parses ``NA`` to missing without ever zero-filling;
* the pre-registered claims document is frozen and validated, including the
  deliberate ``UNADJUDICATED`` (unmapped) ALK-fusion claim and the
  tissue-confounder negative control;
* coverage/missingness reporting is deterministic and consistent with the
  tables, with mutation absence declared as ``not_called_mutated`` rather than a
  missing fill;
* the design §4 views have the declared shapes, the mutation view is the frozen
  hotspot matrix, the combined view is the column-wise concatenation and the
  RNA top-variable selection is computed on the **declared training cell lines
  only** (holdout variance cannot change it);
* train/holdout and K-fold splits are grouped by cell line (all drugs of one
  line stay on one side), stratified by tissue where possible, deterministic for
  a fixed seed and verified by a leakage checker;
* the optional local real-data path requires a lock with per-member SHA-256,
  a license acknowledgement, an outside-repository path and no RPPA/network
  declaration;
* no module path opens a network connection and no model is fitted here.

All negative cases operate on throw-away copies; the committed fixture bytes
are never modified.  Two tests use the module's private table assemblers only
to re-sync a modified throw-away manifest so that a successful load can be
asserted without weakening the committed pins.
"""

from __future__ import annotations

import ast
import hashlib
import json
from dataclasses import replace
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np

from cytoweave.errors import ContractError
import cytoweave.stage_m_data as stage_m


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "stage_m_data"
MODULE_PATH = ROOT / "src" / "cytoweave" / "stage_m_data.py"

#: Pinned byte digests of the committed self-authored fixture.  A deliberate
#: regeneration must update these pins in the same change; silent drift fails.
PINNED_DIGESTS = {
    "README.md": "68f0b1a746ef79ba4f67cf643574f41a98229c6e2845638005579c527b92275c",
    "cell_lines.tsv": "8355755146b4d9aa94532fb861a2773308bcfc9f08cb3f88ace5a349c0866f70",
    "claims.json": "9784e6f91420c6f118d950572ebe9e809f17000435101da8429642200dad08bc",
    "cn.tsv": "22fe9ccf4be2cb826bed160547cf8c2881ef63e6d6909afa8a5cf3014f3af74a",
    "drug_response.tsv": "8844060dcc71e8d0cca2aace4ac5ec4bd662ab68dfdcb3373ecfc86ba5f55edd",
    "manifest.json": "577bd75d206ec065a6a2064b3ef3b4e2c5c7bc3af4727497d32601ac9154c7d4",
    "mutations.tsv": "a96b919532463c5a6813dc4e8c0bc7172ee7e6678771ebb6fc018860c67a18ef",
    "rna.tsv": "f51d6e4ef6e6de03d14a49c26a1179ad3d4191ddab2a47a624cd199dc332e1b8",
}

#: Pinned declared counts of the committed fixture.
PINNED_COUNTS = {
    "cell_lines": 24,
    "claims": 7,
    "claims_mapped": 6,
    "claims_unmapped": 1,
    "cn_cells": 480,
    "cn_genes": 20,
    "cn_missing": 17,
    "cn_rows": 480,
    "drug_response_missing": 10,
    "drug_response_rows": 144,
    "drugs": 6,
    "genes_rna": 34,
    "hotspot_genes": 9,
    "hotspot_rows": 26,
    "lineages": 7,
    "mutation_rows": 32,
    "non_hotspot_rows": 6,
    "rna_cells": 816,
    "rna_missing": 13,
    "tissues": 6,
}

#: Pinned parsed-content digest of the committed fixture tables and claims.
CONTENT_DIGEST = "832b02722d24c876d327b173061ab652a7fe488b5b4741a4ab272639a9ee194e"

#: PMIDs taken from design §3; the fixture must not invent citations.
DESIGN_PMIDS = {"21639808", "15118073", "11248153", "23714689", "20979469"}

FORBIDDEN_NETWORK_MODULES = frozenset(
    {"socket", "urllib", "http", "requests", "ftplib", "smtplib", "ssl", "aiohttp", "httpx"}
)
FORBIDDEN_FIT_PREFIXES = ("fit", "predict", "train", "calibrate")


# ---------------------------------------------------------------------------
# Helpers over throw-away fixture copies


def _sha256(raw: bytes) -> str:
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


def _build_from_tables(root: Path) -> stage_m.MultiOmicsDataset:
    """Assemble a dataset from table files without manifest verification.

    Used only to re-sync a *throw-away* manifest after a deliberate edit so the
    test can assert a successful load; never used against the committed fixture.
    """

    cell_lines, rna, mutations, cn, drug_response, claims = stage_m._load_tables(
        root, response_unit=stage_m.RESPONSE_UNIT
    )
    return stage_m._build_dataset(
        fixture_id=stage_m.FIXTURE_ID,
        version=stage_m.FIXTURE_VERSION,
        source_kind="synthetic",
        cell_lines=cell_lines,
        rna=rna,
        mutations=mutations,
        cn=cn,
        drug_response=drug_response,
        claims=claims,
        response_unit=stage_m.RESPONSE_UNIT,
        response_direction=stage_m.RESPONSE_DIRECTION,
        license_id=stage_m.FIXTURE_LICENSE_ID,
        license_uri=stage_m.FIXTURE_LICENSE_URI,
        attribution=stage_m.FIXTURE_ATTRIBUTION,
    )


def _update_manifest_member(root: Path, name: str, raw: bytes) -> None:
    manifest = _read_json(root / "manifest.json")
    matched = False
    for member in manifest["files"]:
        if member["path"] != name:
            continue
        matched = True
        member["bytes"] = len(raw)
        member["sha256"] = _sha256(raw)
        if name.endswith(".tsv"):
            lines = raw.decode("utf-8").rstrip("\n").split("\n")
            member["rows"] = len(lines) - 1
            member["columns"] = lines[0].split("\t")
        elif name == "claims.json":
            member["rows"] = len(json.loads(raw)["claims"])
    if not matched:
        raise AssertionError(f"undeclared member {name}")
    _write_json(root / "manifest.json", manifest)


def _resync_manifest(root: Path) -> stage_m.MultiOmicsDataset:
    dataset = _build_from_tables(root)
    manifest = _read_json(root / "manifest.json")
    manifest["counts"] = stage_m._dataset_counts(dataset)
    manifest["content_digest"] = dataset.content_digest
    _write_json(root / "manifest.json", manifest)
    return dataset


def _rewrite_member(root: Path, name: str, transform) -> None:
    path = root / name
    raw = transform(path.read_bytes())
    path.write_bytes(raw)
    _update_manifest_member(root, name, raw)


def _rewrite_tsv(root: Path, name: str, mutate) -> None:
    def transform(raw: bytes) -> bytes:
        lines = raw.decode("utf-8").rstrip("\n").split("\n")
        header = lines[0].split("\t")
        rows = [line.split("\t") for line in lines[1:]]
        rows = mutate(header, rows)
        return ("\n".join(["\t".join(header), *("\t".join(row) for row in rows)]) + "\n").encode(
            "utf-8"
        )

    _rewrite_member(root, name, transform)


def _rewrite_json(root: Path, name: str, mutate) -> None:
    def transform(raw: bytes) -> bytes:
        payload = json.loads(raw)
        payload = mutate(payload)
        return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")

    _rewrite_member(root, name, transform)


def _dataset_with_rna(dataset: stage_m.MultiOmicsDataset, mutate) -> stage_m.MultiOmicsDataset:
    values = dataset.rna.values.copy()
    mutate(values)
    rna = stage_m.ExpressionMatrix(
        genes=dataset.rna.genes, model_ids=dataset.rna.model_ids, values=values
    )
    return replace(dataset, rna=rna, content_digest="")


def _dataset_without_line(
    dataset: stage_m.MultiOmicsDataset, model_id: str
) -> stage_m.MultiOmicsDataset:
    """Drop one cell line from every view (used for grouping edge cases)."""

    keep = tuple(item for item in dataset.cell_line_ids if item != model_id)
    positions = [dataset.cell_line_ids.index(item) for item in keep]
    rna = stage_m.ExpressionMatrix(
        genes=dataset.rna.genes,
        model_ids=keep,
        values=dataset.rna.values[:, positions],
    )
    mutations = tuple(record for record in dataset.mutations if record.cell_line != model_id)
    cn = tuple(record for record in dataset.cn if record.cell_line != model_id)
    response = tuple(
        record for record in dataset.drug_response if record.cell_line != model_id
    )
    claims = dataset.claims
    return stage_m._build_dataset(
        fixture_id=dataset.fixture_id,
        version=dataset.version,
        source_kind=dataset.source_kind,
        cell_lines=tuple(
            profile for profile in dataset.cell_lines if profile.model_id != model_id
        ),
        rna=rna,
        mutations=mutations,
        cn=cn,
        drug_response=response,
        claims=claims,
        response_unit=dataset.response_unit,
        response_direction=dataset.response_direction,
        license_id=dataset.license_id,
        license_uri=dataset.license_uri,
        attribution=dataset.attribution,
    )


class FixtureCase(unittest.TestCase):
    """Base class providing a temporary directory and fixture copies."""

    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory(prefix="stage-m-2-")
        self.addCleanup(self._temporary.cleanup)
        self.tmp = Path(self._temporary.name)
        self._counter = 0

    def copy_fixture(self, name: str | None = None) -> Path:
        self._counter += 1
        target = self.tmp / (name or f"fixture-{self._counter}")
        shutil.copytree(FIXTURES, target)
        return target


# ---------------------------------------------------------------------------
# Committed fixture


class FixtureManifestTests(FixtureCase):
    def test_member_bytes_match_pinned_digests(self) -> None:
        actual = {
            path.name: _sha256(path.read_bytes()) for path in FIXTURES.iterdir()
        }
        self.assertEqual(actual, PINNED_DIGESTS)

    def test_manifest_declares_exact_member_set(self) -> None:
        manifest = _read_json(FIXTURES / "manifest.json")
        self.assertEqual(manifest["schema"], stage_m.FIXTURE_SCHEMA)
        self.assertEqual(manifest["fixture_id"], stage_m.FIXTURE_ID)
        self.assertEqual(manifest["fixture_version"], stage_m.FIXTURE_VERSION)
        declared = {member["path"] for member in manifest["files"]}
        self.assertEqual(
            declared,
            {
                "cell_lines.tsv",
                "rna.tsv",
                "mutations.tsv",
                "cn.tsv",
                "drug_response.tsv",
                "claims.json",
                "README.md",
            },
        )
        for member in manifest["files"]:
            raw = (FIXTURES / member["path"]).read_bytes()
            self.assertEqual(member["bytes"], len(raw))
            self.assertEqual(member["sha256"], _sha256(raw))

    def test_manifest_counts_and_content_digest_are_pinned(self) -> None:
        manifest = _read_json(FIXTURES / "manifest.json")
        self.assertEqual(manifest["counts"], PINNED_COUNTS)
        self.assertEqual(manifest["content_digest"], CONTENT_DIGEST)
        self.assertEqual(_read_json(FIXTURES / "claims.json")["schema"], stage_m.CLAIMS_SCHEMA)

    def test_fixture_is_self_authored_cc0_offline(self) -> None:
        manifest = _read_json(FIXTURES / "manifest.json")
        self.assertEqual(manifest["license"], "CC0-1.0")
        self.assertEqual(manifest["license_uri"], stage_m.FIXTURE_LICENSE_URI)
        self.assertIs(manifest["real_data"], False)
        self.assertIs(manifest["network_used"], False)
        self.assertIs(manifest["rppa_included"], False)
        self.assertEqual(manifest["data_provenance"], "self_authored_deterministic_synthetic")
        self.assertEqual(manifest["semantics"]["missing_token"], "NA")
        self.assertIs(manifest["semantics"]["zero_fill"], False)
        self.assertEqual(
            manifest["semantics"]["mutation_absence"], stage_m.MUTATION_ABSENCE_SEMANTICS
        )

    def test_fixture_contains_no_rppa_member(self) -> None:
        for path in FIXTURES.iterdir():
            lowered = path.name.lower()
            self.assertNotIn("rppa", lowered)
            self.assertNotIn("protein", lowered)

    def test_claims_document_is_frozen_preregistration(self) -> None:
        claims = stage_m._parse_claims(FIXTURES / "claims.json", "claims.json")
        self.assertEqual(len(claims), 7)
        ids = [claim.claim_id for claim in claims]
        self.assertEqual(ids, [f"M-C{index:02d}" for index in range(1, 8)])
        unmapped = [claim for claim in claims if not claim.mapped]
        self.assertEqual([claim.claim_id for claim in unmapped], ["M-C06"])
        self.assertTrue(unmapped[0].mapping_note)
        confounder = [claim for claim in claims if claim.role == "confounder"]
        self.assertEqual([claim.claim_id for claim in confounder], ["M-C07"])
        self.assertEqual(confounder[0].expected_direction, "non_specific")
        self.assertIsNone(confounder[0].biomarker_gene)
        self.assertEqual(confounder[0].data_view, "tissue_baseline")

    def test_claim_pmids_come_only_from_design(self) -> None:
        claims = stage_m._parse_claims(FIXTURES / "claims.json", "claims.json")
        cited = {claim.pmid for claim in claims if claim.pmid is not None}
        self.assertEqual(cited, DESIGN_PMIDS)
        for claim in claims:
            if claim.evidence_status != "cited":
                self.assertIsNone(claim.pmid)

    def test_fixture_has_no_undeclared_members(self) -> None:
        manifest = _read_json(FIXTURES / "manifest.json")
        declared = {member["path"] for member in manifest["files"]} | {"manifest.json"}
        self.assertEqual({path.name for path in FIXTURES.iterdir()}, declared)


# ---------------------------------------------------------------------------
# Loader, schema and value validation


class LoaderTests(FixtureCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset = stage_m.load_dataset()

    def _load(self, root: Path) -> stage_m.MultiOmicsDataset:
        return stage_m.load_dataset(root)

    def test_load_returns_expected_identity(self) -> None:
        dataset = self.dataset
        self.assertEqual(dataset.source_kind, "synthetic")
        self.assertEqual(dataset.fixture_id, stage_m.FIXTURE_ID)
        self.assertEqual(dataset.version, stage_m.FIXTURE_VERSION)
        self.assertEqual(dataset.license_id, "CC0-1.0")
        self.assertIs(dataset.network_access, False)
        self.assertIs(dataset.rppa_included, False)
        self.assertEqual(dataset.response_unit, stage_m.RESPONSE_UNIT)
        self.assertEqual(dataset.response_direction, stage_m.RESPONSE_DIRECTION)

    def test_load_is_deterministic(self) -> None:
        again = stage_m.load_dataset()
        self.assertEqual(again.content_digest, CONTENT_DIGEST)
        self.assertEqual(again.to_dict(), self.dataset.to_dict())
        self.assertEqual(again.fixture_manifest_digest, self.dataset.fixture_manifest_digest)

    def test_cell_lines_are_sorted_and_unique(self) -> None:
        ids = self.dataset.cell_line_ids
        self.assertEqual(ids, tuple(sorted(ids)))
        self.assertEqual(len(set(ids)), len(ids))
        self.assertEqual(len({profile.ach for profile in self.dataset.cell_lines}), len(ids))
        self.assertEqual(len(self.dataset.tissues), 6)

    def test_rna_matrix_shape_and_alignment(self) -> None:
        rna = self.dataset.rna
        self.assertEqual(rna.values.shape, (34, 24))
        self.assertEqual(rna.genes, tuple(sorted(rna.genes)))
        self.assertEqual(rna.model_ids, self.dataset.cell_line_ids)

    def test_missing_tokens_become_nan_not_zero(self) -> None:
        raw = (FIXTURES / "rna.tsv").read_text(encoding="utf-8").rstrip("\n").split("\n")
        header = raw[0].split("\t")
        expected_missing = 0
        for line in raw[1:]:
            cells = line.split("\t")
            gene = cells[0]
            for column, token in enumerate(cells[1:], start=1):
                if token != "NA":
                    continue
                expected_missing += 1
                row = self.dataset.rna.genes.index(gene)
                cell = self.dataset.rna.values[row, column - 1]
                self.assertTrue(np.isnan(cell), (gene, header[column]))
        self.assertEqual(expected_missing, PINNED_COUNTS["rna_missing"])
        self.assertEqual(self.dataset.rna.missing_count, PINNED_COUNTS["rna_missing"])
        self.assertEqual(int((self.dataset.rna.values == 0.0).sum()), 0)

    def test_zero_value_is_preserved_not_missing(self) -> None:
        root = self.copy_fixture()

        def mutate(header: list[str], rows: list[list[str]]) -> list[list[str]]:
            for row in rows:
                for index in range(1, len(row)):
                    if row[index] == "NA":
                        row[index] = "0.000000"
                        return rows
            raise AssertionError("fixture has no NA cell")

        _rewrite_tsv(root, "rna.tsv", mutate)
        _resync_manifest(root)
        dataset = self._load(root)
        self.assertEqual(dataset.rna.missing_count, PINNED_COUNTS["rna_missing"] - 1)
        self.assertEqual(int((dataset.rna.values == 0.0).sum()), 1)

    def test_drug_response_missing_rows_are_retained(self) -> None:
        response = self.dataset.drug_response
        self.assertEqual(len(response), PINNED_COUNTS["drug_response_rows"])
        missing = [record for record in response if record.response_value is None]
        self.assertEqual(len(missing), PINNED_COUNTS["drug_response_missing"])
        self.assertTrue(all(record.unit == stage_m.RESPONSE_UNIT for record in response))

    def test_unknown_cell_line_rejected(self) -> None:
        root = self.copy_fixture()
        _rewrite_tsv(root, "mutations.tsv", lambda header, rows: _set(rows, 0, 0, "MODEL-9999"))
        with self.assertRaises(ContractError) as caught:
            self._load(root)
        self.assertIn("E-MAP-001", _codes(caught))

    def test_rna_unknown_column_rejected(self) -> None:
        root = self.copy_fixture()

        def mutate(header: list[str], rows: list[list[str]]) -> list[list[str]]:
            header[3] = "MODEL-9999"
            return rows

        _rewrite_tsv(root, "rna.tsv", mutate)
        with self.assertRaises(ContractError) as caught:
            self._load(root)
        self.assertIn("E-MAP-001", _codes(caught))

    def test_rna_duplicate_column_rejected(self) -> None:
        root = self.copy_fixture()

        def mutate(header: list[str], rows: list[list[str]]) -> list[list[str]]:
            header[3] = header[2]
            return rows

        _rewrite_tsv(root, "rna.tsv", mutate)
        with self.assertRaises(ContractError) as caught:
            self._load(root)
        self.assertIn("E-MAP-001", _codes(caught))

    def test_duplicate_model_id_rejected(self) -> None:
        root = self.copy_fixture()
        _rewrite_tsv(root, "cell_lines.tsv", lambda header, rows: _duplicate_row(rows, 0, 1))
        with self.assertRaises(ContractError) as caught:
            self._load(root)
        self.assertIn("E-SCHEMA-001", _codes(caught))

    def test_duplicate_ach_rejected(self) -> None:
        root = self.copy_fixture()

        def mutate(header: list[str], rows: list[list[str]]) -> list[list[str]]:
            rows[1][4] = rows[0][4]
            return rows

        _rewrite_tsv(root, "cell_lines.tsv", mutate)
        with self.assertRaises(ContractError) as caught:
            self._load(root)
        self.assertIn("E-SCHEMA-001", _codes(caught))

    def test_duplicate_mutation_rejected(self) -> None:
        root = self.copy_fixture()

        def mutate(header: list[str], rows: list[list[str]]) -> list[list[str]]:
            rows[1][1] = rows[0][1]
            rows[1][2] = rows[0][2]
            return rows

        _rewrite_tsv(root, "mutations.tsv", mutate)
        with self.assertRaises(ContractError) as caught:
            self._load(root)
        self.assertIn("E-SCHEMA-001", _codes(caught))

    def test_duplicate_cn_rejected(self) -> None:
        root = self.copy_fixture()

        def mutate(header: list[str], rows: list[list[str]]) -> list[list[str]]:
            rows[1][1] = rows[0][1]
            return rows

        _rewrite_tsv(root, "cn.tsv", mutate)
        with self.assertRaises(ContractError) as caught:
            self._load(root)
        self.assertIn("E-SCHEMA-001", _codes(caught))

    def test_duplicate_response_rejected(self) -> None:
        root = self.copy_fixture()

        def mutate(header: list[str], rows: list[list[str]]) -> list[list[str]]:
            rows[1][1] = rows[0][1]
            return rows

        _rewrite_tsv(root, "drug_response.tsv", mutate)
        with self.assertRaises(ContractError) as caught:
            self._load(root)
        self.assertIn("E-SCHEMA-001", _codes(caught))

    def test_bad_float_rejected(self) -> None:
        root = self.copy_fixture()
        _rewrite_tsv(root, "rna.tsv", lambda header, rows: _set(rows, 0, 1, "not-a-number"))
        with self.assertRaises(ContractError) as caught:
            self._load(root)
        self.assertIn("E-NUM-001", _codes(caught))

    def test_nonfinite_float_rejected(self) -> None:
        for token in ("nan", "inf", "Infinity"):
            with self.subTest(token=token):
                root = self.copy_fixture()
                _rewrite_tsv(root, "cn.tsv", lambda h, r: _set(r, 0, 2, token))
                with self.assertRaises(ContractError) as caught:
                    self._load(root)
                self.assertIn("E-NUM-001", _codes(caught))

    def test_bad_hotspot_token_rejected(self) -> None:
        root = self.copy_fixture()
        _rewrite_tsv(root, "mutations.tsv", lambda header, rows: _set(rows, 0, 3, "TRUE"))
        with self.assertRaises(ContractError) as caught:
            self._load(root)
        self.assertIn("E-SCHEMA-001", _codes(caught))

    def test_hotspot_flag_registry_mismatch_rejected(self) -> None:
        root = self.copy_fixture()
        _rewrite_tsv(root, "mutations.tsv", lambda header, rows: _set(rows, 0, 3, "false"))
        with self.assertRaises(ContractError) as caught:
            self._load(root)
        self.assertIn("E-SCHEMA-001", _codes(caught))

    def test_unregistered_hotspot_gene_rejected(self) -> None:
        root = self.copy_fixture()
        _rewrite_tsv(root, "mutations.tsv", lambda header, rows: _set(rows, 0, 1, "TERT"))
        with self.assertRaises(ContractError) as caught:
            self._load(root)
        self.assertIn("E-SCHEMA-001", _codes(caught))

    def test_bad_response_unit_rejected(self) -> None:
        root = self.copy_fixture()
        _rewrite_tsv(
            root, "drug_response.tsv",
            lambda header, rows: _set(rows, 0, 3, "absolute_ic50"),
        )
        with self.assertRaises(ContractError) as caught:
            self._load(root)
        self.assertIn("E-UNIT-001", _codes(caught))

    def test_header_mismatch_rejected(self) -> None:
        root = self.copy_fixture()

        def mutate(header: list[str], rows: list[list[str]]) -> list[list[str]]:
            header[0] = "model"
            return rows

        _rewrite_tsv(root, "cell_lines.tsv", mutate)
        with self.assertRaises(ContractError) as caught:
            self._load(root)
        self.assertIn("E-SCHEMA-001", _codes(caught))

    def test_extra_undeclared_member_rejected(self) -> None:
        root = self.copy_fixture()
        (root / "extra_table.tsv").write_text("gene\tMODEL-0001\nX\t1\n", encoding="utf-8")
        with self.assertRaises(ContractError) as caught:
            self._load(root)
        self.assertIn("E-SCHEMA-001", _codes(caught))

    def test_missing_member_rejected(self) -> None:
        root = self.copy_fixture()
        (root / "cn.tsv").unlink()
        with self.assertRaises(ContractError) as caught:
            self._load(root)
        self.assertIn("E-REF-001", _codes(caught))

    def test_subdirectory_member_rejected(self) -> None:
        root = self.copy_fixture()
        (root / "nested").mkdir()
        with self.assertRaises(ContractError) as caught:
            self._load(root)
        self.assertIn("E-SCHEMA-001", _codes(caught))

    def test_tampered_member_bytes_rejected(self) -> None:
        root = self.copy_fixture()
        raw = (root / "rna.tsv").read_bytes()
        (root / "rna.tsv").write_bytes(raw.replace(b"\n", b" \n", 1))
        with self.assertRaises(ContractError) as caught:
            self._load(root)
        self.assertIn("E-REF-001", _codes(caught))

    def test_manifest_count_tamper_rejected(self) -> None:
        root = self.copy_fixture()
        manifest = _read_json(root / "manifest.json")
        manifest["counts"]["cell_lines"] += 1
        _write_json(root / "manifest.json", manifest)
        with self.assertRaises(ContractError) as caught:
            self._load(root)
        self.assertIn("E-REF-001", _codes(caught))

    def test_manifest_content_digest_tamper_rejected(self) -> None:
        root = self.copy_fixture()
        manifest = _read_json(root / "manifest.json")
        manifest["content_digest"] = "0" * 64
        _write_json(root / "manifest.json", manifest)
        with self.assertRaises(ContractError) as caught:
            self._load(root)
        self.assertIn("E-REF-001", _codes(caught))

    def test_manifest_unknown_key_rejected(self) -> None:
        root = self.copy_fixture()
        manifest = _read_json(root / "manifest.json")
        manifest["undocumented"] = True
        _write_json(root / "manifest.json", manifest)
        with self.assertRaises(ContractError) as caught:
            self._load(root)
        self.assertIn("E-SCHEMA-001", _codes(caught))

    def test_manifest_license_tamper_rejected(self) -> None:
        root = self.copy_fixture()
        manifest = _read_json(root / "manifest.json")
        manifest["license"] = "MIT"
        _write_json(root / "manifest.json", manifest)
        with self.assertRaises(ContractError) as caught:
            self._load(root)
        self.assertIn("E-SCHEMA-001", _codes(caught))

    def test_manifest_member_rows_tamper_rejected(self) -> None:
        root = self.copy_fixture()
        manifest = _read_json(root / "manifest.json")
        for member in manifest["files"]:
            if member["path"] == "rna.tsv":
                member["rows"] = 999
        _write_json(root / "manifest.json", manifest)
        with self.assertRaises(ContractError) as caught:
            self._load(root)
        self.assertIn("E-REF-001", _codes(caught))

    def test_expected_digest_binding(self) -> None:
        dataset = stage_m.load_dataset(expected_digest=CONTENT_DIGEST)
        self.assertEqual(dataset.content_digest, CONTENT_DIGEST)
        with self.assertRaises(ContractError) as caught:
            stage_m.load_dataset(expected_digest="0" * 64)
        self.assertIn("E-REF-001", _codes(caught))
        with self.assertRaises(ContractError) as caught:
            stage_m.load_dataset(expected_digest="not-a-digest")
        self.assertIn("E-SCHEMA-001", _codes(caught))

    def test_unknown_source_rejected(self) -> None:
        with self.assertRaises(ContractError) as caught:
            stage_m.load_dataset(source="remote")
        self.assertIn("E-SCHEMA-001", _codes(caught))

    def test_synthetic_refuses_local_lock(self) -> None:
        with self.assertRaises(ContractError) as caught:
            stage_m.load_dataset(lock_path=FIXTURES / "source_lock.json")
        self.assertIn("E-SCHEMA-001", _codes(caught))

    def test_missing_fixture_root_rejected(self) -> None:
        with self.assertRaises(ContractError) as caught:
            stage_m.load_dataset(self.tmp / "does-not-exist")
        self.assertIn("E-REF-001", _codes(caught))

    def test_duplicate_claim_id_rejected(self) -> None:
        root = self.copy_fixture()

        def mutate(payload: dict) -> dict:
            payload["claims"][1]["claim_id"] = payload["claims"][0]["claim_id"]
            return payload

        _rewrite_json(root, "claims.json", mutate)
        with self.assertRaises(ContractError) as caught:
            self._load(root)
        self.assertIn("E-CLAIM-001", _codes(caught))

    def test_claim_mapped_unknown_drug_rejected(self) -> None:
        root = self.copy_fixture()

        def mutate(payload: dict) -> dict:
            payload["claims"][0]["drug"] = "notadrug"
            return payload

        _rewrite_json(root, "claims.json", mutate)
        with self.assertRaises(ContractError) as caught:
            self._load(root)
        self.assertIn("E-CLAIM-001", _codes(caught))

    def test_claim_cited_without_pmid_rejected(self) -> None:
        root = self.copy_fixture()

        def mutate(payload: dict) -> dict:
            payload["claims"][0]["pmid"] = None
            return payload

        _rewrite_json(root, "claims.json", mutate)
        with self.assertRaises(ContractError) as caught:
            self._load(root)
        self.assertIn("E-CLAIM-001", _codes(caught))

    def test_claim_unverified_with_pmid_rejected(self) -> None:
        root = self.copy_fixture()

        def mutate(payload: dict) -> dict:
            payload["claims"][1]["pmid"] = "21639808"
            return payload

        _rewrite_json(root, "claims.json", mutate)
        with self.assertRaises(ContractError) as caught:
            self._load(root)
        self.assertIn("E-CLAIM-001", _codes(caught))


def _set(rows: list[list[str]], row_index: int, column: int, value: str) -> list[list[str]]:
    rows[row_index][column] = value
    return rows


def _duplicate_row(rows: list[list[str]], source: int, target: int) -> list[list[str]]:
    rows[target] = list(rows[source])
    return rows


# ---------------------------------------------------------------------------
# Coverage and missingness


class CoverageTests(FixtureCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset = stage_m.load_dataset()

    def test_counts_and_view_coverage(self) -> None:
        report = stage_m.coverage_report(self.dataset)
        self.assertEqual(report.cell_lines, PINNED_COUNTS["cell_lines"])
        self.assertEqual(report.genes_rna, PINNED_COUNTS["genes_rna"])
        self.assertEqual(report.hotspot_genes, stage_m.HOTSPOT_GENES)
        self.assertEqual(len(report.cn_genes), PINNED_COUNTS["cn_genes"])
        self.assertEqual(report.response_rows, PINNED_COUNTS["drug_response_rows"])
        self.assertEqual(report.response_missing, PINNED_COUNTS["drug_response_missing"])
        self.assertEqual(report.response_unit, stage_m.RESPONSE_UNIT)
        views = {item.view: item for item in report.view_coverage}
        self.assertEqual(set(views), {"rna", "mutation", "cn", "tissue_baseline"})
        self.assertEqual(views["rna"].cells, PINNED_COUNTS["rna_cells"])
        self.assertEqual(views["rna"].missing, PINNED_COUNTS["rna_missing"])
        self.assertEqual(views["cn"].missing, PINNED_COUNTS["cn_missing"])
        self.assertEqual(views["rna"].observed + views["rna"].missing, views["rna"].cells)

    def test_mutation_absence_is_declared_not_filled(self) -> None:
        report = stage_m.coverage_report(self.dataset)
        mutation = next(item for item in report.view_coverage if item.view == "mutation")
        self.assertEqual(mutation.missing, 0)
        self.assertEqual(mutation.cells, PINNED_COUNTS["cell_lines"] * len(stage_m.HOTSPOT_GENES))
        self.assertIn("not_called_mutated", mutation.note)
        self.assertEqual(dict(report.missing_policy)["mutation_absence"], "not_called_mutated")
        self.assertEqual(dict(report.missing_policy)["zero_fill"], "forbidden")

    def test_drug_coverage(self) -> None:
        report = stage_m.coverage_report(self.dataset)
        self.assertEqual(report.drug_count, PINNED_COUNTS["drugs"])
        self.assertEqual(len(report.drug_coverage), PINNED_COUNTS["drugs"])
        self.assertEqual(sum(item.rows for item in report.drug_coverage),
                         PINNED_COUNTS["drug_response_rows"])
        self.assertEqual(sum(item.missing for item in report.drug_coverage),
                         PINNED_COUNTS["drug_response_missing"])
        for item in report.drug_coverage:
            self.assertEqual(item.rows, PINNED_COUNTS["cell_lines"])
            self.assertEqual(item.observed + item.missing, item.rows)

    def test_claim_summary(self) -> None:
        report = stage_m.coverage_report(self.dataset)
        self.assertEqual(report.claims_total, PINNED_COUNTS["claims"])
        self.assertEqual(report.claims_mapped, PINNED_COUNTS["claims_mapped"])
        self.assertEqual(report.claims_unmapped, PINNED_COUNTS["claims_unmapped"])
        self.assertEqual(dict(report.claims_by_role)["confounder"], 1)
        self.assertEqual(dict(report.claims_by_role)["primary_positive"], 3)

    def test_per_cell_line_consistency(self) -> None:
        report = stage_m.coverage_report(self.dataset)
        dataset = self.dataset
        self.assertEqual(len(report.per_cell_line), len(dataset.cell_lines))
        self.assertEqual(sum(item.response_rows for item in report.per_cell_line),
                         PINNED_COUNTS["drug_response_rows"])
        self.assertEqual(
            sum(item.rna_missing for item in report.per_cell_line),
            PINNED_COUNTS["rna_missing"],
        )
        for item in report.per_cell_line:
            self.assertEqual(item.rna_observed + item.rna_missing, PINNED_COUNTS["genes_rna"])
            self.assertEqual(item.cn_observed + item.cn_missing, PINNED_COUNTS["cn_genes"])
            self.assertEqual(item.response_rows, PINNED_COUNTS["drugs"])

    def test_coverage_digest_deterministic(self) -> None:
        first = stage_m.coverage_report(self.dataset)
        second = stage_m.coverage_report(self.dataset)
        self.assertEqual(first.digest, second.digest)
        self.assertEqual(stage_m.digest(first), first.digest)

    def test_coverage_wrong_type_rejected(self) -> None:
        with self.assertRaises(ContractError):
            stage_m.coverage_report("not a dataset")


# ---------------------------------------------------------------------------
# Feature views


class ViewTests(FixtureCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset = stage_m.load_dataset()
        cls.plan = stage_m.group_splits(cls.dataset, seed=11)
        cls.fold = cls.plan.folds[0]

    def test_default_view_names_and_shapes(self) -> None:
        views = stage_m.build_views(self.dataset)
        self.assertEqual(views.view_names, stage_m.VIEW_NAMES)
        self.assertEqual(set(views.views), set(stage_m.VIEW_NAMES))
        self.assertEqual(views["rna"].shape,
                         (PINNED_COUNTS["cell_lines"], stage_m.DEFAULT_N_TOP_GENES))
        self.assertEqual(
            views["mutation"].shape,
            (PINNED_COUNTS["cell_lines"], len(stage_m.HOTSPOT_GENES)),
        )
        self.assertEqual(views["cn"].shape,
                         (PINNED_COUNTS["cell_lines"], PINNED_COUNTS["cn_genes"]))
        self.assertEqual(
            views["tissue_baseline"].shape,
            (PINNED_COUNTS["cell_lines"], PINNED_COUNTS["tissues"]),
        )
        self.assertEqual(views["combined"].shape, (
            PINNED_COUNTS["cell_lines"],
            stage_m.DEFAULT_N_TOP_GENES + len(stage_m.HOTSPOT_GENES)
            + PINNED_COUNTS["cn_genes"],
        ))
        for view in views.views.values():
            self.assertEqual(view.cell_lines, self.dataset.cell_line_ids)

    def test_combined_is_column_concatenation(self) -> None:
        views = stage_m.build_views(self.dataset)
        rna, mutation, cn = views["rna"], views["mutation"], views["cn"]
        combined = views["combined"]
        self.assertEqual(
            combined.features,
            tuple(
                [f"rna:{feature}" for feature in rna.features]
                + [f"mutation:{feature}" for feature in mutation.features]
                + [f"cn:{feature}" for feature in cn.features]
            ),
        )
        np.testing.assert_array_equal(
            combined.values, np.hstack([rna.values, mutation.values, cn.values])
        )
        self.assertEqual(
            combined.missing_count, rna.missing_count + cn.missing_count
        )

    def test_tissue_baseline_one_hot(self) -> None:
        view = stage_m.build_views(self.dataset)["tissue_baseline"]
        self.assertEqual(view.features, self.dataset.tissues)
        np.testing.assert_array_equal(view.values.sum(axis=1), np.ones(len(view.cell_lines)))
        self.assertTrue(np.isin(view.values, [0.0, 1.0]).all())
        self.assertEqual(view.missing_count, 0)

    def test_mutation_hotspot_matrix_matches_records(self) -> None:
        view = stage_m.build_views(self.dataset)["mutation"]
        hotspots = self.dataset.hotspots_by_cell_line()
        for row, model_id in enumerate(view.cell_lines):
            for column, gene in enumerate(view.features):
                expected = 1.0 if gene in hotspots[model_id] else 0.0
                self.assertEqual(view.values[row, column], expected, (model_id, gene))
        # Two hotspot variants of the same gene collapse into one gene-level
        # cell, so the matrix sums over unique (cell_line, gene) hotspot pairs.
        pairs = {
            (record.cell_line, record.gene)
            for record in self.dataset.mutations
            if record.hotspot
        }
        self.assertEqual(int(view.values.sum()), len(pairs))
        self.assertLessEqual(len(pairs), PINNED_COUNTS["hotspot_rows"])
        self.assertEqual(view.missing_count, 0)

    def test_cn_view_values_match_table(self) -> None:
        view = stage_m.build_views(self.dataset)["cn"]
        table = {
            (record.cell_line, record.gene): record.copy_number
            for record in self.dataset.cn
            if record.gene in view.features
        }
        for row, model_id in enumerate(view.cell_lines):
            for column, gene in enumerate(view.features):
                expected = table.get((model_id, gene))
                cell = view.values[row, column]
                if expected is None:
                    self.assertTrue(np.isnan(cell), (model_id, gene))
                else:
                    self.assertEqual(cell, expected)
        self.assertEqual(view.missing_count, PINNED_COUNTS["cn_missing"])

    def test_rna_selection_is_training_fold_only(self) -> None:
        base = stage_m.build_views(self.dataset, self.fold.training_cell_lines)
        self.assertTrue(base.fold_safe)
        selected = base["rna"].features

        # Make one *unselected* housekeeping gene wildly variable in the holdout
        # cell lines only; a fold-safe selection must not move.
        holdout_positions = [
            self.dataset.cell_line_ids.index(model_id) for model_id in self.fold.holdout_cell_lines
        ]
        gene = "ACTB"
        self.assertNotIn(gene, selected)
        row = self.dataset.rna.genes.index(gene)

        def mutate(values: np.ndarray) -> None:
            for offset, position in enumerate(holdout_positions):
                values[row, position] = 1e6 if offset % 2 else -1e6

        variant = _dataset_with_rna(self.dataset, mutate)
        fold_safe = stage_m.build_views(variant, self.fold.training_cell_lines)
        self.assertEqual(fold_safe["rna"].features, selected)
        np.testing.assert_array_equal(
            fold_safe["rna"].values, base["rna"].values
        )
        # Without a declared training set the same variant selects the gene,
        # proving the selection actually consumes the data.
        leaky = stage_m.build_views(variant)
        self.assertFalse(leaky.fold_safe)
        self.assertIn(gene, leaky["rna"].features)

    def test_low_observed_gene_is_excluded(self) -> None:
        base = stage_m.build_views(self.dataset, self.fold.training_cell_lines)
        gene = base["rna"].features[0]
        row = self.dataset.rna.genes.index(gene)
        training_positions = [
            self.dataset.cell_line_ids.index(model_id)
            for model_id in self.fold.training_cell_lines
        ]

        def mutate(values: np.ndarray) -> None:
            for position in training_positions[:-1]:
                values[row, position] = np.nan

        variant = _dataset_with_rna(self.dataset, mutate)
        views = stage_m.build_views(variant, self.fold.training_cell_lines)
        selection = views["rna"].selection["gene_selection"]
        excluded = dict(
            (item[0], item[1]) for item in selection["excluded_low_observed"]
        )
        self.assertIn(gene, excluded)
        self.assertNotIn(gene, views["rna"].features)
        self.assertLessEqual(excluded[gene], 1)

    def test_fold_safe_flag_and_metadata(self) -> None:
        leaky = stage_m.build_views(self.dataset)
        self.assertFalse(leaky.fold_safe)
        self.assertIsNone(leaky.training_cell_lines)
        selection = leaky["rna"].selection["gene_selection"]
        self.assertEqual(selection["selection_scope"], "all_cell_lines")
        fold_safe = stage_m.build_views(self.dataset, self.fold.training_cell_lines)
        self.assertTrue(fold_safe.fold_safe)
        self.assertEqual(fold_safe.training_cell_lines, self.fold.training_cell_lines)
        self.assertEqual(
            fold_safe["rna"].selection["gene_selection"]["selection_scope"], "training_fold"
        )
        self.assertEqual(
            fold_safe["rna"].selection["gene_selection"]["training_cell_lines"],
            list(self.fold.training_cell_lines),
        )

    def test_rna_missing_values_are_nan_not_zero(self) -> None:
        view = stage_m.build_views(self.dataset)["rna"]
        self.assertLessEqual(view.missing_count, PINNED_COUNTS["rna_missing"])
        self.assertEqual(int((view.values == 0.0).sum()), 0)
        self.assertEqual(
            view.missing_count, int(np.isnan(view.values).sum())
        )
        self.assertEqual(
            view.missing_count, int(np.isnan(view.values).sum(axis=1).sum())
        )

    def test_insufficient_training_lines_rejected(self) -> None:
        with self.assertRaises(ContractError) as caught:
            stage_m.build_views(self.dataset, [self.dataset.cell_line_ids[0]])
        self.assertIn("E-NUM-001", _codes(caught))

    def test_unknown_training_cell_line_rejected(self) -> None:
        with self.assertRaises(ContractError) as caught:
            stage_m.build_views(self.dataset, ["MODEL-9999", "MODEL-0001"])
        self.assertIn("E-MAP-001", _codes(caught))

    def test_unknown_view_rejected(self) -> None:
        with self.assertRaises(ContractError) as caught:
            stage_m.build_views(self.dataset, views=("rna", "rppa"))
        self.assertIn("E-SCHEMA-001", _codes(caught))

    def test_invalid_n_top_genes_rejected(self) -> None:
        with self.assertRaises(ContractError) as caught:
            stage_m.build_views(self.dataset, n_top_genes=0)
        self.assertIn("E-SCHEMA-001", _codes(caught))
        with self.assertRaises(ContractError) as caught:
            stage_m.build_views(self.dataset, min_observed_fraction=0.0)
        self.assertIn("E-NUM-001", _codes(caught))

    def test_views_digest_deterministic(self) -> None:
        first = stage_m.build_views(self.dataset, self.fold.training_cell_lines)
        second = stage_m.build_views(self.dataset, self.fold.training_cell_lines)
        self.assertEqual(first.digest, second.digest)
        self.assertEqual(stage_m.digest(first), first.digest)
        self.assertEqual(first.dataset_digest, self.dataset.content_digest)


# ---------------------------------------------------------------------------
# Grouped, tissue-stratified splits


class SplitTests(FixtureCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset = stage_m.load_dataset()

    def test_holdout_grouping_no_overlap(self) -> None:
        plan = stage_m.group_splits(self.dataset, scheme="holdout", seed=5)
        self.assertEqual(plan.scheme, "holdout")
        self.assertEqual(len(plan.folds), 1)
        fold = plan.folds[0]
        self.assertFalse(set(fold.training_cell_lines) & set(fold.holdout_cell_lines))
        self.assertEqual(
            set(fold.training_cell_lines) | set(fold.holdout_cell_lines),
            set(self.dataset.cell_line_ids),
        )
        self.assertEqual(stage_m.check_split_leakage(self.dataset, plan), ())

    def test_same_cell_line_all_drugs_one_side(self) -> None:
        plan = stage_m.group_splits(self.dataset, seed=5)
        fold = plan.folds[0]
        side: dict[str, str] = {}
        for model_id in fold.training_cell_lines:
            side[model_id] = "train"
        for model_id in fold.holdout_cell_lines:
            side[model_id] = "holdout"
        for index, record in enumerate(self.dataset.drug_response):
            if side[record.cell_line] == "train":
                self.assertIn(index, fold.training_response_rows)
                self.assertNotIn(index, fold.holdout_response_rows)
            else:
                self.assertIn(index, fold.holdout_response_rows)
                self.assertNotIn(index, fold.training_response_rows)

    def test_holdout_tissue_stratification(self) -> None:
        plan = stage_m.group_splits(self.dataset, seed=5)
        fold = plan.folds[0]
        self.assertTrue(plan.stratify_tissue)
        self.assertEqual(set(fold.holdout_tissues), set(self.dataset.tissues))
        for tissue, count in fold.holdout_tissue_counts:
            total = sum(
                1 for profile in self.dataset.cell_lines if profile.tissue == tissue
            )
            self.assertGreaterEqual(count, 1)
            self.assertLess(count, total)

    def test_holdout_is_deterministic(self) -> None:
        first = stage_m.group_splits(self.dataset, seed=5)
        second = stage_m.group_splits(self.dataset, seed=5)
        self.assertEqual(first.digest, second.digest)
        self.assertEqual(
            first.folds[0].holdout_cell_lines, second.folds[0].holdout_cell_lines
        )
        self.assertEqual(stage_m.digest(first), first.digest)

    def test_seed_changes_holdout(self) -> None:
        first = stage_m.group_splits(self.dataset, seed=5)
        second = stage_m.group_splits(self.dataset, seed=6)
        self.assertNotEqual(
            first.folds[0].holdout_cell_lines, second.folds[0].holdout_cell_lines
        )

    def test_kfold_covers_every_cell_line_once(self) -> None:
        plan = stage_m.group_splits(self.dataset, scheme="kfold", n_folds=5, seed=9)
        self.assertEqual(len(plan.folds), 5)
        holdouts: list[str] = []
        for fold in plan.folds:
            self.assertFalse(set(fold.training_cell_lines) & set(fold.holdout_cell_lines))
            self.assertEqual(
                set(fold.training_cell_lines) | set(fold.holdout_cell_lines),
                set(self.dataset.cell_line_ids),
            )
            holdouts.extend(fold.holdout_cell_lines)
        self.assertEqual(tuple(sorted(holdouts)), self.dataset.cell_line_ids)
        self.assertEqual(stage_m.check_split_leakage(self.dataset, plan), ())

    def test_kfold_is_stratified(self) -> None:
        plan = stage_m.group_splits(self.dataset, scheme="kfold", n_folds=5, seed=9)
        for fold in plan.folds:
            self.assertEqual(
                sum(count for _, count in fold.holdout_tissue_counts),
                len(fold.holdout_cell_lines),
            )
            self.assertTrue(fold.holdout_tissues)

    def test_response_rows_partition_each_fold(self) -> None:
        plan = stage_m.group_splits(self.dataset, scheme="kfold", n_folds=4, seed=2)
        total = len(self.dataset.drug_response)
        for fold in plan.folds:
            self.assertEqual(
                len(fold.training_response_rows) + len(fold.holdout_response_rows), total
            )
            self.assertFalse(
                set(fold.training_response_rows) & set(fold.holdout_response_rows)
            )

    def test_leakage_checker_detects_tampered_fold(self) -> None:
        plan = stage_m.group_splits(self.dataset, seed=5)
        fold = plan.folds[0]
        holdout_rows = list(fold.holdout_response_rows)
        moved = holdout_rows[0]
        tampered_fold = replace(
            fold,
            training_response_rows=tuple(sorted((*fold.training_response_rows, moved))),
            holdout_response_rows=tuple(holdout_rows[1:]),
            digest="",
        )
        tampered = replace(plan, folds=(tampered_fold,), digest="")
        issues = stage_m.check_split_leakage(self.dataset, tampered)
        self.assertTrue(issues)
        self.assertTrue(
            any("holdout_response_rows_not_exact" in issue for issue in issues), issues
        )

    def test_invalid_split_arguments_rejected(self) -> None:
        cases = (
            ({"scheme": "random"}, "E-SPLIT-001"),
            ({"scheme": "kfold", "n_folds": 1}, "E-SPLIT-001"),
            ({"scheme": "kfold", "n_folds": 500}, "E-SPLIT-001"),
            ({"scheme": "holdout", "holdout_fraction": 1.0}, "E-NUM-001"),
            ({"scheme": "holdout", "holdout_fraction": 0.0}, "E-NUM-001"),
            ({"seed": -1}, "E-SCHEMA-001"),
        )
        for arguments, code in cases:
            with self.subTest(arguments=arguments):
                with self.assertRaises(ContractError) as caught:
                    stage_m.group_splits(self.dataset, **arguments)
                self.assertIn(code, _codes(caught))

    def test_singleton_tissue_stays_in_training(self) -> None:
        dataset = _dataset_without_line(self.dataset, "MODEL-0005")
        self.assertNotIn("MODEL-0005", dataset.cell_line_ids)
        plan = stage_m.group_splits(dataset, seed=1)
        fold = plan.folds[0]
        self.assertTrue(fold.training_cell_lines)
        self.assertTrue(fold.holdout_cell_lines)
        self.assertEqual(stage_m.check_split_leakage(dataset, plan), ())

    def test_split_digest_binds_dataset(self) -> None:
        plan = stage_m.group_splits(self.dataset, seed=3)
        self.assertEqual(plan.dataset_digest, self.dataset.content_digest)
        other = _dataset_without_line(self.dataset, "MODEL-0005")
        # Grouped folds must remain a partition of the declared cell lines; a
        # plan cannot be silently re-pointed at another dataset.
        with self.assertRaises(ContractError) as caught:
            replace(
                plan,
                dataset_digest=other.content_digest,
                cell_lines=other.cell_line_ids,
                digest="",
            )
        self.assertIn("E-MAP-001", _codes(caught))


# ---------------------------------------------------------------------------
# Optional local real-data path


class LocalLockTests(FixtureCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset = stage_m.load_dataset()

    def _local_fixture(self) -> tuple[Path, dict]:
        self._counter += 1
        root = self.tmp / f"local-{self._counter}"
        shutil.copytree(FIXTURES, root)
        manifest = _read_json(FIXTURES / "manifest.json")
        lock = {
            "schema": stage_m.LOCAL_LOCK_SCHEMA,
            "dataset_id": "depmap_prism_stage_m_projection",
            "release": "local-test-release",
            "license": {
                "id": "CC-BY-4.0",
                "uri": "https://creativecommons.org/licenses/by/4.0/",
                "attribution": "Test attribution for the local projection.",
            },
            "network_access": False,
            "rppa_included": False,
            "response": {
                "unit": stage_m.RESPONSE_UNIT,
                "direction": stage_m.RESPONSE_DIRECTION,
            },
            "content_digest": CONTENT_DIGEST,
            "files": [
                {"path": member["path"], "bytes": member["bytes"],
                 "sha256": member["sha256"]}
                for member in manifest["files"]
                if member["path"] != "README.md"
            ],
        }
        _write_json(root / "source_lock.json", lock)
        return root, lock

    def test_local_load_with_lock(self) -> None:
        root, _ = self._local_fixture()
        dataset = stage_m.load_dataset(
            root, source="local", license_acknowledged=True
        )
        self.assertEqual(dataset.source_kind, "local")
        self.assertEqual(dataset.fixture_id, "depmap_prism_stage_m_projection")
        self.assertEqual(dataset.version, "local-test-release")
        self.assertEqual(dataset.license_id, "CC-BY-4.0")
        self.assertEqual(dataset.content_digest, CONTENT_DIGEST)
        self.assertIs(dataset.network_access, False)

    def test_local_requires_license_acknowledgement(self) -> None:
        root, _ = self._local_fixture()
        with self.assertRaises(ContractError) as caught:
            stage_m.load_dataset(root, source="local")
        self.assertIn("E-SCHEMA-001", _codes(caught))

    def test_local_sha_mismatch_rejected(self) -> None:
        root, lock = self._local_fixture()
        lock["files"][0]["sha256"] = "0" * 64
        _write_json(root / "source_lock.json", lock)
        with self.assertRaises(ContractError) as caught:
            stage_m.load_dataset(root, source="local", license_acknowledged=True)
        self.assertIn("E-REF-001", _codes(caught))

    def test_local_missing_member_declaration_rejected(self) -> None:
        root, lock = self._local_fixture()
        lock["files"] = lock["files"][:-1]
        _write_json(root / "source_lock.json", lock)
        with self.assertRaises(ContractError) as caught:
            stage_m.load_dataset(root, source="local", license_acknowledged=True)
        self.assertIn("E-SCHEMA-001", _codes(caught))

    def test_local_rppa_member_rejected(self) -> None:
        root, lock = self._local_fixture()
        lock["files"][0]["path"] = "rppa_protein.tsv"
        _write_json(root / "source_lock.json", lock)
        with self.assertRaises(ContractError) as caught:
            stage_m.load_dataset(root, source="local", license_acknowledged=True)
        self.assertIn("E-SCHEMA-001", _codes(caught))

    def test_local_network_access_rejected(self) -> None:
        root, lock = self._local_fixture()
        lock["network_access"] = True
        _write_json(root / "source_lock.json", lock)
        with self.assertRaises(ContractError) as caught:
            stage_m.load_dataset(root, source="local", license_acknowledged=True)
        self.assertIn("E-SCHEMA-001", _codes(caught))

    def test_local_rppa_included_rejected(self) -> None:
        root, lock = self._local_fixture()
        lock["rppa_included"] = True
        _write_json(root / "source_lock.json", lock)
        with self.assertRaises(ContractError) as caught:
            stage_m.load_dataset(root, source="local", license_acknowledged=True)
        self.assertIn("E-SCHEMA-001", _codes(caught))

    def test_local_repository_path_rejected(self) -> None:
        with self.assertRaises(ContractError) as caught:
            stage_m.load_dataset(FIXTURES, source="local", license_acknowledged=True)
        self.assertIn("E-SCHEMA-001", _codes(caught))

    def test_local_unknown_license_rejected(self) -> None:
        root, lock = self._local_fixture()
        lock["license"]["id"] = "UNKNOWN"
        _write_json(root / "source_lock.json", lock)
        with self.assertRaises(ContractError) as caught:
            stage_m.load_dataset(root, source="local", license_acknowledged=True)
        self.assertIn("E-SCHEMA-001", _codes(caught))

    def test_local_content_digest_tamper_rejected(self) -> None:
        root, lock = self._local_fixture()
        lock["content_digest"] = "0" * 64
        _write_json(root / "source_lock.json", lock)
        with self.assertRaises(ContractError) as caught:
            stage_m.load_dataset(root, source="local", license_acknowledged=True)
        self.assertIn("E-REF-001", _codes(caught))

    def test_local_extra_file_is_ignored(self) -> None:
        root, _ = self._local_fixture()
        (root / "raw_notes.txt").write_text("local-only notes\n", encoding="utf-8")
        dataset = stage_m.load_dataset(root, source="local", license_acknowledged=True)
        self.assertEqual(dataset.content_digest, CONTENT_DIGEST)

    def test_local_expected_digest_binding(self) -> None:
        root, _ = self._local_fixture()
        dataset = stage_m.load_dataset(
            root, source="local", license_acknowledged=True,
            expected_digest=CONTENT_DIGEST,
        )
        self.assertEqual(dataset.content_digest, CONTENT_DIGEST)
        with self.assertRaises(ContractError) as caught:
            stage_m.load_dataset(
                root, source="local", license_acknowledged=True,
                expected_digest="0" * 64,
            )
        self.assertIn("E-REF-001", _codes(caught))

    def test_local_lock_schema_rejected(self) -> None:
        root, lock = self._local_fixture()
        lock["schema"] = "cytoweave.stage_m.local_source_lock/v0"
        _write_json(root / "source_lock.json", lock)
        with self.assertRaises(ContractError) as caught:
            stage_m.load_dataset(root, source="local", license_acknowledged=True)
        self.assertIn("E-SCHEMA-001", _codes(caught))


# ---------------------------------------------------------------------------
# Determinism, fixture regeneration and digests


class DeterminismTests(FixtureCase):
    def test_regeneration_matches_committed_bytes(self) -> None:
        target = self.tmp / "regenerated"
        stage_m.write_synthetic_fixture(target)
        committed = {path.name: path.read_bytes() for path in FIXTURES.iterdir()}
        regenerated = {path.name: path.read_bytes() for path in target.iterdir()}
        self.assertEqual(set(regenerated), set(committed))
        for name, raw in committed.items():
            self.assertEqual(regenerated[name], raw, name)

    def test_write_refuses_nonempty_without_force(self) -> None:
        target = self.tmp / "exists"
        stage_m.write_synthetic_fixture(target)
        with self.assertRaises(ContractError) as caught:
            stage_m.write_synthetic_fixture(target)
        self.assertIn("E-SCHEMA-001", _codes(caught))
        stage_m.write_synthetic_fixture(target, force=True)

    def test_digest_api(self) -> None:
        dataset = stage_m.load_dataset()
        self.assertEqual(stage_m.digest(dataset), CONTENT_DIGEST)
        for name, pinned in PINNED_DIGESTS.items():
            self.assertEqual(stage_m.digest(FIXTURES / name), pinned, name)
        raw = (FIXTURES / "rna.tsv").read_bytes()
        self.assertEqual(stage_m.digest(raw), PINNED_DIGESTS["rna.tsv"])
        self.assertEqual(stage_m.digest("abc"), _sha256(b"abc"))
        coverage = stage_m.coverage_report(dataset)
        views = stage_m.build_views(dataset)
        plan = stage_m.group_splits(dataset)
        self.assertEqual(stage_m.digest(coverage), coverage.digest)
        self.assertEqual(stage_m.digest(views), views.digest)
        self.assertEqual(stage_m.digest(plan), plan.digest)
        self.assertEqual(stage_m.digest(plan.folds[0]), plan.folds[0].digest)
        self.assertEqual(stage_m.digest(views["rna"]), views["rna"].digest)

    def test_digest_unsupported_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            stage_m.digest(123)

    def test_load_does_not_mutate_fixture(self) -> None:
        before = {path.name: _sha256(path.read_bytes()) for path in FIXTURES.iterdir()}
        dataset = stage_m.load_dataset()
        stage_m.build_views(dataset)
        stage_m.group_splits(dataset)
        stage_m.coverage_report(dataset)
        after = {path.name: _sha256(path.read_bytes()) for path in FIXTURES.iterdir()}
        self.assertEqual(before, after)


# ---------------------------------------------------------------------------
# Offline and public-surface guarantees


class SurfaceTests(FixtureCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset = stage_m.load_dataset()

    def test_public_api_names(self) -> None:
        expected = {
            "load_dataset",
            "build_views",
            "group_splits",
            "coverage_report",
            "digest",
            "check_split_leakage",
            "write_synthetic_fixture",
            "HOTSPOT_REGISTRY",
            "CN_FOCUS_GENES",
            "MultiOmicsDataset",
            "FeatureViews",
            "SplitPlan",
            "CoverageReport",
        }
        self.assertTrue(expected <= set(stage_m.__all__))
        for name in expected:
            self.assertTrue(hasattr(stage_m, name), name)

    def test_no_network_imports(self) -> None:
        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
        imports: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module.split(".")[0])
        self.assertFalse(imports & FORBIDDEN_NETWORK_MODULES, imports)

    def test_no_model_fitting_api(self) -> None:
        names = {name for name in dir(stage_m) if not name.startswith("_")}
        for name in names:
            for prefix in FORBIDDEN_FIT_PREFIXES:
                self.assertFalse(name.startswith(prefix), name)
        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
        imports: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module.split(".")[0])
        self.assertFalse(imports & {"sklearn", "torch", "tensorflow"})

    def test_loading_writes_nothing_and_uses_no_socket(self) -> None:
        def blocked(*args, **kwargs):
            raise AssertionError("Stage M-2 opened a network connection")

        with mock.patch("socket.socket", side_effect=blocked), mock.patch(
            "socket.create_connection", side_effect=blocked
        ):
            dataset = stage_m.load_dataset()
            stage_m.build_views(dataset, training_cell_lines=dataset.cell_line_ids[:18])
            stage_m.group_splits(dataset, scheme="kfold", n_folds=3)
            stage_m.coverage_report(dataset)
        self.assertEqual(dataset.content_digest, CONTENT_DIGEST)


# ---------------------------------------------------------------------------
# In-memory contract checks


class RecordContractTests(FixtureCase):
    def test_expression_matrix_rejects_bad_shape(self) -> None:
        values = np.zeros((2, 2), dtype=np.float64)
        with self.assertRaises(ContractError):
            stage_m.ExpressionMatrix(
                genes=("BRAF", "EGFR", "KRAS"), model_ids=("MODEL-1", "MODEL-2"),
                values=values,
            )

    def test_expression_matrix_rejects_infinity(self) -> None:
        values = np.zeros((1, 1), dtype=np.float64)
        values[0, 0] = np.inf
        with self.assertRaises(ContractError) as caught:
            stage_m.ExpressionMatrix(
                genes=("BRAF",), model_ids=("MODEL-1",), values=values
            )
        self.assertIn("E-NUM-001", _codes(caught))

    def test_mutation_record_rejects_bad_variant_for_hotspot(self) -> None:
        with self.assertRaises(ContractError):
            stage_m.MutationRecord(
                cell_line="MODEL-1", gene="BRAF", variant="G469A", hotspot=True
            )

    def test_drug_record_rejects_absolute_ic50_unit(self) -> None:
        with self.assertRaises(ContractError) as caught:
            stage_m.DrugResponseRecord(
                cell_line="MODEL-1", drug="dabrafenib", response_value=-1.0,
                unit="absolute_ic50",
            )
        self.assertIn("E-UNIT-001", _codes(caught))

    def test_group_fold_rejects_overlap(self) -> None:
        with self.assertRaises(ContractError) as caught:
            stage_m.GroupFold(
                index=0,
                training_cell_lines=("MODEL-1", "MODEL-2"),
                holdout_cell_lines=("MODEL-2", "MODEL-3"),
                training_response_rows=(0,),
                holdout_response_rows=(1,),
                training_tissues=("lung",),
                holdout_tissues=("lung",),
                holdout_tissue_counts=(("lung", 2),),
            )
        self.assertIn("E-SPLIT-001", _codes(caught))


if __name__ == "__main__":
    unittest.main()
