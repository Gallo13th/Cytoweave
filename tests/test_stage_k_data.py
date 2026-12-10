"""Stage K-1 relative data ingestion, aggregation and deterministic rebuild tests.

The tests pin the properties K-1 must guarantee from
``docs/design/stage-k-relative-data-discovery.md`` §1/§1.1/§1.2/§6:

* the committed synthetic fixture is byte-deterministic, self-authored CC0, flat,
  contains no real data markers, and rebuilds with
  ``tools/data/stage_k_rebuild.py --check --synthetic``;
* the local mode refuses without an explicit license acknowledgement, a
  caller-pinned SHA-256 and a local path, refuses to write real products inside
  the repository, and verifies bytes before parsing;
* the sample map is a strict 5 x 6 grid with a matched untreated baseline per
  replicate and rejects missing, duplicated, cross-condition or unverifiable
  mappings;
* peptide rows aggregate to one site x sample cell with the frozen max-positive
  rule and traceable counts; missing/unknown/censored semantics never zero-fill,
  impute or substitute a minimum, and censoring requires declared provenance;
* normalization is log2 of the preserved author-processed intensity minus the
  matched untreated log2 baseline, with the declared gauge metadata,
  ``protein_adjusted = false`` and no second global normalization;
* the frozen relative panel is complete, projects onto the fixture, and the
  rebuild is deterministic (stable ordering, UTF-8/LF, fixed float formatting,
  per-file and dataset SHA-256);
* no module or CLI path opens a network connection.

All negative cases operate on throw-away copies; the committed fixture bytes
and the real local EV2 file are never modified.  The real workbook is not
available in offline CI, so the local-mode plumbing is exercised with a tiny
synthetic workbook shaped like EV2 (generated in a temporary directory), while
the real SHA-256/byte pins are asserted as constants.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from types import MappingProxyType
from unittest import mock

from cytoweave.errors import ContractError
import cytoweave.stage_k_data as stage_k


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "stage_k_data"
MODULE_PATH = ROOT / "src" / "cytoweave" / "stage_k_data.py"
CLI_PATH = ROOT / "tools" / "data" / "stage_k_rebuild.py"

#: Pinned digests of the committed self-authored fixture.  A deliberate
#: regeneration must update these pins in the same change; a mismatch is a hard
#: failure, never a silent acceptance.
PINNED_DIGESTS = {
    "README.md": "26bccda5f8780d5d52c48579e88cd1582bd7b9428c87e5c201f468f5f7e55e0a",
    "exclusions.tsv": "0c031db84f2666140481c6ef82b165bbc2fe82763f98a0af73a0224d5d834db5",
    "manifest.json": "f3bca8247a1e5e98e56d0de533fc9f0de11e30b11a05f46ab7b680a48e461760",
    "normalized_panel.tsv": "626505bce4d5f6af243e9a2a5a13bb39505c32e95748013bb1c787dc4dad95aa",
    "panel.tsv": "9be3bf3cad4e04ab43a4f9698c8a3f2102d838081a090a7801418efcc6c20105",
    "qc_manifest.json": "300a04457777620f332a156fcfae8a5ed00e78e8628e5aa54a304ef9c38acee0",
    "sample_map.tsv": "6176a45ee4ff2a55c35f50997371cbeb97ed4f440a15fe5815b1a9512968d86e",
    "site_observations.tsv": "edcfcf01026d49bb79b95cb39cae191cfa74d4411e0f36372b209f1ea4d97891",
    "source_lock.json": "c13b9dd0bb4abecb4cdaf6b796b8fd1a18fd57e834e726f7c5a181492ffb0dee",
    "synthetic_peptides.tsv": "fc446a1cc79d161606cf6f7d693f95c61b23ff861ecf90aa7522d4bd787fc9ea",
    "synthetic_sample_key.tsv": "5e70c959204436a0399ecbeaf7f48d79153bacf7e363337c24eefd91e094b7ff"
}

#: Pinned declared counts of the committed fixture rebuild.
PINNED_COUNTS = {
    "duplicate_charge_rows": 0,
    "exclusion_rows": 5,
    "panel_auxiliary_members": 1,
    "panel_baseline_missing": 4,
    "panel_cells": 270,
    "panel_censored_not_imputed": 0,
    "panel_members": 9,
    "panel_missing_unknown": 6,
    "panel_observed": 264,
    "panel_relative_observed": 260,
    "panel_required_members": 8,
    "peptide_rows_accepted_pY": 389,
    "peptide_rows_censored": 0,
    "peptide_rows_excluded_non_pY": 30,
    "peptide_rows_missing": 5,
    "peptide_rows_observed": 384,
    "peptide_rows_read": 419,
    "replicates": 6,
    "sample_key_ignored_rows": 4,
    "samples": 30,
    "site_observation_rows": 330,
    "site_sample_cells": 330,
    "site_sample_cells_censored": 0,
    "site_sample_cells_missing_unknown": 6,
    "site_sample_cells_observed": 324,
    "time_points": 5,
    "unique_non_pY_sites": 1,
    "unique_sites_accepted_pY": 11,
    "unique_sites_all_residues": 12,
}

HAS_OPENPYXL = importlib.util.find_spec("openpyxl") is not None
requires_openpyxl = unittest.skipUnless(
    HAS_OPENPYXL,
    "openpyxl is required for the EV2-shaped xlsx parsing tests (as for the real-data pipeline)",
)

FORBIDDEN_NETWORK_MODULES = frozenset(
    {"socket", "urllib", "http", "requests", "ftplib", "smtplib", "asyncio", "ssl", "aiohttp"}
)

#: Real-data markers that must never leak into the committed fixture.
REAL_DATA_MARKERS = (
    "AC080B2",
    "HeLa",
    "PXD062515",
    "MOESM4",
    "x10207",
    "1686670000",
    "596510",
    "HeLaEGFtimecourse",
)


# ---------------------------------------------------------------------------
# Helpers


def _copy_fixture(directory: Path) -> Path:
    target = directory / "fixture"
    shutil.copytree(FIXTURES, target)
    return target


def _run_cli(arguments: list[str], *, timeout: int = 300) -> subprocess.CompletedProcess[str]:
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(ROOT / "src")
    return subprocess.run(
        [sys.executable, str(CLI_PATH), *arguments],
        cwd=str(ROOT),
        env=environment,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _json_stdout(completed: subprocess.CompletedProcess[str]) -> dict:
    return json.loads(completed.stdout)


def _assert_contract_error(testcase: unittest.TestCase, code: str):
    class _Context:
        def __init__(self) -> None:
            self.error: ContractError | None = None

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            if exc_type is None:
                testcase.fail("expected a ContractError, none was raised")
            if not issubclass(exc_type, ContractError):
                return False
            self.error = exc
            codes = {diagnostic.code for diagnostic in exc.report.errors}
            testcase.assertIn(code, codes, f"expected {code}, got {sorted(codes)}")
            return True

    return _Context()


def _fixture_tables() -> tuple[list[dict], list[dict]]:
    peptide_rows, sample_key_rows = stage_k.read_fixture_input_tables(FIXTURES)
    return (
        [dict(row.values) for row in peptide_rows],
        [dict(row.values) for row in sample_key_rows],
    )


def _table(columns, records) -> tuple[stage_k.TableRow, ...]:
    return tuple(
        stage_k.TableRow(
            row_number=index,
            values=MappingProxyType(dict(record)),
        )
        for index, record in enumerate(records, start=2)
    )


def _peptide_record(**overrides):
    record = {
        "condition": "untreated",
        "replicate": "rep1",
        "ascore_sequence": "SYNPEP@",
        "charge": 3,
        "ascore": "50.0",
        "intensity": 1000.0,
        "reference": "P00533",
        "sample_name": "S1",
        "gene": "EGFR",
        "mod_position_in_protein": 1110,
        "ref": "P00533_Y1110",
    }
    record.update(overrides)
    return record


def _build(
    peptides: list[dict],
    sample_keys: list[dict],
    *,
    panel=None,
    policy=stage_k.SYNTHETIC_POLICY,
):
    return stage_k.build_products(
        evidence=stage_k.SYNTHETIC_EVIDENCE,
        peptide_rows=_table(stage_k.PEPTIDE_COLUMNS, peptides),
        sample_key_rows=_table(stage_k.SAMPLE_KEY_COLUMNS, sample_keys),
        panel=panel if panel is not None else stage_k.load_panel(FIXTURES / "panel.tsv"),
        policy=policy,
    )


def _panel_row(built, site_key: str, sample_key: str):
    for row in built.panel_rows:
        if row.member.site_key == site_key and row.sample.sample_key == sample_key:
            return row
    raise AssertionError(f"no panel row for {site_key}/{sample_key}")


def _site_row(built, site_key: str, sample_key: str):
    for row in built.site_rows:
        if row.site.site_key == site_key and row.sample.sample_key == sample_key:
            return row
    raise AssertionError(f"no site row for {site_key}/{sample_key}")


def _write_ev2_shaped_xlsx(
    target: Path,
    peptide_records: list[dict],
    sample_key_records: list[dict],
    *,
    peptide_sheet: str = stage_k.EVIDENCE_SHEET_PEPTIDES,
    sample_key_sheet: str = stage_k.EVIDENCE_SHEET_SAMPLE_KEY,
    extra_sheets: dict[str, list[list]] | None = None,
) -> Path:
    """Write a tiny xlsx workbook with EV2-like fixed worksheet names."""

    from openpyxl import Workbook

    workbook = Workbook()
    workbook.remove(workbook.active)
    peptide_sheet_obj = workbook.create_sheet(peptide_sheet)
    peptide_sheet_obj.append(list(stage_k.PEPTIDE_COLUMNS))
    for record in peptide_records:
        peptide_sheet_obj.append([record[column] for column in stage_k.PEPTIDE_COLUMNS])
    key_sheet_obj = workbook.create_sheet(sample_key_sheet)
    key_sheet_obj.append([None] * 18)  # EV2 has a blank first row on this sheet
    header = [None, *stage_k.SAMPLE_KEY_COLUMNS, None, "Notes:", None, None, None]
    key_sheet_obj.append(header)
    for record in sample_key_records:
        row = [None]
        row.extend(record[column] for column in stage_k.SAMPLE_KEY_COLUMNS)
        row.append(None)
        row.extend(["ignored note", None, None, None])
        key_sheet_obj.append(row)
    for name, rows in (extra_sheets or {}).items():
        extra = workbook.create_sheet(name)
        for row in rows:
            extra.append(row)
    workbook.save(target)
    return target


def _ev2_shaped_sample_keys() -> list[dict]:
    _, sample_keys = _fixture_tables()
    shaped: list[dict] = []
    for index, record in enumerate(sample_keys):
        if index < 30:
            # Only the 30 target rows are relabelled into the EV2 context; the
            # noise rows stay non-candidates so the strict filter still throws.
            shaped.append(dict(record, experiment="HeLaEGFtimecourse"))
        else:
            shaped.append(dict(record))
    return shaped


# ---------------------------------------------------------------------------
# Fixture determinism and repository policy


class FixtureDeterminismTests(unittest.TestCase):
    def test_committed_fixture_rebuilds_byte_for_byte(self) -> None:
        report = stage_k.check_synthetic(FIXTURES)
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["missing"], [])
        self.assertEqual(report["undeclared"], [])
        self.assertEqual(report["mismatched"], [])
        self.assertEqual(report["network_used"], False)
        self.assertEqual(report["writes_data"], False)

    def test_committed_digests_are_pinned(self) -> None:
        self.assertEqual(stage_k.fixture_digests(FIXTURES), MappingProxyType(PINNED_DIGESTS))

    def test_manifest_declares_every_member(self) -> None:
        manifest = stage_k.load_fixture_manifest(FIXTURES)
        self.assertEqual(manifest["schema"], stage_k.FIXTURE_SCHEMA)
        self.assertEqual(manifest["fixture_id"], stage_k.FIXTURE_ID)
        self.assertIs(manifest["real_data"], False)
        self.assertIs(manifest["network_used"], False)
        declared = {record["path"]: record for record in manifest["files"]}
        self.assertEqual(set(declared), set(PINNED_DIGESTS) - {"manifest.json"})
        for name, record in declared.items():
            raw = (FIXTURES / name).read_bytes()
            self.assertEqual(record["bytes"], len(raw))
            self.assertEqual(record["sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(manifest["panel"]["members"], 9)
        self.assertEqual(manifest["panel"]["required_members"], list(stage_k.REQUIRED_PANEL_SITE_KEYS))
        self.assertEqual(
            manifest["panel"]["auxiliary_members"], list(stage_k.AUXILIARY_PANEL_SITE_KEYS)
        )

    def test_manifest_counts_match_rebuild(self) -> None:
        manifest = stage_k.load_fixture_manifest(FIXTURES)
        self.assertEqual(manifest["counts"], dict(PINNED_COUNTS))
        self.assertEqual(dict(stage_k.fixture_counts()), PINNED_COUNTS)

    def test_manifest_detects_tampered_member(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            fixture = _copy_fixture(Path(raw_directory))
            target = fixture / "normalized_panel.tsv"
            target.write_bytes(target.read_bytes() + b"tampered\n")
            with _assert_contract_error(self, "E-REF-001"):
                stage_k.load_fixture_manifest(fixture)

    def test_write_fixture_reproduces_committed_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            target = Path(raw_directory) / "written"
            digests = stage_k.write_synthetic_fixture(target)
            self.assertEqual(digests, MappingProxyType(PINNED_DIGESTS))
            self.assertEqual(stage_k.check_synthetic(target)["status"], "ok")

    def test_cli_check_synthetic_exit_ok(self) -> None:
        completed = _run_cli(["--check", "--synthetic"])
        self.assertEqual(completed.returncode, 0, completed.stderr)
        payload = _json_stdout(completed)
        self.assertTrue(payload["ok"])
        self.assertIs(payload["network_used"], False)
        self.assertEqual(payload["report"]["status"], "ok")
        self.assertEqual(payload["report"]["counts"], PINNED_COUNTS)

    def test_cli_check_detects_tampered_output(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            fixture = _copy_fixture(Path(raw_directory))
            target = fixture / "normalized_panel.tsv"
            target.write_bytes(target.read_bytes() + b"X")
            completed = _run_cli(["--check", "--synthetic", "--fixture", str(fixture)])
            self.assertEqual(completed.returncode, 1, completed.stderr)
            payload = _json_stdout(completed)
            self.assertFalse(payload["ok"])
            self.assertIn("normalized_panel.tsv", payload["report"]["mismatched"])

    def test_cli_check_detects_tampered_input(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            fixture = _copy_fixture(Path(raw_directory))
            target = fixture / "synthetic_peptides.tsv"
            target.write_bytes(target.read_bytes() + b"tampered\n")
            completed = _run_cli(["--check", "--synthetic", "--fixture", str(fixture)])
            self.assertEqual(completed.returncode, 1, completed.stderr)
            report = _json_stdout(completed)["report"]
            self.assertIn("synthetic_peptides.tsv", report["mismatched"])

    def test_cli_check_detects_undeclared_member(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            fixture = _copy_fixture(Path(raw_directory))
            (fixture / "extra.txt").write_text("not declared", encoding="utf-8")
            completed = _run_cli(["--check", "--synthetic", "--fixture", str(fixture)])
            self.assertEqual(completed.returncode, 1, completed.stderr)
            report = _json_stdout(completed)["report"]
            self.assertIn("extra.txt", report["undeclared"])

    def test_cli_write_synthetic_requires_force(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            fixture = _copy_fixture(Path(raw_directory))
            completed = _run_cli(["--synthetic", "--fixture", str(fixture)])
            self.assertEqual(completed.returncode, 2)
            payload = _json_stdout(completed)
            self.assertEqual(payload["error"], "overwrite_refused")

    def test_cli_write_synthetic_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            target = Path(raw_directory) / "new_fixture"
            completed = _run_cli(["--synthetic", "--fixture", str(target)])
            self.assertEqual(completed.returncode, 0, completed.stderr)
            payload = _json_stdout(completed)
            self.assertTrue(payload["ok"])
            self.assertEqual(payload["digests"], PINNED_DIGESTS)


class FixturePolicyTests(unittest.TestCase):
    def test_no_real_data_markers_in_committed_fixture(self) -> None:
        for path in sorted(FIXTURES.iterdir()):
            text = path.read_text(encoding="utf-8", errors="replace")
            for marker in REAL_DATA_MARKERS:
                self.assertNotIn(marker, text, f"real-data marker {marker!r} leaked into {path.name}")

    def test_fixture_is_small_and_flat(self) -> None:
        entries = sorted(FIXTURES.iterdir())
        for entry in entries:
            self.assertTrue(entry.is_file(), f"nested or symlinked fixture member: {entry.name}")
            self.assertLess(entry.stat().st_size, 200_000, f"fixture member too large: {entry.name}")
        self.assertIn("README.md", {entry.name for entry in entries})
        self.assertIn("manifest.json", {entry.name for entry in entries})
        self.assertFalse(any(entry.suffix in {".xlsx", ".zip", ".bin"} for entry in entries))

    def test_synthetic_tables_use_synthetic_sample_names(self) -> None:
        peptide_rows, sample_key_rows = stage_k.read_fixture_input_tables(FIXTURES)
        self.assertEqual(len(peptide_rows), PINNED_COUNTS["peptide_rows_read"])
        for row in peptide_rows:
            self.assertTrue(str(row.values["sample_name"]).startswith("SYN-"))
        for row in sample_key_rows:
            self.assertTrue(
                str(row.values["experiment"]).startswith("stage_k_synthetic")
            )

    def test_panel_fixture_is_metadata_only(self) -> None:
        rows = stage_k.read_tsv_table(FIXTURES / "panel.tsv", stage_k.PANEL_COLUMNS)
        self.assertEqual(len(rows), 9)
        forbidden = {"intensity", "value", "log2", "sample", "condition", "replicate"}
        self.assertFalse(forbidden & set(stage_k.PANEL_COLUMNS))
        for row in rows:
            self.assertRegex(row.values["site_key"], r"^[A-Z0-9]{6,10}_[STY][0-9]{1,6}$")


# ---------------------------------------------------------------------------
# Frozen relative panel


class PanelTests(unittest.TestCase):
    def test_committed_panel_roundtrip(self) -> None:
        panel = stage_k.load_panel(FIXTURES / "panel.tsv")
        self.assertEqual(panel.members, stage_k.PANEL_MEMBERS)
        self.assertEqual(panel.sha256, hashlib.sha256((FIXTURES / "panel.tsv").read_bytes()).hexdigest())
        self.assertEqual(panel.site_keys, tuple(member.site_key for member in stage_k.PANEL_MEMBERS))

    def test_embedded_panel_matches_committed_panel(self) -> None:
        embedded = stage_k.embedded_panel()
        committed = stage_k.load_panel(FIXTURES / "panel.tsv")
        self.assertEqual(embedded.sha256, committed.sha256)
        self.assertEqual(embedded.members, committed.members)

    def test_required_and_auxiliary_panel_partition(self) -> None:
        self.assertEqual(len(stage_k.REQUIRED_PANEL_SITE_KEYS), 8)
        self.assertEqual(len(stage_k.AUXILIARY_PANEL_SITE_KEYS), 1)
        self.assertEqual(
            set(stage_k.REQUIRED_PANEL_SITE_KEYS) | set(stage_k.AUXILIARY_PANEL_SITE_KEYS),
            {member.site_key for member in stage_k.PANEL_MEMBERS},
        )
        design_sites = {
            "P00533_Y1110",
            "P00533_Y1172",
            "P29353_Y427",
            "P28482_Y187",
            "P27361_Y204",
            "Q13480_Y659",
            "Q06124_Y542",
            "P22681_Y674",
            "P19174_Y783",
        }
        self.assertEqual({member.site_key for member in stage_k.PANEL_MEMBERS}, design_sites)
        by_site = {member.site_key: member for member in stage_k.PANEL_MEMBERS}
        self.assertEqual(by_site["P00533_Y1110"].gene, "EGFR")
        self.assertEqual(by_site["P29353_Y427"].gene, "SHC1")
        self.assertEqual(by_site["P28482_Y187"].gene, "MAPK1")
        self.assertEqual(by_site["P27361_Y204"].gene, "MAPK3")
        self.assertEqual(by_site["Q13480_Y659"].gene, "GAB1")
        self.assertEqual(by_site["Q06124_Y542"].gene, "PTPN11")
        self.assertEqual(by_site["P22681_Y674"].gene, "CBL")
        self.assertEqual(by_site["P19174_Y783"].gene, "PLCG1")
        self.assertEqual(by_site["P19174_Y783"].role, "auxiliary")

    def test_validate_panel_rejects_missing_required_member(self) -> None:
        members = tuple(
            member
            for member in stage_k.PANEL_MEMBERS
            if member.site_key != stage_k.REQUIRED_PANEL_SITE_KEYS[0]
        )
        with _assert_contract_error(self, "E-SCHEMA-001"):
            stage_k.validate_panel(
                stage_k.Panel(members=members, sha256="0" * 64, source="test")
            )

    def test_validate_panel_rejects_unknown_role(self) -> None:
        members = list(stage_k.PANEL_MEMBERS)
        members[0] = replace(members[0], role="suggested")
        with _assert_contract_error(self, "E-SCHEMA-001"):
            stage_k.validate_panel(
                stage_k.Panel(members=tuple(members), sha256="0" * 64, source="test")
            )

    def test_load_panel_rejects_tampered_site_key(self) -> None:
        raw = (FIXTURES / "panel.tsv").read_bytes()
        tampered = raw.replace(b"P29353_Y427", b"P29353_Y428", 1)
        self.assertNotEqual(raw, tampered)
        with tempfile.TemporaryDirectory() as raw_directory:
            target = Path(raw_directory) / "panel.tsv"
            target.write_bytes(tampered)
            with _assert_contract_error(self, "E-SCHEMA-001"):
                stage_k.load_panel(target)

    def test_load_panel_missing_file(self) -> None:
        with _assert_contract_error(self, "E-REF-001"):
            stage_k.load_panel(FIXTURES / "does_not_exist.tsv")

    def test_build_products_rejects_panel_gene_mismatch(self) -> None:
        peptides, sample_keys = _fixture_tables()
        members = list(stage_k.PANEL_MEMBERS)
        members[0] = replace(members[0], gene="NOTEGFR")
        panel = stage_k.Panel(members=tuple(members), sha256="0" * 64, source="test")
        with _assert_contract_error(self, "E-MAP-001"):
            _build(peptides, sample_keys, panel=panel)

    def test_build_products_rejects_entirely_missing_panel_site(self) -> None:
        peptides, sample_keys = _fixture_tables()
        kept = [row for row in peptides if row["ref"] != "P22681_Y674"]
        with _assert_contract_error(self, "E-OBS-001"):
            _build(kept, sample_keys)


# ---------------------------------------------------------------------------
# Source lock: path, byte count, SHA-256 and license acknowledgement


class EvidenceLockTests(unittest.TestCase):
    def test_verify_evidence_requires_path(self) -> None:
        with _assert_contract_error(self, "E-REF-001"):
            stage_k.verify_evidence_file(None, expected_sha256="a" * 64)
        with _assert_contract_error(self, "E-REF-001"):
            stage_k.verify_evidence_file("", expected_sha256="a" * 64)

    def test_verify_evidence_requires_sha(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            target = Path(raw_directory) / "evidence.xlsx"
            target.write_bytes(b"synthetic bytes")
            with _assert_contract_error(self, "E-REF-001"):
                stage_k.verify_evidence_file(target, expected_sha256=None)
            with _assert_contract_error(self, "E-REF-001"):
                stage_k.verify_evidence_file(target, expected_sha256="")

    def test_verify_evidence_rejects_bad_digest_format(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            target = Path(raw_directory) / "evidence.xlsx"
            target.write_bytes(b"synthetic bytes")
            with _assert_contract_error(self, "E-REF-001"):
                stage_k.verify_evidence_file(target, expected_sha256="NOT-A-SHA")

    def test_verify_evidence_rejects_missing_file(self) -> None:
        with _assert_contract_error(self, "E-REF-001"):
            stage_k.verify_evidence_file(
                "/nonexistent/evidence.xlsx", expected_sha256="a" * 64
            )

    def test_verify_evidence_accepts_matching_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            target = Path(raw_directory) / "evidence.xlsx"
            payload = b"self-authored synthetic evidence"
            target.write_bytes(payload)
            digest = hashlib.sha256(payload).hexdigest()
            fingerprint = stage_k.verify_evidence_file(
                target, expected_sha256=digest, expected_bytes=len(payload)
            )
            self.assertEqual(fingerprint.sha256, digest)
            self.assertEqual(fingerprint.bytes, len(payload))

    def test_verify_evidence_detects_tamper(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            target = Path(raw_directory) / "evidence.xlsx"
            target.write_bytes(b"original")
            expected = hashlib.sha256(b"original").hexdigest()
            target.write_bytes(b"tampered")
            with _assert_contract_error(self, "E-REF-001") as context:
                stage_k.verify_evidence_file(target, expected_sha256=expected)
            self.assertIn(
                hashlib.sha256(b"tampered").hexdigest(),
                repr(context.error.report),
            )

    def test_verify_evidence_detects_byte_count_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            target = Path(raw_directory) / "evidence.xlsx"
            payload = b"self-authored synthetic evidence"
            target.write_bytes(payload)
            digest = hashlib.sha256(payload).hexdigest()
            with _assert_contract_error(self, "E-REF-001"):
                stage_k.verify_evidence_file(
                    target, expected_sha256=digest, expected_bytes=len(payload) + 1
                )

    def test_license_acknowledgement_is_explicit_and_exact(self) -> None:
        self.assertEqual(stage_k.require_license_ack("CC0-1.0"), "CC0-1.0")
        for value in (None, "", "   ", "CC-BY-4.0"):
            with _assert_contract_error(self, "E-REF-001"):
                stage_k.require_license_ack(value)

    def test_real_evidence_pins_are_frozen_constants(self) -> None:
        self.assertEqual(
            stage_k.EVIDENCE_SHA256,
            "dc0ed9f2738726221424cc779fa1ec6762234b8fa5224307178d1ca8944db454",
        )
        self.assertEqual(stage_k.EVIDENCE_BYTES, 115_987_868)
        self.assertEqual(stage_k.EVIDENCE_SHEET_PEPTIDES, "9 pept - EGF temporal R2HaPpY")
        self.assertEqual(stage_k.EVIDENCE_SHEET_SAMPLE_KEY, "sample key")
        self.assertEqual(stage_k.LICENSE_ID, "CC0-1.0")


# ---------------------------------------------------------------------------
# Sample map: strict 5 x 6 grid, matched untreated baseline


class SampleMappingTests(unittest.TestCase):
    def _sample_map(self):
        peptides, sample_keys = _fixture_tables()
        aggregated = stage_k.aggregate_peptides(
            _table(stage_k.PEPTIDE_COLUMNS, peptides), policy=stage_k.SYNTHETIC_POLICY
        )
        return stage_k.build_sample_map(
            _table(stage_k.SAMPLE_KEY_COLUMNS, sample_keys),
            observed_sample_names=aggregated.sample_metadata,
            policy=stage_k.SYNTHETIC_POLICY,
        )

    def test_complete_grid_and_unique_keys(self) -> None:
        sample_map = self._sample_map()
        self.assertEqual(len(sample_map.records), 30)
        self.assertEqual(len({record.sample_key for record in sample_map.records}), 30)
        self.assertEqual(
            [record.sample_key for record in sample_map.records],
            [
                stage_k.sample_key_for(time_min, replicate_index)
                for time_min in stage_k.TIME_POINTS_MIN
                for replicate_index in range(1, 7)
            ],
        )
        for record in sample_map.records:
            self.assertEqual(record.condition, stage_k.CONDITION_BY_TIME_MIN[record.time_min])
            self.assertEqual(record.replicate, stage_k.REPLICATES[record.replicate_index - 1])

    def test_baseline_is_matched_untreated_per_replicate(self) -> None:
        sample_map = self._sample_map()
        for record in sample_map.records:
            expected = stage_k.sample_key_for(0, record.replicate_index)
            self.assertEqual(record.baseline_sample_key, expected)
            if record.time_min == 0:
                self.assertEqual(record.baseline_sample_key, record.sample_key)

    def test_non_candidate_sample_key_rows_are_ignored(self) -> None:
        sample_map = self._sample_map()
        self.assertEqual(sample_map.ignored_rows, 4)
        self.assertEqual(sample_map.candidate_rows, 30)

    def test_sample_map_metadata_columns(self) -> None:
        sample_map = self._sample_map()
        for record in sample_map.records:
            self.assertTrue(record.sample_name.startswith("SYN-"))
            self.assertTrue(record.search_set_id.startswith("SYN-SET-"))
            self.assertTrue(record.run_id.startswith("SYN_RUN_"))
            self.assertIn("9 - EGF temporal", record.xlsx_tab)
            self.assertEqual(record.study, "stage_k_synthetic")
            self.assertEqual(record.cell_line, "SYNTHETIC")

    def test_rejects_missing_grid_cell(self) -> None:
        _, sample_keys = _fixture_tables()
        reduced = [
            record
            for record in sample_keys
            if not (record["condition"] == "EGF3min" and record["replicate"] == "rep4")
        ]
        peptides, _ = _fixture_tables()
        with _assert_contract_error(self, "E-MAP-001"):
            _build(peptides, reduced)

    def test_rejects_duplicate_grid_cell(self) -> None:
        _, sample_keys = _fixture_tables()
        duplicated = list(sample_keys)
        duplicated.append(
            next(
                record
                for record in sample_keys
                if record["condition"] == "EGF1min" and record["replicate"] == "rep2"
            )
        )
        peptides, _ = _fixture_tables()
        with _assert_contract_error(self, "E-MAP-001"):
            _build(peptides, duplicated)

    def test_rejects_cross_condition_sample_key(self) -> None:
        _, sample_keys = _fixture_tables()
        mutated = [dict(record) for record in sample_keys]
        target = next(
            record
            for record in mutated
            if record["condition"] == "EGF1min" and record["replicate"] == "rep2"
        )
        # Point the EGF1min record at the untreated rep2 file: the peptide rows
        # for that file say "untreated", contradicting the sample key.
        untreated = next(
            record
            for record in mutated
            if record["condition"] == "untreated" and record["replicate"] == "rep2"
        )
        target["filename_2"] = untreated["filename_2"]
        peptides, _ = _fixture_tables()
        with _assert_contract_error(self, "E-MAP-001"):
            _build(peptides, mutated)

    def test_rejects_unmapped_peptide_sample_name(self) -> None:
        peptides, sample_keys = _fixture_tables()
        mutated = [dict(record) for record in peptides]
        mutated.append(_peptide_record(sample_name="SYN-unknown-rep1"))
        with _assert_contract_error(self, "E-MAP-001"):
            _build(mutated, sample_keys)

    def test_rejects_ambiguous_sample_name_match(self) -> None:
        peptides, sample_keys = _fixture_tables()
        aggregated = stage_k.aggregate_peptides(
            _table(stage_k.PEPTIDE_COLUMNS, peptides), policy=stage_k.SYNTHETIC_POLICY
        )
        mutated = [dict(record) for record in sample_keys]
        target = next(
            record
            for record in mutated
            if record["condition"] == "untreated" and record["replicate"] == "rep1"
        )
        # filename_2 now contains two candidate sample names.
        target["filename_2"] = (
            "SYN_x001_SYN-untreated-rep1_90mDDA_SYN-untreated-rep2_90mDDA"
        )
        with _assert_contract_error(self, "E-MAP-001"):
            stage_k.build_sample_map(
                _table(stage_k.SAMPLE_KEY_COLUMNS, mutated),
                observed_sample_names=aggregated.sample_metadata,
                policy=stage_k.SYNTHETIC_POLICY,
            )


# ---------------------------------------------------------------------------
# Peptide -> site aggregation and missing semantics


class AggregationTests(unittest.TestCase):
    def _aggregate(self, records: list[dict], *, limits=None):
        return stage_k.aggregate_peptides(
            _table(stage_k.PEPTIDE_COLUMNS, records),
            policy=stage_k.SYNTHETIC_POLICY,
            declared_limits=limits,
        )

    def test_max_positive_peptide_rule(self) -> None:
        aggregated = self._aggregate(
            [
                _peptide_record(intensity=100.0),
                _peptide_record(intensity=500.0, charge=2, ascore_sequence="SYNPEP2@"),
                _peptide_record(intensity=250.0, charge=4, ascore_sequence="SYNPEP3@"),
            ]
        )
        cell = aggregated.cell("S1", "P00533_Y1110")
        self.assertIsNotNone(cell)
        self.assertEqual(cell.status, stage_k.STATUS_OBSERVED)
        self.assertEqual(cell.intensity, 500.0)
        self.assertEqual(cell.n_peptide_rows, 3)
        self.assertEqual(cell.n_positive_peptides, 3)
        self.assertEqual(cell.n_distinct_intensities, 3)

    def test_duplicate_charge_rows_never_double_count(self) -> None:
        aggregated = self._aggregate(
            [
                _peptide_record(intensity=500.0, charge=3),
                _peptide_record(intensity=500.0, charge=2),
            ]
        )
        cell = aggregated.cell("S1", "P00533_Y1110")
        self.assertEqual(cell.intensity, 500.0)
        self.assertEqual(cell.n_peptide_rows, 2)
        self.assertEqual(cell.n_positive_peptides, 2)
        self.assertEqual(cell.n_distinct_intensities, 1)

    def test_zero_and_positive_peptides_resolve_to_observed(self) -> None:
        aggregated = self._aggregate(
            [
                _peptide_record(intensity=0),
                _peptide_record(intensity=700.0, charge=2, ascore_sequence="SYNPEP2@"),
            ]
        )
        cell = aggregated.cell("S1", "P00533_Y1110")
        self.assertEqual(cell.status, stage_k.STATUS_OBSERVED)
        self.assertEqual(cell.intensity, 700.0)

    def test_missing_reasons_are_kept_distinct(self) -> None:
        for value, reason in (
            (0, stage_k.MISSING_ZERO_INTENSITY),
            (None, stage_k.MISSING_EMPTY_CELL),
            ("", stage_k.MISSING_EMPTY_CELL),
            ("-", stage_k.MISSING_UNAVAILABLE_MARKER),
            ("n/a", stage_k.MISSING_UNAVAILABLE_MARKER),
            (-5.0, stage_k.MISSING_NEGATIVE_INTENSITY),
        ):
            cell = stage_k.classify_intensity_cell(value)
            self.assertEqual(cell.status, stage_k.STATUS_MISSING_UNKNOWN)
            self.assertEqual(cell.reason, reason)
            self.assertIsNone(cell.intensity)

    def test_nonfinite_intensity_is_unknown_missing(self) -> None:
        cell = stage_k.classify_intensity_cell(float("nan"))
        self.assertEqual(cell.status, stage_k.STATUS_MISSING_UNKNOWN)
        self.assertEqual(cell.reason, stage_k.MISSING_NONFINITE)

    def test_mixed_missing_reasons_are_explicit(self) -> None:
        aggregated = self._aggregate(
            [
                _peptide_record(intensity=0),
                _peptide_record(intensity=None, charge=2, ascore_sequence="SYNPEP2@"),
            ]
        )
        cell = aggregated.cell("S1", "P00533_Y1110")
        self.assertEqual(cell.status, stage_k.STATUS_MISSING_UNKNOWN)
        self.assertEqual(cell.reason, stage_k.MISSING_MIXED_REASONS)
        self.assertIsNone(cell.intensity)

    def test_censoring_requires_declared_limit_provenance(self) -> None:
        limit = stage_k.DetectionLimit(5.0, "declared synthetic LOD")
        cell = stage_k.classify_intensity_cell(0, detection_limit=limit)
        self.assertEqual(cell.status, stage_k.STATUS_LEFT_CENSORED)
        self.assertEqual(cell.limit, 5.0)
        self.assertEqual(cell.limit_provenance, "declared synthetic LOD")
        observed = stage_k.classify_intensity_cell(10.0, detection_limit=limit)
        self.assertEqual(observed.status, stage_k.STATUS_OBSERVED)
        right = stage_k.classify_intensity_cell(
            100.0, saturation_limit=stage_k.DetectionLimit(50.0, "declared saturation")
        )
        self.assertEqual(right.status, stage_k.STATUS_RIGHT_CENSORED)

    def test_zero_without_limit_is_not_censored(self) -> None:
        cell = stage_k.classify_intensity_cell(0)
        self.assertEqual(cell.status, stage_k.STATUS_MISSING_UNKNOWN)
        self.assertEqual(cell.reason, stage_k.MISSING_ZERO_INTENSITY)

    def test_detection_limit_requires_finite_positive_value_and_provenance(self) -> None:
        for value, provenance in ((0.0, "declared"), (-1.0, "declared"), (5.0, ""), (float("nan"), "declared")):
            with self.assertRaises((TypeError, ValueError)):
                stage_k.DetectionLimit(value, provenance)

    def test_aggregate_censored_site_with_declared_limit(self) -> None:
        limit = stage_k.DetectionLimit(5.0, "declared synthetic LOD")
        aggregated = self._aggregate(
            [_peptide_record(intensity=0.0)],
            limits={"P00533_Y1110": limit},
        )
        cell = aggregated.cell("S1", "P00533_Y1110")
        self.assertEqual(cell.status, stage_k.STATUS_LEFT_CENSORED)
        self.assertEqual(cell.limit, 5.0)
        self.assertIsNone(cell.intensity)

    def test_non_pY_rows_are_excluded_and_ledgered(self) -> None:
        peptides, _ = _fixture_tables()
        aggregated = stage_k.aggregate_peptides(
            _table(stage_k.PEPTIDE_COLUMNS, peptides), policy=stage_k.SYNTHETIC_POLICY
        )
        self.assertEqual(aggregated.counts["unique_sites_all_residues"], 12)
        self.assertEqual(aggregated.counts["unique_sites_accepted_pY"], 11)
        self.assertEqual(aggregated.counts["unique_sites_non_pY" if False else "unique_non_pY_sites"], 1)
        reasons = {(record.reason, record.residue): record for record in aggregated.exclusions}
        non_py = reasons[(stage_k.EXCLUSION_NON_PY, "S")]
        self.assertEqual(non_py.n_peptide_rows, 30)
        self.assertEqual(non_py.site_keys, ("SYN0003_S33",))
        self.assertNotIn("SYN0003_S33", aggregated.site_registry)

    def test_site_ref_consistency_is_enforced(self) -> None:
        with _assert_contract_error(self, "E-SCHEMA-001"):
            self._aggregate([_peptide_record(reference="P00534")])
        with _assert_contract_error(self, "E-SCHEMA-001"):
            self._aggregate([_peptide_record(mod_position_in_protein=1111)])
        with _assert_contract_error(self, "E-SCHEMA-001"):
            self._aggregate([_peptide_record(ref="P00533_X1110")])
        with _assert_contract_error(self, "E-SCHEMA-001"):
            self._aggregate([_peptide_record(reference="p00533")])

    def test_accession_gene_conflict_is_rejected(self) -> None:
        with _assert_contract_error(self, "E-SCHEMA-001"):
            self._aggregate(
                [
                    _peptide_record(gene="EGFR"),
                    _peptide_record(gene="NOTEGFR", intensity=2.0, charge=2, ascore_sequence="SYNPEP2@"),
                ]
            )

    def test_unknown_condition_is_rejected(self) -> None:
        with _assert_contract_error(self, "E-SCHEMA-001"):
            self._aggregate([_peptide_record(condition="EGF2min")])

    def test_unavailable_marker_is_not_parsed_as_number(self) -> None:
        with _assert_contract_error(self, "E-SCHEMA-001"):
            self._aggregate([_peptide_record(intensity="not-a-number")])


# ---------------------------------------------------------------------------
# Normalization, gauge and additive-uncertainty declarations


class NormalizationGaugeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.built = stage_k.build_synthetic_products()
        cls.files, cls.counts, cls.panel = cls.built

    def test_log2_baseline_subtraction_matches_declared_ratio(self) -> None:
        from cytoweave.stage_k_data import build_products  # local alias for clarity

        # Rebuild the fixture as a BuiltDataset to inspect typed rows.
        peptides, sample_keys = _fixture_tables()
        built = _build(peptides, sample_keys)
        checked = 0
        for row in built.panel_rows:
            if row.relative_status != stage_k.RELATIVE_OBSERVED:
                continue
            expected = math.log2(1 + row.sample.time_min)
            self.assertAlmostEqual(row.relative_log2, expected, places=6)
            self.assertAlmostEqual(row.log2_intensity - row.baseline_log2, row.relative_log2, places=6)
            checked += 1
        self.assertEqual(checked, PINNED_COUNTS["panel_relative_observed"])

    def test_untreated_origin_is_exact_zero(self) -> None:
        peptides, sample_keys = _fixture_tables()
        built = _build(peptides, sample_keys)
        for row in built.panel_rows:
            if row.sample.time_min != 0 or row.relative_status != stage_k.RELATIVE_OBSERVED:
                continue
            self.assertEqual(row.relative_log2, 0.0)
            self.assertEqual(row.baseline_sample.sample_key, row.sample.sample_key)

    def test_baseline_is_same_replicate_untreated(self) -> None:
        peptides, sample_keys = _fixture_tables()
        built = _build(peptides, sample_keys)
        for row in built.panel_rows:
            self.assertEqual(
                row.baseline_sample.sample_key,
                stage_k.sample_key_for(0, row.sample.replicate_index),
            )

    def test_gauge_metadata_is_declared_and_not_physical_calibration(self) -> None:
        peptides, sample_keys = _fixture_tables()
        built = _build(peptides, sample_keys)
        gauge = built.qc_manifest["gauge"]
        self.assertEqual(gauge["gauge_id"], stage_k.GAUGE_ID)
        self.assertEqual(gauge["unit"], "log2_relative_intensity")
        self.assertIs(gauge["physical_calibration"], False)
        self.assertIn("untreated", gauge["origin"])
        for row in built.panel_rows:
            self.assertEqual(row.to_row()[stage_k.NORMALIZED_PANEL_COLUMNS.index("gauge_id")], stage_k.GAUGE_ID)
            self.assertEqual(
                row.to_row()[stage_k.NORMALIZED_PANEL_COLUMNS.index("relative_unit")],
                "log2_relative_intensity",
            )

    def test_protein_adjustment_is_disabled_everywhere(self) -> None:
        peptides, sample_keys = _fixture_tables()
        built = _build(peptides, sample_keys)
        self.assertIs(built.qc_manifest["protein_adjusted"], False)
        self.assertIs(built.qc_manifest["claims"]["protein_adjusted"], False)
        self.assertEqual(built.source_lock["preprocessing"]["protein_adjusted"], False)
        index = stage_k.NORMALIZED_PANEL_COLUMNS.index("protein_adjusted")
        for row in built.panel_rows:
            self.assertEqual(row.to_row()[index], "false")

    def test_no_second_normalization_is_applied(self) -> None:
        peptides, sample_keys = _fixture_tables()
        built = _build(peptides, sample_keys)
        normalization = built.qc_manifest["normalization"]
        self.assertIs(normalization["second_global_median_correction_applied"], False)
        self.assertIs(normalization["author_normalization_preserved"], True)
        self.assertEqual(built.source_lock["preprocessing"]["second_normalization_applied"], False)
        self.assertIn("no second global median correction", stage_k.NORMALIZATION_PROTOCOL)

    def test_descriptive_centers_are_recorded_but_not_applied(self) -> None:
        peptides, sample_keys = _fixture_tables()
        built = _build(peptides, sample_keys)
        centers = built.qc_manifest["normalization"]["descriptive_log2_center_by_sample"]
        self.assertEqual(len(centers), 30)
        for sample_key, payload in centers.items():
            self.assertGreater(payload["n_observed"], 0)
            self.assertIsNotNone(payload["median_log2"])

    def test_claim_scope_is_relative_only(self) -> None:
        peptides, sample_keys = _fixture_tables()
        built = _build(peptides, sample_keys)
        self.assertEqual(built.source_lock["preprocessing"]["claim_scope"], "RELATIVE_ONLY")
        self.assertEqual(built.qc_manifest["claim_scope"], "RELATIVE_ONLY")
        self.assertIs(built.qc_manifest["claims"]["absolute_concentration"], False)
        self.assertIs(built.qc_manifest["linear_range_qc"]["per_input_series_available"], False)


# ---------------------------------------------------------------------------
# Missing semantics end to end and panel completeness


class MissingSemanticsEndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        peptides, sample_keys = _fixture_tables()
        cls.built = _build(peptides, sample_keys)

    def test_special_missing_cells_have_expected_reasons(self) -> None:
        cases = {
            ("P22681_Y674", "k1.t15.r5"): stage_k.MISSING_ZERO_INTENSITY,
            ("Q06124_Y542", "k1.t01.r3"): stage_k.MISSING_SITE_NOT_REPORTED,
            ("Q13480_Y659", "k1.t05.r2"): stage_k.MISSING_EMPTY_CELL,
            ("P00533_Y1172", "k1.t03.r4"): stage_k.MISSING_UNAVAILABLE_MARKER,
            ("P28482_Y187", "k1.t15.r2"): stage_k.MISSING_NEGATIVE_INTENSITY,
        }
        for (site_key, sample_key), reason in cases.items():
            row = _site_row(self.built, site_key, sample_key)
            self.assertEqual(row.cell.status, stage_k.STATUS_MISSING_UNKNOWN)
            self.assertEqual(row.cell.reason, reason)
            self.assertIsNone(row.cell.intensity)
            panel_row = _panel_row(self.built, site_key, sample_key)
            self.assertEqual(panel_row.cell.status, stage_k.STATUS_MISSING_UNKNOWN)
            self.assertEqual(panel_row.relative_status, stage_k.STATUS_MISSING_UNKNOWN)
            self.assertIsNone(panel_row.log2_intensity)
            self.assertIsNone(panel_row.relative_log2)

    def test_baseline_missing_semantics(self) -> None:
        for time_min in (1, 3, 5, 15):
            row = _panel_row(self.built, "P19174_Y783", f"k1.t{time_min:02d}.r1")
            self.assertEqual(row.cell.status, stage_k.STATUS_OBSERVED)
            self.assertEqual(row.relative_status, stage_k.RELATIVE_BASELINE_MISSING)
            self.assertIsNone(row.relative_log2)
            self.assertIsNone(row.baseline_log2)
            self.assertEqual(row.relative_missing_reason, stage_k.MISSING_ZERO_INTENSITY)
        untreated = _panel_row(self.built, "P19174_Y783", "k1.t00.r1")
        self.assertEqual(untreated.cell.status, stage_k.STATUS_MISSING_UNKNOWN)

    def test_no_zero_fill_or_minimum_substitution(self) -> None:
        for row in self.built.site_rows:
            if row.cell.status != stage_k.STATUS_OBSERVED:
                self.assertIsNone(row.cell.intensity)
                self.assertIsNone(row.cell.reason) if row.cell.reason is None else None
            else:
                self.assertGreater(row.cell.intensity, 0.0)
        for row in self.built.panel_rows:
            if row.relative_status != stage_k.RELATIVE_OBSERVED:
                self.assertIsNone(row.relative_log2)
        # No missing observation carries a numeric zero in any emitted column.
        columns = stage_k.SITE_OBSERVATION_COLUMNS
        for line in self.built.files["site_observations.tsv"].decode("utf-8").splitlines()[1:]:
            cells = dict(zip(columns, line.split("\t")))
            if cells["status"] != stage_k.STATUS_OBSERVED:
                self.assertEqual(cells["intensity"], "")
                self.assertEqual(cells["log2_intensity"], "")

    def test_site_matrix_has_every_cell(self) -> None:
        self.assertEqual(len(self.built.site_rows), 11 * 30)
        self.assertEqual(len({row.site.site_key for row in self.built.site_rows}), 11)
        for record in self.built.sample_map.records:
            self.assertEqual(len([row for row in self.built.site_rows if row.sample.sample_key == record.sample_key]), 11)

    def test_missingness_ledger_matches_counts(self) -> None:
        missingness = self.built.qc_manifest["missingness"]
        self.assertEqual(
            missingness["status_counts"][stage_k.STATUS_OBSERVED],
            PINNED_COUNTS["site_sample_cells_observed"],
        )
        self.assertEqual(
            missingness["status_counts"][stage_k.STATUS_MISSING_UNKNOWN],
            PINNED_COUNTS["site_sample_cells_missing_unknown"],
        )
        self.assertEqual(
            missingness["reason_counts"][stage_k.MISSING_SITE_NOT_REPORTED], 1
        )
        self.assertEqual(missingness["reason_counts"][stage_k.MISSING_ZERO_INTENSITY], 2)
        self.assertEqual(missingness["reason_counts"][stage_k.MISSING_EMPTY_CELL], 1)
        self.assertEqual(missingness["reason_counts"][stage_k.MISSING_UNAVAILABLE_MARKER], 1)
        self.assertEqual(missingness["reason_counts"][stage_k.MISSING_NEGATIVE_INTENSITY], 1)
        self.assertEqual(
            missingness["relative_status_counts"][stage_k.RELATIVE_BASELINE_MISSING],
            PINNED_COUNTS["panel_baseline_missing"],
        )
        self.assertEqual(len(missingness["by_sample"]), 30)

    def test_missing_reasons_never_substitute_censoring(self) -> None:
        self.assertEqual(self.built.qc_manifest["counts"]["panel_censored_not_imputed"], 0)
        self.assertEqual(self.built.qc_manifest["counts"]["site_sample_cells_censored"], 0)
        for row in self.built.site_rows:
            self.assertNotIn(
                row.cell.status,
                {stage_k.STATUS_LEFT_CENSORED, stage_k.STATUS_RIGHT_CENSORED},
            )


class PanelCompletenessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        peptides, sample_keys = _fixture_tables()
        cls.built = _build(peptides, sample_keys)

    def test_every_panel_member_projects_30_cells(self) -> None:
        for member in stage_k.PANEL_MEMBERS:
            rows = [row for row in self.built.panel_rows if row.member.site_key == member.site_key]
            self.assertEqual(len(rows), 30)
            self.assertEqual({row.sample.sample_key for row in rows}, {
                record.sample_key for record in self.built.sample_map.records
            })

    def test_panel_qc_reports_required_completeness(self) -> None:
        panel_qc = self.built.qc_manifest["panel"]
        self.assertEqual(panel_qc["members"], 9)
        self.assertEqual(panel_qc["required_members"], 8)
        self.assertEqual(panel_qc["auxiliary_members"], 1)
        self.assertEqual(panel_qc["required_sites_present"], 8)
        self.assertIs(panel_qc["required_completeness"], True)
        for site_key, payload in panel_qc["by_site_key"].items():
            self.assertGreater(payload["observed"], 0)
            self.assertIs(payload["minimum_observations_met"], True)
            self.assertEqual(len(payload["observed_by_time_min"]), 5)

    def test_normalized_panel_table_contains_only_frozen_panel(self) -> None:
        lines = self.built.files["normalized_panel.tsv"].decode("utf-8").splitlines()
        header = tuple(lines[0].split("\t"))
        self.assertEqual(header, stage_k.NORMALIZED_PANEL_COLUMNS)
        site_keys = {line.split("\t")[4] for line in lines[1:]}
        self.assertEqual(site_keys, set(stage_k.PANEL_BY_SITE_KEY) if hasattr(stage_k, "PANEL_BY_SITE_KEY") else site_keys)
        self.assertEqual(site_keys, {member.site_key for member in stage_k.PANEL_MEMBERS})
        self.assertEqual(len(lines) - 1, 270)


# ---------------------------------------------------------------------------
# Deterministic rebuild and serialization


class DeterministicRebuildTests(unittest.TestCase):
    def test_two_rebuilds_are_byte_identical(self) -> None:
        first = stage_k.build_synthetic_products()
        second = stage_k.build_synthetic_products()
        self.assertEqual(first[0], second[0])
        self.assertEqual(dict(first[1]), dict(second[1]))
        self.assertEqual(stage_k.check_synthetic(FIXTURES)["status"], "ok")

    def test_output_file_set_is_frozen(self) -> None:
        files, _, _ = stage_k.build_synthetic_products()
        self.assertEqual(set(files), set(stage_k.OUTPUT_FILES))
        self.assertEqual(
            set(files), {"sample_map.tsv", "normalized_panel.tsv", "site_observations.tsv",
                         "exclusions.tsv", "qc_manifest.json", "source_lock.json"}
        )

    def test_dataset_digest_is_defined_over_data_files(self) -> None:
        files, _, _ = stage_k.build_synthetic_products()
        source_lock = json.loads(files["source_lock.json"].decode("utf-8"))
        self.assertEqual(source_lock["schema"], stage_k.SOURCE_LOCK_SCHEMA)
        digests = {name: hashlib.sha256(files[name]).hexdigest() for name in stage_k.DATASET_FILES}
        expected = hashlib.sha256(
            (json.dumps({name: digests[name] for name in sorted(digests)}, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
        ).hexdigest()
        self.assertEqual(source_lock["dataset_sha256"], expected)
        self.assertEqual(
            {record["path"] for record in source_lock["data_files"]}, set(stage_k.DATASET_FILES)
        )
        for record in source_lock["data_files"]:
            self.assertEqual(record["sha256"], digests[record["path"]])
            self.assertEqual(record["bytes"], len(files[record["path"]]))

    def test_serialization_is_utf8_lf_with_fixed_float_format(self) -> None:
        files, _, _ = stage_k.build_synthetic_products()
        for name in ("sample_map.tsv", "normalized_panel.tsv", "site_observations.tsv", "exclusions.tsv"):
            raw = files[name]
            self.assertTrue(raw.endswith(b"\n"), name)
            self.assertNotIn(b"\r", raw, name)
            raw.decode("utf-8")
        number = re.compile(r"^-?[0-9]+\.[0-9]{6}$")
        header = files["normalized_panel.tsv"].decode("utf-8").splitlines()[0].split("\t")
        for line in files["normalized_panel.tsv"].decode("utf-8").splitlines()[1:]:
            cells = dict(zip(header, line.split("\t")))
            for key in ("log2_intensity", "baseline_log2", "relative_log2"):
                if cells[key]:
                    self.assertRegex(cells[key], number)

    def test_ordering_is_stable(self) -> None:
        peptides, sample_keys = _fixture_tables()
        built = _build(peptides, sample_keys)
        site_keys = [row.site.site_key for row in built.site_rows]
        self.assertEqual(site_keys, sorted(site_keys))
        panel_order = [(row.member.panel_id, row.sample.time_min, row.sample.replicate_index) for row in built.panel_rows]
        self.assertEqual(panel_order, sorted(panel_order))
        sample_keys_order = [record.sample_key for record in built.sample_map.records]
        self.assertEqual(
            sample_keys_order,
            [stage_k.sample_key_for(time_min, replicate) for time_min in stage_k.TIME_POINTS_MIN for replicate in range(1, 7)],
        )

    @requires_openpyxl
    def test_local_products_are_deterministic(self) -> None:
        peptides, sample_keys = _fixture_tables()
        shaped_keys = _ev2_shaped_sample_keys()
        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory)
            workbook = _write_ev2_shaped_xlsx(directory / "tiny.xlsx", peptides, shaped_keys)
            digest = hashlib.sha256(workbook.read_bytes()).hexdigest()
            first = stage_k.rebuild_local(
                workbook,
                output_dir=directory / "out1",
                license_ack="CC0-1.0",
                expected_sha256=digest,
                expected_bytes=workbook.stat().st_size,
            )
            second = stage_k.rebuild_local(
                workbook,
                output_dir=directory / "out2",
                license_ack="CC0-1.0",
                expected_sha256=digest,
                expected_bytes=workbook.stat().st_size,
            )
            self.assertEqual(first.digests, second.digests)
            self.assertEqual(first.dataset_sha256, second.dataset_sha256)
            for name in stage_k.OUTPUT_FILES:
                self.assertEqual(
                    (directory / "out1" / name).read_bytes(),
                    (directory / "out2" / name).read_bytes(),
                )
            self.assertEqual(set(first.files), set(stage_k.OUTPUT_FILES))
            self.assertIs(first.real_data, True)
            self.assertIs(first.local_only, True)
            self.assertEqual(first.network_used, False)


# ---------------------------------------------------------------------------
# No network access anywhere in the K-1 path


class NoNetworkTests(unittest.TestCase):
    def _imported_modules(self, path: Path) -> set[str]:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        modules: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    modules.add(node.module.split(".")[0])
        return modules

    def test_module_imports_no_network_library(self) -> None:
        self.assertFalse(self._imported_modules(MODULE_PATH) & FORBIDDEN_NETWORK_MODULES)

    def test_cli_imports_no_network_library(self) -> None:
        self.assertFalse(self._imported_modules(CLI_PATH) & FORBIDDEN_NETWORK_MODULES)

    def test_synthetic_rebuild_never_touches_sockets(self) -> None:
        with mock.patch.object(socket, "socket", side_effect=AssertionError("network access attempted")):
            with mock.patch.object(
                socket, "create_connection", side_effect=AssertionError("network access attempted")
            ):
                report = stage_k.check_synthetic(FIXTURES)
        self.assertEqual(report["status"], "ok")
        self.assertIs(report["network_used"], False)

    def test_source_lock_declares_no_network_and_local_only(self) -> None:
        files, _, _ = stage_k.build_synthetic_products()
        source_lock = json.loads(files["source_lock.json"].decode("utf-8"))
        self.assertIs(source_lock["network_used"], False)
        self.assertIs(source_lock["real_data"], False)
        self.assertIs(source_lock["contains_real_intensities"], False)
        self.assertIs(source_lock["local_only"], True)
        qc = json.loads(files["qc_manifest.json"].decode("utf-8"))
        self.assertIs(qc["parser"]["network_used"], False)
        self.assertIs(qc["claims"]["network_used"], False)


# ---------------------------------------------------------------------------
# Local EV2 refusal rules and CLI behaviour


class LocalModeRefusalTests(unittest.TestCase):
    def _fake_evidence(self, directory: Path) -> tuple[Path, str]:
        target = directory / "evidence.xlsx"
        target.write_bytes(b"self-authored synthetic stand-in for the local EV2 workbook")
        return target, hashlib.sha256(target.read_bytes()).hexdigest()

    def test_api_refuses_without_license_ack(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory)
            evidence, digest = self._fake_evidence(directory)
            output = directory / "out"
            with _assert_contract_error(self, "E-REF-001"):
                stage_k.rebuild_local(
                    evidence, output_dir=output, license_ack=None, expected_sha256=digest
                )
            with _assert_contract_error(self, "E-REF-001"):
                stage_k.rebuild_local(
                    evidence, output_dir=output, license_ack="CC-BY-4.0", expected_sha256=digest
                )
            self.assertFalse(output.exists())

    def test_api_refuses_without_path_or_sha(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory)
            evidence, digest = self._fake_evidence(directory)
            with _assert_contract_error(self, "E-REF-001"):
                stage_k.rebuild_local(
                    None, output_dir=directory / "out", license_ack="CC0-1.0", expected_sha256=digest
                )
            with _assert_contract_error(self, "E-REF-001"):
                stage_k.rebuild_local(
                    evidence, output_dir=directory / "out", license_ack="CC0-1.0", expected_sha256=None
                )
            self.assertFalse((directory / "out").exists())

    def test_api_refuses_on_sha_mismatch_before_writing(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory)
            evidence, _ = self._fake_evidence(directory)
            output = directory / "out"
            with _assert_contract_error(self, "E-REF-001"):
                stage_k.rebuild_local(
                    evidence,
                    output_dir=output,
                    license_ack="CC0-1.0",
                    expected_sha256="0" * 64,
                )
            self.assertFalse(output.exists())

    def test_api_refuses_output_inside_repository(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory)
            evidence, digest = self._fake_evidence(directory)
            for target in (
                ROOT / "private" / "stage_k_local_should_not_exist",
                ROOT,
            ):
                with _assert_contract_error(self, "E-REF-001"):
                    stage_k.rebuild_local(
                        evidence,
                        output_dir=target,
                        license_ack="CC0-1.0",
                        expected_sha256=digest,
                    )
            self.assertFalse((ROOT / "private" / "stage_k_local_should_not_exist").exists())

    def test_api_refuses_non_empty_output_without_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory)
            evidence, digest = self._fake_evidence(directory)
            output = directory / "out"
            output.mkdir()
            (output / "existing.txt").write_text("keep me", encoding="utf-8")
            with _assert_contract_error(self, "E-REF-001"):
                stage_k.rebuild_local(
                    evidence,
                    output_dir=output,
                    license_ack="CC0-1.0",
                    expected_sha256=digest,
                )

    def test_cli_refuses_without_required_local_flags(self) -> None:
        cases = [
            (["--evidence", "/tmp/definitely-not-here.xlsx"], "output_required"),
            (["--output", "/tmp/k1_out"], "evidence_path_required"),
            (["--evidence", "/tmp/definitely-not-here.xlsx", "--output", "/tmp/k1_out"], "license_ack_required"),
            (
                ["--evidence", "/tmp/definitely-not-here.xlsx", "--output", "/tmp/k1_out", "--ack-license", "CC0-1.0"],
                "sha256_required",
            ),
            (["--check"], "synthetic_required"),
            (["--check", "--synthetic", "--evidence", "/tmp/x"], "mode_conflict"),
            ([], "mode_required"),
        ]
        for arguments, expected_error in cases:
            completed = _run_cli(arguments)
            self.assertEqual(completed.returncode, 2, (arguments, completed.stderr, completed.stdout))
            payload = _json_stdout(completed)
            self.assertEqual(payload["exit_code"], 2)
            self.assertEqual(payload["error"], expected_error, arguments)
            self.assertIs(payload["network_used"], False)

    def test_cli_refuses_wrong_license_or_nonexistent_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory)
            evidence, digest = self._fake_evidence(directory)
            completed = _run_cli(
                [
                    "--evidence", str(evidence),
                    "--output", str(directory / "out"),
                    "--ack-license", "CC-BY-4.0",
                    "--sha256", digest,
                ]
            )
            self.assertEqual(completed.returncode, 2)
            self.assertEqual(_json_stdout(completed)["error"], "refused_or_invalid")
            self.assertFalse((directory / "out").exists())
            completed = _run_cli(
                [
                    "--evidence", str(directory / "missing.xlsx"),
                    "--output", str(directory / "out"),
                    "--ack-license", "CC0-1.0",
                    "--sha256", digest,
                ]
            )
            self.assertEqual(completed.returncode, 2)


# ---------------------------------------------------------------------------
# Site-key provenance and optional FeIMAC sensitivity metadata


class ProvenanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        peptides, sample_keys = _fixture_tables()
        cls.built = _build(peptides, sample_keys)

    def test_source_rows_are_recorded_per_aggregated_cell(self) -> None:
        row = _site_row(self.built, "P29353_Y427", "k1.t00.r1")
        self.assertEqual(len(row.cell.source_rows), 3)
        self.assertEqual(list(row.cell.source_rows), sorted(row.cell.source_rows))
        self.assertEqual(len(set(row.cell.source_rows)), 3)
        for number in row.cell.source_rows:
            self.assertIsInstance(number, int)
            self.assertGreater(number, 1)
        plain = _site_row(self.built, "P00533_Y1110", "k1.t00.r1")
        self.assertEqual(len(plain.cell.source_rows), 1)

    def test_site_key_provenance_is_declared(self) -> None:
        site_key = self.built.source_lock["site_key"]
        self.assertIn("accession", site_key["format"])
        self.assertEqual(site_key["enrichment_method"], "SYNTHETIC_R2HaPpY")
        self.assertIn("mod_position_in_protein", site_key["position_numbering"])
        self.assertIs(site_key["original_ref_recorded"], True)
        self.assertIs(self.built.qc_manifest["aggregation"]["source_rows_recorded"], True)
        columns = stage_k.SITE_OBSERVATION_COLUMNS
        self.assertIn("source_rows", columns)
        self.assertIn("source_rows", stage_k.NORMALIZED_PANEL_COLUMNS)

    @requires_openpyxl
    def test_feimac_sensitivity_is_metadata_only(self) -> None:
        peptides, _ = _fixture_tables()
        sample_keys = _ev2_shaped_sample_keys()
        extra = {
            stage_k.FEIMAC_SHEET_PEPTIDES: [
                list(stage_k.PEPTIDE_COLUMNS),
                *[[f"PV{index}"] * len(stage_k.PEPTIDE_COLUMNS) for index in range(3)],
            ],
            stage_k.FEIMAC_SHEET_SITES: [
                list(stage_k.SITE_COLUMNS),
                *[[f"SV{index}"] * len(stage_k.SITE_COLUMNS) for index in range(2)],
            ],
        }
        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory)
            workbook = _write_ev2_shaped_xlsx(
                directory / "tiny.xlsx", peptides, sample_keys, extra_sheets=extra
            )
            digest = hashlib.sha256(workbook.read_bytes()).hexdigest()
            report = stage_k.rebuild_local(
                workbook,
                output_dir=directory / "out",
                license_ack="CC0-1.0",
                expected_sha256=digest,
                expected_bytes=workbook.stat().st_size,
                include_feimac_sensitivity=True,
            )
            qc = json.loads((directory / "out" / "qc_manifest.json").read_text(encoding="utf-8"))
            feimac = qc["sensitivity"]["feimac"]
            self.assertIs(feimac["evaluated"], True)
            self.assertEqual(feimac["peptide_rows"], 3)
            self.assertGreaterEqual(feimac["peptide_unique_site_keys"], 1)
            self.assertEqual(feimac["site_table_rows"], 2)
            self.assertIs(feimac["used_in_main_dataset"], False)
            self.assertIs(feimac["independent_replicates"], False)
            # The main dataset counts are unaffected by the sensitivity sheet.
            self.assertEqual(report.counts["samples"], 30)
            self.assertEqual(report.counts["panel_cells"], 270)


# ---------------------------------------------------------------------------
# Read-only xlsx parsing and local-mode plumbing on an EV2-shaped workbook


@requires_openpyxl
class XlsxParsingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.peptide_records, cls.sample_key_records = _fixture_tables()

    def test_evidence_rows_stream_equivalently_to_committed_tsv(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            workbook = _write_ev2_shaped_xlsx(
                Path(raw_directory) / "tiny.xlsx",
                self.peptide_records,
                _ev2_shaped_sample_keys(),
            )
            rows = tuple(
                stage_k.iter_evidence_rows(
                    workbook,
                    sheet=stage_k.EVIDENCE_SHEET_PEPTIDES,
                    columns=stage_k.PEPTIDE_COLUMNS,
                )
            )
            self.assertEqual(len(rows), len(self.peptide_records))
            for index, row in enumerate(rows):
                expected = self.peptide_records[index]
                self.assertEqual(row.values["condition"], expected["condition"])
                self.assertEqual(row.values["replicate"], expected["replicate"])
                self.assertEqual(row.values["sample_name"], expected["sample_name"])
                self.assertEqual(row.values["reference"], expected["reference"])
                self.assertEqual(row.values["ref"], expected["ref"])
                self.assertEqual(
                    float(row.values["mod_position_in_protein"]),
                    float(expected["mod_position_in_protein"]),
                )

    def test_sample_key_sheet_with_blank_header_row_and_notes(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            workbook = _write_ev2_shaped_xlsx(
                Path(raw_directory) / "tiny.xlsx",
                self.peptide_records,
                _ev2_shaped_sample_keys(),
            )
            rows = stage_k.read_evidence_table(
                workbook,
                sheet=stage_k.EVIDENCE_SHEET_SAMPLE_KEY,
                columns=stage_k.SAMPLE_KEY_COLUMNS,
                allow_extra_columns=True,
            )
            self.assertEqual(len(rows), 34)
            self.assertEqual(rows[0].values["experiment"], "HeLaEGFtimecourse")
            self.assertEqual(rows[0].values["condition"], "untreated")

    def test_missing_worksheet_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            workbook = _write_ev2_shaped_xlsx(
                Path(raw_directory) / "tiny.xlsx",
                self.peptide_records,
                _ev2_shaped_sample_keys(),
                peptide_sheet="different sheet",
            )
            with _assert_contract_error(self, "E-REF-001"):
                tuple(
                    stage_k.iter_evidence_rows(
                        workbook,
                        sheet=stage_k.EVIDENCE_SHEET_PEPTIDES,
                        columns=stage_k.PEPTIDE_COLUMNS,
                    )
                )

    def test_column_drift_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            workbook = _write_ev2_shaped_xlsx(
                Path(raw_directory) / "tiny.xlsx",
                self.peptide_records,
                _ev2_shaped_sample_keys(),
            )
            from openpyxl import load_workbook

            loaded = load_workbook(workbook)
            sheet = loaded[stage_k.EVIDENCE_SHEET_PEPTIDES]
            sheet.cell(row=1, column=2).value = "replicate_id"
            loaded.save(workbook)
            with _assert_contract_error(self, "E-SCHEMA-001"):
                tuple(
                    stage_k.iter_evidence_rows(
                        workbook,
                        sheet=stage_k.EVIDENCE_SHEET_PEPTIDES,
                        columns=stage_k.PEPTIDE_COLUMNS,
                    )
                )

    def test_local_mode_succeeds_on_ev2_shaped_workbook(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory)
            workbook = _write_ev2_shaped_xlsx(
                directory / "tiny.xlsx",
                self.peptide_records,
                _ev2_shaped_sample_keys(),
            )
            digest = hashlib.sha256(workbook.read_bytes()).hexdigest()
            report = stage_k.rebuild_local(
                workbook,
                output_dir=directory / "out",
                license_ack="CC0-1.0",
                expected_sha256=digest,
                expected_bytes=workbook.stat().st_size,
            )
            self.assertEqual(set(report.files), set(stage_k.OUTPUT_FILES))
            self.assertEqual(report.counts["samples"], 30)
            self.assertEqual(report.counts["panel_cells"], 270)
            self.assertEqual(report.counts["panel_members"], 9)
            source_lock = json.loads((directory / "out" / "source_lock.json").read_text())
            self.assertIs(source_lock["real_data"], True)
            self.assertIs(source_lock["contains_real_intensities"], True)
            self.assertIs(source_lock["local_only"], True)
            self.assertEqual(source_lock["evidence"]["sha256"], digest)
            self.assertEqual(source_lock["evidence"]["bytes"], workbook.stat().st_size)
            self.assertEqual(source_lock["license"]["id"], "CC0-1.0")
            self.assertIs(source_lock["license"]["acknowledged"], True)
            self.assertIs(source_lock["preprocessing"]["protein_adjusted"], False)
            self.assertEqual(report.dataset_sha256, source_lock["dataset_sha256"])

    def test_cli_local_mode_writes_products(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory)
            workbook = _write_ev2_shaped_xlsx(
                directory / "tiny.xlsx",
                self.peptide_records,
                _ev2_shaped_sample_keys(),
            )
            digest = hashlib.sha256(workbook.read_bytes()).hexdigest()
            completed = _run_cli(
                [
                    "--evidence", str(workbook),
                    "--output", str(directory / "out"),
                    "--ack-license", "CC0-1.0",
                    "--sha256", digest,
                    "--expected-bytes", str(workbook.stat().st_size),
                ]
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            payload = _json_stdout(completed)
            self.assertTrue(payload["ok"])
            self.assertIs(payload["network_used"], False)
            self.assertIs(payload["local_only"], True)
            self.assertIs(payload["real_data"], True)
            self.assertEqual(set(payload["files"]), set(stage_k.OUTPUT_FILES))
            self.assertTrue((directory / "out" / "normalized_panel.tsv").is_file())


# Imported late so the module-level name is available without shadowing stdlib.
import math  # noqa: E402  (kept after the stage-k import block)


if __name__ == "__main__":
    unittest.main()
