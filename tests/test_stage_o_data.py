"""Tests for the Stage O-1 PRISM/DepMap data layer and outer splits.

The tests pin the properties ``docs/design/stage-o-multi-module-pathways.md``
§2 and §6 require from O-1:

* the six local-only PRISM 19Q4 / DepMap 19Q4 inputs are parsed with closed
  headers; the matrix joins the treatment annotation by ``column_name`` and the
  dose is never guessed from the column-name text;
* the long table uses the frozen key
  ``(depmap_id, compound_id, screen_id, dose_uM)`` with unique keys, NA
  preserved and never zero-filled, and replicate matrix columns that share one
  canonical key (the MTS010 redo plates, the alias batches) median-collapsed
  with the contributing Broad IDs/plates recorded;
* control barcodes, STR-failed and ambiguous rows, non-finite/non-positive
  doses and empty cell lines/conditions are excluded with per-reason audit
  counts;
* a mutation-table absence is ``NO_RECORD`` (never wild type), silent
  variants do not create a status, and the cell records carry
  ``mutation_coverage_known=False``;
* the cell-line split is grouped by DepMap ID and stratified by tissue plus the
  six frozen BRAF/KRAS/NRAS/PIK3CA/RB1/TP53 statuses; the drug split is grouped
  by canonical chemical entity, so every alias/batch/salt/screen of one entity
  lands in one fold; both train/validation intersections are zero and the
  assignment is deterministic under input reordering and reload;
* real PRISM/DepMap bytes stay local-only: repository paths and URLs are
  refused, no network module is imported and loading works with sockets
  disabled;
* the committed fixture is self-authored deterministic CC0 data with pinned
  bytes/digests and no real PRISM/DepMap identifiers.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import socket
from unittest import mock

import numpy as np
import pytest

from cytoweave.errors import ContractError

import cytoweave.stage_o_data as module


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "stage_o_data"
MODULE_PATH = ROOT / "src" / "cytoweave" / "stage_o_data.py"
REAL_DATA_ROOT = Path("/Users/letiangao/aivc_data/stage_n")

#: Pinned byte digests of the committed self-authored fixture.  A deliberate
#: regeneration must update these pins in the same change; silent drift fails.
PINNED_MANIFEST_SHA256 = "ed458d976e9735f23dfaecb957a5155a5540d01d7e4c5650fe8bced6c7b70bd1"
PINNED_CONTENT_DIGEST = "82913c336465a7acfc9887dcf0bcd19e186d91f119b7f71b85fa92262b8b793a"
PINNED_FILE_DIGESTS = {
    "README.md": "71fb8105804ad1df981554ad27c618a3b55fa63146a07b8c699a751356d5348f",
    "depmap/CCLE_expression.csv": "39a1eed82b98997e5cb2c2e49d7aa4c25d2d5a755005778ad3981d84daade0a1",
    "depmap/CCLE_mutations.csv": "7d329488dcb857e66cda9d684bf172c1afda1993424b31f1734db2e1e1dc3d17",
    "depmap/README": "a1922a15ccd35128f036c38684e4f572fa279d3b63d024249a933e09bc300862",
    "depmap/sample_info.csv": "35f4e1f9e87ed0e646cb4dbf3f2d300e918fadcab100f5d46d708e8042cb6f06",
    "prism/secondary-screen-cell-line-info.csv": "8e64586feb73597c17a68a77459c0dfb9f7d6995a6286aa86cf89e1d6b52b309",
    "prism/secondary-screen-readme.txt": "77eff86041dd177eca4d6c4182817799766632fa4c5cfb0eff75aaa69152dad4",
    "prism/secondary-screen-replicate-collapsed-logfold-change.csv": "723f41e1be0d11f22d059a5129fe4d838b2a69988027efcfc78df09d3bf08d32",
    "prism/secondary-screen-replicate-collapsed-treatment-info.csv": "c5f0c0d47e8961d97894c65bb399bebec023a7fefd179683a1b78ba2a292dd2d",
}

PINNED_COUNTS = {
    "matrix_rows": 21,
    "matrix_columns": 43,
    "matrix_points": 903,
    "cell_rows_included": 19,
    "cell_rows_excluded": 2,
    "treatment_columns": 43,
    "treatment_columns_included": 39,
    "conditions": 35,
    "collapsed_columns": 4,
    "parallel_conditions": 4,
    "parallel_columns": 8,
    "cells": 19,
    "compounds": 10,
    "long_rows": 665,
    "observed": 663,
    "missing": 2,
    "cell_train": 14,
    "cell_validation": 5,
    "drug_train": 7,
    "drug_validation": 3,
    "cell_strata": 11,
    "single_cell_strata": 6,
}

FORBIDDEN_NETWORK_MODULES = frozenset(
    {"socket", "urllib", "http", "requests", "ftplib", "smtplib", "ssl", "aiohttp", "httpx"}
)
REAL_ID_PATTERN = r"\bACH-0\d{5}\b"


# ---------------------------------------------------------------------------
# Helpers


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _read_bytes(path: Path) -> bytes:
    return path.read_bytes()


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _copy_fixture(destination: Path) -> Path:
    target = destination / "fixture"
    shutil.copytree(FIXTURES, target)
    return target


def _load_fixture_copy(directory: Path) -> module.StageODataset:
    return module.load_dataset(
        directory,
        real_data=False,
        allow_repository_path=True,
    )


def _rewrite_csv(path: Path, rows: list[list[str]]) -> None:
    buffer = io.StringIO()
    writer = csv.writer(buffer, delimiter=",", lineterminator="\n")
    for row in rows:
        writer.writerow(row)
    path.write_bytes(buffer.getvalue().encode("utf-8"))


def _read_csv(path: Path) -> list[list[str]]:
    return list(csv.reader(io.StringIO(path.read_text(encoding="utf-8"))))


def _codes(caught: pytest.ExceptionInfo[ContractError]) -> list[str]:
    return [diagnostic.code for diagnostic in caught.value.report.errors]


def _audit(caught: pytest.ExceptionInfo[ContractError]) -> str:
    return json.dumps(
        [
            {"code": item.code, "path": item.path}
            for item in caught.value.report.errors
        ],
        sort_keys=True,
    )


# ---------------------------------------------------------------------------
# Module-scope artefacts


@pytest.fixture(scope="module")
def dataset() -> module.StageODataset:
    return module.load_fixture_dataset()


@pytest.fixture(scope="module")
def audit(dataset: module.StageODataset) -> dict:
    return module.audit_dataset(dataset)


# ---------------------------------------------------------------------------
# Committed fixture: self-authored, deterministic, pinned, no real identifiers


def test_fixture_manifest_schema_and_pinned_digests() -> None:
    manifest_path = FIXTURES / "manifest.json"
    raw = _read_bytes(manifest_path)
    assert _sha256_bytes(raw) == PINNED_MANIFEST_SHA256
    manifest = _read_json(manifest_path)
    assert manifest["schema"] == module.FIXTURE_SCHEMA
    assert manifest["fixture_id"] == module.FIXTURE_ID
    assert manifest["fixture_version"] == module.FIXTURE_VERSION
    assert manifest["license"] == "CC0-1.0"
    assert manifest["network_used"] is False
    assert manifest["real_data"] is False
    assert manifest["content_digest"] == PINNED_CONTENT_DIGEST
    assert manifest["content_digest"] == module.stable_digest({
        "files": [
            {"path": item["path"], "bytes": item["bytes"], "sha256": item["sha256"]}
            for item in manifest["files"]
        ]
    })
    assert manifest["counts"]["cells"] == PINNED_COUNTS["cells"]
    assert manifest["counts"]["conditions"] == PINNED_COUNTS["conditions"]
    assert set(manifest["semantics"]) >= {
        "long_table_key", "compound_identity", "missing_values",
        "screen_policy", "cell_split", "drug_split", "mutation_absence",
        "expression_scale", "seed", "validation_fraction",
    }


def test_fixture_files_match_manifest_and_pinned_bytes() -> None:
    manifest = _read_json(FIXTURES / "manifest.json")
    assert {item["path"] for item in manifest["files"]} == set(PINNED_FILE_DIGESTS)
    for item in manifest["files"]:
        path = FIXTURES / item["path"]
        raw = _read_bytes(path)
        assert item["bytes"] == len(raw)
        assert item["sha256"] == _sha256_bytes(raw)
        assert item["sha256"] == PINNED_FILE_DIGESTS[item["path"]]


def test_fixture_contains_declared_edge_cases() -> None:
    treatment = _read_csv(FIXTURES / "prism" / module.TREATMENT_FILENAME)
    header, rows = treatment[0], treatment[1:]
    assert header == list(module.TREATMENT_COLUMNS)
    doses = {row[header.index("dose")] for row in rows}
    assert {"0", "-1", "NA", "0.01"} <= doses
    assert any(
        row[header.index("broad_id")] == module._FIXTURE_CONTROL_BROAD_ID
        for row in rows
    )
    matrix = _read_csv(FIXTURES / "prism" / module.MATRIX_FILENAME)
    matrix_row_names = [row[0] for row in matrix[1:]]
    assert "ACH-900090_FAILED_STR" in matrix_row_names
    assert "CONTROL_POOL" in matrix_row_names
    mutations = _read_csv(FIXTURES / "depmap" / module.MUTATIONS_FILENAME)
    assert mutations[0] == list(module.MUTATION_COLUMNS)
    assert any(
        row[mutations[0].index("isTCGAhotspot")] == "True" for row in mutations[1:]
    )
    assert any(
        row[mutations[0].index("Variant_Classification")] == "Silent"
        for row in mutations[1:]
    )


def test_fixture_has_no_real_prism_or_depmap_identifiers() -> None:
    import re

    for path in FIXTURES.rglob("*"):
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="strict")
        assert re.search(REAL_ID_PATTERN, text) is None, path
        assert "aivc_data" not in text
        assert "stage_n" not in text


def test_fixture_writer_is_deterministic(tmp_path: Path) -> None:
    manifest = module.write_synthetic_fixture(tmp_path / "fixture")
    committed = _read_json(FIXTURES / "manifest.json")
    assert manifest == committed
    for item in committed["files"]:
        regenerated = (tmp_path / "fixture" / item["path"]).read_bytes()
        assert regenerated == _read_bytes(FIXTURES / item["path"])
    assert (tmp_path / "fixture" / "manifest.json").read_bytes() == _read_bytes(
        FIXTURES / "manifest.json"
    )


# ---------------------------------------------------------------------------
# Provenance and dataset boundary


def test_fixture_provenance_is_frozen_and_offline(dataset: module.StageODataset) -> None:
    provenance = dataset.provenance
    assert dataset.snapshot_id == module.SNAPSHOT_ID
    assert provenance.schema == module.PROVENANCE_SCHEMA
    assert provenance.real_data is False
    assert provenance.network_used is False
    assert provenance.reader_version == module.READER_VERSION
    assert provenance.snapshot_date == module.SNAPSHOT_DATE
    assert provenance.license_id == "CC0-1.0"
    roles = {item.role for item in provenance.files}
    assert {
        "prism_logfold_change",
        "prism_treatment_info",
        "prism_cell_line_info",
        "depmap_sample_info",
        "depmap_expression",
        "depmap_mutations",
        "prism_readme",
        "depmap_readme",
    } <= roles
    for item in provenance.files:
        path = FIXTURES / item.path
        assert item.bytes == len(path.read_bytes())
        assert item.sha256 == _sha256_bytes(path.read_bytes())
    assert dataset.digest == dataset.digest_value
    assert len(dataset.digest) == 64


def test_dataset_reload_is_deterministic(dataset: module.StageODataset) -> None:
    again = module.load_fixture_dataset()
    assert again.digest == dataset.digest
    assert again.table.digest == dataset.table.digest
    assert again.splits.digest == dataset.splits.digest
    assert module.audit_dataset(again) == module.audit_dataset(dataset)


# ---------------------------------------------------------------------------
# Long response table: schema, key, NA and the dose join


def test_long_table_schema_shape_and_key(dataset: module.StageODataset) -> None:
    table = dataset.table
    assert table.schema == module.LONG_TABLE_SCHEMA
    assert module.LONG_TABLE_COLUMNS == (
        "depmap_id", "compound_id", "screen_id", "dose_uM", "log2_fold_change"
    )
    assert module.LONG_TABLE_PROVENANCE_COLUMNS == ("broad_ids", "compound_plates")
    assert table.cell_ids == tuple(sorted(table.cell_ids))
    assert table.shape == (PINNED_COUNTS["cells"], PINNED_COUNTS["conditions"])
    assert table.row_count == PINNED_COUNTS["long_rows"]
    keys = [condition.key for condition in table.conditions]
    assert len(set(keys)) == len(keys) == PINNED_COUNTS["conditions"]
    assert keys == sorted(keys)
    assert table.observed_count == PINNED_COUNTS["observed"]
    assert table.missing_count == PINNED_COUNTS["missing"]
    assert table.observed_count + table.missing_count == table.row_count
    assert table.values.flags.writeable is False
    for condition in table.conditions:
        assert condition.column_count >= 1
        assert condition.compound_id == module.canonical_compound_id(condition.broad_ids[0])


def test_long_table_na_preserved_and_never_zero_filled(dataset: module.StageODataset) -> None:
    table = dataset.table
    # Both alias batches published NA for this key: the collapsed value stays NA.
    assert np.isnan(table.lookup("ACH-900003", "BRD-K90000001", "HTS900", 0.01))
    # One of two alias batches is NA: the observed value survives unchanged.
    assert table.lookup("ACH-900002", "BRD-K90000001", "HTS900", 0.01) == pytest.approx(0.6)
    # A single-column NA stays NA rather than becoming zero.
    assert np.isnan(table.lookup("ACH-900002", "BRD-K90000002", "HTS900", 10.0))
    records = table.to_records()
    assert sum(1 for record in records if record["log2_fold_change"] is None) == 2
    assert table.missing_count == dataset.audit["observations"]["missing"] == 2
    assert dataset.audit["matrix"]["missing_values"] == 4
    assert np.isnan(table.values).sum() == table.missing_count
    # A published NA is never counted as an observation.
    assert table.observed_count == int(np.isfinite(table.values).sum())


def test_long_table_dose_joined_from_treatment_not_column_name(
    dataset: module.StageODataset,
) -> None:
    # The TOP1 fixture column's column-name dose segment is deliberately "999"
    # while its treatment dose is 10.0 uM; a column-name parse would miss it.
    for condition in dataset.table.conditions:
        if condition.compound_id != "BRD-K90000005" or condition.dose_uM != 10.0:
            continue
        break
    else:  # pragma: no cover - fixture guarantee
        raise AssertionError("fixture TOP1 10 uM condition missing")
    assert dataset.table.lookup("ACH-900004", "BRD-K90000005", "HTS900", 10.0) == pytest.approx(
        0.123456
    )
    assert dataset.table.doses_uM == (0.01, 0.1, 1.0, 10.0)
    assert 999.0 not in dataset.table.doses_uM


def test_long_table_alias_batches_median_collapsed_with_provenance(
    dataset: module.StageODataset,
) -> None:
    conditions = [
        item for item in dataset.table.conditions
        if item.compound_id == "BRD-K90000001"
    ]
    assert len(conditions) == 4
    for condition in conditions:
        assert condition.column_count == 2
        assert len(condition.broad_ids) == 2
        assert len(condition.compound_plates) == 2
    assert dataset.table.lookup("ACH-900001", "BRD-K90000001", "HTS900", 0.01) == pytest.approx(
        0.3
    )
    compound = next(
        item for item in dataset.compounds if item.compound_id == "BRD-K90000001"
    )
    assert compound.broad_ids == (
        "BRD-K90000001-001-01-1",
        "BRD-K90000001-002-01-1",
    )
    assert compound.batches == ("001", "002")
    assert compound.salts == ("01",)
    assert compound.lots == ("1",)
    condition = conditions[0]
    assert dataset.table.condition_index(
        condition.compound_id, condition.screen_id, condition.dose_uM
    ) >= 0
    assert len(condition.targets) == 2


def test_long_table_screen_redo_is_a_separate_condition(
    dataset: module.StageODataset,
) -> None:
    redo_conditions = [
        item for item in dataset.table.conditions if item.is_redo
    ]
    assert len(redo_conditions) == 4
    assert {item.screen_id for item in redo_conditions} == {module.REDO_SCREEN_ID}
    compound = next(
        item for item in dataset.compounds if item.compound_id == "BRD-K90000006"
    )
    assert compound.screens == ("HTS900", "MTS010")
    assert compound.is_redo is True
    assert compound.broad_ids == (
        "BRD-K90000006-001-01-1",
        "BRD-K90000006-001-02-2",
    )
    # Screens are never pooled pointwise: every key carries exactly one screen.
    keys = {(item.compound_id, item.screen_id, item.dose_uM) for item in dataset.table.conditions}
    assert len(keys) == len(dataset.table.conditions)


def test_long_table_condition_column_counts_account_for_columns(
    dataset: module.StageODataset,
) -> None:
    audit = dataset.audit
    total_columns = sum(item.column_count for item in dataset.table.conditions)
    assert total_columns == audit["conditions"]["included_columns"]
    assert (
        audit["conditions"]["included_columns"]
        - audit["conditions"]["conditions"]
        == audit["conditions"]["collapsed_columns"]
        == sum(item.column_count - 1 for item in dataset.table.conditions)
    )
    assert audit["conditions"]["parallel_measurement_columns"] == sum(
        item.column_count
        for item in dataset.table.conditions
        if item.column_count > 1
    )
    assert sum(
        1 for item in dataset.table.conditions if item.column_count > 1
    ) == audit["conditions"]["parallel_measurement_conditions"]


def test_long_table_lookup_errors_are_contract_errors(dataset: module.StageODataset) -> None:
    with pytest.raises(ContractError) as caught:
        dataset.table.lookup("ACH-999999", "BRD-K90000001", "HTS900", 0.01)
    assert _codes(caught) == ["E-REF-001"]
    with pytest.raises(ContractError) as caught:
        dataset.table.lookup("ACH-900001", "BRD-K90000001", "HTS900", 123.0)
    assert _codes(caught) == ["E-REF-001"]


# ---------------------------------------------------------------------------
# Audit counts: exclusions, stage accounting and JSON output


def test_audit_exclusion_counts_are_pinned(audit: dict) -> None:
    assert audit["schema"] == module.AUDIT_SCHEMA
    assert audit["matrix"]["rows"] == PINNED_COUNTS["matrix_rows"]
    assert audit["matrix"]["columns"] == PINNED_COUNTS["matrix_columns"]
    assert audit["matrix"]["points"] == PINNED_COUNTS["matrix_points"]
    assert audit["cell_rows"] == {
        "total": PINNED_COUNTS["matrix_rows"],
        "excluded": {"control_barcode": 1, "failed_str_profiling": 1},
        "excluded_total": PINNED_COUNTS["cell_rows_excluded"],
        "excluded_points": {
            "control_barcode": PINNED_COUNTS["matrix_columns"],
            "failed_str_profiling": PINNED_COUNTS["matrix_columns"],
        },
        "included": PINNED_COUNTS["cell_rows_included"],
        "no_observation": 0,
    }
    assert audit["treatment_columns"]["total"] == PINNED_COUNTS["treatment_columns"]
    assert audit["treatment_columns"]["included"] == PINNED_COUNTS["treatment_columns_included"]
    assert audit["treatment_columns"]["excluded"] == {
        "control_barcode": 1,
        "missing_dose": 1,
        "nonpositive_dose": 2,
    }
    assert audit["treatment_columns"]["absent_from_matrix"] == 0
    assert audit["treatment_columns"]["matrix_columns_without_treatment"] == 0


def test_audit_stage_accounting_is_consistent(audit: dict) -> None:
    observations = audit["observations"]
    assert observations["long_rows"] == PINNED_COUNTS["long_rows"]
    assert observations["observed"] == PINNED_COUNTS["observed"]
    assert observations["missing"] == PINNED_COUNTS["missing"]
    assert (
        observations["observed"] + observations["missing"]
        == observations["long_rows"]
    )
    assert observations["missing_fraction"] == pytest.approx(
        PINNED_COUNTS["missing"] / PINNED_COUNTS["long_rows"], abs=1e-6
    )
    conditions = audit["conditions"]
    assert conditions["conditions"] == PINNED_COUNTS["conditions"]
    assert conditions["included_columns"] == PINNED_COUNTS["treatment_columns_included"]
    assert conditions["collapsed_columns"] == PINNED_COUNTS["collapsed_columns"]
    assert conditions["parallel_measurement_conditions"] == PINNED_COUNTS["parallel_conditions"]
    assert conditions["parallel_measurement_columns"] == PINNED_COUNTS["parallel_columns"]
    assert conditions["empty_conditions"] == 0
    assert conditions["median_absolute_within_group_spread"] is not None
    assert conditions["max_absolute_within_group_spread"] >= conditions[
        "median_absolute_within_group_spread"
    ]


def test_audit_cell_and_compound_counts(audit: dict) -> None:
    assert audit["cells"]["included"] == PINNED_COUNTS["cells"]
    assert audit["cells"]["by_tissue"] == {
        "breast": 1,
        "central_nervous_system": 1,
        "colorectal": 3,
        "lung": 8,
        "ovary": 1,
        "pancreas": 2,
        "skin": 3,
    }
    assert audit["cells"]["mutation_coverage_known"] is False
    assert audit["cells"]["expression_available"] == 18
    assert audit["cells"]["expression_missing_values"] == 8
    assert audit["cells"]["by_gene_status"]["BRAF"]["HOTSPOT"] == 3
    assert audit["cells"]["by_gene_status"]["TP53"]["DELETERIOUS"] == 2
    assert audit["compounds"]["included"] == PINNED_COUNTS["compounds"]
    assert audit["compounds"]["broad_ids"] == 12
    assert audit["compounds"]["multi_broad_compounds"] == 2
    assert audit["compounds"]["missing_moa"] == 1
    assert audit["compounds"]["with_moa"] == 9
    assert audit["compounds"]["redo_compounds"] == 1
    assert audit["compounds"]["name_alias_groups"] == {
        "syn-alias-compound": ["BRD-K90000008", "BRD-K90000009"]
    }
    assert audit["screens"]["conditions"] == {"HTS900": 31, "MTS010": 4}
    assert audit["screens"]["redo_conditions"] == 4


def test_audit_input_files_carry_provenance_hashes(audit: dict) -> None:
    inputs = audit["input_files"]
    assert set(inputs) == {
        "prism_logfold_change",
        "prism_treatment_info",
        "prism_cell_line_info",
        "depmap_sample_info",
        "depmap_expression",
        "depmap_mutations",
        "prism_readme",
        "depmap_readme",
    }
    for role, item in inputs.items():
        assert item["path"].startswith(("prism/", "depmap/"))
        assert item["sha256"] == PINNED_FILE_DIGESTS[item["path"]]
        assert item["bytes"] == len((FIXTURES / item["path"]).read_bytes())
    assert audit["mutations"]["rows_scanned"] == 28
    assert audit["mutations"]["state_gene_rows"] == 28
    assert audit["expression"]["cells_in_file"] == 18
    assert audit["expression"]["missing_values"] == 2


def test_audit_is_json_serializable(audit: dict) -> None:
    text = json.dumps(audit, sort_keys=True, allow_nan=False)
    assert json.loads(text) == audit


# ---------------------------------------------------------------------------
# Splits: grouping, stratification, zero leakage, determinism


def test_splits_have_zero_intersection_and_cover_the_dataset(
    dataset: module.StageODataset,
) -> None:
    splits = dataset.splits
    assert splits.cell_intersection == 0
    assert splits.drug_intersection == 0
    assert set(splits.cell.train_ids) | set(splits.cell.validation_ids) == set(
        dataset.table.cell_ids
    )
    assert not set(splits.cell.train_ids) & set(splits.cell.validation_ids)
    assert set(splits.drug.train_compounds) | set(splits.drug.validation_compounds) == {
        item.compound_id for item in dataset.compounds
    }
    assert not set(splits.drug.train_compounds) & set(splits.drug.validation_compounds)
    assert splits.cell.n_train == PINNED_COUNTS["cell_train"]
    assert splits.cell.n_validation == PINNED_COUNTS["cell_validation"]
    assert splits.drug.n_train == PINNED_COUNTS["drug_train"]
    assert splits.drug.n_validation == PINNED_COUNTS["drug_validation"]


def test_cell_split_is_grouped_by_depmap_id_and_stratified(
    dataset: module.StageODataset,
) -> None:
    split = dataset.splits.cell
    assert split.strategy == module.CELL_SPLIT_STRATEGY
    assert len(split.allocations) == PINNED_COUNTS["cell_strata"]
    assert sum(
        1 for item in split.allocations if item.n_cells == 1
    ) == PINNED_COUNTS["single_cell_strata"]
    cell_map = {cell.depmap_id: cell for cell in dataset.cells}
    seen = set()
    for allocation in split.allocations:
        assigned = [
            cell_id
            for cell_id, stratum in split.strata.items()
            if stratum == allocation.key
        ]
        assert allocated_cell_count(dataset, allocation.key) == allocation.n_cells
        assert len(assigned) == allocation.n_cells
        assert set(assigned) <= set(split.train_ids) | set(split.validation_ids)
        seen.update(assigned)
        if allocation.n_cells == 1:
            assert allocation.n_validation == 0
            assert assigned[0] in split.train_ids
        else:
            held_out = [cell_id for cell_id in assigned if cell_id in split.validation_ids]
            assert len(held_out) == allocation.n_validation
            assert 1 <= allocation.n_validation <= allocation.n_cells - 1
    assert seen == set(cell_map)
    # The stratum key contains the declared tissue and all six frozen statuses.
    for cell_id, key in split.strata.items():
        assert key.startswith("tissue=")
        for token in ("BRAF=", "RAS=", "PIK3CA=", "RB1=", "TP53="):
            assert token in key


def allocated_cell_count(dataset: module.StageODataset, stratum_key: str) -> int:
    return sum(
        1 for cell in dataset.cells
        if module.cell_line_stratum(cell) == stratum_key
    )


def test_cell_split_role_assignment_is_consistent_with_cell_records(
    dataset: module.StageODataset,
) -> None:
    cell_map = {cell.depmap_id: cell for cell in dataset.cells}
    for cell_id in dataset.splits.cell.train_ids:
        assert cell_map[cell_id].depmap_id == cell_id
    for cell_id in dataset.splits.cell.validation_ids:
        assert cell_map[cell_id].depmap_id == cell_id
    assert dataset.splits.cell.actual_validation_fraction == pytest.approx(
        PINNED_COUNTS["cell_validation"] / PINNED_COUNTS["cells"]
    )


def test_drug_split_is_by_chemical_entity_including_all_batches_and_screens(
    dataset: module.StageODataset,
) -> None:
    split = dataset.splits.drug
    assert split.strategy == module.DRUG_SPLIT_STRATEGY
    roles: dict[str, str] = {}
    for compound_id in split.train_compounds:
        roles[compound_id] = module.TRAIN
    for compound_id in split.validation_compounds:
        roles[compound_id] = module.VALIDATION
    for compound in dataset.compounds:
        assert roles[compound.compound_id] in (module.TRAIN, module.VALIDATION)
        for condition in dataset.table.conditions:
            if condition.compound_id == compound.compound_id:
                # Conditions carry no independent fold: they inherit the entity.
                assert condition.screen_id in compound.screens
    # Broad IDs never cross folds: each side owns a disjoint entity set and the
    # multi-batch/multi-screen entities of the fixture are checked explicitly.
    train_broad_ids = {
        broad_id
        for compound in dataset.compounds
        if roles[compound.compound_id] == module.TRAIN
        for broad_id in compound.broad_ids
    }
    validation_broad_ids = {
        broad_id
        for compound in dataset.compounds
        if roles[compound.compound_id] == module.VALIDATION
        for broad_id in compound.broad_ids
    }
    assert train_broad_ids & validation_broad_ids == set()
    # The name-alias group (two different Broad cores, one display name) is a
    # single split group, so it can never straddle the drug fold.
    assert split.alias_groups == (("BRD-K90000008", "BRD-K90000009"),)
    alias_roles = {roles[item] for item in split.alias_groups[0]}
    assert len(alias_roles) == 1
    assert {tuple(group) for group in split.groups} >= {
        ("BRD-K90000008", "BRD-K90000009")
    }
    for compound_id in ("BRD-K90000001", "BRD-K90000006"):
        compound = next(
            item for item in dataset.compounds if item.compound_id == compound_id
        )
        assert len(compound.broad_ids) == 2
        assert len({roles[compound_id]}) == 1
    redo = [
        item for item in dataset.table.conditions
        if item.compound_id == "BRD-K90000006"
    ]
    assert {item.screen_id for item in redo} == {"HTS900", "MTS010"}


def test_split_observation_accounting(dataset: module.StageODataset, audit: dict) -> None:
    finite = np.isfinite(dataset.table.values)
    cell_split = dataset.splits.cell
    validation_rows = np.array(
        [cell_id in set(cell_split.validation_ids) for cell_id in dataset.table.cell_ids]
    )
    drug_split = dataset.splits.drug
    validation_columns = np.array(
        [
            condition.compound_id in set(drug_split.validation_compounds)
            for condition in dataset.table.conditions
        ]
    )
    assert int(finite[~validation_rows, :].sum()) == audit["splits"]["cell"]["train_observations"]
    assert int(finite[validation_rows, :].sum()) == audit["splits"]["cell"]["validation_observations"]
    assert int(finite[:, ~validation_columns].sum()) == audit["splits"]["drug"]["train_observations"]
    assert int(finite[:, validation_columns].sum()) == audit["splits"]["drug"]["validation_observations"]
    assert (
        audit["splits"]["cell"]["train_observations"]
        + audit["splits"]["cell"]["validation_observations"]
        == audit["observations"]["observed"]
    )
    assert (
        audit["splits"]["drug"]["train_observations"]
        + audit["splits"]["drug"]["validation_observations"]
        == audit["observations"]["observed"]
    )
    assert audit["splits"]["cell"]["intersection"] == 0
    assert audit["splits"]["drug"]["intersection"] == 0
    assert audit["splits"]["drug"]["train_groups"] == 6
    assert audit["splits"]["drug"]["validation_groups"] == 3
    assert audit["splits"]["drug"]["alias_groups"] == [
        ["BRD-K90000008", "BRD-K90000009"]
    ]
    assert audit["splits"]["drug"]["alias_merged_compounds"] == 2


def test_splits_are_deterministic_under_input_reordering(
    dataset: module.StageODataset,
) -> None:
    cells = list(dataset.cells)
    compounds = list(dataset.compounds)
    reversed_cell = module.plan_cell_split(list(reversed(cells)))
    reversed_drug = module.plan_drug_split(list(reversed(compounds)))
    assert reversed_cell.train_ids == dataset.splits.cell.train_ids
    assert reversed_cell.validation_ids == dataset.splits.cell.validation_ids
    assert reversed_drug.train_compounds == dataset.splits.drug.train_compounds
    assert reversed_drug.validation_compounds == dataset.splits.drug.validation_compounds
    shuffled = list(reversed(cells))
    shuffled = shuffled[1::2] + shuffled[0::2]
    assert module.plan_cell_split(shuffled).to_dict() == dataset.splits.cell.to_dict()
    assert module.plan_drug_split(
        list(reversed(compounds))
    ).to_dict() == dataset.splits.drug.to_dict()


def test_split_seed_changes_assignment_without_leakage(
    dataset: module.StageODataset,
) -> None:
    other = module.build_splits(
        dataset.cells,
        dataset.compounds,
        seed=dataset.splits.seed + 1,
        validation_fraction=dataset.splits.validation_fraction,
    )
    assert other.digest != dataset.splits.digest
    assert other.cell_intersection == 0
    assert other.drug_intersection == 0
    assert other.cell.n_train + other.cell.n_validation == dataset.splits.cell.n_train + dataset.splits.cell.n_validation


# ---------------------------------------------------------------------------
# Genotype statuses, expression and frozen vocabulary


def test_gene_statuses_use_release_flags(dataset: module.StageODataset) -> None:
    cells = {cell.depmap_id: cell for cell in dataset.cells}
    assert cells["ACH-900001"].gene_status("KRAS") == module.HOTSPOT
    assert cells["ACH-900005"].gene_status("BRAF") == module.HOTSPOT
    assert cells["ACH-900010"].gene_status("NRAS") == module.HOTSPOT
    assert cells["ACH-900010"].gene_status("TP53") == module.HOTSPOT
    assert cells["ACH-900008"].gene_status("PIK3CA") == module.HOTSPOT
    assert cells["ACH-900014"].gene_status("RB1") == module.DELETERIOUS
    assert cells["ACH-900014"].gene_status("TP53") == module.DELETERIOUS
    assert cells["ACH-900015"].gene_status("TP53") == module.VARIANT
    assert cells["ACH-900016"].gene_status("BRAF") == module.DELETERIOUS
    assert cells["ACH-900016"].gene_status("KRAS") == module.VARIANT
    assert cells["ACH-900018"].gene_status("RB1") == module.HOTSPOT
    assert cells["ACH-900001"].hotspot_genes == ("KRAS",)
    assert cells["ACH-900014"].loss_suspected_genes == ("RB1", "TP53")
    assert all(cell.mutation_coverage_known is False for cell in dataset.cells)


def test_mutation_absence_and_silent_variants_are_not_wild_type(
    dataset: module.StageODataset,
) -> None:
    cells = {cell.depmap_id: cell for cell in dataset.cells}
    # A cell line with no mutation record at all: every gene is NO_RECORD.
    no_records = cells["ACH-900019"]
    assert all(status == module.NO_RECORD for status in no_records.gene_statuses.values())
    # A silent KRAS variant must not produce a status.
    assert cells["ACH-900017"].gene_status("KRAS") == module.NO_RECORD
    assert cells["ACH-900017"].gene_status("BRAF") == module.VARIANT
    statuses = {status for cell in dataset.cells for status in cell.gene_statuses.values()}
    assert statuses <= set(module.GENE_STATUSES)
    assert set(module.GENE_STATUSES) == {
        module.HOTSPOT, module.DELETERIOUS, module.VARIANT, module.NO_RECORD
    }
    assert set(module.GENE_ROLES) == set(module.STATE_GENES)
    assert set(module.ACTIVATING_GENES) | set(module.LOSS_GENES) == set(module.STATE_GENES)


def test_expression_missingness_is_preserved(dataset: module.StageODataset) -> None:
    cells = {cell.depmap_id: cell for cell in dataset.cells}
    absent = cells["ACH-900018"]
    assert absent.expression_available is False
    assert all(value is None for value in absent.expression.values())
    assert cells["ACH-900001"].expression["BRAF"] is None
    assert cells["ACH-900002"].expression["TP53"] is None
    assert cells["ACH-900002"].expression["BRAF"] is not None
    assert all(
        value is None or np.isfinite(value)
        for cell in dataset.cells
        for value in cell.expression.values()
    )


def test_cell_line_stratum_key_contains_tissue_and_six_statuses() -> None:
    cell = module.load_fixture_dataset().cells[0]
    key = module.cell_line_stratum(cell)
    assert key.startswith(f"tissue={cell.tissue}")
    assert f"|BRAF={cell.gene_status('BRAF')}" in key
    assert f"|PIK3CA={cell.gene_status('PIK3CA')}" in key


# ---------------------------------------------------------------------------
# Strict loaders: malformed inputs are rejected, not silently repaired


def test_treatment_duplicate_column_name_is_rejected(tmp_path: Path) -> None:
    root = _copy_fixture(tmp_path)
    path = root / "prism" / module.TREATMENT_FILENAME
    rows = _read_csv(path)
    rows.append(list(rows[1]))
    _rewrite_csv(path, rows)
    with pytest.raises(ContractError) as caught:
        _load_fixture_copy(root)
    assert _codes(caught) == ["E-MAP-001"]


def test_treatment_header_must_be_exact(tmp_path: Path) -> None:
    root = _copy_fixture(tmp_path)
    path = root / "prism" / module.TREATMENT_FILENAME
    rows = _read_csv(path)
    rows[0][rows[0].index("moa")] = "moa_renamed"
    _rewrite_csv(path, rows)
    with pytest.raises(ContractError) as caught:
        _load_fixture_copy(root)
    assert _codes(caught) == ["E-SCHEMA-001"]


def test_treatment_annotation_conflict_is_rejected(tmp_path: Path) -> None:
    root = _copy_fixture(tmp_path)
    path = root / "prism" / module.TREATMENT_FILENAME
    rows = _read_csv(path)
    first_broad = rows[1][0].split("::")[0]
    for row in rows[1:]:
        if row[0].split("::")[0] == first_broad:
            row[rows[0].index("name")] = "mutated-name"
            break
    _rewrite_csv(path, rows)
    with pytest.raises(ContractError) as caught:
        _load_fixture_copy(root)
    assert _codes(caught) == ["E-MAP-001"]


def test_treatment_non_numeric_dose_is_rejected(tmp_path: Path) -> None:
    root = _copy_fixture(tmp_path)
    path = root / "prism" / module.TREATMENT_FILENAME
    rows = _read_csv(path)
    rows[1][rows[0].index("dose")] = "not-a-number"
    _rewrite_csv(path, rows)
    with pytest.raises(ContractError) as caught:
        _load_fixture_copy(root)
    assert _codes(caught) == ["E-NUM-001"]


def test_matrix_non_numeric_value_is_rejected(tmp_path: Path) -> None:
    root = _copy_fixture(tmp_path)
    path = root / "prism" / module.MATRIX_FILENAME
    rows = _read_csv(path)
    rows[1][1] = "not-a-number"
    _rewrite_csv(path, rows)
    with pytest.raises(ContractError) as caught:
        _load_fixture_copy(root)
    assert _codes(caught) == ["E-NUM-001"]


def test_matrix_duplicate_column_is_rejected(tmp_path: Path) -> None:
    root = _copy_fixture(tmp_path)
    path = root / "prism" / module.MATRIX_FILENAME
    rows = _read_csv(path)
    rows[0][2] = rows[0][1]
    _rewrite_csv(path, rows)
    with pytest.raises(ContractError) as caught:
        _load_fixture_copy(root)
    assert _codes(caught) == ["E-MAP-001"]


def test_expression_duplicate_gene_column_is_rejected(tmp_path: Path) -> None:
    root = _copy_fixture(tmp_path)
    path = root / "depmap" / module.EXPRESSION_FILENAME
    rows = _read_csv(path)
    for index, name in enumerate(rows[0]):
        if name.startswith("KRAS ("):
            rows[0][index] = "BRAF (673)"
            break
    _rewrite_csv(path, rows)
    with pytest.raises(ContractError) as caught:
        _load_fixture_copy(root)
    assert _codes(caught) == ["E-MAP-001"]


def test_mutation_identity_mismatch_is_rejected(tmp_path: Path) -> None:
    root = _copy_fixture(tmp_path)
    path = root / "depmap" / module.MUTATIONS_FILENAME
    rows = _read_csv(path)
    positions = {name: index for index, name in enumerate(rows[0])}
    rows[1][positions["Tumor_Sample_Barcode"]] = "ACH-999999"
    _rewrite_csv(path, rows)
    with pytest.raises(ContractError) as caught:
        _load_fixture_copy(root)
    assert _codes(caught) == ["E-MAP-001"]


def test_missing_required_input_is_rejected(tmp_path: Path) -> None:
    root = _copy_fixture(tmp_path)
    (root / "depmap" / module.EXPRESSION_FILENAME).unlink()
    with pytest.raises(ContractError) as caught:
        _load_fixture_copy(root)
    assert _codes(caught) == ["E-REF-001"]


def test_broad_id_helpers_and_validation() -> None:
    assert module.split_broad_id("BRD-K90000001-001-01-1") == (
        "BRD-K90000001", "001", "01", "1"
    )
    assert module.canonical_compound_id("BRD-A00077618-236-07-6") == "BRD-A00077618"
    with pytest.raises(ContractError) as caught:
        module.canonical_compound_id("not-a-broad-id")
    assert _codes(caught) == ["E-SCHEMA-001"]
    with pytest.raises(ContractError) as caught:
        module.split_broad_id("BRD-K90000001")
    assert _codes(caught) == ["E-SCHEMA-001"]


def test_condition_and_table_validation_is_enforced(dataset: module.StageODataset) -> None:
    condition = dataset.table.conditions[0]
    with pytest.raises(ContractError) as caught:
        module.DrugCondition(
            compound_id=condition.compound_id,
            screen_id=condition.screen_id,
            dose_uM=0.0,
            broad_ids=condition.broad_ids,
            compound_plates=condition.compound_plates,
            moa=condition.moa,
            moa_class=condition.moa_class,
            targets=condition.targets,
            is_redo=condition.is_redo,
            column_count=condition.column_count,
        )
    assert _codes(caught) == ["E-NUM-001"]
    with pytest.raises(ContractError) as caught:
        module.ResponseLongTable(
            schema=module.LONG_TABLE_SCHEMA,
            cell_ids=dataset.table.cell_ids,
            conditions=dataset.table.conditions,
            values=np.zeros((2, 2)),
        )
    assert _codes(caught) == ["E-SCHEMA-001"]


def test_split_overlap_is_rejected(dataset: module.StageODataset) -> None:
    cell = dataset.splits.cell
    leaked = cell.train_ids[0]
    swapped = tuple(sorted(set(cell.validation_ids) - {cell.validation_ids[0]} | {leaked}))
    with pytest.raises(ContractError) as caught:
        module.CellSplit(
            schema=module.SPLIT_SCHEMA,
            seed=cell.seed,
            validation_fraction=cell.validation_fraction,
            strategy=cell.strategy,
            train_ids=cell.train_ids,
            validation_ids=swapped,
            strata={**dict(cell.strata), leaked: "synthetic"},
            allocations=cell.allocations,
        )
    assert _codes(caught) == ["E-SPLIT-001"]


def test_audit_dataset_rejects_non_dataset() -> None:
    with pytest.raises(ContractError) as caught:
        module.audit_dataset("not a dataset")  # type: ignore[arg-type]
    assert _codes(caught) == ["E-SCHEMA-001"]


# ---------------------------------------------------------------------------
# Offline boundary and no-network guarantee


def test_module_imports_no_network_module() -> None:
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported & FORBIDDEN_NETWORK_MODULES == set()
    assert "argparse" in imported
    assert "numpy" in imported


def test_real_loader_refuses_urls_repository_paths_and_missing_dirs() -> None:
    with pytest.raises(ContractError) as caught:
        module.load_real_dataset("https://example.org/stage_n")
    assert _codes(caught) == ["E-SCHEMA-001"]
    with pytest.raises(ContractError) as caught:
        module.load_real_dataset(ROOT)
    assert _codes(caught) == ["E-SCHEMA-001"]
    with pytest.raises(ContractError) as caught:
        module.load_real_dataset("/tmp/definitely-missing-stage-o-data")
    assert _codes(caught) == ["E-REF-001"]


def test_fixture_loads_with_sockets_disabled() -> None:
    with mock.patch.object(socket, "socket", side_effect=AssertionError("network used")):
        dataset = module.load_fixture_dataset()
    assert dataset.n_cells == PINNED_COUNTS["cells"]
    assert dataset.provenance.network_used is False


# ---------------------------------------------------------------------------
# CLI: local-only audit report


def test_cli_fixture_audit_prints_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert module.main(["--fixture", "--audit"]) == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["schema"] == module.AUDIT_SCHEMA
    assert payload["cells"]["included"] == PINNED_COUNTS["cells"]
    assert payload["splits"]["cell"]["intersection"] == 0
    assert payload["splits"]["drug"]["intersection"] == 0
    assert captured.err == ""


def test_cli_writes_audit_json_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "audit.json"
    assert module.main(
        [
            "--root", str(FIXTURES),
            "--allow-repository-path",
            "--audit",
            "--json", str(output),
        ]
    ) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out) == _read_json(output)
    assert _read_json(output)["observations"]["long_rows"] == PINNED_COUNTS["long_rows"]


def test_cli_requires_root_without_fixture(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        module.main(["--audit"])
    captured = capsys.readouterr()
    assert "--root" in captured.err


def test_cli_default_summary_is_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert module.main(["--fixture"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["snapshot_id"] == module.SNAPSHOT_ID
    assert payload["cells"] == PINNED_COUNTS["cells"]
    assert payload["observations"]["observed"] == PINNED_COUNTS["observed"]


# ---------------------------------------------------------------------------
# Real local-only data boundary (loader only; no pipeline run)


@pytest.mark.skipif(
    not (REAL_DATA_ROOT / "prism").is_dir() or not (REAL_DATA_ROOT / "depmap").is_dir(),
    reason="local-only PRISM/DepMap data is absent",
)
def test_real_local_dataset_audit() -> None:
    dataset = module.load_real_dataset(REAL_DATA_ROOT)
    audit = module.audit_dataset(dataset)
    assert dataset.provenance.real_data is True
    assert dataset.provenance.network_used is False
    assert dataset.snapshot_id == module.SNAPSHOT_ID
    assert audit["matrix"]["rows"] == 489
    assert audit["matrix"]["columns"] == 13008
    assert audit["matrix"]["points"] == 6_360_912
    assert audit["matrix"]["missing_values"] == 486_683
    assert audit["cell_rows"]["excluded"] == {
        "failed_str_profiling": 8,
        "no_observation": 1,
    }
    assert audit["cells"]["included"] == 480
    assert audit["compounds"]["included"] == 1449
    assert audit["compounds"]["broad_ids"] == 1502
    assert audit["compounds"]["multi_broad_compounds"] == 53
    assert audit["compounds"]["name_alias_groups"] == {
        "U-0126": ["BRD-K18787491", "BRD-K91701654"]
    }
    assert audit["conditions"]["conditions"] == 12901
    assert audit["conditions"]["collapsed_columns"] == 64
    assert audit["conditions"]["parallel_measurement_conditions"] == 16
    assert audit["conditions"]["empty_conditions"] == 43
    assert audit["observations"]["observed"] == 5_755_431
    assert audit["observations"]["missing"] == 437_049
    assert audit["screens"]["compounds"]["MTS010"] == 147
    alias_groups = audit["splits"]["drug"]["alias_groups"]
    assert ["BRD-K18787491", "BRD-K91701654"] in alias_groups
    train_compounds = set(dataset.splits.drug.train_compounds)
    validation_compounds = set(dataset.splits.drug.validation_compounds)
    for group in alias_groups:
        sides = {
            "train" if compound_id in train_compounds else "validation"
            for compound_id in group
        }
        assert len(sides) == 1, group
    assert audit["expression"]["cells_in_file"] == 1249
    assert audit["cells"]["expression_available"] == 477
    assert audit["mutations"]["rows_scanned"] == 1_253_648
    assert audit["mutations"]["state_gene_rows"] == 2415
    assert audit["cell_line_info"]["rows"] == 588
    assert audit["sample_info"]["rows"] == 1756
    # Long-table key uniqueness and zero leakage on the real snapshot.
    keys = [item.key for item in dataset.table.conditions]
    assert len(set(keys)) == len(keys)
    assert dataset.splits.cell_intersection == 0
    assert dataset.splits.drug_intersection == 0
    assert set(dataset.splits.cell.train_ids) | set(dataset.splits.cell.validation_ids) == set(
        dataset.table.cell_ids
    )
    assert dataset.table.observed_count + dataset.table.missing_count == dataset.table.row_count
    # Every included cell line carries the frozen six-gene status vocabulary.
    for cell in dataset.cells:
        assert tuple(cell.gene_statuses) == module.STATE_GENES
        assert cell.mutation_coverage_known is False
        for status in cell.gene_statuses.values():
            assert status in module.GENE_STATUSES
    # Genotype strata are populated for the hotspot genes the design names.
    assert audit["cells"]["cells_with_state_variant"]["BRAF"] > 0
    assert audit["cells"]["cells_with_state_variant"]["KRAS"] > 0
    assert audit["cells"]["cells_with_state_variant"]["TP53"] > 0
