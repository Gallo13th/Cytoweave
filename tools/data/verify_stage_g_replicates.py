"""Verify the control-only replicate projection built from PLOS Biology S9.

The fixed local workbook ``local-data/stage_f1_sources/plos_biology_s009.xlsx``
(supplementary ``10.1371/journal.pbio.3002960.s009``, CC BY 4.0) is the S2 Data
table of Itoe et al. (2024) on *Anopheles gambiae* embryos.  This tool projects
**only** the dsGFP control columns of the four G1-mapped pyrimidine analytes
(UMP, UDP, UTP, UDP-glucose) at 6 h, 24 h and 38 h, for all three source repeat
labels.  Values are copied verbatim; nothing is normalised, imputed or fitted.
``dsTL2`` perturbed columns are neither projected nor analysed.

The projection is pinned in ``tests/fixtures/stage_g_control_replicates.json``.
The tool:
1. verifies the full-source SHA-256, workbook sheet, dimensions, header,
   condition row, mapped rows and the nine control sample columns;
2. rebuilds the projection and requires exact equality with the committed
   fixture (all source values verbatim);
3. verifies that ``Rep 1`` at 6 h / 24 h / 38 h matches the existing
   ``plos_biology_metabolome_time_subset`` fixture, and that 6 h ``Rep 1``
   matches ``plos_biology_metabolome_subset``;
4. reports concrete cross-replicate direction agreement and descriptive
   replicate spread.

The report is descriptive only: no model is selected, nothing is fitted,
no holdout data are used, no confidence interval or biological-replicate
identity is claimed, and no intervention is analysed.  ``Rep 1/2/3`` are kept
as source labels: the workbook does not declare whether they are biological
replicates, technical repeats or independent experiments, and the samples at
different times are independent cross-sections, not one individual trajectory.

The projection fixture is redistributable under CC BY 4.0.  The full workbook
itself is not stored in the repository; when it is absent only the fixture-side
checks are unavailable (run this tool where the fixed source is present).

Run from the repository root:

    python tools/data/verify_stage_g_replicates.py
    python tools/data/verify_stage_g_replicates.py --json /tmp/report.json
    python tools/data/verify_stage_g_replicates.py --write   # regenerate fixture
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("CYTOWEAVE_DATA_ROOT", ROOT / "local-data"))
SOURCE_ROOT = Path(os.environ.get("CYTOWEAVE_SOURCE_ROOT", DATA_ROOT / "stage_f1_sources"))
FIXTURE_ROOT = Path(os.environ.get("CYTOWEAVE_FIXTURE_ROOT", ROOT / "tests" / "fixtures"))
DEFAULT_SOURCE = SOURCE_ROOT / "plos_biology_s009.xlsx"
DEFAULT_FIXTURE = FIXTURE_ROOT / "stage_g_control_replicates.json"
TIME_SUBSET = FIXTURE_ROOT / "plos_biology_metabolome_time_subset"
PANEL_SUBSET = FIXTURE_ROOT / "plos_biology_metabolome_subset"

FIXTURE_SCHEMA = "cytoweave.stage-g-control-replicates/v1"
REPORT_SCHEMA = "cytoweave.stage-g-replicates-verification/v1"
FIXTURE_TOOL = "tools/data/verify_stage_g_replicates.py"

SOURCE_FILE = "plos_biology_s009.xlsx"
SOURCE_SUPPLEMENT = "10.1371/journal.pbio.3002960.s009"
SOURCE_SHA256 = "3b893fac38046c84d16e3c21fb5d86537abfaec7bc6e5d7c0dbad5f624c4e2f5"
SOURCE_SHEET = "S2 Data"
SOURCE_HEADER_ROW = 1
SOURCE_CONDITION_ROW = 2
SOURCE_FIRST_DATA_ROW = 3
SOURCE_SHEET_ROWS = 251
SOURCE_SHEET_COLUMNS = 20
SOURCE_DATA_ROWS = 249
SOURCE_SAMPLE_COLUMNS = 18
_SOURCE_TIMES = (6, 24, 38)
_SOURCE_REPEATS = (1, 2, 3)
_SOURCE_CONDITIONS = ("dsGFP", "dsTL2")
SOURCE_HEADERS = ("Metabolite", "ID level") + tuple(
    f"{condition}_{time_h}h_Rep {repeat}"
    for time_h in _SOURCE_TIMES
    for repeat in _SOURCE_REPEATS
    for condition in _SOURCE_CONDITIONS
)
SOURCE_CONDITIONS = (None, None) + tuple(
    condition
    for _time_h in _SOURCE_TIMES
    for _repeat in _SOURCE_REPEATS
    for condition in _SOURCE_CONDITIONS
)

PROVIDER = "PLOS Biology"
DATASET_NAME = (
    "Intensities of metabolites determined by LC-MS in embryos from control "
    "and AgTL2-depleted mothers"
)
DATASET_URL = "https://doi.org/10.1371/journal.pbio.3002960"
LICENSE = "CC BY 4.0"
ORGANISM = {
    "scientific_name": "Anopheles gambiae",
    "common_name": "African malaria mosquito",
}
CITATION = {
    "authors": "Itoe MA, Shaw WR, Stryapunina I, Vidoudez C, Peng D, Du EW, et al.",
    "year": 2024,
    "title": (
        "Maternal lipid mobilization is essential for embryonic development "
        "in the malaria vector Anopheles gambiae"
    ),
    "journal": "PLoS Biology",
    "volume": 22,
    "issue": 12,
    "article_number": "e3002960",
    "doi": "10.1371/journal.pbio.3002960",
}

#: G1 mapped analytes in declared model-state order, with verbatim source rows.
MAPPED_ANALYTES: tuple[dict[str, Any], ...] = (
    {
        "state_id": "UMP",
        "rhea_analyte": "UMP",
        "chebi": "CHEBI:57865",
        "source_data_row": 8,
        "source_sheet_row": 11,
        "id_level": "Level 1 ID",
    },
    {
        "state_id": "UDP",
        "rhea_analyte": "UDP",
        "chebi": "CHEBI:58223",
        "source_data_row": 12,
        "source_sheet_row": 15,
        "id_level": "Level 1 ID",
    },
    {
        "state_id": "UTP",
        "rhea_analyte": "UTP",
        "chebi": "CHEBI:46398",
        "source_data_row": 10,
        "source_sheet_row": 13,
        "id_level": "Level 1 ID",
    },
    {
        "state_id": "UDP_glucose",
        "rhea_analyte": "UDP- glucose",
        "chebi": "CHEBI:58885",
        "source_data_row": 9,
        "source_sheet_row": 12,
        "id_level": "Level 1 ID",
    },
)

TIMES_H = (6.0, 24.0, 38.0)
REPEAT_LABELS = ("1", "2", "3")
CONTROL_SAMPLES = tuple(
    f"dsGFP_{int(time_h)}h_Rep {label}" for time_h in TIMES_H for label in REPEAT_LABELS
)
CONTROL_COLUMNS = ("C", "E", "G", "I", "K", "M", "O", "Q", "S")
#: 1-based spreadsheet column numbers of the nine control sample columns (C, E, ...).
CONTROL_COLUMN_INDEXES = tuple(3 + 2 * index for index in range(len(CONTROL_SAMPLES)))
#: 0-based tuple indexes used by ``openpyxl`` row tuples.
CONTROL_TUPLE_INDEXES = tuple(index - 1 for index in CONTROL_COLUMN_INDEXES)

CONTROL_CONDITION_TEXT = "dsGFP control"

UNITS = {
    "intensity": "LC-MS peak area (relative intensity, uncalibrated)",
    "time": "h",
}

PROJECTION_RULE = {
    "kind": "exact projection",
    "condition": (
        "dsGFP control columns only; dsGFP is a control treatment, not an "
        "untreated condition; dsTL2 perturbed columns are excluded and are "
        "not projected or analysed"
    ),
    "analytes": "the 4 G1-mapped pyrimidine analytes only",
    "analyte_order": "G1 mapped-state order; each source row position is recorded",
    "samples": (
        "all 9 dsGFP control columns: source repeat labels 1, 2 and 3 at 6 h, "
        "24 h and 38 h, in ascending time then repeat-label order"
    ),
    "rows": (
        "per-analyte source_data_row is the 0-based offset among the 249 data "
        "rows (sheet row 3 is offset 0); source_sheet_row is the 1-based "
        "workbook row"
    ),
    "columns": (
        "per-sample source_column is the Excel column letter and "
        "source_column_index the 1-based spreadsheet column number"
    ),
    "values": (
        "peak areas copied verbatim from the workbook; no normalization, "
        "imputation, batch correction, transform or rounding"
    ),
}

DESIGN_METADATA = {
    "study": "single source study (Itoe et al. 2024); all labels copied verbatim",
    "time_design": (
        "independent cross-sectional samples at the source 6 h, 24 h and 38 h "
        "labels; not an individual trajectory and not a longitudinal series"
    ),
    "time_origin": "source study time labels; no alternative zero origin is inferred",
    "repeat_design": "source column labels Rep 1, Rep 2 and Rep 3 within each time",
    "repeat_identity": (
        "the workbook does not declare whether these labels are biological "
        "replicates, technical repeats or independent experiments; no identity "
        "beyond the verbatim labels is inferred"
    ),
    "repeats_vs_independent_study": (
        "Rep 1/2/3 are treated as source repeat labels within one study; they "
        "are not treated as independent studies, and the 6/24/38 h samples are "
        "not repeats of one another"
    ),
    "pairing_across_times": (
        "not declared; Rep N at one time is not assumed to be the same subject "
        "or sample as Rep N at another time"
    ),
    "control_condition": "dsGFP is a control treatment (dsRNA control), not an untreated condition",
    "perturbed_columns": (
        "dsTL2 columns are excluded from the projection; no dsTL2 value is "
        "stored or analysed"
    ),
    "inference": (
        "observation-only descriptive projection; no model selection, no "
        "fitting, no holdout training, no intervention, mechanism or causal "
        "analysis"
    ),
}

BOUNDARIES = {
    "observation_only": True,
    "perturbed_samples_analyzed": False,
    "intervention_analysis": False,
    "model_selected": False,
    "model_fit": False,
    "holdout_used": False,
    "biological_replicate_identity_inferred": False,
    "repeats_and_independent_study_separated": True,
}


_SIGN_TEXT = {1: "+", -1: "-", 0: "0"}


class VerificationError(RuntimeError):
    """Raised when the fixed source or the committed fixture fails a check."""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _display_path(path: Path) -> str:
    """Repository-relative when possible; absolute for an external fixture root."""

    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def _workbook_rows(source: Path) -> list[tuple[Any, ...]]:
    """Read raw ``S2 Data`` rows with the bundled Python's openpyxl."""

    import openpyxl  # lazy: fixture-only checks must work without openpyxl

    workbook = openpyxl.load_workbook(source, read_only=True, data_only=True)
    try:
        if list(workbook.sheetnames) != [SOURCE_SHEET]:
            raise VerificationError(
                f"sheet list must be exactly [{SOURCE_SHEET!r}], got {workbook.sheetnames!r}"
            )
        worksheet = workbook[SOURCE_SHEET]
        if worksheet.sheet_state != "visible":
            raise VerificationError(f"sheet {SOURCE_SHEET!r} is not visible")
        if (worksheet.max_row, worksheet.max_column) != (
            SOURCE_SHEET_ROWS,
            SOURCE_SHEET_COLUMNS,
        ):
            raise VerificationError(
                "sheet dimensions must be "
                f"{SOURCE_SHEET_ROWS}x{SOURCE_SHEET_COLUMNS}, got "
                f"{worksheet.max_row}x{worksheet.max_column}"
            )
        rows = [tuple(row) for row in worksheet.iter_rows(values_only=True)]
    finally:
        workbook.close()
    if len(rows) != SOURCE_SHEET_ROWS:
        raise VerificationError(
            f"expected {SOURCE_SHEET_ROWS} sheet rows, read {len(rows)}"
        )
    return rows


def _check_rows(rows: list[tuple[Any, ...]]) -> None:
    if tuple(rows[0]) != SOURCE_HEADERS:
        raise VerificationError(
            f"header row does not match the pinned source header: {rows[0]!r}"
        )
    if tuple(rows[1]) != SOURCE_CONDITIONS:
        raise VerificationError(
            f"condition row does not match the pinned source labels: {rows[1]!r}"
        )
    data_rows = rows[SOURCE_FIRST_DATA_ROW - 1 :]
    if len(data_rows) != SOURCE_DATA_ROWS:
        raise VerificationError(
            f"expected {SOURCE_DATA_ROWS} data rows, found {len(data_rows)}"
        )
    for row in data_rows:
        if len(row) != SOURCE_SHEET_COLUMNS:
            raise VerificationError(f"data row has wrong column count: {row!r}")


def _level1_panel_offsets(data_rows: list[tuple[Any, ...]]) -> list[int]:
    """Offsets of the first eight Level 1 ID rows, matching the Stage-F1 panel."""

    offsets = [
        offset
        for offset, row in enumerate(data_rows)
        if str(row[1] or "").startswith("Level 1 ID")
    ]
    if len(offsets) < 8:
        raise VerificationError(
            f"expected at least 8 Level 1 ID rows, found {len(offsets)}"
        )
    return offsets[:8]


def _parse_source(
    rows: list[tuple[Any, ...]],
) -> dict[str, dict[str, float]]:
    """Project the nine dsGFP control columns for the four mapped analytes."""

    data_rows = rows[SOURCE_FIRST_DATA_ROW - 1 :]
    panel = _level1_panel_offsets(data_rows)
    values: dict[str, dict[str, float]] = {}
    for analyte in MAPPED_ANALYTES:
        offset = int(analyte["source_data_row"])
        if offset not in panel:
            raise VerificationError(
                f"{analyte['rhea_analyte']!r} source row {offset} is not inside the "
                f"first 8 Level 1 ID panel {panel}"
            )
        row = data_rows[offset]
        if str(row[0]) != analyte["rhea_analyte"]:
            raise VerificationError(
                f"source row {offset} is {row[0]!r}, expected {analyte['rhea_analyte']!r}"
            )
        if str(row[1] or "") != analyte["id_level"]:
            raise VerificationError(
                f"{analyte['rhea_analyte']!r} ID level is {row[1]!r}, "
                f"expected {analyte['id_level']!r}"
            )
        projected: dict[str, float] = {}
        for sample_id, column_index in zip(CONTROL_SAMPLES, CONTROL_TUPLE_INDEXES):
            if rows[0][column_index] != sample_id:
                raise VerificationError(
                    f"column {column_index + 1} is {rows[0][column_index]!r}, "
                    f"expected control sample {sample_id!r}"
                )
            if rows[1][column_index] != "dsGFP":
                raise VerificationError(
                    f"column {sample_id!r} condition is {rows[1][column_index]!r}, "
                    "expected the dsGFP control"
                )
            raw = row[column_index]
            if not isinstance(raw, (int, float)) or isinstance(raw, bool):
                raise VerificationError(
                    f"{analyte['rhea_analyte']!r} / {sample_id!r} is not numeric: {raw!r}"
                )
            value = float(raw)
            if not math.isfinite(value) or value <= 0.0:
                raise VerificationError(
                    f"{analyte['rhea_analyte']!r} / {sample_id!r} is not a positive "
                    f"finite peak area: {raw!r}"
                )
            projected[sample_id] = value
        values[str(analyte["state_id"])] = projected
    return values


def _read_intensity_tsv(path: Path) -> tuple[list[str], dict[str, list[str]]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise VerificationError(f"empty fixture table: {path}")
    header = lines[0].split("\t")
    sample_ids = header[2:]
    rows: dict[str, list[str]] = {}
    for line in lines[1:]:
        parts = line.split("\t")
        rows[parts[0]] = parts[2:]
    return sample_ids, rows


def _build_samples() -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for time_index, time_h in enumerate(TIMES_H):
        for repeat_index, label in enumerate(REPEAT_LABELS):
            flat = time_index * len(REPEAT_LABELS) + repeat_index
            samples.append(
                {
                    "sample_id": f"dsGFP_{int(time_h)}h_Rep {label}",
                    "time_h": time_h,
                    "repeat_label": label,
                    "condition": CONTROL_CONDITION_TEXT,
                    "source_column": CONTROL_COLUMNS[flat],
                    "source_column_index": CONTROL_COLUMN_INDEXES[flat],
                }
            )
    return samples


def build_projection(source: Path = DEFAULT_SOURCE) -> dict[str, Any]:
    """Verify the fixed source workbook and rebuild the exact control projection."""

    if not source.is_file():
        raise VerificationError(f"fixed source workbook not found: {source}")
    digest = sha256(source)
    if digest != SOURCE_SHA256:
        raise VerificationError(
            f"full-source SHA-256 drift: {digest} != pinned {SOURCE_SHA256}"
        )
    rows = _workbook_rows(source)
    _check_rows(rows)
    values_by_sample = _parse_source(rows)
    projection: dict[str, Any] = {
        "schema": FIXTURE_SCHEMA,
        "fixture_id": "plos-biology-3002960-control-replicates",
        "fixture_tool": FIXTURE_TOOL,
        "provider": PROVIDER,
        "dataset_name": DATASET_NAME,
        "dataset_url": DATASET_URL,
        "license": LICENSE,
        "citation": CITATION,
        "organism": ORGANISM,
        "source": {
            "file": SOURCE_FILE,
            "supplement": SOURCE_SUPPLEMENT,
            "sha256": SOURCE_SHA256,
            "sheet": SOURCE_SHEET,
            "header_row": SOURCE_HEADER_ROW,
            "condition_row": SOURCE_CONDITION_ROW,
            "first_data_row": SOURCE_FIRST_DATA_ROW,
            "sheet_row_count": SOURCE_SHEET_ROWS,
            "sheet_column_count": SOURCE_SHEET_COLUMNS,
            "data_row_count": SOURCE_DATA_ROWS,
            "sample_column_count": SOURCE_SAMPLE_COLUMNS,
        },
        "projection_rule": PROJECTION_RULE,
        "analytes": [dict(analyte) for analyte in MAPPED_ANALYTES],
        "samples": _build_samples(),
        "time_unit": "h",
        "values": {
            state_id: [
                values_by_sample[state_id][sample_id] for sample_id in CONTROL_SAMPLES
            ]
            for state_id in (analyte["state_id"] for analyte in MAPPED_ANALYTES)
        },
        "units": UNITS,
        "design_metadata": DESIGN_METADATA,
    }
    return projection


def canonical_fixture_bytes(projection: dict[str, Any]) -> bytes:
    """Deterministic fixture bytes written by ``--write``."""

    return (json.dumps(projection, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def load_fixture(path: Path = DEFAULT_FIXTURE) -> dict[str, Any]:
    try:
        fixture = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise VerificationError(f"committed fixture not found: {path}") from error
    except json.JSONDecodeError as error:
        raise VerificationError(f"committed fixture is not valid JSON: {error}") from error
    if not isinstance(fixture, dict):
        raise VerificationError("committed fixture must be a JSON object")
    return fixture


def _compare_exact(stored: Any, rebuilt: Any, path: str = "fixture") -> None:
    if isinstance(stored, dict) and isinstance(rebuilt, dict):
        missing = sorted(set(rebuilt) - set(stored))
        extra = sorted(set(stored) - set(rebuilt))
        if missing or extra:
            raise VerificationError(f"{path} keys differ: missing={missing}, extra={extra}")
        for key in rebuilt:
            _compare_exact(stored[key], rebuilt[key], f"{path}.{key}")
        return
    if isinstance(stored, list) and isinstance(rebuilt, list):
        if len(stored) != len(rebuilt):
            raise VerificationError(
                f"{path} length differs: {len(stored)} != {len(rebuilt)}"
            )
        for index, (left, right) in enumerate(zip(stored, rebuilt)):
            _compare_exact(left, right, f"{path}[{index}]")
        return
    if type(stored) is not type(rebuilt):
        raise VerificationError(
            f"{path} type differs: {type(stored).__name__} != {type(rebuilt).__name__}"
        )
    if stored != rebuilt:
        raise VerificationError(f"{path} differs: {stored!r} != {rebuilt!r}")


def verify_rep1_matches_existing(
    rows: list[tuple[Any, ...]], projection: dict[str, Any]
) -> dict[str, Any]:
    """Rep 1 values must equal the two committed Stage-F fixtures verbatim."""

    data_rows = rows[SOURCE_FIRST_DATA_ROW - 1 :]
    by_name: dict[str, list[int]] = {}
    for offset, row in enumerate(data_rows):
        name = str(row[0]) if row[0] is not None else ""
        by_name.setdefault(name, []).append(offset)
    header = rows[0]

    time_samples, time_rows = _read_intensity_tsv(TIME_SUBSET / "intensities.tsv")
    expected_time_samples = [f"dsGFP_{int(time_h)}h_Rep 1" for time_h in TIMES_H]
    if time_samples != expected_time_samples:
        raise VerificationError(
            f"time fixture samples are {time_samples!r}, expected {expected_time_samples!r}"
        )
    time_checks = 0
    for analyte, stored_values in time_rows.items():
        offsets = by_name.get(analyte, [])
        if len(offsets) != 1:
            raise VerificationError(
                f"time fixture analyte {analyte!r} has {len(offsets)} source rows"
            )
        row = data_rows[offsets[0]]
        for sample_id, stored in zip(time_samples, stored_values):
            column_index = header.index(sample_id)
            actual = float(row[column_index])
            if actual != float(stored):
                raise VerificationError(
                    f"Rep 1 mismatch for {analyte!r} / {sample_id!r}: "
                    f"{actual!r} != {float(stored)!r}"
                )
            time_checks += 1

    panel_samples, panel_rows = _read_intensity_tsv(PANEL_SUBSET / "intensities.tsv")
    sample_id = "dsGFP_6h_Rep 1"
    if sample_id not in panel_samples:
        raise VerificationError(f"panel fixture lacks {sample_id!r}")
    column_index = header.index(sample_id)
    panel_checks = 0
    for analyte, stored_values in panel_rows.items():
        offsets = by_name.get(analyte, [])
        if len(offsets) != 1:
            raise VerificationError(
                f"panel fixture analyte {analyte!r} has {len(offsets)} source rows"
            )
        actual = float(data_rows[offsets[0]][column_index])
        stored = float(stored_values[panel_samples.index(sample_id)])
        if actual != stored:
            raise VerificationError(
                f"6 h Rep 1 mismatch for {analyte!r}: {actual!r} != {stored!r}"
            )
        panel_checks += 1

    for analyte in MAPPED_ANALYTES:
        state_id = str(analyte["state_id"])
        stored_values = projection["values"][state_id]
        for index, time_h in enumerate(TIMES_H):
            time_sample = f"dsGFP_{int(time_h)}h_Rep 1"
            time_value = float(time_rows[str(analyte["rhea_analyte"])][index])
            if stored_values[index * len(REPEAT_LABELS)] != time_value:
                raise VerificationError(
                    f"projection Rep 1 mismatch for {state_id!r} at {time_sample!r}"
                )
    return {
        "time_subset": {
            "fixture": _display_path(TIME_SUBSET),
            "rows_checked": len(time_rows),
            "samples_per_row": len(time_samples),
            "values_checked": time_checks,
        },
        "panel_subset": {
            "fixture": _display_path(PANEL_SUBSET),
            "rows_checked": len(panel_rows),
            "samples_per_row": 1,
            "values_checked": panel_checks,
        },
    }


def _sample_lookup(projection: dict[str, Any]) -> dict[tuple[float, str], str]:
    lookup: dict[tuple[float, str], str] = {}
    for sample in projection["samples"]:
        key = (float(sample["time_h"]), str(sample["repeat_label"]))
        if key in lookup:
            raise VerificationError(f"duplicate sample for time/repeat {key}")
        lookup[key] = str(sample["sample_id"])
    return lookup


def direction_agreement(projection: dict[str, Any]) -> dict[str, Any]:
    """Descriptive cross-replicate sign agreement for the control projection."""

    _sample_lookup(projection)
    for state_id, series in projection["values"].items():
        if len(series) != len(projection["samples"]):
            raise VerificationError(
                f"{state_id}: {len(series)} values for {len(projection['samples'])} samples"
            )
    values = {
        state_id: {
            (float(sample["time_h"]), str(sample["repeat_label"])): float(value)
            for sample, value in zip(projection["samples"], series)
        }
        for state_id, series in projection["values"].items()
    }
    pairs = tuple(zip(TIMES_H[:-1], TIMES_H[1:]))
    per_analyte: dict[str, dict[str, Any]] = {}
    units: list[dict[str, Any]] = []
    unanimous_units = 0
    majority_units = 0
    split_units = 0

    for state_id in projection["values"]:
        analyte_units: dict[str, Any] = {}
        for first, second in pairs:
            labels = list(REPEAT_LABELS)
            first_values = [values[state_id][(first, label)] for label in labels]
            second_values = [values[state_id][(second, label)] for label in labels]
            signs = [
                1 if right > left else (-1 if right < left else 0)
                for left, right in zip(first_values, second_values)
            ]
            positive = signs.count(1)
            negative = signs.count(-1)
            zero = signs.count(0)
            unanimous = (positive == len(labels)) or (negative == len(labels))
            if unanimous:
                unanimous_units += 1
            elif max(positive, negative) >= 2:
                majority_units += 1
            else:
                split_units += 1
            unpaired = {"positive": 0, "negative": 0, "zero": 0}
            for left in first_values:
                for right in second_values:
                    if right > left:
                        unpaired["positive"] += 1
                    elif right < left:
                        unpaired["negative"] += 1
                    else:
                        unpaired["zero"] += 1
            ratios = [right / left for left, right in zip(first_values, second_values)]
            key = f"{int(first)}->{int(second)}"
            analyte_units[key] = {
                "time_pair_h": [first, second],
                "signs_rep1_rep2_rep3": signs,
                "label_agreement": {
                    "positive": positive,
                    "negative": negative,
                    "zero": zero,
                    "unanimous": unanimous,
                },
                "unpaired_repeat_pairs": unpaired,
                "ratio_t2_over_t1_rep1_rep2_rep3": [round(ratio, 6) for ratio in ratios],
                "ratio_range": [round(min(ratios), 6), round(max(ratios), 6)],
            }
            units.append(
                {
                    "state_id": state_id,
                    "time_pair_h": [first, second],
                    "signs": signs,
                    "unanimous": unanimous,
                    "unpaired_positive": unpaired["positive"],
                    "unpaired_negative": unpaired["negative"],
                }
            )
        per_analyte[state_id] = analyte_units

    return {
        "definition": (
            "sign of the raw post-minus-pre difference v(t2)-v(t1) for each source "
            "repeat label, plus all 9 unpaired t2-repeat x t1-repeat pair signs "
            "because paired identity across times is not declared by the workbook; "
            "descriptive only, no model, no confidence interval, no test, no fit"
        ),
        "time_pairs_h": [[first, second] for first, second in pairs],
        "repeat_labels": list(REPEAT_LABELS),
        "sign_convention": "1 = increase at the later time, -1 = decrease, 0 = equal",
        "per_analyte": per_analyte,
        "summary": {
            "analyte_time_units": len(units),
            "unanimous_units": unanimous_units,
            "majority_units": majority_units,
            "split_units": split_units,
            "units": units,
        },
    }


def replicate_uncertainty(projection: dict[str, Any]) -> dict[str, Any]:
    """Descriptive replicate spread at each time; no model or interval."""

    for state_id, series in projection["values"].items():
        if len(series) != len(projection["samples"]):
            raise VerificationError(
                f"{state_id}: {len(series)} values for {len(projection['samples'])} samples"
            )
    values = {
        state_id: {
            (float(sample["time_h"]), str(sample["repeat_label"])): float(value)
            for sample, value in zip(projection["samples"], series)
        }
        for state_id, series in projection["values"].items()
    }
    per_analyte_time: dict[str, dict[str, Any]] = {}
    fold_spreads: list[float] = []
    cvs: list[float] = []
    for state_id in projection["values"]:
        entries: dict[str, Any] = {}
        for time_h in TIMES_H:
            series = [values[state_id][(time_h, label)] for label in REPEAT_LABELS]
            mean = statistics.fmean(series)
            cv = statistics.pstdev(series) / mean
            fold = max(series) / min(series)
            fold_spreads.append(fold)
            cvs.append(cv)
            entries[str(time_h)] = {
                "n": len(series),
                "min": min(series),
                "median": statistics.median(series),
                "max": max(series),
                "max_over_min": round(fold, 6),
                "cv": round(cv, 6),
            }
        per_analyte_time[state_id] = entries
    return {
        "definition": (
            "descriptive replicate dispersion at each time (min, median, max, "
            "max/min fold spread, population coefficient of variation); no model, "
            "no confidence interval, no fit, no holdout"
        ),
        "per_analyte_time": per_analyte_time,
        "summary": {
            "analyte_time_units": len(fold_spreads),
            "max_fold_spread": round(max(fold_spreads), 6),
            "max_cv": round(max(cvs), 6),
            "units_with_fold_spread_gt_2": sum(1 for fold in fold_spreads if fold > 2.0),
        },
    }


def build_report(
    source: Path = DEFAULT_SOURCE, fixture_path: Path = DEFAULT_FIXTURE
) -> dict[str, Any]:
    """Run the full verification and return a JSON-safe report."""

    if not source.is_file():
        raise VerificationError(f"fixed source workbook not found: {source}")
    rows = _workbook_rows(source)
    _check_rows(rows)
    projection = build_projection(source)

    stored = load_fixture(fixture_path)
    _compare_exact(stored, projection)

    if any("dsTL2" in str(sample["sample_id"]) for sample in stored["samples"]):
        raise VerificationError("committed fixture must be control-only")
    if any(str(sample["condition"]).startswith("dsTL2") for sample in stored["samples"]):
        raise VerificationError("committed fixture must not carry a dsTL2 condition")
    if set(stored["values"]) != {str(analyte["state_id"]) for analyte in MAPPED_ANALYTES}:
        raise VerificationError("committed fixture must carry the four mapped analytes only")

    rep1 = verify_rep1_matches_existing(rows, projection)
    direction = direction_agreement(stored)
    uncertainty = replicate_uncertainty(stored)
    checks = [
        "source-sha256",
        "sheet-list-and-dimensions",
        "header-and-condition-rows",
        "mapped-analyte-rows",
        "control-sample-columns",
        "exact-projection-equals-fixture",
        "fixture-control-only",
        "rep1-equals-existing-fixtures",
        "citation-and-organism",
        "direction-agreement-computed",
        "replicate-uncertainty-computed",
    ]
    return {
        "schema": REPORT_SCHEMA,
        "status": "PASS",
        "checks": [{"name": name, "status": "PASS"} for name in checks],
        "source": {
            "file": str(source),
            "sha256": sha256(source),
            "sha256_expected": SOURCE_SHA256,
            "sha256_matches": True,
            "sheet": SOURCE_SHEET,
            "sheet_row_count": SOURCE_SHEET_ROWS,
            "sheet_column_count": SOURCE_SHEET_COLUMNS,
            "data_row_count": SOURCE_DATA_ROWS,
            "sample_column_count": SOURCE_SAMPLE_COLUMNS,
        },
        "fixture": {
            "path": str(fixture_path),
            "schema": stored["schema"],
            "exact_projection_match": True,
            "control_only": True,
            "mapped_analytes": [analyte["state_id"] for analyte in stored["analytes"]],
            "control_samples": [sample["sample_id"] for sample in stored["samples"]],
        },
        "rep1_matches_existing_fixtures": rep1,
        "cross_replicate_direction_agreement": direction,
        "replicate_uncertainty": uncertainty,
        "boundaries": dict(BOUNDARIES),
    }


def _format_direction(direction: dict[str, Any]) -> list[str]:
    lines = []
    for state_id, units in direction["per_analyte"].items():
        for key, unit in units.items():
            signs = "".join(_SIGN_TEXT[sign] for sign in unit["signs_rep1_rep2_rep3"])
            pairs = unit["unpaired_repeat_pairs"]
            ratios = unit["ratio_t2_over_t1_rep1_rep2_rep3"]
            lines.append(
                f"  {state_id} {key}h: Rep1/2/3 signs {signs}; "
                f"unpaired pairs +{pairs['positive']}/-{pairs['negative']}/"
                f"0:{pairs['zero']} of 9; ratios {ratios[0]:.4g}, {ratios[1]:.4g}, "
                f"{ratios[2]:.4g}"
            )
    summary = direction["summary"]
    lines.append(
        f"  SUMMARY: {summary['unanimous_units']}/{summary['analyte_time_units']} "
        f"analyte x time-pair units unanimous (3/3), "
        f"{summary['majority_units']}/{summary['analyte_time_units']} majority (2/3), "
        f"{summary['split_units']}/{summary['analyte_time_units']} split"
    )
    return lines


def _format_uncertainty(uncertainty: dict[str, Any]) -> list[str]:
    lines = []
    for state_id, times in uncertainty["per_analyte_time"].items():
        parts = []
        for time_h, entry in times.items():
            parts.append(
                f"{time_h}h fold {entry['max_over_min']:.3g} (CV {entry['cv']:.3g})"
            )
        lines.append(f"  {state_id}: " + "; ".join(parts))
    summary = uncertainty["summary"]
    lines.append(
        f"  SUMMARY: max fold spread {summary['max_fold_spread']:.3g}, "
        f"max CV {summary['max_cv']:.3g}, "
        f"{summary['units_with_fold_spread_gt_2']}/"
        f"{summary['analyte_time_units']} analyte x time units with fold spread > 2"
    )
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="fixed source workbook")
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE, help="committed projection fixture")
    parser.add_argument("--json", type=Path, default=None, help="write the JSON report here")
    parser.add_argument(
        "--write",
        action="store_true",
        help="regenerate the committed fixture from the verified source before checking",
    )
    args = parser.parse_args(argv)

    if args.write:
        try:
            projection = build_projection(args.source)
        except VerificationError as error:
            print(f"STAGE G CONTROL REPLICATES: FAIL\n{error}", file=sys.stderr)
            return 1
        except ImportError as error:
            print(
                "STAGE G CONTROL REPLICATES: FAIL\n"
                f"openpyxl is required to read the fixed workbook: {error}",
                file=sys.stderr,
            )
            return 1
        args.fixture.parent.mkdir(parents=True, exist_ok=True)
        args.fixture.write_bytes(canonical_fixture_bytes(projection))

    try:
        report = build_report(args.source, args.fixture)
    except VerificationError as error:
        print(f"STAGE G CONTROL REPLICATES: FAIL\n{error}", file=sys.stderr)
        return 1
    except ImportError as error:
        print(
            "STAGE G CONTROL REPLICATES: FAIL\n"
            f"openpyxl is required to read the fixed workbook: {error}",
            file=sys.stderr,
        )
        return 1

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    source = report["source"]
    fixture = report["fixture"]
    print(f"Source: {source['file']}")
    print(f"  sha256 {source['sha256']} (pinned match: {source['sha256_matches']})")
    print(
        f"  sheet {source['sheet']!r}: {source['sheet_row_count']}x"
        f"{source['sheet_column_count']}, {source['data_row_count']} data rows, "
        f"{source['sample_column_count']} sample columns"
    )
    print(f"Fixture: {fixture['path']}")
    print(
        f"  schema {fixture['schema']}; exact projection match: "
        f"{fixture['exact_projection_match']}; control-only: {fixture['control_only']}"
    )
    print(f"  mapped analytes: {', '.join(fixture['mapped_analytes'])}")
    print(f"  control samples: {', '.join(fixture['control_samples'])}")
    rep1 = report["rep1_matches_existing_fixtures"]
    print("Rep 1 vs existing fixtures:")
    for name in ("time_subset", "panel_subset"):
        entry = rep1[name]
        print(
            f"  {entry['fixture']}: {entry['rows_checked']} rows x "
            f"{entry['samples_per_row']} sample(s), "
            f"{entry['values_checked']} values exactly equal"
        )
    print("Cross-replicate direction agreement (descriptive; no model):")
    for line in _format_direction(report["cross_replicate_direction_agreement"]):
        print(line)
    print("Replicate uncertainty (descriptive spread; no CI, model or holdout):")
    for line in _format_uncertainty(report["replicate_uncertainty"]):
        print(line)
    boundaries = report["boundaries"]
    print(
        "Boundaries: perturbed analysed="
        f"{boundaries['perturbed_samples_analyzed']}, model selected="
        f"{boundaries['model_selected']}, fit={boundaries['model_fit']}, "
        f"holdout used={boundaries['holdout_used']}"
    )
    print("STAGE G CONTROL REPLICATES: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
