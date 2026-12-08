"""Control-only replicate projection tests for the PLOS Biology S9 workbook.

The pinned fixture keeps only the dsGFP control columns of the four G1-mapped
pyrimidine analytes (UMP, UDP, UTP, UDP-glucose) at 6 h, 24 h and 38 h, for the
three source repeat labels.  Values are the source peak areas verbatim.

These tests separate what the metadata states from what it does not state:

* ``Rep 1/2/3`` are source repeat labels only; the workbook does not declare
  biological, technical or independent-study identity;
* the 6/24/38 h columns are independent cross-sections, not one trajectory;
* direction agreement and replicate spread are descriptive only.

No test analyses a dsTL2 perturbed sample, selects a model, fits a parameter,
uses a holdout or claims replicate identity.  Tests that require the fixed local
workbook are skipped when it is absent.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "stage_g_control_replicates.json"
TIME_SUBSET = ROOT / "tests" / "fixtures" / "plos_biology_metabolome_time_subset"
PANEL_SUBSET = ROOT / "tests" / "fixtures" / "plos_biology_metabolome_subset"
TOOL = ROOT / "tools" / "data" / "verify_stage_g_replicates.py"
SOURCE = (
    Path(os.environ.get("CYTOWEAVE_DATA_ROOT", ROOT / "local-data"))
    / "stage_f1_sources"
    / "plos_biology_s009.xlsx"
)

SPEC = importlib.util.spec_from_file_location("cytoweave_verify_stage_g_replicates", TOOL)
tool = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(tool)

HAS_OPENPYXL = importlib.util.find_spec("openpyxl") is not None
FIXED_SOURCE_AVAILABLE = SOURCE.is_file() and HAS_OPENPYXL

SOURCE_SHA256 = "3b893fac38046c84d16e3c21fb5d86537abfaec7bc6e5d7c0dbad5f624c4e2f5"
G1_ORDER = ("UMP", "UDP", "UTP", "UDP_glucose")
RHEA_LABELS = {
    "UMP": "UMP",
    "UDP": "UDP",
    "UTP": "UTP",
    "UDP_glucose": "UDP- glucose",
}
CHEBI = {
    "UMP": "CHEBI:57865",
    "UDP": "CHEBI:58223",
    "UTP": "CHEBI:46398",
    "UDP_glucose": "CHEBI:58885",
}
SOURCE_DATA_ROWS = {"UMP": 8, "UDP": 12, "UTP": 10, "UDP_glucose": 9}
SOURCE_SHEET_ROWS = {"UMP": 11, "UDP": 15, "UTP": 13, "UDP_glucose": 12}
SAMPLE_IDS = (
    "dsGFP_6h_Rep 1",
    "dsGFP_6h_Rep 2",
    "dsGFP_6h_Rep 3",
    "dsGFP_24h_Rep 1",
    "dsGFP_24h_Rep 2",
    "dsGFP_24h_Rep 3",
    "dsGFP_38h_Rep 1",
    "dsGFP_38h_Rep 2",
    "dsGFP_38h_Rep 3",
)
TIME_H = (6.0, 6.0, 6.0, 24.0, 24.0, 24.0, 38.0, 38.0, 38.0)
REPEAT_LABELS = ("1", "2", "3", "1", "2", "3", "1", "2", "3")
COLUMNS = ("C", "E", "G", "I", "K", "M", "O", "Q", "S")
COLUMN_INDEXES = (3, 5, 7, 9, 11, 13, 15, 17, 19)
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
ORGANISM = {
    "scientific_name": "Anopheles gambiae",
    "common_name": "African malaria mosquito",
}
EXPECTED_VALUES = {
    "UMP": (
        5174418.55348696,
        7370368.08473938,
        8097852.33015676,
        29704682.6324373,
        34042494.1651722,
        31139898.8099075,
        1667120.66531427,
        13037284.1595733,
        2054245.84009114,
    ),
    "UDP": (
        10012668.8747809,
        10069492.045028,
        8308279.51701962,
        853575.423912121,
        1269594.40504507,
        2562937.63718885,
        616523.276805085,
        1256745.05438992,
        4538704.9269117,
    ),
    "UTP": (
        17193107.2237606,
        14241287.1944247,
        1871445.65071887,
        1962725.01779836,
        2523427.81277327,
        423508.848595227,
        2256112.63213581,
        1906315.73126167,
        402770.110289879,
    ),
    "UDP_glucose": (
        3522187.87631685,
        4293302.70956951,
        1315469.38830753,
        2578045.77554052,
        3130605.20698026,
        1536877.83383712,
        3219221.99634444,
        3976067.87394962,
        1061266.26295957,
    ),
}
#: (state_id, time pair) -> (per-label signs, unpaired positive, unpaired negative)
EXPECTED_DIRECTION = {
    ("UMP", (6.0, 24.0)): ((1, 1, 1), 9, 0),
    ("UMP", (24.0, 38.0)): ((-1, -1, -1), 0, 9),
    ("UDP", (6.0, 24.0)): ((-1, -1, -1), 0, 9),
    ("UDP", (24.0, 38.0)): ((-1, -1, 1), 4, 5),
    ("UTP", (6.0, 24.0)): ((-1, -1, -1), 2, 7),
    ("UTP", (24.0, 38.0)): ((1, -1, -1), 3, 6),
    ("UDP_glucose", (6.0, 24.0)): ((-1, -1, 1), 3, 6),
    ("UDP_glucose", (24.0, 38.0)): ((1, 1, -1), 6, 3),
}
FORBIDDEN_MODEL_KEYS = {
    "p_value",
    "pvalue",
    "confidence_interval",
    "ci",
    "model",
    "model_fit",
    "fitted",
    "posterior",
    "holdout_split",
    "training",
}


def read_tsv(path: Path) -> tuple[list[str], dict[str, list[float]]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    header = lines[0].split("\t")
    rows: dict[str, list[float]] = {}
    for line in lines[1:]:
        parts = line.split("\t")
        rows[parts[0]] = [float(value) for value in parts[2:]]
    return header[2:], rows


def all_keys(payload: object) -> set[str]:
    keys: set[str] = set()
    if isinstance(payload, dict):
        for key, value in payload.items():
            keys.add(str(key))
            keys |= all_keys(value)
    elif isinstance(payload, list):
        for value in payload:
            keys |= all_keys(value)
    return keys


class ControlReplicateFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.text = FIXTURE.read_text(encoding="utf-8")
        cls.fixture = json.loads(cls.text)

    def test_schema_and_redistributable_source_identity(self) -> None:
        fixture = self.fixture
        self.assertEqual(fixture["schema"], "cytoweave.stage-g-control-replicates/v1")
        self.assertEqual(fixture["fixture_id"], "plos-biology-3002960-control-replicates")
        self.assertEqual(fixture["license"], "CC BY 4.0")
        self.assertEqual(fixture["provider"], "PLOS Biology")
        self.assertEqual(fixture["dataset_url"], "https://doi.org/10.1371/journal.pbio.3002960")
        source = fixture["source"]
        self.assertEqual(source["file"], "plos_biology_s009.xlsx")
        self.assertEqual(source["supplement"], "10.1371/journal.pbio.3002960.s009")
        self.assertEqual(source["sha256"], SOURCE_SHA256)
        self.assertRegex(source["sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(source["sheet"], "S2 Data")
        self.assertEqual(source["header_row"], 1)
        self.assertEqual(source["condition_row"], 2)
        self.assertEqual(source["first_data_row"], 3)
        self.assertEqual(source["sheet_row_count"], 251)
        self.assertEqual(source["sheet_column_count"], 20)
        self.assertEqual(source["data_row_count"], 249)
        self.assertEqual(source["sample_column_count"], 18)

    def test_primary_citation_and_organism_are_anopheles_gambiae(self) -> None:
        self.assertEqual(self.fixture["organism"], ORGANISM)
        self.assertEqual(self.fixture["citation"], CITATION)
        self.assertNotIn("drosophila", self.text.lower())
        self.assertNotIn("drosophila", json.dumps(tool.CITATION).lower())
        self.assertIn("Anopheles gambiae", self.fixture["citation"]["title"])

    def test_only_the_four_mapped_analytes_are_projected(self) -> None:
        analytes = self.fixture["analytes"]
        self.assertEqual(tuple(item["state_id"] for item in analytes), G1_ORDER)
        self.assertEqual(set(self.fixture["values"]), set(G1_ORDER))
        for item in analytes:
            state_id = item["state_id"]
            self.assertEqual(item["rhea_analyte"], RHEA_LABELS[state_id])
            self.assertEqual(item["chebi"], CHEBI[state_id])
            self.assertEqual(item["source_data_row"], SOURCE_DATA_ROWS[state_id])
            self.assertEqual(item["source_sheet_row"], SOURCE_SHEET_ROWS[state_id])
            self.assertEqual(
                item["source_sheet_row"], item["source_data_row"] + 3
            )
            self.assertEqual(item["id_level"], "Level 1 ID")

    def test_all_nine_control_samples_are_present_in_time_then_repeat_order(self) -> None:
        samples = self.fixture["samples"]
        self.assertEqual(tuple(item["sample_id"] for item in samples), SAMPLE_IDS)
        self.assertEqual(tuple(item["time_h"] for item in samples), TIME_H)
        self.assertEqual(tuple(item["repeat_label"] for item in samples), REPEAT_LABELS)
        self.assertEqual(tuple(item["source_column"] for item in samples), COLUMNS)
        self.assertEqual(
            tuple(item["source_column_index"] for item in samples), COLUMN_INDEXES
        )
        for item in samples:
            self.assertTrue(item["sample_id"].startswith("dsGFP_"))
            self.assertEqual(item["condition"], "dsGFP control")
        self.assertEqual(self.fixture["time_unit"], "h")

    def test_projection_values_are_exact_source_peak_areas(self) -> None:
        self.assertEqual(set(self.fixture["values"]), set(G1_ORDER))
        for state_id in G1_ORDER:
            values = self.fixture["values"][state_id]
            self.assertEqual(len(values), len(SAMPLE_IDS), state_id)
            for actual, expected in zip(values, EXPECTED_VALUES[state_id]):
                self.assertIsInstance(actual, float)
                self.assertEqual(actual, expected, state_id)
                self.assertTrue(math.isfinite(actual) and actual > 0.0)

    def test_projection_rule_is_exact_and_control_only(self) -> None:
        rule = self.fixture["projection_rule"]
        self.assertEqual(rule["kind"], "exact projection")
        self.assertIn("dsGFP control", rule["condition"])
        self.assertIn("not an untreated condition", rule["condition"])
        self.assertIn("dsTL2", rule["condition"])
        self.assertIn("excluded", rule["condition"])
        self.assertIn("verbatim", rule["values"])
        self.assertIn("no normalization", rule["values"])
        self.assertNotIn("dsTL2_", self.text)
        self.assertNotIn("dsTL2", json.dumps(self.fixture["values"]))

    def test_design_metadata_separates_repeats_times_and_identity(self) -> None:
        design = self.fixture["design_metadata"]
        self.assertIn("not an individual trajectory", design["time_design"])
        self.assertIn("cross-sectional", design["time_design"])
        self.assertIn(
            "does not declare whether these labels are biological replicates",
            design["repeat_identity"],
        )
        self.assertIn("not treated as independent studies", design["repeats_vs_independent_study"])
        self.assertIn("not assumed to be the same subject", design["pairing_across_times"])
        self.assertIn("control treatment", design["control_condition"])
        self.assertIn("not an untreated condition", design["control_condition"])
        self.assertIn("no model selection", design["inference"])
        self.assertIn("no fitting", design["inference"])
        self.assertIn("no holdout", design["inference"])
        self.assertIn("no intervention", design["inference"])

    def test_fixture_matches_the_repository_tool_constants(self) -> None:
        self.assertEqual(tool.FIXTURE_SCHEMA, self.fixture["schema"])
        self.assertEqual(tool.SOURCE_SHA256, SOURCE_SHA256)
        self.assertEqual(tool.SOURCE_SHEET, "S2 Data")
        self.assertEqual(
            tuple(item["state_id"] for item in tool.MAPPED_ANALYTES), G1_ORDER
        )
        self.assertEqual(tool.CONTROL_SAMPLES, SAMPLE_IDS)
        self.assertEqual(tool.CONTROL_COLUMNS, COLUMNS)
        self.assertEqual(tool.CONTROL_COLUMN_INDEXES, COLUMN_INDEXES)
        self.assertEqual(tool.CITATION, CITATION)
        self.assertEqual(tool.ORGANISM, ORGANISM)


class Rep1MatchesExistingFixturesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))

    def test_rep1_at_6_24_38h_matches_the_time_subset_fixture(self) -> None:
        samples, rows = read_tsv(TIME_SUBSET / "intensities.tsv")
        self.assertEqual(
            tuple(samples),
            ("dsGFP_6h_Rep 1", "dsGFP_24h_Rep 1", "dsGFP_38h_Rep 1"),
        )
        self.assertEqual(len(rows), 8)
        for state_id in G1_ORDER:
            stored = dict(zip(samples, rows[RHEA_LABELS[state_id]]))
            values = self.fixture["values"][state_id]
            self.assertEqual(values[0], stored["dsGFP_6h_Rep 1"], state_id)
            self.assertEqual(values[3], stored["dsGFP_24h_Rep 1"], state_id)
            self.assertEqual(values[6], stored["dsGFP_38h_Rep 1"], state_id)

    def test_rep1_at_6h_matches_the_metabolome_subset_fixture(self) -> None:
        samples, rows = read_tsv(PANEL_SUBSET / "intensities.tsv")
        self.assertIn("dsGFP_6h_Rep 1", samples)
        index = samples.index("dsGFP_6h_Rep 1")
        for state_id in G1_ORDER:
            self.assertEqual(
                self.fixture["values"][state_id][0],
                rows[RHEA_LABELS[state_id]][index],
                state_id,
            )


class CrossReplicateDirectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
        cls.direction = tool.direction_agreement(cls.fixture)

    def test_direction_signs_and_unpaired_pair_counts_are_concrete(self) -> None:
        per_analyte = self.direction["per_analyte"]
        for (state_id, pair), (signs, positive, negative) in EXPECTED_DIRECTION.items():
            key = f"{int(pair[0])}->{int(pair[1])}"
            unit = per_analyte[state_id][key]
            self.assertEqual(tuple(unit["signs_rep1_rep2_rep3"]), signs, (state_id, key))
            self.assertEqual(
                unit["label_agreement"]["positive"], signs.count(1), (state_id, key)
            )
            self.assertEqual(
                unit["label_agreement"]["negative"], signs.count(-1), (state_id, key)
            )
            self.assertEqual(unit["label_agreement"]["zero"], 0, (state_id, key))
            self.assertEqual(
                unit["unpaired_repeat_pairs"]["positive"], positive, (state_id, key)
            )
            self.assertEqual(
                unit["unpaired_repeat_pairs"]["negative"], negative, (state_id, key)
            )
            self.assertEqual(unit["unpaired_repeat_pairs"]["zero"], 0, (state_id, key))

    def test_ratio_magnitudes_are_derived_from_the_exact_fixture_values(self) -> None:
        for state_id in G1_ORDER:
            values = EXPECTED_VALUES[state_id]
            for first_index, second_index in ((0, 3), (3, 6)):
                key = f"{int(TIME_H[first_index])}->{int(TIME_H[second_index])}"
                unit = self.direction["per_analyte"][state_id][key]
                expected = [
                    values[second_index + offset] / values[first_index + offset]
                    for offset in range(3)
                ]
                for actual, wanted in zip(
                    unit["ratio_t2_over_t1_rep1_rep2_rep3"], expected
                ):
                    self.assertAlmostEqual(actual, wanted, places=5, msg=(state_id, key))
                low, high = unit["ratio_range"]
                self.assertAlmostEqual(low, min(expected), places=5)
                self.assertAlmostEqual(high, max(expected), places=5)

    def test_summary_counts_show_four_unanimous_and_four_majority_units(self) -> None:
        summary = self.direction["summary"]
        self.assertEqual(summary["analyte_time_units"], 8)
        self.assertEqual(summary["unanimous_units"], 4)
        self.assertEqual(summary["majority_units"], 4)
        self.assertEqual(summary["split_units"], 0)
        self.assertEqual(len(summary["units"]), 8)
        self.assertEqual(self.direction["time_pairs_h"], [[6.0, 24.0], [24.0, 38.0]])
        self.assertEqual(tuple(self.direction["repeat_labels"]), ("1", "2", "3"))
        self.assertIn("descriptive only", self.direction["definition"])
        self.assertIn("no model", self.direction["definition"])

    def test_direction_report_carries_no_model_or_holdout_keys(self) -> None:
        self.assertEqual(all_keys(self.direction) & FORBIDDEN_MODEL_KEYS, set())


class ReplicateUncertaintyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
        cls.uncertainty = tool.replicate_uncertainty(cls.fixture)

    def test_spread_is_recomputed_from_the_exact_fixture_values(self) -> None:
        for state_id in G1_ORDER:
            values = EXPECTED_VALUES[state_id]
            for time_index, time_h in enumerate((6.0, 24.0, 38.0)):
                series = [
                    values[time_index * 3 + offset] for offset in range(3)
                ]
                entry = self.uncertainty["per_analyte_time"][state_id][str(time_h)]
                self.assertEqual(entry["n"], 3)
                self.assertEqual(entry["min"], min(series))
                self.assertEqual(entry["max"], max(series))
                self.assertEqual(entry["median"], statistics.median(series))
                self.assertAlmostEqual(
                    entry["max_over_min"], max(series) / min(series), places=5
                )
                expected_cv = statistics.pstdev(series) / statistics.fmean(series)
                self.assertAlmostEqual(entry["cv"], expected_cv, places=5)

    def test_summary_reports_concrete_dispersion_without_intervals(self) -> None:
        folds = []
        cvs = []
        for state_id in G1_ORDER:
            values = EXPECTED_VALUES[state_id]
            for time_index in range(3):
                series = [values[time_index * 3 + offset] for offset in range(3)]
                folds.append(max(series) / min(series))
                cvs.append(statistics.pstdev(series) / statistics.fmean(series))
        summary = self.uncertainty["summary"]
        self.assertEqual(summary["analyte_time_units"], 12)
        self.assertEqual(summary["units_with_fold_spread_gt_2"], 9)
        self.assertAlmostEqual(summary["max_fold_spread"], max(folds), places=5)
        self.assertAlmostEqual(summary["max_cv"], max(cvs), places=5)
        self.assertIn("descriptive", self.uncertainty["definition"])
        self.assertIn("no confidence interval", self.uncertainty["definition"])
        self.assertEqual(all_keys(self.uncertainty) & FORBIDDEN_MODEL_KEYS, set())


class ObservationOnlyToolTests(unittest.TestCase):
    def test_tool_never_fits_simulates_or_trains(self) -> None:
        tree = ast.parse(TOOL.read_text(encoding="utf-8"))
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                function = node.func
                if isinstance(function, ast.Name):
                    names.add(function.id)
                elif isinstance(function, ast.Attribute):
                    names.add(function.attr)
        self.assertEqual(
            names & {"fit", "simulate", "train", "optimize", "minimize", "estimate"},
            set(),
        )


@unittest.skipUnless(
    FIXED_SOURCE_AVAILABLE,
    "fixed local PLOS S9 workbook and openpyxl are required for source checks",
)
class FixedSourceVerificationTests(unittest.TestCase):
    def test_projection_regenerates_the_committed_fixture_byte_for_byte(self) -> None:
        projection = tool.build_projection(SOURCE)
        self.assertEqual(
            projection["source"]["sha256"],
            SOURCE_SHA256,
        )
        self.assertEqual(
            tool.canonical_fixture_bytes(projection), FIXTURE.read_bytes()
        )

    def test_full_report_passes_and_rep1_matches_both_existing_fixtures(self) -> None:
        report = tool.build_report(SOURCE, FIXTURE)
        self.assertEqual(report["status"], "PASS")
        self.assertTrue(report["source"]["sha256_matches"])
        self.assertEqual(report["fixture"]["schema"], tool.FIXTURE_SCHEMA)
        self.assertTrue(report["fixture"]["exact_projection_match"])
        self.assertTrue(report["fixture"]["control_only"])
        rep1 = report["rep1_matches_existing_fixtures"]
        self.assertEqual(rep1["time_subset"]["values_checked"], 24)
        self.assertEqual(rep1["panel_subset"]["values_checked"], 8)
        boundaries = report["boundaries"]
        self.assertFalse(boundaries["perturbed_samples_analyzed"])
        self.assertFalse(boundaries["intervention_analysis"])
        self.assertFalse(boundaries["model_selected"])
        self.assertFalse(boundaries["model_fit"])
        self.assertFalse(boundaries["holdout_used"])
        self.assertFalse(boundaries["biological_replicate_identity_inferred"])

    def test_cli_exits_zero_and_prints_observation_only_summary(self) -> None:
        import contextlib
        import io

        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            status = tool.main(["--source", str(SOURCE), "--fixture", str(FIXTURE)])
        output = buffer.getvalue()
        self.assertEqual(status, 0)
        self.assertIn("STAGE G CONTROL REPLICATES: PASS", output)
        self.assertIn("Cross-replicate direction agreement", output)
        self.assertIn("4/8 analyte x time-pair units unanimous", output)
        self.assertIn("max fold spread", output)
        self.assertIn("perturbed analysed=False", output)

    def test_tampered_source_bytes_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            tampered = Path(temporary) / "plos_biology_s009.xlsx"
            payload = bytearray(SOURCE.read_bytes())
            payload[-1] ^= 0xFF
            tampered.write_bytes(bytes(payload))
            with self.assertRaisesRegex(tool.VerificationError, "SHA-256 drift"):
                tool.build_projection(tampered)

    def test_tampered_fixture_value_is_rejected(self) -> None:
        stored = json.loads(FIXTURE.read_text(encoding="utf-8"))
        projection = tool.build_projection(SOURCE)
        stored["values"]["UMP"][0] += 1.0
        with self.assertRaisesRegex(tool.VerificationError, "differs"):
            tool._compare_exact(stored, projection)


if __name__ == "__main__":
    unittest.main()
