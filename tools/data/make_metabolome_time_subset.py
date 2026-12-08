"""Build a physical-time metabolite fixture from the fixed PLOS source workbook.

The source is Itoe et al. (2024), *Anopheles gambiae* embryos (malaria vector,
NCBI taxon 7165); the data are NOT Drosophila.  The selected columns are three
cross-sectional dsGFP control Rep 1 samples labelled 6h, 24h and 38h. Values are
copied verbatim. The time labels are physical hours,
but they do not make the samples one individual trajectory or identify dynamics.

Run from the repository root:

    python tools/data/make_metabolome_time_subset.py
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import openpyxl


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("CYTOWEAVE_DATA_ROOT", ROOT / "local-data"))
SOURCE_ROOT = Path(os.environ.get("CYTOWEAVE_SOURCE_ROOT", DATA_ROOT / "stage_f1_sources"))
FIXTURE_ROOT = Path(os.environ.get("CYTOWEAVE_FIXTURE_ROOT", ROOT / "tests" / "fixtures"))
SOURCE = SOURCE_ROOT / "plos_biology_s009.xlsx"
OUT = FIXTURE_ROOT / "plos_biology_metabolome_time_subset"
TIMES = (6.0, 24.0, 38.0)
SAMPLES = tuple(f"dsGFP_{int(time)}h_Rep 1" for time in TIMES)
N_METABOLITES = 8


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    workbook = openpyxl.load_workbook(SOURCE, read_only=True, data_only=True)
    rows = list(workbook["S2 Data"].iter_rows(values_only=True))
    header = rows[0]
    column_index = {str(name): index for index, name in enumerate(header)}
    missing = [sample for sample in SAMPLES if sample not in column_index]
    if missing:
        raise SystemExit(f"Declared physical-time samples not found: {missing}")

    selected = []
    for row in rows[2:]:
        if not str(row[1] or "").startswith("Level 1 ID"):
            continue
        selected.append(row)
        if len(selected) == N_METABOLITES:
            break
    if len(selected) != N_METABOLITES:
        raise SystemExit(f"Expected {N_METABOLITES} Level 1 ID rows, found {len(selected)}")

    OUT.mkdir(parents=True, exist_ok=True)
    table_rows = []
    panel = []
    for row in selected:
        analyte_id = str(row[0]).strip()
        values = [float(row[column_index[sample]]) for sample in SAMPLES]
        if any(value <= 0.0 for value in values):
            raise SystemExit(f"Non-positive source intensity in {analyte_id}: {values}")
        table_rows.append((analyte_id, analyte_id, *(repr(value) for value in values)))
        panel.append({"analyte_id": analyte_id, "analyte_name": analyte_id, "id_level": str(row[1])})

    with (OUT / "intensities.tsv").open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("\t".join(("analyte_id", "analyte_name", *SAMPLES)) + "\n")
        for row in table_rows:
            handle.write("\t".join(row) + "\n")

    manifest = {
        "snapshot_id": "plos-biology-3002960-metabolome-time-subset",
        "provider": "PLOS Biology",
        "dataset_name": "Intensities of metabolites determined by LC-MS in embryos from control and AgTL2-depleted mothers",
        "dataset_url": "https://doi.org/10.1371/journal.pbio.3002960",
        "license": "CC BY 4.0",
        "assay": "untargeted LC-MS metabolomics (peak area)",
        "instrument": "as reported by the study",
        "quantification": "peak area per metabolite and sample; relative intensity only",
        "calibration_refs": {
            "internal_standard": "none declared by the source",
            "calibration_curve": "none declared by the source",
            "note": "peak areas are relative intensities; absolute concentration is not calibrated",
        },
        "detection_limit": None,
        "missing_mechanism": "none: every selected source cell contains a positive peak area",
        "source_files": {"plos_biology_s009.xlsx": {"sha256": sha256(SOURCE)}},
        "source_dimensions": {"rows": len(rows) - 2, "sample_columns": len(header) - 2},
        "subset_rule": {
            "filters": "only rows whose ID level starts with 'Level 1 ID'",
            "analytes": f"first {N_METABOLITES} qualifying rows in source order",
            "samples": "dsGFP Rep 1 columns labelled 6h, 24h and 38h, in increasing time order",
            "values": "source peak areas copied verbatim; no normalization, imputation or batch correction",
            "time": {
                "kind": "physical",
                "values_ref": "time",
                "unit": "h",
                "origin": "source study time labels; no alternative zero origin is inferred",
                "values": list(TIMES),
                "sample_ids": list(SAMPLES),
                "design": "independent cross-sectional samples, not an individual trajectory",
            },
        },
        "panel": panel,
        "samples": list(SAMPLES),
        "subset_files": {"intensities.tsv": {"sha256": sha256(OUT / "intensities.tsv")}},
        "subset_dimensions": {"analytes": len(selected), "samples": len(SAMPLES)},
    }
    (OUT / "snapshot.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    print(json.dumps({
        "samples": list(SAMPLES), "times_h": list(TIMES), "analytes": len(selected),
        "digest": manifest["subset_files"]["intensities.tsv"]["sha256"],
    }, indent=2))


if __name__ == "__main__":
    main()
