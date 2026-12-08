"""Build deterministic real intensity subset fixtures for Stage F1.

Inputs (fixed public sources, stored in the remote data environment and mirrored locally under
``local-data/stage_f1_sources/`` for fixture construction):

* PRIDE PXD006847 (Zhu et al. 2018) MaxQuant ``Vail_Prep_Vail_proteinGroups.txt``
  — LFQ intensities of HeLa samples at 10/40/140 cells.
* PLOS Biology 2024 supplementary ``10.1371/journal.pbio.3002960.s009`` — LC-MS
  metabolite peak areas from *Anopheles gambiae* embryos (Itoe et al. 2024,
  malaria vector, NCBI taxon 7165).  This dataset is NOT Drosophila; the
  independent Rhea/UniProt structural evidence is Drosophila (taxon 7227).

Both subsets keep the source values verbatim: no normalization, no imputation,
no batch correction.  Zeros in the MaxQuant LFQ columns are kept as ``0`` and
are interpreted by the adapter as below-detection measurements under a declared
rule; the metabolome subset contains no zeros and no missing values.

Run from the repository root:

    python tools/data/make_intensity_subsets.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

import openpyxl


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("CYTOWEAVE_DATA_ROOT", ROOT / "local-data"))
SOURCES = Path(os.environ.get("CYTOWEAVE_SOURCE_ROOT", DATA_ROOT / "stage_f1_sources"))
FIXTURES = Path(os.environ.get("CYTOWEAVE_FIXTURE_ROOT", ROOT / "tests" / "fixtures"))

PROTEOME_SOURCE = SOURCES / "Vail_Prep_Vail_proteinGroups.txt"
METABOLOME_SOURCE = SOURCES / "plos_biology_s009.xlsx"

PROTEOME_OUT = FIXTURES / "pxd006847_proteome_subset"
METABOLOME_OUT = FIXTURES / "plos_biology_metabolome_subset"

N_ALL_POSITIVE = 5
N_CENSORED = 3
N_METABOLITES = 8


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_tsv(path: Path, header: tuple[str, ...], rows: list[tuple[str, ...]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("\t".join(header) + "\n")
        for row in rows:
            handle.write("\t".join(row) + "\n")


def build_proteome() -> dict:
    with PROTEOME_SOURCE.open(newline="", encoding="utf-8", errors="replace") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fields = list(reader.fieldnames or ())
        rows = list(reader)
    lfq_columns = [name for name in fields if name.startswith("LFQ intensity ")]
    sample_ids = [name[len("LFQ intensity "):] for name in lfq_columns]

    def clean(row: dict) -> bool:
        return not row.get("Potential contaminant") and not row.get("Reverse") and not row.get("Only identified by site")

    def values(row: dict) -> list[float]:
        out = []
        for name in lfq_columns:
            raw = (row.get(name) or "").strip()
            out.append(float(raw) if raw else 0.0)
        return out

    clean_rows = [row for row in rows if clean(row)]
    all_positive = [row for row in clean_rows if all(value > 0 for value in values(row))]
    censored = [
        row for row in clean_rows
        if any(value == 0 for value in values(row)) and any(value > 0 for value in values(row))
    ]
    selected = all_positive[:N_ALL_POSITIVE] + censored[:N_CENSORED]

    header = ("analyte_id", "analyte_name") + tuple(sample_ids)
    tsv_rows = []
    panel = []
    for row in selected:
        analyte_id = row["Protein IDs"].strip()
        gene_names = row["Gene names"].strip()
        members = tuple(item.strip() for item in analyte_id.split(";") if item.strip())
        tsv_rows.append((analyte_id, gene_names) + tuple(repr(value) for value in values(row)))
        panel.append({
            "analyte_id": analyte_id,
            "analyte_name": gene_names,
            "protein_group_members": list(members),
            "gene_names": [item.strip() for item in gene_names.split(";") if item.strip()],
            "zero_samples": [sample for sample, value in zip(sample_ids, values(row)) if value == 0],
        })

    write_tsv(PROTEOME_OUT / "intensities.tsv", header, tsv_rows)

    subset_values = [value for row in selected for value in values(row) if value > 0]
    detection_limit = min(subset_values)

    manifest = {
        "snapshot_id": "pride-pxd006847-proteome-subset",
        "provider": "PRIDE / ProteomeXchange",
        "dataset_name": "Nanodroplet processing platform for deep, quantitative proteome profiling of 10-100 mammalian cells",
        "dataset_url": "https://www.ebi.ac.uk/pride/archive/projects/PXD006847",
        "license": "EBI Terms of Use",
        "assay": "label-free LC-MS/MS proteomics (MaxQuant proteinGroups, LFQ intensity)",
        "instrument": "Orbitrap Elite (as reported by the study)",
        "quantification": "MaxQuant LFQ intensity; 0 means not quantified in that sample",
        "calibration_refs": {
            "internal_standard": "none declared by the source",
            "calibration_curve": "none declared by the source",
            "note": "LFQ intensities are relative; no absolute concentration calibration is provided",
        },
        "detection_limit": {
            "value": detection_limit,
            "unit": "1",
            "rule": "minimum positive LFQ intensity in the declared subset; MaxQuant 0 is treated as below this limit",
            "identified_from_model": False,
        },
        "missing_mechanism": "MNAR: MaxQuant reports 0 for proteins not quantified in a sample",
        "source_files": {
            "Vail_Prep_Vail_proteinGroups.txt": {"sha256": sha256(PROTEOME_SOURCE)},
        },
        "source_dimensions": {"rows": len(rows), "lfq_columns": len(lfq_columns)},
        "subset_rule": {
            "filters": "Potential contaminant, Reverse and Only identified by site rows are excluded",
            "analytes": (
                f"first {N_ALL_POSITIVE} all-positive rows in source order, then first {N_CENSORED} rows "
                "with at least one zero and at least one positive LFQ value"
            ),
            "samples": "all LFQ intensity columns in source order",
            "values": "source LFQ intensities copied verbatim; no normalization, imputation or batch correction",
        },
        "panel": panel,
        "samples": sample_ids,
        "subset_files": {"intensities.tsv": {"sha256": sha256(PROTEOME_OUT / "intensities.tsv")}},
        "subset_dimensions": {"analytes": len(selected), "samples": len(sample_ids)},
    }
    (PROTEOME_OUT / "snapshot.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    return manifest


def build_metabolome() -> dict:
    workbook = openpyxl.load_workbook(METABOLOME_SOURCE, read_only=True, data_only=True)
    sheet = workbook["S2 Data"]
    rows = list(sheet.iter_rows(values_only=True))
    header = rows[0]
    sample_columns = [
        (index, str(name))
        for index, name in enumerate(header)
        if index >= 2 and "6h" in str(name)
    ]
    sample_ids = [name for _, name in sample_columns]

    selected = []
    for row in rows[2:]:
        level = str(row[1] or "")
        if not level.startswith("Level 1 ID"):
            continue
        selected.append(row)
        if len(selected) == N_METABOLITES:
            break

    tsv_header = ("analyte_id", "analyte_name") + tuple(sample_ids)
    tsv_rows = []
    panel = []
    for row in selected:
        analyte_id = str(row[0]).strip()
        tsv_rows.append(
            (analyte_id, analyte_id)
            + tuple(repr(float(row[index])) for index, _ in sample_columns)
        )
        panel.append({
            "analyte_id": analyte_id,
            "analyte_name": analyte_id,
            "id_level": str(row[1]),
        })

    write_tsv(METABOLOME_OUT / "intensities.tsv", tsv_header, tsv_rows)

    manifest = {
        "snapshot_id": "plos-biology-3002960-metabolome-subset",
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
        "missing_mechanism": "none: the source table reports a positive peak area for every selected cell",
        "source_files": {
            "plos_biology_s009.xlsx": {"sha256": sha256(METABOLOME_SOURCE)},
        },
        "source_dimensions": {"rows": len(rows) - 2, "sample_columns": len(header) - 2},
        "subset_rule": {
            "filters": "only rows whose ID level starts with 'Level 1 ID'",
            "analytes": f"first {N_METABOLITES} qualifying rows in source order",
            "samples": "the six 6h sample columns in source order",
            "values": "source peak areas copied verbatim; no normalization, imputation or batch correction",
            "time": (
                "source time points exist (6h/24h/38h) but the subset keeps a single 6h condition; "
                "no observation time axis is declared"
            ),
        },
        "panel": panel,
        "samples": sample_ids,
        "subset_files": {"intensities.tsv": {"sha256": sha256(METABOLOME_OUT / "intensities.tsv")}},
        "subset_dimensions": {"analytes": len(selected), "samples": len(sample_ids)},
    }
    (METABOLOME_OUT / "snapshot.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    return manifest


def main() -> None:
    proteome = build_proteome()
    metabolome = build_metabolome()
    print(json.dumps({
        "proteome": {
            "analytes": proteome["subset_dimensions"]["analytes"],
            "samples": proteome["subset_dimensions"]["samples"],
            "detection_limit": proteome["detection_limit"]["value"],
            "digest": proteome["subset_files"]["intensities.tsv"]["sha256"],
        },
        "metabolome": {
            "analytes": metabolome["subset_dimensions"]["analytes"],
            "samples": metabolome["subset_dimensions"]["samples"],
            "digest": metabolome["subset_files"]["intensities.tsv"]["sha256"],
        },
    }, indent=2))


if __name__ == "__main__":
    main()
