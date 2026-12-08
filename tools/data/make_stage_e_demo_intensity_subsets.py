"""Build deterministic intensity subset fixtures for the Stage E real-omics demo.

Sources (fixed, mirrored under ``local-data/stage_f1_sources/``):

* PRIDE PXD006847 MaxQuant ``proteinGroups`` LFQ intensities (HeLa);
* PLOS Biology 2024 supplementary LC-MS metabolite peak areas from *Anopheles
  gambiae* embryos (Itoe et al. 2024, malaria vector, NCBI taxon 7165).
  This is NOT Drosophila; the fixed Rhea/UniProt structural evidence used by
  other stages is independently Drosophila melanogaster (taxon 7227).

Written fixtures:

* ``tests/fixtures/stage_e_demo_proteome_subset`` — declared UniProt accessions;
* ``tests/fixtures/stage_e_demo_metabolome_subset`` — declared metabolite names.

Source values are copied verbatim; MaxQuant ``0`` is kept as ``0`` and is
interpreted by the adapter as below the declared detection limit.

Run from the repository root:

    python tools/data/make_stage_e_demo_intensity_subsets.py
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
FIXTURE_ROOT = Path(os.environ.get("CYTOWEAVE_FIXTURE_ROOT", ROOT / "tests" / "fixtures"))
PROTEOME_SOURCE = SOURCES / "Vail_Prep_Vail_proteinGroups.txt"
METABOLOME_SOURCE = SOURCES / "plos_biology_s009.xlsx"
PROTEOME_OUT = FIXTURE_ROOT / "stage_e_demo_proteome_subset"
METABOLOME_OUT = FIXTURE_ROOT / "stage_e_demo_metabolome_subset"

PROTEOME_ACCESSIONS = ("P63208", "Q8NE71")  # SKP1, ABCF1
METABOLITE_NAMES = ("Creatinine",)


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

    selected = []
    for accession in PROTEOME_ACCESSIONS:
        matches = [
            row for row in rows
            if not row.get("Potential contaminant") and not row.get("Reverse")
            and not row.get("Only identified by site")
            and accession in {item.strip() for item in (row.get("Protein IDs") or "").split(";")}
        ]
        if len(matches) != 1:
            raise SystemExit(f"accession {accession} matched {len(matches)} rows")
        selected.append((accession, matches[0]))

    header = ("analyte_id", "analyte_name") + tuple(sample_ids)
    tsv_rows = []
    panel = []
    positive_values: list[float] = []
    for accession, row in selected:
        values = []
        for column in lfq_columns:
            raw = (row.get(column) or "").strip()
            value = float(raw) if raw else 0.0
            values.append(value)
            if value > 0:
                positive_values.append(value)
        analyte_id = row["Protein IDs"].strip()
        tsv_rows.append((analyte_id, row["Gene names"].strip()) + tuple(repr(value) for value in values))
        panel.append({
            "analyte_id": analyte_id,
            "analyte_name": row["Gene names"].strip(),
            "accession": accession,
            "protein_group_members": [item.strip() for item in analyte_id.split(";") if item.strip()],
            "gene_names": [item.strip() for item in row["Gene names"].split(";") if item.strip()],
            "zero_samples": [sample for sample, value in zip(sample_ids, values) if value == 0],
        })

    write_tsv(PROTEOME_OUT / "intensities.tsv", header, tsv_rows)
    detection_limit = min(positive_values)

    manifest = {
        "snapshot_id": "stage-e-demo-proteome-subset",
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
        "source_files": {"Vail_Prep_Vail_proteinGroups.txt": {"sha256": sha256(PROTEOME_SOURCE)}},
        "source_dimensions": {"rows": len(rows), "lfq_columns": len(lfq_columns)},
        "subset_rule": {
            "filters": "Potential contaminant, Reverse and Only identified by site rows are excluded",
            "analytes": "declared UniProt accessions in declared order",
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
    rows = list(workbook["S2 Data"].iter_rows(values_only=True))
    header = rows[0]
    sample_columns = [(index, str(name)) for index, name in enumerate(header) if index >= 2 and "6h" in str(name)]
    sample_ids = [name for _, name in sample_columns]

    selected = []
    for name in METABOLITE_NAMES:
        matches = [row for row in rows[2:] if str(row[0]).strip() == name]
        if len(matches) != 1:
            raise SystemExit(f"metabolite {name} matched {len(matches)} rows")
        selected.append(matches[0])

    tsv_header = ("analyte_id", "analyte_name") + tuple(sample_ids)
    tsv_rows = []
    panel = []
    for row in selected:
        analyte_id = str(row[0]).strip()
        tsv_rows.append(
            (analyte_id, analyte_id) + tuple(repr(float(row[index])) for index, _ in sample_columns)
        )
        panel.append({"analyte_id": analyte_id, "analyte_name": analyte_id, "id_level": str(row[1])})

    write_tsv(METABOLOME_OUT / "intensities.tsv", tsv_header, tsv_rows)

    manifest = {
        "snapshot_id": "stage-e-demo-metabolome-subset",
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
        "source_files": {"plos_biology_s009.xlsx": {"sha256": sha256(METABOLOME_SOURCE)}},
        "source_dimensions": {"rows": len(rows) - 2, "sample_columns": len(header) - 2},
        "subset_rule": {
            "filters": "declared metabolite names with a Level 1 ID",
            "analytes": "declared metabolite names in declared order",
            "samples": "the six 6h sample columns in source order",
            "values": "source peak areas copied verbatim; no normalization, imputation or batch correction",
            "time": "source time points exist but the subset keeps a single 6h condition; no observation time axis is declared",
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
            "analytes": [item["analyte_id"] for item in proteome["panel"]],
            "detection_limit": proteome["detection_limit"]["value"],
            "digest": proteome["subset_files"]["intensities.tsv"]["sha256"],
        },
        "metabolome": {
            "analytes": [item["analyte_id"] for item in metabolome["panel"]],
            "digest": metabolome["subset_files"]["intensities.tsv"]["sha256"],
        },
    }, indent=2))


if __name__ == "__main__":
    main()
