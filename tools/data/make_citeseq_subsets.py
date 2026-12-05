"""Build deterministic CITE-seq subset fixtures for the Stage E real-omics demo.

Run in the remote data environment where the full 10x ``pbmc_1k_protein_v3`` snapshot lives:

    python3 make_citeseq_subsets.py --genes ENSG...,ENSG... --adts CD4,PD-1 --cells 200

Two fixtures are written from the same cells, so both modalities share one
biological context:

* ``pbmc_1k_protein_v3_gex_subset`` — Gene Expression features (raw UMI counts);
* ``pbmc_1k_protein_v3_adt_subset`` — Antibody Capture features (raw ADT counts).

Counts are copied verbatim: no normalization, filtering or transposition.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import pathlib


DATA_ROOT = pathlib.Path(os.environ.get("CYTOWEAVE_DATA_ROOT", pathlib.Path.home() / "aivc_data"))
SRC = DATA_ROOT / "pbmc_1k_protein_v3/filtered_feature_bc_matrix"
TARBALL = DATA_ROOT / "pbmc_1k_protein_v3/pbmc_1k_protein_v3_filtered_feature_bc_matrix.tar.gz"
OUT_ROOT = pathlib.Path(os.environ.get("CYTOWEAVE_FIXTURE_ROOT", DATA_ROOT / "fixture"))
DATASET_URL = "https://www.10xgenomics.com/datasets/1-k-pbmcs-with-surface-protein-antibodies-v-3-chemistry-3-0-0"


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def deterministic_gzip(path: pathlib.Path):
    raw = path.open("wb")
    stream = gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=9, mtime=0)
    import io

    return io.TextIOWrapper(stream, encoding="utf-8", newline="\n")


def read_source():
    with gzip.open(SRC / "features.tsv.gz", "rt") as handle:
        features = [line.rstrip("\n").split("\t") for line in handle]
    with gzip.open(SRC / "barcodes.tsv.gz", "rt") as handle:
        barcodes = [line.rstrip("\n") for line in handle]
    entries = []
    with gzip.open(SRC / "matrix.mtx.gz", "rt") as handle:
        header = handle.readline().strip()
        assert header == "%%MatrixMarket matrix coordinate integer general", header
        line = handle.readline()
        while line.startswith("%"):
            line = handle.readline()
        n_rows, n_cols, _nnz = (int(item) for item in line.split())
        assert (n_rows, n_cols) == (len(features), len(barcodes))
        for line in handle:
            row, col, value = (int(item) for item in line.split())
            entries.append((row - 1, col - 1, value))
    return features, barcodes, entries


def write_subset(name: str, feature_type: str, selected_rows: list[int], features, barcodes, entries, n_cells: int, extra: dict) -> dict:
    out = OUT_ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    row_to_new = {old: new for new, old in enumerate(selected_rows)}
    kept = [
        (row_to_new[row], col, value)
        for row, col, value in entries
        if row in row_to_new and col < n_cells
    ]
    kept.sort(key=lambda item: (item[1], item[0]))

    with deterministic_gzip(out / "matrix.mtx.gz") as handle:
        handle.write("%%MatrixMarket matrix coordinate integer general\n")
        handle.write(f"%subset_of: 10x Genomics pbmc_1k_protein_v3 filtered_feature_bc_matrix\n")
        handle.write(f"%subset_rule: first {n_cells} barcodes; declared {feature_type} features\n")
        handle.write(f"{len(selected_rows)} {n_cells} {len(kept)}\n")
        for row, col, value in kept:
            handle.write(f"{row + 1} {col + 1} {value}\n")

    with deterministic_gzip(out / "features.tsv.gz") as handle:
        for row in selected_rows:
            handle.write("\t".join(features[row]) + "\n")

    with deterministic_gzip(out / "barcodes.tsv.gz") as handle:
        for barcode in barcodes[:n_cells]:
            handle.write(barcode + "\n")

    manifest = {
        "snapshot_id": f"10x-pbmc-1k-protein-v3-{feature_type.split()[0].lower()}-subset",
        "provider": "10x Genomics",
        "dataset_name": "1k PBMCs with surface protein antibodies (v3 chemistry)",
        "dataset_url": DATASET_URL,
        "license": "CC BY 4.0",
        "chemistry": "10x Chromium Single Cell 3' v3 with Feature Barcoding",
        "cellranger_version": "3.0.0",
        "assembly": "GRCh38",
        "feature_reference": "10x GRCh38 reference (Cell Ranger 3.0.0)",
        "feature_type": feature_type,
        "source_files": {
            "tarball": {"name": TARBALL.name, "sha256": sha256(TARBALL)},
            "matrix.mtx.gz": {"sha256": sha256(SRC / "matrix.mtx.gz")},
            "features.tsv.gz": {"sha256": sha256(SRC / "features.tsv.gz")},
            "barcodes.tsv.gz": {"sha256": sha256(SRC / "barcodes.tsv.gz")},
        },
        "source_dimensions": {"features": len(features), "barcodes": len(barcodes)},
        "subset_rule": {
            "cells": f"first {n_cells} barcodes in source order",
            "features": f"declared {feature_type} features in declared order",
            "counts": "raw integer counts copied without normalization, filtering or transposition",
            **extra,
        },
        "panel": [
            {
                "feature_id": features[row][0],
                "feature_name": features[row][1],
                "feature_type": features[row][2],
            }
            for row in selected_rows
        ],
        "subset_files": {
            name_: {"sha256": sha256(out / name_)}
            for name_ in ("matrix.mtx.gz", "features.tsv.gz", "barcodes.tsv.gz")
        },
        "subset_dimensions": {"features": len(selected_rows), "barcodes": n_cells, "nnz": len(kept)},
    }
    (out / "snapshot.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return {"name": name, "features": len(selected_rows), "nnz": len(kept), "digest": manifest["subset_files"]["matrix.mtx.gz"]["sha256"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--genes", required=True, help="comma-separated Ensembl gene IDs")
    parser.add_argument("--adts", required=True, help="comma-separated antibody feature IDs")
    parser.add_argument("--cells", type=int, default=200)
    arguments = parser.parse_args()

    genes = [item.strip() for item in arguments.genes.split(",") if item.strip()]
    adts = [item.strip() for item in arguments.adts.split(",") if item.strip()]
    features, barcodes, entries = read_source()

    gene_rows = []
    for gene in genes:
        matches = [index for index, row in enumerate(features) if row[0] == gene and row[2] == "Gene Expression"]
        if len(matches) != 1:
            raise SystemExit(f"gene {gene} not found uniquely: {matches}")
        gene_rows.append(matches[0])

    adt_rows = []
    for adt in adts:
        matches = [index for index, row in enumerate(features) if row[0] == adt and row[2] == "Antibody Capture"]
        if len(matches) != 1:
            raise SystemExit(f"ADT {adt} not found uniquely: {matches}")
        adt_rows.append(matches[0])

    results = [
        write_subset(
            "pbmc_1k_protein_v3_gex_subset", "Gene Expression", gene_rows, features, barcodes, entries,
            arguments.cells, {"genes": "declared Ensembl gene IDs"},
        ),
        write_subset(
            "pbmc_1k_protein_v3_adt_subset", "Antibody Capture", adt_rows, features, barcodes, entries,
            arguments.cells, {"antibodies": "declared antibody feature IDs"},
        ),
    ]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
