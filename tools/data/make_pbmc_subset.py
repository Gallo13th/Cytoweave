"""Build a deterministic real-data subset fixture from the fixed 10x snapshot.

Run in the remote data environment where the full snapshot is stored:

    python3 make_pbmc_subset.py

The subset keeps raw integer UMI counts and rewrites the three 10x files in
their original MatrixMarket/TSV formats so the real adapter path is exercised
locally.  Source digests and the selection rule are recorded in snapshot.json.
"""

import gzip
import hashlib
import io
import json
import os
import pathlib

DATA_ROOT = pathlib.Path(os.environ.get("CYTOWEAVE_DATA_ROOT", pathlib.Path.home() / "aivc_data"))
FIXTURE_ROOT = pathlib.Path(os.environ.get("CYTOWEAVE_FIXTURE_ROOT", DATA_ROOT / "fixture"))
SRC = DATA_ROOT / "pbmc_1k_v3/filtered_feature_bc_matrix"
TARBALL = DATA_ROOT / "pbmc_1k_v3/pbmc_1k_v3_filtered_feature_bc_matrix.tar.gz"
OUT = FIXTURE_ROOT / "pbmc_1k_v3_subset"

PANEL = [
    "ENSG00000167286",  # CD3D
    "ENSG00000156738",  # MS4A1
    "ENSG00000090382",  # LYZ
    "ENSG00000105374",  # NKG7
    "ENSG00000115523",  # GNLY
    "ENSG00000196154",  # S100A4
    "ENSG00000019582",  # CD74
    "ENSG00000075624",  # ACTB
]
N_CELLS = 200


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _deterministic_gzip(path: pathlib.Path):
    """Write gzip bytes reproducibly (fixed mtime, no embedded file name)."""

    raw = path.open("wb")
    stream = gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=9, mtime=0)
    return io.TextIOWrapper(stream, encoding="utf-8", newline="\n")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    with gzip.open(SRC / "features.tsv.gz", "rt") as handle:
        features = [line.rstrip("\n").split("\t") for line in handle]
    with gzip.open(SRC / "barcodes.tsv.gz", "rt") as handle:
        barcodes = [line.rstrip("\n") for line in handle]
    assert all(len(row) == 3 for row in features)

    row_index = {row[0]: index for index, row in enumerate(features)}
    missing = [gene for gene in PANEL if gene not in row_index]
    assert not missing, missing
    panel_rows = [row_index[gene] for gene in PANEL]
    row_to_new = {old: new for new, old in enumerate(panel_rows)}
    selected_barcodes = barcodes[:N_CELLS]

    entries = []
    with gzip.open(SRC / "matrix.mtx.gz", "rt") as handle:
        header = handle.readline().strip()
        assert header == "%%MatrixMarket matrix coordinate integer general", header
        line = handle.readline()
        while line.startswith("%"):
            line = handle.readline()
        n_rows, n_cols, _nnz = (int(item) for item in line.split())
        assert (n_rows, n_cols) == (len(features), len(barcodes)), (n_rows, n_cols)
        for line in handle:
            row, col, value = (int(item) for item in line.split())
            if row - 1 in row_to_new and col - 1 < N_CELLS:
                entries.append((row_to_new[row - 1] + 1, col, value))

    entries.sort(key=lambda item: (item[1], item[0]))

    with _deterministic_gzip(OUT / "matrix.mtx.gz") as handle:
        handle.write("%%MatrixMarket matrix coordinate integer general\n")
        handle.write("%subset_of: 10x Genomics pbmc_1k_v3 filtered_feature_bc_matrix (Cell Ranger 3.0.0)\n")
        handle.write(f"%subset_rule: first {N_CELLS} barcodes in source order; {len(PANEL)} declared panel genes\n")
        handle.write(f"{len(PANEL)} {N_CELLS} {len(entries)}\n")
        for row, col, value in entries:
            handle.write(f"{row} {col} {value}\n")

    with _deterministic_gzip(OUT / "features.tsv.gz") as handle:
        for gene in PANEL:
            handle.write("\t".join(features[row_index[gene]]) + "\n")

    with _deterministic_gzip(OUT / "barcodes.tsv.gz") as handle:
        for barcode in selected_barcodes:
            handle.write(barcode + "\n")

    manifest = {
        "snapshot_id": "10x-pbmc-1k-v3-subset",
        "provider": "10x Genomics",
        "dataset_name": "1k PBMCs from a healthy donor (v3 chemistry)",
        "dataset_url": "https://www.10xgenomics.com/datasets/1-k-pbmcs-from-a-healthy-donor-v-3-chemistry-3-0-0",
        "license": "CC BY 4.0",
        "chemistry": "10x Chromium Single Cell 3' v3",
        "cellranger_version": "3.0.0",
        "assembly": "GRCh38",
        "feature_reference": "10x GRCh38 reference (Cell Ranger 3.0.0)",
        "source_files": {
            "tarball": {
                "name": TARBALL.name,
                "sha256": sha256(TARBALL),
            },
            "matrix.mtx.gz": {"sha256": sha256(SRC / "matrix.mtx.gz")},
            "features.tsv.gz": {"sha256": sha256(SRC / "features.tsv.gz")},
            "barcodes.tsv.gz": {"sha256": sha256(SRC / "barcodes.tsv.gz")},
        },
        "source_dimensions": {"features": len(features), "barcodes": len(barcodes)},
        "subset_rule": {
            "cells": f"first {N_CELLS} barcodes in source order",
            "genes": "declared panel in declared order",
            "counts": "raw integer UMI counts copied without normalization, filtering or transposition",
        },
        "panel": [
            {
                "ensembl_id": gene,
                "symbol": features[row_index[gene]][1],
                "feature_type": features[row_index[gene]][2],
            }
            for gene in PANEL
        ],
        "subset_files": {
            name: {"sha256": sha256(OUT / name)}
            for name in ("matrix.mtx.gz", "features.tsv.gz", "barcodes.tsv.gz")
        },
        "subset_dimensions": {
            "features": len(PANEL),
            "barcodes": N_CELLS,
            "nnz": len(entries),
        },
    }
    (OUT / "snapshot.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"nnz": len(entries), "digests": manifest["subset_files"]}, indent=2))


if __name__ == "__main__":
    main()
