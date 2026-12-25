"""A tiny synthetic control bundle exercises the post-challenge intake verifier."""

import json

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from tools.analysis.vcc2026_intake import sha256, verify


def make_bundle(root):
    genes = ["G0", "G1", "G2", "G3", "G4", "G5"]
    arms = ["G0", "G1"]
    manifest = {
        "season": "test", "partition": "val", "panel_id": "test-1",
        "contexts": ["A", "B", "C"],
        "pert_col": "target_gene", "context_col": "context",
        "control_label": "non-targeting",
        "n_genes": len(genes), "n_constructs": len(arms), "cells_per_pert": 2,
        "per_context": {c: {"n_perturbations": len(arms), "control_cells": 4, "n_ntc_ids": 2}
                        for c in "ABC"},
    }
    (root / "manifest.json").write_text(json.dumps(manifest))
    pd.DataFrame({"gene_name": genes}).to_csv(root / "gene_names.csv", index=False)
    pd.DataFrame({"target_gene": arms}).to_csv(root / "pert_counts.csv", index=False)

    for i, c in enumerate("ABC"):
        rng = np.random.default_rng(100 + i)
        rows = np.repeat(np.arange(4), 4)
        cols = rng.integers(0, len(genes), size=len(rows))
        data = rng.integers(1, 8, size=len(rows)).astype(np.int32)
        x = csr_matrix((data, (rows, cols)), shape=(4, len(genes)), dtype=np.int32)
        x.sum_duplicates()
        obs = pd.DataFrame(
            {"target_gene": "non-targeting", "context": c,
             "ntc_id": ["ntc-0", "ntc-0", "ntc-1", "ntc-1"]},
            index=[f"{c}_ctrl_{j:06d}" for j in range(4)],
        )
        a = ad.AnnData(x, obs=obs, var=pd.DataFrame(index=genes))
        a.write_h5ad(root / f"context_{c}.h5ad")

    pins = {
        "schema": "test", "bundle": "controls", "season": "test",
        "partition": "val", "panel_id": "test-1", "contexts": ["A", "B", "C"],
        "n_genes": 6, "n_constructs": 2, "cells_per_context": 4,
        "cells_per_pert": 2, "n_ntc_ids": 2,
        "files": {
            name: {"bytes": (root / name).stat().st_size,
                   "sha256": sha256(root / name)}
            for name in ["context_A.h5ad", "context_B.h5ad", "context_C.h5ad",
                         "gene_names.csv", "pert_counts.csv", "manifest.json"]
        },
    }
    (root / "pins.json").write_text(json.dumps(pins))
    return pins


def test_verify_reports_the_bundle(tmp_path):
    make_bundle(tmp_path)
    report = verify(tmp_path, tmp_path / "pins.json")
    assert report["protocol"] == "cytoweave-vcc2026-controls-audit-1"
    assert report["gene_axis"] == {"n": 6, "unique": 6, "first": "G0", "last": "G5"}
    assert report["perturbations"]["n"] == 2
    for c in "ABC":
        assert report["contexts"][c]["cells"] == 4
        assert report["contexts"][c]["n_ntc_ids"] == 2
        assert report["contexts"][c]["nnz"] > 0


def test_a_changed_pin_or_manifest_is_rejected(tmp_path):
    pins = make_bundle(tmp_path)
    pins["files"]["gene_names.csv"]["sha256"] = "0" * 64
    (tmp_path / "pins.json").write_text(json.dumps(pins))
    with pytest.raises(ValueError, match="pin mismatch"):
        verify(tmp_path, tmp_path / "pins.json")


def test_a_changed_manifest_value_is_rejected(tmp_path):
    pins = make_bundle(tmp_path)
    pins["n_genes"] = 7
    (tmp_path / "pins.json").write_text(json.dumps(pins))
    with pytest.raises(ValueError):
        verify(tmp_path, tmp_path / "pins.json")


def test_a_changed_manifest_pert_col_is_rejected(tmp_path):
    pins = make_bundle(tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    manifest["pert_col"] = "gene"
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    pins["files"]["manifest.json"] = {
        "bytes": (tmp_path / "manifest.json").stat().st_size,
        "sha256": sha256(tmp_path / "manifest.json"),
    }
    (tmp_path / "pins.json").write_text(json.dumps(pins))
    with pytest.raises(ValueError, match="pert_col"):
        verify(tmp_path, tmp_path / "pins.json")
