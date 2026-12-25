"""Verify and summarize a recovered VCC 2026 control bundle.

The challenge portal no longer serves the control bundles without an eligible
account.  A public Git LFS mirror of the validation-phase bundle (contexts
A, B, C) is pinned in ``docs/audit/vcc26/pins.json``.  This module reads the
bundle where it is stored, checks the pinned bytes and the layout described
by its own manifest, and writes a small audit record.  Expression matrices
stay on the data host; nothing here copies them into the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PINS = ROOT / "docs/audit/vcc26/pins.json"
BLOCK = 2048


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _expect(condition, message):
    if not condition:
        raise ValueError(message)


def _check_axis(root, manifest):
    genes = pd.read_csv(root / "gene_names.csv")
    _expect(list(genes.columns) == ["gene_name"], "gene_names.csv columns")
    names = genes["gene_name"].astype(str).to_numpy()
    _expect(len(names) == manifest["n_genes"], "gene count")
    _expect(len(set(names)) == len(names), "duplicate genes")
    _expect(all(name and name == name.strip() for name in names), "gene symbol padding")

    targets = pd.read_csv(root / "pert_counts.csv")
    _expect(list(targets.columns) == ["target_gene"], "pert_counts.csv columns")
    arms = targets["target_gene"].astype(str).to_numpy()
    _expect(len(arms) == manifest["n_constructs"], "target count")
    _expect(len(set(arms)) == len(arms), "duplicate targets")
    _expect("non-targeting" not in set(arms), "control label in target list")
    _expect(set(arms) <= set(names), "target outside gene axis")
    return names, arms


def _check_context(path, ctx, manifest, names):
    import anndata as ad

    span = manifest["per_context"][ctx]
    expected = (span["control_cells"], manifest["n_genes"])
    a = ad.read_h5ad(path, backed="r")
    try:
        _expect(a.shape == expected, f"{ctx} shape")
        _expect(list(a.obs.columns) == ["target_gene", "context", "ntc_id"], f"{ctx} obs columns")
        _expect(a.obs_names.is_unique, f"{ctx} cell ids")
        _expect(a.var_names.is_unique, f"{ctx} gene ids")
        _expect(np.array_equal(a.var_names.to_numpy().astype(object), names.astype(object)),
                f"{ctx} gene axis order")
        _expect(a.obs["target_gene"].astype(str).eq(manifest["control_label"]).all(),
                f"{ctx} target_gene")
        _expect(a.obs["context"].astype(str).eq(ctx).all(), f"{ctx} context column")
        ntc = a.obs["ntc_id"].astype(str)
        _expect(ntc.nunique() == span["n_ntc_ids"], f"{ctx} ntc ids")
        counts = ntc.value_counts()
        _expect(int(counts.min()) == int(counts.max()) == manifest["cells_per_pert"],
                f"{ctx} cells per ntc_id")

        x = a.X
        nnz = 0
        depth = np.zeros(a.n_obs, dtype=np.int64)
        largest = 0
        for start in range(0, a.n_obs, BLOCK):
            block = x[start:start + BLOCK]
            _expect(block.has_canonical_format, f"{ctx} CSR canonical")
            values = block.data
            _expect(values.dtype.kind in "iu" or np.equal(values, np.floor(values)).all(),
                    f"{ctx} integer counts")
            _expect(values.size == 0 or (np.isfinite(values).all() and (values > 0).all()),
                    f"{ctx} non-positive stored entries")
            nnz += int(block.nnz)
            depth[start:start + block.shape[0]] = np.rint(block.sum(axis=1)).astype(np.int64).ravel()
            if values.size:
                largest = max(largest, int(values.max()))
        _expect(depth.min() >= 1, f"{ctx} empty cell")
        return dict(
            cells=int(a.n_obs), genes=int(a.n_vars), nnz=nnz,
            median_depth=float(np.median(depth)), min_depth=int(depth.min()),
            max_depth=int(depth.max()), mean_depth=float(depth.mean()),
            max_count=largest, n_ntc_ids=int(ntc.nunique()),
            cells_per_ntc_id=[int(counts.min()), int(counts.max())],
        )
    finally:
        a.file.close()


def verify(root, pins_path=PINS):
    """Raise ValueError on any mismatch; return the JSON-serializable record."""
    root = Path(root)
    pins_path = Path(pins_path)
    pins = json.loads(pins_path.read_text())
    manifest = json.loads((root / "manifest.json").read_text())

    for key in ("season", "partition", "panel_id", "contexts", "pert_col", "context_col",
                "control_label", "n_genes", "n_constructs", "per_context", "cells_per_pert"):
        _expect(key in manifest, f"manifest missing {key}")
    for key in ("season", "partition", "panel_id", "n_genes", "n_constructs",
                "contexts", "cells_per_pert"):
        _expect(manifest[key] == pins[key], f"manifest {key} != pin")
    _expect(sorted(manifest["contexts"]) == sorted(pins["contexts"]), "contexts")
    _expect(manifest["pert_col"] == "target_gene", "pert_col")
    _expect(manifest["context_col"] == "context", "context_col")
    _expect(manifest["control_label"] == "non-targeting", "control_label")

    files = {}
    for name, want in pins["files"].items():
        path = root / name
        _expect(path.is_file(), f"missing file {name}")
        got = {"bytes": path.stat().st_size, "sha256": sha256(path)}
        _expect(got == want, f"file pin mismatch {name}")
        files[name] = got

    names, arms = _check_axis(root, manifest)
    contexts = {}
    for ctx in manifest["contexts"]:
        span = manifest["per_context"][ctx]
        _expect(span["control_cells"] == pins["cells_per_context"], f"{ctx} cell count")
        _expect(span["n_perturbations"] == manifest["n_constructs"], f"{ctx} perturbations")
        _expect(span["n_ntc_ids"] == pins["n_ntc_ids"], f"{ctx} ntc ids")
        contexts[ctx] = _check_context(root / f"context_{ctx}.h5ad", ctx, manifest, names)

    return dict(
        protocol="cytoweave-vcc2026-controls-audit-1",
        pins_sha256=sha256(pins_path),
        manifest=manifest,
        files=files,
        gene_axis=dict(n=int(len(names)), unique=int(len(set(names))),
                       first=str(names[0]), last=str(names[-1])),
        perturbations=dict(n=int(len(arms)), unique=int(len(set(arms))),
                           all_in_gene_axis=True),
        contexts=contexts,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory holding one control bundle")
    parser.add_argument("--pins", type=Path, default=PINS)
    parser.add_argument("--out", type=Path, help="write the JSON audit record here")
    parser.add_argument("--tsv", type=Path, help="optional per-context TSV")
    args = parser.parse_args(argv)
    report = verify(args.root, args.pins)
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        args.out.write_text(text)
    else:
        print(text, end="")
    if args.tsv:
        rows = [dict(context=ctx, **values) for ctx, values in report["contexts"].items()]
        for row in rows:
            row["cells_per_ntc_id"] = "-".join(map(str, row["cells_per_ntc_id"]))
        pd.DataFrame(rows).to_csv(args.tsv, sep="\t", index=False)
    return report


if __name__ == "__main__":
    main()
