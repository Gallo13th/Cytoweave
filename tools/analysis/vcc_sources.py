"""H1 train-only cross-fitted transfer of external perturbation summaries."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from . import phase2_arc as arc, transfer_data as td
from .h1_update import components

SOURCES = [td.PIE, "x_atlas_orion"]
MODELS = {"path": [], "pie": [0], "orion": [1], "both": [0, 1]}


def extract(name, ops, genes, mapping):
    pins = pd.read_table(td.ROOT / "docs/math/transfer-sources.tsv")
    root = td.D / name
    for key in ("meta.json", "tested.npy", "delta_p.npy", "ctx_ids.npy", "pert_ids.npy"):
        h, = pins.loc[pins.file == name + "/" + key, "sha256"]
        if td.digest(root / key) != h:
            raise ValueError(key)
    atlas, meta = td.atlas(name)
    names = pd.Index(meta["genes"])
    if name == "x_atlas_orion":
        names = pd.Index([mapping.get(g) if g.startswith("ENSG") else g for g in names])
    keep = names.notna() & ~names.duplicated(False) & names.isin(genes)
    cols = pd.Index(genes).get_indexer(names[keep])
    x = np.load(root / "delta_p.npy", mmap_mode="r")
    ok = np.load(root / "tested.npy", mmap_mode="r")
    out = np.zeros((len(ops), len(genes)))
    measured = np.zeros_like(out, dtype=bool)
    for i, op in enumerate(ops):
        idx = atlas.index[atlas.op == op].to_numpy()
        if not len(idx):
            continue
        mask = ok[idx][:, keep]
        z = np.where(mask, x[idx][:, keep], 0.)
        count = mask.sum(axis=0)
        measured[i, cols] = count > 0
        out[i, cols] = z.sum(axis=0, dtype=float) / np.maximum(1, count)
    if not np.isfinite(out).all() or not measured.any():
        raise ValueError(name)
    return out, measured


def train(y, path, sources, direct, active):
    """Fit residuals with nonnegative external coefficients. Target gene is separate."""
    ctrl = ~direct
    b = y[ctrl] - path[ctrl]
    pred = path.copy()
    coef = []
    if active:
        x = np.column_stack([sources[j][ctrl] for j in active])
        coef = nnls(x, b)[0].tolist()
        for j, v in zip(active, coef):
            pred += sources[j] * v
    pred[direct] = np.median(y[direct])
    return pred, coef


def main():
    root = Path(os.environ["D"])
    arc.OUT = root / "phase2/arc"
    td.D = root / "transfer"
    a = np.load(arc.OUT / "Training_full.npz")
    genes = a["genes"]
    names = a["groups"].tolist()
    counts = a["counts"].astype(float)
    z = np.log1p(1e6 * counts / counts.sum(axis=1, keepdims=True))
    z -= z[names.index(arc.CONTROL)].copy()
    src = {k: v for k, v in zip(names, z) if k != arc.CONTROL}
    test = sorted(pd.read_csv(root / "phase2/raw/pert_counts_Test.csv").target_gene)
    ops = list(src) + test
    n = len(src)
    if (n, len(set(ops)), len(genes)) != (150, 250, 18080):
        raise ValueError("split")
    h = pd.read_table(root / "replicate-study/hgnc.tsv",
                      usecols=["status", "symbol", "ensembl_gene_id"])
    h = h[h.status == "Approved"].dropna()
    h = h[~h.symbol.duplicated(False) & ~h.ensembl_gene_id.duplicated(False)]
    mapping = h.set_index("ensembl_gene_id").symbol
    direct = np.equal.outer(ops, genes)
    if not np.all(direct.sum(1) == 1):
        raise ValueError("target mapping")
    terms = arc.memberships()
    base, direction = components(ops, src, terms)
    path = base + direction
    external = [extract(name, ops, genes, mapping) for name in SOURCES]
    y = np.stack(list(src.values()))
    record = {"target_log_weight": float(np.median(y[direct[:n]]))}
    coverage = pd.DataFrame({"target": ops, "split": ["train"]*n + ["test"]*len(test)})
    for j, name in enumerate(SOURCES):
        coverage[name] = (external[j][1] & ~direct).sum(axis=1)
    coverage.to_csv("coverage.tsv", sep="\t", index=False)
    for name, active in MODELS.items():
        train_pred, coef = train(y, path[:n], [x[:n] for x, _ in external], direct[:n], active)
        pred = path[n:].copy()
        for j, v in zip(active, coef):
            pred += v * external[j][0][n:]
        pred[direct[n:]] = record["target_log_weight"]
        record[name] = dict(weights={SOURCES[j]: v for j, v in zip(active, coef)},
                            fit_mse=float(np.mean((y - train_pred)**2)))
        np.savez(name+".npz", log_weight=pred, targets=test, genes=genes)
    Path("weights.json").write_text(json.dumps(record, indent=2, allow_nan=False))
    print(record)


if __name__ == "__main__":
    main()
