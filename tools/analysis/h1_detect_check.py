"""Check conditional detection calibration separately from blind response forecasts."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from cytoweave.detection import detection
from .h1_detect_fit import observed, EDGES
from .h1_update import components
from .vcc_sources import extract, SOURCES, arc, td


def validation_weights(genes, targets):
    root = Path(os.environ["D"])
    td.D = root / "transfer"
    _, _, values, axis, source = observed("Training")
    np.testing.assert_array_equal(axis, genes)
    if set(targets) & set(source):
        raise ValueError("shared target")
    base, delta = components(targets, dict(zip(source, values)), arc.memberships())
    h = base + delta
    params = json.loads(Path("weights.json").read_text())
    hgnc = pd.read_table(root / "replicate-study/hgnc.tsv",
                         usecols=["status", "symbol", "ensembl_gene_id"])
    z = hgnc[hgnc.status == "Approved"].dropna()
    z = z[~z.symbol.duplicated(False) & ~z.ensembl_gene_id.duplicated(False)]
    mapping = z.set_index("ensembl_gene_id").symbol
    for name in SOURCES:
        x, _ = extract(name, targets, genes, mapping)
        h += x * params["both"]["weights"][name]
    h[np.equal.outer(targets, genes)] = params["target_log_weight"]
    return h


def main():
    params = np.load("elasticity.npz")
    p0, beta = params["p0"], params["beta"]
    rows = []
    for split in ["Validation", "Test"]:
        control, truth, measured, genes, targets = observed(split)
        np.testing.assert_array_equal(params["genes"], genes)
        np.testing.assert_allclose(control, p0)
        if split == "Test":
            a = np.load("both.npz")
            np.testing.assert_array_equal(a["genes"], genes)
            np.testing.assert_array_equal(targets, a["targets"])
            h = a["log_weight"]
        else:
            h = validation_weights(genes, targets)
        bins = np.searchsorted(EDGES, p0)
        for name, forecast in [("no_change", np.broadcast_to(p0, h.shape)),
                               ("unit", detection(p0, h, 1)),
                               ("elastic", detection(p0, h, beta)),
                               ("conditional_unit", detection(p0, measured, 1)),
                               ("conditional_elastic", detection(p0, measured, beta))]:
            for j in [-1, *range(len(EDGES)+1)]:
                mask = (targets[:, None] != genes) & ((j == -1) | (bins == j))
                err = np.where(mask, forecast - truth, 0)
                rows.append(dict(split=split, model=name, bin=j, n=int(mask.sum()),
                                 mae=np.abs(err).sum()/mask.sum(),
                                 rmse=np.sqrt((err**2).sum()/mask.sum()),
                                 bias=err.sum()/mask.sum()))
    out = pd.DataFrame(rows)
    print(out[out.bin == -1].to_string(index=False))
    out.to_csv("detection-check.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
