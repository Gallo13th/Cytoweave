"""Full H1 pseudobulk predictions under the project observation model."""

from pathlib import Path

import numpy as np
import pandas as pd
from cytoweave.response_audit import metrics

OUT = Path(__file__).resolve().parents[2] / "local-data/phase2"
CONTROL = "non-targeting"


def panel_response(counts, groups, genes, requested):
    c = np.asarray(counts)
    if any(isinstance(x, str) for x in (groups, genes, requested)):
        raise ValueError("string axis")
    g, gn, req = map(list, (groups, genes, requested))
    if not req or not gn or c.shape != (len(g), len(gn)):
        raise ValueError("shape")
    if not all(isinstance(x, str) and x for x in g + gn + req):
        raise ValueError("expected labels")
    if any(len(set(axis)) != len(axis) for axis in (g, gn, req)):
        raise ValueError("duplicate")
    if CONTROL not in g or CONTROL in req or not set(req) <= set(g):
        raise ValueError("control or group missing")
    if (
        c.dtype.kind not in "iuf"
        or (c < 0).any()
        or not np.isfinite(c).all()
        or (c.dtype.kind == "f" and not np.equal(c, np.floor(c)).all())
    ):
        raise ValueError("invalid counts")
    x = c.astype(float)
    d = x.sum(axis=1)
    if not np.isfinite(d).all() or (d <= 0).any():
        raise ValueError("invalid depth")
    z = np.log2(1 + x / d[:, None] * 1e6)
    return z[[g.index(r) for r in req]] - z[g.index(CONTROL)]


def run():
    a = OUT / "arc"
    tr, va = [np.load(a / (s + "_full.npz")) for s in ("Training", "Validation")]
    w = np.load(a / "annotation_weights.npz")
    source, target, weight = w["source"], w["target"], w["weights"]
    genes = tr["genes"]
    if (
        not np.array_equal(genes, va["genes"])
        or not set(target) <= set(genes)
        or set(source) & set(target)
        or weight.shape != (50, 150)
        or (weight < 0).any()
        or not np.allclose(weight.sum(1), 1)
        or not np.array_equal(
            tr["counts"][tr["groups"] == CONTROL], va["counts"][va["groups"] == CONTROL]
        )
    ):
        raise ValueError("inconsistent H1 panel")
    train = panel_response(tr["counts"], tr["groups"], genes, source)
    pred = {
        "zero": np.zeros((len(target), len(genes))),
        "pooled": np.broadcast_to(train.mean(0), (len(target), len(genes))),
        "annotation": weight @ train,
    }
    y = panel_response(va["counts"], va["groups"], genes, target)
    np.savez_compressed(a / "panel.npz", targets=target, genes=genes, actual=y, **pred)
    rows = []
    for i, label in enumerate(target):
        for panel, mask in [("all", genes != ""), ("indirect", genes != label)]:
            for name, p in pred.items():
                rows.append(
                    dict(
                        perturbation=label,
                        panel=panel,
                        model=name,
                        n=int(mask.sum()),
                        **metrics(y[i, mask], p[i, mask]),
                    )
                )
    scores = pd.DataFrame(rows)
    scores.to_csv(OUT / "arc_panel.tsv", sep="\t", index=False)
    print(scores.groupby(["panel", "model"]).mean(numeric_only=True).to_string())


if __name__ == "__main__":
    run()
