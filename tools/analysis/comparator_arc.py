"""Lock H1 predictions without opening the new test expression file."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cytoweave.response_baselines import global_scale, loo_ridge, ridge_predict
from cytoweave.response_audit import metrics

if __package__:
    from .phase2_arc import CONTROL, RAW, OUT as ARC, memberships, neighbors
    from .phase2_panel import panel_response
else:
    from phase2_arc import CONTROL, RAW, OUT as ARC, memberships, neighbors
    from phase2_panel import panel_response

OUT = ARC.parents[1] / "comparators"
GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
TEST_SHA = "c4f0ba439d7c3121562ca1f79fa3854d8f96fc7c3de24dca23eb9e7c41c8923a"


def fingerprint(data):
    h = hashlib.sha256()
    for name in sorted(data):
        a = data[name]
        h.update(repr((name, a.dtype.str, a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def kernel(names, source, sets):
    def jac(a, b):
        return len(a & b) / max(1, len(a | b))

    return np.array(
        [[jac(sets.get(x, set()), sets.get(s, set())) for s in source] for x in names]
    )


def coefficients(train, source, annotations):
    n = len(source)
    if n < 2 or train.shape[0] != n or len(set(source)) != n:
        raise ValueError("source axis")
    # Each row omits the entire perturbation being predicted.
    w = np.zeros((n, n))
    for i, q in enumerate(source):
        remaining = np.arange(n) != i
        w[i, remaining] = neighbors(q, np.asarray(source)[remaining], annotations)
    pooled = (train.sum(axis=0) - train) / (n - 1)
    return global_scale(pooled, train), global_scale(w @ train, train)


def predict(train, source, targets, annotations):
    if set(source) & set(targets) or len(set(targets)) != len(targets):
        raise ValueError("overlapping or duplicate target")
    k = kernel(source, source, annotations)
    c = kernel(targets, source, annotations)
    cv = loo_ridge(k, train, GRID)
    alpha = GRID[np.argmin(cv)]
    coeff_mean, coeff_ann = coefficients(train, source, annotations)
    pooled = np.tile(train.mean(0), (len(targets), 1))
    ann = np.stack([neighbors(t, source, annotations) for t in targets]) @ train
    nearest = (c == c.max(1, keepdims=True)).astype(float)
    nearest /= nearest.sum(1, keepdims=True)
    pred = dict(
        zero=np.zeros_like(pooled),
        pooled=pooled,
        median=np.tile(np.median(train, axis=0), (len(targets), 1)),
        nearest=nearest @ train,
        annotation=ann,
        ridge=ridge_predict(k, c, train, alpha),
        scaled_mean=coeff_mean * pooled,
        scaled_annotation=coeff_ann * ann,
    )
    meta = dict(
        alpha=alpha,
        grid=GRID,
        loo_mse=cv.tolist(),
        mean_scale=coeff_mean,
        annotation_scale=coeff_ann,
        no_overlap=targets[c.max(1) == 0].tolist(),
    )
    return pred, meta


def freeze():
    OUT.mkdir(exist_ok=True, parents=True)
    p = RAW / "pert_counts_Test.csv"
    if hashlib.sha256(p.read_bytes()).hexdigest() != TEST_SHA:
        raise ValueError("test list changed")
    targets = np.sort(
        pd.read_csv(p, usecols=["target_gene"]).target_gene.to_numpy(dtype=str)
    )
    tr = np.load(ARC / "Training_full.npz", allow_pickle=False)
    source = tr["groups"][tr["groups"] != CONTROL]
    if (
        len(targets) != 100
        or len(source) != 150
        or not set(targets) <= set(tr["genes"])
    ):
        raise ValueError("unexpected split")
    train = panel_response(tr["counts"], tr["groups"], tr["genes"], source)
    pred, meta = predict(train, source, targets, memberships())
    data = dict(targets=targets, genes=tr["genes"], **pred)
    meta.update(digest=fingerprint(data))
    path = OUT / "arc_frozen.json"
    dest = OUT / "arc_frozen.npz"
    if path.exists() or dest.exists():
        old = json.loads(path.read_text())
        if fingerprint(np.load(dest)) != old["digest"]:
            raise ValueError("prediction lock changed")
        with np.load(dest) as previous:
            if set(previous.files) != set(data):
                raise ValueError("model set changed")
            for key, a in data.items():
                if a.dtype.kind == "U":
                    np.testing.assert_array_equal(a, previous[key])
                else:
                    np.testing.assert_allclose(a, previous[key], atol=1e-11, rtol=0)
        print("Confirmed", old)
        return
    np.savez_compressed(dest, **data)
    path.write_text(json.dumps(meta, indent=2))
    print(meta)


def score():
    with np.load(OUT / "arc_frozen.npz") as f:
        d = dict(f)
    if fingerprint(d) != json.loads((OUT / "arc_frozen.json").read_text())["digest"]:
        raise ValueError("prediction lock changed")
    genes, targets = d.pop("genes"), d.pop("targets")
    test = np.load(ARC / "Test_full.npz")
    tr = np.load(ARC / "Training_full.npz")
    if set(test["groups"]) != set(targets) | {CONTROL} or not np.array_equal(
        genes, test["genes"]
    ):
        raise ValueError("test panel")
    np.testing.assert_array_equal(
        tr["counts"][tr["groups"] == CONTROL], test["counts"][test["groups"] == CONTROL]
    )
    cells = [
        pd.read_table(ARC / (s + "_cells.tsv.gz"), index_col=0, usecols=[0, 1])
        for s in ("Training", "Validation", "Test")
    ]
    for obs in cells:
        if not obs.index.is_unique or obs.columns[0] != "target_gene":
            raise ValueError("invalid cell identifiers")
    shared = set(cells[0].index[cells[0].target_gene == CONTROL])
    for obs in cells[1:]:
        if set(obs.index[obs.target_gene == CONTROL]) != shared:
            raise ValueError("inconsistent control set")
    for a, b in [(0, 2), (1, 2)]:
        if set(cells[a].index) & set(cells[b].index) != shared:
            raise ValueError("unexpected shared cells")
    y = panel_response(test["counts"], test["groups"], genes, targets)
    rows = []
    for i, t in enumerate(targets):
        for panel, mask in (("all", genes != ""), ("indirect", genes != t)):
            for m, p in d.items():
                rows.append(
                    dict(
                        perturbation=t,
                        panel=panel,
                        model=m,
                        **metrics(y[i, mask], p[i, mask]),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "arc_scores.tsv", sep="\t", index=False)
    np.save(OUT / "arc_observed.npy", y)
    print(len(cells[-1]), len(shared), len(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["freeze", "score"])
    (freeze if ap.parse_args().mode == "freeze" else score)()
