"""Fit one GO/KEGG mixture coefficient on H1 train only, evaluate held-out panels."""
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from . import phase2_arc as arc


def read(split):
    with np.load(arc.OUT / f"{split}_full.npz") as a:
        names = a["groups"]
        genes = a["genes"]
        counts = a["counts"].astype(float)
    if len(set(names)) != len(names) or len(set(genes)) != len(genes):
        raise ValueError("duplicate axes")
    if np.any(counts < 0) or not np.all(counts.sum(1) > 0):
        raise ValueError("invalid counts")
    profile = np.log1p(50000 * counts / counts.sum(1, keepdims=True))
    effect = profile - profile[names.tolist().index(arc.CONTROL)]
    return genes, dict(zip(names[names != arc.CONTROL], effect[names != arc.CONTROL]))


def components(targets, src, terms):
    y = np.stack(list(src.values()))
    w = []
    for t in targets:
        pool = [s for s in src if s != t]
        keep = [s != t for s in src]
        weights = np.zeros((2, len(src)))
        weights[0, keep] = 1 / len(pool)
        weights[1, keep] = 2 * (arc.neighbors(t, pool, terms) - weights[0, keep])
        w.append(weights)
    return np.stack(w).transpose(1, 0, 2) @ y


def fit(base, direction, truth):
    denom = np.sum(direction**2)
    if not np.isfinite(denom) or denom <= 0:
        raise ValueError("unidentified weight")
    return float(np.clip(np.sum(direction * (truth - base)) / denom, 0, 1))


def main():
    arc.OUT = Path(os.environ["D"]) / "phase2/arc"
    genes, src = read("Training")
    terms = arc.memberships()
    if len(src) != 150 or len(genes) != 18080:
        raise ValueError("training axes")
    base, direction = components(src, src, terms)
    alpha = fit(base, direction, np.stack(list(src.values())))
    record = dict(weight=alpha, training=len(src), prior=0.5)
    Path("h1-weight.json").write_text(json.dumps(record, allow_nan=False))
    seen = set(src)
    for split, size in [("Validation", 50), ("Test", 100)]:
        axis, target = read(split)
        np.testing.assert_array_equal(axis, genes)
        if len(target) != size or seen.intersection(target):
            raise ValueError("overlap")
        seen.update(target)
        actual = np.stack(list(target.values()))
        base, direction = components(target, src, terms)
        mask = ~np.isin(genes, list(target))
        if mask.sum() != len(genes) - size:
            raise ValueError("target mask")
        out = {}
        for label, a in [("mean", 0), ("fixed", 0.5), ("updated", alpha)]:
            pred = base + a * direction
            err = pred - actual
            d = cdist(pred[:, mask], actual[:, mask], "cosine")
            if not np.isfinite(d).all():
                raise ValueError("zero effect")
            diag = d.diagonal()[:, None]
            rank = (d < diag).sum(1) + ((d == diag).sum(1) - 1) / 2
            out[label] = dict(mse=np.mean(err**2), mae=np.abs(err).mean(),
                              retrieval=1-rank.mean()/(size-1))
        record[split] = out
    print(json.dumps(record, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
