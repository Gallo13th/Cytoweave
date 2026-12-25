"""Analyze fixed-index predictions after scoring. Never use test labels to fit."""

from pathlib import Path
import numpy as np
import pandas as pd
from cytoweave.challenge_bounds import recall_ceiling
from cytoweave.score_guard import audit


def sets(x):
    if x.duplicated(["target", "feature"]).any():
        raise ValueError("duplicate")
    z = x[x.fdr.astype("float32") < 0.05].copy()
    z["mag"] = z.log2_fold_change.abs().astype("float32")
    return {
        g: list(v.sort_values("mag", ascending=False, kind="stable").feature)
        for g, v in z.groupby("target")
    }


def main(root, updated=False):
    real = pd.read_parquet(root / "test.parquet")
    truth = sets(real)
    genes = sorted(real.feature.unique())
    targets = sorted(real.target.unique())
    if (len(genes), len(targets)) != (18080, 100):
        raise ValueError("panel")
    matrix = np.array([pd.Index(genes).isin(truth.get(t, [])) for t in targets])
    for k in (1, 5, 10, 25, 50, 100):
        print(k, recall_ceiling(matrix, np.full(100, 0.01), k)[0])
    sizes = matrix.sum(axis=1)
    for threshold in (0.08891529938754365, 0.121, 0.228, 0.349):
        cap = next(k for k in range(len(genes) + 1)
                   if (np.minimum(k, sizes) / np.maximum(sizes, 1)).mean() >= threshold)
        print("oracle cap", threshold, cap)
    rows = []
    for model in (("updated",) if updated else ("annotation", "mixture", "control")):
        pred = sets(pd.read_csv(root / model / "pred_de.csv"))
        scores = pd.read_table(root / model / "detail.tsv").set_index("perturbation")
        for t in targets:
            a = set(truth.get(t, []))
            n = len(a)
            b = pred.get(t, [])
            m = len(b)
            hit = len(a.intersection(b[:n]))
            actual = hit / max(1, n)
            np.testing.assert_allclose(actual, scores.loc[t, "overlap_at_N"], atol=1e-8)
            rows.append(
                dict(
                    model=model,
                    target=t,
                    n=n,
                    m=m,
                    hits=hit,
                    actual=actual,
                    ceiling=min(m, n) / max(1, n),
                    random=min(m, n) / len(genes) if n else 0,
                    direct=int(t in a.intersection(b[:n])),
                )
            )
    df = pd.DataFrame(rows)
    if updated:
        df["status"] = [
            audit(v, 0, u, None, None, 2e-12)["status"]
            for v, u in zip(df.actual, df.ceiling)
        ]
    df.to_csv("h1-updated-budget.tsv" if updated else "h1-budget.tsv", sep="\t", index=False)
    print(df.groupby("model").mean(numeric_only=True).to_string())
    print(df.groupby("model")[["n", "m", "hits", "direct"]].sum())
    print(df.groupby("model")[["n", "m", "hits"]].median())
    print(df[df.m == 0].groupby("model").size())


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]), "--updated" in sys.argv[2:])
