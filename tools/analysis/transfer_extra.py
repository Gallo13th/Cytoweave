"""Incremental value of two new source contexts on the locked target tests."""

import numpy as np
import pandas as pd
from cytoweave.transfer import fit, select_alpha, unit_rows

if __package__:
    from .run_transfer import D, PIE, GRID, atlas, partition, functions, memberships
else:
    from run_transfer import D, PIE, GRID, atlas, partition, functions, memberships

EXTRA = "x_atlas_orion"


def extra_sources(ops):
    a, m = atlas(EXTRA)
    test = np.load(D / EXTRA / "tested.npy", mmap_mode="r")
    delta = np.load(D / EXTRA / "delta_p.npy", mmap_mode="r")
    if test.shape != delta.shape or test.shape != (len(a), len(m["genes"])):
        raise ValueError("source shape")
    for ctx, g in a.groupby("context"):
        keep = test[g.index].all(0)
        q = g[g.op.isin(ops)]
        print(ctx, len(q), keep.sum(), flush=True)
        yield pd.DataFrame(delta[q.index][:, keep], index=q.op)


def main():
    ann = memberships()
    data, _ = atlas(PIE)
    tested = np.load(D / PIE / "tested.npy", mmap_mode="r").all(0)
    x = np.load(D / PIE / "delta_p.npy", mmap_mode="r")
    panels = {
        c: pd.DataFrame(x[g.index][:, tested], index=g.op)
        for c, g in data.groupby("context")
    }
    new = list(extra_sources(set(data.op)))
    ref = (
        pd.read_table(D / "atlas_cases.tsv")
        .query("n==512")
        .pivot(index=["context", "op"], columns="method", values="l2")
    )
    rows = []
    for ctx, target in panels.items():
        names = target.index.to_numpy(str)
        order = partition(names)
        tr, te = order[:512], order[len(names) * 4 // 5 :]
        old = [p for c, p in panels.items() if c != ctx]
        parts = [functions(names, ann)] + [
            unit_rows(p.reindex(names, fill_value=0).values) for p in old + new
        ]
        coverage = np.any([target.index.isin(p.index) for p in new], axis=0)
        for model, blocks in [("source", parts[1:]), ("joint", parts)]:
            train = [z[tr] for z in blocks]
            y = target.values[tr].astype(float)
            a, _ = select_alpha(train, y, GRID)
            pred, _ = fit(train, y, a).predict([z[te] for z in blocks])
            score = (
                ref.loc[ctx]
                .loc[names[te], ["pooled", model]]
                .rename(columns={model: "original"})
                .copy()
            )
            score["extended"] = np.linalg.norm(target.values[te] - pred, axis=1)
            rows.append(
                score.reset_index().assign(
                    context=ctx,
                    model=model,
                    alpha=a,
                    covered=coverage[te],
                    train_covered=int(coverage[tr].sum()),
                )
            )
    cases = pd.concat(rows)
    cases.to_csv(D / "extra_cases.tsv", sep="\t", index=False)
    out = []
    for (ctx, model), g in cases.groupby(["context", "model"]):
        for label, t in [
            ("all", g),
            ("covered", g[g.covered]),
            ("absent", g[~g.covered]),
        ]:
            out.append(
                dict(
                    context=ctx,
                    model=model,
                    panel=label,
                    n=len(t),
                    gain=1 - t.extended.mean() / t.original.mean(),
                    wins=(t.extended < t.original).sum(),
                    original=t.original.mean(),
                    extended=t.extended.mean(),
                )
            )
    pd.DataFrame(out).to_csv(D / "extra_summary.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
