"""Post-hoc checks on frozen splits. No refitting on test outcomes."""

import numpy as np
import pandas as pd
from cytoweave.transfer import fit, select_alpha, unit_rows

if __package__:
    from .run_transfer import D, PIE, GRID, atlas, partition
else:
    from run_transfer import D, PIE, GRID, atlas, partition

SISTER = dict(k562="rpe1", rpe1="k562", hepg2="jurkat", jurkat="hepg2")


def paired():
    rng = np.random.default_rng(193)
    raw = pd.read_table(D / "paper_cases.tsv")
    rows = []
    for name, g in raw.groupby("dataset"):
        for k in [
            "mean",
            "paper_transfer",
            "path",
            "source",
            "gears",
            "lpm_selftrained",
        ]:
            q = g.dropna(subset=[k]).groupby("perturbation")[["joint", k]].mean()
            obs = q.to_numpy()
            boot = obs[rng.integers(len(q), size=(10000, len(q)))].mean(1)
            lo, hi = np.quantile(1 - boot[:, 0] / boot[:, 1], [0.025, 0.975])
            rows.append(
                dict(
                    dataset=name,
                    reference=k,
                    n=len(q),
                    wins=(q.joint < q[k]).sum(),
                    gain=1 - q.joint.mean() / q[k].mean(),
                    lo=lo,
                    hi=hi,
                )
            )
    pd.DataFrame(rows).to_csv(D / "paired.tsv", sep="\t", index=False)


def stress():
    data, meta = atlas(PIE)
    tested = np.load(D / PIE / "tested.npy", mmap_mode="r").all(0)
    x = np.load(D / PIE / "delta_p.npy", mmap_mode="r")
    genes = pd.Index(np.array(meta["genes"])[tested])
    panels = {
        c: pd.DataFrame(x[g.index][:, tested], index=g.op)
        for c, g in data.groupby("context")
    }
    rows = []
    for ctx, t in panels.items():
        names = t.index.to_numpy(str)
        order = partition(names)
        tr, te = order[:512], order[len(names) * 4 // 5 :]
        y = t.values[tr].astype(float)
        idx = genes.get_indexer(names[te])
        keep = idx[:, None] != np.arange(len(genes))
        obs = t.values[te].astype(float)
        base = np.linalg.norm(obs - y.mean(0), axis=1)
        b2 = np.linalg.norm((obs - y.mean(0)) * keep, axis=1)
        for group, src in [
            ("sister", [SISTER[ctx]]),
            ("external", sorted(set(panels) - {ctx, SISTER[ctx]})),
            ("source", sorted(set(panels) - {ctx})),
            ("joint", sorted(set(panels) - {ctx})),
        ]:
            if group == "joint":
                from cytoweave.catalog import predict_catalog

                pred = predict_catalog(D / (ctx + "_model.npz"), names[te], context=ctx)
            else:
                xs = [
                    unit_rows(panels[c].reindex(names, fill_value=0).values)
                    for c in src
                ]
                train = [z[tr] for z in xs]
                a, _ = select_alpha(train, y, GRID)
                pred, _ = fit(train, y, a).predict([z[te] for z in xs])
            seen = np.any([t.index.isin(panels[c].index)[te] for c in src], axis=0)
            err = np.linalg.norm(obs - pred, axis=1)
            e2 = np.linalg.norm((obs - pred) * keep, axis=1)
            rows.append(
                dict(
                    context=ctx,
                    model=group,
                    n=len(te),
                    seen=seen.sum(),
                    target_removed=(idx >= 0).sum(),
                    l2=err.mean(),
                    gain=1 - err.mean() / base.mean(),
                    gain_without_target=1 - e2.mean() / b2.mean(),
                    wins=(err < base).sum(),
                )
            )
    pd.DataFrame(rows).to_csv(D / "stress.tsv", sep="\t", index=False)


if __name__ == "__main__":
    paired()
    stress()
