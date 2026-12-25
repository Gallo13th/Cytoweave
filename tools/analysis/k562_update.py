"""Retrospective transfer across studies. No shared operation or platform across fit and test."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cosine

from . import transfer_data as td
from .paired_k562 import checked_pools, TARGETS


def leave_context_out(folder, contexts, meta):
    """Estimate shared amplitude on three contexts, hold the fourth out completely."""
    table = contexts.assign(row=np.arange(len(contexts))).pivot(
        index="op", columns="context", values="row").dropna().astype(int)
    if len(table) < 2 or len(table.columns) != 4:
        raise ValueError("common perturbation panel")
    # Freeze the published common gene axis, excluding every shared target.
    mask = ~np.isin(meta["genes"], table.index)
    if not np.load(folder / "tested.npy", mmap_mode="r")[table.values][:, :, mask].all():
        raise ValueError("incomplete axis")
    data = np.load(folder / "delta_p.npy", mmap_mode="r")
    rows = []
    for held in table:
        train = data[table.drop(columns=held).values][:, :, mask].astype(float)
        x = (train.sum(axis=1, keepdims=True) - train) / 2
        if not np.isfinite(train).all() or np.sum(x*x) <= 0:
            raise ValueError("training data")
        beta = float(np.clip(np.sum(train*x) / np.sum(x*x), 0, 1))
        pred = train.mean(axis=1)
        target = data[table[held].values][:, mask].astype(float)
        if not np.isfinite(target).all():
            raise ValueError("held out data")
        rows.append(dict(context=held, ops=len(target), genes=int(mask.sum()), beta=beta,
                         pooled=np.mean((target-pred.mean(axis=0))**2),
                         zero=np.mean(target**2), direct=np.mean((target-pred)**2),
                         calibrated=np.mean((target-beta*pred)**2)))
    return pd.DataFrame(rows)


def main():
    root = Path(os.environ["D"])
    td.D = root / "transfer"
    folder = td.D / td.PIE
    pins = pd.read_table(td.ROOT / "docs/math/transfer-sources.tsv")
    for name in ["delta_p.npy", "tested.npy", "meta.json", "ctx_ids.npy", "pert_ids.npy"]:
        pin, = pins.loc[pins.file == td.PIE + "/" + name, "sha256"]
        if td.digest(folder / name) != pin:
            raise ValueError(name)
    contexts, meta = td.atlas(td.PIE)
    leave_context_out(folder, contexts, meta).to_csv("contexts.tsv", sep="\t", index=False)
    sub = contexts[contexts.context.eq("k562") & contexts.op.isin(TARGETS)]
    ops = ["DDX6", "GEMIN5"]
    if set(sub.op) != set(ops):
        raise ValueError("unexpected overlap")
    pos = [sub.index[sub.op == t].item() for t in ops]
    keep = np.load(folder / "tested.npy", mmap_mode="r")[pos].all(axis=0)
    src = pd.DataFrame(np.load(folder / "delta_p.npy", mmap_mode="r")[pos],
                       index=ops, columns=meta["genes"]).T.loc[keep]
    h = pd.read_table(root / "replicate-study/hgnc.tsv",
                      usecols=["status", "symbol", "ensembl_gene_id"])
    h = h[h.status == "Approved"].dropna()
    h = h[~h.symbol.duplicated(False) & ~h.ensembl_gene_id.duplicated(False)]
    mapping = h.set_index("ensembl_gene_id").symbol

    def effect(frame):
        b = np.log1p(10000 * frame / frame.sum())
        z = b[ops].sub(b.NTC, axis=0)
        return z.loc[z.index.intersection(mapping.index)].rename(index=mapping)

    a, b = map(effect, checked_pools())
    shared = src.index.intersection(a.index).intersection(b.index).difference(TARGETS)
    if len(shared) < 1000 or not shared.is_unique:
        raise ValueError("alignment")
    src, a, b = [z.loc[shared] for z in (src, a, b)]
    rows = []
    for train, test in [(a, b), (b, a)]:
        for i, op in enumerate(ops):
            other = ops[1-i]
            x, y = src[other].values, train[other].values
            if x @ x <= 0:
                raise ValueError("unidentified coefficient")
            beta = float(np.clip(x @ y / (x @ x), 0, 1))
            u, v = src[op].values, test[op].values
            rows.append(dict(test="Parse" if test is b else "10x", op=op, train_op=other,
                             genes=len(shared), beta=beta, cosine=1-cosine(u, v),
                             mse_zero=np.mean(v**2), mse_direct=np.mean((u-v)**2),
                             mse_updated=np.mean((beta*u-v)**2)))
    out = pd.DataFrame(rows)
    if out.isna().any().any():
        raise ValueError("invalid estimates")
    out.to_csv("cross-update.tsv", sep="\t", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
