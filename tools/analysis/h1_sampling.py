"""Retrospective H1 power check. Two disjoint observed arms, never sent to training."""
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from .h1_test import KEY, C, D
from .h1_bounds import sets
from .h1_ranks import cached_de


def main(fast):
    y = np.load(fast / "labels.npy")
    x = np.load(fast / "norm.npy", mmap_mode="r")
    genes = np.load(D / "comparators/official_observed.npz")["genes"]
    truth = sets(pd.read_parquet(fast / "test.parquet"))
    rng = np.random.default_rng(42)
    idx = {t: rng.permutation(np.flatnonzero(y == t)) for t in sorted(set(y))}
    targets = [t for t, v in idx.items() if t != C and len(v) >= 800]
    arms = []
    for start in (0, 400):
        sel = np.concatenate([idx[t][start:start+400] for t in targets + [C]])
        if len(np.unique(sel)) != 400 * (1+len(targets)):
            raise ValueError("sampling")
        a = ad.AnnData(x[sel], obs=pd.DataFrame({KEY:y[sel]}, index=sel.astype(str)),
                       var=pd.DataFrame(index=genes))
        de = cached_de(a, groupby=KEY, reference=C, threads=6, is_log1p=True, epsilon=0.)
        arms.append(sets(de.to_pandas()))
    rows = []
    for t in targets:
        a, b = [s.get(t, []) for s in arms]
        full = set(truth[t])
        rows.append(dict(target=t, n=len(full), arm_a=len(a), arm_b=len(b),
                         common=len(set(a)&set(b)), a_vs_full=len(full.intersection(a[:len(full)]))/len(full),
                         b_vs_full=len(full.intersection(b[:len(full)]))/len(full),
                         a_vs_b=len(set(b).intersection(a[:len(b)]))/max(1,len(b)),
                         b_vs_a=len(set(a).intersection(b[:len(a)]))/max(1,len(a))))
    df = pd.DataFrame(rows)
    print(len(df), df.mean(numeric_only=True))
    df.to_csv("sampling.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
