"""Compare the fitted mixture with archived H1 cell predictions, paired by target."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd


def main(old, new, archive):
    def read(path):
        d = pd.read_table(path, index_col="perturbation").sort_index()
        if not d.index.is_unique or len(d) != 100 or not np.isfinite(d.values).all():
            raise ValueError("incomplete scoring")
        return d

    fitted = read(new / "updated/detail.tsv")
    public = pd.read_table(archive)
    idx = np.random.default_rng(42).integers(0, 100, (5000, 100))
    rows = []
    for model in ["annotation", "mixture", "control"]:
        reference = read(old / model / "detail.tsv")
        pd.testing.assert_index_equal(fitted.index, reference.index)
        for field, key, sign in [("overlap_at_N", "des", 1), ("mae", "mae", -1),
                                 ("discrimination_score_l1", "pds", 1)]:
            val = fitted[field].mean()
            d = sign * (fitted[field] - reference[field]).values
            lo, hi = np.quantile(d[idx].mean(axis=1), [.025, .975])
            rows.append(dict(model=model, metric=key, prior=reference[field].mean(),
                             updated=val, gain=d.mean(), lo=lo, hi=hi,
                             wins=sum(d > 0), ties=sum(d == 0),
                             better_public=int((sign*(public[key]-val) > 0).sum())))
    pd.DataFrame(rows).to_csv("h1-paired.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
