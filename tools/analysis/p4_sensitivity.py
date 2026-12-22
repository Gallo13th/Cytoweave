"""Post-protocol diagnostics only. No parameter estimation on held-out data."""

import numpy as np
import pandas as pd


def summarize():
    rows = []
    for r in pd.read_csv("arms.csv").itertuples():
        frame = pd.read_csv(r.gsm + ".csv.gz")
        for depth in (1, 5, 20, 100):
            sub = frame.loc[frame.depth >= depth]
            if len(sub) < 2:
                continue
            y = sub.y
            for name in (
                "full",
                "raw",
                "pooled",
                "last",
                "context",
                "linear",
                "pathway",
                "independent",
            ):
                pred = sub[name]
                rows.append(
                    dict(
                        arm=r.arm,
                        gsm=r.gsm,
                        depth=depth,
                        model=name,
                        n=len(y),
                        bias=(pred - y).mean(),
                        rmse=np.sqrt(((pred - y) ** 2).mean()),
                        zeros=y.eq(0).mean(),
                        wins=((pred - y).abs() < (sub["last"] - y).abs()).mean(),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv("sensitivity.csv", index=False)
    print(
        df[df.model == "full"]
        .groupby(["arm", "depth"])
        .agg(
            samples=("gsm", "size"),
            genes=("n", "median"),
            bias=("bias", "mean"),
            zeros=("zeros", "mean"),
            wins=("wins", "mean"),
        )
        .round(3)
    )


if __name__ == "__main__":
    summarize()
