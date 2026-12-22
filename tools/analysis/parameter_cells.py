"""Check scalar calibration sharing in the existing two-study response panel."""

import numpy as np
import pandas as pd

if __package__:
    from .parameter_examples import OUT
    from .run_transfer import D, PIE, atlas, partition
    from .transfer_data import digest, ROOT
else:
    from parameter_examples import OUT
    from run_transfer import D, PIE, atlas, partition
    from transfer_data import digest, ROOT
from cytoweave.parameter_transfer import SharedGaussian


def run():
    pins = pd.read_table(ROOT / "docs/math/transfer-sources.tsv")
    for item in pins.itertuples():
        if item.file.startswith(PIE + "/") and digest(D / item.file) != item.sha256:
            raise ValueError(item.file)
    data, _ = atlas(PIE)
    keep = np.load(D / PIE / "tested.npy", mmap_mode="r").all(0)
    y = np.load(D / PIE / "delta_p.npy", mmap_mode="r")
    panels = {
        c: pd.DataFrame(y[g.index][:, keep], index=g.op)
        for c, g in data.groupby("context")
    }
    result = []
    for targets in [("hepg2", "jurkat"), ("k562", "rpe1")]:
        # Never let either target study's responses enter the source features.
        source = (
            pd.concat([panels[c] for c in sorted(set(panels) - set(targets))])
            .groupby(level=0)
            .mean()
        )
        for size in (32, 128, 512):
            model = SharedGaussian([0], [[1e6]])
            folds = []
            train_ids = set()
            test_ids = set()
            for c in targets:
                target = panels[c]
                names = target.index.to_numpy(str)
                order = partition(names)
                tr = names[order[:size]]
                te = names[order[len(names) * 4 // 5 :]]
                train_ids.update(tr)
                test_ids.update(te)
                u = source.reindex(tr, fill_value=0).to_numpy(float)
                v = target.loc[tr].to_numpy(float)
                x = u - u.mean(0)
                z = v - v.mean(0)
                # Weighted least squares objective only. No iid gene inference.
                xx = float((x * x).sum())
                xy = float((x * z).sum())
                if xx <= 0:
                    raise ValueError("no training variation")
                model.put(c, [[np.sqrt(xx)]], [xy / np.sqrt(xx)])
                folds.append((c, te, u.mean(0), v.mean(0), xy / xx))
            if train_ids & test_ids:
                raise ValueError("shared calibration leaks held-out targets")
            shared = model.mean.item()
            for c, te, u0, v0, local in folds:
                delta = source.reindex(te, fill_value=0).to_numpy(float) - u0
                obs = panels[c].loc[te].to_numpy(float)
                for label, slope in [
                    ("mean", 0.0),
                    ("shared", shared),
                    ("local", local),
                    ("half", (shared + local) / 2),
                ]:
                    r = obs - (v0 + slope * delta)
                    result.append(
                        pd.DataFrame(
                            dict(
                                context=c,
                                train=size,
                                op=te,
                                covered=np.isin(te, source.index),
                                model=label,
                                slope=slope,
                                l2=np.linalg.norm(r, axis=1),
                                mse=np.mean(r * r, axis=1),
                            )
                        )
                    )
    OUT.mkdir(parents=True, exist_ok=True)
    a = pd.concat(result)
    a.to_csv(OUT / "cell_cases.tsv", sep="\t", index=False)
    summary = a.groupby(["context", "train", "model"]).l2.mean().unstack()
    summary["gain_vs_local"] = 1 - summary.shared / summary.local
    summary.to_csv(OUT / "cell_summary.tsv", sep="\t")
    print(summary.round(5))


if __name__ == "__main__":
    run()
