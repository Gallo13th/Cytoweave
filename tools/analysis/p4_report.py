"""Predeclared aggregation plus explicitly retrospective study diagnostics."""

from pathlib import Path
import json, os
import numpy as np
import pandas as pd
from .p4 import check, models, metrics, wilson, audit, sha


def direction(ranks, n):
    if (
        n < 100
        or len(ranks) != 2
        or ranks[0][0][1] != ranks[1][0][1]
        or any(r[1][0] - r[0][0] < 0.01 for r in ranks)
    ):
        return None
    return ranks[0][0][1]


def retro(d):
    ext = d / "k562-external"
    a = pd.read_table(d / "k562-kinetics/pulse.tsv").query("compartment=='total'")
    n, b = [
        pd.read_table(next(ext.glob("*ReadCounts_" + k + ".tsv.gz")), index_col=0)
        for k in ["Nascent", "Total"]
    ]
    check(
        n.index.equals(b.index)
        and n.columns.equals(b.columns)
        and ((n >= 0) & (n <= b)).all().all()
    )
    ranks = []
    rows = []
    group = pd.read_table(d / "k562-evidence/members.tsv").gene.dropna()
    for r in [1, 2]:
        cols = [f"SLAM-K562-S2-T-{h}-{r}" for h in [1, 2, 4, 8]]
        z = 1 - n[cols] / b[cols].replace(0, np.nan)
        z = z.dropna(subset=cols[:3])
        p, order = models(z.values[:, :3], [1, 2, 4], 8)
        ranks.append(order)
        mask = z.index.isin(group)
        p["pathway"] = np.where(
            mask, (p["full"][mask].mean() + p["full"]) / 2, p["full"]
        )
        for study, frame, target in [
            ("229304", pd.DataFrame(p, index=z.index), z.iloc[:, 3]),
            (
                "207924",
                pd.read_csv("p120.csv", index_col=0),
                a[a.rep == r].set_index("gene").f120,
            ),
        ]:
            obs = target[target.between(0, 1)]
            frame = frame.loc[frame.index.intersection(obs.index)]
            y = obs.loc[frame.index].values
            for model in frame:
                v = frame[model].values
                s = metrics(y, v.clip(0, 1))
                s.update(
                    rmse=float(np.mean((y - v) ** 2) ** 0.5),
                    mae=float(np.mean(abs(y - v))),
                )
                rows.append(dict(study=study, rep=r, n=len(y), model=model, **s))
            frame.assign(
                y=y,
                residual=frame.full - y,
                loss_gap=(frame.full - y) ** 2 - (frame["last"] - y) ** 2,
            ).to_csv(f"{study}-{r}.csv.gz")
    pd.DataFrame(rows).to_csv("retro.csv", index=False)
    return ranks


def aggregate(df):
    summary = []
    for arm, g in df.groupby("arm"):
        ref = g[g.model == "full"].set_index("gsm").sort_index()
        n = len(ref)
        boot = np.random.default_rng(42).integers(0, n, (2000, n))
        for name, z in g.groupby("model"):
            z = z.set_index("gsm").sort_index()
            check(z.index.equals(ref.index) and z.index.is_unique)
            for metric in [
                "rmse",
                "mae",
                "ordinal",
                "direction",
                "spearman",
                "wasserstein",
                "coverage",
            ]:
                for delta in [False, True]:
                    v = z[metric].values.copy()
                    if delta:
                        v = ref[metric].values - v
                    valid = np.isfinite(v)
                    if valid.all():
                        low, high = np.quantile(v[boot].mean(1), [0.025, 0.975])
                    else:
                        low = high = None
                    summary.append(
                        dict(
                            arm=arm,
                            model=name,
                            metric=metric,
                            delta=delta,
                            n=valid.sum(),
                            estimate=v[valid].mean() if valid.any() else None,
                            low=low,
                            high=high,
                        )
                    )
    return pd.DataFrame(summary)


def ratio(k, n):
    return dict(k=k, n=n, rate=k / n if n else None, interval=wilson(k, n))


def main(d):
    audit("freeze.json")
    audit("raw.json")
    scores = pd.read_csv("scores.csv")
    meta = pd.read_csv("arms.csv")
    check(
        set(zip(meta.gsm, meta.arm)) == set(zip(scores.gsm, scores.arm))
        and len(scores) == 55 * 11
    )
    summary = aggregate(scores)
    summary.to_csv("summary.csv", index=False)
    ranks = retro(d)
    fit = json.loads(Path("fits.json").read_text())
    p = pd.read_csv("p120.csv")
    train = direction(fit["ranks"], len(p))
    chase = direction(
        ranks, min(len(pd.read_csv(f"229304-{r}.csv.gz")) for r in (1, 2))
    )
    # Trace original labelled fraction (not its complement).
    flip = {"up": "down", "down": "up", "static": "static", None: None}
    cases = [["207924", train, "up"], ["229304", flip[chase], "down"]]
    cells = scores[scores.model == "full"]
    means = cells.groupby("arm")["mean"].mean()
    for arm in ("100_2", "100_3", "200_2", "200_3"):
        truth = (
            None
            if arm.endswith("_2")
            else ("up" if means[arm] - means["0_3"] > 0.05 else "not_up")
        )
        cases.append([arm, train, truth])
    usable = [r for r in cases if r[2] != None]
    selected = [r for r in usable if r[1] != None]
    wrong = sum(int(p != t) for _, p, t in selected)
    # Relative physical bounds are structural. Two rate decompositions of every k.
    k = np.geomspace(0.001, 10, 161)
    equiv = np.isclose(0.25 * k + 0.75 * k, 0.75 * k + 0.25 * k, rtol=1e-12, atol=0)
    check(equiv.all())
    stats = dict(
        cases=cases,
        chase=ranks,
        means=means.to_dict(),
        false_all=ratio(wrong, len(usable)),
        false_unique=ratio(wrong, len(selected)),
        undecided=ratio(len(cases) - len(usable), len(cases)),
        coverage=ratio(len(selected), len(usable)),
        refusal=ratio(sum(r[1] is None for r in cases), len(cases)),
        structural=dict(equivalent_grid=int(equiv.sum()), unique=0, decision="abstain"),
    )
    Path("audit.json").write_text(json.dumps(stats, indent=2, allow_nan=False))


if __name__ == "__main__":
    main(Path(os.environ["D"]))
