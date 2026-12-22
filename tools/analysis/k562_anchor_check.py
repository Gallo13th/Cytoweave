"""Exploratory matched-day check of the constant detection model."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from tools.analysis.k562_calibration import inventory, verify


def identify(q, a, b):
    """Solve y(t)=q+(p-q)(1-exp(-k*t)) at 2,3 hours for exact moments."""
    if not all(np.isfinite(x) and 0 <= x <= 1 for x in (q, a, b)):
        raise ValueError("invalid readout")
    if a <= q:
        return "no_positive_rise", np.nan, np.nan
    if b <= a:
        return "not_increasing", np.nan, np.nan
    # h=(y3-y2)/(y2-q) = x^2/(1+x), x=exp(-k).
    h = (b - a) / (a - q)
    if h >= 0.5:
        return "too_steep", np.nan, np.nan
    x = (h + np.sqrt(h * h + 4 * h)) / 2
    if x >= 1:
        return "too_steep", np.nan, np.nan
    p = q + (a - q) / (1 - x * x)
    if p > 1 + 1e-12:
        return "above_one", np.nan, np.nan
    return "compatible", min(p, 1), -np.log(x)


def run(work):
    root = work / "input"
    verify(root)
    samples = inventory(root)
    # Restrict to the sole day represented at both durations, with concurrent controls.
    batch = samples[
        (samples.day == "20220321") & samples.group.isin(["0_180", "50_120", "50_180"])
    ]
    totals = {}
    cells = {k: [] for k in batch.group.unique()}
    for r in batch.itertuples():
        a = pd.read_table(
            root / r.file, usecols=["Canonical", "GeneID", "Count", "Count.Nascent"]
        )
        a = a[a.Canonical].copy()
        a["gene"] = a.GeneID.str.replace(r"\.\d+$", "", regex=True)
        a = a[
            ~a.gene.duplicated(False) & a.gene.str.fullmatch("ENSG[0-9]{11}")
        ].set_index("gene")
        cells[r.group].append(a[["Count", "Count.Nascent"]])
        totals[r.group] = totals.get(r.group, 0) + a[["Count", "Count.Nascent"]]
    z = pd.DataFrame()
    for name, group in zip(["q", "a", "b"], ["0_180", "50_120", "50_180"]):
        t = totals[group]
        z["n_" + name] = t.Count
        z[name] = t["Count.Nascent"] / t.Count.replace(0, np.nan)
    z = z.dropna().copy()
    z[["status", "p_if_exact", "per_hour_if_exact"]] = [
        identify(*row) for row in z[["q", "a", "b"]].to_numpy()
    ]
    z["floor"] = z[["n_q", "n_a", "n_b"]].min(axis=1)
    summary = (
        pd.DataFrame(
            {
                str(n): z.loc[z.floor >= n, "status"].value_counts()
                for n in [1, 20, 100, 500]
            }
        )
        .fillna(0)
        .astype(int)
    )
    z.to_csv(work / "output/anchor_cases.tsv", sep="\t")
    summary.to_csv(work / "output/anchor_summary.tsv", sep="\t")
    # Conditional sensitivity to resampling cells, shared indices across all genes.
    # Only genes represented in every cell, so no resample has a zero denominator.
    stable = z.index[z.floor >= 100]
    for frames in cells.values():
        for v in frames:
            stable = stable.intersection(v.index[v.Count > 0])
    if not len(stable):
        raise ValueError("no complete panel")
    rng = np.random.default_rng(3901)
    draws = {}
    for label, frames in cells.items():
        n = len(frames)
        weights = np.vstack([np.ones(n), rng.multinomial(n, np.ones(n) / n, size=1000)])
        num = np.stack([v.loc[stable, "Count.Nascent"] for v in frames])
        den = np.stack([v.loc[stable, "Count"] for v in frames])
        draws[label] = ((weights @ num) / (weights @ den)).mean(axis=1)
    boot = pd.DataFrame(draws)
    boot["gap_no_background"] = boot["50_180"] - 1.5 * boot["50_120"]
    boot["gap"] = boot.gap_no_background + 0.5 * boot["0_180"]
    boot["genes"] = len(stable)
    boot.to_csv(work / "output/anchor_draws.tsv", sep="\t", index=False)
    print(boot.head(1), boot.iloc[1:].quantile([0.025, 0.975]))
    print(summary, summary.sum(), sep="\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    run(p.parse_args().work)
