"""Retrospective matched contrasts. Never pool tasks with different units."""

import os
from pathlib import Path
import pandas as pd
from cytoweave.paired_gap import gap


def compare(frame, task, metric, ours, higher=False):
    if not frame.index.is_unique:
        raise ValueError("duplicate block")
    for model in frame:
        if model == ours:
            continue
        x = frame[[ours, model]].dropna()
        if len(x):
            yield dict(
                task=task,
                metric=metric,
                method=ours,
                against=model,
                eligible=len(frame),
                **gap(x[ours].tolist(), x[model].tolist(), higher),
            )


def main(d, dest):
    rows = []
    for file, task, method, base in [
        ("arc_scores", "H1", "ridge", "perturbation"),
        ("official_scores", "H1_means", "annotation", "perturbation"),
        ("ifn_scores", "IFN", "scaled_typed", "donor"),
    ]:
        a = pd.read_table(d / (file + ".tsv"))
        for panel, g in a.groupby("panel") if "panel" in a else [("all", a)]:
            for k in [
                "mse",
                "mae",
                "spearman",
                "sign_accuracy",
                "band_accuracy",
                "discrimination_score_l1",
            ]:
                if k not in g:
                    continue
                z = g.groupby([base, "model"])[k].mean().unstack()
                if base == "perturbation" and len(z) != 100:
                    raise ValueError("H1 panel drift")
                rows.extend(
                    compare(z, task + "_" + panel, k, method, k not in ("mse", "mae"))
                )
    n = pd.read_table(d / "norman_scores.tsv")
    if len(n) != 155 or n.duplicated(["seed", "perturbation"]).any():
        raise ValueError("split drift")
    z = n.drop(columns="seed").groupby("perturbation").mean()
    if len(z) != 97:
        raise ValueError("combination drift")
    rows.extend(compare(z, "Norman", "L2", "scaled_additive"))
    a = pd.concat(
        [
            pd.read_table(dest / model / "detail.tsv").assign(model=model)
            for model in ["annotation", "mixture", "control"]
        ]
    )
    for k in ("mae", "discrimination_score_l1", "overlap_at_N"):
        z = a.pivot(index="perturbation", columns="model", values=k)
        if len(z) != 100 or z.isna().any().any():
            raise ValueError("incomplete score")
        rows.extend(compare(z, "VCC25_Test", k, "annotation", k != "mae"))
    pd.DataFrame(rows).to_csv(
        dest / "gaps.tsv", sep="\t", index=False, float_format="%.9g"
    )


if __name__ == "__main__":
    main(Path(os.environ["D"]) / "comparators", Path.cwd())
