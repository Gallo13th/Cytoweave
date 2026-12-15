"""Retrospective differences of frozen forecasts. No retraining or selection."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from cytoweave.estimability import certify, residual_parts


def analyze(cases, references):
    """Same validation replicates at 1/3/5/15. No mixing in same-group future."""
    keys = ["split", "site", "minute"]
    data = cases[cases.task.isin(["replicate", "both"])].copy()
    if set(data.minute) != {1, 3, 5, 15} or not (
        ((data.task == "both") == (data.minute == 15)).all()
    ):
        raise ValueError("invalid time or task")
    data = data.merge(references[keys + ["group_reference", "training_reference"]],
                      on=keys, how="outer", validate="one_to_one")
    if data.isna().any().any():
        raise ValueError("unmatched or missing observation")
    if not np.allclose(data.actual, data.group_reference, rtol=0, atol=1e-12):
        raise ValueError("inconsistent reference")
    data = data.sort_values(keys)
    ids = data[["split", "site"]].drop_duplicates().reset_index(drop=True)
    if not np.array_equal(data.minute, np.tile([1, 3, 5, 15], len(ids))):
        raise ValueError("incomplete time support")

    def matrix(col):
        return data[col].to_numpy(float).reshape(-1, 4)

    own, shared = matrix("group_reference"), matrix("training_reference")
    if not np.allclose(np.diff(own-shared, axis=1), 0., rtol=0, atol=1e-12):
        raise ValueError("reference offset varies with time")
    design = [[-1, 1, 0, 0, 0], [-1, 0, 1, 0, 0], [-1, 0, 0, 1, 0], [-1, 0, 0, 0, 1]]
    weights = np.array(certify(design, [0, 0, 0, -1, 1]).weights, dtype=float)
    tables = []
    for model in ("baseline", "early_mean", "curve", "smooth", "graph"):
        yhat = matrix(model)
        r = yhat - own
        offset, centered = residual_parts(r)
        other, check = residual_parts(yhat-shared)
        np.testing.assert_allclose(centered, check, atol=1e-12, rtol=0)
        np.testing.assert_allclose(centered+offset, (r*r).mean(axis=1), atol=1e-12, rtol=0)
        tables.append(ids.assign(model=model, group_offset_mse=offset,
                                training_offset_mse=other, centered_mse=centered,
                                measured_change=own @ weights, predicted_change=yhat @ weights,
                                change_error=r @ weights))
    detail = pd.concat(tables, ignore_index=True)
    detail["change_mse"] = detail.change_error**2
    metrics = ["group_offset_mse", "training_offset_mse", "centered_mse", "change_mse"]
    grouped = detail.groupby(["split", "model"])[metrics].mean()
    return detail, grouped


def run(root):
    import egfr_cases
    import egfr_observations
    egfr_cases.run(root)
    _, references = egfr_observations.run(root)
    cases = pd.read_table(root / "splits.tsv", dtype={"split": str})
    detail, summary = analyze(cases, references)
    if len(detail) != 525 or len(summary) != 75:
        raise ValueError("incomplete EV2 comparison")
    detail.to_csv(root / "contrast_cases.tsv", sep="\t", index=False)
    summary.to_csv(root / "contrast_summary.tsv", sep="\t")
    return detail, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    detail, summary = run(parser.parse_args().root)
    print(np.sqrt(summary.loc["1234"]).round(4).to_string())
