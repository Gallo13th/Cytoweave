"""Audit the original EV2 predictions, with all 15 replicate reassignments."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import egfr_demo as demo
from cytoweave.forecast_diagnostics import TOL, diagnose


def run(root):
    demo.verify(root)
    report = json.loads((root / "results.json").read_text())
    if demo.sha256(root / "forecast.json") != report["forecast_sha256"]:
        raise ValueError("forecast mismatch")
    if demo.sha256(root / "R2_panel.tsv") != report["extraction"]["R2"]["panel_hash"]:
        raise ValueError("panel mismatch")
    graph = demo.pathway(root)
    sites = graph["sites"]
    frame = pd.DataFrame(diagnose(demo.panel(root, "R2", sites), graph["matrix"]))
    frame["site"] = [sites[i] for i in frame.pop("index")]
    keys = ["task", "minute", "site"]
    frame["smooth_effect"] = (frame.smooth-frame.actual)**2 - (frame.baseline-frame.actual)**2
    frame["shape_after"] = frame.excess - frame.smooth_effect
    frame["vs_mean"] = (frame.graph-frame.actual)**2 - (frame.early_mean-frame.actual)**2
    original = frame.loc[frame.split == "1234"].copy()
    archived = pd.DataFrame(report["rows"]).query("task != 'transfer'")
    for a, b in zip(["baseline", "curve", "graph", "actual"],
                    ["persistence", "unpooled", "graph", "actual"]):
        np.testing.assert_allclose(original.set_index(keys).sort_index()[a],
                                   archived.set_index(keys).sort_index()[b], atol=TOL, rtol=0)
    frame["win"] = frame.excess < -TOL
    frame["tie"] = frame.excess.abs() <= TOL
    frame["share_win"] = frame.sharing < -TOL
    frame["joint_win"] = frame.win & frame.share_win
    by_case = frame.groupby(keys).agg(
        wins15=("win", "sum"), ties15=("tie", "sum"), share15=("share_win", "sum"),
        joint15=("joint_win", "sum"), mean_wins15=("vs_mean", lambda a: (a < -TOL).sum()), median_saving=("saving", "median"),
        mean_excess=("excess", "mean"))
    original = frame.loc[frame.split == "1234"].join(by_case, on=keys, validate="one_to_one")
    summary = []
    for task, data in original.groupby("task", sort=False):
        base = frame.loc[frame.task == task].groupby("split").excess.mean()
        summary.append(dict(task=task, n=len(data), wins=data.win.sum(), ties=data.tie.sum(), mean_wins=(data.vs_mean < -TOL).sum(),
                            share_wins=data.share_win.sum(), joint_wins=data.joint_win.sum(),
                            split_wins=(base < -TOL).sum(),
                            **{k: np.sqrt(((data[k]-data.actual)**2).mean())
                               for k in ("baseline", "early_mean", "curve", "smooth", "graph")},
                            **data[["shape", "sharing", "excess", "smooth_effect", "shape_after", "displacement", "alignment"]].mean()))
    summary = pd.DataFrame(summary).set_index("task")
    for name, table in (("cases", original), ("splits", frame), ("summary", summary.reset_index())):
        table.to_csv(root / f"{name}.tsv", sep="\t", index=False)
    return original, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(run(parser.parse_args().root)[1].round(3).to_string())
