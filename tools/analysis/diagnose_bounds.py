"""Post-hoc diagnostics for the frozen local real examples. No prediction tuning."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from cytoweave.prediction_bounds import gain_terms, saturation_bounds


def run(root):
    pb = pd.read_table(root/"pbmc.tsv")
    plants = pd.read_table(root/"plants.tsv")
    egfr = pd.read_table(root.parent/"egfr-demo"/"contrast_cases.tsv", dtype={"split":str})
    cases = egfr[egfr.split=="1234"].pivot(index="site",columns="model",values="predicted_change")
    cases["actual"] = egfr[(egfr.split=="1234") & (egfr.model=="graph")].set_index("site").measured_change
    rows = []
    for label, frame, base, models in [
        ("PBMC", pb,"pooled",["typed","shrink"]),
        ("PBMC", pb,"typed",["shrink"]),
        ("EGFR change",cases,"baseline",["graph","curve"]),
        ("CO2 all",plants,"peers",["saturation","shared","offset"]),
        ("CO2 interior",plants[~plants.conc.isin([95,1000])],"peers",["saturation","shared","offset"]),
        ("CO2 endpoints",plants[plants.conc.isin([95,1000])],"peers",["saturation","shared","offset"])]:
        risk = np.mean((frame.actual-frame[base])**2)
        for candidate in models:
            parts = gain_terms(frame.actual,frame[base],frame[candidate])
            np.testing.assert_allclose(parts["gain"], risk-np.mean((frame.actual-frame[candidate])**2),
                                       atol=1e-12,rtol=1e-12)
            rows.append(dict(task=label, baseline=base, candidate=candidate, risk=risk,
                             relative_gain=parts["gain"]/risk, **parts))
    gains = pd.DataFrame(rows)
    raw = pd.read_table(root/"CO2.tsv").pivot(index="Plant",columns="conc",values="uptake")
    bounds = []
    for r in plants.itertuples():
        train = raw.loc[r.plant].drop(r.conc)
        for method,others in [("saturation",None),("shared",raw.drop(r.plant).values)]:
            pred = getattr(r, method)
            for slack in (0., .01, 1., 4.):
                b = saturation_bounds(train.index, train.values, r.conc, slack, others)
                if not b["lower"]-1e-7 <= pred <= b["upper"]+1e-7:
                    raise ArithmeticError("frozen prediction outside feasible set")
                bounds.append(dict(plant=r.plant,conc=r.conc,method=method,slack=slack,
                                   prediction=pred,actual=r.actual,scales=len(b["intervals"]),
                                   lower=b["lower"],upper=b["upper"],width=b["upper"]-b["lower"]))
    limits = pd.DataFrame(bounds)
    gains.to_csv(root/"gains.tsv",sep="\t",index=False)
    limits.to_csv(root/"bounds.tsv",sep="\t",index=False)
    return gains, limits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    gains, limits = run(parser.parse_args().root)
    print(gains.round(4).to_string(index=False))
    print(limits.query("plant=='Qc3' and conc==95").round(4).to_string(index=False))
