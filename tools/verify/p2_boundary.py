"""Magnitude ambiguity in the published Boehm readout map, conditional on states."""
from pathlib import Path
import json
import sys
import numpy as np

from .boehm_replay import verify_files, read_table, indexed, simulate, readouts
from cytoweave.estimability import certify


def audit(folder):
    verify_files(folder)
    params={r["parameterId"]:float(r["nominalValue"]) for r in read_table(folder,"parameters.tsv")}
    data=indexed(read_table(folder,"measurements.tsv"),"measurement")
    times=sorted({t for _,t in data})
    x=simulate(params,times)
    y=readouts(x,params["specC17"])
    scaled=readouts(2*x,params["specC17"])
    rows=[{"observable":n,"time":t,"raw":data[n,t],"prediction":float(v),"doubled":float(scaled[n][i])} for n in y for i,(t,v) in enumerate(zip(times,y[n],strict=True))]
    gap=max(abs(r["prediction"]-r["doubled"]) for r in rows)
    if len(rows)!=48 or gap>1e-10:raise ValueError("readout symmetry failed")
    # Toy log amplitude, log gain, plus one independent absolute modality.
    no_anchor=certify([[1,1]],[1,0])
    anchored=certify([[1,1],[1,0]],[0,1])
    if no_anchor.witness is None or anchored.weights is None:raise ValueError("rank check")
    return dict(scope="readout_only_fixed_total_excluded",max_gap=gap,rows=rows,
      illustrative_log_design=dict(null=list(map(str,no_anchor.witness)),gain_weights=list(map(str,anchored.weights))))

if __name__=="__main__":print(json.dumps(audit(Path(sys.argv[1])),allow_nan=False))
