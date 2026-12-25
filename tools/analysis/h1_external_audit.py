"""Compare public scores within a fixed snapshot, not across competition years."""
from pathlib import Path
import numpy as np
import pandas as pd
from .h1_bounds import sets
from .h1_frontier import ROOT, CAP


def main():
    root = ROOT/"docs/audit"
    cols = ["des", "mae", "pds"]
    signs = np.array([1.,-1.,1.])
    board = pd.read_table(root/"vcc/25_final.tsv")
    a = pd.read_table("Test-metrics.tsv",index_col="target").sort_index()
    if not a.index.is_unique or len(a)!=100 or len(board)!=100:
        raise ValueError("incomplete")
    truth = sets(pd.read_parquet("../../refresh/fast/test.parquet"))
    calls = sets(pd.read_parquet("Test-pred.parquet"))
    audit = []
    for t in a.index:
        true = set(truth[t])
        b = calls.get(t, [])
        hits = true.intersection(b[:len(true)])
        np.testing.assert_allclose(a.loc[t,"des"],len(hits)/len(true),atol=1e-8)
        audit.append((len(true), len(b), len(hits), int(t in hits),
                      min(1,len(b)/len(true)), len(hits-{t})/len(true)))
    a[["n","m","hits","direct","cap","indirect"]] = audit
    a.to_csv("audit.tsv",sep="\t")
    matched = pd.read_table("Test-matched-metrics.tsv", index_col="target").sort_index()
    pd.testing.assert_index_equal(a.index,matched.index)
    np.testing.assert_allclose(a[["mae","pds"]], matched[["mae","pds"]], atol=1e-6)
    groups = a.groupby(pd.qcut(a.n,4), observed=True)
    groups[["n","des","pds","mae","m"]].mean().to_csv("strata.tsv",index_label="true_count_bin",sep="\t")
    ours = a[cols].mean().values
    print("measured", a.mean().to_dict())
    print("mae cap", CAP, ours[1]<=CAP)
    diff = (ours-board[cols].values)*signs
    board[["gap_"+k for k in cols]]=diff
    board["dominates_us"]=(diff<=0).all(1)&(diff<0).any(1)
    board["dominated_by_us"]=(diff>=0).all(1)&(diff>0).any(1)
    board[["team","model","rank",*cols,"gap_des","gap_mae","gap_pds","dominates_us",
           "dominated_by_us"]].to_csv("peers.tsv",sep="\t",index=False)
    print("better", (diff<0).sum(0), "dominance",board.dominates_us.sum(),board.dominated_by_us.sum())
    old = pd.read_table(root/"detection/detect-targets.tsv")
    idx = np.random.default_rng(42).integers(100,size=(10000,100))
    rows = []
    for name in ["elastic_path","elastic","unit","updated","matched","matched_vs_unit"]:
        b = old[old.model==name].set_index("target").sort_index()
        if name == "matched":
            b = matched
        if name == "matched_vs_unit":
            b = old[old.model=="unit"].set_index("target").sort_index()
        pd.testing.assert_index_equal(a.index,b.index)
        gain = ((matched if name=="matched_vs_unit" else a)[cols].values-b[cols].values)*signs
        for j,k in enumerate(cols):
            v = gain[:,j]
            lo,hi = np.quantile(v[idx].mean(1),[.025,.975])
            rows.append(dict(reference=name,metric=k,gain=v.mean(),low=lo,high=hi,
                             wins=sum(v>0),ties=sum(v==0),worst=a.index[v.argmin()],worst_gain=v.min()))
    pd.DataFrame(rows).to_csv("guard.tsv",sep="\t",index=False)


if __name__=="__main__":
    main()
