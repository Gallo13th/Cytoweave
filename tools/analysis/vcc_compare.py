"""Pair H1 predictions and decompose recall on identical test targets."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from .h1_bounds import sets
from .vcc_sources import MODELS, SOURCES


def main(fast, calibrated, detection=False):
    prefix = "detect-" if detection else ""
    extra = ["elastic","unit","elastic_path"] if detection else []
    cov = pd.read_table("coverage.tsv").query("split=='test'").set_index("target")
    support = cov[SOURCES].gt(0)
    tags = np.array(["none", "pie", "orion", "both"])[
        support.iloc[:, 0].astype(int) + 2 * support.iloc[:, 1].astype(int)]
    truth = sets(pd.read_parquet(fast / "test.parquet"))
    details = []
    if len(cov) != 100 or not cov.index.is_unique:
        raise ValueError("test panel")
    for name in ["updated", *MODELS, *extra]:
        root = calibrated / name if name == "updated" else Path(name)
        scores = pd.read_table(root / "detail.tsv").set_index("perturbation")
        if set(scores.index) != set(cov.index) or not scores.index.is_unique:
            raise ValueError("different panel")
        pred = sets(pd.read_csv(root / "pred_de.csv"))
        for t, tag in zip(cov.index, tags):
            a = set(truth[t])
            calls = pred.get(t, [])
            n, m = len(a), len(calls)
            hits = a.intersection(calls[:n])
            score = scores.loc[t]
            np.testing.assert_allclose(len(hits)/n, score.overlap_at_N, atol=1e-8)
            details.append(dict(model=name, target=t, support=tag, n=n, m=m,
                                hits=len(hits), direct=int(t in hits), cap=min(n, m)/n,
                                des=score.overlap_at_N, mae=score.mae,
                                pds=score.discrimination_score_l1,
                                indirect=len(hits-{t})/n))
    df = pd.DataFrame(details)
    if not np.isfinite(df.select_dtypes(include="number").values).all():
        raise ValueError("missing score")
    same = df[(df.support == "none") & df.model.isin(MODELS)]
    if (same.groupby("target")[["m", "hits", "des", "pds", "mae"]].nunique() > 1).any().any():
        raise ValueError("changed predictions without external support")
    df.to_csv(prefix+"targets.tsv", sep="\t", index=False)
    metrics = ["des", "mae", "pds", "indirect"]
    blocks = {k: v.set_index("target") for k, v in df.groupby("model")}
    rng = np.random.default_rng(42)
    rows = []
    for group in ("all", "covered", "none", "pie", "orion", "both"):
        select = {"all": np.ones(len(tags), bool), "covered": tags != "none"}.get(group, tags == group)
        idx = rng.integers(0, sum(select), (5000, sum(select)))
        pairs = [("path", "updated"), ("both", "updated"), ("both", "path"),
                          ("pie", "path"), ("orion", "path"), ("both", "pie")]
        if detection:
            pairs = [("elastic", name) for name in ("unit", "elastic_path", "both", "updated")]
        for name, ref in pairs:
            for k in metrics:
                a, b = [blocks[v].loc[select, k].values for v in (name, ref)]
                d = (a-b)*(-1 if k == "mae" else 1)
                lo, hi = np.quantile(d[idx].mean(1), [.025, .975])
                rows.append(dict(group=group, n=len(d), model=name, ref=ref, metric=k,
                                 gain=d.mean(), low=lo, high=hi, wins=sum(d>0), ties=sum(d==0)))
    pd.DataFrame(rows).to_csv(prefix+"gains.tsv", sep="\t", index=False)
    print(df.groupby("model")[metrics+["m", "cap", "direct"]].mean().to_string())


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:3]), detection="--detection" in sys.argv[3:])
