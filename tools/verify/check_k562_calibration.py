"""Recompute scores, fold boundaries and conditional trajectory constraints offline."""

from pathlib import Path
import argparse, json
import pandas as pd
import numpy as np
from scipy.stats import spearmanr
from tools.analysis.k562_calibration import verify, sha, ROOT, BASE, METHODS


def check(work):
    verify(work / "input")
    plan = ROOT / "docs/audit/k562-calibration-plan.md"
    assert sha(plan) == plan.with_suffix(".sha256").read_text().split()[0]
    out = work / "output"

    def read(name):
        return pd.read_table(out / (name + ".tsv"))

    samples = read("samples")
    assert (
        samples.use.sum() == 130
        and (samples.loc[~samples.use, "group"] == "500_120").all()
    )
    assert len(read("ki")) == 188
    v = read("cases")
    assert not v.duplicated(["group", "mode", "gene"]).any()
    raw = v[v["mode"] == "raw"]
    common = set.intersection(
        *(set(a.gene) for name, a in raw.groupby("group") if name != "KI_60")
    )
    assert len(common) == 9066
    targets = set(pd.read_table(work / "input/members.tsv").gene)
    expected = np.where(v.gene.isin(targets), -1, v.gene.str[-1].astype(int) % 5)
    np.testing.assert_array_equal(expected, v.fold)
    params = read("params")
    counts = read("counts")
    for name, a in raw.groupby("group"):
        src = a.set_index("gene")
        z = counts[counts.group == name].set_index("gene").loc[src.index]
        np.testing.assert_allclose(src.target, z.new / z.depth)
        for mode in ["local", "frozen"]:
            r = (
                v[(v.group == name) & (v["mode"] == mode)]
                .set_index("gene")
                .loc[src.index]
            )
            g = name if mode == "local" else BASE
            for k in METHODS + ["mean"]:
                p = params[(params.group == g) & (params.method == k)].set_index("fold")
                assert (
                    (p.a >= 0).all()
                    and (p.b >= 0).all()
                    and (p.a + p.b <= 1 + 1e-12).all()
                )
                val = r.fold.map(p.a)
                if k != "mean":
                    val += r.fold.map(p.b) * src[k]
                np.testing.assert_allclose(r[k], val, atol=1e-12)
    for (g, f), p in params.groupby(["group", "fold"]):
        y = raw.loc[(raw.group == g) & (raw.fold >= 0) & (raw.fold != f), "target"]
        assert p.train.eq(len(y)).all()
        np.testing.assert_allclose(p.loc[p.method == "mean", "a"], y.mean())
    scores = read("scores")
    assert len(scores) == 459
    for (g, m), a in v.groupby(["group", "mode"]):
        for r in scores[(scores.group == g) & (scores["mode"] == m)].itertuples():
            z = a
            if r.panel == "d100":
                z = a[a.depth >= 100]
            if r.panel == "common":
                z = a[a.gene.isin(common)]
            if r.panel == "pathway":
                z = a[a.fold == -1]
            assert len(z) == r.genes
            e = z[r.method] - z.target
            np.testing.assert_allclose(
                [r.rmse, r.mae, r.bias],
                [np.linalg.norm(e) / np.sqrt(len(e)), abs(e).mean(), e.mean()],
                atol=1e-12,
            )
            if z[r.method].nunique() > 1:
                np.testing.assert_allclose(
                    r.rho, spearmanr(z[r.method], z.target)[0], atol=1e-10
                )
    t = read("anchor_cases")
    a = t[t.status == "compatible"]
    for h, k in [(2, "a"), (3, "b")]:
        np.testing.assert_allclose(
            a[k],
            a.q + (a.p_if_exact - a.q) * (-np.expm1(-h * a.per_hour_if_exact)),
            atol=1e-10,
        )
    assert len(read("anchor_draws")) == 1001
    assert "data:image/png" in (out / "index.html").read_text()
    assert all(
        c.get("execution_count")
        and not any(o["output_type"] == "error" for o in c["outputs"])
        for c in json.loads((out / "study.ipynb").read_text())["cells"]
        if c["cell_type"] == "code"
    )
    print("Verified calibration sources, folds, 459 scores, anchors and notebook.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    check(parser.parse_args().work)
