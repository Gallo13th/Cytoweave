"""Freeze predictions before accessing the independent series. No outcome fitting."""

from pathlib import Path
from datetime import datetime, timezone
import json, os, re, sys, subprocess
import numpy as np
import pandas as pd
from cytoweave.design_gain import information, posterior
from .p4 import ROOT, sha, check, audit

COEF = np.array([0.0, 0.5, 1.0])
NAMES = ["null", "half", "full"]


def save(path, x):
    with open(path, "x") as f:
        json.dump(x, f, indent=2, allow_nan=False)


def design(delta, se):
    check(np.isfinite([delta, se]).all() and delta > 0 and se >= 0)
    rows = []
    for t in [0, 3, 6]:
        mu = -t * delta * COEF
        sd = np.sqrt(0.25**2 + (0.05 * t) ** 2 + (t * se * COEF) ** 2)
        gain = information(mu, sd)
        cost = 2 if not t else 4
        rows.append(
            dict(
                hours=t,
                mu=mu.tolist(),
                sd=sd.tolist(),
                nats=gain,
                cost=cost,
                utility=gain / cost,
            )
        )
    return dict(
        options=rows,
        random=float(np.mean([r["utility"] for r in rows])),
        chosen=max(rows, key=lambda r: r["utility"]),
    )


def freeze(d):
    files = [
        d / "k562-kinetics/geo207",
        d / "k562-external/full229",
        d / "k562-external/full269",
    ]

    def ids(f):
        return set(re.findall(r"BioSample: .*/(SAMN\d+)", f.read_text()))

    prior = set.union(*map(ids, files))
    m = Path("meta")
    check(sha(m) == "fa0117811a88ba71af8b8b256b28449aa8b728e20abae15c9318deeb3c8a1ddb")
    check(len(prior) == 316 and len(ids(m)) == 6 and not prior & ids(m))
    src = d / "k562-kinetics/pulse.tsv"
    check(
        sha(src) == "e357f2cf21e36b599974ac5ad51916e85ed7d91a581550e3abb251a4110e340d"
    )
    cols = ["f15", "f30", "f60"]
    a = pd.read_table(src, usecols=["gene", "rep", "compartment"] + cols).query(
        "compartment=='total'"
    )
    a = a[(a[cols] >= 0).all(axis=1) & (a[cols] < 1).all(axis=1)].copy()
    t = np.array([0.25, 0.5, 1.0])
    a["rate"] = np.maximum(
        0, -np.log1p(-a[cols].values) @ (t - t.mean()) / np.sum((t - t.mean()) ** 2)
    )
    b = a.pivot(index="gene", columns="rep", values="rate").dropna()
    check(len(b) == 11747 and list(b) == [1, 2])
    k = b.mean(axis=1)
    lo, hi = k.quantile([0.25, 0.75])
    check(hi > lo)

    def diff(x):
        return (x[k >= hi].median() - x[k <= lo].median()) / np.log(2)

    dr = diff(b)
    result = design(diff(k), abs(dr[1] - dr[2]) / 2)
    b.assign(
        group=np.where(k >= hi, "fast", np.where(k <= lo, "slow", "middle"))
    ).to_csv("groups.csv")
    urls = re.findall(
        r"!Sample_supplementary_file_2 = ftp://(ftp.ncbi.nlm.nih.gov/\S+)",
        m.read_text(),
    )
    check(len(urls) == 6)
    result.update(
        delta=diff(k),
        rep_delta=dr.tolist(),
        timestamp=datetime.now(timezone.utc).isoformat(),
        urls=urls,
        order=NAMES,
    )
    save("prediction.json", result)
    paths = [
        *files,
        src,
        m,
        Path(__file__).resolve(),
        ROOT / "tools/analysis/p4.py",
        ROOT / "src/cytoweave/design_gain.py",
        ROOT / "docs/audit/p5-protocol.md",
        "prediction.json",
        "groups.csv",
    ]
    save("lock.json", {str(f): sha(f) for f in paths})


def select():
    audit("lock.json")
    p = json.loads(Path("prediction.json").read_text())
    t = p["chosen"]["hours"]
    check(t in (3, 6))
    return p, {
        (h, r): next(u for u in p["urls"] if f"_{h}h_rep{r}." in u)
        for h in [0, t]
        for r in [1, 2]
    }


def fetch():
    p, urls = select()
    files = {}
    for u in urls.values():
        f = Path(u).name
        if not Path(f).exists():
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "3",
                    "--max-time",
                    "150",
                    "https://" + u,
                    "-o",
                    f + ".part",
                ],
                check=True,
            )
            Path(f + ".part").rename(f)
        files[f] = sha(f)
    save("outcomes.json", files)


def classify(opt, x):
    v = np.asarray(x, float)
    check(v.shape == (2,) and np.isfinite(v).all())
    m = np.array(opt["mu"])
    s = np.array(opt["sd"])
    prob = posterior(v.mean(), m, s)
    ok = abs(v.mean() - m) <= 1.96 * s
    nearest = np.argmin(abs(v[:, None] - m), axis=1)
    decision = ["unresolved" if keep else "contradicted" for keep in ok]
    if sum(ok) == 1:
        i = int(np.argmax(ok))
        if prob[i] >= 0.9 and (nearest == i).all():
            decision[i] = "supported"
    return dict(
        values=v.tolist(),
        average=float(v.mean()),
        posterior=prob.tolist(),
        direction=(
            "supported"
            if (v < -0.25).all()
            else "contradicted" if (v >= 0).all() else "unresolved"
        ),
        points=dict(zip(NAMES, decision)),
    )


def score():
    p, urls = select()
    audit("outcomes.json")
    check(
        set(json.loads(Path("outcomes.json").read_text()))
        == {Path(u).name for u in urls.values()}
    )

    def counts(h, r):
        z = pd.read_table(Path(urls[h, r]).name, usecols=["GeneID", "Count"])
        check(np.isfinite(z.Count).all() and z.Count.ge(0).all())
        return z.Count.groupby(z.GeneID.str.replace(r"\.\d+$", "", regex=True)).sum()

    b = pd.read_csv("groups.csv", index_col=0)
    values = []
    opt = p["chosen"]
    coverage = []
    for r in [1, 2]:
        z = b.join(counts(0, r).rename("base")).join(
            counts(opt["hours"], r).rename("end")
        )
        z = z[(z.base >= 30) & z.end.notna()]
        z = z.assign(change=np.log2((z.end + 0.5) / (z.base + 0.5)))
        z.to_csv(f"rep{r}.csv")
        n = z.groupby("group").size().to_dict()
        coverage.append(n)
        v = z.groupby("group").change.median()
        if min(n.get("fast", 0), n.get("slow", 0)) >= 100:
            values.append(v.fast - v.slow)
    res = (
        classify(opt, values)
        if len(values) == 2
        else dict(direction="unresolved", points=dict.fromkeys(NAMES, "unresolved"))
    )
    save("result.json", dict(coverage=coverage, **res))


if __name__ == "__main__":
    {"freeze": lambda: freeze(Path(os.environ["D"])), "fetch": fetch, "score": score}[
        sys.argv[1]
    ]()
