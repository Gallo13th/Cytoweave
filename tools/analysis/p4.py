"""P4. Execute freeze, fetch, score in separate processes in a fresh remote directory."""

import hashlib, json, os, re, sys, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from cytoweave.p4_score import metrics, wilson

ROOT = Path(__file__).resolve().parents[2]


def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def check(ok):
    if not ok:
        raise ValueError("P4 contract")


def models(x, t, end, constrained=True):
    """Anonymous trajectory only. Both orientations have identical budgets."""
    t = np.array(t, float)
    check(x.shape == (len(x), 3) and len(x) > 0 and np.all((x >= 0) & (x <= 1)))
    line = x.mean(1) + (x @ (t - t.mean())) * (end - t.mean()) / np.sum(
        (t - t.mean()) ** 2
    )
    p = dict(
        zero=np.zeros(len(x)),
        pooled=np.full(len(x), x.mean()),
        last=x[:, -1],
        context=x.mean(1),
        linear=line.clip(0, 1),
    )
    fits = {"static": np.mean((x - x.mean(1)[:, None]) ** 2, axis=1)}
    for name, z in [("up", 1 - x), ("down", x)]:
        best = np.full(len(x), np.inf)
        for k in np.r_[0, np.geomspace(0.001, 10, 161)] / t[0]:
            v = np.exp(-t * k)
            a = (z @ v) / (v @ v)
            if constrained:
                a = np.clip(a, 0, 1)
            err = np.mean((z - a[:, None] * v) ** 2, axis=1)
            new = err < best
            if k == 0:
                pred = np.zeros(len(x))
            pred[new] = a[new] * np.exp(-k * end)
            best = np.minimum(err, best)
        fits[name] = best
        p[name] = 1 - pred if name == "up" else pred
    order = sorted((float(np.sqrt(v.mean())), k) for k, v in fits.items())
    p["independent"] = np.choose(
        np.argmin(list(fits.values()), axis=0), [p["context"], p["up"], p["down"]]
    )
    if constrained:
        p["raw"] = models(x, t, end, False)[0]["full"]
    p["full"] = p.get(order[0][1], p["context"])
    return p, order


def freeze(d):
    ext = d / "k562-external"
    k = d / "k562-kinetics"
    paths = [ext / "full269", ext / "full229", k / "geo207"]
    ids = [set(re.findall(r"BioSample: .*/(SAMN\d+)", f.read_text())) for f in paths]
    check(list(map(len, ids)) == [143, 13, 160] and len(set.union(*ids)) == 316)
    rows = []
    for arm in paths[0].read_text().split("^SAMPLE = ")[1:]:
        gsm = arm.splitlines()[0]
        urls = re.findall(
            r"!Sample_supplementary_file_1 = ftp://(ftp.ncbi.nlm.nih.gov/geo/samples/\S+)",
            arm,
        )
        if not urls:
            continue
        file = urls[0].split("/")[-1]
        m = re.fullmatch(
            gsm
            + r"_FPKM_of_NASCseq_K562_(100|200|0)uM_([23])h_(20220113|20220321)_\d+_\d+.tsv.gz",
            file,
        )
        if not m:
            continue
        dose, h, date = m.groups()
        if dose == "0" and date != "20220113":
            continue
        check(
            date == {"2": "20220321", "3": "20220113"}[h]
            and all(
                s in arm
                for s in (
                    "genotype: WT",
                    "cell line: K562",
                    f"treatment: {dose}uM s4U",
                    f"time: {h} h",
                )
            )
        )
        rows.append([gsm, dose + "_" + h, file, "https://" + urls[0]])
    manifest = pd.DataFrame(rows, columns=["gsm", "arm", "file", "url"])
    check(
        manifest.gsm.is_unique
        and manifest.arm.value_counts().to_dict()
        == {"0_3": 12, "100_2": 10, "100_3": 12, "200_2": 12, "200_3": 9}
    )
    manifest.to_csv("arms.csv", index=False)
    keys = ["f15", "f30", "f60"]
    x = pd.read_table(
        k / "pulse.tsv", usecols=["gene", "rep", "compartment"] + keys
    ).query("compartment=='total'")
    x = x[(x[keys] >= 0).all(axis=1) & (x[keys] < 1).all(axis=1)]
    a, b = [x[x.rep == r].set_index("gene")[keys].sort_index() for r in [1, 2]]
    idx = a.index.intersection(b.index)
    check(idx.is_unique and len(idx) >= 100)
    a, b = a.loc[idx].values, b.loc[idx].values
    path = d / "k562-evidence/members.tsv"
    group = idx.isin(pd.read_table(path).gene.dropna())
    ranks = []
    for end in [120, 180]:
        p, order = models((a + b) / 2, [15, 30, 60], end)
        for z in (a, b):
            ranks.append(models(z, [15, 30, 60], end)[1])
        p["pathway"] = np.where(
            group, (p["full"] + p["full"][group].mean()) / 2, p["full"]
        )
        pd.DataFrame(p, index=idx).to_csv(f"p{end}.csv")
    Path("fits.json").write_text(
        json.dumps(dict(ranks=ranks[:2], width=float(np.quantile(abs(a - b), 0.95))))
    )
    files = [
        *paths,
        path,
        k / "pulse.tsv",
        ROOT / "docs/audit/p4-protocol.md",
        ROOT / "src/cytoweave/p4_score.py",
        Path(__file__).resolve(),
        "fits.json",
        "arms.csv",
        "p120.csv",
        "p180.csv",
    ]
    with open("freeze.json", "x") as f:
        json.dump({str(x): sha(x) for x in files}, f, indent=2)


def audit(file):
    for path, v in json.loads(Path(file).read_text()).items():
        if sha(path) != v:
            raise ValueError(path)


def fetch(d):
    audit("freeze.json")
    Path("raw").mkdir(exist_ok=True)
    files = {}
    for r in pd.read_csv("arms.csv").itertuples():
        f = (d / "k562-external" if r.arm == "0_3" else Path("raw")) / r.file
        if not f.exists():
            tmp = f.with_suffix(".partial")
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "3",
                    "--max-time",
                    "100",
                    r.url,
                    "-o",
                    str(tmp),
                ],
                check=True,
            )
            tmp.rename(f)
        files[str(f)] = sha(f)
        print(r.gsm, flush=True)
    with open("raw.json", "x") as f:
        json.dump(files, f, indent=2)


def score(d):
    audit("freeze.json")
    audit("raw.json")
    width = json.loads(Path("fits.json").read_text())["width"]
    rows = []
    for r in pd.read_csv("arms.csv").itertuples():
        f = (d / "k562-external" if r.arm == "0_3" else Path("raw")) / r.file
        x = pd.read_table(f)
        check(
            x.Count.eq(x["Count.Exists"] + x["Count.Nascent"]).all()
            and (x[["Count.Exists", "Count.Nascent"]] >= 0).all().all()
        )
        x = x[x.Canonical].copy()
        x["gene"] = x.GeneID.str.replace(r"\.\d+$", "", regex=True)
        x = x[~x.gene.duplicated(False) & (x.Count > 0)].set_index("gene")
        p = pd.read_csv("p120.csv" if r.arm.endswith("_2") else "p180.csv", index_col=0)
        x = x.loc[x.index.intersection(p.index)]
        y = (x["Count.Nascent"] / x.Count).values
        p = p.loc[x.index]
        for name in p:
            v = p[name].values
            bad = (v < 0) | (v > 1)
            res = metrics(y, v.clip(0, 1))
            res["rmse"] = float(np.sqrt(np.mean((y - v) ** 2)))
            res["mae"] = float(np.mean(abs(y - v)))
            rows.append(
                dict(
                    gsm=r.gsm,
                    arm=r.arm,
                    model=name,
                    n=len(y),
                    mean=y.mean(),
                    invalid=bad.sum(),
                    coverage=np.mean(abs(y - v) <= width),
                    **res,
                )
            )
        p.assign(
            y=y,
            depth=x.Count,
            residual=p.full - y,
            loss_gap=(p.full - y) ** 2 - (p["last"] - y) ** 2,
            miss=abs(p.full - y) > width,
        ).to_csv(r.gsm + ".csv.gz")
    pd.DataFrame(rows).to_csv("scores.csv", index=False)


if __name__ == "__main__":
    {"freeze": freeze, "fetch": fetch, "score": score}[sys.argv[1]](
        Path(os.environ["D"])
    )
