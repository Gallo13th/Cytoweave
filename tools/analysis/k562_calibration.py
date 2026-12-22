"""Remote K562 calibration. Explicit work directory, no local raw data default."""

import argparse
import hashlib
import re
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from tools.analysis.k562_external import forecast, METHODS

ROOT = Path(__file__).resolve().parents[2]
PINS = ROOT / "docs/audit/k562-calibration-sources.tsv"
BASE = "50_120"


def fit(x, y):
    """Least squares over the triangle a >= 0, b >= 0, a+b <= 1."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if (
        x.ndim != 1
        or x.shape != y.shape
        or not x.size
        or not all(np.all((v >= 0) & (v <= 1)) for v in (x, y))
    ):
        raise ValueError("finite paired proportions required")
    if np.ptp(x) == 0:
        return float(y.mean()), 0.0
    z = 1 - x
    b = np.clip((1 - y) @ z / (z @ z), 0, 1)
    options = [(y.mean(), 0.0), (0.0, np.clip(x @ y / (x @ x), 0, 1)), (1 - b, b)]
    dx = x - x.mean()
    b = dx @ (y - y.mean()) / (dx @ dx)
    a = y.mean() - b * x.mean()
    if min(a, b) >= 0 and a + b <= 1:
        options.append((a, b))
    return min(options, key=lambda ab: np.sum((y - ab[0] - ab[1] * x) ** 2))


def bounds(y, qlo, qhi, plo, phi):
    """Sharp inverse image for one exact expected readout and a rectangular anchor set."""
    if (
        not all(np.ndim(v) == 0 and np.isfinite(v) for v in (y, qlo, qhi, plo, phi))
        or not 0 <= qlo <= qhi < plo <= phi <= 1
        or not 0 <= y <= 1
    ):
        raise ValueError("invalid probability or non-separated anchors")
    if y < qlo or y > phi:
        return None
    return max(0.0, (y - qhi) / (phi - qhi)), min(1.0, (y - qlo) / (plo - qlo))


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def verify(root, fetch=False):
    for item in pd.read_table(PINS).itertuples():
        p = root / item.file
        if not p.exists() and fetch and item.url != "local":
            tmp = p.with_suffix(".partial")
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "3",
                    "--max-time",
                    "180",
                    item.url,
                    "-o",
                    str(tmp),
                ],
                check=True,
            )
            if sha(tmp) != item.sha256:
                raise ValueError("source drift " + item.file)
            tmp.replace(p)
        if sha(p) != item.sha256:
            raise ValueError(item.file)


def inventory(root):
    samples = []
    for arm in (root / "full269").read_text().split("^SAMPLE = ")[1:]:
        gsm = arm.splitlines()[0]
        dose, hour, date = re.search(
            r"!Sample_title = NASC-seq for K562 at (\d+)uM s4U treatment (\d) h \((\d{8})_",
            arm,
        ).groups()
        (file,) = re.findall(
            r"!Sample_supplementary_file_1 = .*/(GSM[^/\n]+\.tsv.gz)", arm
        )
        if (
            not all(
                k in arm
                for k in [
                    "taxid_ch1 = 9606",
                    "genotype: WT",
                    "cell line: K562",
                    f"treatment: {dose}uM s4U",
                    f"time: {hour} h",
                ]
            )
            or not file.startswith(gsm + "_")
            or f"_{dose}uM_{hour}h_{date}" not in file
        ):
            raise ValueError(gsm)
        samples.append(
            dict(
                gsm=gsm,
                day=date,
                file=file,
                group=dose + "_" + str(int(hour) * 60),
                use=dose != "500",
            )
        )
    s = pd.DataFrame(samples)
    if s.gsm.duplicated().any() or s.group.value_counts().to_dict() != {
        "0_180": 39,
        "50_120": 10,
        "100_120": 10,
        "200_120": 12,
        "50_180": 38,
        "100_180": 12,
        "200_180": 9,
        "500_120": 13,
    }:
        raise ValueError("cohort drift")
    return s


def collect(root):
    samples = inventory(root)
    ref = None
    totals = {}
    for i, row in samples[samples.use].iterrows():
        x = pd.read_table(
            root / row.file,
            usecols=[
                "TranscriptID",
                "GeneID",
                "Canonical",
                "Count",
                "Count.Nascent",
                "Count.Exists",
            ],
        )
        if (
            not x.Count.eq(x["Count.Nascent"] + x["Count.Exists"]).all()
            or (x[["Count.Nascent", "Count.Exists"]] < 0).any().any()
        ):
            raise ValueError(row.file)
        x = x[x.Canonical].copy()
        x["gene"] = x.GeneID.str.replace(r"\.\d+$", "", regex=True)
        x = (
            x[x.gene.str.fullmatch("ENSG[0-9]{11}") & ~x.gene.duplicated(False)]
            .set_index("gene")
            .sort_index()
        )
        if ref is None:
            ref = x.TranscriptID
        if not x.TranscriptID.equals(ref):
            raise ValueError("transcripts changed")
        v = x[["Count.Nascent", "Count"]].rename(
            columns={"Count.Nascent": "new", "Count": "depth"}
        )
        totals[row.group] = totals.get(row.group, 0) + v
        samples.loc[i, ["new", "depth"]] = v.sum().values
    check = pd.read_table(root / "reads.tsv", index_col="gene")
    for group, pre in [(BASE, ""), ("0_180", "control_")]:
        for col in ["new", "depth"]:
            np.testing.assert_array_equal(
                totals[group][col], check.loc[ref.index, pre + col]
            )
    return samples, totals


def karolinska(root):
    new, old, total = [
        pd.read_csv(root / f"GSE128273_exp1_{k}counts.csv.gz", index_col=0)
        for k in ("new", "old", "read")
    ]
    for a in (new, old, total):
        if (
            not a.index.equals(new.index)
            or not a.columns.equals(new.columns)
            or a.index.has_duplicates
            or a.columns.has_duplicates
        ):
            raise ValueError("exp1 alignment")
    keep = new.index.str.fullmatch("ENSG[0-9]{11}")
    counts = {}
    rows = []
    for key, tag in [("KI_60", "60min4sU"), ("KI_control", "unlabelled")]:
        cols = [k for k in new if k.endswith("_exp1_K562_" + tag)]
        n, o, t = [a.loc[keep, cols] for a in (new, old, total)]
        both = n.notna() & o.notna()
        d = n + o
        if not cols or (n < 0).any().any() or (o < 0).any().any():
            raise ValueError(tag)
        v = pd.DataFrame(
            dict(
                new=n.where(both).sum(axis=1, min_count=1),
                depth=d.sum(axis=1, min_count=1),
            )
        )
        v.index.name = "gene"
        counts[key] = v
        for c in cols:
            rows.append(
                dict(
                    group=key,
                    cell=c,
                    new=n[c].where(both[c]).sum(),
                    depth=d[c].sum(),
                    paired=both[c].sum(),
                    read=t[c].sum(),
                    diff=((d[c] - t[c]).abs() > 1e-5).sum(),
                )
            )
    return pd.DataFrame(rows), counts


def predictions(root, end):
    times = [15, 30] if end == 60 else [15, 30, 60]
    keys = ["f" + str(t) for t in times]
    a = pd.read_table(root / "pulse.tsv", usecols=["gene", "compartment", "rep", *keys])
    a = a[
        (a.compartment == "total")
        & a[keys].ge(0).all(axis=1)
        & a[keys].lt(1).all(axis=1)
    ]
    x = a[["gene", "rep"]].assign(**forecast(times, a[keys], end))
    if end == 120:
        lock = pd.read_table(root / "frozen.tsv")
        assert len(lock) == len(x)
        j = x.merge(lock, on=["gene", "rep"], validate="1:1")
        assert len(j) == len(x)
        for k in METHODS:
            np.testing.assert_allclose(j[k + "_x"], j[k + "_y"], atol=1e-10)
    return x.groupby("gene")[METHODS].mean()


def panel(counts, source, targets):
    a = source.join(counts, how="inner", validate="1:1")
    a = a[a.depth > 0].copy()
    a["target"] = a.new / a.depth
    a["fold"] = np.where(a.index.isin(targets), -1, a.index.str[-1].astype(int) % 5)
    return a


def maps(data):
    params = []
    for f in range(-1, 5):
        train = data[(data.fold >= 0) & (data.fold != f)]
        for k in ["mean", *METHODS]:
            a, b = (
                (train.target.mean(), 0.0)
                if k == "mean"
                else fit(train[k], train.target)
            )
            params.append(dict(fold=f, method=k, a=a, b=b, train=len(train)))
    return pd.DataFrame(params)


def apply_map(data, params):
    out = data[["fold", "depth", "target"]].copy()
    for k in ["mean", *METHODS]:
        p = params[params.method == k].set_index("fold")
        out[k] = data.fold.map(p.a)
        if k != "mean":
            out[k] += data[k] * data.fold.map(p.b)
    if out.isna().any().any():
        raise ValueError("missing fold")
    return out


def evaluate(panels):
    common = set.intersection(
        *(set(z.index) for k, z in panels.items() if k != "KI_60")
    )
    frozen = maps(panels[BASE])
    scores = []
    cases = []
    params = []
    for group, z in panels.items():
        local = maps(z)
        params.append(local.assign(group=group))
        for mode, table in [
            ("raw", z.drop(columns="new")),
            ("frozen", apply_map(z, frozen)),
            ("local", apply_map(z, local)),
        ]:
            cases.append(table.reset_index().assign(group=group, mode=mode))
            splits = {
                "all": table,
                "pathway": table[table.fold == -1],
                "d100": table[table.depth >= 100],
            }
            if group != "KI_60":
                splits["common"] = table[table.index.isin(common)]
            for subset, a in splits.items():
                for k in METHODS + (["mean"] if mode != "raw" else []):
                    e = a[k] - a.target
                    scores.append(
                        dict(
                            group=group,
                            mode=mode,
                            panel=subset,
                            method=k,
                            genes=len(a),
                            rmse=np.sqrt((e**2).mean()),
                            mae=e.abs().mean(),
                            bias=e.mean(),
                            rho=(
                                spearmanr(a[k], a.target)[0]
                                if a[k].nunique() > 1
                                else np.nan
                            ),
                            wins_last=int(
                                ((a["last"] - a.target) ** 2 - e**2 > 1e-12).sum()
                            ),
                        )
                    )
    return (
        pd.DataFrame(scores),
        pd.concat(cases, ignore_index=True),
        pd.concat(params, ignore_index=True),
    )


def analyze(root):
    inp = root / "input"
    verify(inp)
    samples, counts = collect(inp)
    ki, extra = karolinska(inp)
    counts.update(extra)
    targets = set(pd.read_table(inp / "members.tsv").gene.dropna())
    assert len(targets) == 67
    pred = {end: predictions(inp, end) for end in [60, 120, 180]}
    panels = {
        k: panel(z, pred[int(k.split("_")[1])], targets)
        for k, z in counts.items()
        if k not in ("0_180", "KI_control")
    }
    scores, cases, params = evaluate(panels)
    groups = (
        pd.concat(
            [
                samples[samples.use][["group", "new", "depth"]],
                ki[["group", "new", "depth"]],
            ]
        )
        .groupby("group")
        .agg(
            cells=("depth", "size"),
            positive=("depth", lambda x: (x > 0).sum()),
            new=("new", "sum"),
            depth=("depth", "sum"),
        )
        .reset_index()
    )
    groups["ratio"] = groups.new / groups.depth
    out = root / "output"
    out.mkdir(exist_ok=True)
    for name, frame in dict(
        scores=scores,
        cases=cases,
        params=params,
        groups=groups,
        samples=samples,
        ki=ki,
        counts=pd.concat(counts, names=["group", "gene"]).reset_index(),
    ).items():
        frame.to_csv(out / (name + ".tsv"), sep="\t", index=False)
    print(groups.to_string(index=False))
    print(
        scores.query("panel=='all'")
        .pivot(index=["group", "mode"], columns="method", values="rmse")
        .round(4)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("--fetch", action="store_true")
    args = cli.parse_args()
    if args.fetch:
        verify(args.work / "input", True)
    analyze(args.work)
