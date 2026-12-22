"""Locked RNA forecasts and separate cross-assay readout diagnostics."""

import argparse, hashlib, re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "local-data/k562-external"
K = D.parent / "k562-kinetics"
DOC = ROOT / "docs/audit"
LOCK = DOC / "k562-external.sha256"
PINS = DOC / "k562-external-sources.tsv"
METHODS = ["last", "average", "affine", "zero", "offset"]


def forecast(times, y, end):
    t = np.asarray(times, float)
    a = np.asarray(y, float)
    if (
        t.ndim != 1
        or len(t) not in (2, 3)
        or not np.isfinite(t).all()
        or t[0] <= 0
        or np.any(np.diff(t) <= 0)
        or np.ndim(end)
        or not np.isfinite(end)
        or end <= t[-1]
    ):
        raise ValueError("invalid time grid")
    if (
        a.ndim != 2
        or not len(a)
        or a.shape[1] != len(t)
        or not np.isfinite(a).all()
        or np.any((a < 0) | (a >= 1))
    ):
        raise ValueError("invalid early observations")

    def nnls_line(v):
        x = t - t.mean()
        k = np.maximum(0, v @ x / (x @ x))
        b = v.mean(axis=1) - k * t.mean()
        k = np.where(b < 0, v @ t / (t @ t), k)
        return np.maximum(0, b) + end * k

    z = -np.log1p(-a)
    return dict(
        last=a[:, -1].copy(),
        average=a.mean(axis=1),
        affine=np.minimum(1, nnls_line(a)),
        zero=-np.expm1(-(z @ t) * end / (t @ t)),
        offset=-np.expm1(-nnls_line(z)),
    )


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def predict():
    D.mkdir(exist_ok=True, parents=True)
    for line in LOCK.read_text().splitlines():
        sha, path = line.split("  ")
        if digest(ROOT / path) != sha:
            raise ValueError("frozen input changed: " + path)
    keys = ["f15", "f30", "f60"]
    a = pd.read_table(
        K / "pulse.tsv", usecols=["gene", "symbol", "compartment", "rep", *keys]
    )
    a = a[
        (a.compartment == "total")
        & (a[keys] >= 0).all(axis=1)
        & (a[keys] < 1).all(axis=1)
    ].copy()
    if a.duplicated(["gene", "rep"]).any():
        raise ValueError("duplicate")
    a = a.assign(**forecast([15, 30, 60], a[keys], 120)).sort_values(["gene", "rep"])
    a.to_csv(D / "frozen.tsv", sep="\t", index=False, float_format="%.12g")
    return a


def verify(fetch=False):
    for row in pd.read_table(PINS).itertuples():
        path = D / row.file
        if fetch and not path.exists() and row.url != "local":
            import requests

            r = requests.get(row.url, timeout=120)
            r.raise_for_status()
            if hashlib.sha256(r.content).hexdigest() != row.sha256:
                raise ValueError("download drift " + row.file)
            path.write_bytes(r.content)
        if digest(path) != row.sha256:
            raise ValueError(row.file)

    def biosamples(path):
        return set(re.findall(r"BioSample: .*/(SAMN\d+)", path.read_text()))

    sets = [biosamples(p) for p in [K / "geo207", D / "full269", D / "full229"]]
    if list(map(len, sets)) != [160, 143, 13] or len(set.union(*sets)) != 316:
        raise ValueError("sample overlap or missing")


def nasc():
    cells = []
    totals = {}
    metadata = (D / "full269").read_text().split("^SAMPLE = ")[1:]
    ref = None
    for arm in metadata:
        gsm = arm.splitlines()[0]
        if not re.search(
            "!Sample_title = NASC-seq for K562 at (50uM s4U treatment 2 h|0uM s4U treatment 3 h) ",
            arm,
        ):
            continue
        treatment = "50uM" if "at 50uM" in arm else "0uM"
        group = "label" if treatment == "50uM" else "control"
        time = 2 if group == "label" else 3
        if not all(
            s in arm
            for s in [
                "taxid_ch1 = 9606",
                "genotype: WT",
                "cell line: K562",
                f"treatment: {treatment} s4U",
                f"time: {time} h",
            ]
        ):
            raise ValueError(gsm)
        (path,) = re.findall(
            r"!Sample_supplementary_file_1 = .*/(GSM[^/\n]+\.tsv.gz)", arm
        )
        if not path.startswith(gsm + "_") or f"_{treatment}_{time}h_" not in path:
            raise ValueError(path)
        a = pd.read_table(
            D / path,
            usecols=[
                "TranscriptID",
                "GeneID",
                "GeneName",
                "Canonical",
                "Count",
                "Count.Nascent",
                "Count.Exists",
            ],
        )
        if (
            not a.Count.eq(a["Count.Nascent"] + a["Count.Exists"]).all()
            or (a[["Count.Nascent", "Count.Exists"]] < 0).any().any()
        ):
            raise ValueError(path)
        a = a[a.Canonical].copy()
        a["gene"] = a.GeneID.str.replace(r"\.\d+$", "", regex=True)
        a = (
            a[a.gene.str.fullmatch("ENSG[0-9]{11}") & ~a.gene.duplicated(False)]
            .set_index("gene")
            .sort_index()
        )
        if ref is None:
            ref = a[["GeneName", "TranscriptID"]]
        if not ref.equals(a[["GeneName", "TranscriptID"]]):
            raise ValueError("transcript drift")
        counts = a[["Count.Nascent", "Count"]].rename(
            columns={"Count.Nascent": "new", "Count": "depth"}
        )
        cells.append(
            dict(
                gsm=gsm,
                group=group,
                file=path,
                new=counts.new.sum(),
                depth=counts.depth.sum(),
                detected=(counts.depth > 0).sum(),
            )
        )
        totals[group] = totals.get(group, 0) + counts
    samples = pd.DataFrame(cells)
    if (
        samples.group.value_counts().to_dict() != {"label": 10, "control": 39}
        or samples.gsm.duplicated().any()
    ):
        raise ValueError("incomplete cohort")
    return (
        samples,
        ref.join(totals["label"])
        .join(totals["control"].add_prefix("control_"))
        .reset_index(),
    )


def chase():
    def counts(tag):
        (file,) = D.glob("GSE229304*ReadCounts_" + tag + ".tsv.gz")
        return pd.read_table(file, index_col=0)

    n, d = counts("Nascent"), counts("Total")
    if (
        not n.index.is_unique
        or not n.index.equals(d.index)
        or not n.columns.equals(d.columns)
        or not ((n >= 0) & (n <= d)).all().all()
    ):
        raise ValueError("invalid counts")
    groups = []
    for rep in (1, 2):
        z = pd.DataFrame(dict(gene=n.index, rep=rep))
        for h in (0, 1, 2, 4, 8, 12):
            k = f"SLAM-K562-S2-T-{h}-{rep}"
            z[f"d{h}"] = d[k].to_numpy()
            z[f"n{h}"] = n[k].to_numpy()
            z[f"y{h}"] = 1 - z[f"n{h}"] / z[f"d{h}"].replace(0, np.nan)
        groups.append(z)
    return pd.concat(groups, ignore_index=True)


def nano():
    import io, gzip, tarfile

    data = []
    with tarfile.open(D / "nano.tar") as archive:
        for member in archive:
            m = re.fullmatch(
                r"GSM\d+_K562_tot-(0|15|30|60|120)-r([12])\.RCC.gz", member.name
            )
            if not m:
                continue
            t, r = map(int, m.groups())
            raw = (
                gzip.decompress(archive.extractfile(member).read())
                .decode()
                .split("<Code_Summary>")[1]
                .split("</Code_Summary>")[0]
            )
            a = pd.read_csv(io.StringIO(raw.strip()))
            a = a[a.CodeClass == "Endogenous"].set_index("Name").Count
            data.append(
                a.rename(t)
                .to_frame()
                .assign(rep=r)
                .set_index("rep", append=True)
                .rename_axis(["gene", "rep"])
            )
    if len(data) != 10:
        raise ValueError("missing RCC")
    z = pd.concat(data).groupby(level=[0, 1]).sum(min_count=1)
    if z.isna().any().any():
        raise ValueError("missing counts")
    for t in [15, 30, 60, 120]:
        spike = z.loc["ERCC-00048"]
        z[f"raw{t}"] = 1 - z[t] / z[0] * z.index.get_level_values("rep").map(
            spike[0] / spike[t]
        )
        z[f"y{t}"] = z[f"raw{t}"].clip(lower=0)
    z = z.reset_index()
    z["include"] = ~z.gene.isin(["ERCC-00048", "JUN", "SHOX2", "MALAT1", "mt-co1"])
    return z


def series_cases(a, times, end, task):
    y = a[[f"y{t}" for t in times]]
    valid = (y.ge(0) & y.lt(1)).all(axis=1)
    z = a.loc[valid, ["gene", "rep"]].copy()
    z = z.assign(**forecast(times, y.loc[valid], end))
    z["target"] = a.loc[valid, f"y{end}"]
    z["depth"] = (
        a.loc[valid, [f"d{h}" for h in [*times, end]]].min(axis=1)
        if "d1" in a
        else np.nan
    )
    return z.assign(task=task).dropna(subset=["target"])


def score(cases, targets):
    result = []
    if (
        cases.duplicated(["task", "gene", "rep"]).any()
        or not cases[["target", *METHODS]].apply(lambda s: s.between(0, 1)).all().all()
    ):
        raise ValueError("invalid scoring panel")
    for task, v in cases.groupby("task"):
        panels = {"all": v}
        if task != "nano":
            panels.update(
                pathway=v[v.gene.isin(targets)],
                d20=v[v.depth >= 20],
                d100=v[v.depth >= 100],
            )
        for panel, a in panels.items():
            if a.empty:
                continue
            e = a[METHODS].sub(a.target, axis=0)
            mse = (e**2).groupby(a.gene).mean()
            mae = e.abs().groupby(a.gene).mean()
            means = a.groupby("gene")[[*METHODS, "target"]].mean()
            for k in METHODS:
                gain = mse["last"] - mse[k]
                result.append(
                    dict(
                        task=task,
                        panel=panel,
                        method=k,
                        genes=len(mse),
                        rows=len(a),
                        rmse=np.sqrt(mse[k].mean()),
                        mae=mae[k].mean(),
                        bias=(means[k] - means.target).mean(),
                        rho=spearmanr(means[k], means.target)[0],
                        wins=(gain > 1e-12).sum(),
                        losses=(gain < -1e-12).sum(),
                    )
                )
    return pd.DataFrame(result)


def run(fetch=False):
    predict()
    if (
        digest(D / "frozen.tsv")
        != (DOC / "k562-external-predictions.sha256").read_text().split()[0]
    ):
        raise ValueError("prediction drift")
    verify(fetch)
    a = pd.read_table(D / "frozen.tsv")
    samples, reads = nasc()
    external = a.merge(reads[["gene", "new", "depth"]], on="gene", validate="m:1")
    external = external[external.depth > 0].copy()
    external["target"] = external.new / external.depth
    obs = pd.read_table(
        K / "pulse.tsv", usecols=["gene", "rep", "compartment", "f120"]
    ).query("compartment=='total'")
    matched = external.merge(obs, on=["gene", "rep"], validate="1:1").dropna(
        subset="f120"
    )
    wash = chase()
    alt = nano()
    items = [
        external.assign(task="nasc120"),
        matched.assign(task="nasc_matched"),
        matched.assign(task="source_matched", target=matched.f120),
        series_cases(alt[alt.include], [15, 30, 60], 120, "nano"),
        *[series_cases(wash, [1, 2, 4], h, "chase" + str(h)) for h in [8, 12]],
    ]
    cases = pd.concat(
        [z[["task", "gene", "rep", "target", "depth", *METHODS]] for z in items],
        ignore_index=True,
    )
    targets = set(pd.read_table(D.parent / "k562-evidence/members.tsv").gene.dropna())
    scores = score(cases, targets)
    gain = cases[["task", "gene", "rep"]].copy()
    for k in ["last", "zero", "offset"]:
        gain[k] = (cases[k] - cases.target) ** 2
    gain = gain.groupby(["task", "gene"], as_index=False).mean().drop(columns="rep")
    gain["gain"] = gain["last"] - gain.offset
    for name, table in dict(
        samples=samples,
        reads=reads,
        wash=wash,
        nano=alt,
        cases=cases,
        scores=scores,
        gains=gain,
    ).items():
        table.to_csv(D / (name + ".tsv"), index=False, sep="\t")
    print(scores.query("panel=='all'").round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--predict-only", action="store_true")
    args = parser.parse_args()
    if args.predict_only:
        predict()
    else:
        run(args.fetch)
