"""K562 third-study replication and whole-cell RNA pulse forecast."""

import argparse, gzip, hashlib, io, json, re, sqlite3, tarfile
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from cytoweave.evidence import publication_status

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "local-data/k562-kinetics"
BASE = D.parent / "k562-evidence"
PINS = ROOT / "docs/math/k562-kinetics-sources.tsv"
TIMES = np.array([15, 30, 60])
GLY = "glycolysis"


def check_sources(fetch=False):
    D.mkdir(parents=True, exist_ok=True)
    sources = pd.read_table(PINS, dtype={"pmid": str})
    records = []
    for item in sources.itertuples():
        path = D / item.file
        if not path.exists() and item.url != "local" and fetch:
            import requests

            tmp = path.with_suffix(".partial")
            with (
                requests.get(item.url, timeout=150, stream=True) as r,
                tmp.open("wb") as f,
            ):
                r.raise_for_status()
                for chunk in r.iter_content(2**20):
                    f.write(chunk)
        else:
            tmp = path
        with tmp.open("rb") as f:
            if (
                hashlib.file_digest(f, "sha256").hexdigest() != item.sha256
                or tmp.stat().st_size != item.bytes
            ):
                raise ValueError(f"source drift: {tmp}")
        if tmp != path:
            tmp.replace(path)
        if path.suffix == ".json":
            (record,) = json.loads(path.read_text())["resultList"]["result"]
            if (
                record["id"] != item.pmid
                or publication_status(record) != "no_flag_found"
            ):
                raise ValueError(f"review publication {item.pmid}")
            records.append(
                dict(
                    pmid=item.pmid,
                    title=record["title"],
                    doi=record.get("doi"),
                    status=publication_status(record),
                )
            )
    if set(sources.pmid) - {"previous"} != {q["pmid"] for q in records}:
        raise ValueError("unscreened source")
    return pd.DataFrame(records)


def rho(a, b):
    ra, rb = rankdata(a), rankdata(b)
    if np.ptp(ra) == 0 or np.ptp(rb) == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def rank_check(x, y, *, loo=True):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError("expected equal-length vectors")
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 4:
        raise ValueError("need four finite pairs")
    vals = [rho(np.delete(x, i), np.delete(y, i)) for i in range(len(x))] if loo else []
    good = [v for v in vals if np.isfinite(v)]
    return dict(
        n=len(x),
        rho=rho(x, y),
        loo_min=min(good, default=np.nan),
        loo_max=max(good, default=np.nan),
    )


def controls():
    meta = (D / "geo230").read_text()
    rows = []
    for arm in meta.split("^SAMPLE = ")[1:]:
        title = re.search(r"!Sample_title = (.*)", arm)[1]
        if not title.startswith("sgGal4 arm"):
            continue
        if "!Sample_taxid_ch1 = 9606" not in arm or "K562" not in arm:
            raise ValueError(title)
        rows.append(dict(gsm=arm.splitlines()[0], title=title))
    if len(rows) != 12:
        raise ValueError("unverified controls")
    cols = {}
    for layer, tag in [("RNA", "RNA"), ("RP", "RPF")]:
        a = pd.read_csv(D / f"GSE230029_{layer}_counts.csv.gz", sep=";", index_col=0)
        a.index = a.index.str.replace(r"\.\d+$", "", regex=True)
        a = a[a.index.str.fullmatch(r"ENSG\d{11}") & ~a.index.duplicated(False)]
        for day in [0, 3, 14]:
            for rep in [1, 2]:
                (key,) = [
                    c for c in a if c.startswith(f"sgGal4_{layer}_rep{rep}_d{day}_")
                ]
                if not np.isfinite(a[key]).all() or (a[key] < 0).any():
                    raise ValueError(key)
                cols[f"C{day}_{tag}{rep}"] = a[key]
    c = pd.DataFrame(cols)
    for day in [0, 3, 14]:
        for tag in ["RNA", "RPF"]:
            k = f"C{day}_{tag}"
            c[k] = c[[k + "1", k + "2"]].mean(axis=1, skipna=False)
    return c, pd.DataFrame(rows)


def panel(d):
    comparisons = []
    for day in [0, 3, 14]:
        sources = ["A", "B", f"C{day}"]
        keys = [s + "_" + t for s in sources for t in ("RNA", "RPF")]
        common = (d[keys] > 0).all(axis=1)
        strict = (d[[k + i for k in keys for i in "12"]] > 0).all(axis=1)
        for a, b in combinations(sources, 2):
            pair = (d[[s + "_" + t for s in (a, b) for t in ("RNA", "RPF")]] > 0).all(
                axis=1
            )
            for label, keep in [
                ("common", common),
                ("pair", pair),
                ("strict", strict),
                ("global", common),
            ]:
                z = d[keep] if label == "global" else d[keep & d[GLY]]
                for tag in ["RNA", "RPF", "ratio"]:

                    def vals(s):
                        if tag == "ratio":
                            return z[s + "_RPF"] / z[s + "_RNA"]
                        return z[s + "_" + tag]

                    comparisons.append(
                        dict(
                            day=day,
                            panel=label,
                            pair=a + "-" + b,
                            feature=tag,
                            **rank_check(vals(a), vals(b), loo=label != "global"),
                        )
                    )
    return pd.DataFrame(comparisons)


def protein(d):
    paths = ["A", "B", "C0"]
    keep = (d[[s + "_" + t for s in paths for t in ("RNA", "RPF")]] > 0).all(
        axis=1
    ) & d.protein_intensity.notna()
    u = d[keep]
    train = ~u[GLY]
    q = u[~train][["gene", "symbol", "protein_intensity"]].copy()
    y = u.loc[train, "protein_intensity"].values
    q["mean"] = y.mean()
    for s in paths:
        for tag in ["RNA", "RPF", "both"]:
            keys = [s + "_" + t for t in (["RNA", "RPF"] if tag == "both" else [tag])]
            x = np.column_stack((np.ones(len(u)), np.log(u[keys])))
            q[s + "_" + tag] = x[~train] @ np.linalg.lstsq(x[train], y, rcond=None)[0]
    scores = []
    for k in q.columns[3:]:
        e = q[k] - q.protein_intensity
        scores.append(
            dict(
                model=k,
                train=len(y),
                test=len(q),
                rmse=np.sqrt((e**2).mean()),
                mae=e.abs().mean(),
            )
        )
    return q, pd.DataFrame(scores)


def input_pulse():
    meta = (D / "geo207").read_text()
    times = [0, *TIMES, 120]
    tables = []
    with (
        gzip.open(D / "pulse.tar.gz") as gz,
        tarfile.open(fileobj=gz, mode="r|gz") as tar,
    ):
        for member in tar:
            match = re.fullmatch(
                r"processed_data_files/K562_(chromatin|cytoplasm|nuclear|polysome|total)_WT_rep([12]).tsv",
                member.name,
            )
            if not match:
                continue
            compartment, i = match.groups()
            rep = int(i)
            if [
                int(t)
                for t in re.findall(
                    f"!Sample_title = K562_{compartment}_WT_([0-9]+)min_rep{i}", meta
                )
            ] != times:
                raise ValueError(member.name)
            a = pd.read_table(io.BytesIO(tar.extractfile(member).read()))
            prefix = "TU"[rep - 1]
            rename = {
                prefix + str(n + 1) + " Mean": f"f{t}" for n, t in enumerate(times)
            }
            z = a[["Gene", "Symbol", *rename]].rename(
                columns={"Gene": "gene", "Symbol": "symbol", **rename}
            )
            if (
                z.gene.duplicated().any()
                or ((z[list(rename.values())] < 0) | (z[list(rename.values())] > 1))
                .any()
                .any()
            ):
                raise ValueError("bad pulse")
            tables.append(z.assign(rep=rep, compartment=compartment))
    if len(tables) != 10:
        raise ValueError("missing K562 fraction")
    return pd.concat(tables, ignore_index=True)


def fit_early(fractions):
    f = np.asarray(fractions, float)
    if (
        f.ndim != 2
        or f.shape[1] != 3
        or not np.isfinite(f).all()
        or (f < 0).any()
        or (f >= 1).any()
    ):
        raise ValueError("requires three fractions in [0,1)")
    return -np.log1p(-f) @ TIMES / (TIMES @ TIMES)


def forecast(pulse, targets):
    cases = []
    for rep in [1, 2]:
        early = ["f15", "f30", "f60"]
        a = (
            pulse[(pulse.compartment == "total") & (pulse.rep == rep)]
            .dropna(subset=early)
            .copy()
        )
        a = a[(a[early] < 1).all(axis=1)]
        a["rate"] = fit_early(a[early])
        common = a.loc[~a.gene.isin(targets), "rate"].mean()
        if not np.isfinite(common):
            raise ValueError("empty background")
        z = a[a.gene.isin(targets)].copy()
        z["persistence"] = z.f60
        z["linear"] = np.minimum(1, 2 * z.f60)
        z["pooled"] = -np.expm1(-120 * common)
        z["first_order"] = -np.expm1(-120 * z.rate)
        z[["late", "offset"]] = diagnostic(z)
        cases.append(z.drop(columns="f120"))
    q = pd.concat(cases, ignore_index=True)
    rows = []
    for which in ["same", "other"]:
        test = pulse[pulse.compartment == "total"][["gene", "rep", "f120"]].copy()
        if which == "other":
            test["rep"] = 3 - test.rep
        rows.append(
            q.merge(test, on=["gene", "rep"], validate="1:1")
            .dropna(subset=["f120"])
            .assign(target=which)
        )
    out = pd.concat(rows, ignore_index=True)
    result = []
    for which, v in out.groupby("target"):
        for k in ["persistence", "linear", "pooled", "first_order", "late", "offset"]:
            e = v[k] - v.f120
            mse = (e**2).groupby(v.gene).mean()
            result.append(
                dict(
                    target=which,
                    method=k,
                    genes=len(mse),
                    rows=len(v),
                    rmse=np.sqrt(mse.mean()),
                    mae=e.abs().groupby(v.gene).mean().mean(),
                )
            )
    return out, pd.DataFrame(result)


def published_rates():
    cols = (
        ["Gene", "Symbol", "Cluster", "PUND"]
        + [
            "half_life_" + k + ".Mean"
            for k in ("chr", "nuc", "cyto", "poly_entry", "whole_cell")
        ]
        + [
            "half_life_whole_cell." + s
            for s in ("MAP", "0.025.quantile", "0.975.quantile")
        ]
        + ["k_whole_cell.Mean"]
    )
    tabs = pd.read_excel(
        D / "GSE207924_Table_S1.xlsx",
        sheet_name=["K562_rates_rep1", "K562_rates_rep2"],
        usecols=cols,
    )
    out = []
    for name, a in tabs.items():
        if a.Gene.duplicated().any() or a.Gene.isna().any():
            raise ValueError(name)
        out.append(
            a.rename(columns={"Gene": "gene", "Symbol": "symbol"}).assign(
                rep=int(name[-1])
            )
        )
    return pd.concat(out, ignore_index=True)


def hypoxia(d):
    a = pd.read_excel(
        D / "40170_2019_206_MOESM9_ESM.xlsx",
        sheet_name="av K562 data exp>4",
        usecols=["Symbol", "ProbeID", "K562 norm", "K562 hyp", "fold hypoxia/normoxia"],
    )
    a["log2_delta"] = a["K562 hyp"] - a["K562 norm"]
    if not np.allclose(2**a.log2_delta, a["fold hypoxia/normoxia"]):
        raise ValueError("reported fold")
    single = d[d.symbol.notna() & ~d.symbol.duplicated(False)].set_index("symbol")
    a["gene"] = a.Symbol.where(~a.Symbol.duplicated(False)).map(single.gene)
    a["reason"] = np.select(
        [a.Symbol.isna(), a.Symbol.duplicated(False), a.gene.isna()],
        ["missing_symbol", "multiple_probes", "unresolved"],
        default="unique_symbol",
    )
    return a


def tracer():
    # Table S1, page 2, validated against a pinned PDF.
    import subprocess

    page = subprocess.check_output(
        [
            "pdftotext",
            "-f",
            "2",
            "-l",
            "2",
            "-layout",
            str(D / "CPLU-81-453-s001.pdf"),
            "-",
        ],
        text=True,
    )
    rows = []
    for group in ["[3-13C]Glutamine", "[1,2-13C]glucose", "[1-13C]glucose"]:
        block = page.split(group)[1].split("[")[0]
        (line,) = [l for l in block.splitlines() if l.startswith("Lactate ")]
        *positions, left, right = line.split()[1:]
        for pos, control, treated in zip(
            positions, left.split(","), right.split(","), strict=True
        ):
            rows.append(
                dict(
                    tracer=group,
                    position=pos,
                    control_pct=int(control),
                    bez_mpa_pct=int(treated),
                    delta_pp=int(treated) - int(control),
                )
            )
    return pd.DataFrame(rows)


def diagnostic(a):
    """Exploratory nonnegative log-slope and intercept fits."""
    x = a[["f15", "f30", "f60"]].to_numpy(float)
    origin_slope = fit_early(x)
    y = -np.log1p(-x)
    late = -np.expm1(-y[:, 2] - 2 * np.maximum(0, y[:, 2] - y[:, 1]))
    t = TIMES - TIMES.mean()
    k = np.maximum(0, (y @ t) / (t @ t))
    b = y.mean(axis=1) - k * TIMES.mean()
    # For nonnegative y, the other boundary solution has b=0.
    k = np.where(b < 0, origin_slope, k)
    return pd.DataFrame(
        {"late": late, "offset": -np.expm1(-np.maximum(b, 0) - 120 * k)}, index=a.index
    )


def losses(cases):
    v = cases.copy()
    v["bias"] = v.first_order - v.f120
    v["observed_change"] = v.f120 - v.f60
    v["extrapolated_change"] = v.first_order - v.f60
    for method in ["first_order", "offset", "late"]:
        v[method + "_gain"] = (v.f60 - v.f120) ** 2 - (v[method] - v.f120) ** 2
    v["decreasing"] = v.observed_change < 0
    return v.groupby(["target", "gene", "symbol"], as_index=False, dropna=False).agg(
        **{
            k: (k, "mean")
            for k in [
                "bias",
                "observed_change",
                "extrapolated_change",
                "first_order_gain",
                "offset_gain",
                "late_gain",
            ]
        },
        decreasing=("decreasing", "sum"),
        reps=("rep", "size"),
    )


def extended(pulse, targets, cases):
    """Freeze diagnostics on non-pathway genes. Never score their pooled estimate."""
    non = set(pulse.gene) - targets
    out, _ = forecast(pulse, non)
    v = pd.concat(
        [cases.assign(panel="pathway"), out.assign(panel="outside")], ignore_index=True
    ).drop(columns="pooled")
    f = v[["f15", "f30", "f60"]].to_numpy()
    v["average"] = f.mean(axis=1)
    t = TIMES - TIMES.mean()
    k = np.maximum(0, (f @ t) / (t @ t))
    b = f.mean(axis=1) - k * TIMES.mean()
    k = np.where(b < 0, (f @ TIMES) / (TIMES @ TIMES), k)
    v["affine"] = np.minimum(1, np.maximum(0, b) + 120 * k)
    v["background"] = np.select(
        [v.f0.isna(), v.f0 >= 0.05], ["missing", "high"], default="low"
    )
    methods = [
        "persistence",
        "linear",
        "first_order",
        "late",
        "offset",
        "average",
        "affine",
    ]
    scores = []
    for (panel, target), q in v.groupby(["panel", "target"]):
        for level, z in [("all", q), *q.groupby("background")]:
            err = z[methods].sub(z.f120, axis=0)
            mse = (err**2).groupby(z.gene).mean()
            mae = err.abs().groupby(z.gene).mean()
            for method in methods:
                gain = mse.persistence - mse[method]
                scores.append(
                    dict(
                        panel=panel,
                        target=target,
                        background=level,
                        method=method,
                        genes=len(mse),
                        rows=len(z),
                        rmse=np.sqrt(mse[method].mean()),
                        mae=mae[method].mean(),
                        bias=err[method].groupby(z.gene).mean().mean(),
                        wins=(gain > 1e-14).sum(),
                        losses=(gain < -1e-14).sum(),
                        mse_gain=gain.mean(),
                        worst_loo_gain=(
                            (gain.sum() - gain.max()) / (len(gain) - 1)
                            if len(gain) > 1
                            else np.nan
                        ),
                    )
                )
    pair = (
        v[v.target == "same"]
        .pivot(index=["panel", "gene"], columns="rep", values="f120")
        .dropna()
    )
    diff = (pair[1] - pair[2]).rename("difference").reset_index()
    return v, pd.DataFrame(scores), diff


def calibrated(additional):
    """Allow train-gene outcomes, hold both replicates out by gene."""
    z = additional[additional.target == "same"].copy()
    z["fold"] = np.where(z.panel == "pathway", -1, z.gene.str[-1].astype(int) % 5)
    z["weight"] = 1 / z.groupby("gene").gene.transform("size")
    for fold in z.fold.unique():
        train = (z.fold >= 0) & (z.fold != fold)
        test = z.fold == fold
        if not train.any():
            raise ValueError("no training genes")
        w = np.sqrt(z.loc[train, "weight"].to_numpy())
        for method, keys in [
            ("mean120", []),
            ("early_ols", ["f15", "f30", "f60"]),
            ("augmented", ["f15", "f30", "f60", "offset"]),
        ]:
            x = np.column_stack([np.ones(len(z)), z[keys].to_numpy()])
            beta = np.linalg.lstsq(
                x[train] * w[:, None], w * z.loc[train, "f120"].to_numpy(), rcond=None
            )[0]
            z.loc[test, method] = np.clip(x[test] @ beta, 0, 1)
    result = []
    for name, a in z.groupby("panel"):
        for key in ["mean120", "early_ols", "augmented", "offset"]:
            e = a[key] - a.f120
            result.append(
                dict(
                    panel=name,
                    method=key,
                    genes=a.gene.nunique(),
                    rmse=np.sqrt(np.average(e**2, weights=a.weight)),
                    mae=np.average(e.abs(), weights=a.weight),
                )
            )
    return z, pd.DataFrame(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    tables = {"papers": check_sources(parser.parse_args().fetch)}
    c, tables["controls"] = controls()
    d = pd.read_table(BASE / "genes.tsv").join(c, on="gene", validate="1:1")
    targets = set(d[d[GLY]].gene)
    if len(targets) != 67 or targets != set(
        pd.read_table(BASE / "members.tsv").gene.dropna()
    ):
        raise ValueError("pathway drift")
    tables["genes"] = d
    tables["counts_c"] = c.rename_axis("gene").reset_index()
    tables["ranks"] = panel(d)
    tables["protein_cases"], tables["protein_scores"] = protein(d)
    pulse = tables["pulse"] = input_pulse()
    tables["cases"], tables["scores"] = forecast(pulse, targets)
    tables["losses"] = losses(tables["cases"])
    tables["additional"], tables["evaluation"], tables["replicates"] = extended(
        pulse, targets, tables["cases"]
    )
    tables["calibration"], tables["calibration_scores"] = calibrated(
        tables["additional"]
    )
    hyp = tables["hypoxia"] = hypoxia(d)
    tables["lactate"] = tracer()
    rates = tables["rates"] = published_rates()
    coverage = d[d[GLY]][["gene", "symbol"]].copy()
    for key, ids in [
        ("hypoxia", hyp.gene),
        ("pulse", pulse[pulse.compartment == "total"].gene),
        ("rate", rates[rates["half_life_whole_cell.Mean"].notna()].gene),
        ("forecast", tables["cases"].gene),
        ("protein_test", tables["protein_cases"].gene),
    ]:
        coverage[key] = coverage.gene.isin(ids)
    tables["coverage"] = coverage
    with sqlite3.connect(D / "audit.sqlite") as conn:
        for name, table in tables.items():
            table.to_csv(D / (name + ".tsv"), sep="\t", index=False)
            table.to_sql(name, conn, index=False, if_exists="replace")
    print(tables["scores"].to_string(index=False))
    print(coverage.iloc[:, 2:].sum())


if __name__ == "__main__":
    main()
