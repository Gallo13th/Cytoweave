"""Recompute the paper-level audit from three public score workbooks."""

import argparse
import hashlib
from pathlib import Path
import re
from urllib.request import urlopen

import numpy as np
import pandas as pd

from cytoweave.panel_support import audit_panel, split_room

OUT = Path(__file__).resolve().parents[2] / "local-data/paper-support"
BASE = "https://static-content.springer.com/esm/art%3A10.1038%2F"
AE = BASE + "s41592-025-02772-6/MediaObjects/41592_2025_2772_MOESM"
SOURCES = {
    "ae1": (
        AE + "3_ESM.xlsx",
        "c9bd4d688b8ca8a3d3846593da3bab80cc2e65dbdbdc251a96b2bdcd05b75081",
    ),
    "ae2": (
        AE + "4_ESM.xlsx",
        "2ccfa7239c195f329e1632b51510adebfd493e0a5a7427a0f012e078e0e59c35",
    ),
    "cal1": (
        BASE + "s41587-026-03307-w/MediaObjects/41587_2026_3307_MOESM4_ESM.xlsx",
        "af20d323fbe96ca8729baed841b9d15b396d7b9d9768a2294b87143f52cc7a8b",
    ),
}


def source(name, out, fetch=False):
    url, digest = SOURCES[name]
    path = out / "raw" / (name + ".xlsx")
    if not path.exists() and fetch:
        with urlopen(url, timeout=60) as response:
            data = response.read(5000000)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"unexpected download {name}")
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing, use --fetch")
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"source hash mismatch {name}")
    return path


def parse_panel(path, sheet="Panel A"):
    cols = ["dataset_name", "seed", "train", "perturbation", "method", "l2"]
    df = pd.read_excel(path, sheet_name=sheet)[cols].copy()
    if sheet == "Panel C":
        # Panel C contains training outcomes, which cannot enter the comparison.
        df = df.loc[df.train != "train"].copy()
    if df.empty or df.isna().any().any() or not df.train.isin(["val", "test"]).all():
        raise ValueError("missing data or invalid partition")
    if not np.isfinite(df.l2).all() or (df.l2 < 0).any():
        raise ValueError("invalid L2 loss")
    key = ["dataset_name", "seed", "perturbation"]
    if (
        df.duplicated(key + ["method"]).any()
        or (df.groupby(key).train.nunique() != 1).any()
    ):
        raise ValueError("duplicate method or partition overlap")
    for _, d in df.groupby("dataset_name"):
        if (d.groupby(key).size() != d.method.nunique()).any():
            raise ValueError("incomplete method coverage")
    return df


def parse_summary(path):
    df = pd.read_excel(path, sheet_name="Results", header=2)
    labels = ["Dataset", "Type", "Model"]
    if df.empty or list(df.columns[:3]) != labels or len(df.columns) != 21:
        raise ValueError("Results schema")
    df["Dataset"] = df.Dataset.ffill()
    df["Type"] = df.groupby("Dataset").Type.ffill()
    if df[labels].isna().any().any() or df.duplicated(["Dataset", "Model"]).any():
        raise ValueError("missing or duplicate labels")
    rows = []
    for _, r in df.iterrows():
        for m in df.columns[3:]:
            v = str(r[m]).strip()
            if v == "-":
                mean = sem = np.nan
            else:
                match = re.fullmatch(r"([^±]+)±([^±]+)", v)
                if not match:
                    raise ValueError("expected mean ± SEM")
                mean, sem = map(float, match.groups())
                if not np.isfinite([mean, sem]).all() or sem < 0:
                    raise ValueError("invalid metric")
            rows.append(
                dict(
                    dataset=r.Dataset,
                    type=r.Type,
                    method=r.Model,
                    metric=m,
                    mean=mean,
                    sem=sem,
                )
            )
    return pd.DataFrame(rows)


def compare(panel):
    rows = []
    identities = []
    for name, d in panel.groupby("dataset_name"):
        baseline = "additive_model" if "additive_model" in d.method.values else "mean"
        for subset in ["published", "test"]:
            part = d if subset == "published" else d[d.train == "test"]
            wide = part.pivot(
                index=["perturbation", "seed", "train"], columns="method", values="l2"
            )
            by_id = wide.groupby(level="perturbation").mean()
            identities.append(
                by_id.assign(
                    dataset=name, subset=subset, repeats=wide.groupby(level=0).size()
                ).reset_index()
            )
            for loss, z in [("L2", wide), ("L2_squared", wide**2)]:
                a = audit_panel(
                    z.values, z.columns.get_loc(baseline), z.index.get_level_values(0)
                )
                b = a.macro_losses[z.columns.get_loc(baseline)]
                if b <= 0:
                    raise ValueError("undefined fractional comparison")
                seed_means = z.groupby(level="seed").mean()
                for j, method in enumerate(z.columns):
                    rows.append(
                        dict(
                            dataset=name,
                            subset=subset,
                            loss=loss,
                            baseline=baseline,
                            method=method,
                            records=len(z),
                            identities=len(by_id),
                            seed_count=len(seed_means),
                            raw_mean=z[method].mean(),
                            macro=a.macro_losses[j],
                            gain=1 - a.macro_losses[j] / b,
                            wins=a.winning_identities[j],
                            seed_wins=int(
                                (seed_means[method] < seed_means[baseline]).sum()
                            ),
                            best_fixed=1 - a.best_fixed_loss / b,
                            by_identity=1 - a.identity_oracle_loss / b,
                            by_record=1 - a.record_oracle_loss / b,
                        )
                    )
    return pd.DataFrame(rows), pd.concat(identities, ignore_index=True)


def matched_transfer(panel_a, panel_c):
    """Require exact agreement on every shared score. No same-study pretraining."""
    keys = ["dataset_name", "perturbation", "seed", "train", "method"]
    sources = {
        "adamson": "lpm_k562PertEmb",
        "replogle_rpe1_essential": "lpm_k562PertEmb",
        "replogle_k562_essential": "lpm_rpe1PertEmb",
    }
    selected = []
    for name, d in panel_c.groupby("dataset_name"):
        a = panel_a[panel_a.dataset_name == name]
        shared = d[d.method.isin(a.method)]
        matched = shared.merge(a, on=keys, validate="1:1")
        if (
            len(shared) != len(matched)
            or len(shared) != len(a.method.unique()) * len(d.drop_duplicates(keys[:-1]))
            or not np.array_equal(matched.l2_x, matched.l2_y)
        ):
            raise ValueError("inconsistent shared scores")
        transfer = d[d.method == sources[name]]
        if len(transfer) != len(d.drop_duplicates(keys[:-1])):
            raise ValueError("missing cross-dataset prediction")
        selected.append(pd.concat([shared, transfer], ignore_index=True))
    return pd.concat(selected, ignore_index=True)


def fallback_panel(panel, matched):
    # This is an availability sensitivity analysis, not an observed full-panel score.
    keys = ["dataset_name", "seed", "train", "perturbation"]
    means = panel.loc[panel.method == "mean", keys + ["l2"]]
    other = matched.loc[
        matched.method.isin(["lpm_k562PertEmb", "lpm_rpe1PertEmb"]), keys + ["l2"]
    ]
    merged = means.merge(
        other, on=keys, how="left", suffixes=("", "_transfer"), validate="1:1"
    )
    available = merged.l2_transfer.notna()
    if (
        len(other) != available.sum()
        or (
            merged.assign(available=available)
            .groupby(["dataset_name", "perturbation"])
            .available.nunique()
            > 1
        ).any()
    ):
        raise ValueError("unstable transfer availability")
    merged["available"] = available
    merged["fallback"] = merged.l2_transfer.fillna(merged.l2)
    rows = []
    for dataset, ds in merged.groupby("dataset_name"):
        for subset in ["published", "test"]:
            d = ds if subset == "published" else ds[ds.train == "test"]
            av = d.groupby("perturbation")[["l2", "available", "fallback"]].mean()
            rows.append(
                dict(
                    dataset=dataset,
                    subset=subset,
                    covered=int(av.available.sum()),
                    total=len(av),
                    coverage=av.available.mean(),
                    loss_share=av.loc[av.available > 0, "l2"].sum() / av.l2.sum(),
                    gain=1 - av.fallback.mean() / av.l2.mean(),
                )
            )
    return pd.DataFrame(rows)


def metric_counts(summary):
    rows = []
    for name, d in summary.groupby("dataset"):
        z = d.pivot(index="metric", columns="method", values="mean")
        if not z.index.str.endswith(("↑", "↓")).all():
            raise ValueError("unknown metric direction")
        for ref in ["Dataset Mean", "Additive"]:
            if ref not in z:
                continue
            for method in z:
                diff = (z[method] - z[ref]) * np.where(z.index.str.endswith("↑"), 1, -1)
                rows.append(
                    dict(
                        dataset=name,
                        method=method,
                        baseline=ref,
                        better=(diff > 0).sum(),
                        tied=(diff == 0).sum(),
                        worse=(diff < 0).sum(),
                        missing=diff.isna().sum(),
                    )
                )
    return pd.DataFrame(rows)


def calibration(summary):
    rows = []
    for name, d in summary[summary.metric == "MSE ↓"].groupby("dataset"):
        v = d.set_index("method")["mean"]
        for ref in ["Dataset Mean", "Additive"]:
            if ref not in v:
                continue
            for ratio in [0.5, 1.0, 2.0]:
                h, lo, hi = split_room(
                    v[ref], v["Tech. Dup."], ratio=ratio, rounding=0.0005
                )
                rows.append(
                    dict(
                        dataset=name,
                        baseline=ref,
                        mse=v[ref],
                        duplicate=v["Tech. Dup."],
                        variance_ratio=ratio,
                        room=h,
                        rounding_low=lo,
                        rounding_high=hi,
                    )
                )
    if not rows:
        raise ValueError("unrecognized MSE column")
    return pd.DataFrame(rows)


def run(out=OUT, fetch=False):
    paths = {k: source(k, out, fetch) for k in SOURCES}
    panel = pd.concat(
        [parse_panel(paths[k]) for k in ["ae1", "ae2"]], ignore_index=True
    )
    summary = parse_summary(paths["cal1"])
    results, cases = compare(panel)
    matched = matched_transfer(panel, parse_panel(paths["ae2"], "Panel C"))
    seven = matched[~matched.method.isin(["lpm_k562PertEmb", "lpm_rpe1PertEmb"])]
    transfer = pd.concat(
        [
            compare(frame)[0].assign(menu=menu)
            for frame, menu in [(seven, "shared"), (matched, "plus_transfer")]
        ],
        ignore_index=True,
    )
    tables = dict(
        fallback=fallback_panel(panel, matched),
        records=panel,
        matched=matched,
        transfer=transfer,
        metric_counts=metric_counts(summary),
        identities=cases,
        comparison=results,
        reported=summary,
        room=calibration(summary),
    )
    for k, t in tables.items():
        t.to_csv(
            out / (k + ".tsv"), sep="\t", index=False, na_rep="NA", float_format="%.12g"
        )
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="download missing workbooks and verify SHA-256",
    )
    t = run(fetch=parser.parse_args().fetch)
    print(OUT, {k: len(v) for k, v in t.items()})
