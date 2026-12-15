"""Local EV2 observation audit. No intervention, parameter fit or model selection."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import openpyxl

import egfr_demo as demo

FRACTIONS = {"R2": "pTyr", "Fe": "FeIMAC", "total": "total proteome"}


def samples(root):
    demo.verify(root)
    book = openpyxl.load_workbook(root / "EV2.xlsx", read_only=True, keep_links=False)
    try:
        keys = {}
        for i, row in enumerate(book["sample key"].values, 1):
            if row[1] != "HeLaEGFtimecourse":
                continue
            condition = "EGF0min" if row[2] == "untreated" else row[2]
            key = row[4], condition, row[3]
            if key in keys:
                raise ValueError("duplicate sample")
            keys[key] = dict(row=i, label=row[2], filename=row[7], sheet=row[8])
        expected = {(f, f"EGF{t}min", f"rep{r}") for f in FRACTIONS.values()
                    for t in demo.TIMES for r in range(1, 7)}
        if set(keys) != expected:
            raise ValueError("sample design changed")
        for method in ("Fe", "R2"):
            with (root / (method + ".tsv")).open() as stream:
                observed = {(r["condition"], r["replicate"], r["sample_name"])
                            for r in csv.DictReader(stream, delimiter="\t")}
            if len(observed) != 30 or len({r[:2] for r in observed}) != 30:
                raise ValueError("ambiguous sample names")
            for c, rep, name in observed:
                if "_" + name + "_" not in keys[FRACTIONS[method], c, rep]["filename"]:
                    raise ValueError("ambiguous sample key")
        sheet = book["10 - EGF temporal proteome"]
        rows = sheet.values
        header = next(rows)
        if header[:7] != ("condition", "condition_numeric", "replicate", "sequence",
                          "charge", "intensity", "reference"):
            raise ValueError("unknown proteome columns")
        proteins = sorted({v.split("_")[0] for v in demo.PANEL.values()})
        slots = {p: set() for p in proteins}
        groups = set()
        with (root / "total.tsv").open("w", newline="") as output:
            writer = csv.writer(output, delimiter="\t", lineterminator="\n")
            writer.writerow(("excel_row", *header))
            for n, row in enumerate(rows, 2):
                writer.writerow((n, *row))
                group = row[:3]
                groups.add(group)
                if row[6] in slots and row[5] is not None and row[5] > 0:
                    slots[row[6]].add(group)
        if n != sheet.max_row or len(groups) != 30:
            raise ValueError("incomplete total proteome")
        report = dict(sample_keys=[dict(fraction=f, condition=c, replicate=r, **v)
                                   for (f, c, r), v in keys.items()],
                      total_rows=n-1, total_groups=sorted(groups),
                      total_positive_groups={p: len(v) for p, v in slots.items()},
                      total_sha256=demo.sha256(root / "total.tsv"))
        (root / "sample_audit.json").write_text(json.dumps(report, indent=2))
        print(report["total_groups"][::6], report["total_positive_groups"])
    finally:
        book.close()


def run(root):
    import pandas as pd
    from cytoweave.observation_audit import summarize, target_pair
    from cytoweave.forecast_diagnostics import partitions, TOL
    from cytoweave.relative_forecast import train_panel

    demo.verify(root)
    audit = json.loads((root / "sample_audit.json").read_text())
    if demo.sha256(root / "total.tsv") != audit["total_sha256"]:
        raise ValueError("proteome export changed")
    expected = {("CONTROL" if t == 0 else f"EGF{t}min", t, r)
                for t in demo.TIMES for r in range(1, 7)}
    if set(map(tuple, audit["total_groups"])) != expected:
        raise ValueError("unexpected proteome groups")
    original = json.loads((root / "results.json").read_text())
    if original["forecast_sha256"] != demo.sha256(root / "forecast.json"):
        raise ValueError("forecast changed")
    for method in demo.METHODS:
        for suffix, key in [("", "full_hash"), ("_panel", "panel_hash")]:
            if demo.sha256(root / (method + suffix + ".tsv")) != original["extraction"][method][key]:
                raise ValueError("changed measurement table")
    lock = json.loads((root / "forecast.json").read_text())
    sites = lock["graph"]["sites"]
    x = demo.panel(root, "R2", sites)
    fe = demo.panel(root, "Fe", sites)
    info = {"training": summarize(x[:, :, :4]), "validation": summarize(x[:, :, 4:]),
            "Fe": summarize(fe)}
    rows = []
    for tr, te in partitions():
        split = "".join(str(i+1) for i in tr)
        _, pred = train_panel(x[:, :, tr+te], lock["graph"]["matrix"])
        if split == "1234":
            for name, value in pred.items():
                np.testing.assert_allclose(value, lock["predictions"][name], atol=TOL, rtol=0)
        separate, shared = target_pair(x[:, :, tr], x[:, :, te])
        for i, site in enumerate(sites):
            for j, t in enumerate(demo.TIMES[1:]):
                rows.append(dict(split=split, task="both" if j == 3 else "replicate",
                                 site=site, minute=t, group_reference=separate[i, j],
                                 training_reference=shared[i, j], baseline=pred["persistence"][i, j],
                                 graph=pred["graph"][i, j]))
    df = pd.DataFrame(rows)
    keys = ["task", "site", "minute"]
    old = pd.DataFrame(original["rows"]).query("task in ['both','replicate']")
    np.testing.assert_allclose(df[df.split == "1234"].set_index(keys).sort_index().group_reference,
                               old.set_index(keys).sort_index().actual, atol=TOL, rtol=0)
    scores = []
    for ref in ("group_reference", "training_reference"):
        delta = (df.graph-df[ref])**2 - (df.baseline-df[ref])**2
        df[ref + "_win"] = delta < -TOL
        for task, a in df.groupby("task"):
            b = a[a.split == "1234"]
            scores.append(dict(target=ref, task=task, n=len(b),
                               wins=int((delta.loc[b.index] < -TOL).sum()),
                               wins_by_split=int((delta.loc[a.index].groupby(a.split).mean() < -TOL).sum()),
                               **{key: float(np.sqrt(((b[key]-b[ref])**2).mean()))
                                  for key in ("baseline", "graph")}))
    df.to_csv(root / "reference_sensitivity.tsv", sep="\t", index=False)
    def clean(array):
        return np.where(np.isfinite(array), array, None).tolist()
    report = dict(sites=sites, times_min=demo.TIMES, forecast_sha256=original["forecast_sha256"],
                  scores=scores, covariance_assumption="independent groups and replicates",
                  latent_initial_state="UNOBSERVED", boundary_flux="UNOBSERVED",
                  input_history="UNOBSERVED", protein_adjusted=False,
                  groups={k: {n: clean(a) for n, a in v.items()} for k, v in info.items()})
    (root / "observation_audit.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return pd.DataFrame(scores), df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--samples", action="store_true")
    args = parser.parse_args()
    if args.samples:
        samples(args.root)
    print(run(args.root)[0].round(3).to_string(index=False))
