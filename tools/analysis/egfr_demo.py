"""Offline retrospective demo. Use only pinned local EV2 and Reactome tables."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from cytoweave.relative_forecast import contrast, train_panel, score
from stage_k_real_data_report import PANEL, R2_SHEET, FE_SHEET, EVIDENCE_SHA256, sha256

FILES = {
    "EV2.xlsx": EVIDENCE_SHA256,
    "ReactomePathways.txt": "b8103a50d625ffb6acd18cddffcce0ceb0fdf36b19392d104c32bb1fcc7e2f9f",
    "ReactomePathwaysRelation.txt": "aa3609ee852442899b400bf4817b36311d820883ecd75259ed77531d93d8f1dc",
    "UniProt2Reactome_All_Levels.txt": "b56bdfeeece937ff12de31ad637fe4b5443ec091915776044850f4c0f31235fb",
}
PARENT = "R-HSA-177929"
TIMES = (0, 1, 3, 5, 15)
METHODS = {"R2": R2_SHEET, "Fe": FE_SHEET}


def verify(root):
    for name, expected in FILES.items():
        if sha256(root / name) != expected:
            raise ValueError(f"source hash mismatch for {name}")


def extract(root):
    import openpyxl

    verify(root)
    book = openpyxl.load_workbook(root / "EV2.xlsx", read_only=True, keep_links=False)
    audit = {}
    try:
        for method, title in METHODS.items():
            sheet = book[title]
            rows = sheet.values
            header = next(rows)
            idx = header.index("ref")
            total = kept = 0
            with (root / f"{method}.tsv").open("w", newline="") as full, (
                    root / f"{method}_panel.tsv").open("w", newline="") as panel:
                writers = [csv.writer(f, delimiter="\t", lineterminator="\n") for f in (full, panel)]
                for writer in writers:
                    writer.writerow(("excel_row", *header))
                for number, row in enumerate(rows, 2):
                    writers[0].writerow((number, *row))
                    total += 1
                    if row[idx] in PANEL.values():
                        writers[1].writerow((number, *row))
                        kept += 1
            if not kept or total != sheet.max_row - 1:
                raise ValueError("incomplete extraction")
            audit[method] = dict(sheet=title, rows=total, panel_rows=kept,
                                 panel_hash=sha256(root / f"{method}_panel.tsv"),
                                 full_hash=sha256(root / f"{method}.tsv"))
    finally:
        book.close()
    (root / "extraction.json").write_text(json.dumps(audit, indent=2))


def pathway(root):
    def lines(name):
        with (root / name).open() as stream:
            for line in stream:
                yield line.rstrip("\n").split("\t")

    children = sorted(b for a, b in lines("ReactomePathwaysRelation.txt") if a == PARENT)
    names = {a: name for a, name, species in lines("ReactomePathways.txt")
             if species == "Homo sapiens" and a in [PARENT, *children]}
    proteins = {ref.split("_")[0] for ref in PANEL.values()}
    links = {protein: set() for protein in proteins}
    for protein, path, _, _, _, species in lines("UniProt2Reactome_All_Levels.txt"):
        if protein in links and species == "Homo sapiens" and path in names:
            links[protein].add(path)
    if len(children) != 5 or len(names) != 6:
        raise ValueError("expected EGFR and five direct children")
    member = {site: sorted(links[ref.split("_")[0]]) for site, ref in PANEL.items()}
    sites = [site for site, ids in member.items() if PARENT in ids and len(ids) > 1]
    if len(sites) != 7:
        raise ValueError("unexpected pathway coverage")
    return dict(names=names, children=children, member=member, sites=sites,
                matrix=[[int(c in member[s]) for c in children] for s in sites])


def panel(root, method, sites):
    data = np.full((len(sites), 5, 6), np.nan)
    indices = {PANEL[s]: i for i, s in enumerate(sites)}
    with (root / f"{method}_panel.tsv").open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            ref = row["ref"]
            if ref not in indices:
                continue
            if ref != row["reference"] + "_Y" + row["mod_position_in_protein"]:
                raise ValueError("site identity mismatch")
            t = [f"EGF{m}min" for m in TIMES].index(row["condition"])
            rep = [f"rep{r}" for r in range(1, 7)].index(row["replicate"])
            value = float(row["intensity"] or "nan")
            key = indices[ref], t, rep
            if np.isfinite(value) and value > 0:
                data[key] = np.fmax(data[key], value)
    return data


def run(root):
    verify(root)
    if sha256(root / "extraction.json") != "dfc640b0062d5c55fcb6ee639bd5b4a835196c591ad8a92f528c7e05d2f56591":
        raise ValueError("unexpected extraction manifest")
    audit = json.loads((root / "extraction.json").read_text())
    for method in METHODS:
        for suffix, key in (("_panel", "panel_hash"), ("", "full_hash")):
            if sha256(root / f"{method}{suffix}.tsv") != audit[method][key]:
                raise ValueError("extraction mismatch")
    graph = pathway(root)
    sites = graph["sites"]
    r2 = panel(root, "R2", sites)
    train, pred = train_panel(r2, graph["matrix"])
    lock = dict(sources=FILES, graph=graph, train=train.tolist(),
                predictions={k: v.tolist() for k, v in pred.items()})
    raw = json.dumps(lock, sort_keys=True, indent=2, allow_nan=False).encode()
    (root / "forecast.json").write_bytes(raw)
    fe = panel(root, "Fe", sites)
    tasks = {
        "replicate": (contrast(r2, slice(4, 6), slice(1, 4)), [0, 1, 2]),
        "future": (contrast(r2, slice(0, 4), [4]), [3]),
        "both": (contrast(r2, slice(4, 6), [4]), [3]),
        "transfer": (contrast(fe, slice(None), slice(1, 5)), [0, 1, 2, 3]),
    }
    scores, rows = {}, []
    for task, (y, cols) in tasks.items():
        scores[task] = {k: score(y, v[:, cols]) for k, v in pred.items()}
        for i, site in enumerate(sites):
            for j, col in enumerate(cols):
                actual = float(y[i, j]) if np.isfinite(y[i, j]) else None
                rows.append(dict(task=task, site=site, minute=TIMES[col+1], actual=actual,
                                 **{k: float(v[i, col]) for k, v in pred.items()}))
    report = dict(scope="retrospective relative contrasts only", extraction=audit,
                  forecast_sha256=hashlib.sha256(raw).hexdigest(), scores=scores, rows=rows)
    (root / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    with (root / "predictions.tsv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--extract", action="store_true")
    args = parser.parse_args()
    if args.extract:
        extract(args.root)
    print(json.dumps(run(args.root)["scores"], indent=2))
