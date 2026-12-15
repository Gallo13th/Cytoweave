"""Offline GEO inventory. Does not compute expression effects or fit a model."""
import argparse
import csv
import hashlib
import gzip
from itertools import product
from pathlib import Path
import re

import numpy as np


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_sparse_h5(path):
    import h5py

    with h5py.File(path, "r") as f:
        m = f["matrix"]
        shape, data, idx, ptr = (m[key][:] for key in ("shape", "data", "indices", "indptr"))
        if any(v.ndim != 1 or v.dtype.kind not in "iu" for v in (shape, data, idx, ptr)):
            raise ValueError("expected one-dimensional integer arrays")
        if shape.size != 2 or shape.min() < 1:
            raise ValueError("invalid matrix size")
        rows, cols = map(int, shape)
        if (ptr.size != cols+1 or ptr[0] != 0 or ptr[-1] != len(data)
                or len(idx) != len(data) or np.any(ptr[1:] < ptr[:-1])):
            raise ValueError("invalid CSC pointers")
        if not idx.size or idx.min() < 0 or idx.max() >= rows or data.min() < 0:
            raise ValueError("invalid count or row index")
        for key, n in (("features/id", rows), ("barcodes", cols)):
            v = m[key][:]
            if v.shape != (n,) or len(set(v)) != n or any(not item for item in v):
                raise ValueError(f"invalid {key}")
        return rows, cols, digest(path)


def inventory(root):
    records = []
    for series, count in (("GSE226572", 24), ("GSE306664", 131), ("GSE96583", 5)):
        info = (root/(series+".txt")).read_text()
        expected = set(re.findall(r"!Series_sample_id = (GSM\d+)", info))
        samples = (root/(series+".samples")).read_text().split("^SAMPLE = ")[1:]
        if len(expected) != count or len(samples) != count or {s.splitlines()[0] for s in samples} != expected:
            raise ValueError(f"sample inventory changed for {series}")
        for block in samples:
            gsm = block.splitlines()[0]
            fields = dict(line.split(" = ", 1) for line in block.splitlines() if " = " in line)
            attrs = dict(re.findall(r"^!Sample_characteristics_ch1 = ([^:\n]+): (.*)$", block, re.M))
            cell = attrs.get("cell type", "")
            arm = attrs.get("treatment", "")
            donor = attrs.get("subject id", "")
            selected = series == "GSE306664" and cell in ("Bcell", "Monocyte") and arm in ("none", "IFNb")
            url = fields.get("!Sample_supplementary_file_1", "").replace("ftp://", "https://")
            if selected and (not donor or attrs.get("treatment time") != "21 hours"
                             or not url.endswith("_labeled.h5") or not url.split("/")[-1].startswith(gsm+"_")):
                raise ValueError(f"unexpected selected sample {gsm}")
            records.append(dict(series=series, gsm=gsm, title=fields["!Sample_title"], selected=int(selected),
                                url=url, donor=donor, cell=cell, arm=arm))
    chosen = [(r["donor"], r["cell"], r["arm"]) for r in records if r["selected"]]
    donors = {x[0] for x in chosen}
    if len(donors) != 5 or sorted(chosen) != sorted(product(donors, ["Bcell", "Monocyte"], ["none", "IFNb"])):
        raise ValueError("incomplete or duplicated pairs")
    return records


def save(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def audit(root, metadata_only=False):
    rows = inventory(root)
    save(root/"screen.tsv", rows)
    if metadata_only:
        return
    import h5py

    source = root.parent/"replicate-study"
    with gzip.open(source/"GSE96583_batch2.genes.tsv.gz", "rt") as f:
        common = {line.split("\t")[0] for line in f}
    with (source/"mapping.tsv").open() as f:
        mapped = [r for r in csv.DictReader(f, delimiter="\t") if r["index"]]
    if len(mapped) != 76 or len({r["id"] for r in mapped}) != len(mapped):
        raise ValueError("unexpected source pathway mapping")
    panel = []
    for r in rows:
        if not r["selected"]:
            continue
        path = root/"h5"/r["url"].split("/")[-1]
        nr, nc, sha = check_sparse_h5(path)
        with h5py.File(path, "r") as f:
            m = f["matrix"]
            obs = m["observations"]
            key, label = ("celltype.l1", b"B") if r["cell"] == "Bcell" else ("celltype.l2", b"CD14 Mono")
            labels = obs[key][:]
            if labels.shape != (nc,) or set(obs["sampleID"][:]) != {r["title"].split()[0].rsplit("-", 1)[0].encode()}:
                raise ValueError(f"sample annotation mismatch for {path}")
            ids = m["features/id"][:]
            common.intersection_update(x.decode() for x in ids)
            panel.append(dict(**r, features=nr, barcodes=nc, annotated=int(np.sum(labels == label)),
                              feature_hash=hashlib.sha256(b"\n".join(ids)).hexdigest(), sha256=sha))
    coverage = [dict(id=r["id"], symbol=r["symbol"], common=int(r["id"] in common))
                for r in mapped]
    lock = Path(__file__).resolve().parents[2]/"docs/math/hiris-sha256.tsv"
    if lock.exists():
        with lock.open() as stream:
            frozen = list(csv.DictReader(stream, delimiter="\t"))
        if frozen != [{key: row[key] for key in ("gsm", "url", "sha256")} for row in panel]:
            raise ValueError("H5 files differ from the reviewed GEO snapshot")
    save(root/"pathway.tsv", coverage)
    save(root/"common.tsv", [dict(id=key) for key in sorted(common)])
    save(root/"matrices.tsv", panel)
    print(len(common), "common IDs,", sum(r["common"] for r in coverage), "pathway genes")
    print(len(panel), "matrices,", sum(r["barcodes"] for r in panel), "columns")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    audit(args.root, args.metadata_only)
