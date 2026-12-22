"""Audit identifiability of frozen cross-modality scores under lost linkage."""
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import mmread

from cytoweave.identification import coupling_bounds

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"local-data/paired-information"
LEVELS = range(101)


def load(kind, expected):
    folder = ROOT/"tests/fixtures"/f"pbmc_1k_protein_v3_{kind}_subset"
    meta = json.loads((folder/"snapshot.json").read_text())
    def read(name):
        path = folder/(name+".gz")
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta["subset_files"][path.name]["sha256"]:
            raise ValueError("fixture changed")
        return path

    with gzip.open(read("barcodes.tsv"), "rt") as stream:
        ids = stream.read().splitlines()
    with gzip.open(read("features.tsv"), "rt") as stream:
        features = [line.split("\t")[1] for line in stream]
    with gzip.open(read("matrix.mtx"), "rb") as stream:
        matrix = mmread(stream).toarray()
    if (len(set(ids)) != 200 or len(ids) != 200 or features != expected
            or matrix.shape != (len(expected),200) or (matrix < 0).any()):
        raise ValueError("invalid paired panel")
    return dict(zip(ids, matrix.T, strict=True))


def dataset():
    rna = load("gex", ["PTPRC", "SEMA4D"])
    adt = load("adt", ["CD45RA_TotalSeqB"])
    if rna.keys() != adt.keys():
        raise ValueError("incompatible barcodes")
    ids = sorted(rna, key=lambda s: hashlib.sha256(s.encode()).digest())
    x = np.array([rna[i] for i in ids])
    y = np.array([adt[i][0] for i in ids])
    return ids, x, y


def train(x, target):
    """Categorical training means with global fallback for an empty group."""
    base = target.mean()
    models = {"constant":np.full(9,base)}
    for name, codes in [("PTPRC",np.arange(9)//3), ("both",np.arange(9))]:
        models[name] = np.array([target[codes[x]==key].mean() if np.any(codes[x]==key) else base
                                 for key in codes])
    return models


def write(name, rows):
    with (OUT/(name+".tsv")).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    ids, counts, antibody = dataset()
    groups = np.minimum(counts,2) @ np.array([3,1])
    targets = np.log2(1.+antibody)
    rules = train(groups[:100], targets[:100])
    samples = [dict(order=i+1, barcode=key, split="train" if i<100 else "test",
                    PTPRC_count=counts[i,0], SEMA4D_count=counts[i,1],
                    CD45RA_count=antibody[i], group=groups[i], observed=targets[i],
                    **{name:p[groups[i]] for name,p in rules.items()}) for i,key in enumerate(ids)]
    write("samples",samples)
    x = groups[100:]
    vals, y = np.unique(targets[100:],return_inverse=True)
    cx, cy = np.bincount(x,minlength=9), np.bincount(y)
    # Grouped first moments suffice to reconstruct every frozen MSE together
    # with the target second moment. No individual pair keys are required.
    target_sum = np.bincount(x, weights=vals[y], minlength=9)
    total_square = float(vals[y] @ vals[y])
    write("moments", [dict(group=i, n=cx[i], target_sum=target_sum[i]) for i in range(9)])
    write("second_moment", [dict(n=len(x), sum_squares=total_square)])
    for p in rules.values():
        mse = (total_square-2*p@target_sum+(p*p)@cx)/len(x)
        np.testing.assert_allclose(mse, np.mean((p[x]-vals[y])**2), atol=1e-10)
    rows, witnesses, sensitivity = [], [], []
    rng = np.random.default_rng(20261216)
    orders = [np.arange(100)]+[rng.permutation(100) for _ in range(200)]
    for name in ("PTPRC","both"):
        cost = (rules["constant"][:,None]-vals)**2-(rules[name][:,None]-vals)**2
        actual = cost[x,y].mean()
        # Reveal the same linked pairs in different orders. For a fixed
        # prediction the worst gain pairs sorted predictions with reversed Y.
        for trial, order in enumerate(orders):
            fixed = np.r_[0.,np.cumsum(cost[x[order],y[order]])]
            for k in LEVELS:
                tail = order[k:]
                z = np.sort(vals[y[tail]])[::-1]
                pred = np.sort(rules[name][x[tail]])
                lower = (fixed[k]+np.sum((rules["constant"][0]-z)**2-(pred-z)**2))/len(x)
                if lower > 1e-9:
                    break
            sensitivity.append(dict(model=name,trial=trial,first_positive=k if lower>1e-9 else None))
        prev = (-np.inf,np.inf)
        for k in LEVELS:
            known = np.zeros_like(cost, dtype=int)
            np.add.at(known,(x[:k],y[:k]),1)
            result = coupling_bounds(cx,cy,cost,known)
            lo,hi = result.lower.value, result.upper.value
            if not (prev[0]-1e-9<=lo<=actual+1e-9 and actual-1e-9<=hi<=prev[1]+1e-9):
                raise ArithmeticError("non-nested linkage bounds")
            prev = (lo,hi)
            # Rearrangement inequality independently checks both LP optima.
            pred = np.sort(rules[name][x[k:]])
            remaining = np.sort(vals[y[k:]])
            fixed = cost[x[:k],y[:k]].sum()
            ref = [(fixed+np.sum((rules["constant"][0]-z)**2-(pred-z)**2))/len(x)
                   for z in (remaining[::-1],remaining)]
            np.testing.assert_allclose([lo,hi],ref,atol=1e-9)
            rows.append(dict(model=name,known=k,lower=lo,actual=actual,upper=hi,width=hi-lo))
            for label,end in [("lower",result.lower),("upper",result.upper)]:
                for i,j in np.argwhere(end.witness>0):
                    witnesses.append(dict(model=name,known=k,endpoint=label,group=i,
                                          CD45RA_count=int(round(2**vals[j]-1)),
                                          linked=known[i,j],total=end.witness[i,j]))
    write("order",sensitivity)
    write("bounds",rows)
    write("witnesses",witnesses)
    write("scores",[dict(model=name,mse=np.mean((p[x]-vals[y])**2)) for name,p in rules.items()])
    return rows


if __name__ == "__main__":
    run()
