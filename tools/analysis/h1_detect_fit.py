"""Estimate detection elasticity on H1 training cells, without test expression."""
import h5py
import numpy as np
from scipy.sparse import csr_matrix
from .h1_test import arc, labels, raw


def collect(split):
    a = np.load(arc.OUT / f"{split}_full.npz")
    with h5py.File(raw / f"adata_{split}.h5ad") as f:
        genes = f["var/_index"].asstr()[:]
        np.testing.assert_array_equal(a["genes"], genes)
        names, inverse = np.unique(labels(f), return_inverse=True)
        np.testing.assert_array_equal(names, a["groups"])
        np.testing.assert_array_equal(np.bincount(inverse), a["n"])
        hits = np.zeros((len(names), len(genes)), dtype=np.int64)
        totals = np.zeros_like(hits)
        for start, x in arc.iter_blocks(f["X"]):
            if not x.has_canonical_format:
                x.sum_duplicates()
            x.eliminate_zeros()
            n = x.shape[0]
            m = csr_matrix((np.ones(n, dtype=np.int64),
                            (inverse[start:start+n], np.arange(n))), shape=(len(names), n))
            totals += (m @ x).toarray().astype(np.int64)
            x.data.fill(1)
            hits += (m @ x).toarray().astype(np.int64)
            if start % 32768 == 0:
                print(split, start, flush=True)
    np.testing.assert_array_equal(totals, a["counts"])
    np.savez(split+"-detection.npz", hits=hits, n=a["n"], genes=a["genes"], names=a["groups"])




EDGES = np.array([.01, .05, .2, .5, .85, .98])


def observed(split):
    a = np.load(arc.OUT / f"{split}_full.npz")
    d = np.load(split+"-detection.npz")
    np.testing.assert_array_equal(d["names"], a["groups"])
    np.testing.assert_array_equal(d["genes"], a["genes"])
    ctrl = a["groups"] == arc.CONTROL
    p = (d["hits"] + .5) / (d["n"][:, None] + 1)
    c = a["counts"].astype(float)
    b = np.log1p(1e6*c/c.sum(1, keepdims=True))
    return p[ctrl][0], p[~ctrl], b[~ctrl] - b[ctrl], d["genes"], d["names"][~ctrl]


def fit():
    p0, p, h, genes, groups = observed("Training")
    ratio = np.log(-np.log1p(-p)) - np.log(-np.log1p(-p0))
    bins = np.searchsorted(EDGES, p0)
    fit_rows = []
    for j in range(len(EDGES)+1):
        mask = ((bins == j) & (p0 >= .001) & (p0 <= .999)
                & (groups[:, None] != genes))
        y = ratio[mask]
        x = h[mask]
        if not len(x) or x @ x == 0:
            raise ValueError("empty bin")
        fit_rows.append((j, len(x), max(0., (x @ y)/(x @ x))))
    np.savetxt("slopes.tsv", fit_rows, fmt=["%d","%d","%.12g"],delimiter="\t",
               header="bin\tobservations\tbeta", comments="")
    beta = np.array(fit_rows)[:, 2][bins]
    np.savez("elasticity.npz", beta=beta, p0=p0, genes=genes)
    print(fit_rows)


if __name__ == "__main__":
    import sys
    if sys.argv[1] == "fit":
        fit()
    else:
        collect(sys.argv[1])
