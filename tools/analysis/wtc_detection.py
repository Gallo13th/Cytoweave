"""GSE176038 detection contrasts against pool-matched controls. No raw UMI assumption."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.sparse import csr_matrix
from .h1_detect_fit import observed


def axis(prefix, key):
    return pd.read_table(Path("wtc", "GSE176038_"+prefix+"_"+key+".tsv.gz"),
                         header=None, keep_default_na=False)[0]


def collect():
    cells = axis("perturbseq", "barcodes")
    np.testing.assert_array_equal(cells, axis("sgrna", "barcodes"))
    if not cells.is_unique:
        raise ValueError("duplicated cell")
    pools = cells.str.rsplit("_", n=1).str[-1].to_numpy()
    labels = axis("sgrna", "features").str.removeprefix("sg").str.rsplit("-", n=1).str[0]
    labels = labels.mask(labels.str.startswith("NTC-"), "NTC")
    guides = mmread("wtc/GSE176038_sgrna_counts.mtx.gz", spmatrix=True).tocsc()
    if guides.shape != (len(labels), len(cells)):
        raise ValueError("guide axes")
    top = np.asarray(guides.argmax(axis=0)).ravel()
    total = np.asarray(guides.sum(axis=0)).ravel()
    peak = np.asarray(guides.max(axis=0).toarray()).ravel()
    x = mmread("wtc/GSE176038_perturbseq_counts.mtx.gz", spmatrix=True).tocsc()
    genes = axis("perturbseq", "features")
    if x.shape != (len(genes), len(cells)) or not np.isfinite(x.data).all() or x.min()<0:
        raise ValueError("expression")
    x.eliminate_zeros()
    x.data.fill(1)
    for threshold in (0.8, 0.9):
        use = (peak >= 5) & (peak >= threshold*total)
        cats = pd.MultiIndex.from_arrays([labels.to_numpy()[top[use]], pools[use]])
        codes, groups = cats.factorize()
        count = np.bincount(codes)
        design = csr_matrix((np.ones(len(codes)), (np.flatnonzero(use), codes)),
                            shape=(len(cells),len(count)))
        hits = (design.T @ x.T).toarray()
        np.savez(f"wtc-{threshold}.npz", hits=hits, n=count, op=groups.get_level_values(0).to_numpy(str),
                 pool=groups.get_level_values(1).to_numpy(str), genes=genes.to_numpy(str))
        print(threshold, use.sum(), groups.get_level_values(1).unique(), flush=True)


def compare(threshold):
    a = np.load(f"wtc-{threshold}.npz")
    op, pool, count = a["op"], a["pool"], a["n"]
    genes = pd.Index(a["genes"])
    good = ~genes.duplicated(False)
    hits = a["hits"]
    baseline = {pool[i]: hits[i]/count[i] for i in np.flatnonzero(op == "NTC")}
    if set(baseline) != set(pool):
        raise ValueError("missing pool control")
    rows = []
    for split in ("Training", "Validation", "Test"):
        ctrl, truth, _, axis_h1, names = observed(split)
        keep = good & genes.isin(axis_h1)
        for i, name in enumerate(names):
            idx = np.flatnonzero(op == name)
            if not len(idx):
                continue
            use = keep & (genes != name)
            pos = pd.Index(axis_h1).get_indexer(genes[use])
            u = sum(hits[j, use] - count[j]*baseline[pool[j]][use] for j in idx)
            x = u/count[idx].sum()
            y = (truth[i]-ctrl)[pos]
            rows.append((name, split, count[idx].sum(), x, y))
        if split == "Training":
            train = [r for r in rows if r[1]=="Training"]
            beta = np.clip(sum(x@y for *_, x, y in train)/sum(x@x for *_, x, y in train), 0, 1)
    return [dict(threshold=threshold, target=name, split=split, cells=n, genes=len(x),
                 beta=beta, zero=np.mean(y*y), direct=np.mean((x-y)**2),
                 fitted=np.mean((beta*x-y)**2))
            for name,split,n,x,y in rows]


if __name__ == "__main__":
    import sys
    if "--reuse" not in sys.argv:
        collect()
    df = pd.DataFrame(compare(.8)+compare(.9))
    df.to_csv("wtc-transfer.tsv",sep="\t",index=False)
    print(df.groupby(["threshold","split"]).mean(numeric_only=True).to_string())
    print(df.query("threshold==0.8 and split!='Training'").to_string(index=False))
