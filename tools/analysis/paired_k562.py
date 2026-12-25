"""GSE330222 split pools. Run in a directory with geo/ and the pinned manifest."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.spatial.distance import cdist

TARGETS = ["DDX6", "GEMIN5", "GFI1B"]
GROUPS = TARGETS + ["NTC"]


def pool(parse):
    prefix = "GSM9721529_parse_" if parse else "GSM9721527_10x_"

    def path(s):
        return Path("geo", prefix + s + ".gz")

    a = pd.read_csv(path("guide_assignment.csv"))
    if parse:
        cells = pd.read_csv(path("cell_metadata.csv"))
        ids = cells.bc_wells
        genes = pd.read_csv(path("all_genes.csv")).gene_id.str.split(".").str[0]
        single = a[~a.bc_wells.duplicated(keep=False)].set_index("bc_wells").guide
        matrix = mmread(path("matrix.mtx"), spmatrix=True).tocsr()
        np.testing.assert_array_equal(matrix.getnnz(axis=1), cells.gene_count)
    else:
        ids = pd.read_table(path("barcodes.tsv"), header=None)[0]
        f = pd.read_table(path("features.tsv"), header=None)
        genes = f[0].where(f[2] == "Gene Expression")
        single = a[a.num_features == 1].set_index("cell_barcode").feature_call
        matrix = mmread(path("matrix.mtx"), spmatrix=True).T.tocsr()
    if matrix.shape != (len(ids), len(genes)) or not ids.is_unique or not single.index.is_unique:
        raise ValueError("axes")
    missing = single.index.difference(ids).tolist()
    if missing != (["06_89_96__s2"] if parse else []):
        raise ValueError("unexpected orphan barcode")
    single = single.drop(missing)
    if not single.str.fullmatch(
        r"(?:DDX6|GEMIN5|GFI1B|NTC)_\d+"
    ).all():
        raise ValueError("assignments")
    group = ids.map(single).str.split("_").str[0]
    print(prefix, len(ids), group.value_counts(dropna=False).to_dict())
    keep = genes.notna() & ~genes.duplicated(keep=False)
    frame = {}
    for g in GROUPS:
        select = group.eq(g).fillna(False).to_numpy()
        if not select.any():
            raise ValueError(g)
        frame[g] = np.asarray(matrix[select].sum(axis=0)).ravel()[keep]
    return pd.DataFrame(frame, index=genes[keep].to_numpy())


def checked_pools():
    manifest = Path(__file__).resolve().parents[2] / "docs/audit/gse330222.tsv"
    for item in pd.read_table(manifest).itertuples():
        path = Path("geo", Path(item.url).name)
        with path.open("rb") as f:
            if path.stat().st_size != item.bytes or hashlib.file_digest(f, "sha256").hexdigest() != item.sha256:
                raise ValueError(path)
    return pool(False), pool(True)


def main():
    x, y = checked_pools()
    common = x.index.intersection(y.index)
    mask = ["ENSG00000110367", "ENSG00000082516", "ENSG00000165702"]
    if not set(mask).issubset(common):
        raise ValueError("missing targets")
    print("shared", len(common))

    def delta(frame):
        counts = frame.loc[common]
        if (counts.sum() <= 0).any():
            raise ValueError("depth")
        b = np.log1p(50000 * counts / counts.sum())
        return b[TARGETS].sub(b.NTC, axis=0).drop(index=mask).T.to_numpy()

    a, b = map(delta, (x, y))
    distances = cdist(a, b, "cosine")
    if not np.isfinite(distances).all():
        raise ValueError("zero effect")
    print("cosine similarity", 1 - distances)
    for d in (distances, distances.T):
        diag = d.diagonal()[:, None]
        print("retrieval", 1 - ((d < diag).sum(1) + ((d == diag).sum(1) - 1) / 2) / (len(d) - 1))
    print("blind L1 floor", np.abs(a - b).mean(axis=1) / 2)
    for source, target in ((a, b), (b, a)):
        for name, pred in (("transfer", source), ("zero", np.zeros_like(source)),
                           ("source mean", source.mean(axis=0))):
            print(name, np.abs(pred - target).mean(axis=1))


if __name__ == "__main__":
    main()
