"""Full Arc H1 test. Use only published target names and training cells to predict."""

import os
from pathlib import Path
import h5py, numpy as np, pandas as pd
from scipy import sparse
from tools.analysis import phase2_arc as arc

D = Path(os.environ["D"])
arc.OUT = D / "phase2/arc"
raw = D / "phase2/raw"
KEY = "target_gene"
C = arc.CONTROL


def labels(h):
    c = h["obs/target_gene"]
    return c["categories"].asstr()[:][c["codes"][:]]


def prepare():
    real = np.load(D / "comparators/official_observed.npz")
    with h5py.File(raw / "adata_Test.h5ad") as h:
        y = labels(h)
        genes = h["var/_index"].asstr()[:]
        np.testing.assert_array_equal(genes, real["genes"])
        assert len(y) == 170846 and len(genes) == 18080
        counts = pd.read_csv(raw / "pert_counts_Test.csv").set_index(KEY)
        assert counts.n_cells.to_dict() == pd.Series(y[y != C]).value_counts().to_dict()
        mat = np.lib.format.open_memmap(
            "norm.npy", "w+", np.float32, (len(y), len(genes))
        )
        depths = []
        for start, b in arc.iter_blocks(h["X"]):
            depth = np.asarray(b.sum(1)).ravel()
            depths.extend(depth)
            b = b.astype("float32")
            b.data /= np.repeat(
                (depth / float(real["median"])).astype("float32"), np.diff(b.indptr)
            )
            np.log1p(b.data, out=b.data)
            mat[start : start + b.shape[0]] = b.toarray()
        assert (
            min(depths) > 0
            and np.median(depths) == real["median"]
            and sum(map(int, depths)) == 9757503157
        )
        mat.flush()
        np.save("labels.npy", y.astype(str))
        print("normalized", mat.shape, flush=True)


if __name__ == "__main__":
    prepare()
