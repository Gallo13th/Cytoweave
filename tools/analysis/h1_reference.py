"""Training-only normalized log summaries and disjoint control banks."""
import h5py
import numpy as np
from scipy.sparse import csr_matrix
from .h1_test import arc, C, raw, labels


def main():
    with h5py.File(raw / "adata_Training.h5ad") as f:
        genes = f["var/_index"].asstr()[:].astype(str)
        names, idx = np.unique(labels(f), return_inverse=True)
        sums = np.zeros((len(names), len(genes)))
        controls = []
        for start, x in arc.iter_blocks(f["X"]):
            n = x.shape[0]
            key = idx[start:start+n]
            x = x.astype(float)
            scale = 53912. / np.asarray(x.sum(1)).ravel()
            x.data = np.log1p(x.data * np.repeat(scale, np.diff(x.indptr)))
            m = csr_matrix((np.ones(n), (key, np.arange(n))), shape=(len(names), n))
            sums += (m @ x).toarray()
            controls.append(x[names[key]==C].astype("float32"))
            if start % 32768 == 0:
                print(start, flush=True)
        from scipy.sparse import vstack
        ctrl = vstack(controls, format="csr")
        perm = np.random.default_rng(42).permutation(ctrl.shape[0])
        np.save("bank.npy", ctrl[perm[:6000]].toarray())
        np.savez("reference.npz", genes=genes, names=names.astype(str),
                 mean=sums/np.bincount(idx)[:,None])


if __name__ == "__main__":
    main()
