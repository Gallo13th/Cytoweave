"""Rebuild Norman Fig. 1a baseline L2 scores from scFoundation observations."""

import hashlib
from pathlib import Path
import shutil
from zipfile import ZipFile
import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

OUT = Path(__file__).resolve().parents[2] / "local-data/phase2"
SHA = "11c65bdd626129185b6e940aca83c26af584c709d5089bbbb6faa92cc7d6ae9b"
MEMBER = "scFoundation/GEARS/data/gse133344_k562gi_oe_pert227_84986_19264_withtotalcount.h5ad"


def evaluate(means, queries, k=1000):
    if (
        not means.index.is_unique
        or not means.columns.is_unique
        or "ctrl" not in means.index
        or not 1 <= k <= means.shape[1]
        or not np.isfinite(means.values).all()
    ):
        raise ValueError("invalid panel")

    def key(label):
        return tuple(sorted(x for x in label.split("+") if x != "ctrl"))

    idx = {key(s): s for s in means.index}
    if len(idx) != len(means):
        raise ValueError("ambiguous aliases")
    selected = np.argsort(-means.loc["ctrl"].values, kind="stable")[:k]
    values = {
        key(label): v[selected].astype(float)
        for label, v in zip(means.index, means.values)
    }
    ctrl = values[()]
    rows = []
    for q in queries.perturbation:
        pair = key(q)
        if len(pair) != 2 or pair not in idx:
            raise ValueError("missing combination")
        a, b = pair
        if (a,) not in values or (b,) not in values:
            raise ValueError("missing single")
        obs = values[pair]
        prediction = values[(a,)] + values[(b,)] - ctrl
        rows.append((np.linalg.norm(obs - ctrl), np.linalg.norm(obs - prediction)))
    return pd.DataFrame(rows, columns=["no_change", "additive_model"])


def run():
    raw = OUT / "raw"
    src = raw / "norman.zip"
    with src.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("Norman source changed")
    p = raw / "norman.h5ad"
    with ZipFile(src) as z, z.open(MEMBER) as stream, p.open("wb") as f:
        shutil.copyfileobj(stream, f, 1 << 20)
    with h5py.File(p) as h:
        labels = h["obs/condition/categories"].asstr()[:]
        codes = h["obs/condition/codes"][:]
        genes = h["var/gene_name"].asstr()[:]
        x = h["X"]
        if (
            x.attrs["encoding-type"] != "csr_matrix"
            or min(codes) < 0
            or tuple(x.attrs["shape"]) != (84986, 19264)
        ):
            raise ValueError("unexpected data")
        m = csr_matrix(
            tuple(x[k][:] for k in ["data", "indices", "indptr"]),
            shape=tuple(x.attrs["shape"]),
        )
        means = pd.DataFrame(
            np.stack(
                [np.asarray(m[codes == i].mean(0)).ravel() for i in range(len(labels))]
            ),
            index=labels,
            columns=genes,
        )
        del m
    means.to_csv(OUT / "norman_means.tsv.gz", sep="\t")
    published = pd.read_table(OUT.parent / "paper-support/records.tsv")
    data = (
        published.query("dataset_name=='norman_from_scfoundation'")
        .pivot(index=["seed", "train", "perturbation"], columns="method", values="l2")
        .reset_index()
    )
    pairs = [s for s in labels if "ctrl" not in s and s != "LYL1+IER5L"]
    if len(pairs) != 124:
        raise ValueError("double combinations")
    for seed, g in data.groupby("seed"):
        rng = np.random.RandomState(seed)
        train = rng.choice(sorted(pairs), len(pairs) // 2, replace=False)
        held = np.setdiff1d(pairs, train)
        test = rng.choice(held, len(held) // 2, replace=False)
        if set(g.perturbation) != set(held) or set(
            g[g.train == "test"].perturbation
        ) != set(test):
            raise ValueError("split mismatch")
    actual = evaluate(means, data)
    result = data[["seed", "train", "perturbation"]].copy()
    for method in actual:
        result[method] = actual[method]
        result[method + "_reported"] = data[method]
        diff = (actual[method] - data[method]).abs()
        print(
            method,
            len(diff),
            actual[method].mean(),
            data[method].mean(),
            diff.max(),
            flush=True,
        )
    result.to_csv(OUT / "norman_reproduction.tsv", index=False, sep="\t")
    np.testing.assert_allclose(
        actual.values, data[actual.columns].values, rtol=0, atol=1e-4
    )


if __name__ == "__main__":
    run()
