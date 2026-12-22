"""H1 mean-profile baselines in cell-eval's observation space. No DE inference."""

from importlib.metadata import version
import argparse
import json

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from cell_eval._baseline import _build_pert_baseline
from cell_eval._types import PerturbationAnndataPair
from cell_eval.metrics._anndata import mae, discrimination_score

from comparator_arc import predict, OUT, ARC, CONTROL, RAW, memberships, fingerprint
from phase2_arc import iter_blocks

KEY = "target_gene"


def group_means(x, labels, names, target):
    codes = pd.Index(names).get_indexer(labels)
    if min(codes) < 0 or len(np.unique(codes)) != len(names):
        raise ValueError("unmatched groups")
    sums = np.zeros(
        (len(names), x.shape[1] if hasattr(x, "shape") else x.attrs["shape"][1])
    )
    for start, block in iter_blocks(x):
        tmp = ad.AnnData(block)
        sc.pp.normalize_total(tmp, target_sum=target)
        sc.pp.log1p(tmp)
        m = tmp.n_obs
        membership = sparse.csr_matrix(
            (np.ones(m), (codes[start : start + m], np.arange(m))),
            shape=(len(names), m),
        )
        sums += (membership @ tmp.X).toarray()
    return sums / np.bincount(codes)[:, None]


def obj(matrix, labels, genes):
    return ad.AnnData(
        matrix,
        obs=pd.DataFrame({KEY: labels}, index=[f"r{i}" for i in range(len(labels))]),
        var=pd.DataFrame(index=genes),
    )


def scores(real, pred):
    pair = PerturbationAnndataPair(
        real=real, pred=pred, pert_col=KEY, control_pert=CONTROL
    )
    return pd.DataFrame(
        {
            "mae": mae(pair),
            "discrimination_score_l1": discrimination_score(pair, metric="l1"),
        }
    )


def check_small():
    with h5py.File(ARC / "Training_sample.h5ad") as h:
        obs = ad.io.read_elem(h["obs"])
        names = np.unique(obs[KEY].to_numpy(str))
        genes = ad.io.read_elem(h["var"]).index.values
        x = h["X"]
        cells = ad.io.read_elem(x)
        target = np.median(np.asarray(cells.sum(1)).ravel())
        values = group_means(x, obs[KEY], names, target)
    a = obj(cells, obs[KEY].to_numpy(), genes)
    sc.pp.normalize_total(a)
    sc.pp.log1p(a)
    b = obj(values, names, genes)
    np.testing.assert_allclose(
        _build_pert_baseline(a, KEY, CONTROL),
        _build_pert_baseline(b, KEY, CONTROL),
        rtol=0,
        atol=1e-5,
    )
    # Make a nontrivial and reproducible comparison on a small set.
    labels = np.r_[names[:7], names[-1:]]
    a = a[a.obs[KEY].isin(labels)].copy()
    b = b[b.obs[KEY].isin(labels)].copy()
    p = b.copy()
    p.X[:-1] = np.roll(p.X[:-1], 1, axis=0)
    pd.testing.assert_frame_equal(scores(a, p), scores(b, p), atol=1e-5, rtol=0)
    print("Official baseline, MAE and L1 check passed", flush=True)


def full(tag):
    bulk = np.load(ARC / f"{tag}_full.npz")
    with h5py.File(RAW / f"adata_{tag}.h5ad") as h:
        genes = ad.io.read_elem(h["var"]).index.to_numpy(str)
        labels = ad.io.read_elem(h["obs"])[KEY].to_numpy(str)
        np.testing.assert_array_equal(bulk["genes"], genes)
        x = h["X"]
        depths = np.concatenate(
            [
                np.asarray(block.sum(1, dtype=np.int64)).ravel()
                for _, block in iter_blocks(x)
            ]
        )
        if depths.min() <= 0 or depths.sum() != bulk["counts"].sum():
            raise ValueError("inconsistent library sizes")
        median = float(np.median(depths))
        print(tag, len(labels), median, flush=True)
        names = bulk["groups"]
        m = group_means(x, labels, names, median)
        return m, names, genes, median


def freeze():
    check_small()
    m, names, genes, median = full("Training")
    source = names[names != CONTROL]
    ctrl = m[names == CONTROL][0]
    targets = np.load(OUT / "arc_frozen.npz")["targets"]
    pred, meta = predict(m[names != CONTROL] - ctrl, source, targets, memberships())
    # The default implementation averages all group means, including controls.
    base = _build_pert_baseline(obj(m, names, genes), KEY, CONTROL)
    np.testing.assert_allclose(base, m.mean(0), atol=1e-9)
    data = {k: ctrl + v for k, v in pred.items()}
    data.update(
        official_mean=np.tile(base, (len(targets), 1)),
        control=ctrl,
        targets=targets,
        genes=genes,
    )
    meta.update(median=median, digest=fingerprint(data))
    lock = OUT / "official_frozen.json"
    dest = OUT / "official_frozen.npz"
    if lock.exists() or dest.exists():
        with np.load(dest) as old:
            for k, x in data.items():
                if x.dtype.kind == "U":
                    np.testing.assert_array_equal(old[k], x)
                else:
                    np.testing.assert_allclose(old[k], x, atol=1e-10, rtol=0)
        return
    np.savez_compressed(dest, **data)
    lock.write_text(json.dumps(meta, indent=2))
    print(meta, flush=True)


def score():
    d = dict(np.load(OUT / "official_frozen.npz"))
    if (
        fingerprint(d)
        != json.loads((OUT / "official_frozen.json").read_text())["digest"]
    ):
        raise ValueError("lock mismatch")
    ctrl, t, g = [d.pop(k) for k in ("control", "targets", "genes")]
    m, names, genes, median = full("Test")
    np.testing.assert_array_equal(g, genes)
    np.testing.assert_array_equal(t, names[names != CONTROL])
    real = obj(m, names, g)
    np.savez_compressed(
        OUT / "official_observed.npz", means=m, groups=names, genes=genes, median=median
    )
    rows = []
    for k, raw in d.items():
        v = np.maximum(0, raw)
        pred = obj(np.vstack([v, ctrl]), np.r_[t, np.array([CONTROL])], g)
        frame = scores(real, pred)
        np.testing.assert_allclose(
            frame.loc[t, "mae"], np.abs(v - m[names != CONTROL]).mean(1)
        )
        frame.loc[t, "raw_mae"] = np.abs(raw - m[names != CONTROL]).mean(1)
        frame.loc[t, "negatives"] = (raw < 0).sum(1)
        rows.append(frame.assign(model=k))
    table = pd.concat(rows).rename_axis("perturbation").reset_index()
    table.to_csv(OUT / "official_scores.tsv", index=False, sep="\t")
    print(table.groupby("model").mean(numeric_only=True))


if __name__ == "__main__":
    if version("cell-eval") != "0.8.2":
        raise ValueError("check official scoring version")
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["freeze", "score"])
    (freeze if ap.parse_args().mode == "freeze" else score)()
