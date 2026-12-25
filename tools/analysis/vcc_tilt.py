"""Generate integer count predictions using H1 training controls only."""
from pathlib import Path
import sys
from importlib.metadata import version

import anndata as ad
from cell_eval import MetricsEvaluator
import h5py
import numpy as np
import pandas as pd
import polars as pl
from scipy.sparse import csr_matrix, vstack

from cytoweave.mass_tilt import tilt, round_counts
from cytoweave.detection import detection, allocate
from .h1_test import C, KEY, D, arc, raw, labels


def generate(model):
    hurdle = model in ("elastic", "unit", "elastic_path")
    source_model = ("path" if model == "elastic_path" else "both") if hurdle else model
    with np.load(source_model+".npz") as a:
        targets, genes, weights = a["targets"], a["genes"], a["log_weight"]
    rng = np.random.default_rng(arc.SEED)
    with h5py.File(raw / "adata_Training.h5ad") as h:
        idx = np.flatnonzero(labels(h) == C)
        rng.shuffle(idx)
        rows = ad.io.sparse_dataset(h["X"])[np.sort(idx[:800])].toarray()
        np.testing.assert_array_equal(h["var/_index"].asstr()[:], genes)
    if weights.shape != (100, len(genes)) or len(set(targets)) != 100:
        raise ValueError("prediction panel")
    # Same randomized order and offsets across models. Independent sample for controls.
    order = rng.permutation(len(genes))
    inv = np.argsort(order)
    source = rows[:400, order]
    if hurdle:
        params = np.load("elasticity.npz")
        np.testing.assert_array_equal(params["genes"], genes)
        p0 = params["p0"][order]
        beta = 1. if model == "unit" else params["beta"][order]
        extra = np.random.default_rng(arc.SEED+1)
        key = -source.astype(float) + extra.random(source.shape)
        ranks = key.argsort(axis=0).argsort(axis=0).astype(np.int16)
        depth = source.sum(axis=1, dtype=float)
        pooled = source.sum(axis=0, dtype=float)
        records = []
    blocks = []
    for t, w in zip(targets, weights):
        if hurdle:
            prob = detection(p0, w[order], beta)
            k = np.floor(len(source)*prob + extra.random(len(prob))).astype(int)
            mass = tilt(pooled[None, :], w[order])[0]
            counts = allocate(source, ranks, k, mass, rng.random(len(source)))
            np.testing.assert_array_equal((counts>0).sum(0), k)
            records.append(dict(target=t, on=((counts>0)&(source==0)).sum(),
                                off=((counts==0)&(source>0)).sum(),
                                shortfall=np.maximum(k-mass, 0).sum()/depth.sum(),
                                mass_error=np.abs(counts.sum(0)-mass).sum()/depth.sum()))
            b = counts[:, inv]
        else:
            z = tilt(source, w[order])
            b = round_counts(z, rng.random(len(z)))[:, inv]
        np.testing.assert_array_equal(b.sum(1), source.sum(1))
        blocks.append(csr_matrix(b.astype(np.float32)))
    if hurdle:
        pd.DataFrame(records).to_csv(model+"-changes.tsv", sep="\t", index=False)
    matrix = vstack(blocks + [csr_matrix(rows[400:])], format="csr")
    return ad.AnnData(matrix, obs=pd.DataFrame(
        {KEY: np.repeat(targets.tolist() + [C], 400)},
        index=[str(i) for i in range(matrix.shape[0])]), var=pd.DataFrame(index=genes))


def main(model, fast):
    if version("cell-eval") != "0.8.2" or version("pdex") != "0.3.0":
        raise ValueError("wrong scorer")
    pred = generate(model)
    print("generated", model, pred.shape, flush=True)
    genes = np.load(D / "comparators/official_observed.npz")["genes"]
    np.testing.assert_array_equal(pred.var_names, genes)
    y = np.load(fast / "labels.npy")
    real = ad.AnnData(np.load(fast / "norm.npy", mmap_mode="c"),
                      obs=pd.DataFrame({KEY: y}, index=[str(i) for i in range(len(y))]),
                      var=pd.DataFrame(index=genes))
    ev = MetricsEvaluator(adata_real=real, adata_pred=pred,
                          de_real=pl.read_parquet(fast / "test.parquet"),
                          control_pert=C, pert_col=KEY, num_threads=6, outdir=model)
    detail, _ = ev.compute(profile="vcc")
    if len(detail) != 100:
        raise ValueError("incomplete results")
    detail.write_csv(Path(model) / "detail.tsv", separator="\t")
    print(model, detail.select(pl.exclude("perturbation")).mean())


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
