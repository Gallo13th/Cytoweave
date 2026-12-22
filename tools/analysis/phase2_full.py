"""Run cell-eval vcc with externally computed DE and sufficient statistics.

Only the 2025 vcc profile, whose non-DE metrics use group means, is supported.
Validate the blocked computation against direct evaluation on the same rows.
"""

import argparse
import tempfile
from importlib.metadata import version
import numpy as np
import pandas as pd
import polars as pl
import anndata as ad
from cell_eval import MetricsEvaluator
from cell_eval._types import PerturbationAnndataPair
from pdex import pdex
from scipy.stats import false_discovery_control
import h5py
import scanpy as sc
from phase2_arc import RAW, OUT, CONTROL, SEED, iter_blocks


def prepare(sample):
    path = OUT / "Validation_sample.h5ad" if sample else RAW / "adata_Validation.h5ad"
    tag = "check" if sample else "full"
    with h5py.File(path) as h, tempfile.TemporaryDirectory(dir=OUT) as temp:
        obs = ad.io.read_elem(h["obs"])
        genes = ad.io.read_elem(h["var"]).index.to_numpy(dtype=str)
        if sample:
            controls = np.flatnonzero(obs.target_gene == CONTROL)
            np.random.default_rng(SEED).shuffle(controls)
            keep = np.r_[np.flatnonzero(obs.target_gene != CONTROL), controls[400:]]
        else:
            keep = np.arange(len(obs))
        x = h["X"]
        depths = np.concatenate(
            [np.asarray(block.sum(1)).ravel() for _, block in iter_blocks(x)]
        )
        median = float(np.median(depths[keep]))
        if depths.min() <= 0:
            raise ValueError("empty cell")
        # Normalize with the global median and original full-gene row totals.
        disk = np.memmap(
            temp + "/norm", dtype="float32", mode="w+", shape=(len(obs), len(genes))
        )
        for start, block in iter_blocks(x):
            tmp = ad.AnnData(block)
            sc.pp.normalize_total(tmp, target_sum=median)
            sc.pp.log1p(tmp)
            disk[start : start + block.shape[0]] = tmp.X.toarray()
        disk.flush()
        print(tag, len(keep), median, flush=True)
        bulks = []
        frames = []
        for k in range(0, len(genes), 512):
            part = ad.AnnData(
                disk[keep, k : k + 512],
                obs=obs.iloc[keep].copy(),
                var=pd.DataFrame(index=genes[k : k + 512]),
            )
            names, bulk = PerturbationAnndataPair._bulk_anndata(part, "target_gene")
            if bulks and list(names) != list(order):
                raise ValueError("column group mismatch")
            order = names
            bulks.append(bulk)
            frames.append(
                pdex(
                    part,
                    groupby="target_gene",
                    reference=CONTROL,
                    threads=4,
                    is_log1p=True,
                    epsilon=0.0,
                )
            )
            print(tag, k, flush=True)
        del disk
    # pdex applies BH separately by target. Restore its full gene family here.
    df = pl.concat(frames).sort("target", maintain_order=True)
    df = df.with_columns(
        pl.col("p_value")
        .map_batches(
            lambda s: pl.Series(false_discovery_control(s.to_numpy())),
            return_dtype=pl.Float64,
        )
        .over("target")
        .alias("fdr")
    )
    df.write_parquet(OUT / f"{tag}_de.parquet")
    np.savez(
        OUT / f"{tag}_bulk.npz",
        genes=genes.astype(str),
        levels=order.astype(str),
        mean=np.hstack(bulks),
        n=len(keep),
        median=median,
    )


def score(sample, model):
    tag = "check" if sample else "full"
    data = np.load(OUT / f"{tag}_bulk.npz")
    de = pl.read_parquet(OUT / f"{tag}_de.parquet")
    direct = OUT / ("2025_" + model)
    base = ad.read_h5ad(OUT / "Validation_sample.h5ad")
    ctrl = np.flatnonzero(base.obs.target_gene == CONTROL)
    np.random.default_rng(SEED).shuffle(ctrl)
    from scipy.sparse import load_npz, vstack

    prototype = load_npz(direct / "prototype.npz")
    xx = ad.AnnData(
        vstack(
            [prototype] * (1 if model == "annotation" else 50) + [base.X[ctrl[400:]]],
            format="csr",
        )
    )
    del prototype, base
    sc.pp.normalize_total(xx)
    sc.pp.log1p(xx)
    xx.obs["target_gene"] = np.repeat(data["levels"], 400)
    keys, avg = PerturbationAnndataPair._bulk_anndata(xx, "target_gene")
    if not np.array_equal(keys, data["levels"]) or keys[-1] != CONTROL:
        raise ValueError("group mismatch")

    def obj(x):
        return ad.AnnData(
            x,
            obs=pd.DataFrame({"target_gene": keys}, index=keys),
            var=pd.DataFrame(index=data["genes"]),
        )

    dest = OUT / f"2025_{tag}_{model}"
    dest.mkdir(exist_ok=True)
    pred_de = pl.read_csv(
        direct / "raw/pred_de.csv",
        schema_overrides={"target": pl.String, "feature": pl.String},
    )
    ev = MetricsEvaluator(
        adata_real=obj(data["mean"]),
        adata_pred=obj(avg),
        de_real=de,
        de_pred=pred_de,
        control_pert=CONTROL,
        pert_col="target_gene",
        num_threads=4,
        outdir=str(dest / "raw"),
    )
    detail, summary = ev.compute(profile="vcc")
    if sample:
        expected = (
            pd.read_table(direct / "detail.tsv").set_index("perturbation").sort_index()
        )
        actual = detail.to_pandas().set_index("perturbation").sort_index()
        if not actual.index.equals(expected.index):
            raise ValueError("different targets")
        print("maximum error", (actual - expected).abs().max())
        np.testing.assert_allclose(
            actual[expected.columns].values, expected.values, atol=1e-6, rtol=0
        )
    detail.write_csv(dest / "detail.tsv", separator="\t")
    summary.write_csv(dest / "summary.tsv", separator="\t")
    print(tag, model, summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument(
        "--model", choices=["control", "mean", "annotation"], default="control"
    )
    args = parser.parse_args()
    if version("cell-eval") != "0.8.2":
        raise RuntimeError("rerun parity tests for this version")
    if args.prepare:
        prepare(args.sample)
    score(args.sample, args.model)
