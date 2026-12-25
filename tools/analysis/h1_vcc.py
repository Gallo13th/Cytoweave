"""Arc 2025 retrospective Test replay. No H1 response is used to fit predictions."""

from .h1_test import arc, D, C, KEY, raw, labels
from importlib.metadata import version
from pathlib import Path
import base64
import h5py, google_crc32c
import anndata as ad
import numpy as np
import pandas as pd
import polars as pl
from scipy.sparse import vstack
from cell_eval import MetricsEvaluator
from .h1_ranks import cached_de as pdex


def predict(alpha=None):
    if alpha is not None and not 0 <= alpha <= 1:
        raise ValueError("invalid mixture")
    tr = ad.read_h5ad(arc.OUT / "Training_sample.h5ad")
    source = sorted(set(tr.obs[KEY]) - {C})
    targets = sorted(pd.read_csv(raw / "pert_counts_Test.csv")[KEY])
    assert len(source) == 150 and len(targets) == 100 and not set(source) & set(targets)
    with h5py.File(raw / "adata_Training.h5ad") as h:
        idx = np.flatnonzero(labels(h) == C)
        rng = np.random.default_rng(arc.SEED)
        rng.shuffle(idx)
        ctrl = ad.io.sparse_dataset(h["X"])[np.sort(idx[:800])]
        np.testing.assert_array_equal(h["var/_index"].asstr()[:], tr.var_names)
    sets = arc.memberships()
    src = np.stack([np.flatnonzero(tr.obs[KEY] == g) for g in source])
    u = rng.random(400)
    j = rng.integers(16, size=400)
    for name in (["annotation", "mixture", "control"] if alpha is None else ["updated"]):
        blocks = []
        for g in targets:
            if name == "control":
                blocks.append(ctrl[:400])
            else:
                w = (
                    arc.neighbors(g, source, sets)
                    if name in ("annotation", "updated")
                    else np.ones(len(source)) / len(source)
                )
                if name == "updated":
                    w = np.maximum(0, 1 / len(source) + 2 * alpha * (w - 1 / len(source)))
                    w /= w.sum()
                blocks.append(tr.X[src[np.searchsorted(w.cumsum(), u), j]])
        x = vstack(blocks + [ctrl[400:]], format="csr")
        yield name, ad.AnnData(
            x,
            obs=pd.DataFrame(
                {KEY: np.repeat(targets + [C], 400)},
                index=[str(i) for i in range(x.shape[0])],
            ),
            var=tr.var.copy(),
        )


def score(alpha=None):
    assert version("cell-eval") == "0.8.2" and version("pdex") == "0.3.0"
    f = raw / "adata_Test.h5ad"
    crc = google_crc32c.Checksum()
    with f.open("rb") as stream:
        for b in iter(lambda: stream.read(8 << 20), b""):
            crc.update(b)
    assert base64.b64encode(crc.digest()).decode() == arc.CHECK["Test"][1]
    y = np.load("labels.npy")
    genes = np.load(D / "comparators/official_observed.npz")["genes"]
    real = ad.AnnData(
        np.load("norm.npy", mmap_mode="c"),
        obs=pd.DataFrame({KEY: y}, index=[str(i) for i in range(len(y))]),
        var=pd.DataFrame(index=genes),
    )
    print("real", real.shape, flush=True)
    de = pdex(real, groupby=KEY, reference=C, threads=8, is_log1p=True, epsilon=0.0)
    de.write_parquet("test.parquet")
    print("de", de.shape, flush=True)
    for name, p in predict(alpha):
        assert p.var_names.equals(real.var_names)
        dest = Path(name)
        dest.mkdir(exist_ok=True)
        ev = MetricsEvaluator(
            adata_real=real,
            adata_pred=p,
            de_real=de,
            control_pert=C,
            pert_col=KEY,
            num_threads=8,
            outdir=str(dest),
        )
        detail, summary = ev.compute(profile="vcc")
        assert len(detail) == 100
        detail.write_csv(dest / "detail.tsv", separator="\t")
        print(name, detail.select(pl.exclude("perturbation")).mean(), flush=True)


if __name__ == "__main__":
    score()
