"""Source-only forecast lock and external IFN panel scoring, chapter 14."""
import argparse
import gzip
import hashlib
from pathlib import Path
import tarfile

import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.sparse import csc_matrix
from scipy.stats import spearmanr

from cytoweave.replicate_risk import context_fit
from cytoweave.prediction_bounds import gain_terms
if __package__:
    from .replicate_study import FILES, save
    from .screen_studies import digest
else:
    from replicate_study import FILES, save
    from screen_studies import digest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT/"local-data/replicate-study"
EXT = ROOT/"local-data/study-screen"
OUT = ROOT/"local-data/ifn-transfer"
LOCK = ROOT/"docs/math/ifn-forecast.tsv"
CELLS = ["B", "CD14"]
MODES = ["common", "full"]
MODELS = ["pooled", "typed", "shrink", "zero"]


def panel():
    for name, expected in [
        ("common", "bdacd5a2b2788d4dc793ac6957b52a81944cb8fecfec93c870592dd12f9632c3"),
        ("pathway", "1a97ef85a28214cb7fa4356dd8301bc9a50d1b29ec1743131ab846559ca3c295"),
        ("matrices", "5194394321566ba272884c3d07e8d9fb7b308e9606d7ab1a22901455e8dac311")]:
        if digest(EXT/(name+".tsv")) != expected:
            raise ValueError("changed study design: "+name)
    return pd.read_table(EXT/"common.tsv").id, pd.read_table(EXT/"pathway.tsv").query("common==1").sort_values("symbol")


def records(matrix, ids, cols, design, donor, cell, arm, gsm):
    common, genes = design
    idx = pd.Index(ids)
    counts, depth, full = aggregate(matrix, cols, idx.get_indexer(common), idx.get_indexer(genes.id))
    if len(cols) < 25 or depth <= 0:
        raise ValueError("incomplete donor arm")
    return pd.DataFrame(dict(donor=str(donor), cell=cell, arm=arm, gsm=gsm, n=len(cols),
                             gene=genes.symbol.values, count=counts, common=depth, full=full))


def source(design, *, export=True):
    for name, sha in FILES.items():
        if name.startswith("GSE") and digest(SRC/name) != sha:
            raise ValueError("source changed")
    ids = pd.read_table(SRC/"GSE96583_batch2.genes.tsv.gz", header=None)[0]
    meta = pd.read_table(SRC/"GSE96583_batch2.total.tsne.df.tsv.gz")
    rows = []
    with tarfile.open(SRC/"GSE96583_RAW.tar") as archive:
        for gsm, suffix, arm in [("GSM2560248", "2.1", "ctrl"), ("GSM2560249", "2.2", "stim")]:
            batch = meta.loc[meta.stim == arm]
            with gzip.open(archive.extractfile(gsm+"_barcodes.tsv.gz"), "rt") as stream:
                codes = stream.read().splitlines()
            if codes != [s[:-1] if s.endswith("-11") else s for s in batch.index]:
                raise ValueError("barcode mismatch")
            with gzip.open(archive.extractfile(gsm+"_"+suffix+".mtx.gz")) as stream:
                matrix = mmread(stream).tocsc()
            for (donor, label), ix in batch.groupby(["ind", "cell"]).indices.items():
                cell = {"B cells":"B", "CD14+ Monocytes":"CD14"}.get(label)
                if cell:
                    cols = ix[batch.iloc[ix].multiplets.values=="singlet"]
                    rows.append(records(matrix, ids, cols, design, donor, cell, arm, gsm))
    frame = pd.concat(rows, ignore_index=True)
    return save(OUT, "source", frame) if export else frame


def response(frame, mode, n, features=67):
    y = np.log2(1+1e6*frame["count"]/frame[mode])
    wide = frame.assign(y=y).pivot(index=["donor", "cell", "gene"], columns="arm", values="y").sort_index()
    if (list(wide.columns) != ["ctrl", "stim"] or len(wide) != n*2*features or wide.isna().any().any()
            or wide.index.levshape != (n, 2, features) or list(wide.index.levels[1]) != CELLS):
        raise ValueError("incomplete paired panel")
    return (wide.stim-wide.ctrl).to_numpy().reshape(n, 2, features), wide.index


def freeze():
    OUT.mkdir(exist_ok=True)
    design = panel()
    frame = source(design)
    rows = []
    for mode in MODES:
        x, index = response(frame, mode, 8)
        pred = context_fit(x)
        rows.append(pd.DataFrame(dict(mode=mode, cell=index[:134].get_level_values("cell"),
                                      gene=index[:134].get_level_values("gene"),
                                      **{k:v.ravel() for k,v in pred.items()})))
    data = pd.concat(rows).to_csv(sep="\t", index=False, float_format="%.12g").encode()
    if data != LOCK.read_bytes():
        raise ValueError("prediction differs from frozen version")
    (OUT/"forecast.tsv").write_bytes(data)
    print("Forecast SHA-256", digest(LOCK))


def aggregate(matrix, cols, common, panel):
    """Aggregate a CSC count matrix in int64 before any reduction."""
    def indices(x, bound):
        a = np.asarray(x)
        if (a.ndim != 1 or not a.size or a.dtype.kind not in "iu" or a.min() < 0
                or a.max() >= bound or len(np.unique(a)) != len(a)):
            raise ValueError("invalid panel or sample indices")
        return a

    cols = indices(cols, matrix.shape[1])
    common = indices(common, matrix.shape[0])
    panel = indices(panel, matrix.shape[0])
    if not np.isin(panel, common).all():
        raise ValueError("panel must be within shared features")
    sub = matrix[:, cols]
    if sub.data.dtype.kind not in "iuf" or not np.isfinite(sub.data).all() or (sub.data < 0).any():
        raise ValueError("invalid count")
    m = sub.astype(np.int64, copy=False)
    if not np.array_equal(m.data, sub.data):
        raise ValueError("nonintegral count")
    totals = np.asarray(m.sum(axis=1)).ravel()
    return totals[panel], int(totals[common].sum()), int(totals.sum())


def external(design, *, export=True):
    import h5py
    rows = []
    for r in pd.read_table(EXT/"matrices.tsv").itertuples():
        path = EXT/"h5"/Path(r.url).name
        if digest(path) != r.sha256:
            raise ValueError("changed H5 "+r.gsm)
        cell, key, label = (("B", "celltype.l1", b"B") if r.cell == "Bcell"
                            else ("CD14", "celltype.l2", b"CD14 Mono"))
        with h5py.File(path) as f:
            m = f["matrix"]
            cols = np.flatnonzero(m["observations/"+key][:] == label)
            if len(cols) != r.annotated:
                raise ValueError("annotation mismatch")
            x = csc_matrix(tuple(m[k][:] for k in ["data", "indices", "indptr"]), shape=tuple(m["shape"][:]))
            rows.append(records(x, m["features/id"].asstr()[:], cols, design, r.donor, cell,
                                {"IFNb":"stim", "none":"ctrl"}[r.arm], r.gsm))
            del x
    frame = pd.concat(rows, ignore_index=True)
    return save(OUT, "target", frame) if export else frame


def scores(y, pred):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    if (y.ndim != 3 or not y.size or pred.shape != y.shape[1:]
            or not np.isfinite(y).all() or not np.isfinite(pred).all()):
        raise ValueError("unaligned scores")
    sq = (y-pred)**2
    rank = np.full(y.shape[:2], np.nan)
    for i, j in np.ndindex(rank.shape):
        if np.ptp(y[i,j]) and np.ptp(pred[j]):
            rank[i,j] = spearmanr(y[i,j], pred[j]).statistic
    return np.sqrt(sq.mean()), sq.mean(axis=(1,2)), rank


def components(y, p):
    """Per-row level, spread and centered-pattern error across genes."""
    y, p = np.broadcast_arrays(y, p)
    level = (y.mean(-1)-p.mean(-1))**2
    spread = (y.std(-1)-p.std(-1))**2
    a = y-y.mean(-1, keepdims=True)
    b = p-p.mean(-1, keepdims=True)
    pattern = 2*(y.std(-1)*p.std(-1)-(a*b).mean(-1))
    np.testing.assert_allclose(level+spread+pattern, ((y-p)**2).mean(-1), atol=1e-12)
    return level, spread, pattern


def evaluate():
    expected = "d41d760004c3112d717f2b5e25f1ed292d9c151b42365a92dab163ce0e72922a"
    data = LOCK.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected or (OUT/"forecast.tsv").read_bytes() != data:
        raise ValueError("invalid forecast lock")
    forecast = pd.read_table(LOCK)
    target = external(panel())
    summary, detail, units = [], [], []
    for mode in MODES:
        y, idx = response(target, mode, 5)
        frame = idx.to_frame(index=False).assign(depth=mode, actual=y.ravel())
        pred = forecast[forecast["mode"]==mode]
        if not pred[["cell","gene"]].reset_index(drop=True).equals(frame[["cell","gene"]].iloc[:134]):
            raise ValueError("misaligned target")
        for model in MODELS:
            frame[model] = np.tile(pred[model].values, len(y))
        detail.append(frame)
        for group, js in [("all",[0,1]), ("B",[0]), ("CD14",[1])]:
            metrics = {}
            for model in MODELS:
                p = pred[model].values.reshape(2,67)[js]
                metrics[model] = scores(y[:,js], p)
                rmse, mse, rho = metrics[model]
                base = "typed" if model == "shrink" else "pooled"
                br, bm, _ = metrics[base]
                b = pred[base].values.reshape(2,67)[js]
                terms = gain_terms(y[:,js], np.broadcast_to(b,y[:,js].shape), np.broadcast_to(p,y[:,js].shape))
                np.testing.assert_allclose(terms["gain"], br**2-rmse**2, atol=1e-12)
                summary.append(dict(depth=mode, cell=group, model=model, baseline=base, rmse=rmse,
                                    reduction=1-rmse/br, wins=int(sum(mse<bm)),
                                    rho=np.nanmean(rho) if np.isfinite(rho).any() else np.nan,
                                    missing=int(np.isnan(rho).sum()), **terms))
                parts = components(y[:,js], p)
                for i, donor in enumerate(idx.levels[0]):
                    units.append(dict(depth=mode, cell=group, model=model, donor=donor, mse=mse[i],
                                      baseline=base, gain=bm[i]-mse[i], rho=rho[i].mean(),
                                      level=parts[0][i].mean(), spread=parts[1][i].mean(),
                                      pattern=parts[2][i].mean()))
    save(OUT, "cases", pd.concat(detail, ignore_index=True))
    save(OUT, "units", pd.DataFrame(units))
    return save(OUT, "summary", pd.DataFrame(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "evaluate"])
    if parser.parse_args().stage == "freeze":
        freeze()
    else:
        print(evaluate().round(4).to_string(index=False))
