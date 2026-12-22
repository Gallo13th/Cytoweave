"""Out-of-core audit of public Arc H1 data and local official scorer runs."""

from pathlib import Path
from dataclasses import replace
import argparse
import base64
import hashlib
import json
from importlib.metadata import version

import h5py
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "local-data/phase2/arc"
RAW = OUT.parent / "raw"
CONTROL = "non-targeting"
SEED = 20261217
CHECK = {
    "Test": (11950739168, "JMP5RQ=="),
    "Validation": (6928967541, "EendZg=="),
    "Training": (15482497461, "/Z0row=="),
}


def iter_blocks(X, chunk=1024):
    """Read raw rows from CSR H5AD or dense HDF5 without loading the full study."""
    if chunk < 1:
        raise ValueError("invalid block size")
    csr = isinstance(X, h5py.Group)
    if csr:
        if X.attrs["encoding-type"] != "csr_matrix":
            raise ValueError("CSR required")
        nr, nc = X.attrs["shape"]
        ptr = X["indptr"][:].astype(np.int64)
        if (
            len(ptr) != nr + 1
            or ptr[0] != 0
            or (np.diff(ptr) < 0).any()
            or ptr[-1] != len(X["indices"])
            or ptr[-1] != len(X["data"])
        ):
            raise ValueError("corrupt CSR")
    else:
        nr, nc = X.shape
    for start in range(0, nr, chunk):
        stop = min(nr, start + chunk)
        if csr:
            i, j = ptr[start], ptr[stop]
            idx = X["indices"][i:j]
            if len(idx) and (idx.min() < 0 or idx.max() >= nc):
                raise ValueError("index")
            x = sparse.csr_matrix(
                (X["data"][i:j], idx, ptr[start : stop + 1] - i),
                shape=(stop - start, nc),
            )
        else:
            x = sparse.csr_matrix(X[start:stop])
        if (
            not np.isfinite(x.data).all()
            or (x.data < 0).any()
            or (x.data != np.floor(x.data)).any()
        ):
            raise ValueError("expected raw counts")
        yield start, x


def aggregate(X, labels, levels, chunk=1024, *, selected=None):
    n, p = X.attrs["shape"] if isinstance(X, h5py.Group) else X.shape
    if len(labels) != n or not len(levels) or len(set(levels)) != len(levels):
        raise ValueError("label axis")
    codes = pd.Index(levels).get_indexer(labels)
    if min(codes) < 0:
        raise ValueError("unassigned row")
    counts = np.zeros((len(levels), p), dtype=np.int64)
    pieces = []
    for start, x in iter_blocks(X, chunk):
        block = codes[start : start + x.shape[0]]
        for k in np.unique(block):
            counts[k] += np.asarray(x[block == k].sum(axis=0, dtype=np.int64)).ravel()
        if selected is not None:
            pieces.append(x[selected[start : start + len(block)]])
    n_per = np.bincount(codes, minlength=len(levels))
    if selected is None:
        return counts, n_per
    return counts, n_per, sparse.vstack(pieces, format="csr")


def digest(path):
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


def extract(split):
    import google_crc32c
    import anndata as ad

    OUT.mkdir(exist_ok=True, parents=True)
    path = RAW / f"adata_{split}.h5ad"
    size, crc = CHECK[split]
    check = google_crc32c.Checksum()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(8 << 20), b""):
            check.update(data)
    if path.stat().st_size != size or base64.b64encode(check.digest()).decode() != crc:
        raise ValueError("Arc CRC32C mismatch")
    with h5py.File(path) as f:
        obs = ad.io.read_elem(f["obs"])
        genes = f["var/_index"].asstr()[:]
        if list(genes) != (RAW / "gene_names.csv").read_text().splitlines():
            raise ValueError("gene axis")
        labels = obs.target_gene.to_numpy()
        levels = sorted(set(labels))
        published = pd.read_csv(RAW / f"pert_counts_{split}.csv").set_index(
            "target_gene"
        )
        if set(levels) != (set(published.index) | {CONTROL}):
            raise ValueError("perturbation panel")
        rng = np.random.default_rng(SEED)
        selected = np.zeros(len(labels), bool)
        for name in levels:
            idx = np.flatnonzero(labels == name)
            if name != CONTROL and len(idx) != int(published.loc[name, "n_cells"]):
                raise ValueError(name)
            # Deterministic random draws for scorer replay, with separate control pools.
            cap = (800 if name == CONTROL else 256) if split == "Validation" else 16
            selected[rng.choice(idx, min(len(idx), cap), replace=False)] = True
        counts, n, x = aggregate(f["X"], labels, levels, selected=selected)
    np.savez_compressed(
        OUT / f"{split}_full.npz",
        counts=counts,
        n=n,
        groups=np.array(levels),
        genes=genes.astype(str),
    )
    obs.assign(selected=selected).to_csv(OUT / f"{split}_cells.tsv.gz", sep="\t")
    small = ad.AnnData(
        x, obs=obs.loc[selected, ["target_gene"]].copy(), var=pd.DataFrame(index=genes)
    )
    small.write_h5ad(OUT / f"{split}_sample.h5ad")
    print(split, len(labels), len(genes), x.shape, int(counts.sum()), flush=True)


def memberships():
    """External membership annotations, without any validation expression values."""
    root = OUT.parent.parent
    h = pd.read_table(
        root / "replicate-study/hgnc.tsv",
        usecols=["status", "symbol", "ensembl_gene_id"],
    )
    h = h[h.status == "Approved"].dropna().drop_duplicates("symbol", keep=False)
    ids = dict(zip(h.ensembl_gene_id, h.symbol))
    d = root / "knowledge"
    bp = pd.read_table(d / "go_terms.tsv").query("namespace=='biological_process'").term
    go = pd.read_table(d / "go_members.tsv.gz")
    go = go[go.term.isin(bp)]
    pathways = pd.read_table(d / "path_members.tsv").rename(columns={"path": "term"})
    allsets = pd.concat([go[["term", "id"]], pathways])
    return {ids[k]: set(z.term) for k, z in allsets.groupby("id") if k in ids}


def neighbors(query, source, annotations):
    a = annotations.get(query, set())

    def weight(s):
        b = annotations.get(s, set())
        return len(a & b) / max(1, len(a | b))

    w = np.array([weight(s) for s in source])
    if w.sum() == 0:
        return np.full(len(w), 1 / len(w))
    return 0.5 / len(w) + 0.5 * w / w.sum()


def score(year, model):
    import anndata as ad

    v = ad.read_h5ad(OUT / "Validation_sample.h5ad")
    ctrl = np.flatnonzero(v.obs.target_gene == CONTROL)
    pert = np.flatnonzero(v.obs.target_gene != CONTROL)
    rng = np.random.default_rng(SEED)
    rng.shuffle(ctrl)
    groups = sorted(set(v.obs.target_gene) - {CONTROL})
    if len(groups) != 50 or len(ctrl) != 800:
        raise ValueError("sample coverage")
    if model == "control":
        prototype = v.X[ctrl[:400]]
    elif model in ("mean", "annotation"):
        tr = ad.read_h5ad(OUT / "Training_sample.h5ad")
        if not tr.var_names.equals(v.var_names) or set(tr.obs.target_gene) & set(
            groups
        ):
            raise ValueError("overlap")
        # Draw equally weighted source operations, then one real cell per draw.
        source = sorted(set(tr.obs.target_gene) - {CONTROL})
        chosen = rng.choice(source, 400)
        prototype = tr.X[
            [rng.choice(np.flatnonzero(tr.obs.target_gene == g)) for g in chosen]
        ]
        if model == "annotation":
            annotations = memberships()
            weights = np.stack([neighbors(g, source, annotations) for g in groups])
            # Common random numbers across queries, to avoid independent rank noise.
            uniforms = rng.random(400)
            offsets = rng.integers(16, size=400)
            rows = np.stack([np.flatnonzero(tr.obs.target_gene == g) for g in source])
            selection = np.stack(
                [
                    rows[np.searchsorted(np.cumsum(w), uniforms), offsets]
                    for w in weights
                ]
            )
            prototype = tr.X[selection.ravel()]
            np.savez(
                OUT / "annotation_weights.npz",
                weights=weights,
                selection=selection,
                source=np.array(source),
                target=np.array(groups),
            )
    else:
        raise ValueError(model)
    dest = OUT / f"{year}_{model}"
    dest.mkdir(exist_ok=True)
    preds = np.concatenate([np.repeat(g, 400) for g in groups + [CONTROL]])
    pred = ad.AnnData(
        sparse.vstack(
            [prototype] * (1 if model == "annotation" else len(groups))
            + [v.X[ctrl[400:]]],
            format="csr",
        ),
        obs=pd.DataFrame(
            {"target_gene": pd.Categorical(preds)},
            index=[f"p{i}" for i in range(len(preds))],
        ),
        var=v.var.copy(),
    )
    sparse.save_npz(dest / "prototype.npz", prototype)
    real = v[np.r_[pert, ctrl[400:]]].copy()
    del v
    meta = dict(
        seed=SEED,
        model=model,
        version=version("cell-eval" if year == "2025" else "cell-eval2"),
        real=real.n_obs,
        pred=pred.n_obs,
        genes=real.n_vars,
        operations=len(groups),
        prototype=digest(dest / "prototype.npz"),
        de=version("pdex"),
    )
    print(meta, flush=True)
    del prototype
    if year == "2025":
        from cell_eval import MetricsEvaluator

        ev = MetricsEvaluator(
            adata_pred=pred,
            adata_real=real,
            control_pert=CONTROL,
            pert_col="target_gene",
            num_threads=4,
            outdir=str(dest / "raw"),
        )
        detail, summary = ev.compute(profile="vcc")
    else:
        from cell_eval2 import EvalConfig, compute_metrics, aggregate_metrics

        cfg = replace(
            EvalConfig.from_preset("vcc2026"),
            pert_col="target_gene",
            num_threads=4,
            device="cpu",
        )
        detail = compute_metrics(pred, real, config=cfg)
        summary = aggregate_metrics(detail)
    detail.write_csv(dest / "detail.tsv", separator="\t")
    summary.write_csv(dest / "summary.tsv", separator="\t")
    (dest / "meta.json").write_text(json.dumps(meta, indent=2))
    print(summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["Validation", "Training", "Test", "2025", "2026"])
    ap.add_argument(
        "--model", choices=["control", "mean", "annotation"], default="control"
    )
    args = ap.parse_args()
    if args.mode in CHECK:
        extract(args.mode)
    else:
        score(args.mode, args.model)
