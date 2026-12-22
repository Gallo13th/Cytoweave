"""Study-level evaluation. No input from a held-out response is used by a forecast."""

import argparse
import hashlib
from pathlib import Path
import tarfile

import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csc_matrix

from cytoweave.replicate_risk import context_fit
from cytoweave.response_audit import forecast, metrics, wasserstein_shift

if __package__:
    from . import ifn_transfer as old
else:
    import ifn_transfer as old

OUT = old.ROOT / "local-data/phase2"
RAW = OUT / "raw"
PANELS = ("all", "reactome", "jak")


def panels():
    ids, react = old.panel()
    ids = pd.Index(sorted(ids))
    jak = pd.read_table(old.ROOT / "local-data/knowledge/path_members.tsv")
    mask = {
        "all": np.ones(len(ids), bool),
        "reactome": ids.isin(react.id),
        "jak": ids.isin(jak.loc[jak.path == "hsa04630", "id"]),
    }
    if [v.sum() for v in mask.values()] != [17700, 67, 158] or not ids.is_unique:
        raise ValueError("different gene universe")
    return ids, mask


def save(name, frame):
    OUT.mkdir(exist_ok=True, parents=True)
    dest = OUT / (name + ".tsv.gz")
    frame.to_csv(
        dest,
        sep="\t",
        index=False,
        float_format="%.12g",
        compression={"method": "gzip", "compresslevel": 4, "mtime": 0},
    )
    return old.digest(dest)


def lock(name, frame):
    # Writing the same bytes on replay must never replace a different forecast.
    b = frame.to_csv(sep="\t", index=False, float_format="%.12g").encode()
    dest = OUT / (name + ".tsv")
    if dest.exists() and b != dest.read_bytes():
        raise ValueError("forecast changed " + name)
    OUT.mkdir(exist_ok=True, parents=True)
    if not dest.exists():
        dest.write_bytes(b)
    print(name, hashlib.sha256(b).hexdigest(), flush=True)
    return pd.read_table(dest)


def samples(ids, react):
    info = pd.read_table(old.EXT / "matrices.tsv")
    for r in info.itertuples():
        path = old.EXT / "h5" / Path(r.url).name
        if old.digest(path) != r.sha256:
            raise ValueError(r.gsm)
        cell, key, label = (
            ("B", "celltype.l1", b"B")
            if r.cell == "Bcell"
            else ("CD14", "celltype.l2", b"CD14 Mono")
        )
        with h5py.File(path) as h:
            m = h["matrix"]
            cols = np.flatnonzero(m["observations/" + key][:] == label)
            ix = pd.Index(m["features/id"].asstr()[:]).get_indexer(ids)
            if len(cols) != r.annotated or min(ix) < 0:
                raise ValueError("wrong target")
            x = csc_matrix(
                tuple(m[k][:] for k in ["data", "indices", "indptr"]),
                shape=tuple(m["shape"][:]),
            )[:, cols][ix, :]
            totals = np.asarray(x.sum(axis=0, dtype=np.int64)).ravel()
            ok = totals > 0
            raw = x[react, :][:, ok].T.toarray()
            counts = np.asarray(x.sum(axis=1, dtype=np.int64)).ravel()
            arm = {"IFNb": "stim", "none": "ctrl"}[r.arm]
            yield (r.donor, cell, arm), counts, raw, totals[ok], len(cols), r.gsm


def run_cross():
    ids, mask = panels()
    source = old.source((ids, pd.DataFrame(dict(id=ids, symbol=ids))), export=False)
    save("cross_source", source)
    y, _ = old.response(source, "common", 8, len(ids))
    f = context_fit(y)
    f["ode"] = np.stack([forecast(y[:, j], np.full(8, 6.0), 21.0) for j in range(2)])
    fc = lock(
        "cross_frozen",
        pd.DataFrame(
            dict(
                cell=np.repeat(old.CELLS, len(ids)),
                gene=np.tile(ids, 2),
                **{k: v.ravel() for k, v in f.items()},
            )
        ),
    )
    # Target controls enter only the marginal distribution evaluation.
    cells = {}
    inventory = []
    for key, counts, raw, depth, n, gsm in samples(ids, mask["reactome"]):
        if key in cells or not len(depth):
            raise ValueError("target arms")
        cells[key] = counts, np.log2(1 + 1e6 * raw / depth[:, None])
        inventory.append((*key, gsm, n, len(depth), int(counts.sum())))
        np.savez_compressed(
            OUT / (gsm + ".npz"),
            counts=raw,
            depth=depth,
            gene=ids[mask["reactome"]].to_numpy(dtype=str),
        )
    save(
        "cross_units",
        pd.DataFrame(
            inventory,
            columns=["donor", "cell", "arm", "gsm", "n", "positive_depth", "depth"],
        ),
    )
    rows = []
    cases = []
    dist = []
    donors = sorted({k[0] for k in cells})
    if len(donors) != 5 or len(cells) != 20:
        raise ValueError("incomplete study")
    for donor in donors:
        for cell in old.CELLS:
            a, u = cells[donor, cell, "ctrl"]
            b, v = cells[donor, cell, "stim"]
            obs = np.log2(1 + 1e6 * b / b.sum()) - np.log2(1 + 1e6 * a / a.sum())
            pred = fc[fc.cell == cell].reset_index(drop=True)
            if not np.array_equal(pred.gene, ids):
                raise ValueError("misaligned")
            cases.append(
                pred.assign(
                    donor=donor,
                    actual=obs,
                    ctrl=a,
                    stim=b,
                    reactome=mask["reactome"],
                    jak=mask["jak"],
                )
            )
            r = mask["reactome"]
            w = pd.DataFrame(dict(gene=ids[r], donor=donor, cell=cell))
            for name in f:
                p = pred[name].to_numpy()
                w[name] = wasserstein_shift(u, v, p[r])
                for panel, m in mask.items():
                    rows.append(
                        dict(
                            study="GSE306664",
                            donor=donor,
                            cell=cell,
                            time=21,
                            panel=panel,
                            model=name,
                            w1=w[name].mean() if panel == "reactome" else np.nan,
                            **metrics(obs[m], p[m]),
                        )
                    )
            dist.append(w)
    save("cross_cases", pd.concat(cases))
    save("cross_w1", pd.concat(dist))
    save("cross_scores", pd.DataFrame(rows))
    print(
        "cells",
        source.drop_duplicates(["donor", "cell", "arm"]).n.sum(),
        sum(i[-3] for i in inventory),
    )


def extract_time():
    names = pd.read_table(old.EXT / "screen.tsv").query("series=='GSE226572'")
    target = RAW / "time"
    target.mkdir(exist_ok=True)
    archive = RAW / "GSE226572_RAW.tar"
    if archive.exists():
        with tarfile.open(archive) as t:
            for r in names.itertuples():
                path = target / Path(r.url).name
                data = t.extractfile(path.name).read()
                if not path.exists():
                    path.write_bytes(data)
                elif path.read_bytes() != data:
                    raise ValueError("download mismatch")
    return names


def time_counts(names):
    ids, mask = panels()
    manifest = (
        pd.read_table(old.ROOT / "docs/math/phase2-sources.tsv")
        .query("gsm!='Arc2025'")
        .set_index("gsm")
    )
    if len(names) != 24 or set(names.gsm) != set(manifest.index):
        raise ValueError("time design")
    rows = []
    groups = {}
    for r in names.itertuples():
        p = RAW / "time" / Path(r.url).name
        if old.digest(p) != manifest.loc[r.gsm, "sha256"]:
            raise ValueError("time library changed")
        donor, label, *_ = r.title.split("_")
        hour = int(label.removesuffix("h"))
        with h5py.File(p) as h:
            m = h["matrix"]
            ix = pd.Index(m["features/id"].asstr()[:]).get_indexer(ids)
            if min(ix) < 0:
                raise ValueError(f"missing {sum(ix<0)} features")
            x = csc_matrix(
                tuple(m[k][:] for k in ["data", "indices", "indptr"]),
                shape=tuple(m["shape"][:]),
            )
            totals = np.asarray(x.sum(axis=0, dtype=np.int64)).ravel()
            n = int((totals >= 1000).sum())
            if n < 25:
                raise ValueError("too few passing barcodes")
            counts = np.asarray(
                x[:, totals >= 1000].sum(axis=1, dtype=np.int64)
            ).ravel()[ix]
            groups[donor, hour] = groups.get((donor, hour), 0) + counts
            rows.append(
                dict(
                    gsm=r.gsm,
                    donor=donor,
                    time=hour,
                    n=n,
                    raw=len(totals),
                    depth=int(counts.sum()),
                    sha256=old.digest(p),
                    url=r.url,
                )
            )
            np.save(OUT / (r.gsm + ".npy"), counts)
    save("time_units", pd.DataFrame(rows))
    return ids, mask, groups


def time_forecasts(early, targets=(12, 24, 36)):
    # donors x two earlier durations x features
    early = np.asarray(early, dtype=float)
    if early.ndim != 3 or early.shape[1] != 2 or not np.isfinite(early).all():
        raise ValueError("expected two early times")
    means = early.mean(1)
    shared = means.mean(0)
    return {
        (i, t): dict(
            zero=np.zeros_like(shared),
            pooled=shared,
            individual=means[i],
            shrink=(shared + means[i]) / 2,
            last=x[-1],
            ode=forecast(x, [2, 4], t),
        )
        for i, x in enumerate(early)
        for t in targets
    }


def run_time():
    ids, mask, groups = time_counts(extract_time())
    donors = ["D34", "D38", "D39"]

    def effect(d, t):
        v = groups[d, t]
        a = groups[d, 0]
        return np.log2(1 + 1e6 * v / v.sum()) - np.log2(1 + 1e6 * a / a.sum())

    train = np.stack([[effect(d, t) for t in [2, 4]] for d in donors])
    pred = time_forecasts(train)
    frozen = lock(
        "time_frozen",
        pd.concat(
            [
                pd.DataFrame(dict(donor=donors[i], time=t, gene=ids, **p))
                for (i, t), p in pred.items()
            ]
        ),
    )
    cases = []
    rows = []
    for (i, t), p in pred.items():
        d = donors[i]
        frame = frozen[(frozen.donor == d) & (frozen.time == t)].copy()
        obs = effect(d, t)
        frame["actual"] = obs
        cases.append(frame)
        for name in p:
            for panel, m in mask.items():
                rows.append(
                    dict(
                        study="GSE226572",
                        donor=d,
                        cell="PBMC_mixture",
                        time=t,
                        panel=panel,
                        model=name,
                        w1=np.nan,
                        **metrics(obs[m], frame[name].values[m]),
                    )
                )
    save("time_cases", pd.concat(cases))
    save("time_scores", pd.DataFrame(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["time", "cross"])
    (run_time if ap.parse_args().mode == "time" else run_cross)()
