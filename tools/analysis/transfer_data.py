"""Pinned public-data acquisition and audited condition aggregates."""

import argparse, hashlib, json, pickletools, shutil, zipfile
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "local-data/transfer"
PIE = "replogle_nadig_essential"
SETS = {
    "adamson": "6154417",
    "replogle_k562_essential": "7458695",
    "replogle_rpe1_essential": "7458694",
}


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(download=False):
    import requests

    for r in pd.read_table(ROOT / "docs/math/transfer-sources.tsv").itertuples():
        p = D / r.file
        if download and not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".partial")
            with (
                requests.get(r.url, stream=True, timeout=180) as response,
                tmp.open("wb") as f,
            ):
                response.raise_for_status()
                for chunk in response.iter_content(2**20):
                    f.write(chunk)
            if digest(tmp) != r.sha256:
                raise ValueError(p)
            tmp.replace(p)
        if digest(p) != r.sha256:
            raise ValueError(p)


def vocabulary():
    # Parse only literal data opcodes from two hash-pinned GEARS files. Never unpickle.
    (payload,) = [
        v
        for op, v, _ in pickletools.genops((D / "6934320.pkl").read_bytes())
        if op.name == "BINBYTES"
    ]
    genes = set(np.frombuffer(payload, dtype="<U14"))
    keys = set()
    last = None
    for op, v, _ in pickletools.genops((D / "6153417.pkl").read_bytes()):
        if op.name == "SHORT_BINUNICODE":
            last = v
        if op.name == "EMPTY_SET":
            keys.add(last)
    if len(keys) != 66749 or len(genes) != 9976:
        raise ValueError("unexpected GEARS schema")
    return genes & keys


def rpe1_support(name, supported, labels, total, n):
    """Reconstruct the historic split using public IDs and validation scores only."""
    from itertools import combinations

    ref = pd.read_table(ROOT / "local-data/paper-support/records.tsv")
    ref = ref[(ref.dataset_name == name) & (ref.method == "mean")].copy()
    ref["op"] = ref.perturbation.str.removesuffix("+ctrl")
    all_ops = {t.removesuffix("+ctrl") for t in labels if t != "ctrl"}
    base, missing = sorted(all_ops & supported), sorted(all_ops - supported)
    if len(missing) != 10 or len(ref) != 413:
        raise ValueError("unexpected RPE1 support or panel")
    mean = pd.DataFrame(
        total / n[:, None], index=[t.removesuffix("+ctrl") for t in labels]
    )
    x = mean.iloc[:, np.argsort(-mean.loc["ctrl"].values, kind="stable")[:1000]]
    groups = list(ref.groupby(["seed", "train"]))
    records = []
    for size in range(len(missing) + 1):
        # RandomState samples indices, so compute the split once per candidate size.
        indices = {seed: split(range(len(base) + size), seed) for seed in [1, 2]}
        for subset in combinations(missing, size):
            pool = np.array(sorted(base + list(subset)))
            if not all(
                set(g.op).issubset(pool[indices[seed][1 if mode == "val" else 2]])
                for (seed, mode), g in groups
            ):
                continue
            for seed, (train, _, _) in indices.items():
                val = ref[(ref.train == "val") & (ref.seed == seed)]
                mu = x.loc[list(pool[train]) + ["ctrl"]].mean(0)
                loss = np.linalg.norm(x.loc[val.op] - mu, axis=1)
                records.append(
                    dict(
                        extra=",".join(subset),
                        seed=seed,
                        validation_max_error=np.max(abs(loss - val.l2.values)),
                    )
                )
    result = pd.DataFrame(records)
    result.to_csv(D / "rpe1_support.tsv", sep="\t", index=False)
    errors = result.groupby("extra").validation_max_error.max()
    if list(errors[errors <= 1e-4].index) != ["C9orf16"]:
        raise ValueError("historical RPE1 support no longer unique")
    return supported | {"C9orf16"}


def load_screen(name, supported):
    file = SETS[name]
    p = D / (file + ".h5ad")
    with zipfile.ZipFile(D / (file + ".zip")) as z:
        member = name + "/perturb_processed.h5ad"
        if not p.exists():
            tmp = p.with_suffix(".extract")
            with z.open(member) as x, tmp.open("wb") as f:
                shutil.copyfileobj(x, f, 1 << 20)
            tmp.replace(p)
        import zlib

        crc = 0
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(8 << 20), b""):
                crc = zlib.crc32(chunk, crc)
        if crc != z.getinfo(member).CRC:
            raise ValueError("extracted matrix changed")
    with h5py.File(p) as h:
        obs = h["obs"]
        legacy = "__categories" in obs
        labels = obs[
            "__categories/condition" if legacy else "condition/categories"
        ].asstr()[:]
        codes = obs["condition" if legacy else "condition/codes"][:]
        x = h["X"]
        if (
            codes.min() < 0
            or codes.max() >= len(labels)
            or x.attrs["encoding-type"] != "csr_matrix"
        ):
            raise ValueError("invalid H5AD")
        var = h["var/gene_name"]
        if isinstance(var, h5py.Group):
            keys = var["codes"][:]
            if keys.min() < 0:
                raise ValueError("missing gene")
            genes = var["categories"].asstr()[:][keys]
        else:
            genes = var.asstr()[:]
        total = np.zeros((len(labels), len(genes)))
        ptr = x["indptr"][:]
        for start in range(0, len(codes), 2048):
            stop = min(len(codes), start + 2048)
            sl = slice(ptr[start], ptr[stop])
            block = csr_matrix(
                (x["data"][sl], x["indices"][sl], ptr[start : stop + 1] - ptr[start]),
                shape=(stop - start, len(genes)),
            )
            rows = csr_matrix(
                (np.ones(stop - start), (codes[start:stop], np.arange(stop - start))),
                shape=(len(labels), stop - start),
            )
            total += (rows @ block).toarray()
    n = np.bincount(codes, minlength=len(labels))
    if name == "replogle_rpe1_essential":
        supported = rpe1_support(name, supported, labels, total, n)
    keep = (n > 0) & np.array(
        [t == "ctrl" or t.removesuffix("+ctrl") in supported for t in labels]
    )
    values = pd.DataFrame(
        total[keep] / n[keep, None], index=labels[keep], columns=genes
    )
    if not values.index.is_unique or not np.isfinite(values.values).all():
        raise ValueError("panel")
    np.savez_compressed(
        D / (name + ".npz"),
        groups=np.asarray(values.index, dtype=str),
        genes=genes.astype(str),
        n=n[keep],
        mean=values.values,
    )
    return dict(
        dataset=name,
        cells=int(n.sum()),
        retained=int(n[keep].sum()),
        operations=int(keep.sum() - 1),
        genes=len(genes),
    )


def split(names, seed):
    def sample(pool, frac):
        return sorted(
            np.random.RandomState(seed).choice(
                sorted(pool), int(len(pool) * frac), replace=False
            )
        )

    pool = sample(names, 0.75)
    train = sample(pool, 0.9)
    return train, sorted(set(pool) - set(train)), sorted(set(names) - set(pool))


def screen(name):
    with np.load(D / (name + ".npz")) as f:
        g = f["groups"]
        x = f["mean"]
        ctrl = x[g == "ctrl"][0]
        sel = np.argsort(-ctrl, kind="stable")[:1000]
        return pd.DataFrame(
            (x[g != "ctrl"] - ctrl)[:, sel],
            index=[t.removesuffix("+ctrl") for t in g if t != "ctrl"],
            columns=f["genes"][sel],
        ).sort_index()


def atlas(name):
    p = D / name
    m = json.loads((p / "meta.json").read_text())

    def axis(key):
        return np.array(sorted(m[key], key=m[key].get))

    c = np.load(p / "ctx_ids.npy")
    t = np.load(p / "pert_ids.npy")
    if not (len(c) == len(t) == m["num_rows"]) or min(c) < 0 or min(t) < 0:
        raise ValueError(name)
    a = pd.DataFrame(dict(context=axis("context_to_id")[c], op=axis("pert_to_id")[t]))
    if a.duplicated().any():
        raise ValueError("duplicate condition")
    return a, m


def inventory():
    rows = []
    anchor = set(atlas(PIE)[0].op)
    for key in (PIE, "x_atlas_orion", "jiang", "arc_vcc_25", "tahoe100m"):
        a, m = atlas(key)
        counts = a.groupby("op").context.nunique()
        rows.append(
            dict(
                source=key,
                unit=m["pert_kind"],
                contexts=a.context.nunique(),
                genes=len(m["genes"]),
                pairs=len(a),
                operations=len(counts),
                shared=int((counts >= 2).sum()),
                all_contexts=int((counts == a.context.nunique()).sum()),
                symbols_in_anchor=(
                    len(set(a.op) & anchor) if m["pert_kind"] == "gene" else None
                ),
                response=key in (PIE, "x_atlas_orion"),
            )
        )
    pd.DataFrame(rows).to_csv(D / "inventory.tsv", index=False, sep="\t")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    verify(ap.parse_args().fetch)
    inventory()
    pd.DataFrame([load_screen(n, vocabulary()) for n in SETS]).to_csv(
        D / "screens.tsv", sep="\t", index=False
    )
