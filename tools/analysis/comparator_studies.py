"""Paired comparisons on Norman double perturbations and independent IFN cohorts."""

from pathlib import Path
import numpy as np
import pandas as pd

from cytoweave.response_baselines import global_scale
from cytoweave.response_audit import metrics

if __package__:
    from .ifn_transfer import response, CELLS
else:
    from ifn_transfer import response, CELLS

ROOT = Path(__file__).resolve().parents[2] / "local-data"
SRC = ROOT / "phase2"
OUT = ROOT / "comparators"
METHODS = [
    "no_change",
    "additive_model",
    "cpa",
    "gears",
    "geneformer",
    "scbert",
    "scfoundation",
    "scgpt",
    "uce",
]


def paired_summary(wide, reference):
    if (
        wide.empty
        or not wide.columns.is_unique
        or not wide.index.is_unique
        or not np.isfinite(wide.to_numpy(float)).all()
    ):
        raise ValueError("require unique complete units")
    tol = 1e-10
    ref = wide[reference].to_numpy(float)
    out = {}
    for c in wide.columns:
        v = wide[c].to_numpy(float)
        d = ref - v
        n = len(v)
        jk = (d.sum() - d) / (n - 1) if n > 1 else np.array([np.nan])
        out[c] = dict(
            mean=v.mean(),
            gain=d.mean(),
            win=int(np.sum(d > tol)),
            loss=int(np.sum(d < -tol)),
            tie=int(np.sum(np.abs(d) <= tol)),
            delete_min=jk.min(),
            delete_max=jk.max(),
        )
    return (
        pd.DataFrame.from_dict(out, orient="index")
        .rename_axis("model")
        .reset_index()
        .assign(reference=reference)
    )


def split_norman(pairs, seed):
    pairs = sorted(pairs)
    if len(set(pairs)) != 124 or len(pairs) != 124:
        raise ValueError("pair panel")
    rng = np.random.RandomState(seed)
    train = rng.choice(pairs, 62, replace=False)
    remaining = np.setdiff1d(pairs, train)
    test = rng.choice(remaining, 31, replace=False)
    return train, test, np.setdiff1d(remaining, test)


def norman_panel(means):
    if (
        not means.index.is_unique
        or not means.columns.is_unique
        or not np.isfinite(means.values).all()
    ):
        raise ValueError("invalid expression")
    pairs = sorted(n for n in means.index if "ctrl" not in n and n != "LYL1+IER5L")
    ctrl = means.loc["ctrl"].values
    sel = np.argsort(-ctrl, kind="stable")[:1000]
    delta = means.iloc[:, sel].astype(float) - ctrl[sel].astype(float)
    arms = {}
    for name in means.index:
        if name != "ctrl" and "ctrl" in name:
            (g,) = [t for t in name.split("+") if t != "ctrl"]
            if g in arms:
                raise ValueError("duplicate arm")
            arms[g] = delta.loc[name].values
    x = []
    for pair in pairs:
        a, b = pair.split("+")
        if a not in arms or b not in arms:
            raise ValueError("missing single arm")
        x.append(arms[a] + arms[b])
    return pd.DataFrame(x, index=pairs), delta.loc[pairs]


def normalized_norman(means, published):
    x, y = norman_panel(means)
    full = published.pivot(
        index=["seed", "train", "perturbation"], columns="method", values="l2"
    )
    if (
        set(full.columns) != set(METHODS)
        or len(full) != 310
        or not np.isfinite(full.values).all()
        or (full.values < 0).any()
    ):
        raise ValueError("incomplete reference methods")
    rows, coefs = [], []
    for seed in range(1, 6):
        train, test, val = split_norman(x.index, seed)
        for mode, expected in (("test", test), ("val", val)):
            if set(full.loc[(seed, mode)].index) != set(expected):
                raise ValueError("split mismatch")
        scale = global_scale(x.loc[train].values, y.loc[train].values)
        coefs.append(dict(seed=seed, coefficient=scale))
        s = full.loc[(seed, "test")].loc[test, METHODS].copy()
        xx, yy = x.loc[test].values, y.loc[test].values
        for name, pred in [("no_change", 0.0), ("additive_model", xx)]:
            np.testing.assert_allclose(
                s[name], np.linalg.norm(yy - pred, axis=1), atol=1e-4, rtol=0
            )
        s["scaled_additive"] = np.linalg.norm(yy - scale * xx, axis=1)
        # Sensitivity only. Even the other training combinations containing
        # one of the two test genes cannot enter this coefficient.
        disjoint = []
        for q in test:
            keep = [r for r in train if set(q.split("+")).isdisjoint(r.split("+"))]
            if not keep:
                raise ValueError("no disjoint training combination")
            disjoint.append(global_scale(x.loc[keep].values, y.loc[keep].values))
        s["scaled_disjoint"] = np.linalg.norm(
            yy - np.asarray(disjoint)[:, None] * xx, axis=1
        )
        rows.append(s.reset_index().assign(seed=seed))
    return pd.concat(rows, ignore_index=True), pd.DataFrame(coefs)


def ifn_estimates(x):
    if x.ndim != 3 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("source must be donor by type by feature")
    loo = (x.sum(0) - x) / (len(x) - 1)
    mean = np.broadcast_to(x.mean((0, 1)), x.shape[1:])
    coeff = {}
    for name, p in [
        ("typed", loo),
        ("pooled", np.broadcast_to(loo.mean(1, keepdims=True), loo.shape)),
    ]:
        coeff[name] = global_scale(
            p.reshape(-1, x.shape[-1]), x.reshape(-1, x.shape[-1])
        )
    return (
        dict(
            median=np.median(x, axis=0),
            scaled_typed=x.mean(0) * coeff["typed"],
            scaled_pooled=mean * coeff["pooled"],
        ),
        coeff,
    )


def run_ifn():
    source = pd.read_table(SRC / "cross_source.tsv.gz")
    x, index = response(source, "common", 8, 17700)
    pred, coeff = ifn_estimates(x)
    genes = index.levels[2]
    cases = pd.read_table(SRC / "cross_cases.tsv.gz")
    reference = pd.read_table(SRC / "cross_scores.tsv.gz")
    rows = []
    for (donor, cell), frame in cases.groupby(["donor", "cell"]):
        f = frame.set_index("gene").loc[genes]
        if not f.index.equals(genes):
            raise ValueError("gene alignment")
        j = CELLS.index(cell)
        np.testing.assert_allclose(f.typed, x.mean(0)[j], rtol=0, atol=1e-9)
        for panel in ("all", "reactome", "jak"):
            mask = np.ones(len(f), bool) if panel == "all" else f[panel].to_numpy(bool)
            for name, p in pred.items():
                rows.append(
                    dict(
                        donor=donor,
                        cell=cell,
                        panel=panel,
                        model=name,
                        **metrics(f.actual.values[mask], p[j, mask]),
                    )
                )
    fields = [
        "donor",
        "cell",
        "panel",
        "model",
        "mse",
        "mae",
        "band_accuracy",
        "sign_accuracy",
        "spearman",
        "direction_n",
    ]
    result = pd.concat(
        [reference[fields], pd.DataFrame(rows)[fields]], ignore_index=True
    )
    if len(result) != 240 or result.duplicated(fields[:4]).any():
        raise ValueError("missing units")
    result.to_csv(OUT / "ifn_scores.tsv", sep="\t", index=False)
    pd.DataFrame([coeff]).to_csv(OUT / "ifn_fits.tsv", sep="\t", index=False)
    np.savez_compressed(
        OUT / "ifn_forecasts.npz",
        genes=genes.to_numpy(dtype=str),
        cell=np.array(CELLS),
        **pred,
    )
    print(coeff)
    print(np.sqrt(result.groupby(["panel", "model"]).mse.mean().unstack()).to_string())


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    means = pd.read_table(SRC / "norman_means.tsv.gz", index_col=0, dtype=None).astype(
        np.float32
    )
    pub = pd.read_table(ROOT / "paper-support/records.tsv").query(
        "dataset_name=='norman_from_scfoundation'"
    )
    rows, coef = normalized_norman(means, pub)
    by_id = rows.drop(columns="seed").groupby("perturbation").mean()
    if len(by_id) != 97:
        raise ValueError("unexpected test identities")
    rows.to_csv(OUT / "norman_scores.tsv", sep="\t", index=False)
    coef.to_csv(OUT / "norman_fits.tsv", sep="\t", index=False)
    by_id.to_csv(OUT / "norman_pairs.tsv", sep="\t")
    print(coef)
    print(paired_summary(by_id, "additive_model").to_string(index=False))
    run_ifn()


if __name__ == "__main__":
    run()
