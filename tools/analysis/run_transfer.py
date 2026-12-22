"""Separate paper reconstruction from four-context transfer evaluation."""

import hashlib
import numpy as np
import pandas as pd

from cytoweave.transfer import unit_rows, fit, select_alpha

if __package__:
    from .transfer_data import D, ROOT, PIE, SETS, screen, split, atlas, digest
    from .phase2_arc import memberships
else:
    from transfer_data import D, ROOT, PIE, SETS, screen, split, atlas, digest
    from phase2_arc import memberships

GRID = [0.01, 0.1, 1.0, 10.0, 100.0]


def functions(names, annotations):
    vocab = sorted(set().union(*(annotations.get(name, set()) for name in names)))
    keys = {q: i for i, q in enumerate(vocab)}
    x = np.zeros((len(names), len(vocab)))
    for i, q in enumerate(names):
        x[i, [keys[k] for k in annotations.get(q, ())]] = 1.0
    return unit_rows(x)


def train_models(parts, tr, te, y):
    # Test responses are not accepted by this function.
    if len(set(tr) & set(te)) or len(y) != len(tr) or len(set(tr)) != len(tr):
        raise ValueError("invalid split")
    pred = {
        "zero": np.zeros((len(te), y.shape[1])),
        "pooled": np.tile(y.mean(0), (len(te), 1)),
        "median": np.tile(np.median(y, axis=0), (len(te), 1)),
    }
    info = []
    for key, blocks in [("path", parts[:1]), ("source", parts[1:]), ("joint", parts)]:
        train = [p[tr] for p in blocks]
        alpha, loss = select_alpha(train, y, GRID)
        model = fit(train, y, alpha)
        pred[key], _ = model.predict([p[te] for p in blocks])
        info.extend(
            dict(model=key, alpha=a, loo=l, chosen=a == alpha)
            for a, l in zip(GRID, loss)
        )
    pred["masked"], _ = model.predict(
        [parts[0][te]] + [np.zeros_like(x[te]) for x in parts[1:]]
    )
    return pred, info, model


def run_papers(annotations):
    root = ROOT / "local-data/paper-support"
    pub = pd.read_table(root / "records.tsv")
    matched = pd.read_table(root / "matched.tsv")
    screens = {name: screen(name) for name in SETS}
    rows = []
    fits = []
    checks = []
    for name, d in screens.items():
        src = (
            "replogle_rpe1_essential"
            if name == "replogle_k562_essential"
            else "replogle_k562_essential"
        )
        source = screens[src]
        names = d.index
        path = functions(names, annotations)
        x = source.reindex(names, fill_value=0.0).values
        for seed in (1, 2):
            train, val, test = split(names, seed)
            obs = pub[(pub.dataset_name == name) & (pub.seed == seed)]
            tab = obs.pivot(
                index=["train", "perturbation"], columns="method", values="l2"
            )
            if len(tab.columns) != 7 or tab.isna().any().any():
                raise ValueError("missing paper scores")
            ids = tab.index.get_level_values("perturbation").str.removesuffix("+ctrl")
            for (mode, _), q in zip(tab.index, ids):
                if q not in (test if mode == "test" else val):
                    raise ValueError("paper split mismatch")
            tr = names.get_indexer(train)
            y = d.values[tr]
            paper = y.sum(0) / (len(tr) + 1)
            loss = np.linalg.norm(d.loc[ids].values - paper, axis=1)
            err = np.max(np.abs(tab["mean"].values - loss))
            checks.append(
                dict(
                    dataset=name,
                    seed=seed,
                    train_n=len(tr),
                    test_n=len(test),
                    check_n=len(tab),
                    max_error=err,
                )
            )
            print(checks[-1], flush=True)
            if err > 1e-4:
                raise ValueError("incompatible paper mean")
            tab = tab.loc["test"].copy()
            query = tab.index.str.removesuffix("+ctrl")
            te = names.get_indexer(query)
            pred, info, _ = train_models([path, unit_rows(x)], tr, te, y)
            fits.extend(dict(dataset=name, seed=seed, **r) for r in info)
            for model, p in pred.items():
                tab[model] = np.linalg.norm(d.values[te] - p, axis=1)
            ref = matched[
                (matched.dataset_name == name)
                & (matched.seed == seed)
                & (matched.train == "test")
                & matched.method.str.endswith("PertEmb")
            ]
            tab["paper_transfer"] = ref.set_index("perturbation").l2.reindex(tab.index)
            tab["source_present"] = query.isin(source.index)
            rows.append(
                tab.reset_index().assign(dataset=name, source_dataset=src, seed=seed)
            )
    pd.DataFrame(checks).to_csv(D / "parity.tsv", sep="\t", index=False)
    pd.DataFrame(fits).to_csv(D / "paper_cv.tsv", sep="\t", index=False)
    df = pd.concat(rows, ignore_index=True)
    df.to_csv(D / "paper_cases.tsv", sep="\t", index=False)
    methods = [
        c
        for c in df
        if c
        not in ["perturbation", "dataset", "source_dataset", "seed", "source_present"]
    ]
    stats = []
    for name, g in df.groupby("dataset"):
        for split_name, s in [
            ("all", g),
            ("matched", g.dropna(subset=["paper_transfer"])),
            ("seen", g[g.source_present]),
            ("unseen", g[~g.source_present]),
        ]:
            if s.empty:
                continue
            v = s.groupby("perturbation")[methods].mean()
            for k in methods:
                if s[k].isna().any():
                    continue
                stats.append(
                    dict(
                        dataset=name,
                        panel=split_name,
                        method=k,
                        n=len(v),
                        records=len(s),
                        l2=v[k].mean(),
                        gain=1 - v[k].mean() / v["mean"].mean(),
                        wins=int((v[k] < v["mean"]).sum()),
                    )
                )
    pd.DataFrame(stats).to_csv(D / "paper_summary.tsv", sep="\t", index=False)


def partition(names):
    return np.array(
        sorted(
            range(len(names)),
            key=lambda i: hashlib.sha256(names[i].encode()).hexdigest(),
        )
    )


def export_bundle(ctx, genes, names, train, test, parts, model, labels, suffix=""):
    # Precompute catalog cross-kernels, not gene-by-feature dense coefficients.
    kernel = np.stack([x @ z.T for x, z in zip(parts, model.blocks)])
    path = D / (ctx + suffix + "_model.npz")
    np.savez_compressed(
        path,
        kernel=kernel,
        intercept=model.intercept,
        coef=model.coef,
        alpha=model.alpha,
        genes=np.asarray(genes, dtype=str),
        operations=np.asarray(names, dtype=str),
        train=train,
        test=test,
        context=ctx,
        blocks=np.asarray(labels, dtype=str),
        present=np.stack([np.any(x != 0, axis=1) for x in parts]),
    )
    from cytoweave.catalog import predict_catalog

    pred = predict_catalog(path, names[test])
    return pred


def run_atlas(annotations):
    data, meta = atlas(PIE)
    tested = np.load(D / PIE / "tested.npy", mmap_mode="r").all(0)
    genes = np.array(meta["genes"])[tested]
    x = np.load(D / PIE / "delta_p.npy", mmap_mode="r")
    if x.shape != (len(data), len(tested)) or not np.isfinite(x[:, tested]).all():
        raise ValueError("response")
    panels = {
        c: pd.DataFrame(x[g.index][:, tested], index=g.op)
        for c, g in data.groupby("context")
    }
    stats = []
    fits = []
    choices = []
    for ctx, target in panels.items():
        names = target.index.to_numpy(str)
        order = partition(names)
        test = order[len(names) * 4 // 5 :]
        source_names = [c for c in panels if c != ctx]
        responses = [
            panels[c].reindex(names, fill_value=0.0).values for c in source_names
        ]
        seen = np.stack([target.index.isin(panels[c].index) for c in source_names]).sum(
            0
        )
        avg = sum(responses) / np.maximum(seen[:, None], 1)
        parts = [functions(names, annotations)] + [unit_rows(r) for r in responses]
        for size in [32, 128, 512]:
            train = order[:size]
            pred, info, model = train_models(
                parts, train, test, target.values[train].astype(float)
            )
            pred["direct"] = avg[test]
            # Post-hoc stronger baselines. Calibrate the source average on train only.
            u = avg[train].astype(float)
            z = u - u.mean(0)
            ytr = target.values[train].astype(float)
            num = (z * (ytr - ytr.mean(0))).sum(0)
            den = (z * z).sum(0)
            delta = avg[test] - u.mean(0)
            pred["scalar"] = ytr.mean(0) + delta * (
                num.sum() / den.sum() if den.sum() else 0.0
            )
            pred["gene"] = ytr.mean(0) + delta * np.divide(
                num, den, out=np.zeros_like(num), where=den > 1e-12
            )
            fits.extend(dict(context=ctx, n=size, **r) for r in info)
            if size == 512:
                actual = export_bundle(
                    ctx,
                    genes,
                    names,
                    train,
                    test,
                    parts,
                    model,
                    ["path"] + source_names,
                )
                np.testing.assert_allclose(actual, pred["joint"], rtol=0, atol=1e-9)
            # Exploratory selection. Inputs are the training LOO records alone.
            choice = min(info, key=lambda item: item["loo"])
            key = choice["model"]
            choices.append(dict(context=ctx, n=size, **choice))
            pred["selected"] = pred[key]
            if size == 512:
                subset = {
                    "path": slice(0, 1),
                    "source": slice(1, None),
                    "joint": slice(None),
                }[key]
                use = parts[subset]
                candidate = fit(
                    [u[train] for u in use], target.values[train], choice["alpha"]
                )
                restored = export_bundle(
                    ctx,
                    genes,
                    names,
                    train,
                    test,
                    use,
                    candidate,
                    (["path"] + source_names)[subset],
                    suffix="_selected",
                )
                np.testing.assert_allclose(restored, pred[key], atol=1e-9, rtol=0)
            y = target.values[test].astype(float)
            for k, p in pred.items():
                err = y - p
                stats.append(
                    pd.DataFrame(
                        dict(
                            context=ctx,
                            n=size,
                            op=names[test],
                            sources=seen[test],
                            method=k,
                            l2=np.linalg.norm(err, axis=1),
                            mse=np.mean(err**2, axis=1),
                            mae=np.mean(abs(err), axis=1),
                        )
                    )
                )
            print(ctx, size, len(test), flush=True)
    pd.DataFrame(choices).to_csv(D / "selection.tsv", sep="\t", index=False)
    pd.DataFrame(fits).to_csv(D / "atlas_cv.tsv", sep="\t", index=False)
    raw = pd.concat(stats, ignore_index=True)
    raw.to_csv(D / "atlas_cases.tsv", sep="\t", index=False)
    wide = raw.pivot(
        index=["context", "n", "op", "sources"], columns="method", values="l2"
    ).reset_index()
    summary = []
    for (ctx, n), g in wide.groupby(["context", "n"]):
        for label, v in [
            ("all", g),
            ("seen", g[g.sources > 0]),
            ("unseen", g[g.sources == 0]),
        ]:
            if v.empty:
                continue
            for k in raw.method.unique():
                summary.append(
                    dict(
                        context=ctx,
                        n=n,
                        panel=label,
                        count=len(v),
                        method=k,
                        l2=v[k].mean(),
                        gain=1 - v[k].mean() / v.pooled.mean(),
                        wins=int((v[k] < v.pooled).sum()),
                    )
                )
    pd.DataFrame(summary).to_csv(D / "atlas_summary.tsv", sep="\t", index=False)


def write_manifest():
    files = [
        ROOT / "docs/math/transfer-sources.tsv",
        ROOT / "local-data/replicate-study/hgnc.tsv",
        *(
            ROOT / "local-data/knowledge" / name
            for name in ["go_terms.tsv", "go_members.tsv.gz", "path_members.tsv"]
        ),
        ROOT / "src/cytoweave/transfer.py",
        ROOT / "src/cytoweave/catalog.py",
        ROOT / "tools/analysis/phase2_arc.py",
        ROOT / "tools/analysis/transfer_data.py",
        ROOT / "tools/analysis/run_transfer.py",
        D / "atlas_cv.tsv",
        D / "selection.tsv",
        *sorted(D.glob("*_model.npz")),
    ]
    pd.DataFrame(
        [dict(path=str(p.relative_to(ROOT)), sha256=digest(p)) for p in files]
    ).to_csv(D / "model_manifest.tsv", sep="\t", index=False)


if __name__ == "__main__":
    import sys

    a = memberships()
    if "paper" in sys.argv:
        run_papers(a)
    if "atlas" in sys.argv:
        run_atlas(a)
        write_manifest()
