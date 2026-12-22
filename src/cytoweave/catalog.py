"""Offline inference over fixed single-intervention catalogs. No network or pickle."""

import numpy as np


def predict_catalog(
    path, operations, *, context=None, components=False, allow_training=False
):
    if isinstance(operations, str):
        raise ValueError("pass a sequence of operation names")
    ops = list(operations)
    if not ops or not all(isinstance(t, str) and t for t in ops):
        raise ValueError("invalid operation")
    with np.load(path, allow_pickle=False) as f:
        ctx = str(f["context"])
        if context is not None and context != ctx:
            raise ValueError("context mismatch")
        names = f["operations"]
        labels = f["blocks"].tolist()
        genes = f["genes"]
        idx = {t: i for i, t in enumerate(names)}
        if (
            len(idx) != len(names)
            or len(set(labels)) != len(labels)
            or len(set(genes)) != len(genes)
        ):
            raise ValueError("duplicate coordinates")
        missing = set(ops) - set(idx)
        if missing:
            raise ValueError(f"outside catalog: {sorted(missing)}")
        q = np.array([idx[t] for t in ops])
        tr = f["train"]
        test = f["test"]
        present = f["present"]
        for split in (tr, test):
            if (
                split.ndim != 1
                or split.dtype.kind not in "iu"
                or not split.size
                or len(set(split)) != len(split)
                or split.min() < 0
                or split.max() >= len(names)
            ):
                raise ValueError("invalid catalog split")
        if (
            np.intersect1d(tr, test).size
            or not labels
            or not genes.size
            or present.shape != (len(labels), len(names))
            or present.dtype.kind != "b"
        ):
            raise ValueError("invalid catalog metadata")
        if not allow_training and np.isin(q, tr).any():
            raise ValueError("in-sample query, opt in explicitly")
        coef = f["coef"]
        b = f["intercept"]
        k = f["kernel"]
        if (
            k.shape != (len(labels), len(names), len(tr))
            or coef.shape != (len(tr), len(genes))
            or b.shape != (len(genes),)
            or not np.isfinite(k).all()
            or not np.isfinite(coef).all()
            or not np.isfinite(b).all()
        ):
            raise ValueError("invalid catalog")
        parts = {label: a[q] @ coef for label, a in zip(labels, k)}
        pred = b + sum(parts.values())
        if not components:
            return pred
        return dict(
            context=ctx,
            operations=ops,
            genes=genes,
            response=pred,
            intercept=b,
            contributions=parts,
            available=dict(zip(labels, present[:, q])),
        )
