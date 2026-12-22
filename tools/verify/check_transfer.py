"""Verify pinned inputs, selection and replay of both catalog variants offline."""

from html.parser import HTMLParser
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.analysis.transfer_data import D, PIE, atlas, verify, digest
from tools.analysis.run_transfer import partition
from cytoweave.catalog import predict_catalog


class Links(HTMLParser):
    def handle_starttag(self, tag, attrs):
        if tag == "a":
            path = D / dict(attrs)["href"]
            if not path.is_file():
                raise FileNotFoundError(path)


def read(name):
    return pd.read_table(D / (name + ".tsv"))


def check():
    verify()
    manifest = read("model_manifest")
    assert manifest.path.str.endswith("_model.npz").sum() == 8
    for item in manifest.itertuples():
        if digest(ROOT / item.path) != item.sha256:
            raise ValueError(item.path)
    p = read("parity")
    assert len(p) == 6 and p.check_n.sum() == 723 and (p.max_error < 1e-4).all()
    paper = read("paper_cases")
    assert (
        len(paper) == 570
        and not paper.duplicated(["dataset", "seed", "perturbation"]).any()
    )
    assert paper.groupby("dataset").perturbation.nunique().to_list() == [31, 182, 288]
    a, m = atlas(PIE)
    extra = atlas("x_atlas_orion")[0]
    assert (
        len(a) == 5459 and len(extra) == 13284 and len(set(a.op) & set(extra.op)) == 707
    )
    obs = np.load(D / PIE / "delta_p.npy", mmap_mode="r")
    rows = read("atlas_cases")
    scores = rows.pivot(index=["context", "n", "op"], columns="method", values="l2")
    assert scores.shape == (1093 * 3, 11) and np.isfinite(scores.values).all()
    cv = read("atlas_cv")
    selected = read("selection").set_index(["context", "n"])
    ext = read("extra_cases")
    assert len(ext) == 2186 and not ext.duplicated(["context", "op", "model"]).any()
    assert ext.covered.sum() == 1004 and np.isfinite(ext.extended).all()
    for ctx, g in a.groupby("context"):
        names = g.op.to_numpy(str)
        order = partition(names)
        test = order[len(names) * 4 // 5 :]
        y = obs[g.index[test]].astype(float)
        for n in [32, 128, 512]:
            q = scores.loc[(ctx, n)].loc[names[test]]
            v = cv[(cv.context == ctx) & (cv.n == n)]
            chosen = selected.loc[(ctx, n)]
            assert (
                len(v) == 15
                and chosen.model == v.loc[v.loo.idxmin(), "model"]
                and chosen.loo == v.loo.min()
            )
            np.testing.assert_allclose(q.selected, q[chosen.model])
            ref = obs[g.index[order[:n]]].astype(float).mean(0)
            np.testing.assert_allclose(q.pooled, np.linalg.norm(y - ref, axis=1))
        for key in ("joint", "source"):
            e = (
                ext[(ext.context == ctx) & (ext.model == key)]
                .set_index("op")
                .loc[names[test]]
            )
            np.testing.assert_allclose(e.original, q[key])
            np.testing.assert_equal(
                e.covered.to_numpy(), np.isin(names[test], extra.op)
            )
        for suffix, key in [("", "joint"), ("_selected", "selected")]:
            path = D / (ctx + suffix + "_model.npz")
            with np.load(path, allow_pickle=False) as f:
                np.testing.assert_equal(f["train"], order[:512])
                np.testing.assert_equal(f["test"], test)
                np.testing.assert_equal(f["genes"], m["genes"])
                np.testing.assert_equal(f["operations"], names)
                assert ctx not in f["blocks"]
            r = predict_catalog(path, names[test], context=ctx, components=True)
            np.testing.assert_allclose(
                r["response"], r["intercept"] + sum(r["contributions"].values())
            )
            np.testing.assert_allclose(
                q[key], np.linalg.norm(y - r["response"], axis=1), rtol=0, atol=1e-9
            )
    Links().feed((D / "index.html").read_text())
    cells = json.loads((D / "study.ipynb").read_text())["cells"]
    assert all(
        c["execution_count"]
        and not any(o["output_type"] == "error" for o in c["outputs"])
        for c in cells
        if c["cell_type"] == "code"
    )
    print(
        "Verified 723 reference rows, 570 paper cases and 1,093 predictions per variant."
    )


if __name__ == "__main__":
    check()
