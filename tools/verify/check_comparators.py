"""Offline acceptance checks for the H1, Norman and IFN real-data comparisons."""

import json
import sqlite3
from contextlib import closing
from html.parser import HTMLParser
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "local-data/comparators"


class Links(HTMLParser):
    def handle_starttag(self, tag, attrs):
        if tag == "a":
            link = OUT / dict(attrs)["href"]
            if not link.is_file():
                raise FileNotFoundError(link)


def check(db):
    if db.execute("pragma integrity_check").fetchone() != ("ok",):
        raise ValueError("database")
    for table, expected in {
        "arc_scores": 1600,
        "norman_pairs": 97,
        "norman_scores": 155,
        "official_scores": 900,
        "ifn_scores": 240,
        "alignment": 8,
    }.items():
        if db.execute("SELECT COUNT(*) FROM " + table).fetchone() != (expected,):
            raise ValueError(table)
    raw = (
        pd.read_table(OUT.parent / "paper-support/records.tsv")
        .query("dataset_name=='norman_from_scfoundation' and train=='test'")
        .pivot(index=["seed", "perturbation"], columns="method", values="l2")
    )
    scores = pd.read_sql("select * from norman_scores", db).set_index(
        ["seed", "perturbation"]
    )
    pd.testing.assert_frame_equal(
        scores[raw.columns].sort_index(), raw.sort_index(), check_names=False
    )
    w = pd.read_sql("select * from norman_pairs", db).set_index("perturbation")
    pd.testing.assert_frame_equal(
        scores.groupby("perturbation").mean().sort_index(), w.sort_index()
    )
    for label in ("arc", "official"):
        with np.load(OUT / (label + "_frozen.npz")) as f:
            t = f["targets"]
            if label == "arc":
                y = np.load(OUT / "arc_observed.npy")
                a = pd.read_sql("select * from arc_scores where panel='all'", db)
                for m, g in a.groupby("model"):
                    np.testing.assert_allclose(
                        g.set_index("perturbation").loc[t, "mse"],
                        np.mean((y - f[m]) ** 2, 1),
                        rtol=0,
                        atol=1e-10,
                    )
            else:
                with np.load(OUT / "official_observed.npz") as r:
                    y = r["means"][pd.Index(r["groups"]).get_indexer(t)]
                    np.testing.assert_array_equal(r["genes"], f["genes"])
                a = pd.read_sql("select * from official_scores", db)
                for m, g in a.groupby("model"):
                    for key, p in [("raw_mae", f[m]), ("mae", np.maximum(f[m], 0))]:
                        np.testing.assert_allclose(
                            g.set_index("perturbation").loc[t, key],
                            np.abs(y - p).mean(1),
                            rtol=0,
                            atol=1e-9,
                        )
    z = pd.read_sql("select * from alignment", db)
    np.testing.assert_allclose(
        z.null_mean_mse - z.observed_mse, z.match_gain, rtol=0, atol=1e-12
    )
    if not (z.loc[z.model.isin(["zero", "pooled", "median"]), "p_upper"] == 1).all():
        raise ValueError("constant matching")
    if db.execute("select count(*) from differences where gain is null").fetchone()[0]:
        raise ValueError("unpaired")


if __name__ == "__main__":
    with closing(
        sqlite3.connect((OUT / "comparisons.sqlite").as_uri() + "?mode=ro", uri=True)
    ) as db:
        check(db)
    cells = [
        c
        for c in json.loads((OUT / "study.ipynb").read_text())["cells"]
        if c["cell_type"] == "code"
    ]
    if len(cells) != 6 or any(
        c["execution_count"] is None
        or any(o["output_type"] == "error" for o in c["outputs"])
        for c in cells
    ):
        raise ValueError("unexecuted notebook")
    Links().feed((OUT / "index.html").read_text())
    print(
        "Comparator records, paired losses, observation boundaries and notebook: PASS"
    )
