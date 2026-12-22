"""Offline acceptance checks for the dated public-data run. Requires generated files."""

from contextlib import closing
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[2] / "local-data/phase2"
FROZEN = {
    "cross": "50a733bb9e6100e4173ae1401cd7cb8bf94f6add7ee070d7d176c4e1b8cebc67",
    "time": "4c1b81bea8b2a3c65c9b5f7a6033ffe58f152e69b8644c88f5fca2bd9e10dc23",
}


def require(ok, what):
    if not ok:
        raise ValueError(what)


class Links(HTMLParser):
    def handle_starttag(self, tag, attrs):
        if tag == "a":
            path = OUT / dict(attrs)["href"]
            require(path.is_file(), path)


def scoring(arc):
    for model in ["control", "mean", "annotation"]:

        def read(prefix):
            return pd.read_table(
                arc / (prefix + model) / "detail.tsv", index_col="perturbation"
            ).sort_index()

        direct = read("2025_")
        require(direct.shape == (50, 3) and direct.index.is_unique, "direct")
        pd.testing.assert_frame_equal(direct, read("2025_check_"), rtol=0, atol=1e-6)
        full = read("2025_full_")
        require(
            full.index.equals(direct.index) and np.isfinite(full.values).all(), "full"
        )
    bundle = arc / "h1_local_bundle"
    manifest = json.loads((bundle / "manifest.json").read_text())
    require(manifest["rule_mismatches"] == [], "check rule version")
    a = pd.read_parquet(bundle / "anchor_agg.parquet").set_index("metric").replicate
    b = pd.read_table(arc / "h1_anchors.tsv").set_index("metric").replicate
    pd.testing.assert_series_equal(a.sort_index(), b.sort_index(), atol=1e-9, rtol=0)


def database(db):
    require(db.execute("pragma integrity_check").fetchone() == ("ok",), "database")
    for name, n in dict(
        units=312,
        cross_cases=177000,
        time_cases=159300,
        cross_w1=670,
        arc=1650,
        arc_panel=300,
        local_2026=21,
        norman_reproduction=310,
        paper_records=7851,
        failures=1034,
    ).items():
        require(db.execute("select count(*) from " + name).fetchone() == (n,), name)
    data = pd.read_sql_query("select * from norman_reproduction", db)
    for model in ["no_change", "additive_model"]:
        np.testing.assert_allclose(
            data[model], data[model + "_reported"], rtol=0, atol=1e-4
        )
    d = pd.read_sql_query(
        """
        select d.*,avg(u.mse) as risk from diagnostics d join units u using(study,panel,model)
        group by d.study,d.panel,d.model
    """,
        db,
    )
    require(len(d) == 33, "diagnostics")
    for m in ["zero", "pooled"]:
        f = d[d.model == m][["study", "panel", "risk"]].rename(columns={"risk": "base"})
        a = d.merge(f, on=["study", "panel"], validate="many_to_one")
        np.testing.assert_allclose(a.base - a.risk, a["gain_" + m], atol=1e-9, rtol=0)
    scores = pd.read_sql_query("select * from local_2026 where metric='avg_score'", db)
    np.testing.assert_allclose(
        scores.set_index("model").loc[
            ["control", "mean", "annotation"], "from_replicate"
        ],
        [0.0, 0.09425175090, 0.09461287186],
        atol=1e-6,
        rtol=0,
    )


def run():
    for name, digest in FROZEN.items():
        require(
            hashlib.sha256((OUT / (name + "_frozen.tsv")).read_bytes()).hexdigest()
            == digest,
            name,
        )
    with closing(
        sqlite3.connect((OUT / "audit.sqlite").as_uri() + "?mode=ro", uri=True)
    ) as db:
        database(db)
    scoring(OUT / "arc")
    cells = [
        c
        for c in json.loads((OUT / "study.ipynb").read_text())["cells"]
        if c["cell_type"] == "code"
    ]
    require(
        len(cells) >= 7
        and all(
            c["execution_count"] is not None
            and not any(o["output_type"] == "error" for o in c["outputs"])
            for c in cells
        ),
        "notebook",
    )
    Links().feed((OUT / "index.html").read_text())
    print(
        "Phase 2 public validation, local H1 scoring, forecasts, database and report: PASS"
    )


if __name__ == "__main__":
    run()
