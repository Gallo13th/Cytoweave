"""Cross-check frozen K562 outputs with their inputs without network access."""

from pathlib import Path
import json
import sqlite3
from contextlib import closing
from html.parser import HTMLParser
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.analysis.k562_evidence import (
    OUT,
    verify,
    release_check,
    agreement,
    screen,
    literature,
)


class Links(HTMLParser):
    def handle_starttag(self, tag, attrs):
        if tag == "a":
            p = OUT / dict(attrs)["href"]
            if not p.is_file():
                raise FileNotFoundError(p)


def check():
    pins = verify()
    screened = screen(pins, literature(pins))
    assert set(screened.query("admission=='hold'").study) == {"36164585", "38125376"}
    assert screened.query("admission=='descriptive'").study.nunique() == 5
    assert release_check().independent_tables.item() == 1
    with closing(
        sqlite3.connect((OUT / "audit.sqlite").as_uri() + "?mode=ro", uri=True)
    ) as db:
        assert db.execute("pragma integrity_check").fetchone() == ("ok",)

        def read(name):
            return pd.read_sql_query("select * from " + name, db)

        for (name,) in db.execute("select name from sqlite_master where type='table'"):
            assert len(read(name)) == len(pd.read_table(OUT / (name + ".tsv")))
        assert len(read("samples")) == 8
        assert len(read("metabolites")) == 225 and len(read("proteins")) == 5457
        assert read("proteins").usable.sum() == 5418
        assert read("nmr").status.eq("censored").sum() == 1 and len(read("nmr")) == 56
        assert set(read("qc").query("flag=='check_scale'")["sample"]) == {
            "B_RPF1",
            "B_RPF2",
        }
        assert len(read("excluded")) == 144
        assert (
            read("equations").reaction.nunique() == 33 and len(read("equations")) == 35
        )
        assert read("members").gene.nunique() == 67 and len(read("ldh")) == 5
        j = read("genes")
        j.glycolysis = j.glycolysis.astype(bool)
        assert j.gene.is_unique
        np.testing.assert_allclose(agreement(j).rho, read("agreement").rho)
        c = read("cases")
        valid = j[
            (j[["A_RNA", "A_RPF", "B_RNA", "B_RPF"]] > 0).all(axis=1)
            & j.protein_intensity.notna()
        ]
        assert set(c.gene) == set(valid[valid.glycolysis].gene) and len(c) == 33
        tr = valid[~valid.glycolysis]
        assert len(tr) == 4993
        np.testing.assert_allclose(c["mean"], tr.protein_intensity.mean())
        for r in read("holdout").itertuples():
            e = c[r.model] - c.protein_intensity
            np.testing.assert_allclose(
                [r.rmse, r.mae], [np.sqrt((e**2).mean()), abs(e).mean()]
            )
    Links().feed((OUT / "index.html").read_text())
    cells = json.loads((OUT / "study.ipynb").read_text())["cells"]
    assert len(cells) >= 9 and all(
        c["execution_count"] and all(o["output_type"] != "error" for o in c["outputs"])
        for c in cells
        if c["cell_type"] == "code"
    )
    print(
        "Verified provenance, five quantitative studies, 33 held-out genes, and report links."
    )


if __name__ == "__main__":
    check()
