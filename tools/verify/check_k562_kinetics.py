"""Verify local evidence, published tables, score arithmetic and workbook links."""

from pathlib import Path
import re, sys, sqlite3, json
from contextlib import closing
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.analysis.k562_kinetics import D, check_sources


def read(name):
    return pd.read_table(D / f"{name}.tsv", dtype={"pmid": str})


def main():
    assert len(check_sources()) == 12
    with closing(
        sqlite3.connect((D / "audit.sqlite").as_uri() + "?mode=ro", uri=True)
    ) as db:
        for (name,) in db.execute("select name from sqlite_master where type='table'"):
            assert re.fullmatch("[a-z_]+", name)
            a = pd.read_sql_query(f'select * from "{name}"', db)
            b = read(name)
            pd.testing.assert_frame_equal(
                a.fillna(np.nan), b.fillna(np.nan), check_dtype=False, check_exact=False
            )
    assert read("lactate").delta_pp.tolist() == [0, 0, -6, -6]
    assert len(read("rates")) == 36330 and len(read("pulse")) == 155208
    d = read("genes")
    sources = ["A", "B", "C0"]
    z = d[
        d.glycolysis
        & d[[s + "_" + t for s in sources for t in ["RNA", "RPF"]]].gt(0).all(axis=1)
    ]
    assert len(z) == 37
    for row in read("ranks").query("day==0 and panel=='common'").itertuples():
        x, y = row.pair.split("-")

        def feature(s):
            if row.feature == "ratio":
                return z[s + "_RPF"] / z[s + "_RNA"]
            return z[s + "_" + row.feature]

        np.testing.assert_allclose(row.rho, spearmanr(feature(x), feature(y))[0])
    m = read("protein_cases")
    assert len(m) == 33 and set(m.gene) <= set(z.gene)
    for row in read("protein_scores").itertuples():
        np.testing.assert_allclose(
            row.rmse, np.sqrt(((m[row.model] - m.protein_intensity) ** 2).mean())
        )
    v = read("additional")
    actual = read("pulse").query("compartment=='total'").set_index(["gene", "rep"])
    assert not v.duplicated(["gene", "rep", "target"]).any()
    assert set(v[v.panel == "outside"].gene).isdisjoint(d[d.glycolysis].gene)
    endrep = np.where(v.target == "same", v.rep, 3 - v.rep)
    np.testing.assert_allclose(v.f120, actual.loc[list(zip(v.gene, endrep)), "f120"])
    x = v[["f15", "f30", "f60"]].to_numpy()
    np.testing.assert_allclose(
        v.first_order,
        1 - np.prod((1 - x) ** (120 * np.array([15, 30, 60]) / 4725), axis=1),
        atol=1e-12,
    )
    for source, score in [
        ("cases", "scores"),
        ("additional", "evaluation"),
        ("calibration", "calibration_scores"),
    ]:
        tab = read(source)
        for r in read(score).itertuples():
            a = tab[tab.target == getattr(r, "target", "same")]
            if hasattr(r, "panel"):
                a = a[a.panel == r.panel]
            if getattr(r, "background", "all") != "all":
                a = a[a.background == r.background]
            err = a[r.method] - a.f120
            assert np.isfinite(err).all() and a.gene.nunique() == r.genes
            w = 1 / a.groupby("gene").rep.transform("size")
            np.testing.assert_allclose(
                [r.rmse, r.mae],
                [
                    np.sqrt(np.average(err**2, weights=w)),
                    np.average(abs(err), weights=w),
                ],
            )
    html = (D / "index.html").read_text()
    assert "data:image/png" in html and all(
        (D / p).is_file() for p in re.findall('href="([^"]+)"', html)
    )
    book = json.loads((D / "study.ipynb").read_text())
    assert all(
        c["execution_count"] and all(o["output_type"] != "error" for o in c["outputs"])
        for c in book["cells"]
        if c["cell_type"] == "code"
    )
    print("K562 kinetics verified")


if __name__ == "__main__":
    main()
